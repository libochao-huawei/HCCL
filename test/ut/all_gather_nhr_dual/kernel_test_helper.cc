/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_test_helper.h"
#include "selection_stub.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <random>
#include <tuple>
#include "ins_temp_all_gather_nhr_dual.h"
#include "alg_data_trans_wrapper.h"
#include "channel.h"
#include "hcomm_primitives_dl.h"
#include "log.h"

using namespace ops_hccl;
using ops_hccl_experimental::InsTempAllGatherNHRDual;

namespace {
uint32_t testErrorLogCount = 0;

struct Event {
    int rail; // -1: local, 0: intra-rack, 1: inter-rack
    std::function<bool()> run;
    uint32_t copyRank = 0;
    uint64_t copyBytes = 0;
    int channel = -1;
    int outputTransfer = 0; // 1: remote read to output, 2: local copy to output
};
struct Endpoint {
    uint32_t rank;
    uint32_t peer;
    uint32_t channel;
};
struct Scheduler {
    std::map<ThreadHandle, std::deque<Event>> queues;
    std::map<ThreadHandle, uint32_t> notifyLimits;
    std::map<std::pair<ThreadHandle, uint32_t>, bool> threadNotify;
    std::map<std::pair<ChannelHandle, uint32_t>, bool> channelNotify;
    std::map<ChannelHandle, Endpoint> endpoints;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, ChannelHandle> handles;
    std::vector<std::pair<uintptr_t, uintptr_t>> buffers;
    bool failed = false;
    uint64_t copied[InsTempAllGatherNHRDual::MAX_SERVER_COUNT][2][4]{};
    uint64_t firstPhaseBytes[InsTempAllGatherNHRDual::MAX_SERVER_COUNT][4]{};
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> streamBytes;
    std::vector<std::pair<uintptr_t, uintptr_t>> outputs;
    std::map<uint32_t, uint64_t> localBytes;
    std::map<uint32_t, uint64_t> outputReadBytes;

    void Append(ThreadHandle t, int rail, std::function<bool()> run) { queues[t].push_back({rail, run}); }
    int Rail(ChannelHandle c) const { return endpoints.at(c).rank / 8 != endpoints.at(c).peer / 8; }
    ChannelHandle Reverse(ChannelHandle c) const
    {
        const auto& e = endpoints.at(c);
        return handles.at(std::make_tuple(e.peer, e.rank, e.channel));
    }
    bool InRange(const void* p, uint64_t bytes) const
    {
        const auto address = reinterpret_cast<uintptr_t>(p);
        for (const auto& region : buffers) {
            if (address >= region.first && address <= region.second && bytes <= region.second - address) {
                return true;
            }
        }
        return false;
    }
    void Copy(ThreadHandle t, ChannelHandle c, void* dst, const void* src, uint64_t bytes, bool read = false)
    {
        Append(t, c ? Rail(c) : -1, [=]() {
            if (!InRange(src, bytes) || !InRange(dst, bytes)) {
                ADD_FAILURE() << "copy outside registered test buffer";
                failed = true;
                return true;
            }
            for (uint64_t i = 0; i < bytes / sizeof(int32_t); ++i) {
                if (static_cast<const int32_t*>(src)[i] == -1) {
                    ADD_FAILURE() << "read before data publication";
                    failed = true;
                    break;
                }
            }
            std::memcpy(dst, src, bytes);
            if (c) {
                copied[endpoints.at(c).rank][Rail(c)][endpoints.at(c).channel] += bytes;
                const auto rank = endpoints.at(c).rank;
                const auto address = reinterpret_cast<uintptr_t>(dst);
                if (read && address >= outputs[rank].first && address <= outputs[rank].second
                    && bytes <= outputs[rank].second - address) {
                    outputReadBytes[rank] += bytes;
                }
            } else {
                localBytes[(t - 1) / 16] += bytes;
            }
            return true;
        });
        if (c) {
            queues[t].back().copyRank = endpoints.at(c).rank;
            queues[t].back().copyBytes = bytes;
            queues[t].back().channel = endpoints.at(c).channel;
            streamBytes[{endpoints.at(c).rank, static_cast<uint32_t>((t - 1) % 16)}] += bytes;
        }
        const auto rank = static_cast<uint32_t>((t - 1) / 16);
        const auto address = reinterpret_cast<uintptr_t>(dst);
        if (address >= outputs[rank].first && address <= outputs[rank].second
            && bytes <= outputs[rank].second - address) {
            queues[t].back().outputTransfer = c ? (read ? 1 : 0) : 2;
        }
    }
    bool IsBlocked(
        const Event& event, int blockedRail, bool blockSecondPhase, int blockedChannel, int blockedOutputTransfer) const
    {
        if (blockedOutputTransfer != 0 && event.outputTransfer == blockedOutputTransfer) {
            return true;
        }
        return blockedRail >= 0 && event.rail == blockedRail && (blockedChannel < 0 || event.channel == blockedChannel)
               && (!blockSecondPhase
                   || (event.copyBytes > 0
                       && copied[event.copyRank][blockedRail][event.channel]
                              >= firstPhaseBytes[event.copyRank][event.channel]));
    }
    void
    Run(uint32_t seed, int blockedRail = -1, bool blockSecondPhase = false, int blockedChannel = -1,
        int blockedOutputTransfer = 0)
    {
        std::mt19937 random(seed);
        for (;;) {
            std::vector<ThreadHandle> order;
            for (const auto& q : queues) {
                if (!q.second.empty()) {
                    order.push_back(q.first);
                }
            }
            if (order.empty()) {
                return;
            }
            std::shuffle(order.begin(), order.end(), random);
            bool progressed = false;
            for (auto t : order) {
                auto& event = queues[t].front();
                if (IsBlocked(event, blockedRail, blockSecondPhase, blockedChannel, blockedOutputTransfer)) {
                    continue;
                }
                if (event.run()) {
                    queues[t].pop_front();
                    progressed = true;
                }
            }
            if (!progressed) {
                if (blockedRail < 0 && blockedOutputTransfer == 0) {
                    ADD_FAILURE() << "deadlock: " << order.size() << " streams waiting";
                    failed = true;
                }
                return;
            }
        }
    }
};
Scheduler* sim = nullptr;
// Both the Sole and Sequence executors invoke NHR_DUAL with repeatNum = 1.
constexpr uint32_t REPEATS = 1;

// Match the public port-weight partition rule independently of the template's stored offsets.
std::pair<uint32_t, uint32_t> ChannelRange(uint32_t elements, uint32_t channels, uint32_t index)
{
    uint32_t begin = 0;
    for (uint32_t c = 0; c < channels; ++c) {
        const uint32_t count = c + 1 == channels ? elements - begin : elements * (c % 2 ? 2 : 6) / (4 * channels);
        if (c == index) {
            return {begin, count};
        }
        begin += count;
    }
    return {0, 0};
}

class KernelExercise {
public:
    explicit KernelExercise(const ExerciseCase& config)
        : config_(config),
          bytes_(config.count * sizeof(int32_t)),
          tail_(config.count > 3 && !config.uniformTail ? (config.count - 3) * sizeof(int32_t) : bytes_),
          stride_(bytes_ + 32),
          repeatStride_(stride_ * config.servers + 64),
          storage_((repeatStride_ * REPEATS + 256) / sizeof(int32_t)),
          consumerRuns_(config.servers),
          input_(config.servers),
          scratch_(config.servers),
          output_(config.servers)
    {
        sim = &scheduler_;
    }
    ~KernelExercise() { sim = nullptr; }

    void Prepare()
    {
        ASSERT_EQ(InitHcommBatchTransferOnThreadSupported(true), HCCL_SUCCESS);
        ASSERT_NO_FATAL_FAILURE(PrepareFirstPhase());
        PrepareBuffers();
        PrepareEndpoints();
    }

    void Execute()
    {
        for (uint32_t r = 0; r < config_.servers; ++r) {
            ASSERT_NO_FATAL_FAILURE(QueueRank(r));
        }
        VerifyStreamUse();
        if (config_.blockedRail >= 0) {
            scheduler_.Run(config_.seed, config_.blockedRail, config_.blockSecondPhase, config_.blockedChannel);
            ASSERT_NO_FATAL_FAILURE(VerifyBlockedRoute());
        }
        if (config_.blockedOutputTransfer != 0) {
            ASSERT_EQ(config_.iterations, 1U);
            scheduler_.Run(config_.seed, -1, false, -1, config_.blockedOutputTransfer);
            for (uint32_t runs : consumerRuns_) {
                EXPECT_EQ(runs, 0U); // The outer join waits for communication and output-copy streams.
            }
        }
        blockedLocalBytes_ = scheduler_.localBytes;
        blockedReadBytes_ = scheduler_.outputReadBytes;
        scheduler_.Run(config_.seed + 1);
        EXPECT_FALSE(scheduler_.failed);
    }

    void Verify()
    {
        for (uint32_t r = 0; r < config_.servers; ++r) {
            ASSERT_NO_FATAL_FAILURE(VerifyCopies(r));
        }
        for (uint32_t runs : consumerRuns_) {
            EXPECT_EQ(runs, config_.iterations);
        }
        for (const auto& notify : scheduler_.threadNotify) {
            EXPECT_FALSE(notify.second);
        }
        for (const auto& notify : scheduler_.channelNotify) {
            EXPECT_FALSE(notify.second);
        }
    }

private:
    void PrepareFirstPhase()
    {
        if (!config_.blockSecondPhase) {
            return;
        }
        ASSERT_FALSE(config_.readProtocol);
        const uint32_t steps
            = config_.blockedRail == 1 ? InsTempAllGatherNHRDual::GetInterStepNum(config_.servers) : 3U;
        for (uint32_t r = 0; r < config_.servers; ++r) {
            for (uint32_t step = 0; step < steps; ++step) {
                InsTempAllGatherNHRDual::RackStepInfo plan;
                ASSERT_TRUE(InsTempAllGatherNHRDual::GetRackStepInfo(
                    r, 0, config_.blockedRail == 1, step, plan, config_.servers));
                AccumulateFirstPhaseBytes(r, plan.sendSlices);
            }
        }
    }

    void AccumulateFirstPhaseBytes(uint32_t r, const std::vector<uint32_t>& sources)
    {
        for (uint32_t source : sources) {
            const uint32_t elements = (source == config_.servers - 1 ? tail_ : bytes_) / 4;
            for (uint32_t c = 0; c < config_.channelCount; ++c) {
                const uint32_t portion = ChannelRange(elements, config_.channelCount, c).second;
                scheduler_.firstPhaseBytes[r][c]
                    += REPEATS * 4 * (config_.blockedRail == 1 ? portion - portion / 2 : portion / 2);
            }
        }
    }

    void PrepareBuffers()
    {
        for (uint32_t r = 0; r < config_.servers; ++r) {
            input_[r].assign(storage_, -1);
            scratch_[r].assign(storage_, -1);
            output_[r].assign(storage_, -1);
            const auto outputBegin = reinterpret_cast<uintptr_t>(output_[r].data());
            scheduler_.outputs.push_back({outputBegin, outputBegin + output_[r].size() * sizeof(int32_t)});
            for (auto* buffer : {&input_[r], &scratch_[r], &output_[r]}) {
                const auto begin = reinterpret_cast<uintptr_t>(buffer->data());
                scheduler_.buffers.push_back({begin, begin + buffer->size() * sizeof(int32_t)});
            }
            for (uint32_t iteration = 0; iteration < config_.iterations; ++iteration) {
                for (uint32_t repeat = 0; repeat < REPEATS; ++repeat) {
                    for (uint32_t i = 0; i < (r == config_.servers - 1 ? tail_ : bytes_) / sizeof(int32_t); ++i) {
                        input_[r][(16 + (iteration * REPEATS + repeat) * stride_) / 4 + i]
                            = 1 + iteration * 10000000 + r * 100000 + repeat * 10000 + i;
                    }
                }
            }
        }
    }

    void PrepareEndpoints()
    {
        for (uint32_t r = 0; r < config_.servers; ++r) {
            for (uint32_t peer = 0; peer < config_.servers; ++peer) {
                if (peer == r) {
                    continue;
                }
                for (uint32_t c = 0; c < config_.channelCount; ++c) {
                    ChannelHandle handle = 1 + (r * config_.servers + peer) * 16 + c;
                    scheduler_.endpoints[handle] = {r, peer, c};
                    scheduler_.handles[std::make_tuple(r, peer, c)] = handle;
                }
            }
        }
    }

    void QueueRank(uint32_t r)
    {
        OpParam op{};
        op.opType = HCCL_CMD_ALLGATHER;
        op.DataDes.dataType = HCCL_DATA_TYPE_INT32;
        op.DataDes.count = config_.count;
        op.opMode = OpMode::OPBASE;
        std::vector<uint32_t> group;
        for (uint32_t peer = 0; peer < config_.servers; ++peer) {
            group.push_back(peer * config_.ranksPerServer + config_.localRank);
        }
        InsTempAllGatherNHRDual alg(op, r * config_.ranksPerServer + config_.localRank, {group});
        TemplateResource resources;
        PrepareChannels(r, resources);
        ASSERT_EQ(alg.SetchannelsPerRank(resources.channels), HCCL_SUCCESS);
        AlgResourceRequest request{};
        ASSERT_EQ(alg.GetRes(request), HCCL_SUCCESS);
        for (uint32_t t = 0; t < alg.GetThreadNum(); ++t) {
            ThreadHandle handle = 1 + r * 16 + t;
            resources.threads.push_back(handle);
            scheduler_.notifyLimits[handle] = t ? request.notifyNumPerThread[t - 1] : request.notifyNumOnMainThread;
        }
        for (uint32_t iteration = 0; iteration < config_.iterations; ++iteration) {
            auto data = MakeData(r, iteration);
            ASSERT_EQ(alg.KernelRun(op, data, resources), HCCL_SUCCESS);
            // The next executor stage consumes all same-device slices after the main-thread join.
            scheduler_.Append(resources.threads[0], -1, [this, r, iteration]() {
                VerifyConsumer(r, iteration);
                return true;
            });
        }
    }

    void PrepareChannels(uint32_t r, TemplateResource& resources)
    {
        for (uint32_t peer = 0; peer < config_.servers; ++peer) {
            if (peer == r) {
                continue;
            }
            for (uint32_t c = 0; c < config_.channelCount; ++c) {
                ChannelInfo info{};
                info.remoteRank = peer * config_.ranksPerServer + config_.localRank;
                info.protocol
                    = config_.readProtocol ? CommProtocol::COMM_PROTOCOL_PCIE : CommProtocol::COMM_PROTOCOL_UB_CTP;
                info.portGroupSize = c % 2 ? 2 : 6; // two dies, including multi-jetty and element remainders
                info.dieId = (r + 1) * 10 + c % 2;  // die IDs are local, not global rank coordinates
                info.handle = scheduler_.handles.at(std::make_tuple(r, peer, c));
                info.remoteCclMem.addr = scratch_[peer].data();
                info.remoteOutputGraphMode.addr = output_[peer].data();
                resources.channels[peer * config_.ranksPerServer + config_.localRank].push_back(info);
            }
        }
    }

    TemplateDataParams MakeData(uint32_t r, uint32_t iteration)
    {
        TemplateDataParams data{};
        data.count = config_.count;
        data.sliceSize = bytes_;
        data.tailSize = tail_;
        data.repeatNum = REPEATS;
        data.inputRepeatStride = stride_;
        data.outputSliceStride = stride_;
        data.outputRepeatStride = repeatStride_;
        data.enableRemoteMemAccess = config_.symmetric;
        data.buffInfo.inputPtr = input_[r].data();
        data.buffInfo.outputPtr = config_.outputCcl ? static_cast<void*>(scratch_[r].data()) : output_[r].data();
        data.buffInfo.hcclBuff.addr = scratch_[r].data();
        data.buffInfo.hcclBuff.size = storage_ * sizeof(int32_t);
        data.buffInfo.inBuffType = BufferType::INPUT;
        data.buffInfo.outBuffType = config_.outputCcl ? BufferType::HCCL_BUFFER : BufferType::OUTPUT;
        data.buffInfo.inBuffBaseOff = 16 + iteration * REPEATS * stride_;
        data.buffInfo.hcclBuffBaseOff = 32;
        data.buffInfo.outBuffBaseOff = config_.outputCcl ? 32 : 64;
        return data;
    }

    void VerifyConsumer(uint32_t r, uint32_t iteration)
    {
        ++consumerRuns_[r];
        const auto& result = config_.outputCcl ? scratch_[r] : output_[r];
        for (uint32_t repeat = 0; repeat < REPEATS; ++repeat) {
            for (uint32_t source = 0; source < config_.servers; ++source) {
                for (uint32_t i = 0; i < (source == config_.servers - 1 ? tail_ : bytes_) / 4; ++i) {
                    const uint32_t offset = (config_.outputCcl ? 32 : 64) + repeat * repeatStride_ + source * stride_;
                    EXPECT_EQ(
                        result[offset / 4 + i],
                        static_cast<int32_t>(1 + iteration * 10000000 + source * 100000 + repeat * 10000 + i))
                        << "consumer before join: rank=" << r << " source=" << source;
                }
            }
        }
    }

    void VerifyStreamUse()
    {
        // Both rack dimensions must issue data on both dies, using distinct threads.
        for (uint32_t r = 0; r < config_.servers; ++r) {
            for (uint32_t rail = 0; rail < 2; ++rail) {
                for (uint32_t c = 0; c < config_.channelCount; ++c) {
                    if (config_.count >= 8) {
                        EXPECT_GT((scheduler_.streamBytes[{r, rail * config_.channelCount + c}]), 0U);
                    }
                }
                if (config_.uniformTail && config_.channelCount == 2) {
                    EXPECT_EQ((scheduler_.streamBytes[{r, rail * 2}]), 3 * (scheduler_.streamBytes[{r, rail * 2 + 1}]));
                }
            }
        }
    }

    void VerifyBlockedRoute()
    {
        for (uint32_t r = 0; r < config_.servers; ++r) {
            for (uint32_t c = 0; c < config_.channelCount; ++c) {
                if (config_.blockedChannel < 0 || c == static_cast<uint32_t>(config_.blockedChannel)) {
                    EXPECT_EQ(
                        scheduler_.copied[r][config_.blockedRail][c],
                        config_.blockSecondPhase ? scheduler_.firstPhaseBytes[r][c] : 0U);
                }
                EXPECT_GT(scheduler_.copied[r][1 - config_.blockedRail][c], 0U);
            }
            EXPECT_EQ(consumerRuns_[r], 0U);
            ASSERT_NO_FATAL_FAILURE(VerifyBlockedData(r));
        }
    }

    bool IsBlockedElementAvailable(uint32_t r, uint32_t source, uint32_t i) const
    {
        const uint32_t elements = (source == config_.servers - 1 ? tail_ : bytes_) / 4;
        uint32_t channel = 0;
        while (channel + 1 < config_.channelCount
               && i >= ChannelRange(elements, config_.channelCount, channel).first
                           + ChannelRange(elements, config_.channelCount, channel).second) {
            ++channel;
        }
        if (source == r || (config_.blockedChannel >= 0 && channel != static_cast<uint32_t>(config_.blockedChannel))) {
            return true;
        }
        const auto range = ChannelRange(elements, config_.channelCount, channel);
        const bool firstHalf = i < range.first + range.second / 2;
        const bool phase0Available = firstHalf ? source / 8 == r / 8 : source % 8 == r % 8;
        if (config_.blockSecondPhase) {
            const bool completedPhase1Half = config_.blockedRail == 1 ? !firstHalf : firstHalf;
            return phase0Available || completedPhase1Half;
        }
        return config_.blockedRail == 1 ? firstHalf && source / 8 == r / 8 : !firstHalf && source % 8 == r % 8;
    }

    void VerifyBlockedData(uint32_t r)
    {
        // At the selected phase join, only the unblocked route may have finished that phase.
        ASSERT_TRUE(config_.outputCcl);
        for (uint32_t repeat = 0; repeat < REPEATS; ++repeat) {
            for (uint32_t source = 0; source < config_.servers; ++source) {
                for (uint32_t i = 0; i < (source == config_.servers - 1 ? tail_ : bytes_) / 4; ++i) {
                    const uint32_t offset = 32 + repeat * repeatStride_ + source * stride_;
                    const bool available = IsBlockedElementAvailable(r, source, i);
                    const int32_t expected = available ? 1 + source * 100000 + repeat * 10000 + i : -1;
                    EXPECT_EQ(scratch_[r][offset / 4 + i], expected) << "blocked rail=" << config_.blockedRail;
                }
            }
        }
    }

    uint64_t ExpectedDirectBytes(uint32_t r) const
    {
        // Last-step receives have odd cyclic distance; derive savings independently of GetRackStepInfo.
        uint64_t directBytes = 0;
        const uint32_t racks = config_.servers / 8;
        const bool directOutput = !config_.outputCcl && !config_.symmetric && !config_.readProtocol;
        for (uint32_t source = 0; source < config_.servers && directOutput; ++source) {
            const uint32_t localDistance = (r % 8 + 8 - source % 8) % 8;
            const uint32_t rackDistance = (r / 8 + racks - source / 8) % racks;
            for (uint32_t c = 0; c < config_.channelCount; ++c) {
                const uint32_t portion
                    = ChannelRange((source == config_.servers - 1 ? tail_ : bytes_) / 4, config_.channelCount, c)
                          .second;
                if (rackDistance % 2 == 1) {
                    directBytes += portion / 2 * 4;
                }
                if (localDistance % 2 == 1) {
                    directBytes += (portion - portion / 2) * 4;
                }
            }
        }
        return directBytes;
    }

    void VerifyCopies(uint32_t r)
    {
        const uint64_t directBytes = ExpectedDirectBytes(r);
        const uint64_t inputBytes = r == config_.servers - 1 ? tail_ : bytes_;
        const uint64_t postBytes
            = config_.outputCcl || config_.symmetric ? 0 : (config_.servers - 1) * bytes_ + tail_ - directBytes;
        EXPECT_EQ(scheduler_.localBytes[r], (inputBytes + postBytes) * REPEATS * config_.iterations) << "rank=" << r;
        if (!config_.symmetric) {
            EXPECT_EQ(scheduler_.outputReadBytes[r], directBytes * REPEATS * config_.iterations) << "rank=" << r;
        }
        if (config_.blockedOutputTransfer != 0) {
            const auto local = blockedLocalBytes_.find(r);
            ASSERT_NE(local, blockedLocalBytes_.end());
            EXPECT_EQ(local->second, (inputBytes + (config_.blockedOutputTransfer == 1 ? postBytes : 0)) * REPEATS);
            const auto read = blockedReadBytes_.find(r);
            EXPECT_EQ(
                read == blockedReadBytes_.end() ? 0 : read->second,
                config_.blockedOutputTransfer == 1 ? 0 : directBytes * REPEATS);
        }
        if (config_.uniformTail) {
            uint64_t networkBytes = 0;
            for (const auto& rail : scheduler_.copied[r]) {
                for (auto channelBytes : rail) {
                    networkBytes += channelBytes;
                }
            }
            EXPECT_EQ(networkBytes, static_cast<uint64_t>(config_.servers - 1) * bytes_ * REPEATS * config_.iterations);
        }
    }

    const ExerciseCase& config_;
    Scheduler scheduler_;
    const uint32_t bytes_, tail_, stride_, repeatStride_, storage_;
    std::vector<uint32_t> consumerRuns_;
    std::vector<std::vector<int32_t>> input_, scratch_, output_;
    std::map<uint32_t, uint64_t> blockedLocalBytes_, blockedReadBytes_;
};

} // namespace

uint32_t GetTestErrorLogCount() { return testErrorLogCount; }
bool HcclCheckLogLevel(int level, int) { return level == HCCL_LOG_ERROR; }
bool IsErrorToWarn() { return false; }
extern "C" void DlogRecord(int32_t, int32_t level, const char*, ...)
{
    if (level == HCCL_LOG_ERROR) {
        ++testErrorLogCount;
    }
}

extern "C" int32_t HcommLocalCopyOnThread(ThreadHandle t, void* dst, const void* src, uint64_t len)
{
    sim->Copy(t, 0, dst, src, len);
    return 0;
}
extern "C" int32_t HcommWriteOnThread(ThreadHandle t, ChannelHandle c, void* dst, const void* src, uint64_t len)
{
    sim->Copy(t, c, dst, src, len);
    return 0;
}
extern "C" int32_t HcommReadOnThread(ThreadHandle t, ChannelHandle c, void* dst, const void* src, uint64_t len)
{
    sim->Copy(t, c, dst, src, len, true);
    return 0;
}
extern "C" int32_t HcommThreadNotifyRecordOnThread(ThreadHandle t, ThreadHandle dst, uint32_t index)
{
    EXPECT_LT(index, sim->notifyLimits.at(dst));
    sim->Append(t, -1, [=]() {
        auto& state = sim->threadNotify[{dst, index}];
        EXPECT_FALSE(state) << "notify overwritten before wait";
        state = true;
        return true;
    });
    return 0;
}
extern "C" HcclResult HcclThreadNotifyWaitOnThreadDefault(ThreadHandle t, uint32_t index, uint32_t)
{
    EXPECT_LT(index, sim->notifyLimits.at(t));
    sim->Append(t, -1, [=]() {
        auto& state = sim->threadNotify[{t, index}];
        if (!state) {
            return false;
        }
        state = false;
        return true;
    });
    return HCCL_SUCCESS;
}
extern "C" int32_t HcommChannelNotifyRecordOnThread(ThreadHandle t, ChannelHandle c, uint32_t index)
{
    sim->Append(t, sim->Rail(c), [=]() {
        auto& state = sim->channelNotify[{sim->Reverse(c), index}];
        EXPECT_FALSE(state) << "channel notify overwritten before wait";
        state = true;
        return true;
    });
    sim->queues[t].back().channel = sim->endpoints.at(c).channel;
    return 0;
}
extern "C" HcclResult HcclChannelNotifyWaitOnThreadDefault(ThreadHandle t, ChannelHandle c, uint32_t index, uint32_t)
{
    sim->Append(t, sim->Rail(c), [=]() {
        auto& state = sim->channelNotify[{c, index}];
        if (!state) {
            return false;
        }
        state = false;
        return true;
    });
    sim->queues[t].back().channel = sim->endpoints.at(c).channel;
    return HCCL_SUCCESS;
}
extern "C" int32_t
HcclHcommBatchTransferOnThread(ThreadHandle t, ChannelHandle c, const HcclHcommBatchTransferDesc* descs, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i) {
        const auto& desc = descs[i];
        if (desc.transType == HCCL_HCOMM_TRANSFER_TYPE_WRITE) {
            sim->Copy(t, c, desc.transferInfo.write.dst, desc.transferInfo.write.src, desc.transferInfo.write.len);
        } else if (desc.transType == HCCL_HCOMM_TRANSFER_TYPE_READ) {
            sim->Copy(t, c, desc.transferInfo.read.dst, desc.transferInfo.read.src, desc.transferInfo.read.len, true);
        } else {
            ADD_FAILURE() << "unexpected batch descriptor";
            return HCCL_E_INTERNAL;
        }
    }
    return 0;
}

void ExerciseKernel(const ExerciseCase& testCase)
{
    KernelExercise exercise(testCase);
    ASSERT_NO_FATAL_FAILURE(exercise.Prepare());
    ASSERT_NO_FATAL_FAILURE(exercise.Execute());
    ASSERT_NO_FATAL_FAILURE(exercise.Verify());
}

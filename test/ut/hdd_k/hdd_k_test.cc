/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>
#include "ins_temp_all_reduce_hdd_k.h"
#include "ins_v2_all_reduce_hdd_k_executor.h"
#include "topo_match_base_v2.h"
#ifdef HDD_K_USE_GTEST
#include "gtest/gtest.h"
#endif

using namespace ops_hccl;
using ops_hccl_experimental::InsTempAllReduceHDDK;

namespace hdd_k_test {
void RunModelTests();
u32 ReferenceFactor(u32 n, u64 bytes, u32 podDimension);
} // namespace hdd_k_test

namespace {
enum class TaskKind { COPY, REDUCE, WRITE, WRITE_REDUCE, READ };
struct Task {
    TaskKind kind;
    std::vector<DataSlice> src, dst;
    HcclReduceOp op = HCCL_REDUCE_SUM;
    u32 sendPeer = INVALID_VALUE_RANKID, recvPeer = INVALID_VALUE_RANKID;
    TxRxSlicesList exchangeSlices{};
};
// Single-threaded host expansion queues.
std::vector<std::vector<Task>> queues;
std::vector<u64> copiedBytes;
std::vector<u32> readCalls;
std::string caseName;

void Check(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(caseName + ": " + message);
    }
}

void SetEnv(const char* name, const std::string& value) { Check(setenv(name, value.c_str(), 1) == 0, "setenv failed"); }

int32_t* Address(const DataSlice& slice)
{
    Check(slice.offset_ % sizeof(int32_t) == 0, "unaligned offset");
    Check(slice.size_ == slice.count_ * sizeof(int32_t), "invalid slice count");
    return static_cast<int32_t*>(slice.addr_) + slice.offset_ / sizeof(int32_t);
}

int32_t Reduce(int32_t lhs, int32_t rhs, HcclReduceOp op)
{
    if (op == HCCL_REDUCE_MIN)
        return std::min(lhs, rhs);
    if (op == HCCL_REDUCE_MAX)
        return std::max(lhs, rhs);
    return lhs + rhs;
}

std::vector<std::vector<int32_t>> Snapshot(const Task& task)
{
    std::vector<std::vector<int32_t>> result;
    for (const auto& src : task.src) {
        const auto* ptr = Address(src);
        result.emplace_back(ptr, ptr + src.count_);
    }
    return result;
}

void Apply(const Task& task, const std::vector<std::vector<int32_t>>& values)
{
    Check(task.src.size() == task.dst.size(), "mismatched transfer lists");
    for (size_t i = 0; i < task.dst.size(); ++i) {
        Check(task.dst[i].count_ == values[i].size(), "mismatched transfer counts");
        auto* dst = Address(task.dst[i]);
        for (size_t j = 0; j < values[i].size(); ++j) {
            dst[j] = task.kind == TaskKind::REDUCE || task.kind == TaskKind::WRITE_REDUCE ?
                         Reduce(dst[j], values[i][j], task.op) :
                         values[i][j];
        }
    }
}

void ExecuteQueues()
{
    std::vector<size_t> cursor(queues.size(), 0);
    while (true) {
        size_t active = 0;
        for (size_t rank = 0; rank < queues.size(); ++rank) {
            while (cursor[rank] < queues[rank].size()) {
                const auto& task = queues[rank][cursor[rank]];
                if (task.kind != TaskKind::COPY && task.kind != TaskKind::REDUCE)
                    break;
                Apply(task, Snapshot(task));
                ++cursor[rank];
            }
            active += cursor[rank] < queues[rank].size();
        }
        if (active == 0)
            return;
        Check(active == queues.size(), "ranks disagree on exchange count");
        const auto kind = queues[0][cursor[0]].kind;
        std::vector<std::vector<std::vector<int32_t>>> values;
        // Snapshot all senders before applying the exchange.
        for (size_t rank = 0; rank < queues.size(); ++rank) {
            const auto& task = queues[rank][cursor[rank]];
            Check(task.kind == kind, "peers disagree on read/write protocol");
            values.push_back(Snapshot(task));
        }
        for (size_t rank = 0; rank < queues.size(); ++rank) {
            Apply(queues[rank][cursor[rank]++], values[rank]);
        }
    }
}

enum class Layout { SEPARATE, IN_PLACE, INPUT_CCL, OUTPUT_CCL, MIXED_OUTPUT_CCL, OUTPUT_CCL_OFFSET, NON_OUTPUT };
constexpr int32_t POISON = -123456789;
constexpr u64 IO_BASE = 3, CCL_BASE = 5, GUARD = 7;
struct RankBuffers {
    std::vector<int32_t> input, output, ccl;
    TemplateDataParams data;
    TemplateResource resource;
    std::unique_ptr<InsTempAllReduceHDDK> algorithm;
};
struct ExecutionSettings {
    OpMode opMode = OpMode::OPBASE;
    bool supportSymmetricMemory = false;
    bool enableRemoteMemAccess = false;
    bool useExecutor = false;
    u64 extraCclBytes = 0;
    bool automatic = false;
};
int32_t InputValue(u32 rank, u64 index) { return static_cast<int32_t>(rank * 100 + index * 3) - 50; }
bool IsPoison(int32_t value) { return value == POISON; }

std::vector<u32> OwnedChunks(u32 rank, u32 n, u32 depth)
{
    std::vector<u32> chunks;
    for (u32 chunk = 0; chunk < (1U << n); ++chunk) {
        bool owned = true;
        for (u32 bit = 0; bit < depth; ++bit)
            owned = owned && ((chunk >> (n - 1 - bit)) & 1U) == ((rank >> bit) & 1U);
        if (owned)
            chunks.push_back(chunk);
    }
    return chunks;
}

std::vector<u32> MissingChunks(const std::vector<u32>& whole, const std::vector<u32>& held)
{
    std::vector<u32> missing;
    std::set_difference(whole.begin(), whole.end(), held.begin(), held.end(), std::back_inserter(missing));
    return missing;
}

struct ChunkRange {
    u64 offset, size;
};

ChunkRange RangeForChunks(const std::vector<u32>& chunks, u32 ranks, u64 count)
{
    const auto length = chunks.size();
    Check(length != 0 && (length & (length - 1)) == 0, "ownership is not a power-of-two range");
    Check(
        chunks.front() % length == 0 && chunks.back() - chunks.front() + 1 == length,
        "ownership is not aligned and contiguous");
    const auto first = chunks.front() * (count / ranks);
    const auto end = chunks.back() + 1 == ranks ? count : (chunks.back() + 1) * (count / ranks);
    return {first * sizeof(int32_t), (end - first) * sizeof(int32_t)};
}

void CheckSlice(const std::vector<DataSlice>& slices, const void* base, u64 offset, u64 size)
{
    Check(slices.size() == 1, "exchange is not one contiguous slice");
    const auto& slice = slices[0];
    Check(
        reinterpret_cast<uintptr_t>(slice.addr_) + slice.offset_ == reinterpret_cast<uintptr_t>(base) + offset,
        "incorrect exchange address or offset");
    Check(slice.size_ == size && slice.count_ == size / sizeof(int32_t), "incorrect exchange extent");
}

void CheckSchedule(
    const std::vector<RankBuffers>& buffers, const std::vector<u32>& rankList, u32 rank, u32 k, u64 count,
    u64 loopCount)
{
    u32 n = 0;
    const u32 ranks = static_cast<u32>(rankList.size());
    while ((1U << n) < ranks)
        ++n;
    std::vector<const Task*> exchanges;
    for (const auto& task : queues[rank]) {
        if (task.kind != TaskKind::COPY && task.kind != TaskKind::REDUCE)
            exchanges.push_back(&task);
    }
    const auto loops = (count + loopCount - 1) / loopCount;
    Check(exchanges.size() == loops * (n + k), "incorrect n+k exchange count");
    const auto& info = buffers[rank].data.buffInfo;
    size_t cursor = 0;
    for (u64 processed = 0; processed < count; processed += loopCount) {
        const auto current = std::min(loopCount, count - processed);
        auto checkExchange = [&](TaskKind kind, u32 step, const std::vector<u32>& sent,
                                 const std::vector<u32>& received, bool staging, bool firstInput, bool lastOutput) {
            const auto& task = *exchanges.at(cursor++);
            const auto peerIndex = rank ^ (1U << step);
            Check(task.kind == kind, "incorrect phase read/write/reduce operation");
            Check(
                task.sendPeer == rankList.at(peerIndex) && task.recvPeer == rankList.at(peerIndex),
                "peer does not match the single-bit XOR distance");
            const auto tx = RangeForChunks(sent, ranks, current);
            const auto rx = RangeForChunks(received, ranks, current);
            const auto& peerInfo = buffers[peerIndex].data.buffInfo;
            const auto stageOffset = staging ? current * sizeof(int32_t) : 0;
            const auto& slices = task.exchangeSlices;
            CheckSlice(
                slices.txSlicesList_.srcSlices_, firstInput ? info.inputPtr : info.hcclBuff.addr,
                (firstInput ? info.inBuffBaseOff + processed * sizeof(int32_t) : info.hcclBuffBaseOff) + tx.offset,
                tx.size);
            CheckSlice(
                slices.txSlicesList_.dstSlices_, peerInfo.hcclBuff.addr,
                peerInfo.hcclBuffBaseOff + stageOffset + tx.offset, tx.size);
            CheckSlice(
                slices.rxSlicesList_.srcSlices_, peerInfo.hcclBuff.addr,
                peerInfo.hcclBuffBaseOff + stageOffset + rx.offset, rx.size);
            CheckSlice(
                slices.rxSlicesList_.dstSlices_, lastOutput ? info.outputPtr : info.hcclBuff.addr,
                (lastOutput ? info.outBuffBaseOff + processed * sizeof(int32_t) : info.hcclBuffBaseOff + stageOffset)
                    + rx.offset,
                rx.size);
        };
        auto held = OwnedChunks(rank, n, 0);
        const bool inputIsCcl = reinterpret_cast<uintptr_t>(info.inputPtr) + info.inBuffBaseOff
                                == reinterpret_cast<uintptr_t>(info.hcclBuff.addr) + info.hcclBuffBaseOff;
        for (u32 step = 0; step < k; ++step) {
            auto kept = OwnedChunks(rank, n, step + 1);
            checkExchange(
                TaskKind::WRITE_REDUCE, step, MissingChunks(held, kept), kept, false, step == 0 && !inputIsCcl, false);
            held = kept;
        }
        for (u32 step = k; step < n; ++step)
            checkExchange(TaskKind::WRITE, step, held, held, true, false, false);
        const bool outputIsCcl = reinterpret_cast<uintptr_t>(info.outputPtr) + info.outBuffBaseOff
                                 == reinterpret_cast<uintptr_t>(info.hcclBuff.addr) + info.hcclBuffBaseOff;
        for (u32 step = k; step > 0; --step) {
            auto expanded = OwnedChunks(rank, n, step - 1);
            checkExchange(
                step == 1 ? TaskKind::READ : TaskKind::WRITE, step - 1, held, MissingChunks(expanded, held), false,
                false, step == 1 && info.outBuffType == BufferType::OUTPUT && !outputIsCcl);
            held = expanded;
        }
        Check(
            held.size() == ranks && held.front() == 0 && held.back() == ranks - 1,
            "schedule does not close to [0, ranks)");
    }
    Check(cursor == exchanges.size(), "unverified exchange remains");
}

void RunCase(
    u32 ranks, u32 k, u64 count, Layout layout, u64 loopCount, HcclReduceOp op, const ExecutionSettings& settings = {})
{
    caseName = "p=" + std::to_string(ranks) + " k=" + std::to_string(k) + " count=" + std::to_string(count)
               + " layout=" + std::to_string(static_cast<int>(layout)) + " loop=" + std::to_string(loopCount)
               + " mode=" + std::to_string(static_cast<int>(settings.opMode))
               + " symmetric=" + std::to_string(settings.supportSymmetricMemory)
               + " remote=" + std::to_string(settings.enableRemoteMemAccess)
               + " executor=" + std::to_string(settings.useExecutor) + " auto=" + std::to_string(settings.automatic);
    if (settings.automatic)
        Check(unsetenv("HCCL_HDD_K_OVERRIDE") == 0, "unsetenv failed");
    else
        SetEnv("HCCL_HDD_K_OVERRIDE", std::to_string(k));
    queues.assign(ranks, {});
    copiedBytes.assign(ranks, 0);
    readCalls.assign(ranks, 0);
    std::vector<RankBuffers> buffers(ranks);
    std::vector<u32> rankList(ranks);
    for (u32 rank = 0; rank < ranks; ++rank)
        rankList[rank] = (rank * 3 + 1) % ranks;
    OpParam param;
    param.inputSize = count * sizeof(int32_t);
    param.DataDes.count = count;
    param.reduceType = op;
    param.opMode = settings.opMode;
    param.supportSymmetricMemory = settings.supportSymmetricMemory;
    for (u32 rank = 0; rank < ranks; ++rank) {
        auto& buffer = buffers[rank];
        buffer.data.enableRemoteMemAccess = settings.enableRemoteMemAccess;
        buffer.input.assign(IO_BASE + count + GUARD, POISON);
        buffer.output.assign(IO_BASE + count + GUARD, POISON);
        buffer.ccl.assign(
            CCL_BASE + 2 * loopCount + count + 2 * GUARD
                + (settings.extraCclBytes + sizeof(int32_t) - 1) / sizeof(int32_t),
            POISON);
        auto& info = buffer.data.buffInfo;
        info.inputPtr = layout == Layout::INPUT_CCL ? buffer.ccl.data() : buffer.input.data();
        info.inBuffBaseOff = (layout == Layout::INPUT_CCL ? CCL_BASE : IO_BASE) * sizeof(int32_t);
        info.outputPtr = buffer.output.data();
        info.outBuffBaseOff = IO_BASE * sizeof(int32_t);
        if (layout == Layout::IN_PLACE) {
            info.outputPtr = info.inputPtr;
        } else if (layout == Layout::OUTPUT_CCL || (layout == Layout::MIXED_OUTPUT_CCL && rank % 2 == 0)) {
            info.outputPtr = buffer.ccl.data();
            info.outBuffBaseOff = CCL_BASE * sizeof(int32_t);
        } else if (layout == Layout::OUTPUT_CCL_OFFSET) {
            info.outputPtr = buffer.ccl.data();
            info.outBuffBaseOff = (CCL_BASE + 2 * loopCount + GUARD) * sizeof(int32_t);
        }
        info.outBuffType = layout == Layout::NON_OUTPUT ? BufferType::HCCL_BUFFER : BufferType::OUTPUT;
        info.hcclBuff = {buffer.ccl.data(), buffer.ccl.size() * sizeof(int32_t)};
        info.hcclBuffBaseOff = CCL_BASE * sizeof(int32_t);
        auto* input = static_cast<int32_t*>(info.inputPtr) + info.inBuffBaseOff / sizeof(int32_t);
        for (u64 i = 0; i < count; ++i)
            input[i] = InputValue(rank, i);
        buffer.resource.threads = {rank};
        buffer.algorithm
            = std::make_unique<InsTempAllReduceHDDK>(param, rankList[rank], std::vector<std::vector<u32>>{rankList});
        Check(
            buffer.algorithm->Describe().find(", k " + std::to_string(k)) != std::string::npos,
            "unexpected selected factor");
    }
    const auto scratchMultiple = buffers[0].algorithm->CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT);
    const auto workspaceSize = scratchMultiple * loopCount * sizeof(int32_t) + settings.extraCclBytes;
    for (u32 rank = 0; rank < ranks; ++rank) {
        for (u32 peer = 0; peer < ranks; ++peer) {
            ChannelInfo channel;
            channel.remoteCclMem = {buffers[peer].ccl.data(), buffers[peer].ccl.size() * sizeof(int32_t)};
            channel.protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
            channel.remoteRank = rankList[peer];
            if (settings.useExecutor)
                channel.remoteCclMem = {buffers[peer].ccl.data() + CCL_BASE, workspaceSize};
            buffers[rank].resource.channels[rankList[peer]] = {channel};
        }
    }
    if (settings.useExecutor) {
        for (u32 rank = 0; rank < ranks; ++rank) {
            auto& buffer = buffers[rank];
            const auto& info = buffer.data.buffInfo;
            auto rankParam = param;
            rankParam.inputPtr = static_cast<int32_t*>(info.inputPtr) + info.inBuffBaseOff / sizeof(int32_t);
            rankParam.outputPtr = static_cast<int32_t*>(info.outputPtr) + info.outBuffBaseOff / sizeof(int32_t);
            rankParam.outputSize = rankParam.inputSize;
            AlgResourceCtxSerializable resources;
            resources.threads = {rank};
            resources.cclMem = {buffer.ccl.data() + CCL_BASE, workspaceSize};
            resources.topoInfo.userRank = rankList[rank];
            resources.topoInfo.userRankSize = ranks;
            resources.algHierarchyInfo.infos = {{rankList}};
            resources.channels.resize(1);
            for (const auto& peer : buffer.resource.channels)
                resources.channels[0].insert(resources.channels[0].end(), peer.second.begin(), peer.second.end());
            std::unique_ptr<InsCollAlgBase> executor(CreateAicpuAllReduceSoleHDDK());
            Check(executor->Orchestrate(rankParam, resources) == HCCL_SUCCESS, "Orchestrate failed");
        }
    } else if (count == 0) {
        for (auto& buffer : buffers)
            Check(
                buffer.algorithm->KernelRun(param, buffer.data, buffer.resource) == HCCL_SUCCESS,
                "empty KernelRun failed");
    }
    for (u64 processed = 0; !settings.useExecutor && processed < count; processed += loopCount) {
        for (auto& buffer : buffers) {
            auto data = buffer.data;
            data.count = std::min(loopCount, count - processed);
            data.sliceSize = data.count * sizeof(int32_t);
            data.tailSize = data.sliceSize;
            data.buffInfo.inBuffBaseOff += processed * sizeof(int32_t);
            data.buffInfo.outBuffBaseOff += processed * sizeof(int32_t);
            Check(buffer.algorithm->KernelRun(param, data, buffer.resource) == HCCL_SUCCESS, "KernelRun failed");
        }
    }
    for (u32 rank = 0; rank < ranks; ++rank) {
        u64 expectedCopies = 0;
        for (u64 processed = 0; processed < count; processed += loopCount) {
            const auto current = std::min(loopCount, count - processed);
            const auto lowHalf = (current / ranks) * (ranks / 2);
            const auto retained = rank % 2 == 0 ? lowHalf : current - lowHalf;
            const bool outputCcl
                = layout == Layout::OUTPUT_CCL || (layout == Layout::MIXED_OUTPUT_CCL && rank % 2 == 0);
            if (ranks == 1) {
                expectedCopies += current;
                continue;
            }
            expectedCopies += layout == Layout::INPUT_CCL ? 0 : (k > 0 ? retained : current);
            expectedCopies += outputCcl ? 0 : (k > 0 && layout != Layout::NON_OUTPUT ? retained : current);
        }
        Check(copiedBytes[rank] == expectedCopies * sizeof(int32_t), "unexpected local-copy payload");
        const auto expectedReads = k > 0 ? (count + loopCount - 1) / loopCount : 0;
        Check(readCalls[rank] == expectedReads, "unexpected final-step read count");
        CheckSchedule(buffers, rankList, rank, k, count, loopCount);
    }
    ExecuteQueues();
    for (u32 rank = 0; rank < ranks; ++rank) {
        const auto& info = buffers[rank].data.buffInfo;
        const auto* output = static_cast<int32_t*>(info.outputPtr) + info.outBuffBaseOff / sizeof(int32_t);
        for (u64 i = 0; i < count; ++i) {
            int32_t expected = InputValue(0, i);
            for (u32 peer = 1; peer < ranks; ++peer)
                expected = Reduce(expected, InputValue(peer, i), op);
            Check(output[i] == expected, "incorrect AllReduce result");
            if (layout != Layout::IN_PLACE && layout != Layout::INPUT_CCL)
                Check(buffers[rank].input[IO_BASE + i] == InputValue(rank, i), "input modified");
        }
        Check(
            std::all_of(buffers[rank].ccl.begin(), buffers[rank].ccl.begin() + CCL_BASE, IsPoison),
            "CCL prefix overwritten");
        Check(
            std::all_of(buffers[rank].ccl.end() - GUARD, buffers[rank].ccl.end(), IsPoison), "CCL suffix overwritten");
        for (const auto* memory : {&buffers[rank].input, &buffers[rank].output}) {
            Check(std::all_of(memory->begin(), memory->begin() + IO_BASE, IsPoison), "user prefix overwritten");
            Check(std::all_of(memory->end() - GUARD, memory->end(), IsPoison), "user suffix overwritten");
        }
    }
}

void TestAllReduce()
{
    u32 cases = 0;
    for (u32 n = 0; n <= 4; ++n) {
        const u32 ranks = 1U << n;
        for (u32 k = 0; k <= n; ++k) {
            for (u64 count : {0ULL, 1ULL, 7ULL, 16ULL, 37ULL, 128ULL}) {
                for (auto layout :
                     {Layout::SEPARATE, Layout::IN_PLACE, Layout::INPUT_CCL, Layout::OUTPUT_CCL,
                      Layout::MIXED_OUTPUT_CCL, Layout::OUTPUT_CCL_OFFSET, Layout::NON_OUTPUT}) {
                    RunCase(ranks, k, count, layout, std::max<u64>(count, 1), HCCL_REDUCE_SUM);
                    ++cases;
                }
            }
            for (auto op : {HCCL_REDUCE_SUM, HCCL_REDUCE_MIN, HCCL_REDUCE_MAX}) {
                RunCase(ranks, k, 259, Layout::SEPARATE, 64, op);
                RunCase(ranks, k, 259, Layout::IN_PLACE, 64, op);
                cases += 2;
            }
        }
    }
    RunCase(64, 3, 259, Layout::MIXED_OUTPUT_CCL, 259, HCCL_REDUCE_SUM);
    std::cout << "Passed " << cases + 1 << " AllReduce cases\n";
}

void TestExecutionModes()
{
    u32 cases = 0;
    for (auto opMode : {OpMode::OPBASE, OpMode::OFFLOAD}) {
        for (bool symmetric : {false, true}) {
            for (bool remoteAccess : {false, true}) {
                const ExecutionSettings settings{opMode, symmetric, remoteAccess};
                for (u32 k = 0; k <= 3; ++k) {
                    for (auto layout : {Layout::SEPARATE, Layout::IN_PLACE}) {
                        for (auto op : {HCCL_REDUCE_SUM, HCCL_REDUCE_MIN, HCCL_REDUCE_MAX}) {
                            // CCL-only channels must suffice for every mode, with unchanged copy traffic.
                            RunCase(8, k, 259, layout, 64, op, settings);
                            ++cases;
                        }
                    }
                }
            }
        }
    }
    std::cout << "Passed " << cases << " execution-mode cases\n";
}

void TestResourceRequests()
{
    u32 cases = 0;
    OpParam param;
    for (u32 n = 0; n <= 6; ++n) {
        const u32 ranks = 1U << n;
        std::vector<u32> rankList(ranks);
        for (u32 rank = 0; rank < ranks; ++rank)
            rankList[rank] = (rank * 3 + 1) % ranks;
        for (u32 k = 0; k <= n; ++k) {
            SetEnv("HCCL_HDD_K_OVERRIDE", std::to_string(k));
            for (u32 rank = 0; rank < ranks; ++rank) {
                caseName
                    = "CalcRes n=" + std::to_string(n) + " k=" + std::to_string(k) + " rank=" + std::to_string(rank);
                InsTempAllReduceHDDK algorithm(param, rankList[rank], {rankList});
                AlgResourceRequest request;
                TopoInfoWithNetLayerDetails topo;
                topo.userRank = rankList[rank];
                topo.userRankSize = ranks;
                request.slaveThreadNum = request.notifyNumOnMainThread = 7;
                request.notifyNumPerThread = {9};
                Check(algorithm.CalcRes(nullptr, param, &topo, request) == HCCL_SUCCESS, "CalcRes failed");
                Check(
                    request.slaveThreadNum == 0 && request.notifyNumOnMainThread == 0
                        && request.notifyNumPerThread.empty(),
                    "incorrect single-thread resource request");
                Check(request.channels.size() == 1 && request.channels[0].size() == n, "incorrect channel count");
                std::set<u32> peers;
                for (u32 step = 0; step < n; ++step) {
                    const auto peer = request.channels[0][step].remoteRank;
                    Check(
                        peer == rankList[rank ^ (1U << step)] && peer != rankList[rank],
                        "requested peer does not match XOR distance");
                    Check(peers.insert(peer).second, "duplicate peer request");
                }
                ++cases;
            }
        }
    }
    caseName = "invalid CalcRes";
    AlgResourceRequest request;
    TopoInfoWithNetLayerDetails topo;
    topo.userRankSize = 0;
    InsTempAllReduceHDDK empty(param, 0, {});
    Check(empty.CalcRes(nullptr, param, &topo, request) == HCCL_E_INTERNAL, "accepted empty rank list");
    topo.userRankSize = 3;
    InsTempAllReduceHDDK invalid(param, 0, {{0, 1, 2}});
    Check(invalid.CalcRes(nullptr, param, &topo, request) == HCCL_E_PARA, "accepted three ranks");
    topo.userRankSize = 2;
    topo.userRank = 3;
    InsTempAllReduceHDDK absent(param, 3, {{0, 1}});
    Check(absent.CalcRes(nullptr, param, &topo, request) == HCCL_E_PARA, "accepted absent local rank");
    std::cout << "Passed " << cases << " resource request cases\n";
}

void TestExecutorLoops()
{
    SetEnv("HCCL_HDD_K_POD_DIMENSIONS", "3");
    u32 cases = 0;
    ExecutionSettings settings;
    settings.useExecutor = true;
    for (u32 n = 0; n <= 6; ++n) {
        for (u32 k = 0; k <= n; ++k) {
            for (auto layout : {Layout::SEPARATE, Layout::IN_PLACE}) {
                settings.extraCclBytes = 0;
                RunCase(1U << n, k, 0, layout, 64, HCCL_REDUCE_SUM, settings);
                ++cases;
                for (auto op : {HCCL_REDUCE_SUM, HCCL_REDUCE_MIN, HCCL_REDUCE_MAX}) {
                    for (u64 count : {7ULL, 64ULL, 128ULL, 259ULL}) {
                        // Padding must be rounded away before computing the 64-element loop limit.
                        settings.extraCclBytes = count == 259 ? (k < n ? 2 : 1) * HCCL_MIN_SLICE_ALIGN - 1 : 0;
                        settings.opMode = count == 259 ? OpMode::OFFLOAD : OpMode::OPBASE;
                        settings.supportSymmetricMemory = layout == Layout::SEPARATE;
                        RunCase(1U << n, k, count, layout, 64, op, settings);
                        ++cases;
                    }
                }
            }
        }
    }
    settings.automatic = true;
    settings.extraCclBytes = 0;
    for (u32 n = 1; n <= 6; ++n) {
        for (u64 count : {259ULL, 4096ULL}) {
            const auto k = hdd_k_test::ReferenceFactor(n, count * sizeof(int32_t), 3);
            for (auto layout : {Layout::SEPARATE, Layout::IN_PLACE}) {
                RunCase(1U << n, k, count, layout, 64, HCCL_REDUCE_SUM, settings);
                ++cases;
            }
        }
    }
    caseName = "automatic factor reuse across loops";
    constexpr u64 largeCount = 524288, loopCount = 65536;
    const auto mixedK = hdd_k_test::ReferenceFactor(2, largeCount * sizeof(int32_t), 3);
    Check(
        mixedK == 1 && hdd_k_test::ReferenceFactor(2, loopCount * sizeof(int32_t), 3) == 0,
        "fixture does not distinguish whole-input selection from per-loop selection");
    for (auto layout : {Layout::SEPARATE, Layout::IN_PLACE}) {
        RunCase(4, mixedK, largeCount, layout, loopCount, HCCL_REDUCE_SUM, settings);
        ++cases;
    }
    std::cout << "Passed " << cases << " executor cases\n";
}

void TestExecutorZeroCapacity()
{
    caseName = "executor zero capacity";
    std::vector<int32_t> input(8, 1), output(8, POISON), scratch(16, POISON);
    OpParam param;
    param.inputPtr = input.data();
    param.outputPtr = output.data();
    param.DataDes.count = input.size();
    param.inputSize = param.outputSize = input.size() * sizeof(int32_t);
    AlgResourceCtxSerializable resources;
    resources.threads = {0};
    resources.topoInfo.userRankSize = 4;
    resources.algHierarchyInfo.infos = {{{0, 1, 2, 3}}};
    resources.channels.resize(1);
    for (u32 peer : {1U, 2U, 3U}) {
        ChannelInfo channel;
        channel.remoteRank = peer;
        channel.protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
        channel.remoteCclMem = {scratch.data(), scratch.size() * sizeof(int32_t)};
        resources.channels[0].push_back(channel);
    }
    for (u32 k : {0U, 2U}) {
        SetEnv("HCCL_HDD_K_OVERRIDE", std::to_string(k));
        const auto minimum = (k == 0 ? 2 : 1) * HCCL_MIN_SLICE_ALIGN;
        for (u64 size : {0ULL, 1ULL, 31ULL, 32ULL, 63ULL}) {
            if (size >= minimum)
                continue;
            resources.cclMem = {scratch.data(), size};
            queues.assign(4, {});
            copiedBytes.assign(4, 0);
            readCalls.assign(4, 0);
            std::unique_ptr<InsCollAlgBase> executor(CreateAicpuAllReduceSoleHDDK());
            Check(executor->Orchestrate(param, resources) == HCCL_E_INTERNAL, "accepted zero aligned capacity");
            Check(
                std::all_of(
                    queues.begin(), queues.end(),
                    [](const auto& queue) {
                        return queue.empty();
                    }),
                "zero-capacity rejection queued work");
        }
    }
}

void TestCostsAndErrors()
{
    caseName = "cost selection";
    CalcCostCoeffParam cost;
    cost.rankSize = 8;
    cost.portNum = {1};
    auto coefficients = InsTempAllReduceHDDK::CalcCostCoeff(cost);
    Check(
        coefficients.size() == 1 && std::fabs(coefficients[0].B * 1.4e12f - 1.0f) < 1e-6f,
        "incorrect copy coefficient");
    cost.rankSize = 0;
    Check(InsTempAllReduceHDDK::CalcCostCoeff(cost).empty(), "accepted zero ranks");
    cost.rankSize = 3;
    Check(InsTempAllReduceHDDK::CalcCostCoeff(cost).empty(), "accepted non-power-of-two ranks");
    cost.rankSize = 4;
    cost.portNum.clear();
    Check(InsTempAllReduceHDDK::CalcCostCoeff(cost).empty(), "accepted empty ports");
    Check(unsetenv("HCCL_HDD_K_OVERRIDE") == 0, "unsetenv failed");
    SetEnv("HCCL_HDD_K_POD_DIMENSIONS", "3");
    OpParam param;
    param.inputSize = 2 * 1024 * 1024;
    for (const auto* setting : {"", "invalid", "-1", "3", "2147483648"}) {
        SetEnv("HCCL_HDD_K_OVERRIDE", setting);
        InsTempAllReduceHDDK algorithm(param, 0, {{0, 1, 2, 3}});
        Check(algorithm.Describe().find(", k 1") != std::string::npos, "copy savings missing from auto selection");
    }
    SetEnv("HCCL_HDD_K_OVERRIDE", "0");
    InsTempAllReduceHDDK algorithm(param, 0, {{0, 1}});
    Check(algorithm.CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT) == 2, "doubling staging missing");
    std::vector<int32_t> input(8), output(8), scratch(16);
    TemplateDataParams data;
    data.count = 8;
    data.sliceSize = data.tailSize = 32;
    data.buffInfo.inputPtr = input.data();
    data.buffInfo.outputPtr = output.data();
    data.buffInfo.hcclBuff = {scratch.data(), 32};
    TemplateResource resource;
    resource.threads = {0};
    ChannelInfo channel;
    channel.protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
    channel.remoteRank = 1;
    channel.remoteCclMem = {scratch.data(), scratch.size() * sizeof(int32_t)};
    resource.channels[1] = {channel};
    caseName = "resource guards";
    Check(algorithm.KernelRun(param, data, resource) == HCCL_E_INTERNAL, "accepted insufficient staging");
    data.buffInfo.hcclBuff.size = scratch.size() * sizeof(int32_t);
    resource.threads.clear();
    Check(algorithm.KernelRun(param, data, resource) == HCCL_E_INTERNAL, "accepted missing thread");
    InsTempAllReduceHDDK invalid(param, 0, {{0, 1, 2}});
    resource.threads = {0};
    channel.remoteRank = 2;
    resource.channels[2] = {channel};
    Check(invalid.KernelRun(param, data, resource) == HCCL_E_PARA, "accepted non-power-of-two execution");
}

void TestExecutorGuards()
{
    caseName = "executor guards";
    std::unique_ptr<InsCollAlgBase> executor(CreateAicpuAllReduceSoleHDDK());
    OpParam param;
    param.opExecuteConfig = OpExecuteConfig::AICPU_TS;
    TopoInfoWithNetLayerDetails topo;
    // HddKRegistration checks the registered attributes. Exercise the callbacks here without CANN.
    const AlgAttrs attrs = GetAicpuAllReduceSoleHDDKAttrs();
    Check(attrs.op.opPriorityCheck != nullptr, "missing priority check");
    Check(attrs.topo.topoCustomCheck != nullptr, "missing topology guard");
    for (u32 ranks : {0U, 1U, 3U, 4U}) {
        topo.userRankSize = ranks;
        Check(attrs.topo.topoCustomCheck(&topo) == (ranks == 1 || ranks == 4), "incorrect topology rank check");
    }
    topo.userRankSize = 4;
    const char* name = "AicpuAllReduceSoleHDDK";
    for (const auto* setting : {"", "false", "TRUE", "1"}) {
        SetEnv("HCCL_EXPERIMENTAL_HDD_K", setting);
        Check(!attrs.op.opPriorityCheck(param, &topo), "prioritized disabled HDD(k)");
        Check(executor->CalcCostCoeff(nullptr, &topo, name, param).empty(), "accepted disabled feature");
    }
    SetEnv("HCCL_EXPERIMENTAL_HDD_K", "true");
    for (auto level :
         {DeterministicEnableLevel::DETERMINISTIC_ENABLE, DeterministicEnableLevel::DETERMINISTIC_STRICT}) {
        DlHcommFunction::GetInstance().deterministicLevel = static_cast<u8>(level);
        Check(executor->CalcCostCoeff(nullptr, &topo, name, param).empty(), "accepted deterministic mode");
    }
    DlHcommFunction::GetInstance().deterministicLevel = 0;
    const bool enabled = ops_hccl_experimental::IsHddKEnabled();
    Check(attrs.op.opPriorityCheck(param, &topo) == enabled, "incorrect HDD(k) priority");
    Check(executor->CalcCostCoeff(nullptr, &topo, name, param).empty() == !enabled, "incorrect enabled selection");
    topo.userRankSize = 3;
    Check(executor->CalcCostCoeff(nullptr, &topo, name, param).empty(), "accepted invalid rank count");
    topo.userRankSize = 4;
    param.opExecuteConfig = OpExecuteConfig::DEFAULT;
    Check(executor->CalcCostCoeff(nullptr, &topo, name, param).empty(), "accepted default execution engine");
    param.opExecuteConfig = OpExecuteConfig::HOSTCPU_TS;
    Check(executor->CalcCostCoeff(nullptr, &topo, name, param).empty(), "accepted non-AICPU configuration");
}

void TestBufferOverlap()
{
    using ops_hccl_experimental::detail::BuffersOverlap;
    caseName = "HDD(k) buffer overlap";
    std::vector<u8> bytes(16);
    const DataSlice range(bytes.data(), 4, 8, 8);
    const DataSlice tail(bytes.data() + 2, 9, 2, 2);
    const DataSlice adjacent(bytes.data() + 2, 10, 2, 2);
    const DataSlice empty(bytes.data(), 6, 0, 0);

    Check(BuffersOverlap(range, range), "missed identical slices");
    Check(BuffersOverlap(range, tail) && BuffersOverlap(tail, range), "missed one-byte overlap");
    Check(!BuffersOverlap(range, adjacent) && !BuffersOverlap(adjacent, range), "adjacent slices overlap");
    Check(!BuffersOverlap(range, empty) && !BuffersOverlap(empty, range), "empty slice overlaps");
}

void CheckExecutorBufferLayout(u64 inputOffset, u64 outputOffset, u64 count, HcclResult expected)
{
    caseName = "executor buffers input=" + std::to_string(inputOffset) + " output=" + std::to_string(outputOffset)
               + " count=" + std::to_string(count);
    std::vector<int32_t> memory(512);
    for (u64 i = 0; i < memory.size(); ++i)
        memory[i] = InputValue(0, i);
    const auto original = memory;
    queues.assign(1, {});
    copiedBytes.assign(1, 0);
    readCalls.assign(1, 0);
    OpParam param;
    param.inputPtr = memory.data() + inputOffset;
    param.outputPtr = memory.data() + outputOffset;
    param.DataDes.count = count;
    param.inputSize = param.outputSize = count * sizeof(int32_t);
    AlgResourceCtxSerializable resources;
    resources.cclMem = {memory.data() + 64, 16 * sizeof(int32_t)};
    resources.threads = {0};
    // A single-rank template isolates entry validation from peer communication.
    std::unique_ptr<InsCollAlgBase> executor(CreateAicpuAllReduceSoleHDDK());
    Check(executor->Orchestrate(param, resources) == expected, "unexpected buffer validation result");
    if (expected != HCCL_SUCCESS || count == 0) {
        Check(queues[0].empty(), "buffer validation queued work");
        Check(memory == original, "buffer validation modified memory");
        return;
    }
    ExecuteQueues();
    for (u64 i = 0; i < memory.size(); ++i) {
        const auto value
            = i >= outputOffset && i - outputOffset < count ? original[inputOffset + i - outputOffset] : original[i];
        Check(memory[i] == value, "executor copy corrupted data or guards");
    }
}

void TestExecutorBufferGuards()
{
    // The workspace occupies elements [64, 80), including unused and staging bytes.
    for (u64 offset : {62ULL, 64ULL, 65ULL, 76ULL, 78ULL}) {
        CheckExecutorBufferLayout(offset, 128, 4, HCCL_E_PARA);
        CheckExecutorBufferLayout(0, offset, 4, HCCL_E_PARA);
    }
    // Reject overlap appearing only in later loops, or a payload enclosing the workspace.
    for (u64 count : {68ULL, 100ULL}) {
        CheckExecutorBufferLayout(0, 200, count, HCCL_E_PARA);
        CheckExecutorBufferLayout(200, 0, count, HCCL_E_PARA);
    }
    for (u64 offset : {60ULL, 80ULL, 128ULL}) {
        CheckExecutorBufferLayout(offset, 200, 4, HCCL_SUCCESS);
        CheckExecutorBufferLayout(0, offset, 4, HCCL_SUCCESS);
    }
    CheckExecutorBufferLayout(0, 0, 4, HCCL_SUCCESS);
    CheckExecutorBufferLayout(0, 200, 32, HCCL_SUCCESS);
    CheckExecutorBufferLayout(64, 64, 0, HCCL_SUCCESS);
}

void TestPcieGuards()
{
    caseName = "PCIe topology selection";
    SetEnv("HCCL_EXPERIMENTAL_HDD_K", "true");
    DlHcommFunction::GetInstance().deterministicLevel = 0;
    std::unique_ptr<InsCollAlgBase> executor(CreateAicpuAllReduceSoleHDDK());
    OpParam param;
    param.opExecuteConfig = OpExecuteConfig::AICPU_TS;
    TopoInfoWithNetLayerDetails topo;
    topo.userRankSize = 8;
    topo.level0PcieMix = true;
    Check(
        executor->CalcCostCoeff(nullptr, &topo, "AicpuAllReduceSoleHDDK", param).empty(),
        "accepted PCIe-mixed topology");
    topo.level0PcieMix = false;
    Check(
        !executor->CalcCostCoeff(nullptr, &topo, "AicpuAllReduceSoleHDDK", param).empty(),
        "rejected non-PCIe topology");

    std::vector<int32_t> input(17, 1), output(17, POISON), scratch(34, POISON);
    param.inputSize = input.size() * sizeof(int32_t);
    param.DataDes.count = input.size();
    TemplateDataParams data;
    data.count = param.DataDes.count;
    data.sliceSize = data.tailSize = param.inputSize;
    data.buffInfo.inputPtr = input.data();
    data.buffInfo.outputPtr = output.data();
    data.buffInfo.hcclBuff = {scratch.data(), scratch.size() * sizeof(int32_t)};
    TemplateResource resource;
    resource.threads = {0};
    for (u32 k = 0; k <= 3; ++k) {
        SetEnv("HCCL_HDD_K_OVERRIDE", std::to_string(k));
        for (u32 pciePeer : {1U, 2U, 4U}) {
            caseName = "PCIe channel k=" + std::to_string(k) + " peer=" + std::to_string(pciePeer);
            queues.assign(1, {});
            copiedBytes.assign(1, 0);
            readCalls.assign(1, 0);
            for (u32 peer : {1U, 2U, 4U}) {
                ChannelInfo channel;
                channel.remoteCclMem = data.buffInfo.hcclBuff;
                channel.protocol
                    = peer == pciePeer ? CommProtocol::COMM_PROTOCOL_PCIE : CommProtocol::COMM_PROTOCOL_UB_CTP;
                resource.channels[peer] = {channel};
            }
            InsTempAllReduceHDDK algorithm(param, 0, {{0, 1, 2, 3, 4, 5, 6, 7}});
            Check(algorithm.KernelRun(param, data, resource) == HCCL_E_NOT_SUPPORT, "accepted PCIe channel");
            Check(queues[0].empty(), "PCIe rejection queued copies or communication");
        }
    }
}
} // namespace

namespace ops_hccl {
// Standalone stub. The registration tests link the implementation in topo_match_base_v2.cc.
bool IsPowerOfTwo(u32 value) { return value != 0 && (value & (value - 1)) == 0; }

DlHcommFunction& DlHcommFunction::GetInstance()
{
    static DlHcommFunction instance;
    return instance;
}
HcclResult LocalCopy(const ThreadHandle& thread, const DataSlice& src, const DataSlice& dst)
{
    const auto srcAddr = reinterpret_cast<uintptr_t>(Address(src));
    const auto dstAddr = reinterpret_cast<uintptr_t>(Address(dst));
    const auto distance = srcAddr < dstAddr ? dstAddr - srcAddr : srcAddr - dstAddr;
    Check(srcAddr == dstAddr || distance >= src.size_, "LocalCopy received partially overlapping ranges");
    queues.at(thread).push_back({TaskKind::COPY, {src}, {dst}});
    copiedBytes.at(thread) += src.size_;
    return HCCL_SUCCESS;
}
HcclResult
LocalReduce(const ThreadHandle& thread, const DataSlice& src, const DataSlice& dst, HcclDataType, HcclReduceOp op)
{
    queues.at(thread).push_back({TaskKind::REDUCE, {src}, {dst}, op});
    return HCCL_SUCCESS;
}
HcclResult SendRecvBatchWrite(const SendRecvInfo& info, const ThreadHandle& thread)
{
    const auto& slices = info.sendRecvSlices_.txSlicesList_;
    queues.at(thread).push_back(
        {TaskKind::WRITE, slices.srcSlices_, slices.dstSlices_, HCCL_REDUCE_SUM,
         info.sendRecvChannels_.txChannel_.remoteRank, info.sendRecvChannels_.rxChannel_.remoteRank,
         info.sendRecvSlices_});
    return HCCL_SUCCESS;
}
HcclResult SendRecvBatchWriteReduce(const SendRecvReduceInfo& info, const ThreadHandle& thread)
{
    const auto& slices = info.sendRecvSlices_.txSlicesList_;
    queues.at(thread).push_back(
        {TaskKind::WRITE_REDUCE, slices.srcSlices_, slices.dstSlices_, info.reduceType_,
         info.sendRecvChannels_.txChannel_.remoteRank, info.sendRecvChannels_.rxChannel_.remoteRank,
         info.sendRecvSlices_});
    return HCCL_SUCCESS;
}
HcclResult SendRecvBatchRead(const SendRecvInfo& info, const ThreadHandle& thread)
{
    const auto& slices = info.sendRecvSlices_.rxSlicesList_;
    queues.at(thread).push_back(
        {TaskKind::READ, slices.srcSlices_, slices.dstSlices_, HCCL_REDUCE_SUM,
         info.sendRecvChannels_.txChannel_.remoteRank, info.sendRecvChannels_.rxChannel_.remoteRank,
         info.sendRecvSlices_});
    ++readCalls.at(thread);
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

#ifdef HDD_K_USE_GTEST
TEST(HddK, ResultsAndCopyTraffic) { TestAllReduce(); }
TEST(HddK, ExecutionModes) { TestExecutionModes(); }
TEST(HddK, ResourceRequests) { TestResourceRequests(); }
TEST(HddK, ExecutorLoops) { TestExecutorLoops(); }
TEST(HddK, ExecutorZeroCapacity) { TestExecutorZeroCapacity(); }
TEST(HddK, CostsAndErrors) { TestCostsAndErrors(); }
TEST(HddK, ExecutorGuards) { TestExecutorGuards(); }
TEST(HddK, BufferOverlap) { TestBufferOverlap(); }
TEST(HddK, ExecutorBufferGuards) { TestExecutorBufferGuards(); }
TEST(HddK, PcieGuards) { TestPcieGuards(); }
#else
int main()
{
    try {
        TestAllReduce();
        hdd_k_test::RunModelTests();
        TestExecutionModes();
        TestResourceRequests();
        TestExecutorLoops();
        TestExecutorZeroCapacity();
        TestCostsAndErrors();
        TestExecutorGuards();
        TestBufferOverlap();
        TestExecutorBufferGuards();
        TestPcieGuards();
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
#endif

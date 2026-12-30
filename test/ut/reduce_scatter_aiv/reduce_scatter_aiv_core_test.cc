/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>
#include "aiv_reduce_scatter_local_tree_write.h"
#include "aiv_reduce_scatter_local_tree_corectrl.h"
#include "aiv_reduce_scatter_mesh_1d_bigdata.h"
#include "aiv_reduce_scatter_mesh_1d_bigdata_write.h"

namespace reduce_scatter_aiv_test {
namespace {

    // {持有flag的rank, flag槽位, tag}。同一槽位会在不同轮次以不同tag重复使用，故tag必须参与配对。
    using FlagKey = std::tuple<uint32_t, uint64_t, int32_t>;

    enum class KernelKind { LOCAL_TREE, BIG_DATA };

    struct Config {
        uint32_t ranks = 1;
        uint32_t blocks = 1;
        uint32_t launched = 0; // 实际启动核数, 0表示等于blocks
        uint64_t count = 1;    // 每rank分片元素个数
    };

    struct Scenario {
        Config cfg;
        uint64_t lenBytes = 0;
        uint64_t stride = 0;
        uint32_t launched = 0;
        bool pingpong = false;
    };

    Scenario MakeScenario(const Config& cfg, uint64_t elementBytes)
    {
        Scenario s;
        s.cfg = cfg;
        s.lenBytes = cfg.count * elementBytes;
        // 各peer分片之间留有空隙, 用于验证kernel使用用户传入的输入stride。
        s.stride = s.lenBytes + 64;
        s.launched = cfg.launched == 0 ? cfg.blocks : cfg.launched;
        s.pingpong = s.lenBytes <= DATA_LIMIT && cfg.ranks * s.lenBytes <= PINGPONG_TOTAL_DATA_LIMIT;
        return s;
    }

    // 在CPU上逐rank、逐核执行生产kernel入口，收集每个核的事件序列。
    template <typename T>
    std::vector<Trace> RunScenario(KernelKind kind, const Scenario& s)
    {
        std::vector<Trace> traces;
        traces.reserve(s.cfg.ranks * s.launched);
        for (uint32_t rank = 0; rank < s.cfg.ranks; ++rank) {
            for (uint32_t block = 0; block < s.launched; ++block) {
                traces.push_back(Trace{rank, block});
                currentTrace = &traces.back();
                if (kind == KernelKind::LOCAL_TREE) {
                    AivReduceScatterV2LocalTreeWrite<T>(
                        nullptr, Address(INPUT_BASE, rank), Address(OUTPUT_BASE, rank), rank, 0, s.cfg.ranks,
                        s.cfg.count, 0, 0, 0, 1, s.stride, s.stride, 1, 0, 0, s.cfg.blocks, true, nullptr, nullptr,
                        nullptr, 0, false, true, 0, 0);
                } else {
                    AivReduceScatterV2Mesh1DBigDataWrite<T>(
                        nullptr, Address(INPUT_BASE, rank), Address(OUTPUT_BASE, rank), rank, 0, s.cfg.ranks,
                        s.cfg.count, 0, 0, 0, 1, s.stride, s.stride, 1, 0, 0, s.cfg.blocks, true, nullptr, nullptr,
                        nullptr, 0, false, true, 0, 0);
                }
            }
        }
        currentTrace = nullptr;
        return traces;
    }

    // 按依赖顺序推进所有核的事件流: 只有{目标rank, 槽位, tag}已被记录过的WaitFlag才放行, 借此识别死锁与配对缺失。
    void ResolveFlagDependencies(
        const std::vector<Trace>& traces, uint32_t ranks, std::map<FlagKey, uint32_t>& writers,
        std::map<FlagKey, uint32_t>& readers)
    {
        std::set<FlagKey> recorded;
        std::vector<size_t> positions(traces.size(), 0);
        size_t remaining = 0;
        for (const auto& trace : traces) {
            remaining += trace.events.size();
        }
        while (remaining != 0) {
            bool progressed = false;
            for (size_t index = 0; index < traces.size(); ++index) {
                const auto& trace = traces[index];
                if (positions[index] == trace.events.size()) {
                    continue;
                }
                const auto& event = trace.events[positions[index]];
                const FlagKey key{event.target, event.slot, event.tag};
                if (event.kind == EventKind::WAIT) {
                    if (recorded.count(key) == 0) {
                        continue;
                    }
                    ++readers[key];
                } else if (event.kind == EventKind::RECORD) {
                    EXPECT_LT(event.target, ranks) << "record targets a rank outside the group";
                    EXPECT_EQ(++writers[key], 1u) << "the same {rank, slot, tag} flag is published twice";
                    recorded.insert(key);
                }
                ++positions[index];
                --remaining;
                progressed = true;
            }
            ASSERT_TRUE(progressed) << "unmatched flag dependencies would deadlock the kernel";
        }
    }

    // 每个rank的output必须被本次kernel完整且不重不漏地覆盖。
    void CheckOutputTiling(const std::vector<Trace>& traces, uint32_t ranks, uint64_t lenBytes)
    {
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            const uint64_t base = Address(OUTPUT_BASE, rank);
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            for (const auto& trace : traces) {
                if (trace.rank != rank) {
                    continue;
                }
                for (const auto& event : trace.events) {
                    if (event.kind != EventKind::COPY || event.bytes == 0) {
                        continue;
                    }
                    if (event.destination < base || event.destination >= base + lenBytes) {
                        continue;
                    }
                    EXPECT_LE(event.destination + event.bytes, base + lenBytes) << "output write exceeds its shard";
                    ranges.emplace_back(event.destination - base, event.destination - base + event.bytes);
                }
            }
            std::sort(ranges.begin(), ranges.end());
            ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
            uint64_t expect = 0;
            for (const auto& range : ranges) {
                EXPECT_EQ(range.first, expect) << "rank[" << rank << "] output has a gap or overlap";
                expect = range.second;
            }
            EXPECT_EQ(expect, lenBytes) << "rank[" << rank << "] output is not fully written";
        }
    }

    // 每次拷贝的源必须落在本rank的输入分片或某个rank的ccl缓冲内, 目的必须落在某个rank的ccl缓冲或本rank输出内。
    void CheckCopyRegions(const std::vector<Trace>& traces, const Scenario& s, uint64_t cclSpanBytes)
    {
        const auto& cfg = s.cfg;
        const uint64_t cclBegin = Address(CCL_BASE, 0);
        const uint64_t cclEnd = Address(CCL_BASE, cfg.ranks - 1) + cclSpanBytes;
        for (const auto& trace : traces) {
            const uint64_t myInput = Address(INPUT_BASE, trace.rank);
            const uint64_t myOutput = Address(OUTPUT_BASE, trace.rank);
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY) {
                    continue;
                }
                const bool fromInput = event.source >= myInput && event.source < myInput + cfg.ranks * s.stride;
                const bool fromCcl = event.source >= cclBegin && event.source < cclEnd;
                EXPECT_TRUE(fromInput || fromCcl)
                    << "copy from an address outside the rank input/ccl buffers: " << event.source;
                const bool toCcl = event.destination >= cclBegin && event.destination < cclEnd;
                const bool toOutput = event.destination >= myOutput && event.destination < myOutput + s.lenBytes;
                EXPECT_TRUE(toCcl || toOutput)
                    << "copy to an address outside the ccl buffers/output: " << event.destination;
            }
        }
    }

    // LocalTreeWrite的写语义入口: 逐peer直写前必须先做一次逐对端presync握手, 数据落地后再发布数据flag。
    void CheckLocalTreePush(const Trace& trace, const Scenario& s)
    {
        const uint32_t ranks = s.cfg.ranks;
        const uint32_t rank = trace.rank;
        const uint32_t peer = trace.block;
        ASSERT_GE(trace.events.size(), 5u);
        EXPECT_EQ(trace.events[0].kind, EventKind::RECORD);
        EXPECT_EQ(trace.events[0].target, peer);
        EXPECT_EQ(trace.events[0].slot, ranks + rank); // PreSyncFlagOffset(rank_)
        EXPECT_EQ(trace.events[1].kind, EventKind::WAIT);
        EXPECT_EQ(trace.events[1].target, rank);
        EXPECT_EQ(trace.events[1].slot, ranks + peer); // PreSyncFlagOffset(peerRank)
        EXPECT_EQ(trace.events[2].kind, EventKind::COPY);
        EXPECT_EQ(trace.events[2].source, Address(INPUT_BASE, rank) + static_cast<uint64_t>(peer) * s.stride);
        EXPECT_EQ(trace.events[2].destination, Address(CCL_BASE, peer) + (ranks + rank) * s.lenBytes);
        EXPECT_EQ(trace.events[2].bytes, s.lenBytes);
        EXPECT_EQ(trace.events[3].kind, EventKind::RECORD);
        EXPECT_EQ(trace.events[3].target, peer);
        EXPECT_EQ(trace.events[3].slot, rank); // 数据flag按源rank编号
        EXPECT_EQ(trace.events[4].kind, EventKind::WAIT);
        EXPECT_EQ(trace.events[4].target, rank);
        EXPECT_EQ(trace.events[4].slot, peer);
    }

    // 分片布局: cclBuf前R*len为原fetch区, [R*len, 2R*len)为各源rank的归约暂存区。
    void CheckLocalTree(const std::vector<Trace>& traces, const Scenario& s)
    {
        const uint32_t ranks = s.cfg.ranks;
        const bool enoughCore = s.cfg.blocks >= ranks;
        for (const auto& trace : traces) {
            EXPECT_EQ(trace.firstBarriers, 1u);
            EXPECT_EQ(trace.syncAlls, enoughCore ? 1u : 0u);
            EXPECT_EQ(trace.endBarriers, s.pingpong ? 0u : 1u);
            if (!enoughCore) {
                EXPECT_TRUE(trace.events.empty()) << "core copies without the minimum core count";
                continue;
            }
            if (trace.block >= ranks) {
                EXPECT_TRUE(trace.events.empty()) << "idle core copies data or touches flags";
                continue;
            }
            CheckLocalTreePush(trace, s);
        }
        CheckCopyRegions(traces, s, DOUBLE * ranks * s.lenBytes);
        if (enoughCore) {
            CheckOutputTiling(traces, ranks, s.lenBytes);
        }
    }

    // 核数预算与生产侧一致: stage1负责直写对端, stage2在本地做树形归约, 超出预算的核保持静默。
    struct BigDataBudget {
        uint64_t stageCoreNum = 0;
        uint64_t stage1CoreNum = 0;
        uint64_t stage2CoreNum = 0;
        uint64_t cutNum = 0;
    };

    BigDataBudget CalcBigDataBudget(uint32_t blocks, uint32_t ranks, uint64_t len)
    {
        BigDataBudget budget;
        budget.stageCoreNum = static_cast<uint64_t>(blocks) / ranks * ranks;
        if (budget.stageCoreNum < 2ULL * ranks) {
            return budget;
        }
        budget.stage1CoreNum = ranks;
        const uint64_t candidateProducerNum = 2ULL * ranks;
        if (budget.stageCoreNum >= candidateProducerNum + ranks) {
            const uint64_t candidateCutNum = (budget.stageCoreNum - candidateProducerNum) / ranks;
            const uint64_t nonEmptyPieceNum = std::min<uint64_t>(len, candidateCutNum);
            // 只有非空分片足以铺满两个producer时, 才把stage1核数翻倍。
            if (nonEmptyPieceNum >= 2ULL) {
                budget.stage1CoreNum = candidateProducerNum;
            }
        }
        budget.stage2CoreNum = budget.stageCoreNum - budget.stage1CoreNum;
        budget.cutNum = budget.stage2CoreNum / ranks;
        return budget;
    }

    void CheckBigData(const std::vector<Trace>& traces, const Scenario& s)
    {
        const uint32_t ranks = s.cfg.ranks;
        const BigDataBudget budget = CalcBigDataBudget(s.cfg.blocks, ranks, s.cfg.count);
        const bool enoughCore = budget.stageCoreNum >= 2ULL * ranks;
        const uint64_t cclStride = s.lenBytes * ranks;
        for (const auto& trace : traces) {
            EXPECT_EQ(trace.firstBarriers, 1u);
            EXPECT_EQ(trace.endBarriers, 1u);
            if (!enoughCore || trace.block >= budget.stageCoreNum) {
                EXPECT_TRUE(trace.events.empty()) << "core outside the budget copies data or touches flags";
                continue;
            }
            const bool producer = trace.block < budget.stage1CoreNum;
            const uint64_t peer = trace.block % ranks;
            for (const auto& event : trace.events) {
                if (event.kind == EventKind::COPY) {
                    if (producer) {
                        // stage1: 从本rank输入分片直写到对端cclOut区 [R*len, 2R*len)。
                        EXPECT_GE(event.destination, Address(CCL_BASE, peer) + cclStride);
                        EXPECT_LE(event.destination + event.bytes, Address(CCL_BASE, peer) + 2 * cclStride);
                        EXPECT_LE(
                            event.source + event.bytes, Address(INPUT_BASE, trace.rank) + peer * s.stride + s.lenBytes);
                        EXPECT_GT(event.bytes, 0u);
                    } else {
                        // stage2: 只读写本地cclOut区。
                        EXPECT_GE(event.source, Address(CCL_BASE, trace.rank) + cclStride);
                        EXPECT_LE(event.source + event.bytes, Address(CCL_BASE, trace.rank) + 2 * cclStride);
                    }
                } else {
                    EXPECT_LT(event.slot, budget.stage2CoreNum) << "flag slot outside the data-ready area";
                }
            }
        }
        CheckCopyRegions(traces, s, 2 * ranks * s.lenBytes);
        if (enoughCore) {
            CheckOutputTiling(traces, ranks, s.lenBytes);
        }
    }

    template <typename T>
    void Validate(KernelKind kind, const Config& config)
    {
        const Scenario s = MakeScenario(config, sizeof(T));
        SCOPED_TRACE(
            ::testing::Message() << "ranks=" << config.ranks << " blocks=" << config.blocks << " launched="
                                 << s.launched << " count=" << config.count << " elementBytes=" << sizeof(T));
        const auto traces = RunScenario<T>(kind, s);
        if (kind == KernelKind::LOCAL_TREE) {
            CheckLocalTree(traces, s);
        } else {
            CheckBigData(traces, s);
        }
        std::map<FlagKey, uint32_t> writers;
        std::map<FlagKey, uint32_t> readers;
        ResolveFlagDependencies(traces, config.ranks, writers, readers);
        if (kind == KernelKind::BIG_DATA) {
            // 大数据量的每个数据就绪flag都必须被consumer消费, 否则说明有分片漏归约。
            for (const auto& writer : writers) {
                EXPECT_NE(readers.count(writer.first), 0u) << "recorded flag is never consumed";
            }
        }
    }

    TEST(ReduceScatterAivCoreTest, LocalTreeWriteCoversOutputForEveryRankSize)
    {
        for (uint32_t ranks : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
            Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{ranks, ranks, 0, 64});
            Validate<uint8_t>(KernelKind::LOCAL_TREE, Config{ranks, ranks, 0, 4097});
        }
    }

    TEST(ReduceScatterAivCoreTest, LocalTreeWriteIdleCoresStaySilent)
    {
        for (uint32_t extra : {1u, 3u, 8u}) {
            Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{4, 4 + extra, 0, 64});
            Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{8, 8 + extra, 0, 64});
        }
        // 物理核数大于算子核数(SK满核启动)时, 超出算子核数的核不参与flag收发。
        Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{8, 8, 32, 64});
    }

    TEST(ReduceScatterAivCoreTest, LocalTreeWriteNeedsRankSizeCores)
    {
        for (uint32_t blocks : {1u, 2u, 3u}) {
            Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{8, blocks, 0, 64});
        }
        Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{4, 3, 0, 64});
    }

    TEST(ReduceScatterAivCoreTest, LocalTreeWriteHandlesPingpongBoundary)
    {
        const uint64_t limitCount = DATA_LIMIT / sizeof(uint32_t);
        // 单分片刚好达到/超过DATA_LIMIT: 前者仍走pingpong, 后者必须BarrierAll兜底。
        Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{8, 8, 0, limitCount});
        Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{8, 8, 0, limitCount + 1});
        // 单分片满足DATA_LIMIT, 但全局数据量超过PINGPONG_TOTAL_DATA_LIMIT时同样退出pingpong。
        Validate<uint32_t>(KernelKind::LOCAL_TREE, Config{32, 32, 0, limitCount});
    }

    TEST(ReduceScatterAivCoreTest, BigDataWriteSplitsProducerAndConsumerStages)
    {
        for (uint32_t ranks : {2u, 3u, 4u, 5u, 8u}) {
            for (uint32_t multiple = 2u; multiple <= 4u; ++multiple) {
                Validate<uint32_t>(KernelKind::BIG_DATA, Config{ranks, ranks * multiple, 0, 257});
            }
        }
        // 单字节类型下len较大, 保证双producer分支被覆盖。
        Validate<uint8_t>(KernelKind::BIG_DATA, Config{4, 16, 0, 1024});
    }

    template <typename T>
    std::vector<Trace> RunBigDataRead(const Scenario& s)
    {
        std::vector<Trace> traces;
        traces.reserve(s.cfg.ranks * s.launched);
        for (uint32_t rank = 0; rank < s.cfg.ranks; ++rank) {
            for (uint32_t block = 0; block < s.launched; ++block) {
                traces.push_back(Trace{rank, block});
                currentTrace = &traces.back();
                AivReduceScatterV2Mesh1DBigData<T>(
                    nullptr, Address(INPUT_BASE, rank), Address(OUTPUT_BASE, rank), rank, 0, s.cfg.ranks, s.cfg.count,
                    0, 0, 0, 1, s.stride, s.stride, 1, 0, 0, s.cfg.blocks, true, nullptr, nullptr, nullptr, 0, false,
                    true, 0, 0);
            }
        }
        currentTrace = nullptr;
        return traces;
    }

    // 校验非对称 BigData 读语义的子段覆盖、槽位地址及 flag 配对
    template <typename T>
    void CheckBigDataRead(const std::vector<Trace>& traces, const Scenario& s)
    {
        const uint32_t ranks = s.cfg.ranks;
        const uint64_t lenBytes = s.lenBytes;
        const uint64_t cclStride = lenBytes * ranks;
        const uint64_t stageCoreNum = static_cast<uint64_t>(s.cfg.blocks) / ranks * ranks;
        const uint64_t stage1CoreNum = ranks;
        const uint64_t coreNumPerRank = stageCoreNum > stage1CoreNum ? (stageCoreNum - stage1CoreNum) / ranks : 0;
        struct Segment {
            uint64_t innerDisplsBytes = 0;
            uint64_t recvBytes = 0;
            bool hasSub = false;
            uint64_t subOffBytes = 0;
            uint64_t subCountBytes = 0;
            uint64_t stagingCount = 0;
        };
        std::map<std::pair<uint32_t, uint64_t>, std::pair<uint64_t, uint64_t>> groupBases;
        std::map<std::pair<uint32_t, uint64_t>, std::vector<std::pair<uint64_t, uint64_t>>> partitions;
        for (const auto& trace : traces) {
            const bool isConsumer = coreNumPerRank != 0 && trace.block >= stage1CoreNum && trace.block < stageCoreNum;
            if (!isConsumer) {
                if (trace.block >= stageCoreNum) {
                    EXPECT_TRUE(trace.events.empty()) << "idle core must stay silent";
                }
                for (const auto& event : trace.events) {
                    EXPECT_FALSE(event.reduce) << "producer/idle core must not reduce";
                }
                continue;
            }
            const uint64_t blockIndex = trace.block - stage1CoreNum;
            const uint64_t targetRank = blockIndex / coreNumPerRank;
            const uint64_t coreIndex = blockIndex % coreNumPerRank;
            const uint64_t outputBase = Address(OUTPUT_BASE, trace.rank);
            const uint64_t cclBase = Address(CCL_BASE, trace.rank);
            const uint64_t cclOutBase = cclBase + cclStride;
            Segment seg;
            uint64_t directOutputs = 0;
            uint64_t reduceCount = 0;
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY) {
                    continue;
                }
                const bool toOutput = event.destination >= outputBase && event.destination < outputBase + lenBytes;
                const bool toCclOut = event.destination >= cclOutBase && event.destination < cclOutBase + cclStride;
                if (!event.reduce && toCclOut) {
                    bool srcFound = false;
                    for (uint32_t srcRank = 0; srcRank < ranks; ++srcRank) {
                        const uint64_t srcBase = Address(CCL_BASE, srcRank);
                        if (event.source < srcBase || event.source >= srcBase + cclStride) {
                            continue;
                        }
                        srcFound = true;
                        EXPECT_EQ(srcRank, targetRank) << "staging source rank mismatch";
                        const uint64_t sliceBegin = srcBase + trace.rank * lenBytes;
                        EXPECT_GE(event.source, sliceBegin);
                        EXPECT_LE(event.source + event.bytes, sliceBegin + lenBytes);
                        seg.innerDisplsBytes = event.source - sliceBegin;
                        seg.recvBytes = event.bytes;
                        ++seg.stagingCount;
                        EXPECT_EQ(event.destination, cclOutBase + targetRank * lenBytes + seg.innerDisplsBytes);
                        break;
                    }
                    EXPECT_TRUE(srcFound) << "staging copy source is not in cclIn";
                    continue;
                }
                if (toOutput) {
                    if (!event.reduce) {
                        ++directOutputs;
                        seg.hasSub = true;
                        seg.subOffBytes = event.destination - outputBase;
                        seg.subCountBytes = event.bytes;
                        EXPECT_EQ(event.source, cclOutBase + seg.subOffBytes) << "output must be copied from slot 0";
                    } else {
                        ++reduceCount;
                        EXPECT_TRUE(seg.hasSub) << "reduce output without initial copy";
                        EXPECT_EQ(event.destination - outputBase, seg.subOffBytes) << "reduce output offset mismatch";
                        EXPECT_EQ(event.bytes, seg.subCountBytes) << "reduce output size mismatch";
                        bool srcOk = false;
                        for (uint32_t srcSlot = 1; srcSlot < ranks; ++srcSlot) {
                            if (event.source == cclOutBase + srcSlot * lenBytes + seg.subOffBytes) {
                                srcOk = true;
                                break;
                            }
                        }
                        EXPECT_TRUE(srcOk) << "reduce output source slot mismatch";
                    }
                    continue;
                }
                if (event.reduce) {
                    ++reduceCount;
                    EXPECT_TRUE(seg.hasSub) << "reduce event without initial copy";
                    EXPECT_EQ(event.bytes, seg.subCountBytes) << "reduce segment size mismatch";
                    bool srcOk = false;
                    bool dstOk = false;
                    uint32_t srcSlot = 0;
                    uint32_t dstSlot = 0;
                    for (uint32_t slot = 1; slot < ranks; ++slot) {
                        const uint64_t slotAddr = cclOutBase + slot * lenBytes + seg.subOffBytes;
                        if (event.source == slotAddr) {
                            srcOk = true;
                            srcSlot = slot;
                        }
                        if (event.destination == slotAddr) {
                            dstOk = true;
                            dstSlot = slot;
                        }
                    }
                    EXPECT_TRUE(srcOk) << "reduce source slot mismatch";
                    EXPECT_TRUE(dstOk) << "reduce destination slot mismatch";
                    EXPECT_NE(srcSlot, dstSlot) << "reduce source and destination slots must differ";
                } else {
                    ADD_FAILURE() << "unexpected non-reduce copy destination";
                }
            }
            if (seg.stagingCount == 0) {
                EXPECT_TRUE(trace.events.empty()) << "consumer with empty segment must stay silent";
                continue;
            }
            EXPECT_EQ(seg.stagingCount, 1u) << "consumer must stage exactly one segment";
            if (seg.hasSub) {
                EXPECT_EQ(directOutputs, 1u) << "active sub-segment must copy slot0 to output once";
                EXPECT_EQ(reduceCount, static_cast<uint64_t>(ranks - 1)) << "tree fold count mismatch";
                EXPECT_GE(seg.subOffBytes, seg.innerDisplsBytes);
                EXPECT_LE(seg.subOffBytes + seg.subCountBytes, seg.innerDisplsBytes + seg.recvBytes);
                partitions[std::make_pair(trace.rank, coreIndex)].emplace_back(
                    seg.subOffBytes, seg.subOffBytes + seg.subCountBytes);
            } else {
                EXPECT_EQ(directOutputs, 0u);
                EXPECT_EQ(reduceCount, 0u);
            }
            const auto key = std::make_pair(trace.rank, coreIndex);
            const auto base = std::make_pair(seg.innerDisplsBytes, seg.recvBytes);
            if (groupBases.count(key) == 0) {
                groupBases[key] = base;
            } else {
                EXPECT_EQ(groupBases[key].first, base.first) << "core segment base mismatch";
                EXPECT_EQ(groupBases[key].second, base.second) << "core segment size mismatch";
            }
        }
        for (const auto& group : groupBases) {
            const uint64_t begin = group.second.first;
            const uint64_t end = begin + group.second.second;
            auto& ranges = partitions[group.first];
            std::sort(ranges.begin(), ranges.end());
            uint64_t expect = begin;
            for (const auto& range : ranges) {
                EXPECT_EQ(range.first, expect) << "sub-segment gap or overlap";
                expect = range.second;
            }
            EXPECT_EQ(expect, end) << "sub-segments do not cover the core segment";
        }
        CheckOutputTiling(traces, ranks, s.lenBytes);
        CheckCopyRegions(traces, s, 2 * ranks * s.lenBytes);
        std::map<FlagKey, uint32_t> writers;
        std::map<FlagKey, uint32_t> readers;
        ResolveFlagDependencies(traces, ranks, writers, readers);
        for (const auto& writer : writers) {
            EXPECT_NE(readers.count(writer.first), 0u) << "recorded flag is never consumed";
        }
    }

    template <typename T>
    void ValidateBigDataRead(const Config& config)
    {
        const Scenario s = MakeScenario(config, sizeof(T));
        const auto traces = RunBigDataRead<T>(s);
        CheckBigDataRead<T>(traces, s);
    }

    TEST(ReduceScatterAivCoreTest, BigDataReadReduceSubSegment)
    {
        // 覆盖 rankSize 2/4/5/8/9 及非整除长度、空分片、rankSize=1
        for (uint32_t ranks : {2u, 4u, 5u, 8u, 9u}) {
            ValidateBigDataRead<uint32_t>(Config{ranks, ranks * 4, 0, 257});
        }
        ValidateBigDataRead<uint32_t>(Config{4, 16, 0, 4097});
        ValidateBigDataRead<uint32_t>(Config{1, 8, 0, 4097});
        ValidateBigDataRead<uint32_t>(Config{4, 16, 0, 1});
        // blocks 非 rankSize 整数倍：16/17 号尾核空闲
        ValidateBigDataRead<uint32_t>(Config{4, 18, 0, 257});
        // 覆盖 int64_t/int8_t 元素宽度
        ValidateBigDataRead<int64_t>(Config{4, 16, 0, 4097});
        ValidateBigDataRead<int8_t>(Config{4, 16, 0, 4097});
    }

    TEST(ReduceScatterAivCoreTest, BigDataReadReduceSubSegmentHandlesUnalignedLen)
    {
        // 长度不能整除时，尾子段由最后一组承担，归约子段大小按实际切分结果校验。
        ValidateBigDataRead<uint32_t>(Config{4, 16, 0, 4097});
        ValidateBigDataRead<uint32_t>(Config{4, 16, 0, 100});
        ValidateBigDataRead<uint32_t>(Config{2, 8, 0, 4097});
    }

    TEST(ReduceScatterAivCoreTest, BigDataWriteDoubleProducerNeedsNonEmptyPieces)
    {
        // 分片数不足2时无法铺满双producer, stage1必须退回单producer。
        Validate<uint32_t>(KernelKind::BIG_DATA, Config{8, 32, 0, 1});
        Validate<uint32_t>(KernelKind::BIG_DATA, Config{8, 32, 0, 2});
        Validate<uint32_t>(KernelKind::BIG_DATA, Config{8, 32, 0, 257});
    }

    TEST(ReduceScatterAivCoreTest, BigDataWriteIdleCoresStaySilent)
    {
        // 核数向下取整到rankSize的整数倍, 尾部核不参与搬运与flag收发。
        for (uint32_t blocks : {9u, 11u, 13u, 17u, 20u, 24u, 30u, 31u, 32u}) {
            Validate<uint32_t>(KernelKind::BIG_DATA, Config{8, blocks, 0, 257});
        }
        Validate<uint32_t>(KernelKind::BIG_DATA, Config{4, 16, 48, 257});
    }

    TEST(ReduceScatterAivCoreTest, BigDataWriteNeedsAtLeastTwoCoresPerRank)
    {
        for (uint32_t blocks : {1u, 2u, 3u, 7u}) {
            Validate<uint32_t>(KernelKind::BIG_DATA, Config{8, blocks, 0, 257});
        }
        Validate<uint32_t>(KernelKind::BIG_DATA, Config{4, 6, 0, 257});
    }

    constexpr uintptr_t COUNTER_HEAD_ADDR = 0x500000000ULL;
    constexpr uintptr_t COUNTER_TAIL_ADDR = 0x500000004ULL;
    constexpr uintptr_t COUNTER_ADD_ONE_ADDR = 0x500000008ULL;

    GM_ADDR MakeCounterAddr(uintptr_t value) { return reinterpret_cast<GM_ADDR>(value); }

    void RunCounterEntry(
        uint32_t blocks, uint32_t block, GM_ADDR head, GM_ADDR tail, GM_ADDR addOne, bool enable, Trace& trace)
    {
        trace.block = block;
        currentTrace = &trace;
        AivReduceScatterV2LocalTreeWrite<uint32_t>(
            nullptr, Address(INPUT_BASE, 0), Address(OUTPUT_BASE, 0), 0, 0, 2, 1, 0, 0, 0, 1, 4, 4, 1, 0, 0, blocks,
            true, head, tail, addOne, sizeof(int32_t), enable, true, 0, 0);
        currentTrace = nullptr;
    }

    // corectrl 内核要求 numBlocks < rankSize，故用 blocks=1、rankSize=2 走 pingpong 分支
    void RunCoreCtrlCounterEntry(
        uint32_t blocks, uint32_t block, GM_ADDR head, GM_ADDR tail, GM_ADDR addOne, bool enable, Trace& trace)
    {
        trace.block = block;
        currentTrace = &trace;
        AivReduceScatterV2LocalTreeCoreCtrl<uint32_t>(
            nullptr, Address(INPUT_BASE, 0), Address(OUTPUT_BASE, 0), 0, 0, 2, 1, 0, 0, 0, 1, 4, 4, 1, 0, 0, blocks,
            true, head, tail, addOne, sizeof(int32_t), enable, true, 0, 0);
        currentTrace = nullptr;
    }

    TEST(ReduceScatterAivCoreTest, EntryCounterEnabled)
    {
        Trace trace{};
        RunCounterEntry(
            1, 0, MakeCounterAddr(COUNTER_HEAD_ADDR), MakeCounterAddr(COUNTER_TAIL_ADDR),
            MakeCounterAddr(COUNTER_ADD_ONE_ADDR), true, trace);
        EXPECT_EQ(trace.headCounters, 1u);
        EXPECT_EQ(trace.tailCounters, 1u);
        EXPECT_EQ(trace.syncBeforeTail, 1u); // 小数据 pingpong 尾部走 SyncBeforeTail
    }

    TEST(ReduceScatterAivCoreTest, EntryCounterDisabled)
    {
        Trace trace{};
        RunCounterEntry(1, 0, nullptr, nullptr, nullptr, false, trace);
        EXPECT_EQ(trace.headCounters, 0u);
        EXPECT_EQ(trace.tailCounters, 0u);
        EXPECT_EQ(trace.syncBeforeTail, 0u); // 计数关闭不同步，保持原 pingpong 语义
    }

    TEST(ReduceScatterAivCoreTest, CoreCtrlPingpongSyncBeforeTail)
    {
        Trace trace{};
        RunCoreCtrlCounterEntry(
            1, 0, MakeCounterAddr(COUNTER_HEAD_ADDR), MakeCounterAddr(COUNTER_TAIL_ADDR),
            MakeCounterAddr(COUNTER_ADD_ONE_ADDR), true, trace);
        EXPECT_EQ(trace.headCounters, 1u);
        EXPECT_EQ(trace.tailCounters, 1u);
        EXPECT_EQ(trace.syncBeforeTail, 1u); // 计数使能时 pingpong 尾部必须同步后再发 tail
    }

    TEST(ReduceScatterAivCoreTest, CoreCtrlPingpongSyncBeforeTailDisabled)
    {
        Trace trace{};
        RunCoreCtrlCounterEntry(1, 0, nullptr, nullptr, nullptr, false, trace);
        EXPECT_EQ(trace.headCounters, 0u);
        EXPECT_EQ(trace.tailCounters, 0u);
        EXPECT_EQ(trace.syncBeforeTail, 0u);
    }
} // namespace
} // namespace reduce_scatter_aiv_test

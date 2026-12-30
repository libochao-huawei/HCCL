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
#include <set>
#include <utility>
#include <vector>
#include "aiv_scatter_mesh_1d.h"
#include "aiv_mesh_1d_common.h"
#include "aiv_test_helpers.h"

namespace scatter_aiv_test {
namespace {

    struct Config {
        uint32_t ranks = 4;
        uint32_t blocks = 56;
        uint32_t root = 0;
        uint64_t len = 0;         // 每 rank 分片元素个数
        uint64_t sliceStride = 0; // 相邻输入分片字节步长，0 表示 len * sizeof(T)
    };

    uint64_t SliceStride(const Config& cfg, uint64_t elementBytes)
    {
        return cfg.sliceStride != 0 ? cfg.sliceStride : cfg.len * elementBytes;
    }

    uint32_t ExpectedN(const Config& cfg) { return cfg.blocks / cfg.ranks; }

    bool ExpectMultiCore(const Config& cfg, uint64_t elementBytes)
    {
        const uint32_t n = cfg.blocks / cfg.ranks;
        return cfg.blocks >= 2 * cfg.ranks
               && cfg.len * elementBytes >= static_cast<uint64_t>(n) * SCATTER_MIN_BYTES_PER_CORE;
    }

    // 在 CPU 上逐 rank、逐核执行 Scatter kernel 入口，收集每个核的拷贝与 flag 事件序列。
    template <typename T>
    std::vector<Trace> RunScatter(const Config& cfg)
    {
        std::vector<Trace> traces;
        traces.reserve(cfg.ranks * cfg.blocks);
        const uint64_t stride = SliceStride(cfg, sizeof(T));
        for (uint32_t rank = 0; rank < cfg.ranks; ++rank) {
            for (uint32_t block = 0; block < cfg.blocks; ++block) {
                traces.push_back(Trace{rank, block});
                currentTrace = &traces.back();
                AivScatterV2Mesh1D<T>(
                    nullptr, Address(INPUT_BASE, rank), Address(OUTPUT_BASE, rank), rank, 0, cfg.ranks, cfg.len, 4, 0,
                    cfg.root, 1, stride, stride, 1, 0, 0, cfg.blocks, true, nullptr, nullptr, nullptr, 0, false, false,
                    0, 0);
            }
        }
        currentTrace = nullptr;
        return traces;
    }

    // rank i 的 output 来自本卡 cclOut 对应偏移
    void CheckScatterResult(const std::vector<Trace>& traces, const Config& cfg, uint64_t elementBytes)
    {
        const uint64_t lenBytes = cfg.len * elementBytes;
        for (const auto& trace : traces) {
            const uint64_t base = Address(OUTPUT_BASE, trace.rank);
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY || event.bytes == 0) {
                    continue;
                }
                if (event.destination < base || event.destination >= base + lenBytes) {
                    continue;
                }
                const uint64_t offset = event.destination - base;
                const uint64_t expectSource = Address(CCL_BASE, trace.rank) + offset;
                EXPECT_EQ(event.source, expectSource)
                    << "rank[" << trace.rank << "] output segment comes from an unexpected ccl shard";
            }
        }
    }

    // 第一跳数据来源校验：写入目的 rank d 的 gmIn 的数据必须来自 root 输入中第 d 个分片的相同偏移。
    void CheckScatterSource(const std::vector<Trace>& traces, const Config& cfg, uint64_t elementBytes)
    {
        const uint64_t lenBytes = cfg.len * elementBytes;
        const uint64_t stride = SliceStride(cfg, elementBytes);
        const uint64_t rootInput = Address(INPUT_BASE, cfg.root);
        for (const auto& trace : traces) {
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY || event.bytes == 0) {
                    continue;
                }
                for (uint32_t targetRank = 0; targetRank < cfg.ranks; ++targetRank) {
                    const uint64_t base = Address(CCL_BASE, targetRank);
                    if (!RangeIn(event.destination, event.bytes, base, base + lenBytes)) {
                        continue;
                    }
                    const uint64_t offset = event.destination - base;
                    const uint64_t expectSource = rootInput + static_cast<uint64_t>(targetRank) * stride + offset;
                    EXPECT_EQ(event.source, expectSource)
                        << "gmIn of rank[" << targetRank << "] comes from an unexpected root input offset";
                    break;
                }
            }
        }
    }

    // 校验实际走入的路径（多核/原路径）、flag 槽位预算以及多核路径下的实际分段数 N。
    void CheckPathAndCoreUsage(const std::vector<Trace>& traces, const Config& cfg, uint64_t elementBytes)
    {
        const uint64_t lenBytes = cfg.len * elementBytes;
        const bool expectMulti = ExpectMultiCore(cfg, elementBytes);
        const uint32_t n = ExpectedN(cfg);
        const uint64_t dataFlagBase = static_cast<uint64_t>(cfg.ranks) * 3;
        const uint64_t maxSlot
            = static_cast<uint64_t>(cfg.ranks) * 3 + static_cast<uint64_t>(cfg.ranks) * std::max(n, 1u);
        bool hasMultiFlag = false;
        std::set<uint64_t> dataSlots;
        std::vector<uint32_t> outputCopyCount(cfg.ranks, 0);
        for (const auto& trace : traces) {
            if (expectMulti && trace.block >= cfg.ranks * n) {
                EXPECT_TRUE(trace.events.empty()) << "idle core must stay silent";
            }
            const uint64_t outBase = Address(OUTPUT_BASE, trace.rank);
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY) {
                    EXPECT_LT(event.slot, maxSlot) << "flag slot exceeds the layout budget";
                    if (event.slot >= dataFlagBase) {
                        hasMultiFlag = true;
                        dataSlots.insert(event.slot);
                    }
                    continue;
                }
                if (event.bytes > 0 && RangeIn(event.destination, event.bytes, outBase, outBase + lenBytes)) {
                    ++outputCopyCount[trace.rank];
                }
            }
        }
        EXPECT_EQ(hasMultiFlag, expectMulti) << "unexpected Scatter path selection";
        if (expectMulti) {
            EXPECT_EQ(dataSlots.size(), static_cast<size_t>(n))
                << "data flag slot count does not match the expected segment count N";
        }
        const uint32_t expectCopies = expectMulti ? n : 1u;
        for (uint32_t rank = 0; rank < cfg.ranks; ++rank) {
            EXPECT_EQ(outputCopyCount[rank], expectCopies)
                << "rank[" << rank << "] output copy count does not match the expected segment count N";
        }
    }

    template <typename T>
    void Validate(const Config& cfg)
    {
        constexpr uint64_t elementBytes = sizeof(T);
        SCOPED_TRACE(
            ::testing::Message() << "ranks=" << cfg.ranks << " blocks=" << cfg.blocks << " root=" << cfg.root
                                 << " len=" << cfg.len << " stride=" << SliceStride(cfg, elementBytes));
        const uint64_t lenBytes = cfg.len * elementBytes;
        const uint64_t stride = SliceStride(cfg, elementBytes);
        const auto traces = RunScatter<T>(cfg);
        CheckOutputTiling(traces, cfg.ranks, OUTPUT_BASE, lenBytes);
        CheckScatterResult(traces, cfg, elementBytes);
        CheckScatterSource(traces, cfg, elementBytes);
        CheckCopyRegions(
            traces, CopyRegionSpec{
                        cfg.ranks, cfg.root, Address(INPUT_BASE, cfg.root), static_cast<uint64_t>(cfg.ranks) * stride,
                        OUTPUT_BASE, lenBytes});
        CheckPathAndCoreUsage(traces, cfg, elementBytes);
        ResolveFlagDependencies(traces, cfg.ranks);
    }

    TEST(ScatterAivCoreTest, MultiCoreAndLegacyProduceIdenticalResult)
    {
        // 按 blocks/rankSize 覆盖 N=2/5/14/20 场景，root 覆盖 0/2/3。
        Validate<uint32_t>(Config{4, 8, 0, 131072, 0});
        Validate<uint32_t>(Config{4, 20, 2, 131072, 0});
        Validate<uint32_t>(Config{4, 56, 0, 131072, 0});
        Validate<uint32_t>(Config{4, 80, 3, 131072, 0});
        // 核数不足 2*rankSize 时即使数据量大，也必须回退原路径。
        Validate<uint32_t>(Config{4, 4, 0, 131072, 0});
        Validate<uint32_t>(Config{4, 7, 0, 131072, 0});
    }

    TEST(ScatterAivCoreTest, MultiCoreHandlesUnalignedTail)
    {
        // 分片长度非 32B 整数倍：尾段由最后一个核承担，N=2/5/14 均完整覆盖。
        Validate<uint32_t>(Config{4, 8, 0, 131073, 524320});
        Validate<uint32_t>(Config{4, 20, 1, 131073, 524320});
        Validate<uint32_t>(Config{4, 56, 3, 131073, 524320});
        // 每核分配 8KB 边界：N=14 时总字节数 114688B 走多核。
        Validate<uint32_t>(Config{4, 56, 0, 28672, 0});
    }

    TEST(ScatterAivCoreTest, MultiCoreHandlesUnalignedShardStride)
    {
        // 分片步长非 32B 对齐（524292B）时仍走多核路径，数据来源按实际步长校验。
        Validate<uint32_t>(Config{2, 8, 0, 131073, 0});
        Validate<uint32_t>(Config{2, 8, 0, 131073, 524320});
        // 每核分配不足 8KB（N=14 时总字节数 114684B）时回退原路径。
        Validate<uint32_t>(Config{4, 56, 0, 28671, 0});
    }

    TEST(ScatterAivCoreTest, MultiCoreHandlesRankSizeOneAndRootNonZero)
    {
        // rankSize=1 且满足多核条件时 root==rank，仍按 N 段执行两跳搬运。
        Validate<uint32_t>(Config{1, 8, 0, 131072, 0});
        // 多核路径下非零 root 的分片来源与 flag 槽位。
        Validate<uint32_t>(Config{4, 20, 3, 131072, 0});
        Validate<uint32_t>(Config{4, 56, 2, 131073, 524320});
    }

    TEST(ScatterAivCoreTest, LegacyHandlesTinyLenAndSmallData)
    {
        // 每核分配不足 8KB 的小包场景全部走原路径，len < 核数时仍完整覆盖输出。
        Validate<uint32_t>(Config{4, 56, 0, 1});
        Validate<uint32_t>(Config{4, 56, 2, 2});
        Validate<uint32_t>(Config{2, 56, 1, 1});
        Validate<uint32_t>(Config{4, 56, 1, 100});
        Validate<uint32_t>(Config{4, 56, 2, 4097});
        Validate<uint32_t>(Config{1, 56, 0, 4097});
        Validate<uint32_t>(Config{2, 56, 1, 4097});
        // blocks < rankSize 的原路径单核多 dstRank 回绕
        Validate<uint32_t>(Config{4, 2, 1, 100});
        Validate<uint32_t>(Config{4, 3, 2, 100});
        Validate<uint32_t>(Config{2, 1, 0, 100});
    }

    TEST(ScatterAivCoreTest, MultiCoreCoversOtherElementSizes)
    {
        // 覆盖 uint8_t/int64_t 多核分段
        Validate<uint8_t>(Config{4, 8, 0, 524288});
        Validate<uint8_t>(Config{4, 20, 1, 524289, 524320});
        Validate<int64_t>(Config{4, 20, 0, 65536});
        Validate<int64_t>(Config{4, 8, 2, 65537, 524320});
    }

    TEST(ScatterAivCoreTest, MultiCoreHandlesIdleTailBlocks)
    {
        // blocks 非 rankSize 整数倍：n=5，rankSize*n=20，20/21 核空闲
        Validate<uint32_t>(Config{4, 22, 0, 10240, 0});
    }

    TEST(ScatterAivHostGateTest, CalcNumBlocksRespectsDualDieGate)
    {
        EXPECT_EQ(ops_hccl::CalcScatterNumBlocks(4, 56, false), 4u);
        EXPECT_EQ(ops_hccl::CalcScatterNumBlocks(4, 56, true), 56u);
        EXPECT_EQ(ops_hccl::CalcScatterNumBlocks(4, 2, false), 2u);
        EXPECT_EQ(ops_hccl::CalcScatterNumBlocks(4, 0, true), 0u);
        EXPECT_EQ(ops_hccl::CalcScatterNumBlocks(1, 56, false), 1u);
    }

} // namespace
} // namespace scatter_aiv_test

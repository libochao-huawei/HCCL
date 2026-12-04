/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 算子层纯函数 UT (M2/M10): RS SplitV 融合切片校验/公式推导 + AllReduce 动态分段
// — 真实算子 TU 链接 (hcom_reduce_scatter_op.cc / hcom_all_reduce_op.cc),
// 上下文/引擎/通信入口经 stub 桩化, 布局函数以向量直测各分支与推导结果
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "hccl_custom_op.h"
#include "hcom_all_reduce_op.h"
#include "hcom_reduce_scatter_op.h"

using hccl::HcclOpState;

// ---------------------------------------------------------------------------
// DeriveFusedCracks: 按对齐槽位前缀和推导, 不依赖输入地址
// ---------------------------------------------------------------------------
TEST(FusedLayoutTest, DeriveCracksByFormula)
{
    std::vector<uint64_t> inBytes = {16, 32, 16, 32};
    std::vector<uint64_t> tensorSlotBytes = {512, 512, 512, 512};
    HcclOpState st;
    HcomReduceScatterOp::DeriveFusedCracks(inBytes, tensorSlotBytes, st);

    const std::vector<uint64_t> expectedOffsets = {16, 544, 1040, 1568};
    const std::vector<uint64_t> expectedSizes = {496, 480, 496, 480};
    EXPECT_EQ(expectedOffsets, st.crackOffsets);
    EXPECT_EQ(expectedSizes, st.crackSizes);
}

TEST(FusedLayoutTest, AlignedSlotsHaveNoCracks)
{
    std::vector<uint64_t> inBytes = {512, 1024, 512, 1024};
    HcclOpState st;
    HcomReduceScatterOp::DeriveFusedCracks(inBytes, inBytes, st);
    EXPECT_TRUE(st.crackOffsets.empty());
    EXPECT_TRUE(st.crackSizes.empty());
}

// ---------------------------------------------------------------------------
// ValidateFusedSliceSizes (校验 1): 同一 op 的各槽位切片字节数一致
// 布局: input[r*N+op], fusedOps=N, 槽位步长 = inBytes[op] … 校验各槽位对应切片相等
// ---------------------------------------------------------------------------
TEST(FusedLayoutTest, SliceSizesUniformSucceeds)
{
    // r-major 布局 input[r*N+op] (N=2, rankSize=3): op0 切片恒 128B, op1 恒 256B, 跨槽一致
    std::vector<uint64_t> inBytes = {128, 256, 128, 256, 128, 256};
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomReduceScatterOp::ValidateFusedSliceSizes(inBytes, 2, 3));
}

TEST(FusedLayoutTest, SliceSizeMismatchFails)
{
    // op1 的 rank2 切片 255B ≠ 同槽位其它 256B
    std::vector<uint64_t> inBytes = {128, 128, 128, 256, 256, 255};
    EXPECT_EQ(ge::GRAPH_FAILED, HcomReduceScatterOp::ValidateFusedSliceSizes(inBytes, 2, 3));
}

// ---------------------------------------------------------------------------
// HcomAllReduceOp::CalcBatchSlices: 动态路径按 CCL buffer 容量分段
// ---------------------------------------------------------------------------
namespace {
HcclOpState MakeStateWithCounts(const std::vector<uint64_t>& counts)
{
    HcclOpState st;
    st.inputCounts = counts;
    st.count = 0;
    for (uint64_t c : counts) {
        st.count += c;
    }
    return st;
}
} // namespace

TEST(CalcBatchSlicesTest, SingleInputFitsOneSlice)
{
    auto st = MakeStateWithCounts({100});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    ASSERT_EQ(1U, slices.size());
    EXPECT_EQ(1U, slices[0]);
}

TEST(CalcBatchSlicesTest, SplitAtCapacityBoundary)
{
    // 容量 400, 计数 {100,200,150,50}: 100+200=300 ≤400, +150 → 超 → 首 slice [2], 尾 slice [2]
    auto st = MakeStateWithCounts({100, 200, 150, 50});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    ASSERT_EQ(2U, slices.size());
    EXPECT_EQ(2U, slices[0]);
    EXPECT_EQ(2U, slices[1]);
}

TEST(CalcBatchSlicesTest, ExactCapacityStaysOneSlice)
{
    // 200+200 = 400 恰好等于容量 (<=) → 单 slice
    auto st = MakeStateWithCounts({200, 200});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    ASSERT_EQ(1U, slices.size());
    EXPECT_EQ(2U, slices[0]);
}

TEST(CalcBatchSlicesTest, SingleInputExceedsCapacityBecomesDirectSlice)
{
    // 4239 语义 (对照 lowering sliceIdx==0 分支): 单 input 超容独立成 slice(1) 直传, 不报错
    auto st = MakeStateWithCounts({401});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    ASSERT_EQ(1U, slices.size());
    EXPECT_EQ(1U, slices[0]);
}

TEST(CalcBatchSlicesTest, MidPositionOversizeFlushesPendingSlice)
{
    // 中位超容: else 分支 flush 前段({300}), pending=1, 尾部收口 push(size-sliceSum)
    // 300≤400 累入 sliceIdx=1; 500 超界 flush [1], sliceIdx 重置 1 待定; 末尾 push(2-1)=1
    auto st = MakeStateWithCounts({300, 500});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    ASSERT_EQ(2U, slices.size());
    EXPECT_EQ(1U, slices[0]);
    EXPECT_EQ(1U, slices[1]);
}

TEST(CalcBatchSlicesTest, ConsecutiveOversizeEachIndependent)
{
    // 连续超容: 首 100 走累加分支 (sliceIdx=1 待定), 两个 500 依次走 else 分支
    // flush 待定段再自身待定, 尾部收口补齐 — 覆盖中位超容的 flush+收口链
    auto st = MakeStateWithCounts({100, 500, 500});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    ASSERT_EQ(3U, slices.size());
    EXPECT_EQ(1U, slices[0]);
    EXPECT_EQ(1U, slices[1]);
    EXPECT_EQ(1U, slices[2]);
}

TEST(CalcBatchSlicesTest, OversizeThenSmallInputsSliceCorrectly)
{
    // 超容独立成 slice 后, 后续小 inputs 正常累积分段
    auto st = MakeStateWithCounts({500, 100, 200});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    // [500] 独立直传 + [100,200]=300≤400 同段
    ASSERT_EQ(2U, slices.size());
    EXPECT_EQ(1U, slices[0]);
    EXPECT_EQ(2U, slices[1]);
}

TEST(CalcBatchSlicesTest, ZeroCountInputsGroupWithOthers)
{
    // 0 计数输入混入: 与后续输入同 slice (自身不触发分段)
    auto st = MakeStateWithCounts({0, 300, 0, 300});
    std::vector<uint32_t> slices;
    EXPECT_EQ(ge::GRAPH_SUCCESS, HcomAllReduceOp::CalcBatchSlices(st, 400, slices));
    // 0+300=300 ≤400, +0 ≤400, +300 → 600 超 → 首 slice [3], 尾 slice [1]
    ASSERT_EQ(2U, slices.size());
    EXPECT_EQ(3U, slices[0]);
    EXPECT_EQ(1U, slices[1]);
}

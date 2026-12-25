/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "alg_template_base.h"

namespace ops_hccl {
namespace {

    TEST(AlignDownOrKeepTest, PreservesSubAlignmentBudgets)
    {
        EXPECT_EQ(AlignDownOrKeep(0, 128), 0U);
        EXPECT_EQ(AlignDownOrKeep(127, 128), 127U);
        EXPECT_EQ(AlignDownOrKeep(128, 128), 128U);
        EXPECT_EQ(AlignDownOrKeep(129, 128), 128U);
        EXPECT_EQ(AlignDownOrKeep(257, 0), 257U);
    }

    TEST(AlignDownOrKeepTest, DividesBeforeAligningScratchBlocks)
    {
        constexpr u64 bufferBytes = 1024 * 1024;
        EXPECT_EQ(CalcScratchBlockSize(bufferBytes, 10000, HCCL_MIN_SLICE_ALIGN), 104U);
        EXPECT_EQ(CalcScratchBlockSize(bufferBytes, 1250, HCCL_MIN_SLICE_ALIGN), 768U);
        EXPECT_EQ(CalcScratchBlockSize(255, 0, HCCL_MIN_SLICE_ALIGN), 255U);
        EXPECT_EQ(CalcScratchBlockSize(255, 2, 0), 127U);
        EXPECT_EQ(CalcScratchBlockSize(7, 8, HCCL_MIN_SLICE_ALIGN), 0U);
    }

    TEST(AlignDownOrKeepTest, ConcurrentTemplatesKeepSubAlignmentBlocks)
    {
        // 四卡并发按 2:3 分配暂存区，每个模板再按 4 个 rank 分块。首轮对齐成功仍可能在第二轮归零。
        constexpr u64 bufferBytes = 640;
        const u64 block = CalcScratchBlockSize(bufferBytes, 5, HCCL_MIN_SLICE_ALIGN);
        ASSERT_EQ(block, 128U);
        const u64 firstBytes = 2 * block;
        EXPECT_EQ(CalcScratchBlockSize(firstBytes, 4, HCCL_MIN_SLICE_ALIGN), 64U);
        EXPECT_EQ(CalcScratchBlockSize(bufferBytes - firstBytes, 4, HCCL_MIN_SLICE_ALIGN), 96U);
    }

    TEST(AlignDownOrKeepTest, Prefers4KThen128ThenRemainingBytes)
    {
        EXPECT_EQ(AlignDownTiered(8191, 4096, 128), 4096U);
        EXPECT_EQ(AlignDownTiered(4096, 4096, 128), 4096U);
        EXPECT_EQ(AlignDownTiered(4095, 4096, 128), 3968U);
        EXPECT_EQ(AlignDownTiered(128, 4096, 128), 128U);
        EXPECT_EQ(AlignDownTiered(127, 4096, 128), 127U);
        EXPECT_EQ(AlignDownTiered(0, 4096, 128), 0U);
        EXPECT_EQ(AlignDownTiered(255, 0, 128), 128U);
        EXPECT_EQ(AlignDownTiered(255, 4096, 0), 255U);
    }

    TEST(AlignDownOrKeepTest, NegotiationBufferFitsTenAndTwentyThousandRanks)
    {
        constexpr u64 bufferBytes = 1024 * 1024;
        EXPECT_EQ(AlignDownTiered(bufferBytes / 1250, AICPU_ALIGN_SIZE, HCCL_MIN_SLICE_ALIGN), 768U);
        EXPECT_EQ(AlignDownTiered(bufferBytes / 2500, AICPU_ALIGN_SIZE, HCCL_MIN_SLICE_ALIGN), 384U);
    }

    TEST(AlignDownOrKeepTest, NeverExceedsBudgetOrLosesLastCompleteElement)
    {
        for (u64 bytes : {8192, 32768, 65536, 131072, 1048576}) {
            for (u64 factor : {8, 16, 64, 128, 1250, 2500}) {
                const u64 budget = bytes / factor;
                const u64 block = AlignDownTiered(budget, AICPU_ALIGN_SIZE, HCCL_MIN_SLICE_ALIGN);
                EXPECT_LE(block * factor, bytes);
                for (u64 elementBytes : {1, 2, 4, 8, 16}) {
                    EXPECT_EQ(block / elementBytes > 0, budget >= elementBytes);
                }
            }
        }
    }

} // namespace
} // namespace ops_hccl

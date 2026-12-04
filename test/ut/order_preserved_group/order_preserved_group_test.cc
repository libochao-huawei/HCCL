/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// PCIe 读布局 UT：scratch 乘数、槽位步长、发送区基址。

#include "gtest/gtest.h"
#include "ins_temp_reduce_scatter_order_preserved_group.h"

using namespace ops_hccl;

namespace {

constexpr u32 TEST_RANK_SIZE = 4;

class OrderPreservedGroupPcieTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        template_.templateRankSize_ = TEST_RANK_SIZE;
        template_.SetPcieMode(false);
    }

    // outputOffsets 线性排布，末槽可更大
    void SetLayout(u64 base, u64 stride, const std::vector<u64>& sizes)
    {
        MemBlockInfo info;
        for (u32 i = 0; i < sizes.size(); i++) {
            info.outputOffsets.push_back(base + i * stride);
            info.size.push_back(sizes[i]);
        }
        template_.SetMemBlockInfo(info);
    }

    InsTempReduceScatterOrderPreservedGroup template_;
};

TEST_F(OrderPreservedGroupPcieTest, ScratchMultipleKeepsRankSizeForWrite)
{
    EXPECT_EQ(template_.CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT), TEST_RANK_SIZE);
}

TEST_F(OrderPreservedGroupPcieTest, ScratchMultipleDoublesForPcieRead)
{
    template_.SetPcieMode(true);
    // 读语义要发送区+接收区，各 N 槽
    EXPECT_EQ(template_.CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT), TEST_RANK_SIZE * 2);
}

TEST_F(OrderPreservedGroupPcieTest, SlotStrideFollowsOutputOffsets)
{
    // 步长取 outputOffsets 间距
    SetLayout(128, 48, {32, 32, 32, 48});
    EXPECT_EQ(template_.GetSlotStride(), 48U);
}

TEST_F(OrderPreservedGroupPcieTest, SendRegionFollowsSlotStrideAndRankSize)
{
    SetLayout(128, 48, {32, 32, 32, 48});
    // 发送区在接收区后面
    EXPECT_EQ(template_.GetSendRegionBase(), 128U + TEST_RANK_SIZE * 48U);
}

TEST_F(OrderPreservedGroupPcieTest, SendRegionBaseFallsBackToFirstOffset)
{
    SetLayout(64, 32, {32, 32, 32, 32});
    EXPECT_EQ(template_.GetSendRegionBase(), 64U + TEST_RANK_SIZE * 32U);
}

TEST_F(OrderPreservedGroupPcieTest, SlotStrideFallsBackToSizeWhenSingleSlot)
{
    template_.templateRankSize_ = 1;
    SetLayout(64, 32, {40});
    EXPECT_EQ(template_.GetSlotStride(), 40U);
}

TEST_F(OrderPreservedGroupPcieTest, EmptyLayoutHasZeroSendRegion)
{
    template_.SetMemBlockInfo(MemBlockInfo{});
    EXPECT_EQ(template_.GetSlotStride(), 0U);
    EXPECT_EQ(template_.GetSendRegionBase(), 0U);
}

TEST_F(OrderPreservedGroupPcieTest, ResolveDmaReadModeWriteNonPcie)
{
    bool isDmaRead = true;
    EXPECT_EQ(InsTempReduceScatterOrderPreservedGroup::ResolveDmaReadMode(false, false, isDmaRead), HCCL_SUCCESS);
    EXPECT_FALSE(isDmaRead);
}

TEST_F(OrderPreservedGroupPcieTest, ResolveDmaReadModeReadPcie)
{
    bool isDmaRead = false;
    EXPECT_EQ(InsTempReduceScatterOrderPreservedGroup::ResolveDmaReadMode(true, true, isDmaRead), HCCL_SUCCESS);
    EXPECT_TRUE(isDmaRead);
}

TEST_F(OrderPreservedGroupPcieTest, ResolveDmaReadModeReadNonPcieKeepsRead)
{
    // host 读、通道非 PCIe，保持读。
    bool isDmaRead = false;
    EXPECT_EQ(InsTempReduceScatterOrderPreservedGroup::ResolveDmaReadMode(true, false, isDmaRead), HCCL_SUCCESS);
    EXPECT_TRUE(isDmaRead);
}

TEST_F(OrderPreservedGroupPcieTest, ResolveDmaReadModeRejectsWriteOnPcie)
{
    // host 写、通道 PCIe，拒绝运行。
    bool isDmaRead = true;
    EXPECT_EQ(InsTempReduceScatterOrderPreservedGroup::ResolveDmaReadMode(false, true, isDmaRead), HCCL_E_INTERNAL);
    EXPECT_FALSE(isDmaRead);
}

} // namespace

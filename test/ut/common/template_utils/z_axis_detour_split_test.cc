/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <vector>
#include "template_utils.h"

using namespace ops_hccl;

namespace {
std::vector<ChannelInfo> MakeChannels(const std::vector<u32>& portGroupSizes)
{
    std::vector<ChannelInfo> channels;
    for (u32 portGroupSize : portGroupSizes) {
        ChannelInfo channel{};
        channel.isValid = true;
        channel.portGroupSize = portGroupSize;
        channels.push_back(channel);
    }
    return channels;
}
} // namespace

// Z 轴绕行切分：0 号通道为多端口链路且打开按端口数切分时，各通道按端口数均分（960 交换式框内组网：4 条 16 口）
TEST(CalcDataSplitByBandwidthZAxisDetourTest, SplitLevel0ByPortSharesByPortCount)
{
    std::vector<ChannelInfo> channels = MakeChannels({16, 16, 16, 16});
    std::vector<u64> elemCount;
    std::vector<u64> size;
    std::vector<u64> elemOffset;
    ASSERT_EQ(
        CalcDataSplitByBandwidthZAxisDetour(
            4096, 4, channels, elemCount, size, elemOffset, 1, 3, 8, /*enableHalfSplit=*/true,
            /*splitLevel0ByPort=*/true),
        HCCL_SUCCESS);
    ASSERT_EQ(elemCount.size(), 4u);
    for (u64 count : elemCount) {
        EXPECT_EQ(count, 1024u);
    }
    for (size_t i = 0; i < size.size(); i++) {
        EXPECT_EQ(size[i], elemCount[i] * 4u);
        EXPECT_EQ(elemOffset[i], i == 0 ? 0u : elemOffset[i - 1] + size[i - 1]);
    }
}

// 关闭按端口数切分：框内 8 卡沿用对半规则，0 号通道占一半，其余三条通道按端口数均分另一半
TEST(CalcDataSplitByBandwidthZAxisDetourTest, HalfSplitKeptWhenSplitByPortOff)
{
    std::vector<ChannelInfo> channels = MakeChannels({16, 16, 16, 16});
    std::vector<u64> elemCount;
    std::vector<u64> size;
    std::vector<u64> elemOffset;
    ASSERT_EQ(
        CalcDataSplitByBandwidthZAxisDetour(
            4096, 4, channels, elemCount, size, elemOffset, 1, 3, 8, /*enableHalfSplit=*/true,
            /*splitLevel0ByPort=*/false),
        HCCL_SUCCESS);
    ASSERT_EQ(elemCount.size(), 4u);
    EXPECT_EQ(elemCount[0], 2048u);
    EXPECT_EQ(elemCount[1] + elemCount[2] + elemCount[3], 2048u);
}

// 单端口的直连链路（950）即使打开按端口数切分，也不触发新分支，仍按对半规则切分
TEST(CalcDataSplitByBandwidthZAxisDetourTest, SinglePortLevel0KeepsHalfSplit)
{
    std::vector<ChannelInfo> channels = MakeChannels({1, 8});
    std::vector<u64> elemCount;
    std::vector<u64> size;
    std::vector<u64> elemOffset;
    ASSERT_EQ(
        CalcDataSplitByBandwidthZAxisDetour(
            4096, 4, channels, elemCount, size, elemOffset, 1, 1, 8, /*enableHalfSplit=*/true,
            /*splitLevel0ByPort=*/true),
        HCCL_SUCCESS);
    ASSERT_EQ(elemCount.size(), 2u);
    EXPECT_EQ(elemCount[0], 2048u);
    EXPECT_EQ(elemCount[1], 2048u);
}

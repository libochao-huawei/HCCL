/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Scatter RHD SetchannelsPerRank UT：运行时重算时，空建链或某对端通道数为 0 必须报错，
// 不能让 RunRHD 不提交任何数据还返回成功；正常建链时 channelsPerRank_ 取 Min、maxChannelsPerRank_ 取 Max。
#include <gtest/gtest.h>
#include <map>
#include <vector>
#include "ins_temp_scatter_rhd.h"
#include "template_utils.h"

using namespace ops_hccl;

namespace {
class ScatterRhdSetChannelsPerRankTest : public ::testing::Test {
protected:
    static ChannelInfo MakeChannel(u32 peer)
    {
        ChannelInfo info;
        info.isValid = true;
        info.remoteRank = peer;
        info.handle = peer + 1;
        return info;
    }
};
} // namespace

TEST_F(ScatterRhdSetChannelsPerRankTest, EmptyChannelsIsRejected)
{
    OpParam param{};
    InsTempScatterRHD tmpl(param, 0, {{0, 1, 2}});
    EXPECT_EQ(tmpl.SetchannelsPerRank({}), HCCL_E_INTERNAL);
}

TEST_F(ScatterRhdSetChannelsPerRankTest, PeerWithEmptyChannelListIsRejected)
{
    OpParam param{};
    InsTempScatterRHD tmpl(param, 0, {{0, 1, 2}});
    std::map<u32, std::vector<ChannelInfo>> channels;
    channels[1].push_back(MakeChannel(1));
    channels[2] = {};
    EXPECT_EQ(tmpl.SetchannelsPerRank(channels), HCCL_E_INTERNAL);
}

TEST_F(ScatterRhdSetChannelsPerRankTest, MinAndMaxAreTakenFromBuiltChannels)
{
    OpParam param{};
    InsTempScatterRHD tmpl(param, 0, {{0, 1, 2}});
    std::map<u32, std::vector<ChannelInfo>> channels;
    channels[1].push_back(MakeChannel(1));
    channels[1].push_back(MakeChannel(1));
    channels[2].push_back(MakeChannel(2));

    EXPECT_EQ(tmpl.SetchannelsPerRank(channels), HCCL_SUCCESS);
    EXPECT_EQ(tmpl.channelsPerRank_, 1U);
    EXPECT_EQ(tmpl.maxChannelsPerRank_, 2U);
    EXPECT_EQ(tmpl.GetThreadNum(), 2U);
}

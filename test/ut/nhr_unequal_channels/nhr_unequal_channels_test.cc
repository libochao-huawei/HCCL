/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 五个 NHR 模板(reduce_scatter/broadcast/all_reduce/all_gather/scatter)链路数不等的 min/max 契约 UT：
// 切分用最小链路数、线程用最大链路数、空通道图按内部错误拒绝。all_gather 线程数按 max*2 申请、
// 从线程每线程 2 个 notify，其余模板线程数即 max、每线程 1 个
// notify。另覆盖并行广播执行器的链路校准门(CalibrateChannelsByLinks)

#include <gtest/gtest.h>

#include <map>
#include <utility>
#include <vector>

#include "ins_temp_reduce_scatter_nhr.h"
#include "ins_temp_broadcast_nhr.h"
#include "ins_temp_all_reduce_nhr.h"
#include "ins_temp_all_gather_nhr.h"
#include "ins_temp_scatter_nhr.h"
#include "broadcast_parallel_executor_utils.h"

using namespace ops_hccl;

namespace {

OpParam MakeOpParam()
{
    OpParam param{};
    param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    param.DataDes.count = 1024;
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    return param;
}

// 两个层级，templateRankSize_ = level0 卡数 * level1 卡数。
std::vector<std::vector<u32>> MakeSubCommRanks(u32 level0Size, u32 level1Size)
{
    std::vector<u32> level0;
    std::vector<u32> level1;
    for (u32 i = 0; i < level0Size; ++i) {
        level0.push_back(i);
    }
    for (u32 i = 0; i < level1Size; ++i) {
        level1.push_back(i);
    }
    return {level0, level1};
}

// 按每个对端 rank 的链路数构造通道图，链路内容不影响 min/max 计数。
std::map<u32, std::vector<ChannelInfo>> MakeChannels(std::initializer_list<std::pair<u32, u32>> rankToChannelNum)
{
    std::map<u32, std::vector<ChannelInfo>> channels;
    for (const auto& item : rankToChannelNum) {
        channels[item.first] = std::vector<ChannelInfo>(item.second);
    }
    return channels;
}

// 暴露基类 protected 的 channelsPerRank_，用于断言数据切分口径(最小链路数)。
template <typename T>
class ChannelProbeTemplate : public T {
public:
    using T::T;
    u32 ProbeChannelsPerRank() const { return this->channelsPerRank_; }
};

// 对端 1 有 2 条链路、对端 2 只有 1 条：切分按 1、线程按模板各自的口径(见文件头注释)，
// GetRes 的从线程与通知按线程数-1。
template <typename T>
void TestSplitByMinThreadsByMax(u32 threadNum, u32 notifyNumPerThread)
{
    ChannelProbeTemplate<T> tmpl(MakeOpParam(), 0, MakeSubCommRanks(2, 1));
    EXPECT_EQ(tmpl.SetchannelsPerRank(MakeChannels({{1, 2}, {2, 1}})), HCCL_SUCCESS);
    EXPECT_EQ(tmpl.ProbeChannelsPerRank(), 1u);
    EXPECT_EQ(tmpl.GetThreadNum(), threadNum);
    AlgResourceRequest request{};
    EXPECT_EQ(tmpl.GetRes(request), HCCL_SUCCESS);
    EXPECT_EQ(request.slaveThreadNum, threadNum - 1);
    EXPECT_EQ(request.notifyNumOnMainThread, threadNum - 1);
    ASSERT_EQ(request.notifyNumPerThread.size(), threadNum - 1);
    for (u32 notifyNum : request.notifyNumPerThread) {
        EXPECT_EQ(notifyNum, notifyNumPerThread);
    }
}

// 空 map 拒绝：executor 退化单 rank 的守卫依赖此错误语义，不能静默通过。
template <typename T>
void TestEmptyChannelsRejected()
{
    ChannelProbeTemplate<T> tmpl(MakeOpParam(), 0, MakeSubCommRanks(2, 1));
    std::map<u32, std::vector<ChannelInfo>> channels;
    EXPECT_EQ(tmpl.SetchannelsPerRank(channels), HCCL_E_INTERNAL);
}

// 记录校准门是否下发了链路；链路表为空时按子模板的语义返回内部错误。
class ChannelsCalibrateRecorder {
public:
    HcclResult SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels)
    {
        if (channels.empty()) {
            return HCCL_E_INTERNAL;
        }
        ++callCount;
        lastChannelNum = channels.begin()->second.size();
        return HCCL_SUCCESS;
    }

    u32 callCount{0};
    size_t lastChannelNum{0};
};
} // namespace

TEST(ReduceScatterNhrUnequalChannelsTest, SplitByMinThreadsByMax)
{
    TestSplitByMinThreadsByMax<InsTempReduceScatterNHR>(2u, 1u);
}

TEST(ReduceScatterNhrUnequalChannelsTest, EmptyChannelsRejected)
{
    TestEmptyChannelsRejected<InsTempReduceScatterNHR>();
}

TEST(BroadcastNhrUnequalChannelsTest, SplitByMinThreadsByMax)
{
    TestSplitByMinThreadsByMax<InsTempBroadcastNHR>(2u, 1u);
}

TEST(BroadcastNhrUnequalChannelsTest, EmptyChannelsRejected) { TestEmptyChannelsRejected<InsTempBroadcastNHR>(); }

TEST(AllReduceNhrUnequalChannelsTest, SplitByMinThreadsByMax)
{
    TestSplitByMinThreadsByMax<InsTempAllReduceNHR>(2u, 1u);
}

TEST(AllReduceNhrUnequalChannelsTest, EmptyChannelsRejected) { TestEmptyChannelsRejected<InsTempAllReduceNHR>(); }

TEST(AllGatherNhrUnequalChannelsTest, SplitByMinThreadsByMax)
{
    TestSplitByMinThreadsByMax<InsTempAllGatherNHR>(4u, 2u);
}

TEST(AllGatherNhrUnequalChannelsTest, EmptyChannelsRejected) { TestEmptyChannelsRejected<InsTempAllGatherNHR>(); }

TEST(ScatterNhrUnequalChannelsTest, SplitByMinThreadsByMax) { TestSplitByMinThreadsByMax<InsTempScatterNHR>(2u, 1u); }

TEST(ScatterNhrUnequalChannelsTest, EmptyChannelsRejected) { TestEmptyChannelsRejected<InsTempScatterNHR>(); }

// 并行广播执行器的执行期链路校准门：分组多于 1 个 rank 时按恢复出的链路校准子模板。
TEST(BroadcastParallelExecutorCalibrateTest, MultiRankGroupCalibratesByLinks)
{
    ChannelsCalibrateRecorder recorder;
    const auto links = MakeChannels({{1, 2}, {2, 1}});
    EXPECT_EQ(broadcast_parallel_executor::CalibrateChannelsByLinks(recorder, 2, links), HCCL_SUCCESS);
    EXPECT_EQ(recorder.callCount, 1u);
    EXPECT_EQ(recorder.lastChannelNum, 2u);
}

// 退化成单 rank 的分组没有组内链路，不校准，子模板沿用默认的单链路口径。
TEST(BroadcastParallelExecutorCalibrateTest, SingleRankGroupKeepsDefaultChannels)
{
    ChannelsCalibrateRecorder recorder;
    EXPECT_EQ(broadcast_parallel_executor::CalibrateChannelsByLinks(recorder, 1, MakeChannels({{1, 2}})), HCCL_SUCCESS);
    std::map<u32, std::vector<ChannelInfo>> links;
    EXPECT_EQ(broadcast_parallel_executor::CalibrateChannelsByLinks(recorder, 1, links), HCCL_SUCCESS);
    EXPECT_EQ(recorder.callCount, 0u);
}

// 多 rank 分组的链路表为空属于链路恢复异常，子模板的错误直接传出，不能带着空链路走进数据切分。
TEST(BroadcastParallelExecutorCalibrateTest, EmptyLinksOfMultiRankGroupPropagatesError)
{
    ChannelsCalibrateRecorder recorder;
    std::map<u32, std::vector<ChannelInfo>> links;
    EXPECT_EQ(broadcast_parallel_executor::CalibrateChannelsByLinks(recorder, 2, links), HCCL_E_INTERNAL);
}

// 框内两个 NHR 子模板校准后，线程数随链路数变化，与资源阶段按真实链路数申请的线程数一致。
TEST(BroadcastParallelExecutorCalibrateTest, NhrTemplateThreadNumFollowsLinksAfterCalibrate)
{
    InsTempScatterNHR scatterTmpl(MakeOpParam(), 0, MakeSubCommRanks(2, 2));
    InsTempAllGatherNHR allGatherTmpl(MakeOpParam(), 0, MakeSubCommRanks(2, 2));
    EXPECT_EQ(scatterTmpl.GetThreadNum(), 1u);
    EXPECT_EQ(allGatherTmpl.GetThreadNum(), 2u);
    const auto dualLinks = MakeChannels({{1, 2}, {2, 2}});
    EXPECT_EQ(broadcast_parallel_executor::CalibrateChannelsByLinks(scatterTmpl, 2, dualLinks), HCCL_SUCCESS);
    EXPECT_EQ(broadcast_parallel_executor::CalibrateChannelsByLinks(allGatherTmpl, 2, dualLinks), HCCL_SUCCESS);
    EXPECT_EQ(scatterTmpl.GetThreadNum(), 2u);
    EXPECT_EQ(allGatherTmpl.GetThreadNum(), 4u);
}

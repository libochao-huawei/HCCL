/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Scatter RHD 提交路径 UT：RunRHD 每步每通道一次批量提交，全部 repeat 的子段聚合在同一次提交里；
// 每步的提交通道数按该步对端的链路确定，线程数按 maxChannelsPerRank_（Max）。
// 被测步骤表取 rankSize=8、root=0，按折半规则手算得出，不依赖被测的步骤生成函数：
//   rank0：向 rank4/2/1 发送 unit [4,8)/[2,4)/[1,2)
//   rank4：从 rank0 接收 unit [4,8)，向 rank6/5 发送 unit [6,8)/[5,6)
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "alg_data_trans_wrapper.h"
#include "hcomm_primitives_dl.h"
#include "ins_temp_scatter_rhd.h"
#include "template_utils.h"

using namespace ops_hccl;

// rhd_ut_stub.cc 定义的录制口（定义见该文件，两处定义逐字一致，ODR 安全）
struct UtBatchTransferCall {
    ChannelHandle channel;
    std::vector<HcclHcommBatchTransferDesc> descs;
};
extern std::vector<UtBatchTransferCall> g_utBatchTransferCalls;

struct UtChannelNotifyCall {
    bool isRecord;
    ChannelHandle channel;
    uint32_t notifyIdx;
};
extern std::vector<UtChannelNotifyCall> g_utChannelNotifyCalls;

namespace {
class ScatterRhdSubmitAggregateTest : public ::testing::Test {
protected:
    struct ExpectedStep {
        u32 peer;
        u64 unitStart;
        u64 unitCount;
    };
    static constexpr u32 kRankSize = 8;
    static constexpr u64 kSliceSize = 64; // 每个 unit 64 字节（16 个 int32）
    static constexpr u64 kDataTypeSize = 4;
    static constexpr u64 kRepeatNum = 3;
    static constexpr u64 kBaseOff = 32; // hcclBuffBaseOff 取非 0 值，便于检出偏移里漏加基址
    static constexpr ExpectedStep kRootSteps[] = {{4, 4, 4}, {2, 2, 2}, {1, 1, 1}};
    static constexpr size_t kStepNum = sizeof(kRootSteps) / sizeof(kRootSteps[0]);
    static constexpr ChannelHandle kHandleBase = 100;

    void SetUp() override
    {
        g_utBatchTransferCalls.clear();
        g_utChannelNotifyCalls.clear();
        // 走批量传输原语；未初始化时 SendBatchWrite 会回退成逐片的 SendWrite
        ASSERT_EQ(InitHcommBatchTransferOnThreadSupported(true), HCCL_SUCCESS);
    }

    static OpParam MakeParam()
    {
        OpParam param{};
        const std::string tag = "rhd_submit_aggregate_ut";
        std::copy(tag.begin(), tag.end(), param.algTag);
        param.inputPtr = input_.data();
        param.outputPtr = output_.data();
        param.DataDes.count = kSliceSize / kDataTypeSize;
        param.DataDes.dataType = HCCL_DATA_TYPE_INT32;
        return param;
    }

    static TemplateDataParams MakeParams()
    {
        TemplateDataParams params{};
        params.count = kSliceSize / kDataTypeSize;
        params.sliceSize = kSliceSize;
        params.repeatNum = kRepeatNum;
        params.tailSize = 0;
        params.root = 0;
        params.dataType = HCCL_DATA_TYPE_INT32;
        params.buffInfo.inputPtr = input_.data();
        params.buffInfo.outputPtr = output_.data();
        params.buffInfo.hcclBuff.addr = ccl_.data();
        params.buffInfo.hcclBuff.size = ccl_.size();
        params.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
        params.buffInfo.outBuffType = BufferType::OUTPUT;
        params.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
        params.buffInfo.hcclBuffBaseOff = kBaseOff;
        return params;
    }

    // 算法域成员表：rankSize 个 rank，编号与位置一致
    static std::vector<std::vector<u32>> MakeRanks()
    {
        std::vector<u32> ranks(kRankSize);
        for (u32 rank = 0; rank < kRankSize; rank++) {
            ranks[rank] = rank;
        }
        return {ranks};
    }

    // 填好模板对象里与通道数无关的成员；通道数相关成员由各用例设置
    static void
    InitTemplate(InsTempScatterRHD& tmpl, const OpParam& param, const TemplateDataParams& params, u32 myRank)
    {
        tmpl.myRank_ = myRank;
        tmpl.templateRankSize_ = kRankSize;
        tmpl.processSize_ = params.sliceSize;
        tmpl.count_ = params.count;
        tmpl.dataType_ = param.DataDes.dataType;
        tmpl.root_ = 0;
    }

    // 设成两条通道的形态：线程数为 2，并填好步间同步用的 notify 编号
    static void SetTwoChannelMode(InsTempScatterRHD& tmpl, u32 minChannels)
    {
        tmpl.channelsPerRank_ = minChannels;
        tmpl.maxChannelsPerRank_ = 2;
        tmpl.threadNum_ = static_cast<u32>(tmpl.GetThreadNum());
        tmpl.GetNotifyIdxMainToSub(tmpl.notifyIdxMainToSub_);
        tmpl.GetNotifyIdxSubToMain(tmpl.notifyIdxSubToMain_);
    }

    // 每个对端 channelsPerPeer 条通道；句柄与远端地址按 rank、通道序号区分
    static std::map<u32, std::vector<ChannelInfo>> MakeChannels(u32 channelsPerPeer)
    {
        std::map<u32, std::vector<ChannelInfo>> channels;
        for (u32 peer = 0; peer < kRankSize; peer++) {
            std::vector<ChannelInfo> infos;
            for (u32 idx = 0; idx < channelsPerPeer; idx++) {
                infos.push_back(MakeChannel(peer, idx));
            }
            channels[peer] = infos;
        }
        return channels;
    }

    // 只给列出的对端建通道，每个对端的通道数可以不同
    static std::map<u32, std::vector<ChannelInfo>> MakeChannelsFor(const std::vector<std::pair<u32, u32>>& peers)
    {
        std::map<u32, std::vector<ChannelInfo>> channels;
        for (const auto& peer : peers) {
            std::vector<ChannelInfo> infos;
            for (u32 idx = 0; idx < peer.second; idx++) {
                infos.push_back(MakeChannel(peer.first, idx));
            }
            channels[peer.first] = infos;
        }
        return channels;
    }

    static ChannelInfo MakeChannel(u32 peer, u32 idx)
    {
        ChannelInfo info;
        info.isValid = true;
        info.remoteRank = peer;
        info.handle = kHandleBase + peer * 10 + idx;
        info.remoteCclMem.addr = remote_.data() + peer * 256 + idx * 16;
        return info;
    }

    static u64 OffsetFrom(const void* base, const void* addr)
    {
        return static_cast<u64>(reinterpret_cast<const uint8_t*>(addr) - reinterpret_cast<const uint8_t*>(base));
    }

    // 按通道句柄取录制到的批量提交；同一通道出现多次时报失败并返回第一条
    static const UtBatchTransferCall* FindCall(ChannelHandle handle)
    {
        const UtBatchTransferCall* found = nullptr;
        for (const auto& call : g_utBatchTransferCalls) {
            if (call.channel == handle) {
                EXPECT_EQ(found, nullptr) << "channel " << handle << " got more than one batch transfer";
                found = &call;
            }
        }
        return found;
    }

    // 录制里是否出现过在该通道上做 notify record（接收端 RecvWrite 的入口）
    static bool HasNotifyRecord(ChannelHandle handle)
    {
        for (const auto& call : g_utChannelNotifyCalls) {
            if (call.isRecord && call.channel == handle) {
                return true;
            }
        }
        return false;
    }

    // 断言一次批量提交里全部 repeat 的切片：条数为 repeatNum，长度为 lenPerRepeat，
    // 源偏移（相对 ccl 基址）与目的偏移（相对本通道的远端地址）都等于基址 + repeat 步长 + 段内偏移
    static void ExpectAggregatedSlices(
        const UtBatchTransferCall& call, const ChannelInfo& link, u64 offsetInSlice, u64 lenPerRepeat)
    {
        ASSERT_EQ(call.descs.size(), kRepeatNum);
        for (u64 repeat = 0; repeat < kRepeatNum; repeat++) {
            const HcclHcommBatchTransferDesc& desc = call.descs[repeat];
            const u64 expectedOffset = kBaseOff + repeat * kRankSize * kSliceSize + offsetInSlice;
            EXPECT_EQ(desc.transType, HCCL_HCOMM_TRANSFER_TYPE_WRITE);
            EXPECT_EQ(desc.transferInfo.write.len, lenPerRepeat);
            EXPECT_EQ(OffsetFrom(ccl_.data(), desc.transferInfo.write.src), expectedOffset);
            EXPECT_EQ(OffsetFrom(link.remoteCclMem.addr, desc.transferInfo.write.dst), expectedOffset);
        }
    }

    // 断言一个发送步在对端的 channelNum 条通道上各提交一次，整段按通道均分
    static void ExpectStepSplitAcrossChannels(
        const std::map<u32, std::vector<ChannelInfo>>& channels, const ExpectedStep& step, u32 channelNum)
    {
        const std::vector<ChannelInfo>& links = channels.at(step.peer);
        ASSERT_EQ(links.size(), channelNum);
        const u64 segBytes = step.unitCount * kSliceSize;
        for (u32 channelIdx = 0; channelIdx < channelNum; channelIdx++) {
            const UtBatchTransferCall* call = FindCall(links[channelIdx].handle);
            ASSERT_NE(call, nullptr);
            ExpectAggregatedSlices(
                *call, links[channelIdx], step.unitStart * kSliceSize + segBytes / channelNum * channelIdx,
                segBytes / channelNum);
        }
    }

    static std::array<uint8_t, 2048> input_;
    static std::array<uint8_t, 2048> ccl_;
    static std::array<uint8_t, 2048> output_;
    static std::array<uint8_t, 4096> remote_;
};

std::array<uint8_t, 2048> ScatterRhdSubmitAggregateTest::input_{};
std::array<uint8_t, 2048> ScatterRhdSubmitAggregateTest::ccl_{};
std::array<uint8_t, 2048> ScatterRhdSubmitAggregateTest::output_{};
std::array<uint8_t, 4096> ScatterRhdSubmitAggregateTest::remote_{};
} // namespace

// 单通道：每个发送步恰一次批量提交，全部 repeat 聚合在同一次提交里，各 repeat 相差 rankSize × sliceSize
TEST_F(ScatterRhdSubmitAggregateTest, AggregatesAllRepeatsIntoOneSubmissionPerStep)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempScatterRHD tmpl(param, 0, MakeRanks());
    InitTemplate(tmpl, param, params, 0);
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 1;
    tmpl.threadNum_ = 1;
    const auto channels = MakeChannels(1);
    const std::vector<ThreadHandle> threads = {101};

    ASSERT_EQ(tmpl.RunRHD(channels, threads, params), HCCL_SUCCESS);

    ASSERT_EQ(g_utBatchTransferCalls.size(), kStepNum);
    for (const ExpectedStep& step : kRootSteps) {
        const ChannelInfo& link = channels.at(step.peer).front();
        const UtBatchTransferCall* call = FindCall(link.handle);
        ASSERT_NE(call, nullptr);
        ExpectAggregatedSlices(*call, link, step.unitStart * kSliceSize, step.unitCount * kSliceSize);
    }
}

// 各对端通道数不同（Min=1、Max=2）：每步按该步对端自己的通道数提交——
// 对端有 2 条通道的步在 2 条通道上各提交一次并均分整段，对端只有 1 条通道的步提交 1 次并承载整段。
// 上界不能取全部对端的最小值，否则多通道链路的两端提交数会不一致
TEST_F(ScatterRhdSubmitAggregateTest, SubmitsByChannelCountOfEachLinkWhenPeersDiffer)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempScatterRHD tmpl(param, 0, MakeRanks());
    InitTemplate(tmpl, param, params, 0);
    SetTwoChannelMode(tmpl, 1);
    const auto channels = MakeChannelsFor({{4, 2}, {2, 2}, {1, 1}});
    const std::vector<ThreadHandle> threads = {101, 102};

    ASSERT_EQ(tmpl.RunRHD(channels, threads, params), HCCL_SUCCESS);

    // 两个双通道步各 2 次提交，单通道步 1 次提交
    ASSERT_EQ(g_utBatchTransferCalls.size(), 5U);
    ExpectStepSplitAcrossChannels(channels, kRootSteps[0], 2);
    ExpectStepSplitAcrossChannels(channels, kRootSteps[1], 2);
    ExpectStepSplitAcrossChannels(channels, kRootSteps[2], 1);
}

// Min==Max==2（所有对端都是 2 条通道）：每步两条通道各提交一次，整段对半分，
// 每条通道上仍然聚合了全部 repeat
TEST_F(ScatterRhdSubmitAggregateTest, SplitsSegmentAcrossChannelsWhenMinEqualsMax)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempScatterRHD tmpl(param, 0, MakeRanks());
    InitTemplate(tmpl, param, params, 0);
    SetTwoChannelMode(tmpl, 2);
    const auto channels = MakeChannels(2);
    const std::vector<ThreadHandle> threads = {101, 102};

    ASSERT_EQ(tmpl.RunRHD(channels, threads, params), HCCL_SUCCESS);

    ASSERT_EQ(g_utBatchTransferCalls.size(), kStepNum * 2);
    for (const ExpectedStep& step : kRootSteps) {
        ExpectStepSplitAcrossChannels(channels, step, 2);
    }
}

// 有步骤但没有建链：必须显式返回 HCCL_E_INTERNAL，不能不传输任何数据还返回成功
TEST_F(ScatterRhdSubmitAggregateTest, StepsWithoutChannelsIsRejected)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempScatterRHD tmpl(param, 0, MakeRanks());
    InitTemplate(tmpl, param, params, 0);
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 1;
    tmpl.threadNum_ = 1;
    const std::vector<ThreadHandle> threads = {101};

    EXPECT_EQ(tmpl.RunRHD({}, threads, params), HCCL_E_INTERNAL);
    EXPECT_TRUE(g_utBatchTransferCalls.empty());
}

// 对端链路的通道数多于线程分配的依据（threadNum_）。正常流程下不会出现：threadNum_ 取全部对端通道数的最大值
// （CalcRes 按申请的描述符计算，调用方也可以用 SetchannelsPerRank 按实际通道重算）。一旦出现，说明线程分配与建链
// 结果不一致，多出的通道没有线程可用，也不参加步间同步。此时必须报错，不能悄悄只提交前 threadNum_ 条通道——
// 那样同一条链路的两端提交的通道数会不一致，对端会一直等待
TEST_F(ScatterRhdSubmitAggregateTest, RejectsPeerWithMoreChannelsThanThreadNum)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempScatterRHD tmpl(param, 0, MakeRanks());
    InitTemplate(tmpl, param, params, 0);
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 1;
    tmpl.threadNum_ = 1;
    const auto channels = MakeChannels(2);
    const std::vector<ThreadHandle> threads = {101};

    EXPECT_EQ(tmpl.RunRHD(channels, threads, params), HCCL_E_INTERNAL);
    EXPECT_TRUE(g_utBatchTransferCalls.empty());
}

// 本层只有一个 rank：没有步骤，不需要建链，直接返回成功
TEST_F(ScatterRhdSubmitAggregateTest, SingleRankLayerWithoutChannelsSucceeds)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempScatterRHD tmpl(param, 0, MakeRanks());
    InitTemplate(tmpl, param, params, 0);
    tmpl.templateRankSize_ = 1;
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 1;
    tmpl.threadNum_ = 1;
    const std::vector<ThreadHandle> threads = {101};

    EXPECT_EQ(tmpl.RunRHD({}, threads, params), HCCL_SUCCESS);
    EXPECT_TRUE(g_utBatchTransferCalls.empty());
}

// 链路两端配对：rank0 到 rank4 的链路有 2 条通道。rank0 的另一个对端只有 1 条通道（Min=1），
// rank4 的对端都是 2 条通道（Min=2），两端的最小值不相等。
// rank0 在这条链路的 2 条通道上提交，rank4 也必须在它的 2 条通道上等待；任何一端少用一条通道，
// 另一端就会等不到握手
TEST_F(ScatterRhdSubmitAggregateTest, SenderAndReceiverUseTheSameChannelsOnALink)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    const std::vector<ThreadHandle> threads = {101, 102};

    // 接收端 rank4：从 rank0 接收 [4,8)，再向 rank6/5 发送
    InsTempScatterRHD receiver(param, 4, MakeRanks());
    InitTemplate(receiver, param, params, 4);
    SetTwoChannelMode(receiver, 2);
    const auto receiverChannels = MakeChannelsFor({{0, 2}, {6, 2}, {5, 2}});
    ASSERT_EQ(receiver.RunRHD(receiverChannels, threads, params), HCCL_SUCCESS);
    const std::vector<UtChannelNotifyCall> receiverNotify = g_utChannelNotifyCalls;

    // 发送端 rank0：Min=1（rank1 只有 1 条通道），到 rank4 的链路是 2 条通道
    g_utBatchTransferCalls.clear();
    InsTempScatterRHD sender(param, 0, MakeRanks());
    InitTemplate(sender, param, params, 0);
    SetTwoChannelMode(sender, 1);
    const auto senderChannels = MakeChannelsFor({{4, 2}, {2, 1}, {1, 1}});
    ASSERT_EQ(sender.RunRHD(senderChannels, threads, params), HCCL_SUCCESS);

    const std::vector<ChannelInfo>& senderLinks = senderChannels.at(4);
    const std::vector<ChannelInfo>& receiverLinks = receiverChannels.at(0);
    ASSERT_EQ(senderLinks.size(), 2U);
    ASSERT_EQ(receiverLinks.size(), 2U);
    for (const ChannelInfo& link : senderLinks) {
        ASSERT_NE(FindCall(link.handle), nullptr) << "sender missed channel " << link.handle;
    }
    g_utChannelNotifyCalls = receiverNotify;
    for (const ChannelInfo& link : receiverLinks) {
        ASSERT_TRUE(HasNotifyRecord(link.handle)) << "receiver missed channel " << link.handle;
    }
}

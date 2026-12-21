/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AllGather RHD 提交路径 UT：每一步在“该步对端”的全部通道上各提交一次，全部 repeat 的子段聚合在
// 同一次提交里；各对端的通道数可以不同。被测步骤表取 rankSize=8、myAlgRank=0（2 的幂，没有前处理
// 和后处理），主体 3 步的对端分别是 rank4、rank2、rank1，不依赖被测的步骤生成函数来推算对端。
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
#include "ins_temp_all_gather_rhd.h"
#include "template_utils.h"

using namespace ops_hccl;

// rhd_ut_stub.cc 定义的录制口（定义见该文件）
struct UtBatchTransferCall {
    ChannelHandle channel;
    std::vector<HcclHcommBatchTransferDesc> descs;
};
extern std::vector<UtBatchTransferCall> g_utBatchTransferCalls;

namespace {
class AllGatherRhdSubmitTest : public ::testing::Test {
protected:
    static constexpr u32 kRankSize = 8;
    static constexpr u64 kSliceSize = 64; // 每个 rank 的份额 64 字节（16 个 int32）
    static constexpr u64 kDataTypeSize = 4;
    static constexpr u64 kRepeatNum = 3;
    static constexpr u64 kBaseOff = 32; // hcclBuffBaseOff 取非 0 值，便于检出偏移里漏加基址
    static constexpr u32 kStepPeers[] = {4, 2, 1};
    static constexpr size_t kStepNum = sizeof(kStepPeers) / sizeof(kStepPeers[0]);
    static constexpr ChannelHandle kHandleBase = 100;

    void SetUp() override
    {
        g_utBatchTransferCalls.clear();
        // 走批量传输原语（录下通道与描述符）；未初始化时会回退成逐片的原语
        ASSERT_EQ(InitHcommBatchTransferOnThreadSupported(true), HCCL_SUCCESS);
    }

    static OpParam MakeParam()
    {
        OpParam param{};
        const std::string tag = "all_gather_rhd_submit_ut";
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
        params.dataType = HCCL_DATA_TYPE_INT32;
        params.buffInfo.inputPtr = input_.data();
        params.buffInfo.outputPtr = output_.data();
        params.buffInfo.hcclBuff.addr = ccl_.data();
        params.buffInfo.hcclBuff.size = ccl_.size();
        params.buffInfo.inBuffType = BufferType::INPUT;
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

    // 只给列出的对端建通道，每个对端的通道数可以不同；通道表按 rank 编号排序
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

    // 在某条通道上录制到的批量提交次数
    static size_t CountCalls(ChannelHandle handle)
    {
        size_t count = 0;
        for (const auto& call : g_utBatchTransferCalls) {
            if (call.channel == handle) {
                count++;
            }
        }
        return count;
    }

    static std::array<uint8_t, 4096> input_;
    static std::array<uint8_t, 4096> ccl_;
    static std::array<uint8_t, 4096> output_;
    static std::array<uint8_t, 4096> remote_;
};

std::array<uint8_t, 4096> AllGatherRhdSubmitTest::input_{};
std::array<uint8_t, 4096> AllGatherRhdSubmitTest::ccl_{};
std::array<uint8_t, 4096> AllGatherRhdSubmitTest::output_{};
std::array<uint8_t, 4096> AllGatherRhdSubmitTest::remote_{};
} // namespace

// 单通道：每步只提交一次，3 个 repeat 的子段都在这一次提交里，各 repeat 的源偏移相差
// rankSize × sliceSize（每个 repeat 的中转区是 rankSize 个槽位）
TEST_F(AllGatherRhdSubmitTest, AggregatesAllRepeatsIntoOneSubmissionPerStep)
{
    const OpParam param = MakeParam();
    const TemplateDataParams params = MakeParams();
    InsTempAllGatherRHD tmpl(param, 0, MakeRanks());
    tmpl.templateRankSize_ = kRankSize;
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 1;
    TemplateResource resource;
    resource.threads = {101};
    resource.channels = MakeChannelsFor({{1, 1}, {2, 1}, {4, 1}});

    ASSERT_EQ(tmpl.KernelRun(param, params, resource), HCCL_SUCCESS);

    ASSERT_EQ(g_utBatchTransferCalls.size(), kStepNum);
    for (u32 peer : kStepPeers) {
        const UtBatchTransferCall* call = FindCall(kHandleBase + peer * 10);
        ASSERT_NE(call, nullptr) << "no submission on the link to rank " << peer;
        ASSERT_EQ(call->descs.size(), kRepeatNum);
        const u64 firstOffset = OffsetFrom(ccl_.data(), call->descs[0].transferInfo.write.src);
        for (u64 repeat = 0; repeat < kRepeatNum; repeat++) {
            const HcclHcommBatchTransferDesc& desc = call->descs[repeat];
            EXPECT_EQ(desc.transType, HCCL_HCOMM_TRANSFER_TYPE_WRITE);
            EXPECT_EQ(
                OffsetFrom(ccl_.data(), desc.transferInfo.write.src) - firstOffset, repeat * kRankSize * kSliceSize);
            EXPECT_EQ(desc.transferInfo.write.len, call->descs[0].transferInfo.write.len);
        }
    }
}

// 各对端通道数不同：有 2 条通道的对端，两条通道上各提交一次；只有 1 条通道的对端只提交 1 次。
// 通道表的首个对端（rank1）只有 1 条通道，本地拷贝的切分表不能取自它
TEST_F(AllGatherRhdSubmitTest, SubmitsOnEachChannelOfTheStepPeerWhenPeersDiffer)
{
    const OpParam param = MakeParam();
    TemplateDataParams params = MakeParams();
    params.repeatNum = 1;
    InsTempAllGatherRHD tmpl(param, 0, MakeRanks());
    tmpl.templateRankSize_ = kRankSize;
    tmpl.channelsPerRank_ = 1;    // 最小通道数
    tmpl.maxChannelsPerRank_ = 2; // 线程数取最大通道数
    TemplateResource resource;
    resource.threads = {101, 102};
    resource.channels = MakeChannelsFor({{1, 1}, {2, 2}, {4, 2}});

    ASSERT_EQ(tmpl.KernelRun(param, params, resource), HCCL_SUCCESS);

    EXPECT_EQ(CountCalls(kHandleBase + 1 * 10), 1U); // rank1 只有 1 条通道
    EXPECT_EQ(CountCalls(kHandleBase + 2 * 10), 1U);
    EXPECT_EQ(CountCalls(kHandleBase + 2 * 10 + 1), 1U);
    EXPECT_EQ(CountCalls(kHandleBase + 4 * 10), 1U);
    EXPECT_EQ(CountCalls(kHandleBase + 4 * 10 + 1), 1U);
    EXPECT_EQ(g_utBatchTransferCalls.size(), 5U);
}

// 对端通道数多于线程分配的依据（threadNum_ = 最大通道数）：线程分配与建链结果不一致，必须报错，
// 不能只在对端的前几条通道上提交。通道表里保留一个不参与本 rank 任何步骤的 1 通道对端（rank3），
// 使本地拷贝的切分表能够建立，这样报错来自“通道数超过线程数”的检查，且发生在任何提交之前
TEST_F(AllGatherRhdSubmitTest, RejectsPeerWithMoreChannelsThanThreadNum)
{
    const OpParam param = MakeParam();
    TemplateDataParams params = MakeParams();
    params.repeatNum = 1;
    InsTempAllGatherRHD tmpl(param, 0, MakeRanks());
    tmpl.templateRankSize_ = kRankSize;
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 1;
    TemplateResource resource;
    resource.threads = {101};
    resource.channels = MakeChannelsFor({{1, 2}, {2, 2}, {3, 1}, {4, 2}});

    EXPECT_EQ(tmpl.KernelRun(param, params, resource), HCCL_E_INTERNAL);
    EXPECT_TRUE(g_utBatchTransferCalls.empty());
}

// 非 2 的幂（6 个 rank）：rank0 是代表，前处理从配对的被合并方 rank2 接收，后处理向它发送，主体步
// 的对象是其他 rank。rank2 只有 1 条通道，其余对端有 2 条：后处理只在 rank2 的那 1 条通道上提交
// 1 次，主体步在各自对端的 2 条通道上各提交一次
TEST_F(AllGatherRhdSubmitTest, NonPowerOfTwoLayerUsesEachPeersOwnChannelCount)
{
    const u32 rankSize = 6;
    const OpParam param = MakeParam();
    TemplateDataParams params = MakeParams();
    params.repeatNum = 1;
    std::vector<u32> ranks(rankSize);
    for (u32 rank = 0; rank < rankSize; rank++) {
        ranks[rank] = rank;
    }
    InsTempAllGatherRHD tmpl(param, 0, {ranks});
    tmpl.templateRankSize_ = rankSize;
    tmpl.channelsPerRank_ = 1;
    tmpl.maxChannelsPerRank_ = 2;
    TemplateResource resource;
    resource.threads = {101, 102};
    resource.channels = MakeChannelsFor({{1, 2}, {2, 1}, {3, 2}, {4, 2}, {5, 2}});

    ASSERT_EQ(tmpl.KernelRun(param, params, resource), HCCL_SUCCESS);

    // 主体共 2 步、对端各有 2 条通道，合计 4 次；后处理向 rank2 提交 1 次
    ASSERT_EQ(g_utBatchTransferCalls.size(), 5U);
    EXPECT_EQ(CountCalls(kHandleBase + 2 * 10), 1U);
}

// 链路两端配对：rank0 与 rank4 在最后一步主体互为对端。rank0 的对端通道数为 1、1、2（最少 1），
// rank4 的对端通道数为 2、2、2（最少 2），两端的最少通道数不相等。两端都必须在 rank0 与 rank4 之间
// 的 2 条通道上各提交一次：任何一端少用一条通道，另一端就会等不到握手
TEST_F(AllGatherRhdSubmitTest, BothEndsOfALinkSubmitOnTheSameNumberOfChannels)
{
    const OpParam param = MakeParam();
    TemplateDataParams params = MakeParams();
    params.repeatNum = 1;
    TemplateResource resource;
    resource.threads = {101, 102};

    InsTempAllGatherRHD rank0(param, 0, MakeRanks());
    rank0.templateRankSize_ = kRankSize;
    rank0.channelsPerRank_ = 1;
    rank0.maxChannelsPerRank_ = 2;
    resource.channels = MakeChannelsFor({{1, 1}, {2, 1}, {4, 2}});
    ASSERT_EQ(rank0.KernelRun(param, params, resource), HCCL_SUCCESS);
    const size_t callsFromRank0 = CountCalls(kHandleBase + 4 * 10) + CountCalls(kHandleBase + 4 * 10 + 1);
    g_utBatchTransferCalls.clear();

    InsTempAllGatherRHD rank4(param, 4, MakeRanks());
    rank4.templateRankSize_ = kRankSize;
    rank4.channelsPerRank_ = 2;
    rank4.maxChannelsPerRank_ = 2;
    resource.channels = MakeChannelsFor({{0, 2}, {5, 2}, {6, 2}});
    ASSERT_EQ(rank4.KernelRun(param, params, resource), HCCL_SUCCESS);
    const size_t callsFromRank4 = CountCalls(kHandleBase + 0 * 10) + CountCalls(kHandleBase + 0 * 10 + 1);

    EXPECT_EQ(callsFromRank0, 2U);
    EXPECT_EQ(callsFromRank4, 2U);
    EXPECT_EQ(callsFromRank0, callsFromRank4);
}

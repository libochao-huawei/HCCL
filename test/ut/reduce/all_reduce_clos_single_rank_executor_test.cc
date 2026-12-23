/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// InsV2AllReduceSequenceExecutorClos 单 rank 退化层级执行器级 UT。

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "all_reduce_clos_test_templates.h"
#include "ins_v2_all_reduce_sequence_executor_clos.h"

extern template class ops_hccl::InsV2AllReduceSequenceExecutorClos<
    all_reduce_clos_ut::FakeTopoMatch, all_reduce_clos_ut::FakeTemplate<0>, all_reduce_clos_ut::FakeTemplate<1>,
    all_reduce_clos_ut::FakeTemplate<2>, all_reduce_clos_ut::FakeTemplate<3>>;

namespace {

using namespace ops_hccl;
using namespace all_reduce_clos_ut;

struct ClosExecCtx {
    OpParam param;
    AlgResourceCtxSerializable resCtx;
    std::vector<uint8_t> inputBuf;
    std::vector<uint8_t> outputBuf;
    std::vector<uint8_t> cclBuf;
};

std::vector<u32> MakeRanks(u32 rankSize)
{
    std::vector<u32> ranks(rankSize);
    for (u32 i = 0; i < rankSize; ++i) {
        ranks[i] = i;
    }
    return ranks;
}

std::unique_ptr<ClosExecCtx> MakeCtx(u32 rankSizeLevel0, u32 rankSizeLevel1)
{
    auto ctx = std::make_unique<ClosExecCtx>();
    ctx->inputBuf.assign(1024, 0);
    for (size_t i = 0; i < ctx->inputBuf.size(); ++i) {
        ctx->inputBuf[i] = static_cast<uint8_t>((i * 7 + 3) & 0xff);
    }
    ctx->outputBuf.assign(1024, 0);
    ctx->cclBuf.assign(4096, 0);

    ctx->param.DataDes.dataType = HCCL_DATA_TYPE_FP32;
    ctx->param.DataDes.count = 16; // 64B
    ctx->param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
    ctx->param.inputPtr = ctx->inputBuf.data();
    ctx->param.inputSize = ctx->inputBuf.size();
    ctx->param.outputPtr = ctx->outputBuf.data();
    ctx->param.outputSize = ctx->outputBuf.size();

    AlgResourceCtxSerializable& res = ctx->resCtx;
    res.cclMem.addr = ctx->cclBuf.data();
    res.cclMem.size = ctx->cclBuf.size();
    res.threads = {1};
    res.notifyNumOnMainThread = 0;
    res.topoInfo.userRank = 0;
    res.topoInfo.userRankSize = rankSizeLevel0 * rankSizeLevel1;
    res.algHierarchyInfo.infos = {{MakeRanks(rankSizeLevel0)}, {MakeRanks(rankSizeLevel1)}};
    res.channels.resize(2);
    if (rankSizeLevel0 > 1) {
        for (u32 r = 1; r < rankSizeLevel0; ++r) {
            ChannelInfo ch{};
            ch.isValid = true;
            ch.remoteRank = r;
            res.channels[0].push_back(ch);
        }
    }
    if (rankSizeLevel1 > 1) {
        for (u32 r = 1; r < rankSizeLevel1; ++r) {
            ChannelInfo ch{};
            ch.isValid = true;
            ch.remoteRank = r;
            res.channels[1].push_back(ch);
        }
    }
    return ctx;
}

HcclResult RunClosExec(ClosExecCtx& ctx)
{
    ops_hccl::InsV2AllReduceSequenceExecutorClos<
        FakeTopoMatch, FakeTemplate<0>, FakeTemplate<1>, FakeTemplate<2>, FakeTemplate<3>>
        exec;
    return exec.Orchestrate(ctx.param, ctx.resCtx);
}

TEST(AllReduceClosSingleRankExecutor, SingleRankSkipsAllSetChannelsAndCopiesOutput)
{
    auto ctx = MakeCtx(1, 1);
    ResetCounters();

    HcclResult ret = RunClosExec(*ctx);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(g_setCalls[i], 0) << "单 rank 退化层级不应调用 SetchannelsPerRank, role=" << i;
    }
    EXPECT_EQ(g_kernelCalls[0], 1);
    EXPECT_EQ(g_kernelCalls[3], 1);
    EXPECT_EQ(g_kernelCalls[1], 0);
    EXPECT_EQ(g_kernelCalls[2], 0);
    EXPECT_EQ(std::memcmp(ctx->outputBuf.data(), ctx->inputBuf.data(), 64), 0) << "1+1 场景数据应落 output";
}

TEST(AllReduceClosSingleRankExecutor, Level0SingleSkipsOnlyLevel0SetChannels)
{
    auto ctx = MakeCtx(1, 2);
    ResetCounters();

    HcclResult ret = RunClosExec(*ctx);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(g_setCalls[0], 0);
    EXPECT_EQ(g_setCalls[3], 0);
    EXPECT_EQ(g_setCalls[1], 1);
    EXPECT_EQ(g_setCalls[2], 1);
    EXPECT_EQ(g_setChannelSizes[1], 1);
    EXPECT_EQ(g_setChannelSizes[2], 1);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(g_kernelCalls[i], 1) << "role=" << i;
    }
    EXPECT_EQ(std::memcmp(ctx->outputBuf.data(), ctx->inputBuf.data(), 64), 0);
}

TEST(AllReduceClosSingleRankExecutor, Level1SingleSkipsOnlyLevel1SetChannels)
{
    auto ctx = MakeCtx(2, 1);
    ResetCounters();

    HcclResult ret = RunClosExec(*ctx);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(g_setCalls[0], 1);
    EXPECT_EQ(g_setCalls[3], 1);
    EXPECT_EQ(g_setCalls[1], 0);
    EXPECT_EQ(g_setCalls[2], 0);
    EXPECT_EQ(g_setChannelSizes[0], 1);
    EXPECT_EQ(g_setChannelSizes[3], 1);
    EXPECT_EQ(g_kernelCalls[0], 1);
    EXPECT_EQ(g_kernelCalls[3], 1);
    EXPECT_EQ(g_kernelCalls[1], 0);
    EXPECT_EQ(g_kernelCalls[2], 0);
}

TEST(AllReduceClosSingleRankExecutor, MultiRankCallsSetChannelsForBothLevels)
{
    auto ctx = MakeCtx(2, 2);
    ResetCounters();

    HcclResult ret = RunClosExec(*ctx);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(g_setCalls[i], 1) << "多 rank 层级应调用 SetchannelsPerRank, role=" << i;
        EXPECT_EQ(g_kernelCalls[i], 1) << "role=" << i;
    }
    EXPECT_EQ(g_setChannelSizes[0], 1);
    EXPECT_EQ(g_setChannelSizes[1], 1);
}

} // namespace

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 建链摘要去重 UT（直编 op_common.cc）：BuildChannelInfo 的分配摘要按
 * (comm, channelHandle, tag, opType) 键与六字段比对去重，稳定配置下收敛为一行。
 * 1. INFO 门控：INFO 关闭（生产默认）不构造 key、不维护缓存，零日志；运行期打开后首条摘要立即可见
 * 2. 稳定去重：同一键且六字段全等（remoteRank/protocol/portGroupSize/dieId/远端地址/大小）只打一条
 * 3. 变化重印：任一字段（端口组大小）与缓存不同即重打——缓存仅保留最后一次摘要（无多正文窗口），
 *    A→B→A 序列会重打 3 条
 * 日志经 DlogRecord 强定义桩捕获（见 stub/channel_summary_log_stub.cc），INFO 开关由 mock 控制。
 */
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#include "alg_param.h"
#include "channel_summary_log_stub.h"
#include "hcomm_stub.h"
#include "log.h"
#include "op_common.h"
#include "securec.h"

using namespace ops_hccl;
using namespace ut_stub;

namespace {
constexpr char SUMMARY_UT_TAG[] = "channel_summary_ut";
constexpr char CHANNEL_SUMMARY_LOG_KEYWORD[] = "[BuildChannelInfo]";

HcclComm FakeComm(uintptr_t id) { return reinterpret_cast<HcclComm>(id); }

OpParam BuildAllocParam()
{
    OpParam param{};
    param.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    param.opMode = OpMode::OPBASE;
    EXPECT_EQ(strcpy_s(param.tag, sizeof(param.tag), SUMMARY_UT_TAG), EOK);
    return param;
}

// 构造单条 device 建链请求：HcclGetChannel 归堆后仅 device 队列建链一次
HcclChannelDesc BuildChannelRequest()
{
    HcclChannelDesc desc{};
    desc.remoteRank = 1;
    desc.localEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    desc.remoteEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    return desc;
}
} // namespace

class ChannelAllocSummaryTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        g_resources = MockResources{};
        // 去重缓存以 comm 为键成分：每个用例递增 comm 地址，隔离 thread_local 状态的跨用例残留
        comm_ = FakeComm(++commId_);
        MOCKER(HcclGetThread).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(HcclCheckLogLevel).stubs().will(invoke(CheckLogLevel));
        channel_summary_log_ut::ResetChannelLogs();
    }

    void TearDown() override { GlobalMockObject::verify(); }

    // INFO 开关由用例控制，其余级别恒关（ERROR 分支计数不受影响）
    static bool CheckLogLevel(int logType, int)
    {
        return logType == HCCL_LOG_INFO && channel_summary_log_ut::IsInfoLogEnabled();
    }

    // 端到端建链一次：1 条 device 通道，走 HcclGetChannelImpl → BuildChannelInfo → 摘要去重状态机
    HcclResult LinkOnce()
    {
        OpParam param = BuildAllocParam();
        AlgResourceRequest resRequest;
        resRequest.channels.push_back({BuildChannelRequest()});
        AlgResourceCtxSerializable resCtx;
        return HcclGetChannel(comm_, param, resRequest, &resCtx);
    }

    HcclComm comm_ = nullptr;
    inline static uintptr_t commId_ = 0;
};

/* ---------------- INFO 门控 ---------------- */

// INFO 关闭（生产默认）时不构造 key、不维护缓存，零日志；运行期打开 INFO 后首条摘要立即可见
TEST_F(ChannelAllocSummaryTest, InfoGateSkipsStateAndKeepsFirstSummaryVisible)
{
    channel_summary_log_ut::SetInfoLogEnabled(false);
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    EXPECT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 0u);

    channel_summary_log_ut::SetInfoLogEnabled(true);
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    EXPECT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 1u);
}

/* ---------------- 稳定去重与变化重印 ---------------- */

// 稳定配置：同一 (comm, channelHandle, tag, opType) 且六字段全等时只打一条
TEST_F(ChannelAllocSummaryTest, StableAllocLoggedOnce)
{
    channel_summary_log_ut::SetInfoLogEnabled(true);
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    ASSERT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 1u);
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    EXPECT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 1u);
}

// 任一字段变化（端口组大小）触发重印；缓存仅保留最后一次摘要：2→5→2 每次都与缓存不同，
// 各打一条共 3 条（建链缓存无多正文窗口，与切分侧 8 变体窗口的语义不同）
TEST_F(ChannelAllocSummaryTest, FieldChangeReprints)
{
    channel_summary_log_ut::SetInfoLogEnabled(true);
    g_resources.endpointPortGroupSize = 2;
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    ASSERT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 1u);

    g_resources.endpointPortGroupSize = 5;
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    ASSERT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 2u);

    g_resources.endpointPortGroupSize = 2;
    ASSERT_EQ(LinkOnce(), HCCL_SUCCESS);
    EXPECT_EQ(channel_summary_log_ut::CountChannelLogs(CHANNEL_SUMMARY_LOG_KEYWORD), 3u);
}

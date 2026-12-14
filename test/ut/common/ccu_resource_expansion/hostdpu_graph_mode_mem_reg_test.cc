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
 * hostDPU 图模式远端内存注册旁路 UT（直编 op_common.cc，内存注册经 HcclCommMemReg 桩计数）：
 * GE图模式下hostDPU复用AICPU流程，建链期注册用户内存供对端直访；但GE卸载图前无远端内存反注册机制，
 * 内存先于链销毁释放会导致下游报错，故hostDPU组网的图模式旁路注册、回退ccl中转：
 * 1. IsGraphModeRemoteMemAccessEnabled：仅图模式(OFFLOAD)且非hostDPU组网时使能
 * 2. HcclGetChannel：hostDPU图模式不注册用户内存；非hostDPU图模式保持注册；OPBASE恒不注册
 * 3. 建链期（携带一条建链请求，分别覆盖 device 链路与 hostDPU 使用的 host 链路）：hostDPU图模式不下发内存句柄、
 *    不查询对端注册内存（远端地址保持为空）；非hostDPU图模式下发内存句柄并回填对端注册内存地址
 */
#include <gtest/gtest.h>

#include "alg_param.h"
#include "hcomm_stub.h"
#include "hostdpu_nda_stub.h"
#include "op_common.h"
#include "securec.h"

using namespace ops_hccl;
using namespace ut_stub;

namespace {
HcclComm FakeComm(uintptr_t id) { return reinterpret_cast<HcclComm>(id); }

// 构造图模式算子参数：输入/输出内存均非空，注册时输入、输出各注册一次
OpParam BuildMemRegParam(OpMode opMode)
{
    OpParam param{};
    param.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    param.opMode = opMode;
    param.inputPtr = reinterpret_cast<void*>(0x1000);
    param.inputSize = GRAPH_MODE_REMOTE_MEM_SIZE;
    param.outputPtr = reinterpret_cast<void*>(0x2000);
    param.outputSize = GRAPH_MODE_REMOTE_MEM_SIZE;
    EXPECT_EQ(strcpy_s(param.tag, sizeof(param.tag), MEM_REG_PARAM_TAG), EOK);
    return param;
}

// 建链请求为空（无通道），HcclGetChannel只执行内存注册与请求归堆，不触发建链
HcclResult GetChannelWithoutLink(bool hostDpuOnly, OpMode opMode)
{
    OpParam param = BuildMemRegParam(opMode);
    AlgResourceRequest resRequest;
    AlgResourceCtxSerializable resCtx;
    resCtx.topoInfo.hostDpuOnly = hostDpuOnly;
    return HcclGetChannel(FakeComm(0x10), param, resRequest, &resCtx);
}

// 构造单条建链请求：DEVICE端点归入device建链队列，HOST端点（hostDPU实际使用的链路）归入host建链队列
HcclChannelDesc BuildChannelRequest(EndpointLocType locType)
{
    HcclChannelDesc desc{};
    desc.remoteRank = 1;
    desc.localEndpoint.loc.locType = locType;
    desc.remoteEndpoint.loc.locType = locType;
    return desc;
}

} // namespace

class HostDpuGraphModeMemRegTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ut::NdaStubReset();
        g_resources = MockResources{};
    }

    // 端到端建链：携带一条建链请求，resCtx回填通道信息供断言
    HcclResult GetChannelWithLink(bool hostDpuOnly, OpMode opMode, AlgResourceCtxSerializable& resCtx)
    {
        OpParam param = BuildMemRegParam(opMode);
        param.engine = engine_;
        AlgResourceRequest resRequest;
        resRequest.channels.push_back({BuildChannelRequest(locType_)});
        resCtx.topoInfo.hostDpuOnly = hostDpuOnly;
        return HcclGetChannel(FakeComm(0x10), param, resRequest, &resCtx);
    }

    EndpointLocType locType_ = ENDPOINT_LOC_TYPE_DEVICE;
    CommEngine engine_ = CommEngine::COMM_ENGINE_AICPU_TS;
};

/* ---------------- 判定：图模式 且 非hostDPU组网 ---------------- */

TEST_F(HostDpuGraphModeMemRegTest, RemoteMemAccessEnabledOnlyForNonHostDpuGraphMode)
{
    TopoInfoWithNetLayerDetails topo;
    topo.hostDpuOnly = false;
    EXPECT_TRUE(IsGraphModeRemoteMemAccessEnabled(topo, OpMode::OFFLOAD));
    EXPECT_FALSE(IsGraphModeRemoteMemAccessEnabled(topo, OpMode::OPBASE));

    topo.hostDpuOnly = true;
    EXPECT_FALSE(IsGraphModeRemoteMemAccessEnabled(topo, OpMode::OFFLOAD));
}

/* ---------------- 端到端：建链期用户内存注册 ---------------- */

TEST_F(HostDpuGraphModeMemRegTest, HostDpuGraphModeSkipsMemRegistration)
{
    // hostDPU组网 + 图模式：旁路内存注册（GE卸载图前无反注册机制，链销毁时内存已释放）
    ASSERT_EQ(GetChannelWithoutLink(true, OpMode::OFFLOAD), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.memRegCount, 0u);
}

TEST_F(HostDpuGraphModeMemRegTest, NonHostDpuGraphModeKeepsMemRegistration)
{
    ASSERT_EQ(GetChannelWithoutLink(false, OpMode::OFFLOAD), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.memRegCount, 2u); // 输入、输出各注册一次
}

TEST_F(HostDpuGraphModeMemRegTest, OpbaseNeverRegistersMem)
{
    for (bool hostDpuOnly : {false, true}) {
        ASSERT_EQ(GetChannelWithoutLink(hostDpuOnly, OpMode::OPBASE), HCCL_SUCCESS);
        EXPECT_EQ(g_resources.memRegCount, 0u);
    }
}

/* ---------------- 端到端：建链期的内存句柄下发与对端注册内存回填 ---------------- */

TEST_F(HostDpuGraphModeMemRegTest, HostDpuGraphModeSkipsMemHandlesAndRemoteBuffQuery)
{
    // 建链请求不携带内存句柄、不查询对端注册内存（远端地址保持为空）；ccl buffer仍正常交换
    AlgResourceCtxSerializable resCtx;
    ASSERT_EQ(GetChannelWithLink(true, OpMode::OFFLOAD, resCtx), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.channelAcquireCalls, 1u);
    EXPECT_EQ(g_resources.acquiredMemHandleNum, 0u);
    EXPECT_EQ(g_resources.remoteMemsQueryCount, 0u);
    ASSERT_EQ(resCtx.channels.size(), 1u);
    ASSERT_EQ(resCtx.channels[0].size(), 1u);
    const ChannelInfo& channel = resCtx.channels[0][0];
    EXPECT_EQ(channel.remoteInputGraphMode.addr, nullptr);
    EXPECT_EQ(channel.remoteOutputGraphMode.addr, nullptr);
    EXPECT_NE(channel.remoteCclMem.addr, nullptr);
}

TEST_F(HostDpuGraphModeMemRegTest, HostDpuGraphModeHostLinkSkipsMemHandlesAndRemoteBuffQuery)
{
    // hostDPU的host端点链路归入host建链队列，由DPU线程引擎（COMM_ENGINE_CPU）建链，旁路口径与device链路一致
    locType_ = ENDPOINT_LOC_TYPE_HOST;
    engine_ = CommEngine::COMM_ENGINE_CPU;
    AlgResourceCtxSerializable resCtx;
    ASSERT_EQ(GetChannelWithLink(true, OpMode::OFFLOAD, resCtx), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.channelAcquireCalls, 1u);
    EXPECT_EQ(g_resources.acquiredEngine, CommEngine::COMM_ENGINE_CPU);
    EXPECT_EQ(g_resources.acquiredMemHandleNum, 0u);
    EXPECT_EQ(g_resources.remoteMemsQueryCount, 0u);
    ASSERT_EQ(resCtx.channels.size(), 1u);
    ASSERT_EQ(resCtx.channels[0].size(), 1u);
    EXPECT_EQ(resCtx.channels[0][0].remoteOutputGraphMode.addr, nullptr);
    EXPECT_NE(resCtx.channels[0][0].remoteCclMem.addr, nullptr);
}

TEST_F(HostDpuGraphModeMemRegTest, NonHostDpuGraphModePassesMemHandlesAndFillsRemoteBuff)
{
    AlgResourceCtxSerializable resCtx;
    ASSERT_EQ(GetChannelWithLink(false, OpMode::OFFLOAD, resCtx), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.acquiredMemHandleNum, 2u); // 输入、输出两个内存句柄随建链下发
    EXPECT_EQ(g_resources.remoteMemsQueryCount, 2u);
    ASSERT_EQ(resCtx.channels.size(), 1u);
    ASSERT_EQ(resCtx.channels[0].size(), 1u);
    EXPECT_EQ(resCtx.channels[0][0].remoteInputGraphMode.addr, reinterpret_cast<void*>(GRAPH_MODE_REMOTE_INPUT_ADDR));
    EXPECT_EQ(resCtx.channels[0][0].remoteOutputGraphMode.addr, reinterpret_cast<void*>(GRAPH_MODE_REMOTE_OUTPUT_ADDR));
}

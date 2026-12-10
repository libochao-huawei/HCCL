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
 * hostDPU NDA 链路位图消费方 UT（直编 op_common.cc 与 hostdpu_feature_negotiation.cc）：
 * 闭环检视意见——CheckSupportNda 与 HcclGetChannel 的位图选路（HcclGetChannelImpl 同 TU 不可桩，
 * 归堆逻辑已提取为 SplitChannelsByNdaSupport 供直测）无 UT 覆盖：
 * 1. CheckSupportNda：NDA主板+双层拓扑+协商位图NDA位置位 → 支持；位图0/单层拓扑 → 不支持
 * 2. 端到端缓存链路：NegotiateHostDpuFeatures（协商原语桩注入全域位图）写 per-comm 终态缓存 →
 *    GetNegotiatedHostDpuFeatures 建链路径 comm 回读缓存命中 → SplitChannelsByNdaSupport 把
 *    HOST 端点归入 device 建链队列（HcclGetChannel 真实调用路径的归堆判定）
 * 3. 负例：协商位图0（全域任一rank不支持）/协商基础设施失败（DEGRADED终态）→ HOST 端点归 host 队列
 */
#include <gtest/gtest.h>

#include "alg_param.h"
#include "hostdpu_feature_negotiation.h"
#include "hostdpu_nda_stub.h"
#include "op_common.h"

using namespace ops_hccl;

namespace {
HcclComm FakeComm(uintptr_t id) { return reinterpret_cast<HcclComm>(id); }

// 构造hostDPU组网被测topoInfo：A5(950)双层拓扑、host侧代表端点、全量有效位
void SetupNdaTopo(TopoInfoWithNetLayerDetails& topo)
{
    topo = TopoInfoWithNetLayerDetails{};
    topo.hostDpuOnly = true;
    topo.deviceType = HcclDevType::DEV_TYPE_950;
    topo.topoLevelNums = 2;
    topo.userRankSize = 2;
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    topo.hostDpuEndpoint = ep;
}

// 构造单层混合端点建链请求：1条HOST端点(rank=1) + 1条DEVICE端点(rank=2)
AlgResourceRequest BuildMixedChannelRequest()
{
    AlgResourceRequest resRequest;
    HcclChannelDesc hostChannel{};
    hostChannel.remoteRank = 1;
    hostChannel.localEndpoint.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    HcclChannelDesc deviceChannel{};
    deviceChannel.remoteRank = 2;
    deviceChannel.localEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    resRequest.channels.push_back({hostChannel, deviceChannel});
    return resRequest;
}

// 构造白名单内集合算子的OpParam（NDA 建链仅在 AICPU 直投时成立）
OpParam BuildAllReduceParam()
{
    OpParam param{};
    param.opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    return param;
}

// 启用NDA主板判定前置（UBX 350L主板）
void EnableNdaMainboard()
{
    ut::g_ndaStub.aclDeviceMockEnabled = true;
    ut::g_ndaStub.mainBoardQueryOk = true;
    ut::g_ndaStub.mockMainBoardId = 0x44; // UBX(350L)
}
} // namespace

class HostDpuNdaChannelTest : public ::testing::Test {
protected:
    void SetUp() override { ut::NdaStubReset(); }
};

/* ---------------- CheckSupportNda：topoInfo 注入位图 + 主板判定 ---------------- */

TEST_F(HostDpuNdaChannelTest, CheckSupportNdaTrueWhenNdaBitSet)
{
    EnableNdaMainboard();
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    topo.allDpuSupportFeatures = HOSTDPU_FEATURE_BIT_NDA;
    bool isSupportNda = false;
    ASSERT_EQ(CheckSupportNda(FakeComm(0x1), &topo, isSupportNda), HCCL_SUCCESS);
    EXPECT_TRUE(isSupportNda);
}

TEST_F(HostDpuNdaChannelTest, CheckSupportNdaFalseWhenNdaBitClear)
{
    // 负例：协商位图NDA位为0（未协商/全域任一rank本端不支持NDA）
    EnableNdaMainboard();
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    topo.allDpuSupportFeatures = 0;
    bool isSupportNda = true;
    ASSERT_EQ(CheckSupportNda(FakeComm(0x2), &topo, isSupportNda), HCCL_SUCCESS);
    EXPECT_FALSE(isSupportNda);
}

TEST_F(HostDpuNdaChannelTest, CheckSupportNdaFalseWhenSingleLevelTopo)
{
    // 负例：单层拓扑（历史CLOS约束保持，位图置位也不放行）
    EnableNdaMainboard();
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    topo.topoLevelNums = 1;
    topo.allDpuSupportFeatures = HOSTDPU_FEATURE_BIT_NDA;
    bool isSupportNda = true;
    ASSERT_EQ(CheckSupportNda(FakeComm(0x3), &topo, isSupportNda), HCCL_SUCCESS);
    EXPECT_FALSE(isSupportNda);
}

/* ---------------- 端到端：协商写缓存 → comm回读命中 → 消费方归堆 ---------------- */

TEST_F(HostDpuNdaChannelTest, NegotiatedCacheHitRoutesHostChannelToDevice)
{
    // 正例：协商（桩注入全域NDA位）写终态缓存 → GetNegotiated 缓存命中 → CheckSupportNda 支持 →
    // HcclGetChannel 归堆逻辑把 HOST 端点归入 device 建链队列
    ut::g_ndaStub.mockLocalFeatures = HOSTDPU_FEATURE_BIT_NDA;
    ut::g_ndaStub.mockAllRankFeatures = HOSTDPU_FEATURE_BIT_NDA;
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(FakeComm(0x4), HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_BIT_NDA); // 协商结果设置到能力位

    // 建链路径无topoInfo，经 comm 回读同一份缓存命中
    uint32_t features = 0;
    ASSERT_EQ(GetNegotiatedHostDpuFeatures(FakeComm(0x4), &features), HCCL_SUCCESS);
    EXPECT_EQ(features, HOSTDPU_FEATURE_BIT_NDA);

    // 消费方1：CheckSupportNda 判支持
    EnableNdaMainboard();
    bool isSupportNda = false;
    ASSERT_EQ(CheckSupportNda(FakeComm(0x4), &topo, isSupportNda), HCCL_SUCCESS);
    EXPECT_TRUE(isSupportNda);

    // 消费方2：HcclGetChannel 归堆判定——HOST 端点归入 device 建链队列
    AlgResourceRequest resRequest = BuildMixedChannelRequest();
    OpParam param = BuildAllReduceParam();
    std::vector<std::vector<HcclChannelDesc>> deviceChannelRequests;
    std::vector<std::vector<HcclChannelDesc>> hostChannelRequests;
    ASSERT_EQ(
        SplitChannelsByNdaSupport(param, resRequest, isSupportNda, deviceChannelRequests, hostChannelRequests),
        HCCL_SUCCESS);
    // DEVICE 端点恒走 device 建链；HOST 端点 NDA 放行后同样归入 device 建链队列（本 level 无 host 建链）。
    // 遍历顺序 = 请求内通道顺序（先 HOST(rank=1) 后 DEVICE(rank=2)），逐项校验归堆去向
    ASSERT_EQ(deviceChannelRequests[0].size(), 2u);
    EXPECT_EQ(deviceChannelRequests[0][0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_HOST);
    EXPECT_EQ(deviceChannelRequests[0][0].remoteRank, 1u);
    EXPECT_EQ(deviceChannelRequests[0][1].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(deviceChannelRequests[0][1].remoteRank, 2u);
    ASSERT_EQ(hostChannelRequests[0].size(), 0u);
}

TEST_F(HostDpuNdaChannelTest, CpuEngineRoutesHostChannelToHostQueue)
{
    // 负例（缺陷回归）：NDA 位已协商置位，但本次执行引擎为 CPU（PROXY inline / 基线 DPU 宿主侧下发）
    // → HOST 端点必须归 host 建链队列，否则会建成无数据面实现的 AicpuTsRoceHostLocChannel
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    topo.allDpuSupportFeatures = HOSTDPU_FEATURE_BIT_NDA;
    EnableNdaMainboard();
    bool isSupportNda = false;
    ASSERT_EQ(CheckSupportNda(FakeComm(0x7), &topo, isSupportNda), HCCL_SUCCESS);
    EXPECT_TRUE(isSupportNda);

    AlgResourceRequest resRequest = BuildMixedChannelRequest();
    OpParam param = BuildAllReduceParam();
    param.engine = CommEngine::COMM_ENGINE_CPU;
    std::vector<std::vector<HcclChannelDesc>> deviceChannelRequests;
    std::vector<std::vector<HcclChannelDesc>> hostChannelRequests;
    ASSERT_EQ(
        SplitChannelsByNdaSupport(param, resRequest, isSupportNda, deviceChannelRequests, hostChannelRequests),
        HCCL_SUCCESS);
    // DEVICE 端点恒走 device 建链；HOST 端点因 engine=CPU 归 host 建链队列
    ASSERT_EQ(deviceChannelRequests[0].size(), 1u);
    EXPECT_EQ(deviceChannelRequests[0][0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(deviceChannelRequests[0][0].remoteRank, 2u);
    ASSERT_EQ(hostChannelRequests[0].size(), 1u);
    EXPECT_EQ(hostChannelRequests[0][0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_HOST);
    EXPECT_EQ(hostChannelRequests[0][0].remoteRank, 1u);
}

TEST_F(HostDpuNdaChannelTest, NegotiatedZeroBitmapFallsBackToHost)
{
    // 负例：协商位图为0（全域任一rank本端不支持NDA）→ 缓存命中返回0 → HOST 端点归 host 建链队列
    ut::g_ndaStub.mockLocalFeatures = HOSTDPU_FEATURE_ALL_BITS;
    ut::g_ndaStub.mockAllRankFeatures = 0; // 模拟全域存在低配rank
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(FakeComm(0x5), HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);

    uint32_t features = 0xFFFFFFFF;
    ASSERT_EQ(GetNegotiatedHostDpuFeatures(FakeComm(0x5), &features), HCCL_SUCCESS);
    EXPECT_EQ(features, 0u); // 缓存命中但位图全0

    AlgResourceRequest resRequest = BuildMixedChannelRequest();
    OpParam param = BuildAllReduceParam();
    std::vector<std::vector<HcclChannelDesc>> deviceChannelRequests;
    std::vector<std::vector<HcclChannelDesc>> hostChannelRequests;
    ASSERT_EQ(
        SplitChannelsByNdaSupport(param, resRequest, false, deviceChannelRequests, hostChannelRequests), HCCL_SUCCESS);
    ASSERT_EQ(hostChannelRequests[0].size(), 1u);
    EXPECT_EQ(hostChannelRequests[0][0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_HOST);
    EXPECT_EQ(hostChannelRequests[0][0].remoteRank, 1u);
    ASSERT_EQ(deviceChannelRequests[0].size(), 1u);
    EXPECT_EQ(deviceChannelRequests[0][0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_DEVICE);
    EXPECT_EQ(deviceChannelRequests[0][0].remoteRank, 2u);
}

TEST_F(HostDpuNdaChannelTest, NegotiationFailDegradeDisablesNda)
{
    // 负例：协商基础设施失败 → DEGRADED 终态缓存 → comm 回读返回0 → HOST 端点归 host 建链队列
    ut::g_ndaStub.mockLocalFeatures = HOSTDPU_FEATURE_BIT_NDA;
    ut::g_ndaStub.mockNegotiateRet = HCCL_E_INTERNAL;
    TopoInfoWithNetLayerDetails topo;
    SetupNdaTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(FakeComm(0x6), HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u); // 整体降级

    uint32_t features = 0xFFFFFFFF;
    ASSERT_EQ(GetNegotiatedHostDpuFeatures(FakeComm(0x6), &features), HCCL_SUCCESS);
    EXPECT_EQ(features, 0u); // DEGRADED 条目一律按不支持

    AlgResourceRequest resRequest = BuildMixedChannelRequest();
    OpParam param = BuildAllReduceParam();
    std::vector<std::vector<HcclChannelDesc>> deviceChannelRequests;
    std::vector<std::vector<HcclChannelDesc>> hostChannelRequests;
    ASSERT_EQ(
        SplitChannelsByNdaSupport(param, resRequest, false, deviceChannelRequests, hostChannelRequests), HCCL_SUCCESS);
    ASSERT_EQ(hostChannelRequests[0].size(), 1u);
    EXPECT_EQ(hostChannelRequests[0][0].localEndpoint.loc.locType, ENDPOINT_LOC_TYPE_HOST);
    EXPECT_EQ(deviceChannelRequests[0].size(), 1u);
}

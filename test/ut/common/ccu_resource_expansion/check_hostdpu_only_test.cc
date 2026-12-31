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
 * host-DPU 判定 UT（直编 op_common.cc、topo_host.cc）：
 * 只剩一个主机侧层的拓扑（如显式选层只保留层 3）没有设备侧链路，即使只有一台服务器，判定也应继续按端点位置进行；
 * 只有"单台服务器且多层网络"不使用 host-DPU。
 * CalcHostDPUOnly 在建立物理层之前执行，此时该拓扑的层级数仍为 1；
 * CheckHostDPUOnly 在建立物理层之后执行，该拓扑已被补成两级（层级数为 2），未补层的单级拓扑仍不使用 host-DPU。
 * HcclRankGraph* 查询接口为弱符号，本文件提供强定义：每个网络层都返回"一个覆盖全部 rank 的 CLOS 层"，
 * 端点位置由 g_endpointOnHost 控制。
 */
#include <gtest/gtest.h>

#include <vector>

#include "alg_param.h"
#include "hccl_rank_graph_dl.h"
#include "op_common.h"
#include "topo_host.h"

using namespace ops_hccl;

namespace {
bool g_endpointOnHost = true;
constexpr uint32_t DEFAULT_ENDPOINT_NUM = 1;
uint32_t g_endpointNum = DEFAULT_ENDPOINT_NUM;
uint32_t g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
// 网络层列表：{3} 表示只有一个主机侧层；{0, 3} 表示服务器内一层设备网络、跨服务器一层主机网络
std::vector<uint32_t> g_layers = {3};
const std::vector<uint32_t> TOPO_INSTS = {0};
const std::vector<u32> RANKS = {0, 1};
// 只剩一个主机侧层的拓扑，补层前后的层级数
constexpr u32 LEVEL_NUM_BEFORE_EXPANSION = 1;
constexpr u32 LEVEL_NUM_AFTER_EXPANSION = 2;

// serverNum：通信域内的服务器数；topoLevelNums：拓扑层级数
TopoInfoWithNetLayerDetails MakeTopo(u32 serverNum, u32 topoLevelNums)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.serverNum = serverNum;
    topo.userRankSize = RANKS.size();
    topo.topoLevelNums = topoLevelNums;
    // 与 ExtractNetLayerDetails 的结果一致：保存的网络层数等于网络层列表的长度
    topo.netLayerDetails.netLayerNum = static_cast<u32>(g_layers.size());
    return topo;
}

bool CalcJudgement(u32 serverNum, u32 topoLevelNums)
{
    auto topo = MakeTopo(serverNum, topoLevelNums);
    EXPECT_EQ(CalcHostDPUOnly(nullptr, &topo), HCCL_SUCCESS);
    return topo.hostDpuOnly;
}

bool CheckJudgement(u32 serverNum, u32 topoLevelNums)
{
    auto topo = MakeTopo(serverNum, topoLevelNums);
    bool hostDPUOnly = false;
    EXPECT_EQ(CheckHostDPUOnly(nullptr, &topo, hostDPUOnly), HCCL_SUCCESS);
    return hostDPUOnly;
}
} // namespace

// 弱符号的强定义：HcclRankGraph* 查询对每个网络层都返回"一个覆盖全部 rank 的 CLOS 层"
extern "C" {
HcclResult HcclRankGraphGetLayers(HcclComm, uint32_t** netLayers, uint32_t* netLayerNum)
{
    *netLayers = g_layers.data();
    *netLayerNum = static_cast<uint32_t>(g_layers.size());
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetTopoInstsByLayer(HcclComm, uint32_t, uint32_t** topoInsts, uint32_t* topoInstNum)
{
    *topoInsts = const_cast<uint32_t*>(TOPO_INSTS.data());
    *topoInstNum = TOPO_INSTS.size();
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetTopoType(HcclComm, uint32_t, uint32_t, CommTopo* topoType)
{
    *topoType = COMM_TOPO_CLOS;
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetRanksByTopoInst(HcclComm, uint32_t, uint32_t, uint32_t** ranks, uint32_t* rankNum)
{
    *ranks = const_cast<uint32_t*>(RANKS.data());
    *rankNum = RANKS.size();
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetEndpointNum(HcclComm, uint32_t, uint32_t, uint32_t* num)
{
    *num = g_endpointNum;
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetEndpointDesc(HcclComm, uint32_t, uint32_t, uint32_t* descNum, EndpointDesc* endpointDesc)
{
    if (descNum == nullptr || endpointDesc == nullptr) {
        return HCCL_E_PTR;
    }
    *descNum = g_endpointDescNum;
    endpointDesc[0] = EndpointDesc{};
    endpointDesc[0].loc.locType = g_endpointOnHost ? ENDPOINT_LOC_TYPE_HOST : ENDPOINT_LOC_TYPE_DEVICE;
    return HCCL_SUCCESS;
}
}

// ---------- CalcHostDPUOnly：在补层之前执行，只剩一个主机侧层的拓扑层级数仍为 1 ----------

// 只有一个主机侧层、只有一台服务器：没有设备侧链路，应判定为 host-DPU
TEST(CalcHostDpuOnlyTest, SingleHostLayerSingleServerIsHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {3};
    EXPECT_TRUE(CalcJudgement(1, LEVEL_NUM_BEFORE_EXPANSION));
}

// 只有一个主机侧层、有多台服务器：应判定为 host-DPU
TEST(CalcHostDpuOnlyTest, SingleHostLayerMultiServerIsHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {3};
    EXPECT_TRUE(CalcJudgement(2, LEVEL_NUM_BEFORE_EXPANSION));
}

// 对照：最高层的端点在设备侧，不判定为 host-DPU
TEST(CalcHostDpuOnlyTest, DeviceEndpointIsNotHostDpu)
{
    g_endpointOnHost = false;
    g_layers = {3};
    EXPECT_FALSE(CalcJudgement(2, LEVEL_NUM_BEFORE_EXPANSION));
}

// 只有一台服务器且是多层网络：即使最高层的端点在主机侧，也不使用 host-DPU
TEST(CalcHostDpuOnlyTest, SingleServerMultiLayerNetworkIsNotHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {0, 3};
    EXPECT_FALSE(CalcJudgement(1, LEVEL_NUM_AFTER_EXPANSION));
}

// 对照：多台服务器的多层网络不受"单机不使用 host-DPU"的限制
TEST(CalcHostDpuOnlyTest, MultiServerMultiLayerNetworkIsHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {0, 3};
    EXPECT_TRUE(CalcJudgement(2, LEVEL_NUM_AFTER_EXPANSION));
}

// 判定为 host-DPU 时记录本端的主机侧端点（能力协商据此查询本卡特性）
TEST(CalcHostDpuOnlyTest, RecordsHostEndpointWhenHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {3};
    auto topo = MakeTopo(1, LEVEL_NUM_BEFORE_EXPANSION);
    ASSERT_EQ(CalcHostDPUOnly(nullptr, &topo), HCCL_SUCCESS);
    ASSERT_TRUE(topo.hostDpuOnly);
    EXPECT_EQ(topo.hostDpuEndpoint.loc.locType, ENDPOINT_LOC_TYPE_HOST);
}

// ---------- CheckHostDPUOnly：在补层之后执行，只剩一个主机侧层的拓扑已被补成两级 ----------

// 补成两级后只有一台服务器：应判定为 host-DPU
TEST(CheckHostDpuOnlyTest, ExpandedSingleHostLayerSingleServerIsHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {3};
    EXPECT_TRUE(CheckJudgement(1, LEVEL_NUM_AFTER_EXPANSION));
}

// 补成两级后有多台服务器：应判定为 host-DPU
TEST(CheckHostDpuOnlyTest, ExpandedSingleHostLayerMultiServerIsHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {3};
    EXPECT_TRUE(CheckJudgement(2, LEVEL_NUM_AFTER_EXPANSION));
}

// 对照：补成两级但最高层的端点在设备侧，不判定为 host-DPU
TEST(CheckHostDpuOnlyTest, ExpandedSingleHostLayerDeviceEndpointIsNotHostDpu)
{
    g_endpointOnHost = false;
    g_layers = {3};
    EXPECT_FALSE(CheckJudgement(2, LEVEL_NUM_AFTER_EXPANSION));
}

// 只有一层且没有补层的拓扑：保持原有行为，不使用 host-DPU
TEST(CheckHostDpuOnlyTest, SingleLevelWithoutExpansionIsNotHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {3};
    EXPECT_FALSE(CheckJudgement(2, LEVEL_NUM_BEFORE_EXPANSION));
}

// 只有一台服务器且是多层网络：即使最高层的端点在主机侧，也不使用 host-DPU
TEST(CheckHostDpuOnlyTest, SingleServerMultiLayerNetworkIsNotHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {0, 3};
    EXPECT_FALSE(CheckJudgement(1, LEVEL_NUM_AFTER_EXPANSION));
}

// 对照：多台服务器的多层网络不受"单机不使用 host-DPU"的限制
TEST(CheckHostDpuOnlyTest, MultiServerMultiLayerNetworkIsHostDpu)
{
    g_endpointOnHost = true;
    g_layers = {0, 3};
    EXPECT_TRUE(CheckJudgement(2, LEVEL_NUM_AFTER_EXPANSION));
}

TEST(CheckHostDpuOnlyTest, RejectsHugeEndpointNum)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = HOST_DPU_ENDPOINT_NUM_GUARD_LIMIT + 1;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
    auto topo = MakeTopo(2, LEVEL_NUM_AFTER_EXPANSION);
    bool hostDPUOnly = true;
    EXPECT_EQ(CheckHostDPUOnly(nullptr, &topo, hostDPUOnly), HCCL_E_INTERNAL);
    EXPECT_FALSE(hostDPUOnly);
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
}

TEST(CheckHostDpuOnlyTest, AcceptsNormalEndpointNum)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
    auto topo = MakeTopo(2, LEVEL_NUM_AFTER_EXPANSION);
    bool hostDPUOnly = false;
    EXPECT_EQ(CheckHostDPUOnly(nullptr, &topo, hostDPUOnly), HCCL_SUCCESS);
    EXPECT_TRUE(hostDPUOnly);
}

TEST(CheckHostDpuOnlyTest, ZeroEndpointNumIsSafe)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = 0;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
    auto topo = MakeTopo(2, LEVEL_NUM_AFTER_EXPANSION);
    bool hostDPUOnly = true;
    EXPECT_EQ(CheckHostDPUOnly(nullptr, &topo, hostDPUOnly), HCCL_SUCCESS);
    EXPECT_FALSE(hostDPUOnly);
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
}

TEST(CheckHostDpuOnlyTest, RejectsEndpointDescCountExceedingRequest)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM + 1;
    auto topo = MakeTopo(2, LEVEL_NUM_AFTER_EXPANSION);
    bool hostDPUOnly = true;
    EXPECT_EQ(CheckHostDPUOnly(nullptr, &topo, hostDPUOnly), HCCL_E_INTERNAL);
    EXPECT_FALSE(hostDPUOnly);
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
}

TEST(CalcHostDpuOnlyTest, RejectsHugeEndpointNum)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = HOST_DPU_ENDPOINT_NUM_GUARD_LIMIT + 1;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
    auto topo = MakeTopo(2, LEVEL_NUM_BEFORE_EXPANSION);
    EXPECT_EQ(CalcHostDPUOnly(nullptr, &topo), HCCL_E_INTERNAL);
    EXPECT_FALSE(topo.hostDpuOnly);
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
}

TEST(CalcHostDpuOnlyTest, ZeroEndpointNumIsSafe)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = 0;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
    auto topo = MakeTopo(2, LEVEL_NUM_BEFORE_EXPANSION);
    EXPECT_EQ(CalcHostDPUOnly(nullptr, &topo), HCCL_SUCCESS);
    EXPECT_FALSE(topo.hostDpuOnly);
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
}

TEST(CalcHostDpuOnlyTest, RejectsEndpointDescCountExceedingRequest)
{
    g_endpointOnHost = true;
    g_layers = {3};
    g_endpointNum = DEFAULT_ENDPOINT_NUM;
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM + 1;
    auto topo = MakeTopo(2, LEVEL_NUM_BEFORE_EXPANSION);
    EXPECT_EQ(CalcHostDPUOnly(nullptr, &topo), HCCL_E_INTERNAL);
    EXPECT_FALSE(topo.hostDpuOnly);
    g_endpointDescNum = DEFAULT_ENDPOINT_NUM;
}

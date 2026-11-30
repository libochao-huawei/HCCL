/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "cost_model.h"
#include "ins_temp_all_gather_nhr.h"
#include "ins_temp_all_gather_mesh_1D_Z_axis_detour.h"

using namespace ops_hccl;

namespace {
CalcCostCoeffParam MakeAllGatherParam(const char* algName)
{
    CalcCostCoeffParam param;
    param.rankSize = 8;
    param.dataRatio = 1.0f;
    param.netType = CommTopo::COMM_TOPO_CLOS;
    param.inputBuffer = BufferType::INPUT;
    param.outputBuffer = BufferType::OUTPUT;
    param.scratchBuffer = BufferType::HCCL_BUFFER;
    param.portNum = {16};
    param.algName = algName;
    return param;
}
} // namespace

TEST(AllGatherNhrCostTest, MultiLinkAggregatesPhysicalSources)
{
    CalcCostCoeffParam single = MakeAllGatherParam("AicpuAllGatherSoleNHR");
    CalcCostCoeffParam multiLink = MakeAllGatherParam("AicpuAllGatherSoleNHRMultiLink");
    multiLink.phyLevelPortNums = {{16}, {16}};

    auto singleCost = InsTempAllGatherNHR::CalcCostCoeff(single);
    auto multiLinkCost = InsTempAllGatherNHR::CalcCostCoeff(multiLink);

    ASSERT_EQ(singleCost.size(), 1u);
    ASSERT_EQ(multiLinkCost.size(), 1u);
    EXPECT_NEAR(singleCost[0].A, 7.0f / (16.0f * 56.0e9f), 1e-14);
    EXPECT_NEAR(multiLinkCost[0].A, 7.0f / (32.0f * 56.0e9f), 1e-14);
    EXPECT_FLOAT_EQ(multiLinkCost[0].A, singleCost[0].A / 2.0f);
}

TEST(AllGatherNhrCostTest, IncompleteSourcesFallBackToAnchor)
{
    CalcCostCoeffParam multiLink = MakeAllGatherParam("AicpuAllGatherSoleNHRMultiLink");
    multiLink.phyLevelPortNums = {{16}, {}};

    auto cost = InsTempAllGatherNHR::CalcCostCoeff(multiLink);

    ASSERT_EQ(cost.size(), 1u);
    EXPECT_NEAR(cost[0].A, 7.0f / (16.0f * 56.0e9f), 1e-14);
}

// ZAxisDetour(SoleMeshConcur) level1 端口口径: Σ 原样传入 CLOS cost, 不做 /2 收敛。
// 分流分母取 level1 端口Σ, 不减半时 level0/level1 cost 恰好平衡, A = level0Bw/((level0Bw+Σ)*linkBw);
// 若恢复减半, CLOS 项 portNumEff 减半使 A1 翻倍并主导 max, A 将大于该平衡值而失败。
// 范围说明: 本用例仅锁 AllGather ZAxisDetour 模板口径(A1 恒传 isPod=false, 且无模板级 /=2)。
// 同构 ReduceScatter 模板在 POD 下仍把 isPod 透传给 CLOS(cost model 内部减半), 属既有行为, 不在本 PR 范围。
namespace {
CalcCostCoeffParam MakeZAxisDetourParam(u32 rankSize, std::vector<u32> level1Ports, bool isPod)
{
    CalcCostCoeffParam param;
    param.rankSize = rankSize;
    param.dataRatio = 1.0f;
    // isPod 只影响 C/D(kernelNum/taskNum); 本模板 A0 走 1DMESH、A1 恒传 isPod=false,
    // cost model 的 pod CLOS 减半仅作用于 CLOS, 故 isPod 对 A 无影响——用例对两值断言同期望 A。
    param.isPod = isPod;
    param.algName = "AicpuAllGatherSoleMeshConcur";
    param.inputBuffer = BufferType::INPUT;
    param.outputBuffer = BufferType::OUTPUT;
    // scratch 与 input 同, 仅跳过 input→scratch 拷贝 B 项; input≠output 的 B2 仍计入 B。
    // 本用例只断言 A, 不受 B 影响。
    param.scratchBuffer = BufferType::INPUT;
    param.phyLevelIdxs = {PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0, PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1};
    param.phyLevelNetTypes = {CommTopo::COMM_TOPO_1DMESH, CommTopo::COMM_TOPO_CLOS};
    param.phyLevelPortNums = {{2}, level1Ports};
    return param;
}
} // namespace

TEST(AllGatherZAxisDetourCostTest, Level1PortNumNotHalved)
{
    constexpr float LINK_BW = 56.0e9f;
    // isPod=false/true 均断言同期望 A: 本模板 A1 恒传 isPod=false、A0 走 1DMESH,
    // pod CLOS 减半无路径作用于 A, 锁死"任何机型均不减半"。
    for (bool isPod : {false, true}) {
        // {4,4}→Σ=8, rankSize=8: level0Bw=7, 平衡 A=7/(15*linkBw); 旧实现 /=2 得 portNum=4 → A=14/(15*linkBw)
        auto even = InsTempAllGatherMesh1D1DZAxisDetour::CalcCostCoeff(MakeZAxisDetourParam(8, {4, 4}, isPod));
        ASSERT_EQ(even.size(), 1u);
        EXPECT_NEAR(even[0].A, 7.0f / (15.0f * LINK_BW), 1e-14) << "isPod=" << isPod;

        // {3,3,1}→Σ=7, rankSize=4: level0Bw=3, 平衡 A=3/(10*linkBw); 旧实现 7/2=3 → A=7/(10*linkBw)
        auto odd = InsTempAllGatherMesh1D1DZAxisDetour::CalcCostCoeff(MakeZAxisDetourParam(4, {3, 3, 1}, isPod));
        ASSERT_EQ(odd.size(), 1u);
        EXPECT_NEAR(odd[0].A, 3.0f / (10.0f * LINK_BW), 1e-14) << "isPod=" << isPod;
    }
}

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
#include "ccu_temp_all_gather_nhr_1D_mem2mem.h"
#include "ccu_temp_all_reduce_nhr_1D_mem2mem.h"
#include "ccu_temp_broadcast_nhr_1D_mem2mem.h"
#include "ccu_temp_reduce_nhr_1D_mem2mem.h"
#include "ccu_temp_reduce_scatter_nhr_1D_mem2mem.h"

using namespace ops_hccl;

namespace {
constexpr u32 RANK_SIZE = 8;
constexpr float LINK_BW = 56.0e9f;
constexpr float CCU_COPY_BW = 200.0e9f;

CalcCostCoeffParam MakeCcuNhrParam(float dataRatio)
{
    CalcCostCoeffParam param;
    param.rankSize = RANK_SIZE;
    param.dataRatio = dataRatio;
    param.netType = CommTopo::COMM_TOPO_CLOS;
    param.inputBuffer = BufferType::INPUT;
    param.outputBuffer = BufferType::OUTPUT;
    param.scratchBuffer = BufferType::HCCL_BUFFER;
    param.portNum = {12};
    return param;
}

// NHR 每卡向 rankSize-1 个对端各发一份，n 份由各模板给出；A = n × (rankSize-1) / (端口数 × 链路带宽)
void ExpectTransferSlope(const CostModelParam& cost, float n, float portNum)
{
    const float expected = n * static_cast<float>(RANK_SIZE - 1) / (portNum * LINK_BW);
    EXPECT_NEAR(cost.A, expected, expected * 1e-4f);
}

using CalcCostCoeffFn = std::vector<CostModelParam> (*)(CalcCostCoeffParam);

// 双平面 12+20 口聚合为 32 口；单平面、或任一平面端口缺失时保持锚点平面的 12 口
void CheckParallelPlanePorts(CalcCostCoeffFn calcCost, float n, float dataRatio)
{
    CalcCostCoeffParam dualPlane = MakeCcuNhrParam(dataRatio);
    dualPlane.phyLevelPortNums = {{12}, {20}};
    CalcCostCoeffParam singlePlane = MakeCcuNhrParam(dataRatio);
    CalcCostCoeffParam incompletePlane = MakeCcuNhrParam(dataRatio);
    incompletePlane.phyLevelPortNums = {{12}, {}};

    const auto dualPlaneCost = calcCost(dualPlane);
    const auto singlePlaneCost = calcCost(singlePlane);
    const auto incompletePlaneCost = calcCost(incompletePlane);

    ASSERT_EQ(dualPlaneCost.size(), 1u);
    ASSERT_EQ(singlePlaneCost.size(), 1u);
    ASSERT_EQ(incompletePlaneCost.size(), 1u);
    ExpectTransferSlope(dualPlaneCost[0], n, 32.0f);
    ExpectTransferSlope(singlePlaneCost[0], n, 12.0f);
    ExpectTransferSlope(incompletePlaneCost[0], n, 12.0f);
}

// 同一物理层的端口列表含两个端口时（两个 die 各自出交换机的口数），原有口径取前两项之和；
// 锚点所在层另有平行平面时，在此基础上把各平面的端口全部相加
void CheckPortListWithTwoEntries(CalcCostCoeffFn calcCost, float n, float dataRatio)
{
    CalcCostCoeffParam twoEntries = MakeCcuNhrParam(dataRatio);
    twoEntries.portNum = {6, 2};
    CalcCostCoeffParam twoEntriesWithPlane = MakeCcuNhrParam(dataRatio);
    twoEntriesWithPlane.portNum = {6, 2};
    twoEntriesWithPlane.phyLevelPortNums = {{6, 2}, {4}};

    const auto twoEntriesCost = calcCost(twoEntries);
    const auto withPlaneCost = calcCost(twoEntriesWithPlane);

    ASSERT_EQ(twoEntriesCost.size(), 1u);
    ASSERT_EQ(withPlaneCost.size(), 1u);
    ExpectTransferSlope(twoEntriesCost[0], n, 8.0f);
    ExpectTransferSlope(withPlaneCost[0], n, 12.0f);
}
} // namespace

TEST(CcuNhrCostTest, PortListWithTwoEntriesKeepsOriginalSum)
{
    CheckPortListWithTwoEntries(CcuTempAllGatherNHR1DMem2Mem::CalcCostCoeff, 1.0f, 1.0f);
    CheckPortListWithTwoEntries(CcuTempAllReduceNHRMem2Mem1D::CalcCostCoeff, 2.0f / RANK_SIZE, 1.0f / RANK_SIZE);
    CheckPortListWithTwoEntries(CcuTempReduceScatterNHR1DMem2Mem::CalcCostCoeff, 1.0f, 1.0f);
    CheckPortListWithTwoEntries(CcuTempReduceNHR1DMem2Mem::CalcCostCoeff, 2.0f / RANK_SIZE, 1.0f / RANK_SIZE);
    CheckPortListWithTwoEntries(CcuTempBroadcastNHR1DMem2Mem::CalcCostCoeff, 2.0f / RANK_SIZE, 1.0f);
}

TEST(CcuNhrCostTest, AllGatherAggregatesParallelPlanePorts)
{
    CheckParallelPlanePorts(CcuTempAllGatherNHR1DMem2Mem::CalcCostCoeff, 1.0f, 1.0f);
}

TEST(CcuNhrCostTest, AllReduceAggregatesParallelPlanePorts)
{
    CheckParallelPlanePorts(CcuTempAllReduceNHRMem2Mem1D::CalcCostCoeff, 2.0f / RANK_SIZE, 1.0f / RANK_SIZE);
}

TEST(CcuNhrCostTest, ReduceScatterAggregatesParallelPlanePorts)
{
    CheckParallelPlanePorts(CcuTempReduceScatterNHR1DMem2Mem::CalcCostCoeff, 1.0f, 1.0f);
}

TEST(CcuNhrCostTest, ReduceAggregatesParallelPlanePorts)
{
    CheckParallelPlanePorts(CcuTempReduceNHR1DMem2Mem::CalcCostCoeff, 2.0f / RANK_SIZE, 1.0f / RANK_SIZE);
}

TEST(CcuNhrCostTest, BroadcastAggregatesParallelPlanePorts)
{
    CheckParallelPlanePorts(CcuTempBroadcastNHR1DMem2Mem::CalcCostCoeff, 2.0f / RANK_SIZE, 1.0f);
}

// kernel 收尾只把第 0 步未写出的 rankSize/2 个分片从 input 拷到 output，即整条向量的 0.5 份
TEST(CcuNhrCostTest, AllReduceLocalCopyCountsHalfVector)
{
    CalcCostCoeffParam param = MakeCcuNhrParam(1.0f / RANK_SIZE);

    const auto cost = CcuTempAllReduceNHRMem2Mem1D::CalcCostCoeff(param);

    ASSERT_EQ(cost.size(), 1u);
    EXPECT_FLOAT_EQ(cost[0].B, 0.5f / CCU_COPY_BW);
}

// Sole 执行器单独执行时，kernel 收尾只把本卡结果份（dataSize）从 input 拷到 output，即 1 份
TEST(CcuNhrCostTest, ReduceScatterLocalCopyCountsOneSliceWhenSoleExec)
{
    CalcCostCoeffParam param = MakeCcuNhrParam(1.0f);
    param.isSoleExec = true;

    const auto cost = CcuTempReduceScatterNHR1DMem2Mem::CalcCostCoeff(param);

    ASSERT_EQ(cost.size(), 1u);
    EXPECT_FLOAT_EQ(cost[0].B, 1.0f / CCU_COPY_BW);
}

// 被两级组合算法复用算 cost 时（未置 isSoleExec），本地拷贝份数保持原有口径 dataRatio × rankSize
TEST(CcuNhrCostTest, ReduceScatterLocalCopyKeepsOriginalCountWhenReusedByParallelAlg)
{
    // CcuSchedReduceScatterParallelMeshNHR 跨板那一段的入参
    CalcCostCoeffParam reduceScatterParallel = MakeCcuNhrParam(4.0f);
    reduceScatterParallel.rankSize = 2;
    reduceScatterParallel.repeatednum = 8;
    // CcuSchedAllReduceParallelMeshNHR 里 ReduceScatter 那一段的入参
    CalcCostCoeffParam allReduceParallel = MakeCcuNhrParam(0.25f);
    allReduceParallel.rankSize = 2;

    const auto reduceScatterCost = CcuTempReduceScatterNHR1DMem2Mem::CalcCostCoeff(reduceScatterParallel);
    const auto allReduceCost = CcuTempReduceScatterNHR1DMem2Mem::CalcCostCoeff(allReduceParallel);

    ASSERT_EQ(reduceScatterCost.size(), 1u);
    ASSERT_EQ(allReduceCost.size(), 1u);
    EXPECT_FLOAT_EQ(reduceScatterCost[0].B, 4.0f * 2 / CCU_COPY_BW);
    EXPECT_FLOAT_EQ(allReduceCost[0].B, 0.25f * 2 / CCU_COPY_BW);
}

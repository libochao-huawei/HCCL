/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <vector>

#include "ins_temp_reduce_scatter_mesh_1D_meshchunk_concur.h"
#include "cost_model.h"

using namespace ops_hccl;

namespace {

// AllReduce 序列执行器传给 RS 段 L0(p0) 的实参形态: rankSizeLevel0 + dataRatio=1/L0 +
// INPUT→HCCL_BUFFER→HCCL_BUFFER + netType/isPod/repeatednum 与逐层 phyIdx/netTypes/portNums
// 平铺列表(模板按 [0]=L0、[1]=L1 解读, L1 缺省时端口总数走 fallback=8)。
// 模板系数为空时整个算法不参与 CostModel, 本组用例锁定该形态下系数可组合。
CalcCostCoeffParam MakeAllReduceSequenceParam(const u32 rankSizeLevel0, const float dataRatio)
{
    CalcCostCoeffParam param;
    param.rankSize = rankSizeLevel0;
    param.dataRatio = dataRatio;
    param.netType = CommTopo::COMM_TOPO_1DMESH;
    param.inputBuffer = BufferType::INPUT;
    param.outputBuffer = BufferType::HCCL_BUFFER;
    param.scratchBuffer = BufferType::HCCL_BUFFER;
    param.isPod = true;
    param.phyLevelIdxs = {PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0, PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1};
    param.phyLevelNetTypes = {CommTopo::COMM_TOPO_1DMESH, CommTopo::COMM_TOPO_CLOS};
    param.phyLevelPortNums = {{}, {4, 4}};
    return param;
}

} // namespace

// ============================================================
// AllReduce 序列实参形态: 系数非空 + A 项双路分流对拍(dataRatio=1/8)
// ============================================================
TEST(AllReduceMeshChunkConcurTest, CalcCostCoeffSequenceShapeNonEmpty)
{
    const u32 rankSizeLevel0 = 8;
    auto param = MakeAllReduceSequenceParam(rankSizeLevel0, 1.0f / rankSizeLevel0);

    auto params = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(param);
    ASSERT_EQ(params.size(), 1u);
    EXPECT_GT(params[0].A, 0.0f);
    EXPECT_GT(params[0].B, 0.0f);
    EXPECT_GT(params[0].C, 0.0f);
    EXPECT_GT(params[0].D, 0.0f);
}

TEST(AllReduceMeshChunkConcurTest, CalcCostCoeffSequenceShapeDualPathA)
{
    const u32 rankSizeLevel0 = 8;
    const float dataRatio = 1.0f / rankSizeLevel0;
    auto param = MakeAllReduceSequenceParam(rankSizeLevel0, dataRatio);

    // 期望值与实现走同一 CostModelManager 入口对拍: mesh 权重 = rankSize-1(7), CLOS = 8 口,
    // A = max(A0, A1) × 1.39
    const u32 level0Bandwidth = rankSizeLevel0 - 1;
    const int level1PortTotal = 8;
    const float level0Ratio
        = static_cast<float>(level0Bandwidth) / (level0Bandwidth + static_cast<u32>(level1PortTotal));
    float expA0 = 0.0f;
    CostModelManager::Global()->CalcMeshParam(
        dataRatio * level0Ratio, CommTopo::COMM_TOPO_1DMESH, 0, rankSizeLevel0, expA0, param.isPod);
    float expA1 = 0.0f;
    CostModelManager::Global()->CalcMeshParam(
        dataRatio * (1.0f - level0Ratio), CommTopo::COMM_TOPO_CLOS, level1PortTotal, rankSizeLevel0, expA1, false);
    const float expA = std::max(expA0, expA1) * 1.39f;

    auto params = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(param);
    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].A, expA);
}

// ============================================================
// dataRatio 线性: 序列形态 1/8 与全量 1.0 的 A 项满足 8 倍缩放
// ============================================================
TEST(AllReduceMeshChunkConcurTest, CalcCostCoeffDataRatioLinearScaling)
{
    const u32 rankSizeLevel0 = 8;
    auto full
        = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(MakeAllReduceSequenceParam(rankSizeLevel0, 1.0f));
    auto sliced = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(
        MakeAllReduceSequenceParam(rankSizeLevel0, 1.0f / rankSizeLevel0));
    ASSERT_EQ(full.size(), 1u);
    ASSERT_EQ(sliced.size(), 1u);
    EXPECT_FLOAT_EQ(sliced[0].A * rankSizeLevel0, full[0].A);
}

// ============================================================
// rankSize 守卫: 序列实参形态下单机/超界 rank 返回空系数(不参与 costmodel)
// ============================================================
TEST(AllReduceMeshChunkConcurTest, CalcCostCoeffRankSizeGuard)
{
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(MakeAllReduceSequenceParam(1, 1.0f)).empty());
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(MakeAllReduceSequenceParam(9, 1.0f)).empty());
}

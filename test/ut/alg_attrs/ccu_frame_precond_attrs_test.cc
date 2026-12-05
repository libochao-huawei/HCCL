/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 断言 CCU 算法注册的框数(level1 维度)硬前提放行矩阵（生产注册直连）：
// CcuSchedAllGatherParallelMeshNHR / CcuSchedReduceScatterParallelMeshNHR 的
// topoPrecondCheck（CalcFrameNum <= MAX_FRAME_NUM_FOR_CCU_ALGO(16)）。
// 背景：删除 maxSupportRankSize 64 卡产品档后，框数上界由该 precond 兜底
// （框内阶段 repeatNum = rankSizeLevel1_，而 AG/RS mem2mem kernel 软件展开
// 轮数上限为 AG/RS_UNROLL_NUM = 16，框数超限时超限轮次搬运静默缺失）。
// attrs 经 wrap/ccu_frame_precond_attrs_wrap.cc 以生产源文件直接编入本测试进程，
// 断言对象为 AlgAttrsRegistry 中的生产注册项，非测试内复刻条件。

#include "gtest/gtest.h"
#include <string>
#include "alg_param.h"
#include "alg_attrs_registry.h"
#include "auto_selector_base.h"

using namespace ops_hccl;

namespace {
const std::string AG_PARALLEL_ALG = "CcuSchedAllGatherParallelMeshNHR";
const std::string RS_PARALLEL_ALG = "CcuSchedReduceScatterParallelMeshNHR";

// 构造两级 MESH_1D 拓扑：level0 每框 mesh 内 rankSizePerFrame 卡 × frameNum 框。
// CalcFrameNum = userRankSize / GCD(instSizeListOfLayer[0])，两级全 8 卡 mesh 时 GCD=8。
TopoInfoWithNetLayerDetails MakeTwoLevelMeshTopo(u32 rankSizePerFrame, u32 frameNum)
{
    TopoInfoWithNetLayerDetails topo;
    topo.topoLevelNums = 2;
    topo.level0Topo = Level0Shape::MESH_1D;
    topo.userRankSize = rankSizePerFrame * frameNum;
    topo.netLayerDetails.instSizeListOfLayer.push_back({rankSizePerFrame, rankSizePerFrame});
    return topo;
}

bool AdmitPrecond(const std::string& algName, const TopoInfoWithNetLayerDetails& topo)
{
    const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
    if (attrs == nullptr || attrs->topo.topoPrecondCheck == nullptr) {
        ADD_FAILURE() << "attrs/topoPrecondCheck not registered: " << algName;
        return false;
    }
    return attrs->topo.topoPrecondCheck(&topo);
}
} // namespace

// 修改点：框数 16 边界（15/16 放行，17 拒绝）与删除 64 卡档后的 65+ rank 放行
TEST(CcuFramePrecondAttrsTest, FrameBoundaryAdmission)
{
    // 框数边界：15/16 框放行（8 卡/框 × 16 框 = 128 卡）
    EXPECT_TRUE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 15)));
    EXPECT_TRUE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 16)));
    EXPECT_TRUE(AdmitPrecond(RS_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 15)));
    EXPECT_TRUE(AdmitPrecond(RS_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 16)));

    // 框数 17 起拒绝：超出 AG/RS_UNROLL_NUM(16) 的软件展开轮数上限
    EXPECT_FALSE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 17)));
    EXPECT_FALSE(AdmitPrecond(RS_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 17)));
    EXPECT_FALSE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 32)));
}

// 修改点：删除 maxSupportRankSize=64 产品档后，65~128 卡（框数 <= 16）不再被整卡数拦截，
// 仅受框数硬前提约束
TEST(CcuFramePrecondAttrsTest, RankSizeOver64AdmittedWithinFrameLimit)
{
    // 9 框 × 8 卡 = 72 卡（原 64 档会拦截）：放行
    EXPECT_TRUE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 9)));
    EXPECT_TRUE(AdmitPrecond(RS_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 9)));

    // 16 框 × 8 卡 = 128 卡：放行（repeatNum=16 恰为展开上限）
    EXPECT_TRUE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 16)));
    EXPECT_TRUE(AdmitPrecond(RS_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 16)));

    // 129 卡（16 框 + 1 框 8 卡零头 → 17 框）：拒绝
    EXPECT_FALSE(AdmitPrecond(AG_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 17)));
    EXPECT_FALSE(AdmitPrecond(RS_PARALLEL_ALG, MakeTwoLevelMeshTopo(8, 17)));
}

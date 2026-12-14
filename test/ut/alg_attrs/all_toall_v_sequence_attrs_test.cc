/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AicpuAllToAllV/VC SequenceMeshMesh level0 准入放开（PR#4825）UT（all_toall_v_sequence_attrs_test）：
// 覆盖注册 attrs 契约（supportLevel0Topos 掩码 = MESH_1D | CLOS）、topoPrecondCheck 准入矩阵
// （CLOS 放行 / MESH_1D 回归不变 / MESH_1D_CLOS 显式拒入 / pcieMix 口径 / GCD 判定），
// 并经选路真过滤缝隙 CheckAlgoMatchTopoWithReason（cost_model.cc）断言硬 attrs
// （min/maxTopoLevelNum、supportLevel0Topos 掩码、isSupportLevel0PcieMix 门）与硬前提
// （topoPrecondCheck，无条件执行，needSoftPolicyCheck 只门控 topoCustomCheck）叠加后的真实放行
// 结果。注册闭包经 wrap/ins_v2_all_to_all_v_sequence_attrs_wrap.cc 直编生产源接入本测试目标
// （真注册表查询，非测试内复刻 attrs），V/VC 两注册项一并锁定。

#include <string>
#include <vector>

#include <cstdint>
#include <gtest/gtest.h>
#include "alg_attrs_registry.h"
#include "alg_param.h"
#include "coll_alg_v2_exec_registry.h"
#include "cost_model.h"

using ops_hccl::AlgAttrs;
using ops_hccl::AlgAttrsRegistry;
using ops_hccl::CheckAlgoMatchTopoWithReason;
using ops_hccl::Level0Shape;
using ops_hccl::TopoInfoWithNetLayerDetails;

using ops_hccl::LEVEL0_TOPO_CLOS;
using ops_hccl::LEVEL0_TOPO_MESH_1D;
using ops_hccl::TOPO_LEVEL_NUM_1;
using ops_hccl::TOPO_LEVEL_NUM_2;
using ops_hccl::TOPO_LEVEL_NUM_3;

#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
// 以下 helper 与常量仅被门内用例消费, 置于门内避免 8.x 下成为未使用符号
const std::string A2AV_SEQ_ALG = "AicpuAllToAllVSequenceMeshMesh";
const std::string A2AVC_SEQ_ALG = "AicpuAllToAllVCSequenceMeshMesh";

// 二级拓扑构造：layer0 实例规模列表决定 GCD 判定（{8,8}→8 放行，{8,1}→1 拒入）
static TopoInfoWithNetLayerDetails MakeTwoLevelTopo(Level0Shape level0Topo, const std::vector<u32>& layer0Sizes)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.topoLevelNums = TOPO_LEVEL_NUM_2;
    topo.level0Topo = level0Topo;
    topo.netLayerDetails.netLayers = {0};
    topo.netLayerDetails.instSizeListOfLayer = {layer0Sizes};
    topo.netLayerDetails.localNetInsSizeOfLayer = {1};
    return topo;
}

// 注册 attrs 契约：level0 准入放开后的门槛字段逐项锁定（V/VC 同文件两注册项一并锁定）
TEST(AllToAllVSequenceAttrsContract, TopoAttrsContract)
{
    for (const std::string& alg : {A2AV_SEQ_ALG, A2AVC_SEQ_ALG}) {
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(alg);
        ASSERT_NE(attrs, nullptr) << alg;
        EXPECT_EQ(attrs->topo.minTopoLevelNum, TOPO_LEVEL_NUM_2) << alg;
        EXPECT_EQ(attrs->topo.maxTopoLevelNum, TOPO_LEVEL_NUM_3) << alg;
        EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_CLOS) << alg;
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr) << alg;
    }
}

// topoPrecondCheck 准入矩阵：CLOS 放行（PR 核心口径）、MESH_1D 回归不变、MESH_1D_CLOS
// 显式拒入（白名单兜底）、pcieMix 仅拒非 MESH_1D 形态、GCD>1 拒非对称
TEST(AllToAllVSequencePrecond, TwoLevelAdmissionMatrix)
{
    for (const std::string& alg : {A2AV_SEQ_ALG, A2AVC_SEQ_ALG}) {
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(alg);
        ASSERT_NE(attrs, nullptr) << alg;
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr) << alg;
        auto precond = attrs->topo.topoPrecondCheck;

        // CLOS 对称两级（GCD>1）→ 放行：A6 交换式准入放开的核心口径
        TopoInfoWithNetLayerDetails closTopo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 8});
        EXPECT_TRUE(precond(&closTopo)) << alg;
        // MESH_1D 直连两级（GCD>1）→ 放行：放开前既有行为回归锚点
        TopoInfoWithNetLayerDetails mesh1dTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D, {8, 8});
        EXPECT_TRUE(precond(&mesh1dTopo)) << alg;
        // MESH_1D_CLOS 即便 GCD>1（如 {8,16}→8）→ 拒入：不在白名单，显式拒绝兜住
        // 不走位图的插件/强制路径（入口复检只跑本 precond）
        TopoInfoWithNetLayerDetails ubxTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D_CLOS, {8, 16});
        EXPECT_FALSE(precond(&ubxTopo)) << alg;
        // CLOS + pcieMix → 拒入
        TopoInfoWithNetLayerDetails pcieMixTopo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 8});
        pcieMixTopo.level0PcieMix = true;
        EXPECT_FALSE(precond(&pcieMixTopo)) << alg;
        // MESH_1D + pcieMix → 放行：直连形态不受 pcieMix 拒入影响（precond 口径）
        TopoInfoWithNetLayerDetails mesh1dPcieMixTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D, {8, 8});
        mesh1dPcieMixTopo.level0PcieMix = true;
        EXPECT_TRUE(precond(&mesh1dPcieMixTopo)) << alg;
        // netLayers 缺失 → 拒入
        TopoInfoWithNetLayerDetails emptyLayersTopo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 8});
        emptyLayersTopo.netLayerDetails.netLayers.clear();
        EXPECT_FALSE(precond(&emptyLayersTopo)) << alg;
        // GCD=1（如 {8,1}）→ 拒入：拒入非对称两级拓扑
        TopoInfoWithNetLayerDetails gcd1Topo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 1});
        EXPECT_FALSE(precond(&gcd1Topo)) << alg;
    }
}

// 选路真过滤缝隙（CheckAlgoMatchTopoWithReason, cost_model.cc）：硬 attrs（min/maxTopoLevelNum、
// supportLevel0Topos 掩码、isSupportLevel0PcieMix 门）与硬前提（topoPrecondCheck，无条件执行）
// 叠加后的真实放行结果。位图对 MESH_1D_CLOS 的拒绝在本层生效，reason 锁定过滤原因。
TEST(AllToAllVSequenceSelectionGate, HardAttrsAndPrecondStacked)
{
    // 位图过滤原因期望值（level0Topo 与掩码取值动态拼装，避免硬编码枚举数值）
    const std::string bitmapReason
        = "level0Topo=" + std::to_string(static_cast<uint8_t>(Level0Shape::MESH_1D_CLOS))
          + " not in supportLevel0Topos=" + std::to_string(LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_CLOS);

    for (const std::string& alg : {A2AV_SEQ_ALG, A2AVC_SEQ_ALG}) {
        // 二级 CLOS 对称（GCD>1，非 pcieMix）→ 放行：A6 交换式显式指定的实际选路结果
        TopoInfoWithNetLayerDetails closTopo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 8});
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(alg, &closTopo, true).matched) << alg;
        // 二级 MESH_1D（GCD>1）→ 放行：放开前既有行为不变
        TopoInfoWithNetLayerDetails mesh1dTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D, {8, 8});
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(alg, &mesh1dTopo, true).matched) << alg;
        // 二级 MESH_1D_CLOS → supportLevel0Topos 位图白名单过滤
        TopoInfoWithNetLayerDetails ubxTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D_CLOS, {8, 16});
        auto ubxResult = CheckAlgoMatchTopoWithReason(alg, &ubxTopo, true);
        EXPECT_FALSE(ubxResult.matched) << alg;
        EXPECT_EQ(ubxResult.reason, bitmapReason) << alg;
        // 二级 CLOS + pcieMix → isSupportLevel0PcieMix=false 硬门拦截（显式配置口径，
        // needSoftPolicyCheck=false 排除软策略先行干扰，锁定该门的过滤原因）
        TopoInfoWithNetLayerDetails pcieMixTopo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 8});
        pcieMixTopo.level0PcieMix = true;
        auto pcieMixResult = CheckAlgoMatchTopoWithReason(alg, &pcieMixTopo, false);
        EXPECT_FALSE(pcieMixResult.matched) << alg;
        EXPECT_EQ(pcieMixResult.reason, "level0PcieMix=true, isSupportLevel0PcieMix=false") << alg;
        // 一级 MESH_1D：topoLevelNums=1 < minTopoLevelNum=2 → 过滤
        TopoInfoWithNetLayerDetails oneLevelTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D, {8, 8});
        oneLevelTopo.topoLevelNums = TOPO_LEVEL_NUM_1;
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(alg, &oneLevelTopo, true).matched) << alg;
        // 二级 CLOS GCD=1 → topoPrecondCheck 硬前提拒入
        TopoInfoWithNetLayerDetails gcd1Topo = MakeTwoLevelTopo(Level0Shape::CLOS, {8, 1});
        auto gcd1Result = CheckAlgoMatchTopoWithReason(alg, &gcd1Topo, true);
        EXPECT_FALSE(gcd1Result.matched) << alg;
        EXPECT_EQ(gcd1Result.reason, "topoPrecondCheck returned false (hard precondition)") << alg;
    }
}
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)

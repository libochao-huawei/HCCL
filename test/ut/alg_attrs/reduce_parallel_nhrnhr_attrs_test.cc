/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AicpuReduceParallelNHRNHR 二级拓扑放开（minTopoLevelNum 3→2）UT（reduce_parallel_nhrnhr_attrs_test）：
// 覆盖注册 attrs 契约、topoPrecondCheck 二级放行矩阵（仅 MESH_1D 机内）、三级 supernode 判据回归
// （原条件矩阵逐项不变），并经选路真过滤缝隙 CheckAlgoMatchTopoWithReason（cost_model.cc）断言
// 硬 attrs（min/maxTopoLevelNum、supportLevel0Topos 掩码、isSupportLevel0PcieMix 门）与软策略
// （topoPrecondCheck）叠加后的真实放行结果。注册闭包经 wrap/reduce_parallel_attrs_wrap.cc 直编
// 生产源接入本测试目标（真注册表查询，非测试内复刻 attrs）。另经 wrap 的注册宏参数
// 本 PR rebase 于 PR #4472(daa50f8a topoPrecondCheck 迁移)之后, NHRNHR 注册块的检查器已从
// topoCustomCheck 整体迁移到 topoPrecondCheck(物理前提, 无条件执行), 用例断言目标同步更新。
// 记录器锁定执行器注册契约（生产注册行的四段模板/TopoMatch 绑定）——注册行被改错时
// 注册契约用例变红，防止 if constexpr 判别静默失效。

#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include "alg_attrs_registry.h"
#include "alg_param.h"
#include "coll_alg_v2_exec_registry.h"
#include "cost_model.h"

// 执行器注册行参数记录器（定义在 wrap/reduce_parallel_attrs_wrap.cc，经链接器绑定同符号）：
// 字段序 [0]opType [1]algName [2]executor [3]topoMatch [4..7]四段模板
namespace ops_hccl {
std::vector<std::array<std::string, 8>>& ExecTemplateRegistrations();
} // namespace ops_hccl

using ops_hccl::AlgAttrs;
using ops_hccl::AlgAttrsRegistry;
using ops_hccl::CheckAlgoMatchTopoWithReason;
using ops_hccl::Level0Shape;
using ops_hccl::OpExecuteConfig;
using ops_hccl::TopoInfoWithNetLayerDetails;

using ops_hccl::LEVEL0_TOPO_MESH_1D;
using ops_hccl::LEVEL0_TOPO_MESH_1D_CLOS;
using ops_hccl::TOPO_LEVEL_NUM_1;
using ops_hccl::TOPO_LEVEL_NUM_2;
using ops_hccl::TOPO_LEVEL_NUM_3;
using ops_hccl::UNSUPPORTED_64BIT;

#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
// 以下 helper 与常量仅被门内用例消费, 置于门内避免 8.x 下成为未使用符号
const std::string NHRNHR_ALG = "AicpuReduceParallelNHRNHR";

static TopoInfoWithNetLayerDetails MakeTwoLevelTopo(Level0Shape level0Topo)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.topoLevelNums = TOPO_LEVEL_NUM_2;
    topo.level0Topo = level0Topo;
    return topo;
}

static TopoInfoWithNetLayerDetails MakeThreeLevelTopo()
{
    TopoInfoWithNetLayerDetails topo{};
    topo.topoLevelNums = TOPO_LEVEL_NUM_3;
    topo.level0Topo = Level0Shape::MESH_1D;
    topo.topLevelUboe = true;
    topo.level0Symmetric = true;
    topo.level1Symmetric = true;
    topo.netLayerDetails.localNetInsSizeOfLayer = {4, 4};
    return topo;
}

// 注册 attrs 契约：二级放开后的门槛字段与既有域过滤掩码逐项锁定
TEST(ReduceNhrNhrAttrsContract, NhrNhrTopoAttrsContract)
{
    const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(NHRNHR_ALG);
    ASSERT_NE(attrs, nullptr);

    EXPECT_EQ(attrs->engine, OpExecuteConfig::AICPU_TS);
    EXPECT_EQ(attrs->topo.minTopoLevelNum, TOPO_LEVEL_NUM_2);
    EXPECT_EQ(attrs->topo.maxTopoLevelNum, TOPO_LEVEL_NUM_3);
    EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS);
    EXPECT_TRUE(attrs->op.isSupportInplace);
    EXPECT_FALSE(attrs->op.isSupportProd);
    EXPECT_EQ(attrs->op.unsupportedDataTypes, UNSUPPORTED_64BIT);
    ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);
}

// topoPrecondCheck 二级矩阵：仅 MESH_1D 机内放行，其余二级形态全挡
TEST(ReduceNhrNhrTopoCustomCheck, TwoLevelAdmitsMesh1dOnly)
{
    const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(NHRNHR_ALG);
    ASSERT_NE(attrs, nullptr);
    ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

    // MESH_1D 机内（910 / 950 MESH_1D 组网 / 960 的二级形态）
    TopoInfoWithNetLayerDetails mesh1dTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D);
    EXPECT_TRUE(attrs->topo.topoPrecondCheck(&mesh1dTopo));
    // 纯 CLOS 机内
    TopoInfoWithNetLayerDetails closTopo = MakeTwoLevelTopo(Level0Shape::CLOS);
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&closTopo));
    // 纯 UBX（MESH_1D_CLOS 非混连）
    TopoInfoWithNetLayerDetails ubxTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D_CLOS);
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&ubxTopo));
}

// 选路真过滤缝隙（CheckAlgoMatchTopoWithReason, cost_model.cc）：硬 attrs（min/maxTopoLevelNum、
// supportLevel0Topos 掩码、isSupportLevel0PcieMix 门）与软策略（topoPrecondCheck）叠加后的真实放行结果。
// 直调 lambda 会绕过硬门：pcie-mix 变体的拦截实际发生在 isSupportLevel0PcieMix=false 的硬门
// （level0Topo==MESH_1D_CLOS 时），下方第 4 条断言经真实门覆盖并锁定过滤原因。
TEST(ReduceNhrNhrSelectionGate, HardAttrsAndSoftPolicyStacked)
{
    // 二级 MESH_1D：层级/掩码/软策略全通过 → 放行（默认选路口径，needSoftPolicyCheck=true）
    TopoInfoWithNetLayerDetails mesh1dTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D);
    EXPECT_TRUE(CheckAlgoMatchTopoWithReason(NHRNHR_ALG, &mesh1dTopo, true).matched);
    // 二级 CLOS：CLOS 位不在 supportLevel0Topos 掩码内 → 过滤
    TopoInfoWithNetLayerDetails closTopo = MakeTwoLevelTopo(Level0Shape::CLOS);
    EXPECT_FALSE(CheckAlgoMatchTopoWithReason(NHRNHR_ALG, &closTopo, true).matched);
    // 一级 MESH_1D：topoLevelNums=1 < minTopoLevelNum=2 → 过滤
    TopoInfoWithNetLayerDetails oneLevelTopo{};
    oneLevelTopo.topoLevelNums = TOPO_LEVEL_NUM_1;
    oneLevelTopo.level0Topo = Level0Shape::MESH_1D;
    EXPECT_FALSE(CheckAlgoMatchTopoWithReason(NHRNHR_ALG, &oneLevelTopo, true).matched);
    // 二级 pcie-mix UBX 变体：isSupportLevel0PcieMix=false 硬门拦截（显式配置口径，
    // needSoftPolicyCheck=false 排除软策略先行干扰，锁定该门的过滤原因）
    TopoInfoWithNetLayerDetails pcieMixTopo = MakeTwoLevelTopo(Level0Shape::MESH_1D_CLOS);
    pcieMixTopo.level0PcieMix = true;
    auto pcieMixResult = CheckAlgoMatchTopoWithReason(NHRNHR_ALG, &pcieMixTopo, false);
    EXPECT_FALSE(pcieMixResult.matched);
    EXPECT_EQ(pcieMixResult.reason, "level0PcieMix=true, isSupportLevel0PcieMix=false");
}

// 执行器注册契约: 生产注册行(reduce_parallel_executor.cc:1114-1116)的模板组合绑定锁定。
// 本目标经 wrap 将 REGISTER_EXECUTOR_BY_FOUR_TEMPS 重定义为参数记录(不实例化creator/vtable,
// 无CCU符号依赖)——注册行的全部实参含 TopoMatch 名被逐条记录(生产注册表本身未字符串化入库该名)。
// 有人改动注册行的模板顺序/类型(如写回Mesh1D或换NHR变体)时本用例变红, 框内 if constexpr 的
// is_same 判别随之静默失效的场景即被捕获; 若无此用例, 仅靠 attrs 字段与手写组合实例化的
// 两套UT在注册行改错后仍全绿。
TEST(ReduceNhrNhrExecRegistration, BindsTwoLevelMatchAndNhrTemplates)
{
    // 字段序: [0]opType [1]algName [2]executor [3]topoMatch [4..7]四段模板
    const auto& regs = ops_hccl::ExecTemplateRegistrations();
    auto it = std::find_if(regs.begin(), regs.end(), [](const std::array<std::string, 8>& r) {
        return r[1] == NHRNHR_ALG;
    });
    ASSERT_NE(it, regs.end()) << "NHRNHR 执行器注册应存在于生产注册行";
    EXPECT_EQ((*it)[0], "HcclCMDType::HCCL_CMD_REDUCE");
    EXPECT_EQ((*it)[2], "ReduceParallelExecutor");
    EXPECT_EQ((*it)[3], "TopoMatchTwoLevel");
    EXPECT_EQ((*it)[4], "InsTempReduceScatterNHR");
    EXPECT_EQ((*it)[5], "InsTempReduceScatterNHR");
    EXPECT_EQ((*it)[6], "InsTempAllGatherNHR");
    EXPECT_EQ((*it)[7], "InsTempAllGatherNHR");
}

// topoPrecondCheck 三级回归：supernode 判据逐项不变（与改动前行为一致）
TEST(ReduceNhrNhrTopoCustomCheck, ThreeLevelCriteriaUnchanged)
{
    const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(NHRNHR_ALG);
    ASSERT_NE(attrs, nullptr);
    ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

    // 判据全满足 → 放行
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelTopo();
    EXPECT_TRUE(attrs->topo.topoPrecondCheck(&topo));

    // 顶层非 UBOE → 拒绝
    topo = MakeThreeLevelTopo();
    topo.topLevelUboe = false;
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));

    // level0 非对称 → 拒绝
    topo = MakeThreeLevelTopo();
    topo.level0Symmetric = false;
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));

    // level1 非对称 → 拒绝
    topo = MakeThreeLevelTopo();
    topo.level1Symmetric = false;
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));

    // 顶层单网元（localNetInsSizeOfLayer[1]==1）→ 拒绝
    topo = MakeThreeLevelTopo();
    topo.netLayerDetails.localNetInsSizeOfLayer[1] = 1;
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));

    // 三级判据不读 level0Topo（改动前后一致，形态门禁由掩码与硬路由承担）
    topo = MakeThreeLevelTopo();
    topo.level0Topo = Level0Shape::MESH_1D_CLOS;
    EXPECT_TRUE(attrs->topo.topoPrecondCheck(&topo));
}
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)

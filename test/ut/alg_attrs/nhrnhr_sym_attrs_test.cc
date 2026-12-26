/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// NHRNHR 算法对称内存标志（isSupportSymmetricMemory）生产注册契约与 cost model savedB 白名单 UT：
// 1. 经 wrap 直编生产 executor 源文件，断言 ParallelNHRNHR / BroadcastNHRNHR 的生产注册项
//    isSupportSymmetricMemory=true；
// 2. 编入真实 cost_model.cc，经 GenerateCostModel 断言带标记算法的 savedB 被保留、未标记算法被清零。

#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "alg_attrs_registry.h"
#include "alg_param.h"
#include "coll_alg_v2_exec_registry.h"
#include "cost_model.h"

using ops_hccl::AddAlgToAllAlgos;
using ops_hccl::AlgAttrs;
using ops_hccl::AlgAttrsRegistry;
using ops_hccl::CollAlgExecRegistryV2;
using ops_hccl::CostAlgoParams;
using ops_hccl::CostModel;
using ops_hccl::CostModelManager;
using ops_hccl::CostModelParam;
using ops_hccl::InsCollAlgBase;
using ops_hccl::Level0Shape;
using ops_hccl::OpExecuteConfig;
using ops_hccl::OpParam;
using ops_hccl::TopoInfoWithNetLayerDetails;

using ops_hccl::LEVEL0_TOPO_MESH_1D;
using ops_hccl::TOPO_LEVEL_NUM_1;
using ops_hccl::TOPO_LEVEL_NUM_3;

namespace {
constexpr float kFakeB = 2.0f;
constexpr float kFakeSavedB = 1.5f;

class SymCostTestExecutor : public InsCollAlgBase {
public:
    std::vector<CostModelParam> CalcCostCoeff(
        HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param) override
    {
        (void)comm;
        (void)topoInfo;
        (void)algName;
        (void)param;
        return {{1.0f, kFakeB, 3.0f, 4.0f, 0.0f, kFakeSavedB}};
    }
    HcclResult CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, ops_hccl::AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        const AlgAttrs& algAttrs) override
    {
        (void)topoInfo;
        (void)algHierarchyInfo;
        (void)algAttrs;
        return HCCL_SUCCESS;
    }
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const ops_hccl::AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        ops_hccl::AlgResourceRequest& resourceRequest) override
    {
        (void)comm;
        (void)param;
        (void)topoInfo;
        (void)algHierarchyInfo;
        (void)resourceRequest;
        return HCCL_SUCCESS;
    }
    HcclResult Orchestrate(const OpParam& param, const ops_hccl::AlgResourceCtxSerializable& resCtx) override
    {
        (void)param;
        (void)resCtx;
        return HCCL_SUCCESS;
    }
};

void RegisterFakeSymAlg(const char* algName, bool supportSym)
{
    AlgAttrs attrs;
    attrs.name = algName;
    attrs.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    attrs.engine = OpExecuteConfig::AICPU_TS;
    attrs.topo.minTopoLevelNum = TOPO_LEVEL_NUM_1;
    attrs.topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3;
    attrs.topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D;
    attrs.op.isSupportSymmetricMemory = supportSym;
    AlgAttrsRegistry::Instance().Register(attrs);
    CollAlgExecRegistryV2::Instance().Register(HcclCMDType::HCCL_CMD_ALLGATHER, algName, []() -> InsCollAlgBase* {
        return new SymCostTestExecutor();
    });
    AddAlgToAllAlgos(HcclCMDType::HCCL_CMD_ALLGATHER, algName, "SymCostTestExecutor", nullptr, 0);
}

const CostAlgoParams* FindCostAlgo(const CostModel& cm, const char* algName)
{
    for (int i = 0; i < cm.count; ++i) {
        if (cm.costAlgoParams[i].algName != nullptr && std::string(cm.costAlgoParams[i].algName) == algName) {
            return &cm.costAlgoParams[i];
        }
    }
    return nullptr;
}
} // namespace

#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
TEST(NhrNhrSymAttrsContract, AlgorithmsRegisteredWithSymFlag)
{
    const std::vector<std::pair<std::string, u32>> expected = {
        {"AicpuAllGatherParallelNHRNHR", TOPO_LEVEL_NUM_3},
        {"AicpuBroadcastParallelNHRNHR", TOPO_LEVEL_NUM_3},
    };
    for (const auto& item : expected) {
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(item.first);
        ASSERT_NE(attrs, nullptr) << item.first;
        EXPECT_TRUE(attrs->op.isSupportSymmetricMemory) << item.first;
        EXPECT_EQ(attrs->topo.minTopoLevelNum, item.second) << item.first;
    }
}
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)

TEST(NhrNhrSymCostModel, SavedBRetainedOnlyForMarkedAlgorithm)
{
    RegisterFakeSymAlg("AicpuTestSymMarkedNHRNHR", true);
    RegisterFakeSymAlg("AicpuTestSymUnmarkedNHRNHR", false);

    OpParam param{};
    param.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    param.supportSymmetricMemory = true;
    TopoInfoWithNetLayerDetails topo{};
    topo.topoLevelNums = TOPO_LEVEL_NUM_1;
    topo.level0Topo = Level0Shape::MESH_1D;
    topo.userRankSize = 8;

    CostModel cm{nullptr, 0};
    const HcclResult ret
        = CostModelManager::GenerateCostModel(nullptr, cm, param, &topo, {OpExecuteConfig::AICPU_TS}, {"Aicpu"});
    ASSERT_EQ(ret, HCCL_SUCCESS);

    const CostAlgoParams* marked = FindCostAlgo(cm, "AicpuTestSymMarkedNHRNHR");
    const CostAlgoParams* unmarked = FindCostAlgo(cm, "AicpuTestSymUnmarkedNHRNHR");
    ASSERT_NE(marked, nullptr);
    ASSERT_NE(unmarked, nullptr);
    ASSERT_EQ(marked->count, 1);
    ASSERT_EQ(unmarked->count, 1);
    EXPECT_FLOAT_EQ(marked->param[0].B, kFakeB);
    EXPECT_FLOAT_EQ(marked->param[0].savedB, kFakeSavedB);
    EXPECT_FLOAT_EQ(unmarked->param[0].B, kFakeB);
    EXPECT_FLOAT_EQ(unmarked->param[0].savedB, 0.0f);

    CostModelManager::FreeCostModel(cm);
}

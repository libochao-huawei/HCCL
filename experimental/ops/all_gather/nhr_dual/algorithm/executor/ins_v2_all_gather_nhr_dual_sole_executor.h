/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_INS_V2_ALL_GATHER_NHR_DUAL_SOLE_EXECUTOR_H
#define HCCLV2_INS_V2_ALL_GATHER_NHR_DUAL_SOLE_EXECUTOR_H

#include "executor_common_ops.h"
#include "topo_match_base_v2.h"
#include "topo_match_one_level.h"

namespace ops_hccl_experimental {
using namespace ops_hccl;
template <typename AlgTopoMatch, typename InsAlgTemplate>
class InsV2AllGatherNHRDualSoleExecutor : public InsCollAlgBase {
public:
    explicit InsV2AllGatherNHRDualSoleExecutor();
    ~InsV2AllGatherNHRDualSoleExecutor() override = default;

    HcclResult Orchestrate(const OpParam& param, const AlgResourceCtxSerializable& resCtx) override;

    /* *************** 资源计算 *************** */
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest) override;

    HcclResult CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        const AlgAttrs& algAttrs) override;

    std::vector<CostModelParam> CalcCostCoeff(
        HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param) override;
    AlgNetMeta GetAlgNetMeta(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const override;

private:
    std::vector<CostModelParam> CalcTemplateCost(
        const TopoInfoWithNetLayerDetails* topoInfo, const AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        const char* algName) const;
    static TemplateDataParams InitTemplateParams(const OpParam& param, const AlgResourceCtxSerializable& resCtx);
    HcclResult CalcMaxCountPerLoop(u32 templateScratchMultiplier, u64& maxCountPerLoop) const;

protected:
    /* *************** 算法编排 *************** */
    HcclResult OrchestrateLoop(const OpParam& param, const AlgResourceCtxSerializable& resCtx);
    std::vector<std::map<u32, std::vector<ChannelInfo>>> remoteRankToChannelInfo_;
};
} // namespace ops_hccl_experimental

#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_INS_V2_ALL_GATHER_NHR_DUAL_SEQUENCE_EXECUTOR_H
#define HCCLV2_INS_V2_ALL_GATHER_NHR_DUAL_SEQUENCE_EXECUTOR_H

#include "executor_v2_base.h"
#include "alg_v2_template_base.h"
#include "topo_match_two_level.h"

namespace ops_hccl_experimental {
using namespace ops_hccl;
template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
class InsV2AllGatherNHRDualSequenceExecutor : public InsCollAlgBase {
public:
    InsV2AllGatherNHRDualSequenceExecutor() {}
    ~InsV2AllGatherNHRDualSequenceExecutor() override {}

    HcclResult CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        const AlgAttrs& algAttrs) override;

    std::vector<CostModelParam> CalcCostCoeff(
        HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param) override;
    AlgNetMeta GetAlgNetMeta(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const override;

    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest) override;

    HcclResult Orchestrate(const OpParam& param, const AlgResourceCtxSerializable& resCtx) override;

private:
    std::vector<CostModelParam> CalcTemplateCost(
        const TopoInfoWithNetLayerDetails* topoInfo, const AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        const char* algName) const;
    static void MergeTemplateResources(
        const AlgResourceRequest& resReqIntra, const AlgResourceRequest& resReqInter,
        AlgResourceRequest& resourceRequest);
    static void InitTemplateBuffers(
        const OpParam& param, const AlgResourceCtxSerializable& resCtx, TemplateDataParams& interTempDataParams,
        TemplateDataParams& intraTempDataParams);
    HcclResult
    CalcMaxCountPerLoop(const OpParam& param, u64 cclSize, u32 templateScratchMultiplier, u64& maxCountPerLoop) const;
    HcclResult InitCommInfo(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo);
    void GenInterTemplateParams(
        TemplateDataParams& interTempDataParams, const u64 processedDataCount, const u64 currDataCount) const;
    void GenIntraTemplateParams(
        TemplateDataParams& intraTempDataParams, const u64 processedDataCount, const u64 currDataCount) const;
    HcclResult OrchestrateLoop(
        const OpParam& param, const AlgResourceCtxSerializable& resCtx, InsAlgTemplate0& intraTempAlg,
        InsAlgTemplate1& interTempAlg);
    template <typename InsAlgTemplate>
    HcclResult GenTempResource(
        const AlgResourceCtxSerializable& resCtx, const u32 channelLevelIdx, const InsAlgTemplate& algTemplate,
        TemplateResource& tempResource) const;
    uint32_t rankSizeLevel0_{0};
    uint32_t rankSizeLevel1_{0};
    uint32_t rankIdxLevel0_{0};

    AlgHierarchyInfoForAllLevel algHierarchyInfo_;
    std::vector<std::map<u32, std::vector<ChannelInfo>>> remoteRankToChannelInfo_;
};
} // namespace ops_hccl_experimental

#endif

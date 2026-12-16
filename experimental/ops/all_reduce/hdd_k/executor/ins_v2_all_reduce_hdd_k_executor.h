/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_V2_ALL_REDUCE_HDD_K_EXECUTOR
#define INS_V2_ALL_REDUCE_HDD_K_EXECUTOR

#include "executor_common_ops.h"
#include "topo_match_base.h"

namespace ops_hccl_experimental {

using namespace ops_hccl;

// Compile-time and environment gates.
#ifndef AICPU_COMPILE
bool IsHddKEnabled();
#endif

// AICPU HDD(k) executor.
template <typename AlgTopoMatch, typename InsAlgTemplate>
class InsV2AllReduceHDDKExecutor : public InsCollAlgBase {
public:
    InsV2AllReduceHDDKExecutor() = default;
    ~InsV2AllReduceHDDKExecutor() override = default;

#ifndef AICPU_COMPILE
    std::vector<CostModelParam> CalcCostCoeff(
        HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param) override;
    AlgNetMeta GetAlgNetMeta(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const override;
#endif

    HcclResult CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo,
        const AlgAttrs& algAttrs) override;
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest) override;

    HcclResult Orchestrate(const OpParam& param, const AlgResourceCtxSerializable& resCtx) override;

private:
    HcclResult OrchestrateLoop(const OpParam& param, const AlgResourceCtxSerializable& resCtx);

    std::vector<std::map<u32, std::vector<ChannelInfo>>> remoteRankToChannelInfo_;
};

} // namespace ops_hccl_experimental

#endif // INS_V2_ALL_REDUCE_HDD_K_EXECUTOR

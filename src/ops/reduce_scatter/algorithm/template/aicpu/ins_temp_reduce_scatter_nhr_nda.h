/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_TEMP_REDUCE_SCATTER_NHR_NDA_H
#define INS_TEMP_REDUCE_SCATTER_NHR_NDA_H

#include "alg_v2_template_base.h"

namespace ops_hccl {

// 框间 ReduceScatter NHR NDA 模板：每 repeat 的 scratch 含 N 个累加槽与 N 个落载槽，按 allRankDispls 寻址。
class InsTempReduceScatterNHRNDA : public InsAlgTemplateBase {
public:
    InsTempReduceScatterNHRNDA() = default;
    InsTempReduceScatterNHRNDA(
        const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks);
    ~InsTempReduceScatterNHRNDA() override = default;

    std::string Describe() const override
    {
        std::string info = "Template of inter-node reduce scatter NHR NDA with tempRankSize ";
        info += std::to_string(templateRankSize_);
        return info;
    }

    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    HcclResult GetRes(AlgResourceRequest& resourceRequest) const override;
    u64 GetThreadNum() const override;
    u64 CalcScratchMultiple(BufferType inBufferType, BufferType outBufferType) override;
    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource) override;

private:
    u64 AccSlotOffset(const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const;
    u64 LandingSlotOffset(const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const;
    HcclResult GetStepInfo(u32 step, AicpuNHRStepInfo& stepInfo) const;
    HcclResult LocalDataCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread);
    HcclResult
    RunNHR(const OpParam& param, const TemplateDataParams& tempAlgParams, const TemplateResource& templateResource);
    HcclResult PostLocalCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread);
    void GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub) override {}
    void GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain) override {}
};

} // namespace ops_hccl

#endif // INS_TEMP_REDUCE_SCATTER_NHR_NDA_H

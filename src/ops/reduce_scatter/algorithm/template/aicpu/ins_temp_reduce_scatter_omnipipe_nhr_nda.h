/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_TEMP_REDUCE_SCATTER_OMNIPIPE_NHR_NDA_H
#define INS_TEMP_REDUCE_SCATTER_OMNIPIPE_NHR_NDA_H

#include "alg_v2_template_base.h"
#include "alg_v2_template_register.h"
#include "alg_param.h"
#include "executor_v2_base.h"
#include "template_utils.h"

namespace ops_hccl {

// OmniPipe ReduceScatter 第三轴 NHR NDA 模板，收发几何与 InsTempReduceScatterOmniPipeNHR 一致。
class InsTempReduceScatterOmniPipeNHRNDA : public InsAlgTemplateBase {
public:
    explicit InsTempReduceScatterOmniPipeNHRNDA();
    explicit InsTempReduceScatterOmniPipeNHRNDA(
        const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks);
    ~InsTempReduceScatterOmniPipeNHRNDA() override;

    std::string Describe() const override
    {
        std::string info = "Template of reduce scatter OmniPipe NHR NDA with tempRankSize ";
        info += std::to_string(templateRankSize_);
        return info;
    }

    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource) override;
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    u64 CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType) override;
    void GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub) override {}
    void GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain) override {}
    HcclResult GetRes(AlgResourceRequest& resourceRequest) const override;
    u64 GetThreadNum() const override;
    HcclResult DoLocalCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads);

private:
    HcclResult GetStepInfo(u32 step, AicpuNHRStepInfo& stepInfo) const;
    u64 InputSliceOffset(const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const;
    u64 OutputSliceOffset(const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const;
    HcclResult RunNHR(
        const OpParam& param, const TemplateDataParams& tempAlgParams,
        const std::map<u32, std::vector<ChannelInfo>>& channels, const ThreadHandle& thread);
};

} // namespace ops_hccl

#endif // INS_TEMP_REDUCE_SCATTER_OMNIPIPE_NHR_NDA_H

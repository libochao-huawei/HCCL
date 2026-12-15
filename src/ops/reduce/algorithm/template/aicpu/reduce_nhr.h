/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_REDUCE_NHR_H
#define AICPU_REDUCE_NHR_H

#include <set>

#include "alg_v2_template_base.h"
#include "executor_base.h"
#include "alg_data_trans_wrapper.h"

namespace ops_hccl {

class ReduceNHR : public InsAlgTemplateBase {
public:
    ReduceNHR() = default;
    explicit ReduceNHR(
        const OpParam& param, const u32 rankId, // 传通信域的rankId，userRank
        const std::vector<std::vector<u32>>& subCommRanks);

    ~ReduceNHR() override;

    std::string Describe() const override
    {
        std::string info = "Template of reduce scatter Mesh with tempRankSize ";
        info += std::to_string(templateRankSize_);
        return info;
    }

    static std::vector<CostModelParam> CalcCostCoeff(CalcCostCoeffParam param);

    // 现在的Kernel就是之前的GenExtIns
    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource) override;
    void SetRoot(u32 root) const;
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    HcclResult GetRes(AlgResourceRequest& resourceRequest) const override;
    u64 CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType) override;

    void GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub) override;
    void GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain) override;

    u64 GetThreadNum() const override;

private:
    HcclResult CalcSlice(u64 dataSize);
    HcclResult
    PreCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads, u32 channelIdx);
    HcclResult RunReduce(
        const std::vector<ThreadHandle>& threads, const std::map<u32, std::vector<ChannelInfo>>& channels,
        u32 channelIdx);
    HcclResult RunGather(
        const std::vector<ThreadHandle>& threads, const std::map<u32, std::vector<ChannelInfo>>& channels,
        u32 channelIdx);
    HcclResult
    PostCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads, u32 channelIdx);

    HcclResult GetStepInfoList(std::vector<AicpuNHRStepInfo>& stepInfoList) const;
    HcclResult GetStepInfo(u32 step, u32 nSteps, AicpuNHRStepInfo& stepInfo) const;
    HcclResult getMyAlgRank();

    bool IsRootAlgRank(u32 algRank) const;
    void* GetLocalWorkspacePtr() const;
    u64 GetLocalWorkspaceBaseOff() const;
    void* GetRemoteWorkspacePtr(const ChannelInfo& channel, u32 remoteAlgRank) const;
    u64 GetRemoteWorkspaceBaseOff(u32 remoteAlgRank) const;

    BuffInfo buffInfo_;
    u64 processSize_{0};
    u64 count_{0};
    u32 myIdx_ = UINT32_MAX; // 本rank在通信域内的索引

    BufferType reduceInBuffType_ = BufferType::INPUT;
    BufferType reduceOutBuffType_ = BufferType::OUTPUT;
    u64 reduceInBuffBaseOff_ = 0;
    u64 reduceOutBuffBaseOff_ = 0;
    RankSliceInfo sliceInfoVec_;
    // CalcSlice 记忆化: 按 dataSize 缓存切分表(多通道子区大小不同, 单槽会跨通道抖动);
    // PreCopy/主循环/PostCopy 同入参复用, KernelRun 入口清空
    std::vector<std::pair<u64, RankSliceInfo>> sliceCache_;
    bool isDmaRead_{false};
    bool rootUsesOutputWorkspace_{false};
    // 首步 tx 切片从 userIn 直发, 免对应 PreCopy
    bool skipStep0TxPreCopy_{false};
    std::set<u32> step0TxSliceIdxs_;
    // 末步 gather 翻转为 Read, root 直读 userOut, 免对应 PostCopy
    bool readLastStepToOutput_{false};
    std::set<u32> lastStepReadSliceIdxs_;
    std::vector<u64> sizeOut_;
    std::vector<u64> elemOffset_;
    std::vector<u32> notifyIdxMainToSub_;
    std::vector<u32> notifyIdxSubToMain_;
};

} // namespace ops_hccl

#endif // AICPU_REDUCE_NHR_H

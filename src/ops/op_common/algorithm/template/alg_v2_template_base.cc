/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "alg_v2_template_base.h"
#include "alg_data_trans_wrapper.h"
#include "aicpu_mesh_group.h"

#include <numeric>

namespace ops_hccl {

HcclResult InsAlgTemplateBase::RunAicpuMeshRounds(
    const std::vector<u32>& ranks, const std::vector<ThreadHandle>& threads, u32 threadNum,
    const std::function<HcclResult(const std::vector<u32>&, bool)>& runRound, const std::vector<u32>* selectedRanks)
{
    CHK_PRT_RET(
        threadNum == 0 || threadNum > threads.size(),
        HCCL_ERROR("[RunAicpuMeshRounds] invalid threadNum[%u] for rank[%u].", threadNum, myRank_), HCCL_E_PARA);
    const std::vector<ThreadHandle> subThreads(threads.begin() + 1, threads.begin() + threadNum);
    const std::vector<u32> mainToSub(subThreads.size(), 0);
    std::vector<u32> subToMain(subThreads.size());
    std::iota(subToMain.begin(), subToMain.end(), 0U);

    const auto runSyncedRound = [&](const std::vector<u32>& peers, bool firstRound) -> HcclResult {
        if (peers.empty()) {
            return HCCL_SUCCESS;
        }
        if (!subThreads.empty()) {
            CHK_RET(PreSyncInterThreads(threads[0], subThreads, mainToSub));
        }
        CHK_RET(runRound(peers, firstRound));
        if (!subThreads.empty()) {
            CHK_RET(PostSyncInterThreads(threads[0], subThreads, subToMain));
        }
        return HCCL_SUCCESS;
    };
    std::vector<std::vector<u32>> groups;
    // 小规模混合 Mesh 沿用原对端顺序。
    if (selectedRanks != nullptr && ranks.size() <= AICPU_MESH_MAX_PEERS_PER_ROUND + 1) {
        groups.push_back(*selectedRanks);
    } else {
        // 完整子通信域统一编号，DEVICE 筛选不改变对端所在的轮次。
        std::vector<u32> sortedRanks = ranks;
        std::sort(sortedRanks.begin(), sortedRanks.end());
        const auto local = std::lower_bound(sortedRanks.begin(), sortedRanks.end(), myRank_);
        CHK_PRT_RET(
            local == sortedRanks.end() || *local != myRank_,
            HCCL_ERROR("[RunAicpuMeshRounds] rank[%u] is absent from Mesh.", myRank_), HCCL_E_PARA);
        const u32 myIndex = static_cast<u32>(local - sortedRanks.begin());
        const size_t roundCount
            = (sortedRanks.size() - 1 + AICPU_MESH_MAX_PEERS_PER_ROUND - 1) / AICPU_MESH_MAX_PEERS_PER_ROUND;
        groups.reserve(roundCount);
        for (u32 roundIdx = 0; roundIdx < roundCount; ++roundIdx) {
            groups.push_back(CalcAicpuMeshRoundPeers(sortedRanks, myIndex, roundIdx, selectedRanks));
        }
    }
    for (size_t roundIdx = 0; roundIdx < groups.size(); ++roundIdx) {
        CHK_RET(runSyncedRound(groups[roundIdx], roundIdx == 0));
    }
    return HCCL_SUCCESS;
}

HcclResult InsAlgTemplateBase::RunAicpuDeviceMeshRounds(
    const std::vector<u32>& ranks, const std::vector<ThreadHandle>& threads,
    const std::map<u32, std::vector<ChannelInfo>>& channels,
    const std::function<HcclResult(const std::vector<u32>&, bool)>& runRound)
{
    std::vector<u32> devicePeers;
    for (const u32 peer : ranks) {
        if (peer == myRank_) {
            continue;
        }
        const auto channel = channels.find(peer);
        CHK_PRT_RET(
            channel == channels.end() || channel->second.empty(),
            HCCL_ERROR("[RunAicpuDeviceMeshRounds] rank[%u] lacks channel to peer[%u].", myRank_, peer), HCCL_E_PARA);
        if (channel->second.front().locationType == EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE) {
            devicePeers.push_back(peer);
        }
    }
    if (devicePeers.empty()) {
        return HCCL_SUCCESS;
    }
    return RunAicpuMeshRounds(ranks, threads, static_cast<u32>(threads.size()), runRound, &devicePeers);
}

InsAlgTemplateBase::InsAlgTemplateBase(
    const OpParam& param, const u32 rankId, // 传通信域的rankId，userRank
    const std::vector<std::vector<u32>>& subCommRanks)
    : opMode_(param.opMode),
      root_(param.root),
      myRank_(rankId),
      subCommRanks_(subCommRanks),
      reduceOp_(param.reduceType),
      enableDetour_(param.enableDetour)
{
    if (subCommRanks.empty()) {
        HCCL_ERROR("[InsAlgTemplateBase] subCommRanks is empty, myRank[%u].", myRank_);
        templateRankSize_ = 0;
    } else if (subCommRanks.size() > 1) {
        templateRankSize_ = subCommRanks[0].size() * subCommRanks[1].size();
    } else {
        templateRankSize_ = subCommRanks[0].size();
    }
}

InsAlgTemplateBase::~InsAlgTemplateBase() {}

HcclResult InsAlgTemplateBase::FastLaunch(const OpParam& param, const TemplateFastLaunchCtx& tempFastLaunchCtx)
{
    (void)param;
    (void)tempFastLaunchCtx;
    HCCL_ERROR("[InsAlgTemplateBase] Unsupported interface of InsAlgTemplateBase::FastLaunch!");
    return HcclResult::HCCL_E_INTERNAL;
}

HcclResult InsAlgTemplateBase::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    (void)param;
    (void)tempAlgParams;
    (void)templateResource;
    HCCL_ERROR("[InsAlgTemplateBase] Unsupported interface of kernel run!");
    return HcclResult::HCCL_E_INTERNAL;
}

HcclResult InsAlgTemplateBase::DPUKernelRun(
    const TemplateDataParams& tempAlgParam, const std::map<u32, std::vector<ChannelInfo>>& channels, const u32 myRank,
    const std::vector<std::vector<uint32_t>>& subCommRanks)
{
    (void)tempAlgParam;
    (void)channels;
    (void)myRank;
    (void)subCommRanks;
    HCCL_ERROR("[InsAlgTemplateBase] Unsupported interface of dpu kernel run!");
    return HcclResult::HCCL_E_INTERNAL;
}

HcclResult InsAlgTemplateBase::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)resourceRequest;
    HCCL_ERROR("[InsAlgTemplateBase] Unsupported interface of resource calculation!");
    return HcclResult::HCCL_E_INTERNAL;
}

HcclResult InsAlgTemplateBase::GetRes(AlgResourceRequest& resourceRequest) const
{
    (void)resourceRequest;
    HCCL_ERROR("[InsAlgTemplateBase] Unsupported interface of resource calculation!");
    return HcclResult::HCCL_E_INTERNAL;
}

u64 InsAlgTemplateBase::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    return 0;
}

u64 InsAlgTemplateBase::GetThreadNum() const { return 0; }

bool InsAlgTemplateBase::IsPcieProtocol(const std::map<u32, std::vector<ChannelInfo>>& channels)
{
    for (auto it = channels.begin(); it != channels.end(); it++) {
        if ((it->second).at(0).protocol == CommProtocol::COMM_PROTOCOL_PCIE) {
            HCCL_DEBUG("[IsPcieProtocol] the protocol of channel is PCIE");
            return true;
        }
    }
    HCCL_DEBUG("[IsPcieProtocol] the protocol of channel is Non-PCIE");
    return false;
}

} // namespace ops_hccl

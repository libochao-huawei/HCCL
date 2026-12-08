/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu/ins_temp_reduce_scatter_v_mesh_1D.h"
#include "aicpu_mesh_group.h"

namespace ops_hccl {
std::vector<CostModelParam> InsTempReduceScatterVMesh1D::CalcCostCoeff(CalcCostCoeffParam param)
{
    int portNum = param.portNum[0];
    int kernelNum = 14;
    int taskNum
        = CostModelManager::CalcTransTaskNum(param.rankSize) + CostModelManager::CalcSyncTaskNum(param.rankSize) * 2;
    float A = 0.0f;
    float B = 0.0f;
    float C = 0.0f;
    float D = 0.0f;

    CostModelManager::Global()->CalcMeshParam(param.dataRatio, param.netType, portNum, param.rankSize, A, param.isPod);
    float B1 = 0.0f;
    float B2 = 0.0f;
    float B3 = 0.0f;
    if (param.inputBuffer != param.scratchBuffer) {
        CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio, EngineType::AICPU, B1);
    }
    if (param.outputBuffer != param.scratchBuffer) {
        CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio, EngineType::AICPU, B2);
    }
    CostModelManager::Global()->CalcLocalReduceParams(param.dataRatio, EngineType::AICPU, B3);
    B = B1 + B2 + (param.rankSize - 1) * B3;
    CostModelManager::Global()->CalcLatencyParams(kernelNum, EngineType::AICPU, C);
    CostModelManager::Global()->CalcLaunchParams(taskNum, EngineType::AICPU, D);

    std::vector<CostModelParam> params;
    params.push_back({A, B, C, D});
    return params;
}

InsTempReduceScatterVMesh1D::InsTempReduceScatterVMesh1D(
    const OpParam& param, const u32 rankId, // 传通信域的rankId，userRank
    const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{}

InsTempReduceScatterVMesh1D::~InsTempReduceScatterVMesh1D() {}

HcclResult InsTempReduceScatterVMesh1D::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    std::vector<HcclChannelDesc> level0Channels;
    CHK_RET(CalcChannelRequestMesh1D(comm, param, topoInfo, subCommRanks_, level0Channels));
    resourceRequest.channels.push_back(level0Channels);
    // 多通道: 通道数即 die 拓扑的运行时体现, 线程按 (peer 数 × 通道数) 申请
    channelsPerRank_ = CalcChannelsPerRank(level0Channels);
    const u32 threadNum = static_cast<u32>(GetThreadNum());
    resourceRequest.slaveThreadNum = threadNum - 1;
    for (u32 index = 0; index < threadNum - 1; index++) {
        resourceRequest.notifyNumPerThread.push_back(1);
    }
    resourceRequest.notifyNumOnMainThread = threadNum - 1;
    HCCL_INFO(
        "[InsTempReduceScatterVMesh1D][CalcRes] channelsPerRank[%u] level0Channels[%zu] slaveThreadNum[%u]",
        channelsPerRank_, level0Channels.size(), resourceRequest.slaveThreadNum);
    return HCCL_SUCCESS;
}

u64 InsTempReduceScatterVMesh1D::GetThreadNum() const
{
    const u32 peers = templateRankSize_ > 1 ? templateRankSize_ - 1 : 1;
    return std::min(peers, AICPU_MESH_MAX_PEERS_PER_ROUND) * channelsPerRank_;
}

u64 InsTempReduceScatterVMesh1D::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    u64 scratchMultiple = templateRankSize_;
    return scratchMultiple;
}

HcclResult InsTempReduceScatterVMesh1D::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    threadNum_ = templateResource.threads.size();
    dataType_ = param.vDataDes.dataType;
    allRankProcessSize_ = tempAlgParams.allRankSliceSize;
    u64 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];
    allRankCounts_.resize(templateRankSize_);
    for (u64 i = 0; i < allRankProcessSize_.size(); ++i) {
        allRankCounts_[i] = allRankProcessSize_[i] / dataTypeSize;
        HCCL_INFO("Rank %llu has process size: %llu bytes", i, allRankProcessSize_[i]);
    }
    // 多通道: 运行期按实际批到的通道刷新, 队列不足时收缩通道用量防越界
    if (!templateResource.channels.empty()) {
        channelsPerRank_ = CalcChannelsPerRank(templateResource.channels);
    }
    const u32 peers = templateRankSize_ > 1 ? templateRankSize_ - 1 : 1;
    const u32 roundPeers = std::min(peers, AICPU_MESH_MAX_PEERS_PER_ROUND);
    if (peers == roundPeers && threadNum_ < GetThreadNum()) {
        u32 shrunk = std::max(1U, threadNum_ / roundPeers);
        HCCL_WARNING(
            "[InsTempReduceScatterVMesh1D] threadNum_[%u] < roundPeers[%u] * channelsPerRank_[%u], shrink channels to "
            "[%u]",
            threadNum_, roundPeers, channelsPerRank_, shrunk);
        channelsPerRank_ = shrunk;
    }
    // 分组路径在线程不足时让同一对端的多条通道复用队列，保留通道集合和数据切分。
    // 单轮路径沿用上方的通道收缩逻辑。
    const u32 queuesPerPeer = std::min(channelsPerRank_, threadNum_ / roundPeers);
    CHK_PRT_RET(
        queuesPerPeer == 0,
        HCCL_ERROR(
            "[InsTempReduceScatterVMesh1D] rank[%u] threads[%u] cannot cover roundPeers[%u]", myRank_, threadNum_,
            roundPeers),
        HCCL_E_INTERNAL);
    HCCL_INFO(
        "[InsTempReduceScatterVMesh1D] Run Start channelsPerRank_[%u] threadNum_[%u]", channelsPerRank_, threadNum_);
    if (peers > roundPeers) {
        CHK_RET(RunAicpuMeshRounds(
            subCommRanks_[0], templateResource.threads, roundPeers * queuesPerPeer,
            [&](const std::vector<u32>& group, bool) {
                return RunReduceScatterV(
                    templateResource.channels, templateResource.threads, tempAlgParams, queuesPerPeer, &group);
            }));
    } else {
        if (threadNum_ > 1) {
            // 定义在alg_v2_template_base.h中的基类
            std::vector<ThreadHandle> subThreads(templateResource.threads.begin() + 1, templateResource.threads.end());
            GetNotifyIdxMainToSub(notifyIdxMainToSub_);
            CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxMainToSub_));
        }
        CHK_RET(RunReduceScatterV(templateResource.channels, templateResource.threads, tempAlgParams, queuesPerPeer));
        if (threadNum_ > 1) {
            // 定义在alg_v2_template_base.h中的基类
            std::vector<ThreadHandle> subThreads(templateResource.threads.begin() + 1, templateResource.threads.end());
            GetNotifyIdxSubToMain(notifyIdxSubToMain_);
            CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
        }
    }
    CHK_RET(PostCopy(param, tempAlgParams, templateResource.threads));
    HCCL_INFO("[InsTempReduceScatterVMesh1D] Run End");
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterVMesh1D::PostCopy(
    const OpParam& param, const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads)
{
    // 通信结束之后，数据都在 cclBuffer 上，需要搬运到对应的输出位置。
    u32 myAlgRank = 0;
    auto iter = std::find(subCommRanks_[0].begin(), subCommRanks_[0].end(), myRank_);
    if (iter != subCommRanks_[0].end()) {
        myAlgRank = std::distance(subCommRanks_[0].begin(), iter);
    } else {
        HCCL_ERROR("[InsTempReduceScatterVMesh1D][RunReduceScatterV] subCommRanks_ or myRank_ is error.");
        return HCCL_E_INTERNAL;
    }
    // 如果是单算子模式, 并且是最后一步算子，需要将数据从 cclBuffer 拷贝到 userOut
    HCCL_INFO("[InsTempReduceScatterVMesh1D][PostCopy], copy from cclBuffer to userOut");
    // 先把本卡的数据从userIn搬运到userOut，然后再在userOut上做规约
    HCCL_INFO("[InsTempReduceScatterVMesh1D][PostCopy]tempAlgParams.repeatNum=%llu", tempAlgParams.repeatNum);
    for (u32 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; repeatIdx++) {
        DataSlice srcSlice = DataSlice(
            tempAlgParams.buffInfo.inputPtr,
            tempAlgParams.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParams.inputRepeatStride
                + tempAlgParams.allRankDispls[myAlgRank],
            allRankProcessSize_[myAlgRank], allRankCounts_[myAlgRank]);
        DataSlice dstSlice = DataSlice(
            tempAlgParams.buffInfo.outputPtr,
            tempAlgParams.buffInfo.outBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride,
            allRankProcessSize_[myAlgRank], allRankCounts_[myAlgRank]);
        CHK_RET(static_cast<HcclResult>(LocalCopy(threads[0], srcSlice, dstSlice)));
        if (dataType_ == HCCL_DATA_TYPE_INT64 || reduceOp_ == HcclReduceOp::HCCL_REDUCE_PROD) {
            CHK_RET(static_cast<HcclResult>(HcommBatchModeEnd(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommBatchModeStart(param.algTag)));
            for (const auto& thread : threads) {
                CHK_RET(static_cast<HcclResult>(HcommThreadJoin(thread, CUSTOM_TIMEOUT)));
            }
        }

        // 把其他卡的数据input累加到output
        for (u32 tmpRank = 0; tmpRank < templateRankSize_; tmpRank++) {
            if (tmpRank != myAlgRank) {
                // 搬的数据量大小为当前卡接收数据量
                DataSlice srcSlice = DataSlice(
                    tempAlgParams.buffInfo.hcclBuff.addr,
                    tempAlgParams.buffInfo.hcclBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride
                        + tmpRank * tempAlgParams.outputSliceStride,
                    allRankProcessSize_[myAlgRank], allRankCounts_[myAlgRank]);
                DataSlice dstSlice = DataSlice(
                    tempAlgParams.buffInfo.outputPtr,
                    tempAlgParams.buffInfo.outBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride,
                    allRankProcessSize_[myAlgRank], allRankCounts_[myAlgRank]);
                CHK_RET(static_cast<HcclResult>(LocalReduce(threads[0], srcSlice, dstSlice, dataType_, reduceOp_)));
            }
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterVMesh1D::RunReduceScatterV(
    const std::map<u32, std::vector<ChannelInfo>>& channels, const std::vector<ThreadHandle>& threads,
    const TemplateDataParams& tempAlgParam, u32 queuesPerPeer, const std::vector<u32>* group)
{
    u32 myAlgRank = 0;
    auto iter = std::find(subCommRanks_[0].begin(), subCommRanks_[0].end(), myRank_);
    if (iter != subCommRanks_[0].end()) {
        myAlgRank = std::distance(subCommRanks_[0].begin(), iter);
    } else {
        HCCL_ERROR("[InsTempReduceScatterVMesh1D][RunReduceScatterV] subCommRanks_ or myRank_ is error.");
        return HCCL_E_INTERNAL;
    }
    u64 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];
    const size_t peers = group == nullptr ? templateRankSize_ - 1 : group->size();
    for (u32 peerIdx = 0; peerIdx < peers; peerIdx++) {
        u32 nextRank = (myAlgRank + 1 + peerIdx) % templateRankSize_;
        if (group != nullptr) {
            CHK_RET(GetAlgRank((*group)[peerIdx], subCommRanks_[0], nextRank));
        }
        u32 remoteRank = subCommRanks_[0][nextRank];
        HCCL_DEBUG(
            "[InsTempReduceScatterVMesh1D][RunReduceScatterV] myRank[%d], toRank[%d], fromRank[%d]", myRank_,
            remoteRank, remoteRank);
        const std::vector<ChannelInfo>& curChannels = channels.at(remoteRank);
        // 按 portGroupSize 权重把该 rank 的变长数据切到多条通道上(单通道拓扑仍为整块, 与原行为一致)
        CHK_RET(CalcDataSplitByPortGroup(
            allRankCounts_[nextRank], dataTypeSize, curChannels, elemCountOut_, sizeOut_, elemOffset_));
        u32 validChannels = std::min(channelsPerRank_, static_cast<u32>(curChannels.size()));
        for (u32 channelIdx = 0; channelIdx < validChannels; channelIdx++) {
            const ChannelInfo& linkSend = curChannels[channelIdx];
            const ChannelInfo& linkRecv = curChannels[channelIdx];
            std::vector<DataSlice> txSrcSlices;
            std::vector<DataSlice> txDstSlices;
            std::vector<DataSlice> rxSrcSlices;
            std::vector<DataSlice> rxDstSlices;

            // 在 HcclBuffer 上进行 ReduceScatterV 操作
            // 由于进程只能访问远端的HcclBuffer，所以只能通过write的方式将自己userIn上的数据写到远端HcclBuffer上
            for (u32 repeatIdx = 0; repeatIdx < tempAlgParam.repeatNum; repeatIdx++) {
                HCCL_INFO("[InsTempReduceScatterVMesh1D] start");
                // 在reduce_scatter_v.cc的创建channels的环节中获取到了remote的HcclBuff的地址
                void* remoteCclBuffAddr = linkSend.remoteCclMem.addr;
                // 在接收的时候接收源应该是远端地址，但是由于rs的mesh算法用的是write，所以rx不用care
                DataSlice txSrcSlice = DataSlice(
                    tempAlgParam.buffInfo.inputPtr,
                    tempAlgParam.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParam.inputRepeatStride
                        + tempAlgParam.allRankDispls[nextRank] + elemOffset_[channelIdx],
                    sizeOut_[channelIdx], elemCountOut_[channelIdx]); // 发送源
                DataSlice txDstSlice = DataSlice(
                    remoteCclBuffAddr,
                    tempAlgParam.buffInfo.hcclBuffBaseOff + repeatIdx * tempAlgParam.outputRepeatStride
                        + myAlgRank * tempAlgParam.outputSliceStride + elemOffset_[channelIdx],
                    sizeOut_[channelIdx], elemCountOut_[channelIdx]); // 发送目标

                txSrcSlices.push_back(txSrcSlice);
                txDstSlices.push_back(txDstSlice);
            }
            SendRecvInfo sendRecvInfo{{linkSend, linkRecv}, {{txSrcSlices, txDstSlices}, {rxSrcSlices, rxDstSlices}}};

            const u32 queIdx = peerIdx * queuesPerPeer + channelIdx % queuesPerPeer;
            CHK_PRT_RET(
                SendRecvWrite(sendRecvInfo, threads[queIdx]),
                HCCL_ERROR("[InsTempReduceScatterVMesh1D] RunReduceScatterV Send failed"), HcclResult::HCCL_E_INTERNAL);
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

void InsTempReduceScatterVMesh1D::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub)
{
    notifyIdxMainToSub.clear();
    u32 slaveThreadNum = threadNum_ > 1 ? threadNum_ - 1 : 0;
    for (u32 slaveThreadIdx = 0; slaveThreadIdx < slaveThreadNum; slaveThreadIdx++) {
        notifyIdxMainToSub.push_back(0);
    }
}

void InsTempReduceScatterVMesh1D::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain)
{
    notifyIdxSubToMain.clear();
    u32 notifyNum = threadNum_ > 1 ? threadNum_ - 1 : 0;
    for (u32 notifyIdx = 0; notifyIdx < notifyNum; notifyIdx++) {
        notifyIdxSubToMain.push_back(notifyIdx);
    }
}
} // namespace ops_hccl

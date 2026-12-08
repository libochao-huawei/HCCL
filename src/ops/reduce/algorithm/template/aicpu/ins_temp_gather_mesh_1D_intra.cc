/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_gather_mesh_1D_intra.h"
#include "alg_data_trans_wrapper.h"
#include "aicpu_mesh_group.h"
#include "template_utils.h"

#include <string_view>

namespace ops_hccl {
std::vector<CostModelParam> InsTempGatherMesh1dIntra::CalcCostCoeff(CalcCostCoeffParam param)
{
    int portNum = (param.isPod && param.netType == CommTopo::COMM_TOPO_CLOS && param.portNum.size() >= 2) ?
                      (param.portNum[0] + param.portNum[1]) :
                      param.portNum[0];
    int kernelNum = 1;
    int taskNum
        = CostModelManager::CalcTransTaskNum(param.rankSize) + CostModelManager::CalcSyncTaskNum(param.rankSize) * 2;
    float A = 0.0f;
    float B = 0.0f;
    float C = 0.0f;
    float D = 0.0f;

    CostModelManager::Global()->CalcMeshParam(param.dataRatio, param.netType, portNum, param.rankSize, A, param.isPod);
    if (param.inputBuffer != param.scratchBuffer) {
        CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio, EngineType::AICPU, B);
    }
    CostModelManager::Global()->CalcLatencyParams(kernelNum, EngineType::AICPU, C);
    CostModelManager::Global()->CalcLaunchParams(taskNum, EngineType::AICPU, D);

    std::vector<CostModelParam> params;
    params.push_back({A, B, C, D});
    HCCL_DEBUG("[InsTempGatherMesh1dIntra][%s][CalcCostCoeff] A=%f B=%f C=%f D=%f.", __func__, A, B, C, D);
    return params;
}

InsTempGatherMesh1dIntra::InsTempGatherMesh1dIntra(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks),
      groupAicpuMesh_(
          std::string_view(param.algName) == "DpuReduceSequenceMeshMesh"
          || std::string_view(param.algName) == "DpuReduceSequenceMeshNHR")
{}
InsTempGatherMesh1dIntra::~InsTempGatherMesh1dIntra() {}

HcclResult InsTempGatherMesh1dIntra::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    GetRes(resourceRequest);
    std::vector<HcclChannelDesc> level0Channels;
    CHK_RET(CalcChannelRequestMesh1D(comm, param, topoInfo, subCommRanks_, level0Channels));
    resourceRequest.channels.push_back(level0Channels);
    return HCCL_SUCCESS;
}

HcclResult InsTempGatherMesh1dIntra::GetRes(AlgResourceRequest& resourceRequest) const
{
    const u32 threadNum = static_cast<u32>(GetThreadNum());
    resourceRequest.slaveThreadNum = threadNum - 1; // 主thread可以通过接口传入的stream来做转换
    resourceRequest.notifyNumPerThread.assign(resourceRequest.slaveThreadNum, 1);
    resourceRequest.notifyNumOnMainThread = threadNum - 1;
    return HCCL_SUCCESS;
}

u64 InsTempGatherMesh1dIntra::GetThreadNum() const
{
    const u32 threadNum = templateRankSize_ > 1 ? templateRankSize_ - 1 : 1;
    return groupAicpuMesh_ ? std::min(threadNum, AICPU_MESH_MAX_PEERS_PER_ROUND) : threadNum;
}

u64 InsTempGatherMesh1dIntra::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    u64 scratchMultiple = templateRankSize_;
    return scratchMultiple;
}

HcclResult InsTempGatherMesh1dIntra::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    CHK_RET(CheckScratchRepeatNum(tempAlgParams, "InsTempGatherMesh1dIntra"));
    HCCL_INFO("[InsTempGatherMesh1dIntra] Run start");
    threadNum_ = templateResource.threads.size();
    HCCL_INFO("[InsTempGatherMesh1dIntra][KernelRun] threadNum:%u", threadNum_);
    tempAlgParams_ = tempAlgParams;

    count_ = tempAlgParams.count;
    dataType_ = param.DataDes.dataType;

    HCCL_DEBUG("[InsTempGatherMesh1dIntra] Rank [%d], get threadNum_[%d].", myRank_, threadNum_);
    CHK_RET(LocalDataCopy(templateResource.threads));
    if (templateRankSize_ == 1) {
        return HcclResult::HCCL_SUCCESS;
    }
    if (groupAicpuMesh_ && subCommRanks_[0].size() > AICPU_MESH_MAX_PEERS_PER_ROUND + 1) {
        CHK_RET(RunAicpuMeshRounds(
            subCommRanks_[0], templateResource.threads, GetThreadNum(), [&](const std::vector<u32>& peers, bool) {
                return RunGatherMesh(templateResource.threads, templateResource.channels, &peers);
            }));
    } else {
        if (threadNum_ > 1) {
            std::vector<ThreadHandle> subThreads(templateResource.threads.begin() + 1, templateResource.threads.end());
            GetNotifyIdxMainToSub(notifyIdxMainToSub_);
            CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxMainToSub_));
        }

        CHK_RET(RunGatherMesh(templateResource.threads, templateResource.channels));

        if (threadNum_ > 1) {
            std::vector<ThreadHandle> subThreads(templateResource.threads.begin() + 1, templateResource.threads.end());
            GetNotifyIdxSubToMain(notifyIdxSubToMain_);
            CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
        }
    }
    CHK_RET(PostLocalCopy(templateResource.threads));
    HCCL_INFO("[InsTempGatherMesh1dIntra] Run End");
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempGatherMesh1dIntra::RunGatherMesh(
    const std::vector<ThreadHandle>& threads, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const std::vector<u32>* peers)
{
    HCCL_INFO("[InsTempGatherMesh1dIntra] RunGatherMesh RankIDs[%d].", myRank_);

    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    HCCL_INFO("[InsTempGatherMesh1dIntra] RunGatherMesh RankIDs[%d], myAlgRank[%d].", myRank_, myAlgRank);

    u64 myAlgCount = tempAlgParams_.allRankProcessedDataCount.at(myAlgRank);
    u64 myAlgOffset = tempAlgParams_.allRankDispls.at(myAlgRank);
    u64 myAlgSize = tempAlgParams_.allRankSliceSize.at(myAlgRank);

    const size_t peerNum = peers == nullptr ? subCommRanks_[0].size() - 1 : peers->size();
    for (u32 threadIdx = 0; threadIdx < peerNum; threadIdx++) {
        const u32 connectedRank = peers == nullptr ?
                                      subCommRanks_[0][(myAlgRank + 1 + threadIdx) % subCommRanks_[0].size()] :
                                      (*peers)[threadIdx];
        u32 connectedAlgRank = 0;
        CHK_RET(GetAlgRank(connectedRank, subCommRanks_[0], connectedAlgRank));
        HCCL_INFO(
            "[InsTempGatherMesh1dIntra] RunGatherMesh RankIDs[%d], connectedRank[%d], connectedAlgRank[%d].", myRank_,
            connectedRank, connectedAlgRank);

        // 异常检查
        CHK_PRT_RET(
            threadIdx >= threads.size() || !channels.count(connectedRank),
            HCCL_ERROR(
                "[InsTempGatherMesh1dIntra][RankID]=%u threadIdx=%u, threads.size=%zu, "
                "connectedRank=%d, channels.size=%zu",
                myRank_, threadIdx, threads.size(), connectedRank, channels.size()),
            HcclResult::HCCL_E_INTERNAL);

        u64 connectedAlgOffset = tempAlgParams_.allRankDispls.at(connectedAlgRank);
        u64 connectedAlgSize = tempAlgParams_.allRankSliceSize.at(connectedAlgRank);
        u64 connectedAlgCount = tempAlgParams_.allRankProcessedDataCount.at(connectedAlgRank);

        // 既不发送也不接受
        if (myAlgSize == 0 && connectedAlgSize == 0) {
            continue;
        }

        // gather 预留兼容offload模式
        const ChannelInfo& linkRemote = channels.at(connectedRank)[0];
        void* remoteCclBuffAddr = linkRemote.remoteCclMem.addr;

        void* txDstPtr = remoteCclBuffAddr;
        void* txSrcPtr = tempAlgParams_.buffInfo.outputPtr;
        void* rxDstPtr = remoteCclBuffAddr;
        void* rxSrcPtr = tempAlgParams_.buffInfo.outputPtr;
        // gather write模式使用tx, rx地址不生效，仅使用对端link做Post/Wait
        // gather read 模式使用rx, tx地址不生效，仅使用对端link做Post/Wait

        std::vector<DataSlice> txSrcSlicesAll;
        std::vector<DataSlice> txDstSlicesAll;
        std::vector<DataSlice> rxSrcSlicesAll;
        std::vector<DataSlice> rxDstSlicesAll;

        for (u32 rpt = 0; rpt < tempAlgParams_.repeatNum; ++rpt) {
            const u64 scratchRepeatStride = tempAlgParams_.sliceSize * templateRankSize_;
            const u64 outBaseOff = tempAlgParams_.buffInfo.outBuffBaseOff + rpt * tempAlgParams_.outputRepeatStride;
            const u64 scratchBase = tempAlgParams_.buffInfo.hcclBuffBaseOff + rpt * scratchRepeatStride;

            u64 txScratchOffset = scratchBase + myAlgOffset;
            u64 txOutOffset = outBaseOff + myAlgOffset;
            u64 txDstOffset = txScratchOffset;

            u64 rxScratchOffset = scratchBase + connectedAlgOffset;
            u64 rxOutOffset = connectedAlgOffset + outBaseOff;
            u64 rxDstOffset = rxScratchOffset;

            // 本地(send)
            txSrcSlicesAll.emplace_back(txSrcPtr, txOutOffset, myAlgSize, myAlgCount);
            // 远程(send)
            txDstSlicesAll.emplace_back(txDstPtr, txDstOffset, myAlgSize, myAlgCount);
            // gather read模式使用rx, 本地(recv)
            rxDstSlicesAll.emplace_back(rxDstPtr, rxDstOffset, connectedAlgSize, connectedAlgCount);
            // 远程(recv)
            rxSrcSlicesAll.emplace_back(rxSrcPtr, rxOutOffset, connectedAlgSize, connectedAlgCount);
        }

        if (myAlgSize == 0) { // 发送数据片为0时，只接收数据
            SlicesList recvSliceList(rxSrcSlicesAll, rxDstSlicesAll);
            DataInfo recvInfo(linkRemote, recvSliceList);
            CHK_PRT_RET(
                RecvWrite(recvInfo, threads[threadIdx]),
                HCCL_ERROR("[InsTempGatherMesh1dIntra] [RunGatherMesh] Recv failed."), HcclResult::HCCL_E_INTERNAL);
        } else if (connectedAlgSize == 0) { // 接收数据片为0时，只发送数据
            SlicesList sendSliceList(txSrcSlicesAll, txDstSlicesAll);
            DataInfo sendInfo(linkRemote, sendSliceList);
            CHK_PRT_RET(
                SendBatchWrite(sendInfo, threads[threadIdx]),
                HCCL_ERROR("[InsTempGatherMesh1dIntra][RunGatherMesh] Send failed."), HcclResult::HCCL_E_INTERNAL);
        } else {
            SendRecvInfo sendRecvInfo{
                {linkRemote, linkRemote}, {{txSrcSlicesAll, txDstSlicesAll}, {rxSrcSlicesAll, rxDstSlicesAll}}};
            CHK_PRT_RET(
                SendRecvBatchWrite(sendRecvInfo, threads[threadIdx]),
                HCCL_ERROR("[InsTempGatherMesh1dIntra][RunGatherMesh] Send failed"), HcclResult::HCCL_E_INTERNAL);
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempGatherMesh1dIntra::LocalDataCopy(const std::vector<ThreadHandle>& threads)
{
    HCCL_INFO("[InsTempGatherMesh1D] LocalDataCopy.");
    if (tempAlgParams_.buffInfo.inputPtr == tempAlgParams_.buffInfo.outputPtr) {
        return HcclResult::HCCL_SUCCESS;
    }
    u32 myAlgRank;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));

    u64 sliceSize = tempAlgParams_.allRankSliceSize.at(myAlgRank);
    u64 sliceCount = tempAlgParams_.allRankProcessedDataCount.at(myAlgRank);
    u64 sliceOffset = tempAlgParams_.allRankDispls.at(myAlgRank);

    if (sliceSize == 0) {
        return HcclResult::HCCL_SUCCESS;
    }

    for (u32 rpt = 0; rpt < tempAlgParams_.repeatNum; ++rpt) {
        // repeat 造成的偏移
        const u64 inBaseOff = tempAlgParams_.buffInfo.inBuffBaseOff + rpt * tempAlgParams_.inputRepeatStride;
        const u64 outBaseOff = tempAlgParams_.buffInfo.outBuffBaseOff + rpt * tempAlgParams_.outputRepeatStride;
        // 数据块rank编号造成的偏移
        const u64 inOff = inBaseOff;
        const u64 outOff = sliceOffset + outBaseOff;

        DataSlice srcSlice(tempAlgParams_.buffInfo.inputPtr, inOff, sliceSize, sliceCount);
        DataSlice dstSlice(tempAlgParams_.buffInfo.outputPtr, outOff, sliceSize, sliceCount);

        HCCL_DEBUG(
            "[InsTempGatherMesh1D][LocalDataCopy] RankID [%d] AlgRank [%d] srcSlice: "
            "inBaseOff[%d] inOff[%d] "
            "sliceSize[%d] count[%d].",
            myRank_, myAlgRank, inBaseOff, inOff, sliceSize, sliceCount);
        HCCL_DEBUG(
            "[InsTempGatherMesh1D][LocalDataCopy] RankID [%d] AlgRank [%d] dstSlice: "
            "outBaseOff[%llu] "
            "outOff[%d] sliceSize[%d] count[%d].",
            myRank_, myAlgRank, outBaseOff, outOff, sliceSize, sliceCount);

        CHK_RET(LocalCopy(threads[0], srcSlice, dstSlice));
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempGatherMesh1dIntra::PostLocalCopy(const std::vector<ThreadHandle>& threads)
{
    HCCL_INFO("[InsTempGatherMesh1dIntra] PostLocalCopy.");

    for (u32 rpt = 0; rpt < tempAlgParams_.repeatNum; ++rpt) {
        const u64 scratchRepeatStride = tempAlgParams_.sliceSize * templateRankSize_;
        const u64 outBaseOff = tempAlgParams_.buffInfo.outBuffBaseOff + rpt * tempAlgParams_.outputRepeatStride;
        const u64 scratchBase = tempAlgParams_.buffInfo.hcclBuffBaseOff + rpt * scratchRepeatStride;

        for (auto rank : subCommRanks_[0]) {
            if (rank == myRank_) {
                continue;
            }
            u32 tAlgRank = 0;
            CHK_RET(GetAlgRank(rank, subCommRanks_[0], tAlgRank));
            if (myRank_ != tempAlgParams_.root) {
                continue;
            }
            u64 sliceSize = tempAlgParams_.allRankSliceSize.at(tAlgRank);
            u64 sliceCount = tempAlgParams_.allRankProcessedDataCount.at(tAlgRank);
            u64 sliceOffset = tempAlgParams_.allRankDispls.at(tAlgRank);

            if (sliceSize == 0) {
                continue;
            }

            u64 outOffset = sliceOffset + outBaseOff;
            u64 scratchOffset = sliceOffset + scratchBase;
            DataSlice srcSlice(tempAlgParams_.buffInfo.hcclBuff.addr, scratchOffset, sliceSize, sliceCount);
            DataSlice dstSlice(tempAlgParams_.buffInfo.outputPtr, outOffset, sliceSize, sliceCount);
            HCCL_DEBUG(
                "[InsTempGatherMesh1D][PostLocalCopy] LocalDataCopy RankID [%d] dataRank "
                "[%d] dataAlgRank[%d] "
                "scratchBase[%llu] outBaseOff[%llu] scratchOffset[%llu] outOffset[%llu].",
                myRank_, rank, tAlgRank, scratchBase, outBaseOff, scratchOffset, outOffset);
            CHK_RET(LocalCopy(threads[0], srcSlice, dstSlice));
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

void InsTempGatherMesh1dIntra::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMianToSub)
{
    notifyIdxMianToSub.clear();
    u32 threadNum = threadNum_;
    u32 slaveThreadNum = threadNum - 1;
    HCCL_INFO(
        "[InsTempGatherMesh1dIntra][GetNotifyIdxMainToSub]threadNum: %u, slaveThreadNum: %u", threadNum,
        slaveThreadNum);
    for (u32 slaveThreadIdx = 0; slaveThreadIdx < slaveThreadNum; slaveThreadIdx++) {
        notifyIdxMianToSub.push_back(0);
    }
}

void InsTempGatherMesh1dIntra::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain)
{
    notifyIdxSubToMain.clear();
    u32 threadNum = threadNum_;
    u32 notifyNum = threadNum - 1;
    for (u32 notifyIdx = 0; notifyIdx < notifyNum; notifyIdx++) {
        notifyIdxSubToMain.push_back(notifyIdx);
    }
}

} // namespace ops_hccl

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aicpu/ins_temp_reduce_scatter_mesh_1D.h"
#include "aicpu_mesh_group.h"
#include "template_utils.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string_view>

namespace ops_hccl {

std::vector<CostModelParam> InsTempReduceScatterMesh1D::CalcCostCoeff(CalcCostCoeffParam param)
{
    float A = 0;
    float B = 0;
    float C = 0;
    float D = 0;
    if (param.rankSize == 1) {
        HCCL_DEBUG("[InsTempReduceScatterMesh1D][CalcCostCoeff] no transfer data");
        CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio, EngineType::AICPU, B);
        std::vector<CostModelParam> params;
        params.push_back({A, B, C, D});
        return params;
    }
    int portNum = 1;
    if (!param.portNum.empty()) {
        portNum = (param.netType == CommTopo::COMM_TOPO_CLOS && param.portNum.size() >= 2) ?
                      (param.portNum[0] + param.portNum[1]) :
                      param.portNum[0];
    }

    int kernelNum = 14;
    int taskNum = CostModelManager::CalcTransTaskNum(param.rankSize)
                  + CostModelManager::CalcSyncTaskNum(param.rankSize) * 2 + 1;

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
    // 规约工作量: PostCopy 对其余 (rankSize-1) 个 slice 逐个 LocalReduce(每份 dataRatio×dataSize 字节),
    // 64bit/PROD 走 host 标量路径由框架 per-call 按 count×1.2ns 折算进 B; B3 项按 900G DMA 建模承接
    // 非 64bit dtype 的规约(64bit 时 host 项为主, B3 约为 host 项的 1%, 双计可忽略)
    const float reduceCopies = static_cast<float>(param.rankSize - 1) * param.dataRatio;
    CostModelManager::Global()->CalcLatencyParams(kernelNum, EngineType::AICPU, C);
    CostModelManager::Global()->CalcLaunchParams(taskNum, EngineType::AICPU, D);

    HCCL_INFO(
        "[InsTempReduceScatterMesh1D][CalcCostCoeff] algName[%s] rankSize[%u] "
        "A=%e B=%e C=%e D=%e reduceCopies=%f.",
        param.algName != nullptr ? param.algName : "(null)", param.rankSize, A, B, C, D, reduceCopies);
    std::vector<CostModelParam> params;
    params.push_back({A, B, C, D, reduceCopies});
    return params;
}

InsTempReduceScatterMesh1D::InsTempReduceScatterMesh1D(
    const OpParam& param, const u32 rankId, // 传通信域的rankId，userRank
    const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks),
      groupAicpuMesh_(
          std::string_view(param.algName) == "DpuReduceScatterSequenceMeshMesh"
          || std::string_view(param.algName) == "DpuReduceScatterSequenceMeshNHR")
{}

InsTempReduceScatterMesh1D::~InsTempReduceScatterMesh1D() {}

HcclResult InsTempReduceScatterMesh1D::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    // 校验topoInfo是否为空
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[InsTempReduceScatterMesh1D][CalcRes] topoInfo is nullptr"), HCCL_E_PARA);

    std::vector<HcclChannelDesc> level0Channels;
    if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS && !topoInfo->level0PcieMix) {
        std::vector<HcclChannelDesc> myChannelDescs;
        CHK_RET(CalcChannelRequestMesh1DWithPriorityTopo(
            comm, param, topoInfo, subCommRanks_, myChannelDescs, CommTopo::COMM_TOPO_1DMESH));
        for (auto channel : myChannelDescs) {
            if (channel.channelProtocol == COMM_PROTOCOL_UB_CTP) {
                level0Channels.push_back(channel);
            }
        }
    } else {
        CHK_RET(CalcChannelRequestMesh1D(comm, param, topoInfo, subCommRanks_, level0Channels));
    }

    // 多通道场景下每个对端 rank 可能对应多条通道，执行期每条通道独占一条从流，
    // 因此线程/notify 需按 channelsPerRank 放大，与 GetThreadNum 保持同一口径。
    // 空通道（MESH_1D_CLOS 过滤非 UB_CTP 后为空）时显式置 1，与执行期
    // 未刷新时的默认值保持一致，避免两端口径分叉。
    if (templateRankSize_ > 1 && !level0Channels.empty()) {
        channelsPerRank_ = CalcChannelsPerRank(level0Channels);
    } else {
        channelsPerRank_ = 1;
    }
    u32 threadNum = static_cast<u32>(GetThreadNum());
    SetThreadNotifyRequest(threadNum, resourceRequest);

    resourceRequest.channels.push_back(level0Channels);
    HCCL_DEBUG(
        "[InsTempReduceScatterMesh1D][CalcRes] myRank[%u], channelsPerRank_[%u], notifyNumOnMainThread[%u], "
        "slaveThreadNum[%u]",
        myRank_, channelsPerRank_, resourceRequest.notifyNumOnMainThread, resourceRequest.slaveThreadNum);
    return HCCL_SUCCESS;
}

u64 InsTempReduceScatterMesh1D::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    u64 scratchMultiple = templateRankSize_;
    return scratchMultiple;
}

void InsTempReduceScatterMesh1D::SetCclSliceStride(const OpParam& param, const TemplateDataParams& tempAlgParams)
{
    cclSliceStride_ = 0;
    cclRepeatStride_ = 0;
    const bool alignStride = param.engine == CommEngine::COMM_ENGINE_AICPU_TS && param.opMode == OpMode::OPBASE
                             && param.opExecuteConfig == OpExecuteConfig::AICPU_TS
                             && std::strcmp(param.algName, "AicpuReduceScatterConcurMeshNHR") == 0
                             && param.DataDes.count * DATATYPE_SIZE_TABLE[param.DataDes.dataType] >= SMALL_SIZE_512KB;
    if (!alignStride || templateRankSize_ <= 1) {
        return;
    }
    const auto& buff = tempAlgParams.buffInfo;
    const u64 maxSliceSize = std::max(tempAlgParams.sliceSize, tempAlgParams.tailSize);
    if (buff.hcclBuffBaseOff > buff.hcclBuff.size || tempAlgParams.repeatNum == 0
        || maxSliceSize > std::numeric_limits<u64>::max() - HCCL_MIN_PIPELINE_SLICE_ALIGN + 1) {
        return;
    }
    const u64 stride = (maxSliceSize + HCCL_MIN_PIPELINE_SLICE_ALIGN - 1) / HCCL_MIN_PIPELINE_SLICE_ALIGN
                       * HCCL_MIN_PIPELINE_SLICE_ALIGN;
    u64 availableBytes = buff.hcclBuff.size - buff.hcclBuffBaseOff;
    if (buff.hcclBuffSize != 0) {
        availableBytes = std::min(availableBytes, buff.hcclBuffSize);
    }
    // 仅填充接收槽位跨度，不增加实际搬运和归约元素；放不下时保留原布局，避免新增循环。
    if (stride > availableBytes / templateRankSize_ / tempAlgParams.repeatNum) {
        HCCL_DEBUG(
            "[InsTempReduceScatterMesh1D] keep original CCL stride: alignedStride[%llu], availableBytes[%llu].", stride,
            availableBytes);
        return;
    }
    cclSliceStride_ = stride;
    cclRepeatStride_ = static_cast<u64>(templateRankSize_) * stride;
    HCCL_INFO(
        "[InsTempReduceScatterMesh1D] CCL receive stride aligned: sliceSize[%llu], tailSize[%llu], "
        "slotStride[%llu], repeatStride[%llu].",
        tempAlgParams.sliceSize, tempAlgParams.tailSize, cclSliceStride_, cclRepeatStride_);
}

HcclResult InsTempReduceScatterMesh1D::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    // Reduce 仅注册 output 侧时 inputSymWindow 为空，RS 阶段必须回退 CCL，
    // 避免使用空 input 窗口或污染输入。
    supportSymmetricMemAccess_ = param.supportSymmetricMemory && param.inputSymWindow != nullptr;
    if (tempAlgParams.sliceSize == 0 && tempAlgParams.tailSize == 0) {
        HCCL_DEBUG(
            "[InsTempReduceScatterMesh1D] myRank[%u] sliceSize and tailSize are 0, skip reduce scatter.", myRank_);
        return HCCL_SUCCESS;
    }
    threadNum_ = GetThreadNum();
    dataType_ = param.DataDes.dataType;
    processSize_ = tempAlgParams.sliceSize;
    count_ = tempAlgParams.sliceSize / DATATYPE_SIZE_TABLE[dataType_];
    SetCclSliceStride(param, tempAlgParams);
    HCCL_INFO("[InsTempReduceScatterMesh1D] Run Start");
    HCCL_INFO(
        "[InsTempReduceScatterMesh1D] KernelRun threadNum_[%u], templateResource.threads.size()[%zu]", threadNum_,
        templateResource.threads.size());
    // begin()+threadNum_ 截断前置长度校验: 线程池不足时迭代器越界是 UB, 显式报错
    CHK_PRT_RET(
        templateResource.threads.size() < threadNum_,
        HCCL_ERROR(
            "[InsTempReduceScatterMesh1D] thread pool size[%zu] less than threadNum_[%u].",
            templateResource.threads.size(), threadNum_),
        HcclResult::HCCL_E_INTERNAL);
    if (groupAicpuMesh_ && subCommRanks_[0].size() > AICPU_MESH_MAX_PEERS_PER_ROUND + 1) {
        CHK_RET(RunAicpuMeshRounds(
            subCommRanks_[0], templateResource.threads, GetThreadNum(), [&](const std::vector<u32>& peers, bool) {
                return RunReduceScatter(templateResource.channels, templateResource.threads, tempAlgParams, &peers);
            }));
    } else {
        if (threadNum_ > 1) {
            std::vector<ThreadHandle> subThreads(
                templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
            GetNotifyIdxMainToSub(notifyIdxMainToSub_);
            CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxMainToSub_));
        }
        CHK_RET(RunReduceScatter(templateResource.channels, templateResource.threads, tempAlgParams));
        if (threadNum_ > 1) {
            std::vector<ThreadHandle> subThreads(
                templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
            GetNotifyIdxSubToMain(notifyIdxSubToMain_);
            CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
        }
    }
    if (dataType_ == HCCL_DATA_TYPE_INT64 || dataType_ == HCCL_DATA_TYPE_UINT64 || dataType_ == HCCL_DATA_TYPE_FP64
        || reduceOp_ == HcclReduceOp::HCCL_REDUCE_PROD) {
        CHK_RET(static_cast<HcclResult>(HcommBatchModeEnd(param.algTag)));
        CHK_RET(static_cast<HcclResult>(HcommBatchModeStart(param.algTag)));
        for (const auto& thread : templateResource.threads) {
            CHK_RET(static_cast<HcclResult>(HcommThreadJoin(thread, CUSTOM_TIMEOUT)));
        }
    }
    CHK_RET(PostCopy(param, tempAlgParams, templateResource.threads));
    if (supportSymmetricMemAccess_) {
        CHK_RET(LocalDataCopy(templateResource.threads, tempAlgParams));
    }
    HCCL_INFO("[InsTempReduceScatterMesh1D] Run End");
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterMesh1D::PostCopy(
    const OpParam& param, const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads)
{
    // 在主线程上归约按来源 rank 存放的 CCL 分片。
    u32 rankIdx = 0;
    auto iter = std::find(subCommRanks_[0].begin(), subCommRanks_[0].end(), myRank_);
    if (iter != subCommRanks_[0].end()) {
        rankIdx = std::distance(subCommRanks_[0].begin(), iter);
    } else {
        HCCL_ERROR("[InsTempReduceScatterMesh1D][PostCopy] subCommRanks_ or myRank_ is error.");
        return HCCL_E_INTERNAL;
    }
    // 根据本 rank 是否为尾块，确定本轮归约的数据量和 CCL 槽位跨度。
    u32 myAlgRank = 0;
    u64 buffSliceStride = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    if (myAlgRank == templateRankSize_ - 1 && tempAlgParams.tailSize > 0) {
        processSize_ = tempAlgParams.tailSize;
        count_ = tempAlgParams.tailSize / DATATYPE_SIZE_TABLE[dataType_];
        buffSliceStride = tempAlgParams.tailSize;
    } else {
        processSize_ = tempAlgParams.sliceSize;
        count_ = tempAlgParams.sliceSize / DATATYPE_SIZE_TABLE[dataType_];
        buffSliceStride = tempAlgParams.sliceSize;
    }

    // 对称路径将结果归约到 input 分片，非对称路径将结果归约到 output 分片。
    void* reduceDstPtr
        = supportSymmetricMemAccess_ ? tempAlgParams.buffInfo.inputPtr : tempAlgParams.buffInfo.outputPtr;
    u64 reduceDstBaseOff
        = supportSymmetricMemAccess_ ? tempAlgParams.buffInfo.inBuffBaseOff : tempAlgParams.buffInfo.outBuffBaseOff;
    u64 reduceDstRepeatStride
        = supportSymmetricMemAccess_ ? tempAlgParams.inputRepeatStride : tempAlgParams.outputRepeatStride;
    u64 reduceDstSliceStride
        = supportSymmetricMemAccess_ ? tempAlgParams.inputSliceStride : tempAlgParams.outputSliceStride;
    for (u32 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; repeatIdx++) {
        if (!supportSymmetricMemAccess_
            && (tempAlgParams.buffInfo.inBuffType != tempAlgParams.buffInfo.outBuffType
                || tempAlgParams.buffInfo.inBuffBaseOff != tempAlgParams.buffInfo.outBuffBaseOff)) {
            DataSlice srcSlice = DataSlice(
                tempAlgParams.buffInfo.inputPtr,
                tempAlgParams.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParams.inputRepeatStride
                    + myAlgRank * tempAlgParams.inputSliceStride,
                processSize_, count_);
            DataSlice dstSlice = DataSlice(
                tempAlgParams.buffInfo.outputPtr,
                tempAlgParams.buffInfo.outBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride
                    + myAlgRank * tempAlgParams.outputSliceStride,
                processSize_, count_);
            CHK_RET(static_cast<HcclResult>(LocalCopy(threads[0], srcSlice, dstSlice)));
        }
        if (dataType_ == HCCL_DATA_TYPE_INT64 || dataType_ == HCCL_DATA_TYPE_UINT64 || dataType_ == HCCL_DATA_TYPE_FP64
            || reduceOp_ == HcclReduceOp::HCCL_REDUCE_PROD) {
            CHK_RET(static_cast<HcclResult>(HcommBatchModeEnd(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommBatchModeStart(param.algTag)));
            for (const auto& thread : threads) {
                CHK_RET(static_cast<HcclResult>(HcommThreadJoin(thread, CUSTOM_TIMEOUT)));
            }
        }
        // 依次归约其他 rank 的 CCL 分片，跳过本 rank 的初值。
        for (u32 tmpRank = 0; tmpRank < templateRankSize_; tmpRank++) {
            if (tmpRank != rankIdx) {
                const u64 scratchOffset = cclSliceStride_ != 0 ?
                                              tempAlgParams.buffInfo.hcclBuffBaseOff + repeatIdx * cclRepeatStride_
                                                  + tmpRank * cclSliceStride_ :
                                              tempAlgParams.buffInfo.hcclBuffBaseOff
                                                  + repeatIdx * tempAlgParams.outputRepeatStride
                                                  + tmpRank * buffSliceStride;
                DataSlice srcSlice
                    = DataSlice(tempAlgParams.buffInfo.hcclBuff.addr, scratchOffset, processSize_, count_);
                DataSlice dstSlice = DataSlice(
                    reduceDstPtr, reduceDstBaseOff + repeatIdx * reduceDstRepeatStride + rankIdx * reduceDstSliceStride,
                    processSize_, count_);
                CHK_RET(static_cast<HcclResult>(LocalReduce(threads[0], srcSlice, dstSlice, dataType_, reduceOp_)));
            }
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterMesh1D::LocalDataCopy(
    const std::vector<ThreadHandle>& threads, const TemplateDataParams& tempAlgParams)
{
    HCCL_INFO("[InsTempReduceScatterMesh1D] LocalDataCopy.");
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    u64 processSize = tempAlgParams.sliceSize;
    u64 sliceCount = tempAlgParams.sliceSize / DATATYPE_SIZE_TABLE[dataType_];
    if (myAlgRank == templateRankSize_ - 1 && tempAlgParams.tailSize > 0) {
        processSize = tempAlgParams.tailSize;
        sliceCount = tempAlgParams.tailSize / DATATYPE_SIZE_TABLE[dataType_];
    }
    for (u32 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; repeatIdx++) {
        DataSlice srcSlice(
            tempAlgParams.buffInfo.inputPtr,
            tempAlgParams.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParams.inputRepeatStride
                + myAlgRank * tempAlgParams.inputSliceStride,
            processSize, sliceCount);
        DataSlice dstSlice(
            tempAlgParams.buffInfo.outputPtr,
            tempAlgParams.buffInfo.outBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride
                + myAlgRank * tempAlgParams.outputSliceStride,
            processSize, sliceCount);
        CHK_RET(LocalCopy(threads[0], srcSlice, dstSlice));
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterMesh1D::RunReduceScatter(
    const std::map<u32, std::vector<ChannelInfo>>& channels, const std::vector<ThreadHandle>& threads,
    const TemplateDataParams& tempAlgParam, const std::vector<u32>* peers)
{
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    u32 queIdx = 1;
    const size_t peerEnd = peers == nullptr ? templateRankSize_ : peers->size() + 1;
    for (u32 rankIdx = 1; rankIdx < peerEnd; rankIdx++) {
        u32 nextRank = (myAlgRank + rankIdx) % templateRankSize_;
        if (peers != nullptr) {
            CHK_RET(GetAlgRank((*peers)[rankIdx - 1], subCommRanks_[0], nextRank));
        }
        u64 sliceSize = processSize_;
        u64 sliceCount = count_;
        u64 outputSliceStride = tempAlgParam.sliceSize;
        if ((nextRank == templateRankSize_ - 1) && (tempAlgParam.tailSize > 0)) {
            sliceSize = tempAlgParam.tailSize;
            sliceCount = tempAlgParam.tailSize / DATATYPE_SIZE_TABLE[dataType_];
            outputSliceStride = tempAlgParam.tailSize;
        }
        u32 remoteRank = subCommRanks_[0][nextRank];
        HCCL_DEBUG(
            "[InsTempReduceScatterMesh1D][RunReduceScatter] myRank[%d], toRank[%d], fromRank[%d]", myRank_, remoteRank,
            remoteRank);
        const std::vector<ChannelInfo>& curChannels = channels.at(remoteRank);
        CHK_RET(CalcDataSplitByPortGroup(
            sliceCount, DATATYPE_SIZE_TABLE[dataType_], curChannels, elemCountOut_, sizeOut_, elemOffset_));
        // per-peer 截断：channelsPerRank_ 是各对端通道数的最大值（CalcChannelsPerRank 取 Max），
        // 通道数不齐的对端须按 curChannels.size() 截断，否则 curChannels[channelIdx] 越界
        // （对齐 all_gather Mesh1D 的 Min 口径先例：数据循环按实际通道数、仅线程申请取 Max）
        u32 curChannelNum = std::min(static_cast<u32>(curChannels.size()), channelsPerRank_);
        for (u32 channelIdx = 0; channelIdx < curChannelNum; channelIdx++) {
            const ChannelInfo& linkSend = curChannels[channelIdx];
            const ChannelInfo& linkRecv = curChannels[channelIdx];
            sliceSize = sizeOut_[channelIdx];
            sliceCount = elemCountOut_[channelIdx];
            std::vector<DataSlice> txSrcSlices;
            std::vector<DataSlice> txDstSlices;
            std::vector<DataSlice> rxSrcSlices;
            std::vector<DataSlice> rxDstSlices;

            // 将属于对端的 input 分片写入对端 CCL，接收槽位按发送 rank 区分。
            for (u32 repeatIdx = 0; repeatIdx < tempAlgParam.repeatNum; repeatIdx++) {
                // 发送源保持用户 input 布局，仅调整 CCL 接收槽位的地址，填充字节不发送。
                const u64 receiveStride = cclSliceStride_ != 0 ? cclSliceStride_ : outputSliceStride;
                const u64 scratchBase
                    = tempAlgParam.buffInfo.hcclBuffBaseOff
                      + repeatIdx * (cclSliceStride_ != 0 ? cclRepeatStride_ : tempAlgParam.outputRepeatStride);
                txSrcSlices.push_back(DataSlice(
                    tempAlgParam.buffInfo.inputPtr,
                    tempAlgParam.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParam.inputRepeatStride
                        + nextRank * tempAlgParam.inputSliceStride + elemOffset_[channelIdx],
                    sliceSize, sliceCount)); // 发送源
                void* remoteCclBuffAddr = linkSend.remoteCclMem.addr;
                // 在接收的时候接收源应该是远端地址，但是由于rs的mesh算法用的是write，所以rx不用care
                rxSrcSlices.push_back(DataSlice(
                    remoteCclBuffAddr,
                    tempAlgParam.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParam.inputRepeatStride
                        + myAlgRank * tempAlgParam.inputSliceStride + elemOffset_[channelIdx],
                    sliceSize, sliceCount)); // 接收源
                rxDstSlices.push_back(DataSlice(
                    tempAlgParam.buffInfo.hcclBuff.addr,
                    scratchBase + nextRank * receiveStride + elemOffset_[channelIdx], sliceSize,
                    sliceCount)); // 接收目标
                txDstSlices.push_back(DataSlice(
                    remoteCclBuffAddr, scratchBase + myAlgRank * receiveStride + elemOffset_[channelIdx], sliceSize,
                    sliceCount)); // 发送目标
            }
            // 对称路径在同一 peer 从流中依次处理各 channel，非对称路径按 channel 分配从流。
            SendRecvInfo sendRecvInfo{
                {linkSend, linkRecv}, {{txSrcSlices, txDstSlices}, {rxSrcSlices, rxDstSlices}}, dataType_};
            CHK_PRT_RET(
                SendRecvBatchWrite(sendRecvInfo, threads[supportSymmetricMemAccess_ ? rankIdx : queIdx]),
                HCCL_ERROR("[InsTempReduceScatterMesh1D] RunReduceScatter Send failed"), HcclResult::HCCL_E_INTERNAL);
            queIdx++;
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

void InsTempReduceScatterMesh1D::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub)
{
    notifyIdxMainToSub.clear();
    u32 threadNum = GetThreadNum();
    HCCL_DEBUG("[InsTempReduceScatterMesh1D][GetNotifyIdxMainToSub] threadNum[%u]", threadNum);
    u32 slaveThreadNum = threadNum - 1;
    for (u32 slaveThreadIdx = 0; slaveThreadIdx < slaveThreadNum; slaveThreadIdx++) {
        notifyIdxMainToSub.push_back(0);
    }
}

void InsTempReduceScatterMesh1D::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain)
{
    notifyIdxSubToMain.clear();
    u32 threadNum = GetThreadNum();
    u32 notifyNum = threadNum - 1;
    for (u32 notifyIdx = 0; notifyIdx < notifyNum; notifyIdx++) {
        notifyIdxSubToMain.push_back(notifyIdx);
    }
}

u64 InsTempReduceScatterMesh1D::GetThreadNum() const
{
    // 主线程 + 每个对端 rank 的每条通道各占一条从流；channelsPerRank_ 由
    // CalcRes（按通道请求）与 SetchannelsPerRank（执行期按通道映射）刷新。
    u32 peerNum = templateRankSize_ > 1 ? templateRankSize_ - 1 : 0;
    if (groupAicpuMesh_) {
        peerNum = std::min(peerNum, AICPU_MESH_MAX_PEERS_PER_ROUND);
    }
    u32 threadNum = peerNum * channelsPerRank_ + 1;
    HCCL_DEBUG(
        "[InsTempReduceScatterMesh1D][GetThreadNum] templateRankSize_[%u], channelsPerRank_[%u], threadNum[%u]",
        templateRankSize_, channelsPerRank_, threadNum);
    return threadNum;
}

HcclResult InsTempReduceScatterMesh1D::GetRes(AlgResourceRequest& resourceRequest) const
{
    u32 threadNum = GetThreadNum();
    resourceRequest.slaveThreadNum = threadNum - 1;
    for (u32 index = 0; index < threadNum - 1; index++) {
        resourceRequest.notifyNumPerThread.push_back(1);
    }
    resourceRequest.notifyNumOnMainThread = threadNum - 1;

    return HCCL_SUCCESS;
}

} // namespace ops_hccl

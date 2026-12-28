/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_reduce_scatter_nhr_nda.h"

#include "alg_data_trans_wrapper.h"
#include "alg_v2_template_register.h"
#include "channel.h"
#include "dpu_alg_data_trans_wrapper.h"

namespace ops_hccl {
InsTempReduceScatterNHRNDA::InsTempReduceScatterNHRNDA(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{}

HcclResult InsTempReduceScatterNHRNDA::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    CHK_RET(GetRes(resourceRequest));

    std::vector<HcclChannelDesc> interChannels;
    CHK_RET(CalcChannelRequestNhr(comm, param, topoInfo, subCommRanks_, interChannels));
    resourceRequest.channels.push_back(interChannels);
    HCCL_INFO(
        "[InsTempReduceScatterNHRNDA][CalcRes] slaveThreadNum[%u] notifyNumOnMainThread[%u] interChannels[%u].",
        resourceRequest.slaveThreadNum, resourceRequest.notifyNumOnMainThread, interChannels.size());
    return HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterNHRNDA::GetRes(AlgResourceRequest& resourceRequest) const
{
    resourceRequest.slaveThreadNum = 0;
    resourceRequest.notifyNumPerThread = {};
    resourceRequest.notifyNumOnMainThread = 0;
    return HCCL_SUCCESS;
}

u64 InsTempReduceScatterNHRNDA::GetThreadNum() const { return 1; }

u64 InsTempReduceScatterNHRNDA::CalcScratchMultiple(BufferType inBufferType, BufferType outBufferType)
{
    (void)inBufferType;
    (void)outBufferType;
    return 2 * templateRankSize_;
}

u64 InsTempReduceScatterNHRNDA::AccSlotOffset(
    const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const
{
    return tempAlgParams.buffInfo.hcclBuffBaseOff
           + (repeatIdx * 2 * templateRankSize_ + sliceIdx) * tempAlgParams.sliceSize;
}

u64 InsTempReduceScatterNHRNDA::LandingSlotOffset(
    const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const
{
    return AccSlotOffset(tempAlgParams, templateRankSize_ + sliceIdx, repeatIdx);
}

HcclResult InsTempReduceScatterNHRNDA::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    dataType_ = param.DataDes.dataType;
    if (templateResource.threads.empty()) {
        HCCL_ERROR("[InsTempReduceScatterNHRNDA] Rank[%u], required thread error.", myRank_);
        return HCCL_E_INTERNAL;
    }

    CHK_RET(LocalDataCopy(tempAlgParams, templateResource.threads[0]));
    CHK_RET(RunNHR(param, tempAlgParams, templateResource));
    CHK_RET(PostLocalCopy(tempAlgParams, templateResource.threads[0]));
    HCCL_INFO("[InsTempReduceScatterNHRNDA] Run End");
    return HCCL_SUCCESS;
}

// 与 InsTempReduceScatterNHR 共用 RS NHR 步进几何
HcclResult InsTempReduceScatterNHRNDA::GetStepInfo(u32 step, AicpuNHRStepInfo& stepInfo) const
{
    u32 rankIdx = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], rankIdx));
    FillReduceScatterNhrStepInfo(rankIdx, templateRankSize_, step, stepInfo);
    return HCCL_SUCCESS;
}

// 框内结果按 inputSliceStride 排列的 N 个分片拷入累加槽
HcclResult
InsTempReduceScatterNHRNDA::LocalDataCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread)
{
    for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
        for (u32 sliceIdx = 0; sliceIdx < templateRankSize_; ++sliceIdx) {
            DataSlice srcSlice(
                tempAlgParams.buffInfo.inputPtr,
                tempAlgParams.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParams.inputRepeatStride
                    + sliceIdx * tempAlgParams.inputSliceStride,
                tempAlgParams.sliceSize, tempAlgParams.count);
            DataSlice dstSlice(
                tempAlgParams.buffInfo.hcclBuff.addr, AccSlotOffset(tempAlgParams, sliceIdx, repeatIdx),
                tempAlgParams.sliceSize, tempAlgParams.count);
            CHK_RET(LocalCopy(thread, srcSlice, dstSlice));
        }
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterNHRNDA::RunNHR(
    const OpParam& param, const TemplateDataParams& tempAlgParams, const TemplateResource& templateResource)
{
    const ThreadHandle& thread = templateResource.threads[0];
    const u32 stepNum = GetNHRStepNum(templateRankSize_);
    for (u32 step = 0; step < stepNum; ++step) {
        AicpuNHRStepInfo stepInfo;
        CHK_RET(GetStepInfo(step, stepInfo));
        const u32 sendToRank = subCommRanks_[0].at(stepInfo.toRank);
        const u32 recvFromRank = subCommRanks_[0].at(stepInfo.fromRank);

        auto txIt = templateResource.channels.find(sendToRank);
        auto rxIt = templateResource.channels.find(recvFromRank);
        if (txIt == templateResource.channels.end() || rxIt == templateResource.channels.end() || txIt->second.empty()
            || rxIt->second.empty()) {
            HCCL_ERROR(
                "[InsTempReduceScatterNHRNDA][RunNHR] channel not found, step[%u], toRank[%u], fromRank[%u].", step,
                sendToRank, recvFromRank);
            return HCCL_E_PARA;
        }
        const ChannelInfo& txChannel = txIt->second[0];
        const ChannelInfo& rxChannel = rxIt->second[0];
        if (txChannel.remoteCclMem.addr == nullptr || rxChannel.remoteCclMem.addr == nullptr) {
            HCCL_ERROR(
                "[InsTempReduceScatterNHRNDA][RunNHR] remote ccl mem is null, step[%u], toRank[%u], fromRank[%u].",
                step, sendToRank, recvFromRank);
            return HCCL_E_PARA;
        }

        std::vector<DataSlice> txSrcSlices;
        std::vector<DataSlice> txDstSlices;
        std::vector<DataSlice> rxSrcSlices;
        std::vector<DataSlice> rxDstSlices;
        for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
            for (u32 txSliceIdx : stepInfo.txSliceIdxs) {
                txSrcSlices.emplace_back(
                    tempAlgParams.buffInfo.hcclBuff.addr, AccSlotOffset(tempAlgParams, txSliceIdx, repeatIdx),
                    tempAlgParams.sliceSize, tempAlgParams.count);
                txDstSlices.emplace_back(
                    txChannel.remoteCclMem.addr, LandingSlotOffset(tempAlgParams, txSliceIdx, repeatIdx),
                    tempAlgParams.sliceSize, tempAlgParams.count);
            }
            for (u32 rxSliceIdx : stepInfo.rxSliceIdxs) {
                rxSrcSlices.emplace_back(
                    rxChannel.remoteCclMem.addr, AccSlotOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.sliceSize, tempAlgParams.count);
                rxDstSlices.emplace_back(
                    tempAlgParams.buffInfo.hcclBuff.addr, LandingSlotOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.sliceSize, tempAlgParams.count);
            }
        }

        TxRxChannels sendRecvChannels(txChannel, rxChannel);
        TxRxSlicesList sendRecvSlicesList({txSrcSlices, txDstSlices}, {rxSrcSlices, rxDstSlices});
        SendRecvInfo sendRecvInfo(sendRecvChannels, sendRecvSlicesList);
        const HcclResult transRet = SendRecvWriteForNda(sendRecvInfo, thread);
        CHK_PRT_RET(
            transRet != HCCL_SUCCESS,
            HCCL_ERROR("[InsTempReduceScatterNHRNDA][RunNHR] SendRecvWriteForNda failed, step[%u].", step),
            HCCL_E_INTERNAL);

        if (dataType_ == HCCL_DATA_TYPE_INT64 || dataType_ == HCCL_DATA_TYPE_UINT64 || dataType_ == HCCL_DATA_TYPE_FP64
            || reduceOp_ == HcclReduceOp::HCCL_REDUCE_PROD) {
            CHK_RET(static_cast<HcclResult>(HcommBatchModeEnd(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommBatchModeStart(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommThreadJoin(thread, CUSTOM_TIMEOUT)));
        }

        for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
            for (u32 rxSliceIdx : stepInfo.rxSliceIdxs) {
                DataSlice srcSlice(
                    tempAlgParams.buffInfo.hcclBuff.addr, LandingSlotOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.sliceSize, tempAlgParams.count);
                DataSlice dstSlice(
                    tempAlgParams.buffInfo.hcclBuff.addr, AccSlotOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.sliceSize, tempAlgParams.count);
                CHK_RET(LocalReduce(thread, srcSlice, dstSlice, dataType_, reduceOp_));
            }
        }
    }
    return HCCL_SUCCESS;
}

HcclResult
InsTempReduceScatterNHRNDA::PostLocalCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread)
{
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
        DataSlice srcSlice(
            tempAlgParams.buffInfo.hcclBuff.addr, AccSlotOffset(tempAlgParams, myAlgRank, repeatIdx),
            tempAlgParams.sliceSize, tempAlgParams.count);
        DataSlice dstSlice(
            tempAlgParams.buffInfo.outputPtr,
            tempAlgParams.buffInfo.outBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride,
            tempAlgParams.sliceSize, tempAlgParams.count);
        CHK_RET(LocalCopy(thread, srcSlice, dstSlice));
    }
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE_V2("InsTempReduceScatterNHRNDA", InsTempReduceScatterNHRNDA);

} // namespace ops_hccl

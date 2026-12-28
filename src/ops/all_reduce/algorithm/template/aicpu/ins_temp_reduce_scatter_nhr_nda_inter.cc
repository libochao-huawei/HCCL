/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_reduce_scatter_nhr_nda_inter.h"

#include "alg_data_trans_wrapper.h"
#include "alg_v2_template_register.h"
#include "channel.h"
#include "dpu_alg_data_trans_wrapper.h"
#include "template_utils.h"

namespace ops_hccl {
InsTempReduceScatterNHRNDAInter::InsTempReduceScatterNHRNDAInter(
    const OpParam& param, u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{}

HcclResult InsTempReduceScatterNHRNDAInter::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    CHK_RET(GetRes(resourceRequest));

    std::vector<HcclChannelDesc> interChannels;
    CHK_RET(CalcChannelRequestNhr(comm, param, topoInfo, subCommRanks_, interChannels));
    resourceRequest.channels.push_back(interChannels);
    HCCL_INFO(
        "[InsTempReduceScatterNHRNDAInter][CalcRes] slaveThreadNum[%u] notifyNumOnMainThread[%u] interChannels[%u].",
        resourceRequest.slaveThreadNum, resourceRequest.notifyNumOnMainThread, interChannels.size());
    return HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterNHRNDAInter::GetRes(AlgResourceRequest& resourceRequest) const
{
    resourceRequest.slaveThreadNum = 0;
    resourceRequest.notifyNumPerThread = {};
    resourceRequest.notifyNumOnMainThread = 0;
    return HCCL_SUCCESS;
}

u64 InsTempReduceScatterNHRNDAInter::GetThreadNum() const { return 1; }

u64 InsTempReduceScatterNHRNDAInter::CalcScratchMultiple(BufferType inBufferType, BufferType outBufferType)
{
    (void)inBufferType;
    (void)outBufferType;
    // hcclBuff 需容纳全部 rank 份额
    return templateRankSize_;
}

u64 InsTempReduceScatterNHRNDAInter::AccSliceOffset(
    const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const
{
    return tempAlgParams.buffInfo.inBuffBaseOff + repeatIdx * tempAlgParams.inputRepeatStride
           + tempAlgParams.allRankDispls.at(sliceIdx);
}

u64 InsTempReduceScatterNHRNDAInter::LandingSliceOffset(
    const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const
{
    return tempAlgParams.buffInfo.hcclBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride
           + tempAlgParams.allRankDispls.at(sliceIdx);
}

HcclResult InsTempReduceScatterNHRNDAInter::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    if (templateResource.threads.empty()) {
        HCCL_ERROR("[InsTempReduceScatterNHRNDAInter] Rank[%u], required thread error.", myRank_);
        return HCCL_E_INTERNAL;
    }
    dataType_ = param.DataDes.dataType;

    CHK_RET(RunNHR(param, tempAlgParams, templateResource));
    CHK_RET(PostLocalCopy(tempAlgParams, templateResource.threads[0]));
    HCCL_INFO("[InsTempReduceScatterNHRNDAInter] Run End");
    return HCCL_SUCCESS;
}

// 与 InsTempReduceScatterNHR 共用 RS NHR 步进几何
HcclResult InsTempReduceScatterNHRNDAInter::GetStepInfo(u32 step, AicpuNHRStepInfo& stepInfo) const
{
    u32 rankIdx = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], rankIdx));
    FillReduceScatterNhrStepInfo(rankIdx, templateRankSize_, step, stepInfo);
    return HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterNHRNDAInter::RunNHR(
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
                "[InsTempReduceScatterNHRNDAInter][RunNHR] channel not found, step[%u], toRank[%u], fromRank[%u].",
                step, sendToRank, recvFromRank);
            return HCCL_E_PARA;
        }
        const ChannelInfo& txChannel = txIt->second[0];
        const ChannelInfo& rxChannel = rxIt->second[0];
        if (txChannel.remoteCclMem.addr == nullptr || rxChannel.remoteCclMem.addr == nullptr) {
            HCCL_ERROR(
                "[InsTempReduceScatterNHRNDAInter][RunNHR] remote ccl mem is null, step[%u], toRank[%u], "
                "fromRank[%u].",
                step, sendToRank, recvFromRank);
            return HCCL_E_PARA;
        }

        std::vector<DataSlice> txSrcSlices;
        std::vector<DataSlice> txDstSlices;
        std::vector<DataSlice> rxSrcSlices;
        std::vector<DataSlice> rxDstSlices;
        for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
            for (u32 txSliceIdx : stepInfo.txSliceIdxs) {
                const u64 sliceSize = tempAlgParams.allRankSliceSize.at(txSliceIdx);
                if (sliceSize == 0) {
                    continue;
                }
                const u64 sliceCount = tempAlgParams.allRankProcessedDataCount.at(txSliceIdx);
                txSrcSlices.emplace_back(
                    tempAlgParams.buffInfo.inputPtr, AccSliceOffset(tempAlgParams, txSliceIdx, repeatIdx), sliceSize,
                    sliceCount);
                txDstSlices.emplace_back(
                    txChannel.remoteCclMem.addr, LandingSliceOffset(tempAlgParams, txSliceIdx, repeatIdx), sliceSize,
                    sliceCount);
            }
            for (u32 rxSliceIdx : stepInfo.rxSliceIdxs) {
                const u64 sliceSize = tempAlgParams.allRankSliceSize.at(rxSliceIdx);
                if (sliceSize == 0) {
                    continue;
                }
                const u64 sliceCount = tempAlgParams.allRankProcessedDataCount.at(rxSliceIdx);
                rxSrcSlices.emplace_back(
                    rxChannel.remoteCclMem.addr, AccSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx), sliceSize,
                    sliceCount);
                rxDstSlices.emplace_back(
                    tempAlgParams.buffInfo.hcclBuff.addr, LandingSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    sliceSize, sliceCount);
            }
        }

        TxRxChannels sendRecvChannels(txChannel, rxChannel);
        TxRxSlicesList sendRecvSlicesList({txSrcSlices, txDstSlices}, {rxSrcSlices, rxDstSlices});
        SendRecvInfo sendRecvInfo(sendRecvChannels, sendRecvSlicesList);
        const HcclResult transRet = SendRecvWriteForNda(sendRecvInfo, thread);
        CHK_PRT_RET(
            transRet != HCCL_SUCCESS,
            HCCL_ERROR("[InsTempReduceScatterNHRNDAInter][RunNHR] SendRecvWriteForNda failed, step[%u].", step),
            HCCL_E_INTERNAL);
        if (dataType_ == HCCL_DATA_TYPE_INT64 || dataType_ == HCCL_DATA_TYPE_UINT64 || dataType_ == HCCL_DATA_TYPE_FP64
            || reduceOp_ == HcclReduceOp::HCCL_REDUCE_PROD) {
            CHK_RET(static_cast<HcclResult>(HcommBatchModeEnd(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommBatchModeStart(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommThreadJoin(thread, CUSTOM_TIMEOUT)));
        }
        for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
            for (u32 rxSliceIdx : stepInfo.rxSliceIdxs) {
                if (tempAlgParams.allRankSliceSize.at(rxSliceIdx) == 0) {
                    continue;
                }
                DataSlice srcSlice(
                    tempAlgParams.buffInfo.hcclBuff.addr, LandingSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.allRankSliceSize.at(rxSliceIdx),
                    tempAlgParams.allRankProcessedDataCount.at(rxSliceIdx));
                DataSlice dstSlice(
                    tempAlgParams.buffInfo.inputPtr, AccSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.allRankSliceSize.at(rxSliceIdx),
                    tempAlgParams.allRankProcessedDataCount.at(rxSliceIdx));
                CHK_RET(LocalReduce(thread, srcSlice, dstSlice, dataType_, reduceOp_));
            }
        }
    }
    return HCCL_SUCCESS;
}

HcclResult
InsTempReduceScatterNHRNDAInter::PostLocalCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread)
{
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    const u64 sliceSize = tempAlgParams.allRankSliceSize.at(myAlgRank);
    const u64 sliceCount = tempAlgParams.allRankProcessedDataCount.at(myAlgRank);
    const u64 sliceOffset = tempAlgParams.allRankDispls.at(myAlgRank);
    if (sliceSize == 0) {
        HCCL_INFO("[InsTempReduceScatterNHRNDAInter][PostLocalCopy] Rank[%u] has no data.", myRank_);
        return HCCL_SUCCESS;
    }
    // 原地时 input/output 最终地址与 repeat 步长一致，无需搬运
    const bool inPlace
        = static_cast<s8*>(tempAlgParams.buffInfo.inputPtr) + tempAlgParams.buffInfo.inBuffBaseOff
              == static_cast<s8*>(tempAlgParams.buffInfo.outputPtr) + tempAlgParams.buffInfo.outBuffBaseOff
          && tempAlgParams.inputRepeatStride == tempAlgParams.outputRepeatStride;
    if (inPlace) {
        return HCCL_SUCCESS;
    }

    for (u64 repeatIdx = 0; repeatIdx < tempAlgParams.repeatNum; ++repeatIdx) {
        DataSlice srcSlice(
            tempAlgParams.buffInfo.inputPtr, AccSliceOffset(tempAlgParams, myAlgRank, repeatIdx), sliceSize,
            sliceCount);
        DataSlice dstSlice(
            tempAlgParams.buffInfo.outputPtr,
            tempAlgParams.buffInfo.outBuffBaseOff + repeatIdx * tempAlgParams.outputRepeatStride + sliceOffset,
            sliceSize, sliceCount);
        CHK_RET(LocalCopy(thread, srcSlice, dstSlice));
    }
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE_V2("InsTempReduceScatterNHRNDAInter", InsTempReduceScatterNHRNDAInter);

} // namespace ops_hccl

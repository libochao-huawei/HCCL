/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_reduce_scatter_omnipipe_nhr_nda.h"
#include "alg_data_trans_wrapper.h"
#include "channel.h"
#include "dpu_alg_data_trans_wrapper.h"

namespace ops_hccl {
InsTempReduceScatterOmniPipeNHRNDA::InsTempReduceScatterOmniPipeNHRNDA() {}

InsTempReduceScatterOmniPipeNHRNDA::InsTempReduceScatterOmniPipeNHRNDA(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{
    templateRankSize_ = subCommRanks[0].size();
}

InsTempReduceScatterOmniPipeNHRNDA::~InsTempReduceScatterOmniPipeNHRNDA() {}

HcclResult InsTempReduceScatterOmniPipeNHRNDA::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    resourceRequest.slaveThreadNum = 0;
    resourceRequest.notifyNumPerThread = {};
    resourceRequest.notifyNumOnMainThread = 0;

    std::vector<HcclChannelDesc> level2Channels;
    CHK_RET(CalcChannelRequestNhr(comm, param, topoInfo, subCommRanks_, level2Channels));
    resourceRequest.channels.push_back(level2Channels);
    HCCL_INFO(
        "[InsTempReduceScatterOmniPipeNHRNDA][CalcRes] slaveThreadNum[%u] notifyNumOnMainThread[%u] "
        "level2Channels[%zu].",
        resourceRequest.slaveThreadNum, resourceRequest.notifyNumOnMainThread, level2Channels.size());
    return HCCL_SUCCESS;
}

// 与 Mesh1dNDA 一致返回 1，按 rank 分槽预留 scratch。
u64 InsTempReduceScatterOmniPipeNHRNDA::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    return 1;
}

HcclResult InsTempReduceScatterOmniPipeNHRNDA::GetRes(AlgResourceRequest& resourceRequest) const
{
    resourceRequest.slaveThreadNum = 0;
    resourceRequest.notifyNumPerThread = {};
    resourceRequest.notifyNumOnMainThread = 0;
    return HCCL_SUCCESS;
}

u64 InsTempReduceScatterOmniPipeNHRNDA::GetThreadNum() const { return 1; }

// 仅第三轴生效（L0/L1 均为单 rank）时执行器复用本模板做本地搬运
HcclResult InsTempReduceScatterOmniPipeNHRNDA::DoLocalCopy(
    const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads)
{
    if (tempAlgParams.sliceSize == 0) {
        HCCL_INFO("[InsTempReduceScatterOmniPipeNHRNDA][DoLocalCopy] sliceSize is 0, skip localcopy.");
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        threads.empty(),
        HCCL_ERROR("[InsTempReduceScatterOmniPipeNHRNDA][DoLocalCopy] Rank[%u], required thread error.", myRank_),
        HCCL_E_INTERNAL);
    void* srcAddr = nullptr;
    void* dstAddr = nullptr;
    if (tempAlgParams.buffInfo.inBuffType == BufferType::INPUT) {
        srcAddr = tempAlgParams.buffInfo.inputPtr;
        dstAddr = tempAlgParams.buffInfo.hcclBuff.addr;
    } else if (tempAlgParams.buffInfo.inBuffType == BufferType::HCCL_BUFFER) {
        srcAddr = tempAlgParams.buffInfo.hcclBuff.addr;
        dstAddr = tempAlgParams.buffInfo.outputPtr;
    } else {
        HCCL_ERROR(
            "[InsTempReduceScatterOmniPipeNHRNDA][DoLocalCopy] inBuffType[%d] is invalid.",
            static_cast<int>(tempAlgParams.buffInfo.inBuffType));
        return HCCL_E_PARA;
    }
    for (u64 i = 0; i < tempAlgParams.repeatNum; ++i) {
        DataSlice srcSlice(
            srcAddr, tempAlgParams.buffInfo.inBuffBaseOff + i * tempAlgParams.inputSliceStride, tempAlgParams.sliceSize,
            tempAlgParams.count);
        DataSlice dstSlice(
            dstAddr, tempAlgParams.buffInfo.outBuffBaseOff + i * tempAlgParams.outputSliceStride,
            tempAlgParams.sliceSize, tempAlgParams.count);
        CHK_RET(LocalCopy(threads[0], srcSlice, dstSlice));
    }
    return HCCL_SUCCESS;
}

u64 InsTempReduceScatterOmniPipeNHRNDA::InputSliceOffset(
    const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const
{
    return tempAlgParams.buffInfo.inBuffBaseOff + tempAlgParams.stepSliceInfo.stepInputSliceStride[sliceIdx]
           + tempAlgParams.stepSliceInfo.inputOmniPipeSliceStride[sliceIdx][repeatIdx];
}

u64 InsTempReduceScatterOmniPipeNHRNDA::OutputSliceOffset(
    const TemplateDataParams& tempAlgParams, u32 sliceIdx, u64 repeatIdx) const
{
    return tempAlgParams.buffInfo.hcclBuffBaseOff + tempAlgParams.stepSliceInfo.stepOutputSliceStride[sliceIdx]
           + tempAlgParams.stepSliceInfo.outputOmniPipeSliceStride[sliceIdx][repeatIdx];
}

HcclResult InsTempReduceScatterOmniPipeNHRNDA::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    if (templateRankSize_ == 1) {
        HCCL_INFO("[InsTempReduceScatterOmniPipeNHRNDA] templateRankSize_ == 1, skip.");
        return HCCL_SUCCESS;
    }
    if (templateResource.threads.empty()) {
        HCCL_ERROR("[InsTempReduceScatterOmniPipeNHRNDA] Rank[%u], required thread error.", myRank_);
        return HCCL_E_INTERNAL;
    }
    dataType_ = param.DataDes.dataType;

    CHK_RET(RunNHR(param, tempAlgParams, templateResource.channels, templateResource.threads[0]));

    HCCL_INFO("[InsTempReduceScatterOmniPipeNHRNDA] Run End");
    return HCCL_SUCCESS;
}

// 与 InsTempReduceScatterOmniPipeNHR 一致的 RS NHR 步进几何
HcclResult InsTempReduceScatterOmniPipeNHRNDA::GetStepInfo(u32 step, AicpuNHRStepInfo& stepInfo) const
{
    u32 rankIdx = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], rankIdx));
    FillReduceScatterNhrStepInfo(rankIdx, templateRankSize_, step, stepInfo);
    return HCCL_SUCCESS;
}

HcclResult InsTempReduceScatterOmniPipeNHRNDA::RunNHR(
    const OpParam& param, const TemplateDataParams& tempAlgParams,
    const std::map<u32, std::vector<ChannelInfo>>& channels, const ThreadHandle& thread)
{
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    const u32 stepNum = GetNHRStepNum(templateRankSize_);
    const u64 repeatNum = tempAlgParams.stepSliceInfo.inputOmniPipeSliceStride[myAlgRank].size();
    void* localCclBuffAddr = tempAlgParams.buffInfo.hcclBuff.addr;

    for (u32 step = 0; step < stepNum; ++step) {
        AicpuNHRStepInfo stepInfo;
        CHK_RET(GetStepInfo(step, stepInfo));
        const u32 sendToRank = subCommRanks_[0].at(stepInfo.toRank);
        const u32 recvFromRank = subCommRanks_[0].at(stepInfo.fromRank);
        auto txIt = channels.find(sendToRank);
        auto rxIt = channels.find(recvFromRank);
        CHK_PRT_RET(
            txIt == channels.end() || rxIt == channels.end() || txIt->second.empty() || rxIt->second.empty(),
            HCCL_ERROR(
                "[InsTempReduceScatterOmniPipeNHRNDA][RunNHR] channel not found, step[%u], toRank[%u], fromRank[%u].",
                step, sendToRank, recvFromRank),
            HCCL_E_PARA);
        const ChannelInfo& txChannel = txIt->second[0];
        const ChannelInfo& rxChannel = rxIt->second[0];
        CHK_PRT_RET(
            txChannel.remoteCclMem.addr == nullptr || rxChannel.remoteCclMem.addr == nullptr,
            HCCL_ERROR(
                "[InsTempReduceScatterOmniPipeNHRNDA][RunNHR] remote ccl mem is null, step[%u], toRank[%u], "
                "fromRank[%u].",
                step, sendToRank, recvFromRank),
            HCCL_E_PARA);

        std::vector<DataSlice> txSrcSlices;
        std::vector<DataSlice> txDstSlices;
        std::vector<DataSlice> rxSrcSlices;
        std::vector<DataSlice> rxDstSlices;
        for (u64 repeatIdx = 0; repeatIdx < repeatNum; ++repeatIdx) {
            for (u32 i = 0; i < stepInfo.nSlices; ++i) {
                const u32 txSliceIdx = stepInfo.txSliceIdxs[i];
                const u32 rxSliceIdx = stepInfo.rxSliceIdxs[i];
                const u64 txSize = tempAlgParams.stepSliceInfo.stepSliceSize[txSliceIdx][repeatIdx];
                const u64 txCount = tempAlgParams.stepSliceInfo.stepCount[txSliceIdx][repeatIdx];
                const u64 rxSize = tempAlgParams.stepSliceInfo.stepSliceSize[rxSliceIdx][repeatIdx];
                const u64 rxCount = tempAlgParams.stepSliceInfo.stepCount[rxSliceIdx][repeatIdx];
                txSrcSlices.emplace_back(
                    localCclBuffAddr, InputSliceOffset(tempAlgParams, txSliceIdx, repeatIdx), txSize, txCount);
                txDstSlices.emplace_back(
                    txChannel.remoteCclMem.addr, OutputSliceOffset(tempAlgParams, txSliceIdx, repeatIdx), txSize,
                    txCount);
                rxSrcSlices.emplace_back(
                    rxChannel.remoteCclMem.addr, InputSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx), rxSize,
                    rxCount);
                rxDstSlices.emplace_back(
                    localCclBuffAddr, OutputSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx), rxSize, rxCount);
            }
        }

        TxRxChannels sendRecvChannels(txChannel, rxChannel);
        TxRxSlicesList sendRecvSlicesList({txSrcSlices, txDstSlices}, {rxSrcSlices, rxDstSlices});
        SendRecvInfo sendRecvInfo(sendRecvChannels, sendRecvSlicesList);
        const HcclResult transRet = SendRecvWriteForNda(sendRecvInfo, thread);
        CHK_PRT_RET(
            transRet != HCCL_SUCCESS,
            HCCL_ERROR("[InsTempReduceScatterOmniPipeNHRNDA][RunNHR] SendRecvWriteForNda failed, step[%u].", step),
            HCCL_E_INTERNAL);
        if (dataType_ == HCCL_DATA_TYPE_INT64 || dataType_ == HCCL_DATA_TYPE_UINT64 || dataType_ == HCCL_DATA_TYPE_FP64
            || reduceOp_ == HcclReduceOp::HCCL_REDUCE_PROD) {
            CHK_RET(static_cast<HcclResult>(HcommBatchModeEnd(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommBatchModeStart(param.algTag)));
            CHK_RET(static_cast<HcclResult>(HcommThreadJoin(thread, CUSTOM_TIMEOUT)));
        }
        for (u64 repeatIdx = 0; repeatIdx < repeatNum; ++repeatIdx) {
            for (u32 i = 0; i < stepInfo.nSlices; ++i) {
                const u32 rxSliceIdx = stepInfo.rxSliceIdxs[i];
                DataSlice srcSlice(
                    localCclBuffAddr, OutputSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.stepSliceInfo.stepSliceSize[rxSliceIdx][repeatIdx],
                    tempAlgParams.stepSliceInfo.stepCount[rxSliceIdx][repeatIdx]);
                DataSlice dstSlice(
                    localCclBuffAddr, InputSliceOffset(tempAlgParams, rxSliceIdx, repeatIdx),
                    tempAlgParams.stepSliceInfo.stepSliceSize[rxSliceIdx][repeatIdx],
                    tempAlgParams.stepSliceInfo.stepCount[rxSliceIdx][repeatIdx]);
                CHK_RET(LocalReduce(thread, srcSlice, dstSlice, dataType_, reduceOp_));
            }
        }
    }
    return HCCL_SUCCESS;
}

REGISTER_TEMPLATE_V2("InsTempReduceScatterOmniPipeNHRNDA", InsTempReduceScatterOmniPipeNHRNDA);

} // namespace ops_hccl

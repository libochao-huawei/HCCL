/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_all_reduce_nhr.h"
#include <cstring>
#include "template_utils.h"

namespace ops_hccl {

// 将非末通道长度向下取整到 512B，余数合入末通道，再重算连续字节偏移，保持总元素数不变。
static HcclResult AlignConcurrentChannelSlices(
    u64 dataTypeSize, std::vector<u64>& elemCounts, std::vector<u64>& sizes, std::vector<u64>& offsets)
{
    CHK_PRT_RET(
        dataTypeSize == 0 || HCCL_MIN_PIPELINE_SLICE_ALIGN % dataTypeSize != 0 || elemCounts.size() != sizes.size()
            || elemCounts.size() != offsets.size(),
        HCCL_ERROR("[AlignConcurrentChannelSlices] invalid data type size or slice vector sizes."), HCCL_E_PARA);
    const u64 alignCount = HCCL_MIN_PIPELINE_SLICE_ALIGN / dataTypeSize;
    // 保留小切片中的有效通道，避免对齐取整将原本有数据的通道清零。
    for (size_t channelIdx = 0; channelIdx + 1 < elemCounts.size(); ++channelIdx) {
        if (elemCounts[channelIdx] < alignCount) {
            return HCCL_SUCCESS;
        }
    }
    u64 remainder = 0;
    u64 offset = 0;
    for (size_t channelIdx = 0; channelIdx < elemCounts.size(); ++channelIdx) {
        if (channelIdx + 1 < elemCounts.size()) {
            const u64 alignedCount = elemCounts[channelIdx] / alignCount * alignCount;
            remainder += elemCounts[channelIdx] - alignedCount;
            elemCounts[channelIdx] = alignedCount;
        } else {
            elemCounts[channelIdx] += remainder;
        }
        sizes[channelIdx] = elemCounts[channelIdx] * dataTypeSize;
        offsets[channelIdx] = offset;
        offset += sizes[channelIdx];
    }
    return HCCL_SUCCESS;
}

InsTempAllReduceNHR::InsTempAllReduceNHR(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{}

InsTempAllReduceNHR::~InsTempAllReduceNHR() {}

std::vector<CostModelParam> InsTempAllReduceNHR::CalcCostCoeff(CalcCostCoeffParam param)
{
    CommTopo netType = param.netType;
    // 多通道判据与执行器 SetchannelsPerRank 触发条件对齐:
    // AICPU_TS 下 pod 或 AicpuAllReduceSoleNHRMultiLink 才校准为多通道, 其余为单链路
    bool isMultiChannelNHR
        = param.isPod || (param.algName != nullptr && strcmp(param.algName, "AicpuAllReduceSoleNHRMultiLink") == 0);
    int portNum = (param.netType == CommTopo::COMM_TOPO_CLOS && param.portNum.size() >= 2 && isMultiChannelNHR) ?
                      (param.portNum[0] + param.portNum[1]) :
                      param.portNum[0];
    if (param.netType == CommTopo::COMM_TOPO_CLOS && isMultiChannelNHR) {
        UpdateNhrMultiLinkPortNum(param.phyLevelPortNums, portNum);
    }
    int log2R = 0;
    for (u32 r = param.rankSize; r > 1; r >>= 1) {
        log2R++;
    }
    int kernelNum = 30 + log2R * 3;
    // 传输+主从流同步+两次本地拷贝
    int taskNum
        = CostModelManager::CalcTransTaskNum((log2R + 1)) * 4 + CostModelManager::CalcSyncTaskNum((log2R + 1)) * 12 + 2;
    float A = 0.0f;
    float B = 0.0f;
    float C = 0.0f;
    float D = 0.0f;

    CostModelManager::Global()->CalcNHRParams(param.dataRatio * 2, netType, portNum, param.rankSize, A, param.isPod);
    float savedB = 0.0f;
    if (param.inputBuffer != param.scratchBuffer) {
        CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio * param.rankSize * 2, EngineType::AICPU, B);
        // 对称零拷贝: RS 直写对端 input 窗口、AG 直读对端 output 窗口, PreCopy/PostCopy 整段免,
        // 仅保留 RS 后 mySlice 的 input→output 落位拷贝(dataRatio 一份)
        float retainedB = 0.0f;
        CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio, EngineType::AICPU, retainedB);
        savedB = B - retainedB;
    } else {
        B = 0.0f;
    }
    // nhr实测和理论估计相差较大，先用经验值
    C = 4e-6 * kernelNum;
    D = 1e-6 * taskNum;
    std::vector<CostModelParam> params;
    params.push_back({A, B, C, D, 0.0f, savedB});
    HCCL_DEBUG("[%s] CalcCostCoeff A=%f B=%f savedB=%f C=%f D=%f.", __func__, A, B, savedB, C, D);
    return params;
}

u64 InsTempAllReduceNHR::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    u32 multiple = 1;
    return multiple;
}

HcclResult InsTempAllReduceNHR::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    std::vector<HcclChannelDesc> level1Channels;
    bool isUBX = topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS && !topoInfo->level0PcieMix;
    if (isUBX) {
        std::vector<HcclChannelDesc> myChannelDescs;
        CHK_RET(CalcChannelRequestNhrMultiJetty(comm, param, topoInfo, subCommRanks_, myChannelDescs));
        for (auto channel : myChannelDescs) {
            if (channel.channelProtocol == COMM_PROTOCOL_UB_CTP) {
                level1Channels.push_back(channel);
            }
        }
        HCCL_DEBUG("[InsTempAllReduceNHR::CalcRes] Get Channel Success!");
    } else {
        CHK_RET(CalcChannelRequestNhr(comm, param, topoInfo, subCommRanks_, level1Channels));
    }
    HCCL_DEBUG(" %s level1Channels.size() is %zu ", __func__, level1Channels.size());
    resourceRequest.channels.push_back(level1Channels);
    channelsPerRank_ = CalcChannelsPerRankMin(level1Channels);
    maxChannelsPerRank_ = CalcChannelsPerRank(level1Channels);
    // 全域一致切分下限只随资源请求下发，执行期在 SetchannelsPerRank 里钳制(见 CalcNhrDomainChannelMin)；
    // 开关由 sole 执行器按执行期是否下发打开，关闭时不扫描
    if (!isUBX && calcDomainChannelMin_) {
        u32 domainChannelMin = channelsPerRank_;
        CHK_RET(CalcNhrDomainChannelMin(comm, param, topoInfo, subCommRanks_, domainChannelMin));
        resourceRequest.nhrDomainChannelMin = domainChannelMin;
    }
    HCCL_INFO(
        "[InsTempAllReduceNHR][CalcRes] channelsPerRank: [%u], maxChannelsPerRank: [%u].", channelsPerRank_,
        maxChannelsPerRank_);
    if (isUBX && maxChannelsPerRank_ > MAX_JETTY_NUM) {
        // 线程数按 maxChannelsPerRank_ 申请，超限判断同口径；超限时沿用基线行为，只打错误日志
        HCCL_ERROR(
            " %s maxChannelsPerRank_ %u is greater than MAX_JETTY_NUM %u", __func__, maxChannelsPerRank_,
            MAX_JETTY_NUM);
    } else {
        HCCL_DEBUG(" %s channelsPerRank_ is %u ", __func__, channelsPerRank_);
    }
    GetRes(resourceRequest);

    HCCL_INFO("[InsTempAllReduceNHR] Calculate resource finished. ");
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceNHR::GetRes(AlgResourceRequest& resourceRequest) const
{
    u32 threadNum = GetThreadNum();
    resourceRequest.slaveThreadNum = threadNum - 1;
    for (u32 index = 0; index < threadNum - 1; index++) {
        resourceRequest.notifyNumPerThread.push_back(1);
    }
    resourceRequest.notifyNumOnMainThread = threadNum - 1;
    return HCCL_SUCCESS;
}

// 线程按链路最多的对端申请；数据切分和通道循环按链路最少的对端算(见 SetchannelsPerRank)
// 基类默认取最大值，这里重写成 min/max
u64 InsTempAllReduceNHR::GetThreadNum() const { return maxChannelsPerRank_; }

HcclResult InsTempAllReduceNHR::SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels)
{
    CHK_PRT_RET(channels.empty(), HCCL_ERROR("[SetchannelsPerRank] channels is empty."), HCCL_E_INTERNAL);
    channelsPerRank_ = CalcChannelsPerRankMin(channels);
    maxChannelsPerRank_ = CalcChannelsPerRank(channels);
    // 孤立分组布局下本地 min 高于全域一致下限时钳制(线程数仍按 maxChannelsPerRank_)
    ClampChannelsPerRankByDomainMin("InsTempAllReduceNHR");
    HCCL_INFO(
        "[InsTempAllReduceNHR][SetchannelsPerRank] channelsPerRank_[%u], maxChannelsPerRank_[%u]", channelsPerRank_,
        maxChannelsPerRank_);
    return HCCL_SUCCESS;
}

void InsTempAllReduceNHR::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub)
{
    notifyIdxMainToSub.clear();
    u32 slaveThreadNum = GetThreadNum() - 1;
    for (u32 i = 0; i < slaveThreadNum; i++) {
        notifyIdxMainToSub.push_back(0);
    }
}

void InsTempAllReduceNHR::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain)
{
    notifyIdxSubToMain.clear();
    u32 notifyNum = GetThreadNum() - 1;
    for (u32 i = 0; i < notifyNum; i++) {
        notifyIdxSubToMain.push_back(i);
    }
}

HcclResult
InsTempAllReduceNHR::PrepareDataSplitForMultiChannel(const TemplateResource& templateResource, bool alignSlices)
{
    CHK_PRT_RET(
        templateResource.channels.empty() || templateResource.channels.begin()->second.empty(),
        HCCL_ERROR("[InsTempAllReduceNHR][PrepareDataSplitForMultiChannel] channels is empty."), HCCL_E_INTERNAL);
    std::vector<u64> elemCountOut;
    u64 totalDataCount = sliceSize_ / dataTypeSize_;
    // 每个 rank 的切片先按通道端口权重分配；对齐模式下再调整该片内部的通道分界。
    CHK_RET(CalcDataSplitByPortGroup(
        totalDataCount, dataTypeSize_, templateResource.channels.begin()->second, elemCountOut, dataSplit_,
        dataOffset_));
    if (alignSlices) {
        CHK_RET(AlignConcurrentChannelSlices(dataTypeSize_, elemCountOut, dataSplit_, dataOffset_));
    }
    // 末 rank 的片长可能不同，需按真实尾片长度独立计算通道长度和偏移。
    if (tailSize_ != sliceSize_ && tailSize_ > 0) {
        std::vector<u64> elemCountOutTail;
        u64 totalDataCountTail = tailSize_ / dataTypeSize_;
        CHK_RET(CalcDataSplitByPortGroup(
            totalDataCountTail, dataTypeSize_, templateResource.channels.begin()->second, elemCountOutTail,
            dataSplitTail_, dataOffsetTail_));
        if (alignSlices) {
            CHK_RET(AlignConcurrentChannelSlices(dataTypeSize_, elemCountOutTail, dataSplitTail_, dataOffsetTail_));
        }
    } else {
        dataSplitTail_ = dataSplit_;
        dataOffsetTail_ = dataOffset_;
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempAllReduceNHR::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    HCCL_INFO("[InsTempAllReduceNHR] KernelRun Start.");

    if (tempAlgParams.sliceSize == 0 && tempAlgParams.tailSize == 0) {
        HCCL_INFO("[InsTempAllReduceNHR] Rank [%u], get slicesize zero.", myRank_);
        return HCCL_SUCCESS;
    }

    CHK_PRT_RET(
        subCommRanks_.size() == 0, HCCL_ERROR("[InsTempAllReduceNHR][KernelRun] subCommRanks is empty."),
        HcclResult::HCCL_E_INTERNAL);
    rankList_ = subCommRanks_.at(0);
    CHK_PRT_RET(
        rankList_.size() != templateRankSize_,
        HCCL_ERROR("[InsTempAllReduceNHR][KernelRun] rank count is invalid in rank list, myRank[%u].", myRank_),
        HcclResult::HCCL_E_INTERNAL);

    // 获取当前rank在rank列表中的序号
    CHK_RET(GetAlgRank(myRank_, rankList_, myRankIdx_));

    processSize_ = tempAlgParams.sliceSize;
    count_ = tempAlgParams.count;
    dataType_ = param.DataDes.dataType;
    dataTypeSize_ = DATATYPE_SIZE_TABLE[dataType_];
    tempAlgParams_ = tempAlgParams;
    supportSymmetricMemAccess_ = param.supportSymmetricMemory;

    // 防御性校验：sliceSize 应为 count * dataTypeSize，不一致时返回错误防止上游语义漂移被静默吞掉
    CHK_PRT_RET(
        processSize_ != count_ * dataTypeSize_,
        HCCL_ERROR(
            "[InsTempAllReduceNHR][KernelRun] processSize_[%llu] != count_[%llu] * dataTypeSize_[%llu], "
            "upstream sliceSize is inconsistent.",
            processSize_, count_, dataTypeSize_),
        HcclResult::HCCL_E_INTERNAL);

    bool isPcieProtocol = IsPcieProtocol(templateResource.channels); // 判断是否存在pcie链路
    isDmaRead_ = isPcieProtocol;                                     // 是否使用Read模式
    HCCL_DEBUG("[InsTempAllReduceNHR] Use Dma Read[%d]", isDmaRead_);

    // 仅在非 DMA Read、非对称内存、rank 数大于 1 时启用首步 tx 跳过 PreCopy 优化
    skipStep0TxPreCopy_ = (!supportSymmetricMemAccess_) && (!isDmaRead_) && (templateRankSize_ > 1);
    step0TxSliceIdxs_.clear();
    if (skipStep0TxPreCopy_) {
        HCCL_INFO("[InsTempAllReduceNHR] Skip step0 tx pre-copy enabled");
    }

    if (count_ == 0) {
        HCCL_WARNING("[InsTempAllReduceNHR][KernelRun] data count is 0.");
        return HcclResult::HCCL_SUCCESS;
    }

    // 只在 AICPU_TS 单算子的 MeshTwoShot+NHR 非 DMA Read 路径中调整 rank 和通道边界。
    const bool alignSlices = param.engine == CommEngine::COMM_ENGINE_AICPU_TS && param.opMode == OpMode::OPBASE
                             && param.opExecuteConfig == OpExecuteConfig::AICPU_TS
                             && std::strcmp(param.algName, "AicpuAllReduceConcurMeshTwoShotNHR") == 0 && !isDmaRead_;
    // 对齐模式下，常规 rank 片长达到 512B 后向下取整，前 R-1 个 rank 取该长度，末 rank 保留全部余数。
    sliceSize_ = (count_ / templateRankSize_) * dataTypeSize_;
    if (alignSlices && sliceSize_ >= HCCL_MIN_PIPELINE_SLICE_ALIGN) {
        sliceSize_ = sliceSize_ / HCCL_MIN_PIPELINE_SLICE_ALIGN * HCCL_MIN_PIPELINE_SLICE_ALIGN;
    }
    tailSize_ = count_ * dataTypeSize_ - sliceSize_ * (templateRankSize_ - 1);

    CHK_RET(PrepareDataSplitForMultiChannel(templateResource, alignSlices));
    threadNum_ = GetThreadNum();
    CHK_PRT_RET(
        threadNum_ > templateResource.threads.size(),
        HCCL_ERROR(
            "[InsTempAllReduceNHR][KernelRun] thread num[%u] more than threads size[%zu], rank[%u].", threadNum_,
            templateResource.threads.size(), myRank_),
        HcclResult::HCCL_E_INTERNAL);

    // 预计算 ReduceScatter 和 AllGather 步骤信息，供后续复用
    CHK_RET(GetReduceScatterStepInfoList(reduceScatterSteps_));
    CHK_RET(GetAllGatherStepInfoList(allGatherSteps_));
    // 收集首步 tx slice 编号，供 PreCopy 跳过和 RunReduceScatter 直发 input 使用
    if (skipStep0TxPreCopy_ && !reduceScatterSteps_.empty()) {
        for (u32 txIdx : reduceScatterSteps_.front().txSliceIdxs) {
            step0TxSliceIdxs_.insert(txIdx);
        }
    }
    // AllGather 最后一步可优化为 Read 模式，远端数据直接读入 output buffer（对称内存路径不支持）
    readLastStepToOutput_ = (!supportSymmetricMemAccess_) && CanReadLastStepToOutput();
    HCCL_DEBUG("[InsTempAllReduceNHR] Read last step to output[%d]", readLastStepToOutput_);

    // 前同步：通知子线程开始 PreCopy
    if (threadNum_ > 1) {
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
        GetNotifyIdxMainToSub(notifyIdxMainToSub_);
        CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxMainToSub_));
    }
    // 将数据从input拷贝到hcclBuffer上，多 channel 并发（对称内存路径跳过）
    if (!supportSymmetricMemAccess_) {
        for (u32 channelIdx = 0; channelIdx < channelsPerRank_; channelIdx++) {
            CHK_RET(PreCopy(tempAlgParams, templateResource.threads, channelIdx));
        }
    }
    // 单 rank：all-reduce 退化为 input→output 的直接拷贝，跳过通信步骤
    if (templateRankSize_ <= 1) {
        for (u32 channelIdx = 0; channelIdx < channelsPerRank_; channelIdx++) {
            CHK_RET(PostCopy(tempAlgParams, templateResource.threads, channelIdx));
        }
        if (threadNum_ > 1) {
            std::vector<ThreadHandle> subThreads(
                templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
            GetNotifyIdxSubToMain(notifyIdxSubToMain_);
            CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
        }
        return HcclResult::HCCL_SUCCESS;
    }
    for (u32 channelIdx = 0; channelIdx < channelsPerRank_; channelIdx++) {
        // TwoShot算法，第一步ReduceScatter
        CHK_RET(RunReduceScatter(tempAlgParams, templateResource.channels, templateResource.threads, channelIdx));
    }
    // 对称内存路径：RS 完成后需等待所有线程完成归约，再拷贝 input[mySlice] 到 output[mySlice]
    if (supportSymmetricMemAccess_ && threadNum_ > 1) {
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
        GetNotifyIdxSubToMain(notifyIdxSubToMain_);
        CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
    }
    if (supportSymmetricMemAccess_) {
        u64 mySliceSize = (myRankIdx_ == templateRankSize_ - 1) ? tailSize_ : sliceSize_;
        u64 mySliceOffset = myRankIdx_ * sliceSize_;
        DataSlice copySrcSlice(
            tempAlgParams.buffInfo.inputPtr, tempAlgParams.buffInfo.inBuffBaseOff + mySliceOffset, mySliceSize,
            mySliceSize / dataTypeSize_);
        DataSlice copyDstSlice(
            tempAlgParams.buffInfo.outputPtr, tempAlgParams.buffInfo.outBuffBaseOff + mySliceOffset, mySliceSize,
            mySliceSize / dataTypeSize_);
        CHK_RET(LocalCopy(templateResource.threads[0], copySrcSlice, copyDstSlice));
    }
    if (supportSymmetricMemAccess_ && threadNum_ > 1) {
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
        GetNotifyIdxMainToSub(notifyIdxMainToSub_);
        CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxMainToSub_));
    }
    for (u32 channelIdx = 0; channelIdx < channelsPerRank_; channelIdx++) {
        // TwoShot算法，第二步AllGather
        CHK_RET(RunAllGather(tempAlgParams, templateResource.channels, templateResource.threads, channelIdx));
    }
    // 将数据从hcclBuffer上拷贝到output上，多 channel 并发（对称内存路径跳过）
    if (!supportSymmetricMemAccess_) {
        for (u32 channelIdx = 0; channelIdx < channelsPerRank_; channelIdx++) {
            CHK_RET(PostCopy(tempAlgParams, templateResource.threads, channelIdx));
        }
    }
    // 后同步：等待所有 channel 的 PreCopy/通信/PostCopy 完成后通知主线程
    if (threadNum_ > 1) {
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
        GetNotifyIdxSubToMain(notifyIdxSubToMain_);
        CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
    }

    HCCL_INFO("[InsTempAllReduceNHR] KernelRun finished.");

    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceNHR::PreCopy(
    const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads, u32 channelIdx) const
{
    HCCL_INFO("[InsTempAllReduceNHR] PreCopy data from input to hccl buffer, channelIdx[%u]", channelIdx);

    void* localInBuffPtr = tempAlgParams.buffInfo.inputPtr;
    void* localHcclBuffPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    u64 inBuffBaseOffset = tempAlgParams.buffInfo.inBuffBaseOff;
    u64 hcclBuffBaseOffset = tempAlgParams.buffInfo.hcclBuffBaseOff;

    // templateRankSize_ == 1 时无 ReduceScatter 步骤，跳过 PreCopy，
    // PostCopy 直接从 input 拷贝到 output，避免 input→cclBuff→output 的冗余搬运
    if (reduceScatterSteps_.empty()) {
        return HcclResult::HCCL_SUCCESS;
    }

    // 如果 input 与 cclBuff 基地址相同且 base 偏移相同（物理同一块内存），跳过整个 PreCopy
    if (localInBuffPtr == localHcclBuffPtr && inBuffBaseOffset == hcclBuffBaseOffset) {
        HCCL_INFO("[InsTempAllReduceNHR] PreCopy skip because input is scratch");
        return HcclResult::HCCL_SUCCESS;
    }

    // ReduceScatter 第一步 txSliceIdxs 中的 slice 将通过 WriteReduce 直接从 input 写入远端 cclBuff，
    // 无需 pre-copy 到本地 cclBuff；其余 slice 需要拷贝到本地 cclBuff，供后续步骤使用
    // 仅在 skipStep0TxPreCopy_ 启用时跳过（DMA Read 路径下远端从 cclBuff 读取，必须 pre-copy）
    for (u32 rankIdx = 0; rankIdx < templateRankSize_; ++rankIdx) {
        if (skipStep0TxPreCopy_ && step0TxSliceIdxs_.count(rankIdx) > 0) {
            continue;
        }
        u64 txSz = (rankIdx == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
        u64 txOff = (rankIdx == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
        u64 inOff = inBuffBaseOffset + rankIdx * sliceSize_ + txOff;
        u64 scOff = hcclBuffBaseOffset + rankIdx * sliceSize_ + txOff;
        DataSlice copySrcSlice(localInBuffPtr, inOff, txSz, txSz / dataTypeSize_);
        DataSlice copyDstSlice(localHcclBuffPtr, scOff, txSz, txSz / dataTypeSize_);
        CHK_RET(LocalCopy(threads.at(channelIdx), copySrcSlice, copyDstSlice));
    }

    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceNHR::RunReduceScatter(
    const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const std::vector<ThreadHandle>& threads, u32 channelIdx)
{
    void* localHcclBuffPtr
        = supportSymmetricMemAccess_ ? tempAlgParams.buffInfo.inputPtr : tempAlgParams.buffInfo.hcclBuff.addr;
    void* localInBuffPtr = tempAlgParams.buffInfo.inputPtr;
    u64 hcclBuffBaseOffset
        = supportSymmetricMemAccess_ ? tempAlgParams.buffInfo.inBuffBaseOff : tempAlgParams.buffInfo.hcclBuffBaseOff;
    u64 inBuffBaseOffset = tempAlgParams.buffInfo.inBuffBaseOff;

    for (u32 stepIdx = 0; stepIdx < reduceScatterSteps_.size(); ++stepIdx) {
        auto& stepInfo = reduceScatterSteps_[stepIdx];
        const bool isFirstStep = (stepIdx == 0);

        CHK_PRT_RET(
            channels.count(rankList_.at(stepInfo.fromRank)) == 0,
            HCCL_ERROR(
                "[InsTempAllReduceNHR][RunReduceScatter] remoteRank[%u] is not in channels.",
                rankList_.at(stepInfo.fromRank)),
            HcclResult::HCCL_E_INTERNAL);
        CHK_PRT_RET(
            channels.count(rankList_.at(stepInfo.toRank)) == 0,
            HCCL_ERROR(
                "[InsTempAllReduceNHR][RunReduceScatter] remoteRank[%u] is not in channels.",
                rankList_.at(stepInfo.toRank)),
            HcclResult::HCCL_E_INTERNAL);

        const ChannelInfo& recvChannel = channels.at(rankList_.at(stepInfo.fromRank)).at(channelIdx);
        const ChannelInfo& sendChannel = channels.at(rankList_.at(stepInfo.toRank)).at(channelIdx);
        std::vector<DataSlice> recvSrcSlicesList;
        std::vector<DataSlice> sendSrcSlicesList;
        std::vector<DataSlice> recvDstSlicesList;
        std::vector<DataSlice> sendDstSlicesList;

        void* sendRemoteHcclBuffPtr
            = supportSymmetricMemAccess_ ? sendChannel.remoteInputGraphMode.addr : sendChannel.remoteCclMem.addr;
        void* recvRemoteHcclBuffPtr
            = supportSymmetricMemAccess_ ? recvChannel.remoteInputGraphMode.addr : recvChannel.remoteCclMem.addr;
        // 第一步 tx 从 input 直接 WriteReduce 到远端 cclBuff；后续步骤从本地 cclBuff 发送
        // 对称内存路径下 localHcclBuffPtr 已指向 input，无需区分首步
        // DMA Read 路径下 skipStep0TxPreCopy_ 为 false，首步从 cclBuff 发送
        void* sendSrcPtr = (skipStep0TxPreCopy_ && isFirstStep) ? localInBuffPtr : localHcclBuffPtr;
        u64 sendSrcBaseOffset = (skipStep0TxPreCopy_ && isFirstStep) ? inBuffBaseOffset : hcclBuffBaseOffset;

        // 在 nhrInBuffType_ 上进行 ReduceScatter 操作
        for (u32 idx = 0; idx < stepInfo.nSlices; ++idx) {
            u32 txIdx = stepInfo.txSliceIdxs.at(idx);
            u32 rxIdx = stepInfo.rxSliceIdxs.at(idx);
            u64 txOff = (txIdx == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
            u64 txSz = (txIdx == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
            u64 rxOff = (rxIdx == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
            u64 rxSz = (rxIdx == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
            sendSrcSlicesList.emplace_back(
                sendSrcPtr, sendSrcBaseOffset + txIdx * sliceSize_ + txOff, txSz, txSz / dataTypeSize_);
            sendDstSlicesList.emplace_back(
                sendRemoteHcclBuffPtr, hcclBuffBaseOffset + txIdx * sliceSize_ + txOff, txSz, txSz / dataTypeSize_);
            recvSrcSlicesList.emplace_back(
                recvRemoteHcclBuffPtr, hcclBuffBaseOffset + rxIdx * sliceSize_ + rxOff, rxSz, rxSz / dataTypeSize_);
            recvDstSlicesList.emplace_back(
                localHcclBuffPtr, hcclBuffBaseOffset + rxIdx * sliceSize_ + rxOff, rxSz, rxSz / dataTypeSize_);
        }
        SendRecvReduceInfo sendRecvReduceInfo{
            {sendChannel, recvChannel},
            {{sendSrcSlicesList, sendDstSlicesList}, {recvSrcSlicesList, recvDstSlicesList}},
            dataType_,
            reduceOp_};

        if (isDmaRead_) {
            CHK_PRT_RET(
                SendRecvReadReduce(sendRecvReduceInfo, threads.at(channelIdx)),
                HCCL_ERROR("[InsTempAllReduceNHR] RunReduceScatter SendRecvReduce failed"),
                HcclResult::HCCL_E_INTERNAL);
        } else {
            // 对称内存路径统一推模式：tx 源为本端 input 中的部分和，目标为对端 input 对称窗口，
            // 切片构造在上方已按 supportSymmetricMemAccess_ 就绪
            CHK_PRT_RET(
                SendRecvBatchWriteReduce(sendRecvReduceInfo, threads.at(channelIdx)),
                HCCL_ERROR("[InsTempAllReduceNHR] RunReduceScatter SendRecvReduce failed"),
                HcclResult::HCCL_E_INTERNAL);
        }
    }

    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceNHR::RunAllGather(
    const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const std::vector<ThreadHandle>& threads, u32 channelIdx)
{
    void* localHcclBuffPtr
        = supportSymmetricMemAccess_ ? tempAlgParams.buffInfo.outputPtr : tempAlgParams.buffInfo.hcclBuff.addr;
    u64 hcclBuffBaseOffset
        = supportSymmetricMemAccess_ ? tempAlgParams.buffInfo.outBuffBaseOff : tempAlgParams.buffInfo.hcclBuffBaseOff;

    lastStepReadSliceIdxs_.clear();

    for (u32 stepIdx = 0; stepIdx < allGatherSteps_.size(); ++stepIdx) {
        auto& stepInfo = allGatherSteps_[stepIdx];
        const bool isLastStep = (stepIdx == allGatherSteps_.size() - 1);
        // Read 优化：AllGather 最后一步远端数据直接读入 output buffer，跳过中间 cclBuff 中转
        if (readLastStepToOutput_ && isLastStep) {
            CHK_RET(RunLastStepReadToOutput(tempAlgParams, channels, threads, channelIdx));
            return HcclResult::HCCL_SUCCESS;
        }

        CHK_PRT_RET(
            channels.count(rankList_.at(stepInfo.fromRank)) == 0,
            HCCL_ERROR(
                "[InsTempAllReduceNHR][RunAllGather] remoteRank[%u] is not in channels.",
                rankList_.at(stepInfo.fromRank)),
            HcclResult::HCCL_E_INTERNAL);
        CHK_PRT_RET(
            channels.count(rankList_.at(stepInfo.toRank)) == 0,
            HCCL_ERROR(
                "[InsTempAllReduceNHR][RunAllGather] remoteRank[%u] is not in channels.",
                rankList_.at(stepInfo.toRank)),
            HcclResult::HCCL_E_INTERNAL);

        const ChannelInfo& recvChannel = channels.at(rankList_.at(stepInfo.fromRank)).at(channelIdx);
        const ChannelInfo& sendChannel = channels.at(rankList_.at(stepInfo.toRank)).at(channelIdx);
        std::vector<DataSlice> sendSrcSlicesList;
        std::vector<DataSlice> sendDstSlicesList;
        std::vector<DataSlice> recvSrcSlicesList;
        std::vector<DataSlice> recvDstSlicesList;

        void* sendRemoteHcclBuffPtr
            = supportSymmetricMemAccess_ ? sendChannel.remoteOutputGraphMode.addr : sendChannel.remoteCclMem.addr;
        void* recvRemoteHcclBuffPtr
            = supportSymmetricMemAccess_ ? recvChannel.remoteOutputGraphMode.addr : recvChannel.remoteCclMem.addr;

        for (u32 idx = 0; idx < stepInfo.nSlices; ++idx) {
            u32 txIdx = stepInfo.txSliceIdxs.at(idx);
            u32 rxIdx = stepInfo.rxSliceIdxs.at(idx);
            u64 txOff = (txIdx == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
            u64 txSz = (txIdx == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
            u64 rxOff = (rxIdx == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
            u64 rxSz = (rxIdx == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
            sendSrcSlicesList.emplace_back(
                localHcclBuffPtr, hcclBuffBaseOffset + txIdx * sliceSize_ + txOff, txSz, txSz / dataTypeSize_);
            sendDstSlicesList.emplace_back(
                sendRemoteHcclBuffPtr, hcclBuffBaseOffset + txIdx * sliceSize_ + txOff, txSz, txSz / dataTypeSize_);
            recvSrcSlicesList.emplace_back(
                recvRemoteHcclBuffPtr, hcclBuffBaseOffset + rxIdx * sliceSize_ + rxOff, rxSz, rxSz / dataTypeSize_);
            recvDstSlicesList.emplace_back(
                localHcclBuffPtr, hcclBuffBaseOffset + rxIdx * sliceSize_ + rxOff, rxSz, rxSz / dataTypeSize_);
        }
        SendRecvInfo sendRecvInfo{
            {sendChannel, recvChannel},
            {{sendSrcSlicesList, sendDstSlicesList}, {recvSrcSlicesList, recvDstSlicesList}}};

        if (supportSymmetricMemAccess_) {
            CHK_PRT_RET(
                SendRecvBatchRead(sendRecvInfo, threads.at(channelIdx)),
                HCCL_ERROR("[InsTempAllReduceNHR] RunAllGather SendRecvBatchRead failed"), HcclResult::HCCL_E_INTERNAL);
        } else if (isDmaRead_) {
            CHK_PRT_RET(
                SendRecvRead(sendRecvInfo, threads.at(channelIdx)),
                HCCL_ERROR("[InsTempAllReduceNHR] RunAllGather SendRecv failed"), HcclResult::HCCL_E_INTERNAL);
        } else {
            CHK_PRT_RET(
                SendRecvBatchWrite(sendRecvInfo, threads.at(channelIdx)),
                HCCL_ERROR("[InsTempAllReduceNHR] RunAllGather SendRecv failed"), HcclResult::HCCL_E_INTERNAL);
        }
    }

    return HcclResult::HCCL_SUCCESS;
}

bool InsTempAllReduceNHR::CanReadLastStepToOutput() const
{
    // 仅在非 DMA Read 路径、output 与 cclBuff 不物理重叠时才能启用 Read 优化
    bool outputIsScratch = tempAlgParams_.buffInfo.outputPtr == tempAlgParams_.buffInfo.hcclBuff.addr
                           && tempAlgParams_.buffInfo.outBuffBaseOff == tempAlgParams_.buffInfo.hcclBuffBaseOff;
    return !isDmaRead_ && tempAlgParams_.buffInfo.outBuffType == BufferType::OUTPUT && !outputIsScratch;
}

bool InsTempAllReduceNHR::IsLastStepReadSlice(u32 algRank) const { return lastStepReadSliceIdxs_.count(algRank) > 0; }

HcclResult InsTempAllReduceNHR::RunLastStepReadToOutput(
    const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const std::vector<ThreadHandle>& threads, u32 channelIdx)
{
    void* localOutBuffPtr = tempAlgParams.buffInfo.outputPtr;
    u64 hcclBuffBaseOffset = tempAlgParams.buffInfo.hcclBuffBaseOff;
    u64 outBuffBaseOffset = tempAlgParams.buffInfo.outBuffBaseOff;

    auto& lastStepInfo = allGatherSteps_.back();
    CHK_PRT_RET(
        channels.count(rankList_.at(lastStepInfo.fromRank)) == 0,
        HCCL_ERROR(
            "[InsTempAllReduceNHR][RunLastStepReadToOutput] remoteRank[%u] is not in channels.",
            rankList_.at(lastStepInfo.fromRank)),
        HcclResult::HCCL_E_INTERNAL);
    CHK_PRT_RET(
        channels.count(rankList_.at(lastStepInfo.toRank)) == 0,
        HCCL_ERROR(
            "[InsTempAllReduceNHR][RunLastStepReadToOutput] remoteRank[%u] is not in channels.",
            rankList_.at(lastStepInfo.toRank)),
        HcclResult::HCCL_E_INTERNAL);

    const ChannelInfo& recvChannel = channels.at(rankList_.at(lastStepInfo.fromRank)).at(channelIdx);
    const ChannelInfo& sendChannel = channels.at(rankList_.at(lastStepInfo.toRank)).at(channelIdx);

    // 对端在其自身的最后一步通过 Read 直接从本 rank 的 cclBuff 拉取这些切片，本 rank 无需发送；
    // sendChannel 仅用于 ACK/DATA_SIGNAL 同步
    std::vector<DataSlice> rxSrcSlicesList;
    std::vector<DataSlice> rxDstSlicesList;
    void* recvRemoteHcclBuffPtr = recvChannel.remoteCclMem.addr;

    for (u32 idx = 0; idx < lastStepInfo.nSlices; ++idx) {
        u32 rxIdx = lastStepInfo.rxSliceIdxs.at(idx);
        u64 rxOff = (rxIdx == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
        u64 rxSz = (rxIdx == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
        u64 rxScratchOff = hcclBuffBaseOffset + rxIdx * sliceSize_ + rxOff;
        u64 rxOutputOff = outBuffBaseOffset + rxIdx * sliceSize_ + rxOff;

        rxSrcSlicesList.emplace_back(recvRemoteHcclBuffPtr, rxScratchOff, rxSz, rxSz / dataTypeSize_);
        rxDstSlicesList.emplace_back(localOutBuffPtr, rxOutputOff, rxSz, rxSz / dataTypeSize_);
        lastStepReadSliceIdxs_.insert(rxIdx);
    }

    // 最后一步使用 Read 模式：远端数据直接读入 output buffer，本 rank 无需发送数据
    const std::vector<DataSlice> emptySlices;
    TxRxSlicesList readSlicesList({emptySlices, emptySlices}, {rxSrcSlicesList, rxDstSlicesList});
    TxRxChannels sendRecvChannels(sendChannel, recvChannel);
    SendRecvInfo readInfo(sendRecvChannels, readSlicesList);

    CHK_PRT_RET(
        SendRecvBatchRead(readInfo, threads.at(channelIdx)),
        HCCL_ERROR("[InsTempAllReduceNHR] RunLastStepReadToOutput SendRecvBatchRead failed"),
        HcclResult::HCCL_E_INTERNAL);

    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceNHR::PostCopy(
    const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads, u32 channelIdx) const
{
    HCCL_INFO("[InsTempAllReduceNHR][PostCopy] Opbase copy from scratchBuffer to userOut, channelIdx[%u]", channelIdx);

    void* localHcclBuffPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    void* localOutBuffPtr = tempAlgParams.buffInfo.outputPtr;
    void* localInBuffPtr = tempAlgParams.buffInfo.inputPtr;
    u64 hcclBuffBaseOffset = tempAlgParams.buffInfo.hcclBuffBaseOff;
    u64 outBuffBaseOffset = tempAlgParams.buffInfo.outBuffBaseOff;
    u64 inBuffBaseOffset = tempAlgParams.buffInfo.inBuffBaseOff;

    // templateRankSize_ == 1 时无通信步骤，PreCopy 已跳过，直接从 input 拷贝到 output
    // 数据未分片，只需 channelIdx==0 拷贝一次
    // 注意：此分支必须在 output==cclBuff 跳过判断之前，因为单 rank 场景下数据在 input 而非 cclBuff
    if (reduceScatterSteps_.empty()) {
        if (channelIdx != 0) {
            return HcclResult::HCCL_SUCCESS;
        }
        DataSlice copySrcSlice(localInBuffPtr, inBuffBaseOffset, processSize_, count_);
        DataSlice copyDstSlice(localOutBuffPtr, outBuffBaseOffset, processSize_, count_);
        CHK_RET(LocalCopy(threads.at(channelIdx), copySrcSlice, copyDstSlice));
        return HcclResult::HCCL_SUCCESS;
    }

    // output 与 cclBuff 基地址相同且 base 偏移相同（物理同一块内存的同一区域）时无需拷贝
    // 仅判地址不够：parallel executor 中 outputPtr==cclMem.addr 但 outBuffBaseOff != hcclBuffBaseOff
    // 仅多 rank 路径生效：单 rank 路径数据在 input，必须走 input→output 拷贝
    if (localOutBuffPtr == localHcclBuffPtr && outBuffBaseOffset == hcclBuffBaseOffset) {
        HCCL_INFO("[InsTempAllReduceNHR] PostCopy skip because output is scratch");
        return HcclResult::HCCL_SUCCESS;
    }

    // 按 channel 分片将 cclBuff → output
    // readLastStepToOutput_ 启用时，最后一步已直接读入 output 的切片跳过拷贝
    // lastStepReadSliceIdxs_ 为 std::set，IsLastStepReadSlice 为 O(logN) 查找
    for (u32 algRank = 0; algRank < templateRankSize_; ++algRank) {
        if (readLastStepToOutput_ && IsLastStepReadSlice(algRank)) {
            continue;
        }
        u64 rxSz = (algRank == templateRankSize_ - 1) ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
        u64 rxOff = (algRank == templateRankSize_ - 1) ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
        u64 scratchOff = hcclBuffBaseOffset + algRank * sliceSize_ + rxOff;
        u64 outOff = outBuffBaseOffset + algRank * sliceSize_ + rxOff;
        DataSlice srcSlice(localHcclBuffPtr, scratchOff, rxSz, rxSz / dataTypeSize_);
        DataSlice dstSlice(localOutBuffPtr, outOff, rxSz, rxSz / dataTypeSize_);
        CHK_RET(LocalCopy(threads.at(channelIdx), srcSlice, dstSlice));
    }
    return HcclResult::HCCL_SUCCESS;
}

// 计算ReduceScatter每轮收发的对端以及slice编号
HcclResult InsTempAllReduceNHR::GetReduceScatterStepInfoList(std::vector<NHRStepInfo>& stepInfoList) const
{
    stepInfoList.clear();

    u32 nSteps = GetNHRStepNum();
    stepInfoList.resize(nSteps);

    for (u32 step = 0; step < nSteps; step++) {
        // 计算通信对象
        u32 deltaRank = 1 << step;
        u32 sendToIdx = (myRankIdx_ + templateRankSize_ - deltaRank) % templateRankSize_;
        u32 recvFromIdx = (myRankIdx_ + deltaRank) % templateRankSize_;

        // 数据份数和数据编号增量
        u32 nSlices = (templateRankSize_ - 1 + (1 << step)) / (1 << (step + 1));
        u32 deltaSliceIndex = 1 << (step + 1);
        u32 txSliceIdx = sendToIdx;
        u32 rxSliceIdx = myRankIdx_;

        NHRStepInfo& currStepInfo = stepInfoList[step];
        currStepInfo.step = step;
        currStepInfo.myRank = myRankIdx_;
        currStepInfo.nSlices = nSlices;
        currStepInfo.toRank = sendToIdx;
        currStepInfo.fromRank = recvFromIdx;

        // 计算本rank在每轮收/发中的slice编号
        currStepInfo.txSliceIdxs.reserve(nSlices);
        currStepInfo.rxSliceIdxs.reserve(nSlices);
        for (u32 i = 0; i < nSlices; i++) {
            currStepInfo.txSliceIdxs.push_back(txSliceIdx);
            currStepInfo.rxSliceIdxs.push_back(rxSliceIdx);
            HCCL_DEBUG(
                "[InsTempAllReduceNHR][GetReduceScatterStepInfoList] i[%u] txSliceIdx[%u] rxSliceIdx[%u]", i,
                txSliceIdx, rxSliceIdx);
            txSliceIdx = (txSliceIdx + templateRankSize_ - deltaSliceIndex) % templateRankSize_;
            rxSliceIdx = (rxSliceIdx + templateRankSize_ - deltaSliceIndex) % templateRankSize_;
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

// 计算AllGather每轮收发的对端以及slice编号
HcclResult InsTempAllReduceNHR::GetAllGatherStepInfoList(std::vector<NHRStepInfo>& stepInfoList) const
{
    stepInfoList.clear();

    u32 nSteps = GetNHRStepNum();
    stepInfoList.resize(nSteps);
    for (u32 step = 0; step < nSteps; step++) {
        // 计算通信对象
        u32 deltaRank = 1 << (nSteps - 1 - step);
        u32 sendToIdx = (myRankIdx_ + deltaRank) % templateRankSize_;
        u32 recvFromIdx = (myRankIdx_ + templateRankSize_ - deltaRank) % templateRankSize_;

        // 数据份数和数据编号增量
        u32 nSlices = (templateRankSize_ - 1 + (1 << (nSteps - 1 - step))) / (1 << (nSteps - step));
        u32 deltaSliceIndex = 1 << (nSteps - step);
        u32 txSliceIdx = myRankIdx_;
        u32 rxSliceIdx = (myRankIdx_ - (1 << (nSteps - 1 - step)) + templateRankSize_) % templateRankSize_;

        NHRStepInfo& currStepInfo = stepInfoList[step];
        currStepInfo.step = step;
        currStepInfo.toRank = sendToIdx;
        currStepInfo.fromRank = recvFromIdx;
        currStepInfo.myRank = myRankIdx_;
        currStepInfo.nSlices = nSlices;

        // 计算本rank在每轮收/发中的slice编号
        currStepInfo.txSliceIdxs.reserve(nSlices);
        currStepInfo.rxSliceIdxs.reserve(nSlices);
        for (u32 i = 0; i < nSlices; i++) {
            currStepInfo.txSliceIdxs.push_back(txSliceIdx);
            currStepInfo.rxSliceIdxs.push_back(rxSliceIdx);
            HCCL_DEBUG(
                "[InsTempAllReduceNHR][GetAllGatherStepInfoList] i[%u] txSliceIdx[%u] rxSliceIdx[%u]", i, txSliceIdx,
                rxSliceIdx);
            txSliceIdx = (txSliceIdx + templateRankSize_ - deltaSliceIndex) % templateRankSize_;
            rxSliceIdx = (rxSliceIdx + templateRankSize_ - deltaSliceIndex) % templateRankSize_;
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

u32 InsTempAllReduceNHR::GetNHRStepNum() const
{
    u32 nSteps = 0;
    for (u32 tmp = templateRankSize_ - 1; tmp != 0; tmp >>= 1, nSteps++) {
    }
    HCCL_DEBUG("[InsTempAllReduceNHR][GetNHRStepNum] rankSize[%u] nSteps[%u]", templateRankSize_, nSteps);

    return nSteps;
}

} // namespace ops_hccl

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_scatter_rhd.h"
#include "cost_model.h"

namespace ops_hccl {

// preferred-only：固定占位系数（不可返回空——空系数会使算法在 cost 表注册阶段被跳过，
// 显式配置也无法选中）
std::vector<CostModelParam> InsTempScatterRHD::CalcCostCoeff(CalcCostCoeffParam param)
{
    (void)param;
    std::vector<CostModelParam> params;
    params.push_back({0.0f, 0.0f, 1.0f, 0.0f});
    return params;
}

InsTempScatterRHD::InsTempScatterRHD(
    const OpParam& param, const u32 rankId, // 传通信域的rankId，userRank
    const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{}

InsTempScatterRHD::~InsTempScatterRHD() {}

u64 InsTempScatterRHD::GetThreadNum() const
{
    // 线程数等于每对端最大通道数（对齐 AllGather RHD :81 GetThreadNum 返回 maxChannelsPerRank_）
    return maxChannelsPerRank_;
}

void InsTempScatterRHD::SetRoot(u32 root)
{
    HCCL_INFO("[InsTempScatterRHD][SetRoot] myRank_ [%u], set root_ [%u] ", myRank_, root);
    root_ = root;
}

// 运行时重算（对齐 AllGather RHD / NHR 的双变量 override）：executor 建链完成后回调，用实际
// ChannelInfo 重算。maxChannelsPerRank_（Max）驱动线程分配；channelsPerRank_（Min）只用来发现
// 某对端通道数为 0——每步的提交上界在 RunRHD 里按该步对端的链路确定，不用这个最小值
HcclResult InsTempScatterRHD::SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels)
{
    CHK_PRT_RET(channels.empty(), HCCL_ERROR("[SetchannelsPerRank] channels is empty."), HCCL_E_INTERNAL);
    channelsPerRank_ = CalcChannelsPerRankMin(channels);
    maxChannelsPerRank_ = CalcChannelsPerRank(channels);
    CHK_PRT_RET(
        channelsPerRank_ == 0, HCCL_ERROR("[SetchannelsPerRank] min channel num per rank is 0."), HCCL_E_INTERNAL);
    HCCL_INFO(
        "[InsTempScatterRHD][SetchannelsPerRank] channelsPerRank_[%u], maxChannelsPerRank_[%u]", channelsPerRank_,
        maxChannelsPerRank_);
    return HCCL_SUCCESS;
}

void InsTempScatterRHD::SetRearrangeScratch(void* ptr, u64 size)
{
    rearrangeScratchPtr_ = ptr;
    rearrangeScratchSize_ = size;
}

HcclResult InsTempScatterRHD::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    CHK_PTR_NULL(topoInfo);

    // 建链口径对齐 InsTempScatterNHR 的 CalcChannelRequestNhr（±2^k 连接集）；非 2^N 时 RHD
    // 的物理对端经 v→phys 平移会落在 ±2^k 之外（如 p=9、root=0 时 algRank0↔3 距离 3 缺链，
    // 运行时报 E_INTERNAL 且对端挂死），用既有接口 CreateChannelRequestByRankId 补齐缺失
    // 对端；2^N 时连接集与 ±2^k 一致，补齐循环零命中、行为零变化
    std::vector<HcclChannelDesc> level0Channels;
    CHK_RET(CalcChannelRequestNhr(comm, param, topoInfo, subCommRanks_, level0Channels));
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    std::set<u32> connectRanks;
    CHK_RET(RhdCalcConnectRanks(subCommRanks_[0].size(), myAlgRank, connectRanks));
    for (u32 peerAlgRank : connectRanks) {
        const u32 remoteRank = subCommRanks_[0].at(peerAlgRank);
        bool covered = false;
        for (const auto& desc : level0Channels) {
            if (desc.remoteRank == remoteRank) {
                covered = true;
                break;
            }
        }
        if (covered) {
            continue;
        }
        // CreateChannelRequestByRankId 会 clear 入参向量——经临时向量转接后并入
        std::vector<HcclChannelDesc> peerChannels;
        CHK_RET(CreateChannelRequestByRankId(comm, param, myRank_, remoteRank, peerChannels));
        level0Channels.insert(level0Channels.end(), peerChannels.begin(), peerChannels.end());
        HCCL_INFO(
            "[InsTempScatterRHD][CalcRes] myRank[%u] append channel to remoteRank[%u] (outside NHR +/-2^k set).",
            myRank_, remoteRank);
    }
    resourceRequest.channels.push_back(level0Channels);
    // O(p·log p) 全 root 并集建链使各对端通道数不均：maxChannelsPerRank_（Max）驱动线程分配，
    // 保证每条物理通道都有线程可提交。channelsPerRank_（Min）不在这里赋值：建链完成后由
    // SetchannelsPerRank 按实际通道重算，并用它发现某对端通道数为 0
    maxChannelsPerRank_ = CalcChannelsPerRank(level0Channels);
    HCCL_INFO("[InsTempScatterRHD][CalcRes] maxChannelsPerRank_[%u]", maxChannelsPerRank_);
    CHK_RET(GetRes(resourceRequest));
    return HCCL_SUCCESS;
}

HcclResult InsTempScatterRHD::GetRes(AlgResourceRequest& resourceRequest) const
{
    u32 threadNum = static_cast<u32>(GetThreadNum());
    // 从线程数和通知数都由 threadNum - 1 得到，线程数为 0 时会下溢，先拦截
    CHK_PRT_RET(
        threadNum == 0,
        HCCL_ERROR("[InsTempScatterRHD][GetRes] threadNum is 0, maxChannelsPerRank_[%u].", maxChannelsPerRank_),
        HCCL_E_INTERNAL);
    resourceRequest.slaveThreadNum = threadNum - 1;
    resourceRequest.notifyNumPerThread.assign(resourceRequest.slaveThreadNum, 1);
    resourceRequest.notifyNumOnMainThread = threadNum - 1;
    return HCCL_SUCCESS;
}

u64 InsTempScatterRHD::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    return templateRankSize_;
}

HcclResult InsTempScatterRHD::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    u32 rootAlgRank = 0;
    CHK_RET(GetAlgRank(root_, subCommRanks_[0], rootAlgRank));
    enableRemoteMemAccess_ = tempAlgParams.enableRemoteMemAccess;
    threadNum_ = GetThreadNum();
    processSize_ = tempAlgParams.sliceSize;
    count_ = tempAlgParams.count;
    dataType_ = param.DataDes.dataType;

    // 防御校验：非法入参报 HCCL_E_NOT_SUPPORT
    CHK_PRT_RET(
        !RhdScatterParamValid(templateRankSize_, rootAlgRank),
        HCCL_ERROR(
            "[InsTempScatterRHD][KernelRun] invalid params: rankSize[%u] root_[%u] rootAlgRank[%u].", templateRankSize_,
            root_, rootAlgRank),
        HCCL_E_NOT_SUPPORT);
    // 防御校验：非法/保留 dataType 的尺寸表值为 0，下游除法（PreCopy/RunRHD/PostCopy）将除零，
    // 单点前置校验覆盖全部
    CHK_PRT_RET(
        DATATYPE_SIZE_TABLE[dataType_] == 0,
        HCCL_ERROR("[InsTempScatterRHD][KernelRun] dataType[%u] size is 0, invalid.", static_cast<u32>(dataType_)),
        HCCL_E_PARA);
    // 防御校验：tailSize 须为类型整数倍（0 视为无尾；可大于 sliceSize，末位吸收余数）
    const u32 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];
    CHK_PRT_RET(
        !RhdTailSizeValid(tempAlgParams.tailSize, dataTypeSize),
        HCCL_ERROR("[InsTempScatterRHD][KernelRun] invalid tailSize[%llu].", tempAlgParams.tailSize), HCCL_E_PARA);
    // 对称内存/图模式仅支持 2^N（σ=恒等，unit=rank 自然布局一致）；非 2^N 用户 buffer 无 σ 重排语义
    const bool isPowerOfTwo = (templateRankSize_ & (templateRankSize_ - 1)) == 0;
    CHK_PRT_RET(
        enableRemoteMemAccess_ && !isPowerOfTwo,
        HCCL_ERROR(
            "[InsTempScatterRHD][KernelRun] remoteMemAccess only supports power-of-two rankSize[%u].",
            templateRankSize_),
        HCCL_E_NOT_SUPPORT);

    bool isPcieProtocol = IsPcieProtocol(templateResource.channels); // 判断是否存在pcie链路
    isDmaRead_ = isPcieProtocol;                                     // 是否使用Read模式
    HCCL_DEBUG("[InsTempScatterRHD] Use Dma Read[%d]", isDmaRead_);

    HCCL_INFO(
        "[InsTempScatterRHD] threadNum_ = [%u], threads size = [%zu]", threadNum_, templateResource.threads.size());
    HCCL_INFO("[InsTempScatterRHD] Run Start");
    CHK_PRT_RET(
        templateResource.threads.empty(), HCCL_ERROR("[InsTempScatterRHD][KernelRun] threads is empty"),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        threadNum_ > templateResource.threads.size(),
        HCCL_ERROR("[InsTempScatterRHD] Rank [%u], requiredThread Error.", myRank_), HcclResult::HCCL_E_INTERNAL);
    CHK_PTR_NULL(tempAlgParams.buffInfo.hcclBuff.addr);
    if (u32(myRank_) == root_ && tempAlgParams.buffInfo.inBuffType != BufferType::HCCL_BUFFER) {
        CHK_PTR_NULL(tempAlgParams.buffInfo.inputPtr);
    }
    CHK_PTR_NULL(tempAlgParams.buffInfo.outputPtr);
    CHK_RET(PreCopy(tempAlgParams, templateResource.threads));
    CHK_RET(RearrangeToSigma(param, tempAlgParams, templateResource.threads));
    if (threadNum_ > 1) {
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
        GetNotifyIdxMainToSub(notifyIdxMainToSub_);
        // sub→main 表提前填充（幂等：clear+定值重填）——RunRHD 的多通道步间屏障需复用；
        // 尾部 PostSync 处的再次填充无害
        GetNotifyIdxSubToMain(notifyIdxSubToMain_);
        CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxMainToSub_));
    }
    CHK_RET(RunRHD(templateResource.channels, templateResource.threads, tempAlgParams));
    if (threadNum_ > 1) {
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + threadNum_);
        GetNotifyIdxSubToMain(notifyIdxSubToMain_);
        CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain_));
    }
    // 融合直通（fusedWithNextAgPhase，载体 localCopyFlag bit1）：跳过 PostCopy——代表的
    // σ 双份布局留在 ccl 里给相邻 AG 续跑；不跳则被合并方读到未写入的 ccl（脏数据）
    if (!RhdFusedWithNextAg(tempAlgParams)) {
        CHK_RET(PostCopy(tempAlgParams, templateResource.threads));
    }
    HCCL_INFO("[InsTempScatterRHD] Run End");
    return HcclResult::HCCL_SUCCESS;
}

HcclResult
InsTempScatterRHD::PreCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads) const
{
    if (u32(myRank_) != root_ || tempAlgParams.buffInfo.inBuffType == BufferType::HCCL_BUFFER
        || enableRemoteMemAccess_) {
        HCCL_INFO("[InsTempScatterRHD][Precopy] skip precopy, myRank = %u, root = %u", myRank_, root_);
        return HCCL_SUCCESS;
    }

    u64 curSliceSize = 0;
    u64 curCount = 0;
    const u32 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];

    for (u32 r = 0; r < tempAlgParams.repeatNum; r++) {
        for (u32 algRank = 0; algRank < templateRankSize_; algRank++) {
            u64 srcOffset = r * tempAlgParams.inputRepeatStride + tempAlgParams.inputSliceStride * algRank
                            + tempAlgParams.buffInfo.inBuffBaseOff;
            // 切片落位 σ 布局（RhdUnitStartOfRank；2^N 退化为自然偏移 algRank·sliceSize，与 NHR 一致）
            u64 dstOffset = r * templateRankSize_ * tempAlgParams.sliceSize + tempAlgParams.buffInfo.hcclBuffBaseOff
                            + RhdUnitStartOfRank(templateRankSize_, algRank) * tempAlgParams.sliceSize;

            curSliceSize = tempAlgParams.tailSize != 0 && algRank == templateRankSize_ - 1 ? tempAlgParams.tailSize :
                                                                                             processSize_;
            curCount = curSliceSize / dataTypeSize;
            DataSlice srcSlice = DataSlice(tempAlgParams.buffInfo.inputPtr, srcOffset, curSliceSize, curCount);
            DataSlice dstSlice = DataSlice(tempAlgParams.buffInfo.hcclBuff.addr, dstOffset, curSliceSize, curCount);
            CHK_RET(static_cast<HcclResult>(LocalCopy(threads.at(0), srcSlice, dstSlice)));
        }
    }

    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempScatterRHD::RearrangeToSigma(
    const OpParam& param, const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads) const
{
    // 多级流：上游按自然布局写 ccl（块内 algRank j 在 j·sliceSize），RHD 交换区段连续性要求 σ
    // 布局。仅交换 root（唯一持有数据方）需要置换；2^N 时 σ=恒等，与 NHR 同构零开销。
    const bool isPowerOfTwo = (templateRankSize_ & (templateRankSize_ - 1)) == 0;
    if (isPowerOfTwo || count_ == 0 || u32(myRank_) != root_
        || tempAlgParams.buffInfo.inBuffType != BufferType::HCCL_BUFFER) {
        return HCCL_SUCCESS;
    }

    if (tempAlgParams.sliceSize == 0) {
        return HCCL_SUCCESS;
    }
    const u32 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];
    const u64 sliceCount = dataTypeSize == 0 ? 0 : tempAlgParams.sliceSize / dataTypeSize;
    void* scratchPtr = nullptr;
    if (rearrangeScratchPtr_ != nullptr) {
        CHK_PRT_RET(
            rearrangeScratchSize_ < tempAlgParams.sliceSize,
            HCCL_ERROR(
                "[InsTempScatterRHD][RearrangeToSigma] scratch size[%llu] is smaller than slice size[%llu].",
                rearrangeScratchSize_, tempAlgParams.sliceSize),
            HcclResult::HCCL_E_PARA);
        scratchPtr = rearrangeScratchPtr_;
    } else {
        // 兼容回退（独立 Scatter 等未提供显式 scratch 的调用方）：借本 rank 接收缓冲尾段。
        // Broadcast 原地多 loop 时该尾段可能属于后续 loop 尚未处理的输入，因此 Broadcast
        // executor 必须通过 SetRearrangeScratch 传入当前 loop 内会被完整重写的区域。
        CHK_PTR_NULL(param.outputPtr);
        const u64 perRankTotalBytes = static_cast<u64>(param.DataDes.count) * dataTypeSize;
        const u64 tmpOffset
            = perRankTotalBytes > tempAlgParams.sliceSize ? perRankTotalBytes - tempAlgParams.sliceSize : 0;
        scratchPtr = static_cast<u8*>(param.outputPtr) + tmpOffset;
    }
    DataSlice tmpSlice = DataSlice(scratchPtr, 0, tempAlgParams.sliceSize, sliceCount);
    for (u32 r = 0; r < tempAlgParams.repeatNum; r++) {
        // done 逐 block 重置：r=0 的环发现会把全部位置标记，带入 r≥1 会使后续 block 一次拷贝
        // 都不做、保持自然布局，RHD 按 σ 区段搬运 → 静默数据错位
        std::vector<bool> done(templateRankSize_, false);
        const u64 blockBase = tempAlgParams.buffInfo.hcclBuffBaseOff + r * templateRankSize_ * processSize_;
        for (u32 j = 0; j < templateRankSize_; j++) {
            if (done[j]) {
                continue;
            }
            // σ 环分解：c_0=j → c_1=σ(j) → … → c_0；目标 new[c_{k+1}] = old[c_k]
            std::vector<u32> cyc;
            u32 cur = j;
            while (!done[cur]) {
                done[cur] = true;
                cyc.push_back(cur);
                cur = RhdUnitStartOfRank(templateRankSize_, cur);
            }
            if (cyc.size() < 2) {
                continue; // 不动点
            }
            DataSlice lastSlice = DataSlice(
                tempAlgParams.buffInfo.hcclBuff.addr, blockBase + cyc.back() * processSize_, processSize_, sliceCount);
            DataSlice firstSlice = DataSlice(
                tempAlgParams.buffInfo.hcclBuff.addr, blockBase + cyc.front() * processSize_, processSize_, sliceCount);
            // 暂存 old[c_last]（其归宿是 c_0，但反向移位会先覆盖它）
            CHK_RET(static_cast<HcclResult>(LocalCopy(threads.at(0), lastSlice, tmpSlice)));
            // 反向移位：c_k ← c_{k-1}（k = m-1..1，读侧恒为未被覆盖的原始数据）
            for (u32 k = cyc.size() - 1; k >= 1; k--) {
                DataSlice srcSlice = DataSlice(
                    tempAlgParams.buffInfo.hcclBuff.addr, blockBase + cyc[k - 1] * processSize_, processSize_,
                    sliceCount);
                DataSlice dstSlice = DataSlice(
                    tempAlgParams.buffInfo.hcclBuff.addr, blockBase + cyc[k] * processSize_, processSize_, sliceCount);
                CHK_RET(static_cast<HcclResult>(LocalCopy(threads.at(0), srcSlice, dstSlice)));
            }
            // c_0 ← 暂存（old[c_last]）
            CHK_RET(static_cast<HcclResult>(LocalCopy(threads.at(0), tmpSlice, firstSlice)));
        }
    }
    // 排空舞步（先例 ins_temp_reduce_scatter_mesh_1D_intra.cc）：保证暂存生命周期内的
    // SDMA 全部完成后才离开本函数（暂存为局部对象，未排空即返回会是悬垂读）
    if (HcommBatchModeEnd(param.algTag) != HCCL_SUCCESS) {
        HCCL_ERROR("[InsTempScatterRHD][RearrangeToSigma] failed set eager mode, tag is %s.", param.algTag);
        return HCCL_E_INTERNAL;
    }
    // eager 窗口内的失败路径统一走单出口，HcommBatchModeStart 无条件恢复（对齐同 PR DPU 侧
    // 同名函数的修复口径）——否则 algTag 停留在 eager 模式，后续同 tag 算子的 batch 语义被破坏
    HcclResult eagerRet = HCCL_SUCCESS;
    do {
        if (HcommThreadSynchronize(threads.at(0)) != 0) {
            HCCL_ERROR("[InsTempScatterRHD][RearrangeToSigma] HcommThreadSynchronize failed");
            eagerRet = HCCL_E_INTERNAL;
            break;
        }
    } while (false);
    if (HcommBatchModeStart(param.algTag) != HCCL_SUCCESS) {
        HCCL_ERROR("[InsTempScatterRHD][RearrangeToSigma] failed set batch mode, tag is %s.", param.algTag);
        return HCCL_E_INTERNAL;
    }
    CHK_RET(eagerRet);
    HCCL_INFO(
        "[InsTempScatterRHD][RearrangeToSigma] rankSize[%u] repeats[%llu] natural layout rearranged to sigma.",
        templateRankSize_, tempAlgParams.repeatNum);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult
InsTempScatterRHD::PostCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads) const
{
    u32 myAlgRank;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    const u32 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];
    u64 curSliceSize
        = tempAlgParams.tailSize != 0 && myAlgRank == templateRankSize_ - 1 ? tempAlgParams.tailSize : processSize_;
    u64 curCount = curSliceSize / dataTypeSize;
    // 自身份额 unit（σ 布局；2^N 退化为 myAlgRank·sliceSize 与 NHR 一致）；输出侧恒为自然布局
    const u32 ownUnit = RhdUnitStartOfRank(templateRankSize_, myAlgRank);
    for (u32 r = 0; r < tempAlgParams.repeatNum; r++) {
        u64 srcOffset = r * templateRankSize_ * tempAlgParams.sliceSize + tempAlgParams.buffInfo.hcclBuffBaseOff
                        + ownUnit * tempAlgParams.sliceSize;
        u64 dstOffset = tempAlgParams.buffInfo.outBuffBaseOff + myAlgRank * tempAlgParams.outputSliceStride
                        + r * tempAlgParams.sliceSize;
        DataSlice srcSlice = DataSlice(tempAlgParams.buffInfo.hcclBuff.addr, srcOffset, curSliceSize, curCount);
        DataSlice dstSlice = DataSlice(tempAlgParams.buffInfo.outputPtr, dstOffset, curSliceSize, curCount);
        if ((tempAlgParams.buffInfo.outBuffType == BufferType::HCCL_BUFFER && srcOffset == dstOffset)
            || enableRemoteMemAccess_) {
            continue;
        }
        CHK_RET(static_cast<HcclResult>(LocalCopy(threads.at(0), srcSlice, dstSlice)));
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempScatterRHD::RunRHD(
    const std::map<u32, std::vector<ChannelInfo>>& channels, const std::vector<ThreadHandle>& threads,
    const TemplateDataParams& tempAlgParams)
{
    u32 myAlgRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], myAlgRank));
    u32 rootAlgRank = 0;
    CHK_RET(GetAlgRank(root_, subCommRanks_[0], rootAlgRank));
    std::vector<RhdScatterStep> steps;
    CHK_RET(GenRhdScatterSteps(templateRankSize_, rootAlgRank, myAlgRank, steps, RhdFusedWithNextAg(tempAlgParams)));
    // 没有步骤：本层只有一个 rank，不需要通信
    if (steps.empty()) {
        HCCL_INFO("[InsTempScatterRHD][RunRHD] no step, skip. rankSize[%u]", templateRankSize_);
        return HCCL_SUCCESS;
    }
    // 有步骤却没有建链：无法传输，显式报错
    CHK_PRT_RET(
        channels.empty(), HCCL_ERROR("[InsTempScatterRHD][RunRHD] steps[%zu] but channels is empty.", steps.size()),
        HCCL_E_INTERNAL);
    const u32 dataTypeSize = DATATYPE_SIZE_TABLE[dataType_];
    HCCL_INFO(
        "[InsTempScatterRHD][RunRHD] rootAlgRank[%u] myAlgRank[%u] rankSize[%u] steps[%zu]", rootAlgRank, myAlgRank,
        templateRankSize_, steps.size());
    // 多线程步间屏障：递归折半的步间数据依赖会跨线程——比例切分边界随步长减半错位
    // （2 通道时 ch1 的 k+1 步发送恰读 ch0 的 k 步接收区段），每通道独立 SDMA 队列无跨线程
    // 序，不同步会读到未落地数据静默错发。逐步 PostSync+PreSync 对构成全屏障（队列 notify
    // 原语）；单线程时线程内 FIFO 已保证序，零开销跳过。
    std::vector<ThreadHandle> subThreads;
    if (maxChannelsPerRank_ > 1) {
        CHK_PRT_RET(
            threads.size() < threadNum_,
            HCCL_ERROR(
                "[InsTempScatterRHD][RunRHD] threads size[%zu] < threadNum[%u], step barrier cannot be set up.",
                threads.size(), threadNum_),
            HCCL_E_INTERNAL);
        subThreads.assign(threads.begin() + 1, threads.begin() + threadNum_);
    }
    for (const auto& step : steps) {
        // 合并段字节区间：尾块经 tempAlgParams.tailSize（== sliceSize 时为均匀退化，当前编排层
        // 恒为此值）；尾 algRank 的 σ 槽位恒为末槽（RhdUnitStartOfRankImpl 对 rankSize-1 恒返回
        // 自身，且被合并方永不处于末位——POST 步不携带尾块），tailUnit 取末槽与 σ 布局自洽
        const RhdSegBytes seg = RhdSegToBytesUniform(
            step.segStartUnit, step.segEndUnit, processSize_, tempAlgParams.tailSize, templateRankSize_ - 1);
        // 零字节区段跳过（与 DPU 版同契约）：编排侧 loopTimes=0 已挡 count==0，本守卫为对称
        // 防御——防以空切分结果进入传输循环（0 字节任务或空 vector 越界）
        if (seg.len == 0) {
            HCCL_INFO(
                "[InsTempScatterRHD][RunRHD] segment[%u,%u) covers 0 byte, skip step[%u] phase[%u].", step.segStartUnit,
                step.segEndUnit, step.step, static_cast<u32>(step.phase));
            continue;
        }
        // 提交通道数按本步对端的链路确定：同一条链路两端物理通道数相同，两端各自算出的上界
        // 才一致，逐通道的握手才能配对。RHD 的建链对端集合逐 rank 不同，互相连接的两个 rank
        // 的"全部对端通道数最小值"可以不等，不能用它做上界。
        const u32 peerRank = subCommRanks_[0].at(step.peerAlgRank);
        auto peerIt = channels.find(peerRank);
        CHK_PRT_RET(
            peerIt == channels.end() || peerIt->second.empty(),
            HCCL_ERROR("[InsTempScatterRHD][RunRHD] remoteRank[%u] not found in channels", peerRank), HCCL_E_INTERNAL);
        // 对端有几条通道就在几条通道上提交，不做截断。对端通道数多于 threadNum_ 时，线程分配与建链结果
        // 不一致（多出的通道没有线程可用，也不参加步间同步），报错而不是少提交几条
        const u32 channelNum = static_cast<u32>(peerIt->second.size());
        CHK_PRT_RET(
            channelNum > threadNum_,
            HCCL_ERROR(
                "[InsTempScatterRHD][RunRHD] remoteRank[%u] channelNum[%u] exceeds threadNum[%u], channels and threads "
                "are inconsistent.",
                peerRank, channelNum, threadNum_),
            HCCL_E_INTERNAL);
        std::vector<u64> elemCountOut;
        std::vector<u64> sizeOut;
        std::vector<u64> elemOffset;
        CHK_RET(CalcDataSplitByPortGroupCommon(
            seg.len / dataTypeSize, dataTypeSize, peerIt->second, elemCountOut, sizeOut, elemOffset, channelNum,
            "ScatterRHD/Send"));
        HCCL_INFO(
            "[RHD-Scatter] step=%u phase=%u peer=%u seg=[%u,%u) bytes=[%llu,%llu) channels=%u", step.step,
            static_cast<u32>(step.phase), step.peerAlgRank, step.segStartUnit, step.segEndUnit, seg.offset, seg.len,
            channelNum);
        // 每步每通道一次提交：全部 repeat 的子段聚合进同一个 SlicesList
        for (u32 channelIdx = 0; channelIdx < channelNum; channelIdx++) {
            CHK_RET(ScatterStepAggregated(
                step, channels, threads, tempAlgParams, seg,
                RhdChannelSplit{&elemCountOut, &sizeOut, &elemOffset, channelIdx}));
        }
        // 步间全屏障：本步全部通道收发落地（RecvWrite 完成=数据已在本地 ccl）后，任一
        // 线程才进入下一步提交——封死跨线程读未落地的竞态窗口（单线程零开销跳过）
        if (maxChannelsPerRank_ > 1) {
            CHK_RET(PostSyncInterThreads(threads[0], subThreads, notifyIdxSubToMain_));
            CHK_RET(PreSyncInterThreads(threads[0], subThreads, notifyIdxMainToSub_));
        }
    }
    return HcclResult::HCCL_SUCCESS;
}

// 单步单通道聚合传输：把当前步骤的全部 repeat 子段聚合进一个 SlicesList 一次提交（对齐 NHR BatchSR 的批量模式）
HcclResult InsTempScatterRHD::ScatterStepAggregated(
    const RhdScatterStep& step, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const std::vector<ThreadHandle>& threads, const TemplateDataParams& tempAlgParams, const RhdSegBytes& seg,
    const RhdChannelSplit& split) const
{
    const u32 channelIdx = split.channelIdx;
    const std::vector<u64>& elemCountOut = *split.elemCountOut;
    const std::vector<u64>& sizeOut = *split.sizeOut;
    const std::vector<u64>& elemOffset = *split.elemOffset;
    const u32 peerRank = subCommRanks_[0].at(step.peerAlgRank);
    auto peerIt = channels.find(peerRank);
    CHK_PRT_RET(
        peerIt == channels.end() || peerIt->second.empty(),
        HCCL_ERROR("[InsTempScatterRHD][ScatterStepAggregated] remoteRank[%u] not found in channels", peerRank),
        HCCL_E_INTERNAL);
    // 逐对端 bounds：channelIdx 的上界由 RunRHD 按本对端链路确定，这里显式校验，
    // 把 vector::operator[] 的静默越界变为可诊断的 HCCL_E_INTERNAL
    // （threads.at 同步越界会 throw，此处统一失败模式）。
    CHK_PRT_RET(
        channelIdx >= peerIt->second.size(),
        HCCL_ERROR(
            "[InsTempScatterRHD][ScatterStepAggregated] remoteRank[%u] channelIdx[%u] exceeds channel num[%zu]",
            peerRank, channelIdx, peerIt->second.size()),
        HCCL_E_INTERNAL);
    const ChannelInfo& link = peerIt->second[channelIdx];
    // 按分支校验实际使用的远端指针（图模式的 remoteOutputGraphMode.addr 与 ccl 的填充条件不同）
    void* remoteBuff = nullptr;
    if (!enableRemoteMemAccess_) {
        CHK_PTR_NULL(link.remoteCclMem.addr);
        remoteBuff = link.remoteCclMem.addr;
    } else {
        CHK_PTR_NULL(link.remoteOutputGraphMode.addr);
        remoteBuff = link.remoteOutputGraphMode.addr;
    }
    // 切分表尺寸防线：RunRHD 按本步对端生成的切分表长度为 channelNum，正常执行路径下 channelIdx 必然在表内；
    // 本守卫防止其他调用路径传入超出切分表的 channelIdx 时静默越界
    CHK_PRT_RET(
        channelIdx >= elemOffset.size(),
        HCCL_ERROR(
            "[InsTempScatterRHD][ScatterStepAggregated] remoteRank[%u] channelIdx[%u] exceeds split table size[%zu]",
            peerRank, channelIdx, elemOffset.size()),
        HCCL_E_INTERNAL);
    void* localBuff
        = (!enableRemoteMemAccess_) ? tempAlgParams.buffInfo.hcclBuff.addr : tempAlgParams.buffInfo.outputPtr;

    // 聚合全部 repeat 到一个 SlicesList：每 repeat 一条连续子段（端口组比例切分的第 channelIdx 子段），
    // 由一次 SendBatchWrite/RecvWrite 提交
    const u64 partialOffset = elemOffset.at(channelIdx);
    const u64 partialSize = sizeOut.at(channelIdx);
    const u64 partialCount = elemCountOut.at(channelIdx);
    std::vector<DataSlice> srcVec;
    std::vector<DataSlice> dstVec;
    srcVec.reserve(tempAlgParams.repeatNum);
    dstVec.reserve(tempAlgParams.repeatNum);
    for (u32 repeat = 0; repeat < tempAlgParams.repeatNum; repeat++) {
        u64 srcDstOffset = 0;
        if (!enableRemoteMemAccess_) {
            srcDstOffset = repeat * templateRankSize_ * tempAlgParams.sliceSize + tempAlgParams.buffInfo.hcclBuffBaseOff
                           + seg.offset + partialOffset;
        } else {
            // 图模式直写（KernelRun 已守卫非 2^N 拒绝）：unit=rank 恒等，按 outputSliceStride 定位
            srcDstOffset = tempAlgParams.buffInfo.outBuffBaseOff + step.segStartUnit * tempAlgParams.outputSliceStride
                           + repeat * tempAlgParams.sliceSize + partialOffset;
        }
        DataSlice localSlice = DataSlice(localBuff, srcDstOffset, partialSize, partialCount);
        DataSlice remoteSlice = DataSlice(remoteBuff, srcDstOffset, partialSize, partialCount);
        if (step.isSend) {
            srcVec.push_back(localSlice);
            dstVec.push_back(remoteSlice);
        } else {
            srcVec.push_back(remoteSlice);
            dstVec.push_back(localSlice);
        }
    }
    SlicesList slicesList(std::move(srcVec), std::move(dstVec));
    DataInfo dataInfo(link, slicesList);
    if (step.isSend) {
        if (isDmaRead_) {
            CHK_PRT_RET(
                static_cast<HcclResult>(SendRead(dataInfo, threads.at(channelIdx))),
                HCCL_ERROR(
                    "[InsTempScatterRHD][ScatterStepAggregated] step[%u] channelIdx[%u] SendRead failed", step.step,
                    channelIdx),
                HcclResult::HCCL_E_INTERNAL);
        } else {
            CHK_PRT_RET(
                static_cast<HcclResult>(SendBatchWrite(dataInfo, threads.at(channelIdx))),
                HCCL_ERROR(
                    "[InsTempScatterRHD][ScatterStepAggregated] step[%u] channelIdx[%u] SendWrite failed", step.step,
                    channelIdx),
                HcclResult::HCCL_E_INTERNAL);
        }
    } else {
        // 接收步：rx 与 tx 同段同偏移（同构布局），RecvWrite 按既有 NHR 模式做计数与同步
        if (isDmaRead_) {
            CHK_PRT_RET(
                static_cast<HcclResult>(RecvRead(dataInfo, threads.at(channelIdx))),
                HCCL_ERROR(
                    "[InsTempScatterRHD][ScatterStepAggregated] step[%u] channelIdx[%u] RecvRead failed", step.step,
                    channelIdx),
                HcclResult::HCCL_E_INTERNAL);
        } else {
            CHK_PRT_RET(
                static_cast<HcclResult>(RecvWrite(dataInfo, threads.at(channelIdx))),
                HCCL_ERROR(
                    "[InsTempScatterRHD][ScatterStepAggregated] step[%u] channelIdx[%u] RecvWrite failed", step.step,
                    channelIdx),
                HcclResult::HCCL_E_INTERNAL);
        }
    }
    return HCCL_SUCCESS;
}

void InsTempScatterRHD::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub)
{
    notifyIdxMainToSub.clear();
    u32 threadNum = GetThreadNum();
    u32 slaveThreadNum = threadNum - 1;
    for (u32 slaveThreadIdx = 0; slaveThreadIdx < slaveThreadNum; slaveThreadIdx++) {
        notifyIdxMainToSub.push_back(0);
    }
}

void InsTempScatterRHD::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain)
{
    notifyIdxSubToMain.clear();
    u32 threadNum = GetThreadNum();
    u32 notifyNum = threadNum - 1;
    for (u32 notifyIdx = 0; notifyIdx < notifyNum; notifyIdx++) {
        notifyIdxSubToMain.push_back(notifyIdx);
    }
}
} // namespace ops_hccl

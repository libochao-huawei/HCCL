/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_dpu_alltoall_mesh_nda.h"

#include <algorithm>
#include <bitset>
#include <set>
#include "alg_v2_template_register.h"
#include "alg_data_trans_wrapper.h"
#include "hcomm_primitives.h"
#include "channel.h"
#include "exec_timeout_manager.h"

namespace ops_hccl {

namespace {
    constexpr u32 ROCE_LANE_COUNT = 2;

    u32 RoceLaneIndex(u32 localRank, u32 peerRank) { return (localRank ^ peerRank) % ROCE_LANE_COUNT; }

    HcclResult AppendCopy(
        const ThreadHandle& thread, const DataSlice& source, const DataSlice& destination, DataSlice& pendingSource,
        DataSlice& pendingDestination)
    {
        if (pendingSource.size_ != 0 && IsContinuousSlice(source, pendingSource)
            && IsContinuousSlice(destination, pendingDestination) && source.size_ <= UB_MAX_DATA_SIZE
            && pendingSource.size_ <= UB_MAX_DATA_SIZE - source.size_) {
            pendingSource.size_ += source.size_;
            pendingSource.count_ += source.count_;
            pendingDestination.size_ += destination.size_;
            pendingDestination.count_ += destination.count_;
            return HCCL_SUCCESS;
        }
        if (pendingSource.size_ != 0) {
            CHK_RET(LocalCopy(thread, pendingSource, pendingDestination));
        }
        pendingSource = source;
        pendingDestination = destination;
        return HCCL_SUCCESS;
    }
} // namespace

InsTempDpuAlltoAllMeshNda::InsTempDpuAlltoAllMeshNda() {}
InsTempDpuAlltoAllMeshNda::InsTempDpuAlltoAllMeshNda(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{}

InsTempDpuAlltoAllMeshNda::~InsTempDpuAlltoAllMeshNda() {}

u32 InsTempDpuAlltoAllMeshNda::GetIntraRankNumFromPhysicalLevels(const TopoInfoWithNetLayerDetails* topoInfo)
{
    u32 intraRankNum = 0;
    s32 hostIdx = -1;
    for (size_t i = 0; i < topoInfo->physicalLevels.size(); i++) {
        if (topoInfo->physicalLevels[i].locType == EndpointLocType::ENDPOINT_LOC_TYPE_HOST) {
            hostIdx = static_cast<s32>(i);
            break;
        }
    }
    if (hostIdx < 0) {
        HCCL_ERROR("[InsTempDpuAlltoAllMeshNda] no HOST level found in physicalLevels.");
        return 0;
    }
    s32 idx = hostIdx - 1;
    while (idx >= 0 && !topoInfo->physicalLevels[idx].hasTopoInst) {
        idx--;
    }
    if (idx < 0) {
        HCCL_ERROR("[InsTempDpuAlltoAllMeshNda] no level with hasTopoInst=true below HOST level.");
        return 0;
    }
    for (auto size : topoInfo->physicalLevels[idx].instSizeListByLayer) {
        intraRankNum = std::max(intraRankNum, size);
    }
    return intraRankNum;
}

HcclResult InsTempDpuAlltoAllMeshNda::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    u32 threadNum = 0;
    std::vector<HcclChannelDesc> level0Channels;
    if (topoInfo->level0Topo != Level0Shape::MESH_1D_CLOS || topoInfo->level0PcieMix
        || topoInfo->deviceNumPerModule == 1) {
        CHK_RET(CalcChannelRequestMesh1D(comm, param, topoInfo, subCommRanks_, level0Channels));

        std::set<u32> deviceRemoteRanks;
        // 同一 remoteRank 可能有多条 channel，只按 rank 去重。
        for (const auto& channel : level0Channels) {
            if (channel.remoteRank == myRank_) {
                continue;
            }
            if (channel.remoteEndpoint.loc.locType == EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE) {
                deviceRemoteRanks.insert(channel.remoteRank);
            }
        }
        threadNum = static_cast<u32>(deviceRemoteRanks.size()) + 1U;
    } else {
        u32 intraRankNum = GetIntraRankNumFromPhysicalLevels(topoInfo);
        // intraRankNum 含本端，主 thread 不再承担 DEVICE 对端收发，故线程数与模块内 rank 数一致。
        threadNum = (intraRankNum > 1) ? intraRankNum : 1;
        CHK_RET(CalcChannelRequestMesh1DWithPriorityTopo(
            comm, param, topoInfo, subCommRanks_, level0Channels, CommTopo::COMM_TOPO_1DMESH));
    }

    std::bitset<ROCE_LANE_COUNT> roceLanes;
    for (const auto& channel : level0Channels) {
        if (channel.remoteRank != myRank_ && channel.channelProtocol == COMM_PROTOCOL_ROCE) {
            roceLanes.set(RoceLaneIndex(myRank_, channel.remoteRank));
        }
    }
    if (roceLanes.all()) {
        ++threadNum;
    }
    // 计算从流以及Notify数量
    SetThreadNotifyRequest(threadNum, resourceRequest);

    resourceRequest.channels.push_back(level0Channels);
    HCCL_DEBUG(
        "[InsTempDpuAlltoAllMeshNda][CalcRes] myRank[%u], notifyNumOnMainThread[%u], slaveThreadNum[%u]", myRank_,
        resourceRequest.notifyNumOnMainThread, resourceRequest.slaveThreadNum);
    return HCCL_SUCCESS;
}

u64 InsTempDpuAlltoAllMeshNda::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    // hcclbuf切分为CCL_IN和CCL_OUT,每部分切分为ranksize块hcclbuffBlockMem
    const u64 scratchMultiple = templateRankSize_ == 1 ? 0 : CCLBUF_SPLIT_PARTS * templateRankSize_;
    HCCL_INFO("[InsTempDpuAlltoAllMeshNda] scratchMultiple[%llu]", scratchMultiple);
    return scratchMultiple;
}

HcclResult InsTempDpuAlltoAllMeshNda::ConfigureMeshThreads(const OpParam& param, const TemplateResource& resources)
{
    u32 ubPeerCount = 0;
    std::bitset<ROCE_LANE_COUNT> roceLanes;
    for (const auto& [peerRank, channels] : resources.channels) {
        if (peerRank == myRank_ || channels.empty()) {
            continue;
        }
        if (channels.front().protocol == COMM_PROTOCOL_ROCE) {
            roceLanes.set(RoceLaneIndex(myRank_, peerRank));
        } else {
            ++ubPeerCount;
        }
    }
    const u32 mainAndUbThreads = 1 + ubPeerCount;
    const auto& available = resources.threads;
    CHK_PRT_RET(
        available.size() < mainAndUbThreads, HCCL_ERROR("[InsTempDpuAlltoAllMeshNda] insufficient UB threads"),
        HCCL_E_INTERNAL);
    const auto* counts = static_cast<const u64*>(param.all2AllVDataDes.sendCounts);
    const bool singleRoundFixed = param.opType == HcclCMDType::HCCL_CMD_ALLTOALL && counts != nullptr
                                  && dataTypeSize_ != 0 && counts[0] <= hcclbuffBlockMemSize_ / dataTypeSize_;
    useSecondRoceThread_
        = !param.supportSymmetricMemory && !singleRoundFixed && roceLanes.all() && available.size() > mainAndUbThreads;
    threads_.assign(available.begin(), available.begin() + mainAndUbThreads);
    if (useSecondRoceThread_) {
        threads_.push_back(available.back());
    }
    threadNum_ = threads_.size();
    return HCCL_SUCCESS;
}

HcclResult InsTempDpuAlltoAllMeshNda::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    // HCCL_BUF均分为CCL_IN和CCL_OUT两部分
    halfMaxTmpMemSize_ = tempAlgParams.buffInfo.hcclBuff.size / CCLBUF_SPLIT_PARTS;
    hcclbuffBlockMemSize_ = tempAlgParams.inputSliceStride;
    dataType_ = param.all2AllVDataDes.sendType;
    dataTypeSize_ = HCCL_SIZE_TABLE[dataType_];

    CHK_PRT_RET(
        subCommRanks_.empty(), HCCL_ERROR("[InsTempDpuAlltoAllMeshNda] [KernelRun] subCommRanks is empty"),
        HCCL_E_PARA);
    CHK_PRT_RET(
        subCommRanks_[0].empty(), HCCL_ERROR("[InsTempDpuAlltoAllMeshNda] [KernelRun] subCommRanks[0] is empty"),
        HCCL_E_PARA);

    CHK_PRT_RET(
        param.supportSymmetricMemory && templateRankSize_ > 1 && dataTypeSize_ != 0
            && tempAlgParams.count > hcclbuffBlockMemSize_ / dataTypeSize_,
        HCCL_ERROR("[InsTempDpuAlltoAllMeshNda] symmetric transfer exceeds the per-peer CCL slot"), HCCL_E_PARA);

    CHK_RET(ConfigureMeshThreads(param, templateResource));
    const ThreadHandle mainThread = threads_.front();
    const auto& commRanks = subCommRanks_.front();
    CHK_RET(LocalCopyforMyRank(commRanks, tempAlgParams, threads_));
    const auto ubEnd = useSecondRoceThread_ ? threads_.end() - 1 : threads_.end();
    std::vector<ThreadHandle> subThreads(threads_.begin() + 1, ubEnd);
    if (!subThreads.empty()) {
        GetNotifyIdxMainToSub(notifyIdxMainToSub_);
        notifyIdxMainToSub_.resize(subThreads.size());
        CHK_RET(PreSyncInterThreads(mainThread, subThreads, notifyIdxMainToSub_));
    }

    CHK_RET(PreCopyDataToCclInBuf(commRanks, tempAlgParams, templateResource.channels, threads_));
    if (useSecondRoceThread_) {
        CHK_RET(PreSyncInterThreads(mainThread, {threads_.back()}, {0}));
        subThreads.push_back(threads_.back());
    }

    CHK_RET(SendRecvData(param, commRanks, tempAlgParams, templateResource));

    if (!subThreads.empty()) {
        GetNotifyIdxSubToMain(notifyIdxSubToMain_);
        // 主流先等从流（含第二条 RoCE 流）完成本轮传输，再拷回数据并在下一轮复用 CCL 槽位。
        CHK_RET(PostSyncInterThreads(mainThread, subThreads, notifyIdxSubToMain_));
    }

    // 将接收到的数据从CCL_OUT拷贝recvBuf
    CHK_RET(PostCopyDataToRecvBuf(commRanks, tempAlgParams, templateResource.channels, threads_));

    return HCCL_SUCCESS;
}

HcclResult InsTempDpuAlltoAllMeshNda::LocalCopyforMyRank(
    const std::vector<u32>& commRanks, const TemplateDataParams& tempAlgParams, std::vector<ThreadHandle>& threads)
{
    (void)commRanks;
    u64 sendCount = tempAlgParams.sendCounts[myRank_];
    u64 recvCount = tempAlgParams.recvCounts[myRank_];
    u64 sendSliceSize = sendCount * dataTypeSize_;
    u64 recvSliceSize = recvCount * dataTypeSize_;
    u64 sendOffset = tempAlgParams.sdispls[myRank_] * dataTypeSize_;
    u64 recvOffset = tempAlgParams.rdispls[myRank_] * dataTypeSize_;
    // 将待myRank的切片直接从sendBuf拷贝到recvBuf上
    DataSlice srcSlice = DataSlice(tempAlgParams.buffInfo.inputPtr, sendOffset, sendSliceSize, sendCount);
    DataSlice dstSlice = DataSlice(tempAlgParams.buffInfo.outputPtr, recvOffset, recvSliceSize, recvCount);
    if (sendCount != 0) {
        CHK_RET(static_cast<HcclResult>(LocalCopy(threads[0], srcSlice, dstSlice)));
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempDpuAlltoAllMeshNda::PreCopyDataToCclInBuf(
    const std::vector<u32>& commRanks, const TemplateDataParams& tempAlgParams,
    const std::map<u32, std::vector<ChannelInfo>>& channels, std::vector<ThreadHandle>& threads)
{
    DataSlice pendingSource(nullptr, 0, 0, 0);
    DataSlice pendingDestination(nullptr, 0, 0, 0);
    for (u32 i = 0; i < commRanks.size(); i++) {
        u32 remoteRank = commRanks[i];
        u64 sendCount = tempAlgParams.sendCounts[remoteRank];
        if (remoteRank == myRank_ || sendCount == 0) {
            continue;
        }
        auto it = channels.find(remoteRank);
        CHK_PRT_RET(
            it == channels.end() || it->second.empty(),
            HCCL_ERROR("[InsTempDpuAlltoAllMeshNda][PreCopyDataToCclInBuf] no channel for remoteRank[%u]", remoteRank),
            HCCL_E_PARA);
        // 非 ROCE 链路直接由从流从输入内存写对端 CCL buffer，无需本端 CCL_IN 中转
        if (it->second[0].protocol != COMM_PROTOCOL_ROCE) {
            continue;
        }
        u64 sendSliceSize = sendCount * dataTypeSize_;
        u64 sendOffset = tempAlgParams.sdispls[remoteRank] * dataTypeSize_;
        DataSlice srcSlice = DataSlice(tempAlgParams.buffInfo.inputPtr, sendOffset, sendSliceSize, sendCount);
        // 将sendBuf上待发送数据，拷贝到HCCL_BUF的前半部分CCL_IN上
        DataSlice dstSlice = DataSlice(
            tempAlgParams.buffInfo.hcclBuff.addr,
            tempAlgParams.buffInfo.hcclBuffBaseOff + remoteRank * hcclbuffBlockMemSize_, sendSliceSize, sendCount);
        CHK_RET(AppendCopy(threads[0], srcSlice, dstSlice, pendingSource, pendingDestination));
    }
    if (pendingSource.size_ != 0) {
        CHK_RET(LocalCopy(threads[0], pendingSource, pendingDestination));
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempDpuAlltoAllMeshNda::SendRecvData(
    const OpParam& param, const std::vector<u32>& commRanks, const TemplateDataParams& tempAlgParams,
    const TemplateResource& templateResource)
{
    (void)param;
    // DEVICE 对端从 1 号 thread 开始分配，额外的 RoCE 流在末尾。
    u32 threadIdx = 1;
    std::vector<RocePeer> rocePeers;
    const ChannelInfo emptyChannel{};
    SendRecvInfo sendRecvInfo{{emptyChannel, emptyChannel}, {{{}, {}}, {{}, {}}}, dataType_};
    auto& txSrcSlices = sendRecvInfo.sendRecvSlices_.txSlicesList_.srcSlices_;
    auto& txDstSlices = sendRecvInfo.sendRecvSlices_.txSlicesList_.dstSlices_;
    auto& rxSrcSlices = sendRecvInfo.sendRecvSlices_.rxSlicesList_.srcSlices_;
    auto& rxDstSlices = sendRecvInfo.sendRecvSlices_.rxSlicesList_.dstSlices_;
    for (u32 remoteRank : commRanks) {
        if (remoteRank == myRank_) {
            continue;
        }

        auto it = templateResource.channels.find(remoteRank);
        CHK_PRT_RET(
            it == templateResource.channels.end() || it->second.empty(),
            HCCL_ERROR("[InsTempDpuAlltoAllMeshNda][SendRecvData] no channel for remoteRank[%u]", remoteRank),
            HCCL_E_PARA);
        const ChannelInfo& link = it->second[0];
        CHK_PRT_RET(
            link.locationType != EndpointLocType::ENDPOINT_LOC_TYPE_HOST
                && link.locationType != EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE,
            HCCL_ERROR(
                "[InsTempDpuAlltoAllMeshNda][SendRecvData] unsupported locationType for remoteRank[%u]", remoteRank),
            HCCL_E_NOT_SUPPORT);

        u64 sendCount = tempAlgParams.sendCounts[remoteRank];
        u64 recvCount = tempAlgParams.recvCounts[remoteRank];
        if (sendCount == 0 && recvCount == 0) {
            continue;
        }
        void* remoteCclBuffAddr = link.remoteCclMem.addr;
        CHK_PRT_RET(
            remoteCclBuffAddr == nullptr,
            HCCL_ERROR(
                "[InsTempDpuAlltoAllMeshNda][SendRecvData] null remote CCL buffer for remoteRank[%u]", remoteRank),
            HCCL_E_INTERNAL);

        if (link.protocol == COMM_PROTOCOL_ROCE) {
            const bool onSecondLane = useSecondRoceThread_ && RoceLaneIndex(myRank_, remoteRank) != 0;
            rocePeers.push_back({&link, onSecondLane ? threads_.back() : threads_[0]});
            continue;
        }

        sendRecvInfo.sendRecvChannels_.txChannel_ = link;
        sendRecvInfo.sendRecvChannels_.rxChannel_ = link;
        txSrcSlices.clear();
        txDstSlices.clear();
        rxSrcSlices.clear();
        rxDstSlices.clear();
        if (sendCount > 0) {
            u64 sendSliceSize = sendCount * dataTypeSize_;
            // 非 ROCE 链路（UB 直连对端）直接从输入内存写出，省去 CCL_IN 中转
            txSrcSlices.emplace_back(
                tempAlgParams.buffInfo.inputPtr, tempAlgParams.sdispls[remoteRank] * dataTypeSize_, sendSliceSize,
                sendCount);
            txDstSlices.emplace_back(
                remoteCclBuffAddr,
                tempAlgParams.buffInfo.hcclBuffBaseOff + halfMaxTmpMemSize_ + myRank_ * hcclbuffBlockMemSize_,
                sendSliceSize, sendCount);
        }
        if (recvCount > 0) {
            u64 recvSliceSize = recvCount * dataTypeSize_;
            // UB 写完成后，在该对端的从流上直接将 rxDstSlices 中的本地 CCL_OUT 切片拷到 output。
            rxSrcSlices.emplace_back(
                remoteCclBuffAddr, tempAlgParams.buffInfo.hcclBuffBaseOff + myRank_ * hcclbuffBlockMemSize_,
                recvSliceSize, recvCount);
            rxDstSlices.emplace_back(
                tempAlgParams.buffInfo.hcclBuff.addr,
                tempAlgParams.buffInfo.hcclBuffBaseOff + halfMaxTmpMemSize_ + remoteRank * hcclbuffBlockMemSize_,
                recvSliceSize, recvCount);
        }

        CHK_PRT_RET(
            threadIdx >= threadNum_,
            HCCL_ERROR(
                "[InsTempDpuAlltoAllMeshNda][SendRecvData] thread index[%u] exceeds thread count[%u]", threadIdx,
                threadNum_),
            HCCL_E_INTERNAL);
        if (sendCount > 0 && recvCount > 0) {
            CHK_RET(SendRecvWrite(sendRecvInfo, threads_[threadIdx]));
        } else if (sendCount > 0) {
            DataInfo sendDataInfo{link, {txSrcSlices, txDstSlices}, dataType_};
            CHK_RET(SendWrite(sendDataInfo, threads_[threadIdx]));
        } else {
            DataInfo recvDataInfo{link, {rxSrcSlices, rxDstSlices}, dataType_};
            CHK_RET(RecvWrite(recvDataInfo, threads_[threadIdx]));
        }
        if (recvCount > 0) {
            DataSlice dstSlice(
                tempAlgParams.buffInfo.outputPtr, tempAlgParams.rdispls[remoteRank] * dataTypeSize_,
                recvCount * dataTypeSize_, recvCount);
            CHK_RET(LocalCopy(threads_[threadIdx], rxDstSlices[0], dstSlice));
        }
        threadIdx++;
    }
    if (rocePeers.empty()) {
        return HCCL_SUCCESS;
    }

    std::sort(rocePeers.begin(), rocePeers.end(), [this](const RocePeer& left, const RocePeer& right) {
        return (myRank_ ^ left.channel->remoteRank) < (myRank_ ^ right.channel->remoteRank);
    });

    // NDA 直接在设备流上收发，不经过共享内存代理。主流顺序和从流前同步保证先预拷贝再发送。
    // NotifyWait 在设备流上等待，AICPU 可继续编排。跨 rank 的依赖由配对通知保证，无需对齐批次。
    // 沿用外层 kernel 的批量模式，HCOMM 按流满批下发，kernel 末尾的 HcommBatchModeEnd 提交余量。
    return SendRecvNdaMesh(rocePeers, tempAlgParams);
}

HcclResult
InsTempDpuAlltoAllMeshNda::SendRecvNdaMesh(const std::vector<RocePeer>& peers, const TemplateDataParams& data)
{
    const u32 timeout = ExecTimeoutManager::Instance().GetExecTimeout();
    const u64 remoteSlot = data.buffInfo.hcclBuffBaseOff + halfMaxTmpMemSize_ + myRank_ * hcclbuffBlockMemSize_;
    for (const auto& [channel, thread] : peers) {
        CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, channel->handle, NOTIFY_IDX_ACK)));
    }
    for (const auto& [channel, thread] : peers) {
        CHK_RET(
            static_cast<HcclResult>(HcommChannelNotifyWaitOnThread(thread, channel->handle, NOTIFY_IDX_ACK, timeout)));
        const u64 sendCount = data.sendCounts[channel->remoteRank];
        if (sendCount == 0) {
            CHK_RET(static_cast<HcclResult>(
                HcommChannelNotifyRecordOnThread(thread, channel->handle, NOTIFY_IDX_DATA_SIGNAL)));
            continue;
        }
        const u64 localSlot = data.buffInfo.hcclBuffBaseOff + channel->remoteRank * hcclbuffBlockMemSize_;
        const void* source = static_cast<const s8*>(data.buffInfo.hcclBuff.addr) + localSlot;
        void* destination = static_cast<s8*>(channel->remoteCclMem.addr) + remoteSlot;
        CHK_RET(static_cast<HcclResult>(HcommWriteWithNotifyOnThread(
            thread, channel->handle, destination, source, sendCount * dataTypeSize_, NOTIFY_IDX_DATA_SIGNAL)));
    }
    for (const auto& [channel, thread] : peers) {
        CHK_RET(static_cast<HcclResult>(
            HcommChannelNotifyWaitOnThread(thread, channel->handle, NOTIFY_IDX_DATA_SIGNAL, timeout)));
        CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, channel->handle, NOTIFY_IDX_FIN_ACK)));
    }
    for (const auto& [channel, thread] : peers) {
        CHK_RET(static_cast<HcclResult>(
            HcommChannelNotifyWaitOnThread(thread, channel->handle, NOTIFY_IDX_FIN_ACK, timeout)));
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempDpuAlltoAllMeshNda::PostCopyDataToRecvBuf(
    const std::vector<u32>& commRanks, const TemplateDataParams& tempAlgParams,
    const std::map<u32, std::vector<ChannelInfo>>& channels, std::vector<ThreadHandle>& threads)
{
    DataSlice pendingSource(nullptr, 0, 0, 0);
    DataSlice pendingDestination(nullptr, 0, 0, 0);
    for (u32 i = 0; i < commRanks.size(); i++) {
        u32 remoteRank = commRanks[i];
        u64 recvCount = tempAlgParams.recvCounts[remoteRank];
        if (remoteRank != myRank_ && recvCount > 0) {
            auto it = channels.find(remoteRank);
            CHK_PRT_RET(
                it == channels.end() || it->second.empty(),
                HCCL_ERROR(
                    "[InsTempDpuAlltoAllMeshNda][PostCopyDataToRecvBuf] no channel for remoteRank[%u]", remoteRank),
                HCCL_E_PARA);
            if (it->second[0].protocol != COMM_PROTOCOL_ROCE) {
                continue;
            }
            u64 recvSliceSize = recvCount * dataTypeSize_;
            u64 recvOffset = tempAlgParams.rdispls[remoteRank] * dataTypeSize_;
            DataSlice srcSlice = DataSlice(
                tempAlgParams.buffInfo.hcclBuff.addr,
                tempAlgParams.buffInfo.hcclBuffBaseOff + halfMaxTmpMemSize_ + remoteRank * hcclbuffBlockMemSize_,
                recvSliceSize, recvCount);
            // 将HCCL_BUF的后半部分CCL_OUT上接收到的数据，拷贝到recvBuf上
            DataSlice dstSlice = DataSlice(tempAlgParams.buffInfo.outputPtr, recvOffset, recvSliceSize, recvCount);
            HCCL_INFO(
                "[InsTempDpuAlltoAllMeshNda] [PostCopyDataToRecvBuf] myRank[%u] localCopy remoteRank[%u]'s data "
                "from CCLOUT startAddr[%llu] to recvBuf startAddr[%llu] and Size is [%llu]",
                myRank_, remoteRank,
                tempAlgParams.buffInfo.hcclBuffBaseOff + halfMaxTmpMemSize_ + remoteRank * hcclbuffBlockMemSize_,
                recvOffset, recvSliceSize);
            CHK_RET(AppendCopy(threads[0], srcSlice, dstSlice, pendingSource, pendingDestination));
        }
    }
    if (pendingSource.size_ != 0) {
        CHK_RET(LocalCopy(threads[0], pendingSource, pendingDestination));
    }
    return HcclResult::HCCL_SUCCESS;
}

void InsTempDpuAlltoAllMeshNda::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub)
{
    notifyIdxMainToSub.clear();
    u32 slaveThreadNum = threadNum_ - 1;
    for (u32 slaveThreadIdx = 0; slaveThreadIdx < slaveThreadNum; slaveThreadIdx++) {
        notifyIdxMainToSub.push_back(0);
    }
}

void InsTempDpuAlltoAllMeshNda::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain)
{
    notifyIdxSubToMain.clear();
    u32 notifyNum = threadNum_ - 1;
    for (u32 notifyIdx = 0; notifyIdx < notifyNum; notifyIdx++) {
        notifyIdxSubToMain.push_back(notifyIdx);
    }
}

REGISTER_TEMPLATE_V2("InsTempDpuAlltoAllMeshNda", InsTempDpuAlltoAllMeshNda);
} // namespace ops_hccl

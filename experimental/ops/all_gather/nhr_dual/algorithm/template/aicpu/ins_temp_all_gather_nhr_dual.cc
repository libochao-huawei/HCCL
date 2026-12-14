/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_temp_all_gather_nhr_dual.h"
#include <algorithm>
#include <set>
#include <utility>
#include "alg_data_trans_wrapper.h"
#include "hccl_rank_graph_dl.h"
#include "template_utils.h"

#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
namespace ops_hccl_experimental {
namespace {
    constexpr u32 RACK_NHR_DIE_COUNT = 2;
}

u32 InsTempAllGatherNHRDual::GetInterStepNum(u32 servers)
{
    if (!IsSupportedServerCount(servers)) {
        return 0;
    }
    u32 steps = 0;
    for (u32 remaining = servers / SERVERS_PER_RACK - 1; remaining != 0; remaining >>= 1) {
        ++steps;
    }
    return steps;
}

bool InsTempAllGatherNHRDual::GetRackStepInfo(
    u32 rank, u32 phase, bool interRack, u32 step, RackStepInfo& result, u32 servers)
{
    result = RackStepInfo{};
    if (!IsSupportedServerCount(servers) || rank >= servers || phase >= PHASES
        || step >= (interRack ? GetInterStepNum(servers) : INTRA_STEPS)) {
        return false;
    }
    result.dataHalf = interRack ? 1 - phase : phase;
    if (interRack) {
        BuildInterRackStep(rank, phase, step, result, servers);
    } else {
        BuildIntraRackStep(rank, phase, step, result, servers);
    }
    return true;
}

void InsTempAllGatherNHRDual::BuildInterRackStep(u32 rank, u32 phase, u32 step, RackStepInfo& result, u32 servers)
{
    const u32 local = rank % SERVERS_PER_RACK;
    const u32 racks = servers / SERVERS_PER_RACK;
    const u32 rack = rank / SERVERS_PER_RACK;
    const u32 distance = 1U << (GetInterStepNum(servers) - 1 - step);
    result.sendRank = (rack + distance) % racks * SERVERS_PER_RACK + local;
    result.recvRank = (rack + racks - distance) % racks * SERVERS_PER_RACK + local;
    // Native NHR slice count also covers non-power-of-two rack counts without duplicate transfers.
    const u32 sliceCount = (racks - 1 + distance) / (2 * distance);
    for (u32 i = 0; i < sliceCount; ++i) {
        const u32 sendBase = (rack + racks - i * 2 * distance) % racks * SERVERS_PER_RACK;
        const u32 recvBase = (rack + 2 * racks - distance - i * 2 * distance) % racks * SERVERS_PER_RACK;
        // Phase 0 carries one server coordinate; phase 1 carries all gathered X within each rack.
        for (u32 server = 0; server < (phase == 0 ? 1U : SERVERS_PER_RACK); ++server) {
            result.sendSlices.push_back(sendBase + (phase == 0 ? local : server));
            result.recvSlices.push_back(recvBase + (phase == 0 ? local : server));
        }
    }
}

void InsTempAllGatherNHRDual::BuildIntraRackStep(u32 rank, u32 phase, u32 step, RackStepInfo& result, u32 servers)
{
    const u32 rackBase = rank / SERVERS_PER_RACK * SERVERS_PER_RACK;
    const u32 local = rank % SERVERS_PER_RACK;
    const u32 distance = 1U << (INTRA_STEPS - 1 - step);
    result.sendRank = rackBase + (local + distance) % SERVERS_PER_RACK;
    result.recvRank = rackBase + (local + SERVERS_PER_RACK - distance) % SERVERS_PER_RACK;
    const u32 sliceStride = 2 * distance;
    for (u32 i = 0; i < (1U << step); ++i) {
        result.sendSlices.push_back(rackBase + (local + SERVERS_PER_RACK - i * sliceStride) % SERVERS_PER_RACK);
        result.recvSlices.push_back(
            rackBase + (local + 2 * SERVERS_PER_RACK - distance - i * sliceStride) % SERVERS_PER_RACK);
    }
    if (phase == 1) {
        // Half Y has every rack's slice at each server coordinate after inter-rack NHR.
        const u32 count = result.sendSlices.size();
        for (u32 base = 0; base < servers; base += SERVERS_PER_RACK) {
            if (base == rackBase) {
                continue;
            }
            for (u32 i = 0; i < count; ++i) {
                result.sendSlices.push_back(base + result.sendSlices[i] % SERVERS_PER_RACK);
                result.recvSlices.push_back(base + result.recvSlices[i] % SERVERS_PER_RACK);
            }
        }
    }
}

bool InsTempAllGatherNHRDual::IsSameDeviceGroup(u32 userRank, const std::vector<u32>& ranks)
{
    if (!IsSupportedServerCount(ranks.size()) || ranks[1] <= ranks[0]) {
        return false;
    }
    const u32 ranksPerServer = ranks[1] - ranks[0];
    if (userRank / ranksPerServer >= ranks.size()) {
        return false;
    }
    for (u32 server = 0; server < ranks.size(); ++server) {
        if (ranks[server] != static_cast<u64>(server) * ranksPerServer + userRank % ranksPerServer) {
            return false;
        }
    }
    return true;
}

HcclResult InsTempAllGatherNHRDual::ValidateGroup() const
{
    CHK_PRT_RET(
        subCommRanks_.size() != 1 || !IsSameDeviceGroup(myRank_, subCommRanks_[0]),
        HCCL_INFO(
            "[NHR_DUAL][ValidateGroup] requires 2-16 racks x %u servers, one rank per server in rack order, "
            "rank[%u] groups[%zu].",
            SERVERS_PER_RACK, myRank_, subCommRanks_.size()),
        HCCL_E_NOT_SUPPORT);
    return HCCL_SUCCESS;
}

HcclResult InsTempAllGatherNHRDual::CalcPeerChannels(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo, u32 peer,
    std::vector<HcclChannelDesc>& channels)
{
    // Delegate the full native NHR selection policy without adding unrelated ring peers.
    const std::vector<std::vector<u32>> pair{{std::min(myRank_, peer), std::max(myRank_, peer)}};
    InsTempAllGatherNHR peerNhr(param, myRank_, pair);
    AlgResourceRequest peerRequest;
    CHK_RET(peerNhr.CalcRes(comm, param, topoInfo, peerRequest));
    CHK_PRT_RET(
        peerRequest.channels.size() != 1,
        HCCL_ERROR(
            "[NHR_DUAL][CalcPeerChannels] rank[%u] peer[%u] expected one channel level, actual[%zu].", myRank_, peer,
            peerRequest.channels.size()),
        HCCL_E_INTERNAL);
    channels = std::move(peerRequest.channels[0]);
    CHK_PRT_RET(
        channels.size() < RACK_NHR_DIE_COUNT,
        HCCL_INFO(
            "[NHR_DUAL][CalcPeerChannels] rank[%u] peer[%u] requires at least two native channels, actual[%zu].",
            myRank_, peer, channels.size()),
        HCCL_E_NOT_SUPPORT);
    for (const auto& channel : channels) {
        CHK_PRT_RET(
            channel.remoteRank != peer,
            HCCL_ERROR(
                "[NHR_DUAL][CalcPeerChannels] rank[%u] expected peer[%u], actual[%u].", myRank_, peer,
                channel.remoteRank),
            HCCL_E_INTERNAL);
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempAllGatherNHRDual::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    // Capability mismatches are normal during cost-model probing; the execution caller reports failures.
    if (const HcclResult ret = ValidateGroup(); ret != HCCL_SUCCESS) {
        return ret;
    }
    CHK_PTR_NULL(topoInfo);
    CHK_PRT_RET(
        !IsSingleSuperPod(*topoInfo),
        HCCL_INFO(
            "[NHR_DUAL][CalcRes] rank[%u] rankSize[%u] requires a single superpod.", myRank_, topoInfo->userRankSize),
        HCCL_E_NOT_SUPPORT);
    std::set<u32> peers;
    u32 localRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], localRank));
    for (bool interRack : {false, true}) {
        const u32 steps = interRack ? GetInterStepNum(subCommRanks_[0].size()) : INTRA_STEPS;
        for (u32 step = 0; step < steps; ++step) {
            RackStepInfo stepInfo;
            CHK_PRT_RET(
                !GetRackStepInfo(localRank, 0, interRack, step, stepInfo, subCommRanks_[0].size()),
                HCCL_ERROR(
                    "[NHR_DUAL][CalcRes] rank[%u] algRank[%u] invalid resource step[%u], interRack[%u] servers[%zu].",
                    myRank_, localRank, step, static_cast<u32>(interRack), subCommRanks_[0].size()),
                HCCL_E_INTERNAL);
            peers.insert(GetRankFromMap(stepInfo.sendRank));
            peers.insert(GetRankFromMap(stepInfo.recvRank));
        }
    }
    std::vector<HcclChannelDesc> channels;
    for (u32 peer : peers) {
        std::vector<HcclChannelDesc> peerChannels;
        if (const HcclResult ret = CalcPeerChannels(comm, param, topoInfo, peer, peerChannels); ret != HCCL_SUCCESS) {
            return ret;
        }
        channels.insert(channels.end(), peerChannels.begin(), peerChannels.end());
    }
    if (const HcclResult ret = ValidateChannels(comm, channels); ret != HCCL_SUCCESS) {
        return ret;
    }
    resourceRequest.channels = {channels};
    return GetRes(resourceRequest);
}

HcclResult
InsTempAllGatherNHRDual::ValidateUbChannels(const std::vector<HcclChannelDesc>& channels, bool allowUbMem) const
{
    for (const auto& channel : channels) {
        CHK_PRT_RET(
            channel.channelProtocol != CommProtocol::COMM_PROTOCOL_UB_CTP
                && !(allowUbMem && channel.channelProtocol == CommProtocol::COMM_PROTOCOL_UB_MEM),
            HCCL_INFO(
                "[NHR_DUAL][ValidateUbChannels] rank[%u] peer[%u] unsupported protocol[%u], allowUbMem[%u].", myRank_,
                channel.remoteRank, static_cast<u32>(channel.channelProtocol), static_cast<u32>(allowUbMem)),
            HCCL_E_NOT_SUPPORT);
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempAllGatherNHRDual::ValidateChannels(HcclComm comm, const std::vector<HcclChannelDesc>& channels)
{
    if (const HcclResult ret = ValidateUbChannels(channels); ret != HCCL_SUCCESS) {
        return ret;
    }
    std::map<u32, std::vector<ChannelInfo>> metadata;
    for (const auto& desc : channels) {
        ChannelInfo info{};
        info.remoteRank = desc.remoteRank;
        info.protocol = desc.channelProtocol;
        CHK_RET(HcclRankGraphGetEndpointInfo(
            comm, myRank_, &desc.localEndpoint, ENDPOINT_ATTR_DIE_ID, sizeof(info.dieId), &info.dieId));
        CHK_RET(HcclRankGraphGetEndpointInfo(
            comm, myRank_, &desc.localEndpoint, ENDPOINT_ATTR_BW_COEFF, sizeof(info.portGroupSize),
            &info.portGroupSize));
        // Match native NHR: RankGraph builds endpoint attribute mappings for the local rank only.
        metadata[desc.remoteRank].push_back(info);
    }
    // Validate the static layout once when creating resources; execution restores only the channel counts.
    if (const HcclResult ret = ValidateChannelLayout(metadata); ret != HCCL_SUCCESS) {
        return ret;
    }
    return InsTempAllGatherNHR::SetchannelsPerRank(metadata);
}

HcclResult InsTempAllGatherNHRDual::GetRes(AlgResourceRequest& resourceRequest) const
{
    CHK_RET(InsTempAllGatherNHR::GetRes(resourceRequest));
    // Reserve an extra main notify outside the outer join's [0, threadNum-2] range.
    resourceRequest.notifyNumOnMainThread = GetThreadNum();
    return HCCL_SUCCESS;
}

HcclResult InsTempAllGatherNHRDual::ValidateChannelLayout(const std::map<u32, std::vector<ChannelInfo>>& channels) const
{
    CHK_PRT_RET(
        channels.empty(), HCCL_INFO("[NHR_DUAL][ValidateChannelLayout] rank[%u] channels are empty.", myRank_),
        HCCL_E_NOT_SUPPORT);
    const auto& reference = channels.begin()->second;
    std::set<u32> dies;
    for (const auto& channel : reference) {
        CHK_PRT_RET(
            channel.dieId == INVALID_VALUE_RANKID || channel.portGroupSize == 0,
            HCCL_INFO(
                "[NHR_DUAL][ValidateChannelLayout] rank[%u] peer[%u] invalid die[%u] or portWeight[%u].", myRank_,
                channels.begin()->first, channel.dieId, channel.portGroupSize),
            HCCL_E_NOT_SUPPORT);
        dies.insert(channel.dieId);
    }
    CHK_PRT_RET(
        dies.size() != RACK_NHR_DIE_COUNT,
        HCCL_INFO(
            "[NHR_DUAL][ValidateChannelLayout] rank[%u] requires two distinct dies, actual[%zu].", myRank_,
            dies.size()),
        HCCL_E_NOT_SUPPORT);
    for (const auto& peer : channels) {
        CHK_PRT_RET(
            peer.second.size() != reference.size(),
            HCCL_INFO(
                "[NHR_DUAL][ValidateChannelLayout] rank[%u] peer[%u] channel count[%zu], expected[%zu].", myRank_,
                peer.first, peer.second.size(), reference.size()),
            HCCL_E_NOT_SUPPORT);
        for (u32 i = 0; i < reference.size(); ++i) {
            const auto& channel = peer.second[i];
            // Forwarded slices use one common partition. Do not silently truncate or repartition per peer.
            CHK_PRT_RET(
                channel.dieId != reference[i].dieId || channel.portGroupSize != reference[i].portGroupSize,
                HCCL_INFO(
                    "[NHR_DUAL][ValidateChannelLayout] rank[%u] peer[%u] channel[%u] die[%u] portWeight[%u], "
                    "expected die[%u] portWeight[%u].",
                    myRank_, peer.first, i, channel.dieId, channel.portGroupSize, reference[i].dieId,
                    reference[i].portGroupSize),
                HCCL_E_NOT_SUPPORT);
            HCCL_INFO(
                "[NHR_DUAL][ValidateChannelLayout] rank[%u] peer[%u] channel[%u] die[%u] portWeight[%u].", myRank_,
                peer.first, i, channel.dieId, channel.portGroupSize);
        }
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempAllGatherNHRDual::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    CHK_PRT_RET(
        param.opType != HcclCMDType::HCCL_CMD_ALLGATHER,
        HCCL_ERROR("[NHR_DUAL][KernelRun] only supports AllGather, opType[%u].", static_cast<u32>(param.opType)),
        HCCL_E_NOT_SUPPORT);
    if (tempAlgParams.sliceSize == 0 && tempAlgParams.tailSize == 0) {
        return HCCL_SUCCESS;
    }
    threadNum_ = GetThreadNum();
    CHK_PRT_RET(
        templateResource.threads.size() < threadNum_ || templateResource.channels.empty(),
        HCCL_ERROR(
            "[NHR_DUAL][KernelRun] rank[%u] insufficient resources: threads[%zu] required[%u] peerGroups[%zu].",
            myRank_, templateResource.threads.size(), threadNum_, templateResource.channels.size()),
        HCCL_E_INTERNAL);
    tempAlgParams_ = tempAlgParams;
    dataType_ = param.DataDes.dataType;
    enableRemoteMemAccess_ = tempAlgParams.enableRemoteMemAccess;
    isDmaRead_ = IsPcieProtocol(templateResource.channels);
    CHK_RET(PrepareDataSplit(templateResource.channels.begin()->second));
    HCCL_INFO(
        "[NHR_DUAL][KernelRun] rank[%u] dual-die half-split parallel phases[%u], intra steps[%u], inter steps[%u], "
        "channels[%u], total threads[%llu].",
        myRank_, PHASES, INTRA_STEPS, GetInterStepNum(subCommRanks_[0].size()), channelsPerRank_, GetThreadNum());
    const auto& threads = templateResource.threads;
    std::vector<ThreadHandle> subThreads(threads.begin() + 1, threads.begin() + threadNum_);
    GetNotifyIdxMainToSub(notifyIdxMainToSub_);
    CHK_RET(PreSyncInterThreads(threads[0], subThreads, notifyIdxMainToSub_));
    for (u32 channelIdx = 0; channelIdx < channelsPerRank_; ++channelIdx) {
        CHK_RET(LocalDataCopy(threads[channelIdx], channelIdx));
        CHK_RET(RunAllGatherNHRDual(threads, templateResource.channels, channelIdx));
        if (!CanReadLastStepToOutput()) {
            CHK_RET(PostLocalCopy(threads[channelIdx], channelIdx));
        }
    }
    GetNotifyIdxSubToMain(notifyIdxSubToMain_);
    return PostSyncInterThreads(threads[0], subThreads, notifyIdxSubToMain_);
}

HcclResult InsTempAllGatherNHRDual::PrepareDataSplit(const std::vector<ChannelInfo>& channels)
{
    const u32 elementSize = DATATYPE_SIZE_TABLE[dataType_];
    std::vector<u64> counts;
    CHK_RET(CalcDataSplitByPortGroup(
        tempAlgParams_.sliceSize / elementSize, elementSize, channels, counts, dataSplit_, dataOffset_));
    if (tempAlgParams_.tailSize != 0) {
        CHK_RET(CalcDataSplitByPortGroup(
            tempAlgParams_.tailSize / elementSize, elementSize, channels, counts, dataSplitTail_, dataOffsetTail_));
    }
    return HCCL_SUCCESS;
}

DataSlice InsTempAllGatherNHRDual::BuildSlice(u32 algRank, u32 channelIdx, u32 repeat, BufferType bufferType) const
{
    const bool isTail = algRank == templateRankSize_ - 1 && tempAlgParams_.tailSize != 0;
    const u64 size = isTail ? dataSplitTail_[channelIdx] : dataSplit_[channelIdx];
    const u64 partialOffset = isTail ? dataOffsetTail_[channelIdx] : dataOffset_[channelIdx];
    const auto& buffers = tempAlgParams_.buffInfo;
    void* addr = nullptr;
    u64 offset = partialOffset;
    if (bufferType == BufferType::INPUT) {
        addr = buffers.inputPtr;
        offset += buffers.inBuffBaseOff + repeat * tempAlgParams_.inputRepeatStride
                  + algRank * tempAlgParams_.inputSliceStride;
    } else if (bufferType == BufferType::OUTPUT) {
        addr = buffers.outputPtr;
        offset += buffers.outBuffBaseOff + repeat * tempAlgParams_.outputRepeatStride
                  + algRank * tempAlgParams_.outputSliceStride;
    } else {
        addr = buffers.hcclBuff.addr;
        const bool outputCcl = buffers.outBuffType == BufferType::HCCL_BUFFER;
        const u64 sliceStride = outputCcl ? tempAlgParams_.outputSliceStride : tempAlgParams_.sliceSize;
        const u64 repeatStride
            = outputCcl ? tempAlgParams_.outputRepeatStride : tempAlgParams_.sliceSize * templateRankSize_;
        offset += buffers.hcclBuffBaseOff + repeat * repeatStride + algRank * sliceStride;
    }
    return DataSlice(addr, offset, size, size / DATATYPE_SIZE_TABLE[dataType_]);
}

bool InsTempAllGatherNHRDual::CanReadLastStepToOutput() const
{
    return !isDmaRead_ && !enableRemoteMemAccess_ && tempAlgParams_.buffInfo.outBuffType == BufferType::OUTPUT
           && tempAlgParams_.buffInfo.outputPtr != tempAlgParams_.buffInfo.hcclBuff.addr;
}

DataSlice InsTempAllGatherNHRDual::SplitHalf(DataSlice slice, u32 dataHalf) const
{
    // Split each channel at an element boundary; the odd element belongs to half Y.
    const u64 firstCount = slice.count_ / 2;
    const u64 elementSize = DATATYPE_SIZE_TABLE[dataType_];
    slice.offset_ += (dataHalf == 0 ? 0 : firstCount) * elementSize;
    slice.count_ = dataHalf == 0 ? firstCount : slice.count_ - firstCount;
    slice.size_ = slice.count_ * elementSize;
    return slice;
}

HcclResult InsTempAllGatherNHRDual::LocalDataCopy(const ThreadHandle& thread, u32 channelIdx)
{
    u32 localRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], localRank));
    const BufferType target = enableRemoteMemAccess_ ? BufferType::OUTPUT : BufferType::HCCL_BUFFER;
    for (u32 repeat = 0; repeat < tempAlgParams_.repeatNum; ++repeat) {
        DataSlice src = BuildSlice(localRank, channelIdx, repeat, BufferType::INPUT);
        DataSlice dst = BuildSlice(localRank, channelIdx, repeat, target);
        if (src.addr_ == dst.addr_ && src.offset_ == dst.offset_) {
            continue;
        }
        CHK_RET(LocalCopy(thread, src, dst));
    }
    return HCCL_SUCCESS;
}

HcclResult
InsTempAllGatherNHRDual::PostLocalCopy(const ThreadHandle& thread, u32 channelIdx, const RackStepInfo* lastStep)
{
    if (enableRemoteMemAccess_ || tempAlgParams_.buffInfo.outBuffType == BufferType::HCCL_BUFFER) {
        return HCCL_SUCCESS;
    }
    for (u32 repeat = 0; repeat < tempAlgParams_.repeatNum; ++repeat) {
        for (u32 algRank = 0; algRank < templateRankSize_; ++algRank) {
            if (lastStep != nullptr
                && std::find(lastStep->recvSlices.begin(), lastStep->recvSlices.end(), algRank)
                       != lastStep->recvSlices.end()) {
                continue; // This half arrived directly in output and is not present in local CCL.
            }
            DataSlice src = BuildSlice(algRank, channelIdx, repeat, BufferType::HCCL_BUFFER);
            DataSlice dst = BuildSlice(algRank, channelIdx, repeat, BufferType::OUTPUT);
            if (lastStep != nullptr) {
                src = SplitHalf(src, lastStep->dataHalf);
                dst = SplitHalf(dst, lastStep->dataHalf);
            }
            CHK_RET(LocalCopy(thread, src, dst));
        }
    }
    return HCCL_SUCCESS;
}

HcclResult InsTempAllGatherNHRDual::RunRackStep(
    const ThreadHandle& thread, const std::map<u32, std::vector<ChannelInfo>>& channels, u32 channelIdx,
    const RackStepInfo& stepInfo, bool readToOutput)
{
    auto send = channels.find(GetRankFromMap(stepInfo.sendRank));
    auto recv = channels.find(GetRankFromMap(stepInfo.recvRank));
    CHK_PRT_RET(
        send == channels.end() || recv == channels.end() || channelIdx >= send->second.size()
            || channelIdx >= recv->second.size(),
        HCCL_ERROR(
            "[NHR_DUAL][RunRackStep] rank[%u] missing peer/channel: sendRank[%u] recvRank[%u] channel[%u].", myRank_,
            GetRankFromMap(stepInfo.sendRank), GetRankFromMap(stepInfo.recvRank), channelIdx),
        HCCL_E_INTERNAL);
    const auto& tx = send->second[channelIdx];
    const auto& rx = recv->second[channelIdx];
    std::vector<DataSlice> txSrc, txDst, rxSrc, rxDst;
    const BufferType bufferType = enableRemoteMemAccess_ ? BufferType::OUTPUT : BufferType::HCCL_BUFFER;
    for (u32 repeat = 0; repeat < tempAlgParams_.repeatNum; ++repeat) {
        if (!readToOutput) {
            for (u32 rank : stepInfo.sendSlices) {
                DataSlice slice = BuildSlice(rank, channelIdx, repeat, bufferType);
                txSrc.push_back(slice);
                slice.addr_ = enableRemoteMemAccess_ ? tx.remoteOutputGraphMode.addr : tx.remoteCclMem.addr;
                txDst.push_back(slice);
            }
        }
        for (u32 rank : stepInfo.recvSlices) {
            DataSlice slice = BuildSlice(rank, channelIdx, repeat, bufferType);
            rxDst.push_back(readToOutput ? BuildSlice(rank, channelIdx, repeat, BufferType::OUTPUT) : slice);
            slice.addr_ = enableRemoteMemAccess_ ? rx.remoteOutputGraphMode.addr : rx.remoteCclMem.addr;
            rxSrc.push_back(slice);
        }
    }
    // Apply the same half partition to normal/tail slices and local/remote addresses.
    for (auto* slices : {&txSrc, &txDst, &rxSrc, &rxDst}) {
        for (auto& slice : *slices) {
            slice = SplitHalf(slice, stepInfo.dataHalf);
        }
    }
    TxRxSlicesList slices({txSrc, txDst}, {rxSrc, rxDst});
    TxRxChannels links(tx, rx);
    SendRecvInfo transfer(links, slices, dataType_);
    if (readToOutput) {
        return SendRecvBatchRead(transfer, thread);
    }
    return isDmaRead_ ? SendRecvRead(transfer, thread) : SendRecvBatchWrite(transfer, thread);
}

HcclResult InsTempAllGatherNHRDual::RunAllGatherNHRDual(
    const std::vector<ThreadHandle>& threads, const std::map<u32, std::vector<ChannelInfo>>& channels, u32 channelIdx)
{
    const u32 crossThread = channelsPerRank_ + channelIdx;
    CHK_PRT_RET(
        crossThread >= threads.size(),
        HCCL_ERROR(
            "[NHR_DUAL][RunAllGatherNHRDual] rank[%u] thread index[%u] exceeds thread count[%zu].", myRank_,
            crossThread, threads.size()),
        HCCL_E_INTERNAL);
    u32 localRank = 0;
    CHK_RET(GetAlgRank(myRank_, subCommRanks_[0], localRank));
    constexpr u32 FORK_JOIN_NOTIFY = 1;
    const u32 joinNotify = channelIdx == 0 ? GetThreadNum() - 1 : FORK_JOIN_NOTIFY;
    const bool readLastStepToOutput = CanReadLastStepToOutput();
    for (u32 phase = 0; phase < PHASES; ++phase) {
        // Phase 0: X intra / Y inter. Phase 1: Y intra / X inter.
        // As in Parallel AllGather, join then fork publishes both first-stage results before swapping.
        CHK_RET(PreSyncInterThreads(threads[channelIdx], {threads[crossThread]}, {FORK_JOIN_NOTIFY}));
        for (bool interRack : {false, true}) {
            const u32 steps = interRack ? GetInterStepNum(subCommRanks_[0].size()) : INTRA_STEPS;
            const ThreadHandle& thread = threads[interRack ? crossThread : channelIdx];
            for (u32 step = 0; step < steps; ++step) {
                RackStepInfo stepInfo;
                CHK_PRT_RET(
                    !GetRackStepInfo(localRank, phase, interRack, step, stepInfo, subCommRanks_[0].size()),
                    HCCL_ERROR(
                        "[NHR_DUAL][RunAllGatherNHRDual] rank[%u] algRank[%u] invalid transfer step[%u], "
                        "phase[%u] interRack[%u] servers[%zu].",
                        myRank_, localRank, step, phase, static_cast<u32>(interRack), subCommRanks_[0].size()),
                    HCCL_E_INTERNAL);
                // Phase 0 feeds phase 1; only the final step of phase 1 may bypass CCL.
                const bool readToOutput = readLastStepToOutput && phase == PHASES - 1 && step + 1 == steps;
                if (readToOutput) {
                    // Copy the locally held slices while the communication stream reads the missing
                    // slices directly to output. Each half has its own copy stream.
                    const auto& copyThread = threads[(PHASES + stepInfo.dataHalf) * channelsPerRank_ + channelIdx];
                    CHK_RET(PreSyncInterThreads(thread, {copyThread}, {FORK_JOIN_NOTIFY}));
                    CHK_RET(PostLocalCopy(copyThread, channelIdx, &stepInfo));
                }
                CHK_RET(RunRackStep(thread, channels, channelIdx, stepInfo, readToOutput));
            }
        }
        CHK_RET(PostSyncInterThreads(threads[channelIdx], {threads[crossThread]}, {joinNotify}));
    }
    return HCCL_SUCCESS;
}

} // namespace ops_hccl_experimental

#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)

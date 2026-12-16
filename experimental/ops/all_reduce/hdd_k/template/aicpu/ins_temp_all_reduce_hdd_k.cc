/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "ins_temp_all_reduce_hdd_k.h"
#include "hdd_k_cost_model.h"

#include "channel.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string_view>
#include <system_error>

namespace ops_hccl_experimental {
namespace {

    // Hardware-based constants
    constexpr u32 POD_DIMENSIONS = 3;

    constexpr float GIBPS_TO_BYTES_PER_US = 1000.0f;
    constexpr float ALPHA = 2.0f;                                                    // us
    constexpr float B_SRV = (6.0f * 48.0f + 2.0f * 53.125f) * GIBPS_TO_BYTES_PER_US; // B/us
    constexpr float B_POD = 48.0f * GIBPS_TO_BYTES_PER_US;                           // B/us
    constexpr float B_HBM = 0.7f * 4000.0f * GIBPS_TO_BYTES_PER_US;                  // B/us
    constexpr float GAMMA = 3.0f / B_HBM;                                            // us/B

    constexpr u64 HDD_K_SCRATCH_MULTIPLE_WITH_STAGE = 2;

    bool IsPowerOfTwo(u32 value) { return value != 0 && (value & (value - 1)) == 0; }

    bool BuffersOverlap(const void* lhs, u64 lhsOffset, const void* rhs, u64 rhsOffset, u64 size)
    {
        const auto lhsAddr = reinterpret_cast<uintptr_t>(lhs) + lhsOffset;
        const auto rhsAddr = reinterpret_cast<uintptr_t>(rhs) + rhsOffset;
        return lhsAddr < rhsAddr ? rhsAddr - lhsAddr < size : lhsAddr - rhsAddr < size;
    }

    u32 Log2Exact(u32 value)
    {
        u32 result = 0;
        while (value > 1U) {
            value >>= 1U;
            result++;
        }
        return result;
    }

    std::optional<int> GetEnvInt(const char* name)
    {
        const char* value = std::getenv(name);

        if (value == nullptr) {
            return std::nullopt;
        }

        std::string_view str(value);

        int result;
        auto [ptr, ec] = std::from_chars(str.data(), str.data() + str.size(), result);

        if (ec != std::errc{} || ptr != str.data() + str.size()) {
            return std::nullopt;
        }

        return result;
    }

    struct UbUtilizationEntry {
        u64 upperBoundBytes;
        float utilization;
    };

    // hccl-vm bandwidth utilization.
    constexpr std::array<UbUtilizationEntry, 23> CLOS_UB_UTIL
        = {{{32ULL, 0.000012f},       {64ULL, 0.000033f},       {128ULL, 0.000066f},      {256ULL, 0.000135f},
            {512ULL, 0.000253f},      {1024ULL, 0.000514f},     {2048ULL, 0.001042f},     {4096ULL, 0.001956f},
            {8192ULL, 0.003646f},     {16384ULL, 0.007646f},    {32768ULL, 0.015285f},    {65536ULL, 0.027553f},
            {131072ULL, 0.053574f},   {262144ULL, 0.103884f},   {524288ULL, 0.185537f},   {1048576ULL, 0.300269f},
            {2097152ULL, 0.428831f},  {4194304ULL, 0.530186f},  {8388608ULL, 0.568011f},  {16777216ULL, 0.654881f},
            {33554432ULL, 0.718393f}, {67108864ULL, 0.740778f}, {134217728ULL, 0.764377f}}};

    float QueryUbUtilization(u64 msgSizeBytes)
    {
        float result = CLOS_UB_UTIL.front().utilization;

        for (const auto& entry : CLOS_UB_UTIL) {
            if (msgSizeBytes < entry.upperBoundBytes) {
                break;
            }
            result = entry.utilization;
        }

        return result;
    }

    float StepBandwidth(u32 stepIdx, u32 podDimension, float utilization)
    {
        return stepIdx < podDimension ? B_SRV * utilization : B_POD;
    }

    u32 SelectKFactor(u32 nFactor, u64 inputSizeBytes)
    {
        // Apply valid k override.
        auto env = GetEnvInt("HCCL_HDD_K_OVERRIDE");
        if (env.has_value()) {
            if (*env >= 0 && static_cast<u32>(*env) <= nFactor) {
                u32 k = static_cast<u32>(*env);
                HCCL_DEBUG("[InsTempAllReduceHDDK] HCCL_HDD_K_OVERRIDE=%u applied.", k);
                return k;
            } else {
                HCCL_WARNING(
                    "[InsTempAllReduceHDDK] HCCL_HDD_K_OVERRIDE=%d is outside [0, %u], ignored.", *env, nFactor);
            }
        }

        u32 podDimension = POD_DIMENSIONS;
        auto dim = GetEnvInt("HCCL_HDD_K_POD_DIMENSIONS");
        if (dim.has_value()) {
            if (*dim >= 0) {
                podDimension = static_cast<u32>(*dim);
                HCCL_DEBUG("[InsTempAllReduceHDDK] HCCL_HDD_K_POD_DIMENSIONS=%u applied.", podDimension);
            } else {
                HCCL_WARNING(
                    "[InsTempAllReduceHDDK] HCCL_HDD_K_POD_DIMENSION=%d is negative, using default preset "
                    "POD_DIMENSIONS=%u",
                    *dim, POD_DIMENSIONS);
            }
        }

        HCCL_DEBUG("[InsTempAllReduceHDDK] k-factor env is not set or out of range, switching to auto mode.");

        const detail::HddKCostModel model(nFactor, inputSizeBytes, podDimension);

        // Minimize cost; prefer smaller k.
        u32 bestK = 0;
        float bestCostUs = model.Estimate(0);

        HCCL_DEBUG("[InsTempAllReduceHDDK] candidate k[%u] cost[%f] us.", 0U, bestCostUs);

        for (u32 k = 1; k <= nFactor; ++k) {
            const float costUs = model.Estimate(k);

            HCCL_DEBUG("[InsTempAllReduceHDDK] candidate k[%u] cost[%f] us.", k, costUs);

            if (costUs < bestCostUs) {
                bestCostUs = costUs;
                bestK = k;
            }
        }

        HCCL_DEBUG(
            "[InsTempAllReduceHDDK] auto mode picked k[%u] for n[%u], inputSizeBytes[%llu], modelled cost[%f] us.",
            bestK, nFactor, inputSizeBytes, bestCostUs);
        return bestK;
    }

} // namespace

detail::HddKCostModel::HddKCostModel(std::uint32_t nFactor, std::uint64_t inputSizeBytes, std::uint32_t podDimension)
    : nFactor_(nFactor),
      inputSizeBytes_(inputSizeBytes),
      podDimension_(podDimension),
      utilization_(nFactor + 1, 0.0f)
{
    for (u32 d = 0; d <= nFactor_; ++d) {
        utilization_[d] = QueryUbUtilization(inputSizeBytes_ >> d);
    }
}

float detail::HddKCostModel::Estimate(std::uint32_t k) const
{
    const float latencyUs = static_cast<float>(nFactor_ + k) * ALPHA;
    float stepSizeBytes = static_cast<float>(inputSizeBytes_);
    float transferHalvingUs = 0.0f;
    for (u32 d = 1; d <= k; ++d) {
        stepSizeBytes *= 0.5f;
        const float stepTransferUs = stepSizeBytes / StepBandwidth(d - 1, podDimension_, utilization_[d]);
        transferHalvingUs += 2.0f * stepTransferUs;
    }

    float transferDoublingUs = 0.0f;
    for (u32 d = k; d < nFactor_; ++d) {
        const float stepTransferUs = stepSizeBytes / StepBandwidth(d, podDimension_, utilization_[k]);
        transferDoublingUs += stepTransferUs;
    }

    const float rangeRatio = std::ldexp(1.0f, -static_cast<int>(k));
    const float computeUs = static_cast<float>(nFactor_ - k) * rangeRatio * static_cast<float>(inputSizeBytes_) * GAMMA;
    // One payload of copies for k > 0 or one rank; otherwise two.
    const float copyTrafficRatio = (nFactor_ == 0 || k > 0) ? 2.0f : 4.0f;
    const float copyUs = copyTrafficRatio * static_cast<float>(inputSizeBytes_) / B_HBM;
    return latencyUs + transferHalvingUs + transferDoublingUs + computeUs + copyUs;
}

InsTempAllReduceHDDK::InsTempAllReduceHDDK(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : InsAlgTemplateBase(param, rankId, subCommRanks)
{
    if (IsPowerOfTwo(templateRankSize_)) {
        nFactor_ = Log2Exact(templateRankSize_);
        kFactor_ = SelectKFactor(nFactor_, param.inputSize);
        HCCL_DEBUG(
            "[InsTempAllReduceHDDK] inputSizeBytes[%llu] elemCount[%llu] kFactor_[%u] nFactor_[%u].", param.inputSize,
            param.DataDes.count, kFactor_, nFactor_);
    }
}

InsTempAllReduceHDDK::~InsTempAllReduceHDDK() {}

std::string InsTempAllReduceHDDK::Describe() const
{
    std::string info = "Template of all reduce HDD(k) with tempRankSize ";
    info += std::to_string(templateRankSize_);
    info += ", n ";
    info += std::to_string(nFactor_);
    info += ", k ";
    info += std::to_string(kFactor_);
    return info;
}

std::vector<CostModelParam> InsTempAllReduceHDDK::CalcCostCoeff(CalcCostCoeffParam param)
{
    // Estimate communication costs.
    std::vector<CostModelParam> params;
    if (!IsPowerOfTwo(param.rankSize) || param.portNum.empty()) {
        return params;
    }
    u32 n = Log2Exact(param.rankSize);
    u32 k = n; // Placeholder halving factor.
    float rangeRatio = 1.0f / static_cast<float>(1U << k);
    float transferRatio = 2.0f * (1.0f - rangeRatio) + static_cast<float>(n - k) * rangeRatio;
    float localReduceRatio = static_cast<float>(n - k) * rangeRatio;
    int portNum = (param.netType == CommTopo::COMM_TOPO_CLOS && param.portNum.size() >= 2) ?
                      (param.portNum[0] + param.portNum[1]) :
                      param.portNum[0];

    float A = 0.0f;
    float B = 0.0f;
    float C = 0.0f;
    float D = 0.0f;
    if (param.rankSize > 1) {
        // Normalize HDD(k) volume for CalcNHRParams.
        CostModelManager::Global()->CalcNHRParams(
            transferRatio / static_cast<float>(param.rankSize - 1), param.netType, portNum, param.rankSize, A,
            param.isPod);
    }
    float copyB = 0.0f;
    float reduceB = 0.0f;
    // Endpoint copies total one payload.
    CostModelManager::Global()->CalcLocalCopyParams(1.0f, EngineType::AICPU, copyB);
    if (localReduceRatio > 0.0f) {
        CostModelManager::Global()->CalcLocalReduceParams(localReduceRatio, EngineType::AICPU, reduceB);
    }
    B = copyB + reduceB;
    // Count exchanges, reductions, and copies.
    int stepNum = static_cast<int>(n + k);
    int taskNum = CostModelManager::CalcTransTaskNum(2) * stepNum + static_cast<int>(n - k) + 2;
    CostModelManager::Global()->CalcLatencyParams(taskNum, EngineType::AICPU, C);
    CostModelManager::Global()->CalcLaunchParams(taskNum, EngineType::AICPU, D);
    params.push_back({A, B, C, D});
    HCCL_DEBUG("[InsTempAllReduceHDDK] CalcCostCoeff n=%u k=%u A=%f B=%f C=%f D=%f.", n, k, A, B, C, D);
    return params;
}

HcclResult InsTempAllReduceHDDK::CheckRankSize() const
{
    CHK_PRT_RET(
        !IsPowerOfTwo(templateRankSize_),
        HCCL_ERROR(
            "[InsTempAllReduceHDDK] rankSize[%u] is not a power of two, HDD(k) requires 2^n ranks.", templateRankSize_),
        HcclResult::HCCL_E_PARA);
    CHK_PRT_RET(
        kFactor_ > nFactor_, HCCL_ERROR("[InsTempAllReduceHDDK] kFactor[%u] exceeds nFactor[%u].", kFactor_, nFactor_),
        HcclResult::HCCL_E_PARA);
    return HcclResult::HCCL_SUCCESS;
}

u64 InsTempAllReduceHDDK::RangeOffset(u32 lo) const { return static_cast<u64>(lo) * sliceSize_; }

u64 InsTempAllReduceHDDK::RangeSize(u32 lo, u32 hi) const
{
    if (hi <= lo) {
        return 0;
    }
    if (hi == templateRankSize_) {
        return static_cast<u64>(templateRankSize_ - 1 - lo) * sliceSize_ + tailSize_;
    }
    return static_cast<u64>(hi - lo) * sliceSize_;
}

HcclResult InsTempAllReduceHDDK::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    (void)topoInfo;
    CHK_PRT_RET(
        subCommRanks_.empty(), HCCL_ERROR("[InsTempAllReduceHDDK][CalcRes] subCommRanks is empty."),
        HcclResult::HCCL_E_INTERNAL);
    CHK_RET(CheckRankSize());
    CHK_RET(GetRes(resourceRequest));

    const std::vector<u32>& ranks = subCommRanks_.at(0);
    CHK_PRT_RET(
        ranks.size() != templateRankSize_,
        HCCL_ERROR(
            "[InsTempAllReduceHDDK][CalcRes] rank list size[%zu] does not match rankSize[%u].", ranks.size(),
            templateRankSize_),
        HcclResult::HCCL_E_INTERNAL);

    std::vector<HcclChannelDesc> peerChannels;
    if (templateRankSize_ > 1) {
        u32 myIdx = 0;
        CHK_RET(GetAlgRank(myRank_, ranks, myIdx));
        for (u32 step = 0; step < nFactor_; step++) {
            u32 peerRank = ranks.at(myIdx ^ (1U << step));
            std::vector<HcclChannelDesc> channelByRank;
            CHK_RET(CreateChannelRequestByRankId(comm, param, myRank_, peerRank, channelByRank));
            peerChannels.insert(peerChannels.end(), channelByRank.begin(), channelByRank.end());
        }
    }
    resourceRequest.channels.push_back(peerChannels);

    HCCL_INFO(
        "[InsTempAllReduceHDDK][CalcRes] rank[%u] requested %zu channels for n[%u] k[%u].", myRank_,
        peerChannels.size(), nFactor_, kFactor_);
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceHDDK::GetRes(AlgResourceRequest& resourceRequest) const
{
    // Main-thread execution.
    resourceRequest.slaveThreadNum = 0;
    resourceRequest.notifyNumPerThread.clear();
    resourceRequest.notifyNumOnMainThread = 0;
    return HcclResult::HCCL_SUCCESS;
}

u64 InsTempAllReduceHDDK::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    return (kFactor_ < nFactor_) ? HDD_K_SCRATCH_MULTIPLE_WITH_STAGE : 1;
}

u64 InsTempAllReduceHDDK::GetThreadNum() const { return 1; }

void InsTempAllReduceHDDK::GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub) { notifyIdxMainToSub.clear(); }

void InsTempAllReduceHDDK::GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain) { notifyIdxSubToMain.clear(); }

HcclResult InsTempAllReduceHDDK::ResolveStepPeer(
    const std::map<u32, std::vector<ChannelInfo>>& channels, u32 distance, u32& peerRank, ChannelInfo& channel) const
{
    u32 peerIdx = myRankIdx_ ^ distance;
    CHK_PRT_RET(
        peerIdx >= rankList_.size(),
        HCCL_ERROR(
            "[InsTempAllReduceHDDK] peer index[%u] out of range, rank list size[%zu].", peerIdx, rankList_.size()),
        HcclResult::HCCL_E_INTERNAL);
    peerRank = rankList_.at(peerIdx);

    auto it = channels.find(peerRank);
    CHK_PRT_RET(
        it == channels.end() || it->second.empty(),
        HCCL_ERROR("[InsTempAllReduceHDDK] no channel to peer rank[%u] at distance[%u].", peerRank, distance),
        HcclResult::HCCL_E_INTERNAL);
    channel = it->second.at(0);
    return HcclResult::HCCL_SUCCESS;
}

void InsTempAllReduceHDDK::GetRetainedHalf(u64& offset, u64& size) const
{
    const u32 half = templateRankSize_ / 2;
    const u32 lo = (myRankIdx_ & 1U) == 0 ? 0 : half;
    offset = RangeOffset(lo);
    size = RangeSize(lo, lo + half);
}

HcclResult InsTempAllReduceHDDK::PreCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread) const
{
    void* inPtr = tempAlgParams.buffInfo.inputPtr;
    void* workPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    u64 inOff = tempAlgParams.buffInfo.inBuffBaseOff;
    u64 workOff = tempAlgParams.buffInfo.hcclBuffBaseOff;

    if (inPtr == workPtr && inOff == workOff) {
        HCCL_INFO("[InsTempAllReduceHDDK][PreCopy] skip because input is scratch.");
        return HcclResult::HCCL_SUCCESS;
    }
    u64 copyOffset = 0;
    u64 copySize = processSize_;
    if (skipStep0TxPreCopy_) {
        GetRetainedHalf(copyOffset, copySize);
    }
    DataSlice srcSlice(inPtr, inOff + copyOffset, copySize, copySize / dataTypeSize_);
    DataSlice dstSlice(workPtr, workOff + copyOffset, copySize, copySize / dataTypeSize_);
    return LocalCopy(thread, srcSlice, dstSlice);
}

HcclResult InsTempAllReduceHDDK::PostCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread) const
{
    void* outPtr = tempAlgParams.buffInfo.outputPtr;
    void* workPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    u64 outOff = tempAlgParams.buffInfo.outBuffBaseOff;
    u64 workOff = tempAlgParams.buffInfo.hcclBuffBaseOff;

    if (outPtr == workPtr && outOff == workOff) {
        HCCL_INFO("[InsTempAllReduceHDDK][PostCopy] skip because output is scratch.");
        return HcclResult::HCCL_SUCCESS;
    }
    u64 copyOffset = 0;
    u64 copySize = processSize_;
    if (readLastStepToOutput_) {
        GetRetainedHalf(copyOffset, copySize);
    }
    DataSlice srcSlice(workPtr, workOff + copyOffset, copySize, copySize / dataTypeSize_);
    DataSlice dstSlice(outPtr, outOff + copyOffset, copySize, copySize / dataTypeSize_);
    return LocalCopy(thread, srcSlice, dstSlice);
}

HcclResult InsTempAllReduceHDDK::RunHalving(
    const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const ThreadHandle& thread, u32& lo, u32& hi)
{
    void* workPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    u64 workBase = tempAlgParams.buffInfo.hcclBuffBaseOff;

    for (u32 step = 0; step < kFactor_; step++) {
        u32 distance = 1U << step;
        u32 peerRank = 0;
        ChannelInfo channel;
        CHK_RET(ResolveStepPeer(channels, distance, peerRank, channel));

        CHK_PRT_RET(
            hi - lo < 2,
            HCCL_ERROR("[InsTempAllReduceHDDK][RunHalving] step[%u] cannot halve chunk range [%u, %u).", step, lo, hi),
            HcclResult::HCCL_E_INTERNAL);

        u32 mid = (lo + hi) / 2;
        bool keepLowHalf = ((myRankIdx_ & distance) == 0);
        u32 txLo = keepLowHalf ? mid : lo;
        u32 txHi = keepLowHalf ? hi : mid;
        u32 rxLo = keepLowHalf ? lo : mid;
        u32 rxHi = keepLowHalf ? mid : hi;

        u64 txOff = RangeOffset(txLo);
        u64 txSize = RangeSize(txLo, txHi);
        u64 rxOff = RangeOffset(rxLo);
        u64 rxSize = RangeSize(rxLo, rxHi);

        // Send the first outgoing half directly from input.
        const bool sendFromInput = skipStep0TxPreCopy_ && step == 0;
        void* sendPtr = sendFromInput ? tempAlgParams.buffInfo.inputPtr : workPtr;
        const u64 sendBase = sendFromInput ? tempAlgParams.buffInfo.inBuffBaseOff : workBase;
        std::vector<DataSlice> sendSrcSlices{DataSlice(sendPtr, sendBase + txOff, txSize, txSize / dataTypeSize_)};
        std::vector<DataSlice> sendDstSlices{
            DataSlice(channel.remoteCclMem.addr, workBase + txOff, txSize, txSize / dataTypeSize_)};
        std::vector<DataSlice> recvSrcSlices{
            DataSlice(channel.remoteCclMem.addr, workBase + rxOff, rxSize, rxSize / dataTypeSize_)};
        std::vector<DataSlice> recvDstSlices{DataSlice(workPtr, workBase + rxOff, rxSize, rxSize / dataTypeSize_)};

        SendRecvReduceInfo sendRecvReduceInfo{
            {channel, channel}, {{sendSrcSlices, sendDstSlices}, {recvSrcSlices, recvDstSlices}}, dataType_, reduceOp_};
        CHK_PRT_RET(
            SendRecvBatchWriteReduce(sendRecvReduceInfo, thread),
            HCCL_ERROR(
                "[InsTempAllReduceHDDK][RunHalving] step[%u] peer[%u] SendRecvBatchWriteReduce failed.", step,
                peerRank),
            HcclResult::HCCL_E_INTERNAL);

        lo = rxLo;
        hi = rxHi;
        HCCL_DEBUG(
            "[InsTempAllReduceHDDK][RunHalving] step[%u] distance[%u] peer[%u] now owns chunks [%u, %u).", step,
            distance, peerRank, lo, hi);
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceHDDK::RunDoubling(
    const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const ThreadHandle& thread, u32 lo, u32 hi)
{
    void* workPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    u64 workBase = tempAlgParams.buffInfo.hcclBuffBaseOff;
    u64 stageBase = workBase + processSize_;

    u64 rangeOff = RangeOffset(lo);
    u64 rangeSize = RangeSize(lo, hi);
    u64 rangeCount = rangeSize / dataTypeSize_;

    for (u32 step = kFactor_; step < nFactor_; step++) {
        u32 distance = 1U << step;
        u32 peerRank = 0;
        ChannelInfo channel;
        CHK_RET(ResolveStepPeer(channels, distance, peerRank, channel));

        std::vector<DataSlice> sendSrcSlices{DataSlice(workPtr, workBase + rangeOff, rangeSize, rangeCount)};
        std::vector<DataSlice> sendDstSlices{
            DataSlice(channel.remoteCclMem.addr, stageBase + rangeOff, rangeSize, rangeCount)};
        std::vector<DataSlice> recvSrcSlices{
            DataSlice(channel.remoteCclMem.addr, stageBase + rangeOff, rangeSize, rangeCount)};
        std::vector<DataSlice> recvDstSlices{DataSlice(workPtr, stageBase + rangeOff, rangeSize, rangeCount)};

        SendRecvInfo sendRecvInfo{
            {channel, channel}, {{sendSrcSlices, sendDstSlices}, {recvSrcSlices, recvDstSlices}}, dataType_};
        CHK_PRT_RET(
            SendRecvBatchWrite(sendRecvInfo, thread),
            HCCL_ERROR(
                "[InsTempAllReduceHDDK][RunDoubling] step[%u] peer[%u] SendRecvBatchWrite failed.", step, peerRank),
            HcclResult::HCCL_E_INTERNAL);

        // Peer write completed.
        DataSlice reduceSrcSlice(workPtr, stageBase + rangeOff, rangeSize, rangeCount);
        DataSlice reduceDstSlice(workPtr, workBase + rangeOff, rangeSize, rangeCount);
        CHK_RET(LocalReduce(thread, reduceSrcSlice, reduceDstSlice, dataType_, reduceOp_));

        HCCL_DEBUG(
            "[InsTempAllReduceHDDK][RunDoubling] step[%u] distance[%u] peer[%u] reduced chunks [%u, %u).", step,
            distance, peerRank, lo, hi);
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceHDDK::RunGather(
    const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
    const ThreadHandle& thread, u32& lo, u32& hi)
{
    void* workPtr = tempAlgParams.buffInfo.hcclBuff.addr;
    u64 workBase = tempAlgParams.buffInfo.hcclBuffBaseOff;

    for (u32 step = kFactor_; step > 0; step--) {
        u32 distance = 1U << (step - 1);
        u32 peerRank = 0;
        ChannelInfo channel;
        CHK_RET(ResolveStepPeer(channels, distance, peerRank, channel));

        u32 len = hi - lo;
        bool keepLowHalf = ((myRankIdx_ & distance) == 0);
        CHK_PRT_RET(
            keepLowHalf ? (hi + len > templateRankSize_) : (lo < len),
            HCCL_ERROR(
                "[InsTempAllReduceHDDK][RunGather] step[%u] sibling of [%u, %u) falls outside [0, %u).", step, lo, hi,
                templateRankSize_),
            HcclResult::HCCL_E_INTERNAL);
        u32 rxLo = keepLowHalf ? hi : (lo - len);
        u32 rxHi = keepLowHalf ? (hi + len) : lo;

        u64 txOff = RangeOffset(lo);
        u64 txSize = RangeSize(lo, hi);
        u64 rxOff = RangeOffset(rxLo);
        u64 rxSize = RangeSize(rxLo, rxHi);

        // Gather disjoint ranges without reduction.
        const bool readToOutput = step == 1 && readLastStepToOutput_;
        void* recvPtr = readToOutput ? tempAlgParams.buffInfo.outputPtr : workPtr;
        const u64 recvBase = readToOutput ? tempAlgParams.buffInfo.outBuffBaseOff : workBase;
        std::vector<DataSlice> sendSrcSlices{DataSlice(workPtr, workBase + txOff, txSize, txSize / dataTypeSize_)};
        std::vector<DataSlice> sendDstSlices{
            DataSlice(channel.remoteCclMem.addr, workBase + txOff, txSize, txSize / dataTypeSize_)};
        std::vector<DataSlice> recvSrcSlices{
            DataSlice(channel.remoteCclMem.addr, workBase + rxOff, rxSize, rxSize / dataTypeSize_)};
        std::vector<DataSlice> recvDstSlices{DataSlice(recvPtr, recvBase + rxOff, rxSize, rxSize / dataTypeSize_)};

        SendRecvInfo sendRecvInfo{
            {channel, channel}, {{sendSrcSlices, sendDstSlices}, {recvSrcSlices, recvDstSlices}}, dataType_};
        // All peers pull last, including CCL aliases; the wrapper waits before CCL reuse.
        const HcclResult ret
            = step == 1 ? SendRecvBatchRead(sendRecvInfo, thread) : SendRecvBatchWrite(sendRecvInfo, thread);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS,
            HCCL_ERROR("[InsTempAllReduceHDDK][RunGather] step[%u] peer[%u] SendRecv failed.", step, peerRank), ret);

        lo = keepLowHalf ? lo : rxLo;
        hi = keepLowHalf ? rxHi : hi;
        HCCL_DEBUG(
            "[InsTempAllReduceHDDK][RunGather] step[%u] distance[%u] peer[%u] now owns chunks [%u, %u).", step,
            distance, peerRank, lo, hi);
    }
    return HcclResult::HCCL_SUCCESS;
}

HcclResult InsTempAllReduceHDDK::KernelRun(
    const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
{
    HCCL_INFO("[InsTempAllReduceHDDK][KernelRun] rank[%u] start.", myRank_);

    if (tempAlgParams.sliceSize == 0 && tempAlgParams.tailSize == 0) {
        HCCL_INFO("[InsTempAllReduceHDDK][KernelRun] rank[%u] slice size is 0, nothing to do.", myRank_);
        return HcclResult::HCCL_SUCCESS;
    }

    CHK_PRT_RET(
        subCommRanks_.empty(), HCCL_ERROR("[InsTempAllReduceHDDK][KernelRun] subCommRanks is empty."),
        HcclResult::HCCL_E_INTERNAL);
    CHK_RET(CheckRankSize());

    rankList_ = subCommRanks_.at(0);
    CHK_PRT_RET(
        rankList_.size() != templateRankSize_,
        HCCL_ERROR(
            "[InsTempAllReduceHDDK][KernelRun] rank list size[%zu] does not match rankSize[%u].", rankList_.size(),
            templateRankSize_),
        HcclResult::HCCL_E_INTERNAL);
    CHK_RET(GetAlgRank(myRank_, rankList_, myRankIdx_));

    processSize_ = tempAlgParams.sliceSize;
    count_ = tempAlgParams.count;
    dataType_ = param.DataDes.dataType;
    dataTypeSize_ = DATATYPE_SIZE_TABLE[dataType_];
    CHK_PRT_RET(
        dataTypeSize_ == 0, HCCL_ERROR("[InsTempAllReduceHDDK][KernelRun] dataTypeSize is 0."),
        HcclResult::HCCL_E_INTERNAL);
    CHK_PRT_RET(
        processSize_ != count_ * dataTypeSize_,
        HCCL_ERROR(
            "[InsTempAllReduceHDDK][KernelRun] processSize[%llu] != count[%llu] * dataTypeSize[%u].", processSize_,
            count_, dataTypeSize_),
        HcclResult::HCCL_E_INTERNAL);

    if (count_ == 0) {
        HCCL_WARNING("[InsTempAllReduceHDDK][KernelRun] data count is 0.");
        return HcclResult::HCCL_SUCCESS;
    }

    CHK_PRT_RET(
        templateResource.threads.empty(), HCCL_ERROR("[InsTempAllReduceHDDK][KernelRun] threads is empty."),
        HcclResult::HCCL_E_INTERNAL);
    const ThreadHandle& thread = templateResource.threads.at(0);

    if (templateRankSize_ <= 1) {
        DataSlice srcSlice(tempAlgParams.buffInfo.inputPtr, tempAlgParams.buffInfo.inBuffBaseOff, processSize_, count_);
        DataSlice dstSlice(
            tempAlgParams.buffInfo.outputPtr, tempAlgParams.buffInfo.outBuffBaseOff, processSize_, count_);
        CHK_RET(LocalCopy(thread, srcSlice, dstSlice));
        return HcclResult::HCCL_SUCCESS;
    }

    sliceSize_ = (count_ / templateRankSize_) * dataTypeSize_;
    tailSize_ = processSize_ - sliceSize_ * (templateRankSize_ - 1);

    const auto& buffInfo = tempAlgParams.buffInfo;
    // Stage overlapping input through CCL.
    skipStep0TxPreCopy_ = kFactor_ > 0
                          && !BuffersOverlap(
                              buffInfo.inputPtr, buffInfo.inBuffBaseOff, buffInfo.hcclBuff.addr,
                              buffInfo.hcclBuffBaseOff, processSize_);
    readLastStepToOutput_ = kFactor_ > 0 && buffInfo.outBuffType == BufferType::OUTPUT
                            && !BuffersOverlap(
                                buffInfo.outputPtr, buffInfo.outBuffBaseOff, buffInfo.hcclBuff.addr,
                                buffInfo.hcclBuffBaseOff, processSize_);

    if (kFactor_ < nFactor_) {
        u64 neededSize = tempAlgParams.buffInfo.hcclBuffBaseOff + HDD_K_SCRATCH_MULTIPLE_WITH_STAGE * processSize_;
        CHK_PRT_RET(
            neededSize > tempAlgParams.buffInfo.hcclBuff.size,
            HCCL_ERROR(
                "[InsTempAllReduceHDDK][KernelRun] ccl buffer size[%llu] is smaller than required[%llu] for the "
                "doubling stage region.",
                tempAlgParams.buffInfo.hcclBuff.size, neededSize),
            HcclResult::HCCL_E_INTERNAL);
    }

    // Check every exchange before PreCopy, including channels first used in later steps.
    for (u32 step = 0; step < nFactor_; ++step) {
        u32 peerRank = INVALID_VALUE_RANKID;
        ChannelInfo channel;
        CHK_RET(ResolveStepPeer(templateResource.channels, 1U << step, peerRank, channel));
        CHK_PRT_RET(
            channel.protocol == CommProtocol::COMM_PROTOCOL_PCIE,
            HCCL_ERROR("[InsTempAllReduceHDDK][KernelRun] PCIe channel to peer rank[%u] is not supported.", peerRank),
            HcclResult::HCCL_E_NOT_SUPPORT);
    }

    u32 lo = 0;
    u32 hi = templateRankSize_;

    CHK_RET(PreCopy(tempAlgParams, thread));
    CHK_RET(RunHalving(tempAlgParams, templateResource.channels, thread, lo, hi));
    CHK_RET(RunDoubling(tempAlgParams, templateResource.channels, thread, lo, hi));
    CHK_RET(RunGather(tempAlgParams, templateResource.channels, thread, lo, hi));
    CHK_PRT_RET(
        lo != 0 || hi != templateRankSize_,
        HCCL_ERROR(
            "[InsTempAllReduceHDDK][KernelRun] chunk range [%u, %u) was not restored to [0, %u).", lo, hi,
            templateRankSize_),
        HcclResult::HCCL_E_INTERNAL);
    CHK_RET(PostCopy(tempAlgParams, thread));

    HCCL_INFO("[InsTempAllReduceHDDK][KernelRun] rank[%u] finished.", myRank_);
    return HcclResult::HCCL_SUCCESS;
}

} // namespace ops_hccl_experimental

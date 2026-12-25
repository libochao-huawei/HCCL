/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_TEMP_ALL_REDUCE_HDD_K
#define INS_TEMP_ALL_REDUCE_HDD_K

#include <cstdint>
#include "alg_v2_template_base.h"
#include "alg_data_trans_wrapper.h"

namespace ops_hccl_experimental {

using namespace ops_hccl;

namespace detail {
    inline bool BuffersOverlap(const DataSlice& lhs, const DataSlice& rhs)
    {
        if (lhs.size_ == 0 || rhs.size_ == 0) {
            return false;
        }
        const auto lhsAddr = reinterpret_cast<std::uintptr_t>(lhs.addr_) + lhs.offset_;
        const auto rhsAddr = reinterpret_cast<std::uintptr_t>(rhs.addr_) + rhs.offset_;
        // Compare distances to avoid overflowing range-end addresses.
        return lhsAddr < rhsAddr ? rhsAddr - lhsAddr < lhs.size_ : lhsAddr - rhsAddr < rhs.size_;
    }
} // namespace detail

// AICPU HDD(k) AllReduce; requires 2^n ranks.
class InsTempAllReduceHDDK : public InsAlgTemplateBase {
public:
    InsTempAllReduceHDDK() = default;
    explicit InsTempAllReduceHDDK(
        const OpParam& param, const u32 rankId, // userRank
        const std::vector<std::vector<u32>>& subCommRanks);
    ~InsTempAllReduceHDDK() override;

    std::string Describe() const override;

    static std::vector<CostModelParam> CalcCostCoeff(CalcCostCoeffParam param);

    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    HcclResult GetRes(AlgResourceRequest& resourceRequest) const override;
    u64 CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType) override;
    u64 GetThreadNum() const override;

    void GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub) override;
    void GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain) override;

    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource) override;

private:
    // Contiguous chunk ranges.
    u64 RangeOffset(u32 lo) const;
    u64 RangeSize(u32 lo, u32 hi) const;
    void GetRetainedHalf(u64& offset, u64& size) const;

    HcclResult CheckRankSize() const;
    HcclResult ResolveStepPeer(
        const std::map<u32, std::vector<ChannelInfo>>& channels, u32 distance, u32& peerRank,
        ChannelInfo& channel) const;

    HcclResult PreCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread) const;
    HcclResult PostCopy(const TemplateDataParams& tempAlgParams, const ThreadHandle& thread) const;

    HcclResult RunHalving(
        const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
        const ThreadHandle& thread, u32& lo, u32& hi);
    HcclResult RunDoubling(
        const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
        const ThreadHandle& thread, u32 lo, u32 hi);
    HcclResult RunGather(
        const TemplateDataParams& tempAlgParams, const std::map<u32, std::vector<ChannelInfo>>& channels,
        const ThreadHandle& thread, u32& lo, u32& hi);

    u32 kFactor_{0}; // Halving factor: [0, nFactor_].
    u32 nFactor_{0}; // log2(templateRankSize_)

    u32 myRankIdx_{INVALID_VALUE_RANKID};
    std::vector<u32> rankList_;

    u64 processSize_{0}; // Loop bytes.
    u64 count_{0};       // Loop elements.
    u64 sliceSize_{0};   // Regular chunk bytes.
    u64 tailSize_{0};    // Last chunk with remainder.
    u32 dataTypeSize_{0};
    bool skipStep0TxPreCopy_{false};
    bool readLastStepToOutput_{false};
};

} // namespace ops_hccl_experimental

#endif // INS_TEMP_ALL_REDUCE_HDD_K

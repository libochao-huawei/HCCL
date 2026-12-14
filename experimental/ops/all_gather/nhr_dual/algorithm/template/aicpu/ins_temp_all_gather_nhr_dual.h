/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_TEMP_ALL_GATHER_NHR_DUAL_H
#define INS_TEMP_ALL_GATHER_NHR_DUAL_H

#include "ins_temp_all_gather_nhr.h"

namespace ops_hccl_experimental {
using namespace ops_hccl;

// Two data halves traverse the intra-rack and inter-rack dimensions in opposite orders.
class InsTempAllGatherNHRDual : public InsTempAllGatherNHR {
public:
    static constexpr TemplateProp props = {.algoType = AlgoType::NHR};
    using InsTempAllGatherNHR::InsTempAllGatherNHR;

    static bool IsSupportedServerCount(u32 servers)
    {
        return servers >= MIN_SERVER_COUNT && servers <= MAX_SERVER_COUNT && servers % SERVERS_PER_RACK == 0;
    }
    static bool IsSingleSuperPod(const TopoInfoWithNetLayerDetails& topo)
    {
        const auto& partitions = topo.netLayerDetails.instSizeListOfLayer;
        return partitions.size() > POD_NET_LAYER && partitions[POD_NET_LAYER].size() == 1
               && partitions[POD_NET_LAYER][0] == topo.userRankSize;
    }
    HcclResult ValidateUbChannels(const std::vector<HcclChannelDesc>& channels, bool allowUbMem = false) const;
    std::string Describe() const override { return "AllGather half-split rack parallel NHR"; }
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    HcclResult GetRes(AlgResourceRequest& resourceRequest) const override;
    // Like native NHR, reserve copy streams alongside communication streams for both data halves.
    u64 GetThreadNum() const override { return 4 * channelsPerRank_; }
    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource) override;

private:
    static constexpr u32 SERVERS_PER_RACK = 8;
    static constexpr u32 MIN_SERVER_COUNT = 2 * SERVERS_PER_RACK;
    static constexpr u32 MAX_SERVER_COUNT = 16 * SERVERS_PER_RACK;
    static constexpr u32 INTRA_STEPS = 3;
    static constexpr u32 PHASES = 2;

    // Indices refer to the same-device subcommunicator, not to user ranks.
    struct RackStepInfo {
        u32 sendRank = 0;
        u32 recvRank = 0;
        u32 dataHalf = 0;
        std::vector<u32> sendSlices;
        std::vector<u32> recvSlices;
    };

    static u32 GetInterStepNum(u32 servers);
    static bool GetRackStepInfo(u32 rank, u32 phase, bool interRack, u32 step, RackStepInfo& result, u32 servers);
    static void BuildInterRackStep(u32 rank, u32 phase, u32 step, RackStepInfo& result, u32 servers);
    static void BuildIntraRackStep(u32 rank, u32 phase, u32 step, RackStepInfo& result, u32 servers);
    static bool IsSameDeviceGroup(u32 userRank, const std::vector<u32>& ranks);
    HcclResult ValidateGroup() const;
    HcclResult CalcPeerChannels(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo, u32 peer,
        std::vector<HcclChannelDesc>& channels);
    HcclResult ValidateChannels(HcclComm comm, const std::vector<HcclChannelDesc>& channels);
    HcclResult ValidateChannelLayout(const std::map<u32, std::vector<ChannelInfo>>& channels) const;
    HcclResult PrepareDataSplit(const std::vector<ChannelInfo>& channels);
    DataSlice BuildSlice(u32 algRank, u32 channelIdx, u32 repeat, BufferType bufferType) const;
    bool CanReadLastStepToOutput() const;
    DataSlice SplitHalf(DataSlice slice, u32 dataHalf) const;
    HcclResult LocalDataCopy(const ThreadHandle& thread, u32 channelIdx);
    HcclResult PostLocalCopy(const ThreadHandle& thread, u32 channelIdx, const RackStepInfo* lastStep = nullptr);
    HcclResult RunAllGatherNHRDual(
        const std::vector<ThreadHandle>& threads, const std::map<u32, std::vector<ChannelInfo>>& channels,
        u32 channelIdx);
    HcclResult RunRackStep(
        const ThreadHandle& thread, const std::map<u32, std::vector<ChannelInfo>>& channels, u32 channelIdx,
        const RackStepInfo& stepInfo, bool readToOutput);

    std::vector<u64> dataSplit_;
    std::vector<u64> dataOffset_;
    std::vector<u64> dataSplitTail_;
    std::vector<u64> dataOffsetTail_;
};

} // namespace ops_hccl_experimental
#endif // INS_TEMP_ALL_GATHER_NHR_DUAL_H

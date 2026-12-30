/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_TEMP_REDUCE_SCATTER_MESH_1D_MESHCHUNK_CONCUR_H
#define INS_TEMP_REDUCE_SCATTER_MESH_1D_MESHCHUNK_CONCUR_H

#include "ins_temp_reduce_scatter_mesh_1D_meshchunk.h"
#include "executor_base.h"
#include "alg_data_trans_wrapper.h"

namespace ops_hccl {

class InsTempReduceScatterMesh1DMeshChunkConcur : public InsTempReduceScatterMesh1DMeshChunk {
public:
    static constexpr TemplateProp props = {.algoType = AlgoType::MESH_CHUNK_CONCUR};
    // 每对端通道数上界(1 条 mesh 直连 + 最多 8 条 CLOS 绕行), 选路期硬前提与运行期守卫共用同一口径
    static constexpr u32 MAX_CHANNELS_PER_PEER = MESH_CHANNELS_NUM + 8;
    InsTempReduceScatterMesh1DMeshChunkConcur() = default;
    explicit InsTempReduceScatterMesh1DMeshChunkConcur(
        const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks);
    ~InsTempReduceScatterMesh1DMeshChunkConcur() override;

    std::string Describe() const override
    {
        std::string info = "Template of reduce scatter Mesh Chunk Concur with tempRankSize ";
        info += std::to_string(templateRankSize_);
        return info;
    }

    u64 GetThreadNum() const override;
    // 末位分片带尾块时本 rank 分片取 tailSize, 其余取 sliceSize(与普通 Mesh1D 模板同口径)
    u64 CalcProcessSize(const TemplateDataParams& tempAlgParams, u32 algRank) const override;
    // 为每个 rank 的分片各生成一张切块表: chunkSizes[r][t] 为 rank r 分片的第 t 块字节数
    static void CalcTailChunkSizes(
        uint64_t sliceSize, uint64_t tailSize, u32 rankSize, uint64_t dataTypeSize,
        std::vector<std::vector<uint64_t>>& chunkSizes);
    // 尾块轮转中, 对端 rank 在同一步骤里发给本 rank 时使用的块编号
    static u32 FindPeerSendChunkIdx(u32 rankSize, u32 stepIdx, u32 myAlgRank, u32 peerAlgRank);
    // 尾块轮转一次交换使用的通道数: 取收发两块中较小的元素数且不超过可用通道数, 仅一方块为空时保留 1 个
    // 通道完成握手, 两方块均为空时为 0(不发起交换); 有数据但无可用通道时返回 HCCL_E_NOT_SUPPORT
    static HcclResult
    CalcExchangeChannelNum(u64 sendChunkElem, u64 recvChunkElem, u32 availChannelNum, u32& channelNum);
    // 是否沿用父类轮转: 分片等长(tailSize 为 0 视为无尾块)且平均每块元素数不小于通道数时, 父类切块不会产生
    // 空块或小于通道数的块; 其余情况(末位分片带尾块, 或多轮末轮数据量过小)走按块元素数降通道的轮转
    static bool
    UseParentRotation(uint64_t sliceSize, uint64_t tailSize, uint64_t dataTypeSize, u32 rankSize, u32 channelsPerRank);
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    HcclResult SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels) override;
    HcclResult CalcDataSplitByPortGroup(
        const u64 totalDataCount, const u64 dataTypeSize, const std::vector<ChannelInfo>& channels,
        std::vector<u64>& elemCountOut, std::vector<u64>& sizeOut, std::vector<u64>& elemOffset) override;
    u64 CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType) override;
    static std::vector<CostModelParam> CalcCostCoeff(CalcCostCoeffParam param);

protected:
    // 按实际传入的通道条数折算两级通道数后切分(尾块路径截断通道视图时使用)
    HcclResult CalcDataSplitForChannels(
        const u64 totalDataCount, const u64 dataTypeSize, const std::vector<ChannelInfo>& channels,
        std::vector<u64>& elemCountOut, std::vector<u64>& sizeOut, std::vector<u64>& elemOffset);
    static HcclResult KeepMinOneElementPerChannel(
        const u64 totalDataCount, const u64 dataTypeSize, std::vector<u64>& elemCountOut, std::vector<u64>& sizeOut,
        std::vector<u64>& elemOffset, const char* funcName);
    // 分片等长且每块元素数足够时走父类轮转; 其余情况走按分片所属 rank 取块、按块元素数降通道的轮转
    HcclResult RunReduceScatter(
        const std::map<u32, std::vector<ChannelInfo>>& channels, const std::vector<ThreadHandle>& threads,
        const TemplateDataParams& tempAlgParams, RankSliceInfo& sliceInfoVec) override;

private:
    HcclResult RunReduceScatterWithTail(
        const std::map<u32, std::vector<ChannelInfo>>& channels, const std::vector<ThreadHandle>& threads,
        const TemplateDataParams& tempAlgParams, u32 myAlgRank);
    u32 level0ChannelNumPerRank_{MESH_CHANNELS_NUM};
    u32 level1ChannelNumPerRank_{0};
};

} // namespace ops_hccl

#endif // INS_TEMP_REDUCE_SCATTER_MESH_1D_MESHCHUNK_CONCUR_H

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <map>
#include <vector>

#include "ins_temp_reduce_scatter_mesh_1D_meshchunk_concur.h"
#include "aicpu/ins_temp_reduce_scatter_mesh_1D.h"
#include "cost_model.h"

using namespace ops_hccl;

namespace {

// 构造最小化 OpParam（仅填模板构造所需字段）
OpParam MakeOpParam()
{
    OpParam param{};
    param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    param.DataDes.count = 1024;
    param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
    return param;
}

// 构造 4 rank 通信域
std::vector<std::vector<u32>> MakeSubCommRanks(u32 rankSize = 4)
{
    std::vector<u32> ranks;
    for (u32 i = 0; i < rankSize; i++) {
        ranks.push_back(i);
    }
    return {ranks};
}

// 构造带 portGroupSize 的 ChannelInfo
ChannelInfo MakeChannelInfo(u32 portGroupSize)
{
    ChannelInfo info{};
    info.portGroupSize = portGroupSize;
    return info;
}

} // namespace

// ============================================================
// ScratchSlotBaseOff: 槽位寻址正确性
// ============================================================
TEST(MeshChunkConcurTest, ScratchSlotBaseOffSoleDegeneratesToBase)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    TemplateDataParams p{};
    // sole 参数: stride 全 0 → 退化为 hcclBuffBaseOff
    p.buffInfo.hcclBuffBaseOff = 4096;
    p.outputRepeatStride = 0;
    p.outputSliceStride = 0;
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 0, 0), 4096u);
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 0, 3), 4096u);
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 2, 1), 4096u);
}

TEST(MeshChunkConcurTest, ScratchSlotBaseOffSequenceBlockLayout)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 序列参数: L0=4 slots, block stride = 4*256 = 1024
    TemplateDataParams p{};
    p.buffInfo.hcclBuffBaseOff = 0;
    p.outputRepeatStride = 1024;                                   // L0 * C * dt
    p.outputSliceStride = 256;                                     // C * dt
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 0, 0), 0u);              // block0 slot0
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 0, 1), 256u);            // block0 slot1
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 0, 3), 768u);            // block0 slot3
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 1, 0), 1024u);           // block1 slot0
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 1, 2), 1024 + 512u);     // block1 slot2
    EXPECT_EQ(tmpl->ScratchSlotBaseOff(p, 2, 3), 2 * 1024 + 768u); // block2 slot3
}

// ============================================================
// CalcScratchMultiple: 序列 vs sole 语义区分
// ============================================================
TEST(MeshChunkConcurTest, CalcScratchMultipleSequenceContext)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 序列框内 (INPUT, HCCL_BUFFER) → templateRankSize_
    EXPECT_EQ(tmpl->CalcScratchMultiple(BufferType::INPUT, BufferType::HCCL_BUFFER), 4u);
}

TEST(MeshChunkConcurTest, CalcScratchMultipleSoleContext)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // sole (INPUT, OUTPUT) → templateRankSize_ - 1
    EXPECT_EQ(tmpl->CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT), 3u);
}

// ============================================================
// GetThreadNum: 线程数随通道数扩展
// ============================================================
TEST(MeshChunkConcurTest, GetThreadNumDefaultSingleChannel)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 默认 channelsPerRank_=1: (4-1)*1 = 3(含主线 0, queIdx 范围 [0,2])
    EXPECT_EQ(tmpl->GetThreadNum(), 3u);
}

TEST(MeshChunkConcurTest, GetThreadNumMultiChannel)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 设置 2 通道/对端 (mesh + clos)
    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[3] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    // channelsPerRank_=2: (4-1)*2 = 6(含主线 0, queIdx 范围 [0,5])
    EXPECT_EQ(tmpl->GetThreadNum(), 6u);
}

// ============================================================
// CalcDataSplitByPortGroup: 基类均分 + Concur 带宽加权
// ============================================================
TEST(MeshChunkConcurTest, CalcDataSplitSingleChannelFullChunk)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 1 通道 → 全量数据走该通道
    std::vector<ChannelInfo> channels = {MakeChannelInfo(1)};
    std::vector<u64> elemCount, size, offset;
    ASSERT_EQ(tmpl->CalcDataSplitByPortGroup(1000, 4, channels, elemCount, size, offset), HCCL_SUCCESS);
    EXPECT_EQ(elemCount.size(), 1u);
    EXPECT_EQ(elemCount[0], 1000u);
    EXPECT_EQ(size[0], 4000u);
    EXPECT_EQ(offset[0], 0u);
}

TEST(MeshChunkConcurTest, CalcDataSplitBandwidthWeighted)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 设置 2 通道: mesh(portGroupSize=3) + clos(portGroupSize=8)
    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[3] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    // Concur 子类: level0Weight = rankSize-1 = 3, level1Bandwidth = 8, totalWeight = 11
    std::vector<ChannelInfo> channels = {MakeChannelInfo(3), MakeChannelInfo(8)};
    std::vector<u64> elemCount, size, offset;
    u64 total = 1100; // 选 1100 使切分结果整数
    ASSERT_EQ(tmpl->CalcDataSplitByPortGroup(total, 4, channels, elemCount, size, offset), HCCL_SUCCESS);

    EXPECT_EQ(elemCount.size(), 2u);
    // level0 (mesh): 1100 * 3/11 = 300
    // level1 (clos): 1100 * 8/11 = 800
    EXPECT_EQ(elemCount[0], 300u);
    EXPECT_EQ(elemCount[1], 800u);
    EXPECT_EQ(size[0], 1200u);
    EXPECT_EQ(size[1], 3200u);
    EXPECT_EQ(offset[0], 0u);
    EXPECT_EQ(offset[1], 1200u);
    // 总量守恒
    EXPECT_EQ(elemCount[0] + elemCount[1], total);
}

// ============================================================
// CalcDataSplitByPortGroup: 极小切片防退化(<2K 挂死修复)
// ============================================================
TEST(MeshChunkConcurTest, CalcDataSplitTinySliceBorrowFromLargest)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 2 通道(mesh=3, clos=8), 权重 3/11 vs 8/11: 2 元素时 mesh 加权取整为 0
    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[3] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    std::vector<ChannelInfo> channels = {MakeChannelInfo(3), MakeChannelInfo(8)};
    std::vector<u64> elemCount, size, offset;
    // 原始切分 [0, 2](mesh 取整清零) → 借元素保底每通道 ≥1: [1, 1]
    ASSERT_EQ(tmpl->CalcDataSplitByPortGroup(2, 4, channels, elemCount, size, offset), HCCL_SUCCESS);
    EXPECT_EQ(elemCount.size(), 2u);
    EXPECT_EQ(elemCount[0], 1u);
    EXPECT_EQ(elemCount[1], 1u);
    EXPECT_EQ(size[0], 4u);
    EXPECT_EQ(size[1], 4u);
    EXPECT_EQ(offset[0], 0u);
    EXPECT_EQ(offset[1], 4u);
    // 总量守恒
    EXPECT_EQ(elemCount[0] + elemCount[1], 2u);
}

TEST(MeshChunkConcurTest, CalcDataSplitInsufficientElementsNotSupport)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[3] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    std::vector<ChannelInfo> channels = {MakeChannelInfo(3), MakeChannelInfo(8)};
    std::vector<u64> elemCount, size, offset;
    // 1 元素 < 通道数 2: 任何切分必留空槽(空槽与静态线程/notify 结构不兼容), 干净失败
    EXPECT_EQ(tmpl->CalcDataSplitByPortGroup(1, 4, channels, elemCount, size, offset), HCCL_E_NOT_SUPPORT);
}

TEST(MeshChunkConcurTest, CalcDataSplitZeroSliceNotSupport)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(MakeOpParam(), 0, MakeSubCommRanks(4));

    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[3] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    std::vector<ChannelInfo> channels = {MakeChannelInfo(3), MakeChannelInfo(8)};
    std::vector<u64> elemCount, size, offset;
    // 0 元素 peer 切片(基类小数据按元素均分可产生 0 字节 peer 块): 同空槽问题, 干净失败
    EXPECT_EQ(tmpl->CalcDataSplitByPortGroup(0, 4, channels, elemCount, size, offset), HCCL_E_NOT_SUPPORT);
}

// ============================================================
// CalcRes: 极小数据 host 侧守卫(内核启动前干净失败, 防 350s notify 连环挂)
// ============================================================
TEST(MeshChunkConcurTest, CalcResTinyDataNotSupport)
{
    // 4 rank(3 peer)/stub 双通道: unit 5 元素 → 最小 peer 切片 5/3=1 < 通道数 2 → NOT_SUPPORT
    OpParam param = MakeOpParam();
    param.DataDes.count = 5;
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(param, 0, MakeSubCommRanks(4));
    AlgResourceRequest resRequest{};
    EXPECT_EQ(tmpl->CalcRes(nullptr, param, nullptr, resRequest), HCCL_E_NOT_SUPPORT);
}

// ============================================================
// 尾片支持: 末位分片带尾块(AllReduce 末轮数据量非 rankSize 整数倍; RS 序列执行器恒设 tailSize == sliceSize 不受影响)
// ============================================================
TEST(MeshChunkConcurTest, CalcProcessSizeTailSliceForLastRank)
{
    OpParam param = MakeOpParam();
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1DMeshChunkConcur>(param, 0, MakeSubCommRanks(4));
    TemplateDataParams dataParams{};
    dataParams.sliceSize = 1024;
    dataParams.tailSize = 1024 + 4;
    // 末位 rank 分片取 tailSize, 其余 rank 取 sliceSize
    EXPECT_EQ(tmpl->CalcProcessSize(dataParams, 0), 1024u);
    EXPECT_EQ(tmpl->CalcProcessSize(dataParams, 2), 1024u);
    EXPECT_EQ(tmpl->CalcProcessSize(dataParams, 3), 1028u);
    // tailSize 为 0 时按 sliceSize
    dataParams.tailSize = 0;
    EXPECT_EQ(tmpl->CalcProcessSize(dataParams, 3), 1024u);
}

TEST(MeshChunkConcurTest, CalcTailChunkSizesCoversEverySlice)
{
    // 4 rank, fp32: 3 个普通片 1024B, 末位片 1028B, 各切 3 块
    std::vector<std::vector<uint64_t>> chunkSizes;
    InsTempReduceScatterMesh1DMeshChunkConcur::CalcTailChunkSizes(1024, 1028, 4, 4, chunkSizes);
    ASSERT_EQ(chunkSizes.size(), 4u);
    for (u32 algRank = 0; algRank < 4; algRank++) {
        ASSERT_EQ(chunkSizes[algRank].size(), 3u);
        u64 sum = 0;
        for (u64 size : chunkSizes[algRank]) {
            EXPECT_EQ(size % 4, 0u) << "chunk not aligned to element";
            sum += size;
        }
        EXPECT_EQ(sum, algRank == 3 ? 1028u : 1024u);
    }
    // 1024B/3 无法按 4K 对齐 → 按元素均分: 256 元素 → [344, 340, 340]; 257 元素 → [344, 344, 340]
    EXPECT_EQ(chunkSizes[0], (std::vector<uint64_t>{344, 340, 340}));
    EXPECT_EQ(chunkSizes[3], (std::vector<uint64_t>{344, 344, 340}));
}

TEST(MeshChunkConcurTest, CalcTailChunkSizesAlignedChunks)
{
    // 3 rank, 4K 对齐路径: 普通片 3*8192B 切 2 块, 每块 12288B 恰为 4K 的 3 倍 → [12288, 12288];
    // 末位片多 4096B, 前块仍对齐为 12288B, 末块取余 → [12288, 16384]
    std::vector<std::vector<uint64_t>> chunkSizes;
    InsTempReduceScatterMesh1DMeshChunkConcur::CalcTailChunkSizes(3 * 8192, 3 * 8192 + 4096, 3, 4, chunkSizes);
    ASSERT_EQ(chunkSizes.size(), 3u);
    EXPECT_EQ(chunkSizes[0], (std::vector<uint64_t>{12288, 12288}));
    EXPECT_EQ(chunkSizes[2], (std::vector<uint64_t>{12288, 16384}));
}

TEST(MeshChunkConcurTest, CalcTailChunkSizesEqualsParentChunkingWhenUniform)
{
    // 等长时尾片切块表退化为父类切块结果(与父类 RunReduceScatter 同一口径)
    std::vector<uint64_t> parentChunks;
    InsTempReduceScatterMesh1DMeshChunk::CalcChunkSizes(5 * 8192 + 100, 4, 4, parentChunks);
    std::vector<std::vector<uint64_t>> chunkSizes;
    InsTempReduceScatterMesh1DMeshChunkConcur::CalcTailChunkSizes(5 * 8192 + 100, 5 * 8192 + 100, 5, 4, chunkSizes);
    ASSERT_EQ(chunkSizes.size(), 5u);
    for (u32 algRank = 0; algRank < 5; algRank++) {
        EXPECT_EQ(chunkSizes[algRank], parentChunks);
    }
    // 父类切块: 41060B 切 4 块, 每块 10265B 向下对齐为 8192B, 末块取余 16484B
    EXPECT_EQ(parentChunks, (std::vector<uint64_t>{8192, 8192, 8192, 16484}));
}

// ============================================================
// 轮转分派: 等长且每块元素数不小于通道数才沿用父类轮转, 其余走按块元素数降通道的轮转
// ============================================================
TEST(MeshChunkConcurTest, UseParentRotationDispatch)
{
    // 8 rank, fp32, 每对端 9 条通道: 7 块平均每块至少 9 个元素, 即分片 63 个元素(252 字节)
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(252, 252, 4, 8, 9));
    // tailSize 为 0 视为无尾块
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(252, 0, 4, 8, 9));
    // 等长但分片过小(多轮末轮数据量恰能被 rank 数整除): 走降通道的轮转
    EXPECT_FALSE(InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(248, 248, 4, 8, 9));
    EXPECT_FALSE(InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(4, 4, 4, 8, 9));
    // 末位分片带尾块: 不论大小都走降通道的轮转
    EXPECT_FALSE(InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(40960, 40964, 4, 8, 9));
    // 单 rank 无对端可交换, 沿用父类(提前返回)
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(4, 4, 4, 1, 9));
}

TEST(MeshChunkConcurTest, UseParentRotationMatchesParentChunkSafety)
{
    // 8 rank, 每对端 9 条通道: 沿用父类轮转的充要条件是父类切块的每一块元素数都不小于通道数,
    // 否则父类轮转的通道切分返回 NOT_SUPPORT
    const u32 rankSize = 8;
    const u32 channelsPerRank = 9;
    for (u64 sliceElem = 1; sliceElem <= 300; sliceElem++) {
        std::vector<uint64_t> chunks;
        InsTempReduceScatterMesh1DMeshChunk::CalcChunkSizes(sliceElem * 4, rankSize - 1, 4, chunks);
        ASSERT_EQ(chunks.size(), rankSize - 1);
        uint64_t minChunkElem = chunks[0] / 4;
        for (size_t i = 1; i < chunks.size(); i++) {
            minChunkElem = std::min(minChunkElem, chunks[i] / 4);
        }
        EXPECT_EQ(
            InsTempReduceScatterMesh1DMeshChunkConcur::UseParentRotation(
                sliceElem * 4, sliceElem * 4, 4, rankSize, channelsPerRank),
            minChunkElem >= channelsPerRank)
            << "sliceElem[" << sliceElem << "]";
    }
}

// ============================================================
// 尾块轮转: 对端发来块编号的查找与双方通道数一致性(防止握手不对齐)
// ============================================================
// 与模板轮转相同的对端映射
static u32 RotationPeer(u32 rankSize, u32 stepIdx, u32 myAlgRank, u32 chunkIdx)
{
    u32 nextNum = stepIdx + chunkIdx + 1;
    if (nextNum >= rankSize) {
        nextNum += 1;
    }
    const u32 nextRank = (myAlgRank + nextNum) % rankSize;
    return (2 * myAlgRank - nextRank + rankSize) % rankSize;
}

TEST(MeshChunkConcurTest, FindPeerSendChunkIdxMatchesRotation)
{
    // 2~16 rank: 在每一步、每个块编号下, 查到的对端块编号应使对端恰好把本 rank 作为对端, 且互为配对
    for (u32 rankSize = 2; rankSize <= 16; rankSize++) {
        for (u32 myAlgRank = 0; myAlgRank < rankSize; myAlgRank++) {
            for (u32 stepIdx = 0; stepIdx < rankSize - 1; stepIdx++) {
                for (u32 chunkIdx = 0; chunkIdx < rankSize - 1; chunkIdx++) {
                    const u32 peer = RotationPeer(rankSize, stepIdx, myAlgRank, chunkIdx);
                    const u32 peerChunkIdx = InsTempReduceScatterMesh1DMeshChunkConcur::FindPeerSendChunkIdx(
                        rankSize, stepIdx, myAlgRank, peer);
                    EXPECT_EQ(RotationPeer(rankSize, stepIdx, peer, peerChunkIdx), myAlgRank)
                        << "rankSize[" << rankSize << "] step[" << stepIdx << "] me[" << myAlgRank << "]";
                    EXPECT_LT(peerChunkIdx, rankSize - 1);
                }
            }
        }
    }
}

// 调用生产入口: 返回本次交换使用的通道数
static u32 ExchangeChannelNum(u64 sendChunkElem, u64 recvChunkElem, u32 availChannelNum)
{
    u32 channelNum = 0;
    EXPECT_EQ(
        InsTempReduceScatterMesh1DMeshChunkConcur::CalcExchangeChannelNum(
            sendChunkElem, recvChunkElem, availChannelNum, channelNum),
        HCCL_SUCCESS);
    return channelNum;
}

TEST(MeshChunkConcurTest, ExchangeChannelNumAgreesOnBothSides)
{
    // 各 rank 分片长度不等(末位分片带尾块), 且部分块为 0: 任意一次交换中, 通信双方经生产入口算出的通道数必须相同
    for (u32 rankSize = 2; rankSize <= 16; rankSize++) {
        std::vector<std::vector<uint64_t>> chunkSizes;
        InsTempReduceScatterMesh1DMeshChunkConcur::CalcTailChunkSizes(12, 40, rankSize, 4, chunkSizes);
        const u32 availChannelNum = 9;
        for (u32 myAlgRank = 0; myAlgRank < rankSize; myAlgRank++) {
            for (u32 stepIdx = 0; stepIdx < rankSize - 1; stepIdx++) {
                for (u32 chunkIdx = 0; chunkIdx < rankSize - 1; chunkIdx++) {
                    const u32 peer = RotationPeer(rankSize, stepIdx, myAlgRank, chunkIdx);
                    const u32 peerChunkIdx = InsTempReduceScatterMesh1DMeshChunkConcur::FindPeerSendChunkIdx(
                        rankSize, stepIdx, myAlgRank, peer);
                    // 本 rank 视角: 发送对端分片的 chunkIdx 块, 接收本 rank 分片的 peerChunkIdx 块
                    const u32 mine = ExchangeChannelNum(
                        chunkSizes[peer][chunkIdx], chunkSizes[myAlgRank][peerChunkIdx], availChannelNum);
                    // 对端视角: 发送本 rank 分片的 peerChunkIdx 块, 接收它自己分片的 chunkIdx 块
                    const u32 peers = ExchangeChannelNum(
                        chunkSizes[myAlgRank][peerChunkIdx], chunkSizes[peer][chunkIdx], availChannelNum);
                    EXPECT_EQ(mine, peers) << "rankSize[" << rankSize << "] step[" << stepIdx << "] me[" << myAlgRank
                                           << "] chunk[" << chunkIdx << "]";
                    EXPECT_LE(mine, availChannelNum);
                }
            }
        }
    }
}

TEST(MeshChunkConcurTest, ExchangeChannelNumEmptyChunkAndNoChannel)
{
    u32 channelNum = 99;
    // 仅一方块为空: 保留 1 个通道, 空块一方以 0 字节切片参与握手
    EXPECT_EQ(InsTempReduceScatterMesh1DMeshChunkConcur::CalcExchangeChannelNum(0, 7, 9, channelNum), HCCL_SUCCESS);
    EXPECT_EQ(channelNum, 1u);
    EXPECT_EQ(InsTempReduceScatterMesh1DMeshChunkConcur::CalcExchangeChannelNum(7, 0, 9, channelNum), HCCL_SUCCESS);
    EXPECT_EQ(channelNum, 1u);
    // 两方块均为空: 不发起交换
    EXPECT_EQ(InsTempReduceScatterMesh1DMeshChunkConcur::CalcExchangeChannelNum(0, 0, 9, channelNum), HCCL_SUCCESS);
    EXPECT_EQ(channelNum, 0u);
    // 有数据但无可用通道: 返回 NOT_SUPPORT, 不构造越界的通道视图
    EXPECT_EQ(
        InsTempReduceScatterMesh1DMeshChunkConcur::CalcExchangeChannelNum(5, 5, 0, channelNum), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(channelNum, 0u);
    // 元素数多于通道数时使用全部通道
    EXPECT_EQ(InsTempReduceScatterMesh1DMeshChunkConcur::CalcExchangeChannelNum(100, 200, 9, channelNum), HCCL_SUCCESS);
    EXPECT_EQ(channelNum, 9u);
}

// ============================================================
// 每对端通道数上界: 1 条 mesh 直连 + 8 条 CLOS 绕行
// ============================================================
TEST(MeshChunkConcurTest, MaxChannelsPerPeerConstant)
{
    EXPECT_EQ(InsTempReduceScatterMesh1DMeshChunkConcur::MAX_CHANNELS_PER_PEER, 9u);
}

// ============================================================
// 模板静态属性: props 标识
// ============================================================
TEST(MeshChunkConcurTest, TemplatePropsAlgoType)
{
    // 变体模板报精确类型(同族惯例: MESH_CONCUR/MESH_CHUNK_TWOSHOT 等), 供类型过滤场景对齐
    EXPECT_EQ(InsTempReduceScatterMesh1DMeshChunkConcur::props.algoType, AlgoType::MESH_CHUNK_CONCUR);
}

// ============================================================
// CalcCostCoeff: rankSize 守卫 + A 项(双路分流取 max × 1.39 净系数)
// ============================================================
TEST(MeshChunkConcurTest, CalcCostCoeffRankSizeGuard)
{
    CalcCostCoeffParam param;
    param.rankSize = 1;
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(param).empty());
    param.rankSize = 9;
    EXPECT_TRUE(InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(param).empty());
}

TEST(MeshChunkConcurTest, CalcCostCoeffTermAWeightedMaxAndNetRatio)
{
    // 8p 单机 + phyLevel 提供逐层形态/端口(2 条 CLOS 通道各 4 口) + isPod=true:
    // 锁定 A0(传 isPod)/A1(固定传 false) 的传参约定与 1.39 净系数
    CalcCostCoeffParam param;
    param.rankSize = 8;
    param.dataRatio = 1.0f;
    param.isPod = true;
    param.inputBuffer = BufferType::INPUT;
    param.scratchBuffer = BufferType::HCCL_BUFFER;
    param.phyLevelIdxs = {PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0, PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1};
    param.phyLevelNetTypes = {CommTopo::COMM_TOPO_1DMESH, CommTopo::COMM_TOPO_CLOS};
    param.phyLevelPortNums = {{}, {4, 4}};

    // 期望值与实现走同一 CostModelManager 入口对拍, 锁定分流比/max/净系数/isPod 传参逻辑:
    // mesh 权重 = rankSize-1(7), CLOS = 8 口, A = max(A0, A1) × 1.39
    const u32 level0Bandwidth = 7;
    const int level1PortTotal = 8;
    const float level0Ratio
        = static_cast<float>(level0Bandwidth) / (level0Bandwidth + static_cast<u32>(level1PortTotal));
    float expA0 = 0.0f;
    CostModelManager::Global()->CalcMeshParam(
        param.dataRatio * level0Ratio, CommTopo::COMM_TOPO_1DMESH, 0, param.rankSize, expA0, param.isPod);
    float expA1 = 0.0f;
    CostModelManager::Global()->CalcMeshParam(
        param.dataRatio * (1.0f - level0Ratio), CommTopo::COMM_TOPO_CLOS, level1PortTotal, param.rankSize, expA1,
        false);
    const float expA = std::max(expA0, expA1) * 1.39f;

    auto params = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(param);
    ASSERT_EQ(params.size(), 1u);
    EXPECT_FLOAT_EQ(params[0].A, expA);
    // B: input != scratch → PreCopy 项生效(与实现同一入口对拍)
    float expB = 0.0f;
    CostModelManager::Global()->CalcLocalCopyParams(param.dataRatio, EngineType::AICPU, expB);
    EXPECT_FLOAT_EQ(params[0].B, expB);
    EXPECT_GT(params[0].C, 0.0f);
    EXPECT_GT(params[0].D, 0.0f);
}

TEST(MeshChunkConcurTest, CalcCostCoeffFallbackPortAndZeroPreCopy)
{
    // phyLevel 信息缺失 → level1PortTotal 走 fallback=8, A 与显式 8 口结果逐位一致
    CalcCostCoeffParam explicitParam;
    explicitParam.rankSize = 8;
    explicitParam.dataRatio = 1.0f;
    explicitParam.inputBuffer = BufferType::INPUT;
    explicitParam.scratchBuffer = BufferType::HCCL_BUFFER;
    explicitParam.phyLevelIdxs = {PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0, PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1};
    explicitParam.phyLevelNetTypes = {CommTopo::COMM_TOPO_1DMESH, CommTopo::COMM_TOPO_CLOS};
    explicitParam.phyLevelPortNums = {{}, {4, 4}};
    auto explicitParams = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(explicitParam);
    ASSERT_EQ(explicitParams.size(), 1u);

    CalcCostCoeffParam fallbackParam; // 无 phyLevel 信息且 portNum 为空
    fallbackParam.rankSize = 8;
    fallbackParam.dataRatio = 1.0f;
    fallbackParam.inputBuffer = BufferType::INPUT;
    fallbackParam.scratchBuffer = BufferType::HCCL_BUFFER;
    auto fallbackParams = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(fallbackParam);
    ASSERT_EQ(fallbackParams.size(), 1u);
    EXPECT_FLOAT_EQ(fallbackParams[0].A, explicitParams[0].A);

    // input == scratch(对称内存免 PreCopy) → B = 0
    fallbackParam.inputBuffer = fallbackParam.scratchBuffer;
    auto noPreCopyParams = InsTempReduceScatterMesh1DMeshChunkConcur::CalcCostCoeff(fallbackParam);
    ASSERT_EQ(noPreCopyParams.size(), 1u);
    EXPECT_FLOAT_EQ(noPreCopyParams[0].B, 0.0f);
}

// ============================================================
// Mesh1D GetThreadNum: 线程口径 (R-1)*channelsPerRank+1
// ============================================================
TEST(Mesh1DTest, GetThreadNumDefaultSingleChannel)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1D>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 默认 channelsPerRank_=1: (4-1)*1+1 = 4
    EXPECT_EQ(tmpl->GetThreadNum(), 4u);
}

TEST(Mesh1DTest, GetThreadNumMultiChannel)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1D>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 设置 2 通道/对端
    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[3] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    // channelsPerRank_=2: (4-1)*2+1 = 7
    EXPECT_EQ(tmpl->GetThreadNum(), 7u);
}

TEST(Mesh1DTest, GetThreadNumSingleRank)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1D>(MakeOpParam(), 0, MakeSubCommRanks(1));

    // 单 rank: 无对端，仅主线 1 条
    EXPECT_EQ(tmpl->GetThreadNum(), 1u);
}

TEST(Mesh1DTest, GetThreadNumUnevenChannels)
{
    auto tmpl = std::make_unique<InsTempReduceScatterMesh1D>(MakeOpParam(), 0, MakeSubCommRanks(4));

    // 对端 1 有 2 通道、对端 2/3 只有 1 通道 → channelsPerRank_ = max = 2
    std::map<u32, std::vector<ChannelInfo>> channelMap;
    channelMap[1] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    channelMap[2] = {MakeChannelInfo(3)};
    channelMap[3] = {MakeChannelInfo(3)};
    ASSERT_EQ(tmpl->SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    // (4-1)*2+1 = 7（线程按最大值申请，per-peer 截断在 RunReduceScatter 做）
    EXPECT_EQ(tmpl->GetThreadNum(), 7u);
}

TEST(Mesh1DTest, DpuSequenceLimitsPeerCountButRetainsThreadsPerChannel)
{
    constexpr u32 rankCount = 35;
    constexpr u32 slaveThreadCount = 16 * 2;
    constexpr char algName[] = "DpuReduceScatterSequenceMeshMesh";
    auto param = MakeOpParam();
    std::copy_n(algName, sizeof(algName), param.algName);
    InsTempReduceScatterMesh1D grouped(param, 0, MakeSubCommRanks(rankCount));
    InsTempReduceScatterMesh1D ungrouped(MakeOpParam(), 0, MakeSubCommRanks(rankCount));
    std::map<u32, std::vector<ChannelInfo>> channelMap;
    for (u32 peer = 1; peer < rankCount; ++peer) {
        channelMap[peer] = {MakeChannelInfo(3), MakeChannelInfo(8)};
    }
    ASSERT_EQ(grouped.SetchannelsPerRank(channelMap), HCCL_SUCCESS);
    ASSERT_EQ(ungrouped.SetchannelsPerRank(channelMap), HCCL_SUCCESS);

    AlgResourceRequest request{};
    ASSERT_EQ(grouped.GetRes(request), HCCL_SUCCESS);
    EXPECT_EQ(grouped.GetThreadNum(), slaveThreadCount + 1);
    EXPECT_EQ(request.slaveThreadNum, slaveThreadCount);
    EXPECT_EQ(request.notifyNumOnMainThread, slaveThreadCount);
    EXPECT_EQ(request.notifyNumPerThread, std::vector<u32>(slaveThreadCount, 1));
    EXPECT_EQ(ungrouped.GetThreadNum(), (rankCount - 1) * 2 + 1);
}

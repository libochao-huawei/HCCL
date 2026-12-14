/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aiv_communication_base_v2.h"

using namespace AscendC;

template <typename T, typename ExtraArgsT>
class AivAlltoAllVMesh1D : public AivCommBase {
    static constexpr uint64_t A2AV_PIPE_CHUNK_BYTES = 128 * 1024;
    static constexpr uint64_t A2AV_PIPE_CHUNK_ELEMS = A2AV_PIPE_CHUNK_BYTES / sizeof(T);
    // 双缓冲拷贝
    static constexpr uint32_t A2AV_PIPE_BUF_NUM = 2;
    static constexpr uint32_t A2AV_PIPE_TILE_BYTES = UB_MAX_DATA_SIZE / A2AV_PIPE_BUF_NUM;
    // 每个 ping/pong 半区 4MB，chunk flag 从半区 +1MB 起，可用 3MB；k*coreCount_ 不得超过该槽位数，
    // 否则会踩到 BASE_FLAG 起 BarrierAll 的标记区
    static constexpr uint64_t A2AV_CHUNK_FLAG_SLOTS = (FLAG2_OFFSET - 2 * FLAG1_OFFSET) / FLAG_SIZE;

public:
    __aicore__ inline AivAlltoAllVMesh1D() {}

    __aicore__ inline void InitCoreInfo(ExtraArgsT& extraArgs, uint64_t processedDataCount, uint64_t currDataCount)
    {
        // 发送数据的编排
        uint64_t sendCountThisLoop = 0;
        uint64_t sendDisplThisLoop = extraArgs.sendDispls[targetRank_] + extraArgs.sendCounts[targetRank_];
        if (extraArgs.sendCounts[targetRank_] > processedDataCount) {
            sendCountThisLoop = min(currDataCount, extraArgs.sendCounts[targetRank_] - processedDataCount);
            sendDisplThisLoop = extraArgs.sendDispls[targetRank_] + processedDataCount;
        }
        uint64_t dataPerCore = sendCountThisLoop / coreNumPerRank_; // 数据量很少的时候，dataPerCore为0
        uint64_t remainder = sendCountThisLoop % coreNumPerRank_;
        // 数据对不齐的情况
        uint64_t innerDispls = 0;
        if (coreIndex_ < remainder) { // 这部分核需要多处理一个数据
            innerDispls = coreIndex_ * dataPerCore + coreIndex_;
            sendCurCount_ = dataPerCore + 1;
        } else {
            innerDispls = coreIndex_ * dataPerCore + remainder;
            sendCurCount_ = dataPerCore;
        }
        sendInputOffset_ = input_ + (sendDisplThisLoop + innerDispls) * sizeof(T);
        sendOutputOffset_ = reinterpret_cast<uint64_t>(myGmIn_)
                            + (targetRank_ * cclBufferCountPerRank_ + innerDisplsForCcl_) * sizeof(T);

        // 接收数据的编排
        uint64_t recvCountThisLoop = 0;
        uint64_t recvDisplThisLoop = extraArgs.recvDispls[targetRank_] + extraArgs.recvCounts[targetRank_];
        if (extraArgs.recvCounts[targetRank_] > processedDataCount) {
            recvCountThisLoop = min(currDataCount, extraArgs.recvCounts[targetRank_] - processedDataCount);
            recvDisplThisLoop = extraArgs.recvDispls[targetRank_] + processedDataCount;
        }
        dataPerCore = recvCountThisLoop / coreNumPerRank_;
        remainder = recvCountThisLoop % coreNumPerRank_;
        if (coreIndex_ < remainder) { // 这部分核需要多处理一个数据
            innerDispls = coreIndex_ * dataPerCore + coreIndex_;
            recvCurCount_ = dataPerCore + 1;
        } else {
            innerDispls = coreIndex_ * dataPerCore + remainder;
            recvCurCount_ = dataPerCore;
        }
        recvInputOffset_ = reinterpret_cast<uint64_t>(GetGmIn(targetRank_))
                           + (rank_ * cclBufferCountPerRank_ + innerDisplsForCcl_) * sizeof(T);
        recvOutputOffset_ = output_ + (recvDisplThisLoop + innerDispls) * sizeof(T);
    }

    __aicore__ inline uint64_t ChunkSlot(uint64_t k, uint64_t gridIdx)
    {
        return (FLAG1_OFFSET / FLAG_SIZE) + k * coreCount_ + gridIdx;
    }

    // chunk 数据就绪标记值：loop 0 用本 op 唯一的 curTag_，之后逐轮在 curTag_ 与 0 之间交替。
    // 标记写入后不复位，交替可保证同一位置上一轮残留值与本轮必不相同，避免本轮误判上一轮标记。
    __aicore__ inline int32_t ChunkTag(uint64_t loop) const
    {
        return (loop % 2 == 0) ? static_cast<int32_t>(curTag_) : 0;
    }

    __aicore__ inline void ProduceChunk(uint64_t loop, uint64_t k, uint64_t kMaxSend, uint64_t chunkElems)
    {
        if (sendCurCount_ == 0 || k >= kMaxSend) {
            return;
        }
        uint64_t off = k * chunkElems;
        uint64_t cnt = (sendCurCount_ - off > chunkElems) ? chunkElems : (sendCurCount_ - off);
        AIV_CP_GM2GM_HINT(
            T, A2AV_PIPE_BUF_NUM, A2AV_PIPE_TILE_BYTES, (__gm__ T*)(sendOutputOffset_ + off * sizeof(T)),
            (__gm__ T*)(sendInputOffset_ + off * sizeof(T)), cnt, AIV_STAGE_STORE_L2_HINT);
        PipeBarrier<PIPE_ALL>();
        Record(targetRank_, ChunkSlot(k, rank_ * coreNumPerRank_ + coreIndex_), ChunkTag(loop));
    }

    __aicore__ inline void ConsumeChunk(uint64_t loop, uint64_t k, uint64_t kMaxRecv, uint64_t chunkElems)
    {
        if (recvCurCount_ == 0 || k >= kMaxRecv) {
            return;
        }
        // 数据就绪标记落本 rank 的 flag 区（由对端 Record 写入），下标按「源 rank*cpr + 本核序号」编排
        WaitFlag(rank_, ChunkSlot(k, blockIdx_), ChunkTag(loop));
        uint64_t off = k * chunkElems;
        uint64_t cnt = (recvCurCount_ - off > chunkElems) ? chunkElems : (recvCurCount_ - off);
        AIV_CP_GM2GM_HINT(
            T, A2AV_PIPE_BUF_NUM, A2AV_PIPE_TILE_BYTES, (__gm__ T*)(recvOutputOffset_ + off * sizeof(T)),
            (__gm__ T*)(recvInputOffset_ + off * sizeof(T)), cnt, AIV_OUT_STORE_L2_HINT);
        PipeBarrier<PIPE_ALL>();
    }

    // loop ack的握手值： 0 = 对端已读走， 非0 = 轮次计数（loop + 1）
    static constexpr int32_t LOOP_ACK_IDLE = 0;

    __aicore__ inline uint64_t LoopAckWriteSlot() const { return rank_ * coreNumPerRank_ + coreIndex_; }

    __aicore__ inline void WaitLoopAck(uint64_t loop)
    {
        WaitFlag(rank_, blockIdx_, (loop == 0) ? static_cast<uint32_t>(curTag_) : static_cast<uint32_t>(loop));
        Record(rank_, blockIdx_, LOOP_ACK_IDLE);
    }

    __aicore__ inline void RecordLoopAck(uint64_t loop)
    {
        const uint64_t slot = LoopAckWriteSlot();
        WaitFlag(targetRank_, slot, LOOP_ACK_IDLE);
        Record(targetRank_, slot, loop + 1);
    }

    // 控核初始化：一核多 rank 映射 + per-rank 初始握手
    // 顺序：先初始化对端 C 区(data-ready)为 curTag_ → 等对端初始化本 rank 的 C 区 → 再初始化对端 P 区(ack)。
    // C 区必须先就绪为非0：CONSUME 的 WaitFlag(tag=loop=0) 会被残留0误匹配。
    // P 区由 PRODUCE 的 WaitFlag(tag=curTag_, per-op唯一) 保证，无需单独 Wait。
    // P 区初始化必须在 Wait(C) 之后：Record(对端P) 会释放对端 PRODUCE(把本 rank 的 C 区写0)，
    // 若在 Wait(C) 之前，本 rank 的 C 区被写0，Wait(C,curTag_) 永远等不到 → 死锁。
    __aicore__ inline void InitCtrlCore()
    {
        rankNumPerCore_ = (rankSize_ + numBlocks_ - 1) / numBlocks_; // 一核负责的 rank 数(ceil)
        for (uint32_t idx = 0; idx < rankNumPerCore_; idx++) {
            uint32_t dstRank = blockIdx_ * rankNumPerCore_ + idx;
            if (dstRank >= rankSize_) {
                break;
            }
            Record(dstRank, rank_ + rankSize_, curTag_); // 1. 初始化对端 C 区 [dstRank][rank_+rankSize]
        }
        for (uint32_t idx = 0; idx < rankNumPerCore_; idx++) {
            uint32_t dstRank = blockIdx_ * rankNumPerCore_ + idx;
            if (dstRank >= rankSize_) {
                break;
            }
            WaitFlag(rank_, dstRank + rankSize_, curTag_); // 2. 等对端初始化本 rank 的 C 区为 curTag_
        }
        for (uint32_t idx = 0; idx < rankNumPerCore_; idx++) {
            uint32_t dstRank = blockIdx_ * rankNumPerCore_ + idx;
            if (dstRank >= rankSize_) {
                break;
            }
            Record(dstRank, rank_, curTag_); // 3. 初始化对端 P 区 [dstRank][rank_]，释放对端 PRODUCE
        }
    }

    // 控核每轮：两阶段（先全部 put，再全部 get），flag 用 per-rank 两区
    __aicore__ inline void
    ProduceConsumeCtrlCore(uint64_t loop, ExtraArgsT& extraArgs, uint64_t processedDataCount, uint64_t currDataCount)
    {
        // PRODUCE：本核负责的每个 dstRank，input 本轮 chunk -> myGmIn_[dstRank 区]
        for (uint32_t idx = 0; idx < rankNumPerCore_; idx++) {
            uint32_t dstRank = blockIdx_ * rankNumPerCore_ + idx;
            if (dstRank >= rankSize_) {
                break;
            }
            sendCurCount_ = 0;
            if (extraArgs.sendCounts[dstRank] > processedDataCount) {
                sendCurCount_ = min(currDataCount, extraArgs.sendCounts[dstRank] - processedDataCount);
            }
            if (sendCurCount_ == 0) { // 与多核 Producer 一致
                continue;
            }
            uint32_t ackTag = loop;
            if (loop == 0) {
                ackTag = curTag_; // 等对端上一轮 ack
            }
            WaitFlag(rank_, dstRank, ackTag); // P 区 [rank_][dstRank]
            uint64_t sendDisplThisLoop = extraArgs.sendDispls[dstRank] + processedDataCount;
            sendInputOffset_ = input_ + sendDisplThisLoop * sizeof(T);
            sendOutputOffset_ = reinterpret_cast<uint64_t>(myGmIn_) + dstRank * cclBufferCountPerRank_ * sizeof(T);
            AIV_CP_GM2GM_HINT(
                T, A2AV_PIPE_BUF_NUM, A2AV_PIPE_TILE_BYTES, (__gm__ T*)sendOutputOffset_, (__gm__ T*)sendInputOffset_,
                sendCurCount_, AIV_STAGE_STORE_L2_HINT);
            PipeBarrier<PIPE_ALL>();
            Record(dstRank, rank_ + rankSize_, loop); // C 区 [dstRank][rank_+rankSize] = data-ready
        }
        // CONSUME：本核负责的每个 dstRank，GetGmIn(dstRank)[rank_ 区] -> output
        for (uint32_t idx = 0; idx < rankNumPerCore_; idx++) {
            uint32_t dstRank = blockIdx_ * rankNumPerCore_ + idx;
            if (dstRank >= rankSize_) {
                break;
            }
            recvCurCount_ = 0;
            if (extraArgs.recvCounts[dstRank] > processedDataCount) {
                recvCurCount_ = min(currDataCount, extraArgs.recvCounts[dstRank] - processedDataCount);
            }
            if (recvCurCount_ == 0) { // 与多核 Consumer 一致
                continue;
            }
            WaitFlag(rank_, dstRank + rankSize_, loop); // C 区 [rank_][dstRank+rankSize] = data-ready
            uint64_t recvDisplThisLoop = extraArgs.recvDispls[dstRank] + processedDataCount;
            recvInputOffset_
                = reinterpret_cast<uint64_t>(GetGmIn(dstRank)) + rank_ * cclBufferCountPerRank_ * sizeof(T);
            recvOutputOffset_ = output_ + recvDisplThisLoop * sizeof(T);
            AIV_CP_GM2GM_HINT(
                T, A2AV_PIPE_BUF_NUM, A2AV_PIPE_TILE_BYTES, (__gm__ T*)recvOutputOffset_, (__gm__ T*)recvInputOffset_,
                recvCurCount_, AIV_OUT_STORE_L2_HINT);
            PipeBarrier<PIPE_ALL>();
            Record(dstRank, rank_, loop + 1); // P 区 [dstRank][rank_] = ack
        }
    }

    __aicore__ inline void CalcLoopInfo(ExtraArgsT& extraArgs, uint64_t& maxSendOrRecvDataCount, uint64_t& loopTimes)
    {
        maxSendOrRecvDataCount = 0;
        for (uint64_t i = 0; i < rankSize_; i++) {
            maxSendOrRecvDataCount = max(maxSendOrRecvDataCount, extraArgs.sendCounts[i]);
            maxSendOrRecvDataCount = max(maxSendOrRecvDataCount, extraArgs.recvCounts[i]);
        }
        // 每张卡的loopTimes可能是不一样的
        loopTimes = maxSendOrRecvDataCount / cclBufferCountPerRank_
                    + static_cast<uint64_t>(maxSendOrRecvDataCount % cclBufferCountPerRank_ != 0);
    }

    __aicore__ inline void ProcessCtrlCore(uint64_t len, uint32_t sliceId, ExtraArgsT& extraArgs)
    {
        curTag_ = (static_cast<uint32_t>(tag_) << AIV_TAG_MOVE_RIGHT_BITS) | (sliceId & LOW_16_BITS);
        cclBufferCountPerRank_ = len;

        InitCtrlCore();

        uint64_t maxSendOrRecvDataCount = 0;
        uint64_t loopTimes = 0;
        CalcLoopInfo(extraArgs, maxSendOrRecvDataCount, loopTimes);

        uint64_t processedDataCount = 0;
        for (uint64_t loop = 0; loop < loopTimes; loop++) {
            uint64_t currDataCount
                = (loop == loopTimes - 1) ? maxSendOrRecvDataCount - processedDataCount : cclBufferCountPerRank_;
            ProduceConsumeCtrlCore(loop, extraArgs, processedDataCount, currDataCount);
            SyncAll<true>();
            processedDataCount += currDataCount;
        }
    }

    __aicore__ inline void Process(uint64_t len, uint32_t sliceId, ExtraArgsT& extraArgs)
    {
        curTag_ = (static_cast<uint32_t>(tag_) << AIV_TAG_MOVE_RIGHT_BITS) | (sliceId & LOW_16_BITS);
        cclBufferCountPerRank_ = len;

        // 多核一 rank 路径
        coreNumPerRank_ = numBlocks_ / rankSize_;
        coreCount_ = coreNumPerRank_ * rankSize_;
        if (blockIdx_ >= coreCount_) { // 负责每个rank的核数相同，方便读写都能并行
            return;
        }
        targetRank_ = blockIdx_ / coreNumPerRank_; // 每个核负责哪个rank的数据
        coreIndex_
            = (blockIdx_ - (targetRank_ * coreNumPerRank_)) % coreNumPerRank_; // 每个核在当前coreNumPerRank_里面的排序

        uint64_t dataPerCore = cclBufferCountPerRank_ / coreNumPerRank_;
        uint64_t remainder = cclBufferCountPerRank_ % coreNumPerRank_;
        if (coreIndex_ < remainder) { // 这部分核需要多处理一个数据
            innerDisplsForCcl_ = coreIndex_ * dataPerCore + coreIndex_;
        } else {
            innerDisplsForCcl_ = coreIndex_ * dataPerCore + remainder;
        }

        // loop ack区的初始化
        Record(targetRank_, rank_ * coreNumPerRank_ + coreIndex_, curTag_);

        uint64_t maxSendOrRecvDataCount = 0;
        uint64_t loopTimes = 0;
        CalcLoopInfo(extraArgs, maxSendOrRecvDataCount, loopTimes);

        uint64_t processedDataCount = 0;
        for (uint64_t loop = 0; loop < loopTimes; loop++) {
            uint64_t currDataCount
                = (loop == loopTimes - 1) ? maxSendOrRecvDataCount - processedDataCount : cclBufferCountPerRank_;
            InitCoreInfo(extraArgs, processedDataCount, currDataCount);
            // chunk flag 按 k*coreCount_ 编址，槽位数受 ping/pong 半区容量限制；数据量大时放大 chunk，
            // 保证 kMax ≤ A2AV_CHUNK_FLAG_SLOTS/coreCount_。pair 两侧的 send/recv 计数相同，chunk 必然一致
            uint64_t chunkElems = A2AV_PIPE_CHUNK_ELEMS;
            const uint64_t maxChunks = A2AV_CHUNK_FLAG_SLOTS / coreCount_;
            const uint64_t maxCurCount = (sendCurCount_ > recvCurCount_) ? sendCurCount_ : recvCurCount_;
            if (maxCurCount > maxChunks * chunkElems) {
                chunkElems = (maxCurCount + maxChunks - 1) / maxChunks;
            }
            uint64_t kMaxSend = (sendCurCount_ + chunkElems - 1) / chunkElems;
            uint64_t kMaxRecv = (recvCurCount_ + chunkElems - 1) / chunkElems;
            uint64_t kMax = (kMaxSend > kMaxRecv) ? kMaxSend : kMaxRecv;
            // 各 rank 的 loopTimes 由本 rank counts 的 max 决定，可能不一致；空闲 pair 若仍无条件收发 ack，
            // 会永远等不到对端在其更少轮次里不存在的 ack。pair 本轮无数据时两侧判定一致（我的 send ↔ 对端 recv、
            // 我的 recv ↔ 对端 send），且 counts 单调不增，跳过不会破坏后续轮次的 ack 顺序
            const bool pairActive = (sendCurCount_ > 0 || recvCurCount_ > 0);
            if (pairActive) {
                WaitLoopAck(loop);
            }
            for (uint64_t k = 0; k < kMax; ++k) {
                ProduceChunk(loop, k, kMaxSend, chunkElems);
                ConsumeChunk(loop, k, kMaxRecv, chunkElems);
            }
            if (pairActive) {
                RecordLoopAck(loop);
            }
            processedDataCount += currDataCount;
        }
    }

    uint32_t coreCount_;
    uint32_t coreNumPerRank_;
    uint32_t targetRank_;
    uint32_t coreIndex_;
    uint32_t rankNumPerCore_;
    uint64_t sendInputOffset_;
    uint64_t sendOutputOffset_;
    uint64_t sendCurCount_;
    uint64_t recvInputOffset_;
    uint64_t recvOutputOffset_;
    uint64_t recvCurCount_;
    uint64_t cclBufferCountPerRank_;
    uint64_t innerDisplsForCcl_;
};

template <typename T, typename ExtraArgsT>
__aicore__ inline void AivAlltoAllVV2Mesh1D(KERNEL_ARGS_DEF, ExtraArgsT& extraArgs)
{
    AivAlltoAllVMesh1D<T, ExtraArgsT> op;
    op.Init(KERNEL_CLASS_INIT, true);
    if (op.IsFirstOP(sliceId)) {
        op.BarrierForFirstOP();
    }
    if (numBlocks >= rankSize) {
        op.Process(len, sliceId, extraArgs);
    } else {
        op.ProcessCtrlCore(len, sliceId, extraArgs);
    }
    op.BarrierAll();
    op.TailCounter();
}

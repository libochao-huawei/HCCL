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

template <typename T>
class AivAlltoAllMesh1D : public AivCommBase {
    // 每个 ping/pong 半区 4MB，chunk flag 从半区 +1MB 起，可用 3MB；k*coreNum_ 不得超过该槽位数，
    // 否则会踩到 BASE_FLAG 起 BarrierAll 的标记区
    static constexpr uint64_t A2A_CHUNK_FLAG_SLOTS = (FLAG2_OFFSET - 2 * FLAG1_OFFSET) / FLAG_SIZE;

public:
    __aicore__ inline AivAlltoAllMesh1D() {}

    __aicore__ inline void InitCommon(uint32_t sliceId)
    {
        dataSize_ = len_ * sizeof(T);
        coreIdx_ = blockIdx_;
        coreNum_ = numBlocks_;
        curTag_ = (static_cast<uint32_t>(tag_) << AIV_TAG_MOVE_RIGHT_BITS) | (sliceId & LOW_16_BITS);
    }

    __aicore__ inline void Process()
    {
        uint64_t smallDataSize = 512 * 1024;
        if (numBlocks_ < rankSize_ || dataSize_ <= smallDataSize) {
            ProcessMultiRank();
        } else {
            ProcessMultiCore();
        }
    }

    // 本轮总数据量（字节）= 每片长度 * rankSize_，与 host 侧 param.inputSize 同量纲（两处门禁必须同步）。
    __aicore__ inline uint64_t TotalDataBytes() const { return dataSize_ * static_cast<uint64_t>(rankSize_); }

    // 小档 push：总量 <= 512KB 时对称专属开销省不掉，kernel 与 host 都不放行。
    __aicore__ inline bool SymSmallPush() const
    {
        return (symOutEnable_ == 1) && (dataSize_ <= DATA_LIMIT) && (TotalDataBytes() > SYM_FALLBACK_TOTAL_BYTES);
    }

    // 大档 pull：无跨 rank flag，入口/出口 BarrierAll 收口。
    __aicore__ inline bool SymLargePull() const
    {
        return (symInEnable_ == 1) && (symOutEnable_ == 1) && (dataSize_ > DATA_LIMIT);
    }

    __aicore__ inline void ProcessSym()
    {
        if (dataSize_ <= DATA_LIMIT) {
            const uint64_t mySymOut = reinterpret_cast<uint64_t>(GetGmSymOut(rank_));
            symLoopOutOffset_ = (output_ >= mySymOut) ? (output_ - mySymOut) : 0;
            ProcessSymSmall();
            return;
        }
        const uint64_t mySymIn = reinterpret_cast<uint64_t>(GetGmSymIn(rank_));
        symLoopInOffset_ = (input_ >= mySymIn) ? (input_ - mySymIn) : 0;
        ProcessSymLargePull();
    }

    // 核数先收敛到 A2A_SYM_MAX_CORES_PER_RANK * rankSize；nb < rankSize 时一核多 rank 整片读，
    // 否则每对端 nb/rankSize 个核再 SplitDataStagger 错相位均分；每核 SYM_PULL_BUF_NUM 块深流水。
    __aicore__ inline void ProcessSymLargePull()
    {
        const uint32_t rs = static_cast<uint32_t>(rankSize_);
        const uint32_t nbAll = static_cast<uint32_t>(numBlocks_);
        const uint32_t nb = (nbAll < (A2A_SYM_MAX_CORES_PER_RANK * rs)) ? nbAll : (A2A_SYM_MAX_CORES_PER_RANK * rs);
        if (blockIdx_ >= nb) {
            return; // 收敛后多余核空闲，仍参与出口 BarrierAll
        }
        if (nb < rs) {
            uint32_t startRank = 0;
            uint32_t rankNum = 0;
            RankSegment(startRank, rankNum);
            for (uint32_t r = startRank; r < startRank + rankNum; ++r) {
                PullSlice(r, 0, len_);
            }
            return;
        }
        const uint32_t coresPerRank = nb / rs;
        const uint32_t dstRank = blockIdx_ / coresPerRank;
        if (dstRank >= rs) {
            return; // nb 不是 rs 整数倍时，尾部零头核空闲
        }
        const uint32_t idxInRank = blockIdx_ % coresPerRank;
        uint64_t sliceOffset = 0;
        uint64_t sliceCount = 0;
        SplitDataStagger(len_, coresPerRank, idxInRank, sliceOffset, sliceCount);
        if (sliceCount == 0) {
            return;
        }
        const uint64_t src = reinterpret_cast<uint64_t>(GetGmSymIn(dstRank)) + symLoopInOffset_
                             + static_cast<uint64_t>(rank_) * inputSliceStride_ + sliceOffset * sizeof(T);
        const uint64_t dst = output_ + static_cast<uint64_t>(dstRank) * outputSliceStride_ + sliceOffset * sizeof(T);
        PullRange<SYM_PULL_BUF_NUM, SYM_PULL_TILE_BYTES>(src, dst, sliceCount);
    }

private:
    static constexpr uint64_t A2A_DMA_PHASE_BYTES = 256;
    static constexpr uint64_t SYM_FALLBACK_TOTAL_BYTES = 512ULL * 1024;

    // 按 rank 分段：任意核数都覆盖全部 rank 且互不重叠，每个 rank 只落到一个核，
    // 挂在该 rank 上的 flag 因此单写单读；超出 numBlocks_ 的 SK 空闲核不参与 flag 收发
    __aicore__ inline void RankSegment(uint32_t& startRank, uint32_t& rankNum) const
    {
        const uint32_t nb = static_cast<uint32_t>(numBlocks_);
        if (blockIdx_ >= nb) {
            startRank = 0;
            rankNum = 0;
            return;
        }
        const uint32_t perCoreRankNum = static_cast<uint32_t>(rankSize_) / nb;
        const uint32_t remainRankNum = static_cast<uint32_t>(rankSize_) % nb;
        rankNum = (blockIdx_ < remainRankNum) ? perCoreRankNum + 1U : perCoreRankNum;
        startRank = (blockIdx_ < remainRankNum) ? (perCoreRankNum + 1U) * blockIdx_ :
                                                  perCoreRankNum * blockIdx_ + remainRankNum;
    }

    // 大档 pull 的每对端核数上限：限制单对端并发远端读的路数。
    static constexpr uint32_t A2A_SYM_MAX_CORES_PER_RANK = 4U;
    // 大档 pull 的 UB 双缓冲：SYM_PULL_BUF_NUM × SYM_PULL_TILE_BYTES = 2 × 97280B = 194560B，
    // 正好铺满 inOutQue；事件 ID 只有 EVENT_ID0..7，故 BufNum <= 8。
    static constexpr uint32_t SYM_PULL_BUF_NUM = 2U;
    static constexpr uint32_t SYM_PULL_TILE_BYTES = 97280U;

    template <uint32_t TileBytes>
    __aicore__ inline uint64_t
    IssueReadTile(const LocalTensor<T>& ubBuf, uint64_t srcAddr, uint64_t off, uint64_t left, uint32_t slot)
    {
        constexpr uint32_t tileElem = TileBytes / sizeof(T);
        const uint64_t n = (left > tileElem) ? tileElem : left;
        const uint64_t addr = srcAddr + off * sizeof(T);
        GlobalTensor<T> gSrc;
        gSrc.SetGlobalBuffer((__gm__ T*)addr, static_cast<uint32_t>(n));
        DataCopyGM2UBByAddr(ubBuf[tileElem * slot], gSrc, static_cast<uint32_t>(n), addr);
        AscendC::SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + slot);
        return n;
    }

    // 写的是用户 output，OP 内无人再读这份数据：NOTALLOC_CLEAN 不分配 L2，把容量让给 staging 与 input。
    template <uint32_t TileBytes>
    __aicore__ inline uint64_t
    IssueWriteTile(const LocalTensor<T>& ubBuf, uint64_t dstAddr, uint64_t off, uint64_t left, uint32_t slot)
    {
        constexpr uint32_t tileElem = TileBytes / sizeof(T);
        const uint64_t n = (left > tileElem) ? tileElem : left;
        const uint64_t addr = dstAddr + off * sizeof(T);
        GlobalTensor<T> gDst;
        gDst.SetGlobalBuffer((__gm__ T*)addr, static_cast<uint32_t>(n));
        DataCopyUB2GMHint(gDst, ubBuf[tileElem * slot], static_cast<uint32_t>(n), AIV_OUT_STORE_L2_HINT);
        AscendC::SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + slot); // 写事件从 EVENT_ID4 起，与读事件错开
        return n;
    }

    // 单核把 [srcAddr, srcAddr + count*sizeof(T)) 搬到 dstAddr，BufNum 块深流水。
    // 事件 ID：读 EVENT_ID0+slot、写 EVENT_ID4+slot；跨 pipe pair 复用同一 ID 安全。
    template <uint32_t BufNum, uint32_t TileBytes>
    __aicore__ inline void PullRange(uint64_t srcAddr, uint64_t dstAddr, uint64_t count)
    {
        static_assert(BufNum * TileBytes <= 194560U, "PullRange: inOutQue budget is 194560B");
        static_assert(BufNum <= 8U, "PullRange: event id budget is EVENT_ID0..7");
        if (count == 0) {
            return;
        }
        LocalTensor<T> ubBuf = inOutQue.AllocTensor<T>();
        uint64_t pDone = 0;
        for (uint32_t issued = 0; (issued < BufNum) && (pDone < count); ++issued) {
            pDone += IssueReadTile<TileBytes>(ubBuf, srcAddr, pDone, count - pDone, issued);
        }
        uint64_t cDone = 0;
        uint32_t usedMask = 0;
        for (uint32_t idx = 0; cDone < count; ++idx) {
            const uint32_t slot = idx % BufNum;
            AscendC::WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0 + slot);
            cDone += IssueWriteTile<TileBytes>(ubBuf, dstAddr, cDone, count - cDone, slot);
            usedMask |= (1U << slot);
            if (pDone < count) { // 回填：该缓冲的本地写完成后才能复用
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + slot);
                usedMask &= ~(1U << slot);
                pDone += IssueReadTile<TileBytes>(ubBuf, srcAddr, pDone, count - pDone, slot);
            }
        }
        for (uint32_t slot = 0; slot < BufNum; ++slot) {
            if ((usedMask & (1U << slot)) != 0U) {
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID4 + slot);
            }
        }
        inOutQue.FreeTensor(ubBuf);
    }

    // 远端地址 = 对端对称窗口基址 + 窗口内偏移（input_ - GetGmSymIn(rank_)），不经过 cclBuffer staging。
    __aicore__ inline void PullSlice(uint32_t dstRank, uint64_t offset, uint64_t count)
    {
        const uint64_t src = reinterpret_cast<uint64_t>(GetGmSymIn(dstRank)) + symLoopInOffset_
                             + static_cast<uint64_t>(rank_) * inputSliceStride_ + offset * sizeof(T);
        const uint64_t dst = output_ + static_cast<uint64_t>(dstRank) * outputSliceStride_ + offset * sizeof(T);
        PullRange<SYM_PULL_BUF_NUM, SYM_PULL_TILE_BYTES>(src, dst, count);
    }

    __aicore__ inline void PushSlice(uint32_t dstRank)
    {
        const uint64_t src = input_ + static_cast<uint64_t>(dstRank) * inputSliceStride_;
        const uint64_t dst = reinterpret_cast<uint64_t>(GetGmSymOut(dstRank)) + symLoopOutOffset_
                             + static_cast<uint64_t>(rank_) * outputSliceStride_;
        CpGM2GM((__gm__ T*)dst, (__gm__ T*)src, len_);
    }

    // 小档（<= DATA_LIMIT）：不需要入口 ready 握手，只用出口 ack 槽位 [rankSize, 2*rankSize)。
    // 正确性依赖「一片一核、整片一次写」；若改成多核拆写，必须加回 SyncAll<true>()，否则对端会在半片数据上收到 ack。
    __aicore__ inline void ProcessSymSmall()
    {
        uint32_t startRank = 0;
        uint32_t rankNum = 0;
        RankSegment(startRank, rankNum);
        const uint32_t endRank = startRank + rankNum;
        const uint32_t myRank = static_cast<uint32_t>(rank_);
        const uint32_t ackBase = static_cast<uint32_t>(rankSize_);
        for (uint32_t r = startRank; r < endRank; ++r) {
            PushSlice(r);
        }
        // 只排空写管道：数据落到对端 HBM 就能发 ack，不排空全部 pipe
        pipe_barrier(PIPE_MTE3);
        for (uint32_t r = startRank; r < endRank; ++r) {
            if (r != myRank) {
                Record(r, ackBase + myRank, curTag_);
            }
        }
        for (uint32_t r = startRank; r < endRank; ++r) {
            if (r != myRank) {
                WaitFlag(myRank, ackBase + r, curTag_);
            }
        }
    }

    __aicore__ inline void ProcessMultiCore()
    {
        uint32_t dstRank = 0;
        uint32_t coresForDstRank = 0;
        uint32_t coreIdxForDstRank = 0;
        uint32_t coreNumPerDstRank = 0;
        // 下发核数由上层框架保证符合控核公式，算子内不校验
        coreNumPerDstRank = coreNum_ / rankSize_;
        dstRank = coreIdx_ / coreNumPerDstRank;
        coreIdxForDstRank = coreIdx_ % coreNumPerDstRank;
        coresForDstRank = coreNumPerDstRank;

        uint64_t sliceOffset;
        uint64_t sliceCount;
        SplitDataStagger(len_, coresForDstRank, coreIdxForDstRank, sliceOffset, sliceCount);
        uint64_t sliceOffsetSize = sliceOffset * sizeof(T);
        uint64_t sliceSize = sliceCount * sizeof(T);

        constexpr uint64_t A2A_PIPE_WINDOW_BYTES = 128 * 1024;
        // 双缓冲拷贝
        constexpr uint32_t A2A_PIPE_BUF_NUM = 2;
        constexpr uint32_t A2A_PIPE_TILE_BYTES = UB_MAX_DATA_SIZE / A2A_PIPE_BUF_NUM;
        uint64_t chunkElems = (A2A_PIPE_WINDOW_BYTES / sizeof(T)) > 0 ? (A2A_PIPE_WINDOW_BYTES / sizeof(T)) : 1;
        if (sliceCount <= chunkElems * 2) {
            chunkElems = sliceCount > 0 ? sliceCount : 1;
        }
        // chunk flag 按 k*coreNum_ 编址，槽位数受 ping/pong 半区容量限制；数据量大时放大 chunk，
        // 保证 kMax ≤ A2A_CHUNK_FLAG_SLOTS/coreNum_。pair 两侧的 sliceCount 相同，chunk 必然一致
        const uint64_t maxChunks = A2A_CHUNK_FLAG_SLOTS / coreNum_;
        if ((sliceCount + chunkElems - 1) / chunkElems > maxChunks) {
            chunkElems = (sliceCount + maxChunks - 1) / maxChunks;
        }
        const uint64_t kMax = (sliceCount + chunkElems - 1) / chunkElems;
        const uint64_t inBase = input_ + dstRank * inputSliceStride_ + sliceOffsetSize;
        const uint64_t stageBase = reinterpret_cast<uint64_t>(myGmIn_) + dstRank * dataSize_ + sliceOffsetSize;
        const uint64_t readBase = reinterpret_cast<uint64_t>(GetGmIn(dstRank)) + rank_ * dataSize_ + sliceOffsetSize;
        const uint64_t outBase = output_ + dstRank * outputSliceStride_ + sliceOffsetSize;
        const uint64_t chunkFlagBase = FLAG1_OFFSET / FLAG_SIZE;
        const uint64_t setFlagIdx = chunkFlagBase + coreIdx_;
        const uint64_t waitFlagIdx = chunkFlagBase + rank_ * coreNumPerDstRank + coreIdxForDstRank;
        const uint64_t chunkBytes = chunkElems * sizeof(T);
        // 软件流水： 第k块的本地staging与[等/读对端第k-1块]同轮相邻， 把跨卡flag轮询藏到下一块拷贝之后
        // 用单循环形态（k == kmax 只做收尾读）避免把两端拷贝代码展开成三份， 控制kernel体积
        for (uint64_t k = 0; k <= kMax; ++k) {
            if (k < kMax) {
                const uint64_t stageOff = k * chunkBytes;
                const uint64_t stageCnt
                    = (sliceCount - k * chunkElems > chunkElems) ? chunkElems : (sliceCount - k * chunkElems);
                AIV_CP_GM2GM_HINT(
                    T, A2A_PIPE_BUF_NUM, A2A_PIPE_TILE_BYTES, (__gm__ T*)(stageBase + stageOff),
                    (__gm__ T*)(inBase + stageOff), stageCnt, AIV_STAGE_STORE_L2_HINT);
                pipe_barrier(PIPE_ALL);
                Record(rank_, setFlagIdx + k * coreNum_, curTag_);
            }
            if (k > 0) {
                const uint64_t prev = k - 1;
                const uint64_t prevOff = prev * chunkBytes;
                const uint64_t prevCnt
                    = (sliceCount - prev * chunkElems > chunkElems) ? chunkElems : (sliceCount - prev * chunkElems);
                WaitFlag(dstRank, waitFlagIdx + prev * coreNum_, curTag_);
                if (kMax > 1) {
                    AIV_CP_GM2GM_HINT(
                        T, A2A_PIPE_BUF_NUM, A2A_PIPE_TILE_BYTES, (__gm__ T*)(outBase + prevOff),
                        (__gm__ T*)(readBase + prevOff), prevCnt, AIV_OUT_STORE_L2_HINT);
                } else {
                    CpGM2GM((__gm__ T*)(outBase + prevOff), (__gm__ T*)(readBase + prevOff), prevCnt);
                }
                pipe_barrier(PIPE_ALL);
            }
        }
    }

    __aicore__ inline void ProcessMultiRank()
    {
        // 一核多 rank：核按 ceil(rankSize/cores) 个一组分摊 dstRank，核数多于 rankSize 时后面的核自然无事可做
        const uint32_t cores = static_cast<uint32_t>(numBlocks_);
        uint32_t rankNumPerCore = (rankSize_ + cores - 1U) / cores;

        for (uint32_t idx = 0; idx < rankNumPerCore; ++idx) {
            uint32_t dstRank = coreIdx_ * rankNumPerCore + idx;
            if (dstRank >= rankSize_) {
                break;
            }

            // PreCopy阶段
            srcOffset_ = input_ + dstRank * inputSliceStride_;
            dstOffset_ = reinterpret_cast<uint64_t>(myGmIn_) + dstRank * dataSize_;
            CpGM2GM((__gm__ T*)dstOffset_, (__gm__ T*)srcOffset_, len_);
            pipe_barrier(PIPE_ALL);

            uint64_t setFlagIdx = dstRank;
            Record(rank_, setFlagIdx, curTag_); // 按照数据源rank编排flag的偏移量
        }

        for (uint32_t idx = 0; idx < rankNumPerCore; ++idx) {
            uint32_t dstRank = coreIdx_ * rankNumPerCore + idx;
            if (dstRank >= rankSize_) {
                break;
            }

            // ReadRemote阶段
            uint64_t waitFlagIdx = rank_;
            WaitFlag(dstRank, waitFlagIdx, curTag_);

            srcOffset_ = reinterpret_cast<uint64_t>(GetGmIn(dstRank)) + rank_ * dataSize_;
            dstOffset_ = output_ + dstRank * outputSliceStride_;
            CpGM2GM((__gm__ T*)dstOffset_, (__gm__ T*)srcOffset_, len_);
            pipe_barrier(PIPE_ALL);
        }
    }

    __aicore__ inline void
    SplitData(uint64_t dataCount, uint64_t splitNum, uint64_t idx, uint64_t& sliceOffset, uint64_t& sliceCount)
    {
        if (idx >= splitNum) {
            sliceOffset = 0;
            sliceCount = 0;
            return;
        }
        uint64_t baseSliceCount = dataCount / splitNum;
        uint64_t remainSize = dataCount % splitNum;

        // 将remainSize均分给前remainSize个核，每个核多1
        if (idx < remainSize) {
            sliceCount = baseSliceCount + 1;
            sliceOffset = idx * (baseSliceCount + 1);
        } else {
            sliceCount = baseSliceCount;
            sliceOffset = remainSize * (baseSliceCount + 1) + (idx - remainSize) * baseSliceCount;
        }
    }

    // 将原切点后移到目标相位。首尾切点固定，每片长度相对原等分结果的变化小于256B。
    __aicore__ inline uint64_t StaggerCut(uint64_t cutIdx, uint64_t dataCount, uint64_t splitNum, uint64_t unit) const
    {
        if (cutIdx == 0) {
            return 0;
        }
        if (cutIdx == splitNum) {
            return dataCount;
        }

        const uint64_t baseSliceCount = dataCount / splitNum;
        const uint64_t remainSize = dataCount % splitNum;
        const uint64_t grid = cutIdx * baseSliceCount + (cutIdx < remainSize ? cutIdx : remainSize);
        const uint64_t targetPhase = (cutIdx * unit + splitNum / 2) / splitNum;
        return grid + (targetPhase + unit - grid % unit) % unit;
    }

    __aicore__ inline void
    SplitDataStagger(uint64_t dataCount, uint64_t splitNum, uint64_t idx, uint64_t& sliceOffset, uint64_t& sliceCount)
    {
        constexpr uint64_t PHASE_ELEMENTS = A2A_DMA_PHASE_BYTES / sizeof(T);
        static_assert(A2A_DMA_PHASE_BYTES % sizeof(T) == 0, "DMA phase size must be a multiple of the element size");
        // 每个原切片至少跨一个相位周期，保证相邻切点后移后仍严格递增。
        if (splitNum <= 1 || idx >= splitNum || dataCount / splitNum < PHASE_ELEMENTS) {
            SplitData(dataCount, splitNum, idx, sliceOffset, sliceCount);
            return;
        }
        sliceOffset = StaggerCut(idx, dataCount, splitNum, PHASE_ELEMENTS);
        sliceCount = StaggerCut(idx + 1, dataCount, splitNum, PHASE_ELEMENTS) - sliceOffset;
    }

    uint32_t coreIdx_;
    uint32_t coreNum_;

    uint64_t dataSize_; // 要给每个rank搬运的数据大小

    uint64_t srcOffset_;
    uint64_t dstOffset_;
    uint64_t symLoopOutOffset_ = 0; // 小档直写：output_ 相对本 rank 对称窗口基址的偏移（含算子级 offset 与分循环偏移）
    uint64_t symLoopInOffset_ = 0; // 大档直读：input_ 相对本 rank 对称窗口基址的偏移（含算子级 offset 与分循环偏移）
};

template <typename T>
__aicore__ inline void AivAlltoAllV2Mesh1D(KERNEL_ARGS_DEF)
{
    bool pingpong = false;
    if (len * sizeof(T) <= DATA_LIMIT && rankSize * len * sizeof(T) <= PINGPONG_TOTAL_DATA_LIMIT) {
        pingpong = true;
    }

    AivAlltoAllMesh1D<T> op;
    op.Init(KERNEL_CLASS_INIT, true, pingpong);
    op.InitCommon(sliceId);
    if (op.IsFirstOP(sliceId)) {
        op.BarrierForFirstOP();
    }
    if (op.SymSmallPush()) {
        op.ProcessSym();
        op.SyncBeforeTail();
        op.TailCounter();
        return;
    }
    if (op.SymLargePull()) {
        const bool needEntrySync = (sliceId == 1 && op.tag_ != 1);
        if (needEntrySync) {
            op.BarrierAll(0); // 读对端 input 前确认各 rank 本轮已进入（上一轮 input 已读完）
            SyncAll<true>();  // BarrierAll 只确认本核负责的 rank 子集，须补核间同步
        }
        op.ProcessSym();
        op.BarrierAll(needEntrySync ? 1U : 0U); // 出口：确认各 rank 本轮 output 已写完
        op.TailCounter();
        return;
    }
    op.Process();
    if (!pingpong) {
        op.BarrierAll();
    } else {
        op.SyncBeforeTail();
    }
    op.TailCounter();
}

template <typename T>
__aicore__ inline void AivAlltoAllV2Mesh1DSuperKernel(SUPERKERNEL_ARGS_DEF)
{
    AivAlltoAllMesh1D<T> op;
    op.Init(SUPERKERNEL_CLASS_INIT, false);
    uint64_t countLeft = op.len_;
    uint64_t maxCountPerLoop = op.cclBufferSize_ / UB_ALIGN_SIZE * UB_ALIGN_SIZE / op.rankSize_ / sizeof(T);

    int32_t loopTag = op.tag_;
    uint32_t barrierSeq = 0;

    while (countLeft > 0) {
        uint64_t curCount = (countLeft > maxCountPerLoop) ? maxCountPerLoop : countLeft;
        uint64_t curSize = curCount * sizeof(T);

        op.len_ = curCount;
        op.InitCommon(loopTag);
        op.Process(); // SK 不走对称内存
        op.BarrierAll(barrierSeq);
        ++barrierSeq;

        countLeft -= curCount;
        op.input_ += curSize;
        op.output_ += curSize;
        loopTag += curSize / UB_DB_DATA_BATCH_SIZE + 1;
    }
    op.TailCounter();
}

__aicore__ inline void sk_a2a_mesh_1d(SUPERKERNEL_ARGS_DEF)
{
#ifdef HCCL_DTYPE_INT8
    AivAlltoAllV2Mesh1DSuperKernel<int8_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_UINT8
    AivAlltoAllV2Mesh1DSuperKernel<uint8_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_INT16
    AivAlltoAllV2Mesh1DSuperKernel<int16_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_UINT16
    AivAlltoAllV2Mesh1DSuperKernel<uint16_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_INT32
    AivAlltoAllV2Mesh1DSuperKernel<int32_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_UINT32
    AivAlltoAllV2Mesh1DSuperKernel<uint32_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_FP16
    AivAlltoAllV2Mesh1DSuperKernel<half>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_FP32
    AivAlltoAllV2Mesh1DSuperKernel<float>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_BFP16
    AivAlltoAllV2Mesh1DSuperKernel<bfloat16_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_INT64
    AivAlltoAllV2Mesh1DSuperKernel<int64_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_UINT64
    AivAlltoAllV2Mesh1DSuperKernel<uint64_t>(SUPERKERNEL_ARGS_CALL);
#else
#endif
}

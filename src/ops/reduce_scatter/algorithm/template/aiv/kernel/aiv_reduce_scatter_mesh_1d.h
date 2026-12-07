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

// 对称内存小档 UB 预算：base Init 后 inOutQue 真实可用 194560B（与 BigData 对称路径同一约束）
constexpr uint64_t RS_SMALL_SYM_UB_BYTES = 194560ULL;
// 在飞 stage 槽上限：peers <= 15 时一槽一对端；peers > 15 时退化为 STAGE_SLOTS 槽 + 补位路径。
// UB：blocks = 1 + stage，stage=15 → 16 × 12160B = 194560B，stage=7 → 8 × 24320B = 194560B；
// 改上限必须重算 symMaxChunk_（预算 = UB_BYTES / blocks，按 32B 对齐）。
constexpr uint32_t RS_SMALL_SYM_MAX_SLOTS = 15U;
constexpr uint32_t RS_SMALL_SYM_STAGE_SLOTS = 7U;
// 读事件 ID 数：MTE2_V 只用 ID0..6，OWN 固定 ID7；stage 内每 SLOT_EVENTS 笔读共用一个事件 ID。
constexpr uint32_t RS_SMALL_SYM_SLOT_EVENTS = 7U;
// 每核最少字节数：低于该值的碎 DMA 固定开销大于并行收益；只影响参与核数、不影响正确性。
constexpr uint64_t RS_SMALL_SYM_MIN_BYTES_PER_CORE = 512ULL;
// 事件 ID 分配（AIV 只有 ID0~7，跨pipe pair复用同一ID安全）：
//   ID0..6 = stage 读取完成组（MTE2_V）：组内先连发 N 笔 DataCopyGM2UB，再只等组内最后一笔
//   ID4    = acc 写回后复用（MTE3_MTE2）
//   ID5    = 累加落地（V_MTE3）
//   ID6    = stage 槽复用前等 vector 读完（V_MTE2）
//   ID7    = 本端 input 片读入 acc 完成（MTE2_V）
// 分组读的完成语义依赖「MTE2 管道有序」；若以后把读改成别的 pipe 或中间插非 MTE2 操作，
// 必须退回「一笔一 ID」。
constexpr uint32_t RS_SMALL_SYM_ACC_EVENT = 4U;
constexpr uint32_t RS_SMALL_SYM_V_MTE3_EVENT = 5U;
constexpr uint32_t RS_SMALL_SYM_V_MTE2_EVENT = 6U;
constexpr uint32_t RS_SMALL_SYM_OWN_EVENT = 7U;

template <typename T>
class AivReduceScatterMesh1D : public AivCommBase {
    constexpr static uint64_t stageNum = 2; // 生产者 消费者
    constexpr static uint64_t TAG_FLAG_SIZE = 8;

public:
    __aicore__ inline AivReduceScatterMesh1D() {}

    __aicore__ inline void InitCoreInfo(uint64_t len, uint64_t inputStride)
    {
        coreNumPerStage = rankSize_; // 每个阶段提供的最大核数
        uint64_t processNum = len / rankSize_;
        if (blockIdx_ < coreNumPerStage) { // input->ipc,一个block负责一个rank input
            targetRank = blockIdx_;
            int64_t outerOffset = targetRank * inputStride; // inputStride是整个算子的输入size
            int64_t ipcRankOffset = targetRank * len * sizeof(T);
            inputOffset = input_ + outerOffset; // 这里的input是已经偏移过前面处理完数据量的地址了
            outputOffset = reinterpret_cast<uint64_t>(myGmIn_) + ipcRankOffset;
        } else if (blockIdx_ < (coreNumPerStage * stageNum)) { // ipc->output,一个block负责一个卡的数据
            int64_t outerOffset = (blockIdx_ % coreNumPerStage) * processNum * sizeof(T);
            outputOffset = output_ + outerOffset;
            int64_t consumInOffset;
            for (int index = 0; index < rankSize_; index++) { // 轮询每个rank的数据，拉取过来，做顺序累加
                consumInOffset = reinterpret_cast<uint64_t>(GetGmIn((index + blockIdx_) % rankSize_))
                                 + len * rank_ * sizeof(T) + outerOffset; // 本卡的数据都在ipc
                inputOffVec[index] = consumInOffset;
            }
            consumProcessNum = processNum;
            if ((blockIdx_ % coreNumPerStage) == (rankSize_ - 1)) {
                consumProcessNum = len - processNum * (rankSize_ - 1);
            }
        }
    }

    __aicore__ inline void Producer()
    {
        CpGM2GM((__gm__ T*)outputOffset, (__gm__ T*)inputOffset, len_); // 本卡数据拷贝到ipc上
        pipe_barrier(PIPE_ALL);
        uint64_t flag_offset = rank_;
        Record(targetRank, flag_offset, curTag_);
    }

    __aicore__ inline void Consumer()
    {
        uint64_t flag_offset;
        for (int index = 0; index < rankSize_; index++) {
            uint32_t rankIdx = (index + blockIdx_) % rankSize_;
            flag_offset = rankIdx;
            WaitFlag(rank_, flag_offset, curTag_);
            if (index == 0) { // 通过直接覆盖output把数据清一下
                CpGM2GM((__gm__ T*)outputOffset, (__gm__ T*)inputOffVec[index], consumProcessNum);
            } else { // 其他卡往output上做atomic add
                CpGM2GM((__gm__ T*)outputOffset, (__gm__ T*)inputOffVec[index], consumProcessNum, reduceOp_);
            }
            pipe_barrier(PIPE_ALL);
        }
    }

    // 对称路径只实现 SUM/MAX/MIN；其它归约（如 PROD）必须落回基线两段式，
    // 否则 SymReduceLocal 不生效，输出只剩本端 input 片，静默丢对端数据（与 BigData 一致）。
    __aicore__ inline bool UseSymPath(uint64_t len) const
    {
        if ((symInEnable_ != 1) || (len == 0)) {
            return false;
        }
        return (reduceOp_ == HcclReduceOp::HCCL_REDUCE_SUM) || (reduceOp_ == HcclReduceOp::HCCL_REDUCE_MAX)
               || (reduceOp_ == HcclReduceOp::HCCL_REDUCE_MIN);
    }

    // 对称内存小档：本 rank 输出片 = 各 rank input 中属于本 rank 的那一片之和，全核直读对端 user input
    // （不经 cclBuffer、不用 GM 原子加），在 UB 内累加后直写本端 output。
    // 数据面无跨 rank flag；入口（首轮且非首算子）/出口各一次 BarrierAll 收口，见 AivReduceScatterV2Mesh1D。
    __aicore__ inline void ProcessSym(uint64_t len)
    {
        const uint32_t cores = static_cast<uint32_t>(numBlocks_);
        if ((len == 0) || (cores == 0)) {
            return;
        }
        symPeers_ = (rankSize_ > 0) ? (static_cast<uint32_t>(rankSize_) - 1U) : 0U;
        if (blockIdx_ < cores) {
            ReduceMySliceSym(len, cores);
        }
    }

    __aicore__ inline void Process(uint32_t sliceId)
    {
        curTag_ = (static_cast<uint32_t>(tag_) << AIV_TAG_MOVE_RIGHT_BITS) | (sliceId & LOW_16_BITS);
        // 对称内存路径见 ProcessSym（小档）与 aiv_reduce_scatter_mesh_1d_bigdata.h（大档）。
        if (blockIdx_ < coreNumPerStage) { // 0-1
            Producer();
        } else if (blockIdx_ < (coreNumPerStage * stageNum)) { // 2-3
            Consumer();
        }
    }

private:
    // 本核负责的输出区间 [myOff, myOff+myCnt)，按 32B 对齐切分：读本端、读对端、写回全部命中
    // DataCopy 快路径（DataCopyPad 每笔固定开销明显更大）。
    __aicore__ inline void SplitCoreRange(uint64_t len, uint32_t cores, uint64_t& myOff, uint64_t& myCnt) const
    {
        const uint64_t alignElem = UB_ALIGN_SIZE / sizeof(T);
        const uint64_t units = len / alignElem;
        const uint64_t perCoreUnits = units / cores;
        if (perCoreUnits == 0) {
            // 数据量太小，按元素均分（此时本来就只有 1 个 tile，对齐收益可忽略）
            const uint64_t perCore = len / cores;
            const uint64_t rem = len % cores;
            myOff = blockIdx_ * perCore + ((blockIdx_ < rem) ? blockIdx_ : rem);
            myCnt = perCore + ((blockIdx_ < rem) ? 1 : 0);
            return;
        }
        const uint64_t remUnits = units % cores;
        myOff = (blockIdx_ * perCoreUnits + ((blockIdx_ < remUnits) ? blockIdx_ : remUnits)) * alignElem;
        myCnt = (perCoreUnits + ((blockIdx_ < remUnits) ? 1 : 0)) * alignElem;
        if (static_cast<uint32_t>(blockIdx_ + 1) == cores) {
            myCnt += len - units * alignElem; // 不足 32B 的零头并到最后一个核
        }
    }

    // UB 本地累加 acc = acc ⊕ tmp（⊕ 由 reduceOp_ 决定），用向量单元，避免 GM 原子加。
    // 累加序固定「先本端，再按环序自 rank_+1 回绕」，每个输出元素只由一个核计算，确定性成立。
    __aicore__ inline void SymReduceLocal(const LocalTensor<T>& acc, const LocalTensor<T>& tmp, uint32_t cnt)
    {
        if (reduceOp_ == HcclReduceOp::HCCL_REDUCE_SUM) {
            Add<T>(acc, acc, tmp, cnt);
        } else if (reduceOp_ == HcclReduceOp::HCCL_REDUCE_MAX) {
            Max<T>(acc, acc, tmp, cnt);
        } else if (reduceOp_ == HcclReduceOp::HCCL_REDUCE_MIN) {
            Min<T>(acc, acc, tmp, cnt);
        }
    }

    __aicore__ inline void CopySymIn(const LocalTensor<T>& dst, uint64_t srcAddr, uint32_t cnt)
    {
        GlobalTensor<T> g;
        g.SetGlobalBuffer((__gm__ T*)srcAddr, cnt);
        DataCopyGM2UBByAddr(dst, g, cnt, srcAddr);
    }

    __aicore__ inline void CopySymPeerIn(const LocalTensor<T>& dst, uint32_t peer, uint64_t peerOff, uint32_t cnt)
    {
        CopySymIn(dst, reinterpret_cast<uint64_t>(GetGmSymIn(peer)) + peerOff, cnt);
    }

    __aicore__ inline void CopySymOut(uint64_t dstAddr, const LocalTensor<T>& src, uint32_t cnt)
    {
        GlobalTensor<T> g;
        g.SetGlobalBuffer((__gm__ T*)dstAddr, cnt);
        DataCopyUB2GMByAddr(g, src, cnt, dstAddr);
    }

    // 全部有效核按输出区间切分，每核直读所有 rank 的 input 片，UB 内累加后直写本端 output。
    __aicore__ inline void ReduceMySliceSym(uint64_t len, uint32_t cores)
    {
        uint64_t coresEff = (len * sizeof(T)) / RS_SMALL_SYM_MIN_BYTES_PER_CORE;
        if (coresEff == 0) {
            coresEff = 1;
        }
        if (coresEff > static_cast<uint64_t>(cores)) {
            coresEff = static_cast<uint64_t>(cores);
        }
        if (static_cast<uint64_t>(blockIdx_) >= coresEff) {
            return;
        }
        uint64_t myOff = 0;
        uint64_t myCnt = 0;
        SplitCoreRange(len, static_cast<uint32_t>(coresEff), myOff, myCnt);
        if (myCnt == 0) {
            return;
        }
        // input 片索引 == 本 rank；对称 VA 是窗口基址，窗口内偏移（算子级 offset + 分循环偏移）
        // 取 input_ 与本 rank 条目之差，再补到对端基址上
        const uint64_t chunkStride = (inputSliceStride_ > 0) ? (inputSliceStride_ / sizeof(T)) : len;
        const uint64_t mySymIn = reinterpret_cast<uint64_t>(GetGmSymIn(rank_));
        symLoopOffset_ = (input_ >= mySymIn) ? (input_ - mySymIn) : 0;
        symStage_ = (symPeers_ <= RS_SMALL_SYM_MAX_SLOTS) ? symPeers_ : RS_SMALL_SYM_STAGE_SLOTS;
        symReadsPerEvent_ = (symStage_ + RS_SMALL_SYM_SLOT_EVENTS - 1U) / RS_SMALL_SYM_SLOT_EVENTS;
        if (symReadsPerEvent_ == 0U) { // rankSize_ == 1：无对端，避免下面的除零
            symReadsPerEvent_ = 1U;
        }
        symGroups_ = (symStage_ + symReadsPerEvent_ - 1U) / symReadsPerEvent_;
        const uint64_t blocks = 1 + static_cast<uint64_t>(symStage_);
        const uint64_t alignElem = UB_ALIGN_SIZE / sizeof(T);
        symMaxChunk_ = RS_SMALL_SYM_UB_BYTES / blocks / UB_ALIGN_SIZE * UB_ALIGN_SIZE / sizeof(T);
        // 均分 tile，避免「满 tile + 近空尾 tile」：每个 tile 都是「读 → 加 → 写」的串行链，
        // 尾 tile 的搬运延迟与满 tile 同级。
        const uint64_t nTiles = (myCnt + symMaxChunk_ - 1) / symMaxChunk_;
        uint64_t chunk = (myCnt + nTiles - 1) / nTiles;
        chunk = (chunk + alignElem - 1) / alignElem * alignElem;
        chunk = (chunk > symMaxChunk_) ? symMaxChunk_ : chunk;
        LocalTensor<T> ubBuf = inOutQue.AllocTensor<T>();
        RunSymTiles(ubBuf, static_cast<uint64_t>(rank_) * chunkStride + myOff, myOff, myCnt, chunk);
        inOutQue.FreeTensor(ubBuf);
    }

    // 逐 tile：本端片读入 acc → 对端片轮转读入 stage 槽并累加 → 直写 output。
    // stage 槽被 vector 读完才补位（V_MTE2），acc 的上一笔直写落地才复用（MTE3_MTE2）。
    __aicore__ inline void
    RunSymTiles(const LocalTensor<T>& ubBuf, uint64_t inChunkBase, uint64_t myOff, uint64_t myCnt, uint64_t chunk)
    {
        bool accBusy = false;
        uint64_t done = 0;
        while (done < myCnt) {
            const uint64_t cur = (myCnt - done > chunk) ? chunk : (myCnt - done);
            const uint64_t srcOff = (inChunkBase + done) * sizeof(T);
            const uint64_t dstOff = (myOff + done) * sizeof(T);
            if (accBusy) {
                AscendC::WaitFlag<HardEvent::MTE3_MTE2>(RS_SMALL_SYM_ACC_EVENT);
                accBusy = false;
            }
            LocalTensor<T> acc = ubBuf;
            IssueTileReads(ubBuf, acc, cur, srcOff);
            ReduceTilePeers(ubBuf, acc, cur, srcOff);
            AscendC::SetFlag<HardEvent::V_MTE3>(RS_SMALL_SYM_V_MTE3_EVENT);
            AscendC::WaitFlag<HardEvent::V_MTE3>(RS_SMALL_SYM_V_MTE3_EVENT); // 累加落地才能直写
            CopySymOut(output_ + dstOff, acc, cur);
            AscendC::SetFlag<HardEvent::MTE3_MTE2>(RS_SMALL_SYM_ACC_EVENT); // 写留在 MTE3 管道，下一 tile 收口
            accBusy = true;
            done += cur;
        }
        if (accBusy) {
            AscendC::WaitFlag<HardEvent::MTE3_MTE2>(RS_SMALL_SYM_ACC_EVENT);
        }
    }

    // 下发本 tile 的读：本端片进 acc（OWN 事件），对端片进 stage 块。
    // stage 内每 symReadsPerEvent_ 笔读共用 ID0+g：组内连发后只置组事件，MTE2 有序保证等最后一笔即等全组。
    __aicore__ inline void
    IssueTileReads(const LocalTensor<T>& ubBuf, const LocalTensor<T>& acc, uint64_t cur, uint64_t srcOff)
    {
        CopySymIn(acc, input_ + srcOff, static_cast<uint32_t>(cur));
        AscendC::SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + RS_SMALL_SYM_OWN_EVENT);
        for (uint32_t g = 0; g < symGroups_; ++g) {
            const uint32_t begin = g * symReadsPerEvent_;
            const uint32_t end = (begin + symReadsPerEvent_ < symStage_) ? (begin + symReadsPerEvent_) : symStage_;
            for (uint32_t p = begin; p < end; ++p) {
                StagePeerRead(ubBuf, p, p, cur, srcOff);
            }
            // 组内最后一笔读完即全组读完（MTE2 管道有序）
            AscendC::SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + g);
        }
    }

    // 按环序等读齐 → 累加；peers > stageSlots 时用 k+stageSlots 号对端补位，保持 stageSlots 笔在飞。
    // 前 stage_ 个对端按其读事件组等待；补位对端（k >= stage_）用槽号事件，与补位读的 SetFlag 一一对应。
    __aicore__ inline void
    ReduceTilePeers(const LocalTensor<T>& ubBuf, const LocalTensor<T>& acc, uint64_t cur, uint64_t srcOff)
    {
        AscendC::WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + RS_SMALL_SYM_OWN_EVENT); // 本端片已进 acc
        for (uint32_t k = 0; k < symPeers_; ++k) {
            const uint32_t slot = k % symStage_;
            if (k < symStage_) {
                if ((k % symReadsPerEvent_) == 0U) {
                    AscendC::WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + (k / symReadsPerEvent_));
                }
            } else {
                AscendC::WaitFlag<HardEvent::MTE2_V>(EVENT_ID0 + slot);
            }
            SymReduceLocal(acc, ubBuf[symMaxChunk_ * (1U + slot)], static_cast<uint32_t>(cur));
            if (k + symStage_ < symPeers_) {
                AscendC::SetFlag<HardEvent::V_MTE2>(RS_SMALL_SYM_V_MTE2_EVENT);
                AscendC::WaitFlag<HardEvent::V_MTE2>(RS_SMALL_SYM_V_MTE2_EVENT); // V 读完该槽才能复用
                StagePeerRead(ubBuf, slot, k + symStage_, cur, srcOff);
                AscendC::SetFlag<HardEvent::MTE2_V>(EVENT_ID0 + slot);
            }
        }
    }

    // 把「环序第 peerIdx 个对端」（rank_+peerIdx+1）的 input 片读进 stage[slot]
    __aicore__ inline void
    StagePeerRead(const LocalTensor<T>& ubBuf, uint32_t slot, uint32_t peerIdx, uint64_t cur, uint64_t srcOff)
    {
        const uint32_t peer = (static_cast<uint32_t>(rank_) + peerIdx + 1U) % static_cast<uint32_t>(rankSize_);
        CopySymPeerIn(ubBuf[symMaxChunk_ * (1U + slot)], peer, symLoopOffset_ + srcOff, static_cast<uint32_t>(cur));
    }

    uint32_t targetRank;
    uint64_t inputOffset;
    uint64_t outputOffset;
    uint64_t consumProcessNum;
    int64_t inputOffVec[MAX_RANK_SIZE];
    uint32_t coreNumPerStage;
    uint64_t symLoopOffset_ = 0; // 对称路径：input_ 相对本 rank 对称窗口基址的偏移（含算子级 offset 与分循环偏移）
    uint32_t symPeers_ = 0;         // 对称路径：对端数 = rankSize_ - 1
    uint32_t symStage_ = 0;         // 对称路径：在飞的对端读笔数
    uint32_t symReadsPerEvent_ = 0; // 对称路径：每个 MTE2_V 读事件覆盖的读笔数（= ceil(stage / 7)）
    uint32_t symGroups_ = 0;        // 对称路径：读事件组数（= ceil(stage / readsPerEvent)，<= 7）
    uint64_t symMaxChunk_ = 0;      // 对称路径：单块元素数（UB 预算 / (acc+stage 槽数)）
};

template <typename T>
__aicore__ inline void AivReduceScatterV2Mesh1D(KERNEL_ARGS_DEF)
{
    AivReduceScatterMesh1D<T> op;
    op.Init(KERNEL_CLASS_INIT, true);
    if (op.IsFirstOP(sliceId)) {
        op.BarrierForFirstOP();
    }
    if (op.UseSymPath(len)) {
        const bool needEntrySync = (sliceId == 1 && op.tag_ != 1);
        if (needEntrySync) {
            op.BarrierAll(0);
            SyncAll<true>();
        }
        op.ProcessSym(len);
        op.BarrierAll(needEntrySync ? 1U : 0U);
        op.TailCounter();
        return;
    }
    op.InitCoreInfo(len, inputSliceStride);
    op.Process(sliceId);
    op.BarrierAll();
    op.TailCounter();
}

template <typename T>
__aicore__ inline void AivReduceScatterV2Mesh1DSuperKernel(SUPERKERNEL_ARGS_DEF)
{
    AivReduceScatterMesh1D<T> op;
    op.Init(SUPERKERNEL_CLASS_INIT, false);

    uint64_t maxCountPerLoop = op.cclBufferSize_ / UB_ALIGN_SIZE * UB_ALIGN_SIZE / op.rankSize_ / sizeof(T);
    uint64_t countLeft = op.len_;

    int32_t loopTag = op.tag_;
    uint32_t barrierSeq = 0;

    while (countLeft > 0) {
        uint64_t curCount = (countLeft > maxCountPerLoop) ? maxCountPerLoop : countLeft;
        uint64_t curSize = curCount * sizeof(T);

        op.len_ = curCount;
        op.InitCoreInfo(curCount, op.inputSliceStride_);
        op.Process(loopTag);
        op.BarrierAll(barrierSeq);
        ++barrierSeq;

        countLeft -= curCount;
        op.input_ += curSize;
        op.output_ += curSize;
        loopTag += curSize / UB_DB_DATA_BATCH_SIZE + 1;
    }
    op.TailCounter();
}

__aicore__ inline void sk_rs_mesh_1d(SUPERKERNEL_ARGS_DEF)
{
#ifdef HCCL_DTYPE_INT8
    AivReduceScatterV2Mesh1DSuperKernel<int8_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_INT16
    AivReduceScatterV2Mesh1DSuperKernel<int16_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_INT32
    AivReduceScatterV2Mesh1DSuperKernel<int32_t>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_FP16
    AivReduceScatterV2Mesh1DSuperKernel<half>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_FP32
    AivReduceScatterV2Mesh1DSuperKernel<float>(SUPERKERNEL_ARGS_CALL);
#elif defined HCCL_DTYPE_BFP16
    AivReduceScatterV2Mesh1DSuperKernel<bfloat16_t>(SUPERKERNEL_ARGS_CALL);
#else
#endif
}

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

// 多核路径每核最小分配字节数
constexpr uint32_t SCATTER_MIN_BYTES_PER_CORE = 8 * 1024;

template <typename T>
class AivScatterMesh1D : public AivCommBase {
public:
    __aicore__ inline AivScatterMesh1D() {}

    __aicore__ inline void InitCommon(uint32_t sliceId)
    {
        uint64_t smallDataSize = 512 * 1024;
        dataSize_ = len_ * sizeof(T);
        coreIdx_ = blockIdx_;
        coreNum_ = numBlocks_;
        curTag_ = (static_cast<uint32_t>(tag_) << AIV_TAG_MOVE_RIGHT_BITS) | (sliceId & LOW_16_BITS);
    }

    __aicore__ inline void Process()
    {
        const uint64_t n = coreNum_ / rankSize_;
        if (len_ * sizeof(T) >= n * static_cast<uint64_t>(SCATTER_MIN_BYTES_PER_CORE) && numBlocks_ >= 2 * rankSize_) {
            ProcessMultiCore();
        } else {
            ProcessCoreCtrl();
        }
    }

private:
    __aicore__ inline void ProcessCoreCtrl()
    {
        uint32_t remainRankSize = rankSize_ % coreNum_;
        uint32_t copyNumThisCore = coreIdx_ < remainRankSize ? rankSize_ / coreNum_ + 1 : rankSize_ / coreNum_;

        uint32_t preSyncOffset = rankSize_ * 2;
        if (blockIdx_ == 0) {
            Record(root_, preSyncOffset + rank_, curTag_);
        }
        pipe_barrier(PIPE_ALL);
        if (rank_ == root_) {
            for (int i = 0; i < copyNumThisCore; i++) {
                uint32_t dstRank = i * coreNum_ + coreIdx_;
                WaitFlag(rank_, preSyncOffset + dstRank, curTag_);
            }
        }

        if (copyNumThisCore == 0) {
            return;
        }
        // PreCopy阶段
        uint32_t dstRank;
        if (rank_ == root_) {
            for (int i = 0; i < copyNumThisCore; i++) {
                dstRank = i * coreNum_ + coreIdx_;
                srcOffset_ = input_ + dstRank * inputSliceStride_;
                dstOffset_ = reinterpret_cast<uint64_t>(GetGmIn(dstRank));
                CpGM2GM((__gm__ T*)dstOffset_, (__gm__ T*)srcOffset_, len_);
                pipe_barrier(PIPE_ALL);
            }
        }

        for (int i = 0; i < copyNumThisCore; i++) {
            dstRank = i * coreNum_ + coreIdx_;
            Record(dstRank, rank_, curTag_);
        }

        for (int i = 0; i < copyNumThisCore; i++) {
            dstRank = i * coreNum_ + coreIdx_;
            WaitFlag(rank_, dstRank, curTag_);
            if (dstRank == root_) {
                srcOffset_ = reinterpret_cast<uint64_t>(myGmIn_);
                dstOffset_ = output_;
                CpGM2GM((__gm__ T*)dstOffset_, (__gm__ T*)srcOffset_, len_);
                pipe_barrier(PIPE_ALL);
            }
        }
    }

    // 均分 len_，尾段由最后一个核承担；offset/count 单位为元素
    __aicore__ inline void CalcSegment(uint32_t coreIndex, uint32_t n, uint64_t& offset, uint64_t& count) const
    {
        const uint64_t perCore = len_ / n;
        offset = static_cast<uint64_t>(coreIndex) * perCore;
        count = (coreIndex == n - 1) ? (len_ - offset) : perCore;
    }

    // flag 槽位：preSync [2R, 3R)，数据区 [3R, 3R + R*n)；root 每对端 n 核推送，各卡前 n 核回拉
    __aicore__ inline void ProcessMultiCore()
    {
        const uint32_t n = coreNum_ / rankSize_;
        const uint32_t preSyncOffset = rankSize_ * 2;
        const uint32_t dataFlagBase = preSyncOffset + rankSize_;
        const uint32_t targetRank = coreIdx_ / n;
        const uint32_t coreIndex = coreIdx_ % n;

        uint64_t offset = 0;
        uint64_t count = 0;
        CalcSegment(coreIndex, n, offset, count);
        const uint64_t byteOffset = offset * sizeof(T);

        if (blockIdx_ == 0) {
            Record(root_, preSyncOffset + rank_, curTag_);
        }
        pipe_barrier(PIPE_ALL);

        // 第一跳：root 分段写入各目的 rank gmIn
        if (rank_ == root_ && coreIdx_ < rankSize_ * n) {
            WaitFlag(rank_, preSyncOffset + targetRank, curTag_);
            if (count > 0) {
                uint64_t src = input_ + targetRank * inputSliceStride_ + byteOffset;
                uint64_t dst = reinterpret_cast<uint64_t>(GetGmIn(targetRank)) + byteOffset;
                CpGM2GM((__gm__ T*)dst, (__gm__ T*)src, count);
                pipe_barrier(PIPE_ALL);
            }
            Record(targetRank, dataFlagBase + rank_ * n + coreIndex, curTag_);
        }

        // 第二跳：各卡前 n 核将本段回拉到 output
        if (blockIdx_ < n) {
            WaitFlag(rank_, dataFlagBase + root_ * n + blockIdx_, curTag_);
            if (count > 0) {
                CpGM2GM(
                    (__gm__ T*)(output_ + byteOffset), (__gm__ T*)(reinterpret_cast<uint64_t>(myGmIn_) + byteOffset),
                    count);
                pipe_barrier(PIPE_ALL);
            }
        }
    }

    uint32_t coreNum_;
    uint32_t coreIdx_;

    uint64_t dataSize_; // 要给每个rank搬运的数据大小

    uint64_t srcOffset_;
    uint64_t dstOffset_;
};

template <typename T>
__aicore__ inline void AivScatterV2Mesh1D(KERNEL_ARGS_DEF)
{
    AivScatterMesh1D<T> op;
    op.Init(KERNEL_CLASS_INIT, true);
    op.InitCommon(sliceId);
    if (op.IsFirstOP(sliceId)) {
        op.BarrierForFirstOP();
    }
    op.Process();
    op.BarrierAll();
    op.TailCounter();
}

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_URMA_ALL_GATHER_MESH_1D_H
#define AIV_URMA_ALL_GATHER_MESH_1D_H

#include "aiv_urma_comm_base.h"
#if (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)

template <typename T>
class AivUrmaAllGatherMesh1D : public AivUrmaCommBase {
public:
    // allgather aiv_urma 本地拷贝核数
    static constexpr uint32_t AIV_URMA_ALL_GATHER_LOCAL_COPY_CORE_NUM = 4U;

    __aicore__ inline void Process()
    {
        dataTypeSize_ = sizeof(T);

        if (blockIdx_ >= numBlocks_) {
            SyncAll<true>();
            return;
        }

        CalcCoreAssignment();

        AIV_INFO(
            "[AivUrmaAllGatherMesh1D][Process] rank=%u level=%u blk=%u start=%u end=%u localCopy=%d\n", rank_,
            subCommRankLevel_, blockIdx_, assignedRankStart_, assignedRankEnd_, isLocalCopyCore_);

        SendRecvOutputAddr();

        SendData();

        // 本卡拷贝放在远端数据提交之后, 与远端数据在途时间重叠; 不依赖任何远端通知
        LocalCopyOwnData();

        WaitAllNotify();

        DrainAllChannels();

        SyncAll<true>();
    }

private:
    uint64_t dataTypeSize_{0};
    bool isLocalCopyCore_{false};
    uint64_t localCopyStart_{0};
    uint64_t localCopyEnd_{0};

    __aicore__ inline void CalcCoreAssignment()
    {
        assignedRankStart_ = 0;
        assignedRankEnd_ = 0;
        isLocalCopyCore_ = false;
        localCopyStart_ = 0;
        localCopyEnd_ = 0;
        if (subCommRankSize_ == 0 || numBlocks_ == 0) {
            return;
        }

        // 远端传输与本地拷贝各自独立分核, 不排他: 传输占前min(remotePeerCount, numBlocks)个核,
        // 拷贝占后min(N, numBlocks)个核; 两组重叠的核先传输后拷贝。
        // 框内阶段input_==output_(LocalCopyOwnData内短路), 拷贝核标记不产生实际拷贝, 无需分支区分
        uint32_t remotePeerCount = subCommRankSize_ - 1;
        uint32_t transportCores = (remotePeerCount < numBlocks_) ? remotePeerCount : numBlocks_;
        uint32_t localCores = (AIV_URMA_ALL_GATHER_LOCAL_COPY_CORE_NUM < numBlocks_) ?
                                  AIV_URMA_ALL_GATHER_LOCAL_COPY_CORE_NUM :
                                  numBlocks_;

        // 远端传输: 前transportCores个核均分全部远端peer(连续区间, 跳过本卡rank)
        if (blockIdx_ < transportCores) {
            uint32_t peersPerCore = remotePeerCount / transportCores;
            uint32_t remainder = remotePeerCount % transportCores;
            uint32_t start = blockIdx_ * peersPerCore + ((blockIdx_ < remainder) ? blockIdx_ : remainder);
            uint32_t count = peersPerCore + ((blockIdx_ < remainder) ? 1 : 0);
            // 远端peer序号空间 -> subCommRanks下标空间: 区间跨过本卡rank时连续区间含自己,
            // SendData遍历时跳过, 避免拆成两段区间
            assignedRankStart_ = start + ((start >= mySubCommRankIdx_) ? 1 : 0);
            assignedRankEnd_ = start + count + ((start + count > mySubCommRankIdx_) ? 1 : 0);
        }

        // 本卡拷贝: 后localCores个核均分本卡数据, 与远端传输并行
        if (blockIdx_ >= numBlocks_ - localCores) {
            isLocalCopyCore_ = true;
            uint32_t segIdx = blockIdx_ - (numBlocks_ - localCores);
            // 每核份额: count/localCores 个元素的字节数, 向下对齐到32B;
            // 前 localCores-1 个核各分一份(边界32B对齐), 最后一核收尾(均分余额 + 尾块)
            uint64_t totalBytes = (uint64_t)len_ * dataTypeSize_;
            uint64_t chunkBytes = (uint64_t)(len_ / localCores) * dataTypeSize_ / UB_ALIGN_SIZE * UB_ALIGN_SIZE;
            localCopyStart_ = (uint64_t)segIdx * chunkBytes;
            localCopyEnd_ = (segIdx == localCores - 1) ? totalBytes : localCopyStart_ + chunkBytes;
        }
    }

    // 本卡数据拷贝: 由 min(N, numBlocks) 个核均分(与远端传输并行), 核数不足时由全部numBlocks个核均分
    __aicore__ inline void LocalCopyOwnData()
    {
        if (!isLocalCopyCore_ || input_ == output_) {
            return;
        }
        uint64_t copyBytes = localCopyEnd_ - localCopyStart_;
        if (copyBytes == 0) {
            return;
        }
        LocalCopy(
            output_ + mySubCommRankIdx_ * outputSliceStride_ + localCopyStart_,
            input_ + mySubCommRankIdx_ * inputSliceStride_ + localCopyStart_, copyBytes);
    }

    __aicore__ inline void SendData()
    {
        constexpr uint64_t dataNotifyBase = MAX_RANK_SIZE * sizeof(uint64_t);
        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue; // 本卡数据拷贝统一由 LocalCopyOwnData 完成(跨框多核切分; 框内input_==output_短路跳过)
            }

            // 等待该对端地址就绪
            uint64_t addrNotifySlot = notifyBase_ + peerRank * sizeof(uint64_t);
            WaitNotify(addrNotifySlot, 1, true);

            uint64_t peerOutputAddr = ReadPeerOutputAddr(peerRank);
            AIV_INFO(
                "[AivUrmaAllGatherMesh1D][SendData] rank=%u blk=%u peer=%u peerOut=0x%llx totalBytes=%llu chCount=%u\n",
                rank_, blockIdx_, peerRank, peerOutputAddr, len_ * dataTypeSize_, GetChannelsPerRank(peerRank));
            uint64_t localSrc = input_ + mySubCommRankIdx_ * inputSliceStride_;
            uint64_t remoteDst = peerOutputAddr + mySubCommRankIdx_ * outputSliceStride_;

            uint32_t chCount = GetChannelsPerRank(peerRank);

            // 计算各 channel 权重：
            // - level0ChNum == 0：权重 = portNum（纯 level1 或纯 mesh）
            // - level0ChNum > 0 且有 level1：level0 权重 = portNum * (subCommRankSize_ - 1)，level1 权重 = portNum（Z
            // 轴绕路）
            // - level0ChNum > 0 且无 level1：level0 权重 = portNum（纯 level0）
            uint32_t level0ChNum = level0ChannelNumPerRank_;
            uint64_t level0Multiplier = (level0ChNum > 0 && chCount > level0ChNum) ? (subCommRankSize_ - 1) : 1;

            uint64_t totalWeight = 0;
            for (uint32_t ch = 0; ch < chCount; ch++) {
                uint64_t weight = GetPortNum(peerRank, ch);
                if (ch < level0ChNum) {
                    weight *= level0Multiplier;
                }
                totalWeight += weight;
            }

            uint64_t accumCount = 0;
            for (uint32_t ch = 0; ch < chCount; ch++) {
                uint64_t weight = GetPortNum(peerRank, ch);
                if (ch < level0ChNum) {
                    weight *= level0Multiplier;
                }
                uint64_t chDataCount
                    = (ch == chCount - 1) ? (len_ - accumCount) : (totalWeight > 0 ? len_ * weight / totalWeight : 0);
                uint64_t chDataLen = chDataCount * dataTypeSize_;
                uint64_t channel = GetChannelHandle(peerRank, ch);
                AIV_INFO(
                    "[AivUrmaAllGatherMesh1D][SendData] rank=%u blk=%u peer=%u ch=%u/%u channel=0x%llx "
                    "chDataCount=%llu "
                    "chDataLen=%llu weight=%llu/%llu portNum=%u\n",
                    rank_, blockIdx_, peerRank, ch, chCount, channel, chDataCount, chDataLen, weight, totalWeight,
                    GetPortNum(peerRank, ch));
                uint64_t peerNotifyAddr = GetPeerCommInfoBase(peerRank) + FLAG1_OFFSET + dataNotifyBase
                                          + (rank_ * MAX_CHANNELS_PER_RANK + ch) * sizeof(uint64_t);

                if (chDataLen == 0) {
                    // 数据量为0时单独发notify，保证对端WaitAllNotify不挂死
                    hcomm_.WriteValueNbi<uint64_t>(static_cast<ChannelHandle>(channel), (GM_ADDR)peerNotifyAddr, 2ULL);
                } else {
                    for (uint64_t r = 0; r < repeatNum_; r++) {
                        uint64_t src = localSrc + r * inputRepeatStride_ + accumCount * dataTypeSize_;
                        uint64_t dst = remoteDst + r * outputRepeatStride_ + accumCount * dataTypeSize_;
                        bool isLastRepeat = (r == repeatNum_ - 1);
                        SubmitDataOnBatch(channel, dst, src, chDataLen, isLastRepeat, peerNotifyAddr, 2ULL);
                    }
                }

                accumCount += chDataCount;
                CommitByBatchHandle();
            }
        }
    }

    __aicore__ inline void WaitAllNotify()
    {
        constexpr uint64_t dataNotifyBase = MAX_RANK_SIZE * sizeof(uint64_t);
        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue;
            }
            uint32_t chCount = GetChannelsPerRank(peerRank);
            for (uint32_t ch = 0; ch < chCount; ch++) {
                uint64_t notifySlot
                    = notifyBase_ + dataNotifyBase + (peerRank * MAX_CHANNELS_PER_RANK + ch) * sizeof(uint64_t);
                WaitNotify(notifySlot, 2, true);
                AIV_INFO(
                    "[AivUrmaAllGatherMesh1D][WaitAllNotify] rank=%u blk=%u peer=%u ch=%u/%u wait success\n", rank_,
                    blockIdx_, peerRank, ch, chCount);
            }
        }
    }
};

template <typename T>
__aicore__ inline void AivUrmaAllGatherV2Mesh1D(KERNEL_ARGS_DEF)
{
    AivUrmaAllGatherMesh1D<T> kernel;
    kernel.Init(KERNEL_CLASS_INIT, subCommRankLevel, level0ChannelNumPerRank);
    kernel.Process();
    kernel.TailCounter();
}
#endif // (ASC_DEVKIT_VERSION_NUM >= 90200000) && (HCOMM_VERSION_NUM >= 90200000)

#endif // AIV_URMA_ALL_GATHER_MESH_1D_H

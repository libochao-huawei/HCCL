/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ALL_GATHER_URMA_AIV_COMM_BASE_STUB_H
#define ALL_GATHER_URMA_AIV_COMM_BASE_STUB_H

#include <map>
#include <vector>
#include "aiv_defines.h"

// 在CPU上执行URMA AllGather kernel, 记录WRITE/COPY/WAIT/CLEAR事件序列, 由测试调度器离线重演校验
// 依赖协议(地址就绪1/数据到达2)与内存覆盖。真实GM读写由桩转成事件, WaitNotify不自旋。
namespace all_gather_urma_aiv_test {
enum class EventKind { WRITE, COPY, WAIT, CLEAR, READ, DRAIN, SYNC };
struct Event {
    EventKind kind;
    uint64_t a = 0; // WRITE/CLEAR/WAIT/READ: 地址; COPY: dst
    uint64_t b = 0; // WRITE: 值; WAIT: 期望值; COPY: src
    uint64_t c = 0; // COPY: bytes
};
struct Trace {
    uint32_t rank = 0;
    uint32_t block = 0;
    std::vector<Event> events;
};
inline Trace* currentTrace = nullptr;
// two-pass: pass1收集对端output地址slot写入值, pass2由ReadPeerOutputAddr查表返回真实值
inline std::map<uint64_t, uint64_t>* outputSlotValues = nullptr;
// 子通信域rank表(默认identity), Init按rank_查下标得mySubCommRankIdx_
inline std::vector<uint32_t> subCommRanks;

constexpr uint64_t RANK_STRIDE = 0x10000000ULL;
constexpr uint64_t BUFFIN_BASE = 0x100000000ULL;
constexpr uint64_t INPUT_BASE = 0x1100000000ULL;
constexpr uint64_t OUTPUT_BASE = 0x2100000000ULL;
inline uint64_t Address(uint64_t base, uint32_t rank) { return base + rank * RANK_STRIDE; }
} // namespace all_gather_urma_aiv_test

struct UrmaWqeEntry {
    uint32_t odr;
    uint32_t fence;
    uint32_t se;
    uint32_t cqe;
    uint32_t inlineEn;
};
using ChannelHandle = uint64_t;

class AivUrmaCommBase {
public:
    __aicore__ inline AivUrmaCommBase() = default;

    // 签名精确匹配 KERNEL_CLASS_INIT + subCommRankLevel + level0ChannelNumPerRank(23参)
    __aicore__ inline void Init(
        GM_ADDR buffIn, uint64_t input, uint64_t output, uint32_t rank, uint32_t, uint32_t rankSize, uint64_t len,
        uint32_t, uint32_t, uint32_t, uint64_t inputSliceStride, uint64_t outputSliceStride, uint64_t repeatNum,
        uint64_t inputRepeatStride, uint64_t outputRepeatStride, GM_ADDR, GM_ADDR, GM_ADDR, uint32_t, bool,
        uint32_t blocks, uint32_t subCommRankLevel, uint32_t level0ChannelNumPerRank)
    {
        buffIn_ = (uint64_t)buffIn;
        input_ = input;
        output_ = output;
        rank_ = rank;
        subCommRankSize_ = rankSize;
        len_ = len;
        inputSliceStride_ = inputSliceStride;
        outputSliceStride_ = outputSliceStride;
        repeatNum_ = repeatNum;
        inputRepeatStride_ = inputRepeatStride;
        outputRepeatStride_ = outputRepeatStride;
        numBlocks_ = blocks;
        subCommRankLevel_ = subCommRankLevel;
        level0ChannelNumPerRank_ = level0ChannelNumPerRank;
        blockIdx_ = GetBlockIdx();
        notifyBase_ = buffIn_ + FLAG1_OFFSET;
        outputAddrSlotPtr_ = buffIn_ + AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET;
        mySubCommRankIdx_ = 0;
        for (uint32_t i = 0; i < subCommRankSize_ && i < all_gather_urma_aiv_test::subCommRanks.size(); i++) {
            if (all_gather_urma_aiv_test::subCommRanks[i] == rank_) {
                mySubCommRankIdx_ = i;
                break;
            }
        }
    }

    __aicore__ inline uint32_t GetBlockIdx() { return all_gather_urma_aiv_test::currentTrace->block; }

    __aicore__ inline uint32_t GetSubCommRank(uint32_t idx) { return all_gather_urma_aiv_test::subCommRanks[idx]; }

    __aicore__ inline uint64_t GetPeerCommInfoBase(uint32_t peerRank)
    {
        return all_gather_urma_aiv_test::Address(all_gather_urma_aiv_test::BUFFIN_BASE, peerRank);
    }

    __aicore__ inline uint64_t ReadPeerOutputAddr(uint32_t peerRank)
    {
        uint64_t slot = outputAddrSlotPtr_ + peerRank * sizeof(uint64_t);
        all_gather_urma_aiv_test::currentTrace->events.push_back(
            {all_gather_urma_aiv_test::EventKind::READ, slot, 0, 0});
        if (all_gather_urma_aiv_test::outputSlotValues != nullptr) {
            auto it = all_gather_urma_aiv_test::outputSlotValues->find(slot);
            return it != all_gather_urma_aiv_test::outputSlotValues->end() ? it->second : 0;
        }
        return 0;
    }

    __aicore__ inline void SubmitDataOnBatch(
        uint64_t, uint64_t remoteDst, uint64_t localSrc, uint64_t dataLen, bool needNotify, uint64_t notifyAddr,
        uint64_t notifyVal)
    {
        all_gather_urma_aiv_test::currentTrace->events.push_back(
            {all_gather_urma_aiv_test::EventKind::COPY, remoteDst, localSrc, dataLen});
        if (needNotify) {
            all_gather_urma_aiv_test::currentTrace->events.push_back(
                {all_gather_urma_aiv_test::EventKind::WRITE, notifyAddr, notifyVal, 0});
        }
    }

    __aicore__ inline void CommitByBatchHandle() {}

    // 与真基类同逻辑: 向区间内每个远端peer写本卡output地址slot + 地址就绪notify(1)
    __aicore__ inline void SendRecvOutputAddr()
    {
        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue;
            }
            uint64_t channel = GetChannelHandle(peerRank, 0);
            uint64_t peerCommInfoBase = GetPeerCommInfoBase(peerRank);
            uint64_t peerOutputSlotAddr
                = peerCommInfoBase + AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET + rank_ * sizeof(uint64_t);
            hcomm_.WriteValueNbi<uint64_t, true, PIPE_S, PIPE_MTE3, UrmaWqeEntry{5, 1, 0, 1, 1}>(
                static_cast<ChannelHandle>(channel), (GM_ADDR)peerOutputSlotAddr, output_);
            uint64_t peerNotifyAddr = peerCommInfoBase + FLAG1_OFFSET + rank_ * sizeof(uint64_t);
            hcomm_.WriteValueNbi<uint64_t, true, PIPE_S, PIPE_MTE3, UrmaWqeEntry{6, 1, 0, 1, 1}>(
                static_cast<ChannelHandle>(channel), (GM_ADDR)peerNotifyAddr, 1ULL);
        }
    }

    __aicore__ inline void DrainAllChannels()
    {
        for (uint32_t i = assignedRankStart_; i < assignedRankEnd_; i++) {
            uint32_t peerRank = GetSubCommRank(i);
            if (peerRank == rank_) {
                continue;
            }
            (void)hcomm_.Drain(static_cast<ChannelHandle>(GetChannelHandle(peerRank, 0)));
        }
    }

    __aicore__ inline void WaitNotify(uint64_t notifySlot, uint32_t expectedVal, bool clearAfter)
    {
        all_gather_urma_aiv_test::currentTrace->events.push_back(
            {all_gather_urma_aiv_test::EventKind::WAIT, notifySlot, expectedVal, 0});
        if (clearAfter) {
            all_gather_urma_aiv_test::currentTrace->events.push_back(
                {all_gather_urma_aiv_test::EventKind::CLEAR, notifySlot, 0, 0});
        }
    }

    __aicore__ inline void LocalCopy(uint64_t dst, uint64_t src, uint64_t len)
    {
        all_gather_urma_aiv_test::currentTrace->events.push_back(
            {all_gather_urma_aiv_test::EventKind::COPY, dst, src, len});
    }

    template <bool = true>
    __aicore__ inline void SyncAll()
    {
        all_gather_urma_aiv_test::currentTrace->events.push_back({all_gather_urma_aiv_test::EventKind::SYNC, 0, 0, 0});
    }

    __aicore__ inline void TailCounter() {}

    __aicore__ inline uint64_t GetChannelHandle(uint32_t peerRank, uint32_t ch)
    {
        return ((uint64_t)peerRank << 32) | ch;
    }

    __aicore__ inline uint32_t GetChannelsPerRank(uint32_t) { return channelCfg_.channelsPerRank; }

    __aicore__ inline uint32_t GetPortNum(uint32_t, uint32_t ch)
    {
        return (ch < channelCfg_.portsPerChannel) ? channelCfg_.portsPerChannel : 1;
    }

    struct HcommStub {
        // C++20: auto非类型参数包吸收核显式传入的<bool, PIPE_S, PIPE_MTE3, UrmaWqeEntry>模板实参
        template <typename T, auto...>
        __aicore__ inline void WriteValueNbi(ChannelHandle, GM_ADDR addr, T val)
        {
            auto* trace = all_gather_urma_aiv_test::currentTrace;
            trace->events.push_back({all_gather_urma_aiv_test::EventKind::WRITE, (uint64_t)addr, (uint64_t)val, 0});
        }

        __aicore__ inline int32_t Drain(ChannelHandle)
        {
            all_gather_urma_aiv_test::currentTrace->events.push_back(
                {all_gather_urma_aiv_test::EventKind::DRAIN, 0, 0, 0});
            return 0;
        }
    } hcomm_;

    struct ChannelCfg {
        uint32_t channelsPerRank;
        uint32_t portsPerChannel;
    };
    static inline ChannelCfg channelCfg_{1, 1};

    uint64_t buffIn_ = 0;
    uint64_t input_ = 0;
    uint64_t output_ = 0;
    uint64_t notifyBase_ = 0;
    uint64_t outputAddrSlotPtr_ = 0;
    uint64_t inputSliceStride_ = 0;
    uint64_t outputSliceStride_ = 0;
    uint64_t inputRepeatStride_ = 0;
    uint64_t outputRepeatStride_ = 0;
    uint32_t rank_ = 0;
    uint32_t subCommRankSize_ = 0;
    uint32_t subCommRankLevel_ = 0;
    uint32_t level0ChannelNumPerRank_ = 0;
    uint32_t numBlocks_ = 0;
    uint32_t blockIdx_ = 0;
    uint64_t len_ = 0;
    uint64_t repeatNum_ = 0;
    uint32_t mySubCommRankIdx_ = 0;
    uint32_t assignedRankStart_ = 0;
    uint32_t assignedRankEnd_ = 0;
};
#endif

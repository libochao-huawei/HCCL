/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_STUB_COMMUNICATION_BASE_H
#define AIV_STUB_COMMUNICATION_BASE_H

#include <vector>
#include "aiv_defines.h"

namespace AIV_STUB_NS {
enum class EventKind { COPY, RECORD, WAIT };
struct Event {
    EventKind kind;
    uint64_t destination = 0;
    uint64_t source = 0;
    uint64_t bytes = 0;
    uint32_t target = 0;
    uint64_t slot = 0;
    int32_t tag = 0;
    bool reduce = false;
};
struct Trace {
    uint32_t rank = 0;
    uint32_t block = 0;
    uint32_t firstBarriers = 0;
    uint32_t endBarriers = 0;
    uint32_t syncAlls = 0;
    uint32_t headCounters = 0;
    uint32_t tailCounters = 0;
    uint32_t syncBeforeTail = 0;
    std::vector<Event> events;
};
inline Trace* currentTrace = nullptr;
constexpr uint64_t RANK_STRIDE = 0x10000000ULL;
constexpr uint64_t INPUT_BASE = 0x100000000ULL;
constexpr uint64_t CCL_BASE = 0x2000000000ULL;
constexpr uint64_t OUTPUT_BASE = 0x3000000000ULL;
inline uint64_t Address(uint64_t base, uint32_t rank) { return base + rank * RANK_STRIDE; }
} // namespace AIV_STUB_NS

// 设备侧 HcclReduceOp 桩枚举，支持 HcclReduceOp::HCCL_REDUCE_* 并与 uint32_t 比较
enum HcclReduceOp {
    HCCL_REDUCE_SUM = 0,
    HCCL_REDUCE_PROD = 1,
    HCCL_REDUCE_MAX = 2,
    HCCL_REDUCE_MIN = 3,
};

// 对称路径通过 inOutQue 申请 UB tensor；桩不模拟真实队列，只保证类型可编译。
class StubTensorQue {
public:
    template <typename T>
    AscendC::LocalTensor<T> AllocTensor()
    {
        return AscendC::LocalTensor<T>();
    }
    template <typename T>
    void FreeTensor(const AscendC::LocalTensor<T>&)
    {}
};

// 在CPU上执行生产kernel，记录拷贝与flag依赖关系，随后由测试调度器解析依赖并校验覆盖情况。
class AivCommBase {
public:
    // 尾部开关参数用变参吸收，避免基类 Init 签名演进导致 UT 编译失败
    template <typename... ExtraArgs>
    void Init(
        GM_ADDR, uint64_t input, uint64_t output, uint32_t rank, uint32_t, uint32_t rankSize, uint64_t len,
        uint32_t dataType, uint32_t reduceOp, uint32_t root, uint64_t inputStride, uint64_t outputStride, uint64_t,
        uint64_t, uint64_t, GM_ADDR headCountMem, GM_ADDR tailCountMem, GM_ADDR addOneMem, uint32_t,
        bool isEnableCounter, uint32_t blocks, ExtraArgs...)
    {
        input_ = input;
        output_ = output;
        rank_ = rank;
        rankSize_ = rankSize;
        len_ = len;
        dataType_ = dataType;
        reduceOp_ = reduceOp;
        root_ = root;
        inputSliceStride_ = inputStride;
        outputSliceStride_ = outputStride;
        numBlocks_ = blocks;
        blockIdx_ = AIV_STUB_NS::currentTrace->block;
        myGmIn_ = GetGmIn(rank);
        stuckEnabled_
            = isEnableCounter && (headCountMem != nullptr) && (tailCountMem != nullptr) && (addOneMem != nullptr);
        HeadCounter();
    }
    GM_ADDR GetGmIn(uint64_t rank)
    {
        return reinterpret_cast<GM_ADDR>(AIV_STUB_NS::Address(AIV_STUB_NS::CCL_BASE, static_cast<uint32_t>(rank)));
    }
    GM_ADDR GetGmSymIn(uint32_t) { return nullptr; }
    template <typename T>
    void CpGM2GM(T* destination, T* source, uint64_t count)
    {
        PushCopy(destination, source, count * sizeof(T), false);
    }
    template <typename T>
    void CpGM2GM(T* destination, T* source, uint64_t count, uint32_t)
    {
        PushCopy(destination, source, count * sizeof(T), true);
    }
    void Record(uint32_t target, uint64_t slot, int32_t tag)
    {
        AIV_STUB_NS::currentTrace->events.push_back({AIV_STUB_NS::EventKind::RECORD, 0, 0, 0, target, slot, tag});
    }
    void WaitFlag(uint32_t target, uint64_t slot, int32_t tag)
    {
        AIV_STUB_NS::currentTrace->events.push_back({AIV_STUB_NS::EventKind::WAIT, 0, 0, 0, target, slot, tag});
    }
    template <bool lock = false>
    void SyncAll()
    {
        ++AIV_STUB_NS::currentTrace->syncAlls;
    }
    static uint32_t GetLargestPowerOf2LessThan(uint32_t value)
    {
        if (value <= 1) {
            return 0;
        }
        uint32_t power = 1;
        while (power * 2 < value) {
            power *= 2;
        }
        return power;
    }
    bool IsFirstOP(uint32_t) { return true; }
    bool IsIdleCore() const { return blockIdx_ >= numBlocks_; }
    void BarrierForFirstOP() { ++AIV_STUB_NS::currentTrace->firstBarriers; }
    void BarrierAll(uint32_t = 0) { ++AIV_STUB_NS::currentTrace->endBarriers; }
    void HeadCounter()
    {
        if (stuckEnabled_ && blockIdx_ == 0) {
            ++AIV_STUB_NS::currentTrace->headCounters;
        }
    }
    void TailCounter()
    {
        if (stuckEnabled_ && blockIdx_ == 0) {
            ++AIV_STUB_NS::currentTrace->tailCounters;
        }
    }
    void SyncBeforeTail()
    {
        // 生产实现在计数使能时执行 SyncAll<true>()（所有 block 参与），桩按同条件记录
        if (stuckEnabled_) {
            ++AIV_STUB_NS::currentTrace->syncBeforeTail;
        }
    }

    uint64_t len_ = 0;
    uint64_t input_ = 0;
    uint64_t output_ = 0;
    uint64_t inputSliceStride_ = 0;
    uint64_t outputSliceStride_ = 0;
    uint32_t rank_ = 0;
    uint32_t root_ = 0;
    uint32_t rankSize_ = 0;
    uint32_t dataType_ = 0;
    uint32_t reduceOp_ = 0;
    uint32_t numBlocks_ = 0;
    uint32_t blockIdx_ = 0;
    bool stuckEnabled_ = false;
    uint32_t tag_ = 1;
    uint32_t curTag_ = 0;
    GM_ADDR myGmIn_ = nullptr;
    uint32_t symInEnable_ = 0;
    StubTensorQue inOutQue;

private:
    template <typename T>
    void PushCopy(T* destination, T* source, uint64_t bytes, bool reduce)
    {
        AIV_STUB_NS::currentTrace->events.push_back(
            {AIV_STUB_NS::EventKind::COPY, reinterpret_cast<uint64_t>(destination), reinterpret_cast<uint64_t>(source),
             bytes, 0, 0, 0, reduce});
    }
};

// 生产 kernel 的入口函数在类外调用 SyncAll<true>()，桩需提供同名自由函数并计入当核计数。
template <bool isAIVOnly = true>
inline void SyncAll()
{
    ++AIV_STUB_NS::currentTrace->syncAlls;
}
#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ALLTOALL_AIV_TEST_KERNEL_OPERATOR_H
#define ALLTOALL_AIV_TEST_KERNEL_OPERATOR_H

#include <cstdint>

#define __aicore__
#define __gm__
using GM_ADDR = uint8_t*;
namespace AscendC {
constexpr int PIPE_ALL = 0;
constexpr int PIPE_MTE3 = 1;
inline void pipe_barrier(int) {}
template <typename T>
struct LocalTensor {
    LocalTensor operator[](uint32_t) const { return *this; }
};
template <typename T>
struct GlobalTensor {
    T* address = nullptr;
    void SetGlobalBuffer(T* pointer, uint64_t = 0) { address = pointer; }
};
struct DataCopyExtParams {};
template <typename T>
struct DataCopyPadExtParams {};
inline void DataCopy(...) {}
inline void DataCopyPad(...) {}
// 950 低层按地址拷贝接口：UT 不关心 L2 策略与地址形式，桩内空实现即可
template <typename... Args>
inline void DataCopyGM2UBByAddr(Args&&...)
{}
template <typename... Args>
inline void DataCopyUB2GMByAddr(Args&&...)
{}
enum class HardEvent { MTE2_MTE3, MTE3_MTE2 };
constexpr int32_t EVENT_ID0 = 0;
constexpr int32_t EVENT_ID4 = 4;
template <HardEvent event>
inline void SetFlag(int32_t)
{}
template <HardEvent event>
inline void WaitFlag(int32_t)
{}
template <bool isAIVOnly = true>
inline void SyncAll()
{}
} // namespace AscendC
#endif

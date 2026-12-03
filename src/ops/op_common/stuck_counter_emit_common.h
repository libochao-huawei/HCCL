/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file stuck_counter_emit_common.h
 * @brief 卡死计数打点的公共核心（header-only）。
 */

#ifndef STUCK_COUNTER_EMIT_COMMON_H
#define STUCK_COUNTER_EMIT_COMMON_H

#include <cstdint>

#include "hcomm_primitives.h"
#include "log.h"

namespace ops_hccl {

inline bool StuckCounterEmitOnThread(ThreadHandle thread, uint64_t countAddr, uint64_t addOneAddr, bool isHead)
{
    if (thread == 0 || countAddr == 0 || addOneAddr == 0) {
        return false;
    }
    int32_t ret = HcommLocalReduceOnThread(
        thread, reinterpret_cast<void*>(countAddr), reinterpret_cast<const void*>(addOneAddr), 1, HCOMM_DATA_TYPE_INT32,
        HCOMM_REDUCE_SUM);
    if (ret != 0) {
        HCCL_DEBUG(
            "[StuckDetect][Emit] LocalReduce failed, thread[%llu], dst[0x%llx], isHead[%d].", thread, countAddr,
            static_cast<int>(isHead));
        return false;
    }
    return true;
}

inline bool StuckCounterTailEmitWithRetry(ThreadHandle thread, uint64_t tailAddr, uint64_t addOneAddr)
{
    if (StuckCounterEmitOnThread(thread, tailAddr, addOneAddr, false)) {
        return true;
    }
    HCCL_WARNING("[StuckDetect][Emit] tail LocalReduce failed, retry once, thread[%llu].", thread);
    return StuckCounterEmitOnThread(thread, tailAddr, addOneAddr, false);
}

} // namespace ops_hccl

#endif // STUCK_COUNTER_EMIT_COMMON_H

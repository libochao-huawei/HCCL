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
 * @file aicpu_stuck_counter.h
 * @brief AICPU 卡死检测计数下发。
 */

#ifndef AICPU_STUCK_COUNTER_H
#define AICPU_STUCK_COUNTER_H

#include <cstdint>

#include "alg_param.h"
#include "hcomm_primitives.h"
#include "log.h"
#include "stuck_counter_emit_common.h"

namespace ops_hccl {

inline bool AicpuStuckCounterReady(ThreadHandle thread, const OpParam& param)
{
    return param.isEnableCounter != 0 && thread != 0 && param.counterHeadAddr != 0 && param.counterTailAddr != 0
           && param.counterAddOneAddr != 0;
}

inline bool AicpuStuckCounterEmit(ThreadHandle thread, const OpParam& param, bool isHead)
{
    if (!AicpuStuckCounterReady(thread, param)) {
        HCCL_DEBUG(
            "[StuckDetect][AicpuEmit] skip, thread[%llu], head[0x%llx], tail[0x%llx], addOne[0x%llx].", thread,
            param.counterHeadAddr, param.counterTailAddr, param.counterAddOneAddr);
        return false;
    }
    const uint64_t countAddr = isHead ? param.counterHeadAddr : param.counterTailAddr;
    return StuckCounterEmitOnThread(thread, countAddr, param.counterAddOneAddr, isHead);
}

inline bool AicpuStuckCounterHead(ThreadHandle thread, const OpParam& param)
{
    return AicpuStuckCounterEmit(thread, param, true);
}

inline bool AicpuStuckCounterTail(ThreadHandle thread, const OpParam& param)
{
    if (!AicpuStuckCounterReady(thread, param)) {
        return false;
    }
    return StuckCounterTailEmitWithRetry(thread, param.counterTailAddr, param.counterAddOneAddr);
}

inline bool AicpuStuckCounterNeedInvalidateCache(const OpParam& param, bool headEmitted, bool tailEmitted)
{
    return param.isEnableCounter != 0 && (!headEmitted || !tailEmitted);
}

} // namespace ops_hccl

#endif // AICPU_STUCK_COUNTER_H

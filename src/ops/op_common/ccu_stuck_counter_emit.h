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
 * @file ccu_stuck_counter_emit.h
 * @brief CCU 算子级卡死计数打点。
 */

#ifndef CCU_STUCK_COUNTER_EMIT_H
#define CCU_STUCK_COUNTER_EMIT_H

#include <cstdint>
#include <vector>

#include "stuck_counter_emit_common.h"

namespace ops_hccl {

inline bool CcuStuckCounterHead(const std::vector<ThreadHandle>& threads, uint64_t headAddr, uint64_t addOneAddr)
{
    if (threads.empty()) {
        return false;
    }
    return StuckCounterEmitOnThread(threads[0], headAddr, addOneAddr, true);
}

inline bool
CcuStuckCounterTail(const std::vector<ThreadHandle>& threads, uint64_t tailAddr, uint64_t addOneAddr, bool headPosted)
{
    if (!headPosted || threads.empty()) {
        return true;
    }
    return StuckCounterTailEmitWithRetry(threads[0], tailAddr, addOneAddr);
}

} // namespace ops_hccl

#endif // CCU_STUCK_COUNTER_EMIT_H

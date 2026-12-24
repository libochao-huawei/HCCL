/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log.h"

static int32_t ProbeLogLevel(int32_t moduleId)
{
    if (acllogCheckDebugLevel(moduleId, DLOG_INFO) == 1) {
        return (acllogCheckDebugLevel(moduleId, DLOG_DEBUG) == 1) ? DLOG_DEBUG : DLOG_INFO;
    }
    if (acllogCheckDebugLevel(moduleId, DLOG_WARN) == 1) {
        return DLOG_WARN;
    }
    return (acllogCheckDebugLevel(moduleId, DLOG_ERROR) == 1) ? DLOG_ERROR : DLOG_NULL;
}

bool HcclCheckLogLevel(int logType, int moduleId)
{
    if ((moduleId & RUN_LOG_MASK) != 0) {
        return true;
    }
    if (acllogCheckDebugLevel == nullptr) {
        // Older runtimes can return -1 before logging is ready. Do not cache that result.
        int32_t enableEvent = -1;
        return logType >= (dlog_getlevel == nullptr ? DLOG_ERROR : dlog_getlevel(moduleId, &enableEvent));
    }
    static const int32_t level = ProbeLogLevel(moduleId);
    return logType >= level;
}

// The 9.1/9.2 MC2 servers do not support retry or per-thread error demotion.
void SetErrToWarnSwitch(bool) {}
bool IsErrorToWarn() { return false; }

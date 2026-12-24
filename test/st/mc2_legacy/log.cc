/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Build with the Host adapter include paths and src/mc2_legacy/log.cc.
// Repeat with -DMC2_TEST_LEGACY_DLOG and -DMC2_TEST_NO_DLOG to exercise weak imports.
#include "log.h"

namespace {
int probes = 0;
}

#if defined(MC2_TEST_LEGACY_DLOG)
extern "C" int32_t dlog_getlevel(int32_t, int32_t*) { return ++probes == 1 ? -1 : DLOG_WARN; }
#elif !defined(MC2_TEST_NO_DLOG)
extern "C" int32_t acllogCheckDebugLevel(int32_t, int32_t level)
{
    ++probes;
    return level >= DLOG_WARN;
}
#endif

int main()
{
    SetErrToWarnSwitch(true);
    if (IsErrorToWarn()) {
        return 1;
    }
    SetErrToWarnSwitch(false);
    if (IsErrorToWarn() || !HcclCheckLogLevel(DLOG_DEBUG, HCCL | RUN_LOG_MASK) || probes != 0) {
        return 2;
    }
#ifdef MC2_TEST_LEGACY_DLOG
    if (!HcclCheckLogLevel(DLOG_INFO) || probes != 1) {
        return 3;
    }
#endif
#ifdef MC2_TEST_NO_DLOG
    return !HcclCheckLogLevel(DLOG_WARN) && HcclCheckLogLevel(DLOG_ERROR) ? 0 : 4;
#else
    if (HcclCheckLogLevel(DLOG_INFO) || !HcclCheckLogLevel(DLOG_WARN) || !HcclCheckLogLevel(DLOG_ERROR)) {
        return 5;
    }
#ifndef MC2_TEST_LEGACY_DLOG
    if (probes != 2) {
        return 6;
    }
#endif
    return 0;
#endif
}

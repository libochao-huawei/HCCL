/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ST_HCOMM_VERSION_H
#define ST_HCOMM_VERSION_H

#include <cstdint>
#include <cstdlib>

// ST 桩共用的 HCOMM 版本口径：优先读 ST_HCOMM_VERSION，未设置时沿用历史桩默认值。
// 目前由 hcomm_version_stub.cc 的 GetHcommVersion 桩与 aclrt_stub.cc 的 aclsysGetVersionNum 桩共用，
// 避免两处各自维护环境变量名、默认值与解析规则导致行为漂移。
constexpr const char* ST_HCOMM_VERSION_ENV = "ST_HCOMM_VERSION";
constexpr int32_t ST_HCOMM_VERSION_DEFAULT = 90000009;
constexpr int ST_HCOMM_VERSION_RADIX = 10;

inline int32_t StHcommVersionFromEnv()
{
    const char* versionEnv = getenv(ST_HCOMM_VERSION_ENV);
    if (versionEnv == nullptr || versionEnv[0] == '\0') {
        return ST_HCOMM_VERSION_DEFAULT;
    }
    char* endPtr = nullptr;
    const long parsedVersion = strtol(versionEnv, &endPtr, ST_HCOMM_VERSION_RADIX);
    // 非整串合法数字或超出 int32 值域时回落到历史默认值，避免静默 0 / 收窄截断
    if (endPtr == versionEnv || *endPtr != '\0' || parsedVersion < 0 || parsedVersion > INT32_MAX) {
        return ST_HCOMM_VERSION_DEFAULT;
    }
    return static_cast<int32_t>(parsedVersion);
}

#endif // ST_HCOMM_VERSION_H

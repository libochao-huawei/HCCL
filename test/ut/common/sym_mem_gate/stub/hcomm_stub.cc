/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hcomm_stub.h"

#include <cstdio>

namespace ut_stub {
int g_utHcommVersion = 0;
int g_utSymWinGetRet = HCCL_SUCCESS;
bool g_utSymWinReturnNull = false;
unsigned g_utSymWinGetCalls = 0;
unsigned g_utSymWinFailFirstN = 0;
bool g_utDeviceQueryOk = true;
bool g_utMainboardInfoOk = false;
long long g_utMainboardId = 0;
bool g_utIsDevType960 = false;

void UtDeviceStubReset()
{
    // 默认：取 device 成功，但取不到主板 ID（与无 NPU 的真实环境一致）
    g_utDeviceQueryOk = true;
    g_utMainboardInfoOk = false;
    g_utMainboardId = 0;
    g_utIsDevType960 = false;
}

void UtSymWinStubReset()
{
    g_utHcommVersion = 0; // 0 由 GetHcommVersion 桩按 CANN_VERSION(9,1,0) 兜底
    g_utSymWinGetRet = HCCL_SUCCESS;
    g_utSymWinReturnNull = false;
    g_utSymWinGetCalls = 0;
    g_utSymWinFailFirstN = 0;
    // device/主板桩一并复位，使所有 fixture 共用同一复位点，避免状态跨用例残留导致顺序相关结果
    UtDeviceStubReset();
}
} // namespace ut_stub

// GetHcommVersion：运行期版本门禁（RefreshSymmetricMemory 的基础门禁输入）
extern "C" HcclResult GetHcommVersion(int32_t* version)
{
    if (version != nullptr) {
        *version = (ut_stub::g_utHcommVersion > 0) ? ut_stub::g_utHcommVersion : CANN_VERSION(9, 1, 0);
    }
    return HCCL_SUCCESS;
}

extern "C" HcclResult GetDriverVersionStr(char* buf, size_t bufLen)
{
    if (buf == nullptr || bufLen == 0) {
        return HCCL_E_PTR;
    }
    const char* ver = "26.3.0";
    std::snprintf(buf, bufLen, "%s", ver);
    return HCCL_SUCCESS;
}

// HcclCommSymWinGet：DECL_WEAK_FUNC 弱符号，此处强定义覆盖 dlsym 实现。
// HcclCommSymWindow 为不透明句柄，测试返回哨兵值；探测是否成功由用例控制。
extern "C" HcclResult
HcclCommSymWinGet(HcclComm comm, void* ptr, size_t size, HcclCommSymWindow* winHandle, size_t* offset)
{
    (void)comm;
    (void)ptr;
    (void)size;
    ++ut_stub::g_utSymWinGetCalls;
    HcclResult ret = static_cast<HcclResult>(ut_stub::g_utSymWinGetRet);
    if (ut_stub::g_utSymWinFailFirstN > 0 && ut_stub::g_utSymWinGetCalls <= ut_stub::g_utSymWinFailFirstN) {
        ret = HCCL_E_INTERNAL;
    }
    if (winHandle != nullptr && ret == HCCL_SUCCESS) {
        *winHandle = ut_stub::g_utSymWinReturnNull ? nullptr : reinterpret_cast<HcclCommSymWindow>(0x1234U);
    }
    if (offset != nullptr) {
        *offset = 0;
    }
    return ret;
}

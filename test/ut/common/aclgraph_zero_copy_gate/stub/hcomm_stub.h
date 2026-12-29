/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLGRAPH_GATE_HCOMM_STUB_H
#define ACLGRAPH_GATE_HCOMM_STUB_H

#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "hccl.h"
#include "hccl_host_comm_dl.h"
#include "hccl/hccl_res.h"

namespace ut_stub {
// 流捕获态桩：aclmdlRICaptureGetInfo 的可控行为
extern int g_utCaptureStatus;        // aclmdlRICaptureStatus 出参（NONE/ACTIVE/INVALIDATED）
extern int g_utCaptureRet;           // aclmdlRICaptureGetInfo 返回值（模拟 API 失败）
extern unsigned g_utCaptureGetCalls; // 查询调用计数
void UtCaptureStubReset();           // 恢复默认桩行为（ACTIVE + 成功）

extern int32_t g_utHcommVersion;
extern HcclResult g_utHcommVersionRet;
extern unsigned g_utHcommVersionCalls;
void UtHcommVersionStubReset();

extern unsigned g_utAicpuLaunchCalls;
extern bool g_utLaunchedCacheEnabled;
extern unsigned g_utWarmupRankSizeCalls;

// engine ctx桩：HcclEngineCtxCreate/Get 按(comm, ctxTag, engine)三元组键值模拟
extern std::map<std::tuple<void*, std::string, uint32_t>, std::vector<char>> g_utEngineCtxMap;
extern bool g_utEngineCtxCreateFail; // 置true模拟本rank取号失败（Create返回HCCL_E_INTERNAL）
void UtEngineCtxStubReset();
// 预置条目：模拟撞键场景（CPU_TS域同串条目/CPU域异常尺寸条目）
void UtEngineCtxPreset(HcclComm comm, const std::string& ctxTag, CommEngine engine, uint64_t size);

extern std::string g_utDriverVersionStr;
extern int g_utDriverVersionRet;
void UtDriverVersionStubReset();
} // namespace ut_stub

#endif // ACLGRAPH_GATE_HCOMM_STUB_H

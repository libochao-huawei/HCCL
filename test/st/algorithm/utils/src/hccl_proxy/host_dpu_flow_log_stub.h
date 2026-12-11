/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HOST_DPU_FLOW_LOG_STUB_H
#define HOST_DPU_FLOW_LOG_STUB_H

#include "gtest/gtest.h"
#include "selected_algo_log_stub.h"

// log_stub.cc HostDPU 新流程命中记录器的查询接口。
// dlog_getlevel 的 min(logLevel, 0x01) 语义保证生产侧 HCCL_INFO 恒下发至
// DlogInner/DlogRecord（打印门禁前汇聚点），IsHostDpuThreadNewFlowEnabled 的门控判定行
// （"[HostDPUFlow] ... newFlow[1]."，src/ops/op_common/op_common.cc）恒被提取到进程级命中标记。
#ifdef __cplusplus
extern "C" {
#endif

// 清空 HostDPU 新流程命中标记（fixture SetUp 调用，防上一用例残留）
void ResetHostDpuFlowLog();

// 返回本测试进程内是否出现过 [HostDPUFlow] ... newFlow[1]. 门控命中行
bool IsHostDpuNewFlowHit();

#ifdef __cplusplus
}
#endif

// DPU Thread 新流程命中断言：防"GetHcommVersion 版本缓存进程级驻留使门控
// 恒 false、用例静默走老 eager 路径仍假绿"。
static inline void ExpectHostDpuNewFlowHit()
{
    EXPECT_TRUE(IsHostDpuNewFlowHit())
        << "host dpu thread new flow never hit ([HostDPUFlow] newFlow[1]): version gate stayed false;"
        << " check that ST_HCOMM_VERSION is set before the op runs (ST GetHcommVersion stub);"
        << " actual selected algName(s): [" << ((GetSelectedAlgoLog()[0] == '\0') ? "(none)" : GetSelectedAlgoLog())
        << "]";
}

#endif // HOST_DPU_FLOW_LOG_STUB_H

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "hcomm_stub.h"
#include "adapter_acl.h"
#include "alg_env_config.h"
#include "auto_selector_base.h"
#include "config_log.h"
#include "dlhcomm_function.h"
#include "hccl_aiv_utils.h"
#include "hccl_sym_win_dl.h"
#include "hcomm_primitives_dl.h"
#include "load_kernel.h"

namespace ut_stub {
unsigned g_utAicpuLaunchCalls = 0;
bool g_utLaunchedCacheEnabled = false;
unsigned g_utWarmupRankSizeCalls = 0;
} // namespace ut_stub

aclError aclrtBinaryGetFunction(aclrtBinHandle, const char*, aclrtFuncHandle* funcHandle)
{
    *funcHandle = nullptr;
    return ACL_SUCCESS;
}

aclError aclrtLaunchKernelWithHostArgs(
    aclrtFuncHandle, uint32_t, aclrtStream, aclrtLaunchKernelCfg*, void* hostArgs, size_t argsSize,
    aclrtPlaceHolderInfo*, size_t)
{
    if (hostArgs == nullptr || argsSize < sizeof(ops_hccl::OpParam)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    ++ut_stub::g_utAicpuLaunchCalls;
    ut_stub::g_utLaunchedCacheEnabled = static_cast<const ops_hccl::OpParam*>(hostArgs)->aicpuCacheEnable;
    return ACL_SUCCESS;
}

extern "C" bool HcommIsSupportHcommAicpuTsTaskCacheLookup() { return true; }

bool IsHcommDefaultTimeoutSupported() { return false; }

HcclResult HcclGetRankSize(HcclComm, uint32_t* rankSize)
{
    ++ut_stub::g_utWarmupRankSizeCalls;
    // 通过版本门禁后在预热首个外部调用处停下，不申请设备内存或下发真实算子。
    *rankSize = 1;
    return HCCL_SUCCESS;
}

HcclResult HcclAlltoAllV(
    const void*, const void*, const void*, HcclDataType, const void*, const void*, const void*, HcclDataType, HcclComm,
    aclrtStream)
{
    ADD_FAILURE() << "预热门禁用例不应下发 AlltoAllV";
    return HCCL_E_NOT_SUPPORT;
}

HcclResult HcclAlltoAllVC(const void*, const void*, HcclDataType, const void*, HcclDataType, HcclComm, aclrtStream)
{
    ADD_FAILURE() << "预热门禁用例不应下发 AlltoAllVC";
    return HCCL_E_NOT_SUPPORT;
}

// op_common.cc IsSymWinLsaCovered 引用，真实实现定义在 hccl_sym_win_dl.cc（本 UT 不链接）。
// LSA 覆盖校验仅在 AIV 引擎分支生效，本 UT 只覆盖 AICPU_TS；桩按旧版 hcomm（rank == memberId）视为已覆盖。
extern "C" bool RefreshSymWinRankToMember(HcclComm comm, HcclCommSymWindow winHandle, uint32_t rankSize)
{
    (void)comm;
    (void)winHandle;
    (void)rankSize;
    return true;
}

namespace ops_hccl {
std::atomic<aclrtBinHandle> g_binKernelHandle{nullptr};

DlHcommFunction& DlHcommFunction::GetInstance()
{
    static DlHcommFunction instance;
    return instance;
}

DlHcommFunction::~DlHcommFunction() = default;

const bool& GetExternalInputHcclEnableEntryLog()
{
    static const bool enabled = false;
    return enabled;
}

u64 GetDebugConfig() { return 0; }

HcclResult haclrtGetCaptureInfo(aclrtStream stream, aclmdlRICaptureStatus& status, u64& modelId, bool& isCapture)
{
    aclmdlRI model = nullptr;
    if (aclmdlRICaptureGetInfo(stream, &status, &model) != ACL_SUCCESS) {
        return HCCL_E_RUNTIME;
    }
    isCapture = status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
    modelId = isCapture ? reinterpret_cast<u64>(model) : 0;
    return HCCL_SUCCESS;
}

// op_common.cc 同时引用 AIV/CCU 分支的依赖；对称内存门禁用例不应触发，仅用于链接。
HcclResult haclrtMemcpy(void*, size_t, const void*, size_t, aclrtMemcpyKind)
{
    ADD_FAILURE() << "对称内存门禁用例不应调用haclrtMemcpy";
    return HCCL_E_NOT_SUPPORT;
}

HcclResult haclrtMemset(void*, size_t, int32_t, size_t)
{
    ADD_FAILURE() << "对称内存门禁用例不应调用haclrtMemset";
    return HCCL_E_NOT_SUPPORT;
}

HcclResult ClearAivTagCb(HcclComm, HcclCommStatePhase, void*)
{
    ADD_FAILURE() << "对称内存门禁用例不应调用ClearAivTagCb";
    return HCCL_E_NOT_SUPPORT;
}

// op_common.cc CheckNdaMainboardSupported 引用，定义在 adapter_acl.cc（本 UT 不链接），按取不到主板信息处理
HcclResult hcalrtGetDeviceInfo(u32 deviceId, aclrtDevAttr devAttr, s64& val, bool quiet)
{
    (void)deviceId;
    (void)devAttr;
    val = 0;
    (void)quiet;
    return HCCL_E_NOT_SUPPORT;
}

// op_common.cc IsUbxAicpuTsAllToAllSymAlg 引用，真实实现定义在 auto_selector_base.cc（本 UT 不链接）。
// 门禁用例不构造 UBX alltoall 拓扑，按非 concurrent 拓扑处理。
HcclResult AutoSelectorBase::CheckMeshNumEqualToClosNum(const TopoInfoWithNetLayerDetails* topoInfo, bool& isEqual)
{
    (void)topoInfo;
    isEqual = false;
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

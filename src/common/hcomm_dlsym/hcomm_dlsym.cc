/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hcomm_dlsym.h"
#include "hccl_res_dl.h"
#include "ccu_res_dl.h"
#include "hccl_ccu_res_dl.h"
#include "ccu_launch_dl.h"
#include "ccu_primitives_impl_dl.h"
#include "hccl_rank_graph_dl.h"
#include "hcomm_primitives_dl.h"
#include "hccl_inner_dl.h"
#include "hcomm_host_profiling_dl.h"
#include "hccl_host_comm_dl.h"
#include "hccl_res_expt_dl.h"
#include "hccl_sym_win_dl.h"
#include <pthread.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <acl/acl.h>
#include "securec.h"

static void* gLibHandle = nullptr;
static std::atomic<int> gHcommVersion{0};
static std::mutex gHcommDlInitMutex;

void* HcommGetLibHandle(void)
{
    // 与初始化共用锁，避免读取到尚未完成能力探测的句柄或与失败重试发生数据竞争。
    std::lock_guard<std::mutex> lock(gHcommDlInitMutex);
    return gLibHandle;
}

HcclResult GetHcommVersion(int32_t* version)
{
    if (version == nullptr) {
        return HCCL_E_PTR;
    }

    // gHcommVersion 为自包含缓存值，无伴随数据发布，relaxed 序足够；查询失败不缓存，下次调用重试
    int32_t cachedVersion = gHcommVersion.load(std::memory_order_relaxed);
    if (cachedVersion != 0) {
        *version = cachedVersion;
        return HCCL_SUCCESS;
    }

    char hcommPkgName[] = "hcomm";
    int tmpVersion = 0;
    aclError aclRet = aclsysGetVersionNum(hcommPkgName, &tmpVersion);
    if (aclRet != ACL_SUCCESS) {
        // 失败不缓存、每次返回错误码由调用方处置；ERROR 进程级去重，避免持续失败环境下每算子刷屏
        static std::atomic<bool> hasVersionFailLogged{false};
        if (!hasVersionFailLogged.exchange(true)) {
            HCCL_COMPAT_ERROR("[GetHcommVersion]failed to get hcomm version, aclRet[%d].", aclRet);
        }
        return HCCL_E_RUNTIME;
    }

    gHcommVersion.store(tmpVersion, std::memory_order_relaxed);
    *version = tmpVersion;
    return HCCL_SUCCESS;
}

HcclResult GetDriverVersionStr(char* buf, size_t bufLen)
{
    if (buf == nullptr || bufLen == 0) {
        return HCCL_E_PTR;
    }

    char driverPkgName[] = "driver";
    char tmpVersion[DRIVER_VERSION_STR_MAX_LEN] = {0};
    aclError aclRet = aclsysGetVersionStr(driverPkgName, tmpVersion);
    if (aclRet != ACL_SUCCESS) {
        HCCL_COMPAT_ERROR("[GetDriverVersionStr]failed to get driver version, aclRet[%d].", aclRet);
        return HCCL_E_RUNTIME;
    }
    const size_t len = strnlen(tmpVersion, sizeof(tmpVersion));
    if (len + 1 > bufLen) {
        return HCCL_E_PARA;
    }
    errno_t memRet = memcpy_s(buf, bufLen, tmpVersion, len + 1);
    if (memRet != EOK) {
        HCCL_COMPAT_ERROR("[GetDriverVersionStr]memcpy_s failed, ret[%d].", memRet);
        return HCCL_E_INTERNAL;
    }
    return HCCL_SUCCESS;
}

bool HcommIsProfilingSupported()
{
    int32_t hcommVersion = 0;
    if (GetHcommVersion(&hcommVersion) != HCCL_SUCCESS) {
        return false;
    }
    return hcommVersion >= CANN_VERSION(9, 0, 0);
}

bool HcommIsExportThreadSupported()
{
    int32_t hcommVersion = 0;
    if (GetHcommVersion(&hcommVersion) != HCCL_SUCCESS) {
        return false;
    }
    return hcommVersion >= CANN_VERSION(9, 0, 0) && HcommIsSupportHcclThreadExportToCommEngine();
}

// 实际初始化逻辑，由 HcommDlInit 持锁调用；加载失败时 gLibHandle 保持为空，后续可重试
static void DoHcommDlInit(void)
{
    (void)::dlerror();
    gLibHandle = HcclDlopen("libhcomm.so", RTLD_NOW);
    if (!gLibHandle) {
        const char* error = ::dlerror();
        // 失败不缓存，后续调用仍重试；仅首次加载失败记录ERROR，避免持续失败时刷屏。
        static std::atomic<bool> hasOpenFailLogged{false};
        if (!hasOpenFailLogged.exchange(true, std::memory_order_relaxed)) {
            HCCL_COMPAT_ERROR(
                "[HcclWrapper] failed to open libhcomm.so: %s",
                error == nullptr ? "HcclDlopen returned null without a loader error" : error);
        }
        return;
    }

    dlerror();

    HcclResDlInit(gLibHandle);
    HcclRankGraphDlInit(gLibHandle);
    HcommPrimitivesDlInit(gLibHandle);
    HcclInnerDlInit(gLibHandle);
    HcommProfilingDlInit(gLibHandle);
    HcclCommDlInit(gLibHandle);
    HcclResExptDlInit(gLibHandle);
    CcuResDlInit(gLibHandle);
    HcclCcuResDlInit(gLibHandle);
    CcuLaunchDlInit(gLibHandle);
    CcuPrimitivesImplDlInit(gLibHandle);
    HcclSymWinHostDlInit(gLibHandle);
}

// 初始化，线程安全：通过互斥锁串行化；成功初始化后不重复执行，失败时允许后续重试
void HcommDlInit(void)
{
    std::lock_guard<std::mutex> lock(gHcommDlInitMutex);
    if (gLibHandle != nullptr) {
        return;
    }

    DoHcommDlInit();
}

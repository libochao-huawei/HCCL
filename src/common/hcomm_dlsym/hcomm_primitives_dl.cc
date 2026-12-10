/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// DEFINE_WEAK_FUNC generates ABI-stub bodies that never touch their parameters
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "hcomm_primitives_dl.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include "log.h"

DEFINE_WEAK_FUNC(
    int32_t, HcommWriteWithNotifyOnThread, ThreadHandle thread, ChannelHandle channel, void* dst, const void* src,
    uint64_t len, uint32_t remoteNotifyIdx);
DEFINE_WEAK_FUNC(
    int32_t, HcommWriteReduceWithNotifyOnThread, ThreadHandle thread, ChannelHandle channel, void* dst, const void* src,
    uint64_t count, HcommDataType dataType, HcommReduceOp reduceOp, uint32_t remoteNotifyIdx);
DEFINE_WEAK_FUNC(
    int32_t, HcommWriteNbiOnThread, ThreadHandle thread, ChannelHandle channel, void* dst, const void* src,
    uint64_t len);
DEFINE_WEAK_FUNC(int32_t, HcommWriteNbi, ChannelHandle channel, void* dst, const void* src, uint64_t len);
DEFINE_WEAK_FUNC(
    int32_t, HcommWriteWithNotifyNbiOnThread, ThreadHandle thread, ChannelHandle channel, void* dst, const void* src,
    uint64_t len, uint32_t remoteNotifyIdx);
DEFINE_WEAK_FUNC(
    int32_t, HcommWriteWithNotifyNbi, ChannelHandle channel, void* dst, const void* src, uint64_t len,
    uint32_t remoteNotifyIdx);
DEFINE_WEAK_FUNC(
    int32_t, HcommReadNbiOnThread, ThreadHandle thread, ChannelHandle channel, void* dst, const void* src,
    uint64_t len);
DEFINE_WEAK_FUNC(int32_t, HcommReadNbi, ChannelHandle channel, void* dst, const void* src, uint64_t len);
DEFINE_WEAK_FUNC(
    int32_t, HcommReadReduceOnThread, ThreadHandle thread, ChannelHandle channel, void* dst, const void* src,
    uint64_t count, HcommDataType dataType, HcommReduceOp reduceOp);
DEFINE_WEAK_FUNC(int32_t, HcommChannelNotifyRecord, ChannelHandle channel, uint32_t remoteNotifyIdx);
DEFINE_WEAK_FUNC(int32_t, HcommChannelNotifyWait, ChannelHandle channel, uint32_t localNotifyIdx, uint32_t timeout);
DEFINE_WEAK_FUNC(
    int32_t, HcommThreadNotifyRecordOnThread, ThreadHandle thread, ThreadHandle dstThread, uint32_t dstNotifyIdx);
DEFINE_WEAK_FUNC(int32_t, HcommThreadNotifyWaitOnThread, ThreadHandle thread, uint32_t notifyIdx, uint32_t timeOut);
DEFINE_WEAK_FUNC(
    int32_t, HcommChannelNotifyRecordOnThread, ThreadHandle thread, ChannelHandle channel, uint32_t remoteNotifyIdx);
DEFINE_WEAK_FUNC(
    int32_t, HcommChannelNotifyWaitOnThread, ThreadHandle thread, ChannelHandle channel, uint32_t localNotifyIdx,
    uint32_t timeOut);
DEFINE_WEAK_FUNC(int32_t, HcommThreadSynchronize, ThreadHandle thread);
DEFINE_WEAK_FUNC(
    int32_t, HcommSendRequest, uint64_t handle, const char* msgTag, const void* src, size_t sizeByte, uint32_t* msgId);
DEFINE_WEAK_FUNC(int32_t, HcommWaitResponse, uint64_t handle, void* dst, size_t sizeByte, uint32_t* msgId);
DEFINE_WEAK_FUNC(int32_t, HcommFlush);
DEFINE_WEAK_FUNC(int32_t, HcommChannelFence, ChannelHandle channel);
DEFINE_WEAK_FUNC(int32_t, HcommFenceOnThread, ThreadHandle thread);
DEFINE_WEAK_FUNC(int32_t, HcommChannelFenceOnThread, ThreadHandle thread, ChannelHandle channel);
DEFINE_WEAK_FUNC(int32_t, HcommChannelDrainOnThread, ThreadHandle thread, ChannelHandle channel);
DEFINE_WEAK_FUNC(HcclResult, HcommThreadJoin, ThreadHandle thread, uint32_t timeout);
#ifdef HCOMM_TIMEOUT_FLOAT_TYPE
DEFINE_WEAK_FUNC(int32_t, HcommThreadResAcquireTimeOut, float timeOut);
DEFINE_WEAK_FUNC(int32_t, HcommSetNotifyWaitTimeOut, float timeOut);
#else
DEFINE_WEAK_FUNC(int32_t, HcommThreadResAcquireTimeOut, uint32_t timeOut);
DEFINE_WEAK_FUNC(int32_t, HcommSetNotifyWaitTimeOut, uint32_t timeOut);
#endif
DEFINE_WEAK_FUNC(int32_t, HcommThreadNotifyWaitOnThreadWithDefaultTimeout, ThreadHandle thread, uint32_t notifyIdx);
DEFINE_WEAK_FUNC(
    int32_t, HcommChannelNotifyWaitOnThreadWithDefaultTimeout, ThreadHandle thread, ChannelHandle channel,
    uint32_t localNotifyIdx);
DEFINE_WEAK_FUNC(int32_t, HcommChannelNotifyWaitWithDefaultTimeout, ChannelHandle channel, uint32_t localNotifyIdx);
DEFINE_WEAK_FUNC(int32_t, HcommAicpuTsTaskCacheLookup, const char* tag, bool* isHit);
DEFINE_WEAK_FUNC(int32_t, HcommAicpuTsTaskCacheStart, const char* tag, void** addrs, uint64_t* sizes, uint64_t count);
DEFINE_WEAK_FUNC(int32_t, HcommAicpuTsTaskCacheEnd, const char* tag);
DEFINE_WEAK_FUNC(int32_t, HcommAicpuTsTaskCacheExecute, const char* tag, void** addrs, uint64_t* sizes, uint64_t count);
DEFINE_WEAK_FUNC(int32_t, HcommAicpuTsTaskCacheClear, const char* tag);
DEFINE_WEAK_FUNC(
    int32_t, HcommLocalReduceOnThread, ThreadHandle thread, void* dst, const void* src, uint64_t count,
    HcommDataType dataType, HcommReduceOp reduceOp);
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
DEFINE_WEAK_FUNC(
    HcommResult, HcommEndpointCheckFeature, HcommEndpointFeatureType featureType, const EndpointDesc* endpointDesc,
    bool* value);
#endif

using HcclHcommBatchTransferOnThreadFunc
    = int32_t (*)(ThreadHandle, ChannelHandle, const HcclHcommBatchTransferDesc*, uint32_t);

static bool g_HcommBatchTransferOnThreadSupported = false;
static HcclHcommBatchTransferOnThreadFunc g_HcommBatchTransferOnThread = nullptr;

extern "C" bool HcommIsSupportHcommBatchTransferOnThread(void) { return g_HcommBatchTransferOnThreadSupported; }

extern "C" int32_t HcclHcommBatchTransferOnThread(
    ThreadHandle thread, ChannelHandle channel, const HcclHcommBatchTransferDesc* transferDescs,
    uint32_t transferDescNum)
{
    if (g_HcommBatchTransferOnThread == nullptr) {
        HCCL_COMPAT_ERROR("[HcclWrapper] HcommBatchTransferOnThread not supported");
        return -1;
    }
    return g_HcommBatchTransferOnThread(thread, channel, transferDescs, transferDescNum);
}

// ---------- 初始化函数 ----------
void HcommPrimitivesDlInit(void* libHcommHandle)
{
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWriteWithNotifyOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWriteReduceWithNotifyOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWriteNbiOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWriteNbi);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWriteWithNotifyNbiOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWriteWithNotifyNbi);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommReadNbiOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommReadNbi);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommReadReduceOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelNotifyRecord);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelNotifyWait);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommThreadNotifyRecordOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommThreadNotifyWaitOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelNotifyRecordOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelNotifyWaitOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommThreadSynchronize);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommSendRequest);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommWaitResponse);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommFlush);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelFence);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommFenceOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelFenceOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelDrainOnThread);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommThreadJoin);

    INIT_SUPPORT_FLAG(libHcommHandle, HcommThreadResAcquireTimeOut);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommSetNotifyWaitTimeOut);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommThreadNotifyWaitOnThreadWithDefaultTimeout);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelNotifyWaitOnThreadWithDefaultTimeout);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommChannelNotifyWaitWithDefaultTimeout);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommAicpuTsTaskCacheLookup);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommAicpuTsTaskCacheStart);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommAicpuTsTaskCacheEnd);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommAicpuTsTaskCacheExecute);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommAicpuTsTaskCacheClear);
    INIT_SUPPORT_FLAG(libHcommHandle, HcommLocalReduceOnThread);
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
    INIT_SUPPORT_FLAG(libHcommHandle, HcommEndpointCheckFeature);
#endif
    g_HcommBatchTransferOnThread
        = reinterpret_cast<HcclHcommBatchTransferOnThreadFunc>(HcclDlsym(libHcommHandle, "HcommBatchTransferOnThread"));
    if (g_HcommBatchTransferOnThread == nullptr) {
        g_HcommBatchTransferOnThreadSupported = false;
        HCCL_COMPAT_DEBUG("[HcclWrapper] %s not supported", "HcommBatchTransferOnThread");
    } else {
        g_HcommBatchTransferOnThreadSupported = true;
    }
    HCCL_INFO("[StuckDetect][Dl] LocalReduce=%d.", HcommIsSupportHcommLocalReduceOnThread() ? 1 : 0);
}

bool IsHcommDefaultTimeoutSupported()
{
    return HcommIsSupportHcommSetNotifyWaitTimeOut() && HcommIsSupportHcommThreadNotifyWaitOnThreadWithDefaultTimeout();
}

#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
// inline-reduce 特性复合判定所需的 write-reduce 传输符号：缺失时这些 bit 一律清零（bit序号=HostDpuFeatureId）
constexpr uint32_t DPU_INLINE_REDUCE_FEATURE_BITS
    = (1u << HOSTDPU_FEATURE_ID_NDA_INLINE_REDUCE) | (1u << HOSTDPU_FEATURE_ID_PROXY_INLINEREDUCE);

HcclResult HcclCheckDpuFeatureLocal(const EndpointDesc& hostDpuEndpoint, uint32_t queryBits, uint32_t* featureBitmap)
{
    if (featureBitmap == nullptr) {
        return HCCL_E_PARA;
    }
    *featureBitmap = 0;
    // 老版本HCOMM无特性查询接口：按不支持降级，不调用查询
    if (!HcommIsSupportHcommEndpointCheckFeature()) {
        HCCL_LOG_PRINT(HCCL, HCCL_LOG_WARN, "[HcclWrapper] HcommEndpointCheckFeature not supported: symbol missing");
        return HCCL_SUCCESS;
    }
    // 按HCOMM真实签名（hcomm_res.h）：以本端host侧EndpointDesc逐特性查询per-endpoint特性，结果按bit聚合。
    // 特性 ID 与 HCOMM 枚举逐值对齐（1=PROXY inline，HCOMM 以 INLINE_REDUCE 别名同值；3=PROXY）；
    // 旧版本不认识的 ID 由 HCOMM 返回失败，按不支持降级，无需版本门禁。
    for (int32_t featureId = HOSTDPU_FEATURE_ID_NDA; featureId < HOSTDPU_FEATURE_ID_MAX; featureId++) {
        const uint32_t featureBit = 1u << featureId;
        if ((queryBits & featureBit) == 0) {
            continue;
        }
        bool supported = false;
        HcclResult ret = static_cast<HcclResult>(
            HcommEndpointCheckFeature(static_cast<HcommEndpointFeatureType>(featureId), &hostDpuEndpoint, &supported));
        if (ret != HCCL_SUCCESS) {
            // 查询失败显式按不支持降级，禁止上抛（老HCOMM配新HCCL/未知featureType场景）
            HCCL_LOG_PRINT(
                HCCL, HCCL_LOG_WARN,
                "[HcclWrapper] HcommEndpointCheckFeature failed, featureId[%d], ret[%d], fallback to not supported",
                featureId, ret);
            continue;
        }
        if (supported) {
            *featureBitmap |= featureBit;
        }
    }
    // 复合判定：inline-reduce 特性还需 write-reduce 传输符号（老版本HCOMM缺失），任一缺失按不支持处理
    if (!HcommIsSupportHcommWriteReduceWithNotifyOnThread()) {
        *featureBitmap &= ~DPU_INLINE_REDUCE_FEATURE_BITS;
    }
    return HCCL_SUCCESS;
}
#endif

HcclResult HcclSetNotifyWaitTimeOut(uint32_t timeout)
{
    if (!HcommIsSupportHcommSetNotifyWaitTimeOut()) {
        return HCCL_E_NOT_SUPPORT;
    }
#ifdef HCOMM_TIMEOUT_FLOAT_TYPE
    return static_cast<HcclResult>(HcommSetNotifyWaitTimeOut(static_cast<float>(timeout)));
#else
    return static_cast<HcclResult>(HcommSetNotifyWaitTimeOut(timeout));
#endif
}

HcclResult HcclThreadResAcquireTimeOut(uint32_t timeout)
{
    if (!HcommIsSupportHcommThreadResAcquireTimeOut()) {
        return HCCL_E_NOT_SUPPORT;
    }
#ifdef HCOMM_TIMEOUT_FLOAT_TYPE
    return static_cast<HcclResult>(HcommThreadResAcquireTimeOut(static_cast<float>(timeout)));
#else
    return static_cast<HcclResult>(HcommThreadResAcquireTimeOut(timeout));
#endif
}

HcclResult HcclThreadNotifyWaitOnThreadDefault(ThreadHandle thread, uint32_t notifyIdx, uint32_t fallbackTimeout)
{
    if (HcommIsSupportHcommSetNotifyWaitTimeOut() && HcommIsSupportHcommThreadNotifyWaitOnThreadWithDefaultTimeout()) {
        return static_cast<HcclResult>(HcommThreadNotifyWaitOnThreadWithDefaultTimeout(thread, notifyIdx));
    }
    return static_cast<HcclResult>(HcommThreadNotifyWaitOnThread(thread, notifyIdx, fallbackTimeout));
}

HcclResult HcclChannelNotifyWaitOnThreadDefault(
    ThreadHandle thread, ChannelHandle channel, uint32_t localNotifyIdx, uint32_t fallbackTimeout)
{
    if (HcommIsSupportHcommSetNotifyWaitTimeOut() && HcommIsSupportHcommChannelNotifyWaitOnThreadWithDefaultTimeout()) {
        return static_cast<HcclResult>(
            HcommChannelNotifyWaitOnThreadWithDefaultTimeout(thread, channel, localNotifyIdx));
    }
    return static_cast<HcclResult>(HcommChannelNotifyWaitOnThread(thread, channel, localNotifyIdx, fallbackTimeout));
}

HcclResult HcclChannelNotifyWaitDefault(ChannelHandle channel, uint32_t localNotifyIdx, uint32_t fallbackTimeout)
{
    if (HcommIsSupportHcommSetNotifyWaitTimeOut() && HcommIsSupportHcommChannelNotifyWaitWithDefaultTimeout()) {
        return static_cast<HcclResult>(HcommChannelNotifyWaitWithDefaultTimeout(channel, localNotifyIdx));
    }
    return static_cast<HcclResult>(HcommChannelNotifyWait(channel, localNotifyIdx, fallbackTimeout));
}

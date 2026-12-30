/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <dlfcn.h>
#include <atomic>
#include <mutex>

// 仅对通过HCOMM_WEAK_SYMBOL声明weak的旧SDK生效，不能屏蔽其他宏或直接写入的weak属性。
// 最终libhccl.so的强定义需通过线下ELF检查确认。
#pragma push_macro("HCOMM_WEAK_SYMBOL")
#undef HCOMM_WEAK_SYMBOL
#define HCOMM_WEAK_SYMBOL
#include "hccl/hccl_comm.h"
#pragma pop_macro("HCOMM_WEAK_SYMBOL")

#include "dlsym_common.h"
#include "hcomm_dlsym.h"

namespace {

// 所有转发入口共享日志标记；仅去重诊断，句柄未就绪时仍允许后续调用重试。
std::atomic<bool> hasHandleNotReadyLogged{false};

// 每个入口独立缓存解析结果。句柄未就绪不固化失败，下次调用经统一初始化路径重试；
// 有效句柄中缺少符号才缓存缺席结论（旧HCOMM兼容），成功后不再进入初始化锁或loader锁。
template <typename Function>
class HcommFunctionCache {
public:
    Function Get(const char* name)
    {
        // 缓存的并发控制 已经解析过就直接返回，还没解析过就加锁
        if (resolved_.load(std::memory_order_acquire)) {
            return function_;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        if (resolved_.load(std::memory_order_relaxed)) {
            return function_;
        }
        // 通过HcommDlInit 以及 HcommGetLibHandle接口获取 libhcomm.so句柄
        HcommDlInit();
        void* handle = HcommGetLibHandle();
        if (handle == nullptr) {
            if (!hasHandleNotReadyLogged.exchange(true, std::memory_order_relaxed)) {
                HCCL_COMPAT_ERROR("[HcclWrapper] libhcomm handle is not ready for %s, retry next call", name);
            }
            return nullptr;
        }
        (void)::dlerror();
        void* symbol = HcclDlsym(handle, name);
        const char* error = ::dlerror();
        if (symbol == nullptr || error != nullptr) {
            HCCL_COMPAT_ERROR(
                "[HcclWrapper] failed to resolve %s: %s", name,
                error == nullptr ? "HcclDlsym returned null without a loader error" : error);
        } else {
            function_ = reinterpret_cast<Function>(symbol);
        }
        resolved_.store(true, std::memory_order_release);
        return function_;
    }

private:
    std::mutex mutex_;
    Function function_{nullptr};
    std::atomic<bool> resolved_{false};
};
} // namespace

// 生成同名转发函数 + 方法内部调用dlsym找到真实实现
#define HCCL_FORWARD_COMM_API(returnType, name, parameters, arguments, failure) \
    returnType name parameters                                                  \
    {                                                                           \
        static HcommFunctionCache<decltype(&name)> cache;                       \
        const auto function = cache.Get(#name);                                 \
        if (function == nullptr) {                                              \
            return failure;                                                     \
        }                                                                       \
        return function arguments;                                              \
    }

extern "C" {

// 覆盖 hccl/hccl_comm.h 中原带weak属性的接口，hccl/hccl_comm.h对应接口去掉WEAK属性
// HcclBarrier继续使用现有分发入口，HcclCommConfigInit仍由公共头内联实现。

HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommInitAll, (uint32_t ndev, int32_t* devices, HcclComm* comms), (ndev, devices, comms),
    HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(HcclResult, HcclCommDestroy, (HcclComm comm), (comm), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(HcclResult, HcclGetCommName, (HcclComm comm, char* commName), (comm, commName), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommInitClusterInfo, (const char* clusterInfo, uint32_t rank, HcclComm* comm),
    (clusterInfo, rank, comm), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommInitClusterInfoConfig,
    (const char* clusterInfo, uint32_t rank, HcclCommConfig* config, HcclComm* comm), (clusterInfo, rank, config, comm),
    HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCreateSubCommConfig,
    (HcclComm * comm, uint32_t rankNum, uint32_t* rankIds, uint64_t subCommId, uint32_t subCommRankId,
     HcclCommConfig* config, HcclComm* subComm),
    (comm, rankNum, rankIds, subCommId, subCommRankId, config, subComm), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(HcclResult, HcclGetRootInfo, (HcclRootInfo * rootInfo), (rootInfo), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommInitRootInfo, (uint32_t nRanks, const HcclRootInfo* rootInfo, uint32_t rank, HcclComm* comm),
    (nRanks, rootInfo, rank, comm), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommInitRootInfoConfig,
    (uint32_t nRanks, const HcclRootInfo* rootInfo, uint32_t rank, const HcclCommConfig* config, HcclComm* comm),
    (nRanks, rootInfo, rank, config, comm), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclSetConfig, (HcclConfig config, HcclConfigValue configValue), (config, configValue), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclGetConfig, (HcclConfig config, HcclConfigValue* configValue), (config, configValue),
    HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclGetRankSize, (HcclComm comm, uint32_t* rankSize), (comm, rankSize), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(HcclResult, HcclGetRankId, (HcclComm comm, uint32_t* rank), (comm, rank), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclGetCommAsyncError, (HcclComm comm, HcclResult* asyncError), (comm, asyncError), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(const char*, HcclGetErrorString, (HcclResult code), (code), "unknown error")
HCCL_FORWARD_COMM_API(uint32_t, HcclGetCommConfigCapability, (), (), 0)
HCCL_FORWARD_COMM_API(HcclResult, HcclCommSuspend, (HcclComm comm), (comm), HCCL_E_INTERNAL)
// 缺少旧版本可选Resume实现时，保持原兼容桩的失败返回值。
HCCL_FORWARD_COMM_API(HcclResult, HcclCommResume, (HcclComm comm), (comm), static_cast<HcclResult>(-1))
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommSetMemoryRange,
    (HcclComm comm, void* baseVirPtr, size_t size, size_t alignment, uint64_t flags),
    (comm, baseVirPtr, size, alignment, flags), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommUnsetMemoryRange, (HcclComm comm, void* baseVirPtr), (comm, baseVirPtr), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommActivateCommMemory,
    (HcclComm comm, void* virPtr, size_t size, size_t offset, aclrtDrvMemHandle handle, uint64_t flags),
    (comm, virPtr, size, offset, handle, flags), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommDeactivateCommMemory, (HcclComm comm, void* virPtr), (comm, virPtr), HCCL_E_INTERNAL)
HCCL_FORWARD_COMM_API(
    HcclResult, HcclCommWorkingDevNicSet, (HcclComm comm, uint32_t* ranks, bool* useBackup, uint32_t nRanks),
    (comm, ranks, useBackup, nRanks), HCCL_E_INTERNAL)

} // extern "C"

#undef HCCL_FORWARD_COMM_API

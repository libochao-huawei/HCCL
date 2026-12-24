/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "adapter.h"
#ifdef HOST_COMPILE
#include <atomic>
#include <cstring>
#include <dlfcn.h>
#include "acl/acl_rt.h"
#else
#include <cstdint>
#include <pthread.h>
#endif

namespace mc2_legacy {
#ifdef HOST_COMPILE
static std::atomic<const HostCallbacks*> hostCallbacks{nullptr};
extern "C" __attribute__((visibility("default"))) void HcclMc2BindHost(const HostCallbacks* callbacks)
{
    hostCallbacks.store(callbacks);
}

Abi Detect(void* pc)
{
    // Only the installed MC2 client is expected to use these private entries.
    Dl_info image{};
    if (!dladdr(pc, &image) || !image.dli_fname) {
        return Abi::UNKNOWN;
    }
    const char* slash = std::strrchr(image.dli_fname, '/');
    if (std::strcmp(slash ? slash + 1 : image.dli_fname, "libmc2_client.so") != 0) {
        return Abi::UNKNOWN;
    }

    // The client belongs to asc-devkit. The OPS version can differ from the Toolkit.
    char package[] = "asc-devkit";
    int32_t version = 0;
    if (aclsysGetVersionNum(package, &version) != ACL_SUCCESS) {
        return Abi::UNKNOWN;
    }
    constexpr int32_t VERSION_910 = 90100000;
    constexpr int32_t VERSION_920 = 90200000;
    if (version == VERSION_910) {
        return Abi::V910;
    }
    return version == VERSION_920 ? Abi::V920 : Abi::UNKNOWN;
}
#define MC2_CALLER() Detect(__builtin_extract_return_addr(__builtin_return_address(0)))
#else
// Only the two commercial servers are supported. With the required Init export,
// 9.2 calls Init (even for false) immediately before Instance on this thread.
// 9.1 starts at Instance. This protocol cannot identify unknown server builds.
enum class DeviceCallState { IDLE, INIT_920, INSTANCE_910, INSTANCE_920 };
// Store only the enum value, with nullptr denoting IDLE. No per-thread
// allocation or destructor may outlive the AICPU bridge.
class DeviceStateKey {
public:
    DeviceStateKey() : valid_(pthread_key_create(&key_, nullptr) == 0) {}
    ~DeviceStateKey()
    {
        if (valid_) {
            pthread_key_delete(key_);
        }
    }

    DeviceCallState Get() const
    {
        if (!valid_) {
            return DeviceCallState::IDLE;
        }
        return static_cast<DeviceCallState>(reinterpret_cast<uintptr_t>(pthread_getspecific(key_)));
    }

    bool Set(DeviceCallState state) const
    {
        return valid_ && pthread_setspecific(key_, reinterpret_cast<void*>(static_cast<uintptr_t>(state))) == 0;
    }

private:
    pthread_key_t key_{};
    bool valid_;
};

static DeviceStateKey callState;
#endif

#define MC2_INSTANCE "_ZN8ops_hccl21CollAlgExecRegistryV28InstanceEv"
#define MC2_GET "_ZN8ops_hccl21CollAlgExecRegistryV210GetAlgExecE11HcclCMDTypeRK"
#define MC2_RUN "_ZNK8ops_hccl15ExecuteSelector3RunERNS_7OpParamEPNS_27TopoInfoWithNetLayerDetailsERSs"
#define MC2_INIT "_ZN8ops_hccl39InitHcommBatchTransferOnThreadSupportedEb"
#ifdef HOST_COMPILE
#define MC2_FACTORY MC2_GET "Ss"
#else
#define MC2_FACTORY MC2_GET "NSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
#endif
// Both frozen clients return a unique_ptr indirectly. The caller owns the legacy executor.
using Factory = std::unique_ptr<Executor>(void*, int, const std::string&);
using Registry = void*();
using Select = int(void*, void*, void*, std::string&);
static Abi token910 = Abi::V910, token920 = Abi::V920, rejectToken = Abi::UNKNOWN;
Abi* Token(Abi abi)
{
    if (abi == Abi::V910) {
        return &token910;
    }
    if (abi == Abi::V920) {
        return &token920;
    }
    return &rejectToken;
}
} // namespace mc2_legacy
using namespace mc2_legacy;

#define MC2_ENTRY __attribute__((visibility("default"), noinline))
MC2_ENTRY Registry BridgeInstance asm(MC2_INSTANCE);
MC2_ENTRY Factory BridgeFactory asm(MC2_FACTORY);
MC2_ENTRY void* BridgeInstance()
{
#ifdef HOST_COMPILE
    return Token(MC2_CALLER());
#else
    switch (callState.Get()) {
        case DeviceCallState::IDLE:
            return Token(callState.Set(DeviceCallState::INSTANCE_910) ? Abi::V910 : Abi::UNKNOWN);
        case DeviceCallState::INIT_920:
            return Token(callState.Set(DeviceCallState::INSTANCE_920) ? Abi::V920 : Abi::UNKNOWN);
        default:
            callState.Set(DeviceCallState::IDLE);
            return Token(Abi::UNKNOWN);
    }
#endif
}

MC2_ENTRY std::unique_ptr<Executor> BridgeFactory(void* self, int cmd, const std::string& name)
{
#ifdef HOST_COMPILE
    if (self != &token910 && self != &token920) {
        return nullptr;
    }
    const auto* callbacks = hostCallbacks.load();
    if (callbacks == nullptr) {
        return nullptr;
    }
    return std::unique_ptr<Executor>(callbacks->create(*static_cast<Abi*>(self), cmd, name));
#else
    // Consume the pending Instance even when the token or route is invalid.
    const auto state = callState.Get();
    if (!callState.Set(DeviceCallState::IDLE)) {
        return nullptr;
    }
    const bool valid910 = state == DeviceCallState::INSTANCE_910 && self == &token910;
    const bool valid920 = state == DeviceCallState::INSTANCE_920 && self == &token920;
    if (!valid910 && !valid920) {
        return nullptr;
    }
    return std::unique_ptr<Executor>(Mc2Create(*static_cast<Abi*>(self), cmd, name));
#endif
}
#ifdef HOST_COMPILE
// The released selectors have no state.
constexpr int LEGACY_NOT_SUPPORTED = 5; // HCCL_E_NOT_SUPPORT in both frozen ABIs
using Constructor = void(void*);
MC2_ENTRY Constructor BridgeCtor asm("_ZN8ops_hccl15ExecuteSelectorC1Ev");
MC2_ENTRY Constructor BridgeBaseCtor asm("_ZN8ops_hccl15ExecuteSelectorC2Ev");
MC2_ENTRY void BridgeCtor(void*) {}
MC2_ENTRY void BridgeBaseCtor(void* storage) { BridgeCtor(storage); }
MC2_ENTRY Select BridgeRun asm(MC2_RUN);
MC2_ENTRY int BridgeRun(void*, void* param, void* topo, std::string& name)
{
    auto abi = MC2_CALLER();
    const auto* callbacks = hostCallbacks.load();
    return callbacks == nullptr ? LEGACY_NOT_SUPPORTED : callbacks->select(abi, param, topo, name);
}
// 9.1 and 9.2 resolve this entry during capability discovery but allocate resources locally.
// Never pass a legacy resource context into the native HCCL implementation.
#define MC2_RES                                                                                                   \
    "_ZN8ops_hccl13HcclGetAlgResEPvRNS_7OpParamERSt10unique_ptrINS_14InsCollAlgBaseESt14default_deleteIS4_EEPNS_" \
    "27TopoInfoWithNetLayerDetailsERS3_INS_26AlgResourceCtxSerializableES5_ISB_EEPS0_RbRKNS_16ResPackGraphModeE"
MC2_ENTRY int BridgeResource(void*, void*, void*, void*, void*, void**, bool&, const void*) asm(MC2_RES);
MC2_ENTRY int BridgeResource(void*, void*, void*, void*, void*, void**, bool&, const void*)
{
    return LEGACY_NOT_SUPPORTED;
}
#else
MC2_ENTRY int BridgeInit(bool supported) asm(MC2_INIT);
MC2_ENTRY int BridgeInit(bool supported)
{
    if (callState.Get() != DeviceCallState::IDLE) {
        callState.Set(DeviceCallState::IDLE);
        return -1;
    }
    const int ret = Mc2Init(supported);
    if (ret == 0 && !callState.Set(DeviceCallState::INIT_920)) {
        return -1;
    }
    return ret;
}
#endif

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <dlfcn.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <memory>

bool CheckOwner(void* handle, const char* symbol, const char* expected)
{
    void* address = dlsym(handle, symbol);
    Dl_info info{};
    if (!address || !dladdr(address, &info) || !info.dli_fname) {
        std::fprintf(stderr, "Cannot resolve owner of %s\n", symbol);
        return false;
    }
    const char* slash = std::strrchr(info.dli_fname, '/');
    std::printf("symbol=%s owner=%s\n", symbol, info.dli_fname);
    return std::strcmp(slash ? slash + 1 : info.dli_fname, expected) == 0;
}

bool CheckExports(void* handle)
{
    for (auto symbol : {"HcclAllReduce", "HcclAllGather", "HcclReduceScatter", "HcclAlltoAll", "HcclAlltoAllV"}) {
        if (!CheckOwner(handle, symbol, "libhccl.so")) {
            return false;
        }
    }
    // Use the same handle as the legacy client. Opening the bridge directly would mask a missing dependency.
    constexpr const char* symbols[] = {
        "_ZN8ops_hccl15ExecuteSelectorC1Ev",
        "_ZN8ops_hccl15ExecuteSelectorC2Ev",
        "_ZNK8ops_hccl15ExecuteSelector3RunERNS_7OpParamEPNS_27TopoInfoWithNetLayerDetailsERSs",
        "_ZN8ops_hccl21CollAlgExecRegistryV28InstanceEv",
        "_ZN8ops_hccl21CollAlgExecRegistryV210GetAlgExecE11HcclCMDTypeRKSs",
        ("_ZN8ops_hccl13HcclGetAlgResEPvRNS_7OpParamERSt10unique_ptrINS_14InsCollAlgBaseESt14default_deleteIS4_EEPNS_"
         "27TopoInfoWithNetLayerDetailsERS3_INS_26AlgResourceCtxSerializableES5_ISB_EEPS0_RbRKNS_16ResPackGraphModeE")};
    for (auto symbol : symbols) {
        if (!CheckOwner(handle, symbol, "libhccl_mc2_compat.so")) {
            return false;
        }
    }
#ifdef __GLIBC__
    // Loading native HCCL must not register an extra TLS module for the bridge.
    void* bridge = dlopen("libhccl_mc2_compat.so", RTLD_NOW | RTLD_NOLOAD);
    if (!bridge) {
        return false;
    }
    size_t module = 0;
    const int status = dlinfo(bridge, RTLD_DI_TLS_MODID, &module);
    dlclose(bridge);
    if (status != 0 || module != 0) {
        std::fprintf(stderr, "Unexpected MC2 bridge TLS module: status=%d id=%zu\n", status, module);
        return false;
    }
#endif
    using Select = int (*)(void*, void*, void*, std::string&);
    auto select = reinterpret_cast<Select>(dlsym(handle, symbols[2]));
    std::string name;
    alignas(16) unsigned char param[1768]{}, topo[256]{};
    // A valid single-level AllReduce must still be rejected outside libmc2_client.so.
    const int ranks = 2, levels = 1, engine = 2, cmd = 2;
    std::memcpy(topo + 4, &ranks, sizeof(ranks));
    std::memcpy(topo + 64, &levels, sizeof(levels));
    std::memcpy(topo + 68, &levels, sizeof(levels));
    std::memcpy(param + 1292, &engine, sizeof(engine));
    std::memcpy(param + 1480, &cmd, sizeof(cmd));
    std::memcpy(param + 1488, &cmd, sizeof(cmd));
    return select && select(nullptr, param, topo, name) == 5 && name.empty() && !dlsym(handle, "Mc2Create")
           && !dlsym(handle, "Mc2Select");
}

struct Executor {
    virtual ~Executor() = default;
    virtual std::string Describe() const = 0;
};

// Use the real caller DSO so the package version query and both factory slots are exercised.
// Both frozen layouts share the rank count, level count and level-0 shape offsets.
bool CheckClient(bool is910)
{
    void* client = dlopen("libmc2_client.so", RTLD_NOW | RTLD_LOCAL);
    if (!client) {
        std::fprintf(stderr, "%s\n", dlerror());
        return false;
    }
    using Select = int (*)(void*, void*, std::string&);
    using Factory = std::unique_ptr<Executor> (*)(int, const std::string&);
    auto select = reinterpret_cast<Select>(
        dlsym(client, "_ZN12mc2_ops_hccl13SelectViaCannERNS_7OpParamEPNS_27TopoInfoWithNetLayerDetailsERSs"));
    auto create = reinterpret_cast<Factory>(dlsym(client, "_ZN12mc2_ops_hccl17GetAlgExecViaCannE11HcclCMDTypeRKSs"));
    if (!select || !create) {
        return false;
    }
    alignas(16) unsigned char param[1768]{}, topo[256]{};
    const int ranks = 2, levels = 1;
    std::memcpy(topo + 4, &ranks, sizeof(ranks));
    std::memcpy(topo + 64, &levels, sizeof(levels));
    std::memcpy(topo + 68, &levels, sizeof(levels));
    for (int engine : {2, 3}) {
        std::memcpy(param + 1292, &engine, sizeof(engine));
        for (int cmd : {2, 8, 10}) {
            std::memcpy(param + (is910 ? 1480 : 1488), &cmd, sizeof(cmd));
            std::string name;
            auto status = select(param, topo, name);
            std::printf("engine=%d cmd=%d rc=%d name=%s\n", engine, cmd, status, name.c_str());
            if (cmd == 10 && !is910) {
                if (status == 0) {
                    return false;
                }
                continue;
            }
            if (status != 0 || name.empty()) {
                return false;
            }
            auto exec = create(cmd, name);
            if (!exec || exec->Describe() != name || create(cmd, "invalid")) {
                return false;
            }
            // A failed lookup must not disturb a live executor or the shared registry.
            auto next = create(cmd, name);
            if (!next || next == exec || next->Describe() != name || exec->Describe() != name) {
                return false;
            }
        }
    }
    return true;
}

// g++ -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 host.cc -ldl -o host
// Run with the extracted lib64 first on LD_LIBRARY_PATH. Supply 910 or 920
// with a commercial Toolkit, or omit the argument for a native loader check.
int main(int argc, char** argv)
{
    auto handle = dlopen("libhccl.so", RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        std::fprintf(stderr, "%s\n", dlerror());
        return 1;
    }
    if (!CheckExports(handle)) {
        return 2;
    }
    if (argc == 1) {
        return 0;
    }
    if (argc != 2 || (std::strcmp(argv[1], "910") && std::strcmp(argv[1], "920"))) {
        return 3;
    }
    return CheckClient(std::strcmp(argv[1], "910") == 0) ? 0 : 4;
}

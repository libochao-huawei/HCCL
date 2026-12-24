/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Linux: g++ -std=c++17 -pthread -rdynamic -Isrc/mc2_legacy test/st/mc2_legacy/device.cc
//        src/mc2_legacy/bridge.cc -ldl -o device_test
#include "adapter.h"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <thread>

namespace {
using namespace mc2_legacy;
using Init = int (*)(bool);
using Instance = void* (*)();
using Factory = std::unique_ptr<Executor> (*)(void*, int, const std::string&);
thread_local Abi created = Abi::UNKNOWN;
thread_local int initResult = 0;
thread_local bool lastSupported = false;

void Check(bool ok, int line)
{
    if (!ok) {
        std::fprintf(stderr, "Device bridge test failed at line %d\n", line);
        std::abort();
    }
}
#define CHECK_DEVICE(expr) Check((expr), __LINE__)

struct Bridge {
    Init init = reinterpret_cast<Init>(dlsym(RTLD_DEFAULT, "_ZN8ops_hccl39InitHcommBatchTransferOnThreadSupportedEb"));
    Instance instance
        = reinterpret_cast<Instance>(dlsym(RTLD_DEFAULT, "_ZN8ops_hccl21CollAlgExecRegistryV28InstanceEv"));
    Factory factory = reinterpret_cast<Factory>(dlsym(
        RTLD_DEFAULT, "_ZN8ops_hccl21CollAlgExecRegistryV210GetAlgExecE11HcclCMDTypeRKNSt7__cxx1112basic_"
                      "stringIcSt11char_traitsIcESaIcEEE"));

    void Expect(void* token, Abi expected) const
    {
        created = Abi::UNKNOWN;
        factory(token, 0, "test");
        CHECK_DEVICE(created == expected);
    }

    void Run(bool newer, bool supported) const
    {
        if (newer) {
            CHECK_DEVICE(init(supported) == 0 && lastSupported == supported);
        }
        Expect(instance(), newer ? Abi::V920 : Abi::V910);
    }
};
} // namespace

namespace mc2_legacy {
int Mc2Init(bool supported)
{
    lastSupported = supported;
    return initResult;
}

// A failing factory lets every subsequent request check cleanup after failure.
Executor* Mc2Create(Abi abi, int, const std::string&)
{
    created = abi;
    return nullptr;
}
} // namespace mc2_legacy

int main()
{
    const Bridge bridge;
    CHECK_DEVICE(bridge.init && bridge.instance && bridge.factory);
    auto old = bridge.instance();
    bridge.Expect(old, Abi::V910);
    bridge.Expect(old, Abi::UNKNOWN);
    CHECK_DEVICE(bridge.init(true) == 0);
    auto newer = bridge.instance();
    bridge.Expect(old, Abi::UNKNOWN);
    bridge.instance();
    bridge.Expect(newer, Abi::UNKNOWN);
    bridge.instance();
    bridge.Expect(bridge.instance(), Abi::UNKNOWN);
    CHECK_DEVICE(bridge.init(false) == 0 && bridge.init(true) != 0);
    bridge.Run(false, false);
    initResult = 7;
    CHECK_DEVICE(bridge.init(true) == 7);
    initResult = 0;
    bridge.Run(false, false);

    // Force a 9.1 call between Init and Instance of a different thread.
    CHECK_DEVICE(bridge.init(false) == 0 && !lastSupported);
    std::thread other([&bridge] {
        bridge.Run(false, false);
    });
    other.join();
    bridge.Expect(bridge.instance(), Abi::V920);

    // A different thread cannot consume our pending Instance, even with the right token.
    CHECK_DEVICE(bridge.init(true) == 0);
    auto pending = bridge.instance();
    std::thread foreign([&bridge, pending] {
        bridge.Expect(pending, Abi::UNKNOWN);
        CHECK_DEVICE(bridge.init(false) == 0); // Exit with an unconsumed 9.2 Init.
    });
    foreign.join();
    bridge.Expect(pending, Abi::V920);

    auto repeat = [&bridge] {
        for (int i = 0; i < 1000; ++i) {
            bridge.Run(false, false);
            bridge.Run(true, i % 2 == 0);
        }
    };
    std::thread worker(repeat);
    repeat();
    worker.join();
    std::puts("Device bridge test passed");
    return 0;
}

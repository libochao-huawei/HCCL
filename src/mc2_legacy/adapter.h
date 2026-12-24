/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <memory>
#include <string>

namespace mc2_legacy {
enum class Abi { UNKNOWN, V910, V920 };
struct Executor {
    virtual ~Executor() = default;
    virtual std::string Describe() const = 0;
};
extern "C" Executor* Mc2Create(Abi abi, int cmd, const std::string& name);
extern "C" int Mc2Select(Abi abi, const void* param, const void* topo, std::string& name);
extern "C" int Mc2Init(bool supported);

#ifdef HOST_COMPILE
// Private contract between the two DSOs shipped in the same HCCL package.
struct HostCallbacks {
    decltype(&Mc2Select) select;
    decltype(&Mc2Create) create;
};
extern "C" void HcclMc2BindHost(const HostCallbacks* callbacks);
#endif
} // namespace mc2_legacy

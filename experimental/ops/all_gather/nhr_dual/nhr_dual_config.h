/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_EXPERIMENTAL_NHR_DUAL_CONFIG_H
#define HCCL_EXPERIMENTAL_NHR_DUAL_CONFIG_H

#include <cstdlib>
#include <string>

namespace ops_hccl_experimental {
inline bool IsNHRDualEnabled()
{
    const char* value = std::getenv("HCCL_EXPERIMENTAL_NHR_DUAL");
    return value != nullptr && std::string(value) == "true";
}
} // namespace ops_hccl_experimental

#endif // HCCL_EXPERIMENTAL_NHR_DUAL_CONFIG_H

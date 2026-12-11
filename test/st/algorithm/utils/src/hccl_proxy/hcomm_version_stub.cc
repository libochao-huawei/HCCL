/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>

#include "hcomm_dlsym.h"
#include "st_hcomm_version.h"

/*
 * ST 桩：插桩生产库的 GetHcommVersion。原型取自生产头文件 hcomm_dlsym.h，签名漂移由编译器拦截。
 * 生产实现内的进程级 gHcommVersion 缓存因此不参与 ST 版本判定，本桩每次调用实时读取 ST_HCOMM_VERSION。
 * aclrt_stub.cc 的 aclsysGetVersionNum 桩通常不会被执行（生产 GetHcommVersion 已被本桩接管），
 * 两处版本口径统一由 st_hcomm_version.h 提供。
 */
extern "C" HcclResult GetHcommVersion(int32_t* version)
{
    if (version == nullptr) {
        return HCCL_E_PTR;
    }
    *version = StHcommVersionFromEnv();
    return HCCL_SUCCESS;
}

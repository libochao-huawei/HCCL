/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl_version_stub.h"

#include <cstdint>

#include "acl/acl_rt.h"
#include "securec.h"

int g_utAclVerRet = 0;
const char* g_utAclVerStr = "26.3.0";
int g_utAclVerCalls = 0;

extern "C" aclError aclsysGetVersionStr(char* pkgName, char* versionStr)
{
    (void)pkgName;
    ++g_utAclVerCalls;
    if (versionStr == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (g_utAclVerRet != ACL_SUCCESS) {
        return g_utAclVerRet;
    }
    if (strcpy_s(versionStr, ACL_PKG_VERSION_MAX_SIZE, g_utAclVerStr) != EOK) {
        return ACL_ERROR_FAILURE;
    }
    return ACL_SUCCESS;
}

extern "C" aclError aclsysGetVersionNum(char* pkgName, int32_t* versionNum)
{
    (void)pkgName;
    if (versionNum != nullptr) {
        *versionNum = 0;
    }
    return ACL_SUCCESS;
}

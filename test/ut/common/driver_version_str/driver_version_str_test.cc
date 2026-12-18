/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstring>

#include "acl_version_stub.h"
#include "hcomm_dlsym.h"

TEST(DriverVersionStrTest, CoversQueryFailureSuccessAndBufferBounds)
{
    char buf[DRIVER_VERSION_STR_MAX_LEN] = {0};

    // 空参数：不触发查询
    EXPECT_EQ(GetDriverVersionStr(nullptr, sizeof(buf)), HCCL_E_PTR);
    EXPECT_EQ(GetDriverVersionStr(buf, 0), HCCL_E_PTR);
    EXPECT_EQ(g_utAclVerCalls, 0);

    // 查询失败：返回错误
    g_utAclVerRet = 1;
    g_utAclVerStr = "26.3.0";
    EXPECT_EQ(GetDriverVersionStr(buf, sizeof(buf)), HCCL_E_RUNTIME);
    EXPECT_EQ(g_utAclVerCalls, 1);

    g_utAclVerRet = 0;
    ASSERT_EQ(GetDriverVersionStr(buf, sizeof(buf)), HCCL_SUCCESS);
    EXPECT_STREQ(buf, "26.3.0");
    EXPECT_EQ(g_utAclVerCalls, 2);

    g_utAclVerStr = "26.4.0";
    (void)memset(buf, 0, sizeof(buf));
    ASSERT_EQ(GetDriverVersionStr(buf, sizeof(buf)), HCCL_SUCCESS);
    EXPECT_STREQ(buf, "26.4.0");
    EXPECT_EQ(g_utAclVerCalls, 3);

    // 输出缓冲区不足：返回错误
    EXPECT_EQ(GetDriverVersionStr(buf, 2), HCCL_E_PARA);
}

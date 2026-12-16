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

#include <cstdlib>

#include "alg_env_config.h"

using namespace ops_hccl;

// ParseExecTimeout 是用户越界配置的真正拦截点：验证上限接受/拒绝与小数原值保留。
class ParseExecTimeoutTest : public testing::Test {
protected:
    void SetUp() override { unsetenv("HCCL_EXEC_TIMEOUT"); }
    void TearDown() override { unsetenv("HCCL_EXEC_TIMEOUT"); }
};

TEST_F(ParseExecTimeoutTest, AcceptsInt32Max)
{
    setenv("HCCL_EXEC_TIMEOUT", "2147483647", 1);
    EXPECT_EQ(ParseExecTimeout(), HCCL_SUCCESS);
    double value = 0.0;
    ASSERT_TRUE(GetExternalInputExecTimeout(value));
    EXPECT_DOUBLE_EQ(value, 2147483647.0);
}

TEST_F(ParseExecTimeoutTest, RejectsAboveInt32Max)
{
    setenv("HCCL_EXEC_TIMEOUT", "2147483648", 1);
    EXPECT_EQ(ParseExecTimeout(), HCCL_E_PARA);
    double value = 123.0;
    EXPECT_FALSE(GetExternalInputExecTimeout(value));
}

TEST_F(ParseExecTimeoutTest, KeepsFractionRawValue)
{
    setenv("HCCL_EXEC_TIMEOUT", "0.5", 1);
    EXPECT_EQ(ParseExecTimeout(), HCCL_SUCCESS);
    double value = 0.0;
    ASSERT_TRUE(GetExternalInputExecTimeout(value));
    EXPECT_DOUBLE_EQ(value, 0.5);
}

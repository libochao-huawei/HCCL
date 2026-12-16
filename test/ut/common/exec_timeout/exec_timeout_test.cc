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
#include <mockcpp/mockcpp.hpp>

#include <cstdint>

#include "alg_env_config.h"
#include "op_common.h"

using namespace ops_hccl;

// SetExecTimeout：HCCL_EXEC_TIMEOUT 的小数秒在 AICPU 侧向上取整（std::ceil）。
// 环境变量解析结果通过 MOCKER 注入，用例聚焦取整与边界语义。
class ExecTimeoutTest : public testing::Test {
protected:
    void TearDown() override { GlobalMockObject::verify(); }

    u32 ApplyTimeout(double envValue)
    {
        MOCKER(GetExternalInputExecTimeout).stubs().with(outBound(envValue)).will(returnValue(true));
        OpParam param{};
        param.opConfig.execTimeout = UINT32_MAX;
        EXPECT_EQ(SetExecTimeout(param), HCCL_SUCCESS);
        return param.opConfig.execTimeout;
    }
};

// 0.5 秒：旧实现截断为 0（永不超时），新实现向上取整为 1 秒。
TEST_F(ExecTimeoutTest, FractionRoundsUp) { EXPECT_EQ(ApplyTimeout(0.5), 1u); }

// 0 秒：保持“永不超时”语义，不应被取整为 1。
TEST_F(ExecTimeoutTest, ZeroKeepsNeverTimeout) { EXPECT_EQ(ApplyTimeout(0.0), 0u); }

// 两位小数：300.55 向上取整为 301。
TEST_F(ExecTimeoutTest, TwoDecimalPlacesRoundsUp) { EXPECT_EQ(ApplyTimeout(300.55), 301u); }

// 整数：1.0 保持 1，不因取整发生漂移。
TEST_F(ExecTimeoutTest, IntegerWithDecimalKeepsValue) { EXPECT_EQ(ApplyTimeout(1.0), 1u); }

// int32 上界：2147483647 恰好可接受，取整不改变该值。
TEST_F(ExecTimeoutTest, AtInt32MaxKeepsValue)
{
    EXPECT_EQ(ApplyTimeout(static_cast<double>(INT32_MAX)), static_cast<u32>(INT32_MAX));
}

// 超过 int32 上界：回落默认超时。
TEST_F(ExecTimeoutTest, AboveInt32MaxFallsBackToDefault)
{
    MOCKER(GetExternalInputExecTimeout)
        .stubs()
        .with(outBound(static_cast<double>(INT32_MAX) + 1.0))
        .will(returnValue(true));
    OpParam param{};
    // 哨兵值：与合法取值和默认值都不同，避免用例未走到回落分支时误绿
    param.opConfig.execTimeout = UINT32_MAX;
    EXPECT_EQ(SetExecTimeout(param), HCCL_SUCCESS);
    EXPECT_EQ(param.opConfig.execTimeout, CUSTOM_TIMEOUT);
}

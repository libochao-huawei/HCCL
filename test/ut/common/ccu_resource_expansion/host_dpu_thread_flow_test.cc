/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// IsHostDpuThreadNewFlowEnabled UT：只由 hcomm 版本门控（版本不足走老流程，满足走 DPU 线程新流程），
// 不访问通信域 ctx，也不查询算法配置
#include <gtest/gtest.h>

#include <string>

#include "dlhcomm_function.h"
#include "hcomm_stub.h"
#include "op_common.h"
#include "securec.h"

namespace ops_hccl {
// 提供 DlHcommFunction 单例的定义供 op_common.cc 链接，不加载真实 HCOMM 动态库；配置查询函数指针由用例注入。
DlHcommFunction& DlHcommFunction::GetInstance()
{
    static DlHcommFunction instance;
    return instance;
}

DlHcommFunction::~DlHcommFunction() = default;
} // namespace ops_hccl

using namespace ops_hccl;
using namespace ut_stub;

namespace {
constexpr const char* RHD_CONFIG = "barrier:sequence{level0=mesh,level1=rhd}";

class HostDpuThreadFlowTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_resources = MockResources{};
        g_resources.hcommVersion = CANN_VERSION(9, 3, 0);
        // 通信域算法配置查询桩：记录查询次数，被查询时返回 commConfig_
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo
            = [this](HcclComm, HcclConfigType type, uint32_t length, void* buffer) {
                  ++configQueries_;
                  EXPECT_EQ(type, static_cast<HcclConfigType>(HCCL_CONFIG_TYPE_HCCL_ALGO));
                  if (strcpy_s(static_cast<char*>(buffer), length, commConfig_.c_str()) != EOK) {
                      return HCCL_E_INTERNAL;
                  }
                  return HCCL_SUCCESS;
              };
    }

    void TearDown() override
    {
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo = nullptr;
        g_resources = MockResources{};
    }

    HcclComm CommA() { return static_cast<HcclComm>(&commA_); }

    int commA_ = 0;
    std::string commConfig_;
    uint32_t configQueries_ = 0;
};

TEST_F(HostDpuThreadFlowTest, PreservesVersionBoundary)
{
    // 9.3.0 的 beta 版本与更低版本均不满足门控
    for (int32_t version : {CANN_VERSION(9, 3, 0, 2), CANN_VERSION(9, 3, 0) - 1}) {
        g_resources.hcommVersion = version;
        EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(CommA()));
    }
    g_resources.hcommVersion = CANN_VERSION(9, 3, 0);
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommA()));
}

TEST_F(HostDpuThreadFlowTest, RhdConfigurationTakesNewFlow)
{
    commConfig_ = RHD_CONFIG;
    // 含 rhd 的配置同样由版本门控：版本不足仍走老流程，版本满足走新流程
    g_resources.hcommVersion = CANN_VERSION(9, 3, 0) - 1;
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(CommA()));
    g_resources.hcommVersion = CANN_VERSION(9, 3, 0);
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommA()));
}

TEST_F(HostDpuThreadFlowTest, DoesNotTouchCtxOrAlgoConfig)
{
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommA()));
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommA()));
    // 判定不读写通信域 ctx，也不查询算法配置
    EXPECT_TRUE(g_resources.contextQueries.empty());
    EXPECT_TRUE(g_resources.contexts.empty());
    EXPECT_EQ(configQueries_, 0U);
}
} // namespace

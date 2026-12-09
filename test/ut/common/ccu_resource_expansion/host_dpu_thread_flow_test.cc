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

#include <array>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "dlhcomm_function.h"
#include "hcomm_stub.h"
#include "op_common.h"
#include "securec.h"

namespace ops_hccl {
// 仅注入通信域配置查询，不加载真实HCOMM动态库。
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
constexpr const char* NHR_CONFIG = "barrier:sequence{level0=mesh,level1=nhr}";

class HostDpuThreadFlowTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_resources = MockResources{};
        g_resources.hcommVersion = CANN_VERSION(9, 3, 0);
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo
            = [this](HcclComm comm, HcclConfigType type, uint32_t length, void* buffer) {
                  ++queryCalls_;
                  EXPECT_EQ(type, static_cast<HcclConfigType>(HCCL_CONFIG_TYPE_HCCL_ALGO));
                  if (queryResult_ != HCCL_SUCCESS) {
                      return queryResult_;
                  }
                  const std::string& config = commConfigs_[comm];
                  return strcpy_s(static_cast<char*>(buffer), length, config.c_str()) == EOK ? HCCL_SUCCESS :
                                                                                               HCCL_E_INTERNAL;
              };
    }

    void TearDown() override
    {
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo = nullptr;
        g_resources = MockResources{};
    }

    HcclComm CommA() { return static_cast<HcclComm>(&commA_); }
    HcclComm CommB() { return static_cast<HcclComm>(&commB_); }
    HcclComm CommC() { return static_cast<HcclComm>(&commC_); }
    // 冻结语义下同一通信域内不可复用配置组合，逐场景取独立假comm（低位基数避开高位栈地址）
    HcclComm FreshComm() { return reinterpret_cast<HcclComm>(static_cast<uintptr_t>(FRESH_COMM_BASE + ++commSeq_)); }

    static constexpr uintptr_t FRESH_COMM_BASE = 0x10000;
    int commA_ = 0;
    int commB_ = 0;
    int commC_ = 0;
    uint32_t commSeq_ = 0;
    std::map<HcclComm, std::string> commConfigs_;
    HcclResult queryResult_ = HCCL_SUCCESS;
    uint32_t queryCalls_ = 0;
};

TEST_F(HostDpuThreadFlowTest, PreservesVersionBoundary)
{
    for (int version : {CANN_VERSION(9, 3, 0, 2), CANN_VERSION(9, 3, 0) - 1}) {
        g_resources.hcommVersion = version;
        EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(CommA()));
    }
    EXPECT_EQ(queryCalls_, 0U);
    g_resources.hcommVersion = CANN_VERSION(9, 3, 0);
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommA()));
    EXPECT_EQ(queryCalls_, 1U);
}

TEST_F(HostDpuThreadFlowTest, EffectiveConfigurationControlsNewFlow)
{
    const struct {
        const char* env;
        const char* config;
        bool newFlow;
    } cases[] = {
        {"EmptyString", "", true},
        {"", "", true},
        {NHR_CONFIG, NHR_CONFIG, true},
        {RHD_CONFIG, "", false},
        {"EmptyString", RHD_CONFIG, false},
        {RHD_CONFIG, NHR_CONFIG, true},
        {NHR_CONFIG, RHD_CONFIG, false},
        {"barrier:sequence{level0=mesh,level1=RhD}", "", false},
        {"barrier:sequence{level0=mesh,level1=RhD}", NHR_CONFIG, true},
        {NHR_CONFIG, "barrier:sequence{level0=mesh,level1=RHD}", false},
    };
    for (const auto& testCase : cases) {
        SCOPED_TRACE(std::string("env=") + testCase.env + ", config=" + testCase.config);
        g_resources.algoEnv = testCase.env;
        HcclComm comm = FreshComm();
        commConfigs_[comm] = testCase.config;
        EXPECT_EQ(IsHostDpuThreadNewFlowEnabled(comm), testCase.newFlow);
    }
}

TEST_F(HostDpuThreadFlowTest, SupportsMixedFlowsAcrossCommunicationDomains)
{
    commConfigs_[CommA()] = RHD_CONFIG;
    commConfigs_[CommB()] = NHR_CONFIG;
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(CommA()));
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommB()));
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommC()));
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(CommA()));
    g_resources.algoEnv = RHD_CONFIG;
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(CommA()));
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommB()));
    // CommC 首读时刻 env 为空已冻结为新接口，中途改 env 不得翻转
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommC()));
    // env=rhd 时刻新建的域按当下配置判旧接口，各域冻结互不影响
    HcclComm lateComm = FreshComm();
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(lateComm));
    g_resources.algoEnv = "EmptyString";
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommB()));
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(CommC()));
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(lateComm));
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
}

TEST_F(HostDpuThreadFlowTest, FreezesFirstDecisionPerCommunicationDomain)
{
    HcclComm comm = FreshComm();
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(comm));
    const uint32_t queriesAfterFirst = queryCalls_;
    // 命中冻结结果后不再发起配置查询，env/域配置变化均不翻转本域接口
    g_resources.algoEnv = RHD_CONFIG;
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(comm));
    commConfigs_[comm] = RHD_CONFIG;
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(comm));
    EXPECT_EQ(queryCalls_, queriesAfterFirst);
    // 其他域不受本域冻结影响，按各自首读时刻的配置判定
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
    g_resources.algoEnv = "EmptyString";
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
}

TEST_F(HostDpuThreadFlowTest, ConcurrentFirstReadsAgreeOnFrozenValue)
{
    HcclComm comm = FreshComm();
    commConfigs_[comm] = ""; // 预置键：并发下 mock 配置查询不再向 map 插入
    std::array<bool, 8> results{};
    std::vector<std::thread> threads;
    for (size_t i = 0; i < results.size(); i++) {
        threads.emplace_back([comm, &results, i]() {
            results[i] = IsHostDpuThreadNewFlowEnabled(comm);
        });
    }
    for (auto& t : threads) {
        t.join();
    }
    for (bool r : results) {
        EXPECT_TRUE(r);
    }
    // 并发首读经锁串行：仅首个调用现算并建ctx，其余线程命中冻结值不再发起配置查询
    EXPECT_EQ(queryCalls_, 1U);
    EXPECT_EQ(g_resources.contexts.size(), 1U);
}

TEST_F(HostDpuThreadFlowTest, FrozenNewFlowCreateFailureFallsBackToFreshDecision)
{
    // 冻结结果写入失败（如并发首读重复创建）时退化为逐次现判，不改变单次判定正确性
    g_resources.contextCreateResult = HCCL_E_PARA;
    HcclComm comm = FreshComm();
    g_resources.algoEnv = "EmptyString";
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(comm));
    g_resources.algoEnv = RHD_CONFIG;
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(comm));
    g_resources.algoEnv = "EmptyString";
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(comm));
}

TEST_F(HostDpuThreadFlowTest, MissingOrFailedCommQueryKeepsEnvironmentDecision)
{
    queryResult_ = HCCL_E_INTERNAL;
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
    g_resources.algoEnv = RHD_CONFIG;
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
    DlHcommFunction::GetInstance().dlHcclConfigGetInfo = nullptr;
    EXPECT_FALSE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
    g_resources.algoEnv = "EmptyString";
    EXPECT_TRUE(IsHostDpuThreadNewFlowEnabled(FreshComm()));
}
} // namespace

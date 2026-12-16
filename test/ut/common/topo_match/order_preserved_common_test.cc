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

#include "order_preserved_common.h"

namespace {
int g_hcommVersion = CANN_VERSION(9, 3, 0);
}

extern "C" HcclResult GetHcommVersion(int32_t* version)
{
    if (version != nullptr) {
        *version = g_hcommVersion;
    }
    return HCCL_SUCCESS;
}

namespace ops_hccl {
namespace {
    u8 g_environmentLevel = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_DISABLE);
    uint32_t g_deterministicLevel = static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_DISABLE);
    HcclComm g_queriedComm = nullptr;
} // namespace

const u8& GetExternalInputHcclDeterministic() { return g_environmentLevel; }

DlHcommFunction::~DlHcommFunction() = default;

DlHcommFunction& DlHcommFunction::GetInstance()
{
    static DlHcommFunction instance;
    return instance;
}

namespace {

    void SetCommDeterministicLevel(uint32_t deterministicLevel)
    {
        g_hcommVersion = CANN_VERSION(9, 3, 0);
        g_deterministicLevel = deterministicLevel;
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo
            = [](HcclComm comm, HcclConfigType, uint32_t, void* info) -> HcclResult {
            g_queriedComm = comm;
            *static_cast<uint32_t*>(info) = g_deterministicLevel;
            return HCCL_SUCCESS;
        };
    }

    OpParam MakeStrictSupportedParam()
    {
        OpParam param{};
        param.opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
        param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP16;
        param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
        return param;
    }

    TEST(OrderPreservedCommonTest, UsesEnvironmentLevelThroughHcomm930Beta1)
    {
        int commToken = 0;
        const int savedHcommVersion = g_hcommVersion;
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));
        const u8 savedEnvironmentLevel = g_environmentLevel;
        g_environmentLevel = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_ENABLE);
        for (int version : {CANN_VERSION(9, 2, 2), CANN_VERSION(9, 3, 0, 1)}) {
            g_hcommVersion = version;
            g_queriedComm = nullptr;
            EXPECT_EQ(GetDeterministicLevel(&commToken), g_environmentLevel);
            EXPECT_EQ(g_queriedComm, nullptr);
        }
        g_environmentLevel = savedEnvironmentLevel;
        g_hcommVersion = savedHcommVersion;
    }

    TEST(OrderPreservedCommonTest, UsesDeterministicLevelFromComm)
    {
        OpParam param = MakeStrictSupportedParam();
        int commToken = 0;
        param.hcclComm = &commToken;

        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));
        g_hcommVersion = CANN_VERSION(9, 3, 0, 2);
        EXPECT_TRUE(IsNeedStrictModeForOrderPreserved(param, 4));
        EXPECT_EQ(g_queriedComm, param.hcclComm);

        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_ENABLE));
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));

        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_DISABLE));
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
    }

    TEST(OrderPreservedCommonTest, KeepsExistingStrictEligibilityConditions)
    {
        OpParam param = MakeStrictSupportedParam();
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));

        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, MIN_STRICT_RANK_NUM_ORDER_PRESERVED));

        param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_INT32;
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));

        param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP16;
        param.reduceType = HcclReduceOp::HCCL_REDUCE_MAX;
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
    }

    TEST(OrderPreservedCommonTest, SupportsReduceScatterVInStrictGate)
    {
        OpParam param{};
        param.opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V;
        param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
        param.vDataDes = {nullptr, nullptr, HcclDataType::HCCL_DATA_TYPE_FP16};
        int commToken = 0;
        param.hcclComm = &commToken;

        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));
        g_queriedComm = nullptr;

        EXPECT_TRUE(IsNeedStrictModeForOrderPreserved(param, 4));
        EXPECT_EQ(g_queriedComm, param.hcclComm);
    }

    TEST(OrderPreservedCommonTest, ReduceScatterVReadsDataTypeFromVDataDes)
    {
        OpParam param{};
        param.opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V;
        param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));

        // vDataDes 为浮点、DataDes 为非浮点：应取 vDataDes.dataType → true
        param.vDataDes = {nullptr, nullptr, HcclDataType::HCCL_DATA_TYPE_FP16};
        param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_INT32;
        EXPECT_TRUE(IsNeedStrictModeForOrderPreserved(param, 4));

        // vDataDes 为非浮点、DataDes 为浮点：仍取 vDataDes.dataType → false
        param.vDataDes = {nullptr, nullptr, HcclDataType::HCCL_DATA_TYPE_INT32};
        param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP16;
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
    }

    TEST(OrderPreservedCommonTest, ReduceScatterVKeepsOtherStrictConditions)
    {
        OpParam param{};
        param.opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V;
        param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
        param.vDataDes = {nullptr, nullptr, HcclDataType::HCCL_DATA_TYPE_FP16};
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));

        param.vDataDes = {nullptr, nullptr, HcclDataType::HCCL_DATA_TYPE_INT8};
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
        param.vDataDes = {nullptr, nullptr, HcclDataType::HCCL_DATA_TYPE_FP16};

        param.reduceType = HcclReduceOp::HCCL_REDUCE_MAX;
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
        param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;

        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, MIN_STRICT_RANK_NUM_ORDER_PRESERVED));

        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_ENABLE));
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
    }

    TEST(OrderPreservedCommonTest, RejectsNonReduceOpTypes)
    {
        OpParam param = MakeStrictSupportedParam();
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));

        param.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));

        param.opType = HcclCMDType::HCCL_CMD_BATCH_SEND_RECV;
        EXPECT_FALSE(IsNeedStrictModeForOrderPreserved(param, 4));
    }

    TEST(OrderPreservedCommonTest, AcceptsSupportingReduceOpTypes)
    {
        OpParam param = MakeStrictSupportedParam();
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT));

        for (HcclCMDType opType :
             {HcclCMDType::HCCL_CMD_ALLREDUCE, HcclCMDType::HCCL_CMD_REDUCE, HcclCMDType::HCCL_CMD_REDUCE_SCATTER}) {
            param.opType = opType;
            EXPECT_TRUE(IsNeedStrictModeForOrderPreserved(param, 4));
        }
    }

    TEST(OrderPreservedCommonTest, ReportsAllCommunicatorDeterministicLevels)
    {
        int commToken = 0;
        for (auto level :
             {DeterministicEnableLevel::DETERMINISTIC_DISABLE, DeterministicEnableLevel::DETERMINISTIC_ENABLE,
              DeterministicEnableLevel::DETERMINISTIC_STRICT}) {
            SetCommDeterministicLevel(static_cast<uint32_t>(level));
            EXPECT_EQ(GetDeterministicLevel(&commToken), static_cast<u8>(level));
            EXPECT_EQ(g_queriedComm, &commToken);
        }
    }

    TEST(OrderPreservedCommonTest, CommunicatorDeterministicLevelOverridesEnvironment)
    {
        g_environmentLevel = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_ENABLE);
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_DISABLE));
        EXPECT_EQ(GetDeterministicLevel(nullptr), static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_DISABLE));

        g_environmentLevel = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_DISABLE);
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_ENABLE));
        EXPECT_EQ(GetDeterministicLevel(nullptr), static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_ENABLE));
    }

    TEST(OrderPreservedCommonTest, FallsBackToEnvironmentWhenQueryIsUnavailable)
    {
        g_environmentLevel = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_ENABLE);
        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_DISABLE));
        g_hcommVersion = CANN_VERSION(9, 3, 0, 1);
        EXPECT_EQ(GetDeterministicLevel(nullptr), g_environmentLevel);

        g_hcommVersion = CANN_VERSION(9, 3, 0, 2);
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo = nullptr;
        EXPECT_EQ(GetDeterministicLevel(nullptr), g_environmentLevel);

        DlHcommFunction::GetInstance().dlHcclConfigGetInfo
            = [](HcclComm, HcclConfigType, uint32_t, void*) -> HcclResult {
            return HCCL_E_NOT_SUPPORT;
        };
        EXPECT_EQ(GetDeterministicLevel(nullptr), g_environmentLevel);

        SetCommDeterministicLevel(static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT) + 1);
        EXPECT_EQ(GetDeterministicLevel(nullptr), g_environmentLevel);
        g_environmentLevel = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_DISABLE);
    }

} // namespace
} // namespace ops_hccl

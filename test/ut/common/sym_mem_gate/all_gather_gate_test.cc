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

#include "hcomm_stub.h"
#include "op_common.h"
#include "topo_helper.h"
#include "securec.h"

using namespace ops_hccl;
using namespace ut_stub;

namespace {
constexpr s64 UT_ALTERNATE_MAINBOARD_ID = 0x47;

class TwoLevelClosAllGatherGateTest : public testing::Test {
protected:
    void SetUp() override
    {
        UtSymWinStubReset();
        UtDeviceStubReset();
        param_ = OpParam{};
        topo_ = TopoInfoWithNetLayerDetails{};
        param_.opMode = OpMode::OPBASE;
        param_.engine = CommEngine::COMM_ENGINE_AICPU_TS;
        // 两级纯 CLOS 通道按入口机型放行：按 950 设备构造
        param_.deviceType = HcclDevType::DEV_TYPE_950;
        param_.hcclComm = reinterpret_cast<void*>(0x1);
        param_.inputPtr = reinterpret_cast<void*>(0x1000);
        param_.inputSize = 4096;
        param_.outputPtr = reinterpret_cast<void*>(0x2000);
        param_.outputSize = 512;
        param_.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
        param_.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
        param_.vDataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
        topo_.level0Topo = Level0Shape::CLOS;
        SetClosTopoLevels(TOPO_LEVEL_NUM_1);
        SetOp(HcclCMDType::HCCL_CMD_ALLGATHER, "AicpuAllGatherSoleNHRMultiLink");
    }

    void SetClosTopoLevels(u32 levelNum) { ut_stub::SetClosTopoLevels(topo_, levelNum); }

    void SetOp(HcclCMDType opType, const char* algName)
    {
        param_.opType = opType;
        SetAlg(algName);
    }

    void SetAlg(const char* algName) { ASSERT_EQ(strcpy_s(param_.algName, sizeof(param_.algName), algName), EOK); }

    void SetMainboard(s64 mainboardId)
    {
        g_utMainboardInfoOk = true;
        g_utMainboardId = mainboardId;
    }

    void PreprobeAsEntry()
    {
        param_.symMemChecked = true;
        param_.inputSymWindow = reinterpret_cast<HcclCommSymWindow>(0x1111U);
        param_.outputSymWindow = reinterpret_cast<HcclCommSymWindow>(0x2222U);
    }

    void ExpectAllowed(bool expected)
    {
        EXPECT_EQ(RefreshSymmetricMemory(param_, &topo_), HCCL_SUCCESS);
        EXPECT_EQ(param_.supportSymmetricMemory, expected);
    }

    OpParam param_;
    TopoInfoWithNetLayerDetails topo_;
};

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherAllowedOnSingleLevelClos)
{
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
    EXPECT_NE(param_.inputSymWindow, nullptr);
    EXPECT_NE(param_.outputSymWindow, nullptr);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherRejectedOnUbxShape)
{
    topo_.level0Topo = Level0Shape::MESH_1D_CLOS;
    topo_.topoInstDetailsOfLayer[0].topoInstNum = 2;
    topo_.topoInstDetailsOfLayer[0].rankNumForTopoType[CommTopo::COMM_TOPO_1DMESH] = {1};
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherRejectedOnPcieMix)
{
    topo_.level0PcieMix = true;
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherAllowedForInt64AndProd)
{
    param_.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_INT64;
    param_.reduceType = HcclReduceOp::HCCL_REDUCE_PROD;
    ExpectAllowed(true);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherAllowedOnTwoLevelClosTopology)
{
    SetClosTopoLevels(TOPO_LEVEL_NUM_2);
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherRejectedOnThreeLevelTopology)
{
    SetClosTopoLevels(TOPO_LEVEL_NUM_3);
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherAllowedRegardlessOfMainboard)
{
    SetMainboard(UT_ALTERNATE_MAINBOARD_ID);
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherAllowedWhenMainboardUnavailable)
{
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherAllowedOnDeviceQueryFailure)
{
    g_utDeviceQueryOk = false;
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 2U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherRejectedOnAivEngine)
{
    param_.engine = CommEngine::COMM_ENGINE_AIV;
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherRejectedInGraphMode)
{
    param_.opMode = OpMode::OFFLOAD;
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherRejectedOnOldHcommVersion)
{
    g_utHcommVersion = CANN_VERSION(9, 0, 0);
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherVRejectedByOpWhitelist)
{
    SetOp(HcclCMDType::HCCL_CMD_ALLGATHER_V, "AicpuAllGatherVSoleMesh");
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, UbxAllGatherNonWhitelistAlgStillRejected)
{
    topo_.level0Topo = Level0Shape::MESH_1D_CLOS;
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherSymMemCheckedRestoresWithoutProbe)
{
    PreprobeAsEntry();
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherSymMemCheckedAllowsInplaceOverlap)
{
    // 主干 !4159 起 inplace 公共门禁只约束 AIV，AICPU_TS 的 inplace 不再由公共层拦截
    PreprobeAsEntry();
    param_.inputPtr = param_.outputPtr;
    param_.inputSize = 4096;
    param_.outputSize = 512;
    ExpectAllowed(true);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}

TEST_F(TwoLevelClosAllGatherGateTest, TwoLevelClosAllGatherSymMemCheckedClearedWhenGateFails)
{
    PreprobeAsEntry();
    SetClosTopoLevels(TOPO_LEVEL_NUM_3);
    ExpectAllowed(false);
    EXPECT_EQ(g_utSymWinGetCalls, 0U);
}
} // namespace

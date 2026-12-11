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
#include "cost_model.h"
#include "ins_temp_scatter_nhr.h"

using namespace ops_hccl;

namespace {
CalcCostCoeffParam MakeScatterParam(const char* algName, bool isDmaRead = false)
{
    CalcCostCoeffParam param;
    param.rankSize = 8;
    param.dataRatio = 1.0f;
    param.netType = CommTopo::COMM_TOPO_CLOS;
    param.inputBuffer = BufferType::INPUT;
    param.outputBuffer = BufferType::OUTPUT;
    param.scratchBuffer = BufferType::HCCL_BUFFER;
    param.portNum = {16};
    param.algName = algName;
    param.isDmaRead = isDmaRead;
    return param;
}
} // namespace

// MultiLink 双平面端口聚合: A 项带宽翻倍(32 口)
TEST(ScatterNhrCostTest, MultiLinkAggregatesPhysicalSources)
{
    CalcCostCoeffParam single = MakeScatterParam("AicpuScatterSoleNHR");
    CalcCostCoeffParam multiLink = MakeScatterParam("AicpuScatterSoleNHRMultiLink");
    multiLink.phyLevelPortNums = {{16}, {16}};

    auto singleCost = InsTempScatterNHR::CalcCostCoeff(single);
    auto multiLinkCost = InsTempScatterNHR::CalcCostCoeff(multiLink);

    ASSERT_EQ(singleCost.size(), 1u);
    ASSERT_EQ(multiLinkCost.size(), 1u);
    // SoleNHR 不聚合(单平面锚点 16 口), MultiLink 聚合双平面 32 口, A 减半
    EXPECT_NEAR(singleCost[0].A, 7.0f / (16.0f * 56.0e9f), 1e-14);
    EXPECT_NEAR(multiLinkCost[0].A, 7.0f / (32.0f * 56.0e9f), 1e-14);
    EXPECT_FLOAT_EQ(multiLinkCost[0].A, singleCost[0].A / 2.0f);
}

// MultiLink 平面信息不完整(任一平面空)时回落锚点, 不放大端口
TEST(ScatterNhrCostTest, IncompleteSourcesFallBackToAnchor)
{
    CalcCostCoeffParam multiLink = MakeScatterParam("AicpuScatterSoleNHRMultiLink");
    multiLink.phyLevelPortNums = {{16}, {}};

    auto cost = InsTempScatterNHR::CalcCostCoeff(multiLink);

    ASSERT_EQ(cost.size(), 1u);
    // portNum[0]=16 的口径(聚合未生效)
    EXPECT_NEAR(cost[0].A, 7.0f / (16.0f * 56.0e9f), 1e-14);
}

// 拼接(out 落 CCL)/read 模式 B/D 与 master 基线(铺 R 份)一致: PreCopy 按 dataRatio*rankSize 记
TEST(ScatterNhrCostTest, ReadModeMatchesMasterBaseline)
{
    // master 基线语义: pre = dataRatio * rankSize 份(无 isDmaRead 字段时的旧口径)
    const float rankSize = 8.0f;
    const float dataRatio = 1.0f;
    const float masterPreB = dataRatio * rankSize / 1.4e12f; // CalcLocalCopyParams(n*R, AICPU)

    CalcCostCoeffParam readMode = MakeScatterParam("AicpuScatterSoleNHR", /*isDmaRead=*/true);
    auto readCost = InsTempScatterNHR::CalcCostCoeff(readMode);

    CalcCostCoeffParam composed = MakeScatterParam("AicpuScatterSoleNHR");
    composed.outputBuffer = BufferType::HCCL_BUFFER; // 拼接场景: 输出落 CCL
    auto composedCost = InsTempScatterNHR::CalcCostCoeff(composed);

    ASSERT_EQ(readCost.size(), 1u);
    // read 分支: pre=R 份 + post 1 份(out=OUTPUT); 拼接分支(out=HCCL): 仅 pre=R 份
    EXPECT_NEAR(readCost[0].B, masterPreB + dataRatio / 1.4e12f, 1e-16f);
    EXPECT_NEAR(composedCost[0].B, masterPreB, 1e-16f);
}

// B 项 read/write 分流: read 模式 root 铺 R 份(乘 rankSize), write 模式只记自留 1 份
TEST(ScatterNhrCostTest, PreCopyBSplitsByDmaReadMode)
{
    CalcCostCoeffParam writeMode = MakeScatterParam("AicpuScatterSoleNHR");
    CalcCostCoeffParam readMode = MakeScatterParam("AicpuScatterSoleNHR", /*isDmaRead=*/true);

    auto writeCost = InsTempScatterNHR::CalcCostCoeff(writeMode);
    auto readCost = InsTempScatterNHR::CalcCostCoeff(readMode);

    ASSERT_EQ(writeCost.size(), 1u);
    ASSERT_EQ(readCost.size(), 1u);
    // write 模式 B = (pre 1 + post 1) 份; read 模式 B = (pre rankSize + post 1) 份
    // 二者 PostCopy 份相同, 差值恰为 (R-1) 份的带宽斜率
    const float oneSliceB = writeCost[0].B / 2.0f; // 每份的 B 斜率
    EXPECT_NEAR(readCost[0].B - writeCost[0].B, oneSliceB * 7.0f, 1e-16f);
    EXPECT_FLOAT_EQ(readCost[0].B, writeCost[0].B + oneSliceB * 7.0f);
    // D(read) task 数也多于 write(铺 R 份 vs 1 份)
    EXPECT_GT(readCost[0].D, writeCost[0].D);
}

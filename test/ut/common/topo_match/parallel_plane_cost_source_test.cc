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
#include <utility>
#include <vector>
#include "topo_match_base_v2.h"
#include "topo_match_test_common.h"

using namespace ops_hccl;
using ops_hccl::ut_helper::MakeLevel;
using ops_hccl::ut_helper::MakeTopoInfo;
using ops_hccl::ut_helper::Range;

namespace {
PhysicalLevelInfo MakePlane(
    u32 netLayer, u32 topoInstId, std::vector<u32> ranks, std::vector<u32> portNums, CommTopo topoType = COMM_TOPO_CLOS)
{
    PhysicalLevelInfo level = MakeLevel(
        std::move(ranks), PhysicalLevelView::GLOBAL, {8}, true, topoType, ENDPOINT_LOC_TYPE_DEVICE,
        {COMM_PROTOCOL_UB_CTP});
    level.ref.netLayer = netLayer;
    level.ref.topoInstId = topoInstId;
    level.portNums = std::move(portNums);
    return level;
}
} // namespace

// 执行器为算 cost 的入参补齐平行平面时使用，规则须与 NHRMultiLink 的拓扑匹配来源保持一致
TEST(ParallelPlaneCostSourceTest, ReturnsAnchorAndParallelPlanesForClosAnchor)
{
    auto topo = MakeTopoInfo(0, 8, {MakePlane(0, 0, Range(8), {12}), MakePlane(0, 1, Range(8), {20})});

    EXPECT_EQ(
        CollectParallelPlaneIdxs(topo.physicalLevels, OpExecuteConfig::CCU_SCHED, 0),
        std::vector<PhysicalLevelIndex>(
            {PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0, PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1}));
}

TEST(ParallelPlaneCostSourceTest, KeepsAllSameLayerPlanes)
{
    auto topo = MakeTopoInfo(
        0, 8, {MakePlane(0, 0, Range(8), {12}), MakePlane(0, 1, Range(8), {20}), MakePlane(0, 2, Range(8), {8})});

    EXPECT_EQ(
        CollectParallelPlaneIdxs(topo.physicalLevels, OpExecuteConfig::CCU_SCHED, 0),
        std::vector<PhysicalLevelIndex>(
            {PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0, PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1,
             PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_2}));
}

TEST(ParallelPlaneCostSourceTest, KeepsAnchorOnlyAcrossNetLayer)
{
    auto topo = MakeTopoInfo(0, 8, {MakePlane(0, 0, Range(8), {12}), MakePlane(1, 0, Range(8), {20})});

    EXPECT_EQ(
        CollectParallelPlaneIdxs(topo.physicalLevels, OpExecuteConfig::CCU_SCHED, 0),
        std::vector<PhysicalLevelIndex>({PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0}));
}

TEST(ParallelPlaneCostSourceTest, KeepsAnchorOnlyForNonClosAnchor)
{
    auto topo = MakeTopoInfo(0, 8, {MakePlane(0, 0, Range(8), {7}, COMM_TOPO_1DMESH), MakePlane(0, 1, Range(8), {20})});

    EXPECT_EQ(
        CollectParallelPlaneIdxs(topo.physicalLevels, OpExecuteConfig::CCU_SCHED, 0),
        std::vector<PhysicalLevelIndex>({PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0}));
}

TEST(ParallelPlaneCostSourceTest, KeepsAnchorOnlyForSinglePlane)
{
    auto topo = MakeTopoInfo(0, 8, {MakePlane(0, 0, Range(8), {12})});

    EXPECT_EQ(
        CollectParallelPlaneIdxs(topo.physicalLevels, OpExecuteConfig::CCU_SCHED, 0),
        std::vector<PhysicalLevelIndex>({PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0}));
}

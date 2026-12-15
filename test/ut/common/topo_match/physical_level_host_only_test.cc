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

#include <vector>

#include "alg_attrs.h"
#include "physical_level.h"
#include "topo_match_two_level.h"
#include "topo_match_test_common.h"

using namespace ops_hccl;
using ops_hccl::ut_helper::MakeLevel;
using ops_hccl::ut_helper::MakeProfile;
using ops_hccl::ut_helper::MakeTopoInfo;
using ops_hccl::ut_helper::Range;

namespace {
constexpr u32 HOST_NET_LAYER = 3;
constexpr u32 RANK_SIZE = 8;

// 显式选层后拓扑里只剩一个层: 覆盖整个通信域, 链路全部在主机侧; 链路属性为本卡在该层上的链路
PhysicalLevelInfo MakeHostWholeLevel()
{
    PhysicalLevelInfo lvl = MakeLevel(
        Range(RANK_SIZE), PhysicalLevelView::GLOBAL, {RANK_SIZE}, true, COMM_TOPO_CLOS, ENDPOINT_LOC_TYPE_HOST);
    lvl.ref.netLayer = HOST_NET_LAYER;
    lvl.ref.topoInstId = 0;
    lvl.endpoints = {EndpointDesc{}};
    lvl.protocols = {COMM_PROTOCOL_ROCE};
    lvl.portNums = {8};
    return lvl;
}
} // namespace

// 只剩一个主机侧的层时, 在最内层补一个只含本卡的层, 原有的层保持不变
TEST(PhysicalLevelHostOnlyTest, ExpandsSingleHostLevelToLocalCardPlusWhole)
{
    for (u32 myRank : {0U, RANK_SIZE - 1}) {
        std::vector<PhysicalLevelInfo> levels{MakeHostWholeLevel()};

        ASSERT_TRUE(ExpandHostOnlySingleLevel(levels, myRank, RANK_SIZE, INVALID_UINT));

        ASSERT_EQ(levels.size(), 2U);
        const auto& localCard = levels[0];
        EXPECT_EQ(localCard.localRanks, (std::vector<u32>{myRank}));
        EXPECT_TRUE(localCard.hasTopoInst);
        EXPECT_TRUE(localCard.topoType == COMM_TOPO_1DMESH);
        EXPECT_TRUE(localCard.locType == ENDPOINT_LOC_TYPE_HOST);
        EXPECT_EQ(localCard.instSizeListByLayer, std::vector<u32>(RANK_SIZE, 1U));
        EXPECT_EQ(localCard.ref.netLayer, HOST_NET_LAYER);
        // 链路属性沿用本卡在原有层上的链路
        EXPECT_EQ(localCard.protocols, levels[1].protocols);
        EXPECT_EQ(localCard.portNums, levels[1].portNums);
        EXPECT_EQ(localCard.endpoints.size(), levels[1].endpoints.size());
        // 原有的全域主机侧层原样保留, 且来源标识不与本卡层重复
        EXPECT_EQ(levels[1].localRanks, Range(RANK_SIZE));
        EXPECT_NE(levels[0].ref.topoInstId, levels[1].ref.topoInstId);
        EXPECT_EQ(ValidatePhysicalLevels(levels, myRank, RANK_SIZE, INVALID_UINT), HCCL_SUCCESS);
    }
}

// 不属于"仅一个主机侧层"的场景保持原样: 链路在设备侧、多于一层、只有一个rank、没有覆盖整个通信域
TEST(PhysicalLevelHostOnlyTest, KeepsLevelsWhenScenarioDoesNotApply)
{
    {
        std::vector<PhysicalLevelInfo> levels{MakeHostWholeLevel()};
        levels[0].locType = ENDPOINT_LOC_TYPE_DEVICE;
        EXPECT_FALSE(ExpandHostOnlySingleLevel(levels, 0, RANK_SIZE, INVALID_UINT));
        EXPECT_EQ(levels.size(), 1U);
    }
    {
        std::vector<PhysicalLevelInfo> levels{MakeHostWholeLevel(), MakeHostWholeLevel()};
        EXPECT_FALSE(ExpandHostOnlySingleLevel(levels, 0, RANK_SIZE, INVALID_UINT));
        EXPECT_EQ(levels.size(), 2U);
    }
    {
        PhysicalLevelInfo single = MakeHostWholeLevel();
        single.localRanks = {0};
        single.instSizeListByLayer = {1};
        std::vector<PhysicalLevelInfo> levels{single};
        EXPECT_FALSE(ExpandHostOnlySingleLevel(levels, 0, 1, INVALID_UINT));
        EXPECT_EQ(levels.size(), 1U);
    }
    {
        PhysicalLevelInfo partial = MakeHostWholeLevel();
        partial.localRanks = Range(4);
        partial.instSizeListByLayer = {4, 4};
        std::vector<PhysicalLevelInfo> levels{partial};
        EXPECT_FALSE(ExpandHostOnlySingleLevel(levels, 0, RANK_SIZE, INVALID_UINT));
        EXPECT_EQ(levels.size(), 1U);
    }
}

// 对照: 不补层时, 两级host-DPU算法无法在单个主机侧层上完成匹配
TEST(PhysicalLevelHostOnlyTest, TwoLevelHostDpuDoesNotMatchSingleHostLevel)
{
    auto topo = MakeTopoInfo(5, RANK_SIZE, {MakeHostWholeLevel()});
    AlgHierarchyInfoForAllLevel info;
    TopoMatchTwoLevel matcher;

    EXPECT_EQ(
        matcher.MatchTopo(&topo, info, MakeProfile({AlgoType::MESH, AlgoType::NHR}, OpExecuteConfig::HOSTCPU)),
        HCCL_E_NOT_SUPPORT);
}

// 补层后, 两级host-DPU算法按标准流程完成匹配: 内层仅本卡, 外层覆盖全部rank
TEST(PhysicalLevelHostOnlyTest, TwoLevelHostDpuMatchesOnExpandedLevels)
{
    const u32 myRank = 5;
    std::vector<PhysicalLevelInfo> levels{MakeHostWholeLevel()};
    ASSERT_TRUE(ExpandHostOnlySingleLevel(levels, myRank, RANK_SIZE, INVALID_UINT));
    auto topo = MakeTopoInfo(myRank, RANK_SIZE, std::move(levels));
    AlgHierarchyInfoForAllLevel info;
    TopoMatchTwoLevel matcher;

    ASSERT_EQ(
        matcher.MatchTopo(&topo, info, MakeProfile({AlgoType::MESH, AlgoType::NHR}, OpExecuteConfig::HOSTCPU)),
        HCCL_SUCCESS);

    EXPECT_EQ(info.infos[0][0], (std::vector<u32>{myRank}));
    EXPECT_EQ(info.infos[1][0], Range(RANK_SIZE));
    EXPECT_EQ(info.physicalIdxForAlgoLevels[0][0], PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_0);
    EXPECT_EQ(info.physicalIdxForAlgoLevels[1][0], PhysicalLevelIndex::PHYSICAL_LEVEL_IDX_1);
}

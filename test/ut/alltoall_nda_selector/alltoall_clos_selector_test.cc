/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <numeric>
#include <vector>
#include <gtest/gtest.h>
#include "alltoall_auto_selector.h"
#include "alltoallv_auto_selector.h"
#include "alltoallvc_auto_selector.h"

namespace {
struct ClosGraph {
    std::vector<uint32_t> layers{0, 1};
    std::vector<uint32_t> ranks[2];
    std::map<std::pair<uint32_t, uint32_t>, std::vector<CommLink>> links;
    uint32_t queries[2]{};
    bool failLayersQuery = false;
    bool failRanksQuery = false;
    bool failDieQuery = false;
    bool failLayer0LinkQuery = false;

    void AddLink(uint32_t layer, uint32_t peer, uint32_t die, CommProtocol protocol = COMM_PROTOCOL_UB_CTP)
    {
        CommLink link{};
        link.linkAttr.linkProtocol = protocol;
        // 桩中用源端点的设备字段作为 Die 查询的键。
        link.srcEndpointDesc.loc.device.devPhyId = die;
        links[{layer, peer}].push_back(link);
    }
};
} // namespace

extern "C" HcclResult HcclRankGraphGetLayers(HcclComm comm, uint32_t** layers, uint32_t* num)
{
    auto& graph = *static_cast<ClosGraph*>(comm);
    if (graph.failLayersQuery) {
        return HCCL_E_INTERNAL;
    }
    auto& ids = graph.layers;
    *layers = ids.data();
    *num = ids.size();
    return HCCL_SUCCESS;
}

extern "C" HcclResult HcclRankGraphGetRanksByLayer(HcclComm comm, uint32_t layer, uint32_t** ranks, uint32_t* num)
{
    if (layer >= 2) {
        return HCCL_E_PARA;
    }
    auto& graph = *static_cast<ClosGraph*>(comm);
    if (graph.failRanksQuery) {
        return HCCL_E_INTERNAL;
    }
    auto& ids = graph.ranks[layer];
    *ranks = ids.data();
    *num = ids.size();
    return HCCL_SUCCESS;
}

extern "C" HcclResult
HcclRankGraphGetLinks(HcclComm comm, uint32_t layer, uint32_t src, uint32_t peer, CommLink** links, uint32_t* num)
{
    if (layer >= 2 || src == peer) {
        return HCCL_E_PARA;
    }
    auto& graph = *static_cast<ClosGraph*>(comm);
    ++graph.queries[layer];
    if (layer == 0 && graph.failLayer0LinkQuery) {
        return HCCL_E_INTERNAL;
    }
    auto& result = graph.links[{layer, peer}];
    *links = result.data();
    *num = result.size();
    return HCCL_SUCCESS;
}

extern "C" HcclResult HcclRankGraphGetEndpointInfo(
    HcclComm comm, uint32_t, const EndpointDesc* endpoint, EndpointAttr attr, uint32_t len, void* value)
{
    if (static_cast<ClosGraph*>(comm)->failDieQuery || attr != ENDPOINT_ATTR_DIE_ID
        || len != sizeof(EndpointAttrDieId)) {
        return HCCL_E_PARA;
    }
    *static_cast<EndpointAttrDieId*>(value) = endpoint->loc.device.devPhyId;
    return HCCL_SUCCESS;
}

namespace ops_hccl {
namespace {
    class AlltoAllClosSelectorTest : public ::testing::Test {
    protected:
        ClosGraph graph;
        TopoInfoWithNetLayerDetails topo{};
        std::string algo;

        void SetUp() override
        {
            topo.level0Topo = Level0Shape::CLOS;
            topo.userRank = 0;
            topo.userRankSize = 2;
            graph.ranks[0] = {0};
            graph.ranks[1] = {0, 1};
        }

        template <typename Selector = AlltoAllAutoSelector>
        SelectorStatus Select(HcclCMDType type = HCCL_CMD_ALLTOALL)
        {
            std::vector<uint64_t> counts(topo.userRankSize, 1);
            std::vector<uint32_t> input(topo.userRankSize);
            std::vector<uint32_t> output(topo.userRankSize);
            OpParam op{};
            op.hcclComm = &graph;
            op.opType = type;
            op.inputPtr = input.data();
            op.outputPtr = output.data();
            op.inputSize = input.size() * sizeof(uint32_t);
            op.outputSize = output.size() * sizeof(uint32_t);
            op.all2AllVDataDes.sendCounts = counts.data();
            op.all2AllVDataDes.sendType = HCCL_DATA_TYPE_INT32;
            op.opExecuteConfig = OpExecuteConfig::CCU_SCHED;
            topo.topoLevelNums = graph.layers.size();
            algo.clear();
            return Selector().SelectCcuScheduleAlgo(&topo, op, {}, algo);
        }

        void ExpectVariableCountSelection(SelectorStatus expected)
        {
            EXPECT_EQ(Select<AlltoAllVAutoSelector>(HCCL_CMD_ALLTOALLV), expected);
            EXPECT_EQ(algo, expected == SelectorStatus::MATCH ? "CcuSchedAllToAllVSoleMesh" : "");
            EXPECT_EQ(Select<AlltoAllVCAutoSelector>(HCCL_CMD_ALLTOALLVC), expected);
            EXPECT_EQ(algo, expected == SelectorStatus::MATCH ? "CcuSchedAllToAllVCSoleMesh" : "");
        }

        void ExpectNoMatchBeforeLinkQueries()
        {
            EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
            EXPECT_TRUE(algo.empty());
            ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
            EXPECT_EQ(graph.queries[0] + graph.queries[1], 0U);
        }
    };

#if CANN_VERSION_NUM < CANN_VERSION(9, 1, 0)
    TEST_F(AlltoAllClosSelectorTest, RejectsClosCcuWithoutProtocolSupport)
    {
        graph.AddLink(1, 1, 0);
        ExpectNoMatchBeforeLinkQueries();
    }
#else
#if CANN_VERSION_NUM >= CANN_VERSION(9, 2, 0)
    constexpr CommProtocol NON_CTP_PROTOCOL = COMM_PROTOCOL_UB_RTP;
#else
    constexpr CommProtocol NON_CTP_PROTOCOL = COMM_PROTOCOL_PCIE;
#endif

    TEST_F(AlltoAllClosSelectorTest, RejectsLayerQueryFailure)
    {
        graph.AddLink(1, 1, 0);
        graph.failLayersQuery = true;
        ExpectNoMatchBeforeLinkQueries();
    }

    TEST_F(AlltoAllClosSelectorTest, RejectsRankQueryFailure)
    {
        graph.AddLink(1, 1, 0);
        graph.failRanksQuery = true;
        ExpectNoMatchBeforeLinkQueries();
    }

    TEST_F(AlltoAllClosSelectorTest, RejectsEmptyLayers)
    {
        graph.layers.clear();
        ExpectNoMatchBeforeLinkQueries();
    }

    TEST_F(AlltoAllClosSelectorTest, RejectsEmptyRankList)
    {
        graph.ranks[1].clear();
        ExpectNoMatchBeforeLinkQueries();
    }

    TEST_F(AlltoAllClosSelectorTest, AppliesRankLimitToWholeCommBeforeLinkQueries)
    {
        for (uint32_t layers : {1U, 2U}) {
            SCOPED_TRACE(layers);
            graph = ClosGraph{};
            graph.layers.resize(layers);
            topo.userRankSize = 128;
            auto& allRanks = graph.ranks[layers - 1];
            allRanks.resize(topo.userRankSize);
            std::iota(allRanks.begin(), allRanks.end(), 0);
            if (layers == 2) {
                graph.ranks[0].assign(allRanks.begin(), allRanks.begin() + 64);
            }
            for (uint32_t peer = 1; peer < topo.userRankSize; ++peer) {
                if (layers == 1 || peer < 64) {
                    graph.AddLink(0, peer, 1);
                }
                if (layers == 2) {
                    graph.AddLink(1, peer, 1);
                }
            }
            EXPECT_EQ(Select(), SelectorStatus::MATCH);
            EXPECT_EQ(algo, "CcuSchedAllToAllSoleMesh");
            ExpectVariableCountSelection(SelectorStatus::MATCH);

            // 双层时仅扩展第二组，通信域总数由 64+64 变成 64+65。
            allRanks.push_back(128);
            graph.AddLink(layers - 1, 128, 1);
            topo.userRankSize = 129;
            graph.queries[0] = 0;
            graph.queries[1] = 0;
            EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
            EXPECT_TRUE(algo.empty());
            ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
            EXPECT_EQ(graph.queries[0] + graph.queries[1], 0U);
        }
    }

    TEST_F(AlltoAllClosSelectorTest, SingleLocalRankChecksRemoteDies)
    {
        graph.AddLink(1, 1, 1);
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        EXPECT_EQ(algo, "CcuSchedAllToAllSoleMesh");
        EXPECT_EQ(graph.queries[1], 1U);
        graph.AddLink(1, 1, 0);
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, RejectsRemoteDualDieWithSingleDieLocalPeer)
    {
        topo.userRankSize = 4;
        graph.ranks[0] = {0, 1};
        graph.ranks[1] = {0, 1, 2, 3};
        graph.AddLink(0, 1, 1);
        for (uint32_t peer : {2U, 3U}) {
            graph.AddLink(1, peer, 0);
            graph.AddLink(1, peer, 1);
        }
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        EXPECT_GT(graph.queries[1], 0U);
    }

    TEST_F(AlltoAllClosSelectorTest, ChecksBothGroupsFromNonzeroRank)
    {
        topo.userRank = 16;
        topo.userRankSize = 32;
        graph.ranks[0].resize(16);
        graph.ranks[1].resize(32);
        std::iota(graph.ranks[0].begin(), graph.ranks[0].end(), 16);
        std::iota(graph.ranks[1].begin(), graph.ranks[1].end(), 0);
        for (uint32_t peer : graph.ranks[1]) {
            if (peer >= 16) {
                graph.AddLink(0, peer, 1);
                graph.AddLink(1, peer, 0); // 首层已建链，不应再使用本组的 L1 链路。
            } else {
                graph.AddLink(1, peer, 1);
            }
        }
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        EXPECT_EQ(algo, "CcuSchedAllToAllSoleMesh");
        EXPECT_EQ(graph.queries[0], 31U);
        EXPECT_EQ(graph.queries[1], 16U);
    }

    TEST_F(AlltoAllClosSelectorTest, RejectsDifferentSourceDiesAcrossGroups)
    {
        topo.userRankSize = 3;
        graph.ranks[0] = {0, 1};
        graph.ranks[1] = {0, 1, 2};
        graph.AddLink(0, 1, 0);
        graph.AddLink(1, 2, 1);
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, RequiresCtpForEachPeerAndChecksEveryLinkOnFirstUsableLayer)
    {
        topo.userRankSize = 3;
        graph.ranks[0] = {0, 1, 2};
        graph.ranks[1] = {0, 1, 2};
        graph.AddLink(0, 1, 0);
        graph.AddLink(0, 2, 1, NON_CTP_PROTOCOL);
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);

        graph.AddLink(1, 2, 0);
        graph.AddLink(1, 2, 0);
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        // L0 已全连通，V/VC 不能用 L1 的 CTP 替换 L0 到 Rank2 的 RTP。
        graph.queries[1] = 0;
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        EXPECT_EQ(graph.queries[1], 0U);

        graph.AddLink(1, 2, 1);
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, RequiresFullRankListAndUsableLinks)
    {
        graph.ranks[1] = {0};
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        graph.ranks[1] = {0, 1};
        graph.AddLink(1, 1, 0, NON_CTP_PROTOCOL);
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        graph.AddLink(1, 1, 1);
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        graph.failDieQuery = true;
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, SingleLayerChecksDistinctDies)
    {
        graph.layers = {0};
        graph.ranks[0] = {0, 1};
        graph.AddLink(0, 1, 1);
        graph.AddLink(0, 1, 1);
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        graph.AddLink(0, 1, 0);
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, KeepsUbxAndPcieGuards)
    {
        graph.AddLink(1, 1, 1);
        topo.isUBX = true;
        ExpectNoMatchBeforeLinkQueries();
        topo.isUBX = false;
        topo.level0PcieMix = true;
        ExpectNoMatchBeforeLinkQueries();
    }

    TEST_F(AlltoAllClosSelectorTest, VariableCountChecksRemoteDiesWithOnlySelfAtLevel0)
    {
        graph.AddLink(1, 1, 0);
        ExpectVariableCountSelection(SelectorStatus::MATCH);
        EXPECT_GT(graph.queries[1], 0U);
        graph.AddLink(1, 1, 1);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, VariableCountRequiresFullRankListAndRemoteCtpLink)
    {
        graph.ranks[1] = {0};
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        graph.ranks[1] = {0, 1};
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        graph.AddLink(1, 1, 0, NON_CTP_PROTOCOL);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        EXPECT_GT(graph.queries[1], 0U);
    }

    TEST_F(AlltoAllClosSelectorTest, VariableCountChecksPeersOutsideLocalGroup)
    {
        topo.userRankSize = 4;
        graph.ranks[0] = {0, 1};
        graph.ranks[1] = {0, 1, 2, 3};
        graph.AddLink(0, 1, 1);
        graph.AddLink(1, 2, 1);
        graph.AddLink(1, 3, 1);
        // 分层可达，但没有一层覆盖全部对端。
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);

        // L1 补齐本组对端后成为共同层。仅 RTP 仍不满足 CCU 要求。
        graph.AddLink(1, 1, 1, NON_CTP_PROTOCOL);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        graph.AddLink(1, 1, 1);
        ExpectVariableCountSelection(SelectorStatus::MATCH);
        // Rank1 在 L0 是单 Die，在实际建链的 L1 却是双 Die。
        graph.AddLink(1, 1, 0);
        EXPECT_EQ(Select(), SelectorStatus::MATCH);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, VariableCountChecksOnlyFirstConnectedLayer)
    {
        topo.userRank = 2;
        topo.userRankSize = 3;
        graph.ranks[0] = {1, 2};
        graph.ranks[1] = {0, 1, 2};
        graph.AddLink(0, 1, 0);
        graph.AddLink(1, 0, 1);
        graph.AddLink(1, 1, 1);
        // L0 不全连通，L1 的所有源端点同属 Die1。
        EXPECT_EQ(Select(), SelectorStatus::NOT_MATCH);
        ExpectVariableCountSelection(SelectorStatus::MATCH);
        // L0 也全连通后必须优先检查 L0，即使 L1 仍然满足单 Die。
        graph.AddLink(0, 0, 1);
        graph.queries[1] = 0;
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        EXPECT_EQ(graph.queries[1], 0U);
    }

    TEST_F(AlltoAllClosSelectorTest, VariableCountRejectsLayerQueryError)
    {
        graph.AddLink(1, 1, 0);
        graph.failLayer0LinkQuery = true;
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        EXPECT_EQ(graph.queries[1], 0U);
        graph.failLayer0LinkQuery = false;
        graph.failDieQuery = true;
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
    }

    TEST_F(AlltoAllClosSelectorTest, VariableCountChecksSingleLayerDies)
    {
        graph.layers = {0};
        graph.ranks[0] = {0, 1};
        graph.AddLink(0, 1, 0);
        ExpectVariableCountSelection(SelectorStatus::MATCH);
        graph.AddLink(0, 1, 1);
        ExpectVariableCountSelection(SelectorStatus::NOT_MATCH);
        EXPECT_EQ(graph.queries[1], 0U);
    }
#endif
} // namespace
} // namespace ops_hccl

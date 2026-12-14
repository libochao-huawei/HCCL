/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "selection_stub.h"
#include <gtest/gtest.h>
#include <string>
#include <cstdlib>
#include <initializer_list>
#include "nhr_dual_config.h"
#include "alg_attrs_registry.h"
#include "coll_alg_v2_exec_registry.h"
#include "cost_table.h"
#include "topo_match_test_common.h"
#include "topo_match_two_level.h"

namespace {
using namespace ops_hccl;
constexpr const char* NHR_DUAL_ALG = "AicpuAllGatherSequenceMeshConcurNHRDual";

TopoInfoWithNetLayerDetails MakeTopology(uint32_t ranks, uint32_t servers, uint32_t rank = 0)
{
    using namespace ops_hccl::ut_helper;
    const u32 ranksPerServer = ranks / servers;
    auto topo = MakeTopoInfo(
        rank, ranks,
        {MakeLevel(
             RangeFrom(rank / ranksPerServer * ranksPerServer, ranksPerServer), PhysicalLevelView::GLOBAL,
             std::vector<u32>(servers, ranksPerServer), true, COMM_TOPO_1DMESH, ENDPOINT_LOC_TYPE_DEVICE,
             {COMM_PROTOCOL_UB_CTP}),
         MakeLevel(
             Range(ranks), PhysicalLevelView::GLOBAL, {ranks}, true, COMM_TOPO_CLOS, ENDPOINT_LOC_TYPE_DEVICE,
             {COMM_PROTOCOL_UB_CTP})});
    topo.physicalLevels[0].ref.netLayer = 0;
    topo.physicalLevels[1].ref.netLayer = 1;
    topo.serverNum = servers;
    topo.topoLevelNums = 2;
    topo.netLayerDetails.localNetInsSizeOfLayer = {ranksPerServer, ranks};
    topo.netLayerDetails.instSizeListOfLayer = {std::vector<u32>(servers, ranksPerServer), {ranks}};
    topo.deviceType = HcclDevType::DEV_TYPE_950;
    topo.level0Topo = Level0Shape::MESH_1D;
    topo.level0MeshType = Level0MeshType::SINGLE_DIE;
    topo.physicalLevels[0].portNums = {8};
    topo.physicalLevels[1].portNums = {6, 2};
    return topo;
}

class AllGatherNHRDualSelection : public testing::Test {
protected:
    void SetUp() override
    {
        const char* value = std::getenv("HCCL_EXPERIMENTAL_NHR_DUAL");
        hadEnv_ = value != nullptr;
        savedEnv_ = value == nullptr ? "" : value;
        ASSERT_EQ(setenv("HCCL_EXPERIMENTAL_NHR_DUAL", "true", 1), 0);
        op_.opType = HCCL_CMD_ALLGATHER;
        op_.DataDes.dataType = HCCL_DATA_TYPE_FP32;
        op_.DataDes.count = 4ULL * 1024 * 1024;
    }

    void TearDown() override
    {
        if (hadEnv_) {
            EXPECT_EQ(setenv("HCCL_EXPERIMENTAL_NHR_DUAL", savedEnv_.c_str(), 1), 0);
        } else {
            EXPECT_EQ(unsetenv("HCCL_EXPERIMENTAL_NHR_DUAL"), 0);
        }
        SetSelectionTestConfig(false, "");
    }

    bool hadEnv_ = false;
    std::string savedEnv_;
    OpParam op_{};
    uint32_t resourceFault_ = 0;

    bool ContainsRackAlgorithm(
        const std::string& config, bool tuner, uint32_t ranks = 128, uint32_t servers = 16,
        const char* expectedAlgorithm = NHR_DUAL_ALG)
    {
        auto topo = MakeTopology(ranks, servers);
        return ContainsRackAlgorithmWithTopology(config, tuner, topo, expectedAlgorithm);
    }

    bool ContainsRackAlgorithmWithTopology(
        const std::string& config, bool tuner, TopoInfoWithNetLayerDetails& topo,
        const char* expectedAlgorithm = NHR_DUAL_ALG)
    {
        SetSelectionTestConfig(tuner, config);
        SetupSelectionRankGraph(topo.userRankSize, topo.serverNum, topo.userRank, resourceFault_);
        CostModel model{};
        EXPECT_EQ(
            CostModelManager::GenerateCostModel(nullptr, model, op_, &topo, {OpExecuteConfig::AICPU_TS}, {"Aicpu"}),
            HCCL_SUCCESS);
        CostTable table{};
        EXPECT_EQ(CostTableManager::Global()->GenerateCostTable(model, table, &topo, op_), HCCL_SUCCESS);
        bool found = false;
        for (int i = 0; i < table.count; ++i) {
            found = found
                    || (table.costs[i].algName != nullptr && std::string(table.costs[i].algName) == expectedAlgorithm);
        }
        CostTableManager::Global()->FreeCostTable(table);
        CostModelManager::FreeCostModel(model);
        return found;
    }
};

TEST_F(AllGatherNHRDualSelection, ExperimentalSwitchAddsLocallyRegisteredCandidate)
{
    const auto* attrs = AlgAttrsRegistry::Instance().Get(NHR_DUAL_ALG);
    ASSERT_NE(attrs, nullptr);
    EXPECT_TRUE(attrs->op.opPriorityCheck);
    EXPECT_EQ(attrs->algoTypes, (std::vector<AlgoType>{AlgoType::MESH_CONCUR, AlgoType::NHR}));
    ASSERT_EQ(attrs->engine, OpExecuteConfig::AICPU_TS);
    ASSERT_EQ(attrs->opType, HCCL_CMD_ALLGATHER);
    for (bool tuner : {false, true}) {
        EXPECT_TRUE(ContainsRackAlgorithm("", tuner));
        EXPECT_TRUE(ContainsRackAlgorithm("allgather:sequence{}", tuner));
        EXPECT_FALSE(ContainsRackAlgorithm("allgather:sequence{meshconcur,nhr}", tuner));
        EXPECT_TRUE(ContainsRackAlgorithm("", tuner, 256, 32));
    }
    op_.DataDes.count = 16ULL * 1024 * 1024;
    EXPECT_TRUE(ContainsRackAlgorithm("", false));
    EXPECT_FALSE(ContainsRackAlgorithm("", false, 128, 16, "AicpuAllGatherSequenceMeshConcurNHR"));
    EXPECT_TRUE(ContainsRackAlgorithm("", true, 128, 16, "AicpuAllGatherSequenceMeshConcurNHR"));
    EXPECT_TRUE(ContainsRackAlgorithm(
        "allgather:sequence{meshconcur,nhr}", false, 128, 16, "AicpuAllGatherSequenceMeshConcurNHR"));
}

TEST_F(AllGatherNHRDualSelection, MessageSizeThresholdPreservesNativeFallback)
{
    const struct {
        u32 ranks;
        u32 servers;
        HcclDataType dataType;
        u64 maxFallbackCount;
    } cases[] = {
        {512, 64, HCCL_DATA_TYPE_FP32, 262144},
        {256, 32, HCCL_DATA_TYPE_FP16, 524288},
        {64, 64, HCCL_DATA_TYPE_INT8, 8388608},
        {192, 64, HCCL_DATA_TYPE_FP32, 699050},
    };
    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.ranks);
        auto topo = MakeTopology(testCase.ranks, testCase.servers);
        const char* name = testCase.ranks == testCase.servers ? "AicpuAllGatherSoleNHRDual" : NHR_DUAL_ALG;
        const auto* attrs = AlgAttrsRegistry::Instance().Get(name);
        ASSERT_NE(attrs, nullptr);
        ASSERT_TRUE(attrs->op.opCustomCheck);
        ASSERT_TRUE(attrs->op.opPriorityCheck);
        op_.DataDes.dataType = testCase.dataType;
        for (bool symmetricMemory : {false, true}) {
            SCOPED_TRACE(symmetricMemory);
            op_.supportSymmetricMemory = symmetricMemory;
            for (u64 count : {testCase.maxFallbackCount - 1, testCase.maxFallbackCount}) {
                SCOPED_TRACE(count);
                op_.DataDes.count = count;
                EXPECT_FALSE(attrs->op.opCustomCheck(op_, &topo));
                EXPECT_FALSE(attrs->op.opPriorityCheck(op_, &topo));
                EXPECT_FALSE(ContainsRackAlgorithmWithTopology("", false, topo, name));
                EXPECT_TRUE(ContainsRackAlgorithmWithTopology("", false, topo, "AicpuAllGatherSoleNHR"));
            }
            op_.DataDes.count = testCase.maxFallbackCount + 1;
            EXPECT_TRUE(attrs->op.opCustomCheck(op_, &topo));
            EXPECT_TRUE(attrs->op.opPriorityCheck(op_, &topo));
            EXPECT_TRUE(ContainsRackAlgorithmWithTopology("", false, topo, name));
            EXPECT_FALSE(ContainsRackAlgorithmWithTopology("", false, topo, "AicpuAllGatherSoleNHR"));
        }
    }
}

TEST_F(AllGatherNHRDualSelection, MessageSizeThresholdFollowsNativeSoftPolicy)
{
    op_.DataDes.count = 1024;
    for (u32 ranks : {64U, 512U}) {
        auto topo = MakeTopology(ranks, 64);
        const char* name = ranks == 64 ? "AicpuAllGatherSoleNHRDual" : NHR_DUAL_ALG;
        const char* config = ranks == 64 ? "allgather:sole{}" : "allgather:sequence{}";
        EXPECT_FALSE(ContainsRackAlgorithmWithTopology("", false, topo, name));
        EXPECT_TRUE(ContainsRackAlgorithmWithTopology("", true, topo, name));
        EXPECT_TRUE(ContainsRackAlgorithmWithTopology(config, false, topo, name));
    }
}

TEST_F(AllGatherNHRDualSelection, ResourceProbePreservesNativeFallback)
{
    const auto errorsBefore = GetTestErrorLogCount();
    op_.DataDes.count = 16ULL * 1024 * 1024;
    for (uint32_t ranks : {16U, 128U}) {
        const char* dual = ranks == 16 ? "AicpuAllGatherSoleNHRDual" : NHR_DUAL_ALG;
        const char* native = ranks == 16 ? "AicpuAllGatherSoleNHR" : "AicpuAllGatherSequenceMeshConcurNHR";
        const char* config = ranks == 16 ? "allgather:sole{}" : "allgather:sequence{}";
        for (bool tuner : {false, true}) {
            for (uint32_t fault : {0U, 1U, 2U, 3U, 4U}) {
                SCOPED_TRACE(ranks);
                SCOPED_TRACE(fault);
                resourceFault_ = fault;
                const bool supported = fault == 0 || (fault == 3 && ranks == 16);
                EXPECT_EQ(ContainsRackAlgorithm("", tuner, ranks, 16, dual), supported);
                EXPECT_EQ(ContainsRackAlgorithm(config, tuner, ranks, 16, dual), supported);
                if (!supported) {
                    EXPECT_TRUE(ContainsRackAlgorithm("", tuner, ranks, 16, native));
                    EXPECT_TRUE(ContainsRackAlgorithm(config, tuner, ranks, 16, native));
                }
            }
        }
    }
    EXPECT_EQ(GetTestErrorLogCount(), errorsBefore);
}

TEST_F(AllGatherNHRDualSelection, ResourceProbeDoesNotDependOnFirstOperation)
{
    OpParam firstOp{};
    firstOp.opType = HCCL_CMD_ALLTOALLV;
    firstOp.engine = CommEngine::COMM_ENGINE_CPU_TS;
    firstOp.DataDes.dataType = HCCL_DATA_TYPE_RESERVED;
    for (uint32_t ranks : {16U, 128U}) {
        auto topo = MakeTopology(ranks, 16);
        SetupSelectionRankGraph(ranks, 16, 0, 0);
        const char* name = ranks == 16 ? "AicpuAllGatherSoleNHRDual" : NHR_DUAL_ALG;
        auto executor = CollAlgExecRegistryV2::Instance().GetAlgExec(HCCL_CMD_ALLGATHER, name);
        ASSERT_NE(executor, nullptr);
        EXPECT_FALSE(executor->CalcCostCoeff(nullptr, &topo, name, firstOp).empty());
    }
}

TEST_F(AllGatherNHRDualSelection, ExperimentalSwitchPreservesRankAndServerPreconditions)
{
    for (bool tuner : {false, true}) {
        for (uint32_t racks = 2; racks <= 16; ++racks) {
            SCOPED_TRACE(racks);
            for (uint32_t ranksPerServer = 2; ranksPerServer <= 8; ++ranksPerServer) {
                SCOPED_TRACE(ranksPerServer);
                EXPECT_TRUE(ContainsRackAlgorithm("", tuner, racks * 8 * ranksPerServer, racks * 8));
            }
        }
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 64, 8));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 128, 8));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 136, 17));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 1024, 120));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 1088, 136));
        auto topo = MakeTopology(128, 16);
        topo.serverNum = 32;
        EXPECT_FALSE(ContainsRackAlgorithmWithTopology("", tuner, topo));
    }
}

TEST_F(AllGatherNHRDualSelection, RequiresSingleSuperPodForBothExecutors)
{
    for (const char* name : {NHR_DUAL_ALG, "AicpuAllGatherSoleNHRDual"}) {
        const auto* attrs = AlgAttrsRegistry::Instance().Get(name);
        ASSERT_NE(attrs, nullptr);
        auto topo = MakeTopology(name == NHR_DUAL_ALG ? 128 : 16, 16);
        ASSERT_TRUE(attrs->topo.topoPrecondCheck(&topo));
        for (const auto& partition : std::vector<std::vector<u32>>{
                 {}, {topo.userRankSize / 2, topo.userRankSize / 2}, {topo.userRankSize - 1}}) {
            topo.netLayerDetails.instSizeListOfLayer[POD_NET_LAYER] = partition;
            EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));
        }
        topo.netLayerDetails.instSizeListOfLayer.clear();
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));
    }
}

TEST_F(AllGatherNHRDualSelection, RejectsAsymmetricServerGroups)
{
    auto topo = MakeTopology(96, 24);
    topo.physicalLevels[0].instSizeListByLayer[0] = 2;
    topo.physicalLevels[0].instSizeListByLayer[1] = 6;
    topo.physicalLevels[0].localRanks = {0, 1};
    topo.netLayerDetails.localNetInsSizeOfLayer[0] = 2;
    const auto* attrs = AlgAttrsRegistry::Instance().Get(NHR_DUAL_ALG);
    ASSERT_NE(attrs, nullptr);
    TopoMatchTwoLevel matcher;
    AlgHierarchyInfoForAllLevel hierarchy;
    ASSERT_EQ(matcher.MatchTopo(&topo, hierarchy, *attrs), HCCL_SUCCESS);
    ASSERT_EQ(hierarchy.infos[1][0].size(), 48U);
    for (bool tuner : {false, true}) {
        EXPECT_FALSE(ContainsRackAlgorithmWithTopology("", tuner, topo));
    }
}

TEST_F(AllGatherNHRDualSelection, TwoLevelPreconditionPreservesRankOrdering)
{
    const auto* attrs = AlgAttrsRegistry::Instance().Get(NHR_DUAL_ALG);
    ASSERT_NE(attrs, nullptr);
    ASSERT_TRUE(attrs->topo.topoPrecondCheck);
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(nullptr));
    for (u32 rank : {0U, 7U, 8U, 63U, 64U, 127U, 128U, 191U, 192U, 255U}) {
        auto topo = MakeTopology(256, 32, rank);
        EXPECT_TRUE(attrs->topo.topoPrecondCheck(&topo)) << rank;
    }
    auto topo = MakeTopology(256, 32);
    topo.userRank = 256;
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));
    topo = MakeTopology(256, 32);
    topo.physicalLevels.clear();
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));
    topo = MakeTopology(256, 32);
    topo.physicalLevels.pop_back();
    EXPECT_FALSE(attrs->topo.topoPrecondCheck(&topo));
}

TEST_F(AllGatherNHRDualSelection, ExperimentalSwitchPreservesContiguousServerGroups)
{
    auto topo = MakeTopology(256, 32);
    topo.physicalLevels[0].localRanks = {0, 2, 4, 6, 8, 10, 12, 14};
    const auto* attrs = AlgAttrsRegistry::Instance().Get(NHR_DUAL_ALG);
    ASSERT_NE(attrs, nullptr);
    TopoMatchTwoLevel matcher;
    AlgHierarchyInfoForAllLevel hierarchy;
    ASSERT_EQ(matcher.MatchTopo(&topo, hierarchy, *attrs), HCCL_SUCCESS);
    for (bool tuner : {false, true}) {
        EXPECT_FALSE(ContainsRackAlgorithmWithTopology("", tuner, topo));
        EXPECT_FALSE(ContainsRackAlgorithmWithTopology("allgather:sequence{}", tuner, topo));
    }
}

TEST_F(AllGatherNHRDualSelection, SoleRegistrationRequiresOneRankPerServer)
{
    const char* name = "AicpuAllGatherSoleNHRDual";
    const auto* attrs = AlgAttrsRegistry::Instance().Get(name);
    ASSERT_NE(attrs, nullptr);
    EXPECT_EQ(attrs->algoTypes, (std::vector<AlgoType>{AlgoType::NHR}));
    EXPECT_TRUE(attrs->op.opPriorityCheck);
    for (bool tuner : {false, true}) {
        for (uint32_t racks = 2; racks <= 16; ++racks) {
            EXPECT_TRUE(ContainsRackAlgorithm("", tuner, racks * 8, racks * 8, name));
        }
        EXPECT_TRUE(ContainsRackAlgorithm("", tuner, 24, 24, name));
        EXPECT_FALSE(ContainsRackAlgorithm("allgather:sole{nhr}", tuner, 24, 24, name));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 192, 24, name));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 8, 8, name));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 25, 25, name));
        EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 136, 136, name));
    }
}
TEST_F(AllGatherNHRDualSelection, RuntimeSwitchCannotBeBypassedByExplicitConfigOrTuner)
{
    for (const char* value : std::initializer_list<const char*>{nullptr, "", "false", "1", "TRUE"}) {
        if (value == nullptr) {
            ASSERT_EQ(unsetenv("HCCL_EXPERIMENTAL_NHR_DUAL"), 0);
        } else {
            ASSERT_EQ(setenv("HCCL_EXPERIMENTAL_NHR_DUAL", value, 1), 0);
        }
        EXPECT_FALSE(ops_hccl_experimental::IsNHRDualEnabled());
        for (bool tuner : {false, true}) {
            EXPECT_FALSE(ContainsRackAlgorithm("", tuner));
            EXPECT_FALSE(ContainsRackAlgorithm("allgather:sequence{}", tuner));
            EXPECT_FALSE(ContainsRackAlgorithm("", tuner, 32, 32, "AicpuAllGatherSoleNHRDual"));
            EXPECT_FALSE(ContainsRackAlgorithm("allgather:sole{}", tuner, 32, 32, "AicpuAllGatherSoleNHRDual"));
        }
    }
}
} // namespace

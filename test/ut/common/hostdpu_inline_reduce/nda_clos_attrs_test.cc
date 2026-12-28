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

#include <set>
#include <string>
#include <utility>
#include <vector>

#include "alg_attrs_registry.h"
#include "cost_model.h"
#include "selector_test_common.h"

namespace {
using inline_reduce_ut::ResetSelectorState;
using inline_reduce_ut::ResetUtClosGraph;
using inline_reduce_ut::SetNdaCapability;
using inline_reduce_ut::SetUtClosGraph;
using ops_hccl::AlgAttrs;
using ops_hccl::AlgAttrsRegistry;
using ops_hccl::CheckAlgoMatchTopoWithReason;
using ops_hccl::LEVEL0_TOPO_CLOS;
using ops_hccl::LEVEL0_TOPO_MESH_1D_CLOS;
using ops_hccl::Level0Shape;
using ops_hccl::OpParam;
using ops_hccl::TOPO_LEVEL_NUM_1;
using ops_hccl::TOPO_LEVEL_NUM_2;
using ops_hccl::TOPO_LEVEL_NUM_3;
using ops_hccl::TopoInfoWithNetLayerDetails;
using ops_hccl::UNSUPPORTED_64BIT;

constexpr const char* AR_NDA = "DpuAllReduceSequenceNHRMeshNDA";
constexpr const char* RS_NDA = "DpuReduceScatterSequenceNHRMeshNDA";
constexpr const char* AR_MESH_NHR_NDA = "DpuAllReduceSequenceMeshNHRNDA";
constexpr const char* AR_NHR_NHR_NDA = "DpuAllReduceSequenceNHRNHRNDA";
constexpr const char* RS_NHR_NHR_NDA = "DpuReduceScatterSequenceNHRNHRNDA";
constexpr const char* LEGACY_NDA_ALGOS[] = {
    "DpuAllReduceSequenceMeshNHRNDA",
    "DpuReduceSequenceMeshNHRNDA",
    "DpuReduceScatterSequenceMeshNHRNDA",
};

TopoInfoWithNetLayerDetails MakeClosTopo(bool pcieMix, HcclDevType devType = HcclDevType::DEV_TYPE_950)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.deviceType = devType;
    topo.hostDpuOnly = true;
    topo.userRankSize = 16;
    topo.deviceNumPerModule = 8;
    topo.topoLevelNums = TOPO_LEVEL_NUM_3;
    topo.level0Topo = Level0Shape::CLOS;
    topo.level0PcieMix = pcieMix;
    topo.netLayerDetails.localNetInsSizeOfLayer = {8, 2};
    return topo;
}

TopoInfoWithNetLayerDetails
MakeMeshClosTopo(bool pcieMix = false, u32 deviceNumPerModule = 8, std::vector<u32> localNetIns = {8, 2})
{
    TopoInfoWithNetLayerDetails topo{};
    topo.deviceType = HcclDevType::DEV_TYPE_950;
    topo.hostDpuOnly = true;
    topo.userRankSize = 16;
    topo.deviceNumPerModule = deviceNumPerModule;
    topo.topoLevelNums = TOPO_LEVEL_NUM_3;
    topo.level0Topo = Level0Shape::MESH_1D_CLOS;
    topo.level0PcieMix = pcieMix;
    topo.Level1Nhr = true;
    topo.netLayerDetails.localNetInsSizeOfLayer = localNetIns;
    return topo;
}

TopoInfoWithNetLayerDetails MakeCcuClosTopo(bool pcieMix, u32 topoLevelNums = TOPO_LEVEL_NUM_1)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.deviceType = HcclDevType::DEV_TYPE_950;
    topo.userRankSize = 8;
    topo.deviceNumPerModule = 8;
    topo.topoLevelNums = topoLevelNums;
    topo.level0Topo = Level0Shape::CLOS;
    topo.level0PcieMix = pcieMix;
    topo.netLayerDetails.localNetInsSizeOfLayer = {8, 2};
    topo.topoInstDetailsOfLayer.resize(1);
    topo.topoInstDetailsOfLayer[0].rankNumForTopoType[CommTopo::COMM_TOPO_CLOS] = {topo.userRankSize};
    return topo;
}

class NdaClosAttrsTest : public testing::Test {
protected:
    void SetUp() override
    {
        ResetSelectorState();
        inline_reduce_ut::SetNdaSupported(true);
    }

    void TearDown() override { ResetSelectorState(); }
};

TEST_F(NdaClosAttrsTest, RegistersNdaOnlyOn950ClosThreeLevel)
{
    const std::pair<const char*, const char*> algNames[] = {{AR_NDA, "AllReduce"}, {RS_NDA, "ReduceScatter"}};
    for (const auto& [algName, scene] : algNames) {
        SCOPED_TRACE(scene);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_CLOS);
        EXPECT_EQ(attrs->topo.minTopoLevelNum, TOPO_LEVEL_NUM_3);
        EXPECT_EQ(attrs->topo.maxTopoLevelNum, TOPO_LEVEL_NUM_3);
        EXPECT_TRUE(attrs->topo.isHostDpuOnly);
        EXPECT_TRUE(attrs->topo.isSupportLevel1Nhr);
        EXPECT_FALSE(attrs->topo.isSupportLevel0PcieMix);
        EXPECT_EQ(attrs->topo.supportDevTypes, std::set<HcclDevType>{HcclDevType::DEV_TYPE_950});
        EXPECT_FALSE(attrs->op.isSupportProd);
        EXPECT_EQ(attrs->op.unsupportedDataTypes, UNSUPPORTED_64BIT);
        EXPECT_NE(attrs->topo.topoPrecondCheck, nullptr);
    }
}

TEST_F(NdaClosAttrsTest, PreconditionsCheckNdaSupport)
{
    const std::pair<const char*, const char*> algNames[] = {{AR_NDA, "AllReduce"}, {RS_NDA, "ReduceScatter"}};
    for (const auto& [algName, scene] : algNames) {
        SCOPED_TRACE(scene);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

        auto normalTopo = MakeClosTopo(false);
        inline_reduce_ut::SetNdaCapability(normalTopo, true);
        EXPECT_TRUE(attrs->topo.topoPrecondCheck(&normalTopo));

        auto noNdaTopo = MakeClosTopo(false);
        inline_reduce_ut::SetNdaCapability(noNdaTopo, false);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&noNdaTopo));
    }
}

TEST_F(NdaClosAttrsTest, LegacyNdaAlgosHaveClosAndNdaPreconditions)
{
    for (const char* algName : LEGACY_NDA_ALGOS) {
        SCOPED_TRACE(algName);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_CLOS | LEVEL0_TOPO_MESH_1D_CLOS);
        EXPECT_EQ(attrs->topo.supportDevTypes, std::set<HcclDevType>{HcclDevType::DEV_TYPE_950});
        EXPECT_FALSE(attrs->topo.isSupportLevel0PcieMix);
        EXPECT_NE(attrs->topo.topoPrecondCheck, nullptr);

        auto supportedTopo = MakeClosTopo(false);
        SetNdaCapability(supportedTopo, true);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &supportedTopo, false).matched);

        auto noNdaTopo = MakeClosTopo(false);
        SetNdaCapability(noNdaTopo, false);
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &noNdaTopo, false).matched);

        auto pcieMixTopo = MakeClosTopo(true);
        SetNdaCapability(pcieMixTopo, true);
        auto pcieMixResult = CheckAlgoMatchTopoWithReason(algName, &pcieMixTopo, false);
        EXPECT_FALSE(pcieMixResult.matched);
        EXPECT_EQ(pcieMixResult.reason, "level0PcieMix=true, isSupportLevel0PcieMix=false");
    }
}

TEST_F(NdaClosAttrsTest, ClosCcuAlgosSupportClosAndGuards)
{
    const char* singleLevelAlgos[] = {
        "CcuSchedAllReduceSoleMesh", "CcuSchedReduceScatterSoleMesh", "CcuSchedAllGatherSoleMesh",
        "CcuSchedBroadcastSoleMesh", "CcuSchedReduceSoleMesh",        "CcuSchedScatterSoleMesh",
    };
    for (const char* algName : singleLevelAlgos) {
        SCOPED_TRACE(algName);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_NE(attrs->topo.supportLevel0Topos & LEVEL0_TOPO_CLOS, 0);
        auto topo = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_1);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &topo, false).matched);
        auto pcieMixTopo = MakeCcuClosTopo(true, TOPO_LEVEL_NUM_1);
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &pcieMixTopo, false).matched);
        auto multiTopo = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_2);
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &multiTopo, false).matched);
    }

    const char* multiLevelAlgos[] = {
        "CcuSchedAllToAllSoleMesh",
        "CcuSchedAllToAllVSoleMesh",
        "CcuSchedAllToAllVCSoleMesh",
    };
    for (const char* algName : multiLevelAlgos) {
        SCOPED_TRACE(algName);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_NE(attrs->topo.supportLevel0Topos & LEVEL0_TOPO_CLOS, 0);
        auto topo1 = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_1);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &topo1, false).matched);
        auto topo2 = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_2);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &topo2, false).matched);
    }

    for (const char* algName : {"CcuSchedAllToAllSoleMesh", "CcuSchedAllToAllVCSoleMesh"}) {
        SCOPED_TRACE(algName);
        auto topo = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_2);
        topo.level0Topo = Level0Shape::MESH_1D_CLOS;
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &topo, false).matched);

        auto meshTopo = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_2);
        meshTopo.level0Topo = Level0Shape::MESH_1D;
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &meshTopo, false).matched);
    }
}

TEST_F(NdaClosAttrsTest, AllGatherNhrNhrNdaRejectsTwoLevelClos)
{
    constexpr const char* ALG_NAME = "DpuAllGatherSequenceNHRNHRNDA";
    const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(ALG_NAME);
    ASSERT_NE(attrs, nullptr);
    auto twoLevel = MakeClosTopo(false);
    twoLevel.topoLevelNums = TOPO_LEVEL_NUM_2;
    SetNdaCapability(twoLevel, true);
    EXPECT_FALSE(CheckAlgoMatchTopoWithReason(ALG_NAME, &twoLevel, false).matched);
    auto threeLevel = MakeClosTopo(false);
    threeLevel.topoLevelNums = TOPO_LEVEL_NUM_3;
    SetNdaCapability(threeLevel, true);
    EXPECT_TRUE(CheckAlgoMatchTopoWithReason(ALG_NAME, &threeLevel, false).matched);
}

TEST_F(NdaClosAttrsTest, ClosSoleNhrAndBroadcastScatterNdaAttrs)
{
    for (const char* algName : {"AicpuAllGatherSoleNHR", "AicpuReduceScatterSoleNHR"}) {
        SCOPED_TRACE(algName);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_NE(attrs->topo.supportLevel0Topos & LEVEL0_TOPO_CLOS, 0);
    }

    for (const char* algName : {"DpuBroadcastSequenceMeshNHRNDA", "DpuScatterSequenceMeshNHRNDA"}) {
        SCOPED_TRACE(algName);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_CLOS | LEVEL0_TOPO_MESH_1D_CLOS);
        EXPECT_EQ(attrs->topo.supportDevTypes, std::set<HcclDevType>{HcclDevType::DEV_TYPE_950});
        EXPECT_FALSE(attrs->topo.isSupportLevel0PcieMix);
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

        auto supportedTopo = MakeClosTopo(false);
        SetNdaCapability(supportedTopo, true);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &supportedTopo, false).matched);

        auto noNdaTopo = MakeClosTopo(false);
        SetNdaCapability(noNdaTopo, false);
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &noNdaTopo, false).matched);

        auto pcieMixTopo = MakeClosTopo(true);
        SetNdaCapability(pcieMixTopo, true);
        EXPECT_FALSE(CheckAlgoMatchTopoWithReason(algName, &pcieMixTopo, false).matched);
    }
}

TEST_F(NdaClosAttrsTest, ClosCcuAlgosOpPrecondCheckUsesClosGraph)
{
    for (const char* algName :
         {"CcuSchedAllToAllSoleMesh", "CcuSchedAllToAllVSoleMesh", "CcuSchedAllToAllVCSoleMesh"}) {
        SCOPED_TRACE(algName);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr);
        ASSERT_NE(attrs->op.opPrecondCheck, nullptr);
        OpParam param{};
        param.hcclComm = reinterpret_cast<HcclComm>(0x5151);
        param.opType = attrs->opType;
        auto topo = MakeCcuClosTopo(false, TOPO_LEVEL_NUM_1);

        SetUtClosGraph(8, false, false);
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
        EXPECT_TRUE(attrs->op.opPrecondCheck(param, &topo));
#else
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));
#endif

        topo.isUBX = true;
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));
        topo.isUBX = false;

        topo.level0PcieMix = true;
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));
        topo.level0PcieMix = false;

        topo.userRankSize = 129;
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));
        topo.userRankSize = 8;

        SetUtClosGraph(8, true, false);
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));

        SetUtClosGraph(8, false, true);
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));

        ResetUtClosGraph();
        EXPECT_FALSE(attrs->op.opPrecondCheck(param, &topo));
    }
}

TEST_F(NdaClosAttrsTest, CostModelFiltersDeviceAndPcieMix)
{
    const std::pair<const char*, const char*> algNames[] = {{AR_NDA, "AllReduce"}, {RS_NDA, "ReduceScatter"}};
    for (const auto& [algName, scene] : algNames) {
        SCOPED_TRACE(scene);
        auto supportedTopo = MakeClosTopo(false);
        inline_reduce_ut::SetNdaCapability(supportedTopo, true);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(algName, &supportedTopo, false).matched);

        auto pcieMixTopo = MakeClosTopo(true);
        inline_reduce_ut::SetNdaCapability(pcieMixTopo, true);
        auto pcieMixResult = CheckAlgoMatchTopoWithReason(algName, &pcieMixTopo, false);
        EXPECT_FALSE(pcieMixResult.matched);
        EXPECT_EQ(pcieMixResult.reason, "level0PcieMix=true, isSupportLevel0PcieMix=false");

        auto deviceTopo = MakeClosTopo(false, HcclDevType::DEV_TYPE_960);
        inline_reduce_ut::SetNdaCapability(deviceTopo, true);
        auto deviceResult = CheckAlgoMatchTopoWithReason(algName, &deviceTopo, false);
        EXPECT_FALSE(deviceResult.matched);
        EXPECT_EQ(
            deviceResult.reason,
            "deviceType=" + std::to_string(static_cast<int>(HcclDevType::DEV_TYPE_960)) + " not in supportDevTypes");
    }
}

TEST_F(NdaClosAttrsTest, SequenceNhrNdaAttrsSupportMesh1DClosAndLevel1Nhr)
{
    auto meshClosTopo = MakeMeshClosTopo();
    inline_reduce_ut::SetNdaCapability(meshClosTopo, true);
    const std::pair<const char*, int> names[] = {
        {AR_MESH_NHR_NDA, LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_CLOS},
        {AR_NHR_NHR_NDA, LEVEL0_TOPO_MESH_1D_CLOS},
    };
    for (const auto& [name, expectedMask] : names) {
        SCOPED_TRACE(name);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(name);
        ASSERT_NE(attrs, nullptr);
        EXPECT_TRUE(attrs->topo.isSupportLevel1Nhr);
        EXPECT_EQ(attrs->topo.supportLevel0Topos, expectedMask);
        auto result = CheckAlgoMatchTopoWithReason(name, &meshClosTopo, false);
        EXPECT_TRUE(result.matched) << result.reason;
    }

    // 仅支持 MESH_1D_CLOS，MESH_1D 不应匹配
    auto mesh1dTopo = MakeMeshClosTopo();
    mesh1dTopo.level0Topo = Level0Shape::MESH_1D;
    inline_reduce_ut::SetNdaCapability(mesh1dTopo, true);
    auto mesh1dResult = CheckAlgoMatchTopoWithReason(AR_MESH_NHR_NDA, &mesh1dTopo, false);
    EXPECT_FALSE(mesh1dResult.matched);
}

TEST_F(NdaClosAttrsTest, NhrNhrNdaPreconditionsRejectSingleCardAndPcieMix)
{
    const char* names[] = {AR_NHR_NHR_NDA, RS_NHR_NHR_NDA};
    for (const char* name : names) {
        SCOPED_TRACE(name);
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(name);
        ASSERT_NE(attrs, nullptr);
        ASSERT_NE(attrs->topo.topoPrecondCheck, nullptr);

        auto okTopo = MakeMeshClosTopo();
        inline_reduce_ut::SetNdaCapability(okTopo, true);
        EXPECT_TRUE(attrs->topo.topoPrecondCheck(&okTopo));

        auto pcieMixTopo = MakeMeshClosTopo(true);
        inline_reduce_ut::SetNdaCapability(pcieMixTopo, true);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&pcieMixTopo));

        auto oneDevTopo = MakeMeshClosTopo(false, 1);
        inline_reduce_ut::SetNdaCapability(oneDevTopo, true);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&oneDevTopo));

        auto instOneTopo = MakeMeshClosTopo(false, 8, {1});
        inline_reduce_ut::SetNdaCapability(instOneTopo, true);
        EXPECT_FALSE(attrs->topo.topoPrecondCheck(&instOneTopo));
    }
}
} // namespace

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

#include "alg_attrs_registry.h"
#include "cost_model.h"
#include "selector_test_common.h"

namespace {
using inline_reduce_ut::ResetSelectorState;
using ops_hccl::AlgAttrs;
using ops_hccl::AlgAttrsRegistry;
using ops_hccl::CheckAlgoMatchTopoWithReason;
using ops_hccl::LEVEL0_TOPO_CLOS;
using ops_hccl::Level0Shape;
using ops_hccl::TOPO_LEVEL_NUM_3;
using ops_hccl::TopoInfoWithNetLayerDetails;
using ops_hccl::UNSUPPORTED_64BIT;

constexpr const char* AR_NDA = "DpuAllReduceSequenceNHRNHRNDA";
constexpr const char* RS_NDA = "DpuReduceScatterSequenceNHRMeshNDA";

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
} // namespace

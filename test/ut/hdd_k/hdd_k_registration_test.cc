/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <vector>
#include <gtest/gtest.h>
#include "alg_attrs_registry.h"
#include "alg_env_config.h"
#include "alg_parse.h"
#include "coll_alg_v2_exec_registry.h"
#include "cost_model.h"

namespace ops_hccl {
constexpr char HDD_K_ALG_NAME[] = "AicpuAllReduceSoleHDDK";

// The executor guard suite stubs environment access instead of linking alg_env_config.cc.
const u8& GetExternalInputHcclDeterministic()
{
    static constexpr u8 LEVEL = static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_DISABLE);
    return LEVEL;
}

TEST(HddKRegistration, AttributesMatchAllReduceExecutor)
{
    const auto* attrs = AlgAttrsRegistry::Instance().Get(HDD_K_ALG_NAME);
    ASSERT_NE(attrs, nullptr);
    EXPECT_EQ(attrs->name, HDD_K_ALG_NAME);
    EXPECT_EQ(attrs->opType, HcclCMDType::HCCL_CMD_ALLREDUCE);
    EXPECT_EQ(attrs->engine, OpExecuteConfig::AICPU_TS);
    EXPECT_EQ(attrs->algoTypes, std::vector<AlgoType>{AlgoType::NHR});
    EXPECT_EQ(attrs->topo.supportLevel0Topos, LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_CLOS | LEVEL0_TOPO_MESH_1D_CLOS);
    EXPECT_TRUE(attrs->topo.isSupportLevel1Nhr);
    EXPECT_FALSE(attrs->topo.isSupportLevel0PcieMix);
    EXPECT_FALSE(attrs->op.isSupportProd);
    EXPECT_EQ(attrs->op.unsupportedDataTypes, UNSUPPORTED_64BIT);
    EXPECT_NE(attrs->op.opPriorityCheck, nullptr);

    auto executor = CollAlgExecRegistryV2::Instance().GetAlgExec(attrs->opType, attrs->name);
    EXPECT_NE(executor, nullptr);

    const auto* all = GetAllAlgos();
    ASSERT_NE(all, nullptr);
    ASSERT_NE(all->algElements, nullptr);
    const auto matches = std::count_if(all->algElements, all->algElements + all->count, [attrs](const AlgElement& alg) {
        return alg.opType == attrs->opType && alg.algName == attrs->name;
    });
    EXPECT_EQ(matches, 1);
}

TEST(HddKRegistration, TopologyRequiresPowerOfTwoRanks)
{
    const auto* attrs = AlgAttrsRegistry::Instance().Get(HDD_K_ALG_NAME);
    ASSERT_NE(attrs, nullptr);
    ASSERT_NE(attrs->topo.topoCustomCheck, nullptr);
    const auto accepts = [attrs](u32 ranks) {
        TopoInfoWithNetLayerDetails topo{};
        topo.userRankSize = ranks;
        return attrs->topo.topoCustomCheck(&topo);
    };
    EXPECT_FALSE(accepts(0));
    EXPECT_TRUE(accepts(1));
    EXPECT_FALSE(accepts(3));
    EXPECT_TRUE(accepts(4));
}
} // namespace ops_hccl

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 1+x 非对称 level0 下 AllGather/AllReduce/ReduceScatter 的 NDR/NDA 选路 UT。

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "all_gather_auto_selector.h"
#include "all_reduce_auto_selector.h"
#include "auto_selector_base.h"
#include "reduce_scatter_auto_selector.h"

namespace {

using ops_hccl::AllGatherAutoSelector;
using ops_hccl::AllReduceAutoSelector;
using ops_hccl::AutoSelectorBase;
using ops_hccl::Level0Shape;
using ops_hccl::OpParam;
using ops_hccl::ReduceScatterAutoSelector;
using ops_hccl::SelectorStatus;
using ops_hccl::TopoInfoWithNetLayerDetails;

OpParam MakeParam(HcclCMDType opType, u64 count = 1024, HcclDataType dataType = HCCL_DATA_TYPE_FP32)
{
    OpParam param{};
    param.opType = opType;
    param.DataDes.count = count;
    param.DataDes.dataType = dataType;
    param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
    return param;
}

// 1+x 非对称 MESH_1D_CLOS 拓扑（实例 {1,4}，Level1Nhr=true）
TopoInfoWithNetLayerDetails MakeAsymmetricClosTopo(bool localInstOne)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRankSize = 5;
    topo.topoLevelNums = 3;
    topo.level0Topo = Level0Shape::MESH_1D_CLOS;
    topo.level0PcieMix = false;
    topo.Level1Nhr = true;
    topo.deviceNumPerModule = localInstOne ? 1 : 4;
    topo.netLayerDetails.instSizeListOfLayer = {{1, 4}};
    topo.netLayerDetails.localNetInsSizeOfLayer = localInstOne ? std::vector<u32>{1} : std::vector<u32>{4};
    return topo;
}

// 无 1 卡实例的对称对照拓扑
TopoInfoWithNetLayerDetails MakeSymmetricClosTopo(u32 instSize)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRankSize = 2 * instSize;
    topo.topoLevelNums = 3;
    topo.level0Topo = Level0Shape::CLOS;
    topo.level0PcieMix = false;
    topo.deviceNumPerModule = instSize;
    topo.netLayerDetails.instSizeListOfLayer = {{instSize, instSize}};
    topo.netLayerDetails.localNetInsSizeOfLayer = {instSize};
    return topo;
}

TEST(AsymmetricLevel0SelectorTest, HasLevel0InstSizeOneBoundary)
{
    EXPECT_FALSE(AutoSelectorBase::HasLevel0InstSizeOne(nullptr));
    TopoInfoWithNetLayerDetails topo{};
    EXPECT_FALSE(AutoSelectorBase::HasLevel0InstSizeOne(&topo));
    topo.netLayerDetails.instSizeListOfLayer = {{}};
    EXPECT_FALSE(AutoSelectorBase::HasLevel0InstSizeOne(&topo));
    topo.netLayerDetails.instSizeListOfLayer = {{4, 8}};
    EXPECT_FALSE(AutoSelectorBase::HasLevel0InstSizeOne(&topo));
    topo.netLayerDetails.instSizeListOfLayer = {{1}};
    EXPECT_TRUE(AutoSelectorBase::HasLevel0InstSizeOne(&topo));
    topo.netLayerDetails.instSizeListOfLayer = {{1, 4}};
    EXPECT_TRUE(AutoSelectorBase::HasLevel0InstSizeOne(&topo));
}

TEST(AsymmetricLevel0SelectorTest, AllGatherNdrSelectsMeshNhrForAllLocalViews)
{
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_ALLGATHER);
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    for (bool localInstOne : {true, false}) {
        TopoInfoWithNetLayerDetails topo = MakeAsymmetricClosTopo(localInstOne);
        std::string algName;
        EXPECT_EQ(selectorBase.SelectNdrAlgo(&topo, param, {}, algName), SelectorStatus::MATCH);
        EXPECT_EQ(algName, "DpuAllGatherSequenceMeshNHR");
    }
    TopoInfoWithNetLayerDetails symmetricTopo = MakeSymmetricClosTopo(32);
    std::string symmetricAlgName;
    EXPECT_EQ(selectorBase.SelectNdrAlgo(&symmetricTopo, param, {}, symmetricAlgName), SelectorStatus::MATCH);
    EXPECT_EQ(symmetricAlgName, "DpuAllGatherSequenceNHRNHR");
}

TEST(AsymmetricLevel0SelectorTest, AllGatherNdaSelectsMeshNhrNdaForAllLocalViews)
{
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_ALLGATHER);
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    for (bool localInstOne : {true, false}) {
        TopoInfoWithNetLayerDetails topo = MakeAsymmetricClosTopo(localInstOne);
        std::string algName;
        EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, param, {}, algName), SelectorStatus::MATCH);
        EXPECT_EQ(algName, "DpuAllGatherSequenceMeshNHRNDA");
    }
    TopoInfoWithNetLayerDetails symmetricTopo = MakeSymmetricClosTopo(32);
    symmetricTopo.level0Topo = Level0Shape::MESH_1D_CLOS;
    std::string symmetricAlgName;
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&symmetricTopo, param, {}, symmetricAlgName), SelectorStatus::MATCH);
    EXPECT_EQ(symmetricAlgName, "DpuAllGatherSequenceNHRNHRNDA");
}

TEST(AsymmetricLevel0SelectorTest, AllReduceNdrSelectsMeshMeshForAllLocalViews)
{
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_ALLREDUCE, 8 * 1024 * 1024); // FP32 32MB
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    for (bool localInstOne : {true, false}) {
        TopoInfoWithNetLayerDetails topo = MakeAsymmetricClosTopo(localInstOne);
        std::string algName;
        SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);
        EXPECT_EQ(ret, SelectorStatus::MATCH);
        EXPECT_EQ(algName, "DpuAllReduceSequenceMeshMesh");
    }
}

TEST(AsymmetricLevel0SelectorTest, AllReduceNdaSelectsMeshNhrNdaForAllLocalViews)
{
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_ALLREDUCE, 8 * 1024 * 1024); // FP32 32MB
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    for (bool localInstOne : {true, false}) {
        TopoInfoWithNetLayerDetails topo = MakeAsymmetricClosTopo(localInstOne);
        std::string algName;
        SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);
        EXPECT_EQ(ret, SelectorStatus::MATCH);
        EXPECT_EQ(algName, "DpuAllReduceSequenceMeshNHRNDA");
    }
}

TEST(AsymmetricLevel0SelectorTest, AllReduceSymmetricNoOneKeepsNhrBranches)
{
    OpParam ndrParam = MakeParam(HcclCMDType::HCCL_CMD_ALLREDUCE, 8 * 1024 * 1024);
    OpParam ndaParam = MakeParam(HcclCMDType::HCCL_CMD_ALLREDUCE, 4 * 1024 * 1024);
    TopoInfoWithNetLayerDetails topo = MakeSymmetricClosTopo(4);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    std::string ndrAlg;
    EXPECT_EQ(selectorBase.SelectNdrAlgo(&topo, ndrParam, {}, ndrAlg), SelectorStatus::MATCH);
    EXPECT_EQ(ndrAlg, "DpuAllReduceSequenceNHRMesh");
    std::string ndaAlg;
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, ndaParam, {}, ndaAlg), SelectorStatus::MATCH);
    EXPECT_EQ(ndaAlg, "DpuAllReduceSequenceNHRMeshNDA");
}

TEST(AsymmetricLevel0SelectorTest, ReduceScatterNdrSelectsMeshMeshForAllLocalViews)
{
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER, 16 * 1024 * 1024); // FP32 64MB
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    for (bool localInstOne : {true, false}) {
        TopoInfoWithNetLayerDetails topo = MakeAsymmetricClosTopo(localInstOne);
        std::string algName;
        SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);
        EXPECT_EQ(ret, SelectorStatus::MATCH);
        EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
    }
}

TEST(AsymmetricLevel0SelectorTest, ReduceScatterNdaSelectsMeshMeshNdaForAllLocalViews)
{
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER, 2 * 1024 * 1024); // FP32 8MB
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    for (bool localInstOne : {true, false}) {
        TopoInfoWithNetLayerDetails topo = MakeAsymmetricClosTopo(localInstOne);
        std::string algName;
        SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);
        EXPECT_EQ(ret, SelectorStatus::MATCH);
        EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshNHRNDA");
    }
}

TEST(AsymmetricLevel0SelectorTest, ReduceScatterSymmetricNoOneKeepsNhrBranches)
{
    OpParam ndrParam = MakeParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER, 16 * 1024 * 1024);
    OpParam ndaParam = MakeParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER, 2 * 1024 * 1024);
    TopoInfoWithNetLayerDetails topo = MakeSymmetricClosTopo(4);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;
    std::string ndrAlg;
    EXPECT_EQ(selectorBase.SelectNdrAlgo(&topo, ndrParam, {}, ndrAlg), SelectorStatus::MATCH);
    EXPECT_EQ(ndrAlg, "DpuReduceScatterSequenceNHRMesh");
    std::string ndaAlg;
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, ndaParam, {}, ndaAlg), SelectorStatus::MATCH);
    EXPECT_EQ(ndaAlg, "DpuReduceScatterSequenceNHRMeshNDA");
}

} // namespace

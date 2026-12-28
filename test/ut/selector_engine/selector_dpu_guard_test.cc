/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// IsDataTypeOrReduceTypeSpecial 的 6 处选路守护:
//   1. all_reduce_auto_selector.cc     SelectNdrAlgo -> DpuAllReducePipeLineMeshNHRNHR
//   2. all_reduce_auto_selector.cc     SelectNdaAlgo -> DpuAllReducePipeLineMeshNHRNHRNDA
//   3. reduce_auto_selector.cc         SelectNdrAlgo -> DpuReducePipeLineMeshNHRNHR
//   4. reduce_auto_selector.cc         SelectNdaAlgo -> DpuReducePipeLineMeshNHRNHRNDA
//   5. reduce_scatter_auto_selector.cc SelectNdrAlgo -> DpuReduceScatterPipeLineMeshNHRMesh
//   6. reduce_scatter_auto_selector.cc SelectNdaAlgo -> DpuReduceScatterPipeLineMeshNHRNHRNDA
// 4 种特殊入参(INT64/UINT64/FP64/PROD) × 3 个算子都必须挡住 pipeline 算法;
// 每个守护点另配一条非特殊入参对照, 证明拓扑与数据量前置条件成立(pipeline 可达)。
// 纯 CLOS SelectNdaAlgo 分支另配阈值两侧与两级拓扑回退用例, 覆盖 AG/AR/RS 新增 NDA 选路。

#include <string>

#include <gtest/gtest.h>

#include "all_gather_auto_selector.h"
#include "all_reduce_auto_selector.h"
#include "auto_selector_base.h"
#include "reduce_auto_selector.h"
#include "reduce_scatter_auto_selector.h"
#include "selector_deps_stub.h"

namespace {
using ops_hccl::AllGatherAutoSelector;
using ops_hccl::AllReduceAutoSelector;
using ops_hccl::AutoSelectorBase;
using ops_hccl::Level0Shape;
using ops_hccl::OpParam;
using ops_hccl::ReduceAutoSelector;
using ops_hccl::ReduceScatterAutoSelector;
using ops_hccl::SelectorStatus;
using ops_hccl::TOPO_LEVEL_NUM_2;
using ops_hccl::TopoInfoWithNetLayerDetails;

// DPU pipeline 分支的拓扑前置条件: 两级 MESH_1D_CLOS 且非 PCIE 混合
TopoInfoWithNetLayerDetails MakeTwoLevelMeshClosNoPcieTopo()
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRankSize = 16;
    topo.topoLevelNums = 2;
    topo.deviceNumPerModule = 8;
    topo.level0Topo = Level0Shape::MESH_1D_CLOS;
    topo.level0PcieMix = false;
    topo.netLayerDetails.localNetInsSizeOfLayer = {8, 2};
    return topo;
}

// 特殊入参: 64bit 数据类型或 PROD 归约; 4M 元素越过 NDA pipeline 的 4MB 数据量门槛
OpParam MakeSpecialInputParam(HcclCMDType opType, HcclDataType dataType, HcclReduceOp reduceType)
{
    OpParam param{};
    param.opType = opType;
    param.DataDes.count = 4 * 1024 * 1024;
    param.DataDes.dataType = dataType;
    param.reduceType = reduceType;
    return param;
}

// 非特殊入参: FP16 + SUM, 作为 pipeline 分支可达的正向对照
OpParam MakeNormalInputParam(HcclCMDType opType)
{
    return MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
}
} // namespace

// ---------- 守护点 1: AllReduce SelectNdrAlgo ----------
TEST(AllReduceDpuPipelineGuardTest, SpecialInputsFallBackToSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    HcclCMDType opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
    OpParam int64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam uint64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_UINT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam fp64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam prodParam = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string int64Alg;
    SelectorStatus int64Ret = selectorBase.SelectNdrAlgo(&topo, int64Param, {}, int64Alg);
    std::string uint64Alg;
    SelectorStatus uint64Ret = selectorBase.SelectNdrAlgo(&topo, uint64Param, {}, uint64Alg);
    std::string fp64Alg;
    SelectorStatus fp64Ret = selectorBase.SelectNdrAlgo(&topo, fp64Param, {}, fp64Alg);
    std::string prodAlg;
    SelectorStatus prodRet = selectorBase.SelectNdrAlgo(&topo, prodParam, {}, prodAlg);

    // then
    EXPECT_EQ(int64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(int64Alg, "DpuAllReduceSequenceMeshMesh");
    EXPECT_EQ(uint64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(uint64Alg, "DpuAllReduceSequenceMeshMesh");
    EXPECT_EQ(fp64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(fp64Alg, "DpuAllReduceSequenceMeshMesh");
    EXPECT_EQ(prodRet, SelectorStatus::MATCH);
    EXPECT_EQ(prodAlg, "DpuAllReduceSequenceMeshMesh");
}

TEST(AllReduceDpuPipelineGuardTest, NonSpecialInputSelectsPipelineAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReducePipeLineMeshNHRNHR");
}

// ---------- 守护点 2: AllReduce SelectNdaAlgo ----------
TEST(AllReduceNdaPipelineGuardTest, SpecialInputsFallBackToSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    HcclCMDType opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
    OpParam int64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam uint64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_UINT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam fp64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam prodParam = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string int64Alg;
    SelectorStatus int64Ret = selectorBase.SelectNdaAlgo(&topo, int64Param, {}, int64Alg);
    std::string uint64Alg;
    SelectorStatus uint64Ret = selectorBase.SelectNdaAlgo(&topo, uint64Param, {}, uint64Alg);
    std::string fp64Alg;
    SelectorStatus fp64Ret = selectorBase.SelectNdaAlgo(&topo, fp64Param, {}, fp64Alg);
    std::string prodAlg;
    SelectorStatus prodRet = selectorBase.SelectNdaAlgo(&topo, prodParam, {}, prodAlg);

    // then
    EXPECT_EQ(int64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(int64Alg, "DpuAllReduceSequenceMeshNHRNDA");
    EXPECT_EQ(uint64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(uint64Alg, "DpuAllReduceSequenceMeshNHRNDA");
    EXPECT_EQ(fp64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(fp64Alg, "DpuAllReduceSequenceMeshNHRNDA");
    EXPECT_EQ(prodRet, SelectorStatus::MATCH);
    EXPECT_EQ(prodAlg, "DpuAllReduceSequenceMeshNHRNDA");
}

TEST(AllReduceNdaPipelineGuardTest, ScaledDataSizeBelowThresholdSelectsSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceNHRNHRNDA");
}

TEST(AllReduceNdaPipelineGuardTest, NonSpecialInputSelectsPipelineAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE);
    param.DataDes.count = 64 * 1024 * 1024; // FP16 单 rank 128MB, 16 rank 下 8MB, 超过 4MB 门槛
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReducePipeLineMeshNHRNHRNDA");
}

// userRankSize 为 0 时不做缩放, dataSize 直接与固定 4MB 门槛比较
TEST(AllReduceNdaPipelineGuardTest, RankSizeZeroAboveThresholdSelectsPipelineAlgo)
{
    // given: 同一份 8MB 数据在 16 rank 下回退序列算法, rankSize 为 0 时应直接超过 4MB 门槛
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    topo.userRankSize = 0;
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReducePipeLineMeshNHRNHRNDA");
}

TEST(AllReduceNdaPipelineGuardTest, RankSizeZeroAtThresholdSelectsSequenceAlgo)
{
    // given: FP16 恰好 4MB, 等于门槛, 判断为严格大于, 不触发 pipeline
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    topo.userRankSize = 0;
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE);
    param.DataDes.count = 2 * 1024 * 1024;
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceNHRNHRNDA");
}

TEST(AllReduceNdaPipelineGuardTest, PcieMixTopoSkipsNdaSelection)
{
    // given: MESH_1D_CLOS 且 level0PcieMix，NDA 算法前置条件均拒绝 pcieMix
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    topo.level0PcieMix = true;
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when / then: 普通入参与特殊入参都应回退 NDR 选路
    std::string normalAlg;
    OpParam normalParam = MakeNormalInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE);
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, normalParam, {}, normalAlg), SelectorStatus::NOT_MATCH);
    std::string specialAlg;
    OpParam specialParam
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, specialParam, {}, specialAlg), SelectorStatus::NOT_MATCH);
}

// ---------- 守护点 3: Reduce SelectNdrAlgo ----------
TEST(ReduceDpuPipelineGuardTest, SpecialInputsFallBackToSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    HcclCMDType opType = HcclCMDType::HCCL_CMD_REDUCE;
    OpParam int64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam uint64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_UINT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam fp64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam prodParam = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string int64Alg;
    SelectorStatus int64Ret = selectorBase.SelectNdrAlgo(&topo, int64Param, {}, int64Alg);
    std::string uint64Alg;
    SelectorStatus uint64Ret = selectorBase.SelectNdrAlgo(&topo, uint64Param, {}, uint64Alg);
    std::string fp64Alg;
    SelectorStatus fp64Ret = selectorBase.SelectNdrAlgo(&topo, fp64Param, {}, fp64Alg);
    std::string prodAlg;
    SelectorStatus prodRet = selectorBase.SelectNdrAlgo(&topo, prodParam, {}, prodAlg);

    // then
    EXPECT_EQ(int64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(int64Alg, "DpuReduceSequenceMeshMesh");
    EXPECT_EQ(uint64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(uint64Alg, "DpuReduceSequenceMeshMesh");
    EXPECT_EQ(fp64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(fp64Alg, "DpuReduceSequenceMeshMesh");
    EXPECT_EQ(prodRet, SelectorStatus::MATCH);
    EXPECT_EQ(prodAlg, "DpuReduceSequenceMeshMesh");
}

TEST(ReduceDpuPipelineGuardTest, NonSpecialInputSelectsPipelineAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE);
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReducePipeLineMeshNHRNHR");
}

// ---------- 守护点 4: ReduceScatter SelectNdrAlgo ----------
TEST(ReduceScatterDpuPipelineGuardTest, SpecialInputsFallBackToSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    HcclCMDType opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER;
    OpParam int64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam uint64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_UINT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam fp64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam prodParam = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string int64Alg;
    SelectorStatus int64Ret = selectorBase.SelectNdrAlgo(&topo, int64Param, {}, int64Alg);
    std::string uint64Alg;
    SelectorStatus uint64Ret = selectorBase.SelectNdrAlgo(&topo, uint64Param, {}, uint64Alg);
    std::string fp64Alg;
    SelectorStatus fp64Ret = selectorBase.SelectNdrAlgo(&topo, fp64Param, {}, fp64Alg);
    std::string prodAlg;
    SelectorStatus prodRet = selectorBase.SelectNdrAlgo(&topo, prodParam, {}, prodAlg);

    // then
    EXPECT_EQ(int64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(int64Alg, "DpuReduceScatterSequenceMeshMesh");
    EXPECT_EQ(uint64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(uint64Alg, "DpuReduceScatterSequenceMeshMesh");
    EXPECT_EQ(fp64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(fp64Alg, "DpuReduceScatterSequenceMeshMesh");
    EXPECT_EQ(prodRet, SelectorStatus::MATCH);
    EXPECT_EQ(prodAlg, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuPipelineGuardTest, NonSpecialInputSelectsPipelineAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterPipeLineMeshNHRMesh");
}

// 2 层 CLOS 不满足 NHR 大流量分支（要求 3 层），统一回退 Mesh*。
TopoInfoWithNetLayerDetails MakeTwoLevelClosTopo(u32 rankSize)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRankSize = rankSize;
    topo.topoLevelNums = TOPO_LEVEL_NUM_2;
    topo.level0Topo = Level0Shape::CLOS;
    topo.deviceNumPerModule = 8;
    // 实例尺寸乘积等于 rankSize，L0 实例数不是 1。
    topo.netLayerDetails.localNetInsSizeOfLayer = {rankSize / 2, 2};
    return topo;
}

// 3 层 CLOS：NHRNHR/NHRMesh 大流量分支要求 topoLevelNums >= 3。
TopoInfoWithNetLayerDetails MakeThreeLevelClosTopo(u32 rankSize)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRankSize = rankSize;
    topo.topoLevelNums = 3;
    topo.level0Topo = Level0Shape::CLOS;
    topo.deviceNumPerModule = 8;
    topo.netLayerDetails.localNetInsSizeOfLayer = {rankSize / 4, 2, 2};
    return topo;
}

OpParam MakeClosParam(
    u64 count, HcclDataType dataType = HCCL_DATA_TYPE_FP32, HcclReduceOp reduceType = HcclReduceOp::HCCL_REDUCE_SUM)
{
    OpParam param{};
    param.opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER;
    param.DataDes.count = count;
    param.DataDes.dataType = dataType;
    param.reduceType = reduceType;
    return param;
}

// ---------- 纯 CLOS SelectNdaAlgo 分支阈值与特殊入参守护 ----------
TEST(AllGatherNdaClosTest, Rank8TotalDataAtThresholdSelectsMeshNhrNda)
{
    // given: FP16 单卡 1MB, 8 卡总量恰为 8MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLGATHER, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 8 * 1024 * 1024 / 8 / sizeof(u16);
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllGatherSequenceMeshNHRNDA");
}

TEST(AllGatherNdaClosTest, Rank8TotalDataBelowThresholdSelectsNhrNhrNda)
{
    // given: FP16 单卡数据量略小于 1MB, 8 卡总量小于 8MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLGATHER, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 8 * 1024 * 1024 / 8 / sizeof(u16) - 1;
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllGatherSequenceNHRNHRNDA");
}

TEST(AllGatherNdaClosTest, Rank16TotalDataAtThresholdSelectsMeshNhrNda)
{
    // given: FP16 单卡 2MB, 16 卡总量恰为 32MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLGATHER, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 32 * 1024 * 1024 / 16 / sizeof(u16);
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllGatherSequenceMeshNHRNDA");
}

TEST(AllGatherNdaClosTest, Rank16TotalDataBelowThresholdSelectsNhrNhrNda)
{
    // given: FP16 单卡数据量略小于 2MB, 16 卡总量小于 32MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLGATHER, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 32 * 1024 * 1024 / 16 / sizeof(u16) - 1;
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllGatherSequenceNHRNHRNDA");
}

TEST(AllReduceNdaClosTest, Rank16DataAtThresholdSelectsMeshNhrNda)
{
    // given: FP16 4M 元素恰为 8MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceMeshNHRNDA");
}

TEST(AllReduceNdaClosTest, Rank16DataAboveThresholdSelectsNhrNhrNda)
{
    // given: FP16 数据量大于 8MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count += 1;
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceNHRMeshNDA");
}

TEST(AllReduceNdaClosTest, RankAboveMaxSelectsNhrNhrNda)
{
    // given: 32 卡超过 Mesh 回退的最大卡数
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(32);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceNHRMeshNDA");
}

TEST(AllReduceNdaClosTest, SpecialInputSelectsMeshNhrNda)
{
    // given: 32 卡超过卡数阈值, 但 INT64 特殊类型必须回退 Mesh NDA
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(32);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceMeshNHRNDA");
}

TEST(ReduceScatterNdaClosTest, Rank8TotalDataAtThresholdSelectsMeshMeshNda)
{
    // given: FP32 单卡 2MB, 8 卡总量恰为 16MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 16 * 1024 * 1024 / 8 / sizeof(u32);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshNHRNDA");
}

TEST(ReduceScatterNdaClosTest, Rank8TotalDataAboveThresholdSelectsNhrMeshNda)
{
    // given: FP32 单卡数据量略大于 2MB, 8 卡总量大于 16MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 16 * 1024 * 1024 / 8 / sizeof(u32) + 1;
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceNHRMeshNDA");
}

TEST(AllGatherNdaClosTest, TwoLevelTopoSelectsMeshNhrNda)
{
    // given: 两级 CLOS 且总量低于 8MB, 若按三级拓扑阈值应走 NHRNHRNDA, 实际必须回退 Mesh NDA
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelClosTopo(8);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLGATHER, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    param.DataDes.count = 8 * 1024 * 1024 / 8 / sizeof(u16) - 1;
    AllGatherAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllGatherSequenceMeshNHRNDA");
}

TEST(AllReduceNdaClosTest, TwoLevelTopoSelectsMeshNhrNda)
{
    // given: 两级 CLOS 且卡数/数据量超过 Mesh 回退阈值, 实际必须回退 Mesh NDA
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelClosTopo(32);
    OpParam param
        = MakeSpecialInputParam(HcclCMDType::HCCL_CMD_ALLREDUCE, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_SUM);
    AllReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuAllReduceSequenceMeshNHRNDA");
}

TEST(ReduceScatterNdaClosTest, TwoLevelTopoSelectsMeshMeshNda)
{
    // given: 两级 CLOS 且总量超过 16MB, 实际必须回退 Mesh Mesh NDA
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelClosTopo(16);
    OpParam param = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshNHRNDA");
}

TEST(ReduceScatterNdaClosTest, RankAboveMaxSelectsNhrMeshNda)
{
    // given: 16 卡超过 Mesh 回退的最大卡数
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceNHRMeshNDA");
}

TEST(ReduceScatterNdaClosTest, SpecialInputSelectsMeshMeshNda)
{
    // given: 16 卡超过卡数阈值, 但 INT64 特殊类型必须回退 Mesh Mesh NDA
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshNHRNDA");
}

TEST(ReduceScatterDpuClosSelectTest, Rank8At64MbSelectsMeshMesh)
{
    // 总量正好 64MB
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelClosTopo(8);
    OpParam param = MakeClosParam((64ULL * 1024 * 1024) / (4 * 8));
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank8Above64MbSelectsNhrMesh)
{
    // 3 层 CLOS：单卡数据量超过 64MB
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param = MakeClosParam((64ULL * 1024 * 1024) / 4 + 1);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceNHRMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank16SmallSelectsMeshMesh)
{
    // 16 rank 小包
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelClosTopo(16);
    OpParam param = MakeClosParam(512);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank32SmallSelectsNhrMesh)
{
    // 3 层 CLOS：>=16 rank 小包也走 NHRMesh
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(32);
    OpParam param = MakeClosParam(512);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceNHRMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank16SmallSelectsNhrMesh)
{
    // 3 层 CLOS：16 rank 是 rank 门槛的闭区间边界
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(16);
    OpParam param = MakeClosParam(512);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceNHRMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank8SmallFallsBackToMeshMesh)
{
    // 3 层 CLOS，但 rank<16 且单卡数据量<64MB，不命中大流量分支
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param = MakeClosParam(512);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank32BigPacketPcieMixFallsBackToMeshMesh)
{
    // 3 层 CLOS 大流量，但 level0PcieMix 不进入 NHR 分支
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(32);
    topo.level0PcieMix = true;
    OpParam param = MakeClosParam((64ULL * 1024 * 1024) / 4 + 1);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank32BigPacketTwoLevelFallsBackToMeshMesh)
{
    // 大流量但只有 2 层，不命中 NHR 分支
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelClosTopo(32);
    OpParam param = MakeClosParam((64ULL * 1024 * 1024) / 4 + 1);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank32Int64FallsBackToMeshMesh)
{
    // 3 层 CLOS 大流量，但 NHRMesh 不支持 64bit
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(32);
    OpParam param = MakeClosParam(512, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank32ProdFallsBackToMeshMesh)
{
    // 3 层 CLOS 大流量，但 NHRMesh 不支持 PROD
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(32);
    OpParam param = MakeClosParam(512, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

TEST(ReduceScatterDpuClosSelectTest, Rank8Above64MbFp64FallsBackToMeshMesh)
{
    // 3 层 CLOS 单卡超 64MB 本该走 NHRMesh，但 FP64 不支持，回退 MeshMesh
    TopoInfoWithNetLayerDetails topo = MakeThreeLevelClosTopo(8);
    OpParam param = MakeClosParam((64ULL * 1024 * 1024) / 8 + 1, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdrAlgo(&topo, param, {}, algName);

    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

// ---------- 守护点 5: ReduceScatter SelectNdaAlgo ----------
TEST(ReduceScatterNdaPipelineGuardTest, SpecialInputsFallBackToSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    HcclCMDType opType = HcclCMDType::HCCL_CMD_REDUCE_SCATTER;
    OpParam int64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam uint64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_UINT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam fp64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam prodParam = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string int64Alg;
    SelectorStatus int64Ret = selectorBase.SelectNdaAlgo(&topo, int64Param, {}, int64Alg);
    std::string uint64Alg;
    SelectorStatus uint64Ret = selectorBase.SelectNdaAlgo(&topo, uint64Param, {}, uint64Alg);
    std::string fp64Alg;
    SelectorStatus fp64Ret = selectorBase.SelectNdaAlgo(&topo, fp64Param, {}, fp64Alg);
    std::string prodAlg;
    SelectorStatus prodRet = selectorBase.SelectNdaAlgo(&topo, prodParam, {}, prodAlg);

    // then
    EXPECT_EQ(int64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(int64Alg, "DpuReduceScatterSequenceMeshNHRNDA");
    EXPECT_EQ(uint64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(uint64Alg, "DpuReduceScatterSequenceMeshNHRNDA");
    EXPECT_EQ(fp64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(fp64Alg, "DpuReduceScatterSequenceMeshNHRNDA");
    EXPECT_EQ(prodRet, SelectorStatus::MATCH);
    EXPECT_EQ(prodAlg, "DpuReduceScatterSequenceMeshNHRNDA");
}

TEST(ReduceScatterNdaPipelineGuardTest, NonSpecialInputSelectsPipelineAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER);
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterPipeLineMeshNHRNHRNDA");
}

TEST(ReduceScatterNdaPipelineGuardTest, PcieMixTopoSkipsNdaSelection)
{
    // given: MESH_1D_CLOS 且 level0PcieMix，NDA 算法前置条件均拒绝 pcieMix
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    topo.level0PcieMix = true;
    ReduceScatterAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when / then: 普通入参与特殊入参都应回退 NDR 选路
    std::string normalAlg;
    OpParam normalParam = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER);
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, normalParam, {}, normalAlg), SelectorStatus::NOT_MATCH);
    std::string specialAlg;
    OpParam specialParam = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    EXPECT_EQ(selectorBase.SelectNdaAlgo(&topo, specialParam, {}, specialAlg), SelectorStatus::NOT_MATCH);
}

// ---------- 守护点 6: Reduce SelectNdaAlgo ----------
TEST(ReduceNdaPipelineGuardTest, SpecialInputsFallBackToSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    HcclCMDType opType = HcclCMDType::HCCL_CMD_REDUCE;
    OpParam int64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam uint64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_UINT64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam fp64Param = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP64, HcclReduceOp::HCCL_REDUCE_SUM);
    OpParam prodParam = MakeSpecialInputParam(opType, HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_PROD);
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string int64Alg;
    SelectorStatus int64Ret = selectorBase.SelectNdaAlgo(&topo, int64Param, {}, int64Alg);
    std::string uint64Alg;
    SelectorStatus uint64Ret = selectorBase.SelectNdaAlgo(&topo, uint64Param, {}, uint64Alg);
    std::string fp64Alg;
    SelectorStatus fp64Ret = selectorBase.SelectNdaAlgo(&topo, fp64Param, {}, fp64Alg);
    std::string prodAlg;
    SelectorStatus prodRet = selectorBase.SelectNdaAlgo(&topo, prodParam, {}, prodAlg);

    // then
    EXPECT_EQ(int64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(int64Alg, "DpuReduceSequenceMeshNHRNDA");
    EXPECT_EQ(uint64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(uint64Alg, "DpuReduceSequenceMeshNHRNDA");
    EXPECT_EQ(fp64Ret, SelectorStatus::MATCH);
    EXPECT_EQ(fp64Alg, "DpuReduceSequenceMeshNHRNDA");
    EXPECT_EQ(prodRet, SelectorStatus::MATCH);
    EXPECT_EQ(prodAlg, "DpuReduceSequenceMeshNHRNDA");
}

// Reduce NDA pipeline 门槛随 rankSize 自适应(单 rank 数据量 / rankSize 后比较 4MB 门槛):
// 单 rank 8MB 超过固定 4MB, 但 16 rank 下 512KB 未超过门槛(等价于单 rank 64MB), 回退序列算法
TEST(ReduceNdaPipelineGuardTest, ScaledDataSizeBelowThresholdSelectsSequenceAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE);
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceSequenceMeshNHRNDA");
}

TEST(ReduceNdaPipelineGuardTest, NonSpecialInputSelectsPipelineAlgo)
{
    // given
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE);
    param.DataDes.count = 64 * 1024 * 1024; // FP16 单 rank 128MB, 16 rank 下 8MB, 超过 4MB 门槛
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReducePipeLineMeshNHRNHRNDA");
}

// userRankSize 为 0 时不做缩放, dataSize 直接与固定 4MB 门槛比较
TEST(ReduceNdaPipelineGuardTest, RankSizeZeroAboveThresholdSelectsPipelineAlgo)
{
    // given: 同一份 8MB 数据在 16 rank 下回退序列算法, rankSize 为 0 时应直接超过 4MB 门槛
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    topo.userRankSize = 0;
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE);
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReducePipeLineMeshNHRNHRNDA");
}

TEST(ReduceNdaPipelineGuardTest, RankSizeZeroAtThresholdSelectsSequenceAlgo)
{
    // given: FP16 恰好 4MB, 等于门槛, 判断为严格大于, 不触发 pipeline
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    topo.userRankSize = 0;
    OpParam param = MakeNormalInputParam(HcclCMDType::HCCL_CMD_REDUCE);
    param.DataDes.count = 2 * 1024 * 1024;
    ReduceAutoSelector selector;
    AutoSelectorBase& selectorBase = selector;

    // when
    std::string algName;
    SelectorStatus ret = selectorBase.SelectNdaAlgo(&topo, param, {}, algName);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceSequenceMeshNHRNDA");
}

// ---------- hostDPUOnly 路径: 选路结果直接生效, 不经 costTable 属性过滤 ----------
TEST(AutoSelectorHostDpuOnlyTest, ReduceScatterSpecialInputSelectsSupportedSequenceAlgo)
{
    // given
    hccl_ut::SetHostDpuOnly(true);
    TopoInfoWithNetLayerDetails topo = MakeTwoLevelMeshClosNoPcieTopo();
    OpParam param = MakeSpecialInputParam(
        HcclCMDType::HCCL_CMD_REDUCE_SCATTER, HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    ReduceScatterAutoSelector selector;
    std::string algName;

    // when
    SelectorStatus ret = selector.Select(param, &topo, algName);
    hccl_ut::SetHostDpuOnly(false);

    // then
    EXPECT_EQ(ret, SelectorStatus::MATCH);
    EXPECT_EQ(algName, "DpuReduceScatterSequenceMeshMesh");
}

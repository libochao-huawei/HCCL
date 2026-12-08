/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "testcase_common.h"
#include "selected_algo_log_stub.h"
#include "hostdpu_inline_reduce_st_common.h"

using namespace HcclSim;
using namespace ops_hccl;
using namespace hostdpu_st;

// CLOS拓扑ReduceScatter ST用例常量
constexpr u64 CLOS_SMALL_DATA_COUNT = 256;
constexpr u64 CLOS_MID_DATA_COUNT = 1024;
constexpr u64 CLOS_LARGE_DATA_COUNT = 1024 * 1024; // 1M, 触发多loop
// 32MB / 4B(FP32) = 8M count, 超过 AR_DPU_CLOS_SMALL_DATA_SIZE 门限，覆盖 NHR+Mesh 大数据路径
constexpr u64 CLOS_NHR_DATA_COUNT = 8 * 1024 * 1024; // 8M, 触发NHR路径

class ST_REDUCE_SCATTER_CLOS_TEST : public ::testing::Test {
protected:
    void SetUp() override
    {
        ResetAlgEnvConfigInitState();
        ResetSelectedAlgoLog();
        // CLOS 3层物理拓扑: L0=server内CLOS(UB_CTP), L1=pod内CLOS(UBC_CTP), L2=超节点间RoCE DPU
        setenv("ENABLE_CLOS_L0_L2", "1", 1);
        // L0/L1报DEVICE端点, L2报HOST端点
        setenv("ENABLE_HOSTDPU_L2_ONLY", "1", 1);
    }
    void TearDown() override
    {
        unsetenv("ENABLE_HOSTDPU_FOR_LLT");
        unsetenv("HCCL_OP_EXPANSION_MODE");
        unsetenv("HCCL_ENABLE_OPEN_AICPU");
        unsetenv("HCCL_INDEPENDENT_OP");
        unsetenv("HCCL_ALGO");
        unsetenv("ENABLE_CLOS_L0_L2");
        unsetenv("ENABLE_HOSTDPU_L2_ONLY");
        unsetenv("HCCL_DPU_SEQUENCE_ALGO");
    }
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

void RunReduceScatterClosCase(
    const TopoMeta& topoMeta, const u64 recvCount, const HcclDataType dataType, const HcclReduceOp reduceOp)
{
    u32 rankSize = CalRankSize(topoMeta);
    const u32 dataTypeSize = ::DATATYPE_SIZE_TABLE[dataType];
    RunDpuTest(
        topoMeta, rankSize, recvCount, dataType, recvCount * dataTypeSize * rankSize, recvCount * dataTypeSize,
        HcclReduceScatter, CheckReduceScatter, reduceOp);
}

// ========== NHR路径覆盖测试 (rankSize >= 16, 触发 DpuReduceScatterSequenceNHRMesh/NHRNHR) ==========

// 2超节点 × 2server × 4rank = 16 total (CLOS), FP32, SUM — 标准ST: CanUseDpuInlineReduce=false → NHRMesh
TEST_F(ST_REDUCE_SCATTER_CLOS_TEST, st_reduce_scatter_clos_2x2x4_fp32_sum_256_nhrmesh)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunReduceScatterClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    ExpectAlgoHit("NHRMesh");
}

// 4超节点 × 1server × 4rank = 16 total (CLOS), FP32, SUM — 标准ST: CanUseDpuInlineReduce=false → NHRMesh
TEST_F(ST_REDUCE_SCATTER_CLOS_TEST, st_reduce_scatter_clos_4x1x4_fp32_sum_256_nhrmesh)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunReduceScatterClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    ExpectAlgoHit("NHRMesh");
}

// 2超节点 × 2server × 4rank = 16 total (CLOS), FP32, SUM — inline reduce使能: CanUseDpuInlineReduce=true → NHRNHR
TEST_F(ST_REDUCE_SCATTER_CLOS_TEST, st_reduce_scatter_clos_2x2x4_fp32_sum_256_nhrnhr)
{
    FlowCase test;
    test.topology = {{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    test.count = CLOS_SMALL_DATA_COUNT;
    test.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    test.reduceOp = HcclReduceOp::HCCL_REDUCE_SUM;
    test.legacy = true;
    test.capability = true;
    ResetSelectedAlgoLog();
    RunCollective(HcclCMDType::HCCL_CMD_REDUCE_SCATTER, test);
    ExpectAlgoHit("NHRNHR");
}

// 4超节点 × 1server × 4rank = 16 total (CLOS), FP32, SUM — inline reduce使能: CanUseDpuInlineReduce=true → NHRNHR
TEST_F(ST_REDUCE_SCATTER_CLOS_TEST, st_reduce_scatter_clos_4x1x4_fp32_sum_256_nhrnhr)
{
    FlowCase test;
    test.topology = {{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    test.count = CLOS_SMALL_DATA_COUNT;
    test.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    test.reduceOp = HcclReduceOp::HCCL_REDUCE_SUM;
    test.legacy = true;
    test.capability = true;
    ResetSelectedAlgoLog();
    RunCollective(HcclCMDType::HCCL_CMD_REDUCE_SCATTER, test);
    ExpectAlgoHit("NHRNHR");
}

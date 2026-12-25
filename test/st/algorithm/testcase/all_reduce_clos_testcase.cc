/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

// CLOS拓扑AllReduce ST用例常量
constexpr u64 CLOS_SMALL_DATA_COUNT = 256;
constexpr u64 CLOS_MID_DATA_COUNT = 1024;
constexpr u64 CLOS_LARGE_DATA_COUNT = 1024 * 1024; // 1M, 触发多loop
// 32MB / 4B(FP32) = 8M count, 超过 AR_DPU_CLOS_SMALL_DATA_SIZE 门限，覆盖 NHR+Mesh 大数据路径
constexpr u64 CLOS_NHR_DATA_COUNT = 8 * 1024 * 1024; // 8M, 触发NHR路径

class ST_ALL_REDUCE_CLOS_TEST : public ::testing::Test {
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

void RunAllReduceClosCase(
    const TopoMeta& topoMeta, const u64 dataCount, const HcclDataType dataType, const HcclReduceOp reduceOp)
{
    u32 rankSize = CalRankSize(topoMeta);
    const u32 dataTypeSize = ::DATATYPE_SIZE_TABLE[dataType];
    RunDpuTest(
        topoMeta, rankSize, dataCount, dataType, dataCount * dataTypeSize, dataCount * dataTypeSize, HcclAllReduce,
        CheckAllReduce, reduceOp);
}

// ========== 基础正确性测试 (P0) ==========

// 2超节点 × 2server × 4rank = 16 total (CLOS), FP32, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp32_sum_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// 2超节点 × 1server × 4rank = 8 total (CLOS), FP32, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x1x4_fp32_sum_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// ========== 不同数据类型 + reduceOp 组合测试 ==========

// INT8, MAX
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_int8_max_512)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_MID_DATA_COUNT / 2, HcclDataType::HCCL_DATA_TYPE_INT8, HcclReduceOp::HCCL_REDUCE_MAX);
}

// INT32, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_int32_sum_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_INT32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// FP16, MIN
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp16_min_1024)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_MID_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP16, HcclReduceOp::HCCL_REDUCE_MIN);
}

// BFP16, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_bfp16_sum_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_BFP16, HcclReduceOp::HCCL_REDUCE_SUM);
}

// ========== 边界数据量测试 ==========
// NHR ReduceScatter 要求 dataCount 可被 rankSize 整除，2x2x4 拓扑 rankSize=16

// 最小可均分数据量: count=16 (每rank 1个元素)
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp32_sum_count16)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(topoMeta, 16, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// 对齐边界-16: count=240 (256-16, 每rank 15个元素)
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_int32_sum_count240)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT - 16, HcclDataType::HCCL_DATA_TYPE_INT32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// 对齐边界+16: count=272 (256+16, 每rank 17个元素)
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_int32_sum_count272)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT + 16, HcclDataType::HCCL_DATA_TYPE_INT32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// ========== 大数据量测试 (多loop) ==========

// 1M count, FP32, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp32_sum_1m)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_LARGE_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// 4M count, INT8, MAX
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_int8_max_4m)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(topoMeta, 4 * 1024 * 1024, HcclDataType::HCCL_DATA_TYPE_INT8, HcclReduceOp::HCCL_REDUCE_MAX);
}

// ========== 不同拓扑规模测试 ==========

// 4超节点 × 1server × 4rank = 16 total (CLOS), FP32, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_4x1x4_fp32_sum_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// ========== 大数据量 + 大拓扑组合测试 ==========

// 4超节点 × 1server × 4rank, 大数据量1M, FP32, SUM
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_4x1x4_fp32_sum_1m)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_LARGE_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
}

// ========== NHR路径覆盖测试 (dataSize >= 32MB, 触发 DpuAllReduceSequenceNHRMesh/NHRNHR) ==========

// 2超节点 × 2server × 4rank = 16 total (CLOS), 8M FP32 (32MB), SUM — 标准ST: CanUseDpuInlineReduce=false → NHRMesh
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp32_sum_8m_nhrmesh)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_NHR_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    ExpectAlgoHit("NHRMesh");
}

// 4超节点 × 1server × 4rank = 16 total (CLOS), 8M FP32 (32MB), SUM — 标准ST: CanUseDpuInlineReduce=false → NHRMesh
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_4x1x4_fp32_sum_8m_nhrmesh)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_NHR_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_SUM);
    ExpectAlgoHit("NHRMesh");
}

// 2超节点 × 2server × 4rank = 16 total (CLOS), 8M FP32 (32MB), SUM — inline reduce使能: CanUseDpuInlineReduce=true →
// NHRNHR
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp32_sum_8m_nhrnhr)
{
    FlowCase test;
    test.topology = {{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    test.count = CLOS_NHR_DATA_COUNT;
    test.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    test.reduceOp = HcclReduceOp::HCCL_REDUCE_SUM;
    test.legacy = true;
    test.capability = true;
    ResetSelectedAlgoLog();
    RunCollective(HcclCMDType::HCCL_CMD_ALLREDUCE, test);
    ExpectAlgoHit("NHRNHR");
}

// 4超节点 × 1server × 4rank = 16 total (CLOS), 8M FP32 (32MB), SUM — inline reduce使能: CanUseDpuInlineReduce=true →
// NHRNHR
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_4x1x4_fp32_sum_8m_nhrnhr)
{
    FlowCase test;
    test.topology = {{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    test.count = CLOS_NHR_DATA_COUNT;
    test.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    test.reduceOp = HcclReduceOp::HCCL_REDUCE_SUM;
    test.legacy = true;
    test.capability = true;
    ResetSelectedAlgoLog();
    RunCollective(HcclCMDType::HCCL_CMD_ALLREDUCE, test);
    ExpectAlgoHit("NHRNHR");
}

// ========== 64bit/PROD 拦截回归测试 (PR#5070 评审) ==========
// NHRMesh/NHRNHR/NHRNHRNDA 对 64bit 数据类型(INT64/UINT64/FP64)与 PROD 均不支持，
// costmodel 过滤 NHRMesh 后回退 DpuAllReduceSequenceMeshMesh（支持 CLOS/3 层、isHostDpuOnly=true、
// 不限制 64bit/PROD）。若 isSupportProd/unsupportedDataTypes 被误删，NHRMesh 会被重新选中，
// 以下用例因 NHRMesh 被命中而断言失败。

// INT64 + SUM: unsupportedDataTypes 拦截 NHRMesh，回退 MeshMesh
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_int64_sum_8m_nhrmesh_blocked)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_NHR_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_INT64, HcclReduceOp::HCCL_REDUCE_SUM);
    ExpectAlgoHitExact("DpuAllReduceSequenceMeshMesh");
    ExpectAlgoNotHit("NHRMesh");
}

// FP32 + PROD: isSupportProd 拦截 NHRMesh，回退 MeshMesh
TEST_F(ST_ALL_REDUCE_CLOS_TEST, st_all_reduce_clos_2x2x4_fp32_prod_8m_nhrmesh_blocked)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllReduceClosCase(
        topoMeta, CLOS_NHR_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32, HcclReduceOp::HCCL_REDUCE_PROD);
    ExpectAlgoHitExact("DpuAllReduceSequenceMeshMesh");
    ExpectAlgoNotHit("NHRMesh");
}

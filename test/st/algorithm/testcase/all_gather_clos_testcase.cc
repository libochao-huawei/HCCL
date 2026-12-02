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

#include <dlfcn.h>

using namespace HcclSim;
using namespace ops_hccl;

// ST仿真不映射真实主板, 打桩aclrtGetDeviceInfo对ACL_DEV_ATTR_MAINBOARD_ID返回0(非NDA/非Dayu),
// 使CheckNdaMainboardSupported判定isSupported=false; 其余attr透传hccl-model-proxy桩
extern "C" aclError aclrtGetDeviceInfo(uint32_t deviceId, aclrtDevAttr attr, int64_t* value)
{
    if (attr == ACL_DEV_ATTR_MAINBOARD_ID) {
        if (value != nullptr) {
            *value = 0;
        }
        return ACL_SUCCESS;
    }
    static auto next = reinterpret_cast<decltype(&aclrtGetDeviceInfo)>(dlsym(RTLD_NEXT, "aclrtGetDeviceInfo"));
    return next == nullptr ? ACL_ERROR_INVALID_PARAM : next(deviceId, attr, value);
}

// CLOS拓扑AllGather ST用例常量
constexpr u64 CLOS_SMALL_DATA_COUNT = 256;
constexpr u64 CLOS_MID_DATA_COUNT = 1024;
constexpr u64 CLOS_LARGE_DATA_COUNT = 1024 * 1024; // 1M, 触发多loop

HcclResult RunHcclAllGather(
    void* sendBuf, void* recvBuf, uint64_t count, HcclDataType dataType, HcclReduceOp op, HcclComm comm,
    aclrtStream stream)
{
    (void)op;
    return HcclAllGather(sendBuf, recvBuf, count, dataType, comm, stream);
}

HcclResult RunCheckAllGather(
    HcclSim::AllRankTaskQueues& taskQueues, u32 rankSize, HcclDataType dataType, u64 dataCount, HcclReduceOp reduceType)
{
    (void)reduceType;
    return CheckAllGather(taskQueues, rankSize, dataType, dataCount);
}

class ST_ALL_GATHER_CLOS_TEST : public ::testing::Test {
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
    }
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

void RunAllGatherClosCase(const TopoMeta& topoMeta, const u64 dataCount, const HcclDataType dataType)
{
    u32 rankSize = CalRankSize(topoMeta);
    const u32 dataTypeSize = DATATYPE_SIZE_TABLE[dataType];
    RunDpuTest(
        topoMeta, rankSize, dataCount, dataType, dataCount * dataTypeSize, dataCount * dataTypeSize * rankSize,
        RunHcclAllGather, RunCheckAllGather, HcclReduceOp::HCCL_REDUCE_RESERVED);
}

// ========== 基础正确性测试 (P0) ==========

// 2超节点 × 2server × 4rank = 16 total (CLOS), FP32
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_fp32_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("MeshNHR");
}

// 2超节点 × 1server × 4rank = 8 total (CLOS), FP32
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x1x4_fp32_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("MeshNHR");
}

// ========== 不同数据类型测试 ==========

// INT8
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_int8_512)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_MID_DATA_COUNT / 2, HcclDataType::HCCL_DATA_TYPE_INT8);
    ExpectAlgoHit("MeshNHR");
}

// INT32
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_int32_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("MeshNHR");
}

// FP16
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_fp16_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP16);
    ExpectAlgoHit("MeshNHR");
}

// BFP16
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_bfp16_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_BFP16);
    ExpectAlgoHit("MeshNHR");
}

// ========== 边界数据量测试 ==========

// 最小数据量: count=1
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_fp32_count1)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, 1, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("MeshNHR");
}

// 对齐边界-1: count=255 (256-1)
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_int32_count255)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT - 1, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("MeshNHR");
}

// 对齐边界+1: count=257 (256+1)
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_int32_count257)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT + 1, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("MeshNHR");
}

// 大数据量触发多loop: 1M count, FP32
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_2x2x4_fp32_1m)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}, {{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_LARGE_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("MeshNHR");
}

// ========== 不同拓扑规模测试 ==========

// 4超节点 × 1server × 4rank = 16 total (CLOS)
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_4x1x4_fp32_256)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("MeshNHR");
}

// ========== 大数据量 + 大拓扑组合测试 ==========

// 4超节点 × 1server × 4rank, 大数据量1M, FP32
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_4x1x4_fp32_1m)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}, {{0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_LARGE_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("MeshNHR");
}

// ========== NHR路径覆盖测试 (rankSize >= 64, 触发 DpuAllGatherSequenceNHRNHR) ==========

// 4超节点 × 4server × 4rank = 64 total (CLOS), FP32 — 覆盖大 rank NHR+NHR 路径
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_4x4x4_fp32_256)
{
    TopoMeta topoMeta{
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_SMALL_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("NHRNHR");
}

// 4超节点 × 4server × 4rank = 64 total (CLOS), 大数据量1M, FP32 — 覆盖大 rank NHR+NHR 路径
TEST_F(ST_ALL_GATHER_CLOS_TEST, st_all_gather_clos_4x4x4_fp32_1m)
{
    TopoMeta topoMeta{
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}},
        {{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunAllGatherClosCase(topoMeta, CLOS_LARGE_DATA_COUNT, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("NHRNHR");
}

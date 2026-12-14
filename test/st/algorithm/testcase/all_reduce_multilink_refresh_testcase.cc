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
#include <array>
#include <gtest/gtest.h>
#include "op_common.h"
#include "topo_helper.h"

namespace {
using namespace ops_hccl;
constexpr char MULTILINK[] = "AicpuAllReduceSoleNHRMultiLink";
constexpr size_t SIZE = 64;
std::array<char, 3 * SIZE> arena;
int hcommVersion = 0;
unsigned probes = 0;
int32_t currentDevice = 0;
aclError getDeviceResult = ACL_SUCCESS;
int64_t boardId = 0x48;
unsigned boardQueries = 0;
HcclDevType deviceType = HcclDevType::DEV_TYPE_950; // HcclGetDeviceType 桩的返回值，仅 960 单级 CLOS 通道的用例改为 960
class MultiLinkRefresh : public testing::Test {
protected:
    void SetUp() override
    {
        hcommVersion = CANN_VERSION(9, 1, 0);
        probes = 0;
        currentDevice = 0;
        getDeviceResult = ACL_SUCCESS;
        boardId = 0x48;
        boardQueries = 0;
        deviceType = HcclDevType::DEV_TYPE_950;
        topo.level0Topo = Level0Shape::CLOS;
        SetClosTopoLevels(1);
        param.opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
        param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
        // 两级纯 CLOS 通道按算子入口落好的机型放行，默认按 950 构造；960 通道用例同步改 param.deviceType
        param.deviceType = HcclDevType::DEV_TYPE_950;
        param.opMode = OpMode::OPBASE;
        param.DataDes.dataType = HCCL_DATA_TYPE_FP32;
        param.reduceType = HCCL_REDUCE_SUM;
        std::copy_n(MULTILINK, sizeof(MULTILINK), param.algName);
        param.hcclComm = arena.data();
        param.inputPtr = arena.data() + SIZE;
        param.outputPtr = arena.data() + 2 * SIZE;
        param.inputSize = SIZE;
        param.outputSize = SIZE;
    }

    void SetClosTopoLevels(u32 levelNum) { ut_stub::SetClosTopoLevels(topo, levelNum); }

    void Preprobe()
    {
        CheckAndSetSymmetricMemory(param);
        ASSERT_TRUE(param.supportSymmetricMemory);
        ASSERT_EQ(probes, 2U);
    }

    void ExpectFlag(bool expected)
    {
        ASSERT_EQ(RefreshSymmetricMemory(param, &topo), HCCL_SUCCESS);
        EXPECT_EQ(param.supportSymmetricMemory, expected);
    }

    TopoInfoWithNetLayerDetails topo{};
    OpParam param{};
};
} // namespace

extern "C" HcclResult GetHcommVersion(int32_t* version)
{
    if (version != nullptr) {
        *version = hcommVersion;
    }
    return HCCL_SUCCESS;
}
extern "C" aclError aclrtGetDevice(int32_t* device)
{
    if (getDeviceResult == ACL_SUCCESS) {
        *device = currentDevice;
    }
    return getDeviceResult;
}
extern "C" aclError aclrtGetDeviceInfo(uint32_t device, aclrtDevAttr attr, int64_t* id)
{
    if (attr != ACL_DEV_ATTR_MAINBOARD_ID) {
        return ACL_ERROR_INVALID_PARAM;
    }
    ++boardQueries;
    *id = boardId;
    return ACL_SUCCESS;
}

// auto_selector_base.cc 的 IsDevType960 经此获取设备类型。代理库中的同名桩依赖 SimWorld，而本目标不初始化
// 仿真世界，故在本可执行文件内覆盖：默认 950，仅 960 单级 CLOS 通道的用例改为 960
extern "C" HcclResult HcclGetDeviceType(HcclDevType& devType)
{
    devType = deviceType;
    return HCCL_SUCCESS;
}

extern "C" HcclResult
HcclCommSymWinGet(HcclComm comm, void* ptr, size_t size, HcclCommSymWindow* window, size_t* offset)
{
    ++probes;
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    const auto base = reinterpret_cast<uintptr_t>(arena.data());
    if (comm != arena.data() || addr < base || addr - base > arena.size() || size > arena.size() - (addr - base)) {
        return HCCL_E_NOT_FOUND;
    }
    *window = arena.data();
    *offset = addr - base;
    return HCCL_SUCCESS;
}

TEST_F(MultiLinkRefresh, FinalMultiLinkAllowsUpToTwoLogicalLevels)
{
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    SetClosTopoLevels(2);
    ExpectFlag(true);
    SetClosTopoLevels(3);
    ExpectFlag(false);
    SetClosTopoLevels(1);
    ExpectFlag(true);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, UnsupportedExecutionClearsPreprobedFlag)
{
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    const auto valid = param;
    for (auto engine : {CommEngine::COMM_ENGINE_CCU, CommEngine::COMM_ENGINE_AIV}) {
        SCOPED_TRACE(static_cast<int>(engine));
        param = valid;
        param.engine = engine;
        ExpectFlag(false);
    }
    param = valid;
    param.opMode = OpMode::OFFLOAD;
    ExpectFlag(false);
    param = valid;
    hcommVersion = CANN_VERSION(9, 0, 0);
    ExpectFlag(false);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, FinalAlgorithmMustRemainEligibleAfterWindowProbe)
{
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    ExpectFlag(true);
    constexpr char strictAlgorithm[] = "AicpuAllReduceStrictOrderedMesh";
    std::copy_n(strictAlgorithm, sizeof(strictAlgorithm), param.algName);
    ExpectFlag(false);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, NotAffectedByDeviceQueryState)
{
    // 刷新链路只按设备类型与组网放行：device 查询失败或当前 device 非 0 都不影响结果，
    // 且全程不产生主板查询（boardQueries 保持 0）
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    getDeviceResult = ACL_ERROR_INVALID_PARAM;
    ExpectFlag(true);
    getDeviceResult = ACL_SUCCESS;
    currentDevice = 3;
    ExpectFlag(true);
    EXPECT_EQ(boardQueries, 0U);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, AllGatherMultiLinkAllowedByTwoLevelClos)
{
    // AllGather 在两级纯 CLOS 白名单内：单级纯 CLOS 组网下放行
    param.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    constexpr char allGatherAlgorithm[] = "AicpuAllGatherSoleNHRMultiLink";
    std::copy_n(allGatherAlgorithm, sizeof(allGatherAlgorithm), param.algName);
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    ExpectFlag(true);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, ServerMeshRejectsPcieAfterWindowProbe)
{
    // MultiLink NHR 仅注册在 L0=CLOS（topoPrecondCheck 要求 level0Topo==CLOS，MESH_1D 组网选不到），
    // 故 server mesh 分支改用可被 MESH_1D 选中的单层 Mesh 算法验证 PCIe 门禁
    constexpr char meshAlgorithm[] = "AicpuAllReduceSoleMeshChunkTwoShot";
    std::copy_n(meshAlgorithm, sizeof(meshAlgorithm), param.algName);
    topo.level0Topo = Level0Shape::MESH_1D;
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    topo.level0PcieMix = false;
    ExpectFlag(true);
    topo.level0PcieMix = true;
    ExpectFlag(false);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, TwoLevelClosRejectsPcieMixAfterWindowProbe)
{
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    topo.level0PcieMix = true;
    ExpectFlag(false);
    topo.level0PcieMix = false;
    ExpectFlag(true);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, IneligibleReductionClearsPreprobedFlagEvenWithMultiLinkName)
{
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    const auto valid = param;
    for (auto type : {HCCL_DATA_TYPE_INT64, HCCL_DATA_TYPE_UINT64, HCCL_DATA_TYPE_FP64}) {
        SCOPED_TRACE(static_cast<int>(type));
        param = valid;
        param.DataDes.dataType = type;
        ExpectFlag(false);
    }
    param = valid;
    param.reduceType = HCCL_REDUCE_PROD;
    ExpectFlag(false);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, UncheckedFinalAicpuEngineProbesBothOperands)
{
    param.engine = CommEngine::COMM_ENGINE_CCU;
    ExpectFlag(false);
    EXPECT_EQ(probes, 0U);
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    ExpectFlag(true);
    EXPECT_EQ(probes, 2U);
    EXPECT_EQ(param.inputOffset, SIZE);
    EXPECT_EQ(param.outputOffset, 2 * SIZE);
}

TEST_F(MultiLinkRefresh, AicpuTsOverlapAllowedByUpstreamInplacePolicy)
{
    // 主干 !4159 起 inplace 公共门禁只约束 AIV；AICPU_TS 的重叠输入/输出由算法自行处理
    const auto initial = param;
    for (auto offset : {SIZE - 4, SIZE, SIZE + 4}) {
        SCOPED_TRACE(offset);
        probes = 0;
        param = initial;
        param.outputPtr = arena.data() + offset;
        ExpectFlag(true);
        EXPECT_EQ(probes, 2U);
        param.symMemChecked = true;
        param.inputSymWindow = param.outputSymWindow = arena.data();
        param.supportSymmetricMemory = true;
        ExpectFlag(true);
        EXPECT_EQ(probes, 2U);
    }
}

// Hold the final algorithm fixed. This tests the two-level CLOS branch independently of selector reachability.
TEST_F(MultiLinkRefresh, TwoLevelClosEligibilityRequiresEveryLevelClos)
{
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    topo.level0Topo = Level0Shape::MESH_1D_CLOS;
    topo.topoInstDetailsOfLayer[0].topoInstNum = 2;
    topo.topoInstDetailsOfLayer[0].rankNumForTopoType[CommTopo::COMM_TOPO_1DMESH] = {1};
    ExpectFlag(false);
    EXPECT_EQ(probes, 2U);
}

TEST_F(MultiLinkRefresh, ClosOn960IgnoresMainboardAndLevelLimit)
{
    // 960 设备的 CLOS 由拓扑通道放行，且不限制拓扑级数；
    // MultiLink 超过两级不在确定性白名单内；非 960 设备由两级纯 CLOS 通道放行，但同样受两级限制
    boardId = 0x44;
    deviceType = HcclDevType::DEV_TYPE_960;
    param.deviceType = HcclDevType::DEV_TYPE_960;
    ASSERT_NO_FATAL_FAILURE(Preprobe());
    ExpectFlag(true);
    SetClosTopoLevels(2);
    ExpectFlag(true);
    SetClosTopoLevels(3);
    ExpectFlag(false);
    SetClosTopoLevels(1);
    deviceType = HcclDevType::DEV_TYPE_950;
    param.deviceType = HcclDevType::DEV_TYPE_950;
    ExpectFlag(true);
    EXPECT_EQ(probes, 2U);
}

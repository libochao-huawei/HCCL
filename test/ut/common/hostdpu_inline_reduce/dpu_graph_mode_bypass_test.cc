/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * hostDPU 图模式远端内存旁路的 executor 级 UT：直编 AllGather 二级序列 executor 与 AllGatherV sole executor，
 * 各级模板以录制桩替代。
 * 框内桩对齐 InsTempAllGatherMesh1D 的 CCL 暂存口径：图模式直访对端 output 时不预留暂存，单算子按 rank 预留。
 * 1. hostDPU 图模式：框内不直访对端内存，且按单算子口径构建与运行（预留 CCL 暂存，分轮数与 OPBASE 一致）
 * 2. 非 hostDPU 图模式：框内保持直访对端内存，不预留 CCL 暂存
 * 3. ccl 容不下按单算子口径预留的暂存时，单轮数据量为 0，须报错返回且不下发搬运
 * 4. AllGatherV sole executor：hostDPU 图模式下不直访；非 hostDPU 图模式与对称内存保持直访
 */
#include <gtest/gtest.h>

#include <cstddef>
#include <map>
#include <vector>

#include "alg_attrs_registry.h"
#include "coll_alg_v2_exec_registry.h"

#undef REGISTER_EXECUTOR_BY_TWO_TEMPS
#define REGISTER_EXECUTOR_BY_TWO_TEMPS(type, name, insCollAlgBase, AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1)
#undef REGISTER_ALG_ATTRS
#define REGISTER_ALG_ATTRS(algoName, ...)

#include "ins_v2_all_gather_sequence_executor.cc"

#undef REGISTER_EXEC_V2
#define REGISTER_EXEC_V2(type, name, insCollAlgBase, AlgTopoMatch, InsAlgTemplate)
#include "ins_v2_all_gather_v_sole_executor.cc"

// 本目标未链接 hccl_sym_win_dl.cc：executor 虚表经 InsCollAlgBase::RestoreChannelMap 引用
// FillChannelSymWinPeerAddrs，其内部调用本接口，须提供定义满足链接；本用例不走对称窗口路径。
HcclResult GetSymWinRemoteMem(HcclCommSymWindow, size_t, uint32_t, void**)
{
    ADD_FAILURE() << "unexpected symmetric window remote memory lookup";
    return HCCL_E_NOT_SUPPORT;
}

namespace graph_bypass_ut {
using namespace ops_hccl;

constexpr u32 LEVEL_RANK_SIZE = 2;
constexpr u64 CCL_BYTES = 1ULL << 20;
// 单轮处理量 = CCL / 暂存倍率；FP32 每元素 4 字节
constexpr u64 RELAY_LOOP_COUNT = CCL_BYTES / (LEVEL_RANK_SIZE * LEVEL_RANK_SIZE) / sizeof(float);
constexpr u64 DIRECT_LOOP_COUNT = CCL_BYTES / LEVEL_RANK_SIZE / sizeof(float);
constexpr u64 TAIL_COUNT = 256;
// 8B 按中转倍率 4 分块后仅剩 2B，按直访倍率 2 分块后恰好容纳一个 FP32 元素。
constexpr u64 CCL_TOO_SMALL_BYTES = LEVEL_RANK_SIZE * sizeof(float);
constexpr u32 AGV_RANK_SIZE = 1;
// AGV executor 以柔性数组方式从 param.varData 读取 counts 与 displs
constexpr u32 AGV_VAR_DATA_FIELD_NUM = 2;

struct UnusedTopoMatch {
    HcclResult MatchTopo(TopoInfoWithNetLayerDetails*, AlgHierarchyInfoForAllLevel&, const AlgAttrs&)
    {
        return HCCL_E_NOT_SUPPORT;
    }
};

// 录制模板桩：仅实现 executor 编排链消费的接口；Id 仅用于区分各阶段桩的录制容器
template <bool IsIntra, int Id>
class RecordingTemplate {
public:
    RecordingTemplate(const OpParam& param, u32, const std::vector<std::vector<u32>>&) : opMode_(param.opMode)
    {
        ctorModes.push_back(param.opMode);
    }

    static std::vector<CostModelParam> CalcCostCoeff(CalcCostCoeffParam) { return {}; }

    HcclResult CalcRes(HcclComm, const OpParam&, const TopoInfoWithNetLayerDetails*, AlgResourceRequest&)
    {
        return HCCL_SUCCESS;
    }

    HcclResult SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>&) { return HCCL_SUCCESS; }

    // 与二级序列 executor 用到的框内模板 InsTempAllGatherMesh1D（非并发实例，isConcurrent_ 为 false）的暂存口径一致：
    // 图模式直访对端 output 时不预留暂存，单算子按 rank 预留；该口径本身由 all_gather_mesh_1d_detour_test
    // 以真实模板锁定（含并发变体分支）
    u64 CalcScratchMultiple(BufferType, BufferType) const
    {
        return IsIntra && opMode_ != OpMode::OPBASE ? 0 : LEVEL_RANK_SIZE;
    }

    HcclResult KernelRun(const OpParam& param, const TemplateDataParams& data, TemplateResource&)
    {
        runModes.push_back(param.opMode);
        rounds.push_back(data);
        return HCCL_SUCCESS;
    }

    static inline std::vector<OpMode> ctorModes;
    static inline std::vector<OpMode> runModes;
    static inline std::vector<TemplateDataParams> rounds;
    OpMode opMode_;
};

using IntraTemplate = RecordingTemplate<true, 0>;
using InterTemplate = RecordingTemplate<false, 1>;
using AgvTemplate = RecordingTemplate<false, 2>;

class AllGatherSequenceGraphBypassTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        IntraTemplate::ctorModes.clear();
        IntraTemplate::runModes.clear();
        IntraTemplate::rounds.clear();
        InterTemplate::ctorModes.clear();
        InterTemplate::runModes.clear();
        InterTemplate::rounds.clear();
        param_.DataDes.dataType = HCCL_DATA_TYPE_FP32;
        // 首轮满载、尾轮收尾，分轮数差异可区分暂存口径
        param_.DataDes.count = RELAY_LOOP_COUNT + TAIL_COUNT;
        context_.topoInfo.userRank = 0;
        context_.topoInfo.userRankSize = LEVEL_RANK_SIZE * LEVEL_RANK_SIZE;
        context_.topoInfo.level0Topo = Level0Shape::MESH_1D;
        // 二级拓扑：框内 {0,1}/{2,3}，框间 {0,2}/{1,3}
        context_.algHierarchyInfo.infos = {{{0, 1}, {2, 3}}, {{0, 2}, {1, 3}}};
        context_.channels.resize(context_.algHierarchyInfo.infos.size());
        context_.cclMem.size = CCL_BYTES;
    }

    HcclResult Run()
    {
        InsV2AllGatherSequenceExecutor<UnusedTopoMatch, IntraTemplate, InterTemplate> executor;
        return executor.Orchestrate(param_, context_);
    }

    OpParam param_{};
    AlgResourceCtxSerializable context_{};
};
} // namespace graph_bypass_ut

using namespace graph_bypass_ut;

TEST_F(AllGatherSequenceGraphBypassTest, HostDpuGraphModeRelaysThroughCclWithScratchReserved)
{
    // hostDPU组网 + 图模式：旁路对端内存直访，框内回退 ccl 中转并按单算子口径预留暂存
    context_.topoInfo.hostDpuOnly = true;
    param_.opMode = OpMode::OFFLOAD;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(IntraTemplate::ctorModes.size(), 1u);
    EXPECT_EQ(IntraTemplate::ctorModes[0], OpMode::OPBASE);
    for (auto mode : IntraTemplate::runModes) {
        EXPECT_EQ(mode, OpMode::OPBASE); // 框内 KernelRun 入参与构造同口径
    }
    ASSERT_EQ(IntraTemplate::rounds.size(), 2u);
    for (const auto& round : IntraTemplate::rounds) {
        EXPECT_FALSE(round.enableRemoteMemAccess);
    }
    EXPECT_EQ(IntraTemplate::rounds[0].count, RELAY_LOOP_COUNT);
    EXPECT_EQ(IntraTemplate::rounds[1].count, TAIL_COUNT);
    ASSERT_EQ(InterTemplate::rounds.size(), 2u);
    // 框间模板不走直访，旁路不影响其口径，仍以原始图模式构建与运行
    ASSERT_EQ(InterTemplate::ctorModes.size(), 1u);
    EXPECT_EQ(InterTemplate::ctorModes[0], OpMode::OFFLOAD);
    for (auto mode : InterTemplate::runModes) {
        EXPECT_EQ(mode, OpMode::OFFLOAD);
    }
}

TEST_F(AllGatherSequenceGraphBypassTest, NonHostDpuGraphModeKeepsDirectRemoteAccess)
{
    context_.topoInfo.hostDpuOnly = false;
    param_.opMode = OpMode::OFFLOAD;
    param_.DataDes.count = DIRECT_LOOP_COUNT + TAIL_COUNT;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(IntraTemplate::ctorModes.size(), 1u);
    EXPECT_EQ(IntraTemplate::ctorModes[0], OpMode::OFFLOAD);
    for (auto mode : IntraTemplate::runModes) {
        EXPECT_EQ(mode, OpMode::OFFLOAD);
    }
    ASSERT_EQ(IntraTemplate::rounds.size(), 2u); // 不预留暂存，单轮处理量按框间暂存口径
    EXPECT_TRUE(IntraTemplate::rounds[0].enableRemoteMemAccess);
    EXPECT_EQ(IntraTemplate::rounds[0].count, DIRECT_LOOP_COUNT);
    EXPECT_EQ(IntraTemplate::rounds[1].count, TAIL_COUNT);
    EXPECT_EQ(InterTemplate::rounds.size(), 2u);
}

TEST_F(AllGatherSequenceGraphBypassTest, OpbaseRelaysThroughCclWithScratchReserved)
{
    context_.topoInfo.hostDpuOnly = true;
    param_.opMode = OpMode::OPBASE;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(IntraTemplate::rounds.size(), 2u);
    EXPECT_FALSE(IntraTemplate::rounds[0].enableRemoteMemAccess);
    EXPECT_EQ(IntraTemplate::rounds[0].count, RELAY_LOOP_COUNT);
}

TEST_F(AllGatherSequenceGraphBypassTest, HostDpuGraphModeKeepsSubAlignmentScratch)
{
    // 256B 按中转倍率 4 分块后，每轮可用 64B，能处理 16 个 FP32 元素。
    context_.cclMem.size = 2 * HCCL_MIN_SLICE_ALIGN;
    context_.topoInfo.hostDpuOnly = true;
    param_.opMode = OpMode::OFFLOAD;
    param_.DataDes.count = 17;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(InterTemplate::rounds.size(), 2u);
    ASSERT_EQ(IntraTemplate::rounds.size(), 2u);
    EXPECT_EQ(InterTemplate::rounds[0].count, 16u);
    EXPECT_EQ(InterTemplate::rounds[1].count, 1u);
    EXPECT_EQ(IntraTemplate::rounds[0].count, 16u);
    EXPECT_EQ(IntraTemplate::rounds[1].count, 1u);
    EXPECT_FALSE(IntraTemplate::rounds[0].enableRemoteMemAccess);
}

TEST_F(AllGatherSequenceGraphBypassTest, HostDpuGraphModeRejectsCclTooSmallForReservedScratch)
{
    context_.cclMem.size = CCL_TOO_SMALL_BYTES;
    param_.DataDes.count = 1;
    context_.topoInfo.hostDpuOnly = true;
    param_.opMode = OpMode::OFFLOAD;
    EXPECT_EQ(Run(), HCCL_E_INTERNAL);
    EXPECT_TRUE(IntraTemplate::rounds.empty()); // 报错返回早于任何搬运下发
    EXPECT_TRUE(InterTemplate::rounds.empty());
}

TEST_F(AllGatherSequenceGraphBypassTest, NonHostDpuGraphModeAcceptsSameCclSize)
{
    context_.cclMem.size = CCL_TOO_SMALL_BYTES;
    param_.DataDes.count = 1;
    context_.topoInfo.hostDpuOnly = false;
    param_.opMode = OpMode::OFFLOAD;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(InterTemplate::rounds.size(), 1u);
    EXPECT_EQ(InterTemplate::rounds[0].count, 1u);
    ASSERT_EQ(IntraTemplate::rounds.size(), 1u);
    EXPECT_TRUE(IntraTemplate::rounds[0].enableRemoteMemAccess);
}

// varData 必须紧跟在 OpParam 对象之后，executor 才能按柔性数组方式读到 counts/displs
struct AgvParam {
    OpParam param{};
    u64 varData[AGV_VAR_DATA_FIELD_NUM * AGV_RANK_SIZE]{};
};
static_assert(offsetof(AgvParam, varData) == offsetof(OpParam, varData), "varData must directly follow OpParam");

class AllGatherVSoleGraphBypassTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        AgvTemplate::ctorModes.clear();
        AgvTemplate::runModes.clear();
        AgvTemplate::rounds.clear();
        param_.param.opType = HcclCMDType::HCCL_CMD_ALLGATHER_V;
        param_.param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
        param_.param.opMode = OpMode::OFFLOAD;
        param_.param.vDataDes.dataType = HCCL_DATA_TYPE_FP32;
        param_.param.inputSize = sizeof(float);
        param_.param.outputSize = sizeof(float);
        param_.varData[0] = 1; // counts[0]：发送 1 个元素，保证执行一轮
        param_.varData[1] = 0; // displs[0]
        context_.topoInfo.userRank = 0;
        context_.topoInfo.userRankSize = AGV_RANK_SIZE;
        context_.algHierarchyInfo.infos = {{{0}}};
        context_.channels.resize(1);
        context_.cclMem.size = CCL_BYTES;
    }

    HcclResult Run()
    {
        InsV2AllGatherVSoleExecutor<UnusedTopoMatch, AgvTemplate> executor;
        return executor.Orchestrate(param_.param, context_);
    }

    AgvParam param_{};
    AlgResourceCtxSerializable context_{};
};

TEST_F(AllGatherVSoleGraphBypassTest, HostDpuGraphModeDisablesRemoteMemAccess)
{
    context_.topoInfo.hostDpuOnly = true;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(AgvTemplate::rounds.size(), 1u);
    EXPECT_FALSE(AgvTemplate::rounds[0].enableRemoteMemAccess);
    // 模板不消费该开关且暂存倍率与 opMode 无关，故仍以原始图模式构建与运行，不切换到单算子口径
    ASSERT_EQ(AgvTemplate::ctorModes.size(), 1u);
    EXPECT_EQ(AgvTemplate::ctorModes[0], OpMode::OFFLOAD);
    for (auto mode : AgvTemplate::runModes) {
        EXPECT_EQ(mode, OpMode::OFFLOAD);
    }
}

TEST_F(AllGatherVSoleGraphBypassTest, NonHostDpuGraphModeKeepsRemoteMemAccess)
{
    context_.topoInfo.hostDpuOnly = false;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(AgvTemplate::rounds.size(), 1u);
    EXPECT_TRUE(AgvTemplate::rounds[0].enableRemoteMemAccess);
}

TEST_F(AllGatherVSoleGraphBypassTest, SymmetricMemoryKeepsRemoteMemAccessOnHostDpu)
{
    context_.topoInfo.hostDpuOnly = true;
    param_.param.supportSymmetricMemory = true;
    ASSERT_EQ(Run(), HCCL_SUCCESS);
    ASSERT_EQ(AgvTemplate::rounds.size(), 1u);
    EXPECT_TRUE(AgvTemplate::rounds[0].enableRemoteMemAccess);
}

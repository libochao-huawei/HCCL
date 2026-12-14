/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AllGather/ReduceScatter ZAxisDetour 单 rank 零通道放行的模板级 UT：
// 单 rank 子组（templateRankSize_==1）没有对端通道，CalcRes/SetchannelsPerRank 须返回 HCCL_SUCCESS 且
// GetThreadNum()==1（由主线程完成本地拷贝）；多 rank 子组零通道仍须按内部错误拒绝。
// 通道申请接口在 ut_stub.cc 中统一返回空通道集，直接命中被放行/被拦截的判定分支。
// 另以真实 InsTempAllGatherMesh1D 锁定框内模板的 CCL 暂存口径（单算子实例与并发变体按 rank 预留）。

#include <gtest/gtest.h>

#include <cstdio>
#include <map>
#include <memory>
#include <vector>

#include "ins_temp_all_gather_mesh_1D.h"
#include "ins_temp_all_gather_mesh_1D_Z_axis_detour.h"
#include "ins_temp_reduce_scatter_mesh_1D_Z_axis_detour.h"

using namespace ops_hccl;

namespace {

OpParam MakeOpParam()
{
    OpParam param{};
    param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    param.DataDes.count = 1024;
    // 非 CPU/CPU_TS 引擎，避免 CalcRes 的 host 侧 level1 通道过滤分支干扰判定。
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    return param;
}

// 两个层级，保证 subCommRanks_.size() > COMM_LEVEL0；templateRankSize_ = level0 卡数 * level1 卡数。
std::vector<std::vector<u32>> MakeSubCommRanks(u32 level0Size, u32 level1Size)
{
    std::vector<u32> level0;
    std::vector<u32> level1;
    for (u32 i = 0; i < level0Size; ++i) {
        level0.push_back(i);
    }
    for (u32 i = 0; i < level1Size; ++i) {
        level1.push_back(i);
    }
    return {level0, level1};
}

// algName 为定长字符数组，按容量截断写入并保证以 '\0' 结尾。
void SetAlgName(OpParam& param, const char* algName)
{
    const int ret = std::snprintf(param.algName, sizeof(param.algName), "%s", algName);
    ASSERT_GE(ret, 0);
    ASSERT_LT(static_cast<size_t>(ret), sizeof(param.algName));
}

} // namespace

// 单 rank 零通道：放行，交由主线程本地拷贝。
TEST(AllGatherMesh1DDetourCalcResTest, SingleRankZeroChannelsAllowed)
{
    std::unique_ptr<InsTempAllGatherMesh1D1DZAxisDetour> tmpl
        = std::make_unique<InsTempAllGatherMesh1D1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(1, 1));
    TopoInfoWithNetLayerDetails topoInfo{};
    AlgResourceRequest request{};

    EXPECT_EQ(tmpl->CalcRes(nullptr, MakeOpParam(), &topoInfo, request), HCCL_SUCCESS);
    // 单 rank 无对端通道，仅主线程一条。
    EXPECT_EQ(tmpl->GetThreadNum(), 1u);
}

// 多 rank 零通道：仍视为异常，必须返回内部错误。
TEST(AllGatherMesh1DDetourCalcResTest, MultiRankZeroChannelsRejected)
{
    std::unique_ptr<InsTempAllGatherMesh1D1DZAxisDetour> tmpl
        = std::make_unique<InsTempAllGatherMesh1D1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(2, 1));
    TopoInfoWithNetLayerDetails topoInfo{};
    AlgResourceRequest request{};

    EXPECT_EQ(tmpl->CalcRes(nullptr, MakeOpParam(), &topoInfo, request), HCCL_E_INTERNAL);
}

// 框内 Mesh1D 模板的 CCL 暂存口径：单算子实例与并发变体（algName 为 AicpuAllGatherConcurMeshMesh）按 rank 数预留；
// 图模式的非并发实例按直访对端 output 设计，不预留暂存。hostDPU 图模式旁路直访后，
// InsV2AllGatherSequenceExecutor 依赖该口径按单算子口径构建框内模板以预留暂存。
TEST(AllGatherMesh1DScratchTest, ScratchReservedForOpbaseOrConcurrent)
{
    const std::vector<std::vector<u32>> subCommRanks = MakeSubCommRanks(2, 1);
    OpParam opbaseParam = MakeOpParam();
    opbaseParam.opMode = OpMode::OPBASE;
    InsTempAllGatherMesh1D opbaseTemplate(opbaseParam, 0, subCommRanks);
    EXPECT_EQ(opbaseTemplate.CalcScratchMultiple(BufferType::OUTPUT, BufferType::OUTPUT), 2u);

    OpParam concurrentParam = MakeOpParam();
    concurrentParam.opMode = OpMode::OFFLOAD;
    SetAlgName(concurrentParam, "AicpuAllGatherConcurMeshMesh");
    InsTempAllGatherMesh1D concurrentTemplate(concurrentParam, 0, subCommRanks);
    EXPECT_EQ(concurrentTemplate.CalcScratchMultiple(BufferType::OUTPUT, BufferType::OUTPUT), 2u);

    OpParam offloadParam = MakeOpParam();
    offloadParam.opMode = OpMode::OFFLOAD;
    InsTempAllGatherMesh1D offloadTemplate(offloadParam, 0, subCommRanks);
    EXPECT_EQ(offloadTemplate.CalcScratchMultiple(BufferType::OUTPUT, BufferType::OUTPUT), 0u);
}

// 单 rank 空通道图：SetchannelsPerRank 与 CalcRes 契约一致，提前放行而不触发空通道校验。
TEST(AllGatherMesh1DDetourSetChannelsTest, SingleRankEmptyChannelsAllowed)
{
    std::unique_ptr<InsTempAllGatherMesh1D1DZAxisDetour> tmpl
        = std::make_unique<InsTempAllGatherMesh1D1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(1, 1));
    std::map<u32, std::vector<ChannelInfo>> channels;

    EXPECT_EQ(tmpl->SetchannelsPerRank(channels), HCCL_SUCCESS);
    EXPECT_EQ(tmpl->GetThreadNum(), 1u);
}

// 多 rank 空通道图：仍按内部错误拒绝。
TEST(AllGatherMesh1DDetourSetChannelsTest, MultiRankEmptyChannelsRejected)
{
    std::unique_ptr<InsTempAllGatherMesh1D1DZAxisDetour> tmpl
        = std::make_unique<InsTempAllGatherMesh1D1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(2, 1));
    std::map<u32, std::vector<ChannelInfo>> channels;

    EXPECT_EQ(tmpl->SetchannelsPerRank(channels), HCCL_E_INTERNAL);
}

// ReduceScatter 单 rank 零通道：CalcRes 退化到 Mesh1D 放行，仅主线程一条。
TEST(ReduceScatterMesh1DDetourCalcResTest, SingleRankZeroChannelsAllowed)
{
    std::unique_ptr<InsTempReduceScatterMesh1DZAxisDetour> tmpl
        = std::make_unique<InsTempReduceScatterMesh1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(1, 1));
    TopoInfoWithNetLayerDetails topoInfo{};
    AlgResourceRequest request{};

    EXPECT_EQ(tmpl->CalcRes(nullptr, MakeOpParam(), &topoInfo, request), HCCL_SUCCESS);
    EXPECT_EQ(tmpl->GetThreadNum(), 1u);
}

// ReduceScatter 单 rank 空通道图：SetchannelsPerRank 提前放行，避免命中空通道校验。
TEST(ReduceScatterMesh1DDetourSetChannelsTest, SingleRankEmptyChannelsAllowed)
{
    std::unique_ptr<InsTempReduceScatterMesh1DZAxisDetour> tmpl
        = std::make_unique<InsTempReduceScatterMesh1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(1, 1));
    std::map<u32, std::vector<ChannelInfo>> channels;

    EXPECT_EQ(tmpl->SetchannelsPerRank(channels), HCCL_SUCCESS);
    EXPECT_EQ(tmpl->GetThreadNum(), 1u);
}

// ReduceScatter 多 rank 空通道图：仍按内部错误拒绝。
TEST(ReduceScatterMesh1DDetourSetChannelsTest, MultiRankEmptyChannelsRejected)
{
    std::unique_ptr<InsTempReduceScatterMesh1DZAxisDetour> tmpl
        = std::make_unique<InsTempReduceScatterMesh1DZAxisDetour>(MakeOpParam(), 0, MakeSubCommRanks(2, 1));
    std::map<u32, std::vector<ChannelInfo>> channels;

    EXPECT_EQ(tmpl->SetchannelsPerRank(channels), HCCL_E_INTERNAL);
}

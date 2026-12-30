/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// DpuReduceSequenceMeshConcurRHDRHD 的 GenTempResource UT：L2 的 RS/AG 两个 RHD DPU 模板拿到的模板资源
// 须携带 DPU 线程四字段；漏传时模板读到 isDpuThreadEnabled=false 走共享内存老路径，编排失败。
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "alg_param.h"
#include "coll_alg_v2_exec_registry.h"
#include "ins_temp_all_gather_mesh_1D_Z_axis_detour.h"
#include "ins_temp_all_gather_rhd.h"
#include "ins_temp_all_gather_rhd_dpu.h"
#include "ins_temp_reduce_scatter_mesh_1D_Z_axis_detour.h"
#include "ins_temp_reduce_scatter_rhd.h"
#include "ins_temp_reduce_scatter_rhd_dpu_inter.h"
#include "reduce_sequence_executor_aicpu_3level.h"
#include "topo_match_three_level.h"

// 成员定义位于执行器源文件，这里只声明实例化、不在本翻译单元重复生成
extern template class ops_hccl::ReduceSequenceExecutorAicpu3Level<
    ops_hccl::TopoMatchThreeLevel, ops_hccl::InsTempReduceScatterMesh1DZAxisDetour, ops_hccl::InsTempReduceScatterRHD,
    ops_hccl::InsTempReduceScatterRhdDpuInter, ops_hccl::InsTempAllGatherRHDDPU, ops_hccl::InsTempAllGatherRHD,
    ops_hccl::InsTempAllGatherMesh1D1DZAxisDetour>;

namespace {

using ops_hccl::AlgResourceCtxSerializable;
using ops_hccl::CollAlgExecRegistryV2;
using ops_hccl::InsCollAlgBase;
using ops_hccl::InsTempAllGatherMesh1D1DZAxisDetour;
using ops_hccl::InsTempAllGatherRHD;
using ops_hccl::InsTempAllGatherRHDDPU;
using ops_hccl::InsTempReduceScatterMesh1DZAxisDetour;
using ops_hccl::InsTempReduceScatterRHD;
using ops_hccl::InsTempReduceScatterRhdDpuInter;
using ops_hccl::OpParam;
using ops_hccl::ReduceSequenceExecutorAicpu3Level;
using ops_hccl::TemplateResource;
using ops_hccl::TopoMatchThreeLevel;

// DpuReduceSequenceMeshConcurRHDRHD 注册的执行器类型（模板参数顺序与注册一致）
using DpuReduceRhdRhdExecutor = ReduceSequenceExecutorAicpu3Level<
    TopoMatchThreeLevel, InsTempReduceScatterMesh1DZAxisDetour, InsTempReduceScatterRHD,
    InsTempReduceScatterRhdDpuInter, InsTempAllGatherRHDDPU, InsTempAllGatherRHD, InsTempAllGatherMesh1D1DZAxisDetour>;

// 暴露 protected 的 GenTempResource 与通道表，供用例按编排期的调用方式直调
class ReduceSeqRhdDpuUnderTest : public DpuReduceRhdRhdExecutor {
public:
    using DpuReduceRhdRhdExecutor::GenTempResource;
    using DpuReduceRhdRhdExecutor::remoteRankToChannelInfo_;
};

constexpr u32 L2_CHANNEL_LEVEL_IDX = 2;

// DPU 线程字段的输入；RHD DPU 模板只用主线程，线程表给两条句柄即可
AlgResourceCtxSerializable MakeResCtx(
    bool isDpuThreadEnabled, ThreadHandle dpuThread, u32 notifyNumOnMainThread, bool isHcommChannelDrainSupported)
{
    AlgResourceCtxSerializable resCtx{};
    resCtx.threads.resize(2);
    resCtx.isDpuThreadEnabled = isDpuThreadEnabled;
    resCtx.dpuThread = dpuThread;
    resCtx.notifyNumOnMainThread = notifyNumOnMainThread;
    resCtx.isHcommChannelDrainSupported = isHcommChannelDrainSupported;
    return resCtx;
}

// 模板资源的 DPU 线程四字段须与输入一致；dpuThreadNotifyIdxOnMain 固定为主流 notify 数之后的预留下标
void ExpectDpuThreadFields(const TemplateResource& tempResource, const AlgResourceCtxSerializable& resCtx)
{
    EXPECT_EQ(tempResource.isDpuThreadEnabled, resCtx.isDpuThreadEnabled);
    EXPECT_EQ(tempResource.dpuThread, resCtx.dpuThread);
    EXPECT_EQ(tempResource.dpuThreadNotifyIdxOnMain, resCtx.notifyNumOnMainThread + 1);
    EXPECT_EQ(tempResource.isHcommChannelDrainSupported, resCtx.isHcommChannelDrainSupported);
}

TEST(ReduceSequenceRhdDpuTempResource, L2RhdDpuTemplatesReceiveDpuThreadFields)
{
    // 注册创建的执行器类型须与用例直调 GenTempResource 的类型一致
    std::unique_ptr<InsCollAlgBase> registered = CollAlgExecRegistryV2::Instance().GetAlgExec(
        HcclCMDType::HCCL_CMD_REDUCE, "DpuReduceSequenceMeshConcurRHDRHD");
    ASSERT_NE(registered, nullptr);
    ASSERT_NE(dynamic_cast<DpuReduceRhdRhdExecutor*>(registered.get()), nullptr);

    ReduceSeqRhdDpuUnderTest executor;
    executor.remoteRankToChannelInfo_.resize(L2_CHANNEL_LEVEL_IDX + 1);
    const OpParam param{};
    const std::vector<std::vector<u32>> l2Ranks = {{0, 1, 2, 3}};
    auto reduceScatterL2 = std::make_shared<InsTempReduceScatterRhdDpuInter>(param, 0, l2Ranks);
    auto allGatherL2 = std::make_shared<InsTempAllGatherRHDDPU>(param, 0, l2Ranks);

    // 两组取值互补：漏传任一字段或把字段写死为常量，都会在某一组上失败
    const AlgResourceCtxSerializable enabledCtx = MakeResCtx(true, 0x5A5A, 3, true);
    const AlgResourceCtxSerializable disabledCtx = MakeResCtx(false, 0x11, 5, false);
    for (const AlgResourceCtxSerializable* resCtx : {&enabledCtx, &disabledCtx}) {
        SCOPED_TRACE(::testing::Message() << "isDpuThreadEnabled=" << resCtx->isDpuThreadEnabled);

        TemplateResource reduceScatterResource;
        ASSERT_EQ(
            executor.GenTempResource(*resCtx, L2_CHANNEL_LEVEL_IDX, reduceScatterL2, reduceScatterResource),
            HCCL_SUCCESS);
        ExpectDpuThreadFields(reduceScatterResource, *resCtx);

        TemplateResource allGatherResource;
        ASSERT_EQ(
            executor.GenTempResource(*resCtx, L2_CHANNEL_LEVEL_IDX, allGatherL2, allGatherResource), HCCL_SUCCESS);
        ExpectDpuThreadFields(allGatherResource, *resCtx);
    }
}

} // namespace

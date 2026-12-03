/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AicpuReduceParallelNHRNHR 执行链 Orchestrate 级 UT：锁定 672d9e08 新增的框内(RS+AG) intra
// 运行期通道口径刷新语义。executor 不走注册表（wrap 置空注册），由
// wrap/reduce_parallel_nhrnhr_exec_wrap.cc 显式实例化 NHRNHR 组合，本文件直接构造实例调 Orchestrate；
// 数据面/同步/切分均为 stub 记录桩，不验证传输正确性，仅验证编排与线程/通道口径。
//
// 线程口径精算（groupSize=4 intra 组 + 4 代表 inter 组, inter 恒单通道）：
//   双通道 intra(每对端 2 条): RS intra cpr=2→GetThreadNum=2; AG intra Max=2→GetThreadNum=Max*2=4
//     → intraMax=4; interMax=max(RS:1, AG:Max*2=2)=2
//     → expectedThreadsNum = 1 + 2 + (4-1) + 2 + (2-1) = 9
//   单通道 intra: intraMax=max(RS:1, AG:Max*2=2)=2 → expectedThreadsNum = 1 + 2 + 1 + 2 + 1 = 7
// 调整 groupSize/通道数时需同步核对以上公式与 PrepareResForStage 的守卫(生产源 :502-506)。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "alg_param.h"
#include "ins_temp_all_gather_nhr.h"
#include "ins_temp_reduce_scatter_nhr.h"
#include "reduce_parallel_executor.h"
#include "topo_match_two_level.h"

// 版本门与 wrap/reduce_parallel_nhrnhr_exec_wrap.cc 对齐：8.x 下 wrap 不产出显式实例化，
// extern template 与下方 helper/TEST 一并入门，避免未使用内部链接 helper 被发射后
// 对 Orchestrate 产生未定义引用。
#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)

// 显式实例化在 wrap/reduce_parallel_nhrnhr_exec_wrap.cc；本 TU 仅消费其符号（抑制隐式实例化）
extern template class ops_hccl::ReduceParallelExecutor<
    ops_hccl::TopoMatchTwoLevel, ops_hccl::InsTempReduceScatterNHR, ops_hccl::InsTempReduceScatterNHR,
    ops_hccl::InsTempAllGatherNHR, ops_hccl::InsTempAllGatherNHR>;

namespace {

using ops_hccl::AlgResourceCtxSerializable;
using ops_hccl::ChannelInfo;
using ops_hccl::OpExecuteConfig;
using ops_hccl::OpParam;
using ops_hccl::ReduceParallelExecutor;
// HcclResult / HcclDataType / HcclReduceOp 为 CANN 公共头全局枚举, 按既有 UT 惯例裸用

struct NhrNhrCtx {
    OpParam param;
    AlgResourceCtxSerializable resCtx;
    std::vector<uint8_t> inputBuf;
    std::vector<uint8_t> outputBuf;
    std::vector<uint8_t> cclBuff;
};

// myRank=0, root=3：非 0 root 覆盖 CalcLocalRoot 的非平凡分支。
// 堆上构造后以 unique_ptr 返回：结构体按值返回会深拷贝 buffer, 使 param.inputPtr/resCtx.cclMem.addr
// 悬垂指向被销毁的临时对象; unique_ptr 保证指针域与 buffer 生命周期一致。
std::unique_ptr<NhrNhrCtx> MakeOrchestrateCtx(u32 intraChannelNum, size_t threadNum)
{
    const u32 groupSize = 4; // intra 组 4 卡（NHR 连接集 ±2^k 在 4 卡组内即全员）
    const u32 groupNum = 4;  // inter 代表组 4 成员
    const u32 rankSize = groupSize * groupNum;
    const u32 myRank = 0;
    const u32 root = 3;

    auto ctx = std::make_unique<NhrNhrCtx>();
    ctx->param.engine = CommEngine::COMM_ENGINE_AICPU_TS; // 进入框内 intra 刷新分支的外层条件
    ctx->param.opExecuteConfig = OpExecuteConfig::AICPU_TS;
    ctx->param.root = root;
    ctx->param.reduceType = HcclReduceOp::HCCL_REDUCE_SUM;
    ctx->param.DataDes.count = 1024;
    ctx->param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32; // NHRNHR 不支持 64bit
    ctx->param.opConfig.multipleDimensionSplitRatio = 0.5; // 两片均衡, 保证 KernelRun 主路径非零片
    ctx->inputBuf.resize(1024 * sizeof(float) + 64, 0);
    ctx->outputBuf.resize(1024 * sizeof(float) + 64, 0);
    ctx->param.inputPtr = ctx->inputBuf.data();
    ctx->param.outputPtr = ctx->outputBuf.data();

    ctx->cclBuff.assign(4 * 1024 * 1024, 0);
    ctx->resCtx.cclMem.addr = ctx->cclBuff.data();
    ctx->resCtx.cclMem.size = ctx->cclBuff.size();
    ctx->resCtx.topoInfo.userRank = myRank;
    ctx->resCtx.topoInfo.userRankSize = rankSize;
    ctx->resCtx.threads.resize(threadNum); // 假句柄, 仅流向桩同步原语

    ctx->resCtx.algHierarchyInfo.infos.resize(2);
    { // infos[0] = 本 rank 所在 level0 组
        std::vector<u32> group0;
        for (u32 r = 0; r < groupSize; r++) {
            group0.push_back((myRank / groupSize) * groupSize + r);
        }
        ctx->resCtx.algHierarchyInfo.infos[0].push_back(group0);
    }
    { // infos[1] = 代表组（各组同位 rank）
        std::vector<u32> group1;
        for (u32 g = 0; g < groupNum; g++) {
            group1.push_back(g * groupSize + (myRank % groupSize));
        }
        ctx->resCtx.algHierarchyInfo.infos[1].push_back(group1);
    }

    ctx->resCtx.channels.resize(2);
    auto appendChannels = [&ctx](u32 level, const std::vector<u32>& peers, u32 channelNum) {
        for (u32 peer : peers) {
            for (u32 ch = 0; ch < channelNum; ch++) {
                ChannelInfo info{};
                info.isValid = true;
                info.remoteRank = peer;
                info.portGroupSize = 1; // 加权切分桩要求双通道下 totalPorts > 0
                info.remoteCclMem.addr = ctx->cclBuff.data();
                info.remoteCclMem.size = ctx->cclBuff.size();
                info.remoteOutput.addr = ctx->cclBuff.data();
                info.remoteOutput.size = ctx->cclBuff.size();
                ctx->resCtx.channels[level].push_back(info);
            }
        }
    };
    appendChannels(0, {1, 2, 3}, intraChannelNum); // intra: 本组对端各 intraChannelNum 条, 不含 self
    appendChannels(1, {4, 8, 12}, 1);              // inter: 代表组对端各 1 条
    return ctx;
}

HcclResult RunOrchestrate(NhrNhrCtx& ctx)
{
    ReduceParallelExecutor<
        ops_hccl::TopoMatchTwoLevel, ops_hccl::InsTempReduceScatterNHR, ops_hccl::InsTempReduceScatterNHR,
        ops_hccl::InsTempAllGatherNHR, ops_hccl::InsTempAllGatherNHR>
        exec;
    return exec.Orchestrate(ctx.param, ctx.resCtx);
}

// 双通道 intra + 按单通道口径给 7 条线程：刷新分支生效后 AG intra GetThreadNum=4 →
// intraMax=4 → expectedThreadsNum=9 > 7 → PrepareResForStage 守卫(生产源 :503-506)返回 INTERNAL。
// 该断言即"执行期刷新确实改变了线程数口径"的 UT 直接证明。
TEST(ReduceParallelNhrNhrOrchestrate, IntraRefreshRaisesExpectedThreadNum)
{
    auto ctx = MakeOrchestrateCtx(2, 7);
    HcclResult ret = RunOrchestrate(*ctx);
    EXPECT_EQ(ret, HcclResult::HCCL_E_INTERNAL) << "双通道刷新后 expectedThreadsNum=9 > 7, 守卫应触发";
}

// 双通道 intra + 16 条线程（覆盖 expected=9 及各段切片）：编排全链跑通（数据面为记录桩）。
TEST(ReduceParallelNhrNhrOrchestrate, IntraRefreshPassesWithFullThreads)
{
    auto ctx = MakeOrchestrateCtx(2, 16);
    HcclResult ret = RunOrchestrate(*ctx);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS) << "满额线程下编排应可完整跑通";
}

// 阴性对照：单通道 intra + 同样 7 条线程 → intraMax=2 → expectedThreadsNum=7 → 不触发守卫。
// 与首个用例同线程数不同结果，证明 INTERNAL 由"刷新后口径"而非"线程数本身不足"导致。
TEST(ReduceParallelNhrNhrOrchestrate, SingleChannelNeedleControl)
{
    auto ctx = MakeOrchestrateCtx(1, 7);
    HcclResult ret = RunOrchestrate(*ctx);
    EXPECT_EQ(ret, HcclResult::HCCL_SUCCESS) << "单通道口径 expectedThreadsNum=7, 7 条线程应恰好够用";
}

} // namespace

#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)

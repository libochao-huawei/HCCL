/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// InsTempBarrierRhdDpu 的 KernelRun UT：DPU 线程新路径（isDpuThreadEnabled = true）以四步握手驱动 DPU 线程
// 执行步骤循环且不经共享内存；共享内存老路径固定其调用序列。

#include "barrier_rhd_test_stubs.h"

#include <cstdio>

#include <gtest/gtest.h>

#include "barrier_rhd_utils.h"
#include "exec_timeout_manager.h"
#include "ins_temp_barrier_rhd_dpu.h"

namespace barrier_rhd_ut {
namespace {

    constexpr ThreadHandle kMainThread = 1;
    constexpr ThreadHandle kDpuThread = 42;
    constexpr u32 kNotifyIdxOnMain = 5;     // 完工索引取非 0 值，与开工索引区分
    constexpr u32 kOpConfigExecTimeout = 7; // 老路径的超时来源，与 ExecTimeoutManager 的默认值不同
    constexpr u32 kChannelHandleBase = 0x1100;

    // 一轮用例的域信息：2^N 只有主体步骤；非 2^N 的 part1 成员另有前处理与后处理步骤
    struct Scenario {
        u32 rankSize;
        u32 myRank;
        size_t stepNum;
        bool hasPrePostStep;
    };

    constexpr Scenario kPowerOfTwo{8, 0, 3, false};
    constexpr Scenario kNonPowerOfTwo{6, 0, 4, true};

    std::vector<u32> MakeRanks(u32 rankSize)
    {
        std::vector<u32> ranks(rankSize);
        for (u32 rank = 0; rank < rankSize; ++rank) {
            ranks[rank] = rank;
        }
        return ranks;
    }

    OpParam MakeOpParam()
    {
        OpParam param;
        std::snprintf(param.algTag, sizeof(param.algTag), "%s", "barrier_rhd_dpu_thread_tag");
        param.opConfig.execTimeout = kOpConfigExecTimeout;
        return param;
    }

    // 每个对端一条 HOST 通道，句柄按 rank 区分
    std::map<u32, std::vector<ChannelInfo>> MakeChannels(u32 rankSize)
    {
        std::map<u32, std::vector<ChannelInfo>> channels;
        for (u32 rank = 0; rank < rankSize; ++rank) {
            ChannelInfo channel;
            channel.isValid = true;
            channel.remoteRank = rank;
            channel.locationType = ENDPOINT_LOC_TYPE_HOST;
            channel.handle = kChannelHandleBase + rank;
            channels[rank] = {channel};
        }
        return channels;
    }

    // DPU 线程资源：句柄与完工 notify 索引取非默认值；共享内存指针显式为空，新路径不依赖它
    TemplateResource MakeDpuThreadResource(u32 rankSize, bool isDrainSupported)
    {
        TemplateResource resource;
        resource.threads = {kMainThread};
        resource.npu2DpuShmemPtr = nullptr;
        resource.dpu2NpuShmemPtr = nullptr;
        resource.isDpuThreadEnabled = true;
        resource.dpuThread = kDpuThread;
        resource.dpuThreadNotifyIdxOnMain = kNotifyIdxOnMain;
        resource.isHcommChannelDrainSupported = isDrainSupported;
        resource.channels = MakeChannels(rankSize);
        return resource;
    }

    // 共享内存老路径的资源：不启用 DPU 线程，共享内存指针取非空假地址
    TemplateResource MakeLegacyResource(u32 rankSize)
    {
        TemplateResource resource;
        resource.threads = {kMainThread};
        resource.npu2DpuShmemPtr = reinterpret_cast<void*>(0x5000);
        resource.dpu2NpuShmemPtr = reinterpret_cast<void*>(0x6000);
        resource.channels = MakeChannels(rankSize);
        return resource;
    }

    // 本 rank 的步骤表：步骤数与相位构成须与场景一致
    void BuildSteps(const Scenario& scenario, const std::vector<u32>& ranks, std::vector<BarrierRhdStep>& steps)
    {
        const std::vector<std::vector<u32>> subCommRanks{ranks};
        ASSERT_EQ(BuildBarrierRhdSteps(scenario.myRank, subCommRanks, steps), HCCL_SUCCESS);
        ASSERT_EQ(steps.size(), scenario.stepNum);
        bool hasPrePostStep = false;
        for (const BarrierRhdStep& step : steps) {
            hasPrePostStep = hasPrePostStep || step.phase != RhdPhase::MAIN_AG;
        }
        EXPECT_EQ(hasPrePostStep, scenario.hasPrePostStep);
    }

    // 开工固定 (main→dpu, HOST_DPU_THREAD_NOTIFY_IDX)，完工固定 (dpu→main, dpuThreadNotifyIdxOnMain)
    void ExpectHandshake()
    {
        const std::vector<NotifyCall>& calls = NotifyCalls();
        ASSERT_EQ(calls.size(), 4u);
        EXPECT_TRUE(calls[0].isRecord);
        EXPECT_EQ(calls[0].thread, kMainThread);
        EXPECT_EQ(calls[0].dstThread, kDpuThread);
        EXPECT_EQ(calls[0].notifyIdx, HOST_DPU_THREAD_NOTIFY_IDX);
        EXPECT_FALSE(calls[1].isRecord);
        EXPECT_EQ(calls[1].thread, kDpuThread);
        EXPECT_EQ(calls[1].notifyIdx, HOST_DPU_THREAD_NOTIFY_IDX);
        EXPECT_TRUE(calls[2].isRecord);
        EXPECT_EQ(calls[2].thread, kDpuThread);
        EXPECT_EQ(calls[2].dstThread, kMainThread);
        EXPECT_EQ(calls[2].notifyIdx, kNotifyIdxOnMain);
        EXPECT_FALSE(calls[3].isRecord);
        EXPECT_EQ(calls[3].thread, kMainThread);
        EXPECT_EQ(calls[3].notifyIdx, kNotifyIdxOnMain);

        // 握手超时取 ExecTimeoutManager 现值，而非 param.opConfig.execTimeout
        const u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
        ASSERT_NE(execTimeout, kOpConfigExecTimeout);
        EXPECT_EQ(calls[1].timeOut, execTimeout);
        EXPECT_EQ(calls[3].timeOut, execTimeout);
    }

    // 每一步恰一次 DpuSendRecvWrite：按步骤顺序取对端通道，投递到 DPU 线程，透传 drain 支持标志，不携带数据切片
    void ExpectStepWrites(
        const std::vector<BarrierRhdStep>& steps, const std::map<u32, std::vector<ChannelInfo>>& channels,
        bool isDrainSupported)
    {
        const std::vector<SendRecvWriteCall>& calls = SendRecvWriteCalls();
        ASSERT_EQ(calls.size(), steps.size());
        for (size_t i = 0; i < steps.size(); ++i) {
            const ChannelHandle peerHandle = channels.at(steps[i].peerRank)[0].handle;
            EXPECT_EQ(calls[i].thread, kDpuThread) << "step[" << i << "]";
            EXPECT_EQ(calls[i].isDrainSupported, isDrainSupported) << "step[" << i << "]";
            EXPECT_EQ(calls[i].txChannel, peerHandle) << "step[" << i << "]";
            EXPECT_EQ(calls[i].rxChannel, peerHandle) << "step[" << i << "]";
            EXPECT_EQ(calls[i].sliceNum, 0u) << "step[" << i << "]";
        }
    }

    // 时序：开工握手 → 步骤搬运 → 完工握手，全程无其他原语调用（无 batch 切换、无请求下发）
    void ExpectEventOrder(size_t stepNum)
    {
        std::vector<StubEvent> expected = {StubEvent::kNotifyRecord, StubEvent::kNotifyWait};
        expected.insert(expected.end(), stepNum, StubEvent::kSendRecvWrite);
        expected.push_back(StubEvent::kNotifyRecord);
        expected.push_back(StubEvent::kNotifyWait);
        EXPECT_EQ(Events(), expected);
    }

    class BarrierRhdDpuTest : public ::testing::Test {
    protected:
        void SetUp() override { ResetStubState(); }

        // 用例中途失败退出时也要解除老路径禁令，避免影响后续用例
        void TearDown() override { DisarmShmemForbidden(); }
    };

    // 以 DPU 线程新路径跑一遍 KernelRun 并做全部断言；期间共享内存老路径的原语被调用即判失败
    void CheckDpuThreadPath(const Scenario& scenario, bool isDrainSupported)
    {
        const std::vector<u32> ranks = MakeRanks(scenario.rankSize);
        const OpParam param = MakeOpParam();
        const std::vector<std::vector<u32>> subCommRanks{ranks};
        InsTempBarrierRhdDpu tpl(param, scenario.myRank, subCommRanks);
        TemplateResource resource = MakeDpuThreadResource(scenario.rankSize, isDrainSupported);
        std::vector<BarrierRhdStep> steps;
        BuildSteps(scenario, ranks, steps);
        ASSERT_FALSE(steps.empty());

        ArmShmemForbidden();
        const HcclResult ret = tpl.KernelRun(param, TemplateDataParams(), resource);
        DisarmShmemForbidden(); // 先解除禁令，再做断言

        // (1) 共享内存指针为空也能成功
        EXPECT_EQ(ret, HCCL_SUCCESS);
        // (3) DpuSendRecvWrite 的调用次数等于步骤数，每次都投递到 DPU 线程
        ExpectStepWrites(steps, resource.channels, isDrainSupported);
        // (2) 握手序列：开工 → 搬运 → 完工；(4) 全程无 batch 切换与请求下发（老路径原语的桩在禁令期间被调用即失败）
        ExpectEventOrder(steps.size());
        ExpectHandshake();
    }

    TEST_F(BarrierRhdDpuTest, DpuThreadPathWorksWithoutShmem) { CheckDpuThreadPath(kPowerOfTwo, true); }

    TEST_F(BarrierRhdDpuTest, DpuThreadPathPassesDrainFlagFalse) { CheckDpuThreadPath(kPowerOfTwo, false); }

    // 非 2^N：前处理与后处理步骤同样各搬运一次
    TEST_F(BarrierRhdDpuTest, DpuThreadPathRunsPreAndPostSteps) { CheckDpuThreadPath(kNonPowerOfTwo, true); }

    // 共享内存老路径（isDpuThreadEnabled = false）：原语调用顺序不变，且不发生握手与步骤搬运
    TEST_F(BarrierRhdDpuTest, LegacyShmemPathKeepsPrimitiveOrder)
    {
        const std::vector<u32> ranks = MakeRanks(kPowerOfTwo.rankSize);
        const OpParam param = MakeOpParam();
        const std::vector<std::vector<u32>> subCommRanks{ranks};
        InsTempBarrierRhdDpu tpl(param, kPowerOfTwo.myRank, subCommRanks);
        TemplateResource resource = MakeLegacyResource(kPowerOfTwo.rankSize);

        EXPECT_EQ(tpl.KernelRun(param, TemplateDataParams(), resource), HCCL_SUCCESS);

        const std::vector<StubEvent> expected = {
            StubEvent::kBatchModeEnd, StubEvent::kThreadSynchronize, StubEvent::kSendRequest,
            StubEvent::kWaitResponse, StubEvent::kBatchModeStart,
        };
        EXPECT_EQ(Events(), expected);
        EXPECT_TRUE(NotifyCalls().empty());
        EXPECT_TRUE(SendRecvWriteCalls().empty());
    }

    // 老路径的共享内存指针为空时报内部错误，且不调用任何原语
    TEST_F(BarrierRhdDpuTest, LegacyShmemPathRejectsNullShmem)
    {
        const std::vector<u32> ranks = MakeRanks(kPowerOfTwo.rankSize);
        const OpParam param = MakeOpParam();
        const std::vector<std::vector<u32>> subCommRanks{ranks};
        InsTempBarrierRhdDpu tpl(param, kPowerOfTwo.myRank, subCommRanks);
        TemplateResource resource = MakeLegacyResource(kPowerOfTwo.rankSize);
        resource.npu2DpuShmemPtr = nullptr;
        resource.dpu2NpuShmemPtr = nullptr;

        EXPECT_EQ(tpl.KernelRun(param, TemplateDataParams(), resource), HCCL_E_INTERNAL);

        EXPECT_TRUE(Events().empty());
        EXPECT_TRUE(NotifyCalls().empty());
        EXPECT_TRUE(SendRecvWriteCalls().empty());
    }

} // namespace
} // namespace barrier_rhd_ut

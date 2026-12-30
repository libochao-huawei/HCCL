/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Scatter RHD DPU 模板的 DPU 线程新路径（isDpuThreadEnabled = true）：KernelRun 以四步握手驱动 DPU 线程搬运，
// 不经共享内存。断言握手顺序与句柄、传输线程与 drain 标志、FP32 切片元素数、融合直通免后拷贝与老路径原语零调用。

#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>
#include "exec_timeout_manager.h"
#include "ins_temp_scatter_rhd_dpu_inter_node.h"
#include "rhd_scatter_step.h"
#include "template_utils.h"

using namespace ops_hccl;

// rhd_ut_stub.cc 定义的录制口（定义见该文件，两处定义逐字一致，ODR 安全）
enum class UtDpuThreadEvent {
    kLocalCopy,
    kNotifyRecord,
    kNotifyWait,
    kDpuTransfer,
};
extern std::vector<UtDpuThreadEvent> g_utDpuThreadEvents;

struct UtThreadNotifyCall {
    bool isRecord;
    ThreadHandle thread;
    ThreadHandle dstThread;
    uint32_t notifyIdx;
    uint32_t timeOut;
};
extern std::vector<UtThreadNotifyCall> g_utThreadNotifyCalls;

struct UtDpuTransferSlice {
    uint64_t size;
    uint64_t count;
};

struct UtDpuBatchTransferCall {
    ThreadHandle thread;
    bool isDrainSupported;
    std::vector<UtDpuTransferSlice> txSrcSlices;
    std::vector<UtDpuTransferSlice> txDstSlices;
    std::vector<UtDpuTransferSlice> rxSrcSlices;
    std::vector<UtDpuTransferSlice> rxDstSlices;
};
extern std::vector<UtDpuBatchTransferCall> g_utDpuBatchTransferCalls;

struct UtShmemPathCallCounts {
    uint32_t batchModeStart = 0;
    uint32_t batchModeEnd = 0;
    uint32_t threadSynchronize = 0;
};
extern UtShmemPathCallCounts g_utShmemPathCallCounts;
extern bool g_utShmemPathForbidden;

namespace {

constexpr u32 kRootUserRank = 0; // 本 rank 即 root：步骤表全为发送步
constexpr ThreadHandle kMainThread = 1;
constexpr ThreadHandle kDpuThread = 42;
constexpr u32 kNotifyIdxOnMain = 5; // 完工索引取非 0 值，与开工索引区分
constexpr u64 kSliceSize = 64;      // 每个 rank 64 字节 = 16 个 FP32 元素
constexpr u64 kFp32Size = 4;

// 一轮新路径场景的期望：transferNum 为本 rank 步骤表的条数（每步一次 DpuBatchTransfer），
// preCopyNum / postCopyNum 为开工握手前的置换拷贝次数、完工等待后的后拷贝次数
struct DpuThreadScenario {
    u32 rankSize;
    u64 repeatNum;
    bool fusedWithNextAg;
    size_t transferNum;
    size_t preCopyNum;
    size_t postCopyNum;
};

// 2^N（rankSize=8）、root=0：rank0 向 rank4/2/1 各发一步，共 3 次传输；无置换，后拷贝每个 repeat 一次
constexpr DpuThreadScenario kPowerOfTwoScenario{8, 2, false, 3, 0, 2};
// 非 2^N（rankSize=6）的 root：置换只有一个二元环，暂存、移位、写回共 3 次拷贝；步骤表为 2 条主体步 + 1 条 POST 步
constexpr DpuThreadScenario kNonPowerOfTwoScenario{6, 1, false, 3, 3, 1};
// 融合直通：POST 步不再生成，后拷贝被跳过
constexpr DpuThreadScenario kFusedScenario{6, 1, true, 2, 3, 0};

class ScatterRhdDpuTest : public ::testing::Test {
protected:
    void SetUp() override { ClearRecordings(); }

    // 用例中途失败退出时也要解除老路径禁令，避免影响后续用例
    void TearDown() override { g_utShmemPathForbidden = false; }

    static void ClearRecordings()
    {
        g_utDpuThreadEvents.clear();
        g_utThreadNotifyCalls.clear();
        g_utDpuBatchTransferCalls.clear();
        g_utShmemPathCallCounts = UtShmemPathCallCounts{};
        g_utShmemPathForbidden = false;
    }

    static OpParam MakeOpParam()
    {
        OpParam param;
        std::snprintf(param.algTag, sizeof(param.algTag), "%s", "scatter_rhd_dpu_thread_tag");
        param.DataDes.dataType = HCCL_DATA_TYPE_FP32;
        // 老路径的超时来源，与 ExecTimeoutManager 的默认值不同
        param.opConfig.execTimeout = 7;
        return param;
    }

    TemplateDataParams MakeParams(const DpuThreadScenario& scenario)
    {
        TemplateDataParams params;
        params.count = kSliceSize / kFp32Size;
        params.sliceSize = kSliceSize;
        params.repeatNum = scenario.repeatNum;
        params.root = kRootUserRank;
        // dataType 保持默认 INT8：切片元素数须由 KernelRun 回填的真实 dtype 折算
        params.allRankSliceSize.assign(scenario.rankSize, kSliceSize);
        if (scenario.fusedWithNextAg) {
            params.localCopyFlag = RHD_FLAG_FUSED_WITH_NEXT_AG;
        }
        params.buffInfo.inputPtr = ccl_.data();
        params.buffInfo.outputPtr = out_.data();
        params.buffInfo.hcclBuff.addr = ccl_.data();
        params.buffInfo.hcclBuff.size = ccl_.size();
        params.buffInfo.inBuffType = BufferType::HCCL_BUFFER; // 置换只对 ccl 中的输入生效
        params.buffInfo.outBuffType = BufferType::OUTPUT;
        params.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
        return params;
    }

    // 每个对端一条通道；句柄与远端地址按 rank 区分
    static std::map<u32, std::vector<ChannelInfo>> MakeChannels(u32 rankSize)
    {
        std::map<u32, std::vector<ChannelInfo>> channels;
        for (u32 rank = 0; rank < rankSize; rank++) {
            ChannelInfo channel;
            channel.isValid = true;
            channel.remoteRank = rank;
            channel.handle = 0x1100 + rank;
            channel.remoteCclMem.addr = reinterpret_cast<void*>(0x9000 + rank * 0x1000);
            channel.remoteCclMem.size = 65536;
            channels[rank] = {channel};
        }
        return channels;
    }

    // DPU 线程资源：句柄与完工 notify 索引取非默认值；共享内存指针为空，新路径不依赖它
    static TemplateResource MakeDpuThreadResource(u32 rankSize, bool isDrainSupported)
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

    // 以 DPU 线程新路径跑一遍 KernelRun；期间共享内存老路径的原语被调用即判失败
    HcclResult RunDpuThreadPath(const DpuThreadScenario& scenario, bool isDrainSupported)
    {
        std::vector<u32> ranks(scenario.rankSize);
        for (u32 rank = 0; rank < scenario.rankSize; rank++) {
            ranks[rank] = rank;
        }
        const OpParam param = MakeOpParam();
        InsTempScatterRhdDpuInterNode tmpl(param, kRootUserRank, {ranks});
        // 置换暂存区显式给出，不走输出缓冲尾段的回退
        tmpl.SetRearrangeScratch(scratch_.data(), scratch_.size());

        TemplateResource resource = MakeDpuThreadResource(scenario.rankSize, isDrainSupported);
        g_utShmemPathForbidden = true;
        const HcclResult ret = tmpl.KernelRun(param, MakeParams(scenario), resource);
        g_utShmemPathForbidden = false; // 先解除禁令，再做断言
        return ret;
    }

    // 开工固定 (main→dpu, HOST_DPU_THREAD_NOTIFY_IDX)，完工固定 (dpu→main, dpuThreadNotifyIdxOnMain)
    static void ExpectHandshake()
    {
        const std::vector<UtThreadNotifyCall>& calls = g_utThreadNotifyCalls;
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
        EXPECT_EQ(calls[1].timeOut, execTimeout);
        EXPECT_EQ(calls[3].timeOut, execTimeout);
    }

    static void ExpectFp32Slices(const std::vector<UtDpuTransferSlice>& slices)
    {
        for (const UtDpuTransferSlice& slice : slices) {
            ASSERT_GT(slice.size, 0u);
            EXPECT_EQ(slice.count, slice.size / kFp32Size);
        }
    }

    // root 的每一次传输都投递到 DPU 线程，drain 支持标志等于资源中的值；每步聚合全部 repeat 的发送切片，
    // 没有接收切片；全部切片的元素数按 FP32 折算
    static void ExpectTransfers(const DpuThreadScenario& scenario, bool isDrainSupported)
    {
        const std::vector<UtDpuBatchTransferCall>& transfers = g_utDpuBatchTransferCalls;
        ASSERT_EQ(transfers.size(), scenario.transferNum);
        for (const UtDpuBatchTransferCall& call : transfers) {
            EXPECT_EQ(call.thread, kDpuThread);
            EXPECT_EQ(call.isDrainSupported, isDrainSupported);
            EXPECT_EQ(call.txSrcSlices.size(), scenario.repeatNum);
            EXPECT_EQ(call.txDstSlices.size(), scenario.repeatNum);
            EXPECT_TRUE(call.rxSrcSlices.empty());
            EXPECT_TRUE(call.rxDstSlices.empty());
            ExpectFp32Slices(call.txSrcSlices);
            ExpectFp32Slices(call.txDstSlices);
            ExpectFp32Slices(call.rxSrcSlices);
            ExpectFp32Slices(call.rxDstSlices);
        }
    }

    // 时序：置换拷贝 → 开工握手 → 传输 → 完工握手 → 后拷贝
    static void ExpectEventOrder(const DpuThreadScenario& scenario)
    {
        std::vector<UtDpuThreadEvent> expected(scenario.preCopyNum, UtDpuThreadEvent::kLocalCopy);
        expected.push_back(UtDpuThreadEvent::kNotifyRecord);
        expected.push_back(UtDpuThreadEvent::kNotifyWait);
        expected.insert(expected.end(), scenario.transferNum, UtDpuThreadEvent::kDpuTransfer);
        expected.push_back(UtDpuThreadEvent::kNotifyRecord);
        expected.push_back(UtDpuThreadEvent::kNotifyWait);
        expected.insert(expected.end(), scenario.postCopyNum, UtDpuThreadEvent::kLocalCopy);
        EXPECT_EQ(g_utDpuThreadEvents, expected);
    }

    // 新路径的全部断言：共享内存指针为空也能成功，且 batch/eager 切换与线程同步一次都不发生
    void CheckDpuThreadPath(const DpuThreadScenario& scenario, bool isDrainSupported)
    {
        EXPECT_EQ(RunDpuThreadPath(scenario, isDrainSupported), HCCL_SUCCESS);
        EXPECT_EQ(g_utShmemPathCallCounts.batchModeStart, 0u);
        EXPECT_EQ(g_utShmemPathCallCounts.batchModeEnd, 0u);
        EXPECT_EQ(g_utShmemPathCallCounts.threadSynchronize, 0u);
        ExpectTransfers(scenario, isDrainSupported);
        ExpectEventOrder(scenario);
        ExpectHandshake();
    }

    std::array<uint8_t, 2048> ccl_{};
    std::array<uint8_t, 512> out_{};
    std::array<uint8_t, 256> scratch_{};
};

} // namespace

TEST_F(ScatterRhdDpuTest, DpuThreadPathIssuesHandshakeAndSkipsEager) { CheckDpuThreadPath(kPowerOfTwoScenario, true); }

TEST_F(ScatterRhdDpuTest, DpuThreadPathPassesDrainFlagFalse) { CheckDpuThreadPath(kPowerOfTwoScenario, false); }

// 非 2^N 的 root：σ 置换的拷贝先于开工信号入队，DPU 线程开始搬运时布局已就位
TEST_F(ScatterRhdDpuTest, DpuThreadPathRearrangesBeforeStartSignal)
{
    CheckDpuThreadPath(kNonPowerOfTwoScenario, true);
}

// 融合直通（fusedWithNextAg）：完工握手之后没有后拷贝
TEST_F(ScatterRhdDpuTest, DpuThreadPathSkipsPostCopyWhenFusedWithNextAg) { CheckDpuThreadPath(kFusedScenario, true); }

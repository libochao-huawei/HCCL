/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// InsTempAllGatherRHDDPU 的 DPU 线程新路径（isDpuThreadEnabled = true）：KernelRun 以四步握手驱动 DPU 线程
// 搬运，不走共享内存。断言握手顺序与句柄、传输线程与 drain 标志、FP32 切片元素数；老路径原语被调用即失败。

#include "ag_rhd_test_access.h"

#include <cstdio>

#include "exec_timeout_manager.h"

namespace ag_rhd_ut {
namespace {

    constexpr u32 kRankSize = 4;
    constexpr ThreadHandle kMainThread = 1;
    constexpr ThreadHandle kDpuThread = 42;
    constexpr u32 kNotifyIdxOnMain = 5;
    constexpr u32 kFp32Size = 4;

    std::vector<ChannelInfo> MakePeerChannels()
    {
        ChannelInfo channel;
        channel.isValid = true;
        channel.handle = 0x1100;
        channel.remoteCclMem.addr = reinterpret_cast<void*>(0x9000);
        channel.remoteCclMem.size = 65536;
        return {channel};
    }

    // DPU 线程资源：句柄与完工 notify 索引取非默认值；共享内存指针为空，新路径不依赖它
    TemplateResource MakeDpuThreadResource(bool isDrainSupported)
    {
        TemplateResource resource;
        resource.threads = {kMainThread};
        resource.npu2DpuShmemPtr = nullptr;
        resource.dpu2NpuShmemPtr = nullptr;
        resource.isDpuThreadEnabled = true;
        resource.dpuThread = kDpuThread;
        resource.dpuThreadNotifyIdxOnMain = kNotifyIdxOnMain;
        resource.isHcommChannelDrainSupported = isDrainSupported;
        for (u32 rank : MakeRankIds(kRankSize)) {
            resource.channels[rank] = MakePeerChannels();
        }
        return resource;
    }

    OpParam MakeFp32OpParam()
    {
        OpParam param;
        std::snprintf(param.algTag, sizeof(param.algTag), "%s", "ag_rhd_dpu_thread_tag");
        param.DataDes.dataType = HCCL_DATA_TYPE_FP32;
        // 老路径的超时来源，与 ExecTimeoutManager 的默认值不同
        param.opConfig.execTimeout = 7;
        return param;
    }

    void ExpectFp32Slices(const std::vector<TransferSlice>& slices)
    {
        for (const TransferSlice& slice : slices) {
            ASSERT_GT(slice.size, 0u);
            EXPECT_EQ(slice.count, slice.size / kFp32Size);
        }
    }

    // 以给定的 drain 支持标志走一遍 DPU 线程新路径，断言握手、传输与切片
    void CheckDpuThreadPath(bool isDrainSupported)
    {
        InsTempAllGatherRHDDPU tpl;
        SetupTemplate(tpl, 0, MakeRankIds(kRankSize));
        const OpParam param = MakeFp32OpParam();
        const TemplateDataParams params = MakeParams();
        TemplateResource resource = MakeDpuThreadResource(isDrainSupported);
        ResetStubState();
        ArmShmemForbidden();

        // (1) 共享内存指针为空也能成功
        const HcclResult ret = tpl.KernelRun(param, params, resource);
        DisarmShmemForbidden();
        EXPECT_EQ(ret, HCCL_SUCCESS);

        // 老路径的 batch 窗口未打开
        EXPECT_EQ(BatchModeCounts().startCount, 0u);
        EXPECT_EQ(BatchModeCounts().endCount, 0u);

        // 2^ 幂 rankSize：PRE/POST 为空步骤，仅 MAIN 步产生传输；传输次数 = 步数 × repeatNum
        const u32 transferNum = GetRhdStepNum(kRankSize) * static_cast<u32>(params.repeatNum);
        const std::vector<DpuTransferCall>& transfers = DpuTransferCalls();
        ASSERT_EQ(transfers.size(), static_cast<size_t>(transferNum));
        u64 sliceTotal = 0;
        for (const DpuTransferCall& call : transfers) {
            // (3) 传输投递到 DPU 线程，drain 支持标志等于资源中的值
            EXPECT_EQ(call.thread, kDpuThread);
            EXPECT_EQ(call.isDrainSupported, isDrainSupported);
            // (4) 四张切片表均按 FP32 折算元素数
            ExpectFp32Slices(call.txSrcSlices);
            ExpectFp32Slices(call.txDstSlices);
            ExpectFp32Slices(call.rxSrcSlices);
            ExpectFp32Slices(call.rxDstSlices);
            sliceTotal += call.txSrcSlices.size() + call.txDstSlices.size() + call.rxSrcSlices.size()
                          + call.rxDstSlices.size();
        }
        ASSERT_GT(sliceTotal, 0u);

        // (2) 时序：预拷贝 → 开工握手 → 传输 → 完工握手 → 收尾回搬
        std::vector<DpuThreadEvent> expected;
        expected.insert(expected.end(), static_cast<size_t>(params.repeatNum), DpuThreadEvent::kLocalCopy);
        expected.push_back(DpuThreadEvent::kNotifyRecord);
        expected.push_back(DpuThreadEvent::kNotifyWait);
        expected.insert(expected.end(), static_cast<size_t>(transferNum), DpuThreadEvent::kDpuTransfer);
        expected.push_back(DpuThreadEvent::kNotifyRecord);
        expected.push_back(DpuThreadEvent::kNotifyWait);
        expected.insert(expected.end(), static_cast<size_t>(params.repeatNum * kRankSize), DpuThreadEvent::kLocalCopy);
        EXPECT_EQ(DpuThreadEvents(), expected);

        // 开工固定 (main→dpu, HOST_DPU_THREAD_NOTIFY_IDX)，完工固定 (dpu→main, dpuThreadNotifyIdxOnMain)
        const std::vector<NotifyRecordCall>& records = NotifyRecordCalls();
        ASSERT_EQ(records.size(), 2u);
        EXPECT_EQ(records[0].thread, kMainThread);
        EXPECT_EQ(records[0].dstThread, kDpuThread);
        EXPECT_EQ(records[0].notifyIdx, HOST_DPU_THREAD_NOTIFY_IDX);
        EXPECT_EQ(records[1].thread, kDpuThread);
        EXPECT_EQ(records[1].dstThread, kMainThread);
        EXPECT_EQ(records[1].notifyIdx, resource.dpuThreadNotifyIdxOnMain);

        const std::vector<NotifyWaitCall>& waits = NotifyWaitCalls();
        ASSERT_EQ(waits.size(), 2u);
        EXPECT_EQ(waits[0].thread, kDpuThread);
        EXPECT_EQ(waits[0].notifyIdx, HOST_DPU_THREAD_NOTIFY_IDX);
        EXPECT_EQ(waits[1].thread, kMainThread);
        EXPECT_EQ(waits[1].notifyIdx, resource.dpuThreadNotifyIdxOnMain);
        // 握手超时取 ExecTimeoutManager 现值
        const u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
        EXPECT_EQ(waits[0].timeOut, execTimeout);
        EXPECT_EQ(waits[1].timeOut, execTimeout);
    }

    TEST(AllGatherRhdDpuTest, DpuThreadPathIssuesHandshakeWithoutShmem) { CheckDpuThreadPath(true); }

    TEST(AllGatherRhdDpuTest, DpuThreadPathPassesDrainFlagFalse) { CheckDpuThreadPath(false); }

} // namespace
} // namespace ag_rhd_ut

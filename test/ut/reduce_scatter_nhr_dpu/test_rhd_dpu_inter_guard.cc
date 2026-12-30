/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// RS RHD DPU inter 模板的 host 侧用例：DPUKernelRun 入口防御校验与步骤表长度；DPU 线程新路径的逐步握手
// （主流与 DPU 线程两个队列的命令序列、零字节步、drain 标志）与未置位时的老路径分流。

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "exec_timeout_manager.h"
#include "ins_temp_reduce_scatter_rhd_dpu_inter.h"
#include "nhr_test_access.h"
#include "template_utils.h"

namespace rhd_dpu_inter_ut {
namespace {

    using namespace ops_hccl;
    using nhr_ut::DpuBatchTransferCall;
    using nhr_ut::DpuBatchTransferCalls;
    using nhr_ut::QueueCmd;
    using nhr_ut::QueueCommand;
    using nhr_ut::QueueCommands;
    using nhr_ut::ShmemPathCalls;

    // 构造能通过 DPUKernelRun 前段校验（subCommRanks/rankSize/GetAlgRank/allRank*/dataType）的最小入参
    TemplateDataParams MakeParams(u32 rankSize)
    {
        TemplateDataParams params;
        params.dataType = HCCL_DATA_TYPE_FP16; // DATATYPE_SIZE_TABLE[FP16]=2，非 0
        params.allRankSliceSize.assign(rankSize, 16);
        params.allRankDispls.resize(rankSize);
        for (u32 i = 0; i < rankSize; ++i) {
            params.allRankDispls[i] = static_cast<u64>(i) * 32;
        }
        params.allRankProcessedDataCount.assign(rankSize, 4);
        params.rhdStepCnt = 0;
        params.rhdStepIdx = 0;
        return params;
    }

    std::vector<std::vector<u32>> MakeSubCommRanks(u32 rankSize)
    {
        std::vector<u32> rankIds(rankSize);
        for (u32 i = 0; i < rankSize; ++i) {
            rankIds[i] = i;
        }
        return {rankIds};
    }

    // 到指定对端的一条合法 host RoCE 通道
    ChannelInfo MakeLink(u32 peerRank)
    {
        ChannelInfo link;
        link.isValid = true;
        link.remoteRank = peerRank;
        link.handle = 0x1100 + peerRank;
        link.locationType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
        link.protocol = CommProtocol::COMM_PROTOCOL_ROCE;
        link.remoteCclMem.addr = reinterpret_cast<void*>(0x9000 + peerRank * 0x1000);
        return link;
    }

    // rankSize=2（2 次幂）本地步骤表长度 = 1（仅 1 个 MAIN 步，无 PRE/POST）
    TEST(RhdDpuInterGuardTest, StepCntZeroIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        params.rhdStepCnt = 0;
        params.rhdStepIdx = 0;
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(2)), HCCL_E_PARA);
    }

    // subCommRanks 外层为空 / 首层为空：入口两条独立防御
    TEST(RhdDpuInterGuardTest, EmptySubCommIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, {}), HCCL_E_PARA);
        std::vector<std::vector<u32>> emptyInner = {{}};
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, emptyInner), HCCL_E_PARA);
    }

    // rankSize<2：单 rank 子通信域（N==1 由 AICPU 侧拦截，DPU 侧防御报 E_PARA）
    TEST(RhdDpuInterGuardTest, SingleRankSubCommIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(1);
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(1)), HCCL_E_PARA);
    }

    // allRank 三向量等长 = rankSize 契约（需求 5.2 变长分片唯一强制点）：任一向量短缺即拒
    TEST(RhdDpuInterGuardTest, AllRankVectorLengthMismatchIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        params.rhdStepCnt = 1;
        params.rhdStepIdx = 0;
        params.allRankSliceSize.resize(1); // rankSize-1
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(2)), HCCL_E_PARA);

        TemplateDataParams params2 = MakeParams(2);
        params2.rhdStepCnt = 1;
        params2.rhdStepIdx = 0;
        params2.allRankDispls.resize(1);
        EXPECT_EQ(tpl.DPUKernelRun(params2, {}, 0, MakeSubCommRanks(2)), HCCL_E_PARA);

        TemplateDataParams params3 = MakeParams(2);
        params3.rhdStepCnt = 1;
        params3.rhdStepIdx = 0;
        params3.allRankProcessedDataCount.resize(1);
        EXPECT_EQ(tpl.DPUKernelRun(params3, {}, 0, MakeSubCommRanks(2)), HCCL_E_PARA);
    }

    // dataType 越界（RESERVED 及以上）：查表前的显式拦截，防御分支确定可达
    TEST(RhdDpuInterGuardTest, InvalidDataTypeIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        params.rhdStepCnt = 1;
        params.rhdStepIdx = 0;
        params.dataType = HCCL_DATA_TYPE_RESERVED;
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(2)), HCCL_E_PARA);
    }

    TEST(RhdDpuInterGuardTest, StepIdxOutOfRangeIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        params.rhdStepCnt = 2;
        params.rhdStepIdx = 2; // rhdStepIdx >= rhdStepCnt
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(2)), HCCL_E_PARA);
    }

    TEST(RhdDpuInterGuardTest, StepTableLengthMismatchIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        // rankSize=2 本地步骤表长度 = 1；rhdStepCnt 填 3 与本地重算表长不符 → HCCL_E_INTERNAL
        params.rhdStepCnt = 3;
        params.rhdStepIdx = 0;
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(2)), HCCL_E_INTERNAL);
    }

    // 正路：游标与表长均一致时防御校验全过，随后按老路径口径调用单步搬运（线程句柄 0、不支持 drain）
    TEST(RhdDpuInterGuardTest, ValidCursorAndTablePasses)
    {
        nhr_ut::ResetStubState();
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        params.rhdStepCnt = 1; // 与本地步骤表长度一致
        params.rhdStepIdx = 0;
        std::map<u32, std::vector<ChannelInfo>> channels;
        channels[1] = {MakeLink(1)}; // rankSize=2 唯一主体步的对端
        EXPECT_EQ(tpl.DPUKernelRun(params, channels, 0, MakeSubCommRanks(2)), HCCL_SUCCESS);

        ASSERT_EQ(DpuBatchTransferCalls().size(), 1u);
        EXPECT_EQ(DpuBatchTransferCalls()[0].thread, 0u);
        EXPECT_FALSE(DpuBatchTransferCalls()[0].isDrainSupported);
    }

    // 对端通道缺失：单步搬运前的链路校验拒绝执行
    TEST(RhdDpuInterGuardTest, MissingPeerChannelIsRejected)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        TemplateDataParams params = MakeParams(2);
        params.rhdStepCnt = 1;
        params.rhdStepIdx = 0;
        EXPECT_EQ(tpl.DPUKernelRun(params, {}, 0, MakeSubCommRanks(2)), HCCL_E_INTERNAL);
    }

    // 步骤表构造层（本地步骤表长度，自文档化 mismatch 断言的口径）：
    // rankSize=2 → 1（仅 MAIN）；rankSize=3 → PRE + MAIN + POST = 3；skipPost=true（rankSize=3 代表）→ 去 POST = 2
    TEST(RhdDpuInterGuardTest, FlatStepTableLength)
    {
        std::vector<RhdStepInfo> steps;
        ASSERT_EQ(InsTempReduceScatterRhdDpuInter::BuildRhdFlatSteps(2, 0, false, steps), HCCL_SUCCESS);
        EXPECT_EQ(steps.size(), 1u);

        steps.clear();
        ASSERT_EQ(InsTempReduceScatterRhdDpuInter::BuildRhdFlatSteps(3, 0, false, steps), HCCL_SUCCESS);
        EXPECT_EQ(steps.size(), 3u);

        steps.clear();
        ASSERT_EQ(InsTempReduceScatterRhdDpuInter::BuildRhdFlatSteps(3, 0, true, steps), HCCL_SUCCESS);
        EXPECT_EQ(steps.size(), 2u);
    }

    // 被合并方分支（rankSize=3、myAlgRank=1：inPart1 且非代表）：跳过 MAIN 步，表 = PRE + POST = 2，
    // 首尾相位固定；skipPost=true 时再去 POST → 仅 PRE = 1。isMergedParty 判反/漏判时两侧表长
    // 不一致将由 DPUKernelRun 以 E_INTERNAL 暴露，此处直接钉死被合并方表形
    TEST(RhdDpuInterGuardTest, FlatStepTableMergedParty)
    {
        std::vector<RhdStepInfo> steps;
        ASSERT_EQ(InsTempReduceScatterRhdDpuInter::BuildRhdFlatSteps(3, 1, false, steps), HCCL_SUCCESS);
        EXPECT_EQ(steps.size(), 2u);
        EXPECT_EQ(steps.front().phase, RhdPhase::PRE);
        EXPECT_EQ(steps.back().phase, RhdPhase::POST);

        steps.clear();
        ASSERT_EQ(InsTempReduceScatterRhdDpuInter::BuildRhdFlatSteps(3, 1, true, steps), HCCL_SUCCESS);
        EXPECT_EQ(steps.size(), 1u);
        EXPECT_EQ(steps.front().phase, RhdPhase::PRE);
    }

    // ===== DPU 线程新路径 =====

    constexpr ThreadHandle kMainThread = 1;
    constexpr ThreadHandle kDpuThread = 42; // 取非 0 值，与老路径的默认线程句柄区分
    constexpr u32 kNotifyIdxOnMain = 5;     // 完工通知索引取非 0 值，与开工索引区分
    constexpr u32 kExecTimeout = 4321;      // 握手超时的来源，与老路径的 opConfig 超时不同
    constexpr u32 kOpConfigTimeout = 7;
    constexpr u64 kSliceSize = 16;
    constexpr u64 kFp16Size = 2;

    // rankSize=3 的代表（algRank 0）：步骤表为 前处理 + 主体步 + 后处理，共 3 步
    constexpr u32 kRepRankSize = 3;
    constexpr u32 kRepStepCnt = 3;
    // rankSize=8：步骤表为 3 个主体步，每步接收后都做本地归约
    constexpr u32 kMainStepRankSize = 8;
    constexpr u32 kMainStepCnt = 3;

    using Names = std::vector<std::string>;

    OpParam MakeOpParam()
    {
        OpParam param;
        std::snprintf(param.algTag, sizeof(param.algTag), "%s", "rhd_dpu_inter_ut_tag");
        param.reduceType = HCCL_REDUCE_SUM;
        param.DataDes.dataType = HCCL_DATA_TYPE_FP16;
        param.opConfig.execTimeout = kOpConfigTimeout;
        return param;
    }

    // 均匀的 16 字节份额；输入、输出与 ccl 缓冲区基址互不相同，镜像与终态回搬都会下发拷贝
    TemplateDataParams MakeUniformParams(u32 rankSize)
    {
        TemplateDataParams params;
        params.count = kSliceSize / kFp16Size;
        params.sliceSize = kSliceSize;
        params.inputSliceStride = kSliceSize;
        params.outputSliceStride = kSliceSize;
        params.repeatNum = 1;
        params.inputRepeatStride = kSliceSize * rankSize;
        params.outputRepeatStride = kSliceSize;
        params.buffInfo.inputPtr = reinterpret_cast<void*>(0x2000);
        params.buffInfo.outputPtr = reinterpret_cast<void*>(0x3000);
        params.buffInfo.hcclBuff.addr = reinterpret_cast<void*>(0x5000);
        params.buffInfo.hcclBuff.size = 4096;
        return params;
    }

    // 运行资源：单主流，每个对端一条 host RoCE 通道；DPU 线程新路径不使用共享内存
    TemplateResource MakeResource(u32 rankSize, bool dpuThreadEnabled, bool isDrainSupported)
    {
        TemplateResource resource;
        resource.threads = {kMainThread};
        resource.isDpuThreadEnabled = dpuThreadEnabled;
        resource.dpuThread = kDpuThread;
        resource.dpuThreadNotifyIdxOnMain = kNotifyIdxOnMain;
        resource.isHcommChannelDrainSupported = isDrainSupported;
        if (!dpuThreadEnabled) {
            resource.npu2DpuShmemPtr = reinterpret_cast<void*>(0x4000);
            resource.dpu2NpuShmemPtr = reinterpret_cast<void*>(0x6000);
        }
        for (u32 rank = 1; rank < rankSize; rank++) {
            resource.channels[rank] = {MakeLink(rank)};
        }
        return resource;
    }

    // 直接驱动 RunStepsNewPath 的模板状态：步骤表与布局成员按 KernelRun 入口的口径构建，份额表可非均匀
    InsTempReduceScatterRhdDpuInter MakeStepTemplate(const std::vector<u64>& shares)
    {
        InsTempReduceScatterRhdDpuInter tpl;
        const u32 rankSize = static_cast<u32>(shares.size());
        std::vector<u32> ranks(rankSize);
        u64 totalBytes = 0;
        for (u32 rank = 0; rank < rankSize; rank++) {
            ranks[rank] = rank;
            totalBytes += shares[rank];
        }
        tpl.myRank_ = 0;
        tpl.subCommRanks_ = {ranks};
        tpl.templateRankSize_ = rankSize;
        tpl.myAlgIdx_ = 0;
        tpl.reduceOp_ = HCCL_REDUCE_SUM;
        tpl.dataType_ = HCCL_DATA_TYPE_FP16;
        tpl.dataTypeSize_ = kFp16Size;
        tpl.tempAlgParams_.repeatNum = 1;
        tpl.tempAlgParams_.buffInfo.hcclBuff.addr = reinterpret_cast<void*>(0x5000);
        tpl.accRegionBytes_ = totalBytes;
        EXPECT_EQ(CalcRhdPart1Info(rankSize, 0, INVALID_VALUE_RANKID, tpl.part1Info_), HCCL_SUCCESS);
        EXPECT_EQ(InsTempReduceScatterRhdDpuInter::BuildRhdFlatSteps(rankSize, 0, false, tpl.flatSteps_), HCCL_SUCCESS);
        EXPECT_EQ(RhdBuildUnitSizes(rankSize, shares, tpl.unitSizes_), HCCL_SUCCESS);
        return tpl;
    }

    // 指定线程队列上的命令序列（命令名），按入队顺序
    std::vector<std::string> CommandNamesOnThread(ThreadHandle thread)
    {
        std::vector<std::string> names;
        for (const QueueCommand& command : QueueCommands()) {
            if (command.thread != thread) {
                continue;
            }
            switch (command.cmd) {
                case QueueCmd::kLocalCopy:
                    names.push_back("Copy");
                    break;
                case QueueCmd::kLocalReduce:
                    names.push_back("Reduce");
                    break;
                case QueueCmd::kNotifyRecord:
                    names.push_back("Record");
                    break;
                case QueueCmd::kNotifyWait:
                    names.push_back("Wait");
                    break;
                case QueueCmd::kDpuTransfer:
                    names.push_back("Transfer");
                    break;
            }
        }
        return names;
    }

    // 握手实参：每步开工信号（主流→DPU 线程，索引 0）、就位等待（DPU 线程，索引 0），
    // 完工信号（DPU 线程→主流，dpuThreadNotifyIdxOnMain）、完工等待（主流，同索引）
    void ExpectHandshake(u32 stepCnt)
    {
        const std::vector<nhr_ut::NotifyRecordCall>& records = nhr_ut::NotifyRecordCalls();
        const std::vector<nhr_ut::NotifyWaitCall>& waits = nhr_ut::NotifyWaitCalls();
        ASSERT_EQ(records.size(), 2u * stepCnt);
        ASSERT_EQ(waits.size(), 2u * stepCnt);
        for (u32 step = 0; step < stepCnt; step++) {
            const nhr_ut::NotifyRecordCall& start = records[2 * step];
            const nhr_ut::NotifyRecordCall& done = records[2 * step + 1];
            EXPECT_EQ(start.thread, kMainThread);
            EXPECT_EQ(start.dstThread, kDpuThread);
            EXPECT_EQ(start.notifyIdx, HOST_DPU_THREAD_NOTIFY_IDX);
            EXPECT_EQ(done.thread, kDpuThread);
            EXPECT_EQ(done.dstThread, kMainThread);
            EXPECT_EQ(done.notifyIdx, kNotifyIdxOnMain);
            EXPECT_EQ(waits[2 * step].thread, kDpuThread);
            EXPECT_EQ(waits[2 * step].notifyIdx, HOST_DPU_THREAD_NOTIFY_IDX);
            EXPECT_EQ(waits[2 * step + 1].thread, kMainThread);
            EXPECT_EQ(waits[2 * step + 1].notifyIdx, kNotifyIdxOnMain);
            // 超时取 ExecTimeoutManager 现值，而非 opConfig.execTimeout
            EXPECT_EQ(waits[2 * step].timeOut, kExecTimeout);
            EXPECT_EQ(waits[2 * step + 1].timeOut, kExecTimeout);
        }
    }

    // 每次搬运都投递到 DPU 线程，drain 支持标志等于资源中的值
    void ExpectTransfersOnDpuThread(size_t count, bool isDrainSupported)
    {
        ASSERT_EQ(DpuBatchTransferCalls().size(), count);
        for (const DpuBatchTransferCall& call : DpuBatchTransferCalls()) {
            EXPECT_EQ(call.thread, kDpuThread);
            EXPECT_EQ(call.isDrainSupported, isDrainSupported);
        }
    }

    // 全程不走共享内存老路径：无请求/响应、无线程同步、无 batch/eager 切换
    void ExpectNoShmemPrimitive()
    {
        EXPECT_EQ(ShmemPathCalls().sendRequest, 0u);
        EXPECT_EQ(ShmemPathCalls().waitResponse, 0u);
        EXPECT_EQ(ShmemPathCalls().threadSynchronize, 0u);
        EXPECT_EQ(nhr_ut::BatchModeCounts().startCount, 0u);
        EXPECT_EQ(nhr_ut::BatchModeCounts().endCount, 0u);
    }

    class RhdDpuInterDpuThreadPathTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            nhr_ut::ResetStubState();
            ExecTimeoutManager::Instance().SetExecTimeout(kExecTimeout);
        }

        // 用例中途失败退出时也要解除老路径禁令、恢复默认超时，避免影响后续用例
        void TearDown() override
        {
            nhr_ut::SetShmemPathForbidden(false);
            ExecTimeoutManager::Instance().SetExecTimeout(CUSTOM_TIMEOUT);
        }

        // 以 rankSize=3 的代表跑一遍 KernelRun；期间共享内存老路径的原语被调用即判失败
        HcclResult RunKernelRunWithShmemForbidden(TemplateResource& resource)
        {
            const OpParam param = MakeOpParam();
            InsTempReduceScatterRhdDpuInter tpl(param, 0, MakeSubCommRanks(kRepRankSize));
            nhr_ut::SetShmemPathForbidden(true);
            const HcclResult ret = tpl.KernelRun(param, MakeUniformParams(kRepRankSize), resource);
            nhr_ut::SetShmemPathForbidden(false); // 先解除禁令，再做断言
            return ret;
        }

        // 新路径经 KernelRun 的全部断言
        void CheckKernelRunDpuThreadPath(bool isDrainSupported)
        {
            TemplateResource resource = MakeResource(kRepRankSize, true, isDrainSupported);
            EXPECT_EQ(RunKernelRunWithShmemForbidden(resource), HCCL_SUCCESS);
            ExpectNoShmemPrimitive();
            ExpectHandshake(kRepStepCnt);
            ExpectTransfersOnDpuThread(kRepStepCnt, isDrainSupported);

            // 主流：3 个 rank 的镜像拷贝 → 每步「开工信号、完工等待、本地归约」→ 1 次终态回搬。
            // 后处理步只覆盖写对端，不做本地归约
            const Names expectedMain = {"Copy",   "Copy", "Copy",   "Record", "Wait", "Reduce",
                                        "Record", "Wait", "Reduce", "Record", "Wait", "Copy"};
            EXPECT_EQ(CommandNamesOnThread(kMainThread), expectedMain);
            // DPU 线程：每步「就位等待、搬运、完工信号」
            const Names expectedDpu
                = {"Wait", "Transfer", "Record", "Wait", "Transfer", "Record", "Wait", "Transfer", "Record"};
            EXPECT_EQ(CommandNamesOnThread(kDpuThread), expectedDpu);

            // dataType 按真实类型回填：FP16 切片的元素数 = 字节数 / 2
            ASSERT_EQ(DpuBatchTransferCalls().size(), kRepStepCnt);
            const DpuBatchTransferCall& preStep = DpuBatchTransferCalls()[0];
            EXPECT_EQ(preStep.txSliceNum, 0u);
            EXPECT_EQ(preStep.rxSrcSize, kRepRankSize * kSliceSize);
            EXPECT_EQ(preStep.rxSrcCount, kRepRankSize * kSliceSize / kFp16Size);
            const DpuBatchTransferCall& mainStep = DpuBatchTransferCalls()[1];
            EXPECT_EQ(mainStep.txSrcCount, kSliceSize / kFp16Size);
            EXPECT_EQ(mainStep.rxSrcSize, 2 * kSliceSize);
            EXPECT_EQ(mainStep.rxSrcCount, 2 * kSliceSize / kFp16Size);
            const DpuBatchTransferCall& postStep = DpuBatchTransferCalls()[2];
            EXPECT_EQ(postStep.txSrcSize, kSliceSize);
            EXPECT_EQ(postStep.txSrcCount, kSliceSize / kFp16Size);
            EXPECT_EQ(postStep.rxSliceNum, 0u);
        }

        // 直接驱动 RunStepsNewPath；期间共享内存老路径的原语被调用即判失败
        HcclResult RunStepsNewPath(const std::vector<u64>& shares, bool isDrainSupported)
        {
            TemplateDataParams params;
            params.dataType = HCCL_DATA_TYPE_FP16;
            params.allRankSliceSize = shares;
            params.repeatNum = 1;
            params.buffInfo.hcclBuff.addr = reinterpret_cast<void*>(0x5000);
            InsTempReduceScatterRhdDpuInter tpl = MakeStepTemplate(shares);
            TemplateResource resource = MakeResource(static_cast<u32>(shares.size()), true, isDrainSupported);
            nhr_ut::SetShmemPathForbidden(true);
            const HcclResult ret = tpl.RunStepsNewPath(params, resource);
            nhr_ut::SetShmemPathForbidden(false); // 先解除禁令，再做断言
            return ret;
        }
    };

    // 新路径逐步握手：每步主流「开工信号 → 完工等待 → 本地归约」，DPU 线程「就位等待 → 搬运 → 完工信号」；
    // 零字节步不发搬运，两个队列上的握手命令与其他步相同
    TEST_F(RhdDpuInterDpuThreadPathTest, DpuThreadPathRunsHandshakePerStepBeforeLocalReduce)
    {
        // 3 个主体步：主流序列严格为 Record → Wait → Reduce，重复 3 次
        const std::vector<u64> uniformShares(kMainStepRankSize, kSliceSize);
        EXPECT_EQ(RunStepsNewPath(uniformShares, true), HCCL_SUCCESS);
        ExpectNoShmemPrimitive();
        ExpectHandshake(kMainStepCnt);
        ExpectTransfersOnDpuThread(kMainStepCnt, true);
        const Names expectedMain = {"Record", "Wait", "Reduce", "Record", "Wait", "Reduce", "Record", "Wait", "Reduce"};
        EXPECT_EQ(CommandNamesOnThread(kMainThread), expectedMain);
        const Names expectedDpu
            = {"Wait", "Transfer", "Record", "Wait", "Transfer", "Record", "Wait", "Transfer", "Record"};
        EXPECT_EQ(CommandNamesOnThread(kDpuThread), expectedDpu);

        // 3 步中后处理步的份额为零：搬运只有 2 次，该步不做本地归约，握手命令不变
        nhr_ut::ResetStubState();
        EXPECT_EQ(RunStepsNewPath({kSliceSize, 0, kSliceSize}, true), HCCL_SUCCESS);
        ExpectNoShmemPrimitive();
        ExpectHandshake(kRepStepCnt);
        ExpectTransfersOnDpuThread(2u, true);
        const Names expectedMainWithZeroStep
            = {"Record", "Wait", "Reduce", "Record", "Wait", "Reduce", "Record", "Wait"};
        EXPECT_EQ(CommandNamesOnThread(kMainThread), expectedMainWithZeroStep);
        const Names expectedDpuWithZeroStep
            = {"Wait", "Transfer", "Record", "Wait", "Transfer", "Record", "Wait", "Record"};
        EXPECT_EQ(CommandNamesOnThread(kDpuThread), expectedDpuWithZeroStep);
    }

    // drain 支持标志为 false 时原样透传给搬运
    TEST_F(RhdDpuInterDpuThreadPathTest, DpuThreadPathPassesDrainFlagFalse)
    {
        const std::vector<u64> uniformShares(kMainStepRankSize, kSliceSize);
        EXPECT_EQ(RunStepsNewPath(uniformShares, false), HCCL_SUCCESS);
        ExpectTransfersOnDpuThread(kMainStepCnt, false);
    }

    TEST_F(RhdDpuInterDpuThreadPathTest, KernelRunDpuThreadPathSkipsShmemPrimitives)
    {
        CheckKernelRunDpuThreadPath(true);
    }

    TEST_F(RhdDpuInterDpuThreadPathTest, KernelRunDpuThreadPathPassesDrainFlagFalse)
    {
        CheckKernelRunDpuThreadPath(false);
    }

    // 未置位 isDpuThreadEnabled 时走老路径：每步一次共享内存请求/响应与线程同步，不发生握手与 DPU 线程搬运
    TEST_F(RhdDpuInterDpuThreadPathTest, KernelRunWithoutDpuThreadFlagTakesOldPath)
    {
        const OpParam param = MakeOpParam();
        InsTempReduceScatterRhdDpuInter tpl(param, 0, MakeSubCommRanks(kRepRankSize));
        TemplateResource resource = MakeResource(kRepRankSize, false, false);

        EXPECT_EQ(tpl.KernelRun(param, MakeUniformParams(kRepRankSize), resource), HCCL_SUCCESS);

        EXPECT_EQ(ShmemPathCalls().sendRequest, kRepStepCnt);
        EXPECT_EQ(ShmemPathCalls().waitResponse, kRepStepCnt);
        EXPECT_EQ(ShmemPathCalls().threadSynchronize, kRepStepCnt + 1); // 交换段前一次，之后每步一次
        EXPECT_EQ(nhr_ut::BatchModeCounts().endCount, 1u);
        EXPECT_EQ(nhr_ut::BatchModeCounts().startCount, 1u);
        EXPECT_TRUE(DpuBatchTransferCalls().empty());
        EXPECT_TRUE(nhr_ut::NotifyRecordCalls().empty());
        EXPECT_TRUE(nhr_ut::NotifyWaitCalls().empty());
        EXPECT_TRUE(CommandNamesOnThread(kDpuThread).empty());
    }

} // namespace
} // namespace rhd_dpu_inter_ut

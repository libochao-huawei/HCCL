/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Send/Recv 执行器防御性校验 UT：
// 1) dataType 不在产品合法集合（RESERVED、保留 gap 13、负值、越界值）时在入口返回 HCCL_E_PARA，
//    不进入查表/除法；
// 2) maxLoopTransCount_ / maxRoundTransferSize 为 0 时返回 HCCL_E_INTERNAL，
//    避免除零或 while (resDataSize > 0) 死循环。

#include <gtest/gtest.h>

#include "alg_env_config.h"
#include "coll_alg_v2_exec_registry.h"
#include "ins_recv_executor.h"
#include "ins_send_executor.h"
#include "ins_temp_recv_dpu.h"
#include "ins_temp_send_dpu.h"
#include "ins_v2_recv_sole_executor.h"
#include "ins_v2_send_sole_executor.h"
#include "op_common.h"

namespace ops_hccl {

// RHD 的 cost 接口依赖选路配置，本测试直接通过注册名创建执行器。
std::string GetEnv(std::string) { return {}; }

HcclResult HcclGetHcclAlgo(HcclComm, std::string& config)
{
    config.clear();
    return HCCL_SUCCESS;
}

HcclResult GetUbMultiChannelNum(HcclComm, u32& multiChannelNum)
{
    multiChannelNum = 1;
    return HCCL_SUCCESS;
}

namespace {

    // InsSendExecutor/InsRecvExecutor 的 OrchestrateOpbase 为 protected，测试子类仅做可见性提升。
    class TestableInsSendExecutor : public InsSendExecutor {
    public:
        using InsSendExecutor::OrchestrateOpbase;

        void SetDataTypeSize(u64 size) { dataTypeSize_ = size; }
    };

    class TestableInsRecvExecutor : public InsRecvExecutor {
    public:
        using InsRecvExecutor::OrchestrateOpbase;

        void SetDataTypeSize(u64 size) { dataTypeSize_ = size; }
    };

    // V2 sole executor 走 Orchestrate 前置的线程/通道校验，构造最小可用 resCtx。
    AlgResourceCtxSerializable MakeSoleResCtx(u32 myRank, u32 remoteRank)
    {
        AlgResourceCtxSerializable resCtx;
        resCtx.topoInfo.userRank = myRank;
        resCtx.threads.push_back(0);
        resCtx.algHierarchyInfo.infos.resize(1);
        resCtx.channels.resize(1);
        ChannelInfo channel;
        channel.remoteRank = remoteRank;
        resCtx.channels[0].push_back(channel);
        return resCtx;
    }

    OpParam MakeP2pParam(u32 remoteRank, HcclDataType dataType, u64 count = 1)
    {
        OpParam param;
        param.sendRecvRemoteRank = remoteRank;
        param.DataDes.dataType = dataType;
        param.DataDes.count = count;
        return param;
    }

    // 非法 dataType 覆盖：RESERVED、保留 gap(13)、负值（不得作为 size 表下标）、
    // 超出 size 表有效区间的值。旧判定（上界 + 表项非 0）会放行 13 且对负值越界查表。
    const HcclDataType INVALID_DATA_TYPES[] = {
        HCCL_DATA_TYPE_RESERVED,
        static_cast<HcclDataType>(13),
        static_cast<HcclDataType>(-1),
        static_cast<HcclDataType>(18),
    };

    TEST(ExecutorGuardTest, InsSendExecutorRejectsInvalidDataType)
    {
        TestableInsSendExecutor executor;
        for (HcclDataType dataType : INVALID_DATA_TYPES) {
            SCOPED_TRACE(static_cast<int>(dataType));
            OpParam param = MakeP2pParam(1, dataType);
            EXPECT_EQ(executor.Orchestrate(param, AlgResourceCtxSerializable{}), HCCL_E_PARA);
        }
    }

    TEST(ExecutorGuardTest, InsRecvExecutorRejectsInvalidDataType)
    {
        TestableInsRecvExecutor executor;
        for (HcclDataType dataType : INVALID_DATA_TYPES) {
            SCOPED_TRACE(static_cast<int>(dataType));
            OpParam param = MakeP2pParam(1, dataType);
            EXPECT_EQ(executor.Orchestrate(param, AlgResourceCtxSerializable{}), HCCL_E_PARA);
        }
    }

    TEST(ExecutorGuardTest, V2SendSoleExecutorRejectsInvalidDataType)
    {
        InsV2SendSoleExecutor<InsTempSendDpu> executor;
        for (HcclDataType dataType : INVALID_DATA_TYPES) {
            SCOPED_TRACE(static_cast<int>(dataType));
            OpParam param = MakeP2pParam(1, dataType);
            EXPECT_EQ(executor.Orchestrate(param, AlgResourceCtxSerializable{}), HCCL_E_PARA);
        }
    }

    TEST(ExecutorGuardTest, V2RecvSoleExecutorRejectsInvalidDataType)
    {
        InsV2RecvSoleExecutor<InsTempRecvDpu> executor;
        for (HcclDataType dataType : INVALID_DATA_TYPES) {
            SCOPED_TRACE(static_cast<int>(dataType));
            OpParam param = MakeP2pParam(1, dataType);
            EXPECT_EQ(executor.Orchestrate(param, AlgResourceCtxSerializable{}), HCCL_E_PARA);
        }
    }

    TEST(ExecutorGuardTest, InsSendExecutorRejectsZeroLoopTransCount)
    {
        TestableInsSendExecutor executor;
        executor.SetDataTypeSize(1);
        OpParam param;
        AlgResourceCtxSerializable resCtx;
        ChannelInfo channel;
        channel.remoteCclMem.size = 0; // maxLoopTransSize_ = min(UB_MAX_DATA_SIZE, 0) = 0

        EXPECT_EQ(executor.OrchestrateOpbase(param, resCtx, {}, {channel}), HCCL_E_INTERNAL);
    }

    TEST(ExecutorGuardTest, InsRecvExecutorRejectsZeroLoopTransCount)
    {
        TestableInsRecvExecutor executor;
        executor.SetDataTypeSize(1);
        OpParam param;
        AlgResourceCtxSerializable resCtx;
        ChannelInfo channel;
        channel.remoteCclMem.size = 0;

        EXPECT_EQ(executor.OrchestrateOpbase(param, resCtx, {}, {channel}), HCCL_E_INTERNAL);
    }

    TEST(ExecutorGuardTest, V2SendSoleExecutorRejectsZeroRoundTransferSize)
    {
        InsV2SendSoleExecutor<InsTempSendDpu> executor;
        OpParam param = MakeP2pParam(1, HCCL_DATA_TYPE_INT8);
        AlgResourceCtxSerializable resCtx = MakeSoleResCtx(0, 1);
        resCtx.cclMem.size = 0; // maxRoundTransferSize = (0 / 1) * 1 = 0

        EXPECT_EQ(executor.Orchestrate(param, resCtx), HCCL_E_INTERNAL);
    }

    TEST(ExecutorGuardTest, V2RecvSoleExecutorRejectsZeroRoundTransferSize)
    {
        InsV2RecvSoleExecutor<InsTempRecvDpu> executor;
        OpParam param = MakeP2pParam(1, HCCL_DATA_TYPE_INT8);
        AlgResourceCtxSerializable resCtx = MakeSoleResCtx(0, 1);
        resCtx.cclMem.size = 0;

        EXPECT_EQ(executor.Orchestrate(param, resCtx), HCCL_E_INTERNAL);
    }

    class BarrierNhrExecutorGuardTest : public testing::Test {
    protected:
        void SetUp() override
        {
            executor_ = CollAlgExecRegistryV2::Instance().GetAlgExec(
                HcclCMDType::HCCL_CMD_BARRIER, "DpuBarrierSequenceMeshNHR");
            ASSERT_NE(executor_, nullptr);
            resCtx_.topoInfo.userRank = 0;
            resCtx_.topoInfo.userRankSize = 1;
            resCtx_.algHierarchyInfo.infos = {{{0}}, {{0}}};
            resCtx_.channels.resize(2);
            resCtx_.threads.push_back(1);
        }

        std::unique_ptr<InsCollAlgBase> executor_;
        OpParam param_{};
        AlgResourceCtxSerializable resCtx_{};
    };

    TEST_F(BarrierNhrExecutorGuardTest, CalcResRejectsNullTopology)
    {
        AlgResourceRequest request{};
        EXPECT_EQ(executor_->CalcRes(nullptr, param_, nullptr, resCtx_.algHierarchyInfo, request), HCCL_E_PTR);
    }

    TEST_F(BarrierNhrExecutorGuardTest, CalcResRejectsInvalidHierarchy)
    {
        AlgResourceRequest request{};
        resCtx_.algHierarchyInfo.infos.pop_back();
        EXPECT_EQ(
            executor_->CalcRes(nullptr, param_, &resCtx_.topoInfo, resCtx_.algHierarchyInfo, request), HCCL_E_INTERNAL);

        resCtx_.algHierarchyInfo.infos.push_back({{1}});
        EXPECT_EQ(
            executor_->CalcRes(nullptr, param_, &resCtx_.topoInfo, resCtx_.algHierarchyInfo, request), HCCL_E_PARA);
    }

    TEST_F(BarrierNhrExecutorGuardTest, OrchestrateRejectsMissingLevel)
    {
        resCtx_.algHierarchyInfo.infos.pop_back();
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_INTERNAL);
    }

    TEST_F(BarrierNhrExecutorGuardTest, OrchestrateRejectsMissingChannelGroup)
    {
        resCtx_.channels.pop_back();
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_INTERNAL);
    }

    TEST_F(BarrierNhrExecutorGuardTest, OrchestrateRejectsMissingMainThread)
    {
        resCtx_.threads.clear();
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_INTERNAL);
    }

    TEST_F(BarrierNhrExecutorGuardTest, OrchestrateAcceptsSingletonLevelsWithEmptyChannelGroups)
    {
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_SUCCESS);
    }

    struct BarrierRhdExecutorCase {
        const char* algName;
        u32 levelCount;
        CommEngine engine;
    };

    class BarrierRhdExecutorGuardTest : public testing::TestWithParam<BarrierRhdExecutorCase> {
    protected:
        void SetUp() override
        {
            const auto& testCase = GetParam();
            executor_ = CollAlgExecRegistryV2::Instance().GetAlgExec(HcclCMDType::HCCL_CMD_BARRIER, testCase.algName);
            ASSERT_NE(executor_, nullptr);
            param_.engine = testCase.engine;
            resCtx_.topoInfo.userRank = 0;
            resCtx_.topoInfo.userRankSize = 1;
            resCtx_.algHierarchyInfo.infos.resize(testCase.levelCount, {{0}});
            resCtx_.channels.resize(testCase.levelCount);
            resCtx_.threads.push_back(1);
        }

        std::unique_ptr<InsCollAlgBase> executor_;
        OpParam param_{};
        AlgResourceCtxSerializable resCtx_{};
    };

    TEST_P(BarrierRhdExecutorGuardTest, RejectsMissingLevel)
    {
        AlgResourceRequest request{};
        resCtx_.algHierarchyInfo.infos.pop_back();
        EXPECT_EQ(
            executor_->CalcRes(nullptr, param_, &resCtx_.topoInfo, resCtx_.algHierarchyInfo, request), HCCL_E_INTERNAL);
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_INTERNAL);
    }

    TEST_P(BarrierRhdExecutorGuardTest, RejectsSubcommWithoutLocalRank)
    {
        AlgResourceRequest request{};
        resCtx_.algHierarchyInfo.infos.back() = {{1}};
        EXPECT_EQ(
            executor_->CalcRes(nullptr, param_, &resCtx_.topoInfo, resCtx_.algHierarchyInfo, request), HCCL_E_PARA);
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_PARA);
    }

    TEST_P(BarrierRhdExecutorGuardTest, OrchestrateRejectsMissingChannelGroup)
    {
        resCtx_.channels.pop_back();
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_INTERNAL);
    }

    TEST_P(BarrierRhdExecutorGuardTest, OrchestrateRejectsMissingMainThread)
    {
        resCtx_.threads.clear();
        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_E_INTERNAL);
    }

    TEST_P(BarrierRhdExecutorGuardTest, AcceptsSingletonLevelsWithEmptyChannelGroups)
    {
        AlgResourceRequest request{};
        ASSERT_EQ(
            executor_->CalcRes(nullptr, param_, &resCtx_.topoInfo, resCtx_.algHierarchyInfo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.channels.size(), GetParam().levelCount);
        for (const auto& channelGroup : request.channels) {
            EXPECT_TRUE(channelGroup.empty());
        }
        EXPECT_EQ(request.slaveThreadNum, 0U);
        EXPECT_EQ(request.notifyNumOnMainThread, 0U);
        EXPECT_TRUE(request.notifyNumPerThread.empty());

        EXPECT_EQ(executor_->Orchestrate(param_, resCtx_), HCCL_SUCCESS);
    }

    INSTANTIATE_TEST_SUITE_P(
        RegisteredAlgorithms, BarrierRhdExecutorGuardTest,
        testing::Values(
            BarrierRhdExecutorCase{"AicpuBarrierSequenceMeshRHD", 2, COMM_ENGINE_AICPU_TS},
            BarrierRhdExecutorCase{"AicpuBarrierSequenceMeshRHDRHD", 3, COMM_ENGINE_AICPU_TS},
            BarrierRhdExecutorCase{"DpuBarrierSequenceMeshRHD", 2, COMM_ENGINE_CPU},
            BarrierRhdExecutorCase{"DpuBarrierSequenceMeshRHDRHD", 3, COMM_ENGINE_CPU}),
        [](const testing::TestParamInfo<BarrierRhdExecutorCase>& info) {
            return std::string(info.param.algName);
        });

} // namespace
} // namespace ops_hccl

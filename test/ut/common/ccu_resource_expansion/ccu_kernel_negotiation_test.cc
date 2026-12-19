/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
 * PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * CCU 逐 kernel 资源协商 UT：直接覆盖 HcclGetChannelForCcu 与 GetAlgResWithEngine 的 CCU 回退分支
 * （ccu_resource_expansion_test 把 HcclGetChannelForCcu 整体 mock，覆盖不到）。
 */
#include <gtest/gtest.h>
#include <mockcpp/mockcpp.hpp>

#include <memory>
#include <vector>

#include "alg_param.h"
#include "hcomm_stub.h"
#include "log.h"
#include "op_common.h"
#include "securec.h"

using namespace ops_hccl;
using namespace ut_stub;

namespace ops_hccl {
// HcclGetCcuKernel 未在头文件中声明，补前置声明供 mock（实例资源申请不属于逐 kernel 协商用例）
HcclResult HcclGetCcuKernel(
    HcclComm comm, HcclOpExpansionMode opExpansionMode, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, bool allowCreateExtraIns);
} // namespace ops_hccl

class CcuKernelNegotiationTest : public testing::Test {
protected:
    void SetUp() override
    {
        errorLogCount_ = 0;
        g_resources = MockResources{};
        // 通道可查询时本次新建的通道才记入 acquiredChannels，释放路径才有通道可销毁
        g_resources.channelQuerySupported = true;
        param_.engine = COMM_ENGINE_CCU;
        param_.opType = HCCL_CMD_ALLREDUCE;
        param_.opMode = OpMode::OPBASE;
        param_.commOpExpansionMode = HCCL_OP_EXPANSION_MODE_CCU_SCHED;
        ASSERT_EQ(strcpy_s(param_.algTag, sizeof(param_.algTag), "kernel_negotiation_tag"), EOK);
        ASSERT_EQ(strcpy_s(param_.algName, sizeof(param_.algName), "KernelNegotiationAlg"), EOK);
        AddKernel(1);
        AddKernel(1);
        context_ = std::make_unique<AlgResourceCtxSerializable>();
        MOCKER(HcclGetThread).stubs().will(returnValue(HCCL_SUCCESS));
        MOCKER(HcclCheckLogLevel).stubs().will(invoke(CheckLogLevel));
    }

    void TearDown() override { GlobalMockObject::verify(); }

    // 关闭实际日志输出，同时检查代码是否进入ERROR分支。
    static bool CheckLogLevel(int logType, int)
    {
        if (logType == HCCL_LOG_ERROR) {
            ++errorLogCount_;
        }
        return false;
    }

    // 追加一个带 channelNum 条通道的 kernel
    void AddKernel(u32 channelNum)
    {
        CcuKernelInfo kernel{};
        ASSERT_EQ(strcpy_s(kernel.kernelFuncName, sizeof(kernel.kernelFuncName), "NegotiationTestKernel"), EOK);
        auto kernelArg = std::make_shared<CcuKernelArgBase>();
        kernel.setKernelArg(kernelArg);
        kernel.channels.assign(channelNum, HcclChannelDesc{});
        request_.ccuKernelInfos.push_back(kernel);
        kernelArgs_.push_back(kernelArg);
    }

    void ResetKernels()
    {
        request_.ccuKernelInfos.clear();
        kernelArgs_.clear();
    }

    HcclComm Comm() { return static_cast<HcclComm>(&commIdentity_); }

    // 经 GetAlgResWithEngine 走一次 CCU 资源分配
    HcclResult AllocWithEngine()
    {
        TopoInfoWithNetLayerDetails topo{};
        AlgHierarchyInfoForAllLevel hierarchy{};
        void* serialized = nullptr;
        uint64_t size = 0;
        return GetAlgResWithEngine(
            Comm(), param_, request_, context_, &topo, hierarchy, &serialized, size, false, ResPackGraphMode{});
    }

    inline static uint32_t errorLogCount_ = 0;

    int commIdentity_ = 0;
    OpParam param_{};
    AlgResourceRequest request_{};
    std::unique_ptr<AlgResourceCtxSerializable> context_;
    std::vector<std::shared_ptr<CcuKernelArgBase>> kernelArgs_;
};

TEST_F(CcuKernelNegotiationTest, NegotiatesPerKernelAndWritesChannelsOnSuccess)
{
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.channelAcquireCalls, 2u);
    EXPECT_EQ(g_resources.negotiationCalls, 2u);
    EXPECT_EQ(g_resources.channelDestroyCalls, 0u);
    EXPECT_EQ(request_.acquiredChannels.size(), 2u);
    ASSERT_EQ(kernelArgs_.size(), 2u);
    EXPECT_EQ(kernelArgs_[0]->channelCount, 1u);
    EXPECT_EQ(kernelArgs_[1]->channelCount, 1u);
    EXPECT_EQ(kernelArgs_[0]->channels[0], reinterpret_cast<ChannelHandle>(static_cast<uintptr_t>(1)));
    EXPECT_EQ(kernelArgs_[1]->channels[0], reinterpret_cast<ChannelHandle>(static_cast<uintptr_t>(1)));
}

TEST_F(CcuKernelNegotiationTest, StopsAtFirstKernelWhenChannelAcquireUnavailable)
{
    g_resources.channelAcquireResult = HCCL_E_UNAVAIL;
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_E_UNAVAIL);
    EXPECT_EQ(g_resources.channelAcquireCalls, 1u);
    EXPECT_EQ(g_resources.negotiationCalls, 1u);
    EXPECT_FALSE(g_resources.localResourcesAvailable);
    EXPECT_TRUE(request_.acquiredChannels.empty());
}

TEST_F(CcuKernelNegotiationTest, ReleasesAcquiredChannelsWhenNegotiationReturnsUnavailable)
{
    g_resources.negotiationResult = HCCL_E_UNAVAIL;
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_E_UNAVAIL);
    EXPECT_EQ(g_resources.negotiationCalls, 1u);
    EXPECT_EQ(g_resources.channelDestroyCalls, 1u);
    EXPECT_EQ(g_resources.destroyedChannelNum, 1u);
    EXPECT_TRUE(request_.acquiredChannels.empty());
    ASSERT_EQ(kernelArgs_.size(), 2u);
    EXPECT_EQ(kernelArgs_[0]->channelCount, 0u);
}

TEST_F(CcuKernelNegotiationTest, KeepsAcquiredChannelsWhenNegotiationReturnsError)
{
    g_resources.negotiationResult = HCCL_E_INTERNAL;
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_E_INTERNAL);
    EXPECT_EQ(g_resources.negotiationCalls, 1u);
    // 协商硬错误不在此释放通道，与算子级路径的不对称是已知取舍，原因见 HcclGetChannelForCcu 硬错误分支的注释
    EXPECT_EQ(g_resources.channelDestroyCalls, 0u);
    EXPECT_EQ(request_.acquiredChannels.size(), 1u);
    EXPECT_GT(errorLogCount_, 0u);
}

TEST_F(CcuKernelNegotiationTest, KernelWithoutChannelsStillJoinsNegotiation)
{
    ResetKernels();
    AddKernel(1);
    AddKernel(0);
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_SUCCESS);
    EXPECT_EQ(g_resources.channelAcquireCalls, 1u);
    EXPECT_EQ(g_resources.negotiationCalls, 2u);
    EXPECT_EQ(request_.acquiredChannels.size(), 1u);
    ASSERT_EQ(kernelArgs_.size(), 2u);
    EXPECT_EQ(kernelArgs_[1]->channelCount, 0u);
}

TEST_F(CcuKernelNegotiationTest, SkipsNegotiationWhenChannelDestroyUnsupported)
{
    g_resources.channelDestroySupported = false;
    g_resources.channelAcquireResult = HCCL_E_UNAVAIL;
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_E_UNAVAIL);
    EXPECT_EQ(g_resources.negotiationCalls, 0u);
}

TEST_F(CcuKernelNegotiationTest, ReturnsUnavailableWhenChannelsExceedKernelCapacity)
{
    ResetKernels();
    AddKernel(static_cast<u32>(CCU_MAX_RANK_SIZE) + 1);
    EXPECT_EQ(HcclGetChannelForCcu(Comm(), param_, request_), HCCL_E_UNAVAIL);
    EXPECT_EQ(g_resources.negotiationCalls, 1u);
    EXPECT_EQ(g_resources.channelDestroyCalls, 1u);
    EXPECT_EQ(g_resources.destroyedChannelNum, static_cast<uint32_t>(CCU_MAX_RANK_SIZE) + 1);
    ASSERT_EQ(kernelArgs_.size(), 1u);
    EXPECT_EQ(kernelArgs_[0]->channelCount, 0u);
}

TEST_F(CcuKernelNegotiationTest, SkipsOperatorNegotiationAfterKernelNegotiationUnavailable)
{
    g_resources.negotiationResult = HCCL_E_UNAVAIL;
    TopoInfoWithNetLayerDetails topo{};
    AlgHierarchyInfoForAllLevel hierarchy{};
    void* serialized = nullptr;
    uint64_t size = 0;
    EXPECT_EQ(
        GetAlgResWithEngine(
            Comm(), param_, request_, context_, &topo, hierarchy, &serialized, size, false, ResPackGraphMode{}),
        HCCL_E_UNAVAIL);
    // 只有 kernel 级的 1 次协商，外层不再做算子级协商
    EXPECT_EQ(g_resources.negotiationCalls, 1u);
    EXPECT_EQ(g_resources.channelDestroyCalls, 1u);
    EXPECT_EQ(g_resources.destroyedChannelNum, 1u);
}

TEST_F(CcuKernelNegotiationTest, RunsOperatorNegotiationAfterAllKernelNegotiationsSucceed)
{
    // 实例资源申请不属于本用例，mock 成功；逐 kernel 协商和算子级协商都走桩
    MOCKER(HcclGetCcuKernel).stubs().will(returnValue(HCCL_SUCCESS));
    EXPECT_EQ(AllocWithEngine(), HCCL_SUCCESS);
    // 2 个 kernel 各 1 次，加算子级 1 次
    EXPECT_EQ(g_resources.negotiationCalls, 3u);
    EXPECT_EQ(g_resources.channelDestroyCalls, 0u);
    EXPECT_TRUE(g_resources.localResourcesAvailable);
    ASSERT_EQ(kernelArgs_.size(), 2u);
    EXPECT_EQ(kernelArgs_[0]->channelCount, 1u);
    EXPECT_EQ(kernelArgs_[1]->channelCount, 1u);
}

TEST_F(CcuKernelNegotiationTest, ResetsKernelNegotiationFlagAcrossCalls)
{
    // 第一次：逐 kernel 协商判 UNAVAIL，标记置位，外层跳过算子级协商
    g_resources.negotiationResult = HCCL_E_UNAVAIL;
    EXPECT_EQ(AllocWithEngine(), HCCL_E_UNAVAIL);
    EXPECT_EQ(g_resources.negotiationCalls, 1u);

    // 第二次：UNAVAIL 来自循环之后的实例资源申请，不置标记；标记须已复位，仍要做算子级协商
    MOCKER(GetAlgResCcu).stubs().will(returnValue(HCCL_E_UNAVAIL));
    EXPECT_EQ(AllocWithEngine(), HCCL_E_UNAVAIL);
    EXPECT_EQ(g_resources.negotiationCalls, 2u);
    EXPECT_EQ(g_resources.channelDestroyCalls, 1u);
}

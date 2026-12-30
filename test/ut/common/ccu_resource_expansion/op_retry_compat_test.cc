/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "alg_attrs_registry.h"
#include "dlhcomm_function.h"
#include "hcomm_stub.h"
#include "op_common.h"

namespace ops_hccl {
HcclResult CalcIsInplace(OpParam& param);
HcclResult CanSupportOpRetry(
    HcclComm comm, OpParam& param, const TopoInfoWithNetLayerDetails& topoInfo,
    const std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost);
} // namespace ops_hccl

using namespace ops_hccl;
using namespace ut_stub;

namespace {
TEST(CalcIsInplaceTest, DetectsPartialOverlap)
{
    uint8_t buffer[16] = {};
    OpParam param{};
    param.opType = HCCL_CMD_ALLREDUCE;
    param.inputPtr = buffer;
    param.inputSize = 8;
    param.outputPtr = buffer + 7;
    param.outputSize = 8;

    ASSERT_EQ(CalcIsInplace(param), HCCL_SUCCESS);
    EXPECT_TRUE(param.isInplace);
}

TEST(CalcIsInplaceTest, AdjacentRangesAreOutOfPlace)
{
    uint8_t buffer[16] = {};
    OpParam param{};
    param.opType = HCCL_CMD_ALLREDUCE;
    param.inputPtr = buffer;
    param.inputSize = 8;
    param.outputPtr = buffer + 8;
    param.outputSize = 8;
    param.isInplace = true;

    ASSERT_EQ(CalcIsInplace(param), HCCL_SUCCESS);
    EXPECT_FALSE(param.isInplace);
}

TEST(CalcIsInplaceTest, NestedAndEmptyRanges)
{
    uint8_t buffer[16]{};
    struct Case {
        unsigned inputOffset, inputSize, outputOffset, outputSize;
        bool expected;
    };
    for (const Case c :
         {Case{0, 16, 4, 3, true}, Case{4, 3, 0, 16, true}, Case{0, 0, 0, 0, true}, Case{0, 0, 0, 1, false},
          Case{0, 1, 0, 0, false}}) {
        OpParam param{};
        param.opType = HCCL_CMD_ALLREDUCE;
        param.inputPtr = buffer + c.inputOffset;
        param.outputPtr = buffer + c.outputOffset;
        param.inputSize = c.inputSize;
        param.outputSize = c.outputSize;
        param.isInplace = !c.expected;
        ASSERT_EQ(CalcIsInplace(param), HCCL_SUCCESS);
        EXPECT_EQ(param.isInplace, c.expected) << c.inputSize << "/" << c.outputSize;
    }
}

TEST(CalcIsInplaceTest, InclusiveEndAtHighestAddress)
{
    OpParam param{};
    const auto last = std::numeric_limits<uintptr_t>::max();
    param.opType = HCCL_CMD_ALLREDUCE;
    param.inputPtr = reinterpret_cast<void*>(last - 1);
    param.inputSize = 2;
    param.outputPtr = reinterpret_cast<void*>(last);
    param.outputSize = 1;
    ASSERT_EQ(CalcIsInplace(param), HCCL_SUCCESS);
    EXPECT_TRUE(param.isInplace);
}

TEST(CalcIsInplaceTest, BroadcastRequiresIdenticalRanges)
{
    uint8_t buffer[2]{};
    OpParam param{};
    param.opType = HCCL_CMD_BROADCAST;
    param.inputPtr = param.outputPtr = buffer;
    param.inputSize = param.outputSize = 1;
    param.isInplace = true;
    ASSERT_EQ(CalcIsInplace(param), HCCL_SUCCESS);
    EXPECT_FALSE(param.isInplace);
    param.outputPtr = buffer + 1;
    EXPECT_EQ(CalcIsInplace(param), HCCL_E_PARA);
    param.outputPtr = buffer;
    param.outputSize = 2;
    EXPECT_EQ(CalcIsInplace(param), HCCL_E_PARA);
}

void InitValidTopo(TopoInfoWithNetLayerDetails& topoInfo)
{
    topoInfo.userRank = 0;
    topoInfo.userRankSize = 1;
    topoInfo.topoLevelNums = 1;
    topoInfo.netLayerDetails.netLayerNum = 1;
    topoInfo.netLayerDetails.netLayers = {0};
}

#ifdef HCCL_OP_RETRY_FEATURE
std::vector<char> MakeReusedCtx(CommProtocol protocol, bool withChannel = true)
{
    AlgResourceCtxSerializable ctx{};
    InitValidTopo(ctx.topoInfo);
    if (withChannel) {
        ctx.channels.emplace_back();
        ChannelInfo& channel = ctx.channels.back().emplace_back();
        channel.isValid = true;
        channel.protocol = protocol;
    }
    return ctx.Serialize();
}
#endif

class OpRetryCompatTest : public testing::Test {
protected:
    void SetUp() override
    {
        g_resources = MockResources{};
        g_resources.hcommVersion = CANN_VERSION(9, 3, 0);
        param_.opType = HCCL_CMD_ALLREDUCE;
        param_.engine = CommEngine::COMM_ENGINE_AICPU_TS;
        InitValidTopo(topoInfo_);
        resCtxHost_ = std::make_unique<AlgResourceCtxSerializable>();
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo
            = [this](HcclComm, HcclConfigType type, uint32_t length, void* buffer) {
                  ++queryCalls_;
                  EXPECT_EQ(type, static_cast<HcclConfigType>(HCCL_CONFIG_TYPE_OP_RETRY_ENABLE_EFFECTIVE));
                  if (length != sizeof(uint32_t) || buffer == nullptr) {
                      return HCCL_E_PARA;
                  }
                  if (configQueryResult_ != HCCL_SUCCESS) {
                      return configQueryResult_;
                  }
                  *static_cast<uint32_t*>(buffer) = commRetryEnable_;
                  return HCCL_SUCCESS;
              };
    }

    void TearDown() override
    {
        DlHcommFunction::GetInstance().dlHcclConfigGetInfo = nullptr;
        g_resources = MockResources{};
    }

    HcclResult Check() { return CanSupportOpRetry(Comm(), param_, topoInfo_, resCtxHost_); }

    void EnableReusedCtx(std::vector<char> ctxSequence)
    {
        g_resources.memcpyEnabled = true;
        g_resources.reusedCtx = std::move(ctxSequence);
        param_.cacheValid = true;
        param_.resCtx = &param_;
        param_.ctxSize = g_resources.reusedCtx.size();
    }

    HcclComm Comm() { return static_cast<HcclComm>(&commIdentity_); }

    int commIdentity_ = 0;
    OpParam param_{};
    TopoInfoWithNetLayerDetails topoInfo_{};
    std::unique_ptr<AlgResourceCtxSerializable> resCtxHost_;
    uint32_t commRetryEnable_ = 1;
    uint32_t queryCalls_ = 0;
    HcclResult configQueryResult_ = HCCL_SUCCESS;
};

#ifdef HCCL_OP_RETRY_FEATURE
TEST_F(OpRetryCompatTest, RuntimeWithoutRetryConfigFallsBackEvenAtVersion930)
{
    configQueryResult_ = HCCL_E_PARA;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "CONFIG_GET_INFO_FAILED");
    EXPECT_EQ(queryCalls_, 1U);
    EXPECT_EQ(g_resources.deviceQueries, 0U);
}

TEST_F(OpRetryCompatTest, RuntimeWithRetryCapabilityIgnoresVersionThreshold)
{
    g_resources.hcommVersion = CANN_VERSION(9, 3, 0) - 1;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 1);
    EXPECT_STREQ(param_.opRetryDisableCause, "NONE");
    EXPECT_EQ(queryCalls_, 1U);
    EXPECT_EQ(g_resources.deviceQueries, 1U);
}

TEST_F(OpRetryCompatTest, ChannelProtocolIsCheckedAfterOtherConstraints)
{
    resCtxHost_->channels.emplace_back();
    ChannelInfo& channel = resCtxHost_->channels.back().emplace_back();
    channel.isValid = true;
    channel.protocol = CommProtocol::COMM_PROTOCOL_RESERVED;

    param_.opType = HCCL_CMD_SEND;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_STREQ(param_.opRetryDisableCause, "OP_TYPE_UNSUPPORTED");

    param_.opType = HCCL_CMD_ALLREDUCE;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "CHANNEL_PROTOCOL_UNSUPPORTED");

    channel.protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 1);
    EXPECT_STREQ(param_.opRetryDisableCause, "NONE");
}

TEST_F(OpRetryCompatTest, ZeroCopyCaptureAndSymmetricMemoryOnlyBlockReduceOps)
{
    const std::vector<HcclCMDType> reduceOps
        = {HCCL_CMD_ALLREDUCE, HCCL_CMD_REDUCE, HCCL_CMD_REDUCE_SCATTER, HCCL_CMD_REDUCE_SCATTER_V};
    for (const auto opType : reduceOps) {
        param_.opType = opType;
        param_.isZeroCopy = true;
        EXPECT_EQ(Check(), HCCL_SUCCESS);
        EXPECT_EQ(param_.opRetryEnable, 0);
        EXPECT_STREQ(param_.opRetryDisableCause, "ZERO_COPY_UNSUPPORTED");

        param_.isZeroCopy = false;
        param_.isCapture = true;
        EXPECT_EQ(Check(), HCCL_SUCCESS);
        EXPECT_EQ(param_.opRetryEnable, 0);
        EXPECT_STREQ(param_.opRetryDisableCause, "ACLGRAPH_UNSUPPORTED");

        param_.isCapture = false;
        param_.supportSymmetricMemory = true;
        EXPECT_EQ(Check(), HCCL_SUCCESS);
        EXPECT_EQ(param_.opRetryEnable, 0);
        EXPECT_STREQ(param_.opRetryDisableCause, "SYMMETRIC_MEMORY_UNSUPPORTED");
        param_.supportSymmetricMemory = false;
    }

    const std::vector<HcclCMDType> nonReduceOps
        = {HCCL_CMD_BROADCAST, HCCL_CMD_ALLGATHER,  HCCL_CMD_ALLGATHER_V, HCCL_CMD_ALLTOALL,
           HCCL_CMD_ALLTOALLV, HCCL_CMD_ALLTOALLVC, HCCL_CMD_SCATTER};
    for (const auto opType : nonReduceOps) {
        param_.opType = opType;
        param_.isZeroCopy = true;
        param_.isCapture = true;
        param_.supportSymmetricMemory = true;
        EXPECT_EQ(Check(), HCCL_SUCCESS);
        EXPECT_EQ(param_.opRetryEnable, 1);
        EXPECT_STREQ(param_.opRetryDisableCause, "NONE");
        param_.isZeroCopy = false;
        param_.isCapture = false;
        param_.supportSymmetricMemory = false;
    }
}

TEST_F(OpRetryCompatTest, HostDpuTopoAlgorithmAndEngineAreUnsupported)
{
    const char* hostDpuCause = "HOST_DPU_UNSUPPORTED";

    topoInfo_.hostDpuOnly = true;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, hostDpuCause);

    topoInfo_.hostDpuOnly = false;
    param_.engine = CommEngine::COMM_ENGINE_CPU;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, hostDpuCause);

    param_.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    AlgAttrs attrs;
    attrs.name = "UtHostDpuOnlyAlg";
    attrs.topo.isHostDpuOnly = true;
    AlgAttrsRegistry::Instance().Register(attrs);
    (void)std::snprintf(param_.algName, sizeof(param_.algName), "%s", attrs.name.c_str());
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, hostDpuCause);
}

TEST_F(OpRetryCompatTest, ReusedCtxChannelsAreRestoredAndChecked)
{
    resCtxHost_->channels.emplace_back();
    ChannelInfo& hostChannel = resCtxHost_->channels.back().emplace_back();
    hostChannel.isValid = true;
    hostChannel.protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;

    EnableReusedCtx(MakeReusedCtx(CommProtocol::COMM_PROTOCOL_RESERVED));
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "CHANNEL_PROTOCOL_UNSUPPORTED");
    EXPECT_EQ(g_resources.memcpyCalls, 1U);

    hostChannel.protocol = CommProtocol::COMM_PROTOCOL_RESERVED;
    EnableReusedCtx(MakeReusedCtx(CommProtocol::COMM_PROTOCOL_UB_CTP));
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 1);
    EXPECT_STREQ(param_.opRetryDisableCause, "NONE");
    EXPECT_EQ(g_resources.memcpyCalls, 2U);

    EnableReusedCtx(MakeReusedCtx(CommProtocol::COMM_PROTOCOL_UB_CTP, false));
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 1);
    EXPECT_EQ(g_resources.memcpyCalls, 3U);
}

TEST_F(OpRetryCompatTest, InvalidReusedCtxFailsClosed)
{
    param_.cacheValid = true;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "CHANNEL_PROTOCOL_UNSUPPORTED");
    EXPECT_EQ(g_resources.memcpyCalls, 0U);

    param_.resCtx = &param_;
    param_.ctxSize = 0;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_EQ(g_resources.memcpyCalls, 0U);

    EnableReusedCtx(MakeReusedCtx(CommProtocol::COMM_PROTOCOL_UB_CTP));
    g_resources.memcpyResult = HCCL_E_RUNTIME;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "CHANNEL_PROTOCOL_UNSUPPORTED");
    EXPECT_EQ(g_resources.memcpyCalls, 1U);

    g_resources.memcpyResult = HCCL_SUCCESS;
    std::vector<char> truncatedCtx = MakeReusedCtx(CommProtocol::COMM_PROTOCOL_UB_CTP);
    truncatedCtx.resize(truncatedCtx.size() / 2);
    EnableReusedCtx(std::move(truncatedCtx));
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "CHANNEL_PROTOCOL_UNSUPPORTED");
    EXPECT_EQ(g_resources.memcpyCalls, 2U);
}

TEST_F(OpRetryCompatTest, FeatureBuildStillHonorsRetrySwitchAndLaunchCapability)
{
    commRetryEnable_ = 0;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "COMM_RETRY_DISABLED");

    commRetryEnable_ = 1;
    g_resources.aicpuKernelLaunchSupported = false;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_STREQ(param_.opRetryDisableCause, "KERNEL_LAUNCH_UNSUPPORTED");
    EXPECT_EQ(queryCalls_, 2U);
}
#else
TEST_F(OpRetryCompatTest, OldHeaderBuildSkipsOpRetryCheck)
{
    param_.opRetryEnable = 1;
    EXPECT_EQ(Check(), HCCL_SUCCESS);
    EXPECT_EQ(param_.opRetryEnable, 0);
    EXPECT_EQ(queryCalls_, 0U);
    EXPECT_EQ(g_resources.memcpyCalls, 0U);
}

TEST_F(OpRetryCompatTest, OldHeaderBuildRejectsHcommLaunch)
{
    EXPECT_EQ(AicpuKernelLaunchAndReport(Comm(), param_, 0), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(queryCalls_, 0U);
}
#endif
} // namespace

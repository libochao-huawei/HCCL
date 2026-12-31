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

#include "alg_attrs_registry.h"
#include "cost_model.h"
#include "alg_env_config.h"
#include "auto_selector_base.h"
#include "channel.h"
#include "coll_alg_v2_exec_registry.h"
#include "ins_recv_executor.h"
#include "ins_send_executor.h"
#include "ins_temp_recv_dpu.h"
#include "ins_temp_send_dpu.h"
#include "ins_v2_recv_sole_executor.h"
#include "ins_v2_send_sole_executor.h"
#include "op_common.h"
#include "../topo_match/topo_match_test_common.h"

namespace {
struct NhrStubState {
    int testComm = 0;
    std::vector<uint32_t> layers{0, 3};
    std::vector<uint32_t> queriedLayers;
    uint32_t meshRankCount = 0;
    // 服务器之上那一层上，本 rank 所在网络实例的成员：这里让整个通信域都在同一个实例里(不跨超节点)
    std::vector<uint32_t> instanceRanks{0, 1, 2, 3, 4, 5, 6, 7};
    CommLink meshLink{};
    CommLink layer1Link{};
    CommLink hostLink{};
};

thread_local NhrStubState nhrStubState;
} // namespace

HcclResult HcclRankGraphGetLayers(HcclComm comm, uint32_t** layers, uint32_t* count)
{
    if (comm != &nhrStubState.testComm) {
        return HCCL_E_PTR;
    }
    *layers = nhrStubState.layers.data();
    *count = static_cast<uint32_t>(nhrStubState.layers.size());
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetRanksByLayer(HcclComm comm, uint32_t, uint32_t** ranks, uint32_t* count)
{
    if (comm != &nhrStubState.testComm) {
        return HCCL_E_PTR;
    }
    *ranks = nhrStubState.instanceRanks.data();
    *count = static_cast<uint32_t>(nhrStubState.instanceRanks.size());
    return HCCL_SUCCESS;
}

HcclResult
HcclRankGraphGetLinks(HcclComm comm, uint32_t layer, uint32_t, uint32_t dstRank, CommLink** links, uint32_t* count)
{
    if (comm != &nhrStubState.testComm) {
        return HCCL_E_PTR;
    }
    nhrStubState.queriedLayers.push_back(layer);
    if (layer == 0) {
        *links = &nhrStubState.meshLink;
        *count = dstRank < nhrStubState.meshRankCount ? 1 : 0;
    } else if (layer == 1) {
        *links = &nhrStubState.layer1Link;
        *count = 1;
    } else {
        *links = &nhrStubState.hostLink;
        *count = layer == 3 ? 1 : 0;
    }
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetEndpointInfo(HcclComm, uint32_t, const EndpointDesc*, EndpointAttr, uint32_t, void*)
{
    return HCCL_E_NOT_SUPPORT;
}

namespace ops_hccl {

// 链接进来的公共源会读取环境变量，这里提供桩实现。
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

// 链接进来的 cost_model.cc 依赖该接口，本测试不覆盖其逻辑。
bool AutoSelectorBase::IsLayerAllConnetedWithTopo(const TopoInfoWithNetLayerDetails*, u32, CommTopo) { return true; }

namespace {

    class NhrChannelLayerTest : public testing::Test {
    protected:
        void SetUp() override
        {
            nhrStubState = NhrStubState{};
            topo_.userRank = 1;
            topo_.userRankSize = 8;
            topo_.topoLevelNums = 1;
            topo_.serverNum = 1;
            topo_.level0Topo = Level0Shape::MESH_1D;
            param_.opType = HcclCMDType::HCCL_CMD_BARRIER;
            param_.engine = COMM_ENGINE_AICPU_TS;

            nhrStubState.layers = {0, 3};
            nhrStubState.meshRankCount = topo_.userRankSize;
            nhrStubState.meshLink.linkAttr.linkProtocol = COMM_PROTOCOL_UB_CTP;
            nhrStubState.layer1Link.linkAttr.linkProtocol = COMM_PROTOCOL_UB_CTP;
            nhrStubState.hostLink.linkAttr.linkProtocol = COMM_PROTOCOL_ROCE;
        }

        void TearDown() override { nhrStubState = NhrStubState{}; }

        HcclResult CalcChannels(const std::vector<std::vector<u32>>& ranks)
        {
            return CalcChannelRequestNhr(&nhrStubState.testComm, param_, &topo_, ranks, channels_);
        }

        TopoInfoWithNetLayerDetails topo_{};
        OpParam param_{};
        std::vector<HcclChannelDesc> channels_;
    };

    TEST_F(NhrChannelLayerTest, PrefersLayer0ForFullMeshAcrossEngines)
    {
        const std::vector<u32> expectedPeers{0, 2, 3, 5, 7};
        for (const auto& [opType, engine] :
             {std::pair{HcclCMDType::HCCL_CMD_BARRIER, COMM_ENGINE_AICPU_TS},
              std::pair{HcclCMDType::HCCL_CMD_ALLGATHER, COMM_ENGINE_CCU}}) {
            SCOPED_TRACE(static_cast<int>(engine));
            param_.opType = opType;
            param_.engine = engine;
            nhrStubState.queriedLayers.clear();
            ASSERT_EQ(CalcChannels({{0, 1, 2, 3, 4, 5, 6, 7}}), HCCL_SUCCESS);
            EXPECT_EQ(nhrStubState.queriedLayers, std::vector<u32>(expectedPeers.size(), 0));
            ASSERT_EQ(channels_.size(), expectedPeers.size());
            for (size_t i = 0; i < expectedPeers.size(); ++i) {
                EXPECT_EQ(channels_[i].remoteRank, expectedPeers[i]);
                EXPECT_EQ(channels_[i].channelProtocol, COMM_PROTOCOL_UB_CTP);
            }
        }
    }

    TEST_F(NhrChannelLayerTest, FallsBackWhenLayer0HasNoLink)
    {
        nhrStubState.meshRankCount = 0;
        ASSERT_EQ(CalcChannels({{0, 1, 2, 3, 4, 5, 6, 7}}), HCCL_SUCCESS);
        EXPECT_EQ(nhrStubState.queriedLayers, (std::vector<u32>{0, 3, 0, 3, 0, 3, 0, 3, 0, 3}));
        ASSERT_EQ(channels_.size(), 5);
        for (const auto& channel : channels_) {
            EXPECT_EQ(channel.channelProtocol, COMM_PROTOCOL_ROCE);
        }
    }

    TEST_F(NhrChannelLayerTest, KeepsLayer0SkippedForPartialGroup)
    {
        ASSERT_EQ(CalcChannels({{0, 1}}), HCCL_SUCCESS);
        EXPECT_EQ(nhrStubState.queriedLayers, std::vector<u32>{3});
    }

    TEST_F(NhrChannelLayerTest, SkipsLayer0WhenMeshDoesNotCoverFullGroup)
    {
        param_.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
        topo_.topoLevelNums = 2;
        topo_.serverNum = 2;
        nhrStubState.meshRankCount = 4;
        ASSERT_EQ(CalcChannels({{0, 1, 2, 3, 4, 5, 6, 7}}), HCCL_SUCCESS);
        EXPECT_EQ(nhrStubState.queriedLayers, std::vector<u32>(5, 3));
        const std::vector<u32> expectedPeers{0, 2, 3, 5, 7};
        ASSERT_EQ(channels_.size(), expectedPeers.size());
        for (size_t i = 0; i < expectedPeers.size(); ++i) {
            const auto peer = expectedPeers[i];
            EXPECT_EQ(channels_[i].remoteRank, peer);
            EXPECT_EQ(channels_[i].channelProtocol, COMM_PROTOCOL_ROCE);
        }
    }

    TEST_F(NhrChannelLayerTest, SkipsLayer0WhenLayer1ExistsForFullMesh)
    {
        const std::vector<u32> expectedPeers{0, 2, 3, 5, 7};
        param_.opType = HcclCMDType::HCCL_CMD_ALLREDUCE;
        param_.engine = COMM_ENGINE_CCU;
        for (const std::vector<uint32_t>& layers : {std::vector<uint32_t>{0, 1}, std::vector<uint32_t>{0, 1, 3}}) {
            SCOPED_TRACE(layers.size());
            nhrStubState.layers = layers;
            nhrStubState.queriedLayers.clear();
            ASSERT_EQ(CalcChannels({{0, 1, 2, 3, 4, 5, 6, 7}}), HCCL_SUCCESS);
            EXPECT_EQ(nhrStubState.queriedLayers, std::vector<u32>(expectedPeers.size(), 1));
            ASSERT_EQ(channels_.size(), expectedPeers.size());
            for (size_t i = 0; i < expectedPeers.size(); ++i) {
                EXPECT_EQ(channels_[i].remoteRank, expectedPeers[i]);
                EXPECT_EQ(channels_[i].channelProtocol, COMM_PROTOCOL_UB_CTP);
            }
        }
    }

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

    // Barrier RHD 注册的拓扑预检查。
    constexpr const char* kAicpuBarrierRhdTwoLevel = "AicpuBarrierSequenceMeshRHD";
    constexpr const char* kDpuBarrierRhdTwoLevel = "DpuBarrierSequenceMeshRHD";
    constexpr const char* kDpuBarrierRhdThreeLevel = "DpuBarrierSequenceMeshRHDRHD";

    void ExpectRhdPrecond(const char* algName, const TopoInfoWithNetLayerDetails& topo, bool expected)
    {
        const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(algName);
        ASSERT_NE(attrs, nullptr) << algName;
        ASSERT_TRUE(attrs->topo.topoPrecondCheck) << algName;
        EXPECT_EQ(attrs->topo.topoPrecondCheck(&topo), expected) << algName << " topoLevelNums=" << topo.topoLevelNums;
    }

    // 验证二级 RHD 的拓扑预检接受三级物理拓扑。
    TEST(BarrierRhdTopoPrecondTest, AcceptsTwoLevelAlgoOnThreePhysicalLevels)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto hostDpuTopo = MakeTopoInfo(
            0, 8,
            {
                MakeLevel({0, 1}, PhysicalLevelView::GLOBAL, {2, 2, 2, 2}, true, CommTopo::COMM_TOPO_1DMESH),
                MakeLevel({0, 1, 2, 3}, PhysicalLevelView::GLOBAL, {4, 4}),
                MakeLevel(
                    ut_helper::Range(8), PhysicalLevelView::GLOBAL, {8}, true, CommTopo::COMM_TOPO_CLOS,
                    ENDPOINT_LOC_TYPE_HOST, {CommProtocol::COMM_PROTOCOL_ROCE}),
            });
        hostDpuTopo.topoLevelNums = 3;
        ExpectRhdPrecond(kDpuBarrierRhdTwoLevel, hostDpuTopo, true);

        auto aicpuTopo = MakeTopoInfo(
            0, 8,
            {
                MakeLevel({0, 1}, PhysicalLevelView::GLOBAL, {2, 2, 2, 2}, true, CommTopo::COMM_TOPO_1DMESH),
                MakeLevel({0, 1, 2, 3}, PhysicalLevelView::GLOBAL, {4, 4}),
                MakeLevel(ut_helper::Range(8), PhysicalLevelView::GLOBAL, {8}),
            });
        aicpuTopo.topoLevelNums = 3;
        ExpectRhdPrecond(kAicpuBarrierRhdTwoLevel, aicpuTopo, true);
    }

    // 对称两级拓扑，默认选路过滤 RHD。
    TEST(BarrierRhdTopoPrecondTest, AcceptsSymmetricTwoLevelTopology)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto topo = MakeTopoInfo(
            0, 16,
            {
                MakeLevel(ut_helper::Range(8), PhysicalLevelView::GLOBAL, {8, 8}, true, CommTopo::COMM_TOPO_1DMESH),
                MakeLevel(
                    ut_helper::Range(16), PhysicalLevelView::GLOBAL, {16}, true, CommTopo::COMM_TOPO_CLOS,
                    ENDPOINT_LOC_TYPE_HOST, {CommProtocol::COMM_PROTOCOL_ROCE}),
            });
        topo.topoLevelNums = 2;
        topo.level0Topo = Level0Shape::MESH_1D;
        topo.deviceType = HcclDevType::DEV_TYPE_950;
        topo.hostDpuOnly = true;
        ExpectRhdPrecond(kDpuBarrierRhdTwoLevel, topo, true);

        // 默认选路执行软策略检查，RHD 被 topoCustomCheck 过滤；显式点名时跳过软策略检查。
        auto defaultResult = CheckAlgoMatchTopoWithReason(kDpuBarrierRhdTwoLevel, &topo, true);
        EXPECT_FALSE(defaultResult.matched);
        EXPECT_NE(defaultResult.reason.find("topoCustomCheck"), std::string::npos);
        EXPECT_TRUE(CheckAlgoMatchTopoWithReason(kDpuBarrierRhdTwoLevel, &topo, false).matched);
    }

    // level0 退化为单 rank 时，DPU 下单卡 rank 与其他 rank 结论一致（仅二级算法）。
    TEST(BarrierRhdTopoPrecondTest, HostDpuAcceptsDegenerateLevel0OnAllRanks)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto makeTopo = [](u32 myRank, std::vector<u32> level0Ranks, EndpointLocType level0LocType) {
            auto topo = MakeTopoInfo(
                myRank, 17,
                {
                    MakeLevel(
                        level0Ranks, PhysicalLevelView::GLOBAL, {8, 8, 1}, true, CommTopo::COMM_TOPO_1DMESH,
                        level0LocType),
                    MakeLevel(
                        ut_helper::Range(17), PhysicalLevelView::GLOBAL, {17}, true, CommTopo::COMM_TOPO_CLOS,
                        ENDPOINT_LOC_TYPE_HOST, {CommProtocol::COMM_PROTOCOL_ROCE}),
                });
            topo.topoLevelNums = 2;
            return topo;
        };

        // 8 卡分组内的 rank，level0 有设备链路。
        auto rankInsideMesh = makeTopo(6, {1, 2, 3, 4, 5, 6, 7, 8}, ENDPOINT_LOC_TYPE_DEVICE);
        ExpectRhdPrecond(kDpuBarrierRhdTwoLevel, rankInsideMesh, true);

        // 单卡分组内的 rank，level0 没有设备链路。
        auto rankAlone = makeTopo(0, {0}, ENDPOINT_LOC_TYPE_RESERVED);
        ExpectRhdPrecond(kDpuBarrierRhdTwoLevel, rankAlone, true);
    }

    // level0 退化为单 rank 时，AICPU 回退。
    TEST(BarrierRhdTopoPrecondTest, AicpuRejectsDegenerateLevel0)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto topo = MakeTopoInfo(
            6, 17,
            {
                MakeLevel(
                    {1, 2, 3, 4, 5, 6, 7, 8}, PhysicalLevelView::GLOBAL, {8, 8, 1}, true, CommTopo::COMM_TOPO_1DMESH),
                MakeLevel(ut_helper::Range(17), PhysicalLevelView::GLOBAL, {17}),
            });
        topo.topoLevelNums = 2;
        ExpectRhdPrecond(kAicpuBarrierRhdTwoLevel, topo, false);
    }

    // 三级算法要求 level0 为多 rank 组，退化为单 rank 时回退。
    TEST(BarrierRhdTopoPrecondTest, ThreeLevelRhdRejectsDegenerateLevel0)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto makeTopo = [](std::vector<u32> level0Ranks, std::vector<u32> level0Inst, EndpointLocType level0LocType) {
            auto topo = MakeTopoInfo(
                0, 8,
                {
                    MakeLevel(
                        level0Ranks, PhysicalLevelView::GLOBAL, level0Inst, true, CommTopo::COMM_TOPO_1DMESH,
                        level0LocType),
                    MakeLevel(ut_helper::Range(4), PhysicalLevelView::GLOBAL, {4, 4}),
                    MakeLevel(
                        ut_helper::Range(8), PhysicalLevelView::GLOBAL, {8}, true, CommTopo::COMM_TOPO_CLOS,
                        ENDPOINT_LOC_TYPE_HOST, {CommProtocol::COMM_PROTOCOL_ROCE}),
                });
            topo.topoLevelNums = 3;
            return topo;
        };

        ExpectRhdPrecond(kDpuBarrierRhdThreeLevel, makeTopo({0, 1}, {2, 2, 2, 2}, ENDPOINT_LOC_TYPE_DEVICE), true);
        ExpectRhdPrecond(
            kDpuBarrierRhdThreeLevel, makeTopo({0}, std::vector<u32>(8, 1), ENDPOINT_LOC_TYPE_RESERVED), false);
    }

    // 非对称拓扑且 GCD 大于 1 时，level0 为多 rank 子组。
    TEST(BarrierRhdTopoPrecondTest, AcceptsAsymmetricLevel0WhenGcdAboveOne)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto topo = MakeTopoInfo(
            6, 16,
            {
                MakeLevel({4, 5, 6, 7}, PhysicalLevelView::GLOBAL, {4, 4, 8}, true, CommTopo::COMM_TOPO_1DMESH),
                MakeLevel(
                    ut_helper::Range(16), PhysicalLevelView::GLOBAL, {16}, true, CommTopo::COMM_TOPO_CLOS,
                    ENDPOINT_LOC_TYPE_HOST, {CommProtocol::COMM_PROTOCOL_ROCE}),
            });
        topo.topoLevelNums = 2;
        ExpectRhdPrecond(kDpuBarrierRhdTwoLevel, topo, true);
    }

    // 物理层数不足时由拓扑匹配器拒绝。
    TEST(BarrierRhdTopoPrecondTest, RejectsSinglePhysicalLevelTopology)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto topo = MakeTopoInfo(
            0, 8, {MakeLevel(ut_helper::Range(8), PhysicalLevelView::GLOBAL, {8}, true, CommTopo::COMM_TOPO_1DMESH)});
        topo.topoLevelNums = 1;
        ExpectRhdPrecond(kDpuBarrierRhdTwoLevel, topo, false);
        ExpectRhdPrecond(kAicpuBarrierRhdTwoLevel, topo, false);
    }

    // AICPU 二级 RHD 在四层分轨拓扑上通过选路过滤。
    TEST(BarrierRhdTopoPrecondTest, AicpuTwoLevelRhdMatchesFourLevelRailTopology)
    {
        using ut_helper::MakeLevel;
        using ut_helper::MakeTopoInfo;

        auto topo = MakeTopoInfo(
            0, 8,
            {
                MakeLevel(ut_helper::Range(2), PhysicalLevelView::GLOBAL, {2, 2, 2, 2}),
                MakeLevel(ut_helper::Range(4), PhysicalLevelView::GLOBAL, {4, 4}, true, CommTopo::COMM_TOPO_1DMESH),
                MakeLevel({0, 5}, PhysicalLevelView::GLOBAL, {2, 2, 2, 2}),
                MakeLevel({0, 4}, PhysicalLevelView::GLOBAL, {2, 2, 2, 2}),
            });
        for (u32 layer = 0; layer < topo.physicalLevels.size(); ++layer) {
            topo.physicalLevels[layer].ref.netLayer = layer;
        }
        topo.netLayerDetails.netLayers = {0, 1, 2, 3};
        topo.netLayerDetails.netInstNumOfLayer = {4, 2, 4, 4};
        topo.netLayerDetails.netLayerNum = 4;
        topo.topoLevelNums = 4;
        topo.level0Topo = Level0Shape::MESH_1D;
        topo.deviceType = HcclDevType::DEV_TYPE_950;

        auto result = CheckAlgoMatchTopoWithReason(kAicpuBarrierRhdTwoLevel, &topo, false);
        EXPECT_TRUE(result.matched) << result.reason;
        ExpectRhdPrecond(kAicpuBarrierRhdTwoLevel, topo, true);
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

    // 注册层不设下限，仅 AICPU 二级为分轨拓扑放开上限。
    TEST_P(BarrierRhdExecutorGuardTest, KeepsDefaultTopologyLevelBounds)
    {
        const auto* attrs = AlgAttrsRegistry::Instance().Get(GetParam().algName);
        ASSERT_NE(attrs, nullptr);
        EXPECT_EQ(attrs->topo.minTopoLevelNum, 1u);
        const bool aicpuTwoLevel = GetParam().levelCount == 2 && GetParam().engine == COMM_ENGINE_AICPU_TS;
        EXPECT_EQ(attrs->topo.maxTopoLevelNum, aicpuTwoLevel ? HCCL_LOGIC_TOPO_LEVEL_NUM : 3u);
    }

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

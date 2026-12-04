/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "nda_test_access.h"

#include <cstring>

namespace nda_ut {
namespace {

    class InsTempDpuAlltoAllMeshNdaTest : public ::testing::Test {
    protected:
        void SetUp() override { ResetStubState(); }
        void TearDown() override { ResetStubState(); }
    };

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, SparseUbPeersUseOnlyActiveThreadsAndDistinctSlots)
    {
        u8 input[256] = {};
        u8 output[256] = {};
        u8 ccl[512] = {};
        u8 remote[512] = {};
        InsTempDpuAlltoAllMeshNda mesh;
        SetupTemplate(mesh, 0, 3, 4, 32, 256);
        mesh.threads_ = {10, 11, 12};
        auto data = MakeParams(4, {0, 3, 0, 0}, {0, 0, 0, 2}, {0, 5, 0, 0}, {0, 0, 0, 9}, input, output, ccl, 0);
        TemplateResource resources;
        for (u32 peer : {1u, 2u, 3u}) {
            resources.channels[peer] = {MakeChannel(
                peer, COMM_PROTOCOL_UB_CTP, EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE, peer, remote, sizeof(remote))};
        }
        ASSERT_EQ(mesh.SendRecvData(OpParam{}, MakeRankIds(4), data, resources), HCCL_SUCCESS);
        const auto& writes = WriteCalls();
        ASSERT_EQ(writes.size(), 2u);
        EXPECT_EQ(writes[0].kind, WriteKind::kSendWrite);
        EXPECT_EQ(writes[0].thread, 11u);
        ASSERT_EQ(writes[0].txSrc.size(), 1u);
        ASSERT_EQ(writes[0].txDst.size(), 1u);
        EXPECT_EQ(writes[0].txSrc[0].offset_, 20u);
        EXPECT_EQ(writes[0].txSrc[0].size_, 12u);
        EXPECT_EQ(writes[0].txDst[0].offset_, 256u);
        EXPECT_EQ(writes[1].kind, WriteKind::kRecvWrite);
        EXPECT_EQ(writes[1].thread, 12u);
        ASSERT_EQ(writes[1].rxSrc.size(), 1u);
        ASSERT_EQ(writes[1].rxDst.size(), 1u);
        EXPECT_EQ(writes[1].rxSrc[0].offset_, 0u);
        EXPECT_EQ(writes[1].rxDst[0].offset_, 352u);
        EXPECT_EQ(writes[1].rxDst[0].size_, 8u);
        ASSERT_EQ(LocalCopyCalls().size(), 1u);
        EXPECT_EQ(LocalCopyCalls()[0].thread, 12u);
        EXPECT_EQ(LocalCopyCalls()[0].dst.offset_, 36u);
        EXPECT_TRUE(HandshakeCalls().empty());
        EXPECT_TRUE(BatchCalls().empty());
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, UbWriteFailuresPropagateBeforeRecvCopy)
    {
        u8 input[16]{}, output[16]{}, ccl[128]{}, remote[128]{};
        InsTempDpuAlltoAllMeshNda mesh;
        SetupTemplate(mesh, 0, 2, sizeof(u32), 32, 64);
        TemplateResource resources;
        resources.channels[1] = {
            MakeChannel(1, COMM_PROTOCOL_UB_CTP, EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE, 1, remote, sizeof(remote))};
        struct Case {
            u64 send;
            u64 recv;
            WriteKind kind;
        };
        for (const auto& test :
             {Case{1, 0, WriteKind::kSendWrite}, Case{0, 1, WriteKind::kRecvWrite},
              Case{1, 1, WriteKind::kSendRecvWrite}}) {
            SCOPED_TRACE(static_cast<int>(test.kind));
            ResetStubState();
            SetSendRecvWriteResult(HCCL_E_UNAVAIL);
            auto data = MakeParams(2, {0, test.send}, {0, test.recv}, {0, 0}, {0, 0}, input, output, ccl, 0);
            EXPECT_EQ(mesh.SendRecvData(OpParam{}, MakeRankIds(2), data, resources), HCCL_E_UNAVAIL);
            ASSERT_EQ(WriteCalls().size(), 1U);
            EXPECT_EQ(WriteCalls().front().kind, test.kind);
            EXPECT_TRUE(LocalCopyCalls().empty());
        }
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, MixedLinksCopyEachReceivedSliceOnceOnItsOwningThread)
    {
        OpParam op{};
        op.opType = HcclCMDType::HCCL_CMD_ALLTOALLV;
        op.all2AllVDataDes.sendType = HCCL_DATA_TYPE_FP32;
        const auto ranks = MakeRankIds(3);
        InsTempDpuAlltoAllMeshNda mesh(op, 0, {ranks});
        u8 input[12] = {};
        u8 output[12] = {};
        u8 ccl[192] = {};
        u8 remote[192] = {};
        const std::vector<u64> counts{1, 1, 1};
        const std::vector<u64> displs{0, 1, 2};
        auto data = MakeParams(3, counts, counts, displs, displs, input, output, ccl, 0);
        data.inputSliceStride = 32;
        data.buffInfo.hcclBuff.size = sizeof(ccl);
        TemplateResource res;
        res.threads = {10, 11};
        res.channels[1] = {
            MakeChannel(1, COMM_PROTOCOL_UB_CTP, EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE, 1, remote, sizeof(remote))};
        res.channels[2]
            = {MakeChannel(2, COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 2, remote, sizeof(remote))};

        ASSERT_EQ(mesh.KernelRun(op, data, res), HCCL_SUCCESS);
        const auto& copies = LocalCopyCalls();
        ASSERT_EQ(copies.size(), 4U);
        EXPECT_EQ(copies[0].src.addr_, input);
        EXPECT_EQ(copies[0].dst.addr_, output);
        EXPECT_EQ(copies[1].dst.addr_, ccl);
        EXPECT_EQ(copies[1].dst.offset_, 64U);
        EXPECT_EQ(copies[2].thread, 11U);
        EXPECT_EQ(copies[2].src.offset_, 128U);
        EXPECT_EQ(copies[2].dst.addr_, output);
        EXPECT_EQ(copies[2].dst.offset_, 4U);
        EXPECT_EQ(copies[3].thread, 10U);
        EXPECT_EQ(copies[3].src.offset_, 160U);
        EXPECT_EQ(copies[3].dst.addr_, output);
        EXPECT_EQ(copies[3].dst.offset_, 8U);
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, MeshRestoresBatchModeOnHandshakeFailure)
    {
        u8 cclBuffer[256] = {};
        u8 remote[256] = {};
        InsTempDpuAlltoAllMeshNda mesh;
        SetupTemplate(mesh, 0, 1, 4, 32, 128);
        const auto data = MakeParams(2, {0, 8}, {0, 8}, {0, 0}, {0, 0}, nullptr, nullptr, cclBuffer, 0);
        OpParam op{};
        TemplateResource resources;
        resources.channels[1]
            = {MakeChannel(1, COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 7, remote, sizeof(remote))};

        for (auto failCall : {SetNotifyRecordResult, SetNotifyWaitResult, SetWriteWithNotifyResult}) {
            ResetStubState();
            failCall(HCCL_E_INTERNAL);
            EXPECT_EQ(mesh.SendRecvData(op, MakeRankIds(2), data, resources), HCCL_E_INTERNAL);
            ASSERT_EQ(BatchCalls().size(), 2u);
            EXPECT_FALSE(BatchCalls()[0].start);
            EXPECT_TRUE(BatchCalls()[1].start);
        }
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, BatchModeBoundaryErrorsPropagate)
    {
        u8 ccl[256]{}, remote[256]{};
        InsTempDpuAlltoAllMeshNda mesh;
        SetupTemplate(mesh, 0, 1, sizeof(u32), 32, 128);
        auto data = MakeParams(2, {0, 8}, {0, 8}, {0, 0}, {0, 0}, nullptr, nullptr, ccl, 0);
        TemplateResource resources;
        resources.channels[1]
            = {MakeChannel(1, COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 7, remote, sizeof(remote))};

        SetBatchModeResult(HCCL_E_PARA, HCCL_SUCCESS);
        EXPECT_EQ(mesh.SendRecvData(OpParam{}, MakeRankIds(2), data, resources), HCCL_E_PARA);
        ASSERT_EQ(BatchCalls().size(), 1U);
        EXPECT_FALSE(BatchCalls().front().start);
        EXPECT_TRUE(HandshakeCalls().empty());

        ResetStubState();
        SetBatchModeResult(HCCL_SUCCESS, HCCL_E_UNAVAIL);
        EXPECT_EQ(mesh.SendRecvData(OpParam{}, MakeRankIds(2), data, resources), HCCL_E_UNAVAIL);
        ASSERT_EQ(BatchCalls().size(), 2U);
        EXPECT_FALSE(BatchCalls().front().start);
        EXPECT_TRUE(BatchCalls().back().start);
        ASSERT_FALSE(HandshakeCalls().empty());
        EXPECT_EQ(HandshakeCalls().back().notifyIdx, NOTIFY_IDX_FIN_ACK);

        ResetStubState();
        SetNotifyWaitResult(HCCL_E_INTERNAL);
        SetBatchModeResult(HCCL_SUCCESS, HCCL_E_UNAVAIL);
        EXPECT_EQ(mesh.SendRecvData(OpParam{}, MakeRankIds(2), data, resources), HCCL_E_INTERNAL);
        ASSERT_EQ(BatchCalls().size(), 2U);
        EXPECT_TRUE(BatchCalls().back().start);
    }

    // ---------------------------------------------------------------------------
    // SendRecvNdaMesh：批量 MESH 四阶段握手
    // ---------------------------------------------------------------------------
    TEST_F(InsTempDpuAlltoAllMeshNdaTest, SendRecvNdaMeshPerformsFourPhaseHandshakeAcrossPeers)
    {
        uint8_t hcclBuff[256] = {};
        uint8_t remote[128] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        SetupTemplate(tpl, 0, 1, 4, 32, 64);

        TemplateDataParams params
            = MakeParams(4, {0, 8, 8, 8}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, nullptr, nullptr, hcclBuff, 0);
        ChannelInfo c1 = MakeChannel(
            1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 11, remote, sizeof(remote));
        ChannelInfo c2 = MakeChannel(
            2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 22, remote, sizeof(remote));
        ChannelInfo c3 = MakeChannel(
            3, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 33, remote, sizeof(remote));

        TemplateResource resources;
        resources.channels = {{1, {c1}}, {2, {c2}}, {3, {c3}}};
        EXPECT_EQ(tpl.SendRecvData(OpParam{}, MakeRankIds(4), params, resources), HCCL_SUCCESS);

        // 3 对端批量握手，共 18 次原语。phase 2/3 按对端交错（每个对端先 Wait 再 Write/Record）：
        // Record(ACK)×3 → (Wait(ACK)+Write(DATA_SIGNAL))×3 → (Wait(DATA_SIGNAL)+Record(FIN_ACK))×3 → Wait(FIN_ACK)×3
        ASSERT_EQ(HandshakeCalls().size(), 18u);
        for (u32 p = 0; p < 3; ++p) {
            EXPECT_EQ(HandshakeCalls()[p].kind, HandshakeCall::kNotifyRecord);
            EXPECT_EQ(HandshakeCalls()[p].notifyIdx, NOTIFY_IDX_ACK);
        }
        for (u32 p = 0; p < 3; ++p) {
            EXPECT_EQ(HandshakeCalls()[3 + p * 2].kind, HandshakeCall::kNotifyWait);
            EXPECT_EQ(HandshakeCalls()[3 + p * 2].notifyIdx, NOTIFY_IDX_ACK);
            EXPECT_EQ(HandshakeCalls()[3 + p * 2 + 1].kind, HandshakeCall::kWriteWithNotify);
            EXPECT_EQ(HandshakeCalls()[3 + p * 2 + 1].notifyIdx, NOTIFY_IDX_DATA_SIGNAL);
            const auto& write = HandshakeCalls()[3 + p * 2 + 1];
            EXPECT_EQ(write.src, hcclBuff + (p + 1) * 32);
            EXPECT_EQ(write.dst, remote + 64);
            EXPECT_EQ(write.len, 32u);
        }
        for (u32 p = 0; p < 3; ++p) {
            EXPECT_EQ(HandshakeCalls()[9 + p * 2].kind, HandshakeCall::kNotifyWait);
            EXPECT_EQ(HandshakeCalls()[9 + p * 2].notifyIdx, NOTIFY_IDX_DATA_SIGNAL);
            EXPECT_EQ(HandshakeCalls()[9 + p * 2 + 1].kind, HandshakeCall::kNotifyRecord);
            EXPECT_EQ(HandshakeCalls()[9 + p * 2 + 1].notifyIdx, NOTIFY_IDX_FIN_ACK);
        }
        for (u32 p = 0; p < 3; ++p) {
            EXPECT_EQ(HandshakeCalls()[15 + p].kind, HandshakeCall::kNotifyWait);
            EXPECT_EQ(HandshakeCalls()[15 + p].notifyIdx, NOTIFY_IDX_FIN_ACK);
        }
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, SendRecvNdaMeshRejectsUnsupportedLocation)
    {
        uint8_t hcclBuff[256] = {};
        uint8_t remote[64] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        SetupTemplate(tpl, 0, 1, 4, 32, 64);

        TemplateDataParams params
            = MakeParams(4, {0, 8, 8, 8}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, nullptr, nullptr, hcclBuff, 0);
        ChannelInfo bad = MakeChannel(
            1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_RESERVED, 11, remote, 64);

        TemplateResource resources;
        resources.channels = {{1, {bad}}};
        EXPECT_EQ(tpl.SendRecvData(OpParam{}, MakeRankIds(2), params, resources), HCCL_E_NOT_SUPPORT);
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, SendRecvNdaMeshSkipsZeroLengthWriteForRecvOnlyPeer)
    {
        uint8_t hcclBuff[256] = {};
        uint8_t remote[64] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        SetupTemplate(tpl, 0, 1, 4, 32, 64);

        // peer1 收发都有（sendCounts=8），peer2 纯收（sendCounts=0, recvCounts=8）
        TemplateDataParams params
            = MakeParams(3, {0, 8, 0}, {0, 8, 8}, {0, 0, 0}, {0, 0, 0}, nullptr, nullptr, hcclBuff, 0);
        ChannelInfo c1
            = MakeChannel(1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 11, remote, 64);
        ChannelInfo c2
            = MakeChannel(2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 22, remote, 64);

        TemplateResource resources;
        resources.channels = {{1, {c1}}, {2, {c2}}};
        EXPECT_EQ(tpl.SendRecvData(OpParam{}, MakeRankIds(3), params, resources), HCCL_SUCCESS);

        // Record(ACK)×2 → peer1 Wait(ACK)+Write(DATA_SIGNAL) → peer2 Wait(ACK)+Record(DATA_SIGNAL)
        // → Wait(DATA_SIGNAL)+Record(FIN_ACK)×2 → Wait(FIN_ACK)×2，共 12 次原语
        ASSERT_EQ(HandshakeCalls().size(), 12u);
        EXPECT_EQ(HandshakeCalls()[3].kind, HandshakeCall::kWriteWithNotify); // peer1 正常写
        EXPECT_EQ(HandshakeCalls()[5].kind, HandshakeCall::kNotifyRecord);    // peer2 无数据，补 DATA_SIGNAL
        EXPECT_EQ(HandshakeCalls()[5].notifyIdx, NOTIFY_IDX_DATA_SIGNAL);
    }

    // ---------------------------------------------------------------------------
    // PreCopyDataToCclInBuf / PostCopyDataToRecvBuf：AppendCopy 连续切片合并
    // ---------------------------------------------------------------------------
    TEST_F(InsTempDpuAlltoAllMeshNdaTest, PreCopyCoalescesContinuousRocSlicesIntoOneLocalCopy)
    {
        uint8_t input[256] = {};
        uint8_t hcclBuff[256] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        const u64 n = 8;
        SetupTemplate(tpl, 0, 1, 4, n * 4, 0); // block = n*4 使目的地址连续

        TemplateDataParams params
            = MakeParams(3, {0, n, n}, {0, 0, 0}, {0, n, 2 * n}, {0, 0, 0}, input, nullptr, hcclBuff, 0);
        std::map<u32, std::vector<ChannelInfo>> channels;
        channels[1] = {MakeChannel(1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST)};
        channels[2] = {MakeChannel(2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST)};

        EXPECT_EQ(tpl.PreCopyDataToCclInBuf(MakeRankIds(3), params, channels, tpl.threads_), HCCL_SUCCESS);

        ASSERT_EQ(LocalCopyCalls().size(), 1u); // 两个连续切片合并为一次拷贝
        EXPECT_EQ(LocalCopyCalls()[0].src.addr_, input);
        EXPECT_EQ(LocalCopyCalls()[0].src.offset_, n * 4u);
        EXPECT_EQ(LocalCopyCalls()[0].src.size_, 2 * n * 4u);
        EXPECT_EQ(LocalCopyCalls()[0].dst.addr_, hcclBuff);
        EXPECT_EQ(LocalCopyCalls()[0].dst.offset_, n * 4u);
        EXPECT_EQ(LocalCopyCalls()[0].dst.size_, 2 * n * 4u);
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, PreCopySplitsNonContinuousSlicesIntoSeparateLocalCopies)
    {
        uint8_t input[256] = {};
        uint8_t hcclBuff[256] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        const u64 n = 8;
        SetupTemplate(tpl, 0, 1, 4, 2 * n * 4, 0); // block = 2*n*4 使目的地址不连续

        TemplateDataParams params
            = MakeParams(3, {0, n, n}, {0, 0, 0}, {0, n, 2 * n}, {0, 0, 0}, input, nullptr, hcclBuff, 0);
        std::map<u32, std::vector<ChannelInfo>> channels;
        channels[1] = {MakeChannel(1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST)};
        channels[2] = {MakeChannel(2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST)};

        EXPECT_EQ(tpl.PreCopyDataToCclInBuf(MakeRankIds(3), params, channels, tpl.threads_), HCCL_SUCCESS);

        ASSERT_EQ(LocalCopyCalls().size(), 2u); // 目的不连续拆成两次拷贝
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, PostCopyCoalescesContinuousRocRecvSlices)
    {
        uint8_t output[256] = {};
        uint8_t hcclBuff[256] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        const u64 n = 8;
        SetupTemplate(tpl, 0, 1, 4, n * 4, n * 4); // halfMaxTmpMemSize_ = n*4

        TemplateDataParams params
            = MakeParams(3, {0, 0, 0}, {0, n, n}, {0, 0, 0}, {0, n, 2 * n}, nullptr, output, hcclBuff, 0);
        std::map<u32, std::vector<ChannelInfo>> channels;
        channels[1] = {MakeChannel(1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST)};
        channels[2] = {MakeChannel(2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST)};

        EXPECT_EQ(tpl.PostCopyDataToRecvBuf(MakeRankIds(3), params, channels, tpl.threads_), HCCL_SUCCESS);

        ASSERT_EQ(LocalCopyCalls().size(), 1u);
        EXPECT_EQ(LocalCopyCalls()[0].dst.addr_, output);
        EXPECT_EQ(LocalCopyCalls()[0].dst.offset_, n * 4u);
        EXPECT_EQ(LocalCopyCalls()[0].dst.size_, 2 * n * 4u);
    }

    // ---------------------------------------------------------------------------
    // SendRecvData：固定和可变计数均使用批量 ROCE 握手
    // ---------------------------------------------------------------------------
    TEST_F(InsTempDpuAlltoAllMeshNdaTest, RocePeersInOneLaneUseOnlyTheMainThread)
    {
        const auto ranks = MakeRankIds(5);
        OpParam op{};
        op.opType = HcclCMDType::HCCL_CMD_ALLTOALLV;
        op.all2AllVDataDes.sendType = HCCL_DATA_TYPE_FP32;
        InsTempDpuAlltoAllMeshNda mesh(op, 0, {ranks});
        TopoInfoWithNetLayerDetails topo{};
        topo.level0Topo = Level0Shape::MESH_1D;
        u8 input[32] = {};
        u8 output[32] = {};
        u8 staging[320] = {};
        u8 remote[sizeof(staging)] = {};
        TemplateResource resources;
        resources.threads = {10, 11, 12, 13};
        for (u32 peer : {1u, 2u, 3u, 4u}) {
            const bool crossHost = peer == 1 || peer == 3;
            HcclChannelDesc channel{};
            channel.remoteRank = peer;
            channel.channelProtocol = crossHost ? COMM_PROTOCOL_ROCE : COMM_PROTOCOL_UB_CTP;
            channel.remoteEndpoint.loc.locType
                = crossHost ? EndpointLocType::ENDPOINT_LOC_TYPE_HOST : EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
            MeshChannelDescs().push_back(channel);
            resources.channels[peer] = {MakeChannel(
                peer, channel.channelProtocol, channel.remoteEndpoint.loc.locType, peer, remote, sizeof(remote))};
        }
        AlgResourceRequest request{};
        ASSERT_EQ(mesh.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
        EXPECT_EQ(request.slaveThreadNum, 2u);
        const std::vector<u64> counts(ranks.size(), 1);
        const std::vector<u64> displs(ranks.begin(), ranks.end());
        auto data = MakeParams(5, counts, counts, displs, displs, input, output, staging, 0);
        data.inputSliceStride = 32;
        data.buffInfo.hcclBuff.size = sizeof(staging);
        ASSERT_EQ(mesh.KernelRun(op, data, resources), HCCL_SUCCESS);
        ASSERT_EQ(HandshakeCalls().size(), 12u);
        for (const auto& call : HandshakeCalls()) {
            EXPECT_EQ(call.thread, 10u);
        }
        ASSERT_EQ(GroupSyncCalls().size(), 2u);
        for (const auto& sync : GroupSyncCalls()) {
            EXPECT_EQ(sync.subThreads, (std::vector<ThreadHandle>{11, 12}));
        }
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, TwoRoceLanesReserveOneExtraThreadAndRejoinBeforeSlotReuse)
    {
        constexpr u32 ranks = 8;
        constexpr u64 slotBytes = 32;
        const auto members = MakeRankIds(ranks);
        OpParam op{};
        op.opType = HcclCMDType::HCCL_CMD_ALLTOALLV;
        op.all2AllVDataDes.sendType = HCCL_DATA_TYPE_FP32;
        std::vector<u64> counts(ranks, 1);
        op.all2AllVDataDes.sendCounts = counts.data();
        InsTempDpuAlltoAllMeshNda algorithm(op, 0, {members});
        TopoInfoWithNetLayerDetails topo{};
        topo.level0Topo = Level0Shape::MESH_1D;
        u8 input[128] = {};
        u8 output[128] = {};
        u8 staging[2 * ranks * slotBytes] = {};
        u8 remote[sizeof(staging)] = {};
        TemplateResource resources;
        resources.threads = {10, 11, 12, 13, 14};
        for (u32 peer = 1; peer < ranks; ++peer) {
            const auto protocol = peer < 4 ? COMM_PROTOCOL_UB_CTP : COMM_PROTOCOL_ROCE;
            const auto location
                = peer < 4 ? EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE : EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
            HcclChannelDesc channel{};
            channel.remoteRank = peer;
            channel.channelProtocol = protocol;
            channel.remoteEndpoint.loc.locType = location;
            MeshChannelDescs().push_back(channel);
            resources.channels[peer] = {MakeChannel(peer, protocol, location, 100 + peer, remote, sizeof(remote))};
        }
        AlgResourceRequest request{};
        ASSERT_EQ(algorithm.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.slaveThreadNum, 4u);
        EXPECT_EQ(request.notifyNumOnMainThread, 4u);
        const std::vector<u64> displacements(members.begin(), members.end());
        auto data = MakeParams(ranks, counts, counts, displacements, displacements, input, output, staging, 0);
        data.inputSliceStride = slotBytes;
        data.buffInfo.hcclBuff.size = sizeof(staging);
        ASSERT_EQ(algorithm.KernelRun(op, data, resources), HCCL_SUCCESS);
        const auto& sync = GroupSyncCalls();
        ASSERT_EQ(sync.size(), 3u);
        EXPECT_TRUE(sync[0].beforeTransfer);
        EXPECT_EQ(sync[0].subThreads, (std::vector<ThreadHandle>{11, 12, 13}));
        EXPECT_TRUE(sync[1].beforeTransfer);
        EXPECT_EQ(sync[1].subThreads, (std::vector<ThreadHandle>{14}));
        EXPECT_FALSE(sync[2].beforeTransfer);
        EXPECT_EQ(sync[2].subThreads, (std::vector<ThreadHandle>{11, 12, 13, 14}));
        ASSERT_EQ(HandshakeCalls().size(), 24u);
        for (const auto& call : HandshakeCalls()) {
            EXPECT_EQ(call.thread, (call.channel & 1U) ? 14u : 10u);
        }
        ASSERT_EQ(WriteCalls().size(), 3u);
        for (size_t peer = 0; peer < WriteCalls().size(); ++peer) {
            EXPECT_EQ(WriteCalls()[peer].thread, resources.threads[peer + 1]);
        }
        ResetStubState();
        op.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
        ASSERT_EQ(algorithm.KernelRun(op, data, resources), HCCL_SUCCESS);
        ASSERT_EQ(GroupSyncCalls().size(), 2u);
        for (const auto& call : HandshakeCalls()) {
            EXPECT_EQ(call.thread, 10u);
        }
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, SendRecvDataRoutesAlltoallRocPeersToMeshBatch)
    {
        uint8_t input[256] = {};
        uint8_t output[256] = {};
        uint8_t hcclBuff[256] = {};
        uint8_t remote[64] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        SetupTemplate(tpl, 0, 1, 4, 32, 64);

        OpParam param{};
        param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
        std::strncpy(param.algTag, "ut", sizeof(param.algTag));

        TemplateDataParams params
            = MakeParams(4, {0, 8, 8, 8}, {0, 8, 8, 8}, {0, 0, 0, 0}, {0, 0, 0, 0}, input, output, hcclBuff, 0);
        TemplateResource resource;
        resource.channels[1] = {
            MakeChannel(1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 11, remote, 64)};
        resource.channels[2] = {
            MakeChannel(2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 22, remote, 64)};
        resource.channels[3] = {
            MakeChannel(3, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 33, remote, 64)};

        EXPECT_EQ(tpl.SendRecvData(param, MakeRankIds(4), params, resource), HCCL_SUCCESS);

        // batch 窗口：End 一次进入批量，Start 一次恢复
        ASSERT_EQ(BatchCalls().size(), 2u);
        EXPECT_FALSE(BatchCalls()[0].start);
        EXPECT_TRUE(BatchCalls()[1].start);
        // 3 对端批量 MESH
        // 握手（Record(ACK)/Wait(ACK)/Write(DATA_SIGNAL)/Wait(DATA_SIGNAL)/Record(FIN_ACK)/Wait(FIN_ACK) 各 3 次）
        ASSERT_EQ(HandshakeCalls().size(), 18u);
        EXPECT_EQ(WriteCalls().size(), 0u);
    }

    TEST_F(InsTempDpuAlltoAllMeshNdaTest, VariableCountMeshBatchesSendOnlyAndRecvOnlyPeers)
    {
        uint8_t input[256] = {};
        uint8_t output[256] = {};
        uint8_t hcclBuff[256] = {};
        uint8_t remote[64] = {};
        InsTempDpuAlltoAllMeshNda tpl;
        SetupTemplate(tpl, 0, 1, 4, 32, 64);

        OpParam param{};
        param.opType = HcclCMDType::HCCL_CMD_ALLTOALLV;
        std::strncpy(param.algTag, "ut", sizeof(param.algTag));

        TemplateDataParams params
            = MakeParams(3, {0, 8, 0}, {0, 0, 5}, {0, 0, 0}, {0, 0, 0}, input, output, hcclBuff, 0);
        TemplateResource resource;
        resource.channels[1] = {
            MakeChannel(1, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 11, remote, 64)};
        resource.channels[2] = {
            MakeChannel(2, CommProtocol::COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 22, remote, 64)};

        for (auto type : {HcclCMDType::HCCL_CMD_ALLTOALLV, HcclCMDType::HCCL_CMD_ALLTOALLVC}) {
            ResetStubState();
            param.opType = type;
            ASSERT_EQ(tpl.SendRecvData(param, MakeRankIds(3), params, resource), HCCL_SUCCESS);
            ASSERT_EQ(BatchCalls().size(), 2u);
            const auto& calls = HandshakeCalls();
            ASSERT_EQ(calls.size(), 12u);
            EXPECT_EQ(calls[0].kind, HandshakeCall::kNotifyRecord);
            EXPECT_EQ(calls[1].kind, HandshakeCall::kNotifyRecord);
            EXPECT_EQ(calls[0].channel, 11u);
            EXPECT_EQ(calls[1].channel, 22u);
            EXPECT_EQ(calls[3].kind, HandshakeCall::kWriteWithNotify);
            EXPECT_EQ(calls[3].len, 32u);
            EXPECT_EQ(calls[5].kind, HandshakeCall::kNotifyRecord);
            EXPECT_EQ(calls[5].notifyIdx, NOTIFY_IDX_DATA_SIGNAL);
            EXPECT_EQ(calls[10].notifyIdx, NOTIFY_IDX_FIN_ACK);
            EXPECT_EQ(calls[11].notifyIdx, NOTIFY_IDX_FIN_ACK);
        }
    }

} // namespace
} // namespace nda_ut

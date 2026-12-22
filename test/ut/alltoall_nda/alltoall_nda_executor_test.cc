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

#include <algorithm>
#include <cstring>

#include "coll_alg_v2_exec_registry.h"
#include "alg_attrs_registry.h"

#undef REGISTER_EXEC_V2
#define REGISTER_EXEC_V2(type, name, insCollAlgBase, AlgTopoMatch, InsAlgTemplate)
#undef REGISTER_ALG_ATTRS
#define REGISTER_ALG_ATTRS(algoName, ...)

#include "ins_v2_all_to_all_v_serial_sole_executor.cc"

namespace nda_ut {
namespace {

    OpParam MakeExecutorOpParam(
        HcclCMDType opType, HcclDataType dataType, const u64* sendCounts, const u64* recvCounts, const u64* sdispls,
        const u64* rdispls)
    {
        OpParam op{};
        op.opType = opType;
        std::strncpy(op.algTag, "ut", sizeof(op.algTag));
        op.all2AllVDataDes.sendType = dataType;
        op.all2AllVDataDes.recvType = dataType;
        op.all2AllVDataDes.sendCounts = const_cast<u64*>(sendCounts);
        op.all2AllVDataDes.recvCounts = const_cast<u64*>(recvCounts);
        op.all2AllVDataDes.sdispls = const_cast<u64*>(sdispls);
        op.all2AllVDataDes.rdispls = const_cast<u64*>(rdispls);
        return op;
    }

    struct UnusedTopoMatch {
        HcclResult MatchTopo(TopoInfoWithNetLayerDetails*, AlgHierarchyInfoForAllLevel&, const AlgAttrs&)
        {
            return HCCL_E_NOT_SUPPORT;
        }
    };

    class MeshRecordingTemplate : public InsTempDpuAlltoAllMeshNda {
    public:
        using InsTempDpuAlltoAllMeshNda::InsTempDpuAlltoAllMeshNda;
        inline static std::vector<TemplateDataParams> rounds;

        HcclResult KernelRun(const OpParam&, const TemplateDataParams& data, TemplateResource&) override
        {
            rounds.push_back(data);
            return HCCL_SUCCESS;
        }
    };

    class SerialMeshExecutorTest : public ::testing::Test {
    protected:
        void SetUp() override
        {
            ResetStubState();
            MeshRecordingTemplate::rounds.clear();
        }

        void Prepare(u32 rank, const std::vector<u64>& peerCounts, const std::vector<u64>& cclBytes)
        {
            const u32 rankSize = peerCounts.size();
            counts = peerCounts;
            displs.resize(rankSize);
            memory.resize(rankSize);
            std::vector<u32> ranks;
            context = {};
            context.channels.resize(1);
            u64 total = 0;
            for (u32 peer = 0; peer < rankSize; ++peer) {
                ranks.push_back(peer);
                displs[peer] = total;
                total += counts[peer];
                memory[peer].resize(cclBytes[peer]);
                if (peer != rank) {
                    context.channels.front().push_back(MakeChannel(
                        peer, COMM_PROTOCOL_ROCE, EndpointLocType::ENDPOINT_LOC_TYPE_HOST, 100 + peer,
                        memory[peer].data(), cclBytes[peer]));
                }
            }
            input.resize(total);
            output.resize(total);
            param = MakeExecutorOpParam(
                HcclCMDType::HCCL_CMD_ALLTOALLV, HCCL_DATA_TYPE_FP32, counts.data(), counts.data(), displs.data(),
                displs.data());
            param.inputPtr = input.data();
            param.outputPtr = output.data();
            param.varMemSize = ALL_TO_ALL_V_VECTOR_NUM * rankSize * sizeof(u64);
            context.topoInfo.userRank = rank;
            context.topoInfo.userRankSize = rankSize;
            context.algHierarchyInfo.infos = {{ranks}};
            context.cclMem.addr = memory[rank].data();
            context.cclMem.size = cclBytes[rank];
            context.threads = {1};
        }

        void PrepareTwoPods(u32 rank, u32 firstPod, u32 secondPod, u64 count)
        {
            const u32 ranks = firstPod + secondPod;
            Prepare(rank, std::vector<u64>(ranks, count), std::vector<u64>(ranks, 2 * ranks * HCCL_MIN_SLICE_ALIGN));
            param.opMode = OpMode::OPBASE;
            param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
            for (auto& channel : context.channels.front()) {
                if ((channel.remoteRank < firstPod) == (rank < firstPod)) {
                    channel.protocol = COMM_PROTOCOL_UB_CTP;
                    channel.locationType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
                    context.threads.push_back(2 + channel.remoteRank);
                }
            }
            // 预留第二条 RoCE 流，定长单轮仍应只使用主流。
            context.threads.push_back(2 + ranks);
        }

        void ExpectStagedRoceWrite(u32 rank, u32 peer, const HandshakeCall& write) const
        {
            // 本用例每个对端发送 64 B，CCL_IN 槽位间隔 128 B，预拷贝不会合并。
            const u64 slotOffset = peer * HCCL_MIN_SLICE_ALIGN;
            const auto& copies = LocalCopyCalls();
            const auto staged = std::find_if(copies.begin(), copies.end(), [&](const LocalCopyCall& copy) {
                return copy.dst.addr_ == memory[rank].data() && copy.dst.offset_ == slotOffset;
            });
            ASSERT_NE(staged, copies.end());
            EXPECT_EQ(staged->thread, context.threads.front());
            EXPECT_EQ(staged->src.addr_, input.data());
            EXPECT_EQ(staged->src.offset_, displs[peer] * sizeof(float));
            EXPECT_EQ(staged->src.size_, counts[peer] * sizeof(float));
            EXPECT_EQ(staged->dst.size_, staged->src.size_);

            // 远端写从预拷贝的目标槽位读取，写入对端 CCL_OUT 中本 rank 的槽位。
            EXPECT_EQ(write.src, static_cast<const u8*>(staged->dst.addr_) + staged->dst.offset_);
            EXPECT_EQ(write.dst, memory[peer].data() + context.cclMem.size / 2 + rank * HCCL_MIN_SLICE_ALIGN);
            EXPECT_EQ(write.len, staged->dst.size_);
        }

        template <typename MeshTemplate = MeshRecordingTemplate>
        HcclResult Run()
        {
            InsV2AlltoAllVSerialSoleExecutor<UnusedTopoMatch, MeshTemplate> executor;
            return executor.Orchestrate(param, context);
        }

        OpParam param{};
        AlgResourceCtxSerializable context{};
        std::vector<u64> counts;
        std::vector<u64> displs;
        std::vector<std::vector<u8>> memory;
        std::vector<float> input;
        std::vector<float> output;
    };

    TEST_F(SerialMeshExecutorTest, MeshKeepsOuterBatchAndPeerOrderAcrossPodSizes)
    {
        struct PodSizes {
            u32 first;
            u32 second;
        };
        const PodSizes layouts[] = {{2, 2}, {4, 4}, {8, 4}, {8, 8}};
        for (const auto& [first, second] : layouts) {
            const u32 ranks = first + second;
            SCOPED_TRACE(ranks);
            for (u32 rank = 0; rank < ranks; ++rank) {
                SCOPED_TRACE(rank);
                ResetStubState();
                PrepareTwoPods(rank, first, second, 16);
                const u32 peers = rank < first ? second : first;
                ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
                EXPECT_EQ(BatchModeCallCount(), 0U);
                EXPECT_EQ(WriteCalls().size(), ranks - peers - 1);
                ASSERT_EQ(GroupSyncCalls().size(), 2U);
                EXPECT_EQ(GroupSyncCalls().back().handshakeCount, 6 * peers);
                const auto& calls = HandshakeCalls();
                ASSERT_EQ(calls.size(), 6 * peers);
                u32 previousDistance = 0;
                for (u32 p = 0; p < peers; ++p) {
                    ASSERT_GE(calls[p].channel, 100U);
                    ASSERT_LT(calls[p].channel, 100U + ranks);
                    const u32 peer = static_cast<u32>(calls[p].channel - 100U);
                    EXPECT_NE(peer < first, rank < first);
                    EXPECT_GT(rank ^ peer, previousDistance);
                    previousDistance = rank ^ peer;
                    const u32 tx = peers + 2 * p;
                    const u32 rx = 3 * peers + 2 * p;
                    for (u32 i : {p, tx, tx + 1, rx, rx + 1, 5 * peers + p}) {
                        EXPECT_EQ(calls[i].channel, 100U + peer);
                        EXPECT_EQ(calls[i].thread, context.threads.front());
                    }
                    EXPECT_EQ(calls[p].kind, HandshakeCall::kNotifyRecord);
                    EXPECT_EQ(calls[p].notifyIdx, NOTIFY_IDX_ACK);
                    EXPECT_EQ(calls[tx].kind, HandshakeCall::kNotifyWait);
                    EXPECT_EQ(calls[tx].notifyIdx, NOTIFY_IDX_ACK);
                    const auto& write = calls[tx + 1];
                    EXPECT_EQ(write.kind, HandshakeCall::kWriteWithNotify);
                    ExpectStagedRoceWrite(rank, peer, write);
                    EXPECT_EQ(write.notifyIdx, NOTIFY_IDX_DATA_SIGNAL);
                    EXPECT_EQ(calls[rx].kind, HandshakeCall::kNotifyWait);
                    EXPECT_EQ(calls[rx].notifyIdx, NOTIFY_IDX_DATA_SIGNAL);
                    EXPECT_EQ(calls[rx + 1].kind, HandshakeCall::kNotifyRecord);
                    EXPECT_EQ(calls[rx + 1].notifyIdx, NOTIFY_IDX_FIN_ACK);
                    EXPECT_EQ(calls[5 * peers + p].kind, HandshakeCall::kNotifyWait);
                    EXPECT_EQ(calls[5 * peers + p].notifyIdx, NOTIFY_IDX_FIN_ACK);
                }
            }
        }
    }

    TEST_F(SerialMeshExecutorTest, MeshSupportsLargeSingleRoundTransfers)
    {
        constexpr u64 peerBytes = 512 * 1024;
        constexpr u64 count = peerBytes / sizeof(float);
        Prepare(0, {count, count}, {4 * peerBytes, 4 * peerBytes});
        param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
        param.opMode = OpMode::OPBASE;
        ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
        EXPECT_EQ(BatchModeCallCount(), 0U);
        ASSERT_EQ(HandshakeCalls().size(), 6U);
        EXPECT_EQ(HandshakeCalls()[2].len, peerBytes);
    }

    TEST_F(SerialMeshExecutorTest, MeshUsesOnlyActivePeersInEachVariableCountRound)
    {
        for (auto type : {HcclCMDType::HCCL_CMD_ALLTOALLV, HcclCMDType::HCCL_CMD_ALLTOALLVC}) {
            ResetStubState();
            Prepare(0, {0, 0, 1, 33}, {1024, 1024, 1024, 1024});
            param.opType = type;
            context.threads = {10, 11};
            ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
            // 首轮两个有效对端，尾轮只有对端 3 在第二条 RoCE 流上收发。
            EXPECT_EQ(BatchModeCallCount(), 0U);
            const auto& calls = HandshakeCalls();
            ASSERT_EQ(calls.size(), 18U);
            EXPECT_EQ(calls[3].len, sizeof(float));
            EXPECT_EQ(calls[5].len, 32 * sizeof(float));
            EXPECT_EQ(calls[14].len, sizeof(float));
            for (size_t i = 12; i < calls.size(); ++i) {
                EXPECT_EQ(calls[i].channel, 103U);
                EXPECT_EQ(calls[i].thread, 11U);
            }
        }
    }

    TEST_F(SerialMeshExecutorTest, MeshKeepsFp16TailAndSymmetricLaneSelection)
    {
        // 每个 128 B 槽放 64 个 FP16 元素。第二轮只剩一个元素。
        for (bool symmetric : {false, true}) {
            SCOPED_TRACE(symmetric);
            ResetStubState();
            Prepare(0, {65, 65, 65, 65}, {1024, 1024, 1024, 1024});
            param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
            param.opMode = OpMode::OPBASE;
            param.all2AllVDataDes.sendType = HCCL_DATA_TYPE_FP16;
            param.all2AllVDataDes.recvType = HCCL_DATA_TYPE_FP16;
            param.supportSymmetricMemory = symmetric;
            context.threads = {10, 11};

            ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
            EXPECT_EQ(BatchModeCallCount(), 0U);
            const auto& calls = HandshakeCalls();
            ASSERT_EQ(calls.size(), 36U);
            EXPECT_EQ(GroupSyncCalls().size(), symmetric ? 0U : 4U);
            for (size_t i = 0; i < calls.size(); ++i) {
                const auto& call = calls[i];
                const bool secondLane = !symmetric && (call.channel & 1U) != 0;
                EXPECT_EQ(call.thread, secondLane ? 11U : 10U);
            }
            for (size_t peer = 0; peer < 3; ++peer) {
                const size_t write = 4 + 2 * peer;
                EXPECT_EQ(calls[write].kind, HandshakeCall::kWriteWithNotify);
                EXPECT_EQ(calls[write].len, 128U);
                EXPECT_EQ(calls[18 + write].kind, HandshakeCall::kWriteWithNotify);
                EXPECT_EQ(calls[18 + write].len, 2U);
            }
        }
    }

    TEST_F(SerialMeshExecutorTest, SecondPeerWaitFailureStopsBeforeJoinWithoutSwitchingBatchMode)
    {
        Prepare(0, {1, 1, 1}, {768, 768, 768});
        context.threads = {10, 11};
        struct Failure {
            size_t nthWait;
            u32 notifyIdx;
            size_t handshakeCount;
        };
        // 两个对端分别走两条 RoCE 流。在第二个对端失败时，第一个对端已有原语入队。
        const Failure failures[] = {
            {2, NOTIFY_IDX_ACK, 5},
            {4, NOTIFY_IDX_DATA_SIGNAL, 9},
            {6, NOTIFY_IDX_FIN_ACK, 12},
        };
        for (const auto& failure : failures) {
            SCOPED_TRACE(failure.nthWait);
            ResetStubState();
            SetNotifyWaitResultNth(failure.nthWait, HCCL_E_INTERNAL);
            EXPECT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_E_INTERNAL);
            EXPECT_EQ(BatchModeCallCount(), 0U);
            ASSERT_EQ(HandshakeCalls().size(), failure.handshakeCount);
            const auto& last = HandshakeCalls().back();
            EXPECT_EQ(last.kind, HandshakeCall::kNotifyWait);
            EXPECT_EQ(last.channel, 102U);
            EXPECT_EQ(last.notifyIdx, failure.notifyIdx);
            ASSERT_EQ(GroupSyncCalls().size(), 1U);
            EXPECT_TRUE(GroupSyncCalls().front().beforeTransfer);
        }
    }

    TEST_F(SerialMeshExecutorTest, MeshStopsBeforeJoinOnWriteFailure)
    {
        PrepareTwoPods(3, 2, 2, 16);
        SetWriteWithNotifyResult(HCCL_E_PARA);
        EXPECT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_E_PARA);
        EXPECT_EQ(HandshakeCalls().size(), 4U);
        EXPECT_EQ(BatchModeCallCount(), 0U);
        EXPECT_EQ(GroupSyncCalls().size(), 1U);
    }

    TEST_F(SerialMeshExecutorTest, AllThreeOperatorsUseTheSameRoundAndTailOffsets)
    {
        Prepare(0, {33, 33, 33, 33}, {1024, 1024, 1024, 1024});
        for (auto type :
             {HcclCMDType::HCCL_CMD_ALLTOALL, HcclCMDType::HCCL_CMD_ALLTOALLV, HcclCMDType::HCCL_CMD_ALLTOALLVC}) {
            param.opType = type;
            for (bool symmetric : {false, true}) {
                param.supportSymmetricMemory = symmetric;
                auto& rounds = MeshRecordingTemplate::rounds;
                rounds.clear();
                ASSERT_EQ(Run(), HCCL_SUCCESS);
                ASSERT_EQ(rounds.size(), 2U);
                EXPECT_EQ(rounds[0].count, 32U);
                EXPECT_EQ(rounds[1].count, 1U);
                EXPECT_EQ(rounds[0].inputSliceStride, 128U);
                EXPECT_EQ(rounds[1].inputSliceStride, 128U);
                EXPECT_EQ(rounds[1].sendCounts, std::vector<u64>(4, 1));
                EXPECT_EQ(rounds[1].sdispls, (std::vector<u64>{32, 65, 98, 131}));
                EXPECT_EQ(rounds[1].rdispls, rounds[1].sdispls);
                EXPECT_FALSE(rounds[1].enableRemoteMemAccess);
            }
        }
    }

    TEST_F(SerialMeshExecutorTest, SymmetricFixedCountKeepsCompactSingleRound)
    {
        Prepare(0, {7, 7}, {1024, 1024});
        param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
        param.supportSymmetricMemory = true;
        ASSERT_EQ(Run(), HCCL_SUCCESS);
        ASSERT_EQ(MeshRecordingTemplate::rounds.size(), 1U);
        EXPECT_EQ(MeshRecordingTemplate::rounds[0].inputSliceStride, 28U);
    }

    TEST_F(SerialMeshExecutorTest, VariableCountsAgreeOnSlotStrideAcrossRanks)
    {
        for (auto type : {HcclCMDType::HCCL_CMD_ALLTOALLV, HcclCMDType::HCCL_CMD_ALLTOALLVC}) {
            MeshRecordingTemplate::rounds.clear();
            for (u32 rank : {0U, 1U}) {
                Prepare(rank, {rank == 0 ? 32U : 1U, 1U}, {1024, 1024});
                param.opType = type;
                param.supportSymmetricMemory = true;
                ASSERT_EQ(Run(), HCCL_SUCCESS);
            }
            const auto& rounds = MeshRecordingTemplate::rounds;
            ASSERT_EQ(rounds.size(), 2U);
            EXPECT_EQ(rounds[0].count, 32U);
            EXPECT_EQ(rounds[1].count, 1U);
            EXPECT_EQ(rounds[0].inputSliceStride, 256U);
            EXPECT_EQ(rounds[1].inputSliceStride, rounds[0].inputSliceStride);
        }
    }

    TEST_F(SerialMeshExecutorTest, DifferentCclSizesAgreeOnRemoteOffsetsAndChunkLengths)
    {
        for (u32 rank : {0U, 1U}) {
            ResetStubState();
            const u32 peer = 1 - rank;
            std::vector<u64> peerCounts(2, 0);
            peerCounts[peer] = 40;
            Prepare(rank, peerCounts, {1024, 512});
            ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
            std::vector<u64> lengths;
            for (const auto& call : HandshakeCalls()) {
                if (call.kind == HandshakeCall::kWriteWithNotify) {
                    EXPECT_EQ(call.src, memory[rank].data() + peer * 128);
                    EXPECT_EQ(call.dst, memory[peer].data() + 256 + rank * 128);
                    lengths.push_back(call.len);
                }
            }
            EXPECT_EQ(lengths, (std::vector<u64>{128, 32}));
            std::vector<u64> received;
            for (const auto& copy : LocalCopyCalls()) {
                if (copy.dst.addr_ == output.data()) {
                    EXPECT_EQ(copy.src.addr_, memory[rank].data());
                    EXPECT_EQ(copy.src.offset_, 256U + peer * 128U);
                    EXPECT_EQ(copy.dst.offset_, received.empty() ? 0U : 128U);
                    received.push_back(copy.dst.size_);
                }
            }
            EXPECT_EQ(received, lengths);
        }
    }

    TEST_F(SerialMeshExecutorTest, CachedMeshReservationServesLaterNonSymmetricRounds)
    {
        constexpr u32 ranks = 4;
        Prepare(0, {33, 33, 33, 33}, {1024, 1024, 1024, 1024});
        param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
        param.opMode = OpMode::OPBASE;
        TopoInfoWithNetLayerDetails topo{};
        topo.level0Topo = Level0Shape::MESH_1D;
        InsTempDpuAlltoAllMeshNda mesh(param, 0, {MakeRankIds(ranks)});
        for (u32 peer = 1; peer < ranks; ++peer) {
            HcclChannelDesc desc{};
            desc.remoteRank = peer;
            desc.channelProtocol = COMM_PROTOCOL_ROCE;
            desc.remoteEndpoint.loc.locType = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
            MeshChannelDescs().push_back(desc);
        }
        const auto setFixedCount = [&](u64 count) {
            for (u32 peer = 0; peer < ranks; ++peer) {
                counts[peer] = count;
                displs[peer] = peer * count;
            }
        };
        // Either a small ordinary call or a symmetric call can create this OPBASE context.
        for (bool symmetric : {false, true}) {
            SCOPED_TRACE(symmetric);
            setFixedCount(symmetric ? 33U : 1U);
            param.supportSymmetricMemory = symmetric;
            AlgResourceRequest request{};
            ASSERT_EQ(mesh.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
            ASSERT_EQ(request.slaveThreadNum, 1U);
            EXPECT_EQ(request.notifyNumOnMainThread, 1U);
            context.threads = {10, 11};
            HandshakeCalls().clear();
            ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
            ASSERT_FALSE(HandshakeCalls().empty());
            for (const auto& call : HandshakeCalls()) {
                EXPECT_EQ(call.thread, 10U);
            }

            setFixedCount(33);
            param.supportSymmetricMemory = false;
            HandshakeCalls().clear();
            ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
            ASSERT_EQ(HandshakeCalls().size(), 36U); // Two rounds, three peers, six handshakes per peer.
            for (const auto& call : HandshakeCalls()) {
                EXPECT_EQ(call.thread, call.channel % 2 == 0 ? 10U : 11U);
            }
        }
    }

    TEST_F(SerialMeshExecutorTest, FixedMeshRejoinsBothRoceLanesInFullAndTailRounds)
    {
        // 128-byte slots hold 32 FP32 values. Each peer sends one full slot and a one-element tail.
        Prepare(0, {33, 33, 33, 33}, {1024, 1024, 1024, 1024});
        param.opType = HcclCMDType::HCCL_CMD_ALLTOALL;
        param.supportSymmetricMemory = false;
        context.threads = {10, 11, 12}; // main/even RoCE peer, UB peer, odd RoCE peer
        auto& ub = context.channels.front().front();
        ASSERT_EQ(ub.remoteRank, 1U);
        ub.protocol = COMM_PROTOCOL_UB_CTP;
        ub.locationType = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
        ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);

        constexpr size_t handshakesPerRound = 12; // six per RoCE peer
        const auto& sync = GroupSyncCalls();
        const auto& handshakes = HandshakeCalls();
        ASSERT_EQ(sync.size(), 6U);
        ASSERT_EQ(handshakes.size(), 2 * handshakesPerRound);
        EXPECT_EQ(BatchModeCallCount(), 0U);
        for (size_t round = 0; round < 2; ++round) {
            SCOPED_TRACE(round);
            const auto& ubStart = sync[round * 3];
            const auto& roceStart = sync[round * 3 + 1];
            const auto& join = sync[round * 3 + 2];
            EXPECT_TRUE(ubStart.beforeTransfer);
            EXPECT_TRUE(roceStart.beforeTransfer);
            EXPECT_FALSE(join.beforeTransfer);
            EXPECT_EQ(ubStart.subThreads, (std::vector<ThreadHandle>{11}));
            EXPECT_EQ(roceStart.subThreads, (std::vector<ThreadHandle>{12}));
            EXPECT_EQ(join.subThreads, (std::vector<ThreadHandle>{11, 12}));
            EXPECT_EQ(roceStart.notifyIndices, (std::vector<u32>{0}));
            EXPECT_EQ(join.notifyIndices, (std::vector<u32>{0, 1}));
            EXPECT_EQ(roceStart.handshakeCount, round * handshakesPerRound);
            EXPECT_EQ(join.handshakeCount, (round + 1) * handshakesPerRound);

            // 本轮两份预拷贝在第二条 RoCE 流启动前完成编排，尾轮复用槽位必须排在上轮汇合之后。
            EXPECT_EQ(roceStart.localCopyCount, ubStart.localCopyCount + 2);
            if (round > 0) {
                EXPECT_LT(sync[round * 3 - 1].localCopyCount, ubStart.localCopyCount);
            }
            std::vector<ChannelHandle> writeChannels;
            for (size_t i = round * handshakesPerRound; i < (round + 1) * handshakesPerRound; ++i) {
                const auto& call = handshakes[i];
                ASSERT_TRUE(call.channel == 102 || call.channel == 103);
                EXPECT_EQ(call.thread, call.channel == 102 ? 10U : 12U);
                if (call.kind == HandshakeCall::kWriteWithNotify) {
                    writeChannels.push_back(call.channel);
                    EXPECT_EQ(call.len, round == 0 ? 128U : 4U);
                    if (round > 0) {
                        EXPECT_EQ(call.src, handshakes[i - handshakesPerRound].src);
                    }
                }
            }
            EXPECT_EQ(writeChannels, (std::vector<ChannelHandle>{102, 103}));
        }
    }

    TEST_F(SerialMeshExecutorTest, SmallCclSlotsFitWholeElements)
    {
        Prepare(0, {0, 15, 0}, {256, 256, 256});
        ASSERT_EQ(Run(), HCCL_SUCCESS);
        const auto& rounds = MeshRecordingTemplate::rounds;
        ASSERT_EQ(rounds.size(), 2U);
        EXPECT_EQ(rounds[0].inputSliceStride, 40U);
        EXPECT_EQ(rounds[0].sendCounts[1], 10U);
        EXPECT_EQ(rounds[1].sendCounts[1], 5U);
        EXPECT_EQ(rounds[1].sdispls[1], 10U);
    }

    TEST_F(SerialMeshExecutorTest, CclTooSmallForOneElementStopsBeforeKernel)
    {
        Prepare(0, {0, 1}, {4, 1024});
        EXPECT_EQ(Run(), HCCL_E_INTERNAL);
        EXPECT_TRUE(MeshRecordingTemplate::rounds.empty());
    }

    TEST_F(SerialMeshExecutorTest, MissingPeerChannelStopsBeforeKernel)
    {
        Prepare(0, {0, 1, 1}, {1024, 1024, 1024});
        context.channels.front().pop_back();
        EXPECT_EQ(Run(), HCCL_E_PARA);
        EXPECT_TRUE(MeshRecordingTemplate::rounds.empty());
    }

    TEST_F(SerialMeshExecutorTest, SingleRankCopiesSelfWithoutCcl)
    {
        Prepare(0, {129}, {0});
        param.supportSymmetricMemory = true;
        ASSERT_EQ(Run<InsTempDpuAlltoAllMeshNda>(), HCCL_SUCCESS);
        ASSERT_EQ(LocalCopyCalls().size(), 1U);
        EXPECT_EQ(LocalCopyCalls()[0].src.count_, 129U);
        EXPECT_EQ(LocalCopyCalls()[0].dst.addr_, output.data());
        EXPECT_TRUE(HandshakeCalls().empty());
    }

} // namespace
} // namespace nda_ut

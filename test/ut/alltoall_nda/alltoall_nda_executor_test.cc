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

            std::vector<ChannelHandle> writeChannels;
            for (size_t i = round * handshakesPerRound; i < (round + 1) * handshakesPerRound; ++i) {
                const auto& call = handshakes[i];
                ASSERT_TRUE(call.channel == 102 || call.channel == 103);
                EXPECT_EQ(call.thread, call.channel == 102 ? 10U : 12U);
                if (call.kind == HandshakeCall::kWriteWithNotify) {
                    writeChannels.push_back(call.channel);
                    EXPECT_EQ(call.len, round == 0 ? 128U : 4U);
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

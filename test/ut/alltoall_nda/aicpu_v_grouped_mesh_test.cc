/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <numeric>
#include <set>
#include <string_view>
#include <type_traits>

#include "ins_temp_all_gather_mesh_1D.h"
#include "ins_temp_all_gather_v_mesh_1D.h"
#include "ins_temp_all_gather_mesh_1D_intra.h"
#include "ins_temp_gather_mesh_1D_intra.h"
#include "ins_temp_reduce_scatter_mesh_1D_intra.h"
#include "aicpu/ins_temp_reduce_scatter_mesh_1D.h"
#include "aicpu/ins_temp_reduce_scatter_v_mesh_1D.h"
#include "nda_test_access.h"

namespace nda_ut {
namespace {

    constexpr u32 GROUP_SIZE = 16;
    constexpr u32 RANK_COUNT = 19;
    constexpr u32 MY_INDEX = 7;
    constexpr u64 SLICE_STRIDE = 1024;

    class AicpuVMeshGroupedTest : public ::testing::Test {
    protected:
        void SetUp() override { ResetStubState(); }
        void TearDown() override { ResetStubState(); }

        template <typename Mesh>
        void CheckPlainMesh(u32 requestedChannels = 2)
        {
            const auto ranks = MakeSparseRanks();
            OpParam op = MakeOp();
            Mesh mesh(op, ranks[MY_INDEX], {ranks});
            TemplateResource resource{};
            MakeChannels(ranks, 2, requestedChannels, resource);
            ASSERT_NO_FATAL_FAILURE(CheckResource(mesh, op, requestedChannels * GROUP_SIZE, resource));

            auto data = MakeData(SLICE_STRIDE);
            if constexpr (std::is_same_v<Mesh, InsTempAllGatherVMesh1D>) {
                for (auto& displacement : data.allRankDispls) {
                    displacement /= sizeof(float);
                }
            }
            data.allRankSliceSize[0] = 0;
            ASSERT_EQ(mesh.KernelRun(op, data, resource), HCCL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(CheckTwoRounds(2, requestedChannels, resource.threads));

            std::map<void*, std::vector<u64>> writesByPeer;
            for (const auto& write : WriteCalls()) {
                ASSERT_EQ(write.txDst.size(), 1U);
                writesByPeer[write.txDst[0].addr_].push_back(write.txDst[0].size_);
            }
            ASSERT_EQ(writesByPeer.size(), RANK_COUNT - 1);
            for (u32 rank = 0; rank < RANK_COUNT; ++rank) {
                if (rank != MY_INDEX) {
                    const auto& sizes = writesByPeer[remote_[rank].data()];
                    ASSERT_EQ(sizes.size(), 2U);
                    const u64 expectedBytes
                        = std::is_same_v<Mesh, InsTempAllGatherVMesh1D> ? SLICE_STRIDE : data.allRankSliceSize[rank];
                    EXPECT_EQ(sizes[0] + sizes[1], expectedBytes);
                }
            }
        }

        template <typename Mesh>
        void CheckIntraMesh(std::string_view algName, u32 firstPeerQueue, bool copyInFirstRound = false)
        {
            const auto ranks = MakeSparseRanks();
            OpParam op = MakeOp();
            op.DataDes.dataType = HCCL_DATA_TYPE_FP32;
            ASSERT_LT(algName.size(), sizeof(op.algName));
            std::copy(algName.begin(), algName.end(), op.algName);
            Mesh mesh(op, ranks[MY_INDEX], {ranks});
            TemplateResource resource{};
            MakeChannels(ranks, 1, 1, resource);
            ASSERT_NO_FATAL_FAILURE(CheckResource(mesh, op, GROUP_SIZE + firstPeerQueue, resource));

            auto data = MakeData(SLICE_STRIDE);
            data.count = SLICE_STRIDE / sizeof(float);
            data.inputSliceStride = SLICE_STRIDE;
            data.outputRepeatStride = RANK_COUNT * SLICE_STRIDE;
            std::fill(data.allRankProcessedDataCount.begin(), data.allRankProcessedDataCount.end(), data.count);
            ASSERT_EQ(mesh.KernelRun(op, data, resource), HCCL_SUCCESS);
            ASSERT_NO_FATAL_FAILURE(CheckTwoRounds(1, 1, resource.threads, firstPeerQueue));

            std::set<void*> writtenPeers;
            for (u32 rank = 0; rank < ranks.size(); ++rank) {
                if (rank != MY_INDEX) {
                    writtenPeers.insert(remote_[rank].data());
                }
            }
            for (const auto& write : WriteCalls()) {
                ASSERT_EQ(write.txDst.size(), 1U);
                EXPECT_EQ(writtenPeers.erase(write.txDst[0].addr_), 1U);
            }
            EXPECT_TRUE(writtenPeers.empty());
            if (copyInFirstRound) {
                const auto& sync = GroupSyncCalls();
                EXPECT_EQ(sync[0].localCopyCount, 0U);
                EXPECT_EQ(sync[1].localCopyCount, 1U);
                EXPECT_EQ(sync[2].localCopyCount, 1U);
                EXPECT_EQ(sync[3].localCopyCount, 1U);
            }
        }

        static OpParam MakeOp()
        {
            OpParam op{};
            op.opMode = OpMode::OPBASE;
            op.vDataDes.dataType = HCCL_DATA_TYPE_FP32;
            op.reduceType = HCCL_REDUCE_SUM;
            return op;
        }

        static std::vector<u32> MakeSparseRanks()
        {
            auto ranks = MakeRankIds(RANK_COUNT);
            for (u32& rank : ranks) {
                rank = 3 * rank + 1;
            }
            std::rotate(ranks.begin(), ranks.begin() + 4, ranks.end());
            return ranks;
        }

        void MakeChannels(
            const std::vector<u32>& ranks, u32 channelsPerPeer, u32 requestedChannels, TemplateResource& resource)
        {
            for (u32 rank = 0; rank < ranks.size(); ++rank) {
                if (rank == MY_INDEX) {
                    continue;
                }
                for (u32 channelIdx = 0; channelIdx < channelsPerPeer; ++channelIdx) {
                    if (channelIdx < requestedChannels) {
                        HcclChannelDesc desc{};
                        desc.remoteRank = ranks[rank];
                        MeshChannelDescs().push_back(desc);
                    }
                    auto channel = MakeChannel(
                        ranks[rank], COMM_PROTOCOL_RESERVED, EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE,
                        rank * channelsPerPeer + channelIdx + 1, remote_[rank].data(), remote_[rank].size());
                    channel.portGroupSize = 1;
                    channel.remoteOutputGraphMode.addr = remoteOutput_[rank].data();
                    resource.channels[ranks[rank]].push_back(channel);
                }
            }
        }

        static void
        CheckResource(InsAlgTemplateBase& mesh, const OpParam& op, u32 threadCount, TemplateResource& resource)
        {
            AlgResourceRequest request{};
            TopoInfoWithNetLayerDetails topo{};
            ASSERT_EQ(mesh.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
            ASSERT_EQ(request.slaveThreadNum, threadCount - 1);
            EXPECT_EQ(request.notifyNumOnMainThread, threadCount - 1);
            EXPECT_EQ(request.notifyNumPerThread, std::vector<u32>(threadCount - 1, 1));
            ASSERT_EQ(request.channels.size(), 1U);
            EXPECT_EQ(request.channels.front().size(), MeshChannelDescs().size());
            resource.threads.resize(threadCount);
            std::iota(resource.threads.begin(), resource.threads.end(), 1);
        }

        TemplateDataParams MakeData(u64 sliceSize)
        {
            TemplateDataParams data{};
            data.buffInfo.inputPtr = input_.data();
            data.buffInfo.outputPtr = output_.data();
            data.buffInfo.hcclBuff.addr = scratch_.data();
            data.buffInfo.hcclBuff.size = scratch_.size();
            data.repeatNum = 1;
            data.sliceSize = sliceSize;
            data.outputSliceStride = SLICE_STRIDE;
            data.allRankSliceSize.assign(RANK_COUNT, sliceSize);
            data.allRankProcessedDataCount.assign(RANK_COUNT, 0);
            for (u32 rank = 0; rank < RANK_COUNT; ++rank) {
                data.allRankDispls.push_back(rank * SLICE_STRIDE);
            }
            return data;
        }

        static void CheckTwoRounds(
            u32 channelsPerPeer, u32 queuesPerPeer, const std::vector<ThreadHandle>& threads, u32 firstPeerQueue = 0)
        {
            const auto& sync = GroupSyncCalls();
            const auto& writes = WriteCalls();
            ASSERT_EQ(sync.size(), 4U);
            const std::vector<ThreadHandle> slaveThreads(threads.begin() + 1, threads.end());
            std::vector<u32> finishIndices(slaveThreads.size());
            std::iota(finishIndices.begin(), finishIndices.end(), 0);
            EXPECT_EQ(sync.front().writeCount, 0U);
            EXPECT_EQ(sync.back().writeCount, (RANK_COUNT - 1) * channelsPerPeer);
            for (size_t round = 0; round < 2; ++round) {
                const auto& start = sync[2 * round];
                const auto& finish = sync[2 * round + 1];
                EXPECT_TRUE(start.beforeTransfer);
                EXPECT_FALSE(finish.beforeTransfer);
                if (round > 0) {
                    EXPECT_EQ(start.writeCount, sync[2 * round - 1].writeCount);
                }
                const u32 peers = round == 0 ? GROUP_SIZE : RANK_COUNT - 1 - GROUP_SIZE;
                ASSERT_EQ(finish.writeCount - start.writeCount, peers * channelsPerPeer);
                EXPECT_EQ(start.subThreads, slaveThreads);
                EXPECT_EQ(finish.subThreads, slaveThreads);
                EXPECT_EQ(start.notifyIndices, std::vector<u32>(slaveThreads.size(), 0));
                EXPECT_EQ(finish.notifyIndices, finishIndices);
                ASSERT_GE(writes.size(), finish.writeCount);
                for (size_t job = 0; job < peers * channelsPerPeer; ++job) {
                    const size_t peer = job / channelsPerPeer;
                    const size_t channel = job % channelsPerPeer;
                    EXPECT_EQ(
                        writes[start.writeCount + job].thread,
                        threads[firstPeerQueue + peer * queuesPerPeer + channel % queuesPerPeer]);
                }
            }
        }

        std::vector<u8> input_ = std::vector<u8>(RANK_COUNT * SLICE_STRIDE);
        std::vector<u8> output_ = std::vector<u8>(RANK_COUNT * SLICE_STRIDE);
        std::vector<u8> scratch_ = std::vector<u8>(2 * RANK_COUNT * SLICE_STRIDE);
        std::vector<std::vector<u8>> remote_ = std::vector<std::vector<u8>>(RANK_COUNT, scratch_);
        std::vector<std::vector<u8>> remoteOutput_ = std::vector<std::vector<u8>>(RANK_COUNT, output_);
    };

    TEST_F(AicpuVMeshGroupedTest, AllGatherVReusesThreadsForTwoChannelsPerPeer)
    {
        CheckPlainMesh<InsTempAllGatherVMesh1D>();
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceScatterVReusesThreadsForTwoChannelsPerPeer)
    {
        CheckPlainMesh<InsTempReduceScatterVMesh1D>();
    }

    TEST_F(AicpuVMeshGroupedTest, AllGatherVPreservesBothChannelsWhenOneQueuePerPeerWasRequested)
    {
        CheckPlainMesh<InsTempAllGatherVMesh1D>(1);
    }

    TEST_F(AicpuVMeshGroupedTest, AllGatherVSingleRoundIndexesOnlyTheFirstRankList)
    {
        const auto ranks = MakeSparseRanks();
        const OpParam op = MakeOp();
        InsTempAllGatherVMesh1D mesh(op, ranks[MY_INDEX], {ranks, {100, 101}});
        TemplateResource resource{};
        MakeChannels(ranks, 1, 1, resource);
        resource.threads.resize(ranks.size() - 1);
        std::iota(resource.threads.begin(), resource.threads.end(), 1);
        mesh.dataType_ = op.vDataDes.dataType;
        mesh.tempAlgParams_ = MakeData(SLICE_STRIDE);
        for (auto& displacement : mesh.tempAlgParams_.allRankDispls) {
            displacement /= sizeof(float);
        }
        ASSERT_EQ(mesh.RunAllGatherVMesh(resource.threads, resource.channels, 1), HCCL_SUCCESS);
        ASSERT_EQ(WriteCalls().size(), ranks.size() - 1);
        for (size_t peer = 0; peer < WriteCalls().size(); ++peer) {
            ASSERT_EQ(WriteCalls()[peer].txDst.size(), 1U);
            EXPECT_EQ(WriteCalls()[peer].txDst[0].addr_, remote_[(MY_INDEX + peer + 1) % ranks.size()].data());
        }
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceScatterVPreservesBothChannelsWhenOneQueuePerPeerWasRequested)
    {
        CheckPlainMesh<InsTempReduceScatterVMesh1D>(1);
    }

    TEST_F(AicpuVMeshGroupedTest, AllReduceIntraAllGatherReusesQueuesAcrossRounds)
    {
        CheckIntraMesh<InsTempAllGatherMesh1dIntra>("DpuAllReduceSequenceMeshMesh", 0);
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceIntraGatherReusesQueuesAcrossRounds)
    {
        CheckIntraMesh<InsTempGatherMesh1dIntra>("DpuReduceSequenceMeshMesh", 0);
    }

    TEST_F(AicpuVMeshGroupedTest, AllReduceIntraReduceScatterCopiesLocalDataOnlyInFirstRound)
    {
        CheckIntraMesh<InsTempReduceScatterMesh1DIntra>("DpuAllReduceSequenceMeshMesh", 1, true);
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceScatterIntraMeshReusesSlaveQueuesAcrossRounds)
    {
        CheckIntraMesh<InsTempReduceScatterMesh1D>("DpuReduceScatterSequenceMeshMesh", 1);
    }

    TEST_F(AicpuVMeshGroupedTest, AllReduceMeshNhrIntraAllGatherReusesQueuesAcrossRounds)
    {
        CheckIntraMesh<InsTempAllGatherMesh1dIntra>("DpuAllReduceSequenceMeshNHR", 0);
    }

    TEST_F(AicpuVMeshGroupedTest, AllReduceMeshNhrIntraReduceScatterCopiesLocalDataOnlyInFirstRound)
    {
        CheckIntraMesh<InsTempReduceScatterMesh1DIntra>("DpuAllReduceSequenceMeshNHR", 1, true);
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceMeshNhrIntraGatherReusesQueuesAcrossRounds)
    {
        CheckIntraMesh<InsTempGatherMesh1dIntra>("DpuReduceSequenceMeshNHR", 0);
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceMeshNhrIntraReduceScatterCopiesLocalDataOnlyInFirstRound)
    {
        CheckIntraMesh<InsTempReduceScatterMesh1DIntra>("DpuReduceSequenceMeshNHR", 1, true);
    }

    TEST_F(AicpuVMeshGroupedTest, ReduceScatterMeshNhrIntraReusesSlaveQueuesAcrossRounds)
    {
        CheckIntraMesh<InsTempReduceScatterMesh1D>("DpuReduceScatterSequenceMeshNHR", 1);
    }

    TEST_F(AicpuVMeshGroupedTest, AllGatherMeshNhrReusesQueuesAndPreservesBothChannels)
    {
        constexpr char algName[] = "DpuAllGatherSequenceMeshNHR";
        constexpr u32 channelCount = 2;
        const auto ranks = MakeSparseRanks();
        OpParam op = MakeOp();
        op.DataDes.dataType = HCCL_DATA_TYPE_FP32;
        std::copy(std::begin(algName), std::end(algName), op.algName);
        InsTempAllGatherMesh1D mesh(op, ranks[MY_INDEX], {ranks});
        TemplateResource resource{};
        MakeChannels(ranks, channelCount, channelCount, resource);
        ASSERT_NO_FATAL_FAILURE(CheckResource(mesh, op, GROUP_SIZE * channelCount, resource));
        ASSERT_EQ(mesh.SetchannelsPerRank(resource.channels), HCCL_SUCCESS);

        auto data = MakeData(SLICE_STRIDE);
        data.inputSliceStride = SLICE_STRIDE;
        data.tailSize = SLICE_STRIDE / 2;
        ASSERT_EQ(mesh.KernelRun(op, data, resource), HCCL_SUCCESS);

        const auto& sync = GroupSyncCalls();
        const auto& reads = ReadCalls();
        ASSERT_EQ(sync.size(), 4U);
        ASSERT_EQ(reads.size(), (RANK_COUNT - 1) * channelCount);
        EXPECT_TRUE(sync[0].beforeTransfer);
        EXPECT_FALSE(sync[1].beforeTransfer);
        EXPECT_TRUE(sync[2].beforeTransfer);
        EXPECT_FALSE(sync[3].beforeTransfer);
        EXPECT_EQ(sync[0].readCount, 0U);
        EXPECT_EQ(sync[1].readCount, GROUP_SIZE * channelCount);
        EXPECT_EQ(sync[2].readCount, sync[1].readCount);
        EXPECT_EQ(sync[3].readCount, reads.size());
        EXPECT_EQ(sync[0].localCopyCount, 2U);
        EXPECT_EQ(LocalCopyCalls().size(), 2U);
        for (size_t i = 0; i < reads.size(); ++i) {
            EXPECT_EQ(reads[i].thread, resource.threads[i % resource.threads.size()]);
        }

        std::map<void*, std::vector<u64>> readSizes;
        for (const auto& read : reads) {
            ASSERT_EQ(read.src.size(), 1U);
            ASSERT_EQ(read.dst.size(), 1U);
            EXPECT_EQ(read.dst.front().offset_, read.src.front().offset_);
            readSizes[read.src.front().addr_].push_back(read.src.front().size_);
        }
        ASSERT_EQ(readSizes.size(), RANK_COUNT - 1);
        for (u32 peerIdx = 0; peerIdx < RANK_COUNT; ++peerIdx) {
            if (peerIdx == MY_INDEX) {
                continue;
            }
            const auto& sizes = readSizes[remote_[peerIdx].data()];
            ASSERT_EQ(sizes.size(), channelCount);
            EXPECT_EQ(sizes[0] + sizes[1], peerIdx == RANK_COUNT - 1 ? data.tailSize : SLICE_STRIDE);
        }
    }

} // namespace
} // namespace nda_ut

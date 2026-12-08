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

#include "ins_temp_dpu_alltoall_mesh.h"
#include "nda_test_access.h"

namespace nda_ut {
namespace {

    class DpuAlltoAllGroupedMeshTest : public ::testing::Test {
    protected:
        void SetUp() override { ResetStubState(); }
        void TearDown() override { ResetStubState(); }
    };

    TEST_F(DpuAlltoAllGroupedMeshTest, ReusesSixteenThreadsAcrossTwoSynchronizedRounds)
    {
        constexpr u32 rankCount = 33;
        constexpr u32 threadCount = 16;
        constexpr u64 sliceBytes = 2;
        constexpr auto device = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
        const auto ranks = MakeRankIds(rankCount);
        const u32 myRank = ranks.front();

        OpParam op{};
        op.all2AllVDataDes.sendType = HCCL_DATA_TYPE_FP16;
        TopoInfoWithNetLayerDetails topo{};
        topo.userRank = myRank;
        topo.userRankSize = rankCount;
        topo.level0Topo = Level0Shape::MESH_1D;
        PhysicalLevelInfo pod{};
        pod.localRanks = ranks;
        pod.ref.netLayer = POD_NET_LAYER;
        pod.locType = device;
        pod.hasTopoInst = true;
        topo.physicalLevels.push_back(pod);

        InsTempDpuAlltoAllMesh mesh(op, myRank, {ranks});
        for (u32 peer = 1; peer < rankCount; ++peer) {
            HcclChannelDesc channel{};
            channel.remoteRank = peer;
            channel.remoteEndpoint.loc.locType = device;
            MeshChannelDescs().push_back(channel);
        }

        AlgResourceRequest request{};
        ASSERT_EQ(mesh.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.slaveThreadNum, threadCount - 1);
        EXPECT_EQ(request.notifyNumOnMainThread, threadCount - 1);
        EXPECT_EQ(request.notifyNumPerThread, std::vector<u32>(threadCount - 1, 1));
        ASSERT_EQ(request.channels.size(), 1U);
        ASSERT_EQ(request.channels.front().size(), rankCount - 1);

        std::vector<uint8_t> input(rankCount * sliceBytes);
        std::vector<uint8_t> output(rankCount * sliceBytes);
        std::vector<uint8_t> cclBuffer(2 * rankCount * sliceBytes);
        std::vector<u64> counts(rankCount, 1);
        std::vector<u64> displacements(rankCount);
        std::iota(displacements.begin(), displacements.end(), 0);
        auto data = MakeParams(
            rankCount, counts, counts, displacements, displacements, input.data(), output.data(), cclBuffer.data(), 0);
        data.buffInfo.hcclBuff.size = cclBuffer.size();
        data.inputSliceStride = sliceBytes;

        TemplateResource resource{};
        resource.isDpuThreadEnabled = true;
        resource.threads.resize(request.slaveThreadNum + 1);
        std::iota(resource.threads.begin(), resource.threads.end(), 1);
        resource.dpuThread = resource.threads.back() + 1;
        resource.dpuThreadNotifyIdxOnMain = request.notifyNumOnMainThread;
        for (const auto& channel : request.channels.front()) {
            u32 peer = channel.remoteRank;
            resource.channels[peer] = {MakeChannel(
                peer, CommProtocol::COMM_PROTOCOL_RESERVED, device, peer, cclBuffer.data(), cclBuffer.size())};
        }

        ASSERT_EQ(mesh.KernelRun(op, data, resource), HCCL_SUCCESS);
        EXPECT_TRUE(DpuTransferPeers().empty());
        const auto& sync = GroupSyncCalls();
        const auto& writes = WriteCalls();
        ASSERT_EQ(sync.size(), 4U);
        ASSERT_EQ(writes.size(), rankCount - 1);

        const std::vector<ThreadHandle> subThreads(resource.threads.begin() + 1, resource.threads.end());
        const std::vector<u32> startIndices(subThreads.size(), 0);
        std::vector<u32> finishIndices(subThreads.size());
        std::iota(finishIndices.begin(), finishIndices.end(), 0);
        std::vector<u64> sentOffsets;
        for (u32 round = 0; round < 2; ++round) {
            SCOPED_TRACE(round);
            const auto& start = sync[2 * round];
            const auto& finish = sync[2 * round + 1];
            ASSERT_TRUE(start.beforeTransfer);
            ASSERT_FALSE(finish.beforeTransfer);
            ASSERT_EQ(start.writeCount, round * threadCount);
            ASSERT_EQ(finish.writeCount, (round + 1) * threadCount);
            EXPECT_EQ(start.mainThread, resource.threads.front());
            EXPECT_EQ(finish.mainThread, resource.threads.front());
            EXPECT_EQ(start.subThreads, subThreads);
            EXPECT_EQ(finish.subThreads, subThreads);
            EXPECT_EQ(start.notifyIndices, startIndices);
            EXPECT_EQ(finish.notifyIndices, finishIndices);

            for (u32 slot = 0; slot < threadCount; ++slot) {
                const auto& write = writes[start.writeCount + slot];
                EXPECT_EQ(write.kind, WriteKind::kSendRecvWrite);
                EXPECT_EQ(write.thread, resource.threads[slot]);
                ASSERT_EQ(write.txSrc.size(), 1U);
                sentOffsets.push_back(write.txSrc.front().offset_);
            }
        }
        std::sort(sentOffsets.begin(), sentOffsets.end());
        for (u32 peer = 1; peer < rankCount; ++peer) {
            EXPECT_EQ(sentOffsets[peer - 1], peer * sliceBytes);
        }
    }

    TEST_F(DpuAlltoAllGroupedMeshTest, DeviceMeshKeepsSymmetricRoundsWithNonconsecutiveRanksAndHostPeers)
    {
        constexpr u32 rankCount = 35;
        constexpr u32 threadCount = 16;
        constexpr auto device = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
        constexpr auto host = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
        std::vector<u32> ranks(rankCount);
        for (u32 index = 0; index < rankCount; ++index) {
            ranks[index] = 3 * index + 1;
        }
        std::vector<ThreadHandle> threads(threadCount);
        std::iota(threads.begin(), threads.end(), 1);
        std::map<std::pair<u32, u32>, size_t> pairToRound;
        OpParam op{};

        for (u32 myRank : ranks) {
            SCOPED_TRACE(myRank);
            auto localRanks = ranks;
            std::rotate(localRanks.begin(), std::find(localRanks.begin(), localRanks.end(), myRank), localRanks.end());
            InsTempDpuAlltoAllMesh mesh(op, myRank, {localRanks});
            std::map<u32, std::vector<ChannelInfo>> channels;
            size_t deviceCount = 0;
            for (u32 peer : localRanks) {
                if (peer == myRank) {
                    continue;
                }
                const auto location = (myRank + peer) % 4 == 0 ? host : device;
                channels[peer] = {MakeChannel(peer, COMM_PROTOCOL_RESERVED, location)};
                deviceCount += location == device;
            }

            ResetStubState();
            size_t round = 0;
            const auto checkRound = [&](const std::vector<u32>& peers, bool firstRound) {
                EXPECT_EQ(firstRound, round == 0);
                EXPECT_EQ(GroupSyncCalls().size(), 2 * round + 1);
                EXPECT_TRUE(GroupSyncCalls().back().beforeTransfer);
                EXPECT_LE(peers.size(), threadCount);
                for (u32 peer : peers) {
                    EXPECT_EQ(channels.at(peer).front().locationType, device);
                    EXPECT_TRUE(pairToRound.emplace(std::make_pair(myRank, peer), round).second);
                    --deviceCount;
                }
                ++round;
                return HCCL_SUCCESS;
            };
            ASSERT_EQ(mesh.RunAicpuDeviceMeshRounds(localRanks, threads, channels, checkRound), HCCL_SUCCESS);
            EXPECT_EQ(round, 3U);
            EXPECT_EQ(deviceCount, 0U);
            EXPECT_EQ(GroupSyncCalls().size(), 2 * round);
            EXPECT_FALSE(GroupSyncCalls().back().beforeTransfer);
        }
        for (const auto& [pair, round] : pairToRound) {
            const auto reverse = pairToRound.find({pair.second, pair.first});
            ASSERT_NE(reverse, pairToRound.end());
            EXPECT_EQ(reverse->second, round);
        }
    }

    TEST_F(DpuAlltoAllGroupedMeshTest, HandlesDiscontinuousPodDevicePeersUnderVirtualSplit)
    {
        constexpr u32 rankCount = 32;
        constexpr u32 myRank = 0;
        constexpr u32 devicePeerCount = 15;
        constexpr u64 sliceBytes = 2;
        constexpr auto device = EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
        constexpr auto host = EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
        const auto ranks = MakeRankIds(rankCount);
        const std::vector<u32> localHalf{0, 1, 2, 3, 4, 5, 6, 7};

        OpParam op{};
        op.all2AllVDataDes.sendType = HCCL_DATA_TYPE_FP16;
        TopoInfoWithNetLayerDetails topo{};
        topo.userRank = myRank;
        topo.userRankSize = rankCount;
        topo.level0Topo = Level0Shape::MESH_1D_CLOS;
        topo.deviceNumPerModule = 2;
        topo.level0PcieMix = false;

        PhysicalLevelInfo l0{};
        l0.localRanks = localHalf;
        l0.instSizeListByLayer = {8, 8, 8, 8};
        l0.ref.netLayer = 0;
        l0.locType = device;
        l0.hasTopoInst = true;

        PhysicalLevelInfo l1{};
        l1.localRanks = localHalf;
        l1.instSizeListByLayer = {8, 8, 8, 8};
        l1.ref.netLayer = POD_NET_LAYER;
        l1.locType = device;
        l1.hasTopoInst = true;

        PhysicalLevelInfo l3{};
        l3.localRanks = ranks;
        l3.instSizeListByLayer = {rankCount};
        l3.ref.netLayer = 3;
        l3.locType = host;
        l3.hasTopoInst = true;
        topo.physicalLevels = {l0, l1, l3};

        InsTempDpuAlltoAllMesh mesh(op, myRank, {ranks});
        for (u32 peer = 1; peer < rankCount; ++peer) {
            const bool isDevicePeer = peer < 8 || (peer >= 16 && peer < 24);
            HcclChannelDesc channel{};
            channel.remoteRank = peer;
            channel.remoteEndpoint.loc.locType = isDevicePeer ? device : host;
            MeshChannelDescs().push_back(channel);
        }

        AlgResourceRequest request{};
        ASSERT_EQ(mesh.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.slaveThreadNum, devicePeerCount - 1);
        EXPECT_EQ(request.notifyNumOnMainThread, devicePeerCount - 1);
        EXPECT_EQ(request.notifyNumPerThread, std::vector<u32>(devicePeerCount - 1, 1));
        ASSERT_EQ(request.channels.size(), 1U);
        ASSERT_EQ(request.channels.front().size(), rankCount - 1);

        std::vector<uint8_t> input(rankCount * sliceBytes);
        std::vector<uint8_t> output(rankCount * sliceBytes);
        std::vector<uint8_t> cclBuffer(2 * rankCount * sliceBytes);
        std::vector<u64> counts(rankCount, 1);
        std::vector<u64> displacements(rankCount);
        std::iota(displacements.begin(), displacements.end(), 0);
        auto data = MakeParams(
            rankCount, counts, counts, displacements, displacements, input.data(), output.data(), cclBuffer.data(), 0);
        data.dataType = HCCL_DATA_TYPE_FP16;
        data.buffInfo.hcclBuff.size = cclBuffer.size();
        data.inputSliceStride = sliceBytes;

        TemplateResource resource{};
        resource.isDpuThreadEnabled = true;
        resource.threads.resize(request.slaveThreadNum + 1);
        std::iota(resource.threads.begin(), resource.threads.end(), 1);
        resource.dpuThread = resource.threads.back() + 1;
        resource.dpuThreadNotifyIdxOnMain = request.notifyNumOnMainThread;
        for (const auto& channel : request.channels.front()) {
            u32 peer = channel.remoteRank;
            resource.channels[peer] = {MakeChannel(
                peer, CommProtocol::COMM_PROTOCOL_RESERVED, channel.remoteEndpoint.loc.locType, peer, cclBuffer.data(),
                cclBuffer.size())};
        }

        ASSERT_EQ(mesh.KernelRun(op, data, resource), HCCL_SUCCESS);

        auto dpuPeers = DpuTransferPeers();
        std::sort(dpuPeers.begin(), dpuPeers.end());
        const std::vector<u32> expectedHostPeers{8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31};
        EXPECT_EQ(dpuPeers, expectedHostPeers);

        const auto& sync = GroupSyncCalls();
        const auto& writes = WriteCalls();
        ASSERT_EQ(sync.size(), 4U);
        ASSERT_EQ(writes.size(), devicePeerCount);

        const std::vector<u32> expectedRoundSizes{7, 8};
        std::vector<u64> sentOffsets;
        for (size_t round = 0; round < expectedRoundSizes.size(); ++round) {
            SCOPED_TRACE(round);
            const auto& start = sync[2 * round];
            const auto& finish = sync[2 * round + 1];
            ASSERT_TRUE(start.beforeTransfer);
            ASSERT_FALSE(finish.beforeTransfer);
            ASSERT_EQ(finish.writeCount - start.writeCount, expectedRoundSizes[round]);
            for (u32 slot = 0; slot < expectedRoundSizes[round]; ++slot) {
                const auto& write = writes[start.writeCount + slot];
                EXPECT_EQ(write.kind, WriteKind::kSendRecvWrite);
                EXPECT_EQ(write.thread, resource.threads[slot]);
                ASSERT_EQ(write.txSrc.size(), 1U);
                sentOffsets.push_back(write.txSrc.front().offset_);
            }
        }
        std::sort(sentOffsets.begin(), sentOffsets.end());
        const std::vector<u32> expectedDevicePeers{1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
        ASSERT_EQ(sentOffsets.size(), expectedDevicePeers.size());
        for (size_t i = 0; i < expectedDevicePeers.size(); ++i) {
            EXPECT_EQ(sentOffsets[i], expectedDevicePeers[i] * sliceBytes);
        }
    }

} // namespace
} // namespace nda_ut

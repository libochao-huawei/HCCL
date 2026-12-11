/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <numeric>
#include <type_traits>

#include "ins_temp_dpu_all_gather_v_mesh.h"
#include "aicpu/ins_temp_dpu_reduce_scatter_v_mesh.h"
#include "nda_test_access.h"

namespace nda_ut {
namespace {

    constexpr u32 RANK_COUNT = 21;
    constexpr u32 FIRST_ROUND_PEERS = 16;
    constexpr u32 DEVICE_PEERS = 18;
    constexpr u32 HOST_PEER_LEFT = 10;
    constexpr u32 HOST_PEER_RIGHT = 11;
    constexpr u64 SLICE_STRIDE = 128;
    constexpr ThreadHandle DPU_THREAD = 100;
    constexpr u32 DPU_FINISH_NOTIFY = 15;

    class DpuVMeshGroupedTest : public ::testing::Test {
    protected:
        void SetUp() override { ResetStubState(); }
        void TearDown() override { ResetStubState(); }

        template <typename Mesh>
        void CheckMixedMesh()
        {
            constexpr bool isGather = std::is_same_v<Mesh, InsTempDpuAllGatherVMesh>;
            const auto ranks = MakeRankIds(RANK_COUNT);
            OpParam op{};
            op.opMode = OpMode::OPBASE;
            op.vDataDes.dataType = HCCL_DATA_TYPE_FP32;
            op.reduceType = HCCL_REDUCE_SUM;
            Mesh mesh(op, ranks.front(), {ranks});
            TemplateResource resource = MakeResource();
            AlgResourceRequest request{};
            TopoInfoWithNetLayerDetails topo{};
            ASSERT_EQ(mesh.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
            ASSERT_EQ(request.slaveThreadNum, FIRST_ROUND_PEERS - 1);
            EXPECT_EQ(request.notifyNumOnMainThread, FIRST_ROUND_PEERS - 1);
            EXPECT_EQ(request.notifyNumPerThread, std::vector<u32>(FIRST_ROUND_PEERS - 1, 1));
            ASSERT_EQ(request.channels.size(), 1U);
            EXPECT_EQ(request.channels.front().size(), RANK_COUNT - 1);
            resource.threads.resize(request.slaveThreadNum + 1);
            std::iota(resource.threads.begin(), resource.threads.end(), ThreadHandle{1});

            ASSERT_EQ(mesh.KernelRun(op, MakeData(isGather), resource), HCCL_SUCCESS);
            EXPECT_EQ(DpuTransferPeers(), (std::vector<u32>{HOST_PEER_LEFT, HOST_PEER_RIGHT}));
            ASSERT_NO_FATAL_FAILURE(CheckDeviceWrites(resource.threads));

            const size_t initialCopies = isGather ? 2 : RANK_COUNT - 1;
            const size_t finalCopies = isGather ? RANK_COUNT - 1 : 1;
            const size_t finalReductions = isGather ? 0 : RANK_COUNT - 1;
            ASSERT_NO_FATAL_FAILURE(CheckSync(resource.threads, initialCopies, finalCopies, finalReductions));
            EXPECT_EQ(LocalCopyCalls().size(), initialCopies + finalCopies);
            EXPECT_EQ(LocalCopyCalls().back().dst.addr_, output_.data());
            ASSERT_NO_FATAL_FAILURE(CheckDpuNotifies(resource.threads.front()));
        }

        template <typename Mesh>
        void CheckClosResources()
        {
            struct TestCase {
                u32 devicePeers;
                u32 slaveThreads;
            };
            const auto ranks = MakeRankIds(RANK_COUNT);
            OpParam op{};
            TopoInfoWithNetLayerDetails topo{};
            topo.level0Topo = Level0Shape::MESH_1D_CLOS;
            topo.deviceNumPerModule = 2;
            topo.level0PcieMix = false;
            topo.userRank = ranks.front();
            topo.userRankSize = RANK_COUNT;

            for (const auto& testCase :
                 {TestCase{0, 0}, TestCase{3, 2}, TestCase{DEVICE_PEERS, FIRST_ROUND_PEERS - 1}}) {
                SCOPED_TRACE(testCase.devicePeers);
                ResetStubState();
                Mesh mesh(op, ranks.front(), {ranks});
                for (u32 rank = 1; rank < RANK_COUNT; ++rank) {
                    HcclChannelDesc desc{};
                    desc.remoteRank = ranks[rank];
                    desc.remoteEndpoint.loc.locType = rank <= testCase.devicePeers ?
                                                          EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE :
                                                          EndpointLocType::ENDPOINT_LOC_TYPE_HOST;
                    MeshChannelDescs().push_back(desc);
                    if (rank == 1 && testCase.devicePeers > 0) {
                        // 同一个 DEVICE 对端的两条通道只计入一次线程需求。
                        MeshChannelDescs().push_back(desc);
                    }
                }

                AlgResourceRequest request{};
                ASSERT_EQ(mesh.CalcRes(nullptr, op, &topo, request), HCCL_SUCCESS);
                EXPECT_EQ(PriorityMeshTopoRequests(), (std::vector<CommTopo>{COMM_TOPO_1DMESH}));
                EXPECT_EQ(request.slaveThreadNum, testCase.slaveThreads);
                EXPECT_EQ(request.notifyNumOnMainThread, testCase.slaveThreads);
                EXPECT_EQ(request.notifyNumPerThread, std::vector<u32>(testCase.slaveThreads, 1));
                ASSERT_EQ(request.channels.size(), 1U);
                EXPECT_EQ(request.channels.front().size(), MeshChannelDescs().size());
            }
        }

    private:
        TemplateResource MakeResource()
        {
            TemplateResource resource{};
            resource.isDpuThreadEnabled = true;
            resource.dpuThread = DPU_THREAD;
            resource.dpuThreadNotifyIdxOnMain = DPU_FINISH_NOTIFY;
            // 两个 HOST 对端都在第二轮，首轮能用满 16 个 DEVICE 队列。
            for (u32 rank = 1; rank < RANK_COUNT; ++rank) {
                const bool host = rank == HOST_PEER_LEFT || rank == HOST_PEER_RIGHT;
                const auto location
                    = host ? EndpointLocType::ENDPOINT_LOC_TYPE_HOST : EndpointLocType::ENDPOINT_LOC_TYPE_DEVICE;
                HcclChannelDesc desc{};
                desc.remoteRank = rank;
                desc.remoteEndpoint.loc.locType = location;
                MeshChannelDescs().push_back(desc);
                resource.channels[rank].push_back(MakeChannel(
                    rank, host ? COMM_PROTOCOL_ROCE : COMM_PROTOCOL_RESERVED, location, rank, remote_[rank].data(),
                    remote_[rank].size()));
            }
            return resource;
        }

        TemplateDataParams MakeData(bool isGather)
        {
            TemplateDataParams data{};
            data.buffInfo.inputPtr = input_.data();
            data.buffInfo.outputPtr = output_.data();
            data.buffInfo.hcclBuff.addr = scratch_.data();
            data.buffInfo.hcclBuff.size = scratch_.size();
            data.inputSliceStride = SLICE_STRIDE;
            data.repeatNum = 1;
            data.allRankProcessedDataCount.resize(RANK_COUNT);
            for (u32 rank = 0; rank < RANK_COUNT; ++rank) {
                data.allRankSliceSize.push_back((rank + 1) * sizeof(float));
                data.allRankDispls.push_back(rank * SLICE_STRIDE / (isGather ? sizeof(float) : 1));
            }
            return data;
        }

        void CheckDeviceWrites(const std::vector<ThreadHandle>& threads)
        {
            const std::array<u32, DEVICE_PEERS> expectedPeers{20, 1,  19, 2,  18, 3,  17, 4,  16,
                                                              5,  15, 6,  14, 7,  13, 8,  12, 9};
            const auto& writes = WriteCalls();
            ASSERT_EQ(writes.size(), expectedPeers.size());
            for (size_t idx = 0; idx < writes.size(); ++idx) {
                const auto& write = writes[idx];
                ASSERT_EQ(write.txDst.size(), 1U);
                EXPECT_EQ(write.txDst.front().addr_, remote_[expectedPeers[idx]].data());
                EXPECT_EQ(write.thread, threads[idx % FIRST_ROUND_PEERS]);
            }
        }

        static void CheckSync(
            const std::vector<ThreadHandle>& threads, size_t initialCopies, size_t finalCopies, size_t finalReductions)
        {
            const auto& sync = GroupSyncCalls();
            // 两轮 DEVICE 搬运各有一对同步，最终本地拷贝或归约有单独一对同步。
            const std::array<size_t, 6> writesAtSync{
                0, FIRST_ROUND_PEERS, FIRST_ROUND_PEERS, DEVICE_PEERS, DEVICE_PEERS, DEVICE_PEERS};
            ASSERT_EQ(sync.size(), writesAtSync.size());
            const std::vector<ThreadHandle> slaves(threads.begin() + 1, threads.end());
            const std::vector<u32> startIndices(slaves.size(), 0);
            std::vector<u32> finishIndices(slaves.size());
            std::iota(finishIndices.begin(), finishIndices.end(), 0U);
            for (size_t idx = 0; idx < sync.size(); ++idx) {
                const bool before = idx % 2 == 0;
                const bool finalSync = idx == sync.size() - 1;
                EXPECT_EQ(sync[idx].beforeTransfer, before);
                EXPECT_EQ(sync[idx].mainThread, threads.front());
                EXPECT_EQ(sync[idx].subThreads, slaves);
                EXPECT_EQ(sync[idx].notifyIndices, before ? startIndices : finishIndices);
                EXPECT_EQ(sync[idx].writeCount, writesAtSync[idx]);
                EXPECT_EQ(sync[idx].dpuPeerCount, 2U);
                EXPECT_EQ(sync[idx].threadNotifyCount, idx < 4 ? 2U : 4U);
                EXPECT_EQ(sync[idx].localCopyCount, initialCopies + (finalSync ? finalCopies : 0));
                EXPECT_EQ(sync[idx].localReduceCount, finalSync ? finalReductions : 0);
            }
        }

        static void CheckDpuNotifies(ThreadHandle mainThread)
        {
            const auto& calls = ThreadNotifyCalls();
            const std::array<ThreadNotifyCall, 4> expected{{
                {true, mainThread, DPU_THREAD, HOST_DPU_THREAD_NOTIFY_IDX},
                {false, DPU_THREAD, 0, HOST_DPU_THREAD_NOTIFY_IDX},
                {true, DPU_THREAD, mainThread, DPU_FINISH_NOTIFY},
                {false, mainThread, 0, DPU_FINISH_NOTIFY},
            }};
            ASSERT_EQ(calls.size(), expected.size());
            for (size_t idx = 0; idx < calls.size(); ++idx) {
                EXPECT_EQ(calls[idx].record, expected[idx].record);
                EXPECT_EQ(calls[idx].thread, expected[idx].thread);
                EXPECT_EQ(calls[idx].dstThread, expected[idx].dstThread);
                EXPECT_EQ(calls[idx].notifyIdx, expected[idx].notifyIdx);
            }
        }

        using Scratch = std::array<u8, 2 * RANK_COUNT * SLICE_STRIDE>;
        std::array<u8, RANK_COUNT * SLICE_STRIDE> input_{};
        std::array<u8, RANK_COUNT * SLICE_STRIDE> output_{};
        Scratch scratch_{};
        std::array<Scratch, RANK_COUNT> remote_{};
    };

    TEST_F(DpuVMeshGroupedTest, AllGatherVWaitsForBothPathsBeforeCopyingOutput)
    {
        CheckMixedMesh<InsTempDpuAllGatherVMesh>();
    }

    TEST_F(DpuVMeshGroupedTest, ReduceScatterVWaitsForBothPathsBeforeReducingOutput)
    {
        CheckMixedMesh<InsTempDpuReduceScatterVMesh>();
    }

    TEST_F(DpuVMeshGroupedTest, AllGatherVClosCountsDistinctDevicePeersForThreads)
    {
        CheckClosResources<InsTempDpuAllGatherVMesh>();
    }

    TEST_F(DpuVMeshGroupedTest, ReduceScatterVClosCountsDistinctDevicePeersForThreads)
    {
        CheckClosResources<InsTempDpuReduceScatterVMesh>();
    }

} // namespace
} // namespace nda_ut

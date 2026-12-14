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
#include <algorithm>
#include <array>
#include <set>
#include "ins_temp_all_gather_nhr_dual.h"

using NHRDual = ops_hccl_experimental::InsTempAllGatherNHRDual;
using State = std::vector<std::vector<std::array<int, 2>>>;

namespace {
void ExecuteStep(State& state, uint32_t phase, bool interRack, uint32_t step)
{
    const State before = state;
    for (uint32_t rank = 0; rank < state.size(); ++rank) {
        NHRDual::RackStepInfo tx, rx;
        ASSERT_TRUE(NHRDual::GetRackStepInfo(rank, phase, interRack, step, tx, state.size()));
        ASSERT_TRUE(NHRDual::GetRackStepInfo(tx.sendRank, phase, interRack, step, rx, state.size()));
        ASSERT_EQ(rx.recvRank, rank);
        ASSERT_EQ(tx.sendSlices, rx.recvSlices);
        ASSERT_EQ(tx.dataHalf, rx.dataHalf);
        for (uint32_t slice : tx.sendSlices) {
            ASSERT_EQ(before[rank][slice][tx.dataHalf], static_cast<int>(slice))
                << "source not ready: phase=" << phase << " rank=" << rank;
            ASSERT_EQ(state[tx.sendRank][slice][tx.dataHalf], -1) << "duplicate write";
            state[tx.sendRank][slice][tx.dataHalf] = before[rank][slice][tx.dataHalf];
        }
    }
}

State InitialState(uint32_t servers = 16)
{
    State state(servers, std::vector<std::array<int, 2>>(servers));
    for (uint32_t rank = 0; rank < state.size(); ++rank) {
        for (auto& source : state[rank]) {
            source.fill(-1);
        }
        state[rank][rank] = {{static_cast<int>(rank), static_cast<int>(rank)}};
    }
    return state;
}

void ExecutePhase(State& state, uint32_t phase, const std::vector<int>& order)
{
    uint32_t steps[2] = {0, 0};
    for (int rail : order) {
        ExecuteStep(state, phase, rail != 0, steps[rail]++);
    }
}
} // namespace

TEST(AllGatherNHRDualSteps, RackDomainsPairedPeerAndPerNpuTraffic)
{
    for (uint32_t rank = 0; rank < 16; ++rank) {
        std::set<uint32_t> peers;
        uint32_t totalHalfSlices[2] = {0, 0};
        for (uint32_t phase = 0; phase < 2; ++phase) {
            for (bool inter : {false, true}) {
                uint32_t halfSlices = 0;
                for (uint32_t step = 0; step < (inter ? 1U : 3U); ++step) {
                    NHRDual::RackStepInfo plan;
                    ASSERT_TRUE(NHRDual::GetRackStepInfo(rank, phase, inter, step, plan, 16));
                    EXPECT_EQ(plan.sendRank / 8 != rank / 8, inter);
                    EXPECT_EQ(plan.recvRank / 8 != rank / 8, inter);
                    EXPECT_EQ(plan.dataHalf, inter ? 1 - phase : phase);
                    if (inter) {
                        EXPECT_EQ(plan.sendRank, rank ^ 8U);
                        EXPECT_EQ(plan.recvRank, rank ^ 8U);
                    }
                    peers.insert(plan.sendRank);
                    peers.insert(plan.recvRank);
                    halfSlices += plan.sendSlices.size();
                }
                EXPECT_EQ(halfSlices, inter ? (phase ? 8U : 1U) : (phase ? 14U : 7U));
                totalHalfSlices[inter] += halfSlices;
            }
        }
        EXPECT_EQ(peers.size(), 6U);        // Five intra-rack NHR peers and one paired inter-rack peer.
        EXPECT_EQ(totalHalfSlices[0], 21U); // 10.5 S, per NPU, for equal halves.
        EXPECT_EQ(totalHalfSlices[1], 9U);  // 4.5 S, per NPU.
    }
}

TEST(AllGatherNHRDualSteps, FirstPhaseHalvesProgressIndependently)
{
    for (bool inter : {false, true}) {
        State state = InitialState();
        for (uint32_t step = 0; step < (inter ? 1U : 3U); ++step) {
            ExecuteStep(state, 0, inter, step);
        }
        for (uint32_t rank = 0; rank < 16; ++rank) {
            for (uint32_t source = 0; source < 16; ++source) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const bool available
                        = source == rank
                          || (inter ? half == 1 && source == (rank ^ 8U) : half == 0 && source / 8 == rank / 8);
                    EXPECT_EQ(state[rank][source][half], available ? static_cast<int>(source) : -1);
                }
            }
        }
    }
}

TEST(AllGatherNHRDualSteps, AllPhaseInterleavingsCollectBothHalves)
{
    // Four merges of three intra steps and one inter step, independently in each phase.
    std::vector<int> phase0{0, 0, 0, 1};
    uint32_t tested = 0;
    do {
        std::vector<int> phase1{0, 0, 0, 1};
        do {
            State state = InitialState();
            ExecutePhase(state, 0, phase0);
            ExecutePhase(state, 1, phase1);
            for (uint32_t rank = 0; rank < 16; ++rank) {
                for (uint32_t source = 0; source < 16; ++source) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        ASSERT_EQ(state[rank][source][half], static_cast<int>(source));
                    }
                }
            }
            ++tested;
        } while (std::next_permutation(phase1.begin(), phase1.end()));
    } while (std::next_permutation(phase0.begin(), phase0.end()));
    EXPECT_EQ(tested, 16U);
}

TEST(AllGatherNHRDualSteps, NodeMeshReassemblyModelProducesAll128Ranks)
{
    State state = InitialState();
    ExecutePhase(state, 0, {{0, 1, 0, 0}});
    ExecutePhase(state, 1, {{1, 0, 0, 0}});
    for (uint32_t rank = 0; rank < 128; ++rank) {
        for (uint32_t lane = 0; lane < 8; ++lane) {
            for (uint32_t server = 0; server < 16; ++server) {
                for (uint32_t half = 0; half < 2; ++half) {
                    EXPECT_EQ(state[rank / 8][server][half] * 8 + lane, server * 8 + lane);
                }
            }
        }
    }
}

TEST(AllGatherNHRDualSteps, RejectsInvalidStepsAndIncorrectRankLayout)
{
    NHRDual::RackStepInfo step;
    EXPECT_FALSE(NHRDual::GetRackStepInfo(16, 0, false, 0, step, 16));
    EXPECT_FALSE(NHRDual::GetRackStepInfo(0, 2, false, 0, step, 16));
    EXPECT_FALSE(NHRDual::GetRackStepInfo(0, 0, false, 3, step, 16));
    EXPECT_FALSE(NHRDual::GetRackStepInfo(0, 1, true, 1, step, 16));
    for (uint32_t rank = 0; rank < 128; ++rank) {
        std::vector<uint32_t> peers;
        for (uint32_t server = 0; server < 16; ++server) {
            peers.push_back(server * 8 + rank % 8);
        }
        EXPECT_TRUE(NHRDual::IsSameDeviceGroup(rank, peers));
        std::swap(peers[0], peers[1]);
        EXPECT_FALSE(NHRDual::IsSameDeviceGroup(rank, peers));
        peers.pop_back();
        EXPECT_FALSE(NHRDual::IsSameDeviceGroup(rank, peers));
    }
    EXPECT_FALSE(NHRDual::IsSameDeviceGroup(128, {}));
}

TEST(AllGatherNHRDualSteps, VariableRanksPerServerPreserveGroupMembership)
{
    constexpr uint32_t SERVERS = 24;
    for (uint32_t ranksPerServer = 1; ranksPerServer <= 8; ++ranksPerServer) {
        for (uint32_t rank = 0; rank < SERVERS * ranksPerServer; ++rank) {
            std::vector<uint32_t> ranks;
            for (uint32_t server = 0; server < SERVERS; ++server) {
                ranks.push_back(server * ranksPerServer + rank % ranksPerServer);
            }
            EXPECT_TRUE(NHRDual::IsSameDeviceGroup(rank, ranks));
            EXPECT_FALSE(NHRDual::IsSameDeviceGroup(SERVERS * ranksPerServer, ranks));
            if (ranksPerServer > 1) {
                EXPECT_FALSE(NHRDual::IsSameDeviceGroup((rank + 1) % (SERVERS * ranksPerServer), ranks));
            }
            ++ranks.back();
            EXPECT_FALSE(NHRDual::IsSameDeviceGroup(rank, ranks));
            ranks[1] = ranks[0];
            EXPECT_FALSE(NHRDual::IsSameDeviceGroup(rank, ranks));
        }
    }
}

TEST(AllGatherNHRDualSteps, FourRackInterleavingsAndAll256RankReassembly)
{
    std::vector<int> order0{0, 0, 0, 1, 1};
    uint32_t tested = 0;
    do {
        std::vector<int> order1{0, 0, 0, 1, 1};
        do {
            State state = InitialState(32);
            ExecutePhase(state, 0, order0);
            ExecutePhase(state, 1, order1);
            for (uint32_t rank = 0; rank < 256; ++rank) {
                for (uint32_t source = 0; source < 256; ++source) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        ASSERT_EQ(state[rank / 8][source / 8][half] * 8 + source % 8, source);
                    }
                }
            }
            ++tested;
        } while (std::next_permutation(order1.begin(), order1.end()));
    } while (std::next_permutation(order0.begin(), order0.end()));
    EXPECT_EQ(tested, 100U);
}

TEST(AllGatherNHRDualSteps, TwoToSixteenRackInterleavingsCollectBothHalves)
{
    for (uint32_t racks = 2; racks <= 16; ++racks) {
        SCOPED_TRACE(racks);
        std::vector<int> order(3, 0);
        order.insert(order.end(), NHRDual::GetInterStepNum(racks * 8), 1);
        do {
            State state = InitialState(racks * 8);
            ExecutePhase(state, 0, order);
            ExecutePhase(state, 1, std::vector<int>(order.rbegin(), order.rend()));
            for (uint32_t rank = 0; rank < racks * 8; ++rank) {
                for (uint32_t source = 0; source < racks * 8; ++source) {
                    for (uint32_t half = 0; half < 2; ++half) {
                        ASSERT_EQ(state[rank][source][half], static_cast<int>(source));
                    }
                }
            }
        } while (std::next_permutation(order.begin(), order.end()));
    }
}

TEST(AllGatherNHRDualSteps, TwoToSixteenRackDomainsAndPerNpuTraffic)
{
    for (uint32_t racks = 2; racks <= 16; ++racks) {
        SCOPED_TRACE(racks);
        for (uint32_t rank = 0; rank < racks * 8; ++rank) {
            uint32_t halves[2] = {0, 0};
            for (uint32_t phase = 0; phase < 2; ++phase) {
                for (bool inter : {false, true}) {
                    uint32_t slices = 0;
                    for (uint32_t step = 0; step < (inter ? NHRDual::GetInterStepNum(racks * 8) : 3U); ++step) {
                        NHRDual::RackStepInfo p;
                        ASSERT_TRUE(NHRDual::GetRackStepInfo(rank, phase, inter, step, p, racks * 8));
                        EXPECT_EQ(p.sendRank / 8 != rank / 8, inter);
                        EXPECT_EQ(p.recvRank / 8 != rank / 8, inter);
                        if (inter) {
                            EXPECT_EQ(p.sendRank % 8, rank % 8);
                            EXPECT_EQ(p.recvRank % 8, rank % 8);
                        }
                        slices += p.sendSlices.size();
                    }
                    EXPECT_EQ(slices, inter ? (racks - 1) * (phase ? 8U : 1U) : 7 * (phase ? racks : 1U));
                    halves[inter] += slices;
                }
            }
            EXPECT_EQ(halves[0], 7 * (racks + 1)); // Per NPU, units of half an input slice.
            EXPECT_EQ(halves[1], 9 * (racks - 1));
            EXPECT_EQ(halves[0] + halves[1], 2 * (racks * 8 - 1));
        }
    }
}

TEST(AllGatherNHRDualSteps, TwoToSixteenRackLayoutAndStepValidation)
{
    NHRDual::RackStepInfo step;
    for (uint32_t servers : {0U, 8U, 15U, 17U, 127U, 129U, 136U}) {
        EXPECT_FALSE(NHRDual::IsSupportedServerCount(servers));
        EXPECT_EQ(NHRDual::GetInterStepNum(servers), 0U);
        EXPECT_FALSE(NHRDual::GetRackStepInfo(0, 0, false, 0, step, servers));
    }
    for (uint32_t racks = 2; racks <= 16; ++racks) {
        SCOPED_TRACE(racks);
        const uint32_t servers = racks * 8;
        EXPECT_TRUE(NHRDual::IsSupportedServerCount(servers));
        const uint32_t expectedSteps = racks <= 2 ? 1 : (racks <= 4 ? 2 : (racks <= 8 ? 3 : 4));
        EXPECT_EQ(NHRDual::GetInterStepNum(servers), expectedSteps);
        EXPECT_FALSE(NHRDual::GetRackStepInfo(servers, 0, true, 0, step, servers));
        EXPECT_FALSE(NHRDual::GetRackStepInfo(0, 0, true, expectedSteps, step, servers));
        for (uint32_t rank = 0; rank < servers * 8; ++rank) {
            std::vector<uint32_t> ranks;
            for (uint32_t server = 0; server < servers; ++server) {
                ranks.push_back(server * 8 + rank % 8);
            }
            EXPECT_TRUE(NHRDual::IsSameDeviceGroup(rank, ranks));
            EXPECT_FALSE(NHRDual::IsSameDeviceGroup(servers * 8, ranks));
            std::swap(ranks[0], ranks[1]);
            EXPECT_FALSE(NHRDual::IsSameDeviceGroup(rank, ranks));
        }
    }
}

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
#include <numeric>
#include "kernel_test_helper.h"
#include "ins_temp_all_gather_nhr_dual.h"

using namespace ops_hccl;
using ops_hccl_experimental::InsTempAllGatherNHRDual;

TEST(AllGatherNHRDualKernel, UnevenChannelsTailAndRepeats)
{
    for (uint32_t channels : {2U, 4U}) {
        for (uint32_t seed = 1; seed <= 5; ++seed) {
            ExerciseCase testCase;
            testCase.channelCount = channels;
            testCase.count = 257;
            testCase.seed = seed;
            ExerciseKernel(testCase);
        }
    }
}
TEST(AllGatherNHRDualKernel, FirstPhaseHalvesProgressWhileOtherRailIsBlocked)
{
    ExerciseCase blockedIntra;
    blockedIntra.count = 257;
    blockedIntra.blockedRail = 0;
    blockedIntra.seed = 41;
    ExerciseKernel(blockedIntra);
    ExerciseCase blockedInter;
    blockedInter.count = 257;
    blockedInter.blockedRail = 1;
    blockedInter.seed = 43;
    ExerciseKernel(blockedInter);
}
TEST(AllGatherNHRDualKernel, OutputCopyAndSymmetricMemory)
{
    ExerciseCase outputCopy;
    outputCopy.outputCcl = false;
    outputCopy.seed = 47;
    ExerciseKernel(outputCopy);
    ExerciseCase symmetric;
    symmetric.outputCcl = false;
    symmetric.symmetric = true;
    symmetric.seed = 53;
    ExerciseKernel(symmetric);
}
TEST(AllGatherNHRDualKernel, EmptyChannelSlicesAndReadProtocol)
{
    ExerciseCase emptySlices;
    emptySlices.channelCount = 4;
    emptySlices.count = 1;
    emptySlices.seed = 59;
    ExerciseKernel(emptySlices);
    ExerciseCase read;
    read.seed = 61;
    read.readProtocol = true;
    ExerciseKernel(read);
    ExerciseCase emptyReadSlices;
    emptyReadSlices.channelCount = 4;
    emptyReadSlices.count = 1;
    emptyReadSlices.seed = 67;
    emptyReadSlices.readProtocol = true;
    ExerciseKernel(emptyReadSlices);
    ExerciseCase zeroCount;
    zeroCount.count = 0;
    zeroCount.seed = 71;
    ExerciseKernel(zeroCount);
}

TEST(AllGatherNHRDualKernel, SecondPhaseHalvesProgressWhileOtherRailIsBlocked)
{
    ExerciseCase blockedIntra;
    blockedIntra.count = 257;
    blockedIntra.blockedRail = 0;
    blockedIntra.seed = 73;
    blockedIntra.blockSecondPhase = true;
    ExerciseKernel(blockedIntra);
    ExerciseCase blockedInter;
    blockedInter.count = 257;
    blockedInter.blockedRail = 1;
    blockedInter.seed = 79;
    blockedInter.blockSecondPhase = true;
    ExerciseKernel(blockedInter);
}

TEST(AllGatherNHRDualKernel, ReusesChannelsThreadsAndScratchAcrossQueuedCalls)
{
    for (uint32_t seed = 101; seed < 111; ++seed) {
        ExerciseCase testCase;
        testCase.seed = seed;
        testCase.iterations = 3;
        ExerciseKernel(testCase);
    }
    ExerciseCase symmetric;
    symmetric.outputCcl = false;
    symmetric.symmetric = true;
    symmetric.seed = 113;
    symmetric.iterations = 3;
    ExerciseKernel(symmetric);
}

TEST(AllGatherNHRDualKernel, DualDieThreeToOneAndIndependentFourStreams)
{
    for (int rail = 0; rail < 2; ++rail) {
        for (int channel = 0; channel < 2; ++channel) {
            for (bool secondPhase : {false, true}) {
                ExerciseCase testCase;
                testCase.count = 256;
                testCase.blockedRail = rail;
                testCase.seed = 127 + rail * 4 + channel;
                testCase.blockSecondPhase = secondPhase;
                testCase.blockedChannel = channel;
                testCase.uniformTail = true;
                ExerciseKernel(testCase);
            }
        }
    }
}

TEST(AllGatherNHRDualKernel, FourRacksTailReadSymmetricAndReuse)
{
    for (uint32_t seed = 1; seed <= 5; ++seed) {
        ExerciseCase testCase;
        testCase.count = 257;
        testCase.seed = seed;
        testCase.iterations = 3;
        testCase.servers = 32;
        ExerciseKernel(testCase);
    }
    ExerciseCase read;
    read.channelCount = 4;
    read.seed = 151;
    read.readProtocol = true;
    read.servers = 32;
    ExerciseKernel(read);
    ExerciseCase symmetric;
    symmetric.outputCcl = false;
    symmetric.symmetric = true;
    symmetric.seed = 157;
    symmetric.iterations = 3;
    symmetric.servers = 32;
    ExerciseKernel(symmetric);
    ExerciseCase emptySlices;
    emptySlices.channelCount = 4;
    emptySlices.count = 1;
    emptySlices.seed = 163;
    emptySlices.servers = 32;
    ExerciseKernel(emptySlices);
    ExerciseCase zeroCount;
    zeroCount.count = 0;
    zeroCount.seed = 167;
    zeroCount.servers = 32;
    ExerciseKernel(zeroCount);
}

TEST(AllGatherNHRDualKernel, FourRacksBothPhasesUseBothDiesIndependently)
{
    for (int rail = 0; rail < 2; ++rail) {
        for (int channel = 0; channel < 2; ++channel) {
            for (bool secondPhase : {false, true}) {
                ExerciseCase testCase;
                testCase.count = 256;
                testCase.blockedRail = rail;
                testCase.seed = 173 + rail * 4 + channel;
                testCase.blockSecondPhase = secondPhase;
                testCase.blockedChannel = channel;
                testCase.uniformTail = true;
                testCase.servers = 32;
                ExerciseKernel(testCase);
            }
        }
    }
}

TEST(AllGatherNHRDualKernel, TwoToSixteenRacksTailAndQueuedReuse)
{
    for (uint32_t racks = 2; racks <= 16; ++racks) {
        SCOPED_TRACE(racks);
        ExerciseCase testCase;
        testCase.seed = 181 + racks;
        testCase.iterations = 2;
        testCase.servers = racks * 8;
        ExerciseKernel(testCase);
    }
}

TEST(AllGatherNHRDualKernel, NonPowerOfTwoAndMaxRacksReadSymmetricAndEmptyHalves)
{
    for (uint32_t racks : {3U, 5U, 16U}) {
        SCOPED_TRACE(racks);
        ExerciseCase read;
        read.channelCount = 4;
        read.seed = 211 + racks;
        read.readProtocol = true;
        read.servers = racks * 8;
        ExerciseKernel(read);
        ExerciseCase symmetric;
        symmetric.outputCcl = false;
        symmetric.symmetric = true;
        symmetric.seed = 229 + racks;
        symmetric.iterations = 2;
        symmetric.servers = racks * 8;
        ExerciseKernel(symmetric);
        ExerciseCase emptySlices;
        emptySlices.channelCount = 4;
        emptySlices.count = 1;
        emptySlices.seed = 251 + racks;
        emptySlices.servers = racks * 8;
        ExerciseKernel(emptySlices);
    }
}

TEST(AllGatherNHRDualKernel, NonPowerOfTwoAndMaxRacksBothPhasesUseBothDiesIndependently)
{
    for (uint32_t racks : {3U, 16U}) {
        SCOPED_TRACE(racks);
        for (int rail = 0; rail < 2; ++rail) {
            for (int channel = 0; channel < 2; ++channel) {
                for (bool secondPhase : {false, true}) {
                    ExerciseCase testCase;
                    testCase.count = 32;
                    testCase.blockedRail = rail;
                    testCase.seed = 271 + rail * 4 + channel;
                    testCase.blockSecondPhase = secondPhase;
                    testCase.blockedChannel = channel;
                    testCase.uniformTail = true;
                    testCase.servers = racks * 8;
                    ExerciseKernel(testCase);
                }
            }
        }
    }
}

TEST(AllGatherNHRDualKernel, SoleDenseRanksOutputCopyReadSymmetricAndReuse)
{
    for (uint32_t racks = 2; racks <= 16; ++racks) {
        SCOPED_TRACE(racks);
        ExerciseCase testCase;
        testCase.outputCcl = false;
        testCase.seed = 307 + racks;
        testCase.iterations = 2;
        testCase.servers = racks * 8;
        testCase.ranksPerServer = 1;
        ExerciseKernel(testCase);
    }
    ExerciseCase emptyReadSlices;
    emptyReadSlices.channelCount = 4;
    emptyReadSlices.count = 1;
    emptyReadSlices.outputCcl = false;
    emptyReadSlices.seed = 331;
    emptyReadSlices.readProtocol = true;
    emptyReadSlices.servers = 24;
    emptyReadSlices.ranksPerServer = 1;
    ExerciseKernel(emptyReadSlices);
    ExerciseCase symmetric;
    symmetric.outputCcl = false;
    symmetric.symmetric = true;
    symmetric.seed = 337;
    symmetric.iterations = 2;
    symmetric.servers = 24;
    symmetric.ranksPerServer = 1;
    ExerciseKernel(symmetric);
}

TEST(AllGatherNHRDualKernel, VariableRanksPerServerWithNonzeroLocalRank)
{
    for (uint32_t ranksPerServer = 2; ranksPerServer <= 8; ++ranksPerServer) {
        SCOPED_TRACE(ranksPerServer);
        for (bool symmetric : {false, true}) {
            ExerciseCase testCase;
            testCase.outputCcl = !symmetric;
            testCase.symmetric = symmetric;
            testCase.seed = 347 + ranksPerServer;
            testCase.iterations = 2;
            testCase.servers = 24;
            testCase.ranksPerServer = ranksPerServer;
            testCase.localRank = ranksPerServer - 1;
            ExerciseKernel(testCase);
        }
    }
}

TEST(AllGatherNHRDualKernel, LastStepReadsOutputAndReducesLocalCopy)
{
    // Cover both channel layouts, empty halves, uneven tails, and queued scratch reuse.
    for (uint32_t channels : {2U, 4U}) {
        for (uint32_t racks : {2U, 3U, 16U}) {
            for (uint32_t count : {1U, 19U, 256U}) {
                SCOPED_TRACE(
                    ::testing::Message() << "channels=" << channels << " racks=" << racks << " count=" << count);
                ExerciseCase testCase;
                testCase.channelCount = channels;
                testCase.count = count;
                testCase.outputCcl = false;
                testCase.seed = 443;
                testCase.iterations = 3;
                testCase.servers = racks * 8;
                testCase.ranksPerServer = 1;
                ExerciseKernel(testCase);
            }
        }
    }
}

TEST(AllGatherNHRDualKernel, OutputCopiesOverlapLastReadAndBothJoinBeforeConsumer)
{
    for (uint32_t racks : {2U, 3U}) {
        for (int blocked : {1, 2}) {
            ExerciseCase testCase;
            testCase.count = 256;
            testCase.outputCcl = false;
            testCase.seed = 467;
            testCase.uniformTail = true;
            testCase.servers = racks * 8;
            testCase.ranksPerServer = 1;
            testCase.blockedOutputTransfer = blocked;
            ExerciseKernel(testCase);
        }
    }
}

TEST(AllGatherNHRDualKernel, RejectsUnsupportedOperation)
{
    OpParam op{};
    op.opType = HCCL_CMD_ALLGATHER;
    op.DataDes.dataType = HCCL_DATA_TYPE_INT32;
    std::vector<uint32_t> group(16);
    std::iota(group.begin(), group.end(), 0);
    InsTempAllGatherNHRDual alg(op, 0, {group});
    TemplateDataParams data{};
    data.sliceSize = sizeof(int32_t);
    TemplateResource resources;
    op.opType = HCCL_CMD_ALLREDUCE;
    EXPECT_EQ(alg.KernelRun(op, data, resources), HCCL_E_NOT_SUPPORT);
}

TEST(AllGatherNHRDualKernel, RejectsMissingThreadsOrChannels)
{
    OpParam op{};
    op.opType = HCCL_CMD_ALLGATHER;
    op.DataDes.dataType = HCCL_DATA_TYPE_INT32;
    std::vector<uint32_t> group(16);
    std::iota(group.begin(), group.end(), 0);
    InsTempAllGatherNHRDual alg(op, 0, {group});
    TemplateDataParams data{};
    data.sliceSize = sizeof(int32_t);
    TemplateResource resources;
    resources.channels[1].resize(2);
    ASSERT_EQ(alg.SetchannelsPerRank(resources.channels), HCCL_SUCCESS);
    const auto requiredThreads = alg.GetThreadNum();
    ASSERT_GT(requiredThreads, 0U);
    resources.threads.resize(requiredThreads - 1);
    EXPECT_EQ(alg.KernelRun(op, data, resources), HCCL_E_INTERNAL);
    resources.threads.resize(requiredThreads);
    resources.channels.clear();
    EXPECT_EQ(alg.KernelRun(op, data, resources), HCCL_E_INTERNAL);
}

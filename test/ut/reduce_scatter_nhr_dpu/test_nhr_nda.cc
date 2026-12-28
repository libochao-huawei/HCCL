/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// NHR NDA 模板 host 侧 UT：槽位偏移、零长片跳过、收发与规约路径。

#include "nhr_nda_test_access.h"

#include <cstdio>
#include <map>

namespace nhr_ut {
namespace {

    constexpr u64 kInputBase = 0x1000;
    constexpr u64 kOutputBase = 0x2000;
    constexpr u64 kHcclBase = 0x3000;

    OpParam MakeNdaOpParam()
    {
        OpParam param;
        param.DataDes.dataType = HCCL_DATA_TYPE_FP16;
        param.reduceType = HCCL_REDUCE_SUM;
        std::snprintf(param.algTag, sizeof(param.algTag), "%s", "nhr_nda_ut");
        return param;
    }

    void* RemoteAddr(u32 rank)
    {
        return reinterpret_cast<void*>(static_cast<uintptr_t>(kHcclBase + 0x1000 * (rank + 1)));
    }

    TemplateResource MakeNdaResource(u32 rankSize, u32 myRank, bool nullRemote = false)
    {
        TemplateResource resource;
        resource.threads = {7};
        for (u32 rank = 0; rank < rankSize; ++rank) {
            if (rank == myRank) {
                continue;
            }
            ChannelInfo channel{};
            channel.remoteRank = rank;
            channel.handle = static_cast<ChannelHandle>(rank + 1);
            channel.remoteCclMem.addr = nullRemote ? nullptr : RemoteAddr(rank);
            channel.remoteCclMem.size = 1u << 20;
            resource.channels[rank].push_back(channel);
        }
        return resource;
    }

    template <typename Template>
    void SetupNdaTemplate(Template& tpl, u32 myRank, u32 rankSize)
    {
        std::vector<u32> ranks = MakeRankIds(rankSize);
        tpl.myRank_ = myRank;
        tpl.templateRankSize_ = rankSize;
        tpl.subCommRanks_ = {ranks};
        tpl.dataType_ = HCCL_DATA_TYPE_FP16;
        tpl.reduceOp_ = HCCL_REDUCE_SUM;
    }

    TemplateDataParams MakeNhrNdaParams(u32 rankSize, u64 sliceSize, u64 count, u64 repeatNum)
    {
        TemplateDataParams params{};
        params.sliceSize = sliceSize;
        params.count = count;
        params.repeatNum = repeatNum;
        params.inputSliceStride = sliceSize + 4;
        params.inputRepeatStride = 96;
        params.outputRepeatStride = 40;
        params.buffInfo.inputPtr = reinterpret_cast<void*>(kInputBase);
        params.buffInfo.outputPtr = reinterpret_cast<void*>(kOutputBase);
        params.buffInfo.hcclBuff.addr = reinterpret_cast<void*>(kHcclBase);
        params.buffInfo.hcclBuff.size = 1u << 20;
        params.buffInfo.inBuffBaseOff = 8;
        params.buffInfo.outBuffBaseOff = 16;
        params.buffInfo.hcclBuffBaseOff = 24;
        params.allRankSliceSize.assign(rankSize, sliceSize);
        params.allRankProcessedDataCount.assign(rankSize, count);
        params.allRankDispls.resize(rankSize);
        for (u32 rank = 0; rank < rankSize; ++rank) {
            params.allRankDispls[rank] = static_cast<u64>(rank) * sliceSize;
        }
        return params;
    }

    TemplateDataParams MakeInterParams(
        const std::vector<u64>& sliceSizes, const std::vector<u64>& sliceCounts, const std::vector<u64>& displs,
        u64 repeatNum)
    {
        TemplateDataParams params{};
        params.sliceSize = 0;
        params.tailSize = 0;
        params.repeatNum = repeatNum;
        params.allRankSliceSize = sliceSizes;
        params.allRankProcessedDataCount = sliceCounts;
        params.allRankDispls = displs;
        params.inputRepeatStride = 100;
        params.outputRepeatStride = 120;
        params.buffInfo.inputPtr = reinterpret_cast<void*>(kInputBase);
        params.buffInfo.outputPtr = reinterpret_cast<void*>(kOutputBase);
        params.buffInfo.hcclBuff.addr = reinterpret_cast<void*>(kHcclBase);
        params.buffInfo.hcclBuff.size = 1u << 20;
        params.buffInfo.inBuffBaseOff = 32;
        params.buffInfo.outBuffBaseOff = 4;
        params.buffInfo.hcclBuffBaseOff = 64;
        return params;
    }

    TEST(NhrNdaTemplateTest, CalcScratchMultipleReservesAccAndLandingSlots)
    {
        for (u32 rankSize : {1u, 2u, 4u, 8u}) {
            InsTempReduceScatterNHRNDA tpl;
            SetupNdaTemplate(tpl, 0, rankSize);
            EXPECT_EQ(tpl.CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT), 2u * rankSize);
            EXPECT_EQ(tpl.GetThreadNum(), 1u);
            EXPECT_NE(tpl.Describe().find("tempRankSize " + std::to_string(rankSize)), std::string::npos);
        }
    }

    TEST(NhrNdaTemplateTest, LocalDataCopyWritesAccSlotsWithStrideAndRepeat)
    {
        constexpr u32 kRankSize = 3;
        constexpr u64 kSliceSize = 12;
        constexpr u64 kCount = 3;
        constexpr u64 kRepeatNum = 2;
        InsTempReduceScatterNHRNDA tpl;
        SetupNdaTemplate(tpl, 0, kRankSize);
        TemplateDataParams params = MakeNhrNdaParams(kRankSize, kSliceSize, kCount, kRepeatNum);
        ResetStubState();

        ASSERT_EQ(tpl.LocalDataCopy(params, 7), HCCL_SUCCESS);
        ASSERT_EQ(CopyCalls().size(), kRankSize * kRepeatNum);
        for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
            for (u32 sliceIdx = 0; sliceIdx < kRankSize; ++sliceIdx) {
                const CopyCall& call = CopyCalls()[repeatIdx * kRankSize + sliceIdx];
                EXPECT_EQ(call.srcAddr, params.buffInfo.inputPtr);
                EXPECT_EQ(
                    call.srcOffset, params.buffInfo.inBuffBaseOff + repeatIdx * params.inputRepeatStride
                                        + sliceIdx * params.inputSliceStride);
                EXPECT_EQ(call.dstAddr, params.buffInfo.hcclBuff.addr);
                EXPECT_EQ(call.dstOffset, tpl.AccSlotOffset(params, sliceIdx, repeatIdx));
                EXPECT_EQ(call.srcSize, kSliceSize);
                EXPECT_EQ(call.srcCount, kCount);
            }
        }
    }

    TEST(NhrNdaTemplateTest, PostLocalCopyCopiesOwnAccSlotToOutput)
    {
        constexpr u32 kRankSize = 3;
        constexpr u64 kSliceSize = 12;
        constexpr u64 kRepeatNum = 2;
        InsTempReduceScatterNHRNDA tpl;
        SetupNdaTemplate(tpl, 2, kRankSize);
        TemplateDataParams params = MakeNhrNdaParams(kRankSize, kSliceSize, 3, kRepeatNum);
        ResetStubState();

        ASSERT_EQ(tpl.PostLocalCopy(params, 7), HCCL_SUCCESS);
        ASSERT_EQ(CopyCalls().size(), kRepeatNum);
        for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
            const CopyCall& call = CopyCalls()[repeatIdx];
            EXPECT_EQ(call.srcAddr, params.buffInfo.hcclBuff.addr);
            EXPECT_EQ(call.srcOffset, tpl.AccSlotOffset(params, 2, repeatIdx));
            EXPECT_EQ(call.dstAddr, params.buffInfo.outputPtr);
            EXPECT_EQ(call.dstOffset, params.buffInfo.outBuffBaseOff + repeatIdx * params.outputRepeatStride);
            EXPECT_EQ(call.srcSize, kSliceSize);
            EXPECT_EQ(call.srcCount, 3u);
        }
    }

    TEST(NhrNdaTemplateTest, RunNhrUsesAccumulatorAndLandingSlotRanges)
    {
        constexpr u32 kRankSize = 4;
        constexpr u32 kMyRank = 0;
        constexpr u64 kSliceSize = 12;
        constexpr u64 kRepeatNum = 2;
        InsTempReduceScatterNHRNDA tpl;
        SetupNdaTemplate(tpl, kMyRank, kRankSize);
        TemplateDataParams params = MakeNhrNdaParams(kRankSize, kSliceSize, 3, kRepeatNum);
        TemplateResource resource = MakeNdaResource(kRankSize, kMyRank);
        const OpParam param = MakeNdaOpParam();
        ResetStubState();

        ASSERT_EQ(tpl.RunNHR(param, params, resource), HCCL_SUCCESS);
        ASSERT_EQ(NdaWriteCalls().size(), GetNHRStepNum(kRankSize));
        EXPECT_EQ(BatchModeCounts().endCount, 0u);
        EXPECT_EQ(BatchModeCounts().startCount, 0u);

        u32 totalReduceCalls = 0;
        for (u32 step = 0; step < GetNHRStepNum(kRankSize); ++step) {
            AicpuNHRStepInfo info;
            ASSERT_EQ(tpl.GetStepInfo(step, info), HCCL_SUCCESS);
            const NdaWriteCall& write = NdaWriteCalls()[step];
            EXPECT_EQ(write.thread, 7u);
            EXPECT_EQ(write.txRemoteRank, info.toRank);
            EXPECT_EQ(write.rxRemoteRank, info.fromRank);
            ASSERT_EQ(write.txSrcSlices.size(), info.txSliceIdxs.size() * kRepeatNum);
            ASSERT_EQ(write.rxDstSlices.size(), info.rxSliceIdxs.size() * kRepeatNum);

            size_t txPos = 0;
            size_t rxPos = 0;
            for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
                for (u32 sliceIdx : info.txSliceIdxs) {
                    const DataSlice& src = write.txSrcSlices[txPos];
                    const DataSlice& dst = write.txDstSlices[txPos];
                    EXPECT_EQ(src.addr_, params.buffInfo.hcclBuff.addr);
                    EXPECT_EQ(src.offset_, tpl.AccSlotOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(dst.addr_, RemoteAddr(info.toRank));
                    EXPECT_EQ(dst.offset_, tpl.LandingSlotOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(src.size_, kSliceSize);
                    ++txPos;
                }
                for (u32 sliceIdx : info.rxSliceIdxs) {
                    const DataSlice& src = write.rxSrcSlices[rxPos];
                    const DataSlice& dst = write.rxDstSlices[rxPos];
                    EXPECT_EQ(src.addr_, RemoteAddr(info.fromRank));
                    EXPECT_EQ(src.offset_, tpl.AccSlotOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(dst.addr_, params.buffInfo.hcclBuff.addr);
                    EXPECT_EQ(dst.offset_, tpl.LandingSlotOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(src.size_, kSliceSize);
                    ++rxPos;
                }
            }
            totalReduceCalls += static_cast<u32>(info.rxSliceIdxs.size() * kRepeatNum);
        }

        ASSERT_EQ(ReduceCalls().size(), totalReduceCalls);
        size_t reducePos = 0;
        for (u32 step = 0; step < GetNHRStepNum(kRankSize); ++step) {
            AicpuNHRStepInfo info;
            ASSERT_EQ(tpl.GetStepInfo(step, info), HCCL_SUCCESS);
            for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
                for (u32 sliceIdx : info.rxSliceIdxs) {
                    const ReduceCall& call = ReduceCalls()[reducePos++];
                    EXPECT_EQ(call.thread, 7u);
                    EXPECT_EQ(call.srcSlice.addr_, params.buffInfo.hcclBuff.addr);
                    EXPECT_EQ(call.srcSlice.offset_, tpl.LandingSlotOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(call.dstSlice.addr_, params.buffInfo.hcclBuff.addr);
                    EXPECT_EQ(call.dstSlice.offset_, tpl.AccSlotOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(call.srcSlice.size_, kSliceSize);
                    EXPECT_EQ(call.dataType, HCCL_DATA_TYPE_FP16);
                }
            }
        }
    }

    TEST(NhrNdaTemplateTest, KernelRunRejectsEmptyThreadsAndChannelErrors)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNHRNDA tpl;
        SetupNdaTemplate(tpl, 0, kRankSize);
        TemplateDataParams params = MakeNhrNdaParams(kRankSize, 12, 3, 1);
        const OpParam param = MakeNdaOpParam();

        TemplateResource noThreadResource = MakeNdaResource(kRankSize, 0);
        noThreadResource.threads.clear();
        ResetStubState();
        EXPECT_EQ(tpl.KernelRun(param, params, noThreadResource), HCCL_E_INTERNAL);
        EXPECT_TRUE(CopyCalls().empty());

        ResetStubState();
        TemplateResource resource = MakeNdaResource(kRankSize, 0);
        resource.channels.clear();
        EXPECT_EQ(tpl.KernelRun(param, params, resource), HCCL_E_PARA);
        EXPECT_TRUE(NdaWriteCalls().empty());

        ResetStubState();
        TemplateResource nullRemote = MakeNdaResource(kRankSize, 0, true);
        EXPECT_EQ(tpl.RunNHR(param, params, nullRemote), HCCL_E_PARA);
    }

    TEST(NhrNdaTemplateTest, SendFailurePropagatesWithoutBatchModeSwitch)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNHRNDA tpl;
        SetupNdaTemplate(tpl, 0, kRankSize);
        TemplateDataParams params = MakeNhrNdaParams(kRankSize, 12, 3, 1);
        TemplateResource resource = MakeNdaResource(kRankSize, 0);
        const OpParam param = MakeNdaOpParam();
        ResetStubState();
        SetSendRecvWriteResult(HCCL_E_INTERNAL);

        EXPECT_EQ(tpl.RunNHR(param, params, resource), HCCL_E_INTERNAL);
        EXPECT_EQ(BatchModeCounts().endCount, 0u);
        EXPECT_EQ(BatchModeCounts().startCount, 0u);
        EXPECT_TRUE(ReduceCalls().empty());
    }

    TEST(NhrNdaTemplateTest, SpecialDtypeKeepsBatchModeConversion)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNHRNDA tpl;
        SetupNdaTemplate(tpl, 0, kRankSize);
        tpl.dataType_ = HCCL_DATA_TYPE_INT64;
        TemplateDataParams params = MakeNhrNdaParams(kRankSize, 12, 3, 1);
        TemplateResource resource = MakeNdaResource(kRankSize, 0);
        OpParam param = MakeNdaOpParam();
        param.DataDes.dataType = HCCL_DATA_TYPE_INT64;
        ResetStubState();

        ASSERT_EQ(tpl.RunNHR(param, params, resource), HCCL_SUCCESS);
        EXPECT_EQ(BatchModeCounts().endCount, 1u);
        EXPECT_EQ(BatchModeCounts().startCount, 1u);
    }

    TEST(NhrNdaInterTemplateTest, CalcScratchAndSlotOffsetsUsePerRankDispls)
    {
        constexpr u32 kRankSize = 4;
        InsTempReduceScatterNHRNDAInter tpl;
        SetupNdaTemplate(tpl, 0, kRankSize);
        TemplateDataParams params = MakeInterParams({8, 8, 4, 0}, {2, 2, 1, 0}, {0, 8, 16, 20}, 2);

        EXPECT_EQ(tpl.CalcScratchMultiple(BufferType::INPUT, BufferType::OUTPUT), kRankSize);
        EXPECT_EQ(tpl.GetThreadNum(), 1u);
        EXPECT_EQ(tpl.AccSliceOffset(params, 2, 1), 32 + 100 + 16);
        EXPECT_EQ(tpl.LandingSliceOffset(params, 2, 1), 64 + 120 + 16);
        EXPECT_NE(tpl.AccSliceOffset(params, 2, 1), tpl.LandingSliceOffset(params, 2, 1));
    }

    TEST(NhrNdaInterTemplateTest, RunNhrSkipsZeroLengthSlicesAndReducesLandingIntoAcc)
    {
        constexpr u32 kRankSize = 4;
        constexpr u32 kMyRank = 0;
        constexpr u64 kRepeatNum = 2;
        InsTempReduceScatterNHRNDAInter tpl;
        SetupNdaTemplate(tpl, kMyRank, kRankSize);
        TemplateDataParams params = MakeInterParams({8, 8, 4, 0}, {2, 2, 1, 0}, {0, 8, 16, 20}, kRepeatNum);
        TemplateResource resource = MakeNdaResource(kRankSize, kMyRank);
        const OpParam param = MakeNdaOpParam();
        ResetStubState();

        ASSERT_EQ(tpl.RunNHR(param, params, resource), HCCL_SUCCESS);
        ASSERT_EQ(NdaWriteCalls().size(), GetNHRStepNum(kRankSize));
        EXPECT_EQ(BatchModeCounts().endCount, 0u);
        EXPECT_EQ(BatchModeCounts().startCount, 0u);

        u32 totalReduceCalls = 0;
        for (u32 step = 0; step < GetNHRStepNum(kRankSize); ++step) {
            AicpuNHRStepInfo info;
            ASSERT_EQ(tpl.GetStepInfo(step, info), HCCL_SUCCESS);
            const NdaWriteCall& write = NdaWriteCalls()[step];
            EXPECT_EQ(write.txRemoteRank, info.toRank);
            EXPECT_EQ(write.rxRemoteRank, info.fromRank);

            std::vector<u32> expectedTx;
            for (u32 sliceIdx : info.txSliceIdxs) {
                if (params.allRankSliceSize.at(sliceIdx) != 0) {
                    expectedTx.push_back(sliceIdx);
                }
            }
            std::vector<u32> expectedRx;
            for (u32 sliceIdx : info.rxSliceIdxs) {
                if (params.allRankSliceSize.at(sliceIdx) != 0) {
                    expectedRx.push_back(sliceIdx);
                }
            }
            ASSERT_EQ(write.txSrcSlices.size(), expectedTx.size() * kRepeatNum);
            ASSERT_EQ(write.rxDstSlices.size(), expectedRx.size() * kRepeatNum);

            size_t txPos = 0;
            size_t rxPos = 0;
            for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
                for (u32 sliceIdx : expectedTx) {
                    EXPECT_EQ(write.txSrcSlices[txPos].addr_, params.buffInfo.inputPtr);
                    EXPECT_EQ(write.txSrcSlices[txPos].offset_, tpl.AccSliceOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(write.txDstSlices[txPos].addr_, RemoteAddr(info.toRank));
                    EXPECT_EQ(write.txDstSlices[txPos].offset_, tpl.LandingSliceOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(write.txSrcSlices[txPos].size_, params.allRankSliceSize.at(sliceIdx));
                    ++txPos;
                }
                for (u32 sliceIdx : expectedRx) {
                    EXPECT_EQ(write.rxSrcSlices[rxPos].addr_, RemoteAddr(info.fromRank));
                    EXPECT_EQ(write.rxSrcSlices[rxPos].offset_, tpl.AccSliceOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(write.rxDstSlices[rxPos].addr_, params.buffInfo.hcclBuff.addr);
                    EXPECT_EQ(write.rxDstSlices[rxPos].offset_, tpl.LandingSliceOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(write.rxSrcSlices[rxPos].size_, params.allRankSliceSize.at(sliceIdx));
                    ++rxPos;
                }
            }
            totalReduceCalls += static_cast<u32>(expectedRx.size() * kRepeatNum);
        }

        ASSERT_EQ(ReduceCalls().size(), totalReduceCalls);
        size_t reducePos = 0;
        for (u32 step = 0; step < GetNHRStepNum(kRankSize); ++step) {
            AicpuNHRStepInfo info;
            ASSERT_EQ(tpl.GetStepInfo(step, info), HCCL_SUCCESS);
            for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
                for (u32 sliceIdx : info.rxSliceIdxs) {
                    if (params.allRankSliceSize.at(sliceIdx) == 0) {
                        continue;
                    }
                    const ReduceCall& call = ReduceCalls()[reducePos++];
                    EXPECT_EQ(call.srcSlice.addr_, params.buffInfo.hcclBuff.addr);
                    EXPECT_EQ(call.srcSlice.offset_, tpl.LandingSliceOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(call.dstSlice.addr_, params.buffInfo.inputPtr);
                    EXPECT_EQ(call.dstSlice.offset_, tpl.AccSliceOffset(params, sliceIdx, repeatIdx));
                    EXPECT_EQ(call.srcSlice.size_, params.allRankSliceSize.at(sliceIdx));
                }
            }
        }
    }

    TEST(NhrNdaInterTemplateTest, RunNhrSkipsZeroRxSliceForEmptyTailRank)
    {
        constexpr u32 kRankSize = 4;
        constexpr u32 kMyRank = 3;
        InsTempReduceScatterNHRNDAInter tpl;
        SetupNdaTemplate(tpl, kMyRank, kRankSize);
        TemplateDataParams params = MakeInterParams({4, 4, 4, 0}, {1, 1, 1, 0}, {0, 4, 8, 12}, 1);
        TemplateResource resource = MakeNdaResource(kRankSize, kMyRank);
        const OpParam param = MakeNdaOpParam();
        ResetStubState();

        ASSERT_EQ(tpl.RunNHR(param, params, resource), HCCL_SUCCESS);
        ASSERT_EQ(NdaWriteCalls().size(), GetNHRStepNum(kRankSize));
        EXPECT_EQ(NdaWriteCalls()[0].rxSrcSlices.size(), 1u);
        EXPECT_EQ(NdaWriteCalls()[0].rxSrcSlices[0].size_, 4u);
        EXPECT_TRUE(NdaWriteCalls()[1].rxSrcSlices.empty());
        ASSERT_EQ(ReduceCalls().size(), 1u);
        EXPECT_EQ(ReduceCalls()[0].srcSlice.size_, 4u);
    }

    TEST(NhrNdaInterTemplateTest, PostLocalCopyHonorsDisplsAndInPlaceSkip)
    {
        constexpr u32 kRankSize = 4;
        constexpr u32 kMyRank = 2;
        constexpr u64 kRepeatNum = 2;
        InsTempReduceScatterNHRNDAInter tpl;
        SetupNdaTemplate(tpl, kMyRank, kRankSize);
        TemplateDataParams params = MakeInterParams({8, 8, 4, 0}, {2, 2, 1, 0}, {0, 8, 16, 20}, kRepeatNum);
        ResetStubState();

        ASSERT_EQ(tpl.PostLocalCopy(params, 7), HCCL_SUCCESS);
        ASSERT_EQ(CopyCalls().size(), kRepeatNum);
        for (u64 repeatIdx = 0; repeatIdx < kRepeatNum; ++repeatIdx) {
            const CopyCall& call = CopyCalls()[repeatIdx];
            EXPECT_EQ(call.srcAddr, params.buffInfo.inputPtr);
            EXPECT_EQ(call.srcOffset, tpl.AccSliceOffset(params, kMyRank, repeatIdx));
            EXPECT_EQ(call.dstAddr, params.buffInfo.outputPtr);
            EXPECT_EQ(
                call.dstOffset, params.buffInfo.outBuffBaseOff + repeatIdx * params.outputRepeatStride
                                    + params.allRankDispls.at(kMyRank));
            EXPECT_EQ(call.srcSize, params.allRankSliceSize.at(kMyRank));
            EXPECT_EQ(call.srcCount, params.allRankProcessedDataCount.at(kMyRank));
        }

        TemplateDataParams inPlace = params;
        inPlace.buffInfo.outputPtr = inPlace.buffInfo.inputPtr;
        inPlace.buffInfo.inBuffBaseOff = 0;
        inPlace.buffInfo.outBuffBaseOff = 0;
        inPlace.inputRepeatStride = 100;
        inPlace.outputRepeatStride = 100;
        ResetStubState();
        ASSERT_EQ(tpl.PostLocalCopy(inPlace, 7), HCCL_SUCCESS);
        EXPECT_TRUE(CopyCalls().empty());

        TemplateDataParams zeroSlice = MakeInterParams({4, 4, 4, 0}, {1, 1, 1, 0}, {0, 4, 8, 12}, 1);
        SetupNdaTemplate(tpl, 3, kRankSize);
        ResetStubState();
        ASSERT_EQ(tpl.PostLocalCopy(zeroSlice, 7), HCCL_SUCCESS);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrNdaInterTemplateTest, KernelRunRejectsEmptyThreadsAndChannelErrors)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNHRNDAInter tpl;
        SetupNdaTemplate(tpl, 0, kRankSize);
        TemplateDataParams params = MakeInterParams({8, 8}, {2, 2}, {0, 8}, 1);
        const OpParam param = MakeNdaOpParam();

        TemplateResource noThreadResource = MakeNdaResource(kRankSize, 0);
        noThreadResource.threads.clear();
        ResetStubState();
        EXPECT_EQ(tpl.KernelRun(param, params, noThreadResource), HCCL_E_INTERNAL);

        ResetStubState();
        TemplateResource resource = MakeNdaResource(kRankSize, 0);
        resource.channels.clear();
        EXPECT_EQ(tpl.KernelRun(param, params, resource), HCCL_E_PARA);
        EXPECT_TRUE(NdaWriteCalls().empty());
    }

} // namespace
} // namespace nhr_ut

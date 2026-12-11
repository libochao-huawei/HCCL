/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// PostLocalCopy 的寻址偏移契约：分片元数据从 allRank* 三表直取。

#include "nhr_test_access.h"

namespace nhr_ut {
namespace {

    constexpr u64 kOutBuffBaseOff = 4;
    constexpr u64 kHcclBuffBaseOff = 40;

    TemplateResource MakeResource()
    {
        TemplateResource resource;
        resource.threads = {1};
        resource.npu2DpuShmemPtr = reinterpret_cast<void*>(0x4000);
        resource.dpu2NpuShmemPtr = reinterpret_cast<void*>(0x5000);
        return resource;
    }

    TemplateDataParams MakeSplitParams()
    {
        TemplateDataParams params = MakeStrideParams();
        params.allRankSliceSize = {10, 0, 20};
        params.allRankProcessedDataCount = {1, 0, 2};
        params.allRankDispls = {5, 0, 7};
        return params;
    }

    TEST(NhrLayoutTest, PostLocalCopyStrideConventionAddressing)
    {
        constexpr u32 kRankSize = 3;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 1, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams(kRankSize);
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_SUCCESS);

        ASSERT_EQ(CopyCalls().size(), raw.repeatNum);
        for (u32 rpt = 0; rpt < raw.repeatNum; ++rpt) {
            // 本 rank 逻辑下标 1 的槽位 = 槽位基址 + 1 * inputSliceStride（原地规约后即为本 rank 结果）
            const u64 expectedSrc = kHcclBuffBaseOff + rpt * kRankSize * raw.sliceSize + raw.inputSliceStride;
            const u64 expectedDst = kOutBuffBaseOff + rpt * raw.outputRepeatStride;
            EXPECT_EQ(CopyCalls()[rpt].srcAddr, reinterpret_cast<void*>(0x2000));
            EXPECT_EQ(CopyCalls()[rpt].srcOffset, expectedSrc) << "rpt=" << rpt;
            EXPECT_EQ(CopyCalls()[rpt].dstAddr, reinterpret_cast<void*>(0x3000));
            EXPECT_EQ(CopyCalls()[rpt].dstOffset, expectedDst) << "rpt=" << rpt;
            EXPECT_EQ(CopyCalls()[rpt].srcSize, raw.sliceSize);
            EXPECT_EQ(CopyCalls()[rpt].srcCount, raw.count);
        }
    }

    TEST(NhrLayoutTest, PostLocalCopySplitConventionAddressing)
    {
        constexpr u32 kRankSize = 3;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 2, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeSplitParams();
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_SUCCESS);

        // 本 rank 逻辑下标 2：sliceSize=20，displs=7
        ASSERT_EQ(CopyCalls().size(), raw.repeatNum);
        for (u32 rpt = 0; rpt < raw.repeatNum; ++rpt) {
            EXPECT_EQ(CopyCalls()[rpt].srcOffset, kHcclBuffBaseOff + rpt * kRankSize * 20 + 7);
            EXPECT_EQ(CopyCalls()[rpt].dstOffset, kOutBuffBaseOff + rpt * raw.outputRepeatStride);
            EXPECT_EQ(CopyCalls()[rpt].srcSize, 20u);
            EXPECT_EQ(CopyCalls()[rpt].srcCount, 2u);
        }
    }

    TEST(NhrLayoutTest, PostLocalCopyReturnsEarlyWithoutOutputBuffer)
    {
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 0, MakeRankIds(2));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams();
        raw.buffInfo.outputPtr = nullptr;
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_SUCCESS);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrLayoutTest, PostLocalCopySkipsEmptyLocalSlice)
    {
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 1, MakeRankIds(3));
        ResetStubState();

        TemplateDataParams raw = MakeSplitParams();
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_SUCCESS);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrLayoutTest, PostLocalCopySkipsWhenSourceEqualsDestination)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 1, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams();
        // 用户输出直接落在本 rank 的 CCL-OUT 槽位：src 与 dst 同址时必须跳过回写
        raw.buffInfo.outputPtr = raw.buffInfo.hcclBuff.addr;
        raw.buffInfo.outBuffBaseOff = raw.buffInfo.hcclBuffBaseOff + raw.allRankDispls[1];
        raw.repeatNum = 1;
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_SUCCESS);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrLayoutTest, PostLocalCopyRejectsInconsistentSliceTables)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 1, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams();
        // 三表长度必须等于 rankSize，否则 .at() 越界；应在入口返回参数错误
        raw.allRankSliceSize.pop_back();
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_E_PARA);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrLayoutTest, PostLocalCopyRejectsSlotBeyondCclOutRange)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 1, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams(kRankSize);
        // 槽位越过 CCL-OUT 半区尾部时必须拦截，避免越界读写
        raw.allRankDispls[1] = raw.buffInfo.hcclBuff.size;
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_E_PARA);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrLayoutTest, PostLocalCopyRejectsSlotTailBeyondCclOutRange)
    {
        constexpr u32 kRankSize = 2;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 1, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams(kRankSize);
        // 槽位基址仍在界内，但尾部越过整块 CCL 尾部：命中 sliceSize > size - scratchBase 分支
        raw.allRankDispls[1] = raw.buffInfo.hcclBuff.size - raw.buffInfo.hcclBuffBaseOff - raw.sliceSize + 1;
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_E_PARA);
        EXPECT_TRUE(CopyCalls().empty());
    }

    TEST(NhrLayoutTest, RepeatStrideTermsAreNotInterchangeable)
    {
        // scratch 侧 rpt 步长 = N * sliceSize（N 个槽位），
        // output 侧 = outputRepeatStride（紧凑 1/N），二者相差 N 倍
        constexpr u32 kRankSize = 3;
        InsTempReduceScatterNhrDpu tpl;
        SetupTemplate(tpl, 0, MakeRankIds(kRankSize));
        ResetStubState();

        TemplateDataParams raw = MakeStrideParams(kRankSize);
        ASSERT_EQ(tpl.PostLocalCopy(raw, MakeResource()), HCCL_SUCCESS);
        ASSERT_EQ(CopyCalls().size(), 2u);

        const u64 scratchStep = kRankSize * raw.sliceSize;
        const u64 outputStep = raw.outputRepeatStride;
        EXPECT_EQ(CopyCalls()[1].srcOffset - CopyCalls()[0].srcOffset, scratchStep);
        EXPECT_EQ(CopyCalls()[1].dstOffset - CopyCalls()[0].dstOffset, outputStep);
        EXPECT_NE(scratchStep, outputStep);
    }

} // namespace
} // namespace nhr_ut

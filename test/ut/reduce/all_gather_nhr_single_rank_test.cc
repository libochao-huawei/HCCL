/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// InsTempAllGatherNHR 单 rank 空 channels 直通 UT。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "ins_temp_all_gather_nhr.h"

void StubResetDataPlaneCalls();
size_t StubCountLocalCopiesExact(const void* srcBuff, u64 srcOff, const void* dstBuff, u64 dstOff, u64 size);

namespace {

using ops_hccl::BufferType;
using ops_hccl::InsTempAllGatherNHR;
using ops_hccl::OpParam;
using ops_hccl::TemplateDataParams;
using ops_hccl::TemplateResource;

constexpr u64 kSliceSize = 64;
constexpr u64 kInBaseOff = 100;
constexpr u64 kOutBaseOff = 200;
constexpr u64 kCclBaseOff = 300;

struct AllGatherNhrSingleRankCtx {
    OpParam param;
    TemplateDataParams params;
    TemplateResource resource;
    std::vector<uint8_t> inputBuf;
    std::vector<uint8_t> outputBuf;
    std::vector<uint8_t> cclBuf;
};

std::unique_ptr<AllGatherNhrSingleRankCtx> MakeCtx()
{
    auto ctx = std::make_unique<AllGatherNhrSingleRankCtx>();
    ctx->param.DataDes.dataType = HCCL_DATA_TYPE_FP32;

    ctx->inputBuf.assign(4096, 0);
    ctx->outputBuf.assign(4096, 0);
    ctx->cclBuf.assign(4096, 0);

    TemplateDataParams& p = ctx->params;
    p.sliceSize = kSliceSize;
    p.tailSize = kSliceSize; // 单 rank 执行器真实契约 tailSize == sliceSize
    p.count = kSliceSize / sizeof(float);
    p.repeatNum = 1;
    p.inputSliceStride = kSliceSize;
    p.outputSliceStride = kSliceSize;
    p.buffInfo.inputPtr = ctx->inputBuf.data();
    p.buffInfo.outputPtr = ctx->outputBuf.data();
    p.buffInfo.hcclBuff.addr = ctx->cclBuf.data();
    p.buffInfo.hcclBuff.size = ctx->cclBuf.size();
    p.buffInfo.inBuffBaseOff = kInBaseOff;
    p.buffInfo.outBuffBaseOff = kOutBaseOff;
    p.buffInfo.hcclBuffBaseOff = kCclBaseOff;
    p.buffInfo.inBuffType = BufferType::INPUT;
    p.buffInfo.outBuffType = BufferType::OUTPUT;
    p.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    // 未调用 SetchannelsPerRank 时 GetThreadNum 沿用默认值 2
    ctx->resource.threads = {1, 2};
    return ctx;
}

TEST(AllGatherNhrSingleRank, EmptyChannelsStraightThroughToOutput)
{
    auto ctx = MakeCtx();
    InsTempAllGatherNHR tpl;
    tpl.myRank_ = 0;
    tpl.templateRankSize_ = 1;
    tpl.subCommRanks_ = {{0}};
    StubResetDataPlaneCalls();

    HcclResult ret = tpl.KernelRun(ctx->param, ctx->params, ctx->resource);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->inputBuf.data(), kInBaseOff, ctx->cclBuf.data(), kCclBaseOff, kSliceSize), 1u)
        << "单 rank 空 channels 应完成 input→CCL 拷贝";
    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->cclBuf.data(), kCclBaseOff, ctx->outputBuf.data(), kOutBaseOff, kSliceSize), 1u)
        << "单 rank 空 channels 应完成 CCL→output 拷贝";
}

} // namespace

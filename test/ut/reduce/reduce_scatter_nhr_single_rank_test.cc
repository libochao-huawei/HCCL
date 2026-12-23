/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// InsTempReduceScatterNHR 单 rank 直通与多 rank 空通道守卫的模板级 UT。

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "ins_temp_reduce_scatter_nhr.h"

// 数据面桩记录访问
void StubResetDataPlaneCalls();
size_t StubCountLocalCopiesExact(const void* srcBuff, u64 srcOff, const void* dstBuff, u64 dstOff, u64 size);
size_t StubCountCallsWithDstBuff(const void* buff);

namespace {

using ops_hccl::BufferType;
using ops_hccl::InsTempReduceScatterNHR;
using ops_hccl::OpParam;
using ops_hccl::TemplateDataParams;
using ops_hccl::TemplateResource;

constexpr u64 kSliceSize = 64;        // 单 rank 正片字节数（FP32 → 16 元素）
constexpr u64 kTailSize = kSliceSize; // 单 rank 时执行器 tailSize == sliceSize（整片）
constexpr u64 kInBaseOff = 100;
constexpr u64 kOutBaseOff = 200;
constexpr u64 kCclBaseOff = 300;

struct RsNhrSingleRankCtx {
    OpParam param;
    TemplateDataParams params;
    TemplateResource resource;
    std::vector<uint8_t> inputBuf;
    std::vector<uint8_t> outputBuf;
    std::vector<uint8_t> cclBuf;
};

// 堆上构造保证 buffer 指针生命周期一致。
std::unique_ptr<RsNhrSingleRankCtx> MakeCtx(u64 tailSize, bool symmetric)
{
    auto ctx = std::make_unique<RsNhrSingleRankCtx>();

    ctx->param.DataDes.dataType = HCCL_DATA_TYPE_FP32; // dataTypeSize_ = 4
    ctx->param.supportSymmetricMemory = symmetric;

    ctx->inputBuf.assign(4096, 0);
    ctx->outputBuf.assign(4096, 0);
    ctx->cclBuf.assign(4096, 0);
    if (symmetric) {
        // input 侧窗口即可开启对称内存路径
        ctx->param.inputSymWindow = ctx->inputBuf.data();
    }

    TemplateDataParams& p = ctx->params;
    p.sliceSize = kSliceSize;
    p.tailSize = tailSize;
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
    // inBuffType 与 hcclBuffType 不同以触发预拷贝
    p.buffInfo.inBuffType = BufferType::INPUT;
    p.buffInfo.outBuffType = BufferType::OUTPUT;
    p.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    ctx->resource.threads = {1};
    // channels 保持为空
    return ctx;
}

void SetupTemplate(InsTempReduceScatterNHR& tpl, u32 rankSize)
{
    tpl.myRank_ = 0;
    tpl.templateRankSize_ = rankSize;
    std::vector<u32> ranks(rankSize);
    for (u32 i = 0; i < rankSize; ++i) {
        ranks[i] = i;
    }
    tpl.subCommRanks_ = {ranks};
    // channelsPerRank_ 默认 1，GetThreadNum() 恒为 1
}

// 单 rank 无尾片：整片直通。
TEST(ReduceScatterNhrSingleRank, MainSliceStraightThrough)
{
    auto ctx = MakeCtx(0, false);
    InsTempReduceScatterNHR tpl;
    SetupTemplate(tpl, 1);
    StubResetDataPlaneCalls();
    HcclResult ret = tpl.KernelRun(ctx->param, ctx->params, ctx->resource);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(tpl.sizeOut_.size(), 1u) << "单 rank 应仅构造单个通道分片";
    EXPECT_EQ(tpl.sizeOut_[0], kSliceSize) << "单 rank 正片不应再按通道切分";
    ASSERT_EQ(tpl.elemOffset_.size(), 1u);
    EXPECT_EQ(tpl.elemOffset_[0], 0u);

    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->inputBuf.data(), kInBaseOff, ctx->cclBuf.data(), kCclBaseOff, kSliceSize), 1u)
        << "输入→CCL 预拷贝应为整片";
    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->cclBuf.data(), kCclBaseOff, ctx->outputBuf.data(), kOutBaseOff, kSliceSize), 1u)
        << "CCL→输出回拷应为整片";
}

// 单 rank 含尾片：尾片整段直通。
TEST(ReduceScatterNhrSingleRank, TailSliceStraightThrough)
{
    auto ctx = MakeCtx(kTailSize, false);
    InsTempReduceScatterNHR tpl;
    SetupTemplate(tpl, 1);
    StubResetDataPlaneCalls();

    HcclResult ret = tpl.KernelRun(ctx->param, ctx->params, ctx->resource);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    ASSERT_EQ(tpl.sizeOut_.size(), 1u);
    EXPECT_EQ(tpl.sizeOut_[0], kSliceSize);
    ASSERT_EQ(tpl.elemOffset_.size(), 1u);
    EXPECT_EQ(tpl.elemOffset_[0], 0u);
    ASSERT_EQ(tpl.sizeOutTail_.size(), 1u) << "单 rank 尾片应构造单个通道分片";
    EXPECT_EQ(tpl.sizeOutTail_[0], kTailSize) << "单 rank 尾片不应再按通道切分";
    ASSERT_EQ(tpl.elemOffsetTail_.size(), 1u);
    EXPECT_EQ(tpl.elemOffsetTail_[0], 0u);

    // 单 rank 时按尾片整段搬运
    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->inputBuf.data(), kInBaseOff, ctx->cclBuf.data(), kCclBaseOff, kTailSize), 1u);
    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->cclBuf.data(), kCclBaseOff, ctx->outputBuf.data(), kOutBaseOff, kTailSize), 1u);
}

// 单 rank 对称内存：跳过预拷贝整片回拷。
TEST(ReduceScatterNhrSingleRank, SymmetricMemorySkipsPreCopy)
{
    auto ctx = MakeCtx(0, true);
    InsTempReduceScatterNHR tpl;
    SetupTemplate(tpl, 1);
    StubResetDataPlaneCalls();

    HcclResult ret = tpl.KernelRun(ctx->param, ctx->params, ctx->resource);

    ASSERT_EQ(ret, HCCL_SUCCESS);
    EXPECT_EQ(StubCountCallsWithDstBuff(ctx->cclBuf.data()), 0u) << "对称内存路径不应落 CCL 预拷贝";
    EXPECT_EQ(
        StubCountLocalCopiesExact(ctx->inputBuf.data(), kInBaseOff, ctx->outputBuf.data(), kOutBaseOff, kSliceSize), 1u)
        << "对称内存回拷应整片从 input 直写 output";
}

// 多 rank 空 channels：入口报错且不搬运。
TEST(ReduceScatterNhrSingleRank, MultiRankEmptyChannelsRejected)
{
    auto ctx = MakeCtx(0, false);
    InsTempReduceScatterNHR tpl;
    SetupTemplate(tpl, 2); // 多 rank，但 resource.channels 仍为空
    StubResetDataPlaneCalls();

    HcclResult ret = tpl.KernelRun(ctx->param, ctx->params, ctx->resource);

    EXPECT_EQ(ret, HCCL_E_INTERNAL) << "多 rank 空通道应在入口直接报建链异常";
    EXPECT_EQ(StubCountCallsWithDstBuff(ctx->outputBuf.data()), 0u);
    EXPECT_EQ(StubCountCallsWithDstBuff(ctx->cclBuf.data()), 0u);
}

} // namespace

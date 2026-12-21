/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// RearrangeToSigma scratch 来源 UT：显式 scratch 必须替代整个输出尾段；未设置时保留兼容回退。
// rankSize=6 为非 2 次幂且 σ 非恒等，确保进入真实环搬移路径。
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <vector>
#include "ins_temp_scatter_rhd.h"
#include "template_utils.h"

using namespace ops_hccl;

// rhd_ut_stub.cc 定义的录制口（定义见该文件；三处 UtLocalCopyCall 定义逐字一致，ODR 安全）
struct UtLocalCopyCall {
    const void* src;
    void* dst;
    uint64_t len;
};
extern std::vector<UtLocalCopyCall> g_utLocalCopyCalls;

namespace {
class ScatterRhdRearrangeScratchTest : public ::testing::Test {
protected:
    void SetUp() override { g_utLocalCopyCalls.clear(); }

    OpParam MakeParam(void* outputPtr)
    {
        OpParam param{};
        const std::string tag = "rhd_rearrange_scratch_ut";
        std::copy(tag.begin(), tag.end(), param.algTag);
        param.inputPtr = outputPtr;
        param.outputPtr = outputPtr;
        param.DataDes.count = 48;
        param.DataDes.dataType = HCCL_DATA_TYPE_INT32;
        return param;
    }

    TemplateDataParams MakeParams(void* cclPtr, void* outputPtr)
    {
        TemplateDataParams params{};
        params.count = 48;
        params.sliceSize = 8;
        params.repeatNum = 1;
        params.root = 0;
        params.dataType = HCCL_DATA_TYPE_INT32;
        params.allRankSliceSize.assign(6, 8);
        params.buffInfo.inputPtr = cclPtr;
        params.buffInfo.outputPtr = outputPtr;
        params.buffInfo.hcclBuff.addr = cclPtr;
        params.buffInfo.hcclBuff.size = 1024;
        params.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
        params.buffInfo.outBuffType = BufferType::OUTPUT;
        params.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
        params.buffInfo.hcclBuffBaseOff = 0;
        return params;
    }

    HcclResult RunRearrange(TemplateDataParams& params, bool useExplicitScratch)
    {
        OpParam param = MakeParam(output_.data());
        InsTempScatterRHD tmpl(param, 0, {{0, 1, 2, 3, 4, 5}});
        tmpl.myRank_ = 0;
        tmpl.templateRankSize_ = 6;
        tmpl.processSize_ = params.sliceSize;
        tmpl.count_ = params.count;
        tmpl.dataType_ = param.DataDes.dataType;
        tmpl.root_ = 0;
        if (useExplicitScratch) {
            tmpl.SetRearrangeScratch(scratch_.data(), scratch_.size());
        }
        return tmpl.RearrangeToSigma(param, params, {1});
    }

    std::array<uint8_t, 64> ccl_{};
    std::array<uint8_t, 256> output_{};
    std::array<uint8_t, 8> scratch_{};
};
} // namespace

TEST_F(ScatterRhdRearrangeScratchTest, ExplicitScratchAvoidsOutputTail)
{
    TemplateDataParams params = MakeParams(ccl_.data(), output_.data());
    ASSERT_EQ(RunRearrange(params, true), HCCL_SUCCESS);
    ASSERT_FALSE(g_utLocalCopyCalls.empty());

    const void* outputTail = output_.data() + 184;
    bool scratchWritten = false;
    bool scratchRead = false;
    for (const auto& call : g_utLocalCopyCalls) {
        EXPECT_EQ(call.len, 8U);
        EXPECT_NE(call.src, outputTail);
        EXPECT_NE(call.dst, outputTail);
        scratchWritten = scratchWritten || call.dst == scratch_.data();
        scratchRead = scratchRead || call.src == scratch_.data();
    }
    EXPECT_TRUE(scratchWritten);
    EXPECT_TRUE(scratchRead);
}

TEST_F(ScatterRhdRearrangeScratchTest, FallbackWithoutExplicitScratchUsesOutputTail)
{
    TemplateDataParams params = MakeParams(ccl_.data(), output_.data());
    ASSERT_EQ(RunRearrange(params, false), HCCL_SUCCESS);
    ASSERT_FALSE(g_utLocalCopyCalls.empty());
    EXPECT_EQ(g_utLocalCopyCalls.front().dst, static_cast<void*>(output_.data() + 184));
    EXPECT_EQ(g_utLocalCopyCalls.front().len, 8U);
}

TEST_F(ScatterRhdRearrangeScratchTest, ExplicitScratchSmallerThanSliceIsRejected)
{
    TemplateDataParams params = MakeParams(ccl_.data(), output_.data());
    OpParam param = MakeParam(output_.data());
    InsTempScatterRHD tmpl(param, 0, {{0, 1, 2, 3, 4, 5}});
    tmpl.myRank_ = 0;
    tmpl.templateRankSize_ = 6;
    tmpl.processSize_ = params.sliceSize;
    tmpl.count_ = params.count;
    tmpl.dataType_ = param.DataDes.dataType;
    tmpl.root_ = 0;
    tmpl.SetRearrangeScratch(scratch_.data(), scratch_.size() - 1);

    EXPECT_EQ(tmpl.RearrangeToSigma(param, params, {1}), HCCL_E_PARA);
    EXPECT_TRUE(g_utLocalCopyCalls.empty());
}

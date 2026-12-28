/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// AllReduce Sequence SplitData 布局 UT：覆盖 NHR/Mesh 整除、非整除及 dataCount < rankSize。

#include <gtest/gtest.h>

#include <cstdint>

#include "template_utils.h"

HcclResult ArSequenceSplitDataNhr(u64 dataTypeSize, u64 dataCount, u64 rankSize, ops_hccl::TemplateDataParams& params);
HcclResult ArSequenceSplitDataMesh(u64 dataTypeSize, u64 dataCount, u64 rankSize, ops_hccl::TemplateDataParams& params);

namespace {
using ops_hccl::TemplateDataParams;

void ExpectLayout(
    const TemplateDataParams& params, const std::vector<u64>& expectedSizes, const std::vector<u64>& expectedCounts,
    const std::vector<u64>& expectedDispls)
{
    EXPECT_EQ(params.allRankSliceSize, expectedSizes);
    EXPECT_EQ(params.allRankProcessedDataCount, expectedCounts);
    EXPECT_EQ(params.allRankDispls, expectedDispls);
}

TEST(ArSequenceSplitDataTest, NhrLayoutDivisibleAcrossRanks)
{
    TemplateDataParams params;
    ASSERT_EQ(ArSequenceSplitDataNhr(4, 16, 4, params), HCCL_SUCCESS);
    ExpectLayout(params, {16, 16, 16, 16}, {4, 4, 4, 4}, {0, 16, 32, 48});
}

TEST(ArSequenceSplitDataTest, NhrLayoutTailRankAbsorbsRemainder)
{
    TemplateDataParams params;
    ASSERT_EQ(ArSequenceSplitDataNhr(4, 10, 4, params), HCCL_SUCCESS);
    ExpectLayout(params, {8, 8, 8, 16}, {2, 2, 2, 4}, {0, 8, 16, 24});
}

TEST(ArSequenceSplitDataTest, NhrLayoutDataCountLessThanRankSize)
{
    TemplateDataParams params;
    ASSERT_EQ(ArSequenceSplitDataNhr(4, 3, 8, params), HCCL_SUCCESS);
    ExpectLayout(params, {0, 0, 0, 0, 0, 0, 0, 12}, {0, 0, 0, 0, 0, 0, 0, 3}, {0, 0, 0, 0, 0, 0, 0, 0});
}

TEST(ArSequenceSplitDataTest, MeshLayoutDivisibleAcrossRanks)
{
    TemplateDataParams params;
    ASSERT_EQ(ArSequenceSplitDataMesh(4, 16, 4, params), HCCL_SUCCESS);
    ExpectLayout(params, {16, 16, 16, 16}, {4, 4, 4, 4}, {0, 16, 32, 48});
}

TEST(ArSequenceSplitDataTest, MeshLayoutTailHasZeroLengthSlices)
{
    TemplateDataParams params;
    ASSERT_EQ(ArSequenceSplitDataMesh(4, 10, 8, params), HCCL_SUCCESS);
    ExpectLayout(params, {8, 8, 8, 8, 8, 0, 0, 0}, {2, 2, 2, 2, 2, 0, 0, 0}, {0, 8, 16, 24, 32, 40, 40, 40});
}

TEST(ArSequenceSplitDataTest, MeshLayoutDataCountLessThanRankSize)
{
    TemplateDataParams params;
    ASSERT_EQ(ArSequenceSplitDataMesh(4, 3, 8, params), HCCL_SUCCESS);
    ExpectLayout(params, {4, 4, 4, 0, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0, 0}, {0, 4, 8, 12, 12, 12, 12, 12});
}

TEST(ArSequenceSplitDataTest, ZeroRankSizeReturnsParaError)
{
    TemplateDataParams params;
    EXPECT_EQ(ArSequenceSplitDataNhr(4, 4, 0, params), HCCL_E_PARA);
    EXPECT_EQ(ArSequenceSplitDataMesh(4, 4, 0, params), HCCL_E_PARA);
}
} // namespace

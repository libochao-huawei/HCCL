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

#include <cstdint>

#include "ins_temp_all_reduce_aicpu_reduce_nhr.h"
#include "reduce_aicpu_reduce_nhr.h"
#include "reduce_mesh_1D.h"
#include "reduce_nhr.h"

using ops_hccl::InsTempAllReduceAicpuReduceNHR;
using ops_hccl::ReduceAicpuReduceNHR;
using ops_hccl::ReduceMesh1D;
using ops_hccl::ReduceNHR;

namespace {
constexpr u32 INVALID_ALG_RANK = UINT32_MAX;
} // namespace

TEST(InsTempAllReduceAicpuReduceNHRGetAlgRankTest, FindRankSuccess)
{
    InsTempAllReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{0, 1, 2}};

    ASSERT_EQ(op.GetAlgRank(1, algRank), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(algRank, 1u);
}

TEST(InsTempAllReduceAicpuReduceNHRGetAlgRankTest, MissingRankReturnsInternal)
{
    InsTempAllReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{0, 1, 2}};

    ASSERT_EQ(op.GetAlgRank(3, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(InsTempAllReduceAicpuReduceNHRGetAlgRankTest, EmptySubCommRanksReturnsInternal)
{
    InsTempAllReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {};

    ASSERT_EQ(op.GetAlgRank(0, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(InsTempAllReduceAicpuReduceNHRGetAlgRankTest, EmptyFirstSubCommReturnsInternal)
{
    InsTempAllReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{}};

    ASSERT_EQ(op.GetAlgRank(0, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceAicpuReduceNHRGetAlgRankTest, FindRankSuccess)
{
    ReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{3, 5, 7}};

    ASSERT_EQ(op.GetAlgRank(5, algRank), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(algRank, 1u);
}

TEST(ReduceAicpuReduceNHRGetAlgRankTest, MissingRankReturnsInternal)
{
    ReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{3, 5, 7}};

    ASSERT_EQ(op.GetAlgRank(4, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceAicpuReduceNHRGetAlgRankTest, EmptySubCommRanksReturnsInternal)
{
    ReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {};

    ASSERT_EQ(op.GetAlgRank(3, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceAicpuReduceNHRGetAlgRankTest, EmptyFirstSubCommReturnsInternal)
{
    ReduceAicpuReduceNHR op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{}};

    ASSERT_EQ(op.GetAlgRank(3, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceMesh1DGetAlgRankTest, FindRankSuccess)
{
    ReduceMesh1D op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{8, 9}};

    ASSERT_EQ(op.GetAlgRank(9, algRank), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(algRank, 1u);
}

TEST(ReduceMesh1DGetAlgRankTest, MissingRankReturnsInternal)
{
    ReduceMesh1D op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{8, 9}};

    ASSERT_EQ(op.GetAlgRank(10, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceMesh1DGetAlgRankTest, EmptySubCommRanksReturnsInternal)
{
    ReduceMesh1D op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {};

    ASSERT_EQ(op.GetAlgRank(8, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceMesh1DGetAlgRankTest, EmptyFirstSubCommReturnsInternal)
{
    ReduceMesh1D op;
    u32 algRank = INVALID_ALG_RANK;
    op.subCommRanks_ = {{}};

    ASSERT_EQ(op.GetAlgRank(8, algRank), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(algRank, INVALID_ALG_RANK);
}

TEST(ReduceNHRGetMyAlgRankTest, FindRankSuccess)
{
    ReduceNHR op;
    op.subCommRanks_ = {{20, 21, 22}};
    op.myRank_ = 21;
    op.templateRankSize_ = 3;

    ASSERT_EQ(op.getMyAlgRank(), HcclResult::HCCL_SUCCESS);
    EXPECT_EQ(op.myIdx_, 1u);
}

TEST(ReduceNHRGetMyAlgRankTest, MissingRankReturnsInternal)
{
    ReduceNHR op;
    op.subCommRanks_ = {{20, 21, 22}};
    op.myRank_ = 99;

    ASSERT_EQ(op.getMyAlgRank(), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(op.myIdx_, INVALID_ALG_RANK);
}

TEST(ReduceNHRGetMyAlgRankTest, EmptySubCommRanksReturnsInternal)
{
    ReduceNHR op;
    op.myRank_ = 20;
    op.subCommRanks_ = {};

    ASSERT_EQ(op.getMyAlgRank(), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(op.myIdx_, INVALID_ALG_RANK);
}

TEST(ReduceNHRGetMyAlgRankTest, EmptyFirstSubCommReturnsInternal)
{
    ReduceNHR op;
    op.myRank_ = 20;
    op.subCommRanks_ = {{}};

    ASSERT_EQ(op.getMyAlgRank(), HcclResult::HCCL_E_INTERNAL);
    EXPECT_EQ(op.myIdx_, INVALID_ALG_RANK);
}

// ==================== 全域一致切分通道数下限：资源阶段是否扫描、执行期是否钳制 ====================
// 桩(ut_stub.cc)给 3 个对端各返回 2 条 UB 通道、扫描桩写入 1
namespace ops_hccl {
extern u32 g_utCalcDomainChannelMinCalls; // 定义见 ut_stub.cc
} // namespace ops_hccl

namespace {
using ops_hccl::AlgResourceRequest;
using ops_hccl::BufferType;
using ops_hccl::ChannelInfo;
using ops_hccl::OpParam;
using ops_hccl::TemplateDataParams;
using ops_hccl::TemplateResource;
using ops_hccl::TopoInfoWithNetLayerDetails;

constexpr u32 UT_LOCAL_CHANNEL_MIN = 2;  // 桩给每个对端的通道数，即本地 min
constexpr u32 UT_DOMAIN_CHANNEL_MIN = 1; // 扫描桩写入的全域值

OpParam MakeReduceOpParam()
{
    OpParam param{};
    param.root = 0;
    param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    return param;
}

// 执行期资源：每个对端 2 条通道，线程池为空(线程数检查紧跟在钳制之后，必然返回 HCCL_E_INTERNAL)
TemplateResource MakeReduceTemplateResource()
{
    TemplateResource resource{};
    for (u32 remoteRank = 1; remoteRank <= 3; ++remoteRank) {
        resource.channels[remoteRank] = std::vector<ChannelInfo>(UT_LOCAL_CHANNEL_MIN);
    }
    return resource;
}

TemplateDataParams MakeReduceDataParams()
{
    TemplateDataParams dataParams{};
    dataParams.sliceSize = 1024;
    dataParams.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
    return dataParams;
}
} // namespace

// ReduceNHR、ReduceAicpuReduceNHR 各生成 2 例，每例先后验证两种情况：
//   CalcResScanFollowsSwitch                   开关关闭时不扫描；打开后扫描 1 次，扫描值写入资源请求，
//                                              本地 min、线程数和 notify 数不被钳制(第二次调用换新的请求)
//   KernelRunClampsOnlyWhenDomainMinDelivered  未下发全域值时保持本地 min；下发 1 后钳制，线程数随之减少
#define REDUCE_NHR_DOMAIN_CHANNEL_MIN_TESTS(TestSuite, Template)                                         \
    TEST(TestSuite, CalcResScanFollowsSwitch)                                                            \
    {                                                                                                    \
        Template op(MakeReduceOpParam(), 0, {{0, 1, 2, 3}});                                             \
        TopoInfoWithNetLayerDetails topoInfo{};                                                          \
        AlgResourceRequest request{};                                                                    \
        ops_hccl::g_utCalcDomainChannelMinCalls = 0;                                                     \
                                                                                                         \
        ASSERT_EQ(op.CalcRes(nullptr, MakeReduceOpParam(), &topoInfo, request), HCCL_SUCCESS);           \
        EXPECT_EQ(ops_hccl::g_utCalcDomainChannelMinCalls, 0u);                                          \
        EXPECT_EQ(request.nhrDomainChannelMin, INVALID_UINT);                                            \
        op.SetCalcDomainChannelMin(true);                                                                \
        request = AlgResourceRequest{};                                                                  \
        ASSERT_EQ(op.CalcRes(nullptr, MakeReduceOpParam(), &topoInfo, request), HCCL_SUCCESS);           \
        EXPECT_EQ(ops_hccl::g_utCalcDomainChannelMinCalls, 1u);                                          \
        EXPECT_EQ(request.nhrDomainChannelMin, UT_DOMAIN_CHANNEL_MIN);                                   \
        EXPECT_EQ(op.channelsPerRank_, UT_LOCAL_CHANNEL_MIN);                                            \
        EXPECT_EQ(request.slaveThreadNum, UT_LOCAL_CHANNEL_MIN - 1);                                     \
        EXPECT_EQ(request.notifyNumPerThread.size(), UT_LOCAL_CHANNEL_MIN - 1);                          \
    }                                                                                                    \
                                                                                                         \
    TEST(TestSuite, KernelRunClampsOnlyWhenDomainMinDelivered)                                           \
    {                                                                                                    \
        Template op(MakeReduceOpParam(), 0, {{0, 1, 2, 3}});                                             \
        TemplateResource resource = MakeReduceTemplateResource();                                        \
                                                                                                         \
        EXPECT_EQ(op.KernelRun(MakeReduceOpParam(), MakeReduceDataParams(), resource), HCCL_E_INTERNAL); \
        EXPECT_EQ(op.channelsPerRank_, UT_LOCAL_CHANNEL_MIN);                                            \
        op.SetDomainChannelMin(UT_DOMAIN_CHANNEL_MIN);                                                   \
        EXPECT_EQ(op.KernelRun(MakeReduceOpParam(), MakeReduceDataParams(), resource), HCCL_E_INTERNAL); \
        EXPECT_EQ(op.channelsPerRank_, UT_DOMAIN_CHANNEL_MIN);                                           \
        EXPECT_EQ(op.GetThreadNum(), UT_DOMAIN_CHANNEL_MIN);                                             \
    }

REDUCE_NHR_DOMAIN_CHANNEL_MIN_TESTS(ReduceNhrDomainChannelMinTest, ReduceNHR)
REDUCE_NHR_DOMAIN_CHANNEL_MIN_TESTS(ReduceAicpuReduceNhrDomainChannelMinTest, ReduceAicpuReduceNHR)

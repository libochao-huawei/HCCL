/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * CCU 协商降级策略层（ccu_fallback）UT：
 * 1. 资源协商（CheckCcuResNegotiation）：协商基础设施失败保持重构前语义，原错误码上抛
 *    （不折叠为 HCCL_E_UNAVAIL，避免把 E_PARA/E_RUNTIME 等确定性错误伪装成可回退）；
 *    仅"存在资源不足的 rank"返回 HCCL_E_UNAVAIL；send/recv/batch 跳过；
 * 2. 参数检视协商降级（CheckCcuParamAndFallback）：协商基础设施失败原错误码上抛（不降级）；
 *    协商原语静默假成功（载荷 magic 校验失败）降级 AICPU_TS，禁止垃圾参数被当合法协商结果；
 *    CCU only 模式保持拒绝语义（HCCL_E_NOT_SUPPORT 不静默降级）；
 * 3. 既有路径回归：全域一致不回退、存在低配 rank 回退、缓存命中跳过协商/直接应用回退结果、
 *    非 ccu 模式/单 rank/send/recv/SelectAlg_ tag 跳过；
 * 4. 回退缓存条目数据量指纹：数据量不进 key（key 只含 algName+config，rank 间一致），
 *    命中"曾回退"分支时指纹一致直接复用、不一致跳过协商按当次数据量重选并覆写条目；
 *    变长算子无全域一致数据量，恒复用。
 */
#include <gtest/gtest.h>
#include <initializer_list>
#include <string>
#include <utility>

#include "ccu_fallback.h"
#include "op_common.h"
#include "dlhcomm_function.h"
#include "ut_ccu_stub.h"

using ops_hccl::CheckCcuParamAndFallback;
using ops_hccl::CheckCcuResNegotiation;
using ops_hccl::FallbackCtxData;
using ops_hccl::OpExecuteConfig;
using ops_hccl::OpParam;
using ut::g_ccuStub;
using ut::g_negStub;

namespace {
HcclComm FakeComm(uintptr_t id) { return reinterpret_cast<HcclComm>(id); }

// 构造被测参数：默认 ALLREDUCE + CCU_MS + 多 rank 通信域（rankSize/模式由桩配置控制）
OpParam MakeParam(
    HcclCMDType opType = HcclCMDType::HCCL_CMD_ALLREDUCE, OpExecuteConfig cfg = OpExecuteConfig::CCU_MS,
    const char* tag = "ut_tag")
{
    OpParam param{};
    (void)strcpy_s(param.tag, sizeof(param.tag), tag);
    (void)strcpy_s(param.commName, sizeof(param.commName), "ut_comm");
    param.opType = opType;
    param.opExecuteConfig = cfg;
    param.DataDes.count = 1024;
    return param;
}

// 参数检视协商调用包装：topoInfo 由 ReSelector 桩消费，被测函数与桩均不解引用，空指针即可
HcclResult CallParamCheck(HcclComm comm, OpParam& param, std::string& algName)
{
    std::unique_ptr<ops_hccl::TopoInfoWithNetLayerDetails> topoInfo;
    return CheckCcuParamAndFallback(comm, param, topoInfo, algName);
}

// 参数协商缓存 key：algName + "_" + 调用时 opExecuteConfig + "_ccuParamCache"（与被测逻辑
// 锁定；数据量不进 key，由缓存条目内的数据量指纹承担数据量敏感性）
std::string CacheKey(const std::string& algName, OpExecuteConfig cfg)
{
    return algName + "_" + std::to_string(static_cast<uint32_t>(cfg)) + ut::CCU_PARAM_CACHE_SUFFIX;
}
} // namespace

class CcuFallbackTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ut::CcuStubReset();
        // 默认 ccu 模式：IsCommExpansionModeCcu 经单例 dlHcclConfigGetInfo 查询展开模式（桩注入）
        ops_hccl::DlHcommFunction::GetInstance().dlHcclConfigGetInfo
            = [](HcclComm comm, HcclConfigType type, uint32_t len, void* info) -> HcclResult {
            (void)comm;
            (void)type;
            if (info == nullptr || len < sizeof(HcclOpExpansionMode)) {
                return HCCL_E_PARA;
            }
            *static_cast<HcclOpExpansionMode*>(info) = static_cast<HcclOpExpansionMode>(g_ccuStub.expansionMode);
            return HCCL_SUCCESS;
        };
    }
};

/* ==================== 资源协商：CheckCcuResNegotiation ==================== */

TEST_F(CcuFallbackTest, ResNegotiationInfraFailureReturnsOriginalError)
{
    // 协商基础设施失败保持重构前语义：原错误码上抛，不折叠为"全域资源不足"
    HcclComm comm = FakeComm(0x2001);
    OpParam param = MakeParam();
    for (HcclResult expect : {HCCL_E_PARA, HCCL_E_RUNTIME, HCCL_E_MEMORY, HCCL_E_INTERNAL}) {
        g_negStub.reduceMinRet = expect;
        ASSERT_EQ(CheckCcuResNegotiation(comm, param, true), expect);
    }
    EXPECT_EQ(g_negStub.reduceMinCnt, 4);
}

TEST_F(CcuFallbackTest, ResNegotiationAllRanksCapableSuccess)
{
    // 全域资源充足：返回 SUCCESS，本端资源可用性透传给协商原语
    HcclComm comm = FakeComm(0x2002);
    OpParam param = MakeParam();

    ASSERT_EQ(CheckCcuResNegotiation(comm, param, true), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.reduceMinCnt, 1);
    EXPECT_TRUE(g_negStub.lastLocalCapability);
}

TEST_F(CcuFallbackTest, ResNegotiationSomeRankInsufficientUnavail)
{
    // 协商成功但存在资源不足的 rank：返回 HCCL_E_UNAVAIL 供上层回退（基础设施失败已改为原码上抛）
    HcclComm comm = FakeComm(0x2003);
    OpParam param = MakeParam();
    g_negStub.allRanksCapable = false;

    ASSERT_EQ(CheckCcuResNegotiation(comm, param, true), HCCL_E_UNAVAIL);
}

TEST_F(CcuFallbackTest, ResNegotiationSendRecvSkip)
{
    // send/recv/batch_send_recv：不跨 rank 协商直接返回 SUCCESS
    HcclComm comm = FakeComm(0x2004);
    ASSERT_EQ(CheckCcuResNegotiation(comm, MakeParam(HcclCMDType::HCCL_CMD_SEND), true), HCCL_SUCCESS);
    ASSERT_EQ(CheckCcuResNegotiation(comm, MakeParam(HcclCMDType::HCCL_CMD_RECEIVE), true), HCCL_SUCCESS);
    ASSERT_EQ(CheckCcuResNegotiation(comm, MakeParam(HcclCMDType::HCCL_CMD_BATCH_SEND_RECV), true), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.reduceMinCnt, 0);
}

/* ==================== 参数检视协商降级：CheckCcuParamAndFallback ==================== */

TEST_F(CcuFallbackTest, ParamNegotiationInfraFailureReturnsOriginalError)
{
    // 协商基础设施失败保持重构前语义：原错误码上抛，不降级、不 ReSelector、不写缓存
    HcclComm comm = FakeComm(0x3001);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    g_negStub.gatherRet = HCCL_E_INTERNAL;

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_E_INTERNAL);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 0);
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::CCU_MS));
    EXPECT_FALSE(ut::CcuStubHasCtx(comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS)));
}

TEST_F(CcuFallbackTest, ParamNegotiationInfraFailureCcuOnlyReturnsOriginalError)
{
    // CCU only 模式下协商基础设施失败同样原码上抛（不再转换为 NOT_SUPPORT），且不写缓存
    HcclComm comm = FakeComm(0x3002);
    OpParam param = MakeParam();
    param.commOpExpansionMode = static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_MS_ONLY);
    std::string algName = "ut_alg";
    g_negStub.gatherRet = HCCL_E_INTERNAL;

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_E_INTERNAL);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 0);
    EXPECT_FALSE(ut::CcuStubHasCtx(comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS)));
}

TEST_F(CcuFallbackTest, ParamNegotiationConsistentNoFallback)
{
    // 全域配置一致：不回退，缓存最终 algName 与配置供后续算子跳过协商
    HcclComm comm = FakeComm(0x3003);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    ut::NegCAddGatherOverride(
        g_negStub, offsetof(ut::CheckParamInfoAbi, opExecuteConfig),
        static_cast<uint32_t>(OpExecuteConfig::CCU_MS)); // 全域 CCU_MS

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 0);
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::CCU_MS));
    FallbackCtxData cache{};
    EXPECT_TRUE(ut::CcuStubGetCtx(comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS), cache));
    EXPECT_EQ(static_cast<uint32_t>(cache.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::CCU_MS));
    EXPECT_STREQ(cache.algName, "ut_alg");
}

TEST_F(CcuFallbackTest, ParamNegotiationLowestRankConfigFallsBack)
{
    // 存在低配 rank（配置不一致）：取全域最低配置回退；ReSelector 由本路径与 magic 校验降级共用
    // （基础设施失败已改为原码上抛，不走降级）
    HcclComm comm = FakeComm(0x3004);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    ut::NegCAddGatherOverride(
        g_negStub, offsetof(ut::CheckParamInfoAbi, opExecuteConfig),
        static_cast<uint32_t>(OpExecuteConfig::AICPU_TS)); // 其余 rank 为 AICPU_TS

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 1);
    EXPECT_EQ(static_cast<uint32_t>(g_ccuStub.lastReSelectorConfig), static_cast<uint32_t>(OpExecuteConfig::AICPU_TS));
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::AICPU_TS));
}

TEST_F(CcuFallbackTest, ParamNegotiationConfigMismatchCcuOnlyRejects)
{
    // CCU only 模式下配置不一致：保持拒绝语义返回 HCCL_E_NOT_SUPPORT，不降级、不 ReSelector、不写缓存
    HcclComm comm = FakeComm(0x3006);
    OpParam param = MakeParam();
    param.commOpExpansionMode = static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_MS_ONLY);
    std::string algName = "ut_alg";
    ut::NegCAddGatherOverride(
        g_negStub, offsetof(ut::CheckParamInfoAbi, opExecuteConfig),
        static_cast<uint32_t>(OpExecuteConfig::AICPU_TS)); // 其余 rank 为 AICPU_TS

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_E_NOT_SUPPORT);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 0);
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::CCU_MS));
    EXPECT_FALSE(ut::CcuStubHasCtx(comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS)));
}

TEST_F(CcuFallbackTest, ParamNegotiationSilentFakeSuccessFallsBackToAicpu)
{
    // 协商原语静默假成功（设备侧任务失败但 host 全链路返回 SUCCESS，收包为协商前清零的
    // 全 0 垃圾）：magic 校验拦截垃圾载荷后降级 AICPU_TS 并写缓存（唯一降级路径，基础设施
    // 失败已改为原码上抛不降级），禁止垃圾 opExecuteConfig 被当合法协商结果（变长算子误
    // 回退 / CCU only 模式误拒绝）
    HcclComm comm = FakeComm(0x3005);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    ut::NegCAddGatherOverride(
        g_negStub, offsetof(ut::CheckParamInfoAbi, opExecuteConfig),
        static_cast<uint32_t>(OpExecuteConfig::CCU_MS));                              // 垃圾载荷伪装全域一致
    ut::NegCAddGatherOverride(g_negStub, offsetof(ut::CheckParamInfoAbi, magic), 0u); // 全 0，magic 必不符

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 1);
    EXPECT_EQ(static_cast<uint32_t>(g_ccuStub.lastReSelectorConfig), static_cast<uint32_t>(OpExecuteConfig::AICPU_TS));
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::AICPU_TS));
    FallbackCtxData cache{};
    EXPECT_TRUE(ut::CcuStubGetCtx(comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS), cache));
    EXPECT_EQ(static_cast<uint32_t>(cache.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::AICPU_TS));
    EXPECT_STREQ(cache.algName, "ut_alg_fallback");
}

/* ==================== 跳过/缓存路径回归 ==================== */

TEST_F(CcuFallbackTest, ParamSkipSendRecv)
{
    HcclComm comm = FakeComm(0x4001);
    std::string algName = "ut_alg";
    OpParam sendParam = MakeParam(HcclCMDType::HCCL_CMD_SEND);
    OpParam recvParam = MakeParam(HcclCMDType::HCCL_CMD_RECEIVE);
    OpParam batchParam = MakeParam(HcclCMDType::HCCL_CMD_BATCH_SEND_RECV);
    ASSERT_EQ(CallParamCheck(comm, sendParam, algName), HCCL_SUCCESS);
    ASSERT_EQ(CallParamCheck(comm, recvParam, algName), HCCL_SUCCESS);
    ASSERT_EQ(CallParamCheck(comm, batchParam, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(CcuFallbackTest, ParamSkipSelectAlgTag)
{
    // aiv sk selector 内部校验调用（SelectAlg_ 前缀 tag）：跳过跨 rank 协商
    HcclComm comm = FakeComm(0x4002);
    OpParam param = MakeParam(HcclCMDType::HCCL_CMD_ALLREDUCE, OpExecuteConfig::CCU_MS, "SelectAlg_xx");
    std::string algName = "ut_alg";

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(CcuFallbackTest, ParamSkipNonCcuMode)
{
    // 非 ccu 展开模式：0 = HCCL_OP_EXPANSION_MODE_AI_CPU（枚举形态随 CANN 版本不同，参照
    // hccl_host_comm_dl.h 惯例统一按数值引用）
    HcclComm comm = FakeComm(0x4003);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    g_ccuStub.expansionMode = 0;

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(CcuFallbackTest, ParamSkipSingleRank)
{
    // 单 rank 通信域：无跨 rank 协商必要
    HcclComm comm = FakeComm(0x4004);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    g_ccuStub.rankSize = 1;

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(CcuFallbackTest, ParamCacheHitApplyCachedFallback)
{
    // 此前该 key 已回退过（协商失败/不一致）且数据量一致：缓存命中后同 key 后续算子直接
    // 应用降级结果，不再发起协商，SetCommEngine/SetOpParamAlgTag 按既有回退路径设置引擎与
    // 算法 tag（条目指纹与当次参数一致，走复用分支）
    HcclComm comm = FakeComm(0x4005);
    OpParam param = MakeParam(); // count=1024, dataType=RESERVED
    std::string algName = "ut_alg";
    ASSERT_EQ(
        ut::CcuStubPresetCtx(
            comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS), "ut_alg_aicpu", OpExecuteConfig::AICPU_TS, 1024,
            static_cast<uint32_t>(HcclDataType::HCCL_DATA_TYPE_RESERVED)),
        HCCL_SUCCESS);

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::AICPU_TS));
    EXPECT_EQ(algName, "ut_alg_aicpu");
    EXPECT_EQ(g_ccuStub.setCommEngineCnt, 1);
    EXPECT_EQ(g_ccuStub.setAlgTagCnt, 1);
}

TEST_F(CcuFallbackTest, ParamCacheHitNoFallbackNeeded)
{
    // 缓存命中且配置一致（此前协商全域一致）：直接返回 SUCCESS，不重复协商也不改配置
    HcclComm comm = FakeComm(0x4006);
    OpParam param = MakeParam();
    std::string algName = "ut_alg";
    ASSERT_EQ(
        ut::CcuStubPresetCtx(
            comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS), "ut_alg", OpExecuteConfig::CCU_MS, 1024,
            static_cast<uint32_t>(HcclDataType::HCCL_DATA_TYPE_RESERVED)),
        HCCL_SUCCESS);

    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(OpExecuteConfig::CCU_MS));
    EXPECT_EQ(algName, "ut_alg");
    EXPECT_EQ(g_ccuStub.setCommEngineCnt, 0);
}

/* ==================== 回退缓存条目数据量指纹（count/dataType） ==================== */

TEST_F(CcuFallbackTest, DataFingerprintExtraction)
{
    // 指纹提取口径锁定：非变长算子取 DataDes.count/dataType；变长算子（A2AV/VC、AGV、
    // RSV、HALF_A2AV、batch）各 rank 数据量互不相同且 DataDes 联合体被指针字段覆盖，
    // 无指纹（返回 false，条目恒视为可复用）；AllToAll 的 DataDes 联合体被
    // all2AllVDataDes 覆盖，实际数据量取 sendCounts[0]（各 rank 一致，与 alltoall
    // selector 的数据量口径一致），sendCounts 为空时按 0 处理
    OpParam param = MakeParam();
    param.DataDes.count = 1024;
    param.DataDes.dataType = HcclDataType::HCCL_DATA_TYPE_FP32;
    u64 count = 0;
    uint32_t dataType = 0;
    EXPECT_TRUE(ops_hccl::GetCcuFallbackDataFingerprint(param, count, dataType));
    EXPECT_EQ(count, 1024U);
    EXPECT_EQ(dataType, 4U); // HCCL_DATA_TYPE_FP32

    EXPECT_FALSE(ops_hccl::GetCcuFallbackDataFingerprint(MakeParam(HcclCMDType::HCCL_CMD_ALLTOALLV), count, dataType));
    EXPECT_FALSE(
        ops_hccl::GetCcuFallbackDataFingerprint(MakeParam(HcclCMDType::HCCL_CMD_ALLGATHER_V), count, dataType));
    EXPECT_FALSE(
        ops_hccl::GetCcuFallbackDataFingerprint(MakeParam(HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V), count, dataType));

    OpParam a2aParam = MakeParam(HcclCMDType::HCCL_CMD_ALLTOALL);
    u64 sendCounts[1] = {4096};
    a2aParam.all2AllVDataDes.sendCounts = sendCounts;
    a2aParam.all2AllVDataDes.sendType = HcclDataType::HCCL_DATA_TYPE_FP32;
    EXPECT_TRUE(ops_hccl::GetCcuFallbackDataFingerprint(a2aParam, count, dataType));
    EXPECT_EQ(count, 4096U);
    a2aParam.all2AllVDataDes.sendCounts = nullptr; // 空指针按 0 处理，与 CalcCostTableDataSize 同口径
    EXPECT_TRUE(ops_hccl::GetCcuFallbackDataFingerprint(a2aParam, count, dataType));
    EXPECT_EQ(count, 0U);
}

TEST_F(CcuFallbackTest, ParamCacheHitFingerprintChangedReselectsWithoutRenegotiation)
{
    // 协商缓存"曾回退"命中 + 数据量变化：跳过协商（决策复用，不增加协商次数），按当次
    // 数据量重选回退算法并覆写缓存条目——防止不同数据量复用首次回退算法（选错算法）
    HcclComm comm = FakeComm(0x4007);
    OpParam param = MakeParam();
    param.DataDes.count = 1024;
    std::string algName = "ut_alg";
    ASSERT_EQ(
        ut::CcuStubPresetCtx(
            comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS), "ut_alg_aicpu", OpExecuteConfig::AICPU_TS, 1024,
            static_cast<uint32_t>(HcclDataType::HCCL_DATA_TYPE_RESERVED)),
        HCCL_SUCCESS);

    param.DataDes.count = 2048; // 数据量变化：不重新协商，走重选分支
    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);     // 协商被跳过（决策复用）
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 1); // 按当次数据量重选
    EXPECT_EQ(
        static_cast<uint32_t>(g_ccuStub.lastReSelectorConfig),
        static_cast<uint32_t>(OpExecuteConfig::AICPU_TS)); // 复用缓存的回退配置
    FallbackCtxData cache{};
    EXPECT_TRUE(ut::CcuStubGetCtx(comm, CacheKey("ut_alg", OpExecuteConfig::CCU_MS), cache));
    EXPECT_EQ(cache.count, 2048U); // 条目按当次数据量覆写
    EXPECT_EQ(cache.dataType, static_cast<uint32_t>(HcclDataType::HCCL_DATA_TYPE_RESERVED));
    EXPECT_STREQ(cache.algName, "ut_alg_fallback"); // ReSelector 桩重选结果（当次 algName+后缀）

    param.DataDes.count = 2048; // 数据量与条目一致：直接复用缓存结果，不再重选
    // 复位引擎配置与 algName：真实路径每次算子入口重新构造 param（config 来自 comm 展开
    // 模式、algName 来自初始选路），而本用例的两者均被上一次调用的 ReSelector 桩改写
    param.opExecuteConfig = OpExecuteConfig::CCU_MS;
    algName = "ut_alg";
    ASSERT_EQ(CallParamCheck(comm, param, algName), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(g_ccuStub.reSelectorCnt, 1);
    EXPECT_EQ(algName, "ut_alg_fallback");
}

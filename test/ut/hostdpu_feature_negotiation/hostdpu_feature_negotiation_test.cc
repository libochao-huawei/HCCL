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
 * hostDPU 底层特性协商功能 UT（Part2，与公共协商模块UT解耦）：
 * 1. 门控：非hostDPU组网 / 非950及后续代际设备 / 协商子通信域（防递归），任一命中即跳过；
 *    P2P算子不做全域协商，改走本端能力快路径（LOCAL_ONLY快照）；
 *    图模式捕获态不跳过协商、仅跳过终态缓存写入（集合成员恒定防分叉挂死）
 * 2. per-comm特性位图缓存：命中还原（NEGOTIATED条目回填位图并与有效位掩码相与；LOCAL_ONLY仅P2P可消费，
 *    集合算子视作未协商并重入协商覆盖；NEGOTIATION_DEGRADED/非法状态一律按不支持）
 * 3. 首次协商：逐有效bit本端查询→单次AllGather收集各rank本端位图后本地逐bit与→写终态缓存；
 *    有效位掩码控制本端查询与结果掩码（无效位不查询、结果恒0），协商集合固定单次、与掩码无关
 *    （防各rank掩码popcount不同导致集合成员分叉挂死）；
 *    协商失败降级不上抛；缓存写失败/并发竞争同名已存在不阻断；
 *    写前二次Get并发收敛：并发拒绝假失败采纳并发者已写入的成功终态，迟到成功覆盖假失败终态
 * 4. dlsym特性查询层：空指针校验 / 符号缺失降级 / write-reduce符号缺失清零inline reduce位 / 查询失败降级 /
 *    逐bit透传汇总为bitmap（bit序号=HcommEndpointFeatureType枚举值）/ 仅查询queryBits内的位
 * 5. 图编译期stream语义回归看护：nullptr（离线选路无runtime stream）按非捕获处理正常写缓存，
 *    且不得穿透到ACL捕获查询（ACL桩captureQueryCnt锚点，防线回退即变红）；
 *    IsStreamInCaptureMode真实实现直连覆盖（nullptr早退分支+非空经ACL查询）；
 *    OpParam::stream默认nullptr（NSDMI）——防"未初始化脏值传入aclmdlRICaptureGetInfo"缺陷回归
 */
#include <gtest/gtest.h>
#include <cstring>
#include <new>
#include <vector>
#include "alg_param.h"
#include "hostdpu_feature_negotiation.h"
#include "hcomm_primitives_dl.h"
#include "stream_capture.h"
#include "ut_hostdpu_stub.h"

using namespace ops_hccl;
using ut::g_featureStub;
using ut::g_negStub;

namespace {
HcclComm FakeComm(uintptr_t id) { return reinterpret_cast<HcclComm>(id); }

// 构造被测 topoInfo：默认 hostDPU组网 + 950 + 已落存host侧代表端点
void SetupTopo(
    TopoInfoWithNetLayerDetails& topo, bool hostDpuOnly = true, HcclDevType devType = HcclDevType::DEV_TYPE_950)
{
    topo = TopoInfoWithNetLayerDetails{};
    topo.hostDpuOnly = hostDpuOnly;
    topo.deviceType = devType;
    topo.userRankSize = 2; // 协商AllGather接收缓冲按rankSize分配，桩按收发尺寸推导槽位数
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    topo.hostDpuEndpoint = ep;
}

// 协商AllGather载荷（u32本端特性位图）的字节表示，用于断言本端载荷透传
std::vector<uint8_t> U32PayloadBytes(uint32_t value)
{
    const auto* p = reinterpret_cast<const uint8_t*>(&value);
    return std::vector<uint8_t>(p, p + sizeof(uint32_t));
}
} // namespace

class HostDpuFeatureNegotiationTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        ut::FeatureStubReset();
        InitDl(); // 默认两个必需符号可用（能力查询 + write-reduce传输）
    }
    // 按当前 dlsymSymbols 集合重放符号探测（控制 INIT_SUPPORT_FLAG 真实流程）
    static void InitDl() { HcommPrimitivesDlInit(reinterpret_cast<void*>(0x1)); }
};

/* ---------------- 门控：三者任一不满足即跳过（不查询/不协商/不建缓存） ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, SkipWhenNotHostDpuOnly)
{
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo, false); // 非 hostDPU 组网
    HcclComm comm = FakeComm(0x1001);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 0);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

/* ---------------- 逃生通道：dpu_negotiation=off 关闭协商（集合/P2P统一），特性位恒0 ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, SkipCollectiveWhenDpuNegotiationOff)
{
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo, true); // hostDPU组网 + A5(950)，其余门控均满足
    HcclComm comm = FakeComm(0x1009);
    g_featureStub.dpuNegotiationEnable = false;
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 0);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, SkipP2PWhenDpuNegotiationOff)
{
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo, true);
    HcclComm comm = FakeComm(0x100a);
    g_featureStub.dpuNegotiationEnable = false;
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_SEND, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 0);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, SkipWhenNotDev950)
{
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo, true, HcclDevType::DEV_TYPE_910B); // hostDPU组网但非A5(950)及后续代际
    HcclComm comm = FakeComm(0x1002);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, GatePassOnDev960)
{
    // 后续代际（A6/960）同样放行：进入本端查询+全域协商
    HcclComm comm = FakeComm(0x1004);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo, true, HcclDevType::DEV_TYPE_960);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
}

TEST_F(HostDpuFeatureNegotiationTest, SkipWhenNegotiationComm)
{
    // 防递归主防线：协商子通信域上的算子（协商AllReduce重入Selector）不得再次进入协商
    g_negStub.isNegotiationComm = true;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    HcclComm comm = FakeComm(0x1003);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, SkipWhenUbxAsymmetricTopo)
{
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_BIT_NDA;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    topo.isUBX = true;
    topo.level0Symmetric = false;
    HcclComm comm = FakeComm(0x1011);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_BIT_NDA);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));

    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topoP2p;
    SetupTopo(topoP2p);
    topoP2p.isUBX = true;
    topoP2p.level0Symmetric = false;
    HcclComm comm2 = FakeComm(0x1012);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm2, HcclCMDType::HCCL_CMD_SEND, nullptr, &topoP2p), HCCL_SUCCESS);
    EXPECT_EQ(topoP2p.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 8);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm2, ut::HOSTDPU_FEATURE_CAP_TAG));

    g_featureStub.streamInCapture = true;
    TopoInfoWithNetLayerDetails topoCap;
    SetupTopo(topoCap);
    topoCap.isUBX = true;
    topoCap.level0Symmetric = false;
    HcclComm comm3 = FakeComm(0x1014);
    ASSERT_EQ(
        NegotiateHostDpuFeatures(
            comm3, HcclCMDType::HCCL_CMD_ALLREDUCE, reinterpret_cast<aclrtStream>(0x1234), &topoCap),
        HCCL_SUCCESS);
    EXPECT_EQ(topoCap.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 12);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm3, ut::HOSTDPU_FEATURE_CAP_TAG));
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    g_featureStub.streamInCapture = false;
}

TEST_F(HostDpuFeatureNegotiationTest, SkipWhenUbxAsymmetricLevel1Topo)
{
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    topo.isUBX = true;
    topo.level0Symmetric = true;
    topo.level1Symmetric = false;
    topo.topoLevelNums = 2;
    HcclComm comm = FakeComm(0x1013);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, NegotiateWhenUbxSymmetricOrNotUbx)
{
    HcclComm comm = FakeComm(0x1014);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topoUbx;
    SetupTopo(topoUbx);
    topoUbx.isUBX = true;
    topoUbx.level0Symmetric = true;
    topoUbx.topoLevelNums = 1;
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topoUbx), HCCL_SUCCESS);
    EXPECT_EQ(topoUbx.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_EQ(g_negStub.gatherCnt, 1);

    HcclComm comm2 = FakeComm(0x1015);
    TopoInfoWithNetLayerDetails topoAsym;
    SetupTopo(topoAsym);
    topoAsym.isUBX = false;
    topoAsym.level0Symmetric = false;
    ASSERT_EQ(NegotiateHostDpuFeatures(comm2, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topoAsym), HCCL_SUCCESS);
    EXPECT_EQ(topoAsym.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_negStub.gatherCnt, 2);
}

TEST_F(HostDpuFeatureNegotiationTest, NegotiateWhenUbxMultiLevelSymmetricTopo)
{
    HcclComm comm = FakeComm(0x1016);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    topo.isUBX = true;
    topo.level0Symmetric = true;
    topo.level1Symmetric = true;
    topo.topoLevelNums = 2;
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_TRUE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, P2pLocalOnlyFastPath)
{
    // P2P算子（SEND/RECEIVE/BATCH_SEND_RECV）不参与全rank集合协商：P2P语义仅要求配对rank调用，
    // 仅参与方进入协商会让全域集合通信等待永不到达的对端（挂死）。P2P是NDA算法消费方，缓存miss时
    // 走本端能力快路径：查询本端per-endpoint特性并写 LOCAL_ONLY 快照，不做跨rank交换
    for (HcclCMDType opType :
         {HcclCMDType::HCCL_CMD_SEND, HcclCMDType::HCCL_CMD_RECEIVE, HcclCMDType::HCCL_CMD_BATCH_SEND_RECV}) {
        HcclComm comm = FakeComm(0x1005);
        TopoInfoWithNetLayerDetails topo;
        SetupTopo(topo);
        ASSERT_EQ(NegotiateHostDpuFeatures(comm, opType, nullptr, &topo), HCCL_SUCCESS);
        EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS); // 本端真实能力可用
        EXPECT_EQ(g_featureStub.checkFeatureCnt, 4); // 逐有效bit本端查询（4个有效bit，后续迭代快照命中不重复查询）
        EXPECT_EQ(g_negStub.gatherCnt, 0); // 不做全域协商
        EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_LOCAL_ONLY);
        EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), HOSTDPU_FEATURE_ALL_BITS);
    }
}

TEST_F(HostDpuFeatureNegotiationTest, P2pLocalOnlyCacheHitAndCollectiveRenegotiate)
{
    // 1) 首个P2P算子写 LOCAL_ONLY 快照；2) 后续P2P命中快照零开销；
    // 3) 集合算子命中 LOCAL_ONLY 视为未协商，重入全域协商并覆盖为 NEGOTIATED
    HcclComm comm = FakeComm(0x1010);
    const u32 localBits = HOSTDPU_FEATURE_BIT_NDA | HOSTDPU_FEATURE_BIT_NDA_INLINEREDUCE;
    g_featureStub.localFeatureBits = localBits;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_SEND, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, localBits);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4); // 逐有效bit本端查询（validBits=4个bit，与localBits无关）
    EXPECT_EQ(g_negStub.gatherCnt, 0);

    TopoInfoWithNetLayerDetails topoHit;
    SetupTopo(topoHit);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_RECEIVE, nullptr, &topoHit), HCCL_SUCCESS);
    EXPECT_EQ(topoHit.allDpuSupportFeatures, localBits);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4); // 快照命中不重复查询
    EXPECT_EQ(g_negStub.gatherCnt, 0);

    TopoInfoWithNetLayerDetails topoCollective;
    SetupTopo(topoCollective);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topoCollective), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 1);           // 集合算子重新协商
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 8); // 重协商重新逐bit查询4次（缓存命中跳过的P2P首次已查4次）
    EXPECT_EQ(topoCollective.allDpuSupportFeatures, localBits);
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
}

TEST_F(HostDpuFeatureNegotiationTest, CaptureModeSkipsCacheWriteOnly)
{
    // 图模式捕获态：协商照常参与（capture是per-rank本地状态，若跳过协商会使全域集合通信成员
    // 分叉导致对端挂死），但不写终态缓存（录制期并发拒绝假失败不固化为NEGOTIATION_DEGRADED终态）。
    // 须传非空stream：nullptr会被SUT调用点短路（图编译期语义），捕获判定到不了ACL桩，用例会退化
    // （ACL桩不看stream取值，仅返回streamInCapture开关）
    g_featureStub.streamInCapture = true;
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    HcclComm comm = FakeComm(0x1006);
    ASSERT_EQ(
        NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, reinterpret_cast<aclrtStream>(0x1234), &topo),
        HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS); // 协商结果正常设置到能力位
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);                     // 本端查询照常执行
    EXPECT_EQ(g_negStub.gatherCnt, 1);                               // 全域协商照常执行
    EXPECT_EQ(g_featureStub.captureQueryCnt, 1); // 捕获判定确实经桩（非空stream未被短路）
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG)); // 不写终态缓存
    g_featureStub.streamInCapture = false;

    // 捕获态下的缓存命中路径：预置SUPPORTED仍正常还原，零新增查询与协商
    // （计数器用例内累积，保持第一段的值即为命中路径零新增）
    ASSERT_EQ(
        ut::FeatureStubPresetCap(comm, ut::CAP_NEGOTIATED, HOSTDPU_FEATURE_ALL_BITS, ut::CAP_CACHE_ENTRY_SIZE),
        HCCL_SUCCESS);
    g_featureStub.streamInCapture = true;
    TopoInfoWithNetLayerDetails topo2;
    SetupTopo(topo2);
    ASSERT_EQ(
        NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, reinterpret_cast<aclrtStream>(0x1234), &topo2),
        HCCL_SUCCESS);
    EXPECT_EQ(topo2.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_featureStub.captureQueryCnt, 1); // 缓存命中在捕获判定前返回，不新增捕获查询
    g_featureStub.streamInCapture = false;
}

TEST_F(HostDpuFeatureNegotiationTest, NegotiateUserRankSizeMismatchDegradesToZero)
{
    // topo 侧 userRankSize(4) 大于 comm 实际 rankSize(2) 的参数/拓扑错误场景：AllGather 仅回填实际
    // rank 数的槽位，尾部槽保持缓冲初始化值 0，全域逐bit与结果为 0（安全降级：不误启用任何特性位，
    // 选路回退基线算法）。固化该边界行为定义，防AND掩码语义漂移误报能力
    HcclComm comm = FakeComm(0x1008);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    topo.userRankSize = 4;         // topo 侧 userRankSize 偏大
    g_negStub.gatherFillRanks = 2; // 桩仅回填 comm 实际 rankSize 的槽位，尾部槽保持 0
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 1); // 协商照常执行（该方向不一致不在桩尺寸校验拦截范围）
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u); // 尾部零槽经全域AND清零：安全降级
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), 0u);
}

/* ---------------- IsStreamInCaptureMode 真实实现直连覆盖 ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, StreamCaptureNullptrBranchNoAclQuery)
{
    // IsStreamInCaptureMode
    // nullptr早退分支直接覆盖：nullptr必不在捕获态，且不得调用ACL捕获查询；非空stream经ACL查询，桩开关透传捕获态
    EXPECT_FALSE(IsStreamInCaptureMode(nullptr));
    EXPECT_EQ(g_featureStub.captureQueryCnt, 0);
    g_featureStub.streamInCapture = true;
    EXPECT_TRUE(IsStreamInCaptureMode(reinterpret_cast<aclrtStream>(0x1234)));
    EXPECT_EQ(g_featureStub.captureQueryCnt, 1);
    EXPECT_EQ(g_featureStub.lastCaptureStream, reinterpret_cast<aclrtStream>(0x1234));
    g_featureStub.streamInCapture = false;
    EXPECT_FALSE(IsStreamInCaptureMode(reinterpret_cast<aclrtStream>(0x1234)));
    EXPECT_EQ(g_featureStub.captureQueryCnt, 2);
}

/* ---------------- 图编译期stream语义回归看护 ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, GraphCompileNullStreamWritesCache)
{
    // 图编译期无 runtime stream（opStream=nullptr）即非捕获态，正常写终态缓存；与 CaptureModeSkipsCacheWriteOnly
    // 对照，防 nullptr 语义回退成"跳过写缓存"导致逐算子重入协商
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    HcclComm comm = FakeComm(0x1007);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_TRUE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG)); // nullptr不跳过缓存写入
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.captureQueryCnt, 0);
    EXPECT_EQ(g_featureStub.lastCaptureStream, nullptr);
}

TEST_F(HostDpuFeatureNegotiationTest, OpParamStreamDefaultNullptr)
{
    alignas(ops_hccl::OpParam) unsigned char dirtyBuf[sizeof(ops_hccl::OpParam)];
    (void)memset(dirtyBuf, 0xAA, sizeof(dirtyBuf));
    ops_hccl::OpParam* param = ::new (static_cast<void*>(dirtyBuf)) ops_hccl::OpParam;
    EXPECT_EQ(param->stream, nullptr);
    EXPECT_EQ(param->hcclComm, nullptr); // 同类无NSDMI裸指针成员一并看护
    EXPECT_EQ(param->opMode, ops_hccl::OpMode::OFFLOAD);
}

/* ---------------- per-comm 能力位图缓存命中 ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, CacheHitNegotiatedOk)
{
    HcclComm comm = FakeComm(0x2001);
    ASSERT_EQ(
        ut::FeatureStubPresetCap(comm, ut::CAP_NEGOTIATED, HOSTDPU_FEATURE_ALL_BITS, ut::CAP_CACHE_ENTRY_SIZE),
        HCCL_SUCCESS);
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    // 命中即零开销：不再本端查询、不再协商
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 0);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(HostDpuFeatureNegotiationTest, CacheHitNegotiatedNo)
{
    HcclComm comm = FakeComm(0x2002);
    ASSERT_EQ(ut::FeatureStubPresetCap(comm, ut::CAP_NEGOTIATED, 0, ut::CAP_CACHE_ENTRY_SIZE), HCCL_SUCCESS);
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(HostDpuFeatureNegotiationTest, CacheHitDegraded)
{
    HcclComm comm = FakeComm(0x2003);
    ASSERT_EQ(ut::FeatureStubPresetCap(comm, ut::CAP_NEGOTIATION_DEGRADED, 0, ut::CAP_CACHE_ENTRY_SIZE), HCCL_SUCCESS);
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

TEST_F(HostDpuFeatureNegotiationTest, CacheHitInvalidCapValueNotSupported)
{
    // 命中但缓存状态为非法枚举值（缓存ABI演进/位翻转）：非NEGOTIATED一律按不支持，不重新协商
    HcclComm comm = FakeComm(0x2004);
    // 非法状态即便位图置位也一律不支持
    ASSERT_EQ(
        ut::FeatureStubPresetCap(comm, static_cast<int8_t>(99), HOSTDPU_FEATURE_ALL_BITS, ut::CAP_CACHE_ENTRY_SIZE),
        HCCL_SUCCESS);
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 0);
}

/* ---------------- 首次协商：逐有效bit本端查询 → 单次AllGather全域聚合 → 写终态缓存 ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, FirstNegotiationAllSupport)
{
    HcclComm comm = FakeComm(0x3001);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS; // 本端支持
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_negStub.lastGatherPayload, U32PayloadBytes(HOSTDPU_FEATURE_ALL_BITS)); // 本端位图透传为协商载荷
    EXPECT_EQ(g_featureStub.lastEndpointDesc, &topo.hostDpuEndpoint); // 以落存的host侧代表端点查询
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), HOSTDPU_FEATURE_ALL_BITS);
}

TEST_F(HostDpuFeatureNegotiationTest, FirstNegotiationPartialLocalBits)
{
    // 本端仅支持 NDA 与 PROXY_INLINEREDUCE（按featureType逐位查询，bit序号=枚举值），桩全域同源
    // （每个rank槽位均为本端载荷副本）→ 单次AllGather后本地逐bit与，结果位图仅含本端支持的位；
    // 本端不支持的bit载荷即为0，与后恒0
    HcclComm comm = FakeComm(0x3014);
    const u32 localBits = HOSTDPU_FEATURE_BIT_NDA | HOSTDPU_FEATURE_BIT_PROXY_INLINEREDUCE;
    g_featureStub.localFeatureBits = localBits;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, localBits);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_EQ(g_featureStub.lastFeatureType, static_cast<int32_t>(HOSTDPU_FEATURE_ID_PROXY)); // 末位查询
    EXPECT_EQ(g_negStub.gatherCnt, 1);
    EXPECT_EQ(g_negStub.lastTypeTag, "hostdpu_feature");
    EXPECT_EQ(g_negStub.lastGatherPayload, U32PayloadBytes(localBits)); // 本端位图透传为协商载荷
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), localBits);
}

TEST_F(HostDpuFeatureNegotiationTest, FirstNegotiationAnyRankNotSupport)
{
    HcclComm comm = FakeComm(0x3002);
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    // 本端不支持（桩全域同源，各rank槽位载荷=本端载荷=0）→ 逐bit与后不支持
    g_featureStub.localFeatureBits = 0;
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.lastGatherPayload, U32PayloadBytes(0)); // 本端位图透传为协商载荷
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), 0u); // 协商成功但各bit被全域AND清零
    // 本端支持，远端存在低配rank（槽位覆盖为0）→ 逐bit与后不支持（换新comm重走协商，避免命中comm缓存致断言空转）
    HcclComm comm2 = FakeComm(0x3006);
    TopoInfoWithNetLayerDetails topo2;
    SetupTopo(topo2);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    ut::NegCAddGatherOverride(g_negStub, 0, 0u); // 每个rank槽位的特性位图覆盖为0（模拟低配rank）
    ASSERT_EQ(NegotiateHostDpuFeatures(comm2, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo2), HCCL_SUCCESS);
    EXPECT_EQ(topo2.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.lastGatherPayload, U32PayloadBytes(HOSTDPU_FEATURE_ALL_BITS)); // 本端支持已透传协商载荷
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 8); // 新comm重新走本端查询（两次调用各4个有效bit）
    EXPECT_EQ(g_negStub.gatherCnt, 2);           // 两次调用各发起一次全域协商
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm2, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm2, ut::HOSTDPU_FEATURE_CAP_TAG), 0u);
}

TEST_F(HostDpuFeatureNegotiationTest, NegotiationFailDegrade)
{
    // 协商失败：按不支持降级、写 DEGRADED 终态缓存（避免逐op重试），错误禁止上抛
    HcclComm comm = FakeComm(0x3003);
    g_negStub.gatherRet = HCCL_E_INTERNAL;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, 0u);
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATION_DEGRADED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), 0u); // 降级终态位图必须全0
    // DEGRADED 缓存命中后不再重试协商
    TopoInfoWithNetLayerDetails topo2;
    SetupTopo(topo2);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo2), HCCL_SUCCESS);
    EXPECT_EQ(topo2.allDpuSupportFeatures, 0u);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
}

TEST_F(HostDpuFeatureNegotiationTest, CacheCreateFailFast)
{
    // 缓存写失败（非E_PARA）：快速失败上抛。若静默skip，本rank缓存缺失而其它rank缓存命中
    // 直接return，后续每个算子都会重入协商集合而其它rank永不再到达——集合成员永久分叉，
    // 逐算子等满HCCL_EXEC_TIMEOUT超时；显式失败本次算子优于延迟挂死
    HcclComm comm = FakeComm(0x3004);
    g_featureStub.engineCtxCreateFail = true;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_E_INTERNAL);
    EXPECT_FALSE(ut::FeatureStubHasCtx(comm, ut::HOSTDPU_FEATURE_CAP_TAG));
}

TEST_F(HostDpuFeatureNegotiationTest, CacheCreateConcurrentRaceTolerant)
{
    // 并发首算子竞争：Create撞同名已存在（HCOMM语义返回HCCL_E_PARA）不告警不阻断，
    // topoInfo按本地协商结果设置（协商幂等，与先写线程终态必然一致）
    HcclComm comm = FakeComm(0x3005);
    g_featureStub.engineCtxCreateExist = true;
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_negStub.gatherCnt, 1);
}

TEST_F(HostDpuFeatureNegotiationTest, ConcurrentRejectFakeFailureAdoptsPeerSuccess)
{
    // 并发拒绝假失败收敛：同comm并发算子命中缓存miss窗口，本端协商被CommWorker并发拒绝
    // （gatherRet失败→NEGOTIATION_DEGRADED），写前二次Get时并发算子已写入NEGOTIATED位图：
    // 采纳并发成功结果（能力为comm级静态属性且逐bit与全域一致，正确协商结果必然相同），
    // 本op恢复启用且不重建缓存（Create不被调用，保留并发者写入的成功终态）
    HcclComm comm = FakeComm(0x3007);
    g_negStub.gatherRet = HCCL_E_INTERNAL;     // 并发拒绝/协商失败
    g_featureStub.injectCapOnSecondGet = true; // 写前二次Get注入并发成功条目
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(g_negStub.gatherCnt, 1);                               // 确实发起了协商（非缓存命中路径）
    EXPECT_EQ(g_featureStub.engineCtxGetCnt, 2);                     // 首轮miss + 写前二次Get
    EXPECT_EQ(g_featureStub.engineCtxCreateCnt, 0);                  // 采纳路径不重建缓存
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS); // 采纳并发成功，不再降级
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), HOSTDPU_FEATURE_ALL_BITS);
}

TEST_F(HostDpuFeatureNegotiationTest, LateSuccessOverwritesPeerDegraded)
{
    // 迟到成功覆盖假失败终态：并发算子先写入NEGOTIATION_DEGRADED（并发拒绝假象），
    // 本端协商随后成功——写前二次Get发现合规旧条目，原地写覆盖为NEGOTIATED位图
    // （不Destroy重建：合规块生命周期内永不被释放，读者持有的指针永远有效），
    // 防止假失败终态固化导致该comm生命周期内inline reduce永久降级
    HcclComm comm = FakeComm(0x3008);
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_ALL_BITS;
    g_featureStub.injectCapOnSecondGet = true;
    g_featureStub.injectCapValue = ut::CAP_NEGOTIATION_DEGRADED; // 并发者先写入的假失败终态
    TopoInfoWithNetLayerDetails topo;
    SetupTopo(topo);
    ASSERT_EQ(NegotiateHostDpuFeatures(comm, HcclCMDType::HCCL_CMD_ALLREDUCE, nullptr, &topo), HCCL_SUCCESS);
    EXPECT_EQ(topo.allDpuSupportFeatures, HOSTDPU_FEATURE_ALL_BITS);
    EXPECT_EQ(g_featureStub.engineCtxCreateCnt, 0); // 原地写覆盖，不重建条目
    EXPECT_EQ(ut::FeatureStubGetCapValue(comm, ut::HOSTDPU_FEATURE_CAP_TAG), ut::CAP_NEGOTIATED);
    EXPECT_EQ(ut::FeatureStubGetCapBits(comm, ut::HOSTDPU_FEATURE_CAP_TAG), HOSTDPU_FEATURE_ALL_BITS);
}

// HcclCheckDpuFeatureLocal 仅在 CANN 9.1.0+ 头文件中声明（与生产实现同门控），低版本 CANN 下跳过该层用例
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
/* ---------------- dlsym 特性查询层（HcclCheckDpuFeatureLocal：逐查询位查询并汇总为bitmap） ---------------- */

TEST_F(HostDpuFeatureNegotiationTest, CheckLocalNullOutParam)
{
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    EXPECT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_ALL_BITS, nullptr), HCCL_E_PARA);
}

TEST_F(HostDpuFeatureNegotiationTest, CheckLocalSymbolMissingDegrade)
{
    // 老版本HCOMM：特性查询符号缺失 → 不查询，位图全0（不支持），不上抛
    g_featureStub.dlsymSymbols = {};
    InitDl();
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    uint32_t featureBitmap = HOSTDPU_FEATURE_ALL_BITS;
    ASSERT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_ALL_BITS, &featureBitmap), HCCL_SUCCESS);
    EXPECT_EQ(featureBitmap, 0u);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 0);
}

TEST_F(HostDpuFeatureNegotiationTest, CheckLocalWriteReduceSymbolMissingClearsInlineReduceBits)
{
    // write-reduce传输符号缺失 → inline
    // reduce两bit（PROXY_INLINEREDUCE/NDA_INLINEREDUCE）查询结果被清零，NDA/PROXY位保留
    g_featureStub.dlsymSymbols = {"HcommEndpointCheckFeature"};
    InitDl();
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    uint32_t featureBitmap = 0;
    ASSERT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_ALL_BITS, &featureBitmap), HCCL_SUCCESS);
    EXPECT_EQ(featureBitmap, HOSTDPU_FEATURE_BIT_NDA | HOSTDPU_FEATURE_BIT_PROXY);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
}

TEST_F(HostDpuFeatureNegotiationTest, CheckLocalQueryFailDegrade)
{
    // 查询失败（老HCOMM配新HCCL/未知featureType）：显式按不支持降级（对应bit清零），禁止上抛
    g_featureStub.checkFeatureRet = HCCL_E_NOT_SUPPORT;
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    uint32_t featureBitmap = HOSTDPU_FEATURE_ALL_BITS;
    ASSERT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_ALL_BITS, &featureBitmap), HCCL_SUCCESS);
    EXPECT_EQ(featureBitmap, 0u);
}

TEST_F(HostDpuFeatureNegotiationTest, CheckLocalQueryBitsOnlyQueried)
{
    // 仅查询queryBits内的位：queryBits=NDA → 只查1次，结果仅含NDA位
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    uint32_t featureBitmap = 0;
    ASSERT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_BIT_NDA, &featureBitmap), HCCL_SUCCESS);
    EXPECT_EQ(featureBitmap, HOSTDPU_FEATURE_BIT_NDA);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 1);
    EXPECT_EQ(g_featureStub.lastFeatureType, static_cast<int32_t>(HOSTDPU_FEATURE_ID_NDA));
    EXPECT_EQ(g_featureStub.lastEndpointDesc, &ep);
}

TEST_F(HostDpuFeatureNegotiationTest, CheckLocalPassThroughPerBit)
{
    // 查询成功：逐bit透传汇总为bitmap（bit序号=HostDpuFeatureId枚举值）
    EndpointDesc ep{};
    ep.loc.locType = ENDPOINT_LOC_TYPE_HOST;
    g_featureStub.localFeatureBits = HOSTDPU_FEATURE_BIT_PROXY | HOSTDPU_FEATURE_BIT_NDA_INLINEREDUCE;
    uint32_t featureBitmap = 0;
    ASSERT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_ALL_BITS, &featureBitmap), HCCL_SUCCESS);
    EXPECT_EQ(featureBitmap, HOSTDPU_FEATURE_BIT_PROXY | HOSTDPU_FEATURE_BIT_NDA_INLINEREDUCE);
    EXPECT_EQ(g_featureStub.checkFeatureCnt, 4);
    EXPECT_EQ(g_featureStub.lastFeatureType, static_cast<int32_t>(HOSTDPU_FEATURE_ID_PROXY)); // 末位查询
    EXPECT_EQ(g_featureStub.lastEndpointDesc, &ep);

    g_featureStub.localFeatureBits = 0;
    featureBitmap = HOSTDPU_FEATURE_ALL_BITS;
    ASSERT_EQ(HcclCheckDpuFeatureLocal(ep, HOSTDPU_FEATURE_ALL_BITS, &featureBitmap), HCCL_SUCCESS);
    EXPECT_EQ(featureBitmap, 0u);
}
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)

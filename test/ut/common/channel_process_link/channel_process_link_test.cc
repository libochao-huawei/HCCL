/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ProcessLinksForChannel空channel源头拦截UT（Issue #838）：
// 与对端遍历所有netLayer均未建链时，在函数内报错返回HCCL_E_INTERNAL，
// 而非静默SUCCESS导致空channel列表沿调用链传递、错误延迟到kernel执行期。

#include <gtest/gtest.h>

#include <functional>

#include "channel.h"
#include "physical_level.h"
#include "stub/hcomm_stub.h"
#include "template_utils.h"

using ops_hccl::ENDPOINT_NUM_SANITY_LIMIT;
using ops_hccl::GetTopoTypeByLink;      // channel.cc中为namespace内非static导出，此处直接引用
using ops_hccl::ProcessLinksForChannel; // channel.cc中为namespace内非static导出，此处直接引用

namespace {
constexpr u32 MY_RANK = 0;
constexpr u32 REMOTE_RANK = 1;
constexpr u32 SINGLE_LAYER = 1;
constexpr u32 MULTI_LAYER = 2;

CommLink MakeLink()
{
    CommLink link = {}; // 全零endpoint与stub返回的topoInst endpoint相等，GetTopoTypeByLink正常返回
    link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
    return link;
}
} // namespace

class ProcessLinksForChannelTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        g_rankGraph = MockRankGraph{};
        g_rankGraph.netLayers = {0};
    }
};

// 单层拓扑下与对端无任何link：源头报错而非静默SUCCESS（Issue #838核心场景）
TEST_F(ProcessLinksForChannelTest, SingleLayerNoLinkReturnsError)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        ProcessLinksForChannel(nullptr, MY_RANK, REMOTE_RANK, channels, CommTopo::COMM_TOPO_1DMESH, SINGLE_LAYER),
        HCCL_E_INTERNAL);
    EXPECT_TRUE(channels.empty());
}

// 多层拓扑下所有层均无link：逐层continue耗尽后同样报错
TEST_F(ProcessLinksForChannelTest, MultiLayerAllNoLinkReturnsError)
{
    g_rankGraph.netLayers = {0, 1};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        ProcessLinksForChannel(nullptr, MY_RANK, REMOTE_RANK, channels, CommTopo::COMM_TOPO_1DMESH, MULTI_LAYER),
        HCCL_E_INTERNAL);
    EXPECT_TRUE(channels.empty());
}

// 单层拓扑下存在link：正常建链，行为不变
TEST_F(ProcessLinksForChannelTest, SingleLayerLinkCreatesChannel)
{
    g_rankGraph.links[{0, REMOTE_RANK}] = {MakeLink()};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        ProcessLinksForChannel(nullptr, MY_RANK, REMOTE_RANK, channels, CommTopo::COMM_TOPO_1DMESH, SINGLE_LAYER),
        HCCL_SUCCESS);
    ASSERT_EQ(channels.size(), 1u);
    EXPECT_EQ(channels[0].remoteRank, REMOTE_RANK);
    EXPECT_EQ(channels[0].channelProtocol, CommProtocol::COMM_PROTOCOL_UB_CTP);
}

// 多层拓扑下层0无link、层1有link：continue到高层建链成功，多层查找语义保留、不误伤
TEST_F(ProcessLinksForChannelTest, MultiLayerFallbackToHigherLayerSucceeds)
{
    g_rankGraph.netLayers = {0, 1};
    g_rankGraph.links[{1, REMOTE_RANK}] = {MakeLink()};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        ProcessLinksForChannel(nullptr, MY_RANK, REMOTE_RANK, channels, CommTopo::COMM_TOPO_1DMESH, MULTI_LAYER),
        HCCL_SUCCESS);
    ASSERT_EQ(channels.size(), 1u);
    EXPECT_EQ(channels[0].remoteRank, REMOTE_RANK);
}

// 防御性校验：非法dataType在入口被拦截，不进入DATATYPE_SIZE_TABLE越界查表
TEST_F(ProcessLinksForChannelTest, CalcChannelRequestNhrMultiJettyUbxRejectsInvalidDataType)
{
    ops_hccl::OpParam param{};
    param.DataDes.dataType = HCCL_DATA_TYPE_RESERVED;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    std::vector<std::vector<u32>> subcommInfo;
    std::vector<HcclChannelDesc> channels;
    // 白名单校验先于解引用comm/topoInfo，nullptr不影响本用例
    EXPECT_EQ(
        ops_hccl::CalcChannelRequestNhrMultiJettyUbx(nullptr, param, &topoInfo, subcommInfo, channels, 0), HCCL_E_PARA);
    EXPECT_TRUE(channels.empty());
}

// channels已含前序对端条目时：判定基准为增量（channelCountBefore）而非绝对非空，
// 第二个对端无link仍报错且前序条目保持不变，锁定delta判定语义不误报
TEST_F(ProcessLinksForChannelTest, PreexistingEntriesNotMisreportedWhenNextPeerNoLink)
{
    constexpr u32 PREV_RANK = 1;
    constexpr u32 NEXT_RANK = 2;
    g_rankGraph.links[{0, PREV_RANK}] = {MakeLink()};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        ProcessLinksForChannel(nullptr, MY_RANK, PREV_RANK, channels, CommTopo::COMM_TOPO_1DMESH, SINGLE_LAYER),
        HCCL_SUCCESS);
    ASSERT_EQ(channels.size(), 1u); // 前序对端已建链1条

    // 第二个对端无link：应报错（若误用"channels非空"判定则会静默放行）
    ASSERT_EQ(
        ProcessLinksForChannel(nullptr, MY_RANK, NEXT_RANK, channels, CommTopo::COMM_TOPO_1DMESH, SINGLE_LAYER),
        HCCL_E_INTERNAL);
    ASSERT_EQ(channels.size(), 1u); // 前序条目不被破坏
    EXPECT_EQ(channels[0].remoteRank, PREV_RANK);
}

// Issue #837：link的endpoint不属于任何topoInst时，GetTopoTypeByLink报错且不污染出参
TEST_F(ProcessLinksForChannelTest, GetTopoTypeByLinkNoMatchKeepsOutputClean)
{
    g_rankGraph.topoType = CommTopo::COMM_TOPO_CLOS; // 与出参初始值不同，污染会被观测到
    CommLink link = MakeLink();
    link.srcEndpointDesc.commAddr.eid[0] = 1;       // 与桩的全零endpoint不等，遍历所有topoInst均无匹配
    CommTopo topoType = CommTopo::COMM_TOPO_1DMESH; // 调用前出参值
    ASSERT_EQ(ops_hccl::GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_E_INTERNAL);
    EXPECT_EQ(topoType, CommTopo::COMM_TOPO_1DMESH); // 失败路径不修改出参
}

// Issue #837回归：endpoint匹配成功时正常写入topoType，成功路径行为不变
TEST_F(ProcessLinksForChannelTest, GetTopoTypeByLinkMatchWritesOutput)
{
    g_rankGraph.topoType = CommTopo::COMM_TOPO_CLOS; // 与出参初始值不同，确保写入被观测
    CommLink link = MakeLink();
    CommTopo topoType = CommTopo::COMM_TOPO_1DMESH;
    ASSERT_EQ(ops_hccl::GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_SUCCESS);
    EXPECT_EQ(topoType, CommTopo::COMM_TOPO_CLOS);
}

// endpoint数为0的inst应跳过，继续匹配后续inst并成功返回
TEST_F(ProcessLinksForChannelTest, ZeroEndpointSkipsInstAndMatchesNext)
{
    g_rankGraph.topoInsts = {0, 1};
    g_rankGraph.endpointNums = {{0, 0}};

    CommLink link = {};
    CommTopo topoType = CommTopo::COMM_TOPO_RESERVED;
    ASSERT_EQ(GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_SUCCESS);
    EXPECT_EQ(topoType, g_rankGraph.topoType);
}

// endpoint数超过合理性上限的inst应跳过，继续匹配后续inst并成功返回
TEST_F(ProcessLinksForChannelTest, OverLimitEndpointSkipsInstAndMatchesNext)
{
    g_rankGraph.topoInsts = {0, 1};
    g_rankGraph.endpointNums = {{0, ENDPOINT_NUM_SANITY_LIMIT + 1}};

    CommLink link = {};
    CommTopo topoType = CommTopo::COMM_TOPO_RESERVED;
    ASSERT_EQ(GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_SUCCESS);
    EXPECT_EQ(topoType, g_rankGraph.topoType);
}

// HCOMM回写actualNum超过请求容量时应跳过该inst，避免越界遍历，并继续匹配后续inst
TEST_F(ProcessLinksForChannelTest, ActualDescNumOverRequestSkipsInstAndMatchesNext)
{
    g_rankGraph.topoInsts = {0, 1};
    g_rankGraph.endpointNums = {{0, 1}};
    g_rankGraph.endpointActualNums = {{0, 2}};

    CommLink link = {};
    CommTopo topoType = CommTopo::COMM_TOPO_RESERVED;
    ASSERT_EQ(GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_SUCCESS);
    EXPECT_EQ(topoType, g_rankGraph.topoType);
}

// 所有inst endpoint数均为0时无法匹配link，最终返回HCCL_E_INTERNAL
TEST_F(ProcessLinksForChannelTest, AllZeroEndpointsReturnInternal)
{
    g_rankGraph.topoInsts = {0, 1};
    g_rankGraph.endpointNums = {{0, 0}, {1, 0}};

    CommLink link = {};
    CommTopo topoType = CommTopo::COMM_TOPO_RESERVED;
    ASSERT_EQ(GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_E_INTERNAL);
    EXPECT_EQ(topoType, CommTopo::COMM_TOPO_RESERVED);
}

// 所有inst endpoint数均超过合理性上限时无法匹配link，最终返回HCCL_E_INTERNAL
TEST_F(ProcessLinksForChannelTest, AllOverLimitEndpointsReturnInternal)
{
    g_rankGraph.topoInsts = {0, 1};
    g_rankGraph.endpointNums = {{0, ENDPOINT_NUM_SANITY_LIMIT + 1}, {1, ENDPOINT_NUM_SANITY_LIMIT + 1}};

    CommLink link = {};
    CommTopo topoType = CommTopo::COMM_TOPO_RESERVED;
    ASSERT_EQ(GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_E_INTERNAL);
    EXPECT_EQ(topoType, CommTopo::COMM_TOPO_RESERVED);
}

// 所有inst回写actualNum均超过请求容量时无法匹配link，最终返回HCCL_E_INTERNAL
TEST_F(ProcessLinksForChannelTest, AllActualDescNumOverRequestReturnInternal)
{
    g_rankGraph.topoInsts = {0};
    g_rankGraph.endpointNums = {{0, 1}};
    g_rankGraph.endpointActualNums = {{0, 2}};

    CommLink link = {};
    CommTopo topoType = CommTopo::COMM_TOPO_RESERVED;
    ASSERT_EQ(GetTopoTypeByLink(nullptr, 0, link, topoType), HCCL_E_INTERNAL);
    EXPECT_EQ(topoType, CommTopo::COMM_TOPO_RESERVED);
}

// -----------------------------------------------------------------------------------------------------------
// CalcNhrDomainChannelMin：按通信域内全部 ±2^k 连接集逐对统计建链数，返回全域一致的最小切分通道数。
// 用例用 pairLinks 构造 7+1 布局（rank 0~6 之间 2 条链路，rank 7 与其余 rank 之间 1 条链路）。
// -----------------------------------------------------------------------------------------------------------
namespace {
u32 g_ubMultiChannelNum = 1;
}

// GetUbMultiChannelNum 的实现在 op_common.cc（本用例不编译该文件），这里由用例配置返回值
namespace ops_hccl {
HcclResult GetUbMultiChannelNum(HcclComm comm, u32& multiChannelNum)
{
    (void)comm;
    multiChannelNum = g_ubMultiChannelNum;
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

class CalcNhrDomainChannelMinTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        g_rankGraph = MockRankGraph{};
        g_rankGraph.netLayers = {0};
        g_ubMultiChannelNum = 1;
    }

    // 给通信域内每一对 (src, dst) 配置链路，链路数由 linkNumOf 给出，0 表示这对没有链路（本进程不可见）
    void SetDomainLinks(u32 rankSize, CommProtocol protocol, const std::function<u32(u32, u32)>& linkNumOf)
    {
        for (u32 src = 0; src < rankSize; src++) {
            for (u32 dst = 0; dst < rankSize; dst++) {
                if (src == dst) {
                    continue;
                }
                const u32 linkNum = linkNumOf(src, dst);
                std::vector<CommLink> links(linkNum);
                for (auto& link : links) {
                    link.linkAttr.linkProtocol = protocol;
                }
                g_rankGraph.pairLinks[{0, src, dst}] = links;
            }
        }
    }

    // localMin 是调用方传入的本地最小链路数，对应模板 CalcRes 里传入的 channelsPerRank；
    // 全域扫描只在 960 上进行，默认按 960 构造
    HcclResult
    Run(u32 userRank, u32 rankSize, u32& domainChannelMin, u32 localMin,
        CommEngine engine = CommEngine::COMM_ENGINE_AICPU, HcclDevType deviceType = HcclDevType::DEV_TYPE_960)
    {
        domainChannelMin = localMin;
        ops_hccl::OpParam param{};
        param.engine = engine;
        ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
        topoInfo.userRank = userRank;
        topoInfo.userRankSize = rankSize;
        topoInfo.deviceType = deviceType;
        std::vector<std::vector<u32>> subcommInfo(1);
        for (u32 rank = 0; rank < rankSize; rank++) {
            subcommInfo[0].push_back(rank);
        }
        return ops_hccl::CalcNhrDomainChannelMin(nullptr, param, &topoInfo, subcommInfo, domainChannelMin);
    }
};

constexpr u32 RANK_SIZE_7P1 = 8;
// 7+1 布局：rank 7 是孤立分组（与其余 rank 之间 1 条链路），rank 0~6 同组（相互 2 条链路）
u32 LinkNumOf7p1(u32 src, u32 dst) { return (src == 7 || dst == 7) ? 1 : 2; }

// 盲点 rank：rank 2 的 ±2^k 连接集是 {0,1,3,4,6}，全落在 2 链路组，本地最小链路数为 2；
// 全域扫描看到其余 rank 与 rank 7 之间的 1 链路对，返回全域一致的 1
TEST_F(CalcNhrDomainChannelMinTest, BlindSpotRankGetsDomainMin)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, LinkNumOf7p1);
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(2, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
}

// 非盲点 rank 自己的连接集里就有 rank 7：本地最小值大于 1 时才会扫描，扫描在 rank 7 的对上得到 1
TEST_F(CalcNhrDomainChannelMinTest, NonBlindSpotRankAlsoGetsOne)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, LinkNumOf7p1);
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(1, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
}

// 本地最小值已经是单链路下限：全域最小值不可能更小，不查询任何连接对
TEST_F(CalcNhrDomainChannelMinTest, LocalMinOneSkipsScan)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, LinkNumOf7p1);
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(2, RANK_SIZE_7P1, domainChannelMin, 1u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
    EXPECT_EQ(g_rankGraph.getLinksCalls, 0u);
}

// 等链路双平面域：全域最小值为 2，取不到下限 1，不会提前结束，全部 rank 的连接集都要查一遍
TEST_F(CalcNhrDomainChannelMinTest, EqualDualLinkDomainReturnsTwo)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, [](u32, u32) {
        return 2u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);
    // 8 个 rank 的连接集各 5 对（如 rank 0 的 {1,7,2,6,4}），共查询 40 次
    EXPECT_EQ(g_rankGraph.getLinksCalls, 40u);
}

// 单链路域：首对即命中下限 1，提前结束，不再查询其余对
TEST_F(CalcNhrDomainChannelMinTest, SingleLinkDomainStopsAtFirstPair)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, [](u32, u32) {
        return 1u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
    EXPECT_EQ(g_rankGraph.getLinksCalls, 1u);
}

// 源 rank 为本进程 rank 时按源 die 去重：同一对端的 2 条链路落在不同 die 上，计 2
TEST_F(CalcNhrDomainChannelMinTest, LocalSourceLinksOnDifferentDiesCountSeparately)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_PCIE, [](u32, u32) {
        return 2u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);
}

// 源 rank 为本进程 rank 且同一对端的两条链路在同一个源 die 上：按源 die 去重后计 1
TEST_F(CalcNhrDomainChannelMinTest, LocalSourceLinksOnSameDieCountAsOne)
{
    // SetDomainLinks 建出的链路 devPhyId 都是 0，端点 die 号按 devPhyId 取
    g_rankGraph.endpointDieByDevPhyId = true;
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_PCIE, [](u32, u32) {
        return 2u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
}

// 源 rank 为本进程 rank 但 die 号查询失败：该对不做源 die 去重，两条链路都计数
TEST_F(CalcNhrDomainChannelMinTest, LocalSourceLinksKeepAllWhenDieQueryFails)
{
    g_rankGraph.getEndpointInfoRet = HCCL_E_INTERNAL;
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_PCIE, [](u32, u32) {
        return 2u;
    });
    u32 domainChannelMin = 0;
    // 传入的本地最小值是 3：该对没有被丢弃(丢弃后没有可见对，会保持 3)，两条链路都计了数(去重会得到 1)
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 3u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);
}

// UB 多通道：UB 协议的链路按 multiChannelNum 复制，PCIE 协议不复制
TEST_F(CalcNhrDomainChannelMinTest, UbMultiChannelMultipliesOnlyUbProtocol)
{
    g_ubMultiChannelNum = 2;
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, [](u32, u32) {
        return 1u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u, CommEngine::COMM_ENGINE_AICPU_TS), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);

    g_rankGraph = MockRankGraph{};
    g_rankGraph.netLayers = {0};
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_PCIE, [](u32, u32) {
        return 1u;
    });
    // 同样按 AICPU_TS 引擎查 UB 多通道数(为 2)：PCIE 链路不复制，每对仍是 1 条
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u, CommEngine::COMM_ENGINE_AICPU_TS), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
}

// 取全部连接对里的最小值：只有 (0,1) 这一对是 1 条链路时，结果就是 1
TEST_F(CalcNhrDomainChannelMinTest, TakesMinimumAcrossAllPairs)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_PCIE, [](u32 src, u32 dst) {
        return (src == 0 && dst == 1) ? 1u : 2u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 1u);
}

// 没有链路的对视为本进程不可见、跳过：rank 7 与谁都没有链路时，只按可见对取到 2
TEST_F(CalcNhrDomainChannelMinTest, PairWithoutLinksIsSkipped)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, [](u32 src, u32 dst) {
        return (src == 7 || dst == 7) ? 0u : 2u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);
}

// 链路查询失败：按失败返回，HCOMM 的错误码原样透传
TEST_F(CalcNhrDomainChannelMinTest, LinkQueryFailureReturnsError)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, [](u32, u32) {
        return 2u;
    });
    g_rankGraph.getLinksRet = HCCL_E_PARA;
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_E_PARA);
}

// 网层查询失败：同样按失败返回，不查询链路
TEST_F(CalcNhrDomainChannelMinTest, LayerQueryFailureReturnsError)
{
    g_rankGraph.getLayersRet = HCCL_E_INTERNAL;
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_E_INTERNAL);
    EXPECT_EQ(g_rankGraph.getLinksCalls, 0u);
}

// 一个可见对都没有(所有连接对都没有链路)：属于链路恢复异常，按失败返回，不把本地最小值当作全域值
TEST_F(CalcNhrDomainChannelMinTest, NoVisiblePairReturnsError)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, [](u32, u32) {
        return 0u;
    });
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_E_INTERNAL);
}

// 单 rank 子通信域没有对端：不查询链路，保持传入的本地最小值
TEST_F(CalcNhrDomainChannelMinTest, SingleRankCommKeepsLocalMinWithoutQuery)
{
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(0, 1, domainChannelMin, 2u), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);
    EXPECT_EQ(g_rankGraph.getLinksCalls, 0u);
}

// 本 rank 不在子通信域内：参数错误
TEST_F(CalcNhrDomainChannelMinTest, RankNotInCommReturnsParaError)
{
    u32 domainChannelMin = 0;
    ASSERT_EQ(Run(9, RANK_SIZE_7P1, domainChannelMin, 2u), HCCL_E_PARA);
}

// 非 960 机型：同一通信域内各对端链路数相等，本地最小值就是全域最小值，不扫描、不查询任何连接对
TEST_F(CalcNhrDomainChannelMinTest, Non960DeviceKeepsLocalMinWithoutQuery)
{
    SetDomainLinks(RANK_SIZE_7P1, CommProtocol::COMM_PROTOCOL_UB_CTP, LinkNumOf7p1);
    u32 domainChannelMin = 0;
    ASSERT_EQ(
        Run(2, RANK_SIZE_7P1, domainChannelMin, 2u, CommEngine::COMM_ENGINE_AICPU, HcclDevType::DEV_TYPE_950),
        HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, 2u);
    EXPECT_EQ(g_rankGraph.getLinksCalls, 0u);
}

// 扫描计数与建链请求同口径：同一份 rank graph 下，扫描得到的最小建链数等于建链请求里每个对端的通道数
TEST_F(CalcNhrDomainChannelMinTest, ScanCountMatchesChannelRequest)
{
    // 每一对都是 2 条 UB 链路加 1 条 PCIE 链路：两处都按协议顺序取到第一个有匹配链路的协议(UB)，不再看后面的协议；
    // die 号写在链路的 devPhyId 里，两条 UB 链路落在不同 die 上，按源 die 去重后仍是 2
    g_rankGraph.endpointDieByDevPhyId = true;
    for (u32 src = 0; src < RANK_SIZE_7P1; src++) {
        for (u32 dst = 0; dst < RANK_SIZE_7P1; dst++) {
            if (src == dst) {
                continue;
            }
            std::vector<CommLink> links(3);
            for (u32 idx = 0; idx < links.size(); idx++) {
                links[idx].linkAttr.linkProtocol
                    = (idx == 2) ? CommProtocol::COMM_PROTOCOL_PCIE : CommProtocol::COMM_PROTOCOL_UB_CTP;
                links[idx].srcEndpointDesc.loc.device.devPhyId = idx;
            }
            g_rankGraph.pairLinks[{0, src, dst}] = links;
        }
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_7P1;
    std::vector<std::vector<u32>> subcommInfo(1);
    for (u32 rank = 0; rank < RANK_SIZE_7P1; rank++) {
        subcommInfo[0].push_back(rank);
    }
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subcommInfo, channels), HCCL_SUCCESS);
    // 建链请求：rank 0 的 5 个对端各 2 条通道
    ASSERT_EQ(channels.size(), 10u);
    const u32 requestChannelMin = ops_hccl::CalcChannelsPerRankMin(channels);
    EXPECT_EQ(requestChannelMin, 2u);
    u32 domainChannelMin = 0;
    // 传入的本地最小值比建链请求的结果大 1：只有扫描计数与建链请求的通道数相等时，结果才等于建链请求的值
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, requestChannelMin + 1), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, requestChannelMin);
}

// 只有 PCIE 链路的对：两处都按 PCIE 计数，UB 多通道复制只作用于 UB 协议
TEST_F(CalcNhrDomainChannelMinTest, ScanCountMatchesChannelRequestOnPcieOnlyLinks)
{
    g_ubMultiChannelNum = 2;
    // 每一对都是 3 条 PCIE 链路，die 号写在 devPhyId 里
    g_rankGraph.endpointDieByDevPhyId = true;
    for (u32 src = 0; src < RANK_SIZE_7P1; src++) {
        for (u32 dst = 0; dst < RANK_SIZE_7P1; dst++) {
            if (src == dst) {
                continue;
            }
            std::vector<CommLink> links(3);
            for (u32 idx = 0; idx < links.size(); idx++) {
                links[idx].linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_PCIE;
                links[idx].srcEndpointDesc.loc.device.devPhyId = idx;
            }
            g_rankGraph.pairLinks[{0, src, dst}] = links;
        }
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_7P1;
    std::vector<std::vector<u32>> subcommInfo(1);
    for (u32 rank = 0; rank < RANK_SIZE_7P1; rank++) {
        subcommInfo[0].push_back(rank);
    }
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subcommInfo, channels), HCCL_SUCCESS);
    ASSERT_EQ(channels.size(), 15u);
    const u32 requestChannelMin = ops_hccl::CalcChannelsPerRankMin(channels);
    EXPECT_EQ(requestChannelMin, 3u);
    u32 domainChannelMin = 0;
    // 传入的本地最小值比建链请求的结果大 1，理由同上一例
    ASSERT_EQ(
        Run(0, RANK_SIZE_7P1, domainChannelMin, requestChannelMin + 1, CommEngine::COMM_ENGINE_AICPU_TS), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, requestChannelMin);
}

// UB 多通道复制与源 die 去重叠加：每一对是同一源 die 上的 3 条 UB 链路，去重后留 1 条，再按 UB 多通道数
// 2 复制；两处都按"先去重、后复制"的顺序得到每对 2 条通道(不去重会得到 6，去重后不复制会得到 1)
TEST_F(CalcNhrDomainChannelMinTest, ScanCountMatchesChannelRequestOnUbReplicationAfterDieDedup)
{
    g_ubMultiChannelNum = 2;
    // 端点的 die 号按 devPhyId 取，扫描路径与建链请求路径才按同一个 die 号去重
    g_rankGraph.endpointDieByDevPhyId = true;
    for (u32 src = 0; src < RANK_SIZE_7P1; src++) {
        for (u32 dst = 0; dst < RANK_SIZE_7P1; dst++) {
            if (src == dst) {
                continue;
            }
            std::vector<CommLink> links(3);
            for (u32 idx = 0; idx < links.size(); idx++) {
                links[idx].linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
                links[idx].srcEndpointDesc.loc.device.devPhyId = 7;
            }
            g_rankGraph.pairLinks[{0, src, dst}] = links;
        }
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_7P1;
    std::vector<std::vector<u32>> subcommInfo(1);
    for (u32 rank = 0; rank < RANK_SIZE_7P1; rank++) {
        subcommInfo[0].push_back(rank);
    }
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subcommInfo, channels), HCCL_SUCCESS);
    // 建链请求：rank 0 的 5 个对端各 2 条通道(去重后的 1 条链路乘 UB 多通道数 2)
    ASSERT_EQ(channels.size(), 10u);
    const u32 requestChannelMin = ops_hccl::CalcChannelsPerRankMin(channels);
    EXPECT_EQ(requestChannelMin, 2u);
    u32 domainChannelMin = 0;
    // 传入的本地最小值比建链请求的结果大 1，理由同 ScanCountMatchesChannelRequest
    ASSERT_EQ(
        Run(0, RANK_SIZE_7P1, domainChannelMin, requestChannelMin + 1, CommEngine::COMM_ENGINE_AICPU_TS), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, requestChannelMin);
}

// 两个网层：layer 0 上每一对有 2 条链路，layer 1 上每一对有 1 条链路。存在 layer 1 时两处都跳过 layer 0，
// 在 layer 1 上建链，得到每对 1 条通道
TEST_F(CalcNhrDomainChannelMinTest, ScanCountMatchesChannelRequestOnTwoNetLayers)
{
    g_rankGraph.netLayers = {0, 1};
    g_rankGraph.endpointDieByDevPhyId = true;
    for (u32 src = 0; src < RANK_SIZE_7P1; src++) {
        for (u32 dst = 0; dst < RANK_SIZE_7P1; dst++) {
            if (src == dst) {
                continue;
            }
            std::vector<CommLink> layer0Links(2);
            for (u32 idx = 0; idx < layer0Links.size(); idx++) {
                layer0Links[idx].linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_PCIE;
                layer0Links[idx].srcEndpointDesc.loc.device.devPhyId = idx;
            }
            std::vector<CommLink> layer1Links(1);
            layer1Links[0].linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_PCIE;
            layer1Links[0].srcEndpointDesc.loc.device.devPhyId = 0;
            g_rankGraph.pairLinks[{0, src, dst}] = layer0Links;
            g_rankGraph.pairLinks[{1, src, dst}] = layer1Links;
        }
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_7P1;
    std::vector<std::vector<u32>> subcommInfo(1);
    for (u32 rank = 0; rank < RANK_SIZE_7P1; rank++) {
        subcommInfo[0].push_back(rank);
    }
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subcommInfo, channels), HCCL_SUCCESS);
    // 建链请求：rank 0 的 5 个对端各 1 条通道，都建在 layer 1 上
    ASSERT_EQ(channels.size(), 5u);
    const u32 requestChannelMin = ops_hccl::CalcChannelsPerRankMin(channels);
    EXPECT_EQ(requestChannelMin, 1u);
    u32 domainChannelMin = 0;
    // 传入的本地最小值比建链请求的结果大 1，理由同 ScanCountMatchesChannelRequest
    ASSERT_EQ(Run(0, RANK_SIZE_7P1, domainChannelMin, requestChannelMin + 1), HCCL_SUCCESS);
    EXPECT_EQ(domainChannelMin, requestChannelMin);
}

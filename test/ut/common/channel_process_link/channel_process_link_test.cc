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

#include <map>

#include <gtest/gtest.h>

#include "channel.h"
#include "physical_level.h"
#include "stub/hcomm_stub.h"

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

// ==================== CalcChannelRequestNhr：跨超节点的子通信域每个对端最多建 1 条通道 ====================
// 960 上子通信域跨多个超节点时，建链请求里每个对端只保留 1 条通道；子通信域只在一个超节点内和非 960 机型
// 保留各对端的全部链路。用例用桩给每个对端配 linksPerPeer 条链路，并指定本 rank 所在超节点的成员，
// 统计建链请求里每个对端的通道数
constexpr u32 RANK_SIZE_8 = 8;

class CalcChannelRequestNhrTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        g_rankGraph = MockRankGraph{};
        g_rankGraph.netLayers = {0};
    }

    // 通信域是 rank 0 到 7，本 rank 是 0。subCommRanks 是子通信域的成员；mySuperPodRanks 是本 rank 所在超节点的成员；
    // podInstNum 是整个通信域在超节点层上的实例数。engine 是 AICPU_TS 时查询 UB 多通道的复制倍数 ubMultiChannelNum；
    // noSuperPodLayer 为真时网络层只有服务器层(没有超节点层)，链路建在服务器层上
    HcclResult
    Run(std::vector<HcclChannelDesc>& channels, HcclDevType deviceType, u32 podInstNum,
        const std::vector<u32>& subCommRanks, const std::vector<u32>& mySuperPodRanks, size_t linksPerPeer,
        CommEngine engine = CommEngine::COMM_ENGINE_AICPU, u32 ubMultiChannelNum = 1, bool noSuperPodLayer = false)
    {
        ops_hccl::OpParam param{};
        param.engine = engine;
        g_rankGraph.ubMultiChannelNum = ubMultiChannelNum;
        ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
        topoInfo.userRank = 0;
        topoInfo.userRankSize = RANK_SIZE_8;
        topoInfo.deviceType = deviceType;
        topoInfo.superPodNum = noSuperPodLayer ? 1u : podInstNum;
        topoInfo.netLayerDetails.netLayers.push_back(ops_hccl::SERVER_NET_LAYER);
        topoInfo.netLayerDetails.netInstNumOfLayer.push_back(RANK_SIZE_8);
        if (!noSuperPodLayer) {
            topoInfo.netLayerDetails.netLayers.push_back(ops_hccl::POD_NET_LAYER);
            topoInfo.netLayerDetails.netInstNumOfLayer.push_back(podInstNum);
        }
        topoInfo.netLayerDetails.netLayerNum = topoInfo.netLayerDetails.netLayers.size();
        std::vector<std::vector<u32>> subcommInfo(1, subCommRanks);
        // 常规两层时链路建在超节点层上(有超节点层时不建服务器层的链路)，只有服务器层时建在服务器层上
        const u32 linkLayer = noSuperPodLayer ? ops_hccl::SERVER_NET_LAYER : ops_hccl::POD_NET_LAYER;
        g_rankGraph.netLayers = {ops_hccl::SERVER_NET_LAYER};
        if (!noSuperPodLayer) {
            g_rankGraph.netLayers.push_back(ops_hccl::POD_NET_LAYER);
        }
        g_rankGraph.ranksInMyInstance = mySuperPodRanks;
        for (u32 peer = 1; peer < RANK_SIZE_8; peer++) {
            g_rankGraph.links[{linkLayer, peer}] = std::vector<CommLink>(linksPerPeer, MakeLink());
        }
        return ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subcommInfo, channels);
    }

    // 建链请求里每个对端的通道数
    static std::map<u32, size_t> ChannelsPerPeer(const std::vector<HcclChannelDesc>& channels)
    {
        std::map<u32, size_t> perPeer;
        for (const auto& channel : channels) {
            perPeer[channel.remoteRank]++;
        }
        return perPeer;
    }
};

// 服务器级 7+1 这类布局：子通信域跨 2 个超节点(成员 3、5 在另一个超节点)，本 rank 的对端(加减 1、2、4 得到
// 1、2、4、6、7)都在本超节点内(各有 2 条链路)，建链请求里只保留 1 条通道
TEST_F(CalcChannelRequestNhrTest, SubCommAcrossSuperPodsOn960KeepsOneChannelPerPeer)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 4, 6, 7}, 2u), HCCL_SUCCESS);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u); // rank 0 在 8 个 rank 里的连接对是加减 1、2、4
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 1u) << "remoteRank " << item.first;
    }
}

// 对照：复合执行器里只落在本超节点内的子通信域(整个通信域跨 2 个超节点)，每个对端的 2 条链路都保留
TEST_F(CalcChannelRequestNhrTest, SubCommInsideOneSuperPodOn960KeepsAllLinks)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3}, {0, 1, 2, 3}, 2u), HCCL_SUCCESS);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 3u); // rank 0 在 4 个 rank 里的连接对是加减 1、2
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 2u) << "remoteRank " << item.first;
    }
}

// 对照：960 上通信域只在 1 个超节点内，每个对端的 2 条链路都保留
TEST_F(CalcChannelRequestNhrTest, SingleSuperPodCommOn960KeepsAllLinks)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 1u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, 2u),
        HCCL_SUCCESS);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 2u) << "remoteRank " << item.first;
    }
}

// 对照：非 960 机型，子通信域跨多个超节点时也不限制，每个对端的 2 条链路都保留
TEST_F(CalcChannelRequestNhrTest, Non960SubCommAcrossSuperPodsKeepsAllLinks)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(Run(channels, HcclDevType::DEV_TYPE_950, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3}, 2u), HCCL_SUCCESS);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 2u) << "remoteRank " << item.first;
    }
}

// AICPU_TS 引擎且 UB 多通道复制 2 份：子通信域跨 2 个超节点时，复制之后仍然每个对端只保留 1 条通道
TEST_F(CalcChannelRequestNhrTest, AicpuTsMultiChannelAcrossSuperPodsKeepsOneChannelPerPeer)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3}, 2u,
            CommEngine::COMM_ENGINE_AICPU_TS, 2u),
        HCCL_SUCCESS);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 1u) << "remoteRank " << item.first;
    }
}

// 对照：AICPU_TS 引擎且 UB 多通道复制 2 份，子通信域只在本超节点内时不限制，每个对端是 2 条链路乘以 2 份
TEST_F(CalcChannelRequestNhrTest, AicpuTsMultiChannelInsideOneSuperPodKeepsDuplicatedChannels)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3}, {0, 1, 2, 3}, 2u, CommEngine::COMM_ENGINE_AICPU_TS,
            2u),
        HCCL_SUCCESS);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 3u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 4u) << "remoteRank " << item.first;
    }
}

// ranktable 只配服务器层和第 3 层(没有超节点层)时，取服务器之上最低的一层判断是否跨超节点
TEST_F(CalcChannelRequestNhrTest, SuperPodLayerIsTheLowestLayerAboveServer)
{
    g_rankGraph.netLayers = {0, 3};
    g_rankGraph.ranksByLayer = {{ops_hccl::SERVER_NET_LAYER, {0}}, {3, {0, 1, 2, 3}}};
    for (u32 peer = 1; peer < RANK_SIZE_8; peer++) {
        g_rankGraph.links[{3, peer}] = std::vector<CommLink>(2u, MakeLink());
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_8;
    topoInfo.deviceType = HcclDevType::DEV_TYPE_960;
    topoInfo.superPodNum = 2;
    topoInfo.netLayerDetails.netLayers = {ops_hccl::SERVER_NET_LAYER, 3};
    // 生产代码里 netInstNumOfLayer 按网络层号索引(按最高层号 resize)，层 3 的实例数放在下标 3
    topoInfo.netLayerDetails.netInstNumOfLayer = {RANK_SIZE_8, 0, 0, 2};
    topoInfo.netLayerDetails.netLayerNum = topoInfo.netLayerDetails.netLayers.size();
    const std::vector<std::vector<u32>> subCommRanks{{0, 1, 2, 3, 4, 5, 6, 7}};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subCommRanks, channels), HCCL_SUCCESS);
    EXPECT_EQ(g_rankGraph.lastRanksLayer, 3u);
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 1u) << "remoteRank " << item.first;
    }
}

// 服务器之上有 1 和 3 两层时取最低的 1 层(而不是 3 层)：按 1 层的成员判断是否跨超节点
TEST_F(CalcChannelRequestNhrTest, SuperPodLayerIsTheLowestAmongMultipleCandidates)
{
    g_rankGraph.netLayers = {0, 1, 3};
    g_rankGraph.ranksByLayer = {{ops_hccl::SERVER_NET_LAYER, {0}}, {1, {0, 1, 2, 3}}, {3, {0, 1, 2, 3, 4, 5, 6, 7}}};
    for (u32 peer = 1; peer < RANK_SIZE_8; peer++) {
        g_rankGraph.links[{1, peer}] = std::vector<CommLink>(2u, MakeLink());
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_8;
    topoInfo.deviceType = HcclDevType::DEV_TYPE_960;
    topoInfo.superPodNum = 2;
    topoInfo.netLayerDetails.netLayers = {ops_hccl::SERVER_NET_LAYER, ops_hccl::POD_NET_LAYER, 3};
    topoInfo.netLayerDetails.netInstNumOfLayer = {RANK_SIZE_8, 2, 0, 2};
    topoInfo.netLayerDetails.netLayerNum = topoInfo.netLayerDetails.netLayers.size();
    const std::vector<std::vector<u32>> subCommRanks{{0, 1, 2, 3, 4, 5, 6, 7}};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subCommRanks, channels), HCCL_SUCCESS);
    EXPECT_EQ(g_rankGraph.lastRanksLayer, ops_hccl::POD_NET_LAYER); // 取最低的 1 层, 不是 3 层
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 1u) << "remoteRank " << item.first; // 按 1 层成员(0-3)判断, 子通信域跨超节点
    }
}

// rank graph 查询成功却返回空的成员列表：按参数错误返回，不能当作不跨超节点而跳过限制
TEST_F(CalcChannelRequestNhrTest, EmptyRanksFromRankGraphReturnsParaError)
{
    g_rankGraph.emptyRanksByLayer = true;
    std::vector<HcclChannelDesc> channels;
    EXPECT_EQ(Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3}, 2u), HCCL_E_PARA);
}

// rank graph 查询成员列表失败：错误码原样透传，不能当作不跨超节点而跳过限制
TEST_F(CalcChannelRequestNhrTest, RankGraphQueryFailsPropagatesError)
{
    g_rankGraph.ranksByLayerRet = HCCL_E_INTERNAL;
    std::vector<HcclChannelDesc> channels;
    EXPECT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3}, 2u), HCCL_E_INTERNAL);
    EXPECT_TRUE(channels.empty());
}

// 查询成功但成员列表里有重复的 rank：按参数错误返回
TEST_F(CalcChannelRequestNhrTest, DuplicatedRanksFromRankGraphReturnsParaError)
{
    std::vector<HcclChannelDesc> channels;
    EXPECT_EQ(Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 0, 1, 2, 3}, 2u), HCCL_E_PARA);
    EXPECT_TRUE(channels.empty());
}

// 查询成功但成员列表里有超出通信域 rank 数的值：按参数错误返回
TEST_F(CalcChannelRequestNhrTest, OutOfRangeRanksFromRankGraphReturnsParaError)
{
    std::vector<HcclChannelDesc> channels;
    EXPECT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, RANK_SIZE_8}, 2u),
        HCCL_E_PARA);
    EXPECT_TRUE(channels.empty());
}

// 查询成功但成员列表里没有本 rank(本 rank 一定在本超节点里)：按参数错误返回
TEST_F(CalcChannelRequestNhrTest, RanksWithoutMyRankReturnsParaError)
{
    std::vector<HcclChannelDesc> channels;
    EXPECT_EQ(Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0, 1, 2, 3, 4, 5, 6, 7}, {1, 2, 3}, 2u), HCCL_E_PARA);
    EXPECT_TRUE(channels.empty());
}

// 960 上网络层只有服务器层(服务器层之上没有别的网络层)：不查询成员列表也不限制通道数，每个对端的链路都保留
TEST_F(CalcChannelRequestNhrTest, NoLayerAboveServerOn960KeepsAllLinks)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(
        Run(channels, HcclDevType::DEV_TYPE_960, 1u, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3}, 2u,
            CommEngine::COMM_ENGINE_AICPU, 1u, true),
        HCCL_SUCCESS);
    EXPECT_EQ(g_rankGraph.lastRanksLayer, 0xFFFFFFFFu); // 没有超节点层，不应查询成员列表
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 2u) << "remoteRank " << item.first;
    }
}

// netLayers={0,2}(没有超节点层的稀疏集合)：取服务器之上最低的第 2 层当超节点层，
// 该层成员覆盖整个通信域时不限制通道数(与 ResolveRailNetLayer 的口径一致：无层 1 时第 2 层不是轨层)
TEST_F(CalcChannelRequestNhrTest, SparseLayersUseLowestAboveServerWhenCoveringAll)
{
    g_rankGraph.netLayers = {0, 2};
    g_rankGraph.ranksByLayer = {{ops_hccl::SERVER_NET_LAYER, {0}}, {2, {0, 1, 2, 3, 4, 5, 6, 7}}};
    for (u32 peer = 1; peer < RANK_SIZE_8; peer++) {
        g_rankGraph.links[{2, peer}] = std::vector<CommLink>(2u, MakeLink());
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_8;
    topoInfo.deviceType = HcclDevType::DEV_TYPE_960;
    topoInfo.superPodNum = 1;
    topoInfo.netLayerDetails.netLayers = {ops_hccl::SERVER_NET_LAYER, 2};
    topoInfo.netLayerDetails.netInstNumOfLayer = {RANK_SIZE_8, 0, 1};
    topoInfo.netLayerDetails.netLayerNum = topoInfo.netLayerDetails.netLayers.size();
    const std::vector<std::vector<u32>> subCommRanks{{0, 1, 2, 3, 4, 5, 6, 7}};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subCommRanks, channels), HCCL_SUCCESS);
    EXPECT_EQ(g_rankGraph.lastRanksLayer, 2u); // 查询的是第 2 层
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 2u) << "remoteRank " << item.first; // 成员都在一层里, 不限制
    }
}

// netLayers={0,2,3}(无超节点层)：同样取最低的第 2 层，按该层成员判断并限制到 1 条
TEST_F(CalcChannelRequestNhrTest, SparseLayersUseLowestAboveServerWhenCrossing)
{
    g_rankGraph.netLayers = {0, 2, 3};
    g_rankGraph.ranksByLayer = {{ops_hccl::SERVER_NET_LAYER, {0}}, {2, {0, 1, 2, 3}}, {3, {0, 1, 2, 3, 4, 5, 6, 7}}};
    for (u32 peer = 1; peer < RANK_SIZE_8; peer++) {
        g_rankGraph.links[{2, peer}] = std::vector<CommLink>(2u, MakeLink());
    }
    ops_hccl::OpParam param{};
    param.engine = CommEngine::COMM_ENGINE_AICPU;
    ops_hccl::TopoInfoWithNetLayerDetails topoInfo{};
    topoInfo.userRank = 0;
    topoInfo.userRankSize = RANK_SIZE_8;
    topoInfo.deviceType = HcclDevType::DEV_TYPE_960;
    topoInfo.superPodNum = 2;
    topoInfo.netLayerDetails.netLayers = {ops_hccl::SERVER_NET_LAYER, 2, 3};
    topoInfo.netLayerDetails.netInstNumOfLayer = {RANK_SIZE_8, 0, 2, 1};
    topoInfo.netLayerDetails.netLayerNum = topoInfo.netLayerDetails.netLayers.size();
    const std::vector<std::vector<u32>> subCommRanks{{0, 1, 2, 3, 4, 5, 6, 7}};
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(ops_hccl::CalcChannelRequestNhr(nullptr, param, &topoInfo, subCommRanks, channels), HCCL_SUCCESS);
    EXPECT_EQ(g_rankGraph.lastRanksLayer, 2u); // 取最低的第 2 层, 不是最高的第 3 层
    const auto perPeer = ChannelsPerPeer(channels);
    ASSERT_EQ(perPeer.size(), 5u);
    for (const auto& item : perPeer) {
        EXPECT_EQ(item.second, 1u) << "remoteRank " << item.first; // 按第 2 层成员判断, 子通信域跨层, 限制到 1 条
    }
}

// 单 rank 子通信域：没有对端、不建链，也不查询超节点的成员列表(复合执行器会退化出这类子分组)
TEST_F(CalcChannelRequestNhrTest, SingleRankSubCommSkipsSuperPodQuery)
{
    std::vector<HcclChannelDesc> channels;
    ASSERT_EQ(Run(channels, HcclDevType::DEV_TYPE_960, 2u, {0}, {0, 1, 2, 3}, 2u), HCCL_SUCCESS);
    EXPECT_TRUE(channels.empty());
    EXPECT_EQ(g_rankGraph.lastRanksLayer, 0xFFFFFFFFu); // 单 rank 不应查询成员列表
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "selection_stub.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include "channel.h"
#include "ins_temp_all_gather_nhr_dual.h"
#include "hccl_res_dl.h"

using namespace ops_hccl;
using ops_hccl_experimental::InsTempAllGatherNHRDual;

namespace {
struct RankGraph {
    uint32_t localRank = 0;
    uint32_t rankNum = 64;
    std::vector<uint32_t> layers{0, 1};
    std::map<std::pair<uint32_t, uint32_t>, std::vector<CommLink>> links;
    std::vector<uint32_t> instances{0};
    std::vector<EndpointDesc> endpoints;
    uint32_t multiChannelNum = 1;
    bool failDieInfo = false;
};
thread_local RankGraph graph;

std::set<uint32_t> Peers(uint32_t rank, uint32_t servers = 16)
{
    std::set<uint32_t> peers;
    for (bool inter : {false, true}) {
        for (uint32_t step = 0;
             step < (inter ? InsTempAllGatherNHRDual::GetInterStepNum(servers) : InsTempAllGatherNHRDual::INTRA_STEPS);
             ++step) {
            InsTempAllGatherNHRDual::RackStepInfo plan;
            EXPECT_TRUE(InsTempAllGatherNHRDual::GetRackStepInfo(rank / 8, 0, inter, step, plan, servers));
            peers.insert(plan.sendRank * 8 + rank % 8);
            peers.insert(plan.recvRank * 8 + rank % 8);
        }
    }
    return peers;
}

CommLink Link(uint32_t rank, uint32_t peer, uint32_t layer, uint32_t die, uint32_t weight)
{
    CommLink link{};
    link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
    auto& src = link.srcEndpointDesc;
    src.protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
    src.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    src.loc.device.devPhyId = rank % 8;
    src.commAddr.type = COMM_ADDR_TYPE_EID;
    src.commAddr.eid[0] = layer;
    src.commAddr.eid[1] = die;
    src.commAddr.eid[2] = weight;
    src.commAddr.eid[5] = 127;
    link.dstEndpointDesc = src;
    link.dstEndpointDesc.loc.device.devPhyId = peer % 8;
    return link;
}

void SetupRankGraph(uint32_t rank, uint32_t servers = 16)
{
    graph = RankGraph{};
    graph.localRank = rank;
    graph.rankNum = servers * 8;
    const uint32_t die = 10 + (rank % 8) * 2;
    for (uint32_t peer : Peers(rank, servers)) {
        graph.links[{0, peer}] = {Link(rank, peer, 0, die, 8)};
        graph.links[{1, peer}] = {Link(rank, peer, 1, die, 6), Link(rank, peer, 1, die + 1, 2)};
    }
}

OpParam Param()
{
    OpParam param{};
    param.opType = HCCL_CMD_ALLGATHER;
    param.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    param.DataDes.dataType = HCCL_DATA_TYPE_FP32;
    param.DataDes.count = 256;
    return param;
}

TopoInfoWithNetLayerDetails Topology(uint32_t rank, uint32_t servers = 16)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRank = rank;
    topo.userRankSize = servers * 8;
    topo.serverNum = servers;
    topo.level0Topo = Level0Shape::MESH_1D;
    topo.netLayerDetails.instSizeListOfLayer = {std::vector<u32>(servers, 8), {topo.userRankSize}};
    return topo;
}

std::vector<std::vector<uint32_t>> Group(uint32_t rank, uint32_t servers = 16)
{
    std::vector<uint32_t> ranks;
    for (uint32_t server = 0; server < servers; ++server) {
        ranks.push_back(server * 8 + rank % 8);
    }
    return {ranks};
}

std::map<uint32_t, std::vector<ChannelInfo>> Metadata(uint32_t rank, const AlgResourceRequest& request)
{
    std::map<uint32_t, std::vector<ChannelInfo>> result;
    for (const auto& desc : request.channels.at(0)) {
        ChannelInfo channel{};
        channel.remoteRank = desc.remoteRank;
        channel.protocol = desc.channelProtocol;
        EXPECT_EQ(
            HcclRankGraphGetEndpointInfo(
                nullptr, rank, &desc.localEndpoint, ENDPOINT_ATTR_DIE_ID, sizeof(channel.dieId), &channel.dieId),
            HCCL_SUCCESS);
        EXPECT_EQ(
            HcclRankGraphGetEndpointInfo(
                nullptr, rank, &desc.localEndpoint, ENDPOINT_ATTR_BW_COEFF, sizeof(channel.portGroupSize),
                &channel.portGroupSize),
            HCCL_SUCCESS);
        result[desc.remoteRank].push_back(channel);
    }
    return result;
}
// Faults modify the public RankGraph responses; native NHR still chooses the actual channels.
void SetupResourceFault(uint32_t ranksPerServer, uint32_t fault)
{
    SetupRankGraph(0);
    auto links = graph.links;
    graph.links.clear();
    for (const auto& entry : links) {
        graph.links[{entry.first.first, entry.first.second / 8 * ranksPerServer}] = entry.second;
    }
    auto target = std::find_if(graph.links.begin(), graph.links.end(), [](const auto& entry) {
        return entry.first.first == 1;
    });
    if (fault == 1) {
        target->second.resize(1);
    } else if (fault == 2) {
        for (auto& entry : graph.links) {
            entry.second.resize(1);
        }
        graph.multiChannelNum = 2;
    } else if (fault == 3) {
        target->second[0].srcEndpointDesc.commAddr.eid[2] = 4;
        target->second[0].dstEndpointDesc.commAddr.eid[2] = 4;
    } else if (fault == 4) {
        graph.failDieInfo = true;
    } else if (fault == 5) {
        graph.multiChannelNum = 2;
    } else if (fault == 6) {
        target->second[0].srcEndpointDesc.commAddr.eid[2] = 0;
        target->second[0].dstEndpointDesc.commAddr.eid[2] = 0;
    } else if (fault == 7) {
        for (auto& link : target->second) {
            link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_ROCE;
        }
    }
}
} // namespace

void SetupSelectionRankGraph(uint32_t ranks, uint32_t servers, uint32_t rank, uint32_t fault)
{
    graph = RankGraph{};
    graph.localRank = rank;
    graph.rankNum = ranks;
    const uint32_t ranksPerServer = ranks / servers;
    const uint32_t die = 10 + rank % ranksPerServer * 2;
    for (uint32_t peer = 0; peer < ranks; ++peer) {
        if (peer == rank) {
            continue;
        }
        const bool sameServer = rank / ranksPerServer == peer / ranksPerServer;
        if (sameServer) {
            graph.links[{0, peer}] = {Link(rank, peer, 0, die, 8)};
        }
        auto& links = graph.links[{1, peer}];
        links = {Link(rank, peer, 1, die, 6), Link(rank, peer, 1, die + 1, 2)};
        if (fault == 1) {
            links.resize(1);
        } else if (fault == 4 && peer == (rank + ranksPerServer) % ranks) {
            links[0].srcEndpointDesc.commAddr.eid[2] = 4;
            links[0].dstEndpointDesc.commAddr.eid[2] = 4;
        } else if (fault == 2 || (fault == 3 && sameServer)) {
            for (auto& link : links) {
                link.linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_UBOE;
                link.srcEndpointDesc.protocol = CommProtocol::COMM_PROTOCOL_UBOE;
                link.dstEndpointDesc.protocol = CommProtocol::COMM_PROTOCOL_UBOE;
            }
        }
    }
}

// Mock only the public topology/config boundary; channel selection and NHR CalcRes are production code.
extern "C" HcclResult HcclRankGraphGetLayers(HcclComm, uint32_t** layers, uint32_t* count)
{
    *layers = graph.layers.data();
    *count = graph.layers.size();
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclRankGraphGetRanksByLayer(HcclComm, uint32_t, uint32_t** ranks, uint32_t* count)
{
    // 服务器之上那一层上本 rank 所在网络实例的成员：让全部 rank 都在同一个实例里(不跨超节点)。
    // 个数取 RankGraph 里配置的 rank 数(各 setup 按用例的通信域规模设置)，覆盖用到的最大 rank
    static thread_local std::vector<uint32_t> allRanks;
    allRanks.resize(graph.rankNum);
    for (uint32_t rank = 0; rank < graph.rankNum; ++rank) {
        allRanks[rank] = rank;
    }
    *ranks = allRanks.data();
    *count = graph.rankNum;
    return HCCL_SUCCESS;
}
extern "C" HcclResult
HcclRankGraphGetLinks(HcclComm, uint32_t layer, uint32_t, uint32_t peer, CommLink** links, uint32_t* count)
{
    auto& list = graph.links[{layer, peer}];
    *links = list.data();
    *count = list.size();
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclRankGraphGetEndpointInfo(
    HcclComm, uint32_t rank, const EndpointDesc* endpoint, EndpointAttr attr, uint32_t size, void* value)
{
    if (rank != graph.localRank) {
        return HCCL_E_NOT_FOUND;
    }
    if (size != sizeof(uint32_t)) {
        return HCCL_E_PARA;
    }
    if (attr == ENDPOINT_ATTR_DIE_ID) {
        if (graph.failDieInfo) {
            return HCCL_E_NOT_SUPPORT;
        }
        *static_cast<uint32_t*>(value) = endpoint->commAddr.eid[1];
    } else if (attr == ENDPOINT_ATTR_BW_COEFF) {
        *static_cast<uint32_t*>(value) = endpoint->commAddr.eid[2];
    } else {
        return HCCL_E_NOT_SUPPORT;
    }
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclRankGraphGetTopoInstsByLayer(HcclComm, uint32_t layer, uint32_t** instances, uint32_t* count)
{
    graph.instances = {layer};
    *instances = graph.instances.data();
    *count = 1;
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclRankGraphGetEndpointNum(HcclComm, uint32_t layer, uint32_t, uint32_t* count)
{
    graph.endpoints.clear();
    for (const auto& entry : graph.links) {
        if (entry.first.first == layer) {
            for (const auto& link : entry.second) {
                graph.endpoints.push_back(link.srcEndpointDesc);
            }
        }
    }
    *count = graph.endpoints.size();
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclRankGraphGetEndpointDesc(HcclComm, uint32_t, uint32_t, uint32_t* count, EndpointDesc* desc)
{
    *count = std::min(*count, static_cast<uint32_t>(graph.endpoints.size()));
    std::copy_n(graph.endpoints.begin(), *count, desc);
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclRankGraphGetTopoType(HcclComm, uint32_t layer, uint32_t, CommTopo* type)
{
    *type = layer == 0 ? CommTopo::COMM_TOPO_1DMESH : CommTopo::COMM_TOPO_CLOS;
    return HCCL_SUCCESS;
}
namespace ops_hccl {
HcclResult GetUbMultiChannelNum(HcclComm, u32& count)
{
    count = graph.multiChannelNum;
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

TEST(AllGatherNHRDualTopology, NativeNhrPreservesBothDiesInsteadOfLowerLayerSingleLink)
{
    for (uint32_t rank : {0U, 4U, 8U, 64U, 127U}) {
        SetupRankGraph(rank);
        auto param = Param();
        auto topo = Topology(rank);
        const auto expectedPeers = Peers(rank);
        std::vector<uint32_t> connected(expectedPeers.begin(), expectedPeers.end());
        connected.push_back(rank);
        std::vector<HcclChannelDesc> legacy;
        ASSERT_EQ(CalcChannelRequestMeshClosMultiJetty(nullptr, param, &topo, {connected}, legacy), HCCL_SUCCESS);
        ASSERT_EQ(legacy.size(), expectedPeers.size());
        for (const auto& channel : legacy) {
            EXPECT_EQ(channel.localEndpoint.commAddr.eid[0], 0);
        }
        InsTempAllGatherNHRDual alg(param, rank, Group(rank));
        AlgResourceRequest request;
        ASSERT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.channels.size(), 1U);
        ASSERT_EQ(request.channels[0].size(), 2 * expectedPeers.size());
        std::set<uint32_t> actualPeers;
        for (const auto& channel : request.channels[0]) {
            actualPeers.insert(channel.remoteRank);
            EXPECT_EQ(channel.localEndpoint.commAddr.eid[0], 1);
            EXPECT_EQ(channel.remoteEndpoint.commAddr.eid[0], 1);
            EXPECT_EQ(channel.notifyNum, NORMAL_NOTIFY_NUM);
        }
        EXPECT_EQ(actualPeers, expectedPeers);
        const auto metadata = Metadata(rank, request);
        for (const auto& peer : metadata) {
            ASSERT_EQ(peer.second.size(), 2U);
            EXPECT_NE(peer.second[0].dieId, peer.second[1].dieId);
            EXPECT_EQ(peer.second[0].portGroupSize, 6U);
            EXPECT_EQ(peer.second[1].portGroupSize, 2U);
        }
        ASSERT_EQ(alg.SetchannelsPerRank(metadata), HCCL_SUCCESS);
        EXPECT_EQ(alg.GetThreadNum(), 8U);
        EXPECT_EQ(request.slaveThreadNum, 7U);
        EXPECT_EQ(request.notifyNumOnMainThread, 8U);
        EXPECT_EQ(request.notifyNumPerThread, (std::vector<u32>(7, 2)));
    }
}

TEST(AllGatherNHRDualTopology, PeerChannelsFollowNativeNhrAcrossTopologyBranches)
{
    for (auto shape : {Level0Shape::MESH_1D, Level0Shape::MESH_1D_CLOS}) {
        for (bool pcieMix : {false, true}) {
            SCOPED_TRACE(static_cast<uint32_t>(shape));
            SCOPED_TRACE(pcieMix);
            SetupRankGraph(0);
            graph.layers = {1};
            auto param = Param();
            auto topo = Topology(0);
            topo.level0Topo = shape;
            topo.level0PcieMix = pcieMix;
            InsTempAllGatherNHR native(param, 0, {{0, 64}});
            AlgResourceRequest expected;
            ASSERT_EQ(native.CalcRes(nullptr, param, &topo, expected), HCCL_SUCCESS);
            ASSERT_EQ(expected.channels.size(), 1U);
            ASSERT_EQ(expected.channels[0].size(), 2U);
            InsTempAllGatherNHRDual alg(param, 0, Group(0));
            std::vector<HcclChannelDesc> actual;
            ASSERT_EQ(alg.CalcPeerChannels(nullptr, param, &topo, 64, actual), HCCL_SUCCESS);
            ASSERT_EQ(actual.size(), expected.channels[0].size());
            for (size_t i = 0; i < actual.size(); ++i) {
                const auto& reference = expected.channels[0][i];
                EXPECT_EQ(actual[i].remoteRank, reference.remoteRank);
                EXPECT_EQ(actual[i].channelProtocol, reference.channelProtocol);
                EXPECT_EQ(actual[i].notifyNum, reference.notifyNum);
                EXPECT_TRUE(std::equal(
                    std::begin(actual[i].localEndpoint.commAddr.eid), std::end(actual[i].localEndpoint.commAddr.eid),
                    std::begin(reference.localEndpoint.commAddr.eid)));
                EXPECT_TRUE(std::equal(
                    std::begin(actual[i].remoteEndpoint.commAddr.eid), std::end(actual[i].remoteEndpoint.commAddr.eid),
                    std::begin(reference.remoteEndpoint.commAddr.eid)));
            }
        }
    }
}

TEST(AllGatherNHRDualTopology, UsesLocalMetadataWhenRemoteEndpointAttributesAreUnavailable)
{
    SetupRankGraph(0);
    const auto& remote = graph.links.at({1, 64})[0].dstEndpointDesc;
    uint32_t weight = 0;
    ASSERT_EQ(
        HcclRankGraphGetEndpointInfo(nullptr, 64, &remote, ENDPOINT_ATTR_BW_COEFF, sizeof(weight), &weight),
        HCCL_E_NOT_FOUND);
    auto param = Param();
    auto topo = Topology(0);
    InsTempAllGatherNHRDual alg(param, 0, Group(0));
    AlgResourceRequest request;
    EXPECT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
    EXPECT_EQ(request.slaveThreadNum, 7U);
}

TEST(AllGatherNHRDualTopology, RejectsNonUbNativeChannels)
{
    for (auto protocol : {CommProtocol::COMM_PROTOCOL_PCIE, CommProtocol::COMM_PROTOCOL_UBOE}) {
        SetupRankGraph(0);
        for (auto& link : graph.links.at({1, 64})) {
            link.linkAttr.linkProtocol = protocol;
            link.srcEndpointDesc.protocol = protocol;
            link.dstEndpointDesc.protocol = protocol;
        }
        auto param = Param();
        auto topo = Topology(0);
        InsTempAllGatherNHR native(param, 0, {{0, 64}});
        AlgResourceRequest request;
        ASSERT_EQ(native.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.channels[0].size(), 2U);
        ASSERT_EQ(request.channels[0][0].channelProtocol, protocol);
        InsTempAllGatherNHRDual alg(param, 0, Group(0));
        request = {};
        EXPECT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_E_NOT_SUPPORT);
        EXPECT_TRUE(request.channels.empty());
    }
}

TEST(AllGatherNHRDualTopology, ProtocolAllowlistCoversNhrAndMeshChannels)
{
    InsTempAllGatherNHRDual alg(Param(), 0, Group(0));
    HcclChannelDesc channel{};
    for (auto protocol :
         {CommProtocol::COMM_PROTOCOL_UB_CTP, CommProtocol::COMM_PROTOCOL_UB_MEM, CommProtocol::COMM_PROTOCOL_PCIE,
          CommProtocol::COMM_PROTOCOL_ROCE, CommProtocol::COMM_PROTOCOL_UBOE,
#if CANN_VERSION_NUM >= CANN_VERSION(9, 2, 0)
          CommProtocol::COMM_PROTOCOL_UB_RTP,
#endif
          CommProtocol::COMM_PROTOCOL_RESERVED}) {
        channel.channelProtocol = protocol;
        for (bool allowUbMem : {false, true}) {
            const bool supported = protocol == CommProtocol::COMM_PROTOCOL_UB_CTP
                                   || (allowUbMem && protocol == CommProtocol::COMM_PROTOCOL_UB_MEM);
            EXPECT_EQ(alg.ValidateUbChannels({channel}, allowUbMem), supported ? HCCL_SUCCESS : HCCL_E_NOT_SUPPORT);
        }
    }
}

TEST(AllGatherNHRDualTopology, RejectsMissingDieAndFilteredPeer)
{
    auto param = Param();
    auto topo = Topology(0);
    for (bool filtered : {false, true}) {
        SetupRankGraph(0);
        graph.links[{1, 64}].resize(1);
        if (filtered) {
            graph.links[{1, 64}][0].linkAttr.linkProtocol = CommProtocol::COMM_PROTOCOL_ROCE;
        }
        InsTempAllGatherNHRDual alg(param, 0, Group(0));
        AlgResourceRequest request;
        const auto result = alg.CalcRes(nullptr, param, &topo, request);
        if (filtered) {
            // Before CANN 9.2, native NHR rejects ROCE while choosing the protocol, before filtering.
            EXPECT_NE(result, HCCL_SUCCESS);
        } else {
            EXPECT_EQ(result, HCCL_E_NOT_SUPPORT);
        }
    }
    SetupRankGraph(0);
    graph.links[{1, 64}][1].srcEndpointDesc.commAddr.eid[1] = 10;
    InsTempAllGatherNHRDual alg(param, 0, Group(0));
    AlgResourceRequest request;
    EXPECT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_E_NOT_SUPPORT);
}

TEST(AllGatherNHRDualTopology, RejectsSingleDieEvenWhenDuplicatedIntoTwoChannels)
{
    SetupRankGraph(0);
    graph.multiChannelNum = 2;
    for (auto& entry : graph.links) {
        entry.second.resize(1);
    }
    auto param = Param();
    auto topo = Topology(0);
    InsTempAllGatherNHRDual alg(param, 0, Group(0));
    AlgResourceRequest request;
    EXPECT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_E_NOT_SUPPORT);
    EXPECT_TRUE(request.channels.empty());
    EXPECT_EQ(request.slaveThreadNum, 0U);
}

TEST(AllGatherNHRDualTopology, ValidatesNativeChannelsBeforeAllocatingResources)
{
    for (uint32_t ranksPerServer : {1U, 8U}) {
        auto param = Param();
        auto topo = Topology(0);
        topo.userRankSize = topo.serverNum * ranksPerServer;
        topo.netLayerDetails.instSizeListOfLayer[POD_NET_LAYER] = {topo.userRankSize};
        auto group = Group(0);
        for (auto& rank : group[0]) {
            rank = rank / 8 * ranksPerServer;
        }
        for (uint32_t fault = 0; fault <= 7; ++fault) {
            SCOPED_TRACE(ranksPerServer);
            SCOPED_TRACE(fault);
            SetupResourceFault(ranksPerServer, fault);
            InsTempAllGatherNHRDual alg(param, 0, group);
            AlgResourceRequest request;
            const auto result = alg.CalcRes(nullptr, param, &topo, request);
            if (fault == 0 || fault == 5) {
                EXPECT_EQ(result, HCCL_SUCCESS);
                EXPECT_EQ(request.slaveThreadNum, fault == 0 ? 7U : 15U);
            } else {
                EXPECT_NE(result, HCCL_SUCCESS);
                EXPECT_TRUE(request.channels.empty());
                EXPECT_EQ(request.slaveThreadNum, 0U);
            }
        }
    }
}

TEST(AllGatherNHRDualTopology, RejectsUnknownDieAndInconsistentPeerLayouts)
{
    auto param = Param();
    auto topo = Topology(0);
    for (uint32_t mutation = 0; mutation < 6; ++mutation) {
        SetupRankGraph(0);
        auto& peer = graph.links.at({1, 64});
        if (mutation == 0) {
            peer.pop_back();
        }
        if (mutation == 1) {
            std::swap(peer[0], peer[1]);
        }
        if (mutation == 2) {
            peer[0].srcEndpointDesc.commAddr.eid[2] = 2;
            peer[0].dstEndpointDesc.commAddr.eid[2] = 2;
        }
        if (mutation == 3) {
            graph.failDieInfo = true;
        }
        if (mutation == 4) {
            peer[1].srcEndpointDesc.commAddr.eid[1] = peer[0].srcEndpointDesc.commAddr.eid[1];
        }
        if (mutation == 5) {
            peer[0].srcEndpointDesc.commAddr.eid[2] = 0;
            peer[0].dstEndpointDesc.commAddr.eid[2] = 0;
        }
        InsTempAllGatherNHRDual alg(param, 0, Group(0));
        AlgResourceRequest request;
        EXPECT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_E_NOT_SUPPORT) << mutation;
        EXPECT_TRUE(request.channels.empty());
        EXPECT_EQ(request.slaveThreadNum, 0U);
    }
}

TEST(AllGatherNHRDualTopology, PreservesNativeMultiJettyChannelsAcrossBothDies)
{
    SetupRankGraph(0);
    graph.multiChannelNum = 2;
    auto param = Param();
    auto topo = Topology(0);
    InsTempAllGatherNHRDual alg(param, 0, Group(0));
    AlgResourceRequest request;
    ASSERT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
    // Execution constructs a new template and restores the cached channels through native NHR.
    InsTempAllGatherNHRDual restored(param, 0, Group(0));
    ASSERT_EQ(restored.SetchannelsPerRank(Metadata(0, request)), HCCL_SUCCESS);
    AlgResourceRequest restoredRequest;
    ASSERT_EQ(restored.GetRes(restoredRequest), HCCL_SUCCESS);
    EXPECT_EQ(restored.GetThreadNum(), 16U);
    EXPECT_EQ(restoredRequest.slaveThreadNum, request.slaveThreadNum);
    EXPECT_EQ(restoredRequest.notifyNumPerThread, request.notifyNumPerThread);
    EXPECT_EQ(restoredRequest.notifyNumOnMainThread, request.notifyNumOnMainThread);
    EXPECT_EQ(request.slaveThreadNum, 15U);
}

TEST(AllGatherNHRDualTopology, FourRacksAllocateAllPeersAndEightThreads)
{
    constexpr uint32_t servers = 4 * InsTempAllGatherNHRDual::SERVERS_PER_RACK;
    constexpr uint32_t ranksPerRack = 8 * InsTempAllGatherNHRDual::SERVERS_PER_RACK;
    for (uint32_t rank : {0U, 4U, ranksPerRack, 2 * ranksPerRack, 3 * ranksPerRack, 4 * ranksPerRack - 1}) {
        SetupRankGraph(rank, servers);
        auto param = Param();
        auto topo = Topology(rank, servers);
        const auto peers = Peers(rank, servers);
        ASSERT_EQ(peers.size(), 2 * InsTempAllGatherNHRDual::INTRA_STEPS + 2);
        EXPECT_EQ(
            std::count_if(
                peers.begin(), peers.end(),
                [rank](uint32_t peer) {
                    return peer / ranksPerRack != rank / ranksPerRack;
                }),
            3);
        InsTempAllGatherNHRDual alg(param, rank, Group(rank, servers));
        AlgResourceRequest request;
        ASSERT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
        ASSERT_EQ(request.channels.size(), 1U);
        ASSERT_EQ(request.channels[0].size(), 2 * peers.size());
        const auto metadata = Metadata(rank, request);
        ASSERT_EQ(metadata.size(), peers.size());
        for (uint32_t peer : peers) {
            ASSERT_EQ(metadata.count(peer), 1U);
            EXPECT_EQ(metadata.at(peer).size(), 2U);
        }
        ASSERT_EQ(alg.SetchannelsPerRank(metadata), HCCL_SUCCESS);
        EXPECT_EQ(alg.GetThreadNum(), 8U);
        EXPECT_EQ(request.slaveThreadNum, 7U);
    }
}

TEST(AllGatherNHRDualTopology, TwoToSixteenRacksAllocateAllNhrPeersOnBothDies)
{
    constexpr uint32_t ranksPerRack = 8 * InsTempAllGatherNHRDual::SERVERS_PER_RACK;
    for (uint32_t racks = 2; racks <= 16; ++racks) {
        SCOPED_TRACE(racks);
        std::set<uint32_t> rackOffsets;
        for (uint32_t distance = 1; distance < racks; distance *= 2) {
            rackOffsets.insert(distance);
            rackOffsets.insert(racks - distance);
        }
        const uint32_t servers = racks * InsTempAllGatherNHRDual::SERVERS_PER_RACK;
        for (uint32_t rank : {0U, racks * ranksPerRack - 1}) {
            SetupRankGraph(rank, servers);
            auto param = Param();
            auto topo = Topology(rank, servers);
            InsTempAllGatherNHRDual alg(param, rank, Group(rank, servers));
            AlgResourceRequest request;
            ASSERT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
            ASSERT_EQ(request.channels.size(), 1U);
            const auto metadata = Metadata(rank, request);
            EXPECT_EQ(metadata.size(), 2 * InsTempAllGatherNHRDual::INTRA_STEPS - 1 + rackOffsets.size());
            EXPECT_EQ(request.channels[0].size(), 2 * metadata.size());
            for (uint32_t offset : rackOffsets) {
                const uint32_t peer = ((rank / ranksPerRack + offset) % racks) * ranksPerRack + rank % ranksPerRack;
                EXPECT_EQ(metadata.count(peer), 1U);
            }
            for (const auto& peer : metadata) {
                ASSERT_EQ(peer.second.size(), 2U);
                EXPECT_NE(peer.second[0].dieId, peer.second[1].dieId);
                EXPECT_EQ(peer.second[0].portGroupSize, 6U);
                EXPECT_EQ(peer.second[1].portGroupSize, 2U);
            }
            ASSERT_EQ(alg.SetchannelsPerRank(metadata), HCCL_SUCCESS);
            EXPECT_EQ(alg.GetThreadNum(), 8U);
            EXPECT_EQ(request.slaveThreadNum, 7U);
        }
    }
}

TEST(AllGatherNHRDualTopology, SoleDenseRanksRetainBothDiesAndRackPeers)
{
    for (uint32_t rank : {0U, 7U, 8U, 16U, 23U}) {
        SetupRankGraph(rank * 8, 24);
        graph.localRank = rank;
        graph.rankNum = 24;
        auto oldLinks = graph.links;
        graph.links.clear();
        for (const auto& entry : oldLinks) {
            graph.links[{entry.first.first, entry.first.second / 8}] = entry.second;
        }
        auto group = Group(rank * 8, 24);
        for (auto& peer : group[0]) {
            peer /= 8;
        }
        auto topo = Topology(rank, 24);
        topo.userRankSize = 24;
        topo.netLayerDetails.instSizeListOfLayer[POD_NET_LAYER] = {24};
        auto param = Param();
        InsTempAllGatherNHRDual alg(param, rank, group);
        AlgResourceRequest request;
        ASSERT_EQ(alg.CalcRes(nullptr, param, &topo, request), HCCL_SUCCESS);
        const auto metadata = Metadata(rank, request);
        for (uint32_t peer : Peers(rank * 8, 24)) {
            ASSERT_EQ(metadata.count(peer / 8), 1U);
            ASSERT_EQ(metadata.at(peer / 8).size(), 2U);
        }
        ASSERT_EQ(alg.SetchannelsPerRank(metadata), HCCL_SUCCESS);
        EXPECT_EQ(alg.GetThreadNum(), 8U);
    }
}

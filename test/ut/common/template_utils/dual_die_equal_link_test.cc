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
#include <map>
#include <utility>
#include <vector>
#include "topo_host.h"
#include "hccl_rank_graph_dl.h"

using namespace ops_hccl;

namespace {
std::vector<uint32_t> g_ranks;
std::map<std::pair<uint32_t, uint32_t>, std::vector<CommLink>> g_links;
HcclResult g_getRanksRet = HCCL_SUCCESS;
HcclResult g_getLinksRet = HCCL_SUCCESS;
HcclResult g_getEndpointRet = HCCL_SUCCESS;

CommLink MakeLink(uint32_t die, uint32_t bwCoeff, CommProtocol protocol = COMM_PROTOCOL_UB_MEM)
{
    CommLink link{};
    link.header.version = 1;
    link.linkAttr.linkProtocol = protocol;
    link.srcEndpointDesc.protocol = protocol;
    link.srcEndpointDesc.commAddr.eid[1] = die;
    link.srcEndpointDesc.commAddr.eid[2] = bwCoeff;
    return link;
}

void AddLink(
    uint32_t srcRank, uint32_t dstRank, uint32_t die, uint32_t bwCoeff, CommProtocol protocol = COMM_PROTOCOL_UB_MEM)
{
    g_links[{srcRank, dstRank}].push_back(MakeLink(die, bwCoeff, protocol));
}

TopoInfoWithNetLayerDetails MakeMeshTopo(uint32_t myRank, Level0Shape shape = Level0Shape::MESH_1D)
{
    TopoInfoWithNetLayerDetails topo{};
    topo.userRank = myRank;
    topo.level0Topo = shape;
    topo.level0Symmetric = true;
    return topo;
}

void ResetStub()
{
    g_ranks = {0, 1, 2, 3};
    g_links.clear();
    g_getRanksRet = HCCL_SUCCESS;
    g_getLinksRet = HCCL_SUCCESS;
    g_getEndpointRet = HCCL_SUCCESS;
}

void AddEqualPeerLinks(uint32_t srcRank, uint32_t dstRank, uint32_t dieCount, uint32_t bwCoeff)
{
    for (uint32_t idx = 0; idx < dieCount; ++idx) {
        AddLink(srcRank, dstRank, 0, bwCoeff);
        AddLink(srcRank, dstRank, 1, bwCoeff);
    }
}

void AddAllPairLinks(uint32_t dieCount, uint32_t bwCoeff)
{
    for (uint32_t srcRank : g_ranks) {
        for (uint32_t dstRank : g_ranks) {
            if (srcRank != dstRank) {
                AddEqualPeerLinks(srcRank, dstRank, dieCount, bwCoeff);
            }
        }
    }
}

void SetPeerLinks(uint32_t srcRank, uint32_t dstRank, const std::vector<CommLink>& links)
{
    g_links[{srcRank, dstRank}] = links;
}
} // namespace

extern "C" {
HcclResult HcclRankGraphGetRanksByLayer(HcclComm, uint32_t, uint32_t** ranks, uint32_t* rankNum)
{
    if (g_getRanksRet != HCCL_SUCCESS) {
        return g_getRanksRet;
    }
    *ranks = g_ranks.data();
    *rankNum = static_cast<uint32_t>(g_ranks.size());
    return HCCL_SUCCESS;
}

HcclResult
HcclRankGraphGetLinks(HcclComm, uint32_t, uint32_t srcRank, uint32_t dstRank, CommLink** links, uint32_t* linkNum)
{
    if (g_getLinksRet != HCCL_SUCCESS) {
        return g_getLinksRet;
    }
    auto it = g_links.find({srcRank, dstRank});
    if (it == g_links.end()) {
        *links = nullptr;
        *linkNum = 0;
        return HCCL_SUCCESS;
    }
    *links = it->second.data();
    *linkNum = static_cast<uint32_t>(it->second.size());
    return HCCL_SUCCESS;
}

HcclResult HcclRankGraphGetEndpointInfo(
    HcclComm, uint32_t, const EndpointDesc* endpoint, EndpointAttr attr, uint32_t infoLen, void* info)
{
    if (g_getEndpointRet != HCCL_SUCCESS) {
        return g_getEndpointRet;
    }
    if (endpoint == nullptr || info == nullptr || infoLen != sizeof(uint32_t)) {
        return HCCL_E_PARA;
    }
    if (attr == ENDPOINT_ATTR_DIE_ID) {
        *static_cast<uint32_t*>(info) = endpoint->commAddr.eid[1];
        return HCCL_SUCCESS;
    }
    if (attr == ENDPOINT_ATTR_BW_COEFF) {
        *static_cast<uint32_t*>(info) = endpoint->commAddr.eid[2];
        return HCCL_SUCCESS;
    }
    return HCCL_E_NOT_SUPPORT;
}
}

class DualDieEqualLinkTest : public ::testing::Test {
protected:
    void SetUp() override { ResetStub(); }
};

TEST_F(DualDieEqualLinkTest, AllPeersPortGroupSizeGreaterThanOneReturnsTrue)
{
    AddAllPairLinks(1, 1);
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_TRUE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, SingleLinkPortGroupSizeGreaterThanOneReturnsTrue)
{
    AddAllPairLinks(1, 1);
    SetPeerLinks(0, 2, {MakeLink(0, 2)});
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_TRUE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, PeerPortGroupSizeOneReturnsFalse)
{
    AddAllPairLinks(1, 1);
    SetPeerLinks(0, 2, {MakeLink(0, 1)});
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, NonUbMemLinksIgnoredReturnsFalse)
{
    AddAllPairLinks(1, 1);
    SetPeerLinks(0, 1, {MakeLink(0, 1, COMM_PROTOCOL_PCIE), MakeLink(1, 1, COMM_PROTOCOL_PCIE)});
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, ZeroBwCoeffDegradesToFalse)
{
    AddAllPairLinks(1, 1);
    SetPeerLinks(0, 1, {MakeLink(0, 1), MakeLink(1, 0)});
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, TwoRanksReturnsFalse)
{
    g_ranks = {0, 1};
    AddEqualPeerLinks(0, 1, 1, 1);
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, NonMeshTopoSkipsCheck)
{
    g_getRanksRet = HCCL_E_INTERNAL;
    auto topo = MakeMeshTopo(0, Level0Shape::CLOS);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, RankGraphQueryFailuresDegradeToFalse)
{
    g_getRanksRet = HCCL_E_INTERNAL;
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);

    g_getRanksRet = HCCL_SUCCESS;
    g_getLinksRet = HCCL_E_INTERNAL;
    topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);

    g_getLinksRet = HCCL_SUCCESS;
    AddAllPairLinks(1, 1);
    g_getEndpointRet = HCCL_E_NOT_SUPPORT;
    topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

TEST_F(DualDieEqualLinkTest, EmptyLinksDegradeToFalse)
{
    AddAllPairLinks(1, 1);
    SetPeerLinks(0, 1, {});
    auto topo = MakeMeshTopo(0);
    IsDualDieEqualLink(nullptr, &topo);
    EXPECT_FALSE(topo.isDualDieEqualLink);
}

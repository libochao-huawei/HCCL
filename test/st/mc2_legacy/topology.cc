/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Standalone Host test. Use mc2_adapter include paths/definitions and link
// with -rdynamic -ldl. Only the rank graph and communicator queries are mocked.
#include "adapter.h"
#include "layout.h"
#include <dlfcn.h>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <type_traits>

using namespace mc2_legacy;
namespace {
struct Graph {
    u32 rank;
    std::vector<u32> layers;
    std::vector<std::vector<u32>> ranks;
    std::vector<u32> localMesh;
    CommLink link{};
};
EndpointDesc Endpoint(u32 layer, u32 rank)
{
    EndpointDesc e{};
    e.protocol = layer == 2 ? COMM_PROTOCOL_UBOE : COMM_PROTOCOL_UB_CTP;
    e.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    e.loc.device.devPhyId = rank % 8;
    e.commAddr.type = COMM_ADDR_TYPE_EID;
    e.commAddr.eid[5] = 127; // Default CLOS port for non-isolated channels.
    return e;
}
} // namespace
extern "C" {
HcclResult HcclRankGraphGetLayers(HcclComm comm, u32** layers, u32* n)
{
    auto& g = *static_cast<Graph*>(comm);
    *layers = g.layers.data();
    *n = g.layers.size();
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetRanksByLayer(HcclComm comm, u32 layer, u32** ranks, u32* n)
{
    auto& v = static_cast<Graph*>(comm)->ranks.at(layer);
    *ranks = v.data();
    *n = v.size();
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetTopoInstsByLayer(HcclComm comm, u32 layer, u32** ids, u32* n)
{
    static u32 instances[] = {0, 1};
    *ids = instances;
    *n = layer == 0 && !static_cast<Graph*>(comm)->localMesh.empty() ? 2 : 1;
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetRanksByTopoInst(HcclComm comm, u32 layer, u32 id, u32** ranks, u32* n)
{
    auto& mesh = static_cast<Graph*>(comm)->localMesh;
    if (!layer && !id && !mesh.empty()) {
        *ranks = mesh.data();
        *n = mesh.size();
        return HCCL_SUCCESS;
    }
    return HcclRankGraphGetRanksByLayer(comm, layer, ranks, n);
}
HcclResult HcclRankGraphGetTopoType(HcclComm, u32 layer, u32 id, CommTopo* type)
{
    *type = layer == 0 && id == 0 ? COMM_TOPO_1DMESH : COMM_TOPO_CLOS;
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetEndpointNum(HcclComm, u32, u32, u32* n)
{
    *n = 1;
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetEndpointDesc(HcclComm comm, u32 layer, u32 id, u32* n, EndpointDesc* e)
{
    *n = 1;
    auto& g = *static_cast<Graph*>(comm);
    *e = Endpoint(layer, g.rank);
    if (!layer && !id && !g.localMesh.empty()) {
        e->commAddr.eid[5] = 126;
    }
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetEndpointInfo(HcclComm, u32, const EndpointDesc*, EndpointAttr attr, u32 len, void* info)
{
    if (len != sizeof(u32)) {
        return HCCL_E_PARA;
    }
    *static_cast<u32*>(info) = attr == ENDPOINT_ATTR_BW_COEFF ? 1 : 0;
    return HCCL_SUCCESS;
}
HcclResult HcclRankGraphGetLinks(HcclComm comm, u32 layer, u32 src, u32 dst, CommLink** links, u32* n)
{
    auto& g = *static_cast<Graph*>(comm);
    *links = &g.link;
    *n = 0;
    if (layer >= g.layers.size()) {
        return HCCL_E_PARA;
    }
    const auto& ranks = g.ranks[layer];
    if (std::find(ranks.begin(), ranks.end(), dst) == ranks.end()) {
        return HCCL_SUCCESS;
    }
    g.link.srcEndpointDesc = Endpoint(layer, src);
    g.link.dstEndpointDesc = Endpoint(layer, dst);
    g.link.linkAttr.linkProtocol = g.link.srcEndpointDesc.protocol;
    *n = 1;
    return HCCL_SUCCESS;
}
HcclResult HcclGetRankId(HcclComm comm, u32* rank)
{
    *rank = static_cast<Graph*>(comm)->rank;
    return HCCL_SUCCESS;
}
HcclResult HcclGetHcclBuffer(HcclComm, void** ptr, uint64_t* bytes)
{
    static int token;
    *ptr = &token;
    *bytes = 256ULL << 20;
    return HCCL_SUCCESS;
}
}
namespace {
// Use the released virtual call order, independent of the current HCCL base class.
struct Client910 : Executor {
    virtual int Hierarchy(void*, const Topo910&, Hier910&) = 0;
    virtual int Resources(void*, const Param910&, const void*, const void*, Request&) = 0;
};
struct Client920 : Executor {
    virtual void* Cost(void*, void*, const char*) = 0;
    virtual void* Net(void*) const = 0;
    virtual int Legacy(void*, void*, void*) = 0;
    virtual int Hierarchy(const Topo920&, Hier920&, const void*) = 0;
    virtual int Resources(void*, const Param920&, const void*, const void*, Request920&) = 0;
};
enum class Shape { DEFAULT, MIXED, ASYMMETRIC_L0, ASYMMETRIC_L1 };
struct Case {
    HcclCMDType cmd;
    u32 levels, ranks;
    u64 bytes;
    const char* expected;
    u32 groups;
    bool uboe = false;
    bool forceNhr = false;
    HcclReduceOp reduction = HCCL_REDUCE_SUM;
    Shape shape = Shape::DEFAULT;
};
template <class T>
void Init(Graph& graph, T& t, const Case& c)
{
    t.base.userRank = graph.rank;
    t.base.userRankSize = c.ranks;
    t.base.deviceType = HcclDevType::DEV_TYPE_950;
    t.base.deviceNumPerModule = 8;
    t.base.serverNum = t.base.moduleNum = c.ranks / 8;
    t.topoLevelNums = c.levels;
    t.Level1Nhr = c.forceNhr;
    t.level0Topo = Level0Shape::MESH_1D;
    t.level0MeshType = Level0MeshType::SINGLE_DIE;
    auto& net = t.netLayerDetails;
    net.netLayerNum = c.levels;
    for (u32 l = 0; l < c.levels; ++l) {
        const auto nominal = l + 1 == c.levels ? c.ranks : 8U << l;
        auto& sizes = net.instSizeListOfLayer.emplace_back(c.ranks / nominal, nominal);
        if ((l == 0 && c.shape == Shape::ASYMMETRIC_L0) || (l == 1 && c.shape == Shape::ASYMMETRIC_L1)) {
            sizes[0] -= nominal / 2;
            sizes[1] += nominal / 2;
        }
        u32 start = 0;
        size_t index = 0;
        while (graph.rank >= start + sizes.at(index)) {
            start += sizes.at(index++);
        }
        const u32 width = sizes.at(index);
        graph.layers.push_back(l);
        graph.ranks.emplace_back(width);
        auto& ranks = graph.ranks.back();
        std::iota(ranks.begin(), ranks.end(), start);
        net.netLayers.push_back(l);
        net.localNetInsSizeOfLayer.push_back(width);
        net.netInstNumOfLayer.push_back(sizes.size());
        TopoInstDetails details{};
        details.topoInstNum = 1;
        details.sizeOfTopo = {width};
        auto type = l == 0 ? COMM_TOPO_1DMESH : COMM_TOPO_CLOS;
        details.typeOfTopo = {type};
        details.ranksInTopo = {ranks};
        details.rankNumForTopoType[type] = {width};
        t.topoInstDetailsOfLayer.push_back(details);
        if constexpr (std::is_same_v<T, Topo920>) {
            PhysicalLevelInfo p{};
            p.localRanks = ranks;
            p.view = PhysicalLevelView::GLOBAL;
            p.instSizeListByLayer = net.instSizeListOfLayer.back();
            p.ref.netLayer = l;
            p.ref.topoInstId = 0;
            p.hasTopoInst = true;
            p.topoType = type;
            p.locType = ENDPOINT_LOC_TYPE_DEVICE;
            p.protocols = {Endpoint(l, graph.rank).protocol};
            p.portNums = {1};
            p.endpoints = {Endpoint(l, graph.rank)};
            t.physicalLevels.push_back(p);
            t.physicalLevelNum = c.levels;
            t.level0Symmetric = c.shape != Shape::ASYMMETRIC_L0;
            t.level1Symmetric = c.shape != Shape::ASYMMETRIC_L1;
            t.topLevelUboe = c.uboe;
        }
    }
    if ((c.uboe && c.levels == 2) || c.shape == Shape::MIXED) {
        t.level0Topo = Level0Shape::MESH_1D_CLOS;
        auto& details = t.topoInstDetailsOfLayer.front();
        details.rankNumForTopoType[COMM_TOPO_1DMESH] = {4};
        details.sizeOfTopo[0] = 4;
        details.ranksInTopo[0].resize(4);
        std::iota(details.ranksInTopo[0].begin(), details.ranksInTopo[0].end(), graph.rank / 4 * 4);
        graph.localMesh = details.ranksInTopo[0];
        details.rankNumForTopoType[COMM_TOPO_CLOS] = {8};
        details.typeOfTopo.push_back(COMM_TOPO_CLOS);
        details.sizeOfTopo.push_back(8);
        details.ranksInTopo.push_back(graph.ranks.front());
        ++details.topoInstNum;
        if constexpr (std::is_same_v<T, Topo920>) {
            auto clos = t.physicalLevels.front();
            clos.topoType = COMM_TOPO_CLOS;
            clos.ref.topoInstId = 1;
            t.physicalLevels.front().localRanks = details.ranksInTopo[0];
            t.physicalLevels.front().view = PhysicalLevelView::LOCAL;
            t.physicalLevels.front().instSizeListByLayer.clear();
            t.physicalLevels.insert(t.physicalLevels.begin() + 1, clos);
            t.physicalLevelNum = t.physicalLevels.size();
        }
    }
    t.topoInstDetailsOfLayerSize = c.levels;
}
using Select = int (*)(void*, void*, std::string&);
template <class Client>
bool Test(void* client, const Case& c, u32 rank)
{
    constexpr bool old = std::is_same_v<Client, Client910>;
    using Factory = std::unique_ptr<Client> (*)(int, const std::string&);
    auto select = reinterpret_cast<Select>(
        dlsym(client, "_ZN12mc2_ops_hccl13SelectViaCannERNS_7OpParamEPNS_27TopoInfoWithNetLayerDetailsERSs"));
    auto create = reinterpret_cast<Factory>(dlsym(client, "_ZN12mc2_ops_hccl17GetAlgExecViaCannE11HcclCMDTypeRKSs"));
    if (!select || !create) {
        return false;
    }
    Graph graph{};
    graph.rank = rank;
    std::conditional_t<old, Topo910, Topo920> t{};
    Init(graph, t, c);
    std::conditional_t<old, Param910, Param920> p{};
    p.hcclComm = &graph;
    p.engine = COMM_ENGINE_AICPU;
    p.opExecuteConfig = OpExecuteConfig::AICPU_TS;
    p.deviceType = t.base.deviceType;
    p.opType = c.cmd;
    p.userRank = rank;
    p.isMc2 = true;
    p.reduceType = c.reduction;
    std::vector<u64> counts(c.ranks, 1024), displs(c.ranks);
    for (u32 i = 0; i < c.ranks; i++) {
        displs[i] = i * 1024;
    }
    if (c.cmd == HCCL_CMD_ALLREDUCE) {
        p.reduce = {c.bytes / 2, HCCL_DATA_TYPE_FP16, HCCL_DATA_TYPE_FP16, 0};
    } else if (c.cmd == HCCL_CMD_ALLTOALL) {
        p.uniform = {HCCL_DATA_TYPE_FP16, HCCL_DATA_TYPE_FP16, 1024, 1024};
    } else {
        p.exchange
            = {HCCL_DATA_TYPE_FP16, HCCL_DATA_TYPE_FP16, counts.data(), counts.data(), displs.data(), displs.data()};
        p.varMemSize = 4 * c.ranks * sizeof(u64);
    }
    std::string name;
    if (!rank) {
        t.topoLevelNums = 0;
        if (select(&p, &t, name) == 0) {
            return false;
        }
        t.topoLevelNums = c.levels;
    }
    if (!rank && c.shape == Shape::MIXED && c.cmd == HCCL_CMD_ALLREDUCE) {
        auto probe = t;
        probe.level0PcieMix = true;
        if (select(&p, &probe, name) == 0) {
            return false;
        }
        auto& counts = probe.topoInstDetailsOfLayer.front().rankNumForTopoType;
        counts[COMM_TOPO_1DMESH] = {8};
        if (select(&p, &probe, name) || name != "AicpuAllReduceSoleMeshOneShot") {
            return false;
        }
        probe.level0PcieMix = false;
        if (select(&p, &probe, name) || name != "AicpuAllReduceSoleNHR") {
            return false;
        }
        probe.base.userRankSize = 4;
        counts[COMM_TOPO_1DMESH] = counts[COMM_TOPO_CLOS] = {4};
        if (select(&p, &probe, name) || name != "AicpuAllReduceSoleMeshOneShot") {
            return false;
        }
        counts[COMM_TOPO_1DMESH] = {2};
        if (select(&p, &probe, name) || name != "AicpuAllReduceSoleNHR") {
            return false;
        }
    }
    if constexpr (old) {
        if (!rank && c.levels == 3 && c.cmd == HCCL_CMD_ALLREDUCE && c.shape == Shape::DEFAULT && !c.bytes) {
            auto probe = t;
            auto& net = probe.netLayerDetails;
            net.netLayers = {0, 2, 3};
            net.instSizeListOfLayer = {{8, 8, 8, 8}, {}, {16, 16}, {32}};
            if (select(&p, &probe, name) || name != c.expected) {
                return false;
            }
            net.instSizeListOfLayer[2].clear();
            if (select(&p, &probe, name) || name != "AicpuAllReduceSoleNHR") {
                return false;
            }
            net.netLayers[1] = 9;
            if (select(&p, &probe, name) || name != "AicpuAllReduceSoleNHR") {
                return false;
            }
        }
    }
    auto rejects = [&](const char* forcedName, auto probe) {
        auto forced = create(c.cmd, forcedName);
        if (!forced) {
            std::printf("missing executor %s\n", forcedName);
            return false;
        }
        int status;
        if constexpr (old) {
            Hier910 h{};
            status = forced->Hierarchy(&graph, probe, h);
        } else {
            Hier920 h{};
            alignas(8) unsigned char metadata[352]{};
            status = forced->Hierarchy(probe, h, metadata);
        }
        if (status != HCCL_E_NOT_SUPPORT) {
            std::printf(
                "forced %s levels=%u shape=%u rc=%d\n", forcedName, probe.topoLevelNums,
                static_cast<u32>(probe.level0Topo), status);
            return false;
        }
        return true;
    };
    const bool ubx = c.shape == Shape::MIXED && c.cmd != HCCL_CMD_ALLREDUCE;
    if (!rank && ubx) {
        const bool uniform = c.cmd == HCCL_CMD_ALLTOALL;
        const char* mesh = uniform ? "AicpuAllToAllSoleMesh" : "AicpuAllToAllVSoleMesh";
        auto probe = t;
        probe.level0PcieMix = true;
        if (!rejects(mesh, t) || !rejects(c.expected, probe) || select(&p, &probe, name) || name != mesh) {
            return false;
        }
        probe = t;
        probe.topoLevelNums = 2;
        if (select(&p, &probe, name) != HCCL_E_NOT_SUPPORT || !rejects(c.expected, probe)) {
            return false;
        }
        auto wide = p;
        if (uniform) {
            wide.uniform.sendType = HCCL_DATA_TYPE_UINT64;
        } else {
            wide.exchange.recvType = HCCL_DATA_TYPE_FP64;
        }
        if (select(&wide, &t, name) != HCCL_E_NOT_SUPPORT) {
            return false;
        }
    }
    if (!rank && c.shape != Shape::DEFAULT && !ubx) {
        const char* forcedName
            = c.shape == Shape::MIXED ? "AicpuAllReduceSoleMeshOneShot" : "AicpuAllReduceSequenceMeshConcurNHRNHR";
        if (!rejects(forcedName, t)) {
            return false;
        }
    }
    if (!rank && c.cmd == HCCL_CMD_ALLTOALLV && c.levels == 1 && !ubx) {
        // Even with a full first layer, the registered AllToAllV predicate rejects non-PCIe mixed mesh.
        auto probe = t;
        probe.level0Topo = Level0Shape::MESH_1D_CLOS;
        if (!rejects(c.expected, probe)) {
            return false;
        }
    }
    if (c.cmd == HCCL_CMD_ALLREDUCE && c.shape == Shape::DEFAULT && !c.uboe && !c.forceNhr
        && c.reduction == HCCL_REDUCE_SUM) {
        if (c.levels == 2 && !c.bytes
            && (!rejects("AicpuAllReduceSoleMeshOneShot", t) || !rejects("AicpuAllReduceSoleMeshTwoShot", t))) {
            return false;
        }
        if (c.levels == 1) {
            auto clos = t;
            clos.level0Topo = Level0Shape::CLOS;
            if (!rejects(c.expected, clos) || !rejects("AicpuAllReduceSequenceMeshConcurNHR", t)) {
                return false;
            }
        }
    }
    int ret = select(&p, &t, name);
    if (ret != 0 || name != c.expected) {
        std::printf("selection rc=%d got=%s expected=%s\n", ret, name.c_str(), c.expected);
        return false;
    }
    std::snprintf(p.algName, sizeof(p.algName), "%s", name.c_str());
    auto exec = create(c.cmd, name);
    if (!exec) {
        std::printf("factory failed %s\n", name.c_str());
        return false;
    }
    std::conditional_t<old, Hier910, Hier920> h{};
    Request req{};
    if constexpr (old) {
        ret = exec->Hierarchy(&graph, t, h);
    } else {
        alignas(8) unsigned char metadata[352]{};
        ret = exec->Hierarchy(t, h, metadata);
    }
    if (ret || h.infos.size() != c.groups) {
        std::printf("hierarchy %s ret=%d groups=%zu\n", name.c_str(), ret, h.infos.size());
        return false;
    }
    size_t product = 1;
    for (const auto& group : h.infos) {
        if (group.empty() || group.front().empty()
            || std::find(group.front().begin(), group.front().end(), rank) == group.front().end()) {
            return false;
        }
        product *= group.front().size();
    }
    if (product != c.ranks) {
        return false;
    }
    if constexpr (old) {
        ret = exec->Resources(&graph, p, &t, &h, req);
    } else {
        if (h.physicalIdxForAlgoLevels.size() != c.groups) {
            return false;
        }
        Request920 out{};
        ret = exec->Resources(&graph, p, &t, &h, out);
        req = std::move(out.request);
    }
    if (ret || req.channels.size() != c.groups || req.slaveThreadNum != req.notifyNumPerThread.size()) {
        std::printf(
            "CalcRes %s rc=%d channels=%zu threads=%u notifies=%zu\n", name.c_str(), ret, req.channels.size(),
            req.slaveThreadNum, req.notifyNumPerThread.size());
        return false;
    }
    for (auto& level : req.channels) {
        if (level.empty()) {
            return false;
        }
        std::vector<bool> covered(c.ranks);
        covered[rank] = true;
        for (auto& d : level) {
            if (d.remoteRank >= c.ranks || d.remoteRank == rank || (ubx && d.channelProtocol != COMM_PROTOCOL_UB_CTP)) {
                return false;
            }
            covered[d.remoteRank] = true;
        }
        if (ubx && std::find(covered.begin(), covered.end(), false) != covered.end()) {
            return false;
        }
    }
    if (!rank) {
        std::printf(
            "%s levels=%u ranks=%u channels=%zu threads=%u notify=%u\n", name.c_str(), c.levels, c.ranks,
            req.channels.size(), req.slaveThreadNum, req.notifyNumOnMainThread);
    }
    return true;
}
} // namespace
int main(int argc, char** argv)
{
    if (argc != 2 || (std::string(argv[1]) != "910" && std::string(argv[1]) != "920")) {
        return 2;
    }
    bool old = std::string(argv[1]) == "910";
    auto client = dlopen("libmc2_client.so", RTLD_NOW | RTLD_LOCAL);
    if (!client) {
        std::puts(dlerror());
        return 3;
    }
    constexpr u64 MIB = 1024ULL * 1024;
    std::vector<Case> cases = {
        {HCCL_CMD_ALLREDUCE, 2, 16, 0, "AicpuAllReduceParallelMeshNHR", 2},
        {HCCL_CMD_ALLREDUCE, 2, 16, 0, "AicpuAllReduceSoleNHR", 1, false, true},
        {HCCL_CMD_ALLREDUCE, 2, 16, 0, "AicpuAllReduceSoleNHRAicpuReduce", 1, false, false, HCCL_REDUCE_PROD},
        {HCCL_CMD_ALLREDUCE, 3, 32, 0, "AicpuAllReduceSequenceMeshConcurNHRNHR", 3},
        {HCCL_CMD_ALLREDUCE, 1, 8, 8 * MIB, "AicpuAllReduceSoleMeshOneShot", 1},
        {HCCL_CMD_ALLREDUCE, 1, 8, 16 * MIB, "AicpuAllReduceSoleMeshTwoShot", 1},
        {HCCL_CMD_ALLREDUCE, 2, 16, 32 * MIB, "AicpuAllReduceSoleNHR", 1},
        {HCCL_CMD_ALLREDUCE, 2, 16, 64 * MIB, "AicpuAllReduceParallelMeshNHR", 2},
        {HCCL_CMD_ALLREDUCE, 2, 16, 4097 * MIB, "AicpuAllReduceSequenceMeshConcurNHR", 2},
        {HCCL_CMD_ALLREDUCE, 3, 32, 64 * MIB, "AicpuAllReduceSequenceMeshConcurNHRNHR", 3},
        {HCCL_CMD_ALLREDUCE, 1, 8, 0, "AicpuAllReduceSoleNHR", 1, false, false, HCCL_REDUCE_SUM, Shape::MIXED},
        {HCCL_CMD_ALLREDUCE, 3, 32, 0, "AicpuAllReduceSoleNHR", 1, false, false, HCCL_REDUCE_SUM, Shape::ASYMMETRIC_L0},
        {HCCL_CMD_ALLREDUCE, 3, 32, 0, "AicpuAllReduceSoleNHR", 1, false, false, HCCL_REDUCE_SUM, Shape::ASYMMETRIC_L1},
        {HCCL_CMD_ALLTOALLV, 1, 8, 0, "AicpuAllToAllVSoleMeshMultiJetty", 1, false, false, HCCL_REDUCE_SUM,
         Shape::MIXED},
        {HCCL_CMD_ALLTOALLV, 1, 8, 0, "AicpuAllToAllVSoleMesh", 1},
        {HCCL_CMD_ALLTOALLV, 2, 16, 0, "AicpuAllToAllVSoleMesh", 1},
        {HCCL_CMD_ALLTOALLV, 3, 32, 0, "AicpuAllToAllVSoleMesh", 1}};
    if (old) {
        cases.push_back(
            {HCCL_CMD_ALLTOALL, 1, 8, 0, "AicpuAllToAllSoleMeshMultiJetty", 1, false, false, HCCL_REDUCE_SUM,
             Shape::MIXED});
        cases.push_back({HCCL_CMD_ALLTOALL, 3, 32, 0, "AicpuAllToAllSoleMesh", 1});
        cases.push_back({HCCL_CMD_ALLTOALL, 2, 16, 0, "AicpuAllToAllSoleMesh", 1});
    } else {
        cases.push_back({HCCL_CMD_ALLREDUCE, 2, 16, 64 * MIB, "AicpuAllReducePipeLineMeshNHR", 2, true});
        cases.push_back({HCCL_CMD_ALLREDUCE, 3, 32, 64 * MIB, "AicpuAllReducePipeLineMeshNHRNHR", 3, true});
        cases.push_back({HCCL_CMD_ALLTOALLV, 2, 80, 0, "AicpuAllToAllVSolePairwise", 1});
    }
    int errors = 0;
    for (const auto& c : cases) {
        for (u32 r = 0; r < c.ranks; ++r) {
            if (!(old ? Test<Client910>(client, c, r) : Test<Client920>(client, c, r))) {
                std::printf("FAIL %s rank=%u\n", c.expected, r);
                ++errors;
                break;
            }
        }
    }
    return errors;
}

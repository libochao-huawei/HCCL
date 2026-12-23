/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_HCCL_SRC_OPS_CHANNEL
#define OPS_HCCL_SRC_OPS_CHANNEL

#include "alg_param.h"

namespace ops_hccl {

enum CommPlane { COMM_LEVEL0 = 0, COMM_LEVEL1, COMM_LEVEL2, COMM_LEVEL_RESERVED };
constexpr u32 NORMAL_NOTIFY_NUM = 3;

HcclResult CalcLevel0ChannelRequest(
    const OpParam& param, const TopoInfo* topoInfo, AlgHierarchyInfo& algHierarchyInfo, const AlgType& algType,
    std::vector<HcclChannelDesc>& channels);
HcclResult CalcLevel1ChannelRequest(
    const OpParam& param, const TopoInfo* topoInfo, AlgHierarchyInfo& algHierarchyInfo, const AlgType& algType,
    std::vector<HcclChannelDesc>& channels);
HcclResult CalcLevel2ChannelRequest(
    const OpParam& param, const TopoInfo* topoInfo, AlgHierarchyInfo& algHierarchyInfo, const AlgType& algType,
    std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestMesh1D(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestMesh1DHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestMesh1DFullMesh(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestMesh1DLevel0(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestMesh1DLevel1(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestNhr(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
// NHR 全域一致切分通道数下限：按 rank graph 对通信域内全部 ±2^k 连接集逐对复算建链数(与
// CalcChannelRequestNhr 同口径，只计数不建 desc)，返回各 rank 本地视角一致可见的最小值；孤立分组
// 布局(如 7+1)下各 rank 的本地最小链路数不同，调用方以此值钳制切分通道数。入参 domainChannelMin
// 传入调用方的本地最小值：已是 1 时不扫描；查不到任何可见对，或链路、网层查询失败时返回错误。只在 960 上扫描
HcclResult CalcNhrDomainChannelMin(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, u32& domainChannelMin);
HcclResult CalcChannelRequestNhrHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
// RHD 精确建链：对端集取 CalcRhdConnectRanks 全 root 并集（与运行时同源口径），
// 2 幂退化时与 NHR ±2^k 连接集一致（建链请求逐字节等同）
HcclResult CalcChannelRequestRhdHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CalcChannelRequestMesh2D(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels);
HcclResult CreateChannelRequestByRankId(
    HcclComm comm, const OpParam& param, u32 myRank, u32 remoteRank, std::vector<HcclChannelDesc>& channels,
    u32 channelRepeatNum = 1);
// P2P Send/Recv 专用建链：取 CLOS binding口（PG口）聚合通道并合并 mesh 直连，无可用链路时回退原有逻辑
HcclResult CreateChannelRequestByRankIdMultiChannel(
    HcclComm comm, const OpParam& param, u32 myRank, u32 remoteRank, std::vector<HcclChannelDesc>& channels,
    u32 channelRepeatNum = 1);
HcclResult CalcChannelRequestMesh1DWithPriorityTopo(
    HcclComm comm, const OpParam& param, const TopoInfo* topoInfo, const std::vector<std::vector<u32>>& subcommInfo,
    std::vector<HcclChannelDesc>& channels, CommTopo priorityTopo);
HcclResult CalcChannelRequestNHRWithPriorityTopo(
    HcclComm comm, const OpParam& param, const TopoInfo* topoInfo, const std::vector<std::vector<u32>>& subcommInfo,
    std::vector<HcclChannelDesc>& channels, CommTopo priorityTopo);
HcclResult GetTopoTypeByLink(HcclComm comm, uint32_t netLayer, CommLink& link, CommTopo& topoType);
// 获取link对应的channel，多条link时优先取priorityTopo对应的1条。
// 与对端在所有netLayer均查不到link（完全无链路）时返回HCCL_E_INTERNAL，不再静默返回成功。
HcclResult ProcessLinksForChannel(
    HcclComm comm, u32 myRank, u32 rank, std::vector<HcclChannelDesc>& channels, CommTopo priorityTopo,
    u32 topoLevelNums);
HcclResult ProcessLinksForChannelMutiJetty(
    HcclComm comm, CommProtocol& expectedProtocol, std::vector<CommLink>& linkList, u32 myRank, u32 remoteRank,
    uint32_t netLayer, std::vector<HcclChannelDesc>& channels, bool exceptMesh, bool isIsolation = false);
HcclResult GetProtocolByEngine(const OpParam& param, std::vector<CommProtocol>& protocols);
HcclResult ProcessMeshInfo(
    const HcclComm comm, const std::vector<std::vector<u32>>& subcommInfo, std::map<u32, u32>& rank2ChannelIdx,
    u32 myRank, std::vector<std::vector<HcclChannelDesc>>& channelsPerDie, u32 enableDieNum, u32 enableDieId,
    std::map<u32, std::vector<HcclChannelDesc>>& rankIdToChannelDesc);
HcclResult ProcessFlattenLink(
    HcclComm comm, u32 myRank, const std::vector<std::vector<u32>>& subcommInfo,
    std::vector<HcclChannelDesc>& channels);
HcclResult GetRankFullMeshLayers(
    HcclComm comm, const std::vector<std::vector<u32>>& subcommInfo, std::vector<uint32_t> netLayersVector, u32 myRank,
    u32& curNetLayer);
HcclResult CalcChannelRequestNhrMultiJetty(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, bool isIsolation = false);
// isoThreshold：dataSize 小于等于该值时建共享binding单通道，大于时建隔离的多jetty通道.
// 与 SMALL_SIZE_512KB 保持一致，两处需同步修改.避免额外声明此处定义。
HcclResult CalcChannelRequestNhrMultiJettyUbx(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels,
    u64 isoThreshold = 512ULL * 1024);
HcclResult CalcChannelRequestMeshClosMultiJetty(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, bool isIsolation = false,
    bool exceptMesh = true);
// 保持输入顺序和重复项，追加指定协议的通道；不清空目标容器。
inline void AppendChannelsByProtocol(
    const std::vector<HcclChannelDesc>& source, CommProtocol protocol, std::vector<HcclChannelDesc>& target)
{
    for (const auto& channel : source) {
        if (channel.channelProtocol == protocol) {
            target.push_back(channel);
        }
    }
}

} // namespace ops_hccl

#endif

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "channel.h"
#include <algorithm>
#include <functional>
#include <vector>
#include <set>
#include <hccl/hccl_types.h>
#include "alg_type.h"
#include "channel_request.h"
#include "topo.h"
#include "topo_host.h"
#include "alg_env_config.h"
#include "comm_engine_utils.h"
#include "op_common.h"
#include "physical_level.h"
#include "template_utils.h"
#if !defined(HCCL_CANN_COMPAT_850)
#include "ccu_alg_template_base.h"
#endif

constexpr u32 PORT_IDX = 5;
namespace ops_hccl {
HcclResult CalcLevel0ChannelRequest(
    const OpParam& param, const TopoInfo* topoInfo, AlgHierarchyInfo& algHierarchyInfo, const AlgType& algType,
    std::vector<HcclChannelDesc>& channels)
{
    (void)param;
    (void)topoInfo;
    channels.clear();
    SubCommInfo& subCommInfo = algHierarchyInfo.infos[COMM_LEVEL0];
    std::set<u32> connectRanks; // 非通信域rank

    switch (algType.algoLevel0) {
        case AlgTypeLevel0::ALG_LEVEL0_NP_SINGLE_RING:
        case AlgTypeLevel0::ALG_LEVEL0_NP_DOUBLE_RING:
            CHK_RET(CalcRingChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
        case AlgTypeLevel0::ALG_LEVEL0_NP_MESH:
        default:
            CHK_RET(CalcMeshChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
    }

    CommProtocol protocol = CommProtocol::COMM_PROTOCOL_HCCS;
    for (u32 rank : connectRanks) {
        HcclChannelDesc channelDesc;
        CHK_RET(HcclChannelDescInit(&channelDesc, 1));
        CHK_RET(GetUserRankBySubCommRank(rank, COMM_LEVEL0, algHierarchyInfo, channelDesc.remoteRank));
        channelDesc.channelProtocol = protocol;
        channelDesc.notifyNum = NORMAL_NOTIFY_NUM;
        channels.push_back(channelDesc);
    }
    return HCCL_SUCCESS;
}

HcclResult ProcessMeshInfo(
    const HcclComm comm, const std::vector<std::vector<u32>>& subcommInfo, std::map<u32, u32>& rank2ChannelIdx,
    u32 myRank, std::vector<std::vector<HcclChannelDesc>>& channelsPerDie, u32 enableDieNum, u32 enableDieId,
    std::map<u32, std::vector<HcclChannelDesc>>& rankIdToChannelDesc)
{
#if !defined(AICPU_COMPILE) && (CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0))
    constexpr u32 DIE_NUM_1 = 1;
    constexpr u32 DIE_NUM_2 = 2;
    constexpr u32 DIE_0 = 0;
    constexpr u32 DIE_1 = 1;
    for (u32 rank : subcommInfo[COMM_LEVEL0]) {
        HCCL_INFO("[ProcessMeshInfo] rank = %u", rank);
        if (rank == myRank) {
            continue;
        }
        if (enableDieNum == DIE_NUM_1) {
            CHK_RET(CcuAlgTemplateBase::SelectChannelToVec(
                comm, myRank, rank, rankIdToChannelDesc, enableDieId, rank2ChannelIdx, channelsPerDie[DIE_0]));
            HCCL_INFO("[ProcessMeshInfo] enableDieNum = %u", enableDieNum);
        } else if (enableDieNum == DIE_NUM_2) {
            // 加入fromRank 2个die的链路
            CHK_RET(CcuAlgTemplateBase::SelectChannelToVec(
                comm, myRank, rank, rankIdToChannelDesc, DIE_0, rank2ChannelIdx, channelsPerDie[DIE_0]));
            CHK_RET(CcuAlgTemplateBase::SelectChannelToVec(
                comm, myRank, rank, rankIdToChannelDesc, DIE_1, rank2ChannelIdx, channelsPerDie[DIE_1]));
            HCCL_INFO("[ProcessMeshInfo] enableDieNum = %u", enableDieNum);
        }
    }
    return HcclResult::HCCL_SUCCESS;
#else
    (void)comm;
    (void)subcommInfo;
    (void)rank2ChannelIdx;
    (void)myRank;
    (void)channelsPerDie;
    (void)enableDieNum;
    (void)enableDieId;
    (void)rankIdToChannelDesc;
    return HcclResult::HCCL_E_NOT_SUPPORT;
#endif
}

HcclResult ProcessFlattenLink(
    HcclComm comm, u32 myRank, const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#if !defined(AICPU_COMPILE) && (CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0))
    std::map<u32, std::vector<HcclChannelDesc>> rankIdToChannelDesc;
    CHK_RET(CcuAlgTemplateBase::RestoreChannelMap(channels, rankIdToChannelDesc));
    uint32_t enableDieNum = 0;
    uint32_t enableDieId = 0;
    CHK_RET(
        CcuAlgTemplateBase::GetDieInfoFromChannelDescs(comm, rankIdToChannelDesc, myRank, enableDieNum, enableDieId));
    if (enableDieNum < 1 || enableDieNum > CCU_DIE_NUM_MAX_2) { // 目前只支持1个或2个die
        HCCL_ERROR("[ProcessFlattenLink] get channelDescs fail");
        return HcclResult::HCCL_E_INTERNAL;
    }
    std::vector<std::vector<HcclChannelDesc>> channelsPerDie;
    channelsPerDie.resize(enableDieNum);
    std::map<u32, u32> rank2ChannelIdx;
    CHK_RET(ProcessMeshInfo(
        comm, subcommInfo, rank2ChannelIdx, myRank, channelsPerDie, enableDieNum, enableDieId, rankIdToChannelDesc));
    if (enableDieNum > 1) { // 通过端口数划分channel，适配跨框die0连die1的场景，避免建链失败
        CHK_RET(CcuAlgTemplateBase::ReverseChannelPerDieIfNeed(
            comm, myRank, channelsPerDie)); // 通过端口数划分channel，适配跨框die0连die1的场景，避免建链失败
    }
    channels = channelsPerDie[0];
    return HcclResult::HCCL_SUCCESS;
#else
    (void)comm;
    (void)myRank;
    (void)subcommInfo;
    (void)channels;
    return HcclResult::HCCL_E_NOT_SUPPORT;
#endif
}

HcclResult CalcLevel1ChannelRequest(
    const OpParam& param, const TopoInfo* topoInfo, AlgHierarchyInfo& algHierarchyInfo, const AlgType& algType,
    std::vector<HcclChannelDesc>& channels)
{
    (void)param;
    channels.clear();
    SubCommInfo& subCommInfo = algHierarchyInfo.infos[COMM_LEVEL1];
    std::set<u32> connectRanks; // 非通信域rank

    switch (algType.algoLevel1) {
        case AlgTypeLevel1::ALG_LEVEL1_NB:
            CHK_RET(CalcNBChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
        case AlgTypeLevel1::ALG_LEVEL1_NHR:
            CHK_RET(CalcNHRChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
        default:
            CHK_RET(CalcRingChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
    }

    // level1走rdma的几种条件：A2单机A+X开启switch；A2多机；A3开启disableHccs；A3跨超卡数不一致
    bool isA2UsedRdma
        = topoInfo->deviceType == HcclDevType::DEV_TYPE_910B
          && (topoInfo->serverNum > 1
              || (topoInfo->serverNum == 1 && topoInfo->isDiffDeviceModule && GetExternalInputIntraRoceSwitch() > 0));
    bool isA3UsedRdma
        = topoInfo->deviceType == HcclDevType::DEV_TYPE_910_93
          && ((topoInfo->superPodNum > 1
               && (topoInfo->multiSuperPodDiffServerNumMode || topoInfo->multiModuleDiffDeviceNumMode))
              || (topoInfo->superPodNum == 1 && topoInfo->serverNum > 1 && GetExternalInputInterHccsDisable()));
    bool isUsedRdma = isA2UsedRdma || isA3UsedRdma;

    CommProtocol protocol = isUsedRdma ? CommProtocol::COMM_PROTOCOL_ROCE : CommProtocol::COMM_PROTOCOL_HCCS;
    for (u32 rank : connectRanks) {
        HcclChannelDesc channelDesc;
        CHK_RET(HcclChannelDescInit(&channelDesc, 1));
        CHK_RET(GetUserRankBySubCommRank(rank, COMM_LEVEL1, algHierarchyInfo, channelDesc.remoteRank));
        channelDesc.channelProtocol = protocol;
        channelDesc.notifyNum = NORMAL_NOTIFY_NUM;
        channels.push_back(channelDesc);
    }
    return HCCL_SUCCESS;
}

HcclResult CalcLevel2ChannelRequest(
    const OpParam& param, const TopoInfo* topoInfo, AlgHierarchyInfo& algHierarchyInfo, const AlgType& algType,
    std::vector<HcclChannelDesc>& channels)
{
    (void)param;
    (void)topoInfo;
    channels.clear();
    SubCommInfo& subCommInfo = algHierarchyInfo.infos[COMM_LEVEL2];
    std::set<u32> connectRanks; // 非通信域rank

    switch (algType.algoLevel2) {
        case AlgTypeLevel2::ALG_LEVEL2_NB:
            CHK_RET(CalcNBChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
        case AlgTypeLevel2::ALG_LEVEL2_NHR:
            CHK_RET(CalcNHRChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
        default:
            CHK_RET(CalcRingChannelConnect(
                subCommInfo.localRank, subCommInfo.localRankSize, INVALID_VALUE_RANKID, connectRanks));
            break;
    }

    // level2当前一定走rdma
    CommProtocol protocol = CommProtocol::COMM_PROTOCOL_ROCE;

    for (u32 rank : connectRanks) {
        HcclChannelDesc channelDesc;
        CHK_RET(HcclChannelDescInit(&channelDesc, 1));
        CHK_RET(GetUserRankBySubCommRank(rank, COMM_LEVEL2, algHierarchyInfo, channelDesc.remoteRank));
        channelDesc.channelProtocol = protocol;
        channelDesc.notifyNum = NORMAL_NOTIFY_NUM;
        channels.push_back(channelDesc);
    }
    return HCCL_SUCCESS;
}

HcclResult GetProtocolByEngine(const OpParam& param, std::vector<CommProtocol>& protocols)
{
    protocols.clear();
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
    // HCCL不再选择UBC_TP（值5）；HCOMM仅为兼容历史调用方保留该协议。
    switch (param.engine) {
        case CommEngine::COMM_ENGINE_AICPU:
        case CommEngine::COMM_ENGINE_AICPU_TS:
            protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_CTP);
            protocols.push_back(CommProtocol::COMM_PROTOCOL_PCIE);
            protocols.push_back(CommProtocol::COMM_PROTOCOL_UBOE);
#if CANN_VERSION_NUM >= CANN_VERSION(9, 2, 0)
            protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_RTP);
            protocols.push_back(CommProtocol::COMM_PROTOCOL_ROCE);
#endif
            break;
        case CommEngine::COMM_ENGINE_CCU:
            protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_CTP);
            break;
        case CommEngine::COMM_ENGINE_AIV:
            if (param.opExecuteConfig == OpExecuteConfig::AIV_URMA) {
                protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_CTP);
                protocols.push_back(CommProtocol::COMM_PROTOCOL_UBOE);
#if CANN_VERSION_NUM >= CANN_VERSION(9, 2, 0)
                protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_RTP);
#endif
            } else {
                protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_MEM);
                protocols.push_back(CommProtocol::COMM_PROTOCOL_PCIE);
            }
            break;
        case CommEngine::COMM_ENGINE_CPU:
            // level 1到level n-1使用UB协议，server内建联，最外层使用网卡建联
            protocols.push_back(CommProtocol::COMM_PROTOCOL_UB_CTP);
            protocols.push_back(CommProtocol::COMM_PROTOCOL_ROCE);
            break;
        case CommEngine::COMM_ENGINE_CPU_TS:
            protocols.push_back(CommProtocol::COMM_PROTOCOL_ROCE);
            break;
        default:
            HCCL_WARNING(
                "[GetProtocolByEngine] Unknown engine[%s], set protocol to RESERVED",
                GetEnumToString(GetCommEngineStatusStrMap(), param.engine).c_str());
            break;
    }
#else
    // 8.5.0 CANN 无 UB_CTP/UB_MEM 等枚举值；此函数所在的 CalcChannelRequestXxx/CreateChannelRequestByRankId 通路
    // 仅 9.0.0 新路径使用，运行时已由算子入口 GetHcommVersion() < CANN_VERSION(9, 0, 0) 分流到 HcclXxxInner，
    // 8.5.0 下不会真正走到。这里保留空桩让 libhccl.so 外部链接（hccl_test 等）能解析符号。
    (void)param;
#endif
    return HCCL_SUCCESS;
}

HcclResult CreateChannelFromLink(
    HcclComm comm, u32 myRank, u32 rank, uint32_t netLayer, u32 idx, const CommLink& link, const std::string& funcName,
    std::vector<HcclChannelDesc>& channels)
{
    (void)comm;
    HcclChannelDesc channelDesc;
    HcclChannelDescInit(&channelDesc, 1);
    channelDesc.remoteRank = rank;
    channelDesc.localEndpoint.protocol = link.srcEndpointDesc.protocol;
    channelDesc.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
    channelDesc.localEndpoint.loc = link.srcEndpointDesc.loc;
    channelDesc.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
    channelDesc.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
    channelDesc.remoteEndpoint.loc = link.dstEndpointDesc.loc;
    HCCL_DEBUG(
        "[CreateChannelFromLink]%s local device phyId: %u, remote device phyId: %u.", funcName.c_str(),
        channelDesc.localEndpoint.loc.device.devPhyId, channelDesc.remoteEndpoint.loc.device.devPhyId);
    HCCL_INFO(
        "[CreateChannelFromLink]%s Add channel request between %zu and %zu, netLayerIdx %u, "
        "linkListIdx %u, protocol %zu",
        funcName.c_str(), myRank, channelDesc.remoteRank, netLayer, idx, channelDesc.remoteEndpoint.protocol);
    channelDesc.channelProtocol = link.linkAttr.linkProtocol;
    channelDesc.notifyNum = NORMAL_NOTIFY_NUM;
    channels.push_back(channelDesc);
    return HCCL_SUCCESS;
}

HcclResult ProcessLinkForProtocol(
    HcclComm comm, const std::vector<CommProtocol>& expectedProtocols, const std::vector<CommLink>& linkList,
    u32 myRank, u32 remoteRank, uint32_t netLayer, std::vector<HcclChannelDesc>& channels, bool& protocolFound,
    const std::string& funcName)
{
    protocolFound = false;
    std::set<uint32_t> seenDie;
    for (auto expectedProtocol : expectedProtocols) {
        for (u32 idx = 0; idx < linkList.size(); idx++) {
            if (linkList[idx].linkAttr.linkProtocol != expectedProtocol) {
                continue;
            }
            EndpointAttrDieId dieId = 0;
            HcclResult dieRet = HcclRankGraphGetEndpointInfo(
                comm, myRank, &linkList[idx].srcEndpointDesc, ENDPOINT_ATTR_DIE_ID, sizeof(dieId), &dieId);
            bool shouldAdd = true;
            if (dieRet == HCCL_SUCCESS) {
                shouldAdd = seenDie.insert(dieId).second;
            }
            if (shouldAdd) {
                CHK_RET(
                    CreateChannelFromLink(comm, myRank, remoteRank, netLayer, idx, linkList[idx], funcName, channels));
                protocolFound = true;
            }
        }
        if (protocolFound) {
            break;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult GetRankFullMeshLayers(
    HcclComm comm, const std::vector<std::vector<u32>>& subcommInfo, std::vector<uint32_t> netLayersVector, u32 myRank,
    u32& curNetLayer)
{
#ifndef AICPU_COMPILE
    for (auto netLayer : netLayersVector) {
        bool isStainPath = true;
        HCCL_INFO("netlayer=%d", netLayer);
        CommLink* linkList = nullptr;
        u32 listSize = 0;
        for (u32 rank : subcommInfo[COMM_LEVEL0]) {
            if (rank == myRank) {
                continue;
            }
            CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, rank, &linkList, &listSize));
            HCCL_INFO("dstrank = %d,listsize = %d", rank, listSize);
            if (listSize == 0) {
                isStainPath = false;
                break;
            }
        }
        if (isStainPath) {
            curNetLayer = netLayer;
            HCCL_INFO("curNetLayer=%d", curNetLayer);
            break;
        }
        CHK_PRT_RET(
            (curNetLayer == 0) && (netLayer != 0),
            HCCL_ERROR("[GetRankFullMeshLayers] Failed to get cur netlayer myRank=%u .", myRank),
            HcclResult::HCCL_E_INTERNAL);
    }
    return HCCL_SUCCESS;
#else
    (void)comm;
    (void)subcommInfo;
    (void)netLayersVector;
    (void)curNetLayer;

    HCCL_ERROR(
        "[GetRankFullMeshLayers] This function is not supported in AICPU mode, "
        "myRank[%u].",
        myRank);
    return HcclResult::HCCL_E_NOT_SUPPORT;
#endif
}

HcclResult CalcChannelRequestMesh1D(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    auto it = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), topoInfo->userRank);
    CHK_PRT_RET(
        (it == subcommInfo[COMM_LEVEL0].end()),
        HCCL_ERROR(
            "[CollAlgFactory][channel][CalcChannelRequestMesh1D]  Rank [%d] is not in commInfo.", topoInfo->userRank),
        HcclResult::HCCL_E_PARA);
    u32 myRank = topoInfo->userRank;
    std::vector<CommProtocol> expectedProtocols;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));
    for (u32 rank : subcommInfo[COMM_LEVEL0]) {
        if (rank == topoInfo->userRank) {
            continue;
        }
        size_t channelCountBefore = channels.size();
        uint32_t* netLayers;
        uint32_t netLayerNum;
        CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
        std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
        for (auto netLayer : netLayersVector) {
            CommLink* linkList = nullptr;
            u32 listSize;
            CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, rank, &linkList, &listSize));
            if (listSize == 0) {
                continue;
            }
            std::vector<CommLink> links(linkList, linkList + listSize);
            bool protocolFound = false;
            CHK_RET(ProcessLinkForProtocol(
                comm, expectedProtocols, links, myRank, rank, netLayer, channels, protocolFound,
                std::string("[CalcChannelRequestMesh1D]")));
            if (channels.size() > channelCountBefore) {
                break;
            }
        }
        CHK_PRT_RET(
            channels.size() == channelCountBefore,
            HCCL_ERROR(
                "[CalcChannelRequestMesh1D] Failed to create channel between myRank=%u and rank=%u, there is no link.",
                myRank, rank),
            HcclResult::HCCL_E_INTERNAL);
    }
#endif
    return HCCL_SUCCESS;
}

#ifndef AICPU_COMPILE
static HcclResult CalcHighestHostRoceChannels(
    HcclComm comm, u32 myRank, const std::vector<u32>& remoteRanks, const std::string& funcName,
    std::vector<HcclChannelDesc>& channels)
{
    uint32_t* netLayers = nullptr;
    uint32_t netLayerNum = 0;
    CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
    CHK_PRT_RET(
        netLayers == nullptr || netLayerNum == 0, HCCL_ERROR("%s net layer list is empty.", funcName.c_str()),
        HCCL_E_INTERNAL);
    std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
    std::sort(netLayersVector.begin(), netLayersVector.end(), std::greater<uint32_t>());

    for (u32 remoteRank : remoteRanks) {
        if (remoteRank == myRank) {
            continue;
        }

        bool channelFound = false;
        for (u32 netLayer : netLayersVector) {
            CommLink* linkList = nullptr;
            u32 listSize = 0;
            CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, remoteRank, &linkList, &listSize));
            CHK_PRT_RET(
                listSize > 0 && linkList == nullptr,
                HCCL_ERROR(
                    "%s link list is null between myRank=%u and rank=%u on netLayer=%u.", funcName.c_str(), myRank,
                    remoteRank, netLayer),
                HCCL_E_INTERNAL);
            for (u32 idx = 0; idx < listSize; ++idx) {
                const CommLink& link = linkList[idx];
                if (link.linkAttr.linkProtocol != CommProtocol::COMM_PROTOCOL_ROCE
                    || link.srcEndpointDesc.loc.locType != ENDPOINT_LOC_TYPE_HOST
                    || link.dstEndpointDesc.loc.locType != ENDPOINT_LOC_TYPE_HOST) {
                    continue;
                }
                CHK_RET(CreateChannelFromLink(comm, myRank, remoteRank, netLayer, idx, link, funcName, channels));
                channelFound = true;
            }
            if (channelFound) {
                break;
            }
        }
        CHK_PRT_RET(
            !channelFound,
            HCCL_ERROR(
                "%s Failed to create HOST/ROCE channel between myRank=%u and rank=%u.", funcName.c_str(), myRank,
                remoteRank),
            HCCL_E_INTERNAL);
    }
    return HCCL_SUCCESS;
}
#endif

HcclResult CalcChannelRequestMesh1DHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    CHK_PTR_NULL(topoInfo);
    CHK_PRT_RET(
        subcommInfo.empty() || subcommInfo[COMM_LEVEL0].empty(),
        HCCL_ERROR("[CalcChannelRequestMesh1DHighestHostRoce] subcommInfo is empty."), HCCL_E_PARA);

    const u32 myRank = topoInfo->userRank;
    auto rankIt = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), myRank);
    CHK_PRT_RET(
        rankIt == subcommInfo[COMM_LEVEL0].end(),
        HCCL_ERROR("[CalcChannelRequestMesh1DHighestHostRoce] Rank [%u] is not in commInfo.", myRank), HCCL_E_PARA);
    CHK_RET(CalcHighestHostRoceChannels(
        comm, myRank, subcommInfo[COMM_LEVEL0], "[CalcChannelRequestMesh1DHighestHostRoce]", channels));
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestMesh1DFullMesh(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#if !defined(HCCL_CANN_COMPAT_850) && !defined(AICPU_COMPILE)
    channels.clear();
    (void)param;
    auto it = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), topoInfo->userRank);
    CHK_PRT_RET(
        (it == subcommInfo[COMM_LEVEL0].end()),
        HCCL_ERROR("[CollAlgFactory] [channel] Rank [%d] is not in commInfo.", topoInfo->userRank),
        HcclResult::HCCL_E_PARA);
    std::vector<CommProtocol> expectedProtocols;
    u32 myRank = topoInfo->userRank;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));

    uint32_t *netLayers, netLayerNum;
    uint32_t curNetLayer = 0;
    CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
    std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
    CHK_RET(GetRankFullMeshLayers(comm, subcommInfo, netLayersVector, myRank, curNetLayer));

    for (u32 rank : subcommInfo[COMM_LEVEL0]) {
        if (rank == topoInfo->userRank) {
            continue;
        }
        CommLink* linkList = nullptr;
        u32 listSize;
        CHK_RET(HcclRankGraphGetLinks(comm, curNetLayer, myRank, rank, &linkList, &listSize));
        CHK_PRT_RET(
            (listSize == 0),
            HCCL_ERROR("[CalcChannelRequestMesh1D] There is no link between myRank=%u, dstRank=%u.", myRank, rank),
            HcclResult::HCCL_E_INTERNAL);
        std::vector<CommLink> links(linkList, linkList + listSize);
        bool protocolFound = false;
        CHK_RET(ProcessLinkForProtocol(
            comm, expectedProtocols, links, myRank, rank, curNetLayer, channels, protocolFound,
            std::string("[CalcChannelRequestMesh1D]")));
    }
    if (curNetLayer != 0) { // 通过端口数划分channel，适配跨框die0连die1的场景，避免建链失败
        CHK_RET(ProcessFlattenLink(comm, myRank, subcommInfo, channels));
    }
    return HCCL_SUCCESS;
#else
    return HCCL_E_INTERNAL;
#endif
}

#ifndef AICPU_COMPILE
static HcclResult
CheckNetLayerExists(HcclComm comm, u32 netLayer, const std::string& tag, bool linkRequired, bool& netLayerExists)
{
    netLayerExists = false;
    uint32_t* netLayers = nullptr;
    uint32_t netLayerNum = 0;
    CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
    std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
    for (auto layer : netLayersVector) {
        if (layer == netLayer) {
            netLayerExists = true;
            break;
        }
    }

    if (!netLayerExists) {
        CHK_PRT_RET(
            linkRequired, HCCL_ERROR("[%s] netLayer[%u] does not exist in rankGraph.", tag.c_str(), netLayer),
            HcclResult::HCCL_E_INTERNAL);
        HCCL_WARNING("[%s] netLayer[%u] does not exist in rankGraph, skip.", tag.c_str(), netLayer);
    }
    return HCCL_SUCCESS;
}
#endif

static HcclResult CalcChannelRequestMesh1DByLevel(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, u32 netLayer,
    const std::string& tag, bool linkRequired)
{
#ifndef AICPU_COMPILE
    channels.clear();
    bool netLayerExists = false;
    CHK_RET(CheckNetLayerExists(comm, netLayer, tag, linkRequired, netLayerExists));
    if (!netLayerExists) {
        return HCCL_SUCCESS;
    }

    auto it = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), topoInfo->userRank);
    CHK_PRT_RET(
        (it == subcommInfo[COMM_LEVEL0].end()),
        HCCL_ERROR("[%s] Rank [%u] is not in commInfo.", tag.c_str(), topoInfo->userRank), HcclResult::HCCL_E_PARA);

    u32 myRank = topoInfo->userRank;
    std::vector<CommProtocol> expectedProtocols;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));

    for (u32 rank : subcommInfo[COMM_LEVEL0]) {
        if (rank == topoInfo->userRank) {
            continue;
        }
        size_t channelCountBefore = channels.size();

        CommLink* linkList = nullptr;
        u32 listSize;
        CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, rank, &linkList, &listSize));

        if (listSize == 0) {
            if (linkRequired) {
                HCCL_ERROR("[%s] No intra-frame link between myRank=%u and rank=%u.", tag.c_str(), myRank, rank);
                return HcclResult::HCCL_E_INTERNAL;
            }
            HCCL_WARNING("[%s] No inter-frame link between myRank=%u and rank=%u.", tag.c_str(), myRank, rank);
            continue;
        }

        std::vector<CommLink> links(linkList, linkList + listSize);
        bool protocolFound = false;
        CHK_RET(ProcessLinkForProtocol(
            comm, expectedProtocols, links, myRank, rank, netLayer, channels, protocolFound, tag));

        if (channels.size() == channelCountBefore) {
            if (linkRequired) {
                HCCL_ERROR(
                    "[%s] No matching protocol intra-frame link between myRank=%u and rank=%u.", tag.c_str(), myRank,
                    rank);
                return HcclResult::HCCL_E_INTERNAL;
            }
            HCCL_WARNING(
                "[%s] No matching protocol inter-frame link between myRank=%u and rank=%u.", tag.c_str(), myRank, rank);
        }
    }
#else
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)subcommInfo;
    (void)channels;
    (void)netLayer;
    (void)tag;
    (void)linkRequired;
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestMesh1DLevel0(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
    return CalcChannelRequestMesh1DByLevel(
        comm, param, topoInfo, subcommInfo, channels, 0, "CalcChannelRequestMesh1DLevel0", true);
}

HcclResult CalcChannelRequestMesh1DLevel1(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
    return CalcChannelRequestMesh1DByLevel(
        comm, param, topoInfo, subcommInfo, channels, 1, "CalcChannelRequestMesh1DLevel1", false);
}

HcclResult CalcChannelRequestMesh2D(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#ifndef AICPU_COMPILE
    channels.clear();
    u32 myRank = topoInfo->userRank; // 全局rankId

    std::set<u32> connectRanks;
    if (subcommInfo.size() == 2) { // 2D Mesh
        CHK_RET(CalcMesh2DChannelConnect(myRank, subcommInfo, connectRanks));
    }
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
    CommProtocol protocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
    if (param.engine == CommEngine::COMM_ENGINE_AIV && param.opExecuteConfig != OpExecuteConfig::AIV_URMA) {
        protocol = CommProtocol::COMM_PROTOCOL_UB_MEM;
    }
#else
    // 8.5.0 CANN 无 UB_CTP/UB_MEM 等枚举值；CalcChannelRequestMesh2D 整体属 9.0.0 新特性，
    // 主源已由算子入口 GetHcommVersion() 守护避免运行时调用；8.5.0 下用 HCCS 协议占位仅为可编
    CommProtocol protocol = CommProtocol::COMM_PROTOCOL_HCCS;
    (void)param;
#endif

    for (u32 rank : connectRanks) {
        HcclChannelDesc channelDesc;
        HcclChannelDescInit(&channelDesc, 1);
        channelDesc.remoteRank = rank;
        CommLink* linkList = nullptr;
        u32 listSize;
        CHK_RET(HcclRankGraphGetLinks(comm, 0, myRank, channelDesc.remoteRank, &linkList, &listSize));
        bool protocolExists = false;
        for (u32 idx = 0; idx < listSize; idx++) {
            CommLink link = linkList[idx];
            if (link.linkAttr.linkProtocol == protocol) {
                channelDesc.localEndpoint.protocol = link.srcEndpointDesc.protocol;
                channelDesc.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
                channelDesc.localEndpoint.loc = link.srcEndpointDesc.loc;
                channelDesc.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
                channelDesc.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
                channelDesc.remoteEndpoint.loc = link.dstEndpointDesc.loc;
                protocolExists = true;
                HCCL_INFO(
                    "[%s]Add channel request between %zu and %zu with protocol %zu type %u", __func__, myRank,
                    channelDesc.remoteRank, link.dstEndpointDesc.protocol, link.srcEndpointDesc.commAddr.type);
                break;
            }
        }
        CHK_PRT_RET(
            !protocolExists,
            HCCL_ERROR(
                "[%s] protocol[%u] does not exist between %zu and %zu", __func__, protocol, myRank,
                channelDesc.remoteRank),
            HCCL_E_NOT_FOUND);
        channelDesc.channelProtocol = protocol;
        channelDesc.notifyNum = NORMAL_NOTIFY_NUM;
        channels.push_back(channelDesc);
    }
#endif
    return HCCL_SUCCESS;
}

HcclResult ProcessLinkForProtocolNhr(
    HcclComm comm, const std::vector<CommProtocol>& expectedProtocols, const std::vector<CommLink>& linkList,
    u32 myRank, u32 remoteRank, uint32_t netLayer, std::vector<HcclChannelDesc>& channels, bool& protocolFound)
{
    return ProcessLinkForProtocol(
        comm, expectedProtocols, linkList, myRank, remoteRank, netLayer, channels, protocolFound,
        std::string("[CalcLevel1ChannelRequestNhr]"));
}

#ifndef AICPU_COMPILE
static bool IsUbMultiChannelProtocol(CommProtocol protocol)
{
    if (protocol == CommProtocol::COMM_PROTOCOL_UB_CTP) {
        return true;
    }
#if CANN_VERSION_NUM >= CANN_VERSION(9, 2, 0)
    if (protocol == CommProtocol::COMM_PROTOCOL_UB_RTP) {
        return true;
    }
#endif
    return false;
}

static void
DuplicateUbMultiChannelDescs(std::vector<HcclChannelDesc>& channels, size_t channelCountBefore, u32 multiChannelNum)
{
    if (multiChannelNum <= 1) {
        return;
    }
    std::vector<HcclChannelDesc> newChannels(channels.begin() + channelCountBefore, channels.end());
    for (const auto& desc : newChannels) {
        u32 duplicateCount = (IsUbMultiChannelProtocol(desc.channelProtocol)) ? (multiChannelNum - 1) : 0;
        for (u32 n = 0; n < duplicateCount; ++n) {
            channels.push_back(desc);
        }
    }
}
#endif

HcclResult CalcChannelRequestNhr(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    u32 multiChannelNum = 1;
    if (param.engine == CommEngine::COMM_ENGINE_AICPU_TS) {
        CHK_RET(GetUbMultiChannelNum(comm, multiChannelNum));
    }
    HCCL_DEBUG(" %s multiChannelNum is %u ", __func__, multiChannelNum);
    std::set<u32> connectRanks;
    u32 myRank = topoInfo->userRank;
    auto it = std::find(subcommInfo[0].begin(), subcommInfo[0].end(), myRank);
    CHK_PRT_RET(
        (it == subcommInfo[0].end()), HCCL_ERROR("[CollAlgFactory] [channel] Rank [%d] is not in commInfo.", myRank),
        HcclResult::HCCL_E_PARA);

    u32 localRank = std::distance(subcommInfo[0].begin(), it);
    u32 localRankSize = subcommInfo[0].size();
    CHK_RET(CalcNHRChannelConnect(localRank, localRankSize, INVALID_VALUE_RANKID, connectRanks));

    // 无 layer 1 时，layer 0 Mesh 和 NHR 子通信域都覆盖全域则优先尝试 layer 0。
    const bool preferLayer0ForFullGroup = topoInfo->level0Topo == Level0Shape::MESH_1D && topoInfo->topoLevelNums == 1
                                          && localRankSize == topoInfo->userRankSize;

    // 根据engine获取期望的协议类型列表
    std::vector<CommProtocol> expectedProtocols;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));

    for (u32 rankIdx : connectRanks) {
        size_t channelCountBefore = channels.size();
        uint32_t* netLayers;
        uint32_t netLayerNum;
        CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
        std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
        bool hasLayerOne = std::find(netLayersVector.begin(), netLayersVector.end(), 1U) != netLayersVector.end();
        for (auto netLayer : netLayersVector) {
            // 无 layer 1 时，全域 Mesh 和 PCIE-SW 场景允许在 layer 0 建链；
            // 存在 layer 1（如单框 L0 Mesh + L1 CLOS 并发）时，NHR 仍须跳过 layer 0 以保留 L1 建链。
            const bool isNeedLevel0NhrChannel = !hasLayerOne
                                                && (preferLayer0ForFullGroup
                                                    || ((topoInfo->level0Topo == Level0Shape::CLOS
                                                         || topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS)
                                                        && topoInfo->serverNum == 1));
            HCCL_INFO(
                "[CalcChannelRequestNhr] isNeedLevel0NhrChannel[%d] Need to calc NHR channel in level0",
                isNeedLevel0NhrChannel);
            if (netLayerNum > 1 && netLayer == 0 && !isNeedLevel0NhrChannel) {
                continue;
            }
            CommLink* linkList = nullptr;
            u32 listSize;
            CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, subcommInfo[0][rankIdx], &linkList, &listSize));

            if (listSize == 0) {
                continue;
            }

            std::vector<CommLink> links(linkList, linkList + listSize);
            bool protocolFound = false;
            CHK_RET(ProcessLinkForProtocolNhr(
                comm, expectedProtocols, links, myRank, subcommInfo[0][rankIdx], netLayer, channels, protocolFound));

            if (channels.size() > channelCountBefore) {
                break;
            }
        }

        HCCL_INFO(
            "[CalcChannelRequestNhr] myRank=%u, remoteRank=%u, channelsCreated=%zu, totalChannels=%zu.", myRank,
            subcommInfo[0][rankIdx], channels.size() - channelCountBefore, channels.size());

        CHK_PRT_RET(
            channels.size() == channelCountBefore,
            HCCL_ERROR(
                "[CalcChannelRequestNhr] Failed to create channel between myRank=%u and rank=%u, there is no link.",
                myRank, subcommInfo[0][rankIdx]),
            HcclResult::HCCL_E_INTERNAL);

        DuplicateUbMultiChannelDescs(channels, channelCountBefore, multiChannelNum);
    }
#endif
    return HCCL_SUCCESS;
}

#ifndef AICPU_COMPILE
// 与 CalcChannelRequestNhr/ProcessLinkForProtocol 同口径的单对建链数计数版(层选择、协议匹配、
// 源 die 去重、UB 多通道复制)，只计数不建 desc，两处口径须同步修改。返回 0 表示该对无链路或链路
// 查询失败(返回码见 queryRet)：rank graph 只覆盖涉及本宿主机的对，完全远端对本进程不可见
static u32 CountNhrPairChannelNum(
    HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, const std::vector<std::vector<u32>>& subcommInfo,
    u32 srcRank, u32 dstIdx, const std::vector<CommProtocol>& expectedProtocols, bool preferLayer0ForFullGroup,
    u32 multiChannelNum, const std::vector<uint32_t>& netLayers, bool hasLayerOne, HcclResult& queryRet)
{
    u32 pairChannelNum = 0;
    for (auto netLayer : netLayers) {
        // 无 layer 1 时，layer 0 Mesh 和 NHR 子通信域都覆盖全域则优先尝试 layer 0（与请求路径一致）
        const bool isNeedLevel0NhrChannel
            = !hasLayerOne
              && (preferLayer0ForFullGroup
                  || ((topoInfo->level0Topo == Level0Shape::CLOS || topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS)
                      && topoInfo->serverNum == 1));
        if (netLayers.size() > 1 && netLayer == 0 && !isNeedLevel0NhrChannel) {
            continue;
        }
        CommLink* linkList = nullptr;
        u32 listSize = 0;
        queryRet = HcclRankGraphGetLinks(comm, netLayer, srcRank, subcommInfo[0][dstIdx], &linkList, &listSize);
        if (queryRet != HCCL_SUCCESS) {
            return 0;
        }
        if (listSize == 0) {
            continue;
        }
        u32 count = 0;
        bool matchedIsUbMulti = false;
        std::set<EndpointAttrDieId> seenDie;
        for (auto expectedProtocol : expectedProtocols) {
            for (u32 idx = 0; idx < listSize; idx++) {
                if (linkList[idx].linkAttr.linkProtocol != expectedProtocol) {
                    continue;
                }
                // rank graph 只登记本进程 rank 的端点信息：源 rank 非本进程时 die 不可查，不做源 die 去重直接计数。
                // 不去重只会让该对计数偏大，不影响由链路最少的对决定的全域最小值；前提是弱链路对没有落在同一源
                // die 上的多条同协议链路(现有的不等链路形态里弱链路对都只有 1 条链路)
                bool shouldAdd = true;
                if (srcRank == topoInfo->userRank) {
                    EndpointAttrDieId dieId = 0;
                    HcclResult dieRet = HcclRankGraphGetEndpointInfo(
                        comm, srcRank, &linkList[idx].srcEndpointDesc, ENDPOINT_ATTR_DIE_ID, sizeof(dieId), &dieId);
                    if (dieRet == HCCL_SUCCESS) {
                        shouldAdd = seenDie.insert(dieId).second;
                    }
                }
                if (shouldAdd) {
                    count++;
                }
            }
            if (count > 0) {
                matchedIsUbMulti = IsUbMultiChannelProtocol(expectedProtocol);
                break;
            }
        }
        if (count > 0) {
            pairChannelNum = count;
            if (multiChannelNum > 1 && matchedIsUbMulti) {
                pairChannelNum = count * multiChannelNum;
            }
            break;
        }
    }
    return pairChannelNum;
}
#endif

HcclResult CalcNhrDomainChannelMin(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, u32& domainChannelMin)
{
#ifndef AICPU_COMPILE
    const u32 myRank = topoInfo->userRank;
    auto it = std::find(subcommInfo[0].begin(), subcommInfo[0].end(), myRank);
    CHK_PRT_RET(
        (it == subcommInfo[0].end()), HCCL_ERROR("[CalcNhrDomainChannelMin] Rank [%u] is not in commInfo.", myRank),
        HcclResult::HCCL_E_PARA);
    const u32 localRankSize = subcommInfo[0].size();
    // 全域一致切分只用于 960：跨超节点的设备侧链路少于超节点内(如 UBG 出超)是 960 才有的组网，
    // 其余机型各对端链路数相等，本地最小值就是全域最小值。此时保持传入的本地最小值不变(运行期通道表
    // 由同一份建链请求生成，重算的本地最小值不会大于它，这个值被下发也不会触发钳制)，不查询任何信息
    if (topoInfo->deviceType != HcclDevType::DEV_TYPE_960) {
        HCCL_INFO(
            "[CalcNhrDomainChannelMin] deviceType[%u] is not 960, keep local min[%u], no scan needed.",
            static_cast<u32>(topoInfo->deviceType), domainChannelMin);
        return HCCL_SUCCESS;
    }
    // 本地最小值已是单链路下限(全域值不可能更小)，或单 rank 子通信域没有对端时不扫描
    if (domainChannelMin == 1 || localRankSize == 1) {
        HCCL_INFO(
            "[CalcNhrDomainChannelMin] localRankSize=%u, local min=%u, no scan needed.", localRankSize,
            domainChannelMin);
        return HCCL_SUCCESS;
    }

    u32 multiChannelNum = 1;
    if (param.engine == CommEngine::COMM_ENGINE_AICPU_TS) {
        CHK_RET(GetUbMultiChannelNum(comm, multiChannelNum));
    }
    std::vector<CommProtocol> expectedProtocols;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));

    // 与 CalcChannelRequestNhr 一致的层选择前置条件
    const bool preferLayer0ForFullGroup = topoInfo->level0Topo == Level0Shape::MESH_1D && topoInfo->topoLevelNums == 1
                                          && localRankSize == topoInfo->userRankSize;

    // 逐 rank 扫 ±2^k 连接集，取本进程可见对的最小建链数。完全远端对(两端都在其他宿主机)本进程
    // 不可见，跳过：类均匀链路结构下最弱链路类的对必涉及本宿主机，各 rank 算得的最小值一致；
    // 命中单链路下限即提前收敛(见循环内)
    uint32_t* netLayers = nullptr;
    uint32_t netLayerNum = 0;
    CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
    std::vector<uint32_t> netLayersVector;
    if (netLayers != nullptr) {
        netLayersVector.assign(netLayers, netLayers + netLayerNum);
    }
    bool hasLayerOne = std::find(netLayersVector.begin(), netLayersVector.end(), 1U) != netLayersVector.end();

    u32 domainMin = UINT32_MAX;
    u32 visiblePairNum = 0;
    u32 invisiblePairNum = 0;
    // ±2^k 连接集只与通信域大小有关：步长按 rank 0 算一次，各 rank 的连接集由步长平移得到
    std::set<u32> rankOffsets;
    CHK_RET(CalcNHRChannelConnect(0, localRankSize, INVALID_VALUE_RANKID, rankOffsets));
    for (u32 srcLocalIdx = 0; srcLocalIdx < localRankSize; srcLocalIdx++) {
        for (u32 rankOffset : rankOffsets) {
            const u32 dstIdx = (srcLocalIdx + rankOffset) % localRankSize;
            HcclResult queryRet = HCCL_SUCCESS;
            u32 pairChannelNum = CountNhrPairChannelNum(
                comm, topoInfo, subcommInfo, subcommInfo[0][srcLocalIdx], dstIdx, expectedProtocols,
                preferLayer0ForFullGroup, multiChannelNum, netLayersVector, hasLayerOne, queryRet);
            // 查询失败按失败返回，错误码原样透传(与建链请求路径一致)：带着不完整的扫描结果钳制，会让这个 rank
            // 与其余 rank 的切分口径不一致
            CHK_PRT_RET(
                queryRet != HCCL_SUCCESS,
                HCCL_ERROR(
                    "[CalcNhrDomainChannelMin] rank graph query failed, srcRank[%u], dstRank[%u], ret[%d].",
                    subcommInfo[0][srcLocalIdx], subcommInfo[0][dstIdx], static_cast<int>(queryRet)),
                queryRet);
            if (pairChannelNum == 0) {
                invisiblePairNum++;
                continue;
            }
            visiblePairNum++;
            if (pairChannelNum < domainMin) {
                domainMin = pairChannelNum;
            }
            // 单链路下限即全域最小值下界，命中即停止；每对至少 2 条链路的等链路域要扫完全部连接对才能确认
            if (domainMin == 1) {
                break;
            }
        }
        if (domainMin == 1) {
            break;
        }
    }
    // 本进程 rank 自己的对总能查到，一个可见对都没有只可能是链路恢复异常：按失败返回，不把未收敛的本地值
    // 作为全域值下发(走到这里时通信域多于 1 个 rank)
    CHK_PRT_RET(
        visiblePairNum == 0,
        HCCL_ERROR(
            "[CalcNhrDomainChannelMin] localRankSize=%u, no visible pair, invisiblePairNum=%u.", localRankSize,
            invisiblePairNum),
        HcclResult::HCCL_E_INTERNAL);
    domainChannelMin = std::min(domainChannelMin, domainMin);
    HCCL_INFO(
        "[CalcNhrDomainChannelMin] localRankSize=%u, domainChannelMin=%u, visiblePairNum=%u, "
        "invisiblePairNum=%u.",
        localRankSize, domainChannelMin, visiblePairNum, invisiblePairNum);
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestNhrHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    CHK_PTR_NULL(topoInfo);
    CHK_PRT_RET(
        subcommInfo.empty() || subcommInfo[COMM_LEVEL0].empty(),
        HCCL_ERROR("[CalcChannelRequestNhrHighestHostRoce] subcommInfo is empty."), HCCL_E_PARA);

    const u32 myRank = topoInfo->userRank;
    auto rankIt = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), myRank);
    CHK_PRT_RET(
        rankIt == subcommInfo[COMM_LEVEL0].end(),
        HCCL_ERROR("[CalcChannelRequestNhrHighestHostRoce] Rank [%u] is not in commInfo.", myRank), HCCL_E_PARA);

    const u32 localRank = std::distance(subcommInfo[COMM_LEVEL0].begin(), rankIt);
    const u32 localRankSize = subcommInfo[COMM_LEVEL0].size();
    std::set<u32> connectRankIndexes;
    CHK_RET(CalcNHRChannelConnect(localRank, localRankSize, INVALID_VALUE_RANKID, connectRankIndexes));

    std::vector<u32> remoteRanks;
    remoteRanks.reserve(connectRankIndexes.size());
    for (u32 rankIdx : connectRankIndexes) {
        CHK_PRT_RET(
            rankIdx >= localRankSize,
            HCCL_ERROR(
                "[CalcChannelRequestNhrHighestHostRoce] Invalid rank index [%u], rank size [%u].", rankIdx,
                localRankSize),
            HCCL_E_INTERNAL);
        remoteRanks.push_back(subcommInfo[COMM_LEVEL0][rankIdx]);
    }
    CHK_RET(CalcHighestHostRoceChannels(comm, myRank, remoteRanks, "[CalcChannelRequestNhrHighestHostRoce]", channels));
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestRhdHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    CHK_PTR_NULL(topoInfo);
    CHK_PRT_RET(
        subcommInfo.empty() || subcommInfo[COMM_LEVEL0].empty(),
        HCCL_ERROR("[CalcChannelRequestRhdHighestHostRoce] subcommInfo is empty."), HCCL_E_PARA);

    const u32 myRank = topoInfo->userRank;
    auto rankIt = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), myRank);
    CHK_PRT_RET(
        rankIt == subcommInfo[COMM_LEVEL0].end(),
        HCCL_ERROR("[CalcChannelRequestRhdHighestHostRoce] Rank [%u] is not in commInfo.", myRank),
        HcclResult::HCCL_E_PARA);

    const u32 localRank = std::distance(subcommInfo[COMM_LEVEL0].begin(), rankIt);
    const u32 localRankSize = subcommInfo[COMM_LEVEL0].size();
    // RHD 对端全集（全 root 并集，与运行时同源口径、按构造对称）：PRE/POST 配对 ∪ MAIN
    // 各步对端。2 幂退化时为 ±2^k，与 NHR 连接集一致（建链请求逐字节等同原口径）
    std::set<u32> connectRankIndexes;
    CHK_RET(CalcRhdConnectRanks(localRankSize, localRank, connectRankIndexes));

    std::vector<u32> remoteRanks;
    remoteRanks.reserve(connectRankIndexes.size());
    for (u32 rankIdx : connectRankIndexes) {
        CHK_PRT_RET(
            rankIdx >= localRankSize,
            HCCL_ERROR(
                "[CalcChannelRequestRhdHighestHostRoce] Invalid rank index [%u], rank size [%u].", rankIdx,
                localRankSize),
            HCCL_E_INTERNAL);
        remoteRanks.push_back(subcommInfo[COMM_LEVEL0][rankIdx]);
    }
    CHK_RET(CalcHighestHostRoceChannels(comm, myRank, remoteRanks, "[CalcChannelRequestRhdHighestHostRoce]", channels));
#endif
    return HCCL_SUCCESS;
}

#if !defined(AICPU_COMPILE) && CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
// union按type复用同一块内存, 仅前缀有效, 尾部字节构造路径不同不保证相等, 按type取有效长度比较
static bool IsCommAddrEqual(const CommAddr& addr0, const CommAddr& addr1)
{
    if (addr0.type != addr1.type) {
        return false;
    }
    switch (addr0.type) {
        case COMM_ADDR_TYPE_IP_V4:
            return memcmp(&addr0.id, &addr1.id, sizeof(addr0.id)) == 0;
        case COMM_ADDR_TYPE_IP_V6:
            return memcmp(&addr0.addr6, &addr1.addr6, sizeof(addr0.addr6)) == 0;
        // ID端点union内容为构造残留值不承载地址身份, 与hcomm侧MatchEndpointByAddr一致: type相等即相等
        case COMM_ADDR_TYPE_ID:
            return true;
        default:
            return memcmp(addr0.eid, addr1.eid, sizeof(addr0.eid)) == 0;
    }
}

static bool IsEndPointEqual(EndpointDesc& endPoint0, EndpointDesc& endPoint1)
{
    HCCL_INFO(
        "endPoint0:phyId[%u], protocol[%u], addr.type[%u], addr.id[%u]", endPoint0.loc.device.devPhyId,
        endPoint0.protocol, endPoint0.commAddr.type, endPoint0.commAddr.id);
    HCCL_INFO(
        "endPoint1:phyId[%u], protocol[%u], addr.type[%u], addr.id[%u]", endPoint1.loc.device.devPhyId,
        endPoint1.protocol, endPoint1.commAddr.type, endPoint1.commAddr.id);
    if (endPoint0.protocol == CommProtocol::COMM_PROTOCOL_PCIE) {
        return (endPoint0.protocol == endPoint1.protocol) && (endPoint0.commAddr.type == endPoint1.commAddr.type);
    }
    return (endPoint0.protocol == endPoint1.protocol) && IsCommAddrEqual(endPoint0.commAddr, endPoint1.commAddr);
}

static bool IsPortEqual(EndpointDesc& endPoint0, EndpointDesc& endPoint1, bool isIsolation)
{
    HCCL_INFO(
        "[IsPortEqual] eidEndPoint0[%d], eidEndPoint1[%d], isIsolation[%d]", endPoint0.commAddr.eid[PORT_IDX],
        endPoint1.commAddr.eid[PORT_IDX], isIsolation);
    const u32 PORTVAL = 127;
    if (isIsolation) {
        return (
            (endPoint0.commAddr.eid[PORT_IDX] == endPoint1.commAddr.eid[PORT_IDX])
            && (endPoint0.commAddr.eid[PORT_IDX] != PORTVAL));
    } else {
        return (
            (endPoint0.commAddr.eid[PORT_IDX] == endPoint1.commAddr.eid[PORT_IDX])
            && (endPoint0.commAddr.eid[PORT_IDX] == PORTVAL));
    }
}
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)

HcclResult GetTopoTypeByLink(HcclComm comm, uint32_t netLayer, CommLink& link, CommTopo& topoType)
{
#if defined(AICPU_COMPILE) || CANN_VERSION_NUM < CANN_VERSION(9, 1, 0)
    // 9.1.0 之前不使用 HcclRankGraphGetEndpointNum / GetEndpointDesc / GetTopoType 等新 API，
    // 且 CommAddr.eid 字段也不存在；整函数在 8.5.0 下不提供真实实现（上游在 9.0.0 新路径里调用，
    // 入口版本号守护后 8.5.0 永远走不到这里）。
    (void)comm;
    (void)netLayer;
    (void)link;
    (void)topoType;
    return HCCL_SUCCESS;
#else
    uint32_t* topoInstList = nullptr;
    uint32_t listSize;
    CHK_RET(HcclRankGraphGetTopoInstsByLayer(comm, netLayer, &topoInstList, &listSize)); // 获取当前rank的所有TopoInst
    HCCL_INFO("[%s][%u] listSize = %u", __func__, __LINE__, listSize);

    for (uint32_t topoInstIdx = 0; topoInstIdx < listSize; topoInstIdx++) { // 遍历topoInst
        uint32_t topoInstId = topoInstList[topoInstIdx];
        uint32_t endPointNum = 0;
        CHK_RET(HcclRankGraphGetEndpointNum(comm, netLayer, topoInstId, &endPointNum));
        // 0是合法结果: 该topoInst上没有接口/协议时就是0, link必然不属于它
        if (endPointNum == 0) {
            HCCL_WARNING("[%s] endpoint num is 0 at layer[%u], inst[%u], continue.", __func__, netLayer, topoInstId);
            continue;
        }
        // 合理性阈值: 端点数是纯本地量(接口数x协议数), 超限只可能是HCOMM侧异常, 同时防止按垃圾值分配超大vector
        // 跳过该inst继续匹配其余inst; 若link恰属于该inst, 函数最终返回HCCL_E_INTERNAL
        if (endPointNum > ENDPOINT_NUM_SANITY_LIMIT) {
            HCCL_WARNING(
                "[%s]implausible endpoint num[%u] at layer[%u] inst[%u], skip", __func__, endPointNum, netLayer,
                topoInstId);
            continue;
        }
        // num是实际写入条数的上界(GetEndpointDesc会回写实际条数), 以回写的actualNum为准遍历
        std::vector<EndpointDesc> endPointDescs(endPointNum);
        uint32_t actualNum = endPointNum;
        CHK_RET(HcclRankGraphGetEndpointDesc(comm, netLayer, topoInstId, &actualNum, endPointDescs.data()));
        // 回写超过请求值说明HCOMM侧异常, 按请求容量继续遍历会越界, 局部降级并告警
        if (actualNum > endPointNum) {
            HCCL_WARNING(
                "[%s]endpoint descNum[%u] exceeds requested[%u] at layer[%u] inst[%u], skip", __func__, actualNum,
                endPointNum, netLayer, topoInstId);
            continue;
        }
        endPointDescs.resize(actualNum);

        for (uint32_t endPointIdx = 0; endPointIdx < actualNum; endPointIdx++) {
            EndpointDesc endPoint = endPointDescs[endPointIdx];
            if (IsEndPointEqual(link.srcEndpointDesc, endPoint)
                == true) { // 当前TopoInst和link的endPoint相同，说明link属于当前TopoInst
                // 先匹配endpoint归属再获取topoType赋值：失败路径不污染出参，且不中断无关topoInst的遍历
                const HcclResult ret = HcclRankGraphGetTopoType(comm, netLayer, topoInstId, &topoType);
                if (ret != HCCL_SUCCESS) {
                    HCCL_ERROR(
                        "[%s] get topo type failed, layer[%u], inst[%u], ret[%d].", __func__, netLayer, topoInstId,
                        static_cast<int>(ret));
                    return ret;
                }
                HCCL_DEBUG(
                    "[%s]topoInstId=%u, endPointNum=%u, actualNum=%u, topoType=%u", __func__, topoInstId, endPointNum,
                    actualNum, topoType);
                return HCCL_SUCCESS;
            }
        }
        HCCL_WARNING("[%s]No Endpoint matches on TopoInst[%u].", __func__, topoInstId);
    }
    HCCL_WARNING("[%s]Cannot get TopoType by Link.", __func__);
    return HCCL_E_INTERNAL;
#endif
}

/*
 *   获取link对应的channel。对于2个rank之间，存在多条link的场景，会优先获取指定TopoType的1条channel。
 *   如果多条link都没有指定的TopoType，则返回第一条link对应的channel。
 *   与对端在所有netLayer均查不到link（完全无链路）时返回HCCL_E_INTERNAL，不再静默返回成功，
 *   以拦截空channel列表沿调用链传递（Issue #838）。
 */
HcclResult ProcessLinksForChannel(
    HcclComm comm, u32 myRank, u32 rank, std::vector<HcclChannelDesc>& channels, CommTopo priorityTopo,
    u32 topoLevelNums)
{
#ifndef AICPU_COMPILE
    size_t channelCountBefore = channels.size();
    uint32_t* netLayers;
    uint32_t netLayerNum;
    CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
    std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
    for (auto netLayer : netLayersVector) {
        CommLink* linkList = nullptr;
        u32 listSize;
        CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, rank, &linkList, &listSize));
        HCCL_INFO("[CalcChannelRequestWithPriorTopo] netLayer=%u, linkListSize=%u", netLayer, listSize);

        if (listSize == 0) {
            HCCL_WARNING(
                "[CalcChannelRequestWithPriorTopo]There is no link between rank[%u] and rank[%u] in layer[%u].", myRank,
                rank, netLayer);
            // 多层拓扑: 跳过当前层继续查找下一层; 单层拓扑: 直接退出
            if (topoLevelNums > 1) {
                continue;
            }
            break;
        }

        uint32_t priorityLink = 0;
        CommTopo topoType;
        if (netLayer == 0) {
            HCCL_INFO("[CalcChannelRequestWithPriorTopo] netLayerNum > 1 && netLayer == 0, select the link according "
                      "to priorityTopo.");
            for (u32 idx = 0; idx < listSize; idx++) {
                CHK_RET(GetTopoTypeByLink(comm, netLayer, linkList[idx], topoType));
                if (topoType == priorityTopo) {
                    priorityLink = idx;
                    HCCL_INFO(
                        "[CalcChannelRequestWithPriorTopo] Found link[%u] with priority topotype[%u].", idx, topoType);
                    break;
                }
            }
        }

        CHK_RET(CreateChannelFromLink(
            comm, myRank, rank, netLayer, priorityLink, linkList[priorityLink], "CalcChannelRequestWithPriorTopo",
            channels));

        if (netLayer == 0) {
            CHK_RET(GetTopoTypeByLink(comm, netLayer, linkList[priorityLink], topoType));
            HCCL_INFO(
                "[CalcChannelRequestWithPriorTopo]Add channel request between %u and %u with protocol %u "
                "and topoType %u. And Priority topoType is %u.",
                myRank, rank, linkList[priorityLink].dstEndpointDesc.protocol, topoType, priorityTopo);
        }

        if (listSize > 0) {
            break;
        }
    }

    // 与对端遍历所有netLayer均未建链时在源头报错，避免空channel列表沿调用链静默传递、错误延迟到kernel
    // 执行期才暴露(Issue #838)。与CalcChannelRequestMesh1D/CalcChannelRequestNhrMultiJetty/
    // CalcChannelRequestMeshClosMultiJetty的既有逐对端检查保持一致。
    CHK_PRT_RET(
        channels.size() == channelCountBefore,
        HCCL_ERROR(
            "[CalcChannelRequestWithPriorTopo] Failed to create channel between myRank=%u and rank=%u, there is no "
            "link.",
            myRank, rank),
        HcclResult::HCCL_E_INTERNAL);
#endif
    return HCCL_SUCCESS;
}

#ifndef AICPU_COMPILE
// 由链路两端 endpoint 构造 channelDesc（不做拓扑判断，供 MultiJetty 建链路径共用）
static void BuildChannelDescFromLink(const CommLink& link, u32 remoteRank, HcclChannelDesc& channelDesc)
{
    HcclChannelDescInit(&channelDesc, 1);
    channelDesc.remoteRank = remoteRank;
    channelDesc.localEndpoint.protocol = link.srcEndpointDesc.protocol;
    channelDesc.localEndpoint.commAddr = link.srcEndpointDesc.commAddr;
    channelDesc.localEndpoint.loc = link.srcEndpointDesc.loc;
    channelDesc.remoteEndpoint.protocol = link.dstEndpointDesc.protocol;
    channelDesc.remoteEndpoint.commAddr = link.dstEndpointDesc.commAddr;
    channelDesc.remoteEndpoint.loc = link.dstEndpointDesc.loc;
    channelDesc.channelProtocol = link.srcEndpointDesc.protocol;
    channelDesc.notifyNum = NORMAL_NOTIFY_NUM;
}
#endif

HcclResult ProcessLinksForChannelMutiJetty(
    HcclComm comm, CommProtocol& expectedProtocol, std::vector<CommLink>& linkList, u32 myRank, u32 remoteRank,
    uint32_t netLayer, std::vector<HcclChannelDesc>& channels, bool exceptMesh, bool isIsolation)
{
#ifndef AICPU_COMPILE
    CommTopo topoType;
    constexpr u32 MIN_PHY_COUNT = 8;
    if (linkList.size() < MIN_PHY_COUNT) {
        // 兼容性适配
        isIsolation = false;
    }
    HCCL_INFO(
        "[ProcessLinksForChannelMutiJetty] myRank=%u, remoteRank=%u, netLayer=%u, linkList.size()=%zu, exceptMesh=%d, "
        "isIsolation=%d",
        myRank, remoteRank, netLayer, linkList.size(), exceptMesh, isIsolation);
    std::vector<HcclChannelDesc> tempChannels;
#if CANN_VERSION_NUM < CANN_VERSION(9, 1, 0)
    // 9.1.0 之前不使用 ProcessLinksForChannelMutiJetty 等新 API，
    // 且 CommAddr.eid 字段也不存在；整函数在 8.5.0 下不提供真实实现（上游在 9.0.0 新路径里调用，
    // 入口版本号守护后 8.5.0 永远走不到这里）。
    (void)comm;
    (void)netLayer;
    (void)linkList;
    return HcclResult::HCCL_E_NOT_SUPPORT;
#else
    for (u32 idx = 0; idx < linkList.size(); idx++) {
        if (linkList[idx].linkAttr.linkProtocol != expectedProtocol) {
            continue;
        }
        CHK_RET(GetTopoTypeByLink(comm, netLayer, linkList[idx], topoType));
        HcclChannelDesc channelDesc;
        BuildChannelDescFromLink(linkList[idx], remoteRank, channelDesc);
        HCCL_INFO(
            "[CalcChannelRequestMeshClos]Get channel request between %u and %u with protocol %u "
            "and topoType %u.",
            myRank, channelDesc.remoteRank, channelDesc.remoteEndpoint.protocol, topoType);
        // CLOS 对角判断与 BuildMultiJettyChannelsForLayer 的就地判断条件一致（P2P 侧不经 CHK_RET 避免ERROR
        // call trace），修改筛选条件时两处需同步。
        if (topoType == CommTopo::COMM_TOPO_CLOS
            && IsPortEqual(linkList[idx].srcEndpointDesc, linkList[idx].dstEndpointDesc, isIsolation)) {
            tempChannels.push_back(channelDesc);
        } else if (topoType == CommTopo::COMM_TOPO_1DMESH && exceptMesh) {
            HCCL_INFO("[CalcChannelRequestMeshClos] Clear clos channels and add mesh channel.");
            tempChannels.clear();
            tempChannels.push_back(channelDesc);
            break;
        }
    }
    channels.insert(channels.end(), tempChannels.begin(), tempChannels.end());
    HCCL_INFO(
        "[ProcessLinksForChannelMutiJetty] myRank=%u, remoteRank=%u, channel.size=%zu, ", myRank, remoteRank,
        channels.size());
#endif
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestMesh1DWithPriorityTopo(
    HcclComm comm, const OpParam& param, const TopoInfo* topoInfo, const std::vector<std::vector<u32>>& subcommInfo,
    std::vector<HcclChannelDesc>& channels, CommTopo priorityTopo)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    u32 myRank = topoInfo->userRank;
    auto it = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), myRank);
    CHK_PRT_RET(
        (it == subcommInfo[COMM_LEVEL0].end()),
        HCCL_ERROR("[CollAlgFactory] [channel] Rank [%d] is not in commInfo.", myRank), HcclResult::HCCL_E_PARA);

    u32 topoLevelNums = static_cast<const TopoInfoWithNetLayerDetails*>(topoInfo)->topoLevelNums;
    for (u32 rank : subcommInfo[COMM_LEVEL0]) {
        if (rank != myRank) {
            CHK_RET(ProcessLinksForChannel(comm, myRank, rank, channels, priorityTopo, topoLevelNums));
        }
    }
    HCCL_INFO("[%s] success.", __func__);
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestNHRWithPriorityTopo(
    HcclComm comm, const OpParam& param, const TopoInfo* topoInfo, const std::vector<std::vector<u32>>& subcommInfo,
    std::vector<HcclChannelDesc>& channels, CommTopo priorityTopo)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    auto it = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), topoInfo->userRank);
    CHK_PRT_RET(
        (it == subcommInfo[COMM_LEVEL0].end()),
        HCCL_ERROR("[CollAlgFactory] [channel] Rank [%d] is not in commInfo.", topoInfo->userRank),
        HcclResult::HCCL_E_PARA);

    u32 topoLevelNums = static_cast<const TopoInfoWithNetLayerDetails*>(topoInfo)->topoLevelNums;
    std::set<u32> connectRanks;
    u32 localRank = std::distance(subcommInfo[0].begin(), it);
    u32 localRankSize = subcommInfo[0].size();
    u32 myRank = topoInfo->userRank;
    CHK_RET(CalcNHRChannelConnect(localRank, localRankSize, INVALID_VALUE_RANKID, connectRanks));

    for (u32 rank : connectRanks) {
        if (rank != localRank) {
            CHK_RET(ProcessLinksForChannel(comm, myRank, subcommInfo[0][rank], channels, priorityTopo, topoLevelNums));
        }
    }
    HCCL_INFO("[%s] success.", __func__);
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestNhrMultiJetty(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, bool isIsolation)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    std::set<u32> connectRanks;
    u32 myRank = topoInfo->userRank;
    auto it = std::find(subcommInfo[0].begin(), subcommInfo[0].end(), myRank);
    CHK_PRT_RET(
        (it == subcommInfo[0].end()), HCCL_ERROR("[CollAlgFactory] [channel] Rank [%d] is not in commInfo.", myRank),
        HcclResult::HCCL_E_PARA);

    u32 localRank = std::distance(subcommInfo[0].begin(), it);
    u32 localRankSize = subcommInfo[0].size();
    CHK_RET(CalcNHRChannelConnect(localRank, localRankSize, INVALID_VALUE_RANKID, connectRanks));
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
    CommProtocol expectedProtocol
        = (param.engine == CommEngine::COMM_ENGINE_AIV && param.opExecuteConfig != OpExecuteConfig::AIV_URMA) ?
              CommProtocol::COMM_PROTOCOL_UB_MEM :
              CommProtocol::COMM_PROTOCOL_UB_CTP;
#else
    // 8.5.0 CANN 无 UB_CTP/UB_MEM 等枚举值；
    // 主源已由算子入口 GetHcommVersion() 守护避免运行时调用；8.5.0 下用 HCCS 协议占位仅为可编
    CommProtocol expectedProtocol = CommProtocol::COMM_PROTOCOL_HCCS;
#endif
    for (u32 rankIdx : connectRanks) {
        size_t channelCountBefore = channels.size();
        uint32_t* netLayers;
        uint32_t netLayerNum;
        CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
        std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);

        for (auto netLayer : netLayersVector) {
            CommLink* linkList = nullptr;
            u32 listSize;
            CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, subcommInfo[0][rankIdx], &linkList, &listSize));
            if (listSize == 0) {
                continue;
            }
            std::vector<CommLink> links(linkList, linkList + listSize);
            if (rankIdx != localRank) {
                CHK_RET(ProcessLinksForChannelMutiJetty(
                    comm, expectedProtocol, links, myRank, subcommInfo[0][rankIdx], netLayer, channels, false,
                    isIsolation));
            }
            if (channels.size() > channelCountBefore) {
                break;
            }
        }

        CHK_PRT_RET(
            channels.size() == channelCountBefore,
            HCCL_ERROR(
                "[CalcChannelRequestNhrMultiJetty] Failed to create channel between myRank=%u and rank=%u, there is no "
                "link.",
                myRank, subcommInfo[0][rankIdx]),
            HcclResult::HCCL_E_INTERNAL);
    }
#endif
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestNhrMultiJettyUbx(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, u64 isoThreshold)
{
    // 防御性校验：入口层已校验 dataType，此处避免非法值越界查表/作除数。
    // channel.cc 同时编入 AICPU 侧，不能直接复用 host 侧 param_check.cc 的 HcomCheckDataType，
    // 故使用与其判定一致的合法值集合 VALID_HCCL_DATA_TYPES（排除 RESERVED 与保留 gap）。
    CHK_PRT_RET(
        VALID_HCCL_DATA_TYPES.find(param.DataDes.dataType) == VALID_HCCL_DATA_TYPES.end(),
        HCCL_ERROR(
            "[CalcChannelRequestNhrMultiJettyUbx] invalid dataType[%d]", static_cast<int>(param.DataDes.dataType)),
        HCCL_E_PARA);
    u64 perDataSize = DATATYPE_SIZE_TABLE[param.DataDes.dataType];
    u64 dataSize = param.DataDes.count * perDataSize;
    // 多机场景关闭 isolation，使用共享 binding 单通道
    bool isIsolation = (topoInfo->serverNum <= 1)
                       && !(IsAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH) || dataSize < isoThreshold);
    HCCL_INFO(
        "[CalcChannelRequestNhrMultiJettyUbx] serverNum[%u], superPodNum[%u], dataSize[%llu], isoThreshold[%llu], "
        "isIsolation[%d].",
        topoInfo->serverNum, topoInfo->superPodNum, dataSize, isoThreshold, static_cast<int>(isIsolation));
    std::vector<HcclChannelDesc> myChannelDescs;
    CHK_RET(CalcChannelRequestNhrMultiJetty(comm, param, topoInfo, subcommInfo, myChannelDescs, isIsolation));
    for (auto channel : myChannelDescs) {
        if (channel.channelProtocol == CommProtocol::COMM_PROTOCOL_UB_CTP) {
            channels.push_back(channel);
        }
    }
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestMeshClosMultiJetty(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, bool isIsolation,
    bool exceptMesh)
{
#ifndef AICPU_COMPILE
    (void)param;
    channels.clear();
    auto it = std::find(subcommInfo[COMM_LEVEL0].begin(), subcommInfo[COMM_LEVEL0].end(), topoInfo->userRank);
    CHK_PRT_RET(
        (it == subcommInfo[COMM_LEVEL0].end()),
        HCCL_ERROR(
            "[CollAlgFactory][channel][CalcChannelRequestMeshClosMultiJetty]  Rank [%d] is not in commInfo.",
            topoInfo->userRank),
        HcclResult::HCCL_E_PARA);
    u32 myRank = topoInfo->userRank;
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
    CommProtocol expectedProtocol
        = (param.engine == CommEngine::COMM_ENGINE_AIV && param.opExecuteConfig != OpExecuteConfig::AIV_URMA) ?
              CommProtocol::COMM_PROTOCOL_UB_MEM :
              CommProtocol::COMM_PROTOCOL_UB_CTP;
#else
    // 8.5.0 CANN 无 UB_CTP/UB_MEM 等枚举值；
    // 主源已由算子入口 GetHcommVersion() 守护避免运行时调用；8.5.0 下用 HCCS 协议占位仅为可编
    CommProtocol expectedProtocol = CommProtocol::COMM_PROTOCOL_HCCS;
#endif
    for (u32 rank : subcommInfo[COMM_LEVEL0]) {
        if (rank == topoInfo->userRank) {
            continue;
        }
        size_t channelCountBefore = channels.size();
        uint32_t* netLayers;
        uint32_t netLayerNum;
        CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
        std::vector<uint32_t> netLayersVector(netLayers, netLayers + netLayerNum);
        for (auto netLayer : netLayersVector) {
            CommLink* linkList = nullptr;
            u32 listSize;
            CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, rank, &linkList, &listSize));
            if (listSize == 0) {
                continue;
            }
            std::vector<CommLink> links(linkList, linkList + listSize);
            CHK_RET(ProcessLinksForChannelMutiJetty(
                comm, expectedProtocol, links, myRank, rank, netLayer, channels, exceptMesh, isIsolation));
            if (channels.size() > channelCountBefore) {
                break;
            }
        }
        CHK_PRT_RET(
            channels.size() == channelCountBefore,
            HCCL_ERROR(
                "[CalcChannelRequestMeshClos] Failed to create channel between myRank=%u and rank=%u, there is no "
                "link.",
                myRank, rank),
            HcclResult::HCCL_E_INTERNAL);
    }
#endif
    return HCCL_SUCCESS;
}

HcclResult CreateChannelRequestByRankId(
    HcclComm comm, const OpParam& param, u32 myRank, u32 remoteRank, std::vector<HcclChannelDesc>& channels,
    u32 channelRepeatNum)
{
#ifndef AICPU_COMPILE
    channels.clear();
    std::vector<CommProtocol> expectedProtocols;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));

    uint32_t* netLayers;
    uint32_t netLayerNum;
    CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));
    std::vector<uint32_t> netLayersVector = std::vector<uint32_t>(netLayers, netLayers + netLayerNum);

    for (auto netLayer : netLayersVector) {
        CommLink* linkList = nullptr;
        u32 listSize;
        CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, remoteRank, &linkList, &listSize));
        if (listSize == 0) {
            continue;
        }
        std::vector<CommLink> links(linkList, linkList + listSize);
        bool protocolFound = false;
        for (u32 i = 0; i < channelRepeatNum; i++) {
            CHK_RET(ProcessLinkForProtocol(
                comm, expectedProtocols, links, myRank, remoteRank, netLayer, channels, protocolFound,
                std::string("[CreateChannelRequestByRankId]")));
        }

        if (channels.size() > 0) {
            break;
        }
    }
    CHK_PRT_RET(
        channels.size() == 0,
        HCCL_ERROR(
            "[CreateChannelRequestByRankId] Failed to create channel between myRank=%u and rank=%u, there is no link.",
            myRank, remoteRank),
        HcclResult::HCCL_E_INTERNAL);

#endif
    return HCCL_SUCCESS;
}

#ifndef AICPU_COMPILE
// P2P Send/Recv 多通道建链专用，仅 CreateChannelRequestByRankIdMultiChannel 调用，集合通信不经过。
// 按拓扑类型筛出本层的 CLOS 对角链路并构造通道，拿不到或分类失败时返回空，由调用方回退单链路。
static HcclResult BuildMultiJettyChannelsForLayer(
    HcclComm comm, CommProtocol primaryProtocol, u32 myRank, u32 remoteRank, uint32_t netLayer,
    std::vector<HcclChannelDesc>& outChannels)
{
#if CANN_VERSION_NUM < CANN_VERSION(9, 1, 0)
    // 9.1.0 之前 GetTopoTypeByLink/IsPortEqual 无真实实现（CommAddr.eid 字段不存在），不提供多通道建链，
    // 由调用方回退单链路（与原经 ProcessLinksForChannelMutiJetty 返回 HCCL_E_NOT_SUPPORT 后的回退一致）。
    (void)comm;
    (void)primaryProtocol;
    (void)myRank;
    (void)remoteRank;
    (void)netLayer;
    (void)outChannels;
    return HCCL_SUCCESS;
#else
    CommLink* linkList = nullptr;
    u32 listSize = 0;
    CHK_RET(HcclRankGraphGetLinks(comm, netLayer, myRank, remoteRank, &linkList, &listSize));
    if (listSize == 0) {
        return HCCL_SUCCESS;
    }
    std::vector<CommLink> links(linkList, linkList + listSize);
    // 取 CLOS 对角 binding口（PG口）聚合通道：单通道已聚合全部物理端口带宽，P2P 两卡场景无需拆物理口
    // 不调 ProcessLinksForChannelMutiJetty（其内部 CHK_RET 会打 ERROR call trace），判断条件与之一致：
    // 任一链路分类失败则整层放弃，回退单链路；全部成功后才并入 outChannels
    std::vector<HcclChannelDesc> tempChannels;
    for (u32 idx = 0; idx < links.size(); idx++) {
        if (links[idx].linkAttr.linkProtocol != primaryProtocol) {
            continue;
        }
        CommTopo topoType;
        if (GetTopoTypeByLink(comm, netLayer, links[idx], topoType) != HcclResult::HCCL_SUCCESS) {
            return HCCL_SUCCESS;
        }
        if (topoType == CommTopo::COMM_TOPO_CLOS
            && IsPortEqual(links[idx].srcEndpointDesc, links[idx].dstEndpointDesc, false)) {
            HcclChannelDesc channelDesc;
            BuildChannelDescFromLink(links[idx], remoteRank, channelDesc);
            tempChannels.push_back(channelDesc);
        }
    }
    outChannels.insert(outChannels.end(), tempChannels.begin(), tempChannels.end());
    // PG口 eid 恒为 127 且每对 rank 唯一（多物理口在 hcomm 内聚合为单通道），无需排序配对

    // 无 CLOS 对角的拓扑（仅 mesh 单链路类型）回退原有单链路逻辑
    if (outChannels.empty()) {
        return HCCL_SUCCESS;
    }

    for (u32 idx = 0; idx < links.size(); idx++) {
        if (links[idx].linkAttr.linkProtocol != primaryProtocol) {
            continue;
        }
        CommTopo linkTopoType;
        // 拓扑不可分类的链路跳过（GetTopoTypeByLink 失败时已打 WARNING 日志）
        if (GetTopoTypeByLink(comm, netLayer, links[idx], linkTopoType) == HcclResult::HCCL_SUCCESS
            && linkTopoType == CommTopo::COMM_TOPO_1DMESH) {
            CHK_RET(CreateChannelFromLink(
                comm, myRank, remoteRank, netLayer, idx, links[idx], "BuildMultiJettyChannelsForLayer", outChannels));
            break;
        }
    }
    const size_t maxChannelNum = static_cast<size_t>(MAX_JETTY_NUM) + 1;
    if (outChannels.size() > maxChannelNum) {
        HCCL_WARNING(
            "[BuildMultiJettyChannelsForLayer] myRank=%u, rank=%u, multichannel num[%zu] exceeds maxChannelNum[%zu], "
            "truncated.",
            myRank, remoteRank, outChannels.size(), maxChannelNum);
        outChannels.resize(maxChannelNum);
    }
    return HCCL_SUCCESS;
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
}
#endif // AICPU_COMPILE

HcclResult CreateChannelRequestByRankIdMultiChannel(
    HcclComm comm, const OpParam& param, u32 myRank, u32 remoteRank, std::vector<HcclChannelDesc>& channels,
    u32 channelRepeatNum)
{
#ifndef AICPU_COMPILE
    channels.clear();
    std::vector<CommProtocol> expectedProtocols;
    CHK_RET(GetProtocolByEngine(param, expectedProtocols));

    if (!expectedProtocols.empty()) {
        uint32_t* netLayers = nullptr;
        uint32_t netLayerNum = 0;
        CHK_RET(HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum));

        for (uint32_t i = 0; i < netLayerNum; i++) {
            std::vector<HcclChannelDesc> multiChannels;
            CHK_RET(BuildMultiJettyChannelsForLayer(
                comm, expectedProtocols[0], myRank, remoteRank, netLayers[i], multiChannels));
            if (multiChannels.empty()) {
                continue;
            }
            channels = std::move(multiChannels);
            HCCL_INFO(
                "[CreateChannelRequestByRankIdMultiChannel] myRank=%u, rank=%u, use %zu multichannel(s) on "
                "netLayer=%u.",
                myRank, remoteRank, channels.size(), netLayers[i]);
            break;
        }
    }

    if (channels.empty()) {
        HCCL_INFO(
            "[CreateChannelRequestByRankIdMultiChannel] myRank=%u, rank=%u, no multichannel available, "
            "fallback to CreateChannelRequestByRankId.",
            myRank, remoteRank);
        CHK_RET(CreateChannelRequestByRankId(comm, param, myRank, remoteRank, channels, channelRepeatNum));
    }
#endif
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

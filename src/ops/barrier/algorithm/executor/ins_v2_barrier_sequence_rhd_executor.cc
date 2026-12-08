/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_v2_barrier_sequence_rhd_executor.h"
#include <algorithm>
#include <array>
#include <utility>
#include "executor_common_ops.h"
#include "ins_temp_barrier_mesh_1D.h"
#include "ins_temp_barrier_rhd_aicpu.h"
#include "ins_temp_barrier_rhd_dpu.h"
#include "topo_match_three_level.h"
#include "coll_alg_v2_exec_registry.h"
#include "alg_attrs_registry.h"
#ifndef AICPU_COMPILE
#include "cost_model.h"
#include "op_common.h"
#endif

namespace ops_hccl {

namespace {
    constexpr u32 BARRIER_TWO_LEVELS = 2;
    constexpr u32 BARRIER_THREE_LEVELS = 3;

    HcclResult CheckBarrierHierarchy(const AlgHierarchyInfoForAllLevel& hierarchy, u32 myRank, u32 levelNum)
    {
        CHK_PRT_RET(
            hierarchy.infos.size() != levelNum,
            HCCL_ERROR("[BarrierSequenceRhd] expected[%u] levels, got[%zu].", levelNum, hierarchy.infos.size()),
            HCCL_E_INTERNAL);
        // 二层和三层拓扑匹配均为本 rank 每层生成一个子通信域，Rail 和 GCD 拆分也遵循此约定。
        for (u32 levelIdx = 0; levelIdx < levelNum; ++levelIdx) {
            const auto& level = hierarchy.infos[levelIdx];
            CHK_PRT_RET(
                level.size() != 1 || level[0].empty()
                    || std::find(level[0].begin(), level[0].end(), myRank) == level[0].end(),
                HCCL_ERROR(
                    "[BarrierSequenceRhd] invalid subcomm: rank[%u] level[%u] subcommCount[%zu].", myRank, levelIdx,
                    level.size()),
                HCCL_E_PARA);
        }
        return HCCL_SUCCESS;
    }

    template <typename Template>
    HcclResult CalcBarrierLevelRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const std::vector<std::vector<u32>>& subCommRanks, AlgResourceRequest& request)
    {
        Template temp(param, topoInfo->userRank, subCommRanks);
        CHK_RET(temp.CalcRes(comm, param, topoInfo, request));
        CHK_PRT_RET(
            request.channels.size() != 1 || request.notifyNumPerThread.size() != request.slaveThreadNum,
            HCCL_ERROR("[BarrierSequenceRhd] invalid template resource request."), HCCL_E_INTERNAL);
        return HCCL_SUCCESS;
    }

    template <typename Template>
    HcclResult RunBarrierLevel(
        const OpParam& param, const AlgResourceCtxSerializable& resCtx,
        const std::map<u32, std::vector<ChannelInfo>>& channels, u32 level)
    {
        Template temp(param, resCtx.topoInfo.userRank, resCtx.algHierarchyInfo.infos[level]);
        TemplateResource resource;
        SetTemplateCommResource(resource, channels, resCtx);
        resource.isDpuThreadEnabled = resCtx.isDpuThreadEnabled;
        resource.dpuThread = resCtx.dpuThread;
        resource.dpuThreadNotifyIdxOnMain = resCtx.notifyNumOnMainThread + 1;
        resource.isHcommChannelDrainSupported = resCtx.isHcommChannelDrainSupported;
        TemplateDataParams data{};
        data.buffInfo.hcclBuff = resCtx.cclMem;
        data.repeatNum = 1;
        HCCL_INFO(
            "[BarrierSequenceRhd] rank[%u] level[%u] template[%s].", resCtx.topoInfo.userRank, level,
            temp.Describe().c_str());
        return temp.KernelRun(param, data, resource);
    }

#ifndef AICPU_COMPILE
    // 算法层与物理层的对应关系由拓扑匹配器裁决。
    TopoAttrs MakeBarrierRhdTopo(u8 levelNum, bool hostDpu, OpExecuteConfig engine, std::vector<AlgoType> algoTypes)
    {
        const bool allowRail = levelNum == BARRIER_TWO_LEVELS && !hostDpu;
        TopoAttrs topo;
        if (allowRail) {
            // 分轨拓扑最多四层。
            topo.maxTopoLevelNum = HCCL_LOGIC_TOPO_LEVEL_NUM;
        }
        topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D;
        topo.isHostDpuOnly = hostDpu;
        topo.supportDevTypes = {HcclDevType::DEV_TYPE_950};
        // 在选型阶段预检分组和端点位置，条件不满足时回退到默认选路。
        topo.topoPrecondCheck = [levelNum, hostDpu, engine, allowRail,
                                 algoTypes = std::move(algoTypes)](const TopoInfoWithNetLayerDetails* topoInfo) {
            if (topoInfo == nullptr) {
                return false;
            }
            const u32 railLayer = allowRail ? ResolveAicpuRailNetLayer(topoInfo) : INVALID_UINT;
            AlgAttrs attrs;
            attrs.engine = engine;
            attrs.algoTypes = algoTypes;
            AlgHierarchyInfoForAllLevel hierarchy;
            TopoInfoWithNetLayerDetails topo = *topoInfo;
            HcclResult matchRet;
            if (levelNum == BARRIER_TWO_LEVELS) {
                TopoMatchTwoLevel matcher;
                matchRet = matcher.MatchTopo(&topo, hierarchy, attrs);
            } else {
                TopoMatchThreeLevel matcher;
                matchRet = matcher.MatchTopo(&topo, hierarchy, attrs);
            }
            if (matchRet != HCCL_SUCCESS || hierarchy.infos.size() != levelNum || hierarchy.infos[0].empty()
                || hierarchy.physicalIdxForAlgoLevels.size() != levelNum) {
                return false;
            }
            // 匹配后的单成员 level0 组无需通信，物理实例可能没有设备链路；仅二级 HostDPU 支持，其余回退。
            const bool level0Degenerate = hierarchy.infos[0][0].size() < 2;
            const bool allowDegenerateLevel0 = hostDpu && levelNum == BARRIER_TWO_LEVELS;
            if (level0Degenerate && !allowDegenerateLevel0) {
                return false;
            }
            if (level0Degenerate) {
                HCCL_INFO(
                    "[BarrierSequenceRhd] rank[%u] level0 group degenerates to a single rank after topology matching.",
                    topoInfo->userRank);
            }
            for (u32 level = 0; level < levelNum; ++level) {
                const auto& sources = hierarchy.physicalIdxForAlgoLevels[level];
                if (sources.size() != 1) {
                    return false;
                }
                const u32 physicalIdx = static_cast<u32>(sources[0]);
                if (physicalIdx >= topo.physicalLevels.size()) {
                    return false;
                }
                const auto& physical = topo.physicalLevels[physicalIdx];
                if (railLayer != INVALID_UINT && level == levelNum - 1 && physical.ref.netLayer != railLayer) {
                    return false;
                }
                // 退化的 level0 不承载通信，不要求设备链路。
                if (hostDpu && level == 0 && level0Degenerate) {
                    continue;
                }
                if (hostDpu && level == levelNum - 1) {
                    if (physical.locType != ENDPOINT_LOC_TYPE_HOST
                        || std::find(
                               physical.protocols.begin(), physical.protocols.end(), CommProtocol::COMM_PROTOCOL_ROCE)
                               == physical.protocols.end()) {
                        return false;
                    }
                } else if (physical.locType != ENDPOINT_LOC_TYPE_DEVICE) {
                    return false;
                }
            }
            return true;
        };
        // 默认选路过滤 RHD。
        topo.topoCustomCheck = [](const TopoInfoWithNetLayerDetails*) {
            return false;
        };
        return topo;
    }
#endif
} // namespace

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2>
HcclResult InsV2BarrierSequenceRhdExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2>::
    CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
{
    AlgTopoMatch topoMatch;
    CHK_RET(topoMatch.MatchTopo(topoInfo, algHierarchyInfo, algAttrs));
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2>
HcclResult InsV2BarrierSequenceRhdExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2>::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
    CHK_PTR_NULL(topoInfo);
    CHK_RET(CheckBarrierHierarchy(algHierarchyInfo, topoInfo->userRank, LEVEL_NUM));
    std::array<AlgResourceRequest, LEVEL_NUM> requests{};
    CHK_RET(CalcBarrierLevelRes<InsAlgTemplate0>(comm, param, topoInfo, algHierarchyInfo.infos[0], requests[0]));
    CHK_RET(CalcBarrierLevelRes<InsAlgTemplate1>(comm, param, topoInfo, algHierarchyInfo.infos[1], requests[1]));
    if constexpr (!std::is_void<InsAlgTemplate2>::value) {
        CHK_RET(CalcBarrierLevelRes<InsAlgTemplate2>(comm, param, topoInfo, algHierarchyInfo.infos[2], requests[2]));
    }
    resourceRequest.slaveThreadNum = 0;
    resourceRequest.notifyNumOnMainThread = 0;
    resourceRequest.channels.clear();
    for (const auto& request : requests) {
        resourceRequest.slaveThreadNum = std::max(resourceRequest.slaveThreadNum, request.slaveThreadNum);
        resourceRequest.notifyNumOnMainThread
            = std::max(resourceRequest.notifyNumOnMainThread, request.notifyNumOnMainThread);
        resourceRequest.channels.push_back(request.channels[0]);
    }
    resourceRequest.notifyNumPerThread.assign(resourceRequest.slaveThreadNum, 0);
    for (const auto& request : requests) {
        for (u32 index = 0; index < request.slaveThreadNum; ++index) {
            resourceRequest.notifyNumPerThread[index]
                = std::max(resourceRequest.notifyNumPerThread[index], request.notifyNumPerThread[index]);
        }
    }
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2>
HcclResult
InsV2BarrierSequenceRhdExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2>::Orchestrate(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    CHK_RET(CheckBarrierHierarchy(resCtx.algHierarchyInfo, resCtx.topoInfo.userRank, LEVEL_NUM));
    CHK_PRT_RET(
        resCtx.channels.size() != LEVEL_NUM,
        HCCL_ERROR("[BarrierSequenceRhd] incomplete serialized channel resources."), HCCL_E_INTERNAL);
    std::vector<std::map<u32, std::vector<ChannelInfo>>> channels;
    CHK_RET(RestoreChannelMap(resCtx, channels));
    CHK_PRT_RET(
        channels.size() != LEVEL_NUM || resCtx.threads.empty(),
        HCCL_ERROR("[BarrierSequenceRhd] incomplete channel/thread resources."), HCCL_E_INTERNAL);
    if constexpr (!std::is_void<InsAlgTemplate2>::value) {
        CHK_RET(RunBarrierLevel<InsAlgTemplate2>(param, resCtx, channels[2], 2));
    }
    CHK_RET(RunBarrierLevel<InsAlgTemplate1>(param, resCtx, channels[1], 1));
    return RunBarrierLevel<InsAlgTemplate0>(param, resCtx, channels[0], 0);
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2>
std::vector<CostModelParam>
InsV2BarrierSequenceRhdExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2>::CalcCostCoeff(
    HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
{
    // 提供非空占位系数，供通过拓扑检查的 RHD 候选进入 cost 表。
    (void)comm;
    (void)topoInfo;
    (void)algName;
    (void)param;
    return {{0.0f, 0.0f, 1.0f, 0.0f}};
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2>
AlgNetMeta
InsV2BarrierSequenceRhdExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2>::GetAlgNetMeta(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    (void)algName;
    (void)param;
    return BuildDefaultMeshNetMeta(topoInfo);
}

REGISTER_EXECUTOR_BY_TWO_TEMPS(
    HcclCMDType::HCCL_CMD_BARRIER, AicpuBarrierSequenceMeshRHD, InsV2BarrierSequenceRhdExecutor, TopoMatchTwoLevel,
    InsTempBarrierMesh1D, InsTempBarrierRhdAicpu);
REGISTER_ALG_ATTRS(AicpuBarrierSequenceMeshRHD,
                   topo = MakeBarrierRhdTopo(BARRIER_TWO_LEVELS, false, a.engine, a.algoTypes););

REGISTER_EXEC_V2_MULTI(
    HcclCMDType::HCCL_CMD_BARRIER, AicpuBarrierSequenceMeshRHDRHD, InsV2BarrierSequenceRhdExecutor, TopoMatchThreeLevel,
    InsTempBarrierMesh1D, InsTempBarrierRhdAicpu, InsTempBarrierRhdAicpu);
REGISTER_ALG_ATTRS(AicpuBarrierSequenceMeshRHDRHD,
                   topo = MakeBarrierRhdTopo(BARRIER_THREE_LEVELS, false, a.engine, a.algoTypes););

REGISTER_EXECUTOR_BY_TWO_TEMPS(
    HcclCMDType::HCCL_CMD_BARRIER, DpuBarrierSequenceMeshRHD, InsV2BarrierSequenceRhdExecutor, TopoMatchTwoLevel,
    InsTempBarrierMesh1D, InsTempBarrierRhdDpu);
REGISTER_ALG_ATTRS(DpuBarrierSequenceMeshRHD,
                   topo = MakeBarrierRhdTopo(BARRIER_TWO_LEVELS, true, a.engine, a.algoTypes););

REGISTER_EXEC_V2_MULTI(
    HcclCMDType::HCCL_CMD_BARRIER, DpuBarrierSequenceMeshRHDRHD, InsV2BarrierSequenceRhdExecutor, TopoMatchThreeLevel,
    InsTempBarrierMesh1D, InsTempBarrierRhdAicpu, InsTempBarrierRhdDpu);
REGISTER_ALG_ATTRS(DpuBarrierSequenceMeshRHDRHD,
                   topo = MakeBarrierRhdTopo(BARRIER_THREE_LEVELS, true, a.engine, a.algoTypes););
} // namespace ops_hccl

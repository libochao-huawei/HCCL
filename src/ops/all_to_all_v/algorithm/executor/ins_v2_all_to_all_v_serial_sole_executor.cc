/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "ins_v2_all_to_all_v_serial_sole_executor.h"

#include <algorithm>
#include "alg_attrs_registry.h"
#include "coll_alg_v2_exec_registry.h"
#include "ins_temp_dpu_alltoall_mesh_nda.h"
#include "topo_match_one_level.h"

namespace ops_hccl {

namespace {
    u64 MeshSlotBytes(u64 availableBytes)
    {
        const u64 bytes = std::min<u64>(availableBytes, UB_MAX_DATA_SIZE);
        return bytes < HCCL_MIN_SLICE_ALIGN ? bytes : bytes - bytes % HCCL_MIN_SLICE_ALIGN;
    }

} // namespace

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::Orchestrate(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    const auto type = static_cast<u32>(param.all2AllVDataDes.sendType);
    CHK_PRT_RET(
        type >= HCCL_DATA_TYPE_RESERVED || DATATYPE_SIZE_TABLE[type] == 0,
        HCCL_ERROR("[AlltoAllVSerialSoleExecutor] invalid send type[%u]", type), HCCL_E_PARA);
    return OrchestrateLoop(param, resCtx);
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcAlgHierarchyInfoV2(
    TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
{
    AlgTopoMatch topoMatch;
    return topoMatch.MatchTopo(topoInfo, algHierarchyInfo, algAttrs);
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
    CHK_PTR_NULL(topoInfo);
    CHK_PRT_RET(
        algHierarchyInfo.infos.empty(), HCCL_ERROR("[InsV2AlltoAllVSerialSoleExecutor] algorithm hierarchy is empty"),
        HCCL_E_PARA);
    InsAlgTemplate algTemplate(param, topoInfo->userRank, algHierarchyInfo.infos[0]);
    return algTemplate.CalcRes(comm, param, topoInfo, resourceRequest);
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::PrepareMeshResources(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx, TemplateResource& resources,
    TemplateDataParams& data)
{
    const u32 rankSize = resCtx.topoInfo.userRankSize;
    const u64 minVectorNum = ALL_TO_ALL_V_VECTOR_NUM;
    const u64 maxVectorNum
        = param.opType == HcclCMDType::HCCL_CMD_ALLTOALLVC ? ALL_TO_ALL_VC_VECTOR_NUM : ALL_TO_ALL_V_VECTOR_NUM;
    CHK_PRT_RET(
        param.varMemSize < minVectorNum * rankSize * sizeof(u64)
            || param.varMemSize > maxVectorNum * rankSize * sizeof(u64),
        HCCL_ERROR("[InsV2AlltoAllVSerialSoleExecutor] invalid varMemSize[%llu]", param.varMemSize), HCCL_E_PARA);
    CHK_PTR_NULL(param.all2AllVDataDes.sendCounts);
    CHK_PTR_NULL(param.all2AllVDataDes.recvCounts);
    CHK_PTR_NULL(param.all2AllVDataDes.sdispls);
    CHK_PTR_NULL(param.all2AllVDataDes.rdispls);
    CHK_PRT_RET(
        resCtx.topoInfo.userRank >= rankSize || resCtx.algHierarchyInfo.infos.empty()
            || resCtx.algHierarchyInfo.infos.front().empty()
            || resCtx.algHierarchyInfo.infos.front().front().size() != rankSize || resCtx.channels.empty(),
        HCCL_ERROR("[InsV2AlltoAllVSerialSoleExecutor] missing Mesh resources"), HCCL_E_PARA);

    resources.threads = resCtx.threads;
    data.buffInfo.hcclBuff = resCtx.cclMem;
    for (const auto& channel : resCtx.channels.front()) {
        if (channel.remoteRank == resCtx.topoInfo.userRank || channel.remoteRank >= rankSize) {
            continue;
        }
        auto& peerChannels = resources.channels[channel.remoteRank];
        if (peerChannels.empty()) {
            peerChannels.push_back(channel);
            data.buffInfo.hcclBuff.size = std::min(data.buffInfo.hcclBuff.size, channel.remoteCclMem.size);
        }
    }
    CHK_PRT_RET(
        resources.channels.size() != rankSize - 1, HCCL_ERROR("[AlltoAllVSerialSoleExecutor] incomplete Mesh channels"),
        HCCL_E_PARA);
    if (rankSize > 1) {
        CHK_PTR_NULL(data.buffInfo.hcclBuff.addr);
    }

    data.buffInfo.inBuffType = BufferType::INPUT;
    data.buffInfo.outBuffType = BufferType::OUTPUT;
    data.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
    data.buffInfo.inputPtr = param.inputPtr;
    data.buffInfo.outputPtr = param.outputPtr;
    data.buffInfo.inputSize = param.inputSize;
    data.buffInfo.outputSize = param.outputSize;
    data.dataType = param.all2AllVDataDes.sendType;
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::OrchestrateLoop(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    TemplateResource resources;
    TemplateDataParams data;
    CHK_RET(PrepareMeshResources(param, resCtx, resources, data));
    const u32 rankSize = resCtx.topoInfo.userRankSize;
    const u64 elementBytes = DATATYPE_SIZE_TABLE[data.dataType];
    InsAlgTemplate algTemplate(param, resCtx.topoInfo.userRank, resCtx.algHierarchyInfo.infos[0]);
    const u64 multiplier = algTemplate.CalcScratchMultiple(data.buffInfo.inBuffType, data.buffInfo.outBuffType);
    const u64 slotBytes = multiplier == 0 ? UB_MAX_DATA_SIZE : MeshSlotBytes(data.buffInfo.hcclBuff.size / multiplier);
    const u64 countPerLoop = slotBytes / elementBytes;
    CHK_PRT_RET(
        countPerLoop == 0, HCCL_ERROR("[InsV2AlltoAllVSerialSoleExecutor] Mesh slot is empty"), HCCL_E_INTERNAL);

    const auto* sendCounts = static_cast<const u64*>(param.all2AllVDataDes.sendCounts);
    const auto* recvCounts = static_cast<const u64*>(param.all2AllVDataDes.recvCounts);
    const auto* sendDispls = static_cast<const u64*>(param.all2AllVDataDes.sdispls);
    const auto* recvDispls = static_cast<const u64*>(param.all2AllVDataDes.rdispls);
    u64 maximum = 0;
    for (u32 peer = 0; peer < rankSize; ++peer) {
        maximum = std::max(maximum, std::max(sendCounts[peer], recvCounts[peer]));
    }
    const bool compactFixedMesh = param.supportSymmetricMemory && param.opType == HcclCMDType::HCCL_CMD_ALLTOALL;
    const u64 slotElements = compactFixedMesh ? std::min(maximum, countPerLoop) : countPerLoop;
    data.inputSliceStride = slotElements * elementBytes;
    HCCL_DEBUG(
        "[AlltoAllVSerialSoleExecutor] route[Mesh] slotBytes[%llu] ranks[%u] ccl[%llu]", data.inputSliceStride,
        rankSize, data.buffInfo.hcclBuff.size);
    data.sendCounts.resize(rankSize);
    data.recvCounts.resize(rankSize);
    data.sdispls.resize(rankSize);
    data.rdispls.resize(rankSize);
    u64 processed = 0;
    while (processed < maximum) {
        data.count = std::min(countPerLoop, maximum - processed);
        for (u32 peer = 0; peer < rankSize; ++peer) {
            const u64 sent = std::min(processed, sendCounts[peer]);
            const u64 received = std::min(processed, recvCounts[peer]);
            data.sendCounts[peer] = std::min(data.count, sendCounts[peer] - sent);
            data.recvCounts[peer] = std::min(data.count, recvCounts[peer] - received);
            data.sdispls[peer] = sendDispls[peer] + sent;
            data.rdispls[peer] = recvDispls[peer] + received;
        }
        CHK_RET(algTemplate.KernelRun(param, data, resources));
        processed += data.count;
    }
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
std::vector<CostModelParam> InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcCostCoeff(
    HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
{
    (void)comm;
    (void)topoInfo;
    (void)algName;
    (void)param;
    return {{0.0f, 0.0f, 1.0f, 0.0f}};
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
AlgNetMeta InsV2AlltoAllVSerialSoleExecutor<AlgTopoMatch, InsAlgTemplate>::GetAlgNetMeta(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    (void)topoInfo;
    (void)param;
    (void)algName;
    AlgNetMeta meta;
    meta.netTypes = {CommTopo::COMM_TOPO_1DMESH};
    meta.groupSizes = {1};
    meta.dataRatios = {0.0f};
    meta.rankSizes = {0};
    return meta;
}

#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALL, DpuAllToAllSoleMeshNDA, InsV2AlltoAllVSerialSoleExecutor, TopoMatchOneLevel,
    InsTempDpuAlltoAllMeshNda);
REGISTER_ALG_ATTRS(DpuAllToAllSoleMeshNDA, topo.isSupportLevel0PcieMix = true; topo.minTopoLevelNum = TOPO_LEVEL_NUM_2;
                   topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3; topo.isHostDpuOnly = true; topo.isSupportLevel1Nhr = true;
                   topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_CLOS;
                   op.isSupportInplace = false;);

REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLV, DpuAllToAllVSoleMeshNDA, InsV2AlltoAllVSerialSoleExecutor, TopoMatchOneLevel,
    InsTempDpuAlltoAllMeshNda);
REGISTER_ALG_ATTRS(DpuAllToAllVSoleMeshNDA, topo.isSupportLevel0PcieMix = true; topo.minTopoLevelNum = TOPO_LEVEL_NUM_2;
                   topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3; topo.isHostDpuOnly = true; topo.isSupportLevel1Nhr = true;
                   topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_CLOS;
                   op.isSupportInplace = false;);

REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLVC, DpuAllToAllVCSoleMeshNDA, InsV2AlltoAllVSerialSoleExecutor, TopoMatchOneLevel,
    InsTempDpuAlltoAllMeshNda);
REGISTER_ALG_ATTRS(DpuAllToAllVCSoleMeshNDA, topo.isSupportLevel0PcieMix = true;
                   topo.minTopoLevelNum = TOPO_LEVEL_NUM_2; topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3;
                   topo.isHostDpuOnly = true; topo.isSupportLevel1Nhr = true;
                   topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_CLOS;
                   op.isSupportInplace = false;);
#endif

} // namespace ops_hccl

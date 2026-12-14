/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_v2_all_gather_nhr_dual_sole_executor.h"
#include "ins_temp_all_gather_nhr_dual.h"
#include "coll_alg_v2_exec_registry.h"
#ifndef AICPU_COMPILE
#include "nhr_dual_config.h"
#endif

#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
namespace ops_hccl_experimental {
using namespace ops_hccl;

template <typename AlgTopoMatch, typename InsAlgTemplate>
InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::InsV2AllGatherNHRDualSoleExecutor()
{}
template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcAlgHierarchyInfoV2(
    TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
{
#ifndef AICPU_COMPILE
    if (!IsNHRDualEnabled()) {
        return HCCL_E_NOT_SUPPORT;
    }
#endif

    AlgTopoMatch topoMatch;
    CHK_RET(topoMatch.MatchTopo(topoInfo, algHierarchyInfo, algAttrs));
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
std::vector<CostModelParam> InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcCostCoeff(
    HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
{
#ifndef AICPU_COMPILE
    if (!IsNHRDualEnabled()) {
        return {};
    }
#endif

    (void)param;
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllGatherNHRDualSoleExecutor][CalcCostCoeff]",
            TopoProbeScene::PROBE_CALC_COST_COEFF)) {
        return {};
    }
#ifndef AICPU_COMPILE
    // The model may be initialized by another operation; probe only AllGather's topology resources.
    OpParam probeParam{};
    probeParam.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    probeParam.engine = CommEngine::COMM_ENGINE_AICPU_TS;
    probeParam.DataDes.dataType = HCCL_DATA_TYPE_FP32;
    AlgResourceRequest probeRequest;
    const HcclResult ret = CalcRes(comm, probeParam, topoInfo, algHierarchyInfo, probeRequest);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_INFO(
            "[InsV2AllGatherNHRDualSoleExecutor][CalcCostCoeff] resource probe failed, ret[%d]; skip NHR_DUAL.",
            static_cast<int>(ret)),
        {});
#endif
    return CalcTemplateCost(topoInfo, algHierarchyInfo, algName);
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
std::vector<CostModelParam> InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcTemplateCost(
    const TopoInfoWithNetLayerDetails* topoInfo, const AlgHierarchyInfoForAllLevel& algHierarchyInfo,
    const char* algName) const
{
    u32 rankSize = topoInfo->userRankSize;
    bool isPod = topoInfo->isPod;
    // algo level 0 对应物理层(MeshConcur 为 {mesh层, 上层超集层}), 逐层下传供跨物理层模板用
    CHK_PRT_RET(
        algHierarchyInfo.physicalIdxForAlgoLevels.empty(),
        HCCL_WARNING("[InsV2AllGatherNHRDualSoleExecutor][CalcTemplateCost] physicalIdxForAlgoLevels is empty."), {});
    const std::vector<PhysicalLevelIndex>& phyLevelIdxs = algHierarchyInfo.physicalIdxForAlgoLevels[0];
    std::vector<CommTopo> phyLevelNetTypes;
    std::vector<std::vector<u32>> phyLevelPortNums;
    for (PhysicalLevelIndex phyIdx : phyLevelIdxs) {
        phyLevelNetTypes.push_back(GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(phyIdx)));
        phyLevelPortNums.push_back(GetPhysicalLevelPortNums(topoInfo, static_cast<u32>(phyIdx)));
    }
    CommTopo netTypeLevel0 = phyLevelNetTypes[0];
    const std::vector<u32>& portNumLevel0 = phyLevelPortNums[0];
    if (portNumLevel0.empty()) {
        HCCL_WARNING("[InsV2AllGatherNHRDualSoleExecutor][CalcTemplateCost] portNum is empty");
        return {};
    }
    return InsAlgTemplate::CalcCostCoeff(CalcCostCoeffParam{
        rankSize, 1.0f, netTypeLevel0, BufferType::INPUT, BufferType::OUTPUT, BufferType::HCCL_BUFFER, portNumLevel0,
        isPod, algName, nullptr, topoInfo, 1u, phyLevelIdxs, phyLevelNetTypes, phyLevelPortNums});
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
AlgNetMeta InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::GetAlgNetMeta(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    (void)param;
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllGatherNHRDualSoleExecutor][GetAlgNetMeta]",
            TopoProbeScene::PROBE_GET_ALG_NET_META)) {
        return {};
    }
    u32 rankSize = topoInfo->userRankSize;
    CHK_PRT_RET(
        algHierarchyInfo.physicalIdxForAlgoLevels.empty(),
        HCCL_WARNING("[InsV2AllGatherNHRDualSoleExecutor][GetAlgNetMeta] physicalIdxForAlgoLevels is empty."), {});
    u32 physLevelIdx = (topoInfo->topoLevelNums > 1 && algHierarchyInfo.physicalIdxForAlgoLevels.size() > 1) ?
                           static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[1][0]) :
                           static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0]);
    CommTopo netTypeLevel0 = GetPhysicalLevelTopoType(topoInfo, physLevelIdx);
    AlgNetMeta meta;
    meta.netTypes.push_back(netTypeLevel0);
    meta.intraGroupMode = CostAggMode::SUM;
    meta.groupSizes = {1};
    meta.dataRatios = {1.0f};
    meta.rankSizes = {rankSize};
    return meta;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
#ifndef AICPU_COMPILE
    if (!IsNHRDualEnabled()) {
        return HCCL_E_NOT_SUPPORT;
    }
#endif

    // 构建template
    std::shared_ptr<InsAlgTemplate> algTemplate
        = std::make_shared<InsAlgTemplate>(param, topoInfo->userRank, algHierarchyInfo.infos[0]);
    // 调用计算资源的函数 AicpuAllGatherSoleNHR 在计算资源时按照channels取最大，实际使用资源由SetchannelsPerRank使能
    if (const HcclResult ret = algTemplate->CalcRes(comm, param, topoInfo, resourceRequest); ret != HCCL_SUCCESS) {
        return ret;
    }
    myRank_ = topoInfo->userRank;
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::Orchestrate(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsV2AllGatherNHRDualSoleExecutor][Orchestrate] Orchestrate Start");
    myRank_ = resCtx.topoInfo.userRank;
    supportSymmetricMemory_ = param.supportSymmetricMemory;

    if (supportSymmetricMemory_) {
        inputOffset_ = param.inputOffset;
        outputOffset_ = param.outputOffset;
        inputSymWindow_ = param.inputSymWindow;
        outputSymWindow_ = param.outputSymWindow;
    }
    CHK_RET(RestoreChannelMap(resCtx, remoteRankToChannelInfo_));
    dataCount_ = param.DataDes.count;
    dataType_ = param.DataDes.dataType;
    dataTypeSize_ = DATATYPE_SIZE_TABLE[param.DataDes.dataType];
    dataSize_ = dataCount_ * dataTypeSize_;
    HcclResult ret = OrchestrateLoop(param, resCtx);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[InsV2AllGatherNHRDualSoleExecutor][Orchestrate] errNo[0x%016llx] All Gather executor kernel run failed",
            HCCL_ERROR_CODE(ret)),
        ret);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
TemplateDataParams InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::InitTemplateParams(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    TemplateDataParams tempAlgParams;
    tempAlgParams.buffInfo.inputPtr = param.inputPtr;
    tempAlgParams.buffInfo.outputPtr = param.outputPtr;
    tempAlgParams.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
    tempAlgParams.buffInfo.inputSize = param.inputSize;
    tempAlgParams.buffInfo.hcclBuff = resCtx.cclMem;
    tempAlgParams.buffInfo.inBuffType = BufferType::INPUT;
    tempAlgParams.buffInfo.outBuffType = BufferType::OUTPUT;
    tempAlgParams.buffInfo.outputSize = param.outputSize;
    tempAlgParams.enableRemoteMemAccess = param.opMode == OpMode::OFFLOAD;
    // 不需要重复
    tempAlgParams.repeatNum = 1;
    tempAlgParams.inputRepeatStride = 0;
    tempAlgParams.outputRepeatStride = 0;
    return tempAlgParams;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcMaxCountPerLoop(
    u32 templateScratchMultiplier, u64& maxCountPerLoop) const
{
    // 中转内存单次最多能够接受的output count，注意是count不是size
    u64 transportBoundDataSize = UB_MAX_DATA_SIZE;
    u64 maxDataSizePerLoop = 0;
    if (templateScratchMultiplier != 0) {
        u64 scratchBoundDataSize
            = maxTmpMemSize_ / templateScratchMultiplier / HCCL_MIN_SLICE_ALIGN * HCCL_MIN_SLICE_ALIGN;
        maxDataSizePerLoop = std::min(transportBoundDataSize, scratchBoundDataSize);
    } else {
        maxDataSizePerLoop = transportBoundDataSize;
    }
    maxCountPerLoop = maxDataSizePerLoop / dataTypeSize_;
    CHK_PRT_RET(
        maxCountPerLoop == 0,
        HCCL_ERROR(
            "[InsV2AllGatherNHRDualSoleExecutor][CalcMaxCountPerLoop] CCL size[%llu] cannot hold a slice, "
            "scratchMultiplier[%u], typeSize[%llu]",
            maxTmpMemSize_, templateScratchMultiplier, dataTypeSize_),
        HCCL_E_PARA);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllGatherNHRDualSoleExecutor<AlgTopoMatch, InsAlgTemplate>::OrchestrateLoop(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    // 准备资源
    TemplateResource templateAlgRes;
    templateAlgRes.channels = remoteRankToChannelInfo_[0];
    templateAlgRes.threads = resCtx.threads;
    templateAlgRes.dieSplitRatio = resCtx.dieSplitRatio;
    TemplateDataParams tempAlgParams = InitTemplateParams(param, resCtx);
    // 构建template
    InsAlgTemplate algTemplate(param, resCtx.topoInfo.userRank, resCtx.algHierarchyInfo.infos[0]);
    u32 templateScratchMultiplier
        = algTemplate.CalcScratchMultiple(tempAlgParams.buffInfo.inBuffType, tempAlgParams.buffInfo.outBuffType);

    maxTmpMemSize_ = tempAlgParams.buffInfo.hcclBuff.size;
    CHK_RET(algTemplate.SetchannelsPerRank(templateAlgRes.channels));
    u64 maxCountPerLoop = 0;
    CHK_RET(CalcMaxCountPerLoop(templateScratchMultiplier, maxCountPerLoop));
    // 计算loopTimes
    u64 loopTimes = dataCount_ / maxCountPerLoop + static_cast<u64>(dataCount_ % maxCountPerLoop != 0);
    u64 processedDataCount = 0;

    if (param.supportSymmetricMemory) {
        loopTimes = 1;
        tempAlgParams.enableRemoteMemAccess = true;
    }
    for (u64 loop = 0; loop < loopTimes; loop++) {
        u64 currDataCount = (loop == loopTimes - 1) ? dataCount_ - processedDataCount : maxCountPerLoop;
        tempAlgParams.buffInfo.inBuffBaseOff = processedDataCount * dataTypeSize_;
        tempAlgParams.buffInfo.outBuffBaseOff = processedDataCount * dataTypeSize_;
        tempAlgParams.buffInfo.hcclBuffBaseOff = 0;

        tempAlgParams.count = currDataCount;
        tempAlgParams.sliceSize = currDataCount * dataTypeSize_;
        tempAlgParams.tailSize = tempAlgParams.sliceSize;
        tempAlgParams.inputSliceStride = 0;
        tempAlgParams.outputSliceStride = dataSize_;

        CHK_RET(algTemplate.KernelRun(param, tempAlgParams, templateAlgRes));
        processedDataCount += currDataCount;
    }

    return HCCL_SUCCESS;
}

// Experimental sole variant: the communicator contains one NPU per server, ordered by rack.
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLGATHER, AicpuAllGatherSoleNHRDual, InsV2AllGatherNHRDualSoleExecutor, TopoMatchOneLevel,
    InsTempAllGatherNHRDual);

} // namespace ops_hccl_experimental
#endif

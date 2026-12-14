/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_v2_all_gather_nhr_dual_sequence_executor.h"
#include "executor_common_ops.h"
#include "ins_temp_all_gather_mesh_1D_Z_axis_detour.h"
#include "ins_temp_all_gather_nhr_dual.h"
#include "coll_alg_v2_exec_registry.h"
#ifndef AICPU_COMPILE
#include "nhr_dual_config.h"
#endif

#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
namespace ops_hccl_experimental {
using namespace ops_hccl;
constexpr u32 SEQUENCE_EXECUTOR_LEVEL_NUM = 2;
// Preserve the native InsV2AllGatherSequenceExecutorAicpu cost biases (C and D are in seconds).
// The rank threshold and step use the full communicator size, not rack or die counts.
constexpr float SEQUENCE_BIAS_SECONDS = 2e-6f;
constexpr float DISPATCH_BIAS_SECONDS = 3e-6f;
constexpr int DISPATCH_BASE_RANKS = 8;
constexpr int DISPATCH_RANK_STEP = 2;

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
HcclResult InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::InitCommInfo(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo)
{
    (void)comm;
    myRank_ = topoInfo->userRank;
    rankSize_ = topoInfo->userRankSize;
    dataCount_ = param.DataDes.count;
    dataType_ = param.DataDes.dataType;
    dataTypeSize_ = HCCL_SIZE_TABLE[param.DataDes.dataType];
    algHierarchyInfo_ = algHierarchyInfo;

    return HCCL_SUCCESS;
}
template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
HcclResult
InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::CalcAlgHierarchyInfoV2(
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

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
std::vector<CostModelParam>
InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::CalcCostCoeff(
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
            topoInfo, algHierarchyInfo, algName, "[InsV2AllGatherNHRDualSequenceExecutor][CalcCostCoeff]",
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
            "[InsV2AllGatherNHRDualSequenceExecutor][CalcCostCoeff] resource probe failed, ret[%d]; skip NHR_DUAL.",
            static_cast<int>(ret)),
        {});
#endif
    return CalcTemplateCost(topoInfo, algHierarchyInfo, algName);
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
std::vector<CostModelParam>
InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::CalcTemplateCost(
    const TopoInfoWithNetLayerDetails* topoInfo, const AlgHierarchyInfoForAllLevel& algHierarchyInfo,
    const char* algName) const
{
    CHK_PRT_RET(
        algHierarchyInfo.physicalIdxForAlgoLevels.size() != TOPO_LEVEL_NUM_2,
        HCCL_WARNING(
            "[InsV2AllGatherNHRDualSequenceExecutor][CalcTemplateCost] physicalIdxForAlgoLevels size[%zu] != 2.",
            algHierarchyInfo.physicalIdxForAlgoLevels.size()),
        {});
    // Pass every physical level to templates; legacy fields use the first level.
    const auto& phyIdxForAlgoLevels = algHierarchyInfo.physicalIdxForAlgoLevels;
    std::vector<std::vector<CommTopo>> phyLevelNetTypes(phyIdxForAlgoLevels.size());
    std::vector<std::vector<std::vector<u32>>> phyLevelPortNums(phyIdxForAlgoLevels.size());
    AppendPhysicalLevelInfo(topoInfo, phyIdxForAlgoLevels, phyLevelNetTypes, phyLevelPortNums);
    if (phyLevelPortNums[0][0].empty() || phyLevelPortNums[1][0].empty()) {
        HCCL_WARNING("[InsV2AllGatherNHRDualSequenceExecutor][CalcTemplateCost] portNum is empty");
        return {};
    }
    const u32 rankSizeLevel0 = algHierarchyInfo.infos[0][0].size();
    const u32 rankSizeLevel1 = (algHierarchyInfo.infos.size() > 1) ? algHierarchyInfo.infos[1][0].size() : 1;
    auto params = InsAlgTemplate0::CalcCostCoeff(CalcCostCoeffParam{
        rankSizeLevel0, 1.0f * rankSizeLevel1, phyLevelNetTypes[0][0], BufferType::HCCL_BUFFER, BufferType::OUTPUT,
        BufferType::HCCL_BUFFER, phyLevelPortNums[0][0], topoInfo->isPod, algName, nullptr, nullptr, 1u,
        phyIdxForAlgoLevels[0], phyLevelNetTypes[0], phyLevelPortNums[0]});
    const auto interParams = InsAlgTemplate1::CalcCostCoeff(CalcCostCoeffParam{
        rankSizeLevel1, 1.0f, phyLevelNetTypes[1][0], BufferType::INPUT, BufferType::HCCL_BUFFER,
        BufferType::HCCL_BUFFER, phyLevelPortNums[1][0], topoInfo->isPod, algName, nullptr, nullptr, 1u,
        phyIdxForAlgoLevels[1], phyLevelNetTypes[1], phyLevelPortNums[1]});
    params.insert(params.end(), interParams.begin(), interParams.end());
    const float dispatchBias
        = DISPATCH_BIAS_SECONDS
          * static_cast<float>(
              std::max(static_cast<int>(topoInfo->userRankSize) - DISPATCH_BASE_RANKS, 0) / DISPATCH_RANK_STEP);
    for (auto& p : params) {
        p.C += SEQUENCE_BIAS_SECONDS;
        if (p.D > 0) {
            p.D += dispatchBias;
        }
    }
    return params;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
AlgNetMeta InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::GetAlgNetMeta(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    (void)param;
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllGatherNHRDualSequenceExecutor][GetAlgNetMeta]",
            TopoProbeScene::PROBE_GET_ALG_NET_META)) {
        return {};
    }
    u32 rankSizeLevel0 = algHierarchyInfo.infos[0][0].size();
    u32 rankSizeLevel1 = (algHierarchyInfo.infos.size() > 1) ? algHierarchyInfo.infos[1][0].size() : 1;
    CHK_PRT_RET(
        algHierarchyInfo.physicalIdxForAlgoLevels.size() != TOPO_LEVEL_NUM_2,
        HCCL_WARNING(
            "[InsV2AllGatherNHRDualSequenceExecutor][GetAlgNetMeta] physicalIdxForAlgoLevels size[%zu] != 2.",
            algHierarchyInfo.physicalIdxForAlgoLevels.size()),
        {});
    CommTopo netTypeLevel0
        = GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0]));
    CommTopo netTypeLevel1
        = GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[1][0]));
    return BuildSequenceNetMeta(netTypeLevel0, netTypeLevel1, rankSizeLevel0, rankSizeLevel1);
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
HcclResult InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
#ifndef AICPU_COMPILE
    if (!IsNHRDualEnabled()) {
        return HCCL_E_NOT_SUPPORT;
    }
#endif

    // 初始化一些基本成员变量
    CHK_RET(InitCommInfo(comm, param, topoInfo, algHierarchyInfo));
    if (algHierarchyInfo.infos.size() != SEQUENCE_EXECUTOR_LEVEL_NUM) {
        HCCL_ERROR(
            "[InsV2AllGatherNHRDualSequenceExecutor][CalcRes] algHierarchyInfo size should be %u, actual[%zu].",
            SEQUENCE_EXECUTOR_LEVEL_NUM, algHierarchyInfo.infos.size());
        return HCCL_E_INTERNAL;
    }
    // 第一步框间NHR
    InsAlgTemplate1 interTempAlg(param, myRank_, algHierarchyInfo.infos[1]);
    // 第二步框内Mesh
    InsAlgTemplate0 intraTempAlg(param, myRank_, algHierarchyInfo.infos[0]);

    AlgResourceRequest resReqIntra;
    CHK_RET(intraTempAlg.CalcRes(comm, param, topoInfo, resReqIntra));
    for (const auto& channels : resReqIntra.channels) {
        if (const HcclResult ret = interTempAlg.ValidateUbChannels(channels, true); ret != HCCL_SUCCESS) {
            return ret;
        }
    }
    AlgResourceRequest resReqInter;
    if (const HcclResult ret = interTempAlg.CalcRes(comm, param, topoInfo, resReqInter); ret != HCCL_SUCCESS) {
        return ret;
    }

    MergeTemplateResources(resReqIntra, resReqInter, resourceRequest);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
void InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::MergeTemplateResources(
    const AlgResourceRequest& resReqIntra, const AlgResourceRequest& resReqInter, AlgResourceRequest& resourceRequest)
{
    // 分级算法，slaveThread和对应notify可以复用
    resourceRequest.slaveThreadNum = std::max(resReqIntra.slaveThreadNum, resReqInter.slaveThreadNum);
    resourceRequest.notifyNumPerThread.clear();
    resourceRequest.notifyNumPerThread.assign(resourceRequest.slaveThreadNum, 1);
    for (u32 i = 0; i < resourceRequest.slaveThreadNum; ++i) {
        if (i < resReqIntra.notifyNumPerThread.size()) {
            resourceRequest.notifyNumPerThread[i]
                = std::max(resourceRequest.notifyNumPerThread[i], resReqIntra.notifyNumPerThread[i]);
        }
        if (i < resReqInter.notifyNumPerThread.size()) {
            resourceRequest.notifyNumPerThread[i]
                = std::max(resourceRequest.notifyNumPerThread[i], resReqInter.notifyNumPerThread[i]);
        }
    }
    resourceRequest.notifyNumOnMainThread
        = std::max(resReqIntra.notifyNumOnMainThread, resReqInter.notifyNumOnMainThread);

    resourceRequest.channels = {resReqIntra.channels[0], resReqInter.channels[0]};
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
HcclResult InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::Orchestrate(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsV2AllGatherNHRDualSequenceExecutor][Orchestrate] Orchestrate Start");
    // 参数填充
    myRank_ = resCtx.topoInfo.userRank;
    rankSize_ = resCtx.topoInfo.userRankSize;
    dataCount_ = param.DataDes.count;
    dataTypeSize_ = HCCL_SIZE_TABLE[param.DataDes.dataType];
    dataSize_ = dataCount_ * dataTypeSize_;
    dataType_ = param.DataDes.dataType;
    algHierarchyInfo_ = resCtx.algHierarchyInfo;
    if (algHierarchyInfo_.infos.size() < TOPO_LEVEL_NUM_2 || algHierarchyInfo_.infos[0].empty()
        || algHierarchyInfo_.infos[1].empty() || algHierarchyInfo_.infos[0][0].empty()
        || algHierarchyInfo_.infos[1][0].empty()) {
        HCCL_ERROR("[InsV2AllGatherNHRDualSequenceExecutor][%s] invalid algHierarchyInfo infos.", __func__);
        return HCCL_E_PARA;
    }
    rankSizeLevel0_ = algHierarchyInfo_.infos[0][0].size();
    rankSizeLevel1_ = algHierarchyInfo_.infos[1][0].size();
    rankIdxLevel0_ = myRank_ % rankSizeLevel0_;
    supportSymmetricMemory_ = param.supportSymmetricMemory;
    if (supportSymmetricMemory_) {
        inputOffset_ = param.inputOffset;
        outputOffset_ = param.outputOffset;
        inputSymWindow_ = param.inputSymWindow;
        outputSymWindow_ = param.outputSymWindow;
    }
    CHK_RET(RestoreChannelMap(resCtx, remoteRankToChannelInfo_));

    // 构建template
    InsAlgTemplate1 interTempAlg(param, myRank_, algHierarchyInfo_.infos[1]);
    InsAlgTemplate0 intraTempAlg(param, myRank_, algHierarchyInfo_.infos[0]);

    // 算法展开
    HcclResult ret = OrchestrateLoop(param, resCtx, intraTempAlg, interTempAlg);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[InsV2AllGatherNHRDualSequenceExecutor][Orchestrate] errNo[0x%016llx] Orchestrate failed",
            HCCL_ERROR_CODE(ret)),
        ret);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
void InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::GenInterTemplateParams(
    TemplateDataParams& interTempDataParams, const u64 processedDataCount, const u64 currDataCount) const
{
    interTempDataParams.count = currDataCount;
    interTempDataParams.buffInfo.inBuffBaseOff = processedDataCount * dataTypeSize_;
    interTempDataParams.buffInfo.outBuffBaseOff = 0; // 第一阶段不做后拷贝
    interTempDataParams.buffInfo.hcclBuffBaseOff = 0;

    interTempDataParams.sliceSize = currDataCount * dataTypeSize_;
    interTempDataParams.tailSize = interTempDataParams.sliceSize;

    interTempDataParams.inputSliceStride = 0;
    interTempDataParams.outputSliceStride = interTempDataParams.sliceSize;
    interTempDataParams.repeatNum = 1;
    interTempDataParams.inputRepeatStride = 0;
    interTempDataParams.outputRepeatStride = 0;

    if (supportSymmetricMemory_) {
        interTempDataParams.buffInfo.outBuffBaseOff = rankIdxLevel0_ * dataSize_ + processedDataCount * dataTypeSize_;
        interTempDataParams.outputSliceStride = dataSize_ * rankSizeLevel0_;
    }

    interTempDataParams.subCommRankLevel = 1;
    interTempDataParams.level0ChannelNumPerRank = 0;

    return;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
void InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::GenIntraTemplateParams(
    TemplateDataParams& intraTempDataParams, const u64 processedDataCount, const u64 currDataCount) const
{
    intraTempDataParams.count = currDataCount;
    intraTempDataParams.buffInfo.inBuffBaseOff = 0; // 第二阶段的input就是ccl buffer
    intraTempDataParams.buffInfo.outBuffBaseOff = processedDataCount * dataTypeSize_;
    intraTempDataParams.buffInfo.hcclBuffBaseOff = 0;

    intraTempDataParams.sliceSize = currDataCount * dataTypeSize_;
    intraTempDataParams.tailSize = intraTempDataParams.sliceSize;
    // 这里的stride当成传统意义上的stride间隔
    intraTempDataParams.inputSliceStride = 0;
    intraTempDataParams.outputSliceStride = dataSize_;

    intraTempDataParams.repeatNum = rankSizeLevel1_;
    intraTempDataParams.inputRepeatStride = currDataCount * dataTypeSize_;
    intraTempDataParams.outputRepeatStride = dataSize_ * rankSizeLevel0_;

    if (supportSymmetricMemory_) {
        intraTempDataParams.buffInfo.inBuffBaseOff = processedDataCount * dataTypeSize_;
        intraTempDataParams.inputSliceStride = dataSize_;
        intraTempDataParams.inputRepeatStride = dataSize_ * rankSizeLevel0_;
    }

    intraTempDataParams.subCommRankLevel = 0;
    intraTempDataParams.level0ChannelNumPerRank = 1;

    return;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
template <typename InsAlgTemplate>
HcclResult InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::GenTempResource(
    const AlgResourceCtxSerializable& resCtx, const u32 channelLevelIdx, const InsAlgTemplate& algTemplate,
    TemplateResource& tempResource) const
{
    AlgResourceRequest req;
    CHK_RET(algTemplate.GetRes(req));
    if (channelLevelIdx >= remoteRankToChannelInfo_.size()) {
        HCCL_ERROR(
            "[InsV2AllGatherNHRDualSequenceExecutor][GenTempResource] channelLevelIdx[%u] should be lower "
            "than remoteRankToChannelInfo_.size()[%zu]",
            channelLevelIdx, remoteRankToChannelInfo_.size());
        return HCCL_E_INTERNAL;
    }
    tempResource.channels = remoteRankToChannelInfo_[channelLevelIdx];
    tempResource.threads.assign(resCtx.threads.begin(), resCtx.threads.begin() + 1 + req.slaveThreadNum);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
void InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::InitTemplateBuffers(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx, TemplateDataParams& interTempDataParams,
    TemplateDataParams& intraTempDataParams)
{
    // 框间template
    interTempDataParams.buffInfo.inputPtr = param.inputPtr;
    if (param.supportSymmetricMemory) {
        // 对称内存: 用output作为中转，减少一次拷贝
        interTempDataParams.buffInfo.outputPtr = param.outputPtr;
        interTempDataParams.buffInfo.outBuffType = BufferType::OUTPUT;
    } else {
        interTempDataParams.buffInfo.outputPtr = resCtx.cclMem.addr;
        interTempDataParams.buffInfo.outBuffType = BufferType::HCCL_BUFFER;
    }
    interTempDataParams.buffInfo.hcclBuff = resCtx.cclMem;
    interTempDataParams.buffInfo.inBuffType = BufferType::INPUT;
    interTempDataParams.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    // 框内template
    if (param.supportSymmetricMemory) {
        // 对称内存: 用output作为中转，input=output，isInputOutputEqual=1，跳过GroupCopy
        intraTempDataParams.buffInfo.inputPtr = param.outputPtr;
        intraTempDataParams.buffInfo.inBuffType = BufferType::OUTPUT;
    } else {
        intraTempDataParams.buffInfo.inputPtr = resCtx.cclMem.addr;
        intraTempDataParams.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
    }
    intraTempDataParams.buffInfo.outputPtr = param.outputPtr;
    intraTempDataParams.buffInfo.hcclBuff = resCtx.cclMem;
    intraTempDataParams.buffInfo.outBuffType = BufferType::OUTPUT;
    intraTempDataParams.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    // 对称内存零拷贝
    if (param.supportSymmetricMemory) {
        interTempDataParams.enableRemoteMemAccess = true;
        intraTempDataParams.enableRemoteMemAccess = true;
    }
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
HcclResult InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::CalcMaxCountPerLoop(
    const OpParam& param, u64 cclSize, u32 templateScratchMultiplier, u64& maxCountPerLoop) const
{
    if (param.supportSymmetricMemory) {
        maxCountPerLoop = dataCount_;
    } else {
        if (templateScratchMultiplier == 0) {
            HCCL_ERROR("[InsV2AllGatherNHRDualSequenceExecutor][CalcMaxCountPerLoop] templateScratchMultiplier is 0, "
                       "division by zero.");
            return HCCL_E_INTERNAL;
        }
        maxCountPerLoop
            = cclSize / templateScratchMultiplier / HCCL_MIN_SLICE_ALIGN * HCCL_MIN_SLICE_ALIGN / dataTypeSize_;
    }
    CHK_PRT_RET(
        maxCountPerLoop == 0,
        HCCL_ERROR(
            "[InsV2AllGatherNHRDualSequenceExecutor][CalcMaxCountPerLoop] CCL size[%llu] cannot hold a slice, "
            "scratchMultiplier[%u], typeSize[%llu]",
            static_cast<u64>(cclSize), templateScratchMultiplier, dataTypeSize_),
        HCCL_E_PARA);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1>
HcclResult InsV2AllGatherNHRDualSequenceExecutor<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1>::OrchestrateLoop(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx, InsAlgTemplate0& intraTempAlg,
    InsAlgTemplate1& interTempAlg)
{
    TemplateDataParams interTempDataParams;
    TemplateDataParams intraTempDataParams;
    InitTemplateBuffers(param, resCtx, interTempDataParams, intraTempDataParams);
    CHK_RET(interTempAlg.SetchannelsPerRank(remoteRankToChannelInfo_[1]));
    CHK_RET(intraTempAlg.SetchannelsPerRank(remoteRankToChannelInfo_[0]));

    // ccl buffer按框数切分
    u32 templateScratchMultiplier = interTempAlg.CalcScratchMultiple(BufferType::INPUT, BufferType::HCCL_BUFFER);

    // 构造框间template资源
    TemplateResource templateResourceInter;
    // 构造框内template资源
    TemplateResource templateResourceIntra;

    CHK_RET(GenTempResource(resCtx, 1, interTempAlg, templateResourceInter));
    CHK_RET(GenTempResource(resCtx, 0, intraTempAlg, templateResourceIntra));

    u64 maxCountPerLoop = 0;
    CHK_RET(CalcMaxCountPerLoop(param, resCtx.cclMem.size, templateScratchMultiplier, maxCountPerLoop));
    // 计算loopTimes
    u64 loopTimes = dataCount_ / maxCountPerLoop + static_cast<u64>(dataCount_ % maxCountPerLoop != 0);
    u64 processedDataCount = 0;

    for (u64 loop = 0; loop < loopTimes; loop++) {
        u64 currDataCount = (loop == loopTimes - 1) ? dataCount_ - processedDataCount : maxCountPerLoop;

        // 框间的数据偏移和搬运计算
        GenInterTemplateParams(interTempDataParams, processedDataCount, currDataCount);
        CHK_RET(FillAllGatherEqualSlices(currDataCount, rankSizeLevel1_, dataTypeSize_, interTempDataParams));
        CHK_RET(interTempAlg.KernelRun(param, interTempDataParams, templateResourceInter));

        // 框内的数据偏移和搬运量计算
        GenIntraTemplateParams(intraTempDataParams, processedDataCount, currDataCount);
        CHK_RET(intraTempAlg.KernelRun(param, intraTempDataParams, templateResourceIntra));

        processedDataCount += currDataCount;
    }

    return HCCL_SUCCESS;
}

REGISTER_EXECUTOR_BY_TWO_TEMPS(
    HcclCMDType::HCCL_CMD_ALLGATHER, AicpuAllGatherSequenceMeshConcurNHRDual, InsV2AllGatherNHRDualSequenceExecutor,
    TopoMatchTwoLevel, InsTempAllGatherMesh1D1DZAxisDetour, InsTempAllGatherNHRDual);

} // namespace ops_hccl_experimental
#endif

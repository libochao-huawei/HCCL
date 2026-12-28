/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_v2_all_reduce_sequence_executor_clos.h"
#include "executor_common_ops.h"
#include "alg_env_config.h"
#include "ins_temp_reduce_scatter_nhr.h"
#include "ins_temp_reduce_scatter_nhr_dpu.h"
#include "ins_temp_reduce_scatter_mesh_1D_dpu_inter.h"
#include "ins_temp_reduce_scatter_mesh_1D_nda_inter.h"
#include "ins_temp_all_gather_nhr.h"
#include "ins_temp_all_gather_nhr_dpu_inter.h"
#include "ins_temp_all_gather_nhr_nda_inter.h"
#include "alg_attrs_registry.h"
#include "auto_selector_base.h"
#include "dpu_inline_reduce_selector.h"
#include "op_common.h"

namespace ops_hccl {

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    InsV2AllReduceSequenceExecutorClos()
{}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
std::vector<CostModelParam>
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    CalcCostCoeff(HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
{
    (void)comm;
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllReduceSequenceExecutorClos][CalcCostCoeff]",
            TopoProbeScene::PROBE_CALC_COST_COEFF)) {
        return {};
    }
    u32 rankSize = topoInfo->userRankSize;
    bool isPod = topoInfo->isPod;
    CHK_PRT_RET(
        algHierarchyInfo.physicalIdxForAlgoLevels.empty() || algHierarchyInfo.physicalIdxForAlgoLevels[0].empty(),
        HCCL_ERROR("[InsV2AllReduceSequenceExecutorClos][CalcCostCoeff] physicalIdxForAlgoLevels is empty."), {});
    u32 physIdxLevel0 = static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0]);
    u32 physIdxLevel1 = (algHierarchyInfo.physicalIdxForAlgoLevels.size() > 1) ?
                            static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[1][0]) :
                            physIdxLevel0;

    CommTopo netTypeLevel0 = GetPhysicalLevelTopoType(topoInfo, physIdxLevel0);
    CommTopo netTypeLevel1 = GetPhysicalLevelTopoType(topoInfo, physIdxLevel1);

    std::vector<u32> portNumLevel0 = GetPhysicalLevelPortNums(topoInfo, physIdxLevel0);
    std::vector<u32> portNumLevel1 = GetPhysicalLevelPortNums(topoInfo, physIdxLevel1);

    CHK_PRT_RET(
        algHierarchyInfo.infos.empty() || algHierarchyInfo.infos[0].empty()
            || (algHierarchyInfo.infos.size() > 1 && algHierarchyInfo.infos[1].empty()),
        HCCL_ERROR("[InsV2AllReduceSequenceExecutorClos][CalcCostCoeff] infos is empty."), {});
    u32 rankSizeLevel0 = algHierarchyInfo.infos[0][0].size();
    u32 rankSizeLevel1 = (algHierarchyInfo.infos.size() > 1) ? algHierarchyInfo.infos[1][0].size() : 1;
    CHK_PRT_RET(
        rankSizeLevel0 == 0,
        HCCL_ERROR("[InsV2AllReduceSequenceExecutorClos][CalcCostCoeff] rankSizeLevel0 is 0, "
                   "division by zero."),
        {});

    if (portNumLevel0.empty() || portNumLevel1.empty()) {
        HCCL_WARNING("[InsV2AllReduceSequenceExecutorClos][CalcCostCoeff] portNum is empty");
        return {};
    }

    HCCL_INFO(
        "[InsV2AllReduceSequenceExecutorClos][CalcCostCoeff] rankSize=%u, rankSizeLevel0=%u, rankSizeLevel1=%u, "
        "netTypeLevel0=%d, netTypeLevel1=%d",
        rankSize, rankSizeLevel0, rankSizeLevel1, static_cast<int>(netTypeLevel0), static_cast<int>(netTypeLevel1));

    std::vector<CostModelParam> params = [rankSize, rankSizeLevel0, rankSizeLevel1, portNumLevel0, portNumLevel1,
                                          netTypeLevel0, netTypeLevel1, isPod] {
        std::vector<CostModelParam> v;
        // Step1: RSL0 — NHR 框内 ReduceScatter
        auto p0 = InsAlgTemplate0::CalcCostCoeff(CalcCostCoeffParam{
            rankSizeLevel0, 1.0f / rankSizeLevel0, netTypeLevel0, BufferType::INPUT, BufferType::HCCL_BUFFER,
            BufferType::HCCL_BUFFER, portNumLevel0, isPod});
        v.insert(v.end(), p0.begin(), p0.end());
        // Step2: RSL2 — NHR DPU 框间 ReduceScatter
        auto p1 = InsAlgTemplate1::CalcCostCoeff(CalcCostCoeffParam{
            rankSizeLevel1, 1.0f / rankSize, netTypeLevel1, BufferType::HCCL_BUFFER, BufferType::HCCL_BUFFER,
            BufferType::HCCL_BUFFER, portNumLevel1, isPod});
        v.insert(v.end(), p1.begin(), p1.end());
        // Step3: AGL2 — NHR DPU Inter 框间 AllGather
        auto p2 = InsAlgTemplate2::CalcCostCoeff(CalcCostCoeffParam{
            rankSizeLevel1, 1.0f / rankSize, netTypeLevel1, BufferType::HCCL_BUFFER, BufferType::HCCL_BUFFER,
            BufferType::HCCL_BUFFER, portNumLevel1, isPod});
        v.insert(v.end(), p2.begin(), p2.end());
        // Step4: AGL0 — NHR 框内 AllGather
        auto p3 = InsAlgTemplate3::CalcCostCoeff(CalcCostCoeffParam{
            rankSizeLevel0, 1.0f / rankSizeLevel0, netTypeLevel0, BufferType::HCCL_BUFFER, BufferType::OUTPUT,
            BufferType::HCCL_BUFFER, portNumLevel0, isPod});
        v.insert(v.end(), p3.begin(), p3.end());
        return v;
    }();
    return params;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
AlgNetMeta
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    GetAlgNetMeta(const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllReduceSequenceExecutorClos][GetAlgNetMeta]",
            TopoProbeScene::PROBE_GET_ALG_NET_META)) {
        return {};
    }

    u32 rankSize = topoInfo->userRankSize;
    CHK_PRT_RET(
        algHierarchyInfo.physicalIdxForAlgoLevels.empty() || algHierarchyInfo.physicalIdxForAlgoLevels[0].empty(),
        HCCL_ERROR("[InsV2AllReduceSequenceExecutorClos][GetAlgNetMeta] physicalIdxForAlgoLevels is empty."), {});
    u32 physIdxLevel0 = static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0]);
    u32 physIdxLevel1 = (algHierarchyInfo.physicalIdxForAlgoLevels.size() > 1) ?
                            static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[1][0]) :
                            physIdxLevel0;

    CommTopo netTypeLevel0 = GetPhysicalLevelTopoType(topoInfo, physIdxLevel0);
    CommTopo netTypeLevel1 = GetPhysicalLevelTopoType(topoInfo, physIdxLevel1);

    CHK_PRT_RET(
        algHierarchyInfo.infos.empty() || algHierarchyInfo.infos[0].empty()
            || (algHierarchyInfo.infos.size() > 1 && algHierarchyInfo.infos[1].empty()),
        HCCL_ERROR("[InsV2AllReduceSequenceExecutorClos][GetAlgNetMeta] infos is empty."), {});
    u32 rankSizeLevel0 = algHierarchyInfo.infos[0][0].size();
    u32 rankSizeLevel1 = (algHierarchyInfo.infos.size() > 1) ? algHierarchyInfo.infos[1][0].size() : 1;
    CHK_PRT_RET(
        rankSizeLevel0 == 0,
        HCCL_ERROR("[InsV2AllReduceSequenceExecutorClos][GetAlgNetMeta] rankSizeLevel0 is 0, "
                   "division by zero."),
        {});

    AlgNetMeta meta;
    meta.netTypes = {netTypeLevel0, netTypeLevel1, netTypeLevel1, netTypeLevel0};
    meta.intraGroupMode = CostAggMode::SUM;
    meta.groupSizes = {1, 1, 1, 1};
    meta.dataRatios = {1.0f / rankSizeLevel0, 1.0f / rankSize, 1.0f / rankSize, 1.0f / rankSizeLevel0};
    meta.rankSizes = {rankSizeLevel0, rankSizeLevel1, rankSizeLevel1, rankSizeLevel0};
    return meta;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
HcclResult
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    InitCommInfo(
        const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo)
{
    InitCommonCommInfo(param, topoInfo);
    algHierarchyInfo_ = algHierarchyInfo;

    HCCL_INFO(
        "[InsV2AllReduceSequenceExecutorClos][InitCommInfo] myRank [%u], rankSize [%u], devType [%u], redOp [%u], "
        "dataType [%u] dataTypeSize [%u]",
        myRank_, rankSize_, devType_, reduceOp_, dataType_, dataTypeSize_);
    return HCCL_SUCCESS;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
HcclResult
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
{
    AlgTopoMatch topoMatch;
    CHK_RET(topoMatch.MatchTopo(topoInfo, algHierarchyInfo, algAttrs));
    return HCCL_SUCCESS;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
HcclResult
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
    // 初始化基本成员变量
    InitCommInfo(param, topoInfo, algHierarchyInfo);

    if (algHierarchyInfo.infos.empty() || algHierarchyInfo.infos.size() < TOPO_LEVEL_NUM_2) {
        HCCL_ERROR("[%s] algHierarchyInfo.infos is invalid (empty or size < 2).", __func__);
        return HCCL_E_PARA;
    }

    // L0 框内 + L2 框间，无 L1
    intraHierarchyInfo_ = algHierarchyInfo.infos[0];
    interHierarchyInfo_ = algHierarchyInfo.infos[1];

    // 构造 4 个模板实例用于 CalcRes
    std::shared_ptr<InsAlgTemplate0> reduceScatterL0TempAlg
        = std::make_shared<InsAlgTemplate0>(param, myRank_, intraHierarchyInfo_);
    std::shared_ptr<InsAlgTemplate1> reduceScatterL2TempAlg
        = std::make_shared<InsAlgTemplate1>(param, myRank_, interHierarchyInfo_);
    std::shared_ptr<InsAlgTemplate2> allGatherL2TempAlg
        = std::make_shared<InsAlgTemplate2>(param, myRank_, interHierarchyInfo_);
    std::shared_ptr<InsAlgTemplate3> allGatherL0TempAlg
        = std::make_shared<InsAlgTemplate3>(param, myRank_, intraHierarchyInfo_);

    AlgResourceRequest resReqRSL0;
    AlgResourceRequest resReqRSL2;
    AlgResourceRequest resReqAGL2;
    AlgResourceRequest resReqAGL0;
    CHK_RET(reduceScatterL0TempAlg->CalcRes(comm, param, topoInfo, resReqRSL0));
    CHK_RET(reduceScatterL2TempAlg->CalcRes(comm, param, topoInfo, resReqRSL2));
    CHK_RET(allGatherL2TempAlg->CalcRes(comm, param, topoInfo, resReqAGL2));
    CHK_RET(allGatherL0TempAlg->CalcRes(comm, param, topoInfo, resReqAGL0));

    // 4 步串行，slaveThread 和 notify 可以复用，取各模板的最大值
    resourceRequest.slaveThreadNum = std::max(
        {resReqRSL0.slaveThreadNum, resReqRSL2.slaveThreadNum, resReqAGL2.slaveThreadNum, resReqAGL0.slaveThreadNum});
    resourceRequest.notifyNumPerThread.clear();
    resourceRequest.notifyNumPerThread.resize(resourceRequest.slaveThreadNum);
    auto mergeNotify = [&](const AlgResourceRequest& req) {
        for (u32 i = 0; i < resourceRequest.slaveThreadNum && i < req.notifyNumPerThread.size(); ++i) {
            resourceRequest.notifyNumPerThread[i]
                = std::max(resourceRequest.notifyNumPerThread[i], req.notifyNumPerThread[i]);
        }
    };
    mergeNotify(resReqRSL0);
    mergeNotify(resReqRSL2);
    mergeNotify(resReqAGL2);
    mergeNotify(resReqAGL0);
    resourceRequest.notifyNumOnMainThread = std::max(
        {resReqRSL0.notifyNumOnMainThread, resReqRSL2.notifyNumOnMainThread, resReqAGL2.notifyNumOnMainThread,
         resReqAGL0.notifyNumOnMainThread});

    CHK_PRT_RET(
        resReqRSL0.channels.empty() || resReqRSL2.channels.empty(),
        HCCL_ERROR(
            "[InsV2AllReduceSequenceExecutorClos][CalcRes] sub-template channels is empty, RSL0[%zu], RSL2[%zu].",
            resReqRSL0.channels.size(), resReqRSL2.channels.size()),
        HcclResult::HCCL_E_INTERNAL);
    resourceRequest.channels = {resReqRSL0.channels[0], resReqRSL2.channels[0]};
    return HCCL_SUCCESS;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
HcclResult
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    Orchestrate(const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsV2AllReduceSequenceExecutorClos][Orchestrate] Start");
    // 参数填充
    myRank_ = resCtx.topoInfo.userRank;
    rankSize_ = resCtx.topoInfo.userRankSize;
    dataCount_ = param.DataDes.count;
    dataTypeSize_ = HCCL_SIZE_TABLE[param.DataDes.dataType];
    dataSize_ = dataCount_ * dataTypeSize_;
    dataType_ = param.DataDes.dataType;
    reduceOp_ = param.reduceType;
    algHierarchyInfo_ = resCtx.algHierarchyInfo;

    if (algHierarchyInfo_.infos.empty() || algHierarchyInfo_.infos.size() < TOPO_LEVEL_NUM_2
        || algHierarchyInfo_.infos[0][0].empty() || algHierarchyInfo_.infos[1][0].empty()) {
        HCCL_ERROR("[%s] invalid algHierarchyInfo infos.", __func__);
        return HCCL_E_PARA;
    }

    intraHierarchyInfo_ = resCtx.algHierarchyInfo.infos[0];
    interHierarchyInfo_ = resCtx.algHierarchyInfo.infos[1];
    rankSizeLevel0_ = intraHierarchyInfo_[0].size();
    rankSizeLevel1_ = interHierarchyInfo_[0].size();
    rankIdxLevel0_ = myRank_ % rankSizeLevel0_;
    CHK_RET(RestoreChannelMap(resCtx, remoteRankToChannelInfo_));

    HcclResult ret = OrchestrateLoop(param, resCtx);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[InsV2AllReduceSequenceExecutorClos][Orchestrate]errNo[0x%016llx] AllReduce executor kernel run failed",
            HCCL_ERROR_CODE(ret)),
        ret);
    return HCCL_SUCCESS;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
HcclResult
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    OrchestrateLoop(const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsV2AllReduceSequenceExecutorClos][OrchestrateLoop] Start");
    // CCL buffer 分成 ccl-in 和 ccl-out 两部分
    HcclMem cclInMem = {resCtx.cclMem.type, resCtx.cclMem.addr, resCtx.cclMem.size / 2};

    // Step1: RSL0 — 框内 NHR ReduceScatter: input → ccl-out
    // outputPtr 指向 CCL 整块起始，outBuffBaseOff 偏移到 ccl-out 区域，
    // 避免 PostLocalCopy 因 hcclBuffType==outBuffType 且 scOff==outOff 而跳过
    TemplateDataParams tempAlgParamsStepOne;
    tempAlgParamsStepOne.buffInfo.inputPtr = param.inputPtr;
    tempAlgParamsStepOne.buffInfo.outputPtr = resCtx.cclMem.addr;
    tempAlgParamsStepOne.buffInfo.hcclBuff = cclInMem;
    tempAlgParamsStepOne.buffInfo.inBuffType = BufferType::INPUT;
    tempAlgParamsStepOne.buffInfo.outBuffType = BufferType::HCCL_BUFFER;
    tempAlgParamsStepOne.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    std::shared_ptr<InsAlgTemplate0> algTemplateStepOne
        = std::make_shared<InsAlgTemplate0>(param, myRank_, intraHierarchyInfo_);

    // Step2: RSL2 — 框间 Mesh DPU Inter ReduceScatter: ccl-out → ccl-out
    TemplateDataParams tempAlgParamsStepTwo;
    tempAlgParamsStepTwo.buffInfo.inputPtr = resCtx.cclMem.addr;
    tempAlgParamsStepTwo.buffInfo.outputPtr = resCtx.cclMem.addr;
    tempAlgParamsStepTwo.buffInfo.hcclBuff = cclInMem;
    tempAlgParamsStepTwo.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
    tempAlgParamsStepTwo.buffInfo.outBuffType = BufferType::HCCL_BUFFER;
    tempAlgParamsStepTwo.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    std::shared_ptr<InsAlgTemplate1> algTemplateStepTwo
        = std::make_shared<InsAlgTemplate1>(param, myRank_, interHierarchyInfo_);

    // Step3: AGL2 — 框间 NHR DPU Inter AllGather: ccl-out → ccl-out
    TemplateDataParams tempAlgParamsStepThree;
    tempAlgParamsStepThree.buffInfo.inputPtr = resCtx.cclMem.addr;
    tempAlgParamsStepThree.buffInfo.outputPtr = resCtx.cclMem.addr;
    tempAlgParamsStepThree.buffInfo.hcclBuff = cclInMem;
    tempAlgParamsStepThree.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
    tempAlgParamsStepThree.buffInfo.outBuffType = BufferType::HCCL_BUFFER;
    tempAlgParamsStepThree.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    std::shared_ptr<InsAlgTemplate2> algTemplateStepThree
        = std::make_shared<InsAlgTemplate2>(param, myRank_, interHierarchyInfo_);

    // Step4: AGL0 — 框内 NHR AllGather: ccl-out → output
    TemplateDataParams tempAlgParamsStepFour;
    tempAlgParamsStepFour.buffInfo.inputPtr = resCtx.cclMem.addr;
    tempAlgParamsStepFour.buffInfo.outputPtr = param.outputPtr;
    tempAlgParamsStepFour.buffInfo.hcclBuff = cclInMem;
    tempAlgParamsStepFour.buffInfo.inBuffType = BufferType::HCCL_BUFFER;
    tempAlgParamsStepFour.buffInfo.outBuffType = BufferType::OUTPUT;
    tempAlgParamsStepFour.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;

    std::shared_ptr<InsAlgTemplate3> algTemplateStepFour
        = std::make_shared<InsAlgTemplate3>(param, myRank_, intraHierarchyInfo_);

    // 构造 TemplateResource
    TemplateResource templateResourceRSL0;
    SetTemplateCommResource(templateResourceRSL0, remoteRankToChannelInfo_[0], resCtx);
    TemplateResource templateResourceRSL2;
    SetTemplateCommResource(templateResourceRSL2, remoteRankToChannelInfo_[1], resCtx);
    templateResourceRSL2.isDpuThreadEnabled = resCtx.isDpuThreadEnabled;
    templateResourceRSL2.dpuThread = resCtx.dpuThread;
    templateResourceRSL2.dpuThreadNotifyIdxOnMain = resCtx.notifyNumOnMainThread + 1;
    templateResourceRSL2.isHcommChannelDrainSupported = resCtx.isHcommChannelDrainSupported;
    TemplateResource templateResourceAGL2;
    SetTemplateCommResource(templateResourceAGL2, remoteRankToChannelInfo_[1], resCtx);
    templateResourceAGL2.isDpuThreadEnabled = resCtx.isDpuThreadEnabled;
    templateResourceAGL2.dpuThread = resCtx.dpuThread;
    templateResourceAGL2.dpuThreadNotifyIdxOnMain = resCtx.notifyNumOnMainThread + 1;
    templateResourceAGL2.isHcommChannelDrainSupported = resCtx.isHcommChannelDrainSupported;
    TemplateResource templateResourceAGL0;
    SetTemplateCommResource(templateResourceAGL0, remoteRankToChannelInfo_[0], resCtx);

    // 按层级规模传播 channelsPerRank_，单 rank 层级空 channels 退化为本地拷贝。
    if (rankSizeLevel0_ > 1) {
        CHK_RET(algTemplateStepOne->SetchannelsPerRank(templateResourceRSL0.channels));
        CHK_RET(algTemplateStepFour->SetchannelsPerRank(templateResourceAGL0.channels));
    }
    if (rankSizeLevel1_ > 1) {
        CHK_RET(algTemplateStepTwo->SetchannelsPerRank(templateResourceRSL2.channels));
        CHK_RET(algTemplateStepThree->SetchannelsPerRank(templateResourceAGL2.channels));
    }
    HCCL_INFO(
        "[InsV2AllReduceSequenceExecutorClos][OrchestrateLoop] SetchannelsPerRank done, level0Skipped[%d], "
        "level1Skipped[%d].",
        rankSizeLevel0_ <= 1, rankSizeLevel1_ <= 1);

    // 中转内存单次最多能接受的 output count
    u64 maxCountPerLoop
        = tempAlgParamsStepOne.buffInfo.hcclBuff.size / 2 / HCCL_MIN_SLICE_ALIGN * HCCL_MIN_SLICE_ALIGN / dataTypeSize_;
    CHK_PRT_RET(
        maxCountPerLoop == 0,
        HCCL_ERROR(
            "[InsV2AllReduceSequenceExecutorClos][OrchestrateLoop] maxCountPerLoop is 0, cclMem too small, "
            "dataTypeSize[%llu].",
            dataTypeSize_),
        HcclResult::HCCL_E_INTERNAL);
    u64 loopTimes = dataCount_ / maxCountPerLoop + static_cast<u64>(dataCount_ % maxCountPerLoop != 0);
    u64 processedDataCount = 0;

    for (u64 loop = 0; loop < loopTimes; loop++) {
        u64 currDataCount = (loop == loopTimes - 1) ? dataCount_ - processedDataCount : maxCountPerLoop;

        // ----------- Step1: RSL0 框内 ReduceScatter (NHR) -----------
        tempAlgParamsStepOne.count = currDataCount;
        tempAlgParamsStepOne.buffInfo.inBuffBaseOff = processedDataCount * dataTypeSize_;
        tempAlgParamsStepOne.buffInfo.outBuffBaseOff = resCtx.cclMem.size / 2;
        tempAlgParamsStepOne.buffInfo.hcclBuffBaseOff = 0;
        CHK_RET(SplitData(currDataCount, rankSizeLevel0_, tempAlgParamsStepOne));
        CHK_PRT_RET(
            tempAlgParamsStepOne.allRankSliceSize.size() != rankSizeLevel0_,
            HCCL_ERROR(
                "[InsV2AllReduceSequenceExecutorClos][StepOne] slice num[%zu] != rank size[%llu].",
                tempAlgParamsStepOne.allRankSliceSize.size(), rankSizeLevel0_),
            HcclResult::HCCL_E_INTERNAL);
        // NHR 模板按等分片契约消费 sliceSize/tailSize，非整除时尾 rank 数据量用 tailSize 表达。
        // SplitData 按 ceil 口径填充 allRank* 向量，与 NHR 模板实际消费的 floor+tail 口径不一致，
        // 覆写为 floor+tail 分布，使后续 Step2/Step3 取到的 count 及 Step4 的位移/分片与 NHR 实际一致
        u64 sliceCount = currDataCount / rankSizeLevel0_;
        u64 tailCount = sliceCount + currDataCount % rankSizeLevel0_;
        tempAlgParamsStepOne.sliceSize = sliceCount * dataTypeSize_;
        tempAlgParamsStepOne.tailSize = tailCount * dataTypeSize_;
        tempAlgParamsStepOne.inputSliceStride = tempAlgParamsStepOne.sliceSize;
        tempAlgParamsStepOne.outputSliceStride = 0;
        tempAlgParamsStepOne.repeatNum = 1;
        tempAlgParamsStepOne.inputRepeatStride = 0;
        tempAlgParamsStepOne.outputRepeatStride = 0;
        u64 offsetCount = 0;
        for (u32 i = 0; i < rankSizeLevel0_; i++) {
            u64 cnt = (i == rankSizeLevel0_ - 1) ? tailCount : sliceCount;
            tempAlgParamsStepOne.allRankProcessedDataCount[i] = cnt;
            tempAlgParamsStepOne.allRankSliceSize[i] = cnt * dataTypeSize_;
            tempAlgParamsStepOne.allRankDispls[i] = offsetCount * dataTypeSize_;
            offsetCount += cnt;
        }

        CHK_RET(algTemplateStepOne->KernelRun(param, tempAlgParamsStepOne, templateResourceRSL0));

        // ----------- Step2: RSL2 框间 ReduceScatter (Mesh DPU Inter) -----------
        tempAlgParamsStepTwo.count = tempAlgParamsStepOne.allRankProcessedDataCount.at(rankIdxLevel0_);
        if (rankSizeLevel1_ > 1 && tempAlgParamsStepTwo.count != 0) {
            tempAlgParamsStepTwo.buffInfo.inBuffBaseOff = resCtx.cclMem.size / 2;
            tempAlgParamsStepTwo.buffInfo.outBuffBaseOff = resCtx.cclMem.size / 2;
            tempAlgParamsStepTwo.buffInfo.hcclBuffBaseOff = 0;
            if constexpr (std::is_same_v<InsAlgTemplate1, InsTempReduceScatterNhrDpu>) {
                // 原地规约：工作区取整块 CCL，CCL-OUT 半区由 hcclBuffBaseOff 承载，
                // 使本地与对端 remoteCclMem 使用同一基准偏移落点
                tempAlgParamsStepTwo.buffInfo.hcclBuff = resCtx.cclMem;
                tempAlgParamsStepTwo.buffInfo.hcclBuffBaseOff = resCtx.cclMem.size / 2;
            }
            tempAlgParamsStepTwo.sliceSize = 0;
            tempAlgParamsStepTwo.tailSize = 0;
            CHK_RET(SplitData(tempAlgParamsStepTwo.count, rankSizeLevel1_, tempAlgParamsStepTwo));
            CHK_PRT_RET(
                tempAlgParamsStepTwo.allRankSliceSize.size() != rankSizeLevel1_,
                HCCL_ERROR(
                    "[InsV2AllReduceSequenceExecutorClos][StepTwo] slice num[%zu] != rank size[%llu].",
                    tempAlgParamsStepTwo.allRankSliceSize.size(), rankSizeLevel1_),
                HcclResult::HCCL_E_INTERNAL);
            tempAlgParamsStepTwo.inputSliceStride = 0;
            tempAlgParamsStepTwo.outputSliceStride = 0;
            tempAlgParamsStepTwo.repeatNum = 1;
            tempAlgParamsStepTwo.inputRepeatStride = 0;
            tempAlgParamsStepTwo.outputRepeatStride = 0;

            CHK_RET(algTemplateStepTwo->KernelRun(param, tempAlgParamsStepTwo, templateResourceRSL2));
        }

        // ----------- Step3: AGL2 框间 AllGather (NHR DPU Inter) -----------
        tempAlgParamsStepThree.count = tempAlgParamsStepOne.allRankProcessedDataCount.at(rankIdxLevel0_);
        if (rankSizeLevel1_ > 1 && tempAlgParamsStepThree.count != 0) {
            tempAlgParamsStepThree.buffInfo.inBuffBaseOff = resCtx.cclMem.size / 2;
            tempAlgParamsStepThree.buffInfo.outBuffBaseOff = resCtx.cclMem.size / 2;
            tempAlgParamsStepThree.buffInfo.hcclBuffBaseOff = 0;
            if constexpr (std::is_same_v<InsAlgTemplate1, InsTempReduceScatterNhrDpu>) {
                // 仅 NHRNHR 变体：框间 NhrDpu RS 将结果留在 CCL-OUT，
                // 框间 AG 需跳过 PRE 相位，直接在 CCL-OUT 上做 NHR 传输
                tempAlgParamsStepThree.buffInfo.hcclBuff = resCtx.cclMem;
                tempAlgParamsStepThree.buffInfo.hcclBuffBaseOff = resCtx.cclMem.size / 2;
                tempAlgParamsStepThree.skipPrePhase = true;
            }
            tempAlgParamsStepThree.allRankDispls = tempAlgParamsStepTwo.allRankDispls;
            tempAlgParamsStepThree.allRankSliceSize = tempAlgParamsStepTwo.allRankSliceSize;
            tempAlgParamsStepThree.allRankProcessedDataCount = tempAlgParamsStepTwo.allRankProcessedDataCount;
            tempAlgParamsStepThree.sliceSize = 0;
            tempAlgParamsStepThree.tailSize = 0;
            tempAlgParamsStepThree.inputSliceStride = 0;
            tempAlgParamsStepThree.outputSliceStride = 0;
            tempAlgParamsStepThree.repeatNum = 1;
            tempAlgParamsStepThree.inputRepeatStride = 0;
            tempAlgParamsStepThree.outputRepeatStride = 0;

            CHK_RET(algTemplateStepThree->KernelRun(param, tempAlgParamsStepThree, templateResourceAGL2));
        }

        // ----------- Step4: AGL0 框内 AllGather (NHR) -----------
        tempAlgParamsStepFour.count = currDataCount;
        tempAlgParamsStepFour.buffInfo.inBuffBaseOff = resCtx.cclMem.size / 2;
        tempAlgParamsStepFour.buffInfo.outBuffBaseOff = processedDataCount * dataTypeSize_;
        tempAlgParamsStepFour.buffInfo.hcclBuffBaseOff = 0;
        tempAlgParamsStepFour.allRankDispls = tempAlgParamsStepOne.allRankDispls;
        tempAlgParamsStepFour.allRankSliceSize = tempAlgParamsStepOne.allRankSliceSize;
        tempAlgParamsStepFour.allRankProcessedDataCount = tempAlgParamsStepOne.allRankProcessedDataCount;
        // NHR 模板按等分片契约消费 sliceSize/tailSize，与 Step1 保持一致
        u64 sliceCountStepFour = currDataCount / rankSizeLevel0_;
        u64 tailCountStepFour = sliceCountStepFour + currDataCount % rankSizeLevel0_;
        tempAlgParamsStepFour.sliceSize = sliceCountStepFour * dataTypeSize_;
        tempAlgParamsStepFour.tailSize = tailCountStepFour * dataTypeSize_;
        tempAlgParamsStepFour.inputSliceStride = 0;
        tempAlgParamsStepFour.outputSliceStride = tempAlgParamsStepFour.sliceSize;
        tempAlgParamsStepFour.repeatNum = 1;
        tempAlgParamsStepFour.inputRepeatStride = 0;
        tempAlgParamsStepFour.outputRepeatStride = 0;

        CHK_RET(algTemplateStepFour->KernelRun(param, tempAlgParamsStepFour, templateResourceAGL0));

        processedDataCount += currDataCount;
    }

    HCCL_INFO("[InsV2AllReduceSequenceExecutorClos][OrchestrateLoop] End.");
    return HCCL_SUCCESS;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
u64 InsV2AllReduceSequenceExecutorClos<
    AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2,
    InsAlgTemplate3>::RoundUp(const u64 dividend, const u64 divisor)
{
    if (divisor == 0) {
        HCCL_WARNING("[InsV2AllReduceSequenceExecutorClos][RoundUp] divisor is 0.");
        return dividend;
    }
    return (dividend + divisor - 1) / divisor;
}

template <
    typename AlgTopoMatch, typename InsAlgTemplate0, typename InsAlgTemplate1, typename InsAlgTemplate2,
    typename InsAlgTemplate3>
HcclResult
InsV2AllReduceSequenceExecutorClos<AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3>::
    SplitData(const u64& dataCount, const uint64_t& rankSize, TemplateDataParams& tempAlgParams)
{
    u32 sliceNum = static_cast<u32>(rankSize);
    tempAlgParams.allRankSliceSize.clear();
    tempAlgParams.allRankProcessedDataCount.clear();
    tempAlgParams.allRankDispls.clear();
    tempAlgParams.allRankSliceSize.reserve(sliceNum);
    tempAlgParams.allRankDispls.reserve(sliceNum);
    tempAlgParams.allRankProcessedDataCount.reserve(sliceNum);

    u64 offsetCount = 0;
    u64 offsetSize = 0;
    u64 sliceCount = RoundUp(dataCount, sliceNum);
    u64 sliceSize = sliceCount * dataTypeSize_;

    for (u32 sliceIdx = 0; sliceIdx < sliceNum; ++sliceIdx) {
        if (dataCount - offsetCount >= sliceCount) {
            tempAlgParams.allRankSliceSize.emplace_back(sliceSize);
            tempAlgParams.allRankProcessedDataCount.emplace_back(sliceCount);
            tempAlgParams.allRankDispls.emplace_back(offsetSize);
            offsetCount += sliceCount;
            offsetSize = offsetCount * dataTypeSize_;
        } else {
            u64 curSliceCount = dataCount - offsetCount;
            u64 curSliceSize = curSliceCount * dataTypeSize_;
            tempAlgParams.allRankSliceSize.emplace_back(curSliceSize);
            tempAlgParams.allRankProcessedDataCount.emplace_back(curSliceCount);
            tempAlgParams.allRankDispls.emplace_back(offsetSize);
            offsetCount = dataCount;
            offsetSize = offsetCount * dataTypeSize_;
        }
    }

    for (u32 i = 0; i < tempAlgParams.allRankSliceSize.size(); ++i) {
        HCCL_DEBUG(
            "[InsV2AllReduceSequenceExecutorClos] SliceInfo: offset[%llu] size[%llu] count[%llu]",
            tempAlgParams.allRankDispls.at(i), tempAlgParams.allRankSliceSize.at(i),
            tempAlgParams.allRankProcessedDataCount.at(i));
    }

    return HcclResult::HCCL_SUCCESS;
}
// 纯close组网无inlinereduce能力时
// 框间reducescatter算法选择Mesh算法，后续inlinereudce支持后会根据inlinereduce能力新增NHR算法
REGISTER_EXECUTOR_BY_FOUR_TEMPS(
    HcclCMDType::HCCL_CMD_ALLREDUCE, DpuAllReduceSequenceNHRMesh, InsV2AllReduceSequenceExecutorClos, TopoMatchTwoLevel,
    InsTempReduceScatterNHR,            // T0=RSL0: 框内 Clos NHR ReduceScatter
    InsTempReduceScatterMesh1dDpuInter, // T1=RSL2: 框间 Mesh DPU Inter ReduceScatter
    InsTempAllGatherNhrDpuInter,        // T2=AGL2: 框间 NHR DPU Inter AllGather
    InsTempAllGatherNHR);               // T3=AGL0: 框内 Clos NHR AllGather
REGISTER_ALG_ATTRS(
    DpuAllReduceSequenceNHRMesh, topo.supportLevel0Topos = LEVEL0_TOPO_CLOS; topo.minTopoLevelNum = TOPO_LEVEL_NUM_3;
    topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3; topo.isHostDpuOnly = true; topo.isSupportLevel1Nhr = true;
    topo.topoCustomCheck = [](const TopoInfoWithNetLayerDetails* topo) -> bool {
        return true;
    };
    op.isSupportProd = false; op.unsupportedDataTypes = UNSUPPORTED_64BIT;
    op.opCustomCheck = [](const OpParam& opParam, const TopoInfoWithNetLayerDetails* topo) -> bool {
        return !CanUseDpuInlineReduce(opParam, topo);
    };);

REGISTER_EXECUTOR_BY_FOUR_TEMPS(
    HcclCMDType::HCCL_CMD_ALLREDUCE, DpuAllReduceSequenceNHRNHR, InsV2AllReduceSequenceExecutorClos, TopoMatchTwoLevel,
    InsTempReduceScatterNHR,     // T0=RSL0: 框内 Clos NHR ReduceScatter
    InsTempReduceScatterNhrDpu,  // T1=RSL2: 框间 Mesh DPU Inter ReduceScatter
    InsTempAllGatherNhrDpuInter, // T2=AGL2: 框间 NHR DPU Inter AllGather
    InsTempAllGatherNHR);        // T3=AGL0: 框内 Clos NHR AllGather
REGISTER_ALG_ATTRS(
    DpuAllReduceSequenceNHRNHR, topo.supportLevel0Topos = LEVEL0_TOPO_CLOS; topo.minTopoLevelNum = TOPO_LEVEL_NUM_3;
    topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3; topo.isHostDpuOnly = true; topo.isSupportLevel1Nhr = true;
    topo.supportDevTypes = {HcclDevType::DEV_TYPE_950, HcclDevType::DEV_TYPE_960};
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* topo) -> bool {
        if (!CheckDpuInlineReduceTopo(topo)) {
            return false;
        }
        if (topo->level0Topo != Level0Shape::MESH_1D_CLOS || topo->deviceNumPerModule == 1 || topo->level0PcieMix) {
            return true;
        }
        return topo->Level1Nhr;
    };
    op.isSupportProd = false; op.unsupportedDataTypes = UNSUPPORTED_64BIT;);

// 纯CLOS组网 NDA 场景：框内 NHR，框间走 NDA 传输
REGISTER_EXECUTOR_BY_FOUR_TEMPS(
    HcclCMDType::HCCL_CMD_ALLREDUCE, DpuAllReduceSequenceNHRMeshNDA, InsV2AllReduceSequenceExecutorClos,
    TopoMatchTwoLevel,
    InsTempReduceScatterNHR,            // T0=RSL0: 框内 Clos NHR ReduceScatter
    InsTempReduceScatterMesh1dNdaInter, // T1=RSL2: 框间 NDA ReduceScatter
    InsTempAllGatherNhrNdaInter,        // T2=AGL2: 框间 NDA AllGather
    InsTempAllGatherNHR);               // T3=AGL0: 框内 Clos NHR AllGather
REGISTER_ALG_ATTRS(
    DpuAllReduceSequenceNHRMeshNDA, topo.supportLevel0Topos = LEVEL0_TOPO_CLOS; topo.minTopoLevelNum = TOPO_LEVEL_NUM_3;
    topo.maxTopoLevelNum = TOPO_LEVEL_NUM_3; topo.isHostDpuOnly = true; topo.isSupportLevel1Nhr = true;
    topo.supportDevTypes = {HcclDevType::DEV_TYPE_950}; topo.isSupportLevel0PcieMix = false;
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* topo) -> bool {
        // NDA 校验：主板白名单 + topoLevelNums>1 + hostDPU 协商位图，口径与 selector 一致
        bool isSupportNda = false;
        return CheckSupportNda(nullptr, topo, isSupportNda) == HCCL_SUCCESS && isSupportNda;
    };
    op.isSupportProd = false; op.unsupportedDataTypes = UNSUPPORTED_64BIT;);

} // namespace ops_hccl

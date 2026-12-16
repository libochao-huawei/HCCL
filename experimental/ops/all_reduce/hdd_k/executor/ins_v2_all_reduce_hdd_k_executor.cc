/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_v2_all_reduce_hdd_k_executor.h"

#include "alg_attrs_registry.h"
#include "topo_match_one_level.h"
#include "ins_temp_all_reduce_hdd_k.h"

#include <cstdint>

#ifndef AICPU_COMPILE
#include <cstdlib>
#include <string>

#include "order_preserved_common.h"
#endif

namespace ops_hccl_experimental {

namespace {
    bool IsBufferOverlappingCcl(const void* buffer, u64 size, const HcclMem& cclMem)
    {
        if (size == 0 || cclMem.size == 0) {
            return false;
        }
        const auto bufferAddr = reinterpret_cast<uintptr_t>(buffer);
        const auto cclAddr = reinterpret_cast<uintptr_t>(cclMem.addr);
        // Compare distances to avoid overflowing range-end addresses.
        return bufferAddr < cclAddr ? cclAddr - bufferAddr < size : bufferAddr - cclAddr < cclMem.size;
    }
} // namespace

#ifndef AICPU_COMPILE
// Host-only selection helpers.
namespace {
    bool IsPowerOfTwo(u32 value) { return value != 0 && (value & (value - 1)) == 0; }
} // namespace

bool IsHddKEnabled()
{
    constexpr bool hddKEnabled = true;
    if (!hddKEnabled) {
        return false;
    }
    const char* env = std::getenv("HCCL_EXPERIMENTAL_HDD_K");
    return env != nullptr && std::string(env) == "true";
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
std::vector<CostModelParam> InsV2AllReduceHDDKExecutor<AlgTopoMatch, InsAlgTemplate>::CalcCostCoeff(
    HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
{
    if (!IsHddKEnabled()) {
        HCCL_INFO(
            "[InsV2AllReduceHDDKExecutor][CalcCostCoeff] algName=%s skipped, set HCCL_EXPERIMENTAL_HDD_K=true to "
            "enable it.",
            algName);
        return {};
    }

    if (param.opExecuteConfig != OpExecuteConfig::AICPU_TS) {
        return {};
    }

    // HDD(k) currently requires write-capable channels; PCIe needs a separate read schedule.
    if (topoInfo->level0PcieMix) {
        HCCL_INFO("[InsV2AllReduceHDDKExecutor][CalcCostCoeff] algName=%s skipped, PCIe is not supported.", algName);
        return {};
    }

    // k changes the reduction order.
    u8 deterministicLevel = GetDeterministicLevel(comm);
    if (deterministicLevel != static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_DISABLE)) {
        HCCL_INFO(
            "[InsV2AllReduceHDDKExecutor][CalcCostCoeff] algName=%s skipped, deterministic level[%u] is enabled.",
            algName, deterministicLevel);
        return {};
    }

    // HCCL_ALGO can bypass topoCustomCheck.
    if (!IsPowerOfTwo(topoInfo->userRankSize)) {
        HCCL_INFO(
            "[InsV2AllReduceHDDKExecutor][CalcCostCoeff] algName=%s skipped, rankSize[%u] is not a power of two.",
            algName, topoInfo->userRankSize);
        return {};
    }

    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllReduceHDDKExecutor][CalcCostCoeff]",
            TopoProbeScene::PROBE_CALC_COST_COEFF)) {
        return {};
    }
    u32 rankSize = topoInfo->userRankSize;
    bool isPod = topoInfo->isPod;
    CommTopo netTypeLevel0
        = GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0]));
    std::vector<u32> portNumLevel0
        = GetPhysicalLevelPortNums(topoInfo, static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0]));
    if (portNumLevel0.empty()) {
        HCCL_WARNING("[InsV2AllReduceHDDKExecutor][CalcCostCoeff] portNum is empty");
        return {};
    }
    return InsAlgTemplate::CalcCostCoeff(CalcCostCoeffParam{
        rankSize, 1.0f / rankSize, netTypeLevel0, BufferType::INPUT, BufferType::OUTPUT, BufferType::HCCL_BUFFER,
        portNumLevel0, isPod, algName, comm, topoInfo});
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
AlgNetMeta InsV2AllReduceHDDKExecutor<AlgTopoMatch, InsAlgTemplate>::GetAlgNetMeta(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    (void)param;
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
    if (!MatchTopoForProbe<AlgTopoMatch>(
            topoInfo, algHierarchyInfo, algName, "[InsV2AllReduceHDDKExecutor][GetAlgNetMeta]",
            TopoProbeScene::PROBE_GET_ALG_NET_META)) {
        return {};
    }
    u32 rankSize = topoInfo->userRankSize;
    AlgNetMeta meta;
    meta.netTypes.push_back(
        GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(algHierarchyInfo.physicalIdxForAlgoLevels[0][0])));
    meta.intraGroupMode = CostAggMode::SUM;
    meta.groupSizes = {1};
    meta.dataRatios = {1.0f / rankSize};
    meta.rankSizes = {rankSize};
    return meta;
}
#endif

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllReduceHDDKExecutor<AlgTopoMatch, InsAlgTemplate>::CalcAlgHierarchyInfoV2(
    TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
{
    AlgTopoMatch topoMatch;
    CHK_RET(topoMatch.MatchTopo(topoInfo, algHierarchyInfo, algAttrs));
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllReduceHDDKExecutor<AlgTopoMatch, InsAlgTemplate>::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
    InsAlgTemplate algTemplate(param, topoInfo->userRank, algHierarchyInfo.infos[0]);
    CHK_RET(algTemplate.CalcRes(comm, param, topoInfo, resourceRequest));
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllReduceHDDKExecutor<AlgTopoMatch, InsAlgTemplate>::Orchestrate(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsV2AllReduceHDDKExecutor][Orchestrate] Orchestrate Start.");
    dataCount_ = param.DataDes.count;
    dataType_ = param.DataDes.dataType;
    dataTypeSize_ = DATATYPE_SIZE_TABLE[param.DataDes.dataType];
    CHK_PRT_RET(
        dataTypeSize_ == 0, HCCL_ERROR("[InsV2AllReduceHDDKExecutor][Orchestrate] dataType[%d] has size 0.", dataType_),
        HCCL_E_INTERNAL);
    CHK_PRT_RET(
        dataCount_ > UINT64_MAX / dataTypeSize_,
        HCCL_ERROR(
            "[InsV2AllReduceHDDKExecutor][Orchestrate] dataCount[%llu] * dataTypeSize[%llu] overflows.", dataCount_,
            dataTypeSize_),
        HCCL_E_INTERNAL);
    dataSize_ = dataCount_ * dataTypeSize_;

    // Validate the full operation before queuing any loop, including use of the doubling staging region.
    CHK_PRT_RET(
        IsBufferOverlappingCcl(param.inputPtr, dataSize_, resCtx.cclMem),
        HCCL_ERROR("[InsV2AllReduceHDDKExecutor][Orchestrate] input payload overlaps the CCL workspace."), HCCL_E_PARA);
    CHK_PRT_RET(
        IsBufferOverlappingCcl(param.outputPtr, dataSize_, resCtx.cclMem),
        HCCL_ERROR("[InsV2AllReduceHDDKExecutor][Orchestrate] output payload overlaps the CCL workspace."),
        HCCL_E_PARA);

    // Keep peer addresses on CCL; HDD(k) does not enable symmetric user-window remapping.
    CHK_RET(RestoreChannelMap(resCtx, remoteRankToChannelInfo_));
    HcclResult ret = OrchestrateLoop(param, resCtx);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[InsV2AllReduceHDDKExecutor][Orchestrate]errNo[0x%016llx] AllReduce executor kernel run failed",
            HCCL_ERROR_CODE(ret)),
        ret);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsV2AllReduceHDDKExecutor<AlgTopoMatch, InsAlgTemplate>::OrchestrateLoop(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    TemplateResource templateAlgRes;
    if (!remoteRankToChannelInfo_.empty()) {
        templateAlgRes.channels = remoteRankToChannelInfo_[0];
    }
    templateAlgRes.threads = resCtx.threads;

    TemplateDataParams tempAlgParams;
    tempAlgParams.buffInfo.inputPtr = param.inputPtr;
    tempAlgParams.buffInfo.outputPtr = param.outputPtr;
    tempAlgParams.buffInfo.hcclBuff = resCtx.cclMem;
    tempAlgParams.buffInfo.inBuffType = BufferType::INPUT;
    tempAlgParams.buffInfo.outBuffType = BufferType::OUTPUT;
    tempAlgParams.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
    tempAlgParams.buffInfo.inputSize = param.inputSize;
    tempAlgParams.buffInfo.outputSize = param.outputSize;
    // Contiguous payload.
    tempAlgParams.repeatNum = 1;
    tempAlgParams.inputRepeatStride = 0;
    tempAlgParams.outputRepeatStride = 0;

    InsAlgTemplate algTemplate(param, resCtx.topoInfo.userRank, resCtx.algHierarchyInfo.infos[0]);

    // CCL capacity limits each loop.
    maxTmpMemSize_ = tempAlgParams.buffInfo.hcclBuff.size;
    u64 scratchMultiple
        = algTemplate.CalcScratchMultiple(tempAlgParams.buffInfo.inBuffType, tempAlgParams.buffInfo.outBuffType);
    u64 maxDataSizePerLoop = maxTmpMemSize_;
    if (scratchMultiple != 0) {
        maxDataSizePerLoop = maxTmpMemSize_ / scratchMultiple / HCCL_MIN_SLICE_ALIGN * HCCL_MIN_SLICE_ALIGN;
    }
    u64 maxDataCountPerLoop = maxDataSizePerLoop / dataTypeSize_;
    HCCL_INFO(
        "[InsV2AllReduceHDDKExecutor][OrchestrateLoop] maxTmpMemSize[%llu] scratchMultiple[%llu] "
        "maxDataCountPerLoop[%llu].",
        maxTmpMemSize_, scratchMultiple, maxDataCountPerLoop);
    CHK_PRT_RET(
        maxDataCountPerLoop == 0, HCCL_ERROR("[InsV2AllReduceHDDKExecutor][OrchestrateLoop] maxDataCountPerLoop is 0."),
        HCCL_E_INTERNAL);

    u64 loopTimes = dataCount_ / maxDataCountPerLoop + static_cast<u64>(dataCount_ % maxDataCountPerLoop != 0);
    u64 processedDataCount = 0;
    for (u64 loop = 0; loop < loopTimes; loop++) {
        u64 currDataCount = (loop == loopTimes - 1) ? dataCount_ - processedDataCount : maxDataCountPerLoop;
        tempAlgParams.count = currDataCount;
        tempAlgParams.buffInfo.inBuffBaseOff = processedDataCount * dataTypeSize_;
        tempAlgParams.buffInfo.outBuffBaseOff = processedDataCount * dataTypeSize_;
        tempAlgParams.buffInfo.hcclBuffBaseOff = 0;
        tempAlgParams.sliceSize = currDataCount * dataTypeSize_;
        tempAlgParams.tailSize = tempAlgParams.sliceSize;
        tempAlgParams.inputSliceStride = 0;
        tempAlgParams.outputSliceStride = 0;
        HCCL_DEBUG(
            "[InsV2AllReduceHDDKExecutor][OrchestrateLoop] loop[%llu] count[%llu] inBuffBaseOff[%llu].", loop,
            currDataCount, tempAlgParams.buffInfo.inBuffBaseOff);

        CHK_RET(algTemplate.KernelRun(param, tempAlgParams, templateAlgRes));
        processedDataCount += currDataCount;
    }
    return HCCL_SUCCESS;
}

} // namespace ops_hccl_experimental

namespace ops_hccl {
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLREDUCE, AicpuAllReduceSoleHDDK, ops_hccl_experimental::InsV2AllReduceHDDKExecutor,
    TopoMatchOneLevel, ops_hccl_experimental::InsTempAllReduceHDDK);
#ifndef AICPU_COMPILE
// Use NHR topology matching.
REGISTER_ALG_ATTRS(AicpuAllReduceSoleHDDK, {
    a.engine = OpExecuteConfig::AICPU_TS;
    a.algoTypes = {AlgoType::NHR};
    topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_CLOS | LEVEL0_TOPO_MESH_1D_CLOS;
    topo.isSupportLevel1Nhr = true;
    topo.isSupportLevel0PcieMix = false;
    topo.topoCustomCheck = [](const TopoInfoWithNetLayerDetails* topo) -> bool {
        return ops_hccl_experimental::IsPowerOfTwo(topo->userRankSize);
    };
    op.isSupportProd = false;
    op.unsupportedDataTypes = UNSUPPORTED_64BIT;
    // Prioritize enabled HDD(k).
    op.opPriorityCheck = [](const OpParam&, const TopoInfoWithNetLayerDetails*) -> bool {
        return ops_hccl_experimental::IsHddKEnabled();
    };
});
#endif // AICPU_COMPILE
} // namespace ops_hccl

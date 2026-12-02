/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_ORDER_PRESERVED_COMMON_H
#define HCCL_ORDER_PRESERVED_COMMON_H

#include "alg_param.h"
#include "alg_env_config.h"
#include "dlhcomm_function.h"
#include "hcomm_dlsym.h"
#include "log.h"
#include <algorithm>

namespace ops_hccl {

constexpr u32 MIN_STRICT_RANK_NUM_ORDER_PRESERVED = 2;
// 保序算子AG模板选择的rank数上限：8卡及以内AG走Mesh1D，超过该值AG走NHR（RS统一走分组all2all）
constexpr u32 MAX_RANK_NUM_FOR_ORDER_PRESERVED = 8;
// 保序算子总线程数上限（含主线程），解耦线程数与rank数的关系
constexpr u32 ORDER_PRESERVED_MAX_THREADS = 32;

// 总线程数 = min(rankSize, ORDER_PRESERVED_MAX_THREADS)
inline u32 CalcEffectiveThreadNum(u32 rankSize)
{
    if (rankSize <= 1) {
        return 1;
    }
    return std::min(rankSize, ORDER_PRESERVED_MAX_THREADS);
}

struct OrderPreservedBaseParams {
    u32 myRank;
    u32 rankSize;
    HcclDevType devType;
    u64 dataCount;
    u32 dataTypeSize;
    u64 dataSize;
    HcclDataType dataType;
    HcclReduceOp reduceOp;
    u64 maxTmpMemSize;
};

inline u8 GetDeterministicLevel(HcclComm comm)
{
    u8 environmentLevel = GetExternalInputHcclDeterministic();
    int32_t hcommVersion = 0;
    if (GetHcommVersion(&hcommVersion) != HCCL_SUCCESS) {
        return environmentLevel;
    }
    if (hcommVersion <= CANN_VERSION(9, 3, 0, 1)) {
        HCCL_INFO(
            "[GetDeterministicLevel] HCOMM version[%d] does not support deterministic config query, use environment "
            "level[%u].",
            hcommVersion, environmentLevel);
        return environmentLevel;
    }

    auto& hcommFunction = DlHcommFunction::GetInstance();
    if (!hcommFunction.dlHcclConfigGetInfo) {
        HCCL_WARNING(
            "[GetDeterministicLevel] HcclConfigGetInfo is not supported, use environment level[%u].", environmentLevel);
        return environmentLevel;
    }

    uint32_t deterministicLevel = 0;
    HcclResult ret = hcommFunction.dlHcclConfigGetInfo(
        comm, static_cast<HcclConfigType>(HCCL_CONFIG_TYPE_DETERMINISTIC), sizeof(deterministicLevel),
        &deterministicLevel);
    if (ret != HCCL_SUCCESS) {
        HCCL_WARNING(
            "[GetDeterministicLevel] HcclConfigGetInfo failed, ret[%d], use environment level[%u].", ret,
            environmentLevel);
        return environmentLevel;
    }
    if (deterministicLevel > static_cast<uint32_t>(DeterministicEnableLevel::DETERMINISTIC_STRICT)) {
        HCCL_WARNING(
            "[GetDeterministicLevel] deterministicLevel[%u] is invalid, use environment level[%u].", deterministicLevel,
            environmentLevel);
        return environmentLevel;
    }
    return static_cast<u8>(deterministicLevel);
}

inline OrderPreservedBaseParams
InitOrderPreservedBaseParams(const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    OrderPreservedBaseParams params;
    params.myRank = resCtx.topoInfo.userRank;
    params.rankSize = resCtx.topoInfo.userRankSize;
    params.devType = resCtx.topoInfo.deviceType;
    params.dataCount = param.DataDes.count;
    params.dataTypeSize = HCCL_SIZE_TABLE[param.DataDes.dataType];
    params.dataSize = params.dataCount * params.dataTypeSize;
    params.dataType = param.DataDes.dataType;
    params.reduceOp = param.reduceType;
    params.maxTmpMemSize = resCtx.cclMem.size;
    return params;
}

inline bool IsNeedStrictModeForOrderPreserved(const OpParam& opParam, u32 rankSize)
{
    if (opParam.opType != HcclCMDType::HCCL_CMD_ALLREDUCE && opParam.opType != HcclCMDType::HCCL_CMD_REDUCE
        && opParam.opType != HcclCMDType::HCCL_CMD_REDUCE_SCATTER
        && opParam.opType != HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V) {
        return false;
    }
    u8 deterministicLevel = GetDeterministicLevel(opParam.hcclComm);
    const HcclDataType dataType = opParam.opType == HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V ? opParam.vDataDes.dataType :
                                                                                             opParam.DataDes.dataType;
    HcclReduceOp reduceType = opParam.reduceType;
    return (deterministicLevel == static_cast<u8>(DeterministicEnableLevel::DETERMINISTIC_STRICT))
           && (dataType == HcclDataType::HCCL_DATA_TYPE_FP16 || dataType == HcclDataType::HCCL_DATA_TYPE_FP32
               || dataType == HcclDataType::HCCL_DATA_TYPE_BFP16 || dataType == HcclDataType::HCCL_DATA_TYPE_FP64)
           && (reduceType == HcclReduceOp::HCCL_REDUCE_SUM || reduceType == HcclReduceOp::HCCL_REDUCE_PROD)
           && rankSize > MIN_STRICT_RANK_NUM_ORDER_PRESERVED;
}

} // namespace ops_hccl

#endif // HCCL_ORDER_PRESERVED_COMMON_H

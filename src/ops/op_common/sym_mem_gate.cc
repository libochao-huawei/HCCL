/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sym_mem_gate.h"

namespace ops_hccl {

bool IsEveryTopoLevelClos(const TopoInfoWithNetLayerDetails* topoInfo)
{
    if (topoInfo == nullptr || topoInfo->netLayerDetails.netLayers.empty()) {
        return false;
    }
    // MESH_1D_CLOS（UBX）也可能各层都是纯 CLOS，需排除
    if (topoInfo->level0Topo != Level0Shape::CLOS) {
        return false;
    }
    for (auto netLayer : topoInfo->netLayerDetails.netLayers) {
        if (netLayer >= topoInfo->topoInstDetailsOfLayer.size()) {
            return false;
        }
        bool hasClos = false;
        for (const auto& topoTypeAndRankNum : topoInfo->topoInstDetailsOfLayer[netLayer].rankNumForTopoType) {
            if (topoTypeAndRankNum.second.empty()) {
                continue;
            }
            if (topoTypeAndRankNum.first != CommTopo::COMM_TOPO_CLOS) {
                return false;
            }
            hasClos = true;
        }
        if (!hasClos) {
            return false;
        }
    }
    return true;
}

bool IsReduceOpSymMemAllowed(const OpParam& param)
{
    // RSV 为 V 类算子，数据类型取 vDataDes.dataType（DataDes 对 V 类恒为 RESERVED）
    HcclDataType dataType
        = param.opType == HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V ? param.vDataDes.dataType : param.DataDes.dataType;
    // AIV 对称路径是 UB 本地归约、不走 Reduce64 的 int64 原子加模拟，int64 放行；其余排除与 AICPU 一致。
    if (param.engine == CommEngine::COMM_ENGINE_AIV) {
        return param.reduceType != HcclReduceOp::HCCL_REDUCE_PROD && dataType != HcclDataType::HCCL_DATA_TYPE_FP64
               && dataType != HcclDataType::HCCL_DATA_TYPE_UINT64;
    }
    return dataType != HcclDataType::HCCL_DATA_TYPE_INT64 && dataType != HcclDataType::HCCL_DATA_TYPE_UINT64
           && dataType != HcclDataType::HCCL_DATA_TYPE_FP64 && param.reduceType != HcclReduceOp::HCCL_REDUCE_PROD;
}

bool IsReduceOpSymMemDeterministic(
    const std::string& algName, const TopoInfoWithNetLayerDetails* topoInfo, HcclCMDType opType)
{
    if (topoInfo == nullptr) {
        return false;
    }
    switch (opType) {
        case HcclCMDType::HCCL_CMD_ALLREDUCE:
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER:
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V:
            if (algName == "AicpuAllReduceSoleNHR" || algName == "AicpuReduceScatterSoleNHR") {
                return true;
            }
            // AllReduce/ReduceScatter MeshChunkConcur: RS 段对称写方向(子类开关)已配套, 显式/默认选路均放行
            if (algName == "AicpuAllReduceSequenceMeshChunkConcurNHR"
                || algName == "AicpuReduceScatterSequenceMeshChunkConcurNHR") {
                return true;
            }
            if (algName == "AicpuAllReduceSoleNHRMultiLink" || algName == "AicpuReduceScatterSoleNHRMultiLink") {
                // 仅对两级纯CLOS组网放行：层级不超过两级，且各层均为纯CLOS组网
                return topoInfo->topoLevelNums <= TOPO_LEVEL_NUM_2 && IsEveryTopoLevelClos(topoInfo);
            }
            if (topoInfo->topoLevelNums != TOPO_LEVEL_NUM_1) {
                // 多级否决仅针对分层算法
                return false;
            }
            return algName == "AicpuReduceScatterPipeLineMeshNHR" || algName == "AicpuAllReducePipeLineMeshNHR"
                   || algName == "AicpuAllReduceSoleMeshChunkTwoShot" || algName == "AicpuReduceScatterSoleMeshChunk"
                   || algName == "AicpuReduceScatterConcurMeshNHR" || algName == "AicpuAllReduceConcurMeshTwoShotNHR"
                   || algName == "AicpuReduceScatterVSoleMeshChunk" || algName == "AivAllReduceSoleMeshTwoShot"
                   || algName == "AivReduceScatterSoleMesh";
        case HcclCMDType::HCCL_CMD_REDUCE:
            if (topoInfo->topoLevelNums == TOPO_LEVEL_NUM_1) {
                // 单级 MESH_1D 选到 SoleMesh/TwoShot，不在白名单，无零拷贝收益
                return false;
            }
            return algName == "AicpuReduceSoleNHR" || algName == "AicpuReduceParallelMeshNHR"
                   || algName == "AicpuReduceParallelNHRNHR";
        default:
            return false;
    }
}

bool IsOpSymMemAllowed(const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo)
{
    // algName 未定时（Selector 选路前算法尚未选出）跳过算法白名单，仅判类型/inplace 门禁；
    // 白名单由 RefreshSymmetricMemory 按最终 algName 终判。
    const bool algNameReady = param.algName[0] != '\0';
    switch (param.opType) {
        case HcclCMDType::HCCL_CMD_ALLGATHER_V:
            return !algNameReady || std::string(param.algName) == "AicpuAllGatherVSoleMesh";
        case HcclCMDType::HCCL_CMD_ALLGATHER:
        case HcclCMDType::HCCL_CMD_BROADCAST:
        case HcclCMDType::HCCL_CMD_ALLTOALL:
        case HcclCMDType::HCCL_CMD_ALLTOALLVC:
        case HcclCMDType::HCCL_CMD_SCATTER:
            return true;
        case HcclCMDType::HCCL_CMD_ALLREDUCE:
        case HcclCMDType::HCCL_CMD_REDUCE:
            return IsReduceOpSymMemAllowed(param)
                   && (!algNameReady || IsReduceOpSymMemDeterministic(param.algName, topoInfo, param.opType));
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER:
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V:
            return IsReduceOpSymMemAllowed(param) && param.inputPtr != param.outputPtr
                   && (!algNameReady || IsReduceOpSymMemDeterministic(param.algName, topoInfo, param.opType));
        default:
            return false;
    }
}

// 仅 Scatter 与 Reduce 跳过 input 侧探测：Scatter 非 root sendBuf 可空/虚值（API 结构原因）；
// Reduce 只写 root 的 output 窗口、不应额外要求注册 sendBuf。其余算子（含 RSV）双侧照常探测。
bool NeedSymMemInputSide(HcclCMDType opType)
{
    return opType != HcclCMDType::HCCL_CMD_SCATTER && opType != HcclCMDType::HCCL_CMD_REDUCE;
}

bool IsSymMemWindowValid(const OpParam& param)
{
    bool inputValid = !NeedSymMemInputSide(param.opType) || param.inputPtr == nullptr || param.inputSize == 0
                      || param.inputSymWindow != nullptr;
    bool outputValid = param.outputPtr == nullptr || param.outputSize == 0 || param.outputSymWindow != nullptr;
    return inputValid && outputValid;
}

} // namespace ops_hccl

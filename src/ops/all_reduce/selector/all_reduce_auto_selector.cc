/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "all_reduce_auto_selector.h"
#include "dpu_inline_reduce_selector.h"
#include "selector_registry.h"
#include "hccl_aiv_utils.h"
#include "ins_v2_all_reduce_order_preserved_executor.h"
#include "order_preserved_common.h"
#include "op_common.h"

#include <cstdlib>

namespace ops_hccl {
namespace {

    SelectorStatus SelectDpuAllReduceSequenceAlgo(
        const OpParam& opParam, const TopoInfoWithNetLayerDetails* topoInfo, std::string& selectAlgName,
        bool isInlineReduce)
    {
        if (!isInlineReduce) {
            selectAlgName = "DpuAllReduceSequenceMeshMesh";
            HCCL_INFO("[AllReduceAutoSelector] Using algo %s", selectAlgName.c_str());
            return SelectorStatus::MATCH;
        }
        if (!CanUseDpuInlineReduce(opParam, topoInfo)) {
            HCCL_DEBUG("[AllReduceAutoSelector] inline reduce not usable, sequence NHR not match.");
            return SelectorStatus::NOT_MATCH;
        }
        selectAlgName = "DpuAllReduceSequenceMeshNHR";
        HCCL_INFO("[AllReduceAutoSelector] Using algo %s", selectAlgName.c_str());
        return SelectorStatus::MATCH;
    }

} // namespace

constexpr u64 RS_MAX_DATA_SIZE = 16 * 1024 * 1024;
constexpr u64 AR_ONESHOT_1D_MAX_DATA_SIZE = 16 * 1024;
constexpr u64 AR_M2M_1D_MAX_DATA_SIZE = 8 * 1024 * 1024;
constexpr u64 AR_AICPU_1D_SMALL_DATA_SIZE = 8 * 1024 * 1024;
constexpr u64 AR_AICPU_1D_MAX_DATA_SIZE = 32 * 1024 * 1024;
constexpr u64 AR_AICPU_1D_CROSS_SMALL_DATA_SIZE = 32 * 1024 * 1024;
constexpr u64 AR_AICPU_1D_64DATATYPE_DATA_SIZE = 8 * 1024 * 1024;
constexpr u32 MAX_RANK_NUM_FOR_CONCURRENT_ALGO = 4;
constexpr u32 MAX_RANK_NUM_FOR_REDUCE_MS_ALGO = 8;
constexpr u64 AR_FLATTEN_MAX_DATA_SIZE = 512 * 1024;
constexpr u64 AR_CCU_CLOS_1D_SMALL_DATA_SIZE = 8 * 1024 * 1024;
// CLOS 单层组网下 Mesh/NHR 选路阈值，小数据量场景 Mesh 性能优于 NHR
constexpr u64 AR_CCU_CLOS_MESH_SMALL_DATA_SIZE = 512 * 1024;
constexpr u64 AR_AICPU_SEQUENCE_DATA_SIZE = 4ULL * 1024 * 1024 * 1024;
constexpr u64 OMNI_PCIE_AR_DATA_SIZE = 32 * 1024 * 1024;
constexpr u64 OMNI_UBX_AR_SCHED_DATA_SIZE = 64 * 1024 * 1024;
constexpr u64 OMNI_UBX_AR_8P_SCHED_DATA_SIZE = 256 * 1024 * 1024;
constexpr u64 OMNI_UBX_AR_RANK_NUM_EIGHT = 8;
constexpr u64 OMNI_UBX_AR_MS_DATA_SIZE = 32 * 1024 * 1024;
constexpr u64 AR_NDA_PIPELINE_MIN_DATA_SIZE = 4 * 1024 * 1024;
constexpr u64 OMNI_UBX_AR_LARGE_SIZE = 128 * 1024 * 1024;
constexpr u64 OMNI_UBX_AR_16P_LARGE_SIZE = 256 * 1024 * 1024;
constexpr u32 OMNI_UBX_AR_RANK_SIZE = 16;
constexpr u64 AR_AIV_SMALL_DATA_SIZE_IN_BOARD = 128 * 1024;
constexpr u64 AR_AIV_PCIE_MIX_ONESHOT_MAX_DATA_SIZE = 1024;
constexpr u64 AR_AIV_BOARD_SIZE = 8;
constexpr u32 AR_UBX_8P_RANK_SIZE = 8;
constexpr u32 AR_UBX_16P_RANK_SIZE = 16;
constexpr u32 AR_UBX_MESH_RANK_SIZE = 4;
constexpr u64 AR_UBX_8P_AIV_FALLBACK_THRESHOLD = 256 * 1024 * 1024;
constexpr u64 AR_UBX_16P_AIV_FALLBACK_THRESHOLD = 8 * 1024 * 1024;
constexpr u32 DEVICE_NUM_PER_MODULE_8 = 8;
constexpr u64 AR_2P_DETOUR_DATA_SIZE = 8 * 1024 * 1024;
constexpr u32 AR_MORE_64P_SEQ_MAX_DATA_SIZE = 32 * 1024 * 1024;
constexpr u32 AR_NDA_NHR_MESH_MAX_RANK_SIZE = 16;
constexpr u64 AR_NDA_NHR_MESH_MAX_DATA_SIZE = 8 * 1024 * 1024;
constexpr u32 AR_CCU_MAX_RANK_SIZE = 64;
constexpr u64 AR_CCU_SEQ_MAX_DATA_SIZE = 64 * 1024 * 1024;
constexpr u64 AR_DPU_CLOS_SMALL_DATA_SIZE = 32 * 1024 * 1024;
constexpr u32 AR_DPU_CLOS_SMALL_RANK_SIZE = 64;
SelectorStatus AllReduceAutoSelector::SelectCcuMsAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    if (topoInfo == nullptr) {
        HCCL_DEBUG("[AllReduceAutoSelector] topoInfo is nullptr");
        return SelectorStatus::NOT_MATCH;
    }
    (void)configAlgMap;
    HCCL_DEBUG("[AllReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);

    // 保序模式不支持CCU_MS，需要回退到AICPU
    CHK_PRT_RET(
        IsNeedStrictModeForOrderPreserved(opParam, topoInfo->userRankSize),
        HCCL_DEBUG("[AllReduceAutoSelector] DETERMINISTIC_STRICT mode not supported for CCU_MS, fallback to AICPU."),
        SelectorStatus::NOT_MATCH);

    if (topoInfo->topoLevelNums > 1) {
        HCCL_DEBUG("[AllReduceAutoSelector] levelNum > 1 is not supported yet for ccu_ms mode.");
        return SelectorStatus::NOT_MATCH;
    }

    // MS 模式不支持 int8
    CHK_PRT_RET(
        opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
        HCCL_DEBUG(
            "[AllReduceAutoSelector] dataType[%d] is not supported yet for ccu_ms mode.", opParam.DataDes.dataType),
        SelectorStatus::NOT_MATCH);

    // MS 模式不支持 PROD
    CHK_PRT_RET(
        opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD,
        HCCL_DEBUG("[AllReduceAutoSelector] ReduceOp[%d] is not supported yet for ccu_ms mode.", opParam.reduceType),
        SelectorStatus::NOT_MATCH);

    if (Is64BitDataType(opParam.DataDes.dataType)) {
        HCCL_DEBUG("[AllReduceAutoSelector] ccu_ms mode does not support INT64, UINT64, FP64.");
        return SelectorStatus::NOT_MATCH;
    }

    return SelectMeshAlgo(topoInfo, opParam, selectAlgName);
}

SelectorStatus AllReduceAutoSelector::SelectMeshUBXAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, std::string& selectAlgName, u64 dataSize) const
{
    // UBX机型
    bool isMeshNumEqualToClosNum = false;
    bool isClosNumMultipleOfMeshNum = false;
    CHK_PRT_RET(
        CheckMeshNumEqualToClosNum(topoInfo, isMeshNumEqualToClosNum) != HCCL_SUCCESS,
        HCCL_DEBUG("[AllReduceAutoSelector][SelectMeshUBXAlgo] CheckMeshNumEqualToClosNum failed."),
        SelectorStatus::NOT_MATCH);
    CHK_PRT_RET(
        CheckClosNumMultipleOfMeshNum(topoInfo, isClosNumMultipleOfMeshNum) != HCCL_SUCCESS,
        HCCL_DEBUG("[AllReduceAutoSelector][SelectMeshUBXAlgo] CheckClosNumMultipleOfMeshNum failed."),
        SelectorStatus::NOT_MATCH);
    if (isMeshNumEqualToClosNum && topoInfo->userRankSize <= MAX_RANK_NUM_FOR_CONCURRENT_ALGO) {
        // 4P mesh
        if (IsSmallData(dataSize)) {
            // 小数据量，用1d mesh算法
            selectAlgName = "CcuMSAllReduceSoleMeshOneShot";
        } else {
            // 大数据量，用mesh+clos并行算法
            selectAlgName = "CcuMSAllReduceConcurMeshNHRMultiLink";
        }
    } else if (isClosNumMultipleOfMeshNum && !IsSmallData(dataSize)) {
        if (dataSize < OMNI_UBX_AR_MS_DATA_SIZE) {
            HCCL_DEBUG(
                "[AllReduceAutoSelector][%s] dataSize[%llu] < OMNI_UBX_AR_MS_DATA_SIZE[%llu], ccu_ms mode not "
                "matched, fallback.",
                __func__, dataSize, OMNI_UBX_AR_MS_DATA_SIZE);
            return SelectorStatus::NOT_MATCH;
        } else {
            selectAlgName = "CcuMSAllReducePipeLineMeshNHR";
        }
    } else if (topoInfo->userRankSize <= MAX_RANK_NUM_FOR_REDUCE_MS_ALGO) {
        // 跨4p回退
        selectAlgName = "CcuMSAllReduceSoleMesh";
    } else {
        HCCL_DEBUG("[AllReduceAutoSelector] level0Topo[%u] is not supported mesh yet.", topoInfo->level0Topo);
        return SelectorStatus::NOT_MATCH;
    }

    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectMeshAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName) const
{
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    // 2P场景且数据量大于阈值时回退到AICPU
    if (IsTwoLevelNetLayer(topoInfo, opParam) && topoInfo->userRankSize == 2 && dataSize >= AR_2P_DETOUR_DATA_SIZE) {
        HCCL_DEBUG(
            "[AllReduceAutoSelector] 2P scenario with data size[%llu], "
            "fallback to CCU sched for better performance.",
            dataSize);
        return SelectorStatus::NOT_MATCH;
    }
    if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
        if (topoInfo->level0MeshType == Level0MeshType::TWO_DIE_REGULAR) {
            if (IsSmallData(dataSize)) {
                selectAlgName = "CcuMSAllReduceSoleMesh2Die";
            } else {
                selectAlgName = "CcuMSAllReduceSequenceMesh2Die";
            }
        } else if (topoInfo->level0MeshType == Level0MeshType::TWO_DIE_NOT_REGULAR) {
            HCCL_DEBUG("[AllReduceAutoSelector][%s] TWO_DIE_NOT_REGULAR not match", __func__);
            return SelectorStatus::NOT_MATCH;
        } else if (IsSmallData(dataSize)) {
            selectAlgName = "CcuMSAllReduceSoleMeshOneShot";
        } else {
            if (IsDevType960() && dataSize > SMALL_COUNT_16M && IsTwoLevelNetLayer(topoInfo, opParam)) {
                selectAlgName = "CcuMSAllReduceSoleMeshConcur";
            } else {
                selectAlgName = "CcuMSAllReduceSoleMesh";
            }
        }
    } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
        return SelectMeshUBXAlgo(topoInfo, selectAlgName, dataSize);
    } else {
        HCCL_DEBUG("[AllReduceAutoSelector] level0Topo[%u] is not supported yet.", topoInfo->level0Topo);
        return SelectorStatus::NOT_MATCH;
    }
    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectCcuScheduleAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    (void)configAlgMap;
    u32 ccuSize = AR_CCU_MAX_RANK_SIZE;
    HCCL_DEBUG("[AllReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);

    if (topoInfo->level2UbRtp) {
        HCCL_INFO(
            "[AllReduceAutoSelector][%s] ccu schedule is not supported with level2UbRtp, reset to default.", __func__);
        return SelectorStatus::NOT_MATCH;
    }

    if (topoInfo->topoLevelNums >= TOPO_LEVEL_NUM_3) {
        HCCL_INFO(
            "[AllReduceAutoSelector][%s] ccu schedule is not supported when topoLevelNums >= 3(levelNum[%u]), reset to "
            "default.",
            __func__, topoInfo->topoLevelNums);
        return SelectorStatus::NOT_MATCH;
    }

    // 保序模式不支持CCU_SCHED，需要回退到AICPU
    CHK_PRT_RET(
        IsNeedStrictModeForOrderPreserved(opParam, topoInfo->userRankSize),
        HCCL_DEBUG("[AllReduceAutoSelector] DETERMINISTIC_STRICT mode not supported for CCU_SCHED, fallback to AICPU."),
        SelectorStatus::NOT_MATCH);

    // ccu 模式不支持 PROD
    CHK_PRT_RET(
        opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD,
        HCCL_DEBUG(
            "[AllReduceAutoSelector] ReduceOp[%d] is not supported yet for ccu schedule mode.", opParam.reduceType),
        SelectorStatus::NOT_MATCH);

    if (Is64BitDataType(opParam.DataDes.dataType)) {
        HCCL_DEBUG("[AllReduceAutoSelector] ccu_schedule mode does not support INT64, UINT64, FP64.");
        return SelectorStatus::NOT_MATCH;
    }
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;

    if (topoInfo->topoLevelNums > 1) {
        if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
            // Level1Nhr 已在 CalcTopoShape 中设置（GCD==1 时为 true）
            if (topoInfo->Level1Nhr) {
                selectAlgName = "CcuSchedAllReduceSoleNHR";
                HCCL_INFO("[AllReduceAutoSelector] Level1Nhr=true, select [%s]", selectAlgName.c_str());
                return SelectorStatus::MATCH;
            } else if (topoInfo->netLayerDetails.localNetInsSizeOfLayer[0] == 1) {
                selectAlgName = "CcuSchedAllReduceSoleNHR";
            } else if (topoInfo->is2DieFullMesh) {
                HCCL_DEBUG("[AllReduceAutoSelector] 2DieFullMesh is not supported yet for ccu schedule mode.");
                return SelectorStatus::NOT_MATCH;
            } else if (dataSize <= AR_MORE_64P_SEQ_MAX_DATA_SIZE && topoInfo->userRankSize > ccuSize) {
                selectAlgName = "CcuSchedAllReduceSequenceMeshMesh";
            } else if (
                dataSize <= RS_MAX_DATA_SIZE && topoInfo->userRankSize >= ccuSize
                && !Is8BitDataType(opParam.DataDes.dataType)) {
                selectAlgName = "CcuSchedAllReduceSequenceMeshMesh";
                return SelectorStatus::MATCH;
            } else if (
                dataSize <= AR_FLATTEN_MAX_DATA_SIZE && topoInfo->userRankSize <= ccuSize
                && !Is8BitDataType(opParam.DataDes.dataType)) {
                selectAlgName = "CcuSchedAllReduceSoleMesh";
                return SelectorStatus::MATCH;
            } else if (
                dataSize <= AR_CCU_SEQ_MAX_DATA_SIZE && topoInfo->userRankSize < ccuSize
                && !Is8BitDataType(opParam.DataDes.dataType)) {
                selectAlgName = "CcuSchedAllReduceSequenceMeshMesh";
                return SelectorStatus::MATCH;
            } else if (IsSmallDataCCU(dataSize, topoInfo->userRankSize)) { // 64M以下跑ccu
                // 性能优化改用MS做reduce后不支持int8
                CHK_PRT_RET(
                    opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
                    HCCL_DEBUG(
                        "[AllReduceAutoSelector] dataType[%d] is not supported yet for ccu schedule mode with ms "
                        "reduce. levelNum[%u]",
                        opParam.DataDes.dataType, topoInfo->topoLevelNums),
                    SelectorStatus::NOT_MATCH);
                selectAlgName = "CcuSchedAllReduceParallelMeshNHR";
                return SelectorStatus::MATCH;
            } else {
                return SelectorStatus::NOT_MATCH; // 64M以上切为aicpu
            }
        } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
            if (dataSize < AR_CCU_CLOS_1D_SMALL_DATA_SIZE) {
                selectAlgName = "CcuSchedAllReduceSoleNHR";
                return SelectorStatus::MATCH;
            } else {
                return SelectorStatus::NOT_MATCH;
            }
        } else {
            HCCL_DEBUG(
                "[AllReduceAutoSelector] level0Topo[%d] is not supported yet for ccu schedule mode.",
                topoInfo->level0Topo);
            return SelectorStatus::NOT_MATCH;
        }
    } else {
        return SelectCcuScheduleLevel0Algo(topoInfo, opParam, selectAlgName, dataSize);
    }
    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectCcuScheduleLevel0UBXAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, std::string& selectAlgName, const u64 dataSize) const
{
    // UBX机型
    bool isMeshNumEqualToClosNum = false;
    bool isClosNumMultipleOfMeshNum = false;
    CHK_PRT_RET(
        CheckMeshNumEqualToClosNum(topoInfo, isMeshNumEqualToClosNum) != HCCL_SUCCESS,
        HCCL_DEBUG("[AllReduceAutoSelector][SelectCcuScheduleLevel0UBXAlgo] CheckMeshNumEqualToClosNum failed."),
        SelectorStatus::NOT_MATCH);
    CHK_PRT_RET(
        CheckClosNumMultipleOfMeshNum(topoInfo, isClosNumMultipleOfMeshNum) != HCCL_SUCCESS,
        HCCL_DEBUG("[AllReduceAutoSelector][SelectCcuScheduleLevel0UBXAlgo] CheckClosNumMultipleOfMeshNum failed."),
        SelectorStatus::NOT_MATCH);
    if (isMeshNumEqualToClosNum && topoInfo->userRankSize <= MAX_RANK_NUM_FOR_CONCURRENT_ALGO) {
        // 4P mesh
        if (IsSmallData(dataSize)) {
            // 小数据量，用1d mesh算法
            selectAlgName = "CcuSchedAllReduceSoleMesh";
        } else {
            // 大数据量，用mesh+clos并行算法
            selectAlgName = "CcuSchedAllReduceConcurMeshNHRMultiLink";
        }
    } else if (isClosNumMultipleOfMeshNum && !IsSmallData(dataSize)) {
        // 矩形场景大数据量：8P 用 1d mesh，其他场景用 parallel；超过阈值统一切 pipeline
        const u64 pipelineThreshold = topoInfo->userRankSize == OMNI_UBX_AR_RANK_NUM_EIGHT ?
                                          OMNI_UBX_AR_8P_SCHED_DATA_SIZE :
                                          OMNI_UBX_AR_SCHED_DATA_SIZE;
        if (dataSize < pipelineThreshold) {
            selectAlgName = topoInfo->userRankSize == OMNI_UBX_AR_RANK_NUM_EIGHT ?
                                "CcuSchedAllReduceSoleMesh" :
                                "CcuSchedAllReduceParallelMeshNHRMultiJetty";
        } else {
            selectAlgName = "CcuSchedAllReducePipeLineMeshNHR";
        }
    } else {
        // 其他场景，用1d mesh算法
        selectAlgName = "CcuSchedAllReduceSoleMesh";
    }

    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectCcuScheduleLevel0AlgoMesh1D(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName,
    const u64 dataSize) const
{
    // 性能优化改用MS做reduce后不支持int8
    CHK_PRT_RET(
        opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
        HCCL_DEBUG(
            "[AllReduceAutoSelector] dataType[%d] is not supported yet for ccu schedule mode "
            "with ms reduce.",
            opParam.DataDes.dataType),
        SelectorStatus::NOT_MATCH);
    double ratio;
    if (topoInfo->userRankSize == 0) {
        HCCL_DEBUG("[AllReduceAutoSelector] the selector userRankSize not set");
        ratio = 1;
    } else {
        ratio = DEFAULT_RANK_SIZE / topoInfo->userRankSize / topoInfo->userRankSize;
    }
    if (dataSize * ratio > AR_M2M_1D_MAX_DATA_SIZE) {
        return SelectorStatus::NOT_MATCH;
    }
    if (topoInfo->level0MeshType == Level0MeshType::TWO_DIE_REGULAR) {
        if (IsSmallData(dataSize)) {
            selectAlgName = "CcuSchedAllReduceSoleMesh2Die";
        } else {
            selectAlgName = "CcuSchedAllReduceSequenceMesh2Die";
        }
    } else if (topoInfo->level0MeshType == Level0MeshType::TWO_DIE_NOT_REGULAR) {
        HCCL_DEBUG("[AllReduceAutoSelector][%s] TWO_DIE_NOT_REGULAR not match", __func__);
        return SelectorStatus::NOT_MATCH;
    } else {
        selectAlgName = "CcuSchedAllReduceSoleMesh";
    }
    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectCcuScheduleLevel0Algo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName,
    const u64 dataSize) const
{
    if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
        return SelectCcuScheduleLevel0AlgoMesh1D(topoInfo, opParam, selectAlgName, dataSize);
    } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
        if (topoInfo->level0PcieMix) {
            if (IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)) {
                return SelectCcuScheduleLevel0AlgoMesh1D(topoInfo, opParam, selectAlgName, dataSize);
            } else {
                // PCIE-SW定制机型，Mesh无法链接全卡时，需要跨pcie链路，不支持ccu模式
                HCCL_WARNING("[AllReduceAutoSelector] pcie mixed topo is not supported yet for ccu schedule mode.");
                return SelectorStatus::NOT_MATCH;
            }
        } else {
            CHK_PRT_RET(
                opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
                HCCL_DEBUG(
                    "[AllReduceAutoSelector] dataType[%d] is not supported yet for ccu schedule mode. "
                    "with ms reduce.",
                    opParam.DataDes.dataType),
                SelectorStatus::NOT_MATCH);
            return SelectCcuScheduleLevel0UBXAlgo(topoInfo, selectAlgName, dataSize);
        }
    } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
        if (topoInfo->level0PcieMix) {
            // PCIE-SW定制机型，Mesh无法链接全卡时，需要跨pcie链路，不支持ccu模式
            HCCL_WARNING("[AllReduceAutoSelector] pcie mixed topo is not supported yet for ccu schedule mode.");
            return SelectorStatus::NOT_MATCH;
        }
        // mesh 算法不支持 int8，且 CLOS 建链要求拓扑中只有一个 die 的 channel，不满足时回退 NHR
        if (dataSize < AR_CCU_CLOS_MESH_SMALL_DATA_SIZE && IsLevel0SingleClosInst(topoInfo)
            && opParam.DataDes.dataType != HcclDataType::HCCL_DATA_TYPE_INT8) {
            selectAlgName = "CcuSchedAllReduceSoleMesh";
        } else if (dataSize < AR_CCU_CLOS_1D_SMALL_DATA_SIZE) {
            selectAlgName = "CcuSchedAllReduceSoleNHR";
        } else {
            return SelectorStatus::NOT_MATCH;
        }
    } else {
        HCCL_DEBUG(
            "[AllReduceAutoSelector] level0Topo[%d] is not supported yet for ccu schedule mode.", topoInfo->level0Topo);
        return SelectorStatus::NOT_MATCH;
    }
    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectAicpuAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    (void)configAlgMap;
    HCCL_DEBUG("[AllReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;

    if (IsNeedStrictModeForOrderPreserved(opParam, topoInfo->userRankSize)) {
        // 统一走分组all2all实现，AG由executor按rankSize选择Mesh1D/NHR
        selectAlgName = "AicpuAllReduceStrictOrderedMesh";
        HCCL_INFO(
            "[AllReduceAutoSelector] DETERMINISTIC_STRICT mode, rankSize[%u], select [%s]", topoInfo->userRankSize,
            selectAlgName.c_str());
        return SelectorStatus::MATCH;
    }

    bool isDataTypeOrReduceTypeSpecial = IsDataTypeOrReduceTypeSpecial(opParam);
    if (topoInfo->topoLevelNums > 1) {
        bool level0AndLevel1Symetric = topoInfo->level0Symmetric && topoInfo->level1Symmetric;
        if (isDataTypeOrReduceTypeSpecial) {
            selectAlgName = "AicpuAllReduceSoleNHRAicpuReduce";
        } else if (
            level0AndLevel1Symetric && topoInfo->deviceNumPerModule == DEVICE_NUM_PER_MODULE_8
            && topoInfo->topLevelUboe) {
            if (topoInfo->topoLevelNums == TOPO_LEVEL_NUM_2) {
                selectAlgName = "AicpuAllReducePipeLineMeshNHR";
            } else {
                selectAlgName = "AicpuAllReducePipeLineMeshNHRNHR";
            }
        } else if (level0AndLevel1Symetric && topoInfo->topoLevelNums == TOPO_LEVEL_NUM_3 && topoInfo->topLevelUboe) {
            selectAlgName = "AicpuAllReduceParallelMeshNHR";
        } else if (topoInfo->Level1Nhr) {
            // Level1Nhr 已在 CalcTopoShape 中设置（GCD==1 时为 true）
            selectAlgName = "AicpuAllReduceSoleNHR";
            HCCL_INFO("[AllReduceAutoSelector] Level1Nhr=true, select [%s]", selectAlgName.c_str());
        } else if (topoInfo->netLayerDetails.localNetInsSizeOfLayer[0] == 1) {
            selectAlgName = "AicpuAllReduceSoleNHR";
        } else if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
            if (topoInfo->topoLevelNums == TOPO_LEVEL_NUM_3) {
                if (level0AndLevel1Symetric) {
                    selectAlgName = "AicpuAllReduceSequenceMeshConcurNHRNHR";
                } else {
                    selectAlgName = "AicpuAllReduceSoleNHR";
                }
            } else if (topoInfo->topoLevelNums == TOPO_LEVEL_NUM_2) {
                if (dataSize > AR_AICPU_1D_CROSS_SMALL_DATA_SIZE) {
                    selectAlgName = (dataSize > AR_AICPU_SEQUENCE_DATA_SIZE) ? "AicpuAllReduceSequenceMeshConcurNHR" :
                                                                               "AicpuAllReduceParallelMeshNHR";
                } else {
                    selectAlgName = "AicpuAllReduceSoleNHR";
                }
            } else {
                selectAlgName = "AicpuAllReduceSoleNHR";
            }
        } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
            selectAlgName = "AicpuAllReduceSoleNHRMultiLink";
        } else {
            return SelectorStatus::NOT_MATCH;
        }
    } else {
        return SelectMeshAlgoAicpu(topoInfo, opParam, selectAlgName);
    }

    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectMeshAlgoAicpuUBX(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, const u64 dataSize, std::string& selectAlgName,
    bool isDataTypeOrReduceTypeSpecial) const
{
    // UBX机型
    bool isMeshNumEqualToClosNum = false;
    bool isClosNumMultipleOfMeshNum = false;
    CHK_PRT_RET(
        CheckMeshNumEqualToClosNum(topoInfo, isMeshNumEqualToClosNum) != HCCL_SUCCESS,
        HCCL_ERROR("[Algo][AllReduceAutoSelector] CheckMeshNumEqualToClosNum failed."), SelectorStatus::NOT_MATCH);
    CHK_PRT_RET(
        CheckClosNumMultipleOfMeshNum(topoInfo, isClosNumMultipleOfMeshNum) != HCCL_SUCCESS,
        HCCL_ERROR("[Algo][AllReduceAutoSelector] CheckClosNumMultipleOfMeshNum failed."), SelectorStatus::NOT_MATCH);
    if (isMeshNumEqualToClosNum && topoInfo->userRankSize <= MAX_RANK_NUM_FOR_CONCURRENT_ALGO) {
        if (isDataTypeOrReduceTypeSpecial) {
            selectAlgName = dataSize <= AR_AICPU_1D_64DATATYPE_DATA_SIZE ? "AicpuAllReduceSoleMeshOneShot" :
                                                                           "AicpuAllReduceSoleMeshTwoShot";
        } else if (dataSize <= AR_AICPU_1D_SMALL_DATA_SIZE) {
            selectAlgName = "AicpuAllReduceSoleMeshOneShot";
        } else {
            // 大数据量，用mesh+clos并行算法
            selectAlgName = "AicpuAllReduceConcurMeshTwoShotNHR";
        }
    } else if (isDataTypeOrReduceTypeSpecial) {
        selectAlgName = "AicpuAllReduceSoleNHRAicpuReduce";
    } else if (isClosNumMultipleOfMeshNum && IsLargeData(dataSize)) {
        if (opParam.supportSymmetricMemory
            && ((dataSize >= OMNI_UBX_AR_LARGE_SIZE && topoInfo->userRankSize < OMNI_UBX_AR_RANK_SIZE)
                || dataSize >= OMNI_UBX_AR_16P_LARGE_SIZE)) {
            selectAlgName = "AicpuAllReducePipeLineMeshNHR";
        } else {
            // 矩形场景大数据量，用Parallel并行算法
            selectAlgName = "AicpuAllReduceParallelMeshNHRMultiJetty";
        }
    } else {
        // 其他场景，用1d NHR算法
        selectAlgName = "AicpuAllReduceSoleNHR";
    }

    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectMeshAlgoAicpu(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName) const
{
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;

    bool isDataTypeOrReduceTypeSpecial = IsDataTypeOrReduceTypeSpecial(opParam);
    double ratio;
    if (topoInfo->userRankSize == 0) {
        HCCL_WARNING("[AllReduceAutoSelector] the selector userRankSize not set");
        ratio = 1;
    } else {
        ratio = DEFAULT_RANK_SIZE / topoInfo->userRankSize / topoInfo->userRankSize;
    }
    bool isTwoLevelFlag = IsTwoLevelNetLayer(topoInfo, opParam);
    bool overSequenceDataThreshold = dataSize > AR_AICPU_SEQUENCE_DATA_SIZE;
    if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
        if (isDataTypeOrReduceTypeSpecial) {
            selectAlgName = dataSize <= AR_AICPU_1D_64DATATYPE_DATA_SIZE ? "AicpuAllReduceSoleMeshOneShot" :
                                                                           "AicpuAllReduceSoleMeshTwoShot";
        } else if (isTwoLevelFlag && topoInfo->userRankSize == 2 && dataSize >= AR_2P_DETOUR_DATA_SIZE) {
            // 两p条件下生效
            selectAlgName = "AicpuAllReduceSoleMeshConcur";
        } else if (dataSize <= AR_AICPU_1D_SMALL_DATA_SIZE) {
            selectAlgName = "AicpuAllReduceSoleMeshOneShot";
        } else if (dataSize * ratio > AR_AICPU_1D_MAX_DATA_SIZE) {
            selectAlgName = (isTwoLevelFlag && overSequenceDataThreshold) ? "AicpuAllReduceSoleMeshConcur" :
                                                                            "AicpuAllReduceSoleMeshChunkTwoShot";
        } else {
            selectAlgName = "AicpuAllReduceSoleMeshTwoShot";
        }
    } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
        if (isDataTypeOrReduceTypeSpecial) {
            selectAlgName = "AicpuAllReduceSoleNHRAicpuReduce";
        } else {
            selectAlgName = "AicpuAllReduceSoleNHRMultiLink";
        }
    } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
        if (topoInfo->level0PcieMix) {
            if (IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)) {
                if (isDataTypeOrReduceTypeSpecial) {
                    selectAlgName = dataSize <= AR_AICPU_1D_64DATATYPE_DATA_SIZE ? "AicpuAllReduceSoleMeshOneShot" :
                                                                                   "AicpuAllReduceSoleMeshTwoShot";
                } else if (dataSize <= AR_AICPU_1D_SMALL_DATA_SIZE) {
                    selectAlgName = "AicpuAllReduceSoleMeshOneShot";
                } else if (dataSize * ratio > AR_AICPU_1D_MAX_DATA_SIZE) {
                    selectAlgName = "AicpuAllReduceSoleMeshChunkTwoShot";
                } else {
                    selectAlgName = "AicpuAllReduceSoleMeshTwoShot";
                }
            } else {
                if (isDataTypeOrReduceTypeSpecial) {
                    selectAlgName = "AicpuAllReduceSequenceMeshNHRAicpuReduce";
                } else {
                    selectAlgName = (dataSize < OMNI_PCIE_AR_DATA_SIZE) ? "AicpuAllReduceParallelMeshNHR" :
                                                                          "AicpuAllReducePipeLineMeshNHR";
                }
            }
        } else {
            return SelectMeshAlgoAicpuUBX(topoInfo, opParam, dataSize, selectAlgName, isDataTypeOrReduceTypeSpecial);
        }
    } else {
        HCCL_ERROR("[AllReduceAutoSelector] topo not match");
        return SelectorStatus::NOT_MATCH;
    }

    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectAivAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    (void)configAlgMap;
    HCCL_DEBUG("[Algo][AllReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);

    if (topoInfo->level2UbRtp) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG, "[AllReduceAutoSelector][%s] aiv is not supported with level2UbRtp, reset to default.",
            __func__);
        return SelectorStatus::NOT_MATCH;
    }

    if (topoInfo->topoLevelNums >= TOPO_LEVEL_NUM_3) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG,
            "[AllReduceAutoSelector][%s] aiv is not supported when topoLevelNums >= 3(levelNum[%u]), reset to default.",
            __func__, topoInfo->topoLevelNums);
        return SelectorStatus::NOT_MATCH;
    }

    // 保序模式不支持AIV，需要回退到AICPU
    CHK_PRT_RET(
        IsNeedStrictModeForOrderPreserved(opParam, topoInfo->userRankSize),
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG,
            "[AllReduceAutoSelector][Algo][AllReduceAutoSelector] DETERMINISTIC_STRICT mode is not supported yet for "
            "AIV mode."),
        SelectorStatus::NOT_MATCH);

    // aiv 模式不支持 PROD
    CHK_PRT_RET(
        opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD,
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG, "[Algo][AllReduceAutoSelector] ReduceOp[%d] is not supported yet for aiv mode.",
            opParam.reduceType),
        SelectorStatus::NOT_MATCH);

    if (opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_UINT64
        || opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_FP64) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG, "[Algo][AllReduceAutoSelector] aiv mode does not support UINT64, FP64.");
        return SelectorStatus::NOT_MATCH;
    }

    if (topoInfo->userRankSize > MAX_RANK_SIZE) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG, "[AllReduceAutoSelector] rankSize[%u] larger than [%u]", topoInfo->userRankSize,
            MAX_RANK_SIZE);
        return SelectorStatus::NOT_MATCH;
    }

    void* cclBufferAddr;
    uint64_t cclBufferSize;
    CHK_PRT_RET(
        HcclGetHcclBuffer(opParam.hcclComm, &cclBufferAddr, &cclBufferSize) != HCCL_SUCCESS,
        HCCL_AIV_NOT_MATCH_LOG(opParam, HCCL_WARNING, "[AllReduceAutoSelector] HcclGetHcclBuffer failed."),
        SelectorStatus::NOT_MATCH);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    const bool isUBX = topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS && !topoInfo->level0PcieMix;
    const u64 baseThreshold = isUBX && topoInfo->userRankSize == AR_UBX_16P_RANK_SIZE ?
                                  AR_UBX_16P_AIV_FALLBACK_THRESHOLD :
                                  AIV_MAX_PER_RANK_DATA_SIZE * topoInfo->userRankSize;
    if (opParam.opExecuteConfig != OpExecuteConfig::AIV_ONLY && dataSize >= baseThreshold) {
        bool isUbx8PWith4PMesh = false;
        if (isUBX && topoInfo->userRankSize == AR_UBX_8P_RANK_SIZE && !topoInfo->topoInstDetailsOfLayer.empty()) {
            const auto& rankNumMap = topoInfo->topoInstDetailsOfLayer[0].rankNumForTopoType;
            const auto meshItr = rankNumMap.find(CommTopo::COMM_TOPO_1DMESH);
            if (meshItr != rankNumMap.end() && !meshItr->second.empty()) {
                isUbx8PWith4PMesh = meshItr->second[0] == AR_UBX_MESH_RANK_SIZE;
            }
        }
        const u64 fallbackThreshold = isUbx8PWith4PMesh ? AR_UBX_8P_AIV_FALLBACK_THRESHOLD : baseThreshold;
        if (dataSize >= fallbackThreshold) {
            HCCL_DEBUG(
                "[AllReduceAutoSelector][%s] dataSize[%llu] >= AIV fallback threshold[%llu], rankSize[%u]", __func__,
                dataSize, fallbackThreshold, topoInfo->userRankSize);
            return SelectorStatus::NOT_MATCH;
        }
    }
    if (dataSize > cclBufferSize * AIV_MAX_CCL_LOOP_NUM) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG,
            "[AllReduceAutoSelector][%s] dataSize[%llu] too large for cclBufferSize[%llu], maxSupportSize[%llu]",
            __func__, dataSize, cclBufferSize, cclBufferSize * AIV_MAX_CCL_LOOP_NUM);
        return SelectorStatus::NOT_MATCH;
    }

    if (topoInfo->level0Topo != Level0Shape::MESH_1D) {
        selectAlgName = (topoInfo->level0PcieMix && dataSize <= AR_AIV_PCIE_MIX_ONESHOT_MAX_DATA_SIZE) ?
                            "AivAllReduceSoleMeshOneShot" :
                            "AivAllReduceSoleMeshTwoShot";
    } else if (topoInfo->userRankSize <= AR_AIV_BOARD_SIZE) {
        // 板内8p场景，按照时延拐点选择算法
        if (dataSize < AR_AIV_SMALL_DATA_SIZE_IN_BOARD) {
            selectAlgName = "AivAllReduceSoleMeshOneShot";
        } else {
            selectAlgName = "AivAllReduceSoleMeshTwoShot";
        }
    } else {
        if (IsSmallData(dataSize)) {
            selectAlgName = "AivAllReduceSoleMeshOneShot";
        } else {
            selectAlgName = "AivAllReduceSoleMeshTwoShot";
        }
    }

    HCCL_DEBUG("[AllReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectNdrAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    std::vector<HcclAlgoType> algos = GetConfiguredAlgorithms(opParam.opType, configAlgMap);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    HCCL_INFO(
        "[AllReduceAutoSelector] hccl algo op config: config opType:%d, level0:%u, level1:%u, level2:%u, level3:%u",
        opParam.opType, algos[0], algos[1], algos[2], algos[3]);
    if (topoInfo->topoLevelNums > 1) {
        if ((topoInfo->deviceNumPerModule == 1) || HasLevel0InstSizeOne(topoInfo)
            || (topoInfo->level0Topo == Level0Shape::MESH_1D)) {
            return SelectDpuAllReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
        } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
            if (!topoInfo->level0PcieMix && !IsDataTypeOrReduceTypeSpecial(opParam)) {
                selectAlgName = "DpuAllReducePipeLineMeshNHRNHR";
                HCCL_INFO("[AllReduceAutoSelector] Using algo DpuAllReducePipeLineMeshNHRNHR");
                return SelectorStatus::MATCH;
            } else {
                return SelectDpuAllReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
            }
        } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
            if ((topoInfo->userRankSize >= AR_DPU_CLOS_SMALL_RANK_SIZE || dataSize >= AR_DPU_CLOS_SMALL_DATA_SIZE)
                && !IsDataTypeOrReduceTypeSpecial(opParam) && topoInfo->topoLevelNums >= TOPO_LEVEL_NUM_3) {
                selectAlgName = "DpuAllReduceSequenceNHRMesh";
                HCCL_INFO("[AllReduceAutoSelector] Using algo %s", selectAlgName.c_str());
                return SelectorStatus::MATCH;
            }
            return SelectDpuAllReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
        } else {
            return SelectDpuAllReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
        }
    }

    return SelectorStatus::NOT_MATCH;
}

SelectorStatus AllReduceAutoSelector::SelectInlineDpuAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    (void)configAlgMap;
    if (topoInfo->topoLevelNums <= 1) {
        return SelectorStatus::NOT_MATCH;
    }
    u64 dataSize = opParam.DataDes.count * DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    if (topoInfo->level0Topo == Level0Shape::CLOS
        && (topoInfo->userRankSize >= AR_DPU_CLOS_SMALL_RANK_SIZE || dataSize >= AR_DPU_CLOS_SMALL_DATA_SIZE)
        && !IsDataTypeOrReduceTypeSpecial(opParam) && topoInfo->topoLevelNums >= TOPO_LEVEL_NUM_3
        && CanUseDpuInlineReduce(opParam, topoInfo)) {
        selectAlgName = "DpuAllReduceSequenceNHRNHR";
        HCCL_INFO("[AllReduceAutoSelector] Using algo %s", selectAlgName.c_str());
        return SelectorStatus::MATCH;
    }
    return SelectDpuAllReduceSequenceAlgo(opParam, topoInfo, selectAlgName, true);
}

SelectorStatus AllReduceAutoSelector::SelectNdaAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    (void)configAlgMap;
    u64 dataSize = opParam.DataDes.count * DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    // dataSize 为单 rank 数据量, 除以 rankSize 后与固定门槛比较, 等价于 pipeline 切换门槛随 rankSize 线性放大
    u64 scaledDataSize;
    if (topoInfo->userRankSize == 0) {
        HCCL_WARNING("[AllReduceAutoSelector] the selector userRankSize not set");
        scaledDataSize = dataSize;
    } else {
        scaledDataSize = dataSize / topoInfo->userRankSize;
    }

    HCCL_INFO(
        "[AllReduceAutoSelector] SelectNdaAlgo topoLevelNums[%u], instSizeOne[%d], deviceNumPerModule[%u], "
        "level0Topo[%u], level0PcieMix[%d], dataSize[%llu], userRankSize[%u], scaledDataSize[%llu], "
        "pipelineMinDataSize[%llu]",
        topoInfo->topoLevelNums, static_cast<int>(HasLevel0InstSizeOne(topoInfo)), topoInfo->deviceNumPerModule,
        static_cast<u32>(topoInfo->level0Topo), topoInfo->level0PcieMix, dataSize, topoInfo->userRankSize,
        scaledDataSize, AR_NDA_PIPELINE_MIN_DATA_SIZE);
    if (topoInfo->level0PcieMix) {
        // NDA 算法均不支持 level0PcieMix，交由 NDR 路径
        HCCL_INFO("[AllReduceAutoSelector] SelectNdaAlgo not match: level0PcieMix topology is unsupported by NDA.");
        return SelectorStatus::NOT_MATCH;
    }
    if (topoInfo->topoLevelNums > 1) {
        // UBX机型，跨机非对称走sequence nda
        if (IsUbxAsymmetricTopology(topoInfo)) {
            selectAlgName = "DpuAllReduceSequenceMeshNHRNDA";
            HCCL_INFO("[AllReduceAutoSelector] Using algo DpuAllReduceSequenceMeshNHRNDA, branch[ubx-asymmetric]");
            return SelectorStatus::MATCH;
        }
        if ((topoInfo->deviceNumPerModule == 1) || HasLevel0InstSizeOne(topoInfo)
            || (topoInfo->level0Topo == Level0Shape::MESH_1D)) {
            selectAlgName = "DpuAllReduceSequenceMeshNHRNDA";
            HCCL_INFO(
                "[AllReduceAutoSelector] Using algo %s, branch[1dev-or-singleInst-or-mesh1d]", selectAlgName.c_str());
            return SelectorStatus::MATCH;
        } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
            if (CanUseNdaPipeline(topoInfo) && scaledDataSize > AR_NDA_PIPELINE_MIN_DATA_SIZE
                && !IsDataTypeOrReduceTypeSpecial(opParam)) {
                selectAlgName = "DpuAllReducePipeLineMeshNHRNHRNDA";
                HCCL_INFO("[AllReduceAutoSelector] Using algo %s, branch[clos-pipeline]", selectAlgName.c_str());
                return SelectorStatus::MATCH;
            } else if (IsDataTypeOrReduceTypeSpecial(opParam)) {
                selectAlgName = "DpuAllReduceSequenceMeshNHRNDA";
                HCCL_INFO("[AllReduceAutoSelector] Using algo %s, branch[special-dtype]", selectAlgName.c_str());
                return SelectorStatus::MATCH;
            } else {
                selectAlgName = "DpuAllReduceSequenceNHRNHRNDA";
                HCCL_INFO(
                    "[AllReduceAutoSelector] Using algo %s, branch[clos-pciemix-or-lte-%llu]", selectAlgName.c_str(),
                    AR_NDA_PIPELINE_MIN_DATA_SIZE);
                return SelectorStatus::MATCH;
            }
        } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
            // 两级 CLOS 缺少框间层级，NHR 落点依赖三级拓扑，统一回退 Mesh NDA。
            const bool useMeshNhrNda = topoInfo->topoLevelNums < TOPO_LEVEL_NUM_3
                                       || (topoInfo->userRankSize <= AR_NDA_NHR_MESH_MAX_RANK_SIZE
                                           && dataSize <= AR_NDA_NHR_MESH_MAX_DATA_SIZE)
                                       || IsDataTypeOrReduceTypeSpecial(opParam);
            selectAlgName = useMeshNhrNda ? "DpuAllReduceSequenceMeshNHRNDA" : "DpuAllReduceSequenceNHRMeshNDA";
            HCCL_INFO(
                "[AllReduceAutoSelector] Using algo %s, branch[level0-clos], userRankSize[%u], dataSize[%llu]",
                selectAlgName.c_str(), topoInfo->userRankSize, dataSize);
            return SelectorStatus::MATCH;
        } else {
            selectAlgName = "DpuAllReduceSequenceMeshNHRNDA";
            HCCL_INFO("[AllReduceAutoSelector] Using algo %s, branch[other-level0topo]", selectAlgName.c_str());
            return SelectorStatus::MATCH;
        }
    }

    return SelectorStatus::NOT_MATCH;
}

REGISTER_SELECTOR_BY_OPTYPE(HcclCMDType::HCCL_CMD_ALLREDUCE, 18, AllReduceAutoSelector);
} // namespace ops_hccl

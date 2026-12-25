/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "reduce_auto_selector.h"
#include "dpu_inline_reduce_selector.h"
#include <cstdlib>
#include <cstring>
#include <vector>
#include "op_common.h"
#include "selector_registry.h"
#include "hccl_aiv_utils.h"

namespace ops_hccl {
namespace {

    SelectorStatus SelectDpuReduceSequenceAlgo(
        const OpParam& opParam, const TopoInfoWithNetLayerDetails* topoInfo, std::string& selectAlgName,
        bool isInlineReduce)
    {
        if (!isInlineReduce) {
            selectAlgName = "DpuReduceSequenceMeshMesh";
            HCCL_INFO("[ReduceAutoSelector] Using algo %s", selectAlgName.c_str());
            return SelectorStatus::MATCH;
        }
        if (!CanUseDpuInlineReduce(opParam, topoInfo)) {
            HCCL_DEBUG("[ReduceAutoSelector] inline reduce not usable, sequence NHR not match.");
            return SelectorStatus::NOT_MATCH;
        }
        selectAlgName = "DpuReduceSequenceMeshNHR";
        HCCL_INFO("[ReduceAutoSelector] Using algo %s", selectAlgName.c_str());
        return SelectorStatus::MATCH;
    }

} // namespace

constexpr u64 REDUCE_AICPU_1D_MAX_DATA_SIZE = 8 * 1024 * 1024;
constexpr u64 REDUCE_CCU_TWOSHOT_1D_MAX_DATA_SIZE = 16 * 1024 * 1024;
constexpr u64 REDUCE_NHR_CCU_MAX_DATA_SIZE = 256 * 1024;
constexpr u64 REDUCE_NDA_PIPELINE_MIN_DATA_SIZE = 4 * 1024 * 1024;
constexpr int TOPO_LEVEL_3 = 3;
constexpr u64 OMNI_UBX_MS_DATA_SIZE = 64 * 1024 * 1024;
constexpr u64 OMNI2D_UBX_REDUCE_DATA_SIZE = 128 * 1024 * 1024;
constexpr u32 REDUCE_CCU_MAX_RANK_SIZE = 64;
// CLOS 单层组网下 Mesh/NHR 选路阈值，小数据量场景 Mesh 性能优于 NHR
constexpr u64 REDUCE_CCU_CLOS_MESH_SMALL_DATA_SIZE = 512 * 1024;
constexpr u32 UBX_REDUCE_CONCURRENT_DATA_SIZE = 2 * 1024 * 1024;
// 与 reduce_sole_executor.cc 注册保持一致：TwoShot算法归约段依赖CCU LocalReduce引擎，操作数上限为8
constexpr u32 REDUCE_TWOSHOT_MESH_MAX_RANK_SIZE = 8;

SelectorStatus ReduceAutoSelector::SelectCcuMsAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    HCCL_DEBUG("[ReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);
    (void)configAlgMap;
    if (topoInfo->topoLevelNums > 1) {
        HCCL_WARNING("[ReduceAutoSelector] layerNum > 1 is not supported yet for ccu_ms mode.");
        return SelectorStatus::NOT_MATCH;
    }

    // MS 模式不支持 int8
    CHK_PRT_RET(
        opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
        HCCL_WARNING(
            "[ReduceAutoSelector] dataType[%d] is not supported yet for ccu_ms mode.", opParam.DataDes.dataType),
        SelectorStatus::NOT_MATCH);

    // MS 模式不支持 PROD
    CHK_PRT_RET(
        opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD,
        HCCL_WARNING("[ReduceAutoSelector] ReduceOp[%d] is not supported yet for ccu_ms mode.", opParam.reduceType),
        SelectorStatus::NOT_MATCH);

    if (Is64BitDataType(opParam.DataDes.dataType)) {
        HCCL_WARNING("[ReduceAutoSelector] ccu_ms mode does not support INT64, UINT64, FP64.");
        return SelectorStatus::NOT_MATCH;
    }

    SelectorStatus ret = SelectMeshAlgoCcums(topoInfo, opParam, selectAlgName);
    if (ret == SelectorStatus::NOT_MATCH) {
        return ret;
    }
    HCCL_INFO("[ReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectMeshAlgoCcums(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
        if (topoInfo->is2DieFullMesh) {
            HCCL_WARNING("[ReduceAutoSelector] 2DieFullMesh is not supported yet for ccu_ms mode.");
            return SelectorStatus::NOT_MATCH;
        } else if (dataSize >= REDUCE_AICPU_1D_MAX_DATA_SIZE) {
            HCCL_INFO("[ReduceAutoSelector] Mesh1D dataSize[%llu] >= 8MB, fallback to aicpu.", dataSize);
            return SelectorStatus::NOT_MATCH;
        } else {
            selectAlgName = "CcuMSReduceSoleMesh";
        }
    } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
        if (IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)) {
            // MESH_1D 即可链接所有卡， 使用 MESH_1D 算法
            if (dataSize >= REDUCE_AICPU_1D_MAX_DATA_SIZE) {
                HCCL_INFO("[ReduceAutoSelector] Mesh1D dataSize[%llu] >= 8MB, fallback to aicpu.", dataSize);
                return SelectorStatus::NOT_MATCH;
            } else {
                selectAlgName = "CcuMSReduceSoleMesh";
            }
        } else { // MS 不支持
            if (dataSize < OMNI_UBX_MS_DATA_SIZE) {
                HCCL_INFO(
                    "[ReduceAutoSelector] MESH_1D_CLOS dataSize[%llu] < OMNI_UBX_MS_DATA_SIZE[%llu], ccu_ms mode "
                    "not matched, fallback.",
                    dataSize, OMNI_UBX_MS_DATA_SIZE);
                return SelectorStatus::NOT_MATCH;
            } else {
                selectAlgName = "CcuMSReducePipeLineMeshNHR";
                HCCL_INFO("[ReduceAutoSelector] selectAlgName is CcuMSReducePipeLineMeshNHR");
            }
        }
    } else {
        HCCL_WARNING("[ReduceAutoSelector] level0Topo[%d] is not supported yet for ccu_ms mode.", topoInfo->level0Topo);
        return SelectorStatus::NOT_MATCH;
    }
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectCcuScheduleAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    HCCL_DEBUG("[ReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);
    if (topoInfo->level2UbRtp) {
        HCCL_INFO(
            "[ReduceAutoSelector][%s] ccu schedule is not supported with level2UbRtp, reset to default.", __func__);
        return SelectorStatus::NOT_MATCH;
    }
    if (topoInfo->topoLevelNums >= TOPO_LEVEL_NUM_3) {
        HCCL_INFO(
            "[ReduceAutoSelector][%s] ccu schedule is not supported when topoLevelNums >= 3(levelNum[%u]), reset to "
            "default.",
            __func__, topoInfo->topoLevelNums);
        return SelectorStatus::NOT_MATCH;
    }
    (void)configAlgMap;
    // ccu 模式不支持 PROD
    CHK_PRT_RET(
        opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD,
        HCCL_WARNING(
            "[ReduceAutoSelector] ReduceOp[%d] is not supported yet for ccu schedule mode.", opParam.reduceType),
        SelectorStatus::NOT_MATCH);
    if (Is64BitDataType(opParam.DataDes.dataType)) {
        HCCL_WARNING("[ReduceAutoSelector] ccu_schedule mode does not support INT64, UINT64, FP64.");
        return SelectorStatus::NOT_MATCH;
    }
    constexpr u64 CCU_SCHEDULE_2LEVEL_LESS_64P_MAX_SIZE = 64ULL * 1024 * 1024;
    constexpr u64 CCU_SCHEDULE_2LEVEL_MAX_PER_RANK_DATA_SIZE = 1ULL * 1024 * 1024;
    u64 ccuSize = REDUCE_CCU_MAX_RANK_SIZE;
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;

    if (topoInfo->topoLevelNums > 1) {
        if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
            if (topoInfo->userRankSize < ccuSize && dataSize > CCU_SCHEDULE_2LEVEL_LESS_64P_MAX_SIZE) {
                HCCL_INFO("[ReduceAutoSelector] 2 level topo less than 64P, which dataSize exceeds limit, fallback to "
                          "aicpu.");
                return SelectorStatus::NOT_MATCH;
            }
            if (topoInfo->userRankSize == 0
                || (dataSize / topoInfo->userRankSize > CCU_SCHEDULE_2LEVEL_MAX_PER_RANK_DATA_SIZE
                    && topoInfo->userRankSize >= ccuSize)) {
                HCCL_INFO(
                    "[ReduceAutoSelector] 2 level topo perRankDataSize[%llu] exceeds limit, fallback to aicpu.",
                    topoInfo->userRankSize == 0 ? dataSize : dataSize / topoInfo->userRankSize);
                return SelectorStatus::NOT_MATCH;
            }
            if (topoInfo->Level1Nhr) {
                selectAlgName = "CcuSchedReduceSoleNHR";
                HCCL_INFO("[ReduceAutoSelector] Level1Nhr=true, select [%s]", selectAlgName.c_str());
            } else if (topoInfo->netLayerDetails.localNetInsSizeOfLayer.at(0) == 1) {
                // 每框出 1 卡
                selectAlgName = "CcuSchedReduceSoleNHR";
            } else if (topoInfo->is2DieFullMesh) {
                HCCL_WARNING("[ReduceAutoSelector] 2DieFullMesh is not supported yet for schedule mode.");
                return SelectorStatus::NOT_MATCH;
            } else {
                CHK_PRT_RET(
                    opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
                    HCCL_DEBUG(
                        "[ReduceAutoSelector] dataType[%d] is not supported yet"
                        " for ccu schedule mode with ms reduce. levelNum[%u]",
                        opParam.DataDes.dataType, topoInfo->topoLevelNums),
                    SelectorStatus::NOT_MATCH);
                u64 perRankSize = (topoInfo->userRankSize > 0) ? (dataSize / topoInfo->userRankSize) : dataSize;
                if (perRankSize <= REDUCE_NHR_CCU_MAX_DATA_SIZE) {
                    selectAlgName = "CcuSchedReduceSoleNHR";
                } else {
                    selectAlgName = "CcuSchedReduceParallelMeshNHR";
                }
            }
        } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
            if (topoInfo->level0PcieMix) { // PCIE-SW定制机型，Mesh无法链接全卡时，需要跨pcie链路，不支持ccu模式
                HCCL_WARNING("[ReduceAutoSelector] pcie mixed topo is not supported yet for ccu schedule mode.");
                return SelectorStatus::NOT_MATCH;
            }
            selectAlgName = "CcuSchedReduceSoleNHR";
        } else {
            HCCL_WARNING(
                "[ReduceAutoSelector][SelectCcuScheduleAlgo] layer0Shape[%d] is not supported yet for ccu schedule "
                "mode.",
                topoInfo->level0Topo);
            return SelectorStatus::NOT_MATCH;
        }
    } else {
        return SelectMeshAlgoCcuSchedule(topoInfo, opParam, selectAlgName);
    }
    HCCL_INFO("[ReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectMeshAlgoCcuSchedule(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    u64 smallRankSize = 8;
    if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
        if (topoInfo->is2DieFullMesh) {
            HCCL_WARNING("[ReduceAutoSelector] 2DieFullMesh is not supported yet for ccu schedule mode.");
            return SelectorStatus::NOT_MATCH;
        } else if (topoInfo->userRankSize < smallRankSize && dataSize >= REDUCE_AICPU_1D_MAX_DATA_SIZE) {
            HCCL_INFO("[ReduceAutoSelector] Mesh1D smallranksize, dataSize[%llu] >= 8MB, fallback to aicpu.", dataSize);
            return SelectorStatus::NOT_MATCH;
        } else if (dataSize > REDUCE_CCU_TWOSHOT_1D_MAX_DATA_SIZE) {
            HCCL_INFO("[ReduceAutoSelector] Mesh1D dataSize[%llu] > 16MB, fallback to aicpu.", dataSize);
            return SelectorStatus::NOT_MATCH;
        } else if (topoInfo->userRankSize > REDUCE_TWOSHOT_MESH_MAX_RANK_SIZE) {
            HCCL_INFO(
                "[ReduceAutoSelector] TwoShot algo relies on CCU LocalReduce with max 8 operands, "
                "userRankSize[%u] exceeds limit, fallback to aicpu.",
                topoInfo->userRankSize);
            return SelectorStatus::NOT_MATCH;
        } else {
            CHK_PRT_RET(
                opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
                HCCL_WARNING(
                    "[ReduceAutoSelector] dataType[%d] is not supported yet for ccu schedule mode.",
                    opParam.DataDes.dataType),
                SelectorStatus::NOT_MATCH);
            selectAlgName = "CcuSchedReduceSoleMeshTwoShot";
        }
    } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
        if (IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)) {
            // MESH_1D 即可链接所有卡， 使用 MESH_1D 算法
            if (dataSize >= REDUCE_AICPU_1D_MAX_DATA_SIZE) {
                HCCL_INFO("[ReduceAutoSelector] Mesh1D dataSize[%llu] >= 8MB, fallback to aicpu.", dataSize);
                return SelectorStatus::NOT_MATCH;
            } else {
                // INT8+SUM 会挂死（Issue #1030），回退 AICPU；MAX/MIN 无升格可正常执行
                CHK_PRT_RET(
                    opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8
                        && opParam.reduceType == HcclReduceOp::HCCL_REDUCE_SUM,
                    HCCL_WARNING(
                        "[ReduceAutoSelector] dataType[%d] with reduce op[%d] is not supported by ccu mesh kernel, "
                        "fallback to aicpu.",
                        opParam.DataDes.dataType, opParam.reduceType),
                    SelectorStatus::NOT_MATCH);
                selectAlgName = "CcuSchedReduceSoleMesh";
            }
        } else if (topoInfo->level0PcieMix) {
            HCCL_WARNING("[ReduceAutoSelector] pcie mixed topo is not supported yet for ccu schedule mode.");
            return SelectorStatus::NOT_MATCH;
        } else {
            CHK_PRT_RET(
                opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_INT8,
                HCCL_DEBUG(
                    "[ReduceAutoSelector] dataType[%d] is not supported yet "
                    "for ccu schedule mode with ms reduce. levelNum[%u]",
                    opParam.DataDes.dataType, topoInfo->topoLevelNums),
                SelectorStatus::NOT_MATCH);
            if (dataSize < OMNI2D_UBX_REDUCE_DATA_SIZE) {
                selectAlgName = "CcuSchedReduceParallelMeshNHRMultiJetty";
            } else {
                selectAlgName = "CcuSchedReducePipeLineMeshNHR";
            }
        }
    } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
        if (topoInfo->level0PcieMix) { // PCIE-SW定制机型，Mesh无法链接全卡时，需要跨pcie链路，不支持ccu模式
            HCCL_WARNING("[ReduceAutoSelector][SelectMeshAlgoCcuSchedule] pcie mixed topo is not supported yet for ccu "
                         "schedule mode.");
            return SelectorStatus::NOT_MATCH;
        }
        // mesh 算法不支持 int8、大 rank 场景，且 CLOS 建链要求拓扑中只有一个 die 的 channel，命中限制时回退 NHR
        if (dataSize < REDUCE_CCU_CLOS_MESH_SMALL_DATA_SIZE && IsLevel0SingleClosInst(topoInfo)
            && opParam.DataDes.dataType != HcclDataType::HCCL_DATA_TYPE_INT8
            && topoInfo->userRankSize <= smallRankSize) {
            selectAlgName = "CcuSchedReduceSoleMesh";
        } else {
            selectAlgName = "CcuSchedReduceSoleNHR";
        }
    } else {
        HCCL_WARNING(
            "[ReduceAutoSelector][SelectMeshAlgoCcuSchedule] level0Topo[%d] is not supported yet for ccu schedule "
            "mode.",
            topoInfo->level0Topo);
        return SelectorStatus::NOT_MATCH;
    }
    HCCL_INFO("[ReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectAicpuAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    HCCL_DEBUG("[ReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);
    (void)configAlgMap;
    if (topoInfo->topoLevelNums > 1) {
        if (IsDataTypeOrReduceTypeSpecial(opParam)) {
            if (topoInfo->topoLevelNums == TOPO_LEVEL_NUM_2
                || (topoInfo->topoLevelNums == TOPO_LEVEL_3
                    && IsReduceSequenceNhrAicpuReduceNhrTopoSupported(topoInfo))) {
                selectAlgName = "AicpuReduceSequenceNHRAicpuReduceNHR";
            } else {
                selectAlgName = "AicpuReduceSoleNHRAicpuReduce";
            }
        } else if (
            topoInfo->netLayerDetails.localNetInsSizeOfLayer.at(0) == 1 || topoInfo->level0Topo == Level0Shape::CLOS) {
            selectAlgName = "AicpuReduceSoleNHR";
        } else if (topoInfo->topoLevelNums == TOPO_LEVEL_3 && topoInfo->topLevelUboe) {
            bool level0AndLevel1Symetric = topoInfo->level0Symmetric && topoInfo->level1Symmetric;
            if (!level0AndLevel1Symetric || topoInfo->netLayerDetails.localNetInsSizeOfLayer[1] == 1) {
                selectAlgName = "AicpuReduceSoleNHRAicpuReduce";
            } else {
                selectAlgName = "AicpuReduceParallelNHRNHR";
            }
        } else if (topoInfo->topoLevelNums == TOPO_LEVEL_3 && topoInfo->level0Topo == Level0Shape::MESH_1D) {
            bool level0AndLevel1Symetric = topoInfo->level0Symmetric && topoInfo->level1Symmetric;
            if (level0AndLevel1Symetric) {
                selectAlgName = "AicpuReduceSequenceMeshConcurNHRNHR";
            } else {
                selectAlgName = "AicpuReduceSoleNHR";
            }
        } else if (topoInfo->Level1Nhr) {
            selectAlgName = "AicpuReduceSoleNHR";
        } else if (topoInfo->deviceNumPerModule > 1 && topoInfo->level0Topo == Level0Shape::MESH_1D) {
            selectAlgName = "AicpuReduceParallelMeshNHR";
        } else {
            return SelectorStatus::NOT_MATCH;
        }
    } else {
        return SelectMeshAlgoAicpu(topoInfo, opParam, selectAlgName);
    }
    HCCL_INFO("[ReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectMeshAlgoAicpu(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    HCCL_DEBUG("SelectMeshAlgoAicpu %u", topoInfo->level0Topo);
    if (topoInfo->level0Topo == Level0Shape::MESH_1D) {
        if (dataSize >= REDUCE_AICPU_1D_MAX_DATA_SIZE) {
            selectAlgName = "AicpuReduceSoleMeshTwoShot";
        } else {
            selectAlgName = "AicpuReduceSoleMesh";
        }
    } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
        if (topoInfo->level0PcieMix) {
            if (IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)) {
                if (dataSize >= REDUCE_AICPU_1D_MAX_DATA_SIZE) {
                    selectAlgName = "AicpuReduceSoleMeshTwoShot";
                } else {
                    selectAlgName = "AicpuReduceSoleMesh";
                }
            } else if (IsDataTypeOrReduceTypeSpecial(opParam)) {
                // 64位类型/PROD改走分层算法，归约在AICPU上做，规避SDMA对fp64/uint64的限制
                selectAlgName = "AicpuReduceSequenceMeshNHRAicpuReduce";
            } else {
                selectAlgName = "AicpuReduceParallelMeshNHR";
            }
        } else if (IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)) {
            // MESH_1D 即可链接所有卡， 使用 MESH_1D 算法
            if (IsDataTypeOrReduceTypeSpecial(opParam)) {
                selectAlgName = "AicpuReduceSoleMesh";
            } else if (dataSize >= UBX_REDUCE_CONCURRENT_DATA_SIZE) {
                selectAlgName = "AicpuReduceConcurMeshNHR";
            } else {
                selectAlgName = "AicpuReduceSoleMesh";
            }
        } else {
            if (IsDataTypeOrReduceTypeSpecial(opParam)) {
                selectAlgName = "AicpuReduceSoleNHRAicpuReduce";
            } else {
                if (IsLargeData(dataSize)) {
                    selectAlgName = "AicpuReduceParallelMeshNHRMultiJetty";
                } else {
                    selectAlgName = "AicpuReduceSoleNHR";
                }
            }
        }
    } else if (topoInfo->level0Topo == Level0Shape::CLOS) {
        if (IsDataTypeOrReduceTypeSpecial(opParam)) {
            selectAlgName = "AicpuReduceSoleNHRAicpuReduce";
        } else {
            selectAlgName = "AicpuReduceSoleNHR";
        }
    } else {
        HCCL_WARNING("[ReduceAutoSelector] level0Shape[%d] is not supported yet.", topoInfo->level0Topo);
        return SelectorStatus::NOT_MATCH;
    }
    HCCL_INFO("[ReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectAivAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    HCCL_DEBUG("[ReduceAutoSelector][%s] start, topoInfo levelNum[%u]", __func__, topoInfo->topoLevelNums);
    (void)configAlgMap;

    if (topoInfo->level2UbRtp) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG, "[ReduceAutoSelector][%s] aiv is not supported with level2UbRtp, reset to default.",
            __func__);
        return SelectorStatus::NOT_MATCH;
    }

    if (topoInfo->topoLevelNums >= TOPO_LEVEL_NUM_3) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG,
            "[ReduceAutoSelector][%s] aiv is not supported when topoLevelNums >= 3(levelNum[%u]), reset to default.",
            __func__, topoInfo->topoLevelNums);
        return SelectorStatus::NOT_MATCH;
    }

    // aiv 模式不支持 PROD
    CHK_PRT_RET(
        opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD,
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_WARNING, "[ReduceAutoSelector] ReduceOp[%d] is not supported yet for aiv mode.",
            opParam.reduceType),
        SelectorStatus::NOT_MATCH);

    if (opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_UINT64
        || opParam.DataDes.dataType == HcclDataType::HCCL_DATA_TYPE_FP64) {
        HCCL_AIV_NOT_MATCH_LOG(opParam, HCCL_WARNING, "[ReduceAutoSelector] aiv mode does not support UINT64, FP64.");
        return SelectorStatus::NOT_MATCH;
    }

    if (topoInfo->userRankSize > MAX_RANK_SIZE) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG, "[ReduceAutoSelector][%s] rankSize[%u] larger than [%u]", __func__,
            topoInfo->userRankSize, MAX_RANK_SIZE);
        return SelectorStatus::NOT_MATCH;
    }

    void* cclBufferAddr;
    uint64_t cclBufferSize;
    CHK_PRT_RET(
        HcclGetHcclBuffer(opParam.hcclComm, &cclBufferAddr, &cclBufferSize) != HCCL_SUCCESS,
        HCCL_AIV_NOT_MATCH_LOG(opParam, HCCL_WARNING, "[ReduceAutoSelector] HcclGetHcclBuffer failed."),
        SelectorStatus::NOT_MATCH);
    u64 perDataSize = DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    u64 dataSize = opParam.DataDes.count * perDataSize;
    if (opParam.opExecuteConfig != OpExecuteConfig::AIV_ONLY
        && dataSize >= AIV_MAX_PER_RANK_DATA_SIZE * topoInfo->userRankSize) {
        HCCL_DEBUG(
            "[ReduceAutoSelector][%s] dataSize[%llu] larger than AIV_MAX_PER_RANK_DATA_SIZE[%llu] * rankSize[%u]",
            __func__, dataSize, AIV_MAX_PER_RANK_DATA_SIZE, topoInfo->userRankSize);
        return SelectorStatus::NOT_MATCH;
    }
    if (dataSize > cclBufferSize * AIV_MAX_CCL_LOOP_NUM) {
        HCCL_AIV_NOT_MATCH_LOG(
            opParam, HCCL_DEBUG,
            "[ReduceAutoSelector][%s] dataSize[%llu] too large for cclBufferSize[%llu], maxSupportSize[%llu]", __func__,
            dataSize, cclBufferSize, cclBufferSize * AIV_MAX_CCL_LOOP_NUM);
        return SelectorStatus::NOT_MATCH;
    }

    selectAlgName = "AivReduceSoleMesh";

    HCCL_INFO("[ReduceAutoSelector][%s] Algo match [%s]", __func__, selectAlgName.c_str());
    return SelectorStatus::MATCH;
}

SelectorStatus ReduceAutoSelector::SelectNdrAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    std::vector<HcclAlgoType> algos
        = std::vector<HcclAlgoType>(HCCL_ALGO_LEVEL_NUM, HcclAlgoType::HCCL_ALGO_TYPE_DEFAULT);
    auto it = configAlgMap.find(opParam.opType);
    if ((it != configAlgMap.end()) && (it->second.size() > 1)) {
        algos = it->second;
    }
    HCCL_INFO(
        "[ReduceAutoSelector] hccl algo op config: config opType:%d, level0:%u, level1:%u, level2:%u, level3:%u",
        opParam.opType, algos[0], algos[1], algos[2], algos[3]);

    if (topoInfo->topoLevelNums > 1) {
        if ((topoInfo->deviceNumPerModule == 1) || (topoInfo->level0Topo == Level0Shape::MESH_1D)) {
            return SelectDpuReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
        } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
            if (topoInfo->level0PcieMix) {
                return SelectDpuReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
            } else {
                if (!IsLayerAllConnetedWithTopo(topoInfo, 0, CommTopo::COMM_TOPO_1DMESH)
                    && !IsDataTypeOrReduceTypeSpecial(opParam)) {
                    selectAlgName = "DpuReducePipeLineMeshNHRNHR";
                    HCCL_INFO("selectAlgName is DpuReducePipeLineMeshNHRNHR");
                    return SelectorStatus::MATCH;
                } else {
                    return SelectDpuReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
                }
            }
        } else {
            return SelectDpuReduceSequenceAlgo(opParam, topoInfo, selectAlgName, false);
        }
    }
    return SelectorStatus::NOT_MATCH;
}

SelectorStatus ReduceAutoSelector::SelectInlineDpuAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    (void)configAlgMap;
    if (topoInfo->topoLevelNums <= 1) {
        return SelectorStatus::NOT_MATCH;
    }
    return SelectDpuReduceSequenceAlgo(opParam, topoInfo, selectAlgName, true);
}

SelectorStatus ReduceAutoSelector::SelectNdaAlgo(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
    const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const
{
    CHK_PRT_RET(
        topoInfo == nullptr, HCCL_ERROR("[Algo][ReduceAutoSelector] topoInfo is nullptr"), SelectorStatus::NOT_MATCH);
    std::vector<HcclAlgoType> algos
        = std::vector<HcclAlgoType>(HCCL_ALGO_LEVEL_NUM, HcclAlgoType::HCCL_ALGO_TYPE_DEFAULT);
    auto it = configAlgMap.find(opParam.opType);
    if ((it != configAlgMap.end()) && (it->second.size() > 1)) {
        algos = it->second;
    }
    HCCL_INFO(
        "[ReduceNda] hccl algo op config: config opType:%d, level0:%u, level1:%u, level2:%u, level3:%u", opParam.opType,
        algos[0], algos[1], algos[2], algos[3]);
    const u64 dataSize = opParam.DataDes.count * DATATYPE_SIZE_TABLE[opParam.DataDes.dataType];
    // dataSize 为单 rank 数据量, 除以 rankSize 后与固定门槛比较, 等价于 pipeline 切换门槛随 rankSize 线性放大
    u64 scaledDataSize;
    if (topoInfo->userRankSize == 0) {
        // userRankSize 未设置时无法缩放, 退化为 dataSize 直接与门槛比较, 即固定 4MB
        HCCL_WARNING("[ReduceAutoSelector] the selector userRankSize not set");
        scaledDataSize = dataSize;
    } else {
        scaledDataSize = dataSize / topoInfo->userRankSize;
    }
    // DpuReduceSequenceMeshNHR -> DpuReduceSequenceMeshNHRNDA(Intra/Inter四级流水),
    // DpuReducePipeLineMeshNHRNHR -> DpuReducePipeLineMeshNHRNHRNDA(三级流水)
    // pipeline 不支持 64bit 数据类型与 PROD 归约, 与 SelectNdrAlgo 一致回退到 NDA 序列算法。
    if (topoInfo->topoLevelNums > 1) {
        // UBX机型，跨机非对称走sequence nda
        if (IsUbxAsymmetricTopology(topoInfo)) {
            selectAlgName = "DpuReduceSequenceMeshNHRNDA";
            HCCL_INFO("[ReduceNda] selectAlgName is DpuReduceSequenceMeshNHRNDA, branch[ubx-asymmetric]");
            return SelectorStatus::MATCH;
        }
        if ((topoInfo->deviceNumPerModule == 1) || (topoInfo->level0Topo == Level0Shape::MESH_1D)) {
            selectAlgName = "DpuReduceSequenceMeshNHRNDA";
            HCCL_INFO("[ReduceNda] selectAlgName is DpuReduceSequenceMeshNHRNDA");
            return SelectorStatus::MATCH;
        } else if (topoInfo->level0Topo == Level0Shape::MESH_1D_CLOS) {
            if (CanUseNdaPipeline(topoInfo) && scaledDataSize > REDUCE_NDA_PIPELINE_MIN_DATA_SIZE
                && !IsDataTypeOrReduceTypeSpecial(opParam)) {
                selectAlgName = "DpuReducePipeLineMeshNHRNHRNDA";
                HCCL_INFO(
                    "[ReduceNda] selectAlgName is %s, dataSize[%llu], userRankSize[%u], scaledDataSize[%llu]",
                    selectAlgName.c_str(), dataSize, topoInfo->userRankSize, scaledDataSize);
                return SelectorStatus::MATCH;
            } else {
                selectAlgName = "DpuReduceSequenceMeshNHRNDA";
                HCCL_INFO("[ReduceNda] selectAlgName is DpuReduceSequenceMeshNHRNDA");
                return SelectorStatus::MATCH;
            }
        } else {
            selectAlgName = "DpuReduceSequenceMeshNHRNDA";
            HCCL_INFO("[ReduceNda] selectAlgName is DpuReduceSequenceMeshNHRNDA");
            return SelectorStatus::MATCH;
        }
    }
    return SelectorStatus::NOT_MATCH;
}

REGISTER_SELECTOR_BY_OPTYPE(HcclCMDType::HCCL_CMD_REDUCE, 18, ReduceAutoSelector);
} // namespace ops_hccl

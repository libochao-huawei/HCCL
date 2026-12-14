/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "alg_attrs_registry.h"
#include "ins_temp_all_gather_nhr_dual.h"
#include "nhr_dual_config.h"
#include "topo_match_two_level.h"

#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
namespace ops_hccl_experimental {
using namespace ops_hccl;

namespace {
    bool IsNHRDualTopology(const TopoInfoWithNetLayerDetails* topoInfo)
    {
        if (!IsNHRDualEnabled() || topoInfo == nullptr
            || !InsTempAllGatherNHRDual::IsSupportedServerCount(topoInfo->serverNum)
            || !InsTempAllGatherNHRDual::IsSingleSuperPod(*topoInfo)) {
            return false;
        }
        AlgAttrs attrs;
        attrs.engine = OpExecuteConfig::AICPU_TS;
        attrs.algoTypes = {AlgoType::MESH_CONCUR, AlgoType::NHR};
        TopoInfoWithNetLayerDetails topo = *topoInfo;
        AlgHierarchyInfoForAllLevel hierarchy;
        TopoMatchTwoLevel matcher;
        if (matcher.MatchTopo(&topo, hierarchy, attrs) != HCCL_SUCCESS) {
            return false;
        }
        const u32 ranksPerServer = hierarchy.infos[0][0].size();
        // A GCD-flattened asymmetric layout may place multiple members of one server in the outer group.
        if (static_cast<u64>(topoInfo->serverNum) * ranksPerServer != topoInfo->userRankSize) {
            return false;
        }
        // NHR_DUAL addresses data using consecutive ranks within each server.
        const u32 nodeBase = topoInfo->userRank / ranksPerServer * ranksPerServer;
        for (u32 i = 0; i < ranksPerServer; ++i) {
            if (hierarchy.infos[0][0][i] != nodeBase + i) {
                return false;
            }
        }
        return true;
    }

    bool IsNHRDualDataSize(const OpParam& opParam, const TopoInfoWithNetLayerDetails* topo)
    {
        constexpr u64 MIN_OUTPUT_BYTES_PER_SERVER = 8ULL * 1024 * 1024;
        const u64 outputBytesPerElement
            = static_cast<u64>(DATATYPE_SIZE_TABLE[opParam.DataDes.dataType]) * topo->userRankSize;
        // Compare counts to avoid overflow when calculating the AllGather output size.
        return opParam.DataDes.count > MIN_OUTPUT_BYTES_PER_SERVER * topo->serverNum / outputBytesPerElement;
    }
} // namespace

// Register explicit attributes: the experimental name is not a public HCCL_ALGO token.
static const bool NHR_DUAL_SEQUENCE_ATTRS_REGISTERED = [] {
    AlgAttrs attrs;
    attrs.name = "AicpuAllGatherSequenceMeshConcurNHRDual";
    attrs.engine = OpExecuteConfig::AICPU_TS;
    attrs.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    attrs.algoTypes = {AlgoType::MESH_CONCUR, AlgoType::NHR};
    attrs.topo.maxTopoLevelNum = TOPO_LEVEL_NUM_2;
    attrs.topo.minTopoLevelNum = TOPO_LEVEL_NUM_2;
    attrs.topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D;
    attrs.topo.supportDevTypes = {HcclDevType::DEV_TYPE_950};
    attrs.topo.topoPrecondCheck = IsNHRDualTopology;
    attrs.op.opCustomCheck = IsNHRDualDataSize;
    attrs.op.opPriorityCheck = attrs.op.opCustomCheck;
    AlgAttrsRegistry::Instance().Register(attrs);
    return true;
}();

// Register explicit attributes: the experimental name is not a public HCCL_ALGO token.
static const bool NHR_DUAL_SOLE_ATTRS_REGISTERED = [] {
    AlgAttrs attrs;
    attrs.name = "AicpuAllGatherSoleNHRDual";
    attrs.engine = OpExecuteConfig::AICPU_TS;
    attrs.opType = HcclCMDType::HCCL_CMD_ALLGATHER;
    attrs.algoTypes = {AlgoType::NHR};
    attrs.topo.isSupportLevel1Nhr = true;
    attrs.topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_CLOS | LEVEL0_TOPO_MESH_1D_CLOS;
    attrs.topo.supportDevTypes = {HcclDevType::DEV_TYPE_950};
    attrs.topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* t) -> bool {
        return IsNHRDualEnabled() && t != nullptr && InsTempAllGatherNHRDual::IsSupportedServerCount(t->serverNum)
               && InsTempAllGatherNHRDual::IsSingleSuperPod(*t) && t->userRankSize == t->serverNum;
    };
    // Keep the enabled experiment through the native one-rank-per-server topology priority filter.
    attrs.topo.topoPriorityCheck = [](const TopoInfoWithNetLayerDetails*) -> bool {
        return true;
    };
    attrs.op.opCustomCheck = IsNHRDualDataSize;
    attrs.op.opPriorityCheck = attrs.op.opCustomCheck;
    AlgAttrsRegistry::Instance().Register(attrs);
    return true;
}();

} // namespace ops_hccl_experimental
#endif

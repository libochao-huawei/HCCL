/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "adapter.h"
#include "layout.h"
#include <algorithm>
#include <type_traits>

namespace mc2_legacy {
struct Route {
    HcclCMDType cmd;
    const char* name;
    size_t levels;
};

inline constexpr Route ONE_SHOT{HCCL_CMD_ALLREDUCE, "AicpuAllReduceSoleMeshOneShot", 1};
inline constexpr Route TWO_SHOT{HCCL_CMD_ALLREDUCE, "AicpuAllReduceSoleMeshTwoShot", 1};
inline constexpr Route NHR{HCCL_CMD_ALLREDUCE, "AicpuAllReduceSoleNHR", 1};
inline constexpr Route CPU_NHR{HCCL_CMD_ALLREDUCE, "AicpuAllReduceSoleNHRAicpuReduce", 1};
inline constexpr Route PARALLEL{HCCL_CMD_ALLREDUCE, "AicpuAllReduceParallelMeshNHR", 2};
inline constexpr Route SEQUENCE{HCCL_CMD_ALLREDUCE, "AicpuAllReduceSequenceMeshConcurNHR", 2};
inline constexpr Route SEQUENCE_THREE{HCCL_CMD_ALLREDUCE, "AicpuAllReduceSequenceMeshConcurNHRNHR", 3};
inline constexpr Route PIPELINE{HCCL_CMD_ALLREDUCE, "AicpuAllReducePipeLineMeshNHR", 2};
inline constexpr Route PIPELINE_THREE{HCCL_CMD_ALLREDUCE, "AicpuAllReducePipeLineMeshNHRNHR", 3};
inline constexpr Route EXCHANGE{HCCL_CMD_ALLTOALL, "AicpuAllToAllSoleMesh", 1};
inline constexpr Route VARIABLE{HCCL_CMD_ALLTOALLV, "AicpuAllToAllVSoleMesh", 1};
inline constexpr Route UBX_EXCHANGE{HCCL_CMD_ALLTOALL, "AicpuAllToAllSoleMeshMultiJetty", 1};
inline constexpr Route UBX_VARIABLE{HCCL_CMD_ALLTOALLV, "AicpuAllToAllVSoleMeshMultiJetty", 1};
inline constexpr Route PAIRWISE{HCCL_CMD_ALLTOALLV, "AicpuAllToAllVSolePairwise", 1};

// Both factories must accept exactly the names the Host can send.
inline const Route* FindRoute(Abi abi, int cmd, const std::string& name)
{
    if (abi == Abi::UNKNOWN || (abi != Abi::V910 && cmd == HCCL_CMD_ALLTOALL)) {
        return nullptr;
    }
    for (auto route :
         {&ONE_SHOT, &TWO_SHOT, &NHR, &CPU_NHR, &PARALLEL, &SEQUENCE, &SEQUENCE_THREE, &PIPELINE, &PIPELINE_THREE,
          &EXCHANGE, &VARIABLE, &UBX_EXCHANGE, &UBX_VARIABLE, &PAIRWISE}) {
        if (cmd == route->cmd && name == route->name) {
            if (abi == Abi::V910 && (route == &PAIRWISE || route == &PIPELINE || route == &PIPELINE_THREE)) {
                return nullptr;
            }
            return route;
        }
    }
    return nullptr;
}

#ifdef HOST_COMPILE
inline bool HasSymmetricLowerLevels(const Topo910& topo)
{
    // Layer IDs need not be contiguous. The instance lists cover the entire communicator.
    const auto& net = topo.netLayerDetails;
    for (size_t i = 0; i < 2; ++i) {
        if (i >= net.netLayers.size() || net.netLayers[i] >= net.instSizeListOfLayer.size()) {
            return false;
        }
        const auto& sizes = net.instSizeListOfLayer[net.netLayers[i]];
        if (sizes.empty() || sizes.front() == 0 || sizes.size() * sizes.front() != topo.base.userRankSize
            || !std::all_of(sizes.begin(), sizes.end(), [&](u32 size) {
                   return size == sizes.front();
               })) {
            return false;
        }
    }
    return true;
}

inline bool HasSymmetricLowerLevels(const Topo920& topo) { return topo.level0Symmetric && topo.level1Symmetric; }

template <class T>
inline bool SupportsSoleMesh(const T& topo)
{
    if (topo.topoInstDetailsOfLayer.empty()) {
        return false;
    }
    const auto& counts = topo.topoInstDetailsOfLayer.front().rankNumForTopoType;
    const auto mesh = counts.find(COMM_TOPO_1DMESH);
    if (mesh == counts.end() || mesh->second.empty()) {
        return false;
    }
    const auto ranks = topo.base.userRankSize;
    if (topo.level0PcieMix) {
        return std::find(mesh->second.begin(), mesh->second.end(), ranks) != mesh->second.end();
    }
    const auto clos = counts.find(COMM_TOPO_CLOS);
    return ranks <= 4 && clos != counts.end() && !clos->second.empty() && clos->second.front() == ranks
           && mesh->second.front() == ranks;
}

// 9.1 only supplies the communicator at CalcHierarchy. Use rank-independent
// selection here and validate the physical mapping once the graph is available.
template <class T>
inline const Route* SelectReduction(const Reduction& data, HcclReduceOp op, const T& topo)
{
    constexpr u64 MIB = 1024ULL * 1024;
    const auto type = static_cast<u32>(data.dataType);
    if (type >= HCCL_DATA_TYPE_RESERVED || DATATYPE_SIZE_TABLE[type] == 0) {
        return nullptr;
    }
    if (op == HCCL_REDUCE_PROD || type == HCCL_DATA_TYPE_INT64 || type == HCCL_DATA_TYPE_UINT64
        || type == HCCL_DATA_TYPE_FP64) {
        return &CPU_NHR;
    }
    const auto width = DATATYPE_SIZE_TABLE[type];
    const bool mesh = topo.level0Topo == Level0Shape::MESH_1D;
    if (topo.topoLevelNums == 1) {
        if (topo.level0Topo == Level0Shape::CLOS) {
            return &NHR;
        }
        if (topo.level0Topo == Level0Shape::MESH_1D_CLOS && !SupportsSoleMesh(topo)) {
            // SoleNHR does not support mixed PCIe links.
            return topo.level0PcieMix ? nullptr : &NHR;
        }
        return data.count > 8 * MIB / width ? &TWO_SHOT : &ONE_SHOT;
    }
    if constexpr (std::is_same_v<T, Topo920>) {
        if (topo.topLevelUboe && topo.level0Symmetric && topo.level1Symmetric && topo.base.deviceNumPerModule == 8) {
            if (topo.topoLevelNums == 3 && mesh) {
                return &PIPELINE_THREE;
            }
            if (topo.topoLevelNums == 2 && topo.level0Topo == Level0Shape::MESH_1D_CLOS) {
                return &PIPELINE;
            }
        }
    }
    if (!mesh || topo.Level1Nhr || topo.base.deviceNumPerModule == 1) {
        return &NHR;
    }
    if (topo.topoLevelNums == 3) {
        return HasSymmetricLowerLevels(topo) ? &SEQUENCE_THREE : &NHR;
    }
    // Commercial clients pass zero before the Device knows the message size.
    if (data.count != 0 && data.count <= 32 * MIB / width) {
        return &NHR;
    }
    return data.count > 4096 * MIB / width ? &SEQUENCE : &PARALLEL;
}

inline bool IsMultiJetty(const Route& route) { return &route == &UBX_EXCHANGE || &route == &UBX_VARIABLE; }

template <class P>
inline bool SupportsMultiJettyTypes(const P& param)
{
    auto supported = [](HcclDataType type) {
        return static_cast<u32>(type) < HCCL_DATA_TYPE_RESERVED && DATATYPE_SIZE_TABLE[type] != 0
               && DATATYPE_SIZE_TABLE[type] < sizeof(u64);
    };
    if (param.opType == HCCL_CMD_ALLTOALL) {
        return supported(param.uniform.sendType) && supported(param.uniform.recvType);
    }
    return supported(param.exchange.sendType) && supported(param.exchange.recvType);
}

inline const Route* SelectVariable(const Topo910&) { return &VARIABLE; }

inline const Route* SelectVariable(const Topo920& topo)
{
    // Follow the 9.3 pairwise capacity and preference window. Never choose
    // based on local send counts: peers need not have equal counts.
    const auto ranks = topo.base.userRankSize;
    if (topo.topoLevelNums > 1 && topo.level0Topo == Level0Shape::MESH_1D && topo.level0Symmetric
        && topo.base.deviceNumPerModule == 8 && ranks > 64 && ranks <= 128 && ranks % 16 == 0
        && !topo.physicalLevels.empty()) {
        const auto& last = topo.physicalLevels.back();
        if (last.instSizeListByLayer.size() == 1 && last.localRanks.size() == ranks) {
            return &PAIRWISE;
        }
    }
    return &VARIABLE;
}

template <class P, class T>
inline const Route* SelectExchange(const P& param, const T& topo)
{
    const bool uniform = param.opType == HCCL_CMD_ALLTOALL;
    if (topo.level0Topo == Level0Shape::MESH_1D_CLOS && !topo.level0PcieMix) {
        // SoleMesh excludes UBX. MultiJetty is registered for a single layer only.
        if (topo.topoLevelNums != 1 || !SupportsMultiJettyTypes(param)) {
            return nullptr;
        }
        return uniform ? &UBX_EXCHANGE : &UBX_VARIABLE;
    }
    return uniform ? &EXCHANGE : SelectVariable(topo);
}
#endif
} // namespace mc2_legacy

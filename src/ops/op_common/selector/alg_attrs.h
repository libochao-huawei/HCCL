/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_ALG_ATTRS_H
#define HCCL_ALG_ATTRS_H

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>
#include "alg_param.h"
#include "dev_type.h"

namespace ops_hccl {

// AlgoType 枚举：算法模板类型（定义在 alg_parse.h，前向声明避免循环包含）
enum class AlgoType : uint8_t;

// OmniPipe(PipeLineMeshNHR) 系列 CCU 算法的总卡数上限：level1 NHR kernel 每步
// 片数按 16 位事件掩码承载(d1/2 片, d1<=32 时不越界)，该档位为其掩码边界兜底。
// 语义已收窄为 OmniPipe 专属，勿用于其它 CCU_SCHED 算法的 rank 上限
constexpr uint32_t CCU_PIPELINE_MAX_RANK_SIZE = 64;

// CCU mesh 类单级算法（mesh2die 类除外）最大支持的 rank 数：单级 mesh 平面内
// 逐对端直接搬运会随 rank 数线性放大，超 128 卡的通信域不再选路单级 mesh 算法
constexpr uint32_t CCU_MESH_MAX_RANK_SIZE = 128;

// bitmask: bit position = static_cast<uint8_t>(Level0Shape)
// Level0Shape::CLOS=0 → bit0, MESH_1D=1 → bit1, MESH_1D_CLOS=2 → bit2
constexpr uint8_t LEVEL0_TOPO_CLOS = 0x01;         // 1 << CLOS(0)
constexpr uint8_t LEVEL0_TOPO_MESH_1D = 0x02;      // 1 << MESH_1D(1)
constexpr uint8_t LEVEL0_TOPO_MESH_1D_CLOS = 0x04; // 1 << MESH_1D_CLOS(2)
constexpr uint8_t LEVEL0_TOPO_ANY = 0xFF;

// bitmask: bit position = static_cast<uint8_t>(Level0MeshType)
// NOT_MESH=0, SINGLE_DIE=1, TWO_DIE_REGULAR=2, TWO_DIE_NOT_REGULAR=3
constexpr uint8_t MESH_TYPE_NOT_MESH = 0x01;            // 1 << NOT_MESH(0)
constexpr uint8_t MESH_TYPE_SINGLE_DIE = 0x02;          // 1 << SINGLE_DIE(1)
constexpr uint8_t MESH_TYPE_TWO_DIE_REGULAR = 0x04;     // 1 << TWO_DIE_REGULAR(2)
constexpr uint8_t MESH_TYPE_TWO_DIE_NOT_REGULAR = 0x08; // 1 << TWO_DIE_NOT_REGULAR(3)
constexpr uint8_t MESH_TYPE_ANY = 0xFF;

struct TopoAttrs {
    uint8_t minTopoLevelNum = 1;
    uint8_t maxTopoLevelNum = 3;
    uint8_t supportLevel0Topos = LEVEL0_TOPO_MESH_1D;
    uint8_t supportLevel0MeshTypes = MESH_TYPE_NOT_MESH | MESH_TYPE_SINGLE_DIE;
    bool isSupportLevel1Nhr = false;
    bool isSupport2DieFullMesh = false;
    bool isSupportLevel0PcieMix = false;
    bool requireAllMeshConnected = false;
    // 0 表示无限制，非 0 时要求 userRankSize <= maxSupportRankSize
    uint32_t maxSupportRankSize = 0;
    // 空表示支持全部设备类型，非空时仅支持集合中的设备
    std::set<HcclDevType> supportDevTypes = {};
    bool isHostDpuOnly = false;

    // 定制拓扑过滤条件，由 costmodel 在通信域初始化时调用一次。
    // 返回 true：保留该算法参与后续选择；返回 false：过滤掉该算法。
    std::function<bool(const TopoInfoWithNetLayerDetails*)> topoCustomCheck = nullptr;
    // 拓扑前提条件（硬检查）：与 topoCustomCheck 同签名，但无条件执行，
    // 不受 HCCL_ALGO preferred / tuner 跳过。用于注册算法的物理运行前提
    // （如 2Die 算法要求 channel 覆盖 2 个 die），违反前提的算法在选择期即被过滤，
    // 而非运行期以 HCCL_E_INTERNAL 失败。
    std::function<bool(const TopoInfoWithNetLayerDetails*)> topoPrecondCheck = nullptr;
    // 优先级拓扑条件，在过滤完成后从可运行算法中筛选。
    // 返回 true：该算法被优先选中（仅保留返回 true 的算法）；返回 false：正常参与 cost 竞争。
    std::function<bool(const TopoInfoWithNetLayerDetails*)> topoPriorityCheck = nullptr;
};

struct OpAttrs {
    bool isSupportProd = true;
    std::set<HcclDataType> unsupportedDataTypes = {};
    // 白名单：非空时仅允许列出的数据类型，优先于 unsupportedDataTypes。
    // 空 = 不限制（走 unsupportedDataTypes 黑名单）。
    std::set<HcclDataType> supportedDataTypes = {};
    bool isSupportInplace = true;
    bool isSupportFloatOrderPreserved = false;
    // 数据面消费对称内存(零拷贝)的显式注册标记：cost model 构建时仅保留标记算法的 savedB 扣减资格
    bool isSupportSymmetricMemory = false;

    // 定制算子过滤条件，由 costtable 每次算子调用时过滤。
    // 返回 true：保留该算法参与 cost 竞争；返回 false：过滤掉该算法。
    std::function<bool(const OpParam&, const TopoInfoWithNetLayerDetails*)> opCustomCheck = nullptr;
    // 算子前提条件（硬检查）：与 opCustomCheck 同签名，但无条件执行，不受 HCCL_ALGO preferred /
    // tuner 跳过。违反物理运行前提的算法在选择期即被过滤回退自动选路，而非运行期失败。
    std::function<bool(const OpParam&, const TopoInfoWithNetLayerDetails*)> opPrecondCheck = nullptr;
    // 优先级算子条件，在过滤完成后从可运行算法中筛选。
    // 返回 true：该算法被优先选中（仅保留返回 true 的算法）；返回 false：正常参与 cost 竞争。
    std::function<bool(const OpParam&, const TopoInfoWithNetLayerDetails*)> opPriorityCheck = nullptr;
};

// 常见 unsupportedDataTypes 预设集合
static const std::set<HcclDataType> UNSUPPORTED_INT8_AND_64BIT
    = {HcclDataType::HCCL_DATA_TYPE_INT8, HcclDataType::HCCL_DATA_TYPE_INT64, HcclDataType::HCCL_DATA_TYPE_UINT64,
       HcclDataType::HCCL_DATA_TYPE_FP64};
static const std::set<HcclDataType> UNSUPPORTED_64BIT
    = {HcclDataType::HCCL_DATA_TYPE_INT64, HcclDataType::HCCL_DATA_TYPE_UINT64, HcclDataType::HCCL_DATA_TYPE_FP64};
static const std::set<HcclDataType> UNSUPPORTED_UINT64_FP64
    = {HcclDataType::HCCL_DATA_TYPE_UINT64, HcclDataType::HCCL_DATA_TYPE_FP64};

// 仅支持浮点类型：用于保序算法（OrderPreserved）
static const std::set<HcclDataType> SUPPORTED_FLOAT_ONLY
    = {HcclDataType::HCCL_DATA_TYPE_FP16, HcclDataType::HCCL_DATA_TYPE_FP32, HcclDataType::HCCL_DATA_TYPE_BFP16,
       HcclDataType::HCCL_DATA_TYPE_FP64};

struct AlgAttrs {
    std::string name;
    HcclCMDType opType = HcclCMDType::HCCL_CMD_INVALID;
    OpExecuteConfig engine = OpExecuteConfig::DEFAULT;
    std::vector<AlgoType> algoTypes;
    TopoAttrs topo;
    OpAttrs op;
};

// pipeline 系列算法在注册属性层与选路层都不支持 64bit 数据类型与 PROD 归约。
// executor 的 REGISTER_ALG_ATTRS 与 UT 共用本函数, 避免测试与生产各写一份字面量后漂移。
inline void SetPipelineAlgoOpAttrs(OpAttrs& op)
{
    op.isSupportProd = false;
    op.unsupportedDataTypes = UNSUPPORTED_64BIT;
}

// 公共函数：判断输入输出是否 overlap（按算子类型区分）
bool IsInputOutputOverlap(const OpParam& opParam);

// 公共函数：从最高层向下查找链路，本端 HOST、对端 DEVICE 时为 host nic 场景
bool IsHostNicToDeviceNicLink(const OpParam& opParam, const TopoInfoWithNetLayerDetails* topoInfo);

} // namespace ops_hccl

#endif // HCCL_ALG_ATTRS_H

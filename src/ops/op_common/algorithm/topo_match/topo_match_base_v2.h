/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOPO_MATCH_BASE_V2
#define TOPO_MATCH_BASE_V2

#include "topo_match_base.h"
#include "alg_parse.h"
#include "alg_attrs.h"
#include <map>
#include <vector>
#include <string>
#include <algorithm>

namespace ops_hccl {

// topo match 相关常量
constexpr int32_t INVALID_PHYSICAL_LEVEL_IDX = -1;
constexpr u32 ALGO_LEVEL_NUM_TWO = 2;
constexpr u32 ALGO_LEVEL_NUM_THREE = 3;
constexpr u32 CONCURRENT_SUBGROUP_NUM = 2;

// 判断是否为 2 的整数次幂（含 1，排除 0）
bool IsPowerOfTwo(u32 value);

// TwoLevel的外层HD要求算法组规模为2的整数次幂。
HcclResult ValidateTwoLevelOuterDim(AlgoType algo, u32 dim, u32 myRank);

// 辗转相除求两数最大公约数；a 或 b 为 0 时返回 1 避免退化
u32 CalcGcdByPair(u32 a, u32 b);

// 对一组数逐对归约求最大公约数，result==1 时早停
u32 CalcGcd(const std::vector<u32>& nums);

// instList 各元素是否全等（对称判定）
bool IsInstListSymmetric(const std::vector<uint32_t>& instList);

// 构造跨层代表 rank：count 个，从 offset 起、按 step 步长（offset 取 myRank 在本层的偏移，保证 myRank 命中）
std::vector<u32> BuildRepresentativeGroup(u32 step, u32 count, u32 offset);

// 校验单个 group：规模等于 dim 且包含 myRank；失败打 ERROR 并返回 HCCL_E_INTERNAL
HcclResult ValidateGroup(const std::vector<u32>& group, u32 dim, u32 myRank, const std::string& levelName);

// 引擎过滤：非 hostdpu 排除 HOST 层，AIV 排除含 UBG 链路的层
std::vector<u32> CollectEffectiveIndices(const std::vector<PhysicalLevelInfo>& physicalLevels, OpExecuteConfig engine);

// 以 anchorIdx 为锚点的平行平面来源（含锚点自身），供执行器为算 cost 的入参补齐同层平行平面。
// 锚点不是 CLOS 拓扑实例或不在该引擎的有效物理层中时只返回 {锚点}；否则追加同 netLayer 且结构等价的平面。
std::vector<PhysicalLevelIndex>
CollectParallelPlaneIdxs(const std::vector<PhysicalLevelInfo>& physicalLevels, OpExecuteConfig engine, u32 anchorIdx);

// 最高可用DEVICE层须有覆盖全域的TopoInstance。Server/Pod层全域且Layer2多实例时按rank范围恢复层次。
bool HasGlobalDeviceSourceOnHighestLayer(
    const std::vector<PhysicalLevelInfo>& physicalLevels, OpExecuteConfig engine, u32 userRankSize);

// 已识别轨层且不存在当前引擎可用的DEVICE全域来源时, 使用分轨匹配。
// HOSTCPU固定走普通匹配。来源必须具有GLOBAL单实例分区和TopoInstance, 不能仅凭本地规模判定。
bool ShouldUseRailHierarchy(
    const std::vector<PhysicalLevelInfo>& physicalLevels, OpExecuteConfig engine, u32 userRankSize, u32 railLayer);

// AICPU分轨候选共用的准入条件，轨层号取实际最高层。
u32 ResolveAicpuRailNetLayer(const TopoInfoWithNetLayerDetails* topoInfo);

inline bool IsAicpuRailTopology(const TopoInfoWithNetLayerDetails* topoInfo)
{
    return ResolveAicpuRailNetLayer(topoInfo) != INVALID_UINT;
}

// L0（server 内 rank 数）对称性判定，三级算法不支持非对称：executor 注册 attrs 挂此
// 函数，使点名在不支持拓扑上回退而非运行期报错。仅当最底层为有效 1DMESH 层（对齐锚点
// 选择口径）时判定，锚点可能在更高层的组网保守放行交 matcher 裁决。
inline bool IsLevel0Symmetric(const TopoInfoWithNetLayerDetails* topoInfo)
{
    const auto& levels = topoInfo->physicalLevels;
    if (levels.empty() || !levels[0].hasTopoInst || levels[0].topoType != COMM_TOPO_1DMESH
        || levels[0].instSizeListByLayer.empty()) {
        return true;
    }
    return IsInstListSymmetric(levels[0].instSizeListByLayer);
}

// 判断算法是否属于 Mesh 类
bool IsMeshAlgo(AlgoType algo);

// 判断算法是否属于 MeshConcur 类（触发 CLOS 双层规则）
bool IsMeshConcurAlgo(AlgoType algo);

// 锚点匹配：hostdpu 强约束最高算法层锚定 HOST 且 localRanks==userRankSize 的物理层；Mesh 算法优先匹配 COMM_TOPO_1DMESH
// 物理层（不可重复锚定）
HcclResult FindAnchors(
    const std::vector<PhysicalLevelInfo>& physicalLevels, const std::vector<u32>& effIdx,
    const std::vector<AlgoType>& algoTypes, OpExecuteConfig engine, u32 userRankSize, std::map<u32, u32>& anchors);

// 分段压缩得各算法层对应的物理层 effIdx position；最后一段最高层按 localRanks==userRankSize 匹配
HcclResult ResolveSegmentMapping(
    const std::vector<PhysicalLevelInfo>& physicalLevels, const std::vector<u32>& effIdx,
    const std::vector<AlgoType>& algoTypes, const std::map<u32, u32>& anchors, u32 userRankSize,
    std::vector<u32>& pIndices);

// 引擎过滤 + 锚点匹配 + 分段，得 effIdx 与 pIndices
HcclResult ResolveMapping(
    const std::vector<PhysicalLevelInfo>& physicalLevels, const AlgAttrs& algAttrs, u32 userRankSize,
    std::vector<u32>& effIdx, std::vector<u32>& pIndices, u32 railLayer = INVALID_UINT);

// Two/ThreeLevel在ShouldUseRailHierarchy为true时统一构造规则分轨算法组并校验真实DEVICE来源。
// HOSTCPU固定走ResolveMapping使用Host全域来源; 本函数不接受HOSTCPU。
// 本地能力不足不切换到另一种组布局, 不借助额外层绕过轨成员约束。
// 不查询GetLinks; 失败仅表示该算法布局不支持, 不作为物理断网判据或跨rank错误汇聚。
HcclResult MatchRailHierarchy(
    const TopoInfoWithNetLayerDetails& topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo,
    const AlgAttrs& algAttrs, u32 railLayer);

// 在 meshEffPos 之上找首个 localRanks 包含 mesh 层 localRanks 的物理层
int32_t FindUpperEncompassingLevel(
    const std::vector<PhysicalLevelInfo>& physicalLevels, const std::vector<u32>& effIdx, u32 meshEffPos);

// 填充 physicalIdxForAlgoLevels（二级）：MeshConcur 层记 {Mesh层, 上层超集层}，普通层记 {该层}
HcclResult FillPhysicalIdxForAlgoLevels(
    const std::vector<PhysicalLevelInfo>& physicalLevels, const std::vector<u32>& effIdx,
    const std::vector<u32>& pIndices, const std::vector<AlgoType>& algoTypes,
    std::vector<std::vector<PhysicalLevelIndex>>& physicalIdxForAlgoLevels);

// 将 physicalIdxForAlgoLevels 拼成日志字符串，每层用 {} 包裹，层内多值逗号分隔，如 "{0,1} {2} {3}"
std::string
FormatPhysicalIdxForAlgoLevels(const std::vector<std::vector<PhysicalLevelIndex>>& physicalIdxForAlgoLevels);

// V2 基类：MatchTopo 增加 AlgAttrs 参数
class TopoMatchBaseV2 {
public:
    explicit TopoMatchBaseV2();
    virtual ~TopoMatchBaseV2();

    virtual std::string Describe() const = 0;

    virtual HcclResult MatchTopo(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
        = 0;
};

} // namespace ops_hccl

#endif // !TOPO_MATCH_BASE_V2

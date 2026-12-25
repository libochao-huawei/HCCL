/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTO_SELECTOR_BASE
#define AUTO_SELECTOR_BASE

#include <string>
#include <unordered_map>
#include "alg_param.h"
#include "log.h"
#include "alg_env_config.h"
#include "alg_attrs.h"

namespace ops_hccl {

constexpr uint64_t SMALL_COUNT_512KB = 512 * 1024;          // Byte, UB协议一次传输的最大size
constexpr uint64_t LARGE_COUNT_1024KB = 1024 * 1024;        // Byte, 可掩盖多mission尾块开销
constexpr u64 AIV_MAX_PER_RANK_DATA_SIZE = 8 * 1024 * 1024; // Byte, AIV单卡数据量上限(除alltoallv外)
constexpr uint64_t SMALL_COUNT_16M = 16 * 1024 * 1024;      // 960 大小数据量边界

constexpr u32 CCU_MS_MODE = 2;
constexpr double DEFAULT_RANK_SIZE = 8.0;
constexpr u64 RS_2D_SMALL_DATA_SIZE = 1024 * 1024;
constexpr u64 RS_M2M_1D_MAX_DATA_SIZE = 8 * 1024 * 1024;
constexpr u64 CCU_PARALLEL_MAX_DATA_SIZE = 64 * 1024 * 1024;

constexpr u32 MAX_FRAME_NUM_FOR_CCU_ALGO = 16; // AR/AG/RS 等 CCU 算法的框数上限（与 kernel 展开轮数对齐）

enum class SelectorStatus { MATCH, NOT_MATCH };

const std::map<HcclCMDType, std::string> OP_TYPE_TO_AICPU_SOLE_ALG_MAP = {
    {HcclCMDType::HCCL_CMD_ALLGATHER, "InsAllGatherMesh"},
    {HcclCMDType::HCCL_CMD_REDUCE_SCATTER, "AicpuReduceScatterSoleNHR"},
    {HcclCMDType::HCCL_CMD_ALLREDUCE, "AicpuAllReduceSoleNHR"},
    {HcclCMDType::HCCL_CMD_ALLTOALL, "InsAlltoAllMesh"},
    {HcclCMDType::HCCL_CMD_ALLTOALLV, "InsAlltoAllvMesh"},
    {HcclCMDType::HCCL_CMD_ALLTOALLVC, "InsAlltoAllvcMesh"},
};

const std::map<HcclCMDType, std::string> OP_TYPE_TO_CCU_1D_ALG_MAP = {
    {HcclCMDType::HCCL_CMD_ALLGATHER, "CcuMSAllGatherSoleMesh"},
    {HcclCMDType::HCCL_CMD_REDUCE_SCATTER, "CcuMSReduceScatterSoleMesh"},
    {HcclCMDType::HCCL_CMD_ALLREDUCE, "CcuMSAllReduceSoleMesh"},
    {HcclCMDType::HCCL_CMD_REDUCE, "CcuMSReduceSoleMesh"},
    {HcclCMDType::HCCL_CMD_ALLTOALL, "CcuSchedAllToAllSoleMesh"},
    {HcclCMDType::HCCL_CMD_ALLTOALLV, "CcuSchedAllToAllVSoleMesh"},
    {HcclCMDType::HCCL_CMD_HALF_ALLTOALLV, "CcuHalfAll2AllVMesh1D"},
};

const std::map<HcclCMDType, std::string> OP_TYPE_TO_CCU_2D_ALG_MAP = {
    {HcclCMDType::HCCL_CMD_ALLGATHER, "CcuAllGatherMesh2D"},
    {HcclCMDType::HCCL_CMD_REDUCE_SCATTER, "CcuReduceScatterMesh2D"},
    {HcclCMDType::HCCL_CMD_ALLREDUCE, "CcuAllReduceMesh2DOneShot"},
    {HcclCMDType::HCCL_CMD_REDUCE, "CcuReduceMesh2D"},
    {HcclCMDType::HCCL_CMD_ALLTOALL, "CcuAlltoAllMesh2D"},
};

const std::map<HcclCMDType, std::string> OP_TYPE_TO_DPU_ALG_MAP = {

};

const std::unordered_map<std::string, std::string> RES_REUSE_ALG
    = {{"AicpuReduceScatterSoleMesh", "InsReduceScatterMeshClass"},
       {"AicpuReduceScatterSoleMeshChunk", "InsReduceScatterMeshClass"},
       {"AicpuAllReduceSoleMeshOneShot", "InsAllReduceMeshClass"},
       {"AicpuAllReduceSoleMeshTwoShot", "InsAllReduceMeshClass"},
       {"AicpuSendSoleMesh", "InsSendRecv"},
       {"AicpuRecvSoleMesh", "InsSendRecv"}};

class AutoSelectorBase {
public:
    SelectorStatus Select(OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo, std::string& selectAlgName) const;
    bool IsDefaultAlg(const HcclAlgoType algoType) const;
    bool IsSmallData(const u64 dataSize) const;
    bool IsLargeData(const u64 dataSize) const;
    virtual SelectorStatus SelectCcuMsAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    virtual SelectorStatus SelectCcuScheduleAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    virtual SelectorStatus SelectAicpuAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    virtual SelectorStatus SelectAivAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    virtual SelectorStatus SelectNdrAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    virtual SelectorStatus SelectInlineNdaAlgo(
        const TopoInfoWithNetLayerDetails*, const OpParam&, const std::map<HcclCMDType, std::vector<HcclAlgoType>>&,
        std::string&) const
    {
        return SelectorStatus::NOT_MATCH;
    }
    virtual SelectorStatus SelectInlineDpuAlgo(
        const TopoInfoWithNetLayerDetails*, const OpParam&, const std::map<HcclCMDType, std::vector<HcclAlgoType>>&,
        std::string&) const
    {
        return SelectorStatus::NOT_MATCH;
    }
    virtual SelectorStatus SelectNdaAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    bool IsStarsState(const OpExecuteConfig& opExecuteConfig) const;
    static bool IsRollBackAiv(OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo);
    static bool IsLayerAllConnetedWithTopo(
        const TopoInfoWithNetLayerDetails* topoInfo, const u32 netLayer, const CommTopo topoType);
    // CLOS 链路跑 CCU Mesh 要求拓扑中只有一个 die 的 channel：level0 出现两个及以上 CLOS 拓扑实例时，
    // 两个实例分属不同 die，Mesh 建链会出现 die0 连 die1 的异常，此时不允许选 Mesh。
    // 头文件内联实现：部分 UT 目标单独编译 selector 且不链接 auto_selector_base.cc，避免链接缺符号
    static bool IsLevel0SingleClosInst(const TopoInfoWithNetLayerDetails* topoInfo)
    {
        constexpr u32 level0 = 0;
        if (topoInfo == nullptr || topoInfo->topoInstDetailsOfLayer.size() <= level0) {
            return false;
        }
        const auto& rankNumMap = topoInfo->topoInstDetailsOfLayer[level0].rankNumForTopoType;
        auto closItr = rankNumMap.find(COMM_TOPO_CLOS);
        // CLOS 实例列表缺失或为空时均不可判定单 die，保守回退 NHR
        return closItr != rankNumMap.end() && closItr->second.size() == 1;
    }
    // 存在 1 卡 level0 实例时各 rank 统一选路。
    static bool HasLevel0InstSizeOne(const TopoInfoWithNetLayerDetails* topoInfo)
    {
        if (topoInfo == nullptr || topoInfo->netLayerDetails.instSizeListOfLayer.empty()) {
            return false;
        }
        for (u32 instSize : topoInfo->netLayerDetails.instSizeListOfLayer[0]) {
            if (instSize == 1) {
                return true;
            }
        }
        return false;
    }

    // 与 GetProtocolByEngine 的 CCU 协议支持范围一致，低版本不编译 UB_CTP 链路检查。
#if CANN_VERSION_NUM < CANN_VERSION(9, 1, 0)
    static bool CanUseClosCcuSoleMesh(const OpParam&, const TopoInfoWithNetLayerDetails*, bool) { return false; }
#else
    static bool CanUseClosCcuSoleMesh(
        const OpParam& opParam, const TopoInfoWithNetLayerDetails* topoInfo, bool requireFullMeshLayer)
    {
        CHK_PRT_RET(
            topoInfo == nullptr,
            HCCL_WARNING("[%s] opType[%s] topoInfo is nullptr.", __func__, GetHcclCMDTypeStr(opParam.opType)), false);
        CHK_PRT_RET(
            opParam.hcclComm == nullptr,
            HCCL_WARNING(
                "[%s] opType[%s] userRank[%u] comm is nullptr.", __func__, GetHcclCMDTypeStr(opParam.opType),
                topoInfo->userRank),
            false);
        if (topoInfo->userRankSize > CCU_MESH_MAX_RANK_SIZE) {
            HCCL_INFO(
                "[%s] opType[%s] userRank[%u] CLOS rankSize[%u] exceeds ccu mesh max rank size[%u].", __func__,
                GetHcclCMDTypeStr(opParam.opType), topoInfo->userRank, topoInfo->userRankSize, CCU_MESH_MAX_RANK_SIZE);
            return false;
        }
        if (topoInfo->isUBX || topoInfo->level0PcieMix) {
            HCCL_INFO(
                "[%s] opType[%s] userRank[%u] CLOS unsupported on UBX or Level0 PCIe mix, isUBX[%d], "
                "level0PcieMix[%d].",
                __func__, GetHcclCMDTypeStr(opParam.opType), topoInfo->userRank, topoInfo->isUBX,
                topoInfo->level0PcieMix);
            return false;
        }
        if (!IsFullCommSingleDieChannel(opParam.hcclComm, topoInfo, requireFullMeshLayer)) {
            HCCL_INFO(
                "[%s] opType[%s] userRank[%u] CLOS requires single-die UB_CTP channels to all peers, "
                "requireFullMeshLayer[%d].",
                __func__, GetHcclCMDTypeStr(opParam.opType), topoInfo->userRank, requireFullMeshLayer);
            return false;
        }
        return true;
    }

    // 从 RankGraph 找到覆盖全通信域的名单，避免 Level0 只有本 Rank 时漏查跨框对端。
    static bool
    IsFullCommSingleDieChannel(HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool requireFullMeshLayer)
    {
        uint32_t* netLayers = nullptr;
        uint32_t netLayerNum = 0;
        CHK_PRT_RET(
            HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum) != HCCL_SUCCESS || netLayers == nullptr
                || netLayerNum == 0,
            HCCL_WARNING("[%s]get net layers failed.", __func__), false);
        for (uint32_t i = 0; i < netLayerNum; ++i) {
            uint32_t* ranks = nullptr;
            uint32_t rankNum = 0;
            CHK_PRT_RET(
                HcclRankGraphGetRanksByLayer(comm, netLayers[i], &ranks, &rankNum) != HCCL_SUCCESS || ranks == nullptr,
                HCCL_WARNING("[%s]get ranks failed, layer[%u].", __func__, netLayers[i]), false);
            if (rankNum != topoInfo->userRankSize || rankNum <= 1) {
                continue;
            }
            if (requireFullMeshLayer) {
                return CheckFullMeshChannelDies(comm, topoInfo, ranks, rankNum, netLayers, netLayerNum);
            }
            return CheckChannelDies(comm, topoInfo, ranks, rankNum, netLayers, netLayerNum);
        }
        HCCL_INFO("[%s]no matching rank list, userRankSize[%u].", __func__, topoInfo->userRankSize);
        return false;
    }

    // 双层 V/VC 与 GetRankFullMeshLayers 一致，先按链路数选首个覆盖全部对端的层，再筛协议和 Die。
    // 选定层缺少 UB_CTP 或存在多 Die 时直接拒选，不能从其他层补链路。
    static bool CheckFullMeshChannelDies(
        HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, const uint32_t* ranks, uint32_t rankNum,
        const uint32_t* netLayers, uint32_t netLayerNum)
    {
        for (uint32_t i = 0; i < netLayerNum; ++i) {
            bool connected = true;
            for (uint32_t j = 0; j < rankNum; ++j) {
                if (ranks[j] == topoInfo->userRank) {
                    continue;
                }
                CommLink* links = nullptr;
                uint32_t linkNum = 0;
                CHK_PRT_RET(
                    HcclRankGraphGetLinks(comm, netLayers[i], topoInfo->userRank, ranks[j], &links, &linkNum)
                        != HCCL_SUCCESS,
                    HCCL_WARNING("[%s]get links failed, layer[%u], peerRank[%u].", __func__, netLayers[i], ranks[j]),
                    false);
                if (linkNum == 0) {
                    connected = false;
                    break;
                }
            }
            if (connected) {
                HCCL_INFO("[%s]full mesh layer[%u], userRank[%u].", __func__, netLayers[i], topoInfo->userRank);
                return CheckChannelDies(comm, topoInfo, ranks, rankNum, &netLayers[i], 1);
            }
        }
        HCCL_INFO("[%s]no full mesh layer, userRank[%u].", __func__, topoInfo->userRank);
        return false;
    }

    // 每个对端只检查首个有 UB_CTP 的层，该层所有候选链路的源端点须与其他对端共用一个本端 Die。
    // 双层 V/VC 只传入选定的共同层，其他场景按对端逐层查找。
    static bool CheckChannelDies(
        HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, const uint32_t* ranks, uint32_t rankNum,
        const uint32_t* netLayers, uint32_t netLayerNum)
    {
        bool hasDie = false;
        u32 singleDieId = 0;
        for (uint32_t rankIdx = 0; rankIdx < rankNum; rankIdx++) {
            if (ranks[rankIdx] == topoInfo->userRank) {
                continue;
            }
            bool channelFound = false; // 是否已定位到该对端的建链层
            for (uint32_t layerIdx = 0; layerIdx < netLayerNum && !channelFound; layerIdx++) {
                CommLink* links = nullptr;
                uint32_t linkNum = 0;
                CHK_PRT_RET(
                    HcclRankGraphGetLinks(
                        comm, netLayers[layerIdx], topoInfo->userRank, ranks[rankIdx], &links, &linkNum)
                        != HCCL_SUCCESS,
                    HCCL_WARNING(
                        "[%s]get links failed, layer[%u], peerRank[%u].", __func__, netLayers[layerIdx],
                        ranks[rankIdx]),
                    false);
                if (linkNum == 0 || links == nullptr) {
                    continue; // 本层无链路，与 channel 侧一致，继续尝试下一层
                }
                for (uint32_t linkIdx = 0; linkIdx < linkNum; linkIdx++) {
                    // 仅 CCU 期望协议(UB_CTP，见 GetProtocolByEngine)的链路会建 channel，其余链路不参与判定
                    if (links[linkIdx].linkAttr.linkProtocol != CommProtocol::COMM_PROTOCOL_UB_CTP) {
                        continue;
                    }
                    EndpointDesc srcEndpointDesc = links[linkIdx].srcEndpointDesc;
                    EndpointAttrDieId dieId = 0;
                    uint32_t infoLen = sizeof(EndpointAttrDieId);
                    CHK_PRT_RET(
                        HcclRankGraphGetEndpointInfo(
                            comm, topoInfo->userRank, &srcEndpointDesc, EndpointAttr::ENDPOINT_ATTR_DIE_ID, infoLen,
                            &dieId)
                            != HCCL_SUCCESS,
                        HCCL_WARNING("[%s]get die id failed, peerRank[%u].", __func__, ranks[rankIdx]), false);
                    if (!hasDie) {
                        singleDieId = dieId;
                        hasDie = true;
                    } else if (singleDieId != dieId) {
                        return false;
                    }
                    // 仅停止查找后续层，仍须检查本层剩余的 UB_CTP 链路。
                    channelFound = true;
                }
            }
            if (!channelFound) {
                return false; // 所有层均无法按 CCU 协议建链，对应 channel 侧 there is no link 报错
            }
        }
        return hasDie;
    }
#endif

    static HcclResult CheckMeshNumEqualToClosNum(const TopoInfoWithNetLayerDetails* topoInfo, bool& isEqual);
    static HcclResult CheckClosNumMultipleOfMeshNum(const TopoInfoWithNetLayerDetails* topoInfo, bool& isMultiple);
    static bool IsTwoLevelNetLayer(const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& opParam);
    static bool IsDevType960();
    bool IsInputOutputOverlap(const OpParam& opParam) const;
    bool IsSmallDataCCU(const u64 dataSize, const u64 rankSize) const;
    // 计算非对称拓扑展开后的 layer0 子组数（框数）。
    // 使用全局 instSizeListOfLayer[0] 的 GCD，避免 localNetInsSizeOfLayer[0] 在非对称场景下各 rank 不同。
    // frameNum = userRankSize / gcd(instSizeListOfLayer[0])，例如 6 卡 / GCD(4,2)=2 / 2 = 3 框。
    static u32 CalcFrameNum(const TopoInfoWithNetLayerDetails* topoInfo);

protected:
    // 未配置或仅有一个配置项时沿用原默认vector；配置不足4层时以DEFAULT补齐（消费方固定读[0..3]），超长不截断。
    static std::vector<HcclAlgoType>
    GetConfiguredAlgorithms(HcclCMDType opType, const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap)
    {
        std::vector<HcclAlgoType> algos
            = std::vector<HcclAlgoType>(HCCL_ALGO_LEVEL_NUM, HcclAlgoType::HCCL_ALGO_TYPE_DEFAULT);
        auto it = configAlgMap.find(opType);
        if ((it != configAlgMap.end()) && (it->second.size() > 1)) {
            algos = it->second;
            if (algos.size() < HCCL_ALGO_LEVEL_NUM) {
                algos.resize(HCCL_ALGO_LEVEL_NUM, HcclAlgoType::HCCL_ALGO_TYPE_DEFAULT);
            }
        }
        return algos;
    }

    // 大规模跨机通信优先使用 Sequence，256 卡起不再随数据量切换到 OmniPipe。
    static bool CanUseNdaPipeline(const TopoInfoWithNetLayerDetails* topoInfo)
    {
        constexpr u32 NDA_SEQUENCE_RANK_THRESHOLD = 256;
        return !topoInfo->level0PcieMix && topoInfo->userRankSize < NDA_SEQUENCE_RANK_THRESHOLD;
    }

    static bool IsPairwiseCapable(const TopoInfoWithNetLayerDetails* topoInfo)
    {
        constexpr u32 PAIRWISE_RANK_NUM_PER_BOARD = 8;                           // 模板硬约束：每板 8 卡
        constexpr u32 PAIRWISE_UNIT_RANK_SIZE = 2 * PAIRWISE_RANK_NUM_PER_BOARD; // 2 套流 × 8 卡/板
        constexpr u32 PAIRWISE_MIN_RANK_SIZE = 64; // 单pod不走 Pairwise，仅跨 pod 场景启用

        if (topoInfo->topoLevelNums <= 1 || topoInfo->level0Topo != Level0Shape::MESH_1D) {
            return false;
        }

        if (topoInfo->deviceNumPerModule != PAIRWISE_RANK_NUM_PER_BOARD) {
            return false;
        }

        if (topoInfo->physicalLevels.empty()) {
            return false;
        }
        const auto& topLayer = topoInfo->physicalLevels.back();

        return topoInfo->userRankSize > PAIRWISE_MIN_RANK_SIZE
               && (topoInfo->userRankSize % PAIRWISE_UNIT_RANK_SIZE == 0) && topoInfo->level0Symmetric
               && (topLayer.instSizeListByLayer.size() == 1)
               && (topoInfo->userRankSize == topLayer.localRanks.size()); // 最高层全连接
    }

private:
    static bool IsInlineReduceOpSupported(const HcclCMDType opType)
    {
        return opType == HcclCMDType::HCCL_CMD_ALLREDUCE || opType == HcclCMDType::HCCL_CMD_REDUCE
               || opType == HcclCMDType::HCCL_CMD_REDUCE_SCATTER;
    }
    SelectorStatus SelectHostDpuInlineAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    SelectorStatus SelectHostDpuAlgo(
        const TopoInfoWithNetLayerDetails* topoInfo, OpParam& opParam,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName) const;
    bool ProcessAivConfig(
        OpParam& opParam, TopoInfoWithNetLayerDetails* topoInfo,
        const std::map<HcclCMDType, std::vector<HcclAlgoType>>& configAlgMap, std::string& selectAlgName,
        SelectorStatus& ret) const;
};

inline bool Is64BitDataType(const HcclDataType dataType)
{
    return dataType == HcclDataType::HCCL_DATA_TYPE_INT64 || dataType == HcclDataType::HCCL_DATA_TYPE_UINT64
           || dataType == HcclDataType::HCCL_DATA_TYPE_FP64;
}

inline bool IsDataTypeOrReduceTypeSpecial(const OpParam& opParam)
{
    return UNSUPPORTED_64BIT.count(opParam.DataDes.dataType) > 0
           || opParam.reduceType == HcclReduceOp::HCCL_REDUCE_PROD;
}

inline bool IsReduceSequenceNhrAicpuReduceNhrTopoSupported(const TopoInfoWithNetLayerDetails* topoInfo)
{
    if (topoInfo == nullptr) {
        return false;
    }
    if (topoInfo->topoLevelNums == TOPO_LEVEL_NUM_2) {
        return true;
    }
    if (topoInfo->topoLevelNums != TOPO_LEVEL_NUM_3) {
        return false;
    }
    return !topoInfo->level0PcieMix && !topoInfo->Level1Nhr && !topoInfo->netLayerDetails.localNetInsSizeOfLayer.empty()
           && topoInfo->netLayerDetails.localNetInsSizeOfLayer.at(0) > 1;
}

inline bool Is8BitDataType(const HcclDataType dataType) { return dataType == HcclDataType::HCCL_DATA_TYPE_INT8; }

// AIV_ONLY 选路失败的对外报错前缀(契约文本, 日志采集/用例依赖逐字匹配, 勿改动)
inline constexpr const char* AIV_ONLY_NOT_MATCH_PREFIX
    = "Failed to select AIV algorithm while configured as AIV_ONLY. ";

} // namespace ops_hccl

// AIV_ONLY 额外打 ERROR（前缀见 ops_hccl::AIV_ONLY_NOT_MATCH_PREFIX，直接报错不回退，原因同 BASE_LOG）
// 宏体内命名空间符号一律加 ops_hccl:: 限定, 保证宏在任意展开点自包含
#define HCCL_AIV_NOT_MATCH_LOG(opParam, BASE_LOG, fmt, ...)                           \
    do {                                                                              \
        BASE_LOG(fmt, ##__VA_ARGS__);                                                 \
        if ((opParam).opExecuteConfig == ops_hccl::OpExecuteConfig::AIV_ONLY) {       \
            HCCL_ERROR("%s" fmt, ops_hccl::AIV_ONLY_NOT_MATCH_PREFIX, ##__VA_ARGS__); \
        }                                                                             \
    } while (0)

#endif

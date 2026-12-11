/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXECUTOR_BASE_V2_H
#define EXECUTOR_BASE_V2_H

#include "alg_param.h"
#include "cost_model.h"
#include "topo_host.h"
#include "channel.h"
#include "alg_template_base.h"
#include "alg_template_register.h"
#include "utils.h"
#include "log.h"
#include "sal.h"
#include "executor_base.h"
#include "template_utils.h"
#include "order_preserved_common.h"
#include "alg_attrs.h"
#ifndef AICPU_COMPILE
#include "alg_attrs_registry.h"
#endif
#include <vector>

namespace ops_hccl {

// topo_match_base_v2.h：以 anchorIdx 为锚点的平行平面来源（含锚点自身）。
// 该头文件经 alg_parse.h 依赖本头文件，形成循环，故此处只做声明、不直接包含。
std::vector<PhysicalLevelIndex>
CollectParallelPlaneIdxs(const std::vector<PhysicalLevelInfo>& physicalLevels, OpExecuteConfig engine, u32 anchorIdx);

class InsCollAlgBase {
public:
    InsCollAlgBase();
    virtual ~InsCollAlgBase();

    virtual std::string Describe() const;

    virtual std::vector<CostModelParam>
    CalcCostCoeff(HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
    {
        (void)comm;
        (void)topoInfo;
        (void)algName;
        (void)param;
        return {};
    }

    virtual AlgNetMeta
    GetAlgNetMeta(const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
    {
        (void)topoInfo;
        (void)param;
        (void)algName;
        return {};
    }

    virtual HcclResult CalcAlgHierarchyInfoV2(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
        = 0;

    virtual HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
        = 0;

    // device
    virtual HcclResult Orchestrate(const OpParam& param, const AlgResourceCtxSerializable& resCtx) = 0;

    virtual HcclResult FastLaunch(const OpParam& param, const CcuFastLaunchCtx* resCtx);

    virtual AlgAttrs GetAlgoMeta(const std::string& algName) const
    {
#ifndef AICPU_COMPILE
        const auto* attrs = AlgAttrsRegistry::Instance().Get(algName);
        return attrs != nullptr ? *attrs : AlgAttrs{};
#else
        (void)algName;
        return AlgAttrs{};
#endif
    }

    HcclResult SetTempFastLaunchAddr(
        TemplateFastLaunchCtx& tempFastLaunchCtx, void* inputPtr, void* outputPtr, const HcclMem& hcclBuff) const;

    virtual HcclResult RestoreChannelMap(
        const AlgResourceCtxSerializable& resCtx,
        std::vector<std::map<u32, std::vector<ChannelInfo>>>& rankIdToChannelInfo) const;

    virtual HcclResult
    OrchestrateWithThread(const OpParam& param, const AlgResourceCtxSerializable& resCtx, ThreadHandle sendRecvThread);

#ifndef AICPU_COMPILE
    HcclResult FastLaunchSaveCtxTwoTemplate(
        const OpParam& param, const u32 threadNum, const u32 ccuKernelNum, const std::vector<ThreadHandle>& threads,
        const std::vector<u32>& ccuKernelNumList, const std::vector<std::vector<CcuKernelSubmitInfo>>& submitInfosList,
        u32 notifyNumOnMainThread) const;
#endif
protected:
    // 默认单级Mesh元数据；无拓扑时仍按单rank处理。
    static AlgNetMeta BuildDefaultMeshNetMeta(const TopoInfoWithNetLayerDetails* topoInfo)
    {
        u32 rankSize = (topoInfo != nullptr) ? topoInfo->userRankSize : 1;
        AlgNetMeta meta;
        meta.netTypes.push_back(CommTopo::COMM_TOPO_1DMESH);
        meta.intraGroupMode = CostAggMode::SUM;
        meta.groupSizes = {1};
        meta.dataRatios = {1.0f};
        meta.rankSizes = {rankSize};
        return meta;
    }

    // 两级顺序执行的固定聚合语义，拓扑查询与校验由调用方保留。
    static AlgNetMeta
    BuildSequenceNetMeta(CommTopo netTypeLevel0, CommTopo netTypeLevel1, u32 rankSizeLevel0, u32 rankSizeLevel1)
    {
        AlgNetMeta meta;
        meta.netTypes.push_back(netTypeLevel0);
        meta.netTypes.push_back(netTypeLevel1);
        meta.intraGroupMode = CostAggMode::SUM;
        meta.groupSizes = {1, 1};
        meta.dataRatios = {1.0f * rankSizeLevel1, 1.0f};
        meta.rankSizes = {rankSizeLevel0, rankSizeLevel1};
        return meta;
    }

    // 两个并发模板共享rank规模，比例沿用调用方计算的两个分量。
    static AlgNetMeta BuildConcurrentNetMeta(
        CommTopo netTypeLevel0, CommTopo netTypeLevel1, u32 rankSize, const std::vector<float>& dataSplitSize)
    {
        AlgNetMeta meta;
        meta.netTypes.push_back(netTypeLevel0);
        meta.netTypes.push_back(netTypeLevel1);
        meta.intraGroupMode = CostAggMode::MAX;
        meta.groupSizes = {2};
        meta.dataRatios = {dataSplitSize[0], dataSplitSize[1]};
        meta.rankSizes = {rankSize, rankSize};
        return meta;
    }

    /* *************** costmodel 探测路径公共实现 *************** */
    // 场景标识: 决定不匹配时 INFO 日志的后缀, 与原各执行器内联实现的两种日志保持一致
    enum class TopoProbeScene {
        PROBE_CALC_COST_COEFF, // CalcCostCoeff: "... skip."
        PROBE_GET_ALG_NET_META // GetAlgNetMeta: "... return empty."
    };

    /*
     * 解析算法属性: AICPU 独立核库(hccl_aicpu_kernel.so)不链接 host-only 的
     * AlgAttrsRegistry, 返回 nullptr 由调用方走 skip 分支; algName 判空兜底。
     */
    const AlgAttrs* ResolveProbeAlgAttrs(const char* algName) const;

    /*
     * 探测路径统一调 MatchTopo(不走 CalcAlgHierarchyInfoV2 的 CHK_RET):
     * costmodel 迭代时"不匹配"是正常事件, 仅按 logTag 打 INFO 并返回 false,
     * 避免执行路径语义的 ERROR 日志刷屏; topoInfo 统一按 const 入参收,
     * 内部 const_cast 后与原 CalcCostCoeff/GetAlgNetMeta 两条路径行为一致。
     */
    template <typename AlgTopoMatch>
    bool MatchTopoForProbe(
        const TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const char* algName,
        const char* logTag, TopoProbeScene scene) const
    {
        const AlgAttrs* attrs = ResolveProbeAlgAttrs(algName);
        AlgTopoMatch topoMatch;
        HcclResult matchRet
            = (attrs != nullptr) ?
                  topoMatch.MatchTopo(const_cast<TopoInfoWithNetLayerDetails*>(topoInfo), algHierarchyInfo, *attrs) :
                  HcclResult::HCCL_E_PARA;
        if (matchRet != HcclResult::HCCL_SUCCESS) {
            if (scene == TopoProbeScene::PROBE_GET_ALG_NET_META) {
                HCCL_INFO("%s algName=%s topo match is not supported, return empty.", logTag, algName);
            } else {
                HCCL_INFO("%s algName=%s topo match is not supported, skip.", logTag, algName);
            }
            return false;
        }
        return true;
    }

    /*
     * 读取physicalLevels[levelIdx]的互联形态。Level下标与netLayer编号没有固定对应关系,
     * 一个netLayer可能贡献一级或两级, 拓扑形态必须走这里回查, 不能由下标推断。
     * 下标越界或physicalLevels为空(标准化降级)时返回COMM_TOPO_RESERVED并告警;
     * 该级无TopoInstance时字段本身就停在COMM_TOPO_RESERVED, 与前者同值, 调用方均按"形态不可用"处理。
     */
    CommTopo GetPhysicalLevelTopoType(const TopoInfoWithNetLayerDetails* topoInfo, u32 levelIdx) const;

    /*
     * 读取physicalLevels[levelIdx]上本卡各条物理链路的端口数, 降序, 按iface去重。
     * 局部量: 同一级上各rank可能不同, 不能用它做跨rank一致的决策。
     * 返回空统一表示"端口数不可用"(越界/无TopoInstance/采集降级), 不表示该级有0个端口。
     */
    std::vector<u32> GetPhysicalLevelPortNums(const TopoInfoWithNetLayerDetails* topoInfo, u32 levelIdx) const;

    inline void SetOrderPreservedBaseParams(const OrderPreservedBaseParams& params)
    {
        myRank_ = params.myRank;
        rankSize_ = params.rankSize;
        devType_ = params.devType;
        dataCount_ = params.dataCount;
        dataTypeSize_ = params.dataTypeSize;
        dataSize_ = params.dataSize;
        dataType_ = params.dataType;
        reduceOp_ = params.reduceOp;
        maxTmpMemSize_ = params.maxTmpMemSize;
    }

    /*
     * 各executor InitCommInfo/CalcRes开头的公共成员初始化样板收敛:
     * myRank_/rankSize_/devType_/reduceOp_/dataType_/dataCount_/dataTypeSize_
     * 七项赋值在多个executor内逐字重复; algHierarchyInfo_为派生类成员, 由调用方继续自行赋值。
     */
    inline void InitCommonCommInfo(const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo)
    {
        myRank_ = topoInfo->userRank;
        rankSize_ = topoInfo->userRankSize;
        devType_ = topoInfo->deviceType;
        reduceOp_ = param.reduceType;
        dataType_ = param.DataDes.dataType;
        dataCount_ = param.DataDes.count;
        dataTypeSize_ = HCCL_SIZE_TABLE[param.DataDes.dataType];
    }

    // 输出容器已按physIdx.size()分配；按物理层顺序追加类型和端口数。
    void AppendPhysicalLevelInfo(
        const TopoInfoWithNetLayerDetails* topoInfo, const std::vector<std::vector<PhysicalLevelIndex>>& physIdx,
        std::vector<std::vector<CommTopo>>& phyLevelNetTypes,
        std::vector<std::vector<std::vector<u32>>>& phyLevelPortNums) const
    {
        for (u32 lvl = 0; lvl < physIdx.size(); lvl++) {
            for (PhysicalLevelIndex phyIdx : physIdx[lvl]) {
                phyLevelNetTypes[lvl].push_back(GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(phyIdx)));
                phyLevelPortNums[lvl].push_back(GetPhysicalLevelPortNums(topoInfo, static_cast<u32>(phyIdx)));
            }
        }
    }

    /*
     * 算 cost 的入参若只有锚点一个物理层，且锚点是 CLOS 拓扑实例，则按拓扑匹配的平行平面规则
     * 补齐同层平行平面的下标、互联类型、端口数（不求和，由模板按算法类型决定是否聚合）。
     * 多通道 NHR 的平行平面已由拓扑匹配写入 physicalIdxForAlgoLevels，入参不止一项时保持原样。
     * 只扩展传给模板的入参，不改动拓扑匹配结果，建链与执行不受影响。
     */
    void AppendParallelPlaneInfo(
        const TopoInfoWithNetLayerDetails* topoInfo, const char* algName, std::vector<PhysicalLevelIndex>& phyLevelIdxs,
        std::vector<CommTopo>& phyLevelNetTypes, std::vector<std::vector<u32>>& phyLevelPortNums) const
    {
        if (topoInfo == nullptr || algName == nullptr || phyLevelIdxs.size() != 1 || phyLevelNetTypes.size() != 1
            || phyLevelPortNums.size() != 1) {
            return;
        }
        const u32 anchorIdx = static_cast<u32>(phyLevelIdxs[0]);
        if (anchorIdx >= topoInfo->physicalLevels.size()) {
            return;
        }
        const PhysicalLevelInfo& anchor = topoInfo->physicalLevels[anchorIdx];
        if (!anchor.hasTopoInst || anchor.topoType != CommTopo::COMM_TOPO_CLOS) {
            return;
        }
        const AlgAttrs* algAttrs = ResolveProbeAlgAttrs(algName);
        if (algAttrs == nullptr) {
            return;
        }
        // sources 的首项即锚点，已在入参中，其余为平行平面
        const std::vector<PhysicalLevelIndex> sources
            = CollectParallelPlaneIdxs(topoInfo->physicalLevels, algAttrs->engine, anchorIdx);
        for (size_t i = 1; i < sources.size(); i++) {
            phyLevelIdxs.push_back(sources[i]);
            phyLevelNetTypes.push_back(GetPhysicalLevelTopoType(topoInfo, static_cast<u32>(sources[i])));
            phyLevelPortNums.push_back(GetPhysicalLevelPortNums(topoInfo, static_cast<u32>(sources[i])));
        }
        HCCL_INFO(
            "[AppendParallelPlaneInfo] algName=%s, anchorIdx=%u, planeCount=%zu.", algName, anchorIdx, sources.size());
    }

    // 不修改devType_，供原本只初始化rank和数据描述的路径使用。
    void InitRankAndDataInfo(const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo)
    {
        myRank_ = topoInfo->userRank;
        rankSize_ = topoInfo->userRankSize;
        reduceOp_ = param.reduceType;
        dataType_ = param.DataDes.dataType;
        dataCount_ = param.DataDes.count;
        dataTypeSize_ = HCCL_SIZE_TABLE[param.DataDes.dataType];
    }

    // 开关由调用方设置；未启用时保留原有偏移和窗口。
    void SetSymmetricMemoryInfo(const OpParam& param)
    {
        if (supportSymmetricMemory_) {
            inputOffset_ = param.inputOffset;
            outputOffset_ = param.outputOffset;
            inputSymWindow_ = param.inputSymWindow;
            outputSymWindow_ = param.outputSymWindow;
        }
    }

    // CollAlg base params
    u32 myRank_ = INVALID_VALUE_RANKID;
    u32 rankSize_ = 0;
    HcclDevType devType_ = HcclDevType::DEV_TYPE_COUNT;

    // opInfo
    HcclReduceOp reduceOp_;
    u32 root_ = INVALID_VALUE_RANKID;
    // dataInfo
    HcclDataType dataType_;
    u64 dataCount_ = 0;

    u64 maxTmpMemSize_ = 0;

    // dataSize
    u64 dataSize_ = 0;
    u64 dataTypeSize_ = 0;

    // symmetric memory
    bool supportSymmetricMemory_ = false;
    u64 inputOffset_{0};
    u64 outputOffset_{0};
    void* inputSymWindow_;
    void* outputSymWindow_;
};

} // namespace ops_hccl

#endif // !HCCLV2_INS_COLL_ALG_BASE

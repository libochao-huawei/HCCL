/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_HCCL_OP_COMMON
#define OPS_HCCL_OP_COMMON

#include <string>
#include <memory>
#include "hccl.h"

#include "alg_param.h"
#include "executor_v2_base.h"
#include "alg_type.h"
#include "execute_selector.h"
#include "acl/acl_rt.h"
#include "ccu_primitives_dl.hpp"
#include "ccu_log.h"
#include "sym_mem_gate.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __cplusplus
}
#endif

namespace ops_hccl {
HcclResult ClearWarmupMapByCom(HcclComm comm);

// 判断通信域名称是否为协商子通信域（后缀_negotiation，由公共协商机制 comm_negotiation 创建）
bool IsNegotiationCommName(const char* commName);

bool IsAclgraphZeroCopySupportedOp(HcclCMDType opType);

bool IsAclgraphZeroCopyGateHit(const OpParam& param);

HcclResult
TryEnableAclgraphZeroCopy(OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo, const std::string& algName);

// 回退结果ctx缓存的数据布局：HcclExecOp回退缓存与CCU参数协商缓存共用。
// algName/opExecuteConfig 为回退后的算法与引擎配置（回退决策，跨调用可复用）；
// count/dataType 为写入条目时的数据量指纹——回退后的算法由 ReSelector 按当次数据量
// 选出，跨数据量直接复用会选错算法，命中时指纹不一致须按当次数据量重选并覆写条目
// （数据量不进缓存 key：key 只含 algName+config，rank 间必然一致，避免协商参与者
// 分裂与缓存条目随数据量无界增长）。
struct FallbackCtxData {
    char algName[ALG_MAX_LENGTH];
    OpExecuteConfig opExecuteConfig;
    u64 count;
    uint32_t dataType;
};

// 回退缓存条目是否可按当前参数直接复用：数据量指纹一致，或变长算子（无全域一致
// 数据量可比对，恒复用）。HcclExecOp 回退缓存与 CCU 参数协商缓存的"曾回退"命中
// 分支共用本判定（实现位于 ccu_fallback.cc）。
bool IsCcuFallbackCacheReusable(const OpParam& param, const FallbackCtxData& ctxData);

// 回退缓存条目写入/覆写：algName（回退后算法）+ 引擎配置 + 当次数据量指纹
HcclResult UpdateCcuFallbackCtx(FallbackCtxData& ctxData, const std::string& algName, const OpParam& param);

HcclResult HcclExecOp(
    HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo, std::string& algName,
    const ResPackGraphMode& resPack = ResPackGraphMode());

bool IsAivCacheSupported(const OpParam& param);

HcclResult ExecuteAivCacheLogic(
    HcclComm comm, OpParam& param, const std::string& algName, std::unique_ptr<InsCollAlgBase>& executor,
    AlgResourceCtxSerializable& resCtxHost);

HcclResult HcclCalcTopoInfo(HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo);

HcclResult HcclGetAlgRes(
    HcclComm comm, OpParam& param, std::unique_ptr<InsCollAlgBase>& executor, TopoInfoWithNetLayerDetails* topoInfo,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, void** resCtxSequence, bool& isResourceReused,
    const ResPackGraphMode& resPack);

HcclResult FillOpExchangeInfo(HcclComm comm, const OpParam& param, OpExchangeInfo& exchangeInfo);

HcclResult FillOpExchangeInfoWithDataDes(const OpParam& param, OpExchangeInfo& exchangeInfo);

HcclResult AddExchangeInfo(HcclComm comm, const OpParam& param);

HcclResult GetAlgResWithEngine(
    HcclComm comm, OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, TopoInfoWithNetLayerDetails* topoInfo,
    AlgHierarchyInfoForAllLevel& algHierarchyInfo, void** resCtxSequence, uint64_t& size, bool increCreateChannelFlag,
    const ResPackGraphMode& resPack, u32* newLinkCountThisStep = nullptr);

HcclResult GetAlgResAICPU(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, TopoInfoWithNetLayerDetails* topoInfo,
    AlgHierarchyInfoForAllLevel& algHierarchyInfo, void** resCtxSequence, uint64_t& ctxSize,
    bool increCreateChannelFlag, const ResPackGraphMode& resPack);

HcclResult HcclAllocAlgResourceAICPU(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, const ResPackGraphMode& resPack);

HcclResult HcclGetThread(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, const ResPackGraphMode& resPack);

HcclResult GeGetThread(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, const ResPackGraphMode& resPack, u32 maxNotifyNum);

HcclResult GeReuseResource(
    HcclComm comm, OpParam& param, std::unique_ptr<InsCollAlgBase>& executor,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, TopoInfoWithNetLayerDetails* topoInfo,
    const ResPackGraphMode& resPack);

HcclResult HcclGetChannel(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest, AlgResourceCtxSerializable* resCtxHost);
HcclResult HcclGetChannelImpl(
    const u32 level, HcclComm comm, const OpParam& param, std::vector<HcclChannelDesc>& channelRequest,
    const CommEngine commEngine, AlgResourceCtxSerializable* resCtxHost, MemRegInfo& memRegInfo);
// 按NDA支持性、执行引擎与端点类型把各层建链请求分堆：DEVICE端点恒归device队列；HOST端点在
// isSupportNda、算子属于NDA建链白名单且本次执行引擎为AICPU直投(COMM_ENGINE_AICPU_TS)时归device队列，
// 否则归host队列（未协商/位图不含NDA/非白名单算子/engine=CPU一律host建链：PROXY inline与基线DPU由
// DPU线程在宿主侧下发，必须是HostCpuRoceChannel）。
// hostDpuFeatures的NDA位消费在HcclGetChannel内经算子流程topoInfo.allDpuSupportFeatures完成。
HcclResult SplitChannelsByNdaSupport(
    const OpParam& param, const AlgResourceRequest& resRequest, const bool isSupportNda,
    std::vector<std::vector<HcclChannelDesc>>& deviceChannelRequests,
    std::vector<std::vector<HcclChannelDesc>>& hostChannelRequests);
HcclResult RegGraphModeBuffers(
    HcclComm comm, const OpParam& param, char* inputBuffTag, char* outputBuffTag,
    std::vector<HcclMemHandle>& memHandles);
HcclResult GetGraphModeBuffers(
    HcclComm comm, ChannelHandle channelHandle, const char* inputBuffTag, const char* outputBuffTag,
    ChannelInfo& channel);
// opExpansionMode 为通信域原始展开模式，影响默认资源阈值（如 CCU_MS 模式 LOOP/CCU_BUF 默认值更大）
// allowCreateExtraIns根据HcclGetDeviceType和opType设置，设备代际由EqualToOrGreaterThan950判断；
// 仅A5及后续代际的AlltoAllV为true，允许原实例不足时创建额外实例；已有额外实例可由所有CCU算子复用。
HcclResult HcclGetCcuKernel(
    HcclComm comm, HcclOpExpansionMode opExpansionMode, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, bool allowCreateExtraIns);

HcclResult HcclGetChannelForCcu(HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest);

HcclResult HcclAllocAlgResourceCcu(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, const ResPackGraphMode& resPack);
HcclResult GetAlgResCcu(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, TopoInfoWithNetLayerDetails* topoInfo,
    AlgHierarchyInfoForAllLevel& algHierarchyInfo, void** resCtxSequence, uint64_t& ctxSize,
    const ResPackGraphMode& resPack);

HcclResult AppendFastLaunchTag(
    OpParam& param, const char* dataTypeStr, const char* reduceOpStr, const char* countStr, const char* rootStr);
HcclResult SetOpParamFastLaunchTag(OpParam& param);

bool ShouldGoCcuFastLaunch(HcclComm comm, OpParam& param, CcuFastLaunchCtx** ccuFastLaunchCtx);

HcclResult HcclExecOpCcuFastLaunch(HcclComm comm, OpParam& param, const CcuFastLaunchCtx* ccuFastLaunchCtx);

HcclResult HcclAivCacheCheckAndReplay(HcclComm comm, OpParam& param, bool& cacheHit);

HcclResult GetAlgResAiv(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest, TopoInfoWithNetLayerDetails* topoInfo,
    AlgHierarchyInfoForAllLevel& algHierarchyInfo, void** resCtxSequence, uint64_t& size, bool increCreateChannelFlag,
    u32* newLinkCountThisStep = nullptr);

// incremental=true 为BatchSendRecv增量建链专用; newLinkCountThisStep回传本步新建链数(仅增量分支有效)
HcclResult HcclAllocAlgResourceAiv(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest, AlgResourceCtxSerializable* resCtxHost,
    bool incremental = false, u32* newLinkCountThisStep = nullptr);

HcclResult GetAlgResDPU(
    HcclComm comm, const OpParam& param, AlgResourceRequest& resRequest,
    std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost, TopoInfoWithNetLayerDetails* topoInfo,
    AlgHierarchyInfoForAllLevel& algHierarchyInfo, void** resCtxSequence, uint64_t& ctxSize,
    bool increCreateChannelFlag, const ResPackGraphMode& resPack);

HcclResult CheckCount(const u64 count);

HcclResult CheckDataType(const HcclDataType dataType, bool needReduce, bool isReduceScatter = false);

std::string GetSupportDataType(bool needReduce);

HcclResult CheckReduceOp(const HcclDataType dataType, const HcclReduceOp op);

std::string GetReduceProdSupportDataType();

HcclResult SetCommEngine(OpParam& param);

void CompReqChannelWithExistChannel(
    const std::vector<std::vector<ChannelInfo>>& existChannels, AlgResourceRequest& resRequest);

HcclResult HcclMemcpyCtxHostToDevice(
    HcclComm comm, const OpParam& param, const std::vector<char>& seq, void** resCtxSequence, uint64_t& ctxSize);

HcclResult SingleRankProc(HcclComm comm, OpParam& param);

HcclResult HcclCheckTag(const char* tag);

HcclResult SetOpParamAlgTag(OpParam& param, const std::string& algName);

HcclResult SetOpParamFallbackTag(OpParam& param, const std::string& algName);

HcclResult SaveMainThreadInfo(HcclComm comm, const OpParam& param, ThreadHandle thread, u32 notifyNum);

HcclResult GetMainThreadInfo(HcclComm comm, const OpParam& param, ThreadHandle& thread, u32& notifyNum);

HcclResult
Selector(HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo, std::string& algName);

HcclResult ReSelector(
    HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo, std::string& algName,
    OpExecuteConfig executeConfig);

HcclResult FallbackOp(
    HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo, std::string& algName,
    const ResPackGraphMode& resPack);

HcclResult HcclAicpuKernelEntranceLaunch(
    HcclComm comm, OpParam& param, ThreadHandle cpuTsThread, ThreadHandle exportedCpuTsThread,
    u32 notifyNumOnMainThread, void* resCtxSequence, std::string& algName, ThreadHandle unfoldThread,
    const TopoInfoWithNetLayerDetails& topoInfo, const std::unique_ptr<AlgResourceCtxSerializable>& resCtxHost);

HcclResult AicpuKernelLaunch(HcclComm comm, OpParam& param, ThreadHandle unfoldThread);
HcclResult AicpuKernelLaunchAndReport(HcclComm comm, OpParam& param, ThreadHandle unfoldThread);

namespace aicpu_cache {
    HcclResult LaunchWarmupVOperator(HcclComm comm, OpParam& param, const std::string& algName);
} // namespace aicpu_cache

HcclResult HcclAivKernelEntranceLaunch(
    HcclComm comm, OpParam& param, const std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo,
    AlgResourceCtxSerializable& resCtxHost);

HcclResult HcclGetHcclAlgo(HcclComm comm, std::string& hcclAlgo);

HcclResult HcclGetOpExpansionMode(HcclComm comm, OpParam& param);

HcclResult DecideHcclOpExpansionMode(HcclComm comm, HcclOpExpansionMode& finalMode);

HcclResult GetUbMultiChannelNum(HcclComm comm, u32& multiChannelNum);

HcclResult GetAicpuTaskCacheEnable(HcclComm comm, HcclDevType deviceType, bool& enabled);

HcclResult ApplyOpExpansionMode(OpParam& param, HcclOpExpansionMode finalMode);

HcclResult
CaptureSlaveStreams(HcclComm comm, aclrtStream mainStream, const std::vector<ThreadHandle>& threads, bool& isCapture);

HcclResult SaveUnfoldThreadInfo(HcclComm comm, const OpParam& param, ThreadHandle unfoldThread);

HcclResult GetUnfoldThreadInfo(HcclComm comm, const OpParam& param, ThreadHandle& unfoldThread);

HcclResult
HcclRegistryBuff(HcclComm comm, const char* memTag, void* bufferPtr, uint64_t bufferSize, HcclMemHandle* memHandle);

HcclResult
HcclGetRemoteBuff(HcclComm comm, ChannelHandle channel, const char* memTag, void** bufferPtr, uint64_t* bufferSize);

HcclResult LogHcclExit(const std::string& opName, const char* tag, HcclUs startut, bool forceLog = false);

HcclResult GetAivParamStorage(const char* group, AivParamStorage** aivParam);

HcclResult GetAivParamStorageByComm(HcclComm comm, AivParamStorage** aivParam, bool ifCreate);

HcclResult SetMultipleDimensionSplitRatio(HcclComm comm, OpParam& param);

HcclResult GetCommMultipleDimensionSplitRatio(HcclComm comm, double& ratio, bool& isConfigured);

HcclResult CheckHostDPUOnly(const HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool& hostDPUOnly);

HcclResult CheckSupportNda(const HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool& isSupportNda);

HcclResult SetExecTimeout(OpParam& param);
bool IsHostDpu(HcclComm comm);

bool IsBarrierHostDpu(HcclComm comm);

// RHD与其他DPU算子一致，仅由HCOMM版本门控，算法配置不参与判定。
// HCOMM版本满足条件时使用DPU线程接口，否则使用共享内存请求接口。
bool IsHostDpuThreadNewFlowEnabled(HcclComm comm);

void CheckAndSetSymmetricMemory(OpParam& param);

// IsReduceOpSymMemDeterministic 声明见 sym_mem_gate.h（本文件已 include）。

HcclResult RefreshSymmetricMemory(OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo);
} // namespace ops_hccl

#endif

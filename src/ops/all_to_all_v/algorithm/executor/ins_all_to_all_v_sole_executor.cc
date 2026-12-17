/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ins_all_to_all_v_sole_executor.h"
#include "alg_attrs_registry.h"
#include "auto_selector_base.h"
#include "template_utils.h"
#ifndef AICPU_COMPILE
#if !defined(HCCL_CANN_COMPAT_850)
#include "ccu_temp_all_to_all_v_mesh1d_2Die.h"
#include "ccu_temp_all_to_all_v_mesh2die.h"
#include "ccu_temp_all_to_all_v_mesh_1D.h"
#include "ccu_temp_all_to_all_v_mesh_1D_multi_jetty.h"
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
#endif

#define CONST_ZERO 0
#define CONST_ONE 1
#define CONST_TWO 2
#define CONST_THREE 3

#include "alg_attrs_registry.h"
#include "auto_selector_base.h"

namespace ops_hccl {
// 与 alltoallv_auto_selector.cc 保持一致：4P 且 mesh 数等于 clos
// 数时走并发算法的卡数上限
constexpr uint32_t CONCURRENT_RANK_LIMIT = 4;

template <typename AlgTopoMatch, typename InsAlgTemplate>
InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::InsAlltoAllVSoleExecutor()
{}
template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcAlgHierarchyInfoV2(
    TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
{
    AlgTopoMatch topoMatch;
    CHK_RET(topoMatch.MatchTopo(topoInfo, algHierarchyInfo, algAttrs));
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::InitCommInfo(
    const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo)
{
    myRank_ = topoInfo->userRank;
    rankSize_ = topoInfo->userRankSize;
    devType_ = topoInfo->deviceType;
    dataType_ = param.all2AllVDataDes.sendType;
    dataTypeSize_ = HCCL_SIZE_TABLE[dataType_];

    HCCL_INFO(
        "[InsAlltoAllVSoleExecutor][InitCommInfo] myRank [%u], rankSize "
        "[%u], devType [%u], dataType_ [%u]",
        myRank_, rankSize_, devType_, dataType_);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const AlgHierarchyInfoForAllLevel& algHierarchyInfo, AlgResourceRequest& resourceRequest)
{
    // 初始化一些基本成员变量
    CHK_RET(InitCommInfo(param, topoInfo));

    std::vector<std::vector<u32>> tempAlgHierarchyInfo;
    tempAlgHierarchyInfo = algHierarchyInfo.infos[0];

    // 构建template
    std::shared_ptr<InsAlgTemplate> algTemplate
        = std::make_shared<InsAlgTemplate>(param, topoInfo->userRank, tempAlgHierarchyInfo);
    // 调用计算资源的函数
    CHK_RET(algTemplate->CalcRes(comm, param, topoInfo, resourceRequest));

    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::GetAlltoAllLocalSendRecvInfo(
    const OpParam& param, A2ASendRecvInfo& localSendRecvInfo) const
{
    HCCL_DEBUG("[GetAlltoAllLocalSendRecvInfo] rank[%u], userRankSize[%u]", myRank_, rankSize_);
    return ParseAlltoAllVarData(param, rankSize_, dataTypeSize_, localSendRecvInfo);
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::Orchestrate(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsAlltoAllVSoleExecutor][Orchestrate] Orchestrate Start");

    // 初始化一些基本成员变量
    CHK_RET(InitCommInfo(param, &resCtx.topoInfo));

    // 给channels_和threads_赋值
    threads_ = resCtx.threads;
    if (param.engine != CommEngine::COMM_ENGINE_AIV && param.engine != CommEngine::COMM_ENGINE_CCU) {
        CHK_RET(RestoreChannelMap(resCtx, remoteRankToChannelInfo_));
    }

    CHK_PRT_RET(
        GetAlltoAllLocalSendRecvInfo(param, localSendRecvInfo_), HCCL_ERROR("[InitCommInfo] unable to init DataInfo."),
        HcclResult::HCCL_E_PARA);

    HcclResult ret = OrchestrateLoop(param, resCtx);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[InsAlltoAllVSoleExecutor][Orchestrate]errNo[0x%"
            "016llx] All to All executor kernel run failed",
            HCCL_ERROR_CODE(ret)),
        ret);
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::OrchestrateLoop(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx)
{
    HCCL_INFO("[InsAlltoAllVSoleExecutor][OrchestrateLoop] Start");

    std::vector<std::vector<u32>> tempAlgHierarchyInfo;
    tempAlgHierarchyInfo = resCtx.algHierarchyInfo.infos[0];
    std::shared_ptr<InsAlgTemplate> algTemplate
        = std::make_shared<InsAlgTemplate>(param, resCtx.topoInfo.userRank, tempAlgHierarchyInfo);
    // 构建template
    algTemplate->SetA2ASendRecvInfo(localSendRecvInfo_);

    // 准备资源
    TemplateResource templateAlgRes;
    if (remoteRankToChannelInfo_.size() > 0) {
        templateAlgRes.channels = remoteRankToChannelInfo_[0];
    }
    if (param.engine == COMM_ENGINE_CCU) {
        templateAlgRes.ccuKernels = resCtx.ccuKernels;
    }
    templateAlgRes.threads = resCtx.threads;
    templateAlgRes.aivCommInfoPtr = resCtx.aivCommInfoPtr;

    TemplateDataParams tempAlgParams;
    tempAlgParams.buffInfo.inputPtr = param.inputPtr;
    tempAlgParams.buffInfo.outputPtr = param.outputPtr;
    tempAlgParams.buffInfo.inputSize = param.inputSize;
    tempAlgParams.buffInfo.outputSize = param.outputSize;
    tempAlgParams.buffInfo.hcclBuff = resCtx.cclMem;
    tempAlgParams.buffInfo.inBuffBaseOff = 0;
    tempAlgParams.buffInfo.outBuffBaseOff = 0;
    tempAlgParams.buffInfo.hcclBuffBaseOff = 0;
    tempAlgParams.buffInfo.inBuffType = BufferType::INPUT;
    tempAlgParams.buffInfo.outBuffType = BufferType::OUTPUT;
    tempAlgParams.buffInfo.hcclBuffType = BufferType::HCCL_BUFFER;
    tempAlgParams.repeatNum = 1; // 不需要重复
    tempAlgParams.inputRepeatStride = 0;
    tempAlgParams.outputRepeatStride = 0;

    CHK_RET(algTemplate->KernelRun(param, tempAlgParams, templateAlgRes));

#ifndef AICPU_COMPILE
    if (param.engine == CommEngine::COMM_ENGINE_CCU && param.opMode != OpMode::OFFLOAD) {
        CHK_RET(FastLaunchSaveCtx(param, templateAlgRes, resCtx.notifyNumOnMainThread));
    }
#endif

    HCCL_INFO("[InsAlltoAllVSoleExecutor][OrchestrateLoop] End.");
    return HCCL_SUCCESS;
}

#ifndef AICPU_COMPILE
template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::FastLaunchSaveCtx(
    const OpParam& param, const TemplateResource& templateAlgRes, u32 notifyNumOnMainThread) const
{
    HCCL_INFO("[InsAlltoAllVSoleExecutor] save fast launch ctx.");
    u32 threadNum = static_cast<u32>(templateAlgRes.threads.size());
    u32 ccuKernelNum = templateAlgRes.submitInfos.size();
    if (ccuKernelNum < 1) {
        HCCL_INFO("[InsAlltoAllVSoleExecutor] ccu kernel num is 0, no need to save.");
        return HCCL_SUCCESS;
    }
    HCCL_INFO(
        "[InsAlltoAllVSoleExecutor][HcclEngineCtxCreate] threadNum[%u], "
        "ccuKernelNum[%u]",
        threadNum, ccuKernelNum);

    u64 size = CcuFastLaunchCtx::GetCtxSize(threadNum, ccuKernelNum);
    // 申请ctx
    void* ctxPtr = nullptr;
    HCCL_INFO("[InsAlltoAllVSoleExecutor][HcclEngineCtxCreate] Tag[%s], size[%llu]", param.fastLaunchTag, size);
    CHK_RET(HcclEngineCtxCreate(param.hcclComm, param.fastLaunchTag, CommEngine::COMM_ENGINE_CCU, size, &ctxPtr));

    CcuFastLaunchCtx* ccuFastLaunchCtx = reinterpret_cast<CcuFastLaunchCtx*>(ctxPtr);
    // 1 算法名:
    CHK_SAFETY_FUNC_RET(strcpy_s(ccuFastLaunchCtx->algName, sizeof(ccuFastLaunchCtx->algName), param.algName));
    HCCL_INFO("[InsAlltoAllVSoleExecutor][FastLaunchSaveCtx] algName[%s]", ccuFastLaunchCtx->algName);

    // 2 thread
    ccuFastLaunchCtx->threadNum = threadNum;
    ccuFastLaunchCtx->notifyNumOnMainThread = notifyNumOnMainThread;
    ThreadHandle* threads = ccuFastLaunchCtx->GetThreadHandlePtr();
    for (u32 i = 0; i < threadNum; i++) {
        threads[i] = templateAlgRes.threads[i];
    }

    // 3 ccu kernel handle, taskArg入参
    ccuFastLaunchCtx->ccuKernelNum[0] = ccuKernelNum;
    CcuKernelSubmitInfo* kernels = ccuFastLaunchCtx->GetCcuKernelSubmitInfoPtr();
    for (u32 i = 0; i < ccuKernelNum; i++) {
        kernels[i] = templateAlgRes.submitInfos[i];
    }
    return HCCL_SUCCESS;
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
HcclResult InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::FastLaunch(
    const OpParam& param, const CcuFastLaunchCtx* fastLaunchCtx)
{
    HCCL_INFO("[InsAlltoAllVSoleExecutor][FastLaunch] Start.");
    TemplateFastLaunchCtx tempFastLaunchCtx;
    // 1 取线程
    ThreadHandle* threads = fastLaunchCtx->GetThreadHandlePtr();
    tempFastLaunchCtx.threads.assign(threads, threads + fastLaunchCtx->threadNum);
    HCCL_INFO("[InsAlltoAllVSoleExecutor][FastLaunch] threadNum[%u]", fastLaunchCtx->threadNum);

    // 2 取arg
    CcuKernelSubmitInfo* ccuKernelSubmitInfos = fastLaunchCtx->GetCcuKernelSubmitInfoPtr();
    tempFastLaunchCtx.ccuKernelSubmitInfos.assign(
        ccuKernelSubmitInfos, ccuKernelSubmitInfos + fastLaunchCtx->ccuKernelNum[0]);
    HCCL_INFO("[InsAlltoAllVSoleExecutor][FastLaunch] ccuKernelNum[%u]", fastLaunchCtx->ccuKernelNum[0]);
    tempFastLaunchCtx.buffInfo.inputPtr = param.inputPtr;
    tempFastLaunchCtx.buffInfo.outputPtr = param.outputPtr;
    tempFastLaunchCtx.buffInfo.inputSize = param.inputSize;
    tempFastLaunchCtx.buffInfo.outputSize = param.outputSize;

    // 3 调template
    std::unique_ptr<InsAlgTemplate> algTemplate = std::make_unique<InsAlgTemplate>();
    CHK_RET(algTemplate->FastLaunch(param, tempFastLaunchCtx));
    HCCL_INFO("[InsAlltoAllVSoleExecutor][FastLaunch] End.");
    return HCCL_SUCCESS;
}
#endif

template <typename AlgTopoMatch, typename InsAlgTemplate>
std::vector<CostModelParam> InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::CalcCostCoeff(
    HcclComm comm, TopoInfoWithNetLayerDetails* topoInfo, const char* algName, const OpParam& param)
{
    (void)comm;
    (void)topoInfo;
#ifndef AICPU_COMPILE
    const AlgAttrs* attrs = AlgAttrsRegistry::Instance().Get(std::string(algName));
#else
    const AlgAttrs* attrs = nullptr;
#endif
    if (attrs == nullptr) {
        HCCL_WARNING(
            "[InsAlltoAllVSoleExecutor][CalcCostCoeff] algName=%s attrs "
            "not found, skip.",
            algName);
        return {};
    }
    // AllToAllV和AllToAllVC获取不到其他rank间的通信量，不实现costmodel
    if (attrs->opType == HcclCMDType::HCCL_CMD_ALLTOALLV || attrs->opType == HcclCMDType::HCCL_CMD_ALLTOALLVC) {
        if (attrs->engine == OpExecuteConfig::CCU_MS || attrs->engine == OpExecuteConfig::CCU_SCHED) {
            return {{0.0f, 0.0f, 1.0f, 0.0f}};
        } else if (attrs->engine == OpExecuteConfig::AICPU || attrs->engine == OpExecuteConfig::AICPU_TS) {
            return {{0.0f, 0.0f, 3.0f, 0.0f}};
        }
    }
    return {};
}

template <typename AlgTopoMatch, typename InsAlgTemplate>
AlgNetMeta InsAlltoAllVSoleExecutor<AlgTopoMatch, InsAlgTemplate>::GetAlgNetMeta(
    const TopoInfoWithNetLayerDetails* topoInfo, const OpParam& param, const char* algName) const
{
    (void)algName;
    (void)param;
    // AllToAllV和AllToAllVC获取不到其他rank间的通信量，不实现costmodel
    // 此处给一些默认参数值
    return BuildDefaultMeshNetMeta(topoInfo);
}

// 第二个参数是All to AllV的template文件
#ifndef AICPU_COMPILE
#if !defined(HCCL_CANN_COMPAT_850)
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLV, CcuSchedAllToAllVSoleMesh, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh1D);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVSoleMesh, topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS;
    topo.maxTopoLevelNum = TOPO_LEVEL_NUM_2; topo.isSupportLevel0PcieMix = true; topo.requireAllMeshConnected = true;
    topo.maxSupportRankSize = CCU_MESH_MAX_RANK_SIZE;
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* t) -> bool {
        if (t->level2UbRtp) {
            return false;
        }
        if (t->topoLevelNums > 1 && t->userRankSize > A2AV_CCU_RANK_THRESHOLD) {
            return false;
        }
        if (t->topoLevelNums == 1 && t->level0Topo == Level0Shape::MESH_1D_CLOS
            && (!t->level0PcieMix || !AutoSelectorBase::IsLayerAllConnetedWithTopo(t, 0, CommTopo::COMM_TOPO_1DMESH))) {
            return false;
        }
        return true;
    };
    op.opCustomCheck = [](const OpParam& param, const TopoInfoWithNetLayerDetails* t) -> bool {
        return !(
            t->topoLevelNums > 1 && t->level0Topo != Level0Shape::CLOS
            && param.all2AllDataDes.sendType == HcclDataType::HCCL_DATA_TYPE_INT8);
    };);
#endif // !HCCL_CANN_COMPAT_850

#if !defined(HCCL_CANN_COMPAT_850)
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLVC, CcuSchedAllToAllVCSoleMesh, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh1D);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVCSoleMesh, topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS;
    topo.maxTopoLevelNum = 1;
    topo.supportLevel0MeshTypes = MESH_TYPE_NOT_MESH | MESH_TYPE_SINGLE_DIE | MESH_TYPE_TWO_DIE_REGULAR;
    topo.isSupport2DieFullMesh = true; topo.isSupportLevel0PcieMix = true; topo.requireAllMeshConnected = true;
    topo.maxSupportRankSize = CCU_MESH_MAX_RANK_SIZE;
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* t) -> bool {
        if (t->level2UbRtp) {
            return false;
        }
        if (t->level0Topo == Level0Shape::MESH_1D_CLOS
            && (!t->level0PcieMix || !AutoSelectorBase::IsLayerAllConnetedWithTopo(t, 0, CommTopo::COMM_TOPO_1DMESH))) {
            return false;
        }
        return true;
    };);
#endif // !HCCL_CANN_COMPAT_850

#if !defined(HCCL_CANN_COMPAT_850)
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLV, CcuSchedAllToAllVSoleMesh2Die, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh2Die);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVSoleMesh2Die, topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D;
    topo.supportLevel0MeshTypes = MESH_TYPE_TWO_DIE_REGULAR; topo.isSupport2DieFullMesh = true;
    topo.maxTopoLevelNum = 1; topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* t) -> bool {
        return !t->level2UbRtp;
    };);
#endif // !HCCL_CANN_COMPAT_850

#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLV, CcuSchedAllToAllVSoleMeshMultiLink, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh1D2Die);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVSoleMeshMultiLink,
    topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_CLOS;
    topo.minTopoLevelNum = 1; topo.maxTopoLevelNum = TOPO_LEVEL_NUM_2; op.isSupportInplace = false;
    topo.maxSupportRankSize = CCU_MESH_MAX_RANK_SIZE;
    // 硬前提(强制指定/tuner均不可绕过): UBX机型(350L)由MultiJetty家族承接, 本算法排除
    // (机型为拓扑属性, 归硬检查, 与非V版 CcuSchedAllToAllSoleMeshMultiLink 同口径);
    // 链路形态与rank让位窗口(大rank场景由本算法承接), rank上限统一走CCU_MESH_MAX_RANK_SIZE
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* t) -> bool {
        // 硬前提(强制指定/tuner均不可绕过): 纯CLOS level0(960 POD CLOS双平面)layer0为
        // POD级单实例交换网时topoLevelNums可为1, 两die均有CLOS链路可达全部对端, 允许
        // 单层; MESH_1D必须两层拓扑(单层mesh如1dpod64单board内8p, 无跨board对端,
        // CLOS槽位无链路, 不支持);
        // 上游daa50f8a口径合并: UBX机型(350L)由MultiJetty家族承接本算法排除(机型为
        // 拓扑属性归硬检查, 与非V版同口径); level2UbRtp排除; rank让位窗口(大rank场景
        // 由本算法承接); rank上限与maxSupportRankSize重复不在谓词内重复
        if (t->level0Topo == Level0Shape::CLOS) {
            return !t->isUBX && !t->level2UbRtp && t->userRankSize > A2AV_CCU_RANK_THRESHOLD;
        }
        return !t->isUBX && !t->level2UbRtp && t->topoLevelNums >= TOPO_LEVEL_NUM_2
               && t->userRankSize > A2AV_CCU_RANK_THRESHOLD;
    };);
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLVC, CcuSchedAllToAllVCSoleMeshMultiLink, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh1D2Die);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVCSoleMeshMultiLink,
    topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D | LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_CLOS;
    topo.minTopoLevelNum = 1; topo.maxTopoLevelNum = TOPO_LEVEL_NUM_2; op.isSupportInplace = false;
    topo.maxSupportRankSize = CCU_MESH_MAX_RANK_SIZE;
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* t) -> bool {
        // 硬前提(同A2AV, 含上游daa50f8a迁移口径): CLOS level0允许单层; 其余形态要求
        // 两层拓扑; UBX/level2UbRtp排除, rank让位窗口(大rank场景由本算法承接)
        if (t->level0Topo == Level0Shape::CLOS) {
            return !t->isUBX && !t->level2UbRtp && t->userRankSize > A2AV_CCU_RANK_THRESHOLD;
        }
        return !t->isUBX && !t->level2UbRtp && t->topoLevelNums >= TOPO_LEVEL_NUM_2
               && t->userRankSize > A2AV_CCU_RANK_THRESHOLD;
    };);
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLV, CcuSchedAllToAllVSoleMeshMultiJetty, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh1D);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVSoleMeshMultiJetty, topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_MESH_1D;
    topo.maxTopoLevelNum = TOPO_LEVEL_NUM_2; topo.maxSupportRankSize = CCU_MESH_MAX_RANK_SIZE;
    op.unsupportedDataTypes = UNSUPPORTED_INT8_AND_64BIT; op.isSupportInplace = false;
    // 硬前提(强制指定/tuner均不可绕过): MESH_1D 需 UBX 机型(MultiJetty 链路仅 350L UBX 存在),
    // 原topoCustomCheck软策略会被HCCL_ALGO强制指定绕过, 导致非UBX拓扑误选后运行期失败
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* topo) -> bool {
        if (topo->level0Topo == Level0Shape::MESH_1D) {
            return topo->isUBX;
        } else {
            bool isEqual = false;
            AutoSelectorBase::CheckMeshNumEqualToClosNum(topo, isEqual);
            return !(isEqual && topo->userRankSize <= CONCURRENT_RANK_LIMIT);
        }
    };);
REGISTER_EXEC_V2(
    HcclCMDType::HCCL_CMD_ALLTOALLVC, CcuSchedAllToAllVCSoleMeshMultiJetty, InsAlltoAllVSoleExecutor, TopoMatchOneLevel,
    CcuTempAlltoAllVMesh1D);
REGISTER_ALG_ATTRS(
    CcuSchedAllToAllVCSoleMeshMultiJetty, topo.supportLevel0Topos = LEVEL0_TOPO_MESH_1D_CLOS | LEVEL0_TOPO_MESH_1D;
    topo.maxTopoLevelNum = TOPO_LEVEL_NUM_2; topo.maxSupportRankSize = CCU_MESH_MAX_RANK_SIZE;
    op.unsupportedDataTypes = UNSUPPORTED_INT8_AND_64BIT; op.isSupportInplace = false;
    // 硬前提同 V 侧: MESH_1D 需 UBX 机型, 软策略迁硬前提防止强制指定绕过
    topo.topoPrecondCheck = [](const TopoInfoWithNetLayerDetails* topo) -> bool {
        if (topo->level0Topo == Level0Shape::MESH_1D) {
            return topo->isUBX;
        } else {
            bool isEqual = false;
            AutoSelectorBase::CheckMeshNumEqualToClosNum(topo, isEqual);
            return !(isEqual && topo->userRankSize <= CONCURRENT_RANK_LIMIT);
        }
    };);
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
#endif
} // namespace ops_hccl

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 桩：reduce_parallel_nhrnhr_attrs_test 的最小链接符号集。
// 本目标编入真实 cost_model.cc（选路真过滤缝隙 CheckAlgoMatchTopoWithReason）与 wrap 直编的
// reduce_parallel_executor.cc attrs 注册闭包（executor 注册已置空，不实例化模板/执行器代码），
// 桩仅覆盖上述 TU 引用而目标未编入的生产自由函数/基类符号；运行期除默认值路径外不被 UT 触达
// （HcclGetHcclAlgo/GetEnv 供 alg_parse.cc 的 MarkHcclAlgoPriority 解析路径链接，默认空串
// 保持"用户未指定算法 / 环境变量未设置"语义）。CostModelManager 系符号由真实 cost_model.cc
// 提供，本桩不重复定义（区别于 test/ut/reduce 目标的哨兵桩）。

#include <cstdint>
#include <string>

#include "algo_name_mapper.h"
#include "auto_selector_base.h"
#include "executor_v2_base.h"
#include "hccl/hccl_res.h"
#include "op_common.h"
#include "tuner_setup.h"

namespace ops_hccl {
// wrap 内 AicpuReduceParallelMeshNHR / MultiJetty 及 CcuSched 系注册的 topoCustomCheck lambda
// 与 cost_model.cc 的 requireAllMeshConnected 门引用（auto_selector_base.cc 未编入本目标）
bool AutoSelectorBase::IsLayerAllConnetedWithTopo(
    const TopoInfoWithNetLayerDetails* topoInfo, const u32 netLayer, const CommTopo topoType)
{
    (void)topoInfo;
    (void)netLayer;
    (void)topoType;
    return true;
}

HcclResult AutoSelectorBase::CheckMeshNumEqualToClosNum(const TopoInfoWithNetLayerDetails* topoInfo, bool& isEqual)
{
    (void)topoInfo;
    isEqual = false;
    return HCCL_SUCCESS;
}

HcclResult
AutoSelectorBase::CheckClosNumMultipleOfMeshNum(const TopoInfoWithNetLayerDetails* topoInfo, bool& isMultiple)
{
    (void)topoInfo;
    isMultiple = false;
    return HCCL_SUCCESS;
}

u32 AutoSelectorBase::CalcFrameNum(const TopoInfoWithNetLayerDetails* topoInfo)
{
    (void)topoInfo;
    return 0;
}

// alg_parse.cc 的 MarkHcclAlgoPriority 引用（实现位于 comm 层，未编入本目标）
HcclResult HcclGetHcclAlgo(HcclComm comm, std::string& hcclAlgo)
{
    (void)comm;
    hcclAlgo.clear();
    return HCCL_SUCCESS;
}

std::string GetEnv(std::string idName)
{
    (void)idName;
    return std::string();
}

// cost_model.cc 的 InitModel 3D 名物化引用（algo_name_mapper.cc 未编入本目标）
AlgoNameMapper* AlgoNameMapper::Global()
{
    static AlgoNameMapper instance;
    return &instance;
}

void AlgoNameMapper::Init(const AllAlgos& allAlgos) { (void)allAlgos; }

bool AlgoNameMapper::Lookup(const char* algName, AlgoDims& dims) const
{
    (void)algName;
    dims.engineUser = "";
    dims.executorUser = "";
    dims.templateUser = "";
    return false;
}

// cost_model.cc 的 FilterByTopoAndCalibrate（GetAlgExec unique_ptr 虚析构）与 vtable 发射引用
// （executor_v2_base.cc 未编入本目标，仅首个非 inline 虚成员所在 TU 发射 vtable 所需集合）
InsCollAlgBase::InsCollAlgBase() = default;

InsCollAlgBase::~InsCollAlgBase() = default;

std::string InsCollAlgBase::Describe() const { return "UT attrs selection-gate executor base"; }

HcclResult InsCollAlgBase::FastLaunch(const OpParam& param, const CcuFastLaunchCtx* resCtx)
{
    (void)param;
    (void)resCtx;
    return HCCL_E_NOT_SUPPORT;
}

HcclResult InsCollAlgBase::RestoreChannelMap(
    const AlgResourceCtxSerializable& resCtx,
    std::vector<std::map<u32, std::vector<ChannelInfo>>>& rankIdToChannelInfo) const
{
    (void)resCtx;
    (void)rankIdToChannelInfo;
    return HCCL_E_NOT_SUPPORT;
}

HcclResult InsCollAlgBase::OrchestrateWithThread(
    const OpParam& param, const AlgResourceCtxSerializable& resCtx, ThreadHandle sendRecvThread)
{
    (void)param;
    (void)resCtx;
    (void)sendRecvThread;
    return HCCL_E_NOT_SUPPORT;
}
} // namespace ops_hccl

// cost_model.cc 的 FilterByTopoAndCalibrate / ApplyTopoPriority 引用（tuner_setup.cc 未编入
// 本目标；UT 环境 tuner 恒未加载，保持 needSoftPolicyCheck 软策略默认口径）
bool HcclTunerIsLoaded() { return false; }

// 声明见 hccl/hccl_res.h（实现位于资源层，未编入本目标；pairwise 桩同款）
HcclResult HcclGetHcclBuffer(HcclComm comm, void** buffer, uint64_t* size)
{
    (void)comm;
    if (buffer != nullptr) {
        *buffer = nullptr;
    }
    if (size != nullptr) {
        *size = 0;
    }
    return HCCL_SUCCESS;
}

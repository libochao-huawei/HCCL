/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 桩：ccu_frame_precond_attrs_test 的最小链接符号集。
// auto_selector_base.cc（含 CalcFrameNum / IsLayerAllConnetedWithTopo 等真实实现）已直接
// 编入本 UT 目标，无需重复桩。本文件仅补 alg_parse.cc 引用的符号（定义在
// op_common.cc / alg_env_config.cc，未编入本 UT 目标），返回空串 = "用户未指定算法 /
// 环境变量未设置"。本 UT 只断言 AG/RS parallel 注册的 topoPrecondCheck 框数门真值契约。

#include <string>
#include "auto_selector_base.h"
#include "op_common.h"
#include "hccl/hccl_res.h"

namespace ops_hccl {
HcclResult HcclGetHcclAlgo(HcclComm comm, std::string& hcclAlgo)
{
    (void)comm;
    hcclAlgo = "";
    return HCCL_SUCCESS;
}

std::string GetEnv(std::string idName)
{
    (void)idName;
    return "";
}

// auto_selector_base.cc 引用（定义在 op_common.cc / CANN 运行时，未编入本 UT 目标）。
// 本 UT 用例不触发其运行时调用，桩仅满足链接。
HcclResult CheckHostDPUOnly(HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool& hostDpuOnly)
{
    (void)comm;
    (void)topoInfo;
    hostDpuOnly = false;
    return HCCL_SUCCESS;
}

HcclResult CheckSupportNda(HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool& isSupportNda)
{
    (void)comm;
    (void)topoInfo;
    isSupportNda = false;
    return HCCL_SUCCESS;
}

const std::map<HcclCMDType, std::vector<HcclAlgoType>> GetExternalInputHcclAlgoConfigAllType() { return {}; }
} // namespace ops_hccl

HcclResult HcclGetDeviceType(HcclDevType& devType)
{
    devType = HcclDevType::DEV_TYPE_NOSOC;
    return HCCL_SUCCESS;
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "selection_stub.h"
#include "alg_env_config.h"
#include "dlhcomm_function.h"
#include "executor_v2_base.h"
#include "op_common.h"
#include "tuner_setup.h"
#include "hccl_sym_win_dl.h"

namespace {
bool tunerLoaded = false;
std::string algoConfig;
} // namespace

void SetSelectionTestConfig(bool loaded, const std::string& config)
{
    tunerLoaded = loaded;
    algoConfig = config;
}
bool HcclTunerIsLoaded() { return tunerLoaded; }

namespace ops_hccl {
std::string GetEnv(std::string) { return ""; }
HcclResult HcclGetHcclAlgo(HcclComm, std::string& config)
{
    config = algoConfig;
    return HCCL_SUCCESS;
}

// CostTable's order-preservation filter uses the non-strict environment fallback without loading HCOMM.
DlHcommFunction& DlHcommFunction::GetInstance()
{
    static DlHcommFunction instance;
    return instance;
}
DlHcommFunction::~DlHcommFunction() {}
const u8& GetExternalInputHcclDeterministic()
{
    static u8 deterministic = 0;
    return deterministic;
}
} // namespace ops_hccl

extern "C" HcclResult GetHcommVersion(int32_t* version)
{
    *version = 0;
    return HCCL_SUCCESS;
}
extern "C" HcclResult HcclGetHcclBuffer(HcclComm, void**, uint64_t*) { return HCCL_E_NOT_SUPPORT; }
extern "C" HcclResult GetSymWinRemoteMem(HcclCommSymWindow, size_t, uint32_t, void**) { return HCCL_E_NOT_SUPPORT; }

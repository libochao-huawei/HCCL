/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stream_capture.h"
#include "acl_base.h"
#include "acl_rt.h"
#include "error_codes/rt_error_codes.h"
#include "rt_external.h"
#include "log.h"

namespace ops_hccl {
namespace {
    // ops_hccl op层唯一aclmdlRICaptureGetInfo调用点（adapter_acl.cc另有同类实现），降级决策由各包装函数按自身契约解释
    struct CaptureQuery {
        aclError ret;
        aclmdlRICaptureStatus status;
        aclmdlRI model;
    };

    CaptureQuery QueryCaptureRaw(aclrtStream stream)
    {
        // nullptr（图编译期离线无runtime stream）不进入ACL，视为非捕获
        CaptureQuery q{ACL_SUCCESS, aclmdlRICaptureStatus::ACL_MODEL_RI_CAPTURE_STATUS_NONE, nullptr};
        if (stream == nullptr) {
            return q;
        }
        q.ret = aclmdlRICaptureGetInfo(stream, &q.status, &q.model);
        return q;
    }
} // namespace

bool IsStreamInCaptureMode(aclrtStream stream)
{
    CaptureQuery q = QueryCaptureRaw(stream);
    if (q.ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        return false;
    }
    if (q.ret != ACL_SUCCESS) {
        HCCL_ERROR("[%s] aclmdlRICaptureGetInfo fail, ret[%d]", __func__, q.ret);
        return false;
    }
    return q.status == aclmdlRICaptureStatus::ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE;
}

HcclResult GetCaptureState(aclrtStream stream, CaptureState& state, aclmdlRI& rtModel)
{
    state = CaptureState::INACTIVE;
    rtModel = nullptr;
    // fail-closed：入图链路空流属上游异常（合法空流场景由IsStreamInCaptureMode承担）
    CHK_PRT_RET(stream == nullptr, HCCL_ERROR("[%s]stream is nullptr, fail-closed.", __func__), HCCL_E_RUNTIME);
    CaptureQuery q = QueryCaptureRaw(stream);
    if (q.ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        state = CaptureState::NOT_SUPPORTED;
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        q.ret != ACL_SUCCESS, HCCL_ERROR("[%s]aclmdlRICaptureGetInfo fail. return[%d].", __func__, q.ret),
        HCCL_E_RUNTIME);
    if (q.status == aclmdlRICaptureStatus::ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE) {
        state = CaptureState::ACTIVE;
        rtModel = q.model;
    } else {
        // 原始状态留痕（NONE/INIT/INVALIDATED等折叠为INACTIVE前），供replay问题定位
        HCCL_INFO("[%s]captureStatus[%d] is not active.", __func__, q.status);
    }
    return HCCL_SUCCESS;
}

HcclResult AddStreamToCaptureModel(aclrtStream stream, aclmdlRI rtModel)
{
    rtError_t addRet = rtStreamAddToModel(stream, rtModel);
    CHK_PRT_RET(
        addRet != RT_ERROR_NONE, HCCL_ERROR("[%s]rtStreamAddToModel fail. return[%d].", __func__, addRet),
        HCCL_E_RUNTIME);
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

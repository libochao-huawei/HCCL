/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_HCCL_STREAM_CAPTURE_H
#define OPS_HCCL_STREAM_CAPTURE_H

#include "hccl.h"
#include "acl/acl_rt.h"

namespace ops_hccl {
/* RT capture公共单元（ACL查询+RT入图+log，无dlsym/op_common重依赖），UT打桩下沉到ACL/RT接口层 */
/* 捕获态判定（null安全）：空流合法（图编译期离线选路），查询失败/不支持均按非捕获 */
bool IsStreamInCaptureMode(aclrtStream stream);

/* capture查询三态：NOT_SUPPORTED接口不支持 / INACTIVE非捕获态 / ACTIVE捕获中（rtModel有效） */
enum class CaptureState { NOT_SUPPORTED, INACTIVE, ACTIVE };

/* 入图链路capture查询（fail-closed）：nullptr或GetInfo失败返回HCCL_E_RUNTIME；降级决策留痕由调用方按状态自理 */
HcclResult GetCaptureState(aclrtStream stream, CaptureState& state, aclmdlRI& rtModel);

/* 显式入图：rtStreamAddToModel失败映射HCCL_E_RUNTIME（幂等） */
HcclResult AddStreamToCaptureModel(aclrtStream stream, aclmdlRI rtModel);
} // namespace ops_hccl

#endif // OPS_HCCL_STREAM_CAPTURE_H

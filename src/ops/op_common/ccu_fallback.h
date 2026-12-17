/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CCU_FALLBACK_H
#define CCU_FALLBACK_H

#include "hccl.h"
#include "alg_param.h"
#include "topo_host.h"
#include "executor_v2_base.h"

namespace ops_hccl {
HcclResult CheckCcuResNegotiation(HcclComm comm, const OpParam& param, bool localResAvailable);

// 提取回退数据量指纹（count/dataType）：回退后的算法由 ReSelector 按当次数据量选出，
// 跨数据量直接复用会选错算法。变长算子（A2AV/VC、AGV、RSV、HALF_A2AV、batch）各 rank
// 数据量互不相同且 DataDes 联合体被指针字段覆盖，无全域一致的数据量（返回 false）；
// AllToAll 的 DataDes 联合体被 all2AllVDataDes 覆盖，实际数据量取 sendCounts[0]
// （各 rank 一致，与 alltoall selector 的数据量口径一致）。条目复用判定与写入见
// op_common.h 的 IsCcuFallbackCacheReusable / UpdateCcuFallbackCtx。
bool GetCcuFallbackDataFingerprint(const OpParam& param, u64& count, uint32_t& dataType);

HcclResult CheckCcuParamAndFallback(
    HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo, std::string& algName);
} // namespace ops_hccl

#endif // CCU_FALLBACK_H

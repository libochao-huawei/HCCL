/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_HCCL_ACLGRAPH_ZC_GATE_H
#define OPS_HCCL_ACLGRAPH_ZC_GATE_H

#include <string>
#include <hccl/hccl_types.h>
#include "inc/alg_param.h"

namespace ops_hccl {

struct DriverVersion {
    int major = 0;
    int minor = 0;
};

HcclResult ParseDriverVersion(const char* verStr, DriverVersion& out);

bool IsAclgraphZeroCopyDriverVersionSupported();

bool IsAclgraphZeroCopyDriverSupported(HcclComm comm);

// aclgraph 零拷贝 seq 分配：按匹配流原则生成 ctx tag，并在 comm 级 engine ctx 中递增取号
std::string MakeAclgraphSeqCtxTag(const OpParam& param, u32 userRank);
HcclResult AllocAclgraphSeq(HcclComm comm, const std::string& ctxTag, u32& seq);

} // namespace ops_hccl

#endif // OPS_HCCL_ACLGRAPH_ZC_GATE_H

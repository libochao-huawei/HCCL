/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NHR_NDA_TEST_ACCESS_H
#define NHR_NDA_TEST_ACCESS_H

#include "nhr_test_access.h"

#include "ins_temp_reduce_scatter_nhr_nda.h"
#include "ins_temp_reduce_scatter_nhr_nda_inter.h"

namespace nhr_ut {
using namespace ops_hccl;

// 框间 NDA 下发的桩记录
struct NdaWriteCall {
    ThreadHandle thread = 0;
    u32 txRemoteRank = 0;
    u32 rxRemoteRank = 0;
    std::vector<DataSlice> txSrcSlices;
    std::vector<DataSlice> txDstSlices;
    std::vector<DataSlice> rxSrcSlices;
    std::vector<DataSlice> rxDstSlices;
};

std::vector<NdaWriteCall>& NdaWriteCalls();

// LocalReduce 桩记录
struct ReduceCall {
    ThreadHandle thread = 0;
    DataSlice srcSlice{nullptr, 0, 0, 0};
    DataSlice dstSlice{nullptr, 0, 0, 0};
    HcclDataType dataType = HCCL_DATA_TYPE_RESERVED;
    HcclReduceOp reduceOp = HCCL_REDUCE_SUM;
};

std::vector<ReduceCall>& ReduceCalls();

void SetSendRecvWriteResult(HcclResult result);

} // namespace nhr_ut

#endif // NHR_NDA_TEST_ACCESS_H

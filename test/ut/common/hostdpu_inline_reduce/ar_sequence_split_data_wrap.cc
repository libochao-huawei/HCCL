/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 编入生产 InsV2AllReduceSequenceExecutor 以暴露 SplitData，屏蔽注册宏避免重复实例。

#include "alg_attrs_registry.h"
#include "coll_alg_v2_exec_registry.h"

#undef REGISTER_EXECUTOR_BY_FOUR_TEMPS
#define REGISTER_EXECUTOR_BY_FOUR_TEMPS(...)

#undef REGISTER_ALG_ATTRS
#define REGISTER_ALG_ATTRS(algoName, ...)

#include "ins_v2_all_reduce_sequence_executor.cc"

namespace {

using NhrSplitExec = ops_hccl::InsV2AllReduceSequenceExecutor<
    ops_hccl::TopoMatchTwoLevel, ops_hccl::InsTempReduceScatterNHR, ops_hccl::InsTempReduceScatterNHRNDAInter,
    ops_hccl::InsTempAllGatherNhrNdaInter, ops_hccl::InsTempAllGatherNHR>;
using MeshSplitExec = ops_hccl::InsV2AllReduceSequenceExecutor<
    ops_hccl::TopoMatchTwoLevel, ops_hccl::InsTempReduceScatterMesh1DIntra, ops_hccl::InsTempReduceScatterNHRNDAInter,
    ops_hccl::InsTempAllGatherNhrNdaInter, ops_hccl::InsTempAllGatherMesh1dIntra>;

template <typename Exec>
HcclResult SplitDataWithTypeSize(u64 dataTypeSize, u64 dataCount, u64 rankSize, ops_hccl::TemplateDataParams& params)
{
    alignas(Exec) unsigned char storage[sizeof(Exec)]{};
    auto* exec = reinterpret_cast<Exec*>(storage);
    exec->dataTypeSize_ = dataTypeSize;
    return exec->SplitData(dataCount, rankSize, params);
}

} // namespace

HcclResult ArSequenceSplitDataNhr(u64 dataTypeSize, u64 dataCount, u64 rankSize, ops_hccl::TemplateDataParams& params)
{
    return SplitDataWithTypeSize<NhrSplitExec>(dataTypeSize, dataCount, rankSize, params);
}

HcclResult ArSequenceSplitDataMesh(u64 dataTypeSize, u64 dataCount, u64 rankSize, ops_hccl::TemplateDataParams& params)
{
    return SplitDataWithTypeSize<MeshSplitExec>(dataTypeSize, dataCount, rankSize, params);
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_V2_BROADCAST_PARALLEL_EXECUTOR_UTILS_H
#define HCCL_V2_BROADCAST_PARALLEL_EXECUTOR_UTILS_H

#include <map>
#include <vector>
#include "alg_param.h"
#include "channel.h"

namespace ops_hccl {
namespace broadcast_parallel_executor {

    // 执行期的子模板链路校准(框内、框间子模板共用)：分组内 rank 数大于 1 时按执行期恢复出的链路刷新
    // 子模板的通道数，使线程数与资源阶段(按真实链路数申请)一致；退化成单 rank 的分组没有组内链路，
    // 不校准；多 rank 分组的链路为空属于链路恢复异常，由 SetchannelsPerRank 报错传出。这里不下发
    // 全域一致切分下限：子模板只覆盖一个层级的分组，同一分组内各对端链路数相同，不出现需要钳制的布局
    template <typename AlgTemplate>
    inline HcclResult CalibrateChannelsByLinks(
        AlgTemplate& algTemplate, u32 localRankSize, const std::map<u32, std::vector<ChannelInfo>>& links)
    {
        if (localRankSize > 1) {
            return algTemplate.SetchannelsPerRank(links);
        }
        return HCCL_SUCCESS;
    }

} // namespace broadcast_parallel_executor
} // namespace ops_hccl

#endif // HCCL_V2_BROADCAST_PARALLEL_EXECUTOR_UTILS_H

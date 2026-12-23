/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ALL_REDUCE_CLOS_TEST_TEMPLATES_H
#define ALL_REDUCE_CLOS_TEST_TEMPLATES_H

#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#include "alg_param.h"
#include "alg_v2_template_base.h"
#include "channel.h"
#include "cost_model.h"

namespace all_reduce_clos_ut {
using namespace ops_hccl;

inline int g_setCalls[4] = {0, 0, 0, 0};
inline int g_kernelCalls[4] = {0, 0, 0, 0};
inline int g_setChannelSizes[4] = {-1, -1, -1, -1};

inline void ResetCounters()
{
    for (int i = 0; i < 4; ++i) {
        g_setCalls[i] = 0;
        g_kernelCalls[i] = 0;
        g_setChannelSizes[i] = -1;
    }
}

template <int Role>
class FakeTemplate {
public:
    FakeTemplate(const OpParam& param, u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    {
        (void)param;
        (void)rankId;
        (void)subCommRanks;
    }

    static std::vector<CostModelParam> CalcCostCoeff(CalcCostCoeffParam param)
    {
        (void)param;
        return {};
    }

    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest)
    {
        (void)comm;
        (void)param;
        (void)topoInfo;
        (void)resourceRequest;
        return HCCL_SUCCESS;
    }

    HcclResult SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels)
    {
        g_setCalls[Role] += 1;
        g_setChannelSizes[Role] = static_cast<int>(channels.size());
        return HCCL_SUCCESS;
    }

    HcclResult KernelRun(const OpParam& param, const TemplateDataParams& params, TemplateResource& resource)
    {
        (void)param;
        (void)resource;
        g_kernelCalls[Role] += 1;
        if constexpr (Role == 0 || Role == 3) {
            if (params.buffInfo.inputPtr == nullptr || params.buffInfo.outputPtr == nullptr || params.sliceSize == 0) {
                return HCCL_SUCCESS;
            }
            const auto* src = static_cast<const uint8_t*>(params.buffInfo.inputPtr) + params.buffInfo.inBuffBaseOff;
            auto* dst = static_cast<uint8_t*>(params.buffInfo.outputPtr) + params.buffInfo.outBuffBaseOff;
            std::memcpy(dst, src, params.sliceSize);
        }
        return HCCL_SUCCESS;
    }
};

class FakeTopoMatch {
public:
    HcclResult MatchTopo(
        TopoInfoWithNetLayerDetails* topoInfo, AlgHierarchyInfoForAllLevel& algHierarchyInfo, const AlgAttrs& algAttrs)
    {
        (void)topoInfo;
        (void)algHierarchyInfo;
        (void)algAttrs;
        return HCCL_SUCCESS;
    }
};
} // namespace all_reduce_clos_ut

#endif // ALL_REDUCE_CLOS_TEST_TEMPLATES_H

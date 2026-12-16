/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_HDD_K_COST_MODEL_H
#define HCCL_HDD_K_COST_MODEL_H

#include <cstdint>
#include <vector>

namespace ops_hccl_experimental {
namespace detail {
    // Internal cost evaluator; callers provide 0 <= k <= nFactor.
    class HddKCostModel {
    public:
        HddKCostModel(std::uint32_t nFactor, std::uint64_t inputSizeBytes, std::uint32_t podDimension);
        float Estimate(std::uint32_t k) const;

    private:
        std::uint32_t nFactor_;
        std::uint64_t inputSizeBytes_;
        std::uint32_t podDimension_;
        std::vector<float> utilization_;
    };
} // namespace detail
} // namespace ops_hccl_experimental

#endif

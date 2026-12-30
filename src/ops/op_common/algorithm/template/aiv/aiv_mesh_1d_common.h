/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_MESH_1D_COMMON_H
#define AIV_MESH_1D_COMMON_H

#include <cstdint>

#if defined(AIV_MESH_HOST_SIDE)
#define AIV_MESH_INLINE inline
#else
#define AIV_MESH_INLINE __aicore__ inline
#endif

constexpr uint32_t BR_CTRL_CORE_LIMIT_RANK_SIZE = 64;
constexpr uint32_t BR_BIGDATA_RANK_SIZE = 8;

enum class AivBroadcastPath {
    CTRL_CORE,
    BIG_DATA,
    PROCESS,
};

// 控核门限按卡数分档：32卡及以上32MB，16卡及以上4MB，其余2MB
AIV_MESH_INLINE uint64_t GetBrDataLimit(uint32_t rankSize)
{
    if (rankSize >= 32U) {
        return 32ULL * 1024ULL * 1024ULL;
    }
    if (rankSize >= 16U) {
        return 4ULL * 1024ULL * 1024ULL;
    }
    return 2ULL * 1024ULL * 1024ULL;
}

AIV_MESH_INLINE AivBroadcastPath SelectAivBroadcastPath(uint64_t dataSize, uint32_t rankSize, uint32_t numBlocks)
{
    const uint64_t dataLimit = GetBrDataLimit(rankSize);
    if (numBlocks < rankSize || (dataSize <= dataLimit && rankSize <= BR_CTRL_CORE_LIMIT_RANK_SIZE)) {
        return AivBroadcastPath::CTRL_CORE;
    }
    if (dataSize >= dataLimit && rankSize > BR_BIGDATA_RANK_SIZE) {
        return AivBroadcastPath::BIG_DATA;
    }
    return AivBroadcastPath::PROCESS;
}

AIV_MESH_INLINE uint32_t
CalcBroadcastNumBlocks(uint64_t dataSize, uint32_t rankSize, uint32_t numBlocksLimit, bool isDualDieEqualLink)
{
    if (numBlocksLimit == 0 || rankSize == 0) {
        return 0;
    }
    const AivBroadcastPath path = SelectAivBroadcastPath(dataSize, rankSize, numBlocksLimit);
    if (path == AivBroadcastPath::CTRL_CORE) {
        return numBlocksLimit < rankSize ? numBlocksLimit : rankSize;
    }
    if (path == AivBroadcastPath::BIG_DATA || isDualDieEqualLink) {
        return numBlocksLimit / rankSize * rankSize;
    }
    const uint32_t coreNumPerRank = 2U * rankSize > numBlocksLimit ? 1U : 2U;
    const uint32_t maxBlocks = coreNumPerRank * rankSize;
    return numBlocksLimit < maxBlocks ? numBlocksLimit : maxBlocks;
}

AIV_MESH_INLINE uint32_t CalcScatterNumBlocks(uint32_t rankSize, uint32_t numBlocksLimit, bool isDualDieEqualLink)
{
    if (numBlocksLimit == 0 || rankSize == 0) {
        return 0;
    }
    if (isDualDieEqualLink) {
        return numBlocksLimit;
    }
    return numBlocksLimit < rankSize ? numBlocksLimit : rankSize;
}

#undef AIV_MESH_INLINE

#endif

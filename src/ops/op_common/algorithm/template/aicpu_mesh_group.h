/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_MESH_GROUP_H
#define AICPU_MESH_GROUP_H

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ops_hccl {
// AICPU Mesh 通用的单轮对端数上限，供 AlltoAll、AllGather、Gather 和 ReduceScatter 共用。
const uint32_t AICPU_MESH_MAX_PEERS_PER_ROUND = 16;

// 计算本 rank 在指定轮次要通信的对端，roundIdx 从 0 开始，每轮最多 16 个对端。
// ranks 是各 rank 共用的完整子通信域有序列表，myIndex 是本 rank 在其中的下标。
// 按列表下标的环形距离配对，保证通信两端落在同一轮。
// selectedRanks 非空指针时，只保留其中的对端，筛选不改变对端原有的轮次。
inline std::vector<uint32_t> CalcAicpuMeshRoundPeers(
    const std::vector<uint32_t>& ranks, uint32_t myIndex, uint32_t roundIdx,
    const std::vector<uint32_t>* selectedRanks = nullptr)
{
    const uint64_t rankSize = ranks.size();
    if (rankSize <= 1 || myIndex >= rankSize) {
        return {};
    }
    const uint64_t concurrentSize = std::min<uint64_t>(AICPU_MESH_MAX_PEERS_PER_ROUND, rankSize - 1);
    const uint64_t pairsPerRound = (concurrentSize + 1) / 2;
    const uint64_t firstDistance = static_cast<uint64_t>(roundIdx) * pairsPerRound + 1;
    const uint64_t endDistance = std::min(firstDistance + pairsPerRound, rankSize / 2 + 1);
    std::vector<uint32_t> peers;
    for (uint64_t distance = firstDistance; distance < endDistance; ++distance) {
        const uint64_t left = (myIndex + rankSize - distance) % rankSize;
        const uint64_t right = (myIndex + distance) % rankSize;
        peers.push_back(ranks[left]);
        if (left != right) {
            peers.push_back(ranks[right]);
        }
    }
    if (selectedRanks != nullptr) {
        peers.erase(
            std::remove_if(
                peers.begin(), peers.end(),
                [selectedRanks](uint32_t peer) {
                    return std::find(selectedRanks->begin(), selectedRanks->end(), peer) == selectedRanks->end();
                }),
            peers.end());
    }
    return peers;
}
} // namespace ops_hccl

#endif // AICPU_MESH_GROUP_H

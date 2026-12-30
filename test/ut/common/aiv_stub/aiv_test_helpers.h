/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIV_STUB_TEST_HELPERS_H
#define AIV_STUB_TEST_HELPERS_H

#include <gtest/gtest.h>
#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

namespace AIV_STUB_NS {
using FlagKey = std::tuple<uint32_t, uint64_t, int32_t>;

struct CopyRegionSpec {
    uint32_t ranks = 0;
    uint32_t root = 0;
    uint64_t rootInputBegin = 0;
    uint64_t rootInputBytes = 0;
    uint64_t outputBase = 0;
    uint64_t shardBytes = 0;
};

inline bool RangeIn(uint64_t addr, uint64_t bytes, uint64_t begin, uint64_t end)
{
    return addr >= begin && addr <= end && bytes <= end - addr;
}

inline bool RangeInAnyRank(uint64_t addr, uint64_t bytes, uint64_t base, uint32_t ranks, uint64_t span)
{
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        const uint64_t begin = Address(base, rank);
        if (RangeIn(addr, bytes, begin, begin + span)) {
            return true;
        }
    }
    return false;
}

// 校验每个 rank 的输出区域被本次 kernel 完整且不重不漏地覆盖。
inline void CheckOutputTiling(const std::vector<Trace>& traces, uint32_t ranks, uint64_t outputBase, uint64_t lenBytes)
{
    for (uint32_t rank = 0; rank < ranks; ++rank) {
        const uint64_t base = Address(outputBase, rank);
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        for (const auto& trace : traces) {
            if (trace.rank != rank) {
                continue;
            }
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY || event.bytes == 0) {
                    continue;
                }
                if (event.destination < base || event.destination >= base + lenBytes) {
                    continue;
                }
                EXPECT_LE(event.destination + event.bytes, base + lenBytes) << "output write exceeds its shard";
                ranges.emplace_back(event.destination - base, event.destination - base + event.bytes);
            }
        }
        std::sort(ranges.begin(), ranges.end());
        ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
        uint64_t expect = 0;
        for (const auto& range : ranges) {
            EXPECT_EQ(range.first, expect) << "rank[" << rank << "] output has a gap or overlap";
            expect = range.second;
        }
        EXPECT_EQ(expect, lenBytes) << "rank[" << rank << "] output is not fully written";
    }
}

// 按依赖顺序推进所有核的事件流：只有{目标rank,槽位,tag}已被记录过的 WaitFlag 才放行，借此识别死锁与配对缺失。
inline void ResolveFlagDependencies(
    const std::vector<Trace>& traces, uint32_t ranks, std::map<FlagKey, uint32_t>* writers = nullptr,
    std::map<FlagKey, uint32_t>* readers = nullptr)
{
    std::map<FlagKey, uint32_t> localWriters;
    std::map<FlagKey, uint32_t> localReaders;
    auto& writerCounts = writers != nullptr ? *writers : localWriters;
    auto& readerCounts = readers != nullptr ? *readers : localReaders;
    std::set<FlagKey> recorded;
    std::vector<size_t> positions(traces.size(), 0);
    size_t remaining = 0;
    for (const auto& trace : traces) {
        remaining += trace.events.size();
    }
    while (remaining != 0) {
        bool progressed = false;
        for (size_t index = 0; index < traces.size(); ++index) {
            const auto& trace = traces[index];
            if (positions[index] == trace.events.size()) {
                continue;
            }
            const auto& event = trace.events[positions[index]];
            const FlagKey key{event.target, event.slot, event.tag};
            if (event.kind == EventKind::WAIT) {
                if (recorded.count(key) == 0) {
                    continue;
                }
                ++readerCounts[key];
            } else if (event.kind == EventKind::RECORD) {
                EXPECT_LT(event.target, ranks) << "record targets a rank outside the group";
                EXPECT_EQ(++writerCounts[key], 1u) << "the same {rank, slot, tag} flag is published twice";
                recorded.insert(key);
            }
            ++positions[index];
            --remaining;
            progressed = true;
        }
        ASSERT_TRUE(progressed) << "unmatched flag dependencies would deadlock the kernel";
    }
}

inline void CheckCopyRegions(const std::vector<Trace>& traces, const CopyRegionSpec& spec)
{
    const uint64_t rootInputEnd = spec.rootInputBegin + spec.rootInputBytes;
    for (const auto& trace : traces) {
        const uint64_t myOutput = Address(spec.outputBase, trace.rank);
        for (const auto& event : trace.events) {
            if (event.kind != EventKind::COPY || event.bytes == 0) {
                continue;
            }
            const bool fromInput = RangeIn(event.source, event.bytes, spec.rootInputBegin, rootInputEnd);
            const bool fromCcl = RangeInAnyRank(event.source, event.bytes, CCL_BASE, spec.ranks, spec.shardBytes);
            EXPECT_TRUE(fromInput || fromCcl)
                << "copy from an address outside the rank input/ccl buffers: " << event.source;
            if (fromInput) {
                EXPECT_EQ(trace.rank, spec.root) << "only root may read the input buffer";
            }
            const bool toCcl = RangeInAnyRank(event.destination, event.bytes, CCL_BASE, spec.ranks, spec.shardBytes);
            const bool toOutput = RangeIn(event.destination, event.bytes, myOutput, myOutput + spec.shardBytes);
            EXPECT_TRUE(toCcl || toOutput)
                << "copy to an address outside the ccl buffers/output: " << event.destination;
        }
    }
}
} // namespace AIV_STUB_NS

#endif

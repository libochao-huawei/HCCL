/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <map>
#include <tuple>
#include <utility>
#include <vector>
#include "aiv_broadcast_mesh_1d.h"
#include "aiv_mesh_1d_common.h"
#include "aiv_test_helpers.h"

namespace broadcast_aiv_test {
namespace {

    constexpr uint64_t ELEM_BYTES = sizeof(uint32_t);

    struct Config {
        uint32_t ranks = 4;
        uint32_t blocks = 56;
        uint32_t root = 0;
        uint64_t len = 0;
    };

    enum class BroadcastPath { CTRL_CORE, PROCESS, BIG_DATA };

    BroadcastPath ExpectedPath(const Config& cfg)
    {
        const ops_hccl::AivBroadcastPath path
            = ops_hccl::SelectAivBroadcastPath(cfg.len * ELEM_BYTES, cfg.ranks, cfg.blocks);
        if (path == ops_hccl::AivBroadcastPath::CTRL_CORE) {
            return BroadcastPath::CTRL_CORE;
        }
        if (path == ops_hccl::AivBroadcastPath::BIG_DATA) {
            return BroadcastPath::BIG_DATA;
        }
        return BroadcastPath::PROCESS;
    }

    // 在 CPU 上逐 rank、逐核执行 Broadcast kernel 入口（in-place：input == output）
    template <typename T>
    std::vector<Trace> RunBroadcast(const Config& cfg)
    {
        std::vector<Trace> traces;
        traces.reserve(cfg.ranks * cfg.blocks);
        const uint64_t stride = cfg.len * sizeof(T);
        for (uint32_t rank = 0; rank < cfg.ranks; ++rank) {
            for (uint32_t block = 0; block < cfg.blocks; ++block) {
                traces.push_back(Trace{rank, block});
                currentTrace = &traces.back();
                const uint64_t ioAddr = Address(INPUT_BASE, rank);
                AivBroadcastV2Mesh1D<T>(
                    nullptr, ioAddr, ioAddr, rank, 0, cfg.ranks, cfg.len, 4, 0, cfg.root, 1, stride, stride, 1, 0, 0,
                    cfg.blocks, true, nullptr, nullptr, nullptr, 0, false, false, 0, 0);
            }
        }
        currentTrace = nullptr;
        return traces;
    }

    std::vector<Event> CollectCopies(const Trace& trace)
    {
        std::vector<Event> copies;
        for (const auto& event : trace.events) {
            if (event.kind == EventKind::COPY && event.bytes > 0) {
                copies.push_back(event);
            }
        }
        return copies;
    }

    void ExpectCopyAt(
        const std::vector<Event>& copies, size_t& index, uint64_t source, uint64_t destination, uint64_t bytes,
        const char* label)
    {
        if (index >= copies.size()) {
            ADD_FAILURE() << "missing " << label << " copy";
            ++index;
            return;
        }
        EXPECT_EQ(copies[index].source, source) << label << " copy source mismatch";
        EXPECT_EQ(copies[index].destination, destination) << label << " copy destination mismatch";
        EXPECT_EQ(copies[index].bytes, bytes) << label << " copy size mismatch";
        ++index;
    }

    // ProcessCtrlCore 路径的精确拷贝映射：root 按 peerRank 搬运到 gmIn，各 rank 再从 gmIn 回填本卡 in-place 输出。
    void CheckCtrlCoreCopies(const std::vector<Trace>& traces, const Config& cfg)
    {
        const uint32_t ranks = cfg.ranks;
        const uint64_t dataPerRank = cfg.len / ranks;
        const uint64_t rankNumPerCore = (static_cast<uint64_t>(ranks) + cfg.blocks - 1) / cfg.blocks;
        const uint64_t rootInput = Address(INPUT_BASE, cfg.root);
        for (const auto& trace : traces) {
            const auto copies = CollectCopies(trace);
            size_t index = 0;
            if (trace.rank == cfg.root) {
                for (uint64_t i = 0; i < rankNumPerCore; ++i) {
                    const uint64_t peerRank = static_cast<uint64_t>(trace.block) * rankNumPerCore + i;
                    if (peerRank >= ranks) {
                        break;
                    }
                    const uint64_t count
                        = (peerRank == ranks - 1) ? (cfg.len - (ranks - 1) * dataPerRank) : dataPerRank;
                    if (count == 0) {
                        continue;
                    }
                    ExpectCopyAt(
                        copies, index, rootInput + peerRank * dataPerRank * ELEM_BYTES,
                        Address(CCL_BASE, static_cast<uint32_t>(peerRank)), count * ELEM_BYTES, "ctrl-core scatter");
                }
            }
            for (uint64_t i = 0; i < rankNumPerCore; ++i) {
                const uint64_t peerRank = static_cast<uint64_t>(trace.block) * rankNumPerCore + i;
                if (peerRank >= ranks) {
                    break;
                }
                const uint64_t count = (peerRank == ranks - 1) ? (cfg.len - (ranks - 1) * dataPerRank) : dataPerRank;
                if (count == 0) {
                    continue;
                }
                ExpectCopyAt(
                    copies, index, Address(CCL_BASE, static_cast<uint32_t>(peerRank)),
                    Address(INPUT_BASE, trace.rank) + peerRank * dataPerRank * ELEM_BYTES, count * ELEM_BYTES,
                    "ctrl-core allgather");
            }
            EXPECT_EQ(index, copies.size()) << "unexpected extra copy in ctrl-core path";
        }
    }

    struct CopyWindow {
        uint32_t peer = 0;
        uint64_t offset = 0;
        uint64_t bytes = 0;
    };

    bool
    LocateCclWindow(uint64_t addr, uint64_t bytes, uint32_t ranks, uint64_t lenBytes, uint32_t& peer, uint64_t& offset)
    {
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            const uint64_t base = Address(CCL_BASE, rank);
            if (RangeIn(addr, bytes, base, base + lenBytes)) {
                peer = rank;
                offset = addr - base;
                return true;
            }
        }
        return false;
    }

    void CheckContiguous(std::vector<CopyWindow> windows, const char* label)
    {
        if (windows.empty()) {
            ADD_FAILURE() << label << " is empty";
            return;
        }
        std::sort(windows.begin(), windows.end(), [](const CopyWindow& lhs, const CopyWindow& rhs) {
            return lhs.offset < rhs.offset;
        });
        uint64_t expect = windows.front().offset;
        for (const auto& window : windows) {
            EXPECT_EQ(window.offset, expect) << label << " has a gap or overlap";
            expect = window.offset + window.bytes;
        }
    }

    void CheckCoverage(std::vector<CopyWindow> windows, uint64_t lenBytes, const char* label)
    {
        if (windows.empty()) {
            ADD_FAILURE() << label << " is empty";
            return;
        }
        std::sort(windows.begin(), windows.end(), [](const CopyWindow& lhs, const CopyWindow& rhs) {
            return lhs.offset < rhs.offset;
        });
        uint64_t expect = 0;
        for (const auto& window : windows) {
            EXPECT_EQ(window.offset, expect) << label << " has a gap or overlap";
            expect = window.offset + window.bytes;
        }
        EXPECT_EQ(expect, lenBytes) << label << " is not fully covered";
    }

    // 按 Trace 结构校验 Process 路径的切分覆盖与跨 rank 一致性，不复用生产切分公式。
    void CheckProcessCopies(const std::vector<Trace>& traces, const Config& cfg)
    {
        const uint32_t ranks = cfg.ranks;
        const uint64_t lenBytes = cfg.len * ELEM_BYTES;
        const uint64_t rootInput = Address(INPUT_BASE, cfg.root);
        std::vector<CopyWindow> scatterWindows;
        std::vector<std::vector<CopyWindow>> gatherWindows(ranks);
        for (const auto& trace : traces) {
            const auto copies = CollectCopies(trace);
            if (copies.empty()) {
                ADD_FAILURE() << "unexpected core without copies";
                continue;
            }
            if (trace.rank == cfg.root) {
                ASSERT_EQ(copies.size(), 2u) << "root active core must scatter then allgather";
                const auto& scatter = copies[0];
                EXPECT_TRUE(RangeIn(scatter.source, scatter.bytes, rootInput, rootInput + lenBytes))
                    << "root scatter source must be in root input";
                const uint64_t rootOffset = scatter.source - rootInput;
                uint32_t peer = 0;
                uint64_t dstOffset = 0;
                EXPECT_TRUE(LocateCclWindow(scatter.destination, scatter.bytes, ranks, lenBytes, peer, dstOffset))
                    << "root scatter destination must be in a ccl slice";
                EXPECT_EQ(dstOffset, rootOffset) << "root scatter destination offset mismatch";
                scatterWindows.push_back(CopyWindow{peer, rootOffset, scatter.bytes});

                const auto& gather = copies[1];
                EXPECT_EQ(gather.source, scatter.destination) << "root allgather must read the scatter destination";
                EXPECT_EQ(gather.destination, Address(INPUT_BASE, trace.rank) + rootOffset)
                    << "root allgather destination offset mismatch";
                EXPECT_EQ(gather.bytes, scatter.bytes) << "root allgather size mismatch";
                gatherWindows[trace.rank].push_back(CopyWindow{peer, rootOffset, gather.bytes});
                continue;
            }
            ASSERT_EQ(copies.size(), 1u) << "non-root active core must only allgather";
            const auto& gather = copies[0];
            uint32_t peer = 0;
            uint64_t srcOffset = 0;
            EXPECT_TRUE(LocateCclWindow(gather.source, gather.bytes, ranks, lenBytes, peer, srcOffset))
                << "allgather source must be in a ccl slice";
            EXPECT_EQ(gather.destination, Address(INPUT_BASE, trace.rank) + srcOffset)
                << "allgather destination offset mismatch";
            gatherWindows[trace.rank].push_back(CopyWindow{peer, srcOffset, gather.bytes});
        }

        CheckCoverage(scatterWindows, lenBytes, "root scatter input coverage");
        std::map<uint32_t, std::vector<CopyWindow>> scatterByPeer;
        for (const auto& window : scatterWindows) {
            scatterByPeer[window.peer].push_back(window);
        }
        for (const auto& entry : scatterByPeer) {
            CheckContiguous(entry.second, "root scatter per-peer coverage");
        }
        auto expectedGather = scatterWindows;
        std::sort(expectedGather.begin(), expectedGather.end(), [](const CopyWindow& lhs, const CopyWindow& rhs) {
            if (lhs.peer != rhs.peer) {
                return lhs.peer < rhs.peer;
            }
            return lhs.offset < rhs.offset;
        });
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            CheckCoverage(gatherWindows[rank], lenBytes, "allgather output coverage");
            auto actualGather = gatherWindows[rank];
            std::sort(actualGather.begin(), actualGather.end(), [](const CopyWindow& lhs, const CopyWindow& rhs) {
                if (lhs.peer != rhs.peer) {
                    return lhs.peer < rhs.peer;
                }
                return lhs.offset < rhs.offset;
            });
            ASSERT_EQ(actualGather.size(), expectedGather.size()) << "allgather window count mismatch";
            for (size_t index = 0; index < actualGather.size(); ++index) {
                EXPECT_EQ(actualGather[index].peer, expectedGather[index].peer) << "allgather peer mismatch";
                EXPECT_EQ(actualGather[index].offset, expectedGather[index].offset) << "allgather offset mismatch";
                EXPECT_EQ(actualGather[index].bytes, expectedGather[index].bytes) << "allgather bytes mismatch";
            }
        }
    }

    void CheckFlagSlots(const std::vector<Trace>& traces, uint64_t maxSlot)
    {
        for (const auto& trace : traces) {
            for (const auto& event : trace.events) {
                if (event.kind != EventKind::COPY) {
                    EXPECT_LT(event.slot, maxSlot) << "flag slot exceeds the layout budget";
                }
            }
        }
    }

    void CheckBigDataCopies(const std::vector<Trace>& traces, const Config& cfg)
    {
        const uint32_t ranks = cfg.ranks;
        const uint64_t lenBytes = cfg.len * ELEM_BYTES;
        const uint64_t rootInput = Address(INPUT_BASE, cfg.root);
        const uint64_t rootCcl = Address(CCL_BASE, cfg.root);
        std::vector<CopyWindow> rootScatterWindows;
        std::vector<std::vector<CopyWindow>> outputWindows(ranks);
        for (const auto& trace : traces) {
            const auto copies = CollectCopies(trace);
            if (trace.rank == cfg.root) {
                ASSERT_EQ(copies.size(), 1u) << "root active core must scatter once";
                const auto& scatter = copies[0];
                EXPECT_TRUE(RangeIn(scatter.source, scatter.bytes, rootInput, rootInput + lenBytes));
                EXPECT_TRUE(RangeIn(scatter.destination, scatter.bytes, rootCcl, rootCcl + lenBytes));
                const uint64_t srcOffset = scatter.source - rootInput;
                EXPECT_EQ(scatter.destination - rootCcl, srcOffset);
                rootScatterWindows.push_back(CopyWindow{0, srcOffset, scatter.bytes});
                continue;
            }
            ASSERT_EQ(copies.size(), 2u) << "non-root active core must read then gather";
            const uint64_t ownCcl = Address(CCL_BASE, trace.rank);
            const auto& read = copies[0];
            EXPECT_TRUE(RangeIn(read.source, read.bytes, rootCcl, rootCcl + lenBytes));
            EXPECT_TRUE(RangeIn(read.destination, read.bytes, ownCcl, ownCcl + lenBytes));
            EXPECT_EQ(read.source - rootCcl, read.destination - ownCcl);
            const auto& gather = copies[1];
            uint32_t peer = 0;
            uint64_t srcOffset = 0;
            EXPECT_TRUE(LocateCclWindow(gather.source, gather.bytes, ranks, lenBytes, peer, srcOffset));
            const uint64_t ownInput = Address(INPUT_BASE, trace.rank);
            EXPECT_TRUE(RangeIn(gather.destination, gather.bytes, ownInput, ownInput + lenBytes));
            const uint64_t dstOffset = gather.destination - ownInput;
            EXPECT_EQ(dstOffset, srcOffset);
            outputWindows[trace.rank].push_back(CopyWindow{peer, dstOffset, gather.bytes});
        }
        CheckCoverage(rootScatterWindows, lenBytes, "bigdata root scatter root-ccl coverage");
        for (uint32_t rank = 0; rank < ranks; ++rank) {
            if (rank == cfg.root) {
                continue;
            }
            CheckCoverage(outputWindows[rank], lenBytes, "bigdata allgather output coverage");
        }
    }

    void Validate(const Config& cfg)
    {
        using ::testing::Message;
        SCOPED_TRACE(
            Message() << "ranks=" << cfg.ranks << " blocks=" << cfg.blocks << " root=" << cfg.root
                      << " len=" << cfg.len);
        const uint64_t lenBytes = cfg.len * ELEM_BYTES;
        const auto traces = RunBroadcast<uint32_t>(cfg);
        const BroadcastPath path = ExpectedPath(cfg);
        if (path != BroadcastPath::BIG_DATA) {
            CheckOutputTiling(traces, cfg.ranks, INPUT_BASE, lenBytes);
        }
        CheckCopyRegions(
            traces, CopyRegionSpec{cfg.ranks, cfg.root, Address(INPUT_BASE, cfg.root), lenBytes, INPUT_BASE, lenBytes});
        std::map<FlagKey, uint32_t> writers;
        std::map<FlagKey, uint32_t> readers;
        ResolveFlagDependencies(traces, cfg.ranks, &writers, &readers);
        const uint64_t flagTotal = static_cast<uint64_t>(cfg.ranks) * cfg.blocks;
        for (const auto& writer : writers) {
            // BIG_DATA 中 root 不做 gather，发给 root 的最终同步 flag 无消费者
            if (path == BroadcastPath::BIG_DATA && std::get<0>(writer.first) == cfg.root
                && std::get<1>(writer.first) >= flagTotal) {
                continue;
            }
            EXPECT_NE(readers.count(writer.first), 0u) << "recorded flag is never consumed";
        }
        if (path == BroadcastPath::CTRL_CORE) {
            CheckCtrlCoreCopies(traces, cfg);
            CheckFlagSlots(traces, static_cast<uint64_t>(cfg.ranks) * 3);
        } else if (path == BroadcastPath::PROCESS) {
            CheckProcessCopies(traces, cfg);
            const uint64_t coresPerRank = cfg.blocks / cfg.ranks;
            const uint64_t stageCoreNum = coresPerRank * cfg.ranks;
            CheckFlagSlots(traces, 2 * stageCoreNum + cfg.ranks);
        } else {
            CheckBigDataCopies(traces, cfg);
            CheckFlagSlots(traces, static_cast<uint64_t>(cfg.ranks + 1) * cfg.blocks);
        }
    }

    TEST(BroadcastAivCoreTest, ProcessUsesAdaptiveCoreCount)
    {
        // len=560001 不被 stageCoreNum 整除；覆盖 N=1/2/3/5 与全核自适应
        Validate(Config{4, 4, 0, 560001});  // N=1
        Validate(Config{4, 8, 2, 560001});  // N=2
        Validate(Config{2, 6, 1, 560001});  // N=3
        Validate(Config{4, 20, 0, 560001}); // N=5
        Validate(Config{4, 56, 3, 560001}); // N=14，全部 56 核参与
        Validate(Config{1, 56, 0, 560001}); // rankSize=1, N=56
        Validate(Config{8, 56, 3, 560001}); // rankSize=8, N=7
    }

    TEST(BroadcastAivCoreTest, ProcessPartitionAnchors)
    {
        const Config cfg{4, 56, 3, 560001};
        const auto traces = RunBroadcast<uint32_t>(cfg);
        auto copiesAt = [&](uint32_t rank, uint32_t block) {
            for (const auto& trace : traces) {
                if (trace.rank == rank && trace.block == block) {
                    return CollectCopies(trace);
                }
            }
            return std::vector<Event>{};
        };
        const auto first = copiesAt(3, 0);
        ASSERT_EQ(first.size(), 2u);
        EXPECT_EQ(first[0].source, Address(INPUT_BASE, 3));
        EXPECT_EQ(first[0].destination, Address(CCL_BASE, 0));
        EXPECT_EQ(first[0].bytes, 40000u);
        EXPECT_EQ(first[1].source, Address(CCL_BASE, 0));
        EXPECT_EQ(first[1].destination, Address(INPUT_BASE, 3));
        EXPECT_EQ(first[1].bytes, 40000u);
        const auto last = copiesAt(3, 55);
        ASSERT_EQ(last.size(), 2u);
        EXPECT_EQ(last[0].source, Address(INPUT_BASE, 3) + 2200000);
        EXPECT_EQ(last[0].destination, Address(CCL_BASE, 3) + 2200000);
        EXPECT_EQ(last[0].bytes, 40004u);
        EXPECT_EQ(last[1].source, Address(CCL_BASE, 3) + 2200000);
        EXPECT_EQ(last[1].destination, Address(INPUT_BASE, 3) + 2200000);
        EXPECT_EQ(last[1].bytes, 40004u);
    }

    TEST(BroadcastAivCoreTest, CtrlCoreCoversSmallDataAndDataLimitBoundary)
    {
        // 数据量不超过按卡数分档的控核门限时走 ProcessCtrlCore：覆盖小包、2MB 门限边界、非零 root 和 rankSize=1。
        Validate(Config{4, 56, 0, 4097});
        Validate(Config{4, 56, 2, 100});
        Validate(Config{4, 56, 3, 524288}); // 2MB == rankSize=4 的控核门限，仍走控核路径
        Validate(Config{4, 4, 0, 4097});
        Validate(Config{2, 56, 1, 4097});
        Validate(Config{1, 56, 0, 4097});
        // blocks < rankSize 的单核多 peer 回绕
        Validate(Config{4, 2, 1, 4097});
        Validate(Config{2, 1, 0, 100});
    }

    TEST(BroadcastAivCoreTest, CtrlCoreHandlesLenLessThanCores)
    {
        // len < rankSize 时只有最后一个 peer 分片非空，其余分片跳过拷贝，输出仍完整覆盖。
        Validate(Config{4, 56, 0, 2});
        Validate(Config{4, 56, 2, 1});
        Validate(Config{2, 56, 1, 1});
    }

    TEST(BroadcastAivCoreTest, ProcessBigDataCoversRankSizesAndThresholds)
    {
        Validate(Config{9, 18, 0, 524289});    // rankSize=9, 2MB+4, N=2
        Validate(Config{9, 27, 4, 524301});    // rankSize=9, N=3, 非零 root
        Validate(Config{12, 24, 5, 524290});   // rankSize=12, N=2, 非零 root
        Validate(Config{16, 64, 7, 1048577});  // rankSize=16, 4MB+4, N=4, 非零 root
        Validate(Config{32, 32, 17, 8388609}); // rankSize=32, 32MB+4, N=1, 非零 root
        Validate(Config{9, 18, 0, 524288});    // 2MB 门限边界，仍走 ProcessCtrlCore
    }

    TEST(BroadcastAivCoreTest, PathSelectionBoundaryAtDataLimit)
    {
        // rankSize=4 控核门限 2MB：等于门限走 ProcessCtrlCore，超过 1 个元素切到 Process 按段多核路径。
        Validate(Config{4, 56, 0, 524288});
        Validate(Config{4, 56, 0, 524289});
    }

    TEST(BroadcastAivHostGateTest, SelectsPathAndCoreBudget)
    {
        constexpr uint64_t MB = 1024ULL * 1024ULL;
        EXPECT_EQ(ops_hccl::GetBrDataLimit(8), 2ULL * MB);
        EXPECT_EQ(ops_hccl::GetBrDataLimit(16), 4ULL * MB);
        EXPECT_EQ(ops_hccl::GetBrDataLimit(32), 32ULL * MB);
        EXPECT_EQ(ops_hccl::SelectAivBroadcastPath(2 * MB, 4, 56), ops_hccl::AivBroadcastPath::CTRL_CORE);
        EXPECT_EQ(ops_hccl::SelectAivBroadcastPath(2 * MB + 4, 4, 56), ops_hccl::AivBroadcastPath::PROCESS);
        EXPECT_EQ(ops_hccl::SelectAivBroadcastPath(4 * MB, 16, 64), ops_hccl::AivBroadcastPath::CTRL_CORE);
        EXPECT_EQ(ops_hccl::SelectAivBroadcastPath(4 * MB + 4, 16, 64), ops_hccl::AivBroadcastPath::BIG_DATA);
        EXPECT_EQ(ops_hccl::SelectAivBroadcastPath(32 * MB + 4, 32, 64), ops_hccl::AivBroadcastPath::BIG_DATA);

        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB, 4, 56, false), 4u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB + 4, 4, 56, false), 8u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB + 4, 4, 56, true), 56u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB + 4, 4, 10, true), 8u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB + 4, 4, 6, false), 4u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB + 4, 4, 2, true), 2u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(4 * MB + 4, 16, 64, false), 64u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(4 * MB + 4, 16, 33, false), 32u);
        EXPECT_EQ(ops_hccl::CalcBroadcastNumBlocks(2 * MB, 4, 0, true), 0u);
    }

    TEST(BroadcastAivHostGateTest, ProcessAndBigDataBlocksAlignedToRankSize)
    {
        constexpr uint64_t MB = 1024ULL * 1024ULL;
        const uint32_t ranks[] = {4, 8, 16, 32, 64};
        const uint32_t limits[] = {1, 2, 3, 4, 6, 8, 10, 15, 20, 32, 33, 48, 56, 64};
        const bool duals[] = {false, true};
        for (uint32_t rank : ranks) {
            const uint64_t dataSize = (rank < 16 ? 2ULL : (rank < 32 ? 4ULL : 32ULL)) * MB + 4;
            for (uint32_t limit : limits) {
                for (bool dual : duals) {
                    const uint32_t blocks = ops_hccl::CalcBroadcastNumBlocks(dataSize, rank, limit, dual);
                    if (blocks < rank) {
                        continue;
                    }
                    const ops_hccl::AivBroadcastPath path = ops_hccl::SelectAivBroadcastPath(dataSize, rank, blocks);
                    if (path == ops_hccl::AivBroadcastPath::CTRL_CORE) {
                        continue;
                    }
                    EXPECT_EQ(blocks % rank, 0u)
                        << "rank=" << rank << " limit=" << limit << " dual=" << dual << " blocks=" << blocks;
                }
            }
        }
    }

} // namespace
} // namespace broadcast_aiv_test

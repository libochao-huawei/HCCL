/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ALL_GATHER_URMA_AIV_CORE_TEST_H
#define ALL_GATHER_URMA_AIV_CORE_TEST_H

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>
#include <gtest/gtest.h>

// 必须先于一切模板头: 版本门控宏与真基类头guard预占
#define ASC_DEVKIT_VERSION_NUM 90500000
#define HCOMM_VERSION_NUM 90500000
#define AIV_URMA_COMM_BASE_H // 短路真aiv_urma_comm_base.h(与核同目录, 引号include无法用-I屏蔽)
#include "aiv_urma_comm_base_stub.h"
#include "aiv_urma_all_gather_mesh_1d.h"

namespace all_gather_urma_aiv_test {
namespace {
    constexpr uint32_t DT_BYTES = 4;         // int32_t
    constexpr uint32_t LOCAL_COPY_CORES = 4; // 与kernel侧AIV_URMA_ALL_GATHER_LOCAL_COPY_CORE_NUM同步

    struct Scenario {
        uint32_t ranks;
        uint32_t blocks;
        uint32_t count;       // 每rank元素数
        uint32_t level = 1;   // 1=跨框(有本卡拷贝), 0=框内(input==output短路)
        bool inPlace = false; // true: input==output(框内语义)
    };

    // pass: 对每个(rank, block)在CPU上执行kernel入口, 记录事件; 收集地址slot值
    void RunAllCores(const Scenario& sc, std::vector<Trace>& traces, bool collectSlots)
    {
        traces.clear();
        traces.reserve(sc.ranks * sc.blocks);
        std::map<uint64_t, uint64_t> slots;
        subCommRanks.clear();
        for (uint32_t i = 0; i < sc.ranks; i++) {
            subCommRanks.push_back(i);
        }
        const uint64_t stride = (uint64_t)sc.count * DT_BYTES;
        for (uint32_t rank = 0; rank < sc.ranks; ++rank) {
            for (uint32_t block = 0; block < sc.blocks; ++block) {
                traces.push_back(Trace{rank, block, {}});
                currentTrace = &traces.back();
                const uint64_t input = sc.inPlace ? Address(OUTPUT_BASE, rank) : Address(INPUT_BASE, rank);
                AivUrmaAllGatherV2Mesh1D<int32_t>(
                    reinterpret_cast<GM_ADDR>(Address(BUFFIN_BASE, rank)), input, Address(OUTPUT_BASE, rank), rank, 0,
                    sc.ranks, sc.count, 0, 0, 0, 0, stride, stride, 1, 0, 0, sc.blocks, true, nullptr, nullptr, nullptr,
                    0, false, false, sc.level, 0);
                if (collectSlots) {
                    for (const auto& ev : currentTrace->events) {
                        if (ev.kind == EventKind::WRITE) {
                            slots[ev.a] = ev.b;
                        }
                    }
                }
            }
        }
        currentTrace = nullptr;
        if (collectSlots) {
            static std::map<uint64_t, uint64_t> slotTable;
            slotTable = slots;
            outputSlotValues = &slotTable;
        }
    }

    // 调度器: 离线重演全部核事件; WRITE更新模拟GM, WAIT需值匹配才推进, 收敛失败即死锁
    void ReplayAndCheckConvergence(const std::vector<Trace>& traces)
    {
        std::map<uint64_t, uint64_t> gm;
        std::vector<size_t> positions(traces.size(), 0);
        size_t remaining = 0;
        for (const auto& t : traces) {
            remaining += t.events.size();
        }
        while (remaining != 0) {
            bool progressed = false;
            for (size_t i = 0; i < traces.size(); ++i) {
                const Trace& trace = traces[i];
                if (positions[i] == trace.events.size()) {
                    continue;
                }
                const Event& ev = trace.events[positions[i]];
                if (ev.kind == EventKind::WAIT) {
                    auto it = gm.find(ev.a);
                    if (it == gm.end() || it->second != ev.b) {
                        continue; // 未就绪, 等下一轮
                    }
                }
                switch (ev.kind) {
                    case EventKind::WRITE:
                        gm[ev.a] = ev.b;
                        break;
                    case EventKind::CLEAR:
                        gm[ev.a] = 0;
                        break;
                    default:
                        break;
                }
                ++positions[i];
                --remaining;
                progressed = true;
            }
            ASSERT_TRUE(progressed) << "deadlock: " << remaining << " events pending";
        }
    }

    // 断言: 地址交换/数据notify协议, 每(dst,src)数据COPY writer核唯一且bytes守恒,
    // 本卡拷贝多核切分对[0,totalBytes)无缝无重叠覆盖且前段32B对齐
    void CheckProtocol(const std::vector<Trace>& traces, const Scenario& sc)
    {
        const uint32_t ranks = sc.ranks;
        const uint64_t totalBytes = (uint64_t)sc.count * DT_BYTES;
        std::map<uint64_t, int> addrSlotWrites; // 地址slot(值=对端output地址)
        std::map<uint64_t, int> notify2Writes;  // 数据到齐通知(值2)
        std::map<std::pair<uint32_t, uint32_t>, std::set<std::pair<uint32_t, uint32_t>>> peerWriters;
        std::map<std::pair<uint32_t, uint32_t>, uint64_t> peerBytes;
        std::map<uint32_t, std::vector<std::pair<uint64_t, uint64_t>>> ownCopies; // rank -> (offset, bytes)

        for (const auto& t : traces) {
            for (const auto& ev : t.events) {
                if (ev.kind == EventKind::WRITE) {
                    if (ev.b == 1ULL) {
                        continue; // 地址就绪notify(1), 协议中与数据notify(2)分开校验
                    }
                    if (ev.b == 2ULL) {
                        ++notify2Writes[ev.a];
                        continue;
                    }
                    ++addrSlotWrites[ev.a]; // 地址slot写入值是output地址
                    continue;
                }
                if (ev.kind != EventKind::COPY || ev.c == 0) {
                    continue;
                }
                const uint64_t myOutBase = Address(OUTPUT_BASE, t.rank);
                if (ev.a >= myOutBase && ev.a < myOutBase + RANK_STRIDE) {
                    // 本卡拷贝: dst落在本rank的OUTPUT段(数据面COPY的dst只落在对端段);
                    // 基准扣除本卡slice偏移(myIdx*stride), 得到数据段内偏移
                    ownCopies[t.rank].push_back({ev.a - myOutBase - (uint64_t)t.rank * totalBytes, ev.c});
                } else {
                    // 数据面COPY: dst反解目的rank, 聚合writer核与bytes
                    for (uint32_t peer = 0; peer < ranks; peer++) {
                        const uint64_t base = Address(OUTPUT_BASE, peer);
                        if (ev.a >= base && ev.a < base + RANK_STRIDE) {
                            peerWriters[{peer, t.rank}].insert({t.rank, t.block});
                            peerBytes[{peer, t.rank}] += ev.c;
                            break;
                        }
                    }
                }
            }
        }

        // 1. 地址交换: 每(me,peer!=me)恰写1次slot(传输核均分peer, 每peer归属唯一核)
        for (uint32_t me = 0; me < ranks; me++) {
            for (uint32_t peer = 0; peer < ranks; peer++) {
                if (me == peer) {
                    continue;
                }
                const uint64_t slot
                    = Address(BUFFIN_BASE, peer) + AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET + me * sizeof(uint64_t);
                EXPECT_EQ(addrSlotWrites.count(slot) ? addrSlotWrites[slot] : 0, 1)
                    << "addr exchange writes for pair(" << me << "," << peer << ")";
            }
        }

        // 2. 数据到齐notify(2): 每(receiver,peer!=me)恰1次
        for (uint32_t me = 0; me < ranks; me++) {
            for (uint32_t peer = 0; peer < ranks; peer++) {
                if (me == peer) {
                    continue;
                }
                const uint64_t slot = Address(BUFFIN_BASE, me) + FLAG1_OFFSET + MAX_RANK_SIZE * sizeof(uint64_t)
                                      + (peer * MAX_CHANNELS_PER_RANK) * sizeof(uint64_t);
                EXPECT_EQ(notify2Writes.count(slot) ? notify2Writes[slot] : 0, 1)
                    << "data notify(2) count for recv pair(" << me << "," << peer << ")";
            }
        }

        // 3. 每(dst,src)数据COPY的writer核唯一 + bytes守恒
        for (const auto& [pair, writers] : peerWriters) {
            EXPECT_EQ(writers.size(), 1u)
                << "pair(dst=" << pair.first << ",src=" << pair.second << ") written by multiple cores";
        }
        for (uint32_t src = 0; src < ranks; src++) {
            for (uint32_t dst = 0; dst < ranks; dst++) {
                if (src == dst) {
                    continue;
                }
                const uint64_t expected = totalBytes;
                const uint64_t actual = peerBytes.count({dst, src}) ? peerBytes[{dst, src}] : 0;
                EXPECT_EQ(actual, expected) << "bytes sent by src=" << src << " to dst=" << dst;
            }
        }

        // 4. 本卡拷贝: 跨框多核切分无缝覆盖[0,totalBytes); 框内inPlace时无本卡拷贝
        if (sc.inPlace) {
            EXPECT_TRUE(ownCopies.empty()) << "intra level(input==output) must not copy own data";
            return;
        }
        for (uint32_t rank = 0; rank < ranks; rank++) {
            auto it = ownCopies.find(rank);
            ASSERT_TRUE(it != ownCopies.end()) << "own copy missing for rank=" << rank;
            auto& segs = it->second;
            std::sort(segs.begin(), segs.end());
            uint64_t covered = 0;
            for (const auto& [offset, bytes] : segs) {
                EXPECT_EQ(offset, covered) << "rank=" << rank << " own copy gap/overlap at offset " << offset;
                covered += bytes;
            }
            EXPECT_EQ(covered, totalBytes) << "rank=" << rank << " own copy must cover total bytes";
            // 前 localCores-1 段字节量为32B对齐(切分向下对齐), 尾核收尾
            const uint32_t localCores = std::min(LOCAL_COPY_CORES, sc.blocks);
            for (size_t i = 0; i + 1 < segs.size() && i + 1 < localCores; i++) {
                EXPECT_EQ(segs[i].second % UB_ALIGN_SIZE, 0u)
                    << "rank=" << rank << " non-last own copy segment must be 32B aligned";
            }
        }
    }

    void RunScenario(const Scenario& sc)
    {
        SCOPED_TRACE(
            ::testing::Message() << "ranks=" << sc.ranks << " blocks=" << sc.blocks << " count=" << sc.count
                                 << " level=" << sc.level << " inPlace=" << sc.inPlace);
        AivUrmaCommBase::channelCfg_ = {1, 1};
        std::vector<Trace> traces;
        RunAllCores(sc, traces, true);  // pass1: 收集地址slot值
        RunAllCores(sc, traces, false); // pass2: 用真实值重跑
        ReplayAndCheckConvergence(traces);
        CheckProtocol(traces, sc);
    }
} // namespace

TEST(AllGatherUrmaAivCore, LocalCopyMultiCoreSplitInter)
{
    // 跨框核数充足: blocks=rankSize-1+4, 本卡拷贝4核切分(含非32B整除尾块/多rankSize)
    for (uint32_t ranks : {2u, 4u, 8u, 17u}) {
        RunScenario({ranks, ranks - 1 + LOCAL_COPY_CORES, 100});
    }
}

TEST(AllGatherUrmaAivCore, FewBlocksOverlap)
{
    // 少核重叠: blocks<4且<远端peer数, 重叠核先传输后拷贝, 重演收敛即无死锁
    RunScenario({5, 2, 100});
    RunScenario({9, 3, 50});
    // 极小数据量: chunkBytes对齐后为0, 前段空, 尾核独担全量
    RunScenario({4, 4, 3});
}

TEST(AllGatherUrmaAivCore, IntraLevelSkipsOwnCopy)
{
    // 框内阶段: input==output短路, 无本卡拷贝; 远端传输协议不变
    RunScenario({4, 3, 100, 0, true});
    RunScenario({8, 7, 33, 0, true});
}

TEST(AllGatherUrmaAivCore, ExcessBlocksIdleSync)
{
    // 超额核(>=numBlocks)只出SYNC, 不破坏地址交换唯一性与重演收敛
    RunScenario({4, 20, 100});
}

} // namespace all_gather_urma_aiv_test

#endif

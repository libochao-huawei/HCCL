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

#include <cstdint>
#include <vector>

#include "ccu_stuck_counter_emit.h"
#include "hcomm_primitives.h"

namespace {

using namespace ops_hccl;

struct ReduceCall {
    ThreadHandle thread;
    uint64_t dst;
    uint64_t src;
    uint64_t count;
    int dataType;
    int reduceOp;
};

constexpr uint64_t HEAD_ADDR = 0x1000;
constexpr uint64_t TAIL_ADDR = 0x2000;
constexpr uint64_t ADD_ONE_ADDR = 0x3000;
constexpr ThreadHandle THREAD_A = 0x11;
constexpr ThreadHandle THREAD_B = 0x22;

std::vector<ReduceCall> g_calls;
ThreadHandle g_failThread = 0;
uint64_t g_failDst = 0;
int32_t g_failTimes = 0;

class CcuInlineCounterTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        g_calls.clear();
        g_failThread = 0;
        g_failDst = 0;
        g_failTimes = 0;
    }
};

TEST_F(CcuInlineCounterTest, OnlyMainThreadCounted)
{
    // 只在主流下发一对：并发模板由主流等所有子线程收尾，子线程不再单独打点
    const std::vector<ThreadHandle> threads{THREAD_A, THREAD_B, 0x33, 0x44};
    const bool headPosted = CcuStuckCounterHead(threads, HEAD_ADDR, ADD_ONE_ADDR);
    EXPECT_TRUE(headPosted);
    ASSERT_EQ(g_calls.size(), 1u);
    EXPECT_EQ(g_calls[0].thread, THREAD_A);
    EXPECT_EQ(g_calls[0].dst, HEAD_ADDR);
    EXPECT_EQ(g_calls[0].src, ADD_ONE_ADDR);
    EXPECT_EQ(g_calls[0].count, 1u); // 1 个 int32 = 4B
    EXPECT_EQ(g_calls[0].dataType, static_cast<int>(HCOMM_DATA_TYPE_INT32));
    EXPECT_EQ(g_calls[0].reduceOp, static_cast<int>(HCOMM_REDUCE_SUM));

    g_calls.clear();
    EXPECT_TRUE(CcuStuckCounterTail(threads, TAIL_ADDR, ADD_ONE_ADDR, headPosted));
    ASSERT_EQ(g_calls.size(), 1u);
    EXPECT_EQ(g_calls[0].thread, THREAD_A);
    EXPECT_EQ(g_calls[0].dst, TAIL_ADDR);
    EXPECT_EQ(g_calls[0].count, 1u);
    EXPECT_EQ(g_calls[0].dataType, static_cast<int>(HCOMM_DATA_TYPE_INT32));
    EXPECT_EQ(g_calls[0].reduceOp, static_cast<int>(HCOMM_REDUCE_SUM));
}

TEST_F(CcuInlineCounterTest, HeadFailureOnMainThreadSkipsTail)
{
    const std::vector<ThreadHandle> threads{THREAD_A, THREAD_B};
    g_failThread = THREAD_A;
    g_failDst = HEAD_ADDR;
    g_failTimes = 1;

    const bool headPosted = CcuStuckCounterHead(threads, HEAD_ADDR, ADD_ONE_ADDR);
    EXPECT_FALSE(headPosted);
    ASSERT_EQ(g_calls.size(), 1u); // 只尝试了主流
    EXPECT_EQ(g_calls[0].thread, THREAD_A);

    g_calls.clear();
    EXPECT_TRUE(CcuStuckCounterTail(threads, TAIL_ADDR, ADD_ONE_ADDR, headPosted));
    EXPECT_TRUE(g_calls.empty()); // head 未下发时不补 tail，避免单向偏移
}

TEST_F(CcuInlineCounterTest, ZeroAddrSkipsEmit)
{
    const std::vector<ThreadHandle> threads{THREAD_A, THREAD_B};
    EXPECT_FALSE(CcuStuckCounterHead(threads, 0, ADD_ONE_ADDR)); // head 地址缺失
    EXPECT_TRUE(g_calls.empty());

    EXPECT_FALSE(CcuStuckCounterHead(threads, HEAD_ADDR, 0)); // addOne 地址缺失
    EXPECT_TRUE(g_calls.empty());

    EXPECT_TRUE(CcuStuckCounterTail(threads, TAIL_ADDR, ADD_ONE_ADDR, false)); // 无 head 可配对
    EXPECT_TRUE(g_calls.empty());
}

TEST_F(CcuInlineCounterTest, EmptyOrNullMainThreadSkipped)
{
    const std::vector<ThreadHandle> emptyThreads{};
    EXPECT_FALSE(CcuStuckCounterHead(emptyThreads, HEAD_ADDR, ADD_ONE_ADDR));
    EXPECT_TRUE(g_calls.empty());

    const std::vector<ThreadHandle> nullMain{0, THREAD_A}; // 主流无效
    EXPECT_FALSE(CcuStuckCounterHead(nullMain, HEAD_ADDR, ADD_ONE_ADDR));
    EXPECT_TRUE(g_calls.empty());

    EXPECT_TRUE(CcuStuckCounterTail(emptyThreads, TAIL_ADDR, ADD_ONE_ADDR, true));
    EXPECT_TRUE(g_calls.empty());
}

TEST_F(CcuInlineCounterTest, TailRetriesOnceAfterFailure)
{
    const std::vector<ThreadHandle> threads{THREAD_A};
    const bool headPosted = CcuStuckCounterHead(threads, HEAD_ADDR, ADD_ONE_ADDR);
    EXPECT_TRUE(headPosted);

    g_failThread = THREAD_A;
    g_failDst = TAIL_ADDR;
    g_failTimes = 1; // 首次 tail 失败，重试成功
    g_calls.clear();
    EXPECT_TRUE(CcuStuckCounterTail(threads, TAIL_ADDR, ADD_ONE_ADDR, headPosted));
    ASSERT_EQ(g_calls.size(), 2u); // 失败 + 重试各一次
    for (const auto& call : g_calls) {
        EXPECT_EQ(call.thread, THREAD_A);
        EXPECT_EQ(call.dst, TAIL_ADDR);
        EXPECT_EQ(call.count, 1u); // 重试路径的计数参数不得漂移
        EXPECT_EQ(call.dataType, static_cast<int>(HCOMM_DATA_TYPE_INT32));
        EXPECT_EQ(call.reduceOp, static_cast<int>(HCOMM_REDUCE_SUM));
    }
}

TEST_F(CcuInlineCounterTest, TailReturnsFalseWhenRetryAlsoFails)
{
    const std::vector<ThreadHandle> threads{THREAD_A};
    const bool headPosted = CcuStuckCounterHead(threads, HEAD_ADDR, ADD_ONE_ADDR);
    EXPECT_TRUE(headPosted);

    g_failThread = THREAD_A;
    g_failDst = TAIL_ADDR;
    g_failTimes = 2; // 两次都失败
    g_calls.clear();
    EXPECT_FALSE(CcuStuckCounterTail(threads, TAIL_ADDR, ADD_ONE_ADDR, headPosted));
    EXPECT_EQ(g_calls.size(), 2u);
    EXPECT_EQ(g_calls[0].count, 1u);
    EXPECT_EQ(g_calls[0].dataType, static_cast<int>(HCOMM_DATA_TYPE_INT32));
    EXPECT_EQ(g_calls[0].reduceOp, static_cast<int>(HCOMM_REDUCE_SUM));
}

} // namespace

int32_t HcommLocalReduceOnThread(
    ThreadHandle thread, void* dst, const void* src, uint64_t count, HcommDataType dataType, HcommReduceOp reduceOp)
{
    const uint64_t dstAddr = reinterpret_cast<uintptr_t>(dst);
    const uint64_t srcAddr = reinterpret_cast<uintptr_t>(src);
    g_calls.push_back({thread, dstAddr, srcAddr, count, static_cast<int>(dataType), static_cast<int>(reduceOp)});
    if (g_failTimes > 0 && thread == g_failThread && dstAddr == g_failDst) {
        --g_failTimes;
        return -1;
    }
    return 0;
}

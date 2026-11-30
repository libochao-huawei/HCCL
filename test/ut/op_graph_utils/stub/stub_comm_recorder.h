/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 通信入口记录桩的共享定义: op_layer_stub.cc 定义, 测试 TU include 本头 extern 引用 —
// 结构体单点维护, 字段增删两处同步编译期可见
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct StubCommCall {
    const void* buf1;
    const void* buf2;
    uint64_t count;
    std::string tag;
    bool launchMode; // 调用瞬间的 HcomSetLaunchKernelMode 相位 — 动态图 launch 相位置位/复位守护断言用
};

// 相位桩状态: HcomSetLaunchKernelMode 桩记录当前值 (不再丢弃), 通信桩入口快照进 launchMode;
// 测试夹具每用例复位, 断言"launch 期间为 true / Execute 返回后回 false"
extern bool g_stubLaunchKernelMode;
// AllReduce 桩失败注入 (记录后再失败): 驱动 LaunchHcclOpDynamic 失败路径, 断言相位仍复位
extern bool g_stubArForceFail;

extern std::vector<StubCommCall> g_stubArCalls;
extern std::vector<StubCommCall> g_stubRsCalls;
extern std::vector<StubCommCall> g_stubSendCalls;
extern std::vector<StubCommCall> g_stubBcastCalls;
extern std::vector<StubCommCall> g_stubAgCalls;
extern std::vector<StubCommCall> g_stubReduceCalls;
extern std::vector<StubCommCall> g_stubRecvCalls;

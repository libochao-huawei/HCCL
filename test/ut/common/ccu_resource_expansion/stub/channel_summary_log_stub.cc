/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "channel_summary_log_stub.h"

#include <cstdarg>
#include <cstdio>
#include <string>
#include <vector>

#include "log.h"

namespace channel_summary_log_ut {
namespace {
    bool g_infoLogEnabled = false;
    std::vector<std::string> g_channelLogs;
} // namespace

void SetInfoLogEnabled(bool enabled) { g_infoLogEnabled = enabled; }

bool IsInfoLogEnabled() { return g_infoLogEnabled; }

void ResetChannelLogs() { g_channelLogs.clear(); }

std::size_t CountChannelLogs(const std::string& keyword)
{
    std::size_t count = 0;
    for (const auto& log : g_channelLogs) {
        if (log.find(keyword) != std::string::npos) {
            count++;
        }
    }
    return count;
}

void AppendChannelLog(const std::string& log) { g_channelLogs.push_back(log); }
} // namespace channel_summary_log_ut

// dlog_def.h 中为弱声明，此处强定义捕获格式化后的 INFO 日志（建链摘要去重 UT 断言用）。
// 本 UT 可执行文件内的 dlog 符号均为弱引用（dlog_def.h），不会把 unified_dlog 成员拉入链接，
// 因此本定义优先生效、不会与真库产生重复定义。
extern "C" void DlogRecord(int32_t moduleId, int32_t level, const char* fmt, ...)
{
    (void)moduleId;
    if (level != DLOG_INFO || fmt == nullptr) {
        return;
    }
    char buffer[2048];
    va_list args;
    va_start(args, fmt);
    (void)vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    channel_summary_log_ut::AppendChannelLog(buffer);
}

// 探测桩：恒返回 0（日志全关）。log.cc 的 HcclCheckLogLevel 真实现（未 mock 的用例路径）
// 因此走 ProbeLogLevel 的 DLOG_NULL 结果，不依赖真库探测，也避免解引用空符号。
extern "C" int32_t acllogCheckDebugLevel(int32_t moduleId, int32_t logLevel)
{
    (void)moduleId;
    (void)logLevel;
    return 0;
}

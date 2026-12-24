/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CCU_RESOURCE_EXPANSION_CHANNEL_SUMMARY_LOG_STUB_H
#define CCU_RESOURCE_EXPANSION_CHANNEL_SUMMARY_LOG_STUB_H

#include <cstddef>
#include <string>

// 建链摘要去重 UT 的日志捕获桩：DlogRecord 强定义与 INFO 门控开关，实现见 channel_summary_log_stub.cc。
namespace channel_summary_log_ut {
void SetInfoLogEnabled(bool enabled);
bool IsInfoLogEnabled();

void ResetChannelLogs();
// 返回已捕获 INFO 日志中包含 keyword 的条数。
std::size_t CountChannelLogs(const std::string& keyword);
// DlogRecord 桩内部使用：追加一条已格式化的 INFO 日志。
void AppendChannelLog(const std::string& log);
} // namespace channel_summary_log_ut

#endif // CCU_RESOURCE_EXPANSION_CHANNEL_SUMMARY_LOG_STUB_H

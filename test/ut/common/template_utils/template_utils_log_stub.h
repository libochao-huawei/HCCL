/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstddef>
#include <string>
#include <vector>

// 日志门控与 INFO 级日志捕获桩：默认关闭（与生产 INFO 关闭路径一致），
// 用例可临时打开以观测摘要去重状态机的行为。
namespace template_utils_log_ut {
void SetInfoLogEnabled(bool enabled);
bool IsInfoLogEnabled();

void ResetInfoLogs();
// 返回已捕获 INFO 日志中包含 keyword 的条数。
std::size_t CountInfoLogs(const std::string& keyword);
// DlogRecord 桩内部使用：追加一条已格式化的 INFO 日志。
void AppendInfoLog(const std::string& log);
} // namespace template_utils_log_ut

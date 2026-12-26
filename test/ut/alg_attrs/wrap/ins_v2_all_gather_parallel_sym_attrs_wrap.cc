/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 专用包装编译单元（nhrnhr_sym_attrs_test 目标独享）：
// 直接 #include 生产源文件，使 all_gather parallel executor 的 REGISTER_ALG_ATTRS
// 注册体在本测试进程中执行，断言作用于 AlgAttrsRegistry 中的生产注册项。
// REGISTER_EXECUTOR_BY_TWO_TEMPS 置空，避免实例化 executor/template 及设备侧符号。
// 本包装仅存在于 test/ 目录，不构成对生产源文件的任何修改。

#include "coll_alg_v2_exec_registry.h"

#undef REGISTER_EXECUTOR_BY_TWO_TEMPS
#define REGISTER_EXECUTOR_BY_TWO_TEMPS(type, name, insCollAlgBase, AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1)

#include "ins_v2_all_gather_parallel_executor.cc"

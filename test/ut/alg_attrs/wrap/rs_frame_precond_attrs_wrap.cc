/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 专用包装编译单元（ccu_frame_precond_attrs_test 目标独享）：
// 以直接 #include 生产源文件的方式，使 RS parallel executor 中的 REGISTER_ALG_ATTRS
// 注册体在本测试进程中执行。CcuSchedReduceScatterParallelMeshNHR 的 topoPrecondCheck
// （CalcFrameNum <= 16）即为生产真实实现，UT 断言直接作用于生产注册项。
//
// REGISTER_EXECUTOR_BY_TWO_TEMPS 展开置空：executor 注册会实例化
// InsReduceScatterParallelExecutor 及 CCU 模板，与"仅验证 attrs 注册"的 UT 目标无关。
//
// 注意：与 AG parallel wrap 分属独立 TU——两个 executor 源文件含同名 constexpr
// 常量（DEVICE_NUM_PER_MODULE_8 / MAX_RANK_NUM_FOR_CONCURRENT_ALGO），
// 同 TU include 会重定义。
//
// 本包装仅存在于 test/ 目录，不构成对生产源文件的任何修改。

#include "coll_alg_v2_exec_registry.h"

#undef REGISTER_EXECUTOR_BY_TWO_TEMPS
#define REGISTER_EXECUTOR_BY_TWO_TEMPS(type, name, executor, AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1)

#include "ins_reduce_scatter_parallel_executor.cc"

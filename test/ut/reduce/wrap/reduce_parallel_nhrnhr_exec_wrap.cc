/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 专用包装编译单元（reduce_parallel_nhrnhr_orchestrate_test 用例独享）：
// 双注册宏置空——attrs 注册闭包由既有 wrap/reduce_parallel_attrs_wrap.cc 提供（避免重复注册），
// executor 全组合注册实例化同样置空；本 TU 以 #include 生产源 + 显式实例化 NHRNHR 组合，
// 供 Orchestrate 级用例直接构造 executor 实例（注册表内无该 executor，不走 GetAlgExec）。
// 符号闭包由目标既有桩体系覆盖：数据面/同步原语（stub :234-334）、建链函数（stub :499+）、
// CostModelManager 系列（stub :539+）均为空壳桩，显式实例化全成员不引入设备侧依赖。
//
// 先 include 两个注册宏的头（取得原宏定义），再置空后 include 生产源：头文件自身的 include
// guard 保证生产源内部的二次 include 不会重新展开宏定义。

#include "alg_attrs_registry.h"
#include "coll_alg_v2_exec_registry.h"

#undef REGISTER_EXECUTOR_BY_FOUR_TEMPS
#define REGISTER_EXECUTOR_BY_FOUR_TEMPS( \
    type, name, insCollAlgBase, AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3)

#undef REGISTER_ALG_ATTRS
#define REGISTER_ALG_ATTRS(algoName, ...)

// 目标注册位于生产源 CANN_VERSION_NUM >= 9.0.0 版本门内，8.x 下无显式实例化
#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
#include "reduce_parallel_executor.cc"

template class ops_hccl::ReduceParallelExecutor<
    ops_hccl::TopoMatchTwoLevel, ops_hccl::InsTempReduceScatterNHR, ops_hccl::InsTempReduceScatterNHR,
    ops_hccl::InsTempAllGatherNHR, ops_hccl::InsTempAllGatherNHR>;
#endif // CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)

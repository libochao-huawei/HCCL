/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 专用包装编译单元（reduce_parallel_nhrnhr_attrs_test 目标独享）：
// 以直接 #include 生产源文件的方式，使 reduce_parallel_executor.cc 中的
// REGISTER_ALG_ATTRS 注册体（AicpuReduceParallelNHRNHR 等）在本测试进程中执行，
// UT 断言直接作用于生产注册项（非测试内复刻条件）。
//
// 同时将 REGISTER_EXECUTOR_BY_FOUR_TEMPS 重定义为参数记录器：executor 注册会实例化
// ReduceParallelExecutor 及 AICPU/CCU 算法模板（vtable 隐式实例化拉入 CCU 设备侧
// 符号），与"仅验证 attrs 注册与选路过滤缝隙"的 UT 目标无关。记录器只字符串化并记录
// 注册行的全部 8 个实参（含宏未字符串化入库的 TopoMatch 名），不执行 Register、不实例化
// creator 与 vtable——无 CCU 符号依赖；注册契约用例据此锁定生产注册行的模板组合绑定，
// 注册行被改错（模板顺序/类型/TopoMatch 替换）时用例变红。
//
// 注册宏展开于生产源的全局作用域（namespace ops_hccl 内、函数体外），不能直接调用函数——
// 重定义为 static const bool 变量的 IIFE 初始化（全局作用域合法的 lambda 立即执行表达式）。
// 收集容器为 Meyers 单例：函数内 static 规避跨 TU 静态初始化顺序（SFIOSM），首次调用时构造。
// 测试 TU 通过 extern 声明引用同符号（见 reduce_parallel_nhrnhr_attrs_test.cc 头部声明）。
//
// 本包装仅存在于 test/ 目录，不构成对生产源文件的任何修改。

#include <array>
#include <string>
#include <vector>

#include "coll_alg_v2_exec_registry.h"

namespace ops_hccl {
// 生产注册行实参记录器：字段序 [0]opType [1]algName [2]executor [3]topoMatch [4..7]四段模板。
// 声明在此（先于注册宏展开），定义在生产源 include 之后——本 TU 与测试 TU 共用同一符号。
std::vector<std::array<std::string, 8>>& ExecTemplateRegistrations();
} // namespace ops_hccl

#undef REGISTER_EXECUTOR_BY_FOUR_TEMPS
#define REGISTER_EXECUTOR_BY_FOUR_TEMPS(                                                                          \
    type, name, insCollAlgBase, AlgTopoMatch, InsAlgTemplate0, InsAlgTemplate1, InsAlgTemplate2, InsAlgTemplate3) \
    static const bool g_exec_reg_##name = [] {                                                                    \
        ops_hccl::ExecTemplateRegistrations().push_back(                                                          \
            {std::string(#type), std::string(#name), std::string(#insCollAlgBase), std::string(#AlgTopoMatch),    \
             std::string(#InsAlgTemplate0), std::string(#InsAlgTemplate1), std::string(#InsAlgTemplate2),         \
             std::string(#InsAlgTemplate3)});                                                                     \
        return true;                                                                                              \
    }();

// 目标注册位于生产源 CANN_VERSION_NUM >= 9.0.0 版本门内，8.x 下契约用例由测试文件同名门跳过
#if CANN_VERSION_NUM >= CANN_VERSION(9, 0, 0)
#include "reduce_parallel_executor.cc"
#endif

// Meyers 单例定义：置于生产源 include 之后（声明已在上方），函数内 static 保证
// 注册宏展开（IIFE 调用）时容器已可用（首次调用时构造，与 TU 内静态初始化顺序无关）。
namespace ops_hccl {
std::vector<std::array<std::string, 8>>& ExecTemplateRegistrations()
{
    static std::vector<std::array<std::string, 8>> records;
    return records;
}
} // namespace ops_hccl

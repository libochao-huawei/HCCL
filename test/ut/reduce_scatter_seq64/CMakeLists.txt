# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# reduce_scatter_seq64: RS/AR AicpuReduce 模板 cost 建模 UT（主体轻量，不链 executor 方法）。
# 仅编入被测模板 + cost 框架的静态方法链；额外编入 3 个 executor 的注册对象，
# 供 pipeline_alg_attrs_test 读取生产 REGISTER_ALG_ATTRS；executor 方法由 --gc-sections 裁掉。
# HCOMM 原语以真实 dlsym 层闭合链接，log/tuner/环境配置/securec 等以 ut_stub.cc 桩提供。

set(_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

# 公共 include 路径（cost 闭包按传递解析实际用到的 18 个目录）
set(_ut_include_dirs
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
    ${_repo_root}/src/ops/scatter/algorithm/template/aicpu
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/tuner
    # CCU NHR 模板（仅静态 CalcCostCoeff 被测）
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/all_reduce/algorithm/template/ccu
    ${_repo_root}/src/ops/all_reduce/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/broadcast/algorithm/template/ccu
    ${_repo_root}/src/ops/broadcast/algorithm/template/ccu/kernel
    # Broadcast 的模板源文件按 "ccu/…" 前缀包含头文件
    ${_repo_root}/src/ops/broadcast/algorithm/template
)

# CANN 版本探测宏（与 all_reduce_biar/recursive_executor 保持一致）：
# 缺少该宏时 dlsym_common.h 的桩类型块会启用，与 CANN 公共头重复定义导致 conflicting declaration。
macro(_detect_cann_version _target)
    file(GLOB _cann_arch_dirs LIST_DIRECTORIES true "${ASCEND_CANN_PACKAGE_PATH}/*-linux")
    if(_cann_arch_dirs)
        set(_cann_arch_dir "")
        foreach(_dir ${_cann_arch_dirs})
            if(_dir MATCHES "/${CMAKE_SYSTEM_PROCESSOR}-linux$")
                set(_cann_arch_dir ${_dir})
                break()
            endif()
        endforeach()
        if(NOT _cann_arch_dir)
            list(GET _cann_arch_dirs 0 _cann_arch_dir)
        endif()
        target_include_directories(${_target} PRIVATE
            ${_cann_arch_dir}/include
            ${_cann_arch_dir}/include/hccl
            ${_cann_arch_dir}/include/hcomm
            ${_cann_arch_dir}/include/hcomm/ccu
            ${_cann_arch_dir}/pkg_inc
            ${_cann_arch_dir}/pkg_inc/hccl
            ${_cann_arch_dir}/pkg_inc/base
            ${_cann_arch_dir}/pkg_inc/hcomm/ccu
        )
        foreach(_arch_dir ${_cann_arch_dirs})
            set(_ut_cann_ver_header "${_arch_dir}/include/version/cann_version.h")
            if(EXISTS "${_ut_cann_ver_header}")
                file(STRINGS "${_ut_cann_ver_header}" _ut_cann_ver_line
                     REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
                if(_ut_cann_ver_line)
                    string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1"
                        _UT_CANN_VERSION_EXPR "${_ut_cann_ver_line}")
                    math(EXPR _UT_CANN_VERSION_NUM "${_UT_CANN_VERSION_EXPR}" OUTPUT_FORMAT DECIMAL)
                    target_compile_definitions(${_target}
                        PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})
                    message(STATUS "[UT] Detected CANN_VERSION_NUM = ${_UT_CANN_VERSION_NUM}")
                else()
                    message(FATAL_ERROR "[UT] Failed to parse CANN_VERSION_NUM from ${_ut_cann_ver_header}: "
                        "no '#define CANN_VERSION_NUM' line found.")
                endif()
                break()
            endif()
        endforeach()
    endif()
endmacro()

# 桩 + dlsym 层 + 被测产品源码（HCOMM/symwin 原语定义齐全，被测路径不会真正调用）
set(_ut_src
    ${CMAKE_CURRENT_SOURCE_DIR}/ut_stub.cc
    ${_repo_root}/src/common/hcomm_dlsym/hcomm_primitives_dl.cc
    ${_repo_root}/src/common/hcomm_dlsym/hccl_sym_win_dl.cc
    ${_repo_root}/src/common/hcomm_dlsym/hccl_dl.cc
    # 被测: 模板 + cost 框架
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_aicpu_reduce_nhr.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_aicpu_reduce_nhr_pcie.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_nhr.cc
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu/ins_temp_all_reduce_aicpu_reduce_nhr.cc
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu/ins_temp_all_reduce_nhr.cc
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_nhr.cc
    ${_repo_root}/src/ops/scatter/algorithm/template/aicpu/ins_temp_scatter_nhr.cc
    # ZAxisDetour(SoleMeshConcur) 模板: 仅静态 CalcCostCoeff 被测; rankSize<=1 时该函数会委派
    # Mesh1D 基类, 故基类 TU 一并编入, 二者均按 function-section 编译, 未测方法交由 --gc-sections 裁掉
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D.cc
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D_Z_axis_detour.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_mesh_1D.cc
    # CCU NHR 模板: 仅静态 CalcCostCoeff 被测, 同样按 function/data-section 编译交由 --gc-sections 裁掉
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/ccu_temp_all_gather_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/all_reduce/algorithm/template/ccu/ccu_temp_all_reduce_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu/ccu_temp_reduce_scatter_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu/ccu_temp_reduce_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/broadcast/algorithm/template/ccu/ccu_temp_broadcast_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/alg_v2_template_base.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/template_utils.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper/alg_data_trans_wrapper.cc
    ${_repo_root}/src/ops/op_common/exec_timeout_manager.cc
    ${_repo_root}/src/ops/op_common/selector/algo_name_mapper.cc
    ${_repo_root}/src/ops/op_common/selector/cost_model.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/selector/auto_selector_base.cc
    ${_repo_root}/src/ops/op_common/selector/cost_table.cc
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry/coll_alg_v2_exec_registry.cc
    ${_repo_root}/src/common/alg_parse.cc
)

# Mesh1D 基类、ZAxisDetour 与 CCU NHR 模板按 function/data-section 编译: 本目标只保留被测的 cost 方法,
# 其余方法(ctor/CalcRes/通道等)引用的符号不必全部闭合, 依赖 --gc-sections 按节裁掉
set_source_files_properties(
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D.cc
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D_Z_axis_detour.cc
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/ccu_temp_all_gather_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/all_reduce/algorithm/template/ccu/ccu_temp_all_reduce_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu/ccu_temp_reduce_scatter_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu/ccu_temp_reduce_nhr_1D_mem2mem.cc
    ${_repo_root}/src/ops/broadcast/algorithm/template/ccu/ccu_temp_broadcast_nhr_1D_mem2mem.cc
    PROPERTIES COMPILE_OPTIONS "-ffunction-sections;-fdata-sections"
)

# 编译生产 executor 的 REGISTER_ALG_ATTRS，供 pipeline_alg_attrs_test 读取真实 registry；
# registration_stub.h 只替换 executor 构造，属性注册代码保持原样。
add_library(pipeline_alg_attrs_registration OBJECT
    ${_repo_root}/src/ops/all_reduce/algorithm/executor/ins_v2_all_reduce_omnipipe_executor.cc
    ${_repo_root}/src/ops/reduce/algorithm/executor/ins_v2_reduce_omnipipe_3d_executor.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/executor/ins_v2_reduce_scatter_omnipipe_executor.cc
)
target_include_directories(pipeline_alg_attrs_registration PRIVATE
    ${_ut_include_dirs}
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/all_reduce/algorithm/template
    ${_repo_root}/src/ops/reduce/algorithm/template
    ${_repo_root}/src/ops/reduce/algorithm/template/aicpu
)
target_link_libraries(pipeline_alg_attrs_registration PRIVATE $<BUILD_INTERFACE:intf_llt_pub>)
_detect_cann_version(pipeline_alg_attrs_registration)
target_compile_options(pipeline_alg_attrs_registration PRIVATE
    -U_FORTIFY_SOURCE
    -ffunction-sections
    -fdata-sections
    -fno-access-control
    -include ${CMAKE_CURRENT_SOURCE_DIR}/registration_stub.h
)

# ---------- reduce_scatter_seq64_test: 模板 cost 建模（A/B/C/D 期望值 + HostReduceSlope 门控） ----------
# ---------- 另含 pipeline_alg_attrs_test: 10 处 pipeline 算法
#            （6 个 DPU + 4 个 AICPU）的注册属性 + costTable 过滤 ----------
add_executable(reduce_scatter_seq64_test
    ${CMAKE_CURRENT_SOURCE_DIR}/reduce_scatter_seq64_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/all_reduce_nhr_cost_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/all_gather_nhr_cost_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/scatter_nhr_cost_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/ccu_nhr_cost_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/pipeline_alg_attrs_test.cc
    ${_ut_src}
    $<TARGET_OBJECTS:pipeline_alg_attrs_registration>
)

target_compile_options(reduce_scatter_seq64_test PRIVATE
    -U_FORTIFY_SOURCE
)

# executor 注册对象库按 function-section 编译，链接期裁掉未被引用的 executor 方法。
target_link_options(reduce_scatter_seq64_test PRIVATE
    -Wl,--gc-sections
)

target_include_directories(reduce_scatter_seq64_test PRIVATE ${_ut_include_dirs})

_detect_cann_version(reduce_scatter_seq64_test)

target_link_libraries(reduce_scatter_seq64_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
    -ldl
)

run_llt_test(TARGET reduce_scatter_seq64_test TASK_NUM 1)

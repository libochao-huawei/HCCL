# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

set(_selector_ut_include_dirs
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/all_reduce/selector
    ${_repo_root}/src/ops/all_reduce/algorithm/executor
    ${_repo_root}/src/ops/reduce/selector
    ${_repo_root}/src/ops/reduce_scatter/selector
    ${_repo_root}/src/ops/reduce_scatter/algorithm/executor
    ${_repo_root}/src/common
    ${_repo_root}/src/common/tuner
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
)

# 六个算子的 auto selector 依赖本算子 algorithm/executor 与 template/aicpu 下的头文件
foreach(_op all_reduce all_gather broadcast reduce reduce_scatter scatter)
    list(APPEND _selector_ut_include_dirs
        ${_repo_root}/src/ops/${_op}/selector
        ${_repo_root}/src/ops/${_op}/algorithm/executor
        ${_repo_root}/src/ops/${_op}/algorithm/template/aicpu
    )
endforeach()

# 前向兼容：探测 CANN 版本号，与主构建/ST 保持一致（宏逻辑与 test/ut/all_reduce_biar 一致）。
# 缺少该宏时 dlsym_common.h 中的桩类型块会启用，与 CANN 公共头重复定义导致 conflicting declaration。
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
                        "no '#define CANN_VERSION_NUM' line found. "
                        "dlsym_common.h stub blocks would collide with CANN public headers.")
                endif()
                break()
            endif()
        endforeach()
    endif()
endmacro()

# SelectorEngine 回退语义 UT: 真实编译 selector_engine.cc/auto_selector_base.cc,
# costModel/costTable/tuner/HCOMM ctx 依赖由本目录桩提供, 不依赖硬件。
# 另编入 AllGather/AllReduce/Reduce/ReduceScatter 四个算子 selector: AllGather 覆盖
# 纯 CLOS NDA 选路用例, AllReduce/Reduce/ReduceScatter 覆盖 IsDataTypeOrReduceTypeSpecial
# 的 pipeline 选路守护(见 selector_dpu_guard_test.cc)。
# ReduceAutoSelector 门禁口径 UT(Issue #1030): INT8+SUM 拦截回退 AICPU 回归锁
set(ut_src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/selector_engine_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/selector_dpu_guard_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/selector_asymmetric_level0_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/log_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/selector_deps_stub.cc
    ${_repo_root}/src/ops/op_common/selector/selector_engine.cc
    ${_repo_root}/src/ops/op_common/selector/auto_selector_base.cc
    ${_repo_root}/src/ops/op_common/selector/selector_registry.cc
    ${_repo_root}/src/ops/all_gather/selector/all_gather_auto_selector.cc
    ${_repo_root}/src/ops/all_reduce/selector/all_reduce_auto_selector.cc
    ${_repo_root}/src/ops/reduce/selector/reduce_auto_selector.cc
    ${_repo_root}/src/ops/reduce_scatter/selector/reduce_scatter_auto_selector.cc
)

add_executable(selector_engine_test ${ut_src_list})

target_compile_options(selector_engine_test PRIVATE
    -U_FORTIFY_SOURCE
)

target_include_directories(selector_engine_test PRIVATE ${_selector_ut_include_dirs})

_detect_cann_version(selector_engine_test)

target_link_libraries(selector_engine_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
)

run_llt_test(TARGET selector_engine_test TASK_NUM 1)

# CLOS 单层拓扑下 6 个算子的 CcuSched Mesh/NHR 选路 UT: 真实编译 auto selector 与 registry,
# dlsym/costModel 等外部依赖由本目录桩提供, 不依赖硬件
set(clos_selector_ut_src_list
    ${CMAKE_CURRENT_SOURCE_DIR}/clos_topo_selector_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/log_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/selector_deps_stub.cc
    ${_repo_root}/src/ops/op_common/selector/auto_selector_base.cc
    ${_repo_root}/src/ops/op_common/selector/selector_registry.cc
    ${_repo_root}/src/ops/all_reduce/selector/all_reduce_auto_selector.cc
    ${_repo_root}/src/ops/all_gather/selector/all_gather_auto_selector.cc
    ${_repo_root}/src/ops/broadcast/selector/broadcast_auto_selector.cc
    ${_repo_root}/src/ops/reduce/selector/reduce_auto_selector.cc
    ${_repo_root}/src/ops/reduce_scatter/selector/reduce_scatter_auto_selector.cc
    ${_repo_root}/src/ops/scatter/selector/scatter_auto_selector.cc
)

add_executable(clos_topo_selector_test ${clos_selector_ut_src_list})

target_compile_options(clos_topo_selector_test PRIVATE
    -U_FORTIFY_SOURCE
)

target_include_directories(clos_topo_selector_test PRIVATE ${_selector_ut_include_dirs})

_detect_cann_version(clos_topo_selector_test)

target_link_libraries(clos_topo_selector_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
)

run_llt_test(TARGET clos_topo_selector_test TASK_NUM 1)

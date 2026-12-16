# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)

# 覆盖 op_common.cc 的 SetExecTimeout：HCCL_EXEC_TIMEOUT 小数秒在 AICPU 侧向上取整。
# op_common.cc 还包含多个与本用例无关的引擎路径，故按函数裁剪（-ffunction-sections/--gc-sections），
# 只保留 SetExecTimeout 及其直接依赖。

set(_exec_timeout_cann_root "${ASCEND_CANN_PACKAGE_PATH}")
if(IS_DIRECTORY "${_exec_timeout_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux")
    set(_exec_timeout_cann_root "${_exec_timeout_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux")
endif()

# 前向兼容：dlsym_common.h 依赖 CANN_VERSION_NUM 选择是否启用内部桩类型，缺失时与公共头冲突。
# cann_version.h 由外部 CANN 包提供，宏值形态不受本仓控制；先校验为纯算术表达式再求值，
# 避免 math(EXPR) 解析失败时 FAIL 掉整个 configure。
set(_exec_timeout_cann_version_header "${_exec_timeout_cann_root}/include/version/cann_version.h")
if(NOT EXISTS "${_exec_timeout_cann_version_header}")
    message(WARNING "[UT] Skip exec_timeout_test: ${_exec_timeout_cann_version_header} not found.")
    return()
endif()
file(STRINGS "${_exec_timeout_cann_version_header}" _exec_timeout_cann_version_line
    REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
if(NOT _exec_timeout_cann_version_line)
    message(WARNING "[UT] Skip exec_timeout_test: CANN_VERSION_NUM not found.")
    return()
endif()
string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1"
    _exec_timeout_cann_version_expr "${_exec_timeout_cann_version_line}")
if(NOT _exec_timeout_cann_version_expr MATCHES "^[0-9() \t+*/-]+$")
    message(WARNING "[UT] Skip exec_timeout_test: unrecognized CANN_VERSION_NUM expression: "
        "${_exec_timeout_cann_version_expr}")
    return()
endif()
math(EXPR _exec_timeout_cann_version_num "${_exec_timeout_cann_version_expr}" OUTPUT_FORMAT DECIMAL)

find_library(ASCEND_HAL_LIBRARY ascend_hal HINTS
    "${ASCEND_CANN_PACKAGE_PATH}/devlib/linux/${CMAKE_SYSTEM_PROCESSOR}"
    "${_exec_timeout_cann_root}/devlib/linux/${CMAKE_SYSTEM_PROCESSOR}"
    "${_exec_timeout_cann_root}/lib64")
if(NOT ASCEND_HAL_LIBRARY)
    message(WARNING "[UT] Skip exec_timeout_test: ascend_hal not found.")
    return()
endif()
get_filename_component(ASCEND_HAL_DIR "${ASCEND_HAL_LIBRARY}" DIRECTORY)

set(UT_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/exec_timeout_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/parse_exec_timeout_test.cc
)
set(SOURCE_FILES
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/op_common.cc
    ${PROJECT_SOURCE_DIR}/src/common/alg_env_config.cc
    ${PROJECT_SOURCE_DIR}/src/common/sal.cc
    ${PROJECT_SOURCE_DIR}/src/common/log.cc
)

add_executable(exec_timeout_test ${UT_FILES} ${SOURCE_FILES})

set_property(DIRECTORY PROPERTY EP_BASE "${CMAKE_BINARY_DIR}/third_party/exec_timeout")
add_cann_third_party(boost)
add_cann_third_party(mockcpp)

# CMake 会把 mockcpp 当作普通 -lmockcpp，INTERFACE_INCLUDE_DIRECTORIES 不会传递过来。
# 这里按 mockcpp.cmake 的安装布局显式补齐头文件与库搜索路径（目录可在构建期由外部工程生成）。
if(CANN_3RD_LIB_PATH)
    set(_exec_timeout_mockcpp_root "${CANN_3RD_LIB_PATH}/lib_cache/mockcpp")
    file(MAKE_DIRECTORY "${_exec_timeout_mockcpp_root}/include")
    target_include_directories(exec_timeout_test SYSTEM PRIVATE
        "${_exec_timeout_mockcpp_root}/include"
        "${CANN_3RD_LIB_PATH}/boost")
    target_link_directories(exec_timeout_test PRIVATE "${_exec_timeout_mockcpp_root}/lib")
    if(TARGET mockcpp_static_build)
        add_dependencies(exec_timeout_test mockcpp_static_build)
    endif()
endif()

target_compile_definitions(exec_timeout_test PRIVATE
    HOST_COMPILE ORION_MODE OPEN_BUILD_PROJECT)

target_compile_options(exec_timeout_test PRIVATE
    -O0 -g -ffunction-sections -fdata-sections -fno-inline -U_FORTIFY_SOURCE)
target_link_options(exec_timeout_test PRIVATE
    -Wl,--gc-sections
    "-Wl,-rpath-link,${_exec_timeout_cann_root}/lib64"
    "-Wl,-rpath-link,${ASCEND_HAL_DIR}")

file(GLOB_RECURSE HCCL_HEADERS CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/common/*.h" "${PROJECT_SOURCE_DIR}/src/common/*.hpp"
    "${PROJECT_SOURCE_DIR}/src/ops/op_common/*.h" "${PROJECT_SOURCE_DIR}/src/ops/op_common/*.hpp")
set(HCCL_INCLUDE_DIRS "${PROJECT_SOURCE_DIR}/include")
foreach(header IN LISTS HCCL_HEADERS)
    get_filename_component(header_dir "${header}" DIRECTORY)
    list(APPEND HCCL_INCLUDE_DIRS "${header_dir}")
endforeach()
list(REMOVE_DUPLICATES HCCL_INCLUDE_DIRS)
target_include_directories(exec_timeout_test PRIVATE
    ${HCCL_INCLUDE_DIRS})

target_include_directories(exec_timeout_test SYSTEM PRIVATE
    "${_exec_timeout_cann_root}/include" "${_exec_timeout_cann_root}/include/hccl"
    "${_exec_timeout_cann_root}/include/hcomm" "${_exec_timeout_cann_root}/include/hcomm/ccu"
    "${_exec_timeout_cann_root}/include/acl" "${_exec_timeout_cann_root}/include/acl/error_codes"
    "${_exec_timeout_cann_root}/include/mmpa" "${_exec_timeout_cann_root}/include/mmpa/sub_inc"
    "${_exec_timeout_cann_root}/pkg_inc" "${_exec_timeout_cann_root}/pkg_inc/base"
    "${_exec_timeout_cann_root}/pkg_inc/hccl" "${_exec_timeout_cann_root}/pkg_inc/hcomm"
    "${_exec_timeout_cann_root}/pkg_inc/hcomm/ccu" "${_exec_timeout_cann_root}/pkg_inc/runtime"
    "${_exec_timeout_cann_root}/pkg_inc/runtime/runtime"
    "${_exec_timeout_cann_root}/pkg_inc/runtime/runtime/rts" "${_exec_timeout_cann_root}/pkg_inc/aicpu"
    "${_exec_timeout_cann_root}/pkg_inc/aicpu/common" "${_exec_timeout_cann_root}/pkg_inc/toolchain"
    "${_exec_timeout_cann_root}/pkg_inc/profiling")

target_compile_definitions(exec_timeout_test PRIVATE CANN_VERSION_NUM=${_exec_timeout_cann_version_num})

target_link_directories(exec_timeout_test PRIVATE "${_exec_timeout_cann_root}/lib64")
set_target_properties(exec_timeout_test PROPERTIES
    BUILD_RPATH "${_exec_timeout_cann_root}/lib64;${ASCEND_HAL_DIR}")

target_link_libraries(exec_timeout_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    mockcpp
    -lpthread
    hcomm acl_rt c_sec unified_dlog runtime mmpa error_manager "${ASCEND_HAL_LIBRARY}")

run_llt_test(TARGET exec_timeout_test TASK_NUM 1)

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

# GetDriverVersionStr 真实实现 UT：直编 hcomm_dlsym.cc + aclsysGetVersionStr 桩。
# 需要 CANN 版本头提供 CANN_VERSION_NUM（dlsym_common.h 用它决定头文件兼容分支）。
set(_drvver_cann_root "${ASCEND_CANN_PACKAGE_PATH}")
if(IS_DIRECTORY "${_drvver_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux")
    set(_drvver_cann_root "${_drvver_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux")
endif()
set(_drvver_version_header "${_drvver_cann_root}/include/version/cann_version.h")
if(NOT EXISTS "${_drvver_version_header}")
    message(WARNING "[UT] Skip driver_version_str_test: ${_drvver_version_header} not found.")
    return()
endif()
file(STRINGS "${_drvver_version_header}" _drvver_version_line
    REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
if(NOT _drvver_version_line)
    message(WARNING "[UT] Skip driver_version_str_test: CANN_VERSION_NUM not found.")
    return()
endif()
string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1"
    _drvver_version_expr "${_drvver_version_line}")
if(NOT _drvver_version_expr MATCHES "^[0-9() \t+*/-]+$")
    message(WARNING "[UT] Skip driver_version_str_test: unrecognized CANN_VERSION_NUM expression.")
    return()
endif()
math(EXPR _drvver_version_num "${_drvver_version_expr}")

set(DRIVER_VERSION_STR_UT_FILES
    driver_version_str_test.cc
    stub/acl_version_stub.cc
    ${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym/hcomm_dlsym.cc
)

add_executable(driver_version_str_test ${DRIVER_VERSION_STR_UT_FILES})

target_compile_definitions(driver_version_str_test PRIVATE
    HOST_COMPILE ORION_MODE OPEN_BUILD_PROJECT CANN_VERSION_NUM=${_drvver_version_num})

# hcomm_dlsym.cc 含大量 dlsym 封装，按函数裁剪未调用的依赖。
target_compile_options(driver_version_str_test PRIVATE
    -O0 -g -ffunction-sections -fdata-sections -fno-inline -U_FORTIFY_SOURCE)
target_link_options(driver_version_str_test PRIVATE -Wl,--gc-sections)

target_include_directories(driver_version_str_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/stub"
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src/common"
    "${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym"
    "${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym/ccu")

target_include_directories(driver_version_str_test SYSTEM PRIVATE
    "${_drvver_cann_root}/include" "${_drvver_cann_root}/include/hccl" "${_drvver_cann_root}/include/hcomm"
    "${_drvver_cann_root}/include/acl" "${_drvver_cann_root}/include/acl/error_codes"
    "${_drvver_cann_root}/include/mmpa" "${_drvver_cann_root}/include/mmpa/sub_inc"
    "${_drvver_cann_root}/pkg_inc" "${_drvver_cann_root}/pkg_inc/base" "${_drvver_cann_root}/pkg_inc/hccl"
    "${_drvver_cann_root}/pkg_inc/hcomm" "${_drvver_cann_root}/pkg_inc/runtime"
    "${_drvver_cann_root}/pkg_inc/runtime/runtime" "${_drvver_cann_root}/pkg_inc/runtime/runtime/rts"
    "${_drvver_cann_root}/pkg_inc/aicpu" "${_drvver_cann_root}/pkg_inc/aicpu/common"
    "${_drvver_cann_root}/pkg_inc/profiling")

target_link_directories(driver_version_str_test PRIVATE "${_drvver_cann_root}/lib64")
set_target_properties(driver_version_str_test PROPERTIES
    BUILD_RPATH "${_drvver_cann_root}/lib64")

target_link_libraries(driver_version_str_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
    hcomm acl_rt c_sec unified_dlog runtime mmpa error_manager)

run_llt_test(TARGET driver_version_str_test TASK_NUM 1)

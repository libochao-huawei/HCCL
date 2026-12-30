# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(hccl_comm_required_dl_test LANGUAGES CXX)
    enable_testing()
    find_package(GTest REQUIRED)
    get_filename_component(HCCL_COMM_TEST_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
else()
    set(HCCL_COMM_TEST_ROOT "${PROJECT_SOURCE_DIR}")
endif()
set(_comm_sdk "${ASCEND_CANN_PACKAGE_PATH}")
if(NOT _comm_sdk)
    set(_comm_sdk "$ENV{ASCEND_HOME_PATH}")
endif()
if(IS_DIRECTORY "${_comm_sdk}/${CMAKE_SYSTEM_PROCESSOR}-linux")
    set(_comm_sdk "${_comm_sdk}/${CMAKE_SYSTEM_PROCESSOR}-linux")
endif()
set(_comm_version_header "${_comm_sdk}/include/version/cann_version.h")
# 仓级构建不因本目标的SDK版本探测失败而中止；独立构建须明确报告环境错误。
if(NOT EXISTS "${_comm_version_header}")
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        message(FATAL_ERROR "hccl_comm_required_dl_test requires CANN version header: ${_comm_version_header}")
    endif()
    message(WARNING "Skip hccl_comm_required_dl_test: CANN version header is unavailable: ${_comm_version_header}")
    return()
endif()
file(STRINGS "${_comm_version_header}" _comm_version_line REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1" _comm_version_expr "${_comm_version_line}")
if(NOT _comm_version_expr MATCHES "^[0-9() \t+*/-]+$")
    if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
        message(FATAL_ERROR "hccl_comm_required_dl_test cannot parse CANN version: ${_comm_version_expr}")
    endif()
    message(WARNING "Skip hccl_comm_required_dl_test: unrecognized CANN version: ${_comm_version_expr}")
    return()
endif()
math(EXPR _comm_version_num "${_comm_version_expr}")
add_executable(hccl_comm_required_dl_test
    hccl_comm_required_dl_test.cc
    "${HCCL_COMM_TEST_ROOT}/src/common/hcomm_dlsym/hccl_comm_required_dl.cc"
    "${HCCL_COMM_TEST_ROOT}/src/common/hcomm_dlsym/hcomm_dlsym.cc")
target_compile_features(hccl_comm_required_dl_test PRIVATE cxx_std_17)
target_compile_definitions(hccl_comm_required_dl_test PRIVATE CANN_VERSION_NUM=${_comm_version_num})
target_include_directories(hccl_comm_required_dl_test PRIVATE
    "${HCCL_COMM_TEST_ROOT}/src/common" "${HCCL_COMM_TEST_ROOT}/src/common/hcomm_dlsym"
    "${HCCL_COMM_TEST_ROOT}/src/common/hcomm_dlsym/ccu")
target_include_directories(hccl_comm_required_dl_test SYSTEM PRIVATE
    "${_comm_sdk}/include" "${_comm_sdk}/include/hccl"
    "${_comm_sdk}/pkg_inc" "${_comm_sdk}/pkg_inc/hccl"
    "${_comm_sdk}/pkg_inc/hcomm/ccu" "${_comm_sdk}/include/hcomm/ccu")
# 仓级构建复用统一的ABI、覆盖率及测试依赖；独立构建使用系统GTest目标。
if(TARGET intf_llt_pub)
    target_link_libraries(hccl_comm_required_dl_test PRIVATE $<BUILD_INTERFACE:intf_llt_pub>)
endif()
# 兼容旧版 FindGTest 仅提供 GTest::Main 和 GTest::GTest 的独立构建环境。
if(TARGET GTest::gtest_main AND TARGET GTest::gtest)
    set(_comm_gtest_targets GTest::gtest_main GTest::gtest)
else()
    set(_comm_gtest_targets GTest::Main GTest::GTest)
endif()
target_link_libraries(hccl_comm_required_dl_test PRIVATE
    ${_comm_gtest_targets} pthread ${CMAKE_DL_LIBS} "${_comm_sdk}/lib64/libc_sec.so")
if(COMMAND run_llt_test)
    run_llt_test(TARGET hccl_comm_required_dl_test TASK_NUM 1)
else()
    add_test(NAME hccl_comm_required_dl_test COMMAND hccl_comm_required_dl_test)
endif()

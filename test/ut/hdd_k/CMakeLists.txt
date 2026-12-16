# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(hdd_k_ut LANGUAGES CXX)
    enable_testing()
    find_package(GTest QUIET)
endif()

set(_hdd_k_root ${CMAKE_CURRENT_SOURCE_DIR}/../../../experimental/ops/all_reduce/hdd_k)
set(_hdd_k_executor ${_hdd_k_root}/executor/ins_v2_all_reduce_hdd_k_executor.cc)
foreach(_mode host device)
    add_library(hdd_k_${_mode}_executor OBJECT ${_hdd_k_executor})
    target_compile_features(hdd_k_${_mode}_executor PRIVATE cxx_std_17)
    target_include_directories(hdd_k_${_mode}_executor BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/stub ${_hdd_k_root}/template/aicpu)
    target_compile_options(hdd_k_${_mode}_executor PRIVATE -Wall -Wextra -Werror)
    if(TARGET intf_llt_pub)
        target_link_libraries(hdd_k_${_mode}_executor PRIVATE intf_llt_pub)
    endif()
    add_custom_target(hdd_k_${_mode}_symbol_check ALL COMMAND ${CMAKE_COMMAND}
        -DNM=${CMAKE_NM} -DMODE=${_mode} -DOBJECT=$<TARGET_OBJECTS:hdd_k_${_mode}_executor>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake
        DEPENDS hdd_k_${_mode}_executor)
    add_test(NAME hdd_k_${_mode}_symbols COMMAND ${CMAKE_COMMAND}
        -DNM=${CMAKE_NM} -DMODE=${_mode} -DOBJECT=$<TARGET_OBJECTS:hdd_k_${_mode}_executor>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake)
endforeach()
target_compile_definitions(hdd_k_device_executor PRIVATE AICPU_COMPILE)

add_executable(hdd_k_test hdd_k_test.cc hdd_k_model_test.cc
    ${_hdd_k_root}/template/aicpu/ins_temp_all_reduce_hdd_k.cc
    $<TARGET_OBJECTS:hdd_k_host_executor>)
target_compile_features(hdd_k_test PRIVATE cxx_std_17)
target_include_directories(hdd_k_test BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub ${_hdd_k_root}/template/aicpu ${_hdd_k_root}/executor)
target_compile_options(hdd_k_test PRIVATE -Wall -Wextra -Werror)
if(TARGET intf_llt_pub)
    target_link_libraries(hdd_k_test PRIVATE intf_llt_pub)
endif()
add_dependencies(hdd_k_test hdd_k_host_symbol_check hdd_k_device_symbol_check)
add_test(NAME hdd_k_test COMMAND hdd_k_test)
if(TARGET GTest::gtest_main)
    target_link_libraries(hdd_k_test PRIVATE GTest::gtest_main)
    target_compile_definitions(hdd_k_test PRIVATE HDD_K_USE_GTEST)
    if(COMMAND run_llt_test)
        run_llt_test(TARGET hdd_k_test TASK_NUM 1)
    endif()
endif()

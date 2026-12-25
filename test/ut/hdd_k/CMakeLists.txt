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
set(_hdd_k_template ${_hdd_k_root}/template/aicpu/ins_temp_all_reduce_hdd_k.cc)

# Link the HDD(k) registration after the CANN suite's parser and registries.
if(TARGET executor_guards_test)
    target_sources(executor_guards_test PRIVATE
        ${PROJECT_SOURCE_DIR}/src/ops/op_common/dlhcomm_function.cc
        ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/topo_match/topo_match_one_level.cc
        ${_hdd_k_template}
        ${_hdd_k_executor}
        ${CMAKE_CURRENT_SOURCE_DIR}/hdd_k_registration_test.cc)
    target_include_directories(executor_guards_test PRIVATE ${_hdd_k_root}/executor ${_hdd_k_root}/template/aicpu)
    target_link_libraries(executor_guards_test PRIVATE ${CMAKE_DL_LIBS})
elseif(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(STATUS "[UT] HddKRegistration skipped in standalone mode. "
                   "Run 'bash build.sh -u --experimental' with CANN to include it.")
else()
    message(STATUS "[UT] HddKRegistration skipped because executor_guards_test is unavailable. "
                   "See the white_box_guards configuration messages.")
endif()

function(hdd_k_add_symbol_check _mode _target _source)
    add_library(${_target} OBJECT ${_source})
    target_compile_features(${_target} PRIVATE cxx_std_17)
    target_include_directories(${_target} BEFORE PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/stub ${_hdd_k_root}/template/aicpu)
    target_compile_options(${_target} PRIVATE -Wall -Wextra -Werror)
    if(NOT _mode STREQUAL "host")
        target_compile_definitions(${_target} PRIVATE AICPU_COMPILE)
    endif()
    if(TARGET intf_llt_pub)
        target_link_libraries(${_target} PRIVATE intf_llt_pub)
    endif()
    add_custom_target(hdd_k_${_mode}_symbol_check ALL COMMAND ${CMAKE_COMMAND}
        -DNM=${CMAKE_NM} -DMODE=${_mode} -DOBJECT=$<TARGET_OBJECTS:${_target}>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake
        DEPENDS ${_target})
    add_test(NAME hdd_k_${_mode}_symbols COMMAND ${CMAKE_COMMAND}
        -DNM=${CMAKE_NM} -DMODE=${_mode} -DOBJECT=$<TARGET_OBJECTS:${_target}>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.cmake)
endfunction()

hdd_k_add_symbol_check(host hdd_k_host_executor ${_hdd_k_executor})
hdd_k_add_symbol_check(device hdd_k_device_executor ${_hdd_k_executor})
hdd_k_add_symbol_check(device_template hdd_k_device_template ${_hdd_k_template})

add_executable(hdd_k_test hdd_k_test.cc hdd_k_model_test.cc ${_hdd_k_template} $<TARGET_OBJECTS:hdd_k_host_executor>)
target_compile_features(hdd_k_test PRIVATE cxx_std_17)
target_include_directories(hdd_k_test BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub ${_hdd_k_root}/template/aicpu ${_hdd_k_root}/executor)
target_compile_options(hdd_k_test PRIVATE -Wall -Wextra -Werror)
if(TARGET intf_llt_pub)
    target_link_libraries(hdd_k_test PRIVATE intf_llt_pub)
endif()
add_dependencies(hdd_k_test hdd_k_host_symbol_check hdd_k_device_symbol_check hdd_k_device_template_symbol_check)
add_test(NAME hdd_k_test COMMAND hdd_k_test)
if(TARGET GTest::gtest_main)
    target_link_libraries(hdd_k_test PRIVATE GTest::gtest_main)
    target_compile_definitions(hdd_k_test PRIVATE HDD_K_USE_GTEST)
    if(COMMAND run_llt_test)
        run_llt_test(TARGET hdd_k_test TASK_NUM 1)
    endif()
endif()

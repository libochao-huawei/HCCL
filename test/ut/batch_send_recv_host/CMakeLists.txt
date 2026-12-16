# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


add_executable(batch_send_recv_host_test
    batch_send_recv_host_test.cc
    ${PROJECT_SOURCE_DIR}/src/ops/batch_send_recv/algorithm/template/aiv/aiv_temp_batch_send_recv_mesh_1D.cc
)
target_compile_features(batch_send_recv_host_test PRIVATE cxx_std_17)
target_include_directories(batch_send_recv_host_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/aiv
    ${PROJECT_SOURCE_DIR}/src/ops/batch_send_recv/algorithm/template/aiv
    ${PROJECT_SOURCE_DIR}/src/ops/batch_send_recv/algorithm/executor
)
target_link_libraries(batch_send_recv_host_test PRIVATE $<BUILD_INTERFACE:intf_llt_pub> GTest::gtest_main)
run_llt_test(TARGET batch_send_recv_host_test TASK_NUM 1)

# 入口用例：直接编译生产 batch_send_recv.cc，桩掉流程判定与后续步骤，
# 用 --gc-sections 裁掉未触达的函数；CANN 版本头或 ascend_hal 缺失时跳过本用例
set(_bsr_entry_cann_root "${ASCEND_CANN_PACKAGE_PATH}")
if(IS_DIRECTORY "${_bsr_entry_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux")
    set(_bsr_entry_cann_root "${_bsr_entry_cann_root}/${CMAKE_SYSTEM_PROCESSOR}-linux")
endif()
set(_bsr_entry_version_header "${_bsr_entry_cann_root}/include/version/cann_version.h")
if(NOT EXISTS "${_bsr_entry_version_header}")
    message(STATUS "[UT] batch_send_recv_entry skipped: ${_bsr_entry_version_header} not found.")
    return()
endif()
file(STRINGS "${_bsr_entry_version_header}" _bsr_entry_version_line
    REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
if(NOT _bsr_entry_version_line)
    message(STATUS "[UT] batch_send_recv_entry skipped: CANN_VERSION_NUM not found.")
    return()
endif()
string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1"
    _bsr_entry_version_expr "${_bsr_entry_version_line}")
if(NOT _bsr_entry_version_expr MATCHES "^[0-9() \t+*/-]+$")
    message(STATUS "[UT] batch_send_recv_entry skipped: unrecognized CANN_VERSION_NUM expression.")
    return()
endif()
math(EXPR _bsr_entry_cann_version_num "${_bsr_entry_version_expr}" OUTPUT_FORMAT DECIMAL)

# 生产头分散在 src/common 与 src/ops 各层，按实际位置补 include 路径
file(GLOB_RECURSE BSR_ENTRY_HEADERS CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/src/common/*.h" "${PROJECT_SOURCE_DIR}/src/common/*.hpp"
    "${PROJECT_SOURCE_DIR}/src/ops/*.h" "${PROJECT_SOURCE_DIR}/src/ops/*.hpp")
set(BSR_ENTRY_INCLUDE_DIRS
    "${PROJECT_SOURCE_DIR}/include"
    "${PROJECT_SOURCE_DIR}/src/common"
    "${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym"
    "${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym/ccu"
    "${PROJECT_SOURCE_DIR}/src/ops/op_common/inc")
foreach(header IN LISTS BSR_ENTRY_HEADERS)
    get_filename_component(header_dir "${header}" DIRECTORY)
    list(APPEND BSR_ENTRY_INCLUDE_DIRS "${header_dir}")
endforeach()
list(REMOVE_DUPLICATES BSR_ENTRY_INCLUDE_DIRS)

set(_bsr_entry_cann_include_dirs
    "${_bsr_entry_cann_root}/include" "${_bsr_entry_cann_root}/include/hccl"
    "${_bsr_entry_cann_root}/include/hcomm" "${_bsr_entry_cann_root}/include/hcomm/ccu"
    "${_bsr_entry_cann_root}/include/acl" "${_bsr_entry_cann_root}/include/acl/error_codes"
    "${_bsr_entry_cann_root}/include/mmpa" "${_bsr_entry_cann_root}/include/mmpa/sub_inc"
    "${_bsr_entry_cann_root}/pkg_inc" "${_bsr_entry_cann_root}/pkg_inc/base"
    "${_bsr_entry_cann_root}/pkg_inc/hccl" "${_bsr_entry_cann_root}/pkg_inc/hcomm"
    "${_bsr_entry_cann_root}/pkg_inc/hcomm/ccu" "${_bsr_entry_cann_root}/pkg_inc/runtime"
    "${_bsr_entry_cann_root}/pkg_inc/runtime/runtime" "${_bsr_entry_cann_root}/pkg_inc/runtime/runtime/rts"
    "${_bsr_entry_cann_root}/pkg_inc/aicpu" "${_bsr_entry_cann_root}/pkg_inc/aicpu/common"
    "${_bsr_entry_cann_root}/pkg_inc/toolchain" "${_bsr_entry_cann_root}/pkg_inc/profiling")

# 日志宏依赖 libascend_hal，未命中时跳过本用例
find_library(ASCEND_HAL_LIBRARY ascend_hal HINTS
    "${_bsr_entry_cann_root}/devlib"
    "${_bsr_entry_cann_root}/devlib/linux/${CMAKE_SYSTEM_PROCESSOR}"
    "${_bsr_entry_cann_root}/devlib/${CMAKE_SYSTEM_PROCESSOR}"
    "${_bsr_entry_cann_root}/lib64"
    "${ASCEND_CANN_PACKAGE_PATH}/devlib")
if(NOT ASCEND_HAL_LIBRARY)
    message(STATUS "[UT] batch_send_recv_entry skipped: ascend_hal not found.")
    return()
endif()
get_filename_component(ASCEND_HAL_DIR "${ASCEND_HAL_LIBRARY}" DIRECTORY)

add_executable(batch_send_recv_entry_test
    batch_send_recv_entry_test.cc
    ${PROJECT_SOURCE_DIR}/src/ops/batch_send_recv/batch_send_recv.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../common/topo_match/stub/log_stub.cc
)
target_compile_features(batch_send_recv_entry_test PRIVATE cxx_std_17)
# 编译宏与仓内其它直编生产源码的 UT 目标保持一致
target_compile_definitions(batch_send_recv_entry_test PRIVATE
    HOST_COMPILE ORION_MODE OPEN_BUILD_PROJECT CANN_VERSION_NUM=${_bsr_entry_cann_version_num})
# 按函数裁剪入口中未被触达的算法选择/下发路径
target_compile_options(batch_send_recv_entry_test PRIVATE
    -O0 -g -ffunction-sections -fdata-sections -fno-inline -U_FORTIFY_SOURCE)
target_link_options(batch_send_recv_entry_test PRIVATE -Wl,--gc-sections)
target_include_directories(batch_send_recv_entry_test PRIVATE ${BSR_ENTRY_INCLUDE_DIRS})
target_include_directories(batch_send_recv_entry_test SYSTEM PRIVATE ${_bsr_entry_cann_include_dirs})
target_link_directories(batch_send_recv_entry_test PRIVATE
    "${_bsr_entry_cann_root}/lib64"
    "${_bsr_entry_cann_root}/devlib"
    "${_bsr_entry_cann_root}/devlib/${CMAKE_SYSTEM_PROCESSOR}"
    "${ASCEND_HAL_DIR}")
set_target_properties(batch_send_recv_entry_test PROPERTIES
    BUILD_RPATH "${_bsr_entry_cann_root}/lib64;${_bsr_entry_cann_root}/devlib;${ASCEND_HAL_DIR}")
target_link_libraries(batch_send_recv_entry_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
    hcomm acl_rt c_sec unified_dlog runtime mmpa error_manager "${ASCEND_HAL_LIBRARY}")
run_llt_test(TARGET batch_send_recv_entry_test TASK_NUM 1)

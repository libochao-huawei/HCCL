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

add_executable(barrier_rhd_dpu_test
    barrier_rhd_test_stubs.cc
    log_stub.cc
    ${_repo_root}/src/ops/op_common/exec_timeout_manager.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/template_utils.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/alg_v2_template_base.cc
)

target_compile_options(barrier_rhd_dpu_test PRIVATE
    -U_FORTIFY_SOURCE
    -ffunction-sections
    -fdata-sections
)

# 定义 AICPU_COMPILE 使 barrier_rhd_utils.cc 的资源计算不含建链调用（本 UT 不覆盖 CalcRes）；
# 模板数据面不受该宏裁剪，DpuSendRecvWrite 与线程通知原语由桩提供
target_compile_definitions(barrier_rhd_dpu_test PRIVATE AICPU_COMPILE)

target_include_directories(barrier_rhd_dpu_test PRIVATE
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/barrier/algorithm/template/aicpu
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
)

file(GLOB _cann_arch_dirs LIST_DIRECTORIES true "${ASCEND_CANN_PACKAGE_PATH}/*-linux")
# 只处理与本机架构匹配的目录：先加 include 路径，再从同一目录读 CANN 版本号
foreach(_dir ${_cann_arch_dirs})
    if(_dir MATCHES "/${CMAKE_SYSTEM_PROCESSOR}-linux$")
        target_include_directories(barrier_rhd_dpu_test PRIVATE
            ${_dir}/include
            ${_dir}/include/hccl
            ${_dir}/include/hcomm/ccu
            ${_dir}/pkg_inc
            ${_dir}/pkg_inc/hccl
            ${_dir}/pkg_inc/base
            ${_dir}/pkg_inc/hcomm/ccu
        )
        set(_ut_cann_ver_header "${_dir}/include/version/cann_version.h")
        if(EXISTS "${_ut_cann_ver_header}")
            file(STRINGS "${_ut_cann_ver_header}" _ut_cann_ver_line REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
            if(_ut_cann_ver_line)
                string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1"
                    _UT_CANN_VERSION_EXPR "${_ut_cann_ver_line}")
                math(EXPR _UT_CANN_VERSION_NUM "${_UT_CANN_VERSION_EXPR}" OUTPUT_FORMAT DECIMAL)
                target_compile_definitions(barrier_rhd_dpu_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})
                break()
            endif()
        endif()
    endif()
endforeach()

# 生产模板源用到 HCOMM batch 与线程 notify 接口（hcomm_primitives.h），仅在 >= 9.0 的 CANN 上保证可编译；
# REGISTER_TEMPLATE_V2 位于生产源内，注册表实现须一并编入
if(_UT_CANN_VERSION_NUM GREATER_EQUAL 90000000)
    target_sources(barrier_rhd_dpu_test PRIVATE
        barrier_rhd_dpu_test.cc
        ${_repo_root}/src/ops/op_common/algorithm/template/registry/alg_v2_template_register.cc
        ${_repo_root}/src/ops/barrier/algorithm/template/aicpu/barrier_rhd_utils.cc
        ${_repo_root}/src/ops/barrier/algorithm/template/aicpu/ins_temp_barrier_rhd_dpu.cc
    )
endif()

target_link_libraries(barrier_rhd_dpu_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
    -Wl,--gc-sections
)

run_llt_test(TARGET barrier_rhd_dpu_test TASK_NUM 1)

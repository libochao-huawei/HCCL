# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# order_preserved_group: 保序 RS 分组模板 PCIe 布局 UT。

set(_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

set(_ut_include_dirs
    ${_repo_root}/include
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/executor
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/tuner
)

# CANN 版本探测宏（与 reduce_scatter_meshchunk_concur 保持一致）
macro(_detect_cann_version _target)
    set(_cann_root "${ASCEND_CANN_PACKAGE_PATH}")
    if(NOT _cann_root)
        set(_cann_root "$ENV{ASCEND_HOME_PATH}")
    endif()
    if(_cann_root)
        file(GLOB _cann_arch_dirs LIST_DIRECTORIES true "${_cann_root}/*-linux")
        if(NOT _cann_arch_dirs AND (EXISTS "${_cann_root}/include" OR EXISTS "${_cann_root}/pkg_inc"))
            set(_cann_arch_dirs "${_cann_root}")
        endif()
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
                        message(FATAL_ERROR "[UT] Failed to parse CANN_VERSION_NUM from ${_ut_cann_ver_header}")
                    endif()
                    break()
                endif()
            endforeach()
        endif()
    endif()
endmacro()

set(_ut_src
    ${CMAKE_CURRENT_SOURCE_DIR}/ut_stub.cc
    ${_repo_root}/src/common/hcomm_dlsym/hcomm_primitives_dl.cc
    ${_repo_root}/src/common/hcomm_dlsym/hccl_sym_win_dl.cc
    ${_repo_root}/src/common/hcomm_dlsym/hccl_dl.cc
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_order_preserved_group.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/alg_v2_template_base.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/template_utils.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper/alg_data_trans_wrapper.cc
    ${_repo_root}/src/ops/op_common/exec_timeout_manager.cc
)

add_executable(order_preserved_group_test
    ${CMAKE_CURRENT_SOURCE_DIR}/order_preserved_group_test.cc
    ${_ut_src}
)

target_compile_options(order_preserved_group_test PRIVATE
    -U_FORTIFY_SOURCE
    -fno-access-control
)

target_include_directories(order_preserved_group_test PRIVATE ${_ut_include_dirs})

_detect_cann_version(order_preserved_group_test)

target_link_libraries(order_preserved_group_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
    -ldl
)

run_llt_test(TARGET order_preserved_group_test TASK_NUM 1)

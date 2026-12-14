# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set(_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)
set(_nhr_dual_project ${_repo_root}/experimental/ops/all_gather/nhr_dual)
set(_nhr_dual_cann_version 0)
file(GLOB _cann_arch_dirs LIST_DIRECTORIES true "${ASCEND_CANN_PACKAGE_PATH}/*-linux")
foreach(_dir ${_cann_arch_dirs})
    if(_dir MATCHES "/${CMAKE_SYSTEM_PROCESSOR}-linux$" AND EXISTS "${_dir}/include/version/cann_version.h")
        file(STRINGS "${_dir}/include/version/cann_version.h" _version_line REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
        string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1" _version_expr "${_version_line}")
        math(EXPR _nhr_dual_cann_version "${_version_expr}")
        set(_nhr_dual_cann_arch_dir ${_dir})
    endif()
endforeach()
# The kernel uses Ascend 950 UB protocols, which are not declared in CANN 8.5/9.0.
if(_nhr_dual_cann_version GREATER_EQUAL 90100000)
    add_executable(all_gather_nhr_dual_kernel_test
        kernel_test.cc
        kernel_test_helper.cc
        nhr_dual_step_test.cc
        topology_test.cc
        selection_test.cc
        selection_stub.cc
        ${_nhr_dual_project}/selector/all_gather_nhr_dual_selector.cc
        ${_nhr_dual_project}/algorithm/executor/ins_v2_all_gather_nhr_dual_sequence_executor.cc
        ${_nhr_dual_project}/algorithm/executor/ins_v2_all_gather_nhr_dual_sole_executor.cc
        ${_repo_root}/src/ops/op_common/algorithm/executor/executor_v2_base.cc
        ${_repo_root}/src/ops/op_common/algorithm/executor/channel/channel.cc
        ${_repo_root}/src/ops/op_common/algorithm/executor/channel/channel_request.cc
        ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_nhr.cc
        ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D.cc
        ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D_Z_axis_detour.cc
        ${_repo_root}/experimental/ops/all_gather/nhr_dual/algorithm/template/aicpu/ins_temp_all_gather_nhr_dual.cc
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
        ${_repo_root}/src/ops/op_common/algorithm/topo_match/topo_match_base_v2.cc
        ${_repo_root}/src/ops/op_common/algorithm/topo_match/topo_match_one_level.cc
        ${_repo_root}/src/ops/op_common/algorithm/topo_match/topo_match_two_level.cc
        ${_repo_root}/src/common/alg_parse.cc)
    target_compile_options(all_gather_nhr_dual_kernel_test PRIVATE
        -ffunction-sections -fdata-sections -fno-access-control)
    target_include_directories(all_gather_nhr_dual_kernel_test PRIVATE
        ${_nhr_dual_project}
        ${_repo_root}/experimental/ops/all_gather/nhr_dual/algorithm/executor
        ${_repo_root}/experimental/ops/all_gather/nhr_dual/algorithm/template/aicpu
        ${_repo_root}/test/ut/common/topo_match
        ${_repo_root}/src/ops/op_common/inc
        ${_repo_root}/src/ops/op_common
        ${_repo_root}/src/ops/op_common/selector
        ${_repo_root}/src/ops/op_common/selector/pub_inc
        ${_repo_root}/src/ops/op_common/topo_info
        ${_repo_root}/src/ops/op_common/algorithm/template
        ${_repo_root}/src/ops/op_common/algorithm/template/aiv
        ${_repo_root}/src/ops/op_common/algorithm/template/ccu
        ${_repo_root}/src/ops/op_common/algorithm/template/registry
        ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
        ${_repo_root}/src/ops/op_common/algorithm/executor
        ${_repo_root}/src/ops/op_common/algorithm/executor/registry
        ${_repo_root}/src/ops/op_common/algorithm/executor/channel
        ${_repo_root}/src/ops/op_common/algorithm/topo_match
        ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
        ${_repo_root}/src/ops/all_gather/algorithm/template/aiv
        ${_repo_root}/src/ops/all_gather/algorithm/template/ccu
        ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/kernel
        ${_repo_root}/src/common
        ${_repo_root}/src/common/tuner
        ${_repo_root}/src/common/hcomm_dlsym
        ${_repo_root}/src/common/hcomm_dlsym/ccu)
    target_include_directories(all_gather_nhr_dual_kernel_test PRIVATE
        ${_nhr_dual_cann_arch_dir}/include ${_nhr_dual_cann_arch_dir}/include/hccl ${_nhr_dual_cann_arch_dir}/include/hcomm
        ${_nhr_dual_cann_arch_dir}/include/hcomm/ccu ${_nhr_dual_cann_arch_dir}/pkg_inc ${_nhr_dual_cann_arch_dir}/pkg_inc/hccl
        ${_nhr_dual_cann_arch_dir}/pkg_inc/base ${_nhr_dual_cann_arch_dir}/pkg_inc/hcomm/ccu)
    target_compile_definitions(all_gather_nhr_dual_kernel_test PRIVATE
        ENABLE_EXPERIMENTAL CANN_VERSION_NUM=${_nhr_dual_cann_version})
    target_link_directories(all_gather_nhr_dual_kernel_test PRIVATE ${_nhr_dual_cann_arch_dir}/lib64)
    target_link_libraries(all_gather_nhr_dual_kernel_test PRIVATE
        $<BUILD_INTERFACE:intf_llt_pub> GTest::gtest_main c_sec -lpthread -Wl,--gc-sections)

    # Native candidates need only registration; NHR_DUAL uses its real cost and resource probes above.
    add_library(all_gather_nhr_dual_registration OBJECT
        ${_repo_root}/src/ops/all_gather/algorithm/executor/ins_v2_all_gather_sequence_executor_aicpu.cc
        ${_repo_root}/src/ops/all_gather/algorithm/executor/ins_v2_all_gather_sole_executor.cc)
    get_target_property(_nhr_dual_include_dirs all_gather_nhr_dual_kernel_test INCLUDE_DIRECTORIES)
    target_include_directories(all_gather_nhr_dual_registration PRIVATE ${_nhr_dual_include_dirs})
    target_compile_definitions(all_gather_nhr_dual_registration PRIVATE ENABLE_EXPERIMENTAL CANN_VERSION_NUM=${_nhr_dual_cann_version})
    target_compile_options(all_gather_nhr_dual_registration PRIVATE
        -U_FORTIFY_SOURCE -ffunction-sections -fdata-sections -fno-access-control
        -include ${CMAKE_CURRENT_SOURCE_DIR}/registration_stub.h)
    target_link_libraries(all_gather_nhr_dual_registration PRIVATE $<BUILD_INTERFACE:intf_llt_pub>)
    target_sources(all_gather_nhr_dual_kernel_test PRIVATE $<TARGET_OBJECTS:all_gather_nhr_dual_registration>)
    run_llt_test(TARGET all_gather_nhr_dual_kernel_test TASK_NUM 1)
endif()

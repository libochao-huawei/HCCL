# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

set(_broadcast_sequence_executor_ut_include_dirs
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src/common
    ${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym
    ${PROJECT_SOURCE_DIR}/src/common/hcomm_dlsym/ccu
    ${PROJECT_SOURCE_DIR}/src/ops
    ${PROJECT_SOURCE_DIR}/src/ops/op_common
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/inc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector/inc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/topo_info
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/channel
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/registry
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/registry
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/aicpu
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/wrapper
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/topo_match
    ${PROJECT_SOURCE_DIR}/src/ops/broadcast/algorithm/executor
)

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
                endif()
                break()
            endif()
        endforeach()
    endif()
endmacro()

add_executable(broadcast_sequence_executor_test broadcast_sequence_executor_test.cc)

target_compile_options(broadcast_sequence_executor_test PRIVATE
    -U_FORTIFY_SOURCE
)

target_include_directories(broadcast_sequence_executor_test PRIVATE
    ${_broadcast_sequence_executor_ut_include_dirs}
)

_detect_cann_version(broadcast_sequence_executor_test)

target_link_libraries(broadcast_sequence_executor_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
)

run_llt_test(TARGET broadcast_sequence_executor_test TASK_NUM 1)

# DpuBroadcastSequenceMeshConcurRHDRHD 的 GenTempResource UT：编入三级执行器源文件及其注册闭包
# （Scatter/AllGather 模板与公共实现），HCOMM 原语与 DPU 批量搬运由 test/ut/common/rhd_ut_stub.cc 桩满足。
# 生产源依赖 CANN >= 9.0 的 HCOMM batch / DPU wrapper 接口，低版本不编译本目标（版本号由上面的
# _detect_cann_version 设置，口径同 all_gather_rhd_dpu）
if(_UT_CANN_VERSION_NUM GREATER_EQUAL 90000000)
set(_broadcast_sequence_executor_rhd_dpu_src
    # alg_parse.cc 置于最前：其 TU 级静态表须先于执行器注册的静态初始化构造
    ${PROJECT_SOURCE_DIR}/src/common/alg_parse.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/broadcast_sequence_executor_rhd_dpu_test.cc
    ${PROJECT_SOURCE_DIR}/test/ut/common/rhd_ut_stub.cc
    ${PROJECT_SOURCE_DIR}/src/ops/broadcast/algorithm/executor/ins_v2_broadcast_sequence_executor_aicpu_3level.cc
    # DpuBroadcastSequenceMeshConcurRHDRHD 的注册宏位于本源文件
    ${PROJECT_SOURCE_DIR}/src/ops/broadcast/algorithm/executor/ins_v2_broadcast_sequence_rhd_executor.cc
    # 执行器注册引用的 Scatter 模板
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/aicpu/aicpu_temp_scatter_mesh_1D_Z_axis_detour.cc
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/aicpu/ins_temp_scatter_mesh_1D.cc
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/aicpu/ins_temp_scatter_nhr.cc
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/aicpu/ins_temp_scatter_rhd.cc
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/aicpu/ins_temp_scatter_rhd_dpu_inter_node.cc
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/rhd_scatter_step.cc
    # 执行器注册引用的 AllGather 模板
    ${PROJECT_SOURCE_DIR}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D.cc
    ${PROJECT_SOURCE_DIR}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_mesh_1D_Z_axis_detour.cc
    ${PROJECT_SOURCE_DIR}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_nhr.cc
    ${PROJECT_SOURCE_DIR}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_rhd.cc
    ${PROJECT_SOURCE_DIR}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_rhd_dpu.cc
    # 公共实现
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/template_utils.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/registry/alg_v2_template_register.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/wrapper/alg_data_trans_wrapper.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/wrapper/dpu_alg_data_trans_wrapper.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/alg_v2_template_base.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/ccu_alg_template_base.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/executor_base.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/executor_v2_base.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/registry/coll_alg_v2_exec_registry.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/channel/channel.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/executor/channel/channel_request.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/topo_match/topo_match_base_v2.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/topo_match/topo_match_two_level.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/topo_match/topo_match_three_level.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector/algo_name_mapper.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector/auto_selector_base.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector/cost_model.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/exec_timeout_manager.cc
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/ccu_log.cc
)

add_executable(broadcast_sequence_executor_rhd_dpu_test ${_broadcast_sequence_executor_rhd_dpu_src})

target_compile_options(broadcast_sequence_executor_rhd_dpu_test PRIVATE
    -U_FORTIFY_SOURCE
)

target_include_directories(broadcast_sequence_executor_rhd_dpu_test PRIVATE
    ${_broadcast_sequence_executor_ut_include_dirs}
    ${PROJECT_SOURCE_DIR}/src/common/tuner
    ${PROJECT_SOURCE_DIR}/src/common/op_graph
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/aicpu/task_cache
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/aiv
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/dpu
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/algorithm/template/ccu
    ${PROJECT_SOURCE_DIR}/src/ops/op_common/selector/pub_inc
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template
    ${PROJECT_SOURCE_DIR}/src/ops/scatter/algorithm/template/aicpu
    ${PROJECT_SOURCE_DIR}/src/ops/all_gather/algorithm/template/aicpu
)

_detect_cann_version(broadcast_sequence_executor_rhd_dpu_test)

target_link_libraries(broadcast_sequence_executor_rhd_dpu_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
)

run_llt_test(TARGET broadcast_sequence_executor_rhd_dpu_test TASK_NUM 1)
endif()

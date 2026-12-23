# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# nhr_unequal_channels: reduce_scatter/broadcast/all_reduce/all_gather/scatter 五个 NHR 模板链路数不等的
# min/max 契约 UT。轻量目标，仅编入被测模板 + 框架方法链；被测接口 SetchannelsPerRank 直接接收通道图，
# 不经过通道申请；CalcRes 用例走资源路径，ut_stub.cc 的通道申请桩固定返回"3 个对端各 2 条链路"的通道图，
# 并对通道申请与全域扫描计数(仅闭合链接)。残余未定义符号按 ut_stub.cc 注释追加即可。
# reduce 的全域钳制在 KernelRun 运行期生效，依赖执行期资源，由 checker 仿真回归覆盖(71 布局)，不在本 UT 展开。
# 并行广播执行器的执行期链路校准门(broadcast_parallel_executor_utils.h，仅头文件)在本目标一并覆盖。

set(_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

set(_ut_include_dirs
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/broadcast/algorithm/template
    ${_repo_root}/src/ops/broadcast/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_reduce/algorithm/template
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_gather/algorithm/template
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
    ${_repo_root}/src/ops/scatter/algorithm/template
    ${_repo_root}/src/ops/scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/broadcast/algorithm/executor
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/tuner
)

# CANN 版本探测宏（与 all_gather_mesh_1d_detour 保持一致）。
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
    # 被测: reduce_scatter / broadcast / all_reduce / all_gather / scatter 的 NHR 模板
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu/ins_temp_reduce_scatter_nhr.cc
    ${_repo_root}/src/ops/broadcast/algorithm/template/aicpu/ins_temp_broadcast_nhr.cc
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu/ins_temp_all_reduce_nhr.cc
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu/ins_temp_all_gather_nhr.cc
    ${_repo_root}/src/ops/scatter/algorithm/template/aicpu/ins_temp_scatter_nhr.cc
    # 框架方法链（GetRes/线程数/通道计数/注册）
    ${_repo_root}/src/ops/op_common/algorithm/template/alg_v2_template_base.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/template_utils.cc
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper/alg_data_trans_wrapper.cc
    ${_repo_root}/src/ops/op_common/exec_timeout_manager.cc
    ${_repo_root}/src/ops/op_common/selector/cost_model.cc
    ${_repo_root}/src/ops/op_common/selector/algo_name_mapper.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/selector/auto_selector_base.cc
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry/coll_alg_v2_exec_registry.cc
    ${_repo_root}/src/common/alg_parse.cc
)

add_executable(nhr_unequal_channels_test
    ${CMAKE_CURRENT_SOURCE_DIR}/nhr_unequal_channels_test.cc
    ${_ut_src}
)

target_compile_options(nhr_unequal_channels_test PRIVATE
    -U_FORTIFY_SOURCE
)

target_include_directories(nhr_unequal_channels_test PRIVATE ${_ut_include_dirs})

_detect_cann_version(nhr_unequal_channels_test)

target_link_libraries(nhr_unequal_channels_test PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub>
    GTest::gtest_main
    -lpthread
    -ldl
)

run_llt_test(TARGET nhr_unequal_channels_test TASK_NUM 1)

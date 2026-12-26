# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# AllToAllV/VC Pairwise 选路修复的生产注册直连 UT：
# wrap/ins_v2_all_to_all_v_attrs_wrap.cc 以 #include 生产源文件的方式执行
# REGISTER_ALG_ATTRS 注册（屏蔽 REGISTER_EXEC_V2），断言 AlgAttrsRegistry 中
# topoCustomCheck/topoPriorityCheck 的真实生产行为，src/ 生产代码零改动、零复刻。

set(_repo_root ${CMAKE_CURRENT_SOURCE_DIR}/../../..)

# 链接顺序约束：.init_array 按目标文件链接顺序执行。alg_parse.cc 的维度映射表
# （EngineTypes / OpTypes / ExecutorTypes / AlgoTypes）原为 TU 级 static const，
# 存在跨 TU 静态初始化顺序未定义风险（REGISTER_ALG_ATTRS 静态注册经 ParseAlgName
# -> GetAlgoExecutors 读取这些表）。现已改为 Meyers singleton（函数内 static），
# 初始化时机由首次调用决定，不再依赖链接顺序；此处生产源文件排在 wrap 之前仅为保持
# 既有结构，不构成正确性约束。

# ASCEND_HOME_PATH 与版本探测前置到 target 定义之前：校验不通过时 return() 跳过本目标，
# 避免遗留半成品 target 阻断全量构建（对齐 channel_process_link / ccu_resource_expansion）。
set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
    set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH}/x86_64-linux")
else()
    set(ASCEND_HOME_PATH "${ASCEND_HOME_PATH}/aarch64-linux")
endif()

# 前向兼容：探测 CANN 版本号。缺少该宏时 dlsym_common.h 中的桩类型块会启用，
# 与 CANN 公共头重复定义导致 conflicting declaration，因此版本不可用时跳过本目标。
set(_ut_cann_ver_header "${ASCEND_HOME_PATH}/include/version/cann_version.h")
set(_ut_cann_ver_line "")
if(EXISTS "${_ut_cann_ver_header}")
    file(STRINGS "${_ut_cann_ver_header}" _ut_cann_ver_line
         REGEX "^#define[ \t]+CANN_VERSION_NUM[ \t]+")
endif()
if(_ut_cann_ver_line STREQUAL "")
    message(STATUS "[UT] alg_attrs skipped: no CANN_VERSION_NUM found in ${_ut_cann_ver_header}.")
    return()
endif()
string(REGEX REPLACE "^#define[ \t]+CANN_VERSION_NUM[ \t]+(.+)$" "\\1"
    _UT_CANN_VERSION_EXPR "${_ut_cann_ver_line}")
# math(EXPR) 支持纯数字与+-*/()算术表达式，但宏引用等其他形式会 FATAL_ERROR，
# 先校验字符集再计算（对齐 channel_process_link / ccu_resource_expansion）。
if(NOT _UT_CANN_VERSION_EXPR MATCHES "^[0-9() \t+*/-]+$")
    message(STATUS "[UT] alg_attrs skipped: CANN_VERSION_NUM expression '${_UT_CANN_VERSION_EXPR}' "
        "is not pure arithmetic.")
    return()
endif()
math(EXPR _UT_CANN_VERSION_NUM "${_UT_CANN_VERSION_EXPR}" OUTPUT_FORMAT DECIMAL)
message(STATUS "[UT] alg_attrs Detected CANN_VERSION_NUM = ${_UT_CANN_VERSION_NUM}")

add_executable(pairwise_alg_attrs_test
    # 生产源码：attrs 注册表 + 算法名解析（真实实现）
    ${_repo_root}/src/common/alg_parse.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/algorithm/topo_match/topo_match_base_v2.cc
    # 既有 UT 桩：日志 / securec
    ${_repo_root}/test/ut/common/topo_match/stub/log_stub.cc
    ${_repo_root}/test/ut/selector_engine/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/pairwise_alg_attrs_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/pairwise_alg_attrs_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/ins_v2_all_to_all_v_attrs_wrap.cc
)

target_include_directories(pairwise_alg_attrs_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/all_to_all_v/algorithm/executor
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template/aiv
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template/ccu
    ${ASCEND_HOME_PATH}/pkg_inc
    ${ASCEND_HOME_PATH}/pkg_inc/base
    ${ASCEND_HOME_PATH}/pkg_inc/hccl
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm/ccu
)

target_compile_options(pairwise_alg_attrs_test PRIVATE
    -U_FORTIFY_SOURCE
    -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++14>
)

target_compile_definitions(pairwise_alg_attrs_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})

target_link_libraries(pairwise_alg_attrs_test PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    GTest::gtest
    GTest::gtest_main
    -lpthread
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -lpthread
)

run_llt_test(TARGET pairwise_alg_attrs_test TASK_NUM 1)

# AicpuAllGatherSoleNHR opCustomCheck 过滤条件（serverNum==2 收窄）的生产注册契约测试：
# 同 wrap 直连范式（wrap/ins_v2_all_gather_sole_attrs_wrap.cc 屏蔽 REGISTER_EXEC_V2、
# #include 生产源文件执行 REGISTER_ALG_ATTRS），断言 AlgAttrsRegistry 中
# opCustomCheck 的真实生产行为，src/ 生产代码零改动、零复刻。
add_executable(all_gather_sole_attrs_test
    # 生产源码：attrs 注册表 + 算法名解析（真实实现）
    ${_repo_root}/src/common/alg_parse.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    # 既有 UT 桩：日志 / securec
    ${_repo_root}/test/ut/common/topo_match/stub/log_stub.cc
    ${_repo_root}/test/ut/selector_engine/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/all_gather_sole_attrs_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/all_gather_sole_nhr_attrs_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/ins_v2_all_gather_sole_attrs_wrap.cc
)

target_include_directories(all_gather_sole_attrs_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/op_graph
    ${_repo_root}/src/ops
    ${_repo_root}/src/ops/interface_graph_mode
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu/task_cache
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/op_common/algorithm/template/dpu
    ${_repo_root}/src/ops/all_gather/algorithm/executor
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_gather/algorithm/template/aiv
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/kernel
    ${ASCEND_HOME_PATH}/pkg_inc
    ${ASCEND_HOME_PATH}/pkg_inc/base
    ${ASCEND_HOME_PATH}/pkg_inc/hccl
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm/ccu
)

target_compile_options(all_gather_sole_attrs_test PRIVATE
    -U_FORTIFY_SOURCE
    -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++17>
)

target_compile_definitions(all_gather_sole_attrs_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})

target_link_libraries(all_gather_sole_attrs_test PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    GTest::gtest
    GTest::gtest_main
    -lpthread
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -lpthread
)

run_llt_test(TARGET all_gather_sole_attrs_test TASK_NUM 1)

# AicpuReduceParallelNHRNHR 二级拓扑放开（minTopoLevelNum 3→2）的生产注册直连 UT：
# wrap/reduce_parallel_attrs_wrap.cc 屏蔽 REGISTER_EXECUTOR_BY_FOUR_TEMPS、#include 生产源
# 执行 REGISTER_ALG_ATTRS，断言 AlgAttrsRegistry 中 attrs 契约与 topoCustomCheck 真实行为；
# 并编入真实 cost_model.cc，经 CheckAlgoMatchTopoWithReason（选路真过滤缝隙）断言硬 attrs
# （min/maxTopoLevelNum、supportLevel0Topos 掩码、isSupportLevel0PcieMix 门）与软策略叠加后的
# 放行结果。CostModelManager 系符号由真实实现提供，不引入 test/ut/reduce 的哨兵桩。
add_executable(reduce_parallel_nhrnhr_attrs_test
    # 生产源码：算法名解析 + attrs 注册表 + 执行器注册表 + 选路过滤缝隙（真实实现）
    ${_repo_root}/src/common/alg_parse.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry/coll_alg_v2_exec_registry.cc
    ${_repo_root}/src/ops/op_common/selector/cost_model.cc
    # 既有 UT 桩：日志 / securec
    ${_repo_root}/test/ut/common/topo_match/stub/log_stub.cc
    ${_repo_root}/test/ut/selector_engine/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/reduce_parallel_attrs_gate_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/reduce_parallel_nhrnhr_attrs_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/reduce_parallel_attrs_wrap.cc
)

target_include_directories(reduce_parallel_nhrnhr_attrs_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/common
    ${_repo_root}/src/common/tuner
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/op_graph
    ${_repo_root}/src/ops
    ${_repo_root}/src/ops/interface_graph_mode
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu/task_cache
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/dpu
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/reduce
    ${_repo_root}/src/ops/reduce/algorithm/executor
    ${_repo_root}/src/ops/reduce/selector
    ${_repo_root}/src/ops/reduce/algorithm/template
    ${_repo_root}/src/ops/reduce/algorithm/template/aicpu
    ${_repo_root}/src/ops/reduce/algorithm/template/aiv
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu
    ${ASCEND_HOME_PATH}/pkg_inc
    ${ASCEND_HOME_PATH}/pkg_inc/base
    ${ASCEND_HOME_PATH}/pkg_inc/hccl
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm/ccu
)

target_compile_options(reduce_parallel_nhrnhr_attrs_test PRIVATE
    -U_FORTIFY_SOURCE
    -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++17>
)

target_compile_definitions(reduce_parallel_nhrnhr_attrs_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})

target_link_libraries(reduce_parallel_nhrnhr_attrs_test PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    GTest::gtest
    GTest::gtest_main
    -lpthread
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -lpthread
)

run_llt_test(TARGET reduce_parallel_nhrnhr_attrs_test TASK_NUM 1)

# CCU 算法框数(level1 维度)硬前提的生产注册直连 UT：
# 删除 maxSupportRankSize 64 卡产品档后，AG/RS parallel 注册的框数上界由
# topoPrecondCheck（CalcFrameNum <= MAX_FRAME_NUM_FOR_CCU_ALGO）兜底。
# wrap/ccu_frame_precond_attrs_wrap.cc 屏蔽 REGISTER_EXECUTOR_BY_TWO_TEMPS、
# #include 生产源执行 REGISTER_ALG_ATTRS，断言框数 15/16/17 边界与 65+ rank 放行矩阵。
add_executable(ccu_frame_precond_attrs_test
    # 生产源码：算法名解析 + attrs 注册表（真实实现）
    ${_repo_root}/src/common/alg_parse.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/selector/auto_selector_base.cc
    # 既有 UT 桩：日志 / securec
    ${_repo_root}/test/ut/common/topo_match/stub/log_stub.cc
    ${_repo_root}/test/ut/selector_engine/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/ccu_frame_precond_attrs_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/ccu_frame_precond_attrs_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/ccu_frame_precond_attrs_wrap.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/rs_frame_precond_attrs_wrap.cc
)

target_include_directories(ccu_frame_precond_attrs_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/common
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/ops
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu/task_cache
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/dpu
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/executor
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_gather/algorithm/template/aiv
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/reduce/algorithm/executor
    ${_repo_root}/src/ops/reduce/algorithm/template
    ${_repo_root}/src/ops/reduce/algorithm/template/aicpu
    ${_repo_root}/src/ops/reduce/algorithm/template/aiv
    ${_repo_root}/src/ops/reduce/algorithm/template/ccu
    ${_repo_root}/src/ops/all_reduce/algorithm/template/aicpu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/executor
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/aiv
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu
    ${_repo_root}/src/ops/reduce_scatter/algorithm/template/ccu/kernel
    ${ASCEND_HOME_PATH}/pkg_inc
    ${ASCEND_HOME_PATH}/pkg_inc/base
    ${ASCEND_HOME_PATH}/pkg_inc/hccl
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm/ccu
)

target_compile_options(ccu_frame_precond_attrs_test PRIVATE
    -U_FORTIFY_SOURCE
    -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++17>
)

target_compile_definitions(ccu_frame_precond_attrs_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})

target_link_libraries(ccu_frame_precond_attrs_test PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    GTest::gtest
    GTest::gtest_main
    -lpthread
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -lpthread
)

run_llt_test(TARGET ccu_frame_precond_attrs_test TASK_NUM 1)

# AicpuAllToAllV/VC SequenceMeshMesh level0 准入放开（PR#4825）的生产注册直连 UT：
# 同 wrap 直连范式（wrap/ins_v2_all_to_all_v_sequence_attrs_wrap.cc 屏蔽
# REGISTER_EXECUTOR_BY_TOPO、#include 生产源执行 REGISTER_ALG_ATTRS），并编入真实
# cost_model.cc，经 CheckAlgoMatchTopoWithReason（选路真过滤缝隙）断言硬 attrs 与软策略
# 叠加后的真实放行结果；链接桩复用 reduce_parallel_attrs_gate_stub.cc（cost_model 门缝隙
# 的通用最小链接符号集，同款桩语义）。
add_executable(all_toall_v_sequence_attrs_test
    # 生产源码：算法名解析 + attrs 注册表 + 执行器注册表 + 选路过滤缝隙 + GCD 判定（真实实现）
    ${_repo_root}/src/common/alg_parse.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry/coll_alg_v2_exec_registry.cc
    ${_repo_root}/src/ops/op_common/selector/cost_model.cc
    ${_repo_root}/src/ops/op_common/algorithm/topo_match/topo_match_base_v2.cc
    # 既有 UT 桩：日志 / securec / cost_model 门缝隙
    ${_repo_root}/test/ut/common/topo_match/stub/log_stub.cc
    ${_repo_root}/test/ut/selector_engine/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/reduce_parallel_attrs_gate_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/all_toall_v_sequence_attrs_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/ins_v2_all_to_all_v_sequence_attrs_wrap.cc
)

target_include_directories(all_toall_v_sequence_attrs_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/common
    ${_repo_root}/src/common/tuner
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/op_graph
    ${_repo_root}/src/ops
    ${_repo_root}/src/ops/interface_graph_mode
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu/task_cache
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/dpu
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/all_to_all_v/algorithm/executor
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template/aiv
    ${_repo_root}/src/ops/all_to_all_v/algorithm/template/ccu
    ${ASCEND_HOME_PATH}/pkg_inc
    ${ASCEND_HOME_PATH}/pkg_inc/base
    ${ASCEND_HOME_PATH}/pkg_inc/hccl
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm/ccu
)

target_compile_options(all_toall_v_sequence_attrs_test PRIVATE
    -U_FORTIFY_SOURCE
    -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++17>
)

target_compile_definitions(all_toall_v_sequence_attrs_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})

target_link_libraries(all_toall_v_sequence_attrs_test PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    GTest::gtest
    GTest::gtest_main
    -lpthread
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -lpthread
)

run_llt_test(TARGET all_toall_v_sequence_attrs_test TASK_NUM 1)

# NHRNHR 对称内存标志（isSupportSymmetricMemory）生产注册契约与 cost model savedB 白名单 UT：
# 经 wrap 直编两个 executor 生产源文件执行 REGISTER_ALG_ATTRS（executor 注册宏置空），
# 并编入真实 cost_model.cc，断言标记/未标记算法的 savedB 保留与清零行为。
add_executable(nhrnhr_sym_attrs_test
    # 生产源码：算法名解析 + attrs 注册表 + 执行器注册表 + cost model（真实实现）
    ${_repo_root}/src/common/alg_parse.cc
    ${_repo_root}/src/ops/op_common/selector/alg_attrs_registry.cc
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry/coll_alg_v2_exec_registry.cc
    ${_repo_root}/src/ops/op_common/selector/cost_model.cc
    # 既有 UT 桩：日志 / securec / cost_model 门缝隙
    ${_repo_root}/test/ut/common/topo_match/stub/log_stub.cc
    ${_repo_root}/test/ut/selector_engine/stub/securec_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/stub/reduce_parallel_attrs_gate_stub.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/nhrnhr_sym_attrs_test.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/ins_v2_all_gather_parallel_sym_attrs_wrap.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/wrap/ins_v2_broadcast_parallel_sym_attrs_wrap.cc
)

target_include_directories(nhrnhr_sym_attrs_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/stub
    ${_repo_root}/src/common
    ${_repo_root}/src/common/tuner
    ${_repo_root}/src/common/hcomm_dlsym
    ${_repo_root}/src/common/hcomm_dlsym/ccu
    ${_repo_root}/src/common/op_graph
    ${_repo_root}/src/ops
    ${_repo_root}/src/ops/interface_graph_mode
    ${_repo_root}/src/ops/op_common/inc
    ${_repo_root}/src/ops/op_common
    ${_repo_root}/src/ops/op_common/selector
    ${_repo_root}/src/ops/op_common/selector/pub_inc
    ${_repo_root}/src/ops/op_common/topo_info
    ${_repo_root}/src/ops/op_common/algorithm/executor
    ${_repo_root}/src/ops/op_common/algorithm/executor/registry
    ${_repo_root}/src/ops/op_common/algorithm/executor/channel
    ${_repo_root}/src/ops/op_common/algorithm/topo_match
    ${_repo_root}/src/ops/op_common/algorithm/template
    ${_repo_root}/src/ops/op_common/algorithm/template/registry
    ${_repo_root}/src/ops/op_common/algorithm/template/wrapper
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu
    ${_repo_root}/src/ops/op_common/algorithm/template/aicpu/task_cache
    ${_repo_root}/src/ops/op_common/algorithm/template/aiv
    ${_repo_root}/src/ops/op_common/algorithm/template/dpu
    ${_repo_root}/src/ops/op_common/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/executor
    ${_repo_root}/src/ops/all_gather/algorithm/template/aicpu
    ${_repo_root}/src/ops/all_gather/algorithm/template/aiv
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu
    ${_repo_root}/src/ops/all_gather/algorithm/template/ccu/kernel
    ${_repo_root}/src/ops/broadcast/algorithm/executor
    ${_repo_root}/src/ops/broadcast/algorithm/template/aicpu
    ${_repo_root}/src/ops/broadcast/algorithm/template/ccu
    ${_repo_root}/src/ops/scatter/algorithm/template/aicpu
    ${_repo_root}/src/ops/scatter/algorithm/template/ccu
    ${_repo_root}/src/ops/scatter/algorithm/template/ccu/kernel
    ${ASCEND_HOME_PATH}/pkg_inc
    ${ASCEND_HOME_PATH}/pkg_inc/base
    ${ASCEND_HOME_PATH}/pkg_inc/hccl
    ${ASCEND_HOME_PATH}/include
    ${ASCEND_HOME_PATH}/include/hccl
    ${ASCEND_HOME_PATH}/include/hcomm
    ${ASCEND_HOME_PATH}/include/hcomm/ccu
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm
    ${ASCEND_HOME_PATH}/pkg_inc/hcomm/ccu
)

target_compile_options(nhrnhr_sym_attrs_test PRIVATE
    -U_FORTIFY_SOURCE
    -g --coverage -fprofile-arcs -ftest-coverage -fno-access-control
    $<$<COMPILE_LANGUAGE:CXX>:-std=c++17>
)

target_compile_definitions(nhrnhr_sym_attrs_test PRIVATE CANN_VERSION_NUM=${_UT_CANN_VERSION_NUM})

target_link_libraries(nhrnhr_sym_attrs_test PRIVATE
    $<BUILD_INTERFACE:intf_pub>
    GTest::gtest
    GTest::gtest_main
    -lpthread
    -Wl,--whole-archive
    -Wl,--no-whole-archive
    -lgcov
    -lrt
    -lpthread
)

run_llt_test(TARGET nhrnhr_sym_attrs_test TASK_NUM 1)

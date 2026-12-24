# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# The host and AICPU projects configure independently. Neither needs an opt-in.
if(NOT STATIC_MODE AND NOT HCCL_CANN_COMPAT_850 AND NOT "$ENV{HCCL_MC2_LEGACY}" STREQUAL "OFF"
    AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
    AND (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$"
        OR (PRODUCT_SIDE STREQUAL "host" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")))
    if(PRODUCT_SIDE STREQUAL "host")
        set(native hccl)
        set(bridge hccl_mc2_compat)
        set(bridge_map "${CMAKE_CURRENT_LIST_DIR}/compat.map")
    else()
        set(native hccl_aicpu_kernel)
        set(bridge scatter_aicpu_kernel)
        set(bridge_map "${CMAKE_CURRENT_LIST_DIR}/device.map")
    endif()

    get_target_property(libs ${native} LINK_LIBRARIES)
    # Host adapters use the native registry. Only the AICPU bridge needs its own algorithms.
    set(adapter_targets mc2_adapter)
    if(PRODUCT_SIDE STREQUAL "host")
        add_library(mc2_adapter OBJECT ${CMAKE_CURRENT_LIST_DIR}/adapter.cc)
        target_sources(hccl PRIVATE $<TARGET_OBJECTS:mc2_adapter>)
        add_library(hccl_mc2_compat SHARED ${CMAKE_CURRENT_LIST_DIR}/bridge.cc)
        target_link_libraries(hccl_mc2_compat PRIVATE runtime_headers acl_rt)
    else()
        # Pull only referenced objects from the current source tree. Keep the
        # executor registration units explicitly, as they rely on static constructors.
        get_target_property(sources ${native} SOURCES)
        list(FILTER sources INCLUDE REGEX "[.](cc|cpp)$")
        # Keep retry TLS in the native kernel only.
        list(REMOVE_ITEM sources "${CMAKE_CURRENT_SOURCE_DIR}/common/log.cc")
        list(APPEND sources "${CMAKE_CURRENT_LIST_DIR}/log.cc")
        set(registrations ${sources})
        list(FILTER registrations INCLUDE REGEX "/ins_v2_all_(to_all_v_sole_executor|reduce_((sole|parallel|omnipipe)_executor|sequence_executor_aicpu(_3level)?))[.]cc$")
        list(REMOVE_ITEM sources ${registrations})
        add_library(mc2_algorithms STATIC ${sources})
        add_library(mc2_adapter OBJECT ${CMAKE_CURRENT_LIST_DIR}/adapter.cc ${registrations})
        list(APPEND adapter_targets mc2_algorithms)
    endif()
    foreach(target IN LISTS adapter_targets)
        foreach(prop IN ITEMS INCLUDE_DIRECTORIES COMPILE_OPTIONS COMPILE_DEFINITIONS)
            get_target_property(values ${native} ${prop})
            if(values)
                set_property(TARGET ${target} PROPERTY ${prop} "${values}")
            endif()
        endforeach()
        target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/ops/op_common/topo_info)
        target_link_libraries(${target} PRIVATE ${libs})
        set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
        target_compile_options(${target} PRIVATE -ffunction-sections -fdata-sections -fno-strict-aliasing
            $<$<CXX_COMPILER_ID:GNU>:-fno-gnu-unique>)
    endforeach()

    if(NOT PRODUCT_SIDE STREQUAL "host")
        # Localize current C++ definitions before introducing the old entry points.
        # No renaming or compiler flags on native HCCL targets.
        set(group "${CMAKE_CURRENT_BINARY_DIR}/mc2_group.o")
        set(isolated "${CMAKE_CURRENT_BINARY_DIR}/mc2_isolated.o")
        add_custom_command(OUTPUT "${isolated}"
            COMMAND ${CMAKE_CXX_COMPILER} -nostdlib -r -o "${group}"
                $<TARGET_OBJECTS:mc2_adapter> $<TARGET_FILE:mc2_algorithms>
            COMMAND ${CMAKE_OBJCOPY} -G Mc2Create -G Mc2Select -G Mc2Init "${group}" "${isolated}"
            DEPENDS mc2_adapter $<TARGET_OBJECTS:mc2_adapter> mc2_algorithms
            BYPRODUCTS "${group}" COMMAND_EXPAND_LISTS VERBATIM)
        add_library(${bridge} SHARED ${CMAKE_CURRENT_LIST_DIR}/bridge.cc "${isolated}")
        target_link_libraries(${bridge} PRIVATE ${libs})
    endif()
    target_link_options(${bridge} PRIVATE -Wl,-Bsymbolic,--gc-sections,-z,now,-z,relro,-z,noexecstack
        "-Wl,--version-script=${bridge_map}" $<$<CONFIG:Release>:-s>)
    set_property(TARGET ${bridge} APPEND PROPERTY LINK_DEPENDS "${bridge_map}")
    if(PRODUCT_SIDE STREQUAL "host")
        target_compile_definitions(hccl_mc2_compat PRIVATE HOST_COMPILE _GLIBCXX_USE_CXX11_ABI=0)
        target_link_libraries(hccl_mc2_compat PRIVATE ${CMAKE_DL_LIBS})
        install(TARGETS hccl_mc2_compat LIBRARY DESTINATION ${INSTALL_LIBRARY_DIR} COMPONENT hccl)
        target_link_libraries(hccl PRIVATE -Wl,--push-state,--no-as-needed hccl_mc2_compat -Wl,--pop-state)
    else()
        target_link_directories(scatter_aicpu_kernel PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/devlib/device)
    endif()
    include("${CMAKE_CURRENT_LIST_DIR}/verify_package.cmake")
endif()

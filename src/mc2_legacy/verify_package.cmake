# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# The Host bridge must not add a TLS module. Device algorithms may inherit
# TLS from native HCCL, so report the segment and continue checking exports.
function(mc2_check_tls library severity)
    execute_process(COMMAND "${CMAKE_READELF}" -lW "${library}"
        RESULT_VARIABLE status OUTPUT_VARIABLE headers ERROR_VARIABLE error)
    if(NOT "${status}" STREQUAL "0")
        message(FATAL_ERROR "MC2 readelf failed: ${CMAKE_READELF} -lW ${library}\n"
            "status=${status}\nstderr=${error}")
    endif()
    if(headers MATCHES "[\n\r][ \t]*(TLS[ \t]+[^\r\n]*)")
        message(${severity} "MC2 bridge contains PT_TLS: ${library}\n${CMAKE_MATCH_1}")
    endif()
endfunction()

# The 9.2 server treats Init as optional. Missing it would select the 9.1 vtable.
if(TARGET scatter_aicpu_kernel)
    if(NOT CMAKE_READELF)
        find_program(CMAKE_READELF NAMES readelf llvm-readelf REQUIRED)
    endif()
    add_custom_command(TARGET scatter_aicpu_kernel POST_BUILD
        COMMAND "${CMAKE_COMMAND}" "-DMC2_DEVICE_SO=$<TARGET_FILE:scatter_aicpu_kernel>"
            "-DCMAKE_READELF=${CMAKE_READELF}" -P "${CMAKE_CURRENT_LIST_FILE}"
        VERBATIM)
    return()
endif()

if(DEFINED MC2_DEVICE_SO)
    mc2_check_tls("${MC2_DEVICE_SO}" STATUS)
    execute_process(COMMAND "${CMAKE_READELF}" --dyn-syms --wide "${MC2_DEVICE_SO}"
        RESULT_VARIABLE status OUTPUT_VARIABLE symbols)
    if(NOT status EQUAL 0)
        message(FATAL_ERROR "Cannot inspect MC2 device exports in ${MC2_DEVICE_SO}")
    endif()
    set(factory "_ZN8ops_hccl21CollAlgExecRegistryV210GetAlgExecE11HcclCMDTypeRK")
    foreach(symbol IN ITEMS
            "_ZN8ops_hccl21CollAlgExecRegistryV28InstanceEv"
            "${factory}NSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
            "_ZN8ops_hccl39InitHcommBatchTransferOnThreadSupportedEb")
        if(NOT symbols MATCHES "FUNC[ \t]+GLOBAL[ \t]+DEFAULT[ \t]+[0-9]+[ \t]+${symbol}[\r\n]")
            message(FATAL_ERROR "Missing MC2 device export ${symbol} in ${MC2_DEVICE_SO}")
        endif()
    endforeach()
    return()
endif()

# The host build and CPack staging both use this check. The shared XML also
# serves legacy-disabled builds and cannot unconditionally require these DSOs.
if(TARGET hccl)
    if(NOT CMAKE_READELF)
        find_program(CMAKE_READELF NAMES readelf llvm-readelf)
    endif()
    add_custom_command(TARGET hccl POST_BUILD
        COMMAND "${CMAKE_COMMAND}" "-DMC2_LIB_DIR=$<TARGET_FILE_DIR:hccl>"
            "-DCMAKE_READELF=${CMAKE_READELF}" -P "${CMAKE_CURRENT_LIST_FILE}"
        VERBATIM)

    set(mc2_install_dir "${INSTALL_LIBRARY_DIR}")
    if(NOT IS_ABSOLUTE "${mc2_install_dir}")
        set(mc2_install_dir "\${CMAKE_INSTALL_PREFIX}/${mc2_install_dir}")
    endif()
    install(CODE "
        set(MC2_LIB_DIR \"\$ENV{DESTDIR}${mc2_install_dir}\")
        set(CMAKE_READELF \"${CMAKE_READELF}\")
        include(\"${CMAKE_CURRENT_LIST_FILE}\")
    " COMPONENT hccl)
    return()
endif()

foreach(lib IN ITEMS hccl hccl_mc2_compat)
    if(NOT EXISTS "${MC2_LIB_DIR}/lib${lib}.so")
        message(FATAL_ERROR "Missing required MC2 package library ${MC2_LIB_DIR}/lib${lib}.so")
    endif()
endforeach()

mc2_check_tls("${MC2_LIB_DIR}/libhccl_mc2_compat.so" FATAL_ERROR)
execute_process(COMMAND "${CMAKE_READELF}" -d "${MC2_LIB_DIR}/libhccl.so"
    RESULT_VARIABLE status OUTPUT_VARIABLE dynamic)
if(NOT status EQUAL 0 OR NOT dynamic MATCHES "[(]NEEDED[)][^\n]*\\[libhccl_mc2_compat[.]so\\]")
    message(FATAL_ERROR "Cannot verify libhccl_mc2_compat.so DT_NEEDED in ${MC2_LIB_DIR}/libhccl.so")
endif()

# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

execute_process(COMMAND ${NM} ${OBJECT} RESULT_VARIABLE _status OUTPUT_VARIABLE _symbols)
if(NOT _status EQUAL 0)
    message(FATAL_ERROR "Cannot inspect ${OBJECT}")
endif()
if(NOT MODE STREQUAL "host" AND _symbols MATCHES "DlHcommFunction|IsHddKEnabled|AlgAttrsRegistry")
    message(FATAL_ERROR "Host-only loader or algorithm selection symbol in ${OBJECT}")
endif()
set(_external_pow2 "[ \t]U[ \t]+[^\n]*IsPowerOfTwo")
if(MODE STREQUAL "host" AND NOT _symbols MATCHES "${_external_pow2}")
    message(FATAL_ERROR "Missing external IsPowerOfTwo reference in ${OBJECT}")
endif()
if(MODE STREQUAL "device_template")
    if(_symbols MATCHES "${_external_pow2}")
        message(FATAL_ERROR "AICPU template depends on the external IsPowerOfTwo helper")
    endif()
    if(NOT _symbols MATCHES "[ \t][TtWw][ \t]+[^\n]*InsTempAllReduceHDDK[^\n]*KernelRun")
        message(FATAL_ERROR "AICPU template kernel is missing")
    endif()
    return()
endif()
if(NOT _symbols MATCHES "Orchestrate")
    message(FATAL_ERROR "Executor orchestration is missing")
endif()
if(NOT _symbols MATCHES "CreateAicpuAllReduceSoleHDDK")
    message(FATAL_ERROR "Executor registration factory is missing")
endif()
# The template validates the rank count at runtime. Only the host executor selects by rank count.
if(MODE STREQUAL "device" AND _symbols MATCHES "IsPowerOfTwo")
    message(FATAL_ERROR "AICPU executor contains the host rank selection check")
endif()
if(MODE STREQUAL "host")
    if(NOT _symbols MATCHES "IsHddKEnabled")
        message(FATAL_ERROR "Host feature gate is missing")
    endif()
    string(REGEX MATCHALL "[^\n]+" _rows "${_symbols}")
    set(_has_cost_probe FALSE)
    foreach(_row IN LISTS _rows)
        if(_row MATCHES "^[0-9a-fA-F]+[ \t]+[TtWw] " AND
           _row MATCHES "InsV2AllReduceHDDKExecutor" AND _row MATCHES "CalcCostCoeff")
            set(_has_cost_probe TRUE)
        endif()
    endforeach()
    if(NOT _has_cost_probe)
        message(FATAL_ERROR "Host cost probe is missing")
    endif()
endif()

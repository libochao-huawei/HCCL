# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

execute_process(COMMAND ${NM} -u ${OBJECT} RESULT_VARIABLE _status OUTPUT_VARIABLE _undefined)
if(NOT _status EQUAL 0)
    message(FATAL_ERROR "Cannot inspect ${OBJECT}")
endif()
if(MODE STREQUAL "device" AND _undefined MATCHES "DlHcommFunction")
    message(FATAL_ERROR "AICPU executor references the host-only HCOMM loader")
endif()
execute_process(COMMAND ${NM} ${OBJECT} RESULT_VARIABLE _status OUTPUT_VARIABLE _symbols)
if(NOT _status EQUAL 0 OR NOT _symbols MATCHES "Orchestrate")
    message(FATAL_ERROR "Executor orchestration is missing")
endif()
if(NOT _symbols MATCHES "CreateAicpuAllReduceSoleHDDK")
    message(FATAL_ERROR "Executor registration factory is missing")
endif()
if(MODE STREQUAL "device" AND _symbols MATCHES "IsHddKEnabled|IsPowerOfTwo|AlgAttrsRegistry")
    message(FATAL_ERROR "AICPU executor contains host-only algorithm selection symbols")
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

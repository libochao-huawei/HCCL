/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ALL_GATHER_NHR_DUAL_SELECTION_STUB_H
#define ALL_GATHER_NHR_DUAL_SELECTION_STUB_H

#include <cstdint>
#include <string>

void SetSelectionTestConfig(bool tunerLoaded, const std::string& algoConfig);
void SetupSelectionRankGraph(uint32_t ranks, uint32_t servers, uint32_t rank, uint32_t fault);
uint32_t GetTestErrorLogCount();

#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ALL_GATHER_NHR_DUAL_KERNEL_TEST_HELPER_H
#define ALL_GATHER_NHR_DUAL_KERNEL_TEST_HELPER_H

#include <cstdint>

struct ExerciseCase {
    uint32_t channelCount = 2;
    uint32_t count = 19;
    bool outputCcl = true;
    bool symmetric = false;
    int blockedRail = -1;
    uint32_t seed = 1;
    bool readProtocol = false;
    uint32_t iterations = 1;
    bool blockSecondPhase = false;
    int blockedChannel = -1;
    bool uniformTail = false;
    uint32_t servers = 16;
    uint32_t ranksPerServer = 8;
    uint32_t localRank = 0;
    int blockedOutputTransfer = 0;
};

void ExerciseKernel(const ExerciseCase& testCase);

#endif

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CCU_RESOURCE_EXPANSION_HOSTDPU_NDA_STUB_H
#define CCU_RESOURCE_EXPANSION_HOSTDPU_NDA_STUB_H

#include <cstdint>
#include "alg_param.h"

namespace ut {
// hostDPU NDA 链路 UT 桩注入配置（hostdpu_nda_channel_test 用例间 SetUp 重置）：
// 覆盖 CheckSupportNda / GetNegotiatedHostDpuFeatures / SplitChannelsByNdaSupport 三个位图消费方
struct NdaStubConfig {
    bool aclDeviceMockEnabled = false; // true=aclrtGetDevice 返回ACL_SUCCESS（NDA主板判定前置）
    bool mainBoardQueryOk = false;     // true=hcalrtGetDeviceInfo 返回成功并写入 mockMainBoardId
    int64_t mockMainBoardId = 0;       // 注入的主板id（0x44=UBX 350L，0x48=MAINBOARD_ID[0]）
    uint32_t mockLocalFeatures = 0;    // HcclCheckDpuFeatureLocal 注入的本端特性位图
    uint32_t mockAllRankFeatures = 0;  // NegotiateCommC(ALL_GATHER) 注入的各rank特性位图（全域同源）
    int32_t mockNegotiateRet = 0; // NegotiateCommC 注入返回值（0=HCCL_SUCCESS，非0模拟协商基础设施失败）
};
extern NdaStubConfig g_ndaStub;

// 重置桩注入（每个用例 SetUp 调用）
void NdaStubReset();
} // namespace ut
#endif // CCU_RESOURCE_EXPANSION_HOSTDPU_NDA_STUB_H

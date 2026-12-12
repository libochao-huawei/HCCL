/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * hostDPU NDA 链路 UT 桩（hostdpu_nda_channel_test 专用）：
 * 被测真实源码编入 hostdpu_feature_negotiation.cc（协商/缓存/读接口）与 op_common.cc
 * （CheckSupportNda / SplitChannelsByNdaSupport），本文件补齐其外部符号：
 * - IsNegotiationComm（真实实现在 comm_negotiation.cc，本 UT 不链接）：防递归门控，恒 false
 * - NegotiateCommC（真实实现在 comm_negotiation.cc，本 UT 不链接）：ALL_GATHER 按注入位图回填各 rank 槽位，
 *   注入返回值模拟协商基础设施失败
 * - HcclCheckDpuFeatureLocal（真实实现在 hcomm_primitives_dl.cc，本 UT 不链接）：按注入位图回填本端查询结果
 * - aclrtGetDevice（ACL 库符号，目标 .o 优先链接）：默认无设备语义，NDA 主板判定用例启用模拟
 */

#include "hostdpu_nda_stub.h"

#include <acl/acl_base.h>
#include <acl/acl_rt.h>
#include <cstring>

#include "comm_negotiation.h"
#include "comm_negotiation_c.h"
#include "hcomm_primitives_dl.h"
#include "hostdpu_feature_negotiation.h"

namespace ut {
NdaStubConfig g_ndaStub;

void NdaStubReset() { g_ndaStub = NdaStubConfig{}; }
} // namespace ut

namespace ops_hccl {
// 防递归门控：CCU 用例不在协商子通信域上，恒为 false
bool IsNegotiationComm(HcclComm) { return false; }

bool GetExternalInputDpuNegotiationEnable() { return true; }
} // namespace ops_hccl

// NegotiateCommC/HcclCheckDpuFeatureLocal 声明于 extern "C" 块（全局 C 符号），桩必须同作用域定义，
// 收进 namespace ops_hccl 会生成 mangled 符号导致严格链接 undefined reference
extern "C" {
// 全域聚合：ALL_GATHER 先保真复制本端载荷到各 rank 槽位，
// 再以注入位图覆盖（全域同源语义），注入返回值模拟协商基础设施失败（整体降级用例）
HcclResult NegotiateCommC(
    HcclComm, const char* typeTag, NegotiateOpC op, const void* sendBuf, uint64_t sendSize, void* recvBuf,
    uint64_t recvSize)
{
    if (op == NEGOTIATE_OP_ALL_GATHER && sendBuf != nullptr && recvBuf != nullptr && sendSize == sizeof(uint32_t)
        && recvSize >= sendSize) {
        const uint64_t rankNums = recvSize / sendSize;
        for (uint64_t rank = 0; rank < rankNums; rank++) {
            auto* slot = static_cast<uint32_t*>(recvBuf) + rank;
            errno_t memRet = memcpy_s(slot, sendSize, sendBuf, sendSize);
            if (memRet != EOK) {
                return HCCL_E_MEMORY;
            }
            *slot = ut::g_ndaStub.mockAllRankFeatures;
        }
    }
    return static_cast<HcclResult>(ut::g_ndaStub.mockNegotiateRet);
}

// 本端 per-endpoint 特性查询：
// 按注入的本端位图与查询位取交回填，模拟 9.1.0+ HcommEndpointCheckFeature 的查询结论
HcclResult HcclCheckDpuFeatureLocal(const EndpointDesc&, uint32_t queryBits, uint32_t* featureBitmap)
{
    if (featureBitmap == nullptr) {
        return HCCL_E_PARA;
    }
    *featureBitmap = ut::g_ndaStub.mockLocalFeatures & queryBits;
    return HCCL_SUCCESS;
}
} // extern "C"

// ACL 设备接口桩（覆盖 CANN libacl_rt 符号）：默认返回非 ACL_SUCCESS（无设备语义，主板判定按不支持处理），
// NDA 正例用例启用 aclDeviceMockEnabled 后返回 ACL_SUCCESS，使 CheckNdaMainboardSupported 走真实判定分支
extern "C" aclError aclrtGetDevice(s32* device)
{
    if (!ut::g_ndaStub.aclDeviceMockEnabled || device == nullptr) {
        return 0x21600001; // 非ACL_SUCCESS：模拟无设备环境
    }
    *device = 0;
    return ACL_SUCCESS;
}

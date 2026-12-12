/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HOSTDPU_FEATURE_NEGOTIATION_H
#define HOSTDPU_FEATURE_NEGOTIATION_H

#include <string>
#include "hccl.h"
#include "alg_param.h"

namespace ops_hccl {

// 特性位图日志可读化（0x3 → "0x3[NDA|PROXY_INLINEREDUCE]"）：区分协商降级与硬件真不支持；cc 定义，建链侧复用。
std::string FormatHostDpuFeatureBits(u32 features);
/* hostDPU 底层特性协商（消费公共协商机制 comm_negotiation，机制与策略分离）：
 * 本模块决定「协商什么」（门控/本端位图查询/逐 bit 全域聚合/终态缓存），协商机制由 comm_negotiation 提供；
 * UT 对 comm_negotiation 接口打桩，与公共协商模块 UT 解耦。 */

// hostDPU 特性协商（topoInfo 后、路由前，per-comm 一次性）：AllGather 逐 bit 与后写终态缓存并置
// topoInfo->allDpuSupportFeatures；无 topoInfo 的建链经 GetNegotiatedHostDpuFeatures 读同一缓存。
// 门控（任一命中即跳过）：非 hostDPU 组网、非 A5(950)+、协商子通信域；P2P 不参与全域协商，缓存 miss
// 写 LOCAL_ONLY 本端快照；捕获态照常协商仅跳写缓存（顶层 opStream==nullptr 按非捕获处理）。
// 禁止以 env/per-op 门控：异构 env 会致集合成员分叉挂死。P2P 判定以 IsHostDpuP2POpType 为单一事实来源。
bool IsHostDpuP2POpType(HcclCMDType opType);

HcclResult NegotiateHostDpuFeatures(
    HcclComm comm, HcclCMDType opType, aclrtStream opStream, TopoInfoWithNetLayerDetails* topoInfo);

HcclResult GetNegotiatedHostDpuFeatures(HcclComm comm, uint32_t* features, bool allowLocalOnlySnapshot = false);
} // namespace ops_hccl

#endif // HOSTDPU_FEATURE_NEGOTIATION_H

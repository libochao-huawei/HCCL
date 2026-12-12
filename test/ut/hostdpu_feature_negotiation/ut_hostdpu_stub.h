/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UT_HOSTDPU_FEATURE_NEGOTIATION_STUB_H
#define UT_HOSTDPU_FEATURE_NEGOTIATION_STUB_H

#include <cstdint>
#include <set>
#include <string>
#include "hccl.h"
#include "hccl_rank_graph.h" // EndpointDesc（与HCOMM侧hcomm_res_defs.h同布局的公共结构体）
#include "alg_param.h"       // HOSTDPU_FEATURE_* 特性位常量
#include "neg_c_stub.h"      // 公共协商 C 接口共享桩（协商注入/观测字段统一在 g_negStub）

/*
 * hostDPU inline reduce 能力协商 UT 桩配置（与公共协商模块UT test/ut/comm_negotiation 解耦）：
 * - comm_negotiation（IsNegotiationComm C++本体 / NegotiateCommC）由共享桩打桩
 *   （test/ut/common/comm_negotiation_stub），不链接公共协商模块实现；
 * - dlsym 层真实源码（hcomm_primitives_dl.cc）参与编译，符号可用性经 HcclDlsym 桩 +
 *   HcommPrimitivesDlInit 控制，HcommEndpointCheckFeature 以强符号桩覆盖弱默认实现；
 * - HcclEngineCtx* 用 (comm, tag) 内存 KV 保真实现，语义与 HCOMM 一致（含 HCCL_E_NOT_FOUND）。
 */
namespace ut {
// 能力缓存条目布局：与 hostdpu_feature_negotiation.cc 内 HostDpuFeatureCapCache 逐字段锁定（UT 锚定缓存ABI）；
// 取值排布 fail-safe：全零必须是不支持语义（EngineCtx 底层 calloc 清零，防清零默认值假启用）
constexpr int8_t CAP_NEGOTIATION_DEGRADED = 0; // 协商失败，caps 按全0降级
constexpr int8_t CAP_NEGOTIATED = 1; // 协商成功，caps 为单次AllGather收集各rank本端位图后本地逐bit与结果
constexpr int8_t CAP_LOCAL_ONLY = 2; // P2P首op写入的本端查询快照（未经全域协商，仅P2P消费）
struct CapCacheEntry {
    int8_t state;
    bool degradeReported; // 降级告警已上报标记（每 comm 仅上报一次）
    uint32_t caps;        // 协商后的能力位图（仅有效位可信，无效位恒0）
};
constexpr uint64_t CAP_CACHE_ENTRY_SIZE = sizeof(CapCacheEntry);

// SUT 内部缓存 tag（与 hostdpu_feature_negotiation.cc 内 g_hostDpuFeatureCapTag 锁定）
constexpr char HOSTDPU_FEATURE_CAP_TAG[] = "hostdpu_feature_cap";

struct FeatureStubConfig {
    bool dpuNegotiationEnable = true;

    bool streamInCapture = false; // ACL桩捕获态开关（true=ACTIVE录制态，IsStreamInCaptureMode据此返回true）
    int captureQueryCnt = 0; // ACL捕获查询调用计数（nullptr不得穿透到ACL边界：调用点短路/函数内早退任一防线保证）
    aclrtStream lastCaptureStream = nullptr; // 最近一次ACL捕获查询的stream入参（防nullptr穿透到查询API）

    /* ---- dlsym 层桩 ---- */
    // HcclDlsym 桩按集合返回非空句柄；改动后需重新调用 HcommPrimitivesDlInit 生效
    std::set<std::string> dlsymSymbols = {"HcommEndpointCheckFeature", "HcommWriteReduceWithNotifyOnThread"};
    // HcommEndpointCheckFeature 强符号桩（覆盖 hcomm_primitives_dl.cc 的弱默认实现）
    HcclResult checkFeatureRet = HCCL_SUCCESS;
    uint32_t localFeatureBits
        = ops_hccl::HOSTDPU_FEATURE_ALL_BITS; // 本端特性位图（bit序号=HcommEndpointFeatureType枚举值）
    int checkFeatureCnt = 0;
    int32_t lastFeatureType = -1;
    const EndpointDesc* lastEndpointDesc = nullptr;

    /* ---- HcclEngineCtx 桩观测/故障注入 ---- */
    bool engineCtxCreateFail = false; // true 时 HcclEngineCtxCreate 返回 HCCL_E_INTERNAL
    bool engineCtxCreateExist = false; // true 时 HcclEngineCtxCreate 返回 HCCL_E_PARA（模拟并发竞争同名已存在）
    int engineCtxCreateCnt = 0;

    /* ---- 并发时序注入（写前二次Get场景） ---- */
    int engineCtxGetCnt = 0; // HcclEngineCtxGet 调用计数（时序锚点）
    bool injectCapOnSecondGet = false; // true 时第2次Get（SUT写前二次Get）注入条目：模拟协商期间并发算子写入
    int8_t injectCapValue = CAP_NEGOTIATED; // 注入条目的协商状态（默认并发者已写入 NEGOTIATED）
    uint32_t injectCapBits = ops_hccl::HOSTDPU_FEATURE_ALL_BITS; // 注入条目的特性位图（默认并发者已协商出全部特性位）
};

extern FeatureStubConfig g_featureStub;

// 重置桩配置与 EngineCtx KV（每个用例 SetUp 调用）
void FeatureStubReset();

// 观测：comm 的 EngineCtx 中是否存在指定 tag
bool FeatureStubHasCtx(HcclComm comm, const std::string& tag);

// 观测：读取指定 tag 缓存条目的 state；tag 不存在/尺寸不足时返回 -1
int8_t FeatureStubGetCapValue(HcclComm comm, const std::string& tag);

// 观测：读取指定 tag 缓存条目的 caps；tag 不存在/尺寸不足时返回 0
uint32_t FeatureStubGetCapBits(HcclComm comm, const std::string& tag);

// 预置能力缓存（cache-hit 用例）：按指定 state/caps 写入 SUT 读取的 per-comm 缓存
// （含非法枚举值、尺寸不足等容错用例：size 由用例指定）
HcclResult FeatureStubPresetCap(HcclComm comm, int8_t capState, uint32_t capBits, uint64_t size);
} // namespace ut

#endif // UT_HOSTDPU_FEATURE_NEGOTIATION_STUB_H

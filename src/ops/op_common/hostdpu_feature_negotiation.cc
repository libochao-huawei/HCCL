/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <functional>
#include <mutex>
#include <string>
#include <vector>
#include "hostdpu_feature_negotiation.h"
#include "comm_negotiation.h" // IsNegotiationComm（C++本体，防递归门控判定）
#include "comm_negotiation_c.h"
#include "hcomm_primitives_dl.h"
#include "stream_capture.h" // IsStreamInCaptureMode（独立编译单元，轻依赖，避免引入op_common.h重依赖）
#include "alg_env_config.h"
#include "log.h"

namespace ops_hccl {

// 特性位图日志可读化：0xF → "0xF[NDA|PROXY_INLINEREDUCE|NDA_INLINEREDUCE|PROXY]"
std::string FormatHostDpuFeatureBits(u32 features)
{
    static constexpr u32 BIT_VALUES[]
        = {HOSTDPU_FEATURE_BIT_NDA, HOSTDPU_FEATURE_BIT_PROXY_INLINEREDUCE, HOSTDPU_FEATURE_BIT_NDA_INLINEREDUCE,
           HOSTDPU_FEATURE_BIT_PROXY};
    static constexpr const char* BIT_NAMES[] = {"NDA", "PROXY_INLINEREDUCE", "NDA_INLINEREDUCE", "PROXY"};
    static constexpr char HEX_DIGITS[] = "0123456789abcdef";
    std::string hex;
    for (int shift = 28; shift >= 0; shift -= 4) {
        const u32 nibble = (features >> shift) & 0xFu;
        if (hex.empty() && nibble == 0 && shift != 0) {
            continue;
        }
        hex.push_back(HEX_DIGITS[nibble]);
    }
    std::string text = "0x" + hex + "[";
    bool first = true;
    for (size_t i = 0; i < sizeof(BIT_VALUES) / sizeof(BIT_VALUES[0]); ++i) {
        if ((features & BIT_VALUES[i]) == 0) {
            continue;
        }
        text += (first ? "" : "|");
        text += BIT_NAMES[i];
        first = false;
    }
    text += (first ? "none" : "");
    return text + "]";
}

namespace {
    // 通信域粒度能力缓存条目（POD，EngineCtx整块存储）：缓存值含义 + 缓存是否存在，组合即可溯源完整状态
    // （缓存不存在 = 未协商过；缓存存在 = 已协商，state区分"协商结果"与"协商失败降级"）
    enum class HostDpuFeatureCap : int8_t {
        NEGOTIATION_DEGRADED = 0, // 协商失败，features按全0降级（自愈手段=重建通信域）
        NEGOTIATED = 1, // 协商成功，features为全域逐bit与结果（单次AllGather收集各rank本端位图后本地聚合，
                        // 仅有效位可信，无效位恒0）
        LOCAL_ONLY = 2, // P2P算子首op写入的本端查询快照（未经全域协商，仅供P2P算子消费；
                        // 集合算子命中该状态视为未协商，重入协商后覆盖）
    };
    struct HostDpuFeatureCapCache {
        HostDpuFeatureCap state;
        bool degradeReported;
        u32 features;
    };

    static_assert(std::is_trivially_copyable<HostDpuFeatureCapCache>::value, "cache entry must be POD");

    constexpr char g_hostDpuFeatureCapTag[] = "hostdpu_feature_cap";

    // 通信域粒度能力缓存读写互斥（分片锁，按comm指针哈希取片）：
    // 防止UAF/清零窗口误读/同 comm 并发写
    constexpr uint32_t CAP_CACHE_LOCK_SHARDS = 16;
    std::mutex g_capCacheLockShards[CAP_CACHE_LOCK_SHARDS];

    uint32_t GetCapCacheShard(HcclComm comm)
    {
        return static_cast<uint32_t>(std::hash<void*>{}(comm)) % CAP_CACHE_LOCK_SHARDS;
    }

    // 分片锁内读 per-comm 终态缓存
    bool TryGetCapCacheLocked(HcclComm comm, void*& capPtr, uint64_t& capSize)
    {
        capPtr = nullptr;
        capSize = 0;
        // CommEngine是COMM_ENGINE_CPU_TS，host 内存 ctx 一律挂 CPU_TS 。
        HcclResult getRet
            = HcclEngineCtxGet(comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS, &capPtr, &capSize);
        return getRet == HCCL_SUCCESS && capPtr != nullptr && capSize >= sizeof(HostDpuFeatureCapCache);
    }

    // 本端特性位图（本端语义，无跨rank交换）：以CalcHostDPUOnly落存的host侧代表端点调用一次
    // HcommEndpointCheckFeature(ALL) 查询全部per-endpoint特性，再按有效位过滤；符号缺失/查询失败
    // 一律按不支持降级（位图清零），禁止上抛；HcommEndpointCheckFeature 为 9.1.0+ 符号
    u32 QueryLocalHostDpuFeatures(const TopoInfoWithNetLayerDetails* topoInfo, u32 validBits)
    {
        u32 localFeatures = 0;
#if CANN_VERSION_NUM >= CANN_VERSION(9, 1, 0)
        HcclResult localRet = HcclCheckDpuFeatureLocal(topoInfo->hostDpuEndpoint, validBits, &localFeatures);
        if (localRet != HCCL_SUCCESS) {
            HCCL_WARNING(
                "[NegotiateHostDpuFeatures] local check failed, ret[%d], degrade validBits[%s], "
                "fallback to not supported.",
                static_cast<int>(localRet), FormatHostDpuFeatureBits(validBits).c_str());
            localFeatures = 0;
        }
#endif
        // 上面传参 validBits 为有效位掩码，按位与过滤本端实际支持位，在被调方的实现细节
        // 外层 AND 是调用方对自己出口的保证
        return localFeatures & validBits;
    }

    // P2P快路径缓存读写：写入 LOCAL_ONLY 本端快照（不参与集合协商）。已存在 NEGOTIATED 条目时以全域
    // 协商结果为准（禁止用本端快照覆盖）；DEGRADED 为协商失败终态，保持不支持语义。返回本次可消费位图
    u32 LoadOrCacheLocalOnlyFeatures(HcclComm comm, u32 validBits, u32 localFeatures)
    {
        const u32 effectiveFeatures = localFeatures & validBits;
        std::lock_guard<std::mutex> cacheLock(g_capCacheLockShards[GetCapCacheShard(comm)]);
        void* capPtr = nullptr;
        uint64_t capSize = 0;
        if (TryGetCapCacheLocked(comm, capPtr, capSize)) {
            auto* cached = static_cast<HostDpuFeatureCapCache*>(capPtr);
            if (cached->state == HostDpuFeatureCap::NEGOTIATED) {
                return cached->features & validBits;
            }
            if (cached->state == HostDpuFeatureCap::NEGOTIATION_DEGRADED) {
                return 0;
            }
            // 缓存条目已存在且状态为 LOCAL_ONLY
            *cached = HostDpuFeatureCapCache{HostDpuFeatureCap::LOCAL_ONLY, false, effectiveFeatures};
            return effectiveFeatures;
        }
        // 无缓存或残留不合规缓存：后者须先销毁再建
        void* curPtr = nullptr;
        uint64_t curSize = 0;
        if (HcclEngineCtxGet(comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS, &curPtr, &curSize)
            == HCCL_SUCCESS) {
            (void)HcclEngineCtxDestroy(comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS);
        }
        void* newCapPtr = nullptr;
        HcclResult createRet = HcclEngineCtxCreate(
            comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS, sizeof(HostDpuFeatureCapCache), &newCapPtr);
        if (createRet == HCCL_SUCCESS && newCapPtr != nullptr) {
            *static_cast<HostDpuFeatureCapCache*>(newCapPtr)
                = HostDpuFeatureCapCache{HostDpuFeatureCap::LOCAL_ONLY, false, effectiveFeatures};
        } else {
            // 缓存写失败不影响本次选路：直接使用本端查询结果（P2P无跨rank一致性依赖集合通信）
            HCCL_WARNING(
                "[NegotiateHostDpuFeatures] p2p local-only cache failed, ret[%d], use local features[%s].",
                static_cast<int>(createRet), FormatHostDpuFeatureBits(effectiveFeatures).c_str());
        }
        return effectiveFeatures;
    }

    // 读缓存命中段（持分片锁，返回true=已回填allDpuSupportFeatures可直接返回；false=未协商或需重入协商）：
    bool TryConsumeCapCache(HcclComm comm, HcclCMDType opType, u32 validBits, TopoInfoWithNetLayerDetails* topoInfo)
    {
        std::lock_guard<std::mutex> cacheLock(g_capCacheLockShards[GetCapCacheShard(comm)]);
        void* capPtr = nullptr;
        uint64_t capSize = 0;
        // 取缓存
        if (!TryGetCapCacheLocked(comm, capPtr, capSize)) {
            // 缓存未命中
            return false;
        }
        // 缓存命中
        auto* cached = static_cast<HostDpuFeatureCapCache*>(capPtr);
        // 缓存为P2P本端快照：集合算子视作未协商（继续全域协商并覆盖该条目）；P2P算子按快照返回
        if (cached->state == HostDpuFeatureCap::LOCAL_ONLY) {
            if (!IsHostDpuP2POpType(opType)) {
                HCCL_INFO("[NegotiateHostDpuFeatures] cache hit local-only snapshot on collective op, re-negotiate.");
                return false;
            }
        } else if (cached->state == HostDpuFeatureCap::NEGOTIATION_DEGRADED && !cached->degradeReported) {
            // 降级是per-comm终态且逐op静默消费（掉到基线DPU算法，全程无错误），在首次消费点告警一次，
            // 把"性能回退"与"硬件真不支持"区分开
            // 标志位：首次消费打一条 → degradeReported=true 持久化 → 之后全部静默消费
            cached->degradeReported = true;
            HCCL_WARNING(
                "[NegotiateHostDpuFeatures] capability was degraded, all features forced to 0, fallback to "
                "baseline DPU algo (NDA/inline disabled); rebuild comm to re-negotiate. opType[%d], "
                "validBits[%s], userRankSize[%u].",
                static_cast<int>(opType), FormatHostDpuFeatureBits(validBits).c_str(), topoInfo->userRankSize);
        }
        // NEGOTIATED/LOCAL_ONLY按缓存位图回填（写入时已按validBits掩码），DEGRADED恒0；
        // 稳态命中为常规路径仅DEBUG留痕，避免逐op INFO刷屏
        topoInfo->allDpuSupportFeatures
            = (cached->state == HostDpuFeatureCap::NEGOTIATED || cached->state == HostDpuFeatureCap::LOCAL_ONLY) ?
                  (cached->features & validBits) :
                  0;
        HCCL_DEBUG(
            "[NegotiateHostDpuFeatures] cache hit, cap state[%d], allDpuSupportFeatures[%s].",
            static_cast<int>(cached->state), FormatHostDpuFeatureBits(topoInfo->allDpuSupportFeatures).c_str());
        return true;
    }

    // P2P本端能力快路径：本端查询→写LOCAL_ONLY快照→回填。
    // 一致性前提：P2P两侧本端位图即配对可用性（pair内hostDPU机型同构）；若异构，NDA建链在
    // InsTempSendNda的channel校验处显式失败，不会静默走到错误算法
    HcclResult NegotiateP2PLocalOnlyFeatures(HcclComm comm, u32 validBits, TopoInfoWithNetLayerDetails* topoInfo)
    {
        const u32 localFeatures = QueryLocalHostDpuFeatures(topoInfo, validBits);
        const u32 effectiveFeatures = LoadOrCacheLocalOnlyFeatures(comm, validBits, localFeatures);
        topoInfo->allDpuSupportFeatures = effectiveFeatures;
        HCCL_INFO(
            "[NegotiateHostDpuFeatures] p2p local-only, validBits[%s], localFeatures[%s], features[%s].",
            FormatHostDpuFeatureBits(validBits).c_str(), FormatHostDpuFeatureBits(localFeatures).c_str(),
            FormatHostDpuFeatureBits(effectiveFeatures).c_str());
        return HCCL_SUCCESS;
    }

    // 全域协商（公共协商机制，单次AllGather收集各rank本端特性位图后本地逐bit与=逐bit全域AND）
    HostDpuFeatureCapCache NegotiateAllRanksFeatures(
        HcclComm comm, HcclCMDType opType, u32 validBits, u32 localFeatures, TopoInfoWithNetLayerDetails* topoInfo)
    {
        u32 allRanksFeatures = 0;
        bool negotiationDegraded = false;
        std::vector<u32> allRankFeatures(topoInfo->userRankSize, 0);
        const HcclResult negRet = NegotiateCommC(
            comm, "hostdpu_feature", NEGOTIATE_OP_ALL_GATHER, &localFeatures, sizeof(u32), allRankFeatures.data(),
            allRankFeatures.size() * sizeof(u32));
        if (negRet == HCCL_SUCCESS) {
            allRanksFeatures = validBits;
            for (u32 rankFeatures : allRankFeatures) {
                allRanksFeatures &= rankFeatures;
            }
            HCCL_INFO(
                "[NegotiateHostDpuFeatures] negotiation succeeded, opType[%d], userRankSize[%u], validBits[%s], "
                "localFeatures[%s], allRanksFeatures[%s].",
                static_cast<int>(opType), topoInfo->userRankSize, FormatHostDpuFeatureBits(validBits).c_str(),
                FormatHostDpuFeatureBits(localFeatures).c_str(), FormatHostDpuFeatureBits(allRanksFeatures).c_str());
        } else {
            negotiationDegraded = true;
            // E_PARA 属入参/拓扑错误（典型为comm实际rankSize与topo userRankSize不一致，导致接收缓冲不足），
            // 与"硬件不支持"在日志上同形但性质不同，单独报ERROR，避免被误判为能力缺失
            if (negRet == HCCL_E_PARA) {
                HCCL_ERROR(
                    "[NegotiateHostDpuFeatures] negotiation param invalid, degraded to 0. check comm rankSize against "
                    "topo userRankSize. opType[%d], userRankSize[%u], validBits[%s], localFeatures[%s].",
                    static_cast<int>(opType), topoInfo->userRankSize, FormatHostDpuFeatureBits(validBits).c_str(),
                    FormatHostDpuFeatureBits(localFeatures).c_str());
            } else {
                HCCL_WARNING(
                    "[NegotiateHostDpuFeatures] negotiation failed, all features forced to 0 (NDA/inline disabled, "
                    "fallback to baseline DPU algo), rebuild comm to re-negotiate. ret[%d], opType[%d], "
                    "userRankSize[%u], validBits[%s], localFeatures[%s].",
                    static_cast<int>(negRet), static_cast<int>(opType), topoInfo->userRankSize,
                    FormatHostDpuFeatureBits(validBits).c_str(), FormatHostDpuFeatureBits(localFeatures).c_str());
            }
        }
        if (negotiationDegraded) {
            allRanksFeatures = 0; // 协商失败整体降级：features全0，与缓存终态保持一致
        }
        const HostDpuFeatureCap capStateValue
            = negotiationDegraded ? HostDpuFeatureCap::NEGOTIATION_DEGRADED : HostDpuFeatureCap::NEGOTIATED;
        // 返回值中间的false在哪里消费
        return HostDpuFeatureCapCache{capStateValue, false, allRanksFeatures};
    }

    // 写段处置：ADOPTED=并发算子已写入NEGOTIATED终态且已回填allDpuSupportFeatures（直接返回，跳过
    // 收尾日志）；WRITTEN=终态已写入或写入被跳过（主流程按本端结果收尾）
    enum class CapCacheStoreOutcome {
        WRITTEN,
        ADOPTED,
    };

    // 写终态缓存（持分片锁，非捕获态才调用，与读命中段共用同一分片锁）。合规条目原地覆写不销毁重建
    // （锁外读者持有的指针始终有效）；无/残留不合规条目须先销毁再建（HCOMM同名tag已存在即拒绝创建）
    // 同通信域两个并发集合算子协商时，后入先采纳NEGOTIATED结果（缓存是NEGOTIATED且新结果是NEGOTIATION_DEGRADED）
    HcclResult StoreCapCache(
        HcclComm comm, u32 validBits, const HostDpuFeatureCapCache& capState, TopoInfoWithNetLayerDetails* topoInfo,
        CapCacheStoreOutcome& outcome)
    {
        outcome = CapCacheStoreOutcome::WRITTEN;
        std::lock_guard<std::mutex> cacheLock(g_capCacheLockShards[GetCapCacheShard(comm)]);
        void* curPtr = nullptr;
        uint64_t curSize = 0;
        HcclResult curGetRet
            = HcclEngineCtxGet(comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS, &curPtr, &curSize);
        // curPtr是缓存
        if (curGetRet == HCCL_SUCCESS && curPtr != nullptr && curSize >= sizeof(HostDpuFeatureCapCache)) {
            // 分支A：已有合规条目——原地覆写，不销毁重建
            auto* cur = static_cast<HostDpuFeatureCapCache*>(curPtr);
            // 分支A1：已有写入全域结果时直接采纳；本端降级多为并发算子miss窗口被拒的假象
            // 缓存是NEGOTIATED且新结果是NEGOTIATION_DEGRADED
            if (cur->state == HostDpuFeatureCap::NEGOTIATED
                && capState.state == HostDpuFeatureCap::NEGOTIATION_DEGRADED) {
                HCCL_INFO(
                    "[NegotiateHostDpuFeatures] concurrent op already cached NEGOTIATED features[%s], "
                    "adopt it, local negotiation may be concurrent-reject fallback.",
                    FormatHostDpuFeatureBits(cur->features).c_str());
                // 采用缓存结果 已回填，外层无需再填
                topoInfo->allDpuSupportFeatures = cur->features & validBits;
                outcome = CapCacheStoreOutcome::ADOPTED;
                return HCCL_SUCCESS;
            }
            // 原地写：迟到成功覆盖假失败终态（LateSuccess）/幂等重写同值，均不重建条目
            *cur = capState;
            return HCCL_SUCCESS;
        }
        // 分支B：无条目或残留不合规条目（指针空/尺寸不足）——HCOMM同名tag已存在会拒绝创建，须先销毁再建
        if (curGetRet == HCCL_SUCCESS) {
            (void)HcclEngineCtxDestroy(comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS);
        }
        void* newCapPtr = nullptr;
        HcclResult createRet = HcclEngineCtxCreate(
            comm, g_hostDpuFeatureCapTag, CommEngine::COMM_ENGINE_CPU_TS, sizeof(HostDpuFeatureCapCache), &newCapPtr);
        if (createRet == HCCL_SUCCESS && newCapPtr != nullptr) {
            *static_cast<HostDpuFeatureCapCache*>(newCapPtr) = capState;
            return HCCL_SUCCESS;
        }
        if (createRet == HCCL_E_PARA) {
            // 写段持锁后同comm写者已串行，本分支仅作跨分片哈希碰撞等异常时序的防御
            HCCL_INFO("[NegotiateHostDpuFeatures] cache already created by concurrent op, skip caching.");
            return HCCL_SUCCESS;
        }
        // HCCL_SUCCESS+空指针为异常场景，统一按内部错误上抛（返回SUCCESS会静默跳过缓存写）
        HcclResult failRet = (createRet == HCCL_SUCCESS) ? HCCL_E_INTERNAL : createRet;
        HCCL_WARNING("[NegotiateHostDpuFeatures] cache create failed, ret[%d].", failRet);
        return failRet;
    }
} // namespace

HcclResult GetNegotiatedHostDpuFeatures(HcclComm comm, uint32_t* features, bool allowLocalOnlySnapshot)
{
    if (features == nullptr) {
        return HCCL_E_PARA;
    }
    *features = 0;
    std::lock_guard<std::mutex> cacheLock(g_capCacheLockShards[GetCapCacheShard(comm)]);
    void* capPtr = nullptr;
    uint64_t capSize = 0;
    if (TryGetCapCacheLocked(comm, capPtr, capSize)) {
        auto* cached = static_cast<HostDpuFeatureCapCache*>(capPtr);
        // 建链路径无topoInfo，是降级的另一首消费点：每comm只报一次，便于把"host建链"归因到协商降级
        if (cached->state == HostDpuFeatureCap::NEGOTIATION_DEGRADED && !cached->degradeReported) {
            cached->degradeReported = true;
            HCCL_WARNING(
                "[%s] capability was degraded, NDA disabled, use host channels; rebuild comm to re-negotiate.",
                __func__);
        }
        // LOCAL_ONLY 为P2P本端快照，仅P2P调用方（建链）可消费；集合建链必须使用全域协商结果
        if (cached->state == HostDpuFeatureCap::NEGOTIATED
            || (allowLocalOnlySnapshot && cached->state == HostDpuFeatureCap::LOCAL_ONLY)) {
            *features = cached->features;
        }
    }
    // 缓存为LOCAL_ONLY但当前为集合算子的情况不存在，集合算子走到这里一定写了集合算子的缓存
    return HCCL_SUCCESS;
}

bool IsHostDpuP2POpType(HcclCMDType opType)
{
    return opType == HcclCMDType::HCCL_CMD_SEND || opType == HcclCMDType::HCCL_CMD_RECEIVE
           || opType == HcclCMDType::HCCL_CMD_BATCH_SEND_RECV;
}

HcclResult
NegotiateHostDpuFeatures(HcclComm comm, HcclCMDType opType, aclrtStream opStream, TopoInfoWithNetLayerDetails* topoInfo)
{
    if (!GetExternalInputDpuNegotiationEnable()) {
        topoInfo->allDpuSupportFeatures = 0;
        HCCL_INFO("[NegotiateHostDpuFeatures] dpu_negotiation is off, skip negotiation, fallback to PROXY(non-inline "
                  "reduce).");
        return HCCL_SUCCESS;
    }
    // 门控1/2/3：非hostDPU组网 / 非A5(950)及后续代际 / 协商子通信域（防递归主防线）
    if (!topoInfo->hostDpuOnly || !EqualToOrGreaterThan950(topoInfo->deviceType) || IsNegotiationComm(comm)) {
        return HCCL_SUCCESS;
    }
    // 有效位=当前版本可查询全集：掩码外的bit不查询、不协商、恒0
    const u32 validBits = HOSTDPU_FEATURE_ALL_BITS;

    // 按通信域粒度查询缓存终态 / P2P算子命中LOCAL_ONLY快照）即回填返回；
    // 集合算子命中LOCAL_ONLY视作未协商，继续全域协商并覆盖
    if (TryConsumeCapCache(comm, opType, validBits, topoInfo)) {
        return HCCL_SUCCESS;
    }

    // 门控4：P2P算子不参与全rank集合协商——P2P语义仅要求配对rank调用（域内其余rank可不进入Selector），
    // 全域协商AllGather会因对端永不到达而挂死，改走本端能力快路径（无跨rank交换、无挂死风险）
    if (IsHostDpuP2POpType(opType)) {
        return NegotiateP2PLocalOnlyFeatures(comm, validBits, topoInfo);
    }

    // 本端特性位图（本端语义，无跨rank交换；符号缺失/查询失败按不支持降级，禁止上抛）→全域聚合
    const u32 localFeatures = QueryLocalHostDpuFeatures(topoInfo, validBits);
    const HostDpuFeatureCapCache capState = NegotiateAllRanksFeatures(comm, opType, validBits, localFeatures, topoInfo);

    // 非捕获态（含离线编译期的 opStream==nullptr）才写终态缓存；捕获态跳过写缓存（图模式重放语义
    // 不变，协商结果由捕获前首op已写入的缓存承载）
    if (opStream == nullptr || !IsStreamInCaptureMode(opStream)) {
        CapCacheStoreOutcome outcome = CapCacheStoreOutcome::WRITTEN;
        // capState是本次做完协商的结果
        const HcclResult storeRet = StoreCapCache(comm, validBits, capState, topoInfo, outcome);
        if (storeRet != HCCL_SUCCESS) {
            return storeRet;
        }
        if (outcome == CapCacheStoreOutcome::ADOPTED) {
            return HCCL_SUCCESS;
        }
    }
    topoInfo->allDpuSupportFeatures = capState.features;
    HCCL_INFO(
        "[NegotiateHostDpuFeatures] done, opType[%d], cap state[%d].", static_cast<int>(opType),
        static_cast<int>(capState.state));
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

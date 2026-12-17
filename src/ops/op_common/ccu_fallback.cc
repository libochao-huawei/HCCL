/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring> // 包含strncmp函数
#include <vector>
#include "ccu_fallback.h"
#include "ccu_fallback_c.h"
#include "comm_negotiation_c.h"
#include "op_common.h"
#include "inconsistent_check.h"
#include "log.h"
#include "dlhcomm_function.h"

// CCU 协商基础设施（协商子通信域/资源生命周期/CommWorker/EngineCtx缓存）已迁移至公共协商模块
// comm_negotiation.{h,cc}：资源协商走 NegotiateCommC(ALL_REDUCE_MIN)，参数检视走 NegotiateCommC(ALL_GATHER)；
// 本文件只保留 CCU 策略层（门控/参数比对/回退决策/结果缓存）。

namespace ops_hccl {
// 协商typeTag：资源协商与参数检视共用同一协商子通信域（复刻迁移前单子通信域行为，
// 公共模块缓冲按需扩容复用）
constexpr char CCU_NEGOTIATION_TAG[] = "ccu";

struct CheckParamInfo {
    uint64_t count;
    uint32_t opExecuteConfig;
    uint32_t dataType;
    uint32_t opType;
    // 载荷有效性标记：各rank填充同值，收包侧校验，防协商原语静默假成功（设备侧任务
    // 失败但host全链路返回成功，recvBuf为清零后的全0垃圾被误当合法协商结果）
    uint32_t magic;
};
static constexpr uint32_t CCU_PARAM_MAGIC = 0x5a5a5a5a;
static constexpr uint32_t EXEC_CONFIG_LEVEL_CCU_MS = 3;
static constexpr uint32_t EXEC_CONFIG_LEVEL_CCU_SCHED = 2;

// 入参必为归一化后的基模式：CCU only 模式在 Selector() 命中 CCU 算法后已归一化为
// CCU_MS/CCU_SCHED（见 op_common.cc），跨 rank 协商交换与比较的配置不会出现 *_ONLY。
static uint32_t GetOpExecuteConfigLevel(OpExecuteConfig config)
{
    switch (config) {
        case OpExecuteConfig::CCU_MS:
            return EXEC_CONFIG_LEVEL_CCU_MS;
        case OpExecuteConfig::CCU_SCHED:
            return EXEC_CONFIG_LEVEL_CCU_SCHED;
        case OpExecuteConfig::AICPU_TS:
            return 1;
        default:
            return 0;
    }
}

HcclResult CheckCcuResNegotiation(HcclComm comm, const OpParam& param, bool localResAvailable)
{
    HCCL_INFO(
        "[%s] start, comm[%p], commName[%s], algName[%s], tag[%s], opType[%u], localResAvailable[%d].", __func__, comm,
        param.commName, param.algName, param.tag, static_cast<u32>(param.opType), static_cast<int>(localResAvailable));

    if (param.opType == HcclCMDType::HCCL_CMD_SEND || param.opType == HcclCMDType::HCCL_CMD_RECEIVE
        || param.opType == HcclCMDType::HCCL_CMD_BATCH_SEND_RECV) {
        HCCL_INFO("[%s] send/recv/batch_send_recv op, skip ccu res negotiation, tag[%s].", __func__, param.tag);
        return HCCL_SUCCESS;
    }

    // 全域 AND 聚合本端资源可用性（公共协商机制，单rank/子通信域防递归由公共模块处理）；
    bool isCcuOnlyMode
        = param.commOpExpansionMode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_MS_ONLY)
          || param.commOpExpansionMode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_SCHED_ONLY);
    bool allRanksCapable = false;
    HcclResult negoRet = NegotiateCommC(
        comm, CCU_NEGOTIATION_TAG, NEGOTIATE_OP_ALL_REDUCE_MIN, &localResAvailable, sizeof(bool), &allRanksCapable,
        sizeof(bool));
    if (negoRet != HCCL_SUCCESS) {
        if (negoRet == HCCL_E_UNAVAIL && !isCcuOnlyMode) {
            HCCL_WARNING(
                "[%s] negotiation infrastructure failed, ret[%d], upper layer will fallback.", __func__, negoRet);
        } else {
            HCCL_ERROR(
                "[%s] negotiation infrastructure failed, ret[%d], upper layer will fail the op.", __func__, negoRet);
        }
        return negoRet;
    }
    if (!allRanksCapable) {
        if (isCcuOnlyMode) {
            HCCL_ERROR(
                "[%s] negotiation failed, some NPUs have insufficient resources, ccu only mode does not support "
                "fallback.",
                __func__);
        } else {
            HCCL_WARNING("[%s] negotiation failed, some NPUs have insufficient resources, fallback.", __func__);
        }
        return HCCL_E_UNAVAIL;
    }

    HCCL_INFO("[%s] negotiation success, all NPUs have sufficient resources.", __func__);
    return HCCL_SUCCESS;
}

// 回退结果缓存的数据量指纹（count/dataType）：回退后的算法由 ReSelector 按当次数据量
// 选出，跨数据量直接复用会选错算法。数据量不进缓存 key（key 只含 algName+config，
// rank 间必然一致，避免协商参与者分裂与缓存条目无界增长），改为记录在缓存条目内、
// 命中时比较：相同直接复用缓存的回退算法，不同按当次数据量重选并覆写条目。
// 变长算子（A2AV/VC、AGV、RSV、HALF_A2AV、batch）各 rank 数据量互不相同且 DataDes
// 联合体被指针字段覆盖，无全域一致的数据量可比对，不做数据量敏感重选（恒复用缓存）；
// AllToAll 的 DataDes 联合体被 all2AllVDataDes 覆盖，实际数据量取 sendCounts[0]
// （各 rank 一致，与 alltoall selector 的数据量口径一致）。
bool GetCcuFallbackDataFingerprint(const OpParam& param, u64& count, uint32_t& dataType)
{
    switch (param.opType) {
        case HcclCMDType::HCCL_CMD_ALLTOALL: {
            count = (param.all2AllVDataDes.sendCounts != nullptr) ?
                        *reinterpret_cast<const u64*>(param.all2AllVDataDes.sendCounts) :
                        0;
            dataType = static_cast<uint32_t>(param.all2AllVDataDes.sendType);
            return true;
        }
        case HcclCMDType::HCCL_CMD_ALLTOALLV:
        case HcclCMDType::HCCL_CMD_ALLTOALLVC:
        case HcclCMDType::HCCL_CMD_HALF_ALLTOALLV:
        case HcclCMDType::HCCL_CMD_ALLGATHER_V:
        case HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V:
        case HcclCMDType::HCCL_CMD_BATCH_SEND_RECV:
            return false;
        default:
            count = param.DataDes.count;
            dataType = static_cast<uint32_t>(param.DataDes.dataType);
            return true;
    }
}

// 缓存条目记录的回退时数据量指纹与当前一致时可直接复用缓存的回退算法；
// 变长算子无全域一致数据量（指纹恒视为一致）。HcclExecOp 回退缓存与 CCU 参数
// 协商缓存的"曾回退"命中分支共用本判定（声明见 op_common.h）。
bool IsCcuFallbackCacheReusable(const OpParam& param, const FallbackCtxData& ctxData)
{
    u64 count = 0;
    uint32_t dataType = 0;
    if (!GetCcuFallbackDataFingerprint(param, count, dataType)) {
        return true;
    }
    return count == ctxData.count && dataType == ctxData.dataType;
}

// 回退结果缓存条目写入/覆写：algName（回退后算法）+ 引擎配置 + 数据量指纹
HcclResult UpdateCcuFallbackCtx(FallbackCtxData& ctxData, const std::string& algName, const OpParam& param)
{
    int copyRet = sprintf_s(ctxData.algName, sizeof(ctxData.algName), "%s", algName.c_str());
    if (copyRet <= 0) {
        HCCL_ERROR("[%s] sprintf_s for algName failed, ret[%d].", __func__, copyRet);
        return HCCL_E_INTERNAL;
    }
    (void)GetCcuFallbackDataFingerprint(param, ctxData.count, ctxData.dataType); // 变长算子保持原值0
    ctxData.opExecuteConfig = param.opExecuteConfig;
    return HCCL_SUCCESS;
}

static HcclResult IsCommExpansionModeCcu(HcclComm comm, bool& isCommCcuMode)
{
    isCommCcuMode = false;
    auto& hcommFunction = ops_hccl::DlHcommFunction::GetInstance();
    if (!hcommFunction.dlHcclConfigGetInfo) {
        HCCL_WARNING("[%s] HcclConfigGetInfo is not supported.", __func__);
        return HCCL_SUCCESS;
    }

    HcclOpExpansionMode mode = HcclOpExpansionMode::HCCL_OP_EXPANSION_MODE_INVALID;
    uint32_t infoLen = sizeof(HcclOpExpansionMode);
    CHK_RET(
        hcommFunction.dlHcclConfigGetInfo(comm, HcclConfigType::HCCL_CONFIG_TYPE_OP_EXPANSION_MODE, infoLen, &mode));

    if (mode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_MS)
        || mode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_SCHED)
        || mode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_MS_ONLY)
        || mode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_SCHED_ONLY)) {
        isCommCcuMode = true;
    }

    HCCL_INFO(
        "[%s] expansionMode[%d], isCommCcuMode[%d].", __func__, static_cast<int>(mode),
        static_cast<int>(isCommCcuMode));
    return HCCL_SUCCESS;
}

// 校验协商收包载荷有效性：任一rank的magic不符视为载荷无效（协商原语静默假成功/
// 数据损坏时recvBuf为协商前清零的全0，或为非法残留值，均无法通过magic校验）
static bool IsValidNegotiationPayload(const CheckParamInfo* recvInfos, u32 rankSize)
{
    for (u32 i = 0; i < rankSize; i++) {
        if (recvInfos[i].magic != CCU_PARAM_MAGIC) {
            HCCL_WARNING(
                "[%s] negotiation payload invalid on rank[%u], magic[0x%x] != expected[0x%x], suspect silent "
                "negotiation failure, fallback to aicpu.",
                __func__, i, recvInfos[i].magic, CCU_PARAM_MAGIC);
            return false;
        }
    }
    return true;
}

static HcclResult CompareCcuParam(
    const CheckParamInfo* recvInfos, u32 rankSize, u32 localRank, const OpParam& param, OpExecuteConfig& lowestConfig)
{
    bool isVariableCountOp
        = (param.opType == HcclCMDType::HCCL_CMD_ALLTOALLV || param.opType == HcclCMDType::HCCL_CMD_ALLTOALLVC
           || param.opType == HcclCMDType::HCCL_CMD_ALLGATHER_V
           || param.opType == HcclCMDType::HCCL_CMD_REDUCE_SCATTER_V
           || param.opType == HcclCMDType::HCCL_CMD_HALF_ALLTOALLV);

    if (!isVariableCountOp) {
        for (u32 i = 0; i < rankSize; i++) {
            if (recvInfos[i].count != param.DataDes.count) {
                OpExchangeInfo exchangeInfo{};
                exchangeInfo.opType = param.opType;
                exchangeInfo.count = param.DataDes.count;
                exchangeInfo.dataType = param.DataDes.dataType;
                errno_t cpyRet = strncpy_s(exchangeInfo.group, MAX_LENGTH, param.commName, COMM_INDENTIFIER_MAX_LENGTH);
                CHK_PRT_RET(
                    cpyRet != EOK, HCCL_ERROR("[%s] strncpy_s for group failed, ret[%d].", __func__, cpyRet),
                    HCCL_E_MEMORY);
                cpyRet = strncpy_s(exchangeInfo.tag, TAG_LENGTH, param.tag, sizeof(param.tag) - 1);
                CHK_PRT_RET(
                    cpyRet != EOK,
                    HCCL_ERROR("[%s] strncpy_s for tag failed, ret[%d], param.tag[%s].", __func__, cpyRet, param.tag),
                    HCCL_E_MEMORY);
                // opType、dataType、datacount均会导致数据量不一致，参照一致性校验进行规范格式报错
                // localRank 用 HcclGetRankId(comm) 查询，remoteRank 用 i（对端 rank 序号）；CCU 路径无 IP，按 N/A
                const CheckFailLogCtx logCtx{localRank, i, "N/A", "N/A"};
                CHK_RET(InconsistentCheckOpType(logCtx, exchangeInfo, static_cast<HcclCMDType>(recvInfos[i].opType)));
                if (recvInfos[i].dataType != static_cast<uint32_t>(param.DataDes.dataType)) {
                    CHK_RET(ReportOpExchangeInfoCheckFailed(
                        logCtx, exchangeInfo, "HcclDataType", static_cast<uint32_t>(param.DataDes.dataType),
                        recvInfos[i].dataType));
                } else {
                    CHK_RET(ReportOpExchangeInfoCheckFailed(
                        logCtx, exchangeInfo, "DataCount", std::to_string(param.DataDes.count),
                        std::to_string(recvInfos[i].count)));
                }
            }
        }
    }

    lowestConfig = static_cast<OpExecuteConfig>(recvInfos[0].opExecuteConfig);
    uint32_t minLevel = GetOpExecuteConfigLevel(lowestConfig);
    for (u32 i = 1; i < rankSize; i++) {
        OpExecuteConfig config = static_cast<OpExecuteConfig>(recvInfos[i].opExecuteConfig);
        uint32_t level = GetOpExecuteConfigLevel(config);
        if (level < minLevel) {
            minLevel = level;
            lowestConfig = config;
        }
    }
    return HCCL_SUCCESS;
}

HcclResult CheckCcuParamAndFallback(
    HcclComm comm, OpParam& param, std::unique_ptr<TopoInfoWithNetLayerDetails>& topoInfo, std::string& algName)
{
    HCCL_INFO(
        "[%s] entry, comm[%p], commName[%s], algName[%s], tag[%s], opType[%u], opExecuteConfig[%u], count[%llu].",
        __func__, comm, param.commName, algName.c_str(), param.tag, static_cast<u32>(param.opType),
        static_cast<uint32_t>(param.opExecuteConfig), param.DataDes.count);

    if (param.opType == HcclCMDType::HCCL_CMD_SEND || param.opType == HcclCMDType::HCCL_CMD_RECEIVE
        || param.opType == HcclCMDType::HCCL_CMD_BATCH_SEND_RECV) {
        // 与send/recv同理，batch允许子集参与，故不做跨rank协商；hostDPU场景默认不进协商
        HCCL_INFO(
            "[%s] send/recv/batch_send_recv op, skip ccu param check and fallback, tag[%s].", __func__, param.tag);
        return HCCL_SUCCESS;
    }

    if (strncmp(param.tag, "SelectAlg_", strlen("SelectAlg_")) == 0) {
        HCCL_INFO("[%s] aiv sk selector, skip ccu param check, tag[%s].", __func__, param.tag);
        return HCCL_SUCCESS;
    }

    bool isCcuMode = false;
    CHK_RET(IsCommExpansionModeCcu(comm, isCcuMode));
    if (!isCcuMode) {
        HCCL_INFO("[%s] not ccu mode, skip ccu param check, tag[%s].", __func__, param.tag);
        return HCCL_SUCCESS;
    }

    u32 rankSize = 0;
    CHK_RET(HcclGetRankSize(comm, &rankSize));
    if (rankSize <= 1) {
        HCCL_INFO("[%s] single rank, skip param check.", __func__);
        return HCCL_SUCCESS;
    }

    // 以传入的algName与opExecuteConfig为key查询协商结果缓存，命中则跳过跨rank协商
    // （key 不含数据量维度：协商结果只与各 rank 引擎配置有关，且 key 必须保持 rank 间
    // 一致，避免部分 rank 命中跳过协商原语造成全域集合通信参与者分裂）
    std::string cacheTag
        = algName + "_" + std::to_string(static_cast<uint32_t>(param.opExecuteConfig)) + "_ccuParamCache";
    void* cacheCtx = nullptr;
    uint64_t cacheCtxSize = 0;
    HcclResult getRet = HcclEngineCtxGet(comm, cacheTag.c_str(), CommEngine::COMM_ENGINE_CCU, &cacheCtx, &cacheCtxSize);
    if (getRet == HCCL_SUCCESS && cacheCtx != nullptr && cacheCtxSize >= sizeof(FallbackCtxData)) {
        auto* ctxData = static_cast<FallbackCtxData*>(cacheCtx);
        if (ctxData->opExecuteConfig == param.opExecuteConfig) {
            HCCL_INFO(
                "[%s] cache hit, no fallback needed, algName[%s], opExecuteConfig[%u].", __func__, ctxData->algName,
                static_cast<uint32_t>(ctxData->opExecuteConfig));
            return HCCL_SUCCESS;
        }
        if (IsCcuFallbackCacheReusable(param, *ctxData)) {
            // 此前该key发生过回退且数据量未变化，直接复用缓存的回退结果
            HCCL_INFO(
                "[%s] cache hit, apply cached fallback, algName[%s], opExecuteConfig[%u].", __func__, ctxData->algName,
                static_cast<uint32_t>(ctxData->opExecuteConfig));
            param.opExecuteConfig = ctxData->opExecuteConfig;
            CHK_RET(SetCommEngine(param));
            algName = ctxData->algName;
            CHK_RET(SetOpParamAlgTag(param, algName));
            return HCCL_SUCCESS;
        }
        // 数据量已变化：回退后的算法选择依赖数据量，复用首次回退算法会选错；
        // 跳过协商（决策可复用），按当次数据量重选算法并覆写缓存条目
        HCCL_INFO(
            "[%s] cache hit, data fingerprint changed, reselect fallback algo by current data, opExecuteConfig[%u].",
            __func__, static_cast<uint32_t>(ctxData->opExecuteConfig));
        CHK_RET(ReSelector(comm, param, topoInfo, algName, ctxData->opExecuteConfig));
        CHK_RET(UpdateCcuFallbackCtx(*ctxData, algName, param));
        return HCCL_SUCCESS;
    }

    // 参数检视协商（公共协商机制 AllGather）：本端参数载荷全域收集后逐rank比对
    CheckParamInfo localInfo{};
    localInfo.count = param.DataDes.count;
    localInfo.opExecuteConfig = static_cast<uint32_t>(param.opExecuteConfig);
    localInfo.dataType = static_cast<uint32_t>(param.DataDes.dataType);
    localInfo.opType = static_cast<uint32_t>(param.opType);
    localInfo.magic = CCU_PARAM_MAGIC;
    HCCL_INFO(
        "[%s] param negotiation, tag[%s], count[%llu], config[%u], dataType[%u], opType[%u].", __func__, param.tag,
        localInfo.count, localInfo.opExecuteConfig, localInfo.dataType, localInfo.opType);
    std::vector<CheckParamInfo> recvInfos(rankSize);
    OpExecuteConfig lowestConfig = OpExecuteConfig::DEFAULT;
    HcclResult negoRet = NegotiateCommC(
        comm, CCU_NEGOTIATION_TAG, NEGOTIATE_OP_ALL_GATHER, &localInfo, sizeof(CheckParamInfo), recvInfos.data(),
        recvInfos.size() * sizeof(CheckParamInfo));
    CHK_RET(negoRet);
    if (!IsValidNegotiationPayload(recvInfos.data(), rankSize)) {
        lowestConfig = OpExecuteConfig::AICPU_TS;
    } else {
        u32 localRank = INVALID_VALUE_RANKID;
        HcclResult rankRet = HcclGetRankId(comm, &localRank);
        if (rankRet != HCCL_SUCCESS) {
            HCCL_WARNING(
                "[%s]HcclGetRankId failed, ret[%d], localRank fallback to INVALID_VALUE_RANKID", __func__, rankRet);
            localRank = INVALID_VALUE_RANKID;
        }
        CHK_RET(CompareCcuParam(recvInfos.data(), rankSize, localRank, param, lowestConfig));
    }

    if (lowestConfig != param.opExecuteConfig) {
        if (param.commOpExpansionMode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_MS_ONLY)
            || param.commOpExpansionMode == static_cast<HcclOpExpansionMode>(HCCL_OP_EXPANSION_EXT_CCU_SCHED_ONLY)) {
            HCCL_ERROR(
                "[%s] config mismatch, local[%u] vs lowest[%u], ccu only mode does not support fallback.", __func__,
                static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(lowestConfig));
            return HCCL_E_NOT_SUPPORT;
        }
        HCCL_INFO(
            "[%s] config mismatch, local[%u] vs lowest[%u], fallback.", __func__,
            static_cast<uint32_t>(param.opExecuteConfig), static_cast<uint32_t>(lowestConfig));
        CHK_RET(ReSelector(comm, param, topoInfo, algName, lowestConfig));
    } else {
        HCCL_INFO(
            "[%s] param check success, all ranks consistent, opExecuteConfig[%u].", __func__,
            static_cast<uint32_t>(lowestConfig));
    }

    // 缓存协商结束后的最终algName与opExecuteConfig（含数据量指纹），后续同key调用跳过协商
    void* newCtx = nullptr;
    CHK_RET(HcclEngineCtxCreate(comm, cacheTag.c_str(), CommEngine::COMM_ENGINE_CCU, sizeof(FallbackCtxData), &newCtx));
    auto* ctxData = static_cast<FallbackCtxData*>(newCtx);
    HcclResult updRet = UpdateCcuFallbackCtx(*ctxData, algName, param);
    if (updRet != HCCL_SUCCESS) {
        (void)HcclEngineCtxDestroy(comm, cacheTag.c_str(), CommEngine::COMM_ENGINE_CCU);
        return updRet;
    }
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

__attribute__((weak)) HcclResult CheckCcuResNegotiationC(HcclComm comm, const void* param, bool localResAvailable)
{
    if (param == nullptr) {
        HCCL_ERROR("[%s] param is null.", __func__);
        return HCCL_E_PARA;
    }
    const auto& opParam = *static_cast<const ops_hccl::OpParam*>(param);
    return ops_hccl::CheckCcuResNegotiation(comm, opParam, localResAvailable);
}

__attribute__((weak)) HcclResult
CheckCcuParamAndFallbackC(HcclComm comm, void* param, void** topoInfo, char* algNameBuf, uint32_t algNameBufLen)
{
    if (param == nullptr || topoInfo == nullptr || algNameBuf == nullptr) {
        HCCL_ERROR("[%s] invalid param.", __func__);
        return HCCL_E_PARA;
    }
    auto& opParam = *static_cast<ops_hccl::OpParam*>(param);
    auto& topoInfoPtr = *static_cast<std::unique_ptr<ops_hccl::TopoInfoWithNetLayerDetails>*>(*topoInfo);
    std::string algName(algNameBuf);
    HcclResult ret = ops_hccl::CheckCcuParamAndFallback(comm, opParam, topoInfoPtr, algName);
    if (ret != HCCL_SUCCESS) {
        return ret;
    }
    errno_t copyRet = strncpy_s(algNameBuf, algNameBufLen, algName.c_str(), algName.size());
    if (copyRet != EOK) {
        HCCL_ERROR("[%s] strncpy_s for algName failed.", __func__);
        return HCCL_E_MEMORY;
    }
    return HCCL_SUCCESS;
}

/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclgraph_zc_gate.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "hccl/hccl_res.h"
#include "hcomm_dlsym.h"
#include "inc/alg_param.h"
#include "log.h"

namespace ops_hccl {
namespace {

    // 计数随通信域隔离与销毁。计数粒度按匹配流原则：集合类按(comm, opType)分桶，
    // send/recv按(comm, 发送方, 接收方)分桶；各rank相同调用序列取同号，跨rank靠此
    // 对齐memTag。归零安全：mem注册表与seq ctx同挂per-comm实例、同域同生命周期，
    // 重建后一起从头计数，不会与残留旧条目撞名。
    constexpr const char* ACLGRAPH_SEQ_CTX_TAG_PREFIX = "__aclgraph_seq_";
    // aclgraph 零拷贝 driver 门禁结论的 comm 级缓存 tag（随通信域生命周期）
    constexpr const char* ACLGRAPH_ZC_DRV_SUPPORTED_CTX_TAG = "__aclgraph_zc_drv_supported";

    std::mutex g_aclgraphSeqMutex;

    bool SplitDriverVersionFields(const char* verStr, std::vector<std::string>& fields)
    {
        if (verStr == nullptr) {
            return false;
        }
        std::string str(verStr);
        size_t start = 0;
        while (true) {
            size_t pos = str.find('.', start);
            std::string field = (pos == std::string::npos) ? str.substr(start) : str.substr(start, pos - start);
            if (field.empty()) {
                return false;
            }
            fields.push_back(field);
            if (pos == std::string::npos) {
                break;
            }
            start = pos + 1;
        }
        return true;
    }

    // 纯数字段解析（整段必须为数字）
    bool ParseDriverVersionNumberField(const std::string& field, int& out)
    {
        if (field.empty()) {
            return false;
        }
        long value = 0;
        for (char c : field) {
            if (c < '0' || c > '9') {
                return false;
            }
            value = value * 10 + (c - '0');
            if (value > INT32_MAX) {
                return false;
            }
        }
        out = static_cast<int>(value);
        return true;
    }

    bool IsDriverVersionSatisfiesAclgraphZeroCopy(const DriverVersion& version)
    {
        if (version.major < 20) {
            return true;
        }
        return version.major > ACLGRAPH_ZC_MIN_DRIVER_MAJOR
               || (version.major == ACLGRAPH_ZC_MIN_DRIVER_MAJOR && version.minor >= ACLGRAPH_ZC_MIN_DRIVER_MINOR);
    }

} // namespace

HcclResult ParseDriverVersion(const char* verStr, DriverVersion& out)
{
    std::vector<std::string> fields;
    if (!SplitDriverVersionFields(verStr, fields) || fields.size() < 2) {
        return HCCL_E_PARA;
    }
    DriverVersion result;
    if (!ParseDriverVersionNumberField(fields[0], result.major)) {
        return HCCL_E_PARA;
    }
    if (!ParseDriverVersionNumberField(fields[1], result.minor)) {
        return HCCL_E_PARA;
    }
    out = result;
    return HCCL_SUCCESS;
}

bool IsAclgraphZeroCopyDriverVersionSupported()
{
    char driverVersion[DRIVER_VERSION_STR_MAX_LEN] = {0};
    HcclResult queryRet = GetDriverVersionStr(driverVersion, sizeof(driverVersion));
    if (queryRet != HCCL_SUCCESS) {
        return false;
    }
    DriverVersion version;
    HcclResult parseRet = ParseDriverVersion(driverVersion, version);
    if (parseRet != HCCL_SUCCESS) {
        HCCL_WARNING(
            "[IsAclgraphZeroCopyDriverVersionSupported]unexpected driver version[%s], fallback to non-zero-copy.",
            driverVersion);
        return false;
    }
    bool supported = IsDriverVersionSatisfiesAclgraphZeroCopy(version);
    HCCL_INFO(
        "[IsAclgraphZeroCopyDriverVersionSupported]driver version[%s] major[%d] minor[%d] supported[%d]", driverVersion,
        version.major, version.minor, supported ? 1 : 0);
    return supported;
}

bool IsAclgraphZeroCopyDriverSupported(HcclComm comm)
{
    std::lock_guard<std::mutex> lock(g_aclgraphSeqMutex);
    void* ctx = nullptr;
    uint64_t ctxSize = 0;
    HcclResult getRet
        = HcclEngineCtxGet(comm, ACLGRAPH_ZC_DRV_SUPPORTED_CTX_TAG, CommEngine::COMM_ENGINE_CPU, &ctx, &ctxSize);
    if (getRet == HCCL_SUCCESS) {
        if (ctx != nullptr && ctxSize == sizeof(u32)) {
            return *static_cast<u32*>(ctx) != 0;
        }
        // 已有条目但尺寸异常/指针为空：不重建、不写入，避免与同 tag 其它占用者冲突；本次按实时判定返回
        HCCL_WARNING(
            "[IsAclgraphZeroCopyDriverSupported] aclgraph zc driver ctx invalid, tag[%s], size[%llu], skip cache.",
            ACLGRAPH_ZC_DRV_SUPPORTED_CTX_TAG, static_cast<unsigned long long>(ctxSize));
        return IsAclgraphZeroCopyDriverVersionSupported();
    }
    const bool supported = IsAclgraphZeroCopyDriverVersionSupported();
    void* newCtx = nullptr;
    HcclResult createRet = HcclEngineCtxCreate(
        comm, ACLGRAPH_ZC_DRV_SUPPORTED_CTX_TAG, CommEngine::COMM_ENGINE_CPU, sizeof(u32), &newCtx);
    if (createRet == HCCL_SUCCESS && newCtx != nullptr) {
        *static_cast<u32*>(newCtx) = supported ? 1U : 0U;
    } else {
        HCCL_WARNING(
            "[%s] cache driver-version gate result failed, comm[%p], tag[%s], ret[%d], fallback to per-op query.",
            __func__, comm, ACLGRAPH_ZC_DRV_SUPPORTED_CTX_TAG, static_cast<int>(createRet));
    }
    return supported;
}

std::string MakeAclgraphSeqCtxTag(const OpParam& param, u32 userRank)
{
    std::string ctxTag = ACLGRAPH_SEQ_CTX_TAG_PREFIX;
    if (param.opType == HcclCMDType::HCCL_CMD_SEND || param.opType == HcclCMDType::HCCL_CMD_RECEIVE) {
        // pair以(发送方, 接收方)为准：send侧(src=本rank,dst=对端)与recv侧(src=对端,dst=本rank)得到同一键
        u32 srcRank = (param.opType == HcclCMDType::HCCL_CMD_SEND) ? userRank : param.sendRecvRemoteRank;
        u32 dstRank = (param.opType == HcclCMDType::HCCL_CMD_SEND) ? param.sendRecvRemoteRank : userRank;
        ctxTag += "P2P_" + std::to_string(srcRank) + "_" + std::to_string(dstRank);
    } else {
        ctxTag += "coll_" + std::to_string(static_cast<u32>(param.opType));
    }
    return ctxTag;
}

HcclResult AllocAclgraphSeq(HcclComm comm, const std::string& ctxTag, u32& seq)
{
    std::lock_guard<std::mutex> lock(g_aclgraphSeqMutex);
    void* ctx = nullptr;
    uint64_t ctxSize = 0;
    HcclResult getRet = HcclEngineCtxGet(comm, ctxTag.c_str(), CommEngine::COMM_ENGINE_CPU, &ctx, &ctxSize);
    if (getRet == HCCL_SUCCESS && ctx != nullptr) {
        // 命中条目尺寸异常（未来CPU域新占用者/异常条目）不误增，失败交由上层整算子报错
        CHK_PRT_RET(
            ctxSize != sizeof(u32),
            HCCL_ERROR(
                "[%s] aclgraph seq ctx size mismatch, ctxTag[%s], size[%llu], expect[%zu].", __func__, ctxTag.c_str(),
                static_cast<unsigned long long>(ctxSize), sizeof(u32)),
            HCCL_E_INTERNAL);
    } else {
        CHK_RET(HcclEngineCtxCreate(comm, ctxTag.c_str(), CommEngine::COMM_ENGINE_CPU, sizeof(u32), &ctx));
        CHK_PRT_RET(
            ctx == nullptr,
            HCCL_ERROR("[%s] aclgraph seq ctx is null after create, ctxTag[%s].", __func__, ctxTag.c_str()),
            HCCL_E_INTERNAL);
        *static_cast<u32*>(ctx) = 0;
    }
    seq = ++(*static_cast<u32*>(ctx));
    return HCCL_SUCCESS;
}

} // namespace ops_hccl

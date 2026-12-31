/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UT 独立编译桩（参照 reduce_scatter_meshchunk_concur/ut_stub.cc 先例）。
// 被测路径（SetchannelsPerRank/GetRes/GetThreadNum）不执行通信原语与真实建链，
// 本桩只保留链接期实际被引用的符号，缺什么按链接报错追加。

#include <cerrno>
#include <cstring>

#include "log.h"
#include "tuner_setup.h"         // HcclTunerIsLoaded 声明
#include "alg_env_config.h"      // GetEnv 声明
#include "hcomm_primitives_dl.h" // ThreadHandle/ChannelHandle 等类型与 HCOMM 原语声明
#include "channel.h"             // CalcChannelRequestNhr* 声明
#include "op_common.h"           // HcclGetHcclAlgo/CheckHostDPUOnly 声明
#include "dev_type.h"            // HcclGetDeviceType 声明（extern "C"）
#include "securec.h"             // memcpy_s 声明

// ============ log 门控 ============

bool HcclCheckLogLevel(int logType, int moduleId)
{
    (void)logType;
    (void)moduleId;
    return false;
}

bool IsErrorToWarn() { return false; }

// ============ tuner 加载态 / HCCL_ALGO 环境配置 ============

bool HcclTunerIsLoaded() { return false; }

namespace ops_hccl {

const std::map<HcclCMDType, std::vector<HcclAlgoType>> GetExternalInputHcclAlgoConfigAllType() { return {}; }

std::string GetEnv(std::string idName)
{
    (void)idName;
    return "";
}

HcclResult HcclGetHcclAlgo(HcclComm comm, std::string& hcclAlgo)
{
    (void)comm;
    hcclAlgo.clear();
    return HCCL_SUCCESS;
}

HcclResult CheckHostDPUOnly(const HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool& hostDPUOnly)
{
    (void)comm;
    (void)topoInfo;
    hostDPUOnly = false;
    return HCCL_SUCCESS;
}

HcclResult CheckSupportNda(const HcclComm comm, const TopoInfoWithNetLayerDetails* topoInfo, bool& isSupportNda)
{
    (void)comm;
    (void)topoInfo;
    isSupportNda = false;
    return HCCL_SUCCESS;
}

// ============ 通道申请计算（声明见 channel.h） ============

// 固定返回"3 个对端、每个对端 2 条链路"的等链路双链路通道图
HcclResult CalcChannelRequestNhr(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)subcommInfo;
    channels.clear();
    for (u32 remoteRank = 1; remoteRank <= 3; ++remoteRank) {
        for (u32 linkIdx = 0; linkIdx < 2; ++linkIdx) {
            HcclChannelDesc desc{};
            desc.remoteRank = remoteRank;
            desc.channelProtocol = CommProtocol::COMM_PROTOCOL_UB_CTP;
            channels.push_back(desc);
        }
    }
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestNhrMultiJetty(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, bool isIsolation)
{
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)subcommInfo;
    (void)isIsolation;
    channels.clear();
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestNhrMultiJettyUbx(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels, u64 isoThreshold)
{
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)subcommInfo;
    (void)isoThreshold;
    channels.clear();
    return HCCL_SUCCESS;
}

} // namespace ops_hccl

// ============ 设备类型 ============

HcclResult HcclGetDeviceType(HcclDevType& devType)
{
    devType = HcclDevType::DEV_TYPE_NOSOC;
    return HCCL_SUCCESS;
}

// ============ securec（libc_sec，UT 不链接 SDK 库） ============

extern "C" errno_t memcpy_s(void* dest, size_t destMax, const void* src, size_t count)
{
    if (dest == nullptr || src == nullptr) {
        return EINVAL;
    }
    if (count > destMax) {
        if (destMax > 0) {
            std::memset(dest, 0, destMax);
        }
        return ERANGE;
    }
    std::memcpy(dest, src, count);
    return EOK;
}

// ============ HCOMM 原语（声明见 hcomm_primitives_dl.h，UT 不执行） ============

extern "C" {

int32_t HcommLocalCopyOnThread(ThreadHandle thread, void* dst, const void* src, uint64_t len)
{
    (void)thread;
    (void)dst;
    (void)src;
    (void)len;
    return 0;
}

int32_t HcommWriteOnThread(ThreadHandle thread, ChannelHandle channel, void* dst, const void* src, uint64_t len)
{
    (void)thread;
    (void)channel;
    (void)dst;
    (void)src;
    (void)len;
    return 0;
}

int32_t HcommReadOnThread(ThreadHandle thread, ChannelHandle channel, void* dst, const void* src, uint64_t len)
{
    (void)thread;
    (void)channel;
    (void)dst;
    (void)src;
    (void)len;
    return 0;
}

int32_t HcommWriteReduceOnThread(
    ThreadHandle thread, ChannelHandle channel, void* dst, const void* src, uint64_t count, HcommDataType dataType,
    HcommReduceOp reduceOp)
{
    (void)thread;
    (void)channel;
    (void)dst;
    (void)src;
    (void)count;
    (void)dataType;
    (void)reduceOp;
    return 0;
}
} // extern "C"

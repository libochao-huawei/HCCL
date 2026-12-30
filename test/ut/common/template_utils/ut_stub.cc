/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 日志和对称窗口桩满足链接依赖，建链和通信原语桩用于验证资源及同步顺序。
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include "log.h"
#include "hccl_sym_win_dl.h"
#include "channel.h"
#include "alg_data_trans_wrapper.h"
#include "dpu_alg_data_trans_wrapper.h"
#include "exec_timeout_manager.h"
#include "barrier_rhd_sync_stub.h"
#include "template_utils_log_stub.h"

namespace barrier_rhd_sync_ut {
std::vector<std::string> calls;
std::vector<uint64_t> sendThreads;
int failSyncCall = 0;
int failSendCall = 0;
int failDpuSendCall = 0;
uint32_t responseMsgId = REQUEST_MSG_ID;
bool failBatchEnd = false;
bool failBatchStart = false;
bool useHostRemoteEndpoint = false;

void Reset()
{
    calls.clear();
    sendThreads.clear();
    failSyncCall = 0;
    failSendCall = 0;
    failDpuSendCall = 0;
    responseMsgId = REQUEST_MSG_ID;
    failBatchEnd = false;
    failBatchStart = false;
    useHostRemoteEndpoint = false;
}
} // namespace barrier_rhd_sync_ut

extern "C" {
int32_t HcommBatchModeEnd(const char*)
{
    barrier_rhd_sync_ut::calls.push_back("end");
    return barrier_rhd_sync_ut::failBatchEnd ? HCCL_E_INTERNAL : HCCL_SUCCESS;
}

int32_t HcommBatchModeStart(const char*)
{
    barrier_rhd_sync_ut::calls.push_back("start");
    return barrier_rhd_sync_ut::failBatchStart ? HCCL_E_INTERNAL : HCCL_SUCCESS;
}

int32_t HcommThreadSynchronize(ThreadHandle)
{
    auto& calls = barrier_rhd_sync_ut::calls;
    calls.push_back("sync");
    const int syncCall = static_cast<int>(std::count(calls.begin(), calls.end(), "sync"));
    return syncCall == barrier_rhd_sync_ut::failSyncCall ? HCCL_E_INTERNAL : HCCL_SUCCESS;
}

int32_t HcommSendRequest(uint64_t, const char*, const void*, size_t, uint32_t* msgId)
{
    barrier_rhd_sync_ut::calls.push_back("request");
    *msgId = barrier_rhd_sync_ut::REQUEST_MSG_ID;
    return HCCL_SUCCESS;
}

int32_t HcommWaitResponse(uint64_t, void*, size_t, uint32_t* msgId)
{
    barrier_rhd_sync_ut::calls.push_back("response");
    *msgId = barrier_rhd_sync_ut::responseMsgId;
    return HCCL_SUCCESS;
}

// 线程通知原语桩：记录 DPU 线程新路径的四步握手（发信号记 thread:dstThread:idx，等待记 thread:idx:timeout）
int32_t HcommThreadNotifyRecordOnThread(ThreadHandle thread, ThreadHandle dstThread, uint32_t dstNotifyIdx)
{
    barrier_rhd_sync_ut::calls.push_back(
        "record:" + std::to_string(thread) + ":" + std::to_string(dstThread) + ":" + std::to_string(dstNotifyIdx));
    return HCCL_SUCCESS;
}

int32_t HcommThreadNotifyWaitOnThread(ThreadHandle thread, uint32_t notifyIdx, uint32_t timeOut)
{
    barrier_rhd_sync_ut::calls.push_back(
        "wait:" + std::to_string(thread) + ":" + std::to_string(notifyIdx) + ":" + std::to_string(timeOut));
    return HCCL_SUCCESS;
}
} // extern "C"

// ============ log 门控 ============

namespace template_utils_log_ut {
namespace {
    bool g_infoLogEnabled = false;
    std::vector<std::string> g_infoLogs;
} // namespace

void SetInfoLogEnabled(bool enabled) { g_infoLogEnabled = enabled; }

bool IsInfoLogEnabled() { return g_infoLogEnabled; }

void ResetInfoLogs() { g_infoLogs.clear(); }

std::size_t CountInfoLogs(const std::string& keyword)
{
    std::size_t count = 0;
    for (const auto& log : g_infoLogs) {
        if (log.find(keyword) != std::string::npos) {
            count++;
        }
    }
    return count;
}

void AppendInfoLog(const std::string& log) { g_infoLogs.push_back(log); }
} // namespace template_utils_log_ut

bool HcclCheckLogLevel(int logType, int moduleId)
{
    (void)moduleId;
    // 仅 INFO 级可由用例打开；其余级别保持生产 UT 原有的恒关语义。
    return logType == HCCL_LOG_INFO && template_utils_log_ut::IsInfoLogEnabled();
}

bool IsErrorToWarn() { return false; }

// dlog_def.h 中为弱声明，此处强定义捕获（格式化后文本），用于断言摘要去重行为。
extern "C" void DlogRecord(int32_t moduleId, int32_t level, const char* fmt, ...)
{
    (void)moduleId;
    if (level != DLOG_INFO || fmt == nullptr) {
        return;
    }
    char buffer[4096];
    va_list args;
    va_start(args, fmt);
    const int written = vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    if (written < 0) {
        return;
    }
    template_utils_log_ut::AppendInfoLog(buffer);
}

// ============ HCOMM 对称窗口（本 UT 不触达该路径） ============

HcclResult GetSymWinRemoteMem(HcclCommSymWindow winHandle, size_t offset, uint32_t peerRank, void** ptr)
{
    (void)winHandle;
    (void)offset;
    (void)peerRank;
    (void)ptr;
    return HcclResult::HCCL_E_INTERNAL;
}

namespace ops_hccl {
HcclResult SendRecvWrite(const SendRecvInfo& info, const ThreadHandle& thread)
{
    auto& calls = barrier_rhd_sync_ut::calls;
    barrier_rhd_sync_ut::sendThreads.push_back(thread);
    calls.push_back("send:" + std::to_string(info.sendRecvChannels_.txChannel_.remoteRank));
    const int sendCall = static_cast<int>(std::count_if(calls.begin(), calls.end(), [](const std::string& call) {
        return call.rfind("send:", 0) == 0;
    }));
    return sendCall == barrier_rhd_sync_ut::failSendCall ? HCCL_E_INTERNAL : HCCL_SUCCESS;
}

HcclResult DpuSendRecvWrite(const SendRecvInfo& info, ThreadHandle thread, bool isDrainSupported)
{
    auto& calls = barrier_rhd_sync_ut::calls;
    calls.push_back(
        "dpu:" + std::to_string(info.sendRecvChannels_.txChannel_.remoteRank) + ":" + std::to_string(thread) + ":"
        + std::to_string(isDrainSupported));
    const int sendCall = static_cast<int>(std::count_if(calls.begin(), calls.end(), [](const std::string& call) {
        return call.rfind("dpu:", 0) == 0;
    }));
    return sendCall == barrier_rhd_sync_ut::failDpuSendCall ? HCCL_E_INTERNAL : HCCL_SUCCESS;
}

HcclResult
CreateChannelRequestByRankId(HcclComm, const OpParam&, u32, u32 remoteRank, std::vector<HcclChannelDesc>& channels, u32)
{
    HcclChannelDesc channel{};
    channel.remoteRank = remoteRank;
    channel.localEndpoint.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    channel.remoteEndpoint.loc.locType
        = barrier_rhd_sync_ut::useHostRemoteEndpoint ? ENDPOINT_LOC_TYPE_HOST : ENDPOINT_LOC_TYPE_DEVICE;
    channels = {channel};
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestMesh1DHighestHostRoce(
    HcclComm, const OpParam&, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
    channels.clear();
    if (subcommInfo.size() != 1) {
        return HCCL_E_PARA;
    }
    const auto& group = subcommInfo.front();
    if (std::find(group.begin(), group.end(), topoInfo->userRank) == group.end()) {
        return HCCL_E_PARA;
    }
    for (u32 remoteRank : group) {
        if (remoteRank == topoInfo->userRank) {
            continue;
        }
        HcclChannelDesc channel{};
        channel.remoteRank = remoteRank;
        channel.localEndpoint.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        channel.remoteEndpoint.loc.locType = ENDPOINT_LOC_TYPE_HOST;
        channels.push_back(channel);
    }
    return HCCL_SUCCESS;
}

// ExecTimeoutManager 桩：Barrier RHD DPU 模板的 DPU 线程新路径用其默认超时做握手等待
ExecTimeoutManager::ExecTimeoutManager() : execTimeout_(CUSTOM_TIMEOUT), timeoutSet_(false) {}

ExecTimeoutManager::~ExecTimeoutManager() {}

ExecTimeoutManager& ExecTimeoutManager::Instance()
{
    static ExecTimeoutManager instance;
    return instance;
}

u32 ExecTimeoutManager::GetExecTimeout() { return CUSTOM_TIMEOUT; }
} // namespace ops_hccl

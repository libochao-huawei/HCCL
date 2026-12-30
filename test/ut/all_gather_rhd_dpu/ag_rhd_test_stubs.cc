/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ag_rhd_test_access.h"

#include "alg_data_trans_wrapper.h"
#include "channel.h"
#include "dpu_alg_nhr_opt_wrapper.h"

namespace {

std::vector<ag_rhd_ut::CopyCall> g_copyCalls;
ag_rhd_ut::BatchModeStats g_batchModeStats;
std::vector<ag_rhd_ut::NotifyRecordCall> g_notifyRecordCalls;
std::vector<ag_rhd_ut::NotifyWaitCall> g_notifyWaitCalls;
std::vector<ag_rhd_ut::DpuTransferCall> g_dpuTransferCalls;
std::vector<ag_rhd_ut::DpuThreadEvent> g_dpuThreadEvents;
bool g_shmemForbidden = false;

s32 g_batchModeStartResult = 0;
s32 g_batchModeEndResult = 0;
s32 g_threadSyncResult = 0;
s32 g_sendRequestResult = 0;
s32 g_waitResponseResult = 0;
u32 g_sendMsgId = 1;
u32 g_waitResponseMsgId = 1;

} // namespace

namespace ag_rhd_ut {

std::vector<CopyCall>& CopyCalls() { return g_copyCalls; }

BatchModeStats& BatchModeCounts() { return g_batchModeStats; }

std::vector<NotifyRecordCall>& NotifyRecordCalls() { return g_notifyRecordCalls; }

std::vector<NotifyWaitCall>& NotifyWaitCalls() { return g_notifyWaitCalls; }

std::vector<DpuTransferCall>& DpuTransferCalls() { return g_dpuTransferCalls; }

std::vector<DpuThreadEvent>& DpuThreadEvents() { return g_dpuThreadEvents; }

void ArmShmemForbidden() { g_shmemForbidden = true; }

void DisarmShmemForbidden() { g_shmemForbidden = false; }

void SetBatchModeStartResult(s32 result) { g_batchModeStartResult = result; }

void SetBatchModeEndResult(s32 result) { g_batchModeEndResult = result; }

void SetThreadSyncResult(s32 result) { g_threadSyncResult = result; }

void SetSendRequestResult(s32 result) { g_sendRequestResult = result; }

void SetWaitResponseResult(s32 result) { g_waitResponseResult = result; }

void SetSendMsgId(u32 msgId) { g_sendMsgId = msgId; }

void SetWaitResponseMsgId(u32 msgId) { g_waitResponseMsgId = msgId; }

void ResetStubState()
{
    g_copyCalls.clear();
    g_batchModeStats = BatchModeStats{};
    g_notifyRecordCalls.clear();
    g_notifyWaitCalls.clear();
    g_dpuTransferCalls.clear();
    g_dpuThreadEvents.clear();
    g_shmemForbidden = false;
    g_batchModeStartResult = 0;
    g_batchModeEndResult = 0;
    g_threadSyncResult = 0;
    g_sendRequestResult = 0;
    g_waitResponseResult = 0;
    g_sendMsgId = 1;
    g_waitResponseMsgId = 1;
}

} // namespace ag_rhd_ut

namespace ops_hccl {

// 记录 host 侧拷贝指令（KernelRun 的 LocalDataCopy/PostLocalCopy 消费），供到达性断言使用；
// 返回值恒成功（本 UT 覆盖 batch 守卫窗口，不在 LocalCopy 上注入失败）
HcclResult LocalCopy(const ThreadHandle& thread, const DataSlice& srcSlice, const DataSlice& dstSlice)
{
    (void)thread;
    ag_rhd_ut::CopyCall call;
    call.srcAddr = srcSlice.addr_;
    call.srcOffset = srcSlice.offset_;
    call.srcSize = srcSlice.size_;
    call.dstAddr = dstSlice.addr_;
    call.dstOffset = dstSlice.offset_;
    call.dstSize = dstSlice.size_;
    ag_rhd_ut::CopyCalls().push_back(call);
    ag_rhd_ut::DpuThreadEvents().push_back(ag_rhd_ut::DpuThreadEvent::kLocalCopy);
    return HCCL_SUCCESS;
}

// DpuBatchTransfer 桩：记录 thread / isDrainSupported 与四张切片表的 (size_, count_)，恒返回成功
HcclResult DpuBatchTransfer(std::vector<DpuTransferCtx>& pairs, ThreadHandle thread, bool isDrainSupported)
{
    auto recordSlices = [](const std::vector<DataSlice>& slices, std::vector<ag_rhd_ut::TransferSlice>& out) {
        for (const DataSlice& slice : slices) {
            out.push_back(ag_rhd_ut::TransferSlice{slice.size_, slice.count_});
        }
    };
    for (const DpuTransferCtx& ctx : pairs) {
        ag_rhd_ut::DpuTransferCall call;
        call.thread = thread;
        call.isDrainSupported = isDrainSupported;
        recordSlices(ctx.txSrcSlices, call.txSrcSlices);
        recordSlices(ctx.txDstSlices, call.txDstSlices);
        recordSlices(ctx.rxSrcSlices, call.rxSrcSlices);
        recordSlices(ctx.rxDstSlices, call.rxDstSlices);
        ag_rhd_ut::DpuTransferCalls().push_back(call);
    }
    ag_rhd_ut::DpuThreadEvents().push_back(ag_rhd_ut::DpuThreadEvent::kDpuTransfer);
    return HCCL_SUCCESS;
}

// 以下 6 个桩仅满足链接：InsTempAllGatherRHD/InsTempAllGatherRHDDPU 的 vtable 引用其
// CalcRes/KernelRun 等虚函数体，其内部对 channel 申请与传输原语的调用必须可解析；
// 本 UT 用例只驱动 DPU 版 KernelRun（host 侧装载/卸载与协议交互），不触达这些路径。
// 与 nhr_test_stubs.cc 的空桩口径一致（返回成功、无副作用）。
HcclResult CalcChannelRequestMesh1D(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)subcommInfo;
    (void)channels;
    return HCCL_SUCCESS;
}

HcclResult CalcChannelRequestMesh1DHighestHostRoce(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    const std::vector<std::vector<u32>>& subcommInfo, std::vector<HcclChannelDesc>& channels)
{
    (void)comm;
    (void)param;
    (void)topoInfo;
    (void)subcommInfo;
    (void)channels;
    return HCCL_SUCCESS;
}

HcclResult PreSyncInterThreads(
    const ThreadHandle& mainThread, const std::vector<ThreadHandle>& subThreads,
    const std::vector<u32>& notifyIdxMainToSub)
{
    (void)mainThread;
    (void)subThreads;
    (void)notifyIdxMainToSub;
    return HCCL_SUCCESS;
}

HcclResult PostSyncInterThreads(
    const ThreadHandle& mainThread, const std::vector<ThreadHandle>& subThreads,
    const std::vector<u32>& notifyIdxSubToMain)
{
    (void)mainThread;
    (void)subThreads;
    (void)notifyIdxSubToMain;
    return HCCL_SUCCESS;
}

HcclResult SendRecvRead(const SendRecvInfo& sendRecvInfo, const ThreadHandle& thread)
{
    (void)sendRecvInfo;
    (void)thread;
    return HCCL_SUCCESS;
}

HcclResult SendRecvBatchWrite(const SendRecvInfo& sendRecvInfo, const ThreadHandle& thread)
{
    (void)sendRecvInfo;
    (void)thread;
    return HCCL_SUCCESS;
}

} // namespace ops_hccl

// 与 hcomm_primitives.h（extern "C"）/hcomm_primitives_dl.h（extern "C" 弱声明）保持同签名；
// UT 强符号定义覆盖弱声明。Start/End 计数供守卫断言，其余按 g_*Result 透传注入值。
// ArmShmemForbidden 置位期间，HcommBatchModeEnd / HcommThreadSynchronize / HcommSendRequest 被调用即 ADD_FAILURE。
extern "C" {

int32_t HcommBatchModeStart(const char* batchTag)
{
    (void)batchTag;
    ag_rhd_ut::BatchModeCounts().startCount++;
    return g_batchModeStartResult;
}

int32_t HcommBatchModeEnd(const char* batchTag)
{
    (void)batchTag;
    if (g_shmemForbidden) {
        ADD_FAILURE() << "HcommBatchModeEnd must not be called on the DPU thread path "
                         "(eager switch belongs to the shared-memory path)";
    }
    ag_rhd_ut::BatchModeCounts().endCount++;
    return g_batchModeEndResult;
}

int32_t HcommThreadSynchronize(ThreadHandle thread)
{
    (void)thread;
    if (g_shmemForbidden) {
        ADD_FAILURE() << "HcommThreadSynchronize must not be called on the DPU thread path";
    }
    return g_threadSyncResult;
}

// 记录 (thread, dstThread, notifyIdx)，供 DPU 线程新路径断言握手顺序与句柄透传。
int32_t HcommThreadNotifyRecordOnThread(ThreadHandle thread, ThreadHandle dstThread, uint32_t dstNotifyIdx)
{
    ag_rhd_ut::NotifyRecordCall call;
    call.thread = thread;
    call.dstThread = dstThread;
    call.notifyIdx = dstNotifyIdx;
    ag_rhd_ut::NotifyRecordCalls().push_back(call);
    ag_rhd_ut::DpuThreadEvents().push_back(ag_rhd_ut::DpuThreadEvent::kNotifyRecord);
    return 0;
}

// 记录 (thread, notifyIdx, timeOut)，供 DPU 线程新路径断言握手顺序与超时来源。
int32_t HcommThreadNotifyWaitOnThread(ThreadHandle thread, uint32_t notifyIdx, uint32_t timeOut)
{
    ag_rhd_ut::NotifyWaitCall call;
    call.thread = thread;
    call.notifyIdx = notifyIdx;
    call.timeOut = timeOut;
    ag_rhd_ut::NotifyWaitCalls().push_back(call);
    ag_rhd_ut::DpuThreadEvents().push_back(ag_rhd_ut::DpuThreadEvent::kNotifyWait);
    return 0;
}

int32_t HcommSendRequest(uint64_t handle, const char* msgTag, const void* src, size_t sizeByte, uint32_t* msgId)
{
    (void)handle;
    (void)msgTag;
    (void)src;
    (void)sizeByte;
    if (g_shmemForbidden) {
        ADD_FAILURE() << "HcommSendRequest must not be called on the DPU thread path "
                         "(DPURunInfo offload belongs to the shared-memory path)";
    }
    if (msgId != nullptr) {
        *msgId = g_sendMsgId;
    }
    return g_sendRequestResult;
}

int32_t HcommWaitResponse(uint64_t handle, void* dst, size_t sizeByte, uint32_t* msgId)
{
    (void)handle;
    (void)dst;
    (void)sizeByte;
    if (msgId != nullptr) {
        *msgId = g_waitResponseMsgId;
    }
    return g_waitResponseResult;
}

} // extern "C"

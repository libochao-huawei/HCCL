/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "barrier_rhd_test_stubs.h"

#include <gtest/gtest.h>

#include "dpu_alg_data_trans_wrapper.h"

namespace {
std::vector<barrier_rhd_ut::StubEvent> g_events;
std::vector<barrier_rhd_ut::NotifyCall> g_notifyCalls;
std::vector<barrier_rhd_ut::SendRecvWriteCall> g_sendRecvWriteCalls;
bool g_shmemForbidden = false;

// 禁令置位期间，共享内存老路径的原语被调用即判用例失败
void ReportShmemPrimitive(const char* primitive)
{
    if (g_shmemForbidden) {
        ADD_FAILURE() << primitive << " must not be called on the DPU thread path";
    }
}
} // namespace

namespace barrier_rhd_ut {

std::vector<StubEvent>& Events() { return g_events; }

std::vector<NotifyCall>& NotifyCalls() { return g_notifyCalls; }

std::vector<SendRecvWriteCall>& SendRecvWriteCalls() { return g_sendRecvWriteCalls; }

void ArmShmemForbidden() { g_shmemForbidden = true; }

void DisarmShmemForbidden() { g_shmemForbidden = false; }

void ResetStubState()
{
    g_events.clear();
    g_notifyCalls.clear();
    g_sendRecvWriteCalls.clear();
    g_shmemForbidden = false;
}

} // namespace barrier_rhd_ut

namespace ops_hccl {

// DpuSendRecvWrite 桩：记录下发线程、drain 支持标志、收发通道句柄与切片总数，恒返回成功
HcclResult DpuSendRecvWrite(const SendRecvInfo& sendRecvInfo, ThreadHandle thread, bool isDrainSupported)
{
    const TxRxSlicesList& slices = sendRecvInfo.sendRecvSlices_;
    barrier_rhd_ut::SendRecvWriteCall call;
    call.thread = thread;
    call.isDrainSupported = isDrainSupported;
    call.txChannel = sendRecvInfo.sendRecvChannels_.txChannel_.handle;
    call.rxChannel = sendRecvInfo.sendRecvChannels_.rxChannel_.handle;
    call.sliceNum = slices.txSlicesList_.srcSlices_.size() + slices.txSlicesList_.dstSlices_.size()
                    + slices.rxSlicesList_.srcSlices_.size() + slices.rxSlicesList_.dstSlices_.size();
    barrier_rhd_ut::SendRecvWriteCalls().push_back(call);
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kSendRecvWrite);
    return HCCL_SUCCESS;
}

} // namespace ops_hccl

// 与 hcomm_primitives.h 的 extern "C" 声明保持同签名；UT 强符号定义覆盖之
extern "C" {

// 记录 (thread, dstThread, notifyIdx)
int32_t HcommThreadNotifyRecordOnThread(ThreadHandle thread, ThreadHandle dstThread, uint32_t dstNotifyIdx)
{
    barrier_rhd_ut::NotifyCall call;
    call.isRecord = true;
    call.thread = thread;
    call.dstThread = dstThread;
    call.notifyIdx = dstNotifyIdx;
    barrier_rhd_ut::NotifyCalls().push_back(call);
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kNotifyRecord);
    return 0;
}

// 记录 (thread, notifyIdx, timeOut)
int32_t HcommThreadNotifyWaitOnThread(ThreadHandle thread, uint32_t notifyIdx, uint32_t timeOut)
{
    barrier_rhd_ut::NotifyCall call;
    call.thread = thread;
    call.notifyIdx = notifyIdx;
    call.timeOut = timeOut;
    barrier_rhd_ut::NotifyCalls().push_back(call);
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kNotifyWait);
    return 0;
}

int32_t HcommBatchModeEnd(const char* batchTag)
{
    (void)batchTag;
    ReportShmemPrimitive("HcommBatchModeEnd");
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kBatchModeEnd);
    return 0;
}

int32_t HcommBatchModeStart(const char* batchTag)
{
    (void)batchTag;
    ReportShmemPrimitive("HcommBatchModeStart");
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kBatchModeStart);
    return 0;
}

int32_t HcommThreadSynchronize(ThreadHandle thread)
{
    (void)thread;
    ReportShmemPrimitive("HcommThreadSynchronize");
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kThreadSynchronize);
    return 0;
}

// 请求与响应固定配对同一 msgId，老路径才能走到恢复 batch 模式
int32_t HcommSendRequest(uint64_t handle, const char* msgTag, const void* src, size_t sizeByte, uint32_t* msgId)
{
    (void)handle;
    (void)msgTag;
    (void)src;
    (void)sizeByte;
    ReportShmemPrimitive("HcommSendRequest");
    if (msgId != nullptr) {
        *msgId = 1;
    }
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kSendRequest);
    return 0;
}

int32_t HcommWaitResponse(uint64_t handle, void* dst, size_t sizeByte, uint32_t* msgId)
{
    (void)handle;
    (void)dst;
    (void)sizeByte;
    ReportShmemPrimitive("HcommWaitResponse");
    if (msgId != nullptr) {
        *msgId = 1;
    }
    barrier_rhd_ut::Events().push_back(barrier_rhd_ut::StubEvent::kWaitResponse);
    return 0;
}

} // extern "C"

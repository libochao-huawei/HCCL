/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BARRIER_RHD_TEST_STUBS_H
#define BARRIER_RHD_TEST_STUBS_H

#include <cstddef>
#include <vector>

#include "template_utils.h"

namespace barrier_rhd_ut {
using namespace ops_hccl;

// 桩的调用事件，按发生顺序记入事件表：用于断言握手与步骤搬运的相对时序、老路径的原语顺序
enum class StubEvent {
    kNotifyRecord,
    kNotifyWait,
    kSendRecvWrite,
    kBatchModeEnd,
    kThreadSynchronize,
    kSendRequest,
    kWaitResponse,
    kBatchModeStart,
};

std::vector<StubEvent>& Events();

// 线程 notify 原语的实参：发信号（isRecord）记录 dstThread，等待记录 timeOut
struct NotifyCall {
    bool isRecord = false;
    ThreadHandle thread = 0;
    ThreadHandle dstThread = 0;
    u32 notifyIdx = 0;
    u32 timeOut = 0;
};

std::vector<NotifyCall>& NotifyCalls();

// DpuSendRecvWrite 桩的一次调用：下发线程、drain 支持标志、收发通道句柄与数据切片总数
struct SendRecvWriteCall {
    ThreadHandle thread = 0;
    bool isDrainSupported = false;
    ChannelHandle txChannel = 0;
    ChannelHandle rxChannel = 0;
    size_t sliceNum = 0;
};

std::vector<SendRecvWriteCall>& SendRecvWriteCalls();

// 共享内存老路径禁入开关：置位期间 batch 切换、线程同步、请求下发与响应等待的桩被调用即 ADD_FAILURE
void ArmShmemForbidden();
void DisarmShmemForbidden();

// 清空全部录制并解除禁令
void ResetStubState();

} // namespace barrier_rhd_ut

#endif // BARRIER_RHD_TEST_STUBS_H

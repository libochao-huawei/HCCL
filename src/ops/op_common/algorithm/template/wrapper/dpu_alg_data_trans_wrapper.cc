/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dpu_alg_data_trans_wrapper.h"
#include "exec_timeout_manager.h"
#include "hcomm_primitives.h"
#ifndef AICPU_COMPILE
#include "dlsym_common.h"
#include "hcomm_dlsym.h"
#include "hcomm_primitives_dl.h"
#include "log.h"
#endif

namespace ops_hccl {

bool DpuProbeWriteNbiUsable(ChannelHandle channel)
{
    if (channel == 0) {
        return false;
    }
#ifndef AICPU_COMPILE
    // 设备代际门控（与 HCOMM 实现同源）：内置通道 WriteNbi 仅 950 及后续代际真实支持，其余平台一律
    // 返回 E_NOT_SUPPORT（host-DPU 既定平台 910B 亦然，而符号在非 950 平台同样导出），不门控则首片写即中断集合通信
    HcclDevType deviceType = HcclDevType::DEV_TYPE_COUNT;
    if (HcclGetDeviceType(deviceType) != HCCL_SUCCESS || !EqualToOrGreaterThan950(deviceType)) {
        return false;
    }
    // 能力仅取 dlsym 符号支持标志（INIT_SUPPORT_FLAG 初始化一次，进程内不变），无数据面副作用；
    // 老 HCOMM 无该原语符号时标志为 false，调用方回退逐片带 notify
    return HcommIsSupportHcommWriteNbiOnThread();
#else
    return false;
#endif
}

HcclResult HcommChannelDrainOnThreadWithCompat(ThreadHandle thread, ChannelHandle channel, bool isDrainSupported)
{
    if (channel == 0) {
        HCCL_ERROR("[HcommChannelDrainOnThread] channel is nullptr.");
        return HCCL_E_PTR;
    }

#ifndef AICPU_COMPILE
    int32_t hcommVersion = 0;
    CHK_RET(GetHcommVersion(&hcommVersion));
    isDrainSupported = (hcommVersion >= HOST_CHANNEL_DRAIN_MIN_HCOMM_VERSION);
#endif
    if (!isDrainSupported) {
        HCCL_WARNING("[HcommChannelDrainOnThread] HCOMM does not support Host Channel Drain, "
                     "fallback to HcommChannelFenceOnThread.");
        return static_cast<HcclResult>(HcommChannelFenceOnThread(thread, channel));
    }

    const HcclResult drainRet = static_cast<HcclResult>(HcommChannelDrainOnThread(thread, channel));
    if (drainRet == HCCL_E_PTR) {
        HCCL_ERROR(
            "[HcommChannelDrainOnThread] failed with HCCL_E_PTR, channel[0x%llx]. Check channel or update HCOMM.",
            static_cast<unsigned long long>(channel));
    }
    return drainRet;
}

HcclResult DpuSendRecvWrite(const SendRecvInfo& sendRecvInfo, ThreadHandle thread, bool isDrainSupported)
{
    const u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
    const std::vector<DataSlice> srcSlices = sendRecvInfo.sendRecvSlices_.txSlicesList_.srcSlices_;
    const std::vector<DataSlice> dstSlices = sendRecvInfo.sendRecvSlices_.txSlicesList_.dstSlices_;
    const ChannelInfo& sendChannel = sendRecvInfo.sendRecvChannels_.txChannel_;
    const ChannelInfo& recvChannel = sendRecvInfo.sendRecvChannels_.rxChannel_;
    u32 repeatNum = srcSlices.size();
    // 末片notify优化：前 n-1 片普通写不消耗对端 RQE，仅末片携带 notify；能力缺失回退逐片带 notify
    const bool plainWriteSupported = repeatNum > 0 && DpuProbeWriteNbiUsable(sendChannel.handle);
    // 向write rank发送tx同步，确保该rank的hcclBuffer可用
    // 这里只是在host上向device下任务，所以实际在host侧不会因为wait而阻塞
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, recvChannel.handle, NOTIFY_IDX_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, sendChannel.handle, NOTIFY_IDX_ACK, execTimeout)));
    for (int i = 0; i < repeatNum; i++) {
        // tx同步完成后准备将自己的userIn上的数据写到对方的hcclBuffer上
        const DataSlice srcSlice = srcSlices[i];
        const DataSlice dstSlcie = dstSlices[i];
        void* dst = static_cast<void*>(static_cast<s8*>(dstSlcie.addr_) + dstSlcie.offset_);
        void* src = static_cast<void*>(static_cast<s8*>(srcSlice.addr_) + srcSlice.offset_);
        if (plainWriteSupported && (static_cast<u32>(i) + 1 < repeatNum)) {
            // 同一 QP 的 WQE 严格保序，末片 notify 到达即代表该批全部落盘，前 n-1 片无需 notify
            CHK_RET(
                static_cast<HcclResult>(HcommWriteNbiOnThread(thread, sendChannel.handle, dst, src, srcSlice.size_)));
            if (static_cast<u32>(i) + 2 == repeatNum) {
                // 前 n-1 片普通写完成后、末片 notify 写之前 drain，冲刷该通道在途 WQE
                CHK_RET(HcommChannelDrainOnThreadWithCompat(thread, sendChannel.handle, isDrainSupported));
            }
        } else {
            CHK_RET(static_cast<HcclResult>(HcommWriteWithNotifyNbiOnThread(
                thread, sendChannel.handle, dst, src, srcSlice.size_, NOTIFY_IDX_DATA_SIGNAL)));
        }
    }
    // 分别对发送/接收Channel执行Drain操作，如果Handle相同则只执行一次，避免wqe累积
    CHK_RET(HcommChannelDrainOnThreadWithCompat(thread, sendChannel.handle, isDrainSupported));
    if (recvChannel.handle != sendChannel.handle) {
        CHK_RET(HcommChannelDrainOnThreadWithCompat(thread, recvChannel.handle, isDrainSupported));
    }
    if (plainWriteSupported) {
        // 发送端仅末片携带 notify，接收端每对端仅等待一次（与对端 DpuRecvWrite 的回敬次数镜像）
        CHK_RET(static_cast<HcclResult>(
            HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_DATA_SIGNAL, execTimeout)));
    } else {
        for (int i = 0; i < repeatNum; i++) {
            CHK_RET(static_cast<HcclResult>(
                HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_DATA_SIGNAL, execTimeout)));
        }
    }
    CHK_RET(static_cast<HcclResult>(HcommFenceOnThread(thread)));
    return HCCL_SUCCESS;
}

HcclResult DpuSendWrite(const DataInfo& sendInfo, ThreadHandle thread, bool isDrainSupported)
{
    const u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
    const std::vector<DataSlice> srcSlices = sendInfo.slices_.srcSlices_;
    const std::vector<DataSlice> dstSlices = sendInfo.slices_.dstSlices_;
    const ChannelInfo& sendChannel = sendInfo.channel_;
    u32 sliceNum = srcSlices.size();
    // 末片notify优化：同上，前 n-1 片普通写、仅末片携带 notify；能力缺失自动回退逐片带 notify。
    const bool plainWriteSupported = sliceNum > 0 && DpuProbeWriteNbiUsable(sendChannel.handle);
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, sendChannel.handle, NOTIFY_IDX_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, sendChannel.handle, NOTIFY_IDX_ACK, execTimeout)));
    for (int i = 0; i < sliceNum; i++) {
        const DataSlice srcSlice = srcSlices[i];
        const DataSlice dstSlcie = dstSlices[i];
        void* dst = static_cast<void*>(static_cast<s8*>(dstSlcie.addr_) + dstSlcie.offset_);
        void* src = static_cast<void*>(static_cast<s8*>(srcSlice.addr_) + srcSlice.offset_);
        if (plainWriteSupported && (static_cast<u32>(i) + 1 < sliceNum)) {
            CHK_RET(
                static_cast<HcclResult>(HcommWriteNbiOnThread(thread, sendChannel.handle, dst, src, srcSlice.size_)));
            if (static_cast<u32>(i) + 2 == sliceNum) {
                // 前 n-1 片普通写完成后、末片 notify 写之前 drain，冲刷该通道在途 WQE
                CHK_RET(HcommChannelDrainOnThreadWithCompat(thread, sendChannel.handle, isDrainSupported));
            }
        } else {
            CHK_RET(static_cast<HcclResult>(HcommWriteWithNotifyNbiOnThread(
                thread, sendChannel.handle, dst, src, srcSlice.size_, NOTIFY_IDX_DATA_SIGNAL)));
        }
    }
    CHK_RET(HcommChannelDrainOnThreadWithCompat(thread, sendChannel.handle, isDrainSupported));
    return HCCL_SUCCESS;
}

HcclResult DpuRecvWrite(const DataInfo& recvInfo, ThreadHandle thread, bool isDrainSupported)
{
    const u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
    const std::vector<DataSlice> srcSlices = recvInfo.slices_.srcSlices_;
    const std::vector<DataSlice> dstSlices = recvInfo.slices_.dstSlices_;
    const ChannelInfo& recvChannel = recvInfo.channel_;
    u32 sliceNum = srcSlices.size();
    // 末片notify优化镜像：仅等待/回敬一次 DATA_SIGNAL（与对端镜像），能力缺失回退逐片 Record/Wait
    const bool plainWriteSupported = sliceNum > 0 && DpuProbeWriteNbiUsable(recvChannel.handle);
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, recvChannel.handle, NOTIFY_IDX_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_ACK, execTimeout)));
    if (plainWriteSupported) {
        CHK_RET(static_cast<HcclResult>(
            HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_DATA_SIGNAL, execTimeout)));
    } else {
        for (int i = 0; i < sliceNum; i++) {
            CHK_RET(static_cast<HcclResult>(
                HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_DATA_SIGNAL, execTimeout)));
        }
    }
    CHK_RET(static_cast<HcclResult>(HcommFenceOnThread(thread)));
    return HCCL_SUCCESS;
}

HcclResult SendWriteForNda(const DataInfo& sendInfo, const ThreadHandle& thread)
{
    const std::vector<DataSlice> srcSlices = sendInfo.slices_.srcSlices_;
    const std::vector<DataSlice> dstSlices = sendInfo.slices_.dstSlices_;
    const ChannelInfo& sendChannel = sendInfo.channel_;
    // 获取执行超时时间
    u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
    // 只发方向：等待对端 cclBuffer 可用，本端无需向对端回 ACK
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, sendChannel.handle, NOTIFY_IDX_ACK, execTimeout)));
    u32 repeatNum = srcSlices.size();
    for (int i = 0; i < repeatNum; i++) {
        // tx同步完成后准备将自己的userIn上的数据写到对方的hcclBuffer上
        const DataSlice srcSlice = srcSlices[i];
        const DataSlice dstSlice = dstSlices[i];
        if (srcSlice.size_ == 0) {
            HCCL_WARNING("[AlgDataTransWrapper] SendWriteForNda: size is 0.");
            continue;
        }
        void* dst = static_cast<void*>(static_cast<s8*>(dstSlice.addr_) + dstSlice.offset_);
        void* src = static_cast<void*>(static_cast<s8*>(srcSlice.addr_) + srcSlice.offset_);
        CHK_RET(static_cast<HcclResult>(HcommWriteOnThread(thread, sendChannel.handle, dst, src, srcSlice.size_)));
    }
    // 写完之后做DATA_SIGNAL同步告诉对面写完了
    CHK_RET(
        static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, sendChannel.handle, NOTIFY_IDX_DATA_SIGNAL)));
    // 后同步，等对端告知数据接收完成
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, sendChannel.handle, NOTIFY_IDX_FIN_ACK, execTimeout)));
    return HCCL_SUCCESS;
}

HcclResult RecvWriteForNda(const DataInfo& recvInfo, const ThreadHandle& thread)
{
    const ChannelInfo& recvChannel = recvInfo.channel_;
    // 获取执行超时时间
    u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
    // 只收方向：本端 cclBuffer 已就绪，通知对端可以写
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, recvChannel.handle, NOTIFY_IDX_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_DATA_SIGNAL, execTimeout)));
    // 后同步，告知对端本端数据接收完成
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, recvChannel.handle, NOTIFY_IDX_FIN_ACK)));
    return HCCL_SUCCESS;
}

HcclResult SendRecvWriteForNda(const SendRecvInfo& sendRecvInfo, const ThreadHandle& thread)
{
    const std::vector<DataSlice> srcSlices = sendRecvInfo.sendRecvSlices_.txSlicesList_.srcSlices_;
    const std::vector<DataSlice> dstSlices = sendRecvInfo.sendRecvSlices_.txSlicesList_.dstSlices_;
    const ChannelInfo& sendChannel = sendRecvInfo.sendRecvChannels_.txChannel_;
    const ChannelInfo& recvChannel = sendRecvInfo.sendRecvChannels_.rxChannel_;
    // 获取执行超时时间
    u32 execTimeout = ExecTimeoutManager::Instance().GetExecTimeout();
    // 向write rank发送tx同步，确保该rank的hcclBuffer可用
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, recvChannel.handle, NOTIFY_IDX_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, sendChannel.handle, NOTIFY_IDX_ACK, execTimeout)));
    u32 repeatNum = srcSlices.size();
    for (int i = 0; i < repeatNum; i++) {
        // tx同步完成后准备将自己的userIn上的数据写到对方的hcclBuffer上
        const DataSlice srcSlice = srcSlices[i];
        const DataSlice dstSlice = dstSlices[i];
        if (srcSlice.size_ == 0) {
            HCCL_WARNING("[AlgDataTransWrapper] SendRecvWrite: size is 0.");
            continue;
        }
        void* dst = static_cast<void*>(static_cast<s8*>(dstSlice.addr_) + dstSlice.offset_);
        void* src = static_cast<void*>(static_cast<s8*>(srcSlice.addr_) + srcSlice.offset_);
        CHK_RET(static_cast<HcclResult>(HcommWriteOnThread(thread, sendChannel.handle, dst, src, srcSlice.size_)));
    }
    // 写完之后做DATA_SIGNAL同步告诉对面写完了
    CHK_RET(
        static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, sendChannel.handle, NOTIFY_IDX_DATA_SIGNAL)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, recvChannel.handle, NOTIFY_IDX_DATA_SIGNAL, execTimeout)));
    // 后同步，对端告诉本端数据接收完成了
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, recvChannel.handle, NOTIFY_IDX_FIN_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, sendChannel.handle, NOTIFY_IDX_FIN_ACK, execTimeout)));
    return HCCL_SUCCESS;
}

HcclResult SendNdaSlices(
    const ChannelInfo& channel, const std::vector<DataSlice>& srcSlices, const std::vector<DataSlice>& dstSlices,
    const ThreadHandle& thread)
{
    CHK_PRT_RET(
        srcSlices.size() != dstSlices.size(), HCCL_ERROR("[SendNdaSlices] unmatched slice counts"), HCCL_E_PARA);
    for (size_t i = 0; i < srcSlices.size(); ++i) {
        CHK_PRT_RET(
            srcSlices[i].size_ != dstSlices[i].size_, HCCL_ERROR("[SendNdaSlices] unmatched slice sizes"), HCCL_E_PARA);
        CHK_PRT_RET(
            srcSlices[i].size_ != 0 && (srcSlices[i].addr_ == nullptr || dstSlices[i].addr_ == nullptr),
            HCCL_ERROR("[SendNdaSlices] null address for non-empty slice[%zu]", i), HCCL_E_PARA);
    }
    const u32 timeout = ExecTimeoutManager::Instance().GetExecTimeout();
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyWaitOnThread(thread, channel.handle, NOTIFY_IDX_ACK, timeout)));
    for (size_t i = 0; i < srcSlices.size(); ++i) {
        if (srcSlices[i].size_ != 0) {
            CHK_RET(static_cast<HcclResult>(HcommWriteOnThread(
                thread, channel.handle, static_cast<char*>(dstSlices[i].addr_) + dstSlices[i].offset_,
                static_cast<char*>(srcSlices[i].addr_) + srcSlices[i].offset_, srcSlices[i].size_)));
        }
    }
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, channel.handle, NOTIFY_IDX_DATA_SIGNAL)));
    CHK_RET(
        static_cast<HcclResult>(HcommChannelNotifyWaitOnThread(thread, channel.handle, NOTIFY_IDX_FIN_ACK, timeout)));
    return HCCL_SUCCESS;
}

HcclResult RecvNdaSlices(const ChannelInfo& channel, const ThreadHandle& thread)
{
    const u32 timeout = ExecTimeoutManager::Instance().GetExecTimeout();
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, channel.handle, NOTIFY_IDX_ACK)));
    CHK_RET(static_cast<HcclResult>(
        HcommChannelNotifyWaitOnThread(thread, channel.handle, NOTIFY_IDX_DATA_SIGNAL, timeout)));
    CHK_RET(static_cast<HcclResult>(HcommChannelNotifyRecordOnThread(thread, channel.handle, NOTIFY_IDX_FIN_ACK)));
    return HCCL_SUCCESS;
}

} // namespace ops_hccl

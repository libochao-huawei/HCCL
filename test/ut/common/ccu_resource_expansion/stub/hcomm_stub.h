/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CCU_RESOURCE_EXPANSION_HCOMM_STUB_H
#define CCU_RESOURCE_EXPANSION_HCOMM_STUB_H

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "ccu_res_dl.h"
#include "dev_type.h"
#include "hccl_host_comm_dl.h"

namespace ut_stub {
constexpr CcuInsHandle ORIGINAL_INS = 100;
constexpr CcuInsHandle EXTRA_INS = 200;
constexpr CcuKernelHandle OLD_KERNEL = 300;
constexpr uint32_t KERNEL_NEED = 600;
constexpr uint32_t ORIGINAL_CAPACITY = 32;
constexpr uint32_t DEVICE_REMAIN = 4096;
constexpr char EXTRA_TAG[] = "hccl_ccu_extra_ins_commA";
// 图模式内存注册旁路用例：算子tag、对端已注册内存的标签/地址/大小（hostdpu_graph_mode_mem_reg_test 使用）
constexpr char MEM_REG_PARAM_TAG[] = "ut";
constexpr char GRAPH_MODE_INPUT_TAG[] = "ut_InputBuffer";
constexpr char GRAPH_MODE_OUTPUT_TAG[] = "ut_OutputBuffer";
constexpr uint64_t GRAPH_MODE_REMOTE_MEM_SIZE = 64;
constexpr uintptr_t GRAPH_MODE_REMOTE_INPUT_ADDR = 0x3000;
constexpr uintptr_t GRAPH_MODE_REMOTE_OUTPUT_ADDR = 0x4000;
constexpr std::array<HcommCcuResType, 6> RES_TYPES = {
    HCOMM_CCU_RES_TYPE_LOOP,    HCOMM_CCU_RES_TYPE_CCU_BUF, HCOMM_CCU_RES_TYPE_VARIABLE,
    HCOMM_CCU_RES_TYPE_ADDRESS, HCOMM_CCU_RES_TYPE_EVENT,   HCOMM_CCU_RES_TYPE_CCU_THREAD,
};

// 模拟HCCL专用context的句柄记录，不代替被测资源申请逻辑。
struct ExpansionCtx {
    CcuInsHandle insHandle = 0;
};

using ResourceNumbers = std::map<HcommCcuResType, uint32_t>;
using ContextKey = std::tuple<uintptr_t, std::string, CommEngine>;

struct Descriptor {
    uint32_t dieId = 0;
    ResourceNumbers numbers;
};

struct MockResources {
    int hcommVersion = CANN_VERSION_NUM;
    std::string commName = "commA";
    HcclDevType device = HcclDevType::DEV_TYPE_950;
    uint32_t remain = DEVICE_REMAIN;
    HcclResult callbackRegistrationResult = HCCL_SUCCESS;
    bool callbackSupported = true;
    HcclCommStateCallback cleanupCallback = nullptr;
    void* callbackArgs = nullptr;
    std::string callbackName;
    uint32_t callbackRegistrations = 0;
    HcclResult contextCreateResult = HCCL_SUCCESS;
    CcuResult destroyResult = CCU_SUCCESS;
    CcuResult registerResult = CCU_SUCCESS;
    HcommCcuResDescHandle nextDesc = 1;
    std::map<HcommCcuResDescHandle, Descriptor> descriptors;
    std::map<HcommCcuResDescHandle, uint32_t> releaseCounts;
    std::map<ContextKey, std::vector<uint8_t>> contexts;
    std::map<CcuInsHandle, ResourceNumbers> instances;
    std::vector<ResourceNumbers> createRequests;
    std::vector<CcuInsHandle> queriedInstances;
    std::vector<CcuInsHandle> registerTargets;
    std::vector<CcuInsHandle> destroyedInstances;
    std::vector<uint32_t> remainQueryDies;
    std::vector<std::string> contextQueries;
    std::vector<CcuKernelHandle> oldKernels{OLD_KERNEL};
    CcuInsHandle oldKernelOwner = ORIGINAL_INS;
    uint32_t assignCalls = 0;
    uint32_t deviceQueries = 0;
    bool aicpuKernelLaunchSupported = true;
    uint32_t negotiationCalls = 0;
    bool memcpyEnabled = false;
    HcclResult memcpyResult = HCCL_SUCCESS;
    std::vector<char> reusedCtx;
    uint32_t memcpyCalls = 0;
    uint32_t memRegCount = 0;
    uint32_t channelAcquireCalls = 0;
    uint32_t acquiredMemHandleNum = 0;              // 最近一次建链请求携带的内存句柄数
    HcclResult channelAcquireResult = HCCL_SUCCESS; // 建链返回值，CCU 逐 kernel 协商用例注入 HCCL_E_UNAVAIL
    bool channelQuerySupported = false; // 通道查询能力位，置 true 时本次新建通道记入 acquiredChannels
    uint32_t channelDestroyCalls = 0;
    uint32_t destroyedChannelNum = 0;    // 最近一次销毁的通道数
    bool channelDestroySupported = true; // 通道销毁能力位，为 false 时跳过 CCU 多卡资源协商
    CommEngine acquiredEngine = CommEngine::COMM_ENGINE_RESERVED;
    uint32_t remoteMemsQueryCount = 0;
    bool localResourcesAvailable = false;
    HcclResult negotiationResult = HCCL_SUCCESS;
    std::array<uint8_t, 16> cclBuffer{};
    // 端点属性注入（建链摘要去重用例用）：端口组大小与 dieId，默认与既有桩行为一致
    uint32_t endpointPortGroupSize = 1;
    uint32_t endpointDieId = 0;
};

extern thread_local MockResources g_resources;

ResourceNumbers KernelNumbers();
ContextKey MakeKey(HcclComm comm, const char* tag, CommEngine engine);
void KernelForResourceQuery();
} // namespace ut_stub

#endif // CCU_RESOURCE_EXPANSION_HCOMM_STUB_H

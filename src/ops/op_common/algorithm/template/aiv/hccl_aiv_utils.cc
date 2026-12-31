/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <mutex>
#include <type_traits>
#include <condition_variable>
#include <vector>
#include <iostream>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <deque>
#include <sstream>
#include <algorithm>
#include <map>
#include <memory>
#include <cstdlib>
#include "rt_external.h"
#include "adapter_acl.h"
#include "hccl_aiv_utils.h"
#include "aiv_kernel_def.h"
#include "alg_env_config.h"
#include "config_log.h"
#include "dlsym_common.h"
#include "dlhcomm_function.h"
#include "hcomm_dlsym.h"
#include "hccl/hccl_res.h"
#include "adapter_error_manager_pub.h"
#include "stuck_detect_counter_helper.h"
#include "aiv_stuck_counter_util.h"
#ifdef HCCL_STATIC_MODE
#include "acl_rt.h"
#endif

using namespace std;
using namespace ops_hccl;

extern "C" {
// 以下可选 acl/rt 符号仅部分版本 CANN 提供，统一用 dlsym_common.h 的 DECL_WEAK_FUNC 做 weak 声明，
// 符号缺失时引用解析为 nullptr、不阻塞动态库加载，运行时通过 nullptr 判断做兼容性回退：
// aclrtExceptionInfoCallbackRegister 不可用时回退 rtRegTaskFailCallbackByModule；
// aclrtGetThreadLastTaskIdAndStreamId 不可用时回退 rtGetTaskIdAndStreamID。
DECL_WEAK_FUNC(aclError, aclrtExceptionInfoCallbackRegister, void (*callback)(aclrtExceptionInfo*));
DECL_WEAK_FUNC(aclError, aclrtGetThreadLastTaskIdAndStreamId, uint32_t* taskId, uint32_t* streamId);
DECL_WEAK_FUNC(rtError_t, rtGetTaskIdAndStreamID, uint32_t* taskId, uint32_t* streamId);
DECL_WEAK_FUNC(rtError_t, rtRegTaskFailCallbackByModule, const char_t* moduleName, rtTaskFailCallback callback);
}

#ifdef HCCL_STATIC_MODE
// 静态库模式下，AIV kernel `.o` 已通过 `ld -r -b binary` 内嵌进 libhccl_static.a。
// 这里声明 ld 自动生成的 _binary_<name>_start/end 符号，
// 并在 RegisterKernel 时用 aclrtBinaryLoadFromData 从内存加载，
// 无需依赖 ${ASCEND_HOME_PATH}/lib64 下的 .o 文件。
extern "C" {
#define DECL_AIV_EMBED(stem)                        \
    extern const char _binary_##stem##_bin_start[]; \
    extern const char _binary_##stem##_bin_end[]
DECL_AIV_EMBED(hccl_aiv_all_gather_op_910_95);
DECL_AIV_EMBED(hccl_aiv_all_reduce_op_910_95);
DECL_AIV_EMBED(hccl_aiv_all_to_all_op_910_95);
DECL_AIV_EMBED(hccl_aiv_all_to_all_v_op_910_95);
DECL_AIV_EMBED(hccl_aiv_broadcast_op_910_95);
DECL_AIV_EMBED(hccl_aiv_reduce_op_910_95);
DECL_AIV_EMBED(hccl_aiv_reduce_scatter_op_910_95);
DECL_AIV_EMBED(hccl_aiv_scatter_op_910_95);
DECL_AIV_EMBED(hccl_aiv_send_op_910_95);
DECL_AIV_EMBED(hccl_aiv_recv_op_910_95);
DECL_AIV_EMBED(hccl_aiv_batch_send_recv_op_910_95);
#if defined(CANN_CHIP_EXT) && (CANN_CHIP_EXT == ascend960)
DECL_AIV_EMBED(hccl_aiv_all_gather_op_960);
DECL_AIV_EMBED(hccl_aiv_all_reduce_op_960);
DECL_AIV_EMBED(hccl_aiv_all_to_all_op_960);
DECL_AIV_EMBED(hccl_aiv_all_to_all_v_op_960);
DECL_AIV_EMBED(hccl_aiv_broadcast_op_960);
DECL_AIV_EMBED(hccl_aiv_reduce_op_960);
DECL_AIV_EMBED(hccl_aiv_reduce_scatter_op_960);
DECL_AIV_EMBED(hccl_aiv_scatter_op_960);
DECL_AIV_EMBED(hccl_aiv_send_op_960);
DECL_AIV_EMBED(hccl_aiv_recv_op_960);
DECL_AIV_EMBED(hccl_aiv_batch_send_recv_op_960);
#endif
#undef DECL_AIV_EMBED
}

namespace {
struct AivEmbedSymbol {
    const char* binaryName;
    const char* start;
    const char* end;
};

#define EMBED_ENTRY(stem) {#stem ".o", _binary_##stem##_bin_start, _binary_##stem##_bin_end}
static const AivEmbedSymbol kAivEmbedTable[] = {
    EMBED_ENTRY(hccl_aiv_all_gather_op_910_95),
    EMBED_ENTRY(hccl_aiv_all_reduce_op_910_95),
    EMBED_ENTRY(hccl_aiv_all_to_all_op_910_95),
    EMBED_ENTRY(hccl_aiv_all_to_all_v_op_910_95),
    EMBED_ENTRY(hccl_aiv_broadcast_op_910_95),
    EMBED_ENTRY(hccl_aiv_reduce_op_910_95),
    EMBED_ENTRY(hccl_aiv_reduce_scatter_op_910_95),
    EMBED_ENTRY(hccl_aiv_scatter_op_910_95),
    EMBED_ENTRY(hccl_aiv_send_op_910_95),
    EMBED_ENTRY(hccl_aiv_recv_op_910_95),
    EMBED_ENTRY(hccl_aiv_batch_send_recv_op_910_95),
#if defined(CANN_CHIP_EXT) && (CANN_CHIP_EXT == ascend960)
    EMBED_ENTRY(hccl_aiv_all_gather_op_960),
    EMBED_ENTRY(hccl_aiv_all_reduce_op_960),
    EMBED_ENTRY(hccl_aiv_all_to_all_op_960),
    EMBED_ENTRY(hccl_aiv_all_to_all_v_op_960),
    EMBED_ENTRY(hccl_aiv_broadcast_op_960),
    EMBED_ENTRY(hccl_aiv_reduce_op_960),
    EMBED_ENTRY(hccl_aiv_reduce_scatter_op_960),
    EMBED_ENTRY(hccl_aiv_scatter_op_960),
    EMBED_ENTRY(hccl_aiv_send_op_960),
    EMBED_ENTRY(hccl_aiv_recv_op_960),
    EMBED_ENTRY(hccl_aiv_batch_send_recv_op_960),
#endif
};
#undef EMBED_ENTRY

static HcclResult LoadAivKernelFromEmbed(const std::string& aivBinaryName, aclrtBinHandle& binHandle)
{
    for (const auto& entry : kAivEmbedTable) {
        if (aivBinaryName != entry.binaryName) {
            continue;
        }
        size_t length = static_cast<size_t>(entry.end - entry.start);
        aclrtBinaryLoadOptions loadOptions = {0};
        aclrtBinaryLoadOption option;
        loadOptions.numOpt = 1;
        loadOptions.options = &option;
        option.type = ACL_RT_BINARY_LOAD_OPT_LAZY_LOAD;
        option.value.cpuKernelMode = 1;
        aclError aclRet = aclrtBinaryLoadFromData(entry.start, length, &loadOptions, &binHandle);
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR(
                "[LoadAivKernelFromEmbed]errNo[0x%016llx] load aiv binary[%s] "
                "from embedded data failed, length[%zu], ret[%d].",
                HCCL_ERROR_CODE(HCCL_E_RUNTIME), aivBinaryName.c_str(), length, aclRet);
            return HCCL_E_RUNTIME;
        }
        HCCL_INFO(
            "[LoadAivKernelFromEmbed]aiv binary[%s] loaded from embedded data, "
            "length[%zu].",
            aivBinaryName.c_str(), length);
        return HCCL_SUCCESS;
    }
    HCCL_ERROR("[LoadAivKernelFromEmbed]aiv binary[%s] not found in embed table.", aivBinaryName.c_str());
    return HCCL_E_NOT_FOUND;
}
} // namespace
#endif // HCCL_STATIC_MODE

namespace ops_hccl {
constexpr u32 SIG_MOVE_LEFT_BITS = 20;

constexpr u32 AIV_BUFFER_PING_PONG_FACTOR = 2;

constexpr u32 MAX_BIN_FILE_SIZE = 100 * 1024 * 1024; // 最大读取100m的bin file到string中

constexpr s32 RESET_TAIL_SYNC_TAG = 2;
constexpr u32 AIV_TASK_CONTEXT_SIZE = 50;
constexpr u32 AIV_TASK_QUEUE_LIMIT = 2048;
constexpr u32 AIV_FLAG_UB_ALIGN_SIZE = 32;
constexpr u32 AIV_FLAG_PRINT_SIZE = 4096;
constexpr u32 AIV_UDI_INFO_MAX_LENGTH = 256;

static mutex g_mut;
static condition_variable g_launchCv;
static u32 g_activeLaunchCount = 0;
static bool g_unregistering = false;

struct AivKernelEntry {
    aclrtBinHandle binHandle = nullptr;
    aclrtFuncHandle funcHandle = nullptr;
    std::string kernelName;

    AivKernelEntry() = default;
    AivKernelEntry(aclrtBinHandle binHandle, aclrtFuncHandle funcHandle, const std::string& kernelName)
        : binHandle(binHandle),
          funcHandle(funcHandle),
          kernelName(kernelName)
    {}
};

struct AivKernelLookupResult {
    s32 deviceId = 0;
    AivKernelEntry entry;
};

struct AivDeviceRegistry {
    bool initialized = false;
    std::unordered_map<std::string, aclrtBinHandle> binHandles;
    std::unordered_map<s8*, AivKernelEntry> kernels;
};

static std::unordered_map<s32, AivDeviceRegistry> g_aivRegistryByDevice;
struct TaskParamAiv {
    u64 taskId = 0;
    u64 streamId = 0;
    HcclCMDType cmdType = HcclCMDType::HCCL_CMD_INVALID;
    u32 tag = 0;
    u64 size = 0;
    u32 blockDim = 0;
    u32 rankSize = 0;
    s32 aivRdmaStep = 0;
    void* flagMem = nullptr;
    u32 rank = 0;
    bool isOpbase = false;
    HcclReduceOp reduceOp = HcclReduceOp::HCCL_REDUCE_RESERVED;
    HcclDataType dataType = HcclDataType::HCCL_DATA_TYPE_RESERVED;
    uint64_t beginTime = 0;
    std::string udi;
};

static mutex g_aivTaskMutex;
static std::unordered_map<u64, std::deque<TaskParamAiv>> g_aivTaskByStream;

thread_local HcclComm g_aivCurrentComm = nullptr;
thread_local std::string g_aivCurrentCommName;

static std::string GetAivUdiInfo(HcclComm hcclComm)
{
    if (hcclComm == nullptr) {
        return "";
    }
    int32_t hcommVersion = 0;
    if (GetHcommVersion(&hcommVersion) != HCCL_SUCCESS) {
        return "";
    }
    if (hcommVersion <= CANN_VERSION(9, 3, 0, 1)) {
        HCCL_INFO("[GetAivUdiInfo] HCOMM version[%d] does not support udi query.", hcommVersion);
        return "";
    }
    auto& hcommFunction = DlHcommFunction::GetInstance();
    if (!hcommFunction.dlHcclConfigGetInfo) {
        return "";
    }
    char udiBuf[AIV_UDI_INFO_MAX_LENGTH] = {0};
    HcclResult ret = hcommFunction.dlHcclConfigGetInfo(
        hcclComm, static_cast<HcclConfigType>(HCCL_CONFIG_TYPE_UDI), AIV_UDI_INFO_MAX_LENGTH, udiBuf);
    if (ret != HCCL_SUCCESS) {
        HCCL_DEBUG("[GetAivUdiInfo] HcclConfigGetInfo failed, ret[%d].", ret);
        return "";
    }
    return std::string(udiBuf);
}

static void RegisterAivExceptionCallback()
{
    if (aclrtExceptionInfoCallbackRegister != nullptr) {
        aclError aclRet = aclrtExceptionInfoCallbackRegister(ProcessAivExceptionCallBack);
        if (aclRet == ACL_SUCCESS) {
            HCCL_INFO("[AIV][RegisterAivExceptionCallback] aclrt register callback success.");
            return;
        }
        HCCL_WARNING(
            "[AIV][RegisterAivExceptionCallback] aclrt register callback failed, ret[%d], fallback to runtime.",
            aclRet);
    } else {
        HCCL_INFO("[AIV][RegisterAivExceptionCallback] aclrt interface not supported, fallback to runtime.");
    }

    // 兼容性处理，当 aclrtExceptionInfoCallbackRegister 函数不可用时，回退到 rtRegTaskFailCallbackByModule
    if (rtRegTaskFailCallbackByModule == nullptr) {
        HCCL_INFO("[AIV][RegisterAivExceptionCallback] runtime callback registration is not supported.");
        return;
    }
    rtError_t rtRet = rtRegTaskFailCallbackByModule("HCCL_OPS", ProcessAivExceptionCallBack);
    if (rtRet != RT_ERROR_NONE) {
        HCCL_WARNING("[AIV][RegisterAivExceptionCallback] register callback failed, ret[%d].", rtRet);
    } else {
        HCCL_INFO("[AIV][RegisterAivExceptionCallback] register callback success.");
    }
}

static HcclResult SaveAivDfxTaskInfo(const AivOpArgs& opArgs)
{
    u32 taskId = 0;
    u32 streamId = 0;
    // 兼容性处理：优先使用 aclrtGetThreadLastTaskIdAndStreamId 公开接口，旧版 CANN 不支持时
    // 回退到 rtGetTaskIdAndStreamID。两接口语义一致，均返回当前线程最后下发 task 的 taskId 与 streamId。
    if (aclrtGetThreadLastTaskIdAndStreamId != nullptr) {
        aclError aclRet = aclrtGetThreadLastTaskIdAndStreamId(&taskId, &streamId);
        CHK_PRT_RET(
            aclRet != ACL_SUCCESS,
            HCCL_ERROR("[AIV][SaveAivDfxTaskInfo] aclrtGetThreadLastTaskIdAndStreamId failed, ret[%d].", aclRet),
            HCCL_E_RUNTIME);
    } else if (rtGetTaskIdAndStreamID != nullptr) {
        rtError_t rtRet = rtGetTaskIdAndStreamID(&taskId, &streamId);
        CHK_PRT_RET(
            rtRet != RT_ERROR_NONE,
            HCCL_ERROR("[AIV][SaveAivDfxTaskInfo] rtGetTaskIdAndStreamID failed, ret[%d].", rtRet), HCCL_E_RUNTIME);
    } else {
        HCCL_ERROR("[AIV][SaveAivDfxTaskInfo] no available interface to get taskId and streamId.");
        return HCCL_E_RUNTIME;
    }

    TaskParamAiv taskInfo;
    taskInfo.taskId = taskId;
    taskInfo.streamId = streamId;
    taskInfo.cmdType = opArgs.cmdType;
    taskInfo.tag = opArgs.sliceId;
    taskInfo.size = (opArgs.totalDataCount != 0) ? opArgs.totalDataCount : opArgs.count;
    taskInfo.blockDim = opArgs.numBlocks;
    taskInfo.rankSize = opArgs.rankSize;
    taskInfo.aivRdmaStep = 0;
    taskInfo.flagMem = static_cast<void*>(
        opArgs.buffersIn == nullptr ? nullptr : static_cast<u8*>(opArgs.buffersIn) + AIV_FLAG_ADDR_OFFSET);
    taskInfo.rank = opArgs.rank;
    taskInfo.isOpbase = opArgs.isOpBase;
    taskInfo.reduceOp = opArgs.op;
    taskInfo.dataType = opArgs.dataType;
    taskInfo.beginTime = opArgs.beginTime;
    taskInfo.udi = GetAivUdiInfo(opArgs.hcclComm);

    HCCL_INFO("Begin to SaveAivDfxTaskInfo taskType[%d]", static_cast<int32_t>(opArgs.cmdType));
    std::lock_guard<mutex> lock(g_aivTaskMutex);
    auto& taskQueue = g_aivTaskByStream[streamId];
    taskQueue.push_back(taskInfo);
    if (taskQueue.size() > AIV_TASK_QUEUE_LIMIT) {
        taskQueue.pop_front();
    }
    return HCCL_SUCCESS;
}

static bool FindAivTask(u32 streamId, u32 taskId, TaskParamAiv& taskInfo, std::deque<TaskParamAiv>& taskQueue)
{
    std::lock_guard<mutex> lock(g_aivTaskMutex);
    auto streamIt = g_aivTaskByStream.find(streamId);
    if (streamIt == g_aivTaskByStream.end()) {
        return false;
    }
    auto taskIt = std::find_if(streamIt->second.begin(), streamIt->second.end(), [taskId](const TaskParamAiv& task) {
        return task.taskId == taskId;
    });
    if (taskIt == streamIt->second.end()) {
        return false;
    }
    taskInfo = *taskIt;
    taskQueue.assign(streamIt->second.begin(), std::next(taskIt));
    return true;
}

static std::string SerializeAivFlag(const TaskParamAiv& taskInfo)
{
    if (taskInfo.flagMem == nullptr) {
        return "flagMem is nullptr";
    }
    std::vector<s32> flagMem(AIV_FLAG_PRINT_SIZE / sizeof(s32));
    HcclResult ret = haclrtMemcpy(
        flagMem.data(), AIV_FLAG_PRINT_SIZE, taskInfo.flagMem, AIV_FLAG_PRINT_SIZE, ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != HCCL_SUCCESS) {
        return "copy flagMem failed";
    }

    std::stringstream ss;
    const u32 alignStep = AIV_FLAG_UB_ALIGN_SIZE / sizeof(s32);
    for (u32 i = 0; i < flagMem.size(); i += alignStep) {
        ss << flagMem[i] << " ";
    }
    return ss.str();
}

void ProcessAivExceptionCallBack(aclrtExceptionInfo* exceptionInfo)
{
    if (exceptionInfo == nullptr) {
        HCCL_ERROR("[TaskExceptionHandler][AIV] exceptionInfo is nullptr.");
        return;
    }

    const u32 taskId = aclrtGetTaskIdFromExceptionInfo(exceptionInfo);
    const u32 streamId = aclrtGetStreamIdFromExceptionInfo(exceptionInfo);
    const u32 deviceId = aclrtGetDeviceIdFromExceptionInfo(exceptionInfo);
    const u32 errorCode = aclrtGetErrorCodeFromExceptionInfo(exceptionInfo);

    TaskParamAiv taskInfo;
    std::deque<TaskParamAiv> taskQueue;
    if (!FindAivTask(streamId, taskId, taskInfo, taskQueue)) {
        HCCL_RUN_INFO("[TaskExceptionHandler][AIV] task not found, streamId[%u], taskId[%u].", streamId, taskId);
        return;
    }

    const bool isTimeout = errorCode == ACL_ERROR_RT_VECTOR_CORE_TIMEOUT;
    const char* logKeywordL2 = isTimeout ? "Timeout" : "RunFailed";
    if (isTimeout) {
        std::stringstream baseSs;
        baseSs << "deviceId[" << deviceId << "], streamId[" << streamId << "], TaskId[" << taskId << "]";
        std::string baseInformation = baseSs.str();

        std::stringstream taskSs;
        taskSs << "cmdType[" << static_cast<u32>(taskInfo.cmdType) << "], tag[" << taskInfo.tag << "], rank["
               << taskInfo.rank << "], hcclUdi[" << taskInfo.udi << "], rankSize[" << taskInfo.rankSize
               << "], dataCount[" << taskInfo.size << "], blockDim[" << taskInfo.blockDim << "], dataType["
               << GetDataTypeEnumStr(taskInfo.dataType) << "], beginTime[" << taskInfo.beginTime << "], flagMem["
               << taskInfo.flagMem << "]";
        std::string taskInformation = taskSs.str();

        RPT_INPUT_ERR(
            true, "EI0002",
            std::vector<std::string>({"remote_rankid", "base_information", "task_information", "group_rank_content"}),
            std::vector<std::string>({"FFFFFFFF", baseInformation.c_str(), taskInformation.c_str(), "none"}));
    }

    HCCL_ERROR(
        "[TaskExecStage][%s][AIV]Task run failed, errorCode[%u], para information is deviceId[%u], streamId[%u], "
        "TaskId[%u], cmdType[%u], tag[%u], rank[%u], hcclUdi[%s], rankSize[%u], dataCount[%llu], blockDim[%u], "
        "dataType:[%s], beginTime:[%llu], flagMem[%p]",
        logKeywordL2, errorCode, deviceId, streamId, taskId, taskInfo.cmdType, taskInfo.tag, taskInfo.rank,
        taskInfo.udi.c_str(), taskInfo.rankSize, taskInfo.size, taskInfo.blockDim,
        GetDataTypeEnumStr(taskInfo.dataType).c_str(), taskInfo.beginTime, taskInfo.flagMem);

    HCCL_ERROR(
        "[TaskExecStage][%s][AIV]Task run failed, para information is deviceId[%u], streamId[%u], "
        "TaskId[%u]. flag: %s",
        logKeywordL2, deviceId, streamId, taskId, SerializeAivFlag(taskInfo).c_str());

    HCCL_ERROR(
        "[TaskExecStage][%s][AIV]Task run failed, para information is deviceId[%u], streamId[%u], "
        "TaskId[%u]. task info before failed task is:",
        logKeywordL2, deviceId, streamId, taskId);

    u32 printed = 0;
    for (auto it = taskQueue.rbegin(); it != taskQueue.rend() && printed < AIV_TASK_CONTEXT_SIZE; ++it) {
        if (it->taskId == taskInfo.taskId) {
            continue;
        }
        HCCL_ERROR(
            "[TaskExecStage][%s][AIV] previous TaskId[%llu], streamId[%llu], cmdType[%u], "
            "tag[%u], rank[%u], rankSize[%u], dataCount[%llu], blockDim[%u], dataType:[%s], beginTime:[%llu], "
            "flagMem[%p]",
            logKeywordL2, it->taskId, it->streamId, it->cmdType, it->tag, it->rank, it->rankSize, it->size,
            it->blockDim, GetDataTypeEnumStr(it->dataType).c_str(), it->beginTime, it->flagMem);
        ++printed;
    }
}

class AivLaunchGuard {
public:
    HcclResult Acquire()
    {
        unique_lock<mutex> lock(g_mut);
        if (g_unregistering) {
            return HCCL_E_RUNTIME;
        }
        ++g_activeLaunchCount;
        active_ = true;
        return HCCL_SUCCESS;
    }

    ~AivLaunchGuard()
    {
        if (!active_) {
            return;
        }
        unique_lock<mutex> lock(g_mut);
        if (g_activeLaunchCount > 0) {
            --g_activeLaunchCount;
        }
        lock.unlock();
        g_launchCv.notify_all();
    }

private:
    bool active_ = false;
};

thread_local std::shared_ptr<InsQueue> g_recordingQueue = nullptr;
thread_local bool g_recordOnlyMode = false;
thread_local u64 g_baseInputAddr = 0;
thread_local u64 g_baseOutputAddr = 0;
thread_local bool g_recordingUncacheable = false;
static HcclResult GetMinAndMaxNpuSchedTimeOut(u64& minNpuSchedTimeout, u64& maxNpuSchedTimeout)
{
    uint64_t interval = 0;
    aclError aclRet = aclrtGetOpTimeOutInterval(&interval);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_WARNING("[GetMinAndMaxNpuSchedTimeOut] get timeout interval failed, ret[%d].", aclRet), HCCL_E_RUNTIME);

    constexpr u64 MAX_INTERVAL = 254;
    minNpuSchedTimeout = interval;
    maxNpuSchedTimeout = MAX_INTERVAL * interval;
    return HCCL_SUCCESS;
}

static u32 GetAivTimeout()
{
    constexpr u32 AIV_TIMEOUT_DEFAULT = 1091;
    constexpr u32 AIV_TIMEOUT_DEFAULT_US = AIV_TIMEOUT_DEFAULT * TIME_S_TO_US;

    u32 timeoutUs = AIV_TIMEOUT_DEFAULT_US;
    double execTimeOut = AIV_TIMEOUT_DEFAULT;
    if (GetExternalInputExecTimeout(execTimeOut)) {
        double execTimeOutUs = execTimeOut * TIME_S_TO_US;
        if (execTimeOutUs > static_cast<double>(std::numeric_limits<u32>::max())) {
            HCCL_WARNING("[GetAivTimeout]Get input timeout[%.2f] us is out of valid range.", execTimeOutUs);
            timeoutUs = AIV_TIMEOUT_DEFAULT_US;
        } else if (execTimeOutUs <= 0.0) {
            timeoutUs = AIV_TIMEOUT_DEFAULT_US;
        } else {
            timeoutUs = static_cast<u32>(execTimeOutUs);
        }
    }

    u64 minNpuSchedTimeout = 0;
    u64 maxNpuSchedTimeout = 0;
    if (GetMinAndMaxNpuSchedTimeOut(minNpuSchedTimeout, maxNpuSchedTimeout) != HCCL_SUCCESS) {
        HCCL_WARNING("[GetAivTimeout] get npu sched timeout range failed, use default[%u]us.", AIV_TIMEOUT_DEFAULT_US);
        return AIV_TIMEOUT_DEFAULT_US;
    }
    u32 finalTimeout = (timeoutUs < minNpuSchedTimeout) ? minNpuSchedTimeout :
                       (timeoutUs > maxNpuSchedTimeout) ? maxNpuSchedTimeout :
                                                          timeoutUs;
    HCCL_INFO(
        "[GetAivTimeout]timeout[%u]us, execTimeOut[%.2f]s, minNpuSchedTimeout[%u]us, maxNpuSchedTimeout[%u]us.",
        finalTimeout, execTimeOut, minNpuSchedTimeout, maxNpuSchedTimeout);

    return finalTimeout;
}

using AivKernelArgs = struct AivKernelArgsDef {
    const void* buffersIn; // 注册的CCLIN地址，所有卡可访问
    u64 input;
    u64 output;
    u32 rank;
    u32 sendRecvRemoteRank;
    u32 rankSize;
    u64 len;
    u32 dataType;
    u32 reduceOp;
    u32 root;
    u32 tag; // 第几次调用，定时重置成1
    u64 inputSliceStride;
    u64 outputSliceStride;
    u64 repeatNum;
    u64 inputRepeatStride;
    u64 outputRepeatStride;
    u32 numBlocks;
    bool isOpBase;
    // 跨层同义：OpParam counter*Addr（AICPU）、CCU stuck*Addr
    const void* headCountMem;
    const void* tailCountMem;
    const void* addOneMem;
    u32 counterMemSize;
    alignas(sizeof(u32)) bool isEnableCounter;
    alignas(sizeof(u32)) bool isWrite;
    u32 subCommRankLevel = 0;
    u32 level0ChannelNumPerRank = 0;

    AivKernelArgsDef(
        const void* buffIn, u64 input, u64 output, u32 rank, u32 sendRecvRemoteRank, u32 rankSize, u64 len,
        u32 dataType, u32 reduceOp, u32 root, u32 tag, u64 inputSliceStride, u64 outputSliceStride, u64 repeatNum,
        u64 inputRepeatStride, u64 outputRepeatStride, u32 numBlocks, bool isOpBase = true,
        const void* headCountMem = nullptr, const void* tailCountMem = nullptr, const void* addOneMem = nullptr,
        u32 counterMemSize = 0, bool isEnableCounter = false, bool isWrite = false, u32 subCommRankLevel = 0,
        u32 level0ChannelNumPerRank = 0)
        : buffersIn(buffIn),
          input(input),
          output(output),
          rank(rank),
          sendRecvRemoteRank(sendRecvRemoteRank),
          rankSize(rankSize),
          len(len),
          dataType(dataType),
          reduceOp(reduceOp),
          root(root),
          tag(tag),
          inputSliceStride(inputSliceStride),
          outputSliceStride(outputSliceStride),
          repeatNum(repeatNum),
          inputRepeatStride(inputRepeatStride),
          outputRepeatStride(outputRepeatStride),
          numBlocks(numBlocks),
          isOpBase(isOpBase),
          headCountMem(headCountMem),
          tailCountMem(tailCountMem),
          addOneMem(addOneMem),
          counterMemSize(counterMemSize),
          isEnableCounter(isEnableCounter),
          isWrite(isWrite),
          subCommRankLevel(subCommRankLevel),
          level0ChannelNumPerRank(level0ChannelNumPerRank)
    {}
};

// bool 字段按 4 字节对齐，对应设备侧对 KERNEL_ARGS_DEF 标量参数的打包 ABI；assert 只兜住 host 侧布局，
// host 与 device 二进制必须出自同一次构建。
static_assert(
    offsetof(AivKernelArgs, isWrite) == offsetof(AivKernelArgs, isEnableCounter) + sizeof(u32),
    "AivKernelArgs bool fields must keep 4-byte alignment to match device kernel arg packing");
static_assert(
    std::is_same<decltype(AivKernelArgs::isEnableCounter), bool>::value,
    "host AivKernelArgs::isEnableCounter must be bool to match device layout");
// 尾部 URMA 子通信域字段与 device 侧 SkArgsStruct（aiv_communication_base_v2.h）绝对偏移对齐：
// __global__ 平铺解包与超核 __sk__ 槽位解包共用同一份 launch blob，错位即读错字段
static_assert(
    offsetof(AivKernelArgs, subCommRankLevel) == 148,
    "AivKernelArgs::subCommRankLevel offset must be 148 to match device SkArgsStruct layout");
static_assert(
    offsetof(AivKernelArgs, level0ChannelNumPerRank) == 152,
    "AivKernelArgs::level0ChannelNumPerRank offset must be 152 to match device SkArgsStruct layout");

template <typename ExtraArgsT>
struct AivExtraKernelArgsDef {
    const void* buffersIn; // 注册的CCLIN地址，所有卡可访问
    u64 input;
    u64 output;
    u32 rank;
    u32 sendRecvRemoteRank;
    u32 rankSize;
    u64 len;
    u32 dataType;
    u32 reduceOp;
    u32 root;
    u32 tag; // 第几次调用，定时重置成1
    u64 inputSliceStride;
    u64 outputSliceStride;
    u64 repeatNum;
    u64 inputRepeatStride;
    u64 outputRepeatStride;
    u32 numBlocks;
    bool isOpBase;
    // 跨层同义：OpParam counter*Addr（AICPU）、CCU stuck*Addr
    const void* headCountMem;
    const void* tailCountMem;
    const void* addOneMem;
    u32 counterMemSize;
    alignas(sizeof(u32)) bool isEnableCounter;
    alignas(sizeof(u32)) bool isWrite;
    u32 subCommRankLevel = 0;
    u32 level0ChannelNumPerRank = 0;
    ExtraArgsT extraArgs;

    AivExtraKernelArgsDef(
        const void* buffIn, u64 input, u64 output, u32 rank, u32 sendRecvRemoteRank, u32 rankSize, u64 len,
        u32 dataType, u32 reduceOp, u32 root, u32 tag, u64 inputSliceStride, u64 outputSliceStride, u64 repeatNum,
        u64 inputRepeatStride, u64 outputRepeatStride, u32 numBlocks, bool isOpBase = true,
        const void* headCountMem = nullptr, const void* tailCountMem = nullptr, const void* addOneMem = nullptr,
        u32 counterMemSize = 0, bool isEnableCounter = false, bool isWrite = false, u32 subCommRankLevel = 0,
        u32 level0ChannelNumPerRank = 0, const ExtraArgsT* extraArgsPtr = nullptr)
        : buffersIn(buffIn),
          input(input),
          output(output),
          rank(rank),
          sendRecvRemoteRank(sendRecvRemoteRank),
          rankSize(rankSize),
          len(len),
          dataType(dataType),
          reduceOp(reduceOp),
          root(root),
          tag(tag),
          inputSliceStride(inputSliceStride),
          outputSliceStride(outputSliceStride),
          repeatNum(repeatNum),
          inputRepeatStride(inputRepeatStride),
          outputRepeatStride(outputRepeatStride),
          numBlocks(numBlocks),
          isOpBase(isOpBase),
          headCountMem(headCountMem),
          tailCountMem(tailCountMem),
          addOneMem(addOneMem),
          counterMemSize(counterMemSize),
          isEnableCounter(isEnableCounter),
          isWrite(isWrite),
          subCommRankLevel(subCommRankLevel),
          level0ChannelNumPerRank(level0ChannelNumPerRank)
    {
        if (extraArgsPtr != nullptr) {
            extraArgs = *extraArgsPtr;
        }
    }
};

using AivExtraKernelArgs = AivExtraKernelArgsDef<ExtraArgs>;
using AivExtraKernelArgsLarge = AivExtraKernelArgsDef<ExtraArgsLarge>;

// AllToAllV混合传参launch包: 公共标量段与KERNEL_ARGS_DEF逐字段一致, 尾部以表指针替代内嵌数组
// (不走Def模板: 其ctor会值拷整表, 与单指针签名不符)。表布局见AivArgsSlot处注释。
struct AivExtraKernelArgsLargeByPtr {
    const void* buffersIn; // 注册的CCLIN地址，所有卡可访问
    u64 input;
    u64 output;
    u32 rank;
    u32 sendRecvRemoteRank;
    u32 rankSize;
    u64 len;
    u32 dataType;
    u32 reduceOp;
    u32 root;
    u32 tag; // 第几次调用，定时重置成1
    u64 inputSliceStride;
    u64 outputSliceStride;
    u64 repeatNum;
    u64 inputRepeatStride;
    u64 outputRepeatStride;
    u32 numBlocks;
    bool isOpBase;
    // 跨层同义：OpParam counter*Addr（AICPU）、CCU stuck*Addr
    const void* headCountMem;
    const void* tailCountMem;
    const void* addOneMem;
    u32 counterMemSize;
    alignas(sizeof(u32)) bool isEnableCounter;
    alignas(sizeof(u32)) bool isWrite;
    u32 subCommRankLevel;
    u32 level0ChannelNumPerRank;
    const void* tablesAddr; // devBuf 槽视图：[sendCounts][sendDispls][recvCounts][recvDispls] 四段连续
};
// 标量段与AivExtraKernelArgsLarge逐字段同构（尾字段偏移一致），防两包漂移
static_assert(
    offsetof(AivExtraKernelArgsLargeByPtr, tablesAddr) == offsetof(AivExtraKernelArgsLarge, extraArgs),
    "AivExtraKernelArgsLargeByPtr scalar section must match AivExtraKernelArgsLarge layout");

// BatchSendRecv 专用 kernel 入参：在公共入参尾部追加一次性下发的任务描述
using AivBsrKernelArgs = struct AivBsrKernelArgsDef {
    const void* buffersIn; // 注册的CCLIN地址，所有卡可访问
    u64 input;
    u64 output;
    u32 rank;
    u32 sendRecvRemoteRank;
    u32 rankSize;
    u64 len;
    u32 dataType;
    u32 reduceOp;
    u32 root;
    // 本算子承载 tag 值（= AIV_BSR_TAG_BASE + 1 + 轮次，值域 [1025, 0x7FFF]，刻意避开其它 AIV 算子的
    // [1,1000]），kernel 直接拿它当 tag，不读通信域共享计数器。仅 BSR 使用，与上面各字段的"定时重置"无关。
    u32 tag;
    u64 inputSliceStride;
    u64 outputSliceStride;
    u64 repeatNum;
    u64 inputRepeatStride;
    u64 outputRepeatStride;
    u32 numBlocks;
    bool isOpBase;
    // 跨层同义：OpParam counter*Addr（AICPU）、CCU stuck*Addr
    const void* headCountMem;
    const void* tailCountMem;
    const void* addOneMem;
    u32 counterMemSize;
    alignas(sizeof(u32)) bool isEnableCounter;
    // 设备侧每个 bool 形参占 4 字节参数槽；缺 isWrite 会让 extraArgsBsr 前移 8 字节，
    // kernel 从固定槽位读到的就是 flagBlock，并被当成 itemNum 使用。
    alignas(sizeof(u32)) bool isWrite;
    // 与 KERNEL_ARGS_DEF 尾部保持同步：subCommRankLevel/level0ChannelNumPerRank 参数槽。
    // BSR kernel 不消费这两个值，仅占位对齐设备侧参数 ABI。
    u32 subCommRankLevel = 0;
    u32 level0ChannelNumPerRank = 0;
    ExtraArgsBsr extraArgsBsr;

    AivBsrKernelArgsDef(
        const void* buffIn, u64 input, u64 output, u32 rank, u32 sendRecvRemoteRank, u32 rankSize, u64 len,
        u32 dataType, u32 reduceOp, u32 root, u32 tag, u64 inputSliceStride, u64 outputSliceStride, u64 repeatNum,
        u64 inputRepeatStride, u64 outputRepeatStride, u32 numBlocks, bool isOpBase = true,
        const void* headCountMem = nullptr, const void* tailCountMem = nullptr, const void* addOneMem = nullptr,
        u32 counterMemSize = 0, bool isEnableCounter = false, const ExtraArgsBsr* extraArgsBsrPtr = nullptr,
        bool isWrite = false, u32 subCommRankLevel = 0, u32 level0ChannelNumPerRank = 0)
        : buffersIn(buffIn),
          input(input),
          output(output),
          rank(rank),
          sendRecvRemoteRank(sendRecvRemoteRank),
          rankSize(rankSize),
          len(len),
          dataType(dataType),
          reduceOp(reduceOp),
          root(root),
          tag(tag),
          inputSliceStride(inputSliceStride),
          outputSliceStride(outputSliceStride),
          repeatNum(repeatNum),
          inputRepeatStride(inputRepeatStride),
          outputRepeatStride(outputRepeatStride),
          numBlocks(numBlocks),
          isOpBase(isOpBase),
          headCountMem(headCountMem),
          tailCountMem(tailCountMem),
          addOneMem(addOneMem),
          counterMemSize(counterMemSize),
          isEnableCounter(isEnableCounter),
          isWrite(isWrite),
          subCommRankLevel(subCommRankLevel),
          level0ChannelNumPerRank(level0ChannelNumPerRank)
    {
        if (extraArgsBsrPtr != nullptr) {
            extraArgsBsr = *extraArgsBsrPtr;
        }
    }
};

// 与 AivKernelArgs 相同：bool 字段 4 字节对齐对应设备侧参数打包 ABI，
// assert 仅兜底 host 侧布局，host 与 device 二进制必须出自同一次构建。
static_assert(
    offsetof(AivExtraKernelArgs, isWrite) == offsetof(AivExtraKernelArgs, isEnableCounter) + sizeof(u32),
    "AivExtraKernelArgs bool fields must keep 4-byte alignment to match device kernel arg packing");

// extraArgsBsr 必须落在设备侧打包的 160 字节处（isWrite 占 144 的 4 字节槽，
// subCommRankLevel/level0ChannelNumPerRank 各占 148/152 的 4 字节槽，
// ExtraArgsBsr 再按 8 字节对齐）。这里钉死绝对值：设备侧 KERNEL_ARGS_DEF 增删字段时立刻编译失败，强制 host/device
// 两侧同步。
static_assert(
    offsetof(AivBsrKernelArgs, extraArgsBsr) == 160,
    "AivBsrKernelArgs extraArgsBsr offset must be 160 to match device kernel arg packing");

// 上面那条只钉住总长度，钉不住中间字段错位（字段互换时 8 字节对齐仍能凑回 160）。这里按绝对偏移把两个 bool
// 的落点钉死。不能写成 "headCountMem == isOpBase + sizeof(u32)"：headCountMem 是指针，8 字节对齐必然落在 112，
// bool 占 1 字节（后续补 3 字节 padding）还是占 4 字节参数槽都成立，因此该写法对槽宽不一致不敏感。
static_assert(
    offsetof(AivBsrKernelArgs, isOpBase) == 108, "AivBsrKernelArgs isOpBase must sit at 108, right after numBlocks");
static_assert(
    offsetof(AivBsrKernelArgs, isEnableCounter) == 140 && offsetof(AivBsrKernelArgs, isWrite) == 144,
    "AivBsrKernelArgs isEnableCounter/isWrite must occupy the 4-byte device arg slots at 140/144");
static_assert(
    offsetof(AivBsrKernelArgs, subCommRankLevel) == 148 && offsetof(AivBsrKernelArgs, level0ChannelNumPerRank) == 152,
    "AivBsrKernelArgs subCommRankLevel/level0ChannelNumPerRank must occupy the 4-byte device arg slots at 148/152");

HcclResult GetAivOpBinaryPath(const std::string& aivBinaryName, std::string& binaryPath)
{
    // 获取二进制文件路径
    std::string libPath;
    char* getPath = getenv("ASCEND_HOME_PATH");
    if (getPath != nullptr) {
        libPath = getPath;
    } else {
        libPath = "/usr/local/Ascend/cann";
        HCCL_WARNING("[GetAivOpBinaryPath]ENV:ASCEND_HOME_PATH is not set");
    }
    binaryPath = libPath + "/lib64";

    // 拼接应该加载的文件
    binaryPath += "/" + aivBinaryName;
    HCCL_INFO("[GetAivOpBinaryPath]op binary file path[%s]", binaryPath.c_str());
    return HCCL_SUCCESS;
}

s8* GetFuncKey(HcclCMDType cmdType, HcclDataType dataType, KernelArgsType argsType = KernelArgsType::ARGS_TYPE_SERVER)
{
    return reinterpret_cast<s8*>(
        (((static_cast<u64>(cmdType) << SIG_MOVE_LEFT_BITS) + static_cast<u64>(dataType)) << SIG_MOVE_LEFT_BITS)
        + static_cast<u64>(argsType));
}

static HcclResult GetCurrentDeviceId(s32& deviceId)
{
    ACLCHECK(aclrtGetDevice(&deviceId));
    return HCCL_SUCCESS;
}

static HcclResult RegisterBinaryKernel(
    AivDeviceRegistry& registry, const char* funcName, const aclrtBinHandle binHandle, const s8* funcKey)
{
    if (funcKey == nullptr) {
        return HCCL_E_PARA;
    }

    aclrtFuncHandle funcHandle;
    aclError aclRet = aclrtBinaryGetFunction(binHandle, funcName, &funcHandle);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR("[RegisterBinaryKernel]errNo[0x%016llx] get function from binary error.", aclRet), HCCL_E_NOT_FOUND);

    registry.kernels[const_cast<s8*>(funcKey)] = AivKernelEntry(binHandle, funcHandle, std::string(funcName));

    return HCCL_SUCCESS;
}

static HcclResult GetKernelEntry(AivKernelLookupResult& lookupResult, const s8* funcKey)
{
    if (funcKey == nullptr) {
        return HCCL_E_PARA;
    }

    s32 deviceId = 0;
    CHK_RET(GetCurrentDeviceId(deviceId));
    lock_guard<mutex> guard(g_mut);
    auto registryIt = g_aivRegistryByDevice.find(deviceId);
    if (registryIt == g_aivRegistryByDevice.end() || !registryIt->second.initialized) {
        return HCCL_E_PARA;
    }

    auto kernelIt = registryIt->second.kernels.find(const_cast<s8*>(funcKey));
    if (kernelIt == registryIt->second.kernels.end()) {
        return HCCL_E_PARA;
    }
    lookupResult.deviceId = deviceId;
    lookupResult.entry = kernelIt->second;
    return HCCL_SUCCESS;
}

static HcclResult UpdateKernelFunc(s32 deviceId, const s8* funcKey, const aclrtFuncHandle funcHandle)
{
    if (funcKey == nullptr) {
        return HCCL_E_PARA;
    }

    lock_guard<mutex> guard(g_mut);
    auto registryIt = g_aivRegistryByDevice.find(deviceId);
    if (registryIt == g_aivRegistryByDevice.end()) {
        return HCCL_E_PARA;
    }

    auto kernelIt = registryIt->second.kernels.find(const_cast<s8*>(funcKey));
    if (kernelIt == registryIt->second.kernels.end()) {
        return HCCL_E_PARA;
    }
    kernelIt->second.funcHandle = funcHandle;
    return HCCL_SUCCESS;
}

static HcclResult ClearDeviceRegistry(AivDeviceRegistry& registry)
{
    HcclResult result = HCCL_SUCCESS;
    for (auto binIt = registry.binHandles.begin(); binIt != registry.binHandles.end();) {
        aclError aclRet = aclrtBinaryUnLoad(binIt->second);
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR("[ClearDeviceRegistry] unload aiv binary[%s] failed, ret[%d].", binIt->first.c_str(), aclRet);
            result = HCCL_E_RUNTIME;
            ++binIt;
            continue;
        }
        binIt = registry.binHandles.erase(binIt);
    }
    if (result == HCCL_SUCCESS) {
        registry.kernels.clear();
        registry.initialized = false;
    }
    return result;
}

// Kernel注册入口，每个device只需要初始化一次
HcclResult RegisterKernel()
{
    s32 deviceId = 0;
    CHK_RET(GetCurrentDeviceId(deviceId));

    lock_guard<mutex> guard(g_mut);
    if (g_unregistering) {
        HCCL_ERROR("[AIV][RegisterKernel] aiv kernel is unregistering.");
        return HCCL_E_RUNTIME;
    }
    AivDeviceRegistry& registry = g_aivRegistryByDevice[deviceId];
    if (registry.initialized) {
        return HCCL_SUCCESS;
    }

    HcclDevType deviceType = HcclDevType::DEV_TYPE_COUNT;
    CHK_RET(HcclGetDeviceType(deviceType));

    for (const auto& item : GetAivKernelInfoMap(deviceType)) {
        const HcclCMDType cmdType = item.first;
        const std::string& aivBinaryName = item.second.first;
        const std::vector<AivKernelInfo>& aivKernelInfoList = item.second.second;

        HcclResult ret;
        aclrtBinHandle binHandle = nullptr;
        auto binHandleIt = registry.binHandles.find(aivBinaryName);
        if (binHandleIt != registry.binHandles.end()) {
            binHandle = binHandleIt->second;
        } else {
#ifdef HCCL_STATIC_MODE
            ret = LoadAivKernelFromEmbed(aivBinaryName, binHandle);
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR("[AIV][RegisterKernel] load aiv kernel from embedded data failed");
                ClearDeviceRegistry(registry);
                return HCCL_E_RUNTIME;
            }
#else
            string binFilePath;
            ret = GetAivOpBinaryPath(aivBinaryName, binFilePath);
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR("[AIV][RegisterKernel] get aiv op binary path failed");
                ClearDeviceRegistry(registry);
                return HCCL_E_RUNTIME;
            }
            ret = LoadBinaryFromFile(binFilePath.c_str(), ACL_RT_BINARY_LOAD_OPT_LAZY_LOAD, 1, binHandle);
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR("[AIV][RegisterKernel] read aiv kernel bin file failed");
                ClearDeviceRegistry(registry);
                return HCCL_E_RUNTIME;
            }
#endif
            registry.binHandles[aivBinaryName] = binHandle;
        }

        for (auto& aivKernelInfo : aivKernelInfoList) {
            ret = RegisterBinaryKernel(
                registry, aivKernelInfo.kernelName, binHandle,
                GetFuncKey(cmdType, aivKernelInfo.dataType, aivKernelInfo.argsType));
            if (ret != HCCL_SUCCESS) {
                HCCL_ERROR(
                    "[AIV][RegisterKernel] register binary kernel for kernelName[%s] cmdType[%d] "
                    "dataType[%s] argsType[%d] failed",
                    aivKernelInfo.kernelName, cmdType, GetDataTypeEnumStr(aivKernelInfo.dataType).c_str(),
                    aivKernelInfo.argsType);
                ClearDeviceRegistry(registry);
                return HCCL_E_RUNTIME;
            }
        }
    }

    registry.initialized = true;

    RegisterAivExceptionCallback();

    if (GetExternalInputTaskExceptionEnable()) {
        // taskId/streamId 获取接口的可观测性：weak 符号在加载时绑定后整个生命周期不变，
        // 每 device 打印一次，便于线上 DFX 排障判别实际走 acl 新接口还是 rt 回退接口。
        HCCL_INFO(
            "[AIV][RegisterKernel] task exception dfx enabled, use aclrt interface: %d.",
            aclrtGetThreadLastTaskIdAndStreamId != nullptr);
    }

    return HCCL_SUCCESS;
}

HcclResult UnRegisterAivKernel()
{
    unique_lock<mutex> lock(g_mut);
    g_unregistering = true;
    g_launchCv.wait(lock, []() {
        return g_activeLaunchCount == 0;
    });
    HcclResult result = HCCL_SUCCESS;
    s32 currentDeviceId = 0;
    bool needRestoreDevice = (aclrtGetDevice(&currentDeviceId) == ACL_SUCCESS);
    for (auto registryIt = g_aivRegistryByDevice.begin(); registryIt != g_aivRegistryByDevice.end();) {
        aclError aclRet = aclrtSetDevice(registryIt->first);
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR("[UnRegisterAivKernel] set device[%d] failed, ret[%d].", registryIt->first, aclRet);
            result = HCCL_E_RUNTIME;
            ++registryIt;
            continue;
        }

        HcclResult clearRet = ClearDeviceRegistry(registryIt->second);
        if (clearRet != HCCL_SUCCESS) {
            result = clearRet;
        }
        if (clearRet == HCCL_SUCCESS) {
            registryIt = g_aivRegistryByDevice.erase(registryIt);
        } else {
            ++registryIt;
        }
    }
    if (needRestoreDevice) {
        aclError aclRet = aclrtSetDevice(currentDeviceId);
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR("[UnRegisterAivKernel] restore device[%d] failed, ret[%d].", currentDeviceId, aclRet);
            result = HCCL_E_RUNTIME;
        }
    }
    g_unregistering = false;
    lock.unlock();
    g_launchCv.notify_all();

    return result;
}

// cache工具接口
// Engine contexts are raw storage: keep the mutex outside AivCacheIndexCtx.
// Serialize publication, eviction and replay as well as index updates.
static std::mutex g_aivCacheMutex;

std::mutex& GetAivCacheMutex() { return g_aivCacheMutex; }

void HashAppend(u64& hash, const void* data, size_t size)
{
    const u8* bytes = static_cast<const u8*>(data);
    for (size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= FNV_PRIME;
    }
}

void HashAppendString(u64& hash, const std::string& value)
{
    HashAppend(hash, value.data(), value.size());
    const char separator = '\0';
    HashAppend(hash, &separator, sizeof(separator));
}

template <typename T>
void HashAppendValue(u64& hash, const T& value)
{
    HashAppend(hash, &value, sizeof(T));
}

u64 CalcAivCacheKeyHash(const AivOpCacheArgs& cacheKey)
{
    u64 hash = FNV_OFFSET_BASIS;
    HashAppendValue(hash, cacheKey.count);
    HashAppendValue(hash, cacheKey.dataType);
    HashAppendValue(hash, cacheKey.opType);
    HashAppendValue(hash, cacheKey.reduceOp);
    HashAppendValue(hash, cacheKey.root);
    HashAppendValue(hash, cacheKey.numBlocksLimit);
    HCCL_INFO("[%s] hashKey[%llu]", __func__, hash);
    return hash;
}

HcclResult BuildAivCacheCtxTag(u64 keyHash, std::string& ctxTag)
{
    char tag[AIV_CACHE_CTX_TAG_MAX_LENGTH] = {};
    int ret = snprintf_s(tag, sizeof(tag), sizeof(tag) - 1, "AivCache_%016llx", keyHash);
    CHK_PRT_RET(ret <= 0, HCCL_ERROR("[%s] failed to fill aiv cache ctx tag", __func__), HCCL_E_INTERNAL);
    ctxTag = tag;
    return HCCL_SUCCESS;
}

HcclResult GetOrCreateAivCacheIndexCtx(HcclComm comm, AivCacheIndexCtx** indexCtx)
{
    const std::lock_guard<std::mutex> lock(g_aivCacheMutex);
    CHK_PTR_NULL(indexCtx);
    void* ctx = nullptr;
    uint64_t ctxSize = 0;
    HcclResult ret = HcclEngineCtxGet(comm, AIV_CACHE_INDEX_CTX_TAG, CommEngine::COMM_ENGINE_CPU_TS, &ctx, &ctxSize);
    if (ret == HCCL_E_NOT_FOUND || ret == HCCL_E_PARA) {
        HCCL_INFO("[%s] aiv cache indexCtx not created", __func__);
        CHK_RET(HcclEngineCtxCreate(
            comm, AIV_CACHE_INDEX_CTX_TAG, CommEngine::COMM_ENGINE_CPU_TS, sizeof(AivCacheIndexCtx), &ctx));
        *indexCtx = static_cast<AivCacheIndexCtx*>(ctx);
        // 初始化
        (*indexCtx)->head = 0;
        (*indexCtx)->tail = 0;
        (*indexCtx)->size = 0;
        return HCCL_SUCCESS;
    } else if (ret == HCCL_SUCCESS) {
        HCCL_DEBUG("[%s] aiv cache indexCtx already created", __func__);
        *indexCtx = static_cast<AivCacheIndexCtx*>(ctx);
        return HCCL_SUCCESS;
    } else {
        return ret;
    }
}

// Caller must hold g_aivCacheMutex. Store keeps it held through the subsequent insertion.
static HcclResult EvictAivCacheIfNeededLocked(HcclComm comm, AivCacheIndexCtx* indexCtx)
{
    if (indexCtx->size < AIV_CACHE_INDEX_MAX_ENTRY) {
        return HCCL_SUCCESS;
    }
    HCCL_INFO("[%s] begin to clean aiv cache", __func__);

    u32 clearCount = static_cast<u32>(AIV_CACHE_INDEX_MAX_ENTRY * AIV_CACHE_INDEX_CLEAR_PERCENT / 100);
    for (u32 i = 0; i < clearCount; ++i) {
        u32 evictIndex = indexCtx->head;
        const char* ctxTag = indexCtx->ctxTags[evictIndex];
        HcclResult ret = HcclEngineCtxDestroy(comm, ctxTag, CommEngine::COMM_ENGINE_CPU_TS);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS, HCCL_ERROR("[%s] failed to destroy aiv cache ctx, tag[%s]", __func__, ctxTag), ret);
        indexCtx->size--;
        indexCtx->head = (evictIndex + 1) % AIV_CACHE_INDEX_MAX_ENTRY;
        HCCL_DEBUG("[%s] cur head[%u] tail[%u] size[%u]", __func__, indexCtx->head, indexCtx->tail, indexCtx->size);
    }
    return HCCL_SUCCESS;
}

HcclResult EvictAivCacheIfNeeded(HcclComm comm, AivCacheIndexCtx* indexCtx)
{
    const std::lock_guard<std::mutex> lock(g_aivCacheMutex);
    CHK_PTR_NULL(indexCtx);
    return EvictAivCacheIfNeededLocked(comm, indexCtx);
}

// 设备侧对端 VA 数组只在写表时变化，按 commInfo 记录最近一次写入的签名。
// 表内容只由窗口决定（存窗口基址，偏移由 kernel 自补），故签名只需窗口句柄，同一窗口下换切片/offset 不重填。
// 记录缺失（如超限清理）只会多写一次表，因此无需随通信域销毁回收；指针复用后由资源申请时的强制填表刷新。
static constexpr size_t AIV_SYM_PEER_TABLE_MAX_ENTRY = 1024;
static std::mutex g_aivSymPeerTableMutex;
static std::unordered_map<const void*, AivSymSign> g_aivSymPeerTable;

bool IsAivSymPeerTableFilled(const void* commInfo, const AivSymSign& sign)
{
    const std::lock_guard<std::mutex> lock(g_aivSymPeerTableMutex);
    auto it = g_aivSymPeerTable.find(commInfo);
    return it != g_aivSymPeerTable.end() && it->second == sign;
}

void RecordAivSymPeerTable(const void* commInfo, const AivSymSign& sign)
{
    const std::lock_guard<std::mutex> lock(g_aivSymPeerTableMutex);
    if (g_aivSymPeerTable.size() >= AIV_SYM_PEER_TABLE_MAX_ENTRY) {
        g_aivSymPeerTable.clear();
    }
    g_aivSymPeerTable[commInfo] = sign;
}

HcclResult LookupAivCacheCtx(
    HcclComm comm, const std::string& ctxTag, u64 keyHash, bool& cacheHit, std::string& algName,
    AivInstruction*& instructions, u32& insCount, u32& symMode, AivSymSign& symSign)
{
    // Caller holds GetAivCacheMutex() until replay finishes using the returned pointer.
    cacheHit = false;
    symMode = 0;
    symSign = AivSymSign{};
    void* ctx = nullptr;
    uint64_t ctxSize = 0;
    HcclResult ret = HcclEngineCtxGet(comm, ctxTag.c_str(), CommEngine::COMM_ENGINE_CPU_TS, &ctx, &ctxSize);
    if (ret == HCCL_E_NOT_FOUND || ret == HCCL_E_PARA) {
        return HCCL_SUCCESS;
    }
    CHK_RET(ret);

    AivCacheCtxHeader* header = static_cast<AivCacheCtxHeader*>(ctx);
    CHK_PRT_RET(
        header->keyHash != keyHash,
        HCCL_ERROR(
            "[%s] invalid aiv cache ctx header, tag[%s], keyHash[%llu]", __func__, ctxTag.c_str(), header->keyHash),
        HCCL_E_INTERNAL);
    uint64_t expectedSize = sizeof(AivCacheCtxHeader) + header->algNameLen + header->insCount * sizeof(AivInstruction);
    CHK_PRT_RET(
        ctxSize != expectedSize,
        HCCL_ERROR(
            "[%s] invalid aiv cache ctx size[%llu], expected[%llu], tag[%s]", __func__, ctxSize, expectedSize,
            ctxTag.c_str()),
        HCCL_E_INTERNAL);

    const char* algNamePtr = reinterpret_cast<const char*>(static_cast<u8*>(ctx) + sizeof(AivCacheCtxHeader));
    algName.assign(algNamePtr, header->algNameLen);
    instructions
        = reinterpret_cast<AivInstruction*>(static_cast<u8*>(ctx) + sizeof(AivCacheCtxHeader) + header->algNameLen);
    insCount = header->insCount;
    symMode = header->symMode;
    symSign = header->symSign;

    HCCL_INFO(
        "[%s] aiv cache hits, ctxTag[%s], keyHash[%llu], insCount[%u], algName[%s]", __func__, ctxTag.c_str(),
        header->keyHash, insCount, algName.c_str());
    cacheHit = true;
    return HCCL_SUCCESS;
}

HcclResult ReplayAivInstructions(const AivInstruction* instructions, u32 insCount, OpParam& param)
{
    for (uint32_t i = 0; i < insCount; ++i) {
        AivOpArgs newArgs = instructions[i].opArgs;
        newArgs.stream = param.stream;
        // 回放流的执行模式可能与录制时不同, 当次现算覆盖(判据与下发侧同式), 混合链按当次模式选环
        newArgs.isGeGraphMode = (!param.isCapture && param.opMode == OpMode::OFFLOAD);
        newArgs.isCapture = param.isCapture;
        // 地址按录制期归属类型还原：多级算法中间级可能以 output/cclBuffer 为输入/输出，
        // 不能一律以 param.inputPtr/outputPtr 为基址
        CHK_RET(ResolveAivReplayAddr(
            instructions[i].opArgs.inBuffType, reinterpret_cast<u64>(param.inputPtr),
            reinterpret_cast<u64>(param.outputPtr), instructions[i].inputOffset, instructions[i].opArgs.input,
            newArgs.input));
        CHK_RET(ResolveAivReplayAddr(
            instructions[i].opArgs.outBuffType, reinterpret_cast<u64>(param.inputPtr),
            reinterpret_cast<u64>(param.outputPtr), instructions[i].outputOffset, instructions[i].opArgs.output,
            newArgs.output));
        CHK_RET(ExecuteKernelLaunch(newArgs));
    }
    return HCCL_SUCCESS;
}

HcclResult ReplayAivInstructionsV(const AivInstruction* instructions, u32 insCount, OpParam& param)
{
    if (insCount == 0) {
        HCCL_WARNING("[ReplayAivInstructionsV] insCount is 0, skip replay.");
        return HCCL_SUCCESS;
    }
    const u64* sendCounts = static_cast<const u64*>(param.all2AllVDataDes.sendCounts);
    const u64* sdispls = static_cast<const u64*>(param.all2AllVDataDes.sdispls);
    const u64* recvCounts = static_cast<const u64*>(param.all2AllVDataDes.recvCounts);
    const u64* rdispls = static_cast<const u64*>(param.all2AllVDataDes.rdispls);
    CHK_PTR_NULL(sendCounts);
    CHK_PTR_NULL(sdispls);
    CHK_PTR_NULL(recvCounts);
    CHK_PTR_NULL(rdispls);
    u32 rankSize = instructions[0].opArgs.rankSize;

    for (uint32_t i = 0; i < insCount; ++i) {
        AivOpArgs newArgs = instructions[i].opArgs;
        newArgs.stream = param.stream;
        // 回放流的执行模式可能与录制时不同, 当次现算覆盖(判据与下发侧同式), 混合链按当次模式选环
        newArgs.isGeGraphMode = (!param.isCapture && param.opMode == OpMode::OFFLOAD);
        newArgs.isCapture = param.isCapture;
        CHK_RET(ResolveAivReplayAddr(
            instructions[i].opArgs.inBuffType, reinterpret_cast<u64>(param.inputPtr),
            reinterpret_cast<u64>(param.outputPtr), instructions[i].inputOffset, instructions[i].opArgs.input,
            newArgs.input));
        CHK_RET(ResolveAivReplayAddr(
            instructions[i].opArgs.outBuffType, reinterpret_cast<u64>(param.inputPtr),
            reinterpret_cast<u64>(param.outputPtr), instructions[i].outputOffset, instructions[i].opArgs.output,
            newArgs.output));

        u64 copySize = static_cast<u64>(rankSize) * sizeof(u64);
        // 混合传参判据: URMA按其专属阈值, 其余按常规阈值
        bool byPtrArgs = (newArgs.argsType == KernelArgsType::ARGS_TYPE_URMA) ?
                             (rankSize > AIV_URMA_ALLTOALLV_LARGE_BY_PTR_THRESHOLD) :
                             (rankSize > AIV_ALLTOALLV_LARGE_BY_PTR_THRESHOLD);
        if (byPtrArgs) {
            // 混合链: 只存表指针; 回放与API同栈(param生命周期覆盖全程), 四表从param现读
            CHK_PRT_RET(
                rankSize > AIV_ALLTOALLV_MAX_RANK_SIZE,
                HCCL_ERROR(
                    "[ReplayAivInstructionsV] rankSize[%u] exceeds max support rank size[%u]", rankSize,
                    AIV_ALLTOALLV_MAX_RANK_SIZE),
                HcclResult::HCCL_E_NOT_SUPPORT);
            newArgs.sendCountsPtr = sendCounts;
            newArgs.sendDisplsPtr = sdispls;
            newArgs.recvCountsPtr = recvCounts;
            newArgs.recvDisplsPtr = rdispls;
        } else if (rankSize > MAX_RANK_SIZE_V) {
            newArgs.extraArgsLarge = ExtraArgsLarge{};
            CHK_SAFETY_FUNC_RET(memcpy_s(
                newArgs.extraArgsLarge.sendCounts, sizeof(newArgs.extraArgsLarge.sendCounts), sendCounts, copySize));
            CHK_SAFETY_FUNC_RET(memcpy_s(
                newArgs.extraArgsLarge.sendDispls, sizeof(newArgs.extraArgsLarge.sendDispls), sdispls, copySize));
            CHK_SAFETY_FUNC_RET(memcpy_s(
                newArgs.extraArgsLarge.recvCounts, sizeof(newArgs.extraArgsLarge.recvCounts), recvCounts, copySize));
            CHK_SAFETY_FUNC_RET(memcpy_s(
                newArgs.extraArgsLarge.recvDispls, sizeof(newArgs.extraArgsLarge.recvDispls), rdispls, copySize));
        } else {
            CHK_SAFETY_FUNC_RET(memcpy_s(newArgs.extraArgs.sendCounts, copySize, sendCounts, copySize));
            CHK_SAFETY_FUNC_RET(memcpy_s(newArgs.extraArgs.sendDispls, copySize, sdispls, copySize));
            CHK_SAFETY_FUNC_RET(memcpy_s(newArgs.extraArgs.recvCounts, copySize, recvCounts, copySize));
            CHK_SAFETY_FUNC_RET(memcpy_s(newArgs.extraArgs.recvDispls, copySize, rdispls, copySize));
        }
        newArgs.totalDataCount = param.dataCount;
        CHK_RET(ExecuteKernelLaunch(newArgs));
    }
    return HCCL_SUCCESS;
}

HcclResult StoreAivCacheCtx(
    HcclComm comm, const std::string& ctxTag, u64 keyHash, const std::string& algName, AivCacheIndexCtx* indexCtx,
    u32 symMode, const AivSymSign& symSign)
{
    const std::lock_guard<std::mutex> lock(g_aivCacheMutex);
    CHK_PTR_NULL(indexCtx);
    CHK_PTR_NULL(g_recordingQueue);
    // 本次录制存在无法安全还原归属的指令：拒绝落库，回放退化为完整流程
    if (g_recordingUncacheable) {
        HCCL_WARNING(
            "[StoreAivCacheCtx] instruction set contains unresolvable addr origin, skip store, insCount[%zu]",
            g_recordingQueue->size());
        return HCCL_SUCCESS;
    }
    // Another miss may have published this key while this thread recorded it.
    void* existingCtx = nullptr;
    uint64_t existingSize = 0;
    HcclResult lookupRet
        = HcclEngineCtxGet(comm, ctxTag.c_str(), CommEngine::COMM_ENGINE_CPU_TS, &existingCtx, &existingSize);
    if (lookupRet == HCCL_SUCCESS) {
        return HCCL_SUCCESS;
    }
    if (lookupRet != HCCL_E_NOT_FOUND && lookupRet != HCCL_E_PARA) {
        return lookupRet;
    }
    CHK_RET(EvictAivCacheIfNeededLocked(comm, indexCtx));
    const InsQueue& queue = *g_recordingQueue;
    u32 algNameLen = static_cast<u32>(algName.size());
    uint64_t ctxSize = sizeof(AivCacheCtxHeader) + algNameLen + queue.size() * sizeof(AivInstruction);
    void* ctx = nullptr;
    CHK_RET(HcclEngineCtxCreate(comm, ctxTag.c_str(), CommEngine::COMM_ENGINE_CPU_TS, ctxSize, &ctx));
    AivCacheCtxHeader header{};
    header.keyHash = keyHash;
    header.insCount = static_cast<u32>(queue.size());
    header.algNameLen = algNameLen;
    header.symMode = symMode;
    header.symSign = symSign;
    CHK_SAFETY_FUNC_RET(memcpy_s(ctx, ctxSize, &header, sizeof(header)));
    u8* ptr = static_cast<u8*>(ctx) + sizeof(AivCacheCtxHeader);
    if (algNameLen > 0) {
        CHK_SAFETY_FUNC_RET(memcpy_s(ptr, algNameLen, algName.c_str(), algNameLen));
        ptr += algNameLen;
    }
    if (!queue.empty()) {
        CHK_SAFETY_FUNC_RET(memcpy_s(
            ptr, ctxSize - sizeof(AivCacheCtxHeader) - algNameLen, queue.data(),
            queue.size() * sizeof(AivInstruction)));
    }
    // 增加index中的记录
    u32 pushIndex = indexCtx->tail;
    char* ctxTagPtr = indexCtx->ctxTags[pushIndex];
    s32 ret = strncpy_s(ctxTagPtr, AIV_CACHE_CTX_TAG_MAX_LENGTH, ctxTag.c_str(), AIV_CACHE_CTX_TAG_MAX_LENGTH - 1);
    CHK_PRT_RET(ret != EOK, HCCL_ERROR("[%s] failed to copy aiv cache ctx tag, ret[%d]", __func__, ret), HCCL_E_MEMORY);
    indexCtx->tail = (pushIndex + 1) % AIV_CACHE_INDEX_MAX_ENTRY;
    indexCtx->size++;
    HCCL_INFO(
        "[%s] ctxTag[%s] keyHash[%llu] cur head[%u] tail[%u] size[%u]", __func__, ctxTag.c_str(), keyHash,
        indexCtx->head, indexCtx->tail, indexCtx->size);
    return HCCL_SUCCESS;
}

HcclResult ClearAivTagCb(HcclComm comm, HcclCommStatePhase state, void* userPtr)
{
    CHK_PTR_NULL(userPtr);
    if (state != HcclCommStatePhase::HCCL_COMM_STATE_PHASE_RESUME_POST) {
        HCCL_INFO("[%s] CommStateOp is not HCCL_COMM_STATE_PHASE_RESUME_POST, skip aiv tag clear.", __func__);
        return HCCL_SUCCESS;
    }
    ACLCHECK(haclrtMemset(
        static_cast<u8*>(userPtr) + AIV_FLAG_CLEAR_OFFSET, AIV_TAG_BUFF_LEN - AIV_FLAG_CLEAR_OFFSET, 0,
        AIV_TAG_BUFF_LEN - AIV_FLAG_CLEAR_OFFSET));
    HCCL_INFO("[%s] Aiv commInfoBuffer[%p] tag buffer clear success.", __func__, userPtr);
    return HCCL_SUCCESS;
}

// KernelLaunch内部接口
HcclResult ExecuteKernelLaunchInner(const AivOpArgs& opArgs, void* args, u32 argsSize, KernelArgsType argsType)
{
    AivLaunchGuard launchGuard;
    HcclResult guardRet = launchGuard.Acquire();
    CHK_PRT_RET(
        guardRet != HCCL_SUCCESS, HCCL_ERROR("[ExecuteKernelLaunchInner] aiv kernel is unregistering."),
        HCCL_E_RUNTIME);

    HCCL_CONFIG_INFO(
        HCCL_TASK,
        "[ExecuteKernelLaunchInner] sendbuff [%p] recvbuff [%p] "
        "rank [%u] sendRecvRemoteRank [%u] rankSize [%u] count [%llu] "
        "dataType [%d] reduceOp [%d] root [%u] tag [%u] isOpBase [%d] "
        "cmdType [%d] argsType [%d] numBlocks [%u] isWrite [%d] "
        "extraArgsPtr [%p] argsSize [%u]",
        opArgs.input, opArgs.output, opArgs.rank, opArgs.sendRecvRemoteRank, opArgs.rankSize, opArgs.count,
        opArgs.dataType, opArgs.op, opArgs.root, opArgs.sliceId, opArgs.isOpBase, static_cast<int>(opArgs.cmdType),
        static_cast<int>(opArgs.argsType), opArgs.numBlocks, static_cast<int>(opArgs.isWrite), args, argsSize);

    aclrtLaunchKernelCfg cfg;
    aclrtLaunchKernelAttr attr[AIV_ATTRNUM_THREE];
    attr[0].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
    attr[0].value.schemMode = 1;
    attr[1].id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT_US;
    attr[1].value.timeoutUs.timeoutLow = GetAivTimeout();
    attr[1].value.timeoutUs.timeoutHigh = 0;
    attr[2].id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
    attr[2].value.engineType = ACL_RT_ENGINE_TYPE_AIV;
    cfg.numAttrs = AIV_ATTRNUM_THREE;
    cfg.attrs = attr;

    HCCL_INFO(
        "[ExecuteKernelLaunchInner] KernelAttr attr[0]: id=%u, schemMode=%u; attr[1]: id=%u, timeoutLow=%u us, "
        "timeoutHigh=%u us; attr[2]: id=%u, engineType=%u; cfg: numAttrs=%u",
        attr[0].id, attr[0].value.schemMode, attr[1].id, attr[1].value.timeoutUs.timeoutLow,
        attr[1].value.timeoutUs.timeoutHigh, attr[2].id, attr[2].value.engineType, cfg.numAttrs);

    s8* funcKey = GetFuncKey(opArgs.cmdType, opArgs.dataType, argsType);
    AivKernelLookupResult kernelLookupResult;
    HcclResult ret = GetKernelEntry(kernelLookupResult, funcKey);
    CHK_PRT_RET(
        ret != HCCL_SUCCESS,
        HCCL_ERROR(
            "[ExecuteKernelLaunchInner] funcKey[%p] errNo[0x%016llx] GetKernelEntry failed, "
            "return[%d]",
            funcKey, HCCL_ERROR_CODE(HCCL_E_RUNTIME), ret),
        HCCL_E_RUNTIME);

    aclrtFuncHandle funcHandle = kernelLookupResult.entry.funcHandle;
    aclError aclRet
        = aclrtLaunchKernelWithHostArgs(funcHandle, opArgs.numBlocks, opArgs.stream, &cfg, args, argsSize, nullptr, 0);
    if (aclRet == ACL_ERROR_RT_INVALID_HANDLE) {
        HCCL_WARNING("[ExecuteKernelLaunchInner] handle invalid, retry to get function");
        aclRet = aclrtBinaryGetFunction(
            kernelLookupResult.entry.binHandle, kernelLookupResult.entry.kernelName.c_str(), &funcHandle);
        CHK_PRT_RET(
            aclRet != ACL_SUCCESS,
            HCCL_ERROR("[ExecuteKernelLaunchInner] retry get function failed, error[%d]", aclRet), HCCL_E_RUNTIME);
        ret = UpdateKernelFunc(kernelLookupResult.deviceId, funcKey, funcHandle);
        CHK_PRT_RET(
            ret != HCCL_SUCCESS, HCCL_ERROR("[ExecuteKernelLaunchInner] update function handle failed, ret[%d]", ret),
            HCCL_E_RUNTIME);
        aclRet = aclrtLaunchKernelWithHostArgs(
            funcHandle, opArgs.numBlocks, opArgs.stream, &cfg, args, argsSize, nullptr, 0);
    }
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR(
            "[ExecuteKernelLaunchInner]errNo[0x%016llx] aclrtLaunchKernelWithHostArgs error[%d].",
            HCCL_ERROR_CODE(HCCL_E_RUNTIME), aclRet),
        HCCL_E_RUNTIME);
    if (GetExternalInputTaskExceptionEnable()) {
        HcclResult dfxRet = SaveAivDfxTaskInfo(opArgs);
        if (dfxRet != HCCL_SUCCESS) {
            HCCL_WARNING("[ExecuteKernelLaunchInner] SaveAivDfxTaskInfo failed, ret[%d].", dfxRet);
        }
    }
    return HCCL_SUCCESS;
}

// ================== AIV 混合传参表槽环(AllToAllV >阈值时单指针下发的表通路) ==================
constexpr u32 AIV_ARGS_RING_SIZE = 1024; // host槽深, 即异步下发可超前入队的深度上界
constexpr u32 AIV_ARGS_CAP_MAX_SLOTS = 8192; // 捕获池一次性槽数上限(初始容量8倍), 超限fail-fast防pinned无界增长

// 表布局(与kernel入口宏约定, 无编译期保障): [sendCounts(rankSize×8)][sendDispls][recvCounts][recvDispls]
struct AivArgsSlot {
    void* hostPinned = nullptr; // 异步拷贝的host侧pinned源(整环大块中本槽切片)
    aclrtEvent ev = nullptr;    // 拷贝完成事件, 完成即可复用本槽
    bool everUsed = false;      // record成功后置true, 此前无在飞引用
    bool broken = false;        // record失败标记, 本槽停用
};

// 池中每(comm, stream)一环懒创建, 含mutex不可移动; tableSize/ctxTag按当次rankSize定(同comm恒定)
struct AivArgsRing {
    u64 tableSize = 0;                           // 单槽表字节数 4×rankSize×8
    char ctxTag[HCCL_RES_TAG_MAX_LEN + 1] = {0}; // ctx tag: aiv_args_ring_<comm>_<stream>
    void* devBuf = nullptr;                      // device侧单表(ctx创建)
    void* hostPinnedBase = nullptr;              // 整环一块pinned源(ctx是device内存, host源不适用)
    AivArgsSlot slots[AIV_ARGS_RING_SIZE];
    u32 cursor = 0;          // 下一个待分配槽, ring锁内推进
    bool useExEvents = true; // 事件建法随环定: GE图模式用非Ex, 其余用Ex
    mutex ringMutex;         // 覆盖取槽到launch的下发整段
};

// 环内设备任务全落同一条流, 同流串行保证devBuf与槽复用安全
static mutex g_aivArgsPoolMutex; // 池锁, 仅map查找/创建/销毁
static map<pair<HcclComm, aclrtStream>, unique_ptr<AivArgsRing>> g_aivArgsPool;

// 释放整环: 逐槽事件→hostPinned; 须持ring锁(销毁)或ring未发布(创建回滚)。
// devBuf的ctx随通信域销毁自动回收, 不手动Destroy; 创建回滚路径例外见RollbackAivArgsRing。
static void ReleaseAivArgsRing(AivArgsRing& ring, HcclComm comm)
{
    for (u32 i = 0; i < AIV_ARGS_RING_SIZE; i++) {
        AivArgsSlot& slot = ring.slots[i];
        if (slot.ev != nullptr) {
            aclError aclRet = aclrtDestroyEvent(slot.ev);
            if (aclRet != ACL_SUCCESS) {
                HCCL_ERROR("[ReleaseAivArgsRing] comm[%p] slot[%u] destroy event failed, ret[%d].", comm, i, aclRet);
            }
            slot.ev = nullptr;
        }
    }
    if (ring.hostPinnedBase != nullptr) {
        aclError aclRet = aclrtFreeHost(ring.hostPinnedBase);
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR(
                "[ReleaseAivArgsRing] comm[%p] free hostPinnedBase[%p] failed, ret[%d].", comm, ring.hostPinnedBase,
                aclRet);
        }
        ring.hostPinnedBase = nullptr;
    }
}

// 创建失败回滚专用: Release后补CtxDestroy。创建期残留tag会使后续懒创建被"already exist"(HCCL_E_PARA)
// 永久卡死, 故回滚须显式Destroy(销毁路径免, 见上)。
static void RollbackAivArgsRing(AivArgsRing& ring, HcclComm comm)
{
    ReleaseAivArgsRing(ring, comm);
    HcclResult ctxRet = HcclEngineCtxDestroy(comm, ring.ctxTag, COMM_ENGINE_AIV);
    if (ctxRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[RollbackAivArgsRing] comm[%p] destroy engine ctx tag[%s] failed, ret[%d].", comm, ring.ctxTag, ctxRet);
    }
}

// 懒创建并入池, 须持池锁, 失败回滚且池不变(回滚含CtxDestroy防tag残留, 见RollbackAivArgsRing)。
static HcclResult
CreateAivArgsRingLocked(HcclComm comm, aclrtStream stream, u32 rankSize, bool isGeGraphMode, AivArgsRing*& ringOut)
{
    ringOut = nullptr;
    unique_ptr<AivArgsRing> ring = make_unique<AivArgsRing>();
    ring->tableSize = static_cast<u64>(rankSize) * 4 * sizeof(u64);
    // 事件建法随环定: GE图模式(model-bound流)上Ex建法事件不支持record须用非Ex, 捕获态流/普通流两建法皆可取Ex
    ring->useExEvents = !isGeGraphMode;
    int tagRet = snprintf(
        ring->ctxTag, sizeof(ring->ctxTag), "aiv_args_ring_%p_%p", static_cast<void*>(comm),
        static_cast<void*>(stream));
    CHK_PRT_RET(
        tagRet <= 0 || static_cast<size_t>(tagRet) >= sizeof(ring->ctxTag),
        HCCL_ERROR("[CreateAivArgsRingLocked] comm[%p] stream[%p] format ctxTag failed.", comm, stream),
        HCCL_E_INTERNAL);
    void* devBufBase = nullptr;
    HcclResult ctxRet = HcclEngineCtxCreate(comm, ring->ctxTag, COMM_ENGINE_AIV, ring->tableSize, &devBufBase);
    CHK_PRT_RET(
        ctxRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[CreateAivArgsRingLocked] comm[%p] HcclEngineCtxCreate tag[%s] size[%llu] failed, ret[%d].", comm,
            ring->ctxTag, ring->tableSize, ctxRet),
        HCCL_E_RUNTIME);
    ring->devBuf = devBufBase; // device 单表
    aclError aclRet = aclrtMallocHost(&ring->hostPinnedBase, AIV_ARGS_RING_SIZE * ring->tableSize);
    if (aclRet != ACL_SUCCESS) {
        HCCL_ERROR(
            "[CreateAivArgsRingLocked] comm[%p] aclrtMallocHost size[%llu] failed, ret[%d].", comm,
            AIV_ARGS_RING_SIZE * ring->tableSize, aclRet);
        RollbackAivArgsRing(*ring, comm);
        return HCCL_E_RUNTIME;
    }
    for (u32 i = 0; i < AIV_ARGS_RING_SIZE; i++) {
        AivArgsSlot& slot = ring->slots[i];
        slot.hostPinned = static_cast<u8*>(ring->hostPinnedBase) + ring->tableSize * i;
        if (ring->useExEvents) {
            aclRet = aclrtCreateEventExWithFlag(&slot.ev, ACL_EVENT_SYNC);
        } else {
            aclRet = aclrtCreateEventWithFlag(&slot.ev, ACL_EVENT_SYNC);
        }
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR("[CreateAivArgsRingLocked] comm[%p] slot[%u] create event failed, ret[%d].", comm, i, aclRet);
            RollbackAivArgsRing(*ring, comm);
            return HCCL_E_RUNTIME;
        }
    }
    // 入池先插空位再move填入: 失败分支ring所有权未交出、可正常回滚(理论不可达, 池锁内find miss才建)
    auto insertRet = g_aivArgsPool.insert(make_pair(make_pair(comm, stream), unique_ptr<AivArgsRing>()));
    if (!insertRet.second) { // 防御：重复entry回滚防 ctx 残留
        HCCL_ERROR("[CreateAivArgsRingLocked] comm[%p] stream[%p] duplicate ring entry.", comm, stream);
        RollbackAivArgsRing(*ring, comm);
        return HCCL_E_INTERNAL;
    }
    insertRet.first->second = move(ring);
    ringOut = insertRet.first->second.get();
    HCCL_INFO(
        "[CreateAivArgsRingLocked] comm[%p] stream[%p] ring created, slots[%u] tableSize[%llu] ctxTag[%s] "
        "devBuf[%p] hostPinnedBase[%p] useExEvents[%u].",
        comm, stream, AIV_ARGS_RING_SIZE, ringOut->tableSize, ringOut->ctxTag, ringOut->devBuf, ringOut->hostPinnedBase,
        static_cast<u32>(ringOut->useExEvents));
    return HCCL_SUCCESS;
}

// 执行路径入口: 查/建ring并取ring锁。持池锁期间先取ring锁再放池锁, 消除被销毁回调erase的悬垂窗口。
static HcclResult AcquireAivArgsRing(
    HcclComm comm, aclrtStream stream, u32 rankSize, bool isGeGraphMode, AivArgsRing*& ringOut,
    unique_lock<mutex>& ringLockOut)
{
    ringOut = nullptr;
    lock_guard<mutex> poolLock(g_aivArgsPoolMutex);
    auto it = g_aivArgsPool.find(make_pair(comm, stream));
    if (it == g_aivArgsPool.end()) {
        CHK_RET(CreateAivArgsRingLocked(comm, stream, rankSize, isGeGraphMode, ringOut));
    } else {
        ringOut = it->second.get();
    }
    ringLockOut = unique_lock<mutex>(ringOut->ringMutex); // 持池锁取 ring 锁
    return HCCL_SUCCESS;
}

// 复用协调(ring锁内取槽后调用): 等本槽上轮拷贝事件(拷贝入队后record), 逐槽正确不依赖流序(同comm跨流亦然)。
// devBuf复用不依赖此等待(同流串行保护)。
// broken先于everUsed检查(置broken当轮everUsed必未置, 反了会误放行首用即broken的槽)。
static HcclResult EnsureAivArgsSlotReusable(AivArgsSlot& slot, HcclComm comm, u32 slotIdx)
{
    if (slot.broken) {
        HCCL_ERROR(
            "[EnsureAivArgsSlotReusable] comm[%p] slot[%u] broken (record failed before), unusable.", comm, slotIdx);
        return HCCL_E_INTERNAL;
    }
    if (!slot.everUsed) {
        return HCCL_SUCCESS; // 首圈：从未下发过拷贝，无在飞引用
    }
    aclrtEventRecordedStatus status = ACL_EVENT_RECORDED_STATUS_NOT_READY;
    aclError aclRet = aclrtQueryEventStatus(slot.ev, &status);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR("[EnsureAivArgsSlotReusable] comm[%p] slot[%u] query event failed, ret[%d].", comm, slotIdx, aclRet),
        HCCL_E_RUNTIME);
    if (status == ACL_EVENT_RECORDED_STATUS_COMPLETE) {
        return HCCL_SUCCESS; // 快路径：上轮拷贝已完成，零等待复用
    }
    // 慢路径（背压）：等本槽事件即最老在飞拷贝，正常微秒级返回；卡死属设备故障域（同 SynchronizeEvent 语义）。
    // 等待失败不覆盖不摘除槽状态，后续调用沿错误路径继续失败。
    aclRet = aclrtSynchronizeEvent(slot.ev);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR("[EnsureAivArgsSlotReusable] comm[%p] slot[%u] sync event failed, ret[%d].", comm, slotIdx, aclRet),
        HCCL_E_RUNTIME);
    return HCCL_SUCCESS;
}

// ================== 捕获池(aclgraph捕获态专用, 与eager环资源完全隔离) ==================
// 捕获期流任务不执行、record被录为图action, 槽复用/Query/Sync在捕获态均不可行(死锁/报错/污染未来replay);
// 故捕获态每算子独占一次性pinned槽, 线性追加永不复用, 无事件(槽无复用则事件无消费者)。
// 槽内容自捕获起终生稳定, 图replay每次重读hostPinned均正确; 生命周期锚定comm销毁(图全期replay引用,
// 不可提前释放)。
struct AivCapturePool {
    u64 tableSize = 0;                           // 单槽表字节数 4×rankSize×8, 同comm恒定
    char ctxTag[HCCL_RES_TAG_MAX_LEN + 1] = {0}; // ctx tag: aiv_args_capture_<comm>_<stream>
    void* devBuf = nullptr;                      // device侧单表(独立ctx创建, 图replay的H2D只写本表)
    std::vector<void*> oneShotSlots;             // 每算子一次性pinned槽, 只增不减
    mutex poolMutex;                             // 覆盖取槽到launch的下发整段
};

// 池中每(comm, stream)一池懒创建
static mutex g_aivCapPoolMutex; // 池锁, 仅map查找/创建/销毁
static map<pair<HcclComm, aclrtStream>, unique_ptr<AivCapturePool>> g_aivCapPool;

// 释放捕获池: 逐槽free一次性pinned; 须持池锁(销毁)或池未发布(创建回滚)。
// devBuf的ctx随通信域销毁自动回收, 不手动Destroy; 创建回滚路径例外见RollbackAivCapturePool(同ring约定)。
static void ReleaseAivCapturePool(AivCapturePool& pool, HcclComm comm)
{
    for (size_t i = 0; i < pool.oneShotSlots.size(); i++) {
        if (pool.oneShotSlots[i] == nullptr) {
            continue;
        }
        aclError aclRet = aclrtFreeHost(pool.oneShotSlots[i]);
        if (aclRet != ACL_SUCCESS) {
            HCCL_ERROR(
                "[ReleaseAivCapturePool] comm[%p] slot[%zu] free hostPinned[%p] failed, ret[%d].", comm, i,
                pool.oneShotSlots[i], aclRet);
        }
        pool.oneShotSlots[i] = nullptr;
    }
    pool.oneShotSlots.clear();
}

// 创建失败回滚专用: Release后补CtxDestroy。创建期残留tag会使后续懒创建被"already exist"(HCCL_E_PARA)
// 永久卡死, 故回滚须显式Destroy(销毁路径免, 见上)。
static void RollbackAivCapturePool(AivCapturePool& pool, HcclComm comm)
{
    ReleaseAivCapturePool(pool, comm);
    HcclResult ctxRet = HcclEngineCtxDestroy(comm, pool.ctxTag, COMM_ENGINE_AIV);
    if (ctxRet != HCCL_SUCCESS) {
        HCCL_ERROR(
            "[RollbackAivCapturePool] comm[%p] destroy engine ctx tag[%s] failed, ret[%d].", comm, pool.ctxTag, ctxRet);
    }
}

// 懒创建捕获池并入池, 须持池锁, 失败回滚且池不变(回滚含CtxDestroy防tag残留, 同ring)。
static HcclResult CreateAivCapturePoolLocked(HcclComm comm, aclrtStream stream, u32 rankSize, AivCapturePool*& poolOut)
{
    poolOut = nullptr;
    unique_ptr<AivCapturePool> pool = make_unique<AivCapturePool>();
    pool->tableSize = static_cast<u64>(rankSize) * 4 * sizeof(u64);
    int tagRet = snprintf(
        pool->ctxTag, sizeof(pool->ctxTag), "aiv_args_capture_%p_%p", static_cast<void*>(comm),
        static_cast<void*>(stream));
    CHK_PRT_RET(
        tagRet <= 0 || static_cast<size_t>(tagRet) >= sizeof(pool->ctxTag),
        HCCL_ERROR("[CreateAivCapturePoolLocked] comm[%p] stream[%p] format ctxTag failed.", comm, stream),
        HCCL_E_INTERNAL);
    void* devBufBase = nullptr;
    HcclResult ctxRet = HcclEngineCtxCreate(comm, pool->ctxTag, COMM_ENGINE_AIV, pool->tableSize, &devBufBase);
    CHK_PRT_RET(
        ctxRet != HCCL_SUCCESS,
        HCCL_ERROR(
            "[CreateAivCapturePoolLocked] comm[%p] HcclEngineCtxCreate tag[%s] size[%llu] failed, ret[%d].", comm,
            pool->ctxTag, pool->tableSize, ctxRet),
        HCCL_E_RUNTIME);
    pool->devBuf = devBufBase; // device 单表
    // 入池先插空位再move填入: 失败分支pool所有权未交出、可正常回滚(理论不可达, 池锁内find miss才建)
    auto insertRet = g_aivCapPool.insert(make_pair(make_pair(comm, stream), unique_ptr<AivCapturePool>()));
    if (!insertRet.second) { // 防御：重复entry回滚防ctx残留
        HCCL_ERROR("[CreateAivCapturePoolLocked] comm[%p] stream[%p] duplicate capture pool entry.", comm, stream);
        RollbackAivCapturePool(*pool, comm);
        return HCCL_E_INTERNAL;
    }
    insertRet.first->second = move(pool);
    poolOut = insertRet.first->second.get();
    HCCL_INFO(
        "[CreateAivCapturePoolLocked] comm[%p] stream[%p] capture pool created, tableSize[%llu] ctxTag[%s] devBuf[%p].",
        comm, stream, poolOut->tableSize, poolOut->ctxTag, poolOut->devBuf);
    return HCCL_SUCCESS;
}

// 捕获路径入口: 查/建捕获池并取池锁。持map锁期间先取池锁再放map锁, 消除被销毁回调erase的悬垂窗口。
static HcclResult AcquireAivCapturePool(
    HcclComm comm, aclrtStream stream, u32 rankSize, AivCapturePool*& poolOut, unique_lock<mutex>& poolLockOut)
{
    poolOut = nullptr;
    lock_guard<mutex> mapLock(g_aivCapPoolMutex);
    auto it = g_aivCapPool.find(make_pair(comm, stream));
    if (it == g_aivCapPool.end()) {
        CHK_RET(CreateAivCapturePoolLocked(comm, stream, rankSize, poolOut));
    } else {
        poolOut = it->second.get();
    }
    poolLockOut = unique_lock<mutex>(poolOut->poolMutex); // 持map锁取捕获池锁
    return HCCL_SUCCESS;
}

// 追加一次性槽(须持捕获池锁): 每算子独占, 永不复用故无事件; 纯host操作, 捕获期内调用安全。
static HcclResult AppendAivCaptureSlotLocked(AivCapturePool& pool, HcclComm comm, void*& slotOut)
{
    slotOut = nullptr;
    if (pool.oneShotSlots.size() >= AIV_ARGS_CAP_MAX_SLOTS) {
        HCCL_ERROR(
            "[AppendAivCaptureSlotLocked] comm[%p] capture pool slots[%zu] reach limit[%u], disable graph capture or "
            "raise the limit.",
            comm, pool.oneShotSlots.size(), AIV_ARGS_CAP_MAX_SLOTS);
        return HCCL_E_NOT_SUPPORT;
    }
    void* hostPinned = nullptr;
    aclError aclRet = aclrtMallocHost(&hostPinned, pool.tableSize);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR(
            "[AppendAivCaptureSlotLocked] comm[%p] aclrtMallocHost size[%llu] failed, ret[%d].", comm, pool.tableSize,
            aclRet),
        HCCL_E_RUNTIME);
    pool.oneShotSlots.push_back(hostPinned);
    slotOut = hostPinned;
    return HCCL_SUCCESS;
}

// 销毁前清理回调: 只响应DESTROY_PRE, 先持eager环map锁清理该comm全部(每流一环)条目并释放,
// 再持捕获池map锁清理该comm全部捕获池条目; 均持池内锁释放后erase, 单项失败不阻断
static HcclResult AivArgsSlotCleanupCb(HcclComm comm, HcclCommStatePhase state, void* args)
{
    (void)args;
    if (state != HcclCommStatePhase::HCCL_COMM_STATE_PHASE_DESTROY_PRE) {
        return HCCL_SUCCESS;
    }
    HCCL_INFO("[AivArgsSlotCleanupCb] enter, comm[%p] state[%d].", comm, static_cast<int>(state));
    u32 releasedEntry = 0;
    {
        lock_guard<mutex> poolLock(g_aivArgsPoolMutex);
        for (auto it = g_aivArgsPool.begin(); it != g_aivArgsPool.end();) {
            if (it->first.first != comm) {
                ++it;
                continue;
            }
            {
                lock_guard<mutex> ringLock(it->second->ringMutex); // 锁序：环map锁→ring锁
                ReleaseAivArgsRing(*it->second, comm);
            } // 先放 ring 锁再 erase：erase 析构 ring，持锁析构未定义
            HCCL_INFO("[AivArgsSlotCleanupCb] released entry, comm[%p] stream[%p].", comm, it->first.second);
            it = g_aivArgsPool.erase(it);
            releasedEntry++;
        }
    } // 释放eager环map锁后再清捕获池: 两map锁互不依赖, 避免逐槽FreeHost窗口阻塞其他通信域的混合链下发
    u32 releasedCapEntry = 0;
    lock_guard<mutex> capPoolLock(g_aivCapPoolMutex);
    for (auto it = g_aivCapPool.begin(); it != g_aivCapPool.end();) {
        if (it->first.first != comm) {
            ++it;
            continue;
        }
        {
            lock_guard<mutex> capturePoolLock(it->second->poolMutex); // 锁序：捕获池map锁→捕获池锁
            ReleaseAivCapturePool(*it->second, comm);
        } // 先放capturePoolLock再erase：erase析构捕获池，持锁析构未定义
        HCCL_INFO("[AivArgsSlotCleanupCb] released capture pool entry, comm[%p] stream[%p].", comm, it->first.second);
        it = g_aivCapPool.erase(it);
        releasedCapEntry++;
    }
    HCCL_INFO("[AivArgsSlotCleanupCb] done, releasedEntry[%u] releasedCapEntry[%u].", releasedEntry, releasedCapEntry);
    return HCCL_SUCCESS;
}

// so 加载时注册销毁回调; 不支持注册时退化为进程退出兜底（记告警）
__attribute__((constructor)) void RegisterAivArgsSlotCleanupCallback()
{
    HcommDlInit(); // 幂等，IsSupport 依赖其解析的符号
    const char REG_NAME[] = "aiv_args_slot_cleanup_callback";
    static u32 args = 0; // 兼容性占位，回调内不使用
    if (HcommIsSupportHcclCommRegCommStateCallback()) {
        CHK_PRT(HcclCommRegCommStateCallback(REG_NAME, AivArgsSlotCleanupCb, &args));
        HCCL_INFO("[RegisterAivArgsSlotCleanupCallback] register aiv args slot cleanup callback success.");
    } else {
        HCCL_WARNING("[RegisterAivArgsSlotCleanupCallback] HcclCommRegCommStateCallback unsupported, aiv args slot "
                     "resources fall back to process-exit reclaim.");
    }
}

// 两路径共享(eager环/捕获池): 四段表拷入槽hostPinned(同步读, 返回前完成, 用户随后改表无影响)
static HcclResult
CopyAivAllToAllVTables(u8* dstBase, u64 tableSize, u32 slotIdx, const AivOpArgs& opArgs, const char* caller)
{
    u64 segBytes = tableSize / 4; // == rankSize×8(同comm恒定)
    errno_t memRet = memcpy_s(dstBase, tableSize, opArgs.sendCountsPtr, segBytes);
    CHK_PRT_RET(
        memRet != EOK,
        HCCL_ERROR(
            "[%s] comm[%p] stream[%p] slot[%u] copy sendCounts failed, ret[%d].", caller, opArgs.hcclComm,
            opArgs.stream, slotIdx, memRet),
        HCCL_E_RUNTIME);
    memRet = memcpy_s(dstBase + segBytes, tableSize - segBytes, opArgs.sendDisplsPtr, segBytes);
    CHK_PRT_RET(
        memRet != EOK,
        HCCL_ERROR(
            "[%s] comm[%p] stream[%p] slot[%u] copy sendDispls failed, ret[%d].", caller, opArgs.hcclComm,
            opArgs.stream, slotIdx, memRet),
        HCCL_E_RUNTIME);
    memRet = memcpy_s(dstBase + 2 * segBytes, tableSize - 2 * segBytes, opArgs.recvCountsPtr, segBytes);
    CHK_PRT_RET(
        memRet != EOK,
        HCCL_ERROR(
            "[%s] comm[%p] stream[%p] slot[%u] copy recvCounts failed, ret[%d].", caller, opArgs.hcclComm,
            opArgs.stream, slotIdx, memRet),
        HCCL_E_RUNTIME);
    memRet = memcpy_s(dstBase + 3 * segBytes, tableSize - 3 * segBytes, opArgs.recvDisplsPtr, segBytes);
    CHK_PRT_RET(
        memRet != EOK,
        HCCL_ERROR(
            "[%s] comm[%p] stream[%p] slot[%u] copy recvDispls failed, ret[%d].", caller, opArgs.hcclComm,
            opArgs.stream, slotIdx, memRet),
        HCCL_E_RUNTIME);
    return HCCL_SUCCESS;
}

// 两路径共享(eager环/捕获池): 公共标量+表指针launch(FillAivStuckCounter为纯字段赋值模板, 直接适配)。
// 失败语义随路径: eager侧everUsed已置, 槽下轮复用前等拷贝事件, 已入队拷贝照常执行(devBuf无kernel读, 无害);
// 捕获侧一次性槽无复用语义, 随comm销毁回收
static HcclResult
ExecuteAivAllToAllVByPtrKernel(const AivOpArgs& opArgs, const OpCounterInfo& stuckCounter, void* devBuf)
{
    AivExtraKernelArgsLargeByPtr aivExtraKernelArgsLargeByPtr{
        opArgs.buffersIn,
        opArgs.input,
        opArgs.output,
        opArgs.rank,
        opArgs.sendRecvRemoteRank,
        opArgs.rankSize,
        opArgs.count,
        opArgs.dataType,
        opArgs.op,
        opArgs.root,
        opArgs.sliceId,
        opArgs.inputSliceStride,
        opArgs.outputSliceStride,
        opArgs.repeatNum,
        opArgs.inputRepeatStride,
        opArgs.outputRepeatStride,
        opArgs.numBlocks,
        opArgs.isOpBase,
        nullptr,
        nullptr,
        nullptr,
        0U,
        false,
        opArgs.isWrite,
        opArgs.subCommRankLevel,
        opArgs.level0ChannelNumPerRank,
        devBuf};
    FillAivStuckCounter(aivExtraKernelArgsLargeByPtr, stuckCounter);
    // 下发argsType随链路推导: URMA走其by-ptr入口, 其余走常规by-ptr入口(两入口同.o, funcKey区分)
    KernelArgsType byPtrArgsType = (opArgs.argsType == KernelArgsType::ARGS_TYPE_URMA) ?
                                       KernelArgsType::ARGS_TYPE_URMA_LARGE_RANK_BY_PTR :
                                       KernelArgsType::ARGS_TYPE_LARGE_RANK_BY_PTR;
    return ExecuteKernelLaunchInner(
        opArgs, &aivExtraKernelArgsLargeByPtr, sizeof(aivExtraKernelArgsLargeByPtr), byPtrArgsType);
}

// 捕获路径下发: 每算子独占一次性pinned槽(线性追加, 永不复用), 无事件/record/Query。
// 捕获的[H2D, kernel]按流序录为图节点, 任意次replay: H2D重读hostPinned(内容稳定)→devBuf,
// 同流串行保证kernel读到自己的表
static HcclResult LaunchAivAllToAllVCapture(const AivOpArgs& opArgs, const OpCounterInfo& stuckCounter)
{
    AivCapturePool* pool = nullptr;
    unique_lock<mutex> poolLock;
    CHK_RET(AcquireAivCapturePool(opArgs.hcclComm, opArgs.stream, opArgs.rankSize, pool, poolLock));
    u32 slotIdx = static_cast<u32>(pool->oneShotSlots.size());
    void* hostPinned = nullptr;
    CHK_RET(AppendAivCaptureSlotLocked(*pool, opArgs.hcclComm, hostPinned));
    // DFX: 捕获态逐算子显示新槽与池内槽总数, 观测槽线性增长与泄漏
    HCCL_INFO(
        "[LaunchAivAllToAllVCapture] comm[%p] stream[%p] newSlot[%u] hostPinned[%p] totalSlots[%zu].", opArgs.hcclComm,
        opArgs.stream, slotIdx, hostPinned, pool->oneShotSlots.size());
    CHK_RET(CopyAivAllToAllVTables(
        static_cast<u8*>(hostPinned), pool->tableSize, slotIdx, opArgs, "LaunchAivAllToAllVCapture"));
    // 同流异步H2D到捕获池devBuf(launch前, 流内序保证表就绪)。失败=任务未入队, 一次性槽随comm销毁回收
    aclError aclRet = aclrtMemcpyAsync(
        pool->devBuf, pool->tableSize, hostPinned, pool->tableSize, ACL_MEMCPY_HOST_TO_DEVICE, opArgs.stream);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR(
            "[LaunchAivAllToAllVCapture] comm[%p] stream[%p] slot[%u] memcpy async H2D failed, ret[%d].",
            opArgs.hcclComm, opArgs.stream, slotIdx, aclRet),
        HCCL_E_RUNTIME);
    CHK_RET(ExecuteAivAllToAllVByPtrKernel(opArgs, stuckCounter, pool->devBuf));
    return HCCL_SUCCESS;
}

// AllToAllV混合链下发(rankSize>阈值), 步骤序不可颠倒:
//   取槽 → 复用协调 → 四段表拷入槽hostPinned → 同流异步H2D并record完成事件 → launch
// 不变量: 先协调后拷贝(hostPinned覆写前必等其上轮拷贝事件); 拷贝在launch前(同流序保证表就绪);
//         record紧随拷贝入队(失败=拷贝在飞无完成信号, 置broken, 唯一不可判定态);
//         devBuf单表安全=同流串行(每流一环, 池定义处注释)。
// 捕获态分流至捕获池(与eager环资源完全隔离): 捕获期流任务不执行、record被录为图action,
// 槽复用/Query/Sync在捕获态均不可行(报错/死锁/污染未来replay), 见AivCapturePool注释。
static HcclResult LaunchAivAlltoAllVMixed(const AivOpArgs& opArgs, const OpCounterInfo& stuckCounter)
{
    // DFX: 逐算子打印捕获态判定值, 定位"期望捕获却走eager环"类问题(仅大规格AllToAllV混合链会走到此)
    HCCL_INFO(
        "[LaunchAivAlltoAllVMixed] comm[%p] stream[%p] isCapture[%d].", opArgs.hcclComm, opArgs.stream,
        static_cast<int>(opArgs.isCapture));
    if (opArgs.isCapture) {
        return LaunchAivAllToAllVCapture(opArgs, stuckCounter);
    }
    AivArgsRing* ring = nullptr;
    unique_lock<mutex> ringLock;
    CHK_RET(AcquireAivArgsRing(opArgs.hcclComm, opArgs.stream, opArgs.rankSize, opArgs.isGeGraphMode, ring, ringLock));
    // 取槽推进(ring锁内): 分配序==任务入队序
    u32 slotIdx = ring->cursor;
    AivArgsSlot& slot = ring->slots[slotIdx];
    ring->cursor = (ring->cursor + 1) % AIV_ARGS_RING_SIZE;
    // 复用协调(先协调后拷贝: 绝不写in-use buffer)
    CHK_RET(EnsureAivArgsSlotReusable(slot, opArgs.hcclComm, slotIdx));
    // 四段表拷入槽hostPinned。失败: everUsed不置, 槽下轮直接复用
    CHK_RET(CopyAivAllToAllVTables(
        static_cast<u8*>(slot.hostPinned), ring->tableSize, slotIdx, opArgs, "LaunchAivAlltoAllVMixed"));
    // 同流异步H2D到devBuf单表(在launch前, 流内序保证表就绪)。失败=任务未入队, 槽可复用
    aclError aclRet = aclrtMemcpyAsync(
        ring->devBuf, ring->tableSize, slot.hostPinned, ring->tableSize, ACL_MEMCPY_HOST_TO_DEVICE, opArgs.stream);
    CHK_PRT_RET(
        aclRet != ACL_SUCCESS,
        HCCL_ERROR(
            "[LaunchAivAlltoAllVMixed] comm[%p] stream[%p] slot[%u] memcpy async H2D failed, ret[%d].", opArgs.hcclComm,
            opArgs.stream, slotIdx, aclRet),
        HCCL_E_RUNTIME);
    // record紧随拷贝入队: 拷贝完成本槽hostPinned即可复用(devBuf单表同流串行保护, 无须等kernel)。
    // 失败=拷贝在飞无完成信号(唯一不可判定态), 置broken永不复用, 本轮不下发
    aclRet = aclrtRecordEvent(slot.ev, opArgs.stream);
    if (aclRet != ACL_SUCCESS) {
        HCCL_ERROR(
            "[LaunchAivAlltoAllVMixed] comm[%p] stream[%p] slot[%u] record event failed, ret[%d], "
            "copy in-flight completion unknown, mark slot broken.",
            opArgs.hcclComm, opArgs.stream, slotIdx, aclRet);
        slot.broken = true;
        return HCCL_E_RUNTIME;
    }
    slot.everUsed = true;
    // launch: 公共标量+表指针
    return ExecuteAivAllToAllVByPtrKernel(opArgs, stuckCounter, ring->devBuf);
}

// Kernel单次调用Launch外部接口
HcclResult ExecuteKernelLaunch(const AivOpArgs& opArgs)
{
    // Recording Logic
    if (g_recordingQueue) {
        AivInstruction ins;
        ins.opArgs = opArgs;
        // 地址归属按 BufferType 判定（见 hccl_aiv_utils.h 的 CalcAivAddrOffset）：
        // 多级算法中间级可能以 output/cclBuffer 为输入/输出，按地址数值大小猜归属会录错偏移；
        // 无法安全判定的指令集置不可缓存，回放退化为完整流程，宁失缓存不回放错误地址
        AivAddrOffsetResult inRes
            = CalcAivAddrOffset(opArgs.inBuffType, opArgs.input, g_baseInputAddr, g_baseOutputAddr);
        AivAddrOffsetResult outRes
            = CalcAivAddrOffset(opArgs.outBuffType, opArgs.output, g_baseInputAddr, g_baseOutputAddr);
        ins.inputOffset = inRes.offset;
        ins.outputOffset = outRes.offset;
        if (!inRes.cacheable || !outRes.cacheable) {
            if (!g_recordingUncacheable) {
                HCCL_WARNING(
                    "[ExecuteKernelLaunch] cmdType[%d] inBuffType[%d] outBuffType[%d] cannot resolve addr origin "
                    "(input addr[%llu] baseIn[%llu] baseOut[%llu], output addr[%llu]), this op will not be cached.",
                    static_cast<int>(opArgs.cmdType), static_cast<int>(opArgs.inBuffType),
                    static_cast<int>(opArgs.outBuffType), opArgs.input, g_baseInputAddr, g_baseOutputAddr,
                    opArgs.output);
            }
            g_recordingUncacheable = true;
        }
        g_recordingQueue->push_back(ins);

        if (g_recordOnlyMode) {
            return HCCL_SUCCESS;
        }
    }

    OpCounterInfo stuckCounter = {};
    (void)GetStuckDetectCounterInfo(opArgs.hcclComm, stuckCounter);

    if (opArgs.cmdType == HcclCMDType::HCCL_CMD_ALLTOALLV) {
        // 混合传参判据(与构参/回放处同式): URMA按其专属阈值, 其余按常规阈值
        bool byPtrArgs = (opArgs.argsType == KernelArgsType::ARGS_TYPE_URMA) ?
                             (opArgs.rankSize > AIV_URMA_ALLTOALLV_LARGE_BY_PTR_THRESHOLD) :
                             (opArgs.rankSize > AIV_ALLTOALLV_LARGE_BY_PTR_THRESHOLD);
        if (byPtrArgs) {
            CHK_RET(LaunchAivAlltoAllVMixed(opArgs, stuckCounter));
        } else if (opArgs.rankSize <= MAX_RANK_SIZE_V) {
            AivExtraKernelArgs aivExtraKernelArgs{
                opArgs.buffersIn,
                opArgs.input,
                opArgs.output,
                opArgs.rank,
                opArgs.sendRecvRemoteRank,
                opArgs.rankSize,
                opArgs.count,
                opArgs.dataType,
                opArgs.op,
                opArgs.root,
                opArgs.sliceId,
                opArgs.inputSliceStride,
                opArgs.outputSliceStride,
                opArgs.repeatNum,
                opArgs.inputRepeatStride,
                opArgs.outputRepeatStride,
                opArgs.numBlocks,
                opArgs.isOpBase,
                nullptr,
                nullptr,
                nullptr,
                0U,
                false,
                opArgs.isWrite,
                opArgs.subCommRankLevel,
                opArgs.level0ChannelNumPerRank,
                &opArgs.extraArgs};
            FillAivStuckCounter(aivExtraKernelArgs, stuckCounter);
            CHK_RET(ExecuteKernelLaunchInner(opArgs, &aivExtraKernelArgs, sizeof(aivExtraKernelArgs), opArgs.argsType));
        } else {
            AivExtraKernelArgsLarge aivExtraKernelArgsLarge{
                opArgs.buffersIn,
                opArgs.input,
                opArgs.output,
                opArgs.rank,
                opArgs.sendRecvRemoteRank,
                opArgs.rankSize,
                opArgs.count,
                opArgs.dataType,
                opArgs.op,
                opArgs.root,
                opArgs.sliceId,
                opArgs.inputSliceStride,
                opArgs.outputSliceStride,
                opArgs.repeatNum,
                opArgs.inputRepeatStride,
                opArgs.outputRepeatStride,
                opArgs.numBlocks,
                opArgs.isOpBase,
                nullptr,
                nullptr,
                nullptr,
                0U,
                false,
                opArgs.isWrite,
                opArgs.subCommRankLevel,
                opArgs.level0ChannelNumPerRank,
                &opArgs.extraArgsLarge};
            FillAivStuckCounter(aivExtraKernelArgsLarge, stuckCounter);
            // URMA算法仅支持到256 rank(注册上限MAX_RANK_SIZE_V), 大规格路径只有非URMA kernel
            CHK_PRT_RET(
                opArgs.argsType == KernelArgsType::ARGS_TYPE_URMA,
                HCCL_ERROR(
                    "[ExecuteKernelLaunch] URMA alltoallv not support rankSize[%u] > %u.", opArgs.rankSize,
                    MAX_RANK_SIZE_V),
                HCCL_E_INTERNAL);
            CHK_RET(ExecuteKernelLaunchInner(
                opArgs, &aivExtraKernelArgsLarge, sizeof(aivExtraKernelArgsLarge),
                KernelArgsType::ARGS_TYPE_LARGE_RANK));
        }
    } else if (opArgs.cmdType == HcclCMDType::HCCL_CMD_BATCH_SEND_RECV) {
        // batch_send_recv 应使用独立的入口 ExecuteKernelLaunchBsr
        HCCL_ERROR(
            "[ExecuteKernelLaunch] cmdType[%d] must use ExecuteKernelLaunchBsr.", static_cast<int>(opArgs.cmdType));
        return HCCL_E_INTERNAL;
    } else {
        AivKernelArgs aivKernelArgs{
            opArgs.buffersIn,
            opArgs.input,
            opArgs.output,
            opArgs.rank,
            opArgs.sendRecvRemoteRank,
            opArgs.rankSize,
            opArgs.count,
            opArgs.dataType,
            opArgs.op,
            opArgs.root,
            opArgs.sliceId,
            opArgs.inputSliceStride,
            opArgs.outputSliceStride,
            opArgs.repeatNum,
            opArgs.inputRepeatStride,
            opArgs.outputRepeatStride,
            opArgs.numBlocks,
            opArgs.isOpBase,
            nullptr,
            nullptr,
            nullptr,
            0U,
            false,
            opArgs.isWrite,
            opArgs.subCommRankLevel,
            opArgs.level0ChannelNumPerRank};
        FillAivStuckCounter(aivKernelArgs, stuckCounter);
        CHK_RET(ExecuteKernelLaunchInner(opArgs, &aivKernelArgs, sizeof(aivKernelArgs), opArgs.argsType));
    }
    return HCCL_SUCCESS;
}

// BatchSendRecv 专用 launch 入口：任务表由 BSR 模板持有、按引用传入。
HcclResult ExecuteKernelLaunchBsr(const AivOpArgs& opArgs, const ExtraArgsBsr& extraArgsBsr)
{
    CHK_PRT_RET(
        g_recordingQueue != nullptr,
        HCCL_ERROR("[ExecuteKernelLaunchBsr] BSR can not be recorded, check IsAivCacheSupported and "
                   "HcclSelectAlgGraphMode."),
        HCCL_E_INTERNAL);

    OpCounterInfo stuckCounter = {};
    (void)GetStuckDetectCounterInfo(opArgs.hcclComm, stuckCounter); // 与通用入口一致：每次 launch 统一取址
    AivBsrKernelArgs aivBsrKernelArgs{
        opArgs.buffersIn,
        opArgs.input,
        opArgs.output,
        opArgs.rank,
        opArgs.sendRecvRemoteRank,
        opArgs.rankSize,
        opArgs.count,
        opArgs.dataType,
        opArgs.op,
        opArgs.root,
        opArgs.sliceId,
        opArgs.inputSliceStride,
        opArgs.outputSliceStride,
        opArgs.repeatNum,
        opArgs.inputRepeatStride,
        opArgs.outputRepeatStride,
        opArgs.numBlocks,
        opArgs.isOpBase,
        reinterpret_cast<void*>(stuckCounter.headCountMem),
        reinterpret_cast<void*>(stuckCounter.tailCountMem),
        reinterpret_cast<void*>(stuckCounter.addOneMem),
        stuckCounter.memSize,
        stuckCounter.isEnableCounter,
        &extraArgsBsr,
        opArgs.isWrite,
        opArgs.subCommRankLevel,
        opArgs.level0ChannelNumPerRank};
    CHK_RET(ExecuteKernelLaunchInner(opArgs, &aivBsrKernelArgs, sizeof(aivBsrKernelArgs), opArgs.argsType));
    return HCCL_SUCCESS;
}

} // namespace ops_hccl

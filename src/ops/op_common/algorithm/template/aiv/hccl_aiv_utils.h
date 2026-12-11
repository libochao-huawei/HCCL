/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_AIV_UTILS_H
#define HCCL_AIV_UTILS_H

#include "string"
#include <array>
#include <cstddef>
#include <memory>
#include <mutex>
#include <type_traits>
#include "hccl_types.h"
#include "acl/acl_rt.h"
#include "alg_param.h"
#include "template_utils.h"

namespace ops_hccl {
constexpr u32 MAX_RANK_SIZE_V = 256;               // 注意要和device侧的一致
constexpr u32 MAX_RANK_SIZE = 1024;                // 对端对称 VA 数组容量，注意要和device侧的一致
constexpr u32 MAX_RANK_SIZE_V_LARGE = 768;         // 注意要和device侧的一致
constexpr u32 AIV_URMA_ALLTOALLV_GROUP_SIZE = 32U; // 注意要和device侧的一致
// AllToAllV家族selector准入上限: >768全依赖混合链(表变长无硬上限), 1024=当前支持上限
constexpr u32 AIV_ALLTOALLV_MAX_RANK_SIZE = 1024;

// AllToAllV混合传参阈值: rankSize超过此值走混合链(构参/回放/分流三处统一使用),
// 取按值通路(Large)的容量上限
constexpr u32 AIV_ALLTOALLV_LARGE_BY_PTR_THRESHOLD = MAX_RANK_SIZE_V_LARGE;

// URMA AllToAllV混合传参阈值: rankSize超过此值走混合链
constexpr u32 AIV_URMA_ALLTOALLV_LARGE_BY_PTR_THRESHOLD = 128U;

constexpr u32 AIV_TAG_ADDR_OFFSET = 16 * 1024;
constexpr u64 AIV_SYM_PEER_OUT_ADDR_OFFSET = 8 * 1024; // 注意要和device侧的一致
constexpr u64 AIV_SYM_PEER_IN_ADDR_OFFSET = 24 * 1024; // 注意要和device侧的一致
constexpr u32 AIV_TOPO_ADDR_OFFSET = 32 * 1024;
constexpr u32 AIV_TOPO_BUFF_LEN = 8 * 1024;
constexpr u32 AIV_FLAG_ADDR_OFFSET = 1 * 1024 * 1024;
constexpr u32 AIV_FLAG_CLEAR_OFFSET = 512 * 1024;
constexpr u32 AIV_FLAG_AREA_SIZE = 1000 * 1024;
constexpr u32 AIV_TAG_BUFF_LEN = 65 * 1024 * 1024;
constexpr u32 AIV_MAX_CCL_LOOP_NUM = 16;

// AIV_URMA 内存布局常量（host 侧）
constexpr u32 AIV_URMA_HANDLE_ADDR_OFFSET = 32 * 1024;             // 32KB
constexpr u32 AIV_URMA_SUBCOMM_RANKS_START_OFFSET = 256 * 1024;    // 256KB
constexpr u32 AIV_URMA_SUBCOMM_RANKS_PER_LEVEL_BYTES = 16 * 1024;  // 每级 16KB
constexpr u32 AIV_URMA_SUBCOMM_RANKS_AREA_END = 512 * 1024;        // 512KB（TAG 区起始）
constexpr u32 AIV_URMA_OUTPUT_ADDR_SLOT_OFFSET = 50 * 1024 * 1024; // 50MB
constexpr u32 MAX_CHANNELS_PER_RANK = 8;                           // 每对端最大 channel 数

// URMA channel 信息结构体（POD，Host 和 device 侧各定义一份，布局需一致）
struct AivUrmaChannelInfo {
    u32 rankSize = 0;
    u32 channelsPerRank[MAX_RANK_SIZE] = {};
    u64 channelHandle[MAX_RANK_SIZE * MAX_CHANNELS_PER_RANK] = {};
    u32 portNum[MAX_RANK_SIZE * MAX_CHANNELS_PER_RANK] = {};
};

constexpr u32 AIV_ATTRNUM_THREE = 3;

constexpr u32 AIV_CACHE_CTX_TAG_MAX_LENGTH = 64;
constexpr u32 AIV_CACHE_INDEX_MAX_ENTRY = 8192;
constexpr u32 AIV_CACHE_INDEX_CLEAR_PERCENT = 20;
constexpr u64 FNV_OFFSET_BASIS = 14695981039346656037ULL;
constexpr u64 FNV_PRIME = 1099511628211ULL;
constexpr char AIV_CACHE_INDEX_CTX_TAG[] = "AivCacheIndex";

enum class KernelArgsType {
    ARGS_TYPE_SERVER = 0, // kernel参数为单机内
    ARGS_TYPE_TWO_SHOT = 1,
    ARGS_TYPE_URMA = 2,
    ARGS_TYPE_LARGE_RANK = 3,             // kernel参数为大规格(768 rank)ExtraArgs
    ARGS_TYPE_LARGE_RANK_BY_PTR = 4,      // kernel参数为大规格(>768 rank)混合传参：公共标量+表单指针
    ARGS_TYPE_URMA_LARGE_RANK_BY_PTR = 5, // URMA混合传参：公共标量+表单指针
    ARGS_TYPE_DEFAULT
};

using AivKernelInfo = struct AivKernelInfoDef {
    const char* kernelName;
    HcclDataType dataType;
    KernelArgsType argsType;

    AivKernelInfoDef(
        const char* kernelName, HcclDataType dataType, KernelArgsType argsType = KernelArgsType::ARGS_TYPE_SERVER)
        : kernelName(kernelName),
          dataType(dataType),
          argsType(argsType)
    {}
};

// 非均匀算子AlltoAllV/AlltoAllVC/AllGatherV/ReduceScatterV需要的额外参数信息，A3场景
struct ExtraArgs {
    u64 sendCounts[MAX_RANK_SIZE_V] = {};
    u64 sendDispls[MAX_RANK_SIZE_V] = {};
    u64 recvCounts[MAX_RANK_SIZE_V] = {};
    u64 recvDispls[MAX_RANK_SIZE_V] = {};
};

// BatchSendRecv 单次 kernel 下发的最大任务条数，必须与 device 侧 BATCH_SEND_RECV_ITEM_MAX 一致：
// 2*rankSize*itemCapPerPair 在 rankSize<=256 时恰好取到上界 512，没有余量。
constexpr u32 AIV_BSR_ITEM_MAX = 512;

// 跨 rank 任务的私有视图，与 device 侧 AivBatchSendRecv::AivBsrPeerView 逐字段对应。
// 单独定义而不是匿名 struct：便于对 sizeof 做断言，也避开 -Wpedantic 对匿名 struct 的告警。
struct AivBsrPeerViewArgs {
    u32 cclOffset;  // @0 相对 CCL buffer base 的偏移（< rankSize*bucketCap <= 256MB）
    u16 remoteRank; // @4 对端 rank（< rankSize <= 256，u16 足够）
    u16 peerRsv;    // @6 显式占位，使视图恰好 8B
};

// 单条任务 24B：byteCount/cclOffset 用 u32 的前提是 host 把中转容量 clamp 到 256MB 再按 rankSize 分桶，
// 放开该上限须同步改回 u64；512 条占 12KB，加公共入参约 12.2KB，远低于 28000B 预算。
struct AivBsrItemArgs {
    u64 bufAddr;     // @0  本地数据地址（send/self_send: 源地址；recv/self_recv: 目的地址）
    u32 byteCount;   // @8  本片需要搬运的字节数（<= bucketCap）
    u16 sliceIdx;    // @12 本轮内该 pair 的片序号 [0, itemCapPerPair)，收发两侧一致
    u8 sendRecvType; // @14 0: send, 1: recv, 2: self_send, 3: self_recv
    u8 rsv;          // @15
    // 两种互斥视图，由 sendRecvType 决定取哪一个：SELF_SEND 取 dstAddr，SEND/RECV 取 peer，
    // SELF_RECV 两个都不读。device 侧读之前必须先判类型，因此这里填错视图不会被静默掩盖成零值。
    union {
        u64 dstAddr;             // @16 仅 SELF_SEND：本卡目的地址
        AivBsrPeerViewArgs peer; // @16 仅 SEND/RECV：桶位 + 对端 rank
    };
};

struct ExtraArgsBsr {
    u64 itemNum = 0;
    // 每对端在 flag 信箱预留的格数（= itemCapPerPair）：保证 rankSize*flagBlock <= 256，远低于 32768 格。
    u64 flagBlock = 0;
    AivBsrItemArgs items[AIV_BSR_ITEM_MAX] = {};
};

static_assert(sizeof(AivBsrPeerViewArgs) == 8, "AivBsrPeerViewArgs must be 8B to union with dstAddr");
static_assert(sizeof(AivBsrItemArgs) == 24, "AivBsrItemArgs layout must match device side AivBsrItem");
// 偏移钉死：只比 sizeof 挡不住"两字段互换、总大小不变"。union 内成员属 conditionally-supported，
// 不对其断言，起点与宽度由下面两条（sendRecvType 在 14、总长 24）间接锁死。
static_assert(
    offsetof(AivBsrItemArgs, bufAddr) == 0 && offsetof(AivBsrItemArgs, byteCount) == 8,
    "AivBsrItemArgs bufAddr/byteCount offsets must match device side AivBsrItem");
static_assert(
    offsetof(AivBsrItemArgs, sliceIdx) == 12 && offsetof(AivBsrItemArgs, sendRecvType) == 14,
    "AivBsrItemArgs sliceIdx/sendRecvType offsets must match device side AivBsrItem");
static_assert(
    sizeof(ExtraArgsBsr) == 2 * sizeof(u64) + sizeof(AivBsrItemArgs) * AIV_BSR_ITEM_MAX,
    "ExtraArgsBsr layout must match device side AivBatchSendRecv::ExtraArgsBsr");

static_assert(
    sizeof(ExtraArgsBsr) == 12304, "ExtraArgsBsr ABI size must match device side AivBatchSendRecv::ExtraArgsBsr");

struct ExtraArgsLarge {
    u64 sendCounts[MAX_RANK_SIZE_V_LARGE];
    u64 sendDispls[MAX_RANK_SIZE_V_LARGE];
    u64 recvCounts[MAX_RANK_SIZE_V_LARGE];
    u64 recvDispls[MAX_RANK_SIZE_V_LARGE];
};
// ExtraArgsLarge 与 device 侧(aiv_defines.h)同名结构布局需一致
static_assert(
    sizeof(ExtraArgsLarge) == 4 * MAX_RANK_SIZE_V_LARGE * sizeof(u64),
    "ExtraArgsLarge ABI size must match device side ExtraArgsLarge");
static_assert(
    offsetof(ExtraArgsLarge, sendCounts) == 0
        && offsetof(ExtraArgsLarge, sendDispls) == MAX_RANK_SIZE_V_LARGE * sizeof(u64)
        && offsetof(ExtraArgsLarge, recvCounts) == 2 * MAX_RANK_SIZE_V_LARGE * sizeof(u64)
        && offsetof(ExtraArgsLarge, recvDispls) == 3 * MAX_RANK_SIZE_V_LARGE * sizeof(u64),
    "ExtraArgsLarge field order must match device side ExtraArgsLarge");

// 算子计数信息；三地址跨层同义：OpParam counter*Addr（AICPU）、CCU stuck*Addr
struct OpCounterInfo {
    u64 headCountMem = 0;
    u64 tailCountMem = 0;
    u64 addOneMem = 0;
    u32 memSize = 0;
    bool isEnableCounter = false;
};

// 表示算子属性的参数，相对固定
struct AivOpArgs {
    HcclCMDType cmdType = HcclCMDType::HCCL_CMD_MAX;
    std::string comm = {};
    HcclComm hcclComm = nullptr;
    u32 numBlocks = MAX_NUM_BLOCKS;
    rtStream_t stream = nullptr;
    uint64_t beginTime = 0;
    void* buffersIn = nullptr;
    u64 input = 0;
    u64 output = 0;
    // input/output 地址归属（录制/回放消费，不下发 kernel，分派见本文件 CalcAivAddrOffset/ResolveAivReplayAddr）：
    // 模板从 TemplateDataParams.buffInfo 透传；多级算法中间级可能以 output/cclBuffer 为输入，
    // 回放按该类型选基址还原，地址数值猜归属的方式对多级算法必错
    BufferType inBuffType = BufferType::DEFAULT;
    BufferType outBuffType = BufferType::DEFAULT;
    u32 rank = 0;
    u32 sendRecvRemoteRank = 0;
    u32 rankSize = 0;
    u64 count = 0;
    u64 totalDataCount = 0; // 算子上报dfx的总数据量，与AICPU对齐，不参与kernel launch
    HcclDataType dataType = HcclDataType::HCCL_DATA_TYPE_INT32;
    HcclReduceOp op = HcclReduceOp::HCCL_REDUCE_SUM;
    u32 root = 0;
    u32 sliceId = 0;
    u64 inputSliceStride = 0;
    u64 outputSliceStride = 0;
    u64 repeatNum = 0;
    u64 inputRepeatStride = 0;
    u64 outputRepeatStride = 0;
    bool isOpBase = false;
    bool isGeGraphMode = false; // GE图模式执行(非捕获且OFFLOAD): ring事件建法随首用执行模式定
    bool isCapture = false; // aclgraph捕获态(流捕获探测值): 混合链走捕获池一次性槽, 不触eager环
    ExtraArgs extraArgs = {};
    // 仅alltoallv大规格分支(rankSize>256)使用且该分支写入前先整体赋值ExtraArgsLarge{};
    // 不带默认初始化, 避免所有算子的AivOpArgs构造与指令录制/回放额外清零24KB
    ExtraArgsLarge extraArgsLarge;
    // 仅alltoallv混合链分支(rankSize>阈值)使用: 只存表指针不拷贝, 构造/消费条件同源(同一阈值函数)
    const u64* sendCountsPtr = nullptr;
    const u64* sendDisplsPtr = nullptr;
    const u64* recvCountsPtr = nullptr;
    const u64* recvDisplsPtr = nullptr;
    bool isWrite = false;            // 写语义(write)标记，核函数内部据此走不同分支
    u32 subCommRankLevel = 0;        // 0=框内, 1=跨框
    u32 level0ChannelNumPerRank = 0; // Z轴绕路: 框内level0链路数(0或1)
    AivOpArgs() {};
    KernelArgsType argsType = KernelArgsType::ARGS_TYPE_SERVER;
};

// AIV Cache Definitions
// key 维度不含执行配置档：桶为 comm 级（ctx 按 comm 隔离），同 comm 的展开模式在生命周期内
// 恒定（comm 创建时配置 + 进程级环境变量，无运行期修改路径），该维度不提供区分度；桶内指令
// 集与算法的对应由 selector 决策确定性保证（同 key 输入不变必选同一算法）。
struct AivOpCacheArgs {
    std::string commName;
    u64 count;
    HcclDataType dataType;
    HcclCMDType opType;
    HcclReduceOp reduceOp;
    u32 root;
    u32 numBlocksLimit;

    bool operator<(const AivOpCacheArgs& other) const
    {
        if (commName != other.commName)
            return commName < other.commName;
        if (count != other.count)
            return count < other.count;
        if (dataType != other.dataType)
            return dataType < other.dataType;
        if (opType != other.opType)
            return opType < other.opType;
        if (reduceOp != other.reduceOp)
            return reduceOp < other.reduceOp;
        if (root != other.root)
            return root < other.root;
        return numBlocksLimit < other.numBlocksLimit;
    }
};

// 对称内存签名：只含两侧窗口句柄。设备表存的是「对端窗口基址」，内容只由窗口决定；
// 算子内 buffer 偏移由 kernel 用 (本次 buffer 地址 - 本 rank 表项) 自补，故同一窗口下换切片/offset
// 无需重填设备表（重填是一次固定开销的同步 H2D）。
struct AivSymSign {
    u64 inWin = 0;
    u64 outWin = 0;

    bool operator==(const AivSymSign& other) const { return inWin == other.inWin && outWin == other.outWin; }
};

struct AivCacheCtxHeader {
    u64 keyHash;
    u32 insCount;
    u32 algNameLen;
    u32 symMode; // 1=该指令集在对称模式下录制，replay 必须保持对称模式
    AivSymSign symSign;
    // 后续内存布局: char algName[algNameLen] + AivInstruction[insCount]
};

struct AivCacheIndexCtx {
    u32 head = 0; // 起始位置
    u32 tail = 0; // 尾巴位置
    u32 size = 0; // 当前元素数
    char ctxTags[AIV_CACHE_INDEX_MAX_ENTRY][AIV_CACHE_CTX_TAG_MAX_LENGTH];
};

struct AivInstruction {
    AivOpArgs opArgs;
    u64 inputOffset;
    u64 outputOffset;
};

// 录制期单侧地址归属判定结果：offset 为相对归属基址的字节偏移；
// cacheable=false 表示归属无法安全判定（类型 DEFAULT，或类型与地址矛盾），
// 该指令集不允许进入缓存，回放退化为完整流程。
struct AivAddrOffsetResult {
    u64 offset{0};
    bool cacheable{true};
};

// 录制期：按 BufferType 判定 kernel 单侧地址归属，计算相对外部基址的偏移。
// INPUT/OUTPUT：要求地址不小于对应基址，下溢说明标注与地址矛盾，置不可缓存，
// 不能按地址数值大小猜归属——多级算法中间级会以 output/cclBuffer 为输入；
// HCCL_BUFFER：归属 comm 级内部 buffer（随 comm 申请释放，跨调用稳定），偏移恒 0，
// 回放直接复用录制期绝对地址；
// DEFAULT：归属未知，置不可缓存，宁失缓存不回放出错地址。
inline AivAddrOffsetResult CalcAivAddrOffset(BufferType buffType, u64 addr, u64 baseInput, u64 baseOutput)
{
    AivAddrOffsetResult result;
    switch (buffType) {
        case BufferType::INPUT:
            if (addr >= baseInput) {
                result.offset = addr - baseInput;
            } else {
                result.cacheable = false;
            }
            break;
        case BufferType::OUTPUT:
            if (addr >= baseOutput) {
                result.offset = addr - baseOutput;
            } else {
                result.cacheable = false;
            }
            break;
        case BufferType::HCCL_BUFFER:
            result.offset = 0;
            break;
        default:
            result.offset = 0;
            result.cacheable = false;
            break;
    }
    return result;
}

// 回放期：按 BufferType 以本次调用的外部基址还原地址。
// INPUT：本次 input 基址 + 录制偏移；OUTPUT：本次 output 基址 + 录制偏移
// （两侧各自独立分派，Broadcast 的落点在 input buffer、outBuffType 标 INPUT 属正常路径）；
// HCCL_BUFFER：录制期绝对地址原样复用；其余类型不可缓存指令不应存在，返回错误。
inline HcclResult
ResolveAivReplayAddr(BufferType buffType, u64 baseInput, u64 baseOutput, u64 offset, u64 recordedAddr, u64& newAddr)
{
    switch (buffType) {
        case BufferType::INPUT:
            newAddr = baseInput + offset;
            return HCCL_SUCCESS;
        case BufferType::OUTPUT:
            newAddr = baseOutput + offset;
            return HCCL_SUCCESS;
        case BufferType::HCCL_BUFFER:
            newAddr = recordedAddr;
            return HCCL_SUCCESS;
        default:
            return HCCL_E_INTERNAL;
    }
}

using InsQueue = std::vector<AivInstruction>;

extern thread_local std::shared_ptr<InsQueue> g_recordingQueue;
extern thread_local bool g_recordOnlyMode;
extern thread_local u64 g_baseInputAddr;
extern thread_local u64 g_baseOutputAddr;
// 录制会话不可缓存标记：录制点发现地址归属无法安全判定（类型 DEFAULT 或标注与地址矛盾）时置位，
// StoreAivCacheCtx 拒绝落库并告警；每个录制会话开始时复位
extern thread_local bool g_recordingUncacheable;
extern thread_local HcclComm g_aivCurrentComm;
extern thread_local std::string g_aivCurrentCommName;

// AIV 录制会话 RAII 守卫：Start 后无论正常返回、CHK_RET 早退还是异常退出，析构统一复位全部录制态，
// 防止 thread_local 跨会话残留（recordOnlyMode 残留会导致本线程后续算子只录不下发）。
// 会话不可重入：录制入口（ExecuteAivCacheLogic / RecordAivOpArgsGraphMode）互不嵌套。
class AivRecordingSessionGuard {
public:
    AivRecordingSessionGuard() = default;
    ~AivRecordingSessionGuard()
    {
        if (started_) {
            g_recordingQueue = nullptr;
            g_baseInputAddr = 0;
            g_baseOutputAddr = 0;
            g_recordOnlyMode = false;
            g_recordingUncacheable = false;
        }
    }
    AivRecordingSessionGuard(const AivRecordingSessionGuard&) = delete;
    AivRecordingSessionGuard& operator=(const AivRecordingSessionGuard&) = delete;

    void Start(u64 baseInputAddr, u64 baseOutputAddr, bool recordOnly = false)
    {
        g_recordingQueue = std::make_shared<InsQueue>();
        g_baseInputAddr = baseInputAddr;
        g_baseOutputAddr = baseOutputAddr;
        g_recordOnlyMode = recordOnly;
        g_recordingUncacheable = false;
        started_ = true;
    }

private:
    bool started_ = false;
};

using AivSuperKernelArgs = struct AivSuperKernelArgsDef {
    const void* buffersIn = nullptr; // 注册的CCLIN地址，所有卡可访问
    u64 rank{};
    u64 rankSize{};
    u64 len{};
    u64 dataType{};
    u64 unitSize{};
    u64 reduceOp{};
    u64 numBlocks{};
    s64 tag{}; // 第几次调用，定时重置成1
    s64 clearEnable{};
    uint64_t inputSliceStride{};
    uint64_t outputSliceStride{};
    uint64_t repeatNum{};
    uint64_t inputRepeatStride{};
    uint64_t outputRepeatStride{};
    u64 input{};
    u64 output{};
    u64 cclBufferSize{};
    // 卡死检测计数字段（须与 device 侧 AivSuperKernelArgsDef 布局一致）
    const void* headCountMem = nullptr;
    const void* tailCountMem = nullptr;
    const void* addOneMem = nullptr;
    u32 counterMemSize{};
    u32 isEnableCounter{};
    AivSuperKernelArgsDef(
        u64 input, u64 output, u32 rank, u32 rankSize, u64 len, u32 dataType, u64 unitSize, u32 reduceOp,
        u32 numBlocks = 0, s32 tag = 0, bool clearEnable = true, uint64_t inputSliceStride = 0,
        uint64_t outputSliceStride = 0, uint64_t repeatNum = 0, uint64_t inputRepeatStride = 0,
        uint64_t outputRepeatStride = 0, u64 cclBufferSize = 0)
        : rank(rank),
          rankSize(rankSize),
          len(len),
          dataType(dataType),
          unitSize(unitSize),
          reduceOp(reduceOp),
          numBlocks(numBlocks),
          tag(tag),
          clearEnable(clearEnable),
          inputSliceStride(inputSliceStride),
          outputSliceStride(outputSliceStride),
          repeatNum(repeatNum),
          inputRepeatStride(inputRepeatStride),
          outputRepeatStride(outputRepeatStride),
          input(input),
          output(output),
          cclBufferSize(cclBufferSize)
    {}
    AivSuperKernelArgsDef() {}
};

// 与 device 侧 aiv_defines.h 的同名结构体逐字节对齐：偏移错位时编译期报错，避免 host 误填计数槽字段
static_assert(
    offsetof(AivSuperKernelArgsDef, headCountMem) == 144,
    "host AivSuperKernelArgsDef::headCountMem offset must be 144 to match device layout");
static_assert(
    offsetof(AivSuperKernelArgsDef, isEnableCounter) == 172,
    "host AivSuperKernelArgsDef::isEnableCounter offset must be 172 to match device layout");

static_assert(
    std::is_same<decltype(AivSuperKernelArgsDef::isEnableCounter), u32>::value,
    "host AivSuperKernelArgsDef::isEnableCounter must be uint32_t to match device layout");

HcclResult RegisterKernel();

HcclResult UnRegisterAivKernel();

HcclResult ExecuteKernelLaunchInner(const AivOpArgs& opArgs, void* args, u32 argsSize, KernelArgsType argsType);

HcclResult ExecuteKernelLaunch(const AivOpArgs& opArgs);

// BatchSendRecv 专用 launch 入口：入参多一份 12KB 任务表（AivBsrKernelArgs），只有 BSR 需要，
// 故不塞进通用入口。extraArgsBsr 由调用方持有，必须在本次 launch 期间存活。
HcclResult ExecuteKernelLaunchBsr(const AivOpArgs& opArgs, const ExtraArgsBsr& extraArgsBsr);

void ProcessAivExceptionCallBack(aclrtExceptionInfo* exceptionInfo);

u64 CalcAivCacheKeyHash(const AivOpCacheArgs& cacheKey);

HcclResult BuildAivCacheCtxTag(u64 keyHash, std::string& ctxTag);

HcclResult GetOrCreateAivCacheIndexCtx(HcclComm comm, AivCacheIndexCtx** indexCtx);

HcclResult EvictAivCacheIfNeeded(HcclComm comm, AivCacheIndexCtx* indexCtx);

// Hold this mutex from cache lookup until all replay reads of the returned context finish.
std::mutex& GetAivCacheMutex();

HcclResult LookupAivCacheCtx(
    HcclComm comm, const std::string& ctxTag, u64 keyHash, bool& cacheHit, std::string& algName,
    AivInstruction*& instructions, u32& insCount, u32& symMode, AivSymSign& symSign);

HcclResult ReplayAivInstructions(const AivInstruction* instructions, u32 insCount, OpParam& param);

HcclResult ReplayAivInstructionsV(const AivInstruction* instructions, u32 insCount, OpParam& param);

HcclResult StoreAivCacheCtx(
    HcclComm comm, const std::string& ctxTag, u64 keyHash, const std::string& algName, AivCacheIndexCtx* indexCtx,
    u32 symMode, const AivSymSign& symSign);

// 对端对称 VA 数组的设备侧内容：与最近一次写表签名一致时可跳过写表，否则需按该签名重填。
bool IsAivSymPeerTableFilled(const void* commInfo, const AivSymSign& sign);

void RecordAivSymPeerTable(const void* commInfo, const AivSymSign& sign);

HcclResult ClearAivTagCb(HcclComm comm, HcclCommStatePhase state, void* userPtr);

} // namespace ops_hccl

#endif // HCCL_AIV_UTILS_H

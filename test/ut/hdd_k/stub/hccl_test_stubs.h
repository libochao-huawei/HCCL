/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCL_HDD_K_TEST_STUBS_H
#define HCCL_HDD_K_TEST_STUBS_H

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#define HCCL_INFO(...) ((void)0)
#define HCCL_DEBUG(...) ((void)0)
#define HCCL_WARNING(...) ((void)0)
#define HCCL_ERROR(...) ((void)0)
#define CHK_RET(expr)               \
    do {                            \
        const auto result = (expr); \
        if (result != HCCL_SUCCESS) \
            return result;          \
    } while (false)
#define CHK_PRT_RET(condition, message, result) \
    do {                                        \
        if (condition)                          \
            return result;                      \
    } while (false)
#define REGISTER_EXEC_V2(type, name, executor, topo, temp) \
    InsCollAlgBase* Create##name() { return new executor<topo, temp>(); }
// Compile the host registration body and expose its callbacks without a global registry.
#define REGISTER_ALG_ATTRS(name, ...) \
    AlgAttrs Get##name##Attrs()       \
    {                                 \
        AlgAttrs a{};                 \
        auto& topo = a.topo;          \
        auto& op = a.op;              \
        __VA_ARGS__;                  \
        return a;                     \
    }

namespace ops_hccl {
using u8 = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;
using ThreadHandle = uint64_t;
using HcclComm = void*;
constexpr u32 INVALID_VALUE_RANKID = UINT32_MAX;
constexpr u64 HCCL_MIN_SLICE_ALIGN = 32;
enum HcclResult { HCCL_SUCCESS, HCCL_E_PARA, HCCL_E_INTERNAL, HCCL_E_NOT_SUPPORT };
enum HcclDataType { HCCL_DATA_TYPE_INT32, HCCL_DATA_TYPE_INT64, HCCL_DATA_TYPE_UINT64, HCCL_DATA_TYPE_FP64 };
enum HcclReduceOp { HCCL_REDUCE_SUM, HCCL_REDUCE_MIN, HCCL_REDUCE_MAX };
constexpr u32 DATATYPE_SIZE_TABLE[] = {sizeof(int32_t), sizeof(int64_t), sizeof(uint64_t), sizeof(double)};
enum class BufferType { INPUT, OUTPUT, HCCL_BUFFER, DEFAULT };
enum class CommTopo { COMM_TOPO_1DMESH, COMM_TOPO_CLOS };
enum class CommProtocol { COMM_PROTOCOL_RESERVED, COMM_PROTOCOL_UB_CTP, COMM_PROTOCOL_PCIE };
enum class EngineType { AICPU };
enum class OpExecuteConfig { DEFAULT, HOSTCPU_TS, AICPU_TS };
enum class OpMode { OFFLOAD, OPBASE };
enum class CostAggMode { SUM };
enum class DeterministicEnableLevel { DETERMINISTIC_DISABLE, DETERMINISTIC_ENABLE, DETERMINISTIC_STRICT };
struct HcclMem {
    void* addr = nullptr;
    u64 size = 0;
};
struct ChannelInfo {
    HcclMem remoteCclMem;
    CommProtocol protocol = CommProtocol::COMM_PROTOCOL_RESERVED;
    u32 remoteRank = INVALID_VALUE_RANKID;
};
struct HcclChannelDesc {
    u32 remoteRank = INVALID_VALUE_RANKID;
};
struct TopoInfoWithNetLayerDetails {
    u32 userRank = 0;
    u32 userRankSize = 1;
    bool isPod = false;
    bool level0PcieMix = false;
};
struct OpParam {
    void* inputPtr = nullptr;
    void* outputPtr = nullptr;
    u64 inputSize = 0;
    u64 outputSize = 0;
    HcclReduceOp reduceType = HCCL_REDUCE_SUM;
    OpExecuteConfig opExecuteConfig = OpExecuteConfig::DEFAULT;
    OpMode opMode = OpMode::OFFLOAD;
    bool supportSymmetricMemory = false;
    struct {
        u64 count = 0;
        HcclDataType dataType = HCCL_DATA_TYPE_INT32;
    } DataDes;
};
enum class AlgoType : u8 { NHR };
constexpr u8 LEVEL0_TOPO_CLOS = 0x01;
constexpr u8 LEVEL0_TOPO_MESH_1D = 0x02;
constexpr u8 LEVEL0_TOPO_MESH_1D_CLOS = 0x04;
static const std::set<HcclDataType> UNSUPPORTED_64BIT
    = {HCCL_DATA_TYPE_INT64, HCCL_DATA_TYPE_UINT64, HCCL_DATA_TYPE_FP64};
struct AlgAttrs {
    OpExecuteConfig engine = OpExecuteConfig::DEFAULT;
    std::vector<AlgoType> algoTypes;
    struct {
        u8 supportLevel0Topos = LEVEL0_TOPO_MESH_1D;
        bool isSupportLevel1Nhr = false;
        bool isSupportLevel0PcieMix = false;
        std::function<bool(const TopoInfoWithNetLayerDetails*)> topoCustomCheck = nullptr;
    } topo;
    struct {
        bool isSupportProd = true;
        std::set<HcclDataType> unsupportedDataTypes = {};
        std::function<bool(const OpParam&, const TopoInfoWithNetLayerDetails*)> opPriorityCheck = nullptr;
    } op;
};
struct BuffInfo {
    void* inputPtr = nullptr;
    void* outputPtr = nullptr;
    HcclMem hcclBuff;
    BufferType inBuffType = BufferType::INPUT;
    BufferType outBuffType = BufferType::OUTPUT;
    BufferType hcclBuffType = BufferType::HCCL_BUFFER;
    u64 inputSize = 0, outputSize = 0, inBuffBaseOff = 0, outBuffBaseOff = 0, hcclBuffBaseOff = 0;
};
struct TemplateDataParams {
    BuffInfo buffInfo;
    u64 count = 0, sliceSize = 0, tailSize = 0, repeatNum = 0;
    u64 inputRepeatStride = 0, outputRepeatStride = 0, inputSliceStride = 0, outputSliceStride = 0;
    bool enableRemoteMemAccess = false;
};
struct TemplateResource {
    std::map<u32, std::vector<ChannelInfo>> channels;
    std::vector<ThreadHandle> threads;
};
struct AlgResourceRequest {
    u32 slaveThreadNum = 0, notifyNumOnMainThread = 0;
    std::vector<u32> notifyNumPerThread;
    std::vector<std::vector<HcclChannelDesc>> channels;
};
struct CostModelParam {
    float A = 0, B = 0, C = 0, D = 0;
};
struct CalcCostCoeffParam {
    u32 rankSize = 0;
    float dataRatio = 0;
    CommTopo netType = CommTopo::COMM_TOPO_1DMESH;
    BufferType inputBuffer = BufferType::INPUT, outputBuffer = BufferType::OUTPUT,
               scratchBuffer = BufferType::HCCL_BUFFER;
    std::vector<u32> portNum;
    bool isPod = false;
    const char* algName = nullptr;
    HcclComm comm = nullptr;
    const TopoInfoWithNetLayerDetails* topoInfo = nullptr;
};
struct AlgNetMeta {
    std::vector<CommTopo> netTypes;
    CostAggMode intraGroupMode = CostAggMode::SUM;
    std::vector<u32> groupSizes, rankSizes;
    std::vector<float> dataRatios;
};
struct AlgHierarchyInfoForAllLevel {
    std::vector<std::vector<u32>> physicalIdxForAlgoLevels{{0}};
    std::vector<std::vector<std::vector<u32>>> infos{{{0}}};
};
struct AlgResourceCtxSerializable {
    std::vector<ThreadHandle> threads;
    std::vector<std::vector<ChannelInfo>> channels;
    HcclMem cclMem;
    TopoInfoWithNetLayerDetails topoInfo;
    AlgHierarchyInfoForAllLevel algHierarchyInfo;
};
struct DataSlice {
    void* addr_;
    u64 offset_, size_, count_;
    DataSlice(void* addr, u64 offset, u64 size, u64 count) : addr_(addr), offset_(offset), size_(size), count_(count) {}
};
struct SlicesList {
    std::vector<DataSlice> srcSlices_, dstSlices_;
};
struct TxRxSlicesList {
    SlicesList txSlicesList_, rxSlicesList_;
};
struct TxRxChannels {
    ChannelInfo txChannel_, rxChannel_;
};
struct SendRecvInfo {
    TxRxChannels sendRecvChannels_;
    TxRxSlicesList sendRecvSlices_;
    HcclDataType dataType_;
};
struct SendRecvReduceInfo {
    TxRxChannels sendRecvChannels_;
    TxRxSlicesList sendRecvSlices_;
    HcclDataType dataType_;
    HcclReduceOp reduceType_;
};
class CostModelManager {
public:
    static CostModelManager* Global()
    {
        static CostModelManager manager;
        return &manager;
    }
    void CalcNHRParams(float, CommTopo, int, u32, float& value, bool) { value = 0; }
    void CalcLocalCopyParams(float count, EngineType, float& value) { value = count / 1.4e12f; }
    void CalcLocalReduceParams(float, EngineType, float& value) { value = 0; }
    void CalcLatencyParams(int, EngineType, float& value) { value = 0; }
    void CalcLaunchParams(int, EngineType, float& value) { value = 0; }
    static int CalcTransTaskNum(u32 count) { return static_cast<int>(count); }
};
class InsAlgTemplateBase {
public:
    InsAlgTemplateBase() = default;
    InsAlgTemplateBase(const OpParam& param, u32 rank, const std::vector<std::vector<u32>>& ranks)
        : myRank_(rank),
          templateRankSize_(ranks.empty() ? 0 : ranks[0].size()),
          subCommRanks_(ranks),
          reduceOp_(param.reduceType)
    {}
    virtual ~InsAlgTemplateBase() = default;
    virtual std::string Describe() const = 0;
    virtual HcclResult CalcRes(HcclComm, const OpParam&, const TopoInfoWithNetLayerDetails*, AlgResourceRequest&) = 0;
    virtual HcclResult GetRes(AlgResourceRequest&) const = 0;
    virtual u64 CalcScratchMultiple(BufferType, BufferType) = 0;
    virtual u64 GetThreadNum() const = 0;
    virtual void GetNotifyIdxMainToSub(std::vector<u32>&) = 0;
    virtual void GetNotifyIdxSubToMain(std::vector<u32>&) = 0;
    virtual HcclResult KernelRun(const OpParam&, const TemplateDataParams&, TemplateResource&) = 0;

protected:
    u32 myRank_ = 0, templateRankSize_ = 0;
    std::vector<std::vector<u32>> subCommRanks_;
    HcclReduceOp reduceOp_ = HCCL_REDUCE_SUM;
    HcclDataType dataType_ = HCCL_DATA_TYPE_INT32;
};
class InsCollAlgBase {
public:
    virtual ~InsCollAlgBase() = default;
    virtual std::vector<CostModelParam>
    CalcCostCoeff(HcclComm, TopoInfoWithNetLayerDetails*, const char*, const OpParam&)
    {
        return {};
    }
    virtual AlgNetMeta GetAlgNetMeta(const TopoInfoWithNetLayerDetails*, const OpParam&, const char*) const
    {
        return {};
    }
    virtual HcclResult
    CalcAlgHierarchyInfoV2(TopoInfoWithNetLayerDetails*, AlgHierarchyInfoForAllLevel&, const AlgAttrs&)
        = 0;
    virtual HcclResult CalcRes(
        HcclComm, const OpParam&, const TopoInfoWithNetLayerDetails*, const AlgHierarchyInfoForAllLevel&,
        AlgResourceRequest&)
        = 0;
    virtual HcclResult Orchestrate(const OpParam&, const AlgResourceCtxSerializable&) = 0;

protected:
    enum class TopoProbeScene { PROBE_CALC_COST_COEFF, PROBE_GET_ALG_NET_META };
    template <class Topo>
    bool MatchTopoForProbe(
        const TopoInfoWithNetLayerDetails*, AlgHierarchyInfoForAllLevel&, const char*, const char*,
        TopoProbeScene) const
    {
        return true;
    }
    HcclResult RestoreChannelMap(
        const AlgResourceCtxSerializable& resources,
        std::vector<std::map<u32, std::vector<ChannelInfo>>>& channels) const
    {
        channels.clear();
        channels.resize(resources.algHierarchyInfo.infos.size());
        for (size_t level = 0; level < resources.channels.size(); ++level) {
            for (const auto& channel : resources.channels[level])
                channels.at(level)[channel.remoteRank].push_back(channel);
        }
        return HCCL_SUCCESS;
    }
    u64 dataCount_ = 0, dataTypeSize_ = 0, dataSize_ = 0, maxTmpMemSize_ = 0;
    HcclDataType dataType_ = HCCL_DATA_TYPE_INT32;
};
class TopoMatchOneLevel {
public:
    HcclResult MatchTopo(TopoInfoWithNetLayerDetails*, AlgHierarchyInfoForAllLevel&, const AlgAttrs&)
    {
        return HCCL_SUCCESS;
    }
};
inline CommTopo GetPhysicalLevelTopoType(const TopoInfoWithNetLayerDetails*, u32) { return CommTopo::COMM_TOPO_1DMESH; }
inline std::vector<u32> GetPhysicalLevelPortNums(const TopoInfoWithNetLayerDetails*, u32) { return {1}; }
inline HcclResult GetAlgRank(u32 rank, const std::vector<u32>& ranks, u32& index)
{
    const auto it = std::find(ranks.begin(), ranks.end(), rank);
    if (it == ranks.end())
        return HCCL_E_PARA;
    index = static_cast<u32>(it - ranks.begin());
    return HCCL_SUCCESS;
}
inline HcclResult
CreateChannelRequestByRankId(HcclComm, const OpParam&, u32, u32 remoteRank, std::vector<HcclChannelDesc>& channels)
{
    channels.push_back({remoteRank});
    return HCCL_SUCCESS;
}
class DlHcommFunction {
public:
    static DlHcommFunction& GetInstance();
    u8 deterministicLevel = 0;
};
inline u8 GetDeterministicLevel(HcclComm) { return DlHcommFunction::GetInstance().deterministicLevel; }
HcclResult LocalCopy(const ThreadHandle&, const DataSlice&, const DataSlice&);
HcclResult LocalReduce(const ThreadHandle&, const DataSlice&, const DataSlice&, HcclDataType, HcclReduceOp);
HcclResult SendRecvBatchWrite(const SendRecvInfo&, const ThreadHandle&);
HcclResult SendRecvBatchWriteReduce(const SendRecvReduceInfo&, const ThreadHandle&);
HcclResult SendRecvBatchRead(const SendRecvInfo&, const ThreadHandle&);
InsCollAlgBase* CreateAicpuAllReduceSoleHDDK();
AlgAttrs GetAicpuAllReduceSoleHDDKAttrs();
} // namespace ops_hccl

#endif

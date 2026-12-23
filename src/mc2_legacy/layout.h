/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include <cstddef>
#include "alg_param.h"

namespace mc2_legacy {
using namespace ops_hccl;
// LP64 layouts from the 20260730 and 20261015 clients and servers. These
// views end at the last consumed field. Never construct or destroy caller storage.
struct Exchange {
    HcclDataType sendType, recvType;
    void *sendCounts, *recvCounts, *sdispls, *rdispls;
};
struct Uniform {
    HcclDataType sendType, recvType;
    u64 sendCount, recvCount;
};
struct Reduction {
    u64 count;
    HcclDataType dataType, outputType;
    u64 strideCount;
};
template <size_t DescriptorSize, size_t ConfigSize>
struct Param {
    void* hcclComm;
    char tag[160], algTag[288], fastLaunchTag[288], fallbackTag[128], commName[128], commModeTag[160];
    aclrtStream stream;
    void* inputPtr;
    u64 inputSize;
    void* outputPtr;
    u64 outputSize;
    void *inputSymWindow, *outputSymWindow;
    bool supportSymmetricMemory, symMemChecked;
    u64 inputOffset, outputOffset;
    HcclMem hcclBuff;
    HcclReduceOp reduceType;
    u32 root, userRank, sendRecvRemoteRank;
    OpMode opMode;
    bool enableDetour, isMc2, cacheValid;
    HcclDevType deviceType;
    CommEngine engine;
    AlgType algType;
    char algTypeStr[128];
    union {
        Reduction reduce;
        Uniform uniform;
        Exchange exchange;
        unsigned char descriptor[DescriptorSize];
    };
    HcclCMDType opType;
    bool isZeroCopy;
    char algName[128];
    HcclOpExpansionMode commOpExpansionMode;
    OpExecuteConfig opExecuteConfig;
    u32 numBlocksLimit;
    bool isAivClearEnable;
    u64 ctxSize;
    void* resCtx;
    ThreadHandle opThread;
    u32 aicpuRecordCpuIdx, dataCount, execTimeout;
    unsigned char configTail[ConfigSize];
    u64 varMemSize;
};
using Param910 = Param<40, 12>;
using Param920 = Param<48, 44>;
static_assert(offsetof(Param910, opType) == 1480 && offsetof(Param920, opType) == 1488);
static_assert(offsetof(Param910, varMemSize) == 1680 && offsetof(Param920, varMemSize) == 1720);

struct Topology {
    u32 userRank, userRankSize, serverIdx, superPodIdx;
    HcclDevType deviceType;
    u32 deviceNumPerModule, serverNumPerSuperPod, serverNum, moduleNum, superPodNum, moduleIdx;
    bool isDiffDeviceModule, multiModuleDiffDeviceNumMode, multiSuperPodDiffServerNumMode,
        isHCCSSWNumEqualToTwiceSIONum;
    ThreadHandle mainThread;
    u32 notifyNumOnMainThread;
    // Both released clients align topoLevelNums to 8 bytes.
};
struct Topo910 {
    Topology base;
    u32 topoLevelNums;
    Level0Shape level0Topo;
    bool Level0Nhr, Level1Nhr, is2DieFullMesh, level0PcieMix, level0BigClosRange;
    u32 topoInstDetailsOfLayerSize;
    Level0MeshType level0MeshType;
    NetLayerDetails netLayerDetails;
    std::vector<TopoInstDetails> topoInstDetailsOfLayer;
};
struct Topo920 {
    Topology base;
    u32 topoLevelNums;
    Level0Shape level0Topo;
    bool Level0Nhr, Level1Nhr, Level1Hd, is2DieFullMesh, level0PcieMix, level0BigClosRange;
    bool topLevelUboe, level2UbRtp, hostDpuOnly, level0Symmetric, level1Symmetric;
    u32 topoInstDetailsOfLayerSize;
    bool isPod;
    Level0MeshType level0MeshType;
    NetLayerDetails netLayerDetails;
    std::vector<TopoInstDetails> topoInstDetailsOfLayer;
    u32 physicalLevelNum;
    std::vector<PhysicalLevelInfo> physicalLevels;
};
static_assert(offsetof(Topo910, topoLevelNums) == 64 && offsetof(Topo920, topoLevelNums) == 64);
static_assert(offsetof(Topo910, level0PcieMix) == 75 && offsetof(Topo920, level0PcieMix) == 76);
static_assert(offsetof(Topo920, topoInstDetailsOfLayerSize) == 84 && offsetof(Topo920, level0MeshType) == 92);
static_assert(sizeof(Topo910) == 216 && sizeof(Topo920) == 256);
static_assert(sizeof(PhysicalLevelInfo) == 152 && sizeof(NetLayerDetails) == 104);
static_assert(sizeof(TopoInstDetails) == 128 && sizeof(HcclChannelDesc) == 496);
struct Hier910 {
    std::vector<std::vector<std::vector<u32>>> infos;
};
struct Hier920 {
    std::vector<std::vector<std::vector<u32>>> infos;
    std::vector<std::vector<PhysicalLevelIndex>> physicalIdxForAlgoLevels;
};
struct Request {
    u32 notifyNumOnMainThread, slaveThreadNum;
    std::vector<u32> notifyNumPerThread;
    std::vector<std::vector<HcclChannelDesc>> channels;
};
struct Request920 {
    unsigned char splitAndPortInfo[32];
    Request request;
};
struct Channel910 {
    bool isValid;
    u32 remoteRank;
    CommProtocol protocol;
    EndpointLocType locationType;
    u32 notifyNum, portGroupSize;
    ChannelHandle handle;
    HcclMem remoteCclMem, remoteInputGraphMode, remoteOutputGraphMode, remoteInput, remoteOutput;
};
struct Channel920 {
    bool isValid;
    u32 remoteRank;
    CommProtocol protocol;
    EndpointLocType locationType;
    u32 notifyNum, portGroupSize, dieId;
    ChannelHandle handle;
    HcclMem remoteCclMem, remoteInputGraphMode, remoteOutputGraphMode, remoteInput, remoteOutput;
};
static_assert(sizeof(Channel910) == 152 && sizeof(Channel920) == 160 && offsetof(Channel920, handle) == 32);
struct Tail910 {
    bool batchSupported;
    unsigned char unused[87];
};
struct Tail920 {
    double dieSplitRatio;
    bool batchSupported;
    unsigned char unused[111];
};
template <class Hier, class Channel, class Topo, class Tail>
struct Context {
    AlgType algType;
    Hier hierarchy;
    HcclMem cclMem;
    u32 notifyNumOnMainThread, slaveThreadNum, waitTimeout, fullTimeout;
    std::vector<u32> notifyNumPerThread;
    void* aivCommInfoPtr;
    std::vector<ThreadHandle> threads;
    ThreadHandle unfoldThread;
    std::vector<std::vector<Channel>> channels;
    Tail resources;
    Topo topo;
};
using Ctx910 = Context<Hier910, Channel910, Topo910, Tail910>;
using Ctx920 = Context<Hier920, Channel920, Topo920, Tail920>;
static_assert(offsetof(Ctx910, topo) == 256 && offsetof(Ctx920, topo) == 312);
} // namespace mc2_legacy

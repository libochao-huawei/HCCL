/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "adapter.h"
#include "coll_alg_v2_exec_registry.h"
#include "physical_level.h"
#include "alg_data_trans_wrapper.h"
#include "routes.h"
#include <algorithm>
#include <functional>
#include <set>
#include <cmath>
#include <type_traits>

namespace mc2_legacy {
namespace {
#ifdef HOST_COMPILE
    // The bridge is a dependency of libhccl, so bind only after both are loaded.
    const HostCallbacks callbacks{Mc2Select, Mc2Create};
    struct HostBinding {
        HostBinding() { HcclMc2BindHost(&callbacks); }
        ~HostBinding() { HcclMc2BindHost(nullptr); }
    };
    HostBinding hostBinding;
#endif

    template <class P>
    void Convert(const P& src, OpParam& dst)
    {
        static_assert(sizeof(dst.tag) >= sizeof(src.tag));
        std::copy_n(src.tag, sizeof(src.tag), dst.tag);
        static_assert(sizeof(dst.algTag) >= sizeof(src.algTag));
        std::copy_n(src.algTag, sizeof(src.algTag), dst.algTag);
        static_assert(sizeof(dst.fastLaunchTag) >= sizeof(src.fastLaunchTag));
        std::copy_n(src.fastLaunchTag, sizeof(src.fastLaunchTag), dst.fastLaunchTag);
        static_assert(sizeof(dst.fallbackTag) >= sizeof(src.fallbackTag));
        std::copy_n(src.fallbackTag, sizeof(src.fallbackTag), dst.fallbackTag);
        static_assert(sizeof(dst.commName) >= sizeof(src.commName));
        std::copy_n(src.commName, sizeof(src.commName), dst.commName);
        static_assert(sizeof(dst.commModeTag) >= sizeof(src.commModeTag));
        std::copy_n(src.commModeTag, sizeof(src.commModeTag), dst.commModeTag);
        static_assert(sizeof(dst.algTypeStr) >= sizeof(src.algTypeStr));
        std::copy_n(src.algTypeStr, sizeof(src.algTypeStr), dst.algTypeStr);
        static_assert(sizeof(dst.algName) >= sizeof(src.algName));
        std::copy_n(src.algName, sizeof(src.algName), dst.algName);
        dst.hcclComm = src.hcclComm;
        dst.stream = src.stream;
        dst.inputPtr = src.inputPtr;
        dst.inputSize = src.inputSize;
        dst.outputPtr = src.outputPtr;
        dst.outputSize = src.outputSize;
        dst.inputSymWindow = src.inputSymWindow;
        dst.outputSymWindow = src.outputSymWindow;
        dst.supportSymmetricMemory = src.supportSymmetricMemory;
        dst.inputOffset = src.inputOffset;
        dst.outputOffset = src.outputOffset;
        dst.hcclBuff = src.hcclBuff;
        dst.reduceType = src.reduceType;
        dst.root = src.root;
        dst.userRank = src.userRank;
        dst.sendRecvRemoteRank = src.sendRecvRemoteRank;
        dst.opMode = src.opMode;
        dst.enableDetour = src.enableDetour;
        dst.isMc2 = src.isMc2;
        dst.deviceType = src.deviceType;
        dst.engine = src.engine;
        dst.algType = src.algType;
        dst.opType = src.opType;
        dst.isZeroCopy = src.isZeroCopy;
        dst.commOpExpansionMode = src.commOpExpansionMode;
        dst.opExecuteConfig = src.opExecuteConfig;
        dst.numBlocksLimit = src.numBlocksLimit;
        dst.isAivClearEnable = src.isAivClearEnable;
        dst.ctxSize = src.ctxSize;
        dst.resCtx = src.resCtx;
        dst.opThread = src.opThread;
        dst.aicpuRecordCpuIdx = src.aicpuRecordCpuIdx;
        dst.dataCount = src.dataCount;
        dst.varMemSize = src.varMemSize;
        dst.opConfig.execTimeout = src.execTimeout;
        if constexpr (std::is_same_v<P, Param920>) {
            dst.symMemChecked = src.symMemChecked;
            dst.cacheValid = src.cacheValid;
        }
        if (src.opType == HCCL_CMD_ALLREDUCE) {
            const auto& r = src.reduce;
            dst.DataDes = {r.count, r.dataType, r.outputType, r.strideCount};
#ifdef HOST_COMPILE
        } else if (src.opType == HCCL_CMD_ALLTOALL) {
            const auto& u = src.uniform;
            dst.all2AllDataDes = {u.sendType, u.recvType, u.sendCount, u.recvCount};
#endif
        } else {
            // 9.1 Device restores four vectors for both AllToAll and AllToAllV,
            // then restores the original command. Preserve its displacements.
            const auto& e = src.exchange;
            dst.all2AllVDataDes = {e.sendType, e.recvType, e.sendCounts, e.recvCounts, e.sdispls, e.rdispls, nullptr};
        }
    }
    template <class T>
    void ConvertTopology(const T& src, TopoInfoWithNetLayerDetails& dst)
    {
        dst.userRank = src.base.userRank;
        dst.userRankSize = src.base.userRankSize;
        dst.serverIdx = src.base.serverIdx;
        dst.superPodIdx = src.base.superPodIdx;
        dst.deviceType = src.base.deviceType;
        dst.deviceNumPerModule = src.base.deviceNumPerModule;
        dst.serverNumPerSuperPod = src.base.serverNumPerSuperPod;
        dst.serverNum = src.base.serverNum;
        dst.moduleNum = src.base.moduleNum;
        dst.superPodNum = src.base.superPodNum;
        dst.moduleIdx = src.base.moduleIdx;
        dst.isDiffDeviceModule = src.base.isDiffDeviceModule;
        dst.multiModuleDiffDeviceNumMode = src.base.multiModuleDiffDeviceNumMode;
        dst.multiSuperPodDiffServerNumMode = src.base.multiSuperPodDiffServerNumMode;
        dst.isHCCSSWNumEqualToTwiceSIONum = src.base.isHCCSSWNumEqualToTwiceSIONum;
        dst.mainThread = src.base.mainThread;
        dst.notifyNumOnMainThread = src.base.notifyNumOnMainThread;
        dst.level0Topo = src.level0Topo;
        dst.Level0Nhr = src.Level0Nhr;
        dst.Level1Nhr = src.Level1Nhr;
        dst.is2DieFullMesh = src.is2DieFullMesh;
        dst.level0PcieMix = src.level0PcieMix;
        dst.level0BigClosRange = src.level0BigClosRange;
        dst.topoInstDetailsOfLayerSize = src.topoInstDetailsOfLayerSize;
        dst.level0MeshType = src.level0MeshType;
        dst.netLayerDetails = src.netLayerDetails;
        dst.topoInstDetailsOfLayer = src.topoInstDetailsOfLayer;
        dst.topoLevelNums = src.topoLevelNums;
        if constexpr (std::is_same_v<T, Topo920>) {
            dst.Level1Hd = src.Level1Hd;
            dst.topLevelUboe = src.topLevelUboe;
            dst.level2UbRtp = src.level2UbRtp;
            dst.hostDpuOnly = src.hostDpuOnly;
            dst.level0Symmetric = src.level0Symmetric;
            dst.level1Symmetric = src.level1Symmetric;
            dst.isPod = src.isPod;
            dst.physicalLevels = src.physicalLevels;
            dst.physicalLevelNum = dst.physicalLevels.size();
        }
    }

#ifdef AICPU_COMPILE
    template <class Channel>
    ChannelInfo UpgradeChannel(const Channel& src)
    {
        ChannelInfo dst{};
        dst.isValid = src.isValid;
        dst.remoteRank = src.remoteRank;
        dst.protocol = src.protocol;
        dst.locationType = src.locationType;
        dst.notifyNum = src.notifyNum;
        dst.portGroupSize = src.portGroupSize;
        if constexpr (std::is_same_v<Channel, Channel920>) {
            dst.dieId = src.dieId;
        }
        dst.handle = src.handle;
        dst.remoteCclMem = src.remoteCclMem;
        dst.remoteInputGraphMode = src.remoteInputGraphMode;
        dst.remoteOutputGraphMode = src.remoteOutputGraphMode;
        dst.remoteInput = src.remoteInput;
        dst.remoteOutput = src.remoteOutput;
        return dst;
    }
    template <class C>
    void ConvertContext(const C& src, AlgResourceCtxSerializable& dst)
    {
        dst.algType = src.algType;
        dst.cclMem = src.cclMem;
        dst.notifyNumOnMainThread = src.notifyNumOnMainThread;
        dst.slaveThreadNum = src.slaveThreadNum;
        dst.waitTimeout = src.waitTimeout;
        dst.fullTimeout = src.fullTimeout;
        dst.notifyNumPerThread = src.notifyNumPerThread;
        dst.threads = src.threads;
        dst.unfoldThread = src.unfoldThread;
        dst.algHierarchyInfo.infos = src.hierarchy.infos;
        dst.isHcommBatchTransferOnThreadSupported = src.resources.batchSupported;
        for (const auto& level : src.channels) {
            dst.channels.emplace_back();
            dst.channels.back().reserve(level.size());
            for (const auto& channel : level) {
                dst.channels.back().push_back(UpgradeChannel(channel));
            }
        }
        if constexpr (std::is_same_v<C, Ctx920>) {
            dst.algHierarchyInfo.physicalIdxForAlgoLevels = src.hierarchy.physicalIdxForAlgoLevels;
        }
        ConvertTopology(src.topo, dst.topoInfo);
    }
#endif

    // The old client passes metadata back to the same executor. Return an empty,
    // destructible 9.2 value and query the current executor for the actual metadata.
    struct Metadata {
        std::string name;
        HcclCMDType cmd = HCCL_CMD_INVALID;
        OpExecuteConfig engine = OpExecuteConfig::DEFAULT;
        std::vector<AlgoType> types;
        struct {
            unsigned char flags[12]{};
            std::set<HcclDevType> devices;
            bool hostOnly = false;
            std::function<bool(const Topo920*)> check, priority;
        } topology;
        struct {
            bool prod = true;
            std::set<HcclDataType> unsupported, supported;
            bool inplace = true, order = false;
            std::function<bool(const Param920&, const Topo920*)> check, priority;
        } op;
    };
#ifdef HOST_COMPILE
    static_assert(sizeof(Metadata) == 352);

    // Forced names bypass the selector. Check registered limits, not the number
    // of algorithm levels: a single NHR group can span several physical layers.
    bool MatchesRegisteredTopology(const TopoAttrs& limits, const TopoInfoWithNetLayerDetails& topo)
    {
        const auto shape = static_cast<u32>(topo.level0Topo);
        if (shape > static_cast<u32>(Level0Shape::MESH_1D_CLOS) || !(limits.supportLevel0Topos & (1U << shape))) {
            return false;
        }
        return topo.topoLevelNums >= limits.minTopoLevelNum && topo.topoLevelNums <= limits.maxTopoLevelNum
               && (limits.supportDevTypes.empty() || limits.supportDevTypes.count(topo.deviceType) != 0)
               && (limits.maxSupportRankSize == 0 || topo.userRankSize <= limits.maxSupportRankSize);
    }
#endif

    class AlgorithmAdapter {
    public:
        AlgorithmAdapter(const Route& route, std::unique_ptr<InsCollAlgBase> exec)
            : route_(route),
              exec_(std::move(exec))
        {}
        template <class T, class H>
        int Hierarchy([[maybe_unused]] void* comm, const T& src, H& out)
        {
#ifdef HOST_COMPILE
            hierarchy_ = {};
            // A client can request an executor by name without running selection.
            if (route_.cmd == HCCL_CMD_ALLREDUCE && route_.levels == 3 && !HasSymmetricLowerLevels(src)) {
                return HCCL_E_NOT_SUPPORT;
            }
            ConvertTopology(src, topo_);
            auto attrs = exec_->GetAlgoMeta(route_.name);
            if (!MatchesRegisteredTopology(attrs.topo, topo_) || (IsMultiJetty(route_) && topo_.level0PcieMix)) {
                return HCCL_E_NOT_SUPPORT;
            }
            if constexpr (std::is_same_v<T, Topo910>) {
                topo_.physicalLevels.clear();
                auto ret = BuildPhysicalLevels(comm, &topo_);
                if (ret != HCCL_SUCCESS) {
                    return ret;
                }
            }
            topo_.physicalLevelNum = topo_.physicalLevels.size();
            // SoleNHR and MultiJetty can use a full CLOS layer after a partial mesh.
            if (topo_.physicalLevels.empty()
                || (topo_.topoLevelNums == 1 && &route_ != &NHR && !IsMultiJetty(route_)
                    && topo_.physicalLevels.front().localRanks.size() != topo_.userRankSize)) {
                return HCCL_E_NOT_SUPPORT;
            }
            const bool singleReduction = route_.cmd == HCCL_CMD_ALLREDUCE && topo_.topoLevelNums == 1;
            if (singleReduction && topo_.level0Topo == Level0Shape::MESH_1D_CLOS
                && ((topo_.level0PcieMix && !attrs.topo.isSupportLevel0PcieMix)
                    || (attrs.topo.requireAllMeshConnected && !SupportsSoleMesh(src)))) {
                return HCCL_E_NOT_SUPPORT;
            }
            if (attrs.algoTypes.size() != route_.levels
                || (attrs.topo.topoPrecondCheck && !attrs.topo.topoPrecondCheck(&topo_))) {
                return HCCL_E_NOT_SUPPORT;
            }
            auto ret = exec_->CalcAlgHierarchyInfoV2(&topo_, hierarchy_, attrs);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            if (hierarchy_.infos.size() != route_.levels
                || hierarchy_.physicalIdxForAlgoLevels.size() != route_.levels) {
                return HCCL_E_NOT_SUPPORT;
            }
            out.infos = hierarchy_.infos;
            if constexpr (std::is_same_v<H, Hier920>) {
                out.physicalIdxForAlgoLevels = hierarchy_.physicalIdxForAlgoLevels;
            }
            return HCCL_SUCCESS;
#else
            return HCCL_E_NOT_SUPPORT;
#endif
        }

        template <class P>
        int Resources(void* comm, const P& param, Request& out)
        {
#ifdef HOST_COMPILE
            if (hierarchy_.infos.empty() || (IsMultiJetty(route_) && !SupportsMultiJettyTypes(param))) {
                return HCCL_E_NOT_SUPPORT;
            }
            OpParam current{};
            Convert(param, current);
            AlgResourceRequest request{};
            auto ret = exec_->CalcRes(comm, current, &topo_, hierarchy_, request);
            if (ret != HCCL_SUCCESS) {
                return ret;
            }
            if (request.channels.size() != route_.levels || request.parallelPortInfo.isValid
                || std::fpclassify(request.dieSplitRatio) != FP_ZERO || !request.ccuKernelInfos.empty()
                || !request.acquiredChannels.empty()) {
                return HCCL_E_NOT_SUPPORT;
            }
            out.notifyNumOnMainThread = request.notifyNumOnMainThread;
            out.slaveThreadNum = request.slaveThreadNum;
            out.notifyNumPerThread = std::move(request.notifyNumPerThread);
            out.channels = std::move(request.channels);
            return HCCL_SUCCESS;
#else
            return HCCL_E_NOT_SUPPORT;
#endif
        }

        template <class P, class C>
        int Run(const P& param, const C& ctx)
        {
#ifdef AICPU_COMPILE
            if (param.engine != COMM_ENGINE_AICPU_TS && param.engine != COMM_ENGINE_AICPU) {
                return HCCL_E_NOT_SUPPORT;
            }
            if (ctx.threads.empty() || ctx.channels.size() != route_.levels
                || ctx.hierarchy.infos.size() != route_.levels) {
                return HCCL_E_PARA;
            }
            OpParam current{};
            Convert(param, current);
            AlgResourceCtxSerializable resources{};
            ConvertContext(ctx, resources);
            if (current.opType == HCCL_CMD_ALLTOALLV || current.opType == HCCL_CMD_ALLTOALL) {
                const auto& v = current.all2AllVDataDes;
                if (!v.sendCounts || !v.recvCounts || !v.sdispls || !v.rdispls
                    || current.varMemSize != 4 * sizeof(u64) * resources.topoInfo.userRankSize)
                    return HCCL_E_PARA;
            }
            return exec_->Orchestrate(current, resources);
#else
            return HCCL_E_NOT_SUPPORT;
#endif
        }

    protected:
        const Route& route_;
        std::unique_ptr<InsCollAlgBase> exec_;
#ifdef HOST_COMPILE
        TopoInfoWithNetLayerDetails topo_{};
        AlgHierarchyInfoForAllLevel hierarchy_{};
#endif
    };

    // Virtual slot order is part of each released binary interface. Keep these
    // facades independent of the current InsCollAlgBase vtable.
    class Executor910 final : public Executor, private AlgorithmAdapter {
    public:
        using AlgorithmAdapter::AlgorithmAdapter;
        std::string Describe() const override { return route_.name; }
        virtual int CalcHierarchy(void* comm, const Topo910& t, Hier910& h) { return Hierarchy(comm, t, h); }
        virtual int CalcRes(void* comm, const Param910& p, const void*, const void*, Request& out)
        {
            return Resources(comm, p, out);
        }
        virtual int Orchestrate(const Param910& p, const Ctx910& c) { return Run(p, c); }
        virtual int Fast(const void*, const void*) { return HCCL_E_NOT_SUPPORT; }
    };
    class Executor920 final : public Executor, private AlgorithmAdapter {
    public:
        using AlgorithmAdapter::AlgorithmAdapter;
        std::string Describe() const override { return route_.name; }
        virtual void* Cost(void*, void*, const char*) { return nullptr; }
        virtual void* Net(void*) const { return nullptr; }
        virtual int CalcHierarchy(void*, void*, void*) { return HCCL_E_NOT_SUPPORT; }
        virtual int CalcHierarchyV2(const Topo920& t, Hier920& h, const Metadata&) { return Hierarchy(nullptr, t, h); }
        virtual int CalcRes(void* comm, const Param920& p, const void*, const void*, Request920& out)
        {
            return Resources(comm, p, out.request);
        }
        virtual int Orchestrate(const Param920& p, const Ctx920& c) { return Run(p, c); }
        virtual int Fast(const void*, const void*) { return HCCL_E_NOT_SUPPORT; }
        virtual Metadata GetAlgoMeta(const std::string&) const { return {}; }
    };
} // namespace

Executor* Mc2Create(Abi abi, int cmd, const std::string& name)
{
    auto route = FindRoute(abi, cmd, name);
    if (!route) {
        return nullptr;
    }
    auto exec = CollAlgExecRegistryV2::Instance().GetAlgExec(static_cast<HcclCMDType>(cmd), name);
    if (!exec) {
        return nullptr;
    }
    if (abi == Abi::V910) {
        return new Executor910(*route, std::move(exec));
    }
    return new Executor920(*route, std::move(exec));
}
#ifdef HOST_COMPILE
template <class P, class T>
int Select(const P& param, const T& src, Abi abi, std::string& name)
{
    if (param.engine != COMM_ENGINE_AICPU_TS && param.engine != COMM_ENGINE_AICPU) {
        return HCCL_E_NOT_SUPPORT;
    }
    if (src.topoLevelNums == 0 || src.topoLevelNums > 3 || src.base.userRank >= src.base.userRankSize) {
        return HCCL_E_NOT_SUPPORT;
    }
    const Route* route = nullptr;
    switch (param.opType) {
        case HCCL_CMD_ALLREDUCE:
            route = SelectReduction(param.reduce, param.reduceType, src);
            break;
        case HCCL_CMD_ALLTOALL:
            if (abi != Abi::V910) {
                return HCCL_E_NOT_SUPPORT;
            }
            [[fallthrough]];
        case HCCL_CMD_ALLTOALLV:
            route = SelectExchange(param, src);
            break;
        default:
            break;
    }
    if (!route) {
        return HCCL_E_NOT_SUPPORT;
    }
    name = route->name;
    return HCCL_SUCCESS;
}
int Mc2Select(Abi abi, const void* param, const void* topo, std::string& name)
{
    if (!param || !topo || abi == Abi::UNKNOWN) {
        return HCCL_E_NOT_SUPPORT;
    }
    if (abi == Abi::V910) {
        return Select(*static_cast<const Param910*>(param), *static_cast<const Topo910*>(topo), abi, name);
    }
    return Select(*static_cast<const Param920*>(param), *static_cast<const Topo920*>(topo), abi, name);
}
#endif
int Mc2Init(bool supported)
{
#ifdef AICPU_COMPILE
    return InitHcommBatchTransferOnThreadSupported(supported);
#else
    return HCCL_E_NOT_SUPPORT;
#endif
}
} // namespace mc2_legacy

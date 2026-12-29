/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include "channel.h"
#include "alg_data_trans_wrapper.h"
#include "ccu_kernel_reduce_scatter_v_mesh1d_mem2mem.h"
#include "ccu_temp_reduce_scatter_v_mesh_1D_mem2mem.h"
#include "ccu_launch_dl.h"

namespace ops_hccl {

std::vector<CostModelParam> CcuTempReduceScatterVMesh1DMem2Mem::CalcCostCoeff(CalcCostCoeffParam param)
{
    int portNum = param.portNum[0];
    int taskNum = CostModelManager::CalcTransTaskNum(param.rankSize);
    float A = 0.0f;
    float B = 0.0f;
    float C = 0.0f;
    float D = 0.0f;
    int kernelNum = 1;

    CostModelManager::Global()->CalcMeshParam(param.dataRatio, param.netType, portNum, param.rankSize, A, param.isPod);
    // 走GroupLocalReduce，不用串行做localReduce
    CostModelManager::Global()->CalcLocalReduceParams(param.dataRatio, EngineType::CCU, B);
    CostModelManager::Global()->CalcLatencyParams(kernelNum, EngineType::CCU, C);
    CostModelManager::Global()->CalcLaunchParams(taskNum, EngineType::CCU, D);
    std::vector<CostModelParam> params;
    params.push_back({A, B, C, D});
    return params;
}

CcuTempReduceScatterVMesh1DMem2Mem::CcuTempReduceScatterVMesh1DMem2Mem(
    const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks)
    : CcuAlgTemplateBase(param, rankId, subCommRanks)
{
    templateRankSize_ = subCommRanks[0].size();
    mySubCommRank_ = CalcRankIdxInSubComm(rankId, subCommRanks, mySubCommRank_);
}

CcuTempReduceScatterVMesh1DMem2Mem::~CcuTempReduceScatterVMesh1DMem2Mem() {}

HcclResult CcuTempReduceScatterVMesh1DMem2Mem::CalcRes(
    HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
    AlgResourceRequest& resourceRequest)
{
    // 创建每个kernel的ctxArg，放入kernelInfo, 然后将kernelinfo放入resourceRequest.ccuKernelInfos
    CcuKernelInfo kernelInfo;
    CHK_SAFETY_FUNC_RET(
        strcpy_s(kernelInfo.kernelFuncName, sizeof(kernelInfo.kernelFuncName), "CcuKernelReduceScatterVMesh1DMem2Mem"));
    kernelInfo.kernelFunc = reinterpret_cast<void*>(CcuReduceScatterVMesh1DMem2MemKernel);

    std::vector<HcclChannelDesc> channelDescs;
    if (topoInfo->level0Topo != Level0Shape::MESH_1D_CLOS) {
        CHK_RET(CalcChannelRequestMesh1D(comm, param, topoInfo, subCommRanks_, channelDescs));
    } else {
        CHK_RET(CalcChannelRequestMesh1DWithPriorityTopo(
            comm, param, topoInfo, subCommRanks_, channelDescs, CommTopo::COMM_TOPO_1DMESH));
        for (auto channel : channelDescs) {
            if (channel.channelProtocol != COMM_PROTOCOL_UB_CTP) {
                HCCL_ERROR(
                    "[CcuTempReduceScatterVMesh1DMem2Mem][CalcRes] channelProtocol: %u", channel.channelProtocol);
                return HCCL_E_INTERNAL;
            }
        }
    }
    HCCL_DEBUG("[CcuTempReduceScatterVMesh1DMem2Mem::CalcRes] Get Mesh Channel Success!");

    // 双die平面(如960 POD CLOS): 每对端两条链路分属两die, 单kernel的channel必须同die
    // (hcomm约束)。数据按offset对半切分: kernel[0](die0链路)从全部对端读本rank所需
    // 数据的前半片并归约写output前半, kernel[1](die1链路)读后半片归约写后半,
    // 两die互不影响; scratch半区隔离(kernel[1]基址偏移rankCnt*major)。
    std::map<u32, std::vector<HcclChannelDesc>> rankIdToChannelDesc;
    CHK_RET(RestoreChannelMap(channelDescs, rankIdToChannelDesc));
    std::map<uint32_t, std::vector<HcclChannelDesc>> singleChByDie;
    std::map<uint32_t, std::vector<HcclChannelDesc>> multiChByDie;
    bool is2Plus6 = false;
    CHK_RET(SplitChannelsByDie(comm, mySubCommRank_, rankIdToChannelDesc, singleChByDie, multiChByDie, is2Plus6));
    std::vector<std::vector<HcclChannelDesc>> kernelChannelGroups;
    // 前提: 纯双die CLOS(singleChByDie为空)才双kernel切分(与AllGatherV同理):
    // mesh单链路对端无法进入任一die分组, 切分会导致其数据无人读取、归约错位
    if (is2Plus6 && multiChByDie.size() >= 2 && singleChByDie.empty()) {
        // 校验两die平面的对端集合一致(与AllGatherV同理): 非对称链路时回退单kernel全量,
        // 避免某对端仅单die可达导致另一半片无人写入
        std::set<uint32_t> die0Peers, die1Peers;
        for (const auto& ch : multiChByDie.begin()->second) {
            die0Peers.insert(ch.remoteRank);
        }
        for (const auto& ch : std::next(multiChByDie.begin())->second) {
            die1Peers.insert(ch.remoteRank);
        }
        if (die0Peers == die1Peers) {
            kernelChannelGroups.push_back(multiChByDie.begin()->second);
            kernelChannelGroups.push_back(std::next(multiChByDie.begin())->second);
        } else {
            HCCL_WARNING(
                "[CcuTempReduceScatterVMesh1DMem2Mem][CalcRes] dual-plane peer sets differ(die0[%zu] "
                "die1[%zu]), fallback to single kernel.",
                die0Peers.size(), die1Peers.size());
        }
    }
    if (kernelChannelGroups.size() < 2) {
        // 单die/非对称回退单kernel: 按"kernel内channel必须同die(hcomm约束)"先选die再去重
        // (与AllGatherV同款): 以首个对端首条channel的dieId为基准die, 每对端优先取该die的
        // channel; 无单die能覆盖全部对端(非对称双平面)时显式报错让上层回退其他算法, 而非
        // 静默下发跨die channel(op_common按首条channel的die申请CCU资源, 跨die访问会失败)。
        // std::map天然按remoteRank升序, 满足kernel"每对端恰一条、按peerId升序"契约
        // (RSV读错对端分片)。
        std::map<u32, HcclChannelDesc> dedupByRank;
        std::optional<uint32_t> baseDie;
        bool crossDie = false;
        for (const auto& ch : channelDescs) {
            if (!dedupByRank.count(ch.remoteRank)) {
                dedupByRank.emplace(ch.remoteRank, ch);
                if (!baseDie.has_value()) {
                    uint32_t dieId = 0;
                    CHK_RET(GetChannelDieId(comm, mySubCommRank_, ch, dieId));
                    baseDie = dieId;
                }
            }
        }
        for (const auto& [rank, ch] : dedupByRank) {
            uint32_t dieId = 0;
            CHK_RET(GetChannelDieId(comm, mySubCommRank_, ch, dieId));
            if (baseDie.has_value() && dieId != baseDie.value()) {
                const auto& chs = rankIdToChannelDesc.at(rank);
                const HcclChannelDesc* picked = nullptr;
                for (const auto& cand : chs) {
                    uint32_t candDie = 0;
                    CHK_RET(GetChannelDieId(comm, mySubCommRank_, cand, candDie));
                    if (baseDie.has_value() && candDie == baseDie.value()) {
                        picked = &cand;
                        break;
                    }
                }
                if (picked != nullptr) {
                    dedupByRank[rank] = *picked;
                } else {
                    crossDie = true;
                }
            }
        }
        CHK_PRT_RET(
            crossDie,
            HCCL_ERROR(
                "[CcuTempReduceScatterVMesh1DMem2Mem][CalcRes] no single die covers all peers "
                "(asymmetric dual-plane), fallback to other algorithm",
                0),
            HcclResult::HCCL_E_UNAVAIL);
        std::vector<HcclChannelDesc> dedupChannels;
        dedupChannels.reserve(dedupByRank.size());
        for (const auto& [rank, ch] : dedupByRank) {
            dedupChannels.push_back(ch);
        }
        if (dedupChannels.size() != channelDescs.size()) {
            HCCL_WARNING(
                "[CcuTempReduceScatterVMesh1DMem2Mem][CalcRes] fallback to single kernel with %zu/%zu channels "
                "(dedup by remoteRank, singleChByDie[%zu] multiChByDie[%zu])",
                dedupChannels.size(), channelDescs.size(), singleChByDie.size(), multiChByDie.size());
        }
        kernelChannelGroups.push_back(std::move(dedupChannels));
    }
    const uint32_t kernelCount = static_cast<uint32_t>(kernelChannelGroups.size());
    kernelCount_ = kernelCount;

    // 双die时按两die端口带宽比计算切分比例(与AllGatherV同理); 单kernel不切分
    double ratio = 1.0;
    if (kernelCount > 1) {
        CHK_RET(
            CalcDieSplitRatio(comm, mySubCommRank_, is2Plus6, kernelChannelGroups[0], kernelChannelGroups[1], ratio));
    }
    resourceRequest.dieSplitRatio = ratio;

    // 不需要从流(双die时kernel[1]跑在从线程上)
    GetRes(resourceRequest);
    // 多少个kernel
    resourceRequest.ccuKernelNum.push_back(kernelCount);

    for (uint32_t i = 0; i < kernelCount; i++) {
        auto kernelArg = std::make_shared<CcuKernelArgReduceScatterVMesh1DMem2Mem>();
        kernelArg->rankSize = subCommRanks_[0].size();
        kernelArg->rankId = mySubCommRank_;
        kernelArg->opParam = param;
        kernelArg->subCommRanks = subCommRanks_;
        kernelInfo.setKernelArg(kernelArg);
        kernelInfo.channels = kernelChannelGroups[i];
        resourceRequest.ccuKernelInfos.push_back(kernelInfo);
        HCCL_INFO(
            "[CcuTempReduceScatterVMesh1DMem2Mem][CalcRes] kernel[%u] channels[%zu] dualDie[%u]", i,
            kernelChannelGroups[i].size(), kernelCount > 1 ? 1 : 0);
    }

    HCCL_DEBUG(
        "[CcuTempReduceScatterVMesh1DMem2Mem::CalcRes] channelDescs.size()=%zu, "
        "dimsize=%zu, "
        "ccuKernelInfos.size()=%zu",
        channelDescs.size(), subCommRanks_[0].size(), resourceRequest.ccuKernelInfos.size());

    return HcclResult::HCCL_SUCCESS;
}

HcclResult CcuTempReduceScatterVMesh1DMem2Mem::GetTokenWithFallback(const BuffInfo& buffInfo, uint64_t& token)
{
    // 由于 input 中可能有气泡导致 token 计算报错，暂时不使用 input 计算 token
    CcuResult ccuResult = CCU_SUCCESS;
    if (buffInfo.outputPtr != nullptr && buffInfo.outputSize != 0) {
        HCCL_INFO(
            "Generate token using output buffer: ptr=%p, size=%llu bytes", buffInfo.outputPtr, buffInfo.outputSize);
        ccuResult = HcommCcuGetMemToken(
            PointerToAddr(buffInfo.outputPtr), static_cast<uint64_t>(buffInfo.outputSize), &token);
    } else if (buffInfo.hcclBuff.addr != nullptr && buffInfo.hcclBuff.size != 0) {
        HCCL_INFO(
            "Generate token using scratch buffer: ptr=%p, size=%llu bytes", buffInfo.hcclBuff.addr,
            buffInfo.hcclBuff.size);
        ccuResult = HcommCcuGetMemToken(
            PointerToAddr(buffInfo.hcclBuff.addr), static_cast<uint64_t>(buffInfo.hcclBuff.size), &token);
    } else {
        HCCL_INFO("All buffers are null, using 0 as token");
        token = 0;
        return HCCL_SUCCESS;
    }
    CHK_PRT_RET(
        ccuResult != CCU_SUCCESS, HCCL_ERROR("[GetTokenWithFallback] get memory token failed, ccuRet -> %d", ccuResult),
        ConvertCcuToHccl(ccuResult));
    return HCCL_SUCCESS;
}

HcclResult CcuTempReduceScatterVMesh1DMem2Mem::KernelRun(
    const OpParam& param, const TemplateDataParams& templateDataParams, TemplateResource& templateResource)
{
    (void)param;
    buffInfo_ = templateDataParams.buffInfo;
    uint64_t inputAddr = PointerToAddr(buffInfo_.inputPtr) + buffInfo_.inBuffBaseOff;
    uint64_t outputAddr = PointerToAddr(buffInfo_.outputPtr) + buffInfo_.outBuffBaseOff;
    uint64_t token = 0;
    CHK_RET(GetTokenWithFallback(buffInfo_, token));
    uint64_t scratchAddr = PointerToAddr(buffInfo_.hcclBuff.addr) + buffInfo_.hcclBuffBaseOff;

    uint64_t sliceSize = templateDataParams.allRankSliceSize[mySubCommRank_];
    uint64_t offset = templateDataParams.allRankDispls[mySubCommRank_];
    uint64_t scratchInterval = sliceSize; // 每个rank的数据在scratch中连续存放，间隔为sliceSize

    LoopGroupConfig config{};
    config.msInterleave = CCU_MS_INTERLEAVE;
    config.loopCount = CCU_M2M_LOCAL_COPY_LOOP_COUNT;
    config.memSlice = CCU_MS_SIZE;

    const uint32_t kernelCount = static_cast<uint32_t>(templateResource.ccuKernels.size());
    // 双kernel(die分组)模式: 数据按offset对半切分(比例取dieSplitRatio, 960等宽双平面
    // 为0.5): kernel[0]从全部对端(die0链路)读前半片并归约写output前半, kernel[1]读后半片
    // 写后半; scratch半区隔离(kernel[1]基址偏移rankCnt*major), 两die互不影响并行。
    // 防御: threads与ccuKernels同源于一次CalcRes的resRequest(slaveThreadNum=
    // ccuKernelNum-1), 正常恒一致; 校验兜底两者分叉时显式报错而非threads[i]越界
    CHK_PRT_RET(
        templateResource.threads.size() < kernelCount,
        HCCL_ERROR(
            "[CcuTempReduceScatterVMesh1DMem2Mem::KernelRun] threads[%zu] less than kernelCount[%u], "
            "resource inconsistent",
            templateResource.threads.size(), kernelCount),
        HcclResult::HCCL_E_INTERNAL);
    if (kernelCount > 1) {
        double ratio = (templateResource.dieSplitRatio > 0.0) ? templateResource.dieSplitRatio : 0.5;
        // 切分大小按数据类型粒度对齐(slice恒为类型大小倍数, 对齐后两半片均为类型
        // 大小倍数, 不把元素切两半); 不足一个粒度时major承担全量, minor为0(kernel
        // 侧CCU_IF(sliceSize!=0)跳过)。scratch布局前提: kernel只占收集区
        // rankCnt个半片槽(分组归约路径已移除, 无组部分和槽)。
        uint64_t alignUnit = std::max<uint64_t>(DATATYPE_SIZE_TABLE[param.vDataDes.dataType], 1);
        uint64_t ideal = static_cast<uint64_t>(static_cast<double>(sliceSize) * ratio + 0.5);
        uint64_t majorSize
            = (alignUnit >= sliceSize) ?
                  sliceSize :
                  std::min(std::max((ideal + alignUnit / 2) / alignUnit * alignUnit, alignUnit), sliceSize);
        uint64_t minorSize = sliceSize - majorSize;
        uint64_t rankCnt = static_cast<uint64_t>(subCommRanks_[0].size());
        std::vector<ThreadHandle> subThreads(
            templateResource.threads.begin() + 1, templateResource.threads.begin() + kernelCount);
        CHK_RET(PreSyncInterThreads(templateResource.threads[0], subThreads, std::vector<u32>(kernelCount - 1, 0)));
        for (uint32_t i = 0; i < kernelCount; i++) {
            uint64_t size = (i == 0) ? majorSize : minorSize;
            uint64_t dataOffset = (i == 0) ? offset : offset + majorSize;
            uint64_t interval = (i == 0) ? majorSize : minorSize;
            // scratch半区隔离: kernel[0]占[0, rankCnt*major), kernel[1]占其后
            uint64_t kernScratchAddr = (i == 0) ? scratchAddr : scratchAddr + rankCnt * majorSize;
            // kernel[0]归约写output前半段, kernel[1]写后半段
            uint64_t kernOutputAddr = (i == 0) ? outputAddr : outputAddr + majorSize;
            auto goSz = CalGoSize(size, config);
            std::vector<uint64_t> taskArgs = {inputAddr,  kernOutputAddr, token,   kernScratchAddr, interval, size,
                                              dataOffset, goSz[0],        goSz[1], goSz[2],         goSz[3]};
            HCCL_INFO(
                "[CcuTempReduceScatterVMesh1DMem2Mem::KernelRun] kernel[%u] halfSlice: size[%llu] offset[%llu] "
                "(full[%llu])",
                i, size, dataOffset, sliceSize);
            ThreadHandle th = (i == 0) ? templateResource.threads[0] : templateResource.threads[i];
            CcuResult launchRet
                = HcommCcuKernelLaunch(th, templateResource.ccuKernels[i], taskArgs.data(), taskArgs.size());
            if (launchRet != CCU_SUCCESS) {
                HCCL_ERROR(
                    "[CcuTempReduceScatterVMesh1DMem2Mem::KernelRun] kernel[%u] launch failed, ccuRet -> %d", i,
                    launchRet);
                return ConvertCcuToHccl(launchRet);
            }
        }
        std::vector<u32> notifyIdxSubToMain(kernelCount - 1);
        for (uint32_t i = 0; i < kernelCount - 1; i++) {
            notifyIdxSubToMain[i] = i;
        }
        CHK_RET(PostSyncInterThreads(templateResource.threads[0], subThreads, notifyIdxSubToMain));
        return HcclResult::HCCL_SUCCESS;
    }

    auto goSize = CalGoSize(sliceSize, config);
    // 代替GeneArgs
    std::vector<uint64_t> taskArgs = {inputAddr, outputAddr, token,     scratchAddr, scratchInterval, sliceSize,
                                      offset,    goSize[0],  goSize[1], goSize[2],   goSize[3]};
    uint64_t argSize = 11;

    HCCL_INFO(
        "[CcuTempReduceScatterVMesh1DMem2Mem::KernelRun] inputAddr[%llu], outputAddr[%llu], "
        "scratchAddr[%llu], scratchInterval[%llu], sliceSize[%llu], offset[%llu], argSize[%llu]",
        inputAddr, outputAddr, scratchAddr, scratchInterval, sliceSize, offset, argSize);

    CcuResult launchRet
        = HcommCcuKernelLaunch(templateResource.threads[0], templateResource.ccuKernels[0], taskArgs.data(), argSize);
    if (launchRet != CCU_SUCCESS) {
        HCCL_ERROR("[CcuTempReduceScatterVMesh1DMem2Mem::KernelRun] kernel launch failed, ccuRet -> %d", launchRet);
        return ConvertCcuToHccl(launchRet);
    }

    return HcclResult::HCCL_SUCCESS;
}

u64 CcuTempReduceScatterVMesh1DMem2Mem::CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType)
{
    (void)inBuffType;
    (void)outBuffType;
    // reduce_scatter_v场景，scratch Buffer需要存储所有rank的slice
    return templateRankSize_;
}

u64 CcuTempReduceScatterVMesh1DMem2Mem::GetThreadNum() const
{
    // 与GetRes(slaveThreadNum=kernelCount_-1)/KernelRun(threads[i])自洽: 双die两kernel共2线程
    return (kernelCount_ > 1) ? kernelCount_ : 1;
}

HcclResult CcuTempReduceScatterVMesh1DMem2Mem::GetRes(AlgResourceRequest& resourceRequest) const
{
    // 双die分组时kernel[1]跑在从线程上(kernelCount_由CalcRes确定)
    uint32_t slaveThreadNum = (kernelCount_ > 1) ? kernelCount_ - 1 : 0;
    resourceRequest.slaveThreadNum = slaveThreadNum;
    resourceRequest.notifyNumOnMainThread = slaveThreadNum;
    resourceRequest.notifyNumPerThread.assign(slaveThreadNum, 1);
    return HCCL_SUCCESS;
}
} // namespace ops_hccl

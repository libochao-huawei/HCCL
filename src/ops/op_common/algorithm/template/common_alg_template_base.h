/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef COMMON_ALG_TEMPLATE_BASE_H
#define COMMON_ALG_TEMPLATE_BASE_H

#include "template_utils.h"
#include "alg_param.h"
#include "alg_parse.h"

namespace ops_hccl {

// Template 属性结构体，子类按需覆盖成员值（用于 cost model 等场景判断 template 特征）
struct TemplateProp {
    AlgoType algoType = AlgoType::UNKNOWN;
};

class CommonAlgTemplateBase {
public:
    explicit CommonAlgTemplateBase() = default;
    explicit CommonAlgTemplateBase(
        const OpParam& param, const u32 rankId, const std::vector<std::vector<u32>>& subCommRanks);
    virtual ~CommonAlgTemplateBase() = default;

    // Template 属性，子类按需覆盖
    static constexpr TemplateProp props = {};

    // 模板 scratch 是否使用 acc+recv 双区、须与上游层级原地规约区隔离（DPU inter 只搬数：对端数据
    // 须落独立 recv 区、不能直接覆盖 acc 自身贡献，故 scratch 须排在上游输出区之后而非叠在其上）。
    // 默认 false（device 模板 write-reduce 同号槽、可在上游输出区内原地归约）；RhdDpuInter 特化为 true。
    // 作用域说明：本标志仅三级 executor（executor_3level.cc 基址/预算分支）消费。同一 RhdDpuInter
    // 模板也被 Dpu 二级注册（DpuReduceScatterSequenceMeshConcurRHD）绑定，但二级不消费本标志——
    // 二级 L1 的 hcclBuffBaseOff 恒 0（executor.cc 二级路径）、scratch 与上游交换同窗就地消费：
    // 二级只有一层上游（L0 终态即该层输出，无三层 executor 的 [0, R·C) 连乘原地规约区可叠），
    // acc/recv 与上游交换区按轮次全量覆盖、无跨层叠写冲突，且经 ST host_dpu_reducescatter_rhd 系列
    // 数据校验实证——故二级无需隔离、维持 hcclBuffBaseOff=0 口径。
    static constexpr bool kNeedsAccRecvScratchIsolation = false;

    virtual std::string Describe() const = 0;
    virtual HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest)
        = 0;
    virtual HcclResult GetRes(AlgResourceRequest& resourceRequest) const = 0;
    virtual u64 GetThreadNum() const = 0;
    virtual u64 CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType) = 0;

    // 单轮KernelRun的数据量上界（字节），UINT64_MAX表示不受限。默认取UB协议单条write指令的上限；
    // 模板在一轮内还会继续切分、或引擎不受该约束时按自身粒度覆写
    virtual u64 GetLoopLimit() const { return UB_MAX_DATA_SIZE; }

    virtual HcclResult
    KernelRun(const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource)
        = 0;
    virtual HcclResult FastLaunch(const OpParam& param, const TemplateFastLaunchCtx& tempFastLaunchCtx) = 0;
    virtual HcclResult CalcDataSplitByPortGroup(
        const u64 totalDataCount, const u64 dataTypeSize, const std::vector<ChannelInfo>& channels,
        std::vector<u64>& elemCountOut, std::vector<u64>& sizeOut, std::vector<u64>& elemOffset)
    {
        CalcDataSplitByPortGroupCommon(
            totalDataCount, dataTypeSize, channels, elemCountOut, sizeOut, elemOffset, channelsPerRank_,
            "CommonAlgTemplateBase/CalcDataSplitByPortGroup");
        return HcclResult::HCCL_SUCCESS;
    }

    virtual HcclResult SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels)
    {
        CHK_PRT_RET(channels.empty(), HCCL_ERROR("[SetchannelsPerRank] channels is empty."), HCCL_E_INTERNAL);
        channelsPerRank_ = CalcChannelsPerRank(channels);
        return HCCL_SUCCESS;
    }

    // NHR 双口径模板(数据切分按 min、线程按 max)专用：执行期下发资源阶段算好的全域一致切分下限，模板取
    // 本地 min 后(SetchannelsPerRank 或 reduce 模板的 KernelRun)调 ClampChannelsPerRankByDomainMin 钳制，
    // 保证 ±2^k 连接集跨 rank 不对称的布局(孤立分组)下收发两端切分口径一致。未下发时不钳制
    void SetDomainChannelMin(u32 domainChannelMin) { domainChannelMin_ = domainChannelMin; }

    // 是否在 CalcRes 里计算全域一致切分下限。默认关闭，由执行期会下发该值的 sole 执行器
    // (含 ReduceSoleExecutor)在资源阶段打开；执行期不下发的路径和复合执行器的 NHR 子模板不扫描
    void SetCalcDomainChannelMin(bool enable) { calcDomainChannelMin_ = enable; }

    // 本地最小链路数高于全域一致下限时采用全域值；线程数按未钳制的本地链路数申请，不少于钳制后的使用数
    void ClampChannelsPerRankByDomainMin(const char* templateName)
    {
        if (domainChannelMin_ != INVALID_UINT && domainChannelMin_ < channelsPerRank_) {
            HCCL_INFO(
                "[%s] domainChannelMin[%u] < local min[%u], adopt domain value.", templateName, domainChannelMin_,
                channelsPerRank_);
            channelsPerRank_ = domainChannelMin_;
        }
    }

    // 强制设置每rank通道数，绕过按拓扑计算的结果（用于DETERMINISTIC_STRICT等确定性场景）
    void ForceSetChannelsPerRank(u32 channelsPerRank) { channelsPerRank_ = channelsPerRank; }

protected:
    u32 channelsPerRank_ = 1;
    // 全域一致切分通道数下限(执行期由 sole 执行器经 SetDomainChannelMin 下发)，INVALID_UINT 表示未下发
    u32 domainChannelMin_ = INVALID_UINT;
    // 是否在 CalcRes 里计算全域一致切分通道数下限(见 SetCalcDomainChannelMin)，默认关闭
    bool calcDomainChannelMin_ = false;
};

} // namespace ops_hccl

#endif // COMMON_ALG_TEMPLATE_BASE_H

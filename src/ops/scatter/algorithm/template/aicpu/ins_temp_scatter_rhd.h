/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INS_TEMP_SCATTER_RHD_H
#define INS_TEMP_SCATTER_RHD_H

#include "alg_v2_template_base.h"
#include "executor_base.h"
#include "alg_data_trans_wrapper.h"
#include "cost_model.h"
#include "rhd_scatter_step.h"

namespace ops_hccl {

// Scatter RHD 设备侧模板（AICPU 二级 L1 / 三级 L1、L2；DPU 三级 L1 复用同一实例）。
// 步骤生成消费 rhd_scatter_step 骨架（GenRhdScatterSteps），区段字节换算消费公共函数
// template_utils（RhdSegToBytesUniform / RhdUnitStartOfRank），模板内不私有实现步骤公式。
// 合并发送硬约束：每步每通道一次批量提交——把该步全部 repeat 的连续子段聚合进同一个 SlicesList，
// 禁止按 slice 逐条提交或按 repeat 拆多次提交；多通道对合并后大段做 CalcDataSplitByPortGroupCommon 比例切分。
class InsTempScatterRHD : public InsAlgTemplateBase {
public:
    static constexpr TemplateProp props = {.algoType = AlgoType::RHD};
    InsTempScatterRHD() = default;
    explicit InsTempScatterRHD(
        const OpParam& param, const u32 rankId, // 传通信域的rankId，userRank
        const std::vector<std::vector<u32>>& subCommRanks);
    ~InsTempScatterRHD() override;

    static std::vector<CostModelParam> CalcCostCoeff(CalcCostCoeffParam param);

    std::string Describe() const override
    {
        std::string info = "Template of scatter RHD with tempRankSize ";
        info += std::to_string(templateRankSize_);
        return info;
    }

    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& tempAlgParams, TemplateResource& templateResource) override;
    u64 CalcScratchMultiple(BufferType inBuffType, BufferType outBuffType) override;
    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;
    u64 GetThreadNum() const override;
    HcclResult GetRes(AlgResourceRequest& resourceRequest) const override;
    void SetRoot(u32 root);
    // 运行时用实际 ChannelInfo 重算通道数（对齐 NHR :165 override）：建链描述符与运行时通道
    // 可能不一致（executor 过滤/合并后每对端条数变少），CalcRes 时从描述符算出的通道数不能反映运行时状态
    HcclResult SetchannelsPerRank(const std::map<u32, std::vector<ChannelInfo>>& channels) override;
    // Broadcast multi-loop 下由 executor 传入当前 loop 内最终会被完整重写的 scratch；
    // 未设置时 RearrangeToSigma 保留依赖整个输出尾部的兼容回退。
    void SetRearrangeScratch(void* ptr, u64 size);

    void GetNotifyIdxMainToSub(std::vector<u32>& notifyIdxMainToSub) override;
    void GetNotifyIdxSubToMain(std::vector<u32>& notifyIdxSubToMain) override;

private:
    HcclResult PreCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads) const;
    HcclResult PostCopy(const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads) const;
    // 非 2^N 多级流输入桥：交换 root（唯一持有数据方）的 ccl 由上游自然布局原地置换为 σ 布局
    // （跨层契约经 RhdUnitStartOfRank 换算；环循环节约一个元素暂存，排空舞步封口
    // 暂存的队列生命周期）。显式 scratch 不可用时回退接收缓冲尾段；2^N（σ=恒等）零开销跳过。
    HcclResult RearrangeToSigma(
        const OpParam& param, const TemplateDataParams& tempAlgParams, const std::vector<ThreadHandle>& threads) const;
    HcclResult RunRHD(
        const std::map<u32, std::vector<ChannelInfo>>& channels, const std::vector<ThreadHandle>& threads,
        const TemplateDataParams& tempAlgParams);
    // 单步单通道传输的切分上下文：CalcDataSplitByPortGroupCommon 按本步对端的通道表产出的三元组
    // （成组产出、成组消费）+ 通道下标
    struct RhdChannelSplit {
        const std::vector<u64>* elemCountOut = nullptr;
        const std::vector<u64>* sizeOut = nullptr;
        const std::vector<u64>* elemOffset = nullptr;
        u32 channelIdx = 0;
    };
    // 单步单通道聚合传输：把当前步骤的全部 repeat 子段聚合进一个 SlicesList 一次提交（对齐 NHR BatchSR 的批量模式）
    HcclResult ScatterStepAggregated(
        const RhdScatterStep& step, const std::map<u32, std::vector<ChannelInfo>>& channels,
        const std::vector<ThreadHandle>& threads, const TemplateDataParams& tempAlgParams, const RhdSegBytes& seg,
        const RhdChannelSplit& split) const;

    u64 processSize_{0};
    u64 count_{0};
    bool isDmaRead_{false};
    u32 maxChannelsPerRank_{1}; // 线程分配用（Max，对齐 AllGather RHD :81）
    void* rearrangeScratchPtr_{nullptr};
    u64 rearrangeScratchSize_{0};
};

} // namespace ops_hccl

#endif // INS_TEMP_SCATTER_RHD_H

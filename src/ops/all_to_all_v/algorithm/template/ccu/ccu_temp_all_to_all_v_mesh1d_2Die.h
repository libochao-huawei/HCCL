/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HCCLV2_CCU_TEMP_ALL_TO_ALL_V_MESH_1D_2DIE_H_
#define HCCLV2_CCU_TEMP_ALL_TO_ALL_V_MESH_1D_2DIE_H_

#include <array>
#include <set>
#include "utils.h"
#include "ccu_alg_template_base.h"
#include "ccu_kernel_alg_base.h"

namespace ops_hccl {

using RankId = u32;
using RankGroup = std::vector<RankId>;

struct Mesh2DieCacheCtx {
    uint32_t dieNum;
    bool is2Plus6;
    uint32_t kernelCount;
    std::vector<RankId> rankGroup[MAX_KERNEL_NUM_2DIE];
    std::set<RankId> closPeers;
    double dieSplitRatio = 1.0;
    // 固定槽位语义(FULLMESH本地拷贝+CLOS_MAJOR/CLOS_MINOR, 本模板不按拓扑重算;
    // 缓存字段仅为跨实例一致):
    // kernelWithMyRank[i]=槽i是否含本地拷贝(影响taskArgs的goSize排布); kernelType[i]=槽i的CLOS角色
    std::array<bool, MAX_KERNEL_NUM_2DIE> kernelWithMyRank = {true, false, false};
    std::array<uint32_t, MAX_KERNEL_NUM_2DIE> kernelType = {KERNEL_FULLMESH, KERNEL_CLOS_MAJOR, KERNEL_CLOS_MINOR};

    std::vector<char> Serialize() const
    {
        std::vector<char> buf;
        auto append = [&buf](const void* data, size_t len) {
            const char* p = static_cast<const char*>(data);
            buf.insert(buf.end(), p, p + len);
        };
        auto appendVec = [&buf](const std::vector<RankId>& v) {
            uint32_t sz = static_cast<uint32_t>(v.size());
            buf.insert(
                buf.end(), reinterpret_cast<const char*>(&sz), reinterpret_cast<const char*>(&sz) + sizeof(uint32_t));
            buf.insert(
                buf.end(), reinterpret_cast<const char*>(v.data()),
                reinterpret_cast<const char*>(v.data()) + sz * sizeof(RankId));
        };
        auto appendSet = [&buf](const std::set<RankId>& s) {
            uint32_t sz = static_cast<uint32_t>(s.size());
            buf.insert(
                buf.end(), reinterpret_cast<const char*>(&sz), reinterpret_cast<const char*>(&sz) + sizeof(uint32_t));
            for (auto& v : s) {
                buf.insert(
                    buf.end(), reinterpret_cast<const char*>(&v), reinterpret_cast<const char*>(&v) + sizeof(RankId));
            }
        };
        append(&dieNum, sizeof(uint32_t));
        append(&is2Plus6, sizeof(bool));
        append(&kernelCount, sizeof(uint32_t));
        for (uint32_t i = 0; i < MAX_KERNEL_NUM_2DIE; i++) {
            appendVec(rankGroup[i]);
        }
        appendSet(closPeers);
        append(&dieSplitRatio, sizeof(double));
        append(kernelWithMyRank.data(), kernelWithMyRank.size() * sizeof(bool));
        append(kernelType.data(), kernelType.size() * sizeof(uint32_t));
        return buf;
    }

    HcclResult Deserialize(const char* buf, size_t len)
    {
        size_t off = 0;
        auto read = [&off, buf, len](void* dst, size_t n) -> errno_t {
            if (off + n > len) {
                return ERANGE;
            }
            errno_t ret = memcpy_s(dst, n, buf + off, n);
            off += n;
            return ret;
        };
        auto readVec = [&off, buf, len](std::vector<RankId>& v) -> errno_t {
            if (off + sizeof(uint32_t) > len) {
                return ERANGE;
            }
            uint32_t sz;
            errno_t ret = memcpy_s(&sz, sizeof(uint32_t), buf + off, sizeof(uint32_t));
            off += sizeof(uint32_t);
            if (ret != EOK) {
                return ret;
            }
            if (sz == 0) {
                return EOK;
            }
            if (off + sz * sizeof(RankId) > len) {
                return ERANGE;
            }
            v.resize(sz);
            ret = memcpy_s(v.data(), sz * sizeof(RankId), buf + off, sz * sizeof(RankId));
            off += sz * sizeof(RankId);
            return ret;
        };
        auto readSet = [&off, buf, len](std::set<RankId>& s) -> errno_t {
            if (off + sizeof(uint32_t) > len) {
                return ERANGE;
            }
            uint32_t sz;
            errno_t ret = memcpy_s(&sz, sizeof(uint32_t), buf + off, sizeof(uint32_t));
            off += sizeof(uint32_t);
            if (ret != EOK) {
                return ret;
            }
            s.clear();
            for (uint32_t i = 0; i < sz; i++) {
                if (off + sizeof(RankId) > len) {
                    return ERANGE;
                }
                RankId v;
                ret = memcpy_s(&v, sizeof(RankId), buf + off, sizeof(RankId));
                off += sizeof(RankId);
                if (ret != EOK) {
                    return ret;
                }
                s.insert(v);
            }
            return EOK;
        };
        CHK_SAFETY_FUNC_RET(read(&dieNum, sizeof(uint32_t)));
        CHK_SAFETY_FUNC_RET(read(&is2Plus6, sizeof(bool)));
        CHK_SAFETY_FUNC_RET(read(&kernelCount, sizeof(uint32_t)));
        for (uint32_t i = 0; i < MAX_KERNEL_NUM_2DIE; i++) {
            CHK_SAFETY_FUNC_RET(readVec(rankGroup[i]));
        }
        CHK_SAFETY_FUNC_RET(readSet(closPeers));
        CHK_SAFETY_FUNC_RET(read(&dieSplitRatio, sizeof(double)));
        // 兼容旧缓存(字段不足时保留默认槽位语义): 仅原语义布局需此防御
        if (off + kernelWithMyRank.size() * sizeof(bool) + kernelType.size() * sizeof(uint32_t) <= len) {
            CHK_SAFETY_FUNC_RET(read(kernelWithMyRank.data(), kernelWithMyRank.size() * sizeof(bool)));
            CHK_SAFETY_FUNC_RET(read(kernelType.data(), kernelType.size() * sizeof(uint32_t)));
        }
        return HcclResult::HCCL_SUCCESS;
    }
};

class CcuTempAlltoAllVMesh1D2Die : public CcuAlgTemplateBase {
public:
    CcuTempAlltoAllVMesh1D2Die() = default;
    explicit CcuTempAlltoAllVMesh1D2Die(
        const OpParam& param, RankId rankId, const std::vector<std::vector<u32>>& subCommRanks);
    ~CcuTempAlltoAllVMesh1D2Die() override;

    std::string Describe() const override
    {
        return StringFormat("Template of alltoallv ccu mesh 1D 2Die with rankSize[%u]", templateRankSize_);
    }

    HcclResult CalcRes(
        HcclComm comm, const OpParam& param, const TopoInfoWithNetLayerDetails* topoInfo,
        AlgResourceRequest& resourceRequest) override;

    HcclResult KernelRun(
        const OpParam& param, const TemplateDataParams& templateDataParams,
        TemplateResource& templateResource) override;

    HcclResult FastLaunch(const OpParam& param, const TemplateFastLaunchCtx& tempFastLaunchCtx) override;

    void SetA2ASendRecvInfo(const A2ASendRecvInfo& sendRecvInfo);

private:
    HcclResult PartitionChannels(
        HcclComm comm, const std::vector<HcclChannelDesc>& channelDescs,
        std::map<u32, std::vector<HcclChannelDesc>>& rankIdToChannelDesc);
    void FillRankGroupTaskArgs(
        uint32_t kernelIdx, const Mesh2DieCacheCtx& cacheCtx, const LoopGroupConfig& config,
        std::vector<uint64_t>& taskArgs);
    HcclResult SaveCacheCtx(HcclComm comm, const OpParam& param);
    HcclResult LoadCacheCtx(const OpParam& param, Mesh2DieCacheCtx& cacheCtx);
    // 按dieSplitRatio计算peer级切分大小, 以splitAlignUnit_(元素粒度)对齐;
    // 返回值: major份大小(≤size), minor=size-major
    uint64_t CalcMajorSliceSize(uint64_t size) const;

    const uint32_t DIE_NUM = 2;

    bool is2Plus6_ = false;
    uint32_t kernelCount_ = 2;
    uint32_t fullmeshDieId_ = 0;
    double dieSplitRatio_ = 1.0;
    // 按带宽比切分per-peer数据时的对齐粒度(字节): send/recv类型大小的较大值,
    // 保证切分点不落在数据元素中间; 侧大小为0由kernel侧按sendSize==0跳过该peer搬运。
    uint64_t splitAlignUnit_ = 1;

    std::array<std::vector<HcclChannelDesc>, MAX_KERNEL_NUM_2DIE> kernelChannels_;
    std::array<RankGroup, MAX_KERNEL_NUM_2DIE> kernelRankGroup_;
    std::array<bool, MAX_KERNEL_NUM_2DIE> kernelWithMyRank_ = {true, false, false};
    std::array<uint32_t, MAX_KERNEL_NUM_2DIE> kernelType_ = {KERNEL_FULLMESH, KERNEL_CLOS_MAJOR, KERNEL_CLOS_MINOR};
    std::map<uint32_t, std::vector<HcclChannelDesc>> rankIdToChannelDesc_;
    std::set<RankId> closPeers_;

    A2ASendRecvInfo localSendRecvInfo_;
};

} // namespace ops_hccl
#endif // HCCLV2_CCU_TEMP_ALL_TO_ALL_V_MESH_1D_2DIE_H_

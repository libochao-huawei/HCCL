/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_testcase_common.h"
#include "selected_algo_log_stub.h"
#include "host_dpu_flow_log_stub.h"

class ST_SCATTER_DPU_TEST : public ::testing::Test {
protected:
    void SetUp() override
    {
        ResetAlgEnvConfigInitState();
        // 设置展开模式为HOST_TS
        setenv("HCCL_OP_EXPANSION_MODE", "AI_CPU", 1);
        setenv("ENABLE_HOSTDPU_FOR_LLT", "1", 1);
        setenv("HCCL_INDEPENDENT_OP", "1", 1);
    }
    void TearDown() override
    {
        unsetenv("HCCL_OP_EXPANSION_MODE");
        unsetenv("ENABLE_HOSTDPU_FOR_LLT");
        unsetenv("HCCL_INDEPENDENT_OP");
        unsetenv("HCCL_ENABLE_OPEN_AICPU");
    }
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(ST_SCATTER_DPU_TEST, test_aicpu_scatter_mesh1dnhr_success_2x2_root0_fp16_small_data)
{
    TopoMeta topoMeta{{{0}, {0}}};
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP16);
}

TEST_F(ST_SCATTER_DPU_TEST, test_aicpu_scatter_mesh1dnhr_success_2x4_root0_fp32_small_data)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunScatterTest(1, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP32);
}

TEST_F(ST_SCATTER_DPU_TEST, test_aicpu_scatter_mesh1dnhr_success_2x2_root0_int32_small_data)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}}};
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
}

TEST_F(ST_SCATTER_DPU_TEST, test_aicpu_scatter_mesh1dnhr_success_3x2_root0_uint64_small_data)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}, {0, 1}}};
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_UINT64);
}

TEST_F(ST_SCATTER_DPU_TEST, test_aicpu_scatter_mesh1dnhr_success_3x4_root0_fp32_big_data)
{
    TopoMeta topoMeta{{{0, 1, 2, 3}, {0, 1, 2, 3}, {0, 1, 2, 3}}};
    RunScatterTest(3, topoMeta, 400 * 1024 * 1024, HcclDataType::HCCL_DATA_TYPE_FP32);
}

TEST_F(ST_SCATTER_DPU_TEST, test_aicpu_scatter_mesh1dnhr_success_2x8_root0_int8_big_data)
{
    TopoMeta topoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}}};
    RunScatterTest(6, topoMeta, 400 * 1024 * 1024, HcclDataType::HCCL_DATA_TYPE_INT8);
}

// ===== Scatter RHD（DPU 二级/三级，preferred-only：HCCL_ALGO 显式配置选路）=====
// host-DPU 形态（ENABLE_HOSTDPU_FOR_LLT）下二级链式形态选中 DpuScatterSequenceMeshConcurRHD
// （模板按 isDpuThreadEnabled 分流，未设 ST_HCOMM_VERSION 时走老接口：单次 DPURunInfo 共享内存请求）。
class ST_SCATTER_RHD_DPU_TEST : public ::testing::Test {
protected:
    void SetUp() override
    {
        ResetAlgEnvConfigInitState();
        // 清空选路命中记录（防上一用例残留，见 ExpectAlgoHit）
        ResetSelectedAlgoLog();
        setenv("HCCL_OP_EXPANSION_MODE", "AI_CPU", 1);
        setenv("ENABLE_HOSTDPU_FOR_LLT", "1", 1);
        setenv("HCCL_INDEPENDENT_OP", "1", 1);
    }
    void TearDown() override
    {
        unsetenv("HCCL_ALGO");
        unsetenv("HCCL_OP_EXPANSION_MODE");
        unsetenv("ENABLE_HOSTDPU_FOR_LLT");
        unsetenv("HCCL_INDEPENDENT_OP");
        unsetenv("HCCL_ENABLE_OPEN_AICPU");
    }
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// DPU 二级 2^N：2x2，root0（主路径）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_2x2_root0_int32_small_data)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
}

// DPU 二级非 2^N（r=1，d1=3）：3x2，root2（root 压边缘）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_3x2_root2_fp32_small_data)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}, {0, 1}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(2, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP32);
}

// DPU 二级非 2^N（r=2，d1=6）：6x2，root0
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_6x2_root0_fp16_small_data)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP16);
}

// σ 暂存借用回归（DPU 侧）：input 不可变——若 σ 暂存错误借用全局 root 的 param.inputPtr
// 首份（2 级 L1 root=全局 root，指针有效但脏写用户 sendbuf 违反契约）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_6x2_root0_fp16_small_data_input_immutable)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTestInputImmutable(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP16);
}

// DPU 三级（2x6x2，d1=6 非 2^N σ、root=3 非 0 槽位）：root 经 tempAlgParams 序列化传
// device 侧实例——若 GenInterTemplateParams1/2 漏填该字段，device 侧恒用默认 0，
// 跨 pod 的 rootAlgRank 与 σ 置换全部错位（本用例为该路径首个 ST 覆盖）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_3level_2x6x2_root3_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 2, 6, 2);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd,level2=rhd}", 1);
    RunScatterTest(3, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
}

// DPU 三级 d1=1 退化拓扑 2x1x8（root=11 在 pod1）：中间层单实例（infos[1][0].size()==1）触发 skipLevel1_——
// resReq1 跳过、channels[1] 留空、L1 模板不建、L1 scratch 乘子取 1，L0 直出 HCCL_BUFFER 交 L2 跨 pod；
// 删 skipLevel2_ 后为仅存的层级退化路径，本轮重构后首个 ST 覆盖（对齐 all_gather DPU 三级 2x1x8）。
// root 取非 0 pod，同时覆盖 L2 层内 root 换算与 root 在对端 pod 时的 L0 绕路
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_3level_2x1x8_root11_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 2, 1, 8);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd,level2=rhd}", 1);
    RunScatterTest(11, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHDRHD");
}

// DPU 二级 d0=1 2^N 主路径：4x1（每 server 单卡，框内无对端）——L0 绕路退化 root 本机
// staging（PreCopy），全量经 L1 host DPU RHD（HOSTCPU 引擎，不受 matcher d0=1 门限限制）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_4x1_root0_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 4, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 + root 非 0 槽位：4x1 root2——层内 root 换算（root/d0*d0 + myRank%d0）
// 退化为恒等的口径验证
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_4x1_root2_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 4, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(2, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 d1=9（r=1）：9x1 root0——镜像 9x2 的非 2^N 建链回归（RHD ±2^k 外的
// ±3 距离连接集，d1 同为 9）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_9x1_root0_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 9, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 d1=5（r=1）+ root 非 0：5x1 root2 FP32——R=5（d1=5 同 5x2，仅 L0 塌缩）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_5x1_root2_fp32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 5, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(2, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 d1=6（r=2）：6x1 root0 FP16——镜像 6x2 的配对式非 2^N
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_6x1_root0_fp16_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 6, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP16);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 input immutable：6x1 root0 FP16——退化 L0 staging 不得改写用户 sendbuf
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_6x1_root0_fp16_small_data_input_immutable)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 6, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTestInputImmutable(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP16);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 大数据多 loop：8x1 root6 INT8 400MB——R=8（d1=8 同 2x8 的 L1 域口径），loop 尾段 +
// d0=1 下容量公式（除 d1、root staging=全量）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_8x1_root6_int8_big_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 8, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(6, topoMeta, 400 * 1024 * 1024, HcclDataType::HCCL_DATA_TYPE_INT8);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级大 p 多 loop：2x8，root6（大数据，loop 尾段）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_2x8_root6_int8_big_data)
{
    TopoMeta topoMeta{{{0, 1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(6, topoMeta, 400 * 1024 * 1024, HcclDataType::HCCL_DATA_TYPE_INT8);
}

// DPU 二级非 2^N（r=1，d1=9）：9x2，root0——DPU 模板建链同病（HighestHostRoce 内嵌同一
// ±2^k 连接集），修复的 DPU 侧回归用例（症状同设备侧：RunRhdSteps 找不到对端链路）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_9x2_root0_int32_small_data)
{
    TopoMeta topoMeta{{{0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
}

// DPU 二级 d0=1 跨 pod：2x4x1（2 超节点 × 4 server × 1 rank，topoLevelNums=3）——二级层级
// 硬门删除（max=2）后此拓扑首次可进二级匹配；二级分解 d0=1 → d1=8 横跨两 pod，L1 RHD ±2^k
// 代表组 ±4 须直接为跨 pod 对端建 host 链（不经 L2）——单 pod 4x1~9x1 系列零覆盖的跨 pod
// 路径首个 ST；选路命中经 ExpectAlgoHit 自证（防静默回退三级/默认算法）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_2x4x1_root0_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 2, 4, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// DPU 二级 d0=1 跨 pod + root 在对端 pod：2x4x1 root5（pod1）——L0 绕路退化 root 跨 pod
// 读取与层内 root 换算恒等口径（镜像单 pod 4x1 root2）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_2level_2x4x1_root5_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 2, 4, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(5, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurRHD");
}

// 三级 RHD 显式点名遇 L0 非对称（[2,4] 混合 server 尺寸）→ 选路期拒绝 → 回退自动
// 选路，用例不挂（钉住"配错回退而非运行期报错"）；对称三级不受影响（对照 2x6x2）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_dpu_3level_l0asym_24x2_fallback_int32_small_data)
{
    // 2 pod × [2,4] server（非对称）× 12 rank，三层拓扑
    TopoMeta topoMeta{{{{0, 1}, {0, 1, 2, 3}}, {{0, 1}, {0, 1, 2, 3}}}};
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd,level2=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    // 回退自证：三级 RHD 未被选中
    EXPECT_TRUE(strstr(GetSelectedAlgoLog(), "RHDRHD") == nullptr)
        << "3level RHD should be rejected by L0-asym precond and fall back, actual: [" << GetSelectedAlgoLog() << "]";
}

// Aicpu 二级 RHD 显式点名遇 d0=1（4x1，GCD=1）→ Level1Nhr 检查拒绝 → 回退自动选路
// （非 HOSTCPU 引擎不吃 d0=1；DPU 二级 HOSTCPU 豁免不受影响）
TEST_F(ST_SCATTER_RHD_DPU_TEST, st_scatter_rhd_aicpu_2level_4x1_fallback_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 1, 4, 1);
    setenv("ENABLE_HOSTDPU_FOR_LLT", "0", 1); // AICPU 形态：点名链解析到 Aicpu 变体
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=rhd}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    // 回退自证：aicpu 二级 RHD 未被选中
    EXPECT_TRUE(strstr(GetSelectedAlgoLog(), "AicpuScatterSequenceMeshConcurRHD") == nullptr)
        << "aicpu 2level RHD should be rejected by GCD=1 precond and fall back, actual: [" << GetSelectedAlgoLog()
        << "]";
}

// ===== Scatter NHR 三级（DPU，preferred-only：HCCL_ALGO 显式配置选路）=====
// host-DPU 形态三级topo形态选中 DpuScatterSequenceMeshConcurNHRNHR。
// NHR 配置：hcomm>=9.3.0 时走 DPU 线程新流程（IsHostDpuThreadNewFlowEnabled），
// ST 版本桩默认 9.0.0 低于门控，须打到 9.3.0 才能覆盖（notifyIdx 错槽位会等待挂死，用例超时可见）。
constexpr const char* ST_HCOMM_VERSION_9_3_0 = "90300000";

class ST_SCATTER_NHR_DPU_TEST : public ::testing::Test {
protected:
    void SetUp() override
    {
        ResetAlgEnvConfigInitState();
        // 清空选路命中记录
        ResetSelectedAlgoLog();
        // 清空 HostDPU 新流程命中记录
        ResetHostDpuFlowLog();
        setenv("HCCL_OP_EXPANSION_MODE", "AI_CPU", 1);
        setenv("ENABLE_HOSTDPU_FOR_LLT", "1", 1);
        setenv("HCCL_INDEPENDENT_OP", "1", 1);
        setenv("ST_HCOMM_VERSION", ST_HCOMM_VERSION_9_3_0, 1);
    }
    void TearDown() override
    {
        unsetenv("HCCL_ALGO");
        unsetenv("HCCL_OP_EXPANSION_MODE");
        unsetenv("ENABLE_HOSTDPU_FOR_LLT");
        unsetenv("HCCL_INDEPENDENT_OP");
        unsetenv("HCCL_ENABLE_OPEN_AICPU");
        unsetenv("ST_HCOMM_VERSION");
    }
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// DPU 三级 d0=1：2x2x1（每 server 单卡）root1 fp32——L0 绕路退化
// 全量经 L1 host NHR（仅 root 所在 pod）+ L2 DpuNHR 跨 pod
TEST_F(ST_SCATTER_NHR_DPU_TEST, st_scatter_nhr_dpu_3level_2x2x1_root1_fp32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 2, 2, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=nhr,level2=nhr}", 1);
    RunScatterTest(1, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurNHRNHR");
    ExpectHostDpuNewFlowHit();
}

// DPU 三级 d0=1 ：4x2x1 root5 fp16——8 rank，podSize=2，root5
TEST_F(ST_SCATTER_NHR_DPU_TEST, st_scatter_nhr_dpu_3level_4x2x1_root5_fp16_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 4, 2, 1);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=nhr,level2=nhr}", 1);
    RunScatterTest(5, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_FP16);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurNHRNHR");
    ExpectHostDpuNewFlowHit();
}

// DPU 三级常规：2x2x2 root0 int32——非退化拓扑同链路（L0 框内绕路 + L1/L2 NHR）
TEST_F(ST_SCATTER_NHR_DPU_TEST, st_scatter_nhr_dpu_3level_2x2x2_root0_int32_small_data)
{
    TopoMeta topoMeta;
    GenTopoMeta(topoMeta, 2, 2, 2);
    setenv("HCCL_ALGO", "scatter:sequence{level0=meshconcur,level1=nhr,level2=nhr}", 1);
    RunScatterTest(0, topoMeta, 100, HcclDataType::HCCL_DATA_TYPE_INT32);
    ExpectAlgoHit("DpuScatterSequenceMeshConcurNHRNHR");
    ExpectHostDpuNewFlowHit();
}

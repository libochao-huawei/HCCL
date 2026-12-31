# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# 仓库 include/ 下的 hccl.h（HCCL 公开 API umbrella）是 op_common.h 等生产头 #include "hccl.h" 的来源。
# 多个既有 UT 目标（alg_attrs/selector_engine/selector_mapper/reduce_scatter_* 等）编译生产代码时都缺 hccl.h，
# 此处目录级补上是覆盖这些目标的唯一低侵入方式；逐目标 target_include_directories 会改到本 PR 之外的文件。
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../include)

add_subdirectory(common/prepare_ut_env)
add_subdirectory(aiv_template_selector)
add_subdirectory(common/alg_parse)
add_subdirectory(common/topo_match)
add_subdirectory(common/adapter_error_manager)
add_subdirectory(common/stuck_detect_counter)
add_subdirectory(reduce_scatter_selector)
add_subdirectory(common/executor)
add_subdirectory(broadcast_sequence_executor)
add_subdirectory(common/channel_process_link)
add_subdirectory(common/ccu_resource_expansion)
# exec_timeout: op_common.cc SetExecTimeout 对 HCCL_EXEC_TIMEOUT 小数秒的向上取整。
add_subdirectory(common/exec_timeout)
# white_box_guards: 序列化反序列化边界校验、图模式资源计算零值守卫的防御性 UT。
add_subdirectory(common/white_box_guards)
# sym_mem_gate: 对称内存公共层门禁矩阵（opType/算法白名单/类型门禁/input侧探测策略/探测失败回退）
add_subdirectory(common/sym_mem_gate)
# aclgraph_zero_copy_gate: aclgraph零拷贝gate UT（白名单矩阵/gate条件组合/tag追加与无空间回退/
# seq分桶含send-recv同pair同号），直编op_common.cc/stream_capture.cc + 捕获态可控桩
add_subdirectory(common/aclgraph_zero_copy_gate)
# driver_version_str: GetDriverVersionStr 真实实现 UT（直编 hcomm_dlsym.cc + aclsysGetVersionStr 桩）
add_subdirectory(common/driver_version_str)
add_subdirectory(common/template_utils)
# aiv_replay_addr_resolver: AIV 指令缓存录制/回放地址归属分派 UT（类型分派/下溢防御/
# DEFAULT 拒缓存/回放基址还原），纯头实现直编，无生产闭包依赖。
add_subdirectory(common/aiv_replay_addr_resolver)
add_subdirectory(common/alg_rank)
add_subdirectory(selector_engine)
add_subdirectory(op_graph_utils)
# reduce_scatter_nhr_dpu: NHR DPU 模板 host 半（几何/布局/序列化/KernelRun 错误路径），
# 定义 AICPU_COMPILE 裁掉 RunNHR；DPU 半由 common/hostdpu_inline_reduce 覆盖。
add_subdirectory(reduce_scatter_nhr_dpu)
# all_gather_rhd_dpu: AllGather RHD DPU 模板真实 KernelRun 的 UT（batch 模式守卫的恢复次数、DPU 线程新路径的四步握手），
# 编入生产模板源及其基类；DpuBatchTransfer 与 HCOMM 原语由 ag_rhd_test_stubs.cc 桩满足。
add_subdirectory(all_gather_rhd_dpu)
# barrier_rhd_dpu: Barrier RHD DPU 模板真实 KernelRun 的 UT（DPU 线程新路径的四步握手、共享内存老路径的调用序列），
# 编入生产模板源；DpuSendRecvWrite 与 HCOMM 原语由 barrier_rhd_test_stubs.cc 桩满足。
add_subdirectory(barrier_rhd_dpu)
add_subdirectory(common/hostdpu_inline_reduce)
add_subdirectory(alltoall_hier)
add_subdirectory(hccl_gen_task_superkernel)
add_subdirectory(aicpu_task_cache)
# alltoall_nda: InsTempDpuAlltoAllMeshNda 的窗口收发、Mesh 批量握手和连续切片合并测试。
add_subdirectory(alltoall_nda)
# alltoall_nda_selector: AlltoAllAutoSelector::SelectNdaAlgo 生产实现 UT（空拓扑/层级边界/
# 输入输出重叠/level0Topo 形状守卫），复用 selector_engine 的 auto_selector_base 桩。
add_subdirectory(alltoall_nda_selector)
# kernel_launch_gate: AICPU 控核门控（判定边界/fail-open/降级）与延迟守卫（Commit/析构恰好一次）UT，双目标
add_subdirectory(kernel_launch_gate)
# alg_attrs: 选路过滤修复的生产注册直连 UT（AllToAllV/VC Pairwise、AllGather SoleNHR）。
# wrap 编译单元以 #include 生产源文件的方式执行 REGISTER_ALG_ATTRS 注册（屏蔽
# REGISTER_EXEC_V2，避免实例化 executor/模板代码），断言 AlgAttrsRegistry 中
# topoCustomCheck/topoPriorityCheck/opCustomCheck 的真实生产行为。
add_subdirectory(alg_attrs)
# selector_mapper: AlgoNameMapper 真实现 UT（Lookup 全映射/miss/Init 幂等/晚注册检测）
add_subdirectory(selector_mapper)
# tuner: tuner_setup.cc 宿主侧 UT（dlopen/header 校验/Create 回退/Copy 回滚/幂等/Update 路径）
add_subdirectory(tuner)
# order_launch：ACLGRAPH 入图链路 UT（ST 保序线程按设计桩为 0 不可达，由 UT 提供回归保护）
add_subdirectory(order_launch)
# reduce_scatter_seq64: RS/AR AicpuReduce 模板 cost 建模 + MeshNHRAicpuReduce attrs 注册准入。
# 测 src/ 产品代码，与 alltoall_hier 同级无条件注册；注意 build.sh -u 的 UT 构建不传
# ENABLE_EXPERIMENTAL，放入下方 if(ENABLE_EXPERIMENTAL) 分支将不被 -u 覆盖。
add_subdirectory(reduce_scatter_seq64)
# reduce_scatter_meshchunk_concur: MeshChunkConcur 模板（槽位寻址/scratch乘数/线程数/带宽分流）UT。
add_subdirectory(reduce_scatter_meshchunk_concur)
# all_reduce_meshchunk_concur: MeshChunkConcur 作为 AllReduce 序列 RS 段的 costmodel 形态 UT。
add_subdirectory(all_reduce_meshchunk_concur)
# order_preserved_group: 保序 RS 分组模板 PCIe 布局 UT。
add_subdirectory(order_preserved_group)
# all_gather_mesh_1d_detour: AllGather/ReduceScatter ZAxisDetour CalcRes/SetchannelsPerRank 单 rank 零通道放行 /
# 多 rank 零通道拦截 UT。通道申请返回空集，直接命中放行/拦截分支。
add_subdirectory(all_gather_mesh_1d_detour)
# nhr_unequal_channels: reduce_scatter/broadcast/all_reduce/all_gather/scatter 五个 NHR 模板链路数不等的 min/max 契约 UT。
# SetchannelsPerRank 后切分按最小链路数、线程按最大链路数，空通道图按内部错误拒绝。
add_subdirectory(nhr_unequal_channels)
add_subdirectory(alltoall_aiv)
# alltoall_urma_aiv: AIV直驱URMA AllToAllV kernel（Mesh1D）的 CPU 桩级覆盖，重点是奇偶rankSize分轮
# 配对全集性、核间对端均分(remainder)与空闲核旁路、notify 1/2 双值协议多轮清零复用推进（调度器死锁
# 检测兜底）、多通道按元素个数切分守恒、own 数据 sendCounts!=recvCounts 时 min 防御。
add_subdirectory(alltoall_urma_aiv)
# all_gather_urma_aiv: AIV直驱URMA AllGather kernel（Mesh1D）的 CPU 桩级覆盖，重点是跨框本卡拷贝多核
# 32B对齐切分与尾核收尾、少核重叠(先传输后拷贝)死锁收敛、框内input==output短路、超额核只出SYNC。
add_subdirectory(all_gather_urma_aiv)
add_subdirectory(all_gather_aiv)
# batch_send_recv_aiv: BSR AIV kernel（Mesh1D）的 CPU 桩级覆盖，重点是 tag 只由轮次决定（不再读写通信域
# 共享的 tag 计数器）、收发两侧 flag 编址一致、数据经 sender bucket 的端到端落点与屏障活跃对端筛选。
add_subdirectory(batch_send_recv_aiv)
# batch_send_recv_host: 同一算子的 host 侧覆盖（模板与 executor 源文件），重点是 tag 值域隔离与回绕、
# 同一 pair 收发两侧切片对齐、对端分桶与自收发配对、DFX 口径、增量建链的对端集合与算法准入门槛。
add_subdirectory(batch_send_recv_host)
# reduce_scatter_aiv: RS 写语义 kernel（LocalTree / BigData）的 CPU 桩级覆盖，含 flag 依赖与输出平铺校验。
add_subdirectory(reduce_scatter_aiv)
# scatter_aiv: Scatter AIV kernel（按段多核与原路径）的 CPU 桩级覆盖，含 flag 依赖与输出平铺校验。
add_subdirectory(scatter_aiv)
# broadcast_aiv: Broadcast AIV kernel（按段多核与原路径）的 CPU 桩级覆盖，含 flag 依赖与输出平铺校验。
add_subdirectory(broadcast_aiv)
# reduce_aiv: Reduce pull 语义 kernel（MultiCore / MultiRank）的 CPU 桩级覆盖，
# 含 flag 依赖与死锁、发布区不被归约写覆盖、跨卡读源已发布、root 输出平铺、SyncAll 配平校验。
add_subdirectory(reduce_aiv)
# all_reduce_aiv: AllReduce TwoShot(多核路径/少核路径) 的 CPU 桩级覆盖，校验项同 reduce_aiv。
add_subdirectory(all_reduce_aiv)
# allreduce_aiv: AllReduce TwoShot 写语义 kernel 的 CPU 桩级覆盖。
add_subdirectory(allreduce_aiv)
add_subdirectory(comm_negotiation)
add_subdirectory(hostdpu_feature_negotiation)
# ccu_fallback: CCU 协商降级策略层覆盖（协商基础设施失败降级 aicpu / 资源不足回退 / 缓存命中路径）
add_subdirectory(ccu_fallback)
add_subdirectory(reduce)
# scatter_rhd: Scatter RHD 主体步骤生成（消费 template_utils 公共函数族），注册同 reduce_scatter_seq64
# —— build.sh -u 不传 ENABLE_EXPERIMENTAL，须无条件注册才会被 -u 覆盖。
add_subdirectory(scatter_rhd)
# reduce_scatter_rhd / all_gather_rhd: ReduceScatter、AllGather 的 RHD 模板提交路径
# （每一步按对端的通道数提交，AllGather 另聚合每步的 repeat），桩为 test/ut/common/rhd_ut_stub.cc，
# 注册方式同上
add_subdirectory(reduce_scatter_rhd)
add_subdirectory(all_gather_rhd)
# sym_win_dlsym: host 侧通信域 rank → LSA WorldTeam memberId 映射与取址语义覆盖。
add_subdirectory(sym_win_dlsym)
# recursive_executor 测试仅在 --experimental 构建（ENABLE_EXPERIMENTAL=ON）时编译
if(ENABLE_EXPERIMENTAL)
    add_subdirectory(all_gather_nhr_dual)
    add_subdirectory(hdd_k)
    add_subdirectory(reduce_scatter_birs)
    add_subdirectory(recursive_executor)
    add_subdirectory(all_reduce_biar)
    add_subdirectory(reduce_scatter_v_birs)
endif()

# cann/hccl：HCCL集合通信库

简体中文 | [English](../en/cann-hccl.md)

[返回资料总览](../../README.md)

本节收录cann/hccl仓docs目录下的文档，分为架构说明、编译构建、设计提案（RFC）、用户指南与API参考五个部分。

本页内容：

- [架构说明](#架构说明)
- [编译构建](#编译构建)
- [设计提案（RFC）](#设计提案rfc)
- [用户指南](#用户指南)
- [API参考](#api参考)

## 架构说明

- [HCCL & HCOMM软件架构简介](../../zh/architecture/architecture-brief.md)：大模型训练与推理等同于多卡协同，通信是扩展瓶颈。本文说明HCCL与HCOMM的分层架构、核心模块职责与模块间依赖关系。

## 编译构建

- [源码构建](../../zh/build/build.md)：介绍HCCL源码构建、安装与测试，环境准备可选择Docker部署或宿主机部署。
- [pre-commit工具使用指导](../../zh/build/pre-commit-guide.md)：pre-commit是一个Git Hooks框架，用于在git commit时自动运行代码检查和格式化工具。本项目已配置clang-format与开源合规检查。

## 设计提案（RFC）

- [RFC文档目录](../../zh/rfcs/README.md)：HCCL仓的技术方案设计文档存放目录，用于在编码实现前对齐方案、沉淀设计决策。
- [RFC登记索引](../../zh/rfcs/INDEX.md)：登记所有已分配的RFC编号。新增RFC前，需先在本表领取最小未使用编号。
- [RFC Template](../../zh/rfcs/0000-template.md)：RFC编写模板，给出做什么、为什么这么做的结构。评审者读完应能在30秒内抓到核心决策与依据，后文皆为支撑。
- [RFC：Batch Invariant ReduceScatter (BIRS)算法](../../zh/rfcs/0001-add-batch-invariant-reducescatter.md)：BIRS（Batch Invariant ReduceScatter，批大小不变的ReduceScatter）在批大小变化时保持归约顺序不变，使结果比特级可重现，大消息下带宽利用率优于RHD算法。
- [RFC：HCCL-ALGO-Plugin —— HCCL自定义算法扩展框架](../../zh/rfcs/0002-HCCL-ALGO-Plugin.md)：HCCL-ALGO-Plugin为HCCL提供自定义算法扩展框架，允许用户在不修改HCCL核心代码的前提下，针对已有算子扩展自定义算法。
- [RFC：集合通信Executor统一算法结构方案](../../zh/rfcs/0003-executor-template-refactor.md)：提出以HcclAlgorithm为静态算法描述、以OpsExecutor为通用解释器、以Template为单层执行单元、以CommPlanner为通信计划生成器的HCCL算法框架。

## 用户指南

- [HCCL集合通信库用户指南](../../zh/user_guide/README.md)：HCCL的完整用户指南，覆盖概念、环境准备、快速入门、框架集成、性能分析与故障诊断，下设集群信息配置、集合通信算法介绍、通信算子支持度清单、故障诊断、环境变量参考与性能分析六章。各章的具体文档见章节目录页。
- [集群信息配置](../../zh/user_guide/cluster_info_config/README.md)：通过rank table文件或环境变量配置参与集合通信的NPU资源信息，按Atlas推理系列、Atlas训练系列、Atlas A2系列、Atlas A3系列、Ascend 950PR&950DT系列与Ascend 960DT系列分别给出配置模板。
- [集合通信算法介绍](../../zh/user_guide/coll_algo_intro/README.md)：HCCL采用的集合通信算法，包括Mesh、Ring、RHD、NB、NHR、Pairwise、Pipeline、Star与AHC，以及分级通信的原理与流程。
- [通信算子支持度清单](../../zh/user_guide/comm_ops_support_list/README.md)：各产品型号对集合通信算子与点对点通信算子的支持情况，按Atlas推理系列、Atlas训练系列、Atlas A2系列、Atlas A3系列、Ascend 950PR&950DT系列与Ascend 960DT系列分列。
- [故障诊断](../../zh/user_guide/fault_diagnosis/README.md)：通信域初始化、参数面建链、任务下发执行三个阶段常见故障的定位方法，按错误码组织，覆盖环境变量配置异常、rank table加载失败、集群信息协商与校验失败、建链超时、SDMA与CQE报错、进程卡死或心跳丢失等场景。
- [环境变量参考](../../zh/user_guide/hccl_env/README.md)：HCCL与HCOMM的环境变量，按功能、性能、网络、调试、可靠性与安全六类组织，并附Server间与超节点间通信算法的支持度列表。
- [性能分析](../../zh/user_guide/perf_analysis/README.md)：使用Profiling工具定位集合通信性能问题，覆盖数据采集、数据分析、通信算子行为分析、快慢卡与网络拥塞丢包等场景。

## API参考

- [HCCL头文件与库文件说明](../../zh/api_ref/hccl_header_and_lib.md)：HCCL（Huawei Collective Communication Library，华为集合通信库）基于昇腾AI处理器，提供单机/多机环境下的高性能集合通信与点对点通信能力，是CANN的核心组件之一。
- [集合通信](../../zh/api_ref/comm_op_interface/collective_comm.md)：HCCL集合通信接口提供Broadcast、AllGather、AllReduce、Reduce、ReduceScatter、AlltoAll等原语，支持多节点间的数据广播、归约、收集和分发操作。
- [点对点通信](../../zh/api_ref/comm_op_interface/p2p_comm.md)：HCCL提供不同粒度的点对点通信接口，包括单rank到单rank的单收单发接口，以及多个rank之间的批量收发接口。

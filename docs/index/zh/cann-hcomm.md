# cann/hcomm：HCOMM通信基础库

简体中文 | [English](../en/cann-hcomm.md)

[返回资料总览](../../README.md)

本节收录cann/hcomm仓docs目录下的文档，分为ACL Graph集成、架构说明、编译构建、通信算子开发指南、设计提案（RFC）、错误码与API参考七个部分。

本页内容：

- [ACL Graph集成](#acl-graph集成)
- [架构说明](#架构说明)
- [编译构建](#编译构建)
- [通信算子开发指南](#通信算子开发指南)
- [设计提案（RFC）](#设计提案rfc)
- [错误码](#错误码)
- [API参考](#api参考)

## ACL Graph集成

- [Aclgraph介绍](https://gitcode.com/cann/hcomm/blob/master/docs/zh/aclgraph/aclgraph_introduction.md)：PyTorch框架默认采用Eager模式，单算子下发后立即执行。本文说明在图模式下将通信算子捕获进ACL Graph的集成方式与限制。

## 架构说明

- [HCCL架构文档](https://gitcode.com/cann/hcomm/blob/master/docs/zh/architecture/README.md)：HCCL软件架构的文档目录，并说明模块化设计、平台抽象与可扩展性三条架构原则。
- [HCCL & HCOMM软件架构简介](https://gitcode.com/cann/hcomm/blob/master/docs/zh/architecture/architecture-brief.md)：大模型训练与推理等同于多卡协同，通信是扩展瓶颈。本文说明HCCL与HCOMM的分层架构、核心模块职责与模块间依赖关系。
- [系统概述](https://gitcode.com/cann/hcomm/blob/master/docs/zh/architecture/overview.md)：给出HCOMM的分层架构、核心模块职责与模块间依赖关系，正文以架构图与表格呈现。
- [基础通信模块](https://gitcode.com/cann/hcomm/blob/master/docs/zh/architecture/base_comm/README.md)：与业务无关的底层模块，封装底层硬件与协议，为上层框架提供统一的通信能力。
- [集合通信域管理模块](https://gitcode.com/cann/hcomm/blob/master/docs/zh/architecture/coll_comm/README.md)：集合通信域的创建、管理与通信器协调，负责集合通信操作的调度与执行。

## 编译构建

- [源码构建](https://gitcode.com/cann/hcomm/blob/master/docs/zh/build/build.md)：HCOMM源码构建、安装与测试的步骤。编译运行前需完成基础环境搭建与源码下载，确保已安装NPU驱动、固件和CANN软件包。
- [pre-commit工具使用指导](https://gitcode.com/cann/hcomm/blob/master/docs/zh/build/pre-commit-guide.md)：pre-commit是一个Git Hooks框架，用于在git commit时自动运行代码检查和格式化工具。

## 通信算子开发指南

- [通信算子开发指南](https://gitcode.com/cann/hcomm/blob/master/docs/zh/comm_op_dev_guide/README.md)：基于HCOMM通信基础库开发自定义通信算子的完整流程：简介、环境准备、快速上手、编程模型与概念、按AI CPU/AIV/CCU三种引擎分别展开的开发步骤，以及基于NPU环境的测试。
- [AI CPU引擎算子开发](https://gitcode.com/cann/hcomm/blob/master/docs/zh/comm_op_dev_guide/aicpu_comm_op_dev/README.md)：基于AI CPU引擎开发通信算子的步骤：总体流程、定义算子接口、查询拓扑信息、算法选择、创建资源、任务编排、算子下发与编译部署。
- [AIV引擎算子开发](https://gitcode.com/cann/hcomm/blob/master/docs/zh/comm_op_dev_guide/aiv_comm_op_dev/README.md)：基于AIV引擎开发通信算子的步骤：总体流程、定义算子接口、查询拓扑信息、算法选择、创建资源、任务编排与算子下发。
- [CCU引擎算子开发](https://gitcode.com/cann/hcomm/blob/master/docs/zh/comm_op_dev_guide/ccu_comm_op_dev/README.md)：基于CCU引擎开发通信算子的步骤：总体流程、定义算子接口、查询拓扑信息、算法选择、创建资源、算子下发、算法执行与编译部署。
- [编程模型与概念](https://gitcode.com/cann/hcomm/blob/master/docs/zh/comm_op_dev_guide/prog_models_concepts/_dump_node.md)：通信算子开发的核心编程模型与关键概念：通信引擎、通信模型、并发模型、拓扑模型与CCU编程模型。

## 设计提案（RFC）

- [RFC文档目录](https://gitcode.com/cann/hcomm/blob/master/docs/zh/rfcs/README.md)：HCOMM仓的技术方案设计文档存放目录，用于在编码实现前对齐方案、沉淀设计决策。
- [RFC登记索引](https://gitcode.com/cann/hcomm/blob/master/docs/zh/rfcs/INDEX.md)：登记所有已分配的RFC编号。新增RFC前，需先在本表领取最小未使用编号。
- [RFC Template](https://gitcode.com/cann/hcomm/blob/master/docs/zh/rfcs/0000-template.md)：RFC编写模板，给出做什么、为什么这么做的结构。
- [RFC：基于拓扑的集群通信快速亚健康监测](https://gitcode.com/cann/hcomm/blob/master/docs/zh/rfcs/0001-topology-based-ccl-monitor.md)：提出一种面向RoCE无损集群的分层分域最小代价网络探测与链路级故障定位方案，用于快速发现集群通信的亚健康状态。
- [RFC：Host网卡插件机制](https://gitcode.com/cann/hcomm/blob/master/docs/zh/rfcs/0002-host-nic-plugin.md)：为HCOMM增加Host网卡（NIC）插件机制，允许开发者以独立.so文件形式替换内置协议实现或拓展全新通信协议。

## 错误码

- [EI系列错误码](https://gitcode.com/cann/hcomm/blob/master/docs/zh/error_codes/README.md)：HCCL上报的EI系列错误码，按编号排列，每个错误码给出触发场景、日志关键字与处理建议。

## API参考

- [HCOMM头文件与库文件说明](https://gitcode.com/cann/hcomm/blob/master/docs/zh/api_ref/hcomm_header_and_lib.md)：HCOMM（Huawei Communication，华为通信基础库）正式对外的头文件与库文件清单，供通信库开发与算子开发时引用。
- [通信域创建与管理接口（C语言）](https://gitcode.com/cann/hcomm/blob/master/docs/zh/api_ref/comm_mgr_c/README.md)：C语言的通信域创建与管理接口，用于实现单算子模式下的框架适配，实现分布式能力。
- [通信域创建与管理接口（Python语言）](https://gitcode.com/cann/hcomm/blob/master/docs/zh/api_ref/comm_mgr_python/README.md)：Python语言的通信域创建与管理接口，用于实现图模式下的框架适配，当前仅用于TensorFlow网络在NPU上执行分布式优化。
- [通信算子开发接口](https://gitcode.com/cann/hcomm/blob/master/docs/zh/api_ref/comm_opdev/README.md)：自定义通信算子的开发接口，分为控制面接口（拓扑信息查询、通信域资源管理、基础资源管理、CCU资源管理、CCU Kernel生命周期与内存Token管理）与数据面接口（CPU-CPU_TS-AICPU_TS、CCU接口）。

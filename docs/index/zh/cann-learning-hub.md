# cann/cann-learning-hub：HCCL系列教程

简体中文 | [English](../en/cann-learning-hub.md)

[返回资料总览](../../README.md)

本节收录cann/cann-learning-hub仓中的HCCL系列教程，包括三章Jupyter Notebook与配套课件PDF。

本页内容：

- [HCCL简介与集合通信基础](#hccl简介与集合通信基础)
- [HCCL基础算子与算法](#hccl基础算子与算法)
- [北极星工具HCCL-VM安装与应用](#北极星工具hccl-vm安装与应用)
- [课件PDF](#课件pdf)

## HCCL简介与集合通信基础

- [本章介绍](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/01_hccl_intro_collective_comm/01.01_chapter_intro.ipynb)：章节导引与学习目标（Jupyter Notebook）。
- [集群通信介绍](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/01_hccl_intro_collective_comm/01.02_cluster_comm_intro.ipynb)：从单卡训练的瓶颈讲起，说明多卡为何必须引入通信（Jupyter Notebook）。
- [HCCL简介](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/01_hccl_intro_collective_comm/01.03_hccl_intro.ipynb)：HCCL的定位、边界与在CANN软件栈中的位置（Jupyter Notebook）。

## HCCL基础算子与算法

- [本章介绍](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/02_hccl_operators_algorithms/02.01_chapter_intro.ipynb)：章节导引（Jupyter Notebook）。
- [HCCL算子介绍](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/02_hccl_operators_algorithms/02.02_operators.ipynb)：常用集合通信算子的语义与使用场景（Jupyter Notebook）。
- [HCCL算法简介](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/02_hccl_operators_algorithms/02.03_algorithms.ipynb)：Ring、Mesh、Halving-Doubling三种算法的差别与适用场景（Jupyter Notebook）。

## 北极星工具HCCL-VM安装与应用

- [本章介绍](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.01_chapter_intro.ipynb)：章节导引（Jupyter Notebook）。
- [平台背景与原理](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.02_hccl_vm_platform_overview.ipynb)：HCCL-VM虚拟通信平台的原理，无需NPU即可运行（Jupyter Notebook）。
- [获取并解压HCCL-VM绿色包](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.03_cloud_pack_setup.ipynb)：获取与解压绿色包的完整步骤（Jupyter Notebook）。
- [认识测试用例：hccl_test用法与结果解读](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.04_test_cases.ipynb)：hccl_test测试工具的用法与结果判读（Jupyter Notebook）。
- [跑通第一个通信测试](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.05_first_comm_test.ipynb)：第一次实跑通信测试并解读输出（Jupyter Notebook）。
- [配置自己的通信测试](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.06_configure_tests.ipynb)：集群、通信域与rank映射的配置方法（Jupyter Notebook）。
- [通信用例实战](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.07_communication_cases.ipynb)：四个用例走完一组完整测试（Jupyter Notebook）。
- [问题定位：按步骤排查与日志阅读](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.08_debug_and_verify.ipynb)：完成定位到修改验证的闭环（Jupyter Notebook）。
- [本地WSL环境与自建绿色包](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/03_hccl_vm_guide/03.09_appendix_local_env.ipynb)：选看：本地WSL环境搭建（Jupyter Notebook）。

## 课件PDF

- [集合通信简介](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/01_hccl_intro_collective_comm.pdf)：配套第1章「HCCL简介与集合通信基础」的课件。
- [基础算子与算法](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/02_hccl_basic_operators_algorithms.pdf)：配套第2章「HCCL基础算子与算法」的课件。
- [北极星工具HCCL-VM](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/03_hccl_polaris_tool.pdf)：配套第3章「北极星工具HCCL-VM安装与应用」的课件。
- [HCCL软件架构与编程模型](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/04_hccl_software_architecture.pdf)：对应章节的Notebook尚未发布，此处仅提供课件。
- [AICPU_TS引擎](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/05_hccl_aicpu_ts_engine.pdf)：对应章节的Notebook尚未发布，此处仅提供课件。
- [CCU引擎](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/06_hccl_ccu_engine.pdf)：对应章节的Notebook尚未发布，此处仅提供课件。
- [AIV引擎](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/07_hccl_aiv_engine.pdf)：对应章节的Notebook尚未发布，此处仅提供课件。
- [AI集群HCCL问题定位](https://gitcode.com/cann/cann-learning-hub/blob/master/tutorials/hccl_development/slides/08_troubleshooting_hccl_for_ai_clusters.pdf)：专题（PDF）。

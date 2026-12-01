# cann/hccl: HCCL Collective Communication Library

English | [简体中文](../zh/cann-hccl.md)

[Back to the overview](../../README_en.md)

This section lists documents from the docs directory of the cann/hccl repository, grouped into Architecture, Build, Design Proposals (RFC), User Guide, and API Reference.

On this page:

- [Architecture](#architecture)
- [Build](#build)
- [Design Proposals (RFC)](#design-proposals-rfc)
- [User Guide](#user-guide)
- [API Reference](#api-reference)

## Architecture

- [HCCL and HCOMM Software Architecture](../../en/architecture/architecture-brief.md): Large-model training and inference amount to multi-device collaboration, and communication is the scaling bottleneck. This document describes the layered architecture of HCCL and HCOMM, the responsibilities of each core module, and the dependencies between modules.

## Build

- [Building from Source](../../en/build/build.md): Building, installing, and testing HCCL from source, with either a Docker deployment or a host deployment for environment setup.
- [pre-commit Guide](../../en/build/pre-commit-guide.md): pre-commit is a Git Hooks framework that runs code checks and formatting tools automatically on each git commit. This project is configured with clang-format and an open source compliance check.

## Design Proposals (RFC)

- [RFC Directory](../../en/rfcs/README.md): The directory holding the technical design documents of the HCCL repository, used to align on a design and record the decisions before implementation.
- [RFC Number Registry](../../en/rfcs/INDEX.md): The registry of all allocated RFC numbers. A new RFC must first claim the smallest unused number from this table.
- [RFC Template](../../en/rfcs/0000-template.md): The RFC template, structured around what is being done and why. A reviewer should be able to grasp the core decision and its rationale within 30 seconds, with the rest of the document as supporting material.
- [RFC: Batch Invariant ReduceScatter (BIRS) Algorithm](../../en/rfcs/0001-add-batch-invariant-reducescatter.md): BIRS (Batch Invariant ReduceScatter) keeps the reduction order unchanged as the batch size varies, so results stay bitwise reproducible, and it uses bandwidth more efficiently than RHD for large messages.
- [RFC: HCCL-ALGO-Plugin, a Custom Algorithm Extension Framework](../../en/rfcs/0002-HCCL-ALGO-Plugin.md): HCCL-ALGO-Plugin provides a custom algorithm extension framework for HCCL, letting users add algorithms for existing operators without modifying the HCCL core code.
- [RFC: A Unified Executor Structure for Collective Communication](../../en/rfcs/0003-executor-template-refactor.md): Proposes an HCCL algorithm framework with HcclAlgorithm as the static algorithm description, OpsExecutor as the generic interpreter, Template as the single-layer execution unit, and CommPlanner as the communication plan generator.

## User Guide

- [HCCL Collective Communication Library User Guide](../../en/user_guide/README.md): The complete HCCL user guide: concepts, environment setup, quick start, framework integration, performance analysis, and fault diagnosis. It has six chapters — cluster information configuration, collective communication algorithms, the operator support matrix, fault diagnosis, environment variables, and performance analysis — each with its own directory page listing the individual documents.
- [Cluster Information Configuration](../../en/user_guide/cluster_info_config/README.md): Configuring the NPU resources that take part in collective communication, either through a rank table file or through environment variables, with templates for the Atlas inference series, the Atlas training series, and the Atlas A2, Atlas A3, and Ascend 950PR&950DT series.
- [Collective Communication Algorithms](../../en/user_guide/coll_algo_intro/README.md): The collective communication algorithms HCCL uses — Mesh, Ring, RHD, NB, NHR, Pairwise, Pipeline, Star, and AHC — together with the principles and procedure of hierarchical communication.
- [Operator Support Matrix](../../en/user_guide/comm_ops_support_list/README.md): Which collective and point-to-point operators each product series supports, listed separately for the Atlas inference series, the Atlas training series, and the Atlas A2, Atlas A3, and Ascend 950PR&950DT series.
- [Fault Diagnosis](../../en/user_guide/fault_diagnosis/README.md): How to locate faults in the three stages of cluster initialization, parameter-plane link setup, and task dispatch and execution. Organized by error code, it covers environment variable misconfiguration, rank table load failures, cluster information negotiation and verification failures, link setup timeouts, SDMA and CQE errors, and process hangs or heartbeat loss.
- [Environment Variable Reference](../../en/user_guide/hccl_env/README.md): HCCL and HCOMM environment variables, grouped into function, performance, network, debugging, reliability, and security, with support matrices for inter-server and inter-supernode communication algorithms.
- [Performance Analysis](../../en/user_guide/perf_analysis/README.md): Locating collective communication performance problems with the Profiling tool: data collection, data analysis, operator behavior analysis, slow and fast cards, and network congestion with packet loss.

## API Reference

- [HCCL Header Files and Library Files](../../en/api_ref/hccl_header_and_lib.md): Based on Ascend AI processors, the Huawei Collective Communication Library (HCCL) provides high-performance collective and point-to-point communication on a single server or across servers, and is a core component of CANN.
- [Collective Communication](../../en/api_ref/comm_op_interface/collective_comm.md): The HCCL collective communication interfaces provide primitives such as Broadcast, AllGather, AllReduce, Reduce, ReduceScatter, and AlltoAll, supporting data broadcast, reduction, gathering, and distribution across nodes.
- [Point-to-Point Communication](../../en/api_ref/comm_op_interface/p2p_comm.md): HCCL provides point-to-point interfaces at several granularities: single send and receive between one rank and another, and batched send and receive across multiple ranks.
- [Data Type Definitions](../../en/api_ref/comm_op_interface/data_type_def.md): Index of the data types used by the communication operator APIs: HcclResult, HcclReduceOp, HcclComm, HcclDataType, HcclSendRecvType, and HcclSendRecvItem.

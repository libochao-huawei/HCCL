# Ascend Website

English | [简体中文](../zh/ascend.md)

[Back to the overview](../../README_en.md)

This section lists materials published on the Ascend website, split into technical articles and product documentation. The articles are grouped into training, principles and algorithms, performance optimization, and troubleshooting; product documentation covers the CANN official documents formally released on the Ascend community.

On this page:

- [Technical Articles](#technical-articles)
    - [Training](#training)
    - [Principles and Algorithms](#principles-and-algorithms)
    - [Performance Optimization](#performance-optimization)
    - [Troubleshooting](#troubleshooting)
- [Product Documentation](#product-documentation)

## Technical Articles

### Training

- [Distributed Training and Collective Communication (Part 1)](https://www.hiascend.com/zh/developer/techArticles/20241111-1): First in the series. Covers the model training flow and the basic types of collective communication operations, then data parallelism (DP) and its communication pattern, with the corresponding HCCL APIs (Chinese only).
- [Distributed Training and Collective Communication (Part 2)](https://www.hiascend.com/zh/developer/techArticles/20241122-1): Second in the series. Discusses three forms of model parallelism: pipeline parallelism (PP), tensor parallelism (TP), and expert parallelism (EP), covering how each splits the model, its communication pattern, and the operators it introduces (Chinese only).
- [Distributed Training and Collective Communication (Part 3)](https://www.hiascend.com/zh/developer/techArticles/20250207-1): Third in the series. Covers advanced strategies: sequence parallelism (SP), context parallelism (CP), Ulysses hybrid sequence parallelism, the ZeRO family, and FSDP, and closes with a summary of the communication pattern of every scheme (Chinese only).

### Principles and Algorithms

- [HCCL: The Ascend High-Performance Collective Communication Library](https://www.hiascend.com/zh/developer/techArticles/20240809-1): Starts from the basic concepts of collective communication and introduces what HCCL is, the operators it supports, and the parallelism schemes it enables. An entry-level article for the full picture of HCCL (Chinese only).
- [Ascend Large-Scale Expert Parallelism: CANN NB 2.0 Communication Algorithm](https://www.hiascend.com/zh/developer/techArticles/20250428-1): Addresses the communication bottleneck of MoE distributed training with the CANN NB 2.0 algorithm: AnyPath dual physical rings schedule SIO, HCCS, and RDMA/RoCE concurrently, and AHC asymmetrical hierarchical concatenation handles domains with unequal card counts (Chinese only).
- [Ascend CANN Collective Communication: Fine-Grained Hierarchical Pipeline Algorithm](https://www.hiascend.com/zh/developer/techArticles/20250427-1): Introduces the fine-grained hierarchical pipeline algorithm HCCL provides for Atlas A2, explaining the bandwidth utilization limits of the traditional hierarchical scheme and how pipelining masks them (Chinese only).
- [HCCL Algorithm Development Hello World Example](https://www.hiascend.com/zh/developer/techArticles/20240903-1): Introduces the concepts and flow of HCCL algorithm development and ties them together with a worked example (Chinese only).

### Performance Optimization

- [Atlas 900 A3 SuperPoD HCCL Multi-Node Bandwidth Optimization](https://www.hiascend.com/zh/developer/techArticles/20260722-5): On an Atlas 900 A3 SuperPoD cluster, abnormal HCCL bandwidth (for example dropping to 70 GB/s) usually results from misconfiguration that degrades the link to RoCE instead of the high-speed HCCS (Chinese only).

### Troubleshooting

- [HCCL Collective Communication Troubleshooting Approach](https://www.hiascend.com/zh/developer/techArticles/20240930-1): Categorizes common HCCL collective communication problems by symptom, and for each category gives the log signatures, troubleshooting steps, and localization methods (Chinese only).
- [HCCL Link Failure from TLS Query Timeout on Atlas 900 A2 PoD](https://www.hiascend.com/zh/developer/techArticles/20260716-8): In a central training hardware scenario, some nodes aborted during training launch, with recurring E39999 operator errors and ERR02200 communication errors in the log (Chinese only).
- [Communicator Init Failure After Driver Upgrade Without Reboot on Atlas 900 A2 PoD](https://www.hiascend.com/zh/developer/techArticles/20260604-9): After a driver version change, skipping the system reboot can leave kernel-mode and user-mode components in inconsistent states, causing communication initialization failures that block training jobs (Chinese only).
- [torchrun Link Timeout in PyTorch Multi-Node Distributed Training](https://www.hiascend.com/zh/developer/techArticles/20260604-4): This article analyzes the symptoms and root causes of socket timeouts that occur when torchrun is used to launch distributed training, and gives a reusable diagnosis and optimization path (Chinese only).
- [AIV Timeout and Reset Failure from HCCL Operator Misconfiguration on Atlas 900 A2 PoD](https://www.hiascend.com/zh/developer/techArticles/20260604-16): In a 128-node training job, multiple nodes reported AIV operator timeouts (80CB800A) and reset failures (80CB8001) at the same time, blocking the training flow (Chinese only).
- [HCCL Communication Timeout in Large EP Deployment on Atlas 800I A2](https://www.hiascend.com/zh/developer/techArticles/20261026-105): In a large-scale expert parallelism cluster running DeepSeek-v3 1.1T on Atlas 800I A2, the coordinator node stayed unready for a long time and blocked startup. Covers diagnosis and resolution (Chinese only).
- [HCCL Communication Deadlock from Concurrent Multi-Communicator Submission](https://www.hiascend.com/zh/developer/techArticles/20260604-3): When multiple communicators submit concurrently in the same process and context without serialization, AllGather and ReduceScatter hit stream synchronization failures on a four-node deployment and form a cross-device wait cycle. Root cause located through logs and communication timing modelling (Chinese only).
- [AICPU Exhaustion Causes AICPU Operator Hang on Atlas 900 A3](https://www.hiascend.com/zh/developer/techArticles/20260603-10): With concurrent multi-communicator strategies and operator re-execution enabled, HCCL notify/wait timeouts occur intermittently, hanging the training job or aborting it (Chinese only).
- [HCCL_Test "No such file or directory" in a Two-Node Container Scenario](https://www.hiascend.com/zh/developer/techArticles/20260727-3): When running HCCL_Test for two-node multi-card performance testing, the process hangs for a long time and reports "No such file or directory" (Chinese only).
- [Oversized HCCL_EXEC_TIMEOUT Causes AICPU Operator Timeout](https://www.hiascend.com/zh/developer/techArticles/20261027-2): Values of HCCL_EXEC_TIMEOUT beyond the range the runtime supports are truncated, producing a false timeout. Explains the valid range and the underlying handling logic (Chinese only).
- ["get invalid device id" When Querying Device IP with hccn_tool in a Container](https://www.hiascend.com/zh/developer/techArticles/20261021-2): Running hccn_tool -i [device id] -ip -g inside a container can fail with "get invalid device id", so the device IP cannot be read and task startup is blocked (Chinese only).
- [Training Interruption from HCCL Communication Initialization Failure](https://www.hiascend.com/zh/developer/techArticles/20261019-16): An Atlas 900 A3 SuperPoD training job fails communicator initialization at startup, hanging, reporting an hcclCommInitRootInfoConfig error, or waiting for recv rankTable. Covers diagnosis and resolution (Chinese only).
- [MindIE Startup Failure in Multi-Node Inference on Atlas 200T A2 Box16](https://www.hiascend.com/zh/developer/techArticles/20260727-4): During multi-node inference deployment on Atlas 200T A2 Box16, a misconfigured ranktable makes the batch scheduler fail to initialize the HCCL communicator, so the MindIE service fails to start (Chinese only).
- [HCCL Communication Group Creation Failure in Two-Node DeepSeek Deployment](https://www.hiascend.com/zh/developer/techArticles/20260724-4): The error "Create the hccl communication group failed" usually stems from misconfigured cross-node HCCL communication. The root cause is typically a wrong IP, port, or rank mapping in the ranktable file, which prevents reliable channels between nodes (Chinese only).
- [MindIE Single-Node Inference Startup Failure: nbstart_hccl.json Ownership and Environment Conflicts](https://www.hiascend.com/zh/developer/techArticles/20260722-4): On an Atlas 900 A2 PoD cluster running single-node inference with MindIE-server, nbstart_hccl.json fails its ownership check and HCCL communication errors follow (Chinese only).
- [Empty NPU Device List in vLLM-Ascend Inference Jobs](https://www.hiascend.com/zh/developer/techArticles/20260721-3): Deploying vLLM-Ascend with Ray for multi-node multi-card inference fails at job startup: HCCL initialization errors and repeated "set device parameters [] error" or similar empty-list errors appear in the log (Chinese only).
- [Training Job Timeout from Inconsistent Operator Submission](https://www.hiascend.com/zh/developer/techArticles/20260717-3): Faulty service-side logic, such as inconsistent dynamic graph construction or a wrong data loading branch, can make different devices submit different operator sequences or parameters (Chinese only).
- [Multi-Node Link Timeout (EI0006) on Atlas 900 A2 PoD](https://www.hiascend.com/zh/developer/techArticles/20260716-6): Any abnormal rank or link before or during link establishment can break cluster link establishment and interrupt the training job. Records a case where NPU IP addresses were not in the same subnet, causing EI0006 (Chinese only).
- [Training Interruption from Device IP Misconfiguration on Atlas 900 A2 PoD](https://www.hiascend.com/zh/developer/techArticles/20260716-5): Missing or wrong network parameters such as the device IP cause HCCL initialization failures and interrupt training. Analyses the root cause behind the EI0001 error and gives a troubleshooting path (Chinese only).
- [Troubleshooting "get invalid device id" with hccn_tool in an Atlas 900 A2 PoD Container](https://www.hiascend.com/zh/developer/techArticles/20260716-2): Inside a container, hccn_tool -i [device id] -ip -g can fail with "get invalid device id", so the device IP cannot be read and task startup is blocked (Chinese only).
- [AICPU Crash from the batchsendrecv Operator on Atlas 900 A3 SuperPoD](https://www.hiascend.com/zh/developer/techArticles/20260707-9): In an 8-node 128-card high-concurrency job on Atlas 900 A3 SuperPoD, some cards hit E39999 device process core dumps and the AICPU exited abnormally. Analyses the root cause in the batchsendrecv operator (Chinese only).
- [Training Job Failures from LcalAllReduce Operator Errors](https://www.hiascend.com/zh/developer/techArticles/20260604-10): LcalAllReduce is a low-latency collective communication operator in the LCCL framework. Its extra flag state cleanup logic breaks the original state management, so repeated rounds leave the communication context inconsistent and hang the job. Deterministic computation or a CANN upgrade avoids it (Chinese only).
- [Inconsistent Inter-Card Operator Submission from an Oversized Accelerate Version on A2](https://www.hiascend.com/zh/developer/techArticles/20260603-6): On Atlas 800T A2, an Accelerate version that is too high makes upper-level scheduling inconsistent: Device 1 starts communication while Device 0 never submits the matching operator, so Rank 1 times out. Single-card runs succeed while dual-card runs fail (Chinese only).
- [HCCL Communication Errors in Two-Node DeepSeek-V3.1 Deployment on Atlas 800I A2](https://www.hiascend.com/zh/developer/techArticles/20260603-2): A misconfigured ranktable can break communication group creation and prevent the inference service from starting (Chinese only).
- [Cross-Supernode HCCL Traffic Failure on Atlas 900 A3 SuperPoD](https://www.hiascend.com/zh/developer/techArticles/20260604-5): When communication within a supernode works but fails across supernodes, the logs, link states, and runtime environment must be examined together (Chinese only).
- [Service Startup Failure from MindIE Ranktable Conflict on A2](https://www.hiascend.com/zh/developer/techArticles/20260603-9): When starting a multi-node inference job, the inference instance (D node) often fails its first start with "npuDeviceID does not allow repetitive element", so the pod does not start. A restart clears the problem (Chinese only).
- [HCCL Link Failure in Two-Node Kimi-K2.5 Deployment on Atlas 800I A2](https://www.hiascend.com/zh/developer/techArticles/20260602-9): Deploying Kimi-K2.5 on two back-to-back Atlas 800I A2 nodes with vLLM-ascend fails: the MoE expert dispatch operator's internal communication fails and triggers HCCL link establishment failures. Gives a reproducible diagnosis and fix (Chinese only).

## Product Documentation

- [CANN Product Documentation Home](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/index/index.html): The main entry point to the CANN product documentation, browsable by workflow, functional area, and API reference (Chinese only).
- [HCCL Collective Communication Library](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/user_guide/hccl_intro.md): The HCCL collective communication library user guide and API reference (Chinese only).
- [Communication Operator Development Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/commopdev/docs/zh/comm_op_dev_guide/intro.md): How to develop a communication operator on the interfaces provided by the HCOMM communication foundation library (Chinese only).

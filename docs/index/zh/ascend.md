# 昇腾官网

简体中文 | [English](../en/ascend.md)

[返回资料总览](../../README.md)

本节收录昇腾官网发布的内容，分为技术文章与产品文档两大类。技术文章按训练相关、原理与算法、性能优化、故障排查四类分组；产品文档为昇腾社区正式发布的CANN官方文档。

本页内容：

- [技术文章](#技术文章)
    - [训练相关](#训练相关)
    - [原理与算法](#原理与算法)
    - [性能优化](#性能优化)
    - [故障排查](#故障排查)
- [产品文档](#产品文档)

## 技术文章

### 训练相关

- [深度学习的分布式训练与集合通信（一）](https://www.hiascend.com/zh/developer/techArticles/20241111-1)：系列第一篇。先讲模型训练流程与集合通信操作的基本类型，再讲数据并行（DP）的概念与通信模式，并给出各操作在HCCL中对应的接口。
- [深度学习的分布式训练与集合通信（二）](https://www.hiascend.com/zh/developer/techArticles/20241122-1)：系列第二篇。讨论三种模型并行：流水并行（PP）、张量并行（TP）、专家并行（EP），分别说明拆分方式、通信模式与引入的集合通信操作。
- [深度学习的分布式训练与集合通信（三）](https://www.hiascend.com/zh/developer/techArticles/20250207-1)：系列第三篇。介绍进阶并行策略：序列并行（SP）、上下文并行（CP）、Ulysses混合序列并行、ZeRO系列与FSDP，末段汇总全部并行方案的通信模式。

### 原理与算法

- [HCCL——昇腾高性能集合通信库](https://www.hiascend.com/zh/developer/techArticles/20240809-1)：从集合通信的基本概念讲起，介绍HCCL的定位、支持的通信算子与并行方案，是了解HCCL全貌的入门文章。
- [【昇腾大规模专家并行技术解码】CANN独创NB 2.0通信算法，MoE模型集合通信性能倍增](https://www.hiascend.com/zh/developer/techArticles/20250428-1)：针对MoE模型分布式训练的通信瓶颈，介绍CANN的NB 2.0通信算法：以AnyPath双物理环调度SIO、HCCS与RDMA/RoCE多链路并发，以AHC非对称层次化拼接应对各域卡数不等的场景。
- [昇腾CANN集合通信技术解读——细粒度分级流水算法](https://www.hiascend.com/zh/developer/techArticles/20250427-1)：介绍HCCL面向Atlas A2的细粒度分级流水算法，说明传统分级方案在带宽利用率上的不足与流水掩盖的改进思路。
- [HCCL集合通信算法开发Hello World示例（超详细）](https://www.hiascend.com/zh/developer/techArticles/20240903-1)：本文给读者介绍了HCCL算法开发所涉及的概念和流程，并通过一个样例将前文介绍的内容串联起来。

### 性能优化

- [Atlas 900 A3 SuperPoD HCCL多机通信带宽优化](https://www.hiascend.com/zh/developer/techArticles/20260722-5)：Atlas 900 A3 SuperPoD集群中，HCCL带宽异常（如降至70GB/s）多因配置不当导致通信链路降级使用RoCE而非高速HCCS。

### 故障排查

- [HCCL集合通信常见问题定位思路](https://www.hiascend.com/zh/developer/techArticles/20240930-1)：按故障现象归类HCCL集合通信的常见问题，给出每类问题对应的日志特征、排查步骤与定位方法。
- [Atlas 900 A2 PoD训练任务因TLS查询超时导致HCCL建链失败排查与优化](https://www.hiascend.com/zh/developer/techArticles/20260716-8)：近期在中心训练硬件场景下，部分节点在训练拉起阶段出现异常中断，日志中频繁出现E39999算子报错及ERR02200通信错误。
- [Atlas 900A2 Pod驱动升级后未重启导致HCCL通信域初始化失败问题分析与解决](https://www.hiascend.com/zh/developer/techArticles/20260604-9)：当驱动版本变更后，若未完成系统重启，可能导致内核态与用户态组件状态不一致，进而引发通信初始化异常，影响训练作业的正常启动。
- [PyTorch多机分布式训练中torchrun建链超时问题分析与解决方案](https://www.hiascend.com/zh/developer/techArticles/20260604-4)：若节点间启动时间不同步或初始化操作耗时过长，可能导致建链阶段出现超时异常，影响训练任务的正常启动。本文结合实际问题场景，梳理使用torchrun启动分布式训练时出现Socket Timeout建链超时的现象与成因，并给出可复用的排查与优化路径。
- [Atlas 900 A2 POD训练场景中HCCL算子配置异常导致AIV超时及复位失败问题分析与解决](https://www.hiascend.com/zh/developer/techArticles/20260604-16)：在实际使用过程中，部分用户反馈在128节点训练作业中出现多节点同时上报AIV算子超时（80CB800A）及复位失败（80CB8001）告警，影响训练流程的正常推进。
- [Atlas 800I A2大规模专家并行（Large EP）部署中HCCL通信超时故障排查与解决](https://www.hiascend.com/zh/developer/techArticles/20261026-105)：Atlas 800I A2部署DeepSeek-v3 1.1T的大规模专家并行集群中，Coordinator节点长时间未就绪导致启动失败，给出该问题的排查与处理方法。
- [多通信域并发下发导致HCCL通信死锁问题分析与解决方案](https://www.hiascend.com/zh/developer/techArticles/20260604-3)：多通信域在同进程、同context下并发下发时未保证串行，导致四机部署下AllGather、ReduceScatter出现流同步失败并形成跨设备等待闭环；通过日志与通信时序建模定位根因。
- [Atlas 900 A3 AICPU占满导致AICPU算子执行卡死](https://www.hiascend.com/zh/developer/techArticles/20260603-10)：在实际使用过程中，当模型训练采用多通信域并发策略并开启算子重执行功能时，偶发出现HCCL通信notify/wait超时问题，导致训练任务卡死或异常退出。
- [双机容器场景下HCCL_Test执行报错 "No such file or directory"](https://www.hiascend.com/zh/developer/techArticles/20260727-3)：在使用HCCL_Test工具进行双机多卡通信性能测试时，遇到执行命令后进程长时间卡住，并伴随 `No such file or directory` 报错的现象。
- [HCCL_EXEC_TIMEOUT配置过大导致AICPU算子超时](https://www.hiascend.com/zh/developer/techArticles/20261027-2)：HCCL_EXEC_TIMEOUT配成超出Runtime支持范围的值时会被截断，从而引发假性超时，本文说明该环境变量的取值范围与底层处理逻辑。
- [容器内使用hccn_tool查询Device IP报错 "get invalid device id"](https://www.hiascend.com/zh/developer/techArticles/20261021-2)：在实际开发过程中，在容器内执行 `hccn_tool -i [device id] -ip -g` 命令时，可能会遇到报错 `get invalid device id`，导致无法获取Device IP，进而影响任务启动。
- [HCCL通信初始化失败导致训练中断的排查与解决](https://www.hiascend.com/zh/developer/techArticles/20261019-16)：Atlas 900 A3 SuperPoD训练作业启动时通信域初始化失败，表现为作业卡死、上报hcclCommInitRootInfoConfig错误或提示wait for recv rankTable，给出排查与解决方法。
- [Atlas 200T A2 Box16多机推理部署中MindIE启动失败](https://www.hiascend.com/zh/developer/techArticles/20260727-4)：Atlas 200T A2 Box16多机推理部署时，ranktable配置不当导致Batchscheduler初始化HCCL通信域失败，进而引发MindIE服务启动异常。
- [DeepSeek双机部署HCCL通信组创建失败排查与解决](https://www.hiascend.com/zh/developer/techArticles/20260724-4)：在集群部署DeepSeek等大模型时，`Create the hccl communication group failed` 错误多由跨机HCCL通信配置不当引发。根因常为ranktable文件中IP、端口或Rank映射错误，导致节点间无法建立可靠通信通道。
- [MindIE单机推理启动失败：nbstart_hccl.json属主校验及环境变量冲突](https://www.hiascend.com/zh/developer/techArticles/20260722-4)：近期在Atlas 900 A2 PoD集群环境下，使用MindIE-server组件进行单机推理测试时，遇到了 `nbstart_hccl.json` 属主校验失败以及后续伴随的HCCL通信报错。
- [vLLM-Ascend推理作业NPU设备识别为空](https://www.hiascend.com/zh/developer/techArticles/20260721-3)：在使用Ray分布式框架部署vLLM-Ascend进行多机多卡推理时，遇到作业启动失败的问题。具体表现为HCCL通信初始化报错，且日志中频繁出现 `set device parameters [] error` 或类似的空列表错误。
- [通信算子下发不一致导致训练作业超时故障排查](https://www.hiascend.com/zh/developer/techArticles/20260717-3)：当业务侧代码逻辑存在异常（如动态图构建不一致、数据加载逻辑分支错误等）时，可能导致不同设备（Device）下发的通信算子序列或参数不一致。
- [Atlas 900 A2 PoD多机训练建链超时（EI0006）故障排查与解决](https://www.hiascend.com/zh/developer/techArticles/20260716-6)：若集群中任意Rank或通信链路在建链前/中发生异常，均可能导致集群建链失败，进而引发训练作业中断。本文档记录了一起因服务器NPU IP地址不在同一网段导致多机训练建链超时（错误码EI0006）的典型故障案例，旨在为开发者提供排查思路与解决方案。
- [Atlas 900 A2 PoD训练任务因Device IP配置异常导致中断的故障分析与解决](https://www.hiascend.com/zh/developer/techArticles/20260716-5)：Atlas 900 A2 PoD训练中因Device IP等网络参数配置缺失或错误，导致HCCL初始化失败、训练中断，围绕EI0001报错分析根因并给出排查思路。
- [Atlas 900 A2 PoD容器内使用hccn_tool查询Device IP报错 "get invalid device id" 排查指南](https://www.hiascend.com/zh/developer/techArticles/20260716-2)：在实际开发或现网维护过程中，部分开发者在容器内执行hccn_tool -i [device id] -ip -g命令时，可能会遇到报错get invalid device id，导致无法获取Device IP，进而影响任务启动。
- [Atlas 900 A3 SuperPoD中batchsendrecv算子引发AICPU异常崩溃问题分析与解决方案](https://www.hiascend.com/zh/developer/techArticles/20260707-9)：Atlas 900 A3 SuperPoD上执行8节点128卡高并发作业时，部分计算卡出现E39999设备进程core dump、AICPU异常退出，分析了batchsendrecv算子的根因。
- [LcalAllReduce算子报错导致训练作业异常的根因分析与解决方案](https://www.hiascend.com/zh/developer/techArticles/20260604-10)：LcalAllReduce属LCCL低时延集合通信算子，其额外增加的flag状态清理逻辑破坏了原有状态管理，多轮执行后通信上下文不一致导致卡死；开确定性计算或升级CANN可规避。
- [A2单机多卡训练中因Accelerate版本过高导致卡间通信算子下发不一致问题分析](https://www.hiascend.com/zh/developer/techArticles/20260603-6)：Atlas 800T A2单机双卡训练中Accelerate版本过高，使上层调度逻辑不一致，Device 1发起通信而Device 0未下发对应算子，导致Rank 1超时；单卡正常、双卡报错是其典型特征。
- [Atlas 800I A2双机部署DeepSeek-V3.1时HCCL通信异常问题排查与解决](https://www.hiascend.com/zh/developer/techArticles/20260603-2)：在实际部署过程中，若ranktable配置不当，可能导致通信组创建失败，进而引发推理服务无法启动的问题。
- [Atlas 900 A3 SuperPoD跨超节点HCCL打流失败问题分析与解决方案](https://www.hiascend.com/zh/developer/techArticles/20260604-5)：测试过程中，若出现超节点内通信正常，但跨超节点通信失败的情况，需结合日志、链路状态及运行环境深入排查。
- [A2 MindIE ranktable冲突导致服务启动失败问题分析与解决](https://www.hiascend.com/zh/developer/techArticles/20260603-9)：在实际部署过程中，发现在启动多机推理任务时，推理实例（D节点）首次启动时常出现npuDeviceID does not allow repetitive element错误，导致Pod启动失败；但重启后问题消失，任务可正常运行。
- [Atlas 800I A2双机部署Kimi-K2.5时HCCL建链失败问题分析与解决方案](https://www.hiascend.com/zh/developer/techArticles/20260602-9)：Atlas 800I A2双机背靠背组网部署Kimi-K2.5时，vLLM-ascend调用MoE专家分发算子内部通信失败，进而触发HCCL建链失败；文章给出可复现的排查与解决方法。

## 产品文档

- [CANN产品文档首页](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/index/index.html)：CANN产品文档总入口，可按工作流程、功能领域、API参考等维度查阅CANN相关文档。
- [HCCL集合通信库](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/hcclug/docs/zh/user_guide/hccl_intro.md)：HCCL集合通信库用户指南以及API参考。
- [通信算子开发指南](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/commlib/commopdev/docs/zh/comm_op_dev_guide/intro.md)：如何基于HCOMM通信基础库提供的相关接口进行通信算子的开发。

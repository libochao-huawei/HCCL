# HCCL_DETERMINISTIC

## 功能描述

此环境变量用于配置是否开启归约类通信算子的确定性计算或保序功能，其中归约类通信算子包括AllReduce、ReduceScatter、ReduceScatterV、Reduce，归约保序是指严格的确定性计算，在确定性的基础上保证归约顺序一致。

开启归约算子的确定性计算或保序功能后，算子在相同的硬件和输入下，多次执行将产生相同的输出。

HCCL_DETERMINISTIC支持的取值如下：

- false（默认值）：关闭确定性计算。
  <!-- npu="960" id1 -->
  - 针对Ascend 960DT系列产品：所有归约类通信算子强制为true，不受此配置影响。
  <!-- end id1 -->
  <!-- npu="950" id2 -->
  - 针对Ascend 950PR&950DT系列产品：所有归约类通信算子强制为true，不受此配置影响。
  <!-- end id2 -->
  <!-- npu="A3" id4 -->
  - 针对Atlas A3系列产品：
    - 若归约类通信算子展开模式为AI CPU：所有归约类算子强制为确定性计算，不受此配置影响。
    - 若归约类通信算子展开模式为Vector Core：仅AllReduce和ReduceScatter涉及非确定性计算，默认关闭。
  <!-- end id4 -->
  <!-- npu="910b" id5 -->
  - 针对Atlas A2系列产品：所有归约类算子默认关闭确定性计算。
  <!-- end id5 -->

- true：开启归约类通信算子的确定性计算。
  <!-- npu="960" id6 -->
  - 针对Ascend 960DT系列产品：所有归约类算子强制为确定性计算，且不受此配置影响。
  <!-- end id6 -->
  <!-- npu="950" id7 -->
  - 针对Ascend 950PR&950DT系列产品：所有归约类算子强制为确定性计算，且不受此配置影响。
  <!-- end id7 -->
  <!-- npu="A3" id9 -->
  - 针对Atlas A3系列产品：
    - 若归约类通信算子展开模式为AI CPU：所有归约类算子强制为确定性计算，不受此配置影响。
    - 仅在归约类通信算子展开模式为Vector Core时，对AllReduce和ReduceScatter生效。
  <!-- end id9 -->
  <!-- npu="910b" id10 -->
  - 针对Atlas A2系列产品：支持AllReduce、ReduceScatter、ReduceScatterV、Reduce算子。
  <!-- end id10 -->

- strict：开启归约类通信算子的严格确定性计算，即保序功能（在确定性的基础上保证所有bit位的归约顺序均一致），配置为该参数时需满足以下条件：
  - 仅支持INF/NaN模式，不支持饱和模式。
  - 相较于确定性计算，开启保序功能后会产生一定的性能下降，建议在推理场景下使用该功能。
  <!-- npu="960" id11 -->
  - 针对Ascend 960DT系列产品，
    - 支持归约类通信算子AllReduce、ReduceScatter。
    - 通信规模要求rank size ≥ 3。
    - 归约类通信算子展开模式为AI CPU和Vector Core时支持保序。
      - CCU_MS模式（单机场景）下，AllReduce配置保序功能会回退到AI CPU使能保序。
      - CCU_MS模式下，ReduceScatter同时满足以下条件时，可直接使用CCU_MS使能保序；不满足时回退到AI CPU使能保序：
        - 单层全Mesh拓扑；
        - rank size ≤ 8；
        - 归约操作仅支持sum；
        - 非inplace；
        - 数据类型为float16、float32或bfp16。
      - CCU_SCHED模式配置保序功能会回退到AI CPU，使能保序。
    - 不支持RoCE协议的链路。
  <!-- end id11 -->
  <!-- npu="950" id12 -->
  - 针对Ascend 950PR&950DT系列产品，
    - 支持归约类通信算子AllReduce、ReduceScatter。
    - 通信规模要求rank size ≥ 3。
    - 归约类通信算子展开模式为AI CPU和Vector Core时支持保序。
      - CCU_MS模式（仅Ascend 950DT、单机场景）下，AllReduce配置保序功能会回退到AI CPU使能保序。
      - CCU_MS模式下，ReduceScatter同时满足以下条件时，可直接使用CCU_MS使能保序；不满足时回退到AI CPU使能保序：
        - 单层全Mesh拓扑；
        - rank size ≤ 8；
        - 归约操作仅支持sum；
        - 非inplace；
        - 数据类型为float16、float32或bfp16。
      - CCU_SCHED模式配置保序功能会回退到AI CPU，使能保序。
    - 不支持RoCE协议的链路。
  <!-- end id12 -->
  <!-- npu="A3" id14 -->
  - 针对Atlas A3系列产品，
    - 仅支持多机对称分布场景，不支持非对称分布（即卡数非对称）的场景。
    - 支持归约类通信算子AllReduce、ReduceScatter，支持数据类型float16、float32、bfp16，归约操作仅支持sum。
    - 通信规模要求rank size ≥ 3。
    - 若超节点内存在多个AI Server，仅支持AI Server间使用HCCS链路进行SDMA通信的场景，不支持使用RoCE进行RDMA通信的场景，即不支持设置环境变量[HCCL_INTER_HCCS_DISABLE](HCCL_INTER_HCCS_DISABLE.md)为“TRUE”。
  <!-- end id14 -->
  <!-- npu="910b" id15 -->
  - 针对Atlas A2系列产品，
    - 仅支持多机对称分布场景，不支持非对称分布（即卡数非对称）的场景。
    - 支持归约类通信算子AllReduce和ReduceScatter、ReduceScatterV。
  <!-- end id15 -->

一般情况下无需开启归约算子的确定性计算，当模型多次执行结果不同或者精度调优时，可通过此环境变量开启确定性计算进行辅助调试调优，但开启后，算子执行时间会变慢，导致性能下降。

若通过本环境变量开启了算子确定性计算，同时又设置了算子的展开模式为“AIV”（可参见[HCCL_OP_EXPANSION_MODE](HCCL_OP_EXPANSION_MODE.md)），则确定性计算的优先级更高，某些场景下“AIV”展开可能不生效。

## 配置示例

```bash
export HCCL_DETERMINISTIC=true
```

## 使用约束

若您调用HCCL C接口初始化具有特定配置的通信域时，通过“HcclCommConfig”的“hcclDeterministic”参数配置了确定性计算开关，则以通信域粒度的配置优先。

## 产品支持情况

<!-- npu="960" id16 -->
- Ascend 960DT系列产品：支持
<!-- end id16 -->
<!-- npu="950" id17 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id17 -->
<!-- npu="A3" id18 -->
- Atlas A3系列产品：支持
<!-- end id18 -->
<!-- npu="910b" id19 -->
- Atlas A2系列产品：支持
<!-- end id19 -->
<!-- npu="910" id20 -->
- Atlas训练系列产品：不支持
<!-- end id20 -->
<!-- npu="310p" id21 -->
- Atlas推理系列产品：不支持
<!-- end id21 -->

# HCCL_AICPU_TASK_CACHE_ENABLE

## 功能描述

此环境变量用于控制HCCL算子的AI CPU任务缓存（Task Cache）开关，由HCOMM通信域管理层在初始化配置管理器时解析一次。HCCL通过通信域配置接口`HcclConfigGetInfo`获取解析结果。复用缓存的任务可减少算子展开开销，但会占用一定的显存。

- `true`或`1`：开启cache开关。
- `false`或`0`：关闭cache开关。

取值大小写不敏感，解析前会去除首尾空白。未设置、空串或仅含空白时均按未配置处理；其他取值会在环境变量初始化时报参数错误。

该变量没有独立默认值。未配置时，沿用[HCCL_OP_EXPANSION_MODE](HCCL_OP_EXPANSION_MODE.md)的cache开关结果。在设备支持此开关，且HCOMM运行时为9.3.0正式版及以上并提供该配置项时，HCCL查询到的显式有效值会覆盖旧开关。例如，在这些条件下，`HCCL_OP_EXPANSION_MODE=AICPU_CacheDisable`关闭的cache开关可通过设置本变量为`1`重新开启。

## 配置示例

在设备支持此开关，且HCOMM运行时为9.3.0正式版及以上并提供该配置项的环境中，启动业务进程前配置：

```bash
export HCCL_OP_EXPANSION_MODE=AICPU_TS
export HCCL_AICPU_TASK_CACHE_ENABLE=0
```

此配置保持AI CPU展开模式，并关闭cache开关。

## 使用约束

- HCCL仅在HCOMM运行时版本为9.3.0正式版及以上时查询此配置项。版本低于9.3.0正式版或无法获取版本时，即使显式设置本变量，也沿用`HCCL_OP_EXPANSION_MODE`的cache开关结果。
- 该变量在HCOMM配置管理器首次成功初始化时解析并缓存，进程内所有通信域共享同一取值。修改或取消该变量后，需重启进程生效。
- 仅控制cache开关，不改变算子的展开模式。开启开关后，是否使用缓存仍取决于设备、算子、算法及组网等准入条件。
- 图模式、对称内存和AlltoAllV/VC算子使用扩展地址格式进行任务缓存，要求HCOMM运行时版本为9.3.0正式版及以上。若算子进入任务缓存准入检查后，发现版本不满足要求或在该检查中无法获取版本，则跳过任务缓存并执行普通算子展开。若在进入该检查前已因版本查询失败而报错，则沿用原有错误处理。使用普通双地址格式的任务缓存不受此版本门槛影响。
- `HCCL_OP_EXPANSION_MODE`取值非法时，初始化仍会报错，本变量不能使其变为有效配置。

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：不支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：不支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas训练系列产品：不支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- Atlas推理系列产品：不支持
<!-- end id6 -->

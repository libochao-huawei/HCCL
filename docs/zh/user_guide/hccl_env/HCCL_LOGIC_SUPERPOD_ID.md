# HCCL_LOGIC_SUPERPOD_ID

## 功能描述

针对Atlas A3系列产品、Ascend 950PR&950DT系列产品和Ascend 960DT系列产品的超节点模式组网，若不使用rank table文件配置集群资源信息，可通过此环境变量指定当前进程所属的超节点ID，实现将一个物理超节点划分为多个逻辑超节点的功能。

该环境变量取值为string类型，长度不超过128字节，默认值为空字符串。

若不配置此环境变量，会获取环境中“Super Pod ID”的值作为超节点ID。

<!-- npu="A3" id1 -->
- Atlas A3系列产品可通过`npu-smi info -t spod-info -i <id> -c <chip_id>`命令查看该值。
<!-- end id1 -->
<!-- npu="960" id2 -->
- 针对Ascend 960DT系列产品，可通过`npu-smi info -t spod-info -i <id>`命令查看该值。
<!-- end id2 -->
<!-- npu="950" id3 -->
- 针对Ascend 950PR&950DT系列产品，可通过`npu-smi info -t spod-info -i <id>`命令查看该值。
<!-- end id3 -->

## 配置示例

```bash
export HCCL_LOGIC_SUPERPOD_ID=super_pod_id_1
```

## 使用约束

- 此环境变量仅适用于超节点模式组网下未使用rank table文件配置集群信息的场景，若使用了rank table文件，则优先使用rank table文件中的配置。
- 此环境变量的作用为将一个物理超节点划分为多个逻辑超节点，不支持将归属于不同物理超节点的rank配置到一个逻辑超节点内。

<!-- npu="960" id5 -->
- 在Ascend 960DT系列产品上，使用`HcclCommInitRootInfo`或`HcclCommInitRootInfoConfig`创建通信域时，只要有一个rank配置了有效的`HCCL_LOGIC_SUPERPOD_ID`，整个通信域都会忽略通过语法校验的选层请求，并打印`WARNING`。选层请求可来自任一rank的[HCCL_USE_NET_LAYER](HCCL_USE_NET_LAYER.md)或`HcclCommConfig.hcclUseNetLayer`。选层表达式有语法错误时，仍返回`HCCL_E_PARA`。
<!-- end id5 -->
<!-- npu="950" id4 -->
- 在Ascend 950PR&950DT系列产品上，使用`HcclCommInitRootInfo`或`HcclCommInitRootInfoConfig`创建通信域时，只要有一个rank配置了有效的`HCCL_LOGIC_SUPERPOD_ID`，整个通信域都会忽略通过语法校验的选层请求，并打印`WARNING`。选层请求可来自任一rank的[HCCL_USE_NET_LAYER](HCCL_USE_NET_LAYER.md)或`HcclCommConfig.hcclUseNetLayer`。选层表达式有语法错误时，仍返回`HCCL_E_PARA`。
<!-- end id4 -->

## 产品支持情况

<!-- npu="960" id6 -->
- Ascend 960DT系列产品：支持
<!-- end id6 -->
<!-- npu="950" id7 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id7 -->
<!-- npu="A3" id8 -->
- Atlas A3系列产品：支持
<!-- end id8 -->
<!-- npu="910b" id9 -->
- Atlas A2系列产品：不支持
<!-- end id9 -->
<!-- npu="910" id10 -->
- Atlas训练系列产品：不支持
<!-- end id10 -->
<!-- npu="310p" id11 -->
- Atlas推理系列产品：不支持
<!-- end id11 -->

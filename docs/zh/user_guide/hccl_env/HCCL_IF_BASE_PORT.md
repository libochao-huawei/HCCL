# HCCL_IF_BASE_PORT

## 功能描述

当通信域的创建方式为“基于root节点信息创建”时，可以通过该环境变量指定Host网卡起始端口号。配置后，HCCL以该起始端口为基础为各NPU分配Host侧端口，用于集群信息收集与控制面建链，且集群信息收集与控制面建链使用不同的端口，实际占用端口数量与产品形态及单机NPU数量相关。

该环境变量需要配置为整数，取值范围为\[1024,65520\]，请确保分配的端口未被占用。

<!-- npu="950" id8 -->
- 针对Ascend 950PR&950DT系列产品，建议起始端口不超过65504，否则可能导致通信域初始化失败。
<!-- end id8 -->

## 配置示例

```bash
export HCCL_IF_BASE_PORT=50000
```

## 使用约束

分布式场景下，HCCL会使用Host服务器的部分端口进行集群信息收集及控制面建链，需要操作系统预留该部分端口。

- 若不通过HCCL_IF_BASE_PORT环境变量指定端口，HCCL默认在60000-60031范围内选择端口，需要执行如下命令预留此范围的操作系统端口：

    ```bash
    sysctl -w net.ipv4.ip_local_reserved_ports=60000-60031
    ```

- 若通过HCCL_IF_BASE_PORT环境变量指定端口，例如指定端口为50000，则HCCL使用50000-50031端口，需要执行如下命令预留此范围的操作系统端口：

    ```bash
    sysctl -w net.ipv4.ip_local_reserved_ports=50000-50031
    ```

- 当通信域的创建方式为“基于多root节点信息分组创建”时，若通过HCCL_IF_BASE_PORT环境变量指定端口，root间mesh建链还需要额外使用32个端口，且使用的端口不能超过65535。例如，指定端口为50000时，HCCL使用50000-50063端口，需要执行如下命令预留此范围的操作系统端口：

    ```bash
    sysctl -w net.ipv4.ip_local_reserved_ports=50000-50063
    ```

- 环境变量[HCCL_HOST_SOCKET_PORT_RANGE](HCCL_HOST_SOCKET_PORT_RANGE.md)的优先级高于本环境变量，若配置了该环境变量，HCCL在Host侧使用的通信端口以该环境变量为准。

<!-- npu="A3,910b" id7 -->
- 针对Atlas A3系列产品和Atlas A2系列产品，若配置了HCCL_HOST_SOCKET_PORT_RANGE，仅集群信息收集使用的Host侧端口以该环境变量为准。
<!-- end id7 -->

## 产品支持情况

<!-- npu="960" id1 -->
- Ascend 960DT系列产品：支持
<!-- end id1 -->
<!-- npu="950" id2 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id2 -->
<!-- npu="A3" id3 -->
- Atlas A3系列产品：支持
<!-- end id3 -->
<!-- npu="910b" id4 -->
- Atlas A2系列产品：支持
<!-- end id4 -->
<!-- npu="910" id5 -->
- Atlas训练系列产品：支持
<!-- end id5 -->
<!-- npu="310p" id6 -->
- Atlas推理系列产品：支持
<!-- end id6 -->

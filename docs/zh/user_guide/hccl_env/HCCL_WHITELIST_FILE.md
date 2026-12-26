# HCCL_WHITELIST_FILE

## 功能描述

当通过HCCL_WHITELIST_DISABLE开启了通信白名单校验功能时，需要通过此环境变量配置指向HCCL通信白名单配置文件的路径，只有在通信白名单中的IP地址才允许进行集合通信。

HCCL通信白名单配置文件格式为：

```text
{ "host_ip": ["ip1", "ip2"], "device_ip": ["ip1", "ip2"] } 
```

其中：

- `device_ip`为预留字段，当前版本暂不支持。
- `host_ip`支持常规IPv4或IPv6地址格式。

> [!NOTE]说明
> 白名单IP需要指定为集群通信使用的有效IP。

## 配置示例

```bash
export HCCL_WHITELIST_FILE=/home/test/whitelist
```

## 使用约束

无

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

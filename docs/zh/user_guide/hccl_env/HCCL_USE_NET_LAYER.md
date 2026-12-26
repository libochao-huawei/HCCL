# HCCL_USE_NET_LAYER

<!-- npu="960,950" id1 -->
## 功能描述

指定通信域允许通信使用的网络拓扑层（Net Layer）。创建独立通信域（直接初始化、无需父通信域的通信域）时，若`HcclCommConfig.hcclUseNetLayer`非空，则优先使用该字段，跳过环境变量的读取和校验。字段为空时读取`HCCL_USE_NET_LAYER`。环境变量未设置或为空字符串时，采用默认选层策略。

变量值为最长31字节的字符串。层号为`0`至`7`，用英文逗号分隔；例如`0,2`表示只允许层0和层2，`not(0,2)`表示排除这两层。允许重复层号和标记之间的ASCII空白。层号顺序不影响选层结果。一个表达式只能是层号列表或用`not(...)`包住的一个层号列表。不支持中文标点、范围（如`0-2`）、嵌套或混用正选与排除（如`0,not(2)`）。

在超节点模式组网下，可通过[HCCL_LOGIC_SUPERPOD_ID](HCCL_LOGIC_SUPERPOD_ID.md)指定当前进程所属的逻辑超节点ID。使用`HcclCommInitRootInfo`或`HcclCommInitRootInfoConfig`创建通信域时，逻辑超节点ID优先于选层配置。只要有一个rank配置了有效的逻辑超节点ID，整个通信域的选层配置就不会生效。

## 配置示例

本例假设各rank均未设置`HCCL_LOGIC_SUPERPOD_ID`。先在一次独立运行中保持`HCCL_USE_NET_LAYER`未设置、通信域选层字段为空，使用与目标应用相同的拓扑和rank建域。各rank可使用HCOMM算子开发接口`HcclRankGraphGetLayers`查询本rank的层号。以下代码中的`comm`为已成功创建的通信域句柄：

```cpp
#include <cinttypes>
#include <cstdio>
#include <hccl/hccl_rank_graph.h>

HcclResult PrintLayers(HcclComm comm)
{
    uint32_t *netLayers = nullptr;
    uint32_t netLayerNum = 0;
    HcclResult ret = HcclRankGraphGetLayers(comm, &netLayers, &netLayerNum);
    if (ret != HCCL_SUCCESS) {
        return ret;
    }
    for (uint32_t i = 0; i < netLayerNum; ++i) {
        std::printf("layer=%" PRIu32 "\n", netLayers[i]);
    }
    return HCCL_SUCCESS;
}
```

返回的层号数组由库管理，调用方无需释放。选层生效时，只返回本rank允许使用的层。

若各rank查询到的层号均为0和2，可在启动新的应用进程前设置以下变量，排除层0，只使用层2。

```bash
export HCCL_USE_NET_LAYER='not(0)'
```

## 使用约束

- `HcclCommInitRootInfo`、`HcclCommInitRootInfoConfig`、`HcclCommInitClusterInfo`和`HcclCommInitClusterInfoConfig`支持显式选层。
- `HcclCommInitAll`没有通信域配置参数，选层配置来自进程环境变量。若该变量指定了合法的显式选层，即使只为跨机通信域设置，同一进程中的`HcclCommInitAll`也会返回`HCCL_E_NOT_SUPPORT`。混用两种建域方式时，可保持环境变量未设置，通过支持选层的Config接口单独配置目标通信域。
- 在多root建域流程中，`HcclGetRootInfoScalable`用于获取root信息。遇到合法的显式选层配置时，`HcclCommInitRootInfoScalable`返回`HCCL_E_NOT_SUPPORT`。
- 建域时先校验本次使用的选层表达式。表达式超长、仅含空白或有语法错误（如`x`）时，返回`HCCL_E_PARA`。
- 使用`HcclCommInitRootInfo`或`HcclCommInitRootInfoConfig`创建通信域时，只要有一个rank配置了有效的[HCCL_LOGIC_SUPERPOD_ID](HCCL_LOGIC_SUPERPOD_ID.md)，整个通信域都会忽略通过语法校验的选层请求，并打印`WARNING`。即使通信域只有一个rank，或因拓扑限制无法拆分逻辑超节点，也不会重新启用选层。
- 选层生效时，正选或排除的层都必须存在，且至少保留一个可用层，否则返回`HCCL_E_PARA`。同一通信域内各rank的有效层集合必须一致。使用`HcclCommInitRootInfo`或`HcclCommInitRootInfoConfig`创建通信域时，若各rank的有效层集合不同，root会广播`HCCL_E_PARA`，参与建域的各rank均返回该错误。
- 使用`HcclCommInitClusterInfo`或`HcclCommInitClusterInfoConfig`时，每个rank按本进程的配置和rank table中自身的拓扑信息校验并建图。该路径不交换各进程的选层结果。即使各rank都建域成功，也不能据此确认有效层集合一致；应在各rank查询并核对层号，再执行集合通信。
- 创建子通信域时，HCOMM根据传入的子域成员rank从父域拓扑构建子图，不会重新读取环境变量。候选层取自父图中本rank可见的拓扑层，无需额外传入候选层列表。若父域已按逻辑超节点ID拆分，子域继承父域分组，忽略通过语法校验的子域选层请求，并打印`WARNING`。否则，子域继承父域允许范围内的层，显式子域参数只能进一步收窄该范围。
- 请在应用启动前设置环境变量。同一进程分别缓存`HCCL_USE_NET_LAYER`和`HCCL_LOGIC_SUPERPOD_ID`首次成功解析的结果，包括未设置或为空字符串的情况。例如，首次建域时读取了两个变量，但只设置了其中一个。此时，另一个变量已按空值缓存，下次建域前再设置也不会生效。
- 选层生效时，建域成功仅表示选层通过建域校验。如果允许层无法满足某个集合通信算子的要求，后续可能在算法匹配、选路或执行阶段失败，不会回退到已禁用的层。具体错误码取决于失败路径。排查时先核对各rank的有效层，再查看该算子首次报错的阶段和错误码。
<!-- end id1 -->

## 产品支持情况

<!-- npu="960" id2 -->
- Ascend 960DT系列产品：支持
<!-- end id2 -->
<!-- npu="950" id3 -->
- Ascend 950PR&950DT系列产品：支持
<!-- end id3 -->
<!-- npu="A3" id4 -->
- Atlas A3系列产品：不支持
<!-- end id4 -->
<!-- npu="910b" id5 -->
- Atlas A2系列产品：不支持
<!-- end id5 -->
<!-- npu="910" id6 -->
- Atlas训练系列产品：不支持
<!-- end id6 -->
<!-- npu="310p" id7 -->
- Atlas推理系列产品：不支持
<!-- end id7 -->

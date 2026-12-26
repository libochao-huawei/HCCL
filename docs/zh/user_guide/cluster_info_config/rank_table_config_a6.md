# rank table配置资源信息（Ascend 960DT系列产品）

对Ascend 960DT系列产品，rank table文件需要配合拓扑文件初始化HCCL通信域。

> [!NOTE]说明
>
> - rank table文件大小最大支持1GB。
> - Ascend 960DT系列产品的每个NPU包含2个Die（Die0和Die1）。rank table中每个NPU对应一个rank，两个Die的网络地址和端口在同一个rank的`rank_addr_list`中分别配置。

## 拓扑说明

Ascend 960DT系列产品支持CLOS组网，下图以2个AI Server、每个AI Server中2个NPU（2*2P）的CLOS双平面拓扑为例：

- `local_id`与`device_id`相同，取值范围为[0, 实际NPU数量-1]。
- 每个NPU包含Die0和Die1，Device侧网络端口分别接入Plane 0和Plane 1。
- Plane 0和Plane 1为两张独立交换网络，NPU之间无直连；rank table中通过`plane_id`区分平面。
- `plane_id`以拓扑文件中端口组的平面归属为准。
- 网络层次：Layer0为Server内全交换，Layer1为跨Server CLOS。

![Ascend 960DT系列产品的2*2P Server CLOS拓扑示例](figures/comm_connect_a6_example.png)

拓扑图仅示意部分NPU和端口连接，实际以拓扑文件为准。

## 拓扑文件配置

拓扑文件配置了物理拓扑信息和路由信息，存储路径为“/usr/local/Ascend/driver/topo/”，无需用户手工配置，产品出厂时自动配置，用户仅需了解其格式及字段含义。

以下以1个AI Server中的2个NPU为例，展示CLOS双平面拓扑文件的部分配置；rank table配置见下文。示例仅列出部分端口，实际端口范围以出厂拓扑文件为准。

```json
{
    "version": "2.0",
    "peer_count": 2,
    "peer_list": [
        { "local_id": 0 },
        { "local_id": 1 }
    ],
    "edge_count": 4,
    "edge_list": [
        {
            "net_layer": 0,
            "link_type": "PEER2NET",
            "protocols": ["UB_CTP", "UB_MEM"],
            "local_a": 0,
            "local_a_ports": ["0/0", "0/1", "0/2", "0/3"],
            "topo_instance_id": 0,
            "topo_type": "CLOS",
            "position": "DEVICE"
        },
        {
            "net_layer": 0,
            "link_type": "PEER2NET",
            "protocols": ["UB_CTP", "UB_MEM"],
            "local_a": 0,
            "local_a_ports": ["1/8", "1/9", "1/10", "1/11"],
            "topo_instance_id": 1,
            "topo_type": "CLOS",
            "position": "DEVICE"
        },
        {
            "net_layer": 0,
            "link_type": "PEER2NET",
            "protocols": ["UB_CTP", "UB_MEM"],
            "local_a": 1,
            "local_a_ports": ["0/0", "0/1", "0/2", "0/3"],
            "topo_instance_id": 0,
            "topo_type": "CLOS",
            "position": "DEVICE"
        },
        {
            "net_layer": 0,
            "link_type": "PEER2NET",
            "protocols": ["UB_CTP", "UB_MEM"],
            "local_a": 1,
            "local_a_ports": ["1/8", "1/9", "1/10", "1/11"],
            "topo_instance_id": 1,
            "topo_type": "CLOS",
            "position": "DEVICE"
        }
    ]
}
```

Layer1复用同一组交换端口，通过`net_layer: 1`区分，因此示例仅列出Layer0的边，省略Layer1的边。网络拓扑文件配置说明如下所示：

| 一级配置项 | 二级配置项 | 配置说明 |
| --- | --- | --- |
| version |  | 必选。<br>拓扑文件模板版本信息。<br>固定配置为：2.0。 |
| peer_count |  | 必选。<br>当前拓扑文件包含的NPU个数，取值范围：[1, 513]。示例中为2。 |
| peer_list |  | 必选。<br>当前拓扑文件包含的NPU列表。 |
|  | local_id | 必选。<br>NPU在拓扑文件中的本地ID，取值范围：[0, peer_count-1]。 |
| edge_count |  | 必选。<br>物理连接边数，取值范围：[0, UINT32_MAX]。 |
| edge_list |  | 必选。<br>物理连接边列表。 |
|  | net_layer | 必选。<br>当前物理链路所属的网络层次，取值范围：[0,7]。 |
|  | link_type | 必选。<br>当前物理链路的连接类型，支持以下取值：<br>  - PEER2PEER<br>  - PEER2NET |
|  | protocols | 必选。<br>当前链路支持的协议列表，支持以下取值：<br>  - UB_CTP<br>  - UB_RTP<br>  - ROCE<br>  - HCCS<br>  - TCP<br>  - UB_MEM<br>  - UBOE |
|  | local_a | 必选。<br>通信链路一端NPU的物理ID。<br>该ID须存在于“peer_list”中。 |
|  | local_a_ports | 必选。<br>当前层次的通信链路在“local_a”对应的NPU中使用的端口列表，字符串数组，长度为1~64，列表中每个值的格式为：Die ID/端口ID。<br>Ascend 960DT系列产品场景下，单个Die最多配置20个端口。 |
|  | local_b | 当`link_type`为`PEER2PEER`时必选。<br>通信链路另一端NPU的物理ID。<br>该ID须存在于“peer_list”中。 |
|  | local_b_ports | 当`link_type`为`PEER2PEER`时必选。<br>当前层次的通信链路在“local_b”对应的NPU中使用的端口列表，字符串数组，长度为1~64，每个端口的配置格式为：Die ID/端口ID。<br>Ascend 960DT系列产品场景下，单个Die最多配置20个端口。 |
|  | topo_instance_id | 可选。<br>拓扑实例ID，取值范围：[0, UINT32_MAX]。 |
|  | topo_type | 可选。<br>拓扑实例的拓扑类型，支持以下取值：<br>- CLOS（默认值）：所有节点均可互通，例如通过交换机连接的胖树结构。<br>- 1DMESH：Device和Device之间直连，全互联拓扑。 |
|  | position | 可选。<br>通信链路使用的网卡所属位置，支持以下取值：<br>  - HOST<br>  - DEVICE（默认值） |

## rank table文件配置

以下以1个AI Server中的2个NPU为例，展示EID地址类型的rank table配置：

```json
{
    "version": "2.0",
    "rank_count": 2,
    "rank_list": [
        {
            "rank_id": 0,
            "local_id": 0,
            "device_id": 0,
            "device_port": 16666,
            "host_port": 60001,
            "level_list": [
                {
                    "net_layer": 0,
                    "net_instance_id": "sp_0_srv_0_idx_0",
                    "net_type": "TOPO_FILE_DESC",
                    "net_attr": "",
                    "rank_addr_list": [
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010001",
                            "ports": ["0/0", "0/1", "0/2", "0/3"],
                            "plane_id": "plane_pg_0"
                        },
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010002",
                            "ports": ["1/8", "1/9", "1/10", "1/11"],
                            "plane_id": "plane_pg_1"
                        }
                    ]
                },
                {
                    "net_layer": 1,
                    "net_instance_id": "sp_0_idx_0",
                    "net_type": "CLOS",
                    "net_attr": "",
                    "rank_addr_list": [
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010003",
                            "ports": ["0/0", "0/1", "0/2", "0/3"],
                            "plane_id": "plane_pg_0"
                        },
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010004",
                            "ports": ["1/8", "1/9", "1/10", "1/11"],
                            "plane_id": "plane_pg_1"
                        }
                    ]
                }
            ]
        },
        {
            "rank_id": 1,
            "local_id": 1,
            "device_id": 1,
            "device_port": 16667,
            "host_port": 60002,
            "level_list": [
                {
                    "net_layer": 0,
                    "net_instance_id": "sp_0_srv_0_idx_0",
                    "net_type": "TOPO_FILE_DESC",
                    "net_attr": "",
                    "rank_addr_list": [
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010011",
                            "ports": ["0/0", "0/1", "0/2", "0/3"],
                            "plane_id": "plane_pg_0"
                        },
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010012",
                            "ports": ["1/8", "1/9", "1/10", "1/11"],
                            "plane_id": "plane_pg_1"
                        }
                    ]
                },
                {
                    "net_layer": 1,
                    "net_instance_id": "sp_0_idx_0",
                    "net_type": "CLOS",
                    "net_attr": "",
                    "rank_addr_list": [
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010013",
                            "ports": ["0/0", "0/1", "0/2", "0/3"],
                            "plane_id": "plane_pg_0"
                        },
                        {
                            "addr_type": "EID",
                            "addr": "00000000000000000000000001010014",
                            "ports": ["1/8", "1/9", "1/10", "1/11"],
                            "plane_id": "plane_pg_1"
                        }
                    ]
                }
            ]
        }
    ]
}
```

rank table文件配置说明如下所示：

| 一级配置项 | 二级配置项 | 三级配置项 | 四级配置项 | 配置说明 |
| --- | --- | --- | --- | --- |
| version |  |  |  | 必选。<br>rank table模板版本信息。<br>固定配置为：2.0。 |
| rank_count |  |  |  | 必选。<br>参与集合通信的rank数量，即NPU数量，取值范围：[1, 262144]。 |
| rank_list |  |  |  | 必选。<br>参与集合通信的rank列表。 |
|  | rank_id |  |  | 必选。<br>rank唯一标识，请配置为整数，从0开始配置，且全局唯一，取值范围：[0, NPU总数-1]。<br>- 建议rank_id按照超节点 → Server → Board → NPU的物理连接顺序进行排序，将物理连接上较近的NPU编排在一起，否则可能会对性能造成影响。<br>- 不同AI Server或Board中的rank_id不支持交叉配置。<br> &nbsp;&nbsp; 正例：server 1中的rank_id集合为{0,1,2,3}，server 2中的rank_id集合为{4,5,6,7}。<br> &nbsp;&nbsp; 反例：server 1中的rank_id集合为{0,1,2,7}，server 2中的rank_id集合为{3,4,5,6}。 |
|  | local_id |  |  | 必选。<br>NPU在当前AI Server中的唯一标识，与device_id相同，取值范围：[0, 实际NPU数量-1]。 |
|  | device_id |  |  | 必选。<br>NPU的物理ID，取值范围：[0, 实际NPU数量-1]。 |
|  | device_port |  |  | 可选。<br>Device网卡的通信端口，取值范围为[1,65535]，需要确保指定的端口未被其他进程占用。需要注意，[1,1023]为系统保留端口，应避免使用这些端口。<br>单卡多进程的业务场景下，建议配置此字段，并且不同的业务进程需要设置不同的端口号，否则业务可能会因为端口冲突运行失败。 |
|  | host_port |  |  | 可选。<br>Host网卡的通信端口，取值范围为[1,65535]，需要确保指定的端口未被其他进程占用。需要注意，[1,1023]为系统保留端口，应避免使用这些端口。<br>Host网卡集合通信的业务场景下，建议配置此字段，并且不同的业务进程需要设置不同的端口号，否则业务可能会因为端口冲突运行失败。 |
|  | level_list |  |  | 必选。<br>rank在每个网络层次的资源信息。<br>此列表下数组长度不能超过8。 |
|  |  | net_layer |  | 必选。<br>网络层次，取值范围：[0,7]。<br>net_layer需要从0开始编号，以升序的形式排列。 |
|  |  | net_instance_id |  | 必选。<br>该网络层次下的实例ID，用户自定义，同一个net_layer下保持唯一，长度不超过1024。 |
|  |  | net_type |  | 必选。<br>该网络层次的网络类型。<br>当“net_layer”取值为“0”时，该参数仅支持配置为“TOPO_FILE_DESC”，代表通过拓扑文件描述。<br>当“net_layer”取值为非0时，该参数支持以下两种配置：<br>  - CLOS：代表所有节点均可互通，例如通过交换机连接的胖树结构。<br>  - TOPO_FILE_DESC：代表网络类型通过拓扑文件描述。 |
|  |  | net_attr |  | 可选。<br>预留字段，表示该网络层次的其他信息。 |
|  |  | rank_addr_list |  | 必选。<br>当前rank在该网络层次使用的网络地址信息。<br>此列表下数组长度不能超过24。Ascend 960DT系列产品的双平面Device侧场景下，每个Die需要单独配置，并使用不同的plane_id。 |
|  |  |  | addr_type | 必选。<br>当前rank的地址类型，支持以下取值：<br>  - `EID`：通过HCCN TOOL查询获取EID。<br>  - `IPV4`：只用于Host网卡场景，在Host通过ifconfig -a获取，需要配置和NPU只有一跳PCIE-SW连接的网卡。<br>  - `IPV6`：只用于Host网卡场景，在Host通过ifconfig -a获取，需要配置和NPU只有一跳PCIE-SW连接的网卡。 |
|  |  |  | addr | 必选。<br>当前rank的网络地址，字符串类型，长度范围1~256，地址需要符合“addr_type”指定的地址格式。 |
|  |  |  | ports | 必选。<br>“addr”绑定的端口列表，字符串数组，每个元素格式为：Die ID/端口ID。<br>注意：一个端口在同一个网络层次下，只能映射到一个地址。Ascend 960DT系列产品场景下，单个地址最多支持配置20个端口，单个端口字符串最大长度为32。 |
|  |  |  | plane_id | 可选。<br>网络平面ID，默认值为“0”。Ascend 960DT系列产品的双平面Device侧场景下，Die0和Die1应配置不同的plane_id，例如`plane_pg_0`和`plane_pg_1`。 |

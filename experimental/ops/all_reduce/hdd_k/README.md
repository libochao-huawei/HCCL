# HDD(k) AllReduce（AICPU）

简体中文 | [English](./README_en.md)

HDD(k)是一个实验性的参数化AllReduce算法，注册名称为`AicpuAllReduceSoleHDDK`。
该算法运行在AICPU引擎上，使用预设的时延和带宽模型选择折半因子`k`，也可通过环境变量覆盖选择结果。

本实现的C++符号使用`HDDK`，路径使用`hdd_k`，环境变量名称使用`HDD_K`。

本模块遵循《[experimental目录指南](../../../README.md)》中的原型生命周期约定。
默认构建不包含实验性代码。运行时需设置`HCCL_EXPERIMENTAL_HDD_K=true`才能启用HDD(k)；
编译期开关`hddKEnabled`当前为`true`。

## 设计动机

当rank数为`p = 2^n`时，`k`控制在整段范围交换之前执行的折半步数：

- `k = n`：递归折半-倍增，共`2n`步交换
- `k = 0`：递归倍增，共`n`步全量交换
- `0 < k < n`：混合调度，共`n + k`步交换

本实现评估`[0, n]`内的每个`k`，在传输量、时延和本地归约开销之间进行权衡。
模型参数以预设值编译到模板中。

## 设计

### 交换调度

执行器每轮将本轮数据划分为`p`个分片。前`p - 1`个分片各包含`floor(count / p)`个元素，
最后一个分片包含剩余元素。每个rank维护其持有的分片范围`[lo, hi)`，
并与匹配后rank列表中索引为`myRankIdx_ ^ d`的超立方邻居交换数据。

| 阶段 | 步索引 | 距离 | 操作 | 操作后的范围 |
|---|---|---|---|---|
| 折半（Halving） | `s = 0 .. k - 1` | `2^s` | 通过写入归约交换互补的两个半区 | 减半 |
| 倍增（Doubling） | `s = k .. n - 1` | `2^s` | 通过暂存区交换已持有范围，然后在本地归约 | 不变 |
| 收集（Gather） | `s = k - 1 .. 0` | `2^s` | 交换已持有范围，不进行归约；最后一步从对端CCL读取 | 加倍 |

没有对应步索引的阶段会被跳过。

当`k > 0`时，第一步折半直接从输入发送待发送的半区，通信前仅将本地保留的半区拷贝到CCL缓冲区。
最后一步收集直接从对端CCL读取缺失的半区并写入输出，之后仅需拷贝本地已持有的半区。
在分片大小均衡且用户缓冲区与CCL缓冲区分离时，本地拷贝的数据量由`2 * D`降为`D`，
对应的HBM读写流量由`4 * D`降为`2 * D`。

执行器要求完整输入和输出数据范围（指定数据类型的`count`个元素）均与整个CCL工作区不重叠。
对于任何重叠，包括完全相同的地址以及带偏移的CCL视图，执行器都会在下发拷贝或通信任务前返回`HCCL_E_PARA`。
校验覆盖全部数据轮次和倍增阶段的暂存区。用户输入与输出缓冲区之间的别名关系遵循现有AllReduce要求。

模板保留了内部CCL别名路径，并通过直接调用模板的单元测试进行验证。这些路径不扩展执行器的缓冲区约定。
所有rank均在最后一步收集中使用读取操作，读取封装会等待对端完成读取，之后才允许下一轮复用CCL。
当`k = 0`且使用执行器要求的独立缓冲区时，仍需保留两次整段拷贝。
所有操作使用一个主线程。通信域只有一个rank时，直接执行输入到输出的本地拷贝。

在各分片大小相等时，每个rank发送的数据量与本轮数据量之比为
`2 * (1 - 2^-k) + (n - k) * 2^-k`，不包含本地拷贝。
当`k = n`时，该比例为`2 * (1 - 1/p)`。

### 图模式与对称内存

HDD(k)在`OPBASE`和图模式（`OFFLOAD`）下均保留CCL中转，包括`param.supportSymmetricMemory`为`true`的情况。
公共AICPU资源分配流程在这两种模式下均提供本端和对端CCL缓冲区。
所有远端数据地址均使用`channel.remoteCclMem`，每轮数据量仍受CCL工作区容量限制。

HDD(k)不使用已注册的对端图模式缓冲区或对称用户窗口进行零拷贝通信。
模板不消费`enableRemoteMemAccess`，执行器也不启用对称用户窗口的地址重映射。
第一步从本地输入直接发送和最后一步直接读入本地输出的优化仍然生效；两者均不需要对端用户缓冲区地址。
执行器在这些模式下保持相同的输入、输出与CCL工作区不重叠约定。

### 自适应选择k

`SelectKFactor`首先检查`HCCL_HDD_K_OVERRIDE`。有效的覆盖值会立即返回。
否则，函数评估从`0`到`n`的全部候选值，保留预估耗时最小的`k`；预估耗时相同时保留较小的`k`。

目标函数包含以下部分：

- 交换时延：`(n + k) * ALPHA`
- 折半与收集传输：各折半步骤预估传输时间的两倍
- 倍增传输：剩余各步骤中已持有范围的预估传输时间
- 倍增阶段的本地归约：`(n - k) * (D / 2^k) * GAMMA`
- CCL拷贝：`k > 0`时为`2 * D / B_HBM`；多个rank且`k = 0`时为`4 * D / B_HBM`

拷贝估算假设分片大小均衡，且标准用户输入、输出缓冲区均与CCL分离。
单rank只需一次拷贝，预估耗时为`2 * D / B_HBM`。
由于不同`k`对应的拷贝节省量不同，拷贝开销也参与因子选择。

其中，`D`为`OpParam::inputSize`，单位为字节。
对于步索引`s`，当`s < podDimension`时，带宽为`B_SRV * utilization`；否则为`B_POD`。
编译到模板中的预设值如下：

| 参数 | 值 |
|---|---|
| `ALPHA` | `2`微秒 |
| `B_SRV` | `(6 * 48 + 2 * 53.125) * 1000`字节/微秒 |
| `B_POD` | `48 * 1000`字节/微秒 |
| `B_HBM` | `0.7 * 4000 * 1000`字节/微秒 |
| `GAMMA` | `3 / B_HBM`微秒/字节 |
| 默认`podDimension` | `3` |

链路利用率来自包含23项的`CLOS_UB_UTIL`查找表。
查表时选择字节边界不大于查询值的最后一项；超出表范围时使用相应端点值。
步骤从0开始编号时，折半步骤`d`发送`D >> (d + 1)`字节，并按该大小查询利用率；
倍增步骤使用`D >> k`对应的利用率。

模板在构造时使用原始`param.inputSize`选择`k`。
执行器在全部数据轮次中复用该因子，不会为最后一轮较短的数据重新选择因子。

### 选择器成本系数

`CalcCostCoeff`通过公共NHR传输、本地拷贝、本地归约、时延和启动开销估算器，
为HCCL算法选择提供成本系数。此过程独立于`SelectKFactor`。

当前系数计算以固定的`k = n`作为占位实现，不使用自适应选择结果或`HCCL_HDD_K_OVERRIDE`。
因此，即使执行时使用其他`k`，选择器系数仍描述折半-倍增端点。
对于模型中分片大小均衡且标准用户缓冲区与CCL分离的端点，
本地拷贝系数按一份数据量计费：两次半区拷贝，或单rank的一次直接拷贝。

### 缓冲区使用

| 选择的因子 | 每轮所需CCL临时空间 |
|---|---|
| `k = n` | 一份本轮数据量 |
| `k < n` | 两份本轮数据量，包含倍增阶段暂存区 |

执行器将CCL缓冲区容量除以临时空间倍率，再向下对齐到`HCCL_MIN_SLICE_ALIGN`，最后换算为元素个数。
随后按轮次处理输入，各轮的输入和输出使用相同的数据偏移。
每轮容量为零时返回错误。当`k < n`时，`KernelRun`还会检查暂存区容量。

### 代码布局

```text
hdd_k/
├── CMakeLists.txt                              # add_subdirectory(template / executor)
├── executor/
│   ├── CMakeLists.txt                          # 将执行器加入hccl构建目标
│   ├── ins_v2_all_reduce_hdd_k_executor.h
│   └── ins_v2_all_reduce_hdd_k_executor.cc       # 运行时开关、注册与执行编排
└── template/
    ├── CMakeLists.txt
    └── aicpu/
        ├── CMakeLists.txt                      # 将模板加入hccl构建目标
        ├── hdd_k_cost_model.h                  # 内部候选成本计算器
        ├── ins_temp_all_reduce_hdd_k.h
        └── ins_temp_all_reduce_hdd_k.cc         # 因子选择、资源、成本与交换
```

模块CMake文件将两个`.cc`文件加入主机侧`hccl`目标。
公共的[实验算子CMake文件](../../CMakeLists.txt)还会在设备侧目标`hccl_aicpu_kernel`存在时，
将它们加入该目标。

[执行器](executor/ins_v2_all_reduce_hdd_k_executor.cc)负责开关、拓扑探测和数据分轮处理。
[模板](template/aicpu/ins_temp_all_reduce_hdd_k.cc)负责选择`k`、申请到全部`n`个超立方邻居的通道，
并执行三个阶段。

### 注册与选择

- `REGISTER_EXEC_V2`使用`InsV2AllReduceHDDKExecutor`、`TopoMatchOneLevel`和`InsTempAllReduceHDDK`
  注册`AicpuAllReduceSoleHDDK`
- 执行器注册同时编译到主机侧和AICPU侧；选择器属性及其环境开关、rank数回调显式使用
  `#ifndef AICPU_COMPILE`保护
- 引擎为`OpExecuteConfig::AICPU_TS`；声明的level-0拓扑掩码包含`MESH_1D`、`CLOS`和`MESH_1D_CLOS`，
  并启用level-1 NHR支持
- 不支持PCIe。`isSupportLevel0PcieMix`显式设为`false`，`CalcCostCoeff`也会拒绝标记为`level0PcieMix`的拓扑。
  模板在下发任务前检查全部超立方邻居；若选中的通道使用PCIe，则返回`HCCL_E_NOT_SUPPORT`
- `topoCustomCheck`要求rank数为2的幂；执行器在`CalcCostCoeff`中重复该检查
- 属性显式设置`algoTypes = {AlgoType::NHR}`，因为`ParseAlgName`不识别`HDDK`
- `TopoMatchOneLevel`必须找到包含通信域全部rank的合适物理层
- 启用HDD(k)后，`opPriorityCheck`返回`true`，使其在通过可用性检查后获得优先级；
  显式`HCCL_ALGO`偏好和其他优先候选仍可能影响最终选择
- 禁用HDD(k)时不返回成本系数，候选会在排序前被移除
- 当`GetDeterministicLevel(comm)`返回`DETERMINISTIC_ENABLE`或`DETERMINISTIC_STRICT`时，
  HDD(k)同样不返回成本系数，即使配置了算法偏好也如此。
  查询接口支持通信域配置时使用该配置，否则回退到`HCCL_DETERMINISTIC`。
  不同`k`可能改变浮点归约顺序

## 构建与使用

先按照《[构建指南](../../../../docs/zh/build/build.md)》准备Linux构建环境，再从仓库根目录执行：

```bash
# 构建包含实验算子的主机侧库和AICPU设备侧代码。
bash build.sh --pkg --full --experimental
```

按照构建指南安装生成的主机侧和设备侧包，然后在AICPU引擎上运行AllReduce任务。

`IsHddKEnabled()`中的编译期开关当前为`constexpr bool hddKEnabled = true;`。
将其设为`false`后，无论环境变量如何设置，HDD(k)都不会启用。
在当前源码下，使用以下配置启用自动因子选择，并确保所有rank的环境设置一致：

```bash
export HCCL_EXPERIMENTAL_HDD_K=true
unset HCCL_HDD_K_OVERRIDE
unset HCCL_HDD_K_POD_DIMENSIONS
```

例如，在八rank通信域（`n = 3`）中强制使用中间调度`k = 2`：

```bash
export HCCL_HDD_K_OVERRIDE=2
```

### 环境变量

| 变量 | 有效值 | 默认值 |
|---|---|---|
| `HCCL_EXPERIMENTAL_HDD_K` | 字符串严格等于`true`时启用HDD(k) | 禁用 |
| `HCCL_HDD_K_OVERRIDE` | `[0, log2(rankSize)]`内的整数`k` | 自动选择 |
| `HCCL_HDD_K_POD_DIMENSIONS` | `int`可表示的非负整数 | `3` |

两个整数配置均使用`std::from_chars`解析，并要求整个字符串都被解析。
空值、格式错误、超出`int`范围或带有首尾空白的值均视为未设置。
成功解析但超出有效范围的`k`会产生告警，并回退到自动选择；负的POD维度会产生告警并使用`3`。

`HCCL_HDD_K_POD_DIMENSIONS`只改变带宽模型中的链路分界。
值为`0`时所有步骤均使用`B_POD`；值不小于`n`时所有步骤均使用服务器内带宽分支。
存在有效的`HCCL_HDD_K_OVERRIDE`时，不读取此配置。

取消设置`HCCL_HDD_K_OVERRIDE`可恢复自动因子选择。
取消设置`HCCL_EXPERIMENTAL_HDD_K`可在后续运行中禁用HDD(k)。

### 检查执行情况

在执行日志中查找`InsV2AllReduceHDDKExecutor`和`InsTempAllReduceHDDK`。
资源日志包含`n`和`k`。启用调试日志后，自动选择会记录每个候选的预估成本和`auto mode picked`；
有效的覆盖值会记录`HCCL_HDD_K_OVERRIDE=... applied`。

### 运行CPU单元测试

独立测试使用CPU桩编译HDD(k)执行器和模板，无需CANN或NPU硬件即可运行。
请准备CMake、C++17编译器和`nm`，然后在仓库根目录执行以下命令。GoogleTest为可选依赖。

```bash
cmake -S test/ut/hdd_k -B /tmp/hccl-hdd-k-ut
cmake --build /tmp/hccl-hdd-k-ut
ctest --test-dir /tmp/hccl-hdd-k-ut -V
```

如果之前从测试的旧路径构建过，请使用新的构建目录。
独立测试成功运行时，四个CTest条目均通过。

| CTest条目 | 检查对象 | 检查内容 |
|---|---|---|
| `hdd_k_host_symbols` | 主机侧执行器 | 包含`IsHddKEnabled`和`CalcCostCoeff`，并引用外部函数`IsPowerOfTwo`。 |
| `hdd_k_device_symbols` | AICPU侧执行器 | 不包含`IsPowerOfTwo`符号。 |
| `hdd_k_device_template_symbols` | AICPU侧模板 | 定义`KernelRun`，且不引用外部函数`IsPowerOfTwo`。 |
| `hdd_k_test` | CPU测试运行器 | 检查AllReduce结果、数据传输、成本估算和执行器选择。 |

三项符号检查均使用`nm`。主机侧和AICPU侧的执行器目标文件都必须包含`Orchestrate`和工厂函数
`CreateAicpuAllReduceSoleHDDK`。AICPU侧的执行器和模板目标文件均不得包含`DlHcommFunction`、
`IsHddKEnabled`或`AlgAttrsRegistry`符号。

`hdd_k_test`输出`Passed 721 AllReduce cases`和`Passed 192 execution-mode cases`。
该测试检查1、2、4、8和16个rank上全部因子的INT32 AllReduce结果及本地拷贝数据量，
覆盖非均匀分片、原地缓冲区、CCL别名、不同对端输出布局、非零偏移、多轮处理、SUM/MIN/MAX以及拷贝成本选择。
一个64-rank用例覆盖三步折半、三步倍增和三步收集。
其他测试检查无效配置、资源限制和执行器选择约束。
执行器缓冲区测试检查工作区别名在下发任何任务前被拒绝，并覆盖相邻但不重叠的缓冲区、空数据，
以及跨多轮处理的完整操作范围校验。传输桩会拒绝源和目标范围部分重叠的本地拷贝。
CCL别名结果用例直接调用模板，不代表执行器支持这些输入。
PCIe约束测试检查选择阶段的排除，以及八rank上全部因子和超立方距离在下发拷贝或通信前的拒绝行为。
执行模式用例覆盖`OPBASE`/`OFFLOAD`、对称内存及远端访问标志、八rank上的全部因子、独立和原地缓冲区，
以及跨多轮处理且最后一轮数据不足一整轮时的SUM/MIN/MAX。
这些用例只使用对端CCL地址，验证结果与本地拷贝数据量保持不变。

`hdd_k_model_test.cc`在`n = 1..6`的对数分布数据量与利用率档位边界上，
将候选成本与独立的双精度参考实现进行比对，检查Doubling/HD解析端点、相等成本下的选择、
POD维度、格式错误及越界的环境变量值，以及覆盖值的优先级。
新增测试覆盖1至64的全部2次幂rank规模中每个rank和因子的`CalcRes`请求。
交换轨迹检查XOR伙伴、单比特距离、对齐连续的归属范围、分片地址和大小、`n + k`轮数，
以及范围最终闭合。多rank的`Orchestrate`用例使用对齐及带填充的工作区容量，
覆盖整轮和不足一整轮的尾轮、原地缓冲区、全部因子与自动选参。
对齐后容量为零时，必须在下发任务前失败。运行器分别输出模型、资源请求和执行器用例数。
自动选参还覆盖根据完整输入选择混合因子，并在较小的CCL数据轮次中复用该因子的情况。

独立测试使用SDK及框架桩，不验证CANN API兼容性、真实HCOMM传输或硬件性能。
执行模式用例在CPU展开时设置标志，不执行图捕获、图重放或真实对称内存窗口操作。

在已安装CANN的Linux环境中，执行`bash build.sh -u --experimental`。
如果CMake创建了`executor_guards_test`目标，该目标还会包含`HddKRegistration`测试。
这些用例通过实际注册表检查执行器查找、算法属性和rank数过滤，独立于上述四个CTest条目运行。

## 当前状态

| 项目 | 状态 |
|---|---|
| 执行器、注册与运行时开关 | 已实现 |
| `[0, n]`内全部`k`的折半、倍增和收集 | 已实现 |
| 自动因子选择与环境变量覆盖 | 已实现，使用编译时模型预设 |
| 选择器成本系数 | 已实现，使用占位值`k = n` |
| 主机侧和设备侧构建集成 | 已包含在CMake中 |
| HDD(k)专用CPU UT | 已实现在`test/ut/hdd_k/`中；SDK集成尚未验证 |
| HDD(k)专用SDK ST和硬件基准测试 | 待完成 |

## 限制

- rank数必须为非零的2的幂
- 必须禁用确定性模式，包括通过`HCCL_HDD_K_OVERRIDE`固定`k`的情况
- 使用AICPU引擎和一个主线程执行
- 输入和输出数据范围均不得与整个CCL工作区重叠
- 拓扑匹配必须提供包含全部rank的单一物理层；当前没有分层调度
- 不支持PCIe通道和PCIe混合拓扑；PCIe读取调度尚未实现或验证
- 通过属性排除`PROD`、`HCCL_DATA_TYPE_INT64`、`HCCL_DATA_TYPE_UINT64`和`HCCL_DATA_TYPE_FP64`
- `k < n`时需要额外的暂存区，大小等于一份本轮数据量
- 自动选择`k`使用原始输入大小和固定预设，包括链路利用率查找表
- 选择器成本系数仍假设`k = n`，可能与实际执行调度不同

## 后续工作

按照experimental目录策略，在此跟踪模块后续工作：

- [ ] 使选择器成本系数与实际执行的`k`保持一致
- [ ] 根据硬件测量结果校准自适应模型预设和链路利用率表
- [ ] 评估按单个数据轮次选择因子的方案
- [ ] 为端点因子、中间因子、非均匀分片和缓冲区分轮处理补充SDK ST及硬件覆盖

获得物理NPU硬件后，实现并验证以下功能：

- [ ] 增加PCIe支持，使用读取交换并完成所需的缓冲区准备。
- [ ] 通过对称内存直接访问对端用户缓冲区，减少CCL中转和本地拷贝。

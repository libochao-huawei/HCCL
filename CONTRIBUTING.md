# 贡献指南

感谢您对HCCL的关注，本项目欢迎广大开发者体验并参与贡献。在参与社区贡献之前，请参见[cann-community](https://gitcode.com/cann/community)了解行为准则，进行CLA协议签署，了解源码仓的贡献流程。该社区详细介绍了参与CANN开源项目贡献的前置条件，包括但不限于：

1. 如何提交 PR
2. GitCode工作流
3. 流水线触发命令
4. 代码检视
5. 其他注意事项

## 期望的贡献

- 问题修复：修复自己发现的或在Issue列表中的Bug，比如代码中的逻辑错误、内存泄漏或崩溃等问题；
- 社区任务：领取HCCL社区公布的任务；
- 性能优化：针对特定算子或特定架构的性能优化；
- 新功能支持：增加框架功能、新算子或新业务场景的支持；
- 文档优化：改进文档、注释或使用用例；
- 帮助解决他人Issue：对社区中他人遇到的问题发表评论交流，协助解决并共同优化易用性；如需跟踪处理，可在对应 Issue 评论框输入 `/assign` 或 `/assign @yourself` 认领。

## 预备知识

### 编码规范

请遵从[CANN社区编码规范](https://gitcode.com/cann/community/tree/master/contributor/coding-standards)，包括但不限于代码格式化、注释规范、变量/函数/类/接口命名规范与代码流程规范，亦可参考 Google [开源代码规范](https://google.github.io/styleguide/)。

### PR规范

1. 提交 PR 时，请按照 PR 模板仔细填写本次 PR 的业务背景、目的、方案等信息；
2. **所有PR都必须关联Issue**，请在PR描述中引用对应的Issue编号；
3. 使用 Git 提交代码前，请参考 [pre-commit工具使用指导](./docs/zh/build/pre-commit-guide.md)，以保持代码风格一致且符合合规规范；
4. 若您的修改不是简单问题处理，而是涉及到新增功能、新增算子或算法、新增接口、新增配置参数或者修改代码流程等，请务必先通过 Issue 进行方案讨论，以避免您的代码被拒绝合入。若您不确定本次修改是否可被归为"简单问题处理"，亦可通过提交 Issue 进行方案讨论；
5. 如分支中存在多个无效 commit，建议在提交 PR 前通过 rebase 合并 squash，保持提交历史简洁，具体参考 [git rebase](https://git-scm.com/docs/git-rebase)；commit message 需符合 `<类型>: <简短描述>` 格式，类型取值如下：

   | 类型 | 说明 | 示例 |
   | -------- | ---------- | ---------------------------- |
   | feat | 新功能 | feat: 添加用户注册功能 |
   | fix | 修复 bug | fix: 修复登录态过期问题 |
   | docs | 文档更新 | docs: 更新 API 使用说明 |
   | style | 代码格式调整（不影响逻辑） | style: 调整代码缩进 |
   | refactor | 重构（非功能新增/修复） | refactor: 优化用户服务类结构 |
   | perf | 性能优化 | perf: 减少数据库查询次数 |
   | test | 测试相关 | test: 添加登录功能单元测试 |
   | chore | 构建/工具链变更 | chore: 更新编译配置 |
   | ci | CI 配置相关 | ci: 添加自动化测试流程 |

### 贡献目录

社区贡献比如新增算子/算法、扩展功能等统一提交到`experimental/`目录下，遵循以下策略。

- 原则上**尽量不改** `src/` 下的任何文件，避免污染主干稳定代码；
- 若确实需要修改 `src/`，必须在 PR 描述中显式说明原因与影响范围，并经 Committer 评审；
- PR 的代码差异应集中在 `experimental/` 目录内；
- 提供运行期开关，方便快速回退，详细规则请参阅 [experimental/README.md](./experimental/README.md)。

## 提交前自检清单

提交 PR 前，请逐项确认以下内容，本地通过自检可避免绝大部分 CI 失败。

### 代码格式

- 安装并运行 pre-commit（较新系统受 PEP 668 保护须先建虚拟环境）：
  ```bash
  python3 -m venv ~/.venv
  source ~/.venv/bin/activate
  pip3 install pre-commit
  pre-commit run
  ```
  详见 [pre-commit 工具使用指导](./docs/zh/build/pre-commit-guide.md)；
- 所有新增文件须包含完整的CANN OSL版权头，年份和格式参考仓库根目录 [OAT.xml](./OAT.xml) 及现有源文件。版权头必须包含完整的许可证说明，不能只保留 Copyright 行：
  - `.cc`/`.cpp`/`.h`（`.cc` 与 `.cpp` 使用相同版权头）：

    ```cpp
    /**
     * Copyright (c) <year> Huawei Technologies Co., Ltd.
     * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
     * CANN Open Software License Agreement Version 2.0 (the "License").
     * Please refer to the License for details. You may not use this file except in compliance with the License.
     * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
     * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
     * See LICENSE in the root of the software repository for the full text of the License.
     */
    ```

  - `.sh`：

    ```bash
    #!/bin/bash
    # -----------------------------------------------------------------------------------------------------------
    # Copyright (c) <year> Huawei Technologies Co., Ltd.
    # This program is free software, you can redistribute it and/or modify it under the terms and conditions of
    # CANN Open Software License Agreement Version 2.0 (the "License").
    # Please refer to the License for details. You may not use this file except in compliance with the License.
    # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
    # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
    # See LICENSE in the root of the software repository for the full text of the License.
    # -----------------------------------------------------------------------------------------------------------
    ```

  - `.py`：

    ```python
    #!/usr/bin/env python3
    # -*- coding: UTF-8 -*-
    # -----------------------------------------------------------------------------------------------------------
    # Copyright (c) <year> Huawei Technologies Co., Ltd.
    # This program is free software, you can redistribute it and/or modify it under the terms and conditions of
    # CANN Open Software License Agreement Version 2.0 (the "License").
    # Please refer to the License for details. You may not use this file except in compliance with the License.
    # THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
    # INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
    # See LICENSE in the root of the software repository for the full text of the License.
    # -----------------------------------------------------------------------------------------------------------
    ```

- Shell 脚本应根据错误处理需求使用 `set -e`；如需允许命令失败或无匹配结果时继续执行，应显式处理返回值并在脚本中说明例外原因；
- `cd` 命令应检查返回值：`cd path || { echo "error"; exit 1; }`。

### 提交规范

- 基于最新 master 分支：`git fetch upstream master && git rebase upstream/master`；
- 无效 commit 的 squash 合并与 commit message 格式要求见「PR规范」第 5 条，此处不再重复。

### CI 门禁说明

提交 PR 后，需要在PR评论区发送 `/compile`（也支持 `compile`）触发 CI 流水线；PR 更新后如需重新执行流水线，请再次发送该评论。流水线主要检查项及本地验证方式：

| CI 检查项 | 作用 | 本地验证 / 失败定位 |
| --- | --- | --- |
| Compile（X86/ARM） | 全量编译 | `bash build.sh --pkg` |
| codecheck | 代码静态检查（codestyle 规则） | 打开 cann-robot 评论中的检查详情链接，按告警规则与行号修复 |
| staticcheck | 文档静态检查（markdownlint 等） | 按任务日志中的文件与规则提示修复 |
| UT / ST | 单元测试 / 系统测试 | `bash build.sh -u` / `bash build.sh -s` |
| API_Check | 对外 API 兼容性检查 | 保持 `include/` 对外头文件向后兼容 |
| precommit | pre-commit hooks（clang-format、OAT 开源合规） | `pre-commit run` |
| PreSmoke | 冒烟验证 | 随 CI 执行，本地可通过 `bash build.sh --pkg` 完整走通编译链 |

## 贡献流程

贡献可以分为两类：

- 简单问题处理：Bug修复、简单代码修改、文档修改等；
- 新功能或新特性：增加新功能、新算子或算法、新接口，或者支持新业务场景的贡献。

**整体流程**

```mermaid
flowchart TD
    A1[开始贡献] --> A2{类型?}
    A2 -->|简单问题| A3[查询Issue列表]
    A2 -->|新功能/特性| A4[提交Requirement类型Issue]

    A3 --> A5{已有Issue?}
    A5 -->|有| A6[认领该Issue]
    A5 -->|无| A7[创建Issue并认领]
    A7 --> A6
    A6 --> A19

    A4 --> A10{SIG组决策}
    A10 -->|拒绝| A11[关闭Issue]
    A10 -->|接纳| A12[添加accepted标签]
    A12 --> A13[设计系统方案]
    A13 --> A14[编写/修改RFC]
    A14 --> A15[提交RFC文档PR]
    A15 --> A16{Maintainer评审}
    A16 -->|提出意见| A14
    A16 -->|通过| A17[合入RFC]
    A17 --> A19[修改/实现代码，提交PR]

    A19 --> A20{Committer检视}
    A20 -->|检视意见| A21[修改]
    A21 --> A20
    A20 -->|通过| A24[合入PR]
```

### 简单问题处理

1. 查询并认领Issue

   - 先在Issue列表中查询该问题是否有对应的Issue；
   - **如有对应Issue**：直接认领该Issue；
   - **如无对应Issue**：创建新的Issue并认领。

2. 修改代码并提交PR

   - 需要满足编码规范与PR规范；
   - 确保包含触发Bug的回归测试。

3. 代码评审与合入

   - 负责对应模块或组件的Committer检视代码并反馈检视意见，请根据意见修改；没有问题后，由Committer添加`/lgtm`和`/approve`标签并合入。

### 增加新功能或新特性

1. 提交Requirement类型Issue

   - 在代码仓提交Requirement类型的Issue；
   - 详细描述：使用场景、业务价值、大致技术方案；
   - 在社区发起讨论，SIG组决策是否接纳该需求；如果接纳，添加`accepted`标签。

2. 提交取号 PR

   - 需求被接纳后，在 [RFC 编号登记表](./docs/zh/rfcs/INDEX.md) 中按"最小未使用编号"规则追加一行登记占位（状态=reserved）；
   - 提交**取号 PR**（仅含 INDEX.md 的一行更新），取号 PR 合入表示该编号可使用。

3. 系统方案设计

   - 在 `docs/zh/rfcs` 目录下创建 markdown 格式的 RFC 文档（文件名以登记的编号开头），并按 [RFC 模板](./docs/zh/rfcs/0000-template.md) 撰写系统方案；
   - 提交**RFC 文档 PR**。

4. 系统方案评审

   - 详细设计方案通过 RFC 文档 PR 进行评审；
   - 过程中请针对评审意见进行方案修改；

5. RFC合入

   - 所有Maintainer对方案均无异议后，由Committer添加`/lgtm`和`/approve`标签合入；
   - 合入的RFC方案作为后续代码实施的合约，代码实现需要遵循RFC方案；
   - RFC 文档 PR 合入后，需同步将 [RFC 编号登记表](./docs/zh/rfcs/INDEX.md) 中对应行状态从 `reserved` 改为 `accepted`。

6. 软件实现

   - 按照RFC方案实现代码，并提交PR；
   - 必须包含对应的测试代码（包含单元测试与系统测试）。

7. 代码评审与合入

   - 负责对应模块或组件的Committer检视代码并反馈检视意见，请根据意见修改；没有问题后，由Committer添加`/lgtm`和`/approve`标签并合入。

---

## 合入标签说明

- `/lgtm`（Looks Good To Me）和 `/approve` 均由 Committer 添加：`/lgtm` 表示代码检视通过，`/approve` 表示批准合入。

完整机器人命令参见[社区评论命令指南](https://gitcode.com/cann/infrastructure/blob/main/docs/robot/robot%E4%BD%BF%E7%94%A8%E6%8C%87%E5%8D%97.md)。

## 争议处理

存在争议的Issue、PR或RFC可以在[SIG工作会议](https://etherpad-cann.meeting.osinfra.cn/p/sig-hccl)上申报议题，由SIG组决策。

*本文档由社区维护，如有变更建议，请在Issue中提出。*

# 检视规范索引

检视规范按八类组织，检视时按需加载对应文档（非流程；只读/代码事实/工具验证/反证检验等检视纪律、移动代码与存量代码口径、CRITICAL~LOW 意见分级见 [`SKILL.md`](../SKILL.md)）。仓内编码/架构规范演进时以根 `AGENTS.md` 与其链接的权威文档为准，本文档体系与之保持同步。

| 文档 | 覆盖 | 何时加载 |
|------|------|---------|
| [`coding-and-security.md`](./coding-and-security.md) | 判定原则、命名（语义判定）、格式/规模/清晰度（工具优先）、C++11/14/17 特性使用、注释与死代码治理、测试专用生产代码、内存/资源/并发/错误处理红线、全局/静态状态与单例、鉴权 token 扫描、指针与参数校验、数值计算安全（除零/整数溢出）、命令注入与路径穿越防护、拒绝服务防护、环境变量校验 | 所有代码 PR 必读 |
| [`async-and-lifecycle.md`](./async-and-lifecycle.md) | 异步任务与回调、资源所有权、Host/Device 内存、多通信域与多设备隔离、Stream/Event/Notify、插件动态加载卸载 | PR 触碰异步/回调/设备资源/插件/通信域代码时 |
| [`external-api.md`](./external-api.md) | 对外头文件（include/）C 接口、ABI、命名一致性、兼容性、模块变更 | PR 触碰 include/ 或新增类/文件/目录时 |
| [`architecture.md`](./architecture.md) | 分层依赖、控制面/数据面分离、仓间解耦、新算子落标准结构、高风险区 | PR 触碰 src/ 时 |
| [`markdown-writing.md`](./markdown-writing.md) | Markdown 写作规范：文件命名、标题、图片、代码块、列表、表格、标点、目录结构、通顺/敏感词/术语 | PR diff 含 `.md` 文件变更时 |
| [`markdown-api-accuracy.md`](./markdown-api-accuracy.md) | 接口文档准确性：原型与头文件一致性、参数解释、代码样例 | PR 触碰 `docs/zh/api_ref/` 或文档涉及 `include/` 对外接口原型时 |
| [`pr-completeness.md`](./pr-completeness.md) | PR/Issue/实现三者吻合度、测试完备性、文档同步 | 所有 PR |
| [`gitcode-api.md`](./gitcode-api.md) | GitCode API 端点、认证、position 语义（检视工具链本身） | 提交检视意见时 |

# 04 · 内置工具与 MCP

[模块索引](../README.md) · 拟放在 `tools/` · 对照 Pi 的 `packages/coding-agent/src/core/tools/`

两套预设使用同一个工具接口。Research 负责检索和核对证据，Coding 保留 Pi 的文件和命令工具。每个会话只暴露预设允许的集合。MCP 客户端在此接入外部工具，对外导出 Agent 见 [08](08-interfaces.md)。

## 工具定义与执行

```text
AgentTool = name + description + parameters + prompt_snippet + prompt_guidelines
execute(call_id, arguments, cancellation, on_update) → ToolResult
ToolResult = call_id + content + is_error + metadata
```

保留模型可见的英文说明、参数名和错误提示。Python 内部字段可用蛇形命名，发给模型的 Schema 保持参考拼写。元数据承载来源、截断状态、耗时和完整输出位置，只有模型需要的信息才进入上下文。执行前校验参数、权限和预算。取消或超时需终止实际工作并回收句柄。

## Research 工具

| 工具 | 行为 |
|---|---|
| `web_search(query, limit)` | 返回排序后的标题、来源标识、摘要。评测时使用固定索引，演示时可选择在线搜索 |
| `web_fetch(source, offset, limit)` | 按 URL 或文档 ID 取正文，保留来源、段落位置与下一页指针，允许模型引用证据 |

固定语料和在线搜索共用接口，运行记录注明检索后端、索引版本和参数。固定语料模式只接受本地文档 ID，遇到缺失文档返回明确错误。在线模式限制响应大小、超时和可访问目标。网页内容一律作为资料处理，不能改变工具权限。Research 默认不开放 Shell 或写文件。

## Coding 工具

| 工具 | 首版应观察到的行为 |
|---|---|
| `read` | 文本从 1 开始按行分页，支持 `offset/limit`。从开头保留内容，截断时提示下一次读取位置 |
| `bash` | 在会话工作目录执行，合并输出并保留尾部。超长输出存临时文件，返回位置或保存失败原因 |
| `edit` | 接收 `path` 与 `edits[{oldText,newText}]`，同批替换基于原文件。匹配不唯一或区间重叠时整批失败 |
| `write` | 创建或覆盖文件，按需创建父目录。与 `edit` 共用按路径串行的写队列 |
| `grep / find / ls` | 按预设启用，限制结果数并报告截断，避免默认重复声明相似工具 |

对照 Pi 快照，`read` 与 `bash` 的文本截断初值为 2,000 行或 50 KiB，任一先到即截断。默认 Coding 四件套为 `read / bash / edit / write`。图像读取按模型支持情况另测。启用 Shell 需使用受信或隔离的工作区，文件工具的路径校验无法约束任意 Shell 命令。

## MCP 客户端池

Daemon 按服务器配置、身份和工作区隔离连接。仅无会话私有状态且隔离范围相同的连接可复用。首次连接发现工具，按白名单过滤并处理名称冲突，再生成会话快照。外部工具走相同的参数验证、输出限制、取消和事件链路。

断线可重建连接，已发出且结果未知的写操作不自动重放。重新发现的 Schema 若改变，发出 `prefix_invalidated`，暂停不兼容的工具并提示新建会话，禁止在运行中静默替换声明。

## 验收

用同一临时目录对照 Pi 的分页边界、多处编辑、歧义匹配、输出截断和退出码。用固定检索桩检查引用可追溯。用两个权限不同的会话共用 MCP 服务，验证白名单隔离、取消不影响其他会话、重连后 Schema 漂移可见。

# 02 · Agent Core

[模块索引](../README.md) · [AI Layer](01-llm.md) · [会话运行时](05-runtime.md)

媒体写稿助手与 KVAwareAgent 共用一个可独立安装的 Python 内核。按 Pi 的 `agent.ts`、`agent-loop.ts` 和 `types.ts` 重写循环、事件和交互语义。最小用法只需模型配置和一组工具，无需启动 KVAwareAgent Daemon。

## 抽取边界

| 归属 | 职责 |
|---|---|
| Core · [`ai/`](01-llm.md) | 模型目录、Provider 工厂、协议适配器和确定性序列化。循环仅依赖 Chat 的 `Context`、`Usage` 与 `StreamEvent`，其他能力由工具或应用独立调用。供应商 SDK 只在适配器内使用 |
| Core · `agent/` | `AgentTool`、`AgentLoopConfig`、`agent_loop`、`AgentEvent` 和持有内存状态的 `Agent`。循环主体目标不超过 250 行 |
| 应用层 | 领域工具、Prompt、Skills、压缩策略、会话存储、路由、服务接口、前端、观测和评测。应用依赖 Core，Core 不反向导入应用 |
| 可选扩展 | [MCP 客户端池与工具包装](04-tools.md) 首版留在 KVAwareAgent。两个应用都需要时再抽取，基础安装不依赖 MCP |

应用负责选择系统文本和工具。Core 序列化时将系统消息放在首位，工具按名称排序，递归排序 Schema 对象键，保留数组语义，不向静态内容注入时间戳或随机 ID。KVAwareAgent 按同一序列化结果计算前缀摘要，Core 无需维护缓存状态。

## 四个注入点

| 接口 | Core 默认行为 | 应用可替换的部分 |
|---|---|---|
| `AgentLoopConfig.stream_fn(context, options)` | 默认直连配置的 OpenAI 兼容 Provider，返回 `AsyncIterator[StreamEvent]`。取消信号随 `options` 传入 | KVAwareAgent 注入 `RoutedStreamFn`，在应用侧绑定会话、申请租约并在流关闭时结算。队列、节点选择和重试对循环透明 |
| `AgentTool` | 必需字段为 `name / description / parameters`，异步 `execute` 接收调用 ID、参数、取消信号和进度回调，返回 `ToolResult` | 两个应用分别包装已有工具。[工具文档](04-tools.md)中的 `prompt_snippet` 和 `prompt_guidelines` 是可选的 Pi 风格元数据 |
| `AgentLoopConfig.transform_context` | 默认原样返回消息，随后由 `convert_to_llm` 转成模型消息 | KVAwareAgent 可注入 [Compact](03-context.md)，仅变换历史，保留静态前缀。检查点与缓存估计更新由应用负责 |
| `before_tool_call / after_tool_call` | 默认无操作，分别在参数校验通过后、实际执行结束后调用 | 应用可在执行前检查权限，在执行后审计结果或错误。拒绝时不调用工具，返回带原调用 ID 的错误结果 |

**独立应用示例**。媒体写稿助手将检索、重排、核验和写稿能力包装为 `AgentTool`，用 `agent_loop` 替换原编排层，默认直连模型。由应用订阅事件，展示从规划、检索、核验到成稿的过程。

**KVAwareAgent** 通过 [SessionManager](05-runtime.md) 组装同一个 `Agent`，注入 Research 或 Coding 工具及路由流函数。应用根据工具批次事件维护 `TOOL_WAIT`，把会话状态传给[准入调度器](06-admission.md)。两个应用均消费同一套事件，无需复制循环。

## 执行单位

一次 `prompt` 启动一个 `run`。每个 `turn` 包含一次逻辑模型调用及其返回的整批工具执行。KVAwareAgent 在应用层用 `session` 关联多次运行，将模型重试记为同一轮的新 `attempt`，压缩摘要另记为辅助调用。

| 接口 | 行为 |
|---|---|
| `prompt(message)` | 空闲时启动运行。已有运行时返回忙，由调用方选择插话或追加 |
| `steer(message)` | 在下一次推理前的安全边界插入，等待本批工具结果配齐。准备上下文期间收到的消息也要检查 |
| `follow_up(message)` | 内层循环自然结束后再消费，与当前运行共享预算 |
| `abort()` | 向流函数和工具传播取消信号，返回已完成部分和终止原因。若仍在排队，由注入的流函数撤销申请 |
| `subscribe(listener)` | 订阅运行、轮次、消息及工具事件。订阅者不拥有执行状态 |
| `state` | 查看当前消息、轮次、待处理输入及运行状态。跨运行的持久化和恢复由消费方管理 |

## 一轮的顺序

1. 合并已排队的输入，依次执行 `transform_context` 和 `convert_to_llm`，构造 `Context`，调用 `stream_fn`。
2. 依序发出消息增量并组装完整助手消息。工具执行前关闭本轮推理流。若响应被输出长度截断，整批工具调用都返回截断错误，即使其中一个参数恰好能解析。
3. 校验工具名称和参数，调用执行前钩子。无效调用生成带原调用 ID 的错误结果，允许模型纠正。Core 按 `tool_execution` 选择并行或串行，工具实现负责保护共享资源，例如串行修改同一文件。完成通知可以乱序，结果按原请求顺序追加。
4. 每个实际执行的工具结束时调用结束钩子。整批结果收齐后提交本轮消息并产生 `turn_end`。有工具结果或插话时继续，否则检查后续请求。达到步数或时间上限时终止并记录原因。

### 事件示例

```text
agent_start
  turn_start → message_start → message_update* → message_end
  tool_execution_start → tool_execution_update* → tool_execution_end
  turn_end
  turn_start → message_start → message_update* → message_end → turn_end
agent_end
```

Provider 的网络错误、429 和 5xx 通过 `StreamEvent.Error` 返回，携带状态码、可重试标记和已有部分消息。若错误最终到达循环，保留部分输出并以失败结束，禁止执行未完成的工具调用。用户取消时保留已生成部分，标记 `stop_reason="aborted"`。工具错误可以回填给模型继续处理。每次运行只产生一次 `agent_end`。

## 验收

给两套实现输入相同的脚本化模型响应和工具桩，比较消息顺序、停止原因和工具调用次数。重点覆盖双工具乱序完成、工具期间插话、自然结束后追加、截断响应、取消后不再推理。Python 类名和内部协程拆分可以不同。

再用同一份 Core 跑两组装配测试。媒体侧在没有 KVAwareAgent、数据库和 MCP 的环境中，用检索与核验桩跑到成稿。KVAwareAgent 侧替换流函数，验证正常、失败和取消时均释放租约，等待工具时不占推理槽。两组都验证权限拒绝后工具执行次数为零。

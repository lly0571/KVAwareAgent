# `agent_core.agent` · 最小 Agent Core

[模块设计](../../../docs/modules/02-agent-core.md) · [AI Layer](../ai/README.md) · [循环验收](../../../tests/agent/test_loop.py)

`agent_loop` 用一个有轮次上限的顺序循环驱动多轮对话：消费 Chat 流、转发正文与推理增量，在完整响应到达后校验并执行工具。工具返回文本或有序文本/图片块（`InputContent`）；声明 `concurrency_safe` 的连续调用组成安全组，组内按 `max_tool_concurrency` 限制并发；独占调用单独成组，等待前组结束并阻止后组提前启动。然后按原调用顺序把助手请求和工具结果写入下一轮输入。它只依赖 AI Layer 的 Chat 接口，不导入应用、路由、数据库或界面模块。

## 代码结构

| 文件 | 负责的逻辑 |
|---|---|
| [`types.py`](types.py) | `AgentPhase`、`ContinueReason`、`RunStopReason`、`AgentTool`、`AgentLoopResult`、`TurnCommit`、`TurnCommitFn` 与 `StreamFn` |
| [`events.py`](events.py) | 只用于观察的通知：阶段变化、正文与推理增量、工具开始/结束和运行结束 |
| [`loop.py`](loop.py) | 公开入口 `agent_loop`，内部提取流消费 `_consume_stream`、安全分组 `_group_tool_calls` 与工具批次执行 `_execute_tool_calls`；接入 `transform_context`、一次零输出超窗恢复、`tool_definitions` 固定声明/执行分离与 `commit_turn` 完整轮次提交 |
| [`context/`](context/) | `ContextBudget`、`TokenEstimator`、Compact 与检查点、`ContextManager` 和 `PreparedContext` 策略接口；不依赖应用、数据库或 UI |
| [`__init__.py`](__init__.py) | 公共类型与入口导出 |

## 使用方式

调用方传入包含本轮用户输入的完整历史，循环在自己的副本上运行，原列表不会被修改。结果只包含本次新增的完整消息，续轮时追加 `result.new_messages` 即可。可选 `tool_definitions` 固定模型看到的工具声明，`tools` 只提供可执行函数；可选 `commit_turn` 在每个完整 Turn 边界等待应用提交隔离副本，失败立即停止，默认仍只保存在内存。`ContextManager` 同时支持可选 `commit_checkpoint` 与公开 `restore_checkpoint`，先持久化压缩检查点再替换内存状态。

```python
"""Run one scripted tool turn with the offline Faux provider."""

import asyncio

from agent_core.agent import AgentTool, agent_loop
from agent_core.ai import (
    AIClient,
    ModelCatalog,
    ModelRef,
    ToolDefinition,
    UserMessage,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider


async def lookup(arguments: dict[str, object]) -> str:
    """Return the scripted room number for the requested key."""
    return "B-17" if arguments["key"] == "room" else "unknown"


async def main() -> None:
    """Ask a model that first calls a tool and then answers."""
    catalog = ModelCatalog.from_yaml("examples/models.yaml")
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "lookup",
                            "arguments": {"key": "room"},
                        }
                    ]
                ),
                FauxChatScript(text="房间号是 B-17。"),
            ]
        }
    )
    tool = AgentTool(
        definition=ToolDefinition(
            name="lookup",
            description="Look up a key in the fixture.",
            parameters={
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
        ),
        execute=lookup,
    )
    async with AIClient(catalog, providers={"faux": provider}) as client:
        result = await agent_loop(
            [UserMessage("会议室是哪间？")],
            stream_fn=client.bind(ModelRef("faux", "chat")),
            tools=[tool],
        )
        assert result.final_message is not None
        print(result.final_message.content)


if __name__ == "__main__":
    asyncio.run(main())
```

`on_event` 可选，按顺序接收通知。循环直接调用同步回调或等待异步回调，不建立队列。`TextDelta`、`ThinkingStart`、`ThinkingDelta` 和 `ThinkingEnd` 都携带从 1 计的轮次，按流中到达顺序转发；推理首段在流结束前即可收到，终止消息中的 `thinking` 不会再次播放。推理事件只是观察接口，不改变模型的 reasoning 配置、请求或历史回填。`ToolStart` 和 `ToolEnd` 各自携带独立快照，包括截断回填时的事件。日志脱敏或界面格式化不会改变实际执行参数和历史。回调抛出的普通异常会被隔离，任务取消仍会传播。断流或取消时保留已经转发的片段和错误携带的部分消息，但不补造 `ThinkingEnd`；每次运行仍只发一次 `RunEnd`。

每轮传给 `stream_fn` 的消息和工具 Schema 与运行时历史和校验器隔离。工具执行函数也收到独立的参数副本，可以原地处理嵌套数组和对象。

## 一次运行的规则

| 输入或故障 | 循环行为 |
|---|---|
| `stop` 且无工具调用 | 提交一次完整回答，返回 `RunStopReason.COMPLETED` |
| `tool_calls` 且整批 ID 非空唯一 | 关闭推理流后按请求顺序执行：连续 `concurrency_safe` 调用组成安全组，组内并发受 `max_tool_concurrency` 限制；独占调用单独执行并分隔安全组。助手请求和全部结果作为一组按原顺序提交 |
| 未知工具、`parse_error`、Schema 不符、运行时无法解析 `$ref`、执行异常或工具返回非法内容 | 按原 ID 回填 `is_error=True`，同批其他调用继续；非法输出不会被 `str()` 字符串化 |
| `length` 且含工具 | 整批零执行；能配对时逐项回填截断错误，模型可在剩余轮次内纠正 |
| 纯文本 `length`、`content_filter` 或协议错误 | 以 `RunStopReason.ERROR` 结束，未完成助手消息不写入可回放历史 |
| 断流或畸形响应 | 保留原始 `AIError` 及其 `partial_message`，工具执行次数为零 |
| 外部取消或并行子任务单独取消 | 关闭活动流，停止派发，取消并等待已启动的工具子任务。清理后继续传播 `CancelledError`，未完成批次不进入历史 |
| 轮次预算耗尽且仍需续轮 | 提交已完成工具批次后返回 `RunStopReason.MAX_TURNS`，不追加总结请求 |

`agent_loop` 的 `tool_timeout_s` 和 CLI 的 `--tool-timeout SECONDS` 默认 300 秒，接受有限正数。持久化会话沿用创建时的值。每次调用通过校验、获得执行机会后才开始计时。Bash 可通过参数 `timeout` 缩短或延长本次时限。MCP 和检索服务自身的网络超时仍然有效。

超时按原调用 ID 回填 `is_error=True`，保留同批其他结果。用户取消时整批未提交结果丢弃。超时通过异步取消执行，Bash 会清理进程组。阻塞线程或远端已开始的操作可能继续执行。

工具执行前推理流已经关闭，因此工具等待期间不占用主请求租约。默认最多 15 轮；`max_turns` 计逻辑模型调用次数，AI Layer 内部重试仍属于同一轮。`max_tool_concurrency` 默认 4，只限制单个安全组内的并发数；未声明 `concurrency_safe` 的工具（默认 `False`）始终独占执行，行为与串行路径一致。

## 上下文管理

`agent_loop(..., transform_context=context_manager.prepare)` 在每次 `PREPARING_CONTEXT` 传入隔离的 `Context` 快照、逻辑轮次 `turn` 和 `continue_reason`，等待返回 `PreparedContext`。循环保留自己的系统文本和工具定义快照，重新执行 `validate_history()` 后再发送；策略不能修改原历史。未传入时保持完整历史路径。

- `ContextPrepared` 每轮发出，包含轮次、原因、上下文版本、前缀摘要、估算输入和输出预留；`ContextCompacted` 只在提交新检查点时发出，包含压缩前后估算量、保留前缀估计、摘要耗时与用量，不含摘要正文。
- `ContextManager` 首次按字节估算；匹配当前投影的最近 `usage.input_tokens` 会成为锚点，下一轮只加新增消息，推理回放遵循 Profile 的 `replay_thinking`。摘要、前缀、模型模板或历史改写会使旧锚点/检查点失效。
- 图文历史中的图片按尺寸策略估算一次；仅 `openai-completions` 批末附件方式另计工具结果占位、来源标注和合成消息。实际用量已含图片时，锚点增量不会重复计入图片成本；无法确认投影一致时回退到完整估算。
- [压缩切点与滚动摘要](../../../docs/modules/03-context.md)按完整单元从后往前累计，主请求放得下时保留跨过近期目标的整个单元。通常只调用一次摘要模型，放不下时按时间顺序分段更新。每段保留完整工具批次，全部成功后一次提交，事件汇总各段用量和总耗时。
- 含图片的摘要请求直接发送有序文本/图片块，图片前保留角色、工具名、状态和位置标签；当前用户图片若会在最终投影原样保留，摘要只含其文本和位置说明。每段仍受 8 张图片、base64 总量和 token 预算约束，单个完整单元放不下时明确失败，不拆单元或丢图。
- 超窗时预检主动 Compact。服务明确返回 `ContextOverflowError` 且当前 Turn 尚未输出任何有效正文、推理或工具调用增量时，以 `CONTEXT_RECOVERY` 回到同一逻辑轮次准备阶段，强制再次压缩；每个 Turn 至多恢复一次。已有有效输出、第二次超窗、摘要失败、无压缩收益或仍超预算都返回明确错误。摘要与恢复不增加 `max_turns`，首次请求前的准备失败不增加已执行轮数。
- `--show-context` 只输出前缀摘要和估算数字；默认仅在压缩时输出一行简要提示，stdout 始终只有回答正文。

示例：

```python
manager = ContextManager(
    budget=ContextBudget.create(context_window=32_768),
    stream_fn=client.bind(ref),
    summarize_template=load_template("summarize.md"),
    update_summary_template=load_template("update_summary.md"),
    namespace=snapshot.namespace,
    prefix_hash=snapshot.prefix_hash,
)
result = await agent_loop(
    messages,
    stream_fn=client.bind(ref),
    tools=tools,
    system=snapshot.system_text,
    transform_context=manager.prepare,
)
```

## 关键取舍

- **安全分组与独占隔离**：`AgentTool.concurrency_safe` 默认 `False`，未声明即独占。连续安全调用按原顺序分组，组内用信号量限制并发，`ToolStart`/`ToolEnd` 随实际开始和结束发出，允许乱序完成；结果按原索引回填，单项失败不丢失其他结果。独占调用等待前组结束并阻止后组提前启动。权限钩子留给后续步骤。
- **完整 Turn 提交**：只有终止消息完整且可配对时才把助手请求与整批工具结果写入新增历史。失败、过滤或取消时的部分输出只通过结果或错误对象供展示。
- **结果与异常分工**：模型流、协议和不可用输出以 `RunStopReason.ERROR` 连同 `error` 返回；外部任务取消不属于普通错误，清理后必须继续抛出 `CancelledError`。
- **观察者不参与控制**：阶段、继续原因和结束原因由循环显式记录，通知不反向驱动执行，也不因观察者失败而中断运行。

## 验证

```bash
uv run pytest -q tests/agent/test_loop.py tests/agent/test_parallel.py
uv run pytest -q tests/agent/test_context.py tests/agent/test_context_cli.py
uv run pytest -q tests/agent/test_prompts.py
```

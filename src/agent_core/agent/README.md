# `agent_core.agent` · 最小 Agent Core

[模块设计](../../../docs/modules/02-agent-core.md) · [AI Layer](../ai/README.md) · [循环验收](../../../tests/agent/test_loop.py)

`agent_loop` 用一个有轮次上限的顺序循环驱动多轮对话：消费 Chat 流、转发正文与推理增量，在完整响应到达后校验并执行工具。声明 `concurrency_safe` 的连续调用组成安全组，组内按 `max_tool_concurrency` 限制并发；独占调用单独成组，等待前组结束并阻止后组提前启动。然后按原调用顺序把助手请求和工具结果写入下一轮输入。它只依赖 AI Layer 的 Chat 接口，不导入应用、路由、数据库或界面模块。

## 代码结构

| 文件 | 负责的逻辑 |
|---|---|
| [`types.py`](types.py) | `AgentPhase`、`ContinueReason`、`RunStopReason`、`AgentTool`、`AgentLoopResult` 与 `StreamFn` |
| [`events.py`](events.py) | 只用于观察的通知：阶段变化、正文与推理增量、工具开始/结束和运行结束 |
| [`loop.py`](loop.py) | 公开入口 `agent_loop`，内部提取流消费 `_consume_stream`、安全分组 `_group_tool_calls` 与工具批次执行 `_execute_tool_calls` |
| [`__init__.py`](__init__.py) | 公共类型与入口导出 |

## 使用方式

调用方传入包含本轮用户输入的完整历史，循环在自己的副本上运行，原列表不会被修改。结果只包含本次新增的完整消息，续轮时追加 `result.new_messages` 即可。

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
| 未知工具、`parse_error`、Schema 不符、运行时无法解析 `$ref` 或执行异常 | 按原 ID 回填 `is_error=True`，同批其他调用继续 |
| `length` 且含工具 | 整批零执行；能配对时逐项回填截断错误，模型可在剩余轮次内纠正 |
| 纯文本 `length`、`content_filter` 或协议错误 | 以 `RunStopReason.ERROR` 结束，未完成助手消息不写入可回放历史 |
| 断流或畸形响应 | 保留原始 `AIError` 及其 `partial_message`，工具执行次数为零 |
| 外部取消或并行子任务单独取消 | 关闭活动流，停止派发，取消并等待已启动的工具子任务。清理后继续传播 `CancelledError`，未完成批次不进入历史 |
| 轮次预算耗尽且仍需续轮 | 提交已完成工具批次后返回 `RunStopReason.MAX_TURNS`，不追加总结请求 |

工具执行前推理流已经关闭，因此工具等待期间不占用主请求租约。默认最多 15 轮；`max_turns` 计逻辑模型调用次数，AI Layer 内部重试仍属于同一轮。`max_tool_concurrency` 默认 4，只限制单个安全组内的并发数；未声明 `concurrency_safe` 的工具（默认 `False`）始终独占执行，行为与串行路径一致。

## 关键取舍

- **安全分组与独占隔离**：`AgentTool.concurrency_safe` 默认 `False`，未声明即独占。连续安全调用按原顺序分组，组内用信号量限制并发，`ToolStart`/`ToolEnd` 随实际开始和结束发出，允许乱序完成；结果按原索引回填，单项失败不丢失其他结果。独占调用等待前组结束并阻止后组提前启动。工具超时和权限钩子留给后续步骤。
- **完整 Turn 提交**：只有终止消息完整且可配对时才把助手请求与整批工具结果写入新增历史。失败、过滤或取消时的部分输出只通过结果或错误对象供展示。
- **结果与异常分工**：模型流、协议和不可用输出以 `RunStopReason.ERROR` 连同 `error` 返回；外部任务取消不属于普通错误，清理后必须继续抛出 `CancelledError`。
- **观察者不参与控制**：阶段、继续原因和结束原因由循环显式记录，通知不反向驱动执行，也不因观察者失败而中断运行。

## 验证

```bash
uv run pytest -q tests/agent/test_loop.py tests/agent/test_parallel.py
```

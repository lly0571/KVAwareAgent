# `agent_core.ai` · AI Layer

[模块设计](../../../docs/modules/01-llm.md) · [模型目录示例](../../../examples/models.yaml) · [Phase 1 验收记录](../../../docs/acceptance/phase1-ai-layer.md)

`AIClient` 提供 Chat、Embedding、Rerank 和 Decision 四类异步调用。应用指定模型配置，AI Layer 负责把请求发给对应服务，将响应转换为 Python 消息、事件或类型化结果。Chat 消息支持有序文本/图片块；Agent Core 只需接收一个绑定好的 Chat 流函数。节点选择、工具执行和会话存储由上层处理。

## 代码结构与调用路径

以 `client.stream(ModelRef("local-chat", "thinker"), context)` 为例。沿着一次请求看，关键步骤是解析配置、取得客户端、执行协议转换。

```text
AIClient.stream(ref, context)
  ├─ ModelCatalog.require(ref, "chat")  → ModelEntry
  ├─ API_REGISTRY.get(entry.config.api) → 取得 ChatAdapter
  ├─ AIClient.provider("local-chat")    → 按 type 创建或复用 Provider
  └─ adapter.stream(provider, entry, context, options)
       ├─ 校验工具历史，解析推理档位与采样参数
       ├─ 通过 Provider 持有的异步 SDK 发送请求、解码 SSE
       └─ 拼接增量，产出 StreamEvent
```

| 阅读入口 | 负责的逻辑 |
|---|---|
| [`__init__.py`](__init__.py) · [`client.py`](client.py) | 导出公共类型。`AIClient` 校验调用能力、分派请求并管理 Provider 生命周期。`BoundModel` 固定一个 Chat 引用 |
| [`models.py`](models.py) · [`registry.py`](registry.py) | `ModelCatalog` 加载 YAML 或字典。两个注册表分别保存 Provider 工厂和 API 适配器，四种 `Protocol` 约束调用签名 |
| [`providers/`](providers/) | 解析凭证，创建和关闭 SDK 或 HTTP 客户端。[`faux.py`](providers/faux.py) 以脚本提供离线响应 |
| [`api/`](api/) | 每种协议一个适配器，负责请求构造、响应校验和错误映射。流式状态保存在 [Chat 适配器](api/openai_completions.py) 的单次尝试中 |
| [`compat/`](compat/) · [`utils/`](utils/) | 前者处理模型特有的推理字段和采样规则。后者负责工具历史、确定性序列化、扩展参数与用量合并 |
| [`transport/`](transport/) | `HttpTransport` 为 Jina 和 System One 发送 JSON 请求。`RetryExecutor` 提供各协议共用的重试判断 |
| [`types.py`](types.py) · [`events.py`](events.py) · [`errors.py`](errors.py) | 调用方可见的消息、选项、结果、流事件与错误。应用无需解析厂商 SDK 对象 |

### 为什么分开注册 Provider 和 API

Provider 的 `type` 决定如何连接服务，模型的 `api` 决定如何收发数据及提供哪种能力。例如，同一 OpenAI 兼容服务可以让 Chat 和 Embedding 共用一个 SDK 客户端，同时使用不同的请求格式和响应校验。

| Provider `type` | 模型 `api` | 适配器使用的接口 |
|---|---|---|
| `openai-compatible` | [`openai-completions`](api/openai_completions.py) · [`vllm-completions`](api/openai_completions.py) · [`openai-embeddings`](api/openai_embeddings.py) | 异步 SDK 的 Chat Completions 和 Embeddings；两个 Chat 协议共用适配器，只在工具结果图片发送方式上不同 |
| `jina` | [`jina-rerank`](api/jina_rerank.py) | `POST /rerank` |
| `typesafe` | [`typesafe-system-one`](api/typesafe_system_one.py) | `POST /systemone` |
| `faux` | `faux-chat` · `faux-embedding` · `faux-rerank` · `faux-decision` | 进程内脚本，按 `model_id` 查找 |

`ModelRef(provider_id, model_id)` 定位 `providers[provider_id].models[model_id]`。示例中的 `local-chat.thinker` 和 `local-chat.fast` 都向服务发送 `model: Qwen4-35B-A3B-NVFP4`，各自保留独立的推理和采样默认值。配置时请按上表配对，当前目录加载阶段不会排除所有不兼容的组合。
`ChatModelConfig.supports_images` 默认 `false`，与 `supports_tools` 独立，必须按部署显式开启；模型名或 `vllm-completions` 选择都不能推断视觉能力。

### 历史推理回传

默认回传同一 Provider、API 和后端模型产生的推理，沿用响应中的 `reasoning_content`、`reasoning` 或 `reasoning_text`。GPT-OSS 也会回传已结束轮次的推理，由服务端按 Harmony 协议处理。Qwen 的 `preserve_thinking` 控制服务端模板，客户端填充模板参数时默认开启。详见[模型适配与 Pi 行为对照](../../../docs/modules/01-llm.md)。

若部署不接受历史推理字段，在模型条目中设置 `replay_thinking: false`。这不会关闭新推理的生成或流式接收。自行组装上下文管理器或前缀观测器时，用 `agent_core.ai.compat.resolve_profile(config, provider_id=ref.provider_id)` 取得与实际请求一致的 Profile。缺少来源记录的旧消息按同源处理，跨服务复用这类历史时应先移除推理。

### 选择推理档位

[本地示例](../../../examples/models.yaml) 使用 [`qwen4-reasoning-effort`](compat/qwen.py)。CLI 默认选用 `fast`（`off`），`--model thinker` 默认使用 `high`。两者均支持 `off / low / high / xhigh`，可通过 `RequestOptions(reasoning="low")` 单次切换。Qwen4 接收 `chat_template_kwargs.reasoning_effort`，关闭时发送 `"off"`。模型在高档位也可能直接回答，`--show-thinking` 仅展示服务实际返回的推理文本。

若部署接受 Chat Completions 的 `reasoning_effort`，可在该模型下使用 [`openai-reasoning-effort`](compat/openai.py)。只列出部署支持的档位，例如以下三档。

```yaml
profile: openai-reasoning-effort
reasoning:
  supported: ["low", "medium", "high"]
  default: "medium"
```

此例默认发送 `reasoning_effort="medium"`。传入 `RequestOptions(reasoning="high")` 仅影响当次调用。请移除 `extra_body` 中固定的 `reasoning_effort`，避免与单次覆盖冲突。完整档位与关闭推理的方式见[协议映射](../../../docs/modules/01-llm.md#3-reasoning-与开源模型适配)。

DeepSeek 官方 API 使用 [`deepseek-reasoning-effort`](compat/deepseek.py)，档位为 `off / low / high / max`；`off` 发送顶层 `reasoning_effort="none"`，其余原样发送。示例 `deepseek/flash` 默认 `high`，`max_output_tokens` 按官方最大值设为 384K。该 Profile 从 `reasoning_content` 提取思考文本，并在历史 assistant 消息中回传 `reasoning_content`，以满足带 `tools` 的 DeepSeek 请求；它还会拒绝不支持的 `top_k` 与互相矛盾的 `thinking` 开关。详见 [DeepSeek 思考模式文档](https://api-docs.deepseek.com/guides/thinking_mode/)。

## 公开 API

从 `agent_core.ai` 导入公共接口。用 `AIClient.from_yaml(path)` 或 `AIClient.from_dict(data)` 创建客户端，推荐在 `async with` 内复用。首次使用某个 Provider 时才构造实例并读取 `api_key_env` 指向的环境变量，退出时关闭已创建和注入的实例。

| 调用方式 | 返回值与用途 |
|---|---|
| `client.resolve(ref)` | `ModelEntry`，查看配置与能力。可用 `client.catalog.list_models("chat")` 过滤目录 |
| `client.stream(ref, context)` | `AsyncIterator[StreamEvent]`，直接用 `async for` 消费 |
| `await client.complete(ref, context)` | `AssistantMessage`，包含正文、思考内容、工具调用、停止原因与用量 |
| `client.stream_once(ref, context)` | 单次尝试的事件流，供上层自行控制重试或切换节点 |
| `client.bind(ref)` | 可调用的 `BoundModel`，可作为 `stream_fn(context, options)` 注入 Agent，也提供 `.complete()` |
| `await client.embed(ref, texts, purpose="query")` | `EmbeddingResult.embeddings` 按输入顺序返回。`purpose` 默认为 `"document"`，决定添加哪种指令前缀 |
| `await client.rerank(ref, query, documents, top_k=5)` | `RerankResult.results` 按分数降序排列，`item.index` 指回原文档。省略 `top_k` 保留全部 |
| `await client.decide(ref, state, questions)` | `DecisionResult.answers` 按问题 ID 索引。`ChoiceQuestion`、`BoolQuestion`、`ScoreQuestion` 分别返回选项、为真的概率和期望档位等信息 |

### 离线运行一次 Chat 流

在仓库根目录用 Python 3.12+ 执行 `uv sync --locked`。将示例保存为 `demo.py` 后运行 `uv run python demo.py`。已有事件循环时，省略脚本入口，直接 `await main()`。

```python
"""Consume a scripted chat stream without a model server."""

import asyncio

from agent_core.ai import (
    AIClient,
    AssistantMessage,
    Context,
    ModelCatalog,
    ModelRef,
    ProtocolError,
    StreamDone,
    StreamError,
    TextDelta,
    UserMessage,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider


async def show_reply(client: AIClient, ref: ModelRef) -> AssistantMessage:
    """Print text deltas and return the final assistant message."""
    stream_fn = client.bind(ref)
    context = Context(messages=[UserMessage("会议改到哪天了？")])
    async for event in stream_fn(context):
        if isinstance(event, TextDelta):
            print(event.text, end="", flush=True)
        elif isinstance(event, StreamError):
            raise event.error
        elif isinstance(event, StreamDone):
            print()
            return event.message
    raise ProtocolError("Stream ended without a terminal event")


async def main() -> None:
    """Inject a scripted response for the configured chat model."""
    catalog = ModelCatalog.from_yaml("examples/models.yaml")
    faux = FauxProvider(scripts={"chat": FauxChatScript(text="会议改到周六。")})
    async with AIClient(catalog, providers={"faux": faux}) as client:
        message = await show_reply(client, ModelRef("faux", "chat"))
        assert message.content == "会议改到周六。"


if __name__ == "__main__":
    asyncio.run(main())
```

### 调用本地模型

下面的独立脚本使用 [示例目录](../../../examples/models.yaml) 中的四个本地服务。候选文档直接给出，查询向量仅展示维度。

```python
"""Call the four local services with a small set of announcements."""

import asyncio

from agent_core.ai import (
    AIClient,
    BoolQuestion,
    Context,
    ModelRef,
    RequestOptions,
    UserMessage,
)


async def main() -> None:
    """Rank announcements, assess the best match and answer the query."""
    query = "会议改到哪天了？"
    docs = ["周五开放报名。", "主办方公告称会议改至周六。"]
    async with AIClient.from_yaml("examples/models.yaml") as client:
        encoder = ModelRef("local-embedding", "encoder")
        vectors = await client.embed(encoder, [query], purpose="query")
        print("查询向量维度", vectors.dimensions)

        ranker = ModelRef("local-rerank", "ranker")
        ranked = await client.rerank(ranker, query, docs, top_k=1)
        evidence = docs[ranked.results[0].index]
        decision = await client.decide(
            ModelRef("local-decision", "elephant"),
            state={"query": query, "evidence": evidence},
            questions={"enough": BoolQuestion("公告能否回答问题？")},
        )
        print(decision.answers["enough"])

        context = Context(messages=[UserMessage(f"根据公告回答。{evidence}\n{query}")])
        reply = await client.complete(
            ModelRef("local-chat", "thinker"),
            context,
            options=RequestOptions(reasoning="off", temperature=0),
        )
        print(reply.content)


if __name__ == "__main__":
    asyncio.run(main())
```

## 关键取舍

### Chat 以事件流为基础

`complete()` 内部消费同一条 `stream()`，因此两种调用方式共用工具参数拼接、停止原因判断和尾包用量处理。流式调用方可以提前展示文本，但必须等到终止事件才能判断整次请求的结果。

| 事件 | 消费方式 |
|---|---|
| `StreamStart` | 表示一次尝试已建流。用 `attempt_id` 关联事件，建流后尚无有效输出时的重试可能产生新的开始事件 |
| `TextStart / TextDelta / TextEnd` | 逐段显示 `TextDelta.text`。最终正文已经包含这些增量，避免再次追加 |
| `ThinkingStart / ThinkingDelta / ThinkingEnd` | 推理内容单独保存在 `message.thinking`，与可见正文分开 |
| `ToolCallStart / ToolCallDelta / ToolCallEnd` | 多个调用可以交错到达。按 `index` 区分参数片段。兼容服务可能先发参数、后补 ID 和名称，此时可能先看到 `ToolCallDelta` |
| `StreamDone` | 从 `event.message` 读取最终消息、`stop_reason` 和 `usage`。即使流正常结束，输出也可能因长度限制被截断 |
| `StreamError` | 从 `event.error` 读取分类错误，已收到的内容可从 `event.error.partial_message` 获取。`complete()` 会抛出该错误 |

**工具执行必须等到整条消息完成。** 即使某个 `ToolCallEnd` 已带有合法 JSON，后续调用仍可能失败。仅在确认 `stop_reason == "tool_calls"` 后处理工具请求，检查 `parse_error` 并按工具的参数 schema 校验。禁止执行截断或失败流中的调用。续轮时将助手消息和对应的 `ToolResultMessage` 依次写回历史。同一批调用 ID 必须唯一，结果按原调用顺序紧随助手消息。

OpenAI Chat 以已知的 `finish_reason` 确认结束。仅收到 `[DONE]` 而缺少结束原因会报告 `StreamInterruptedError`。未知结束原因或畸形增量会报告 `ProtocolError`。任务取消时关闭底层流并继续传播 `asyncio.CancelledError`。

### 重试以有效输出为界

OpenAI SDK 的自动重试已关闭。AI Layer 默认最多额外尝试两次，按连接错误、超时和 `RetryPolicy.retryable_status` 判断是否重试。**一旦交付有效输出，自动重放可能重复显示正文或混入另一组工具参数**，此时直接以 `StreamError` 结束。上层接管重试时使用 `stream_once()`。

明确的 `ContextOverflowError` 始终跳过自动重试，即使 HTTP 状态码在 `retryable_status` 内。Agent Core 负责缩短输入后决定是否恢复。

`RequestOptions.timeout` 以秒为单位，缺省采用 Provider 配置。Chat、Rerank 和 Decision 的请求与退避共享总预算，Embedding 各批次按同一截止时间计算剩余预算。配置错误可在建流前直接抛出，流内超时则通过 `StreamError.error` 报告 `APITimeoutError`。

### 模型默认值与单次覆盖分开

- **推理与采样**由 [Compat Profile](compat/qwen.py) 映射。旧版开关式部署可继续使用 `qwen-thinking-toggle`，将 `"on"` 和 `"off"` 映射为 `chat_template_kwargs.enable_thinking`。采样值按 profile 默认、模型默认、`sampling_by_reasoning`、`RequestOptions` 的顺序覆盖，保留显式的零。
- **扩展参数**按路径合并。Chat 拒绝修改已有的不同值，包括模型配置里的普通扩展参数。其余三类允许单次覆盖普通扩展参数，协议管理字段必须与已生成的值一致。Embedding 的 `input` 和 `dimensions` 始终保留给适配器，不能通过 `extra_body` 注入。
- **用量**保留服务实际报告的值。缺失字段用 `None` 表示，显式报告的零保留为 `0`。`input_tokens` 已含缓存命中部分，`output_tokens` 已含 `reasoning_tokens`，统计时避免重复相加。

### 多模态消息

从 `agent_core.ai` 导入 `TextContent`、`ImageContent` 和 `InputContent`。`UserMessage` 与 `ToolResultMessage` 的 `content` 接受普通字符串或非空块元组（传入列表会规范化为元组）；纯文本构造保持原写法。

```python
from agent_core.ai import ImageContent, TextContent, UserMessage

image = ImageContent.from_bytes(png_bytes)
question = UserMessage(content=(TextContent("描述这张图片"), image))
```

`ImageContent.from_bytes` 只接受字节，不解析路径或 URL；需要用可选 `vision` 依赖组的 Pillow，在构建消息时完成解码、EXIF 方向校正、缩放和 PNG/JPEG 输出。元数据由实际字节推导，声明矛盾时报错；`data` 字段不进入 `repr`，请求和日志应使用 `extract_text` 或块遍历，禁止字符串化块对象。每条请求最多 8 张、合计 base64 不超过 16 MiB；`supports_images=false` 时直接传图返回 `CapabilityError`，两种 Chat 协议与 Faux 都在网络请求或脚本消费前执行相同校验。

`openai-completions` 把工具结果改为仅文本占位，并在批末追加一条合成 User 消息承载所有工具图片；`vllm-completions` 在 `role=tool` 的 `content` 中直接发送有序 `text` / `image_url` 块，不追加消息。两者都保留用户图片顺序、工具调用 ID、调用顺序和 reasoning 回放；合成消息不进入原始历史、摘要或事件。请求拒绝该格式时按原错误分类结束，不自动换协议。

## 扩展与验证

新增连接方式时在 [`providers/`](providers/) 实现工厂并注册 `ProviderSpec`。新增协议时在 [`api/`](api/) 实现相应的适配器并注册 `APISpec`。仅有推理字段或采样差异时，可用 [`register_compat()`](compat/__init__.py) 注册配置。注册模块需在加载模型目录前导入。

用 [Faux](../../../tests/ai/test_faux.py) 测试上层如何消费事件。验证真实协议的请求体、SSE 顺序和异常处理时，使用 [MockTransport 用例](../../../tests/ai/test_openai_completions.py)。集成测试直接调用本地模型服务，输入使用固定样例。检查跳过原因后再判断验收结果。

```bash
uv run pytest -q tests/ai
uv run pytest -q -m integration -rs
```

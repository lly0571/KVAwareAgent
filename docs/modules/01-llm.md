# 01 · AI Layer 与模型调用

[模块索引](../README.md) · [代码结构与 API](../../src/agent_core/ai/README.md) · [Phase 1 验收记录](../acceptance/phase1-ai-layer.md)

AI Layer 为媒体写稿助手和 KVAwareAgent 提供同一套模型目录、Provider 工厂和协议适配器。调用者通过 **Provider 实例 ID 和模型配置 ID** 选定一条配置。模型层按配置中的后端模型名发送请求。[路由层](07-routing.md)决定选哪一个服务、何时放行以及失败后是否切换。

当前已实现 Chat、Embedding、Rerank 和 Decision。Chat 用户消息与工具结果支持有序文本/图片块；ASR 和 TTS 后续接入。[Agent Core](02-agent-core.md) 的循环只依赖 Chat 流。检索工具可以直接调用 Embedding 和 Rerank，媒体应用也可以独立调用 Decision，无需启动 Agent。

## 1. 模块与依赖

| 模块 | 职责 |
|---|---|
| `client.py` | `AIClient`：加载目录、懒建 Provider、按能力分派到适配器。`complete / stream / stream_once / bind / embed / rerank / decide` |
| `models.py` | Pydantic 校验的 Provider 与分能力模型配置，以及 `ModelCatalog`。目录按注册项选择配置类型并记录能力，提供列举、过滤和精确解析 |
| `registry.py` | `API_REGISTRY` 与 `PROVIDER_REGISTRY`，以及四类适配器的 `Protocol`。Provider 类型与 API 协议分开注册 |
| `providers/` | `openai-compatible`、`jina`、`typesafe` 与离线 `faux` 的工厂。工厂负责认证（`api_key_env`）、客户端复用和关闭 |
| `api/` | `openai_completions`、`openai_embeddings`、`jina_rerank`、`typesafe_system_one`。每个适配器转换请求、流式增量、结果和错误，SDK 类型止于 `api/` |
| `compat/` | `CompatProfile` 把 reasoning 档位映射为后端字段，并提供采样联动。内置 Qwen 开关、Qwen4、OpenAI、GPT-OSS 与 DeepSeek 推理档位配置 |
| `transport/` | `HttpTransport`（HTTPX 客户端、总超时预算、JSON 解析）、`RetryExecutor`（有上限的指数退避、`Retry-After`、截止时间）与统一错误分类 |
| `types.py / events.py / errors.py` | 统一消息、请求选项、结果、用量、事件与错误层次，隔离第三方 SDK 类型 |
| `utils/` | `serialize.py` 确定性上下文序列化与前缀摘要；`usage.py` 用量合并（缺失为 `None`，推理 token 不重复累加） |

Provider 类型与 API 协议分开注册。一个 Provider 可以同时提供对话、向量和重排接口，不同 Provider 也可以共用同一个 Chat 协议。工厂接收已校验的配置，避免向所有构造函数透传同一组参数。未知协议、能力不符、重复注册或缺少必需凭证时明确报错。

## 2. 模型目录与选择

`ModelRef(provider_id, model_id)` 按路径 `providers[provider_id].models[model_id]` 查找配置。下例中的 **`thinker` 是用户给一套模型参数起的名字**。它只在 `local` 实例内有意义，名称本身不决定任务类型、模型能力或路由策略。

| 标识 | 示例值 | 在哪里使用 |
|---|---|---|
| `provider_id` · Provider 实例 ID | `local` | `providers` 下的键，定位服务地址和认证配置 |
| `model_id` · 模型配置 ID | `thinker` | 该实例的 `models` 下的键，定位协议、后端模型名和默认参数 |
| `model` · 后端模型名 | `qwen-local` | 配置中的字段值，写入本例 Chat 请求体的 `model` 字段 |
| `api` · 协议适配器 ID | `openai-completions` | 指定调用协议，模型目录从注册项读取该配置提供的能力 |

以下数值和兼容配置名仅演示结构，实际值取决于模型版本和服务端模板。

```yaml
providers:
  local:                       # provider_id
    type: openai-compatible
    base_url: http://localhost:8000/v1
    api_key_env: LOCAL_API_KEY
    models:
      thinker:                 # model_id，由用户命名
        model: qwen-local      # 后端服务接受的模型名
        api: openai-completions
        profile: qwen4-reasoning-effort
        context_window: 32768
        max_output_tokens: 4096
        supports_tools: true
        supports_images: true
        reasoning:
          supported: ["off", "low", "high", "xhigh"]
          default: "high"
  retrieval:
    type: openai-compatible
    base_url: http://localhost:8001/v1
    models:
      encoder:
        model: embedding-local
        api: openai-embeddings
        dimensions: 1024
```

调用 `complete(ModelRef(provider_id="local", model_id="thinker"), context)` 时，目录解析到 `providers.local.models.thinker`。适配器向 `http://localhost:8000/v1/chat/completions` 发送请求，请求体中包含 `"model": "qwen-local"`。若把 `qwen-local` 直接传给 `model_id`，本例会报配置未找到，因为 `local.models` 下只定义了 `thinker`。

同一实例可以再定义 `fast`，同样指向 `model: qwen-local`，但使用不同的采样或推理默认值。其他实例也可以使用 `thinker` 作为配置 ID。每个业务步骤显式选择完整的 `ModelRef`，无需全局模型分类。允许动态选择时，应用引用由多个 `ModelRef` 组成的路由池。`priority`、`weight`、故障转移和负载均衡均归路由层。

### 如何确定调用能力

每个 `api` 注册项对应一种调用能力。加载目录时，系统根据注册项选择配置类型并校验参数，将能力记录为只读属性，供目录筛选和调用前检查。用户只填写 `api`。

| `api` | 调用能力 | 配置类型 | 状态 |
|---|---|---|---|
| `openai-completions` | Chat | `ChatModelConfig` | 已实现 |
| `vllm-completions` | Chat | `ChatModelConfig` | 已实现，工具结果内联图片 |
| `openai-embeddings` | Embedding | `EmbeddingModelConfig` | 已实现 |
| `jina-rerank` | Rerank | `RerankModelConfig` | 已实现 |
| `typesafe-system-one` | Decision | `DecisionModelConfig` | 已实现 |
| `faux-chat / faux-embedding / faux-rerank / faux-decision` | 同名能力 | 对应配置类型 | 离线测试替身 |
| `openai-responses` | Chat | `ChatModelConfig` | 后续 |

例如，对 `ModelRef("retrieval", "encoder")` 调用 `complete()` 会在发请求前报错，因为该配置提供 Embedding 能力。若同一个后端模型可通过不同协议调用，可分别配置多个 `model_id`，共用同一个 `model` 值。

Provider 类型同样查表：`openai-compatible`（SDK 客户端，`base_url` + 可选 `api_key_env`）、`jina`、`typesafe` 与 `faux`。缺少 `api_key_env` 指定的环境变量时构造 Provider 报 `AuthenticationError`；两者都未配置时按本地无密钥服务处理。

工具调用、图片输入、推理档位等特性取决于具体模型和部署，仍由模型配置或兼容配置声明。`supports_tools` 与 `supports_images` 是两个独立开关，均不按模型名推断；`vllm-completions` 只选择工具图片的发送格式，不会自动开启图片能力。`extra_body` 随模型保存，`temperature / top_p / top_k` 是 Chat 模型默认采样配置。向量维度（`dimensions`）、查询/文档指令（`query_instruction / document_instruction`）与批大小只出现在 Embedding 配置中，`max_documents` 只出现在 Rerank 配置中，`supports_instructions` 只出现在 Decision 配置中。单次调用通过 `RequestOptions` 覆盖允许的参数，`None` 表示沿用默认，显式零值保留，且不能修改目录里的原始配置。

### 图片消息与工具图片

`UserMessage.content` 与 `ToolResultMessage.content` 接受 `str` 或固定的 `tuple[TextContent | ImageContent, ...]`。块序列空、块类型未知或类型错误在构造时失败；`ImageContent.from_bytes` 只接收图片字节，用可选的 `vision` 依赖组中的 Pillow 解码一次，校正 EXIF 方向、去元数据、限制长边和单张 base64 负载，输出 PNG 或 JPEG。数据字段不进入 `repr`，序列化只保存摘要，不保存原始字节。无 Pillow 时目录加载和纯文本调用不受影响。

模型能力不足时，两种 Chat API 和 Faux 在请求前统一返回 `CapabilityError`，不静默删图、不消费重试或 Faux 脚本。每个请求最多 8 张图，合计 base64 负载不超过 16 MiB；超限和历史非法都在零网络请求时报告 `ConfigError`。

| 模型 `api` | `role=tool` 中的图片 | 额外消息 |
|---|---|---|
| `openai-completions` | 工具结果只含文本，图片位置写批次内稳定的附件序号；批末有图时追加一条仅存在于 HTTP 请求的合成 User 消息，逐图标注结果序号、附件序号和工具来源，不复制工具自由文本 | 每个含图批次恰好一条 |
| `vllm-completions` | 含图工具结果直接使用与 User 相同的 `text` / `image_url` 块，纯图只含 `image_url`；保留原 `tool_call_id` | 无 |

两种方式只在发请求时生成 `data:<mime>;base64,...`，发送顺序保持助手调用顺序、纯文本结果字符串形状、reasoning 回放和原调用 ID。服务拒绝样式时沿用现有错误分类，禁止自动切换协议或丢图重发。Agent Core 与 `read` 不判断服务类型。

## 3. Reasoning 与开源模型适配

模型配置表达希望采用的推理方式，`Compat` 负责翻译后端实际接受的字段。请求侧的推理开关与响应侧是否提供推理内容分别建模。

| 项目 | 设计 |
|---|---|
| 能力和默认值 | `reasoning.supported` 列出模型可用档位，`default` 必须是其中之一。省略配置时沿用服务默认。只有开关的模型使用 `off/on`，分档模型可声明 `low/medium/high` 等实际可用档位 |
| 推理预算 | 对支持数值预算的模型，可配置 `budget_tokens` 和允许范围。按后端规则校验与输出上限的关系。无明确映射时拒绝同时指定互斥的档位和预算 |
| 协议映射 | 兼容配置把档位映射到原生 effort、思考开关或模板参数。只支持开关的模型收到 `high` 时显式报错，不推断为 `on` |
| 采样联动 | 先解析本次有效档位，再依次合并兼容配置默认值、模型采样值、`sampling_by_reasoning[档位]` 和本次显式覆盖。保留合法的零值。对特定档位禁用的采样参数做校验 |
| 响应与续轮 | 只转换服务实际返回的推理内容。需要跨工具轮次回传的签名或不透明状态单独保存，限定在兼容的服务与模型内使用，不拼入普通回答或常规 trace |

沿用 `ModelRef(provider_id="local", model_id="thinker")`，若本轮覆盖 `reasoning=off`，得到 `temperature=0.7, top_p=0.8, top_k=20`。若本轮还指定 `temperature=0`，最终值为零。下一轮没有覆盖时恢复模型默认。适配器负责将 `top_k` 等扩展字段放入实际请求所需的位置。

[`qwen4-reasoning-effort`](../../src/agent_core/ai/compat/qwen.py) 按 [Qwen4-35B-A3B 模型卡](https://huggingface.co/Qwen/Qwen4-35B-A3B#thinking-control) 将 `off / low / high / xhigh` 写入 `chat_template_kwargs.reasoning_effort`。上游默认 `high`，简单问题可能直接作答。该 Profile 拒绝顶层 `reasoning_effort` 和与档位冲突的 `enable_thinking`。仅支持布尔开关的部署可继续选 `qwen-thinking-toggle`。

| Qwen4 档位 | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|---|---:|---:|---:|---:|---:|---:|
| `low / high / xhigh` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| `off` | 0.7 | 0.8 | 20 | 0.0 | 1.5 | 1.0 |

这些是 Profile 的采样默认值。示例 `fast` 显式配置的 `temperature=0, top_p=1, top_k=1` 继续优先。[上游编码器](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/encoding_qwen4.py) 的 `preserve_thinking` 控制模板如何保留收到的历史推理。[Qwen4 默认开启](https://huggingface.co/Qwen/Qwen4-35B-A3B#thinking-control)该选项。两个 Qwen Profile 在生成模板参数时默认填入 `preserve_thinking: true`，保留调用方显式设置的 `false`。

客户端的 `replay_thinking` 控制历史消息是否携带已有的 `AssistantMessage.thinking`。所有内置 Chat Profile 和未指定 Profile 的兼容接口默认开启。可在单个模型配置中与 `profile` 同级设置 `replay_thinking: false`。这个开关独立于本轮推理档位和服务端的模板参数。前缀哈希和输入预算以客户端实际回传的历史为准，服务端模板还可能过滤字段。

按 [Pi a56b83d2 的 Chat Completions 消息转换](https://github.com/earendil-works/pi/blob/a56b83d24fd53c77a2640c3e0680c3190661caa6/packages/ai/src/api/openai-completions.ts#L1232-L1308) 做离线行为对照。流式响应按 `reasoning_content`、`reasoning`、`reasoning_text` 的优先级提取增量。后续请求沿用首个非空增量的字段名，不重复发送同一段文本。参考 [Pi 的跨模型处理](https://github.com/earendil-works/pi/blob/a56b83d24fd53c77a2640c3e0680c3190661caa6/packages/ai/src/api/transform-messages.ts#L121-L139)，切换 Provider ID、API 或后端模型名时过滤来源不同的推理，保留正文和工具记录。本项目允许同一后端模型的不同配置别名复用。旧消息和手工构造的消息若无来源信息，默认视作同源并使用 Profile 的回传字段。该对照只涵盖普通文本推理，不涵盖 Pi 的 Responses API、加密推理或签名回放。

[`openai-reasoning-effort`](../../src/agent_core/ai/compat/openai.py) 将档位写入 [Chat Completions 的 `reasoning_effort`](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/)。可用值为 `none`、`minimal`、`low`、`medium`、`high`、`xhigh` 和 `max`。具体模型可能只支持其中几档，按部署能力填写 `reasoning.supported`。若要沿用统一的 `"off"`，需显式声明它，发送时映射为 `"none"`。省略整个 `reasoning` 段时，Profile 不添加该字段。该 Profile 不设置 Qwen 模板开关或采样默认值。

[`gpt-oss-reasoning-effort`](../../src/agent_core/ai/compat/gpt_oss.py) 对应 [gpt-oss](https://huggingface.co/openai/gpt-oss-20b) 的 harmony 格式。档位 `low / medium / high` 原样写入顶层 `reasoning_effort`。harmony 拒绝 `none` 与 `minimal`，因此该 Profile 不映射 `off`，部署需在 `reasoning.supported` 中只声明实际可用档位。模型卡未规定采样参数，Profile 不设采样默认值；需要确定性采样时在模型配置显式声明。GPT-OSS 同模型续轮沿用原始推理字段，缺少字段记录时使用 `reasoning`。客户端不因历史中已有最终回答而删除旧推理。[Harmony 渲染器](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/parser/harmony_utils/#vllm.entrypoints.openai.parser.harmony_utils.auto_drop_analysis_messages) 可在编码时移除上次 `final` 之前的 analysis。注意：vLLM 部署需同时启用 `--enable-auto-tool-choice` 和 `--tool-call-parser openai`（gpt-oss 的解析器注册名为 `openai`，映射到 harmony 的 `GptOssToolParser`）。缺少 `--enable-auto-tool-choice` 时工具解析器不会接入，harmony 的 `<|call|>` 标记会被当作 EOS，工具调用不会返回。

[`deepseek-reasoning-effort`](../../src/agent_core/ai/compat/deepseek.py) 对应 [DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)。`off` 映射为顶层 `reasoning_effort: "none"`，`low / high / max` 原样发送；服务端在未提供控制字段时默认开启思考并使用 `high`。示例的 `deepseek/flash` 声明 `off / low / high / max` 并以 `high` 为默认。响应推理文本来自 `reasoning_content`。带 `tools` 时，DeepSeek 要求把历史 assistant 轮次的 `reasoning_content` 完整回传，默认开启回传时，缺少该字段的助手消息补空字符串。未带 `tools` 时服务端会忽略它。Profile 还校验 `thinking.type` 与 `reasoning_effort` 的开关冲突，并拒绝 DeepSeek Chat Completions 不支持的 `top_k`。思考模式会忽略 `temperature`，适配器仍按模型配置或单次覆盖发送显式采样值。

加载目录时检查 Profile 是否能映射所有声明的档位。调用时，`RequestOptions(reasoning="high")` 仅能选择模型已声明的档位。Chat 的 `extra_body` 与适配器生成的字段按路径合并。目标路径已是非字典值且新值不同时，在发送前报 `ConfigError`。相等则放行。切换思考档位会改变输入模板，应用需用 `utils.serialize.context_digest(context, namespace=...)` 重新计算复用边界。

Embedding、Rerank 和 Decision 也支持 `extra_body`。单次调用按路径覆盖模型默认的扩展参数，保留未覆盖的子字段。协议字段由适配器管理。例如，Embedding 的 `input` 和 `dimensions` 不能通过扩展参数注入，Rerank 的 `top_n` 由 `top_k` 决定，Decision 的 `state` 和 `questions` 不允许追加子字段。冲突会在发送前触发 `ConfigError`。Faux 在调用记录中保存合并后的扩展参数。

## 4. 六类调用接口

共享模型引用、请求 ID、取消、超时、错误分类和可选用量。每类能力独立定义输入与输出。

| 能力 | 接口 | 结果与关键约束 | 状态 |
|---|---|---|---|
| Chat | `stream(ref, context)`、`stream_once(ref, context)`、`complete(ref, context)` | 助手消息事件或完整消息，支持工具、推理与停止原因；`stream_once` 关闭重试 | 已实现 |
| Embedding | `embed(ref, texts, purpose="document")` | 向量按输入顺序返回，按 `batch_size` 分批并校验条数、索引与维度。`purpose` 区分 query 与 document，按模型指令加前缀 | 已实现 |
| Rerank | `rerank(ref, query, documents, top_k=None)` | 返回原文档索引及分数，按分数降序。校验索引越界、重复结果与返回条数。这里的 `top_k` 为返回条数，与 Chat 采样无关 | 已实现 |
| Decision | `decide(ref, state, questions)` | 按问题 ID 返回类型化结果，校验问题集合、答案类型及概率范围 | 已实现 |
| ASR | `transcribe(ref, audio, options)` | 转写文本，按后端能力提供语言、分段和时间戳 | 后续 |
| TTS | `synthesize(ref, text, options)` | 音频字节或音频块流，标注编码和采样率 | 后续 |

### Decision 示例

参考 Pi 的 `ClassifierContext`、`ClassifierResult` 和 System One 适配方式。将状态与问题分开提交，允许在一次调用中对同一份材料提出多个问题。System One 是可接入的协议之一，应用只依赖 Decision 类型。

```python
decision = await client.decide(
    decision_ref,
    state={"claim": "会议将于周五举行", "evidence": "主办方公告称会议改至周六。"},
    questions={
        "relation": ChoiceQuestion(
            instructions="判断材料与说法的关系。",
            criteria={"support": "支持", "conflict": "矛盾", "unknown": "信息不足"},
        ),
        "review": BoolQuestion(instructions="判断是否需要人工复核。"),
        "relevance": ScoreQuestion(
            instructions="证据与说法的相关程度。",
            criteria=["无关", "部分相关", "高度相关"],
        ),
    },
)
decision.answers["relation"].choice  # "conflict"
decision.answers["review"].probability  # P(true)
decision.answers["relevance"].score  # 期望档位，0 到 len(criteria) - 1
```

`ChoiceAnswer` 返回选中项、概率分布和置信度，`BoolAnswer` 返回为真的概率，`ScoreAnswer` 根据有序评分标准返回期望分数、各档概率与置信度。应用定义复核阈值和后续动作。缺少答案、未知选项或服务拒答时抛出 `ProtocolError` / `ServiceRefusalError`，保留已有用量。禁止将失败当作否定答案。

`typesafe-system-one` 适配器向 `POST {base_url}/systemone` 发送一次请求，协议映射已在 `elephant-1-w4a16` 上确认：

| 公共类型 | 协议 `type` | `criteria` 形状 | 响应字段 |
|---|---|---|---|
| `ChoiceQuestion` | `choice` | 对象 `{选项: 说明}`，布尔键转为 `"true"/"false"` 再映射回来 | `choice`、`probabilities`、`confidence` |
| `BoolQuestion` | `noul` | `{}` 或仅含 `true`/`false` 键的对象，其他键在发请求前报错 | `noul`（为真的概率）、`probabilities{yes,no}`、`confidence` |
| `ScoreQuestion` | `score` | 有序列表，最低档在前；对象会被服务拒绝 | `score`（期望档位）、`legend`、`probabilities{"0".."n-1"}`、`confidence` |

响应还携带 `id`（`decision-<request_id>`）、`usage{input_tokens,output_tokens}` 与可选 `diagnostics`。Elephant 使用固定提示词，拒绝请求级 `instructions`（HTTP 400 "this model reads a fixed prompt"），因此示例配置设置 `supports_instructions: false`，传入 `instructions` 时在发请求前报 `ConfigError`。服务 4xx 统一转为 `ServiceRefusalError`，5xx 与连接错误走可重试路径。

## 5. Chat 事件与请求生命周期

`Context` 包含系统文本、有序工具定义和消息历史。工具请求与结果通过 `tool_call_id` 配对。序列化遵循 [Core 的稳定性约定](02-agent-core.md)，按实际使用的协议、模板与模型区分前缀。请求 ID 和时间不混入固定 Prompt。

以下是单次成功建流后的典型事件顺序。当前 OpenAI 兼容适配器在建流后、有效输出前重试时可能再次发出 `StreamStart`。工具参数先于 ID 和名称到达时，也可能先出现 `ToolCallDelta`。

```text
stream(context, options) → AsyncIterator[StreamEvent]
StreamStart
  → (TextStart → TextDelta* → TextEnd
    | ThinkingStart → ThinkingDelta* → ThinkingEnd
    | ToolCallStart → ToolCallDelta* → ToolCallEnd)*
  → StreamDone | StreamError
```

事件是 `events.py` 中的冻结数据类，均携带 `attempt_id`。适配器按索引分别拼接交错的工具参数，完整后解析 JSON。解析失败时 `ToolCall.arguments` 为空并设置 `parse_error`。`stop_reason="length"` 表示整批调用被截断。禁止执行截断或解析失败的调用。

消费到终点时，调用方收到一个终止事件。`StreamDone` 携带完整消息、停止原因和用量。`StreamError` 携带错误与 `attempts`，错误的 `partial_message` 保存已接收部分。任务取消时，适配器在 `finally` 中关闭底层流并原样抛出 `CancelledError`。

- **用量**。完整输入包含缓存命中部分。分别保留 `input_tokens / output_tokens / cache_read_tokens / cache_write_tokens / reasoning_tokens / duration_ms`。vLLM 的 `prompt_tokens_details.cached_tokens / created_cache_tokens` 映射为缓存读写，`completion_tokens_details.reasoning_tokens` 已包含在 `output_tokens` 中，不再累加。流式响应中每包用量是累计值，缓存字段只在 `stream_options.include_usage` 的尾包出现，用 `merge_usage` 合并。缺失为 `None`，明确报告的零为零。
- **事件**。首个有效增量包括工具参数或生成内容，排除空角色包。`StreamStart` 在后端接受请求（HTTP 200）后发出。路由排队时间另记。SDK 负责 SSE 解码，API 适配器处理协议终止标记、最终用量包和流内错误。
- **流终止**。OpenAI Chat 必须返回已知的 `finish_reason`。仅收到 `[DONE]` 或连接正常关闭仍可能丢失内容。缺失结束原因时报告 `StreamInterruptedError`，未知值报告 `ProtocolError`。两种情况均保留部分消息，不发出 `ToolCallEnd` 或 `StreamDone`。
- **流内错误**。无法解码的 SSE 或结构无效的增量通过 `StreamError` 报告 `ProtocolError`，保留此前收到的部分消息。服务返回的错误事件优先按明确的状态码分类，再识别已知错误类型。无法识别的服务拒绝默认不重试。
- **工具历史**。同一条助手消息中的工具调用 ID 必须唯一。工具结果必须紧跟该消息，按调用顺序逐项回填。缺失、重复或乱序时在发送前报 `ConfigError`。
- **总超时**。Chat、Rerank 和 Decision 的每次调用都有一个截止时间，覆盖请求、响应读取和所有重试等待。未指定 `RequestOptions.timeout` 时采用 Provider 默认值。Chat 消费事件期间超出预算时，适配器在下一次读取时报告 `APITimeoutError`，不会取消调用方的任务。
- **重试**。SDK 客户端固定 `max_retries=0`，重试只由 AI Layer 的 `RetryExecutor` 执行，默认额外重试 2 次，指数退避有上限并带抖动，`Retry-After` 更长时遵从后者，总耗时受 `RequestOptions.timeout` 约束。仅当错误可重试（连接异常、超时、`RetryPolicy.retryable_status` 中的状态码）且尚未交付有效输出时重试；已交付增量后直接以 `StreamError` 结束。`stream_once()` 把 `max_retries` 置零，供 Router 接管重试与切换，保证每次推理只有一层执行重试。
- **边界**。AI Layer 不选择节点、不读 SQLite、不执行工具。首批 Chat 适配器采用 OpenAI 兼容 SDK 与离线 Faux，后续按需增加 Responses、Anthropic 和 Google 协议。

## 6. 验收

离线测试位于 `tests/ai/`，四类模型的真实服务测试位于 `tests/integration/`（`@pytest.mark.integration`）。执行结果与用量见 [Phase 1 验收记录](../acceptance/phase1-ai-layer.md)。

1. 不同实例下的同名配置解析到各自的服务。同一实例内指向同一后端模型的两套配置各自保留默认参数。未知配置 ID、跨能力调用或不支持的推理档位均在发请求前失败。`tests/ai/test_config_registry.py`
2. 对开源模型建立请求快照，覆盖推理开关、档位与预算、零温度覆盖、扩展字段冲突及工具续轮状态回传。并发请求互不污染配置。`tests/ai/test_openai_completions.py`
3. 用录制片段覆盖多工具交错、截断参数、最后一包才有用量、反馈缺失、取消和断流。每次尝试最多交付一个终止结果。`tests/ai/test_openai_completions.py`、`tests/ai/test_transport_retry.py`
4. 用固定样例核对向量批次顺序、重排索引和 Decision 的三类结果。分别验证四类模型的返回结构与用量，业务数据源的端到端验收由接入方维护。`tests/ai/test_embeddings.py`、`tests/ai/test_rerank.py`、`tests/ai/test_decision.py`、`tests/integration/`

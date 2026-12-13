# 01 · AI Layer 与模型调用

[模块索引](../README.md) · 拟放在 `ai/` · 设计稿，接口和示例均待实现

AI Layer 为媒体写稿助手和 KVAwareAgent 提供同一套模型目录、Provider 工厂和协议适配器。调用者通过 **Provider 实例 ID 和模型配置 ID** 选定一条配置。模型层按配置中的后端模型名发送请求。[路由层](07-routing.md)决定选哪一个服务、何时放行以及失败后是否切换。

先用 Chat 跑通工具循环，再加入 Embedding、Rerank 和 Decision。ASR 和 TTS 后续接入。[Agent Core](02-agent-core.md) 的循环只依赖 Chat 流。检索工具可以直接调用 Embedding 和 Rerank，媒体应用也可以独立调用 Decision，无需启动 Agent。

## 1. 模块与依赖

| 模块 | 职责 |
|---|---|
| `models.py` | 定义模型引用、分能力配置和只收录用户已配置模型的目录。提供列举、按能力过滤、精确解析 |
| `providers/` | `AutoProvider.from_config` 按 Provider 类型查找注册的工厂函数，构造服务实例。工厂负责认证、客户端复用和关闭 |
| `api/` | 按 `api` 标识查找适配器。每个注册项声明调用能力和配置类型，适配器转换请求、流式增量、结果和错误 |
| `compat/` | 常用开源模型的兼容配置与必要的转换逻辑，覆盖推理控制、历史回传、用量字段等差异 |
| `transport/` | HTTP 生命周期、超时、取消、SSE 解码和独立重试策略。SDK 能正确解码的流直接复用，原生 HTTP 路径共享 SSE 解码器 |
| `types.py / events.py` | 定义各能力的请求、结果、用量与事件，隔离第三方 SDK 类型 |

Provider 类型与 API 协议分开注册。一个 Provider 可以同时提供对话、向量和重排接口，不同 Provider 也可以共用同一个 Chat 协议。工厂接收已校验的配置，避免向所有构造函数透传同一组参数。未知协议、能力不符、重复注册或缺少必需凭证时明确报错。

## 2. 模型目录与选择

`ModelRef(provider_id, model_id)` 按路径 `providers[provider_id].models[model_id]` 查找配置。下例中的 **`writer` 是用户给一套模型参数起的名字**。它只在 `local` 实例内有意义，名称本身不决定任务类型、模型能力或路由策略。

| 标识 | 示例值 | 在哪里使用 |
|---|---|---|
| `provider_id` · Provider 实例 ID | `local` | `providers` 下的键，定位服务地址和认证配置 |
| `model_id` · 模型配置 ID | `writer` | 该实例的 `models` 下的键，定位协议、后端模型名和默认参数 |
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
      writer:                  # model_id，由用户命名
        model: qwen-local      # 后端服务接受的模型名
        api: openai-completions
        profile: qwen-thinking-toggle
        context_window: 32768
        max_output_tokens: 4096
        supports_tools: true
        temperature: 0.6
        top_p: 0.95
        top_k: 20
        extra_body:
          repetition_penalty: 1.05
        reasoning:
          supported: ["off", "on"]
          default: "on"
        sampling_by_reasoning:
          "off": {temperature: 0.7, top_p: 0.8}
  retrieval:
    type: openai-compatible
    base_url: http://localhost:8001/v1
    models:
      news-encoder:
        model: embedding-local
        api: openai-embeddings
        dimensions: 1024
```

调用 `complete(ModelRef(provider_id="local", model_id="writer"), context)` 时，目录解析到 `providers.local.models.writer`。适配器向 `http://localhost:8000/v1/chat/completions` 发送请求，请求体中包含 `"model": "qwen-local"`。若把 `qwen-local` 直接传给 `model_id`，本例会报配置未找到，因为 `local.models` 下只定义了 `writer`。

同一实例可以再定义 `reviewer`，同样指向 `model: qwen-local`，但使用不同的采样或推理默认值。其他实例也可以使用 `writer` 作为配置 ID。每个业务步骤显式选择完整的 `ModelRef`，无需全局模型分类。允许动态选择时，应用引用由多个 `ModelRef` 组成的路由池。`priority`、`weight`、故障转移和负载均衡均归路由层。

### 如何确定调用能力

每个 `api` 注册项对应一种调用能力。加载目录时，系统根据注册项选择配置类型并校验参数，将能力记录为只读属性，供目录筛选和调用前检查。用户只填写 `api`。

| `api` | 调用能力 | 配置类型 |
|---|---|---|
| `openai-completions` | Chat | `ChatModelConfig` |
| `openai-responses` | Chat | `ChatModelConfig` |
| `openai-embeddings` | Embedding | `EmbeddingModelConfig` |

例如，对 `ModelRef("retrieval", "news-encoder")` 调用 `complete()` 会在发请求前报错，因为该配置提供 Embedding 能力。若同一个后端模型可通过不同协议调用，可分别配置多个 `model_id`，共用同一个 `model` 值。

工具调用、推理档位等特性取决于具体模型和部署，仍由模型配置或兼容配置声明。`extra_body` 随模型保存，`temperature / top_p / top_k` 是 Chat 模型默认采样配置。向量维度、重排限制或语音格式只出现在适用的配置中。单次调用可以覆盖允许的参数，不能修改目录里的原始配置。

## 3. Reasoning 与开源模型适配

模型配置表达希望采用的推理方式，`Compat` 负责翻译后端实际接受的字段。请求侧的推理开关与响应侧是否提供推理内容分别建模。

| 项目 | 设计 |
|---|---|
| 能力和默认值 | `reasoning.supported` 列出模型可用档位，`default` 必须是其中之一。省略配置时沿用服务默认。只有开关的模型使用 `off/on`，分档模型可声明 `low/medium/high` 等实际可用档位 |
| 推理预算 | 对支持数值预算的模型，可配置 `budget_tokens` 和允许范围。按后端规则校验与输出上限的关系。无明确映射时拒绝同时指定互斥的档位和预算 |
| 协议映射 | 兼容配置把档位映射到原生 effort、思考开关或模板参数。只支持开关的模型收到 `high` 时显式报错，不推断为 `on` |
| 采样联动 | 先解析本次有效档位，再依次合并兼容配置默认值、模型采样值、`sampling_by_reasoning[档位]` 和本次显式覆盖。保留合法的零值。对特定档位禁用的采样参数做校验 |
| 响应与续轮 | 只转换服务实际返回的推理内容。需要跨工具轮次回传的签名或不透明状态单独保存，限定在兼容的服务与模型内使用，不拼入普通回答或常规 trace |

沿用 `ModelRef(provider_id="local", model_id="writer")`，若本轮覆盖 `reasoning=off`，得到 `temperature=0.7, top_p=0.8, top_k=20`。若本轮还指定 `temperature=0`，最终值为零。下一轮没有覆盖时恢复模型默认。适配器负责将 `top_k` 等扩展字段放入实际请求所需的位置。

首批候选包括带思考开关的 Qwen 部署和使用独立推理字段的 DeepSeek 部署。按具体服务、模型版本与模板验证后启用，用户可显式选择兼容配置。不能只靠模型名称子串决定行为。模型级 `extra_body` 与适配器生成的字段按路径合并，若与受管参数冲突则在发送前报错。切换思考档位若改变了输入模板，需通知应用重新计算复用边界。

## 4. 六类调用接口

共享模型引用、请求 ID、取消、超时、错误分类和可选用量。每类能力独立定义输入与输出。下表为拟议 Python 接口，省略通用请求选项。

| 能力 | 接口 | 结果与关键约束 | 阶段 |
|---|---|---|---|
| Chat | `stream(ref, context)`、`complete(ref, context)` | 助手消息事件或完整消息，支持工具、推理与停止原因 | 最小 Agent |
| Embedding | `embed(ref, texts, purpose)` | 向量按输入顺序返回，校验条数和维度。`purpose` 区分 query 与 document，按模型设置指令 | 首版扩展 |
| Rerank | `rerank(ref, query, documents, top_k)` | 返回原文档索引及分数，校验索引边界。这里的 `top_k` 为返回条数，与 Chat 采样无关 | 首版扩展 |
| Decision | `decide(ref, state, questions)` | 按问题 ID 返回类型化结果，校验问题集合、答案类型及概率范围 | 首版扩展 |
| ASR | `transcribe(ref, audio, options)` | 转写文本，按后端能力提供语言、分段和时间戳 | 后续 |
| TTS | `synthesize(ref, text, options)` | 音频字节或音频块流，标注编码和采样率 | 后续 |

### Decision 示例

参考 Pi 的 `ClassifierContext`、`ClassifierResult` 和 System One 适配方式。将状态与问题分开提交，允许在一次调用中对同一份材料提出多个问题。System One 是可接入的协议之一，应用只依赖 Decision 类型。

```json
{
  "state": {"claim": "会议将于周五举行", "evidence": "主办方公告称会议改至周六。"},
  "questions": {
    "relation": {
      "type": "choice",
      "instructions": "判断材料与说法的关系。",
      "criteria": {"support": "支持", "conflict": "矛盾", "unknown": "信息不足"}
    },
    "review": {
      "type": "bool",
      "instructions": "判断是否需要人工复核。",
      "criteria": {"true": "存在冲突或证据不足", "false": "证据充分且一致"}
    }
  }
}
```

`choice` 返回候选项、概率分布和置信度，`bool` 返回为真的概率，`score` 根据有序评分标准返回分数和置信度。应用定义复核阈值和后续动作。缺少答案、未知选项或服务拒答时返回明确错误，保留已有用量。禁止将失败当作否定答案。

## 5. Chat 事件与请求生命周期

`Context` 包含系统文本、有序工具定义和消息历史。工具请求与结果通过 `tool_call_id` 配对。序列化遵循 [Core 的稳定性约定](02-agent-core.md)，按实际使用的协议、模板与模型区分前缀。请求 ID 和时间不混入固定 Prompt。

```text
stream(context, options) → AsyncIterator[StreamEvent]
Start → (TextDelta | ThinkingDelta | ToolCallDelta)* → Done | Error
```

上式省略内容块起止事件。按索引分别拼接交错的工具参数，完整后解析 JSON。正常结束时 `Done` 携带完整消息、停止原因和用量。`Error` 附可重试标识和已接收部分。取消时关闭底层流，通知调用者。部分参数永远不交给工具执行。

- **用量**。完整输入包含缓存命中部分。分别保留 `input_tokens / output_tokens / cache_read_tokens / cache_write_tokens / reasoning_tokens`，将不同后端的口径转为一致定义。已计入输出的推理 token 不重复累加。缺失为 `null`，明确报告的零为零。语音等能力可另报时长或字符数。估算与实测分开。
- **事件**。首个有效增量包括工具参数或生成内容，排除空角色包。路由排队时间另记。SSE 解码器只负责分帧，API 适配器处理协议终止标记、最终用量包和流内错误。
- **重试**。单次执行对应一个 `attempt_id`。直连使用默认重试执行器，KVAwareAgent 由路由器接管，共用重试判定并关闭底层隐式重试。仅允许在尚未交付有效输出、错误可重试且未超时的情况下重试。已有部分输出时禁止自动切换。
- **边界**。AI Layer 不选择节点、不读 SQLite、不执行工具。首批 Chat 适配器采用 OpenAI 兼容 SDK 与离线 Faux，后续按需增加 Responses、Anthropic 和 Google 协议。

## 6. 验收

1. 不同实例下的同名配置解析到各自的服务。同一实例内指向同一后端模型的两套配置各自保留默认参数。未知配置 ID、跨能力调用或不支持的推理档位均在发请求前失败。
2. 对开源模型建立请求快照，覆盖推理开关、档位与预算、零温度覆盖、扩展字段冲突及工具续轮状态回传。并发请求互不污染配置。
3. 用录制片段覆盖多工具交错、截断参数、最后一包才有用量、反馈缺失、取消和断流。每次尝试最多交付一个终止结果。
4. 用固定样例核对向量批次顺序、重排索引和 Decision 的三类结果。至少跑通一次检索、重排、证据判定、生成答案的组合任务，分别记录各能力用量。

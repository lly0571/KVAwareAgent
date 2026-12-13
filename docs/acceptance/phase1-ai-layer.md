# Phase 1 · AI Layer 验收记录

[模块索引](../README.md) · [01 AI Layer](../modules/01-llm.md)

验收日期为 2026-12-13，环境为单机、Python 3.12.16、uv 0.13.15。本页保留当时的 AI Layer 验收结果。业务应用的 3 个端到端用例已独立维护，以下集成测试数仅统计四类模型。

## 1. 工程检查

| 检查项 | 当次结果 |
|---|---|
| `uv run ruff format --check .` | 58 个文件已格式化 |
| `uv run ruff check .` | 通过 |
| `uv run pyright` | 0 错误 |
| 离线测试 | **134 passed**，0 跳过 |
| 本地模型集成测试 | **16 passed**，0 跳过 |

当前仓库可用 `uv sync --locked` 准备环境。运行 `uv run pytest -q -m "not integration"` 验证离线用例，运行 `uv run pytest -q -m integration -rs` 验证本地模型。后续新增的回归用例未计入历史结果。

离线测试分布：Chat 适配器 27、transport/retry 10、Config/Registry 22、Client 14、Faux 19、Embedding 13、Rerank 12、Decision 17，共 134。

## 2. 本地四类模型独立验收

| 能力 | 模型 | 地址 | 结果 |
|---|---|---|---|
| Chat | `Qwen4-35B-A3B-NVFP4` | `http://localhost:18001/v1` | 6/6 通过 |
| Embedding | `Qwen3-Embedding-4B-c6172-merged` | `http://localhost:18000/v1` | 3/3 通过 |
| Rerank | `jina-reranker-v3.5` | `http://localhost:18002/v1` | 2/2 通过 |
| Decision | `elephant-1-w4a16` | `http://localhost:8000/v1/systemone` | 5/5 通过 |

### Chat

- 流式文本：`ThinkingStart/Delta*/End → TextStart/Delta*/End → StreamDone`，默认 `reasoning=on` 返回推理文本，用量 `reasoning_tokens=763 ⊂ output_tokens=1702`，`cache_read/cache_write` 来自尾包。
- `reasoning=off`（`fast` 配置）：无 Thinking 事件，`reasoning_tokens=0`。
- 真实工具调用 `get_weather(city)`，`stop_reason="tool_calls"`；回填 `ToolResultMessage` 后得到最终回答。
- 取消：收到 3 个 `TextDelta` 后取消任务，`CancelledError` 传播，底层流关闭。
- 单次覆盖 `reasoning=off, temperature=0` 不污染目录配置（`model_dump()` 前后一致）。

### Embedding

- 单条查询返回 2560 维单位向量（范数 1.000）。
- 三条新闻批量请求按输入顺序返回；query 指令前缀使查询向量与文档向量不同，查询与对应文档的余弦相似度最高。
- `batch_size + 3` 条输入分批请求后顺序正确重组。

### Rerank

- 中文新闻候选："台风带来的降雨影响" → `index=3`（台风"沙德尔"）得分 0.183 排第一；返回索引映射回原文档，无重复。
- 不传 `top_k` 时返回全部文档并回显原文，`request_id` 以 `score-` 开头。

### Decision

| 材料 | `relation` (choice) | `sufficient` (bool) | `relevance` (score, 0–2) |
|---|---|---|---|
| 明确支持 | `support` (0.937) | 0.884 | 1.96 高度相关 |
| 明显矛盾 | `conflict` (0.998) | 0.983 | 1.84 高度相关 |
| 证据不足 | `unknown` (0.987) | 0.000 | 0.00 无关 |

- 一次混合请求包含三类问题，三个材料均返回完整结构化答案；所有概率分布在 `[0, 1]` 且和为 1。
- `diagnostics.label_mass / argmax_is_label` 原样保留。
- 对 `supports_instructions: false` 的模型传入 `instructions` 在发请求前报 `ConfigError`。

分类质量单独记录：三类材料的 `relation` 判断均正确；`conflict` 材料的 `sufficient=0.983` 表示证据足以判断真假（而非支持说法），与问题定义一致。

## 3. 与计划的差异

| 计划 | 实际 | 处理 |
|---|---|---|
| Rerank `http://localhost:18005/v1` | 18005 未监听，`jina-reranker-v3.5` 实际在 **18002** | 配置与测试使用 18002 |
| 推理字段 `reasoning_content` | vLLM 对 Qwen4 返回 `delta.reasoning` | `CompatProfile.reasoning_fields` 按顺序探测两者 |
| Embedding `dimensions` 参数 | 服务不支持 Matryoshka，传 `dimensions` 返回 400 | 仅用于校验输出，不发送 |
| Decision `instructions` | Elephant 拒绝请求级 `instructions`（400） | `supports_instructions: false` 显式配置，发请求前报错 |
| `BoolQuestion` criteria | 协议要求 `true`/`false` 键，`yes`/`no` 被拒绝 | 构造时校验 |
| 沙箱无法访问本机端口 | 验收时四个模型服务均可连通 | 全部集成测试实际执行，无跳过 |

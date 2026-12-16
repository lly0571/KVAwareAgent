# Phase 2.8 · Prompt 与上下文管理验收记录

[上下文设计](../modules/03-context.md) · [Agent Core](../../src/agent_core/agent/README.md) · [上下文测试](../../tests/agent/test_context.py)

日期：2026-12-16。环境：Python 3.12.16 / `.venv`，离线 Faux Provider 与本地 `local-chat/fast`。

## 已实现范围

- `src/kvagent/prompts/`：分段 `build_prompt`、根目录 `AGENTS.md` 加载与路径边界、Skills 清单过滤、`PromptSnapshot` / `prefix_hash`、四个英文模板及来源说明。
- `src/agent_core/agent/context/`：`ContextBudget`、可替换的 `TokenEstimator`（默认每 3 个 UTF-8 字节约 1 token）、按完整工具批次切分的 Compact、摘要请求与更新模板、内存检查点、同进程会话的追加式历史复用与 usage 锚点。
- `src/agent_core/agent/loop.py`：`transform_context` 注入、`PREPARING_CONTEXT` 隔离快照、`ContextPrepared` / `ContextCompacted` 事件、同一逻辑 Turn 最多一次零输出超窗恢复。
- AI Layer：不可重试的 `ContextOverflowError`，在 HTTP 4xx 与 SSE 错误路径仅识别明确的 `context_length_exceeded`、`maximum context length`、`prompt is too long` 等信号；通用 400、限流、输出 `length` 和 KV 配额仍走原路径。
- `examples/minimal_agent.py`：`--context-window`、`--max-output-tokens`、`--no-compact`、`--no-project-instructions`、`--show-context`；`local-chat/fast` 补充 `context_window: 524288`。
- 模型目录、Prompt 快照、Agent Core README 与模块设计同步更新。

## 离线验证

```text
.venv/bin/pytest -q tests/agent/test_context.py tests/agent/test_context_cli.py   tests/agent/test_prompts.py tests/ai/test_context_overflow.py tests/agent/test_cli.py
86 passed

.venv/bin/pytest -q -m "not integration"
564 passed, 21 deselected
```

新增用例覆盖：

- 三套预设、rg 缺失、工具增减、三种定制、技能可见性、外部工具描述回退、项目指令开关与越界符号链接/读取失败。
- 前缀摘要跨输入字典顺序稳定，随模型、Profile、工具、项目指令和工作目录变化；模板随 wheel 打包。
- 估算的中英文/代码字节口径、Qwen 与 DeepSeek 的推理回放差异、缺少用量和显式零用量、预算刚好相等与超出。
- 首次压缩、连续两次增量更新、跨 Run 追加复用、历史被替换时丢弃检查点、最近工具批次过大、摘要截断/意外工具调用/空摘要/取消/预检失败保留旧检查点，以及原历史与 `new_messages` 不含合成消息。
- 预检主动压缩、首次零输出超窗恢复、已有有效输出禁止重放、同轮第二次超窗终止、准备失败不增加已执行轮数、工具批次只执行一次、事件顺序与单次 `RunEnd`。
- HTTP/SSE 明确超窗与通用 400/限流/输出截断的区分。

本任务新增/修改文件通过 Ruff 与 Pyright；全仓 `ruff format --check .`、`ruff check .` 与 `pyright` 最终均通过（`0 errors`）。仓库并行改动期间 `tests/tools/test_read.py` 的取消用例因真实计时器在繁忙 CPU 上的线程调度抖动偶发失败，已改为按分块检查次数确定性触发取消事件；最终全仓离线复跑为 `564 passed, 21 deselected`，本分步相关 86 项离线用例通过。

## 真实本地模型验收

```text
.venv/bin/pytest -q -m integration -rs \
  tests/integration/test_agent_read.py tests/integration/test_agent_context.py
3 passed
```

`tests/integration/test_agent_context.py` 的过程与结果：

1. 临时工作区生成 3,002 行文件，第一行是随机 `ROOM-xxxxxxxx` 事实，其后全部为填充文本。
2. 使用 `local-chat/fast`、显式 `context_window=4096`、`reserved_output_tokens=512`、`keep_recent_tokens=1024`、`summary_max_tokens=1024`。
3. 模型真实调用 `read` 一次，工具返回 51,260 字符。下一次准备估算约 17,668 token，超过可用输入预算，触发首次摘要。
4. 摘要请求 `tools=[]`、使用 `max_output_tokens=1024`，输入中可见包含随机事实的工具结果（单条结果截断到 2,000 字符）；记录到摘要用量约 917 输入 / 376 输出 token，耗时约 2.1 秒，压缩后估算约 995 token。
5. 为防止重复读取绕过压缩路径，测试包装了真实 `read`：只有第一次调用执行真实读取，后续重读返回工具错误，要求模型使用会话摘要。最终主请求只含合成摘要消息、当前用户请求以及后续失败重读的错误结果；随机事实只出现在摘要中，不存在未压缩原文的工具结果或助手正文，最终回答仍答对随机事实。
6. 两次运行之间的具体 token 与耗时随服务状态波动；测试只断言因果关系、预算边界与事实传递路径，不固定耗时数值。

## 线性选点和滚动摘要补充验收

本轮增加了切点跨越软目标、主请求预算不足时退回较短尾部、两段和三段滚动更新、整批并行工具不可分割、服务端低估纠正、摘要中途失败或取消、恒等变换与自定义 HTTP 重试策略的回归测试。

```text
uv run --no-sync pytest -q tests/agent/test_context.py tests/agent/test_context_cli.py tests/agent/test_prompts.py tests/ai/test_context_overflow.py tests/agent/test_cli.py
101 passed

uv run --no-sync pytest -q -m "not integration"
583 passed, 22 deselected

uv run --no-sync pytest -q -m integration -rs tests/integration/test_agent_context.py tests/integration/test_agent_read.py
4 passed
```

[双事实验收](../../tests/integration/test_agent_context.py)在 4,096 token 的本地预算下，分别将随机房间编号和货架编号放入两条历史消息。首次摘要只能看到房间编号，更新摘要收到上一段摘要和含货架编号的第二条消息。最终主请求只保留合成摘要和原问题。`local-chat/fast` 一次回答包含两个编号，整个过程提交一个检查点，消耗一个逻辑 Turn。

用默认估算器测量完整单元构建、当前请求定位和切点选择。每条用户消息为 100 个 ASCII 字符，近期保留目标高于历史总量，迫使反向扫描走到最早可行边界。每组执行 30 次，取 5 组单次平均耗时的中位数。

| 消息数 | 500 | 1,000 | 2,000 | 4,000 |
|---|---:|---:|---:|---:|
| 本机耗时（毫秒） | 0.334 | 0.670 | 1.342 | 2.705 |

这些测量只覆盖切点规划。摘要分段、网络和推理耗时独立计算。自动化测试以估算器访问次数验证复杂度，避免依赖机器速度。

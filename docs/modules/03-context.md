# 03 · Prompt、Skills 与上下文

[模块索引](../README.md) · 拟放在 `registry/` 与 `agent/context/` · 参考 Pi 的 `packages/coding-agent/src/core/` 下的 `system-prompt.ts`、`skills.ts`、`compaction/`

保留 Pi 的英文 Prompt、工具指导语和分段组装方式。先让 Python 版本在相同输入下产生可比行为，再研究上下文策略。模板文本单独存放，记录上游文件和版本，方便逐段审查差异。

**实施状态（2026-12-17）**　[`kvagent.prompts`](../../src/kvagent/prompts/README.md) 提供 `build_prompt(...) -> PromptSnapshot`、根目录 `AGENTS.md` 加载、Skills 清单过滤和四个英文模板；[`agent_core.agent.context`](../../src/agent_core/agent/context/) 提供可替换估算器、窗口预算、按完整工具批次 Compact、摘要更新、检查点与 usage 锚点。`agent_loop` 通过 `transform_context` 接入，并提供 `ContextPrepared` / `ContextCompacted` 事件与一次零输出超窗恢复；AI Layer 的 `ContextOverflowError` 只识别服务明确返回的超窗信号。离线与本地模型验证见 [Phase 2.8 验收记录](../acceptance/phase2-prompt-context.md)。**持久化检查点已接入**：`ContextManager` 支持可选 `commit_checkpoint` 与公开 `restore_checkpoint`；检查点额外记录覆盖原消息范围的摘要值，先持久化再替换内存状态并发出事件，恢复时校验前缀、范围、摘要值与工具批次边界，无效时回退完整历史并从数据库最大版本继续递增。实现与验证见 [Phase 4 验收记录](../acceptance/phase4-session-persistence.md)。

## 组装规则

| 顺序 | 来源与处理 |
|---|---|
| 1. 角色 | Coding 默认以 Pi 原文为底稿，只调整产品身份和实际能力。Research 使用单独的检索与引用指令 |
| 2. 工具、规则、文档 | 根据实际声明的工具收集 `promptSnippet` 和 `promptGuidelines`，按稳定顺序去重。只引用本项目存在的文档 |
| 3. 附加说明与项目指令 | 追加预设说明、受信工作区的上下文文件。保留来源路径和内容摘要 |
| 4. Skills | 预置可用技能的名称、描述和读取位置，匹配任务后通过获准的读取工具加载正文。没有读取能力时不宣告不可用的技能 |
| 5. 模型、工作目录和扩展段 | 使用实际模型身份和规范化路径。模型切换要重新计算受影响的前缀 |

区分 Pi 的三种定制语义。追加说明保留默认段。自定义开头替换默认角色、工具列表、规则和文档段，项目上下文等后续段仍可加入。完整替换直接使用给定文本。工具的实际可调用范围由工具注册表决定。

Research 预设默认用专门的角色文本搭配工具与规则段。它是一个独立默认模板，避免误用自定义开头而丢掉检索指导语。

## 前缀与版本

```text
AgentSpecVersion + 工具快照 + Skills 目录 + 项目上下文 + 模型信息
    → render_sections() → system_text + ordered_tool_schemas
    → canonicalize() → prefix_hash + lint_warnings
```

- 同一组已解析输入跨进程应产生相同内容。显式固定工具顺序、对象键顺序、编码和分隔方式，保留有语义的数组顺序。按实际发送的系统文本与工具定义计算摘要。
- 仅凭预设 ID 不能判断共享。工作目录、项目指令、模型模板和工具版本都可能不同。调度器按节点、模型与模板标识、前缀摘要分组。摘要相同只是复用候选，真实命中要看后端反馈。
- 固定会话的 Prompt 与工具快照。动态时间、任务输入和按需加载的技能正文放在后续消息。预览提示易变字段、工具清单过长或缺少读取工具等问题。
- Pi 兼容测试保留参考输入顺序。若运行时规范化改变顺序，另存差异用例，避免借助归一化掩盖语义变化。

## Compact 的最小闭环

切点 `k` 把历史分为需要摘要的前段和原样保留的后段。设 `start` 是上次检查点的 `covered_until`，首次为 0。本次把 `history[start:k]` 和旧摘要交给模型，保留 `history[k:]`。如果切点跨过了最新用户请求，还会把这条请求的文本补回。这样能保留用户给出的约束、近期代码和报错，也能避免把工具结果与对应调用拆开。

选点参考 [Pi 的 findProjectedCutPoint](https://github.com/earendil-works/pi/blob/a56b83d24fd53c77a2640c3e0680c3190661caa6/packages/coding-agent/src/core/compaction/compaction.ts#L791-L856)。本项目的 [`_choose_boundary`](../../src/agent_core/agent/context/compaction.py) 从末尾向前累计完整消息单元，优先保留跨过近期目标的单元。每个单元最多参与一次累计，切点选择随历史长度线性增长。摘要分段和模型推理另计。

### 从窗口预检到提交检查点

1. [`ContextManager.prepare`](../../src/agent_core/agent/context/manager.py) 估算当前投影。输入估算量超过可用输入预算 `B = context_window - reserved_output_tokens`，或图片数量超过 8 张、Base64 总量超过 16 MiB 时触发压缩。若服务明确报告超窗且还没有交付正文、推理或工具增量，同一轮也可强制压缩一次。系统文本、工具定义和当前用户请求的文本合计已经放不下时直接停止。
2. 从 `start` 开始，普通消息各占一个单元，助手的工具调用与该批全部结果共同占一个单元。仅覆盖无图的当前用户请求时跳过该切点，因为补回原文后没有移走内容。
3. 从 `B` 中扣除系统文本、工具定义和摘要预留 `min(summary_max_tokens, max(1, B // 4))`，得到保留原文的硬上限。先计入当前用户请求的文本。只有该请求留在原文尾部时才计入其图片。
4. [`keep_recent_tokens`](../../src/agent_core/agent/context/types.py) 默认为 `min(20000, B // 2)`，是近期原文的软目标。从最新单元向前累计，达到目标即停。若再加入一个单元会超过硬上限，保留已经累计的较短尾部。例如目标为 20,000，已保留 14,500，下一个工具批次有 9,000。硬上限允许时保留 23,500，否则保留 14,500。
5. 对选定的前段先预检一次完整摘要请求。放得下就调用一次模型，放不下再按下节规则滚动更新。摘要不带工具定义，省略隐藏推理，每条工具结果最多摘取前 2,000 个字符并标记截断。
6. 用实际生成的摘要重建主请求，校验工具配对和主请求预算。输入 token 有所减少，或原投影的图片超限已解除，才提交内存检查点。

例如原始历史为 `[用户请求, 助手调用 A 和 B, 结果 A, 结果 B]`。切在下标 1 会把用户请求补回，原文一条也没少。下标 2、3 会拆开工具批次。强制恢复时只能尝试下标 4，将整批调用与结果纳入摘要，下一次模型看到 `[摘要, 用户原文]`。若只有一条纯文本用户请求，无可压缩单元，直接停止，省去一次无效的摘要调用。

### 滚动摘要与超窗恢复

滚动更新参考 [OpenClaw 的 summarizeChunks](https://github.com/openclaw/openclaw/blob/v2026.7.35/src/agents/compaction.ts#L131-L186)。若待压缩历史依次为 A、B、C，且一次只能处理一个分段，数据流如下。

```text
首次压缩    summarize(A) → S1
后续分段    update(S1, B) → S2
最后一段    update(S2, C) → S3
主请求      系统与工具 + S3 + 用户原文及保留尾部
```

已有检查点时，第一段也用更新模板并传入原摘要。每次按实际模板、上一段生成的摘要、序列化消息和输出上限重新计算预算，通过扩大候选区间再二分，选出当前能容纳的最长连续前段。分段与主请求切点使用相同的完整单元，不能拆开工具批次。

本地预估可能偏低。如果服务端在零有效输出时明确报告摘要输入超窗，就将本段的单元数减半再试。若只剩一个单元仍放不下，或已收到有效输出后失败，则终止，保留旧检查点。每次处理要么推进游标，要么严格缩小候选区间，避免递归压缩和相同请求重放。

主请求每个逻辑 Turn 至多恢复一次。AI Layer 不会按 HTTP 状态重试明确的超窗错误，Core 也会拦截自定义策略原样返回的消息。摘要调用次数不占用 `max_turns`。

### 检查点与估算反馈

检查点记录 `version`、`summary`、`covered_until`、`prefix_hash`、`covered_digest`、`tokens_before`、`tokens_after` 和摘要调用的 `usage`。`covered_digest` 对覆盖范围内的原始消息计算，用于跨进程恢复时核对已提交历史。全部分段通过且投影校验成功后，注入的 `commit_checkpoint` 先完成持久化，再替换内存检查点并由 Loop 发出一次 `ContextCompacted`；写入失败、取消或摘要失败保留旧的内存检查点。若取消时数据库已提交新检查点，下次恢复使用已提交版本。用量按成功分段求和，任一段未报告的字段保留为 `None`。总耗时包含服务端拒绝的摘要请求。

最终摘要以带 `[Context summary of earlier conversation]` 标记的合成用户消息放在静态前缀之后。原始历史和 `AgentLoopResult.new_messages` 都不含合成消息。压缩失败或取消时保留原内存检查点和历史。

每轮每条 Turn 都经过 `PREPARING_CONTEXT`。Core 把历史、系统文本和工具定义的隔离快照及逻辑轮次、继续原因交给策略，策略返回消息投影和估算信息；Core 保留自己的系统文本与工具快照并再次校验。策略只能返回模型可见投影，不能修改已提交历史或校验器。

估算首次按系统文本、工具 Schema、消息与结构开销计算（默认每 3 个 UTF-8 字节约 1 token）。每张图片按尺寸策略估算一次（默认 `max(64, ceil(width / 32) * ceil(height / 32)) + 2`，也可传入固定保守预算或可调用的单图估算器），不按 base64 字符数估算。`openai-completions` 的批末附件方式额外计入工具结果占位、合成用户消息及逐图来源标注；`vllm-completions` 的内联工具图片只计原消息。最近一次响应携带的 `usage.input_tokens` 只在投影前缀仍匹配、静态前缀和检查点未变时作为锚点，下一轮按协议增量估算；实际用量已包含图片，不重复加图片成本。前缀中的图片摘要或字节变化、模型模板、前缀、压缩或历史改写都会使旧锚点或检查点失效；无法确认图文历史和估算策略一致时回退到完整当前输入估算。摘要调用的用量单独记在检查点与 `ContextCompacted` 事件中。

### 含图片消息的估算与压缩

- 纯文本估算和摘要格式保持原样。`UserMessage`、`ToolResultMessage` 的图片块按原始顺序和尺寸计入；同一尺寸不同压缩字节得到相同图片估算。
- 压缩仍以一条普通消息或一个完整工具批次为最小单元。传给摘要的是有序文本/图片块；用户和工具结果中的角色、工具名、状态及图片位置标注与图片块放在同一单元，工具结果文本继续截断到 2,000 字符。
- 被摘要覆盖的图片进入视觉摘要请求，提交检查点后从主请求投影移除。最新用户请求被覆盖时只补回文本。未被覆盖的消息继续保留原图，原始历史保持完整。
- `_summary_chunk` 同时检查真实块序列的 token、最多 8 张图片和 16 MiB base64 总量。整段放不下时按完整单元滚动更新；单个单元自身仍放不下时明确失败，不能拆开单元或丢图。
- 最终投影必须通过历史配对校验，同时满足窗口和两项图片上限。因图片超限触发的压缩即使没有降低估算 token，只要解除超限也可提交检查点。

发出 `ContextCompacted` 时携带轮次、原因、新版本、前缀摘要、压缩前后估算量、保留前缀估计、摘要耗时与用量，不包含摘要正文、完整 Prompt 或用户文件内容。调度器撤销旧历史的复用估计，只保留确认未变的前缀估计，下一轮重新估算；该事件不会直接释放 GPU 缓存。以上行为已按 [验收记录](../acceptance/phase2-prompt-context.md) 验证；检查点已由 [kvagent.store](../../src/kvagent/store/README.md) 与 [SessionManager](../../src/kvagent/runtime/README.md) 接入 SQLite，恢复校验与版本递增见 [Phase 4 验收](../acceptance/phase4-session-persistence.md)。后台预摘要、手动 Compact 与精确 tokenizer 仍在后续阶段。

首版仅做基本窗口触发。按水位压缩、预测压缩收益、主动调整块优先级属于[后续实验](06-admission.md)。

## 验收

逐段比较英文 Prompt 快照、工具增减、技能可见性、追加与替换行为。验证重复渲染稳定、切换工作区会区分前缀、压缩后无孤立工具结果且旧历史不会继续计入热缓存。

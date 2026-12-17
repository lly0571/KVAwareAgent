# 02 · Agent Core

[模块索引](../README.md) · [AI Layer](01-llm.md) · [上下文](03-context.md) · [工具](04-tools.md) · [会话运行时](05-runtime.md)

**设计决策**　用一个有轮次上限的异步循环驱动 Agent。代码顺序决定下一步，`AgentPhase` 供调用方观察当前工作，每个工具调用独立记录执行状态。应用在完整 Turn 边界提交历史。这样可以在一个函数里读完正常路径，也能说明断流、取消和进程崩溃各自会留下什么。

**实施范围**　[Agent Core 循环](../../src/agent_core/agent/README.md) 已覆盖流式回答、串行与安全分组并行的工具回填、轮次上限、截断、断流、取消与单次收尾。模型请求、工具参数和观察者快照相互隔离；[`read`/`grep` 与示例 CLI](04-tools.md) 已用本地 Chat 验收。**上下文管理已实现**：`transform_context` 接入、Prompt 快照与静态前缀、估算与窗口预算、Compact 检查点、一次零输出超窗恢复及 `ContextPrepared` / `ContextCompacted` 事件见 [上下文设计](03-context.md) 与 [Phase 2.8 验收](../acceptance/phase2-prompt-context.md)。**会话持久化已实现**：可选 `commit_turn` 在完整 Turn 边界等待应用提交，`tool_definitions` 将模型可见声明与实际执行表分离；SQLite 存储与恢复见 [会话运行时](05-runtime.md) 与 [Phase 4 验收](../acceptance/phase4-session-persistence.md)。KV 预算策略仍属于目标设计。

## 从一次调用看循环

用户要求查两个来源。模型先请求 `lookup(A)` 和 `lookup(B)`，B 先返回，A 超时。Agent 仍按 A、B 的顺序把错误和成功结果交给模型。模型可以在下一轮换一个来源，也可以用现有证据给出最终答复。

| 单位 | 边界 | 在例子中的含义 |
|---|---|---|
| Session | 同一会话的多次运行，共用预设版本、工具快照和历史 | 用户可以继续追问 |
| Run | 接受一次用户输入，直到完成、达到上限、失败或取消 | 本次查证 |
| Turn | 一次逻辑模型调用及其整批工具结果，最终回答也是一轮 | 并行查询两个来源共占一轮，随后回答再占一轮 |
| Attempt | 一次实际模型请求 | 连接失败后重试仍属于同一轮，摘要请求另记为辅助调用 |

每个 Turn 开始前检查 `max_turns`。进入最后一轮后仍处理完整响应。若模型给出最终答案，运行正常完成。若模型请求工具，执行并提交整批结果，再以 `MAX_TURNS` 停止，不追加一次隐含的总结请求。把工具错误交给模型纠错会开启新一轮。

```mermaid
flowchart TD
    A[接受输入] --> B{还有轮次预算}
    B -->|否| M[MAX_TURNS]
    B -->|是| C[PREPARING_CONTEXT]
    C -->|上下文可用| D[GENERATING]
    C -->|无法满足窗口限制| E[ERROR]
    D -->|确认超窗且可恢复| R[CONTEXT_RECOVERY]
    R -->|同一轮至多一次| C
    D -->|不可恢复错误| E
    D -->|完整工具请求| T[EXECUTING_TOOLS]
    T --> U[按原顺序提交整批结果]
    U --> B
    D -->|最终回答| F[提交回答并返回 COMPLETED]
```

图中省略了各阶段共有的取消和清理路径。提交失败立即终止运行，不能基于尚未提交的结果进入下一轮。

## 为什么选循环

| 方案 | 好处 | 在这里的代价 |
|---|---|---|
| 只用局部变量的循环 | 最短路径容易跟踪 | 应用需要从事件反推正在生成、准备上下文还是等待工具 |
| **顺序循环 + 显式阶段** | 正常路径集中，阶段和结束原因可直接观察，少数恢复分支可单独测试 | 必须在工作开始和结束时同步维护阶段 |
| 按状态分派的 FSM | 多个入口、暂停审批、跨进程续跑时，合法转移容易集中审查 | 固定路径会分散到多个处理器，仍需另外解决持久化和工具副作用 |

当前只有工具续轮和有界上下文恢复需要回到推理前。若将来要从任意阶段等待审批后跨进程恢复，再评估显式 FSM。单独保存一个阶段无法判断崩溃前的外部写入是否已生效。

### 两层状态

| AgentPhase | 进入后做什么 | 推理资源 |
|---|---|---|
| `IDLE` | 等待输入，或已完成清理 | 无 |
| `PREPARING_CONTEXT` | 从已提交历史构造本轮输入，估算输入和输出预留，按策略裁剪或压缩，生成 `Context` | 不持有主请求租约，摘要调用单独申请 |
| `GENERATING` | 调用 `stream_fn`，消费增量和终止消息，关闭流 | 直连时无调度器。接入路由后由运行时区分排队和已获得租约 |
| `EXECUTING_TOOLS` | 校验整批请求，执行工具并收集结果 | 已释放主请求租约 |

`PREPARING_CONTEXT` 每轮都经过。短对话通常只需组装消息，长会话可能要等待摘要模型。将其单列能分开测量上下文准备耗时、准入等待和模型推理耗时。

每个调用用原始索引和调用 ID 定位，独立维护 `PENDING → RUNNING → SUCCEEDED / FAILED / CANCELLED`。校验失败可直接从 `PENDING` 进入 `FAILED`，未启动的调用也可取消。批内某个调用失败时，Agent 仍在 `EXECUTING_TOOLS`，等待其余调用结束。

另记两个原因，避免把每种错误展开为新的阶段。

- `ContinueReason` 解释本次为何准备上下文。`INITIAL` 表示首次进入，`TOOL_RESULTS` 表示新一轮，`CONTEXT_RECOVERY` 表示同一轮更换上下文后再试。
- `RunStopReason` 记录运行结局，取 `COMPLETED / MAX_TURNS / CANCELLED / ERROR`。与 [AI Layer 的 StopReason](../../src/agent_core/ai/types.py) 分开，例如模型以 `tool_calls` 停止时，Agent 通常还要继续。

## 代码边界

在 `src/agent_core/agent/` 实现。当前提供 `agent_loop(messages, *, stream_fn, tools=(), tool_definitions=None, system=None, max_turns=15, max_tool_concurrency=4, tool_timeout_s=300.0, on_event=None, transform_context=None, commit_turn=None)`，内部提取流消费与工具执行函数。需要跨运行管理状态时由 `kvagent.runtime.SessionManager` 在外层持有；Core 仍可独立使用。调用方传入包含本轮输入的历史，循环在自己的副本上运行，返回新增的完整消息、轮数、结束原因与末轮助手消息。传入 `tool_definitions` 时，系统文本旁的模型声明与上下文估算固定使用这些定义，`tools` 只提供可执行函数；声明存在但没有执行器的调用回填不可用错误，声明外的新工具不会被执行。`commit_turn` 在最终回答、正常工具批次与截断错误回填三个分支统一接收隔离副本的 `TurnCommit`，成功后才追加内存历史，失败立即以 `ERROR` 停止且不进入下一轮。

| 边界 | Core 负责 | 应用负责 |
|---|---|---|
| `stream_fn(context, options)` | 消费 [StreamEvent](../../src/agent_core/ai/events.py)，按终止事件判断响应是否完整 | 最小用法注入 [client.bind(chat_ref)](../../src/agent_core/ai/client.py)，之后可替换为带会话、准入和租约结算的流函数 |
| `AgentTool` | 使用 `ToolDefinition` 校验参数，调度异步执行，生成 `ToolResultMessage`；`execute` 返回 `InputContent`（字符串或有序文本/图片块） | 提供获准的 [Research、Coding 或 MCP 工具](04-tools.md)、权限检查和资源清理 |
| `transform_context` | 默认保留历史，调用策略后将消息转换为模型输入 | 提供上下文策略、稳定的系统提示与工具快照、预算信息和压缩检查点 |
| 完整 Turn 提交 | 等待提交成功后更新可见历史，默认只保存在内存；注入 `commit_turn` 时失败立即停止 | 需要持久化时注入提交函数，应用侧的 SessionStore 负责 SQLite 短事务 |

媒体写稿助手可直接注入检索、核验工具和模型。KVAwareAgent 通过 SessionManager 绑定预设、路由和持久化。Core 不导入 Router、SQLite、Daemon、MCP 客户端或 UI。静态前缀沿用 [AI Layer 的确定性序列化](../../src/agent_core/ai/utils/serialize.py)，不注入动态时间或随机 ID。

## 流式输出、工具与失败处理

**先展示增量，收到完整响应后才允许执行工具。** 调用方可用轻量回调消费文本增量。推理文本通过 `ThinkingStart / ThinkingDelta / ThinkingEnd` 按流中顺序转发，供 CLI 等界面按需展示；它不是模型请求的一部分，也不改变 reasoning 配置。终止消息不再重播已经流式转发的推理；断流或取消不补造结束事件。`ToolCallEnd` 只表示单个调用的参数已完成解析，后续流仍可能失败。即便提前执行能缩短延迟，工具副作用也可能无法撤销。等待终止事件还可以让工具执行和推理租约明确分离。

| 输入或故障 | 循环如何处理 |
|---|---|
| `StreamDone`，正常 `stop` 且无调用 | 以终止消息为准，提交一次完整回答，保留用量 |
| `StreamDone`，`tool_calls` 且有调用 | 先关闭流，再校验整批 ID 非空且唯一。ID 缺失、重复或停止原因与内容矛盾时，整批零执行并报告协议错误 |
| 工具未知、`parse_error`、Schema 不符或权限拒绝 | 不执行该项，按原 ID 回填 `is_error=True`，允许其他合法调用继续 |
| 单项执行异常或超时 | 记录失败并回填错误，保留同批成功结果，交给模型决定是否换方案 |
| `length` 且含工具 | 整批零执行。能可靠配对时逐项回填截断错误，否则终止。纯文本截断或内容过滤按未完成处理 |
| 网络失败、限流或服务异常 | 同一请求只由一层重试。直连由 AI Layer 处理，Router 接管时使用 `stream_once`。失败到达 Core 后按 `StreamError` 收尾，确认超窗时走下节的恢复路径 |
| 断流或畸形响应 | 保留错误携带的 `partial_message` 供展示和诊断，不写入可重放历史，不执行其中的调用。已交付有效增量后禁止自动重放 |

工具结果可以包含文本和图片块。Core 与事件只传递这些原始块：图片身份由 `tool_call_id` 和原调用顺序决定，并行工具即使逆序完成也按请求顺序回填；非法输出不再用 `str(output)` 兜底，而是按原调用 ID 回填受控工具错误。截断的调用整批不执行，取消的批次不提交；这些规则与图片块无关。

### 并行的边界

当前已实现安全分组并行。工具声明 `concurrency_safe`，未声明时（默认 `False`）独占执行。按原顺序把连续的安全调用分组，组内用 `max_tool_concurrency`（默认 4）限制并发，独占调用等待前组结束并阻止后组提前启动。首批声明安全的只有只读的 `read`、`grep`、`web_search`、`web_fetch`；写入、编辑和 Shell 保持独占。工具实现仍需保护跨会话共享资源。

```text
请求顺序    read(A)    read(B)    edit(A)    read(C)
执行分组    [read(A), read(B)] → [edit(A)] → [read(C)]
完成顺序    B → A → edit(A) → C
回填顺序    A → B → edit(A) → C
```

按请求顺序收集成功和错误结果。若并行子任务单独被取消，立即停止派发，取消并等待同组其他任务，不再启动后续独占调用。整批收齐后才追加助手消息和工具结果，符合 [validate_history](../../src/agent_core/ai/utils/serialize.py) 对原始 ID 和顺序的要求。每个调用保持独立，不做合并。

### 取消与收尾

取消可以发生在准备上下文、准入排队、读取模型流或执行工具期间。撤销待处理的申请，关闭活动流，在清理路径释放租约，停止派发工具并取消、等待已启动的子任务。已发生的外部写入可能无法撤销。未完成的工具批次不进入可重放历史。

外部任务取消时记录 `CANCELLED` 后继续传播 `CancelledError`，不要把取消包装成工具错误交给模型。清理后回到 `IDLE`，每次运行只发一次 [RunEnd](../../src/agent_core/agent/events.py)。当前 `on_event` 直接接收有序通知，通用订阅机制后置。

## 上下文管理与恢复

[上下文策略](03-context.md) 决定保留哪些消息，[调度器](06-admission.md) 决定请求何时可以进入节点。Core 只在轮次边界应用策略，并在确认超窗时允许一次受限恢复。

| CompactionTrigger | 判断依据 | 对循环的影响 |
|---|---|---|
| `WINDOW_PRESSURE` | 预计输入加输出预留接近或超过模型窗口预算 | 请求前主动处理，继续本轮 |
| `CONTEXT_OVERFLOW` | 服务明确拒绝了过长输入，且还没有交付有效增量 | 关闭失败流，释放租约，以 `CONTEXT_RECOVERY` 回到本轮准备阶段 |
| `KV_PRESSURE` | 后续调度实验中，当前节点的可用预算不足，等待与压缩有不同代价 | 由应用评估是否值得压缩，更新预算后重新准入 |
| `MANUAL` | 用户明确要求整理历史 | 在完整轮次边界执行 |

超窗恢复已接入：AI Layer 的 `ContextOverflowError` 在 HTTP 与 SSE 错误路径只识别明确的上下文长度错误（如 `context_length_exceeded`、vLLM 的 `prompt is too long` / `maximum context length`），不可自动重试。通用 HTTP 400、输出截断或暂时缺少 KV 配额仍走原路径。

**恢复上限**　每个 Turn 至多恢复一次。压缩必须保留静态前缀和完整的工具请求与结果，原始历史继续保存。仅在输入确实缩短且重新估算可容纳时重发。摘要失败保留旧历史，仍超窗则终止。摘要调用独立申请资源，计入耗时和成本，禁止递归压缩。

**KV 预算取舍**　一条长请求可能符合模型窗口，但与其他活跃会话共享 GPU 时会超出节点预算。优先比较等待与压缩的代价，包括摘要开销、前缀失效后的重算和潜在质量损失。压缩后更新上下文版本和复用估计，不能据此认定 GPU 已释放旧块。单卡实验分别测任务正确率、有效吞吐、长任务等待和短上下文命中率。

**后续研究**　可评估针对特定 KV 预算的轻量工具合并。当前不设计合并算法、不增加接口，也不改变调用 ID、执行次数或逐项回填语义。跨进程的已提交历史加载与检查点恢复已由 [SessionManager](05-runtime.md) 接入；Core 本身仍不访问数据库。

## 会话持久化与恢复

应用先保存用户输入。每次逻辑模型调用结束后，将助手消息、全部工具结果和轮次元数据作为一个单元写入 [SQLite](05-runtime.md)。最终回答没有工具结果。事务内不等待模型或工具，也不逐 Token 落库。

| 进程退出位置 | 再次打开会话时可见的内容 |
|---|---|
| 推理流中途 | 已保存的输入和此前完整轮次。再次生成时从完整历史发起新请求，不续写半条响应 |
| 并行工具执行中，或外部写入成功但提交前 | 可能丢失当前一轮，外部副作用可能已发生。标记运行中断，不自动重放未知结果的写操作 |
| 整批提交后、下一轮开始前 | 助手调用和所有结果都可见，继续对话时无需重复执行该批工具 |

接受极端情况下丢失一个未提交 Turn，换取清晰的事务边界。首版支持加载历史和显式继续，不承诺自动恢复协程执行位置、逐工具续跑或外部副作用恰好发生一次。

## 参考实现与取舍

| 参考 | 采纳的思路 | 本项目的选择 |
|---|---|---|
| [Pi · a56b83d2](https://github.com/earendil-works/pi/blob/a56b83d24fd53c77a2640c3e0680c3190661caa6/packages/agent/src/agent-loop.ts#L172-L326)、[Qwen-Agent](https://github.com/QwenLM/Qwen-Agent/blob/main/qwen_agent/agents/fncall_agent.py#L66) | 顺序循环、流式消息和工具续轮 | 沿用 Pi 的工具与上下文扩展点，首轮省去处理插话和追加的外层循环 |
| [verl ToolAgentLoop](https://github.com/verl-project/verl/blob/83816aee7ad72948b27841aff0115c50c3f2b14a/verl/experimental/agent_loop/tool_agent_loop.py#L159-L169) | 明确生成和工具处理阶段 | 保留阶段可见性，暂不按状态分派处理函数 |
| [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/running_agents/#the-agent-loop) | 区分最终回答、工具续轮和下一步决策 | 单 Agent 先明确继续与终止原因，暂缓 Handoff |
| [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/agent-loop) 与 Claude Code 2.1.88 | 按并发安全性调度工具。该版 CLI 的循环还单独记录继续原因 | 等待完整流终止后执行工具，按请求顺序回填 |
| [LangChain v1 / LangGraph](https://docs.langchain.com/oss/python/langgraph/persistence) | 显式状态与持久化检查点 | 只在完整轮次提交消息，不引入图执行引擎 |
| [OpenCode](https://opencode.ai/docs/compaction) | 自动压缩和后台摘要的延迟取舍 | 先验证按需压缩，避免为未使用的摘要预付推理开销 |
| [Hermes](https://github.com/NousResearch/hermes-agent/blob/e5eb6b36fe78eb012cefd1f5f436cd458411b8b3/agent/turn_preflight.py)、[DSH](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/subsystems/compaction.md) | 区分请求前压力和请求后超窗 | 另行评估共享 GPU 的 KV 压力，保持上下文策略可替换 |

## 分步验收

1. **最小闭环**。用 [Faux](../../src/agent_core/ai/providers/faux.py) 和工具桩验证首个增量早于终止消息、第二次请求含原 ID 和工具结果、最后一轮成功与耗尽预算的区别。再用本地 Chat 跑通一次工具调用和最终回答。
2. **错误与取消**。覆盖非法参数后模型纠错、重复 ID、截断和 `ToolCallEnd` 后断流。后三种场景工具执行次数为零。外部取消正在读取的任务，验证流关闭、租约释放和单次收尾。
3. **并行工具（已完成）**。用可阻塞的工具桩验证安全调用确实重叠、独占调用不重叠、单项失败不丢失其他结果、乱序完成仍按序回填、取消无残留任务并只发一次 `RunEnd`，见 [test_parallel.py](../../tests/agent/test_parallel.py)。工具开始前主请求租约已释放。
4. **上下文与会话**。验证主动压缩、一次超窗恢复、连续超窗终止和取消摘要。用临时 SQLite 在提交前后模拟中断，重新加载的历史必须通过配对检查。直连用例无需安装 SQLite 运行时依赖或启动 Daemon。

后续再提供工具前后钩子、FIFO 输入队列、`steer`、`follow_up` 和通用事件订阅。插话等待当前工具批次配齐，在下次推理前消费。追加消息等循环自然结束后消费。对照 Pi 的脚本化轨迹验证消费时机、事件顺序和权限拒绝时零执行。

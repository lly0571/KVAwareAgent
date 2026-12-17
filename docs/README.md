# KVAwareAgent 模块设计

KVAwareAgent 是面向个人自托管推理的 Python Agent 运行时。用户可以在 CLI 中让 Agent 检索证据、回答多跳问题或修改代码，也可以把它交给外部 Agent 调用。多个会话共用一台推理服务器时，运行时根据上下文大小、工具等待和引擎负载决定下一轮何时执行、交给哪个节点。

**首个要验证的问题**是，在同一张卡上混跑短问答和长检索任务，能否比调优过的固定并发上限每小时多完成一些正确任务，同时控制长任务的等待时间？短上下文的前缀命中率是否提高，单独测量。

## 从哪里读起

| 模块 | 负责的决定 |
|---|---|
| [01 · AI Layer 与模型调用](modules/01-llm.md) | 如何选择 Provider 与模型、配置 reasoning、图片能力，以及调用 Chat、Embedding、Rerank 和 Decision（已实现，见 [Phase 1 验收记录](acceptance/phase1-ai-layer.md) 与 [多模态验收记录](acceptance/phase3-multimodal.md)）。ASR 与 TTS 后置 |
| [02 · Agent Core](modules/02-agent-core.md) | [已实现的循环](../src/agent_core/agent/README.md)如何处理流式输出、工具回填、取消、安全分组并行、一次超窗恢复、`commit_turn` 完整轮次提交与 `tool_definitions` 声明/执行分离 |
| [03 · Prompt 与上下文](modules/03-context.md) | 已实现的[分段 Prompt](../src/kvagent/prompts/README.md)、项目指令、稳定前缀、估算预算与 Compact 检查点，含图片估算、含图摘要单元及持久化检查点提交/恢复校验 |
| [04 · 工具与 MCP](modules/04-tools.md) | 已实现工作区 `read / grep / write / edit / bash` 与 Research `web_search / web_fetch`、`read` 的文本分页和图片分支、[Skills 发现与 `read_skill`](../src/kvagent/tools/skills/discovery.py)、显式配置的 Streamable HTTP MCP 工具（见 [Phase 3 验收记录](acceptance/phase3-skills-mcp.md)）；恢复会话时固定旧声明并重新绑定当前授权执行表；MCP 客户端池后置 |
| [05 · 会话与 SQLite](modules/05-runtime.md) | 已实现的进程内 [SessionManager](../src/kvagent/runtime/README.md) 与 [SQLite 存储](../src/kvagent/store/README.md)：不可变快照、完整 Turn 短事务、进程内会话互斥、取消/关闭、中断恢复、模型双重授权与跨进程检查点（见 [Phase 4 验收记录](acceptance/phase4-session-persistence.md)）。常驻 Daemon、调度与跨进程主动取消后置 |
| [06 · 单卡 KV 准入](modules/06-admission.md) | 怎样根据负载动态调整并发，如何处理等待、误差与过载 |
| [07 · 节点与云端路由](modules/07-routing.md) | 多节点如何选择，何时允许外溢，如何约束费用与配额。已实现的[轮次级前缀哈希与节点索引](../src/kvagent/router/README.md) 只记录预测，不参与排序或准入 |
| [08 · CLI、WebUI 与外部接入](modules/08-interfaces.md) | 不同入口如何共享会话、指令和事件 |
| [09 · 可观测性与评测](modules/09-evaluation.md) | 如何验证 Pi 行为、Agent 质量和调度收益 |

## 一次检索任务如何运行

```mermaid
flowchart TD
    A["CLI / WebUI / ACP / MCP / OpenAI 兼容入口"] --> B["Daemon · SessionManager"]
    B --> C["Registry · 解析版本及 Prompt"]
    B --> D["Agent Core"]
    B --> E["SQLite · 会话与消息"]
    D --> F["检索 / 编程 / MCP 工具"]
    F -->|工具结果| D
    D -->|注入的 stream_fn| G["Router · 准入与节点选择"]
    B -->|会话生命周期| G
    G --> H["LLM Provider"]
    H --> I["本地推理或获准的云服务"]
    I -->|指标与用量| G
    B --> J["Trace · 任务与工具事件"]
    G --> J
    J --> K["评测报告"]
```

例如，用户要求查证一个涉及两份资料的问题。运行时固定 Research Agent 的配置和可用工具。模型第一次请求搜索，流结束后释放推理租约，Agent 等待搜索结果。此时调度器可以接纳别的短任务。检索结果回来后，原会话带着新增内容重新申请推理，直至提交带证据的答案。评测同时检查答案、证据和从提交到结束的耗时。

这里的多 Agent 首先指多个独立会话共享调度器。外部宿主可以委派子任务。自主拆解任务、角色协商等编排能力不在首版范围。

## 模块边界与验证

- **最小运行路径**。先用示例 CLI 在进程内运行一个 Agent，直连一个 Chat 模型。上图展示后续多个客户端共享 Daemon 的架构。具体交付顺序见[项目首页](../README.md)。
- **可独立复用**。AI Layer 和 Agent Core 可以脱离 Daemon 运行。应用通过工具协议和流函数接入领域能力。Core 不导入路由、数据库或前端模块。
- **配置可追溯**。创建会话时固定预设版本和工具清单。修改序列化或上下文策略时，用请求快照检查前缀变化。
- **调度可检验**。首轮实验只读引擎指标。队列等待有上限，任务取消后释放租约。调度策略变更以相同负载的 trace 对照验证，模拟与真机结果分开报告。
- **后续实验**。根据实测瓶颈决定是否引入 KV Events、Connector 或 KV 感知压缩。

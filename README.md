# KVAwareAgent

面向自托管推理的 Python Agent 运行时，探索如何在有限的 GPU KV Cache 下并发执行多轮工具任务。

**当前进度 · Phase 4 会话持久化首版**　基础工具、上下文管理、多模态与 Skills/MCP 已落地。[Agent Core](src/agent_core/agent/README.md) 支持 `concurrency_safe` 安全分组并行、可注入的 `transform_context` 与完整 Turn 提交回调；[SessionManager](src/kvagent/runtime/README.md) 与 [SQLite 存储](src/kvagent/store/README.md) 支持重启后查看和追问、进程内取消、关闭与中断恢复，[示例 CLI](examples/minimal_agent.py) 默认落库并支持 `--ephemeral / --list-sessions / --show-session / --resume / --close-session`。验收见 [Phase 4 记录](docs/acceptance/phase4-session-persistence.md)；历史阶段见 [基础工具](docs/acceptance/phase2-basic-tools.md)、[Prompt 与上下文管理](docs/acceptance/phase2-prompt-context.md)、[多模态](docs/acceptance/phase3-multimodal.md) 与 [Skills/MCP](docs/acceptance/phase3-skills-mcp.md)。

每个数据库同一时间只支持一个 Manager。使用同一库的 CLI 命令请依次执行。旧开发库请通过 `--session-db` 换用新路径。工具执行默认限时 300 秒，可用 `--tool-timeout` 调整。临时会话访问云端同样需要 `--allow-cloud`。

| 里程碑 | 状态与证据 |
|---|---|
| AI Layer | 已完成 Chat、Embedding、Rerank、Decision 和 Faux。[四类模型的本机验收](docs/acceptance/phase1-ai-layer.md)覆盖模型接口 |
| Agent Loop | 已合入 `44fdae9` 并支持安全分组并行。[循环](tests/agent/test_loop.py) 36 项与[并行调度](tests/agent/test_parallel.py) 11 项离线用例覆盖流式回答、工具回填、轮次限制、错误与取消、事件快照、历史隔离和独占边界 |
| 基础工具与 CLI | **已实现**。[151 个工具用例](tests/tools)与 [16 个 CLI 用例](tests/agent/test_cli.py)离线通过。本地 Chat [read/grep 验收](tests/integration/test_agent_read.py)通过，Tavily 在线验收需显式开启（[记录](docs/acceptance/phase2-basic-tools.md)） |
| Prompt 与上下文管理 | **已实现**。分段 Prompt 与静态前缀、`AGENTS.md`、Token 估算与窗口预算、Compact 与内存检查点、一次超窗恢复、CLI 预算参数与上下文事件见[验收记录](docs/acceptance/phase2-prompt-context.md)。本地 Chat 小预算下读文件、触发压缩并通过摘要答对随机事实 |
| 多模态输入 | **已实现**。`TextContent / ImageContent` 与 `InputContent`、`vllm-completions` / `openai-completions` 工具图片发送方式、`supports_images` 显式能力、图片尺寸估算与含图摘要检查点、工作区 `read` 图片与安全 CLI 概况见[验收记录](docs/acceptance/phase3-multimodal.md) |
| Skills 与 MCP | **已实现**。自动发现标准 Skill 目录，通过 `read_skill` 按需加载文档，用 `--mcp-config` 显式接入 Streamable HTTP 服务。本地模型已按技能指引调用获准的 MCP 工具并返回随机查询结果，见[验收记录](docs/acceptance/phase3-skills-mcp.md) |
| 会话持久化 | **首版已实现**。进程内 `SessionManager`、SQLite 历史/检查点/图片快照、进程内会话互斥与取消/关闭/中断恢复、云端模型双重授权、恢复时固定 Prompt 与工具声明并重新绑定执行权限，CLI 默认持久化与临时模式见[验收记录](docs/acceptance/phase4-session-persistence.md)。本地模型联合验收未在本轮运行 |

## 为什么做这个项目

一个 Agent 在读取网页时暂停推理，另一个 Agent 此时要处理一段很长的输入。如果马上放行，前一个会话回来时可能需要重新计算历史上下文。如果一直保留预算，GPU 又可能长时间空闲。

在一次 [Hermes 单卡运行记录](docs/MOTIVATION.md)中，推理服务仍返回 HTTP 200，但等待队列已经积压，GPU KV 使用率一度达到 100%。这引出了一个可以验证的问题。

**同一张卡混跑短问答和长检索时，根据上下文长度与工具等待状态动态放行，能否比调优后的固定并发上限每小时完成更多正确任务？**

## 开发顺序

| 阶段 | 交付与验证 |
|---|---|
| 1 · AI Layer（已完成） | [代码结构与 API](src/agent_core/ai/README.md) · [模块设计](docs/modules/01-llm.md) · [验收记录](docs/acceptance/phase1-ai-layer.md)。支持 Chat、Embedding、Rerank、System One Decision 与离线 Faux，示例见 [模型配置](examples/models.yaml) |
| 2 · 最小 Agent（已完成） | [Agent Core](docs/modules/02-agent-core.md)、[工作区与 Research 工具](docs/modules/04-tools.md)、并行工具和[示例 CLI](examples/minimal_agent.py)已接入本地 Chat；验收见[记录](docs/acceptance/phase2-basic-tools.md) |
| 3 · 可复用内核 | [Prompt 与上下文管理](docs/modules/03-context.md)以及 [Skills、MCP](docs/modules/04-tools.md) 已通过本地模型验收，后续完善会话持久化 |
| 4 · 运行时与基线 | [Session、SQLite](docs/modules/05-runtime.md) 首版已实现并记录[验收](docs/acceptance/phase4-session-persistence.md)；评测数据集与基线见 [评测设计](docs/modules/09-evaluation.md) |
| 5 · 单卡调度 | 对比直通、固定并发、水位限流、token 预算和 [Agent 感知准入](docs/modules/06-admission.md)，单独报告短会话的缓存命中率 |
| 6 · 扩展接入 | 在单卡实验之后增加 [跨节点路由](docs/modules/07-routing.md)、可选云端和 [WebUI、ACP、MCP 导出](docs/modules/08-interfaces.md) |

[架构与模块索引](docs/README.md) · [对照实验与指标口径](docs/modules/09-evaluation.md)

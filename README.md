# KVAwareAgent

面向自托管推理的 Python Agent 运行时，探索如何在有限的 GPU KV Cache 下并发执行多轮工具任务。

**当前进度 · Phase 2**　基础工具与上下文管理分步计划已落地。[Agent Core](src/agent_core/agent/README.md) 支持 `concurrency_safe` 安全分组并行与可注入的 `transform_context`；Coding 工具 `read / grep / write / edit / bash` 与 Research 工具 `web_search / web_fetch` 位于 `src/kvagent/tools/`；[Prompt 组装与项目指令](src/kvagent/prompts/README.md)、Token 估算、窗口预算、Compact 检查点与一次零输出超窗恢复已实现；[示例 CLI](examples/minimal_agent.py) 支持显式上下文预算与本地 Chat 真实工具调用。验收见 [基础工具](docs/acceptance/phase2-basic-tools.md) 与 [Prompt 与上下文管理](docs/acceptance/phase2-prompt-context.md)。图片输入与工作区 `read` 图片分支已接入 AI Layer、上下文管理和 CLI，需可选 `vision` 依赖（Pillow），见 [多模态验收](docs/acceptance/phase3-multimodal.md)。

| 里程碑 | 状态与证据 |
|---|---|
| AI Layer | 已完成 Chat、Embedding、Rerank、Decision 和 Faux。[四类模型的本机验收](docs/acceptance/phase1-ai-layer.md)覆盖模型接口 |
| Agent Loop | 已合入 `44fdae9` 并支持安全分组并行。[循环](tests/agent/test_loop.py) 36 项与[并行调度](tests/agent/test_parallel.py) 11 项离线用例覆盖流式回答、工具回填、轮次限制、错误与取消、事件快照、历史隔离和独占边界 |
| 基础工具与 CLI | **已实现**。[151 个工具用例](tests/tools)与 [16 个 CLI 用例](tests/agent/test_cli.py)离线通过。本地 Chat [read/grep 验收](tests/integration/test_agent_read.py)通过，Tavily 在线验收需显式开启（[记录](docs/acceptance/phase2-basic-tools.md)） |
| Prompt 与上下文管理 | **已实现**。分段 Prompt 与静态前缀、`AGENTS.md`、Token 估算与窗口预算、Compact 与内存检查点、一次超窗恢复、CLI 预算参数与上下文事件见[验收记录](docs/acceptance/phase2-prompt-context.md)。本地 Chat 小预算下读文件、触发压缩并通过摘要答对随机事实 |
| 多模态输入 | **已实现**。`TextContent / ImageContent` 与 `InputContent`、`vllm-completions` / `openai-completions` 工具图片发送方式、`supports_images` 显式能力、图片尺寸估算与含图摘要检查点、工作区 `read` 图片与安全 CLI 概况见[验收记录](docs/acceptance/phase3-multimodal.md) |
| Skills 与 MCP | **已实现**。自动发现标准 Skill 目录，通过 `read_skill` 按需加载文档，用 `--mcp-config` 显式接入 Streamable HTTP 服务。本地模型已按技能指引调用获准的 MCP 工具并返回随机查询结果，见[验收记录](docs/acceptance/phase3-skills-mcp.md) |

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
| 4 · 运行时与基线 | 增加 [Session、SQLite](docs/modules/05-runtime.md) 和执行轨迹，在固定语料上测量任务质量、吞吐与长任务延迟 |
| 5 · 单卡调度 | 对比直通、固定并发、水位限流、token 预算和 [Agent 感知准入](docs/modules/06-admission.md)，单独报告短会话的缓存命中率 |
| 6 · 扩展接入 | 在单卡实验之后增加 [跨节点路由](docs/modules/07-routing.md)、可选云端和 [WebUI、ACP、MCP 导出](docs/modules/08-interfaces.md) |

[架构与模块索引](docs/README.md) · [对照实验与指标口径](docs/modules/09-evaluation.md)

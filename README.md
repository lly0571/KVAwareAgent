# KVAwareAgent

面向自托管推理的 Python Agent 运行时，探索如何在有限的 GPU KV Cache 下并发执行多轮工具任务。

**当前进度 · Phase 2**　基础工具分步计划已落地。[Agent Core](src/agent_core/agent/README.md) 支持 `concurrency_safe` 安全分组并行；Coding 工具 `read / grep / write / edit / bash` 与 Research 工具 `web_search / web_fetch` 位于 `src/kvagent/tools/`；[示例 CLI](examples/minimal_agent.py) 已用本地 Chat 跑通真实工具调用。离线与本地模型结果见 [Phase 2 基础工具验收记录](docs/acceptance/phase2-basic-tools.md)。

| 里程碑 | 状态与证据 |
|---|---|
| AI Layer | 已完成 Chat、Embedding、Rerank、Decision 和 Faux。[四类模型的本机验收](docs/acceptance/phase1-ai-layer.md)覆盖模型接口 |
| Agent Loop | 已合入 `44fdae9` 并支持安全分组并行。[循环](tests/agent/test_loop.py) 36 项与[并行调度](tests/agent/test_parallel.py) 11 项离线用例覆盖流式回答、工具回填、轮次限制、错误与取消、事件快照、历史隔离和独占边界 |
| 基础工具与 CLI | **已实现**。[151 个工具用例](tests/tools)与 [16 个 CLI 用例](tests/agent/test_cli.py)离线通过。本地 Chat [read/grep 验收](tests/integration/test_agent_read.py)通过，Tavily 在线验收需显式开启（[记录](docs/acceptance/phase2-basic-tools.md)） |

## 为什么做这个项目

一个 Agent 在读取网页时暂停推理，另一个 Agent 此时要处理一段很长的输入。如果马上放行，前一个会话回来时可能需要重新计算历史上下文。如果一直保留预算，GPU 又可能长时间空闲。

在一次 [Hermes 单卡运行记录](docs/MOTIVATION.md)中，推理服务仍返回 HTTP 200，但等待队列已经积压，GPU KV 使用率一度达到 100%。这引出了一个可以验证的问题。

**同一张卡混跑短问答和长检索时，根据上下文长度与工具等待状态动态放行，能否比调优后的固定并发上限每小时完成更多正确任务？**

## 开发顺序

| 阶段 | 交付与验证 |
|---|---|
| 1 · AI Layer（已完成） | [代码结构与 API](src/agent_core/ai/README.md) · [模块设计](docs/modules/01-llm.md) · [验收记录](docs/acceptance/phase1-ai-layer.md)。支持 Chat、Embedding、Rerank、System One Decision 与离线 Faux，示例见 [模型配置](examples/models.yaml) |
| 2 · 最小 Agent（已完成） | [Agent Core](docs/modules/02-agent-core.md)、[工作区与 Research 工具](docs/modules/04-tools.md)、并行工具和[示例 CLI](examples/minimal_agent.py)已接入本地 Chat；验收见[记录](docs/acceptance/phase2-basic-tools.md) |
| 3 · 可复用内核 | 继续 [Prompt 与上下文管理](docs/modules/03-context.md)、Skills 与 MCP，完善检索和编程体验；用第二个应用验证内核可独立使用 |
| 4 · 运行时与基线 | 增加 [Session、SQLite](docs/modules/05-runtime.md) 和执行轨迹，在固定语料上测量任务质量、吞吐与长任务延迟 |
| 5 · 单卡调度 | 对比直通、固定并发、水位限流、token 预算和 [Agent 感知准入](docs/modules/06-admission.md)，单独报告短会话的缓存命中率 |
| 6 · 扩展接入 | 在单卡实验之后增加 [跨节点路由](docs/modules/07-routing.md)、可选云端和 [WebUI、ACP、MCP 导出](docs/modules/08-interfaces.md) |

[架构与模块索引](docs/README.md) · [对照实验与指标口径](docs/modules/09-evaluation.md)

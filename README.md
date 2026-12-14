# KVAwareAgent

面向自托管推理的 Python Agent 运行时，探索如何在有限的 GPU KV Cache 下并发执行多轮工具任务。

**项目状态** · Phase 1（AI Layer）已完成实现并通过本地四类模型验收。Phase 2 的首个有界多轮 Agent Loop 已实现：流式回答、串行工具调用与回填、截断/断流/取消处理和轮次上限已用离线 Faux 验证。并行工具、上下文管理、会话持久化与示例 CLI 待后续步骤。

## 为什么做这个项目

一个 Agent 在读取网页时暂停推理，另一个 Agent 此时要处理一段很长的输入。如果马上放行，前一个会话回来时可能需要重新计算历史上下文。如果一直保留预算，GPU 又可能长时间空闲。

在一次 [Hermes 单卡运行记录](docs/MOTIVATION.md)中，推理服务仍返回 HTTP 200，但等待队列已经积压，GPU KV 使用率一度达到 100%。这引出了一个可以验证的问题。

**同一张卡混跑短问答和长检索时，根据上下文长度与工具等待状态动态放行，能否比调优后的固定并发上限每小时完成更多正确任务？**

## 开发顺序

| 阶段 | 交付与验证 |
|---|---|
| 1 · AI Layer（已完成） | [代码结构与 API](src/agent_core/ai/README.md) · [模块设计](docs/modules/01-llm.md) · [验收记录](docs/acceptance/phase1-ai-layer.md)。支持 Chat、Embedding、Rerank、System One Decision 与离线 Faux，示例见 [模型配置](examples/models.yaml) |
| 2 · 最小 Agent | 已实现 [Agent Core](docs/modules/02-agent-core.md) 的首个最小循环与工具桩验收（[模块说明](src/agent_core/agent/README.md)）；基础工具与示例 CLI 待补 |
| 3 · 可复用内核 | 完善 [Prompt 与上下文](docs/modules/03-context.md)、[检索和编程工具](docs/modules/04-tools.md)、Skills 与 MCP。用第二个应用验证内核可独立使用 |
| 4 · 运行时与基线 | 增加 [Session、SQLite](docs/modules/05-runtime.md) 和执行轨迹，在固定语料上测量任务质量、吞吐与长任务延迟 |
| 5 · 单卡调度 | 对比直通、固定并发、水位限流、token 预算和 [Agent 感知准入](docs/modules/06-admission.md)，单独报告短会话的缓存命中率 |
| 6 · 扩展接入 | 在单卡实验之后增加 [跨节点路由](docs/modules/07-routing.md)、可选云端和 [WebUI、ACP、MCP 导出](docs/modules/08-interfaces.md) |

[架构与模块索引](docs/README.md) · [对照实验与指标口径](docs/modules/09-evaluation.md)

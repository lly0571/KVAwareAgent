# KVAwareAgent

面向自托管推理的 Python Agent 运行时，探索如何在有限的 GPU KV Cache 下并发执行多轮工具任务。

**项目状态** · 设计阶段。仓库目前包含问题记录、模块设计和评测计划，尚无可运行版本。

## 为什么做这个项目

一个 Agent 在读取网页时暂停推理，另一个 Agent 此时要处理一段很长的输入。如果马上放行，前一个会话回来时可能需要重新计算历史上下文。如果一直保留预算，GPU 又可能长时间空闲。

在一次 [Hermes 单卡运行记录](docs/MOTIVATION.md)中，推理服务仍返回 HTTP 200，但等待队列已经积压，GPU KV 使用率一度达到 100%。这引出了一个可以验证的问题。

**同一张卡混跑短问答和长检索时，根据上下文长度与工具等待状态动态放行，能否比调优后的固定并发上限每小时完成更多正确任务？**

## 开发顺序

| 阶段 | 交付与验证 |
|---|---|
| 1 · 最小 Agent | 先实现 [Chat 适配器](docs/modules/01-llm.md) 和 [Agent Core](docs/modules/02-agent-core.md)，通过 CLI 跑通真实模型、工具调用和结果回填 |
| 2 · 可复用内核 | 完善 [Prompt 与上下文](docs/modules/03-context.md)、[检索和编程工具](docs/modules/04-tools.md)、Skills 与 MCP。用第二个应用验证内核可独立使用 |
| 3 · 运行时与基线 | 增加 [Session、SQLite](docs/modules/05-runtime.md) 和执行轨迹，在固定语料上测量任务质量、吞吐与长任务延迟 |
| 4 · 单卡调度 | 对比直通、固定并发、水位限流、token 预算和 [Agent 感知准入](docs/modules/06-admission.md)，单独报告短会话的缓存命中率 |
| 5 · 扩展接入 | 在单卡实验之后增加 [跨节点路由](docs/modules/07-routing.md)、可选云端和 [WebUI、ACP、MCP 导出](docs/modules/08-interfaces.md) |

[架构与模块索引](docs/README.md) · [对照实验与指标口径](docs/modules/09-evaluation.md)

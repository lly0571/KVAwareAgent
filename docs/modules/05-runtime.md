# 05 · Agent 配置、运行状态与 SQLite

[模块索引](../README.md) · 拟放在 `registry/`、`runtime/`、`store/`

一个本地 Daemon 持有 SessionManager、Router 和 MCP 连接池。多个 CLI 或外部宿主共用同一份节点预算。单个会话串行修改消息，不同会话可以并行。SQLite 保存历史和配置，排队中的协程、推理租约和缓存驻留估计仅存在于当前进程。

## 配置与会话创建

以下为拟议的 Research 预设，示例数值可调整。

```yaml
id: researcher
template: research
append_system_prompt: "Cite a source ID for each conclusion."
builtin_tools: [web_search, web_fetch]
mcp: []
skills: []
routing:
  model_pool: local-qwen
  preset: cost
  allow_cloud: false
limits:
  max_turns: 15
  tool_timeout_s: 30
```

保存时校验模型池和工具引用，规范化配置后生成不可变版本，事务内更新当前指针。创建会话时固定版本、工作区和工具视图，渲染 [Prompt 快照](03-context.md)，装配 Agent 并注入路由流函数。预设修改只影响新会话。父会话 ID 仅记录委派来源，子会话独立计量和关闭。

## 谁持有状态

| 持有者 | 对象 | 更新时机 |
|---|---|---|
| Registry | 预设及当前版本 | 创建、编辑、归档 |
| SessionManager | 会话阶段、活动运行、工具批次和取消信号 | 用户操作、Agent 事件与调度回调 |
| Router | 等待队列、租约、节点亲和、驻留估计 | 准入、结算、上下文变化、关闭 |
| SQLite | 版本、会话、运行结果、消息和检查点 | 配置提交、接受用户输入、完整轮次提交、压缩和终止 |

下图描述运行时看到的资源状态。[Agent Core](02-agent-core.md) 的推理阶段涵盖排队与实际生成，运行时通过 `QUEUED` 和 `GENERATING` 区分两者。`TOOL_WAIT` 对应 Core 执行工具的阶段。

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> QUEUED: 提交任务
    QUEUED --> GENERATING: 获得租约
    GENERATING --> TOOL_WAIT: 流结束并开始工具批次
    TOOL_WAIT --> QUEUED: 整批结果就绪
    GENERATING --> QUEUED: 插话或继续
    GENERATING --> IDLE: 正常结束
    QUEUED --> IDLE: 拒绝或取消
    TOOL_WAIT --> IDLE: 取消或终止
    GENERATING --> IDLE: 取消或失败
    IDLE --> CLOSED: 关闭或超时
    CLOSED --> [*]
```

会话阶段和运行结果分开。一次运行可记为 `completed / failed / cancelled / rejected / interrupted`。取消本次运行后允许查看历史，关闭整个会话时先取消活动运行，再清理亲和、队列与连接引用。取消和关闭均应幂等。挂起工具期间只保留复用估计，不占模型并发槽。

## 存储与恢复

| 表 | 关键字段与约束 |
|---|---|
| `agent_presets / agent_preset_versions` | 当前版本指针、规范化配置、内容摘要，旧版本只读 |
| `sessions` | 会话 ID、来源、父 ID、预设版本、已解析快照引用、生命周期 |
| `runs` | 运行 ID、会话 ID、起止时间、终止结果和原因 |
| `messages` | 会话内递增序号、运行 ID、角色、内容、工具调用 ID。按会话与序号去重 |
| `checkpoints` | 上下文版本、摘要、覆盖消息范围、保留边界 |

用户输入先单独保存。每轮用一个短事务提交助手消息、整批工具结果和轮次元数据，不逐 token 写库，不持事务等待网络或工具。压缩检查点只引用已提交的消息。

发生崩溃时将未完成运行标为中断，清空旧租约并重新采样。重新打开会话时加载已提交的历史，由用户显式继续。尚未提交的一轮可能丢失，无法仅凭历史判断外部写入是否生效，不自动重放工具。业务库与[评测 trace](09-evaluation.md)分离。

## 验收

同时提交两个会话，验证消息和取消隔离。排队、流式生成和工具执行期间各取消一次，确认无残留租约、无重复终止事件。运行中修改预设、重启 Daemon 后检查历史仍指向原版本。

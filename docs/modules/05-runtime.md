# 05 · 会话运行时与 SQLite

[模块索引](../README.md) · [`kvagent.runtime`](../../src/kvagent/runtime/README.md) · [`kvagent.store`](../../src/kvagent/store/README.md) · [Phase 4 验收记录](../acceptance/phase4-session-persistence.md)

**实施状态（2026-12-17）**　首版进程内 `SessionManager`、SQLite 存储与示例 CLI 已实现：默认创建并保存新会话，`--ephemeral` 仅内存运行，`--list-sessions / --show-session / --resume / --close-session` 支持跨进程查看、追问与关闭。常驻 Daemon、HTTP API、预设编辑与归档、动态工具 Notify、插话、跨进程主动取消、KV 准入和调度留给后续阶段。模块边界仍是 `kvagent.runtime → kvagent.store` 与 `kvagent → agent_core.agent → agent_core.ai`；Core 不导入数据库或运行时。

## 一次持久化运行

```mermaid
flowchart TD
    CLI["示例 CLI"] --> SM["kvagent.runtime · SessionManager"]
    SM --> SNAP["不可变配置与 Prompt 快照"]
    SM --> STORE["kvagent.store · SessionStore"]
    STORE --> DB[("SQLite")]
    SM --> LOOP["Agent Loop"]
    LOOP -->|transform_context| CM["ContextManager"]
    LOOP -->|commit_turn| STORE
    CM -->|commit_checkpoint| STORE
    LOOP --> TOOLS["本次获准的执行表 · 原始工具声明"]
    LOOP --> STREAM["TurnHashObserver · 主请求"]
    STREAM --> CHAT["固定 Chat 模型"]
    CM -->|摘要请求| CHAT
```

用户输入先在一个短事务中创建 Run、追加用户消息与图片并更新会话时间，完成后才开始模型请求。Store 在编码前复用 `validate_history` 校验当前 Turn 的工具调用 ID、数量与顺序，不匹配时拒绝整批写入。每个完整 Turn 由 Core 的 `commit_turn` 通过应用回调等待持久化：助手消息、整批成功或错误结果、图片与 Turn 元数据在同一个事务提交，提交成功后才更新内存历史并进入下一轮；写入失败立即停止运行。最终回答同时写入 `completed`；最后一轮仍请求完整工具批次时写入整批结果、`failed` 与 `max_turns`。失败或取消只写 Run 终态和安全的错误分类，不写半条回答或半批结果。不逐 Token 写库，不持有数据库事务等待模型或工具。

取消发生在写入期间时，运行层等待工作线程中的事务明确提交或回滚后再释放会话并继续传播 `CancelledError`。已提交的终态受 `WHERE ended_at IS NULL` 保护，迟到的取消或中断恢复不会覆盖它。

如果用户在第 3 轮等待工具时取消，已提交的用户输入和前两轮完整历史仍会进入下次追问的上下文。第 3 轮的助手消息、工具调用和已返回的部分结果一起丢弃。只有 Run 记录取消轮号和 `CancelledError`，`--show-session` 展示一次，模型看不到取消标记。首次生成时取消允许历史中出现连续两条用户消息。

取消与写入失败同时发生时，等待回滚后继续传播取消，Run 记录 `cancelled` 和 `store_error`。若终态仍无法写入，下次启动按中断处理。已经提交的最终回答保持 `completed`。

## SQLite 与消息

启动时解析数据库规范路径。仅在 `user_version=0` 的空库启用 WAL、建表并写入 `user_version=2`。版本 2 直接打开，每条连接分别启用外键和有限的 `busy_timeout`。旧开发库及不兼容版本保留原文件，需用 `--session-db` 指向新库。快照格式同步升级到版本 2。

| 表 | 保存内容 | 约束 |
|---|---|---|
| `session_snapshots` | 规范化配置、模型身份、Prompt 分段与系统文本、工具定义与来源、Skills 清单、预算、namespace、prefix_hash | 内容摘要唯一，触发器禁止更新和删除 |
| `sessions` | 会话 ID、快照引用、工作区、来源、父会话 ID、云端授权、创建与更新时间、关闭时间 | 固定原始快照；父会话仅记录来源 |
| `runs` | 运行 ID、会话 ID、起止时间、结果、停止原因、逻辑轮数、错误分类 | 部分唯一索引保证每个会话最多一个未结束 Run |
| `turns` | 运行 ID、逻辑轮次、上下文版本、消息范围、停止原因和用量 | `(run_id, turn)` 唯一 |
| `messages` | 会话内序号、Run、所属 Turn、角色、完整消息内容 | `(session_id, seq)` 唯一，从零追加；用户输入的 Turn 为空 |
| `checkpoints` | 版本、摘要、覆盖边界、静态前缀哈希、覆盖历史摘要值、压缩前后估算量、摘要用量 | 会话内版本严格递增，只引用已提交历史 |
| `blobs` | 规范化图片字节、SHA-256、MIME 和尺寸 | 按内容去重，与引用消息同事务提交 |

存储层使用带版本的独立消息编解码器，不以请求哈希序列化代替：`UserMessage` 保留名称与有序图文块；`AssistantMessage` 保留正文、thinking、工具调用 ID/名称/参数原文/解析结果/解析错误、停止原因、`Usage`、响应 ID 和 `provider_data`；`ToolResultMessage` 保留调用 ID、工具名、内容块与 `is_error`。用量保留 `None` 与显式零的区别。图片按 SHA-256 存入 `blobs`，解码时重新校验摘要、MIME 与尺寸，因此原文件删除或工具下线后仍可恢复相同字节。流式片段、合成摘要消息与协议层附件不进入原始历史。

原始消息损坏（序号缺口、无法解码、配对失败、图片摘要或尺寸不符）报告 `CorruptHistoryError`/`ConversationCorrupt`，禁止跳过消息继续运行。

**数据边界**　首版明文保存本地原始交互，其中可能含工作区内容、工具输出、推理文本和图片。默认目录 `~/.kvagent/` 与数据库仅限当前用户访问。快照排除 API Key、认证 Header、环境变量值及其他凭证，连接时从当前环境解析；模型端点只保存身份摘要。业务库与[评测 trace](09-evaluation.md)分离，数据库、原始轨迹和凭证不提交到仓库。

## 配置快照、工具与模型授权

创建会话时固化[单次工具超时](04-tools.md)等实际生效的配置、模型身份、Prompt 快照、工具定义及来源、Skills 清单与预算，按内容去重。恢复时系统文本、工具声明和静态前缀直接来自保存的快照，不重新渲染 Prompt；项目指令或模板修改只影响新会话。

恢复时先确认原工作区仍为有效目录且规范路径未变。MCP 注册时使用原服务器名、远端工具原名和端点 URL 的组合摘要作为来源。展示名经过字符替换、截断或消除重名后，仍须同时匹配展示名、来源和完整定义才能绑定。无法确认来源时禁止执行。

当前工具只有同时满足「会话声明了同名工具」「实现来源一致」「完整定义（名称、说明、参数 Schema）一致」时才进入本次执行表。缺少 `rg`、MCP 未重新授权或不可达、同名工具 Schema 变化、新增工具或 Skill 都不获得执行权限；`read_skill` 只允许原快照中来源与 `SKILL.md` 摘要仍一致的 Skill。模型仍会看到旧的固定声明；若模型请求已失效的旧工具，Core 按原调用 ID 回填 `is_error=True` 与不可用说明，保留同批其他调用与结果。所有历史调用与结果继续保留，新错误只追加到当前轮次。

模型固定 `ModelRef`、后端模型、协议、Profile、reasoning、有效预算和端点身份摘要（不含凭证与 Header）。模型缺失、身份改变或权限撤销时仍可查看历史，拒绝发起请求且不自动切换模型。模型目录支持 `session_access`：`local`、`allow_cloud`、`disabled`；未声明时仅 Faux 与本机回环端点按本地服务处理，其他自托管端点需显式声明 `local`。云端调用同时要求当前配置为 `allow_cloud` 且创建会话时显式传入 `--allow-cloud`；主请求与摘要请求在进入模型前共用这项检查。

模型身份包含 `resolve_sampling` 解析的有效采样参数。`extra_body`、reasoning 配置和 `sampling_by_reasoning` 只保存组合摘要，另存默认推理档位。临时模式同样要求云端配置授权和 `--allow-cloud`，`disabled` 始终拒绝请求。

## 并发、关闭与中断恢复

每个数据库同一时间由一个进程中的一个 `SessionManager` 管理。CLI 启动时调用一次 `await SessionManager.open(path)`，复用同一个 Store。不同会话共享表，按操作使用独立短连接。使用同一数据库的 CLI 命令应依次执行，同时运行的独立进程请指定不同的 `--session-db`。

1. 启动恢复把遗留的未结束 Run 标为 `interrupted`。手动调用 `recover_interrupted_runs()` 时跳过本 Manager 的活动 Run。
2. 接受输入前同步登记活动任务。会话正在运行或关闭时返回 `SessionBusy`，不追加消息。不同会话可并发执行。
3. 外部调用 `cancel` 时核对 Run ID 并等待清理。当前任务调用自身的 `cancel` 或 `close` 会立即收到 `SessionConflict`，避免等待自身结束。
4. `close` 先取消并等待活动任务，再在一个事务内终结遗留 Run 并关闭会话。重复关闭保留原关闭时间。

运行结果分为 `completed / failed / cancelled / rejected / interrupted`，与会话是否关闭分别记录。进程重启后只还原已提交状态，不续写半条响应、不恢复协程、不自动重放工具。外部写入可能早于本轮提交，无法保证副作用恰好发生一次。

## 检查点持久化

[ContextManager](03-context.md) 的压缩在摘要分段完成且投影通过预算、图片限制和工具配对校验后，先通过注入的 `commit_checkpoint` 持久化，再替换内存检查点；随后 Loop 发出 `ContextCompacted` 事件。摘要失败或写入回滚时保留旧检查点。写入期间取消会等待事务结束。如果新检查点已经提交，恢复时以数据库为准。

会话快照的 `namespace` 和 `prefix_hash` 同时用于恢复和后续压缩。数据库格式固定为 v2，检查点的 `version` 是单个会话中从 1 开始的摘要序号。运行时复用压缩时计算的历史摘要值，保存时无需重读历史或图片。直接调用 `SessionStore.save_checkpoint` 时，Store 在写事务前加载覆盖范围并计算摘要。写事务只核对版本、消息边界及已有摘要值，再插入检查点。

恢复时依次检查原始消息配对、静态前缀、覆盖范围、覆盖历史摘要值与工具批次边界；`covered_until` 仍是原始消息列表的排他结束下标。无效检查点回退到完整原始历史重新估算，下一次压缩版本继续沿用数据库中最大版本递增。Usage 锚点、节点前缀索引、推理租约和 KV 驻留估计仅存于当前进程；恢复历史不代表引擎仍持有对应 KV Cache。

## 后续阶段

常驻 Daemon 持有共享连接池与调度器，多个 CLI 或外部宿主共用节点预算；Registry 管理可编辑预设版本；调度器需要跨进程取消、KV 准入与节点选择。本文保留的单机运行时边界为这些能力提供固定历史、显式 Run 状态和可重入的提交接口。

# `kvagent.runtime` · 会话运行时

[会话与 SQLite 设计](../../../docs/modules/05-runtime.md) · [Phase 4 验收](../../../docs/acceptance/phase4-session-persistence.md) · [离线测试](../../../tests/session/test_runtime.py)

`SessionManager` 在进程内编排持久化会话：创建与恢复、模型授权、固定工具声明到当前执行表的绑定、会话互斥、活动任务取消、关闭与中断恢复。它依赖 `kvagent.store` 与 `agent_core`，不依赖 CLI 或具体工具实现。

## 结构

| 文件 | 职责 |
|---|---|
| [`manager.py`](manager.py) | `SessionManager` 的异步接口、活动任务与关闭状态、Run 终态安全写入 |
| [`model.py`](model.py) | 从模型目录生成固定身份与端点摘要，判定 `local / allow_cloud / disabled` 与云端双重授权 |
| [`tools.py`](tools.py) | 按名称、来源与完整定义匹配旧声明和当前执行器；按 Skill 来源与文件摘要过滤可读清单 |
| [`errors.py`](errors.py) | `SessionBusy`、`SessionClosed`、`SessionNotFound`、`SessionAuthorizationError` 等公开错误 |

## 运行约定

每个数据库同一时间由一个进程中的一个 `SessionManager` 管理。CLI 启动时调用一次 `await SessionManager.open(path)`，复用同一个 Store。不同会话共享表，按操作使用独立短连接。使用同一数据库的 CLI 命令应依次执行，同时运行的独立进程请指定不同的 `--session-db`。

1. 启动恢复把遗留的未结束 Run 标为 `interrupted`。手动调用 `recover_interrupted_runs()` 时跳过本 Manager 的活动 Run。
2. 接受输入前同步登记活动任务。会话正在运行或关闭时返回 `SessionBusy`，不追加消息。不同会话可并发执行。
3. 外部调用 `cancel` 时核对 Run ID 并等待清理。当前任务调用自身的 `cancel` 或 `close` 会立即收到 `SessionConflict`，避免等待自身结束。
4. `close` 先取消并等待活动任务，再在一个事务内终结遗留 Run 并关闭会话。重复关闭保留原关闭时间。

- `run` 在用户输入与 Run 写入同一事务完成后才调用 Agent Loop；Core 的 `commit_turn` 回调把每个完整 Turn 写入一个短事务。写入失败立即停止，不基于未提交内容续轮；取消在写入期间会等待事务明确提交或回滚后再释放会话并继续传播。
- 数据库异常被映射为稳定错误；模型身份改变、策略撤销或缺少会话云端授权时只记录 `rejected`，不追加用户消息也不发起主请求或摘要请求。
- 恢复时系统文本、工具声明与静态前缀来自保存的快照。执行表只包含旧声明与当前授权、来源和 Schema 完全一致的交集；失效调用由 Core 按原调用 ID 回填不可用错误，新工具或修改过的工具不会执行。
- 有效检查点由 `ContextManager.restore_checkpoint` 校验；压缩成功后先写入数据库再替换内存检查点。原始消息损坏报告 `ConversationCorrupt`，不会续跑。

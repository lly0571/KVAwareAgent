# Phase 4 验收记录 · 会话持久化与跨进程恢复

[会话运行时](../modules/05-runtime.md) · [`kvagent.store`](../../src/kvagent/store/README.md) · [`kvagent.runtime`](../../src/kvagent/runtime/README.md) · [离线测试](../../tests/session)

**结论（2026-12-17）**　首版进程内 `SessionManager`、SQLite 存储、检查点持久化与示例 CLI 已实现，离线验收通过。**未运行真实本地模型联合验收**；27 项 `integration` 用例未执行。

## 实际验证

在仓库根目录用项目虚拟环境执行静态检查，用隔离环境和本机依赖缓存运行全量离线用例。

```bash
.venv/bin/python examples/minimal_agent.py --help
.venv/bin/ruff format --check .
.venv/bin/ruff check .
uv run --no-sync pyright
uv run --offline --isolated --locked --all-extras pytest -q -rs -m "not integration"
```

- CLI 帮助包含 `--tool-timeout`、临时模式和云端授权说明。
- Ruff 格式和代码检查通过，Pyright 报告 0 个错误、0 个警告。
- **独立检出的代码有 763 项离线测试通过，27 项集成测试未运行**。覆盖本地 MCP 服务和 Bash 子进程清理。开发工作树另有 7 项未纳入版本控制的 SWE-bench 测试，合计 770 项通过。

| 测试文件 | 覆盖内容 |
|---|---|
| [test_session_core.py](../../tests/agent/test_session_core.py) | `commit_turn` 隔离副本、成功顺序与失败即停；`tool_definitions` 固定声明、失效调用回填与原请求快照不变；检查点先提交后激活、写入失败/取消保留旧检查点、恢复校验与前缀/覆盖/摘要值/工具边界回退、版本递增 |
| [test_store.py](../../tests/session/test_store.py) | WAL/外键/版本拒绝、快照内容去重与不可变触发器、图文/推理来源/工具参数原文与错误/用量 `None` 与零完整往返、图片去重与摘要复验、终态不可覆盖与失败事务无半批残留、关闭与缺失错误、消息缺口/损坏 blob/损坏检查点处理、检查点版本与覆盖摘要校验 |
| [test_runtime.py](../../tests/session/test_runtime.py) | 多 Run 历史与工具不重放、同一 Manager 内会话互斥、不同会话并发、取消（生成中与写入中等待事务）、关闭幂等并拒绝新 Run、活动会话不误判中断、遗留 Run 标为中断、模型身份/权限/云端双重授权零请求、快照不含凭证、工具来源/Schema 绑定、Skill 摘要限制、检查点跨重启复用与摘要投影、`max_turns` 终止时提交完整工具批次并记录 `failed / max_turns` |
| [test_cli_sessions.py](../../tests/session/test_cli_sessions.py) | 默认落库、列表/查看/关闭无需模型、删除源文件后恢复仍见工具结果、`--ephemeral` 不访问数据库、恢复冲突显式覆盖拒绝、修改项目指令后仍用保存 Prompt、缺少 `rg`/Schema 改变/新增工具/新 Skill 不执行、云端与 `disabled` 授权、技能摘要变化后加载器失效 |
| [test_parallel.py](../../tests/agent/test_parallel.py) | 超时参数校验、并行调用单项超时与成功结果按原 ID 回填、Bash 显式延长时限 |
| [test_mcp.py](../../tests/tools/test_mcp.py) | 服务器名和工具名清洗后冲突、展示名变化、端点变化、来源缺失时拒绝绑定 |

## 检查点与工具配对回归

- 直接调用 Store 提交缺少、多余、ID 不符或顺序错误的工具结果时，整批写入被拒绝。历史仍只有已提交的用户输入，Run 未结束且轮数不变。
- 未手动指定前缀的 `ContextManager` 采用会话快照。第二次运行创建检查点时只加载一次历史，第三次运行成功复用，未额外调用摘要模型。
- 直接保存含图历史的检查点时，第二条 SQLite 连接能在历史读取期间取得写锁。此用例验证写事务范围，未测量长会话吞吐量。

## 故障注入与回归清单对照

| 项目 | 状态 | 证据 |
|---|---|---|
| 断点恢复（输入提交后、流中、工具中、提交前后） | 离线覆盖核心边界 | 运行层测试覆盖接受输入后取消、生成中取消、取消等待写入事务完成；遗留 Run 恢复不自动执行工具。另用临时库和 Faux 做独立进程验证。首进程在 `on_run_accepted` 后立即调用 `os._exit(0)`，次进程查看时发现 `interrupted`，追问的模型请求依次包含原输入和新问题。未在多个时点注入 `SIGKILL` |
| 并发与取消 | 已覆盖 | 同一 Manager 拒绝对活动会话的重复输入，不同会话可并发。第 3 轮取消只保留用户输入和前两轮完整历史。写入回滚时传播取消并记录 `store_error`，最终回答已经提交时保留 `completed` |
| 前缀与工具 | 已覆盖 | 修改 `AGENTS.md`、移除 `rg`、改变同名工具 Schema、新增工具均保持原系统文本/工具声明/静态哈希；失效调用按原 ID 回填 `is_error` 且同批其他结果保留 |
| 上下文 | 已覆盖核心逻辑 | 滚动摘要跨重启复用、含图消息持久化与摘要复验、检查点失败/取消保留旧版、版本从数据库最大值递增、损坏检查点回退、消息缺口报错；一次超窗恢复由既有上下文测试覆盖，含图检查点写入 SQLite 的联合场景沿用消息编解码与检查点单元测试 |
| 权限与隔离 | 已覆盖 | 主请求与摘要共用同一模型检查，未授权时零请求；快照不含 API Key/Header/端点 URL；临时模式不创建也不访问会话库；已关闭会话可查看但拒绝新 Run |
| 评测入口 | 已同步本地忽略文件 | `evals/swe-bench/swe_bench_eval/answer.py` 传 `--ephemeral`；`runtime.py` 生成的模型目录标记 `session_access: local`。两者属于本地忽略目录，不随版本库提交 |
| 本地模型联合验收 | **未验证** | 需要本地推理服务；本环境未启动真实模型。验收步骤保持不变：临时工作区写入随机事实，模型调用工具读取；退出后删除源文件，恢复并追问，核对历史调用次数与第二次请求上下文 |

## 实现与限制

- 仅支持单个 Manager 管理一个数据库。独立 CLI 同时操作同一库可能将对方的活动 Run 标成中断。数据库和快照版本均为 2，旧库需换用新路径。

- `ContextCheckpoint` 增加带默认值的 `covered_digest` 字段保存覆盖原消息范围的摘要值；`compact` 新增可选 `version` 与 `covered_source` 参数，已有调用无需修改。
- `SessionManager.run` 接收当前模型身份、绑定流函数、当前工具与可选的 `ContextManager`；CLI 负责组装资源与渲染，运行层负责授权、锁定、提交与清理。`cancel` 对已结束 Run 返回 `False`，未知 Run 抛 `RunNotFound`，活动 Run ID 不匹配抛 `SessionConflict`。
- CLI 在组装工具前校验权限，直接调用 `SessionManager.run` 时授权失败会记录无用户消息的 `rejected` Run。会话关闭或忙时拒绝追加输入。
- MCP 工具在注册时记录服务器原名、远端工具原名及端点的组合摘要。Research 预设在缺少搜索/抓取提供方时不再中断，改为保留旧声明但无可执行工具并给出提示。
- `--show-session` 默认隐藏推理正文、图片字节和完整工具输出；`--show-thinking` 与 `--verbose` 可显式展开。`--verbose` 可能输出工作区内容或工具原文。
- 评测包装脚本与评测模型目录属于本地忽略目录，已在工作树更新；仓库不提交会话数据库或原始轨迹。

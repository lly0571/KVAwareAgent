# `kvagent.store` · SQLite 会话存储

[会话与 SQLite 设计](../../../docs/modules/05-runtime.md) · [Phase 4 验收](../../../docs/acceptance/phase4-session-persistence.md) · [离线测试](../../../tests/session/test_store.py)

`SessionStore` 用标准库 `sqlite3` 保存不可变快照、会话、Run、Turn、消息、检查点与规范化图片。每个异步方法通过 `asyncio.to_thread` 在工作线程中执行一次完整数据库操作，连接的创建、事务和关闭都在同一次调用内，不在等待模型或工具时持有事务。

## 结构

| 文件 | 职责 |
|---|---|
| [`snapshot.py`](snapshot.py) | `SessionSnapshot`、`RunConfig`、`ModelSnapshot`、`ToolSnapshot`、`SkillSnapshot` |
| [`codec.py`](codec.py) | 带版本的消息、快照、用量与检查点编解码；图片按 SHA-256 引用并在解码时复验 |
| [`store.py`](store.py) | 建表与 `user_version` 校验、短事务、历史与检查点查询 |
| [`errors.py`](errors.py) | 存储层错误；运行层再映射为公开会话错误 |

## 数据约束

- 启动时解析数据库规范路径。仅在 `user_version=0` 的空库启用 WAL、建表并写入 `user_version=2`。版本 2 直接打开，每条连接分别启用外键和有限的 `busy_timeout`。旧开发库及不兼容版本保留原文件，需用 `--session-db` 指向新库。快照格式同步升级到版本 2。
- `session_snapshots` 以规范化 JSON 的内容摘要为主键并按内容去重，触发器禁止修改与删除。
- `runs` 的部分唯一索引保证每个会话最多一个未结束 Run；终态更新只作用于 `ended_at IS NULL` 的记录，迟到的提交、取消或恢复不能覆盖已提交结果。
- 接受用户输入时在一个事务中创建 Run、追加用户消息与图片并更新会话时间；每轮先校验工具调用与结果按 ID 和顺序完整配对，再在一个事务中写入助手消息、整批工具结果、Turn 元数据（含终止轮的 Run 结果）和图片。
- `messages` 序号从零连续；读取时发现缺口、无法解码、工具配对错误、图片摘要或尺寸不符会抛出 `CorruptHistoryError`，不会跳过消息继续。
- 运行时直接使用压缩时计算的历史摘要值。调用公开的 `save_checkpoint` 时，在写事务外读取覆盖范围、解码图片并计算摘要值。写事务内核对版本严格加一、覆盖范围不超过已提交消息，并比较已计算的摘要值。读取损坏的最新检查点时返回 `None`，同时保留最大版本供下一次压缩递增。

## 数据边界

数据库默认位于 `~/.kvagent/sessions.sqlite3`，目录与文件权限仅限当前用户。快照排除 API Key、认证 Header、环境变量值和其他凭证；模型端点只保存身份摘要。业务库与评测 trace 分离，数据库、原始轨迹与凭证不进入版本库。

# Phase 3 · Skills 与 MCP 验收记录

[模块索引](../README.md) · [04 工具](../modules/04-tools.md) · [03 上下文](../modules/03-context.md) · [联合验收用例](../../tests/integration/test_agent_skills_mcp.py)

验收日期为 2026-12-16，环境为单机、Python 3.12.16。MCP SDK 为 `mcp 2.3.0`（`integrations` 可选依赖），本地 Streamable HTTP 测试服务由 SDK 自带的 `mcp.server.lowlevel.Server` 加 uvicorn 在进程内临时端口提供，全部离线，不访问公网、不读取真实凭证。本机 `~/.cache/uv` 只读，命令均使用 `UV_CACHE_DIR=/tmp/uv-cache` 与 `uv run --no-sync`。

## 1. 工程检查

| 检查项 | integrations 环境 | 默认环境（无 MCP SDK） |
|---|---|---|
| `ruff format --check .` | 通过 | 通过 |
| `ruff check .` | 通过 | 通过 |
| `pyright` | 0 错误 | 0 错误（MCP 文件带 `reportMissingImports=false` 指令，其余类型检查不变） |
| `pytest -q -m "not integration"` | **564 passed**，21 deselected | **548 passed，16 skipped**（MCP 客户端与联合服务用例经 `importorskip` 显式跳过），21 deselected |

新增用例分布：Skills 30（发现 19、`read_skill` 11）、MCP 33（配置与命名 18、客户端 15）、CLI 联合 6。`tests/agent/` 新增 autouse 夹具把用户级技能目录指向空临时目录，保证 Prompt 快照类测试不依赖开发者机器的真实技能。

## 2. 实际执行

- **3.1 发现**：`discover_skills` 覆盖空/缺失目录静默跳过、按名称排序、项目级同名覆盖用户级、可选与扩展字段兼容、`allowed-tools` 不授权、非法 `name`/`description`/目录不一致、缺失 `SKILL.md`、越界符号链接（技能目录与 `SKILL.md` 两个层面）、非法 UTF-8、重复发现一致性。发现只读 frontmatter，不读附属资源。
- **3.2 读取**：`read_skill(name, path?, offset?, limit?)` 默认读 `SKILL.md`；未知技能、绝对路径、目录穿越、解析后越界的符号链接、目录与缺失文件均报错；空文件、长行、分页续读提示与取消语义与工作区 `read` 一致（共享 `_file_pages`）。普通 `read` 仍无法访问工作区外的用户技能目录（回归断言）。
- **3.3 配置与连接**：`load_mcp_config` 对无法读取、非映射、语法错误、缺少必填字段、非法 URL、空 `tools`、`"*"` 混用、空服务名、未知字段（含 stdio 的 `command`）均报错并指出配置路径；凭证为 `SecretStr`，repr/str/model_dump 均为掩码，诊断只出现变量名。`open_mcp_tools` 用 `AsyncExitStack` 管理每服务独立的 HTTP 客户端、传输与 SDK 客户端；两个运行连同一服务时白名单视图与生命周期独立；不可达端口、缺凭证、发现失败只跳过对应服务；认证头仅送达对应服务（ASGI 中间件逐请求断言 `Authorization: Bearer test-key-123`）；分页清单全部收集，重复游标被检出并停止（对照服务端实际收到的请求页数）。
- **3.4 工具适配**：注册名 `mcp__<server>__<tool>` 经净化、64 字符截断与稳定摘要去重（纯函数单测覆盖）；无效 Schema、需要外部引用的 Schema 在发现阶段剔除并警告，文档内部 `$ref` 保留且可调用；远端调用使用原始名称和通过校验的参数（服务端逐次记录）；文本块按序合并，`{"result": ...}` 包装与文本等价时不重复返回，结构化差异时追加 JSON，图片/音频块只留类型提示；超 50 KiB 截断并标注；`isError`、JSON-RPC 错误、调用超时（`timeout_seconds=0.3` 对照服务端慢工具）均转为可操作提示且不自动重放（服务端恰好一次调用）；主动取消传播 `CancelledError`；SDK 异常组展开后仍保留跳过原因。
- **3.5 CLI 联合**：Faux + 临时技能 + 本地 Streamable HTTP 服务按计划顺序执行 `read_skill(name)` → `read_skill(name, path=references/checklist.md)` → `mcp__archive__search(query=<清单键>)` → 含一次性随机值的最终回答。断言：首轮请求的静态前缀不含查询键与服务返回值；`<skills>` 段只含名称、描述、位置与加载方式；各轮 `system` 与工具定义一致；结果按原调用 ID 配对；远端服务恰好一次收到原始名 `search` 与清单中的查询键；stderr 只出现技能名、包内路径、工具名、序号与返回量，不回显文件内容、查询键或答案；单次 `RunEnd`。部分故障场景（一个服务不可达 + 白名单含未报告工具）发出诊断，其余工具照常调用。`--no-skills` 省略工具与技能段；`--mcp-config` 指向坏 YAML 时启动报错并含文件路径；隐藏 `mcp` 模块后给出 `--extra integrations` 安装提示。`build_system_prompt`/`build_prompt` 无技能时输出与既有快照逐字节一致。
- **Prompt Builder 对接**：`kvagent.prompts.builder` 的 `_TOOL_PROMPTS` 增加 `read_skill` 条目（仅摘要，不重复指导语；技能指导语由 `<skills>` 段提供）；技能以 `SkillInfo(name, description, location="SKILL.md", loader="read_skill")` 投影，文件系统根目录只在工具层出现。
- **依赖**：`integrations` 更新为 `mcp>=2.3,<3` 并已 `uv lock`；默认环境未安装 SDK 时内置工具、Skills、配置解析与 CLI 全部可用（548 passed）。
- **wheel**：见下文复测补充。

## 3. 未验证项与暂缓项

- **KV 缓存命中相关观察未做**：静态前缀稳定性由请求快照断言，但未在真机核对 `prefix_hash` 与缓存反馈字段（依赖 2.8 的真机验收与本地模型服务）。
- 按计划暂缓：stdio、旧版独立 HTTP+SSE、OAuth 交互登录、Resources、Prompts、工具动态刷新、技能安装管理和脚本自动执行。

> 真实本地模型验收已补齐，见第 5 节。

## 4. 复测补充

- **wheel**：`uv build --wheel` 生成 `kvawareagent-0.1.0.dev0-py3-none-any.whl`，装入干净 venv（默认依赖）后 `kvagent.tools.skills` 与 `kvagent.tools.mcp.config` 可导入；`import kvagent.tools.mcp.client` 按设计失败并提示 `uv sync --locked --extra integrations`。新增三份测试在 integrations 环境单独复跑 **69 passed**（Skills 30、MCP 33、CLI 联合 6）。

## 5. 延迟的真实本地模型验收复测

2026-12-16，本地 `local-chat/fast` 服务可达后补跑之前暂缓的 `tests/integration/test_agent_skills_mcp.py`：

```text
.venv/bin/pytest -q -m integration -rs \
  tests/integration/test_agent_read.py \
  tests/integration/test_agent_context.py \
  tests/integration/test_agent_skills_mcp.py
4 passed in 6.33s
```

其中 `test_local_model_follows_skill_and_calls_mcp_tool` 单独运行 `1 passed in 2.48s`。模型真实读取 `paper-reading` 技能与 `references/checklist.md`，用清单中的随机查询键调用进程内 MCP 服务的 `lookup`，并在最终回答中原样返回仅该次运行生成的值；服务端记录确认远端工具恰好收到原始名与清单键。此前并行改动期间出现的 `tests/tools/test_read.py` 取消用例偶发失败已改为确定性取消事件触发，全仓离线复跑为 `564 passed, 21 deselected`，`ruff format --check .`、`ruff check .` 与 `pyright` 均通过。

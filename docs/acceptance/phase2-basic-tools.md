# Phase 2 · 基础工具验收记录

[模块索引](../README.md) · [04 工具](../modules/04-tools.md) · [Agent Core](../modules/02-agent-core.md)

验收日期为 2026-12-15，环境为单机、Python 3.12.16、uv 0.13.15、ripgrep 16.0.0，本地 Chat 为 `examples/models.yaml` 中的 `local-chat/fast`（`Qwen4-35B-A3B-NVFP4`）。下表保留首次验收记录。引用校验规则及离线复测结果见文末。

## 1. 工程检查

| 检查项 | 当次结果 |
|---|---|
| `ruff format --check .` | 通过 |
| `ruff check .` | 通过 |
| `uv run --no-sync pyright` | 0 错误 |
| 离线测试 | **361 passed**，19 deselected（integration） |
| 工具与 Agent/CLI 离线测试 | **192 passed**（tools 131、Agent/CLI 61） |
| 本地 Chat 的 read/grep 集成测试 | **2 passed** |
| 本地 Chat + 真实 Tavily 集成测试 | **1 passed**（`KVAGENT_RUN_TAVILY_TESTS=1` 且提供 `TAVILY_API_KEY` 时执行） |
| 安装后的 wheel 导入 | 通过：`agent_core` 与 `kvagent` 均可导入 |

离线测试分布：工具 131（read 21、grep 23、write 15、edit 26、bash 16、tavily 19、research 11）、Agent/CLI 61（loop 36、parallel 10、cli 15）、其余 AI Layer 169，共 361。

本机 `~/.cache/uv` 只读，因此验收时对 `uv run` 使用 `UV_CACHE_DIR=/tmp/uv-cache` 与 `--no-sync`，或直接运行 `.venv/bin/python -m pytest`；这是环境限制，不是项目改动。真实在线测试仍单独运行时，使用 `uv run --all-extras pytest -q -m integration`。

## 2. 实际执行

- 离线：`UV_CACHE_DIR=/tmp/uv-cache uv run --no-sync pytest -q -m "not integration"` → `361 passed, 19 deselected`；`tests/tools tests/agent` → `192 passed`。
- 本地 Chat：`tests/integration/test_agent_read.py` → `2 passed`。单工具基线确认模型自行 `read`，第二轮请求带原调用 ID 与真实随机房间号，最终回答包含该值且单次 `RunEnd`。代码定位场景用 2100 行填充文件，模型先 `grep` 得到 `src/modules/beacon.py:2102`，再以 `offset>1` 的 `read` 读取并返回随机 beacon 值；首个 `grep` 结果不含答案。
- CLI：`python examples/minimal_agent.py --workspace . "请定位 AgentTool 的定义并解释它的字段。"` → 退出码 0；stderr 仅见 `[tool] grep`、`[tool] read` 等工具名，stdout 为最终正文且只输出一次，模型定位到 `src/agent_core/agent/types.py` 并解释三个字段。
- Research 离线：`tests/tools/test_tavily.py`（19）用 `httpx.MockTransport` 覆盖请求字段、结果映射、缺少密钥、鉴权失败、限流、超时、取消、畸形响应、响应大小与单页提取失败；`tests/tools/test_research.py`（11）用独立替身覆盖两次检索、正文分页、空结果与引用可定位，并确认切换后端不改变工具 Schema。
- 快照：`tests/agent/snapshots/cli_prompts.json` 与 `tests/agent/snapshots/tool_definitions.json` 对照实际发送的静态提示和工具定义，覆盖 readonly（有/无 `rg`）、coding 与 research 预设。
- wheel：`uv build --wheel` 生成 `kvawareagent-0.1.0.dev0-py3-none-any.whl`，在干净 venv 安装后 `import agent_core, kvagent` 及 Coding/Research 工厂导入成功。

## 3. 未验证项与差异

- **真实 Tavily 在线验收已执行**：`tests/integration/test_agent_research.py` 在设置 `KVAGENT_RUN_TAVILY_TESTS=1` 与 `TAVILY_API_KEY` 后通过（1 passed，约 4s）。模型自行调用 `web_search` 与 `web_fetch`，最终回答引用了请求过的页面（Britannica 的 Seine River 条目）。旧断言无法证明该条 URL 对应的抓取成功。运行共 3 轮并以 `COMPLETED` 结束；运行轨迹记录在 `.local/acceptance/phase2-research.json`（本地忽略目录，不入库）。在线排名不作为稳定断言。
- 按计划暂缓：`find`、`ls`、图片读取、模糊编辑、工具进度协议、MCP、通用注册中心和按 KV 预算合并工具。
- 与 Pi a56b83d2 的差异（文本模式、工作区边界、不跟随越界符号链接、无图片读取、无模糊匹配等）记录在 [04-tools.md](../modules/04-tools.md)。


## 4. 评审后离线复测

修复同路径写入取消、并行子任务取消、后台进程持有输出管道、新文件权限、前置上下文超限和空环境隔离。Bash 测试的临时文件限于各自的测试目录。Research 验收只接受成功的 `web_fetch` 结束事件中的来源，并覆盖失败 URL 恰好以成功 URL 开头的情况。

全仓离线复测 **371 passed，19 deselected**，包括工具 139 项、Agent 与 CLI 62 项、AI Layer 169 项及引用校验 1 项。沙箱禁止写入事件循环的唤醒套接字，复测进程临时将 epoll 等待上限设为 10 ms。未修改生产事件循环。未重跑本地 Chat 或真实 Tavily，新的引用断言尚待在线验证。

后续新增 13 项用例。模拟 Tavily 和代理回显凭证，检查下一轮模型输入和 CLI 标准错误输出。模拟 Bash 完整输出文件打开、首次写入、后续写入、短写、刷新和关闭失败，检查残缺文件清理、输出尾部及退出码。沿用上述临时轮询设置，全仓离线复测 **384 passed，19 deselected**，未调用真实服务。

## 5. 2.7 推理流与工具展示

- **Agent Core**：`events.py` 新增冻结的 `ThinkingStart / ThinkingDelta / ThinkingEnd` 并加入包级导出，`_consume_stream` 按流中顺序透传，不在 `StreamDone` 重播 `message.thinking`。`tests/agent/test_thinking_events.py` 6 项覆盖首段先于流结束到达、终止消息不重播、无推理事件、推理转正文与工具的多轮、断流保留部分消息、取消关闭流，以及每次运行只发一次 `RunEnd`。
- **CLI P0**：`_OutputRenderer` 每次运行独立创建，按 `(turn, call.id)` 关联起止并显示递增序号。`tests/agent/test_cli.py` 共 39 项（原 15 项 + 新增 24 项），覆盖七个工具的参数与成功摘要、并行同名乱序完成、未知工具、解析失败、参数类型错误、截断回填、URL 用户信息/查询串/片段、常见凭证与控制字符隐藏、160 字符摘要上限和错误首行上限。
- **CLI P1**：用可控时钟验证耗时从 `ToolStart` 记录、`ToolEnd` 计算，取消后不打印虚假成功；`--show-thinking` 与 `--verbose` 从 `build_parser` 经 `_run_cli` 传入 `run_question`，覆盖注入客户端和 `AIClient.from_yaml` 两条路径。四种开关组合下 stdout 仅含最终正文、stderr 无重复，且模型请求与工具执行结果一致；另对照 `cli_prompts.json` 与 `tool_definitions.json` 确认 Prompt 与 Schema 快照未变。
- **离线复测**：`UV_CACHE_DIR=/tmp/uv-cache uv run --no-sync pytest -q -m "not integration"` → **413 passed, 19 deselected**；`tests/agent tests/tools` → **243 passed**（Agent/CLI 92、工具 151）；`ruff format --check .`、`ruff check .`、`pyright` 均通过。
- **真实模型**：使用当时 `examples/models.yaml` 中的 `local-chat/writer`（旧开关默认 on，现名 `local-chat/thinker`，已改用 Qwen4 的 high 档位），两次运行退出码均为 0。`--show-thinking` 运行的 stderr 出现 `[thinking]` 推理片段，stdout 重定向文件只含最终正文；`--show-thinking --verbose` 运行的 stderr 出现 `[tool] read #1 path=README.md limit=5`、`[tool ok] read #1 returned 669 bytes · 1 ms` 及带 `  | ` 前缀的 5 行文件正文。该次后端未返回推理字段，因此没有打印 `[thinking]` 标题，验证了空输出降级。捕获文件保存在 `.local/acceptance/phase27-*.{out,err}`（本地忽略）。

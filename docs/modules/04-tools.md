# 04 · 内置工具与 MCP

[模块索引](../README.md) · [Agent Core](02-agent-core.md) · [Pi 工具参考版本 a56b83d2](https://github.com/earendil-works/pi/tree/a56b83d24fd53c77a2640c3e0680c3190661caa6/packages/coding-agent/src/core/tools)

两套预设使用同一个工具接口。Research 负责检索和核对证据，Coding 保留 Pi 的文件和命令工具。每个会话只暴露预设允许的集合。MCP 客户端在此接入外部工具，对外导出 Agent 见 [08](08-interfaces.md)。

**Skills 与 MCP 实施状态（2026-12-16）**　[Skills 发现与解析](../../src/kvagent/tools/skills/discovery.py)扫描 `<workspace>/.agents/skills/` 与 `~/.agents/skills/`，按 [Agent Skills 规范](https://agentskills.io/specification)校验 frontmatter，项目级同名技能优先，越界链接与损坏元数据警告后跳过；[`read_skill`](../../src/kvagent/tools/skills/read_skill.py) 是全部技能共用的唯一加载工具，复用 [`_file_pages`](../../src/kvagent/tools/_file_pages.py) 的分页与 50 KiB 上限。MCP 位于 [`src/kvagent/tools/mcp/`](../../src/kvagent/tools/mcp)：`config.py` 用 Pydantic 解析显式 YAML 配置（凭证为 SecretStr，`${VAR}` 仅在创建客户端时展开），`client.py` 通过官方 SDK 连接 Streamable HTTP、分页发现工具并按白名单适配为 `mcp__<server>__<tool>`，超时、协议错误与断线提示重跑且不自动重放。SDK 仅在配置 MCP 时导入，默认环境可独立运行内置工具与 Skills。离线验收见 [Phase 3 记录](../acceptance/phase3-skills-mcp.md)。

## 实现顺序

[agent_loop](../../src/agent_core/agent/loop.py) 已支持串行回填与 `concurrency_safe` 安全分组并行。下表 1–4 项已落地：Coding 工具位于 [`src/kvagent/tools/coding/`](../../src/kvagent/tools/coding)，Research 位于 [`src/kvagent/tools/research/`](../../src/kvagent/tools/research)，示例 CLI 位于 [`examples/minimal_agent.py`](../../examples/minimal_agent.py)；`src/kvagent` 已加入 [wheel 包清单](../../pyproject.toml)，Core 仍可独立使用。离线与本地模型结果见 [Phase 2 基础工具验收记录](../acceptance/phase2-basic-tools.md)。

| 顺序 | 交付 | 状态与验收 |
|---|---|---|
| 1 · Phase 2 | 工作区文本 `read`、`grep` | 已实现：[read.py](../../src/kvagent/tools/coding/read.py) 分页、输出上限和路径边界；[grep.py](../../src/kvagent/tools/coding/grep.py) 封装本地 `rg`，缺失时省略并提示。Faux 驱动真实文件，检查第二轮输入与按 ID 回填 |
| 2 · Phase 2 | [示例 CLI](../../examples/minimal_agent.py) | 已实现 readonly / coding / research 预设。本地 Chat 已跑通 `read`/`grep` 真实调用、按 ID 回填与最终回答，见[集成测试](../../tests/integration/test_agent_read.py) |
| 3 · Research | `web_search`、`web_fetch` | 已实现协议与 [TavilyProvider](../../src/kvagent/tools/research/providers/tavily.py)，离线用固定语料与 HTTPX 模拟响应测试；真实 Tavily 集成测试默认跳过，需显式开启 |
| 4 · Coding | `write`、`edit`，再加 `bash` | 已实现，见 [write.py](../../src/kvagent/tools/coding/write.py)、[edit.py](../../src/kvagent/tools/coding/edit.py)、[bash.py](../../src/kvagent/tools/coding/bash.py)。临时工作区验证写后读、编辑冲突整批失败、命令取消和输出截断 |

先落地 `read`，因为它能用一个临时文件验证真实 I/O、工具协议和模型续轮，无需搜索服务或写权限。并行工具已按 [Agent Core](02-agent-core.md) 实现：`AgentTool.concurrency_safe` 默认独占，`agent_loop(max_tool_concurrency=...)` 限制组内并发；首版只对 `read`、`grep`、`web_search`、`web_fetch` 开放。进度推送、MCP 客户端池和按 KV 预算合并工具仍后置。

## 工具定义与执行

`agent_loop` 的 `tool_timeout_s` 和 CLI 的 `--tool-timeout SECONDS` 默认 300 秒，接受有限正数。持久化会话沿用创建时的值。每次调用通过校验、获得执行机会后才开始计时。Bash 可通过参数 `timeout` 缩短或延长本次时限。MCP 和检索服务自身的网络超时仍然有效。

超时按原调用 ID 回填 `is_error=True`，保留同批其他结果。用户取消时整批未提交结果丢弃。超时通过异步取消执行，Bash 会清理进程组。阻塞线程或远端已开始的操作可能继续执行。

恢复时先确认原工作区仍为有效目录且规范路径未变。MCP 注册时使用原服务器名、远端工具原名和端点 URL 的组合摘要作为来源。展示名经过字符替换、截断或消除重名后，仍须同时匹配展示名、来源和完整定义才能绑定。无法确认来源时禁止执行。

沿用现有 [AgentTool](../../src/agent_core/agent/types.py) 和 [ToolDefinition](../../src/agent_core/ai/types.py)。应用用工厂函数绑定工作区、超时或检索后端，向 `agent_loop(tools=...)` 传入工具列表。

| 字段 | 当前约定 |
|---|---|
| `definition` | `ToolDefinition(name, description, parameters)`，声明模型看到的名称、英文说明和 JSON Schema |
| `execute` | 异步接收已校验的参数字典，成功返回文本。失败抛出带可操作提示的普通异常。外部取消清理后继续传播 |
| `timeout_parameter` | 默认空。仅 Bash 指定 `timeout`，用户或模型显式传值后由执行器校验并执行该时限 |
| `concurrency_safe` | 默认 `False`（独占）。为 `True` 时，连续调用可进入同一安全组按上限并发；工具实现仍需保护跨会话共享资源 |

调用 ID、Schema 校验、`ToolResultMessage` 和结果排序由循环统一管理。工具负责业务约束，例如实际路径是否允许访问。不能把失败包装成普通成功字符串，返回空搜索集合则属于正常结果。提示片段和指导语归[应用的 Prompt 组装](03-context.md)。现有接口不传入调用 ID、进度回调或独立取消令牌，也不要求返回结构化元数据。

持久化会话恢复时，模型看到的工具声明固定来自保存的快照，`tools` 只提供当前获准的执行器。当前工具必须与旧声明同名、同来源且完整定义一致才进入执行表；缺少 `rg`、MCP 未重新授权或不可达、同名工具 Schema 改变、新增加工具或 Skill 都不获得权限。失效旧调用由 Core 按原调用 ID 回填 `is_error=True` 的不可用说明，同批其他结果保留，历史调用与结果不改写。具体绑定规则与验收见[会话运行时](05-runtime.md)和 [Phase 4 验收记录](../acceptance/phase4-session-persistence.md)。

Coding 工具保留 Pi 的参数拼写和适用的英文说明。用快照标出工作区限制、文本模式等差异，不向模型宣告未实现的能力。复用上游文本、源码或测试样例时记录来源、提交和修改，保留版权及许可。模型需要的来源、分页提示和截断信息写入返回文本。

### 与 Pi a56b83d2 的差异

工具定义和提示快照位于 [tests/agent/snapshots/](../../tests/agent/snapshots)，由 CLI 测试与实际请求对照。模块 docstring 记录了来源、提交和 MIT 许可。

| 工具 | 保留 | 首版差异 |
|---|---|---|
| `read` | `path/offset/limit`、分页提示 | 文本继续只读工作区内 UTF-8 普通文件并按行分页；另按内容头识别图片并返回文本说明加一张规范化图片，合法的行参数只对文本生效；解析符号链接并拒绝越界路径 |
| `grep` | `pattern/path/glob/ignoreCase/literal/context/limit` | 封装本机 `rg`，装配时探测，缺失时提示并省略；输出相对路径，受命中数和 50 KiB 限制。前置上下文超限时优先显示首条命中并提示截断 |
| `write` | `path/content` | 仅工作区内；按规范路径串行，同目录临时文件原子替换，失败清理 |
| `edit` | `path/edits[{oldText,newText}]` | 精确匹配，不做模糊匹配；整批校验后一次原子写入，写入前确认文件未被外部改动 |
| `bash` | `command/timeout` | 绑定工作区执行，合并输出保留尾部；超限时完整输出写入受控临时文件；仅通过 coding 预设显式开启 |
| `web_search` / `web_fetch` | 新增 Research 工具 | 参数与输出格式和具体后端无关；在线用 URL 作为 `source`，固定语料用稳定文档 ID |

## 示例 CLI 的终端展示

[示例 CLI](../../examples/minimal_agent.py) 的 `stdout` 只写模型可见正文增量，工具诊断写到 `stderr`，退出码不受展示选项影响。每次运行独立创建渲染器；用 `(turn, call.id)` 关联 `ToolStart` 与 `ToolEnd`，显示按开始通知递增的短序号。工具耗时从 `ToolStart` 计到 `ToolEnd`，包含参数校验和工具执行，不包含并发安全组的排队等待；取消后清空未结束记录，不打印成功。

| 工具 | 开始摘要 | 成功摘要 |
|---|---|---|
| `read` | 路径、显式 `offset` / `limit` | 本次返回字节数 |
| `grep` | `pattern`、`path`、`glob` | `no matches` 或本次返回字节数 |
| `write` | 路径、写入字节数（隐藏正文） | 写入成功 |
| `edit` | 路径、编辑块数（隐藏新旧文本和 diff） | 替换成功 |
| `bash` | 命令名与安全的简短预览，敏感或复杂命令只显示命令名 | 执行成功、返回量或无输出 |
| `web_search` | 查询摘要、显式 `limit` | 无结果或本次返回字节数 |
| `web_fetch` | 来源、显式 `offset` / `limit` | 本次返回字节数 |

返回量一律按 `ToolResultMessage.content` 的 UTF-8 字节数计算，包含工具附加说明；不把展示文本当作完整文件大小、搜索总命中数或网页全文长度。只展示已解析且类型正确的参数，单行摘要最多 160 字符；控制字符、常见凭证、URL 用户信息、查询串和片段会被隐藏。未知工具或解析失败的调用只显示名称与序号，不回退到 `raw_arguments`。参数校验失败和截断回填同样产生 `ToolEnd`，错误取首行并限制在 300 字符内，默认不重复打印。

`--show-thinking` 按到达顺序实时显示服务返回的推理片段，不改变模型的 reasoning 配置，无推理事件时不打印标题。`--verbose` 展开工具返回文本，仍受工具自身的分页和截断约束，不读取 Bash 完整日志；它隐藏终端控制字符，但内容可能包含本地文件、命令输出或网页中的敏感信息，帮助文本会提示这一点。`--verbose` 不开启推理显示，两个开关可以独立组合且各显示一次。

## Phase 2 验收场景

临时工作区的 `meeting.txt` 写入一个每次测试新生成的房间号。只告诉模型文件名和要查的字段，工具清单只含 `read`。从事件和实际请求历史分别检查以下三件事。

1. 第一轮请求读取该文件，完整流关闭后才执行。工具确实返回测试值。
2. 第二轮输入中的助手调用和 `ToolResultMessage` ID 一致，工具结果来自文件，CLI 没有自行追加消息或发起第二次推理。
3. 最终回答包含测试值，运行以 `COMPLETED` 结束，正文只展示一次。仅有正确答案或仅有 `ToolStart` 都不足以证明工具实际执行。

离线测试由 Faux 指定调用，读取真实临时文件。集成测试用 [示例目录](../../examples/models.yaml) 中的 `local-chat/fast`，让模型自行决定调用。两者分别记录，Phase 1 的模型接口验收不计作本项结果。

该场景已由 [tests/tools/test_read.py](../../tests/tools/test_read.py)、[tests/agent/test_cli.py](../../tests/agent/test_cli.py) 与 [tests/integration/test_agent_read.py](../../tests/integration/test_agent_read.py) 覆盖。集成测试在模型没有调用工具时直接失败，只猜中随机值不计为通过；代码定位场景额外验证先 `grep` 再按行号 `read`，且首个 `grep` 结果不含答案。

## Research 工具

| 工具 | 行为 |
|---|---|
| `web_search(query, limit)` | 返回排序后的标题、来源标识、摘要。评测时使用固定索引，演示时可选择在线搜索 |
| `web_fetch(source, offset, limit)` | 按 URL 或文档 ID 取正文，保留来源、段落位置与下一页指针，允许模型引用证据 |

固定语料和在线搜索共用接口，运行记录注明检索后端、索引版本和参数。固定语料模式只接受本地文档 ID，遇到缺失文档返回明确错误。在线模式限制响应大小、超时和可访问目标。网页内容一律作为资料处理，不能改变工具权限。Research 默认不开放 Shell 或写文件。

Tavily 的 `web_search` 和 `web_fetch` 共用错误分类。Provider 先按 HTTP 状态码判断请求是否成功，保留错误类型、状态码和可重试标记。工具向模型和 CLI 返回预定义的错误说明，避免转发代理错误正文、网络异常原文或 HTTP 200 响应中 `failed_results` 的错误详情。

## Coding 工具

| 工具 | 首版应观察到的行为 |
|---|---|
| `read(path, offset?, limit?)` | 文本限工作区内 UTF-8 普通文件。起始行从 1 计，按行分页，截断时提示下一次读取位置。单行本身超限时给出明确提示，避免重复请求同一页。图片按有界文件头识别，忽略合法行参数，返回英文说明和图片块 |
| `bash(command, timeout?)` | 在会话工作目录执行，合并输出并保留尾部。Shell 退出后清理仍持有管道的同组进程，限时等待输出结束。超长输出存入临时文件，成功关闭后才返回路径。创建、写入、刷新或关闭失败时尝试删除残缺文件，保留输出尾部、命令状态和保存失败原因 |
| `edit(path, edits)` | 接收 `edits[{oldText,newText}]`，同批替换基于原文件。匹配不唯一或区间重叠时整批失败 |
| `write(path, content)` | 创建或覆盖文件，按需创建父目录。新文件遵循进程 umask，替换时保留原权限。与 `edit` 共用路径锁，取消时等待已启动的原子写入完成再释放锁 |
| `grep / find / ls` | 按预设启用，限制结果数并报告截断，避免默认重复声明相似工具 |

对照 Pi 快照，`read` 与 `bash` 的文本截断初值为 2,000 行或 50 KiB，任一先到即截断。默认 Coding 四件套为 `read / bash / edit / write`。启用 Shell 需使用受信或隔离的工作区，文件工具的路径校验无法约束任意 Shell 命令。

`read` 图片分支读取整张图片，首版支持 JPEG、PNG、静态 WebP、静态 GIF 和 BMP，按内容识别而不依赖扩展名；动图、损坏图片和不支持的格式明确报错。首版请求级上限为源文件 16 MiB、解码前 2,400 万像素、长边 2,000 像素、单张 base64 负载 4.5 MiB、单次请求 8 张且合计 16 MiB base64。图片在 worker thread 中分块读取并检查取消，校正 EXIF 方向、去非必要元数据、处理透明通道并统一输出 PNG/JPEG；源文件与解码限制先于完整像素解码检查。`read_skill` 不读取图片。仅在模型配置 `supports_images: true` 且视觉依赖可用时，示例 CLI 的 readonly/coding 预设启用图片说明；纯文本模型读到图片时得到可读的工具错误并可继续下一轮。终端普通和 `--verbose` 展示只显示 MIME/尺寸概况，不输出字节、Base64 或 Data URL。

## MCP 客户端与连接隔离

当前 [`open_mcp_tools`](../../src/kvagent/tools/mcp/client.py) 为每个服务单独启动任务，在同一任务内建立和关闭 SDK 会话。运行中断线只影响该服务，Core 按原调用 ID 回填失败结果并提示远端执行结果未知，继续处理其他工具。客户端不会自动重放调用。外部取消工具或整个运行时仍传播取消信号。

同一次运行按服务名排序，所有服务共用一个工具注册名集合。例如 `my.server` 和 `my_server` 都提供 `search` 时，第二个同名项追加稳定的摘要后缀，若仍冲突再加序号。注册名最多 64 个字符，调用始终使用各自的原始远端工具名和会话。

### 后续的 Daemon 客户端池

Daemon 按服务器配置、身份和工作区隔离连接。仅无会话私有状态且隔离范围相同的连接可复用。首次连接发现工具，按白名单过滤并处理名称冲突，再生成会话快照。外部工具走相同的参数验证、输出限制、取消和事件链路。

断线可重建连接，已发出且结果未知的写操作不自动重放。重新发现的 Schema 若改变，发出 `prefix_invalidated`，暂停不兼容的工具并提示新建会话，禁止在运行中静默替换声明。

## 验收

用同一临时目录对照 Pi 的分页边界、多处编辑、歧义匹配、输出截断和退出码。用固定检索桩检查引用可追溯。用两个权限不同的会话共用 MCP 服务，验证白名单隔离、取消不影响其他会话、重连后 Schema 漂移可见。

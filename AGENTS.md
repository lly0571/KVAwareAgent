# KVAwareAgent 开发指南

适用于整个仓库。默认用中文沟通和撰写项目文档。代码标识符使用英文，保留上游 Prompt 和工具协议的原文与字段名。

## 开始工作

1. 查看 `git status --short --branch`，保留用户已有的修改和未跟踪文件。
2. 从 [项目首页](README.md) 了解目标与路线图，按 [架构索引](docs/README.md) 选读相关的 [模块设计](docs/modules/) 和 [验收记录](docs/acceptance/)。历史草案和本地计划可能未纳入版本控制。
3. 用当前工作树的源码、测试和配置确认行为。首页的阶段标签、设计示例和历史测试数可能滞后。发现差异时说明原因，在任务范围内同步文档。

当前可运行路径是 [示例 CLI](examples/minimal_agent.py) 在进程内组装工具、Prompt 和上下文策略，调用 Agent Loop 直连 Chat。上下文管理、多模态输入、Skills 和 MCP 客户端、首版会话持久化（`kvagent.store`、`kvagent.runtime`、SQLite、跨进程恢复）已接入。工作树中另有轮次前缀观测与 SWE-bench Verified 基线运行器。常驻 Daemon、KV 准入和跨节点调度仍在设计中，按任务推进，避免预建空模块。

## 架构和依赖方向

根项目打包 `src/agent_core` 和 `src/kvagent`。应用负责组装，`agent_core.agent` 依赖 `agent_core.ai` 的 Chat 接口，AI Layer 可独立使用。两层内核都不导入 `kvagent`、示例、评测器、数据库或 UI。

| 实现入口 | 职责与对应测试 |
|---|---|
| [agent_core.ai](src/agent_core/ai/README.md) | Chat、Embedding、Rerank、Decision 和离线 Faux。Provider 管理客户端，API 适配器转换请求、流和错误，封装厂商 SDK 类型。见 [模型配置](examples/models.yaml) 与 [tests/ai](tests/ai/)。 |
| [agent_core.agent](src/agent_core/agent/README.md) | `agent_loop` 接收 `stream_fn`、`AgentTool`、只读事件回调 `on_event` 和可选的 `transform_context`。[context/](src/agent_core/agent/context/) 管理估算、预算、Compact 和内存检查点。见 [tests/agent](tests/agent/)。 |
| [kvagent.prompts](src/kvagent/prompts/README.md) | `build_prompt` 按实际工具、预设、项目指令和技能清单构建 `PromptSnapshot`。修改模板或工具定义时核对 [请求快照](tests/agent/snapshots/) 和 [Prompt 测试](tests/agent/test_prompts.py)。 |
| [kvagent.tools](src/kvagent/tools/) | `coding/`、`research/`、`skills/`、`mcp/` 提供工具。工具行为见 [tests/tools](tests/tools/)，预设、命令行和输出见 `tests/agent/test_cli*.py`。 |
| `src/kvagent/router/` | `TurnHashObserver` 包装主请求流，`NodePrefixIndex` 按节点记录输入边界。见 `tests/router/`。 |
| `src/kvagent/store/` | SQLite 会话库：不可变快照、完整消息编解码、Run/Turn 短事务与检查点。见 `tests/session/test_store.py`。 |
| `src/kvagent/runtime/` | `SessionManager`：会话锁、模型授权、工具声明/执行绑定、取消、关闭与中断恢复。见 `tests/session/test_runtime.py`。 |
| `evals/swe-bench/` | Verified 作答、补丁交接、官方评分和报告。先读该目录的 `README.md`，离线测试在 `tests/evals/`，指标见 [评测设计](docs/modules/09-evaluation.md)。 |

### 容易破坏的约定

- **模型与流**。`ModelRef(provider_id, model_id)` 定位配置，`model` 是后端名称，`api` 注册项决定调用能力。图片需显式开启 `supports_images`，保留 `InputContent` 中文本和图片的顺序。单次覆盖采样、reasoning 或 `extra_body` 不得污染其他请求。只由一层重试，交付有效增量后不自动重放。
- **工具批次**。先关闭推理流，再执行校验通过的调用。若响应被截断，整批工具都不执行。只有连续的 `concurrency_safe` 调用可并行，组内受 `max_tool_concurrency` 限制，独占调用隔开前后两组。按原 ID 和顺序将助手请求与整批结果一起提交。取消时关闭流、取消并等待子任务，继续传播取消信号，每次运行只发一次 `RunEnd`。
- **上下文**。每次运行固定系统文本和工具快照。变换只作用于隔离副本，Compact 按完整工具批次切分，所有摘要段成功后才提交检查点。仅在明确超窗且该轮尚无有效正文、推理或工具增量时允许恢复一次，恢复和摘要不额外消耗逻辑轮次。
- **前缀观测**。静态 `prefix_hash` 保持确定性，避免动态时间或随机 ID。轮次哈希与实际请求的 `wire_projection` 保持一致，跳过含图输入和独立摘要。先查再登记，只有收到 `StreamDone` 才登记。逻辑共享量不代表引擎命中，`cache_read_tokens` 缺失为 `None`，显式零值保留。观测不得改变请求、顺序和准入预算。

### CLI 与权限

- 默认 `readonly` 提供 `read / grep`，缺少 `rg` 时禁用 `grep`。`coding` 增加 `write / edit / bash`，工作目录无法限制任意 Shell 命令，只在可信或隔离环境启用。`research` 使用 `web_search / web_fetch`。回答正文写 stdout，工具、推理和上下文诊断写 stderr。
- `readonly` 和 `coding` 默认只注入工作区根目录的 `AGENTS.md`，`research` 不自动注入。修改本文件会改变以本仓库为工作区的静态前缀。技能从项目和用户的 `.agents/skills/` 发现，同名时项目优先，正文由 `read_skill` 按需加载。测试时可分别用 `--no-project-instructions` 和 `--no-skills` 隔离环境。
- 仅显式传入 `--mcp-config` 才连接 Streamable HTTP 服务。按[配置示例](examples/mcp.yaml)用远端原名授权工具。`readonly` 仅约束内置工具，远端工具仍可能写入。只有配置和会话都明确允许时才可将上下文发送给云端模型。

## 开发环境

使用 Python 3.12 及以上版本，保持对 3.12 的兼容。用 uv 管理项目内的 `.venv`，依赖和工具配置见 [pyproject.toml](pyproject.toml)。不要向系统 Python 或共享 Conda 环境安装项目依赖。

在仓库根目录执行 `uv sync --locked` 即可开发内核和运行示例 CLI。修改依赖后在对应项目目录运行 `uv lock`，检查变更并将锁文件与配置一同提交。

- 图片处理加 `--extra vision`（Pillow），MCP 客户端加 `--extra integrations`。部分本地 MCP 测试还需要 `--extra runtime` 提供的 uvicorn。`cli` 是可选交互组件，示例使用 argparse。
- 全部可选依赖用 `uv sync --locked --all-extras`。运行时给 `uv run` 加相应的 `--extra` 或 `--all-extras`。已同步的环境可用 `uv run --no-sync` 复用。若默认缓存不可写，可设置 `UV_CACHE_DIR="$PWD/.local/uv-cache"`。
- SWE-bench 运行器用根项目环境，入口为 `PYTHONPATH=evals/swe-bench uv run --no-sync python -m swe_bench_eval --help`。数据导出与官方评分使用独立的 Python 3.12 环境，在 `evals/swe-bench/` 下用该目录的 `uv.lock` 执行 `uv sync --locked`。根项目的 `--all-extras` 不包含评分器。

先运行相关测试，再按影响范围扩大验证。以下命令在仓库根目录执行。需要覆盖所有可选依赖且保留原有 `.venv` 时，可用 `uv run --isolated --locked --all-extras pytest -q -rs -m "not integration"`。

```bash
uv run --locked python examples/minimal_agent.py --help
uv run --locked ruff format --check .
uv run --locked ruff check .
uv run --locked pyright
uv run --locked pytest -q -rs -m "not integration"
```

检查 `-rs` 输出，缺少可选依赖、命令或服务会导致跳过。未收集或跳过的用例不能计为通过。外部服务、真实模型或 GPU 用例标记为 `@pytest.mark.integration`，按 [集成测试配置](tests/integration/conftest.py) 准备服务后用 `uv run --locked --all-extras pytest -q -rs -m integration` 单独运行。Tavily 在线验收还需显式设置 `KVAGENT_RUN_TAVILY_TESTS=1` 和 `TAVILY_API_KEY`。

## Python 代码风格

- 遵循 PEP 8，用 Ruff 格式化，目标行宽 88。模块、函数、变量使用 `snake_case`，类使用 `PascalCase`，常量使用 `UPPER_SNAKE_CASE`。
- Python 注释和文档字符串遵循 [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)。模块、公开类、函数和方法使用三双引号 docstring。首行概述行为，详细说明前空一行。按需使用 `Args:`、`Returns:`、`Yields:`、`Raises:` 和 `Attributes:`，说明参数约束、返回语义和调用方需要处理的异常。生成器用 `Yields:` 描述逐项输出。已有类型标注时不重复类型。
- 行内注释用 `# `，解释非显然的约束和设计原因。修改逻辑时同步修订相关注释。Ruff 按 Google 约定检查 docstring，测试用例可省略 docstring。
- 公共 API、异步事件和工具协议写明参数与返回类型。用 `Protocol` 描述可替换行为，配置和外部输入在边界校验。避免把裸字典、`Any` 和 SDK 对象跨层传递。
- 异步网络请求使用 HTTPX 或异步 SDK。Requests 仅用于同步调用，接入异步工具时隔离阻塞操作。用上下文管理器或 `finally` 释放资源，不要吞掉取消信号。
- 参考 Pi 时验证可观察行为，保留工具参数拼写和英文说明。复用源码、Prompt 或测试样例时记录来源、版本与修改，并保留相应版权及许可声明。

## 测试与交付

- 默认用 Faux Provider、固定响应和临时目录做离线测试，隔离用户技能目录和真实凭证。修复缺陷时补回归用例。
- 改流式处理时覆盖交错工具参数、尾包用量、断流与取消。改循环时检查事件快照、并发分组、失败回填和历史隔离。改序列化或上下文时比较请求快照，覆盖图片、压缩和一次超窗恢复。
- 首轮单卡实验只读引擎指标。改调度策略时用同一负载与调优后的固定并发对照，报告成功率、每小时正确任务数和长任务等待。区分模拟、重放和真机结果。缓存命中率用于解释结果，[历史观测](docs/MOTIVATION.md) 不能充当优化收益。
- 文档变更检查相对链接、代码块和配置示例。临时计划放在 `plans/`，本地材料放在 `.local/`。不要提交凭证、会话数据库、原始轨迹或含私有数据的样例。
- 提交时按单一目的组织变更，使用 Conventional Commits，例如 `feat(ai): 支持流式工具调用`。交付时说明修改范围、实际验证结果和未验证项。

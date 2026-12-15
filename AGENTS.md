# KVAwareAgent 开发指南

适用于整个仓库。默认用中文沟通和撰写项目文档。代码标识符使用英文，保留上游 Prompt 和工具协议的原文与字段名。

## 开始工作

1. 查看 `git status --short --branch`，保留用户已有的修改和未跟踪文件。
2. 从 [README](README.md) 确认当前阶段，从 [架构索引](docs/README.md) 找到相关模块。只读本次任务涉及的设计与验收用例。历史草案位于本地忽略目录，当前设计以 `docs/modules/` 为准。
3. 对照现有代码、测试和配置确认实现状态。设计稿中的路径、命令、阈值和示例均可能尚未落地。发现行为与文档不一致时说明差异，并在本次改动范围内同步更新。

当前处于 Phase 2。AI Layer、最小 Agent Loop 与基础工具（工作区 `read / grep / write / edit / bash`、Research `web_search / web_fetch`、示例 CLI 与并行工具调用）已实现并通过离线测试，本地 Chat 的 read/grep 集成验收已通过。下一步完善上下文管理、Skills、MCP、会话持久化和评测基线，再实现 KV 调度与多端接入。按当前任务推进，避免提前搭建后续阶段的空模块。

## 架构和依赖方向

模块名称表示职责，具体包路径以工程初始化结果为准。应用依赖 Agent Core，Agent Core 依赖 AI Layer 的 Chat 接口。AI Layer 也可被应用独立调用。

| 设计入口 | 修改时保持的边界 |
|---|---|
| [01 AI Layer](docs/modules/01-llm.md) | Provider 工厂管理服务实例和客户端，API 适配器转换请求、流与错误。厂商 SDK 类型止于适配器。先实现 Chat 和离线 Faux，再扩展 Embedding、Rerank、Decision，语音能力后置。 |
| [02 Agent Core](docs/modules/02-agent-core.md) | 当前通过 `stream_fn`、`AgentTool` 和只读的 `on_event` 回调接入。上下文变换、工具钩子、插话与追加后续实现。Core 可独立运行，不导入 Router、SQLite、Daemon 或 UI。 |
| [03 上下文](docs/modules/03-context.md) · [04 工具](docs/modules/04-tools.md) | Research 与 Coding 共享循环。应用组装 Prompt、Skills 和获准工具。工具参数先校验，结果按原调用 ID 和顺序回填。禁止执行截断的工具调用。 |
| [05 运行时](docs/modules/05-runtime.md) · [08 接入](docs/modules/08-interfaces.md) | 示例 CLI 可直接运行 Core。多会话阶段由单个 Daemon 持有会话、连接池和调度预算。正式 CLI、WebUI、ACP 与 MCP 桥通过协议接入。 |
| [06 准入](docs/modules/06-admission.md) · [07 路由](docs/modules/07-routing.md) | Router 负责准入、亲和、优先级、权重和外溢。首轮单卡实验只读引擎指标。只有配置和会话都明确允许时才能向云端发送上下文。 |
| [09 评测](docs/modules/09-evaluation.md) | 用同一份执行轨迹计算任务质量、有效吞吐和端到端延迟。区分模拟、负载重放和真机结果。 |

### 容易破坏的约定

- `ModelRef(provider_id, model_id)` 定位一条用户配置，`model` 是发给后端的名称。`api` 注册项决定调用能力。不要增加重复的 `kind` 或按模型名称猜测能力。
- 采样、reasoning 和 `extra_body` 默认值归模型配置。单次覆盖不得污染其他请求。保留显式的零值，缓存反馈缺失记为 `None`。
- 每次推理只由一层执行重试。已交付有效增量后不自动重放。取消和异常都要关闭流、回收租约。等待工具期间不占推理槽，每次运行只发一次 `RunEnd`。
- 会话固定预设版本和工具快照。静态前缀保持确定性，避免注入动态时间或随机 ID。Compact 保持工具请求与结果成对，更新复用估计，不假定 GPU 缓存已释放。

## 开发环境

使用 Python 3.12 及以上版本，保持对 3.12 的兼容。用 uv 管理项目内的 `.venv`，依赖和工具配置见 [pyproject.toml](pyproject.toml)。不要向系统 Python 或共享 Conda 环境安装项目依赖。

首次创建锁文件用 `uv sync --python 3.12`。已有 `uv.lock` 时使用 `uv sync --locked`。修改依赖后运行 `uv lock`，检查变更并将锁文件与配置一同提交。

| 环境 | 同步命令（已有锁文件） |
|---|---|
| AI Layer、Agent Core 和默认开发工具 | `uv sync --locked` |
| 交互式 CLI | `uv sync --locked --extra cli` |
| FastAPI、SQLite 和 Prometheus | `uv sync --locked --extra runtime` |
| MCP 与 ACP | `uv sync --locked --extra integrations` |
| 完整开发环境 | `uv sync --locked --all-extras` |

先运行与变更相关的测试，再按影响范围扩大验证。按需在 `uv run` 后加上对应的 `--extra` 或 `--all-extras`。尚无测试时明确说明，不能把未收集到测试视为通过。

```bash
uv run ruff format --check .
uv run ruff check .
uv run pyright
uv run pytest -q -m "not integration"
```

外部服务、真实模型或 GPU 用例标记为 `@pytest.mark.integration`，准备好环境后用 `uv run --all-extras pytest -q -m integration` 单独运行。

## Python 代码风格

- 遵循 PEP 8，用 Ruff 格式化，目标行宽 88。模块、函数、变量使用 `snake_case`，类使用 `PascalCase`，常量使用 `UPPER_SNAKE_CASE`。
- Python 注释和文档字符串遵循 [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html#38-comments-and-docstrings)。模块、公开类、函数和方法使用三双引号 docstring。首行概述行为，详细说明前空一行。按需使用 `Args:`、`Returns:`、`Yields:`、`Raises:` 和 `Attributes:`，说明参数约束、返回语义和调用方需要处理的异常。生成器用 `Yields:` 描述逐项输出。已有类型标注时不重复类型。
- 行内注释用 `# `，解释非显然的约束和设计原因。修改逻辑时同步修订相关注释。Ruff 按 Google 约定检查 docstring，测试用例可省略 docstring。
- 公共 API、异步事件和工具协议写明参数与返回类型。用 `Protocol` 描述可替换行为，配置和外部输入在边界校验。避免把裸字典、`Any` 和 SDK 对象跨层传递。
- 异步网络请求使用 HTTPX 或异步 SDK。Requests 仅用于同步调用，接入异步工具时隔离阻塞操作。用上下文管理器或 `finally` 释放资源，不要吞掉取消信号。
- 参考 Pi 时验证可观察行为，保留工具参数拼写和英文说明。复用源码、Prompt 或测试样例时记录来源、版本与修改，并保留相应版权及许可声明。

## 测试与交付

- 默认用 Faux Provider、固定响应和临时目录做离线测试。真实模型、GPU、在线检索和付费 API 的集成测试单独运行。修复缺陷时补回归用例。
- 改流式处理时覆盖交错工具参数、尾包用量、断流与取消。改循环时检查事件顺序、工具失败、`steer` 与 `follow_up` 的消费时机。改 Prompt 或序列化时比较请求快照。
- 改调度策略时给出同一负载下的基线对照，至少包含调优后的固定并发。报告成功率、每小时正确任务数和长任务等待。缓存命中率用于解释结果。[历史观测](docs/MOTIVATION.md) 不能充当优化收益。
- 文档变更检查相对链接、代码块和配置示例。临时计划放在 `plans/`，本地材料放在 `.local/`。不要提交凭证、会话数据库、原始轨迹或含私有数据的样例。
- 提交时按单一目的组织变更，使用 Conventional Commits，例如 `feat(ai): 支持流式工具调用`。交付时说明修改范围、实际验证结果和未验证项。

# `kvagent.prompts` · Prompt 组装与静态前缀

[模块设计](../../../docs/modules/03-context.md) · [上下文管理](../../agent_core/agent/context/) · [测试](../../../tests/agent/test_prompts.py)

`build_prompt(...)` 把预设、实际工具、项目指令、技能清单、模型身份和工作目录组装成不可变的 `PromptSnapshot`。快照保存分段文本、显示顺序的工具定义、`AGENTS.md` 来源与内容摘要，以及只对静态前缀计算的 `prefix_hash`。运行开始时构建一次；普通续轮、工具结果、按需加载的正文和压缩都不改变它。

## 分段顺序

| 顺序 | 分段 | 说明 |
|---|---|---|
| 1 | `preamble` | Coding/Readonly 共用 `coding.md`，按权限调整措辞；Research 使用 `research.md` |
| 2 | `tools` | 只列实际声明的工具；内置工具按固定顺序，外部工具按名称排序 |
| 3 | `rules` | 工具模块的 `PROMPT_GUIDELINES`、Research 指导语与通用规则，按首次出现去重 |
| 4 | `docs` | 只列工作区中实际存在的 `README.md` 和 `docs/README.md`；Research 不暴露本地文档 |
| 5 | `addendum` | `append_system_prompt` |
| 6 | `project_context` | 工作区根目录 `AGENTS.md`，带来源路径和 SHA-256 内容摘要 |
| 7 | `skills` | 只列当前工具能够加载的技能：名称、描述、位置和加载工具 |
| 8 | `model` | 实际后端模型名、Provider ID 和模型配置 ID |
| 9 | `cwd` | Readonly/Coding 的规范化工作目录；Research 省略 |

角色段为纯文本，其余分段用与名称相同的标签包裹，空段省略。`custom_prompt` 替换第 1–4 段并保留后续分段；`force_system_prompt` 优先级最高，完整文本逐字成为系统提示。实际可调用范围始终由工具注册表决定。

## 项目指令与技能来源

- 项目指令只读取 `<workspace>/AGENTS.md`，不向父目录搜索。文件不存在时跳过；越界符号链接、非普通文件和读取失败抛出 `ProjectInstructionsError`，CLI 会明确提示并跳过注入，不把未受信内容放进 Prompt。
- 技能只消费工具层已经解析的 `SkillInfo` 清单。`loader` 指向的获准工具不在当前工具列表中时，该技能不会出现在 `skills` 段。正文由工具层在需要时加载，不参与静态前缀。
- 技能发现、目录约定与解析由 `kvagent.tools.skills` 负责；本包不重复扫描目录。

## 相对 Pi `a56b83d2` 的来源与差异

分段方式、英文工具提示语和摘要 Prompt 的结构参考 Pi（earendil-works/pi，commit `a56b83d2`，MIT License）的 `system-prompt.ts` 与 `compaction/compaction.ts`。仓库内的工具 `PROMPT_SNIPPET` / `PROMPT_GUIDELINES` 延续此前工具任务记录的 Pi 适配来源与许可声明。模板文件由本仓库以英文编写，保留 Goal、Constraints & Preferences、Progress、Key Decisions、Next Steps、Critical Context、Sources 七个摘要标题。

与 Pi 的预期差异：

- 模板文本针对本项目重写，不逐字复制上游；产品身份、受工具清单约束的能力和 Research 独立模板是本项目自己的选择。
- 项目上下文只接受工作区根目录 `AGENTS.md`，拒绝越界符号链接；不扫描父目录。
- Research 预设不注入项目指令、不暴露文档和本地工作目录。
- 技能正文从不进入静态前缀；只列当前获准加载工具可读的条目。
- 前缀摘要使用 AI Layer 的确定性序列化，并把协议、后端模型、兼容 Profile 和有效推理档位混入命名空间。
- 压缩输入只把单条工具结果截断到 2,000 字符，并省略隐藏推理；摘要请求沿用主请求的模型配置，使用独立的输出上限，不传工具。

模板通过 `importlib.resources` 读取；构建后的 wheel 已确认包含四个 `.md` 文件，解包后可以正常读取。

## 代码结构

| 文件 | 职责 |
|---|---|
| `builder.py` | 组装分段、选择工具提示语、过滤技能与项目文档 |
| `project.py` | 读取并校验根目录 `AGENTS.md`，记录来源和摘要 |
| `prefix.py` | `PromptSnapshot`、分段类型、命名空间与 `prefix_hash` |
| `templates/` | `coding.md`、`research.md`、`summarize.md`、`update_summary.md` |

# `kvagent.router` · 轮次级前缀哈希与节点索引

[单卡准入](../../../docs/modules/06-admission.md) · [节点放置](../../../docs/modules/07-routing.md) · [设计计划](../../../plans/phase5-turn-level-hash/README.md) · [测试](../../../tests/router/)

静态 [`prefix_hash`](../prompts/prefix.py) 只覆盖系统提示与工具定义，同一预设下的不同任务无法区分。本包在静态前缀之上按轮次边界扩展哈希链，记录每个节点近期处理过的输入，为后续的续轮排序和准入估算提供"当前输入有多少是节点见过的"这一预测。首版**只观测**：不改变请求顺序、模型请求体和准入预算。

## 哈希链

每个节点代表截至某次主推理开始前的完整逻辑输入。

```text
H0 = H(版本, 缓存隔离范围, 有效模板参数, 静态 prefix_hash)
H1 = H(H0, [User])
H2 = H(H1, [Assistant(read A, read B), Result A, Result B])
H3 = H(H2, [Assistant(grep), Result C])
```

- **每次请求重新确定 H0。** 示例 CLI 传入模型配置和 Provider ID。观测器调用 AI Layer 的 [`build_request_body`](../../agent_core/ai/api/openai_completions.py)，从最终请求体提取合并后的模板控制，包括模型默认值、单次 `extra_body`、reasoning 档位和 Profile 补入的默认值（例如 Qwen 的 `preserve_thinking`）。系统提示与工具定义归静态摘要，采样、输出上限、流控制和请求 ID 不计入模板。未知扩展字段保守地参与哈希。
- **只哈希实际回传的历史。** 动态段取请求体中除系统提示外的消息，保留角色、顺序、工具调用 ID、原始参数、工具结果及推理字段名和内容。按 [AI 层的历史回传规则](../../../docs/modules/01-llm.md)，默认保留同 Provider、API 和后端模型的推理，无来源的旧消息视作同源。切换来源或关闭 `replay_thinking` 会过滤推理，正文和工具记录仍在。Token 估算使用相同的 `project_thinking` 投影。模板在服务端如何渲染这些字段仍可能影响实际命中。
- **固定模板兼容入口。** 仅提供预计算的 `root_hash` 时，调用方负责固定系统提示、工具和 Profile。动态段使用 `wire_projection`。缺少模型配置时，带 reasoning 或 `extra_body` 覆盖的请求跳过匹配（`skipped=template`）。无法构建请求投影时记为 `skipped=projection`，由原始调用处理请求错误。
- **段边界。** 第一段是第一条助手消息之前的全部内容（初始请求，或 Compact 后的摘要加新问题）；之后每段从一条助手消息开始，包含整批工具结果和其后的续问，与 Agent Loop 的提交单元和 Compact 单元一致。
- **父哈希参与每段。** 相同的工具结果经由不同历史到达时哈希不同；分叉、改写或回退后，从最后一个共同边界起全部不同，因此"从深到浅取最长匹配"自动退化为可验证的共同边界，Compact 后通常只剩 H0。
- **含图输入跳过。** 图片以 data URL 发送，且批量附件模式下会生成不进入统一历史的合成消息，没有稳定投影。此时记录 `skipped=images`，模型调用照常执行。

编码为带版本与类型标记的结构 → [`canonical_json`](../../agent_core/ai/utils/serialize.py)（键递归排序、数组保序）→ UTF-8 SHA-256。`TURN_CHAIN_VERSION` 随编码规则变化递增。

## 节点索引与观测

| 文件 | 职责 |
|---|---|
| `chain.py` | `compute_root_hash`、`compute_turn_hash`、`split_turn_segments`、`build_chain`，纯函数 |
| `index.py` | `NodePrefixIndex`：每个节点的有界内存哈希表，只存摘要、父摘要、累计输入量、估算来源和完成时间，不存消息正文 |
| `observer.py` | `TurnHashObserver.wrap(stream_fn)`：应用侧接入件；`TurnObservation`：单次主请求的预测与反馈 |

| 时机 | 行为 |
|---|---|
| 主请求准备完成 | 生成候选链，在目标节点索引中从深到浅查找最长匹配。先查询后登记，当前请求不会匹配自身 |
| 主请求成功结束 | 先登记或刷新 H0，使用只含系统提示与工具的独立估算。再登记完整输入，优先取 `usage.input_tokens`，缺失时用预检估算。若输入只有 H0 则仅登记一次 |
| 失败、取消、超窗重试 | 不新增记录。恢复请求按新投影查询，同一轮只登记成功的输入 |
| 含图、独立摘要请求 | 不接入主链 |

只有收到 `StreamDone` 且底层流成功关闭才登记。支持 Agent Loop 在终止事件处立即关闭和直接迭代到结束两种消费方式。缺少终止事件、`StreamError`、关闭失败或取消均不登记。观测回调的普通异常只产生警告，原始结果、错误和取消信号继续传递。

`TurnObservation` 记录的量：

| 量 | 含义 |
|---|---|
| `logical_shared_tokens` | 最长匹配边界的累计输入量，限制在当前输入估计以内 |
| `expected_cached_tokens` | 校准后的命中预测，首版恒为 `None` |
| `cache_read_tokens` | 后端反馈，来自 `Usage.cache_read_tokens`；缺失为 `None`，明确的 `0` 保留为 `0` |

哈希匹配只说明逻辑历史相同，不代表引擎仍持有对应 KV。`logical_shared_tokens` 目前不参与任何调度决策。

## 在最简 Agent 中使用

[示例 CLI](../../../examples/minimal_agent.py) 默认包装主请求流：

```bash
uv run python examples/minimal_agent.py --show-context --kv-node gpu-0 \
    --turn-hash-log turns.jsonl "问题"
```

- `--kv-node`：节点 ID，决定记录归属，默认 `local`。
- `--turn-hash-log`：每次主请求结束时立即追加一行 JSON（`TurnObservation.to_dict()`，不含完整候选链）。取消时已完成请求的日志保留，正在消费的请求记为 `recorded=false`。
- `--show-context`：在 stderr 打印每次主请求的 `[turn-hash]` 行。
- `--no-turn-hash`：关闭观测，`--turn-hash-log` 被忽略。

索引随每次运行新建，因此单次运行内的工具续轮可以命中；跨进程和跨会话的共享需要后续由常驻 Daemon 持有索引。

## 边界

- Agent Core 和 AI Layer 不依赖本包；依赖方向为 `kvagent.router → agent_core`。
- 节点重启、过期或超出容量只清理本地记录，不操作引擎 KV。过期时间和容量为初值，待重放校准。
- 索引按键匹配摘要，不校验父链；父哈希已混入每段摘要，相同摘要即表示整条历史相同。
- 轮次内部的公共内容（例如仅最后一行不同的两份工具结果）是有意接受的低估来源。

## 来源

分段与父哈希的做法参考 [vLLM APC 的父哈希](https://docs.vllm.ai/en/latest/design/prefix_caching/)，仅借鉴思路，未复用其源码。

## 验证

[`tests/router/`](../../../tests/router/) 全部为离线测试，不需要图片依赖或外部服务：

- `test_chain.py`：增量构建与全量重建一致、分叉、相同后缀不同父节点、Compact、模板与隔离范围变化、reasoning 回放；并把 `wire_projection` 与 `build_request_body` 的请求体逐字节对比。
- `test_index.py`：冷启动、最深匹配、跨节点隔离、可控时钟下的过期与容量淘汰、重启清空。
- `test_observer.py`：经真实 Agent Loop 的续轮命中、用量反馈、失败/取消/超窗重试不登记、跨 run 共享，以及开启观测前后请求体、事件和结果一致。另覆盖模板覆盖、推理来源过滤、静态回退、断流、关闭失败和观测回调异常。
- [`test_cli.py`](../../../tests/agent/test_cli.py)：逐请求写入、取消时保留日志及写入失败时保留回答。

预测准确度与调度收益（计划中的第 3、4 步）尚未验证。

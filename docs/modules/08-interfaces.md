# 08 · CLI、WebUI 与外部接入

[模块索引](../README.md) · 拟放在 `server/`、`cli/`、`bridges/`、`web/`

最小 Agent 阶段的示例 CLI 直接调用 Core。引入多会话运行时后，正式入口统一操作同一个本地 Daemon。只有 Daemon 持有 Agent、数据库、连接池和节点预算。CLI、浏览器和 stdio 桥只依赖协议数据结构与客户端，避免多个宿主各自放行一批请求。运行时阶段先交付 CLI 和最少的会话 API，再扩展图形界面及协议。

## 共享控制面

| 拟议接口 | 作用 |
|---|---|
| `GET /api/presets`、`POST /api/presets` | 列出与保存预设，更新生成新版本 |
| `POST /api/presets/{id}/preview` | 返回工具清单、系统段落、前缀估算和易变字段提示 |
| `POST /api/sessions` | 按预设、来源和工作区创建会话，返回会话 ID 和固定版本 |
| `GET /api/sessions/{id}` | 查询阶段、运行结果和授权范围内的历史 |
| `POST /api/sessions/{id}/prompt` | 提交一次运行，以 SSE 返回有序 Agent 事件 |
| `POST /api/sessions/{id}/{action}` | 动作限定为 `steer / follow_up / abort / close`，操作活动运行时校验运行 ID |
| `GET /ws/telemetry` | 推送节点水位、队列、路由和配额摘要，允许丢弃过期展示帧 |

命令响应和运行事件均带会话 ID。流事件另带运行 ID 与单调递增序号。连接断开后可查状态和已落库消息，不能自动重新提交同一任务。显式取消通过运行时传播到排队、推理和工具。服务默认仅本机使用，调试注入默认关闭。

## 两种使用方式

**CLI**。拟提供 `kvagent serve`、`kvagent agent new`、`kvagent run researcher` 和 `kvagent eval smoke`。交互式运行显示工具、来源、答案和错误，轮末附节点、等待时长及已知缓存读取量。支持插话、中止和查看当前预设。初期通过配置文件定义工具和模型池。

**WebUI**。单屏三栏共享选中的会话。左栏编辑预设和工具，预览实际 Prompt。中栏显示问答、工具轨迹、证据和取消操作。右栏按时间对齐队列、节点、工具等待和用量。允许切换到另一会话观察资源竞争。无缓存反馈时显示未知，未做对照实验时不显示估算节省了多少秒。

## 外部宿主

| 入口 | 会话边界与输出 |
|---|---|
| ACP stdio | `session/new` 创建会话，后续 prompt 沿用。文本和工具事件映射为更新，取消映射到当前运行。首版只使用已配置的工具 |
| MCP stdio / HTTP | 固定导出 `list_agents` 与 `run_agent`。每次委派创建独立会话，完成后返回正文、会话 ID 和路由摘要 |
| OpenAI 兼容 HTTP | `/v1/models` 列出 `agent:<id>`，`/v1/chat/completions` 每次调用创建独立会话。只对外传最终回答内容，内部工具由运行时执行 |

对外提供 Agent 与内部使用 [MCP 工具](04-tools.md) 是两个方向。未支持的能力明确返回限制，不宣称全部协议兼容。

## 验收与演示

1. 用 CLI 完成带引用的检索任务，在 WebUI 查看同一会话的工具结果与路由原因。
2. 由外部入口并发委派任务，在同一节点预算下观察短问答与长检索的排队。取消其中一个，其他运行继续。
3. 调试注入仅用于展示故障处理。事件带 `injected=true`，对应运行排除在真实收益报告之外。每个通过实测的宿主记录版本与日期。

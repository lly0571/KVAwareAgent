# Phase 3 多模态输入与工作区图片读取验收

[模块索引](../README.md) · [AI Layer](../modules/01-llm.md) · [上下文](../modules/03-context.md) · [工具](../modules/04-tools.md)

**范围（2026-12-16）**　实现图文消息、`vllm-completions` / `openai-completions` 两种工具图片发送方式、Agent Core 工具返回 `InputContent`、图片尺寸估算、含图摘要检查和检查点、示例 CLI 能力门控与安全展示，以及工作区 `read` 图片分支。

## 实现摘要

- AI Layer：新增 `TextContent`、`ImageContent`、`InputContent`、块遍历与文本提取函数；`ImageContent.from_bytes` 通过可选 `vision` 依赖组的 Pillow 解码、校正 EXIF 方向、去元数据、限制长边/像素/单图 base64 负载并输出 PNG/JPEG，同时用实际图片字节校验声明的 MIME 和尺寸。数据字段不进入 `repr`，确定性序列化只记录哈希和元数据。
- 请求校验：`ChatModelConfig.supports_images` 默认 `false`。两种 Chat API 与 Faux 共用历史配对、图片能力、最多 8 张及合计 16 MiB base64 的请求前校验；能力不足返回 `CapabilityError`，超限或非法配对返回 `ConfigError`，均不发起网络、不消费 Faux 脚本或重试。
- Chat 协议：`vllm-completions` 与 `openai-completions` 共用 `ChatModelConfig`、`OpenAICompletionsAdapter` 和 OpenAI 兼容客户端。`vllm-completions` 在 `role=tool` 中直接发送有序 `text`/`image_url` 块；`openai-completions` 只在工具结果中写稳定附件序号，并在批末追加一条仅用于 HTTP 请求的合成 User 消息逐图标注来源。请求拒绝所选格式时不自动切换协议。
- Agent Core：`AgentTool.execute` 返回 `InputContent`；非法输出改为按原调用 ID 回填受控错误，不再用 `str(output)` 兜底。并行工具逆序完成时仍按请求顺序和原 ID 回填图片。
- 上下文：`HeuristicTokenEstimator` 按图片尺寸估算一次（不按 base64 长度），批末附件方式另计占位、来源标注和合成消息；用量锚点按协议估算新增消息并避免重复计算图片，图文投影变化时重新估算。Compact 把摘要覆盖的图片与角色、工具名、状态、位置标注一起送入视觉摘要。提交检查点后，覆盖范围的原图从投影移除，最新用户请求只补回文本。滚动摘要受完整单元、tokens、8 张图片和 16 MiB 上限约束，失败不提交检查点。
- 工作区 `read`：按有界文件头识别 JPEG、PNG、静态 WebP、静态 GIF、BMP；文本沿用 UTF-8 分页、空文件和 50 KiB/2,000 行语义，`read_skill` 保持原行为。图片分支读取整张图、忽略合法行参数，在 worker thread 中分块读取、检查取消并规范化，返回英文说明与一张图片；损坏图、动图、超大文件、超像素图和缺少 Pillow 均有明确错误。
- CLI：先解析模型配置，再按 `supports_images` 和 Pillow 可用性决定 `read` 图片说明；纯文本模型读到图片时回填可读工具错误并继续下一轮。普通与 `--verbose` 展示只输出 MIME/尺寸概况，不输出图片字节、Base64 或 Data URL。
- 依赖：`pyproject.toml` 新增可选 `vision = ["pillow>=11,<14"]`，同步 `uv.lock`。默认依赖不含 Pillow，仍可加载模型目录并运行纯文本路径。

## 验证结果

### 离线与静态检查

```text
uv run ruff format --check src examples tests
uv run ruff check src examples tests
uv run pyright src examples tests
uv run pytest -q -m "not integration"
```

- 带 `vision` 依赖（Pillow 13.0.0）的离线测试：`604 passed, 19 skipped, 22 deselected`。
- 屏蔽 Pillow 导入的纯文本环境离线测试：`564 passed, 23 skipped, 22 deselected`；图片测试按 `importorskip` 跳过，纯文本目录、工具与上下文路径保持通过。
- `pyright`：`0 errors, 0 warnings`；`ruff format --check` 与 `ruff check` 通过。
- 新增用例覆盖：
  - [tests/ai/test_multimodal.py](../../tests/ai/test_multimodal.py)：消息类型、图片规范化/上限/元数据冲突、Faux 零请求校验、两种协议的用户与工具图片快照、连续批次附件编号、reasoning 回放、纯文本快照一致、HTTP Mock 解码字节及服务拒绝不切协议。
  - [tests/agent/test_multimodal_agent.py](../../tests/agent/test_multimodal_agent.py)：图文工具结果回填、非法输出、并行逆序完成后的图片归属、尺寸估算与协议开销、用量锚点不重复计图、视觉摘要和原图移除、图片超限触发压缩、工具文本截断保留图片、滚动摘要分段图片上限、单单元超限不提交。
  - [tests/tools/test_read_images.py](../../tests/tools/test_read_images.py)：内容头识别、伪扩展名/无扩展名、文本扩展名仍走文本、格式转换、EXIF、缩放、透明通道、损坏/动图/16 MiB 源限制/超像素、工作区越界、能力关闭、缺少 Pillow 与取消。
  - [tests/agent/test_cli_images.py](../../tests/agent/test_cli_images.py)：CLI 图片概况、`--verbose` 不泄露载荷、纯文本模型错误续轮和缺少视觉依赖错误回填。

### 本地视觉模型

本机 `localhost:18001` 的 `Qwen4-35B-A3B-NVFP4`（`examples/models.yaml` 的 `local-chat.fast` / `thinker`，`api: vllm-completions`、`supports_images: true`）实际调用结果：

- User 直传 192×192 蓝色 PNG：`fast` 回答 `blue`，`thinker` 回答 `Blue`，均 `stop`。
- 模型自行调用 `read` 读取随机文件名、无答案元数据的图片：两次并行读取中后完成调用先返回，最终按文件名答对黄色图片；交换两张图片内容后答案随图片交换，确认调用顺序、图片归属与返回顺序无关。
- 真实工具读图进入压缩：旧图片进入 `summarize.md` 视觉摘要，摘要包含蓝色事实，随后仅凭摘要文本继续调用同一模型回答 `Blue`；当时版本对当前用户图片只在最终投影保留一次。当前投影规则由离线测试覆盖。
- 本地模型服务的完整 HTTP 请求与工具事件未写入仓库；上述结论来自临时目录和内存对象。

## 未验证与后续

- 未执行真实云端视觉 API；`deepseek/flash` 等示例配置未开启 `supports_images`，不按模型名猜测视觉能力。
- `openai-responses` / `vllm-responses` 仍仅约定名称，不在此轮注册。
- SQLite 会话持久化、审计与运行日志属于后续观测性步骤；本轮图片仅保存在内存消息和检查点文本中。
- 各部署需按实际模板、视觉 token 估算和显存复核图片数量/字节上限以及工具图片发送方式；更换 vLLM 模板后重新进行图像对照测试。

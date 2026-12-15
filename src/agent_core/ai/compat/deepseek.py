"""DeepSeek thinking mode and reasoning effort for Chat Completions.

DeepSeek enables thinking by default with effort ``high``. The top-level
``reasoning_effort`` field both toggles thinking mode (``none`` disables it)
and selects ``low`` / ``high`` / ``max``. Thinking output is returned in
``reasoning_content``; when a request carries tools, earlier assistant
``reasoning_content`` must be sent back in full. See
https://api-docs.deepseek.com/guides/thinking_mode/ and
https://api-docs.deepseek.com/api/create-chat-completion/.
"""

from __future__ import annotations

from typing import Any

from agent_core.ai.compat import CompatProfile, register_compat
from agent_core.ai.errors import ConfigError

_DEEPSEEK_EFFORTS = {
    "off": "none",
    "low": "low",
    "high": "high",
    "max": "max",
}
_ACCEPTED_EFFORTS = frozenset(
    {"none", "low", "high", "max", "minimal", "medium", "xhigh", "ultra"}
)


def _finalize_deepseek(body: dict[str, Any]) -> None:
    """Validate merged DeepSeek thinking controls and unsupported sampling.

    Args:
        body: The merged Chat Completions request body.

    Raises:
        ConfigError: If an effort value or thinking object is invalid, the two
            controls disagree, or an unsupported sampling field is present.
    """
    effort = body.get("reasoning_effort")
    if effort is not None and (
        not isinstance(effort, str) or effort not in _ACCEPTED_EFFORTS
    ):
        raise ConfigError(f"Unsupported DeepSeek reasoning_effort: {effort!r}")
    thinking = body.get("thinking")
    if thinking is not None:
        if not isinstance(thinking, dict):
            raise ConfigError("DeepSeek thinking must be an object")
        mode = thinking.get("type")
        if not isinstance(mode, str) or mode not in {"enabled", "disabled"}:
            raise ConfigError(f"Unsupported DeepSeek thinking type: {mode!r}")
        if effort is not None and (effort == "none") is not (mode == "disabled"):
            raise ConfigError("DeepSeek thinking.type conflicts with reasoning_effort")
    # DeepSeek's Chat Completions API has no top_k parameter. Thinking mode
    # ignores temperature, but the API accepts it for compatibility, so keep
    # explicit sampling values rather than silently dropping configuration.
    if "top_k" in body:
        raise ConfigError("DeepSeek Chat Completions does not accept top_k")


DEEPSEEK_REASONING_EFFORT = CompatProfile(
    id="deepseek-reasoning-effort",
    reasoning_body={
        level: {"reasoning_effort": effort}
        for level, effort in _DEEPSEEK_EFFORTS.items()
    },
    reasoning_fields=("reasoning_content",),
    replay_thinking=True,
    replay_field="reasoning_content",
    finalize_body=_finalize_deepseek,
)

register_compat(DEEPSEEK_REASONING_EFFORT)

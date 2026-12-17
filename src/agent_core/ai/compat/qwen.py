"""Qwen thinking controls for legacy switch and Qwen4 effort deployments.

Qwen4 uses template arguments, including the literal "off", unlike the
top-level OpenAI reasoning_effort parameter. See the model card and encoder
at https://huggingface.co/Qwen/Qwen4-35B-A3B.
"""

from typing import Any

from agent_core.ai.compat import CompatProfile, register_compat
from agent_core.ai.errors import ConfigError
from agent_core.ai.models import SamplingConfig


def _preserve_thinking(body: dict[str, Any]) -> None:
    """Keep explicit template overrides when enabling multi-turn replay."""
    template = body.get("chat_template_kwargs")
    if isinstance(template, dict):
        template.setdefault("preserve_thinking", True)


QWEN_THINKING_TOGGLE = CompatProfile(
    id="qwen-thinking-toggle",
    reasoning_body={
        "on": {"chat_template_kwargs": {"enable_thinking": True}},
        "off": {"chat_template_kwargs": {"enable_thinking": False}},
    },
    default_sampling={
        "on": SamplingConfig(temperature=0.6, top_p=0.95, top_k=20),
        "off": SamplingConfig(temperature=0.7, top_p=0.8, top_k=20),
    },
    finalize_body=_preserve_thinking,
)

register_compat(QWEN_THINKING_TOGGLE)


_QWEN4_EFFORTS = ("off", "low", "high", "xhigh")
_THINKING = SamplingConfig(temperature=1.0, top_p=0.95, top_k=20)


def _finalize_qwen4(body: dict[str, Any]) -> None:
    """Check merged template controls and fill optional sampling defaults."""
    if "reasoning_effort" in body:
        raise ConfigError("Qwen4 expects chat_template_kwargs.reasoning_effort")
    template = body.get("chat_template_kwargs", {})
    if not isinstance(template, dict):
        raise ConfigError("chat_template_kwargs must be an object")
    _preserve_thinking(body)
    if "reasoning_effort" not in template:
        return
    effort = template["reasoning_effort"]
    if effort not in _QWEN4_EFFORTS:
        raise ConfigError(f"Unsupported Qwen4 reasoning_effort: {effort!r}")
    enabled = template.get("enable_thinking")
    if enabled is not None and enabled is not (effort != "off"):
        raise ConfigError("enable_thinking conflicts with Qwen4 reasoning_effort")
    body.setdefault("min_p", 0.0)
    body.setdefault("presence_penalty", 1.5 if effort == "off" else 0.0)
    body.setdefault("repetition_penalty", 1.0)


QWEN4_REASONING_EFFORT = CompatProfile(
    id="qwen4-reasoning-effort",
    reasoning_body={
        level: {"chat_template_kwargs": {"reasoning_effort": level}}
        for level in _QWEN4_EFFORTS
    },
    default_sampling={
        "off": SamplingConfig(temperature=0.7, top_p=0.8, top_k=20),
        "low": _THINKING,
        "high": _THINKING,
        "xhigh": _THINKING,
    },
    finalize_body=_finalize_qwen4,
)

register_compat(QWEN4_REASONING_EFFORT)

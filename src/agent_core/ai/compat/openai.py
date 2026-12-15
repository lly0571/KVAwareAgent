"""Map reasoning levels to OpenAI Chat Completions reasoning effort."""

from agent_core.ai.compat import CompatProfile, register_compat

# Deployments may expose only a subset of the SDK's ReasoningEffort values.
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")

OPENAI_REASONING_EFFORT = CompatProfile(
    id="openai-reasoning-effort",
    reasoning_body={
        **{level: {"reasoning_effort": level} for level in _EFFORTS},
        # The shared "off" level is opt-in, just like the native "none".
        "off": {"reasoning_effort": "none"},
    },
)

register_compat(OPENAI_REASONING_EFFORT)

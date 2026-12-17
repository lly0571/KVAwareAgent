"""GPT-OSS reasoning effort for the harmony Chat Completions API.

GPT-OSS models (``gpt-oss-20b`` / ``gpt-oss-120b``) use the harmony
response format. Reasoning control is the top-level ``reasoning_effort``
parameter, which accepts only ``low``, ``medium`` and ``high``; the
backend rejects ``none`` and ``minimal``, so this profile maps no ``off``
level and deployments must declare ``supported`` accordingly. Reasoning
text is replayed under its original field. The server renders Harmony
channels and drops past analysis when appropriate.
See https://developers.openai.com/cookbook/articles/openai-harmony.
The model card does not prescribe sampling, so the
profile sets no sampling defaults; configure deterministic sampling
explicitly on the model entry when needed. See
https://huggingface.co/openai/gpt-oss-20b.
"""

from typing import Any

from agent_core.ai.compat import CompatProfile, register_compat
from agent_core.ai.errors import ConfigError

_GPT_OSS_EFFORTS = ("low", "medium", "high")


def _finalize_gpt_oss(body: dict[str, Any]) -> None:
    """Validate the merged reasoning effort against the harmony contract.

    Args:
        body: The merged Chat Completions request body.

    Raises:
        ConfigError: If ``reasoning_effort`` holds a value the backend
            rejects, such as ``none`` or ``minimal``.
    """
    effort = body.get("reasoning_effort")
    if effort is not None and effort not in _GPT_OSS_EFFORTS:
        raise ConfigError(f"Unsupported gpt-oss reasoning_effort: {effort!r}")


GPT_OSS_REASONING_EFFORT = CompatProfile(
    id="gpt-oss-reasoning-effort",
    reasoning_body={level: {"reasoning_effort": level} for level in _GPT_OSS_EFFORTS},
    replay_field="reasoning",
    finalize_body=_finalize_gpt_oss,
)

register_compat(GPT_OSS_REASONING_EFFORT)

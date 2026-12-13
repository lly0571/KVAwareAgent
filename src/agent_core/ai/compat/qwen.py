"""Compat profile for Qwen deployments with a thinking switch.

Verified against a vLLM deployment of ``Qwen4-35B-A3B`` served through the
OpenAI-compatible API:

* The switch is ``chat_template_kwargs.enable_thinking`` (``True``/``False``).
* Reasoning text arrives in the ``reasoning`` field of the delta; older
  servers use ``reasoning_content``. Both are accepted.
* The chat template drops reasoning from history, so nothing is replayed.
* Sampling defaults follow the Qwen recommendations: thinking mode uses
  ``temperature=0.6, top_p=0.95, top_k=20`` and non-thinking mode uses
  ``temperature=0.7, top_p=0.8, top_k=20``. Model configuration values
  override these defaults.
"""

from agent_core.ai.compat import CompatProfile, register_compat
from agent_core.ai.models import SamplingConfig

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
    reasoning_fields=("reasoning", "reasoning_content"),
    replay_thinking=False,
)

register_compat(QWEN_THINKING_TOGGLE)

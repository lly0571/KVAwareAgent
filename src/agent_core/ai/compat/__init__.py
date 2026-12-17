"""Compat profiles map unified reasoning and sampling onto backend fields.

A profile is selected explicitly by ``profile`` in a chat model
configuration; behaviour is never inferred from model names. The profile
covers four concerns:

* Request mapping: which body fields express a reasoning level.
* Sampling defaults per level, which the model configuration may override.
* Response extraction: which field carries hidden reasoning text.
* Replay: whether reasoning text is sent back in later turns.

Built-in profiles cover the legacy Qwen thinking switch, Qwen4 template
effort, OpenAI Chat Completions effort, GPT-OSS harmony effort and
DeepSeek thinking mode.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from agent_core.ai.errors import ConfigError
from agent_core.ai.models import SamplingConfig
from agent_core.ai.types import AssistantMessage, Message, RequestOptions

__all__ = [
    "CompatProfile",
    "DEFAULT_PROFILE",
    "ResolvedReasoning",
    "get_compat",
    "register_compat",
    "resolve_profile",
    "resolve_reasoning",
    "resolve_sampling",
]

_COMPAT: dict[str, CompatProfile] = {}


@dataclass(frozen=True)
class CompatProfile:
    """Backend-specific translation rules for one reasoning style.

    Attributes:
        id: Value of the ``profile`` field in a chat model configuration.
        reasoning_body: Maps each level to a request body fragment merged
            into the call. Levels are the values of
            ``reasoning.supported``.
        default_sampling: Sampling defaults keyed by level, or ``None`` for
            requests without reasoning. Lowest precedence.
        supports_budget: Whether ``reasoning.budget_tokens`` may be used.
        reasoning_fields: Response fields that may carry reasoning text,
            in order of preference.
        replay_thinking: Whether assistant history sends reasoning text back.
        replay_field: Fallback for histories without an original field name.
        require_reasoning_content: Send an empty reasoning_content when absent.
        replay_target: Provider, protocol and backend model for same-model replay.
        finalize_body: Optional protocol-specific validation and defaults
            applied to the merged request before sending.
    """

    id: str
    reasoning_body: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    default_sampling: Mapping[str | None, SamplingConfig] = field(default_factory=dict)
    supports_budget: bool = False
    reasoning_fields: tuple[str, ...] = (
        "reasoning_content",
        "reasoning",
        "reasoning_text",
    )
    replay_thinking: bool = True
    replay_field: str = "reasoning_content"
    finalize_body: Callable[[dict[str, Any]], None] | None = None
    require_reasoning_content: bool = False
    replay_target: tuple[str | None, str, str] | None = None

    def levels(self) -> frozenset[str]:
        """Reasoning levels this profile can express."""
        return frozenset(self.reasoning_body)

    def project_thinking(self, messages: list[Message]) -> list[Message]:
        """Select reasoning for the wire and token estimates without mutating history."""
        projected = messages
        for index, message in enumerate(messages):
            if not isinstance(message, AssistantMessage) or not message.thinking:
                continue
            if (
                self.replay_thinking
                and message.thinking.strip()
                and self._same_model(message)
            ):
                continue
            if projected is messages:
                projected = messages.copy()
            projected[index] = replace(message, thinking=None)
        return projected

    def _same_model(self, message: AssistantMessage) -> bool:
        # Old and manually constructed messages carry no source metadata.
        data = message.provider_data or {}
        if self.replay_target is None or "reasoning_model" not in data:
            return True
        provider, api, model = self.replay_target
        return (
            (provider is None or data.get("reasoning_provider") == provider)
            and data.get("reasoning_api") == api
            and data["reasoning_model"] == model
        )


DEFAULT_PROFILE = CompatProfile(id="plain")


def register_compat(profile: CompatProfile) -> None:
    """Make ``profile`` selectable by its id.

    Raises:
        ConfigError: If the id is already registered.
    """
    if profile.id in _COMPAT:
        raise ConfigError(f"Compat profile '{profile.id}' is already registered")
    _COMPAT[profile.id] = profile


def get_compat(profile_id: str) -> CompatProfile:
    """Return the profile registered under ``profile_id``.

    Raises:
        ConfigError: If no profile has that id.
    """
    try:
        return _COMPAT[profile_id]
    except KeyError:
        known = ", ".join(sorted(_COMPAT)) or "none"
        raise ConfigError(
            f"Unknown compat profile '{profile_id}'. Registered: {known}"
        ) from None


def resolve_profile(
    config: object | None, *, provider_id: str | None = None
) -> CompatProfile:
    """Resolve a model's replay override without modifying the shared profile."""
    profile_id = getattr(config, "profile", None)
    profile = get_compat(profile_id) if profile_id is not None else DEFAULT_PROFILE
    replay = getattr(config, "replay_thinking", None)
    api = getattr(config, "api", None)
    model = getattr(config, "model", None)
    target = (provider_id, api, model) if api and model else None
    return replace(
        profile,
        replay_thinking=profile.replay_thinking if replay is None else replay,
        replay_target=target,
    )


@dataclass(frozen=True)
class ResolvedReasoning:
    """The effective reasoning level for one request.

    Attributes:
        level: The level that will be requested, or ``None`` for plain
            generation without reasoning control.
        body: Request body fragment expressing the level; empty when the
            level is ``None``.
    """

    level: str | None
    body: Mapping[str, Any]


def resolve_reasoning(config: Any, options: RequestOptions | None) -> ResolvedReasoning:
    """Resolve the reasoning level and body fragment for a chat call.

    A per-call ``options.reasoning`` overrides the configured default and
    must be one of ``reasoning.supported``. The model's ``profile`` maps the
    level to backend fields.

    Args:
        config: A :class:`~agent_core.ai.models.ChatModelConfig`.
        options: Per-call overrides, may be ``None``.

    Returns:
        The resolved level and the body fragment to merge.

    Raises:
        ConfigError: If the level is unsupported, the profile is missing or
            does not map the level, or a budget is set for a profile that
            cannot express it.
    """
    requested = options.reasoning if options is not None else None
    if config.reasoning is None:
        if requested is not None:
            raise ConfigError(
                f"reasoning={requested!r} was requested but the model has no "
                "reasoning configuration"
            )
        return ResolvedReasoning(None, {})
    if config.reasoning.budget_tokens is not None:
        if config.profile is None or not get_compat(config.profile).supports_budget:
            raise ConfigError(
                "reasoning.budget_tokens is set but the compat profile cannot "
                "express a budget"
            )
    supported = config.reasoning.supported
    level = requested if requested is not None else config.reasoning.default
    if level not in supported:
        raise ConfigError(
            f"Unsupported reasoning level {level!r}. Supported: {supported}"
        )
    if config.profile is None:
        raise ConfigError(
            f"Reasoning level {level!r} requires a compat profile; set "
            "'profile' on the model configuration"
        )
    profile = get_compat(config.profile)
    if level not in profile.reasoning_body:
        raise ConfigError(
            f"Compat profile '{profile.id}' does not map reasoning level {level!r}"
        )
    return ResolvedReasoning(level, profile.reasoning_body[level])


def resolve_sampling(
    config: Any,
    options: RequestOptions | None,
    level: str | None,
) -> SamplingConfig:
    """Merge sampling settings in precedence order.

    Later sources win, and every source only replaces values it sets, so an
    explicit zero survives. Sources in order: profile defaults for the level,
    model defaults, ``sampling_by_reasoning`` for the level, per-call
    overrides.

    Args:
        config: A :class:`~agent_core.ai.models.ChatModelConfig`.
        options: Per-call overrides, may be ``None``.
        level: The resolved reasoning level, or ``None``.

    Returns:
        The sampling values to send; ``None`` fields are omitted.
    """
    values: dict[str, Any] = {"temperature": None, "top_p": None, "top_k": None}

    def apply(source: SamplingConfig | None) -> None:
        if source is None:
            return
        for name in values:
            value = getattr(source, name)
            if value is not None:
                values[name] = value

    if config.profile is not None:
        apply(get_compat(config.profile).default_sampling.get(level))
    apply(
        SamplingConfig(
            temperature=config.temperature, top_p=config.top_p, top_k=config.top_k
        )
    )
    apply(config.sampling_by_reasoning.get(level) if level is not None else None)
    if options is not None:
        apply(
            SamplingConfig(
                temperature=options.temperature,
                top_p=options.top_p,
                top_k=options.top_k,
            )
        )
    return SamplingConfig(**values)

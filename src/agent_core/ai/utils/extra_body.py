"""Request extensions for embedding, rerank and decision models."""

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

from agent_core.ai.errors import ConfigError
from agent_core.ai.models import ModelConfigBase
from agent_core.ai.types import RequestOptions


def _overlay(target: dict[str, Any], overrides: Mapping[str, Any]) -> None:
    """Merge extension fields without retaining references to mutable inputs."""
    for key, value in overrides.items():
        current = target.get(key)
        if isinstance(current, dict) and isinstance(value, Mapping):
            _overlay(current, value)
        else:
            target[key] = deepcopy(value)


def resolve_extra_body(
    config: ModelConfigBase,
    options: RequestOptions | None,
    *,
    managed: Mapping[str, Any],
    reserved: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Combine model and per-call extensions without changing protocol fields.

    Args:
        config: Model providing the default extensions.
        options: Call overrides, merged recursively into the defaults.
        managed: Adapter fields. Even structured inputs such as state must
            match in full if repeated in an extension.
        reserved: Fields controlled by the adapter even when omitted.

    Returns:
        A fresh mapping containing only the additional fields.

    Raises:
        ConfigError: If either source attempts to change a managed field.
    """
    result: dict[str, Any] = {}
    for source, extra in (
        ("model extra_body", config.extra_body),
        ("extra_body", options.extra_body if options else None),
    ):
        if not extra:
            continue
        for key, value in extra.items():
            if key in managed and value == managed[key]:
                continue
            if key in managed or key in reserved:
                raise ConfigError(f"{source} overrides managed field '{key}'")
        _overlay(result, {k: v for k, v in extra.items() if k not in managed})
    return result

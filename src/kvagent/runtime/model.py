"""Model identity snapshots and session access authorization."""

from __future__ import annotations

import hashlib
import ipaddress
from urllib.parse import urlsplit

from agent_core.ai import AIClient, ChatModelConfig, ModelRef
from agent_core.ai.compat import resolve_sampling
from agent_core.ai.models import HTTPProviderConfig
from agent_core.ai.utils.serialize import canonical_json
from kvagent.runtime.errors import (
    SessionAuthorizationError,
    SessionModelChanged,
)
from kvagent.store.snapshot import ModelSnapshot

__all__ = [
    "build_model_snapshot",
    "check_new_session_access",
    "check_session_authorization",
    "endpoint_digest",
]

_ALLOWED_ACCESS = frozenset({"local", "allow_cloud", "disabled"})


def _is_loopback(base_url: str) -> bool:
    """Return whether an HTTP base URL targets a loopback address."""
    try:
        host = urlsplit(base_url).hostname
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint_digest(provider_type: str, base_url: str | None) -> str:
    """Hash provider type and endpoint without credentials or headers."""
    normalized = base_url.rstrip("/") if isinstance(base_url, str) else None
    payload = canonical_json({"provider_type": provider_type, "base_url": normalized})
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_model_snapshot(client: AIClient, ref: ModelRef) -> ModelSnapshot:
    """Resolve one configured chat model into its fixed session identity.

    Args:
        client: Open AI client holding the loaded catalog.
        ref: Chat model reference.

    Returns:
        The identity snapshot including the effective access policy.

    Raises:
        ConfigError: If the reference is missing or not a chat model.
        CapabilityError: If the entry does not provide chat.
    """
    entry = client.catalog.require(ref, "chat")
    config = entry.config
    if not isinstance(config, ChatModelConfig):
        raise SessionAuthorizationError(
            f"Model {ref} is not a chat model configuration"
        )
    provider_config = client.catalog.provider_config(ref.provider_id)
    provider_type = entry.provider_type
    base_url = (
        provider_config.base_url
        if isinstance(provider_config, HTTPProviderConfig)
        else None
    )
    explicit = config.session_access
    if explicit is not None:
        access = explicit
    elif provider_type == "faux":
        access = "local"
    elif base_url is not None and _is_loopback(base_url):
        access = "local"
    else:
        # An undeclared non-loopback endpoint is neither local nor cloud.
        access = "disabled"
    if access not in _ALLOWED_ACCESS:  # pragma: no cover - validated by pydantic
        raise SessionAuthorizationError(f"Unknown session access policy {access!r}")
    reasoning = config.reasoning.default if config.reasoning is not None else None
    sampling = resolve_sampling(config, None, reasoning)
    settings = config.model_dump(
        mode="json", include={"extra_body", "reasoning", "sampling_by_reasoning"}
    )
    return ModelSnapshot(
        provider_id=ref.provider_id,
        model_id=ref.model_id,
        model=config.model,
        api=config.api,
        profile=config.profile,
        reasoning=reasoning,
        supports_images=config.supports_images,
        supports_tools=config.supports_tools,
        stream_usage=config.stream_usage,
        replay_thinking=config.replay_thinking,
        temperature=sampling.temperature,
        top_p=sampling.top_p,
        top_k=sampling.top_k,
        context_window=config.context_window,
        max_output_tokens=config.max_output_tokens,
        request_settings_digest=hashlib.sha256(
            canonical_json(settings).encode()
        ).hexdigest(),
        endpoint_digest=endpoint_digest(provider_type, base_url),
        session_access=access,
    )


def _require_current_access(current: ModelSnapshot, *, allow_cloud: bool) -> None:
    if current.session_access == "local":
        return
    if current.session_access == "allow_cloud":
        if not allow_cloud:
            raise SessionAuthorizationError(
                f"Model {current.provider_id}/{current.model_id} requires cloud "
                "access. Supply explicit cloud authorization "
                "(--allow-cloud) to use it"
            )
        return
    raise SessionAuthorizationError(
        f"Model {current.provider_id}/{current.model_id} has session access "
        "disabled or undeclared for a non-loopback endpoint; declare "
        "session_access: local or allow_cloud in the model catalog"
    )


def check_new_session_access(current: ModelSnapshot, *, allow_cloud: bool) -> None:
    """Validate that a new session may use the configured model.

    Raises:
        SessionAuthorizationError: If the model policy forbids requests or
            requires a cloud grant that was not supplied.
    """
    _require_current_access(current, allow_cloud=allow_cloud)


def check_session_authorization(
    saved: ModelSnapshot,
    current: ModelSnapshot,
    *,
    allow_cloud: bool,
) -> None:
    """Validate a resumed session against the current model configuration.

    The model reference, backend model, protocol, profile, reasoning, budget
    and endpoint identity must match the immutable snapshot, and the current
    access policy plus saved per-session cloud grant must allow requests.

    Raises:
        SessionModelChanged: If the model identity changed.
        SessionAuthorizationError: If access is disabled or the saved session
            lacks cloud authorization.
    """
    if saved.identity() != current.identity():
        changed = sorted(
            key
            for key, value in saved.identity().items()
            if current.identity().get(key) != value
        )
        raise SessionModelChanged(
            "Session model configuration no longer matches the saved model: "
            + ", ".join(changed)
        )
    _require_current_access(current, allow_cloud=allow_cloud)

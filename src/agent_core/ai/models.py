"""Validated model and provider configurations plus the model catalog.

The catalog only contains models the user configured. Each model entry names
an ``api``; the API registry decides which configuration class validates the
entry and which capability it provides. There is no separate ``kind`` field
and capabilities are never inferred from model names.

Example:
    .. code-block:: yaml

        providers:
          local:
            type: openai-compatible
            base_url: http://localhost:18001/v1
            models:
              thinker:                # model_id chosen by the user
                model: Qwen4-35B-A3B-NVFP4
                api: openai-completions
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from agent_core.ai.errors import CapabilityError, ConfigError
from agent_core.ai.registry import API_REGISTRY, PROVIDER_REGISTRY
from agent_core.ai.types import Capability, RetryPolicy

__all__ = [
    "ChatModelConfig",
    "DecisionModelConfig",
    "EmbeddingModelConfig",
    "FauxProviderConfig",
    "HTTPProviderConfig",
    "JinaProviderConfig",
    "ModelCatalog",
    "ModelConfigBase",
    "ModelEntry",
    "ModelRef",
    "OpenAICompatibleProviderConfig",
    "ProviderConfigBase",
    "ReasoningConfig",
    "RerankModelConfig",
    "SamplingConfig",
    "TypesafeProviderConfig",
]


class _StrictModel(BaseModel):
    """Base for configurations: immutable, with unknown fields rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Model configurations, one per capability
# ---------------------------------------------------------------------------


class SamplingConfig(_StrictModel):
    """Sampling parameters; ``None`` leaves a parameter unset.

    Attributes:
        temperature: Sampling temperature, ``0`` means deterministic.
        top_p: Nucleus probability mass, in ``(0, 1]``.
        top_k: Candidate pool size, at least ``1``.
    """

    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)


class ReasoningConfig(_StrictModel):
    """Reasoning levels a deployment supports and how to choose one.

    Attributes:
        supported: Levels the backend accepts, such as ``["off", "on"]`` or
            ``["low", "medium", "high"]``.
        default: Level used when a call does not override it. Must be one of
            ``supported``. Leave the whole ``reasoning`` section out to use
            the backend default.
        budget_tokens: Numeric reasoning budget, for backends that accept
            one. Mutually exclusive with level-based mapping.
    """

    supported: list[str] = Field(min_length=1)
    default: str
    budget_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _default_supported(self) -> ReasoningConfig:
        if self.default not in self.supported:
            raise ValueError(
                f"reasoning.default {self.default!r} is not in supported "
                f"{self.supported!r}"
            )
        return self


class ModelConfigBase(_StrictModel):
    """Fields shared by every model configuration.

    Attributes:
        model: Backend model name sent in the request body.
        api: Registered protocol adapter that decides the capability.
        context_window: Maximum prompt tokens the deployment accepts.
        max_output_tokens: Default output token limit for this model.
        extra_body: Extra request fields sent with every call, merged by path
            with per-call overrides.
    """

    model: str = Field(min_length=1)
    api: str = Field(min_length=1)
    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class ChatModelConfig(ModelConfigBase):
    """Configuration for a chat model.

    Attributes:
        profile: Compat profile id that maps reasoning levels and sampling
            defaults to backend fields. ``None`` uses plain OpenAI behaviour
            and forbids reasoning overrides.
        replay_thinking: Override history replay for this deployment. Defaults
            to the profile policy for same-model history.
        supports_tools: Whether tool definitions may be sent.
        supports_images: Whether user and tool-result messages may contain
            image blocks. Declared explicitly per deployment; never inferred
            from the model name or selected API protocol.
        stream_usage: Whether to request usage in the final stream chunk.
        temperature: Default sampling temperature.
        top_p: Default nucleus sampling value.
        top_k: Default candidate pool size.
        reasoning: Supported reasoning levels and the default one.
        sampling_by_reasoning: Sampling defaults per reasoning level. Keys
            must be in ``reasoning.supported``. Applied after the model
            defaults and before per-call overrides.
        session_access: Session and ephemeral access policy for this model:
            ``local`` (no per-session cloud grant required),
            ``allow_cloud`` (requires an explicit per-session cloud grant) or
            ``disabled`` (history may be viewed but new requests are
            refused). When omitted, only Faux providers and loopback HTTP
            endpoints are treated as local; any other endpoint requires an
            explicit policy.
    """

    profile: str | None = None
    replay_thinking: bool | None = None
    supports_tools: bool = True
    supports_images: bool = False
    stream_usage: bool = True
    temperature: float | None = Field(default=None, ge=0)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=1)
    reasoning: ReasoningConfig | None = None
    sampling_by_reasoning: dict[str, SamplingConfig] = Field(default_factory=dict)
    session_access: Literal["local", "allow_cloud", "disabled"] | None = None

    @model_validator(mode="after")
    def _reasoning_levels_known(self) -> ChatModelConfig:
        if self.profile is not None and self.reasoning is not None:
            # Profiles import SamplingConfig from this module during registration.
            from agent_core.ai.compat import get_compat

            profile = get_compat(self.profile)
            unknown = set(self.reasoning.supported) - profile.levels()
            if unknown:
                raise ValueError(
                    f"reasoning.supported contains levels {sorted(unknown)!r} "
                    f"not mapped by profile '{self.profile}'"
                )
        return self

    @model_validator(mode="after")
    def _sampling_levels_known(self) -> ChatModelConfig:
        if not self.sampling_by_reasoning:
            return self
        if self.reasoning is None:
            raise ValueError(
                "sampling_by_reasoning requires a reasoning section listing its levels"
            )
        unknown = set(self.sampling_by_reasoning) - set(self.reasoning.supported)
        if unknown:
            raise ValueError(
                f"sampling_by_reasoning keys {sorted(unknown)!r} are not in "
                f"reasoning.supported {self.reasoning.supported!r}"
            )
        return self


class EmbeddingModelConfig(ModelConfigBase):
    """Configuration for an embedding model.

    Attributes:
        dimensions: Expected vector length. When set, every vector is checked
            against it; ``None`` skips the check.
        query_instruction: Prefix prepended to query texts, on a new line.
        document_instruction: Prefix prepended to document texts, on a new
            line.
        batch_size: Maximum texts sent per request. Longer inputs are split
            into batches and the results are reassembled in input order.
    """

    dimensions: int | None = Field(default=None, gt=0)
    query_instruction: str | None = None
    document_instruction: str | None = None
    batch_size: int = Field(default=16, ge=1)


class RerankModelConfig(ModelConfigBase):
    """Configuration for a rerank model.

    Attributes:
        max_documents: Maximum documents accepted per request. ``None``
            means no client-side limit.
    """

    max_documents: int | None = Field(default=None, ge=1)


class DecisionModelConfig(ModelConfigBase):
    """Configuration for a structured decision model.

    Attributes:
        supports_instructions: Whether the backend accepts request-level
            instructions. Models with a fixed prompt reject them.
        instructions: Default request-level instructions. Setting them on a
            model that does not support them is a configuration error.
    """

    supports_instructions: bool = True
    instructions: str | None = None

    @model_validator(mode="after")
    def _instructions_supported(self) -> DecisionModelConfig:
        if self.instructions and not self.supports_instructions:
            raise ValueError("instructions are set but supports_instructions is false")
        return self


# ---------------------------------------------------------------------------
# Provider configurations
# ---------------------------------------------------------------------------


class ProviderConfigBase(_StrictModel):
    """Fields shared by every provider configuration.

    Attributes:
        type: Registered provider type that builds the service instance.
        models: Model configurations keyed by ``model_id``. Each entry is
            validated with the class registered for its ``api``.
        timeout: Default total request timeout in seconds, including retries.
        retry: Default retry policy for requests that do not override it.
    """

    type: str
    models: dict[str, ModelConfigBase] = Field(default_factory=dict)
    timeout: float | None = Field(default=None, gt=0)
    retry: RetryPolicy = Field(default_factory=RetryPolicy)

    @model_validator(mode="before")
    @classmethod
    def _resolve_model_classes(cls, value: Any) -> Any:
        if not isinstance(value, dict) or not isinstance(value.get("models"), dict):
            return value
        resolved: dict[str, Any] = {}
        for model_id, raw in value["models"].items():
            if isinstance(raw, ModelConfigBase):
                resolved[model_id] = raw
                continue
            if not isinstance(raw, dict):
                raise ConfigError(f"Model '{model_id}' must be a mapping")
            api = raw.get("api")
            if not isinstance(api, str):
                raise ConfigError(f"Model '{model_id}' is missing a string 'api'")
            try:
                resolved[model_id] = API_REGISTRY.config_cls(api).model_validate(raw)
            except ValidationError as exc:
                raise ConfigError(
                    f"Invalid configuration for model '{model_id}' (api {api!r}): {exc}"
                ) from exc
        value = {**value, "models": resolved}
        return value


class HTTPProviderConfig(ProviderConfigBase):
    """A provider reachable over HTTP.

    Attributes:
        base_url: Service root, including any version path.
        api_key_env: Environment variable holding the API key. When it is set
            but missing from the environment, building the provider fails.
        api_key: Literal API key, for local development only.
        headers: Extra headers sent with every request.
    """

    base_url: str = Field(min_length=1)
    api_key_env: str | None = None
    api_key: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class OpenAICompatibleProviderConfig(HTTPProviderConfig):
    """Provider for OpenAI-compatible chat, embeddings and similar APIs."""

    type: Literal["openai-compatible"]


class JinaProviderConfig(HTTPProviderConfig):
    """Provider exposing a Jina-compatible ``/rerank`` endpoint."""

    type: Literal["jina"]


class TypesafeProviderConfig(HTTPProviderConfig):
    """Provider exposing the System One ``/systemone`` endpoint."""

    type: Literal["typesafe"]


class FauxProviderConfig(ProviderConfigBase):
    """In-process offline provider for tests and examples.

    Responses are scripted programmatically on the :class:`Provider` object;
    the configuration only lists the model ids and their protocols.
    """

    type: Literal["faux"]


# ---------------------------------------------------------------------------
# Model reference and catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class ModelRef:
    """Points at exactly one user-configured model.

    Attributes:
        provider_id: Key under ``providers`` in the configuration.
        model_id: Key under that provider's ``models``. This is the name the
            user chose, not the backend model name.
    """

    provider_id: str
    model_id: str

    def __str__(self) -> str:
        return f"{self.provider_id}/{self.model_id}"


@dataclass(frozen=True)
class ModelEntry:
    """A resolved model configuration.

    Attributes:
        ref: The reference that selected this entry.
        provider_type: Registered type of the owning provider.
        config: Validated, capability-specific configuration.
        capability: Capability provided by the configured ``api``.
    """

    ref: ModelRef
    provider_type: str
    config: ModelConfigBase
    capability: Capability

    @property
    def provider_id(self) -> str:
        """Provider instance id."""
        return self.ref.provider_id

    @property
    def model_id(self) -> str:
        """Model configuration id."""
        return self.ref.model_id


def _validate_provider(provider_id: str, raw: object) -> ProviderConfigBase:
    if not isinstance(raw, dict):
        raise ConfigError(f"Provider '{provider_id}' must be a mapping")
    type_id = raw.get("type")
    if not isinstance(type_id, str):
        raise ConfigError(f"Provider '{provider_id}' is missing a string 'type'")
    spec = PROVIDER_REGISTRY.get(type_id)
    try:
        return spec.config_cls.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(
            f"Invalid configuration for provider '{provider_id}': {exc}"
        ) from exc


class ModelCatalog:
    """All providers and model entries loaded from one configuration.

    The catalog is immutable after construction and safe to share between
    concurrent requests.

    Args:
        providers: Validated provider configurations keyed by provider id.
    """

    def __init__(self, providers: Mapping[str, ProviderConfigBase]) -> None:
        self._providers: dict[str, ProviderConfigBase] = {}
        self._entries: dict[ModelRef, ModelEntry] = {}
        for provider_id, provider in providers.items():
            self._providers[provider_id] = provider
            for model_id, config in provider.models.items():
                spec = API_REGISTRY.get(config.api)
                ref = ModelRef(provider_id, model_id)
                self._entries[ref] = ModelEntry(
                    ref=ref,
                    provider_type=provider.type,
                    config=config,
                    capability=spec.capability,
                )

    @classmethod
    def from_dict(
        cls, data: Mapping[str, object], *, source: str | None = None
    ) -> ModelCatalog:
        """Build a catalog from a parsed configuration.

        Args:
            data: Mapping with a ``providers`` key holding the provider
                configurations.
            source: File name used in error messages.

        Returns:
            The loaded catalog.

        Raises:
            ConfigError: If the structure is wrong, a type or api is unknown,
                or any value fails validation.
        """
        where = f" in {source}" if source else ""
        if not isinstance(data, Mapping):
            raise ConfigError(f"Configuration root must be a mapping{where}")
        raw_providers = data.get("providers")
        if not isinstance(raw_providers, Mapping):
            raise ConfigError(f"Configuration needs a 'providers' mapping{where}")
        if not raw_providers:
            raise ConfigError(f"Configuration has no providers{where}")
        providers = {
            provider_id: _validate_provider(str(provider_id), raw)
            for provider_id, raw in raw_providers.items()
        }
        return cls(providers)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ModelCatalog:
        """Build a catalog from a YAML file.

        Args:
            path: YAML file with a top-level ``providers`` mapping.

        Returns:
            The loaded catalog.

        Raises:
            ConfigError: If the file cannot be read or parsed, or the content
                is invalid.
        """
        path = Path(path)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ConfigError(f"Cannot read configuration {path}: {exc}") from exc
        try:
            data = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ConfigError(f"Cannot parse YAML {path}: {exc}") from exc
        if data is None:
            data = {}
        return cls.from_dict(data, source=str(path))

    @property
    def providers(self) -> Mapping[str, ProviderConfigBase]:
        """Validated provider configurations keyed by provider id."""
        return self._providers

    def provider_config(self, provider_id: str) -> ProviderConfigBase:
        """Return the configuration of one provider.

        Raises:
            ConfigError: If ``provider_id`` is not configured.
        """
        try:
            return self._providers[provider_id]
        except KeyError:
            known = ", ".join(sorted(self._providers)) or "none"
            raise ConfigError(
                f"Unknown provider '{provider_id}'. Configured: {known}"
            ) from None

    def resolve(self, ref: ModelRef) -> ModelEntry:
        """Return the entry for ``ref``.

        Raises:
            ConfigError: If the provider or the model id is not configured.
        """
        try:
            return self._entries[ref]
        except KeyError:
            if ref.provider_id not in self._providers:
                raise ConfigError(f"Unknown provider '{ref.provider_id}'") from None
            models = ", ".join(sorted(self._providers[ref.provider_id].models))
            raise ConfigError(
                f"Unknown model '{ref.model_id}' in provider "
                f"'{ref.provider_id}'. Configured: {models or 'none'}"
            ) from None

    def require(self, ref: ModelRef, capability: Capability) -> ModelEntry:
        """Return the entry for ``ref`` after checking its capability.

        Raises:
            ConfigError: If ``ref`` is not configured.
            CapabilityError: If the entry provides a different capability.
        """
        entry = self.resolve(ref)
        if entry.capability != capability:
            raise CapabilityError(
                f"{ref} provides '{entry.capability}', not '{capability}'"
            )
        return entry

    def list_models(self, capability: Capability | None = None) -> list[ModelEntry]:
        """List configured entries, optionally filtered by capability."""
        entries = self._entries.values()
        if capability is not None:
            entries = (e for e in entries if e.capability == capability)
        return sorted(entries, key=lambda e: e.ref)

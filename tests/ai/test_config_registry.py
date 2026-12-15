"""Offline tests for model configuration validation and the registries."""

import asyncio
from collections.abc import Mapping
from typing import cast

import pytest

from agent_core.ai.compat import (
    CompatProfile,
    register_compat,
    resolve_reasoning,
    resolve_sampling,
)
from agent_core.ai.errors import CapabilityError, ConfigError
from agent_core.ai.models import (
    ChatModelConfig,
    ModelCatalog,
    ModelRef,
    OpenAICompatibleProviderConfig,
    ReasoningConfig,
    SamplingConfig,
)
from agent_core.ai.providers.faux import FauxChatAdapter
from agent_core.ai.registry import (
    API_REGISTRY,
    APIRegistry,
    APISpec,
    ProviderRegistry,
    ProviderSpec,
)
from agent_core.ai.types import RequestOptions

VALID = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {
                "chat": {"model": "m1", "api": "faux-chat"},
                "embed": {"model": "m2", "api": "faux-embedding"},
                "rerank": {"model": "m3", "api": "faux-rerank"},
            },
        }
    }
}


def with_model(model):
    return {
        "providers": {
            "faux": {"type": "faux", "models": {"m": {"model": "x", **model}}}
        }
    }


def test_same_model_id_under_two_providers_resolves_to_different_entries():
    catalog = ModelCatalog.from_dict(
        {
            "providers": {
                "a": {
                    "type": "openai-compatible",
                    "base_url": "http://a.example/v1",
                    "models": {
                        "shared": {"model": "alpha", "api": "openai-completions"}
                    },
                },
                "b": {
                    "type": "openai-compatible",
                    "base_url": "http://b.example/v1",
                    "models": {
                        "shared": {"model": "beta", "api": "openai-completions"}
                    },
                },
            }
        }
    )
    entry_a = catalog.resolve(ModelRef("a", "shared"))
    entry_b = catalog.resolve(ModelRef("b", "shared"))
    assert entry_a is not entry_b
    assert entry_a.config.model == "alpha"
    assert entry_b.config.model == "beta"
    provider_a = catalog.providers["a"]
    provider_b = catalog.providers["b"]
    assert isinstance(provider_a, OpenAICompatibleProviderConfig)
    assert isinstance(provider_b, OpenAICompatibleProviderConfig)
    assert provider_a.base_url != provider_b.base_url


def test_list_models_filters_by_capability():
    catalog = ModelCatalog.from_dict(VALID)
    assert [e.ref.model_id for e in catalog.list_models()] == [
        "chat",
        "embed",
        "rerank",
    ]
    assert [e.ref.model_id for e in catalog.list_models(capability="chat")] == ["chat"]
    assert [e.ref.model_id for e in catalog.list_models(capability="embedding")] == [
        "embed"
    ]


def test_require_checks_capability():
    catalog = ModelCatalog.from_dict(VALID)
    assert catalog.require(ModelRef("faux", "chat"), "chat").capability == "chat"
    with pytest.raises(CapabilityError):
        catalog.require(ModelRef("faux", "chat"), "embedding")


def test_unknown_api_raises_config_error():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(with_model({"api": "nope"}))


def test_unknown_provider_type_raises_config_error():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict({"providers": {"p": {"type": "nope", "models": {}}}})


def test_unknown_model_id_and_provider_raise_config_error():
    catalog = ModelCatalog.from_dict(VALID)
    with pytest.raises(ConfigError, match="Unknown model"):
        catalog.resolve(ModelRef("faux", "missing"))
    with pytest.raises(ConfigError, match="Unknown provider"):
        catalog.resolve(ModelRef("nope", "chat"))


def test_extra_field_rejected():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(with_model({"api": "faux-chat", "bogus": 1}))


def test_reasoning_default_not_supported_raises():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(
            with_model(
                {
                    "api": "faux-chat",
                    "reasoning": {"supported": ["on"], "default": "high"},
                }
            )
        )


def test_catalog_rejects_unmapped_effort_even_if_not_default():
    with pytest.raises(ConfigError, match="reasoning.supported.*turbo"):
        ModelCatalog.from_dict(
            with_model(
                {
                    "api": "faux-chat",
                    "profile": "openai-reasoning-effort",
                    "reasoning": {"supported": ["high", "turbo"], "default": "high"},
                }
            )
        )


def test_sampling_by_reasoning_without_reasoning_raises():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(
            with_model(
                {
                    "api": "faux-chat",
                    "sampling_by_reasoning": {"on": {"temperature": 0.6}},
                }
            )
        )


def test_top_p_above_one_raises():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(with_model({"api": "faux-chat", "top_p": 1.5}))


def test_instructions_without_support_raise():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(
            with_model(
                {
                    "api": "faux-decision",
                    "supports_instructions": False,
                    "instructions": "be nice",
                }
            )
        )


def test_missing_providers_key_raises():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict({})


def test_empty_providers_raises():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict({"providers": {}})


def test_non_mapping_root_raises():
    with pytest.raises(ConfigError):
        ModelCatalog.from_dict(cast("Mapping[str, object]", ["providers"]))


def test_from_yaml_valid_file(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text(
        "providers:\n"
        "  faux:\n"
        "    type: faux\n"
        "    models:\n"
        "      chat:\n"
        "        model: m1\n"
        "        api: faux-chat\n",
        encoding="utf-8",
    )
    catalog = ModelCatalog.from_yaml(path)
    entry = catalog.resolve(ModelRef("faux", "chat"))
    assert entry.capability == "chat"


def test_from_yaml_unparseable_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("providers: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="parse"):
        ModelCatalog.from_yaml(path)


def test_from_yaml_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError, match="read"):
        ModelCatalog.from_yaml(tmp_path / "missing.yaml")


def test_duplicate_api_registration_raises():
    registry = APIRegistry()
    spec = APISpec(
        id="dup",
        capability="chat",
        config_cls=ChatModelConfig,
        adapter=FauxChatAdapter(),
    )
    registry.register(spec)
    with pytest.raises(ConfigError, match="already registered"):
        registry.register(spec)


def test_duplicate_provider_registration_raises():
    from agent_core.ai.models import FauxProviderConfig
    from agent_core.ai.providers.faux import _factory

    registry = ProviderRegistry()
    spec = ProviderSpec(type_id="dup", config_cls=FauxProviderConfig, factory=_factory)
    registry.register(spec)
    with pytest.raises(ConfigError, match="already registered"):
        registry.register(spec)


def test_duplicate_compat_registration_raises():
    profile = CompatProfile(id="dup-profile")
    register_compat(profile)
    with pytest.raises(ConfigError, match="already registered"):
        register_compat(profile)


def test_process_wide_registry_rejects_existing_api():
    spec = APISpec(
        id="openai-completions",
        capability="chat",
        config_cls=ChatModelConfig,
        adapter=FauxChatAdapter(),
    )
    with pytest.raises(ConfigError, match="already registered"):
        API_REGISTRY.register(spec)


async def test_concurrent_resolves_do_not_pollute_configuration():
    config = ChatModelConfig(
        model="m",
        api="faux-chat",
        profile="qwen-thinking-toggle",
        reasoning=ReasoningConfig(supported=["on", "off"], default="off"),
        sampling_by_reasoning={"on": SamplingConfig(temperature=0.42)},
    )
    before = config.model_dump()

    async def resolve(index: int):
        options = RequestOptions(reasoning="on" if index % 2 else "off")
        reasoning = resolve_reasoning(config, options)
        sampling = resolve_sampling(config, options, reasoning.level)
        return reasoning.level, sampling

    results = await asyncio.gather(*(resolve(i) for i in range(16)))
    for index, (level, sampling) in enumerate(results):
        expected = "on" if index % 2 else "off"
        assert level == expected
        if expected == "on":
            # sampling_by_reasoning overrides the profile default (0.6).
            assert sampling.temperature == 0.42
        else:
            # The qwen profile default for non-thinking mode.
            assert sampling.temperature == 0.7
    assert config.model_dump() == before

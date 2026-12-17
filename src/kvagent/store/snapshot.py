"""Immutable session configuration, model, prompt and tool snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_core.agent.context.types import ContextBudget
from agent_core.agent.types import DEFAULT_TOOL_TIMEOUT_S, validate_tool_timeout
from agent_core.ai.types import ToolDefinition
from kvagent.prompts.prefix import PromptSnapshot

__all__ = [
    "ModelSnapshot",
    "RunConfig",
    "SessionSnapshot",
    "SkillSnapshot",
    "ToolSnapshot",
]

SNAPSHOT_FORMAT_VERSION = 2


@dataclass(frozen=True)
class RunConfig:
    """Run parameters fixed when a session is created.

    Attributes:
        preset: Tool and prompt preset name.
        max_turns: Maximum logical model calls per run.
        max_tool_concurrency: Maximum concurrent safe tool calls per batch.
        max_output_tokens: Effective main request output limit, if any.
        context_window: Effective context window used for the budget.
        no_compact: Whether automatic compaction and recovery are disabled.
        enable_skills: Whether project and user skills were enabled.
        no_project_instructions: Whether project instructions were skipped.
        tool_timeout_s: Default execution deadline in seconds per tool call.
    """

    preset: str
    max_turns: int = 15
    max_tool_concurrency: int = 4
    max_output_tokens: int | None = None
    context_window: int | None = None
    no_compact: bool = False
    enable_skills: bool = True
    no_project_instructions: bool = False
    tool_timeout_s: float = DEFAULT_TOOL_TIMEOUT_S

    def __post_init__(self) -> None:
        validate_tool_timeout(self.tool_timeout_s)


@dataclass(frozen=True)
class ModelSnapshot:
    """Fixed model identity and authorization policy for one session.

    Attributes:
        provider_id: Reference provider id.
        model_id: Reference model id.
        model: Backend model name.
        api: Protocol adapter id.
        profile: Compat profile id, if any.
        reasoning: Effective default reasoning level, if any.
        supports_images: Whether image inputs are enabled.
        supports_tools: Whether tool declarations are allowed.
        stream_usage: Whether streaming requests ask for usage.
        replay_thinking: Explicit reasoning replay override, if any.
        temperature: Default sampling temperature, if any.
        top_p: Default nucleus sampling value, if any.
        top_k: Default top-k value, if any.
        context_window: Configured model context window, if any.
        max_output_tokens: Configured model output limit, if any.
        request_settings_digest: Digest of request body and reasoning settings.
        endpoint_digest: Digest of provider type and endpoint; excludes
            credentials and headers.
        session_access: Effective access policy: ``local``,
            ``allow_cloud`` or ``disabled``.
    """

    provider_id: str
    model_id: str
    model: str
    api: str
    profile: str | None = None
    reasoning: str | None = None
    supports_images: bool = False
    supports_tools: bool = True
    stream_usage: bool = True
    replay_thinking: bool | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    request_settings_digest: str = ""
    endpoint_digest: str = ""
    session_access: str = "disabled"

    def identity(self) -> dict[str, Any]:
        """Return the fixed identity fields compared on resume.

        Authorization policy is checked separately so revoking access is
        reported as an authorization failure rather than a model change.
        """
        return {
            "provider_id": self.provider_id,
            "model_id": self.model_id,
            "model": self.model,
            "api": self.api,
            "profile": self.profile,
            "reasoning": self.reasoning,
            "supports_images": self.supports_images,
            "supports_tools": self.supports_tools,
            "stream_usage": self.stream_usage,
            "replay_thinking": self.replay_thinking,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "context_window": self.context_window,
            "max_output_tokens": self.max_output_tokens,
            "request_settings_digest": self.request_settings_digest,
            "endpoint_digest": self.endpoint_digest,
        }


@dataclass(frozen=True)
class SkillSnapshot:
    """One skill advertised and loadable at session creation.

    Attributes:
        name: Skill name.
        description: Skill description shown in the prompt.
        root: Canonical skill directory.
        loader: Approved loader tool name.
        digest: SHA-256 of the ``SKILL.md`` bytes.
    """

    name: str
    description: str
    root: str
    loader: str
    digest: str


@dataclass(frozen=True)
class ToolSnapshot:
    """One model-facing tool declaration and its implementation source.

    Attributes:
        name: Tool name.
        source: Implementation origin such as ``builtin``, ``skill`` or
            ``mcp:<source digest>``.
        definition: Complete declaration shown to the model.
    """

    name: str
    source: str
    definition: ToolDefinition


@dataclass(frozen=True)
class SessionSnapshot:
    """All immutable inputs fixed for one session.

    Attributes:
        config: Effective run parameters.
        model: Fixed model identity and access policy.
        prompt: Complete rendered prompt snapshot.
        tools: Declared tools with implementation sources.
        skills: Authorized skills from discovery.
        budget: Context budget, or ``None`` when no window was configured.
        namespace: Prefix namespace mixed into static digests.
        prefix_hash: Static prefix hash of the saved system and tools.
    """

    config: RunConfig
    model: ModelSnapshot
    prompt: PromptSnapshot
    tools: tuple[ToolSnapshot, ...] = ()
    skills: tuple[SkillSnapshot, ...] = ()
    budget: ContextBudget | None = None
    namespace: str = ""
    prefix_hash: str = ""
    format_version: int = SNAPSHOT_FORMAT_VERSION

"""Canonical prompt snapshots and stable prefix digests.

A snapshot fixes the system text and tool definitions at the start of a run.
Its ``prefix_hash`` hashes only that static material (no messages), using the
same deterministic serialization as the AI Layer, so ordinary continuation
turns, tool results, on-demand skill content and compaction never change it.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent_core.ai.types import Context, ToolDefinition
from agent_core.ai.utils.serialize import canonical_json, context_digest
from kvagent.prompts.project import ProjectInstructions

__all__ = [
    "PromptSection",
    "PromptSnapshot",
    "compute_prefix_hash",
    "prompt_namespace",
]


@dataclass(frozen=True)
class PromptSection:
    """One named prompt segment.

    Attributes:
        name: Segment name such as ``preamble``, ``tools`` or ``rules``.
        content: Rendered text of the segment, without wrapper tags.
    """

    name: str
    content: str


@dataclass(frozen=True)
class PromptSnapshot:
    """Fixed system text, displayed tools and provenance for one run.

    Attributes:
        system_text: Complete system prompt sent as ``Context.system``.
        sections: Rendered named segments in assembly order.
        tools: Tool definitions in prompt display order. Request
            serialization re-sorts them by name for the canonical prefix.
        project_instructions: Loaded ``AGENTS.md`` source and content when
            it was injected.
        prefix_hash: SHA-256 of the static system text, tool definitions
            and namespace.
        namespace: Protocol, model, profile and effective template
            parameters mixed into ``prefix_hash``.
    """

    system_text: str
    sections: tuple[PromptSection, ...]
    tools: tuple[ToolDefinition, ...]
    project_instructions: ProjectInstructions | None
    prefix_hash: str
    namespace: str

    @property
    def system(self) -> str:
        """Alias of :attr:`system_text`."""
        return self.system_text


def prompt_namespace(
    *,
    protocol: str,
    model: str | None,
    profile: str | None = None,
    reasoning: str | None = None,
) -> str:
    """Build the deterministic namespace mixed into prompt prefix hashes.

    Args:
        protocol: API adapter id that serializes the request.
        model: Backend model name.
        profile: Compat profile id, when one is configured.
        reasoning: Effective reasoning level when the model exposes one.

    Returns:
        A canonical string suitable for ``context_digest(..., namespace=...)``.
    """
    return canonical_json(
        {
            "protocol": protocol,
            "model": model,
            "profile": profile,
            "reasoning": reasoning,
        }
    )


def compute_prefix_hash(
    system_text: str | None,
    tools: tuple[ToolDefinition, ...] | list[ToolDefinition],
    *,
    namespace: str | None = None,
) -> str:
    """Hash the static system text and tool definitions.

    Args:
        system_text: Complete system prompt text sent to the model.
        tools: Tool definitions in any order.
        namespace: Protocol and model identity mixed into the digest.

    Returns:
        The 64-character hexadecimal prefix digest.
    """
    context = Context(messages=[], system=system_text, tools=list(tools))
    return context_digest(context, namespace=namespace)

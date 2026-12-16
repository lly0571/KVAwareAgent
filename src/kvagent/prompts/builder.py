"""Assemble segmented system prompts from the actual tools and skills.

The wording for built-in tools comes from the tool modules themselves
(``PROMPT_SNIPPET`` and the guideline constants) so the prompt cannot drift
from the declarations shipped with those tools. External tools fall back to
their declared description. Prompt templates follow Pi's segmented assembly
style at commit ``a56b83d2`` (MIT licensed); see ``README.md`` for the
recorded adaptations.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from agent_core.ai.errors import ConfigError
from agent_core.ai.types import ToolDefinition
from kvagent.prompts.prefix import (
    PromptSection,
    PromptSnapshot,
    compute_prefix_hash,
    prompt_namespace,
)
from kvagent.prompts.project import (
    ProjectInstructions,
    load_project_instructions,
)
from kvagent.tools.coding.bash import (
    PROMPT_GUIDELINES as BASH_GUIDELINES,
)
from kvagent.tools.coding.bash import (
    PROMPT_SNIPPET as BASH_SNIPPET,
)
from kvagent.tools.coding.edit import (
    PROMPT_GUIDELINES as EDIT_GUIDELINES,
)
from kvagent.tools.coding.edit import (
    PROMPT_SNIPPET as EDIT_SNIPPET,
)
from kvagent.tools.coding.grep import (
    PROMPT_GUIDELINES as GREP_GUIDELINES,
)
from kvagent.tools.coding.grep import (
    PROMPT_SNIPPET as GREP_SNIPPET,
)
from kvagent.tools.coding.read import (
    PROMPT_GUIDELINES as READ_GUIDELINES,
)
from kvagent.tools.coding.read import (
    PROMPT_SNIPPET as READ_SNIPPET,
)
from kvagent.tools.coding.write import (
    PROMPT_GUIDELINES as WRITE_GUIDELINES,
)
from kvagent.tools.coding.write import (
    PROMPT_SNIPPET as WRITE_SNIPPET,
)
from kvagent.tools.research.web_fetch import (
    WEB_FETCH_GUIDELINES,
    WEB_FETCH_PROMPT_SNIPPET,
)
from kvagent.tools.research.web_search import (
    WEB_SEARCH_GUIDELINES,
    WEB_SEARCH_PROMPT_SNIPPET,
)
from kvagent.tools.skills.read_skill import (
    PROMPT_SNIPPET as READ_SKILL_SNIPPET,
)

__all__ = [
    "PRESET_TOOL_ORDER",
    "SkillInfo",
    "build_prompt",
    "build_system_text",
    "load_template",
]

PRESETS = ("readonly", "coding", "research")
"""Supported prompt presets."""

PRESET_TOOL_ORDER = ("read", "grep", "write", "edit", "bash", "web_search", "web_fetch")
"""Display order for built-in tools; external tools are sorted after these."""

_TOOL_PROMPTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "read": (READ_SNIPPET, tuple(READ_GUIDELINES)),
    "grep": (GREP_SNIPPET, tuple(GREP_GUIDELINES)),
    "write": (WRITE_SNIPPET, tuple(WRITE_GUIDELINES)),
    "edit": (EDIT_SNIPPET, tuple(EDIT_GUIDELINES)),
    "bash": (BASH_SNIPPET, tuple(BASH_GUIDELINES)),
    "read_skill": (READ_SKILL_SNIPPET, ()),
    "web_search": (WEB_SEARCH_PROMPT_SNIPPET, (WEB_SEARCH_GUIDELINES,)),
    "web_fetch": (WEB_FETCH_PROMPT_SNIPPET, (WEB_FETCH_GUIDELINES,)),
}

_GENERAL_GUIDELINES = (
    "Use tools when you need information that is not already in the conversation.",
    "If a tool returns an error, read the message and adjust your approach.",
    "Do not repeat the same tool call with identical arguments unless the "
    "environment changed.",
)

_PERMISSIONS = {
    "coding": (
        "Use the available tools to inspect files, make changes and verify your work."
    ),
    "readonly": (
        "Use the available tools to inspect files. You cannot modify files or run "
        "commands."
    ),
}


@dataclass(frozen=True)
class SkillInfo:
    """Describe a skill that the current tool set can load.

    Attributes:
        name: Skill name.
        description: Short description shown to the model.
        location: Location the loader can read the skill from.
        loader: Name of the approved tool that can load this skill.
    """

    name: str
    description: str
    location: str
    loader: str


def load_template(name: str) -> str:
    """Read one bundled prompt template from this package.

    Args:
        name: File name under ``templates/``, for example ``summarize.md``.

    Returns:
        The UTF-8 template text.

    Raises:
        FileNotFoundError: If the bundled template is missing.
    """
    resource = resources.files("kvagent.prompts").joinpath("templates", name)
    return resource.read_text(encoding="utf-8")


def _definition(tool: AgentToolLike) -> ToolDefinition:
    """Return the model-facing definition of an AgentTool or definition."""
    definition = getattr(tool, "definition", None)
    if isinstance(definition, ToolDefinition):
        return definition
    if isinstance(tool, ToolDefinition):
        return tool
    raise ConfigError(f"Unsupported tool value {type(tool).__qualname__}")


type AgentToolLike = object


def _ordered_definitions(
    tools: Sequence[object],
) -> tuple[ToolDefinition, ...]:
    """Order built-in tools by preset position and external tools by name."""
    seen: dict[str, ToolDefinition] = {}
    for tool in tools:
        definition = _definition(tool)
        if not definition.name or not definition.name.strip():
            raise ConfigError("tool name must be non-empty")
        if definition.name in seen:
            raise ConfigError(f"duplicate tool name {definition.name!r}")
        seen[definition.name] = definition
    builtin = [seen[name] for name in PRESET_TOOL_ORDER if name in seen]
    external = sorted(
        (
            definition
            for name, definition in seen.items()
            if name not in PRESET_TOOL_ORDER
        ),
        key=lambda definition: definition.name,
    )
    return tuple([*builtin, *external])


def _one_line(text: str) -> str:
    """Collapse whitespace so one prompt entry stays on one line."""
    return " ".join(text.split())


def _assemble(
    preamble: str,
    tools: tuple[ToolDefinition, ...],
    skills: Sequence[SkillInfo],
    *,
    preset: str,
    workspace: Path | None,
    project_instructions: ProjectInstructions | None,
    addendum: str | None,
    model_name: str | None,
    provider_id: str | None,
    model_id: str | None,
    include_docs: bool,
) -> tuple[str, tuple[PromptSection, ...]]:
    """Render the ordered sections, skipping empty ones."""
    entries: list[tuple[str, str]] = []
    if preamble.strip():
        entries.append(("preamble", preamble.strip("\n")))

    if tools:
        lines = []
        for tool in tools:
            snippet, _ = _TOOL_PROMPTS.get(
                tool.name,
                (_one_line(tool.description) or f"Use the {tool.name} tool.", ()),
            )
            lines.append(f"- {tool.name}: {snippet}")
        entries.append(("tools", "<tools>\n" + "\n".join(lines) + "\n</tools>"))

    rules: list[str] = []
    for tool in tools:
        _, guidelines = _TOOL_PROMPTS.get(tool.name, ("", ()))
        for guideline in guidelines:
            if guideline and guideline not in rules:
                rules.append(guideline)
    for guideline in _GENERAL_GUIDELINES:
        if guideline not in rules:
            rules.append(guideline)
    if rules:
        entries.append(
            (
                "rules",
                "<rules>\n" + "\n".join(f"- {line}" for line in rules) + "\n</rules>",
            )
        )

    if include_docs and workspace is not None:
        root = Path(workspace).expanduser().resolve(strict=False)
        docs: list[str] = []
        for relative, label in (
            ("README.md", "Project overview"),
            ("docs/README.md", "Architecture and module index"),
        ):
            candidate = root / relative
            try:
                resolved = candidate.resolve(strict=False)
                resolved.relative_to(root)
                exists = candidate.is_file()
            except (OSError, ValueError):
                exists = False
            if exists:
                docs.append(f"- {relative}: {label}")
        if docs:
            entries.append(
                (
                    "docs",
                    "<docs>\nProject documentation available in the workspace:\n"
                    + "\n".join(docs)
                    + "\n</docs>",
                )
            )

    if addendum and addendum.strip():
        entries.append(("addendum", "<addendum>\n" + addendum + "\n</addendum>"))

    if project_instructions is not None:
        source = html.escape(project_instructions.path, quote=True)
        digest = html.escape(project_instructions.digest, quote=True)
        content = project_instructions.content.rstrip("\n")
        entries.append(
            (
                "project_context",
                f'<project_context source="{source}" digest="{digest}">\n'
                f"{content}\n</project_context>",
            )
        )

    tool_names = {tool.name for tool in tools}
    visible_skills = [
        skill
        for skill in skills
        if skill.loader in tool_names and skill.name and skill.loader
    ]
    if visible_skills:
        lines = [
            "Load a skill with the listed tool when a task matches its description.",
        ]
        for skill in visible_skills:
            lines.append(
                f"- {_one_line(skill.name)}: {_one_line(skill.description)} "
                f"(location: {_one_line(skill.location)}; loader: {_one_line(skill.loader)})"
            )
        entries.append(("skills", "<skills>\n" + "\n".join(lines) + "\n</skills>"))

    model_lines: list[str] = []
    if model_name:
        model_lines.append(f"Model: {model_name}")
    if provider_id:
        model_lines.append(f"Provider: {provider_id}")
    if model_id:
        model_lines.append(f"Model configuration: {model_id}")
    if model_lines:
        entries.append(("model", "<model>\n" + "\n".join(model_lines) + "\n</model>"))

    if preset in ("readonly", "coding") and workspace is not None:
        cwd = str(Path(workspace).expanduser().resolve(strict=False))
        entries.append(("cwd", f"<cwd>{cwd}</cwd>"))

    sections = tuple(PromptSection(name, content) for name, content in entries)
    return "\n\n".join(content for _, content in entries), sections


def build_prompt(
    *,
    preset: str,
    tools: Sequence[object] = (),
    workspace: Path | None = None,
    skills: Sequence[SkillInfo] = (),
    model_name: str | None = None,
    provider_id: str | None = None,
    model_id: str | None = None,
    append_system_prompt: str | None = None,
    custom_prompt: str | None = None,
    force_system_prompt: str | None = None,
    project_instructions: ProjectInstructions | None = None,
    include_project_instructions: bool = True,
    protocol: str = "openai-completions",
    profile: str | None = None,
    reasoning: str | None = None,
    namespace: str | None = None,
) -> PromptSnapshot:
    """Build one immutable prompt snapshot for a run.

    Args:
        preset: One of ``readonly``, ``coding`` or ``research``.
        tools: Available tools (``AgentTool`` or ``ToolDefinition``). Built-in
            tools use the prompt constants exported by the tool modules;
            external tools fall back to their description.
        workspace: Workspace directory used for project instructions,
            documentation references and the working-directory section.
        skills: Parsed skills. Only skills whose loader tool is available are
            advertised.
        model_name: Backend model name shown in the model section.
        provider_id: Provider id shown in the model section.
        model_id: Model configuration id shown in the model section.
        append_system_prompt: Extra system instructions kept as an addendum.
        custom_prompt: Replaces the role, tools, rules and docs sections while
            keeping later sections.
        force_system_prompt: Used verbatim as the whole system text. It has
            the highest precedence.
        project_instructions: Preloaded project instructions. When omitted,
            ``<workspace>/AGENTS.md`` is loaded automatically for coding and
            readonly presets unless ``include_project_instructions`` is false.
        include_project_instructions: Whether automatic loading of
            ``AGENTS.md`` is allowed.
        protocol: API adapter id included in the prefix namespace.
        profile: Compat profile id included in the prefix namespace.
        reasoning: Effective reasoning level included in the prefix namespace.
        namespace: Explicit prefix namespace overriding the computed one.

    Returns:
        A :class:`PromptSnapshot` with rendered sections, tool definitions,
        project instruction provenance and the static prefix hash.

    Raises:
        ConfigError: If the preset is unknown or tool declarations conflict.
        ProjectInstructionsError: If ``AGENTS.md`` exists but cannot be read
            safely.
    """
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}")
    ordered = _ordered_definitions(tools)
    resolved_namespace = namespace or prompt_namespace(
        protocol=protocol, model=model_name, profile=profile, reasoning=reasoning
    )

    loaded = project_instructions
    if (
        force_system_prompt is None
        and loaded is None
        and include_project_instructions
        and workspace is not None
    ):
        if preset in ("readonly", "coding"):
            loaded = load_project_instructions(workspace)

    if force_system_prompt is not None:
        loaded = None
        sections = (PromptSection("preamble", force_system_prompt),)
        system_text = force_system_prompt
    else:
        if preset == "research":
            preamble = load_template("research.md").strip("\n")
        else:
            role = (
                "coding assistant"
                if preset == "coding"
                else "read-only coding assistant"
            )
            workspace_text = (
                str(Path(workspace).expanduser().resolve(strict=False))
                if workspace is not None
                else "(unknown)"
            )
            preamble = (
                load_template("coding.md")
                .format(
                    role=role,
                    workspace=workspace_text,
                    permission=_PERMISSIONS[preset],
                )
                .strip("\n")
            )
        if custom_prompt is not None:
            system_text, sections = _assemble(
                custom_prompt,
                ordered,
                skills,
                preset=preset,
                workspace=workspace,
                project_instructions=loaded,
                addendum=append_system_prompt,
                model_name=model_name,
                provider_id=provider_id,
                model_id=model_id,
                include_docs=False,
            )
            # A custom preamble replaces the tool, rules and docs sections.
            sections = tuple(
                section
                for section in sections
                if section.name not in ("tools", "rules", "docs")
            )
            system_text = "\n\n".join(section.content for section in sections)
        else:
            system_text, sections = _assemble(
                preamble,
                ordered,
                skills,
                preset=preset,
                workspace=workspace,
                project_instructions=loaded,
                addendum=append_system_prompt,
                model_name=model_name,
                provider_id=provider_id,
                model_id=model_id,
                include_docs=preset != "research",
            )

    prefix_hash = compute_prefix_hash(
        system_text, ordered, namespace=resolved_namespace
    )
    return PromptSnapshot(
        system_text=system_text,
        sections=sections,
        tools=ordered,
        project_instructions=loaded,
        prefix_hash=prefix_hash,
        namespace=resolved_namespace,
    )


def build_system_text(**kwargs: object) -> str:
    """Return only the rendered system text for one snapshot.

    Accepts the same keyword arguments as :func:`build_prompt`.
    """
    return build_prompt(**kwargs).system_text  # type: ignore[arg-type]

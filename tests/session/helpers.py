"""Shared offline fixtures for session tests."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from agent_core.agent import AgentTool
from agent_core.agent.context import ContextBudget
from agent_core.ai import (
    AIClient,
    ImageContent,
    ModelCatalog,
    ModelRef,
    ToolDefinition,
)
from agent_core.ai.providers.faux import FauxProvider
from kvagent.prompts import PromptSnapshot, build_prompt
from kvagent.store import (
    ModelSnapshot,
    RunConfig,
    SessionSnapshot,
    SessionStore,
    ToolSnapshot,
)

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {
                "chat": {"model": "faux-chat-1", "api": "faux-chat"},
            },
        }
    }
}
CHAT = ModelRef("faux", "chat")


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


def png_bytes() -> bytes:
    return base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
        "+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )


def png_image() -> ImageContent:
    return ImageContent(data=png_bytes(), mime_type="image/png", width=1, height=1)


LOOKUP_DEFINITION = ToolDefinition(
    name="lookup",
    description="Look up a key.",
    parameters={
        "type": "object",
        "properties": {"key": {"type": "string"}},
        "required": ["key"],
        "additionalProperties": False,
    },
)


def lookup_tool(executions: list[dict[str, Any]] | None = None) -> AgentTool:
    async def execute(arguments: dict[str, Any]) -> str:
        if executions is not None:
            executions.append(dict(arguments))
        return f"value:{arguments.get('key')}"

    return AgentTool(definition=LOOKUP_DEFINITION, execute=execute)


def make_snapshot(
    tmp_path: Path,
    *,
    tools: list[AgentTool] | None = None,
    model: ModelSnapshot | None = None,
    budget: ContextBudget | None = None,
    config: RunConfig | None = None,
    preset: str = "readonly",
) -> SessionSnapshot:
    tool_list = [lookup_tool()] if tools is None else tools
    workspace = tmp_path / "ws"
    workspace.mkdir(parents=True, exist_ok=True)
    prompt: PromptSnapshot = build_prompt(
        preset=preset,
        tools=tool_list,
        workspace=workspace,
        include_project_instructions=False,
    )
    tool_snapshots = tuple(
        ToolSnapshot(
            name=tool.definition.name,
            source="custom",
            definition=tool.definition,
        )
        for tool in tool_list
    )
    model_snapshot = model or ModelSnapshot(
        provider_id="faux",
        model_id="chat",
        model="faux-chat-1",
        api="faux-chat",
        endpoint_digest="faux-endpoint",
        session_access="local",
    )
    return SessionSnapshot(
        config=config or RunConfig(preset=preset),
        model=model_snapshot,
        prompt=prompt,
        tools=tool_snapshots,
        skills=(),
        budget=budget,
        namespace=prompt.namespace,
        prefix_hash=prompt.prefix_hash,
    )


def session_store(tmp_path: Path, name: str = "sessions.sqlite3") -> SessionStore:
    return SessionStore(tmp_path / name)

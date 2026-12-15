"""Acceptance tests for the minimal CLI example and its prompt assembly."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

import examples.minimal_agent as cli_module
from agent_core.ai import AIClient, ModelCatalog, ModelRef, ToolResultMessage
from agent_core.ai.errors import StreamInterruptedError
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from examples.minimal_agent import (
    build_preset_tools,
    build_system_prompt,
    main,
    run_question,
)
from kvagent.tools.research.providers.tavily import TavilyProvider

CATALOG = {
    "providers": {
        "faux": {
            "type": "faux",
            "models": {"chat": {"model": "faux-chat-1", "api": "faux-chat"}},
        }
    }
}
CHAT = ModelRef("faux", "chat")
SNAPSHOTS = Path(__file__).parent / "snapshots"


async def _no_sleep(_seconds: float) -> None:
    pass


def make_client(scripts: dict[str, Any]):
    provider = FauxProvider(scripts=scripts, sleep=_no_sleep)
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    return client, provider


class FixedProviders:
    """Independent search and fetch doubles used as one research backend."""

    def __init__(self, results: list[Any], document: Any) -> None:
        self.results = results
        self.document = document
        self.searches: list[tuple[str, int]] = []
        self.fetches: list[str] = []

    async def search(self, query: str, limit: int) -> list[Any]:
        self.searches.append((query, limit))
        return self.results[:limit]

    async def fetch(self, source: str) -> Any:
        self.fetches.append(source)
        return self.document


def write_notes(workspace: Path) -> str:
    room = "Amber-" + "7F3A2C9D"
    (workspace / "notes.txt").write_text(
        f"Meeting room: {room}\nOwner: Lin\n", encoding="utf-8"
    )
    return room


async def test_run_question_streams_answer_once_and_logs_tool_name_only(tmp_path):
    room = write_notes(tmp_path)
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        }
                    ]
                ),
                FauxChatScript(text=f"The meeting room is {room}."),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "Which room is booked?",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )

    assert code == 0
    assert stdout.getvalue() == f"The meeting room is {room}.\n"
    assert stdout.getvalue().count(room) == 1
    assert "[tool] read" in stderr.getvalue()
    assert room not in stderr.getvalue()
    assert "notes.txt" not in stderr.getvalue()
    assert "Meeting room:" not in stdout.getvalue()
    assert "Meeting room:" not in stderr.getvalue()

    assert len(provider.calls) == 2
    first = provider.calls[0]["context"]
    second = provider.calls[1]["context"]
    assert [tool.name for tool in first.tools] == ["read"]
    assert "Use read to examine files instead of cat or sed." in first.system
    assert "- grep:" not in first.system
    assert second.system == first.system
    assert second.tools == first.tools
    tool_results = [
        message
        for message in second.messages
        if message.__class__.__name__ == "ToolResultMessage"
    ]
    assert len(tool_results) == 1
    assert tool_results[0].tool_call_id == "call-1"
    assert tool_results[0].is_error is False
    assert room in tool_results[0].content
    calls = [
        message
        for message in second.messages
        if message.__class__.__name__ == "AssistantMessage"
    ]
    assert calls[0].tool_calls[0].id == "call-1"


async def test_no_ripgrep_degrades_to_read_with_notice(tmp_path):
    room = write_notes(tmp_path)
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        }
                    ]
                ),
                FauxChatScript(text=room),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "What is the room?",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )

    assert code == 0
    assert stdout.getvalue() == room + "\n"
    assert "ripgrep" in stderr.getvalue()
    assert "grep tool is disabled" in stderr.getvalue()
    assert [tool.name for tool in provider.calls[0]["context"].tools] == ["read"]


def test_build_preset_tools_includes_grep_when_available(tmp_path):
    tools, notices = build_preset_tools(
        "readonly", tmp_path, find_rg=lambda: "/usr/bin/rg"
    )
    assert [tool.definition.name for tool in tools] == ["read", "grep"]
    assert notices == []


def test_build_preset_tools_coding_enables_writes_and_shell(tmp_path):
    tools, notices = build_preset_tools(
        "coding", tmp_path, find_rg=lambda: "/usr/bin/rg"
    )
    assert [tool.definition.name for tool in tools] == [
        "read",
        "grep",
        "write",
        "edit",
        "bash",
    ]
    assert notices == []
    by_name = {tool.definition.name: tool for tool in tools}
    assert by_name["read"].concurrency_safe is True
    assert by_name["grep"].concurrency_safe is True
    assert by_name["write"].concurrency_safe is False
    assert by_name["edit"].concurrency_safe is False
    assert by_name["bash"].concurrency_safe is False


def test_build_preset_tools_research_uses_two_web_tools(tmp_path):
    from kvagent.tools.research.types import Document

    providers = FixedProviders(
        results=[],
        document=Document(url="https://example.com", content="text", title=None),
    )
    tools, notices = build_preset_tools(
        "research", tmp_path, search_provider=providers, fetch_provider=providers
    )
    assert [tool.definition.name for tool in tools] == ["web_search", "web_fetch"]
    assert notices == []
    assert all(tool.concurrency_safe for tool in tools)


async def test_agent_error_returns_exit_code_one_and_prints_detail(tmp_path):
    client, _ = make_client(
        {
            "chat": FauxChatScript(
                text="partial",
                fail_after_output=StreamInterruptedError("connection dropped"),
            )
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )

    assert code == 1
    assert stdout.getvalue() == "partial\n"
    assert "Agent failed: connection dropped" in stderr.getvalue()


async def test_exhausted_turns_return_exit_code_one(tmp_path):
    write_notes(tmp_path)
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        }
                    ]
                )
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        max_turns=1,
    )

    assert code == 1
    assert stdout.getvalue() == ""
    assert "without a final answer" in stderr.getvalue()


async def test_tool_error_is_shown_once_on_stderr_without_file_content(tmp_path):
    write_notes(tmp_path)
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "bad-1",
                            "name": "read",
                            "arguments": {"path": "missing.txt"},
                        },
                        {
                            "id": "ok-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        },
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )

    assert code == 0
    assert stdout.getvalue() == "done\n"
    text = stderr.getvalue()
    assert text.count("[tool error] read:") == 1
    assert "File not found: missing.txt" in text
    assert "Meeting room:" not in text


def test_main_uses_injected_client_and_returns_success(tmp_path):
    room = write_notes(tmp_path)
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        }
                    ]
                ),
                FauxChatScript(text=room),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = main(
        [
            "--workspace",
            str(tmp_path),
            "--provider",
            "faux",
            "--model",
            "chat",
            "Which room?",
        ],
        client=client,
        stdout=stdout,
        stderr=stderr,
    )

    assert code == 0
    assert stdout.getvalue() == room + "\n"
    assert "[tool] read" in stderr.getvalue()


def test_main_maps_keyboard_interrupt_to_exit_code_130(monkeypatch, tmp_path):
    async def interrupting(args, *, client, stdout, stderr):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "_run_cli", interrupting)
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    stderr = io.StringIO()
    code = main(
        [
            "--workspace",
            str(tmp_path),
            "--provider",
            "faux",
            "--model",
            "chat",
            "Question",
        ],
        client=client,
        stdout=io.StringIO(),
        stderr=stderr,
    )
    assert code == 130
    assert "Interrupted." in stderr.getvalue()


def test_main_argument_errors_keep_argparse_exit_code_two():
    with pytest.raises(SystemExit) as excinfo:
        main(["--not-a-flag", "question"], stdout=io.StringIO(), stderr=io.StringIO())
    assert excinfo.value.code == 2


def test_main_reports_bad_workspace_as_runtime_failure(tmp_path):
    missing = tmp_path / "missing-workspace"
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    stderr = io.StringIO()
    code = main(
        [
            "--workspace",
            str(missing),
            "--provider",
            "faux",
            "--model",
            "chat",
            "Question",
        ],
        client=client,
        stdout=io.StringIO(),
        stderr=stderr,
    )
    assert code == 1
    assert "Error:" in stderr.getvalue()


async def test_interrupt_propagates_cancellation_and_closes_stream(tmp_path):
    closed = False
    entered = asyncio.Event()

    class BlockingClient:
        def bind(self, ref: ModelRef):
            def stream_fn(context, options):
                async def gen():
                    nonlocal closed
                    try:
                        entered.set()
                        await asyncio.Event().wait()
                        yield None
                    finally:
                        closed = True

                return gen()

            return stream_fn

    task = asyncio.create_task(
        run_question(
            "Question",
            client=BlockingClient(),  # type: ignore[arg-type]
            ref=CHAT,
            workspace=tmp_path,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            find_rg=lambda: None,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed is True


async def test_research_preset_runs_two_tools_and_cites_fetched_page(tmp_path):
    from kvagent.tools.research.types import Document, SearchResult

    providers = FixedProviders(
        results=[
            SearchResult(
                title="Source A",
                url="https://a.example/doc",
                snippet="Pointer to the next keyword: lavender-42",
                score=0.9,
            )
        ],
        document=Document(
            url="https://a.example/doc",
            title="Source A",
            content="The answer is orchid-17.\nSecond line.\n",
        ),
    )
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "search-1",
                            "name": "web_search",
                            "arguments": {"query": "lavender-42", "limit": 3},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "fetch-1",
                            "name": "web_fetch",
                            "arguments": {"source": "https://a.example/doc"},
                        }
                    ]
                ),
                FauxChatScript(text="Answer: orchid-17. Source: https://a.example/doc"),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "What is the value?",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        preset="research",
        stdout=stdout,
        stderr=stderr,
        search_provider=providers,
        fetch_provider=providers,
    )

    assert code == 0
    assert providers.searches == [("lavender-42", 3)]
    assert providers.fetches == ["https://a.example/doc"]
    assert stdout.getvalue() == ("Answer: orchid-17. Source: https://a.example/doc\n")
    assert stderr.getvalue().count("[tool] web_search") == 1
    assert stderr.getvalue().count("[tool] web_fetch") == 1
    first = provider.calls[0]["context"]
    assert [tool.name for tool in first.tools] == ["web_search", "web_fetch"]
    assert "research assistant" in first.system
    assert "web_search" in first.system
    assert "web_fetch" in first.system
    second = provider.calls[1]["context"]
    results = [
        message
        for message in second.messages
        if message.__class__.__name__ == "ToolResultMessage"
    ]
    assert results[0].tool_call_id == "search-1"
    assert "https://a.example/doc" in results[0].content
    assert "lavender-42" in results[0].content
    final_request = provider.calls[2]["context"]
    final_results = [
        message
        for message in final_request.messages
        if message.__class__.__name__ == "ToolResultMessage"
    ]
    assert [message.tool_call_id for message in final_results] == [
        "search-1",
        "fetch-1",
    ]
    assert "orchid-17" in final_results[1].content


def _snapshot(name: str) -> Any:
    return json.loads((SNAPSHOTS / name).read_text(encoding="utf-8"))


async def test_cli_prompt_and_tool_definition_snapshots(tmp_path):
    from kvagent.tools.research.types import Document

    prompts = _snapshot("cli_prompts.json")
    definitions = _snapshot("tool_definitions.json")
    fixed = FixedProviders(
        results=[],
        document=Document(url="https://example.com", content="text", title=None),
    )
    assemblies = {
        "readonly_with_grep": build_preset_tools(
            "readonly", tmp_path, find_rg=lambda: "/usr/bin/rg"
        )[0],
        "readonly_without_grep": build_preset_tools(
            "readonly", tmp_path, find_rg=lambda: None
        )[0],
        "coding": build_preset_tools("coding", tmp_path, find_rg=lambda: "/usr/bin/rg")[
            0
        ],
        "research": build_preset_tools(
            "research", tmp_path, search_provider=fixed, fetch_provider=fixed
        )[0],
    }
    preset_names = {
        "readonly_with_grep": "readonly",
        "readonly_without_grep": "readonly",
        "coding": "coding",
        "research": "research",
    }
    for key, tools in assemblies.items():
        prompt = build_system_prompt(
            tools, preset=preset_names[key], workspace=tmp_path
        )
        expected = prompts[key].replace("__WORKSPACE__", str(tmp_path))
        assert prompt == expected, key
        for tool in tools:
            actual = {
                "name": tool.definition.name,
                "description": tool.definition.description,
                "parameters": tool.definition.parameters,
            }
            assert actual == definitions[tool.definition.name], tool.definition.name


async def test_research_errors_are_safe_for_history_and_stderr(tmp_path):
    key = "fake-key-for-echo-test"
    source = "https://a.example/page"

    def echo(request: httpx.Request) -> httpx.Response:
        detail = "private detail " + request.headers["authorization"]
        if request.url.path == "/search":
            return httpx.Response(401, text=detail)
        return httpx.Response(
            200,
            json={"results": [], "failed_results": [{"url": source, "error": detail}]},
        )

    calls = [
        {"id": "q", "name": "web_search", "arguments": {"query": "test"}},
        {"id": "p", "name": "web_fetch", "arguments": {"source": source}},
    ]
    client, chat = make_client(
        {"chat": [FauxChatScript(tool_calls=calls), FauxChatScript(text="done")]}
    )
    err = io.StringIO()
    async with client, httpx.AsyncClient(transport=httpx.MockTransport(echo)) as http:
        backend = TavilyProvider(api_key=key, http_client=http)
        code = await run_question(
            "Question",
            client=client,
            ref=CHAT,
            workspace=tmp_path,
            preset="research",
            search_provider=backend,
            fetch_provider=backend,
            stdout=io.StringIO(),
            stderr=err,
        )
    assert code == 0
    results = [
        msg
        for msg in chat.calls[1]["context"].messages
        if isinstance(msg, ToolResultMessage)
    ]
    assert [msg.tool_call_id for msg in results] == ["q", "p"]
    assert all(msg.is_error for msg in results)
    assert "HTTP 401" in err.getvalue()
    assert "could not extract" in err.getvalue()
    for text in [err.getvalue(), *(msg.content for msg in results)]:
        assert key not in text
        assert "private detail" not in text

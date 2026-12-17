"""Acceptance tests for the minimal CLI example and its prompt assembly."""

from __future__ import annotations

import asyncio
import io
import json
import re
import shutil
from pathlib import Path
from typing import Any

import httpx
import pytest

import examples.minimal_agent as cli_module
from agent_core.agent import AgentTool, ToolEnd, ToolStart
from agent_core.ai import (
    AIClient,
    ModelCatalog,
    ModelRef,
    ToolCall,
    ToolDefinition,
    ToolResultMessage,
)
from agent_core.ai.errors import StreamInterruptedError
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from examples.minimal_agent import (
    build_parser,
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


async def test_run_question_streams_answer_once_and_logs_safe_summary(tmp_path):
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
    text = stderr.getvalue()
    assert "[tool] read #1 path=notes.txt" in text
    assert re.search(r"\[tool ok\] read #1 returned \d[\d,]* bytes", text)
    assert room not in text
    assert "Meeting room:" not in text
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
    assert text.count("[tool error] read #1:") == 1
    assert "[tool] read #1 path=missing.txt" in text
    assert "[tool ok] read #2 returned" in text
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
        catalog = ModelCatalog.from_dict(CATALOG)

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
            tools,
            preset=preset_names[key],
            workspace=tmp_path,
            model_name="faux-chat-1",
            provider_id="faux",
            model_id="chat",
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


async def test_coding_tools_render_safe_parameters_and_success_summaries(tmp_path):
    rg = shutil.which("rg")
    if rg is None:
        pytest.skip("ripgrep is required for the grep summary test")
    old_secret = "Token-" + "8C1F6D2A"
    new_secret = "Replacement-" + "5B9E4A71"
    content = f"token {old_secret}\nsecond line\n"
    replacement = f"replacement-{new_secret}"
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "w1",
                            "name": "write",
                            "arguments": {"path": "report.txt", "content": content},
                        },
                        {
                            "id": "r1",
                            "name": "read",
                            "arguments": {"path": "report.txt", "limit": 5},
                        },
                        {
                            "id": "e1",
                            "name": "edit",
                            "arguments": {
                                "path": "report.txt",
                                "edits": [
                                    {
                                        "oldText": f"token {old_secret}",
                                        "newText": replacement,
                                    }
                                ],
                            },
                        },
                        {
                            "id": "g1",
                            "name": "grep",
                            "arguments": {
                                "pattern": "second line",
                                "path": "report.txt",
                            },
                        },
                        {
                            "id": "b1",
                            "name": "bash",
                            "arguments": {"command": "echo hi"},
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
        preset="coding",
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: rg,
    )

    assert code == 0
    assert stdout.getvalue() == "done\n"
    assert (tmp_path / "report.txt").read_text(encoding="utf-8") == (
        f"{replacement}\nsecond line\n"
    )
    text = stderr.getvalue()
    tool_lines = [line for line in text.splitlines() if line.startswith("[tool")]
    assert len(tool_lines) == 10
    starts = [line for line in tool_lines if line.startswith("[tool] ")]
    assert starts == [
        f"[tool] write #1 path=report.txt bytes={len(content.encode())}",
        "[tool] read #2 path=report.txt limit=5",
        "[tool] edit #3 path=report.txt edits=1",
        '[tool] grep #4 pattern="second line" path=report.txt',
        '[tool] bash #5 command=echo preview="echo hi"',
    ]
    oks = [line for line in tool_lines if line.startswith("[tool ok]")]
    assert len(oks) == 5
    assert re.fullmatch(r"\[tool ok\] write #1 wrote file · \d+ ms", oks[0])
    assert re.fullmatch(
        r"\[tool ok\] read #2 returned [\d,]+ bytes · \d+ ms",
        next(line for line in oks if "#2" in line),
    )
    assert re.fullmatch(
        r"\[tool ok\] edit #3 replaced 1 block · \d+ ms",
        next(line for line in oks if "#3" in line),
    )
    assert re.fullmatch(
        r"\[tool ok\] grep #4 returned [\d,]+ bytes · \d+ ms",
        next(line for line in oks if "#4" in line),
    )
    assert re.fullmatch(
        r"\[tool ok\] bash #5 succeeded, returned 3 bytes · \d+ ms",
        next(line for line in oks if "#5" in line),
    )
    assert old_secret not in text
    assert new_secret not in text
    assert "token Token-" not in text
    assert "second line\n" not in text
    results = [
        message
        for message in provider.calls[1]["context"].messages
        if isinstance(message, ToolResultMessage)
    ]
    assert len(results) == 5
    assert not any(result.is_error for result in results)


async def test_research_no_results_and_fetch_page_summaries(tmp_path):
    from kvagent.tools.research.types import Document

    providers = FixedProviders(
        results=[],
        document=Document(
            url="https://a.example/doc",
            title="Source A",
            content="Line one\nLine two\nLine three\n",
        ),
    )
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "search-1",
                            "name": "web_search",
                            "arguments": {"query": "nothing-here", "limit": 2},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "fetch-1",
                            "name": "web_fetch",
                            "arguments": {
                                "source": "https://a.example/doc",
                                "offset": 2,
                                "limit": 1,
                            },
                        }
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        preset="research",
        stdout=io.StringIO(),
        stderr=stderr,
        search_provider=providers,
        fetch_provider=providers,
    )

    assert code == 0
    text = stderr.getvalue()
    assert "[tool] web_search #1 query=nothing-here limit=2" in text
    assert "[tool ok] web_search #1 no results" in text
    assert "[tool] web_fetch #2 source=https://a.example/doc offset=2 limit=1" in text
    assert re.search(r"\[tool ok\] web_fetch #2 returned [\d,]+ bytes", text)


async def test_unknown_parse_invalid_and_truncated_calls_render_safely(tmp_path):
    write_notes(tmp_path)
    hidden_value = "Hidden-" + "3E9A7C51"
    raw_secret = "Raw-" + "6D2B8F43"
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "unknown-1",
                            "name": "mystery",
                            "arguments": {"path": hidden_value},
                        },
                        {
                            "id": "parse-1",
                            "name": "read",
                            "arguments": f'{{"path": "{raw_secret}"',
                        },
                        {
                            "id": "type-1",
                            "name": "read",
                            "arguments": {"path": 42, "limit": "20", "offset": 1},
                        },
                    ]
                ),
                FauxChatScript(
                    stop_reason="length",
                    tool_calls=[
                        {
                            "id": "cut-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt", "limit": 10},
                        }
                    ],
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
        max_turns=4,
    )

    assert code == 0
    assert stdout.getvalue() == "done\n"
    text = stderr.getvalue()
    assert "[tool] mystery #1\n" in text
    assert "[tool error] mystery #1: Unknown tool 'mystery'" in text
    assert "[tool] read #2\n" in text
    assert "[tool error] read #2: Invalid arguments for tool 'read'" in text
    assert "[tool] read #3 offset=1\n" in text
    assert "[tool error] read #3: Invalid arguments for tool 'read' at limit" in text
    assert "[tool] read #4 path=notes.txt limit=10\n" in text
    assert "[tool error] read #4: Tool call not executed" in text
    assert "truncated by the output length limit" in text
    assert hidden_value not in text
    assert raw_secret not in text
    assert "42" not in text
    assert text.count("[tool error]") == 4
    assert [tool.name for tool in provider.calls[0]["context"].tools] == ["read"]


async def test_parallel_same_name_calls_show_start_and_completion_numbers(
    monkeypatch, tmp_path
):
    slow_started = asyncio.Event()
    fast_finished = asyncio.Event()

    async def execute(arguments: dict[str, Any]) -> str:
        if arguments["path"] == "slow.txt":
            slow_started.set()
            await fast_finished.wait()
            return "slow-result"
        await slow_started.wait()
        fast_finished.set()
        return "fast"

    tool = AgentTool(
        definition=ToolDefinition(
            name="read",
            description="Controlled parallel read.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        execute=execute,
        concurrency_safe=True,
    )
    monkeypatch.setattr(
        cli_module,
        "build_preset_tools",
        lambda *args, **kwargs: ([tool], []),
    )
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "slow-1",
                            "name": "read",
                            "arguments": {"path": "slow.txt"},
                        },
                        {
                            "id": "fast-1",
                            "name": "read",
                            "arguments": {"path": "fast.txt"},
                        },
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=stderr,
        find_rg=lambda: None,
    )

    assert code == 0
    tool_lines = [
        line for line in stderr.getvalue().splitlines() if line.startswith("[tool")
    ]
    assert tool_lines[:2] == [
        "[tool] read #1 path=slow.txt",
        "[tool] read #2 path=fast.txt",
    ]
    assert re.fullmatch(r"\[tool ok\] read #2 returned 4 bytes · \d+ ms", tool_lines[2])
    assert re.fullmatch(
        r"\[tool ok\] read #1 returned 11 bytes · \d+ ms", tool_lines[3]
    )
    assert len(tool_lines) == 4


async def test_diagnostic_values_hide_url_details_credentials_and_controls(tmp_path):
    from kvagent.tools.research.types import Document

    secret = "Fake-" + "7A6B5C4D3E2F"
    dirty_query = (
        f"https://user:{secret}@example.com/search?q={secret}#frag "
        f"token={secret} \x1b[31mred\u202e"
    )
    dirty_source = f"https://user:{secret}@example.com/doc?token={secret}#section"
    huge_query = "Q" * 400
    providers = FixedProviders(
        results=[],
        document=Document(url="https://a.example/doc", content="text", title=None),
    )
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "s1",
                            "name": "web_search",
                            "arguments": {"query": dirty_query},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "f1",
                            "name": "web_fetch",
                            "arguments": {"source": dirty_source},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "s2",
                            "name": "web_search",
                            "arguments": {"query": huge_query},
                        }
                    ]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        preset="research",
        stdout=io.StringIO(),
        stderr=stderr,
        search_provider=providers,
        fetch_provider=providers,
    )

    assert code == 0
    assert providers.searches == [
        (dirty_query, 5),
        (huge_query, 5),
    ]
    assert providers.fetches == [dirty_source]
    text = stderr.getvalue()
    assert secret not in text
    assert "user:" not in text
    assert "?token" not in text
    assert "#frag" not in text
    assert "#section" not in text
    assert "\x1b" not in text
    assert "\u202e" not in text
    assert "[redacted]" in text
    assert "https://example.com/search" in text
    assert "[tool] web_fetch #2 source=https://example.com/doc\n" in text
    search_lines = [
        line for line in text.splitlines() if line.startswith("[tool] web_search")
    ]
    assert len(search_lines) == 2
    assert all(line.count("\x1b") == 0 for line in search_lines)
    huge_parameters = search_lines[1].split(" ", 3)[3]
    assert len(huge_parameters) == 160
    assert huge_parameters.endswith("...")


async def test_each_run_starts_its_own_sequence_and_state(tmp_path):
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
                ),
                FauxChatScript(text="first"),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        }
                    ]
                ),
                FauxChatScript(text="second"),
            ]
        }
    )
    stderr = io.StringIO()
    stdout = io.StringIO()

    first = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )
    second = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
    )

    assert first == 0
    assert second == 0
    assert stdout.getvalue() == "first\nsecond\n"
    text = stderr.getvalue()
    assert text.count("[tool] read #1 path=notes.txt") == 2
    assert "[tool ok] read #1 returned" in text
    assert "#2" not in text


def test_renderer_measures_elapsed_time_from_tool_start_with_controlled_clock():
    now = [100.0]
    out = io.StringIO()
    err = io.StringIO()
    renderer = cli_module._OutputRenderer(
        stdout=out, stderr=err, known_tools={"read"}, clock=lambda: now[0]
    )
    call = ToolCall(
        id="c1",
        name="read",
        raw_arguments='{"path": "a.txt"}',
        arguments={"path": "a.txt"},
    )
    renderer.handle(ToolStart(turn=1, call=call))
    now[0] += 0.125
    renderer.handle(
        ToolEnd(
            turn=1,
            call=call,
            result=ToolResultMessage(
                tool_call_id="c1", tool_name="read", content="hello"
            ),
        )
    )
    bad = ToolCall(
        id="c2",
        name="read",
        raw_arguments='{"path": "b.txt"}',
        arguments={"path": "b.txt"},
    )
    renderer.handle(ToolStart(turn=1, call=bad))
    now[0] += 0.5
    renderer.handle(
        ToolEnd(
            turn=1,
            call=bad,
            result=ToolResultMessage(
                tool_call_id="c2",
                tool_name="read",
                content="first line\nsecond line",
                is_error=True,
            ),
        )
    )
    renderer.finish()

    assert out.getvalue() == ""
    assert err.getvalue().splitlines() == [
        "[tool] read #1 path=a.txt",
        "[tool ok] read #1 returned 5 bytes · 125 ms",
        "[tool] read #2 path=b.txt",
        "[tool error] read #2: first line · 500 ms",
    ]


async def test_run_question_uses_injected_clock(monkeypatch, tmp_path):
    now = [10.0]

    async def execute(arguments: dict[str, Any]) -> str:
        now[0] += 0.25
        return "ok"

    tool = AgentTool(
        definition=ToolDefinition(
            name="read",
            description="Controlled read.",
            parameters={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
        ),
        execute=execute,
    )
    monkeypatch.setattr(
        cli_module, "build_preset_tools", lambda *args, **kwargs: ([tool], [])
    )
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[{"id": "c1", "name": "read", "arguments": {}}]
                ),
                FauxChatScript(text="done"),
            ]
        }
    )
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=stderr,
        find_rg=lambda: None,
        clock=lambda: now[0],
    )

    assert code == 0
    assert "[tool ok] read #1 returned 2 bytes · 250 ms" in stderr.getvalue()


def test_build_parser_render_flag_defaults_and_help():
    parser = build_parser()
    defaults = parser.parse_args(["Question"])
    assert defaults.show_thinking is False
    assert defaults.verbose is False
    enabled = parser.parse_args(["--show-thinking", "--verbose", "Question"])
    assert enabled.show_thinking is True
    assert enabled.verbose is True

    help_text = " ".join(parser.format_help().split())
    assert "--show-thinking" in help_text
    assert "--verbose" in help_text
    assert "sensitive content" in help_text


@pytest.mark.parametrize(
    ("flags", "show_thinking", "verbose"),
    [
        ([], False, False),
        (["--show-thinking"], True, False),
        (["--verbose"], False, True),
        (["--show-thinking", "--verbose"], True, True),
    ],
)
def test_main_forwards_render_flags_with_injected_client(
    monkeypatch, tmp_path, flags, show_thinking, verbose
):
    captured: dict[str, Any] = {}

    async def fake_run_question(question: str, **kwargs: Any) -> int:
        captured["question"] = question
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli_module, "run_question", fake_run_question)
    client, _ = make_client({"chat": FauxChatScript(text="unused")})

    code = main(
        [
            *flags,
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
        stderr=io.StringIO(),
    )

    assert code == 0
    assert captured["show_thinking"] is show_thinking
    assert captured["verbose"] is verbose
    assert captured["question"] == "Question"


@pytest.mark.parametrize(
    ("flags", "show_thinking", "verbose"),
    [
        ([], False, False),
        (["--show-thinking", "--verbose"], True, True),
    ],
)
def test_main_forwards_render_flags_from_catalog_client(
    monkeypatch, tmp_path, flags, show_thinking, verbose
):
    captured: dict[str, Any] = {}

    async def fake_run_question(question: str, **kwargs: Any) -> int:
        captured["question"] = question
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli_module, "run_question", fake_run_question)
    client, _ = make_client({"chat": FauxChatScript(text="unused")})
    monkeypatch.setattr(
        cli_module.AIClient,
        "from_yaml",
        classmethod(lambda cls, path, *, env=None: client),
    )

    code = main(
        [
            *flags,
            "--workspace",
            str(tmp_path),
            "--provider",
            "faux",
            "--model",
            "chat",
            "Question",
        ],
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert code == 0
    assert captured["show_thinking"] is show_thinking
    assert captured["verbose"] is verbose


@pytest.mark.parametrize(
    ("flags", "show_thinking", "verbose"),
    [
        ([], False, False),
        (["--show-thinking"], True, False),
        (["--verbose"], False, True),
        (["--show-thinking", "--verbose"], True, True),
    ],
)
async def test_render_flags_split_streams_without_duplicates(
    tmp_path, flags, show_thinking, verbose
):
    room = write_notes(tmp_path)
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    thinking="Think about the file.",
                    chunk_size=100,
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                        }
                    ],
                ),
                FauxChatScript(
                    thinking="Now answer.",
                    text=f"The room is {room}.",
                    chunk_size=100,
                ),
            ]
        }
    )
    stdout = io.StringIO()
    stderr = io.StringIO()

    code = await run_question(
        "Which room?",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=stderr,
        find_rg=lambda: None,
        show_thinking=show_thinking,
        verbose=verbose,
    )

    out = stdout.getvalue()
    err = stderr.getvalue()
    assert code == 0
    assert out == f"The room is {room}.\n"
    assert "Think about the file." not in out
    assert "Meeting room:" not in out
    assert err.count("Think about the file.") == (1 if show_thinking else 0)
    assert err.count("Now answer.") == (1 if show_thinking else 0)
    assert err.count("[thinking]") == (2 if show_thinking else 0)
    if show_thinking:
        assert "[thinking] Think about the file.\n" in err
        assert "[thinking] Now answer.\n" in err
    assert "Meeting room:" in err if verbose else "Meeting room:" not in err
    assert err.count("Owner: Lin") == (1 if verbose else 0)
    assert err.count("[tool] read #1 path=notes.txt") == 1
    assert err.count("[tool ok] read #1 returned") == 1
    if not verbose:
        assert room not in err


async def test_render_flags_do_not_change_model_requests_or_tool_execution(tmp_path):
    write_notes(tmp_path)

    async def run_once(show_thinking: bool, verbose: bool):
        client, provider = make_client(
            {
                "chat": [
                    FauxChatScript(
                        thinking="Use the read tool.",
                        tool_calls=[
                            {
                                "id": "call-1",
                                "name": "read",
                                "arguments": {"path": "notes.txt"},
                            }
                        ],
                    ),
                    FauxChatScript(thinking="Ready.", text="The room is known."),
                ]
            }
        )
        code = await run_question(
            "Which room?",
            client=client,
            ref=CHAT,
            workspace=tmp_path,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            find_rg=lambda: None,
            show_thinking=show_thinking,
            verbose=verbose,
        )
        return code, provider

    plain_code, plain_provider = await run_once(False, False)
    detailed_code, detailed_provider = await run_once(True, True)

    assert plain_code == detailed_code == 0
    assert len(plain_provider.calls) == len(detailed_provider.calls) == 2

    def normalized(context: Any) -> Any:
        return (
            context.system,
            context.tools,
            [
                (
                    type(message).__name__,
                    getattr(message, "content", None),
                    getattr(message, "tool_call_id", None),
                    getattr(message, "is_error", None),
                    getattr(message, "tool_calls", None),
                    getattr(message, "thinking", None),
                    getattr(message, "name", None),
                )
                for message in context.messages
            ],
        )

    for plain, detailed in zip(
        plain_provider.calls, detailed_provider.calls, strict=True
    ):
        assert normalized(plain["context"]) == normalized(detailed["context"])

    definitions = _snapshot("tool_definitions.json")
    first = plain_provider.calls[0]["context"]
    expected_system = build_system_prompt(
        [
            tool
            for tool in cli_module.build_preset_tools(
                "readonly", tmp_path, find_rg=lambda: None
            )[0]
        ],
        preset="readonly",
        workspace=tmp_path,
        model_name="faux-chat-1",
        provider_id="faux",
        model_id="chat",
    )
    assert first.system == expected_system
    tool = first.tools[0]
    assert {
        "name": tool.name,
        "description": tool.description,
        "parameters": tool.parameters,
    } == definitions["read"]
    second_messages = plain_provider.calls[1]["context"].messages
    results = [
        message for message in second_messages if isinstance(message, ToolResultMessage)
    ]
    assert len(results) == 1
    assert results[0].tool_call_id == "call-1"
    assert results[0].is_error is False


async def test_cancel_closes_thinking_and_prints_no_false_tool_success(
    monkeypatch, tmp_path
):
    entered = asyncio.Event()

    async def execute(arguments: dict[str, Any]) -> str:
        entered.set()
        await asyncio.Event().wait()
        return "never"

    tool = AgentTool(
        definition=ToolDefinition(
            name="read",
            description="Hanging controlled read.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        execute=execute,
        concurrency_safe=True,
    )
    monkeypatch.setattr(
        cli_module, "build_preset_tools", lambda *args, **kwargs: ([tool], [])
    )
    client, _ = make_client(
        {
            "chat": FauxChatScript(
                thinking="Let me think",
                chunk_size=100,
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "read",
                        "arguments": {"path": "slow.txt"},
                    }
                ],
            )
        }
    )
    stderr = io.StringIO()
    task = asyncio.create_task(
        run_question(
            "Question",
            client=client,
            ref=CHAT,
            workspace=tmp_path,
            stdout=io.StringIO(),
            stderr=stderr,
            find_rg=lambda: None,
            show_thinking=True,
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    text = stderr.getvalue()
    assert "[thinking] Let me think\n" in text
    assert "[tool] read #1 path=slow.txt\n" in text
    assert "[tool ok]" not in text
    assert "[tool error]" not in text


async def test_render_flags_hide_terminal_controls_in_thinking_and_tool_text(tmp_path):
    (tmp_path / "control.txt").write_text(
        "visible-\x1b[31mred\x1b[0m\nnext\u202e\n", encoding="utf-8"
    )
    client, _ = make_client(
        {
            "chat": [
                FauxChatScript(
                    thinking="plan\x1b[2J\x07",
                    chunk_size=100,
                    tool_calls=[
                        {
                            "id": "call-1",
                            "name": "read",
                            "arguments": {"path": "control.txt"},
                        }
                    ],
                ),
                FauxChatScript(
                    thinking="done-thinking\x1b[0m",
                    text="answer",
                    chunk_size=100,
                ),
            ]
        }
    )
    stderr = io.StringIO()

    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=io.StringIO(),
        stderr=stderr,
        find_rg=lambda: None,
        show_thinking=True,
        verbose=True,
    )

    assert code == 0
    text = stderr.getvalue()
    assert "\x1b" not in text
    assert "\u202e" not in text
    assert "\x07" not in text
    assert "visible-" in text
    assert "plan" in text


def test_renderer_hides_controls_and_credentials_in_tool_names():
    out = io.StringIO()
    err = io.StringIO()
    renderer = cli_module._OutputRenderer(stdout=out, stderr=err, known_tools=set())
    call = ToolCall(
        id="c1",
        name="evil\x1b[31m token=abc123",
        raw_arguments="{}",
        arguments={},
    )
    renderer.handle(ToolStart(turn=1, call=call))
    renderer.handle(
        ToolEnd(
            turn=1,
            call=call,
            result=ToolResultMessage(
                tool_call_id="c1", tool_name=call.name, content="ok"
            ),
        )
    )
    renderer.finish()

    text = err.getvalue()
    assert "\x1b" not in text
    assert "abc123" not in text
    assert "[redacted]" in text
    assert text.count("#1") == 2


def _turn_hash_client(room: str):
    return make_client(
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


def test_turn_hash_log_records_prefix_prediction_per_request(tmp_path):
    room = write_notes(tmp_path)
    client, _ = _turn_hash_client(room)
    log = tmp_path / "turns.jsonl"

    code = main(
        [
            "--workspace",
            str(tmp_path),
            "--provider",
            "faux",
            "--model",
            "chat",
            "--kv-node",
            "gpu-7",
            "--show-context",
            "--turn-hash-log",
            str(log),
            "Which room?",
        ],
        client=client,
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )

    assert code == 0
    lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    cold, continued = lines
    assert cold["match_depth"] == -1 and cold["logical_shared_tokens"] == 0
    assert cold["recorded"] is True and cold["chain_depth"] == 1
    # The continuation shares the whole first request with the node.
    assert continued["chain_depth"] == 2 and continued["match_depth"] == 1
    assert continued["match_hash"] == cold["node_hash"]
    assert continued["logical_shared_tokens"] == cold["input_tokens"] > 0
    assert continued["cache_read_tokens"] is None
    for payload in lines:
        assert payload["skipped"] is None and payload["expected_cached_tokens"] is None


def test_turn_hash_lines_and_switch(tmp_path):
    room = write_notes(tmp_path)
    log = tmp_path / "turns.jsonl"

    def run(*extra: str) -> tuple[str, str]:
        client, _ = _turn_hash_client(room)
        stdout, stderr = io.StringIO(), io.StringIO()
        code = main(
            [
                "--workspace",
                str(tmp_path),
                "--provider",
                "faux",
                "--model",
                "chat",
                "--show-context",
                *extra,
                "Which room?",
            ],
            client=client,
            stdout=stdout,
            stderr=stderr,
        )
        assert code == 0
        return stdout.getvalue(), stderr.getvalue()

    enabled_out, enabled_err = run("--turn-hash-log", str(log))
    assert re.search(
        r"\[turn-hash\] #0 depth=1 shared=0/\d+ cache_read=unreported recorded=1",
        enabled_err,
    )
    assert re.search(
        r"\[turn-hash\] #1 depth=2 shared=10/\d+ cache_read=unreported recorded=1",
        enabled_err,
    )
    assert log.exists()

    log.unlink()
    disabled_out, disabled_err = run("--no-turn-hash", "--turn-hash-log", str(log))
    assert disabled_out == enabled_out
    assert "[turn-hash]" not in disabled_err
    assert not log.exists()


async def test_turn_hash_log_survives_cancellation_during_second_request(tmp_path):
    started = asyncio.Event()

    async def block_second_request(_delay: float):
        started.set()
        await asyncio.Event().wait()

    write_notes(tmp_path)
    log = tmp_path / "turns.jsonl"
    client, provider = make_client(
        {
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "name": "read",
                            "arguments": {"path": "notes.txt"},
                            "id": "call-1",
                        }
                    ]
                ),
                FauxChatScript(text="partial", delay=1),
            ]
        }
    )
    provider.sleep = block_second_request
    task = asyncio.create_task(
        run_question(
            "Which room?",
            client=client,
            ref=CHAT,
            workspace=tmp_path,
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            turn_hash_log=log,
        )
    )
    try:
        await asyncio.wait_for(started.wait(), timeout=2)
        assert json.loads(log.read_text(encoding="utf-8"))["recorded"] is True
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    first, cancelled = [
        json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
    ]
    assert first["sequence"] == 0 and first["recorded"]
    assert cancelled["sequence"] == 1 and not cancelled["recorded"]
    assert cancelled["match_hash"] == first["node_hash"]


async def test_turn_hash_log_write_failure_keeps_answer(tmp_path):
    client, _ = make_client({"chat": FauxChatScript(text="ok")})
    stdout = io.StringIO()
    code = await run_question(
        "Question",
        client=client,
        ref=CHAT,
        workspace=tmp_path,
        stdout=stdout,
        stderr=io.StringIO(),
        turn_hash_log=tmp_path,
    )
    assert code == 0 and stdout.getvalue() == "ok\n"

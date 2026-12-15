"""Tool-level tests for the Research tools with injected stub backends."""

from __future__ import annotations

import json

import httpx
import pytest

from agent_core.agent import (
    AgentTool,
    RunStopReason,
    agent_loop,
)
from agent_core.ai import (
    AIClient,
    AssistantMessage,
    ModelCatalog,
    ModelRef,
    ToolResultMessage,
    UserMessage,
)
from agent_core.ai.providers.faux import FauxChatScript, FauxProvider
from kvagent.tools.research import (
    Document,
    ProviderServerError,
    SearchResult,
    create_web_fetch_tool,
    create_web_search_tool,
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


class StubSearchProvider:
    """Search backend returning canned results per query."""

    def __init__(self, results_by_query: dict[str, list[SearchResult]]) -> None:
        self._results = results_by_query
        self.queries: list[tuple[str, int]] = []

    async def search(self, query: str, limit: int) -> list[SearchResult]:
        self.queries.append((query, limit))
        return self._results.get(query, [])[:limit]


class StubFetchProvider:
    """Fetch backend returning canned documents per source."""

    def __init__(self, documents: dict[str, Document]) -> None:
        self._documents = documents
        self.sources: list[str] = []

    async def fetch(self, source: str) -> Document:
        self.sources.append(source)
        try:
            return self._documents[source]
        except KeyError as exc:
            raise ProviderServerError(f"no document for {source}") from exc


def make_search_stub() -> StubSearchProvider:
    return StubSearchProvider(
        {
            "quantum flux": [
                SearchResult(
                    title="Alpha Notes",
                    url="https://a.example/alpha",
                    snippet="Mentions the quantum flux capacitor.",
                    score=0.9,
                ),
                SearchResult(
                    title="Unrelated",
                    url="https://z.example/z",
                    snippet="Nothing useful.",
                ),
            ],
            "quantum flux capacitor": [
                SearchResult(
                    title="Beta Answer",
                    url="https://b.example/beta",
                    snippet="States the calibration value.",
                    score=0.8,
                ),
            ],
        }
    )


def make_fetch_stub() -> StubFetchProvider:
    return StubFetchProvider(
        {
            "https://a.example/alpha": Document(
                url="https://a.example/alpha",
                content="Alpha page.\nThe key term is the quantum flux capacitor.",
                title="Alpha Notes",
            ),
            "https://b.example/beta": Document(
                url="https://b.example/beta",
                content="Beta page.\nThe calibration value is ZEPHYR-9.",
                title="Beta Answer",
            ),
        }
    )


async def test_schema_is_stable_across_backends():
    stub_search = create_web_search_tool(make_search_stub())
    stub_fetch = create_web_fetch_tool(make_fetch_stub())
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"results": []})
        )
    )
    tavily = TavilyProvider(api_key="unused-in-test", http_client=client)
    try:
        online_search = create_web_search_tool(tavily)
        online_fetch = create_web_fetch_tool(tavily)
        for stub, online in ((stub_search, online_search), (stub_fetch, online_fetch)):
            assert stub.definition.name == online.definition.name
            assert stub.definition.description == online.definition.description
            assert stub.definition.parameters == online.definition.parameters
    finally:
        await client.aclose()
    assert stub_search.definition.name == "web_search"
    assert stub_fetch.definition.name == "web_fetch"
    assert stub_search.definition.parameters["required"] == ["query"]
    assert stub_fetch.definition.parameters["required"] == ["source"]


async def test_multi_hop_flow_uses_search_then_fetch():
    search = make_search_stub()
    fetch = make_fetch_stub()
    web_search = create_web_search_tool(search)
    web_fetch = create_web_fetch_tool(fetch)

    first = await web_search.execute({"query": "quantum flux", "limit": 5})
    assert "1. Alpha Notes (score 0.900)" in first
    assert "URL: https://a.example/alpha" in first
    assert "Mentions the quantum flux capacitor." in first

    page = await web_fetch.execute({"source": "https://a.example/alpha"})
    assert "Source: https://a.example/alpha" in page
    assert "Title: Alpha Notes" in page
    assert "quantum flux capacitor" in page

    # The first page revealed the keyword for the next search.
    second = await web_search.execute({"query": "quantum flux capacitor"})
    assert "Beta Answer" in second
    assert search.queries == [("quantum flux", 5), ("quantum flux capacitor", 5)]

    answer_page = await web_fetch.execute({"source": "https://b.example/beta"})
    assert "ZEPHYR-9" in answer_page
    assert fetch.sources == [
        "https://a.example/alpha",
        "https://b.example/beta",
    ]


async def test_fetch_pagination_two_pages():
    fetch = StubFetchProvider(
        {
            "https://long.example/doc": Document(
                url="https://long.example/doc",
                content="\n".join(f"line {i}" for i in range(1, 11)),
            )
        }
    )
    web_fetch = create_web_fetch_tool(fetch)

    first = await web_fetch.execute({"source": "https://long.example/doc", "limit": 4})
    assert "line 1" in first and "line 4" in first
    assert "line 5" not in first
    assert (
        'Use web_fetch with source="https://long.example/doc" and offset=5 '
        "to continue." in first
    )
    assert "[Showing lines 1-4 of 10." in first

    second = await web_fetch.execute(
        {"source": "https://long.example/doc", "offset": 5, "limit": 4}
    )
    assert "line 5" in second and "line 8" in second
    assert "offset=9" in second

    last = await web_fetch.execute({"source": "https://long.example/doc", "offset": 9})
    assert "line 9" in last and "line 10" in last
    assert "to continue" not in last


async def test_fetch_byte_limit_notice():
    big_line = "x" * (51 * 1024)
    fetch = StubFetchProvider(
        {
            "https://big.example/doc": Document(
                url="https://big.example/doc",
                content=f"{big_line}\nsecond line",
            )
        }
    )
    web_fetch = create_web_fetch_tool(fetch)
    output = await web_fetch.execute({"source": "https://big.example/doc"})
    assert "exceeding the 51200-byte limit" in output
    assert "offset=" not in output  # never suggest repeating the same page


async def test_fetch_offset_beyond_end_is_clear_error():
    fetch = StubFetchProvider(
        {
            "https://short.example/doc": Document(
                url="https://short.example/doc", content="only line"
            )
        }
    )
    web_fetch = create_web_fetch_tool(fetch)
    with pytest.raises(ValueError, match="beyond end of file"):
        await web_fetch.execute({"source": "https://short.example/doc", "offset": 5})


async def test_empty_search_result_is_normal_text():
    search = StubSearchProvider({})
    web_search = create_web_search_tool(search)
    output = await web_search.execute({"query": "nothing here"})
    assert output == 'No results found for query: "nothing here"'


async def test_empty_document_is_reported():
    fetch = StubFetchProvider(
        {
            "https://empty.example/doc": Document(
                url="https://empty.example/doc", content=""
            )
        }
    )
    web_fetch = create_web_fetch_tool(fetch)
    output = await web_fetch.execute({"source": "https://empty.example/doc"})
    assert "empty" in output


async def test_provider_errors_propagate_for_backfill():
    fetch = StubFetchProvider({})
    web_fetch = create_web_fetch_tool(fetch)
    with pytest.raises(ProviderServerError):
        await web_fetch.execute({"source": "https://missing.example/doc"})

    web_search = create_web_search_tool(StubSearchProvider({}))
    with pytest.raises(ValueError):
        await web_search.execute({"query": ""})
    with pytest.raises(ValueError):
        await web_search.execute({"query": "ok", "limit": 99})


async def test_agent_loop_pairs_tool_results_by_id():
    search = make_search_stub()
    fetch = make_fetch_stub()
    provider = FauxProvider(
        scripts={
            "chat": [
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-search",
                            "name": "web_search",
                            "arguments": {"query": "quantum flux"},
                        }
                    ]
                ),
                FauxChatScript(
                    tool_calls=[
                        {
                            "id": "call-fetch",
                            "name": "web_fetch",
                            "arguments": {"source": "https://a.example/alpha"},
                        }
                    ]
                ),
                FauxChatScript(text="The calibration value is ZEPHYR-9."),
            ]
        },
        sleep=_no_sleep,
    )
    client = AIClient(ModelCatalog.from_dict(CATALOG), providers={"faux": provider})
    result = await agent_loop(
        [UserMessage("What is the calibration value?")],
        stream_fn=client.bind(CHAT),
        tools=[
            create_web_search_tool(search),
            create_web_fetch_tool(fetch),
        ],
        system="Use web_search and web_fetch.",
    )

    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.turns == 3
    assert result.error is None
    kinds = [type(message).__name__ for message in result.new_messages]
    assert kinds == [
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
        "ToolResultMessage",
        "AssistantMessage",
    ]
    request_one, result_one, _, result_two, answer = result.new_messages
    assert isinstance(request_one, AssistantMessage)
    assert isinstance(result_one, ToolResultMessage)
    assert isinstance(result_two, ToolResultMessage)
    assert isinstance(answer, AssistantMessage)
    assert [call.id for call in request_one.tool_calls] == ["call-search"]
    assert result_one.tool_call_id == "call-search"
    assert result_one.tool_name == "web_search"
    assert result_one.is_error is False
    assert result_two.tool_call_id == "call-fetch"
    assert result_two.tool_name == "web_fetch"
    assert "quantum flux capacitor" in result_one.content
    assert "ZEPHYR-9" not in result_one.content  # answer only after fetch
    assert answer.content == "The calibration value is ZEPHYR-9."
    assert search.queries == [("quantum flux", 5)]
    assert fetch.sources == ["https://a.example/alpha"]


async def _no_sleep(_seconds: float) -> None:
    pass


def test_prompt_constants_are_strings():
    from kvagent.tools.research import (
        WEB_FETCH_GUIDELINES,
        WEB_FETCH_PROMPT_SNIPPET,
        WEB_SEARCH_GUIDELINES,
        WEB_SEARCH_PROMPT_SNIPPET,
    )

    for text in (
        WEB_SEARCH_PROMPT_SNIPPET,
        WEB_SEARCH_GUIDELINES,
        WEB_FETCH_PROMPT_SNIPPET,
        WEB_FETCH_GUIDELINES,
    ):
        assert isinstance(text, str) and text.strip()


def test_tool_definition_json_serializable():
    tool: AgentTool = create_web_search_tool(StubSearchProvider({}))
    # The loop deep-copies and serializes definitions; make sure the schema
    # is plain JSON data.
    assert json.loads(json.dumps(tool.definition.parameters)) == (
        tool.definition.parameters
    )

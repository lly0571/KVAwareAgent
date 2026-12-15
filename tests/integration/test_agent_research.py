"""Real local-model and Tavily acceptance for the Research preset.

The test spends real Tavily quota, so it only runs when both
``KVAGENT_RUN_TAVILY_TESTS=1`` and ``TAVILY_API_KEY`` are set. It requires the
local Chat service from ``examples/models.yaml``. Web ranking is not asserted;
the acceptance checks that citations come from pages the run actually fetched.
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path

import pytest

from agent_core.agent import RunEnd, RunStopReason, ToolEnd, ToolStart, agent_loop
from agent_core.ai import (
    AssistantMessage,
    Context,
    ModelRef,
    ToolCall,
    ToolResultMessage,
    UserMessage,
)
from agent_core.ai.utils.serialize import validate_history
from examples.minimal_agent import build_system_prompt
from kvagent.tools.research import create_web_fetch_tool, create_web_search_tool
from kvagent.tools.research.providers.tavily import TavilyProvider

FAST = ModelRef("local-chat", "fast")
REPORT_PATH = (
    Path(__file__).resolve().parents[2]
    / ".local"
    / "acceptance"
    / "phase2-research.json"
)


def _tavily_enabled() -> bool:
    enabled = os.environ.get("KVAGENT_RUN_TAVILY_TESTS", "").lower()
    return enabled in {"1", "true", "yes"} and bool(os.environ.get("TAVILY_API_KEY"))


def _successful_fetch_urls(ends: list[ToolEnd]) -> list[str]:
    return [
        event.call.arguments["source"]
        for event in ends
        if event.call.name == "web_fetch" and not event.result.is_error
    ]


def _cites_source(answer: str, urls: list[str]) -> bool:
    # Require an exact URL, including when one fetched URL prefixes another.
    return any(
        url
        and re.search(
            r"(?<![\w/])" + re.escape(url) + r"(?=[.,;:!?]?(?:\s|$)|[)>\]\'\"])", answer
        )
        for url in urls
    )


def test_research_citation_requires_successful_fetch():
    good = "https://example.org/page"
    bad = good + "/unavailable"
    ends = [
        ToolEnd(
            turn=1,
            call=ToolCall(id=url, name="web_fetch", arguments={"source": url}),
            result=ToolResultMessage(
                tool_call_id=url, tool_name="web_fetch", content="body", is_error=failed
            ),
        )
        for url, failed in [(bad, True), (good, False)]
    ]
    urls = _successful_fetch_urls(ends)
    assert urls == [good]
    assert not _cites_source(f"Source: {bad}", urls)
    assert _cites_source(f"[Source]({good})", urls)


@pytest.mark.integration
async def test_local_model_researches_with_tavily(client, require, tmp_path):
    require("chat")
    if not _tavily_enabled():
        pytest.skip(
            "Tavily acceptance is opt-in: set KVAGENT_RUN_TAVILY_TESTS=1 and "
            "TAVILY_API_KEY to run it"
        )

    provider = TavilyProvider()
    try:
        tools = [create_web_search_tool(provider), create_web_fetch_tool(provider)]
        system = build_system_prompt(tools, preset="research", workspace=tmp_path)
        bound = client.bind(FAST)
        requests: list[Context] = []

        def stream_fn(context: Context, options):
            requests.append(copy.deepcopy(context))
            return bound(context, options)

        events = []
        result = await agent_loop(
            [
                UserMessage(
                    "Which river runs through the capital city of the country "
                    "where the Louvre is located? Use web_search to find leads "
                    "and web_fetch to read the pages you rely on. In the final "
                    "answer, include the exact URL of at least one page you "
                    "fetched."
                )
            ],
            stream_fn=stream_fn,
            tools=tools,
            system=system,
            max_turns=8,
            on_event=events.append,
        )
    finally:
        await provider.aclose()

    starts = [event for event in events if isinstance(event, ToolStart)]
    ends = [event for event in events if isinstance(event, ToolEnd)]
    names = [event.call.name for event in starts]
    assert "web_search" in names, f"the local model did not search; calls={names}"
    assert "web_fetch" in names, f"the local model did not fetch; calls={names}"
    fetched_urls = _successful_fetch_urls(ends)
    assert fetched_urls, "no web_fetch result succeeded"
    assert result.stop_reason is RunStopReason.COMPLETED
    assert result.final_message is not None
    answer = result.final_message.content
    assert _cites_source(answer, fetched_urls), (
        "final answer did not cite a fetched page URL"
    )

    assert len(requests) == result.turns
    final_request = requests[-1]
    validate_history(final_request.messages)
    assert any(
        isinstance(message, AssistantMessage)
        and any(call.name == "web_fetch" for call in message.tool_calls)
        for message in final_request.messages
    )
    assert len([event for event in events if isinstance(event, RunEnd)]) == 1

    record = {
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "question": "river through the capital of the Louvre's country",
        "turns": result.turns,
        "stop_reason": result.stop_reason.value,
        "searched_queries": [
            event.call.arguments.get("query")
            for event in starts
            if event.call.name == "web_search"
        ],
        "fetched_urls": fetched_urls,
        "answer": answer,
    }
    try:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except OSError:
        # Recording is diagnostic only; acceptance does not depend on it.
        pass

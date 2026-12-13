"""End-to-end news retrieval: Embedding -> pgvector -> Rerank -> System One -> Chat.

本模块是 Phase 1 的验收示例，也是唯一接触 PostgreSQL ``news_2025`` 的
代码。AI Layer 本身不依赖任何业务数据库。

流程：

    用户查询 → Qwen3 Embedding（query 指令）→ pgvector 最大内积
    → 按新闻 ID 去重，召回 20 篇 → Jina Rerank 保留 Top 5
    → Elephant System One（choice / bool / score）
    → Qwen Chat 生成带新闻来源引用的回答

数据库以只读事务访问，连接串来自环境变量 ``KVAGENT_NEWS_DSN``。

用法：
    export KVAGENT_NEWS_DSN=postgresql://localhost:5432/news_2025
    uv run --extra news python -m examples.news_search --query "台风带来的降雨影响了哪些地区？"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_core.ai import (
    AIClient,
    BoolAnswer,
    ChoiceAnswer,
    Context,
    DecisionResult,
    ModelRef,
    ScoreAnswer,
    Usage,
    UserMessage,
)
from agent_core.ai.types import AssistantMessage

MODELS_YAML = Path(__file__).resolve().parent / "models.yaml"
DSN_ENV = "KVAGENT_NEWS_DSN"
EMBED_REF = ModelRef("local-embedding", "news-encoder")
RERANK_REF = ModelRef("local-rerank", "news")
DECISION_REF = ModelRef("local-decision", "elephant")
CHAT_REF = ModelRef("local-chat", "writer")

RECALL = 20
"""去重后送往重排的候选新闻数。"""

TOP_K = 5
"""重排后送入决策与生成的新闻数。"""

MAX_EVIDENCE_CHARS = 600
"""每篇证据送入 System One 的正文上限，避免超出其上下文。"""


@dataclass
class Stage:
    """Latency, usage and count of one pipeline stage, for acceptance records.

    Attributes:
        name: 阶段名称。
        latency_ms: 阶段墙钟耗时。
        usage: 模型用量；无模型调用的阶段为 ``None``。
        count: 阶段产出的条目数。
        detail: 其他可读信息，例如服务请求 ID。
    """

    name: str
    latency_ms: float = 0.0
    usage: Usage | None = None
    count: int = 0
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class News:
    """One candidate news article.

    Attributes:
        news_id: ``news_data_all.id``，同时是 ``news_chunk.idn``。
        chunk_id: 命中的 ``news_chunk.idc``。
        title: 新闻标题。
        text: 新闻正文（截断后）。
        chunk_text: 命中的分块文本。
        score: 重排分数；召回阶段尚未重排时为 ``None``。
    """

    news_id: str
    chunk_id: int
    title: str
    text: str
    chunk_text: str
    score: float | None = None

    def brief(self, index: int) -> str:
        """Return the numbered evidence text used for judgement and generation."""
        return f"[{index}] {self.title}\n{self.text}"


@dataclass
class PipelineReport:
    """Report of one complete retrieval run.

    Attributes:
        query: 用户查询。
        stages: 各阶段记录。
        recalled: 去重后的召回候选。
        ranked: 重排后保留的候选。
        decision: System One 对重排证据的判断。
        answer: Chat 生成的回答。
    """

    query: str
    stages: list[Stage] = field(default_factory=list)
    recalled: list[News] = field(default_factory=list)
    ranked: list[News] = field(default_factory=list)
    decision: DecisionResult | None = None
    answer: AssistantMessage | None = None

    def stage(self, name: str) -> Stage | None:
        """Return the stage recorded under ``name``."""
        return next((s for s in self.stages if s.name == name), None)


# ---------------------------------------------------------------------------
# PostgreSQL（只读）
# ---------------------------------------------------------------------------


async def search_chunks(
    dsn: str, vector: Sequence[float], *, limit: int = RECALL * 3
) -> list[dict[str, Any]]:
    """Search ``news_chunk`` for the closest chunks by maximum inner product.

    ``news_chunk.embedding`` 是 ``halfvec(2560)``，向量已归一化，所以
    ``<#>``（负内积）升序取前 N 即为最大内积。查询向量以文本形式传入
    并在 SQL 中显式转换。连接使用只读事务和语句超时。

    Args:
        dsn: PostgreSQL 连接串。
        vector: 查询向量，2560 维。
        limit: 返回的分块数。

    Returns:
        每行包含 ``idc``、``idn``、``text`` 和内积分数，按相似度降序。

    Raises:
        psycopg.Error: 连接或查询失败。
    """
    import psycopg
    from psycopg.rows import dict_row

    literal = "[" + ",".join(f"{x:.6f}" for x in vector) + "]"
    async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=10) as conn:
        await conn.execute("SET default_transaction_read_only = on")
        await conn.execute("SET statement_timeout = '120s'")
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT idc, idn, text, -(embedding <#> %(v)s::halfvec) AS score
                FROM news_chunk
                ORDER BY embedding <#> %(v)s::halfvec
                LIMIT %(limit)s
                """,
                {"v": literal, "limit": limit},
            )
            return list(await cur.fetchall())


async def load_news(dsn: str, news_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """Load titles and bodies of news articles by id.

    Args:
        dsn: PostgreSQL 连接串。
        news_ids: ``news_data_all.id`` 列表。

    Returns:
        按 ID 索引的行，包含 ``title``、``text``、``publish_time`` 和
        ``source``。
    """
    if not news_ids:
        return {}
    import psycopg
    from psycopg.rows import dict_row

    async with await psycopg.AsyncConnection.connect(dsn, connect_timeout=10) as conn:
        await conn.execute("SET default_transaction_read_only = on")
        async with conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                """
                SELECT id, title, text, publish_time, source
                FROM news_data_all
                WHERE id = ANY(%s)
                """,
                ([str(i) for i in news_ids],),
            )
            rows = await cur.fetchall()
            return {str(row["id"]): row for row in rows}


# ---------------------------------------------------------------------------
# 流水线阶段
# ---------------------------------------------------------------------------


def dedupe(
    chunks: Sequence[dict[str, Any]], news: dict[str, dict[str, Any]], recall: int
) -> list[News]:
    """Deduplicate by news id, truncate bodies and keep recall order."""
    seen: set[str] = set()
    result: list[News] = []
    for chunk in chunks:
        news_id = str(chunk["idn"])
        if news_id in seen or news_id not in news:
            continue
        seen.add(news_id)
        row = news[news_id]
        text = (row.get("text") or "").strip()
        result.append(
            News(
                news_id=news_id,
                chunk_id=int(chunk["idc"]),
                title=(row.get("title") or "").strip(),
                text=text[:MAX_EVIDENCE_CHARS],
                chunk_text=(chunk.get("text") or "").strip(),
            )
        )
        if len(result) >= recall:
            break
    return result


async def recall(
    client: AIClient, dsn: str, query: str, report: PipelineReport
) -> list[News]:
    """Embed the query and recall deduplicated candidates from pgvector."""
    started = time.monotonic()
    embedded = await client.embed(EMBED_REF, [query], purpose="query")
    report.stages.append(
        Stage(
            "embed",
            (time.monotonic() - started) * 1000,
            embedded.usage,
            1,
            {"dimensions": embedded.dimensions, "request_id": embedded.request_id},
        )
    )
    started = time.monotonic()
    chunks = await search_chunks(dsn, embedded.embeddings[0])
    ids = list(dict.fromkeys(str(c["idn"]) for c in chunks))
    news = await load_news(dsn, ids)
    candidates = dedupe(chunks, news, RECALL)
    report.stages.append(
        Stage(
            "pgvector",
            (time.monotonic() - started) * 1000,
            None,
            len(candidates),
            {"chunks": len(chunks), "unique_news": len(ids)},
        )
    )
    return candidates


async def rerank(
    client: AIClient, query: str, candidates: list[News], report: PipelineReport
) -> list[News]:
    """Rerank candidates with Jina Rerank and keep the top K."""
    started = time.monotonic()
    documents = [c.chunk_text for c in candidates]
    ranking = await client.rerank(RERANK_REF, query, documents, top_k=TOP_K)
    ranked: list[News] = []
    for item in ranking.results:
        news = candidates[item.index]
        ranked.append(
            News(
                news.news_id,
                news.chunk_id,
                news.title,
                news.text,
                news.chunk_text,
                item.score,
            )
        )
    report.stages.append(
        Stage(
            "rerank",
            (time.monotonic() - started) * 1000,
            ranking.usage,
            len(ranked),
            {"request_id": ranking.request_id},
        )
    )
    return ranked


RELATION_OPTIONS = {
    "support": "证据直接回答了查询",
    "partial": "证据与查询相关但只能部分回答",
    "irrelevant": "证据与查询无关",
}
RELEVANCE_LEVELS = ["无关", "略有相关", "基本相关", "高度相关"]


def evidence_state(query: str, ranked: Sequence[News]) -> dict[str, Any]:
    """Build the JSON state sent to System One."""
    return {
        "query": query,
        "evidence": [
            {"id": i + 1, "title": n.title, "text": n.text}
            for i, n in enumerate(ranked)
        ],
    }


def decision_questions() -> dict[str, Any]:
    """Ask relation, sufficiency and relevance about the same evidence."""
    from agent_core.ai import BoolQuestion, ChoiceQuestion, ScoreQuestion

    return {
        "relation": ChoiceQuestion(
            instructions="判断证据整体与查询的关系。",
            criteria=RELATION_OPTIONS,
        ),
        "sufficient": BoolQuestion(
            instructions="判断证据是否足以回答查询。",
            criteria={"true": "证据充分，可以直接作答", "false": "证据不足或相互矛盾"},
        ),
        "relevance": ScoreQuestion(
            instructions="评估证据与查询的相关程度。",
            criteria=RELEVANCE_LEVELS,
        ),
    }


async def judge(
    client: AIClient, query: str, ranked: Sequence[News], report: PipelineReport
) -> DecisionResult:
    """Ask choice, bool and score questions about ranked evidence in one call."""
    started = time.monotonic()
    result = await client.decide(
        DECISION_REF, evidence_state(query, ranked), decision_questions()
    )
    report.stages.append(
        Stage(
            "decision",
            (time.monotonic() - started) * 1000,
            result.usage,
            len(result.answers),
            {"request_id": result.request_id},
        )
    )
    return result


def describe_decision(decision: DecisionResult) -> str:
    """Render the structured decision as text for the generating model."""
    parts: list[str] = []
    for qid, answer in decision.answers.items():
        if isinstance(answer, ChoiceAnswer):
            parts.append(f"{qid}: {answer.choice} (confidence {answer.confidence:.2f})")
        elif isinstance(answer, BoolAnswer):
            parts.append(f"{qid}: P(true)={answer.probability:.2f}")
        elif isinstance(answer, ScoreAnswer):
            parts.append(
                f"{qid}: {answer.legend.get(answer.argmax, '?')} (score {answer.score:.2f})"
            )
        else:  # pragma: no cover - future answer types
            parts.append(f"{qid}: {answer!r}")
    return "\n".join(parts)


SYSTEM_PROMPT = """你是一名严谨的新闻检索助手。请只依据下面给出的新闻证据回答用户问题。

要求：
1. 回答中的每个事实都要用 [编号] 标注来源，编号对应证据列表。
2. 如果证据不足以回答，明确说明哪些方面缺少信息，不要编造。
3. 用中文作答，先给出一句话结论，再分点展开。"""


def build_context(
    query: str, ranked: Sequence[News], decision: DecisionResult
) -> Context:
    """Build the chat context: system prompt, numbered evidence, decision summary."""
    evidence = "\n\n".join(news.brief(i + 1) for i, news in enumerate(ranked))
    user = (
        f"用户问题：{query}\n\n"
        f"证据列表：\n{evidence}\n\n"
        f"证据判定结果：\n{describe_decision(decision)}\n\n"
        "请根据以上证据回答，并用 [编号] 标注引用。"
    )
    return Context(system=SYSTEM_PROMPT, messages=[UserMessage(content=user)])


async def answer(
    client: AIClient,
    query: str,
    ranked: Sequence[News],
    decision: DecisionResult,
    report: PipelineReport,
) -> AssistantMessage:
    """Generate a cited answer from the evidence and the decision."""
    started = time.monotonic()
    message = await client.complete(CHAT_REF, build_context(query, ranked, decision))
    report.stages.append(
        Stage(
            "chat",
            (time.monotonic() - started) * 1000,
            message.usage,
            1,
            {"response_id": message.response_id},
        )
    )
    return message


async def run_pipeline(client: AIClient, dsn: str, query: str) -> PipelineReport:
    """Run the whole retrieval chain and return a per-stage report.

    Args:
        client: 已加载 ``models.yaml`` 的客户端。
        dsn: 只读 PostgreSQL 连接串。
        query: 中文新闻查询。

    Returns:
        包含各阶段耗时、用量、候选与最终回答的报告。
    """
    report = PipelineReport(query=query)
    report.recalled = await recall(client, dsn, query, report)
    report.ranked = await rerank(client, query, report.recalled, report)
    report.decision = await judge(client, query, report.ranked, report)
    report.answer = await answer(client, query, report.ranked, report.decision, report)
    return report


def citations(text: str) -> list[int]:
    """Extract the ``[n]`` citation numbers used in the answer."""
    import re

    return sorted({int(m) for m in re.findall(r"\[(\d+)\]", text)})


def print_report(report: PipelineReport) -> None:
    """Print the report to standard output in a readable form."""
    print("=" * 72)
    print(f"查询：{report.query}")
    for stage in report.stages:
        usage = ""
        if stage.usage is not None:
            u = stage.usage
            usage = (
                f" | tokens in={u.input_tokens} out={u.output_tokens} "
                f"reasoning={u.reasoning_tokens} cache_read={u.cache_read_tokens}"
            )
        print(
            f"  {stage.name:<9} {stage.latency_ms:8.1f} ms  count={stage.count:<3}{usage}"
        )
    print("-" * 72)
    for i, news in enumerate(report.ranked, 1):
        print(f"  [{i}] {news.title}  (rerank={news.score:.3f}, id={news.news_id})")
    print("-" * 72)
    if report.decision is not None:
        print(describe_decision(report.decision))
        print(
            f"  diagnostics: {json.dumps(report.decision.diagnostics, ensure_ascii=False)}"
        )
    print("-" * 72)
    if report.answer is not None:
        print(report.answer.content)
        print(f"  citations: {citations(report.answer.content)}")
    print("=" * 72)


async def main_async(queries: Sequence[str]) -> None:
    """Run several queries in sequence and print their reports."""
    dsn = os.environ.get(DSN_ENV)
    if not dsn:
        raise SystemExit(
            f"请设置环境变量 {DSN_ENV}，例如 postgresql://localhost:5432/news_2025"
        )
    async with AIClient.from_yaml(MODELS_YAML) as client:
        for query in queries:
            report = await run_pipeline(client, dsn, query)
            print_report(report)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="新闻库端到端检索示例")
    parser.add_argument("--query", action="append", help="查询文本，可重复传入")
    args = parser.parse_args()
    queries = args.query or ["台风带来的降雨影响了哪些地区？"]
    asyncio.run(main_async(queries))


if __name__ == "__main__":
    main()

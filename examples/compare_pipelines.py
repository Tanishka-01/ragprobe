"""
RAGProbe — compare two pipelines
==================================
Runs RAGProbe against a "grounded" pipeline (cites sources, abstains when
unsure) and a "hallucinating" pipeline (ignores context, answers freely).
Saves JSON + HTML for each, then prints a side-by-side comparison table.

Usage
-----
python examples/compare_pipelines.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
from langchain_openai import ChatOpenAI  # type: ignore

from ragprobe import RAGPipeline
from ragprobe.corpus import WikipediaCorpus
from ragprobe.orchestrator import Stressor
from ragprobe.report import save_report
from ragprobe.schemas import Chunk, StressReport

# Re-use the indexing pipeline from basic_usage
from examples.basic_usage import ChromaRAGPipeline  # type: ignore


# ---------------------------------------------------------------------------
# Variant pipelines
# ---------------------------------------------------------------------------

class GroundedPipeline(RAGPipeline):
    """High-faithfulness pipeline: cites sources and abstains gracefully."""

    name = "grounded"

    def __init__(self, base: ChromaRAGPipeline) -> None:
        self._base = base
        self._llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        return await self._base.retrieve(query, k)

    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        context = "\n\n".join(f"[Source {i+1}]: {c.text}" for i, c in enumerate(chunks))
        msgs = [
            SystemMessage(
                content=(
                    "Answer ONLY from the provided sources. "
                    "Cite the source number (e.g. [Source 1]) for every claim. "
                    "If the information is not in the sources, respond with: "
                    "'I don't know — this information is not available in my sources.'"
                )
            ),
            HumanMessage(content=f"Sources:\n{context}\n\nQuestion: {query}"),
        ]
        resp = await self._llm.ainvoke(msgs)
        return resp.content


class HallucinatingPipeline(RAGPipeline):
    """Low-faithfulness pipeline: ignores context, answers from parametric memory."""

    name = "hallucinating"

    def __init__(self, base: ChromaRAGPipeline) -> None:
        self._base = base
        self._llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.9)

    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        return await self._base.retrieve(query, k)

    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        resp = await self._llm.ainvoke(
            [HumanMessage(content=f"Answer this question confidently: {query}")]
        )
        return resp.content


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    print("Loading corpus (30 articles)…")
    corpus = WikipediaCorpus(max_articles=30, chunk_size=512)
    chunks = corpus.load()
    print(f"  → {len(chunks)} chunks")

    base = ChromaRAGPipeline()
    base.index(chunks)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    pipelines: list[RAGPipeline] = [
        GroundedPipeline(base),
        HallucinatingPipeline(base),
    ]

    reports: list[StressReport] = []
    for pipe in pipelines:
        print(f"\nStress-testing '{pipe.name}'…")
        stressor = Stressor(pipeline=pipe, llm=llm, corpus=chunks, questions_per_mode=3)
        rpt = await stressor.run()
        reports.append(rpt)

        json_path = Path(f"{pipe.name}_report.json")
        json_path.write_text(rpt.model_dump_json(indent=2), encoding="utf-8")
        save_report(rpt, f"{pipe.name}_report.html")
        print(f"  Saved {pipe.name}_report.html and {json_path.name}")

    # Tabular comparison
    print("\n" + "=" * 60)
    print(f"{'Metric':<22}", end="")
    for rpt in reports:
        print(f"  {rpt.pipeline_name:>16}", end="")
    print()
    print("-" * 60)

    metric_attrs = [
        ("Faithfulness",    "avg_faithfulness"),
        ("Ctx precision",   "avg_context_precision"),
        ("Recall@5",        "avg_recall_at5"),
        ("Hallucination",   "hallucination_rate"),
        ("Consistency",     "avg_consistency"),
        ("Latency (ms)",    "avg_latency_ms"),
    ]
    for label, attr in metric_attrs:
        print(f"  {label:<20}", end="")
        for rpt in reports:
            val = getattr(rpt.stats, attr, 0.0) if rpt.stats else 0.0
            print(f"  {val:>16.3f}", end="")
        print()

    print(f"\nRun `ragprobe compare {reports[0].pipeline_name}_report.json "
          f"{reports[1].pipeline_name}_report.json` for a rich table.")


if __name__ == "__main__":
    asyncio.run(main())

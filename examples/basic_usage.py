"""
RAGProbe — basic usage example
================================
Wraps a ChromaDB + sentence-transformers + OpenAI pipeline and runs a
full stress-test, then saves an HTML report.

Prerequisites
-------------
pip install ragprobe chromadb langchain-openai sentence-transformers
export OPENAI_API_KEY=sk-...
"""
from __future__ import annotations

import asyncio

import chromadb  # type: ignore
from langchain_core.messages import HumanMessage, SystemMessage  # type: ignore
from langchain_openai import ChatOpenAI  # type: ignore
from sentence_transformers import SentenceTransformer  # type: ignore

from ragprobe import RAGPipeline
from ragprobe.corpus import WikipediaCorpus
from ragprobe.orchestrator import Stressor
from ragprobe.report import save_report
from ragprobe.schemas import Chunk


# ---------------------------------------------------------------------------
# Concrete pipeline
# ---------------------------------------------------------------------------

class ChromaRAGPipeline(RAGPipeline):
    """Minimal ChromaDB-backed RAG pipeline."""

    name = "chroma-rag"

    def __init__(self) -> None:
        self._client = chromadb.Client()
        self._col = self._client.get_or_create_collection("ragprobe-demo")
        self._embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self._llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def index(self, chunks: list[Chunk]) -> None:
        """Embed and store chunks — call once before running the stress-test."""
        texts = [c.text for c in chunks]
        embeddings = self._embedder.encode(texts, normalize_embeddings=True).tolist()
        self._col.add(
            ids=[c.id for c in chunks],
            documents=texts,
            embeddings=embeddings,
            metadatas=[{"source": c.source} for c in chunks],
        )

    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        emb = self._embedder.encode([query], normalize_embeddings=True).tolist()
        res = self._col.query(query_embeddings=emb, n_results=k)
        return [
            Chunk(id=doc_id, text=doc, score=1.0 - dist)
            for doc_id, doc, dist in zip(
                res["ids"][0], res["documents"][0], res["distances"][0]
            )
        ]

    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        context = "\n\n".join(f"[{i+1}] {c.text}" for i, c in enumerate(chunks))
        messages = [
            SystemMessage(
                content=(
                    "Answer the question using ONLY the provided context. "
                    "If the answer is not in the context, say exactly: "
                    "'I don't know — this information is not in my sources.'"
                )
            ),
            HumanMessage(content=f"Context:\n{context}\n\nQuestion: {query}"),
        ]
        resp = await self._llm.ainvoke(messages)
        return resp.content


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main() -> None:
    print("Loading Wikipedia corpus (50 articles)…")
    corpus = WikipediaCorpus(max_articles=50, chunk_size=512)
    chunks = corpus.load()
    print(f"  → {len(chunks)} chunks")

    pipeline = ChromaRAGPipeline()
    pipeline.index(chunks)

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    stressor = Stressor(
        pipeline=pipeline,
        llm=llm,
        corpus=chunks,
        questions_per_mode=3,   # 3 × 5 modes = 15 questions total
    )

    print("\nRunning stress-test…")
    report = await stressor.run()

    save_report(report, "ragprobe_report.html")
    print("\nReport → ragprobe_report.html")

    if report.stats:
        s = report.stats
        print(f"\nResults for '{s.pipeline_name}':")
        print(f"  Faithfulness     {s.avg_faithfulness:.3f}")
        print(f"  Ctx precision    {s.avg_context_precision:.3f}")
        print(f"  Recall@5         {s.avg_recall_at5:.3f}")
        print(f"  Hallucination    {s.hallucination_rate:.3f}")
        print(f"  Consistency      {s.avg_consistency:.3f}")
        print(f"  Avg latency      {s.avg_latency_ms:.1f} ms")
        print("\nPer-mode breakdown:")
        for mode, sc in s.failure_mode_breakdown.items():
            print(f"  {mode:12s}  faith={sc['faithfulness']:.2f}  "
                  f"recall={sc['recall_at5']:.2f}  "
                  f"cons={sc['consistency']:.2f}")


if __name__ == "__main__":
    asyncio.run(main())

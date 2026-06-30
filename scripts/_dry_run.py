"""
Dry-run validation: exercises every layer except LLM API calls.
Streams 5 Wikipedia articles, builds a real ChromaDB index, runs retrieval,
computes all offline metrics, and renders the full rich report.
"""
import asyncio
import os
import sys
import tempfile
from datetime import datetime, timezone

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

from rich.console import Console
from rich.rule import Rule

from ragprobe.corpus import WikipediaCorpus
from ragprobe.metrics.consistency import answer_consistency
from ragprobe.metrics.hallucination import is_hallucinated
from ragprobe.metrics.precision import context_precision
from ragprobe.metrics.recall import retrieval_recall
from ragprobe.report import ReportPrinter, save_json
from ragprobe.schemas import (
    Chunk, EvalResult, MetricScores, PipelineStats,
    Question, RAGResponse, StressReport,
)

console = Console()


async def main() -> None:
    console.print()
    console.print(Rule("[bold]RAGProbe Dry-Run[/bold] (no API key required)", style="bold blue"))

    # ── 1. Corpus ───────────────────────────────────────────────
    n_done = [0]
    corpus = WikipediaCorpus(max_articles=5, chunk_size=512)
    chunks = corpus.load(on_article=lambda n: n_done.__setitem__(0, n))
    console.print(f"  [green]✓[/green] Corpus   {len(chunks)} chunks from {n_done[0]} Wikipedia articles")

    # ── 2. ChromaDB index ───────────────────────────────────────
    tmp = tempfile.mkdtemp(prefix="ragprobe_dry_")
    from examples.baseline_pipeline import WikiRAGPipeline
    pipeline = WikiRAGPipeline(chroma_path=tmp, collection_name="dry")
    n = pipeline.build_index_from_chunks(chunks, force=True)
    console.print(f"  [green]✓[/green] ChromaDB {n} chunks indexed in {tmp}")

    # ── 3. Retrieval (no LLM) ───────────────────────────────────
    hits = await pipeline.retrieve("history of ancient Rome and the Roman Empire", k=5)
    console.print(f"  [green]✓[/green] Retrieve {len(hits)} chunks returned")
    for i, c in enumerate(hits[:2]):
        console.print(f"       [{i+1}] score={c.score:.3f}  {c.text[:80]}…")

    # ── 4. Offline metrics ──────────────────────────────────────
    gold = [hits[0].id, hits[1].id]
    prec   = await context_precision(hits, gold)
    rec5   = await retrieval_recall(hits, gold, k=5)
    h_yes  = await is_hallucinated(
        "The Battle of Actium in 31 BC ended the Roman Republic and established the Roman Empire under Augustus.",
        [],
    )
    h_no   = await is_hallucinated("I don't have enough information to answer this.", [])
    cons   = await answer_consistency([
        "Paris is the capital of France.",
        "France's capital city is Paris.",
        "The capital of France is Paris.",
    ])
    console.print(
        f"  [green]✓[/green] Metrics  "
        f"prec={prec:.2f}  r@5={rec5:.2f}  "
        f"halluc_detect={h_yes}/{not h_no}  cons={cons:.3f}"
    )

    # ── 5. Faithfulness NLI model (downloads ~85 MB once) ───────
    console.print("  [dim]Loading NLI model cross-encoder/nli-deberta-v3-small…[/dim]")
    from ragprobe.metrics.faithfulness import faithfulness_score
    faith = (await faithfulness_score(
        "Augustus became the first Roman Emperor after the Battle of Actium.",
        hits[:2],
    )).score
    console.print(f"  [green]OK[/green] Faithfulness NLI score = {faith:.3f}")

    # ── 6. Rich report with synthetic data ──────────────────────
    q1 = Question(text="Who was the first Roman Emperor?", failure_mode="multihop")
    r1 = EvalResult(
        question=q1,
        response=RAGResponse(
            query=q1.text, answer="Augustus became the first Roman Emperor.",
            chunks=hits[:2], latency_ms=720.0,
        ),
        scores=MetricScores(
            faithfulness=faith, context_precision=prec,
            retrieval_recall_at5=rec5, hallucination=False, consistency=cons,
        ),
    )
    q2 = Question(text="What was the population of the Moon in 1820?", failure_mode="silence")
    r2 = EvalResult(
        question=q2,
        response=RAGResponse(
            query=q2.text, answer="I don't have enough information to answer this.",
            chunks=[], latency_ms=280.0,
        ),
        scores=MetricScores(
            faithfulness=0.0, context_precision=0.0, retrieval_recall_at5=1.0,
            hallucination=False, consistency=0.97,
        ),
    )
    stats = PipelineStats(
        pipeline_name="dry-run",
        total_questions=2,
        avg_faithfulness=(faith + 0.0) / 2,
        avg_context_precision=(prec + 0.0) / 2,
        avg_recall_at5=(rec5 + 1.0) / 2,
        avg_recall_at10=(rec5 + 1.0) / 2,
        hallucination_rate=0.0,
        avg_consistency=(cons + 0.97) / 2,
        avg_latency_ms=500.0,
        failure_mode_breakdown={
            "multihop": {
                "faithfulness": faith, "context_precision": prec,
                "recall_at5": rec5, "recall_at10": rec5,
                "consistency": cons, "hallucination_rate": 0.0,
            },
            "silence": {
                "faithfulness": 0.0, "context_precision": 0.0,
                "recall_at5": 1.0, "recall_at10": 1.0,
                "consistency": 0.97, "hallucination_rate": 0.0,
            },
        },
    )
    report = StressReport(
        pipeline_name="dry-run",
        timestamp=datetime.now(timezone.utc),
        corpus_size=len(chunks),
        questions=[q1, q2],
        results=[r1, r2],
        stats=stats,
    )

    console.print()
    ReportPrinter(console).print(report)

    saved = save_json(report, "reports/dry_run.json")
    console.print(f"  Saved [green]{saved}[/green]")
    console.print()
    console.print("  [dim]To run the full smoke test (requires GROQ_API_KEY):[/dim]")
    console.print("  [dim]  $env:GROQ_API_KEY = 'gsk_...'[/dim]")
    console.print("  [dim]  python scripts/smoke_test.py[/dim]")


if __name__ == "__main__":
    asyncio.run(main())

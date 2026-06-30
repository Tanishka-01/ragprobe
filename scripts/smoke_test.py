#!/usr/bin/env python
"""
scripts/smoke_test.py
======================
End-to-end smoke test for RAGProbe.  Designed to complete in < 5 minutes.

What it does:
  1. Streams 100 Wikipedia articles (no large download required)
  2. Embeds and indexes them in a temporary ChromaDB
  3. Generates 2 adversarial questions per failure mode (10 total) via Groq
  4. Runs WikiRAGPipeline on all 10 questions (3 runs each -> 30 LLM calls)
  5. Computes all 5 metrics (faithfulness, precision, recall, hallucination, consistency)
  6. Prints a rich terminal report
  7. Saves the full report to reports/smoke_test.json

Environment variables:
  GROQ_API_KEY      -- required
  GROQ_MODEL        -- Groq model name (default: llama-3.3-70b-versatile)
  RAGPROBE_QPM      -- questions per failure mode (default: 2)
  RAGPROBE_ARTICLES -- Wikipedia articles to stream (default: 100)

Usage:
  python scripts/smoke_test.py
  python scripts/smoke_test.py --model llama-3.1-8b-instant
  $env:RAGPROBE_QPM=1; python scripts/smoke_test.py   # fastest possible run
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
from pathlib import Path

# Make 'ragprobe' and 'examples' importable when run as a standalone script
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.rule import Rule

from ragprobe.corpus import WikipediaCorpus
from ragprobe.llm import default_model, get_token_usage
from ragprobe.orchestrator import Stressor
from ragprobe.report import ReportPrinter, save_json

# ---------------------------------------------------------------------------
# Config (overridable via env vars or CLI args)
# ---------------------------------------------------------------------------
_QPM = int(os.environ.get("RAGPROBE_QPM", "2"))          # questions per mode
_ARTICLES = int(os.environ.get("RAGPROBE_ARTICLES", "100"))
_OUTPUT = Path("reports/smoke_test.json")

console = Console()


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="RAGProbe end-to-end smoke test",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--model", "-m",
        default=None,
        help="Groq model override (default: GROQ_MODEL env var or llama-3.3-70b-versatile)",
    )
    p.add_argument(
        "--questions", "-q",
        type=int,
        default=None,
        help=f"Questions per failure mode (default: RAGPROBE_QPM env var = {_QPM})",
    )
    p.add_argument(
        "--articles", "-a",
        type=int,
        default=None,
        help=f"Max Wikipedia articles (default: RAGPROBE_ARTICLES env var = {_ARTICLES})",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def main(model: str | None = None, qpm: int = _QPM, articles: int = _ARTICLES) -> None:
    # Check for API key before doing any expensive work
    if not os.environ.get("GROQ_API_KEY"):
        console.print("[red]ERROR:[/red] GROQ_API_KEY environment variable is not set.")
        console.print("  Get a free key at https://console.groq.com")
        console.print("  Then run: [cyan]$env:GROQ_API_KEY = 'gsk_...'[/cyan]")
        sys.exit(1)

    active_model = model or default_model()

    console.print()
    console.print(Rule("[bold]RAGProbe Smoke Test[/bold]", style="bold blue"))
    console.print(
        f"  Model:  [cyan]{active_model}[/cyan]   "
        f"Questions/mode: [cyan]{qpm}[/cyan]   "
        f"Articles: [cyan]{articles}[/cyan]"
    )
    console.print()

    # ------------------------------------------------------------------
    # Step 1 -- Stream Wikipedia articles with a per-article progress bar
    # ------------------------------------------------------------------
    corpus_chunks: list = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]Step 1/4[/bold blue]  Loading Wikipedia corpus"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as prog:
        task = prog.add_task("articles", total=articles)

        corpus = WikipediaCorpus(max_articles=articles, chunk_size=512)
        corpus_chunks = corpus.load(
            on_article=lambda n: prog.update(task, completed=n)
        )

    console.print(
        f"  [green]OK[/green] Corpus: [bold]{len(corpus_chunks):,} chunks[/bold] "
        f"from {articles} Wikipedia articles"
    )

    # ------------------------------------------------------------------
    # Step 2 -- Embed and index in a temp ChromaDB directory
    # ------------------------------------------------------------------
    tmp_dir = tempfile.mkdtemp(prefix="ragprobe_smoke_")

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]Step 2/4[/bold blue]  Building ChromaDB index"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as prog:
        task = prog.add_task("chunks", total=len(corpus_chunks))

        from examples.baseline_pipeline import WikiRAGPipeline  # type: ignore
        pipeline = WikiRAGPipeline(chroma_path=tmp_dir, collection_name="smoke", verbose=True)
        if model is not None and hasattr(pipeline, "llm_model"):
            pipeline.llm_model = model
        indexed = pipeline.build_index_from_chunks(
            corpus_chunks,
            force=True,
            progress_callback=lambda n: prog.update(task, advance=n),
        )

    console.print(
        f"  [green]OK[/green] Indexed: [bold]{indexed:,} chunks[/bold] "
        f"(ChromaDB at {tmp_dir})"
    )

    # ------------------------------------------------------------------
    # Step 3 -- Generate adversarial questions (5 modes x QPM)
    # ------------------------------------------------------------------
    stressor = Stressor(
        pipeline=pipeline,
        corpus=corpus_chunks,
        questions_per_mode=qpm,
        model=model,
    )
    total_q = qpm * 5
    total_calls = total_q * 3  # 3 runs per question for consistency

    console.print(
        f"\n  [bold blue]Step 3/4[/bold blue]  Generating [bold]{total_q}[/bold] "
        f"adversarial questions (5 failure modes x {qpm}) via Groq..."
    )
    console.print(
        f"  [bold blue]Step 4/4[/bold blue]  Evaluating pipeline "
        f"([bold]{total_calls}[/bold] LLM calls + NLI scoring)...\n"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}[/bold blue]"),
        TimeElapsedColumn(),
        console=console,
    ) as prog:
        running = prog.add_task("Running stress test...", total=None)
        report = await stressor.run()
        prog.update(
            running,
            description="[green]Stress test complete[/green]",
            total=1,
            completed=1,
        )

    console.print(
        f"  [green]OK[/green] Evaluated [bold]{len(report.results)}[/bold] questions"
    )

    # ------------------------------------------------------------------
    # Step 5 -- Save JSON + print rich report
    # ------------------------------------------------------------------
    saved = save_json(report, _OUTPUT)
    console.print(f"  [green]OK[/green] Report saved to [bold]{saved}[/bold]\n")

    ReportPrinter(console).print(report)

    # Token usage summary — helps gauge daily quota consumption
    usage = get_token_usage()
    console.print(
        f"  Tokens  prompt=[cyan]{usage['prompt_tokens']:,}[/cyan]  "
        f"completion=[cyan]{usage['completion_tokens']:,}[/cyan]  "
        f"total=[bold cyan]{usage['total_tokens']:,}[/bold cyan]\n"
    )

    console.print(
        f"[dim]  Tip: view later with  ragprobe show {saved}[/dim]\n"
    )


if __name__ == "__main__":
    _args = _parse_args()
    asyncio.run(main(
        model=_args.model,
        qpm=_args.questions if _args.questions is not None else _QPM,
        articles=_args.articles if _args.articles is not None else _ARTICLES,
    ))

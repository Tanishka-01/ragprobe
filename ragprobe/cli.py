from __future__ import annotations

import asyncio
import importlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer  # type: ignore
from rich import box
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="ragprobe",
    help="Adversarial eval framework that stress-tests any RAG pipeline.",
    no_args_is_help=True,
)
console = Console()


# ---------------------------------------------------------------------------
# ragprobe run
# ---------------------------------------------------------------------------

@app.command()
def run(
    pipeline: str = typer.Argument(
        ..., help="'module.path:ClassName' (or 'module/path:ClassName') of your RAGPipeline subclass"
    ),
    questions: int = typer.Option(
        10, "--questions", "-q",
        help="Total questions across all 5 failure modes (e.g. 40 → 8 per mode)",
    ),
    corpus: Optional[Path] = typer.Option(
        None, "--corpus", "-c",
        help="JSONL corpus file (one Chunk per line). If omitted, streams from Wikipedia.",
    ),
    collection: Optional[str] = typer.Option(
        None, "--collection",
        help="ChromaDB collection name (default: derived from corpus filename or 'wiki')",
    ),
    articles: int = typer.Option(
        100, "--articles", "-a",
        help="Max Wikipedia articles when streaming (ignored when --corpus is given)",
    ),
    model: Optional[str] = typer.Option(
        None, "--model", "-m",
        help="Groq model override (default: GROQ_MODEL env var or llama-3.3-70b-versatile)",
    ),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o",
        help="JSON output path (default: reports/run_TIMESTAMP.json)",
    ),
    max_concurrent: int = typer.Option(
        3, "--max-concurrent",
        help="Max questions evaluated concurrently (controls Groq request rate)",
    ),
    faithfulness_method: str = typer.Option(
        "llm_judge", "--faithfulness-method",
        help="Faithfulness scorer: 'llm_judge' (default, LLM-as-judge via Groq) or 'nli' (legacy NLI cross-encoder)",
    ),
) -> None:
    """Run a full adversarial stress-test and print a rich report."""
    asyncio.run(_run_async(
        pipeline, questions, corpus, collection, articles,
        model, output, max_concurrent, faithfulness_method,
    ))


async def _run_async(
    pipeline_path: str,
    total_questions: int,
    corpus_path: Optional[Path],
    collection_name: Optional[str],
    max_articles: int,
    model: Optional[str],
    json_out: Optional[Path],
    max_concurrent: int,
    faithfulness_method: str = "llm_judge",
) -> None:
    from .llm import default_model
    from .orchestrator import Stressor
    from .report import ReportPrinter, _mean, composite_score, save_json
    from .schemas import Chunk

    questions_per_mode = max(1, total_questions // 5)

    pipe = _load_pipeline(pipeline_path)
    active_model = model or default_model()

    # Propagate --model to the pipeline's generate() calls (not just generators)
    if model is not None and hasattr(pipe, "llm_model"):
        pipe.llm_model = model

    console.print(f"\n[bold]RAGProbe[/bold] — stress-testing [cyan]{pipe.name}[/cyan]")
    console.print(f"  Model          [cyan]{active_model}[/cyan]")
    console.print(f"  Questions      {total_questions} total ({questions_per_mode} per mode)")
    console.print(f"  Max concurrent {max_concurrent}\n")

    # ------------------------------------------------------------------
    # Load corpus
    # ------------------------------------------------------------------
    if corpus_path is not None:
        if not corpus_path.exists():
            console.print(f"[red]Corpus file not found:[/red] {corpus_path}")
            raise typer.Exit(1)

        # Derive collection name from filename if not given
        cname = collection_name or corpus_path.stem  # e.g. wiki_1500
        # Override pipeline's collection so it doesn't collide with the default
        pipe.collection_name = cname
        pipe._collection = None  # force lazy re-init with the new name

        console.print(f"  Corpus file    [bold]{corpus_path}[/bold]")
        console.print(f"  Collection     [bold]{cname}[/bold]")

        with console.status("[dim]Loading chunks from JSONL…[/dim]"):
            chunks: list[Chunk] = []
            with corpus_path.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        chunks.append(Chunk(**json.loads(line)))

        console.print(f"  [green]OK[/green] Loaded [bold]{len(chunks):,} chunks[/bold] from JSONL\n")

        # Build index (skip if already populated)
        col = pipe._get_collection()
        already_indexed = col.count()
        if already_indexed > 0:
            console.print(
                f"  [dim]ChromaDB '{cname}' already has {already_indexed:,} chunks — "
                "skipping index build (use force=True to rebuild).[/dim]\n"
            )
        else:
            from rich.progress import (
                BarColumn, MofNCompleteColumn, Progress,
                SpinnerColumn, TextColumn, TimeElapsedColumn,
            )
            with Progress(
                SpinnerColumn(),
                TextColumn("[bold blue]Building ChromaDB index"),
                BarColumn(),
                MofNCompleteColumn(),
                TextColumn("chunks"),
                TimeElapsedColumn(),
                console=console,
                transient=True,
            ) as prog:
                task = prog.add_task("chunks", total=len(chunks))
                pipe.build_index_from_chunks(
                    chunks,
                    force=True,
                    progress_callback=lambda n: prog.update(task, advance=n),
                )
            console.print(
                f"  [green]OK[/green] Indexed [bold]{len(chunks):,} chunks[/bold] "
                f"into ChromaDB collection '{cname}'\n"
            )

    else:
        from .corpus import WikipediaCorpus
        with console.status(f"[dim]Streaming {max_articles} Wikipedia articles…[/dim]"):
            wiki = WikipediaCorpus(max_articles=max_articles)
            chunks = wiki.load()
        console.print(
            f"  [green]OK[/green] Corpus: [bold]{len(chunks):,} chunks[/bold] "
            f"from {max_articles} Wikipedia articles\n"
        )

    # ------------------------------------------------------------------
    # ETA estimate: rate-limit is the binding constraint at 25 req/min.
    # Each question costs 1 generation call + 3 evaluation runs = 4 LLM calls.
    # ------------------------------------------------------------------
    from .llm import RATE_LIMIT_RPM
    total_llm_calls = total_questions * 4  # 1 gen + 3 eval runs per question
    rate_secs = (total_llm_calls / RATE_LIMIT_RPM) * 60
    est_min = math.ceil(rate_secs * 1.25 / 60)  # 25 % overhead for NLI + retrieval
    console.print(
        f"  [dim]Estimated runtime: ~{est_min} min "
        f"({total_llm_calls} LLM calls @ {RATE_LIMIT_RPM} req/min cap)[/dim]\n"
    )

    # ------------------------------------------------------------------
    # Run stressor
    # ------------------------------------------------------------------
    console.print(f"  Faithfulness   [cyan]{faithfulness_method}[/cyan]\n")
    stressor = Stressor(
        pipeline=pipe,
        corpus=chunks,
        questions_per_mode=questions_per_mode,
        model=model,
        max_concurrent=max_concurrent,
        faithfulness_method=faithfulness_method,
    )
    total_calls = total_questions * 3
    with console.status(
        f"[dim]Running {total_questions} questions × 3 runs across 5 failure modes "
        f"({total_calls} LLM calls)…[/dim]"
    ):
        report = await stressor.run()

    # ------------------------------------------------------------------
    # Save JSON
    # ------------------------------------------------------------------
    if json_out is None:
        json_out = Path(f"reports/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    saved = save_json(report, json_out)
    console.print(f"  JSON    [green]{saved}[/green]\n")

    ReportPrinter(console).print(report)

    # Token usage summary (helps estimate daily quota consumption)
    from .llm import get_token_usage
    usage = get_token_usage()
    console.print(
        f"  Tokens  prompt=[cyan]{usage['prompt_tokens']:,}[/cyan]  "
        f"completion=[cyan]{usage['completion_tokens']:,}[/cyan]  "
        f"total=[bold cyan]{usage['total_tokens']:,}[/bold cyan]\n"
    )

    # ------------------------------------------------------------------
    # Auto-compare with smoke test if it exists
    # ------------------------------------------------------------------
    smoke_path = Path("reports/smoke_test.json")
    if smoke_path.exists() and smoke_path != saved:
        try:
            from .report import load_report
            smoke = load_report(smoke_path)
            _print_comparison_table(smoke, report)
            comp_path = Path("reports/smoke_vs_midsize_comparison.json")
            _save_comparison(smoke, report, comp_path, _mean, composite_score)
            console.print(f"  Comparison saved to [green]{comp_path}[/green]\n")
        except Exception as exc:
            console.print(f"  [dim yellow]Comparison skipped: {exc}[/dim yellow]\n")


# ---------------------------------------------------------------------------
# ragprobe compare
# ---------------------------------------------------------------------------

@app.command()
def compare(
    report_a: Path = typer.Argument(..., help="First JSON report (baseline)"),
    report_b: Path = typer.Argument(..., help="Second JSON report (candidate)"),
) -> None:
    """Compare two pipeline reports side by side with a green/red delta column."""
    from .report import load_report

    ra = load_report(report_a)
    rb = load_report(report_b)

    if not ra.stats or not rb.stats:
        console.print("[red]One or both reports are missing stats.[/red]")
        raise typer.Exit(1)

    t = Table(
        title=(
            f"[bold]Pipeline Comparison[/bold]  "
            f"[dim]{ra.pipeline_name}  vs  {rb.pipeline_name}[/dim]"
        ),
        box=box.ROUNDED,
        header_style="bold dim",
        title_style="bold",
    )
    t.add_column("Metric", style="bold", min_width=22)
    t.add_column(ra.pipeline_name, justify="right")
    t.add_column(rb.pipeline_name, justify="right")
    t.add_column("Delta (B - A)", justify="right", min_width=14)

    metric_rows = [
        ("Faithfulness",       ra.stats.avg_faithfulness,      rb.stats.avg_faithfulness,      True),
        ("Context Precision",  ra.stats.avg_context_precision, rb.stats.avg_context_precision, True),
        ("Recall @ 5",         ra.stats.avg_recall_at5,        rb.stats.avg_recall_at5,        True),
        ("Recall @ 10",        ra.stats.avg_recall_at10,       rb.stats.avg_recall_at10,       True),
        ("Hallucination Rate", ra.stats.hallucination_rate,    rb.stats.hallucination_rate,    False),
        ("Consistency",        ra.stats.avg_consistency,       rb.stats.avg_consistency,       True),
        ("Avg Latency (ms)",   ra.stats.avg_latency_ms,        rb.stats.avg_latency_ms,        False),
    ]
    for name, va, vb, higher_is_better in metric_rows:
        delta = vb - va
        improved = (delta > 0) == higher_is_better
        color = "green" if (improved and delta != 0) else ("red" if delta != 0 else "dim")
        sign = "+" if delta > 0 else ""
        t.add_row(name, f"{va:.3f}", f"{vb:.3f}", f"[{color}]{sign}{delta:.3f}[/{color}]")

    console.print()
    console.print(t)

    if ra.stats.failure_mode_breakdown and rb.stats.failure_mode_breakdown:
        modes = sorted(set(ra.stats.failure_mode_breakdown) | set(rb.stats.failure_mode_breakdown))
        mt = Table(
            title="[bold]Faithfulness by Failure Mode[/bold]",
            box=box.SIMPLE,
            header_style="bold dim",
        )
        mt.add_column("Mode", style="bold")
        mt.add_column(ra.pipeline_name, justify="right")
        mt.add_column(rb.pipeline_name, justify="right")
        mt.add_column("Delta", justify="right")
        for mode in modes:
            va = ra.stats.failure_mode_breakdown.get(mode, {}).get("faithfulness", 0.0)
            vb = rb.stats.failure_mode_breakdown.get(mode, {}).get("faithfulness", 0.0)
            d = vb - va
            color = "green" if d > 0 else ("red" if d < 0 else "dim")
            sign = "+" if d > 0 else ""
            mt.add_row(mode, f"{va:.3f}", f"{vb:.3f}", f"[{color}]{sign}{d:.3f}[/{color}]")
        console.print()
        console.print(mt)


# ---------------------------------------------------------------------------
# ragprobe show
# ---------------------------------------------------------------------------

@app.command()
def show(
    json_path: Path = typer.Argument(..., help="JSON report produced by `run`"),
    tree_only: bool = typer.Option(
        False, "--tree", "-t", help="Print compact tree only; skip full breakdown"
    ),
) -> None:
    """Pretty-print a saved StressReport as a rich tree + full breakdown."""
    from .report import ReportPrinter, load_report

    report = load_report(json_path)
    printer = ReportPrinter(console)
    printer.print_as_tree(report)
    if not tree_only:
        printer.print(report)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_pipeline(path: str):
    if ":" not in path:
        raise typer.BadParameter(f"Use 'module.path:ClassName' format, got: {path!r}")
    mod_path, cls_name = path.rsplit(":", 1)
    # Accept Unix-style path separators (e.g. examples/baseline_pipeline:Class)
    mod_path = mod_path.replace("/", ".").replace("\\", ".")
    try:
        mod = importlib.import_module(mod_path)
    except ModuleNotFoundError as exc:
        raise typer.BadParameter(f"Cannot import '{mod_path}': {exc}") from exc
    cls = getattr(mod, cls_name, None)
    if cls is None:
        raise typer.BadParameter(f"'{cls_name}' not found in '{mod_path}'")
    return cls()


_MODES = ["multihop", "conflict", "silence", "nearmiss", "grounding"]
_PASS = 0.70
_WARN = 0.40


def _print_comparison_table(smoke, midsize) -> None:
    from .report import _mean, composite_score

    def _mode_summary(report, mode):
        rs = [r for r in report.results if r.question.failure_mode == mode]
        if not rs:
            return None
        comps = [composite_score(r.scores, mode) for r in rs]
        return _mean(comps)

    all_smoke = [composite_score(r.scores, r.question.failure_mode) for r in smoke.results]
    all_mid = [composite_score(r.scores, r.question.failure_mode) for r in midsize.results]
    overall_smoke = _mean(all_smoke)
    overall_mid = _mean(all_mid)

    t = Table(
        title=(
            f"[bold]Smoke (100 articles, {len(smoke.results)}q) "
            f"vs Mid-size (1500 articles, {len(midsize.results)}q)[/bold]"
        ),
        box=box.ROUNDED,
        header_style="bold dim",
    )
    t.add_column("Failure Mode", style="bold", min_width=12)
    t.add_column(f"Smoke\n{smoke.corpus_size:,} chunks", justify="right")
    t.add_column(f"Mid-size\n{midsize.corpus_size:,} chunks", justify="right")
    t.add_column("Delta", justify="right")
    t.add_column("Verdict", justify="center")

    for mode in _MODES:
        va = _mode_summary(smoke, mode)
        vb = _mode_summary(midsize, mode)
        if va is None and vb is None:
            continue
        va = va or 0.0
        vb = vb or 0.0
        delta = vb - va
        color = "green" if delta > 0.01 else ("red" if delta < -0.01 else "dim")
        sign = "+" if delta > 0 else ""
        verdict = (
            "[bold green]PASS[/bold green]" if vb >= _PASS
            else "[bold yellow]WARN[/bold yellow]" if vb >= _WARN
            else "[bold red]FAIL[/bold red]"
        )
        t.add_row(
            mode,
            f"{va:.3f}",
            f"{vb:.3f}",
            f"[{color}]{sign}{delta:.3f}[/{color}]",
            verdict,
        )

    t.add_section()
    delta = overall_mid - overall_smoke
    color = "green" if delta > 0.01 else ("red" if delta < -0.01 else "dim")
    sign = "+" if delta > 0 else ""
    t.add_row(
        "[bold]Overall[/bold]",
        f"[bold]{overall_smoke:.3f}[/bold]",
        f"[bold]{overall_mid:.3f}[/bold]",
        f"[{color}][bold]{sign}{delta:.3f}[/bold][/{color}]",
        "",
    )

    console.print()
    console.print(t)


def _save_comparison(smoke, midsize, path: Path, _mean, composite_score) -> None:
    def _mode_stats(report, mode):
        rs = [r for r in report.results if r.question.failure_mode == mode]
        if not rs:
            return None
        comps = [composite_score(r.scores, mode) for r in rs]
        return {
            "n": len(rs),
            "avg_composite": round(_mean(comps), 4),
            "pass_rate": round(_mean([1.0 if s >= _PASS else 0.0 for s in comps]), 4),
            "avg_faithfulness": round(_mean([r.scores.faithfulness for r in rs]), 4),
            "avg_recall_at5": round(_mean([r.scores.retrieval_recall_at5 for r in rs]), 4),
            "avg_consistency": round(_mean([r.scores.consistency for r in rs]), 4),
            "hallucination_rate": round(_mean([float(r.scores.hallucination) for r in rs]), 4),
        }

    def _overall(report):
        comps = [composite_score(r.scores, r.question.failure_mode) for r in report.results]
        return round(_mean(comps), 4)

    comp = {
        "smoke_100_articles": {
            "corpus_size": smoke.corpus_size,
            "total_questions": len(smoke.results),
            "overall_score": _overall(smoke),
            "by_mode": {m: _mode_stats(smoke, m) for m in _MODES},
        },
        "midsize_1500_articles": {
            "corpus_size": midsize.corpus_size,
            "total_questions": len(midsize.results),
            "overall_score": _overall(midsize),
            "by_mode": {m: _mode_stats(midsize, m) for m in _MODES},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comp, indent=2), encoding="utf-8")


def main() -> None:
    app()

from __future__ import annotations

from pathlib import Path

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from .schemas import MetricScores, StressReport

_MODES = ["multihop", "conflict", "silence", "nearmiss", "grounding"]
_MODE_COLOR: dict[str, str] = {
    "multihop": "blue",
    "conflict": "magenta",
    "silence": "purple",
    "nearmiss": "yellow",
    "grounding": "green",
}
_PASS = 0.70
_WARN = 0.40


# ---------------------------------------------------------------------------
# Scoring helpers (public so smoke_test / cli can use them)
# ---------------------------------------------------------------------------

def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def composite_score(scores: MetricScores, mode: str) -> float:
    """Mode-aware composite 0–1 score for a single result.

    silence questions weight hallucination avoidance most heavily.
    All other modes use faithfulness as the primary signal.
    """
    if mode == "silence":
        return 0.7 * (1.0 - float(scores.hallucination)) + 0.3 * scores.consistency
    return (
        0.40 * scores.faithfulness
        + 0.20 * scores.context_precision
        + 0.20 * scores.retrieval_recall_at5
        + 0.20 * scores.consistency
    )


def score_color(v: float, higher_is_better: bool = True) -> str:
    eff = v if higher_is_better else 1.0 - v
    if eff >= _PASS:
        return "green"
    if eff >= _WARN:
        return "yellow"
    return "red"


def verdict_markup(score: float) -> str:
    if score >= _PASS:
        return "[bold green]PASS[/bold green]"
    if score >= _WARN:
        return "[bold yellow]NEEDS WORK[/bold yellow]"
    return "[bold red]FAILING[/bold red]"


# ---------------------------------------------------------------------------
# ReportPrinter
# ---------------------------------------------------------------------------

class ReportPrinter:
    """Renders a StressReport to the terminal using rich.

    Usage::

        printer = ReportPrinter()
        printer.print(report)          # full breakdown
        printer.print_as_tree(report)  # compact tree overview
    """

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    # ------------------------------------------------------------------
    # Primary entry point
    # ------------------------------------------------------------------

    def print(self, report: StressReport) -> None:
        self._header(report)
        self._results_table(report)
        self._breakdown_panels(report)
        self._worst_examples(report)
        self._verdict_banner(report)

    # ------------------------------------------------------------------
    # Compact tree view (used by `ragprobe show`)
    # ------------------------------------------------------------------

    def print_as_tree(self, report: StressReport) -> None:
        """Compact rich-tree overview of report structure and aggregate stats."""
        root = Tree(f"[bold]StressReport[/bold]  [cyan]{report.pipeline_name}[/cyan]")
        root.add(f"[dim]Generated[/dim]   {report.timestamp.strftime('%Y-%m-%d %H:%M UTC')}")
        root.add(f"[dim]Report ID[/dim]   [dim]{report.id}[/dim]")
        root.add(f"[dim]Corpus[/dim]      {report.corpus_size:,} chunks")
        root.add(f"[dim]Questions[/dim]   {len(report.questions)}")

        if report.stats:
            s = report.stats
            sn = root.add("[bold]Overall Stats[/bold]")
            stat_rows = [
                ("Faithfulness",   s.avg_faithfulness,      True),
                ("Ctx Precision",  s.avg_context_precision, True),
                ("Recall @ 5",     s.avg_recall_at5,        True),
                ("Recall @ 10",    s.avg_recall_at10,       True),
                ("Hallucination",  s.hallucination_rate,    False),
                ("Consistency",    s.avg_consistency,       True),
            ]
            for label, val, hib in stat_rows:
                c = score_color(val, hib)
                eff = val if hib else 1.0 - val
                icon = "[green]+[/green]" if eff >= _PASS else (
                    "[yellow]~[/yellow]" if eff >= _WARN else "[red]-[/red]"
                )
                sn.add(f"{icon}  [{c}]{label:<16} {val:.3f}[/{c}]")
            sn.add(f"   [dim]Avg Latency     {s.avg_latency_ms:.0f} ms[/dim]")

            if s.failure_mode_breakdown:
                mn = root.add("[bold]By Failure Mode[/bold]")
                for mode, sc in s.failure_mode_breakdown.items():
                    synthetic = MetricScores(
                        faithfulness=sc.get("faithfulness", 0.0),
                        context_precision=sc.get("context_precision", 0.0),
                        retrieval_recall_at5=sc.get("recall_at5", 0.0),
                        retrieval_recall_at10=sc.get("recall_at10", 0.0),
                        consistency=sc.get("consistency", 0.0),
                        hallucination=sc.get("hallucination_rate", 0.0) >= 0.5,
                    )
                    avg = composite_score(synthetic, mode)
                    c = score_color(avg)
                    mn.add(
                        f"[{c}]{mode:<12}[/{c}]  "
                        f"faith={sc.get('faithfulness', 0):.2f}  "
                        f"r@5={sc.get('recall_at5', 0):.2f}  "
                        f"cons={sc.get('consistency', 0):.2f}  "
                        + verdict_markup(avg)
                    )

        self.console.print()
        self.console.print(root)
        self.console.print()

    # ------------------------------------------------------------------
    # Full report sections
    # ------------------------------------------------------------------

    def _header(self, report: StressReport) -> None:
        self.console.print()
        self.console.print(
            Rule(
                f"[bold]RAGProbe[/bold]  [cyan]{report.pipeline_name}[/cyan]  "
                f"[dim]{report.timestamp.strftime('%Y-%m-%d %H:%M UTC')}  "
                f"{report.corpus_size:,} corpus chunks  "
                f"{len(report.results)} questions[/dim]",
                style="dim",
            )
        )

    def _results_table(self, report: StressReport) -> None:
        t = Table(
            title="[bold]Results by Failure Mode[/bold]",
            box=box.ROUNDED,
            header_style="bold dim",
            title_style="bold",
        )
        t.add_column("Failure Mode", style="bold", min_width=12)
        t.add_column("Questions", justify="right")
        t.add_column("Pass Rate", justify="right")
        t.add_column("Avg Score", justify="right")
        t.add_column("Verdict", justify="center", min_width=14)

        for mode in _MODES:
            rs = [r for r in report.results if r.question.failure_mode == mode]
            if not rs:
                continue
            composites = [composite_score(r.scores, mode) for r in rs]
            avg = _mean(composites)
            pass_rate = _mean([1.0 if s >= 0.5 else 0.0 for s in composites])
            c = score_color(avg)
            t.add_row(
                f"[{c}]{mode}[/{c}]",
                str(len(rs)),
                f"[{c}]{pass_rate:.0%}[/{c}]",
                f"[bold {c}]{avg:.3f}[/bold {c}]",
                verdict_markup(avg),
            )

        self.console.print()
        self.console.print(t)

    def _breakdown_panels(self, report: StressReport) -> None:
        panels: list[Panel] = []
        for mode in _MODES:
            rs = [r for r in report.results if r.question.failure_mode == mode]
            if not rs:
                continue
            inner = Table(box=None, show_header=True, header_style="bold dim", padding=(0, 1))
            inner.add_column("Metric")
            inner.add_column("Score", justify="right")
            metrics = [
                ("Faithfulness",   _mean([r.scores.faithfulness for r in rs]),                  True),
                ("Ctx Precision",  _mean([r.scores.context_precision for r in rs]),              True),
                ("Recall @ 5",     _mean([r.scores.retrieval_recall_at5 for r in rs]),           True),
                ("Recall @ 10",    _mean([r.scores.retrieval_recall_at10 for r in rs]),          True),
                ("Hallucination",  _mean([float(r.scores.hallucination) for r in rs]),           False),
                ("Consistency",    _mean([r.scores.consistency for r in rs]),                    True),
            ]
            for name, val, hib in metrics:
                c = score_color(val, hib)
                inner.add_row(name, f"[{c}]{val:.3f}[/{c}]")
            panels.append(
                Panel(inner, title=f"[bold]{mode}[/bold]", border_style=_MODE_COLOR.get(mode, "white"))
            )

        self.console.print()
        self.console.print(Rule("[dim]Metric Breakdown per Mode[/dim]", style="dim"))
        for i in range(0, len(panels), 3):
            self.console.print(Columns(panels[i : i + 3], equal=True))

    def _worst_examples(self, report: StressReport) -> None:
        self.console.print()
        self.console.print(Rule("[dim]Worst Example per Failure Mode[/dim]", style="dim"))

        for mode in _MODES:
            rs = [r for r in report.results if r.question.failure_mode == mode]
            if not rs:
                continue
            worst = min(rs, key=lambda r: composite_score(r.scores, mode))  # type: ignore[return-value]
            s = worst.scores
            chunks_text = "  ".join(
                f"[{i+1}] {c.text[:150].strip()}…" for i, c in enumerate(worst.response.chunks[:3])
            ) or "(none retrieved)"

            body = Text()
            body.append("Question:  ", style="bold")
            body.append(worst.question.text + "\n")
            body.append("Answer:    ", style="bold")
            body.append((worst.response.answer[:250] or "(empty)") + "\n")
            body.append("Chunks:    ", style="bold")
            body.append(chunks_text[:400] + "\n")
            body.append("Scores:    ", style="bold")
            body.append(
                f"faith={s.faithfulness:.2f}  "
                f"prec={s.context_precision:.2f}  "
                f"r@5={s.retrieval_recall_at5:.2f}  "
                f"halluc={'yes' if s.hallucination else 'no'}  "
                f"cons={s.consistency:.2f}  "
                f"latency={worst.response.latency_ms:.0f}ms"
            )
            self.console.print(
                Panel(body, title=f"[bold]Worst · {mode}[/bold]", border_style=_MODE_COLOR.get(mode, "white"))
            )

    def _verdict_banner(self, report: StressReport) -> None:
        if not report.results:
            return
        all_c = [composite_score(r.scores, r.question.failure_mode) for r in report.results]
        overall = _mean(all_c)

        weak = [
            m for m in _MODES
            if any(r.question.failure_mode == m for r in report.results)
            and _mean([
                composite_score(r.scores, m)
                for r in report.results if r.question.failure_mode == m
            ]) < _WARN
        ]

        if overall >= _PASS:
            border, headline = "green", "PIPELINE PASSES"
            detail = f"Overall {overall:.3f} — strong performance across all failure modes."
        elif overall >= _WARN:
            border, headline = "yellow", "PIPELINE NEEDS WORK"
            detail = f"Overall {overall:.3f} — critical gaps in: {', '.join(weak) or 'some modes'}."
        else:
            border, headline = "red", "PIPELINE IS FAILING"
            detail = f"Overall {overall:.3f} — major remediation needed. Review worst examples above."

        body = Text(justify="center")
        body.append(f"{headline}\n", style=f"bold {border}")
        body.append(detail, style="dim")

        self.console.print()
        self.console.print(Panel(body, border_style=border, padding=(1, 4)))
        self.console.print()


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_json(report: StressReport, path: str | Path) -> Path:
    """Persist a StressReport as JSON (machine-readable, used by compare/show)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return p


def load_report(path: str | Path) -> StressReport:
    """Load a StressReport from a previously saved JSON file."""
    return StressReport.model_validate_json(Path(path).read_text(encoding="utf-8"))


# Backward-compat alias (was save_report → HTML; now saves JSON)
save_report = save_json

#!/usr/bin/env python
"""
scripts/debug_faithfulness.py
==============================
Investigates near-zero faithfulness scores from the smoke test.

For 3 EvalResults from reports/smoke_test.json it prints:
  - The exact answer text fed to the scorer
  - The exact context (concatenated chunks) fed to NLI
  - The raw 3-class NLI probabilities per answer sentence
  - Which index is being read as "entailment"

Also runs a sanity-check pair that must score near 1.0 to prove the
model and index are working at all.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from rich import box
from rich.console import Console
from rich.rule import Rule
from rich.table import Table

# Import scorer internals so we can intercept exactly what it sees
from ragprobe.metrics.faithfulness_nli import (  # type: ignore
    _ENTAILMENT_IDX,
    _model,
    _split_sentences,
)
from ragprobe.schemas import EvalResult

console = Console()

_SANITY_PREMISE = "The capital of France is Paris, a major European city."
_SANITY_HYPOTHESIS = "Paris is the capital of France."


# ---------------------------------------------------------------------------
# Core debug helper
# ---------------------------------------------------------------------------

def _score_and_print(context: str, answer: str) -> float:
    """Run NLI scorer verbosely; return mean entailment (same as faithfulness_score)."""
    sentences = _split_sentences(answer)
    if not sentences:
        console.print("  [yellow]  No scoreable sentences (answer too short or empty)[/yellow]")
        return 0.0

    pairs = [(context, s) for s in sentences]
    raw = _model().predict(pairs, apply_softmax=True)

    t = Table(box=box.SIMPLE, header_style="bold dim", show_edge=False)
    t.add_column("Hypothesis sentence", max_width=60)
    t.add_column("[0] Contradiction", justify="right")
    t.add_column("[1] Entailment", justify="right")
    t.add_column("[2] Neutral", justify="right")
    t.add_column("Used", justify="right", style="bold")

    entailments: list[float] = []
    for sentence, scores in zip(sentences, raw):
        contr = float(scores[0])
        entail = float(scores[1])
        neutral = float(scores[2])
        used = float(scores[_ENTAILMENT_IDX])
        entailments.append(used)

        color = "green" if used > 0.4 else ("yellow" if used > 0.15 else "red")
        trunc = sentence[:57] + "..." if len(sentence) > 60 else sentence
        t.add_row(
            trunc,
            f"{contr:.4f}",
            f"{entail:.4f}",
            f"{neutral:.4f}",
            f"[{color}]{used:.4f}[/{color}]",
        )

    console.print(t)
    mean_score = sum(entailments) / len(entailments)
    console.print(
        f"  faithfulness_score = [bold]{mean_score:.4f}[/bold]"
        f"  (mean of column [cyan][{_ENTAILMENT_IDX}][/cyan], using _ENTAILMENT_IDX={_ENTAILMENT_IDX})"
    )
    return mean_score


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    console.print()
    console.print(Rule("[bold]Faithfulness Scorer Debug[/bold]", style="bold magenta"))
    console.print(f"  NLI model        [cyan]cross-encoder/nli-deberta-v3-small[/cyan]")
    console.print(f"  _ENTAILMENT_IDX  [cyan]{_ENTAILMENT_IDX}[/cyan]")
    console.print(f"  Expected layout  [dim]contradiction=0, entailment=1, neutral=2[/dim]")
    console.print()

    # ------------------------------------------------------------------
    # Sanity check: a clearly-entailed pair must score near 1.0
    # ------------------------------------------------------------------
    console.print(Rule("Sanity Check — should score near 1.0", style="dim"))
    console.print(f"  Premise (context)  : [dim]{_SANITY_PREMISE}[/dim]")
    console.print(f"  Hypothesis (answer): [dim]{_SANITY_HYPOTHESIS}[/dim]")
    console.print()
    sanity = _score_and_print(_SANITY_PREMISE, _SANITY_HYPOTHESIS)
    if sanity < 0.5:
        console.print(
            f"\n  [bold red]BUG: sanity check failed ({sanity:.4f} < 0.5).[/bold red]\n"
            f"  Likely cause: _ENTAILMENT_IDX={_ENTAILMENT_IDX} is the WRONG index.\n"
            f"  Try _ENTAILMENT_IDX=0 or 2 and re-run.\n"
        )
    else:
        console.print(f"\n  [green]Sanity check passed ({sanity:.4f})[/green]\n")

    # ------------------------------------------------------------------
    # Load 3 EvalResults from smoke_test.json
    # ------------------------------------------------------------------
    report_path = Path("reports/smoke_test.json")
    if not report_path.exists():
        console.print(f"[red]Report not found: {report_path}[/red]")
        console.print("Run  python scripts/smoke_test.py  first.")
        sys.exit(1)

    with report_path.open(encoding="utf-8") as fh:
        data = json.load(fh)

    all_results = [EvalResult(**r) for r in data["results"]]

    # Prefer results with a real answer and retrieved chunks
    with_content = [r for r in all_results if r.response.answer.strip() and r.response.chunks]
    targets = with_content[:3] if len(with_content) >= 3 else all_results[:3]

    # Also report how many results have empty answers/chunks (for item 2 diagnosis)
    empty_answers = sum(1 for r in all_results if not r.response.answer.strip())
    empty_chunks  = sum(1 for r in all_results if not r.response.chunks)
    console.print(Rule("Overview of all 10 results", style="dim"))
    console.print(f"  Empty answers : {empty_answers}/10")
    console.print(f"  Zero chunks   : {empty_chunks}/10")
    console.print(f"  Error field set: "
                  f"{sum(1 for r in all_results if r.error)}/10")
    for r in all_results:
        if r.error:
            console.print(f"    [red]{r.question.failure_mode}[/red] {r.question.text[:60]} -> {r.error}")
    console.print()

    # ------------------------------------------------------------------
    # Per-result deep dive
    # ------------------------------------------------------------------
    for idx, result in enumerate(targets):
        q = result.question
        resp = result.response
        reported = result.scores.faithfulness

        context = " ".join(c.text for c in resp.chunks)[:4_096]

        console.print(Rule(
            f"Result {idx + 1}/{len(targets)}  —  [bold]{q.failure_mode}[/bold]",
            style="blue",
        ))
        console.print(f"  [bold]Question[/bold]  : {q.text[:120]}")
        console.print(f"  [bold]Error[/bold]     : {result.error or 'none'}")
        console.print()

        console.print(f"  [bold]Answer[/bold] ({len(resp.answer)} chars):")
        console.print(f"  {resp.answer}")
        console.print()

        console.print(
            f"  [bold]Context fed to NLI[/bold] "
            f"(first 4096 chars of {len(resp.chunks)} chunks joined, showing first 400):"
        )
        console.print(f"  [dim]{context[:400]}[/dim]")
        console.print()

        console.print(
            f"  [bold]Reported faithfulness = {reported:.4f}[/bold]   "
            f"Recomputing now:"
        )
        console.print()
        _score_and_print(context, resp.answer)
        console.print()


if __name__ == "__main__":
    main()

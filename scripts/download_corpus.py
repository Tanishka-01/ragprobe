#!/usr/bin/env python
"""
scripts/download_corpus.py
==========================
Stream Wikipedia articles, chunk them with the sentence-aware chunker,
and save to a JSONL file (one Chunk JSON per line).

Usage:
  python scripts/download_corpus.py --limit 1500
  python scripts/download_corpus.py --limit 1500 --output data/corpus/wiki_1500.jsonl

No GROQ_API_KEY is needed for this step.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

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
    TimeRemainingColumn,
)

from ragprobe.corpus import WikipediaCorpus

console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download Wikipedia corpus to a JSONL file."
    )
    parser.add_argument(
        "--limit", type=int, default=20_000, metavar="N",
        help="Number of Wikipedia articles to fetch (default: 20000)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output path (default: data/corpus/wiki_N.jsonl)",
    )
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    args = parser.parse_args()

    if args.output is None:
        args.output = f"data/corpus/wiki_{args.limit}.jsonl"

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.exists():
        lines = sum(1 for _ in out.open(encoding="utf-8"))
        console.print(
            f"[yellow]Already exists:[/yellow] {out} ({lines:,} chunks). "
            "Delete it to re-download."
        )
        return

    console.print(
        f"\n  Streaming [bold]{args.limit:,}[/bold] Wikipedia articles  "
        f"-> [bold]{out}[/bold]"
    )
    console.print(
        f"  chunk_size={args.chunk_size}  chunk_overlap={args.chunk_overlap}\n"
    )

    corpus = WikipediaCorpus(
        max_articles=args.limit,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    t0 = time.time()

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]Downloading Wikipedia"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("articles"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=True,
    ) as prog:
        task = prog.add_task("articles", total=args.limit)
        chunks = corpus.load(on_article=lambda n: prog.update(task, completed=n))

    total_chunks = len(chunks)

    with out.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(chunk.model_dump_json() + "\n")

    elapsed = time.time() - t0
    rate = total_chunks / elapsed if elapsed > 0 else 0
    console.print(
        f"  [green]OK[/green]  {total_chunks:,} chunks from {args.limit:,} articles  "
        f"saved to [bold]{out}[/bold]"
    )
    console.print(f"  [dim]Elapsed: {elapsed:.0f}s   ({rate:.0f} chunks/s)[/dim]\n")


if __name__ == "__main__":
    main()

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod

from ..schemas import Chunk, Question


class QuestionGenerator(ABC):
    """Abstract base for all failure-mode question generators.

    Each subclass must implement:
    - ``generate(chunks, n)``    — produce *n* adversarial questions from the pool
    - ``_generate_one(chunks)`` — produce a single question from a chunk slice

    All LLM calls go through ``ragprobe.llm.groq_complete``, which handles
    retry and backoff automatically.
    """

    failure_mode: str = "unknown"

    def __init__(self, model: str | None = None, batch_size: int = 8) -> None:
        self.model = model  # None → reads GROQ_MODEL env var at call time
        self.batch_size = batch_size

    @abstractmethod
    async def generate(self, chunks: list[Chunk], n: int = 10) -> list[Question]:
        """Generate *n* adversarial questions drawn from *chunks*."""
        ...

    @abstractmethod
    async def _generate_one(self, chunks: list[Chunk]) -> Question:
        """Generate a single question from one or more source chunks."""
        ...

    async def _gather(self, tasks: list) -> list[Question]:
        """Run tasks concurrently; log and drop failed ones."""
        import sys
        results = await asyncio.gather(*tasks, return_exceptions=True)
        errors = [r for r in results if isinstance(r, Exception)]
        if errors:
            sample = errors[0]
            print(
                f"  [generator:{self.failure_mode}] {len(errors)}/{len(results)} tasks failed — "
                f"{type(sample).__name__}: {sample}",
                file=sys.stderr,
            )
        return [r for r in results if isinstance(r, Question)]

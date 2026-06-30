from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod

from .schemas import Chunk, RAGResponse


class RAGPipeline(ABC):
    """Abstract base for any RAG pipeline under test.

    Subclass this, implement ``retrieve`` and ``generate``, then pass the
    instance to ``Stressor``.  The default ``run`` wires them together and
    records end-to-end latency — override it only if you need custom timing.
    """

    name: str = "unnamed"

    @abstractmethod
    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        """Return the top-k relevant chunks for *query*."""
        ...

    @abstractmethod
    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        """Produce a final answer given *query* and retrieved *chunks*."""
        ...

    async def run(self, query: str, k: int = 5) -> RAGResponse:
        """End-to-end retrieve → generate with latency tracking."""
        t0 = time.perf_counter()
        chunks = await self.retrieve(query, k)
        answer = await self.generate(query, chunks)
        latency_ms = (time.perf_counter() - t0) * 1_000.0
        return RAGResponse(
            query=query,
            answer=answer,
            chunks=chunks,
            latency_ms=latency_ms,
        )

    def run_sync(self, query: str, k: int = 5) -> RAGResponse:
        """Blocking wrapper around ``run`` for non-async callers."""
        return asyncio.run(self.run(query, k))

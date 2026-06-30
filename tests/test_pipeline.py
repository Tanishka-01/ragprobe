import asyncio

import pytest

from ragprobe.pipeline import RAGPipeline
from ragprobe.schemas import Chunk, RAGResponse


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class EchoPipeline(RAGPipeline):
    """Returns k dummy chunks and echoes the query as the answer."""
    name = "echo"

    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        return [Chunk(id=f"c{i}", text=f"chunk-{i} for: {query}") for i in range(k)]

    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        return f"Answer using {len(chunks)} chunks: {query}"


class SlowPipeline(RAGPipeline):
    name = "slow"

    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        await asyncio.sleep(0.05)
        return [Chunk(text="context")]

    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        return "answer"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_retrieve_returns_k_chunks():
    p = EchoPipeline()
    chunks = await p.retrieve("hello", k=3)
    assert len(chunks) == 3
    assert all(isinstance(c, Chunk) for c in chunks)


@pytest.mark.asyncio
async def test_generate_returns_string():
    p = EchoPipeline()
    answer = await p.generate("q", [Chunk(text="ctx")])
    assert isinstance(answer, str) and answer


@pytest.mark.asyncio
async def test_run_returns_rag_response():
    p = EchoPipeline()
    resp = await p.run("test query", k=4)
    assert isinstance(resp, RAGResponse)
    assert resp.query == "test query"
    assert len(resp.chunks) == 4
    assert resp.latency_ms >= 0


@pytest.mark.asyncio
async def test_run_latency_is_measured():
    p = SlowPipeline()
    resp = await p.run("q")
    assert resp.latency_ms >= 50


def test_run_sync():
    p = EchoPipeline()
    resp = p.run_sync("sync call", k=2)
    assert isinstance(resp, RAGResponse)
    assert len(resp.chunks) == 2


@pytest.mark.asyncio
async def test_abstract_methods_enforced():
    """Cannot instantiate RAGPipeline without implementing abstract methods."""
    with pytest.raises(TypeError):
        RAGPipeline()  # type: ignore[abstract]

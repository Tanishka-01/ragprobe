from __future__ import annotations

from ..schemas import Chunk


async def context_precision(
    retrieved_chunks: list[Chunk],
    gold_chunk_ids: list[str],
) -> float:
    """Precision@k: fraction of retrieved chunks that belong to the gold set.

    Returns 0.0 when *gold_chunk_ids* is empty (e.g. silence queries where
    no relevant chunk exists — precision is undefined / vacuously 0).
    """
    if not gold_chunk_ids or not retrieved_chunks:
        return 0.0
    gold = set(gold_chunk_ids)
    hits = sum(1 for c in retrieved_chunks if c.id in gold)
    return hits / len(retrieved_chunks)

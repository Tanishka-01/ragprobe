from __future__ import annotations

from ..schemas import Chunk


async def retrieval_recall(
    retrieved_chunks: list[Chunk],
    gold_chunk_ids: list[str],
    k: int = 5,
) -> float:
    """Recall@k: fraction of gold chunks found in the top-k retrieved results.

    Returns 1.0 vacuously when *gold_chunk_ids* is empty (nothing to recall).
    Returns 0.0 when the gold set is non-empty but nothing was retrieved.
    """
    if not gold_chunk_ids:
        return 1.0
    if not retrieved_chunks:
        return 0.0
    gold = set(gold_chunk_ids)
    top_k_ids = {c.id for c in retrieved_chunks[:k]}
    return len(gold & top_k_ids) / len(gold)

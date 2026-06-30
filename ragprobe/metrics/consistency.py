from __future__ import annotations

import numpy as np  # type: ignore

_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _embedder = SentenceTransformer(_EMBED_MODEL)
    return _embedder


async def answer_consistency(answers: list[str]) -> float:
    """Mean pairwise cosine similarity across multiple answers to the same query.

    Run the same query three times; pass all three answers here.
    Returns 1.0 if all answers are identical, lower if outputs vary.
    """
    if len(answers) < 2:
        return 1.0

    embedder = _get_embedder()
    vecs = embedder.encode(answers, normalize_embeddings=True)

    total = 0.0
    count = 0
    n = len(vecs)
    for i in range(n):
        for j in range(i + 1, n):
            total += float(np.dot(vecs[i], vecs[j]))
            count += 1

    return total / count if count else 1.0

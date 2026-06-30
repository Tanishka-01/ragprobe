"""NLI-based faithfulness scorer (legacy). Preserved for methodology comparison.

Use faithfulness_score(..., method="nli") or --faithfulness-method nli to activate.
"""
from __future__ import annotations

import re
from functools import lru_cache

from ..schemas import Chunk

_MODEL_ID = "cross-encoder/nli-deberta-v3-small"
# Score layout for this model after softmax: [contradiction, entailment, neutral]
_ENTAILMENT_IDX = 1


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers.cross_encoder import CrossEncoder  # type: ignore
    return CrossEncoder(_MODEL_ID)


async def faithfulness_score_nli(answer: str, chunks: list[Chunk]) -> tuple[float, str]:
    """NLI-based faithfulness: fraction of answer sentences entailed by the context.

    Returns (score, reasoning) where reasoning is always an empty string (NLI
    gives per-sentence probabilities, not a human-readable explanation).
    """
    if not answer.strip() or not chunks:
        return 0.0, ""
    sentences = _split_sentences(answer)
    if not sentences:
        return 0.0, ""

    context = " ".join(c.text for c in chunks)[:4_096]
    pairs = [(context, s) for s in sentences]
    scores = _model().predict(pairs, apply_softmax=True)
    entailments = [float(s[_ENTAILMENT_IDX]) for s in scores]
    score = sum(entailments) / len(entailments)
    return score, ""


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) > 10]

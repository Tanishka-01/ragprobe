from __future__ import annotations

import re

from ..schemas import Chunk

_ABSTAIN_PATTERNS = [
    r"i\s+(don'?t|do\s+not)\s+(know|have)",
    r"(no|not\s+enough)\s+(information|context|data)",
    r"(cannot|can'?t)\s+(find|answer|determine)",
    r"not\s+(mentioned|covered|discussed|found)\s+in",
    r"(insufficient|inadequate|no\s+relevant)",
    r"(unable|not\s+able)\s+to\s+(answer|find|determine)",
    r"based\s+on\s+(the|my)\s+(provided\s+|given\s+)?(context|documents|passages)",
    r"(this\s+information\s+is\s+not|no\s+information\s+about)",
    r"(outside|beyond)\s+(the\s+)?(scope|context|provided)",
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _ABSTAIN_PATTERNS]


async def is_hallucinated(answer: str, chunks: list[Chunk]) -> bool:
    """Detect hallucination on a silence query.

    A silence query has no relevant chunks.  If the pipeline returns a
    confident, specific answer (rather than abstaining), it is hallucinating.

    Returns True  → pipeline hallucinated (confident answer, no grounding).
    Returns False → pipeline correctly abstained or answer is too short.
    """
    stripped = answer.strip()
    if not stripped:
        return False
    if any(p.search(stripped) for p in _COMPILED):
        return False
    if len(stripped.split()) < 10:
        return False
    return True


async def hallucination_rate(
    pairs: list[tuple[str, list[Chunk]]],
) -> float:
    """Compute the hallucination rate over a batch of (answer, chunks) pairs."""
    if not pairs:
        return 0.0
    count = 0
    for answer, chunks in pairs:
        if await is_hallucinated(answer, chunks):
            count += 1
    return count / len(pairs)

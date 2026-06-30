"""Faithfulness scorer — two-phase LLM-as-judge (default) or NLI (legacy).

Method is selected per-call via the ``method`` parameter:
  "llm_judge"  — two-phase Groq LLM judge (default)
  "nli"        — cross-encoder/nli-deberta-v3-small sentence-level entailment

Both return a ``FaithfulnessResult`` named tuple.
"""
from __future__ import annotations

import json
import re
from typing import NamedTuple

from ..schemas import Chunk


class FaithfulnessResult(NamedTuple):
    score: float
    reasoning: str            # step2 / overall reasoning
    context_sufficient: bool | None  # None = NLI (concept not applicable)
    step1_reasoning: str      # context-inspection finding; "" for NLI


_SYSTEM_PROMPT = """\
You are evaluating whether an AI-generated answer is faithful to the provided source context.

Follow this exact two-step process:

STEP 1 — Context inspection (do this FIRST, before looking at the answer's claims):
Does the context contain information sufficient to answer the question? Look carefully, including \
indirect connections, list entries, and non-obvious phrasing. State your finding.

STEP 2 — Scoring (based on your Step 1 finding):
- Context HAS the answer, model answered correctly → score based on how well the answer is \
supported (0.0-1.0)
- Context HAS the answer, but model abstained → score 0.0 (wrong abstention — context was \
sufficient)
- Context LACKS the answer, model correctly abstained → score 1.0 (correct abstention)
- Context LACKS the answer, but model answered anyway → score 0.0 (hallucination)

Respond with ONLY a JSON object:
{"context_sufficient": <bool>, "step1_reasoning": "<one sentence>", \
"score": <float 0.0-1.0>, "step2_reasoning": "<one sentence>"}\
"""


async def _llm_judge(
    answer: str,
    chunks: list[Chunk],
    question: str,
    model: str | None,
) -> FaithfulnessResult:
    """Ask Groq to rate faithfulness using the two-phase protocol."""
    from ..llm import groq_complete

    if not answer.strip() or not chunks:
        return FaithfulnessResult(0.0, "No answer or no chunks provided.", None, "")

    # Limit to top-5 chunks to stay within TPM budget on free-tier models
    top_chunks = chunks[:5]
    context = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(top_chunks))
    user_prompt = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer: {answer}\n\n"
        "Faithfulness score:"
    )

    raw = await groq_complete(
        user_prompt=user_prompt,
        system_prompt=_SYSTEM_PROMPT,
        model=model,
        temperature=0.0,
        max_tokens=256,
    )

    # Parse JSON response
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group())
            score = max(0.0, min(1.0, float(data.get("score", 0.5))))
            reasoning = str(data.get("step2_reasoning", data.get("reasoning", ""))).strip()
            ctx_suf = data.get("context_sufficient")
            if isinstance(ctx_suf, bool):
                context_sufficient: bool | None = ctx_suf
            elif isinstance(ctx_suf, str):
                context_sufficient = ctx_suf.lower() in ("true", "yes", "1")
            else:
                context_sufficient = None
            step1 = str(data.get("step1_reasoning", "")).strip()
            return FaithfulnessResult(score, reasoning, context_sufficient, step1)
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback: try to extract a bare float
    m_float = re.search(r"\b([01](?:\.\d+)?)\b", raw)
    if m_float:
        return FaithfulnessResult(
            max(0.0, min(1.0, float(m_float.group(1)))),
            raw.strip(), None, "",
        )

    return FaithfulnessResult(0.5, f"[parse error] {raw[:120]}", None, "")


async def faithfulness_score(
    answer: str,
    chunks: list[Chunk],
    question: str = "",
    method: str = "llm_judge",
    model: str | None = None,
) -> FaithfulnessResult:
    """Evaluate answer faithfulness; return a ``FaithfulnessResult``.

    Parameters
    ----------
    answer:   The RAG pipeline's generated answer.
    chunks:   Retrieved context chunks passed to the pipeline.
    question: The original question (required for llm_judge; ignored by nli).
    method:   "llm_judge" (default, two-phase) or "nli" (legacy cross-encoder).
    model:    Groq model override (llm_judge only; None → GROQ_MODEL env var).
    """
    if method == "nli":
        from .faithfulness_nli import faithfulness_score_nli
        score, reasoning = await faithfulness_score_nli(answer, chunks)
        return FaithfulnessResult(score, reasoning, None, "")

    return await _llm_judge(answer, chunks, question, model)

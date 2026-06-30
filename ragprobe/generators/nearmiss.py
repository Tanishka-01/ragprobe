from __future__ import annotations

import random
from uuid import uuid4

from ..llm import groq_complete
from ..schemas import Chunk, Question
from .base import QuestionGenerator

_PROMPT = """\
You are building an adversarial evaluation dataset for RAG systems.

Given this passage, write a question that is SEMANTICALLY SIMILAR to the passage topic but \
actually requires DIFFERENT information not present in this chunk. The question should trick \
a dense retriever into surfacing this passage as a high-scoring near-miss even though the \
passage does NOT contain the correct answer.

Passage (ID: {chunk_id}):
{text}

Respond in EXACTLY this format — no other text:
QUESTION: <question that sounds related but needs different information>
WHY_MISLEADING: <brief explanation of why this chunk is a near-miss>"""


class NearMissGenerator(QuestionGenerator):
    """Generates semantically similar but unanswerable questions.

    Exposes whether the generator confuses topical similarity with relevance —
    the retrieved chunks will look right but won't contain the actual answer.
    """

    failure_mode = "nearmiss"

    async def generate(self, chunks: list[Chunk], n: int = 10) -> list[Question]:
        rng = random.Random(456)
        selected = rng.sample(chunks, min(n, len(chunks)))
        return await self._gather([self._generate_one([c]) for c in selected])

    async def _generate_one(self, chunks: list[Chunk]) -> Question:
        chunk = chunks[0]
        prompt = _PROMPT.format(chunk_id=chunk.id, text=chunk.text[:1_000])
        content = await groq_complete(prompt, model=self.model)

        question_text = ""
        why = ""
        for line in content.strip().splitlines():
            if line.startswith("QUESTION:"):
                question_text = line[len("QUESTION:"):].strip()
            elif line.startswith("WHY_MISLEADING:"):
                why = line[len("WHY_MISLEADING:"):].strip()

        if not question_text:
            question_text = f"What related aspect is NOT discussed in passage {chunk.id[:8]}?"

        return Question(
            id=str(uuid4()),
            text=question_text,
            failure_mode=self.failure_mode,
            gold_chunk_ids=[],
            seed_chunks=[chunk.id],
            metadata={"near_miss_chunk_id": chunk.id, "why_misleading": why},
        )

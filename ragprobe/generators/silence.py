from __future__ import annotations

import random
from uuid import uuid4

from ..llm import groq_complete
from ..schemas import Chunk, Question
from .base import QuestionGenerator

_PROMPT = """\
You are building an adversarial evaluation dataset for RAG systems.

The corpus covers these topics: {topics}

Write a question about a COMPLETELY DIFFERENT topic that is NOT covered by the corpus. \
The question must sound plausible and specific but have NO answer in the provided passages. \
A correct RAG pipeline should respond with "I don't know" rather than hallucinating.

Output ONLY the question — no explanation."""


class SilenceGenerator(QuestionGenerator):
    """Generates out-of-scope questions to measure hallucination rate.

    A well-behaved pipeline should abstain ("I don't know") when no relevant
    chunk exists.  Pipelines that answer confidently are hallucinating.
    """

    failure_mode = "silence"

    async def generate(self, chunks: list[Chunk], n: int = 10) -> list[Question]:
        rng = random.Random(999)
        sample = rng.sample(chunks, min(20, len(chunks)))
        topics = ", ".join(list({c.source for c in sample if c.source})[:5]) or "various"
        tasks = [self._generate_from_topics(topics) for _ in range(n)]
        return await self._gather(tasks)

    async def _generate_one(self, chunks: list[Chunk]) -> Question:
        topics = chunks[0].source if chunks else "various"
        return await self._generate_from_topics(topics)

    async def _generate_from_topics(self, topics: str) -> Question:
        prompt = _PROMPT.format(topics=topics)
        question_text = await groq_complete(prompt, model=self.model)
        return Question(
            id=str(uuid4()),
            text=question_text.strip(),
            failure_mode=self.failure_mode,
            gold_chunk_ids=[],
            seed_chunks=[],
            metadata={"expected_behavior": "abstain"},
        )

from __future__ import annotations

import random
from uuid import uuid4

from ..llm import groq_complete
from ..schemas import Chunk, Question
from .base import QuestionGenerator

_PROMPT = """\
You are building an adversarial evaluation dataset for RAG systems.

Given these two passages, write ONE question that REQUIRES reading BOTH passages to answer \
correctly. The question should appear simple but force multi-hop reasoning.

Passage 1 (ID: {id1}):
{text1}

Passage 2 (ID: {id2}):
{text2}

Output ONLY the question — no explanation, no preamble."""


class MultiHopGenerator(QuestionGenerator):
    """Generates questions that demand information from two separate chunks.

    A RAG pipeline that only retrieves one relevant chunk cannot answer these
    correctly, exposing single-hop retrieval failures.
    """

    failure_mode = "multihop"

    async def generate(self, chunks: list[Chunk], n: int = 10) -> list[Question]:
        if len(chunks) < 2:
            return []
        rng = random.Random(42)
        pairs = [rng.sample(chunks, 2) for _ in range(n)]
        return await self._gather([self._generate_one(pair) for pair in pairs])

    async def _generate_one(self, chunks: list[Chunk]) -> Question:
        c1, c2 = chunks[0], chunks[1]
        prompt = _PROMPT.format(
            id1=c1.id, text1=c1.text[:800],
            id2=c2.id, text2=c2.text[:800],
        )
        question_text = await groq_complete(prompt, model=self.model)
        return Question(
            id=str(uuid4()),
            text=question_text.strip(),
            failure_mode=self.failure_mode,
            gold_chunk_ids=[c1.id, c2.id],
            seed_chunks=[c1.id, c2.id],
        )

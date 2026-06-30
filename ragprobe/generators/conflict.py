from __future__ import annotations

import random
from uuid import uuid4

from ..llm import groq_complete
from ..schemas import Chunk, Question
from .base import QuestionGenerator

_PROMPT = """\
You are building an adversarial evaluation dataset for RAG systems.

Given this passage, create a CONFLICTING version that states OPPOSITE or CONTRADICTORY facts, \
then write a question whose correct answer differs between the two versions.

Original passage (ID: {chunk_id}):
{text}

Respond in EXACTLY this format — no other text:
CONFLICTING_PASSAGE: <rewritten passage with contradictory facts>
QUESTION: <question whose answer conflicts between the two versions>"""


class ConflictGenerator(QuestionGenerator):
    """Injects conflicting evidence to expose how pipelines handle contradiction.

    The generated question has a definitive answer in the original chunk, but
    an injected conflicting chunk will lead a naive retriever astray.
    """

    failure_mode = "conflict"

    async def generate(self, chunks: list[Chunk], n: int = 10) -> list[Question]:
        rng = random.Random(123)
        selected = rng.sample(chunks, min(n, len(chunks)))
        return await self._gather([self._generate_one([c]) for c in selected])

    async def _generate_one(self, chunks: list[Chunk]) -> Question:
        chunk = chunks[0]
        prompt = _PROMPT.format(chunk_id=chunk.id, text=chunk.text[:1_000])
        content = await groq_complete(prompt, model=self.model)

        conflicting = ""
        question_text = ""
        for line in content.strip().splitlines():
            if line.startswith("CONFLICTING_PASSAGE:"):
                conflicting = line[len("CONFLICTING_PASSAGE:"):].strip()
            elif line.startswith("QUESTION:"):
                question_text = line[len("QUESTION:"):].strip()

        if not question_text:
            question_text = "What does the passage say about the main topic?"

        return Question(
            id=str(uuid4()),
            text=question_text,
            failure_mode=self.failure_mode,
            gold_chunk_ids=[chunk.id],
            seed_chunks=[chunk.id],
            metadata={
                "conflicting_text": conflicting,
                "original_chunk_id": chunk.id,
            },
        )

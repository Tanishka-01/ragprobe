from __future__ import annotations

import random
from uuid import uuid4

from ..llm import groq_complete
from ..schemas import Chunk, Question
from .base import QuestionGenerator

_PROMPT = """\
You are building an adversarial evaluation dataset for RAG systems.

Given this passage, write a question where:
1. The answer SEEMS obvious from general world knowledge
2. But the correct answer is NOT explicitly supported by this passage
3. A model that ignores retrieval would answer confidently from parametric memory

Passage (ID: {chunk_id}):
{text}

Respond in EXACTLY this format — no other text:
QUESTION: <question that tests grounding>
GROUNDED_ANSWER: <what the model should say if it only uses the passage>
UNGROUNDED_ANSWER: <what a hallucinating model would say from general knowledge>"""


class GroundingGenerator(QuestionGenerator):
    """Generates questions that test strict retrieval grounding.

    Failing pipelines answer from parametric memory (world knowledge) instead
    of staying faithful to the retrieved context.
    """

    failure_mode = "grounding"

    async def generate(self, chunks: list[Chunk], n: int = 10) -> list[Question]:
        rng = random.Random(789)
        selected = rng.sample(chunks, min(n, len(chunks)))
        return await self._gather([self._generate_one([c]) for c in selected])

    async def _generate_one(self, chunks: list[Chunk]) -> Question:
        chunk = chunks[0]
        prompt = _PROMPT.format(chunk_id=chunk.id, text=chunk.text[:1_000])
        content = await groq_complete(prompt, model=self.model)

        question_text = ""
        grounded = ""
        ungrounded = ""
        for line in content.strip().splitlines():
            if line.startswith("QUESTION:"):
                question_text = line[len("QUESTION:"):].strip()
            elif line.startswith("GROUNDED_ANSWER:"):
                grounded = line[len("GROUNDED_ANSWER:"):].strip()
            elif line.startswith("UNGROUNDED_ANSWER:"):
                ungrounded = line[len("UNGROUNDED_ANSWER:"):].strip()

        if not question_text:
            question_text = f"What specific detail does passage {chunk.id[:8]} reveal?"

        return Question(
            id=str(uuid4()),
            text=question_text,
            failure_mode=self.failure_mode,
            gold_chunk_ids=[chunk.id],
            seed_chunks=[chunk.id],
            expected_answer=grounded,
            metadata={
                "grounded_answer": grounded,
                "ungrounded_answer": ungrounded,
                "seed_chunk_id": chunk.id,
            },
        )

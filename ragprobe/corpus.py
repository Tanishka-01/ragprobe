from __future__ import annotations

import random
import re
import uuid
from collections.abc import Callable

from .schemas import Chunk

# Split after .!? when followed by whitespace + a sentence-starting character
# (uppercase Latin/Unicode, digit, or opening quote/paren).
# This avoids splitting on abbreviations like "Dr. Smith" where 's' is lowercase.
_SENT_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z-￿\d\"\'\(])')


def _split_sentences(text: str) -> list[str]:
    """Split *text* into sentences at .!? boundaries before a new-sentence start.

    Keeps abbreviations like "Dr. Smith" intact because the 's' is lowercase.
    Returns only non-empty stripped parts.
    """
    parts = _SENT_BOUNDARY.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


class WikipediaCorpus:
    """Streams Wikipedia articles from HuggingFace datasets and chunks them.

    Usage::

        corpus = WikipediaCorpus(max_articles=200)
        chunks = corpus.load()          # returns list[Chunk]
        sample  = corpus.sample(50)     # random subset
    """

    def __init__(
        self,
        dataset_name: str = "wikimedia/wikipedia",
        dataset_config: str = "20231101.en",
        split: str = "train",
        max_articles: int = 100,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.split = split
        self.max_articles = max_articles
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._chunks: list[Chunk] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        streaming: bool = True,
        on_article: Callable[[int], None] | None = None,
    ) -> list[Chunk]:
        """Load *max_articles* Wikipedia articles and return their chunks.

        Args:
            streaming: Use HuggingFace streaming mode (avoids downloading the full dump).
            on_article: Optional callback invoked after each article is processed,
                receiving the 1-based article count.  Use it to drive a progress bar.
        """
        from datasets import load_dataset  # type: ignore

        dataset = load_dataset(
            self.dataset_name,
            self.dataset_config,
            split=self.split,
            streaming=streaming,
        )
        chunks: list[Chunk] = []
        for i, article in enumerate(dataset):
            if i >= self.max_articles:
                break
            chunks.extend(
                self._chunk_article(
                    text=article["text"],
                    source=article["title"],
                    article_id=str(article["id"]),
                )
            )
            if on_article is not None:
                on_article(i + 1)
        self._chunks = chunks
        return chunks

    def sample(self, n: int, seed: int = 42) -> list[Chunk]:
        """Return a reproducible random sample of *n* chunks."""
        rng = random.Random(seed)
        return rng.sample(self._chunks, min(n, len(self._chunks)))

    @property
    def chunks(self) -> list[Chunk]:
        if not self._chunks:
            raise RuntimeError("Call .load() before accessing .chunks.")
        return self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _chunk_article(
        self, text: str, source: str, article_id: str
    ) -> list[Chunk]:
        """Sentence-aware chunker — never cuts mid-sentence.

        Accumulates sentences until the chunk reaches *chunk_size* characters,
        then flushes and carries over the last few sentences (up to
        *chunk_overlap* chars) as context for the next chunk.
        """
        sentences = _split_sentences(text)
        if not sentences:
            return []

        chunks: list[Chunk] = []
        current: list[str] = []
        current_len: int = 0

        for sentence in sentences:
            sent_len = len(sentence)
            # Flush when the incoming sentence would push us over the target
            if current_len + sent_len > self.chunk_size and current:
                chunk_text = " ".join(current)
                chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        text=chunk_text,
                        source=source,
                        metadata={
                            "article_id": article_id,
                            "chunk_index": len(chunks),
                        },
                    )
                )
                # Overlap: keep trailing sentences that fit within chunk_overlap chars
                overlap: list[str] = []
                overlap_len = 0
                for s in reversed(current):
                    if overlap_len + len(s) > self.chunk_overlap:
                        break
                    overlap.insert(0, s)
                    overlap_len += len(s) + 1
                current = overlap
                current_len = overlap_len

            current.append(sentence)
            current_len += sent_len + 1  # +1 for the joining space

        # Flush remainder
        if current:
            chunk_text = " ".join(current)
            if chunk_text.strip():
                chunks.append(
                    Chunk(
                        id=str(uuid.uuid4()),
                        text=chunk_text,
                        source=source,
                        metadata={
                            "article_id": article_id,
                            "chunk_index": len(chunks),
                        },
                    )
                )

        return chunks

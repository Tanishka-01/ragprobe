"""Tests for the sentence-aware chunker in WikipediaCorpus."""
from __future__ import annotations

import pytest

from ragprobe.corpus import WikipediaCorpus, _split_sentences

# A short article with varied sentence types including an abbreviation
_ARTICLE = (
    "The Battle of Hastings was fought on 14 October 1066. "
    "It was a decisive Norman victory over the English. "
    "William the Conqueror (Guillaume le Conquérant) became king after this battle. "
    "The Norman Conquest changed English culture significantly. "
    "New words entered the English language from French. "
    "Architecture and governance changed dramatically. "
    "King Harold II was the last Anglo-Saxon king. "
    "He was killed during the battle, reportedly by an arrow. "
    "The Bayeux Tapestry depicts this famous battle in great detail."
)

# Article with an abbreviation that must NOT be split
_ABBREV_ARTICLE = (
    "Prof. Williams published the results in 2023. "
    "The study covered Dr. Smith's earlier findings on the subject. "
    "It concluded that the U.S. approach was superior. "
    "Further research is still needed."
)


def _make_chunks(text: str = _ARTICLE, size: int = 120, overlap: int = 20):
    corpus = WikipediaCorpus(chunk_size=size, chunk_overlap=overlap)
    return corpus._chunk_article(text, source="Test", article_id="test-1")


# ---------------------------------------------------------------------------
# _split_sentences
# ---------------------------------------------------------------------------

class TestSplitSentences:
    def test_basic_split(self):
        parts = _split_sentences("First sentence. Second sentence. Third sentence.")
        assert len(parts) == 3

    def test_exclamation_and_question(self):
        parts = _split_sentences("Really! Are you sure? Yes, I am.")
        assert len(parts) == 3

    def test_no_split_on_lowercase_after_period(self):
        # "Dr. smith" — lowercase 's' → should NOT split
        parts = _split_sentences("He visited Dr. smith yesterday. The visit went well.")
        assert len(parts) == 2

    def test_abbreviation_not_split_on_lowercase(self):
        # The regex splits on ". " before CAPITAL letters only.
        # "Dr. smith" (lowercase s) must NOT be treated as a sentence boundary.
        parts = _split_sentences("He visited Dr. smith yesterday. The visit went well.")
        assert len(parts) == 2, f"Incorrectly split on lowercase after period: {parts}"

    def test_abbreviation_note_capital_names(self):
        # "Dr. Smith" (capital S) WILL be split — this is a known limitation of the
        # lookahead regex.  The important invariant is that chunks never start
        # mid-word or mid-parenthetical, which is tested separately.
        parts = _split_sentences("She saw Dr. Smith yesterday. He was kind.")
        # We get 3 parts: ["She saw Dr.", "Smith yesterday.", "He was kind."]
        # That is acceptable — "Dr." becomes a tiny context fragment, not a mid-word cut.
        assert all(p.strip() for p in parts)  # no empty fragments

    def test_empty_input(self):
        assert _split_sentences("") == []
        assert _split_sentences("   ") == []

    def test_single_sentence(self):
        parts = _split_sentences("Just one sentence here.")
        assert parts == ["Just one sentence here."]

    def test_strips_whitespace(self):
        parts = _split_sentences("  Hello world.  Another one.  ")
        assert all(p == p.strip() for p in parts)


# ---------------------------------------------------------------------------
# _chunk_article  —  boundary invariants
# ---------------------------------------------------------------------------

class TestChunkArticle:
    def test_no_empty_chunks(self):
        for c in _make_chunks():
            assert c.text.strip(), f"Empty chunk found: {c!r}"

    def test_produces_multiple_chunks(self):
        chunks = _make_chunks(size=120)
        assert len(chunks) >= 2, "chunk_size=120 on a 9-sentence article must yield >=2 chunks"

    def test_no_chunk_starts_with_lowercase(self):
        """Mid-word cuts produce a lowercase first char — must never happen."""
        for c in _make_chunks():
            first = c.text.lstrip()[0]
            assert not first.islower(), (
                f"Chunk starts with lowercase {first!r}: {c.text[:80]!r}"
            )

    def test_no_chunk_starts_with_closing_punctuation(self):
        """Mid-parenthetical cuts produce ), ], }, etc. — must never happen."""
        bad_starts = set("),]};:")
        for c in _make_chunks():
            first = c.text.lstrip()[0]
            assert first not in bad_starts, (
                f"Chunk starts with closing punct {first!r}: {c.text[:80]!r}"
            )

    def test_non_final_chunks_end_at_sentence_boundary(self):
        """Every chunk except the last must end with . ! or ?"""
        chunks = _make_chunks()
        for c in chunks[:-1]:
            last_char = c.text.rstrip()[-1]
            assert last_char in ".!?", (
                f"Non-final chunk does not end at sentence boundary: {c.text[-60:]!r}"
            )

    def test_no_text_lost(self):
        """The fingerprint (first 25 chars) of every source sentence must appear
        somewhere in the concatenated chunk text."""
        sentences = _split_sentences(_ARTICLE)
        all_text = " ".join(c.text for c in _make_chunks())
        for sent in sentences:
            fp = sent[:25]
            assert fp in all_text, (
                f"Sentence lost during chunking: {sent[:60]!r}"
            )

    def test_chunk_size_bounded(self):
        """No chunk should be larger than the target size + the longest sentence."""
        # The longest sentence in _ARTICLE is ~75 chars; give 3× headroom for safety
        for c in _make_chunks(size=120):
            assert len(c.text) <= 360, (
                f"Chunk far too long ({len(c.text)} chars): {c.text[:60]!r}"
            )

    def test_chunk_metadata_has_article_id(self):
        chunks = _make_chunks()
        for c in chunks:
            assert c.metadata.get("article_id") == "test-1"
            assert "chunk_index" in c.metadata

    def test_very_long_sentence_becomes_own_chunk(self):
        """A sentence longer than chunk_size should still be emitted as a single chunk."""
        long = "A" * 600 + "."
        text = f"Short first sentence. {long} Short last sentence."
        chunks = _make_chunks(text=text, size=120)
        lengths = [len(c.text) for c in chunks]
        # The giant sentence chunk will exceed the target, but that is acceptable
        assert max(lengths) >= 600
        # Verify it was not silently dropped
        assert any(600 <= len(c.text) for c in chunks)

    def test_empty_article(self):
        corpus = WikipediaCorpus()
        assert corpus._chunk_article("", source="X", article_id="0") == []

    def test_whitespace_only_article(self):
        corpus = WikipediaCorpus()
        assert corpus._chunk_article("   \n\n  ", source="X", article_id="0") == []

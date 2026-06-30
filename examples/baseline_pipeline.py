"""
examples/baseline_pipeline.py
==============================
WikiRAGPipeline — the reference RAG pipeline for RAGProbe.

Stack:
  - Corpus:      data/corpus/wiki_20k.jsonl  (one Chunk JSON per line)
  - Embeddings:  sentence-transformers/all-MiniLM-L6-v2
  - Vector store: ChromaDB (persisted to data/chroma/ by default)
  - Generator:   Groq (llama-3.3-70b-versatile by default via GROQ_MODEL env var)

Quick-start::

    from examples.baseline_pipeline import WikiRAGPipeline
    pipeline = WikiRAGPipeline()
    pipeline.build_index()          # one-time; skips if already indexed
    answer = pipeline.run_sync("What is quantum entanglement?")
    print(answer.answer)
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ragprobe import RAGPipeline
from ragprobe.llm import groq_complete
from ragprobe.schemas import Chunk


class WikiRAGPipeline(RAGPipeline):
    """Production-style RAG pipeline designed for the Wikipedia 20k corpus.

    Two ways to build the index:
    - ``build_index()``              — loads from *corpus_path* JSONL, embeds, persists
    - ``build_index_from_chunks()``  — takes a pre-loaded list[Chunk] (used by smoke_test)

    Both are idempotent: they skip work when ChromaDB already has data unless
    *force=True* is passed.
    """

    name = "wiki-rag"

    _SYSTEM = (
        "Answer using ONLY the provided context. "
        "If the context doesn't contain the answer, say: "
        "'I don't have enough information to answer this.'"
    )

    def __init__(
        self,
        corpus_path: str = "data/corpus/wiki_20k.jsonl",
        chroma_path: str = "data/chroma",
        collection_name: str = "wiki",
        embed_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        llm_model: str | None = None,
        max_tokens: int = 1_024,
        verbose: bool = False,
    ) -> None:
        self.corpus_path = Path(corpus_path)
        self.chroma_path = Path(chroma_path)
        self.collection_name = collection_name
        self._embed_model_name = embed_model
        self.llm_model = llm_model  # None → GROQ_MODEL env var
        self.max_tokens = max_tokens
        self.verbose = verbose

        self._embedder: Any | None = None
        self._collection: Any | None = None

    # ------------------------------------------------------------------
    # Lazy resource initializers
    # ------------------------------------------------------------------

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._embedder = SentenceTransformer(self._embed_model_name)
        return self._embedder

    def _get_collection(self):
        if self._collection is None:
            import chromadb  # type: ignore
            self.chroma_path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_path))
            # hnsw:space=cosine means ChromaDB returns (1 - cosine_similarity) as distance,
            # so score = 1.0 - dist gives true cosine similarity in [0, 1].
            # NOTE: if you have an existing data/chroma/ built without this setting (L2 metric),
            # delete that directory and rebuild — get_or_create_collection ignores the metadata
            # argument for pre-existing collections.
            self._collection = client.get_or_create_collection(
                self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def build_index(
        self,
        force: bool = False,
        progress_callback: Callable[[int], None] | None = None,
    ) -> int:
        """Load corpus from JSONL, embed, and persist to ChromaDB.

        Skips silently if the collection already contains data (unless *force=True*).
        Each line in the JSONL file must be a valid ``Chunk`` JSON object.

        Returns the number of chunks indexed.
        """
        col = self._get_collection()
        if not force and col.count() > 0:
            return col.count()

        if not self.corpus_path.exists():
            raise FileNotFoundError(
                f"Corpus file not found: {self.corpus_path}\n"
                "Generate it first — see README for instructions."
            )

        chunks: list[Chunk] = []
        with self.corpus_path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    chunks.append(Chunk(**json.loads(line)))

        return self.build_index_from_chunks(chunks, force=force, progress_callback=progress_callback)

    def build_index_from_chunks(
        self,
        chunks: list[Chunk],
        force: bool = False,
        progress_callback: Callable[[int], None] | None = None,
    ) -> int:
        """Embed a pre-loaded chunk list and add to ChromaDB.

        Skips silently if the collection already has data (unless *force=True*).
        *progress_callback* is called with the batch size after each batch so
        callers can update a rich Progress bar.

        Returns the number of chunks indexed.
        """
        col = self._get_collection()
        if not force and col.count() > 0:
            return col.count()

        embedder = self._get_embedder()
        batch_size = 256

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]
            embs = embedder.encode(texts, normalize_embeddings=True).tolist()
            # ChromaDB metadata values must be str/int/float/bool
            col.add(
                ids=[c.id for c in batch],
                documents=texts,
                embeddings=embs,
                metadatas=[
                    {"source": c.source, **{k: str(v) for k, v in c.metadata.items()}}
                    for c in batch
                ],
            )
            if progress_callback is not None:
                progress_callback(len(batch))

        return len(chunks)

    # ------------------------------------------------------------------
    # RAGPipeline interface
    # ------------------------------------------------------------------

    async def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        col = self._get_collection()
        emb = self._get_embedder().encode([query], normalize_embeddings=True).tolist()
        res = col.query(query_embeddings=emb, n_results=k)
        chunks = [
            Chunk(id=doc_id, text=doc, score=1.0 - dist)
            for doc_id, doc, dist in zip(
                res["ids"][0], res["documents"][0], res["distances"][0]
            )
        ]
        if self.verbose:
            top_score = f"top_score={chunks[0].score:.3f}" if chunks else "NO CHUNKS"
            print(f"[retrieve] n={len(chunks)} {top_score}  query={query[:80]!r}")
        return chunks

    async def generate(self, query: str, chunks: list[Chunk]) -> str:
        context = "\n\n".join(f"[{i + 1}] {c.text}" for i, c in enumerate(chunks))
        return await groq_complete(
            user_prompt=f"Context:\n{context}\n\nQuestion: {query}",
            system_prompt=self._SYSTEM,
            model=self.llm_model,
            max_tokens=self.max_tokens,
        )

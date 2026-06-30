from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    source: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0


class RAGResponse(BaseModel):
    query: str
    answer: str
    chunks: list[Chunk]
    latency_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Question(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    text: str
    failure_mode: str  # multihop | conflict | silence | nearmiss | grounding
    expected_answer: str | None = None
    gold_chunk_ids: list[str] = Field(default_factory=list)
    seed_chunks: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricScores(BaseModel):
    faithfulness: float = 0.0
    faithfulness_reasoning: str = ""         # step2 reasoning from llm_judge; "" for nli
    faithfulness_context_sufficient: bool | None = None   # None = nli (n/a)
    faithfulness_step1_reasoning: str = ""   # context-inspection finding; "" for nli
    context_precision: float = 0.0
    retrieval_recall_at5: float = 0.0
    retrieval_recall_at10: float = 0.0
    hallucination: bool = False
    consistency: float = 0.0


class EvalResult(BaseModel):
    question: Question
    response: RAGResponse
    scores: MetricScores
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    error: str | None = None


class PipelineStats(BaseModel):
    pipeline_name: str
    total_questions: int
    avg_faithfulness: float
    avg_context_precision: float
    avg_recall_at5: float
    avg_recall_at10: float
    hallucination_rate: float
    avg_consistency: float
    avg_latency_ms: float
    failure_mode_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)


class StressReport(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    pipeline_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    corpus_size: int = 0
    questions: list[Question] = Field(default_factory=list)
    results: list[EvalResult] = Field(default_factory=list)
    stats: PipelineStats | None = None

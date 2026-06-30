from datetime import datetime

import pytest

from ragprobe.schemas import (
    Chunk,
    EvalResult,
    MetricScores,
    PipelineStats,
    Question,
    RAGResponse,
    StressReport,
)


def test_chunk_auto_id():
    c = Chunk(text="hello world")
    assert c.id and len(c.id) == 36  # UUID4


def test_chunk_explicit_id():
    c = Chunk(id="abc", text="test")
    assert c.id == "abc"


def test_chunk_defaults():
    c = Chunk(text="x")
    assert c.score == 0.0
    assert c.metadata == {}
    assert c.source == ""


def test_rag_response():
    r = RAGResponse(query="q", answer="a", chunks=[Chunk(text="ctx")])
    assert r.latency_ms == 0.0
    assert len(r.chunks) == 1


def test_question_auto_id_and_defaults():
    q = Question(text="What?", failure_mode="multihop")
    assert q.id
    assert q.gold_chunk_ids == []
    assert q.expected_answer is None
    assert q.seed_chunks == []


@pytest.mark.parametrize("mode", ["multihop", "conflict", "silence", "nearmiss", "grounding"])
def test_question_failure_modes(mode: str):
    q = Question(text="Test", failure_mode=mode)
    assert q.failure_mode == mode


def test_metric_scores_defaults():
    s = MetricScores()
    assert s.faithfulness == 0.0
    assert s.hallucination is False
    assert s.consistency == 0.0


def test_stress_report_round_trip():
    q = Question(text="Test?", failure_mode="silence")
    r = StressReport(pipeline_name="my-rag", questions=[q])
    assert isinstance(r.timestamp, datetime)

    serialised = r.model_dump_json()
    r2 = StressReport.model_validate_json(serialised)
    assert r2.pipeline_name == "my-rag"
    assert len(r2.questions) == 1
    assert r2.questions[0].failure_mode == "silence"


def test_stress_report_with_stats():
    stats = PipelineStats(
        pipeline_name="p",
        total_questions=10,
        avg_faithfulness=0.8,
        avg_context_precision=0.6,
        avg_recall_at5=0.7,
        avg_recall_at10=0.8,
        hallucination_rate=0.1,
        avg_consistency=0.9,
        avg_latency_ms=150.0,
    )
    r = StressReport(pipeline_name="p", stats=stats)
    assert r.stats.avg_faithfulness == 0.8

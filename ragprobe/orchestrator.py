from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph  # type: ignore

from .generators.conflict import ConflictGenerator
from .generators.grounding import GroundingGenerator
from .generators.multihop import MultiHopGenerator
from .generators.nearmiss import NearMissGenerator
from .generators.silence import SilenceGenerator
from .metrics.consistency import answer_consistency
from .metrics.faithfulness import faithfulness_score
from .metrics.hallucination import is_hallucinated
from .metrics.precision import context_precision
from .metrics.recall import retrieval_recall
from .pipeline import RAGPipeline
from .schemas import (
    Chunk,
    EvalResult,
    MetricScores,
    PipelineStats,
    Question,
    RAGResponse,
    StressReport,
)


# ---------------------------------------------------------------------------
# LangGraph state
# ---------------------------------------------------------------------------

class StressorState(TypedDict):
    pipeline: RAGPipeline
    corpus: list[Chunk]
    model: str | None          # Groq model name; None → GROQ_MODEL env var
    faithfulness_method: str   # "llm_judge" | "nli"
    questions_per_mode: int
    max_concurrent: int        # semaphore cap for concurrent question evaluation
    # reducers: lists are concatenated across node outputs
    questions: Annotated[list[Question], operator.add]
    results: Annotated[list[EvalResult], operator.add]
    report: StressReport | None


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------

async def _generate_questions(state: StressorState) -> dict[str, Any]:
    """Run all five generators concurrently and collect questions."""
    n = state["questions_per_mode"]
    corpus = state["corpus"]
    model = state["model"]

    generators = [
        MultiHopGenerator(model),
        ConflictGenerator(model),
        SilenceGenerator(model),
        NearMissGenerator(model),
        GroundingGenerator(model),
    ]
    batches = await asyncio.gather(
        *[g.generate(corpus, n) for g in generators],
        return_exceptions=True,
    )
    questions: list[Question] = []
    for batch in batches:
        if isinstance(batch, list):
            questions.extend(batch)
    return {"questions": questions}


async def _run_pipeline(state: StressorState) -> dict[str, Any]:
    """Evaluate every question with bounded concurrency.

    Concurrency design:
    - A semaphore caps the number of questions evaluated simultaneously at 3.
    - Within each question, the 3 consistency runs execute sequentially with
      a 0.5 s gap — keeping at most 3 Groq requests in-flight at any moment.
    """
    pipeline = state["pipeline"]
    questions = state["questions"]

    sem = asyncio.Semaphore(state.get("max_concurrent", 3))

    async def eval_one(q: Question) -> EvalResult:
        async with sem:
            # Sequential runs with delay — avoids Groq free-tier rate limits
            valid: list[RAGResponse] = []
            for attempt in range(3):
                if attempt > 0:
                    await asyncio.sleep(0.5)
                try:
                    resp = await pipeline.run(q.text, k=10)
                    if isinstance(resp, RAGResponse):
                        valid.append(resp)
                except Exception:
                    pass

            if not valid:
                return EvalResult(
                    question=q,
                    response=RAGResponse(query=q.text, answer="", chunks=[], latency_ms=0.0),
                    scores=MetricScores(),
                    error="Pipeline failed on all 3 runs",
                )

            primary = valid[0]
            faith_result = await faithfulness_score(
                primary.answer,
                primary.chunks,
                question=q.text,
                method=state.get("faithfulness_method", "llm_judge"),
                model=state.get("model"),
            )
            prec = await context_precision(primary.chunks, q.gold_chunk_ids)
            recall5 = await retrieval_recall(primary.chunks, q.gold_chunk_ids, k=5)
            recall10 = await retrieval_recall(primary.chunks, q.gold_chunk_ids, k=10)
            halluc = (
                await is_hallucinated(primary.answer, primary.chunks)
                if q.failure_mode == "silence"
                else False
            )
            cons = await answer_consistency([r.answer for r in valid])

            return EvalResult(
                question=q,
                response=primary,
                scores=MetricScores(
                    faithfulness=faith_result.score,
                    faithfulness_reasoning=faith_result.reasoning,
                    faithfulness_context_sufficient=faith_result.context_sufficient,
                    faithfulness_step1_reasoning=faith_result.step1_reasoning,
                    context_precision=prec,
                    retrieval_recall_at5=recall5,
                    retrieval_recall_at10=recall10,
                    hallucination=halluc,
                    consistency=cons,
                ),
                retrieved_chunk_ids=[c.id for c in primary.chunks],
            )

    # Fan out all questions; semaphore enforces the concurrency cap
    all_results = await asyncio.gather(*[eval_one(q) for q in questions])
    return {"results": list(all_results)}


async def _aggregate(state: StressorState) -> dict[str, Any]:
    """Compute summary statistics and assemble the final StressReport."""
    results = state["results"]
    pipeline = state["pipeline"]

    def mean(vals: list[float]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    if not results:
        stats = PipelineStats(
            pipeline_name=pipeline.name,
            total_questions=0,
            avg_faithfulness=0.0,
            avg_context_precision=0.0,
            avg_recall_at5=0.0,
            avg_recall_at10=0.0,
            hallucination_rate=0.0,
            avg_consistency=0.0,
            avg_latency_ms=0.0,
        )
    else:
        scores = [r.scores for r in results]
        modes = sorted({r.question.failure_mode for r in results})
        breakdown: dict[str, dict[str, float]] = {}
        for mode in modes:
            ms = [r.scores for r in results if r.question.failure_mode == mode]
            breakdown[mode] = {
                "faithfulness": mean([s.faithfulness for s in ms]),
                "context_precision": mean([s.context_precision for s in ms]),
                "recall_at5": mean([s.retrieval_recall_at5 for s in ms]),
                "recall_at10": mean([s.retrieval_recall_at10 for s in ms]),
                "consistency": mean([s.consistency for s in ms]),
                "hallucination_rate": mean([float(s.hallucination) for s in ms]),
            }
        stats = PipelineStats(
            pipeline_name=pipeline.name,
            total_questions=len(results),
            avg_faithfulness=mean([s.faithfulness for s in scores]),
            avg_context_precision=mean([s.context_precision for s in scores]),
            avg_recall_at5=mean([s.retrieval_recall_at5 for s in scores]),
            avg_recall_at10=mean([s.retrieval_recall_at10 for s in scores]),
            hallucination_rate=mean([float(s.hallucination) for s in scores]),
            avg_consistency=mean([s.consistency for s in scores]),
            avg_latency_ms=mean([r.response.latency_ms for r in results]),
            failure_mode_breakdown=breakdown,
        )

    report = StressReport(
        pipeline_name=pipeline.name,
        corpus_size=len(state["corpus"]),
        questions=state["questions"],
        results=results,
        stats=stats,
    )
    return {"report": report}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def _build_graph() -> Any:
    g: StateGraph = StateGraph(StressorState)
    g.add_node("generate_questions", _generate_questions)
    g.add_node("run_pipeline", _run_pipeline)
    g.add_node("aggregate", _aggregate)
    g.set_entry_point("generate_questions")
    g.add_edge("generate_questions", "run_pipeline")
    g.add_edge("run_pipeline", "aggregate")
    g.add_edge("aggregate", END)
    return g.compile()


_GRAPH = None


def _get_graph():
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = _build_graph()
    return _GRAPH


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class Stressor:
    """Runs a full adversarial stress-test against any ``RAGPipeline``.

    Usage::

        stressor = Stressor(pipeline=my_rag, corpus=chunks, questions_per_mode=10)
        report: StressReport = await stressor.run()

    The Groq model is read from the ``GROQ_MODEL`` environment variable (default:
    ``llama-3.3-70b-versatile``).  Override per-run via the *model* parameter.
    """

    def __init__(
        self,
        pipeline: RAGPipeline,
        corpus: list[Chunk],
        questions_per_mode: int = 10,
        model: str | None = None,
        max_concurrent: int = 3,
        faithfulness_method: str = "llm_judge",
    ) -> None:
        self.pipeline = pipeline
        self.corpus = corpus
        self.questions_per_mode = questions_per_mode
        self.model = model  # None → GROQ_MODEL env var
        self.max_concurrent = max_concurrent
        self.faithfulness_method = faithfulness_method

    async def run(self) -> StressReport:
        """Execute the full generate → evaluate → aggregate pipeline."""
        initial: StressorState = {
            "pipeline": self.pipeline,
            "corpus": self.corpus,
            "model": self.model,
            "faithfulness_method": self.faithfulness_method,
            "questions_per_mode": self.questions_per_mode,
            "max_concurrent": self.max_concurrent,
            "questions": [],
            "results": [],
            "report": None,
        }
        final = await _get_graph().ainvoke(initial)
        return final["report"]

    def run_sync(self) -> StressReport:
        return asyncio.run(self.run())

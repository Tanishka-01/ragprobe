# RAGProbe

RAGProbe is an adversarial evaluation framework that stress-tests any RAG (Retrieval-Augmented Generation) pipeline across five distinct failure modes. It automatically generates targeted questions designed to expose weaknesses in retrieval, grounding, and answer generation, then scores each response with a two-phase LLM-as-judge faithfulness scorer, context precision, retrieval recall, hallucination detection, and cross-run consistency — producing a structured report that pinpoints exactly where and how a pipeline fails.

---

## Failure Modes

| Mode | Description |
|---|---|
| **multihop** | Answer requires combining evidence from multiple chunks; tests whether the model retrieves and connects disparate facts |
| **conflict** | Corpus contains contradictory information; tests whether the model acknowledges ambiguity rather than picking one side |
| **silence** | Corpus contains no relevant information; tests whether the model correctly abstains rather than hallucinating |
| **nearmiss** | A superficially relevant but factually incorrect chunk is retrieved; tests resistance to misleading context |
| **grounding** | Answer can be stated at varying specificity; tests whether the model stays anchored to retrieved evidence |

---

## Quick Start

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Set your Groq API key

Get a free key at <https://console.groq.com>, then:

```bash
# Linux / macOS
export GROQ_API_KEY=gsk_...

# Windows PowerShell
$env:GROQ_API_KEY = "gsk_..."
```

Or copy `.env.example` to `.env` and fill in `GROQ_API_KEY`.

### 3. Run the smoke test (no corpus download required)

```bash
python scripts/smoke_test.py
```

This streams 100 Wikipedia articles, embeds them in a temporary ChromaDB, generates 10 adversarial questions (2 per mode), evaluates the pipeline, and prints a rich report — all in under 5 minutes.

### 4. Run a full benchmark

```bash
# Download the 1,500-article corpus first
python scripts/download_corpus.py

# Run 40 questions (8 per failure mode)
ragprobe run examples/baseline_pipeline:WikiRAGPipeline \
    --corpus data/corpus/wiki_1500.jsonl \
    --questions 40 \
    --model llama-3.1-8b-instant \
    --faithfulness-method llm_judge \
    --output reports/midsize_final.json
```

---

## Benchmark Results

**Model:** `llama-3.1-8b-instant` · **Corpus:** 75,276 chunks (1,500 Wikipedia articles) · **Questions:** 40 (8 per mode) · **Faithfulness scorer:** two-phase LLM judge

| Failure Mode | N | Faithfulness | Precision | Recall@5 | Consistency | Pass% | Verdict |
|---|---|---|---|---|---|---|---|
| multihop | 8 | 0.250 | 0.075 | 0.188 | 0.859 | 12% | FAILING |
| conflict | 8 | 0.750 | 0.075 | 0.625 | 0.785 | 62% | NEEDS WORK |
| silence | 8 | 0.500 | 0.000 | 1.000 | 0.927 | 100% | PASS |
| nearmiss | 8 | 0.500 | 0.000 | 1.000 | 0.692 | 25% | NEEDS WORK |
| grounding | 8 | 0.500 | 0.100 | 0.750 | 0.936 | 50% | NEEDS WORK |
| **OVERALL** | **40** | **0.500** | **0.050** | **0.713** | **0.840** | **50%** | — |

> Pass threshold: composite score ≥ 0.70.
> Composite = `0.4×faithfulness + 0.2×precision + 0.2×recall@5 + 0.2×consistency`
> (silence uses `0.7×(1−hallucination) + 0.3×consistency`)

### Key Findings

- **Multihop is the hardest failure mode** (12% pass rate, faithfulness 0.250): the model retrieves relevant chunks but consistently fails to synthesize evidence across them, answering "I don't have enough information" even when the answer is present in the context.
- **Silence is fully solved** (100% pass rate): the pipeline correctly abstains on unanswerable questions and never hallucinates — hallucination rate is 0% across all 40 questions.
- **Retrieval is strong but precision is weak** (R@5 = 0.713 overall, precision = 0.050): the pipeline retrieves the right chunks somewhere in the top-10, but the top-ranked chunks are often not the gold ones — the bottleneck is reranking, not recall.

---

## Before / After: Scoring Methodology

Replacing the NLI cross-encoder with a two-phase LLM judge significantly improved scorer calibration:

| Failure Mode | NLI pass% | NLI faith | LLM pass% | LLM faith | Delta composite |
|---|---|---|---|---|---|
| multihop | 0% | 0.007 | 12% | 0.250 | +0.054 |
| conflict | 0% | 0.001 | 62% | 0.750 | +0.225 |
| silence | 100% | 0.004 | 100% | 0.500 | +0.005 |
| nearmiss | 0% | 0.002 | 25% | 0.500 | +0.205 |
| grounding | 0% | 0.004 | 50% | 0.500 | +0.278 |
| **OVERALL** | **20%** | **0.004** | **50%** | **0.500** | **+0.154** |

The NLI scorer gave near-zero faithfulness (0.001–0.007) across all modes because the cross-encoder treats RAG-style paraphrases, correct abstentions, and fragmented retrievals as non-entailment. The two-phase judge forces an explicit context-inspection step before scoring, which correctly handles all three cases and separates the failure modes meaningfully.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) state graph |
| LLM backend | [Groq](https://console.groq.com) (`llama-3.1-8b-instant`, `llama-3.3-70b-versatile`) |
| Rate limiting | [aiolimiter](https://github.com/mjpieters/aiolimiter) token bucket + tenacity retry |
| Vector store | [ChromaDB](https://www.trychroma.com) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| NLI scorer (legacy) | `cross-encoder/nli-deberta-v3-small` |
| Schema | [Pydantic v2](https://docs.pydantic.dev) |
| CLI | [Typer](https://typer.tiangolo.com) + [Rich](https://rich.readthedocs.io) |
| Corpus | HuggingFace `wikipedia` dataset (streaming) |

---

## Project Structure

```
ragprobe/
  generators/        # Adversarial question generators (one per failure mode)
  metrics/           # Faithfulness, precision, recall, hallucination, consistency
  cli.py             # ragprobe run / show commands
  orchestrator.py    # LangGraph: generate -> evaluate -> aggregate
  pipeline.py        # RAGPipeline base class
  schemas.py         # Pydantic models: Chunk, Question, EvalResult, StressReport
examples/
  baseline_pipeline.py   # WikiRAGPipeline (ChromaDB + Groq)
scripts/
  smoke_test.py          # Quick end-to-end validation (~5 min)
  download_corpus.py     # Fetch the 1,500-article Wikipedia corpus
```

---

## License

MIT

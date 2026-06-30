# RAGProbe

Adversarial eval framework that stress-tests any RAG pipeline across 5 failure modes.

RAGProbe auto-generates targeted questions from a Wikipedia corpus, runs them through your pipeline, and scores every response across faithfulness, context precision, retrieval recall, hallucination, and consistency — producing a structured report that shows exactly where a pipeline fails.

## Failure Modes

- **multihop** — requires combining evidence across multiple chunks
- **conflict** — corpus contains contradictory information
- **silence** — corpus has no relevant information (should abstain)
- **nearmiss** — superficially relevant but factually incorrect chunk is retrieved
- **grounding** — tests whether the model stays anchored to retrieved evidence

## Setup

```bash
pip install -e .
```

Copy `.env.example` to `.env` and add your Groq API key (free at [console.groq.com](https://console.groq.com)):

```
GROQ_API_KEY=gsk_...
```

## Usage

```bash
# Quick smoke test (~5 min, no corpus download needed)
python scripts/smoke_test.py

# Full benchmark
python scripts/download_corpus.py
ragprobe run examples/baseline_pipeline:WikiRAGPipeline \
    --corpus data/corpus/wiki_1500.jsonl \
    --questions 40 \
    --output reports/results.json
```

## Tech Stack

- **Orchestration:** LangGraph
- **LLM backend:** Groq
- **Vector store:** ChromaDB
- **CLI:** Typer + Rich

## License

MIT

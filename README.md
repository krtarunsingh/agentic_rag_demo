# Agentic RAG Demo (Pro Edition) — LangGraph + LlamaIndex + Hybrid + Rerankers + Critic + Traces

**Production-leaning Agentic RAG** with clean control flow, hybrid retrieval, reranking, answer validation,
a critic loop, and JSONL traces that make evaluation and observability easy.

## Features
- **LangGraph** orchestration (plan → retrieve → rerank → answer → critic → loop)
- **LlamaIndex + FAISS** local semantic index (HuggingFace BGE embeddings)
- **Hybrid search**: Dense (embeddings) + BM25 with **RRF fusion**
- **Rerankers**: **Cohere Rerank 3.5** (if key exists) or **local BGE Reranker** fallback
- **Answer schema**: Pydantic validation with citations + confidence
- **Critic**: continue/stop decision; easy swap with LLM-as-judge
- **Tracing**: structured **JSONL** logs for loops, scores, and decisions
- **Tests**: unit + offline integration test (no API keys required)
- **Makefile** + **Dockerfile** + **pyproject** (formatting & pytest config)

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env   # (optional) add your LLM + Cohere keys
python build_index.py --data_dir ./data/docs --storage_dir ./storage

python run.py --question "How does hybrid search + reranking improve RAG?" --max_loops 2
```

**Flags/Env** (see `app/config.py` for defaults):
- `LLM_MODEL` — e.g., `openai/gpt-4o-mini`, `groq/llama-3.1-70b-versatile`
- `EMB_MODEL` — e.g., `BAAI/bge-base-en-v1.5`
- `COHERE_API_KEY` — if set, uses Cohere Rerank 3.5
- `K_DENSE`, `K_BM25`, `K_FINAL` — candidate sizes
- `USE_RRF=1` and `RRF_K=60.0`
- `LOCAL_TEST_MODE=1` — ensures tests run without external services

## Tests

```bash
pytest
```

What we verify:
- Planner splits complex questions into subgoals
- RRF fusion ranking logic
- Full offline pipeline runs (no API keys) and yields non-empty answer & citations

## Architecture (ASCII)

```
[ Planner ] → [ Retriever (Dense+BM25+RRF) ] → [ Reranker (Cohere/BGE) ] → [ Answerer ]
                                                               ↓
                                                           [ Critic ]
                                                               ↓
                                                   continue? yes→ Retrieve ... / no→ done
```

## Extending
- Swap `heuristic_plan` with an LLM planner.
- Add Web/SQL/KG tools inside `retrieval.py` (emit type in candidate metadata; the rest is plug-in).
- Replace critic with LLM-as-judge using the same `ranked` context; log decisions in `traces`.

## Troubleshooting
- **Model downloads**: the first run of embeddings/reranker will download models from HF. Cache them.
- **No keys**: the pipeline still runs; answerer uses extractive fallback, reranker uses local BGE or naive sort.
- **Performance**: cap `K_FINAL` to keep reranker fast; parallelize calls if you add external tools.

## License
MIT

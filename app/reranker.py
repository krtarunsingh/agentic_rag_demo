from __future__ import annotations
import os
from typing import List, Dict, Any
from app.utils.logging_utils import info
from app.config import SETTINGS

def _cohere_rerank(query: str, docs: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    import cohere
    client = cohere.Client(SETTINGS.cohere_api_key)
    passages = [d["text"][:3000] for d in docs]
    res = client.rerank(model="rerank-3.5", query=query, documents=passages, top_n=min(top_k, len(passages)))
    ranked = []
    for r in res.results:
        ranked.append({"text": passages[r.index], "score": float(r.relevance_score), "source": docs[r.index].get("source","unknown")})
    return ranked

def _bge_rerank(query: str, docs: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    from FlagEmbedding import FlagReranker
    try:
        reranker = FlagReranker('BAAI/bge-reranker-base', use_fp16=True)
    except Exception as e:
        info(f"BGE model load error: {e}. Falling back to naive score sort.")
        return sorted(docs, key=lambda x: x.get("score", 0.0), reverse=True)[:top_k]
    pairs = [[query, d["text"][:4096]] for d in docs]
    scores = reranker.compute_score(pairs, normalize=True)
    scored = [{"text": d["text"], "score": float(s), "source": d.get("source","unknown")} for s, d in zip(scores, docs)]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]

def rerank_step(state):
    q = state.get("question", "")
    cands = state.get("candidates", [])
    if not cands:
        state["ranked"] = []
        return state
    try:
        if SETTINGS.cohere_api_key:
            ranked = _cohere_rerank(q, cands, SETTINGS.k_final)
            info("Reranker: Cohere Rerank 3.5")
        else:
            ranked = _bge_rerank(q, cands, SETTINGS.k_final)
            info("Reranker: Local BGE Reranker")
    except Exception as e:
        info(f"Reranker error ({e}); fallback to dense score sort")
        ranked = sorted(cands, key=lambda x: x.get("score", 0.0), reverse=True)[:SETTINGS.k_final]
    state["ranked"] = ranked
    return state

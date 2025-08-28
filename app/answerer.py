from __future__ import annotations
import os
from typing import List, Dict, Any
from app.utils.logging_utils import info
from app.utils.text_utils import truncate
from app.answer_schema import AnswerOutput
from app.config import SETTINGS
from litellm import completion

def _format_context(docs: List[Dict[str, Any]]) -> str:
    blocks = []
    for i, d in enumerate(docs, 1):
        src = d.get("source", "unknown")
        blocks.append(f"[{i}] ({src})\n{truncate(d['text'], 1200)}")
    return "\n\n".join(blocks)

def _llm_answer(question: str, contexts: List[Dict[str, Any]]) -> str:
    prompt = f"""You are a precise RAG answerer. Answer the question using ONLY the provided context.
- Cite sources in-line as [1], [2], ... matching the order below.
- If information is insufficient, explicitly say so.
- Be concise but complete.

Question: {question}

Context:
{_format_context(contexts)}
"""
    try:
        resp = completion(model=SETTINGS.llm_model, messages=[{"role":"user","content": prompt}], temperature=0.2, max_tokens=700)
        return resp.choices[0].message["content"]
    except Exception as e:
        info(f"LLM generation failed ({e}); using extractive fallback.")
        combined = "\n".join([d["text"][:500] for d in contexts])
        return f"Based on the retrieved context, here is a concise answer:\n\n{truncate(combined, 900)}\n\n(Citations: {[i+1 for i in range(len(contexts))]})"

def answer_step(state):
    ranked = state.get("ranked", [])[:4]
    if not ranked:
        state["answer"] = "No relevant context found."
        state["citations"] = []
        return state
    raw = _llm_answer(state.get("question",""), ranked)
    citations = [r.get("source","unknown") for r in ranked]
    try:
        # Assign heuristic confidence = 0.8 if we had at least 3 contexts; else 0.6
        conf = 0.8 if len(ranked) >= 3 else 0.6
        out = AnswerOutput(answer_markdown=raw, citations=citations, confidence=conf)
        state["answer"] = out.answer_markdown
        state["citations"] = out.citations
        state.setdefault("scores", {})["self_confidence"] = out.confidence
    except Exception as e:
        info(f"Answer validation failed: {e}")
        state["answer"] = raw
        state["citations"] = citations
    return state

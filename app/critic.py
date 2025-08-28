from __future__ import annotations
from typing import List, Dict, Any
from app.utils.logging_utils import info

RUBRIC = {
    "faithfulness": "Does the answer stay within the provided context?",
    "sufficiency": "Is there enough evidence in the top-4 passages to answer confidently?",
}

def _heuristic_critic(answer: str, ranked: List[Dict[str, Any]]) -> Dict[str, float]:
    score = 0.0
    if len(answer) > 120: score += 0.4
    if "insufficient" not in answer.lower() and "no relevant" not in answer.lower(): score += 0.3
    if len(ranked) >= 3: score += 0.3
    return {"confidence": round(score, 2)}

def critic_step(state):
    ranked = state.get("ranked", [])
    answer = state.get("answer", "")
    metrics = _heuristic_critic(answer, ranked)
    conf = metrics["confidence"]
    loop = int(state.get("loop_count", 0))
    continue_search = conf < 0.75 and loop < 2
    info(f"Critic confidence={conf:.2f} | continue_search={continue_search}")
    state.setdefault("scores", {})["critic_confidence"] = conf
    state["continue_search"] = continue_search
    return state

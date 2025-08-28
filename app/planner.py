import os
from typing import List
from app.utils.logging_utils import info

def heuristic_plan(question: str) -> List[str]:
    """Split a complex question into sub-goals.
    Heuristic only (simple separators). Swap with an LLM planner for richer plans.
    """
    cues = [",", " and ", " & ", ";", " vs ", " versus "]
    q = question.strip()
    for c in cues:
        q = q.replace(c, "|")
    parts = [p.strip() for p in q.split("|") if p.strip()]
    return parts[:4] or [question]

def plan_step(state):
    question = state.get("question", "")
    subgoals = heuristic_plan(question)
    info(f"Planner produced {len(subgoals)} subgoal(s): {subgoals}")
    state["subgoals"] = subgoals
    return state

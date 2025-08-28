from typing import List, Dict, Any, Optional, TypedDict

class AgentState(TypedDict, total=False):
    question: str
    subgoals: List[str]
    candidates: List[Dict[str, Any]]   # retrieved docs before rerank
    ranked: List[Dict[str, Any]]       # after rerank
    answer: str
    citations: List[str]
    scores: Dict[str, Any]
    logs: List[str]
    loop_count: int
    continue_search: bool

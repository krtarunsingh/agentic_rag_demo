from __future__ import annotations
from typing import Any, Dict
from langgraph.graph import StateGraph, END
from app.state import AgentState
from app.planner import plan_step
from app.retrieval import retrieve_step, HybridRetriever
from app.reranker import rerank_step
from app.answerer import answer_step
from app.critic import critic_step

def build_graph() -> StateGraph:
    g = StateGraph(AgentState)
    g.add_node("plan", plan_step)
    g.add_node("retrieve", retrieve_step)
    g.add_node("rerank", rerank_step)
    g.add_node("answer", answer_step)
    g.add_node("critic", critic_step)

    g.add_edge("plan", "retrieve")
    g.add_edge("retrieve", "rerank")
    g.add_edge("rerank", "answer")
    g.add_edge("answer", "critic")

    def should_continue(state: Dict[str, Any]) -> str:
        if state.get("continue_search"):
            # increment loop counter when we continue
            state["loop_count"] = int(state.get("loop_count", 0)) + 1
            return "retrieve"
        return END

    g.add_conditional_edges("critic", should_continue, {"retrieve": "retrieve", END: END})
    g.set_entry_point("plan")
    return g

def inject_services(state: Dict[str, Any], retriever: HybridRetriever) -> Dict[str, Any]:
    state["_retriever"] = retriever
    return state

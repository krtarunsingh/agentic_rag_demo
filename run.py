from __future__ import annotations
import argparse
from app.graph import build_graph, inject_services
from app.retrieval import HybridRetriever
from app.utils.logging_utils import info, md
from app.utils.tracing import JSONLTracer
from app.config import SETTINGS

def main(question: str, max_loops: int = 2, storage_dir: str | None = None, data_dir: str | None = None):
    tracer = JSONLTracer(SETTINGS.traces_path)
    retriever = HybridRetriever(storage_dir=storage_dir or SETTINGS.storage_dir, data_dir=data_dir or SETTINGS.data_dir)
    graph = build_graph()
    app = graph.compile()

    state = {"question": question, "loop_count": 0, "logs": []}
    for i in range(max_loops):
        state = inject_services(state, retriever)
        tracer.emit("loop_start", {"i": i, "question": state["question"]})
        state = app.invoke(state)
        tracer.emit("loop_end", {"i": i, "continue_search": state.get("continue_search", False), "scores": state.get("scores", {})})
        if not state.get("continue_search"):
            break

    info("=== FINAL ANSWER ===")
    md(state.get("answer", ""))
    info(f"Citations: {state.get('citations', [])}")
    info(f"Traces written to {SETTINGS.traces_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run Agentic RAG pipeline.")
    ap.add_argument("--question", required=True, help="User question to answer.")
    ap.add_argument("--max_loops", type=int, default=2, help="Max iterations of retrieve→rerank→answer cycles.")
    ap.add_argument("--storage_dir", default=None, help="Override index storage dir.")
    ap.add_argument("--data_dir", default=None, help="Override data dir.")
    args = ap.parse_args()
    main(args.question, args.max_loops, args.storage_dir, args.data_dir)

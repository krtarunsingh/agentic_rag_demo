import os
os.environ["LOCAL_TEST_MODE"] = "1"
from app.graph import build_graph, inject_services
from app.retrieval import HybridRetriever

def test_pipeline_runs_offline(tmp_path):
    # Build a temporary retriever pointing to sample storage/data (assumes user ran build_index.py)
    retriever = HybridRetriever(storage_dir="./storage", data_dir="./data/docs")
    graph = build_graph()
    app = graph.compile()
    state = {"question":"What is reranking, and why is it useful in RAG?", "loop_count":0}
    state = inject_services(state, retriever)
    out = app.invoke(state)
    assert isinstance(out.get("answer", ""), str)
    assert len(out.get("answer","")) > 0
    assert isinstance(out.get("citations", []), list)

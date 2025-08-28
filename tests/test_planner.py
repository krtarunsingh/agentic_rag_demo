from app.planner import heuristic_plan

def test_heuristic_plan_splits():
    q = "Compare hybrid search vs dense search, and include reranking tips"
    parts = heuristic_plan(q)
    assert len(parts) >= 2
    assert any("hybrid" in p.lower() for p in parts)

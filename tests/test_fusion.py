from app.utils.fusion import reciprocal_rank_fusion

def test_rrf_fusion_simple():
    dense = [{"text":"A","source":"a", "score":1.0},
             {"text":"B","source":"b", "score":0.9}]
    sparse = [{"text":"B","source":"b", "score":3.0},
              {"text":"C","source":"c", "score":2.0}]
    fused = reciprocal_rank_fusion(dense, sparse, k=60.0)
    # B should be near top due to presence in both lists
    assert fused[0]["text"] in {"B", "A"}
    assert any(x["text"]=="C" for x in fused)

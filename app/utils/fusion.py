from __future__ import annotations
from typing import List, Dict, Any
import math

def reciprocal_rank_fusion(dense: List[Dict[str, Any]], sparse: List[Dict[str, Any]], k: float = 60.0) -> List[Dict[str, Any]]:
    # Build id space by index
    # We key by (source, hash(text)) to simulate a unique ID
    def _key(x): return (x.get("source",""), hash(x.get("text","")))

    ranks: Dict[Any, float] = {}
    def _accumulate(arr, weight=1.0):
        for rank, item in enumerate(arr, 1):
            key = _key(item)
            ranks[key] = ranks.get(key, 0.0) + weight * (1.0 / (k + rank))

    _accumulate(dense, 1.0)
    _accumulate(sparse, 1.0)

    # Merge items while preserving a representative item per key
    pool: Dict[Any, Dict[str, Any]] = {}
    for arr in (dense, sparse):
        for item in arr:
            key = _key(item)
            if key not in pool:
                pool[key] = item.copy()

    # Score and sort
    fused = []
    for key, item in pool.items():
        fused.append({**item, "fused_score": ranks.get(key, 0.0)})
    fused.sort(key=lambda x: x["fused_score"], reverse=True)
    return fused

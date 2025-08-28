from __future__ import annotations
import os, glob
from typing import List, Dict, Any
from app.utils.logging_utils import info
from app.utils.text_utils import dedup_passages
from app.utils.fusion import reciprocal_rank_fusion
from app.config import SETTINGS

from llama_index.core import VectorStoreIndex, StorageContext, load_index_from_storage
from rank_bm25 import BM25Okapi

class HybridRetriever:
    """Hybrid retriever (dense via LlamaIndex + sparse BM25) with RRF fusion."""
    def __init__(self, storage_dir: str | None = None, data_dir: str | None = None):
        self.storage_dir = storage_dir or SETTINGS.storage_dir
        self.data_dir = data_dir or SETTINGS.data_dir

        # Load vector index
        self.index = load_index_from_storage(StorageContext.from_defaults(persist_dir=self.storage_dir))

        # Build BM25 corpus
        self.paths = sorted(glob.glob(os.path.join(self.data_dir, "*.*")))
        self.raw_texts = []
        for p in self.paths:
            with open(p, "r", encoding="utf-8") as f:
                self.raw_texts.append(f.read())
        tokenized = [t.lower().split() for t in self.raw_texts]
        self.bm25 = BM25Okapi(tokenized)

    def _dense_retrieve(self, query: str, k_dense: int) -> List[Dict[str, Any]]:
        engine = self.index.as_query_engine(similarity_top_k=k_dense, response_mode="no_text")
        resp = engine.query(query)
        out = []
        for m in resp.source_nodes:
            out.append({
                "text": m.node.get_content(),
                "score": float(m.score or 0.0),
                "source": m.node.metadata.get("file_path", "unknown"),
                "kind": "dense"
            })
        return out

    def _bm25_retrieve(self, query: str, k_bm25: int) -> List[Dict[str, Any]]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        items = [{"text": txt, "score": float(s), "source": path, "kind": "bm25"}
                 for txt, s, path in zip(self.raw_texts, scores, self.paths)]
        items.sort(key=lambda x: x["score"], reverse=True)
        return items[:k_bm25]

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        dense = self._dense_retrieve(query, SETTINGS.k_dense)
        sparse = self._bm25_retrieve(query, SETTINGS.k_bm25)
        fused = reciprocal_rank_fusion(dense, sparse, k=SETTINGS.rrf_k) if SETTINGS.use_rrf else (dense + sparse)
        fused = dedup_passages(fused)
        info(f"HybridRetriever fused={len(fused)} (dense={len(dense)}, sparse={len(sparse)})")
        return fused

def retrieve_step(state):
    retriever: HybridRetriever = state.get("_retriever")
    subgoals = state.get("subgoals", []) or [state.get("question", "")]
    all_cands = []
    for sub in subgoals:
        all_cands.extend(retriever.retrieve(sub))
    # Dedup again across subgoals
    state["candidates"] = dedup_passages(all_cands)
    return state

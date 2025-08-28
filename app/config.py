from __future__ import annotations
import os
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseModel):
    # Models & Providers
    llm_model: str = Field(default=os.environ.get("LLM_MODEL", "openai/gpt-4o-mini"))
    emb_model: str = Field(default=os.environ.get("EMB_MODEL", "BAAI/bge-base-en-v1.5"))
    cohere_api_key: str | None = os.environ.get("COHERE_API_KEY")

    # Paths
    data_dir: str = Field(default=os.environ.get("DATA_DIR", "./data/docs"))
    storage_dir: str = Field(default=os.environ.get("STORAGE_DIR", "./storage"))
    traces_path: str = Field(default=os.environ.get("TRACES_PATH", "./traces/traces.jsonl"))

    # Retrieval
    k_dense: int = Field(default=int(os.environ.get("K_DENSE", "8")))
    k_bm25: int = Field(default=int(os.environ.get("K_BM25", "8")))
    k_final: int = Field(default=int(os.environ.get("K_FINAL", "6")))

    # Fusion
    rrf_k: float = Field(default=float(os.environ.get("RRF_K", "60.0")))  # RRF constant
    use_rrf: bool = Field(default=os.environ.get("USE_RRF", "1") == "1")

    # Runtime
    local_test_mode: bool = Field(default=os.environ.get("LOCAL_TEST_MODE", "0") == "1")

SETTINGS = Settings()

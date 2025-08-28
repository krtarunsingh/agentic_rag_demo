from __future__ import annotations
import re
from typing import List, Dict, Any

def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def dedup_passages(passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    uniq = []
    for p in passages:
        key = (hash(p.get("text","")), p.get("source",""))
        if key not in seen:
            seen.add(key)
            uniq.append(p)
    return uniq

def truncate(text: str, limit: int = 1200) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + "..."

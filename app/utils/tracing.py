import os, orjson, time
from typing import Any, Dict

class JSONLTracer:
    def __init__(self, path: str = "./traces/traces.jsonl"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def emit(self, event: str, payload: Dict[str, Any]):
        rec = {
            "ts": time.time(),
            "event": event,
            "payload": payload,
        }
        with open(self.path, "ab") as f:
            f.write(orjson.dumps(rec) + b"\n")

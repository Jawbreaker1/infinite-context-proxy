\
    import os, json, time, threading
    from typing import Any, Dict

    class ProxyLogger:
        def __init__(self, path: str = "./logs/proxy.log", level: str = "INFO"):
            self.path = path
            self.level = level.upper()
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self._lock = threading.Lock()

        def log_event(self, event: str, payload: Dict[str, Any]):
            rec = {
                "ts": time.time(),
                "level": self.level,
                "event": event,
                **payload
            }
            line = json.dumps(rec, ensure_ascii=False)
            with self._lock:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")

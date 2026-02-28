from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict
import yaml, time, json

@dataclass
class Config:
    raw: Dict[str, Any]

    @property
    def db(self) -> Dict[str, Any]:
        return self.raw.get("db", {})

    @property
    def table(self) -> str:
        return self.raw.get("table", "candles")

    @property
    def filters(self) -> Dict[str, Any]:
        return self.raw.get("filters", {})

    @property
    def columns(self) -> Dict[str, str]:
        return self.raw.get("columns", {})

    @property
    def stream(self) -> Dict[str, Any]:
        return self.raw.get("stream", {})

    @property
    def analysis(self) -> Dict[str, Any]:
        return self.raw.get("analysis", {})

def load_config(path: str) -> Config:
    p = Path(path)
    return Config(raw=yaml.safe_load(p.read_text(encoding="utf-8")))

def now_ts() -> float:
    return time.time()

def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

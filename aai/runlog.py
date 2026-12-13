"""Append-only log of every step. One JSON object per line in log.jsonl.

Every step records: what it did (step), why, its inputs, its outputs, and,
if an AI model was used, the exact prompt and response.
"""
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


def to_jsonable(obj):
    """Turn numpy / pandas values into plain JSON values. NaN becomes null."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if math.isnan(value) or math.isinf(value) else value
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)  # Timestamp, Period, Path, anything else


def read_log(path):
    """Read log.jsonl into a list of dicts."""
    path = Path(path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


class RunLog:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "log.jsonl"
        self._next_id = len(read_log(self.path)) + 1

    def add(self, step, why, inputs=None, outputs=None, ai=None):
        """Write one log entry and return its id."""
        entry = {
            "id": self._next_id,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": step,
            "why": why,
            "inputs": inputs or {},
            "outputs": outputs or {},
            "ai": ai,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(to_jsonable(entry)) + "\n")
        self._next_id += 1
        return entry["id"]

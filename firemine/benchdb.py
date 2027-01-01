"""Measured benchmark results at <data>/bench.json (see bench.py for the record layout)."""
from __future__ import annotations

import os

from .jsonstore import JsonStore

SCHEMA_VERSION = 1


class BenchDB:
    def __init__(self, data_dir: str):
        self._store = JsonStore(os.path.join(data_dir, "bench.json"), SCHEMA_VERSION, {"records": []}, good=True)

    def add(self, record: dict) -> None:
        with self._store.update() as data:
            data["records"].append(record)

    def records(self) -> list:
        """Newest first."""
        return sorted(self._store.read()["records"], key=lambda r: r.get("created_at", 0), reverse=True)

    def latest(self, model_id: str, engine: str, hardware_key: str, suite: str):
        """The newest record of `suite` with a decode speed for this model, engine and machine. A later
        measurement (after a rebuild, an update or a changed option) replaces the earlier ones."""
        matching = [r for r in self._store.read()["records"]
                    if r.get("model_id") == model_id and r.get("engine") == engine and r.get("suite") == suite
                    and r.get("hardware_key") == hardware_key and _decode_median(r) is not None]
        return max(matching, key=lambda r: r.get("created_at", 0)) if matching else None


def _decode_median(record: dict):
    return ((record.get("summary") or {}).get("decode_tok_s") or {}).get("median")


def summarize(record: dict) -> dict:
    """The part of a record the matrix shows next to the estimate."""
    summary = record.get("summary") or {}
    return {"record_id": record.get("id"), "created_at": record.get("created_at"),
            "suite": record.get("suite"), "decode_tok_s": summary.get("decode_tok_s"),
            "ttft_ms": summary.get("ttft_ms"), "basis": "measured"}

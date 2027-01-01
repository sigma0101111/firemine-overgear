"""The record files of the judge: each record is a line of JSON and then the raw values (`n` numbers, float32, or float64 when "dt" is "f8"). judge_tool.cpp and reference.py write them, compare.py reads them."""
import json

import numpy as np


def write(handle, meta, values):
    values = np.ascontiguousarray(values)
    dt = "f8" if values.dtype == np.float64 else "f4"
    handle.write(json.dumps(dict(meta, n=int(values.size), dt=dt), separators=(",", ":")).encode() + b"\n")
    handle.write(values.astype("<" + dt).tobytes())


def read(path):
    """Yield (meta, flat values) in the order they were written."""
    with open(path, "rb") as handle:
        while line := handle.readline():
            meta = json.loads(line)
            dt = np.dtype("<" + meta.get("dt", "f4"))
            yield meta, np.frombuffer(handle.read(meta["n"] * dt.itemsize), dtype=dt)

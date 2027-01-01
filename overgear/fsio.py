"""Whole-file writes for the files that series and jobs keep: SERIES.json, progress.json, RESULT.json, job files (JSON), and a code job's TASK.md (text). Their reading, and the sha256 of a
file."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile


def read_json(path: str):
    """What a JSON file holds. OSError when it cannot be read, ValueError when it is not JSON: the caller says what the file is."""
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str, data) -> None:
    """`write_text` of the JSON of `data` (indented, a newline at the end); `data` that JSON cannot hold is a TypeError before the file is touched."""
    write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def write_text(path: str, text: str) -> None:
    """Whole file or nothing: the text is written to a temporary file in the same directory, synced, then os.replace'd over `path`. A reader
    sees the old file or the new one, never half of it."""
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".write.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def sha256_of(path: str) -> str:
    """The sha256 of a file's bytes, read a piece at a time: a model's file is larger than the memory."""
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

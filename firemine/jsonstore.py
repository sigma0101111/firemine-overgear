"""Versioned JSON documents with atomic writes and a cross-process lock.

Writes go to a temporary file in the same directory, are fsynced and then renamed over the
target, so a reader never sees a partial file. Read-modify-write cycles hold an flock on a
sidecar lock file, so the CLI and a running launcher can both change the same document.

A power-off can still leave a file cut in the middle, empty or full of zeros. The files that the launcher cannot work
without have a last good copy beside them (`keep_good`), which `firemine serve` puts back (`recover`).
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import stat
import tempfile
import threading
import time


class StoreError(ValueError):
    pass


@contextlib.contextmanager
def beside(path: str, data: bytes, mode: int):
    """The name of a temporary file in the folder of `path`, with `mode`, whose `data` is on the disk: ready to be moved over
    `path`. Removed at the end when it was not moved."""
    handle, temporary = tempfile.mkstemp(prefix=".tmp-", dir=os.path.dirname(path))
    try:
        with os.fdopen(handle, "wb") as stream:
            os.fchmod(stream.fileno(), mode)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        yield temporary
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def _read(path: str) -> bytes | None:
    try:
        with open(path, "rb") as stream:
            return stream.read()
    except OSError:
        return None


def _is_object(data: bytes | None) -> bool:
    """Whether `data` is a JSON object, whatever its schema version."""
    try:
        return data is not None and isinstance(json.loads(data.decode("utf-8")), dict)
    except ValueError:
        return False


def _mode(path: str) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def keep_good(path: str) -> None:
    """Make `<path>.good`, the last good copy, with the bytes and the mode of the file, when that is a JSON object and the copy is
    not the same already. It never raises: what it follows, a write or a start of the launcher, went well without it."""
    copy = path + ".good"
    with contextlib.suppress(OSError):
        data = _read(path)
        if _is_object(data) and (_read(copy) != data or _mode(copy) != _mode(path)):
            with beside(copy, data, _mode(path)) as fresh:
                os.replace(fresh, copy)


def recover(path: str) -> dict | None:
    """Put the last good copy in the place of a file that is no JSON object any more. The broken file stays, as
    `<path>.broken-<YYYYMMDD-HHMMSS>`, and so does the copy: `{"file", "broken", "copy_at"}`, `copy_at` being the time of the copy.
    None, with nothing touched, when there is no file, when it is an object (one of another schema version is not broken: its data
    may be newer than the copy's) and when no copy is one: the error of whoever reads the file then stands.

    At every moment the file is there, broken or whole: a launcher that finds none begins with an empty document. Of a symlink, the
    file that it names is replaced."""
    good = path + ".good"

    def look() -> tuple | None:
        data, copy = _read(path), _read(good)
        return None if data is None or _is_object(data) or not _is_object(copy) else (data, copy)

    if look() is None:  # as at nearly every start: no lock file is made for it
        return None
    with open(path + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        found = look()
        if found is None:
            return None
        data, copy = found
        broken, real, copy_at = path + time.strftime(".broken-%Y%m%d-%H%M%S"), os.path.realpath(path), os.stat(good).st_mtime
        with beside(broken, data, _mode(path)) as kept, beside(real, copy, _mode(good)) as fresh:
            if _read(path) != data:  # a text editor, which waits for no lock, was in the middle of saving it
                return None
            os.replace(kept, broken)
            os.replace(fresh, real)
    return {"file": path, "broken": broken, "copy_at": copy_at}


class JsonStore:
    def __init__(self, path: str, schema_version: int, empty: dict, good: bool = False):
        self.path = path
        self.schema_version = schema_version
        self.good = good  # every write ends with `keep_good`
        self._empty = empty
        self._thread_lock = threading.Lock()

    def read(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as stream:
                data = json.load(stream)
        except FileNotFoundError:
            return self._fresh()
        except ValueError as error:
            raise StoreError("%s is not valid JSON: %s" % (self.path, error)) from error
        if not isinstance(data, dict) or data.get("schema_version") != self.schema_version:
            raise StoreError("%s has schema_version %r; this launcher reads %d"
                             % (self.path, data.get("schema_version") if isinstance(data, dict) else None,
                                self.schema_version))
        return data

    @contextlib.contextmanager
    def update(self):
        """Yield the document for changes; it is written back when the block exits normally."""
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self._thread_lock, open(self.path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                data = self.read()
                yield data
                self._write(data)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _fresh(self) -> dict:
        return {"schema_version": self.schema_version, **json.loads(json.dumps(self._empty))}

    def _write(self, data: dict) -> None:
        with beside(self.path, (json.dumps(data, indent=1, sort_keys=True) + "\n").encode("utf-8"), 0o600) as fresh:
            os.replace(fresh, self.path)
        if self.good:
            keep_good(self.path)

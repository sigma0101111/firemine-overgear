"""The Hugging Face client of the install phases: search, a repository's files at a pinned revision, its card, the header of a file that stays there, and a checked
resumable download.

Only `https://huggingface.co` is spoken to (the API, the `resolve` downloads and the `raw` card), with no token and no cookie: every request sends
`User-Agent: overgear` and nothing else of its own but `Range`. Every function takes `base_url` so that a test points it at a server on loopback.

A repository is read at one commit: `revision` gives its `sha`, and `files`, `card_text`, `header` and `download` are all asked at that `sha`, so what `find` listed is
what `fetch` downloads even when the repository moves in between.

`download` writes `<dest>.part` and renames it only when the file is whole and its sha256 is the one the repository lists. A transfer that breaks off (a reset
connection, a timeout, a stream that ends before the last byte, a request that cannot connect) is resumed by `download` itself from the part's size with a `Range`
request, after a pause of 2 s that doubles at each try up to 60 s, until `DOWNLOAD_TRIES` (8) requests in all have been made; only then it raises HfError, with the
part left where it is, and a later call (a kill, a reboot or this error) resumes it the same way. An HTTP error status (a 404, a 403) is not a broken transfer: it
raises at once. It never writes over a file: a `dest` that is there and is not the listed file is refused before anything is written (`check_destination`). A part
that is larger than the file, or a server that ignores `Range` (it answers 200, not 206), starts the file again from zero instead of appending. The sha256 is always
computed over the whole file in one pass after the last byte, so a resumed part is never trusted.
"""

from __future__ import annotations

import argparse
import http.client
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable

from firemine.gguf import GgufError, GgufFile, read_header
from overgear.fsio import sha256_of as _sha256_of

BASE_URL = "https://huggingface.co"
USER_AGENT = "overgear"
TIMEOUT_S = 60.0
BLOCK_BYTES = 8 * 2**20
# What `header` asks for first, twice as much each time that the header is longer than that, and the most that it asks for.
HEADER_FIRST_BYTES, HEADER_MAX_BYTES = 2**20, 64 * 2**20
# A long download says where it is at every GiB, so that the log of a background `fetch` shows it is alive.
PROGRESS_BYTES = 2**30
# A download is refused when the destination's file system would have less than this free after it (a rule of the plan, not of the launcher).
FREE_FLOOR_BYTES = 60 * 2**30
# A download that breaks off resumes itself: `DOWNLOAD_TRIES` requests in all, with a pause before each new one that starts at `PAUSE_FIRST_S` and doubles up to `PAUSE_MAX_S`.
DOWNLOAD_TRIES = 8
PAUSE_FIRST_S = 2.0
PAUSE_MAX_S = 60.0
_sleep = time.sleep  # the tests replace it, so that the pauses are not waited for

REPOSITORY = re.compile(r"\w[\w.-]*/[\w.-]+", re.ASCII)  # the id of a repository, `<owner>/<name>`
_MADE_FROM = re.compile(r"base_model:(quantized|finetune|adapter|merge):(%s)" % REPOSITORY.pattern, re.ASCII)
_NEXT_LINK = re.compile(r'<([^>]*)>[^,]*?;\s*rel="?next"?')
_RANGE_START = re.compile(r"bytes\s+(\d+)-")


class HfError(RuntimeError):
    """A request that failed (`status` is its HTTP status, None when there was none), a download that did not check, or a floor that a download would pass."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _quote(text: str) -> str:
    return urllib.parse.quote(text, safe="/")


def _open(url: str, headers: dict | None = None):
    """The open response of a GET (the caller closes it). An HTTP error status, a connection that fails and a timeout are an HfError with the URL."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})})
    try:
        return urllib.request.urlopen(request, timeout=TIMEOUT_S)
    except urllib.error.HTTPError as error:  # before URLError, which it is a subclass of
        error.close()
        raise HfError("%s: HTTP %d %s" % (url, error.code, error.reason), error.code) from error
    except (OSError, http.client.HTTPException) as error:
        raise HfError("%s: %s" % (url, error)) from error


def _read(url: str) -> tuple:
    """(body bytes, the response's headers) of a GET."""
    with _open(url) as response:
        try:
            return response.read(), response.headers
        except (OSError, http.client.HTTPException) as error:
            raise HfError("%s: %s" % (url, error)) from error


def _json(url: str) -> tuple:
    """(the JSON of a GET, the response's headers)."""
    body, headers = _read(url)
    try:
        return json.loads(body), headers
    except ValueError as error:
        raise HfError("%s: the answer is not JSON" % url) from error


def base_url(text: str) -> str:
    """The hidden `--base-url` of the commands that read the site: huggingface.co itself or a server on this machine; nothing else is spoken to."""
    if text.rstrip("/") != BASE_URL and urllib.parse.urlsplit(text).hostname not in ("127.0.0.1", "localhost", "::1"):
        raise argparse.ArgumentTypeError("%r is not %s or a server on loopback: nothing else is spoken to" % (text, BASE_URL))
    return text


def search(query: str, limit: int = 50, gguf: bool = True, base_url: str = BASE_URL) -> list[dict]:
    """The repositories whose name matches `query`, most downloaded first, as the API orders them: `[{"id", "downloads", "likes", "tags", "last_modified"}]`. With `gguf` (the
    default) only the repositories the Hub tags `gguf`, which are those that hold a GGUF file; with `gguf` False the filter is left out, which a search for checkpoints needs
    (a safetensors repository is never tagged `gguf`). The listing may not carry `lastModified`: `last_modified` is then None."""
    query_string = urllib.parse.urlencode({"search": query, **({"filter": "gguf"} if gguf else {}), "sort": "downloads", "direction": -1, "limit": limit})
    payload, _ = _json("%s/api/models?%s" % (base_url.rstrip("/"), query_string))
    if not isinstance(payload, list):
        raise HfError("the search for %r did not answer a list" % query)
    return [{"id": item.get("id") or item["modelId"], "downloads": item.get("downloads") or 0, "likes": item.get("likes") or 0, "tags": item.get("tags") or [],
             "last_modified": item.get("lastModified")} for item in payload]


def shelf(query: str | None, limit: int = 100, base_url: str = BASE_URL, base: str | None = None) -> list[dict]:
    """The repositories whose name matches `query`, or whose card names the repository `base` as what they were made from, of any format, most downloaded first, with what their listing says they are for: `[{"id", "downloads", "tags", "last_modified", "library" (the name of the library that the
    card declares or the site guessed, None when there is none), "files" (the names of the files)}]`. One request."""
    fields = ("downloads", "lastModified", "library_name", "siblings", "tags")
    query_string = urllib.parse.urlencode([("filter", "base_model:" + base) if base else ("search", query), ("sort", "downloads"), ("direction", -1), ("limit", limit), *(("expand[]", field) for field in fields)])
    payload, _ = _json("%s/api/models?%s" % (base_url.rstrip("/"), query_string))
    if not isinstance(payload, list):
        raise HfError("the search for %r did not answer a list" % (base or query))
    return [{"id": item["id"], "downloads": item.get("downloads") or 0, "tags": item.get("tags") or [], "last_modified": item.get("lastModified"), "library": item.get("library_name"),
             "files": [each["rfilename"] for each in item.get("siblings") or []]} for item in payload]


def cards(words: str, base_url: str = BASE_URL) -> list[str]:
    """The ids of the repositories whose cards have `words` in their text, each once, in the order of the site: the first page of its search in the text of the files (20 entries, each a file of a repository).
    An answer that is no such list is an HfError with the status of that answer, 200: the address is another one now, and no waiting mends it."""
    body, _ = _read("%s/api/search/full-text?%s" % (base_url.rstrip("/"), urllib.parse.urlencode({"q": words, "type": "model"})))
    try:
        return list(dict.fromkeys("%s/%s" % (entry["repoOwner"], entry["repoName"]) for entry in json.loads(body)["hits"]))
    except (KeyError, TypeError, ValueError):
        raise HfError("the search of the cards for %r did not answer a list of repositories" % words, 200) from None


def revision(repo: str, base_url: str = BASE_URL) -> dict:
    """`{"repo", "sha", "tags", "card", "last_modified"}` of a repository: `repo` is its name of now (a repository that was renamed is answered for under its old name too); `sha` is the
    commit that every later call pins; `card` is the card's metadata (`cardData`, `{}` when the repository has none); `last_modified` is None when the answer has no date."""
    payload, _ = _json("%s/api/models/%s" % (base_url.rstrip("/"), _quote(repo)))
    if not isinstance(payload, dict) or not payload.get("sha"):
        raise HfError("%s: the answer has no commit sha" % repo)
    return {"repo": payload.get("id") or repo, "sha": payload["sha"], "tags": payload.get("tags") or [], "card": payload.get("cardData") or {}, "last_modified": payload.get("lastModified")}


def made_from(tags: list) -> tuple[str, str] | None:
    """What a repository was made from, by its tags (`base_model:<relation>:<id>`), which the answer of a search has too: `(id, relation)`, the relation one of `quantized`, `finetune`, `adapter` and `merge`. None when
    the tags name no repository, or more than one."""
    named = {found[2]: found[1] for tag in tags if isinstance(tag, str) and (found := _MADE_FROM.fullmatch(tag))}
    return next(iter(named.items())) if len(named) == 1 else None


def _next_page(headers, base_url: str, current: str) -> str | None:
    """The URL of the next page a `Link: <...>; rel="next"` header names, None when there is none. A link outside `base_url` is an error: nothing but the
    one host is spoken to."""
    link = headers.get("Link")
    found = _NEXT_LINK.search(link) if link else None
    if not found:
        return None
    url = urllib.parse.urljoin(current, found.group(1))
    if not url.startswith(base_url.rstrip("/") + "/"):
        raise HfError("%s: the next page is at %s, outside %s" % (current, url, base_url))
    return url


def files(repo: str, sha: str, base_url: str = BASE_URL) -> list[dict]:
    """Every file of a repository at a commit, as `[{"path", "size", "sha256"}]`, directories left out. `sha256` is the file's LFS object id, None for a
    file that is not in LFS. The listing is paged: the `Link` header's next page is followed until there is none."""
    base_url = base_url.rstrip("/")
    url, seen, listed = "%s/api/models/%s/tree/%s?recursive=true" % (base_url, _quote(repo), sha), set(), []
    while url:
        if url in seen:
            raise HfError("%s: the pages of the listing loop" % url)
        seen.add(url)
        payload, headers = _json(url)
        if not isinstance(payload, list):
            raise HfError("%s: the answer is not a list" % url)
        for entry in payload:
            if entry.get("type") == "file":
                lfs = entry.get("lfs") or {}
                size = entry["size"] if entry.get("size") is not None else lfs.get("size")
                listed.append({"path": entry["path"], "size": size, "sha256": lfs.get("oid")})
        url = _next_page(headers, base_url, url)
    return listed


def card_text(repo: str, sha: str, base_url: str = BASE_URL) -> str:
    """The text of the repository's `README.md` at a commit, `""` when it has none."""
    url = "%s/%s/raw/%s/README.md" % (base_url.rstrip("/"), _quote(repo), sha)
    try:
        body, _ = _read(url)
    except HfError as error:
        if error.status == 404:
            return ""
        raise
    return body.decode("utf-8", errors="replace")


def header(repo: str, sha: str, path: str, size: int, base_url: str = BASE_URL) -> GgufFile:
    """The header of the GGUF file `path`, of `size` bytes, of a repository at a commit, without the file: its first `HEADER_FIRST_BYTES`, and twice as many while the header is longer, up to `HEADER_MAX_BYTES`.
    No more than was asked for is ever read, also from a server that ignores `Range` and sends the whole file. Its `path` is `<repo>/<path>`. A GgufError for what is no GGUF header, or a longer one; HfError for
    a request that fails or breaks off, which says nothing of the file."""
    url, name = "%s/%s/resolve/%s/%s" % (base_url.rstrip("/"), _quote(repo), sha, _quote(path)), "%s/%s" % (repo, path)
    count = HEADER_FIRST_BYTES
    while True:
        with _open(url, {"Range": "bytes=0-%d" % (count - 1)}) as response:
            try:
                first = response.read(count)
            except (OSError, http.client.HTTPException) as error:
                raise HfError("%s: %s" % (url, error)) from error
        if len(first) < min(count, size):
            raise HfError("%s: %d of %d bytes arrived" % (url, len(first), min(count, size)))
        try:
            return read_header(io.BytesIO(first), size, name)
        except GgufError as error:
            if error.code != "gguf_truncated" or count >= min(size, HEADER_MAX_BYTES):
                raise
        count *= 2


def _part_of(url: str, begin: int, count: int) -> bytes:
    """`count` bytes of a file that stays there, from `begin`: no more is read of a server that sends the whole file instead of the range. HfError when the file ends before."""
    with _open(url, {"Range": "bytes=%d-%d" % (begin, begin + count - 1)}) as response:
        try:
            if response.status != 206:
                response.read(begin)
            found = response.read(count)
        except (OSError, http.client.HTTPException) as error:
            raise HfError("%s: %s" % (url, error)) from error
    if len(found) < count:
        raise HfError("%s: the file ends at %d bytes, inside its header" % (url, begin + len(found)))
    return found


def tensors(repo: str, sha: str, path: str, size: int, base_url: str = BASE_URL) -> dict[str, list]:
    """`{name: [dtype, shape]}` of the safetensors file `path`, which has `size` bytes, without its weights: two range requests, one for the length of the header and one for the header."""
    url = "%s/%s/resolve/%s/%s" % (base_url.rstrip("/"), _quote(repo), sha, _quote(path))
    length = int.from_bytes(_part_of(url, 0, 8), "little")
    if not 0 < length <= min(size - 8, HEADER_MAX_BYTES):
        raise HfError("%s: it is no safetensors file, or its header is longer than %d bytes" % (url, HEADER_MAX_BYTES))
    try:
        found = {name: [str(entry["dtype"]), [int(axis) for axis in entry["shape"]]] for name, entry in json.loads(_part_of(url, 8, length)).items() if name != "__metadata__"}
    except (ValueError, TypeError, KeyError, AttributeError):
        raise HfError("%s: the header of the file cannot be read" % url) from None
    return found


def free_floor_check(dest_dir: str, need_bytes: int, floor_bytes: int = FREE_FLOOR_BYTES) -> None:
    """Refuse a download of `need_bytes` into `dest_dir` (which may not exist yet: its nearest existing parent's file system is read) that would leave the
    file system with less than `floor_bytes` free."""
    probe = os.path.abspath(dest_dir)
    while not os.path.exists(probe):
        probe = os.path.dirname(probe)
    free_after = shutil.disk_usage(probe).free - need_bytes
    if free_after < floor_bytes:
        raise HfError("%s: %.1f GiB free after the download, under the floor of %g GiB (%.1f GiB to download)"
                      % (dest_dir, free_after / 2**30, floor_bytes / 2**30, need_bytes / 2**30))


def check_destination(dest: str, size: int, sha256: str | None, what: str) -> bool:
    """Whether `dest` already is the file: True when it is a regular file of `size` bytes and, when `sha256` is given, of that sha256 (the whole file is hashed in one
    pass); False when nothing is at `dest`. Anything else there (a file of another size or sha256, a directory, a broken link) is an HfError that says what it is and
    that it is not replaced: a download only ever creates a file, it never writes over one, and a model file is deleted only by the user's press on its name. `what` names the file
    the repository lists (for the message)."""
    if not os.path.lexists(dest):
        return False
    if not os.path.isfile(dest):
        found = "not a regular file"
    elif os.path.getsize(dest) != size:
        found = "%d bytes (the repository lists %d)" % (os.path.getsize(dest), size)
    elif sha256 is not None and _sha256_of(dest) != sha256.lower():
        found = "of the listed size but of another sha256 (the repository lists %s)" % sha256.lower()
    else:
        return True
    raise HfError("%s exists and is %s, so it is not %s: it is not replaced; move it away (a model file is deleted only by the user's press on its name)" % (dest, found, what))


def _start(url: str, offset: int, note: Callable[[str], None]) -> tuple:
    """(the open response to read the file from, the offset it starts at). With a part of `offset` bytes the request asks for the rest (`Range`); a server that
    answers 200 (it ignores `Range`), a 206 that does not start at `offset` and a 416 start the file from zero."""
    if offset:
        try:
            response = _open(url, {"Range": "bytes=%d-" % offset})
        except HfError as error:
            if error.status != 416:
                raise
            note("the server refused to resume at %d bytes: starting again from zero" % offset)
        else:
            started = _RANGE_START.match(response.headers.get("Content-Range") or "")
            if response.status == 206 and started and int(started.group(1)) == offset:
                return response, offset
            if response.status == 200:
                note("the server ignores Range: starting again from zero")
                return response, 0
            response.close()
            note("the server answered %d for a resume at %d bytes: starting again from zero" % (response.status, offset))
    return _open(url), 0


def _size(path: str) -> int:
    return os.path.getsize(path) if os.path.exists(path) else 0


def _attempt(url: str, label: str, part: str, size: int, note: Callable[[str], None]) -> str | None:
    """One request for what the part still lacks, read into the part until the stream ends. None when the stream was read to its end (the part may still be short: the
    caller measures it), else why the transfer broke off: a request that could not connect or a read that failed (a status that is an HTTP error is an HfError, as it is
    for `_start`). A part that cannot be written (a full disk) is an HfError at once: another request would not mend it."""
    try:
        response, offset = _start(url, _size(part), note)
    except HfError as error:
        if error.status is not None:
            raise
        return str(error.__cause__ or error) or type(error).__name__
    note("%s: %s at %.1f of %.1f GiB" % (label, "resuming" if offset else "downloading", offset / 2**30, size / 2**30))
    written, reported = offset, offset // PROGRESS_BYTES
    try:
        with response, open(part, "ab" if offset else "wb") as out:
            while written <= size:
                try:
                    block = response.read(BLOCK_BYTES)
                except (OSError, http.client.HTTPException) as error:
                    return str(error) or type(error).__name__
                if not block:
                    break
                out.write(block)
                written += len(block)
                if written // PROGRESS_BYTES > reported:
                    reported = written // PROGRESS_BYTES
                    note("%s: %.1f of %.1f GiB" % (label, written / 2**30, size / 2**30))
            out.flush()
            os.fsync(out.fileno())
    except OSError as error:
        raise HfError("%s: %s cannot be written: %s" % (url, part, error)) from error
    return None


def download(repo: str, sha: str, path: str, size: int, sha256: str | None, dest: str, base_url: str = BASE_URL, note: Callable[[str], None] = print) -> str:
    """Download `path` of `repo` at commit `sha` to the file `dest`, through `dest + ".part"`, and return `dest`.

    A file at `dest` that already has the size and the sha256 is returned untouched; any other file there is an HfError before anything is written (`check_destination`:
    the rename at the end would replace it). A `.part` smaller than `size` is resumed with a Range request; a larger one,
    or a server that does not resume, starts the file again from zero. A transfer that breaks off (`_attempt`: a read or a connection that fails, a stream that ends
    short) is resumed from the part's size after a pause (`PAUSE_FIRST_S` doubled at each try, at most `PAUSE_MAX_S`, one `note` line for each), up to `DOWNLOAD_TRIES`
    requests in all: every try counts, whether or not it made progress. After the last one the part stays and HfError says how many tries were made. At the last
    byte the size and (when `sha256` is given) the sha256 of the whole file are checked before the rename: a file that is too large or whose sha256 differs removes the
    `.part` and raises HfError."""
    label = "%s/%s" % (repo, path)
    if check_destination(dest, size, sha256, "%s of %s at %s" % (path, repo, sha)):
        note("%s: already downloaded and checked" % label)
        return dest
    part = dest + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    if _size(part) > size:
        note("%s: the part is larger than the file (%d > %d bytes): starting again from zero" % (label, _size(part), size))
        os.unlink(part)
    url = "%s/%s/resolve/%s/%s" % (base_url.rstrip("/"), _quote(repo), sha, _quote(path))
    pause = PAUSE_FIRST_S
    for attempt in range(1, DOWNLOAD_TRIES + 1):
        if _size(part) >= size:
            break
        why = _attempt(url, label, part, size, note) or "the stream ended early"
        got = _size(part)
        if got >= size:
            break
        if attempt == DOWNLOAD_TRIES:
            raise HfError("%s: the download broke off at %d of %d bytes (%s) and %d tries did not finish it; the part stays, run it again to resume"
                          % (url, got, size, why, DOWNLOAD_TRIES))
        note("%s: broke off at %d of %d bytes (%s); resuming in %g s, try %d of %d" % (url, got, size, why, pause, attempt + 1, DOWNLOAD_TRIES))
        _sleep(pause)
        pause = min(pause * 2, PAUSE_MAX_S)
    if not os.path.exists(part):  # a file of no bytes
        open(part, "wb").close()
    got = os.path.getsize(part)
    if got > size:
        os.unlink(part)
        raise HfError("%s: %d bytes arrived for a file of %d: the part is removed" % (url, got, size))
    if sha256 is not None:
        found = _sha256_of(part)
        if found != sha256.lower():
            os.unlink(part)
            raise HfError("%s: the sha256 is %s, not the %s the repository lists: the part is removed" % (url, found, sha256))
    os.replace(part, dest)
    note("%s: done, %.1f GiB%s" % (label, size / 2**30, ", sha256 checked" if sha256 is not None else ""))
    return dest

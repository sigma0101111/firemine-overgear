"""A server on loopback that speaks as much of huggingface.co as `overgear.hf` uses, for the tests of the client (`test_hf.py`) and of `find` and `fetch`
(`test_find.py`). Nothing leaves the machine."""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import json
import re
import socket
import struct
import threading
import urllib.parse

SHA = "0123456789abcdef0123456789abcdef01234567"
REPO = "someone/Model-GGUF"


class FakeHf:
    """A server on loopback that speaks as much of huggingface.co as the client uses, and records every request as (path with query, lower-cased headers).

    `api` maps an API path (no query) to a JSON payload, or to a function of the query dict that returns (status, headers, payload); `cards` maps a repository
    path to the text of its README.md; `blobs` maps `<repo>/resolve/<sha>/<file>` to bytes. As the real site does, `resolve` answers a redirect to a second path
    (`/cdn/...`) which serves the bytes, so a Range request is tested across a redirect. `honour_range` False makes the server ignore `Range` (200, the whole file);
    `by_words` True makes the search give, as the real site does, only the repositories whose id holds every word of the query;
    `cuts` is a list with one entry for each of the next requests that serve bytes: the server sends only that many bytes of the body and hangs up (with a reset of
    the connection when `reset` is True, as a peer that dies does, with a plain close otherwise); once the list is empty every body is whole."""

    def __init__(self):
        self.requests = []
        self.listing = []  # what the search answers: the repositories `add_repo` published, in that order (`filter=gguf` and `limit` honoured)
        self.hits = []  # what the search in the text of the cards answers: the ids of repositories
        self.api, self.cards, self.blobs = {"/api/models": self.search, "/api/search/full-text": self.full_text}, {}, {}
        self.honour_range, self.by_words, self.cuts, self.reset = True, False, [], False
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                parsed = urllib.parse.urlsplit(self.path)
                headers = {key.lower(): value for key, value in self.headers.items()}
                outer.requests.append((self.path, headers))
                path = urllib.parse.unquote(parsed.path)
                if path in outer.api:
                    answer = outer.api[path]
                    status, extra, payload = answer(urllib.parse.parse_qs(parsed.query)) if callable(answer) else (200, {}, answer)
                    return self.send(status, json.dumps(payload).encode(), extra)
                if path.startswith("/cdn/"):
                    if path[len("/cdn/"):] in outer.blobs:
                        with contextlib.suppress(ConnectionError):  # a client that has read what it wanted hangs up
                            self.send_blob(outer.blobs[path[len("/cdn/"):]], headers.get("range"))
                        return
                    return self.send(404, b"not here")
                if "/resolve/" in path:
                    return self.send(302, b"", {"Location": "/cdn" + parsed.path})
                for card_path, text in outer.cards.items():
                    if path == card_path:
                        return self.send(200, text.encode())
                self.send(404, b"not here")

            def send(self, status, body, extra=None):
                self.send_response(status)
                for key, value in (extra or {}).items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def send_blob(self, blob, range_header):
                status, extra, body = 200, {}, blob
                if range_header and outer.honour_range:
                    first, last = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header).groups()
                    body = blob[int(first):int(last) + 1 if last else None]
                    status, extra = 206, {"Content-Range": "bytes %s-%d/%d" % (first, int(first) + len(body) - 1, len(blob))}
                if not outer.cuts:
                    return self.send(status, body, extra)
                cut = outer.cuts.pop(0)
                self.send_response(status)
                for key, value in extra.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body[:cut])
                self.wfile.flush()
                if outer.reset:  # closing a socket with a zero linger time sends a reset, not a FIN
                    self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    self.connection.close()
                self.close_connection = True

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()

    def search(self, query: dict) -> tuple:
        """The search's answer. As the real Hub does, `filter=gguf` keeps only the repositories tagged `gguf`, which `add_repo` gives to those that hold a GGUF file. The words of the query count
        with `by_words` alone. `filter=base_model:<repo>` keeps those that were made from it."""
        words = re.split(r"[-_\s]+", query["search"][0].lower()) if self.by_words and "search" in query else []
        found = [item for item in self.listing if all(tag in item["tags"] for tag in query.get("filter", [])) and all(word in item["id"].lower() for word in words)]
        return 200, {}, found[:int((query.get("limit") or ["1000"])[0])]

    def full_text(self, query: dict) -> tuple:
        """The answer of the search in the text of the cards: an entry for each of `hits`, with the keys of the real one that name its repository and its file."""
        entries = [{"name": repo, "repoOwner": repo.split("/")[0], "repoName": repo.split("/")[1], "type": "model", "isReadmeFile": True, "fileName": "README.md"} for repo in self.hits]
        return 200, {}, {"estimatedTotalHits": len(entries), "hits": entries}

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def paths(self) -> list:
        return [path for path, _ in self.requests]

    def add_repo(self, repo: str, sha: str, files: dict, tags=(), card: dict | None = None, downloads: int = 0, modified: str | None = None, library: str | None = None) -> None:
        """Publish a repository at commit `sha`: `files` maps a path to its bytes. It is in the search's answer, `/api/models/<repo>` gives its commit, its tags and
        (with `card`) its metadata, the tree lists every file (the `.gguf` ones in LFS, with the sha256 of their bytes), `resolve` serves the bytes and `raw` the text of
        its `README.md`. The tag `gguf` is only on a repository with a `.gguf` file, as on the real Hub: a search with `filter=gguf` does not find the others. What its card names as `base_model`
        is in its tags with the relation, as there: the card's `base_model_relation`, else `merge` for more than one, `quantized` for GGUF files and `finetune`. `modified` is the date of its last
        change, in its own answer and in the listing that asks for it (`expand[]`), as the names of the files and `library`, what the site says that reads them."""
        gguf, named = any(path.endswith(".gguf") for path in files), (card or {}).get("base_model") or []
        named = [named] if isinstance(named, str) else named
        relation = (card or {}).get("base_model_relation") or ("merge" if len(named) > 1 else "quantized" if gguf else "finetune")
        tags = [*(["gguf"] if gguf else []), *tags, *(tag for base in named for tag in ("base_model:" + base, "base_model:%s:%s" % (relation, base)))]
        self.listing.append({"id": repo, "downloads": downloads, "likes": 0, "tags": tags, "library_name": library, "siblings": [{"rfilename": path} for path in files], **({"lastModified": modified} if modified else {})})
        self.api["/api/models/" + repo] = {"id": repo, "sha": sha, "tags": tags, **({"lastModified": modified} if modified else {}), **({"cardData": card} if card else {})}
        self.api["/api/models/%s/tree/%s" % (repo, sha)] = [
            {"type": "file", "path": path, "size": len(content), "oid": "git-" + hashlib.sha256(path.encode()).hexdigest()[:8],
             **({"lfs": {"oid": hashlib.sha256(content).hexdigest(), "size": len(content)}} if path.endswith(".gguf") else {})}
            for path, content in files.items()]
        for path, content in files.items():
            self.blobs["%s/resolve/%s/%s" % (repo, sha, path)] = content
        if "README.md" in files:
            self.cards["/%s/raw/%s/README.md" % (repo, sha)] = files["README.md"].decode()

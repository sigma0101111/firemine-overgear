"""A stand-in for upstream's Python server on top of the strata-q4 engine, for the numerics of overgear (tests/overgear/test_numerics.py).

The numerics start the arm's server as the launcher does (`<python> <server.py> --engine strata --config <run config> --port P ...`), so this file is
the `python` of the adapter: its first argument is `server.py`, which it ignores like every argument it does not know but `--port` and `--config`. It
reads the run config's `args` (the engine's flags) and `env` (the engine's variables, which the real server hands to the engine), appends them as one JSON
line to the file the test names in `FAKE_STRATA_CALLS`, listens on --port at once and answers `GET /health` as Strata's server does
(`{"service": "strata", "loaded": true}`) and `POST /v1/chat/completions` (not streamed) with a greedy answer of `max_tokens` tokens and `usage`.

It honours the engine's measurement switches the way `engine/src/program/generate.cpp` and `engine/src/core/verify.cpp` of the strata-q4 checkout (v0.2.26, and v0.2.31 the same) define them:

- the prompt ids are `tokenize(render(messages))`, and a request is keyed by the FNV-1a 64 of its ids (`1469598103934665603`, prime `1099511628211`, 16 hex digits);
- `STRATA_DUMP_TOKENS_DIR=<dir>`: a request that is not forced writes `<dir>/<key>.txt`, its tokens as `id,id,...` and a newline;
- `STRATA_FOLLOW_DIR=<dir>`: a request whose `<dir>/<key>.txt` exists is forced with it (the answer is those tokens), and, with `STRATA_FOLLOW_LOGPOS=<file>`, appends one
  row for each forced token: `pos`, forced token, its logprob, argmax, its logprob, `1` when they are the same, the logprob of the extra id, the forced token's
  logprob without the extra id (tab separated, `%lld %d %.9f %lld %.9f %d %.9f %.9f`), then, with `STRATA_LOGPOS_TOPK=K`, `\\t<id>:<logprob>` (`%.6f`) for the K most likely
  ids, most likely first. `pos` is the position of the input token of the row: the last prompt token for the first forced token (`prompt tokens - 1`), then one more
  for each token.

The distribution at a position is a function of the key and of the position alone: 24 ids with logprobs that fall by 0.6 each, moved by `FAKE_SHIFT` (a number in the
run config's `env`: the amount each logprob is moved, a different amount for each id, so the argmax can change) and by `FAKE_NOISE` (the same, with a seed that is the number of
starts this test has made: two starts of one arm differ). With neither, two starts give the same rows. Other variables of `env`:

- `FAKE_NAN_EXTRA=1`: the logprob of the extra id is printed as `nan`, as the engine prints it when the id is not in the vocabulary;
- `FAKE_NO_ROWS=1`: the forced answer is given and no row is written (a build with no STRATA_FOLLOW_LOGPOS);
- `FAKE_MERGED=<n>`: n rows of the prompt (positions `prompt tokens - 1 - n` and up, targets the prompt's own next tokens) come first, as a merged first window writes them;
- `FAKE_TRAILING=<n>`: after the rows of the forced tokens it also writes, for each prompt, between 0 and n rows for positions past the forced text, with the target -1 (`fol_tg[i] = -1`
  in `generate.cpp`), as many as `(the prompt's key + the number of starts so far) % (n + 1)`, so two starts of one arm write other counts (the real `window_logprobs` skips
  a target outside the vocabulary, `verify.cpp`: this is the build that does not);
- `FAKE_SLOTS=<n>`: at start the engine says `[strata] filling the GPU's expert cache (<n> experts, 14.69 GiB of VRAM) ...` to stdout (the arm keeps it in `engine.log`), as the
  real one does when it fills the cache with what the free VRAM allows; without it the line is not printed;
- `FAKE_DIE=1`: the process exits with status 3 at the first request, and so does the start whose number is the test process's `FAKE_STRATA_DIE_AT` (the first start is 0).

Every request is logged to stdout as `REQUEST <the JSON body>`, which the arm keeps in `engine.log`.
"""
import argparse
import json
import math
import os
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--config", required=True)
ARGS = parser.parse_known_args()[0]
with open(ARGS.config, encoding="utf-8") as stream:
    CONFIG = json.load(stream)
ENV = CONFIG.get("env", {})
CALLS = os.environ.get("FAKE_STRATA_CALLS")
STARTS = 0
if CALLS:
    if os.path.exists(CALLS):
        with open(CALLS, encoding="utf-8") as stream:
            STARTS = sum(1 for _ in stream)
    with open(CALLS, "a", encoding="utf-8") as stream:
        stream.write(json.dumps({"args": CONFIG.get("args", []), "env": ENV, "argv": sys.argv[1:]}) + "\n")
if CONFIG.get("log"):
    open(CONFIG["log"], "a", encoding="utf-8").close()
if ENV.get("FAKE_SLOTS"):
    print("[strata] filling the GPU's expert cache (%s experts, 14.69 GiB of VRAM) ..." % ENV["FAKE_SLOTS"], flush=True)
COUNT = [0]
WIDTH = 24


def render(messages):
    return "".join("<%s>%s<end>" % (message["role"], message["content"]) for message in messages) + "<assistant>"


def tokenize(text):
    return [1] + [100 + zlib.crc32(word.encode("utf-8")) % 50000 for word in text.split()]


def key_of(ids):
    """The FNV-1a 64 of the prompt ids, as the engine keys the token files."""
    h = 1469598103934665603
    for token in ids:
        h ^= token
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def number(name):
    return float(ENV.get(name, 0) or 0)


def distribution(key, index):
    """[(id, logprob)] of the 24 most likely ids at continuation index `index` of the prompt `key`, most likely first, and the logprob of every other id."""
    seed = int(key, 16) % 9973
    shift, noise = number("FAKE_SHIFT"), number("FAKE_NOISE")
    logits = []
    for rank in range(WIDTH):
        token = 1000 + (seed * 31 + index * 7 + rank * 13) % 4000
        z = -0.6 * rank + shift * math.sin(1.3 * rank + 0.17 * index + seed % 7) + noise * math.sin(2.1 * rank + 0.9 * index + STARTS * 1.7 + seed % 5)
        logits.append((token, z))
    rest = -8.0
    top = max(z for _, z in logits)
    lse = top + math.log(sum(math.exp(z - top) for _, z in logits) + math.exp(rest - top))
    return sorted(((token, z - lse) for token, z in logits), key=lambda pair: -pair[1]), rest - lse


def logprob_of(listed, tail, token):
    return dict(listed).get(token, tail - 1.0)


def row(key, position, index, forced, topk):
    listed, tail = distribution(key, index)
    top, lp_top = listed[0]
    target = forced if forced is not None else top
    lp_target = logprob_of(listed, tail, target)
    extra = "nan" if ENV.get("FAKE_NAN_EXTRA") else "%.9f" % -9.0
    fields = ["%d" % position, "%d" % target, "%.9f" % lp_target, "%d" % top, "%.9f" % lp_top, "%d" % (top == target), extra, "%.9f" % (lp_target + 0.01)]
    return "\t".join(fields + ["%d:%.6f" % pair for pair in listed[:topk]])


def read_tokens(path):
    with open(path, encoding="utf-8") as stream:
        return [int(word) for word in stream.read().strip().split(",") if word]


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "service": "strata", "loaded": True})
        else:
            self._json({"object": "list", "data": [{"id": "fake-strata", "object": "model"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        COUNT[0] += 1
        print("REQUEST " + json.dumps(request, sort_keys=True), flush=True)
        if ENV.get("FAKE_DIE") or os.environ.get("FAKE_STRATA_DIE_AT") == str(STARTS):
            print("fatal: simulated engine crash", flush=True)
            os._exit(3)
        ids = tokenize(render(request["messages"]))
        key, wanted = key_of(ids), int(request.get("max_tokens") or 16)
        follow_dir, dump_dir = ENV.get("STRATA_FOLLOW_DIR"), ENV.get("STRATA_DUMP_TOKENS_DIR")
        forced = None
        if follow_dir and os.path.exists(os.path.join(follow_dir, key + ".txt")):
            forced = read_tokens(os.path.join(follow_dir, key + ".txt"))
        if forced is not None:
            tokens = forced[:wanted]
            logpos, topk = ENV.get("STRATA_FOLLOW_LOGPOS"), int(ENV.get("STRATA_LOGPOS_TOPK") or 0)
            if logpos and not ENV.get("FAKE_NO_ROWS"):
                with open(logpos, "a", encoding="utf-8") as stream:
                    for back in range(int(ENV.get("FAKE_MERGED") or 0), 0, -1):
                        stream.write(row(key, len(ids) - 1 - back, 0, ids[len(ids) - back], topk) + "\n")
                    for index, token in enumerate(tokens):
                        stream.write(row(key, len(ids) - 1 + index, index, token, topk) + "\n")
                    trailing = int(ENV.get("FAKE_TRAILING") or 0)
                    for extra in range((int(key, 16) + STARTS) % (trailing + 1) if trailing else 0):
                        stream.write(row(key, len(ids) - 1 + len(tokens) + extra, len(tokens) + extra, -1, topk) + "\n")
        else:
            tokens = [distribution(key, index)[0][0][0] for index in range(wanted)]
            if dump_dir:
                with open(os.path.join(dump_dir, key + ".txt"), "w", encoding="utf-8") as stream:
                    stream.write(",".join(str(token) for token in tokens) + "\n")
        self._json({"object": "chat.completion", "model": "fake-strata",
                    "choices": [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": " ".join("t%d" % token for token in tokens)}}],
                    "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens), "total_tokens": len(ids) + len(tokens)}})


ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler).serve_forever()

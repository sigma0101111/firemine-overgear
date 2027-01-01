"""The brain's own requests, frozen as a workload: `overgear workload freeze`.

The local brain spends most of a code job's night decoding what Claude Code asks it. The speed workloads of `overgear.workloads` send a
prompt of their own; the workload `cc` sends what Claude Code sent: whole requests, with its system prompt, its tools and the files the
session read. They come from the transcripts that Claude Code keeps of a session (`~/.claude/projects/<directory>/<session>.jsonl`; the sessions of the
exam runs are in `-home-user--cache-firemine-overgear-lab-code-c<N>`), and live in the lab, never in the repository.

A transcript does not hold a request whole: it holds its parts, and a request is made of them again (`rebuild`):

- `api-request-shape` (`shapeHash`, `shape`): the `system` and the `tools`, written once for every request that names its `shapeHash`;
- `api-request` (`id`, `querySource`, `shapeHash`, `params`, `keep`, `tail`, `cacheControl`, `requestDigest`): `params` are the other fields of the body
  (`model`, `max_tokens`, `thinking`, ...; its `betas` are an HTTP header, not a field), `keep` and `tail` are the messages: the first `keep` messages of the
  request before it of the same `querySource` (the one it continues) and the messages of `tail`, each named by the hash of its message (sha256 of its JSON
  with sorted keys, no spaces, non-ASCII as it is); `cacheControl` lists the `cache_control` marks that Claude Code put on blocks of the body, each a `path`
  into it and a `value`; `requestDigest` is the same hash over the whole body (`params` with its `betas`, `system`, `tools`, `messages`, marks in place);
- the message a hash names is in one of three places: an `api-request-blob` entry (`hash`, `message`); the `assistant` entries whose `requestRef` is the
  request that the model answered (one block each, `apiBlockIndex` is the block's place in the answer, and the message is `{"role": "assistant",
  "content": [every block]}`); or the `user` entries (a tool result each: the message that carries the results of several parallel calls is one message
  with every block, which the transcript holds as that many entries in a row).

(A hash is over JSON text that is encoded as UTF-8; a lone surrogate, which a JavaScript string may hold and a transcript then carries as an escape such as `\\ud800`,
has no UTF-8 form, so it is written as that escape, as JavaScript's `JSON.stringify` writes it. A digest made another way does not match, and the freeze is refused
as for any other request that does not rebuild.)

Every request is rebuilt this way and its hash is compared with `requestDigest`, which Claude Code made from the body it sent: a message the transcript
does not hold, an entry out of place, a request of another chain taken for the previous one, all show as a digest that differs, and the freeze is refused,
because the engine would be asked something that nobody asked it.

`freeze` takes, from each transcript, the first, the middle and the last of the requests that have at least 3 messages and are small enough (a request
carries the whole session so far, and a late one is hundreds of KiB, which the engines cannot read in a night's time), gives each the form the engine
received in the session (`as_the_engine_got_it`), and writes them as `<lab>/workloads/<name>/NN.json` with a `SHA256SUMS`, which `overgear.workloads` reads
the bodies through. The effort of a request stays the word of Claude Code: the words of a chat template are the measured model's, and an arm puts them in when it
sends the request (`overgear.arms._messages_body`).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import shutil
import tempfile

from firemine import proxy
from overgear import cli, fsio, workloads
from overgear.common import positive as _positive

# What a request must have to be frozen: messages (the first two are the task and the environment: a request with only them is a start, not a session
# at work) and a size (the rebuilt body, as JSON, in KiB).
MIN_MESSAGES = 3
DEFAULT_PER_SESSION = 3
DEFAULT_MAX_KB = 120
# The most `user` entries in a row that one message can have been made of: parallel tool calls.
MAX_MERGED = 16
# The route the launcher's proxy rewrites a body for (`firemine.proxy`): the engine's Anthropic one.
ROUTE = "/v1/messages"


class BrainloadError(ValueError):
    pass


ERRORS = (BrainloadError, OSError)


# ------------------------------------------------------------------ reading a transcript

# A JSON escape such as \ud800 in a transcript becomes a lone surrogate in a Python string (a JavaScript string can hold one, and Claude Code is JavaScript),
# which has no UTF-8 form: it cannot be encoded to be hashed, measured or written. As JavaScript's JSON.stringify writes it, it stays the escape.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _json(value, **options) -> str:
    """The JSON text of `value` with non-ASCII as it is and a lone surrogate as its escape (`\\udXXX`, lower case): text that can be encoded as UTF-8."""
    return _LONE_SURROGATE.sub(lambda lone: "\\u%04x" % ord(lone.group()), json.dumps(value, ensure_ascii=False, **options))


def _hash(value) -> str:
    """Claude Code's hash of a message and of a body: sha256 of the JSON with sorted keys, no spaces and non-ASCII as it is (a lone surrogate as its escape)."""
    return hashlib.sha256(_json(value, separators=(",", ":"), sort_keys=True).encode("utf-8")).hexdigest()


def _entries(path: str) -> list:
    """The entries (JSON objects) of the transcript, in file order. BrainloadError for a line that is not JSON and for a file that is not UTF-8 text."""
    found = []
    try:
        with open(path, encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    raise BrainloadError("%s: line %d is not JSON" % (path, number)) from None
                if isinstance(entry, dict):
                    found.append(entry)
    except UnicodeDecodeError:
        raise BrainloadError("%s is not UTF-8 text" % path) from None
    return found


def _messages(entries: list) -> dict:
    """Hash -> message, of every message that a request of the transcript can name: the blobs, the answers of the model and the tool results."""
    known = {}
    for entry in entries:
        if entry.get("type") == "api-request-blob" and isinstance(entry.get("message"), dict) and isinstance(entry.get("hash"), str):
            known[entry["hash"]] = entry["message"]
    blocks = collections.defaultdict(list)
    for entry in entries:
        if entry.get("type") == "assistant" and isinstance(entry.get("message"), dict) and isinstance((entry["message"]).get("content"), list):
            blocks[entry.get("requestRef")].append((entry.get("apiBlockIndex", 0), entry["message"]["content"]))
    for pieces in blocks.values():
        message = {"role": "assistant", "content": [block for _, content in sorted(pieces, key=lambda piece: piece[0]) for block in content]}
        known.setdefault(_hash(message), message)
    users = [entry["message"] for entry in entries if entry.get("type") == "user" and isinstance(entry.get("message"), dict)]
    for start in range(len(users)):
        content = []
        for message in users[start:start + MAX_MERGED]:
            if not isinstance(message.get("content"), list):
                if not content:
                    known.setdefault(_hash(message), message)  # the prompt as typed: a string, not blocks
                break
            content = content + message["content"]
            merged = {"role": "user", "content": content}
            known.setdefault(_hash(merged), merged)
    return known


def _marked(node, path: list, value):
    """A copy of `node` with `value` as the `cache_control` of the block that `path` leads to; only the containers on the way are copied."""
    if not path:
        if not isinstance(node, dict):
            raise TypeError("not a block")
        return {**node, "cache_control": value}
    copy = dict(node) if isinstance(node, dict) else list(node)
    copy[path[0]] = _marked(node[path[0]], path[1:], value)
    return copy


def rebuild(path: str) -> list:
    """The body of every request of the transcript `path`, in file order, as Claude Code sent it (`cache_control` marks in place, `betas` left out: they
    are a header), each checked against the `requestDigest` the transcript holds of it. BrainloadError for a request that cannot be made again or does not
    match; the messages are shared between the bodies: do not change them."""
    entries = _entries(path)
    shapes = {entry["shapeHash"]: entry["shape"] for entry in entries if entry.get("type") == "api-request-shape" and isinstance(entry.get("shape"), dict)}
    known = _messages(entries)
    chains: dict = {}  # querySource -> the messages of its last request
    bodies = []
    for number, entry in enumerate((entry for entry in entries if entry.get("type") == "api-request"), 1):
        where = "%s: request %d" % (path, number)
        shape, params = shapes.get(entry.get("shapeHash")), entry.get("params")
        if shape is None or not isinstance(params, dict):
            raise BrainloadError("%s: its shape %s or its params are not in the transcript" % (where, str(entry.get("shapeHash"))[:12]))
        before, keep, tail = chains.get(entry.get("querySource"), []), entry.get("keep"), entry.get("tail")
        if not isinstance(keep, int) or isinstance(keep, bool) or keep < 0 or not isinstance(tail, list):
            raise BrainloadError("%s: keep and tail are not a count and a list" % where)
        if keep > len(before):
            raise BrainloadError("%s keeps %d messages of a request that had %d" % (where, keep, len(before)))
        messages = before[:keep]
        for wanted in tail:
            if wanted not in known:
                raise BrainloadError("%s: message %s is in no entry of the transcript (not a blob, not an answer of the model, not tool results)"
                                     % (where, str(wanted)[:12]))
            messages.append(known[wanted])
        chains[entry.get("querySource")] = messages
        body = {**params, **shape, "messages": messages}
        try:
            for mark in entry.get("cacheControl") or []:
                body = _marked(body, mark["path"], mark["value"])
        except (KeyError, IndexError, TypeError):
            raise BrainloadError("%s: a cacheControl mark does not lead to a block of the body" % where) from None
        if "requestDigest" not in entry:
            raise BrainloadError("%s has no requestDigest to check the rebuild against" % where)
        if _hash(body) != entry["requestDigest"]:
            raise BrainloadError("%s does not rebuild: its digest differs from the one the transcript holds" % where)
        bodies.append({key: value for key, value in body.items() if key != "betas"})
    return bodies


def as_the_engine_got_it(body: dict) -> dict:
    """`body` as the engine received it in the session, but for the word of its effort: through the rewrite that the launcher's proxy makes of every request to
    /v1/messages (`firemine.proxy.late_system_to_user`: a system message after the first message becomes a user message, which Qwen's chat template needs). An arm
    posts the bodies to an engine directly, without the launcher."""
    raw = json.dumps(body).encode("ascii")  # every non-ASCII character as an escape: a lone surrogate too, which has no UTF-8 form
    return json.loads(proxy.late_system_to_user(ROUTE, raw))


# ------------------------------------------------------------------ freezing

def _spread(count: int, wanted: int) -> list:
    """The places, among `count` items, of `wanted` of them spread evenly, the first and the last always among them: for 3 the first, the one at
    count // 2 (the middle) and the last; for 1 the first. Each place once, in order, so fewer than `wanted` when `count` is smaller."""
    if wanted == 1:
        return [0] if count else []
    return list(dict.fromkeys(min(count - 1, number * count // (wanted - 1)) for number in range(wanted))) if count else []


def _whole(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise BrainloadError("%s must be a whole number of 1 or more, got %r" % (name, value))
    return value


def freeze(name: str, transcripts: list, arch: str, per_session: int = DEFAULT_PER_SESSION, max_kb: int = DEFAULT_MAX_KB, note=print) -> list:
    """Freeze the workload `name` (a workload of kind MESSAGES) from the Claude Code transcripts `transcripts` (a path each, one session each): from each, `per_session` of
    its requests that have at least 3 messages and a rebuilt body of at most `max_kb` KiB, spread evenly (the first, the middle and the last for 3), in the order of the
    transcripts and then of the session, each `as_the_engine_got_it`. `arch` is the GGUF architecture of the model that answered the sessions, and says which name is theirs
    (`workloads.brain_workload`: `ccn` for `nemochonk`, `cc` for any other). The bodies are written as `<lab>/workloads/<name>/NN.json`
    (`overgear.workloads.frozen_dir`) with a SHA256SUMS in the format of `sha256sum`, whole or not at all. Returns the paths of the bodies. BrainloadError
    for a name that is no such workload or that is another architecture's, an `arch` that is not a name, one that is frozen already (a frozen workload is never written over), a transcript
    that does not rebuild or has no request that qualifies, and counts that are not whole numbers; OSError for a transcript that cannot be read. `note` gets one line for each transcript
    and one at the end."""
    spec = workloads.WORKLOADS.get(name)
    if spec is None or spec.kind != workloads.MESSAGES:
        raise BrainloadError("workload %r is not a workload of frozen requests (%s)" % (name, ", ".join(
            known for known, other in workloads.WORKLOADS.items() if other.kind == workloads.MESSAGES)))
    if not isinstance(arch, str) or not arch.strip():
        raise BrainloadError("freeze names no architecture: the requests of a model of nemochonk are the workload ccn, those of any other model are cc")
    right = workloads.brain_workload(arch)
    if name in (workloads.DEFAULT_BRAIN_WORKLOAD, *workloads.BRAIN_WORKLOAD.values()) and name != right:
        raise BrainloadError("the requests of a model of architecture %s are the workload %s, not %s: `workload freeze %s ... --arch %s`" % (arch, right, name, right, arch))
    _whole("per_session", per_session)
    _whole("max_kb", max_kb)
    if not transcripts:
        raise BrainloadError("freeze names no transcript")
    directory = workloads.frozen_dir(name)
    if os.path.exists(directory):
        raise BrainloadError("workload %s is frozen already (%s): a frozen workload is never written over; move the directory away to freeze it again"
                             % (name, directory))
    bodies = []
    for path in transcripts:
        rebuilt = rebuild(path)
        eligible = [(number, body) for number, body in enumerate(rebuilt, 1)
                    if len(body["messages"]) >= MIN_MESSAGES and len(_json(body, separators=(",", ":")).encode("utf-8")) <= max_kb * 1024]
        if not eligible:
            raise BrainloadError("%s: no request has at least %d messages and at most %d KiB (of %d)" % (path, MIN_MESSAGES, max_kb, len(rebuilt)))
        taken = [eligible[place] for place in _spread(len(eligible), per_session)]
        first = len(bodies) + 1
        bodies += [as_the_engine_got_it(body) for _, body in taken]
        note("%s: %d requests, %d qualify (%d messages or more, at most %d KiB); frozen: request %s as %s" % (
            path, len(rebuilt), len(eligible), MIN_MESSAGES, max_kb, ", ".join(str(number) for number, _ in taken),
            "body %d" % first if len(taken) == 1 else "bodies %d-%d" % (first, len(bodies))))
    return _write(name, bodies, note)


def _file(number: int, count: int) -> str:
    return "%0*d.json" % (max(2, len(str(count))), number)


def _write(name: str, bodies: list, note) -> list:
    """The bodies as `NN.json` files and their SHA256SUMS in a directory of their own, then that directory renamed to the workload's: a freeze that
    fails leaves no half of a workload."""
    final = workloads.frozen_dir(name)
    parent = os.path.dirname(final)
    os.makedirs(parent, exist_ok=True)
    scratch = tempfile.mkdtemp(dir=parent, prefix=".freeze-")
    try:
        sums = []
        for number, body in enumerate(bodies, 1):
            file = _file(number, len(bodies))
            data = (_json(body, separators=(",", ":")) + "\n").encode("utf-8")
            with open(os.path.join(scratch, file), "wb") as stream:
                stream.write(data)
            sums.append("%s  %s\n" % (hashlib.sha256(data).hexdigest(), file))
        fsio.write_text(os.path.join(scratch, "SHA256SUMS"), "".join(sums))
        os.rename(scratch, final)
    except BaseException:
        shutil.rmtree(scratch, ignore_errors=True)
        raise
    note("%d %s frozen as workload %s in %s" % (len(bodies), "body" if len(bodies) == 1 else "bodies", name, final))
    return [os.path.join(final, _file(number, len(bodies))) for number in range(1, len(bodies) + 1)]


# ------------------------------------------------------------------ the command

def _cmd_workload(args: argparse.Namespace) -> int:
    freeze(args.name, args.transcripts, args.arch, per_session=args.per_session, max_kb=args.max_kb)
    return 0


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "workload", "the workload of the brain's own requests: freeze it from Claude Code's transcripts",
                            cli.guarded(_cmd_workload, ERRORS))
    actions = group.add_subparsers(dest="workload_command", metavar="ACTION", required=True)
    text = "rebuild the requests of Claude Code sessions from their transcripts and freeze some of them in the lab (no GPU)"
    freeze_ = actions.add_parser("freeze", help=text, description=text)
    freeze_.add_argument("name", help="the workload: ccn for sessions of a model of architecture nemochonk, cc for those of any other")
    freeze_.add_argument("transcripts", nargs="+", metavar="transcript", help="a transcript of a session (~/.claude/projects/<directory>/<session>.jsonl)")
    freeze_.add_argument("--arch", required=True, metavar="ARCH",
                         help="the GGUF architecture of the model that answered the sessions (nemochonk, qwen4exp, ...): it says which of the two names is theirs")
    freeze_.add_argument("--per-session", type=_positive, default=DEFAULT_PER_SESSION, metavar="N",
                         help="the requests taken from each transcript, spread evenly (default %(default)d: the first, the middle, the last)")
    freeze_.add_argument("--max-kb", type=_positive, default=DEFAULT_MAX_KB, metavar="N", help="the largest body taken, in KiB (default %(default)d)")

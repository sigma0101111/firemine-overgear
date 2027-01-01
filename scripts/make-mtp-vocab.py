#!/usr/bin/env python3
"""Make the MTP draft vocabulary of a tokenizer: the token ids a model's answers use most (firemine/mtp_vocab).

llama.cpp, with firemine's patches, lets the MTP drafts of a Qwen3.5-family model choose among a list of token ids
only (LLAMA_MTP_DRAFT_VOCAB_FILE), and strata-nemochonk does the same with --draft-vocab (patch 0003), so a draft step multiplies by
that share of the LM head instead of all its rows (248320 for Qwen3.5, 262144 for Mistral 5 Nano's tokenizer).
A token missing from the list can only be missed by the drafts, so the list should hold what the model writes:

    make-mtp-vocab.py answers --model ID --out DIR [--url http://127.0.0.1:8080/v1]
        Ask the launcher's /v1 API every prompt of mtp_vocab_prompts.py once, at temperature 0.8 with a fixed seed
        per prompt and 1024 tokens, and write the whole answers (reasoning and content) to DIR/answers.txt. A launcher
        with an API key is asked with it: the script sends `Authorization: Bearer $FIREMINE_API_KEY` when that is set.
    make-mtp-vocab.py text --out DIR
        Write this machine's text to DIR/text-italian.txt (the gettext catalogues and the Italian man pages),
        DIR/text-english.txt (man pages) and DIR/text-code.txt (the Python standard library, firemine, llama.cpp).
        The answers rank the ids first; the text only orders the ids they never used, so common words a 100-prompt
        corpus misses (for example "soprattutto") still come early.
    make-mtp-vocab.py list --gguf MODEL.gguf --dir DIR --out FILE [--size 65536] [--tokenize BIN] [--engine-tools DIR]
        Tokenize answers and text (the vocabulary only, no GPU) and write FILE, one id per line: the control tokens
        (every token that the GGUF's `tokenizer.ggml.token_type` marks control or user-defined: end of turn and of text,
        the thinking and tool-call tags, whatever the tokenizer has), the answer ids by count, the text ids by their share
        of each kind of text (Italian, English and code weighted equally), then the lowest ids left (a BPE vocabulary
        numbers its tokens in merge order). Without `answers.txt` the list is made without the model's own answers, and the
        output says so: make it again after `answers`. The tokens are made by llama-tokenize (the pinned build's); a GGUF
        that it cannot read (an architecture it does not know, such as Mistral 5 Nano's `nemochonk`) goes through the engine's
        own tokenizer, `strata_tokenizer.py` of the engine checkout's terminal/tools (`--engine-tools`, default the checkout of
        strata-nemochonk), which needs the Python module `regex`: run the script with the Python of strata-q4's environment.

The list shipped for Qwen3.6-35B-A3B and Qwen3.8-27B (gpt2-qwen35-248320.txt) was made this way on 2026-10-29 from
Qwen3.6-35B-A3B's answers; docs/amd-rdna3.md has its measurements.
The list of Qwen4-35B-A3B (gpt2-qwen4-248320.txt) was made the same way on 2026-12-04 from that model's own answers.
Both were made when the control tokens were a fixed string, `<|im_end|><|endoftext|></think><think><tool_call></tool_call>`, six ids;
the same step now takes every control and user-defined token of the tokenizer (Qwen3.5's has 27 and 6), so a list made again differs
from them in those head ids and in the same number of ids at the tail.
"""
import argparse
import ast
import collections
import glob
import gzip
import json
import os
import re
import struct
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from mtp_vocab_prompts import PROMPTS  # noqa: E402

CONTROL_TYPES = (3, 4)  # llama.cpp's LLAMA_TOKEN_TYPE_CONTROL and LLAMA_TOKEN_TYPE_USER_DEFINED in `tokenizer.ggml.token_type`
TEXT_LIMIT = 6_000_000  # characters per kind of text
ENGINE_PIECE = 200_000  # the engine's tokenizer is Python and slow: the text goes to it in pieces of this many characters
DEFAULT_ENGINE_TOOLS = os.path.expanduser("~/.cache/firemine/strata-nemochonk/terminal/tools")


def answers(args) -> None:
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "answers.txt"), "w") as out:
        for i, prompt in enumerate(PROMPTS):
            body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024,
                    "temperature": 0.8, "seed": 1000 + i, "stream": False}
            headers = {"Content-Type": "application/json"}
            if os.environ.get("FIREMINE_API_KEY"):
                headers["Authorization"] = "Bearer " + os.environ["FIREMINE_API_KEY"]
            request = urllib.request.Request(args.url.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
            with urllib.request.urlopen(request, timeout=900) as response:
                message = json.load(response)["choices"][0]["message"]
            out.write((message.get("reasoning_content") or "") + "\n" + (message.get("content") or "") + "\n\n")
            print("%3d/%d" % (i + 1, len(PROMPTS)), flush=True)


def _man_text(path: str) -> str:
    """A man page's prose, roughly: requests and font escapes dropped."""
    try:
        opener = gzip.open if path.endswith(".gz") else open
        raw = opener(path, "rt", errors="replace").read()
    except OSError:
        return ""
    text = "\n".join(line for line in raw.splitlines() if not line.startswith((".", "'\\\"")))
    return re.sub(r"\\f[BIRP]|\\\(..|\\[-&e]|\\s[-+]?\d", "", text)


def _gettext_italian() -> str:
    parts = []
    for mo in sorted(glob.glob("/usr/share/locale/it/LC_MESSAGES/*.mo")):
        po = subprocess.run(["msgunfmt", mo], capture_output=True, text=True, errors="replace").stdout
        for m in re.finditer(r'^msgstr(?:\[\d\])? "(.*)"((?:\n".*")*)', po, re.M):
            s = m.group(1) + "".join(re.findall(r'"(.*)"', m.group(2)))
            s = s.replace("\\n", "\n").replace('\\"', '"').replace("\\t", " ")
            if len(s) > 3:
                parts.append(s)
    return "\n".join(parts)


def _collect(paths, reader) -> str:
    out, size = [], 0
    for path in paths:
        part = reader(path)
        if part:
            out.append(part)
            size += len(part)
            if size >= TEXT_LIMIT:
                break
    return "\n".join(out)[:TEXT_LIMIT]


def _read(path: str) -> str:
    try:
        return open(path, errors="replace").read()
    except OSError:
        return ""


def text(args) -> None:
    os.makedirs(args.out, exist_ok=True)
    kinds = {
        "italian": _gettext_italian() + "\n" + _collect(sorted(glob.glob("/usr/share/man/it/man*/*")), _man_text),
        "english": _collect(sorted(glob.glob("/usr/share/man/man1/*.gz")) + sorted(glob.glob("/usr/share/man/man5/*.gz")),
                            _man_text),
        "code": _collect([p for p in sorted(glob.glob("/usr/lib/python3*/*.py"))
                          + sorted(glob.glob(os.path.join(REPO, "firemine", "**", "*.py"), recursive=True))
                          + sorted(glob.glob(os.path.join(REPO, "firemine", "gui", "*.*")))
                          + sorted(glob.glob(os.path.expanduser("~/.cache/firemine/llama.cpp-upstream/src/*.cpp")))
                          if os.path.isfile(p)], _read),
    }
    for kind, content in kinds.items():
        path = os.path.join(args.out, "text-%s.txt" % kind)
        open(path, "w").write(content[:TEXT_LIMIT])
        print("%s: %d characters" % (path, len(content[:TEXT_LIMIT])))


# GGUF value types: id -> struct format of a scalar; the arrays of integers that a header's token types can be
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_INTEGERS = {0, 1, 2, 3, 4, 5, 10, 11}


def _read_exact(stream, size: int, path: str) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise SystemExit("make-mtp-vocab.py: %s ends inside its header" % path)
    return data


def _skip_value(stream, value_type: int, path: str) -> None:
    if value_type in _SCALARS:
        stream.seek(struct.calcsize("<" + _SCALARS[value_type]), os.SEEK_CUR)
    elif value_type == 8:
        (length,) = struct.unpack("<Q", _read_exact(stream, 8, path))
        stream.seek(length, os.SEEK_CUR)
    elif value_type == 9:
        element, count = struct.unpack("<IQ", _read_exact(stream, 12, path))
        if element in _SCALARS:
            stream.seek(count * struct.calcsize("<" + _SCALARS[element]), os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(stream, element, path)
    else:
        raise SystemExit("make-mtp-vocab.py: %s has a header value of type %d, which this script does not know" % (path, value_type))


def read_token_types(path: str) -> list:
    """The `tokenizer.ggml.token_type` array of the GGUF in `path`, one type for each token (llama.cpp's: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte). Only the header is read;
    the other arrays (the tokens, the merges) are skipped."""
    with open(path, "rb") as stream:
        if stream.read(4) != b"GGUF":
            raise SystemExit("make-mtp-vocab.py: %s is not a GGUF file" % path)
        _version, _tensors, pairs = struct.unpack("<IQQ", _read_exact(stream, 20, path))
        for _ in range(pairs):
            (length,) = struct.unpack("<Q", _read_exact(stream, 8, path))
            key = _read_exact(stream, length, path).decode("utf-8", "replace")
            (value_type,) = struct.unpack("<I", _read_exact(stream, 4, path))
            if key != "tokenizer.ggml.token_type":
                _skip_value(stream, value_type, path)
                continue
            element, count = struct.unpack("<IQ", _read_exact(stream, 12, path)) if value_type == 9 else (None, 0)
            if element not in _INTEGERS:
                raise SystemExit("make-mtp-vocab.py: %s: tokenizer.ggml.token_type is not an array of integers" % path)
            fmt = _SCALARS[element]
            return list(struct.unpack("<%d%s" % (count, fmt), _read_exact(stream, count * struct.calcsize("<" + fmt), path)))
    raise SystemExit("make-mtp-vocab.py: %s has no tokenizer.ggml.token_type: the control tokens come from the token types" % path)


def control_ids(types: list) -> list:
    """The ids of the control and user-defined tokens, lowest first."""
    return [token for token, kind in enumerate(types) if kind in CONTROL_TYPES]


def _last_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "no message"


class LlamaTokenizer:
    """llama-tokenize of the pinned build: the model's vocabulary only, no GPU. `probe` says why it cannot read a GGUF, or None when it can."""
    label = "llama-tokenize"

    def __init__(self, binary: str, gguf: str):
        self.binary, self.gguf = binary, gguf

    def probe(self) -> str | None:
        try:
            done = subprocess.run([self.binary, "-m", self.gguf, "-p", "a", "--ids", "--no-bos", "--log-disable"], capture_output=True, text=True, check=False)
        except OSError as error:
            return "%s cannot be run: %s" % (self.binary, error.strerror or error)
        if done.returncode:
            return _last_line(done.stderr or done.stdout)
        return None

    def encode_file(self, path: str) -> list:
        done = subprocess.run([self.binary, "-m", self.gguf, "-f", path, "--ids", "--no-bos", "--log-disable", "--no-parse-special"], capture_output=True, text=True, check=True)
        return ast.literal_eval(done.stdout.strip().splitlines()[-1])


class EngineTokenizer:
    """The engine's own tokenizer (`strata_tokenizer.py` of the engine checkout's terminal/tools), for a GGUF that llama-tokenize does not read. Python, so slow: the text goes in pieces."""

    def __init__(self, tools: str, gguf: str):
        self.tools, self.gguf = tools, gguf
        self.label = "the engine's own tokenizer (%s)" % os.path.join(tools, "strata_tokenizer.py")
        sys.path.insert(0, tools)
        try:
            import strata_tokenizer
        except ImportError as error:
            raise SystemExit("make-mtp-vocab.py: the engine's tokenizer in %s cannot be imported (%s): it needs the Python module regex, so run this script with the Python of strata-q4's "
                             "environment (~/.local/share/firemine/venv-strata-q4/bin/python)" % (tools, error)) from None
        finally:
            sys.path.remove(tools)
        self.tokenizer = strata_tokenizer.Tokenizer.from_gguf(gguf)

    def encode_file(self, path: str) -> list:
        with open(path, errors="replace") as stream:
            text = stream.read()
        ids = []
        for start in range(0, len(text), ENGINE_PIECE):
            ids += self.tokenizer.encode(text[start:start + ENGINE_PIECE])
        return ids


def choose_tokenizer(args, say):
    """llama-tokenize when it reads the GGUF, else the engine's own when its tools are there; SystemExit (one line) naming both reasons when neither is."""
    llama = LlamaTokenizer(args.tokenize, args.gguf)
    why = llama.probe()
    if why is None:
        return llama
    tools = args.engine_tools or DEFAULT_ENGINE_TOOLS
    if not os.path.isfile(os.path.join(tools, "strata_tokenizer.py")):
        raise SystemExit("make-mtp-vocab.py: llama-tokenize cannot read %s (%s) and the engine's tokenizer is not in %s: give --engine-tools the engine checkout's terminal/tools"
                         % (args.gguf, why, tools))
    say("llama-tokenize cannot read %s (%s): the engine's own tokenizer in %s makes the ids" % (args.gguf, why, tools))
    return EngineTokenizer(tools, args.gguf)


def make_list(args) -> None:
    say = print
    types = read_token_types(args.gguf)
    tokenizer = choose_tokenizer(args, say)
    order = control_ids(types)
    seen = set(order)
    answers_path = os.path.join(args.dir, "answers.txt")
    for kind in ("italian", "english", "code"):
        path = os.path.join(args.dir, "text-%s.txt" % kind)
        if not os.path.exists(path):
            raise SystemExit("make-mtp-vocab.py list: %s is missing: `text --out %s` makes it" % (path, args.dir))

    ranked = []
    if os.path.exists(answers_path):
        counts = collections.Counter(tokenizer.encode_file(answers_path))
        ranked = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if t not in seen]
        order += ranked
        seen.update(ranked)
    else:
        say("warning: no answers.txt in %s: this list is made without the model's own answers (the control tokens, this machine's text and the lowest ids): run `answers` against the "
            "running model and make the list again" % args.dir)

    score = collections.Counter()
    for kind in ("italian", "english", "code"):
        ids = tokenizer.encode_file(os.path.join(args.dir, "text-%s.txt" % kind))
        for t, c in collections.Counter(ids).items():
            score[t] += c / len(ids)
    from_text = [t for t, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0])) if t not in seen]
    order += from_text
    seen.update(from_text)

    size = min(args.size, len(types))
    if size < args.size:
        say("the vocabulary has %d tokens: the list has that many ids, not %d" % (len(types), args.size))
    order += [t for t in range(len(types)) if t not in seen]
    with open(args.out, "w") as out:
        out.write("\n".join(str(t) for t in order[:size]) + "\n")
    say("%s: %d ids: %d control tokens, %d from the answers, %d more from the text, then the lowest ids; tokenizer: %s"
        % (args.out, size, len(control_ids(types)), len(ranked), len(from_text), tokenizer.label))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("answers")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", default="http://127.0.0.1:8080/v1")
    p = steps.add_parser("text")
    p.add_argument("--out", required=True)
    p = steps.add_parser("list")
    p.add_argument("--gguf", required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=65536)
    p.add_argument("--tokenize", default=os.path.join(REPO, "build-llama", "vulkan", "bin", "llama-tokenize"))
    p.add_argument("--engine-tools", help="the engine checkout's terminal/tools, for a GGUF that llama-tokenize cannot read (default %s)" % DEFAULT_ENGINE_TOOLS)
    args = parser.parse_args()
    {"answers": answers, "text": text, "list": make_list}[args.step](args)


if __name__ == "__main__":
    main()

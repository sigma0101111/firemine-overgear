#!/usr/bin/env python3
"""Builds prompts.json for the Claude-Code-like workload (run with the Strata venv's python: it imports Strata's tokenizer).

Prompt material is real source text of the Strata checkout (engine, terminal, docs, tools, app): files are shuffled with a fixed seed,
dealt to disjoint groups, and each group is cut to an exact token count (the model's own tokenizer, no chat template).
Every group is its own text, so no two conversations share a prefix beyond the start of the template. Conversation A has a prefix
of 30,000 tokens and 4 follow-ups of 500, B1 and B2 25,000 and 3 of 300, C1 and C2 20,000 and 3 of 300, 8 side prompts of 500, four
"overflow" prompts of 70,000 and one "lone" prompt of 16,000 (the prefixes are the material's tokens; a request adds its template).

    STRATA_PYTHON prep_prompts.py --out PROMPTS.json [--source STRATA_CHECKOUT] [--tokenizer TOKENIZER_DIR]

The texts depend on the checkout's content (its pin and the patches build-strata.sh applied): a prompts.json made from another
checkout has other texts and token counts, so use one file for every arm of a comparison. Takes seconds; reads files only.
"""
import argparse
import json
import os
import pathlib
import random
import sys

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", required=True, type=pathlib.Path, help="the prompts.json to write (outside the repository: it is about 1.2 MB)")
ap.add_argument("--source", default=os.environ.get("STRATA_CHECKOUT"), help="the Strata checkout whose files are the prompt text, "
                "and whose terminal/tools/strata_tokenizer.py tokenizes it (default: $STRATA_CHECKOUT, for example "
                "/path/to/.cache/firemine/strata)")
ap.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER"), help="the tokenizer folder: vocab.json, merges.txt, "
                "token_type.json, tokenizer.json (default: $INKLING_TOKENIZER, for example "
                "/path/to/.local/state/firemine/inkling-tokenizer/<model name>)")
args = ap.parse_args()
for flag in ("source", "tokenizer"):
    if not getattr(args, flag):
        ap.error("--%s is required (or its environment variable, see --help)" % flag)

SRC = pathlib.Path(args.source)
TOK = pathlib.Path(args.tokenizer)
sys.path.insert(0, str(SRC / "terminal/tools"))
import strata_tokenizer as ST  # noqa: E402

vocab = json.loads((TOK / "vocab.json").read_text())
tokens = [None] * len(vocab)
for t, i in vocab.items():
    tokens[i] = t
merges = (TOK / "merges.txt").read_text().split("\n")
types = json.loads((TOK / "token_type.json").read_text())
tcfg = json.loads((TOK / "tokenizer.json").read_text())
tok = ST.Tokenizer(tokens, merges, types, tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def ntok(text):
    return len(tok.encode(text))


EXT = {".py", ".cpp", ".hpp", ".h", ".md", ".rs", ".cu", ".js", ".txt", ".cmake"}
files = []
for sub in ("engine", "terminal", "docs", "tools", "app"):
    for p in sorted((SRC / sub).rglob("*")):
        if not p.is_file() or p.suffix not in EXT or any(x in p.parts for x in ("node_modules", "build", "__pycache__")):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        lines = text.splitlines()
        if not (3000 <= len(text) <= 150000) or not lines or max(len(x) for x in lines) > 400:
            continue                                   # skip tiny files and generated tables
        files.append((str(p.relative_to(SRC)), text))
rng = random.Random(20261125)
rng.shuffle(files)
print("candidate files", len(files), "chars", sum(len(t) for _, t in files))

cursor = 0


def take_chars(n_chars):
    """Whole files from the shuffled list (a header line each) until about n_chars; the last one may be cut."""
    global cursor
    out, total = [], 0
    while total < n_chars:
        if cursor >= len(files):
            raise SystemExit("out of source text")
        name, text = files[cursor]
        cursor += 1
        chunk = "=== file: %s ===\n%s\n" % (name, text)
        out.append(chunk)
        total += len(chunk)
    return "".join(out)


def cut_to_tokens(text, n):
    """The first n tokens' worth of text (binary search on the character count; the decoded text re-encodes to n +- a few)."""
    lo, hi = 0, len(text)
    while hi - lo > 8:
        mid = (lo + hi) // 2
        if ntok(text[:mid]) < n:
            lo = mid
        else:
            hi = mid
    return text[:hi]


def material(n_tokens):
    # code is ~3 chars/token with this tokenizer; take a bit more than needed, then cut
    return cut_to_tokens(take_chars(int(n_tokens * 3.6)), n_tokens)


QUESTIONS = [
    "Name the three most important functions or classes in the material above and say in about 100 words what each does.",
    "Looking at the additional material, point out one possible bug or fragile spot and explain it in about 100 words.",
    "Summarize in about 100 words how the new material relates to what you read before.",
    "Which part of everything so far would you test first, and why? About 100 words.",
]

out = {"meta": {"tokenizer": str(TOK), "files_used": None}, "convs": {}, "sides": [], "overflow": {}}


def conv(name, system, prefix_tokens, follow_tokens, n_follow):
    prefix = material(prefix_tokens)
    follows = [material(follow_tokens) for _ in range(n_follow)]
    out["convs"][name] = {"system": system, "prefix": prefix, "prefix_tokens": ntok(prefix), "follows": follows,
                          "follow_tokens": [ntok(f) for f in follows]}
    print(name, "prefix", ntok(prefix), "follows", [ntok(f) for f in follows])


# main session A: 30K prefix, a returning turn of ~500 new tokens after each cycle's first turn (3 follows = up to 2 cycles + spare)
conv("A", "You are the main coding assistant of a session that reads a code base. Answer briefly and exactly.", 30000, 500, 4)
# subagents: B 25K, C 20K; two turns each follow with ~300 new tokens; cycle 2 uses fresh subagents (B2, C2) like Claude Code spawns
conv("B1", "Subagent B1: you are a read-only explorer of source files. Reply in plain prose.", 25000, 300, 3)
conv("C1", "Subagent C1: you check code for mistakes. Reply in plain prose.", 20000, 300, 3)
conv("B2", "Subagent B2: you are a documentation reader. Reply in plain prose.", 25000, 300, 3)
conv("C2", "Subagent C2: you look for dead code. Reply in plain prose.", 20000, 300, 3)

# side requests: ~500-token prompts that continue nothing (a title, a topic check); 8 of them, each its own text
for i in range(8):
    text = material(500)
    kind = ("Write a title of at most five words for this text. Reply with the title only.",
            "Does this text change the topic? Reply with yes or no only.")[i % 2]
    out["sides"].append({"system": "Short reply.", "user": kind + "\n\n" + text, "tokens": ntok(text)})
print("sides", [s["tokens"] for s in out["sides"]])

# pool-overflow check: four conversations of ~70K tokens each (their own text), plus one probe turn each
for k in "WXYZ":
    p = material(70000)
    out["overflow"][k] = {"system": "Overflow conversation %s: answer in one short sentence." % k, "prefix": p, "prefix_tokens": ntok(p)}
    print("overflow", k, ntok(p))

# the "same answers" check and the lone-request checks use a ~16K-token prompt of their own
lone = material(16000)
out["lone"] = {"system": "You are an assistant that reads source files.", "prefix": lone, "prefix_tokens": ntok(lone)}
print("lone", ntok(lone), "files used", cursor, "of", len(files))
out["meta"]["files_used"] = cursor
out["questions"] = QUESTIONS
args.out.write_text(json.dumps(out))
print("wrote prompts.json")

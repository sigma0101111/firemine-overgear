"""`same`: does a changed engine compute the distributions of the engine it replaces, shown before its first speed is read.

On 2026-12-19 a variant of the strata-nemochonk engine (`nc-fu1`: a joined launch that lost the output of the model's 8 attention blocks) read +24 % and was told as a gain. `overgear.answers`
catches a break that shortens the answers, after the speed was measured. What found the cause by hand was a forced decode: the same answer forced through the old and the new engine and the
KL between their two distributions, 0.77 for the broken engine and 0.003 from run to run of a good one. It costs one load of each engine. This module does it, and `explore` does it
before the timed arm of an exploration whose engine binary is not the base's, so that a speed is never read on an engine that does not compute the model.

**What it is, and what it is not.** It is the sameness of two engines and not the correctness of either: no llama.cpp reference is made here, and an engine that is wrong in the way its base is
wrong passes. `overgear.ncnumerics` is what shows that an engine computes the model (its distributions against llama.cpp on the CPU) and it still comes before any adoption.

**What it compares.** Two arms of the engine strata-nemochonk: the base's binary and the new arm's, `variants.identity` of each (`ncnumerics.planned_launch`). The base's engine is started with
the new arm's options, an option that the base's `--help` does not name being left out for it (`ncnumerics.engine_words`: the record names them, `left_out`), so that what differs is the
binary and not the options; the check does not run when the two binaries are the same. One start of each, with `--dump-list`, through the starts of `ncnumerics` (`ncnumerics.Check`: the
memory guard, the wait for the card, the group stopped on any way out, the dumps read and checked): the engine of the check's own words, `--expert-profile off`, the drafts of the arm at a fixed depth.
An engine whose `--help` does not name `--dump-list`, or that cannot be planned, is not checked and the record says so in one sentence, `not checked: ...`; the arm runs.

**The items.** Three short prompts and a long one, each as a read item (the ids and the whole continuation: one pass gives the distribution of every position of it) and as a decode item (the ids,
and the continuation forced after them: one token a step, and the drafts verified in windows). The base's start has every item twice, under another name (`<prompt>-again-<path>`), so that its own
repetition on the same rows is known from one load: the engine does not repeat itself bit for bit (the routed experts add floats with atomicAdd), and a difference that two runs of the base
also have is no difference. The new engine's start has each item once.

- **The texts and the forced ids** come from the campaign's numerics directory when it has one for the model file (`engine-numerics*`: `ids.jsonl` with the reference's continuations, three
  prompts spread over its rows, and `long.jsonl`, cut to the long item's tokens when it has them); else they are made by the engine's own tokenizer (`ncnumerics.tokenize`, no model loaded) from the texts that overgear ships for its workloads
  (`SHORT_GROUPS`, and `long64k.txt` as `ncnumerics.make_long` takes it), and the forced ids are the text's own next tokens. The record says which (`items.from`).
- **The long item** is past `--kv-init` (the memory of the context grows there, which is another path) when that costs no more than `LONG_READ_S` seconds of reading, at the speed that the base's own cold
  reads had (`READ_TOK_S` when it has none); else `LONG_SPARSE` tokens, which is past 2,048, where the attention chooses its positions. The record says which, and why (`items.long`).

**The verdict.** For each path, read and decode, the new engine's rows against the base's first rows, judged by `kl.floor_class` with the base's second rows against its first as the floor, over the
positions that the base's own read does not force (`ncnumerics.own_rows`, as the long prompt of `ncnumerics` is judged), and the confident flips against the limit that `ncnumerics.long_limits` makes of the
floor's. A path is `within`, `worse` (over the floor and not degraded, or more flips than the limit) or `degraded`. The words:

| word | when | what `explore` does |
|---|---|---|
| `same` | both paths within | goes on to the timed arm |
| `unsure` | a path is worse than the floor and none is degraded | runs the timed arm, and says that the numerics come before any adoption |
| `far` | a path is degraded (mean KL20 above `kl.floor_degraded` times the floor's, or top-1 more than `kl.degraded_top1_points` below it) | does **not** run the timed arm: the record says `unclear` for every cell, with the figures and where to look |
| `not checked` | an engine has no `--dump-list`, cannot be planned, or the arm has words that the forced decode refuses | runs the timed arm; the record says why in one sentence |

A start that fails (the engine exits with an error, a dump is cut, the memory guard stops it) is no verdict: the exploration fails with that reason and no speed is read. A record is kept for each pair
(`key`: the identity of each binary, the command line of each start, the digest of the items, the limits judged by) in `<campaign>/same/<name>/SAME.json`, and a second exploration of the same pair
copies it and loads nothing (`reused_from`). `series` loads nothing: where an arm's binary has a `far` record, its cells say `not evaluated` (`far_sentence`).

    scripts/overgear same <slug> <arm.json> --against <arm.json> [--name WORD]
    scripts/overgear same-run <slug> <arm.json> --against <arm.json> --name WORD       the job (`same` submits it)

The files of a check are in `<campaign>/same/<name>/`: `SAME.json`, and for each engine (`base`, `new`) `starts/run1/` with the list that it was given, its `engine.log`, a directory for each item with its
dumps and the sidecar `start.json` that vouches for them. Standard library only."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from datetime import datetime

from firemine import config as firemine_config
from overgear import arms, cli, flags, fsio, handoff, jobs, kl, ncnumerics, numerics, paths, phases, rules, series, workloads
from overgear.campaign import Campaign
from overgear.common import now as _now, say as _say

ENGINE = ncnumerics.ENGINE
SAME_DIR, RECORD_FILE, RECORD_VERSION = "same", "SAME.json", 1
SAME, FAR, UNSURE, NOT_CHECKED = "same", "far", "unsure", "not checked"
BASE, NEW = "base", "new"
READ, DECODE = ncnumerics.READ, ncnumerics.DECODE
PATHS = ncnumerics.PATHS
# The base's start has every item a second time, under the name of the first with this word before its path.
AGAIN = "-again"
# The record's own words, and the keys of a record.
RECORD_KEYS = ("version", "slug", "name", "made", "says", "sentence", "key", "reused_from", "base", "new", "argv", "left_out", "items", "rules", "figures", "rows", "worst", "seconds")
# The short items: how many, and, when they are made from the shipped texts, the files of each (joined by blank lines), the tokens of its prompt and the tokens that are forced after it.
SHORT_ITEMS = 3
SHORT_GROUPS = (("quick", ("quick.txt", "italiano.txt", "code.txt", "math.txt")), ("u2", tuple("u2_%02d.txt" % number for number in range(1, 6))),
                ("u5", tuple("u5_%02d.txt" % number for number in range(1, 6))))
SHORT_IDS, SHORT_FORCED = 64, 192
# The long item: the most seconds of reading that going past `--kv-init` may cost, the reading speed taken when the base has no cold read of its own, and the tokens of the long item when it does not go that far
# (past 2,048, where the attention of the architecture chooses its positions).
LONG_READ_S, READ_TOK_S, LONG_SPARSE = 40.0, 700.0, 12000
# The limits that a verdict is made by: the rules of `kl` that it reads, which a record keeps and its key holds.
JUDGED_RULES = ("floor_within", "floor_degraded", "floor_top1_points", "degraded_top1_points", "zero_floor_kl_max", "zero_floor_top1_min_pct", "flip_margin_nats", "topk")
# How many of the worst rows of each path the record keeps.
WORST_ROWS = 5


class SameError(ValueError):
    pass


ERRORS = phases.ERRORS + (SameError, ncnumerics.NcNumericsError)


def same_dir(campaign_dir: str, name: str) -> str:
    """The directory of the check `name`: `<campaign>/same/<name>/`."""
    return os.path.join(campaign_dir, SAME_DIR, name)


# ------------------------------------------------------------------ the records

def read_record(path: str) -> dict:
    """`SAME.json` at `path`. SameError for a file that is not there, not JSON, of another version or without its keys."""
    try:
        with open(path, encoding="utf-8") as stream:
            found = json.load(stream)
    except OSError as error:
        raise SameError("cannot read %s: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise SameError("%s is not valid JSON: %s" % (path, error)) from None
    if not isinstance(found, dict) or found.get("version") != RECORD_VERSION or set(found) != set(RECORD_KEYS):
        raise SameError("%s is not a record of this check (version %d with the keys of `overgear.same.RECORD_KEYS`)" % (path, RECORD_VERSION))
    return found


def records(campaign_dir: str) -> list:
    """`[(path, record)]` of every check of the campaign that can be read, in the order of their directories' names; a directory with no record or a record that cannot be read is not one."""
    root = os.path.join(campaign_dir, SAME_DIR)
    found = []
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        path = os.path.join(root, name, RECORD_FILE)
        if os.path.isfile(path):
            try:
                found.append((path, read_record(path)))
            except SameError:
                continue
    return found


def find_record(campaign_dir: str, key: dict, skip: str | None = None) -> tuple | None:
    """`(path, record)` of the newest check of the campaign (not the file `skip`) whose `key` is `key`, with a verdict (`same`, `far` or `unsure`; a `not checked` is never looked up), None for none."""
    found = [(path, record) for path, record in records(campaign_dir) if record["key"] == key and record["says"] in (SAME, FAR, UNSURE) and path != skip]
    return max(found, key=lambda each: each[1]["made"]) if found else None


def far_sentence(campaign_dir: str, arm_records: dict) -> str | None:
    """The sentence that `series` puts in every cell of a comparison when an arm runs an engine that a check found far from its base: `arm_records` is `{name: arm.json}`, an arm whose
    `binary_sha256` is the identity of the new engine of a `far` record is one. None when none is, and for a campaign with no check."""
    said = []
    for path, record in records(campaign_dir):
        if record["says"] != FAR:
            continue
        figures = "; ".join("the %s path is %s: mean KL20 %.5f against %.5f of the base's own repetition" % (which, found["class"], found["new"]["mean"], found["floor"]["mean"])
                            for which, found in record["figures"].items() if found["class"] != "within")
        for name, arm in arm_records.items():
            if arm.get("binary_sha256") and arm["binary_sha256"] == record["new"]["identity"]:
                said.append("arm %s runs an engine that the check %s found far from its base's (%s): the engine may no longer compute the model; run its numerics before any speed counts"
                            % (name, os.path.relpath(path, campaign_dir), figures))
    return "; ".join(said) or None


def summary(record: dict, path: str | None) -> dict:
    """What an exploration's own record keeps of a check: `{"says", "sentence", "file", "reused_from"}`."""
    return {"says": record["says"], "sentence": record["sentence"], "file": path, "reused_from": record["reused_from"]}


# ------------------------------------------------------------------ what is compared

@dataclasses.dataclass
class Against:
    """The base of a check: the variant that its binary is of (None for the pinned engine) and the speed at which its cold reads read a prompt, tok/s (None when it has none)."""
    variant: str | None = None
    read_tok_s: float | None = None


def read_speed(arm: dict) -> float | None:
    """The median speed of the cold reads of an `arm.json` (`requests[].read.tok_s`), None when it has none."""
    found = sorted(request["read"]["tok_s"] for request in arm.get("requests") or [] if isinstance(request.get("read"), dict) and isinstance(request["read"].get("tok_s"), (int, float)))
    return found[len(found) // 2] if found else None


def against_of(base: dict) -> Against:
    """The base of a check from the `arm.json` of an arm that ran."""
    return Against(base.get("variant"), read_speed(base))


def judged_rules(kl_rules: dict) -> dict:
    return {key: kl_rules[key] for key in JUDGED_RULES}


def long_count(args: list, read_tok_s: float | None) -> tuple:
    """`(tokens, why)` of the long item for a start with the arm's arguments `args`: `--kv-init` and `ncnumerics.LONG_PAST` more when the arm grows its context (`--elastic 1`) and that is at most
    `LONG_READ_S` seconds of reading at `read_tok_s` (`READ_TOK_S` for None) and fits the context with the forced tokens, else `LONG_SPARSE` tokens (at most what the context holds)."""
    cap = ncnumerics.flag_int(args, "--ctx", 8192) - ncnumerics.LONG_FORCED
    speed = read_tok_s or READ_TOK_S
    kv = ncnumerics.kv_init(args)
    if kv is None:
        return min(LONG_SPARSE, cap), "%d tokens: the arm has no --elastic, so nothing grows past a --kv-init" % min(LONG_SPARSE, cap)
    past = kv + ncnumerics.LONG_PAST
    seconds = past / speed
    if past <= cap and seconds <= LONG_READ_S:
        return past, "%d tokens, %d past --kv-init %d: about %d s of reading at %d tok/s" % (past, ncnumerics.LONG_PAST, kv, round(seconds), round(speed))
    return min(LONG_SPARSE, cap), "%d tokens, short of --kv-init %d: %d tokens (past it) would be about %d s of reading at %d tok/s, over the %d s that a check may spend" % (
        min(LONG_SPARSE, cap), kv, past, round(seconds), round(speed), LONG_READ_S)


def numerics_files(campaign: Campaign) -> tuple | None:
    """`(directory, prompts, long)` of the campaign's own `engine-numerics*` directory (the phase's first, then the others by name) whose plan names the model files of the campaign and that has `ids.jsonl`
    (with the reference's continuations) and `long.jsonl`; None for none."""
    names = sorted(name for name in os.listdir(campaign.dir) if name == ncnumerics.RECORD_DIR or name.startswith(ncnumerics.RECORD_DIR + "-"))
    for name in sorted(names, key=lambda each: (each != ncnumerics.RECORD_DIR, each)):
        directory = os.path.join(campaign.dir, name)
        try:
            if ncnumerics.read_plan(directory, campaign.state["slug"], None)["model"] != campaign.state["invariants"]["files"]:
                continue
            return directory, ncnumerics.read_prompts(os.path.join(directory, numerics.IDS_FILE)), ncnumerics.read_prompts(os.path.join(directory, ncnumerics.LONG_FILE))[0]
        except (ncnumerics.NcNumericsError, KeyError, TypeError):
            continue
    return None


def _text_of(files: tuple) -> bytes:
    pieces = []
    for file in files:
        with open(os.path.join(workloads.PROMPT_DIR, file), "rb") as stream:
            pieces.append(stream.read().strip())
    return b"\n\n".join(pieces) + b"\n"


def make_items(campaign: Campaign, config: dict, model: str, count: int, why: str) -> dict:
    """The prompts of a check: `{"prompts": [rows of ids.jsonl], "long": the long row, "from", "long_why"}`: three prompts of the campaign's numerics directory (`numerics_files`) with the reference's own
    continuations, or the ones that the engine's tokenizer makes of the shipped texts (`SHORT_GROUPS`) with the text's own next tokens; and the long item, `count` tokens (`why` is what the record says
    of that): the directory's long prompt cut to the count when it has enough tokens, else the long text as `ncnumerics.make_long` makes it. NcNumericsError for a tokenizer that does not run and a
    text that is too short."""
    found = numerics_files(campaign)
    if found is not None:
        directory, rows, long = found
        chosen = ncnumerics.select(rows, min(SHORT_ITEMS, len(rows)))
        prompts = [{"name": row["name"], "ids": list(row["ids"]), "cont": list(row["cont"])} for row in chosen]
        source = "three prompts of the numerics directory %s, with the reference's own continuations forced" % directory
        whole = long["ids"] + long["cont"]
        if len(whole) >= count + ncnumerics.LONG_FORCED:
            return {"prompts": prompts, "long": {"name": ncnumerics.LONG_NAME, "ids": whole[:count], "cont": whole[count:count + ncnumerics.LONG_FORCED]},
                    "from": source + ", and its long prompt cut to %d tokens" % count, "long_why": why}
        made = ncnumerics.make_long(config, model, count)
        return {"prompts": prompts, "long": {"name": made["name"], "ids": made["ids"], "cont": made["cont"]},
                "from": source + ", and, its long prompt having %d tokens, the long text of %s as the engine's tokenizer makes it" % (len(whole), ncnumerics.LONG_TEXT), "long_why": why}
    prompts = []
    for name, files in SHORT_GROUPS[:SHORT_ITEMS]:
        ids = ncnumerics.tokenize(config, model, _text_of(files), "the short prompt %s" % name)
        if len(ids) < SHORT_IDS + SHORT_FORCED:
            raise ncnumerics.NcNumericsError("the short prompt %s cannot be made: its texts are %d tokens and the check needs %d" % (name, len(ids), SHORT_IDS + SHORT_FORCED))
        prompts.append({"name": name, "ids": ids[:SHORT_IDS], "cont": ids[SHORT_IDS:SHORT_IDS + SHORT_FORCED]})
    long = ncnumerics.make_long(config, model, count)
    return {"prompts": prompts, "long": {"name": long["name"], "ids": long["ids"], "cont": long["cont"]},
            "from": "the engine's tokenizer, from the texts that overgear ships for its workloads (%s, and %s for the long item), the forced ids being the text's own next tokens"
                    % (", ".join(name for name, _ in SHORT_GROUPS[:SHORT_ITEMS]), ncnumerics.LONG_TEXT), "long_why": why}


def again(row: dict) -> dict:
    """The row of the second copy of a prompt: the same ids and continuation under another name."""
    return {**row, "name": row["name"] + AGAIN}


def lists_of(found: dict) -> dict:
    """The items of each engine's start, `{"base": (prompts, long), "new": (prompts, long)}`, as `ncnumerics.Check.set_items` takes them: the new engine's every item once, the base's twice (the second
    copies after the first, the long item's last)."""
    prompts, long = found["prompts"], found["long"]
    return {NEW: (prompts, long), BASE: (prompts + [long] + [again(row) for row in prompts], again(long))}


# ------------------------------------------------------------------ the judgement

def _items_of(prompts: list, long: dict) -> list:
    return prompts + [long]


def judge(found: dict, base: dict, new: dict, kl_rules: dict) -> dict:
    """The figures of the check: `found` is `make_items`' answer, `base` and `new` the dumps of the two starts (`Check.dumps`: `{(prompt, path): {"rows": {position: kl.Row}, ...}}`, the base's with the second
    copies under `<prompt>-again`). For each path (`READ`, `DECODE`): `{"new", "floor", "class", "flips"}`, the new engine's rows against the base's first and the base's second against its first (`kl.summary` of
    the same positions, those that the base's own read does not force, `ncnumerics.own_rows`), `kl.floor_class` of the first by the second (`worse` when it is within and its confident flips are more than the limit that
    `ncnumerics.long_limits` makes of the floor's), and the limit of the flips. Returns `{"counted", "paths", "rows", "worst"}`; `paths` is None when no position is left to compare. `rows` has a line for each item
    and path (`{"item", "path", "counted", "mean_kl20", "floor_mean_kl20", "top1_pct", "floor_top1_pct", "class"}`: the class that the item has alone, which says where to look and decides nothing) and `worst` the rows with the largest KL20 of each path."""
    margin, topk = kl_rules["flip_margin_nats"], kl_rules["topk"]
    dumps = {path: {1: {}, 2: {}, 3: {}} for path in PATHS}
    for row in _items_of(found["prompts"], found["long"]):
        for path in PATHS:
            dumps[path][1][row["name"]] = base[(row["name"], path)]["rows"]
            dumps[path][2][row["name"]] = base[(row["name"] + AGAIN, path)]["rows"]
            dumps[path][3][row["name"]] = new[(row["name"], path)]["rows"]
    lengths, ref, other, mine, kept_by = {}, {path: {} for path in PATHS}, {path: {} for path in PATHS}, {path: {} for path in PATHS}, {}
    for row in _items_of(found["prompts"], found["long"]):
        kept, rows = ncnumerics.own_rows(row, dumps)
        if not kept:
            continue
        lengths[row["name"]], kept_by[row["name"]] = len(row["ids"]), kept
        for path in PATHS:
            ref[path].update(rows(path, 1))
            other[path].update(rows(path, 2))
            mine[path].update(rows(path, 3))
    counted = sum(len(kept) for kept in kept_by.values())
    if not counted:
        return {"counted": 0, "paths": None, "rows": [], "worst": []}
    paths_, rows_, worst = {}, [], []
    for path in PATHS:
        floor_points, new_points = kl.positions(ref[path], other[path], lengths, margin, topk), kl.positions(ref[path], mine[path], lengths, margin, topk)
        floor, engine = kl.summary(floor_points), kl.summary(new_points)
        limit = ncnumerics.long_limits(ncnumerics.worst_of([floor]), kl_rules)
        word = kl.floor_class(engine, floor, kl_rules)
        if word == "within" and engine["flips"] > limit["flips"]:
            word = "worse"
        paths_[path] = {"new": ncnumerics.short_summary(engine), "floor": ncnumerics.short_summary(floor), "class": word, "flips": {"new": engine["flips"], "floor": floor["flips"], "limit": limit["flips"]}}
        for name in kept_by:
            here, there = kl.summary([point for point in new_points if point["name"] == name]), kl.summary([point for point in floor_points if point["name"] == name])
            rows_.append({"item": name, "path": path, "counted": here["n"], "mean_kl20": here["mean"], "floor_mean_kl20": there["mean"], "top1_pct": here["top1"], "floor_top1_pct": there["top1"],
                          "class": kl.floor_class(here, there, kl_rules)})
        by_key = {(name, each.pos): each for name, found_rows in ref[path].items() for each in found_rows}
        for point in sorted(new_points, key=lambda each: -each["kl"])[:WORST_ROWS]:
            top_p, margin_nats = ncnumerics.top_figures(by_key[(point["name"], point["pos"])])
            worst.append({"item": point["name"], "path": path, "k": point["pos"] - (lengths[point["name"]] - 1), "kl20": point["kl"], "top1": point["top1"], "flip": point["flip"], "base_top1_p": top_p,
                          "base_margin_nats": margin_nats})
    return {"counted": counted, "paths": paths_, "rows": rows_, "worst": worst}


def verdict_word(paths_: dict | None) -> str:
    """`same` when every path is within, `far` when one is degraded, else `unsure` (and `unsure` when no row was left to compare)."""
    if paths_ is None:
        return UNSURE
    classes = [found["class"] for found in paths_.values()]
    return FAR if "degraded" in classes else SAME if all(word == "within" for word in classes) else UNSURE


def _figure(path: str, found: dict) -> str:
    """One path in words: its class, the new engine's figures and the base's own repetition beside them."""
    new, floor = found["new"], found["floor"]
    return "the %s path is %s: mean KL20 %.5f against %.5f between the base's own two runs, p95 %.5f against %.5f, top-1 %.1f %% against %.1f %%, %d confident flips (at most %d)" % (
        path, found["class"], new["mean"], floor["mean"], new["p95"], floor["p95"], new["top1"], floor["top1"], new["flips"], found["flips"]["limit"])


def _where(judged: dict, bad: list) -> str:
    """What to look at when the paths in `bad` are not within: the code that only that path runs, or what both share, and the items that are not within on those paths."""
    if len(bad) == len(PATHS):
        what = "what both paths share (the weights, the K/V cache, the attention, the experts)"
    elif bad == [DECODE]:
        what = "what only the decode path runs (the kernels of one token a step and of a verify window of the drafts: short batches with Q8 activations)"
    else:
        what = "what only the read path runs (the chunked pass over a prompt)"
    names = sorted({row["item"] for row in judged["rows"] if row["path"] in bad and row["class"] != "within"})
    if names == [ncnumerics.LONG_NAME]:
        which = "only the long item is not within there: look at the attention past 2,048 tokens and at the memory that grows past --kv-init"
    elif names:
        which = "not within there: %s" % ", ".join(names)
    else:
        which = "no item is not within alone: the figure is of the pool of rows"
    return "look at %s; %s" % (what, which)


def sentence_of(says: str, judged: dict, items: dict, left_out: list) -> str:
    """The sentence of a verdict: the figures of each path against the base's own repetition, and for `far` and `unsure` what to look at and what comes next. `left_out` are the options that the
    base's engine does not name."""
    if judged["paths"] is None:
        return ("unsure: no position was left to compare (the base's own read forces every position of the continuations), so nothing shows that the new engine computes the base's distributions; "
                "the numerics (ncnumerics) come before any adoption")
    figures = "; ".join(_figure(path, found) for path, found in judged["paths"].items())
    rows = "%d rows of %d items, the long one of %d tokens" % (judged["counted"], len(items["prompts"]) + 1, len(items["long"]["ids"]))
    left = " (options that the base's engine does not name were left out for it: %s)" % ", ".join(left_out) if left_out else ""
    bad = [path for path, found in judged["paths"].items() if found["class"] != "within"]
    if says == SAME:
        return "same: the new engine computes the base's distributions within the base's own repetition: %s; %s%s" % (figures, rows, left)
    if says == FAR:
        return "far: the new engine does not compute the base's distributions: %s; %s%s; %s; no speed is read" % (figures, rows, left, _where(judged, bad))
    return ("unsure: the new engine is worse than the base's own repetition and not degraded: %s; %s%s; %s; the numerics (ncnumerics) come before any adoption"
            % (figures, rows, left, _where(judged, bad)))


# ------------------------------------------------------------------ what a check needs and does

@dataclasses.dataclass
class Pending:
    """A check that is planned: `record` is its answer when it needs no start (not checked, found in the campaign, made before), else the starts to make."""
    directory: str
    record: dict | None = None
    base: object = None
    new: object = None
    found: dict | None = None
    key: dict | None = None
    start: dict | None = None


def _not_checked(campaign: Campaign, name: str, why: str, base: dict | None = None, new: dict | None = None, key: dict | None = None) -> dict:
    """The record of a check that was not made: one sentence, `not checked: ...`."""
    return {"version": RECORD_VERSION, "slug": campaign.state["slug"], "name": name, "made": _now(), "says": NOT_CHECKED, "sentence": "not checked: " + why, "key": key, "reused_from": None,
            "base": base, "new": new, "argv": None, "left_out": [], "items": None, "rules": None, "figures": None, "rows": [], "worst": [], "seconds": None}


def _engine_of(launch: dict, variant: str | None) -> dict:
    return {"identity": launch["identity"], "exe": launch["exe"], "variant": variant}


def _doc(campaign: Campaign, spec: arms.ArmSpec, options: dict, kv: str, frozen: dict) -> dict:
    """The plan that `ncnumerics.Check` reads, for a start of the arm `spec`: its arm, the frozen rules, and the options and K/V type of the new arm, which both starts must have."""
    return {"slug": campaign.state["slug"], "name": None, "arm": dataclasses.asdict(spec), "options": options, "kv": kv, "rules": frozen}


def _command(slug: str, name: str) -> str:
    return "scripts/overgear run %s -- same-run %s <arm-file> --against <base-arm-file> --name %s" % (slug, slug, name)


def prepare(campaign: Campaign, config: dict, spec: arms.ArmSpec, against: Against, frozen: dict, name: str, root: str = "/", note=print) -> Pending | None:
    """Plan the check of the arm `spec` against the base `against`, which needs no GPU: None when there is nothing to check (the arm is not strata-nemochonk's, or its binary is the base's), else a `Pending`
    whose `record` is the answer when no start is needed: not checked (an engine without `--dump-list`, an arm or an engine that cannot be planned, words that the forced decode refuses), found in the
    campaign for the same key (`find_record`: copied to this check's directory, `reused_from` says where from), or made before under this name. SameError for the directory of another pair under this name."""
    if spec.engine != ENGINE:
        return None
    directory = same_dir(campaign.dir, name)
    invariants = campaign.state["invariants"]
    base_spec = dataclasses.replace(spec, variant=against.variant)
    try:
        new_launch = ncnumerics.planned_launch(spec, os.path.join(directory, NEW, ncnumerics.ARM_DIR), config, root, invariants, False)
        base_launch = ncnumerics.planned_launch(base_spec, os.path.join(directory, BASE, ncnumerics.ARM_DIR), config, root, invariants, False)
    except ncnumerics.NcNumericsError as error:
        return Pending(directory, _not_checked(campaign, name, "an engine of the pair cannot be planned: %s" % error))
    if new_launch["identity"] == base_launch["identity"]:
        return None
    base_note, new_note = _engine_of(base_launch, against.variant), _engine_of(new_launch, spec.variant)
    try:
        helps = {BASE: flags.help_text(base_launch["exe"]), NEW: flags.help_text(new_launch["exe"])}
        for which, launch in ((BASE, base_launch), (NEW, new_launch)):
            if ncnumerics.LIST_FLAG not in helps[which]:
                raise SameError("the %s engine %s was built without %s: its --help does not name it, so its distributions cannot be dumped from one load (a mode of firemine's patches, %s; build it "
                                "with them: %s)" % ("base's" if which == BASE else "new", launch["exe"], ncnumerics.LIST_FLAG, ncnumerics.PATCH_DIR, ncnumerics.BUILD_SCRIPT))
        known = ncnumerics.listed(helps[BASE])
        ncnumerics.start_argv(new_launch)  # the arm's words that the forced decode refuses are refused here
        kv = ncnumerics.launch_kv(new_launch["args"])
        options = ncnumerics.arm_options(config, spec)
        ncnumerics.draft_min_p(new_launch["args"])
        count, long_why = long_count(new_launch["args"], against.read_tok_s)
        found = make_items(campaign, config, invariants["model"], count, long_why)
    except flags.FlagsError as error:
        return Pending(directory, _not_checked(campaign, name, "the --help of an engine cannot be read: %s" % error, base_note, new_note))
    except (SameError, ncnumerics.NcNumericsError) as error:
        return Pending(directory, _not_checked(campaign, name, str(error), base_note, new_note))
    lists = lists_of(found)
    texts = {which: ncnumerics.list_text(ncnumerics.items(*lists[which])) for which in (BASE, NEW)}
    argv = {BASE: ncnumerics.start_argv(base_launch, known)[1:], NEW: ncnumerics.start_argv(new_launch)[1:]}
    key = {"base": base_launch["identity"], "new": new_launch["identity"], "argv": argv, "items": hashlib.sha256((texts[BASE] + "\0" + texts[NEW]).encode("ascii")).hexdigest(),
           "rules": judged_rules(frozen["kl"])}
    own = os.path.join(directory, RECORD_FILE)
    made = read_record(own) if os.path.exists(own) else None
    if made is not None and made["says"] != NOT_CHECKED:  # a `not checked` is no result: what it lacked may be there now
        if made["key"] != key:
            raise SameError("%s holds the check of another pair (or of other options, items or limits): give another name" % own)
        return Pending(directory, made)
    earlier = find_record(campaign.dir, key)
    if earlier is not None:
        copy = {**earlier[1], "slug": campaign.state["slug"], "name": name, "made": _now(), "reused_from": earlier[0]}
        os.makedirs(directory, exist_ok=True)
        fsio.write_json(own, copy)
        note("same %s: the pair was checked before (%s): %s" % (name, earlier[0], earlier[1]["says"]))
        return Pending(directory, copy)
    checks = {}
    for which, launch, variant, words in ((BASE, base_launch, against.variant, known), (NEW, new_launch, spec.variant, None)):
        check = ncnumerics.Check(campaign, config, _doc(campaign, dataclasses.replace(spec, variant=variant), options, kv, frozen), os.path.join(directory, which), root, note)
        check.label, check.known, check.command = "same (%s)" % ("the base's engine" if which == BASE else "the new engine"), words, _command(campaign.state["slug"], name)
        checks[which] = check
    return Pending(directory, None, checks[BASE], checks[NEW], found, key,
                   {"base": base_note, "new": new_note, "argv": {BASE: [base_launch["exe"]] + argv[BASE], NEW: [new_launch["exe"]] + argv[NEW]},
                    "left_out": ncnumerics.unlisted(base_launch["args"], known), "rules": judged_rules(frozen["kl"]), "kl": frozen["kl"]})


def execute(pending: Pending, rid, note=print) -> dict:
    """Make the starts that a `Pending` needs, one of each engine (`ncnumerics.Check.start`, in the hold `rid`; a start whose dumps are there and vouched for is not made again), judge them and write `SAME.json`.
    Returns the record. SameError for a start that fails (the engine's exit, a cut or wrong dump, the memory guard, a time-out): the reason, and no record."""
    base, new, found, plan = pending.base, pending.new, pending.found, pending.start
    lists = lists_of(found)
    began = datetime.now().astimezone()
    try:
        for which, check in ((BASE, base), (NEW, new)):
            check.prepare()
            check.set_items(*lists[which])
        for number, (which, check) in enumerate(((BASE, base), (NEW, new)), 1):
            if check.done(1):
                note("same: the %s engine's dumps are there and vouched for: not made again" % which)
            else:
                check.start(1, rid, "%d of 2" % number)
        judged = judge(found, base.dumps(1), new.dumps(1), plan["kl"])
    except (ncnumerics.NcNumericsError, kl.KLError) as error:
        raise SameError("%s" % error) from None
    says = verdict_word(judged["paths"])
    record = {"version": RECORD_VERSION, "slug": base.campaign.state["slug"], "name": os.path.basename(pending.directory), "made": _now(), "says": says,
              "sentence": sentence_of(says, judged, found, plan["left_out"]), "key": pending.key, "reused_from": None, "base": plan["base"], "new": plan["new"], "argv": plan["argv"],
              "left_out": plan["left_out"], "items": {"from": found["from"], "prompts": [{"name": row["name"], "ids": len(row["ids"]), "forced": len(row["cont"])} for row in found["prompts"]],
                                                      "long": {"tokens": len(found["long"]["ids"]), "forced": len(found["long"]["cont"]), "kv_init": ncnumerics.kv_init(base.launched["args"]),
                                                               "why": found["long_why"]},
                                                      "base_items": len(base.items), "new_items": len(new.items), "counted": judged["counted"]},
              "rules": plan["rules"], "figures": judged["paths"], "rows": judged["rows"], "worst": judged["worst"], "seconds": round((datetime.now().astimezone() - began).total_seconds(), 1)}
    os.makedirs(pending.directory, exist_ok=True)
    fsio.write_json(os.path.join(pending.directory, RECORD_FILE), record)
    return record


def verify(campaign: Campaign, config: dict, spec: arms.ArmSpec, against: Against, frozen: dict, name: str, root: str = "/", note=print, hold=None) -> dict | None:
    """The check of the arm `spec` against the base `against` under the name `name`: None when there is nothing to check (`prepare`), else the record (`SAME.json` of `same/<name>/`, written). The starts
    are made in a hold of the GPU: `hold()` is a context manager that yields the reservation (`launcher.check_held` asks about it), which a caller that holds the GPU already gives
    (`contextlib.nullcontext(rid)`); by default it is `series.gpu_hold`, taken here and only when a start is to be made (a check that needs none holds nothing). SameError for a start that fails."""
    pending = prepare(campaign, config, spec, against, frozen, name, root, note)
    if pending is None:
        return None
    if pending.record is not None:
        if pending.record["says"] == NOT_CHECKED:
            os.makedirs(pending.directory, exist_ok=True)
            fsio.write_json(os.path.join(pending.directory, RECORD_FILE), pending.record)
        return pending.record
    with (hold or (lambda: series.gpu_hold(campaign, config, "overgear same %s of %s" % (name, campaign.state["slug"]), note)))() as rid:
        return execute(pending, rid, note)


def record_path(campaign: Campaign, name: str) -> str:
    return os.path.join(same_dir(campaign.dir, name), RECORD_FILE)


# ------------------------------------------------------------------ the commands

def _spec(path: str) -> arms.ArmSpec:
    """The arm in the file `path` (the fields of an `ArmSpec`), as `ncnumerics` reads an arm: its workloads are no concern of the check."""
    spec = series.spec_file(path, numerics.PLACEHOLDER_WORKLOADS, replace_workloads=True)
    arms.check_spec(spec)
    if spec.engine != ENGINE:
        raise SameError("arm %s runs %s: this check is of %s" % (spec.name, spec.engine, ENGINE))
    return spec


def submit(campaign: Campaign, config: dict, arm_file: str, base_file: str, name: str | None = None, root: str = "/") -> dict:
    """The command `same`: check everything that can be checked before the GPU is asked for, then submit `same-run`. Returns `{"job", "name", "warnings"}`. The model that drives the command is refused first when
    it is the campaign's own; the two arms must be of this engine and of one model file, and the name must be free or hold the check of the same pair."""
    handoff.refuse_own_driver(campaign, config, os.environ)
    status = campaign.state["phases"]["intake"]["status"]
    if status != "done":
        raise SameError("intake is %s: the arms are checked against the files of the model, which a finished intake recorded; next: %s" % (status, campaign.next_step()))
    spec, base = _spec(arm_file), _spec(base_file)
    if base.model_id != spec.model_id:
        raise SameError("the base arm is of the model %s and the arm of %s: the check compares two engines on one model" % (base.model_id, spec.model_id))
    name = name or spec.name
    arms.check_spec(dataclasses.replace(spec, name=name))
    warned = phases.check_arms(config, [spec], root, campaign)
    job = jobs.submit(campaign, ["same-run", campaign.state["slug"], os.path.abspath(arm_file), "--against", os.path.abspath(base_file), "--name", name])
    return {"job": job, "name": name, "warnings": warned}


def run(campaign: Campaign, config: dict, arm_file: str, base_file: str, name: str, root: str = "/", note=_say) -> dict | None:
    """The job `same-run`: the check of the arm in `arm_file` against the engine of the base in `base_file` (its variant: the options are the arm's), under `name`. Returns the record, None when the two
    binaries are the same. A check that has its record is not made again, and a pair that was checked is copied (`prepare`)."""
    spec, base = _spec(arm_file), _spec(base_file)
    spec = dataclasses.replace(spec, name=name)
    arms.check_spec(spec)
    return verify(campaign, config, spec, Against(base.variant), rules.resolve({}), name, root, note)


def describe(record: dict | None, path: str) -> list:
    """The lines `same-run` prints."""
    if record is None:
        return ["same: the arm and the base run one binary: there is nothing to compare"]
    lines = ["same %s: %s" % (record["name"], record["sentence"])]
    if record["reused_from"]:
        lines.append("  copied from %s: the pair was checked before and nothing was loaded" % record["reused_from"])
    if record["left_out"]:
        lines.append("  left out for the base's engine: %s" % ", ".join(record["left_out"]))
    if record["items"]:
        lines.append("  items: %s; the long one: %s" % (record["items"]["from"], record["items"]["long"]["why"]))
    lines.append("file: " + path)
    return lines


def _cmd_same(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    found = submit(campaign, firemine_config.load(), args.arm_file, args.against, args.name, root=args.root)
    for arm, why in found["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, found["job"])
    return 0


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock and the reservation
        record = run(campaign, firemine_config.load(), args.arm_file, args.against, args.name, root=args.root)
    for line in describe(record, record_path(campaign, args.name)):
        print(line)
    return 1 if record is not None and record["says"] == FAR else 0


def register(subparsers) -> None:
    def common(command: argparse.ArgumentParser, name_required: bool) -> None:
        command.add_argument("slug")
        command.add_argument("arm_file", metavar="arm-file", help="the new arm, a JSON object with the fields of an ArmSpec: the binary is its variant's and the options are its own")
        command.add_argument("--against", required=True, metavar="<arm.json>", help="the base arm, whose variant is the engine that the new one is compared with (its options are not used)")
        command.add_argument("--name", required=name_required, help="the name of the check, one directory name under same/ (default: the new arm's name)")
        command.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    common(cli.add_command(subparsers, "same", "does a changed strata-nemochonk engine compute the distributions of its base, before a speed is read: check it and submit the job same-run",
                           cli.guarded(_cmd_same, ERRORS)), False)
    common(cli.add_command(subparsers, "same-run", "the job of `same`: one start of each engine with --dump-list, the forced decodes judged against the base's own repetition, SAME.json",
                           cli.guarded(_cmd_run, ERRORS)), True)

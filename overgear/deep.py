"""The judge of a llama.cpp patch on deep texts: what `overgear.numerics` adds to a plan whose arm runs a variant that its base does not.

The short prompts of the gate say nothing of a kernel that is wrong only when the cache is deep, and the gate's own ratios refuse every honest change of rounding there: a floor of another batch size is not the noise
of the K/V cache's type (PITFALLS.md). So an arm of a patch reads five frozen texts of this repository (`TEXTS`) too, 12,288 tokens of each, and the 512 positions after them are scored against the same file on the
same card with an f16 cache (the reference), beside the base's own run: once as the prompt is read (`score`) and once as the answer is written (`score1`, with the arm's window). `judge` is the rule, written before the runs
it was first used on; its numbers are `RULES.json`'s, `deep`.

`plan` and `judge` are pure. `Runs` makes the runs that are missing, inside the hold of its caller, and keeps each in `<lab>/deep/<16 hex digits>/` with the `KEY.json` that the digits are the sha256 of, so that the next
patch over the same base makes its own runs alone. This module imports `overgear.numerics` inside its functions: that one imports it at its top.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random

from overgear import fsio, kl, paths, thinking, workloads

TEXTS = ("deep_prose.txt", "deep_procedure.txt", "deep_python.txt", "deep_javascript.txt", "deep_italian.txt")
DIRECTORY = "deep"
ROWS_FILE, KEY_FILE, IDS_FILE = "rows.tsv", "KEY.json", "ids.jsonl"
# The two paths of an answer and the mode of `ref_tool` that takes each.
PATHS = {"reading": "score", "step": "score1"}
NO_LOSS, LOSS, NOT_SETTLED = "no loss", "loss", "not settled"
IN_RAM = "not judged in the depth: experts are in the RAM"
OLD_PLAN = "not judged in the depth: the plan was made before the deep texts were"
SECOND = ".2"  # after the name of a text: its second window


# ------------------------------------------------------------------ the rule

def _interval(values: list, limits: dict) -> tuple:
    """The 95 % interval of the mean of `values` (lists of positions, one for each text): their blocks of `block_tokens` positions, drawn together with replacement, as many as there are, `bootstrap` times."""
    size, n = limits["block_tokens"], limits["bootstrap"]
    blocks = [math.fsum(text[at:at + size]) / len(text[at:at + size]) for text in values for at in range(0, len(text), size)]
    rng = random.Random(limits["seed"])
    means = sorted(math.fsum(rng.choices(blocks, k=len(blocks))) / len(blocks) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def _measure(values: list, limits: dict) -> dict:
    low, high = _interval(values, limits)
    every = [value for text in values for value in text]
    return {"mean": math.fsum(every) / len(every), "low": low, "high": high}


def figures(measure: dict) -> str:
    """`+0.0076 [+0.0023 +0.0137]`: a mean with its interval."""
    return "%+.4f [%+.4f %+.4f]" % (measure["mean"], measure["low"], measure["high"])


def judge(texts: dict[str, list[tuple]], limits: dict) -> dict:
    """What the rule says of an arm (RULES.md, "The answer-changing gate"). `texts` has the positions of each text in their order, each `(distance of the base, distance of the arm, own token of the base, own token of the
    arm)`: the KL20 to the reference and the logarithm of the probability of the text's own next token. `limits` is the `deep` of the rules. Both measures are nats a token, arm minus base, above 0 where the arm is worse.
    Returns `{"says", "reasons", "distance", "own", "texts", "outliers", "identical"}`. A base that is at 0 everywhere is its own reference (its cache is f16): its distance does not judge."""
    cap = limits["cap_nats"]
    distance = {name: [min(arm, cap) - min(base, cap) for base, arm, _, _ in rows] for name, rows in texts.items()}
    own = {name: [base - arm for _, _, base, arm in rows] for name, rows in texts.items()}
    every = [row for rows in texts.values() for row in rows]
    itself = all(row[0] == 0 for row in every)
    found = {"distance": _measure(list(distance.values()), limits), "own": _measure(list(own.values()), limits)}
    alone = {name: _measure([values], limits) for name, values in distance.items()}
    worse, better = (sum(1 for base, arm, _, _ in every if (arm > cap) is there and (base > cap) is not there) for there in (True, False))
    tosses = worse + better
    chance = sum(math.comb(tosses, heads) for heads in range(worse, tosses + 1)) / 2 ** tosses
    losses, opens, notes = [], [], []
    for key, what, limit in (("distance", "the distance from the reference", limits["distance_nats"]), ("own", "the text's own tokens", limits["own_nats"])):
        if key == "distance" and itself:
            notes.append("the base's cache is f16 already, so it is its own reference: the distance (%s nat a token) does not judge" % figures(found[key]))
            continue
        said = "%s: %s nat a token, limit %g" % (what, figures(found[key]), limit)
        if found[key]["low"] > limit:
            losses.append(said)
        elif found[key]["high"] > limit:
            opens.append(said)
        elif found[key]["low"] > 0:
            notes.append(said + ": worse beyond doubt, and within the limit")
        if key == "distance":
            losses += ["%s on %s alone: %s nat a token, limit %g" % (what, name, figures(each), limit) for name, each in alone.items() if each["low"] > limit]
    if worse > better and chance < limits["outlier_chance"]:
        losses.append("%d positions are above %g nat from the reference in the arm only and %d in the base only: a coin gives that in %.2g %% of cases, limit %g %%"
                      % (worse, cap, better, 100 * chance, 100 * limits["outlier_chance"]))
    whole = sum(len(rows) >= limits["scored_tokens"] for rows in texts.values())
    if whole < limits["texts_min"]:
        opens.append("%d whole texts, and fewer than %d settle nothing" % (whole, limits["texts_min"]))
    return {"says": LOSS if losses else NOT_SETTLED if opens else NO_LOSS, "reasons": losses + opens + notes, **found,
            "texts": {name: {"distance": alone[name]["mean"], "low": alone[name]["low"], "own": math.fsum(values) / len(values)} for name, values in own.items()},
            "outliers": {"arm": worse, "base": better, "chance": chance}, "identical": all(row[0] == row[1] and row[2] == row[3] for row in every)}


def positions(reference: dict, base: dict, arm: dict, first: int, topk: int) -> dict:
    """The `texts` of `judge`, from the rows of the three runs (`kl.read_rows`): the positions from `first` on, which leaves out the row of the prompt's own last token. The two windows of a text are one text, one after
    the other. KLError when the three were not given the same text."""
    found: dict[str, list] = {}
    for name in reference:
        sides = [[row for row in rows.get(name, []) if row.pos >= first] for rows in (reference, base, arm)]
        if len({tuple((row.pos, row.target) for row in side) for side in sides}) != 1:
            raise kl.KLError("the deep runs did not score the same positions of %s; delete the directory %s and run the numerics again" % (name, directory()))
        points = [(kl.kl20(ref, one, topk), kl.kl20(ref, other, topk), one.lp_target, other.lp_target) for ref, one, other in zip(*sides)]
        if not all(math.isfinite(value) for point in points for value in point):
            raise kl.KLError("the deep runs have a distribution of %s with no finite logprob" % name)
        found.setdefault(name.removesuffix(SECOND), []).extend(points)
    return found


# ------------------------------------------------------------------ the plan

def _options(entry: dict) -> dict:
    return dict(zip(entry["args"][::2], entry["args"][1::2]))


def _in_ram(entry: dict) -> bool:
    """Whether an arm of PLAN.json has experts on the processor, through which a deep prompt takes hours."""
    return int(_options(entry).get("--cpu-moe", 0)) > 0


def _patched(base: dict, entries: list) -> list:
    """The arms that run a variant that the base does not. A plan made before its entries had `variant` has none."""
    return [entry for entry in entries if entry.get("variant") is not None and entry["variant"] != base.get("variant")]


def plan(base: dict, entries: list, limits: dict) -> dict | None:
    """The `deep` of a llama.cpp plan, `{"texts": [{"file", "sha256"}], "arms": [names], "note"}`, from the entries of PLAN.json, None when no arm has one. A change of settings alone computes with the kernels of the base,
    and today's gate and `long` judge it."""
    due = [] if _in_ram(base) else [entry["name"] for entry in _patched(base, entries) if not _in_ram(entry)]
    if not due:
        return None
    texts = []
    for file in TEXTS:
        with open(os.path.join(workloads.PROMPT_DIR, file), "rb") as stream:
            texts.append({"file": file, "sha256": hashlib.sha256(stream.read()).hexdigest()})
    return {"texts": texts, "arms": due, "note": "%s run%s a build that the base does not, so %d deep texts are scored too, %d tokens of each and the %d after them, against the base with an f16 cache: 2 runs on the GPU for "
                                                 "each arm, and 4 at most for the base and its reference, which the next patch over the same base finds made"
                                                 % (", ".join(due), "s" if len(due) == 1 else "", len(texts), limits["prompt_tokens"], limits["scored_tokens"])}


def not_judged(doc: dict) -> dict:
    """`{arm: why}` of the arms of PLAN.json `doc` that run a patch and are not judged on the deep texts."""
    judged = doc.get("deep", {}).get("arms", [])
    return {entry["name"]: IN_RAM if _in_ram(doc["base"]) or _in_ram(entry) else OLD_PLAN for entry in _patched(doc["base"], doc["arms"]) if entry["name"] not in judged}


# ------------------------------------------------------------------ the runs

def directory() -> str:
    return os.path.join(paths.lab_root(), DIRECTORY)


def _kept(key: dict) -> str:
    """The directory of what `key` names."""
    return os.path.join(directory(), hashlib.sha256(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:16])


def _make(path: str, key: dict) -> None:
    os.makedirs(path, exist_ok=True)
    fsio.write_json(os.path.join(path, KEY_FILE), key)


def window(row: dict, number: int, limits: dict) -> list | None:
    """The ids of the window `number` (1 or 2) of a text, None when the text is too short for it. The second begins where the first ends, after the special tokens that the tokenizer puts before a text."""
    size = limits["prompt_tokens"] + limits["scored_tokens"] + 1
    ids = row["ids"] + row["cont"]
    ids = ids[:size] if number == 1 else (row["special"] + ids[size:])[:size]
    return ids if len(ids) == size else None


class Runs:
    """The deep runs of the plan `doc` under the frozen rules `frozen`. `tool_of(entry)` is the `ref_tool` of an arm, None for the pinned one, `libraries_of(entry)` the sha256 of the libraries that it loads, None for the
    pinned ones: both are asked at each look, because a variant can be built again while a run waits for the card."""

    def __init__(self, doc: dict, frozen: dict, tool_of, libraries_of, guard, note):
        self.doc, self.limits, self.topk, self.tool_of, self.libraries_of, self.guard, self.note = doc, frozen["deep"], frozen["kl"]["topk"], tool_of, libraries_of, guard, note
        self.model = [part["sha256"] for part in doc["files"]]
        self.base = doc["base"]
        self.arms = {entry["name"]: entry for entry in doc["arms"] if entry["name"] in doc["deep"]["arms"]}
        own = _options(self.base)
        self.itself = own.get("--ctk", "f16") == own.get("--ctv", "f16") == "f16"
        self.verdicts: dict = {}

    def _run(self, path: str, windows: int, entry: dict | None) -> dict:
        """One run of the tool: of `entry`, or of the reference (None), which is the base's options with an f16 cache in the pinned build."""
        given = _options(entry or self.base)
        if entry is None:
            given.update({"--ctk": "f16", "--ctv": "f16"})
        if path == "reading":
            given.pop("--window", None)
        size = self.limits["prompt_tokens"] + self.limits["scored_tokens"] + 1
        args = ["--mode", PATHS[path], "--ctx", str(-(-size // 1024) * 1024), *(word for pair in given.items() for word in pair)]
        env = dict((entry or self.base)["env"])
        if entry is None:
            env.pop("LD_LIBRARY_PATH", None)
        tool = self.tool_of(entry)
        with open(tool, "rb") as stream:
            made_by = hashlib.sha256(stream.read()).hexdigest()
        key = {"model": self.model, "tool": made_by, "libraries": self.libraries_of(entry), "args": args, "env": {name: value for name, value in env.items() if name != "LD_LIBRARY_PATH"},
               "mode": PATHS[path], "texts": self.doc["deep"]["texts"], "window": windows, "tokens": [self.limits["prompt_tokens"], self.limits["scored_tokens"]]}
        kept = _kept(key)
        return {"directory": kept, "key": key, "out": os.path.join(kept, ROWS_FILE), "tool": tool, "args": args, "env": env, "windows": windows,
                "what": "%s of the deep texts, %s" % (path, "the reference (an f16 cache)" if entry is None else "arm %s" % entry["name"])}

    def _runs(self, path: str, windows: int, names) -> list:
        """The runs of a path: the reference, the base, then the arms `names`. A base with an f16 cache is its own reference."""
        return [self._run(path, windows, entry) for entry in ([] if self.itself else [None]) + [self.base] + [self.arms[name] for name in names]]

    def _verdict(self, path: str, windows: int, name: str) -> dict:
        runs = self._runs(path, windows, [name])
        files = tuple(run["out"] for run in runs)
        if files not in self.verdicts:
            rows = [kl.read_rows(file) for file in files]
            self.verdicts[files] = judge(positions(rows[0], *rows[-2:], self.limits["prompt_tokens"], self.topk), self.limits)
        return self.verdicts[files]

    def _open(self, path: str) -> list:
        """The arms that the first window of the texts leaves open."""
        return [name for name in self.arms if self._verdict(path, 1, name)["says"] == NOT_SETTLED]

    def missing(self) -> list:
        """The runs to make now: those of the first window of each text, and, when they are all there, those over both windows of a path that they did not settle. A file that is there is a run that ended."""
        def left(runs: list) -> list:
            return [run for run in runs if not os.path.exists(run["out"])]

        if first := left([run for path in PATHS for run in self._runs(path, 1, self.arms)]):
            return first
        opened = {path: self._open(path) for path in PATHS}
        return left([run for path, names in opened.items() if names for run in self._runs(path, 2, names)])

    def _scored(self, windows: int) -> str:
        """The file that `ref_tool` scores, for one window of each text or both. The ids are made once for a model, by the pinned server on the processor."""
        from overgear import numerics
        texts = self.doc["deep"]["texts"]
        key = {"model": self.model, "texts": texts, "tokens": [self.limits["prompt_tokens"], self.limits["scored_tokens"]], "what": "ids"}
        kept = _kept(key)
        if not os.path.exists(os.path.join(kept, IDS_FILE)):
            _make(kept, key)
            self.note("numerics: the ids of the deep texts, from llama-server on the CPU")
        prompts = [{**text, "tokens": 1, "continuation": None} for text in numerics.load_prompts(texts)]
        rows = numerics.make_ids(numerics.cpu_server_argv(self.base["argv"]), prompts, os.path.join(kept, IDS_FILE), numerics.CPU_ONLY_ENV, guard=self.guard,
                                 header_template=thinking.header_template(self.doc["model"]))
        lines = []
        for row in rows:
            for number in range(1, windows + 1):
                ids = window(row, number, self.limits)
                if ids is None and number == 1:
                    raise numerics.NumericsError("%s is %d tokens of this model, fewer than a deep window takes; plan the numerics again with a smaller --rule deep.prompt_tokens" % (row["file"], len(row["ids"] + row["cont"])))
                if ids is not None:
                    lines.append({"name": row["name"] + ("" if number == 1 else SECOND), "ids": ids[:self.limits["prompt_tokens"]], "cont": ids[self.limits["prompt_tokens"]:]})
        path = os.path.join(kept, "score-in-%d.tsv" % windows)
        numerics._lines(path, numerics._score_lines(lines))
        return path

    def make(self, run: dict) -> None:
        """Make one of `missing`, on the card."""
        from overgear import numerics
        scored = self._scored(run["windows"])
        _make(run["directory"], run["key"])
        numerics.run_ref_tool(run["tool"], ["--model", self.doc["model"], "--dev", "gpu", "--in", scored] + run["args"], run["env"], run["out"], guard=self.guard)

    def judged(self) -> dict:
        """The `deep` of NUMERICS.json, when nothing is `missing`: `{"texts", "reading": {arm: the verdict}, "step": {arm: the verdict}, "windows": 1 | 2}`, each verdict with the `windows` that it is of."""
        found = {"texts": [text["file"] for text in self.doc["deep"]["texts"]]}
        for path in PATHS:
            opened = self._open(path)
            found[path] = {name: {**self._verdict(path, windows, name), "windows": windows} for name in self.arms for windows in (2 if name in opened else 1,)}
        return {**found, "windows": max(verdict["windows"] for path in PATHS for verdict in found[path].values())}


# ------------------------------------------------------------------ the report

def reasons(found: dict, name: str) -> list:
    """Why the arm `name` does not pass by the `deep` of NUMERICS.json, one sentence for each path that is not `no loss`; one that is still open comes last and begins `not settled: `."""
    said = []
    for path in PATHS:
        verdict = found[path][name]
        if verdict["says"] == LOSS:
            said.insert(0 if path == "reading" else len([each for each in said if not each.startswith(NOT_SETTLED)]), "on deep texts the %s is a loss: %s" % (path, "; ".join(verdict["reasons"])))
        elif verdict["says"] == NOT_SETTLED:
            said.append("%s: on deep texts the %s, over both windows: %s" % (NOT_SETTLED, path, "; ".join(verdict["reasons"])))
    return said


def sentence(found: dict, name: str) -> str:
    """The figures of an arm that passed, for a sentence that goes on."""
    return "on deep texts " + ", ".join("the %s %s nat a token from the reference and %s of the text's own tokens"
                                        % (path, figures(found[path][name]["distance"]), figures(found[path][name]["own"])) for path in PATHS)

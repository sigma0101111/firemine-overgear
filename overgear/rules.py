"""Measurement rules of one series, frozen by hash before its first arm.

RULES.json holds the rules a series is judged by: the verdict floor, the targets, the lock hold cap, the run counts,
the memory guard, the timeout for an engine to become ready, the longest silence of a streamed request, how many arms in a row may fail to start,
the numbers of the KL gate and those of the judge on deep texts. `write` creates it from DEFAULTS plus the series'
overrides (`--rule key=value`, `parse_overrides`). `freeze` stores the sha256 of the file in RULES.lock beside it, at the
first arm. `check` returns the rules only while the file still has that hash, so a verdict is refused if the rules were
edited after the first arm. The hash covers the bytes of the file: any edit counts, and
`sha256sum RULES.json` gives the frozen value.

The file is validated (`validate`) whenever it is read as rules, so a file edited by hand cannot freeze a typo: the keys are those of DEFAULTS, no more, with the
same kinds of value. A key that the file lacks is the default's, whether the series was frozen before the rule existed (`check`, `added_later`: so that a new key does not make
every series that was cut at the end of a night impossible to resume) or has not been frozen yet (`freeze`: a RULES.json written before a key existed and never run, which
`fill` also gives a duel's plan): one behaviour, and `added_later` names what was taken in both. `differences` lists what differs
from DEFAULTS, which the series journals at the freeze and prints in its result: every override is logged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os

from overgear import fsio
from overgear.common import now as _now

DEFAULTS = {
    # The verdict floor, as a share of the old value (`overgear.stats.verdict`); `min_unpaused_share`: an arm is judged on its requests that the graphics driver did not pause when
    # at least this share of its timed requests are left, else the cell is "not evaluated" (`overgear.series`); `max_vram_before_gap_mib`: the most that the VRAM in use before the
    # start may differ between two arms of a comparison (a desktop on the card in one and not in the other is another machine) before the cell is "not evaluated";
    # `max_arm_gap_minutes`: the longest that the arms of an A-B-B-A may have waited for each other (the end of one to the start of the next): a comparison that was cut and went on
    # hours later is the machine of two different hours, and the cell is "not evaluated". The batch runner puts such a series aside while it is cut (`overgear.batch.stale_arms`).
    # It is the user's value: an arm takes 4 to 5 minutes on a Strata model, and a pause for the user's use of the PC reruns all four arms.
    # `max_others_cores`: the most CPU, in cores, that the programs which may run where the engine runs may have used together between two samples of the memory guard (5 s) while the engine was ready
    # (`overgear.arms.burst`): an arm that met more is disturbed, as if the sample before its start had not been quiet. From the 108 arms on disk that had measured it on 2026-12-22: 107 read 0.02 to 0.80
    # cores (median 0.13; the 0.80 was `updatedb`), and one, the third arm of an A-B-B-A, read 21.1 (some 14 s of tests that another job ran by hand on every core, `ffmpeg` 9.9 of them): 4 is five times the
    # first and a fifth of the second, and it is what the 16 cores of the processor leave beside the 12 threads on which the cold read of an engine with experts in RAM computes them. What that burst cost
    # nobody can see: it fell on the arm's last cold read, on a model that is all on the card, which took 129.2 s where the other three arms took 129.1. The limit is for the engines that do compute on the
    # CPU: on 2026-12-05 other agents' work at a load of 10 to 14 halved the speed of an arm of one (PITFALLS.md, "The timing counters cost nothing"). Programs that are kept off half of the processor (the
    # queue of the machine's heavy jobs) do not count towards it: beside up to 16.6 cores of them that same model, by the same start, decoded 1 % fewer steps a second than in four quiet arms (request by
    # request, the median; 3.9 % the worst) and read its prompts 0.2 % slower. `arm.json` `cpu_others.confined_max` says what they used.
    "verdict": {"min_rel": 0.03, "min_unpaused_share": 0.4, "max_vram_before_gap_mib": 256, "max_arm_gap_minutes": 20, "max_others_cores": 4},
    "targets": {},
    "max_hold_minutes": 120,
    "runs": 5,
    "warmup": 1,
    "w4_runs": 3,
    # The memory guard (`overgear.gate.Guard`): stop an engine below this MemAvailable, or when the kernel swaps pages in at this rate or more over the
    # window while MemAvailable is below the last number. A swap in use that only grows is not a rule.
    "guard": {"mem_available_min_gib": 3.0, "swap_in_max_mib_s": 256, "swap_in_window_s": 15, "swap_in_mem_gib": 6.0},
    "ready_timeout_s": 900,
    # How long a streamed request may go without the engine sending anything before the arm fails (`overgear.arms`): a hung GPU holds the lock and the reservation for this
    # long and not for the hour of the socket's timeout (the longest time to the first token on record is 186 s), and how many arms in a row may fail to get their engine
    # started before the series stops and says that the GPU is suspected (`overgear.series`). Both are the user's values.
    "request_stall_s": 600,
    "max_start_failures": 2,
    # How many times an arm that was disturbed (the machine was not quiet at its start, another process held the card or other programs used more than `verdict.max_others_cores` while it ran, or the launcher
    # dropped the reservation) is run again, at once and before the next arm (`overgear.series.run_again`): 1, or 0 to go on without. A disturbed arm takes the word of an A-B-B-A whatever the other three
    # read: by the signs of today nine of the 65 finished ones on disk on 2026-12-22 have one, and 147.6 minutes of arms ran after it, six times what the arms after a failed one had cost. Seven of the nine have one
    # such arm only, and one arm more is 4.5 minutes (the median of the A-B-B-A arms on disk). All nine ran before every arm waited for the disks to settle (`arms.SETTLE_S`, 2026-12-18), and none of the 15 since
    # has one: what is left to the rule is above all other programs that come while an arm runs (overgear/docs/RULES.md has the figures). Not twice: a machine that disturbs an arm two times running goes on, and
    # the comparisons of that arm have no word left to run an arm for (`overgear.series.no_word_left`). Nor is another arm of the series run again after it, until one has run quietly (`overgear.series._ended`).
    "repeat_disturbed": 1,
    # The gate of a change that alters the answers (`overgear.kl.gate`): ratios to the baseline, top-1 points, the margin of a
    # confident flip in nats, the noise-floor multiples, the limits that replace the ratios and the top-1 points when the baseline is exactly 0 (a strata-q4 base that
    # reproduced itself bit for bit: the mean KL20 at most `zero_floor_kl_max` nats and the top-1 rate at least `zero_floor_top1_min_pct` percent, the gate of the
    # user's route-prior study of 2026-11-29), the ids KL20 looks at, the tokens of a teacher-forced continuation, the bootstrap.
    # Three limits of `overgear.ncnumerics`, which judges strata-nemochonk against a floor (llama.cpp on the CPU with the arm's K/V cache type) that it makes itself, fixed on 2026-12-19
    # before the first real run: `floor_kl_max` and `floor_top1_min_pct` bound the floor itself, so that a floor that is not llama.cpp with that cache (a rows file of another reference,
    # a tool that did not take the type, a damaged file) is an error and not a limit for the engine: the hand-measured q4_0 floor is 0.00655 and 97.04 % over all 3,072 rows of the
    # Nano reference and about 0.0103 and 95.4 % over its 1,955 rows that the reference does not force, so 0.03 and 90 % leave room for another model and another type, and nothing above
    # them is a cache. `window_rows_min`: the fewest rows behind an accepted draft that a run of the forced decode must have for the verify windows to count as compared (a run with
    # fewer says so and does not pass): 100 of about 1,950 judged rows, enough for a mean KL20 of that group to mean something.
    "kl": {"max_ratio": 1.1, "max_p95_ratio": 1.1, "top1_points": 0.5, "flip_margin_nats": 1.0, "floor_within": 2.0, "floor_degraded": 5.0,
           "floor_top1_points": 2.0, "degraded_top1_points": 5.0, "zero_floor_kl_max": 0.01, "zero_floor_top1_min_pct": 97.0, "topk": 20, "continuation_tokens": 64,
           "bootstrap": 2000, "seed": 7, "floor_kl_max": 0.03, "floor_top1_min_pct": 90.0, "window_rows_min": 100},
    # The judge of a llama.cpp patch on deep texts (`overgear.deep`): the tokens of a prompt and those scored after it, the fewest whole texts that settle anything, the positions of a block of the bootstrap, the most
    # that one position counts for in the distance, the two limits in nats a token (arm minus base), the chance under which an excess of outliers is no coin's, the resamples and their seed. The limits were fixed on
    # 2026-12-22 before that day's runs were read, from what a loss would cost: the step from Q4_K_M to the next smaller file, Q4_K_S (4.6 % smaller), is +0.0119 nat of KL and +0.0145 of the text's own tokens in
    # llama.cpp's own table. The distance may be under half of it worse; the own token, whose spread is three to four times larger, 0.015.
    "deep": {"prompt_tokens": 12288, "scored_tokens": 512, "texts_min": 4, "block_tokens": 64, "cap_nats": 1.0, "distance_nats": 0.005, "own_nats": 0.015, "outlier_chance": 0.025,
             "bootstrap": 10000, "seed": 20261222},
    # The most refusals, of the 100 prompts of the pinned refusal file, that a chat model may give (`overgear.quality`). The quality phase judges by it; no series reads it, but it is
    # a key of the rules so that `--rule quality.refusals_max=15` is checked and logged like the others.
    "quality": {"refusals_max": 10},
    # What `overgear.answers` looks at before a speed counts: the answers must still be the model's. `early_share`: an answer that is shorter than this share of its workload's cap (`u2` 256 tokens, `u5` 512) ended
    # early (the 255 and 249 tokens of an arm that computes the model are the cap); `max_p`: a comparison is not judged when the answers that ended early in one arm and not in the other (a sign test over the prompts
    # that both answered, the capped workloads together) have a two-sided p at most this: six prompts one way and none the other, or eight and one; `accept_shift`: nor when the share of drafts accepted moved by more
    # than this between two arms that were asked for the same things, and `accept_min_drafts`: the fewest drafts that a share is made of. The broken variant of 2026-12-19 had six or more against every good arm and a
    # good arm never more than one.
    "answers": {"early_share": 0.9, "max_p": 0.05, "accept_shift": 0.2, "accept_min_drafts": 200},
    "notes": "",
}

LOCK_NAME = "RULES.lock"
# The `kl` keys that came later than the others; rules written before them are refused in one line (`validate`).
ZERO_FLOOR_KEYS = ("zero_floor_kl_max", "zero_floor_top1_min_pct")

# What each value of RULES.json may be, by its dotted name: (kind, least, whether the least itself is allowed) and, for a share, the most it may be. `int` refuses a
# float and a boolean; `number` takes an int or a float and refuses a boolean, NaN and infinity.
_LEAVES = {
    "verdict.min_rel": ("number", 0, True),
    "verdict.min_unpaused_share": ("number", 0, True, 1),
    "verdict.max_vram_before_gap_mib": ("number", 0, True),
    "verdict.max_arm_gap_minutes": ("number", 0, False),
    "verdict.max_others_cores": ("number", 0, False),
    "max_hold_minutes": ("number", 0, False),
    "runs": ("int", 1, True),
    "warmup": ("int", 0, True),
    "w4_runs": ("int", 1, True),
    "guard.mem_available_min_gib": ("number", 0, True),
    "guard.swap_in_max_mib_s": ("number", 0, False),
    "guard.swap_in_window_s": ("number", 0, False),
    "guard.swap_in_mem_gib": ("number", 0, True),
    "ready_timeout_s": ("number", 0, False),
    "request_stall_s": ("number", 0, False),
    "max_start_failures": ("int", 1, True),
    "repeat_disturbed": ("int", 0, True, 1),
    "kl.max_ratio": ("number", 0, False),
    "kl.max_p95_ratio": ("number", 0, False),
    "kl.top1_points": ("number", 0, True),
    "kl.flip_margin_nats": ("number", 0, True),
    "kl.floor_within": ("number", 0, False),
    "kl.floor_degraded": ("number", 0, False),
    "kl.floor_top1_points": ("number", 0, True),
    "kl.degraded_top1_points": ("number", 0, True),
    "kl.zero_floor_kl_max": ("number", 0, True),
    "kl.zero_floor_top1_min_pct": ("number", 0, True),
    "kl.topk": ("int", 1, True),
    "kl.continuation_tokens": ("int", 2, True),
    "kl.bootstrap": ("int", 1, True),
    "kl.seed": ("int", 0, True),
    "kl.floor_kl_max": ("number", 0, False),
    "kl.floor_top1_min_pct": ("number", 0, True, 100),
    "kl.window_rows_min": ("int", 1, True),
    "deep.prompt_tokens": ("int", 1, True),
    "deep.scored_tokens": ("int", 1, True),
    "deep.texts_min": ("int", 1, True),
    "deep.block_tokens": ("int", 1, True),
    "deep.cap_nats": ("number", 0, False),
    "deep.distance_nats": ("number", 0, True),
    "deep.own_nats": ("number", 0, True),
    "deep.outlier_chance": ("number", 0, True, 1),
    "deep.bootstrap": ("int", 40, True),
    "deep.seed": ("int", 0, True),
    "quality.refusals_max": ("int", 0, True),
    "answers.early_share": ("number", 0, False, 1),
    "answers.max_p": ("number", 0, False, 1),
    "answers.accept_shift": ("number", 0, False, 1),
    "answers.accept_min_drafts": ("int", 1, True),
}


class RulesError(ValueError):
    pass


def _lock_path(path: str) -> str:
    return os.path.join(os.path.dirname(path), LOCK_NAME)


def _merge(base: dict, overrides: dict, where: str = "") -> dict:
    """Deep copy of base with overrides on top. A key base does not have is refused (a typo would be frozen
    silently), except inside an object that is empty by default (`targets`, whose keys are workload names)."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        if base and key not in base:
            raise RulesError(f"unknown rules key {where}{key}")
        if isinstance(base.get(key), dict):
            if not isinstance(value, dict):
                raise RulesError(f"rules key {where}{key} is an object")
            merged[key] = _merge(base[key], value, f"{where}{key}.")
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _is_number(value, kind: str) -> bool:
    if isinstance(value, bool):
        return False
    return isinstance(value, int) if kind == "int" else isinstance(value, (int, float)) and math.isfinite(value)


def _check_number(path: str, value, kind: str, least, inclusive: bool, most=None) -> None:
    if not _is_number(value, kind) or not (value >= least if inclusive else value > least) or (most is not None and value > most):
        raise RulesError(f"rules key {path} must be {'an integer' if kind == 'int' else 'a number'} "
                         f"{'at least' if inclusive else 'above'} {least}{'' if most is None else f' and at most {most}'}, got {json.dumps(value)}")


def _refuse_older(rules: dict) -> None:
    """RulesError for a file that an overgear of other rules froze, whatever else it lacks: one that has `guard.swap_growth_max_gib` was frozen by an overgear whose
    guard stopped on swap growth, and its series cannot be resumed under the swap-in rule; one whose `kl` lacks `zero_floor_kl_max` or `zero_floor_top1_min_pct` was
    written before the limits of an exact baseline, and what it was frozen for cannot be resumed either. The first is said before any key that is missing or unknown."""
    if isinstance(rules.get("guard"), dict) and "swap_growth_max_gib" in rules["guard"]:
        raise RulesError("RULES.json was frozen by an older overgear (guard.swap_growth_max_gib): its series cannot be resumed; start a new series")
    if isinstance(rules.get("kl"), dict):
        absent = [key for key in ZERO_FLOOR_KEYS if key not in rules["kl"]]
        if absent:
            raise RulesError("RULES.json was frozen by an older overgear (it has no %s): what it was frozen for cannot be resumed; make it again"
                             % " and ".join("kl." + key for key in absent))


def validate(rules, base: dict = DEFAULTS, where: str = "") -> dict:
    """`rules` itself when it has exactly the keys of DEFAULTS (and `written`, the time `write` gives it) with the kinds of value
    they have; RulesError names the first key that is missing, unknown or of the wrong kind. `targets` is an object of workload
    to a positive number, whatever the workload. A file that `_refuse_older` refuses is refused as such, before any key that is missing or unknown."""
    if not isinstance(rules, dict):
        raise RulesError(f"rules {where.rstrip('.') or 'file'} is not a JSON object")
    if not where:
        _refuse_older(rules)
    for key in base:
        if key not in rules:
            raise RulesError(f"rules key {where}{key} is missing")
    for key, value in rules.items():
        path = where + key
        if path == "written":
            if not isinstance(value, str):
                raise RulesError("rules key written must be text")
        elif key not in base:
            raise RulesError(f"unknown rules key {path}")
        elif path == "targets":
            if not isinstance(value, dict):
                raise RulesError("rules key targets is an object")
            for workload, target in value.items():
                _check_number(f"targets.{workload}", target, "number", 0, False)
        elif isinstance(base[key], dict):
            validate(value, base[key], path + ".")
        elif path == "notes":
            if not isinstance(value, str):
                raise RulesError("rules key notes must be text")
        else:
            _check_number(path, value, *_LEAVES[path])
    return rules


def fill(found) -> dict:
    """`found` (the rules of a plan: a dict with the keys of DEFAULTS and `written`) with the keys it lacks taken from DEFAULTS, then validated: what `check` gives a series that
    was frozen before a key existed. RulesError for what `validate` refuses (an unknown key, a value of the wrong kind) and for rules of an older overgear (`_refuse_older`)."""
    if not isinstance(found, dict):
        return validate(found)
    _refuse_older(found)
    return validate(_complete(found)[0])


def resolve(overrides: dict) -> dict:
    """DEFAULTS with `overrides` on top, validated: what `write` would write (without `written`). Refuses an unknown key or a value
    of the wrong kind, so a command can check its overrides before it changes anything."""
    return validate(_merge(DEFAULTS, overrides))


def _flatten(rules: dict, where: str = "") -> dict:
    """The leaves of `rules` by dotted name (`guard.mem_available_min_gib`, `targets.u2`)."""
    flat = {}
    for key, value in rules.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{where}{key}."))
        else:
            flat[where + key] = value
    return flat


def differences(rules: dict) -> dict:
    """What `rules` (validated) sets differently from DEFAULTS: {dotted name: {"value": ..., "default": ...}}, in the order of
    the names; `default` is None for a target, which has none. `written` is not a rule."""
    mine, defaults = _flatten(rules), _flatten(DEFAULTS)
    return {name: {"value": mine[name], "default": defaults.get(name)}
            for name in sorted(mine) if name != "written" and (name not in defaults or mine[name] != defaults[name])}


def describe(found: dict) -> str:
    """What `differences` found, in one line for the journal and the result: `runs 2 (default 5); targets.u2 100`, or `the defaults`."""
    return "; ".join(f"{name} {json.dumps(d['value'])}" + (f" (default {json.dumps(d['default'])})" if d["default"] is not None else "")
                     for name, d in found.items()) or "the defaults"


def parse_overrides(words: list) -> dict:
    """The overrides of `--rule key=value` words as the nested object `write` takes: `runs=3`, `guard.mem_available_min_gib=4`,
    `targets.u2=100`, `notes=text`. A value is JSON when it reads as JSON (3, 0.05, "text"), else the text itself. A name given
    twice, or both as an object and inside it, is refused; whether the name exists and the value suits it is `write`'s check."""
    overrides: dict = {}
    for word in words:
        name, separator, text = word.partition("=")
        if not separator or not name or name.startswith(".") or name.endswith(".") or ".." in name:
            raise RulesError(f"--rule takes key=value (for example runs=3 or guard.mem_available_min_gib=4), got {word!r}")
        try:
            value = json.loads(text)
        except ValueError:
            value = text
        *parents, last = name.split(".")
        node = overrides
        for part in parents:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise RulesError(f"--rule {name}: {part} is given as a value too")
        if last in node:
            raise RulesError(f"--rule {name} is given twice (or also as an object)")
        node[last] = value
    return overrides


def _read(path: str) -> bytes:
    try:
        with open(path, "rb") as handle:
            return handle.read()
    except FileNotFoundError:
        raise RulesError(f"no rules file {path}") from None


def _complete(rules: dict, base: dict = DEFAULTS, where: str = "") -> tuple[dict, list]:
    """(a copy of `rules` with every key of `base` that it lacks taken from `base`, the dotted names of what was taken, in the order of `base`). A key that is there is left as
    it is, with the value or the kind it has: `validate` refuses what is wrong. `targets`, empty by default, is taken whole."""
    completed, taken = dict(rules), []
    for key, default in base.items():
        path = where + key
        if key not in completed:
            completed[key] = copy.deepcopy(default)
            taken += list(_flatten({key: default}, where)) or [path]
        elif isinstance(default, dict) and default and isinstance(completed[key], dict):
            completed[key], inner = _complete(completed[key], default, path + ".")
            taken += inner
    return completed, taken


def _parse(path: str, raw: bytes, fill: bool = False) -> tuple[dict, list]:
    """(the rules held by these bytes (the same bytes that were hashed), the names of the keys that were taken from the defaults). Strict unless `fill`: a file that is
    read to resume a series that was frozen before a key existed has that key from DEFAULTS (`_complete`); what `_refuse_older` refuses, an unknown key and a value of the
    wrong kind are refused either way."""
    try:
        rules = json.loads(raw)
    except ValueError:
        raise RulesError(f"{path} is not valid JSON") from None
    if not isinstance(rules, dict):
        raise RulesError(f"{path} is not a JSON object")
    try:
        taken: list = []
        if fill:
            _refuse_older(rules)
            rules, taken = _complete(rules)
        return validate(rules), taken
    except RulesError as error:
        raise RulesError(f"{path}: {error}") from None


def write(path: str, overrides: dict) -> dict:
    """Write RULES.json: DEFAULTS deep-merged with overrides, plus `written`. Refused once the rules are frozen."""
    if os.path.exists(_lock_path(path)):
        raise RulesError(f"rules are frozen ({_lock_path(path)} exists): they cannot be written again")
    rules = resolve(overrides)
    rules["written"] = _now()
    fsio.write_json(path, rules)
    return rules


def _frozen_hash(path: str) -> str | None:
    """The hash stored in RULES.lock, None only when the lock does not exist. A lock that exists but holds no hash is
    refused, never read as "not frozen": that would let a damaged lock be frozen again."""
    lock = _lock_path(path)
    try:
        with open(lock, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        return None
    except ValueError:
        raise RulesError(f"{lock} is damaged") from None
    value = data.get("sha256") if isinstance(data, dict) else None
    if not isinstance(value, str) or not value:
        raise RulesError(f"{lock} is damaged")
    return value


def _changed_error(frozen: str, now: str) -> RulesError:
    return RulesError(f"rules changed after the first arm: frozen {frozen}, now {now}")


def freeze(path: str) -> str:
    """Store the hash of RULES.json in RULES.lock and return it. Calling it again on an unchanged file returns the
    same hash and keeps the first time; a changed file is refused. A file that is not a JSON object is not frozen, nor is one that has a key that DEFAULTS has not or a value of
    the wrong kind; a key that it lacks is the default's (`fill`), and the file is frozen as it is."""
    raw = _read(path)
    now = hashlib.sha256(raw).hexdigest()
    frozen = _frozen_hash(path)
    if frozen is None:
        _parse(path, raw, fill=True)  # a key that the file lacks is the default's, as `check` has it (`added_later`); a typo or a value of the wrong kind is refused
        fsio.write_json(_lock_path(path), {"sha256": now, "frozen_at": _now()})
    elif frozen != now:
        raise _changed_error(frozen, now)
    return now


def _checked(path: str) -> tuple[dict, list]:
    frozen = _frozen_hash(path)
    if frozen is None:
        raise RulesError(f"rules not frozen ({_lock_path(path)} is missing)")
    raw = _read(path)
    now = hashlib.sha256(raw).hexdigest()
    if frozen != now:
        raise _changed_error(frozen, now)
    return _parse(path, raw, fill=True)


def check(path: str) -> dict:
    """The rules, if RULES.json still has the frozen hash. The bytes are read once: the hash and the returned dict are of the same content. A series frozen before a key
    existed is still the series that was frozen: the key it lacks has the default of today (`added_later` says which), and the hash, which is of the bytes, does not move."""
    return _checked(path)[0]


def added_later(path: str) -> list:
    """The dotted names of the keys that the frozen RULES.json lacks and `check` takes from DEFAULTS (a rule that an overgear added after the series was frozen), empty for a
    series frozen by this overgear. Checked as `check` does."""
    return _checked(path)[1]

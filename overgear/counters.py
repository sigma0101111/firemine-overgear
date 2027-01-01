"""The counters of an engine, those that it prints of itself and those that overgear keeps of its process, read from the files of an arm (`arm.json` and `engine.log`): no GPU, no engine, nothing written.

- `load_table` is `overgear/clues/counters.json`: which counters are read, of which engines, by the expression of their line, and the bound that each should keep, with why.
- `read` is what the counters of an arm were on each workload. llama.cpp prints its own when a request ends, and they count from the start of the engine: what a request counted is its figure less that of the
  request before it. The printed figure itself grows as long as the engine runs, and says nothing of the request.
- `outside` is the workloads that do not keep a counter's bound: `overgear.clues` raises an `engine-counter` for them.
- `step_ms` is how long a decode step of the arm took on each workload, by the engine's own figures.
- `draft_cost` is what one draft more costs a step of llama.cpp, by the arms of a campaign that differ in the number of drafts alone: the floor on a draft's probability that `overgear.findings` offers."""

from __future__ import annotations

import json
import os
import re
import statistics

from overgear import changes, profile

SCHEMA = 1
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clues", "counters.json")
KEYS = {"id", "engines", "per", "why", "italian"}  # of a counter, beside its bound (`min` or `max`) and where its figure is
FROM_LOG, FROM_RECORD = {"re", "cumulative"}, {"of"}  # a line that the engine prints, or what `arm.json` keeps of each request
UNLESS = "unless"  # and a counter may have a flag of the engine's command line: an arm that was started with it is not judged by the counter
OF = {"kernel_ms": lambda request: (request.get("kernel_ms") or {}).get("busiest")}
PER = ("step", "request")
LOG_FILE = "engine.log"  # the one file that llama.cpp writes, in the arm's directory; `log_spans` of a request has it by this name
# The logs that are not read: those of an arm with the Vulkan logger, whose tens of megabytes are its tables, and any log larger than this.
PERF_LOGGER = "GGML_VK_PERF_LOGGER"
MAX_LOG_BYTES = 8 << 20
# The least steps of a workload that are judged: every request builds a few graphs whatever the engine does (3 to 6 in the arms of 2026-12-21 that reuse theirs), and in a few steps they are most of the figure.
MIN_STEPS = 50
# The most drafts that a step of llama.cpp makes: the one word, beside the port, in which the arms that say what a draft costs may differ.
DRAFTS_FLAG = "--spec-draft-n-max"
# The least that the drafts a step of two arms must be apart for their steps to say what a draft costs. One more asked for gave 0.95 to 0.99 more in the arms of 2026-12-21, and none over what the drafter writes at
# once, where llama.cpp takes the number down: the arms then differ by chance alone, and a slope through them is noise.
MIN_DRAFTS_APART = 0.5


class CountersError(ValueError):
    pass


def load_table(path: str | None = None) -> list:
    """The counters of the table at `path` (`TABLE` when None): `[{"id", "engines", "re", "cumulative", "per", "min" or "max", "why", "italian"}, ...]`. `re` has one group, the figure of the line; `cumulative`
    is true for a figure that counts from the start of the engine; a counter with `of` in place of the two is read from the arm's record of each request (`OF`); the value is what was counted a `per` (`step` or `request`), `min` at the least or `max` at the most; `why` says what it means and where the
    bound comes from, and `italian` what it means for the user. `unless`, when it is there, is a flag of the engine whose arms the bound is not for. CountersError for a table that cannot be used."""
    path, way_out = path or TABLE, "it is a file of the repository: put a good copy of it back"
    try:
        with open(path, encoding="utf-8") as handle:
            table = json.load(handle)
    except (OSError, ValueError) as error:
        raise CountersError(f"cannot read {path}: {getattr(error, 'strerror', None) or error}; {way_out}") from None
    if not isinstance(table, dict) or table.get("schema") != SCHEMA or not isinstance(table.get("counters"), list):
        raise CountersError(f"{path} is not {{schema: {SCHEMA}, counters}}; {way_out}")
    for counter in table["counters"]:
        if (not isinstance(counter, dict) or set(counter) - {UNLESS} not in [KEYS | figure | {bound} for figure in (FROM_LOG, FROM_RECORD) for bound in ("min", "max")] or counter["per"] not in PER
                or not isinstance(counter.get("cumulative", False), bool) or counter.get("of", next(iter(OF))) not in OF or not str(counter.get(UNLESS, "-")).startswith("-")):
            raise CountersError(f"{path}: {counter!r} is not {{id, engines, re and cumulative (true or false) or of ({' or '.join(OF)}), per ({' or '.join(PER)}), min or max, why, italian}}, "
                                f"with a flag in {UNLESS} or without it")
        if "of" in counter:
            continue
        try:
            groups = re.compile(counter["re"]).groups
        except re.error as error:
            raise CountersError(f"{path}: the expression of {counter['id']} is wrong: {error}") from None
        if groups != 1:
            raise CountersError(f"{path}: the expression of {counter['id']} has {groups} groups: it has one, the figure")
    return table["counters"]


def _plain(record: dict) -> bool:
    """Whether the engine of `record` ran as it does for the user: not with the Vulkan logger, and not in a record that does not say its variables."""
    return isinstance(record.get("env_set"), dict) and PERF_LOGGER not in record["env_set"]


def _log_of(directory: str) -> bytes | None:
    """The engine's log of the arm, None when it is not one to read: not there or too large."""
    path = os.path.join(directory, LOG_FILE)
    try:
        if os.stat(path).st_size > MAX_LOG_BYTES:
            return None
        with open(path, "rb") as stream:
            return stream.read()
    except OSError:
        return None


def _counts(log: bytes, requests: list, counter: dict) -> list:
    """What the counter counted in each of `requests`, None where that is not known: a request whose lines (`log_spans`) have no figure, and, of a cumulative counter, the one after it too, whose figure has the
    count of both. The first request begins at the figure that the log has before its lines (a probe's requests leave no record), and a figure under the one before it is of an engine that was started again."""
    figures = [(line.start(), int(line.group(1))) for line in re.finditer(counter["re"].encode(), log)]

    def last(begin: int, end: int) -> int | None:
        return next((figure for at, figure in reversed(figures) if begin <= at < end), None)

    spans = [(request.get("log_spans") or {}).get(LOG_FILE) for request in requests]
    said = [last(*span) if span else None for span in spans]
    if not counter["cumulative"]:
        return said
    before = (last(0, spans[0][0]) or 0) if spans and spans[0] else None
    counts = []
    for figure in said:
        known = figure is not None and before is not None
        counts.append((figure - before if figure >= before else figure) if known else None)
        before = figure
    return counts


def read(directory: str, record: dict, table: list) -> dict:
    """What the counters of `table` say of the arm of `record` (its `arm.json`), whose files are in `directory`: `{counter id: {workload: {"count", "steps", "requests", "value"}}}`, `value` the count a step or a
    request, as the counter's `per` says. Only timed requests are counted, and only those whose count is known (`_counts`) and whose steps the engine gave (`profile.decode_steps`). A workload of fewer than
    `MIN_STEPS` steps is not there, and neither is a counter with no workload, one of a log that is not read (`_log_of`) or one whose `unless` is a flag of the arm's command line: {} for an arm that did not run as for the user (`_plain`) or whose engine has no
    counter."""
    flags = changes.start_flags(record.get("argv") or [])
    asked = [counter for counter in table if record["engine"] in counter["engines"] and counter.get(UNLESS) not in flags] if _plain(record) else []
    log, requests = _log_of(directory) if any("re" in counter for counter in asked) else None, record.get("requests") or []
    found: dict = {}
    for counter in asked:
        if "of" in counter:
            counts = [OF[counter["of"]](request) for request in requests]
        elif log is not None:
            counts = _counts(log, requests, counter)
        else:
            continue
        counted = [(request, count) for request, count in zip(requests, counts) if count is not None and request["timed"] and (request.get("engine") or {}).get("eval_tokens")]
        for workload, made in profile.decode_steps([request for request, _ in counted]).items():
            if made is not None and made["steps"] >= MIN_STEPS:
                total = sum(count for request, count in counted if request["workload"] == workload)
                found.setdefault(counter["id"], {})[workload] = {"count": total, "steps": made["steps"], "requests": made["requests"], "value": round(total / made[counter["per"] + "s"], 3)}
    return found


def outside(counter: dict, by_workload: dict) -> list:
    """The workloads of `by_workload` (what `read` has of `counter`) that do not keep its bound, `[(workload, its figures), ...]`, the worst first."""
    least = "min" in counter
    found = [(workload, figures) for workload, figures in by_workload.items() if (figures["value"] < counter["min"] if least else figures["value"] > counter["max"])]
    return sorted(found, key=lambda item: item[1]["value"], reverse=not least)


def step_ms(requests: list) -> dict:
    """How long a decode step took on each workload of the timed `requests` of an arm, in milliseconds: `{workload: ms}`, the engine's own time of its tokens (`eval_tokens` at `eval_tok_s`) over the steps that
    made them. A workload whose requests have no such figures is not there."""
    known = [request for request in requests if request["timed"] and (request.get("engine") or {}).get("eval_tokens") and request["engine"].get("eval_tok_s")]
    steps = profile.decode_steps(known)
    return {workload: sum(1000 * request["engine"]["eval_tokens"] / request["engine"]["eval_tok_s"] for request in known if request["workload"] == workload) / made["steps"]
            for workload, made in steps.items() if made is not None}


def _but_the_drafts(flags: dict) -> dict:
    """The flags of a command line (`changes.start_flags`) without the number of drafts and the port."""
    return {flag: value for flag, value in flags.items() if flag not in (DRAFTS_FLAG, "--port")}


def _draft_points(records: list, start: dict) -> dict:
    """The arms of `records` that say what a draft costs to `start` (`draft_cost`), by workload: `{workload: [a step of the arm, ...]}`, each `profile.decode_steps` of it with its `ms`, the name of the `arm` and
    whether it had the start's `own` number of drafts."""
    alike, companions = [], []
    for name, record in records:
        flags, env = changes.start_flags(record.get("argv") or []), record.get("env_set") or {}
        plain = {variable: value for variable, value in env.items() if not variable.startswith(PERF_LOGGER)}
        if record.get("failed") or plain != start["env"] or _but_the_drafts(flags) != _but_the_drafts(start["flags"]):
            continue
        own, engine = flags.get(DRAFTS_FLAG) == start["flags"].get(DRAFTS_FLAG), (record.get("started") or "", record.get("binary_sha256"))
        if plain != env:
            if own:
                companions.append(engine)
            continue
        requests = record.get("requests") or []
        ms = step_ms(requests)
        steps = {workload: {**made, "ms": ms[workload], "arm": name, "own": own} for workload, made in profile.decode_steps(requests).items() if made is not None and made["drafts"] and workload in ms}
        if steps:
            alike.append((*engine, steps))
    binary = max(companions or alike, key=lambda arm: arm[0], default=("", None))[1]
    points: dict = {}
    for _, ran, steps in alike:
        if ran == binary:
            for workload, made in steps.items():
                points.setdefault(workload, []).append(made)
    return points


def draft_cost(records: list, start: dict | None) -> dict | None:
    """What one draft more costs a step, by the arms of `records` (`[(name, its arm.json), ...]`, of one engine) that ran as `start` (the `start` that PROFILE.json has of a llama.cpp profile) but for the number of
    drafts: `{"cutoff", "workload", "draft_ms", "token_ms", "arms"}`, None when they do not say it.

    An arm counts when it did not fail, its flags are the start's but for the number of drafts, its variables are the start's and its binary is the start's. That is the binary of the newest companion of the start's
    profile, an arm that ran its own command line under the Vulkan logger (`PERF_LOGGER`; it slows a step, so a companion is no point itself): an engine with a patch that a round tried ran the same words later, on a
    binary of its own. Without a companion among `records` it is the binary of the newest arm.

    On each workload that an arm drafted on it is a point, the drafts and the milliseconds of a step: `draft_ms` is the slope of the least-squares line through the points, and `token_ms` what a token took at the
    start's own number of drafts. A draft that is taken saves a token, so it pays when it is taken more often than `draft_ms / token_ms`: `cutoff` is the smallest of these over the workloads, `workload` the one that it
    is of and `arms` its points. llama.cpp compares the floor (`--spec-draft-p-min`) with the probability of the one token that it drafts, which is never under the chance that every draft up to it is taken: what a
    floor at `cutoff` leaves out did not pay on any workload.

    A workload says nothing without an arm at the start's own number, when the drafts of its points are not `MIN_DRAFTS_APART`, and when its slope is not above 0. What a step pays for a batch of another size than the
    one before it (the counter `graph-reuse`) is in no point, because these arms draft as many every time: a floor can still lose, and an exploration decides."""
    costs = []
    for workload, points in (_draft_points(records, start) if start else {}).items():
        drafts, own = [point["drafts"] for point in points], [point for point in points if point["own"]]
        if not own or max(drafts) - min(drafts) < MIN_DRAFTS_APART:
            continue
        slope = statistics.linear_regression(drafts, [point["ms"] for point in points]).slope
        if slope > 0:
            token_ms = sum(point["steps"] * point["ms"] for point in own) / sum(point["steps"] * point["tokens"] for point in own)
            costs.append({"cutoff": slope / token_ms, "workload": workload, "draft_ms": slope, "token_ms": token_ms, "arms": [point["arm"] for point in points]})
    return min(costs, key=lambda cost: cost["cutoff"], default=None)

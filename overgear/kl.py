"""The KL maths and the gate of a change that alters the answers: KL20 of one position, the points of a run against a reference, the
bootstrap interval over prompts, the noise floor, and the verdict.

A run is *teacher-forced*: every engine is given the same text, a prompt and the reference's own greedy continuation, and prints the distribution it
would give for the next token at each position (`ref_tool`, `overgear/docs/REFERENCE.md`). `read_rows` reads those rows by prompt name. `positions`
puts a run next to the reference and gives one point per position; the points are what `summary`, `bootstrap`, `paired` and `gate` work on.

- **KL20** (`kl20`): the reference's 20 most likely ids, both distributions renormalised over them, natural log. An id the engine does not print takes
  the engine's lowest printed logprob (`Row.lp`), so the number depends on how many ids a row lists: compare rows of the same width.
- **Positions.** A prompt of P tokens is scored at positions P-1 (the *first* token: the prompt path) to the second to last token (the
  *continuation*: the decode path). The gate is over the continuation; the first-token rows are summarised beside it and never judged.
- **A confident flip** is a continuation position where the engine's argmax is not the reference's and the reference prefers its own by more than
  `flip_margin_nats`. An engine argmax outside the reference's printed list is floored like any unlisted id, so the margin is a lower bound.
- **The bootstrap** resamples *prompts* with replacement (a position is not independent of its neighbours), `random.Random(seed)`, and the 95 %
  interval is the sorted results at `int(0.025 * n)` and `int(0.975 * n) - 1`. The lab's study (2026-12-05) used the same rule, so its intervals can
  be reproduced from the same points in the same prompt order (the draws are indices into the prompts in the order they first appear).
- **KL20 does not see where the rest of the mass goes.** It renormalises both sides over the reference's 20 most likely ids, so a candidate that moves
  60 % of its mass to an id outside them and keeps the rest in proportion has a KL20 of 0. Each point therefore also carries `dlp_target` (the change of
  the logprob of the reference's own next token) and `outside` / `ref_outside` (the probability that the engine / the reference gives to ids outside
  those 20), and `summary` has their means: `target_lp_change`, `outside_mass` and `ref_outside_mass`. They are reported and decide nothing.
- **Parts** (`by_part`). A model whose template cannot turn thinking off writes its reasoning between two markers before the answer, and a reference
  continuation then holds thought tokens and answer tokens. `by_part` cuts the points of a run at the closing marker, so that each part has its
  own summary and no report labels a thought as an answer (`overgear.thinking`).
- **The gate** (`gate`) passes when the continuation mean is at most `max_ratio` times the baseline's, the p95 at most `max_p95_ratio` times, the
  top-1 agreement at most `top1_points` below, and the confident flips are not higher beyond their bootstrap interval. The noise floor (two correct
  engines against each other) is reported with it (`floor_class`) and does not decide. A baseline that is exactly 0 has no scale for the ratios and the points: the
  gate then asks for a mean of at most `zero_floor_kl_max` and a top-1 rate of at least `zero_floor_top1_min_pct` instead, and judges the flips as always.
  The limits are the user's, model by model (RULES.md, "The answer-changing gate"): the result lists each check with its value, its limit and the rule
  that sets it (`limits`), says whether the arm is exact against an exact baseline (`exact`), and, when the floor is made of the file's two correct runs, how far
  they are apart (`spread`) and whether the arm lies within that distance of the baseline (`within_noise`). Neither of the last two decides: they are what
  the user reads when a limit fails engines that the module itself calls correct.

Standard library only: the system python has no numpy. Sums are `math.fsum`, so a number does not depend on the order of the positions.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


class KLError(ValueError):
    pass


@dataclass(frozen=True)
class Row:
    """One row of ref_tool: the distribution of the next token after position `pos`. `top` maps the ids the run printed to their logprobs, in the
    order it printed them (the order of the logits, most likely first)."""

    pos: int
    target: int
    lp_target: float
    argmax: int
    lp_argmax: float
    top: dict[int, float]

    def lp(self, id: int) -> float:
        """The logprob of `id`; an id the row does not list is floored at the lowest logprob it does list (a ceiling of what it can be)."""
        found = self.top.get(id)
        return found if found is not None else min(self.top.values())


# ------------------------------------------------------------------ reading

def _row(fields: list[str]) -> Row:
    """The Row of one split line of ref_tool, or ValueError saying what is wrong with it."""
    if len(fields) < 7:
        raise ValueError("a row has name, pos, target, lp_target, argmax, lp_argmax and at least one id:logprob pair, got %d fields" % len(fields))
    if not fields[0]:
        raise ValueError("the prompt name is empty")
    top: dict[int, float] = {}
    for pair in fields[6:]:
        id_text, colon, lp_text = pair.partition(":")
        if not colon:
            raise ValueError("%r is not id:logprob" % pair)
        id, lp = int(id_text), float(lp_text)
        if not math.isfinite(lp):
            raise ValueError("the logprob in %r is not a finite number" % pair)
        if id in top:
            raise ValueError("id %d is listed twice" % id)
        top[id] = lp
    lp_argmax = float(fields[5])
    if not math.isfinite(lp_argmax):
        raise ValueError("lp_argmax %r is not a finite number" % fields[5])
    return Row(int(fields[1]), int(fields[2]), float(fields[3]), int(fields[4]), lp_argmax, top)


def read_rows(path: str) -> dict[str, list[Row]]:
    """The rows of a ref_tool output file (`score` or `score1`) by prompt name, each name's rows in file order. Empty lines are skipped. A line that is
    not a row, a prompt and position that appear twice, and a file that cannot be read are refused with KLError naming the file (and the line). A
    row may list fewer ids than the 20 that KL20 looks at; `lp_target` may be `nan` (no target)."""
    found: dict[str, list[Row]] = {}
    seen: set[tuple[str, int]] = set()
    try:
        with open(path, encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                line = line.rstrip("\r\n")
                if not line:
                    continue
                fields = line.split("\t")
                try:
                    row = _row(fields)
                except ValueError as error:
                    raise KLError("%s:%d: %s" % (path, number, error)) from None
                name = fields[0]
                if (name, row.pos) in seen:
                    raise KLError("%s:%d: prompt %r position %d appears twice" % (path, number, name, row.pos))
                seen.add((name, row.pos))
                found.setdefault(name, []).append(row)
    except (OSError, UnicodeDecodeError) as error:
        raise KLError("%s: cannot be read as text (%s)" % (path, getattr(error, "strerror", None) or error)) from None
    return found


# ------------------------------------------------------------------ one position

def _logsumexp(values: list[float]) -> float:
    """log(sum(exp(v))), the largest value taken out first so that logprobs of -800 do not underflow to a sum of zero."""
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


def kl20(ref: Row, eng: Row, k: int = 20) -> float:
    """KL(ref || eng) in nats over the `k` ids the reference lists first (its most likely), both distributions renormalised over them. An id the
    engine does not list takes the engine's lowest listed logprob. A reference that lists fewer than `k` ids is renormalised over those it has.
    The same row on both sides gives exactly 0.0."""
    if k < 1:
        raise KLError("KL20 looks at at least one id, not %d" % k)
    if not ref.top or not eng.top:
        raise KLError("a row that lists no ids has no distribution")
    ids = list(ref.top)[:k]
    log_p = [ref.top[i] for i in ids]
    log_q = [eng.lp(i) for i in ids]
    norm_p, norm_q = _logsumexp(log_p), _logsumexp(log_q)
    terms = []
    for lp, lq in zip(log_p, log_q):
        lp, lq = lp - norm_p, lq - norm_q
        terms.append(math.exp(lp) * (lp - lq))
    return math.fsum(terms)


def percentile(values: list[float], q: float) -> float:
    """The `q` percent point (0 to 100) of `values` by linear interpolation between the closest ranks: numpy's default, the rule of the lab's tables."""
    if not values:
        raise KLError("a percentile of no values")
    if not 0 <= q <= 100:
        raise KLError("a percentile is between 0 and 100, not %s" % q)
    ordered = sorted(values)
    index = (len(ordered) - 1) * (q / 100)
    below = math.floor(index)
    low, high = ordered[below], ordered[min(below + 1, len(ordered) - 1)]
    gamma = index - below
    span = high - low
    return float(high - span * (1 - gamma) if gamma >= 0.5 else low + span * gamma)  # numpy's lerp: the nearer end first


# ------------------------------------------------------------------ points

def _by_position(name: str, rows: list[Row], side: str) -> dict[int, Row]:
    by_pos = {row.pos: row for row in rows}
    if len(by_pos) != len(rows):
        raise KLError("prompt %r lists a position twice on the %s side" % (name, side))
    return by_pos


def _outside_mass(row: Row, ids: list[int]) -> float:
    """The probability that `row` gives to the ids outside `ids`: 1 minus what it lists for them, at least 0. An id the row does not list counts as 0,
    so the number is the row's mass on every other id, the ones it lists and the ones it does not."""
    return max(0.0, 1.0 - math.fsum(math.exp(row.top[i]) for i in ids if i in row.top))


def positions(ref: dict, eng: dict, prompt_len: dict, margin: float, k: int = 20) -> list[dict]:
    """One point per scored position of a run against the reference: {"name", "pos", "first": pos == P-1, "kl" (KL20), "top1": same argmax,
    "dlp1": the gap between the two logprobs of the reference's argmax, "flip", "dlp_target": the engine's logprob of the reference's own next token minus
    the reference's (negative: the engine finds it less likely; None when a row has no target), "outside" and "ref_outside": the probability that the
    engine and the reference give to ids outside the reference's `k` most likely}. `ref` and `eng` are `read_rows` results, `prompt_len` the length P
    of each prompt in tokens, `margin` the nats of a confident flip, `k` the ids KL20 looks at (the rules' `kl.topk`, 20 by default). A prompt or a
    position that one side lacks, a position given twice, and two runs that were not given the same text (another target token at a position) are
    refused with KLError. The points follow the reference's order."""
    for name in ref:
        if name not in eng:
            raise KLError("prompt %r has no rows on the engine side" % name)
    for name in eng:
        if name not in ref:
            raise KLError("prompt %r has no rows on the reference side" % name)
    found = []
    for name, ref_rows in ref.items():
        if name not in prompt_len:
            raise KLError("prompt %r has no prompt length" % name)
        by_ref, by_eng = _by_position(name, ref_rows, "reference"), _by_position(name, eng[name], "engine")
        for pos in by_ref:
            if pos not in by_eng:
                raise KLError("prompt %r position %d is missing on the engine side" % (name, pos))
        for pos in by_eng:
            if pos not in by_ref:
                raise KLError("prompt %r position %d is missing on the reference side" % (name, pos))
        for pos, r in by_ref.items():
            e = by_eng[pos]
            if r.target != e.target:
                raise KLError("prompt %r position %d: the reference scores token %d and the engine token %d, so they were not given the same text"
                              % (name, pos, r.target, e.target))
            first = pos == prompt_len[name] - 1
            top1 = r.argmax == e.argmax
            flip = not first and not top1 and r.lp_argmax - r.lp(e.argmax) > margin
            ids = list(r.top)[:k]
            moved = e.lp_target - r.lp_target
            found.append({"name": name, "pos": pos, "first": first, "kl": kl20(r, e, k), "top1": top1,
                          "dlp1": abs(r.lp(r.argmax) - e.lp(r.argmax)), "flip": flip, "dlp_target": moved if math.isfinite(moved) else None,
                          "outside": _outside_mass(e, ids), "ref_outside": _outside_mass(r, ids)})
    return found


def _mean(values: list[float]) -> float:
    return math.fsum(values) / len(values)


def mean_of(points: list[dict]) -> float:
    """The mean KL20 of `points`."""
    if not points:
        raise KLError("the mean of no points")
    return _mean([p["kl"] for p in points])


def _mean_of_key(points: list[dict], key: str) -> float | None:
    """The mean of `key` over the points that have a number for it, None when none has."""
    found = [p[key] for p in points if p.get(key) is not None]
    return _mean(found) if found else None


def summary(points: list[dict]) -> dict:
    """The numbers of a run: over its continuation points `n`, `mean`, `median`, `p95` and `max` of KL20, `top1` (percent of the positions whose
    argmax is the reference's), `flips` (confident flips), `target_lp_change` (the mean change of the logprob of the reference's own next token, which
    KL20 does not see: negative means the engine finds it less likely), `outside_mass` and `ref_outside_mass` (the mean probability that the engine and
    the reference give to ids outside the reference's top ids: KL20 renormalises over those ids, so a mass that moves out of them does not show in it);
    `first` has `n`, `mean` and `top1` of its first-token points (`None`s without any). A run with no continuation point is refused: there is nothing to judge."""
    continuation = [p for p in points if not p["first"]]
    first = [p for p in points if p["first"]]
    if not continuation:
        raise KLError("no continuation position to summarise")
    values = [p["kl"] for p in continuation]
    return {"n": len(values), "mean": _mean(values), "median": percentile(values, 50), "p95": percentile(values, 95), "max": max(values),
            "top1": _percent(continuation), "flips": sum(1 for p in continuation if p["flip"]),
            "target_lp_change": _mean_of_key(continuation, "dlp_target"), "outside_mass": _mean_of_key(continuation, "outside"),
            "ref_outside_mass": _mean_of_key(continuation, "ref_outside"),
            "first": {"n": len(first), "mean": mean_of(first) if first else None, "top1": _percent(first) if first else None}}


def _percent(points: list[dict]) -> float:
    """The share of `points` whose argmax is the reference's, in percent: one division, so 94.77 % of 10000 positions is the double 94.77."""
    return 100.0 * sum(1 for p in points if p["top1"]) / len(points)


def by_part(points: list[dict], prompt_len: dict, closes: dict) -> dict:
    """`{"thought": points, "answer": points}`: the points of a run cut at the closing marker of the reasoning. `closes` maps a prompt name to the index, in
    the reference's continuation, of the token that closes its thought (`overgear.thinking`); the point of a position `pos` scores the continuation token at index
    `pos - (P - 1)`, which is part of the thought when it is at most that index (the closing marker itself is the decision to stop thinking) and of the answer
    after it. A prompt that is not in `closes` has no thought: all its points are the answer. `prompt_len` is the length P of each prompt, as for `positions`.
    A part that has no point is an empty list."""
    found: dict[str, list] = {"thought": [], "answer": []}
    for p in points:
        name = p["name"]
        if name not in prompt_len:
            raise KLError("prompt %r has no prompt length" % name)
        closed_at = closes.get(name)
        thought = closed_at is not None and p["pos"] - (prompt_len[name] - 1) <= closed_at
        found["thought" if thought else "answer"].append(p)
    return found


# ------------------------------------------------------------------ the bootstrap

def _resample(by_prompt: dict, stat, n: int, seed: int) -> tuple[float, float]:
    """The 95 % interval of `stat` over `n` resamples of whole prompts: each draws as many prompts as there are, with replacement, and `stat` gets the
    values of the drawn prompts together. The interval is the sorted results at int(0.025 n) and int(0.975 n) - 1."""
    if n < 1:
        raise KLError("a bootstrap needs at least one resample, not %d" % n)
    rng = random.Random(seed)
    names = list(by_prompt)
    results = []
    for _ in range(n):
        pool = []
        for name in (rng.choice(names) for _ in names):
            pool += by_prompt[name]
        results.append(stat(pool))
    results.sort()
    return results[int(0.025 * n)], results[int(0.975 * n) - 1]


def bootstrap(points: list[dict], stat, n: int, seed: int) -> tuple[float, float]:
    """The 95 % interval of `stat(points)` over `n` resamples of the prompts of `points`, seeded with `seed` (`random.Random(seed)`). `stat` gets
    the points of the drawn prompts, for example `mean_of`."""
    if not points:
        raise KLError("a bootstrap of no points")
    by_prompt: dict[str, list[dict]] = {}
    for p in points:
        by_prompt.setdefault(p["name"], []).append(p)
    return _resample(by_prompt, stat, n, seed)


def _per_key(points: list[dict], value) -> dict:
    """{(name, pos): the mean of `value(point)` over the points with that key}: a pooled run (several starts of one arm) has each key several times."""
    seen: dict[tuple, list[float]] = {}
    for p in points:
        seen.setdefault((p["name"], p["pos"]), []).append(value(p))
    return {key: _mean(values) for key, values in seen.items()}


def _shared(arm: list[dict], base: list[dict], value) -> tuple[dict, list[float], list[float]]:
    """For the positions both runs have: `value(arm) - value(base)` by prompt (the arm's order), then the arm's own values and the base's. A run that
    has a position several times is averaged there first, so no start is dropped: the lab's pairing kept the last one (numerics.md 1.7, item 1)."""
    arm_at, base_at = _per_key(arm, value), _per_key(base, value)
    by_prompt: dict[str, list[float]] = {}
    arm_values, base_values = [], []
    for (name, pos), mine in arm_at.items():
        if (name, pos) in base_at:
            theirs = base_at[(name, pos)]
            by_prompt.setdefault(name, []).append(mine - theirs)
            arm_values.append(mine)
            base_values.append(theirs)
    if not by_prompt:
        raise KLError("the arm and the base have no shared position")
    return by_prompt, arm_values, base_values


def paired(arm: list[dict], base: list[dict], n: int, seed: int) -> dict:
    """The mean of `arm.kl - base.kl` over the positions both have, with the 95 % interval over prompts (`n` resamples, `seed`): {"mean", "low",
    "high"}. Negative means the arm is closer to the reference. With several base runs their KL is averaged at each position first (and the same for
    an arm of several starts). The points given are the ones compared: pass the continuation points, or the first-token points, as you mean."""
    by_prompt, _, _ = _shared(arm, base, lambda p: p["kl"])
    low, high = _resample(by_prompt, _mean, n, seed)
    return {"mean": _mean([d for found in by_prompt.values() for d in found]), "low": low, "high": high}


def flip_difference(arm: list[dict], base: list[dict], n: int, seed: int) -> dict:
    """The confident flips of the arm and of the base over the positions both have, their difference and its 95 % interval over prompts: {"arm",
    "base", "diff", "low", "high"}. A run of several starts counts the share of its starts that flip at each position, so the counts of a pooled
    base and a single arm are comparable. The arm has more flips than the base beyond the noise when `low` is above 0."""
    by_prompt, arm_values, base_values = _shared(arm, base, lambda p: 1.0 if p["flip"] else 0.0)
    arm_total, base_total = math.fsum(arm_values), math.fsum(base_values)
    low, high = _resample(by_prompt, math.fsum, n, seed)
    return {"arm": arm_total, "base": base_total, "diff": arm_total - base_total, "low": low, "high": high}


# ------------------------------------------------------------------ the floor and the gate

def floor(batch: dict, decode: dict) -> dict:
    """The noise floor: two correct engines scored against the reference, the file's own batch run and its token by token run on the GPU. The mean
    of the two summaries' `mean`, `p95` and `top1`."""
    return {key: (batch[key] + decode[key]) / 2 for key in ("mean", "p95", "top1")}


def floor_class(summary: dict, floor: dict, rules_kl: dict) -> str:
    """Where a run lies against the floor: "within" (mean and p95 at most `floor_within` times the floor's, top-1 at most `floor_top1_points` below
    it), "degraded" (mean above `floor_degraded` times, or top-1 more than `degraded_top1_points` below; the p95 is not part of it) or "worse". Against a floor
    that is exactly 0 (mean and p95) no multiple means anything: a run is "within" when it is inside the limits of an exact baseline (`zero_floor_kl_max`,
    `zero_floor_top1_min_pct`) and "degraded" when it is not."""
    if floor["mean"] == 0 and floor["p95"] == 0:
        return "within" if _inside_zero_floor_limits(summary, rules_kl) else "degraded"
    if summary["mean"] > rules_kl["floor_degraded"] * floor["mean"] or summary["top1"] < floor["top1"] - rules_kl["degraded_top1_points"]:
        return "degraded"
    if (summary["mean"] <= rules_kl["floor_within"] * floor["mean"] and summary["p95"] <= rules_kl["floor_within"] * floor["p95"]
            and summary["top1"] >= floor["top1"] - rules_kl["floor_top1_points"]):
        return "within"
    return "worse"


def _inside_zero_floor_limits(summary: dict, rules_kl: dict) -> bool:
    """Whether a run's mean KL20 is at most `zero_floor_kl_max` and its top-1 rate at least `zero_floor_top1_min_pct`: the limits of a baseline of exactly 0."""
    return summary["mean"] <= rules_kl["zero_floor_kl_max"] and summary["top1"] >= rules_kl["zero_floor_top1_min_pct"]


def _ratio(value: float, base: float) -> float | None:
    """value / base; 0 against 0 is equal (1.0) and a value above a base of 0 has no ratio (None: nothing is infinitely worse in a file)."""
    if base == 0:
        return 1.0 if value == 0 else None
    return value / base


def _spread(floor_summary: dict) -> dict | None:
    """How far apart the two correct runs of the floor are: `{"mean", "p95", "top1"}`, the absolute differences between the file's batch run and its token by
    token run, or None when `floor_summary` is not made of two runs (it has no `batch` and `decode`: a strata-q4 floor is one run against another). It is
    the least that two engines the module calls correct differ by on this model, whatever the limits say."""
    batch, decode = floor_summary.get("batch"), floor_summary.get("decode")
    if not isinstance(batch, dict) or not isinstance(decode, dict):
        return None
    return {key: abs(batch[key] - decode[key]) for key in ("mean", "p95", "top1")}


def _within_noise(arm: dict, base: dict, spread: dict | None, rules_kl: dict) -> bool | None:
    """Whether the arm is no further from the baseline than its limits allow or than the floor's two runs are from each other, whichever is more: the mean and
    the p95 at most `max(limit * base - base, spread)` above the baseline's, the top-1 at most `max(top1_points, spread)` below it. None without a spread, and
    against a baseline that is exactly 0 (there is no floor of two runs then). It is a reading of the verdict, not the verdict."""
    if spread is None or (base["mean"] == 0 and base["max"] == 0):
        return None
    return (arm["mean"] - base["mean"] <= max((rules_kl["max_ratio"] - 1) * base["mean"], spread["mean"])
            and arm["p95"] - base["p95"] <= max((rules_kl["max_p95_ratio"] - 1) * base["p95"], spread["p95"])
            and base["top1"] - arm["top1"] <= max(rules_kl["top1_points"], spread["top1"]))


def gate(arm_points: list[dict], base_points: list[dict], floor_summary: dict, rules_kl: dict) -> dict:
    """The gate of a change that alters the answers: {"pass", "reasons", "ratio", "p95_ratio", "top1_points", "flips", "paired", "floor", "arm",
    "base", "limits", "spread", "within_noise", "exact"}. `arm_points` and `base_points` are the `positions` of the changed run and of the baseline (a pooled baseline of several starts is
    fine) against the same reference, over the same positions; `floor_summary` is `floor`'s (with the `batch` and `decode` summaries it was made of, when it has them);
    `rules_kl` is `rules.DEFAULTS["kl"]` or the series'.
    `ratio` and `p95_ratio` are `None` when the baseline's mean (or p95) is 0 and the arm's is not: the ratio is undefined, so the check fails and
    `reasons` says so (a file never holds Infinity), unless the whole baseline is 0 (below).

    It passes when `ratio` (the continuation mean KL20 over the baseline's) is at most `max_ratio`, `p95_ratio` at most `max_p95_ratio`,
    `top1_points` (the arm's top-1 percent minus the baseline's) at least minus `top1_points`, and the confident flips are not higher beyond their
    interval (`flips["low"]` is not above 0). `reasons` names each check that failed, none when it passes. `paired` (the continuation rows only)
    and `floor` are reported beside the verdict and do not decide.

    A baseline that is exactly 0 (mean and maximum KL20: a strata-q4 base that repeated itself bit for bit, which `overgear.numerics` passes as the baseline) gives the
    ratios no scale: the check of the mean and of the p95 and the top-1 points are replaced by two absolute limits, the mean KL20 at most `zero_floor_kl_max` and the
    top-1 rate at least `zero_floor_top1_min_pct` (the gate that the user's route-prior study of 2026-11-29 set before its runs: 0.01 and 97 %; its first-token KL is
    not measured here), and the confident flips are judged as always. An arm that is exact too has the ratio 1.0 and passes; the ratios of any other stay `None`, for
    information, and decide nothing. The reasons name the limit and its rule.

    What the user reads to set a limit for a model, beside the verdict (none of it decides): `limits`, one `{"check", "value", "op", "limit", "pass", "rule"}`
    for each check, with the rule's name; `exact`, for a baseline that is exactly 0, whether the arm reproduced it (mean and maximum KL20 0 and top-1 100 %: a change
    that is exact is told from one that merely stays within the absolute limits), else None; `spread`, how far apart the floor's two runs are (`_spread`: the least that two
    correct runs of this file differ by), and `within_noise` (`_within_noise`), whether the arm is within the limits or within that spread of the baseline.
    """
    if {(p["name"], p["pos"]) for p in arm_points} != {(p["name"], p["pos"]) for p in base_points}:
        raise KLError("the arm and the base do not cover the same positions: judge them on the same prompts")
    arm, base = summary(arm_points), summary(base_points)
    ratio, p95_ratio = _ratio(arm["mean"], base["mean"]), _ratio(arm["p95"], base["p95"])
    top1_points = arm["top1"] - base["top1"]
    flips = flip_difference(arm_points, base_points, rules_kl["bootstrap"], rules_kl["seed"])
    shift = paired([p for p in arm_points if not p["first"]], [p for p in base_points if not p["first"]], rules_kl["bootstrap"], rules_kl["seed"])
    reasons, limits = [], []

    def check(name: str, value, op: str, limit, ok: bool, rule: str) -> bool:
        limits.append({"check": name, "value": value, "op": op, "limit": limit, "pass": ok, "rule": rule})
        return ok

    exact_base = base["mean"] == 0 and base["max"] == 0
    if exact_base:
        if not check("mean", arm["mean"], "<=", rules_kl["zero_floor_kl_max"], arm["mean"] <= rules_kl["zero_floor_kl_max"], "kl.zero_floor_kl_max"):
            reasons.append("the mean KL20 is %.4g, above the limit of %g that a baseline that reproduced itself exactly has (kl.zero_floor_kl_max)"
                           % (arm["mean"], rules_kl["zero_floor_kl_max"]))
        if not check("top1", arm["top1"], ">=", rules_kl["zero_floor_top1_min_pct"], arm["top1"] >= rules_kl["zero_floor_top1_min_pct"], "kl.zero_floor_top1_min_pct"):
            reasons.append("the top-1 agreement is %.2f %%, below the limit of %g %% that a baseline that reproduced itself exactly has (kl.zero_floor_top1_min_pct)"
                           % (arm["top1"], rules_kl["zero_floor_top1_min_pct"]))
    else:
        for word, found, arm_value, most, rule in (("mean", ratio, arm["mean"], rules_kl["max_ratio"], "kl.max_ratio"),
                                                   ("p95", p95_ratio, arm["p95"], rules_kl["max_p95_ratio"], "kl.max_p95_ratio")):
            if found is None:
                check(word, None, "<=", most, False, rule)
                reasons.append("the baseline's %s KL20 is 0 and the arm's is %g: the ratio is undefined, so the arm does not pass" % (word, arm_value))
            elif not check(word, found, "<=", most, found <= most, rule):
                reasons.append("the %s KL20 is %.3f times the baseline's (at most %g)" % (word, found, most))
        if not check("top1", -top1_points, "<=", rules_kl["top1_points"], top1_points >= -rules_kl["top1_points"], "kl.top1_points"):
            reasons.append("the top-1 agreement is %.2f points below the baseline's (at most %g)" % (-top1_points, rules_kl["top1_points"]))
    if not check("flips", flips["low"], "<=", 0, not flips["low"] > 0, "the low end of the 95 % interval of the flips' difference"):
        reasons.append("confident flips are higher by %g, beyond the interval (%g to %g)" % (flips["diff"], flips["low"], flips["high"]))
    spread = _spread(floor_summary)
    return {"pass": not reasons, "reasons": reasons, "ratio": ratio, "p95_ratio": p95_ratio, "top1_points": top1_points, "flips": flips,
            "paired": shift, "floor": floor_class(arm, floor_summary, rules_kl), "arm": arm, "base": base, "limits": limits, "spread": spread,
            "within_noise": _within_noise(arm, base, spread, rules_kl), "exact": (arm["mean"] == 0 and arm["max"] == 0 and arm["top1"] == 100.0) if exact_base else None}

"""Statistics for speed series: medians, ranges, the verdict rule and bootstrap intervals.

An arm is the list of per-run values (tok/s) of one start of the engine;
a series compares the old arms with the new arms. Only the three words below leave this module, and the rule never
looks at a bootstrap interval: intervals are reported beside the verdict, they do not replace it.
"""

from __future__ import annotations

import random
import statistics

FASTER = "faster"
SLOWER = "slower"
NO_DIFFERENCE = "no difference measured"

# The verdict needs a gain of more than 3 % of the old value.
MIN_REL = 0.03

# The workloads whose speed a change is kept for (procedure/08-confirm.md, the decision rule of a campaign): the user's own prose and code prompts, ten different ones each, so that no cache
# is flattered by a repeat. A gain on `w4` alone is the frozen long prompt flattering the change.
PRIMARY_WORKLOADS = ("u2", "u5")

# What a read cell of a series is called: the name of its workload and this (`w4.read`). The cell judges the prompt reading of the workload, the tokens a second that the server read of
# the prompt (`overgear.arms.read_of`), with the words and the rules of a decode cell. A change that reads faster is kept for it as for a faster decode.
READ_SUFFIX = ".read"


def decision_problem(words: dict) -> str | None:
    """Why the verdict words of one compare entry, `{cell: word}` (`faster`, `slower`, `no difference measured` or `not evaluated`, a word's parenthesis left out; a cell is a workload's
    decode or, with `READ_SUFFIX`, its prompt reading), do not keep the change under the decision rule of a campaign, None when they do: the rule keeps a change only when the verdict is
    `faster` on a primary workload (`PRIMARY_WORKLOADS`) or on a read cell and no compared cell is `slower`. Of the 38 real series with `u2` and `u5` evaluated, 4 gains that the whole set
    kept had been dropped, and 3 losses had been kept, by a judged set of `w2,u2`. A read cell counts because the user's wait is the wait for the first token as much as the decode: 64 to
    75 % of a request of his coding load."""
    slower = [name for name, word in words.items() if word == SLOWER]
    if slower:
        return "the series says slower on %s" % ", ".join(slower)
    if FASTER not in words.values():
        return "the series says faster on no workload (%s)" % ", ".join("%s: %s" % item for item in words.items())
    if not any(word == FASTER and (name in PRIMARY_WORKLOADS or name.endswith(READ_SUFFIX)) for name, word in words.items()):
        return "the series says faster on %s alone, which is no primary workload (%s are) and no prompt reading (a `%s` cell): %s" % (
            ", ".join(name for name, word in words.items() if word == FASTER), " and ".join(PRIMARY_WORKLOADS), READ_SUFFIX, ", ".join("%s: %s" % item for item in words.items()))
    return None


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def describe(values: list[float]) -> dict:
    """Count, median, range and worst run of one arm. The worst run is the minimum: the values are tok/s."""
    return {"n": len(values), "median": median(values), "min": min(values), "max": max(values), "worst": min(values)}


def _arm_medians(arms: list[list[float]]) -> list[float]:
    if not arms or not all(arms):
        raise ValueError("every arm needs at least one run, and a verdict needs at least one arm on each side")
    return [median(arm) for arm in arms]


def verdict(old_arms: list[list[float]], new_arms: list[list[float]], min_rel: float = MIN_REL) -> dict:
    """The speed verdict.

    "faster" needs all four: every new arm median above every old arm median, the pooled difference of the arm medians
    above the old arm gap, above the new arm gap, and above min_rel of the old value. "slower" is the mirror image.
    Anything else is "no difference measured". Every comparison is strict.

    Raises ValueError when either side has no arm or an arm has no run: a failed arm is "not evaluated", and the
    caller decides that before it asks for a verdict.
    """
    mo = _arm_medians(old_arms)
    mn = _arm_medians(new_arms)
    pooled = statistics.fmean(mn) - statistics.fmean(mo)
    old_gap = max(mo) - min(mo)
    new_gap = max(mn) - min(mn)
    rel = pooled / statistics.fmean(mo)
    word = NO_DIFFERENCE
    if min(mn) > max(mo) and pooled > old_gap and pooled > new_gap and rel > min_rel:
        word = FASTER
    elif max(mn) < min(mo) and -pooled > old_gap and -pooled > new_gap and -rel > min_rel:
        word = SLOWER
    return {"word": word, "pooled_diff": pooled, "old_gap": old_gap, "new_gap": new_gap, "rel": rel}


def reached(new_arms: list[list[float]], target: float) -> bool:
    """A target is reached only if every new arm median is at or above it.

    No arms reach nothing: reached([], target) is False. An arm with no runs raises ValueError, as in verdict.
    """
    return bool(new_arms) and all(m >= target for m in _arm_medians(new_arms))


def bootstrap_ci(values: list[float], stat=median, n: int = 2000, seed: int = 1) -> tuple[float, float]:
    """The 2.5 % and 97.5 % points of `stat` over n resamples of `values` (the seed makes it reproducible)."""
    rng = random.Random(seed)
    draws = sorted(stat([rng.choice(values) for _ in values]) for _ in range(n))
    cut = int(0.025 * n)
    return draws[cut], draws[n - 1 - cut]

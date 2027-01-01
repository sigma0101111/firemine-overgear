"""Whether two arms answer alike: the exactness probe's answers (`probe.json`, workload `x3`) compared token by token.

An arm with workload `x3` saves six greedy answers that are not streamed, with the logprob of every chosen token and of its two best
alternatives (`arms._run_probe`; the record is `probe.json` in the arm's directory). `compare` puts two of them side by side:

- an answer is *identical* when its text, its reasoning and every token, logprob and alternative are equal, floats by `==`: a change that
  is exact does not move one bit, and a logprob that moved in the last digit is a change of the arithmetic;
- the *first divergence* is the first token that is not the same one (or the place where one answer ended and the other did not): its
  index, the six tokens before it, what each side chose with its two best alternatives, and the gap between its top two (a small gap is
  a tie broken the other way, a large one is a different computation). `max_gap_before` is the largest difference of a logprob over the
  tokens the two share before it: the noise the arithmetic had made already;
- two sets of answers are *not comparable* when they are not answers to the same prompts (other labels, in another order, or another
  file under one label): there is nothing to say about them.

No environment makes llama.cpp deterministic by itself: an answer depends on what the server has seen before it (docs/multi-engine.md,
"An answer is the same only when both sides replay the same request history"). So the probe is the first six requests of a fresh server,
each prompt cold and then cached, and two arms are compared only on the same six. A drafter changes the numbers of the verification
batch too: compare an arm with an arm that runs the same drafts.

`describe` lays a result out as lab/speed/compare_exact.py did. The command is `overgear exact <slug> <sid>/<arm> <sid>/<arm>`: exit 0
for identical, 4 for differs, 1 for not comparable or for an error.
"""

from __future__ import annotations

import json
import os
import re

from overgear import cli, paths
from overgear.campaign import Campaign, CampaignError
from overgear.common import is_number as _number
from overgear.workloads import PROBE_FILE

# How many tokens before a divergence `describe` and `after` show.
CONTEXT_TOKENS = 6
# The exit code of a result that differs; 0 is identical, 1 is an error or not comparable (the code of every refusal).
DIFFERS_CODE = 4
_EXIT = {"identical": 0, "differs": DIFFERS_CODE, "not comparable": 1}
_ARM = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)/([A-Za-z0-9][A-Za-z0-9._-]*)")


class ExactError(ValueError):
    pass


# ------------------------------------------------------------------ reading

def _check_record(number: int, record) -> None:
    """ExactError naming `number` (from 1) when `record` is not an entry of probe.json."""
    def refuse(why: str) -> ExactError:
        return ExactError("%s: record %d %s" % (PROBE_FILE, number, why))

    if not isinstance(record, dict):
        raise refuse("is not an object")
    for key in ("label", "prompt_sha", "text", "reasoning"):
        if not isinstance(record.get(key), str):
            raise refuse("has no text %r" % key)
    tokens = record.get("tokens")
    if not isinstance(tokens, list):
        raise refuse("has no list 'tokens'")
    for index, row in enumerate(tokens):
        shaped = (isinstance(row, list) and len(row) == 3 and isinstance(row[0], str) and _number(row[1]) and isinstance(row[2], list)
                  and all(isinstance(alternative, list) and len(alternative) == 2 and isinstance(alternative[0], str) and _number(alternative[1])
                          for alternative in row[2]))
        if not shaped:
            raise refuse("token %d is not [token, logprob, [[alternative, logprob], ...]]" % index)
    draft = record.get("draft")
    if draft is not None and not (isinstance(draft, dict) and set(draft) == {"accepted", "generated"}):
        raise refuse("has a 'draft' that is neither null nor {accepted, generated}")


def load(arm_dir: str) -> list[dict]:
    """The probe of the arm in `arm_dir`: the entries of its probe.json, checked for their shape. ExactError for an arm that has none,
    for a file that is not JSON and for one that is not a non-empty list of entries."""
    path = os.path.join(arm_dir, PROBE_FILE)
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        raise ExactError("%s has no %s (the arm did not run workload x3, or failed before its six answers were in): give the arm workload x3"
                         % (arm_dir, PROBE_FILE)) from None
    except OSError as error:
        raise ExactError("cannot read %s: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise ExactError("%s is not valid JSON: %s" % (path, error)) from None
    if not isinstance(data, list) or not data:
        raise ExactError("%s must be a non-empty list of answers" % path)
    for number, record in enumerate(data, 1):
        _check_record(number, record)
    return data


# ------------------------------------------------------------------ comparing

def _gap(alternatives: list):
    """The logprob of the best alternative minus that of the second best, None when there are fewer than two."""
    ranked = sorted((logprob for _, logprob in alternatives), reverse=True)
    return ranked[0] - ranked[1] if len(ranked) >= 2 else None


def _side(tokens: list, index: int):
    """What an answer chose at `index`: its token, logprob, the gap between its top two, and the alternatives; None when it ended before."""
    if index >= len(tokens):
        return None
    token, logprob, alternatives = tokens[index]
    return {"token": token, "logprob": logprob, "gap": _gap(alternatives), "top": [list(alternative) for alternative in alternatives]}


def _difference(first: float, second: float) -> float:
    return 0.0 if first == second else abs(first - second)  # two equal infinities are no difference, not nan


def _cell(old: dict, new: dict) -> dict:
    """The comparison of two answers to one prompt (see `compare`)."""
    a, b = old["tokens"], new["tokens"]
    shared = min(len(a), len(b))
    prefix = 0
    while prefix < shared and a[prefix][0] == b[prefix][0]:
        prefix += 1
    logprobs_identical = a == b
    divergence = None
    if prefix < max(len(a), len(b)):
        divergence = {"index": prefix, "after": "".join(token for token, _, _ in a[max(0, prefix - CONTEXT_TOKENS):prefix]),
                      "old": _side(a, prefix), "new": _side(b, prefix)}
    return {"label": old["label"], "identical": logprobs_identical and old["text"] == new["text"] and old["reasoning"] == new["reasoning"],
            "logprobs_identical": logprobs_identical, "prefix": prefix, "tokens": [len(a), len(b)], "first_divergence": divergence,
            "max_gap_before": max((_difference(a[index][1], b[index][1]) for index in range(prefix)), default=0.0)}


def _why_not(old: list, new: list) -> str | None:
    """Why the two sets of answers cannot be compared, None when they can."""
    if not old and not new:
        return "neither side has an answer"
    labels = ([record["label"] for record in old], [record["label"] for record in new])
    if labels[0] != labels[1]:
        return "the labels differ: old [%s], new [%s]" % tuple(", ".join(names) for names in labels)
    for first, second in zip(old, new):
        if first["prompt_sha"] != second["prompt_sha"]:
            return "%s was asked another prompt (sha256 %s against %s): the probe's prompts changed between the arms" % (
                first["label"], first["prompt_sha"][:12], second["prompt_sha"][:12])
    return None


def compare(old: list[dict], new: list[dict]) -> dict:
    """The answers of two arms' probes (`load`) compared token by token. The result:

    `{"verdict": "identical" | "differs" | "not comparable", "prompts": [cell, ...]}` and, for "not comparable" only, `"why"` (the
    reason; `prompts` is then empty). The verdict is "identical" when every prompt is. A cell, one per probe request in the order
    asked:

    - `label`, `identical` (text, reasoning and every token, logprob and alternative equal, floats exactly),
      `logprobs_identical` (the tokens, logprobs and alternatives alone), `tokens` (`[old's, new's]` count);
    - `prefix`: how many tokens at the start are the same token on both sides; `first_divergence`: None when the tokens are all the same
      (the answers may still differ in a logprob), else `{"index", "after", "old", "new"}`: the position (`prefix`), the tokens before
      it (at most `CONTEXT_TOKENS`) joined, and for each side `{"token", "logprob", "gap", "top"}` (`gap`: the logprob of its best
      alternative minus the second's, `top`: its alternatives as `[token, logprob]`) or None for a side whose answer ended there;
    - `max_gap_before`: the largest difference of a logprob over the first `prefix` tokens, 0.0 when there is none.

    The arguments are not changed."""
    why = _why_not(old, new)
    if why:
        return {"verdict": "not comparable", "why": why, "prompts": []}
    prompts = [_cell(first, second) for first, second in zip(old, new)]
    return {"verdict": "identical" if all(cell["identical"] for cell in prompts) else "differs", "prompts": prompts}


# ------------------------------------------------------------------ saying it

def _figure(value) -> str:
    return "-" if value is None else "%.4f" % value


def describe(result: dict) -> list[str]:
    """The lines the command prints for a result of `compare`, laid out as lab/speed/compare_exact.py printed its comparison: a line per
    prompt (`== <label>: IDENTICAL` or `differs`, the common prefix and the token counts), under a difference the first divergence, what
    each side chose with its two best alternatives and their gaps, and last a line with the verdict."""
    if result["verdict"] == "not comparable":
        return ["verdict: not comparable: %s" % result["why"]]
    lines = []
    for cell in result["prompts"]:
        counts = "common prefix %d of %d / %d tokens" % (cell["prefix"], cell["tokens"][0], cell["tokens"][1])
        if cell["identical"]:
            lines.append("== %s: IDENTICAL, %s" % (cell["label"], counts))
            continue
        lines.append("== %s: differs, %s" % (cell["label"], counts))
        divergence = cell["first_divergence"]
        if divergence is None:
            if cell["logprobs_identical"]:
                lines.append("   the tokens and logprobs are the same; the text or the reasoning differs")
            else:
                lines.append("   the tokens are the same; the logprobs or the alternatives differ, the chosen tokens' logprobs by at most %s"
                             % _figure(cell["max_gap_before"]))
            continue
        lines.append("   first difference at token %d after %r" % (divergence["index"], divergence["after"]))
        for name in ("old", "new"):
            side = divergence[name]
            if side is None:
                lines.append("   %s ended" % name)
            else:
                top = " | ".join("%r %.4f" % (token, logprob) for token, logprob in side["top"])
                lines.append("   %s chose %r lp %.4f   top: %s" % (name, side["token"], side["logprob"], top))
        figures = []
        if divergence["old"] is not None and divergence["new"] is not None:
            figures.append("top-1/top-2 gap: old %s, new %s (nats)" % (_figure(divergence["old"]["gap"]), _figure(divergence["new"]["gap"])))
        if cell["prefix"]:
            figures.append("largest logprob difference before it %s" % _figure(cell["max_gap_before"]))
        if figures:
            lines.append("   " + "; ".join(figures))
    prompts = result["prompts"]
    if result["verdict"] == "identical":
        lines.append("verdict: identical (%d of %d prompts identical)" % (len(prompts), len(prompts)))
    else:
        lines.append("verdict: differs (%d of %d prompts differ)" % (sum(not cell["identical"] for cell in prompts), len(prompts)))
    return lines


# ------------------------------------------------------------------ the command

ERRORS = (ExactError, CampaignError)


def _arm_dir(campaign: Campaign, text: str) -> str:
    """The directory of the arm `<sid>/<arm>` of the campaign's series."""
    found = _ARM.fullmatch(text)
    if not found:
        raise ExactError("an arm is written <sid>/<arm> (for example s1/A1), not %r" % text)
    directory = os.path.join(campaign.dir, "series", found.group(1), "arms", found.group(2))
    if not os.path.isdir(directory):
        raise ExactError("no arm %s: %s does not exist" % (text, directory))
    return directory


def _cmd_exact(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    old, new = (load(_arm_dir(campaign, text)) for text in (args.old, args.new))
    result = compare(old, new)
    for line in describe(result):
        print(line)
    return _EXIT[result["verdict"]]


def register(subparsers) -> None:
    command = cli.add_command(
        subparsers, "exact", "compare the exactness probes of two arms token by token: exit 0 identical, 4 differs, 1 not comparable or an error",
        cli.guarded(_cmd_exact, ERRORS),
    )
    command.add_argument("slug")
    command.add_argument("old", metavar="<sid>/<arm>", help="the arm to compare against, for example s1/A1")
    command.add_argument("new", metavar="<sid>/<arm>", help="the arm that may have changed the answers")

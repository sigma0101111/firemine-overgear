"""A speed counts only when the answers are still the model's.

On 2026-12-19 an engine variant of Mistral 5 Nano (`nc-fu1`) read +24 % on prose in an exploration. It was broken: a joined launch dropped the output of the model's 8 attention blocks. Every unit
test of the new kernel passed (the kernel was right, its use was not), the arm reported no failure, and `explore` and `series` would have said `better` and `faster`. What gave it away, by hand,
was the length of the answers, all at temperature 0 on the same prompts (`completion_tokens`; the cap of `u2` is 256 and the cap of `u5` 512):

    arms that compute the model   u2: 256 for every prompt but the fifth (196 to 212) and, now and then, one that sits at the cap (225, 247, 249, 255)   u5: 512 all
    the broken variant            u2: 256 256 150 256 162 137 256 256 211 256 256                                                               u5: 257 512 512 512 57 512 30 135 512 512 512

This module is that look as a rule, with no I/O: functions over `arm.json` records, called by `series` (a compare entry) and `explore` (the explored arm against the base and its twins). It reads two
signs, and a comparison on which either fires is not judged.

**The length of the answers.** For each workload whose answers run to its cap (`cap_of`: the series, rotation and long workloads of `overgear.workloads`; the answers of `cc` and `ccn` end where the
agent's turn ends, have no cap to run into, and are of lengths that two arms that compute the model give a factor of two apart in 8 % of their answers) an answer *ended early* when it is shorter than
`answers.early_share` (0.9) of the cap (`ended_early`: the 255 and 249 tokens of a good arm are the cap, a token or two short). A prompt is one unit: an arm's answers to it are the share of them that
ended early (`early_by_prompt`; the five runs of `w2` are one fact and not five), the warm-ups' too, because the first request of an engine is an answer of the model like any other. Two arms are
compared on the units that both answered, named by the prompt's hash: a unit counts for the arm whose share is the higher. The test is a sign test (`sign_p`: exact, two-sided) of the units that count for
the new arm (`new_only`) against those that count for the old (`old_only`), over all the capped workloads of the comparison together, and fires from `answers.max_p` (0.05): six units one way and none the
other, or eight and one. Why this rule: two arms that compute the model differ by one unit at most (all 90 ordered pairs of the ten good arms of the campaign, and the 376 pairs of arms of the 145 comparisons of the 80 real series of
this machine), because the prompts whose answers end early are the same in every good arm (the fifth of `u2` ends near 200 tokens in all of them) and the borderline ones (the 247
and 225 tokens of a prompt that sits at the cap) go either way; the broken variant had six or more against each of the seven good arms it was put beside. A sign test asks no model of how often a good arm ends early, and
it is symmetric, so it does not say which of the two arms is the broken one. Answers under half the length of their pair's were measured as a second sign over `u2`, `u5` and `ccn`: it never fired
on two good arms either, and fired on five of the seven broken pairs, so it is weaker than the first on the same records and adds no case.

**The drafts.** The engine's own sign: the share of the drafts that the engine accepted (`draft_accepted` over `draft_generated` of the requests' `engine` figures, from the logs of llama.cpp and of the Strata
engines that print a request line, and from the server of strata-nemochonk, whose log has none: `arms.request_drafts`) moved by more than `answers.accept_shift` (0.2) between two arms that were asked for the same things:
the `options`, `config_patch`, `env_set` and `engine_env` of the arm's record, the flags of its command line (`argv`) and of its engine's (`engine_argv`) with their values but not the port, the arm's own configuration file
and the paths, and the drafter that each workload's requests named, all equal (`asked`), so that only the engine's build differs. A change that touches the drafts is no sign, and neither is a share of fewer than
`answers.accept_min_drafts` (200) drafts. In the 80 real series a build that was only a build (94 pairs of arms) never moved it by more than 0.03; what moved it more was a different `spec` (up to 0.26), a different confidence of
the drafter (0.04 to 0.13, `--spec-draft-p-min` of llama.cpp too) and one environment switch of llama.cpp's Vulkan kernels (0.13).
It is the weaker sign: the variant of strata-nemochonk whose attention was lost accepted 0.70 of its drafts over `u2` and `u5` where eight good arms accepted 0.62 to 0.64 (from the engine's step timers), a move that
stays under the limit, and only the lengths told it.

**What is compared.** `check` pairs every arm of the old side with every arm of the new side (one pair for an exploration with no twin, four for an A-B-B-A): a comparison with one broken arm among four is as
unsound as one with four, and a pair is a test between two arms, so a side with more arms than the other cannot lean it. It leaves out an arm that failed (its requests may be partial, and its cell is `not
evaluated` already), an arm of another sampling than the other's (sampled and greedy answers are not of one question: the sampled variant of the broken arm has 6 units against 1 beside the pinned engine, which is no
sign) and two arms that answered no prompt in common (another prompt set), and says which it left out. `says` is the sentence of the pair that fires with the least p, which `series` puts in every cell of the
entry as `not evaluated (...)` and `explore` as `unclear`; the record keeps every pair that was compared, so that it shows what was looked at when nothing fired.

**A model that repeats itself without end** is told in one arm, with no other to compare. An engine that loads a model wrongly may write to the cap of every answer with nothing in it:
Ling-3.2-air, loaded with a wrong position encoding, said the same words for ever in long contexts, and such an answer has the best length and a fine speed. So an arm looks at the text of each answer
when its stream has ended (`repeat_of`: the thinking and the answer together; the record keeps the two numbers and never the text), and after the last request `endless` says whether the model turns
in a circle. The text is cut into pieces (a word of 16 characters at most, or a sign), and the share of an answer is that of its runs of `REPEAT_RUN` pieces that already stood earlier in it
(`repeated_share`). An answer that says one sentence for ever has 0.9 and more, one that only says everything twice (a draft in the thinking, then the answer) stays under the half however long it
is, and a program with many equal lines is far from it, because a run is longer than most lines. The arm fails (`run_arm`) when the share is `REPEAT_SHARE` or more in half of the different prompts
that had a long answer, and in two at least: a good small model that loops once is not refused for it. It fails too for one workload by itself, when that has `REPEAT_LEAST` long answers or more and
`REPEAT_OF_ONE` of them turn: a model can be healthy on short prompts and turn in the long contexts of the coding sessions alone, and ten circles of `cc` beside the 22 good answers of `u2` and `u5`
are 10 of 32. Long is one measure for the answers that turn and for those that do not (`_long`), or the good ones would leave a count that the others stay in. What the numbers were measured on, and
what the rule does not see, is in RULES.md.

**A mark that the reader should not see.** A model ends its turn with a token of its own (`<|END_OF_TURN_TOKEN|>`, `<|im_end|>`), which the engine takes away. The first engine that overgear wrote for a real
model left it at the end of every answer (2026-12-29: llama.cpp's reader of that chat template expected the opening mark a second time, found none and gave the text back as it was), and no number was wrong.
So the look at the text says too which mark stands at its end (`mark_of`), the record keeps it, and `overgear.clues` makes a clue of an arm in which two answers or more end with one (`answer-mark`).
The speed is good, so the arm does not fail.
"""

from __future__ import annotations

import json
import math
import re

from overgear import workloads as catalog

# The kinds of workload whose answers run to the cap in an arm that computes the model: one prompt asked again (series), a rotation of prompts and one long prompt. A MESSAGES workload ends where the
# agent's turn ends, and the answers of a probe are `exact`'s.
CAPPED = (catalog.SERIES, catalog.ROTATION, catalog.LONG)
# What an arm's record keeps of what it was asked for besides its engine's build (`arm.json` has no `extra_argv`: its words are in `argv`): a change in any of them may change the drafts. The words of a command
# line that are no choice of the arm are left out of `argv` and `engine_argv` (`asked`): its port, its own configuration file and its alias, and any value that is a path.
INPUTS = ("options", "config_patch", "env_set", "engine_env")
COMMAND_LINES = ("argv", "engine_argv")
PER_ARM_FLAGS = ("--port", "--config", "--alias")
CLOSING_NEW = "the engine may no longer compute the model; run its numerics before any speed counts"
CLOSING_OLD = "one of the two engines may no longer compute the model; run its numerics before any speed counts"

# How an answer that turns in a circle is told: the pieces of a run, how many pieces, or tokens, an answer has to have to say anything (`_long`), and the share of its runs, and of the long answers of an
# arm, from which the model repeats itself without end. Of one workload by itself it is `REPEAT_OF_ONE` of its long answers, when it has `REPEAT_LEAST` or more.
REPEAT_RUN, REPEAT_PIECES, REPEAT_SHARE = 16, 200, 0.5
REPEAT_OF_ONE, REPEAT_LEAST = 0.75, 4
PIECE_CHARS = 16
_PIECE = re.compile(r"\w{1,%d}|[^\w\s]" % PIECE_CHARS)
# A mark at the end of a text: a name between `<|` and `|>` (also with DeepSeek's wide bars), and the names without bars that chat templates give to the end of a turn or of a text.
_MARK = re.compile(r"(<[|\uff5c][\w\u2581 .:/-]{1,40}[|\uff5c]>|<(?:/s|eos|eot|end_of_turn|end_of_text|endoftext|turn\|)>|\[/INST\])\s*\Z")
LETTER_TOKENS = REPEAT_RUN * PIECE_CHARS  # one letter without end, a token each, is a single run in so many tokens, which repeats nothing: only an answer with a cap above it shows that circle
ENDLESS = "the model repeats itself without end"  # what the `failed` of such an arm begins with


def cap_of(workload: str) -> int | None:
    """The cap (`max_tokens`) of a workload whose answers run to it, None for any other (`CAPPED`) and for a name that the catalog does not know."""
    spec = catalog.WORKLOADS.get(workload)
    return spec.max_tokens if spec is not None and spec.kind in CAPPED else None


def ended_early(tokens: int, cap: int, share: float) -> bool:
    """Whether an answer of `tokens` is shorter than `share` of its `cap`."""
    return tokens < share * cap


def sign_p(more: int, fewer: int) -> float:
    """The exact two-sided p of a sign test of `more` units that went one way and `fewer` that went the other, under the same chance for either way (1.0 for none). It has no direction."""
    total = more + fewer
    if not total:
        return 1.0
    return min(1.0, 2 * sum(math.comb(total, count) for count in range(min(more, fewer) + 1)) / 2 ** total)


def counted(arm: dict, workloads: list[str]) -> bool:
    """Whether the arm has a request of one of `workloads` with a count of `completion_tokens`."""
    return any(record.get("workload") in workloads and isinstance(record.get("completion_tokens"), int) and not isinstance(record.get("completion_tokens"), bool)
               for record in arm.get("requests") or [])


def early_by_prompt(arm: dict, workload: str, share: float) -> dict:
    """`{prompt hash: the share of the arm's answers to that prompt in `workload` that ended early}`, from the requests that have a count of `completion_tokens`, timed or not."""
    cap = cap_of(workload)
    flags: dict = {}
    for record in arm.get("requests") or []:
        tokens = record.get("completion_tokens")
        if record.get("workload") == workload and record.get("prompt_sha") and isinstance(tokens, int) and not isinstance(tokens, bool):
            flags.setdefault(record["prompt_sha"], []).append(ended_early(tokens, cap, share))
    return {sha: sum(found) / len(found) for sha, found in flags.items()}


def _drafts(arm: dict, workloads: list[str]) -> dict:
    """`{(workload, prompt hash, how many requests of it came before): (drafts accepted, drafts generated)}` of the arm's requests that the log gave both counts of."""
    found, seen = {}, {}
    for record in arm.get("requests") or []:
        if record.get("workload") not in workloads or not record.get("prompt_sha"):
            continue
        prompt = (record["workload"], record["prompt_sha"])
        key = (*prompt, seen.get(prompt, 0))
        seen[prompt] = key[2] + 1
        engine = record.get("engine") or {}
        counts = (engine.get("draft_accepted"), engine.get("draft_generated"))
        if all(isinstance(count, int) and not isinstance(count, bool) for count in counts):
            found[key] = counts
    return found


def acceptance(old: dict, new: dict, workloads: list[str], limits: dict) -> dict | None:
    """`{"old": share, "new": share, "drafts": the fewer drafts of the two}`: the share of drafts accepted by each arm over the requests that both have the counts of, when the arms were asked for the same
    things (`asked`) and each has `answers.accept_min_drafts` drafts or more. None otherwise: the arms differ in what the drafts depend on, or too few drafts were counted (or none: an arm of strata-nemochonk with `--lookup`, or one from before its counts were kept)."""
    if asked(old) != asked(new):
        return None
    counted_old, counted_new = _drafts(old, workloads), _drafts(new, workloads)
    common = counted_old.keys() & counted_new.keys()
    generated = [sum(counted[key][1] for key in common) for counted in (counted_old, counted_new)]
    if not common or min(generated) < max(limits["accept_min_drafts"], 1):
        return None
    return {"old": round(sum(counted_old[key][0] for key in common) / generated[0], 4), "new": round(sum(counted_new[key][0] for key in common) / generated[1], 4), "drafts": min(generated)}


def flags_of(argv) -> list:
    """The flags of a command line with their values, `[(flag, value)]`, without the words that no arm chose (`PER_ARM_FLAGS`) and with a value that is a path as None: two arms of one configuration have the same."""
    words = [str(word) for word in argv or []]
    found = []
    for number, word in enumerate(words):
        if word.startswith("-") and word not in PER_ARM_FLAGS:
            value = words[number + 1] if number + 1 < len(words) and not words[number + 1].startswith("-") else None
            found.append((word, None if value is not None and value.startswith("/") else value))
    return found


def asked(arm: dict) -> tuple:
    """What the arm's record says it was asked for (`INPUTS`, the flags of `COMMAND_LINES`, and the drafter that each workload's requests named), in a form that is equal for two arms asked the same."""
    named = sorted({(str(record.get("workload")), str(record.get("draft"))) for record in arm.get("requests") or []})
    return tuple(json.dumps(arm.get(field), sort_keys=True) for field in INPUTS) + tuple(json.dumps(flags_of(arm.get(field))) for field in COMMAND_LINES) + (json.dumps(named),)


def _shift(seen: dict | None) -> float:
    return abs(seen["new"] - seen["old"]) if seen else 0.0


def compare(old: dict, new: dict, workloads: list[str], limits: dict, old_name: str | None = None, new_name: str | None = None) -> dict:
    """The two signs for two arms (`arm.json` records; `old_name` and `new_name` are what the sentence calls them, by default their `name`), over the capped workloads among `workloads`:
    `{"old", "new", "units", "new_only", "old_only", "p", "workloads", "acceptance", "fires", "says"}`. `units` are the prompts that both arms answered, `new_only` those whose answers ended early more often in
    the new arm, `old_only` the other way round, `p` the sign test of the two (`sign_p`), `workloads` `{workload: [units, new_only, old_only]}` of those that had a unit, and `acceptance` is `acceptance` (None for
    no share). `fires` when `p` is at most `limits["max_p"]` or the share of drafts moved by more than `limits["accept_shift"]`, and `says` is then the sentence, else None. Whether the arms are of one sampling
    is not looked at here (`check` does)."""
    old_name, new_name = old_name or old.get("name"), new_name or new.get("name")
    units = new_only = old_only = 0
    per = {}
    for workload in workloads:
        if cap_of(workload) is None:
            continue
        early_old, early_new = early_by_prompt(old, workload, limits["early_share"]), early_by_prompt(new, workload, limits["early_share"])
        common = early_old.keys() & early_new.keys()
        if common:
            per[workload] = [len(common), sum(early_new[sha] > early_old[sha] for sha in common), sum(early_new[sha] < early_old[sha] for sha in common)]
            units, new_only, old_only = units + per[workload][0], new_only + per[workload][1], old_only + per[workload][2]
    p = sign_p(new_only, old_only)
    seen = acceptance(old, new, workloads, limits)
    early_fires, drafts_fire = bool(units) and p <= limits["max_p"], _shift(seen) > limits["accept_shift"]
    evidence = []
    if early_fires:
        more, less = (new_name, old_name) if new_only > old_only else (old_name, new_name)
        evidence.append("%d of %d answers ended before the token limit more often in %s than in %s (%d more often in %s; sign test p %.3f)"
                        % (max(new_only, old_only), units, more, less, min(new_only, old_only), less, p))
    if drafts_fire:
        evidence.append("the share of drafts accepted moved from %.2f in %s to %.2f in %s with the same options and environment" % (seen["old"], old_name, seen["new"], new_name))
    return {"old": old_name, "new": new_name, "units": units, "new_only": new_only, "old_only": old_only, "p": p, "workloads": per, "acceptance": seen, "fires": bool(evidence),
            "says": "%s: %s" % ("; ".join(evidence), CLOSING_OLD if early_fires and old_only > new_only else CLOSING_NEW) if evidence else None}


def _differ_in_sampling(old: dict, new: dict, old_name: str, new_name: str) -> str | None:
    """The sentence that says the arms are not of one question, None when both ran greedy or both sampled."""
    if bool(old.get("sampled")) == bool(new.get("sampled")):
        return None
    return "%s ran %s and %s %s: their answers are not of one question" % (old_name, "sampled" if old.get("sampled") else "greedy", new_name, "sampled" if new.get("sampled") else "greedy")


def check(old: dict, new: dict, workloads: list[str], limits: dict) -> dict:
    """The answers of a comparison: `old` and `new` are `{arm name: arm.json record}` of its two sides, `workloads` what it ran, `limits` the `answers` rules of the series (`overgear.rules`). Every arm
    of one side is compared with every arm of the other (`compare`), except an arm that failed (left out without a word), a pair of arms of another sampling and a pair that answered no prompt of the
    capped workloads in common (an arm with no count of tokens has none to compare, and is left out without a word). Returns `{"says", "pairs", "not_compared"}`: `pairs` are the `compare` of each pair that was compared, `not_compared` the sentences that say which were not (none for an
    entry that has no capped workload, which has nothing to compare), and `says` the sentence of the pair that fires with the least p (the largest move of the drafts, for the pairs that only
    that fires), with how many more pairs fire too, or None when none does."""
    capped = [workload for workload in workloads if cap_of(workload) is not None]
    pairs, not_compared = [], []
    for old_name, old_arm in old.items():
        for new_name, new_arm in new.items():
            if old_arm.get("failed") or new_arm.get("failed"):
                continue
            why = _differ_in_sampling(old_arm, new_arm, old_name, new_name)
            found = None if why else compare(old_arm, new_arm, workloads, limits, old_name, new_name)
            if found and (found["units"] or found["acceptance"]):
                pairs.append(found)
            elif why and capped:
                not_compared.append(why)
            elif capped and counted(old_arm, capped) and counted(new_arm, capped):  # an arm with no count of tokens (a server that sent no usage, an old record) has no answers to say anything of
                not_compared.append("%s and %s answered no prompt of %s in common" % (old_name, new_name, ", ".join(capped)))
    firing = sorted((pair for pair in pairs if pair["fires"]), key=lambda pair: (pair["p"], -_shift(pair["acceptance"])))
    says = firing[0]["says"] if firing else None
    if len(firing) > 1:
        says += " (%d more pair%s of arms say%s the same)" % (len(firing) - 1, "" if len(firing) == 2 else "s", "s" if len(firing) == 2 else "")
    return {"says": says, "pairs": pairs, "not_compared": not_compared}


def repeated_share(text: str) -> float:
    """The share of the runs of `REPEAT_RUN` pieces in a row, one from each piece of `text`, that already stood earlier in it. 0.0 for a text of fewer than 17 pieces, which has one run or none."""
    pieces = _PIECE.findall(text)
    runs = [tuple(pieces[at:at + REPEAT_RUN]) for at in range(len(pieces) - REPEAT_RUN + 1)]
    return (len(runs) - len(set(runs))) / len(runs) if len(runs) > 1 else 0.0


def repeat_of(text: str) -> dict:
    """What the record of a request keeps of the text of its answer: `{"pieces": how many it has, "share": repeated_share}`, two numbers and no word."""
    return {"pieces": len(_PIECE.findall(text)), "share": round(repeated_share(text), 4)}


def mark_of(text: str) -> str | None:
    """The mark of a chat template that stands at the end of an answer (`<|im_end|>`, `<end_of_turn>`, `</s>`, `[/INST]`), which the engine should have taken away; None for an answer that ends with its words. It is
    the name of a token and no word of the answer."""
    found = _MARK.search(text)
    return found and found.group(1)


def _long(record: dict) -> bool:
    """Whether the answer of a request is long enough to say whether the model turns in a circle: `REPEAT_PIECES` pieces or more, or as many tokens, for an answer that turns and for one that does not alike.
    With one measure for each, 256 tokens of good Italian (178 pieces, by one model's tokenizer) would not count and a circle of as many tokens would, so that the few answers that turn would be half of what
    is left. So the call of a tool counts too, as a good answer: its text is a sentence, and its tokens are of arguments that nobody looks at."""
    return record["repeat"]["pieces"] >= REPEAT_PIECES or record["completion_tokens"] >= REPEAT_PIECES


def _turning(requests: list[dict]) -> tuple[list, int]:
    """(the records whose long answer turns in a circle, how many have a long answer), over the first answer to each different prompt of `requests`."""
    first: dict = {}
    for record in requests:
        first.setdefault(record["prompt_sha"], record)
    long = [record for record in first.values() if _long(record)]
    return [record for record in long if record["repeat"]["share"] >= REPEAT_SHARE], len(long)


def endless(requests: list[dict]) -> str | None:
    """Why the arm of these requests (the records of `arm.json`, each with its `repeat`) is no measurement, None when it may be one. Of the different prompts that had a long answer (`_long`), the first
    answer of each, half or more and two at least turn in a circle (a share of `REPEAT_SHARE` or more); or, where all the prompts together do not say so, one workload by itself has `REPEAT_LEAST` long
    answers or more and `REPEAT_OF_ONE` of them or more turn: the coding sessions of a model that computes only a short context, beside prompts that are short. A record that does not say its workload is
    judged with all the others only. The sentence begins with `ENDLESS` and has the figures of what turns: of all the prompts, with the workloads of those that do, or of that one workload."""
    says = ENDLESS + ": %s, so its speed is no speed"
    turning, long = _turning(requests)
    if len(turning) >= max(2, REPEAT_SHARE * long):
        named = ", ".join(filter(None, dict.fromkeys(record.get("workload") for record in turning)))
        return says % ("%d of %d long answers turn in a circle%s" % (len(turning), long, " (%s)" % named if named else ""))
    for workload in filter(None, dict.fromkeys(record.get("workload") for record in requests)):
        turning, long = _turning([record for record in requests if record.get("workload") == workload])
        if long >= REPEAT_LEAST and len(turning) >= REPEAT_OF_ONE * long:
            return says % ("%d of %d long answers of %s turn in a circle" % (len(turning), long, workload))
    return None

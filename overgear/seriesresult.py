"""The result of a series (`overgear.series`): each cell of its comparisons judged by the frozen rules, `RESULT.json` and `RESULT.md`. Nothing here runs an engine.

A verdict is made from the requests of each arm that the machine did not spoil: an arm that was `disturbed` (the series' own wait for a quiet machine ran out, or the sample
that `arms.run_arm` took just before the start was not quiet, or, while it ran, another process held the card, other programs used more CPU than `verdict.max_others_cores` or the launcher dropped the
reservation: `disturbed_arms`) has no verdict, unless its second run was not disturbed; a request that the graphics driver paused is left
out of the median of its arm (`_cell`), and an arm that is left with too few requests, or two arms of a comparison that ran on different machines (the VRAM in use before the
start, `arm.json` `machine_state`), have none either: the cell says `not evaluated (...)` with the counts, and `requests` of the cell has them in numbers."""

from __future__ import annotations

import json
import math
import os
from datetime import datetime

from overgear import answers, arms, fsio, gate, rules, stats, workloads
from overgear.fsio import read_json as _read

# What is not known of an arm that a resume takes over (`series._adopt`).
NOT_ASKED = "whether the launcher still held the GPU reservation when it ended was never asked"


def _disturbed_sample(why: str, earlier: dict | None) -> dict:
    """The sample that says why an arm is disturbed by something that happened while it ran (the launcher no longer held its GPU reservation, another program was on the card or on the CPU): `ok` false and
    `why`, which `_cell` reads as it reads the sample of a machine that was not quiet. An arm that was disturbed already keeps its sample, with this reason added."""
    sample = dict(earlier or {})
    sample["ok"] = False
    sample["why"] = [*(sample.get("why") or []), why]
    return sample


def repeated_note(kept: dict) -> str:
    """The sentence of an arm that was run again (`series.kept_run`), after its name."""
    return "run again, because its first run was disturbed%s; that run is kept in %s, and no figure here is of it" % (_why_disturbed(kept), kept["kept"])


def _timed(arm: dict, workload: str) -> list:
    """The timed requests of the workload, in the order they were sent."""
    return [record for record in arm["requests"] if record["workload"] == workload and record["timed"]]


# The eviction time of a request from which it is called paused, by the kernel's counter of one node. A Strata engine prints its pause line from 100 ms too, of the sum of the two nodes that it
# holds (`gate.kfd_evicted_ms`): from 50 ms of real pause.
PAUSE_MS = 100

READ_PAUSE_SHARE = 0.01  # of a cold read's own seconds: below it an eviction is no pause of the read, whatever its length
READ_LENGTH_GAP = 0.02  # how far apart the tokens that the arms read of one prompt may be, of the longest: tokens a second rise with the length of a read


def paused(record: dict, read: bool = False) -> bool:
    """Whether the graphics driver paused the GPU during this request. Two figures say so, and either is enough: the engine printed a pause line for it (`logs`, only for a
    pause of 100 ms or more), which `arm.json` keeps in the request's `engine.kfd_pauses`; or the kernel's own counter of the time it kept the engine's queues evicted from a
    GPU grew by `PAUSE_MS` or more during it (`kfd_evicted_ms` of the request, which an arm reads around every request of a ROCm engine: llama.cpp's HIP engine and
    strata-nemochonk print no pause line, and the baseline of Mistral 5 Nano had evictions of 0.6 to 4.1 s in 7 of the 27 requests of its llama-next-hip arm that nothing left
    out). A request with neither figure (a Vulkan engine's) is not called paused: nobody measured.

    With `read` the question is about its cold read, which lasts two minutes and not two seconds: it is paused from `READ_PAUSE_SHARE` of its own time (and from `PAUSE_MS` at least). With
    the limit of a decode, an eviction of 128 ms threw away a read of 132 s (0.1 % of it, against a verdict of 3 %), and 4 of the first 12 real cold reads of `w4` on strata-nemochonk
    had one of 128 to 320 ms: with one read an arm, four A-B-B-A in five would have had no word. The limit is in real milliseconds, so a read is held to the kernel's counter, the larger of
    its two nodes, and only without one to half of what the engine printed, which is the sum of the two."""
    limit = max(PAUSE_MS, 1000 * READ_PAUSE_SHARE * record["read"]["seconds"]) if read and record.get("read") else PAUSE_MS
    lines = (record.get("engine") or {}).get("kfd_pauses") or {}
    evicted = record.get("kfd_evicted_ms")
    if lines.get("count") and not read:
        return True
    if lines.get("count") and not evicted:
        return lines.get("total_ms", 2 * limit) / 2 >= limit
    return max((evicted or {}).values(), default=0) >= limit


def _same_length(records: list) -> bool:
    """Whether the cold reads of one prompt in every arm are of one length (`READ_LENGTH_GAP`). An arm that kept less of the conversation in its cache reads more of the prompt, at more
    tokens a second, and waits longer: its speed would be "faster" and its user would wait more."""
    tokens = [record["read"]["tokens"] for record in records]
    return max(tokens) - min(tokens) <= READ_LENGTH_GAP * max(tokens)


def _prompt_keys(records: list) -> list:
    """For each request, what names it in every arm of the same plan: its prompt's hash and how many requests of that prompt came before it in the workload."""
    seen: dict = {}
    keys = []
    for record in records:
        keys.append((record["prompt_sha"], seen.get(record["prompt_sha"], 0)))
        seen[record["prompt_sha"]] = seen.get(record["prompt_sha"], 0) + 1
    return keys


def read_values(arm: dict, workload: str) -> list:
    """The cold reads of the arm's timed requests of `workload`, `[(tok_s, the request's record)]` in the order the requests were sent: the client's figure of the request (`read` of
    `arm.json`, `arms.read_of`), for the requests that read `arms.COLD_READ_TOKENS` tokens or more. A request with no read (a hit of the prompt cache, a repeat whose reuse the server did not
    say, a server that sent no usage) is not one, and neither is a warm-up, which no median holds. The engine's own figure is not read here: it judges nothing."""
    return [(record["read"]["tok_s"], record) for record in _timed(arm, workload) if record.get("read")]


def _speed_of(record: dict, read: bool) -> float | None:
    """The speed a cell judges a request on: its decode speed, or for a read cell its cold read's, in tok/s; None when it has none."""
    return (record.get("read") or {}).get("tok_s") if read else record["decode_tok_s"]


def left(entry: dict, workload: str, results: dict, read: bool = False) -> dict:
    """The requests that the arms of the compare entry are judged on, and the counts that say what was left out: `{"keys": [...], "arms": {arm: {"values": [tok/s],
    "records": [the request records], "counts": {...}}}}`.

    Every arm is judged on the same requests, those that all of them have a figure for and that the graphics driver paused in none of them (`paused`): two medians of different
    prompts differ by the prompts (the speeds of the ten prompts of `u2` run from 76 to 104 tok/s), and a median of the requests that one arm kept and another lost is not
    a comparison of the arms. A request is named by its prompt and by how many requests of that prompt came before it in the workload (`_prompt_keys`), so the runs of
    one prompt (`w4`'s cold read and the two that reuse it) are paired run by run. A pause slows a request by up to its length, a median of 13 % and a worst of 78 % on
    this machine, and the pauses come in storms: one old arm with half its requests paused decided a whole screen. The speed of a request is its `decode_tok_s`; with `read` it is
    the speed of its cold read (`read_values`), and the requests of an arm are its cold reads alone: a hit of the prompt cache is no request of this cell, so that the share of requests
    that must be left (`counts["timed"]`) is of the reads and not of the runs that reused them.
    A prompt that the arms read to different lengths (`_same_length`) is judged in none of them: `other_length` of the result is how many such prompts there were (0 for a decode cell).
    `counts` of an arm: `timed` (the requests it sent), `without_figure` (no engine figure: the engine gives none when the thinking was cut), `paused` (of the others), `not_in_every_arm`
    (requests that were fine in this arm and are left out because another arm has none that is) and `judged` (the requests all the arms are judged on, the same number for each)."""
    names = entry["old"] + entry["new"]
    named = {}
    for name in names:
        timed = _timed(results[name], workload)
        keyed = dict(zip(_prompt_keys(timed), timed))
        named[name] = {key: record for key, record in keyed.items() if record.get("read")} if read else keyed
    fine = {name: {key for key, record in named[name].items() if _speed_of(record, read) is not None and not paused(record, read)} for name in names}
    common = set.intersection(*fine.values())
    uneven = {key for key in common if not _same_length([named[name][key] for name in names])} if read else set()
    common -= uneven
    keys = [key for key in named[names[0]] if key in common]  # the order the requests were sent in
    found = {}
    for name in names:
        records = list(named[name].values())
        figured = [record for record in records if _speed_of(record, read) is not None]
        found[name] = {"values": [_speed_of(named[name][key], read) for key in keys], "records": [named[name][key] for key in keys],
                       "counts": {"timed": len(records), "without_figure": len(records) - len(figured), "paused": sum(paused(record, read) for record in figured),
                                  "not_in_every_arm": len(fine[name]) - len(keys), "judged": len(keys)}}
    return {"keys": keys, "arms": found, "other_length": len(uneven)}


def decoded_tokens(record: dict) -> int | None:
    """How many tokens a request's `decode_tok_s` is the speed of: for a figure that is the engine's own (`decode_source` "engine": its tokens over its decode time, the first
    token included) the tokens the engine generated, `eval_tokens` of its log line, or `completion_tokens` less `wrapup_tokens` when the line has no count, because the sentence that
    closed a thought at the server's budget is in the stream's count and was read, not generated (`arms._engine_decode`: the speed is `eval_tokens` over the time they took, so
    counting the sentence added to the time about 18 tokens' worth that was never spent); one fewer than `completion_tokens` for the stream's (the first token marks the start of
    the span, `arms._stream`). None when the record does not say."""
    tokens = record.get("completion_tokens")
    if not isinstance(tokens, int) or isinstance(tokens, bool):
        return None
    if record.get("decode_source") != "engine":
        return tokens - 1
    engine = record.get("engine") or {}
    generated, wrapup = engine.get("eval_tokens"), engine.get("wrapup_tokens", 0)
    if isinstance(generated, int) and not isinstance(generated, bool):
        return generated
    return tokens - wrapup if isinstance(wrapup, int) and not isinstance(wrapup, bool) else tokens


def decode_time(entry: dict, left: dict) -> dict | None:
    """The token-weighted decode speed of each side of the compare entry over the requests that were judged (`left`): `{"old": {"tokens", "seconds", "tok_s"}, "new": {...},
    "rel": the new side's tok/s over the old side's, minus 1}`, or None when a side has no request with a speed.

    The verdict compares the medians of the speeds of single requests, which weighs a request of 60 tokens as much as one of 700; the time the brain waits is the sum over
    its requests, and a drafter gains more on the short ones. So this is the other reading of the same requests: the tokens of every judged request of the side over the sum of
    their decode times (a request's time is its tokens over its speed), the arms of a side pooled. It is a figure beside the verdict word and judges nothing: one request that the
    machine stalled moves it more than it moves a median."""
    sides = {}
    for side in ("old", "new"):
        tokens, seconds = 0, 0.0
        for name in entry[side]:
            for record in left["arms"][name]["records"]:
                count = decoded_tokens(record)
                if count and count > 0 and record["decode_tok_s"]:
                    tokens += count
                    seconds += count / record["decode_tok_s"]
        if not tokens:
            return None
        sides[side] = {"tokens": tokens, "seconds": round(seconds, 3), "tok_s": round(tokens / seconds, 3)}
    return {**sides, "rel": sides["new"]["tok_s"] / sides["old"]["tok_s"] - 1}


def verify_windows_per_s(record: dict) -> float | None:
    """The verify windows a second of one request that was decoded with drafts: its decode speed times (tokens - tokens that a draft gave) over tokens, which is the speed of the engine's windows
    whatever the drafts accepted (a window yields one token and the drafts it accepted). None for a request that has not the engine's figures for one request (`logs`: the keys
    `eval_tok_s`, `eval_tokens` and `draft_accepted`, and `requests` 1)."""
    engine = record.get("engine") or {}
    speed, tokens, accepted = engine.get("eval_tok_s"), engine.get("eval_tokens"), engine.get("draft_accepted")
    if engine.get("requests") != 1 or not all(isinstance(number, (int, float)) and not isinstance(number, bool) for number in (speed, tokens, accepted)) or tokens <= 0:
        return None
    return speed * (tokens - accepted) / tokens


def windows_per_s(entry: dict, left: dict, results: dict, frozen: dict) -> dict | None:
    """The verify windows a second of the compare entry's arms over the requests that were judged, `{"old": described, "new": described, "word", "rel", "drafted", ...}` (the keys of
    `stats.verdict` and `stats.describe` of the arms' values; `drafted` is the share of the tokens of each side that a draft gave), or None when a judged request lacks the engine's
    figures (an engine whose drafts nothing counts) or a side took no draft (an engine that ran without a drafter).

    The speed in tokens a second carries the acceptance of the drafts, and the acceptance is of the text that was written. A Strata engine draws its drafts anew at each run (two arms
    of one configuration have the same draft counts in 12 of 270 `u2` requests). llama.cpp repeats its counts, but two configurations that add in another order (another prompt step,
    another kernel) write another text: `w4` of a model with DFlash2 read 3.3 % slower with a larger prompt step, which no decode step uses, for 55.0 % of the drafts accepted against
    57.3 %. Windows a second leaves the acceptance out: a change that cannot touch drafting (a kernel, a placement, a prompt step, an environment variable that no drafter reads) is
    read on it with the gap between two arms of one configuration a third smaller (`u5` median 1.92 to 1.27 %). A change that touches the drafter is read on the decode speed, which is
    what the user gets. The word beside this figure is `stats.verdict` of the same arms; the decode speed's word stays the verdict."""
    names = entry["old"] + entry["new"]
    rates = {name: [verify_windows_per_s(record) for record in left["arms"][name]["records"]] for name in names}
    if not rates or any(not values or None in values for values in rates.values()):
        return None
    drafted = {}
    for side in ("old", "new"):
        engines = [record["engine"] for name in entry[side] for record in left["arms"][name]["records"]]
        drafted[side] = sum(engine["draft_accepted"] for engine in engines) / sum(engine["eval_tokens"] for engine in engines)
    if not all(drafted.values()):  # a window of a side without drafts is one token: another thing than the other side's
        return None
    verdict = stats.verdict([rates[name] for name in entry["old"]], [rates[name] for name in entry["new"]], min_rel=frozen["verdict"]["min_rel"])
    return {**verdict, "drafted": drafted, **{side: {name: stats.describe(rates[name]) for name in entry[side]} for side in ("old", "new")}}


# How large the steps are that read a prompt, as a start of llama.cpp records it: the micro-batch and the larger steps while few cells are in use (`LLAMA_UBATCH_SHORT`). A step that
# decodes is one token and its drafts, whatever these say.
PROMPT_STEP_FLAGS, PROMPT_STEP_VARIABLES = ("-ub", "--ubatch-size"), ("LLAMA_UBATCH_SHORT",)


def _start_but_the_prompt_steps(arm: dict) -> tuple:
    """What the arm of an `arm.json` started, without how large the steps are that read a prompt and without the port, which each start has of its own."""
    argv, kept = list(arm.get("argv") or []), []
    while argv:
        word = argv.pop(0)
        if word in PROMPT_STEP_FLAGS or word == "--port":
            argv[:1] = []
        else:
            kept.append(word)
    return (arm.get("engine"), arm.get("binary_sha256"), arm.get("server_sha256"), kept, {name: value for name, value in (arm.get("env_set") or {}).items() if name not in PROMPT_STEP_VARIABLES},
            arm.get("config_patch"), arm.get("variant"), arm.get("sampled"))


def prompt_steps_alone(entry: dict, results: dict) -> bool:
    """Whether the old and the new arms of the entry are one start of llama.cpp but for how large the steps are that read a prompt. No decode step is another one then: what the tokens a second of the two
    sides differ by is the text, which another grouping of the prompt's tokens rounds to and whose drafts are accepted more or less, and what the engine does is in the windows a second (`windows_per_s`)."""
    found = [results[name] for name in entry["old"] + entry["new"]]
    if not all(arm.get("argv") and str(arm.get("engine")).startswith("llama-") for arm in found):
        return False
    first = _start_but_the_prompt_steps(found[0])
    return all(_start_but_the_prompt_steps(arm) == first for arm in found[1:])


def _regime(entry: dict, results: dict, frozen: dict) -> list:
    """Why the arms of the entry did not run on the same machine, as sentences (empty when they did): the VRAM in use before the start differs by more than
    `verdict.max_vram_before_gap_mib` between two arms (the desktop was on the card in one and not in the other: another amount of memory for the engine and GPU time that is
    not its own), or a figure of `arm.json` `machine_state` (`gate.machine_state`: the card's power profile, cap and highest clock, the link to its slot, the CPU's governor and highest
    clock, the scheduler, the kernel) is not the same in every arm that recorded it. A fresh boot is not a difference (`gate.MACHINE_STATE_NOT_COMPARED`). So is a file that a Strata engine's launch
    handed it (the pack, the trunk, the MTP layer: `arm.json` `engine_files`) that has another size, another time of change or another number of files in one arm than in another:
    it was made again between them, under the same command line. And so are the brain's requests of a series that was taken up after the words of the effort changed, asked with one word in
    an arm and with another in the next (`arms.effort_sent`): the arms did not do the same work."""
    names = entry["old"] + entry["new"]
    problems = []
    before = {name: results[name]["vram_before"] for name in names if results[name]["vram_before"] is not None}
    limit = frozen["verdict"]["max_vram_before_gap_mib"] * gate.MIB
    if before and max(before.values()) - min(before.values()) > limit:
        low, high = min(before, key=before.get), max(before, key=before.get)
        problems.append("machine regime differs: %s had %.0f MiB of VRAM in use before its start and %s %.0f MiB, more than %g MiB apart"
                        % (low, before[low] / gate.MIB, high, before[high] / gate.MIB, frozen["verdict"]["max_vram_before_gap_mib"]))
    made: dict = {}  # path -> {arm: (size, mtime_ns, files)} of the files that a Strata engine's launch handed it (`arm.json` `engine_files`)
    for name in names:
        for item in results[name].get("engine_files") or []:  # `.get`: an arm of llama.cpp, or one that ran before the files were recorded, has none
            if item.get("size") is not None:
                made.setdefault(item["path"], {})[name] = (item["size"], item["mtime_ns"], item["files"])
    for path, by_arm in sorted(made.items()):
        if len(set(by_arm.values())) > 1:
            problems.append("machine regime differs: %s is not the same in every arm, it was made again between them (%s)"
                            % (path, ", ".join("%s: %d bytes in %d files, %s" % (arm, found[0], found[2], datetime.fromtimestamp(found[1] / 1e9).astimezone().isoformat(timespec="seconds"))
                                               for arm, found in by_arm.items())))
    states = {name: results[name].get("machine_state") for name in names if isinstance(results[name].get("machine_state"), dict)}
    for field in sorted({key for state in states.values() for key in state} - set(gate.MACHINE_STATE_NOT_COMPARED)):
        seen = {name: state[field] for name, state in states.items() if field in state}  # an arm from before the figure was recorded says nothing of it; None is a figure that could not be read
        if len({json.dumps(value) for value in seen.values()}) > 1:
            problems.append("machine regime differs: %s is %s" % (field, ", ".join("%s in %s" % (value, name) for name, value in seen.items())))
    asked = {name: arms.effort_sent(results[name]) for name in names}
    for workload in sorted({workload for words in asked.values() for workload in words}):
        seen = {name: words[workload] for name, words in asked.items() if workload in words}
        if len(set(seen.values())) > 1:
            problems.append("effort: %s was asked for %s" % (workload, ", ".join("%s in %s" % (word, name) for name, word in seen.items())))
    return problems


def at_work(spans: list, kept: list) -> list:
    """The times `(start, end, ...)`, one after the other, at which the card was at work on one comparison: those of its arms (`spans`), and those of the first runs of arms that were run again (`kept`, `series.run_again`), for
    which the arms beside them did not wait. A run that had ended when the first of the arms began is left out: it is of no wait between two of them. In order of their ends, because the start in an `arm.json` is cut to
    the second. The gaps of a series are read from this, here and by the batch runner."""
    return sorted(spans + [span for span in kept if spans and span[1] > min(spans)[0]], key=lambda span: span[1])


def _apart(entry: dict, kind: str, progress: dict, frozen: dict) -> int | None:
    """How many whole minutes the longest wait between two arms of the compare entry was, when it was more than `verdict.max_arm_gap_minutes`; None otherwise. Only an A-B-B-A is
    one back-to-back comparison: the arms of a sweep are far apart by design (a screen's `base1` and `base2` have the knobs between them). The wait is from the end of an arm to
    the start of the next one that is in the entry, by `progress.json`'s `timing`; an arm with no timing is left out (nobody knows when it ran). The first run of an arm that was run again is no wait
    (`at_work`): an arm of the largest models takes an hour, and its second run would else be too far from the arm before it."""
    if kind != "abba":
        return None
    names, timing, repeated = entry["old"] + entry["new"], progress["timing"], progress["repeated"]
    spans = at_work([(timing[name]["start"], timing[name]["end"]) for name in names if isinstance(timing.get(name), dict)],
                    [(repeated[name]["start"], repeated[name]["end"]) for name in names if name in repeated])
    longest = max((later[0] - earlier[1] for earlier, later in zip(spans, spans[1:])), default=0)
    return int(longest // 60) if longest > frozen["verdict"]["max_arm_gap_minutes"] * 60 else None


# What RESULT.md says before the table of a workload of the kind MESSAGES.
MESSAGES_FIGURE_NOTE = ("The speed of a request of this workload is the engine's own figure for that request (its log's decode speed), not the stream's: a request for "
                        "which the log gave none that is its own has no speed and is counted in the note of its arm. Every arm of a comparison is judged on the requests that all of "
                        "them have a figure for, so that the medians are of the same prompts.")
# What RESULT.md says before the table of a verdict, when an arm of it had a request that the graphics driver paused.
PAUSED_NOTE = ("A request that the graphics driver paused (the engine printed a pause line for it, or the kernel kept its queues evicted for 100 ms or more) ran slower by the pause, which comes in storms and hits one arm and not "
               "another. Every arm is judged on the requests that none of them had paused and that all of them have a figure for (the `runs` column), and the comparison is made only "
               "while at least %s of the timed requests are left.")


# What RESULT.md says before the table of a read cell, `<workload>.read`.
READ_NOTE = ("This is the prompt reading of the workload, judged by the words and the rules of the decode tables: the speed of a request is the prompt tokens that the server read (the prompt "
             "less the tokens it says it reused) over the wait for the first token, in tokens a second by the client's clock, which holds the server's template and tokenizer as well as the read. "
             "Only the requests that read %s tokens or more are counted: a hit of the prompt cache is no read, and neither is a repeat of a prompt whose reuse the server did not say." % format(arms.COLD_READ_TOKENS, ","))


def engine_figures(arm: dict) -> dict:
    """For each workload of the kind MESSAGES (the brain's `cc`) that the arm ran: `{"requests": the timed requests it sent, "without_figure": how many of them
    have no decode speed}`. The speed of such a request is the engine's own figure and nothing else (`arms._run_requests`), so a request whose log gave none that is
    its own has none: it is left out of the arm's median, and this count is what shows how many were. `{}` for an arm of no such workload."""
    found: dict = {}
    for record in arm["requests"]:
        if record["timed"] and workloads.is_messages_workload(record["workload"]):
            counts = found.setdefault(record["workload"], {"requests": 0, "without_figure": 0})
            counts["requests"] += 1
            counts["without_figure"] += record["decode_tok_s"] is None
    return found


def _without(arm: dict, workload: str) -> str:
    """"N of M" for the arm's requests of a MESSAGES workload that have no figure (`engine_figures`), else ''."""
    counts = (arm.get("engine_figures") or {}).get(workload)
    return "%d of %d" % (counts["without_figure"], counts["requests"]) if counts else ""


def evicted_ms(arm: dict) -> int | None:
    """How long the kernel kept the engine's queues evicted from the card over the requests of the arm, in ms: the sum over all its requests (the warm-up ones too) of the larger of
    the two nodes' growth of the counter (`kfd_evicted_ms` of the request, the figure that `paused` calls a request paused by from `PAUSE_MS`). None when no request has the counter
    (an engine that has none: a Vulkan one) or the arm has no request."""
    found = [max(record["kfd_evicted_ms"].values(), default=0) for record in arm["requests"] if record.get("kfd_evicted_ms") is not None]
    return sum(found) if found else None


def machine(arm: dict) -> dict:
    """The figures of an `arm.json` that say whether the arm ran clean, in its units (bytes, seconds, ms, MHz, degrees, MiB for `swap_in_mib`): `ready_s`,
    `vram_before`, `vram_ready`, `vram_peak` (the highest VRAM the guard's samples read from ready to the end) and `vram_peak_request` (the number of the request that was running when
    it did, None for a sample between two), `gtt_ready`, `mem_available_min`, `swap_growth`, `swap_in_mib` (what the kernel read back from swap during the arm),
    `kfd_pauses` (`count`, `total_ms`; None for an engine whose log parser does not count them, `logs.counts_kfd_pauses`), `kfd_evicted_ms` (the kernel's own count of the time the engine's
    queues were evicted, summed over the arm's requests: `evicted_ms`, which llama.cpp's HIP engine and strata-nemochonk have beside no pause line), `sclk_mhz` (the median shader clock from ready to the end), `junction_c_max`, `gpu_others_ms`
    (the GPU time of the card's other clients in that time; the three are the arm's `gpu` block), `cpu_others_max` and `cpu_others_process` (the most cores that the other programs used between two samples of
    the guard and the name of the busiest of them: what `arms.burst` judges) and `cpu_confined_max` (the most that the programs kept off half of the engine's CPUs used; the three are the arm's `cpu_others`),
    `drafter_active` (True, False, or None when it is
    not known: `arms._drafter_active`), `guard` (None, or what stopped the engine) and `quiet_before_ok` (the sample
    taken before the start: true, false, or None when it could not be taken). A figure the arm never got is None."""
    quiet, gpu, cpu = arm["quiet_before"], arm["gpu"] or {}, arm.get("cpu_others") or {}  # `.get`: an arm that ran before the figure was recorded has none
    return {"ready_s": arm["ready_s"], "vram_before": arm["vram_before"], "vram_ready": arm["vram_ready"], "vram_peak": arm.get("vram_peak"),
            "vram_peak_request": arm.get("vram_peak_request"), "gtt_ready": arm["gtt_ready"],  # `.get`: an arm that a series wrote before the peak was recorded has none
            "mem_available_min": arm["mem_available_min"], "swap_growth": arm["swap_growth"], "swap_in_mib": arm["swap_in_mib"],
            "kfd_pauses": None if arm["kfd_pauses"] is None else dict(arm["kfd_pauses"]), "kfd_evicted_ms": evicted_ms(arm),
            "sclk_mhz": gpu.get("sclk_mhz_median"), "junction_c_max": gpu.get("junction_c_max"), "gpu_others_ms": gpu.get("others_ms"),
            "cpu_others_max": cpu.get("cores_max"), "cpu_others_process": (cpu.get("process") or [None, None])[1], "cpu_confined_max": cpu.get("confined_max"),
            "drafter_active": arm["drafter_active"],
            "guard": arm["guard"], "quiet_before_ok": quiet.get("ok") if isinstance(quiet, dict) else None}


def prompt_reading(arm: dict) -> dict:
    """The prompt-reading speed of an arm, workload by workload, from the cold reads only: the requests (timed or not) that have a `read` (`arms.read_of`: the server read
    `arms.COLD_READ_TOKENS` tokens or more of the prompt, and the client timed the wait for the first token). For each workload that has one: `{"n", "median", "min", "max", "tokens",
    "engine_median"}`, the client's speeds in tok/s, `tokens`, the median of the tokens read, and `engine_median`, the median of the engine's own speed (`prompt_eval_tok_s` of its log) for the
    cold reads that the log has one for (None where it has none: strata-nemochonk's server prints no such line). The engine's figure is taken only from a request whose engine block holds
    the lines of exactly one request (`requests` 1: the lines of a request that ended late landed in the window of the next, and their speed and tokens are a blend of a read and a hit) that
    read as many tokens (llama.cpp's log says them in `prompt_eval_tokens`, Strata's in `prompt_read`); it is a check of the client's figure, and a request that the client has no read
    of has no prompt reading, whatever the log says."""
    reads: dict = {}
    for record in arm["requests"]:
        read = record.get("read")
        if not read:
            continue
        engine = record.get("engine") or {}
        tokens = engine["prompt_eval_tokens"] if "prompt_eval_tokens" in engine else engine.get("prompt_read")
        speed = engine.get("prompt_eval_tok_s")
        logged = engine.get("requests") == 1 and all(isinstance(number, (int, float)) and not isinstance(number, bool) for number in (tokens, speed)) and tokens >= arms.COLD_READ_TOKENS
        reads.setdefault(record["workload"], []).append((read["tok_s"], read["tokens"], speed if logged else None))
    return {workload: {"n": len(rows), "median": stats.median([speed for speed, _, _ in rows]), "min": min(speed for speed, _, _ in rows),
                       "max": max(speed for speed, _, _ in rows), "tokens": round(stats.median([tokens for _, tokens, _ in rows])),
                       "engine_median": stats.median([speed for _, _, speed in rows if speed is not None]) if any(speed is not None for _, _, speed in rows) else None}
            for workload, rows in reads.items()}


def _why_disturbed(sample) -> str:
    """The rules a quiet sample broke, as a suffix for "arm A1 disturbed" (`gate.quiet`'s `why`), "" for a sample that has none (an older one, or the series' wait without it)."""
    why = sample.get("why") if isinstance(sample, dict) else None
    return ": " + ", ".join(why) if why else ""


def disturbed_arms(results: dict, progress: dict, frozen: dict = rules.DEFAULTS) -> dict:
    """{arm: the sample that says why} for the arms that did not have the machine to themselves, judged by the rules `frozen` of their series: the series' own wait for a quiet machine ran out before the arm
    (`progress["disturbed"]`), or the sample that `arms.run_arm` took just before the engine started was not quiet (`arm.json` `quiet_before`, `ok` false: it follows the series'
    sample by seconds, and a writeback or a process that started in between disturbs the arm all the same), or a process other than the engine held the ROCm side of the card
    while it ran (`arm.json` `gpu.other_kfd`), or other programs used more CPU than `verdict.max_others_cores` while it ran (`cpu_others`, `arms.burst`). The two that happened while it ran are added to the
    reasons of the sample. A sample that could not be taken is not a disturbance: nobody knows."""
    found = dict(progress["disturbed"])
    for name, arm in results.items():
        quiet = arm.get("quiet_before")
        if name not in found and isinstance(quiet, dict) and quiet.get("ok") is False:
            found[name] = quiet
        holders = (arm.get("gpu") or {}).get("other_kfd")
        held = "another process held the card while the arm ran: %s" % ", ".join("%s (%s)" % (command, pid) for pid, command in holders) if holders else None
        for why in (held, arms.burst(arm.get("cpu_others"), frozen["verdict"]["max_others_cores"])):
            if why:
                found[name] = _disturbed_sample(why, found.get(name))
    return found


def off_card_arms(results: dict) -> dict:
    """{arm: the words that say it} for the arms of which more than `hardware.ELSEWHERE_BYTES` of what the engine asked of the card were made in the PC's memory (`arm.json` `engine_memory`, `arms.made_elsewhere`) while the
    card had room for them (`arms.card_had_room`). The card reads that part over the bus, at every step or in a few requests, and how long it stays there is of the moment in which a buffer was made: Muse's larger prompt steps read 6.8 % faster in
    one series and 41.6 % slower in the next, by the same engine (2026-12-29). So the arm has no word (`_cell`). It is no disturbance, which another run may be without (`disturbed_arms`): the four arms of those two series
    were all four so. An arm whose card was full is judged, because that is what its start needs, and so is one whose driver said nothing, and one of which the driver took a part off the card for a moment: that is a pause
    of the requests that ran then (`paused`)."""
    found = {name: arm.get("engine_memory") for name, arm in results.items()}
    return {name: "not all on the card, which had room for it: %s" % arms.off_card(memory) for name, memory in found.items() if arms.off_with_room(memory)}


def arm_notes(result: dict) -> list[str]:
    """What has to be known of how the arms of a result ran, a sentence each: that an arm was run again and where its first run is (`series.run_again`), that an arm was disturbed, with every reason (a series that judges
    nothing has no cell to say it in), that one was off a card with room for it (`off_card_arms`), and that one was taken over from a run that was interrupted (`series._adopt`). A RESULT.json from before a key was written has not that sentence."""
    notes = []
    for name, arm in result["arms"].items():
        if arm.get("repeated"):
            notes.append("arm %s: %s" % (name, repeated_note(arm["repeated"])))
        if arm.get("disturbed"):
            notes.append("arm %s: DISTURBED%s" % (name, _why_disturbed({"why": arm.get("why_disturbed")})))
        if arm.get("off_card"):
            notes.append("arm %s: %s" % (name, arm["off_card"]))
        if arm.get("taken_over"):
            notes.append("arm %s: taken over from a run that was interrupted: %s" % (name, NOT_ASKED))
    return notes


def _too_few_text(workload: str, left: dict, need: int) -> str:
    """Why the arms have too few requests in common to be judged, with the counts of each arm that lost some (`workload` is what the requests are called: "w4 cold read" for the cold reads of w4)."""
    counts = next(iter(left.values()))["counts"]
    lost = [("paused by the graphics driver", "paused"), ("without an engine figure", "without_figure")]
    reasons = ["%s: %s" % (text, ", ".join("%s %d of %d" % (name, arm["counts"][key], arm["counts"]["timed"]) for name, arm in left.items() if arm["counts"][key])) for text, key in lost
               if any(arm["counts"][key] for arm in left.values())]
    return "%d of %d %s requests left to judge in all %d arms, at least %d needed%s" % (counts["judged"], max(arm["counts"]["timed"] for arm in left.values()), workload,
                                                                                   len(left), need, "; " + "; ".join(reasons) if reasons else "")


def _cell(entry: dict, workload: str, results: dict, disturbed: dict, frozen: dict, apart: int | None = None, read: bool = False, answered: dict | None = None) -> dict:
    """The verdict of one workload of one compare entry: the words of stats.verdict or "not evaluated (...)", the target, each arm's runs described and `requests`, the counts
    of the requests of each arm (`left`) that were left out and why, and `answers`: what `answers.check` found of the entry's arms (None where it was not asked).

    The arms are judged on the requests that all of them have a figure for and that the graphics driver paused in none of them (`left`). The cell has a verdict only when
    `verdict.min_unpaused_share` of the timed requests are left (at least that share, rounded up, and one), no arm failed, was disturbed or was off a card with room (`off_card_arms`), the arms ran on the same machine
    (`_regime`) and not far apart (`apart`: the minutes that `_apart` found, None for none), and the answers are still the model's (`answered["says"]`, the sentence of `answers.check`: a speed that
    an engine that may no longer compute the model reads is no speed, `faster`, `slower` and `no difference measured` alike). "not evaluated" says each reason with its counts. A cell that has a verdict also has `decode_time` (`decode_time`: the token-weighted speed of each side and the
    change, beside the word) and, for arms that decoded with drafts, `windows` (`windows_per_s`); a cell that has none has both None.

    The word is of the tokens a second, except where the arms differ only in how large the steps are that read a prompt (`prompt_steps_alone`) and decoded with drafts: there it is the word of the windows,
    and `speed_word` is the one of the tokens a second (None everywhere else).

    With `read` the cell is the prompt reading of the workload (`<workload>.read`, `stats.READ_SUFFIX`), judged by this same function with the figure of each arm's cold reads in place of
    its decode speeds (`read_values`, `left`): the same words, the same filter of the requests that the driver paused, the same share and the same regime; it has no target, and neither a
    decode time nor windows, which are of generated tokens."""
    judged = left(entry, workload, results, read)
    arm_left = judged["arms"]
    called = "%s cold read" % workload if read else workload  # what the requests of the cell are called in a sentence
    problems, away = [], off_card_arms({name: results[name] for name in arm_left})
    for name, found in arm_left.items():
        counts = found["counts"]
        if results[name]["failed"]:
            problems.append("arm %s %s" % (name, "not run" if arms.not_run(results[name]["failed"]) else "failed"))
        elif name in disturbed:
            problems.append("arm %s disturbed%s" % (name, _why_disturbed(disturbed[name])))
        elif name in away:
            problems.append("arm %s %s" % (name, away[name]))
        elif counts["timed"] == counts["without_figure"]:
            figures = None if read else engine_figures(results[name]).get(workload)
            if figures and figures["requests"]:  # a request of the brain's workload has the engine's figure or none: say how many had none
                problems.append("arm %s has no engine figure of %s: %d of %d requests without one" % (name, workload, figures["without_figure"], figures["requests"]))
            else:
                problems.append("arm %s has no %s of %s" % (name, "cold read" if read else "timed run", workload))
    if not problems:
        need = max(math.ceil(frozen["verdict"]["min_unpaused_share"] * max(arm["counts"]["timed"] for arm in arm_left.values()) - 1e-9), 1)
        if next(iter(arm_left.values()))["counts"]["judged"] < need:
            problems.append(_too_few_text(called, arm_left, need))
            if judged["other_length"]:
                problems.append("%d prompts that the arms did not read to one length (an arm found more of the conversation in its cache)" % judged["other_length"])
    if not problems:
        problems = _regime(entry, results, frozen) + (["arms ran %d minutes apart" % apart] if apart is not None else [])
    if answered and answered["says"]:
        problems.append(answered["says"])
    target = None if read else entry["targets"].get(workload, frozen["targets"].get(workload))
    described = {side: {name: stats.describe(arm_left[name]["values"]) if arm_left[name]["values"] else None for name in entry[side]} for side in ("old", "new")}
    requests = {name: found["counts"] for name, found in arm_left.items()}
    if problems:
        return {"word": "not evaluated (%s)" % ", ".join(problems), "target": target, "reached": None, **described, "requests": requests, "decode_time": None, "windows": None, "speed_word": None,
                "answers": answered}
    old_arms, new_arms = [arm_left[name]["values"] for name in entry["old"]], [arm_left[name]["values"] for name in entry["new"]]
    verdict = stats.verdict(old_arms, new_arms, min_rel=frozen["verdict"]["min_rel"])
    windows = None if read else windows_per_s(entry, judged, results, frozen)
    by_windows = windows is not None and prompt_steps_alone(entry, results)
    return {**verdict, "word": windows["word"] if by_windows else verdict["word"], "target": target, "reached": stats.reached(new_arms, target) if target is not None else None, **described,
            "requests": requests, "decode_time": None if read else decode_time(entry, judged), "windows": windows, "speed_word": verdict["word"] if by_windows else None, "answers": answered}


def _cells(entry: dict, results: dict, disturbed: dict, frozen: dict, apart: int | None, campaign_dir: str | None = None) -> tuple:
    """(the cells of one compare entry, the sentences that go with them): the cell of each of its workloads (`_cell`) and, after it, the read cell `<workload>.read` of each workload that
    every arm of the entry has a cold read of (`read_values`). A workload that some arms have a cold read of and others have none (a server that sent no usage, or one that found the
    prompt in its cache) has no read cell, and a sentence says which arms lack it: the user is not told a word of two different arms' reads. A workload that no arm has a cold read of
    (`u2`, `u5`: prompts of tens of tokens) has neither a cell nor a sentence.

    The answers of the entry's arms are looked at once (`answers.check`, with the series' `answers` rules) and every cell of the entry, a read cell too, carries what was found: where the arms'
    answers are no longer the model's, none of them has a word. A pair of arms that the look could not compare (another sampling, no prompt in common) has a sentence of its own.

    The same door is shut when an arm of the entry runs an engine that a check of the campaign's found far from its base (`overgear.same`: a record `far` in `campaign_dir`, None for no look): a series
    starts no engine to find that out, and says what the exploration found, in the sentence of the answers."""
    names = entry["old"] + entry["new"]
    answered = answers.check({name: results[name] for name in entry["old"]}, {name: results[name] for name in entry["new"]}, entry["workloads"], frozen["answers"])
    if campaign_dir is not None:
        from overgear import same  # here, not at the top: `same` imports this module
        far = same.far_sentence(campaign_dir, {name: results[name] for name in names})
        if far:
            answered = {**answered, "says": "; ".join(text for text in (far, answered["says"]) if text)}
    cells, notes = {}, ["answers not compared: %s" % why for why in answered["not_compared"]]
    for workload in entry["workloads"]:
        cells[workload] = _cell(entry, workload, results, disturbed, frozen, apart, answered=answered)
        reading = [name for name in names if read_values(results[name], workload)]
        if len(reading) == len(names):
            cells[workload + stats.READ_SUFFIX] = _cell(entry, workload, results, disturbed, frozen, apart, read=True, answered=answered)
        elif reading:
            lacking = [name for name in names if name not in reading]
            not_run = [name for name in lacking if arms.not_run(results[name]["failed"])]
            failed = [name for name in lacking if results[name]["failed"] and name not in not_run]  # an arm that failed before the cold read had no server to send usage or to find a prompt in a cache
            others = [name for name in lacking if not results[name]["failed"]]
            said = []
            if others:
                said.append("%s no cold read of it (its server sent no usage, or it read fewer than %s tokens: a hit of the prompt cache)"
                            % (("arm %s has" if len(others) == 1 else "arms %s have") % ", ".join(others), format(arms.COLD_READ_TOKENS, ",")))
            if failed:
                said.append("%s failed, so %s no cold read of it" % (("arm %s" if len(failed) == 1 else "arms %s") % ", ".join(failed), "it has" if len(failed) == 1 else "they have"))
            if not_run:
                said.append("%s not run" % (("arm %s was" if len(not_run) == 1 else "arms %s were") % ", ".join(not_run)))
            notes.append("%s has no read verdict: %s, where %s %s one" % (workload, "; ".join(said), ", ".join(reading), "has" if len(reading) == 1 else "have"))
    return cells, notes


def summary(result: dict) -> list[str]:
    """The verdicts as short lines: one block per compare entry, one line per workload. A series that judges nothing has one line per
    arm with its numbers. Then what has to be known of how an arm ran (`arm_notes`). Last, one line per arm that has a prompt reading (`arm <name>: prompt reading <workload> <tok/s> tok/s (n, tokens)`)."""
    lines = []
    for number, entry in enumerate(result["compare"], 1):
        first = next(iter(entry.values()))
        lines.append("compare %d: old %s, new %s" % (number, "+".join(first["old"]), "+".join(first["new"])))
        for workload, cell in entry.items():
            line = "  %s: %s" % (workload, cell["word"])
            if "pooled_diff" in cell:
                line += " (new minus old %+.2f tok/s = %+.1f %%; arm gap old %.2f, new %.2f)" % (
                    cell["pooled_diff"], cell["rel"] * 100, cell["old_gap"], cell["new_gap"])
            if cell["target"] is not None and cell["reached"] is not None:
                line += "; target %g tok/s: %s" % (cell["target"], "reached" if cell["reached"] else "not reached")
            if cell.get("decode_time"):
                line += "; decode time %+.1f %%" % (cell["decode_time"]["rel"] * 100)
            if cell.get("speed_word"):
                line += "; the word is of the verify windows, as the arms differ only in how a prompt is read (of the tokens a second: %s)" % cell["speed_word"]
            if cell.get("windows"):
                line += "; verify windows %+.1f %% (%s)" % (cell["windows"]["rel"] * 100, cell["windows"]["word"])
            if workloads.is_messages_workload(workload):  # the engine's figure or none: how many requests had none, arm by arm
                line += "; requests without an engine figure: " + ", ".join(
                    "%s %s" % (name, _without(result["arms"][name], workload)) for name in (*cell["old"], *cell["new"]))
            paused_text = ", ".join("%s %d of %d" % (name, counts["paused"], counts["timed"]) for name, counts in cell.get("requests", {}).items() if counts["paused"])
            if paused_text:  # the requests the graphics driver paused are in the median of no arm
                line += "; requests paused by the graphics driver and left out of every arm: " + paused_text
            lines.append(line)
    if not result["compare"]:  # nothing is judged: the numbers of the arms are the result
        for name, arm in result["arms"].items():
            if arm["failed"]:
                lines.append("arm %s: FAILED: %s" % (name, arm["failed"]))
            else:
                parts = ["%s %.1f tok/s (n %d, %.1f-%.1f)" % (workload, d["median"], d["n"], d["min"], d["max"])
                         + ("; %s without a figure" % _without(arm, workload) if _without(arm, workload) else "") for workload, d in arm["summary"].items()]
                parts += ["%s no figure of the engine (%s requests without one)" % (workload, _without(arm, workload))
                          for workload in arm.get("engine_figures") or {} if workload not in arm["summary"]]
                numbers = "; ".join(parts)
                lines.append("arm %s: %s%s" % (name, numbers or "no timed run", " (DISTURBED)" if arm["disturbed"] else ""))
    lines += arm_notes(result)
    for name, arm in result["arms"].items():  # the prompt reading is a measurement of its own, whether or not anything is judged
        if arm["prompt_reading"]:
            lines.append("arm %s: prompt reading %s" % (name, "; ".join("%s %.0f tok/s (n %d, %d tokens%s)" % (
                workload, d["median"], d["n"], d["tokens"], ", the engine's log %.0f tok/s" % d["engine_median"] if d["engine_median"] is not None else "")
                for workload, d in arm["prompt_reading"].items())))
    for name, record in thinking_on(result).items():
        lines.append("arm %s: thinking ON (%s ask for it off, and the chat template of the model has no switch)" % (name, ", ".join(record["asked_off"])))
    mixed = _mixed_thinking(result)
    if mixed:
        lines.append("thinking differs between the arms: off in %s, ON in %s: their speeds are not of the same work" % (
            ", ".join(name for name, regime in mixed.items() if regime == "off"), ", ".join(name for name, regime in mixed.items() if regime == "ON")))
    return lines


def _left_note(counts: dict) -> str:
    """What the table says of the requests of an arm that the verdict did not use: "2 of 10 paused by the driver", "1 left out as another arm lost them", or ''."""
    parts = []
    if counts["paused"]:
        parts.append("%d of %d paused by the driver" % (counts["paused"], counts["timed"]))
    if counts["not_in_every_arm"]:
        parts.append("%d left out as another arm lost them" % counts["not_in_every_arm"])
    return "; ".join(parts)


DECODE_TIME_NOTE = ("The verdict is on the median of the speeds of single requests, which weighs a request of 60 tokens as much as one of 700. The decode time is the other reading "
                    "of the same requests: their tokens over the sum of their decode times, the arms of a side pooled. It judges nothing; where the two disagree, the short requests and the "
                    "long ones did not gain alike, and the long ones are where the wait is.")
WINDOWS_NOTE = ("The speed in tokens a second carries the share of the drafts that the text of that arm accepted. A verify window yields one token and the drafts "
                "it accepted, so the windows a second (the speed times the share of the tokens that no draft gave) leave the acceptance out. Read the windows word for a change that "
                "cannot touch drafting (a kernel, a placement, a prompt step, a variable that no drafter reads); for a change of the drafter the decode speed above is what the user gets.")
SPEED_WORD_NOTE = ("It is the word of the verify windows a second: the arms differ only in how large the steps are that read a prompt, and no step that decodes is another one for it. Of the tokens "
                   "a second, which carry the acceptance of the text that each arm wrote, the word is: %s.")
WINDOWS_DISAGREE = "This word and that of the tokens a second differ: the arms wrote other texts, whose drafts were accepted unequally, and the tokens a second are of the texts as much as of the engine."


def _figures_beside_the_word(cell: dict) -> list[str]:
    """The lines of RESULT.md under a verdict that has them: the decode time (`decode_time`) and, for arms that decoded with drafts, the verify windows a second (`windows_per_s`), each with the
    note that says how to read it. Nothing for a cell that is not evaluated."""
    lines = []
    decode = cell.get("decode_time")
    if decode:
        lines += ["", "Decode time, token-weighted: old %.2f tok/s (%d tokens in %.1f s), new %.2f tok/s (%d tokens in %.1f s), %+.1f %%. %s"
                  % (decode["old"]["tok_s"], decode["old"]["tokens"], decode["old"]["seconds"], decode["new"]["tok_s"], decode["new"]["tokens"], decode["new"]["seconds"],
                     decode["rel"] * 100, DECODE_TIME_NOTE)]
    windows = cell.get("windows")
    if windows:
        lines += ["", "Verify windows a second: the new arms minus the old arms %+.2f windows/s, %+.1f %% of the old value: %s. Tokens that a draft gave: old %.1f %%, new %.1f %%.%s %s"
                  % (windows["pooled_diff"], windows["rel"] * 100, windows["word"], windows["drafted"]["old"] * 100, windows["drafted"]["new"] * 100,
                     " " + WINDOWS_DISAGREE if windows["word"] != (cell.get("speed_word") or cell["word"]) else "", WINDOWS_NOTE)]
    return lines


def _marks(arm: dict) -> str:
    """The marks that the tables put beside an arm of a result that did not fail, "" for one that ran as it should."""
    return "; ".join(mark for mark, has in (("DISTURBED", arm["disturbed"]), ("NOT ALL ON THE CARD", arm["off_card"])) if has)


def _markdown(result: dict, min_unpaused_share: float) -> str:
    not_run = [name for name in result["order"] if arms.not_run(result["arms"][name]["failed"])]
    lines = ["# Series %s (%s)" % (result["sid"], result["kind"]), "",
             "Arms, in the order they ran: %s.%s" % (", ".join(name for name in result["order"] if name not in not_run), " Not run: %s." % ", ".join(not_run) if not_run else ""),
             "Rules: RULES.json, sha256 %s, frozen at the first arm." % result["rules_sha256"],
             "Rules that differ from the defaults: %s." % rules.describe(result["rules_differ"])]
    if result["rules_added_later"]:
        lines.append("Rules that the series was frozen without, taken from today's defaults: %s." % ", ".join(result["rules_added_later"]))
    lines.append("")
    mixed = _mixed_thinking(result)  # the arms that ran in two regimes of thinking say which one in the note of their row
    for number, entry in enumerate(result["compare"], 1):
        first = next(iter(entry.values()))
        lines += ["## Compare %d: old %s against new %s" % (number, ", ".join(first["old"]), ", ".join(first["new"])), ""]
        lines += [note + "." for note in result["read_notes"][number - 1]] + [""] * bool(result["read_notes"][number - 1])
        for workload, cell in entry.items():
            lines += ["### %s" % workload, ""]
            if workloads.is_messages_workload(workload):
                lines += [MESSAGES_FIGURE_NOTE, ""]
            if workload.endswith(stats.READ_SUFFIX):
                lines += [READ_NOTE, ""]
            if any(counts["paused"] for counts in cell["requests"].values()):
                lines += [PAUSED_NOTE % ("%g %%" % (min_unpaused_share * 100)), ""]
            lines += ["| arm | side | runs | median [min-max] tok/s | worst | note |", "|---|---|---|---|---|---|"]
            for side in ("old", "new"):
                for name, described in cell[side].items():
                    arm = result["arms"][name]
                    note = "FAILED: %s" % arm["failed"] if arm["failed"] else _marks(arm)
                    if name in mixed:
                        note = "; ".join(part for part in (note, "thinking %s" % mixed[name]) if part)
                    if _without(arm, workload):
                        note = "; ".join(part for part in (note, "%s without a figure" % _without(arm, workload)) if part)
                    note = "; ".join(part for part in (note, _left_note(cell["requests"][name])) if part)
                    if described:
                        lines.append("| %s | %s | %d | %.1f [%.1f-%.1f] | %.1f | %s |" % (
                            name, side, described["n"], described["median"], described["min"], described["max"], described["worst"], note))
                    else:
                        lines.append("| %s | %s | 0 | - | - | %s |" % (name, side, note))
            lines += ["", "Verdict: **%s**" % cell["word"]]
            if cell.get("speed_word"):
                lines.append(SPEED_WORD_NOTE % cell["speed_word"])
            if "pooled_diff" in cell:
                lines.append("The new arms minus the old arms: %+.2f tok/s, %+.1f %% of the old value; the arms of the old side differ by "
                             "%.2f tok/s, those of the new side by %.2f." % (cell["pooled_diff"], cell["rel"] * 100, cell["old_gap"], cell["new_gap"]))
            if cell["target"] is not None:
                lines.append("Target %g tok/s: %s." % (cell["target"], {True: "reached (every new arm median is at or above it)",
                                                                     False: "not reached", None: "not evaluated"}[cell["reached"]]))
            lines += _figures_beside_the_word(cell)
            lines.append("")
    if not result["compare"]:
        lines += ["## Arms", "", "No verdict covers these arms: their own numbers.", ""]
        if any(arm["engine_figures"] for arm in result["arms"].values()):
            lines += [MESSAGES_FIGURE_NOTE, ""]
        lines += ["| arm | workload | runs | median [min-max] tok/s | worst | note |", "|---|---|---|---|---|---|"]
        for name in result["order"]:
            arm = result["arms"][name]
            if arm["failed"] or not (arm["summary"] or arm["engine_figures"]):
                lines.append("| %s | - | 0 | - | - | %s |" % (name, "FAILED: %s" % arm["failed"] if arm["failed"] else "no timed run"))
            for workload in ([] if arm["failed"] else [*arm["summary"], *(each for each in arm["engine_figures"] if each not in arm["summary"])]):
                d = arm["summary"].get(workload)
                note = "; ".join(part for part in (_marks(arm), "thinking %s" % mixed[name] if name in mixed else "",
                                                   "%s without a figure" % _without(arm, workload) if _without(arm, workload) else "") if part)
                if d is None:
                    lines.append("| %s | %s | 0 | - | - | %s |" % (name, workload, note))
                else:
                    lines.append("| %s | %s | %d | %.1f [%.1f-%.1f] | %.1f | %s |" % (name, workload, d["n"], d["median"], d["min"], d["max"], d["worst"], note))
        lines.append("")
    return "\n".join(lines + _machine_markdown(result) + _thinking_markdown(result) + _prompt_reading_markdown(result))


def _figure(value, divisor: float, places: int) -> str:
    return "-" if value is None else "%.*f" % (places, value / divisor)


def _machine_markdown(result: dict) -> list[str]:
    """The section "Machine" of RESULT.md: one row per arm, from `machine`."""
    lines = ["## Machine", "",
             "How the machine was for each arm: VRAM in GiB before the start, when the engine was ready and the highest the guard's samples read from then on (with the number of "
             "the request that was running when it did: HIP grows after the first request, and the VRAM at ready is not the most that the arm needed), GTT in GiB when it was ready, "
             "the lowest MemAvailable in GiB, the growth of the swap in MiB, the MiB that the kernel read back from swap, the engine's start in "
             "seconds, the graphics driver's pauses of the GPU (as the engine prints them, and the time the kernel kept the engine's queues evicted), the card's median shader clock in MHz, its highest junction temperature in "
             "degrees, the GPU time in ms of the other processes that held it and the most CPU, in cores, that other programs used (the last five from the engine's ready to the end of the arm), whether the engine drafted, "
             "what stopped the engine, and the quiet sample taken just before the start.", ""]
    lines += ["- %s." % note for note in arm_notes(result)] + [""] * bool(arm_notes(result))
    lines += ["| arm | ready s | VRAM before GiB | VRAM ready GiB | VRAM peak GiB | peak at request | GTT ready GiB | MemAvailable min GiB | swap growth MiB | swap-in MiB "
              "| KFD pauses | KFD total ms | KFD evicted ms | sclk MHz | junction max °C | other GPU ms | other CPU cores | confined CPU cores | drafter | guard | quiet before |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in result["order"]:
        figures = result["arms"][name]["machine"]
        quiet = {True: "ok", False: "DISTURBED", None: "-"}[figures["quiet_before_ok"]]
        drafter = {True: "on", False: "OFF", None: "-"}[figures["drafter_active"]]
        kfd = figures["kfd_pauses"] or {"count": None, "total_ms": None}  # None: the engine's log has no such line
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            name, _figure(figures["ready_s"], 1, 1), _figure(figures["vram_before"], 2**30, 2), _figure(figures["vram_ready"], 2**30, 2),
            _figure(figures["vram_peak"], 2**30, 2), _figure(figures["vram_peak_request"], 1, 0), _figure(figures["gtt_ready"], 2**30, 2), _figure(figures["mem_available_min"], 2**30, 2),
            _figure(figures["swap_growth"], 2**20, 1), _figure(figures["swap_in_mib"], 1, 1), _figure(kfd["count"], 1, 0), _figure(kfd["total_ms"], 1, 0),
            _figure(figures["kfd_evicted_ms"], 1, 0), _figure(figures["sclk_mhz"], 1, 0), _figure(figures["junction_c_max"], 1, 0), _figure(figures["gpu_others_ms"], 1, 0),
            _figure(figures["cpu_others_max"], 1, 1), _figure(figures["cpu_confined_max"], 1, 1), drafter, figures["guard"] or "none", quiet))
    lines += ["", "`swap-in MiB` is what the kernel read back from swap from before the engine's start to the end of the arm (`pswpin` of /proc/vmstat); the "
              "guard stops an engine on that, with the memory short, and not on `swap growth MiB`: idle pages moved to swap are not a fault. "
              "`KFD total ms` is the sum of two nodes' counters as the engine prints it: the real pause is half of it. `-` is a figure the "
              "arm never got; in the two KFD columns it is also an engine whose log does not count the pauses (llama.cpp's has no such "
              "line): there it is not a zero, the pauses were not measured. `KFD evicted ms` is the kernel's own count of the time the driver kept the engine's queues evicted from "
              "the card, summed over the arm's requests (the larger of the two nodes' counters for each request): llama.cpp's HIP engine and strata-nemochonk print no pause line "
              "and have this figure, and a request with 100 ms or more of it is left out of the verdict as paused; `-` for an engine that has no such counter. `sclk MHz` is the median over the guard's samples (every 5 s) "
              "from the engine's ready to the end of the arm, requests and the pauses between them alike, so compare it between arms and "
              "do not read it as the clock during decode; `other GPU ms` is the GPU time that processes outside the engine's group ran on "
              "the card in that time (the desktop draws on the integrated GPU and is not counted). `other CPU cores` is the most that the programs other than the engine and overgear used between two of the "
              "guard's samples, those that may run where the engine runs: an arm with more than the rule `verdict.max_others_cores` is DISTURBED. `confined CPU cores` is the most that the programs used that are "
              "kept off half of the engine's CPUs (the machine's queue of heavy jobs), which no verdict reads. `VRAM peak GiB` is the highest of the guard's samples from the engine's ready "
              "on, so a rise shorter than the 5 s between two samples may be missed, and `peak at request` is the request that was running when it was read (`-` for a sample "
              "between two requests). `drafter` is `on` when the engine drafted, "
              "`OFF` when it was asked for a drafter and drafted nothing or said it has none, and `-` when that is not known: an `OFF` "
              "arm's speed is not the drafter's.", ""]
    return lines


def thinking_on(result: dict) -> dict:
    """`{arm: its `thinking` record}` of the arms that ran with thinking ON although their workloads say that it is off (`arm.json` `thinking`, `ran_with_thinking`): the chat
    template of their model has no switch that turns it off, so a request that asks for it carries no `chat_template_kwargs`."""
    return {name: arm["thinking"] for name, arm in result["arms"].items() if (arm.get("thinking") or {}).get("ran_with_thinking")}


def thinking_regimes(result: dict) -> dict:
    """`{arm: "off" or "ON"}` for the arms that have a workload that asks for thinking off (`arm.json` `thinking`, `asked_off`): `ON` when it ran with thinking on all the same
    (`ran_with_thinking`: the chat template has no switch), else `off` (the Strata server, or a template with a switch, turned it off). An arm with no such workload (`cc` alone: the
    session's own thinking) and an arm with no record (it ran before the record) are left out. A Strata arm and a llama.cpp arm of Nano in one table are two regimes: the first
    thinks nothing and the second reasons first, and their speeds are not of the same work."""
    return {name: "ON" if arm["thinking"]["ran_with_thinking"] else "off" for name, arm in result["arms"].items() if (arm.get("thinking") or {}).get("asked_off")}


def _mixed_thinking(result: dict) -> dict:
    """`thinking_regimes` when the arms do not all have the same one, else `{}`."""
    found = thinking_regimes(result)
    return found if len(set(found.values())) > 1 else {}


def _thinking_markdown(result: dict) -> list[str]:
    """The section "Thinking" of RESULT.md, only when an arm ran with thinking on (`thinking_on`) or the arms of the table ran in two regimes (`_mixed_thinking`): which arms, which
    workloads, and what that means for the figures."""
    found, mixed = thinking_on(result), _mixed_thinking(result)
    if not found and not mixed:
        return []
    lines = ["## Thinking", ""]
    if found:
        lines += ["The chat template of the model has the markers of a reasoning and no switch that turns it off, so the workloads that say \"thinking off\" ran with thinking ON in %s: "
                  "their requests carry no `chat_template_kwargs` (a key that the template does not read would only look as if it had done something), and the model thinks as it does "
                  "in the user's sessions. Their speeds are those of the reasoning and the answer together, and the share of the drafts that a drafter has accepted is that of both. "
                  "Compare them only with arms of the same model." % ", ".join("%s (%s)" % (name, ", ".join(record["asked_off"])) for name, record in found.items()), ""]
    if mixed:
        lines += ["The arms of this series did not all run the same work: thinking was off in %s and ON in %s. A speed of the first is that of the answer alone, a speed of the second "
                  "that of the reasoning and the answer, so do not read the two side by side (the table's note says which each row is)."
                  % (", ".join(name for name, regime in mixed.items() if regime == "off"), ", ".join(name for name, regime in mixed.items() if regime == "ON")), ""]
    return lines


def _prompt_reading_markdown(result: dict) -> list[str]:
    """The section "Prompt reading" of RESULT.md: a row per arm and workload that has a cold read, or the sentence that says there is none."""
    rows = [(name, workload, d) for name in result["order"] for workload, d in result["arms"][name]["prompt_reading"].items()]
    lines = ["## Prompt reading", ""]
    if not rows:
        return lines + ["No request read %s tokens or more of its prompt, so no prompt reading is reported: a shorter read is a hit of the "
                        "engine's prompt cache or too short to time, and a server that sent no usage says no read." % format(arms.COLD_READ_TOKENS, ","), ""]
    lines += ["Only cold reads: the requests, timed or not, that read %s tokens or more of their prompt. The speed is the client's: the prompt tokens the server read over the wait for the "
              "first token. The engine's own (`prompt_eval_tok_s` of its log) is beside it where its log has one, and a dash where it has none." % format(arms.COLD_READ_TOKENS, ","), "",
              "| arm | workload | reads | median [min-max] tok/s | tokens read | engine's log tok/s |", "|---|---|---|---|---|---|"]
    lines += ["| %s | %s | %d | %.0f [%.0f-%.0f] | %d | %s |" % (name, workload, d["n"], d["median"], d["min"], d["max"], d["tokens"],
                                                                "-" if d["engine_median"] is None else "%.0f" % d["engine_median"]) for name, workload, d in rows]
    judged = any(workload.endswith(stats.READ_SUFFIX) for entry in result["compare"] for workload in entry)
    return lines + ["", ("A verdict covers the reads of a workload where a `<workload>.read` table above has one; these rows are the figures it stands on." if judged else
                         "No verdict covers prompt reading: these are figures, not judged."), ""]


def _result(directory: str, series: dict, progress: dict) -> dict:
    """RESULT.json and RESULT.md of a series whose arms all have a result. The rules are checked again: a verdict by rules that
    were edited meanwhile is refused (RulesError with both hashes)."""
    rules_path = os.path.join(directory, "RULES.json")
    frozen = rules.check(rules_path)
    results = {name: _read(os.path.join(directory, "arms", name, "arm.json")) for name in series["order"]}
    disturbed, away = disturbed_arms(results, progress, frozen), off_card_arms(results)
    campaign_dir = os.path.dirname(os.path.dirname(os.path.abspath(directory)))  # `<campaign>/series/<sid>`
    cells = [_cells(entry, results, disturbed, frozen, _apart(entry, series["kind"], progress, frozen), campaign_dir) for entry in series["compare"]]
    result = {"sid": series["sid"], "kind": series["kind"], "order": series["order"],
              "rules_sha256": _read(os.path.join(directory, "RULES.lock"))["sha256"], "rules_differ": rules.differences(frozen),
              "rules_added_later": rules.added_later(rules_path),
              "arms": {name: {"failed": arm["failed"], "disturbed": name in disturbed, "why_disturbed": (disturbed.get(name) or {}).get("why") or [],
                              "off_card": away.get(name), "repeated": progress["repeated"].get(name), "taken_over": bool((progress["timing"].get(name) or {}).get("taken_over")), "summary": arm["summary"],
                              "machine": machine(arm), "prompt_reading": prompt_reading(arm), "engine_figures": engine_figures(arm), "thinking": arm.get("thinking")}
                       for name, arm in results.items()},
              "compare": [found for found, _ in cells], "read_notes": [notes for _, notes in cells]}
    result = json.loads(json.dumps(result))  # as it reads back from RESULT.json
    with open(os.path.join(directory, "RESULT.md"), "w", encoding="utf-8") as stream:
        stream.write(_markdown(result, frozen["verdict"]["min_unpaused_share"]))
    fsio.write_json(os.path.join(directory, "RESULT.json"), result)
    return result

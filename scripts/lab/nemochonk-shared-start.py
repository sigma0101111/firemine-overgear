#!/usr/bin/env python3
"""nemochonk-shared-start.py: does strata-nemochonk answer a prompt whose shared start it took from its checkpoint (patch 0008) as it answers the same prompt read whole?

  scripts/lab/nemochonk-shared-start.py SLUG ARM.json        the engine and the start of an arm of the campaign SLUG, its `variant` included (about five minutes on the card)
  --tokens N         tokens of each answer (default 128)

Ten prompts begin with the same 12,000 tokens and go on with ten questions. Each is answered four times, greedy, with the arm's drafts, over the engine's own pipe (`--serve`), in the order whole, resumed, resumed,
whole. Before a whole read a prompt with another start takes the memory of the context, so that nothing can be reused; before a resumed one another question with the same start does, so that only the start can be.
For the first prompt that other question is a long text (about 79,000 tokens with the start), so that the engine, with `--elastic`, must give the memory of a long conversation back to the experts as it resumes.

How to read it. The engine does not repeat itself bit for bit (its kernels add floats in the order that the threads come), so two whole reads part somewhere too, and `equal` cannot be asked. What can: if a resumed
read is a whole read, nothing tells the four answers of a prompt apart, and of the three ways to put them in two pairs the one that puts like with like is not special. The figure is how much further two answers of one
kind agree than two of different kinds (leading tokens, summed over the prompts), and `chance` how often that much comes out when the pairs are drawn at random (all 3^10 draws are counted, nothing is assumed of the
engine). A wrong state shows at the first tokens of every prompt, a chance of 0.002 %.

The drafter has a state of its own, and a wrong one does not change an answer, because the model checks every draft: it takes fewer of them, or the drafter is less sure and makes fewer (`--mtp-min-p`). So the drafts
that the model took are judged too, as a share of the drafts made and as a share of the answer's tokens. `chance` is then how often two of the four answers of each prompt, whichever they are, have a share as low as the
resumed ones (all 6^10 choices are counted).

The exit code is 1 when a prompt did not resume at the end of the shared start, when a whole read reused anything, when the engine made no drafts, and for a chance under 1 %: the resumed reads are then another thing
than whole ones, and the patch may not be used. A good engine has one of the three chances under 1 % about three times in a hundred runs: one between 0.1 % and 1 % is worth a second run, a lower one is not.
Of made-up engines that take three of four drafts, 8 of 300 good ones were refused, and 58 of 60 that took two of three after a resumed read.

It holds the card as every job of overgear does (`overgear.series.gpu_hold`: the lock, then the launcher's reservation, which stops the launcher's engine). The answers' tokens, the times and the engine's log are in
<campaign>/shared-start/<arm>/.
"""
import argparse
import itertools
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from firemine import config as config_module, supervisor  # noqa: E402
from overgear import arms, campaign as campaign_module, fsio, gate, jobs, ncnumerics, numerics, paths, rules, series, workloads  # noqa: E402

BOS, INST, INST_END, SYSTEM, SYSTEM_END = 1, 3, 4, 17, 18  # the control tokens of the architecture's tokenizer (nc_tekken.hpp)
SHARED_TOKENS = 12000
QUESTIONS = ["u%d_%02d.txt" % (group, number) for group in (2, 5) for number in range(1, 6)]
WHOLE, RESUMED = "whole", "resumed"
ORDER = (WHOLE, RESUMED, RESUMED, WHOLE)
RESUMED_AT = tuple(place for place, kind in enumerate(ORDER) if kind == RESUMED)
CHANCE_MIN = 0.01
TIME_MAX_S = 1800  # an engine that hangs is stopped then, and the card is given back


class Engine:
    """`strata-nemochonk --serve` at the other end of a pipe."""

    def __init__(self, argv: list, env: dict, cwd: str, log):
        self.process = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, start_new_session=True)

    def lines(self):
        for line in self.process.stdout:
            words = line.split()
            if words and words[0] == "ERR":
                raise SystemExit("the engine refused: %s" % line.strip())
            if words:
                yield words
        raise SystemExit("the engine ended (exit code %s): its log says why" % self.process.wait())

    def ready(self) -> None:
        next(words for words in self.lines() if words[0] == "READY")

    def ask(self, ids: list, tokens: int) -> dict:
        """The greedy answer of `ids`: what was reused, the tokens, the seconds of the reading, and the drafts that were taken and made."""
        self.process.stdin.write("GEN %d %s\n" % (tokens, ",".join(map(str, ids))))
        self.process.stdin.flush()
        reused, answer = 0, []
        for words in self.lines():
            if words[0] == "RESUME":
                reused = int(words[1])
            elif words[0] == "T":
                answer.append(int(words[1]))
            elif words[0] == "DONE":
                return {"reused": reused, "answer": answer, "read_s": float(words[3]) / 1000, "taken": int(words[6]), "drafted": int(words[7])}


def agree(first: list, second: list, tokens: int) -> int:
    """How many leading tokens two answers share; `tokens` for two that are the same to their end."""
    if first == second:
        return tokens
    return next((k for k, (a, b) in enumerate(zip(first, second)) if a != b), min(len(first), len(second)))


def measure(ask, start: list, questions: list, long_question: list, tokens: int, note=print) -> list:
    """The rows of the prompts `start` + each of `questions` (ids): the answers in the order `ORDER`. `long_question` is what stands before the resumed reads of the first one. `ask(ids, tokens)` is `Engine.ask`."""
    other_start = [BOS, INST, *questions[0], INST_END]
    rows = []
    for number, question in enumerate(questions, 1):
        prompt = [*start, INST, *question, INST_END]
        same_start = [*start, INST, *(long_question if number == 1 else questions[-1][:40]), INST_END]
        row = []
        for kind in ORDER:
            ask(other_start if kind == WHOLE else same_start, 0)
            row.append({"kind": kind, **ask(prompt, tokens)})
        rows.append(row)
        note("prompt %2d: reused %s; read in %s s; leading tokens that agree: whole %d, resumed %d, one with the other %s" % (
            number, " ".join(str(a["reused"]) for a in row), " ".join("%.2f" % a["read_s"] for a in row), agree(row[0]["answer"], row[3]["answer"], tokens), agree(row[1]["answer"], row[2]["answer"], tokens),
            " ".join(str(agree(row[a]["answer"], row[b]["answer"], tokens)) for a, b in ((0, 1), (0, 2), (3, 1), (3, 2)))))
    return rows


def chance_of(rows: list) -> float:
    """How often a draw reaches what was seen, or more. A row has the score (an integer) of each way in which the answers of one prompt can be told apart, the way that was seen first; a draw takes one way of every
    row, all as likely, and adds the scores up."""
    draws = {0: 1}
    for scores in rows:
        summed = {}
        for total, count in draws.items():
            for score in scores:
                summed[total + score] = summed.get(total + score, 0) + count
        draws = summed
    seen = sum(scores[0] for scores in rows)
    return sum(count for total, count in draws.items() if total >= seen) / sum(draws.values())


def chance_of_so_few(rows: list, measure_of) -> float:
    """How often two of the four answers of each prompt have as few of their drafts taken as the resumed ones, for what `measure_of` counts in an answer (the drafts made, or the tokens)."""
    share = sum(a["taken"] for row in rows for a in row) / max(1, sum(measure_of(a) for row in rows for a in row))
    missed = [[round(10 * (share * measure_of(a) - a["taken"])) for a in row] for row in rows]   # tenths of a draft under the share of all the answers
    pairs = [RESUMED_AT, *(pair for pair in itertools.combinations(range(len(ORDER)), 2) if pair != RESUMED_AT)]
    return chance_of([[row[a] + row[b] for a, b in pairs] for row in missed])


def judge(rows: list, shared: int, tokens: int) -> dict:
    """What `measure` found: the reads that reused something else than they should, how much further like answers agree than unlike ones and the chance of that, the drafts and the chances of so few after resumed
    reads. `faults` says what is wrong, and is empty for an engine whose resumed reads are whole ones."""
    wrong = [(number, a["kind"], a["reused"]) for number, row in enumerate(rows, 1) for a in row if a["reused"] != (shared if a["kind"] == RESUMED else 0)]
    pairings = []
    for row in rows:
        a, b, c, d = (r["answer"] for r in row)
        agreed = [agree(*one, tokens) + agree(*two, tokens) for one, two in (((a, d), (b, c)), ((a, b), (c, d)), ((a, c), (b, d)))]   # the first puts like with like
        pairings.append([2 * pair - (sum(agreed) - pair) for pair in agreed])   # four times the mean of a pairing's two agreements less the mean of the other four
    chance = chance_of(pairings)
    drafts = {kind: {"taken": sum(a["taken"] for a in answers), "drafted": sum(a["drafted"] for a in answers), "answered": sum(len(a["answer"]) for a in answers)}
              for kind, answers in ((kind, [a for row in rows for a in row if a["kind"] == kind]) for kind in (WHOLE, RESUMED))}
    drafts_chance = {"drafted": chance_of_so_few(rows, lambda a: a["drafted"]), "answered": chance_of_so_few(rows, lambda a: len(a["answer"]))}
    faults = []
    if wrong or chance < CHANCE_MIN:
        faults.append("a resumed read is not a whole one")
    if not all(counts["drafted"] for counts in drafts.values()):
        faults.append("the engine made no drafts, so the drafter's state was not tried")
    elif min(drafts_chance.values()) < CHANCE_MIN:
        faults.append("after a resumed read fewer drafts are taken")
    return {"wrong": wrong, "further": sum(scores[0] for scores in pairings) / 4 / len(rows), "chance": chance, "drafts": drafts, "drafts_chance": drafts_chance, "faults": faults, "ok": not faults,
            "read_s": {kind: sorted(a["read_s"] for row in rows for a in row if a["kind"] == kind)[len(rows)] for kind in (WHOLE, RESUMED)}}


def report(found: dict) -> list:
    lines = ["prompt %d, %s: %d tokens reused, which is not what this read should reuse" % row for row in found["wrong"]]
    lines.append("reading, median: whole %.2f s, resumed %.2f s" % (found["read_s"][WHOLE], found["read_s"][RESUMED]))
    lines.append("two answers of one kind agree %.1f tokens further than two of different kinds; chance %.4f (%.2f at least)" % (found["further"], found["chance"], CHANCE_MIN))
    for measure_of, name in (("drafted", "drafts made"), ("answered", "tokens of the answers")):
        shares = ["%s %d of %d (%.1f %%)" % (kind, counts["taken"], counts[measure_of], 100 * counts["taken"] / max(1, counts[measure_of])) for kind, counts in found["drafts"].items()]
        lines.append("drafts taken, of the %s: %s; chance of so few %.4f (%.2f at least)" % (name, ", ".join(shares), found["drafts_chance"][measure_of], CHANCE_MIN))
    lines.append("OK: a resumed read answers as a whole one" if found["ok"] else "FAIL: %s" % "; ".join(found["faults"]))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(prog="nemochonk-shared-start.py")
    parser.add_argument("slug")
    parser.add_argument("arm_file")
    parser.add_argument("--tokens", type=int, default=128)
    args = parser.parse_args()
    note = lambda text: print(text, flush=True)  # noqa: E731
    config = config_module.load()
    campaign = campaign_module.Campaign.open(paths.campaign_root(), args.slug)
    spec = series.spec_file(args.arm_file, numerics.PLACEHOLDER_WORKLOADS, replace_workloads=True)
    directory = os.path.join(campaign.dir, "shared-start", spec.name)
    os.makedirs(directory, exist_ok=True)
    model = campaign.state["invariants"]["model"]

    def ids_of(name: str) -> list:
        with open(os.path.join(workloads.PROMPT_DIR, name), "rb") as stream:
            return ncnumerics.tokenize(config, model, stream.read(), name)[1:]

    text = ids_of(ncnumerics.LONG_TEXT)
    start, long_question = [BOS, SYSTEM, *text[:SHARED_TOKENS - 3], SYSTEM_END], text[SHARED_TOKENS - 3:]
    questions = [ids_of(name) for name in QUESTIONS]
    limits = rules.resolve({})["guard"]
    with jobs.sigterm_unwinds(), series.gpu_hold(campaign, config, "the shared start of %s" % spec.name, note):
        series.wait_for_card("/", note)
        launch = ncnumerics.planned_launch(spec, os.path.join(directory, ncnumerics.ARM_DIR), config, "/", campaign.state["invariants"], True)
        gate.drop_model_cache(launch["drop_cache"])
        with open(os.path.join(directory, ncnumerics.ENGINE_LOG), "wb") as log:
            began = time.monotonic()
            engine = Engine([launch["exe"], "--serve", *launch["args"]], launch["env"], launch["cwd"], log)
            supervisor.raise_oom_score(engine.process.pid)
            guard = gate.Guard(engine.process.pid, "/", mem_min_gib=limits["mem_available_min_gib"], swap_in_max_mib_s=limits["swap_in_max_mib_s"], swap_in_window_s=limits["swap_in_window_s"],
                               swap_in_mem_gib=limits["swap_in_mem_gib"], period_s=numerics.GUARD_PERIOD_S, log=note, drop_files=launch["drop_cache"])
            late = threading.Timer(TIME_MAX_S, arms.stop_group, (engine.process, arms.KILL_GRACE_S))
            late.daemon = True
            late.start()
            guard.start()
            try:
                engine.ready()
                note("%s ready in %.0f s; %d prompts of a shared start of %d tokens" % (launch["exe"], time.monotonic() - began, len(questions), len(start)))
                rows = measure(engine.ask, start, questions, long_question, args.tokens, note)
            finally:
                late.cancel()
                guard.stop()
                guard.join(guard.kill_grace_s + 5)
                arms.stop_group(engine.process, arms.KILL_GRACE_S)
                if guard.tripped:
                    note("the engine was stopped by the memory guard: %s" % guard.reason)
    found = judge(rows, len(start), args.tokens)
    fsio.write_json(os.path.join(directory, "SHARED-START.json"), {"arm": args.arm_file, "exe": launch["exe"], "identity": launch["identity"], "args": launch["args"], "shared": len(start), "tokens": args.tokens, **found, "rows": rows})
    print("\n".join(report(found)))
    return 0 if found["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

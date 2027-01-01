"""`settle`: what the driver of a campaign decides in each of its ten phases, by the written rules, so that an upgrade goes from the intake to the adoption with nobody to drive it.

`Campaign.next_step()` is the state machine. `settle` takes its line and returns the command to run: a line that needs no decision as it is printed, a template (`--arm <arm.json>`) filled in, a `decide` with its text,
which holds the figures and ends with the id of the upgrade. The choices are those of `overgear.choose`. All of it is read again from the files of the campaign at each call: the exit code of a command is no
decision, and a runner that was killed needs no other memory. All that is written here is the file of an arm, `arms-input/<name>.json`, and the loop as it is before the adoption moves it (`upgrademeasure.keep`).

What is not a command is raised. `choose.Unsettled`: the rules of the phases do not settle it, and those of `overgear.remedies` do (`engine`, `kl`, `steps`, `baseline`, `contradiction`, `numerics`; its `names` are the engines or
the arms that it is about). `upgrade.Ask`: only the user can want a model that refuses. `NextFile`: this file refuses too much, and the next one of the upgrade gets a campaign of its own. `Unread`: no engine reads the
model. What a remedy left out of this campaign is in the record of the upgrade (`used`), and is left out here at each call: a knob of the screen, an arm that the numerics did not pass, an engine that did not say its larger
steps.

**The arm that stands** (`_Rules._standing`) is the one that would be adopted now. It is the winner of the baseline, or the arm with no word there that read faster and was measured against it; then what the loop of `improve`
kept, from what a driver had kept when it began to the winner of its last round; and then the new arm of every confirmation that was kept, each made over the one that stood. It is read from the series that ended,
and never composed again from the screen: which knobs apply follows the memory that is free, and what was confirmed does not.

Beside it is the arm that stood before the first change that can change the answers (`over`): the gate judges the one against the other, and it is what is adopted when the gate does not pass, or the last arm after it that a
report passed (`good`). A change can when its class in the catalog of the knobs says so, or when no knob makes it. Nothing is left to judge (`due`) when a report of the numerics passed the arm that stands, or when all of it is
one change of the arithmetic that the loop proved. A person who closed the numerics in words of his own took what had been kept by then as it is, and nothing that was kept later (`_Rules._hears`).

**A report that does not pass** says more than the class of a knob, than the proof of a loop and than the words of a person. It counts whichever of the arms that stood before (`stood`) it judged the arm against, and for what is
made over that arm too, until a report passes the whole.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import itertools
import math
import os
import re
import shlex
import statistics
import string
from collections.abc import Callable

from firemine import cli as firemine_cli, matrix
from overgear import adopt, arms, choose, duel, enginecheck, find, fsio, improve, knobs, ncnumerics, numerics, phases, quality, rules as overgear_rules, screen as screens, series, stats, steps as prompt_steps, trees, upgrademeasure, workloads
from overgear.campaign import DROPPED, PHASES, Campaign

ARMS_DIR = "arms-input"
BASE = "-base"  # the end of the name of an arm that is there only for the gate to judge another one against it
AGAIN = "-again"  # the end of the name of a comparison that is made once more, because it was not evaluated
STEPS = ("drafter", "same", "same-best", "numbers", "numbers-best", "bundle", "bundle-best")  # the names of the comparisons of `choose.confirm_steps`
# What a command says when it ends with exit code 1 and has not failed. The words are its own (tests/overgear/test_settle.py holds them equal).
BUSY = "an engine runs at the launcher"  # `adopt`: his chat has started one since the last was stopped
NO_ENGINE = "no engine at its pin runs "  # `engines`, which has written its report by then
NOTHING_TO_DO = (" prints no window anatomy", " has no knob catalog ", "no knob arm to try on ")  # `profile` and `screen`
# What `ncnumerics.require` says of the record of strata-nemochonk's own check: that its figures are what is wrong; that it was made on another command line than the start has with the memory that is free now; and, at the
# end of most of its sentences, how the record is made again.
NOT_PASSED, OF_NOW, REMADE = " did not pass", " with another command line than ", "make it again"
# The exit code that is a result of a command, or of a job, by its first word: what it says is in the file of the phase.
RESULTS = {"quality": quality.NOT_PASSED_CODE, "series": series.NOT_EVALUATED_CODE, "numerics-run": numerics.NOT_PASSED_CODE, "ncnumerics-run": numerics.NOT_PASSED_CODE}
# The end of what an upgrade writes when it closes a phase: a phase that ends otherwise was closed by a person. And the arm that such a text names, for the phases after it.
SIGNED = re.compile(r" \(upgrade u[1-9][0-9]*\)$")
NAMED = re.compile(r"[Ss]i (?:va avanti con|installa) (\S+)\.%s" % SIGNED.pattern)
# The measurements of the numerics whose two arms have the names that `_Rules._gate` gives them: that of the phase, and the one that an upgrade makes when that is of other arms.
GATES = re.compile(numerics.NUMERICS_DIR + r"(-u[1-9][0-9]*)?")
CHANGED = "Un'impostazione più veloce cambiava le risposte: resta com'era."


class SettleError(ValueError):
    """Another process is adopting; or the series of the campaign lead to another arm than the one that a decision named, and somebody has to look at them."""


class NextFile(Exception):
    """This file refuses `refusals` of `prompts` requests, which is over the limit: another file of the model is tried."""

    def __init__(self, refusals: int, prompts: int):
        super().__init__("%d of %d answers are refusals" % (refusals, prompts))
        self.refusals, self.prompts = refusals, prompts


class Unread(Exception):
    """No engine reads the model at its pin: an engine must move before the campaign goes on."""


def used(doc: dict, what: str, slug: str | None = None) -> list[str]:
    """What the rule `what` of `overgear.remedies` was used for in the upgrade of the record `doc`: in the campaign `slug`, or, when that is None, on this machine."""
    return [each["about"] for each in doc["remedies"] if (each["what"], each["slug"]) == (what, slug)]


def settle(campaign: Campaign, config: dict, doc: dict) -> list[str]:
    """The next command of the campaign, as the arguments of `scripts/overgear`; those of a script of the repository when the first one is its path. `config` is the launcher's configuration, `doc` the record of the
    upgrade. SettleError, with the sentence of `next`, while another process is adopting."""
    line = campaign.next_step()
    if not line.startswith("scripts/overgear "):
        raise SettleError(line)
    argv = shlex.split(line)[1:]
    phase = argv[2] if argv[0] == "decide" else "numerics" if argv[0] == "ncnumerics" else argv[0]
    return getattr(_Rules(campaign, config, doc), "_" + phase)(argv) if phase in PHASES else argv


def refused(campaign: Campaign, config: dict, doc: dict, argv: list, text: str) -> list[str] | None:
    """What comes of a command that ended with exit code 1 after it printed `text`: [] when its result is in the file of its phase all the same; the command that closes the phase, with the reason that it gave, when
    there is nothing to profile or to screen; the one that sets the numerics back, when `adopt` refuses the record of the engine's own check; None when it failed. `choose.Unsettled("steps")` for an engine that did not say its larger steps."""
    rules = _Rules(campaign, config, doc)
    if argv[0] == "engines" and NO_ENGINE in text:
        return []
    if argv[0] == "adopt":
        return rules._set_back(text)
    if argv[0] == "steps":
        return rules._without_steps(argv[argv.index("--engine") + 1], text)
    said = next((line.removeprefix("overgear: ") for line in text.splitlines() if argv[0] in ("profile", "screen") and any(words in line for words in NOTHING_TO_DO)), None)
    if said is None:
        return None
    if "--again" in argv:  # the phase has its series and its report: there is no value left past the ones that ran
        return rules._decide("screen", "%s Altri valori: %s." % (rules._survivors()[1], said))
    head, marker, tail = said.partition(" screen \"")  # a recipe left every arm out: the words that it asks to skip the phase with
    return rules._skip(argv[0], tail.split('"')[0] if marker else said.partition(": skip the phase")[0])


# ------------------------------------------------------------------ the arms

def _spec(fields: dict, name: str | None = None) -> arms.ArmSpec:
    return arms.ArmSpec(**{**fields, "name": name or fields["name"]})


def _same(one: arms.ArmSpec, other: arms.ArmSpec) -> bool:
    """Whether two arms start the same engine, whatever they are called and run: what `adopt` compares."""
    return all(getattr(one, field) == getattr(other, field) for field in adopt.ARM_FIELDS)


def _sides(plan: dict) -> list[arms.ArmSpec]:
    """The old arm and the new one of an A-B-B-A, without the number of their copies (`same1`); nothing for a series of another kind."""
    return [_spec(arm, arm["name"][:-1]) for side in ("old", "new") for arm in plan["arms"] if arm["name"] == plan["compare"][0][side][0]] if plan["kind"] == "abba" else []


def _changes(arm: arms.ArmSpec, over: arms.ArmSpec) -> str:
    """What the start of one arm has over that of another: `kv_type=q8_0, ubatch=1024`."""
    found = choose._choices(choose._over(dataclasses.asdict(arm), dataclasses.asdict(over)))
    return ", ".join("%s=%s" % each for each in found.items())


def _kept(result: dict | None) -> tuple[bool | None, str]:
    """`choose.kept`, with None for a series that was given up before it had a result."""
    return choose.kept(result) if result else (None, "Senza verdetto: è stata lasciata a metà.")


@functools.cache
def _neutral(engine: str) -> frozenset:
    """The settings of an engine that leave the answers as they are, by the class of the knobs that make them: the same bits, or only which tokens are drafted (the target verifies every one), as which drafter does it.
    What no knob makes is not among them, nor what another knob says can change the arithmetic."""
    names = {True: {"drafter"}, False: set()}
    for knob in knobs.load(engine) if engine in knobs.ENGINES else []:
        for value in knobs.every_value(knob):
            change = {"options": {}, "extra_argv": [], "env": {}, "config_patch": None, **knobs._substitute(value["change"], engine)}
            names[knob["exact"] == improve.BITWISE or knob["numerics"].startswith(knobs.DRAFTS_VERIFIED)].update(choose._choices(choose._said({**change, "engine": engine})))
    return frozenset(names[True] - names[False])


def _alters(new: arms.ArmSpec, old: arms.ArmSpec) -> bool:
    """Whether what one arm has over another, or lacks, can change the answers."""
    one, other = dataclasses.asdict(new), dataclasses.asdict(old)
    return new.engine != old.engine or new.sampled != old.sampled or not _neutral(new.engine).issuperset([*choose._choices(choose._over(one, other)), *choose._choices(choose._over(other, one))])


def _won(loop: dict) -> list[dict]:
    """The rounds of a loop since the start that it has now whose winner is still in its base: a later check of the base can have taken one back (`base_checks`, which the record of an older loop has not)."""
    back = {sid for turn in loop["rounds"] for check in turn.get("base_checks", []) for sid in check["back"]}
    return [turn for turn in loop["rounds"][loop["start_rounds"]:] if turn["winner"] and turn["winner"]["sid"] not in back]


def _seconds(stamp: str | None) -> float:
    """A time as the files of a campaign hold it, in seconds since 1970; one that has not come for what has not ended."""
    return datetime.datetime.fromisoformat(stamp).timestamp() if stamp else math.inf


def _started(entry: dict) -> list:
    """What an entry of a PLAN.json of the numerics says of the start of its arm, whatever this is called: what `numerics.prove` compares, or the arm itself, which a plan of strata-q4 holds."""
    return [entry["spec"].get(field) for field in adopt.ARM_FIELDS] if "spec" in entry else [entry.get(key) for key in ("engine", "variant", "args", "env")]


def _change(base: dict, arm: dict) -> list:
    """What the entry of an arm of llama.cpp has in such a plan over that of its base, and what it lacks."""
    one, other = ({*zip(each["args"][::2], each["args"][1::2]), *each["env"].items()} for each in (arm, base))
    return [one - other, other - one]


def _figures(arm: str, base: str, gate: dict) -> str:
    """How far the answers of an arm are from the reference, beside those of the arm that it was judged against."""
    (kl, top1), (kl_base, top1_base) = ((choose._number(gate[side]["mean"], 5), choose._number(gate[side]["top1"], 2)) for side in ("arm", "base"))
    return "%s contro %s: KL20 %s contro %s%s, stessa parola del riferimento nel %s %% dei casi contro il %s %%" % (
        arm, base, kl, kl_base, "" if gate["ratio"] is None else " (%s volte)" % choose._number(gate["ratio"], 2), top1, top1_base)


@dataclasses.dataclass
class _Comparison:
    """What an A-B-B-A of two arms says: whether it keeps the new one (None: it was not evaluated), the reason, and the name of the series when it is still to be made."""
    kept: bool | None
    says: str
    missing: str | None = None


@dataclasses.dataclass
class _Standing:
    """The arm that would be adopted now, and what the phases after it ask of it."""
    arm: arms.ArmSpec
    over: arms.ArmSpec | None = None  # the one that stood before the first change that can change the answers; None when none of them can
    base: arms.ArmSpec | None = None  # `over` with what was changed since and cannot: the reference tool has no word for a thread count, so both sides of its comparison must have it
    good: arms.ArmSpec | None = None  # the last one after `over` that a report passed against it: what is gone back to in place of it
    stood: list = dataclasses.field(default_factory=list)  # the arms that stood before `arm`, the first one first, each under every name that a comparison or a loop gave it
    sure: int = 0  # how many of them, from the first one, have the answers of `over`, or were taken by a person: what a report says of `arm` against one of these it says of it against `over`
    failed: list = dataclasses.field(default_factory=list)  # those of them that a report does not pass, or that were made over such a one
    heard: bool = False  # whether the word of a person was looked at (`_Rules._hears`)
    due: bool = False  # whether the gate must still pass `arm`
    verdict: dict | None = None  # what a report of the numerics says of it (`_Rules._verdict`)
    proof: str = ""  # what the loop of `improve` that kept it says of its answers
    before: list = dataclasses.field(default_factory=list)  # of an engine that judges the whole arm with its own check: the arms that stood before each change that `arm` has, the last one last
    said: list = dataclasses.field(default_factory=list)  # one sentence for each comparison
    kept: list = dataclasses.field(default_factory=list)  # RESULT.json of those that kept their new arm
    lost: list = dataclasses.field(default_factory=list)  # (old arm, new arm) of those of a driver that did not
    aside: list = dataclasses.field(default_factory=list)  # the names of those that kept their new arm over one that does not stand
    made: dict = dataclasses.field(default_factory=dict)  # {a name of `STEPS`: [(whether it was kept, old arm, new arm), ...]}
    unjudged: list = dataclasses.field(default_factory=list)  # the names of those that were never evaluated
    refused: list = dataclasses.field(default_factory=list)  # `<name>: <why>` of each arm that the launcher would not start
    make: list | None = None  # the command of the comparison that is still to be made

    @property
    def fails(self) -> dict | None:
        """The report that does not pass the arm that stands, or one that this was made over."""
        return self.verdict if self.due else None

    @property
    def chosen(self) -> arms.ArmSpec:
        """The arm to adopt: the one that stands, or the one that is gone back to while the gate must still pass it."""
        return (self.good or self.over) if self.due else self.arm

    def puts(self, arm: arms.ArmSpec) -> None:
        """`arm` goes among those that stood before: the one that stands when another takes its place, or another name of it."""
        if arm not in self.stood:
            self.stood.append(arm)
        if not self.over:
            self.sure = len(self.stood)

    def fell(self, arm: arms.ArmSpec) -> bool:
        """Whether a report does not pass one of those that stood before: it is not gone back to."""
        return any(_same(arm, other) for other in self.failed)

    def back(self, to: arms.ArmSpec) -> None:
        """What is gone back to is `to`, one of those that stood before, or the last one before it that no report failed: a report does not pass what came after it."""
        to = next((each for each in reversed(self.stood[:self.stood.index(to) + 1]) if not self.fell(each)), to)
        self.over = self.base = to
        self.good, self.sure = None, self.stood.index(to) + 1


# ------------------------------------------------------------------ the rules

class _Rules:
    """The rules of the phases, each a method `_<phase>` that takes the arguments of the line that `next` printed, over the files of one campaign as they are now."""

    def __init__(self, campaign: Campaign, config: dict, doc: dict):
        self.campaign, self.config, self.doc, self.slug = campaign, config, doc, campaign.state["slug"]
        self.root = os.environ.get(firemine_cli.ROOT_VARIABLE) or "/"
        self.context, self.model = campaign.state["invariants"]["context"], campaign.state["invariants"]["model"]
        self.read, self._launches = campaign._read_json, {}

    def _signed(self, text: str) -> str:
        return "%s (upgrade %s)" % (" ".join(text.split()), self.doc["id"])

    def _decide(self, phase: str, says: str) -> list[str]:
        return ["decide", self.slug, phase, self._signed(says)]

    def _skip(self, phase: str, why: str) -> list[str]:
        return ["skip", self.slug, phase, self._signed(why)]

    def _closed(self, phase: str) -> str:
        """What was written when a phase was closed; "" while it is open."""
        entry = self.campaign.state["phases"][phase]
        return {"done": entry["decision"], "skipped": entry["skip_reason"]}.get(entry["status"]) or ""

    def _by_hand(self, phase: str) -> bool:
        """Whether a person closed a phase, and no upgrade."""
        return bool(self._closed(phase)) and not SIGNED.search(self._closed(phase))

    @functools.cached_property
    def _word(self) -> float:
        """When a person closed the numerics, in seconds since 1970, by the journal of the campaign: he knew then what had been kept, and not what a loop or a comparison kept later. 0 when no person closed them."""
        if not self._by_hand("numerics"):
            return 0
        with open(os.path.join(self.campaign.dir, "DIARIO.md"), encoding="utf-8") as journal:
            closed = re.findall(r"^## (\S+) (?:skip|decision)\nnumerics: ", journal.read(), re.MULTILINE)
        return _seconds(closed[-1]) if closed else 0

    def _named(self, phase: str) -> str | None:
        """The arm that an upgrade named when it closed a phase."""
        found = NAMED.search(self._closed(phase))
        return found and found[1]

    def _left_out(self, what: str, why: str) -> str:
        """How the text of a decision ends when the remedy `what` left something out of this campaign: its names, and why."""
        names = used(self.doc, what, self.slug)
        return " (fuori: %s, %s)" % (choose._and(names), why) if names else ""

    # ---- intake

    def _intake(self, argv: list) -> list[str]:
        if argv[0] == "intake":
            return argv
        doc = self.read("intake.json")
        runs, blocked = [name for name, row in doc["engines"].items() if row["usable"]], _blocked(doc["engines"])
        others = [name for name, row in doc["engines"].items() if not row["supported"]]
        return self._decide("intake", "A %s token %s.%s%s" % (
            choose._number(self.context), "lo fanno andare %s, il launcher sceglierebbe %s" % (choose._and(runs), doc["choice"]) if runs else "non lo fa andare nessun motore",
            " Fermi: %s." % "; ".join(blocked) if blocked else "", " Non sono per l'architettura %s: %s." % (doc["model"]["arch"], choose._and(others)) if others else ""))

    # ---- quality

    def _duels(self) -> list[str]:
        """The finished duels that have the file of the campaign among their candidates, that of the upgrade first."""
        real, found = os.path.realpath(self.model), []
        for name in sorted(os.listdir(duel.duel_root()) if os.path.isdir(duel.duel_root()) else [], key=lambda name: (name != self.doc["duel"], name)):
            try:
                rows = quality._duel_rows(name, quality._read_duel(name))["rows"][1:]
            except (*quality.ERRORS, KeyError, TypeError):  # one that has not finished, or is older than what `quality` reads
                continue
            if real in [os.path.realpath(row["path"]) for row in rows]:
                found.append(name)
        return found

    def _his_words(self, report: dict | None) -> str | None:
        """What the user said of a model that refuses: the answer that he picked, else the words that a driver gave the report. None when he has not said that he wants it."""
        from overgear import upgrade  # here: it imports this module

        return upgrade.his_words(self.doc, self.model) or (report or {}).get("not_abliterated_ok")

    def _quality(self, argv: list) -> list[str]:
        counted, report = self.read(quality.QUALITY_DIR, quality.REFUSALS_FILE), self.read(quality.QUALITY_DIR, quality.REPORT_FILE)
        if counted is None:
            return ["refusals", self.slug]
        if counted.get("judge") != quality.JUDGE:
            return ["refusals", self.slug, "--rejudge"]
        duels, words = self._duels(), self._his_words(report)
        made_of = report and (report["refusals"], report["not_abliterated_ok"], [entry["name"] for entry in report["duels"]])
        if duels and (argv[0] == "quality" or made_of != (counted["refusals"], words, duels)):
            return ["quality", self.slug, *itertools.chain(*(("--duel", name) for name in duels)), *(["--not-abliterated-ok=" + words] if words else [])]
        refuses = "rifiuta %d richieste su %d" % (counted["refusals"], counted["prompts"])
        if not words and not quality.abliterated(self.model, self.config):
            from overgear import upgrade  # here: it imports this module

            raise upgrade.Ask("abliterated", "A questo modello non sono stati tolti i rifiuti: %s." % refuses, [("Usalo così com'è", {"abliterated": False})])
        if not words and counted["refusals"] > quality.REFUSALS_MAX:
            raise NextFile(counted["refusals"], counted["prompts"])
        row = (report or {}).get("campaign_row")
        if row is None or row["scored"] == "thoughts":
            raise choose.Unsettled("kl", "Il file %s, e nessun confronto finito dice quanto somiglia all'originale." % refuses if row is None else
                                   "Il file %s, e il confronto %s non ha potuto giudicare le sue risposte." % (refuses, row["duel"]))
        return self._decide("quality", "Il file %s (limite %d)%s. Nel confronto %s il suo KL20 è %s (%s) e sceglie la stessa parola dell'originale nel %s %% dei casi." % (
            refuses, quality.REFUSALS_MAX, ", e il proprietario lo vuole: «%s»" % words if words else "", row["duel"], choose._number(row["mean_kl20"], 5),
            " - ".join(choose._number(end, 5) for end in row["interval"]), choose._number(row["top1"], 1)))

    # ---- engines

    def _engines(self, argv: list) -> list[str]:
        report, rows = self.read("engines", "ENGINES.json"), self.read("intake.json")["engines"]
        if argv[0] == "engines" or report is None or {row["engine"]: (row["supported"], row["runnable"]) for row in report["rows"]} != {name: (row["supported"], row["runnable"]) for name, row in rows.items()}:
            return ["engines", self.slug]  # never made, or made from an intake that was made again since
        if enginecheck.outcome(report["rows"]) == enginecheck.NONE:
            raise Unread("no engine read the architecture %s when this intake was made, and one of them has moved since" % report["arch"])
        suited = [row for row in report["rows"] if row["supported"]]
        runs, blocked = [row for row in suited if rows[row["engine"]]["usable"]], "; ".join(_blocked(rows))
        if runs:
            return self._decide("engines", "Lo fanno andare %s.%s" % (choose._and(["%s (%s, versione %s)" % (row["engine"], row["family"], row["pin"][:12]) for row in runs]), " Fermi: %s." % blocked if blocked else ""))
        if any(not rows[row["engine"]]["problems"] for row in suited):
            return self._decide("engines", "Per ora lo ferma la memoria che era libera durante l'intake: %s. La misura di partenza giudica di nuovo, contando anche quella che il motore della chat lascia." % blocked)
        raise choose.Unsettled("engine", "I motori adatti a questo modello non si possono avviare: %s." % blocked, [row["engine"] for row in suited])

    # ---- drafters

    def _drafters(self, argv: list) -> list[str]:
        report = self.read("drafters", "DRAFTERS.json")
        if argv[0] == "drafters" or report is None:
            return ["drafters", self.slug]
        mtp, drafter = report["mtp"], report["dflash2"]["drafter"]
        if mtp["command"]:  # the list of the words that the head drafts: the report says that it is missing until it is made again
            return ["drafters" if os.path.exists(os.path.join(matrix.MTP_VOCAB_DIR, mtp["vocab_name"])) else "drafters-vocab", self.slug]
        if mtp["head"]:
            return self._decide("drafters", "Il modello ha la sua testa MTP e scrive le bozze da solo%s." % (": si prova anche %s" % drafter["path"] if drafter else ""))
        if drafter:
            return self._decide("drafters", "Il modello non ha una testa MTP: le bozze le fa %s (%s)." % (drafter["path"], choose._gb(drafter["bytes"])))
        own = set(choose.words(report["base"]))

        def beyond(named: dict) -> int:
            """How many words the name of a repository has that the model's has not."""
            return len(set(choose.words(named["repo"])) - own)

        # a search finds the name of the model in that of another size of its family too: `7B` in `17B`
        repos = sorted((repo for repo in report["published"] if own <= set(choose.words(repo["repo"]))), key=beyond)
        here = next((file["on_disk"] for repo in repos for file in repo["ggufs"] if file["on_disk"] and "dflash" in file["path"].lower()), None)
        if here:  # one is enough to know: it was brought, and another would be gigabytes for the same answer
            return self._decide("drafters", "Il modello non ha una testa MTP, e il launcher non usa il drafter pubblicato per lui che è sul disco, %s: %s. Scrive senza bozze." % (here, report["dflash2"]["problem"]))
        looked = "Il modello non ha una testa MTP, e sul disco non ha un drafter (%d repository di questo modello)" % len(repos)
        if not self.doc["asked"]["campaign"]:  # the step `drafter` of the upgrade looked before the files were chosen
            return self._decide("drafters", looked + ": scrive senza bozze.")
        published = {(repo["repo"], entry["quant"]): (repo, entry) for repo in repos for entry in repo["fetch"]}
        files = [{"repo": repo["repo"], "abliterated": find.is_abliterated(repo["repo"], [], {}), "quant": quant, "size": entry["size"], "path": path}
                 for (_, quant), (repo, entry) in published.items() for path in [file["path"] for file in repo["ggufs"] if file["size"] == entry["size"] and choose._word(quant) == file["quant"]][:1]]
        tries = [choose.drafter(list(near)) for _, near in itertools.groupby(files, key=beyond)]  # the one of the nearest name is the one that was made for this model
        item, says = next((found for found in tries if found[0]), choose.drafter([]))
        if item is None or any(rule["what"] == "drafter" for rule in self.doc["rules"]):  # nobody has one, or its download was refused
            return self._decide("drafters", "%s. %s" % (looked, says))
        if os.path.exists(find._local(self.config, item["repo"], item["path"])):  # it came after the report was made
            return ["drafters", self.slug]
        repo, entry = published[item["repo"], item["quant"]]
        command = shlex.split(entry["command"])[1:]
        listed = self.read(os.path.join(find.find_root(), command[1], find.FIND_FILE)) or {"repos": []}  # no file of the dossier: a path that is absolute is read where it is
        # a find with no `models` was made before `find` told which model each repository is: it is made again, because no file can be chosen from it (`choose.files`)
        return command if "models" in listed and item["repo"] in [each["id"] for each in listed["repos"]] else shlex.split(repo["find"])[1:]

    # ---- the larger steps of a prompt

    def _offloaded(self, engine: str) -> bool:
        """Whether the intake keeps experts in the RAM on this engine: the launcher then gives the start its larger steps by itself, from the moment that they are measured."""
        return bool(self.read("intake.json")["engines"].get(engine, {"config": {}})["config"].get("cpu_moe_layers"))

    def _steps(self, spec: arms.ArmSpec) -> list[str] | None:
        """The command that measures the larger steps of a start, None when there is nothing to measure, this build has said them, or its engine was asked in this campaign and did not say them."""
        if spec.engine in used(self.doc, "steps", self.slug) or not prompt_steps.needed(arms.arm_app(self.config, spec), spec):
            return None
        drafter = prompt_steps.drafter_asked(spec.options)
        return ["steps", spec.model_id, "--engine", spec.engine, "--context", str(spec.options["max_context"]), *(["--drafter", drafter] if drafter else [])]

    def _without_steps(self, engine: str, text: str) -> None:
        """What comes of a `steps` on `engine` that ended with exit code 1 and printed `text`: the rule `steps` leaves that engine without them. None when what stopped it stops every measurement (a power-off, another program, a
        clock limit, a card that does not answer): it is made again after that."""
        from overgear import remedies, upgrade, upgradeengines  # here: they import this module

        if upgrade.WENT_OFF in text or remedies.in_the_way(text) or upgrade.missing_limits() or upgradeengines.stuck(text, self.config):
            return None
        raise choose.Unsettled("steps", "%s: %s" % (engine, upgrade._end(text)), [engine])

    # ---- baseline

    def _baseline(self, argv: list) -> list[str]:
        """The larger steps of a start with experts in the RAM come before its first measurement. Measured later, they would change the start under what was measured of it, and `adopt` would refuse the series of the loop."""
        if argv[0] == "baseline":
            intake = self.read("intake.json")
            starts = [arms.ArmSpec(name=engine, model_id=intake["model"]["id"], engine=engine, options={"max_context": self.context}, extra_argv=[], env={}, workloads=[])
                      for engine, row in intake["engines"].items() if not row["problems"] and self._offloaded(engine)]
            return next(filter(None, map(self._steps, starts)), argv)
        unfinished = self._unfinished()
        if unfinished and not used(self.doc, "baseline", self.slug):  # an engine is not left out for one bad start
            raise choose.Unsettled("baseline", "La misura di partenza non è arrivata in fondo con %s." % choose._and(unfinished), unfinished)
        winner, challenger, says = self._winner()
        if challenger is None:
            return self._decide("baseline", says)
        again = self._compared("baseline" + AGAIN, winner, challenger)
        if again.missing:
            return ["series", "new", self.slug, again.missing, "--abba", self._write(winner.name, winner), self._write(challenger.name, challenger), "--workloads", "u2,u5"]
        return self._decide("baseline", "%s %s Si parte da %s." % (says, again.says, self._measured.name))

    def _unfinished(self) -> list[str]:
        """The arms of the sweep that did not come to their end, those that `choose.baseline_winner` leaves out."""
        swept = (self.read("series", "baseline", "RESULT.json") or {"arms": {}})["arms"]
        return [name for name, arm in swept.items()
                if not name.endswith(choose.SAMPLED) and (arm["failed"] or not all((arm["summary"].get(cell) or {}).get("median") for cell in stats.PRIMARY_WORKLOADS))]

    def _winner(self) -> tuple[arms.ArmSpec, arms.ArmSpec | None, str]:
        """`choose.baseline_winner` with the arms of the sweep."""
        result, plan = self.read("series", "baseline", "RESULT.json"), self.read("series", "baseline", "SERIES.json")
        if result is None or plan is None:
            raise choose.Unsettled("baseline", "Di questa campagna manca la misura di partenza.")
        winner, challenger, says = choose.baseline_winner(result)
        specs = {arm["name"]: _spec(arm) for arm in plan["arms"]}
        return specs[winner], specs.get(challenger), says

    def _compared(self, sid: str, old: arms.ArmSpec, new: arms.ArmSpec) -> _Comparison:
        """The comparison `sid` of two arms. One that was not evaluated, or was given up, is made once more under another name; after that it has no verdict and nothing is to be made. A series of such a name that compared
        other arms says nothing of these, and is passed over."""
        found, tries = _Comparison(None, ""), 0
        for name in (sid + AGAIN * times for times in itertools.count()):
            plan, result = self.read("series", name, "SERIES.json"), self.read("series", name, "RESULT.json")
            if plan is None:
                return dataclasses.replace(found, missing=name)
            sides = _sides(plan)
            if not sides or not _same(sides[0], old) or not _same(sides[1], new):
                continue
            kept, says = _kept(result)
            found, tries = _Comparison(kept, "%s: %s" % (name, says)), tries + 1
            if kept is not None or tries == 2:
                return found

    # ---- the arm that stands

    def _write(self, name: str, spec: arms.ArmSpec) -> str:
        """The file of an arm, as the commands take it: without its workloads, which are theirs. What is there and is not this arm stays, because the commands of a driver's journal name it: the arm goes to a name that is
        free (`base-u4.json`)."""
        own, wanted = "%s-%s" % (name, self.doc["id"]), numerics.PLACEHOLDER_WORKLOADS
        for each in itertools.chain((name, own), ("%s-%d" % (own, number) for number in itertools.count(2))):
            path = os.path.join(self.campaign.dir, ARMS_DIR, each + ".json")
            if not os.path.lexists(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
                fsio.write_json(path, {key: value for key, value in dataclasses.asdict(spec).items() if key != "workloads"})
                return path
            with contextlib.suppress(series.SeriesError):  # what no command reads is not this arm
                if series.spec_file(path, wanted) == dataclasses.replace(spec, workloads=wanted):
                    return path

    def _file(self, spec: arms.ArmSpec) -> str:
        """The file of an arm of the campaign: `base.json` for the one that its phases started from."""
        return self._write("base" if spec == self._first else spec.name, spec)

    @functools.cached_property
    def _measured(self) -> arms.ArmSpec:
        """The arm that the baseline chose: the winner of its sweep, or the one with no word there (`choose.baseline_winner`) that was faster than it when the two were measured again. The start of the loop of `improve` when a person skipped the baseline."""
        loop = upgrademeasure.loop_of(self.campaign) if self.campaign.phase_status("baseline") == "skipped" else None
        if loop:
            return _spec(loop["start"]["arm"])
        winner, challenger, _ = self._winner()
        return challenger if challenger and self._compared("baseline" + AGAIN, winner, challenger).kept else winner

    @functools.cached_property
    def _improved(self) -> tuple[dict | None, str]:
        """(IMPROVE.json, when its loop kept an arm since the start that it has now, ""); (None, why) when that arm cannot be installed: the hours of the phases after it would be spent on one that `adopt` refuses."""
        loop = upgrademeasure.loop_of(self.campaign)
        if not loop or not _won(loop):
            return None, ""
        spec, report = _spec(loop["base"]["arm"]), self._decided_report()
        what = self._unadoptable(spec)
        why = ("un avvio con %s non si installa" % what if what else
               "è di %s, e la misura di partenza ha scelto %s: nessuno li ha confrontati" % (spec.engine, self._measured.engine) if spec.engine != self._measured.engine else
               "la verifica delle risposte è chiusa, e non lo ha giudicato" if report and not self._names(loop) & {*report["arms"], report["base_name"]} else "")
        return (None, "L'avvio tenuto da improve resta fuori: %s." % why) if why else (loop, "")

    def _decided_report(self) -> dict | None:
        """NUMERICS.json of a phase that a person decided: `adopt` takes from it only the arms that this names. None for any other phase, and for one that the engine's own check judged."""
        return self.read(numerics.NUMERICS_DIR, "NUMERICS.json") if self.campaign.phase_status("numerics") == "done" and self._by_hand("numerics") else None

    def _names(self, loop: dict) -> set:
        """The names of the arms that a loop led to: the winner of each round, and what was kept over the arm that it stands at."""
        over = [_spec(loop["base"]["arm"])]
        for _, old, new, result, _ in self._comparisons():
            if _kept(result)[0] and any(_same(old, each) for each in over):
                over.append(new)
        return {each.name for each in over} | {turn["winner"]["arm"]["name"] for turn in _won(loop)}

    def _unadoptable(self, spec: arms.ArmSpec) -> str:
        """What of an arm `adopt` refuses: a build of its own, say. And a file of this campaign's directory, where no start of the model may look for it for ever."""
        said = choose._said(dataclasses.asdict(spec))
        words = [*said["extra_args"], *said["options"].values(), *said["env"].values(), *said["patch"].values()]
        return ", ".join([field for field in adopt.NOT_ADOPTABLE if getattr(spec, field)] + [word for word in words if str(word).startswith(os.path.join(self.campaign.dir, ""))])

    @functools.cached_property
    def _first(self) -> arms.ArmSpec:
        """The arm that the phases after the baseline start from, with the name by which `adopt` finds its figures: that of the series of the loop that judged it, or the one that it has in the sweep."""
        loop = self._improved[0]
        return _spec(loop["base"]["arm"]) if loop else self._measured

    def _takes(self, found: _Standing, new: arms.ArmSpec, at: float, alters: bool, passed: bool = False, base: arms.ArmSpec | None = None) -> None:
        """`new`, which was kept at the time `at`, stands in place of the arm that stood. `alters` is whether its change can change the answers, `passed` whether these were then found as good as those of the arm before it,
        and `base` that arm with what cannot, when it is another one than the last. Two changes that passed, each over the arm before it, say nothing of the two together: the whole of them is judged."""
        if new.engine == ncnumerics.ENGINE:  # its own check judges the arm that is adopted, whole
            found.before.append(found.arm)
            found.arm = new
            return
        self._hears(found, at)
        before, fails = found.base or found.arm, found.fails
        found.puts(found.arm)
        if fails:
            found.failed.append(found.arm)
        if alters:  # in a phase that a person closed nothing is judged any more: what is made over an arm that does not pass does not pass either
            found.due, found.over, found.verdict = found.due or found.over is not None or not passed, found.over or found.arm, fails if self._word else None
        if found.over:
            found.base = base or (before if alters else choose._laid(before, choose._over(dataclasses.asdict(new), dataclasses.asdict(found.arm))))
        found.arm = new
        sure, between = [*found.stood[:found.sure], *filter(None, (found.base,))], [] if fails else found.stood[found.sure:][::-1]
        verdict = self._verdict(new, sure, between if self._word else [])
        if self._word and verdict and not verdict["gate"]["pass"]:  # of two that it does not pass over, a person has the one that stood last
            verdict = self._verdict(new, [], between) or verdict
        if verdict:
            found.verdict, found.due = verdict, not verdict["gate"]["pass"]
            if found.due and not found.over:  # the same bits were promised, and they are not
                found.back(verdict["base"])
        elif not self._word and self._verdict(new, [], between):  # it does not pass over an arm in between, which says nothing of the whole: that is judged
            found.due, found.verdict = True, None
        if found.verdict and not found.due:
            found.good = new

    def _hears(self, found: _Standing, at: float = math.inf) -> None:
        """The word of a person who closed the numerics, looked at once: before the first change that was kept after it, at the time `at`, or when all of them were read. He knew all that had been kept by then and took it as it is,
        so what comes later begins from it. Not what a report does not pass: of that he has the arm that it was judged against."""
        if found.heard or at <= self._word:
            return
        found.heard = True
        if not found.fails:
            found.due, found.over, found.base, found.good, found.verdict, found.sure = False, None, None, None, None, len(found.stood)
        elif found.fails["base"] in found.stood[found.sure:] and not found.fell(found.fails["base"]):
            found.back(found.fails["base"])

    def _start(self, left: list) -> _Standing:
        """The first arm, with what its answers ask of the gate. That of the baseline has nothing to show. The proofs of a loop say nothing of its start, which is judged by what led to it: the comparisons of a driver
        (`left`), or nothing that is here when he gave it to the loop. Then each winner is judged by the loop's own rule (`improve._llama_numbers`): the proof of one change of the arithmetic is enough, and of two the
        distance from the start is nobody's figure."""
        found, loop = _Standing(self._measured), self._improved[0]
        if loop is None:
            return found
        start, led = _spec(loop["start"]["arm"]), list(left)
        self._walk(found, led, start)
        if self._starts_as(found.arm, start):
            left[:] = led
            found.puts(start)  # by the name that the loop gives it, which a gate of all that it kept has too
        else:  # no comparison that is here leads to it, and those that were read are of the arms that stood before it
            found = _Standing(self._measured)
            self._takes(found, start, _seconds(loop["rounds"][loop["start_rounds"]]["started"]), _alters(start, self._measured))
        for turn in _won(loop) if start.engine != ncnumerics.ENGINE else []:
            self._hears(found, _seconds(turn["ended"]))
            proof, before, new = improve._judged(turn)["proof"], found.base or found.arm, _spec(turn["winner"]["arm"])
            plain, bitwise, classes = improve.Loop._sides(turn, turn["winner"]["cures"], before, before)
            passed = proof is not None and proof["says"] == improve.PASSED
            # the same bits that were promised and could not be compared: the gate says it, when the reference tool has a word for the change, and else the class does
            unsure = classes == [improve.BITWISE] and proof is not None and not passed and self._wordless(plain, new) is None
            self._takes(found, new, _seconds(turn["ended"]), unsure or improve.ROUNDING in classes, passed, plain if unsure else bitwise)
            found.proof = "; ".join(filter(None, (found.proof, proof and proof["sentence"])))
        if start.engine == ncnumerics.ENGINE and not self._starts_as(found.arm, self._first):
            found.before.append(found.arm)
        found.arm = self._first
        return found

    def _starts_as(self, one: arms.ArmSpec, other: arms.ArmSpec) -> bool:
        """`_same`, of what the launcher's configuration does not hold of each: a loop writes its start without it."""
        return _same(improve._plain(one, self.config), improve._plain(other, self.config))

    def _comparisons(self) -> list[tuple]:
        """(name, old arm, new arm, RESULT.json or None, when it ended) of each comparison since the phase `confirm` began, the first that ended first: a driver's, and those of `choose.confirm_steps`. One without a result was
        given up. The series of a loop are not among them: what it kept is in IMPROVE.json."""
        entry, found = self.campaign.state["phases"]["confirm"], []
        for sid in self.campaign._series_ids() if "series_before" in entry else []:
            plan = None if sid in entry["series_before"] or sid.startswith("improve-") else self.read("series", sid, "SERIES.json")
            ends = [path for path in (os.path.join(self.campaign.dir, "series", sid, name) for name in ("RESULT.json", DROPPED)) if os.path.isfile(path)]
            sides = _sides(plan) if plan else []
            if sides and ends:
                found.append((os.stat(ends[0]).st_mtime_ns, sid, *sides, self.read("series", sid, "RESULT.json")))
        return [(*each[1:], each[0] // 10**9) for each in sorted(found, key=lambda each: each[:2])]

    def _walk(self, found: _Standing, left: list, until: arms.ArmSpec | None = None) -> None:
        """Go over the comparisons of the list `left` that were made over the arm that stands, the first one first, and on over what each kept: to the last of them, or to the arm `until`. Those that were read leave it."""
        while until is None or not self._starts_as(found.arm, until):
            place = next((number for number, each in enumerate(left) if _same(each[1], found.arm)), None)
            if place is None:
                return
            sid, old, new, result, ended = left.pop(place)
            if old.name != found.arm.name:
                found.puts(old)
            (kept, says), step, more = _kept(result), sid.split(AGAIN)[0], self._unadoptable(new)
            found.said.append("%s: %s%s" % (sid, says, " Un avvio con %s non si installa." % more if kept and more else ""))
            if step in STEPS and new.name == step:
                found.made.setdefault(step, []).append((kept, old, new))
            elif kept is False:
                found.lost.append((old, new))
            if kept and not more:
                found.kept.append(result)
                self._takes(found, new, ended, _alters(new, old))

    def _standing(self) -> _Standing:
        """The arm that stands once every comparison that there is was read. While `confirm` is open, `make` is the command of the next one (`_compose`). Once an upgrade has closed it, SettleError when the comparisons lead to
        another arm than the one that it went on with: the files say two things, and a person has to look at them. After that an arm that its engine's own check did not pass, which a remedy left out, gives way to the one before it."""
        left = self._comparisons()
        found = self._start(left)
        self._walk(found, left)
        self._hears(found)
        found.aside = [sid for sid, _, _, result, _ in left if _kept(result)[0]]
        found.unjudged = [step for step, tries in found.made.items() if all(kept is None for kept, _, _ in tries)]
        if self.campaign.phase_status("confirm") in ("pending", "running"):
            self._compose(found)
        elif self._named("confirm") not in (None, found.arm.name):
            raise SettleError("the comparisons of campaign %s lead to the arm %s, and the decision of confirm goes on with %s: look at what was measured since" % (self.slug, found.arm.name, self._named("confirm")))
        else:
            while found.before and found.arm.name in used(self.doc, "numerics", self.slug):
                found.arm = found.before.pop()
        return found

    def _compose(self, found: _Standing) -> None:
        """The command of the next comparison, the first of `choose.confirm_steps` that has no verdict yet, in `found.make`; what the launcher would not start is passed over, and said. A step is over when its arm was kept,
        or that of its largest gain, and when both were not; one that was not evaluated is made once more."""
        report = self._screened()
        ran, drafters = self._ran(report) if report else {}, self._drafting()
        judged = [step for step in STEPS if any(kept for each in (step, step + "-best") for kept, _, _ in found.made.get(each, []))]
        while steps := choose.confirm_steps(report, ran, drafters, found.arm, self._applies(found.arm) if report else None, env=self._variables(found.arm.engine), judged=judged):
            step = steps[0]
            for each in filter(None, (step, step["best"])):
                sid, tries = each["sid"], found.made.get(each["sid"], [])
                if any(kept is False for kept, _, _ in tries) or len(tries) > 1 or any(_same(old, found.arm) and _same(new, each["arm"]) for old, new in found.lost):
                    continue
                spec = next((new for _, old, new in tries if _same(old, found.arm)), each["arm"])
                problem = self._problem(spec)
                if problem is None:
                    name = next(name for name in (sid + AGAIN * times for times in itertools.count()) if not os.path.isdir(os.path.join(self.campaign.dir, "series", name)))
                    found.make = ["confirm", self.slug, name, "--old", self._file(found.arm), "--new", self._file(spec), "--workloads", ",".join(workloads.confirm_set(self.context))]
                    return
                found.refused.append("%s: %s" % (sid, problem))
            judged.append(step["sid"])

    def _problem(self, spec: arms.ArmSpec) -> str | None:
        """Why the first hold would refuse to start an arm (`phases.check_arms`), None when it would not."""
        try:
            phases.check_arms(self.config, [spec], self.root, self.campaign)
        except phases.PhaseError as why:
            return str(why)
        return None

    # ---- profile

    def _profile(self, argv: list) -> list[str]:
        """The loop of the upgrade profiled the engine before anything was kept, and its first round has the costs: the phase would measure them once more."""
        costs = upgrademeasure.costs(upgrademeasure.loop_of(self.campaign)) if argv[0] == "profile" and upgrademeasure.searched(self.doc) else []
        if costs:
            return self._skip("profile", "I costi più grandi di un passo su %s, prima di ogni cambio: %s. Che cosa è stato provato per ognuno è in improve/IMPROVE.md." % (self._first.engine, "; ".join(costs)))
        if argv[0] == "profile":
            return ["profile", self.slug, "--arm", self._file(self._first)]
        report = self.read("profile", "PROFILE.json")
        costs = _costs(report)
        return self._decide("profile", "I costi più grandi di un passo su %s: %s. Valgono le proporzioni: i registri rallentano il motore." % (report["engine"], "; ".join(costs)) if costs else
                            "I registri di %s non hanno un passo da cui leggere i costi." % report["engine"])

    # ---- screen

    def _screen(self, argv: list) -> list[str]:
        if argv[0] == "screen" and "--again" not in argv:
            steps = None if self._offloaded(self._first.engine) else self._steps(self._first)  # what the knob `short_ubatch` tries is measured of each model
            return steps or self._first_screen()
        if argv[0] == "screen":
            if not (self.read("screen", "SCREEN.json") or {}).get("next_arms"):  # a person set the phase back and did not say for which values
                return ["screen-report", self.slug]
            self._survivors()  # a contradiction comes before more values
            wanted = [item["knob"] for item in self._screened()["next_arms"]]
            if wanted:
                word = next(letter for letter in string.ascii_lowercase if not os.path.isdir(os.path.join(self.campaign.dir, "series", "screen-" + letter)))
                planned = {**self.read(*screens.CANDIDATES_FILE.split("/"))["base"], "name": self._first.name, "workloads": []}
                return ["screen", self.slug, "--base", self._write("base", _spec(planned)), "--again", word, "--knobs", ",".join(wanted)]
        return self._decide("screen", self._survivors()[1])

    def _first_screen(self) -> list[str]:
        tried = upgrademeasure.touched(upgrademeasure.loop_of(self.campaign), self._first.engine) if upgrademeasure.searched(self.doc) else []
        return ["screen", self.slug, "--base", self._file(self._first), *(["--without", ",".join(tried)] if tried else [])]

    def _screened(self) -> dict | None:
        """SCREEN.json without the knobs that a remedy left out of it, None while there is none."""
        report, out = self.read("screen", "SCREEN.json"), used(self.doc, "contradiction", self.slug)
        return report and {**report, **{key: [entry for entry in report.get(key) or [] if entry["knob"] not in out] for key in ("arms", "next_arms")}}

    def _ran(self, report: dict) -> dict:
        """The arms that the series of a screen ran, by name: `base1` is that of the first one."""
        plans = [self.read("series", sid, "SERIES.json") for sid in report.get("series") or ["screen"]]
        return {arm["name"]: arm for plan in reversed(plans) for arm in plan["arms"]}

    def _survivors(self) -> tuple[list, str]:
        report, first = self._screened(), self._first
        found, says = choose.survivors(report, self._ran(report), self._drafting(), first, self._applies(first), env=self._variables(first.engine))
        return found, says + self._left_out("contradiction", "di cui la prova dice il contrario del catalogo")

    def _drafting(self) -> dict:
        """DRAFTERS.json; what the header of the model says of it when its phase was skipped."""
        return self.read("drafters", "DRAFTERS.json") or {"mtp": {"head": self.read("intake.json")["model"]["mtp"]}, "arms": []}

    def _variables(self, engine: str) -> dict:
        """The variables that the launcher's configuration gives an engine."""
        return functools.reduce(lambda node, key: node.get(key) or {}, (*arms.config_path(engine), "env"), self.config)

    def _applies(self, spec: arms.ArmSpec) -> Callable[[str], bool]:
        """Whether a knob of the catalog applies to an arm: by the row that the screen judged its knobs on, with the options of the arm. The launcher can give another now, because a row follows the memory that is free."""
        planned, intake = self.read(*screens.CANDIDATES_FILE.split("/")), self.read("intake.json")
        catalog = {found["id"]: found for found in knobs.load(spec.engine)} if spec.engine == planned["base"]["engine"] and spec.engine in knobs.ENGINES else {}
        row = {**planned["row"], **{option: value for option, value in spec.options.items() if value is not None}}
        return lambda knob: knob in catalog and knobs.applicable(catalog[knob], spec.engine, intake, row) is None

    # ---- confirm

    def _confirm(self, argv: list) -> list[str]:
        found, alone = self._standing(), self._improved[1]
        if found.make:
            return found.make
        if argv[0] == "confirm":  # nothing was compared: the phase never started
            return self._skip("confirm", ". ".join(filter(None, ("no survivor that the launcher would start: %s" % "; ".join(found.refused) if found.refused else "no survivor", alone))))
        return self._decide("confirm", " ".join(filter(None, (*found.said, "Non si possono avviare: %s." % "; ".join(found.refused) if found.refused else "",
                                                              "Hanno giudicato un altro avvio, e non contano: %s." % ", ".join(found.aside) if found.aside else "", alone, "Si va avanti con %s." % found.arm.name))))

    # ---- numerics

    def _numerics(self, argv: list) -> list[str]:
        found, out = self._standing(), self._left_out("numerics", "che la verifica delle risposte non ha approvato")
        if found.arm.engine == ncnumerics.ENGINE:
            return self._own_record(argv, found, out)
        unjudged = found.due and not found.verdict
        if unjudged and found.arm.name not in used(self.doc, "numerics", self.slug):
            return self._gate(found, numerics.NUMERICS_DIR if argv[0] != "decide" else "%s-%s" % (numerics.NUMERICS_DIR, self.doc["id"]))  # the phase has its report already, of other arms
        spec = found.chosen
        if unjudged:
            says = "Le risposte di %s non sono state giudicate. Resta fuori %s: si installa %s." % (found.arm.name, _changes(found.arm, spec), spec.name)
        elif found.due:
            says = "La verifica non passa: %s. %s. Resta fuori %s: si installa %s." % ("; ".join(found.verdict["gate"]["reasons"]), found.verdict["says"], _changes(found.arm, spec), spec.name)
        elif found.verdict:
            says = "La verifica passa. %s. Si installa %s." % (found.verdict["says"], spec.name)
        else:
            says = found.proof or ("no survivor" if found.arm == self._first else "every change that was kept leaves the answers as they are: its class is bitwise, or the target verifies every draft")
        # `adopt` takes from a phase that is done only an arm that its report judged: a driver can have judged another one there, and a trial is no report of the phase
        return (self._decide if argv[0] == "decide" and found.verdict and spec.name in found.verdict["names"] else self._skip)("numerics", says)

    def _gate(self, found: _Standing, name: str) -> list[str]:
        """The command that judges the answers of the arm that stands: against `over`, or against `base` where the reference tool has no word for the rest of what they differ in. `name` is that of the measurement. One that was
        planned goes on from its files, and one that has its report, and is asked for again, would say nothing of this arm the second time either."""
        base, why = found.over, self._wordless(found.over, found.arm)
        if why:
            base, why = found.base, self._wordless(found.base, found.arm)
        if why:
            raise choose.Unsettled("numerics", "Niente può confrontare le risposte di %s con quelle di %s: %s." % (found.arm.name, found.over.name, why), [found.arm.name])
        if base is not found.over or base.name == found.arm.name:
            base = dataclasses.replace(base, name=found.arm.name + BASE)
        command = ["numerics", self.slug, "--base", self._file(base), "--arm", self._file(found.arm)]
        if name != numerics.NUMERICS_DIR:
            if os.path.isfile(numerics.report_files(self.campaign, name)[0]):
                raise choose.Unsettled("numerics", "La verifica delle risposte non ha giudicato %s, che è l'avvio da installare, nemmeno in %s." % (found.arm.name, name), [found.arm.name])
            planned = os.path.isfile(os.path.join(numerics.numerics_dir(self.campaign, name), numerics.PLAN_FILE))
            command = shlex.split(numerics._continue_command(self.slug, name))[1:] if planned else [*command, "--name", name]
        return (self._tool(found.arm.engine) if found.arm.engine in trees.LLAMA_ENGINES else None) or command

    def _entries(self, base: arms.ArmSpec, spec: arms.ArmSpec) -> tuple[dict, dict]:
        """What a PLAN.json of the numerics holds of two arms (`numerics.write_plan`). NumericsError for what the reference tool has no word for, and for an engine that none judges."""
        if base.engine == numerics.STRATA_ENGINE:
            numerics.check_pcie_mode(base, spec)
            return tuple({"spec": dataclasses.asdict(each)} for each in (base, spec))
        if base.engine not in trees.LLAMA_ENGINES or spec.engine != base.engine:
            raise numerics.NumericsError(numerics.NO_FOLLOW % spec.engine)
        old, new = (self._launch(each) for each in (base, spec))
        return numerics._plan_entry(base, old, old), numerics._plan_entry(spec, new, old)

    def _launch(self, spec: arms.ArmSpec) -> dict:
        """The launch of an arm as it would be made now, planned once: that reads the header of the model and the state of the machine, and an arm is looked at against each of those that stood before it."""
        if repr(spec) not in self._launches:
            self._launches[repr(spec)] = arms.plan_launch(spec, os.path.join(numerics.numerics_dir(self.campaign), "arms", spec.name), self.config, self.root, self.campaign.state["invariants"], memory=False)
        return self._launches[repr(spec)]

    def _wordless(self, base: arms.ArmSpec, spec: arms.ArmSpec) -> str | None:
        """Why the reference tool cannot compare an arm with another, None when it can."""
        try:
            self._entries(base, spec)
        except (numerics.NumericsError, phases.PhaseError, arms.ArmError) as why:
            return str(why)
        return None

    def _verdict(self, arm: arms.ArmSpec, sure: list, between: list) -> dict | None:
        """What a report of the numerics says of `arm` against one of the arms `sure`, or that it does not pass against one of those `between`: `{"gate": its part of NUMERICS.json, "base": which of them, "says": the figures,
        "names": the arms of the report that it is about, none for a trial}`. That of the phase, else the newest of the trials (`numerics-...`). A trial with limits of its own (`numerics --rule`) says nothing of those of the
        project; those that the phase was given are its verdict, and said. The names in a report are its own, so the arms are known by what they start.

        A command line of llama.cpp follows the memory that is free, which his chat takes and gives back between a plan and its decision. Two arms that have in a report the names which `_gate` gives them, or those that they had
        in a comparison, are those two when the one has over the other what it has now: in the reports that `_gate` asks for, and in any that does not pass."""
        names, pairs = [name for name in os.listdir(self.campaign.dir) if numerics.NAME_PATTERN.fullmatch(name) and os.path.isfile(numerics.report_files(self.campaign, name)[0])], []
        for number, base in enumerate([*sure, *between] if names else []):
            with contextlib.suppress(numerics.NumericsError, phases.PhaseError, arms.ArmError):  # the tool has no word for what they differ in: no report is of the two
                pairs.append((base, number < len(sure), *self._entries(base, arm)))
        for name in sorted(names, key=lambda name: (name != numerics.NUMERICS_DIR, -os.stat(numerics.report_files(self.campaign, name)[0]).st_mtime_ns)):
            plan, report, phase = self.read(name, numerics.PLAN_FILE), self.read(name, "NUMERICS.json"), name == numerics.NUMERICS_DIR
            limits = report.get("limits_changed")
            for entry, (base, whole, old, new) in itertools.product(plan["arms"], pairs if phase or not limits else []):
                gate, called = report["arms"].get(entry["name"]), (plan["base"]["name"], entry["name"])
                if not gate or gate["pass"] and not whole:
                    continue
                known = called in ((base.name, arm.name), (arm.name + BASE, arm.name)) and "args" in new and _change(plan["base"], entry) == _change(old, new) and (GATES.fullmatch(name) or not gate["pass"])
                if known or [_started(plan["base"]), _started(entry)] == [_started(old), _started(new)]:
                    says = _figures(entry["name"], plan["base"]["name"], gate) + (", con altri limiti, " + overgear_rules.describe(limits["rules"]) if limits else "")
                    return {"gate": gate, "base": base, "says": says, "names": called if phase else ()}
        return None

    def _tool(self, engine: str) -> list[str] | None:
        """The command that builds the program that scores the answers of `engine`; None when it is there. A bump leaves it out of date, and a campaign that was taken up may never have had it."""
        try:
            numerics.check_tool(engine)
        except numerics.NumericsError:
            return shlex.split(numerics._commands(engine)[1])
        return None

    def _own_record(self, argv: list, found: _Standing, out: str) -> list[str]:
        """strata-nemochonk's own check, which judges the whole arm that will be adopted: `adopt` refuses the engine without its record, and takes only one that `ncnumerics.require` clears. The same is asked here, and what it
        says against the record is the reason why this is made again. Not what it says of the command line: that follows the memory that his chat holds now, and `adopt` asks with the card free (`_set_back`). `out` says which arms it did not
        pass before this one."""
        arm = found.arm
        command = ["ncnumerics", self.slug, "--arm", self._file(arm)]

        def missing() -> list[str] | None:
            return self._tool(ncnumerics.reference_engine(self.config, self.read("intake.json")["model"]["arch"]))

        if argv[0] != "decide":
            mark = self.campaign.state["phases"]["numerics"].get("reopened")
            return missing() or [*command, *(["--again", mark["why"]] if mark else [])]
        path = ncnumerics.record_path(self.campaign.dir)
        try:
            ncnumerics.require(self.campaign, self.config, ncnumerics.start_arm(self.config, arm), root=self.root)
        except ncnumerics.NcNumericsError as error:
            why = str(error)
            if path in why and NOT_PASSED not in why and OF_NOW not in why:
                return missing() or [*command, "--again", self._once("%s: %s" % (arm.name, why) if out else why)]  # each arm that is gone back to has a record of its own
        record = ncnumerics.read_record(path)
        said = ncnumerics.figures_sentence(record)
        if not record["passed"]:
            raise choose.Unsettled("numerics", "La verifica del motore su %s, fatta il %s, non passa: %s." % (arm.name, record["made"], said), [arm.name] if found.before else [])
        return self._decide("numerics", "La verifica del motore su %s passa: %s.%s" % (arm.name, said, out))

    def _once(self, why: str) -> str:
        """The reason for which the engine's own check is made again, from a sentence of `ncnumerics.require`. An upgrade makes it again once for each: the journal of the campaign has the reason by then. Each time is a load of
        the whole model and an hour of the card, and a second one for the same reason says that something else is wrong. What was tried before he pressed `Riprova` is worth another try."""
        said = self._signed(why.partition(REMADE)[0].rstrip(" :;"))
        pressed = max((_seconds(given["at"]) for given in self.doc["answered"] if given["what"] == "failed"), default=0)
        with open(os.path.join(self.campaign.dir, "DIARIO.md"), encoding="utf-8") as journal:
            entries = [(_seconds(found[1]), found[2]) for found in re.finditer(r"^## (\S+) [^\n]*\n(.*?)(?=^## |\Z)", journal.read(), re.MULTILINE | re.DOTALL)]
            # what is in its brackets, a command line for one, can be another each time
            if any(said.partition(" (")[0] in line and line.rstrip().endswith(self._signed("")) for at, text in entries if at > pressed for line in text.splitlines()):
                raise choose.Unsettled("numerics", "Rifatta per lo stesso motivo, e rifiutata ancora: %s" % said)
        return said

    def _set_back(self, text: str) -> list[str] | None:
        """What comes of an `adopt` that refused the record of the engine's own check with `text`: the phase of the numerics is set back, and its command makes the record again for that reason. Its figures are not a reason,
        and what a person skipped is not set back. None when it refused something else."""
        why = next((line.removeprefix("overgear: ") for line in text.splitlines() if ncnumerics.record_path(self.campaign.dir) in line), None)
        if why is None:
            return None
        if NOT_PASSED in why or self.campaign.phase_status("numerics") != "done":
            raise choose.Unsettled("numerics", why)
        return ["reopen", self.slug, "numerics", self._once(why)]

    # ---- adopt

    def _adopt(self, argv: list) -> list[str]:
        if argv[0] == "decide":  # it is adopted, and the machine went off before `adopt` closed its phase
            done = self.read("adopt", "ADOPT.json")
            return self._decide("adopt", "Installato %s su %s, commit %s." % (done["arm"]["name"], done["arm"]["engine"], done["commit"]))
        chosen = self._chosen()
        upgrademeasure.keep(self.campaign)
        return ["adopt", self.slug, "--arm", self._file(chosen)]

    def _chosen(self) -> arms.ArmSpec:
        """The arm to adopt: the one that stands; the one that is gone back to when the gate did not pass it, or nobody judged it. What the decision about the numerics names is what is adopted: SettleError when it is neither."""
        found, named = self._standing(), self._named("numerics")
        if named is None:
            return self._reported(found)
        for each in filter(None, (found.chosen, found.arm, found.over)):
            if each.name == named:
                return each
        raise SettleError("the comparisons of campaign %s lead to the arm %s, and the decision of numerics installs %s: look at what was measured since" % (self.slug, found.chosen.name, named))

    def _reported(self, found: _Standing) -> arms.ArmSpec:
        """The arm to adopt, by the name that it has in the report of the numerics when a person decided them: `adopt` takes from such a phase only what its report names. When this one is not there, the last one before it that is,
        and passed there and in every other report (`told` says what stays out). An arm is known by what it starts, and `adopt` itself is asked, because a plan does not say all of that (a thread count). One whose name the report has and whose command line is
        another now is handed over: his chat can hold the memory that this follows, and `adopt` compares the two with the card free. SettleError when there is none."""
        report = self._decided_report()
        if report is None or found.arm.engine == ncnumerics.ENGINE:
            return found.chosen
        plan = self.read(numerics.NUMERICS_DIR, numerics.PLAN_FILE)
        there = [plan["base"], *(entry for entry in plan["arms"] if report["arms"][entry["name"]]["pass"])]
        for each in (found.chosen, *(each for each in reversed(found.stood[:found.sure]) if not found.fell(each))):
            for entry in there:
                named = dataclasses.replace(each, name=entry["name"])
                with contextlib.suppress(numerics.NumericsError, phases.PhaseError, arms.ArmError, adopt.AdoptError):
                    if _started(self._entries(named, named)[1]) == _started(entry):
                        adopt._numerics_text(self.campaign, named, adopt._plan_start(ncnumerics.start_arm(self.config, named), self.config, self.root, self.campaign.state["invariants"]))
                        return named
            if each.name in [entry["name"] for entry in there]:
                return each
        raise SettleError("a person decided the numerics of campaign %s with a report of %s, and neither %s nor an arm that stood before it passed there: set the phase back and judge it" % (
            self.slug, ", ".join([plan["base"]["name"], *report["arms"]]), found.chosen.name))


def _blocked(rows: dict) -> list[str]:
    """`<engine>: <why>` of each engine of intake.json that suits the model and cannot run it at the context of the campaign."""
    return ["%s: %s" % (name, (row["problems"] + row["memory_problems"])[0]) for name, row in rows.items() if row["supported"] and not row["usable"]]


def _costs(report: dict) -> list[str]:
    """The three largest costs of a step in PROFILE.json, each with its share or its time."""
    if "llama" in report:
        return ["%s %s %%" % (entry["name"], choose._number(entry["share"] * 100, 1)) for entry in (report["llama"]["decode"] or {"top": []})["top"][:3]]
    if "strata" in report:
        return ["%s %s %s ms" % (entry["kind"], entry["name"], choose._number(entry["ms"], 1)) for entry in sorted(report["strata"]["stages"], key=lambda entry: -entry["ms"])[:3]]
    step = report["nemochonk"]["step"]
    return ["%s %s ms" % (name, choose._number(took, 1)) for name, took in sorted(step["parts"].items(), key=lambda part: -part[1])[:3]] if step else []


# ------------------------------------------------------------------ what the user reads

def _speed(arm: dict, cells: list | tuple) -> float:
    """The tok/s of an arm over some workloads together, as the choice of an engine counts them, from its figure of each."""
    return statistics.geometric_mean([arm[cell] for cell in cells])


def told(campaign: Campaign, config: dict, doc: dict, phase: str) -> tuple[str, list[tuple[str, str]]]:
    """(what came of a phase that is closed, in the words of somebody who is no programmer; the rules that decided in his place, for the report, each `(what, says)`). Of one that a person closed it says that and no more: the
    files of the phase need not be there, nor hold what he decided on."""
    rules, skipped = _Rules(campaign, config, doc), campaign.state["phases"][phase]["status"] == "skipped"
    if rules._by_hand(phase) and (skipped or phase != "adopt"):  # `adopt` closes its phase itself, in words of its own
        return "Saltato a mano" if skipped else "Deciso a mano", []
    if phase == "intake":
        runs = sum(row["usable"] for row in rules.read("intake.json")["engines"].values())
        return ("Letto: %s" % ("un motore lo può far andare" if runs == 1 else "%d motori lo possono far andare" % runs if runs else "per ora nessun motore lo può far andare")), []
    if phase == "quality":
        counted, report = rules.read(quality.QUALITY_DIR, quality.REFUSALS_FILE), rules.read(quality.QUALITY_DIR, quality.REPORT_FILE)
        if skipped:
            return "Rifiuta %d richieste su %d; quanto è lontano dall'originale non è misurato" % (counted["refusals"], counted["prompts"]), []
        return "Rifiuta %d richieste su 100; sceglie la stessa parola dell'originale nel %s %% dei casi" % (report["refusals"], choose._number(report["campaign_row"]["top1"], 1)), []
    if phase == "engines":
        runs = [name for name, row in rules.read("intake.json")["engines"].items() if row["usable"]]
        return ("Lo fa andare %s" % choose._and(runs) if runs else "Manca memoria libera: provo lo stesso, chiudendo prima la chat"), []
    if phase == "drafters":
        report = rules._drafting()
        return "Sa già scrivere in fretta da solo" if report["mtp"]["head"] else "Ho il file che lo fa scrivere più in fretta" if report["dflash2"]["drafter"] else "Nessun file lo fa scrivere più in fretta", []
    if phase == "baseline":
        winner, challenger, _ = rules._winner()
        start = rules._measured
        swept = rules.read("series", "baseline", "RESULT.json")["arms"]
        summary, again = swept[start.name]["summary"], []
        if challenger:
            why = "era stato misurato con il PC occupato" if swept[challenger.name]["disturbed"] else "aveva una parte della memoria nella RAM invece che sulla scheda"
            again.append(("baseline", "%s %s: l'ho misurato di nuovo contro %s, e resta %s." % (challenger.name, why, winner.name, start.name)))
        if twice := rules._unfinished():
            again.append(("baseline", "La misura di partenza non è riuscita nemmeno la seconda volta con %s: ne faccio a meno." % choose._and(twice)))
        return "Parte da %s token al secondo con %s" % (choose._number(_speed({cell: found["median"] for cell, found in summary.items()}, stats.PRIMARY_WORKLOADS), 1), start.engine), again
    if phase == "profile":
        return "Questo motore non dice dove va il tempo" if skipped and not upgrademeasure.searched(doc) else "Ho visto dove va il tempo", []
    if phase == "screen":
        if skipped:
            return "Non ci sono impostazioni da provare", []
        tried, good = len(rules.read("screen", "SCREEN.json")["arms"]), len(rules._survivors()[0])
        return "Provate %d impostazioni: %s" % (tried, "nessuna lo rende più veloce" if not good else "una da confermare" if good == 1 else "%d da confermare" % good), []
    if phase == "adopt":
        done, found = rules.read("adopt", "ADOPT.json"), rules._standing()
        speed = next((each["decode_tok_s"] for each in done["calibration"]["engines"] if each["engine"] == done["start"]["engine"]), None)
        left = [("improve", "Un avvio più veloce trovato prima non si può installare: resta fuori.")] if rules._improved[1] else []
        by_hand = rules._by_hand("numerics")  # what an upgrade closed was said of its phase
        beside = _changes(found.chosen, dataclasses.replace(found.chosen, **{key: done["arm"][key] for key in ("engine", "options", "config_patch")})) if by_hand else ""
        if found.due and (by_hand or not found.fails) and not used(doc, "numerics", rules.slug):  # what a remedy left out was said by it
            left.append(("numerics", CHANGED if found.fails else "Nessuno ha controllato le risposte di un'impostazione più veloce: resta com'era."))
        if beside:
            left.append(("numerics", "Un'impostazione più veloce (%s) resta fuori: il controllo delle risposte è stato chiuso a mano e non la comprende." % beside))
        return "Installato con %s%s" % (done["start"]["engine"], ": %s token al secondo" % choose._number(speed, 1) if speed else ""), left
    found = rules._standing()
    if phase == "confirm":
        again = [("confirm", "Una misura non è riuscita nemmeno la seconda volta: quell'impostazione resta com'era.")] if found.unjudged else []
        if not found.kept:
            return "Niente da confermare" if skipped else "Alla seconda misura nessuna lo rende più veloce", again
        first, last = ({cell: screens._side(sides[side]) for cell, sides in result["compare"][0].items() if cell in stats.PRIMARY_WORKLOADS} for result, side in ((found.kept[0], "old"), (found.kept[-1], "new")))
        both = [cell for cell in first if first[cell] and last.get(cell)]
        if not both:  # a driver compared what only another workload shows
            return "Confermate", again
        old, new = _speed(first, both), _speed(last, both)
        return "Confermate: da %s a %s token al secondo (%s)" % (choose._number(old, 1), choose._number(new, 1), choose._percent((new - old) / old * 100)), again
    if used(doc, "numerics", rules.slug):
        return "Parte con le impostazioni di prima: quelle più veloci non hanno superato il controllo", []
    if rules._chosen() != found.arm:
        return "Un'impostazione cambiava le risposte: non la uso", [("numerics", CHANGED)]
    return "Nessun cambio tocca le risposte" if skipped and not found.verdict and not found.proof else "Le risposte non cambiano", []

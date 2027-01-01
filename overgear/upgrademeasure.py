"""`upgrademeasure`: the two steps of an upgrade that measure what no rule knows: `memory`, what a model holds of the card, before its files are chosen, and `improve`, the loop that looks for more speed,
before its engine is profiled. Both are steps of `overgear.upgrade.Runner`, which every function here that acts takes as `runner`: what they do goes through its hands, and what they find is in its record.

**The memory** (`memory`). The launcher counts a token of context by a formula for each kind of header, and an architecture that never started here has none that anybody checked. So a file of the model is started before the
files to compare are chosen (`memfit`): one that is downloaded for it is the smallest of `choose.MIN_BITS` or more, and the original does when the card holds it. The figures are in the record (`memory`), and `Runner._fits` counts
with them. When he named no context, the longest that held stands among those that are tried (`contexts`). The step `files` measures a model of an architecture that is known as well, once, before it says that nothing fits
(`look_again`). A file that no engine loads is no question: the upgrade waits for an engine, and no build is asked twice.

The starts are of a registered model, so `memfit` registers its file. When it is not the one that is installed, the entry leaves the registry (`hand_over`, `leave`): what is registered is in use, and no question would offer to
delete it.

**The search** (`search`). `improve` runs on the arm that the baseline chose for `INSTALL_LOOP_MINUTES` in all, over any number of runs, and `overgear.settle` goes on from the arm that it stands at. How a run ended is read from
`improve/IMPROVE.json`. A search that breaks, or whose time is up, never costs the install: the fastest arm found so far is good.

`adopt` moves the start of the loop to what it adopted, and then nobody can read from it what the install had found. So `settle` keeps the document as it was in `improve/INSTALL.json` (`keep`), and `loop_of` gives that one from
then on. The rest here reads it: the costs that take the place of the profile (`costs`), the knobs that the screen need not try again (`touched`), the gain that he reads (`gain`)."""

from __future__ import annotations

import json
import math
import os
import re

from firemine import classify
from overgear import arms, campaign, changes, choose, clues, find, findings, fsio, improve, knobs, memfit, paths, phases, powerlog, trees, workloads

INSTALL_LOOP_MINUTES = 240
INSTALL_FILE = ("improve", "INSTALL.json")
KNOWN, OTHER_ENGINE, FORMULA = "La memoria di questa architettura è già misurata.", "Di questo motore la memoria si sa già.", "La memoria che serve non si è potuta misurare: vale il calcolo."
NO_ENGINE = "Aspetto che esca un motore che sappia farlo funzionare."
SPENT = "Il tempo di questa ricerca è finito: tengo il più veloce trovato finora."
BROKEN = "La ricerca di velocità si è interrotta per un errore del programma: tengo il più veloce trovato finora."
FASTER, SAME = "Più veloce del %s %% di come era all'inizio delle misure.", "Nessuna differenza misurata: resta com'è."
CODE = ("u5", workloads.DEFAULT_BRAIN_WORKLOAD, *workloads.BRAIN_WORKLOAD.values())  # the workloads that write code: his prompt, and the coding sessions
READS = "read "  # what the names of the parts of a prompt's chunk begin with
_FILE = re.compile(r"^file: (.+/%s)$" % re.escape(memfit.FILE), re.MULTILINE)


# ------------------------------------------------------------------ the memory

def _suited(runner, arch_descriptor: dict) -> list[str]:
    """The engines of llama.cpp that are built and read the model, in the order of `trees.LLAMA_ENGINES`."""
    rows, built = phases._language_rows(runner.app.decide(arch_descriptor, runner.app.decision_hardware())), runner.app.builds()
    return [name for name in trees.LLAMA_ENGINES if name in rows and rows[name]["supported"] and built.get(name)]


def _other_family(runner, engine: str, arch: str) -> str | None:
    """The first engine of another family than that of `engine` whose build reads the architecture by its own list: the same source fails in the same way, whatever it is built for."""
    built = runner.app.builds()
    return next((name for name, (family, _) in trees.LLAMA_ENGINES.items() if family != trees.LLAMA_ENGINES[engine][0] and built.get(name) and arch in (runner.app.adapters[name].architectures() or ())), None)


def _smallest(items: list, moe: bool = True) -> dict | None:
    """Of the files that this machine holds the smallest of `choose.MIN_BITS` or more, else the largest below."""
    held = [item for item in items if re.search(r"\d", item["quant"]) and (item["fit"] == "card" or item["fit"] == "card+ram" and moe)]
    good = [item for item in held if choose.bits(item["quant"]) >= choose.MIN_BITS]
    return min(good, key=lambda item: item["size"]) if good else max(held, key=lambda item: item["size"], default=None)


def to_download(runner) -> list[dict]:
    """The file that would be downloaded to measure the memory, alone in a list, counted before anything is: whether the architecture is known is said by the header of the original, which is not here. [] when the original
    would do, and for a file that he named."""
    asked, original = runner.doc["asked"], runner._references()[:1]
    if asked["path"] or asked["large"] or original and original[0]["fit"] == "card":
        return []
    return [item for item in (_smallest(runner._offered()),) if item]


def _tries(runner, engine: str, descriptor: dict) -> list[tuple]:
    """What is measured, in order, each `(the path of a file or its item in the finds, the engine)`: a file on the engine; the same on an engine of another family; the next larger file of another repository."""
    asked, path = runner.doc["asked"], runner.doc["reference"]["path"]
    other, size = _other_family(runner, engine, descriptor["arch"]), descriptor["bytes"]["files"]
    if asked["path"]:
        path, size = asked["path"], runner._descriptor(asked["path"])["bytes"]["files"]
    first, files = path if path and find.fit(size, *find.machine_bytes(runner.config)) == "card" else None, []
    if not asked["path"]:
        files = runner._usable(runner._offered())
        first = first or _smallest(files, descriptor["moe"])
    if first is None:
        return []
    if isinstance(first, dict):
        size, repo = first["size"], first["repo"]
    else:
        repo = None
    others = [item for item in files if item["repo"] != repo]
    second = _smallest([item for item in others if item["size"] > size], descriptor["moe"]) or _smallest(others, descriptor["moe"])
    return [(first, engine), *([(first, other)] if other else []), *([(second, engine)] if second else [])]


def _record(runner) -> dict:
    """What the record holds of the measurement. A model, or a drafter beside it, that is another one now is measured again."""
    found, about = runner.doc.get("memory"), [runner.doc["model"], (runner.doc["drafter"] or {}).get("path")]
    if not found or found["about"] != about:
        found = runner.doc["memory"] = {"about": about, "engine": None, "path": None, "figures": None, "why": None, "failed": (found or {}).get("failed", []), "entries": (found or {}).get("entries", [])}
    return found


def _memfit(runner, words: list) -> dict | str:
    """MEMFIT.json of a `memfit`, or the words with which the command refused. UpgradeError when something was in its way that will not be there later."""
    from overgear import remedies, upgrade  # here: they import this module

    upgrade._need_the_limits()  # without one the start is refused, and that says nothing of the model
    code, text = runner._command(["memfit", *words])
    written = _FILE.search(text)
    if written:
        with open(written[1], encoding="utf-8") as stream:
            return json.load(stream)
    if code != 1 or upgrade.WENT_OFF in text or remedies.in_the_way(text):
        raise upgrade.UpgradeError("memfit %s: exit code %d\n%s" % (" ".join(words), code, upgrade._end(text)))
    return upgrade._end(text)


def _measure(runner, engine: str, descriptor: dict) -> dict | None:
    """Measure the model, and keep in the record what came of it; its figures, None when the formula stands. `Waits` for an engine when none loads a file of it."""
    from overgear import upgrade  # here: it imports this module

    found, failed = _record(runner), False
    for what, on in _tries(runner, engine, descriptor):
        path = what
        if isinstance(what, dict):
            runner._use(what)
            try:
                path = runner._fetch(what)
                runner._descriptor(path)
            except (upgrade._Refused, classify.Rejection) as why:
                runner.doc["refused"].append(choose._place(what))
                runner.dossier.journal("memory", "%s: %s" % (choose._place(what), why))
                continue
        tried = {"path": path, "engine": on, "build": arms._binary_sha256(runner.app.adapters[on])}
        if tried in found["failed"]:  # another start of the same build says the same
            failed = True
            continue
        if path not in found["entries"] and phases._registered(runner.app.registry, path) is None:
            found["entries"].append(path)
            runner._write()  # before the command: it registers the file, and a runner that is killed there must know whose entry it is
        contexts = choose.contexts(descriptor["params"].get("max_position_embeddings"), runner.doc["asked"]["context"])
        done = _memfit(runner, [path, "--engine", on, *("--context=%d" % context for context in contexts)])
        if isinstance(done, dict) and done["figures"]:
            found.update(engine=on, path=path, figures=done["figures"], why=None)
            runner._write()
            return done["figures"]
        why = done if isinstance(done, str) else done["why"]
        runner.dossier.journal("memory", "%s on %s: %s" % (path, on, why))
        if not failed and (isinstance(done, str) or done["loads"]):  # it is the measurement that could not be made, and no engine that fails
            found["why"] = why
            break
        failed = True
        found["failed"].append(tried)
        runner._write()
    if failed:
        raise upgrade.Waits("engine", NO_ENGINE)
    found["why"] = found["why"] or "no file of the model could be measured"
    runner._rule("memory", FORMULA)
    runner._write()
    return None


def memory(runner) -> str:
    """The step `memory`: what he reads of it."""
    found, descriptor = _record(runner), runner._model()
    if not found["figures"]:
        engines = _suited(runner, descriptor)
        if not engines:
            return OTHER_ENGINE
        if memfit.needed(runner.app.registry.list(), descriptor, engines[0]) is None:
            return KNOWN
        if runner.doc["asked"]["large"] or not _measure(runner, engines[0], descriptor):  # a file that does not stay in the memory has nothing to measure there
            return FORMULA
    return "Misurata: ci sta con %s token di contesto" % choose._number(found["figures"]["holds"]["context"])


def look_again(runner) -> bool:
    """Whether there are figures now that were not when nothing fitted: the formula may count too much. Once for a model, and not for one that was measured before."""
    found, descriptor = _record(runner), runner._model()
    if found["figures"] or found["why"] or runner.doc["asked"]["large"]:
        return False
    engines = _suited(runner, descriptor)
    if not engines or memfit.needed([], descriptor, engines[0]) is None or not _tries(runner, engines[0], descriptor) or engines[0] in runner.app.registry.measured(descriptor.get("id")):
        return False
    return bool(_measure(runner, engines[0], descriptor))


def figures(runner) -> dict | None:
    """`{engine: figures}` as `App.decide` takes it, None when nothing was measured: the registry's own say it then. Those of another model, which he named before this one, are none."""
    found = runner.doc.get("memory")
    return {found["engine"]: found["figures"]} if found and found["figures"] and found["about"][0] == runner.doc["model"] else None


def contexts(runner, tried: list) -> list[int]:
    """The contexts to try, with the longest that held in its place among them when he named none."""
    measured = figures(runner)
    if measured is None or runner.doc["asked"]["context"]:
        return tried
    return sorted({*tried, *(min(found["holds"]["context"], tried[0]) for found in measured.values())}, reverse=True)


def hand_over(runner, path: str) -> None:
    """The file `path` is the one to install: it is registered, as the intake of its campaign does, with the figures of the file that was measured for it."""
    found = runner.doc.get("memory")
    if not found:
        return
    if found["figures"]:
        registry = runner.app.registry
        entry = memfit._entry(registry, path)
        if found["engine"] not in registry.measured(entry["id"]):
            registry.set_measured(entry["id"], found["engine"], found["figures"])
    found["entries"] = [each for each in found["entries"] if os.path.realpath(each) != os.path.realpath(path)]
    leave(runner)


def leave(runner) -> None:
    """Take out of the registry the files that were registered to be measured, and are not installed."""
    found = runner.doc.get("memory")
    if not found or not found["entries"]:
        return
    for entry in runner.app.registry.list():
        if os.path.realpath(entry["path"]) in map(os.path.realpath, found["entries"]) and not (entry.get("options") or {}).get("start"):
            runner.app.registry.remove(entry["id"])
    found["entries"] = []
    runner._write()


def settle_clues(runner, met: list) -> list[dict]:
    """Of the open clues that stop a new campaign, those that still do once the memory of the models that raised them was measured (the kind `memory-prediction`)."""
    looked = False
    for clue in met:
        engine = clue["key"].split(":")[1] if clue["kind"] == "memory-prediction" else None
        for slug in clue["seen"] if engine in trees.LLAMA_ENGINES else []:
            try:
                model = campaign.Campaign.open(paths.campaign_root(), slug).state["invariants"]["model"]
                entry = phases._registered(runner.app.registry, model)
            except (campaign.CampaignError, phases.PhaseError):
                continue
            if entry is None or engine in runner.app.registry.measured(entry["id"]):
                continue
            done = _memfit(runner, [entry["id"], "--engine", engine])
            if isinstance(done, str) or not done["figures"]:
                runner.dossier.journal("memory", "%s on %s: %s" % (entry["id"], engine, done if isinstance(done, str) else done["why"]))
                continue
            runner._done(["clues", "check", slug])
            looked = True
    if not looked:
        return met
    left = {clue["id"]: clue for clue in clues.open_clues(clues.register_path(), blocking_only=True)}
    return [left[clue["id"]] for clue in met if clue["id"] in left]


# ------------------------------------------------------------------ the search

def has_table(engine: str) -> bool:
    """Whether the loop can work on an engine: it needs a table of findings."""
    try:
        return bool(findings.load_table(engine))
    except findings.FindingsError:
        return False


def searches(runner, made: campaign.Campaign) -> bool:
    """Whether the loop is what comes next in the campaign: its baseline is decided, nothing was profiled yet, and the engine has a table of findings."""
    from overgear import settle  # here: it imports this module

    if made.phase_status("profile") != "pending" or made.phase_status("baseline") not in ("done", "skipped"):
        return False
    try:
        return has_table(settle._Rules(made, runner.config, runner.doc)._first.engine)
    except choose.Unsettled:  # the phase says it
        return False


def _next(runner, made: campaign.Campaign) -> list[str] | None:
    """The command that goes on with the search, None when it is over. UpgradeError when the machine went off with it."""
    from overgear import settle, upgrade  # here: they import this module

    slug, loop, rules = made.state["slug"], loop_of(made), settle._Rules(made, runner.config, runner.doc)
    if loop is None or loop["engine"] != rules._measured.engine:
        return ["improve", slug, "--base", rules._file(rules._measured), "--budget-minutes", str(INSTALL_LOOP_MINUTES)]
    runs = loop["runs"]
    last, left = runs[-1] if runs else {}, math.ceil(INSTALL_LOOP_MINUTES - sum(run.get("spent_s", 0) for run in runs if run.get("ended")) / 60)
    if last.get("finished"):
        return None
    if last.get("stopped"):
        if not powerlog.standing()["pending"]:
            return None
        if not os.environ.get(powerlog.ENV_FLAG):  # his word lets the next hold go
            raise upgrade.UpgradeError("%s while the search ran: %s" % (upgrade.WENT_OFF, last["why"]))
    if left <= 0:
        runner._rule("improve", SPENT)
        return None
    return ["improve", slug, "--budget-minutes", str(left)]


def search(runner) -> str:
    """The step `improve`: what he reads of it. One that fails is made once more (`Runner._fell`), and then the install goes on without the rest of it."""
    from overgear import remedies, upgrade  # here: they import this module

    made, last = runner._opened(), None
    try:
        while True:
            job = made.running_job()
            if job:
                runner._ended(made, job)
                continue
            argv = _next(runner, made)
            if argv is None:
                break
            if argv == last:
                raise upgrade.UpgradeError("%s: it ended well, and nothing came of it: %s" % (" ".join(argv), (loop_of(made) or {"runs": []})["runs"][-1:]))
            upgrade._need_the_limits()
            runner._carry_out(made, argv)
            last = argv
    except upgrade.UpgradeError as error:
        runner.searches += 1
        if runner.searches < 2 or upgrade.WENT_OFF in str(error) or remedies.in_the_way(str(error)):
            raise
        runner.dossier.journal("improve", str(error))
        runner._rule("improve", BROKEN)
    loop = loop_of(made)
    if not loop or not improve.won(loop):
        return "Nessun cambio lo rende più veloce"
    more = gain(loop)
    return "Più veloce del %s %%" % choose._number(more, 1) if more else "Trovato un avvio più veloce"


# ------------------------------------------------------------------ what the loop found

def loop_of(made: campaign.Campaign) -> dict | None:
    """The loop of the campaign as the install left it: `improve/INSTALL.json` once `adopt` moved the start of IMPROVE.json to what it adopted, else that one. None when there is none."""
    loop = improve.load(improve._directory(made))
    if loop and made.phase_status("adopt") != "pending" and str(loop["start"]["from"]).startswith(improve.ADOPTED):
        return made._read_json(*INSTALL_FILE) or loop
    return loop


def keep(made: campaign.Campaign) -> None:
    """Keep the loop as it is before the adoption that moves its start."""
    loop = improve.load(improve._directory(made))
    if loop and not str(loop["start"]["from"]).startswith(improve.ADOPTED):
        fsio.write_json(os.path.join(made.dir, *INSTALL_FILE), loop)


def searched(doc: dict) -> bool:
    """Whether the upgrade of the record `doc` made its search."""
    return any(step["name"] == "improve" and step["state"] == "done" for step in doc["steps"])


def costs(loop: dict | None) -> list[str]:
    """The three largest parts of a step in the first round of the loop, each with its time; [] when that has no profile."""
    parts = next((turn["parts"] for turn in loop["rounds"] if turn.get("parts")), []) if loop else []
    largest = sorted((part for part in parts if part["ms"] and not part["part"].startswith(READS)), key=lambda part: -part["ms"])[:3]
    return ["%s %s ms" % (part["part"], choose._number(part["ms"], 1)) for part in largest]


def touched(loop: dict | None, engine: str) -> list[str]:
    """The knobs of the engine that were tried with the loop: every value of theirs sets something that a cure set in a try. One that has a value without any of it says something new: a floor on the drafts' probability is
    a knob of its own, and one of its values has a number of drafts too."""
    tried = {name for turn in (loop["rounds"] if loop else []) if turn.get("base", {}).get("arm", {}).get("engine", engine) == engine
             for entry in turn["plan"] or [] for each in entry["tries"] for name in changes.choices(improve._laid(entry, each["value"]))}
    return [knob["id"] for knob in (knobs.load(engine) if engine in knobs.ENGINES else []) if all(tried & sets(value["change"], engine).keys() for value in knobs.every_value(knob))]


def sets(change: dict, engine: str) -> dict:
    """What a value of a knob chooses, by the names of `changes.choices`."""
    return choose._choices(choose._said({"options": {}, "extra_argv": [], "env": {}, "config_patch": None, **knobs._substitute(change, engine), "engine": engine}))


def gain(loop: dict, kept: int | None = None) -> float | None:
    """How many percent the winners of the loop (the first `kept`) made it faster, one over the other: on the coding sessions, on `u5` where they were not judged. None when one of them was judged on neither, or that is no gain."""
    whole, reader = 1.0, improve.Loop("", loop, None)
    for turn in improve.won(loop)[:kept]:
        sid = reader._as_judged(turn)["arm"]["name"]
        change = next(each["change_pct"] for each in [*turn["series"], *(check for each in loop["rounds"] for check in each["base_checks"])] if each["sid"] == sid)
        moved = next((change[cell] for cell in sorted(change, key=lambda cell: cell == "u5") if cell in CODE and change[cell] is not None), None)
        if moved is None:
            return None
        whole *= 1 + moved / 100
    return (whole - 1) * 100 if round((whole - 1) * 100, 1) > 0 else None


def said_gain(loop: dict | None, adopted: dict) -> str | None:
    """The sentence of the report on what the search gave the arm `adopted` (its fields in ADOPT.json). It can be one that stood before the last winner, when the check of the answers went back to it."""
    if not loop:
        return None

    def start(arm: dict) -> list:
        return [arm.get(field) or None for field in ("engine", "options", "config_patch")]

    won = improve.won(loop)
    places = [number for number, arm in enumerate([loop["start"]["arm"], *(turn["winner"]["arm"] for turn in won)]) if start(arm) == start(adopted)]
    if not won:
        return SAME if places else None  # what the screen found over the start says its own
    if places == [0]:
        return None
    more = gain(loop, places[-1] if places else None)
    return FASTER % choose._number(more, 1) if more else None

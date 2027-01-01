"""The written rules that settle in an upgrade what a programmer would be asked.

`overgear.settle` decides the phases of a campaign. What it leaves open has a row of `REMEDIES` here, by its word (`choose.Unsettled`): a function of the runner, its campaign and what was raised. It changes one thing
and returns, and the phase is looked at again; or it raises what is left after it, a wait (`upgrade.Waits`) or a question (`upgrade.Ask`). What it decided and what it left out are in `rules` of the record, and the
user's report has them under `## Decisioni`.

A rule is used once for one thing: the build of a family, the arms of a baseline, a knob, an arm. `remedies` of the record says for what (`settle.used`), so that a runner that was killed does not begin again and `settle`
leaves out what it finds there. A rule that ends in a wait or in the question `failed` forgets it first: on the next day, or when he presses `Riprova`, it is worth another try.

No rule shortens the context, and none takes a slower start because it is the safer one: what comes next is another engine, another file at the same context, or the start that stood before.

The steps before the campaign use three of them too: `keep_the_record` and `keep_the_changes`, because `adopt` and `bump adopt` commit whole files, and `build_the_missing`, because an engine that is not there reads no
model.
"""

from __future__ import annotations

import collections
import contextlib
import itertools
import os
import re
from collections.abc import Callable

from firemine import gguf
# `upgrade` imports this module too: each of the two names the other in its functions alone.
from overgear import adopt, arms, bumpdocs, bumpfile, choose, cookbook, find, fsio, launcher, phases, quality, scout, series, settle, trees, upgrade, upgradelarge

NOT_BUILT = "engine_not_built"  # the warning of an engine's row in the launcher's matrix
SAFE_BUILD = "source scripts/build-place.sh"  # the line of a build script that makes the engine beside the one in use, and changes its name last
ASIDE = "failed-%d"  # beside the arms of a series: what those that are made once more left the first time
# What the commands say when another measurement, or another engine on the card, is in their way: it ends by itself (tests/overgear/test_remedies.py holds the words equal to theirs).
_MEASURE = re.compile(r"is not adopted while |is being (?:run|made|adopted(?: or undone)?) by another process|the GPU is reserved by |another build script runs ")
# The launcher's own answer while somebody else has the card: a command asks it again for `launcher.BUSY_WAIT_S`, an hour, and then fails with that.
_CARD = re.compile(r"card not free after |is in use by process |launcher answered \d+ (?:%s): |" % "|".join((*launcher.BUSY_CODES, "media_running", "calibration_running")) + re.escape(settle.BUSY))


def in_the_way(text: str) -> tuple[str, str] | None:
    """What was in the way of a step that ended with `text`: (what he reads while it is waited for, what he reads of it afterwards). None for a step that failed."""
    if _CARD.search(text):
        return "Aspetto che la scheda video si liberi", "Ho aspettato che la scheda video si liberasse."
    return ("Aspetto che il PC finisca un altro lavoro", "Ho aspettato che il PC finisse un altro lavoro.") if _MEASURE.search(text) else None


# ------------------------------------------------------------------ once

def _use(runner: upgrade.Runner, what: str, about: str, slug: str | None = None) -> None:
    """Write that the rule `what` was used for `about`, of the campaign `slug` when it is of one (`settle.used` reads it). It is the last thing that a rule does: one that was cut before it is used again."""
    runner.doc["remedies"].append({"what": what, "slug": slug, "about": about})
    runner._write()


def forget(runner: upgrade.Runner, what: str, slug: str | None = None) -> None:
    """The rule begins anew when the upgrade goes on. The question or the wait that follows writes the record."""
    runner.doc["remedies"] = [each for each in runner.doc["remedies"] if (each["what"], each["slug"]) != (what, slug)]


def _failed(runner: upgrade.Runner, says: str, why: str) -> upgrade.Ask:
    return upgrade.Ask("failed", says, [("Riprova", {})], step=runner.step, why=why)


# ------------------------------------------------------------------ the files of the repository

def keep_the_record(runner: upgrade.Runner) -> None:
    """Commit what overgear wrote of its last campaigns and nobody committed: `adopt` refuses beside it, hours later. While another process adopts a model it is left alone: that adoption commits it itself."""
    adopting = runner._adoption()  # asked first: one that begins after this line has its whole calibration before it writes anything
    changed = [path for path in (adopt.RECORD_FILE, cookbook.RECIPES_DIR) if runner._changed("--", path)]
    if changed and adopting:
        runner.dossier.journal("record", "%s left as they are: %s" % (", ".join(changed), adopting))
    elif changed:
        _keep(runner, changed, "docs: what overgear measured (overgear upgrade %s)" % runner.doc["id"])
        runner._rule("record", "Ho messo al sicuro gli appunti delle ultime misure, che non erano ancora salvati.")


def keep_the_changes(runner: upgrade.Runner) -> None:
    """Commit, after the record, what else was changed in the tracked files that a bump takes whole (`bumpdocs.MENTION_SPEC`), in a commit of its own: whoever wrote it finds it there, and nothing of it goes with the work of
    the bump. What git does not track and what is staged of other files stay as they are. While another process adopts a model, or another bump is between its first change and its commit, what is changed is theirs to commit:
    the step looks again, or the upgrade waits."""
    if runner._changed("--untracked-files=no", "--", *bumpdocs.MENTION_SPEC):
        adopting, moving = runner._adoption(), _another_bump(runner)
        if adopting:
            raise upgrade.UpgradeError(adopting)
        if moving:
            raise upgrade.Waits("bump", "Aspetto che sia finito il passaggio di un motore a un'altra versione (%s)." % moving)
    keep_the_record(runner)
    known, differ = (adopt._git(trees.REPO_ROOT, *words, "-z", "--", *bumpdocs.MENTION_SPEC).stdout.split("\0") for words in (["ls-files"], ["diff", "HEAD", "--name-only", "--no-renames"]))
    changed = [path for path in differ if path and (path in known or not os.path.lexists(os.path.join(trees.REPO_ROOT, path)))]
    if changed:
        _keep(runner, changed, "chore(overgear): keep the changes found before upgrade %s" % runner.doc["id"])
        runner._rule("record", "Ho messo al sicuro le modifiche che c'erano in %d file del programma." % len(changed), names=changed)
    if runner._changed("--untracked-files=no", "--", *bumpdocs.MENTION_SPEC):  # staged, and not what is there: a commit of the file would lose it, and `bump adopt` would refuse beside it after hours of measuring
        raise _half_done(runner, "what is staged of some files is not what is in them")


def _another_bump(runner: upgrade.Runner) -> str | None:
    """A bump that is not this upgrade's and whose changes lie in the repository with no commit yet: its adoption, or its undo, has begun and is not committed."""
    root, own = bumpfile.bumps_root(), (runner.doc["bump"] or {}).get("id")
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        with contextlib.suppress(bumpfile.BumpError):  # what is no bump, or cannot be read
            data = bumpfile.load(name)
            if name != own and (data["state"] in ("adopting", "undoing") or data["state"] == "adopted" and not data["adopt"]["commit"]):
                return name
    return None


def _keep(runner: upgrade.Runner, files: list, subject: str) -> None:
    """One commit of these files alone. git is asked first whether it takes one: in the middle of a merge it does not, and `adopt._commit` would then take out of the merge what is staged of them. A git that somebody else
    runs at this moment is no such thing: the commit fails, and the step is made again."""
    said = adopt._git(trees.REPO_ROOT, "commit", "--dry-run", "--no-verify", "--", *files, check=False)
    if said.returncode == 128 and "index.lock" not in said.stderr:  # 1: there is nothing that it tracks, and `_commit` adds it
        raise _half_done(runner, said.stderr)
    gone = [path for path in files if not os.path.lexists(os.path.join(trees.REPO_ROOT, path))]
    with runner.watch.uncut():  # a git that is cut leaves its lock in his repository, and no commit goes in after it
        if gone:
            adopt._git(trees.REPO_ROOT, "reset", "-q", "--", *gone, check=False)  # `_commit` adds each file, and `git add` knows none that `git rm` took away
        runner.dossier.journal("record", adopt._commit(trees.REPO_ROOT, files, subject))


def _half_done(runner: upgrade.Runner, why: str) -> upgrade.Ask:
    """What git cannot keep without taking something from whoever left it so: that person has to end it."""
    runner.dossier.journal("record", why)
    return _failed(runner, "Nella cartella di firemine c'è un lavoro lasciato a metà: finché resta così non posso mettere al sicuro le modifiche che ci sono.", "record")


# ------------------------------------------------------------------ an engine that is not built

def build_the_missing(runner: upgrade.Runner, rows: dict) -> None:
    """Build the engines that suit the model and are not there, by their `rows` of the launcher's matrix: the script of each family runs once in an upgrade, with no option, as a bump runs it. Which script is the family's
    own (`trees.FAMILIES`), never what a sentence of the row names. An engine that is not there after that is left out, as every engine that is not built is."""
    missing = collections.defaultdict(list)
    for name, row in rows.items():
        if row["supported"] and NOT_BUILT in [warning["code"] for warning in row["warnings"]]:
            missing[scout.engine_family(name)].append(name)
    for family, names in missing.items():
        if family not in settle.used(runner.doc, "engine"):
            _build(runner, family, names)


def _build(runner: upgrade.Runner, family: str, names: list) -> None:
    script = trees._family(family).build_script
    if _keeps_what_works(script):
        with series.gpu_lock(runner.note, "overgear upgrade %s build %s" % (runner.doc["id"], family)):  # nothing is measured beside a build, and no engine is replaced under a measurement
            runner._say(runner.step, "running", "Rimetto a posto un motore che manca")
            code, text = runner._command([script], script=True)
        if code and in_the_way(text):
            raise upgrade.UpgradeError("%s: exit code %d\n%s" % (script, code, upgrade._end(text)))
        if code:
            runner.dossier.journal("engine", "%s: exit code %d\n%s" % (script, code, upgrade._end(text)))
    else:
        runner.dossier.journal("engine", "%s was not run: it would take away the engine that works before the new one is there" % script)
    built = runner.app.builds()
    if all(built[name] for name in names):
        runner._rule("engine", "Mancava un motore che può far funzionare questo modello: l'ho rimesso a posto.", names=names)
    else:
        runner._rule("engine", "Manca un motore che può far funzionare questo modello, e non sono riuscito a rimetterlo a posto: per ora non lo uso.", 8, names=names)
    _use(runner, "engine", family)  # after it: a build that was cut has not been tried


def _keeps_what_works(script: str) -> bool:
    """Whether a build script leaves the engine in use where it is until the new one is whole."""
    with contextlib.suppress(OSError), open(script, encoding="utf-8") as stream:
        return any(line.strip() == SAFE_BUILD for line in stream)
    return False


def _engine(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """The engines that suit the model do not start: those that are not built are built, and when one of them would start now the intake is made again, whose rows are of the engines of before. Else it waits, as it does
    for a model that no engine reads after one was moved for it (then `why` names none)."""
    slug, own = made.state["slug"], made.state["invariants"]
    descriptor = runner._descriptor(own["model"]) if why.names else None

    def rows() -> dict:
        return {name: row for name, row in runner._rows(descriptor, own["context"]).items() if name in why.names}

    if why.names and not settle.used(runner.doc, "engine", slug):
        build_the_missing(runner, rows())
        starts = [name for name, row in rows().items() if not arms.row_problems(row, own["context"], memory=False)]
        if starts:
            runner._done(["reopen", slug, "intake", "%s (upgrade %s)" % (why, runner.doc["id"])])
            runner._rule("engine", "All'inizio nessun motore si poteva avviare con questo modello. Adesso si può, e l'ho riletto.", names=starts)
            return _use(runner, "engine", "intake", slug)
    forget(runner, "engine")
    forget(runner, "engine", slug)
    if why.names:
        raise upgrade.Waits("engine", "Aspetto che si possa avviare il motore che sa farlo funzionare.", 8)
    raise upgrade.Waits("engine", "Aspetto che esca un motore che sappia farlo funzionare.")


# ------------------------------------------------------------------ nothing to compare with

def _no_comparison(runner: upgrade.Runner, made) -> str:
    """Why no duel says how far the file of the campaign is from the original."""
    row = (made._read_json(quality.QUALITY_DIR, quality.REPORT_FILE) or {}).get("campaign_row")
    if row and row["scored"] == "thoughts":
        return "il confronto non ha potuto giudicare le sue risposte"
    if runner.doc["asked"]["campaign"]:  # its files were chosen by somebody else
        return "nessun confronto finito ha questo file"
    if upgradelarge.taken(runner):
        return upgradelarge.WHY
    if not runner.doc["reference"]["original"]:
        return "non c'è un file dell'originale che questo PC possa usare"
    return "il file non è una copia dell'originale" if runner._judge() else "nessun programma di questo PC sa leggere l'originale"


def _kl(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """Skip the phase `quality` of a file that was counted and has no verdict of a duel: `quality` refuses without one, and `adopt` writes the reason in its record."""
    counted = made._read_json(quality.QUALITY_DIR, quality.REFUSALS_FILE)
    words = [said for said in (upgrade.his_words(runner.doc, made.state["invariants"]["model"]), upgradelarge.his_yes(runner.doc) if upgradelarge.taken(runner) else None) if said]
    because, figures = _no_comparison(runner, made), (counted["refusals"], counted["prompts"])
    runner._rule("kl", "Quanto questo file è lontano dall'originale non è misurato: %s. Rifiuta %d richieste su %d." % (because, *figures), 17)
    runner._carry_out(made, ["skip", made.state["slug"], "quality", "nessun confronto con l'originale: %s; %d rifiuti su %d%s (upgrade %s)" % (
        because, *figures, "; il proprietario lo vuole: %s" % choose._and(["«%s»" % said for said in words]) if words else "", runner.doc["id"])])


# ------------------------------------------------------------------ the measures

def _steps(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """The engine that `why` names did not say in how large steps it can read a prompt: it is not asked again in this campaign, whose measurements are then all of its start without them. The other engines are asked all the
    same."""
    runner._rule("steps", "Un motore non ha detto se può leggere le domande a pezzi più grandi: con quello si leggono a pezzi normali.", names=why.names)
    for name in why.names:
        _use(runner, "steps", name, made.state["slug"])


def _baseline(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """The arms that `why` names, those that did not come to their end, are made once more. When no engine has a clean arm after that (`why` names none), the next file; and with no other the question `failed`."""
    slug = made.state["slug"]
    if why.names:
        _put_aside(made, why.names)
        runner._rule("baseline", "La misura di partenza non era riuscita con tutti i motori: con questi l'ho fatta un'altra volta.", names=why.names)
        for name in why.names:
            _use(runner, "baseline", name, slug)
    elif not next_file(runner, made, runner.doc["files"], "baseline", "Con %s nessun motore è arrivato in fondo alla misura di partenza", unmeasured=True):
        forget(runner, "baseline", slug)
        raise _failed(runner, "Nessun motore è stato misurato per bene.", "baseline")


def _put_aside(made, names: list) -> None:
    """Take these arms out of the finished baseline, so that `series resume` makes them again in it: `adopt` and the phases read that one series. What they left goes, with the result, to `failed-<n>` beside them (as
    `batch._Run.put_aside_stale` does for the arms of a series that was cut). The result goes last: one that is there says that the series is finished."""
    directory = os.path.join(made.dir, "series", phases.BASELINE_SID)
    with series._one_runner(directory, phases.BASELINE_SID, made.state["slug"]):
        aside = next(path for path in (os.path.join(directory, ASIDE % number) for number in itertools.count(1)) if not os.path.exists(path))
        progress = series._read(os.path.join(directory, "progress.json"))
        os.makedirs(os.path.join(aside, "arms"))
        fsio.write_json(os.path.join(aside, "progress.json"), progress)
        fsio.write_json(os.path.join(directory, "progress.json"), {**progress, "finished": [name for name in progress.get("finished", []) if name not in names],
                                                                   **{key: {name: value for name, value in progress.get(key, {}).items() if name not in names} for key in ("timing", "disturbed")}})
        for path in (*(os.path.join("arms", name) for name in names), "RESULT.md", "RESULT.json"):
            if os.path.exists(os.path.join(directory, path)):
                os.rename(os.path.join(directory, path), os.path.join(aside, path))
    made.journal("series", "series %s: its arms %s are put aside in %s and run again" % (phases.BASELINE_SID, " ".join(names), aside))


def _contradiction(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """A knob of which a probe says what the catalog does not is left out of the screen, with every value of it: `settle` reads its report without it."""
    slug = made.state["slug"]
    left = settle.used(runner.doc, "contradiction", slug)
    found = list(dict.fromkeys(arm["knob"] for arm in made._read_json("screen", "SCREEN.json")["arms"] if arm["contradiction"] and arm["knob"] not in left))
    runner._rule("contradiction", "Una prova dice il contrario di quello che si sapeva di %s." % ("un'impostazione: resta com'era" if len(found) == 1 else "%d impostazioni: restano com'erano" % len(found)), names=found)
    for knob in found:
        _use(runner, "contradiction", knob, slug)


def _numerics(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """The arm that the check of the answers did not pass, or did not judge, is left out, and the one that it was made over stands again: `settle` has that one checked where `adopt` asks for a record of its own. When the
    arm was made over none (`why` names none), the question `failed`."""
    slug = made.state["slug"]
    if not why.names:
        forget(runner, "numerics", slug)
        raise _failed(runner, "Il controllo delle risposte non è riuscito come deve.", "numerics")
    runner._rule("numerics", "Il controllo delle risposte non è riuscito con le impostazioni più veloci: restano fuori, e installo l'avvio di prima.", names=why.names)
    for name in why.names:
        _use(runner, "numerics", name, slug)


def _busy(runner: upgrade.Runner, made, why: choose.Unsettled) -> None:
    """His chat takes the card back at each try. It is another engine on the card, which the step looks for again and then waits for (`in_the_way`, `Runner._fell`)."""
    raise upgrade.UpgradeError("%s: %s" % (settle.BUSY, why))


# ------------------------------------------------------------------ the next file

def _refusals(runner: upgrade.Runner, made, why: settle.NextFile) -> None:
    """The next file, when this one refuses too much. When there is none, the question which of those that were counted he wants all the same."""
    own = made.state["invariants"]
    files = runner.doc["files"] or [{"label": own["quant"], "path": own["model"], "quant": own["quant"], "size": sum(map(os.path.getsize, gguf.split_paths(own["model"])))}]  # of a campaign that was taken up
    files[0].update(refusals=why.refusals, prompts=why.prompts, slug=made.state["slug"])
    if not next_file(runner, made, files, "refusals", "%%s rifiuta %d richieste su %d" % (why.refusals, why.prompts)):
        counted = [entry for entry in files if "refusals" in entry]
        runner.dossier.journal("refusals", "no other file to try; counted: %s" % ", ".join("%s %d of %d" % (entry["label"], entry["refusals"], entry["prompts"]) for entry in counted))
        raise runner._over_the_limit(counted)


def next_file(runner: upgrade.Runner, made, files: list, what: str, because: str, **mark) -> bool:
    """Leave the campaign of the first of `files` for the next one, whose campaign is then made at the same context; False, and nothing done, when there is no other. `because` says why, with the name of the file, in the
    plan, in the journal and in `rules` (as `what`); `mark` goes beside the file in the record, so that it is not taken again."""
    left = _others(runner, files)
    if not left:
        return False
    says = "%s: provo %s." % (because % files[0]["label"], left[0]["label"])
    text = "%s (upgrade %s)" % (says, runner.doc["id"])
    made.plan_note("quality" if what == "refusals" else what, text)
    runner._done(["note", made.state["slug"], text])
    runner._rule(what, says)
    files[0].update(mark)
    runner.doc.update(slug=None, files=[*left, *(entry for entry in files if entry not in left)], steps=[step for step in runner.doc["steps"] if step["name"] in upgrade.STEPS[:-1]])
    runner._write()
    return True


def _others(runner: upgrade.Runner, files: list) -> list[dict]:
    """The files that are still to be tried after the first of `files`, the next one first. Those that a duel compared are all on the disk. Where nothing compares them one alone was downloaded, and the next is chosen and
    downloaded now, by the same rule and at the same context: as many in all as a duel has, and of one repository (`choose.MAX_CANDIDATES`, `MAX_PER_REPO`), and none of fewer than `choose.MIN_BITS` after one that has them.
    None after the one that he named or took."""
    left, asked = [entry for entry in files[1:] if not {"refusals", "unmeasured", "repeats"} & set(entry)], runner.doc["asked"]
    if left or not files or len(files) >= choose.MAX_CANDIDATES or any(asked[key] for key in ("path", "large", "refuses", "campaign")) or runner._judge():
        return left
    offered, tried = runner._offered(), [entry["path"] for entry in files]
    good = runner._good(offered)
    if files[0]["quant"] not in [choose._word(item["quant"]) for item in good]:  # at that context none of them fits
        good = offered

    def place(item: dict) -> str | None:
        with contextlib.suppress(find.FindError):  # `fetch` refuses the repository for its name
            return find._local(runner.config, item["repo"], item["path"])
        return None

    of_repo = collections.Counter(item["repo"] for item in offered if place(item) in tried)
    out = [choose._place(item) for item in offered if item not in good or of_repo[item["repo"]] >= choose.MAX_PER_REPO or place(item) in (None, *tried)]
    runner._look_at_the_machine()
    try:
        _, (item,) = runner._chosen(runner._model(), [runner.doc["context"]], scored=False, without=out)
    except choose.Unsettled:  # no other one
        return []
    quant = choose._word(item["quant"])
    label = quant if quant not in [entry["label"] for entry in files] else "%s di %s" % (quant, item["repo"].split("/", 1)[0])
    return [{"label": label, "path": item["path"], "quant": quant, "size": item["size"]}]


# By the word of `choose.QUESTIONS` that a phase raises (`settle.NextFile` is `refusals`), what settles it.
REMEDIES: dict[str, Callable] = {"engine": _engine, "kl": _kl, "refusals": _refusals, "steps": _steps, "baseline": _baseline, "contradiction": _contradiction, "numerics": _numerics, "busy": _busy}

"""What an upgrade does about a model that no engine reads: it has one written (`overgear.archs`) in place of waiting for somebody else's. `overgear.upgrade` calls the three functions here; each takes its runner.

- `named`: nobody has published a file of the model that he named, which is the usual case for a model of today; the repositories without one settle which it is.
- `hopes`: a model without a file for this PC has weights, and a file can be made of them.
- `write`: the first thing of the step `reference`. What others have made comes first: a file that an engine reads, or that a release reads which the step `bump` moves an engine to. When only a release is there, and no file for it, a
  file is waited for, unless the job has the right numbers already. Else the job of the repository is taken through its steps, each a command of its own, so that he reads what is being done before it starts, and a pause cuts one step.
  How the job ends is how the step does: its file goes on as one that he named, its question is his, and what it waits for is tried again each day, from the search on.

**The official engine, later.** A model that runs on a written engine is looked for in each new release of llama.cpp (`official`). When its converter knows the maker's class, a night makes an upgrade of the same model with the same measures
(`asks`), which writes nothing: it takes a published file and moves the engine as for any other model. Before its campaign `judge` has the official converter and engine judged on the two tiny models of the job, as the written one was. With
the right numbers the installation goes on, and `replace` takes the written one out of the launcher's list at the end; with others it ends, and the written one stays.

What the job brings is in the upgrade's `brought` and `uses` as soon as the job's own record has it, so that the questions about the disk know it. His yes to the makers' programs is for always: `_keep_his_yes` alone writes it, from his
press. His no is in `asked` of the upgrade, for that model alone."""

from __future__ import annotations

import ast
import os
import re
import time

from firemine import classify
from firemine import config as firemine_config
from overgear import archjudge, archs, bumpfile, choose, find, fsio, hf, launcher, leftovers, phases, scout, trees, upgrade

ALONE = "Nessuno ha ancora pubblicato i suoi file per questo PC: li preparo qui."
FILES_WILL_COME = "Aspetto che qualcuno pubblichi i file di questo modello."
YES, NO = "Sì, sempre, nella scatola chiusa", "No, aspetta il motore ufficiale"
CONVERTER_FILE, CONVERTER_LIST = "conversion/__init__.py", "TEXT_MODEL_MAP"  # where llama.cpp says which classes of the makers its converter knows
CHECKS = "Controllo i numeri del motore ufficiale"
WRONG = "Il motore ufficiale di «%s» dà numeri diversi dal programma di chi l'ha fatto: tengo il mio."
UNJUDGED = "Non riesco a controllare i numeri del motore ufficiale di «%s»: tengo il mio."
FRESH_S = 20 * 3600  # the releases of a mirror that was fetched since are read as they are: a night asks what waits many times
ON_THE_CARD = ("cut", "card")  # the steps of a job that hold the GPU
GONE = (401, 403, 404, 410, 451)  # the answers of the site for what is not there, or not for everybody: it answers 401 for a name that nobody has


# ------------------------------------------------------------------ which model, from its weights

def named(runner) -> str | None:
    """The id of the one model of which his words are the name, among the repositories that hold no file for an engine: those that say that they have weights, or all of them when none does, because a model that is out in another form is out
    all the same. None when nothing has his words. The question `name` when they name more than one."""
    words = runner.doc["asked"]["words"]
    if not choose.model_of(words):
        return None
    found = hf.search(choose.model_of(words), gguf=False)
    listed = [item for item in found if "safetensors" in item["tags"]] or found
    try:
        return choose.meant(find.Origins(listed, hf.BASE_URL).models(words), words)
    except choose.Unsettled as why:
        runner.dossier.journal("name", why.figures)
        if not why.names:
            return None
        raise upgrade.Ask("name", "Quale di questi è «%s»?" % words, [("%s, di %s" % (archs.name_of(name), name.split("/", 1)[0]), {"words": name}) for name in why.names[:upgrade.MAX_NAMES]]) from None


def hopes(runner) -> bool:
    """Whether a file can be made here of the model that was found: its maker is known, and published weights."""
    return runner.doc["original"] is not None and _has_weights(runner.doc["original"])


def _has_weights(repo: str) -> bool:
    """Whether a repository has a model's configuration and its weights in safetensors. HfError when the site does not answer, which says neither."""
    if not hf.REPOSITORY.fullmatch(repo):
        return False
    try:
        paths = [file["path"] for file in hf.files(repo, hf.revision(repo, hf.BASE_URL)["sha"], hf.BASE_URL)]
    except hf.HfError as error:
        if error.status in GONE:
            return False
        raise
    return "config.json" in paths and any(path.endswith(".safetensors") for path in paths)


# ------------------------------------------------------------------ what others have made

def _read_by_others(runner) -> bool:
    """Whether a published file is for an engine that is built or for the newest release of llama.cpp, by the header of the smallest one of each repository, which is read on the site. A model that draws is the next step's to refuse."""
    repos, seen = {repo["id"]: repo for repo in runner._found("model")["repos"]}, set()
    for item in sorted(runner._offered(), key=lambda item: item["size"]):
        if item["repo"] in seen:
            continue
        seen.add(item["repo"])
        try:
            descriptor = find.descriptor(repos[item["repo"]], item["quant"])
        except (find.FindError, classify.Rejection) as why:
            runner.dossier.journal("header", "%s: %s" % (choose._place(item), why))
            continue
        if descriptor["media"] or built(runner, descriptor) or released(runner, descriptor["arch"]):
            return True
        runner.dossier.journal("header", "%s: no engine and no release reads the architecture %s" % (choose._place(item), descriptor["arch"]))
    return False


def built(runner, descriptor: dict) -> bool:
    """Whether an engine reads the architecture, as the step `bump` will ask it of the file: one that is not built any more is waited for there, not written."""
    rows, builds = runner._rows(descriptor), runner.app.builds()
    return any(row["supported"] and (builds[name] or phases._architecture_gate(row) or name not in trees.LLAMA_ENGINES) for name, row in rows.items())


def released(runner, arch: str) -> bool:
    """Whether the newest release of llama.cpp names the architecture."""
    return bumpfile._names_architecture(*_release(runner), arch)


def _release(runner) -> tuple[str, str]:
    """The mirror of the upstream of the engine that the step `bump` moves, and the commit of its newest release: the pin when none came after it."""
    return _newest(scout.mirror(upgrade.BUMP_FAMILY, runner.note))


def _newest(mirror: str) -> tuple[str, str]:
    family = upgrade.BUMP_FAMILY
    pin = trees.pin(family)
    tags = bumpfile._tags_after(mirror, pin, re.compile(bumpfile.TAG_PATTERNS[family]))
    return mirror, tags[-1]["sha"] if tags else pin


def _converted_by_a_release(runner) -> bool:
    """Whether the converter of the newest release knows the class that the maker's configuration names: files for it are a matter of days. False, with a line in the journal, when its list or the configuration cannot be read."""
    repo = runner.doc["original"]
    try:
        config, _ = hf._json("%s/%s/resolve/%s/config.json" % (hf.BASE_URL, repo, hf.revision(repo)["sha"]))
        named = config.get("architectures") if isinstance(config, dict) else None
    except hf.HfError as error:
        if not isinstance(error.__cause__, ValueError):  # the site did not answer
            raise
        named = None
    if not isinstance(named, list):  # the job says what is wrong with it (`archfile.configuration`)
        runner.dossier.journal("release", "config.json of %s names no class" % repo)
        return False
    try:
        return _converts(*_release(runner), named)
    except ValueError as error:
        runner.dossier.journal("release", str(error))
        return False


def _converts(mirror: str, commit: str, named: list) -> bool:
    """Whether the converter of the release at `commit` knows one of the classes `named`. ValueError when its list cannot be read."""
    done = scout._run(mirror, "cat-file", "blob", "%s:%s" % (commit, CONVERTER_FILE))
    try:
        if done.returncode:
            raise ValueError((done.stderr or done.stdout).strip())
        known = next(ast.literal_eval(node.value) for node in ast.parse(done.stdout).body
                     if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value and CONVERTER_LIST in map(ast.unparse, node.targets if isinstance(node, ast.Assign) else [node.target]))
        return any(name in known for name in named)
    except (ValueError, SyntaxError, TypeError, StopIteration) as error:
        raise ValueError("%s of %s has no %s that can be read: %s" % (CONVERTER_FILE, commit[:12], CONVERTER_LIST, error)) from None


# ------------------------------------------------------------------ the job

def write(runner) -> str | None:
    """Have the engine of the model written, and take the file that was made for it as the one candidate: the sentence of the step. None when there is nothing to write: the maker of the model is not known or published no weights, the file is his, or
    others have made what it takes. `upgrade.Ask` and `upgrade.Waits` for what the job asks and waits for; UpgradeError when one of its commands fails."""
    doc = runner.doc
    _keep_his_yes(runner)
    if doc["original"] is None or doc["asked"]["path"] and not doc["arch"]:
        return None
    if doc["asked"]["official"]:  # it has one that is written, and is here for the other
        if _read_by_others(runner):
            return None
        raise upgrade.Waits("name", FILES_WILL_COME, again="find")
    if not doc["asked"]["path"]:  # else the job was ready when the last run was cut
        job = next((job for job in archs.every() if job.read()["repo"].lower() == doc["original"].lower()), None)  # also one that another upgrade began
        if job and doc["arch"] == job.id:
            _take(runner, job)  # what it brought before the machine went off
        if not hopes(runner) or _read_by_others(runner):  # with no weights nothing can be made, whoever reads the files that there are
            doc["arch"] = None
            return None
        if not (job and _right(job)) and _converted_by_a_release(runner):
            doc["arch"] = None
            raise upgrade.Waits("name", FILES_WILL_COME, again="find")
    job = archs.make(doc["original"])
    doc["arch"] = job.id
    _take(runner, job)
    for step in archs.STEPS:
        if step in ON_THE_CARD:
            upgrade._need_the_limits()  # the steps before it can have taken hours
        code = _command(runner, job, step, ["run", "--until=" + step, *_his(doc["asked"])])
        if code == archs.CODES["waits"] and archs._due(job.read()):
            code = _command(runner, job, step, ["land"])
        if code:
            _stop(runner, job.read())
    path = job.read()["file"]
    doc["asked"]["path"], doc["reference"] = path, {"path": path, "original": False}
    runner._rule("kl", "Non c'è un originale con cui confrontare questo file: quanto ha perso nella compressione non è misurato.", 17)
    return archs.SAYS["ready"]


def _right(job: archs.Arch) -> bool:
    """Whether the judge has found the numbers of the engine right: what is left is then less than what a stranger's file would cost in days."""
    return next(step["state"] for step in job.read()["steps"] if step["name"] == "table") == "done"


def _his(asked: dict) -> list[str]:
    """What the user wants of the file, as `arch run` takes it."""
    return [*(["--quant=" + asked["quant"]] if asked["quant"] else []), *(["--context=%d" % asked["context"]] if asked["context"] else []), *(["--official-only"] if asked["maker_code"] is False else [])]


def _command(runner, job: archs.Arch, step: str, argv: list) -> int:
    """Run a command of the job, once he can read what it does, and return its exit code, one of `archs.CODES`; UpgradeError for a failure. What it brought is in the record also when a pause cuts it."""
    runner._say("reference", "running", archs.doing(job.read(), step))
    try:
        code, text = runner._command(["arch", *argv, "--", job.id])
    finally:
        _take(runner, job)
    if code not in (0, archs.CODES["waits"], archs.CODES["asks"]):
        raise upgrade.UpgradeError("arch %s %s: exit code %d\n%s" % (argv[0], job.id, code, upgrade._end(text)))
    return code


def _take(runner, job: archs.Arch) -> None:
    """Put in the upgrade's record what the job has brought by now, in place of what it had, and the files that it needs. A file that the job made for one step alone and took away again goes from the record too."""
    doc, made = runner.doc, job.read()
    his = {file["path"] for entry in made["brought"] for file in entry["files"]}
    doc["brought"] = [entry for entry in doc["brought"] if not his & {file["path"] for file in entry["files"]}
                      and (entry["repo"] != made["repo"] or any(os.path.lexists(file["path"] + end) for file in entry["files"] for end in ("", ".part")))] + made["brought"]
    doc["uses"] = job.uses(runner.config)
    runner._write()


def _stop(runner, made: dict) -> None:
    """Raise how the job stopped as the step's own end."""
    if made["needed"]:
        runner._disk(made["needed"])
    if made["state"] == "asks":
        raise upgrade.Ask("maker-code", made["says"], [(YES, {"maker_code": True}), (NO, {"maker_code": False})])
    raise upgrade.Waits("engine", made["says"], again="find")


def _keep_his_yes(runner) -> None:
    """Write his yes where every job finds it (`archs.consent`), and take it out of what this upgrade is asked: when he takes it back, by moving that file away, the next model asks again."""
    asked = runner.doc["asked"]
    if asked["maker_code"]:
        press = next(given for given in reversed(runner.doc["answered"]) if given["what"] == "maker-code")
        os.makedirs(archs.archs_root(), exist_ok=True)
        fsio.write_json(os.path.join(archs.archs_root(), archs.CONSENT_FILE), {"answer": "always", "upgrade": runner.doc["id"], "ask": press["id"], "at": press["at"]})
        asked["maker_code"] = None
        runner._write()


# ------------------------------------------------------------------ the official engine, later

def official(job: archs.Arch) -> str | None:
    """The commit of the newest release of llama.cpp when its converter knows the class of the model of `job`, None when it does not and while an upgrade has the matter in hand (`_open_to`). No card is used; the releases are fetched at most
    once in `FRESH_S`."""
    named = (archs._read(os.path.join(job.work, "config.json")) or {}).get("architectures")
    if not isinstance(named, list) or not _open_to(job):
        return None
    mirror = scout.mirror_path(upgrade.BUMP_FAMILY)
    try:
        fresh = time.time() - os.path.getmtime(os.path.join(mirror, "FETCH_HEAD")) < FRESH_S
    except OSError:
        fresh = False
    if not fresh:
        mirror = scout.mirror(upgrade.BUMP_FAMILY, lambda line: None)
    mirror, commit = _newest(mirror)
    return commit if _converts(mirror, commit, named) else None


def _open_to(job: archs.Arch) -> bool:
    """Whether an official engine of the model may be tried: no upgrade for it is there, or the last one ended because the engine did not give the right numbers and the engine has moved since. One that he left is not made again."""
    tried = [doc for made in upgrade._every() if (doc := made.read())["asked"].get("official") == job.id]
    judged = tried[-1]["official"] if tried and tried[-1]["state"] in leftovers.ENDED else None
    return not tried or judged is not None and not judged["passed"] and judged["pin"] != trees.pin(upgrade.BUMP_FAMILY)


def asks(job: archs.Arch, model_id: str, config: dict) -> dict:
    """What the upgrade to the official engine is asked: the model, the quantization and the context of the written one, which is `model_id` in the launcher, and what he said of it then."""
    made, before = job.read(), [doc["asked"] for each in upgrade._every() if (doc := each.read())["arch"] == job.id]
    return {"words": made["repo"], "quant": made["quant"], "context": made["context"], "abliterated": before[-1]["abliterated"] if before else True, "brain": firemine_config.brain(config) == model_id, "official": job.id}


def judge(runner) -> None:
    """Have the official converter and engine judged on the two tiny models of the job, once for a pin of the engine; `upgrade.Ends` when their numbers are not the maker's, or when nobody can say."""
    doc, pin = runner.doc, trees.pin(upgrade.BUMP_FAMILY)
    job = archs.Arch.open(doc["asked"]["official"])
    if (doc["official"] or {}).get("pin") != pin:
        runner._say("bump", "running", CHECKS)
        try:
            found = _verdict(runner, job)
        except archjudge.ArchJudgeError as why:  # the judge changed since the job, or its programs were taken away: the job makes its maker's side again
            runner.dossier.journal("official", str(why))
            runner._command(["arch", "run", "--until=maker", "--", job.id])
            try:
                found = _verdict(runner, job)
            except archjudge.ArchJudgeError as error:
                found = {"passed": None, "message": str(error)}
        runner.dossier.journal("official", "%s at %s: passed %s. %s" % (upgrade.BUMP_FAMILY, pin[:12], found["passed"], found["message"] or ""))
        doc["official"] = {"pin": pin, "passed": found["passed"], "message": found["message"]}
        runner._write()
    if not doc["official"]["passed"]:
        raise upgrade.Ends((UNJUDGED if doc["official"]["passed"] is None else WRONG) % archs.name_of(job.read()["repo"]))


def _verdict(runner, job: archs.Arch) -> dict:
    """The judge's word on the engine of `upgrade.BUMP_FAMILY` with the class that its own converter has for the model: no table."""
    return archjudge.verdict(archjudge.environment(job.read()["library"]), archjudge.engine(upgrade.BUMP_FAMILY, note=runner.dossier.printed), os.path.join(job.work, "maker"), None, os.path.join(job.work, "official"))


def replace(runner) -> None:
    """Take the model on the written engine out of the launcher's list, now that the same one is installed on the official engine. It stays while it is the brain or the chat has it. Its files go only by his press, on the question at the end of
    this upgrade."""
    job, registry = archs.Arch.open(runner.doc["asked"]["official"]).read(), runner.app.registry
    for entry in registry.list():
        if job["file"] and os.path.realpath(entry["path"]) == os.path.realpath(job["file"]) and entry["id"] not in (
                firemine_config.brain(runner.config), launcher.ready_model(launcher.launcher_url(runner.config), runner.config.get("api_key"))):
            registry.remove(entry["id"])
            runner.doc["brought"] += job["brought"]  # so that he is asked about them with what this upgrade has left over
            runner.dossier.journal("list", "%s gives its place to the official engine" % entry["id"])

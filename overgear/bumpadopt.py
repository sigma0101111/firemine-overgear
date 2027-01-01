"""`bumpadopt`: a measured bump becomes the engine of the launcher (`adopt`, then `commit`), and is taken back (`undo`).

A bump that was measured is adopted in two commands, and the first of them commits nothing (`adopt`, `commit`). `adopt` writes, in this order and each step once: the new `PIN=` of the build script, the patch files of
`patches/` in place of the family's, the patch table and its paragraph of dropped patches, and, after the real build script has built the new pin with them, the record in
`docs/amd-rdna3.md` and the list, in `BUMP.md`, of what still names the old ref and of the data that is coupled to the pin. A second `adopt` goes on after the step that failed.
`adopt` holds the lab's batch lock for the whole run, so that no batch starts while the build script replaces the engine, and the GPU lock while that script runs; it refuses while a series or a job of a campaign or a
duel runs (`_jobs_running`), and to begin while a tracked file that the
adoption writes or that its lists are read from has an uncommitted change. The driver rewrites what names the old ref, and `commit` makes the one local commit of the files the
adoption wrote and the files of the list that the driver changed (the only uncommitted changes there are, by then).

An adoption is taken back with one command (`undo`), before its commit or after it: the pin, the patch files and their table are those of before again, the build script leads the engine back to
the build of before (`--back`: no compile while that build is there), and what had been committed gets one commit that says so. It is refused when going back would lose something: a model that the old
engine does not read, a patch that was made since. The bump then ends `undone`; the next try is a new bump."""

from __future__ import annotations

import contextlib
import glob
import os
import shutil
import subprocess

from firemine import config as firemine_config
from overgear import adaptercheck, adopt as adopt_phase, batch, bumpdocs, bumpfile, bumpfinal, bumpjudge, bumpreplay, campaign, duel, jobs, paths, scout, series, trees, variants
from overgear.common import now as _now

LATER_CARRY = "Dopo questa modifica ne ho aggiunta un'altra allo stesso motore: torna indietro prima da quella."
RECORD_FIELDS = ("heading", "date", "bump", "dossier", "family", "ref_from", "pin_from", "ref", "pin_to", "commit_date", "patches_table", "checks", "models")
CARRY_TEMPLATE = os.path.join(os.path.dirname(bumpdocs.RECORD_TEMPLATE), "carry-record.md")
CARRY_FIELDS = ("heading", "date", "bump", "dossier", "family", "pin", "patch", "subject", "job", "proof", "why", "checks", "models")
UNDO_TEMPLATE = os.path.join(os.path.dirname(bumpdocs.RECORD_TEMPLATE), "bump-undo-record.md")
UNDO_FIELDS = ("heading", "date", "bump", "commit", "dossier", "family", "what", "change", "deed", "of", "why", "build", "stays")
# What `scripts/build-place.sh` says when `--back` finds no build of before: the one failure that is answered by building it. A test keeps the two texts together.
NOTHING_TO_GO_BACK_TO = "there is nothing to go back to"
# The lock that a build script holds while it runs, in the directory of the checkouts (`scripts/build-place.sh`; the same test).
PLACE_LOCK = "build-place.lock"


# ------------------------------------------------------------------ adoption

def _series_running() -> list[str]:
    """The series that a process is running now (its `RUN.lock` is held), one sentence each: an adoption must not run beside them, because the build script replaces the engine that they
    measure. The lab's batch lock is not looked at here: `adopt` holds it itself (`batch.hold_lab`), so that no batch can start while it works."""
    found = []
    root = paths.campaign_root()
    for slug in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        series_root = os.path.join(root, slug, "series")
        for sid in sorted(os.listdir(series_root)) if os.path.isdir(series_root) else []:
            if bumpfile._locked(os.path.join(series_root, sid, series.RUN_LOCK)):
                found.append(f"series {sid} of campaign {slug} is being run")
    return found


def _jobs_running() -> list[str]:
    """The jobs of the campaigns and of the duels that run now, one sentence each (`jobs.current`: one whose process is gone is none). Most hold no lock while they work on the CPU: the numerics and a duel score their
    reference for hours, one process of `ref_tool` after the other, and each loads the libraries of the pinned build (`build-llama/<flavour>/bin`), so that a build between two of them makes one report out of two
    engines. The job that this process is (`campaign.ENV_JOB`) is none of them, and the batches' are kept off by the lab's lock."""
    own = os.path.abspath(os.environ[campaign.ENV_JOB]) if os.environ.get(campaign.ENV_JOB) else None
    found = []
    for what, root in (("campaign", paths.campaign_root()), ("duel", os.path.join(paths.campaign_root(), duel.DUELS_DIR))):
        for path in sorted(glob.glob(os.path.join(glob.escape(root), "*", "jobs", "*.json"))):
            if os.path.abspath(path) == own:
                continue
            try:
                job = jobs.current(path)
                if job["state"] == "running":
                    found.append(f"job {job['id']} of {what} {os.path.basename(os.path.dirname(os.path.dirname(path)))} (overgear {' '.join(job['argv'])}) runs")
            except (OSError, ValueError, KeyError, TypeError, AttributeError):  # not the file of a job, as `Campaign._running_job` takes it
                continue
    return found


# ---- the steps

def _run_build(family: str, repo: str, log: str, note, *options: str) -> None:
    """The family's real build script, `scripts/build-<family>.sh`. With no option (llama.cpp: both backends; `--backend` twice would build the last only) it makes a checkout at the commit that
    `PIN=` names with the patch files and builds it, beside the ones in use, and leads their names there. With `--back` it leads them to the folders of before and builds nothing. Its output goes
    to `log`. `BumpError`, with the end of the log, for a script that fails: the engine in use and the files stay as they are, and `adopt` or `undo` again runs the script again. The step that
    tests replace: nothing else of an adoption or of an undo runs a build."""
    script = trees._family(family).build_script
    note(f"building with {' '.join((script, *options))}: its output is in {log}")
    with open(log, "wb") as handle:
        done = subprocess.run([script, *options], cwd=repo, stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
    if done.returncode:
        with open(log, encoding="utf-8", errors="replace") as handle:
            tail = "".join(handle.readlines()[-60:]).rstrip()
        raise bumpfile.BumpError(f"{script} failed with exit code {done.returncode}; the last lines of {log}:\n{tail}\n"
                        "the files it was run on stay as they are: the same `scripts/overgear bump` command again runs the script again")


def check_built(data: dict, config: dict, note=print, pin: str | None = None) -> None:
    """`BumpError` unless every engine of the family that the launcher's configuration names was built by the script at the bump's new pin: its stamp (`variants.pinned_stamp`) exists, is newer
    than the files of the build, and says the new pin and the digest of the patch files the repository holds now, which `step_patches` just made the dossier's. A build script that exited
    0 has not shown that it built what was adopted (a build directory that was not rebuilt, a script that stamps nothing): the record of the adoption and the next series would take the
    engine for the new pin on the script's word. An engine that the configuration does not name is not looked at (and said). `pin` is the pin that an undo went back to, in place of the new one."""
    which, moved, again = ("new", "moved the pin", "adopt") if pin is None else ("old", "moved the pin back", "undo")
    pin = pin or data["pin_to"]
    for engine in adaptercheck.FAMILY_ENGINES[data["family"]]:
        try:
            executable = bumpfile._built_executable(config, engine)
        except (KeyError, TypeError):
            note(f"{engine}: the launcher's configuration names no build of it: not looked at")
            continue
        try:
            stamp = variants.pinned_stamp(engine, executable)
        except variants.VariantError as error:
            raise bumpfile.BumpError(f"the build script ran and the {engine} it left is not provably {data['family']} {pin[:12]} with the {which} patches: {error}") from None
        if stamp["pin"] != pin:
            raise bumpfile.BumpError(f"the {engine} that the build script left was built at {stamp['pin'][:12]}, and bump {data['id']} {moved} to {pin[:12]}: the build script did not rebuild it; "
                            f"`scripts/overgear bump {again}` again runs the script again")
        note(f"{engine}: stamped at {stamp['pin'][:12]}, patches {stamp['patches'][:12]}")


def _programs(config: dict, family: str) -> dict[str, str]:
    """The program of each engine of the family that the launcher's configuration names, `{engine: real path}`: the one in the folder that its name leads to now."""
    found = {}
    for engine in adaptercheck.FAMILY_ENGINES[family]:
        try:
            found[engine] = os.path.realpath(bumpfile._built_executable(config, engine))
        except (KeyError, TypeError):
            continue
    return found


def _runs(program: str) -> bool:
    """Whether a process runs the program at this real path."""
    for link in glob.glob("/proc/[0-9]*/exe"):
        try:
            if os.readlink(link) == program:
                return True
        except OSError:  # it has ended, or it is another user's
            continue
    return False


class _Working:
    """What `adopt` and `undo` have in common on one bump: the files of its family in the repository, the look for what must not run beside the build script, the record in `docs/amd-rdna3.md`, and the
    steps. A step is a method `step_<name>`; the bump's record keeps the names of the steps that are done, and one that was killed half way is done again whole, from the files as they are."""

    NOT, SINCE, COMMAND = "", "", ""  # how the refusals of `check_running` name the work

    def __init__(self, data: dict, repo: str, note):
        self.data, self.repo, self.note = data, repo, note
        self.files = bumpdocs._family_files(data, repo)
        self.dossier = bumpfile.bump_dir(data["id"])

    def path(self, name: str) -> str:
        return os.path.join(self.repo, self.files[name])

    def check_running(self, when: str) -> None:
        """Refused (`BumpError`) while a process runs a series or a job of a campaign or a duel (`_series_running`, `_jobs_running`): the build script replaces the engine that it measures. `when` says where in the
        work this is (`first`: before any file is written, `build`: before the wait for the GPU lock and, with the lock held, just before the build script runs, `built`: just after it ran)."""
        running = _series_running() + _jobs_running()
        if not running:
            return
        who, again = f"bump {self.data['id']} {self.NOT}{' and '.join(running)}", f"`scripts/overgear bump {self.COMMAND} {self.data['id']}`"
        if when == "first":
            raise bumpfile.BumpError(f"{who}: the build script replaces the engine that they measure; wait for them to end")
        if when == "build":
            raise bumpfile.BumpError(f"{who}: {self.SINCE}, and the build script replaces the engine that they measure; the steps that are done stay, wait for them to end and {again} goes on with the build")
        raise bumpfile.BumpError(f"{who}: it began while the build script ran, so it may measure an engine that was replaced under it; the build is not noted as done: wait for them to end (or stop "
                        f"them) and {again} does the build again")

    def check_record_place(self, path: str, heading: str) -> None:
        """Refused when `docs/amd-rdna3.md` cannot take a record with this heading, made from the template (the file `path`): `adopt_phase._record_file`."""
        adopt_phase._record_file(self.repo, adopt_phase.template_anchor(bumpfile._read_text(path), path), heading, f"overgear/templates/{os.path.basename(path)}")

    def with_record(self, text: str, path: str, fields: tuple, heading: str, values: dict) -> str:
        """`text`, the document of the records, with the record of this heading before the line that its template names; as it is when it has the record already, or no such line."""
        template, lines = bumpfile._read_text(path), text.splitlines()
        anchor = adopt_phase.template_anchor(template, path)
        if heading in lines or anchor not in lines:
            return text
        return adopt_phase._insert(text, anchor, adopt_phase.render(template, {**values, "heading": heading}, fields, path))

    def write_record(self, path: str, fields: tuple, heading: str, values: dict) -> None:
        text = adopt_phase._read_record(self.repo)
        if heading in text.splitlines():
            self.note(f"{adopt_phase.RECORD_FILE} has the record already")
            return
        self.check_record_place(path, heading)
        bumpfile._write_text(os.path.join(self.repo, adopt_phase.RECORD_FILE), self.with_record(text, path, fields, heading, values))
        self.note(f"{adopt_phase.RECORD_FILE}: the record `{heading}`")

    def work(self, steps: tuple, record: dict) -> None:
        """The `steps` that `record["steps"]` does not have yet, in order; each is added to it, and the bump saved, once it is done."""
        for name in steps:
            if name in record["steps"]:
                self.note(f"step {name}: done before, skipped")
                continue
            self.note(f"step {name}")
            getattr(self, "step_" + name)()
            record["steps"].append(name)
            bumpfile.save(self.data)


class _Adopting(_Working):
    """`adopt` on one bump: what each step writes in the repository, in the order of `bumpfile.ADOPT_STEPS` (`BUMP.json["adopt"]`)."""

    NOT, SINCE, COMMAND = "is not adopted while ", "it began after the adoption did", "adopt"

    def heading(self) -> str:
        if self.data["carry"]:
            return bumpdocs._own_heading(self.data, self.repo, f"## {self.data['family']} has {bumpfile._patch_name(self.data)} by overgear ({self.data['adopt']['date']})")
        return bumpdocs._own_heading(self.data, self.repo, f"## {self.data['family']} moved to {self.data['ref']} by overgear ({self.data['adopt']['date']})")

    # ---- before anything is written

    def check_dossier(self) -> None:
        applied = sorted(entry["name"] for entry in self.data["patches"] if entry["status"] in bumpfile.APPLIED)
        directory = os.path.join(self.dossier, bumpfile.PATCHES_DIR)
        have = sorted(name for name in os.listdir(directory) if name.endswith(".patch")) if os.path.isdir(directory) else []
        if have != applied:
            raise bumpfile.BumpError(f"{directory} holds {', '.join(have) or 'no patch'} and the record of bump {self.data['id']} says the patches that apply are {', '.join(applied) or 'none'}: "
                            "the dossier was changed by hand; make the bump again")

    def check_repo(self, first: bool) -> None:
        """The repository is one, the build script's pin is the one the bump moves (`first`: not yet moved), the patch directory is what the bump replayed and, for the first call, none
        of the files that an adoption writes has an uncommitted change (the commit takes whole files, so work of the user's in them would go with it), nor any tracked file that
        the `notes` step reads (`bumpdocs.MENTION_SPEC`: the commit takes the whole file of every line that BUMP.md lists)."""
        if bumpfile._git(self.repo, "rev-parse", "--is-inside-work-tree", check=False).stdout.strip() != "true":
            raise bumpfile.BumpError(f"{self.repo} is not a git work tree")
        pin = trees.pin(self.data["family"])
        if pin != self.data["pin_from"] and (first or pin != self.data["pin_to"]):
            raise bumpfile.BumpError(f"the pin of {self.files['script']} is {pin[:12]} and bump {self.data['id']} moves {self.data['pin_from'][:12]}: the pin or the script was changed after the bump "
                            "was made; make the bump again")
        if not first:
            return
        own = [entry for entry in self.data["patches"] if entry["status"] != "repair" and not bumpfile._is_carried(self.data, entry["name"])]  # a repair patch and a carried one are none of the family's: no file of its patch directory has their name
        recorded = sorted(entry["name"] for entry in own)
        listed = scout.patches(self.data["family"])
        if listed != recorded:
            raise bumpfile.BumpError(f"{self.files['patch_dir']} holds {', '.join(listed) or 'no patch'} and bump {self.data['id']} replayed {', '.join(recorded) or 'none'}: the patches "
                            "were changed after the bump was made; make the bump again")
        # The names are not enough: `step_patches` deletes the family's files and copies the dossier's, which are what the replay made of the files as they were when the bump was made.
        digests = {found["name"]: found["sha256"] for found in trees.patch_files(trees._family(self.data["family"]).patch_dir, listed)}
        edited = [entry["name"] for entry in own if digests.get(entry["name"]) != entry["sha256"]]
        if edited:
            raise bumpfile.BumpError(f"{self.files['patch_dir']}: {', '.join(edited)} {'is' if len(edited) == 1 else 'are'} not the {'file' if len(edited) == 1 else 'files'} that bump {self.data['id']} "
                            "replayed (their content changed after the bump was made, and the adoption would replace them with the older replay): make the bump again")
        state = bumpfile._git(self.repo, "status", "--porcelain", "--", *bumpdocs._written(self.files)).stdout.strip()
        if state:
            raise bumpfile.BumpError(f"files that the adoption writes have uncommitted changes (git status: {state}): the commit takes the whole files, so work of the user's in them would go "
                            "with it; commit or undo them first")
        foreign = [line[3:] for line in bumpfile._git(self.repo, "status", "--porcelain", "--untracked-files=no", "--", *bumpdocs.MENTION_SPEC).stdout.splitlines()]
        if foreign:
            raise bumpfile.BumpError(f"tracked files that the `notes` step reads (the lines that name the old ref, the data that is coupled to the pin) have uncommitted changes: {', '.join(foreign)}: `commit` takes "
                            "the whole file of every line that BUMP.md lists, so what is in them now would go with the driver's edits; commit or undo them first (a file that git does "
                            "not track is no reason to refuse)")

    def dry_run(self) -> None:
        """Everything that a step makes from a file of the repository, made once without writing, so that a document that cannot take the adoption refuses it before the first step."""
        if not self.data["carry"]:
            bumpdocs._pin_text(self.data, bumpfile._read_text(self.path("script")))
        bumpdocs._patch_table_text(self.data, bumpfile._read_text(self.path("readme")))
        self.check_record_place(CARRY_TEMPLATE if self.data["carry"] else bumpdocs.RECORD_TEMPLATE, self.heading())

    # ---- the engine

    def check_models(self) -> dict[str, str]:
        """Of a bump that measured no model, asked whenever its engine is about to change place: refused (`BumpError`) when a model runs there now that the old version reads too, because nothing says that it is as good on
        the new one; the undo that the words name is open. It is not when the names had changed place before the adoption stopped and a model that only the new version reads is there too (`_Undoing.check_architectures`):
        then the adoption goes on, because the engine moved under both already. What is returned is said of each model that was not measured, `{"model <id>": why}`."""
        family, ref_from = self.data["family"], self.data["adopt"]["ref_from"]
        shared, bound = bumpfile.split_models(firemine_config.load(), family, self.data["pin_from"]) if bumpfile._measured_none(self.data["final"]) else ([], [])
        if shared and not bound:
            raise bumpfile.BumpError(f"bump {self.data['id']} is not adopted: {bumpfile._unmeasured(family, shared)}; first take back what the adoption wrote (scripts/overgear bump undo {self.data['id']})")
        return {f"model {model}": f"it runs on {family} now, and the final batch measured none; accepted because the engine cannot go back: {bumpfile._unread(family, ref_from, bound)}" for model in shared}

    # ---- the steps

    def step_pin(self) -> None:
        if self.data["carry"]:
            self.note(f"{self.files['script']}: the pin stays {self.data['pin_to'][:12]}")
            return
        path, text = self.path("script"), bumpfile._read_text(self.path("script"))
        edited = bumpdocs._pin_text(self.data, text)
        if edited != text:
            bumpfile._write_text(path, edited)
        self.note(f"{self.files['script']}: PIN={self.data['pin_to'][:12]}... ({self.data['ref']})")

    def step_patches(self) -> None:
        directory, source = self.path("patch_dir"), os.path.join(self.dossier, bumpfile.PATCHES_DIR)
        if self.data["carry"]:  # one file more, and none of the others is touched
            name = self.data["carry"]["patch"]
            shutil.copyfile(os.path.join(source, name), os.path.join(directory, name))
            bumpfile._git(self.repo, "add", "--", f"{self.files['patch_dir']}/{name}")
            self.note(f"{self.files['patch_dir']}: {name} added")
            return
        for name in sorted(os.listdir(directory)):
            if name.endswith(".patch"):
                bumpfile._git(self.repo, "rm", "-q", "-f", "--ignore-unmatch", "--", f"{self.files['patch_dir']}/{name}")
                if os.path.exists(os.path.join(directory, name)):
                    os.unlink(os.path.join(directory, name))
        new = sorted(name for name in os.listdir(source) if name.endswith(".patch"))
        os.makedirs(directory, exist_ok=True)  # `git rm` of the last file of a directory takes the directory with it
        for name in new:
            shutil.copyfile(os.path.join(source, name), os.path.join(directory, name))
        if new:
            bumpfile._git(self.repo, "add", "--", *[f"{self.files['patch_dir']}/{name}" for name in new])
        self.note(f"{self.files['patch_dir']}: {len(new)} patch files of the bump in place of the old ones")

    def step_readme(self) -> None:
        path, text = self.path("readme"), bumpfile._read_text(self.path("readme"))
        edited, _ = bumpdocs._patch_table_text(self.data, text)
        if edited != text:
            bumpfile._write_text(path, edited)
        self.note(f"{self.files['readme']}: the row of {bumpfile._patch_name(self.data)} added" if self.data["carry"] else f"{self.files['readme']}: the rows of dropped patches removed, the dropped and ported patches told")

    def step_build(self) -> None:
        self.check_running("build")
        with series.gpu_lock(self.note, f"bump build {self.data['id']}"):  # a probe or an exploration that is run by hand is no series and no job: it holds this lock while its engine runs, and waits for it now
            # The wait for the lock has no limit, and neither what scores its reference on the CPU nor what registers a model takes it: the looks before the wait only refuse early.
            self.check_running("build")
            for model, why in self.check_models().items():
                self.data["adopt"]["accepted"][model] = why
                self.note(f"{model}: {why}")
            _run_build(self.data["family"], self.repo, os.path.join(self.dossier, bumpfinal.BUILD_LOG), self.note)
        self.check_running("built")
        check_built(self.data, firemine_config.load(), self.note)

    def step_record(self) -> None:
        template, fields = (CARRY_TEMPLATE, CARRY_FIELDS) if self.data["carry"] else (bumpdocs.RECORD_TEMPLATE, RECORD_FIELDS)
        self.write_record(template, fields, self.heading(), bumpdocs._record_values(self.data))

    def step_notes(self) -> None:
        adoption = self.data["adopt"]
        if self.data["carry"]:
            self.note("the pin did not move: no line names an old one and no data has to be read again")
            return
        adoption["mentions"] = bumpdocs._mentions(self.data, self.repo)
        adoption["reread"] = bumpdocs._reread(self.data, self.repo, self.files)
        self.note(f"{len(adoption['mentions'])} lines name {adoption['ref_from']} and {len(adoption['reread'])} data are coupled to the pin: BUMP.md lists them for the driver")


class _Undoing(_Working):
    """`undo` on one bump: the steps of `bumpfile.UNDO_STEPS` (`BUMP.json["undo"]`). The files of before are those of `HEAD` for an adoption that was not committed, and those of the commit before the
    adoption's own for one that was."""

    NOT, SINCE, COMMAND = "is not undone while ", "it began after the undo did", "undo"

    def __init__(self, data: dict, repo: str, note):
        super().__init__(data, repo, note)
        self.commit = data["adopt"]["commit"]
        self.before = f"{self.commit}^" if self.commit else "HEAD"

    def heading(self) -> str:
        if self.data["carry"]:
            return bumpdocs._own_heading(self.data, self.repo, f"## {self.data['family']} without {bumpfile._patch_name(self.data)} again by overgear ({self.data['undo']['date']})")
        return bumpdocs._own_heading(self.data, self.repo, f"## {self.data['family']} moved back to {self.data['adopt']['ref_from']} by overgear ({self.data['undo']['date']})")

    def at(self, commit: str, path: str) -> str:
        return bumpfile._git(self.repo, "cat-file", "blob", f"{commit}:{path}").stdout

    def table(self, commit: str) -> str:
        """The part of the document with the patch table that is about the patches, as the commit has it."""
        return bumpdocs._table_part(self.data["family"], self.at(commit, self.files["readme"]))[1]

    def refusal(self, why: str) -> bumpfile.BumpError:
        return bumpfile.BumpError(f"bump {self.data['id']} is not undone: {why}")

    def uncommitted(self, paths: list[str]) -> bumpfile.BumpError:
        """The refusal for files of the undo's commit that have changes of somebody else's in them, in no commit."""
        state = bumpfile._git(self.repo, "status", "--porcelain", "--untracked-files=all", "--", *paths).stdout.strip()
        return self.refusal(f"files that it writes have uncommitted changes (git status: {state}): its commit takes the whole files, so work of the user's in them would go with it; commit or undo them first")

    # ---- before anything is written

    def check_pin(self) -> str:
        """The pin that the last commit has, which has to be one of the bump's two."""
        data, script = self.data, self.files["script"]
        found = bumpdocs._PIN_LINE.search(self.at("HEAD", script))
        pin = found.group(2) if found else "none"
        if pin not in (data["pin_from"], data["pin_to"]):
            raise self.refusal(f"the last commit has the pin {pin[:12]} in {script}, and this bump moved {data['pin_from'][:12]} to {data['pin_to'][:12]}: undo first what moved it since, the "
                               "latest bump first")
        return pin

    def changed_patches(self, old: str, new: str = "HEAD") -> list[str]:
        """The patch files that are not the same in the two commits."""
        return bumpfile._git(self.repo, "diff", "--name-only", "--no-renames", old, new, "--", f":(glob){self.files['patch_dir']}/*.patch").stdout.splitlines()

    def later_carry(self) -> str | None:
        """The last bump that carried a change into the engine after this one, and whose patch is still there."""
        numbers = sorted((int(name[1:]) for name in os.listdir(bumpfile.bumps_root()) if bumpfile._BUMP_ID.fullmatch(name)), reverse=True)
        for number in (number for number in numbers if number > int(self.data["id"][1:])):
            with contextlib.suppress(bumpfile.BumpError):  # what is no bump, or cannot be read
                data = bumpfile.load(f"p{number}")
                if data["carry"] and data["family"] == self.data["family"] and data["state"] in ("adopting", "adopted") and os.path.isfile(os.path.join(self.path("patch_dir"), data["carry"]["patch"])):
                    return data["id"]
        return None

    def check_files(self) -> None:
        """Nothing that was made after the adoption is lost, and nothing of the user's goes into the undo's commit: the last commit has one of the bump's two pins; of an adoption that was committed,
        the four paths have no uncommitted change, the patch files are what its commit left (or those of before already) and the record can be written; of one that was not, no patch file is there
        that neither the family nor the bump had, because the build of before was made without it."""
        data, patch_dir, pin = self.data, self.files["patch_dir"], self.check_pin()
        if self.commit and (later := self.later_carry()):
            raise bumpfile.BumpError(f"bump {data['id']} is not undone: bump {later} carried another change onto it; take that one back first: scripts/overgear bump undo {later}", LATER_CARRY)
        if not self.commit:
            if bumpfile._git(self.repo, "ls-tree", "--name-only", "HEAD", "--", f"{patch_dir}/{data['carry']['patch']}").stdout if data["carry"] else pin == data["pin_to"]:
                raise self.refusal("what it wrote was committed by hand, not with `scripts/overgear bump commit`: take that commit back first (`git revert <hash>`)")
            there = {os.path.basename(path) for path in glob.glob(os.path.join(glob.escape(self.path("patch_dir")), "*.patch"))}  # none when an adoption was killed with the directory gone
            foreign = sorted(there - {entry["name"] for entry in data["patches"]})
            if foreign:
                raise self.refusal(f"{patch_dir} has patches that are neither of before nor of the adoption ({', '.join(foreign)}), and the engine of before was built without them: take them out "
                                   "of the folder first")
            return
        if bumpfile._git(self.repo, "status", "--porcelain", "--", *bumpdocs._written(self.files)).stdout:
            raise self.uncommitted(bumpdocs._written(self.files))
        since = self.changed_patches(self.commit)
        if since and self.changed_patches(self.before):
            raise self.refusal(f"{patch_dir} changed after it ({', '.join(map(os.path.basename, since))}), and going back would lose them; make a new bump instead")
        self.check_record_place(UNDO_TEMPLATE, self.heading())

    def bound(self, config: dict) -> list[tuple[str, str]]:
        """The models on the engine that only the new version reads, `(id, architecture)` (`bumpfile.split_models`): going back takes the engine from them. For llama.cpp: a Strata engine has no list of architectures."""
        family = self.data["family"]
        return bumpfile.split_models(config, family, self.data["pin_from"])[1] if trees.is_llama(family) and not self.data["carry"] else []  # a carry moved no pin: what one engine reads the other does

    def check_architectures(self) -> None:
        """Refused while a model runs on the engine that the old version does not read. The adoption is what goes on then (`_Adopting.check_models`), and one that is not committed has to end before a later bump is adopted, because
        its files stop every other adoption."""
        if bound := self.bound(firemine_config.load()):
            family, command = self.data["family"], f"scripts/overgear bump {{}} {self.data['id']}"
            ends = {"adopting": f"; first end the adoption: {command.format('adopt')}, then {command.format('commit')}", "adopted": "" if self.commit else f"; first end the adoption: {command.format('commit')}"}
            raise self.refusal(f"{bumpfile._unread(family, self.data['adopt']['ref_from'], bound)}; keep this engine, or move to a later one with scripts/overgear bump new {family}{ends[self.data['state']]}")

    # ---- the files

    def restore(self, *paths: str) -> None:
        """The files of `paths` (files and directories) as they were before the adoption, in the work tree and in the index: one that was not there goes. One that git knows neither now nor then (a patch file
        that is gone already) is left alone."""
        known = [path for path in bumpfile._git(self.repo, "ls-files", "-z", f"--with-tree={self.before}", "--", *paths).stdout.split("\0") if path] if paths else []
        if known:
            bumpfile._git(self.repo, "restore", f"--source={self.before}", "--staged", "--worktree", "--", *known)

    def keep(self) -> None:
        """`undone.patch`: what an adoption with no commit had written, which is nowhere else. Kept once: a step that is done again may find a part of the files back already. The patch files that the
        adoption had copied and not yet added to the index when it was killed are added first, or git would neither keep them nor take them away."""
        copied = [f"{self.files['patch_dir']}/{entry['name']}" for entry in self.data["patches"] if entry["status"] in bumpfile.APPLIED]
        copied = [path for path in copied if os.path.isfile(os.path.join(self.repo, path))]
        if copied:
            bumpfile._git(self.repo, "add", "--", *copied)
        path, written = os.path.join(self.dossier, bumpfile.UNDONE_PATCH), bumpdocs._written(self.files)
        if not os.path.exists(path) and bumpfile._git(self.repo, "status", "--porcelain", "--", *written).stdout:
            bumpreplay._save_output(self.repo, path, "diff", "--binary", "--no-color", "--no-ext-diff", "--no-textconv", "--src-prefix=a/", "--dst-prefix=b/", "HEAD", "--", *written)
            self.note(f"what the adoption had written is kept in {path}")

    def stays(self) -> list[str]:
        """What is not taken back, one sentence each: the files that the driver changed with the adoption, the rest of the script and of the document with the patch table when its commit changed that
        too, and a patch table that was changed since. They may speak of the version that is gone, or hold data that was moved with it, and only a reader can tell."""
        if not self.commit:
            return [f"{path} was changed with the adoption" for path in bumpdocs._driver_files(self.data, self.repo, self.files)]
        family, script, readme = self.data["family"], self.files["script"], self.files["readme"]
        others = bumpfile._git(self.repo, "diff", "--name-only", "--no-renames", self.before, self.commit, "--", ".", *[f":(exclude){path}" for path in bumpdocs._written(self.files)]).stdout.splitlines()
        found = [f"{path} was changed with the adoption" for path in others]
        for path, rest, part in ((script, lambda text: bumpdocs._PIN_LINE.sub("", text), "its `PIN=` line"), (readme, lambda text: bumpdocs._table_part(family, text)[::2], "its patch table")):
            if rest(self.at(self.before, path)) != rest(self.at(self.commit, path)):
                found.append(f"{path} was changed with the adoption in more than {part}")
        if self.table("HEAD") not in (self.table(self.before), self.table(self.commit)):
            found.append(f"the patch table of {readme} was changed after the adoption")
        return found

    def taken_back(self, name: str, text: str) -> str:
        """`text`, the build script (`script`) or the document with the patch table (`readme`), without what the adoption's commit wrote there: the `PIN=` line of before (the line alone: the script may have changed since), or
        the patch table of before when the text still has the commit's."""
        if name == "script":
            old = bumpdocs._PIN_LINE.search(self.at(self.before, self.files["script"])).group(0)
            return bumpdocs._PIN_LINE.sub(lambda _: old, text, count=1)
        before, part, after = bumpdocs._table_part(self.data["family"], text)
        return before + self.table(self.before) + after if part == self.table(self.commit) else text

    def own_patches(self) -> list[str]:
        """The patch files that go back: those that the adoption's commit changed and the last commit has as it left them. One that was changed and committed since stays, as the patch table does."""
        return sorted(set(self.changed_patches(self.before, self.commit)) - set(self.changed_patches(self.commit)))

    def foreign_patches(self) -> list[str]:
        """The files of the patch directory with a change that is in no commit and that the undo did not make. (The table that is there is no patch: `foreign_files`.)"""
        directory, own = self.files["patch_dir"], self.own_patches()
        listed = bumpfile._git(self.repo, "status", "--porcelain", "-z", "--no-renames", "--untracked-files=all", "--", directory).stdout.split("\0")
        changed = [entry[3:] for entry in listed if entry and entry[3:] != self.files["readme"]]
        there = [path for path in changed if os.path.isfile(os.path.join(self.repo, path))]
        now = dict(zip(there, bumpfile._git(self.repo, "hash-object", "--", *there).stdout.split())) if there else {}
        old = {path: entry.split()[2] for entry, path in (line.split("\t", 1) for line in bumpfile._git(self.repo, "ls-tree", "-r", "-z", self.before, "--", directory).stdout.split("\0") if line)}
        return [path for path in changed if path not in own or now.get(path) != old.get(path)]

    def foreign_files(self, record: tuple) -> list[str]:
        """The files of the undo's commit with work of somebody else's in them. The commit takes them whole, and `check_files` looked at them when the undo began, which can be a day ago: each has to be what the undo makes of
        the last commit's (`record` are the arguments of its `write_record`), or the last commit's own, when what was in it was taken back with `git checkout`."""
        found = []
        for path, now, made in ((self.files["script"], bumpfile._read_text(self.path("script")), lambda text: self.taken_back("script", text)),
                                (self.files["readme"], bumpfile._read_text(self.path("readme")), lambda text: self.taken_back("readme", text)),
                                (adopt_phase.RECORD_FILE, adopt_phase._read_record(self.repo), lambda text: self.with_record(text, *record))):
            last = self.at("HEAD", path)
            if now not in (last, made(last)):
                found.append(path)
        return found + self.foreign_patches()

    def put_back(self) -> None:
        """What `files` makes of an adoption that was committed: the `PIN=` line, the patch files and the patch table of before. The steps after it begin with this as well: an undo can stand still between two of them, and who
        takes an uncommitted change back with `git checkout` takes the undo's own with it, or moves the pin again. A patch that somebody works on is not overwritten, and no engine is built with it: refused."""
        self.check_pin()
        if foreign := [path for path in self.foreign_patches() if path.endswith(".patch")]:
            raise self.uncommitted(foreign)
        for name in ("script", "readme"):
            text = bumpfile._read_text(self.path(name))
            if (old := self.taken_back(name, text)) != text:
                bumpfile._write_text(self.path(name), old)
        self.restore(*self.own_patches())

    # ---- the steps

    def step_files(self) -> None:
        if self.commit:
            self.put_back()
        else:
            self.keep()
            self.restore(*bumpdocs._written(self.files))
        self.note(f"{self.files['script']}: PIN={self.data['pin_from'][:12]}... ({self.data['adopt']['ref_from']}), and {self.files['patch_dir']} as it was before the adoption")
        for sentence in self.stays():
            self.note(f"not taken back, read it again: {sentence}")

    def is_back(self, config: dict) -> bool:
        """Whether the checkout and every build are those of the old pin now: nothing changed place, because the build of the adoption failed, or an undo was killed after its script had ended. The script is
        not run then: an engine that never moved stays in its folder, also when the other one holds a build of the old pin too, to which `--back` may lead. The checkout is asked as well, because its name
        changes before those of the builds. And no build script may be running (that of an adoption that was killed goes on, and leads the names to the new version when it ends): `--back` is refused
        beside it, with words."""
        checkout = trees._family(self.data["family"]).checkout
        if bumpfile._locked(os.path.join(os.path.dirname(checkout), PLACE_LOCK)) or trees._run(checkout, "rev-parse", "HEAD").stdout.strip() != self.data["pin_from"]:
            return False
        try:
            check_built(self.data, config, lambda words: None, pin=self.data["pin_from"])
        except bumpfile.BumpError:
            return False
        return True

    def step_build(self) -> None:
        if self.commit:
            self.put_back()  # the script leads the engine to the pin and the patches that the repository has
        config, undone = firemine_config.load(), self.data["undo"]
        if self.is_back(config):
            self.note(f"the engine is at {self.data['adopt']['ref_from']} already: the build script is not run")
        else:
            self.lead_back(config)
        undone["rebuilt"] = bool(undone["rebuilt"])  # true already when it was built again: by `lead_back` now, or by that of an undo that was killed

    def say_architectures(self, config: dict) -> None:
        """Names each model that has come onto the engine since the undo began and that the old version does not read (`check_architectures` found none then). The files are those of before by now, so the engine follows them, and
        what is left is to say how such a model gets it again. It is only said: a look that fails keeps no engine from going back."""
        family, ref_from = self.data["family"], self.data["adopt"]["ref_from"]
        try:
            bound = self.bound(config)
        except bumpfile.ERRORS as error:
            self.note(f"which models {ref_from} does not read cannot be told: {error}")
            return
        for model, arch in bound:
            self.note(f"{bumpfile._unread(family, ref_from, [(model, arch)])}: it does not start from now on; scripts/overgear bump new {family} --for-arch {arch} moves the engine to a version that reads it")

    def lead_back(self, config: dict) -> None:
        family, undone = self.data["family"], self.data["undo"]
        self.check_running("build")
        with series.gpu_lock(self.note, f"bump undo {self.data['id']}"):  # as for the build of an adoption: a probe that is run by hand holds this lock while its engine runs
            self.check_running("build")
            self.say_architectures(config)
            left = _programs(config, family)
            try:
                _run_build(family, self.repo, os.path.join(self.dossier, bumpfile.BACK_LOG), self.note, "--back")
            except bumpfile.BumpError as error:
                if NOTHING_TO_GO_BACK_TO not in str(error):
                    raise
                self.note(f"no folder holds a build that is provably of {self.data['adopt']['ref_from']}: building it again")
                undone["rebuilt"] = True
                bumpfile.save(self.data)
                _run_build(family, self.repo, os.path.join(self.dossier, bumpfile.REBUILD_LOG), self.note)
        self.check_running("built")
        check_built(self.data, config, self.note, pin=self.data["pin_from"])
        now = _programs(config, family)
        for engine, program in left.items():
            if program != now[engine] and _runs(program):
                self.note(f"{engine} still runs from the build that was undone: it changes at its next start")

    def step_record(self) -> None:
        data, undone = self.data, self.data["undo"]
        if not self.commit:
            self.note("the adoption was not committed: there is nothing to record or to commit")
            return
        ref_from, name = data["adopt"]["ref_from"], bumpfile._patch_name(data)
        subject = f"build({data['family']}): {f'without {name} again' if name else f'back to {ref_from}'} (overgear bump {data['id']} undone)"
        of = f"the engine with {name}" if name else data["ref"]
        made = bumpfile._git(self.repo, "log", "-1", "--no-show-signature", "--format=%H", "--fixed-strings", f"--grep={subject}", f"{self.commit}..HEAD").stdout.strip()
        if not made:  # else the process was killed after the commit and before the bump's record had it
            stays = [f"- {sentence}" for sentence in self.stays()]
            record = (UNDO_TEMPLATE, UNDO_FIELDS, self.heading(), {
                "date": undone["date"], "bump": data["id"], "commit": self.commit, "dossier": adopt_phase._tilde(self.dossier), "family": data["family"], "what": "Patch" if name else "Pin",
                "change": f"`{name}` taken out; the pin stays `{data['pin_to']}`" if name else f"from `{data['pin_to']}` ({data['ref']}) back to `{data['pin_from']}` ({ref_from})",
                "deed": "carry" if name else "move", "of": of, "why": bumpfile._cell(undone["why"] or "not said"), "build": bumpfile._undo_words(undone),
                "stays": "\n".join([f"Not taken back, and to be read again, because it may speak of {of}:", "", *stays]) if stays else ""})
            if foreign := self.foreign_files(record):
                raise self.uncommitted(foreign)
            self.put_back()
            self.write_record(*record)
            changed = [path for path in bumpdocs._written(self.files) if bumpfile._git(self.repo, "status", "--porcelain", "--", path).stdout]
            if not changed:  # somebody committed all of it, with work of the day
                undone["commit"] = bumpfile._git(self.repo, "rev-parse", "HEAD").stdout.strip()
                self.note(f"nothing is left to commit: {undone['commit']} has it")
                return
            made = adopt_phase._commit(self.repo, changed, subject)
        undone["commit"] = made
        self.note(f"committed {made} (local, not pushed): {subject}")


@contextlib.contextmanager
def _engine_work(bump_id: str, what: str, done: str):
    """The two locks that `adopt` and `undo` hold for their whole run: the bump's (`ADOPT.lock`, one of the two commands at a time) and the lab's (`batch.hold_lab`), so that no batch starts while the build
    script replaces the engine that a batch measures. `what` and `done` name the work in the words of the lock and of its refusal."""
    def refusal(running: str) -> bumpfile.BumpError:
        return bumpfile.BumpError(f"bump {bump_id} is not {done} while {batch.holder_words(running)} is being run: the build script replaces the engine that it measures; wait for it to end")

    with bumpfile._OneProcess(bump_id, bumpfinal.ADOPT_LOCK, "this bump is being adopted or undone by another process"), batch.hold_lab(f"the {what} of bump {bump_id}", refusal):
        yield


def adopt(bump_id: str, numerics_skipped_ok: str | None = None, note=print, probes: list | None = None, repo: str | None = None, drops_ok: str | None = None,
          loss_ok: str | None = None) -> dict:
    """Adopts the bump: moves the pin of the family's build script, replaces its patch files and their table, runs the real build script, writes the record and lists what still names
    the old ref (the steps of `bumpfile.ADOPT_STEPS`; the module's text says what each does), and returns the bump's record. Nothing is committed (`commit`). The lab's `RUN.lock` is held for
    the whole run, the build script included (`batch.hold_lab`), so that no batch starts while the build script replaces the engine that a batch measures; a series that a process runs and a
    job of a campaign or a duel are looked for before anything is written and again just before and just after the build script (they do not take the lab's lock), which runs under the GPU lock. Refused, before any file of the
    repository is written, for a bump that is not `replayed` (one that is `adopted` is told so), for a batch, a series or a job that is being run, for the reasons of `adoptable`
    (`numerics_skipped_ok`, `probes`, `drops_ok` and `loss_ok` as there), for a repository whose build script has another pin than the bump's, whose patch directory is not what the bump replayed
    (the names, and the content of each file: a patch edited after the bump was made would be replaced by the dossier's older replay), or in which
    a tracked file that the adoption writes or that the `notes` step reads (`bumpdocs.MENTION_SPEC`) has an uncommitted change (so that `commit` takes the driver's edits made after the adoption and the
    adoption's own files, and nothing of the user's), and for a document that cannot take the table or the record. A bump that is `adopting` (a step failed or the process was
    killed) goes on with the steps that are not done, whatever the arguments: the reasons were judged when it began, but for the one that can come since, a model on an engine that was measured
    with none (`_Adopting.check_models`), which can stop it before the build. One that was taken back (`undo`) is refused. `repo` is the repository to write (`trees.REPO_ROOT`)."""
    repo = trees.REPO_ROOT if repo is None else repo
    data = bumpfile.load(bump_id)
    if data["carry"] and (probes or numerics_skipped_ok or drops_ok or loss_ok):
        raise bumpfile.BumpError("a carried change is adopted for what was measured and nothing else: leave out --probe, --numerics-skipped-ok, --drops-ok and --loss-ok")
    if data["state"] == "adopted":
        done = data["adopt"]["commit"]
        raise bumpfile.BumpError(f"bump {bump_id} is adopted already" + (f" and committed ({done})" if done else f": `scripts/overgear bump commit {bump_id}` is next"))
    with _engine_work(bump_id, "adoption", "adopted"):
        data = bumpfile.load(bump_id)
        bumpfile._refuse_undone(data)
        working = _Adopting(data, repo, note)
        working.check_running("first")
        first = data["adopt"] is None
        if first:
            reasons, basis, accepted = bumpjudge._judge(data, probes, numerics_skipped_ok, drops_ok, loss_ok)
            if reasons:
                raise bumpfile.BumpError(f"bump {bump_id} is not adoptable: " + "; ".join(reasons) + (f" ({data['why']})" if data["state"] == "failed" and data["why"] else ""))
            for model, lines in data["final"]["series"].items():
                for sentence in bumpjudge._unjudged_reads(model, lines):
                    note(sentence)
        elif "build" not in data["adopt"]["steps"]:
            working.check_models()
        working.check_dossier()
        working.check_repo(first)
        if first:
            data["adopt"] = {"started": _now(), "date": adopt_phase._today(), "ref_from": bumpdocs._ref_from(data), "steps": [], "basis": basis, "accepted": accepted, "mentions": [], "reread": [], "commit": None}
            try:
                working.dry_run()
            except BaseException:
                data["adopt"] = None
                raise
            data["state"] = "adopting"
            bumpfile.save(data)
        working.work(bumpfile.ADOPT_STEPS, data["adopt"])
        data["state"] = "adopted"
        bumpfile.save(data)
    note(f"bump {bump_id} is adopted: `scripts/overgear bump commit {bump_id}` is next" if data["carry"] else f"bump {bump_id} is adopted: the driver rewrites the lines that name {data['adopt']['ref_from']} (BUMP.md lists them), then `scripts/overgear bump commit {bump_id}`")
    return data


def commit(bump_id: str, repo: str | None = None) -> str:
    """The one local commit of an adopted bump, whose hash it returns: `git add` and `git commit -- <paths>` of the build script, the patch directory, the table (the README, or
    `docs/multi-engine.md`), the record `docs/amd-rdna3.md`, and the files that BUMP.md lists (lines that name the old ref, data to read again) which the driver changed, and nothing
    else: what else is changed or staged stays as it was. A listed file that has an uncommitted change is the driver's (`bumpdocs._driver_files`). The subject is `build(<family>): move the pin to <ref> (overgear bump <id>)`, the author and the committer `overgear <overgear@localhost>`, and nothing is
    pushed. A carry's commit has the patch file, the table and the record, and the subject `perf(<family>): <the patch's subject> (overgear bump <id>)`. `BumpError` for a bump that is not adopted or is committed already."""
    repo = trees.REPO_ROOT if repo is None else repo
    data = bumpfile.load(bump_id)
    bumpfile._refuse_undone(data)
    if data["state"] != "adopted":
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: only an adopted bump is committed (`scripts/overgear bump adopt {bump_id}`)")
    adoption = data["adopt"]
    if adoption["commit"]:
        raise bumpfile.BumpError(f"bump {bump_id} is committed already: {adoption['commit']}")
    files = bumpdocs._family_files(data, repo)
    subject = f"build({data['family']}): move the pin to {data['ref']} (overgear bump {bump_id})"
    if data["carry"]:
        subject = f"perf({data['family']}): {bumpreplay._subject(bumpreplay._read_patch(data, data['carry']['patch']), data['carry']['patch'])} (overgear bump {bump_id})"
    adoption["commit"] = adopt_phase._commit(repo, bumpdocs._commit_files(data, files) + bumpdocs._driver_files(data, repo, files), subject)
    bumpfile.save(data)
    return adoption["commit"]


def undo(bump_id: str, why: str | None = None, note=print, repo: str | None = None) -> dict:
    """Takes the adoption of the bump back, whether it was committed or not (`_Undoing`, the steps of `bumpfile.UNDO_STEPS`), and returns the bump's record. `files`: of an adoption that was not committed,
    everything that it wrote goes, after it was kept in `<dossier>/undone.patch`; of one that was, the `PIN=` line, the patch files and the patch table are those of the commit before it, and what was changed since stays
    (a table that was edited, the rest of the script) and is named. `build`: the build script with `--back`, which leads the engine to the build of before in seconds, and, only when that build is not
    there any more, the script with no option, which makes it again; then the engine has to be provably the old pin (`check_built`), and one that still runs is named. An engine that never changed
    place, because the build of the adoption failed, is left as it is (`_Undoing.is_back`). `record`: a committed adoption gets a record in `docs/amd-rdna3.md` and one local commit. `why` are the
    words that the record keeps; the first that were given stay.

    It holds the locks of `adopt` and refuses as `adopt` does while something measures. Refused before anything is written: a bump of which nothing was adopted, an adoption whose files were changed since
    in a way that going back would lose or commit (`check_files`), and a model on the engine that the old one does not read (`check_architectures`). An undo that failed or was killed goes on with the
    step that is left; nothing else goes on with the bump from then on (`bumpfile._refuse_undone`). A bump that a later carry lies on is refused too, and the refusal names that one (`later_carry`). `repo` is the repository to write (`trees.REPO_ROOT`)."""
    repo = trees.REPO_ROOT if repo is None else repo
    data = bumpfile.load(bump_id)
    if data["state"] not in ("adopting", "adopted", "undoing"):
        bumpfile._refuse_undone(data)
        raise bumpfile.BumpError(f"bump {bump_id} is {data['state']}: nothing of it was adopted, so there is nothing to undo")
    with _engine_work(bump_id, "undo", "undone"):
        data = bumpfile.load(bump_id)
        working = _Undoing(data, repo, note)
        working.check_running("first")
        if data["undo"] is None:
            data["undo"] = {"started": _now(), "date": adopt_phase._today(), "steps": [], "why": None, "rebuilt": None, "commit": None}
            working.check_files()
            working.check_architectures()
            data["state"] = "undoing"
        data["undo"]["why"] = data["undo"]["why"] or why
        bumpfile.save(data)
        working.work(bumpfile.UNDO_STEPS, data["undo"])
        data["state"] = "undone"
        bumpfile.save(data)
    note(f"bump {bump_id} is undone: {data['family']} is {f'without {bumpfile._patch_name(data)}' if data['carry'] else 'at ' + data['adopt']['ref_from']} again")
    return data

"""What the tests of a pin bump stand on: an upstream with tags, a checkout, patches and a lab, and the bases of the test classes.

No network and nothing of ~/.cache/firemine: the "upstream" is a repository in a temporary directory with tags (the pin is the tag `b100`), the
build script of the fake family (named `llama`, which is the family whose tags are `b<N>` and whose architecture table `resolve` reads) has
`UPSTREAM=file://<that repository>`, and the lab, the launcher's checkout, the patch directory and the scout's tables are temporary too. The mirror is the
one `scout.mirror` makes from it: a bare clone without file contents, whose blobs a tree fetches when it checks them out. The batch runner is not run: the tests of the
port jobs replace `batch.run` with a function that settles the jobs of the batch the way a test says, with no session, build or GPU."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

from firemine import httpd
from firemine.registry import Registry
from firemine import build_stamp
from firemine import config as firemine_config
from overgear import batch, bump, bumpadopt, bumpfile, bumpfinal, cli, code, gate, launcher, numerics, paths, scout, trees

from .test_scout import TABLE

REAL_CHECK_PINNED_BUILDS = bumpfinal.check_pinned_builds
GIT_ENV = dict(os.environ, LC_ALL="C", GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@localhost", GIT_COMMITTER_NAME="test",
               GIT_COMMITTER_EMAIL="test@localhost", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_SYSTEM="/dev/null")
LINES = "".join(f"line {number}\n" for number in range(1, 31))
ARCH_FILE = "src/llama-arch.cpp"
VULKAN, OTHER, THIRD, LATIN = "ggml/src/ggml-vulkan/ggml-vulkan.cpp", "src/other.cpp", "src/third.cpp", "src/latin.txt"
AUTHOR = "Mario Rossi <mario@example.org>"
LONG_SUBJECT = "vulkan: a subject that is long enough for git to fold it onto a second line of the header, as format-patch does with every long one"


def git(cwd, *args, check=True, env=None, binary=False):
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, env={**GIT_ENV, **(env or {})}, text=not binary)
    if check and done.returncode:
        raise AssertionError(f"git {' '.join(args)} in {cwd}: {done.stderr}")
    return done.stdout


def write(root, name, content):
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb" if isinstance(content, bytes) else "w", **({} if isinstance(content, bytes) else {"encoding": "utf-8"})) as handle:
        handle.write(content)


def read(root, name):
    with open(os.path.join(root, name), encoding="utf-8", errors="surrogateescape") as handle:
        return handle.read()


def arch_table(*names):
    """`src/llama-arch.cpp` as upstream writes the table: one `{ LLM_ARCH_X, "x" }` for each architecture, and the unknown one."""
    body = "".join(f'    {{ LLM_ARCH_{name.upper()}, "{name}" }},\n' for name in names)
    return f'static const std::map<llm_arch, const char *> LLM_ARCH_NAMES = {{\n{body}    {{ LLM_ARCH_UNKNOWN, "(unknown)" }},\n}};\n'


def with_line(text, number, new):
    lines = text.splitlines(keepends=True)
    lines[number - 1] = new + "\n"
    return "".join(lines)


def headers(patch):
    """`From`, `Date` and `Subject` of a patch as `git format-patch` writes it (a long header is folded onto lines that start with a space), and its message."""
    head, _, _ = patch.partition("\n\n")
    found = {}
    for line in head.splitlines()[1:]:
        if line.startswith(" "):
            found[last] += " " + line.strip()
        else:
            last, _, value = line.partition(": ")
            found[last] = value
    found["message"] = ("\n" + patch.partition("\n\n")[2]).partition("\n---\n")[0].strip("\n")
    return found


def digest(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


class BumpBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.up = os.path.join(self.scratch, "up")
        self.checkout = os.path.join(self.scratch, "cache", "firemine", "llama.cpp-upstream")
        self.patch_dir = os.path.join(self.scratch, "scripts", "fake-patches")
        self.script = os.path.join(self.scratch, "scripts", "build-fake.sh")
        self.tables = os.path.join(self.scratch, "tables")
        self.patch_repo = os.path.join(self.scratch, "patch-repo")
        self.lab = os.path.join(self.scratch, "lab")
        self.notes: list[str] = []
        self.day = 0
        self.patch_count = 0
        os.makedirs(self.patch_dir)
        git(self.scratch, "init", "-q", "-b", "master", self.up)
        git(self.up, "config", "uploadpack.allowFilter", "true")  # what GitHub allows: a blobless clone and the blobs asked for by id
        git(self.up, "config", "uploadpack.allowAnySHA1InWant", "true")
        # Before the pin, the pin (the tag `b100`), and a commit on a branch of its own that does not descend from the pin and is the newest of all.
        self.before = self.commit("before", {ARCH_FILE: arch_table("llama", "qwen35"), VULKAN: LINES, OTHER: LINES, THIRD: LINES, "CLAUDE.md": "rules\n"}, tag="b99")
        self.pin = self.commit("base", {"README.md": "readme\n"}, tag="b100")
        git(self.scratch, "clone", "-q", self.up, self.patch_repo)  # where firemine's patches are made, one on top of the other
        git(self.scratch, "clone", "-q", self.up, self.checkout)
        git(self.up, "checkout", "-q", "-b", "side", self.before)
        clock = self.day
        self.side = self.commit("side", {"README.md": "a side branch\n"}, days=400, tag="b150")
        self.day = clock
        git(self.up, "checkout", "-q", "master")
        write(self.scratch, "scripts/build-fake.sh", f"#!/usr/bin/env bash\nPIN={self.pin}   # tag b100\nUPSTREAM=file://{self.up}\n")
        family = trees.Family("llama", self.checkout, self.script, self.patch_dir)
        for target, name, value in ((trees, "FAMILIES", {"llama": family}), (scout, "TABLES_DIR", self.tables), (paths, "lab_root", lambda env=None: self.lab)):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        os.makedirs(self.tables)
        write(self.tables, "llama.json", json.dumps(TABLE))

    # ---- upstream

    def when(self, days):
        return (datetime(2026, 12, 1, 10, tzinfo=timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%S+0000")

    def commit(self, subject, changes=None, days=None, tag=None, tag_days=None):
        """A commit of upstream, on the branch that is checked out: `changes` is a dict path -> new text. The commit is `days` after 2026-12-01 (each commit is a
        day after the one before it when it is not given). `tag` makes a lightweight tag; with `tag_days` an annotated one, whose own date is that late."""
        for name, content in (changes or {}).items():
            write(self.up, name, content)
        self.day = self.day + 1 if days is None else days
        date = self.when(self.day)
        git(self.up, "add", "-A")
        git(self.up, "commit", "-q", "--allow-empty", "-m", subject, env={"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date})
        sha = git(self.up, "rev-parse", "HEAD").strip()
        if tag and tag_days is None:
            git(self.up, "tag", tag)
        elif tag:
            git(self.up, "tag", "-a", "-m", f"release {tag}", tag, env={"GIT_COMMITTER_DATE": self.when(tag_days)})
        return sha

    def upstream_text(self, path):
        return read(self.up, path)

    # ---- firemine's patches

    def make_patch(self, name, changes, subject, body=None, author=AUTHOR, date="2026-11-20T09:00:00+01:00"):
        """A patch of firemine, made on top of the ones before it, as `git format-patch` writes one (the series counts of the subject are stale: `[PATCH 1/3]`)."""
        for path, content in changes.items():
            write(self.patch_repo, path, content)
        git(self.patch_repo, "add", "-A")
        git(self.patch_repo, "commit", "-q", "--author", author, "--date", date, "-m", subject, *(["-m", body] if body else []))
        text = git(self.patch_repo, "format-patch", "-1", "--stdout", binary=True).decode("utf-8", "surrogateescape")
        self.patch_count += 1
        text = text.replace("Subject: [PATCH]", f"Subject: [PATCH {self.patch_count}/3]", 1)
        with open(os.path.join(self.patch_dir, name), "w", encoding="utf-8", errors="surrogateescape") as handle:
            handle.write(text)
        return text

    def patch_text(self, path, number, new):
        """The text of `path` in the repository where the patches are made, with one line changed."""
        return with_line(read(self.patch_repo, path), number, new)

    # ---- the bump

    def mirror(self):
        return scout.mirror("llama", note=self.notes.append)

    def sha_of(self, ref):
        return git(self.up, "rev-parse", f"{ref}^{{commit}}").strip()

    def new(self, **kwargs):
        return bump.new("llama", note=self.notes.append, **kwargs)

    def patches_of(self, bump_id):
        return [(entry["name"], entry["status"]) for entry in bumpfile.load(bump_id)["patches"]]

    def written(self, bump_id):
        directory = os.path.join(bumpfile.bump_dir(bump_id), "patches")
        return sorted(os.listdir(directory))

    def target(self, ref, name="probe"):
        """A tree at the upstream commit `ref` with no patch, from the mirror, where a patch is tried."""
        dest = os.path.join(self.lab, name)
        trees.make_tree("llama", dest, [], pin=self.sha_of(ref), source=self.mirror())
        self.addCleanup(trees.remove_tree, dest)
        return dest

    def applies(self, tree, path, *options):
        return subprocess.run(["git", "-C", tree, "apply", "--check", *options, path], capture_output=True, env=GIT_ENV).returncode == 0

    def run_command(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code_ = cli.main(list(argv))
            except SystemExit as stop:
                code_ = stop.code
        return code_, out.getvalue(), err.getvalue()


class ReplayBase(BumpBase):
    def setUp(self):
        super().setUp()
        self.a = "0001-other-first.patch"
        self.b = "0002-vulkan-second.patch"
        self.c = "0003-third-third.patch"

    def three_patches(self):
        """The three patches, each in a file of its own and each with a message: the first changes line 5 of one file (with the author, the long subject and the
        body of the tests), the second line 10 of the Vulkan file (three lines of context on each side), the third line 20 of a third file."""
        self.make_patch(self.a, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine")}, LONG_SUBJECT, body="Why this patch exists, in two\nlines of a body.")
        self.make_patch(self.b, {VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine")}, "vulkan: the second")
        self.make_patch(self.c, {THIRD: self.patch_text(THIRD, 20, "line 20 by firemine")}, "third: the third", author="Claude <noreply@anthropic.com>")

    def moves_on(self, tag, changes, subject="upstream moves on"):
        return self.commit(subject, changes, tag=tag)

    def upstream_changes_the_context_of_the_second(self, tag="b101"):
        """Upstream changes line 8 of the Vulkan file, which is context of the second patch's hunk (line 10)."""
        return self.moves_on(tag, {VULKAN: with_line(LINES, 8, "line 8 changed upstream")}, "upstream changes the context")


class PortBase(ReplayBase):
    """A bump with a patch that conflicts, a registered model (adopted on `llama-vulkan` at the context 4096) and a `batch.run` that settles the batch's jobs the way the test says.
    The final batch that follows the replay is replaced by a function that records its call and says it is done (`FinalBase` has the real one)."""

    MODEL = "m"
    fake_final = True

    def setUp(self):
        super().setUp()
        self.data_dir = os.path.join(self.scratch, "data")
        Registry(self.data_dir).add({"id": self.MODEL, "name": self.MODEL, "path": "/m/m.gguf", "files": ["/m/m.gguf"], "arch": "qwen35"},
                                    {"start": {"engine": "llama-vulkan", "options": {"max_context": 4096}}})
        patcher = mock.patch.object(firemine_config, "load", lambda: {"data_dir": self.data_dir})  # never the user's configuration
        patcher.start()
        self.addCleanup(patcher.stop)
        # The pinned build of the engine is the launcher's own, which no test has (`PinnedBuildTest` has one): what it is held to is that test's.
        self.pinned_checks: list = []
        patcher = mock.patch.object(bumpfinal, "check_pinned_builds", lambda data, plans, config: self.pinned_checks.append(([plan["engine"] for plan in plans], data["pin_from"])))
        patcher.start()
        self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.scratch, "xdg")})  # the campaigns of the test, not the user's
        patcher.start()
        self.addCleanup(patcher.stop)
        self.outcomes: list = []  # what each call of `batch.run` does to the jobs of its batch, in order
        self.runs: list = []  # (batch id, the jobs' states before)
        self.finals: list = []  # the arguments of each call of `_run_final`
        self.final_done = True
        self.stop_first = False
        self.pause_first = False
        patcher = mock.patch.object(batch, "run", self.fake_run)
        patcher.start()
        self.addCleanup(patcher.stop)
        if self.fake_final:
            patcher = mock.patch.object(bumpfinal, "_run_final", self.fake_run_final)
            patcher.start()
            self.addCleanup(patcher.stop)

    @contextlib.contextmanager
    def launcher_starts(self, plans):
        """The launcher's own start of a registered model that has no adopted start (`httpd.App.start_plan` with no engine and no options), as `plans` says: model id -> (engine,
        context), or the text of the refusal the launcher would give. Yields the calls it gets, `(model id, engine, options, hardware)` each; the machine's reading is a stand-in."""
        calls, reading = [], {"ram_available_mib": 123456}

        class App:
            def start_plan(app, entry, engine, options, hardware):
                calls.append((entry["id"], engine, options, hardware))
                plan = plans[entry["id"]]
                if isinstance(plan, str):
                    raise httpd.ApiError(400, "engine_not_runnable", plan)
                return {"engine": plan[0], "config": {"max_context": plan[1], "kv": "q8_0"}}

        with mock.patch.object(scout.firemine_cli, "local_app", return_value=App()), mock.patch.object(scout.phases, "_planning_machine", return_value=(reading, True)):
            yield calls, reading

    def fake_run_final(self, *args):
        self.finals.append(args)
        return self.final_done

    def fake_run(self, batch_id, config, root="/", note=print, runner=None):
        found = batch.Batch.open(batch_id)
        codes = found.read()["codes"]
        self.runs.append((batch_id, [code.load(code_id)["state"] for code_id in codes]))
        if self.stop_first:
            self.stop_first = False
            data = found.read()
            data.update(state="stopped", why="the time budget is used")
            found.write(data)
            return batch.STOPPED_CODE
        if self.pause_first:  # `batch pause` was asked: the batch says what it is, and its own way on is `batch resume`
            self.pause_first = False
            data = found.read()
            data.update(state="paused", why=f"paused by `batch pause`: `scripts/overgear batch resume {batch_id}` goes on")
            found.write(data)
            return batch.PAUSED_CODE
        self.settle(batch_id, codes)
        data = found.read()
        data.update(state="done", why=None)
        found.write(data)
        return 0

    def settle(self, batch_id, codes):
        """What a run of the batch does to its jobs: the next outcome of the test for each."""
        for code_id in codes:
            self.outcomes.pop(0)(code.load(code_id))

    # ---- what a session leaves in a job

    def passes(self, path, text):
        """The job passes: the session wrote `text` as `path` of its tree."""
        def settle(job):
            write(job["tree"]["dest"], path, text)
            job["attempts"].append({"n": 1, "driver": "local", "outcome": "passed", "why": None})
            code.set_state(job, "passed")
        return settle

    def changes_nothing(self, note=None, undo=False, exit_code=0):
        """The job fails with `no change`: the session left the tree as it found it, or (`undo`) undid what `new` had applied of the patch; `note` is what it wrote, and `exit_code` the
        exit code its session ended with (the attempt's `result.json` has it, as the runner writes it)."""
        def settle(job):
            if undo:
                git(job["tree"]["dest"], "checkout", "-q", "--", ".")
            directory = os.path.join(code.job_dir(job["id"]), "attempts", "1")
            os.makedirs(directory, exist_ok=True)
            write(directory, "result.json", json.dumps({"n": 1, "driver": "local", "exit": exit_code, "outcome": "failed", "why": "no change"}))
            if note:
                write(directory, code.DONE_FILE, note)
            job["attempts"].append({"n": 1, "driver": "local", "outcome": "failed", "why": "no change"})
            code.set_state(job, "failed", "no driver has attempts left; the last attempt: no change")
        return settle

    def ends(self, state, why):
        def settle(job):
            job["attempts"].append({"n": 1, "driver": "local", "outcome": "failed", "why": why})
            code.set_state(job, state, why)
        return settle

    # ---- the patches

    def conflicting_upstream(self):
        """The three patches, and upstream changes the context of the second (line 8 of the Vulkan file): a clean first patch and a conflict at the second."""
        self.three_patches()
        self.upstream_changes_the_context_of_the_second()

    def first_conflict(self):
        self.conflicting_upstream()
        return self.new(to="b101")

    def ported_second(self):
        """What the second patch is on the new commit: its change at line 10, and upstream's line 8."""
        return with_line(with_line(LINES, 8, "line 8 changed upstream"), 10, "line 10 by firemine")

    def dependent_patches(self):
        """The second patch changes line 10; the third changes line 12 and has line 10 in its context, so it applies only on the second."""
        self.make_patch(self.a, {OTHER: self.patch_text(OTHER, 5, "line 5 by firemine")}, "other: the first")
        self.make_patch(self.b, {VULKAN: self.patch_text(VULKAN, 10, "line 10 by firemine")}, "vulkan: the second")
        self.make_patch(self.c, {VULKAN: self.patch_text(VULKAN, 12, "line 12 by firemine")}, "vulkan: the third, on the second")

    def job_tree_text(self, code_id, path):
        return read(code.load(code_id)["tree"]["dest"], path)

    def entry(self, bump_id, name):
        return next(each for each in bumpfile.load(bump_id)["patches"] if each["name"] == name)

    def replayed_tree(self, bump_id, names, name="again"):
        """A tree of the bump's commit with `names` of the bump's patches applied (what the final job is built from)."""
        data = bumpfile.load(bump_id)
        info = trees.make_tree("llama", os.path.join(self.lab, name), names, pin=data["pin_to"], source=scout.mirror_path("llama"),
                               patch_dir=os.path.join(bumpfile.bump_dir(bump_id), "patches"))
        self.addCleanup(trees.remove_tree, info["dest"])
        return info["dest"]


class FinalBase(PortBase):
    """The real final batch: registered models with a file that exists (their campaigns hash it), a table with the checks of llama.cpp's, and a batch runner that settles the final
    batch the way a good run does (every job passed, every series done with its words, every numerics made), or the way a test says."""

    fake_final = False
    CONTEXT = {"v": 4096, "h": 8192}
    WORKLOADS = ["u2", "u5"]

    def setUp(self):
        super().setUp()
        table = {**TABLE, "workloads": self.WORKLOADS,
                 "checks": [*TABLE["checks"], {"name": "backend-ops", "argv": ["{bin}/test-backend-ops", "test", "-b", "Vulkan0"], "gpu": True,
                                               "timeout_s": 3600}], "after_faster": ["backend-ops"]}
        write(self.tables, "llama.json", json.dumps(table))
        self.table = table
        self.add_model("v", "llama-vulkan")
        self.add_model("h", "llama-hip")
        self.numerics = {}  # model -> (state, why): what the fake batch's numerics says (passed by default)
        self.words = {"u2": "faster", "u5": "no difference measured"}
        # The point estimates of a workload's cell (what a series' RESULT.json has): `rel` and the median of each arm; a test changes one workload's to make a loss.
        self.figures: dict = {}
        self.job_state = "passed"
        self.failing: set = set()  # the builds (`vulkan`, `hip`, or None for a Strata family) whose final job fails its checks in the fake batch

    def add_model(self, model_id, engine, context=None, arch="qwen35"):
        path = os.path.join(self.scratch, f"{model_id}.gguf")
        with open(path, "wb") as handle:
            handle.write(b"GGUF" * 16)
        adopted = None if engine is None else {"start": {"engine": engine, "options": {"max_context": context or self.CONTEXT.get(model_id, 4096), "spec": 3}}}  # None: as registered
        Registry(self.data_dir).add({"id": model_id, "name": model_id, "path": path, "files": [path], "arch": arch, "metadata": {"general.file_type": 7}}, adopted)

    def settle(self, batch_id, codes):
        """The final batch: the jobs end in `self.job_state`; each speed entry is `done` with a RESULT.json that says `self.words`, and its numerics is made. A port batch
        is settled by the test's outcomes as in `PortBase`."""
        if not code.load(codes[0])["label"].startswith("bump-") or "-final" not in code.load(codes[0])["label"]:
            return super().settle(batch_id, codes)
        found = batch.Batch.open(batch_id)
        data = found.read()
        for code_id in codes:
            job = code.load(code_id)
            state = "failed" if job["flavour"] in self.failing else self.job_state
            if job["flavour"] in self.failing:  # as `record_checks` leaves a driverless final job whose check failed: the attempt's why and its result with the failed check's log
                directory = os.path.join(code.job_dir(code_id), "attempts", "1")
                write(directory, "checks/backend-ops.log", "the check's log\n")
                write(directory, "result.json", json.dumps({"n": 1, "driver": None, "outcome": "failed", "why": "checks failed: backend-ops", "build_log": None,
                                                           "checks": [{"name": "backend-ops", "passed": False, "log": os.path.join(directory, "checks", "backend-ops.log")}]}))
                job["attempts"].append({"n": 1, "driver": None, "outcome": "failed", "why": "checks failed: backend-ops"})
                code.set_state(job, "failed", "no driver has attempts left; the last attempt: checks failed: backend-ops")
                continue
            job["attempts"].append({"n": 1, "driver": None, "outcome": state, "why": None})
            code.set_state(job, state, None if state == "passed" else "a check failed")
        for entry in data["speed"]:
            directory = os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"])
            os.makedirs(directory)
            def arm(median):
                """The figures of an arm, or null for an arm that had no request left to judge (a median of None), as `seriesresult._cell` describes it."""
                return None if median is None else {"n": 10, "median": median, "min": median - 5, "max": median + 5, "worst": median - 5}

            def cell(workload, word):
                found = {"old": (100.0, 101.0), "new": (105.0, 106.0), "rel": 0.05, **self.figures.get(workload, {})}
                described = {"old": {f"old{n}": arm(median) for n, median in enumerate(found["old"], 1)}, "new": {f"new{n}": arm(median) for n, median in enumerate(found["new"], 1)},
                             "target": None, "reached": None}
                if word.startswith("not evaluated"):  # a cell that was not evaluated has no verdict figures at all
                    return described
                return {**described, "pooled_diff": 5.0, "rel": found["rel"], "old_gap": 0.1, "new_gap": 0.2}

            write(directory, "RESULT.json", json.dumps({"compare": [{workload: {**cell(workload, word), "word": word} for workload, word in self.words.items()}], "arms": {"old1": {"prompt_reading": {}}}}))
            entry["state"] = "done"
            state, why = self.numerics.get(entry["spec"]["model_id"], ("passed", None))
            entry["numerics"] = batch.numerics_record(entry, state, why)
        found.write(data)

    def replayed_bump(self, family="llama", tag="b101"):
        """A bump to a new commit that changes none of the three patches' files: each applies, so the replay is done, and the first call of a test makes the patches."""
        if not self.patch_count:
            self.three_patches()
        self.moves_on(tag, {"README.md": f"newer than {tag}\n"})
        return bump.new(family, to=tag, note=self.notes.append)

    def patch_texts(self, bump_id):
        directory = os.path.join(bumpfile.bump_dir(bump_id), "patches")
        return "".join(read(directory, name) for name in sorted(os.listdir(directory)))

    def nothing_was_made(self):
        self.assertEqual((os.path.exists(code.code_root()), os.path.exists(batch.batch_root())), (False, False))
        self.assertFalse(os.path.exists(os.path.join(paths.campaign_root(), "bump-p1-v")))


class RepairBase(FinalBase):
    """A bump whose final batch is done and whose HIP final job failed its checks (the Vulkan one passed), and a `batch.run` that settles the repair job the way the test says."""

    REPAIRED = with_line(with_line(LINES, 20, "line 20 by firemine"), 21, "line 21 repaired")  # the third file as the series leaves it, and one line more

    def setUp(self):
        super().setUp()
        self.failing = {"hip"}

    def failed_bump(self, tag="b101"):
        bump_id = self.replayed_bump(tag=tag)
        self.assertEqual(bumpfinal.run(bump_id, ["v"], "local", note=self.notes.append), "replayed")
        self.assertEqual([code.load(code_id)["state"] for code_id in bumpfile.load(bump_id)["final"]["jobs"].values()], ["passed", "failed"])
        return bump_id

    def repair(self, bump_id, flavour="hip", driver="local", **kwargs):
        return bumpfinal.repair(bump_id, flavour, driver, note=self.notes.append, **kwargs)

    def repaired(self, text=None):
        """The repair job passes: its session changed the third file."""
        return self.passes(THIRD, text or self.REPAIRED)


LLAMA_DOC = """# Multi-engine

## Before the patches

The pin is b100 here, in prose.

## llama.cpp patches

`scripts/llama-patches` holds firemine's changes, ported to the pin `b100`.

| Patch | What changes |
|---|---|
| 0001 | other: the first |
| 0002 | vulkan: the second |
| 0003 | third: the third |

The old 0004 is gone.

## After the patches

Nothing about the pin.
"""
STRATA_README = """# Patches to upstream Strata v0.2.1 for `strata-q4`

- A patch is a file named `NNNN-what-it-does.patch`.

| Patch | What | Checked |
|---|---|---|
| 0001-other-first | the first, with a pipe \\| in it | first checked |
| 0002-vulkan-second | the second | second checked (docs/amd-rdna3.md) |
| 0003-third-third | the third | third checked |

Dropped at the move from v0.2.0 to v0.2.1 (2026-11-01), because upstream has them: an old one.

Data and tools that stay beside the engine are not patches.
"""
RECORD_DOC = "# Record\n\nearlier text that names b100\n\n## What would make the models faster here\n\nlater\n"
PROBE_ANSWER = {"label": "quick-cold", "prompt_sha": "a" * 64, "text": "The answer", "reasoning": "", "draft": None,
                "tokens": [["The", -0.1, [["The", -0.1], ["A", -2.0]]], [" answer", -0.3, [[" answer", -0.3], [" reply", -1.5]]]]}


class AdoptBase(FinalBase):
    """A bump that was run to its end (its final batch is done, its patches are a clean one, a ported one and a dropped one) and the repository that it is adopted into: a git repository
    of its own with the family's build script (executable, a comment line naming the old ref, a `PIN=` with its comment), its patch files, the documents that name the old ref and the record
    file. The real build script is replaced by a function that records its calls (and, with `build_error`, fails)."""

    FAMILY, OLD_TAG, NEW_TAG, MEASURED = "llama", "b100", "b101", "v"

    def setUp(self):
        super().setUp()
        self.repo = os.path.join(self.scratch, "repo")
        self.script = os.path.join(self.repo, "scripts", "build-fake.sh")
        self.patch_dir = os.path.join(self.repo, "scripts", "fake-patches")
        os.makedirs(self.patch_dir)
        self.script_text = (f"#!/usr/bin/env bash\n# The comment block that the driver rewrites; before it: {self.OLD_TAG}\nPIN={self.pin}   # tag {self.OLD_TAG}, 2026-12-01\n"
                            f"UPSTREAM=file://{self.up}\nGEOMETRY=none\n")
        write(self.repo, "scripts/build-fake.sh", self.script_text)
        os.chmod(self.script, 0o755)
        trees.FAMILIES["llama"] = trees.Family("llama", self.checkout, self.script, self.patch_dir)
        self.documents = {"docs/multi-engine.md": LLAMA_DOC, "docs/amd-rdna3.md": RECORD_DOC, "README.md": f"Readme: the engines run {self.OLD_TAG}.\n",
                          "docs/notes.md": f"line one\nthe pin {self.OLD_TAG} is old\n",
                          "overgear/code.py": f"# works with {self.OLD_TAG}\n", "tests/test_x.py": "nothing\n", "other.md": "unrelated\n"}
        for name, text in self.documents.items():
            write(self.repo, name, text)
        self.builds: list = []
        self.options: list = []  # the options that each call of the build script had
        self.build_error = None
        self.on_build = None  # a function that the fake build script calls first: what happens in the lab while the real one would run
        self.upstream_extra: dict = {}  # files that the new upstream commit has besides the ones every test of this class moves
        self.real_build = bumpadopt._run_build
        patcher = mock.patch.object(bumpadopt, "_run_build", self.fake_build)
        patcher.start()
        self.addCleanup(patcher.stop)

    def fake_build(self, family, repo, log, note, *options):
        self.builds.append((family, repo, log, read(repo, "scripts/build-fake.sh")))
        self.options.append(list(options))
        if self.on_build:
            self.on_build()
        if self.build_error:
            raise bumpfile.BumpError(self.build_error)

    def repo_git(self, *args, **kwargs):
        return git(self.repo, *args, **kwargs)

    def commit_repo(self, subject="the repository"):
        self.repo_git("add", "-A")
        self.repo_git("commit", "-q", "-m", subject)

    def adopt(self, bump_id, **kwargs):
        kwargs.setdefault("repo", self.repo)
        kwargs.setdefault("note", self.notes.append)
        return bumpadopt.adopt(bump_id, **kwargs)

    def mixed_bump(self, models=None):
        """The first patch applies, the second is ported (upstream changed its context) and the third is upstream's (it has the change): the bump is run to its end, and the repository is
        committed with the old patch files."""
        if not self.repo_git("rev-parse", "--is-inside-work-tree", check=False):
            self.repo_git("init", "-q", "-b", "main")
        self.three_patches()
        self.commit_repo()
        self.moves_on(self.NEW_TAG, {VULKAN: with_line(LINES, 8, "line 8 changed upstream"), THIRD: self.patch_text(THIRD, 20, "line 20 by firemine"), "common/arg.cpp": "flags\n",
                                     **self.upstream_extra}, "upstream moves on")
        bump_id = bump.new(self.FAMILY, to=self.NEW_TAG, note=self.notes.append)
        self.outcomes = [self.passes(VULKAN, self.ported_second())]
        self.assertEqual(bumpfinal.run(bump_id, models or [self.MEASURED], "local", note=self.notes.append), "replayed")
        self.assertEqual(self.patches_of(bump_id), [(self.a, "clean"), (self.b, "ported"), (self.c, "upstream")])
        return bump_id

    def repaired_bump(self, build="hip"):
        """The mixed bump whose final job of `build` failed its checks, repaired (the repair job changed line 12 of the file the first patch changes), and run again: the new final passed."""
        self.failing = {build if self.FAMILY == "llama" else None}
        bump_id = self.mixed_bump()
        self.failing = set()
        self.outcomes = [self.passes(OTHER, with_line(with_line(LINES, 5, "line 5 by firemine"), 12, "line 12 repaired"))]
        self.assertEqual(bumpfinal.repair(bump_id, build if self.FAMILY == "llama" else None, "local", note=self.notes.append), "repaired")
        self.assertEqual(bumpfinal.run(bump_id, [self.MEASURED], "local", note=self.notes.append), "replayed")
        return bump_id

    def status(self):
        return sorted(self.repo_git("status", "--porcelain").splitlines())

    def final_job(self, bump_id, build=None):
        """The id of the final job of a build (llama.cpp: `vulkan`, the default, or `hip`; a Strata family has one)."""
        jobs_ = bumpfile.load(bump_id)["final"]["jobs"]
        return jobs_[build or ("vulkan" if self.FAMILY == "llama" else self.FAMILY)]

    def arm(self, slug, name, variant, answers=None, extra_argv=(), **fields):
        """An arm of the probe command in the campaign: its `arm.json` and its `probe.json`. The command line names the program of the arm's build and a port of its own, and ends with the arm's own words."""
        directory = os.path.join(paths.campaign_root(), slug, "series", "probes", "arms", name)
        os.makedirs(directory)
        port = str(18100 + len(os.listdir(os.path.dirname(directory))))
        record = {"name": name, "engine": "llama-vulkan", "model_id": "v", "options": {"max_context": 4096, "spec": 3}, "config_patch": None, "variant": variant, "failed": None,
                  "argv": [f"/builds/{variant or 'pinned'}/bin/llama-server", "--port", port, "-c", "4096", *extra_argv], "env_set": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"},
                  "probe": {"requests": 1, "file": "probe.json"}, **fields}
        write(directory, "arm.json", json.dumps(record))
        write(directory, "probe.json", json.dumps(answers or [PROBE_ANSWER]))

    def series_lock(self, bump_id):
        """The `RUN.lock` of the bump's series, held by this test as a process that runs the series would hold it; the caller closes the handle."""
        directory = os.path.join(paths.campaign_root(), f"bump-{bump_id}-v", "series", "bump")
        handle = open(os.path.join(directory, "RUN.lock"), "a", encoding="utf-8")
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return handle

    def job(self, *dossier, pid=None, argv=("numerics-run", "t1"), name="j3") -> str:
        """The file of a job of the dossier (`("t1",)` of a campaign, `("duels", "nano3")` of a duel) that says `running`, for the process `pid` (this test's parent: one that lives)."""
        pid = os.getppid() if pid is None else pid
        write(os.path.join(paths.campaign_root(), *dossier, "jobs"), name + ".json",
              json.dumps({"id": name, "argv": list(argv), "pid": pid, "pid_start": gate.start_ticks(pid), "pgid": pid, "scope": None, "boot_id": None, "state": "running",
                          "started": "2026-12-18T10:00:00+01:00", "log": "", "status": None}))
        return os.path.join(paths.campaign_root(), *dossier, "jobs", name + ".json")


class Killed(BaseException):
    """The process ended here: nothing of the code under test handles it."""


class TwoFolders:
    """For a class of `AdoptBase`: the engine is a made-up build in the two folders of `scripts/build-place.sh` (`vulkan.a` and `vulkan.b`, `vulkan` leads to one of them), and what a folder was built from
    is in its stamp. The new version reads two architectures that the old one does not. The fake build script does with the folders what the real ones do: with no
    option it builds what the repository says now in the folder that is not in use, unless the one in use is that; with `--back` it leads the name to the other folder when that one was built so,
    also when the one in use was (an undo must not count on more), and it says that there is nothing to go back to when neither was."""

    RECORD = "docs/amd-rdna3.md"

    NOTHING = ("scripts/build-fake.sh failed with exit code 1; the last lines of undo-back.log:\nerror: the other build of build-llama/vulkan is not of 0123456789ab with these patches: there is "
               "nothing to go back to; run the script with no option to build it")

    def setUp(self):
        super().setUp()
        self.engine = os.path.join(self.scratch, f"build-{self.FAMILY}", "vulkan")
        self.config = {"data_dir": self.data_dir, "llama": {f"{self.FAMILY}-vulkan": {"server_bin": os.path.join(self.engine, "bin", "llama-server")}}}
        patcher = mock.patch.object(firemine_config, "load", lambda: self.config)
        patcher.start()
        self.addCleanup(patcher.stop)

    def build_in(self, letter, **stamp):
        """A build of what the repository says now in one of the two folders, `stamp` in place of what its stamp would say."""
        folder, family = f"{self.engine}.{letter}", trees.FAMILIES[self.FAMILY]
        write(folder, "bin/llama-server", "a program\n")
        write(folder, "architectures.txt", "llama\nqwen35\n" + ("newarch\notherarch\n" if trees.pin(self.FAMILY) != self.pin else ""))
        write(folder, "build-stamp.json", json.dumps({**build_stamp.stamp(family.build_script, family.patch_dir), **stamp}))  # last: no file is newer than it

    def lead_to(self, letter):
        os.symlink(f"vulkan.{letter}", self.engine + ".new")
        os.replace(self.engine + ".new", self.engine)

    def in_use(self):
        """The folder that the name leads to and the pin that it was built at."""
        return os.readlink(self.engine), json.loads(read(self.engine, "build-stamp.json"))["pin"]

    def fake_build(self, family, repo, log, note, *options):
        super().fake_build(family, repo, log, note, *options)
        spare = "b" if os.readlink(self.engine) == "vulkan.a" else "a"
        made = build_stamp.stamp(trees.FAMILIES[family].build_script, trees.FAMILIES[family].patch_dir)

        def holds(folder):
            path = os.path.join(folder, "build-stamp.json")
            found = json.loads(read(folder, "build-stamp.json")) if os.path.exists(path) else {}
            return (found.get("pin"), found.get("patches")) == (made["pin"], made["patches"])

        if "--back" in options:
            if holds(f"{self.engine}.{spare}"):
                self.lead_to(spare)
            elif not holds(self.engine):
                raise bumpfile.BumpError(self.NOTHING)
        elif not holds(self.engine):
            if not holds(f"{self.engine}.{spare}"):
                self.build_in(spare)
            self.lead_to(spare)

    def files(self):
        """Every file of the repository but git's own: path -> bytes."""
        found = {}
        for directory, names, files in os.walk(self.repo):
            names[:] = [name for name in names if name != ".git"]
            for name in files:
                with open(os.path.join(directory, name), "rb") as handle:
                    found[os.path.relpath(os.path.join(directory, name), self.repo)] = handle.read()
        return found

    def undo(self, bump_id, why=None, **kwargs):
        kwargs.setdefault("repo", self.repo)
        kwargs.setdefault("note", self.notes.append)
        return bumpadopt.undo(bump_id, why, **kwargs)

    def subjects(self):
        return self.repo_git("log", "--format=%s").splitlines()

    def section(self, heading):
        """The record of `docs/amd-rdna3.md` with this heading."""
        text = read(self.repo, self.RECORD)
        self.assertEqual(text.splitlines().count(heading), 1, heading)
        return text[text.index(heading + "\n"):].partition("\n## ")[0]


class CarryBase(TwoFolders, AdoptBase):
    """The engine at its pin with three patches in git, and a code job on it that passed, whose change measured faster: a batch with its entry, a series and a numerics. The mirror is never asked for."""

    GOAL = "Write line 15 of the Vulkan shader: one step for two. The rest stays."
    SUBJECT = "Write line 15 of the Vulkan shader"
    CARRIED = "0004-Write-line-15-of-the-Vulkan-shader.patch"
    TARGET = "vulkan"  # the build of the job; a Strata family has none

    def setUp(self):
        super().setUp()
        self.config.update(host="127.0.0.1", port=9)
        self.loaded = None  # the model that the chat has
        for target, name, value in ((launcher, "ready_model", lambda url, key: self.loaded), (scout, "mirror", mock.Mock(side_effect=AssertionError("a carry uses no network"))),
                                    (scout, "mirror_path", mock.Mock(side_effect=AssertionError("a carry has no mirror")))):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.repo_git("init", "-q", "-b", "main")
        self.three_patches()
        self.commit_repo()
        self.build_in("a")
        self.lead_to("a")
        self.before = self.files()

    def job(self, line=15, path=VULKAN, goal=None, words=None, numerics=("passed", None), model=None, state="passed", patches=None, change=None, **entry):
        """A code job of the engine of today that changed one line, and (`words`) a finished batch with its series and its numerics."""
        job = code.new(kind="patch", family=self.FAMILY, flavour=self.TARGET, patches=[self.a, self.b, self.c] if patches is None else patches, goal=goal or self.GOAL, checks=self.table["checks"], files_hint=[path])
        tree = job["tree"]["dest"]
        write(tree, path, change if change is not None else with_line(read(tree, path), line, f"line {line} by the job"))
        code.set_state(job, state, None if state == "passed" else "a check failed")
        if words != {}:
            self.measured(job["id"], words or {"u2": "faster", "u5": "no difference measured"}, numerics, model or self.MEASURED, **entry)
        return job["id"]

    def measured(self, code_id, words, numerics, model, **more):
        number = len(os.listdir(batch.batch_root())) + 1 if os.path.isdir(batch.batch_root()) else 1
        engine = {"llama": "llama-vulkan"}.get(self.FAMILY, self.FAMILY)
        entry = {**batch.speed_entry(code_id, f"loop-{number}", "r1", None, model, engine, {"max_context": 4096}, list(words), numerics=True, **more), "state": "done"}
        entry["numerics"] = batch.numerics_record(entry, *numerics) if numerics else True
        write(batch.batch_root(), f"b{number}/BATCH.json", json.dumps({"id": f"b{number}", "state": "done", "codes": [code_id], "speed": [entry]}))
        cells = {name: {"word": word, "old": {"old1": {"median": 100.0}}, "new": {"new1": {"median": 105.0}}, "target": None, "reached": None} for name, word in words.items()}
        write(paths.campaign_root(), f"loop-{number}/series/r1/RESULT.json", json.dumps({"compare": [cells], "arms": {}}))

    def carry(self, code_id):
        return bump.new(self.FAMILY, note=self.notes.append, carry=code_id)

    def run_carry(self, bump_id, models=(), driver="local"):
        return bumpfinal.run(bump_id, list(models), driver, note=self.notes.append)

    def carried(self, code_id=None, commit=True):
        """A change that went all the way."""
        bump_id = self.carry(code_id or self.job())
        self.assertEqual(self.run_carry(bump_id), "replayed", bumpfile.load(bump_id)["why"])
        self.adopt(bump_id)
        if commit:
            bumpadopt.commit(bump_id, repo=self.repo)
        return bump_id

    def refused(self, words, function, *args, **kwargs):
        with self.assertRaises(bumpfile.ERRORS) as caught:
            function(*args, **kwargs)
        self.assertRegex(str(caught.exception), words)
        return caught.exception


class NextBase(AdoptBase):
    """The second llama.cpp: a family with no patch, on which no registered model runs yet."""

    FAMILY = "llama-next"
    NEWER = {"README.md": "newer\n"}  # what upstream changed after the pin

    def setUp(self):
        super().setUp()
        self.next_patches = os.path.join(self.repo, "scripts", "next-patches")
        write(self.next_patches, "README.md", "# No patch yet\n\n| Patch | What | Checked |\n|---|---|---|\n")
        patcher = mock.patch.dict(trees.FAMILIES, {"llama-next": trees.Family("llama-next", self.checkout, self.script, self.next_patches, "llama")})
        patcher.start()
        self.addCleanup(patcher.stop)
        write(self.tables, "llama-next.json", json.dumps(self.table))
        self.repo_git("init", "-q", "-b", "main")
        self.commit_repo()
        self.moves_on(self.NEW_TAG, self.NEWER)

    def new_bump(self):
        return bump.new(self.FAMILY, to=self.NEW_TAG, note=self.notes.append)

    def measured_bump(self):
        """A bump that was run to its end with no model."""
        bump_id = self.new_bump()
        self.assertEqual(bumpfinal.run(bump_id, [], note=self.notes.append), "replayed")
        return bump_id

    def undo(self, bump_id, note=None):
        return bumpadopt.undo(bump_id, note=note or self.notes.append, repo=self.repo)

    def waiting(self, happens):
        """The `note` of a command that finds the card held by another program: `happens()` once its wait has begun, and then the card is free."""
        os.makedirs(os.path.dirname(paths.gpu_lock_path()), exist_ok=True)
        holder = open(paths.gpu_lock_path(), "a", encoding="utf-8")
        self.addCleanup(holder.close)
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def note(text):
            if text == gate.LOCK_WAIT_NOTE:
                happens()
                holder.close()
            self.notes.append(text)

        return note

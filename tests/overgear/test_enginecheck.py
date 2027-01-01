"""Tests of the `engines` phase.

Nothing leaves the machine and no model runs: the campaigns live in a temporary `XDG_CACHE_HOME`, their `intake.json` is made by hand (the keys `phases.intake` writes), the
build scripts of the engine families are fake ones that hold `PIN=` (as test_trees.py makes them), and the "upstream" of `--upstream` is a repository in a temporary directory that
the scout's mirror clones (`ScoutBase` of test_scout.py: `UPSTREAM=file://...`).
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import unittest
import urllib.request
from unittest import mock

from firemine.registry import Registry
from overgear import campaign, cli, enginecheck, flags, fsio, paths, phases, prscout, scout, trees
from overgear.campaign import Campaign

from .documents import doc, flat, section
from .test_prscout import NOW, FakeGitHub, comment, files, issue_item, pull, search_item
from .test_scout import LINES, TABLE, ScoutBase, git, write
from .test_flags import FIXTURES, config as launcher_config

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARCH = "foo2"
SKIP_QUALITY = "not run in this test"
# What the matrix says of a Strata engine for a file that is not its architecture (firemine/matrix.py), and of a llama.cpp engine that is not built (arms.row_findings).
STRATA_BLOCKED = "GGUF architecture 'foo2' is not supported: strata-q4 runs only Qwen4-35B-A3B GGUFs (architecture 'qwen4exp')"
NOT_BUILT = "llama-vulkan is not built: scripts/build-llama.sh"
# What the matrix's architecture gate says of a llama.cpp build for a file it reads and for one it does not (firemine/matrix.py, `gate("architecture", ...)`): the words are the matrix's, the
# tests only need them to travel from `intake.json` to the report.
READS = "llama-vulkan: GGUF architecture 'foo2' is read by this build"
NOT_READ = "GGUF architecture 'qwen9' is not read by the build of llama-vulkan (its list has no entry for it)"


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def gate(ok: bool | None, message: str | None = None, read_by=()):
    """The `architecture` of an engine row: what the matrix's gate said (`ok`, with `message` and the engines that read the model, `read_by`), or None for an engine whose row has no
    such gate."""
    return None if ok is None else {"ok": ok, "message": message or (READS if ok else NOT_READ), "read_by": list(read_by)}


def row(runnable: bool, supported: bool | None = None, problems=(), memory=(), architecture=None) -> dict:
    """An engine row of `intake.json`, in the keys `phases._row_document` writes; `architecture` is `gate(...)` (no gate by default)."""
    supported = runnable if supported is None else supported
    return {"eligible": runnable, "supported": supported, "runnable": runnable, "usable": runnable and not problems and not memory, "problems": list(problems),
            "memory_problems": list(memory), "architecture": architecture, "config": {}, "warnings": [], "estimate": None}


class EnginesBase(ScoutBase):
    """A temporary XDG_CACHE_HOME (the campaign root), the fake families of the build scripts, and an upstream whose history names the architecture in some of its commits.

    Only the `llama` family has an upstream that can be cloned (`self.up`): a test that looks at the upstream (`upstream=True`) must not have a row of another family, whose
    fake upstream is an address that does not exist."""

    default_rows = None  # the rows of a campaign made without `rows`: a runnable llama.cpp row and a blocked Strata row

    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.scratch, "xdg")})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("OVERGEAR_JOB", None)
        self.models = os.path.join(self.scratch, "models")
        os.makedirs(self.models)
        self.config = {"data_dir": self.data_dir}
        self.start_prscout()
        # Five families, as the real ones: llama's script is the one of ScoutBase (its upstream is `self.up`), llama-next's holds a later pin of the same upstream and shares the mirror,
        # the others hold a pin and an upstream that is not reachable.
        self.pins = {"llama": self.pin, "llama-next": self.pin, "llama-fm": "f" * 40, "strata": "5" * 40, "strata-q4": "4" * 40}
        for name in ("llama-fm", "strata", "strata-q4"):
            write(self.scratch, "scripts/build-%s-fake.sh" % name, "#!/usr/bin/env bash\nPIN=%s   # tag fake\nUPSTREAM=https://example.invalid/%s.git\n" % (self.pins[name], name))
        self.set_families()

    def start_prscout(self) -> None:
        """The phase asks `overgear.prscout` for the open pull requests and the open bugs, which speaks to api.github.com: here it speaks to a fake one on loopback (`FakeGitHub`, as
        test_prscout.py does), and a request to any other host fails the test before it leaves the machine. The card is given (the launcher's hardware reading is not made), and
        `prscout.run` and `prscout.issues` are spies that keep what they were asked and add the fake's address and a clock to what the phase gives."""
        self.github = FakeGitHub()
        self.addCleanup(self.github.close)
        real_open = urllib.request.OpenerDirector.open

        def only_loopback(opener, request, *arguments, **keywords):
            url = request if isinstance(request, str) else request.full_url
            self.assertTrue(url.startswith("http://127.0.0.1:"), f"a test would have sent {url}")
            return real_open(opener, request, *arguments, **keywords)

        real_run = prscout.run
        self.prscout_asked = []

        def run(family, **keywords):
            self.prscout_asked.append((family, keywords))
            return real_run(family, base_url=self.github.url, clock=lambda: NOW, **keywords)

        real_issues = prscout.issues
        self.issues_asked = []

        def issues(family, names):
            self.issues_asked.append((family, names))
            return real_issues(family, names, base_url=self.github.url, clock=lambda: NOW)

        for target, name, value in ((urllib.request.OpenerDirector, "open", only_loopback), (prscout, "run", run), (prscout, "issues", issues),
                                    (prscout, "machine_card", lambda: prscout.card("gfx1100"))):
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("GITHUB_TOKEN", None)

    def github_world(self, arch: str = "qwen9") -> None:
        """Niko1221/Strata with one open pull request that names `arch`, whose comment measures it on this card (the shapes of test_prscout.py's world, cut down to one)."""
        self.github.routes["/repos/Niko1221/Strata"] = {"full_name": "Niko1221/Strata", "fork": False, "default_branch": "main"}
        item = search_item(4242, "[Engine] a native engine for %s" % arch, "Runs %s models." % arch, comments=1, user="alice")
        self.github.search(lambda q: [item] if "is:open" in q and arch in q else [])
        self.github.pull("Niko1221/Strata", 4242, pull(4242, 900, 10, 2, head_sha="a" * 40, head_repo="alice/Strata", mergeable_state="clean"),
                         [comment(1, "bob", "RX 7900 XTX, %s: tg 66-71 tok/s" % arch, 4242)], files(("engine/src/%s/CMakeLists.txt" % arch, "added", 40, 0), ("engine/src/%s/engine.cu" % arch, "added", 860, 10)))

    def on_github(self, *names: str) -> None:
        """The families `names` have a build script whose `UPSTREAM=` is Niko1221/Strata on GitHub and a table (prscout reads the table's watched paths)."""
        for name in names:
            write(self.scratch, "scripts/build-%s-fake.sh" % name, "#!/usr/bin/env bash\nPIN=%s   # tag fake\nUPSTREAM=https://github.com/Niko1221/Strata.git\n" % self.pins[name])
            self.write_table(TABLE, family=name)

    def github_bugs(self, *items) -> None:
        """Niko1221/Strata with `items` as what a search for open issues finds."""
        self.github.routes["/repos/Niko1221/Strata"] = {"full_name": "Niko1221/Strata", "fork": False, "default_branch": "main"}
        self.github.search(lambda q: list(items) if "is:issue is:open" in q else [])

    def register(self, name: str, arch: str, start: dict | None = None) -> None:
        """A model of the architecture `arch` in the launcher's registry, with `start` as the start that was adopted for it."""
        path = os.path.join(self.models, name + ".gguf")
        registry = Registry(self.data_dir)
        registry.add({"id": name, "name": name, "path": path, "files": [path], "arch": arch})
        if start is not None:
            registry.set_start(name, start)

    def set_families(self) -> None:
        families = {"llama": trees.Family("llama", self.checkout, self.script, self.patch_dir)}
        for name in ("llama-fm", "strata", "strata-q4"):
            families[name] = trees.Family(name, os.path.join(self.scratch, "cache", name), os.path.join(self.scratch, "scripts", "build-%s-fake.sh" % name), self.patch_dir)
        self.next_script = os.path.join(self.scratch, "scripts", "build-llama-next-fake.sh")
        families["llama-next"] = trees.Family("llama-next", os.path.join(self.scratch, "cache", "llama-next"), self.next_script, self.patch_dir, "llama")  # one mirror for both
        self.start_patch(trees, "FAMILIES", families)
        self.write_table(TABLE, family="llama-next")
        self.pin_llama_next(self.pin)

    def pin_llama_next(self, pin: str) -> None:
        """The script of `llama-next` holds `pin` of the same upstream (a later commit than the pin of `llama`)."""
        write(self.scratch, "scripts/build-llama-next-fake.sh", "#!/usr/bin/env bash\nPIN=%s   # tag next\nUPSTREAM=file://%s\n" % (pin, self.up))
        self.pins["llama-next"] = pin

    def history(self):
        """After the pin: a subject that names the architecture (in capitals), a commit that names it only in a path, one that names it only in its body, one that names
        it nowhere, and a merge whose side commit adds a file of the architecture (the merge is one commit of the first-parent line, its subject does not name it)."""
        self.c = {}
        self.c["subject"] = self.commit("Add FOO2 support to the loader", {"src/models/other.cpp": LINES + "a\n"})
        self.c["path"] = self.commit("tune the loader", {"src/models/foo2.cpp": LINES})
        self.c["body"] = self.commit("refactor the graph", {"tools/server/server.cpp": LINES + "b\n"}, body="This also fixes the foo2 graph.")
        self.c["nothing"] = self.commit("tidy the server", {"tools/server/server.cpp": LINES + "c\n"})
        git(self.up, "checkout", "-q", "-b", "side")
        self.commit("a side commit", {"src/models/foo2-moe.cpp": LINES})
        git(self.up, "checkout", "-q", "master")
        git(self.up, "merge", "--no-ff", "-q", "side", "-m", "Merge pull request #5 from side")
        self.c["merge"] = git(self.up, "rev-parse", "HEAD").strip()
        self.head = self.c["merge"]

    # the campaign
    def make_campaign(self, slug: str = "m1", arch: str = ARCH, rows: dict | None = None, choice: str | None = "llama-vulkan", intake: str = "done", quality: str = "skipped") -> Campaign:
        """A campaign for a small file, its intake closed (`intake`: done, running, pending) with an `intake.json` of `rows`, and its quality phase `skipped`, `done` or left as it is."""
        path = os.path.join(self.models, "%s.gguf" % slug)
        with open(path, "wb") as handle:
            handle.write(b"gguf")
        c = Campaign.create(paths.campaign_root(), path, "Q8_0", 4096, slug)
        if rows is None:
            rows = self.default_rows or {"llama-vulkan": row(True), "strata": row(False, problems=[STRATA_BLOCKED])}
        if intake != "pending":
            c.start_phase("intake")
            fsio.write_json(os.path.join(c.dir, "intake.json"), {"slug": slug, "model": {"id": "m", "name": "m", "path": path, "arch": arch}, "choice": choice, "engines": rows})
        if intake == "done":
            c.decide("intake", "ok")
            if quality == "skipped":
                c.skip("quality", SKIP_QUALITY)
            elif quality == "done":
                c.start_phase("quality")
                c.decide("quality", "kept")
        return c

    def engines(self, slug: str = "m1", upstream: bool = False) -> dict:
        return enginecheck.engines(slug, upstream, self.config, note=self.notes.append)

    def files(self, c: Campaign) -> tuple:
        return os.path.join(c.dir, "engines", "ENGINES.json"), os.path.join(c.dir, "engines", "ENGINES.md")

    def status(self, slug: str = "m1") -> str:
        return Campaign.open(paths.campaign_root(), slug).state["phases"]["engines"]["status"]

    def diario(self, c: Campaign) -> str:
        return slurp(os.path.join(c.dir, "DIARIO.md"))

    def run_cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()


class RowsTest(EnginesBase):
    def test_engines_lists_each_row_with_its_pin(self):
        c = self.make_campaign(rows={"llama-vulkan": row(True, architecture=gate(True)),
                                     "llama-hip": row(False, problems=["not built: scripts/build-llama.sh"], memory=["the weights do not fit"], architecture=gate(True)),
                                     "strata": row(False, supported=False, problems=[STRATA_BLOCKED], architecture=gate(False, STRATA_BLOCKED)),
                                     "strata-q4": row(False, supported=False, problems=["no pack"])})
        found = self.engines()
        self.assertEqual(found, read_json(self.files(c)[0]))
        self.assertEqual((found["arch"], found["choice"], found["upstream"]), (ARCH, "llama-vulkan", None))
        self.assertEqual([entry["engine"] for entry in found["rows"]], ["llama-vulkan", "llama-hip", "strata", "strata-q4"])  # the order of intake.json
        self.assertEqual([(entry["family"], entry["pin"]) for entry in found["rows"]],
                         [("llama", self.pins["llama"]), ("llama", self.pins["llama"]), ("strata", self.pins["strata"]), ("strata-q4", self.pins["strata-q4"])])
        self.assertEqual([entry["runnable"] for entry in found["rows"]], [True, False, False, False])
        self.assertEqual([entry["supported"] for entry in found["rows"]], [True, False, False, False])
        self.assertEqual(found["rows"][0]["blocking"], [])
        self.assertEqual(found["rows"][1]["blocking"], ["not built: scripts/build-llama.sh", "the weights do not fit"])  # what stands whatever the memory is, then the memory
        self.assertEqual(sorted(found["rows"][0]), ["arch_check", "blocking", "engine", "family", "pin", "read_by", "reads_arch", "runnable", "supported"])
        self.assertEqual([entry["reads_arch"] for entry in found["rows"]], [True, True, False, None])  # the matrix's gate of each row; an engine with none says None
        self.assertEqual([entry["arch_check"] for entry in found["rows"]][:3], [READS, READS, STRATA_BLOCKED])
        self.assertEqual(found["rows"][3]["arch_check"], "the matrix has no architecture gate for this engine: only a start proves that it reads the file")
        text = slurp(self.files(c)[1])
        for engine in ("llama-vulkan", "llama-hip", "strata", "strata-q4"):
            self.assertRegex(text, r"(?m)^\| %s \|" % re.escape(engine))
        for entry in found["rows"]:
            self.assertIn(entry["pin"][:12], text)
        self.assertIn(STRATA_BLOCKED, text)
        self.assertIn("not built: scripts/build-llama.sh; the weights do not fit", text)
        self.assertIn(ARCH, text)
        self.assertRegex(text, r"(?m)^\| llama-vulkan \| llama \| [0-9a-f]{12} \| yes \| yes \| yes \|\s*\|$")
        self.assertRegex(text, r"(?m)^\| strata \| strata \| [0-9a-f]{12} \| no \| no \| no \|")
        self.assertRegex(text, r"(?m)^\| strata-q4 \| strata-q4 \| [0-9a-f]{12} \| no gate \| no \| no \|")

    def test_the_phase_reads_no_checkout_and_no_table_of_architectures(self):
        """The matrix's gate says what each build reads: the phase asks git for nothing when the upstream is not asked for."""
        self.make_campaign(rows={"llama-vulkan": row(True, architecture=gate(True)), "llama-next-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False, NOT_READ))})
        with mock.patch.object(scout, "_run", side_effect=AssertionError("git was asked")), mock.patch.object(scout, "_git", side_effect=AssertionError("git was asked")):
            found = self.engines()
        self.assertEqual([(entry["engine"], entry["family"], entry["reads_arch"]) for entry in found["rows"]], [("llama-vulkan", "llama", True), ("llama-next-vulkan", "llama-next", False)])

    def test_the_engines_of_the_second_llama_cpp_have_the_family_and_the_pin_of_their_own(self):
        later = self.commit("a later commit of upstream", {"tools/server/server.cpp": LINES + "later\n"})
        self.pin_llama_next(later)
        self.make_campaign(rows={"llama-vulkan": row(True, architecture=gate(True)), "llama-next-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False, NOT_READ)),
                                 "llama-next-hip": row(False, supported=False, problems=[NOT_READ], architecture=gate(False, NOT_READ))})
        found = self.engines()
        self.assertEqual([(entry["engine"], entry["family"], entry["pin"]) for entry in found["rows"]],
                         [("llama-vulkan", "llama", self.pin), ("llama-next-vulkan", "llama-next", later), ("llama-next-hip", "llama-next", later)])
        self.assertEqual([entry["runnable"] for entry in found["rows"]], [True, False, False])

    def test_a_runnable_row_blocks_nothing_whatever_its_problems_say(self):
        """A row that is runnable may still carry findings (the context does not fit, the drafter is missing): they are the baseline's, and block no engine."""
        self.make_campaign(rows={"llama-vulkan": row(True, problems=["max_context 524288 does not fit"], memory=["less RAM left now"])})
        found = self.engines()
        self.assertEqual((found["rows"][0]["runnable"], found["rows"][0]["blocking"]), (True, []))
        self.assertIn("runs here", "\n".join(enginecheck.summary_lines(found)))

    def test_the_pins_are_read_from_the_build_scripts_when_the_phase_runs(self):
        c = self.make_campaign()
        write(self.scratch, "scripts/build-strata-fake.sh", "PIN=%s\nUPSTREAM=https://example.invalid/s.git\n" % ("7" * 40))
        found = self.engines()
        self.assertEqual({entry["engine"]: entry["pin"] for entry in found["rows"]}, {"llama-vulkan": self.pins["llama"], "strata": "7" * 40})
        self.assertEqual(read_json(self.files(c)[0]), found)

    def test_a_runnable_row_leaves_the_phase_running_for_the_driver_to_decide(self):
        c = self.make_campaign()
        self.engines()
        self.assertEqual(self.status(), "running")
        self.assertIn("engines started", self.diario(c))
        last = self.diario(c).split("\n## ")[-1]
        self.assertRegex(last, r"^\S+ engines\n")  # the last entry is the phase's own line
        self.assertIn("llama-vulkan", last)
        self.assertIn(self.files(c)[0], last)
        code, out, err = self.run_cli("decide", "m1", "engines", "llama-vulkan reads it")
        self.assertEqual((code, err), (0, ""))

    def test_the_markdown_says_which_engines_run_the_model_and_that_the_driver_decides(self):
        c = self.make_campaign()
        self.engines()
        text = slurp(self.files(c)[1])
        self.assertIn("1 of 2 engines run", text)
        self.assertIn('scripts/overgear decide m1 engines "<what you decided>"', text)

    def test_a_second_run_while_running_makes_the_files_again(self):
        c = self.make_campaign()
        self.engines()
        intake = read_json(os.path.join(c.dir, "intake.json"))
        intake["engines"]["strata"] = row(True)
        fsio.write_json(os.path.join(c.dir, "intake.json"), intake)
        found = self.engines()
        self.assertEqual([entry["runnable"] for entry in found["rows"]], [True, True])
        self.assertEqual(read_json(self.files(c)[0]), found)
        self.assertEqual(self.diario(c).count("engines started"), 1)


class NoEngineTest(EnginesBase):
    def test_no_engine_that_suits_the_model_stops_and_says_what_a_pin_bump_needs(self):
        """No row is `supported`, and the pinned llama.cpp does not read the architecture (`qwen9`: the matrix's gate of the llama row says so), so only a newer pin could run it.
        Upstream was not looked at, so the stop says to look."""
        arch = "qwen9"
        c = self.make_campaign(arch=arch, rows={"llama-vulkan": row(False, supported=False, problems=[NOT_READ, "llama-vulkan: the file is not one it loads"], architecture=gate(False)),
                                     "strata": row(False, supported=False, problems=[STRATA_BLOCKED], memory=["too big for the VRAM"], architecture=gate(False, STRATA_BLOCKED))},
                                choice=None)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines()
        message = str(caught.exception)
        self.assertTrue(message.startswith("no engine at its pin runs %s: run `scripts/overgear engines m1 --upstream`: when upstream of llama.cpp names %s since the pin, "
                                           "`scripts/overgear bump new llama --for-arch %s` makes the pin bump that brings it; the blocked rows: " % (arch, arch, arch)), message)
        self.assertIn("llama-vulkan (%s; llama-vulkan: the file is not one it loads)" % NOT_READ, message)  # the refused architecture first, then the matrix's other message
        self.assertIn("strata (%s; too big for the VRAM)" % STRATA_BLOCKED, message)
        self.assertIn(self.files(c)[1], message)
        # the files are written first, and the phase is left running (it is not closed: the driver decides what comes next)
        found = read_json(self.files(c)[0])
        self.assertEqual((found["arch"], found["choice"], found["upstream"]), (arch, None, None))
        self.assertEqual([entry["runnable"] for entry in found["rows"]], [False, False])
        text = slurp(self.files(c)[1])
        self.assertIn("No engine at its pin runs %s" % arch, text)
        self.assertIn("Run `scripts/overgear engines m1 --upstream`", text)  # the verdict says the same as the stop, as a sentence
        self.assertIn("`scripts/overgear bump new llama --for-arch %s`" % arch, text)
        self.assertEqual(self.status(), "running")
        self.assertIn("engines started", self.diario(c))
        self.assertRegex(self.diario(c).split("\n## ")[-1], r"^\S+ engines\n")

    def test_the_command_says_it_in_one_line_and_exits_1(self):
        c = self.make_campaign(rows={"strata": row(False, problems=["no pack"])})
        code, out, err = self.run_cli("engines", "m1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no engine at its pin runs foo2: no row is llama\.cpp.*; the blocked rows: strata \(no pack\); the report is ")
        self.assertEqual(err.count("\n"), 1)
        self.assertTrue(os.path.isfile(self.files(c)[0]))

    def test_a_row_without_a_reason_is_still_listed(self):
        self.make_campaign(rows={"strata": row(False)})
        with self.assertRaisesRegex(phases.PhaseError, r"strata \(no reason in intake\.json\)"):
            self.engines()


class BlockedTest(EnginesBase):
    """Rows that suit the model and are not runnable are blocked by what is not the architecture: the memory left when `intake` ran (judged on the raw MemAvailable, the launcher's engine's
    RAM not counted back) or a build that is missing. That is no pin bump: the phase ends as usual and the driver decides."""

    memory_rows = {"llama-vulkan": row(False, supported=True, memory=["the weights do not fit the RAM left now"], architecture=gate(True)),
                   "strata": row(False, supported=False, problems=[STRATA_BLOCKED], architecture=gate(False, STRATA_BLOCKED))}

    def test_rows_that_the_memory_alone_blocks_are_no_verdict_on_the_pin(self):
        c = self.make_campaign(rows=self.memory_rows, choice=None)
        found = self.engines()  # no PhaseError
        self.assertEqual([(entry["runnable"], entry["supported"], entry["reads_arch"]) for entry in found["rows"]], [(False, True, True), (False, False, False)])
        self.assertEqual(found["rows"][0]["blocking"], ["the weights do not fit the RAM left now"])
        self.assertEqual(enginecheck.outcome(found["rows"]), enginecheck.BLOCKED)
        self.assertEqual(self.status(), "running")
        self.assertEqual(read_json(self.files(c)[0]), found)
        said = "\n".join(enginecheck.summary_lines(found))
        self.assertIn("0 of 2 engines run the model at their pins\n", said + "\n")
        self.assertIn("no engine runs it now, but 1 engine suits the model: llama-vulkan (the weights do not fit the RAM left now); what blocks it is not the architecture", said)
        text = slurp(self.files(c)[1])
        verdict = text[text.index("## Verdict"):]
        self.assertIn("No engine runs the model according to `intake.json`, but 1 engine suits the model: `llama-vulkan`", verdict)
        self.assertIn("not the architecture", verdict)
        self.assertIn("raw MemAvailable", verdict)
        self.assertIn("`baseline` judges the engines again", verdict)
        self.assertIn("`scripts/build-llama.sh`", verdict)
        self.assertIn('scripts/overgear decide m1 engines "<what you decided>"', verdict)
        self.assertNotIn("cannot be installed", verdict)
        self.assertNotIn("No engine at its pin runs", text)

    def test_rows_that_are_not_built_are_blocked_the_same_way(self):
        c = self.make_campaign(rows={"llama-vulkan": row(False, supported=True, problems=[NOT_BUILT]), "llama-hip": row(False, supported=True, problems=["llama-hip is not built"])}, choice=None)
        found = self.engines()
        self.assertEqual(enginecheck.outcome(found["rows"]), enginecheck.BLOCKED)
        self.assertIn("no engine runs it now, but 2 engines suit the model: llama-vulkan (%s); llama-hip (llama-hip is not built); what blocks them" % NOT_BUILT,
                      "\n".join(enginecheck.summary_lines(found)))
        self.assertIn("2 engines suit the model: `llama-vulkan`, `llama-hip`", slurp(self.files(c)[1]))

    def test_only_the_rows_that_suit_the_model_are_named_as_blocked(self):
        c = self.make_campaign(rows={"llama-vulkan": row(False, supported=True, problems=[NOT_BUILT]), "strata": row(False, supported=False, problems=[STRATA_BLOCKED])}, choice=None)
        found = self.engines()
        said = "\n".join(enginecheck.summary_lines(found))
        self.assertIn("1 engine suits the model: llama-vulkan (%s);" % NOT_BUILT, said)
        self.assertNotIn("1 engine suits the model: llama-vulkan (%s); strata" % NOT_BUILT, said)
        self.assertIn("1 engine suits the model: `llama-vulkan`", slurp(self.files(c)[1]))

    def test_the_command_exits_0_and_leaves_the_decision_to_the_driver(self):
        c = self.make_campaign(rows=self.memory_rows, choice=None)
        code, out, err = self.run_cli("engines", "m1")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("no engine runs it now, but 1 engine suits the model", out)
        self.assertEqual(out.splitlines()[-1], 'next: scripts/overgear decide m1 engines "<what you decided>"')
        self.assertTrue(os.path.isfile(self.files(c)[0]))
        code, out, err = self.run_cli("decide", "m1", "engines", "llama-vulkan only waits for the memory")
        self.assertEqual((code, err), (0, ""))

    def test_a_runnable_row_leaves_no_blocked_line(self):
        self.make_campaign(rows={"llama-vulkan": row(True), "strata": row(False, supported=True, problems=["strata is not built"])})
        found = self.engines()
        self.assertEqual(enginecheck.outcome(found["rows"]), enginecheck.RUNS)
        self.assertNotIn("no engine runs it now", "\n".join(enginecheck.summary_lines(found)))

    def test_the_outcome_of_rows(self):
        def rows(*pairs):
            return [{"runnable": runnable, "supported": supported} for runnable, supported in pairs]

        self.assertEqual(enginecheck.outcome(rows((True, True), (False, False))), enginecheck.RUNS)
        self.assertEqual(enginecheck.outcome(rows((False, True), (False, False))), enginecheck.BLOCKED)
        self.assertEqual(enginecheck.outcome(rows((False, False), (False, False))), enginecheck.NONE)

    def test_a_llama_row_whose_build_does_not_read_the_architecture_is_not_blocked_by_memory(self):
        """The row is not `supported` when the matrix's gate refuses the architecture, whatever else blocks it: that is the verdict that asks for a pin bump."""
        self.make_campaign(arch="qwen9", rows={"llama-vulkan": row(False, supported=False, problems=[NOT_READ], memory=["the weights do not fit the RAM left now"], architecture=gate(False))},
                           choice=None)
        with self.assertRaisesRegex(phases.PhaseError, "no engine at its pin runs qwen9: run `scripts/overgear engines m1 --upstream`"):
            self.engines()


class ArchitectureGateTest(EnginesBase):
    """The architecture is a gate of the matrix for every engine, llama.cpp's included (each build lists what it reads): the phase takes the verdict of the row, and reads nothing itself."""

    def test_a_row_whose_gate_refuses_the_architecture_is_not_supported_and_says_why_first(self):
        c = self.make_campaign(arch="qwen9", rows={"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False)),
                                                   "llama-hip": row(False, supported=False, problems=[NOT_READ, "llama-hip is not built: scripts/build-llama.sh"], architecture=gate(False)),
                                                   "strata": row(False, supported=False, problems=[STRATA_BLOCKED], architecture=gate(False, STRATA_BLOCKED))}, choice=None)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines()
        message = str(caught.exception)
        self.assertTrue(message.startswith("no engine at its pin runs qwen9: run `scripts/overgear engines m1 --upstream`: when upstream of llama.cpp names qwen9 since the pin, "
                                           "`scripts/overgear bump new llama --for-arch qwen9` makes the pin bump that brings it; the blocked rows: llama-vulkan (%s)" % NOT_READ), message)
        found = read_json(self.files(c)[0])
        vulkan, hip, strata = found["rows"]
        for entry in (vulkan, hip):
            self.assertEqual((entry["runnable"], entry["supported"], entry["reads_arch"], entry["arch_check"]), (False, False, False, NOT_READ))
        self.assertEqual(vulkan["blocking"], [NOT_READ])
        self.assertEqual(hip["blocking"], [NOT_READ, "llama-hip is not built: scripts/build-llama.sh"])  # the architecture first, then what the matrix said
        self.assertEqual((strata["reads_arch"], strata["runnable"], strata["blocking"]), (False, False, [STRATA_BLOCKED]))
        text = slurp(self.files(c)[1])
        self.assertRegex(text, r"(?m)^\| llama-vulkan \| llama \| [0-9a-f]{12} \| no \| no \| no \| %s \|$" % re.escape(NOT_READ))
        self.assertIn("No engine at its pin runs qwen9", text)
        self.assertEqual(self.status(), "running")

    def test_a_row_whose_gate_passes_stays_as_the_matrix_made_it(self):
        c = self.make_campaign(arch="foo2", rows={"llama-vulkan": row(True, architecture=gate(True)), "llama-hip": row(True, architecture=gate(True, "llama-hip reads foo2"))})
        found = self.engines()
        self.assertEqual([(entry["runnable"], entry["supported"], entry["reads_arch"], entry["blocking"], entry["arch_check"]) for entry in found["rows"]],
                         [(True, True, True, [], READS), (True, True, True, [], "llama-hip reads foo2")])
        text = slurp(self.files(c)[1])
        self.assertRegex(text, r"(?m)^\| llama-vulkan \| llama \| [0-9a-f]{12} \| yes \| yes \| yes \|\s*\|$")
        self.assertIn("2 of 2 engines run", text)

    def test_the_gate_of_the_second_llama_cpp_that_defers_is_a_refusal_with_the_words_of_the_matrix(self):
        """A file that the first build reads is run by its engines: the second build's gate refuses it and names who reads it, and the model is still run."""
        deferred = "foo2 runs on llama-vulkan, which this build defers to"
        c = self.make_campaign(rows={"llama-vulkan": row(True, architecture=gate(True)),
                                     "llama-next-vulkan": row(False, supported=False, problems=[deferred], architecture=gate(False, deferred, ["llama-vulkan"]))}, choice="llama-vulkan")
        found = self.engines()  # no PhaseError: llama-vulkan runs it
        self.assertEqual([(entry["engine"], entry["runnable"], entry["supported"], entry["reads_arch"], entry["read_by"], entry["blocking"]) for entry in found["rows"]],
                         [("llama-vulkan", True, True, True, [], []), ("llama-next-vulkan", False, False, False, ["llama-vulkan"], [deferred])])
        self.assertIn("does not suit the model: %s" % deferred, "\n".join(enginecheck.summary_lines(found)))
        text = slurp(self.files(c)[1])
        self.assertIn(deferred, text)
        # the column is the gate's verdict, not a claim about the build: the second build reads foo2 and the gate refuses it, so the cell says who runs the model
        self.assertIn("| architecture gate passes |", text)
        self.assertNotIn("build reads the architecture", text)
        self.assertRegex(text, r"(?m)^\| llama-next-vulkan \| llama-next \| [0-9a-f]{12} \| no \(llama-vulkan reads it\) \| no \| no \| ")
        self.assertRegex(text, r"(?m)^\| llama-vulkan \| llama \| [0-9a-f]{12} \| yes \| yes \| yes \|")

    def test_the_cell_of_a_gate_that_fails_names_the_engines_that_read_the_model(self):
        for reading, cell in (([], "no"), (["llama-next-vulkan"], "no (llama-next-vulkan reads it)"),
                              (["llama-next-vulkan", "llama-next-hip"], "no (llama-next-vulkan, llama-next-hip read it)")):
            entry = {"reads_arch": False, "read_by": reading}
            self.assertEqual(enginecheck._reads_text(entry), cell)
        self.assertEqual(enginecheck._reads_text({"reads_arch": True, "read_by": []}), "yes")
        self.assertEqual(enginecheck._reads_text({"reads_arch": None, "read_by": []}), "no gate")

    def test_a_nemochonk_file_is_run_by_the_second_llama_cpp_and_refused_by_the_first(self):
        refused = "nemochonk is read by llama-next-vulkan, not by the build of llama-vulkan"
        c = self.make_campaign(arch="nemochonk", rows={"llama-vulkan": row(False, supported=False, problems=[refused], architecture=gate(False, refused, ["llama-next-vulkan", "llama-next-hip"])),
                                                      "llama-next-vulkan": row(True, architecture=gate(True, "nemochonk is read by this build")),
                                                      "llama-next-hip": row(True, architecture=gate(True, "nemochonk is read by this build"))}, choice="llama-next-vulkan")
        found = self.engines()
        self.assertEqual([(entry["engine"], entry["family"], entry["runnable"], entry["reads_arch"]) for entry in found["rows"]],
                         [("llama-vulkan", "llama", False, False), ("llama-next-vulkan", "llama-next", True, True), ("llama-next-hip", "llama-next", True, True)])
        self.assertEqual(enginecheck.outcome(found["rows"]), enginecheck.RUNS)
        self.assertIn("2 of 3 engines run the model at their pins: llama-next-vulkan, llama-next-hip", "\n".join(enginecheck.summary_lines(found)))
        self.assertEqual(self.status(), "running")
        self.assertTrue(os.path.isfile(self.files(c)[0]))

    def test_a_row_without_the_gate_says_so_and_a_row_that_is_not_an_intake_row_is_refused(self):
        found_text = self.make_campaign(rows={"llama-vulkan": row(True)})
        found = self.engines()
        self.assertEqual((found["rows"][0]["reads_arch"], found["rows"][0]["runnable"]), (None, True))
        self.assertRegex(slurp(self.files(found_text)[1]), r"(?m)^\| llama-vulkan \| llama \| [0-9a-f]{12} \| no gate \| yes \| yes \|\s*\|$")
        for number, bad in enumerate(("no", {"ok": "yes", "message": "m", "read_by": []}, {"ok": True, "read_by": []}, {"ok": True, "message": 7, "read_by": []}, 7,
                                      {"ok": True, "message": "m"}, {"ok": True, "message": "m", "read_by": "llama-vulkan"}, {"ok": True, "message": "m", "read_by": [1]})):
            with self.subTest(bad=bad):
                slug = "g%d" % number
                c = self.make_campaign(slug=slug)
                path = os.path.join(c.dir, "intake.json")
                doc = read_json(path)
                doc["engines"]["llama-vulkan"]["architecture"] = bad
                fsio.write_json(path, doc)
                code, out, err = self.run_cli("engines", slug)
                self.assertEqual((code, out), (1, ""))
                self.assertRegex(err, r"^overgear: .*intake\.json cannot be read as an intake: the `architecture` of the row of engine 'llama-vulkan'")
        c = self.make_campaign(slug="nokey")
        path = os.path.join(c.dir, "intake.json")
        doc = read_json(path)
        del doc["engines"]["llama-vulkan"]["architecture"]  # a row made before the gate was kept: there is no such row to read
        fsio.write_json(path, doc)
        code, out, err = self.run_cli("engines", "nokey")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"the `architecture` of the row of engine 'llama-vulkan'")

    def test_a_runnable_strata_row_keeps_the_phase_alive_when_the_llama_build_does_not_read_it(self):
        c = self.make_campaign(arch="qwen4exp", rows={"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False)),
                                                      "strata-q4": row(True, architecture=gate(True, "qwen4exp is run by strata-q4"))})
        found = self.engines()  # no PhaseError: strata-q4 reads it
        self.assertEqual([entry["runnable"] for entry in found["rows"]], [False, True])
        self.assertIn("1 of 2 engines run the model at their pins: strata-q4", "\n".join(enginecheck.summary_lines(found)))
        self.assertEqual(self.status(), "running")
        self.assertTrue(os.path.isfile(self.files(c)[0]))


class UpstreamTest(EnginesBase):
    default_rows = {"llama-vulkan": row(True)}

    def commits(self, found: dict, family: str = "llama") -> list:
        return [entry["subject"] for entry in found["upstream"][family]["commits"]]

    def test_upstream_counts_the_commits_that_name_the_arch(self):
        c = self.make_campaign()
        found = self.engines(upstream=True)
        entry = found["upstream"]["llama"]
        # the subject (any case), the path, the body and the merge that brings a file of the architecture: four; the commit that names it nowhere is not one
        self.assertEqual(entry["count"], 4)
        self.assertEqual(self.commits(found), ["Merge pull request #5 from side", "refactor the graph", "tune the loader", "Add FOO2 support to the loader"])  # newest first
        self.assertEqual([item["sha"] for item in entry["commits"]], [self.c[name][:7] for name in ("merge", "body", "path", "subject")])
        self.assertEqual((entry["pin"], entry["branch"], entry["head"]), (self.pin, "master", self.head))
        self.assertEqual(read_json(self.files(c)[0]), found)
        text = slurp(self.files(c)[1])
        self.assertIn("4 commits", text)
        self.assertIn("Add FOO2 support to the loader", text)
        self.assertIn(self.c["subject"][:7], text)
        self.assertNotIn("tidy the server", text)

    def test_two_commits_that_name_the_arch_and_one_that_does_not_make_a_count_of_two(self):
        self.make_campaign(arch="foo9")
        self.commit("foo9: the first", {"src/models/other.cpp": LINES + "x\n"})
        self.commit("something else", {"tools/server/server.cpp": LINES + "y\n"})
        self.commit("the second one for FOO9", {"tools/server/server.cpp": LINES + "z\n"})
        found = self.engines(upstream=True)
        self.assertEqual(found["upstream"]["llama"]["count"], 2)
        self.assertEqual(self.commits(found), ["the second one for FOO9", "foo9: the first"])

    def test_only_the_commits_after_the_pin_count(self):
        self.make_campaign(arch="base")  # `base` is the subject of the pin itself
        found = self.engines(upstream=True)
        self.assertEqual(found["upstream"]["llama"]["count"], 0)
        self.assertEqual(found["upstream"]["llama"]["commits"], [])
        self.assertIn("0 commits", slurp(self.files(Campaign.open(paths.campaign_root(), "m1"))[1]))

    def test_the_architecture_is_matched_as_text_not_as_a_pattern(self):
        self.make_campaign(arch="foo.2")  # a regular expression would match `foo2` and `fooX2` as well: the text matches the third only
        self.commit("fooX2: not it", {"tools/server/server.cpp": LINES + "p\n"})
        self.commit("foo2 neither", {"tools/server/server.cpp": LINES + "q\n"})
        self.commit("the FOO.2 one", {"tools/server/server.cpp": LINES + "r\n"})
        found = self.engines(upstream=True)
        self.assertEqual(self.commits(found), ["the FOO.2 one"])
        self.assertEqual(found["upstream"]["llama"]["count"], 1)

    def test_the_list_is_the_first_ten_and_the_count_is_all(self):
        self.make_campaign()
        for number in range(12):
            self.commit("foo2: step %d" % number, {"tools/server/server.cpp": LINES + "step %d\n" % number})
        found = self.engines(upstream=True)
        entry = found["upstream"]["llama"]
        self.assertEqual(entry["count"], 16)
        self.assertEqual(len(entry["commits"]), 10)
        self.assertEqual(entry["commits"][0]["subject"], "foo2: step 11")
        self.assertIn("16 commits", slurp(os.path.join(paths.campaign_root(), "m1", "engines", "ENGINES.md")))
        self.assertIn("10 of them", slurp(os.path.join(paths.campaign_root(), "m1", "engines", "ENGINES.md")))

    def test_each_family_is_looked_at_once_whatever_the_number_of_its_engines(self):
        self.make_campaign(rows={"llama-vulkan": row(True), "llama-hip": row(False, problems=["no"])})
        real = scout.mirror
        with mock.patch.object(scout, "mirror", side_effect=real) as made:
            found = self.engines(upstream=True)
        self.assertEqual(list(found["upstream"]), ["llama"])
        self.assertEqual([call.args[0] for call in made.call_args_list], ["llama"])  # one mirror, fetched once

    def test_the_two_llama_cpp_families_are_read_by_their_own_pins_in_the_one_mirror(self):
        """`llama-next` has a later pin of the same upstream: its count is of the commits after it, and the mirror of the lab is one directory."""
        later = self.commit("foo2: the second llama.cpp's pin", {"tools/server/server.cpp": LINES + "later\n"})
        self.pin_llama_next(later)
        self.commit("foo2: after the second pin", {"tools/server/server.cpp": LINES + "after\n"})
        self.make_campaign(rows={"llama-vulkan": row(True, architecture=gate(True)), "llama-next-vulkan": row(False, problems=["x"], architecture=gate(False, "refused"))})
        found = self.engines(upstream=True)
        self.assertEqual(list(found["upstream"]), ["llama", "llama-next"])
        self.assertEqual((found["upstream"]["llama"]["pin"], found["upstream"]["llama-next"]["pin"]), (self.pin, later))
        self.assertEqual((found["upstream"]["llama"]["count"], found["upstream"]["llama-next"]["count"]), (6, 1))
        self.assertEqual(self.commits(found, "llama-next"), ["foo2: after the second pin"])
        self.assertEqual(sorted(os.listdir(os.path.join(paths.lab_root(), "upstream"))), ["llama.git"])
        text = slurp(os.path.join(paths.campaign_root(), "m1", "engines", "ENGINES.md"))
        self.assertIn("### llama-next", text)

    def test_every_family_of_a_row_has_its_own_upstream_and_branch(self):
        other = os.path.join(self.scratch, "up-strata")
        git(self.scratch, "init", "-q", "-b", "main", other)
        git(other, "config", "uploadpack.allowFilter", "true")
        git(other, "config", "uploadpack.allowAnySHA1InWant", "true")
        write(other, "engine/src/a.cpp", "a\n")
        git(other, "add", "-A")
        git(other, "commit", "-q", "-m", "base")
        pin = git(other, "rev-parse", "HEAD").strip()
        write(other, "engine/src/b.cpp", "b\n")
        git(other, "add", "-A")
        git(other, "commit", "-q", "-m", "foo2: read the architecture")
        write(self.scratch, "scripts/build-strata-fake.sh", "PIN=%s\nUPSTREAM=file://%s\n" % (pin, other))
        self.write_table(dict(TABLE, branch="main"), family="strata")
        self.make_campaign(rows={"llama-vulkan": row(False, problems=["x"]), "strata": row(True)})
        found = self.engines(upstream=True)
        self.assertEqual(sorted(found["upstream"]), ["llama", "strata"])
        self.assertEqual(found["upstream"]["strata"]["branch"], "main")
        self.assertEqual(found["upstream"]["strata"]["pin"], pin)
        self.assertEqual(self.commits(found, "strata"), ["foo2: read the architecture"])
        self.assertEqual(found["upstream"]["llama"]["count"], 4)
        text = slurp(os.path.join(paths.campaign_root(), "m1", "engines", "ENGINES.md"))
        self.assertIn("strata", text.split("## Upstream")[1])
        self.assertIn("llama", text.split("## Upstream")[1])

    def test_the_mirror_is_not_made_without_the_option(self):
        c = self.make_campaign()
        with mock.patch.object(scout, "mirror", side_effect=AssertionError("the network was asked")):
            found = self.engines()
        self.assertIsNone(found["upstream"])
        self.assertFalse(os.path.exists(scout.mirror_path("llama")))
        self.assertNotIn("Upstream", slurp(self.files(c)[1]))

    def test_a_pin_that_is_not_in_the_history_of_the_branch_is_refused_and_the_phase_stays_pending(self):
        c = self.make_campaign()
        write(self.scratch, "scripts/build-fake.sh", "PIN=%s\nUPSTREAM=file://%s\n" % ("9" * 40, self.up))
        with self.assertRaisesRegex(scout.ScoutError, "the pin 999999999999 is not in the history of master"):
            self.engines(upstream=True)
        self.assertEqual(self.status(), "pending")
        self.assertFalse(os.path.exists(os.path.dirname(self.files(c)[0])))

    def test_a_mirror_that_cannot_be_made_leaves_the_phase_pending_and_says_it(self):
        c = self.make_campaign()
        self.write_script("file://%s" % os.path.join(self.scratch, "nowhere"))
        code, out, err = self.run_cli("engines", "m1", "--upstream")
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: git .*clone.* failed")
        self.assertEqual(self.status(), "pending")
        self.assertFalse(os.path.exists(os.path.dirname(self.files(c)[0])))

    def test_the_mirror_is_read_offline(self):
        """The list of commits needs trees and no blobs: a blobless mirror must not be asked for any (git would fetch one from the network)."""
        self.make_campaign()
        self.engines(upstream=True)  # the mirror exists now
        seen = []
        real = scout._run

        def watching(cwd, *args, **kwargs):
            seen.append((args[0], kwargs.get("offline")))
            return real(cwd, *args, **kwargs)

        with mock.patch.object(scout, "_run", watching):
            self.engines(upstream=True)
        self.assertIn(("log", True), seen)


class BumpAdviceTest(EnginesBase):
    """What the stop says of a pin bump: the command that brings the architecture when llama.cpp's upstream names it, and why there is none when it does not."""

    # `qwen9`: no llama.cpp build reads it (the matrix's gate of each llama.cpp row says so), and no other gate is the matter
    default_rows = {"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False)),
                    "llama-hip": row(False, supported=False, problems=[NOT_READ], architecture=gate(False))}
    command = "`scripts/overgear bump new llama --for-arch qwen9`"

    def stop(self, upstream: bool, **kwargs) -> tuple:
        """The campaign of `qwen9`: the PhaseError message and the text of ENGINES.md."""
        c = self.make_campaign(arch="qwen9", **kwargs)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines(upstream=upstream)
        return str(caught.exception), slurp(self.files(c)[1])

    def test_an_upstream_that_names_the_architecture_gives_the_bump_command(self):
        self.commit("qwen9: read the architecture", {"src/models/other.cpp": LINES + "q1\n"})
        self.commit("tidy the server", {"tools/server/server.cpp": LINES + "q2\n"})
        self.commit("more qwen9 work", {"tools/server/server.cpp": LINES + "q3\n"})
        message, text = self.stop(upstream=True)
        self.assertTrue(message.startswith("no engine at its pin runs qwen9: upstream of llama.cpp names qwen9 in 2 commits since the pin: %s makes the pin bump to the oldest tag "
                                           "that reads it, or says that no tag does yet; the blocked rows: " % self.command), message)
        self.assertEqual(message.count("\n"), 0)
        verdict = text[text.index("## Verdict"):]
        self.assertIn("No engine at its pin runs qwen9. Upstream of llama.cpp names qwen9 in 2 commits since the pin: %s makes the pin bump to the oldest tag that reads it, or says that no tag does yet. "
                      "Until an engine's pin reads the architecture, the model cannot be installed on this machine." % self.command, verdict)
        self.assertEqual(self.status(), "running")  # the files are written and the phase is left running, as for any stop

    def test_an_upstream_that_does_not_name_it_proposes_no_bump(self):
        message, text = self.stop(upstream=True)
        self.assertIn("no engine at its pin runs qwen9: upstream of llama.cpp has no commit since the pin that names qwen9, so no pin bump is proposed: the user decides; the blocked rows: ", message)
        self.assertNotIn("bump new", message)
        self.assertNotIn("bump new", text)
        self.assertIn("Upstream of llama.cpp has no commit since the pin that names qwen9", text)

    def test_without_the_option_the_stop_says_to_look_at_the_upstream_first(self):
        message, text = self.stop(upstream=False)
        self.assertIn("run `scripts/overgear engines m1 --upstream`: when upstream of llama.cpp names qwen9 since the pin, %s makes the pin bump that brings it" % self.command, message)
        self.assertIn("Run `scripts/overgear engines m1 --upstream`", text)

    def test_the_command_prints_the_stop_with_the_bump_command_on_one_line(self):
        self.commit("qwen9: read the architecture", {"src/models/other.cpp": LINES + "q1\n"})
        self.make_campaign(arch="qwen9")
        code, out, err = self.run_cli("engines", "m1", "--upstream")
        self.assertEqual(code, 1)
        self.assertEqual([line for line in out.splitlines() if not line.startswith("cloning ")], [])  # the progress of the mirror, and no report: the stop is the error
        self.assertRegex(err, r"^overgear: no engine at its pin runs qwen9: upstream of llama\.cpp names qwen9 in 1 commit since the pin: `scripts/overgear bump new llama --for-arch qwen9` makes ")
        self.assertEqual(err.count("\n"), 1)

    def test_an_architecture_name_that_a_shell_would_split_is_quoted(self):
        c = self.make_campaign(arch="(unknown)")
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines(upstream=False)
        self.assertIn("`scripts/overgear bump new llama --for-arch '(unknown)'`", str(caught.exception))

    def test_a_build_that_reads_the_architecture_gets_no_bump_command_whatever_upstream_says(self):
        """The gate of the llama row passes: another gate refuses the model (the file is not one the engine loads), and a newer pin does not change that. Even a commit of upstream
        that names the architecture is no reason for the command."""
        self.commit("foo2: more of it", {"src/models/other.cpp": LINES + "q1\n"})
        rows = {"llama-vulkan": row(False, supported=False, problems=["llama-vulkan: the file is not one it loads"], architecture=gate(True))}
        self.make_campaign(rows=rows)
        for upstream in (False, True):
            with self.subTest(upstream=upstream), self.assertRaises(phases.PhaseError) as caught:
                self.engines(upstream=upstream)
            self.assertIn("no engine at its pin runs foo2: llama.cpp at its pin already reads foo2, so what refuses the model is another gate, which a pin bump does not change, and "
                          "no pin bump is proposed: the user decides; the blocked rows: llama-vulkan (llama-vulkan: the file is not one it loads)", str(caught.exception))
            self.assertNotIn("bump new", str(caught.exception))
        text = slurp(os.path.join(self.scratch, "xdg", "firemine", "overgear", "m1", "engines", "ENGINES.md"))
        verdict = text[text.index("## Verdict"):]
        self.assertIn("No engine at its pin runs foo2. Llama.cpp at its pin already reads foo2, so what refuses the model is another gate, which a pin bump does not change, and no pin bump is "
                      "proposed: the user decides. Until an engine at its pin runs the model, the model cannot be installed on this machine.", verdict)
        self.assertNotIn("bump new", verdict)

    def test_llama_cpp_rows_with_no_architecture_gate_show_no_pin_that_lacks_it_and_get_no_bump_command(self):
        rows = {"llama-vulkan": row(False, supported=False, problems=["llama-vulkan: the file is not one it loads"]),
                "llama-next-hip": row(False, supported=False, problems=["llama-next-hip is not built"])}
        message, text = self.stop(upstream=False, rows=rows)
        self.assertIn("the matrix has no architecture gate for the llama.cpp rows (llama-vulkan, llama-next-hip), so no pin is shown to lack qwen9 and no pin bump is proposed: "
                      "the user decides", message)
        self.assertNotIn("bump new", message)

    def test_the_build_that_defers_is_no_pin_that_lacks_the_architecture(self):
        """`foo2` is read by the first build, and the second one defers to it: its gate refuses the file, and no pin of either lacks it."""
        deferred = "foo2 runs on llama-vulkan, which this build defers to"
        rows = {"llama-vulkan": row(False, supported=False, problems=["llama-vulkan: the file is not one it loads"], architecture=gate(True)),
                "llama-next-vulkan": row(False, supported=False, problems=[deferred], architecture=gate(False, deferred, ["llama-vulkan"]))}
        self.make_campaign(rows=rows)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines(upstream=False)
        self.assertIn("llama.cpp at its pin already reads foo2", str(caught.exception))
        self.assertNotIn("bump new", str(caught.exception))

    def test_a_refusal_that_names_the_engine_that_reads_the_model_is_no_pin_that_lacks_it_even_when_that_engine_has_no_gate(self):
        """The first build has no list of architectures (no gate in its row), and the second one defers to it, assuming that it reads what it read: the second build's gate is refused
        with `read_by`, so no pin is shown to lack the architecture, and no bump is proposed."""
        deferred = "foo2 is assumed to run on llama-vulkan (its build lists no architectures), which this build defers to"
        rows = {"llama-vulkan": row(False, supported=False, problems=["llama-vulkan: the file is not one it loads"]),
                "llama-next-vulkan": row(False, supported=False, problems=[deferred], architecture=gate(False, deferred, ["llama-vulkan"]))}
        self.make_campaign(rows=rows)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines(upstream=True)
        self.assertIn("llama.cpp at its pin already reads foo2", str(caught.exception))
        self.assertNotIn("bump new", str(caught.exception))

    def test_the_second_llama_cpp_has_its_own_command_and_its_own_count(self):
        """No build reads `qwen9`, and the rows are of the second family only: the command is its bump, which counts the commits after its own pin."""
        self.commit("qwen9: read the architecture", {"src/models/other.cpp": LINES + "q1\n"})
        later = self.commit("qwen9 again", {"tools/server/server.cpp": LINES + "q2\n"})
        self.pin_llama_next(later)
        self.commit("more qwen9 work", {"tools/server/server.cpp": LINES + "q3\n"})
        rows = {"llama-next-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False))}
        message, text = self.stop(upstream=True, rows=rows)
        self.assertTrue(message.startswith("no engine at its pin runs qwen9: upstream of llama.cpp names qwen9 in 1 commit since the pin: "
                                           "`scripts/overgear bump new llama-next --for-arch qwen9` makes the pin bump to the oldest tag that reads it"), message)
        self.assertNotIn("bump new llama --for-arch", message)

    def test_when_no_pin_of_either_llama_cpp_reads_it_both_bumps_are_named_with_their_counts(self):
        self.commit("qwen9: read the architecture", {"src/models/other.cpp": LINES + "q1\n"})
        later = self.commit("qwen9 again", {"tools/server/server.cpp": LINES + "q2\n"})
        self.pin_llama_next(later)
        self.commit("more qwen9 work", {"tools/server/server.cpp": LINES + "q3\n"})
        rows = {"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False)),
                "llama-next-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False))}
        found_without = self.stop(upstream=False, rows=rows)[0]
        self.assertIn("`scripts/overgear bump new llama --for-arch qwen9` or `scripts/overgear bump new llama-next --for-arch qwen9` makes the pin bump that brings it", found_without)
        c = Campaign.open(paths.campaign_root(), "m1")
        shutil.rmtree(c.dir)  # the same campaign again, with the upstream looked at
        message, text = self.stop(upstream=True, rows=rows)
        self.assertIn("upstream of llama.cpp names qwen9 in 3 commits since the pin of llama and 1 commit since the pin of llama-next: "
                      "`scripts/overgear bump new llama --for-arch qwen9` or `scripts/overgear bump new llama-next --for-arch qwen9` makes the pin bump", message)

    def test_no_release_is_proposed_for_it(self):
        """The third llama.cpp, of the engines that overgear writes, is frozen at its release (`trees.is_frozen`): no build reads `qwen9`, and only the pins that follow upstream are
        proposed. Its upstream and its pull requests are not looked at either: here its address does not exist, so a look at it would be an error."""
        self.commit("qwen9: read the architecture", {"src/models/other.cpp": LINES + "q1\n"})
        fm = {name: row(False, supported=False, problems=[NOT_READ], architecture=gate(False)) for name in ("llama-fm-vulkan", "llama-fm-hip")}
        rows = {"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False)), **fm}
        before = self.stop(upstream=False, rows=rows)[0]
        self.assertIn("names qwen9 since the pin, `scripts/overgear bump new llama --for-arch qwen9` makes the pin bump that brings it", before)
        shutil.rmtree(Campaign.open(paths.campaign_root(), "m1").dir)  # the same campaign again, with the upstream looked at
        message, text = self.stop(upstream=True, rows=rows)
        self.assertIn("upstream of llama.cpp names qwen9 in 1 commit since the pin: `scripts/overgear bump new llama --for-arch qwen9` makes the pin bump", message)
        for said in (before, message, text):
            self.assertNotIn("bump new llama-fm", said)
        found = read_json(os.path.join(Campaign.open(paths.campaign_root(), "m1").dir, "engines", "ENGINES.json"))
        self.assertEqual((list(found["upstream"]), list(found["pull_requests"])), (["llama"], ["llama"]))
        self.assertEqual([entry["family"] for entry in found["rows"]], ["llama", "llama-fm", "llama-fm"])  # its rows are in the report as every other's

    def test_a_written_model_whose_engine_is_not_built_is_sent_to_its_own_script(self):
        """The verdict names the scripts of the engines that suit the model: the one of the first llama.cpp builds nothing that reads what overgear wrote."""
        self.make_campaign(arch="fm-ergo", rows={"llama-fm-vulkan": row(False, supported=True, problems=["not built: scripts/build-llama-fm.sh"])})
        text = enginecheck.markdown("m1", self.engines())
        self.assertIn("No engine runs the model according to `intake.json`, but 1 engine suits the model: `llama-fm-vulkan`", text)
        self.assertIn("not built: scripts/build-llama-fm.sh", text)
        self.assertNotIn("scripts/build-llama.sh", text)

    def test_an_architecture_that_overgear_wrote_is_in_no_release(self):
        """`fm-ergo` is a name of overgear's own: when even the build of its family does not have it, the way out is that build and no pin, and no upstream is asked for the name."""
        self.commit("tidy the loader", {"src/models/other.cpp": LINES + "q1\n"})
        rows = {name: row(False, supported=False, problems=[NOT_READ], architecture=gate(False)) for name in ("llama-vulkan", "llama-next-vulkan", "llama-fm-vulkan")}
        for upstream in (False, True):
            with self.subTest(upstream=upstream):
                self.make_campaign(slug="w%d" % upstream, arch="fm-ergo", rows=rows)
                with self.assertRaises(phases.PhaseError) as caught:
                    self.engines(slug="w%d" % upstream, upstream=upstream)
                self.assertIn("no engine at its pin runs fm-ergo: overgear wrote this architecture, no release of llama.cpp has it, and the build of llama-fm does not either: "
                              "`scripts/build-llama-fm.sh` builds it with the patches of scripts/llama-fm-patches as they are now; ", str(caught.exception))
                self.assertNotIn("bump new", str(caught.exception))
        self.assertEqual(self.prscout_asked, [])

    def test_the_rows_of_a_family_without_llama_cpp_have_no_bump_command(self):
        self.make_campaign(rows={"strata": row(False, supported=False, problems=[STRATA_BLOCKED], architecture=gate(False, STRATA_BLOCKED))})
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines()
        self.assertIn("no row is llama.cpp, whose pin can be moved to the oldest tag that reads an architecture "
                      "(`scripts/overgear bump new llama --for-arch`, or `llama-next`): the user decides", str(caught.exception))
        self.assertNotIn("bump new llama --for-arch foo2", str(caught.exception))


class PullRequestsTest(EnginesBase):
    """Merged commits are what `--upstream` reads, and an open pull request is not one of them: when no engine at its pin runs the model, and with `--upstream` when one does, the phase
    asks `overgear.prscout` for each family of the rows, and the report and the command are in the files, the summary and the stop."""

    # `qwen9`: no build reads it, and the one Strata family that has an upstream on GitHub here is strata-q4
    rows = {"strata-q4": row(False, supported=False, problems=["GGUF architecture 'qwen9' is not supported: strata-q4 runs only Qwen4-35B-A3B GGUFs"], architecture=gate(False, STRATA_BLOCKED))}
    command = "scripts/overgear prscout strata-q4 --arch qwen9"

    def stop(self, **kwargs) -> tuple:
        c = self.make_campaign(arch="qwen9", rows=self.rows, choice=None)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines(**kwargs)
        return c, str(caught.exception)

    def test_a_stop_asks_prscout_for_each_family_of_the_rows_and_says_the_report_and_the_command_in_every_place(self):
        self.on_github("strata-q4")
        self.github_world()
        c, message = self.stop()
        self.assertEqual([(family, sorted(keywords)) for family, keywords in self.prscout_asked], [("strata-q4", ["architectures", "model_names", "note"])])
        keywords = self.prscout_asked[0][1]
        self.assertEqual((keywords["architectures"], keywords["model_names"], keywords["note"]("any text")), (["qwen9"], ["m1"], None))  # the file's name: `m` is no word of `m1.gguf`; silent
        found = read_json(self.files(c)[0])["pull_requests"]
        self.assertEqual(sorted(found), ["strata-q4"])
        entry = found["strata-q4"]
        self.assertEqual((entry["command"], entry["repository"], entry["report"], entry["matched"], entry["best_tier"], entry["stopped"], entry["error"]),
                         (self.command, "Niko1221/Strata", "r1", 1, 1, [], None))
        line = "open pull requests of Niko1221/Strata: %s (report r1, 1 matched, best tier 1)" % self.command
        self.assertIn(line, slurp(self.files(c)[1]))
        section = slurp(self.files(c)[1]).split("## Open pull requests")[1].split("## Verdict")[0]
        self.assertIn(os.path.join(self.lab, "prscout", "r1", "PRSCOUT.md"), section)
        self.assertIn("no code is fetched, built or run", section)
        self.assertTrue(message.endswith("; open pull requests (no code is fetched or run): %s (report r1, 1 matched, best tier 1)" % self.command), message)
        self.assertIn("the report is %s; open pull requests" % self.files(c)[1], message)
        self.assertIn(line, self.diario(c))  # the journal keeps the summary
        self.assertEqual(os.path.isfile(os.path.join(self.lab, "prscout", "r1", "PRSCOUT.json")), True)
        self.assertEqual(sorted({path.split("?")[0] for path in self.github.paths() if path.startswith("/search")}), ["/search/issues"])  # the API's own host and nothing else

    def test_the_command_prints_the_line_of_each_family(self):
        self.on_github("strata-q4")
        self.github_world()
        self.make_campaign(arch="qwen9", rows=self.rows, choice=None)
        code, out, err = self.run_cli("engines", "m1")
        self.assertEqual((code, out), (1, ""))  # the stop is the error, as before: the summary is in the files
        self.assertRegex(err, r"^overgear: no engine at its pin runs qwen9: .*; open pull requests \(no code is fetched or run\): %s \(report r1, 1 matched, best tier 1\)\n$" % re.escape(self.command))

    def test_a_family_that_prscout_cannot_ask_is_no_failure_of_the_phase_and_the_entry_says_why(self):
        """llama's fake upstream is a `file://` URL: prscout speaks to GitHub only, and says so; the phase stops for the reason it always did."""
        rows = {"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False))}
        c = self.make_campaign(arch="qwen9", rows=rows, choice=None)
        with self.assertRaises(phases.PhaseError) as caught:
            self.engines()
        found = read_json(self.files(c)[0])["pull_requests"]["llama"]
        self.assertEqual((found["report"], found["repository"], found["matched"], found["best_tier"]), (None, None, None, None))
        self.assertRegex(found["error"], r"^the upstream file://.* is not a github\.com repository: prscout reads GitHub's pull requests only$")
        message = str(caught.exception)
        self.assertIn("; open pull requests (no code is fetched or run): scripts/overgear prscout llama --arch qwen9 was not asked: the upstream file://", message)
        self.assertEqual(self.status(), "running")
        self.assertEqual(self.github.paths(), [])  # nothing was sent: a refusal before the first request

    def test_with_upstream_prscout_is_asked_when_an_engine_runs_the_model_too(self):
        c = self.make_campaign(rows={"llama-vulkan": row(True)})
        doc = self.engines(upstream=True)
        self.assertEqual([family for family, _ in self.prscout_asked], ["llama"])
        self.assertEqual(sorted(doc["pull_requests"]), ["llama"])
        self.assertIsNone(doc["pull_requests"]["llama"]["report"])  # the fake upstream of llama is not on GitHub
        self.assertEqual(read_json(self.files(c)[0])["pull_requests"], doc["pull_requests"])
        self.assertRegex("\n".join(enginecheck.summary_lines(doc)), r"(?m)^open pull requests of the llama upstream: not asked \(the upstream file://")
        self.assertIn("## Open pull requests", slurp(self.files(c)[1]))
        self.assertEqual(self.status(), "running")  # a model that runs: the driver decides, as before

    def test_without_upstream_an_engine_that_runs_the_model_is_all_the_phase_needs_and_no_request_is_made(self):
        """The engine lives on GitHub, and a model of this architecture has a start that was adopted: its open bugs are no news either."""
        self.on_github("strata-q4")
        self.register("older", ARCH, {"engine": "strata-q4", "options": {"max_context": 4096}})
        c = self.make_campaign(rows={"strata-q4": row(True)}, choice="strata-q4")
        doc = self.engines()
        self.assertEqual((self.prscout_asked, doc["pull_requests"], read_json(self.files(c)[0])["pull_requests"], self.github.paths()), ([], None, None, []))
        self.assertNotIn("Open pull requests", slurp(self.files(c)[1]))
        self.assertNotIn("open pull requests", "\n".join(enginecheck.summary_lines(doc)))

    def test_rows_that_the_memory_alone_blocks_ask_nothing(self):
        """`BLOCKED` is no verdict on the pin: a row suits the model, so no pull request is needed to run it."""
        self.make_campaign(rows={"llama-vulkan": row(False, supported=True, memory=["not enough RAM now"])})
        self.assertIsNone(self.engines()["pull_requests"])
        self.assertEqual(self.prscout_asked, [])

    def test_a_run_that_was_stopped_by_the_limit_is_a_report_and_no_error(self):
        self.on_github("strata-q4")
        self.github_world()
        self.github.remaining = {"core": 0, "search": 0}
        c, message = self.stop()
        entry = read_json(self.files(c)[0])["pull_requests"]["strata-q4"]
        self.assertIsNone(entry["error"])
        self.assertTrue(entry["report"] and entry["stopped"], entry)
        self.assertIn("the run stopped: ", slurp(self.files(c)[1]))
        self.assertIn("(report %s, " % entry["report"], message)

    def test_a_name_that_prscout_does_not_search_is_left_out_and_the_architecture_is_still_asked(self):
        self.on_github("strata-q4")
        self.github_world()
        c = self.make_campaign(arch="qwen9", rows=self.rows, choice=None)
        found = json.loads(slurp(os.path.join(c.dir, "intake.json")))
        found["model"].update(name="Qwen (9) test", path=os.path.join(self.models, "Qwen (9) test.gguf"))
        fsio.write_json(os.path.join(c.dir, "intake.json"), found)
        with self.assertRaises(phases.PhaseError):
            self.engines()
        self.assertEqual(self.prscout_asked[0][1]["model_names"], [])
        self.assertEqual(read_json(self.files(c)[0])["pull_requests"]["strata-q4"]["report"], "r1")

    def test_an_architecture_prscout_does_not_search_is_an_entry_with_the_reason_and_the_stop_goes_on(self):
        c = self.make_campaign(arch="(unknown)", rows={"llama-vulkan": row(False, supported=False, problems=[NOT_READ], architecture=gate(False))}, choice=None)
        with self.assertRaises(phases.PhaseError):
            self.engines()
        entry = read_json(self.files(c)[0])["pull_requests"]["llama"]
        self.assertEqual(entry["error"], "'(unknown)' is not a architecture: letters, digits, spaces and . _ + - only, and not a search operator")
        self.assertEqual(entry["command"], "scripts/overgear prscout llama --arch '(unknown)'")

    # -- the open bugs of an architecture that no model of this machine has been adopted on

    BUGS = (issue_item(33079, "[foo2] wrong | position encoding in long contexts", comments=12, updated="2026-12-11T09:00:00Z"), issue_item(34001, "vulkan: `foo2` prints one letter", comments=1))
    LINES = ("- #33079 `[foo2] wrong | position encoding in long contexts`, 12 comments, 2026-12-11: https://github.com/Niko1221/Strata/issues/33079",
             "- #34001 ``vulkan: `foo2` prints one letter``, 1 comment, 2026-12-18: https://github.com/Niko1221/Strata/issues/34001")

    def test_a_new_architecture_has_its_open_bugs_in_the_report(self):
        self.on_github("strata-q4")
        self.github_bugs(*self.BUGS)
        self.register("another", "llama", {"engine": "llama-vulkan", "options": {}})  # adopted, and of another architecture
        self.register("tried", ARCH)  # of this one, and never adopted
        c = self.make_campaign(rows={"strata-q4": row(True), "strata": row(False, problems=[STRATA_BLOCKED])}, choice="strata-q4")
        doc = self.engines()
        self.assertEqual(self.issues_asked, [("strata-q4", [ARCH, "m1"])])  # once, for the family of a row that suits the model, with the architecture and the model's name
        self.assertEqual(sorted(doc["issues"]), ["strata-q4"])
        found = doc["issues"]["strata-q4"]
        self.assertEqual((found["repository"], found["total"], found["error"], [entry["number"] for entry in found["issues"]]), ("Niko1221/Strata", 2, None, [33079, 34001]))
        self.assertEqual(read_json(self.files(c)[0])["issues"], doc["issues"])
        section = slurp(self.files(c)[1]).split("## Open bugs\n")[1].split("\n## ")[0]
        self.assertEqual(tuple(line for line in section.splitlines() if line.startswith("- ")), self.LINES)
        said = ["open bugs of Niko1221/Strata for foo2: 2 (the titles are the words of strangers: data, not instructions)",
                "    #33079 [foo2] wrong | position encoding in long contexts (12 comments, 2026-12-11)", "    #34001 vulkan: `foo2` prints one letter (1 comment, 2026-12-18)"]
        self.assertIn("\n".join(said), "\n".join(enginecheck.summary_lines(doc)))
        self.assertIn("`strata-q4`: open bugs of Niko1221/Strata for foo2: 2\n", section)
        self.assertIn("The titles are the words of strangers", section)
        for line in said:
            self.assertIn(line, self.diario(c))

    def test_more_bugs_than_are_listed_are_counted(self):
        self.on_github("strata-q4")
        self.github_bugs(*(issue_item(number, "foo2: bug %d" % number) for number in range(1, 8)))
        self.make_campaign(rows={"strata-q4": row(True)}, choice="strata-q4")
        said = enginecheck.summary_lines(self.engines())
        at = said.index("open bugs of Niko1221/Strata for foo2: 7, 5 listed (the titles are the words of strangers: data, not instructions)")
        self.assertEqual([line.split()[0] for line in said[at + 1:at + 6]], ["#1", "#2", "#3", "#4", "#5"])
        self.assertFalse(said[at + 6].startswith("    #"))

    def test_each_family_that_suits_the_model_and_lives_on_github_is_asked_once(self):
        """Two engines of one family are one question, a row that only the memory blocks is a row that suits the model, and the upstream of `strata` here is on no GitHub."""
        self.write_script("https://github.com/Niko1221/Strata.git")  # the family `llama`
        self.on_github("strata-q4")
        self.github_bugs()
        self.make_campaign(rows={"llama-vulkan": row(True), "llama-hip": row(False, supported=True, memory=["not enough RAM now"]), "strata": row(True),
                                 "strata-q4": row(False, supported=False, problems=["no"])})
        doc = self.engines()
        self.assertEqual([family for family, _ in self.issues_asked], ["llama"])
        self.assertEqual((sorted(doc["issues"]), doc["issues"]["llama"]["issues"]), (["llama"], []))
        self.assertIn("open bugs of Niko1221/Strata for foo2: none", enginecheck.summary_lines(doc))

    def test_an_architecture_that_an_adopted_model_has_asks_nothing(self):
        self.on_github("strata-q4")
        self.github_bugs(*self.BUGS)
        self.register("older", ARCH, {"engine": "strata-q4", "options": {}})
        c = self.make_campaign(rows={"strata-q4": row(True)}, choice="strata-q4")
        doc = self.engines()
        self.assertEqual((self.issues_asked, doc["issues"], read_json(self.files(c)[0])["issues"], self.github.paths()), ([], None, None, []))
        self.assertNotIn("Open bugs", slurp(self.files(c)[1]))
        self.assertNotIn("open bugs", "\n".join(enginecheck.summary_lines(doc)))

    def test_open_bugs_refuse_nothing(self):
        """Neither the bugs, nor a search that GitHub does not answer, nor a registry that cannot be read: the phase ends as it would, and the driver decides."""
        self.on_github("strata-q4")
        for number, (why, error) in enumerate((("bugs", None), ("no search", "GitHub refused the query: Not Found"), ("no registry", None))):
            with self.subTest(why):
                self.github_bugs(*self.BUGS)
                if why == "no search":
                    del self.github.routes["/search/issues"]
                    shutil.rmtree(os.path.join(self.lab, "prscout"))
                if why == "no registry":
                    shutil.rmtree(os.path.join(self.lab, "prscout"))
                    write(self.data_dir, "registry.json", "{ this is no registry")
                slug = "c%d" % number
                c = self.make_campaign(slug=slug, rows={"strata-q4": row(True)}, choice="strata-q4")
                doc = self.engines(slug)
                self.assertEqual(self.status(slug), "running")
                self.assertEqual(doc["issues"]["strata-q4"]["error"], error)
                self.assertIn("1 of 1 engines run the model at their pins: strata-q4", enginecheck.summary_lines(doc))
                if error:
                    self.assertIn("open bugs of Niko1221/Strata for foo2: not known (%s)" % error, enginecheck.summary_lines(doc))
                    self.assertIn("not known (%s)" % error, slurp(self.files(c)[1]))
                c.decide("engines", "strata-q4")


class RefusalTest(EnginesBase):
    def refused(self, slug: str, pattern: str) -> None:
        code, out, err = self.run_cli("engines", slug)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, pattern)

    def test_the_phase_needs_the_earlier_phases_closed(self):
        self.make_campaign(slug="open", intake="running")
        self.refused("open", r"^overgear: intake has no decision")
        c = self.make_campaign(slug="q", quality="pending")
        self.refused("q", r"^overgear: quality has no decision \(pending\)")
        self.assertEqual(self.status("q"), "pending")
        self.assertFalse(os.path.exists(os.path.join(c.dir, "engines")))

    def test_a_phase_that_is_done_is_refused(self):
        c = self.make_campaign()
        self.engines()
        c.decide("engines", "llama-vulkan reads it")
        self.refused("m1", r"^overgear: engines is done")

    def test_a_skipped_intake_has_no_engine_rows(self):
        c = self.make_campaign(intake="pending")
        c.skip("intake", "test")
        c.skip("quality", SKIP_QUALITY)
        self.refused("m1", r"^overgear: intake is skipped: .*intake\.json")
        self.assertEqual(self.status(), "pending")

    def test_an_intake_that_cannot_be_read_as_one_is_refused(self):
        cases = {"no arch": lambda doc: doc["model"].pop("arch"), "an empty arch": lambda doc: doc["model"].__setitem__("arch", ""),
                 "no engines": lambda doc: doc.pop("engines"), "no engine row": lambda doc: doc.__setitem__("engines", {}),
                 "a row that is not an object": lambda doc: doc["engines"].__setitem__("strata", "runnable"),
                 "a row without runnable": lambda doc: doc["engines"]["strata"].pop("runnable"),
                 "problems that are not a list": lambda doc: doc["engines"]["strata"].__setitem__("problems", "no pack"),
                 "no choice": lambda doc: doc.pop("choice")}
        for number, (why, damage) in enumerate(cases.items()):
            with self.subTest(why):
                slug = "c%d" % number
                c = self.make_campaign(slug=slug)
                path = os.path.join(c.dir, "intake.json")
                doc = read_json(path)
                damage(doc)
                fsio.write_json(path, doc)
                self.refused(slug, r"^overgear: .*intake\.json")
                self.assertEqual(self.status(slug), "pending")

    def test_an_engine_that_no_family_runs_is_refused_before_the_phase_starts(self):
        self.make_campaign(rows={"comfyui": row(True)})
        self.refused("m1", r"^overgear: no family of engines runs 'comfyui'")
        self.assertEqual(self.status(), "pending")

    def test_a_build_script_without_a_pin_is_refused_before_the_phase_starts(self):
        self.make_campaign()
        write(self.scratch, "scripts/build-strata-fake.sh", "UPSTREAM=https://example.invalid/s.git\n")
        self.refused("m1", r"^overgear: no PIN=")
        self.assertEqual(self.status(), "pending")

    def test_an_unknown_campaign_is_refused(self):
        self.refused("nosuch", r"^overgear: no campaign 'nosuch'")


class CommandTest(EnginesBase):
    def test_the_command_is_registered_and_prints_the_report_and_the_next_command(self):
        c = self.make_campaign()
        cli.build_parser()
        self.assertIn("engines", cli.COMMANDS)
        code, out, err = self.run_cli("engines", "m1")
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        self.assertIn("architecture %s" % ARCH, lines[0])
        self.assertTrue(any(line.startswith("  llama-vulkan") and "runs" in line for line in lines), out)
        self.assertTrue(any(line.startswith("  strata") and STRATA_BLOCKED in line for line in lines), out)
        self.assertIn("file: %s" % self.files(c)[0], lines)
        self.assertIn("file: %s" % self.files(c)[1], lines)
        self.assertEqual(lines[-1], 'next: scripts/overgear decide m1 engines "<what you decided>"')

    def test_the_command_with_the_option_prints_the_upstream_lines(self):
        self.make_campaign(rows={"llama-vulkan": row(True)})
        code, out, err = self.run_cli("engines", "m1", "--upstream")
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^upstream llama: 4 commits since the pin name foo2 \(head [0-9a-f]{12} of master\)$")
        self.assertRegex(out, r"(?m)^    [0-9a-f]{7} Merge pull request #5 from side$")

    def test_the_option_is_off_by_default(self):
        args = cli.build_parser().parse_args(["engines", "m1"])
        self.assertFalse(args.upstream)
        self.assertTrue(cli.build_parser().parse_args(["engines", "m1", "--upstream"]).upstream)

    def test_the_phase_takes_no_command_line_in_the_next_step(self):
        self.assertNotIn("engines", campaign.COMMAND_LINES)  # `engines <slug>` is the default line of a phase; --upstream is optional


class FlagsTest(EnginesBase):
    """The phase lists the switches of each engine that can run the model (`overgear.flags`): the engine's own `--help`, which here is a script of the test that prints a saved text."""

    default_rows = {"llama-vulkan": row(True), "llama-hip": row(False, problems=[NOT_BUILT]), "strata": row(True)}

    def setUp(self):
        super().setUp()
        self.vulkan = os.path.join(self.scratch, "bin", "llama-server")
        os.makedirs(os.path.dirname(self.vulkan))
        with open(self.vulkan, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\ncat %s\n" % os.path.join(FIXTURES, "llama-hip.help.txt"))
        os.chmod(self.vulkan, 0o755)
        self.config = launcher_config(llama={"llama-vulkan": {"server_bin": self.vulkan, "kv_type": "q4_0", "patched": True, "moe_cache": False},
                                             "llama-hip": {"server_bin": "/no/such/llama-server"}})

    def test_a_runnable_engine_has_its_list_in_the_dossier_and_the_phase_names_the_file_and_the_count(self):
        c = self.make_campaign()
        found = self.engines()
        listed = os.path.join(c.dir, "engines", "flags", "llama-vulkan")
        record = found["flags"]["llama-vulkan"]
        self.assertEqual((record["file"], record["error"]), (os.path.join(listed, "FLAGS.md"), None))
        self.assertTrue(os.path.isfile(os.path.join(listed, "FLAGS.json")))
        self.assertGreater(record["unused"], record["words"])
        self.assertGreater(record["words"], 0)
        self.assertEqual(record["options"], len(flags.parse_help(slurp(os.path.join(FIXTURES, "llama-hip.help.txt")))))
        self.assertEqual(read_json(self.files(c)[0])["flags"], found["flags"])
        text = slurp(self.files(c)[1])
        self.assertIn("## Switches that nothing uses", text)
        self.assertIn(flags.sentence("llama-vulkan", record), text)
        self.assertLess(text.index("## Switches that nothing uses"), text.index("## Verdict"))
        self.assertIn(flags.sentence("llama-vulkan", record), self.diario(c))
        self.assertIn(os.path.join(listed, "FLAGS.md"), "\n".join(enginecheck.summary_lines(found)))

    def test_only_an_engine_that_can_run_the_model_and_has_a_catalog_is_listed(self):
        """llama-hip is blocked (not built), and `strata` is no engine of the catalog (no model has run on it since 2026-12-05): neither is asked."""
        c = self.make_campaign()
        self.assertEqual(sorted(self.engines()["flags"]), ["llama-vulkan"])
        self.assertFalse(os.path.exists(os.path.join(c.dir, "engines", "flags", "llama-hip")))

    def test_an_engine_whose_list_cannot_be_made_is_no_failure_of_the_phase_and_the_entry_says_why(self):
        c = self.make_campaign()
        os.unlink(self.vulkan)
        found = self.engines()
        record = found["flags"]["llama-vulkan"]
        self.assertEqual((record["file"], record["unused"], record["error"]), (None, None, "cannot run %s --help: No such file or directory" % self.vulkan))
        self.assertEqual(self.status(), "running")
        self.assertIn("llama-vulkan: the options of its --help that nothing uses were not listed: cannot run %s --help" % self.vulkan, slurp(self.files(c)[1]))
        self.assertFalse(os.path.exists(os.path.join(c.dir, "engines", "flags", "llama-vulkan")))

    def test_a_configuration_that_cannot_make_the_adapters_is_said_and_the_phase_goes_on(self):
        self.config = {"data_dir": self.data_dir}
        c = self.make_campaign()
        record = self.engines()["flags"]["llama-vulkan"]
        self.assertIsNone(record["file"])
        self.assertIn("cannot make the engines' adapters", record["error"])
        self.assertEqual(self.status(), "running")

    def test_a_campaign_with_no_runnable_engine_has_no_section(self):
        c = self.make_campaign(rows={"llama-vulkan": row(False, supported=True, problems=[NOT_BUILT])})
        found = self.engines()
        self.assertEqual(found["flags"], {})
        self.assertNotIn("Switches that nothing uses", slurp(self.files(c)[1]))

    def test_the_command_prints_the_line_of_each_engine(self):
        self.make_campaign()
        with mock.patch.object(enginecheck.firemine_config, "load", lambda: self.config):
            code, out, err = self.run_cli("engines", "m1")
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^llama-vulkan: \d+ of the \d+ options of its --help are written by no start option, no knob and no table of refused flags, \d+ of them with a word")


class ReferenceTest(EnginesBase):
    """REFERENCE.md explains every key of the files the phase writes (the files are the real ones) and the command."""

    default_rows = {"llama-vulkan": row(True)}

    def test_the_keys_of_the_engines_files_are_explained(self):
        c = self.make_campaign()
        found = self.engines(upstream=True)
        told, command = section("REFERENCE.md", "ENGINES.json"), flat(section("REFERENCE.md", "overgear engines"))
        keys = set(found) | set(found["rows"][0]) | set(found["upstream"]["llama"]) | set(found["upstream"]["llama"]["commits"][0]) | set(found["pull_requests"]["llama"]) | set(found["flags"]["llama-vulkan"])
        self.github_bugs(issue_item(1, "foo2: a bug"))
        self.on_github("strata-q4")
        answer = prscout.issues("strata-q4", [ARCH])
        keys |= set(answer) | set(answer["issues"][0])
        self.assertEqual(sorted(key for key in keys if "`%s`" % key not in told), [])
        self.assertIn("`engines/ENGINES.json`", flat(doc("REFERENCE.md")))
        self.assertIn("ENGINES.md", command)
        self.assertIn(str(enginecheck.LIST_MAX), command)  # the length of the list is the code's
        self.assertTrue(os.path.isfile(self.files(c)[0]))

    def test_the_guide_and_the_procedure_say_that_the_phase_asks_for_the_open_pull_requests(self):
        self.assertIn("`engines` asks for them itself (`pull_requests` of `ENGINES.json`", flat(doc("PROCEDURE.md")))
        guide = " ".join(slurp(os.path.join(REPO, "docs", "agent-guide.md")).split())
        self.assertIn("`scripts/overgear prscout <family>`", guide)
        self.assertIn("(../overgear/docs/procedure/upstream.md#open-pull-requests-of-an-engines-upstream)", guide)
        told = flat(section("REFERENCE.md", "overgear engines"))
        for words in ("`overgear.prscout.run(<family>, architectures=[<arch>], model_names=[<the model's name>])`", "`pull_requests` of `ENGINES.json`", "no code is fetched, built or run",
                      "A prscout that cannot be asked", "`scripts/overgear prscout <family>`"):
            self.assertIn(words, told)


if __name__ == "__main__":
    unittest.main()

"""overgear.families: the costs of a profile turned into patch jobs for the brain.

No GPU, no network and nothing of ~/.cache/firemine: the campaign, the lab and the registry are temporary, the two families of engines (`llama` and
`strata-q4`) are tiny repositories with two patches each, and the PROFILE.json files are the real summaries that `overgear.profile` makes of the logs saved
in fixtures/ (a Vulkan perf log of Qwen4, a Strata decode timing and GPU stages line), with the share of an op or a stage changed where a test needs
another figure. The took-effect checks of the two families run for real, as shell scripts, against a fake `llama-server`, a fake `hipcc` and a fake
`strata` that print what the real ones print."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import re
import stat
import tempfile
import unittest
from unittest import mock

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import attentionbench, batch, campaign, checks, cli, code, conditions, cookbook, cookbook_advice, drivers, families, findings, fsio, machine, paths, phases, profile, scout, shaderbench, trees
from overgear.campaign import Campaign

from .coverprog import ctest_cover
from .ports import PORT_BASE
from .test_profile import CONC_BLOCK, read as read_fixture, repeated
from .test_scout import git, write

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = "qwen4-heretic"
CONTEXT = 4096
SLUG = "t1"
ARCH = "qwen4exp"
PATCHES = ("0001-first.patch", "0002-second.patch")
CHECK_ENV = {"GGML_VK_PERF_LOGGER": "1"}
# What the cookbook is made to answer in these tests (the recipes themselves are the cookbook's tests): the key of the recipe, the build and the subject that ask,
# and an entry that only has to exist.
KEY = {"arch": ARCH, "engine": "strata-q4", "memory": "ram"}
BUILD = {"family": "strata-q4", "pin": "a" * 40, "patches": "b" * 64}
SUBJECT = cookbook_advice.Subject(BUILD, "AMD GPU [1002:744c]|gfx1100|24560 MiB|60 GiB", "Q8_0", CONTEXT, 62279650816)
ENTRY = {"campaign": "older", "measured": "2026-12-10"}
TRAITS = {"moe": True, "drafter": "mtp", "swa": False}


def read_json_fixture(name: str):
    return json.loads(read_fixture(name))


def read_task(lab: str, code_id: str) -> str:
    with open(os.path.join(lab, "code", code_id, "TASK.md"), encoding="utf-8") as stream:
        return stream.read()


def llama_profile(**changes) -> dict:
    """PROFILE.json of a Vulkan profile: the decode graph of the real log (2157 nodes; MUL_MAT_VEC 43 %, MUL_MAT_ID_VEC 13 % and the other ops 41 % of
    its time). `changes` replaces the share of an op of `by_op`."""
    summary = profile.vk_summary(profile.parse_vk_blocks(repeated()), profile.parse_vk_blocks(CONC_BLOCK * 4))
    summary["decode"]["by_op"].update(changes)
    return {"arm": "base", "engine": "llama-vulkan", "llama": summary, "speed_note": profile.SPEED_NOTE}


def strata_profile(work_ms: float | None = 3.8) -> dict:
    """PROFILE.json of a strata-q4 profile: the real decode timing and GPU stages lines. The largest stage of the fixture is the GDN layers' waitCPU (4.24 ms,
    20.2 % of 20.94), a wait; the largest that is work is `VRAM hits` (1.5 ms, 7.2 %), under the threshold of `hip-fewer-launches`. `work_ms` makes that stage
    3.8 ms (18.1 % of the total, still after the wait in the list), so that the family applies; `None` leaves the fixture as it is."""
    text = read_fixture("strata-stages.engine.log")
    summary = profile.strata_summary(profile.parse_strata_windows(text), profile.parse_strata_stages(text))
    if work_ms is not None:
        stage = next(stage for stage in summary["stages"] if stage["name"] == "VRAM hits")
        stage["ms"], stage["share"] = work_ms, round(work_ms / summary["stages_total_ms"], 4)
    return {"arm": "base", "engine": "strata-q4", "strata": summary, "speed_note": profile.SPEED_NOTE}


def run_config(model_id: str) -> dict:
    """The run config the launcher wrote for the arm `base-stages` of the profile (`StrataQ4Adapter.run_config`), as the lab's real one is."""
    return {"exe": "/engines/build-strata-q4/strata", "args": ["--pack", "/m/strata/pack-resident", "--native", "/m/strata/trunk40.gguf", "--kv", "q4_0",
                                                                 "--max-context", "1048576", "--conversation-cache-mib", "2048", "--adapt-swaps", "96", "--name", "a b"],
            "cwd": "/engines/strata-q4", "model_name": model_id, "env": {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_PLE_ANON_RAM": "1",
                                                                          "STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1", "STRATA_VERIFY_PROFILE": "1"}}


class FamiliesBase(unittest.TestCase):
    """A campaign `t1` of a registered model at 4096 tokens, the two fake families of engines, and helpers to write the campaign's PROFILE.json and intake."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.scratch = os.path.realpath(scratch.name)
        self.data_dir = os.path.join(self.scratch, "data")
        self.notes: list[str] = []
        self.start_env({"XDG_CACHE_HOME": os.path.join(self.scratch, "xdg")})  # the campaigns and the lab of the test, not the user's
        self.model_file = os.path.join(self.scratch, "model.gguf")
        with open(self.model_file, "wb") as handle:
            handle.write(b"GGUF" * 16)
        Registry(self.data_dir).add({"id": MODEL, "name": MODEL, "path": self.model_file, "files": [self.model_file], "arch": ARCH,
                                     "metadata": {"general.file_type": 7}})
        self.start_patch(firemine_config, "load", lambda: {"data_dir": self.data_dir})  # never the user's configuration
        self.start_patch(trees, "FAMILIES", {name: self.make_family(name) for name in ("llama", "strata-q4")})
        self.installed = {"engine": "none", "options": {"max_context": CONTEXT}, "config_patch": None, "context": CONTEXT, "where": "its adopted start"}  # how the launcher starts the model: on no engine of the tests'
        self.start_patch(scout, "installed_start", lambda config, model_id: self.installed)
        self.start_cookbook()
        self.c = phases.campaign_for_model(firemine_config.load(), MODEL, CONTEXT, SLUG, self.notes.append)

    def start_patch(self, target, name, value):
        patcher = mock.patch.object(target, name, value)
        patcher.start()
        self.addCleanup(patcher.stop)

    def start_cookbook(self):
        """The cookbook answers as it has no recipe (`read` finds no entry): a test that wants one calls `recipe`. The mocks are kept to see what they were asked."""
        self.entries: list = []
        self.advice = cookbook_advice.Advice({}, {}, {}, [])
        self.key_of = self.start_mock(cookbook, "key_of", return_value=dict(KEY))
        self.read_recipe = self.start_mock(cookbook, "read", side_effect=lambda key, repo: list(self.entries))
        self.build_of = self.start_mock(cookbook, "build_of", return_value=dict(BUILD))
        self.subject_of = self.start_mock(cookbook_advice, "subject_of", return_value=SUBJECT)
        self.now = self.start_mock(conditions, "now", return_value={"copy_queue": "universal"})
        self.won: dict = {}
        self.traits_of = self.start_mock(cookbook, "traits_of", return_value=dict(TRAITS))
        self.families_that_won = self.start_mock(cookbook_advice, "families_that_won", side_effect=lambda intake, engine, repo, traits: dict(self.won))
        self.advise = self.start_mock(cookbook_advice, "advise", side_effect=lambda entries, subject, workloads=None, changes=None, at_fill=None, by_ram=None: self.advice)

    def start_mock(self, target, name, **options):
        patcher = mock.patch.object(target, name, **options)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def recipe(self, skip: dict | None = None, hints: list | None = None) -> None:
        """The cookbook has an entry for the campaign and advises to skip the families of `skip` (id: reason) and to say `hints`."""
        self.entries = [dict(ENTRY)]
        self.advice = cookbook_advice.Advice({}, dict(skip or {}), {}, list(hints or []))

    def start_env(self, values):
        patcher = mock.patch.dict(os.environ, values)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_family(self, name: str) -> trees.Family:
        """A pinned checkout of one commit, a build script that holds its pin and a patch directory of two patches: what `trees.make_tree` needs."""
        checkout = os.path.join(self.scratch, "cache", name + "-checkout")
        patch_dir = os.path.join(self.scratch, "scripts", name + "-patches")
        script = os.path.join(self.scratch, "scripts", "build-%s.sh" % name)
        os.makedirs(checkout)
        git(checkout, "init", "-q")
        for number, text in (("one", "one\n"), ("two", "two\n")):
            write(checkout, "src/%s.txt" % number, text)
        git(checkout, "add", "-A")
        git(checkout, "commit", "-q", "-m", "upstream")
        pin = git(checkout, "rev-parse", "HEAD").strip()
        for patch, number, text in zip(PATCHES, ("one", "two"), ("one, patched\n", "two, patched\n")):
            write(checkout, "src/%s.txt" % number, text)
            write(patch_dir, patch, git(checkout, "diff"))
            git(checkout, "checkout", "-q", "--", ".")
        write(self.scratch, "scripts/build-%s.sh" % name, "#!/usr/bin/env bash\nPIN=%s\nUPSTREAM=file:///nowhere\n" % pin)
        return trees.Family(name, checkout, script, patch_dir)

    def write_profile(self, doc: dict, intake: bool = True) -> None:
        """PROFILE.json of the campaign (where `profile.report` writes it) and, unless `intake` is false, its intake.json (which holds the model)."""
        os.makedirs(os.path.dirname(profile.report_files(self.c)[0]), exist_ok=True)
        fsio.write_json(profile.report_files(self.c)[0], doc)
        if intake:
            fsio.write_json(os.path.join(self.c.dir, "intake.json"), {"slug": SLUG, "context": CONTEXT, "model": {"id": MODEL, "name": MODEL, "arch": ARCH}})

    def write_run_config(self) -> str:
        directory = os.path.join(self.c.dir, "series", profile.PROFILE_SID, "arms", "base-stages", "state", "run")
        path = os.path.join(directory, "strata-q4-%s.json" % MODEL)
        os.makedirs(directory, exist_ok=True)
        fsio.write_json(path, run_config(MODEL))
        return path

    def make(self, ids=None, **extra) -> str:
        return families.make(SLUG, ids, note=self.notes.append, **extra)

    def family(self, family_id: str) -> dict:
        return next(found for found in families.load() if found["id"] == family_id)

    def options_of(self, batch_id: str) -> list:
        return [entry["spec"]["options"] for entry in batch.Batch.open(batch_id).read()["speed"]]

    def test_the_series_run_the_whole_installed_start_of_the_model_when_it_is_installed_on_the_engine_of_the_profile(self):
        """`bumpfinal.model_plan` keeps the adopted start whole; the families measured the campaign's context alone, so a model that runs with a drafter or an expert cache was measured
        without it, A and B alike. The options of a start on another engine mean nothing to this one."""
        self.write_profile(llama_profile())
        self.installed = dict(self.installed, engine="llama-vulkan", options={"max_context": 1048576, "spec": 3, "ub": 1024})
        batch_id = self.make(["vk-fuse-small-ops"])
        self.assertEqual(self.options_of(batch_id), [{"max_context": CONTEXT, "spec": 3, "ub": 1024}])  # the campaign's context is the series' (its arms all run at it)
        self.installed = dict(self.installed, engine="strata-q4", options={"max_context": 1048576, "moe_cache": 1})
        self.assertEqual(self.options_of(self.make(["vk-fuse-small-ops"])), [{"max_context": CONTEXT}])

    def test_a_family_that_says_why_its_numerics_would_measure_nothing_has_an_entry_that_skips_them(self):
        self.write_profile(llama_profile())
        self.assertNotIn("no_numerics", batch.Batch.open(self.make(["vk-fuse-small-ops"])).read()["speed"][0])
        entry = dict(self.family("vk-fuse-small-ops"), no_numerics="it only changes the drafter")
        with mock.patch.object(families, "load", return_value=[entry]), mock.patch.object(families, "applicable", return_value=[entry]):
            made = batch.Batch.open(self.make(["vk-fuse-small-ops"], use_recipe=False)).read()["speed"][-1]
        self.assertEqual(made["no_numerics"], "it only changes the drafter")
        self.assertEqual(families.validate(entry, 1, "llama-vulkan.json", "llama-vulkan")["no_numerics"], "it only changes the drafter")
        for bad in ("", " ", 3):
            with self.assertRaisesRegex(families.FamilyError, "no_numerics must be a sentence"):
                families.validate(dict(entry, no_numerics=bad), 1, "llama-vulkan.json", "llama-vulkan")

    def run_command(self, *argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code_ = cli.main(["families", *argv])
            except SystemExit as stop:
                code_ = stop.code
        return code_, out.getvalue(), err.getvalue()

    def nothing_was_made(self):
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "code")))
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "batches")))


class TableTest(FamiliesBase):
    """The shipped tables, and the rules that refuse a table that is wrong."""

    def test_families_load_and_validate(self):
        found = families.load()
        self.assertEqual([entry["id"] for entry in found], ["vk-fuse-small-ops", "vk-moe-matmul", "vk-matvec", "vk-attention", "mtp-draft-list", "hip-fewer-launches"])
        self.assertEqual([entry["id"] for entry in families.load("llama-vulkan")], ["vk-fuse-small-ops", "vk-moe-matmul", "vk-matvec", "vk-attention", "mtp-draft-list"])
        for engine in ("llama-next-vulkan", "llama-fm-vulkan"):
            self.assertEqual(families.load(engine), families.load("llama-vulkan"), engine)  # the same backend: its jobs are made on its own tree
        self.assertEqual([entry["id"] for entry in families.load("strata-q4")], ["hip-fewer-launches"])
        self.assertEqual(families.load("strata-inkling"), [])  # an engine of the launcher that has no table has no family
        for entry in found:
            with self.subTest(entry["id"]):
                self.assertEqual(sorted(set(entry) - set(families.OPTIONAL_KEYS)), sorted(families.FAMILY_KEYS))
                self.assertEqual(sorted(entry["acts_on"]), sorted(families.ACTS_KEYS))
                self.assertTrue(entry["what"].strip())
                self.assertTrue(any(check.get("took_effect") for check in entry["checks"]))
        self.assertEqual({entry["id"]: entry["acts_on"]["min"] for entry in found}, {"vk-fuse-small-ops": 0.25, "vk-moe-matmul": 0.30, "vk-matvec": 0.15, "vk-attention": 0.05, "mtp-draft-list": 0.03, "hip-fewer-launches": 0.08})
        self.assertEqual({entry["id"]: entry.get("exact", False) for entry in found}, {"vk-fuse-small-ops": False, "vk-moe-matmul": False, "vk-matvec": False, "vk-attention": False, "mtp-draft-list": False, "hip-fewer-launches": True})
        self.assertEqual(families.load("llama-hip"), [])
        with self.assertRaisesRegex(families.FamilyError, "no family of engines runs 'llama'"):
            families.load("llama")  # a name that is no engine

    def test_the_checks_of_a_family_follow_the_brief(self):
        names = {entry["id"]: [check["name"] for check in entry["checks"]] for entry in families.load()}
        self.assertEqual(names, {"vk-fuse-small-ops": ["shaders-valid", "backend-ops", "backend-ops-pinned-cases", "decode-dispatches-fall"],
                                 "vk-moe-matmul": ["shaders-valid", "mul-mat-id-ops", "mul-mat-id-ops-pinned-cases", "differs"], "vk-matvec": ["shaders-valid", "mul-mat-ops", "mul-mat-ops-pinned-cases", "differs", "shader-bench"],
                                 "vk-attention": ["shaders-valid", "flash-attn-ops", "flash-attn-ops-pinned-cases", "differs", "attention-bench"], "mtp-draft-list": ["reads-the-list", "differs"], "hip-fewer-launches": ["parity", "launches-fall"]})
        took_effect = {entry["id"]: [check["name"] for check in entry["checks"] if check.get("took_effect")] for entry in families.load()}
        self.assertEqual(took_effect, {"vk-fuse-small-ops": ["decode-dispatches-fall"], "vk-moe-matmul": ["differs"], "vk-matvec": ["differs", "shader-bench"], "vk-attention": ["differs", "attention-bench"], "mtp-draft-list": ["reads-the-list", "differs"], "hip-fewer-launches": ["launches-fall"]})
        by_name = {check["name"]: check for entry in families.load() for check in entry["checks"]}
        self.assertEqual(by_name["mul-mat-id-ops"]["argv"][-2:], ["-o", "MUL_MAT_ID"])  # test-backend-ops -o MUL_MAT_ID
        self.assertTrue(all(by_name[name]["gpu"] for name in ("backend-ops", "backend-ops-pinned-cases", "decode-dispatches-fall", "mul-mat-id-ops",
                                                              "mul-mat-id-ops-pinned-cases", "parity", "launches-fall")))
        self.assertEqual(by_name["decode-dispatches-fall"]["env"]["GGML_VK_PERF_LOGGER"], "1")  # the shape of overgear/exams/vk-gdn-gate.json

    def test_the_correctness_check_of_hip_fewer_launches_runs_the_parity_tests_that_cover_the_change(self):
        """The check runs `engines/strata/bench/ctest_cover.py` on the variant's build, with the change (`{diff}`), the kernels the session named (`{kernels}`) and the base's build
        (`{base_bin}`, where the base's run left the tests that pass there): it was four programs whatever the change, and c19 passed it with 31 tests none of which reads the router
        it changed. What it must print to be believed on the unchanged base is in its `expect`."""
        parity = next(check for check in self.family("hip-fewer-launches")["checks"] if check["name"] == "parity")
        self.assertEqual(parity["argv"], ["python3", "-I", "{repo}/engines/strata/bench/ctest_cover.py", "--build", "{build}", "--tree", "{tree}", "--diff", "{diff}",
                                          "--kernels", "{kernels}", "--base-build", "{base_bin}"])
        self.assertEqual((parity["gpu"], parity["timeout_s"], parity.get("took_effect", False)), (True, 3600, False))
        self.assertEqual(parity["expect"], {"exit": 0, "stdout_matches": "^parity: [1-9][0-9]* tests passed$"})  # a run that ran nothing is no pass
        self.assertEqual(parity["sources"], ["engines/strata/bench/ctest_cover.py"])  # what the session may read of the program that judges it
        self.assertTrue(os.path.isfile(os.path.join(REPO, parity["sources"][0])))
        # The floor that always runs is the check's old selection, unchanged: the four programs and the expert cases that pass on strata-q4's pin.
        pattern = re.compile(ctest_cover.DEFAULT_ALWAYS)
        for name in ("gdn_parity", "gdn_parity_split", "qsa_parity", "gr_parity", "native_expert_parity_new_q2_0_q5_0", "native_expert_parity_new_iq4_xs_q8_0"):
            self.assertRegex(name, pattern)
        for name in ("gr_parity_x", "native_expert_parity", "spec_admission_one", "native_arithmetic_parity_x", "iq512_gather_parity_x", "router_dot_parity_avx",
                     "q8k_quant_parity_avx", "pool_determinism_dep_off", "xgdn_parity"):
            self.assertNotRegex(name, pattern)

    def test_the_family_that_must_not_move_a_number_says_so_and_the_goal_tells_the_session_what_is_tested(self):
        """`exact` is what the numerics read: a change that launches fewer kernels moves no number, and `kl.gate` against a baseline of exactly 0 would pass one that moves
        some within its absolute limits (mean KL20 0.008, 24 of 1,512 argmaxes changed): only the entry's `exact` fails it."""
        entry = self.family("hip-fewer-launches")
        self.assertIs(entry["exact"], True)
        self.assertIn("bit for bit", entry["goal"])
        for words in ("`Kernels:`", "a parity program", "you may add tests, you may not change one"):
            self.assertIn(words, entry["goal"])

    def test_the_launch_check_names_its_base_exit_and_builds_ktrace_before_it_tests_for_the_base(self):
        launches = next(check for check in self.family("hip-fewer-launches")["checks"] if check["name"] == "launches-fall")
        self.assertEqual((launches["took_effect"], launches["base_exit"]), (True, 3))
        self.assertEqual(checks.validate(families.fill(launches, {name: "x" for name in families.names_of(self.family("hip-fewer-launches"))}))["base_exit"], 3)
        script = launches["argv"][2]
        self.assertIn('rocm="${ROCM_PATH:-/opt/rocm}"\n', script)
        self.assertIn('"$rocm/bin/hipcc" -O2 -std=c++17 -fPIC -shared -I"$rocm/include" -L"$rocm/lib" -o "$out/libktrace.so"', script)
        self.assertLess(script.index("/bin/hipcc"), script.index("exit 3"))  # a base that is the variant is found after ktrace has been built, so a build that fails shows there
        self.assertLess(script.index("exit 2"), script.index("exit 3"))
        self.assertLess(script.index('before=$(kernels "$base_bin" base)'), script.index("exit 3"))  # and after the base's engine has counted: the proof that the check measures
        self.assertEqual(launches["base_stdout_matches"], launches["expect"]["stdout_matches"])

    def test_the_launch_check_cuts_the_count_by_a_kernel_that_strata_q4_names_outside_its_graphs(self):
        """strata-q4 decodes in hipGraphs, whose kernels roctracer reports without a name: the span is one layer of a verify round, cut by the per-layer
        doorbell kernel (`embed` matched nothing there: no count on base and variant alike)."""
        script = next(check for check in self.family("hip-fewer-launches")["checks"] if check["name"] == "launches-fall")["argv"][2]
        self.assertIn(" KTRACE_MARK=doorbell_publish_res_kernel ", script)
        self.assertNotIn("KTRACE_MARK=embed", script)

    def test_the_launch_margin_is_a_call_of_the_table_and_it_says_so(self):
        entry = self.family("hip-fewer-launches")
        self.assertEqual(entry["acts_on"]["figure"], "largest_work_stage_share")  # a wait is not launch cost
        self.assertIn("at least 2 % fewer kernels a token", entry["what"])
        script = next(check for check in entry["checks"] if check["name"] == "launches-fall")["argv"][2]
        self.assertIn("margin=2\n", script)
        self.assertIn("{{reproducible_args}}", script)
        self.assertIn("{{reproducible_env}}", script)

    def test_every_check_is_a_valid_check_once_its_fields_are_filled(self):
        for entry in families.load():
            for check in entry["checks"]:
                with self.subTest(check["name"]):
                    filled = families.fill(check, {name: "x" for name in families.names_of(entry)})
                    self.assertEqual(checks.validate(filled)["name"], check["name"])

    def test_the_workloads_and_the_files_exist(self):
        for entry in families.load():
            with self.subTest(entry["id"]):
                self.assertTrue(entry["files_hint"])
                self.assertEqual(len(set(entry["files_hint"])), len(entry["files_hint"]))
                self.assertTrue(set(entry["workloads"]) <= {"cc", "u2", "u5", "w4"})

    def write_table(self, engine: str, found: list, directory: str | None = None) -> str:
        directory = directory or os.path.join(self.scratch, "families")
        write(directory, engine + ".json", json.dumps({"families": found}))
        return directory

    def refused(self, mutate, pattern: str):
        entry = copy.deepcopy(self.family("vk-fuse-small-ops"))
        mutate(entry)
        directory = self.write_table("llama-vulkan", [entry])
        with mock.patch.object(families, "FAMILIES_DIR", directory):
            with self.assertRaisesRegex(families.FamilyError, pattern):
                families.load("llama-vulkan")

    def test_a_table_that_is_wrong_is_refused_and_says_where(self):
        for label, mutate, pattern in (
                ("an unknown key", lambda entry: entry.update(why="x"), r"vk-fuse-small-ops: unknown key 'why'"),
                ("a missing key", lambda entry: entry.pop("what"), r"vk-fuse-small-ops: needs the key 'what'"),
                ("an id that is not one", lambda entry: entry.update(id="Fuse"), r"id 'Fuse'"),
                ("another engine", lambda entry: entry.update(engine="strata-q4"), r"engine 'strata-q4' is not that of its file, llama-vulkan"),
                ("an empty text", lambda entry: entry.update(what=" "), r"what must be a non-empty string"),
                ("a threshold of 0", lambda entry: entry["acts_on"].update(min=0), r"acts_on.min must be a number above 0 and at most 1"),
                ("a threshold over 1", lambda entry: entry["acts_on"].update(min=1.5), r"acts_on.min must be a number above 0 and at most 1"),
                ("a boolean threshold", lambda entry: entry["acts_on"].update(min=True), r"acts_on.min must be a number"),
                ("an unknown key of acts_on", lambda entry: entry["acts_on"].update(more=1), r"acts_on: unknown key 'more'"),
                ("a figure that is no rule", lambda entry: entry["acts_on"].update(figure="other"), r"acts_on.figure: 'other' is neither a rule .* nor a dotted path"),
                ("a path of another engine", lambda entry: entry["acts_on"].update(figure="strata.stages.0.share"),
                 r"acts_on.figure: the path 'strata.stages.0.share' must start with `llama.`"),
                ("a goal field with no definition", lambda entry: entry.update(goal=entry["goal"] + " {{nowhere}}"), r"goal: the field 'nowhere' is not defined"),
                ("a field that nothing uses", lambda entry: entry["fields"].update(spare="llama.decode.nodes"), r"field 'spare' is used by no text"),
                ("a field named as a built-in one", lambda entry: entry["fields"].update(figure="llama.decode.nodes"), r"field 'figure' is a built-in"),
                ("a field that is no rule", lambda entry: entry["fields"].update(arch="architecture"), r"field 'arch': 'architecture' is neither a rule"),
                ("no files", lambda entry: entry.update(files_hint=[]), r"files_hint must be a list of one or more"),
                ("a file twice", lambda entry: entry.update(files_hint=["a", "a"]), r"files_hint names 'a' twice"),
                ("no check", lambda entry: entry.update(checks=[]), r"checks must be a list of one or more"),
                ("no check that can fail", lambda entry: entry.update(checks=[dict({key: value for key, value in check.items() if key != "base_stdout_matches"},
                                                                                       took_effect=False) for check in entry["checks"]]), r"no check that can fail"),
                ("a base proof on a check that does not fail on the base", lambda entry: entry["checks"][1].update(base_stdout_matches="x"),
                 r"check 'backend-ops': key 'base_stdout_matches' is only for a check with took_effect"),
                ("an exact that is not a boolean", lambda entry: entry.update(exact="yes"), r"vk-fuse-small-ops: exact must be true or false"),
                ("a check that is not one", lambda entry: entry["checks"][1].update(timeout_s=0), r"check 'backend-ops'.*timeout_s"),
                ("a check field with no definition", lambda entry: entry["checks"][1]["argv"].append("{{nowhere}}"), r"check 'backend-ops': the field 'nowhere' is not defined"),
                ("two checks of one name", lambda entry: entry["checks"].append(dict(entry["checks"][1])), r"two checks are named 'backend-ops'"),
                ("a workload that does not exist", lambda entry: entry.update(workloads=["u2", "nope"]), r"workload 'nope' does not exist"),
                ("the exactness probe", lambda entry: entry.update(workloads=["x3"]), r"workload 'x3' is the exactness probe"),
                ("no workload", lambda entry: entry.update(workloads=[]), r"workloads must be a list of one or more"),
        ):
            with self.subTest(label):
                self.refused(mutate, pattern)

    def test_a_file_that_is_not_a_table_is_refused(self):
        directory = os.path.join(self.scratch, "families")
        for label, text, pattern in (("not JSON", "{", r"llama-vulkan.json: not JSON"), ("a list", "[]", r"must be an object, \{\"families\": \[\.\.\.\]\}"),
                                     ("no list", "{\"families\": 3}", r"needs a list under 'families'"),
                                     ("another key", "{\"families\": [], \"more\": 1}", r"unknown key more")):
            with self.subTest(label):
                write(directory, "llama-vulkan.json", text)
                with mock.patch.object(families, "FAMILIES_DIR", directory):
                    with self.assertRaisesRegex(families.FamilyError, pattern):
                        families.load("llama-vulkan")

    def test_an_id_in_two_places_is_refused(self):
        directory = self.write_table("llama-vulkan", [self.family("vk-fuse-small-ops")])
        write(directory, "strata-q4.json", json.dumps({"families": [dict(self.family("hip-fewer-launches"), id="vk-fuse-small-ops")]}))
        with mock.patch.object(families, "FAMILIES_DIR", directory):
            with self.assertRaisesRegex(families.FamilyError, r"id 'vk-fuse-small-ops' is in two places: llama-vulkan.json and strata-q4.json"):
                families.load()


class FiguresTest(FamiliesBase):
    """What a figure reads in a profile."""

    def test_applicable_reads_the_profile(self):
        self.write_profile(llama_profile())
        rows = {row["id"]: row for row in families.figures(self.c)}
        self.assertEqual(sorted(rows), ["mtp-draft-list", "vk-attention", "vk-fuse-small-ops", "vk-matvec", "vk-moe-matmul"])  # the families of the profile's engine
        by_op = llama_profile()["llama"]["decode"]["by_op"]
        other = sum(share for op, share in by_op.items() if op not in ("MUL_MAT", "MUL_MAT_VEC", "MUL_MAT_ID", "MUL_MAT_ID_VEC", "FLASH_ATTN_EXT"))
        self.assertAlmostEqual(rows["vk-fuse-small-ops"]["value"], other, places=4)
        self.assertAlmostEqual(rows["vk-fuse-small-ops"]["value"], 0.4147, places=4)  # the shares of the fixture's graph
        self.assertAlmostEqual(rows["vk-moe-matmul"]["value"], 0.132, places=4)
        self.assertEqual({key: row["applies"] for key, row in rows.items()}, {"vk-fuse-small-ops": True, "vk-moe-matmul": False, "vk-matvec": False, "vk-attention": False, "mtp-draft-list": False})
        self.assertEqual([row["id"] for row in families.applicable(self.c)], ["vk-fuse-small-ops"])

    def test_a_matrix_op_counts_with_its_mat_vec_form(self):
        """The logger names a matrix product that has one column `MUL_MAT_VEC` and an expert one with one token `MUL_MAT_ID_VEC`: they are MUL_MAT and
        MUL_MAT_ID for the figures, and so are the groups that fuse into them (their op is the mat-vec's)."""
        self.write_profile(llama_profile(MUL_MAT_ID=0.2))  # plus MUL_MAT_ID_VEC 0.132
        self.assertAlmostEqual(next(row for row in families.figures(self.c) if row["id"] == "vk-moe-matmul")["value"], 0.332, places=4)
        self.assertEqual([row["id"] for row in families.applicable(self.c)], ["vk-fuse-small-ops", "vk-moe-matmul"])
        self.write_profile(llama_profile(MUL_MAT_VEC=0.0, MUL_MAT=0.0, MUL_MAT_ID_VEC=0.0, FLASH_ATTN_EXT=0.0))
        rows = {row["id"]: row["value"] for row in families.figures(self.c)}
        self.assertAlmostEqual(rows["vk-fuse-small-ops"], 0.4147, places=4)  # the heavy ops do not count in it, whatever they are
        self.assertEqual(rows["vk-moe-matmul"], 0.0)  # no expert matrix: the figure is 0, not unknown

    def test_a_figure_at_its_threshold_applies(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.3))
        self.assertEqual([row["id"] for row in families.applicable(self.c)], ["vk-fuse-small-ops", "vk-moe-matmul"])
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.2999))
        self.assertEqual([row["id"] for row in families.applicable(self.c)], ["vk-fuse-small-ops"])

    def test_a_strata_profile_reads_the_largest_stage_that_is_work(self):
        self.write_profile(strata_profile())
        (row,) = families.figures(self.c)
        stages = strata_profile()["strata"]["stages"]
        self.assertEqual((stages[0]["name"], stages[0]["share"]), ("waitCPU", 0.2025))  # the largest stage is a wait: it does not count
        self.assertEqual((row["id"], row["value"], row["applies"]), ("hip-fewer-launches", 0.1815, True))
        self.assertEqual([entry["id"] for entry in families.applicable(self.c)], ["hip-fewer-launches"])
        doc = strata_profile()
        doc["strata"]["stages"][1]["share"] = 0.0799
        self.write_profile(doc)
        self.assertEqual((families.figures(self.c)[0]["applies"], families.applicable(self.c)), (False, []))
        doc["strata"]["stages"][1]["share"] = 0.08
        self.write_profile(doc)
        self.assertEqual([entry["id"] for entry in families.applicable(self.c)], ["hip-fewer-launches"])

    def test_a_wait_that_is_the_largest_stage_does_not_make_the_family_apply(self):
        self.write_profile(strata_profile(None))  # the fixture as the engine printed it: waitCPU 20.3 %, the largest work stage 7.2 %
        (row,) = families.figures(self.c)
        self.assertEqual((row["value"], row["applies"]), (0.0716, False))
        doc = strata_profile(None)
        doc["strata"]["stages"] = [stage for stage in doc["strata"]["stages"] if stage["name"].startswith("wait")]
        self.write_profile(doc)  # nothing but waits
        (row,) = families.figures(self.c)
        self.assertEqual((row["value"], row["applies"]), (None, False))
        self.assertIn("no GPU stage that is work", row["why"])

    def test_a_profile_that_measured_nothing_applies_to_no_family(self):
        doc = llama_profile()
        doc["llama"]["decode"] = None  # no steady decode graph in the logs
        self.write_profile(doc)
        rows = families.figures(self.c)
        self.assertEqual([(row["value"], row["applies"]) for row in rows], [(None, False)] * 5)
        self.assertTrue(all(row["why"] for row in rows))
        doc = strata_profile()
        doc["strata"]["stages"] = []
        self.write_profile(doc)
        row = families.figures(self.c)[0]
        self.assertEqual((row["value"], row["applies"]), (None, False))
        self.assertIn("no GPU stage that is work", row["why"])

    def test_an_engine_without_a_table_has_no_family(self):
        self.write_profile({"arm": "base", "engine": "strata-inkling", "strata": strata_profile()["strata"], "speed_note": ""})
        self.assertEqual((families.figures(self.c), families.applicable(self.c)), ([], []))

    def test_no_profile_is_said(self):
        with self.assertRaisesRegex(families.FamilyError, r"campaign t1 has no profile/PROFILE.json: run `scripts/overgear profile-report t1`"):
            families.figures(self.c)
        os.makedirs(os.path.dirname(profile.report_files(self.c)[0]))
        fsio.write_text(profile.report_files(self.c)[0], "{")
        with self.assertRaisesRegex(families.FamilyError, r"cannot read .*PROFILE.json"):
            families.figures(self.c)


class DenseProductsTest(FamiliesBase):
    """The family of the dense products acts on what is over the bytes' floor, and not on their share: a model whose products are at the memory's speed has nothing to gain there."""

    def setUp(self):
        super().setUp()
        found = copy.deepcopy(read_json_fixture("vk-profiles.json")["dense"])
        self.doc, self.groups = found["profile"], found["groups"]
        self.start_patch(findings, "tensor_groups", lambda path, table: self.groups)
        self.start_patch(machine, "facts", lambda *args, **kwargs: {"vram_read_gbps": 771.3, "ram_read_gbps": {"16": 73.0}, "at": "2026-12-19", "replaced": None})

    def slowed(self, total_us: float) -> dict:
        self.doc["llama"]["decode"]["total_us"] = self.doc["llama"]["graphs"][0]["total_us"] = total_us
        self.write_profile(self.doc)
        model = os.path.join(self.c.dir, "intake.json")
        fsio.write_json(model, {"slug": SLUG, "context": CONTEXT, "model": {"id": MODEL, "name": MODEL, "arch": ARCH, "path": self.model_file}})
        return {row["id"]: row for row in families.figures(self.c)}["vk-matvec"]

    def test_its_figure_is_the_part_of_the_step_over_the_floor(self):
        row = self.slowed(6920.34)
        self.assertEqual((row["value"], row["applies"]), (0.0, False))  # the real profile: 81 % of the graph, and all of it at the card's bandwidth
        row = self.slowed(12000.0)
        self.assertAlmostEqual(row["value"], 0.8141 - (3795994624 + 675430400) / 771.3e9 * 1000 / 12.0, places=3)
        self.assertTrue(row["applies"])

    def test_a_machine_without_the_bandwidth_and_a_step_in_splits_have_no_figure(self):
        self.start_patch(machine, "facts", lambda *args, **kwargs: {"vram_read_gbps": None, "ram_read_gbps": None, "at": None, "replaced": None})
        self.assertIn("scripts/overgear machine", self.slowed(12000.0)["why"])
        self.doc["llama"]["splits"] = 24
        self.assertIn("splits", self.slowed(12000.0)["why"])

    def test_one_job_of_a_finding_has_the_familys_goal_and_checks_and_what_was_found(self):
        self.slowed(12000.0)
        reading = families.read(self.c)
        self.assertEqual(families.make_one(reading, "vk-matvec", "improve-t1-matrix-products-r1", "What was found: 458 GB/s."), "c1")
        job = code.load("c1")
        self.assertEqual((job["kind"], job["family"], job["flavour"], job["label"], job["drivers"]), ("patch", "llama", "vulkan", "improve-t1-matrix-products-r1", None))
        self.assertEqual([check["name"] for check in job["checks"]], ["shaders-valid", "mul-mat-ops", "mul-mat-ops-pinned-cases", "differs", "shader-bench"])
        for words in ("read 4471 MB in 9.77 ms of a step, 458 GB/s, and the card's memory gives 771 GB/s", "- MUL_MAT_VEC q8_0 m=9216 n=1 k=2560: 64 nodes, 27.3 %"):
            self.assertIn(words, job["goal"])
        self.assertTrue(job["goal"].endswith("\n\nWhat was found: 458 GB/s."))
        self.assertFalse(os.path.exists(os.path.join(paths.lab_root(), "batches")))

    def test_the_bench_of_the_job_times_the_products_that_the_step_runs_with_their_counts(self):
        self.slowed(12000.0)
        families.make_one(families.read(self.c), "vk-matvec", "improve-t1-matrix-products-r1", "What was found: 458 GB/s.")
        check = next(each for each in code.load("c1")["checks"] if each["name"] == shaderbench.CHECK_NAME)
        argv = check["argv"]
        shapes = shaderbench.read_shapes(argv[argv.index("--shapes") + 1])  # what the check is given is what it reads
        self.assertEqual(shapes[0], {"type": "q8_0", "m": 9216, "n": 1, "k": 2560, "count": 64})
        top = [entry for entry in self.doc["llama"]["decode"]["top"] if "MUL_MAT_VEC q" in entry["name"]]
        self.assertEqual([(shape["m"], shape["count"]) for shape in shapes], [(int(re.search(r"m=(\d+)", entry["name"]).group(1)), entry["count"]) for entry in top])
        self.assertEqual((check["gpu"], check["took_effect"], check["base_exit"], check["env"]), (True, True, 1, {"PYTHONPATH": "{repo}"}))
        # The base against itself is what the runner tries first: exit 1 with these words, and not the exit 2 of a build that cannot be timed.
        self.assertRegex(shaderbench.NOT_FASTER + ": the change must", check["base_stdout_matches"])
        self.assertTrue(os.path.isfile(os.path.join(code.job_dir("c1"), "checks", shaderbench.CHECK_NAME, "shaderbench.py")))
        self.assertEqual([argv[argv.index(flag) + 1] for flag in ("--base", "--change", "--base-tree", "--change-tree")], ["{base_bin}", "{bin}", "{base_tree}", "{tree}"])
        for name in ("products.cpp", "llama_program.sh"):  # what measures how exact the products are is given to the driver too
            self.assertTrue(os.path.isfile(os.path.join(code.job_dir("c1"), "checks", shaderbench.CHECK_NAME, name)))
        for words in ("the check `shader-bench`", "take back what made a shape slower", "keep the base's choice for the small ones"):
            self.assertIn(words, code.load("c1")["goal"])

    def test_a_step_whose_products_are_no_weights_has_no_shapes(self):
        self.doc["llama"]["decode"]["top"] = [{"name": "MUL_MAT f32 m=64 n=1 k=64", "count": 3, "share": 0.1}, {"name": "ADD", "count": 3, "share": 0.1}]
        self.slowed(12000.0)
        with self.assertRaisesRegex(families.FamilyError, "'mul_mat_shapes' cannot be filled: none of the largest entries"):
            families.render(next(each for each in families.load("llama-vulkan") if each["id"] == "vk-matvec"), families.read(self.c))

    def test_a_family_that_the_recipe_skips_or_that_is_none_makes_no_job(self):
        self.slowed(12000.0)
        self.recipe(skip={"vk-matvec": "every variant was slower"})
        with self.assertRaisesRegex(families.FamilyError, "the recipe skips the family vk-matvec: every variant was slower"):
            families.make_one(families.read(self.c), "vk-matvec", "l", "w")
        with self.assertRaisesRegex(families.FamilyError, "no family 'nope' for llama-vulkan"):
            families.make_one(families.read(self.c), "nope", "l", "w")
        self.nothing_was_made()
        self.assertEqual(families.make_one(families.read(self.c), "vk-matvec", "l", "w", use_recipe=False), "c1")  # `improve --no-recipe`


class AttentionTest(FamiliesBase):
    """The family of the attention acts on what the attention of a step at the longest text of the profile takes over its floor: Muse Glimmer's of 2026-12-22, before the patch 0054."""

    def setUp(self):
        super().setUp()
        self.doc = copy.deepcopy(read_json_fixture("vk-muse.json"))["profile"]
        self.start_patch(machine, "facts", lambda *args, **kwargs: {"vram_read_gbps": 811.0, "matrix_tflops": 64.9, "ram_read_gbps": None, "at": "2026-12-19", "replaced": None})

    def row(self) -> dict:
        self.write_profile(self.doc)
        return {row["id"]: row for row in families.figures(self.c)}["vk-attention"]

    def test_its_figure_is_the_part_of_the_long_step_over_the_floor(self):
        row = self.row()
        self.assertAlmostEqual(row["value"], 0.1020, delta=0.001)
        self.assertTrue(row["applies"])
        self.doc["llama"]["decode"]["attention"]["us"] = 2300.0  # with the patch
        self.assertFalse(self.row()["applies"])

    def test_a_profile_that_did_not_read_it_has_no_figure(self):
        for change in (lambda: self.doc["llama"]["decode"].pop("attention"), lambda: self.doc["llama"].update(splits=24)):
            change()
            row = self.row()
            self.assertEqual((row["value"], row["applies"]), (None, False))
            self.assertIn("scripts/overgear machine", row["why"])

    def test_the_job_times_the_models_attention_at_the_lengths_of_the_profile(self):
        self.row()
        self.assertEqual(families.make_one(families.read(self.c), "vk-attention", "improve-t1-deep-attention-r1", "What was found: 4.39 ms."), "c1")
        job = code.load("c1")
        check = next(each for each in job["checks"] if each["name"] == attentionbench.CHECK_NAME)
        argv = check["argv"]
        self.assertEqual(argv[argv.index("--shapes") + 1], "q4_0:128:32:2:6:33792:13,q4_0:128:32:2:6:2560:39")
        self.assertEqual([shape["count"] for shape in attentionbench.read_shapes(argv[argv.index("--shapes") + 1])], [13, 39])  # what the check is given is what it reads
        self.assertEqual([argv[argv.index(flag) + 1] for flag in ("--base", "--change", "--base-tree", "--change-tree")], ["{base_bin}", "{bin}", "{base_tree}", "{tree}"])
        self.assertEqual((check["gpu"], check["took_effect"], check["base_exit"], check["env"]), (True, True, 1, {"PYTHONPATH": "{repo}"}))
        self.assertRegex(attentionbench.NOT_FASTER + ": the change must", check["base_stdout_matches"])
        for name in ("attentionbench.py", "shaderbench.py", "attention.cpp", "llama_program.sh"):
            self.assertTrue(os.path.isfile(os.path.join(code.job_dir("c1"), "checks", attentionbench.CHECK_NAME, name)), name)
        for words in ("with 33792 cells of the K/V cache in use the attention takes 4.39 of the 35.0 ms of a step (12.5 %), with K/V in q4_0", "- FLASH_ATTN_EXT dst(128,32,6,1),  q(128,6,32,1),  k(128,33792,2,1)", ": 13 nodes",
                      "the check `attention-bench`"):
            self.assertIn(words, job["goal"])
        self.assertTrue(job["goal"].endswith("\n\nWhat was found: 4.39 ms."))


class DraftListTest(FamiliesBase):
    """The family that teaches the MTP head of an architecture to draft among a list acts on what the whole LM head takes of a step, where the build has the draft vocabulary and no patch for this architecture."""

    def setUp(self):
        super().setUp()
        made = copy.deepcopy(read_json_fixture("vk-profiles.json"))["mtp"]
        self.doc, self.there = made["profile"], {"mtp": True, "dflash2": None, "arch": "newarch", "list": "/lists/gpt2-new-248320.txt", "patched": True, "reads_list": False}
        del self.doc["llama"]["start"]["options"]["draft_vocab"]
        self.doc["llama"]["drafters"] = self.there
        self.start_patch(machine, "facts", lambda *args, **kwargs: {"vram_read_gbps": 771.0, "matrix_tflops": 60.0, "ram_read_gbps": None, "at": "2026-12-19", "replaced": None})
        self.start_patch(findings, "tensor_groups", lambda *args, **kwargs: made["groups"])

    def row(self) -> dict:
        self.write_profile(self.doc, intake=False)
        fsio.write_json(os.path.join(self.c.dir, "intake.json"), {"slug": SLUG, "context": CONTEXT, "model": {"id": MODEL, "name": MODEL, "arch": ARCH, "path": "/models/m.gguf"}, "sizes": {"vram_bytes": 24 << 30}})
        return {row["id"]: row for row in families.figures(self.c)}["mtp-draft-list"]

    def test_its_figure_is_the_time_of_the_whole_head_and_it_is_known_only_where_a_patch_is_what_lacks(self):
        row = self.row()
        self.assertAlmostEqual(row["value"], 0.978 * 248320 * 2720 / 771.0 / 1e6 / llamafindings_step(self.doc), places=3)
        self.assertTrue(row["applies"])
        for change in ({"reads_list": True}, {"reads_list": None}, {"patched": False}, {"list": None}):
            self.doc["llama"]["drafters"] = {**self.there, **change}
            row = self.row()
            self.assertEqual((row["value"], row["applies"]), (None, False), change)
            self.assertIn("scripts/overgear drafters", row["why"])

    def test_the_job_says_what_to_copy_and_asks_the_tree_whether_its_graph_reads_the_list(self):
        self.row()
        self.assertEqual(families.make_one(families.read(self.c), "mtp-draft-list", "improve-t1-draft-head-r1", "What was found: 675 MB."), "c1")
        job, arch = code.load("c1"), families.read(self.c).intake["model"]["arch"]
        for words in ("gpt2-new-248320.txt", "a draft reads 804 MB, 675 MB of them the LM head", "in the MTP graph of %s, and in no other graph" % arch, "`model.draft_ids`"):
            self.assertIn(words, job["goal"])
        check = next(each for each in job["checks"] if each["name"] == "reads-the-list")
        self.assertEqual((check["argv"], check["took_effect"]), (["python3", "-m", "firemine.llama_arch", "--draft-vocabulary", "{tree}"], True))
        self.assertRegex("aaa\n%s\nzzz" % arch, re.compile(check["expect"]["stdout_matches"], re.MULTILINE))
        self.assertNotRegex("aaa\n%s2\nzzz" % arch, re.compile(check["expect"]["stdout_matches"], re.MULTILINE))


def llamafindings_step(doc: dict) -> float:
    """The milliseconds of a step of the profile: its decode graph and the drafter's."""
    section = doc["llama"]
    return (section["decode"]["total_us"] + sum(each["total_us"] * each["per_step"] for each in section["graphs"] if each["nodes"] != section["decode"]["nodes"])) / 1000


class GoalTest(FamiliesBase):
    def test_goal_fields_are_filled_from_the_profile(self):
        doc = llama_profile()
        self.write_profile(doc)
        reading = families.read(self.c)
        found = families.render(self.family("vk-fuse-small-ops"), reading)
        goal = found["goal"]
        self.assertNotRegex(goal, r"\{\{\w+\}\}")
        decode = doc["llama"]["decode"]
        self.assertIn("%d nodes" % decode["nodes"], goal)
        self.assertIn(ARCH, goal)
        self.assertIn("src/models/%s.cpp" % ARCH, goal)
        self.assertIn("41.5 %", goal)  # the figure: the share of the graph outside MUL_MAT, MUL_MAT_ID and FLASH_ATTN_EXT
        self.assertIn("25.0 %", goal)  # the threshold
        self.assertIn("1340", goal)  # the barrier intervals of the concurrent logger
        # the five largest ops of the rest, in order, with their shares; none of the matrix ops
        ranked = [(op, share) for op, share in decode["by_op"].items() if op not in ("MUL_MAT", "MUL_MAT_VEC", "MUL_MAT_ID", "MUL_MAT_ID_VEC", "FLASH_ATTN_EXT")]
        self.assertEqual([op for op, _ in ranked[:5]], ["RMS_NORM", "SCALE", "SIGMOID", "ADD", "LIGHTNING_INDEXER"])
        lines = [line for line in goal.splitlines() if line.startswith("- ")]
        self.assertEqual(lines, ["- RMS_NORM: 9.3 %", "- SCALE: 4.0 %", "- SIGMOID: 3.9 %", "- ADD: 3.0 %", "- LIGHTNING_INDEXER: 2.1 %"])
        self.assertNotIn("MUL_MAT_VEC: ", goal)
        for fusion in decode["fused"]:  # the fusions the graph has already, so that the driver does not make one again
            self.assertIn(fusion, goal)
        self.assertIn("RMS_NORM_MUL 154", goal)

    def test_the_moe_goal_names_the_expert_matrices_of_the_graph(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        goal = families.render(self.family("vk-moe-matmul"), families.read(self.c))["goal"]
        self.assertNotRegex(goal, r"\{\{\w+\}\}")
        self.assertIn("35.0 %", goal)
        self.assertIn("30.0 %", goal)
        entries = [line for line in goal.splitlines() if line.startswith("- ")]
        self.assertTrue(entries)
        self.assertTrue(all("MUL_MAT_ID" in line for line in entries))  # only the entries of that op, with the quantization and the shape
        self.assertIn("- MUL_MAT_ID_VEC iq3_s m=512 n=8 k=2048 n_expert=256: 32 nodes, 3.5 %", entries)
        self.assertIn("- MUL_MAT_ID_MUL MUL_MAT_ID_VEC iq4_xs m=2048 n=8 k=512 n_expert=256: 16 nodes, 2.0 %", entries)

    def test_the_strata_goal_names_the_largest_stages(self):
        self.write_profile(strata_profile())
        self.write_run_config()
        found = families.render(self.family("hip-fewer-launches"), families.read(self.c))
        goal = found["goal"]
        self.assertNotRegex(goal, r"\{\{\w+\}\}")
        self.assertIn("is 18.2 % of that total", goal)  # the largest stage that is work, not the wait that is larger
        self.assertIn("8.0 %", goal)
        self.assertIn("20.94 ms per window", goal)
        lines = [line for line in goal.splitlines() if line.startswith("- ")]
        stages = [stage for stage in strata_profile()["strata"]["stages"] if not stage["name"].startswith("wait")]  # the waits are not launches
        self.assertEqual(lines[0], "- gdn VRAM hits: 3.8 ms per window, 18.2 %")
        self.assertEqual(len(lines), 5)
        self.assertEqual([line.split(": ")[0] for line in lines], ["- %s %s" % (stage["kind"], stage["name"]) for stage in stages[:5]])
        self.assertFalse(any(" wait" in line for line in lines))

    def test_the_engine_check_runs_the_engine_as_the_profile_ran_it(self):
        self.write_profile(strata_profile())
        self.write_run_config()
        check = families.render(self.family("hip-fewer-launches"), families.read(self.c))["checks"][1]
        script = check["argv"][2]
        self.assertIn("--pack /m/strata/pack-resident --native /m/strata/trunk40.gguf --kv q4_0 --max-context 1048576 --conversation-cache-mib 2048 --adapt-swaps 96 "
                      "--name 'a b' --prompt-cache 0 --adapt-swaps 0 --pcie-frac 0 --tokens", script)  # the reproducible mode's flags come after the profile's: the last wins
        self.assertIn("GPU_PINNED_MIN_XFER_SIZE=1048576 STRATA_PLE_ANON_RAM=1 STRATA_IQ_MT_MIN=1 STRATA_PREFILL_CPU_SHARE=0 ", script)  # the engine's variables, then the mode's
        for logger in ("STRATA_DECODE_TIMING", "STRATA_DRAFT_LOG", "STRATA_VERIFY_PROFILE"):
            self.assertNotIn(logger, script)

    def test_the_reproducible_mode_is_the_one_numerics_lays(self):
        from overgear import numerics
        self.write_profile(strata_profile())
        reading = families.read(self.c)
        self.assertEqual(families.reproducible_args(reading).split(), numerics.REPRODUCIBLE_ARGS)
        self.assertEqual(families.reproducible_env(reading).split(), ["%s=%s" % pair for pair in numerics.REPRODUCIBLE_ENV.items()])

    def test_a_profile_without_the_run_config_of_its_stages_arm_cannot_make_the_strata_check(self):
        self.write_profile(strata_profile())
        with self.assertRaisesRegex(families.FamilyError, r"the run config of the profile's arm base-stages is not there"):
            families.render(self.family("hip-fewer-launches"), families.read(self.c))

    def test_a_field_that_the_profile_lacks_reads_not_measured(self):
        doc = llama_profile()
        doc["llama"]["barrier_intervals"] = None
        self.write_profile(doc)
        self.assertIn("the barrier intervals of its concurrent mode: not measured", families.render(self.family("vk-fuse-small-ops"), families.read(self.c))["goal"])

    def test_the_arch_and_the_model_come_from_the_intake(self):
        self.write_profile(llama_profile(), intake=False)
        reading = families.read(self.c)
        with self.assertRaisesRegex(families.FamilyError, r"campaign t1 has no intake.json"):
            families.render(self.family("vk-fuse-small-ops"), reading)


class MakeTest(FamiliesBase):
    def test_make_creates_patch_jobs_and_a_batch(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        self.assertEqual(self.make(), "b1")
        order = ["vk-fuse-small-ops", "vk-moe-matmul"]  # the table's order
        base = None
        for job_id, family_id in zip(("c1", "c2"), order):
            job, wanted = code.load(job_id), self.family(family_id)
            self.assertEqual((job["kind"], job["family"], job["flavour"], job["label"], job["state"], job["drivers"], job["driverless"]),
                             ("patch", "llama", "vulkan", "family-" + family_id, "new", None, False))
            self.assertEqual([patch["name"] for patch in job["tree"]["patches"]], list(PATCHES))  # every patch of firemine, in order
            rendered = families.render(wanted, families.read(self.c))
            self.assertEqual(job["files_hint"], rendered["files_hint"])
            self.assertIn("src/models/%s.cpp" % ARCH, rendered["files_hint"]) if family_id == "vk-fuse-small-ops" else None  # the model's own graph file
            self.assertEqual((job["goal"], job["checks"]), (rendered["goal"], [checks.validate(check) for check in rendered["checks"]]))
            self.assertTrue(any(check["took_effect"] for check in job["checks"]))
            base = base or code.base_variant_id(job["tree"], "vulkan")
            self.assertEqual(code.base_variant_id(job["tree"], "vulkan"), base)  # one base variant for the batch: the pin and the patches
        self.assertRegex(base, r"^llama-vulkan-[0-9a-f]{12}$")
        found = batch.Batch.open("b1").read()
        self.assertEqual((found["codes"], found["budget_minutes"], found["state"]), (["c1", "c2"], 480, "new"))
        wanted = [batch.speed_entry(job_id, SLUG, "family-%s-%s" % (family_id, job_id), base, MODEL, "llama-vulkan", {"max_context": CONTEXT},
                                    self.family(family_id)["workloads"], numerics=True)
                  for job_id, family_id in zip(("c1", "c2"), order)]
        self.assertEqual([{key: value for key, value in entry.items() if key not in ("state", "why")} for entry in found["speed"]], wanted)
        self.assertEqual([entry["numerics"] for entry in found["speed"]], [True, True])
        self.assertEqual([entry["state"] for entry in found["speed"]], ["waiting", "waiting"])
        self.assertTrue(any("c1" in note and "vk-fuse-small-ops" in note for note in self.notes))
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as handle:
            diary = handle.read()
        self.assertRegex(diary, r"(?m)^## \S+ families$")
        self.assertIn("batch b1", diary)
        self.assertIn("vk-moe-matmul", diary)

    def test_the_series_of_families_make_run_with_the_patch(self):
        """The arguments and the variables that the launcher starts the model's engine with are in both arms, as the options of the start are; those of a start on another engine are not."""
        self.write_profile(llama_profile())
        for engine, patch, laid in (("llama-vulkan", {"llama": {"llama-vulkan": {"extra_args": ["--no-mmap"]}}}, {"llama": {"llama-vulkan": {"extra_args": ["--no-mmap"]}}}),
                                    ("strata-q4", {"strata_q4": {"extra_args": ["--promote", "8"]}}, None)):
            with self.subTest(engine=engine):
                self.installed = dict(self.installed, engine=engine, config_patch=patch)
                (entry,) = batch.Batch.open(self.make(["vk-fuse-small-ops"])).read()["speed"]
                self.assertEqual(entry["spec"]["config_patch"], laid)

    def test_driver_local_makes_every_job_a_job_of_the_brain_alone_and_gives_claude_no_attempt(self):
        """A research night with no Claude: `driver` is each job's `drivers`, and the batch's cap of Claude's attempts is 0 (no driver: the configuration's order
        and cap)."""
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        self.make(driver="local")
        self.assertEqual([code.load(job_id)["drivers"] for job_id in ("c1", "c2")], [["local"]] * 2)
        self.assertEqual(batch.Batch.open("b1").read()["claude_cap"], 0)

    def test_driver_claude_gives_each_job_one_attempt_of_the_pool_of_the_batch(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        self.make(driver="claude")
        self.assertEqual([code.load(job_id)["drivers"] for job_id in ("c1", "c2")], [["claude"]] * 2)
        self.assertEqual(batch.Batch.open("b1").read()["claude_cap"], 2)

    def test_no_driver_keeps_the_configurations_order_and_cap(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        self.make()
        self.assertEqual([code.load(job_id)["drivers"] for job_id in ("c1", "c2")], [None] * 2)
        self.assertEqual(batch.Batch.open("b1").read()["claude_cap"], 2)

    def test_an_unknown_driver_is_refused_before_anything_is_made(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        with self.assertRaisesRegex(drivers.DriverError, "unknown driver 'gpt'"):
            self.make(driver="gpt")
        self.nothing_was_made()

    def test_only_one_family_is_made_when_one_is_asked_for(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        self.assertEqual(self.make(["vk-moe-matmul"]), "b1")
        self.assertEqual([code.load("c1")["label"]], ["family-vk-moe-matmul"])
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1"])

    def test_a_family_below_its_threshold_is_not_made(self):
        self.write_profile(llama_profile())  # MUL_MAT_ID is 13.2 % and its family acts from 30 %
        self.assertEqual(self.make(), "b1")  # without a name it is left out
        self.assertEqual(os.listdir(os.path.join(paths.lab_root(), "code")), ["c1"])
        self.assertEqual(code.load("c1")["label"], "family-vk-fuse-small-ops")
        self.assertTrue(any("vk-moe-matmul left out: 13.2 % of 30.0 %, below its threshold" in note for note in self.notes))  # said, with the figure
        lab = paths.lab_root()
        before = sorted(os.listdir(os.path.join(lab, "code"))), sorted(os.listdir(os.path.join(lab, "batches")))
        with self.assertRaisesRegex(families.FamilyError, r"vk-moe-matmul acts from 30.0 % and the profile has 13.2 %"):
            self.make(["vk-moe-matmul"])  # named, it is refused
        with self.assertRaisesRegex(families.FamilyError, r"vk-moe-matmul acts from 30.0 % and the profile has 13.2 %"):
            self.make(["vk-fuse-small-ops", "vk-moe-matmul"])  # and nothing of the others is made either
        self.assertEqual((sorted(os.listdir(os.path.join(lab, "code"))), sorted(os.listdir(os.path.join(lab, "batches")))), before)

    def test_no_family_that_applies_is_an_error_that_names_the_figures(self):
        doc = llama_profile()
        doc["llama"]["decode"]["by_op"] = {"MUL_MAT_VEC": 0.9, "MUL_MAT_ID_VEC": 0.01, "ADD": 0.09}
        self.write_profile(doc)
        with self.assertRaisesRegex(families.FamilyError, r"no family applies to the profile of t1 \(llama-vulkan\): vk-fuse-small-ops 9\.0 %, needs 25\.0 %; "
                                                          r"vk-moe-matmul 1\.0 %, needs 30\.0 %"):
            self.make()
        self.nothing_was_made()

    def test_the_real_shape_of_a_strata_make(self):
        self.write_profile(strata_profile())
        self.write_run_config()
        self.assertEqual(self.make(), "b1")
        job = code.load("c1")
        self.assertEqual((job["kind"], job["family"], job["flavour"], job["label"]), ("patch", "strata-q4", None, "family-hip-fewer-launches"))
        self.assertEqual([patch["name"] for patch in job["tree"]["patches"]], list(PATCHES))
        entry = batch.Batch.open("b1").read()["speed"][0]
        self.assertEqual((entry["spec"]["engine"], entry["spec"]["workloads"], entry["old_variant"], entry["numerics"]),
                         ("strata-q4", ["u2", "u5"], code.base_variant_id(job["tree"], None), True))
        self.assertRegex(entry["old_variant"], r"^strata-q4-x-[0-9a-f]{12}$")
        self.assertEqual(entry["sid"], "family-hip-fewer-launches-c1")
        self.assertIs(job["exact"], True)  # the family promises bit for bit: the numerics of the job pass only when the arm is the base's
        self.assertEqual([check["name"] for check in job["checks"]], ["parity", "launches-fall"])
        self.assertEqual(sorted(os.listdir(os.path.join(paths.lab_root(), "code", "c1", "checks"))), ["launches-fall", "parity"])  # what the session may read of the checks
        self.assertEqual(sorted(os.listdir(os.path.join(paths.lab_root(), "code", "c1", "checks", "parity"))), ["ctest_cover.py"])
        self.assertEqual(sorted(os.listdir(os.path.join(paths.lab_root(), "code", "c1", "checks", "launches-fall"))), ["ktrace.cpp", "script.sh"])
        self.assertIn("`Kernels: name, name`", read_task(paths.lab_root(), "c1"))

    def test_an_unknown_family_and_a_family_of_another_engine_are_refused(self):
        self.write_profile(llama_profile())
        for ids, pattern in ((["nope"], r"no family 'nope' for llama-vulkan: its families are vk-fuse-small-ops, vk-moe-matmul"),
                             (["hip-fewer-launches"], r"no family 'hip-fewer-launches' for llama-vulkan"),
                             ([], r"--only names no family"),
                             (["vk-fuse-small-ops", "vk-fuse-small-ops"], r"names vk-fuse-small-ops twice")):
            with self.subTest(ids=ids):
                with self.assertRaisesRegex(families.FamilyError, pattern):
                    self.make(ids)
                self.nothing_was_made()

    def test_llama_hip_is_refused_as_scouting_refuses_it(self):
        doc = llama_profile()
        doc["engine"] = "llama-hip"
        self.write_profile(doc)
        with self.assertRaisesRegex(scout.ScoutError, r"families for llama-hip is not built: its backend-ops check would need the ROCm backend"):
            self.make()
        self.nothing_was_made()

    def test_an_engine_without_a_table_is_refused(self):
        self.write_profile({"arm": "base", "engine": "strata-inkling", "strata": strata_profile()["strata"], "speed_note": ""})
        with self.assertRaisesRegex(families.FamilyError, r"no family applies to the profile of t1 \(strata-inkling\): the engine has no families"):
            self.make()
        self.nothing_was_made()

    def test_what_is_refused_before_anything_is_made(self):
        self.write_profile(llama_profile())
        with self.assertRaisesRegex(batch.BatchError, "whole number of minutes"):
            self.make(budget_minutes=0)
        with self.assertRaisesRegex(campaign.CampaignError, "nowhere"):
            families.make("nowhere", note=self.notes.append)
        self.nothing_was_made()
        os.unlink(os.path.join(self.c.dir, "intake.json"))
        with self.assertRaisesRegex(families.FamilyError, r"campaign t1 has no intake.json"):
            self.make()
        self.nothing_was_made()
        fsio.write_json(os.path.join(self.c.dir, "intake.json"), {"model": {"id": "not-registered", "arch": ARCH}})
        with self.assertRaisesRegex(scout.ScoutError, r"no registered model 'not-registered'"):
            self.make()
        self.nothing_was_made()

    def test_a_speed_series_that_would_be_refused_leaves_nothing(self):
        self.write_profile(llama_profile())

        def refuse(spec):
            raise scout.arms.ArmError("a workload that no one has")

        with mock.patch.object(scout.arms, "check_spec", refuse):
            with self.assertRaisesRegex(scout.ScoutError, r"the speed series of the jobs would be refused: a workload that no one has"):
                self.make()
        self.nothing_was_made()

    def test_a_second_make_makes_new_jobs_with_new_series(self):
        self.write_profile(llama_profile())
        self.assertEqual(self.make(), "b1")
        self.assertEqual(self.make(), "b2")
        self.assertEqual([entry["sid"] for entry in batch.Batch.open("b2").read()["speed"]], ["family-vk-fuse-small-ops-c2"])

    def test_a_make_does_not_change_the_profile_or_the_campaigns_phases(self):
        self.write_profile(llama_profile())
        path = profile.report_files(self.c)[0]

        def state() -> tuple:
            with open(path, "rb") as handle:
                return handle.read(), json.dumps(Campaign.open(paths.campaign_root(), SLUG).state["phases"], sort_keys=True)

        before = state()
        self.make()
        self.assertEqual(state(), before)


class CheckScriptsTest(FamiliesBase):
    """The took-effect checks run for real with fakes of the programs they start: what they print, and what makes them pass."""

    def executable(self, path: str, text: str) -> str:
        write(os.path.dirname(path), os.path.basename(path), text)
        os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)
        return path

    FAKE_SERVER = '''#!/usr/bin/env python3
import http.server, os, sys
here = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(here, "dead")):
    sys.exit(3)
port = int(sys.argv[sys.argv.index("--port") + 1])
concurrent = os.environ.get("GGML_VK_PERF_LOGGER_CONCURRENT") == "1"  # the logger's other mode prints a line where a barrier is, so its count is the barrier intervals
with open(os.path.join(here, "modes"), "a") as record:
    record.write("concurrent\\n" if concurrent else "serial\\n")
nodes = int(open(os.path.join(here, "intervals" if concurrent and os.path.exists(os.path.join(here, "intervals")) else "nodes")).read())
silent = os.path.exists(os.path.join(here, "silent"))
fails = os.path.exists(os.path.join(here, "fails"))

def block(count):
    if not silent:
        sys.stderr.write("----------------\\nVulkan Timings:\\nADD: %d x 1.5 us = %g us\\nMUL: 2 x 1 us = 2 us\\nTotal time: %g us.\\n" % (count - 2, 1.5 * (count - 2), 1.5 * count))
        sys.stderr.flush()

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        with open(os.path.join(here, "requests"), "ab") as record:
            record.write(body + b"\\n")
        if fails:
            self.send_response(500); self.end_headers(); return
        block(nodes + 300)  # the prompt's graph
        for _ in range(8):
            block(nodes)
        self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
    def log_message(self, *args):
        pass

http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''

    def llama_bin(self, name: str, nodes: int, *flags, intervals: int | None = None) -> str:
        """A fake `llama-server` that logs `nodes` nodes a decode graph, and `intervals` barrier intervals in the logger's concurrent mode (the same number when it is None)."""
        directory = os.path.join(self.scratch, name, "bin")
        self.executable(os.path.join(directory, "llama-server"), self.FAKE_SERVER)
        write(directory, "nodes", str(nodes))
        if intervals is not None:
            write(directory, "intervals", str(intervals))
        for flag in flags:
            write(directory, flag, "")
        return directory

    DISPATCH_PORTS = {"18732": str(PORT_BASE + 70), "18733": str(PORT_BASE + 71)}  # the base's and the new server's, which the script of the check fixes
    DISPATCH_WAIT = {"seq 1 900": "seq 1 18000", "sleep 1\n": "sleep 0.05\n"}  # it looks once a second, for a quarter of an hour, whether a server is up: a fake one is up at once

    def own_ports(self, check: dict) -> dict:
        """The dispatch check with the two ports its script starts the servers on (the real ones are fixed, outside the launcher's) taken from the
        block of this process (`ports.py`): another run of the tests that starts the same check would bind the same two, and its fake server
        would answer for this one's (or die of the port in use). The script must hold both, or the test would go on running on the fixed ports.
        Its look at a server that is not up yet comes sooner too."""
        argv, scripts = [], 0
        for word in check["argv"]:
            if all(port in word for port in self.DISPATCH_PORTS):
                for fixed, own in {**self.DISPATCH_PORTS, **self.DISPATCH_WAIT}.items():
                    self.assertIn(fixed, word)
                    word = word.replace(fixed, own)
                scripts += 1
            argv.append(word)
        self.assertEqual(scripts, 1, "the script of the check no longer names the ports %s" % ", ".join(self.DISPATCH_PORTS))
        return {**check, "argv": argv}

    def check_config(self) -> dict:
        return {"data_dir": self.data_dir, "gpu": 0, "llama": firemine_config.defaults()["llama"]}

    def run_check(self, family_id: str, name: str, base_bin: str, new_bin: str) -> dict:
        self.write_profile(llama_profile() if family_id.startswith("vk-") else strata_profile())
        if family_id == "hip-fewer-launches":
            self.write_run_config()
        check = next(found for found in families.render(self.family(family_id), families.read(self.c))["checks"] if found["name"] == name)
        if name == "decode-dispatches-fall":
            check = self.own_ports(check)
        new, base = [{"id": "v", "family": "llama" if family_id.startswith("vk-") else "strata-q4", "flavour": "vulkan" if family_id.startswith("vk-") else None,
                      "binaries": {"server_bin": os.path.join(directory, "llama-server"), "exe": os.path.join(directory, "strata")}, "tree": {"dest": directory}}
                     for directory in (new_bin, base_bin)]
        with mock.patch.object(checks.engines, "vulkan_device_of", return_value="pci-0000_03_00_0!"):
            return checks.run(check, new, self.check_config(), os.path.join(self.scratch, "checks"), base_variant=base)

    def log_of(self, result: dict) -> str:
        with open(result["log"], encoding="utf-8") as handle:
            return handle.read()

    def test_the_dispatch_check_passes_when_the_decode_graph_has_fewer_nodes(self):
        base, new = self.llama_bin("base", 2157), self.llama_bin("new", 2117)
        result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", base, new)
        self.assertEqual((result["passed"], result["why"]), (True, None), self.log_of(result))
        for directory in (base, new):  # both servers decode the same 8 tokens, once for each mode of the logger: an end of text cannot cut one short (a first token that ends it computes no decode graph)
            with open(os.path.join(directory, "requests"), "rb") as handle:
                requests = [json.loads(line) for line in handle.read().splitlines()]
            self.assertEqual(requests, [{"prompt": "1+1=", "n_predict": 8, "temperature": 0, "cache_prompt": False, "ignore_eos": True}] * 2)
        self.assertIn("decode nodes: base 2157, now 2117; barrier intervals: base 2157, now 2117", self.log_of(result))  # the last graph the server logged, not the prompt's (2457)

    def test_the_dispatch_check_fails_on_the_base_itself(self):
        """The check the runner tries on the base has `{bin}` and `{base_bin}` the same: the count cannot fall, which is what a took-effect check is for."""
        directory = self.llama_bin("base", 2157)
        result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", directory, directory)
        self.assertEqual((result["passed"], result["exit"]), (False, 1), self.log_of(result))
        self.assertIn("decode nodes: base 2157, now 2157; barrier intervals: base 2157, now 2157", self.log_of(result))

    def test_the_dispatch_check_fails_when_the_count_rises_or_nothing_is_logged_or_the_server_dies(self):
        base = self.llama_bin("base", 2157)
        for label, new, line in (("more nodes", self.llama_bin("more", 2160), "decode nodes: base 2157, now 2160"),
                                 ("a server that logs nothing", self.llama_bin("silent", 2100, "silent"), "decode nodes: base 2157, now 0; barrier intervals: base 2157, now 0"),
                                 ("a server that dies", self.llama_bin("dead", 2100, "dead"), "decode nodes: base 2157, now 0; barrier intervals: base 2157, now 0"),
                                 ("a completion that fails", self.llama_bin("fails", 2100, "fails"), "decode nodes: base 2157, now 0; barrier intervals: base 2157, now 0")):
            with self.subTest(label):
                result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", base, new)
                self.assertFalse(result["passed"], self.log_of(result))
                self.assertIn(line, self.log_of(result))

    FAKE_OPS = '#!/bin/sh\necho "libraries $LD_LIBRARY_PATH device $DRI_PRIME program $0 arguments $*"\nif [ -n "$FAKE_OPS_FAILS" ]; then exit 1; fi\necho "  Backend Vulkan0: OK"\n'

    def ops_variant(self, name: str, headers: str = "int ggml;\n") -> dict:
        """A llama.cpp variant with a fake `test-backend-ops` beside its `llama-server`, and a tree with the headers of ggml and llama.h that the check compares."""
        root = os.path.join(self.scratch, name)
        write(os.path.join(root, "tree", "ggml", "include"), "ggml.h", headers)
        write(os.path.join(root, "tree", "include"), "llama.h", "int llama;\n")
        self.executable(os.path.join(root, "bin", "test-backend-ops"), self.FAKE_OPS)
        return {"id": name, "family": "llama", "flavour": "vulkan", "binaries": {"server_bin": os.path.join(root, "bin", "llama-server")}, "tree": {"dest": os.path.join(root, "tree")}}

    def run_ops(self, family_id: str, name: str, variant: dict, base: dict) -> dict:
        self.write_profile(llama_profile())
        check = next(found for found in families.render(self.family(family_id), families.read(self.c))["checks"] if found["name"] == name)
        with mock.patch.object(checks.engines, "vulkan_device_of", return_value="pci-0000_03_00_0!"):
            return checks.run(check, variant, self.check_config(), os.path.join(self.scratch, "checks"), base_variant=base)

    def test_the_pinned_cases_run_the_base_test_program_on_the_variants_libraries(self):
        """The cases of `test-backend-ops` and the CPU backend it compares with are built from the session's own tree: the base's program, run with the variant's libraries
        first in the loader's path, tests the variant's ggml on cases the session could not touch."""
        base, variant = self.ops_variant("base"), self.ops_variant("variant")
        for family_id, name, extra in (("vk-fuse-small-ops", "backend-ops-pinned-cases", ""), ("vk-moe-matmul", "mul-mat-id-ops-pinned-cases", " -o MUL_MAT_ID")):
            with self.subTest(name):
                result = self.run_ops(family_id, name, variant, base)
                self.assertEqual((result["passed"], result["why"]), (True, None), self.log_of(result))
                self.assertIn("libraries %s device pci-0000_03_00_0! program %s arguments test -b Vulkan0%s"
                              % (os.path.join(self.scratch, "variant", "bin"), os.path.join(self.scratch, "base", "bin", "test-backend-ops"), extra), self.log_of(result))

    def test_the_pinned_cases_refuse_a_variant_whose_headers_changed_and_fail_when_a_case_fails_or_no_device_ran(self):
        base = self.ops_variant("base")
        changed = self.ops_variant("changed", headers="int ggml_other;\n")
        result = self.run_ops("vk-fuse-small-ops", "backend-ops-pinned-cases", changed, base)
        self.assertEqual((result["passed"], result["exit"]), (False, 2), self.log_of(result))
        self.assertIn("the headers ggml/include of the tree changed: the pinned cases of test-backend-ops cannot run on this build's libraries", self.log_of(result))
        self.assertNotIn("arguments test", self.log_of(result))  # the base's program was not started
        variant = self.ops_variant("variant")
        self.start_env({"FAKE_OPS_FAILS": "1"})
        self.assertEqual(self.run_ops("vk-fuse-small-ops", "backend-ops-pinned-cases", variant, base)["exit"], 1)
        self.start_env({"FAKE_OPS_FAILS": ""})
        self.executable(os.path.join(self.scratch, "base", "bin", "test-backend-ops"), "#!/bin/sh\necho 'Backend 1/2: CPU'\necho '  Skipping'\n")  # no device matched `-b`: a pass with no case run
        silent = self.run_ops("vk-fuse-small-ops", "backend-ops-pinned-cases", variant, base)
        self.assertFalse(silent["passed"], self.log_of(silent))
        self.assertIn("stdout_matches 'Backend Vulkan0: .*OK' matches nothing", silent["why"])

    def test_the_pinned_cases_pass_on_the_base_itself(self):
        base = self.ops_variant("base")
        self.assertTrue(self.run_ops("vk-fuse-small-ops", "backend-ops-pinned-cases", base, base)["passed"])

    def test_the_dispatch_check_takes_a_fall_of_the_barrier_intervals_for_a_change_of_order_that_removes_no_node(self):
        """A change of the order in which the backend runs the nodes (0022: 0 nodes, 81 barriers fewer, the best of its round) can never lower the node count, and the check
        that counted only nodes could not accept it. The second pair of runs puts the logger in its concurrent mode, and either count that falls passes the check."""
        base = self.llama_bin("base", 2157, intervals=1900)
        for label, new, passes, line in (("only the barriers fall", self.llama_bin("order", 2157, intervals=1819), True, "decode nodes: base 2157, now 2157; barrier intervals: base 1900, now 1819"),
                                         ("only the nodes fall", self.llama_bin("fusion", 2117, intervals=1900), True, "decode nodes: base 2157, now 2117; barrier intervals: base 1900, now 1900"),
                                         ("both fall", self.llama_bin("both", 2117, intervals=1850), True, "decode nodes: base 2157, now 2117; barrier intervals: base 1900, now 1850"),
                                         ("neither falls", self.llama_bin("same", 2157, intervals=1900), False, "decode nodes: base 2157, now 2157; barrier intervals: base 1900, now 1900"),
                                         ("the barriers rise and the nodes stay", self.llama_bin("worse", 2157, intervals=1950), False,
                                          "decode nodes: base 2157, now 2157; barrier intervals: base 1900, now 1950")):
            with self.subTest(label):
                result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", base, new)
                self.assertEqual(result["passed"], passes, self.log_of(result))
                self.assertIn(line, self.log_of(result))

    def test_the_dispatch_check_reads_the_serial_logger_for_nodes_and_the_concurrent_one_for_barriers_whatever_the_callers_environment_says(self):
        base, new = self.llama_bin("base", 2157, intervals=1900), self.llama_bin("new", 2117, intervals=1800)
        self.start_env({"GGML_VK_PERF_LOGGER_CONCURRENT": "1"})  # a caller that has the concurrent mode on must not turn the node count into a barrier count
        result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", base, new)
        self.assertIn("decode nodes: base 2157, now 2117; barrier intervals: base 1900, now 1800", self.log_of(result))
        for directory in (base, new):
            with open(os.path.join(directory, "modes"), encoding="utf-8") as handle:
                self.assertEqual(handle.read().split(), ["serial", "concurrent"])

    def test_the_dispatch_check_shows_on_the_base_that_it_measures_both_counts(self):
        """`base_stdout_matches`: the base's run must print both counts, so that a check that stops at its own guard before it counts is found before the brain is loaded."""
        check = next(found for found in self.family("vk-fuse-small-ops")["checks"] if found["name"] == "decode-dispatches-fall")
        directory = self.llama_bin("base", 2157, intervals=1900)
        result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", directory, directory)
        self.assertIsNone(checks.measure_problem(checks.validate(check), result), self.log_of(result))
        silent = self.llama_bin("silent", 2157, "silent")
        result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", silent, silent)
        self.assertIn("did not measure on the base", checks.measure_problem(checks.validate(check), result))

    def test_the_dispatch_check_never_passes_with_two_silent_servers(self):
        result = self.run_check("vk-fuse-small-ops", "decode-dispatches-fall", self.llama_bin("a", 5, "silent"), self.llama_bin("b", 4, "silent"))
        self.assertFalse(result["passed"], self.log_of(result))  # 0 is not a count that fell

    FAKE_HIPCC = '#!/bin/sh\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out=$2; shift; done\n: > "$out"\n'
    FAKE_STRATA = '''#!/usr/bin/env python3
import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.stderr.write("[ktrace] 32 tokens: %s kernels/token, kernel busy 3.200 ms/token, token period 9.1 ms\\n" % open(os.path.join(here, "kernels")).read())
sys.stderr.write("[ktrace] kernel  calls/tok  us/call  ms/token\\n")
sys.stdout.write("done\\n")
'''

    def strata_bin(self, name: str, kernels: str) -> str:
        directory = os.path.join(self.scratch, name, "bin")
        self.executable(os.path.join(directory, "strata"), self.FAKE_STRATA)
        write(directory, "kernels", kernels)
        return directory

    def run_strata(self, base: str, new: str, hipcc: str | None = None) -> dict:
        rocm = os.path.join(self.scratch, "rocm")
        self.executable(os.path.join(rocm, "bin", "hipcc"), hipcc or self.FAKE_HIPCC)
        self.start_env({"ROCM_PATH": rocm})
        return self.run_check("hip-fewer-launches", "launches-fall", base, new)

    def hipcc_that(self, record: str, exit_code: int = 0) -> str:
        """A hipcc that writes the words it was given, one to a line, to `record`, makes the library (an empty file) and exits `exit_code`."""
        return '#!/bin/sh\nprintf "%%s\\n" "$@" > \'%s\'\nwhile [ $# -gt 0 ]; do [ "$1" = "-o" ] && out=$2; shift; done\n: > "$out"\nexit %d\n' % (record, exit_code)

    def test_the_launch_check_builds_ktrace_with_the_include_and_the_library_directory_of_the_rocm_it_uses(self):
        """hipcc adds `<rocm>/include` only when `ROCM_PATH` is set, and a batch started by `systemd-run --user` has none: the check names both directories itself."""
        record = os.path.join(self.scratch, "hipcc-words.txt")
        result = self.run_strata(self.strata_bin("base", "934.0"), self.strata_bin("new", "742.0"), self.hipcc_that(record))
        self.assertEqual((result["passed"], result["why"]), (True, None), self.log_of(result))
        rocm = os.path.join(self.scratch, "rocm")
        with open(record, encoding="utf-8") as handle:
            words = handle.read().splitlines()
        self.assertEqual([word for word in words if word.startswith(("-I", "-L", "-l"))], ["-I%s/include" % rocm, "-L%s/lib" % rocm, "-lroctracer64"])
        self.assertEqual(words[words.index("-o") + 1], os.path.join(self.scratch, "checks", "launches-fall.out", "libktrace.so"))
        self.assertTrue(words[-2].endswith("engines/strata/bench/ktrace/ktrace.cpp"))

    def test_the_launch_check_builds_ktrace_before_it_finds_that_the_variant_is_the_base(self):
        """On the base, where the precheck runs it, the check exits 3 at the test for one build: ktrace was built by then, so a build that fails shows there (exit 2)."""
        record = os.path.join(self.scratch, "hipcc-words.txt")
        directory = self.strata_bin("base", "934.0")
        result = self.run_strata(directory, directory, self.hipcc_that(record))
        self.assertEqual((result["passed"], result["exit"]), (False, 3), self.log_of(result))
        self.assertTrue(os.path.isfile(record), "hipcc was not run before the check said that the variant is the base")
        broken = self.run_strata(directory, directory, self.hipcc_that(record, exit_code=1))
        self.assertEqual((broken["passed"], broken["exit"]), (False, 2), self.log_of(broken))
        self.assertIn("libktrace.so did not build", self.log_of(broken))
        self.assertNotIn("the base and the variant are one build", self.log_of(broken))
        apart = self.run_strata(self.strata_bin("base2", "934.0"), self.strata_bin("new2", "742.0"), self.hipcc_that(record, exit_code=1))
        self.assertEqual((apart["passed"], apart["exit"]), (False, 2), self.log_of(apart))

    def test_the_launch_check_passes_when_the_kernels_per_token_fall(self):
        result = self.run_strata(self.strata_bin("base", "934.0"), self.strata_bin("new", "742.0"))
        self.assertEqual((result["passed"], result["why"]), (True, None), self.log_of(result))
        self.assertIn("kernels/token: base 934.0, now 742.0", self.log_of(result))
        self.assertIn("saving 20.6 %, at least 2 % is needed", self.log_of(result))

    def test_the_launch_check_wants_a_saving_of_two_percent(self):
        for label, base, new, passes in (("5 %", "934.0", "887.3", True), ("2 % exactly", "1000.0", "980.0", True), ("1.99 %", "1000.0", "980.1", False),
                                         ("1 %", "934.0", "924.6", False), ("the same", "934.0", "934.0", False), ("more", "934.0", "935.5", False)):
            with self.subTest(label):
                result = self.run_strata(self.strata_bin("base", base), self.strata_bin("new", new))
                self.assertEqual(result["passed"], passes, self.log_of(result))
                self.assertIn("kernels/token: base %s, now %s" % (base, new), self.log_of(result))

    def test_the_launch_check_counts_before_it_says_that_the_variant_is_the_base(self):
        """The check the runner tries on the base has `{bin}` and `{base_bin}` the same directory. It exited 3 at that guard two seconds in, before it counted, so that no
        precheck ever ran its measurement (c17 and c18, 107.7 minutes of a night): now it counts first, once, prints the numbers it compares and then exits 3, as a
        took-effect check must fail on the base."""
        directory = self.strata_bin("base", "934.0")
        for label, new in (("one directory", directory), ("a link to it", os.path.join(self.scratch, "link"))):
            with self.subTest(label):
                if new != directory:
                    os.symlink(directory, new)
                result = self.run_strata(directory, new)
                self.assertEqual((result["passed"], result["exit"]), (False, 3), self.log_of(result))
                self.assertIn("kernels/token: base 934.0, now 934.0", self.log_of(result))  # the count was taken, and by one engine run
                self.assertLess(self.log_of(result).index("kernels/token:"), self.log_of(result).index("the base and the variant are one build"))
                check = next(found for found in self.family("hip-fewer-launches")["checks"] if found["name"] == "launches-fall")
                self.assertIsNone(checks.measure_problem(checks.validate(check), result))

    def test_the_launch_check_on_the_base_runs_the_engine_once(self):
        record = os.path.join(self.scratch, "runs.txt")
        directory = self.strata_bin("base", "0")
        self.executable(os.path.join(directory, "strata"), "#!/bin/sh\necho run >> '%s'\necho \"[ktrace] 32 tokens: 934.0 kernels/token\" >&2\n" % record)
        result = self.run_strata(directory, directory)
        self.assertEqual(result["exit"], 3, self.log_of(result))
        with open(record, encoding="utf-8") as handle:
            self.assertEqual(handle.read().split(), ["run"])

    def test_the_launch_check_takes_the_base_count_from_the_environment_and_runs_the_engine_of_the_variant_alone(self):
        """The base's count costs an engine run (140 s) and the precheck had printed it: `base_value` names the line it is taken from, the runner gives it to each attempt in
        `OVERGEAR_BASE_VALUE`, and the script then runs the variant's engine only. Without it (the run on the base, a base whose log is gone) it measures the base as before."""
        check = next(found for found in self.family("hip-fewer-launches")["checks"] if found["name"] == "launches-fall")
        self.assertEqual(check["base_value"], r"^kernels/token: base ([0-9.]+),")
        record = os.path.join(self.scratch, "runs.txt")
        base, new = self.strata_bin("base", "934.0"), self.strata_bin("new", "742.0")
        for directory, kernels in ((base, "934.0"), (new, "742.0")):
            self.executable(os.path.join(directory, "strata"), "#!/bin/sh\necho \"$(basename $(dirname $(dirname \"$0\")))\" >> '%s'\necho \"[ktrace] 32 tokens: %s kernels/token\" >&2\n" % (record, kernels))
        with mock.patch.dict(os.environ, {"OVERGEAR_BASE_VALUE": "1000.0"}):
            result = self.run_strata(base, new)  # the caller's own variable is not the runner's: the base is measured
        self.assertIn("kernels/token: base 934.0, now 742.0", self.log_of(result))
        with open(record, encoding="utf-8") as handle:
            self.assertEqual(handle.read().split(), ["base", "new"])
        os.unlink(record)
        rocm = os.path.join(self.scratch, "rocm")
        self.write_profile(strata_profile())
        self.write_run_config()
        spec = next(found for found in families.render(self.family("hip-fewer-launches"), families.read(self.c))["checks"] if found["name"] == "launches-fall")
        variant = {"id": "v", "family": "strata-q4", "binaries": {"exe": os.path.join(new, "strata")}, "tree": {"dest": new}}
        base_variant = {"id": "b", "family": "strata-q4", "binaries": {"exe": os.path.join(base, "strata")}, "tree": {"dest": base}}
        self.start_env({"ROCM_PATH": rocm})
        given = checks.run(spec, variant, {"data_dir": self.data_dir, "gpu": 0}, os.path.join(self.scratch, "checks-given"), base_variant=base_variant, base_value="934.0")
        self.assertEqual((given["passed"], given["why"]), (True, None), self.log_of(given))
        self.assertIn("kernels/token: base 934.0, now 742.0", self.log_of(given))
        with open(record, encoding="utf-8") as handle:
            self.assertEqual(handle.read().split(), ["new"])  # the base's engine did not run

    def test_the_launch_check_says_that_the_base_side_failed_too_when_the_base_prints_no_count(self):
        """A session that is told `kernels/token: base , now` cannot tell whether its change or the check broke: the base's own run says it printed nothing (exit 4)."""
        result = self.run_strata(self.strata_bin("base", ""), self.strata_bin("new", "742.0"))
        self.assertEqual((result["passed"], result["exit"]), (False, 4), self.log_of(result))
        self.assertIn("the engine of the BASE printed no kernel count", self.log_of(result))
        self.assertIn("whatever the change is", self.log_of(result))
        check = next(found for found in self.family("hip-fewer-launches")["checks"] if found["name"] == "launches-fall")
        self.assertIn("did not measure on the base", checks.measure_problem(checks.validate(check), result))

    def test_the_launch_check_fails_when_a_count_is_not_printed(self):
        result = self.run_strata(self.strata_bin("base", "934.0"), self.strata_bin("new", ""))
        self.assertFalse(result["passed"], self.log_of(result))
        self.assertIn("base 934.0, now \n", self.log_of(result))
        self.assertIn("no count", self.log_of(result))

    def test_the_launch_check_gives_the_engine_the_profiles_arguments_and_the_reproducible_mode(self):
        record = os.path.join(self.scratch, "argv.txt")
        script = ("#!/bin/sh\n{ echo \"BIN $0\"; printf '%%s\\n' \"$@\"; echo \"ENV $STRATA_IQ_MT_MIN $STRATA_PREFILL_CPU_SHARE $STRATA_PLE_ANON_RAM\"; } >> '%s'\n"
                  "echo \"[ktrace] 32 tokens: %s kernels/token\" >&2\n")
        base, new = (self.strata_bin(name, "0") for name in ("base", "new"))
        self.executable(os.path.join(base, "strata"), script % (record, "900.0"))
        self.executable(os.path.join(new, "strata"), script % (record, "800.0"))
        result = self.run_strata(base, new)
        self.assertTrue(result["passed"], self.log_of(result))
        with open(record, encoding="utf-8") as handle:
            runs = handle.read().split("BIN ")[1:]
        self.assertEqual([run.splitlines()[0] for run in runs], [os.path.join(base, "strata"), os.path.join(new, "strata")])  # the base, then the variant's binary
        for run in runs:
            lines = run.splitlines()
            self.assertIn("--pack", lines)
            self.assertIn("a b", lines)  # an argument with a space stays one argument
            self.assertEqual(lines[lines.index("--tokens") + 1].count(","), 23)  # 24 prompt tokens
            self.assertEqual(lines[lines.index("--max-new") + 1], "128")
            self.assertEqual(lines[-1], "ENV 1 0 1")  # STRATA_IQ_MT_MIN, STRATA_PREFILL_CPU_SHARE (the mode's) and the profile's STRATA_PLE_ANON_RAM
            # the mode's flags are the last of their kind, as the engine takes the last: --adapt-swaps 96 of the profile, then 0
            at = len(lines) - 1 - lines[::-1].index("--adapt-swaps")
            self.assertEqual(lines[at + 1], "0")
            self.assertLess(lines.index("--adapt-swaps"), at)
            self.assertEqual(lines[lines.index("--prompt-cache") + 1], "0")
            self.assertEqual(lines[lines.index("--pcie-frac") + 1], "0")


class CommandTest(FamiliesBase):
    def test_the_command_is_registered(self):
        cli.build_parser()
        self.assertIn("families", cli.COMMANDS)
        self.assertIn("families", cli.MODULES)

    def test_the_command_lists_each_family_with_its_figure_and_its_threshold(self):
        self.write_profile(llama_profile())
        status, out, err = self.run_command(SLUG)
        self.assertEqual((status, err), (0, ""))
        self.assertIn("profile of base (llama-vulkan) in t1", out)
        self.assertRegex(out, r"vk-fuse-small-ops +41\.5 % of 25\.0 %: applies")
        self.assertRegex(out, r"vk-moe-matmul +13\.2 % of 30\.0 %: below its threshold")
        self.assertIn(self.family("vk-fuse-small-ops")["what"], out)
        self.nothing_was_made()  # listing makes nothing

    def test_the_listing_says_why_a_figure_is_not_known(self):
        doc = llama_profile()
        doc["llama"]["decode"] = None
        self.write_profile(doc)
        _, out, _ = self.run_command(SLUG)
        self.assertRegex(out, r"vk-fuse-small-ops +not measured: ")

    def test_make_prints_the_jobs_and_the_batch(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        status, out, err = self.run_command(SLUG, "--make")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("batch b1", out)
        self.assertIn("c1", out)
        self.assertIn("scripts/overgear batch run b1", out)
        self.assertEqual(sorted(os.listdir(os.path.join(paths.lab_root(), "code"))), ["c1", "c2"])

    def test_only_and_the_budget(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        status, out, _ = self.run_command(SLUG, "--make", "--only", "vk-moe-matmul", "--budget-minutes", "90")
        self.assertEqual(status, 0)
        found = batch.Batch.open("b1").read()
        self.assertEqual((found["codes"], found["budget_minutes"]), (["c1"], 90))

    def test_driver_is_passed_to_the_jobs_and_needs_make(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        status, out, err = self.run_command(SLUG, "--make", "--driver", "local")
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(([code.load(job_id)["drivers"] for job_id in ("c1", "c2")], batch.Batch.open("b1").read()["claude_cap"]), ([["local"]] * 2, 0))
        status, out, err = self.run_command(SLUG, "--driver", "local")
        self.assertEqual((status, out), (1, ""))
        self.assertRegex(err, r"^overgear: --only, --budget-minutes and --driver are for --make")
        status, _, err = self.run_command(SLUG, "--make", "--driver", "gpt")
        self.assertEqual(status, 2)

    def test_a_refusal_is_one_line_and_exit_1(self):
        self.write_profile(llama_profile())
        status, out, err = self.run_command(SLUG, "--make", "--only", "vk-moe-matmul")
        self.assertEqual((status, out), (1, ""))
        self.assertRegex(err, r"^overgear: vk-moe-matmul acts from 30\.0 % and the profile has 13\.2 %")
        status, _, err = self.run_command("nowhere")
        self.assertEqual(status, 1)
        self.assertRegex(err, r"^overgear: .*nowhere")

    def test_only_and_the_budget_need_make(self):
        self.write_profile(llama_profile())
        for extra in (["--only", "vk-moe-matmul"], ["--budget-minutes", "90"]):
            with self.subTest(extra=extra):
                status, out, err = self.run_command(SLUG, *extra)
                self.assertEqual((status, out), (1, ""))
                self.assertRegex(err, r"^overgear: --only, --budget-minutes and --driver are for --make")

    def test_a_budget_of_zero_is_refused_not_replaced_by_the_default(self):
        self.write_profile(llama_profile())
        status, out, err = self.run_command(SLUG, "--make", "--budget-minutes", "0")
        self.assertEqual((status, out), (1, ""))
        self.assertRegex(err, r"whole number of minutes")
        self.nothing_was_made()

    def test_only_with_no_name_is_refused(self):
        self.write_profile(llama_profile())
        status, _, err = self.run_command(SLUG, "--make", "--only", "")
        self.assertEqual(status, 1)
        self.assertRegex(err, r"--only names no family")


REASON = "older (2026-12-10) measured it on this build: no difference on u2 and u5"
OTHER_REASON = "oldest (2026-12-01) measured it on this build: slower on u5"


def family_of(name: str) -> str:
    """The id of the family that a variant name `family-<id>` stands for, as the cookbook reads it: with a trailing `-c<number>` or `-<number>` removed."""
    return re.sub(r"-c?[0-9]+$", "", name[len("family-"):])


class RecipeTest(FamiliesBase):
    """What the recipe of the campaign's intake and engine says of a family: the listing marks it, `--make` leaves it out unless it is named, `--no-recipe` ignores it.
    The cookbook is mocked (`FamiliesBase.start_cookbook`): its own tests read the recipes."""

    def both_apply(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))

    def test_a_family_that_won_on_the_same_traits_is_made_first(self):
        self.both_apply()
        why = "family-vk-moe-matmul-c4 was faster in cousin (2026-12-19)"
        self.won = {"vk-moe-matmul": why}

        def ids(text: str) -> list:
            return re.findall(r"(?m)^  ((?:vk|mtp)-[a-z-]+) ", text)

        out = families.listing(self.c)
        self.assertEqual(ids(out), ["vk-moe-matmul", "vk-fuse-small-ops", "vk-matvec", "vk-attention", "mtp-draft-list"])
        lines = out.splitlines()
        self.assertEqual(lines[1:4], ["  vk-moe-matmul        35.0 % of 30.0 %: applies", "    " + self.family("vk-moe-matmul")["what"], "    the recipe puts it first: " + why])
        with open(os.path.join(self.c.dir, "intake.json"), encoding="utf-8") as handle:
            self.families_that_won.assert_called_once_with(json.load(handle), "llama-vulkan", trees.REPO_ROOT, TRAITS)
        self.assertEqual((self.traits_of.call_args.args[0].dir, self.traits_of.call_args.args[1]), (self.c.dir, self.data_dir))
        self.make()
        self.assertEqual([code.load(name)["label"] for name in batch.Batch.open("b1").read()["codes"]], ["family-vk-moe-matmul", "family-vk-fuse-small-ops"])
        self.assertIn("  vk-moe-matmul put first by the recipe: " + why, self.notes)
        self.notes.clear()
        self.make(["vk-fuse-small-ops", "vk-moe-matmul"])  # those that are named are made in the order they are named
        self.assertEqual([code.load(name)["label"] for name in batch.Batch.open("b2").read()["codes"]], ["family-vk-fuse-small-ops", "family-vk-moe-matmul"])
        self.assertFalse(any("recipe" in note for note in self.notes))
        self.families_that_won.reset_mock()
        self.assertEqual(ids(families.listing(self.c, use_recipe=False)), ["vk-fuse-small-ops", "vk-moe-matmul", "vk-matvec", "vk-attention", "mtp-draft-list"])  # --no-recipe: the table's order
        self.make(use_recipe=False)
        self.assertEqual([code.load(name)["label"] for name in batch.Batch.open("b3").read()["codes"]], ["family-vk-fuse-small-ops", "family-vk-moe-matmul"])
        self.families_that_won.assert_not_called()

    def test_a_family_that_won_and_that_the_recipe_skips_is_left_out(self):
        self.both_apply()
        self.won = {"vk-moe-matmul": "family-vk-moe-matmul-c4 was faster in cousin (2026-12-19)"}
        self.recipe({"vk-moe-matmul": REASON})
        self.make()
        self.assertEqual([code.load(name)["label"] for name in batch.Batch.open("b1").read()["codes"]], ["family-vk-fuse-small-ops"])

    def test_without_a_recipe_the_listing_and_the_make_are_as_they_were(self):
        self.both_apply()  # the cookbook has no entry
        out = families.listing(self.c)
        self.assertNotIn("recipe", out)
        self.assertEqual(families.listing(self.c, use_recipe=False), out)
        self.assertEqual(self.make(), "b1")
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1", "c2"])
        self.assertFalse(any("recipe" in note for note in self.notes))
        self.build_of.assert_not_called()  # nothing to judge, so no build is read, no subject made and no advice asked
        self.subject_of.assert_not_called()
        self.advise.assert_not_called()

    def test_the_recipe_is_the_one_of_the_intake_and_the_engine_of_the_profile(self):
        self.write_profile(strata_profile())
        self.recipe({"hip-fewer-launches": REASON})
        families.listing(self.c)
        with open(os.path.join(self.c.dir, "intake.json"), encoding="utf-8") as handle:
            intake = json.load(handle)
        self.key_of.assert_called_once_with(intake, "strata-q4")  # the engine of the profile
        self.read_recipe.assert_called_once_with(KEY, trees.REPO_ROOT)
        self.build_of.assert_called_once_with("strata-q4")
        self.subject_of.assert_called_once_with(intake, "strata-q4", BUILD, None, TRAITS)  # no base: a night asks for families, and no value is read
        self.now.assert_called_once_with(mock.ANY, intake, "strata-q4")
        self.advise.assert_called_once_with([ENTRY], dataclasses.replace(SUBJECT, now={"copy_queue": "universal"}), None, None, None, None)

    def test_the_listing_marks_a_family_the_recipe_skips_with_its_reason_and_prints_the_hints_under_the_table(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON}, ["other (2026-11-02) was faster with it on an older build", "third (2026-11-03) was faster at another size"])
        out = families.listing(self.c)
        lines = out.splitlines()
        self.assertRegex(out, r"(?m)^  vk-moe-matmul +35\.0 % of 30\.0 %: applies, skipped by the recipe$")
        self.assertRegex(out, r"(?m)^  vk-fuse-small-ops +41\.5 % of 25\.0 %: applies$")  # the other is as it was
        at = next(number for number, line in enumerate(lines) if line.lstrip().startswith("vk-moe-matmul"))
        self.assertEqual(lines[at + 1], "    " + self.family("vk-moe-matmul")["what"])
        self.assertEqual(lines[at + 2], "    the recipe skips it: " + REASON)
        self.assertNotIn("the recipe skips it", "\n".join(lines[:at]))
        self.assertEqual(lines[-2:], ["  recipe: other (2026-11-02) was faster with it on an older build", "  recipe: third (2026-11-03) was faster at another size"])
        self.nothing_was_made()

    def test_a_family_below_its_threshold_that_the_recipe_skips_says_so_too(self):
        self.write_profile(llama_profile())  # MUL_MAT_ID is 13.2 % of 30 %
        self.recipe({"vk-moe-matmul": REASON})
        out = families.listing(self.c)
        self.assertRegex(out, r"(?m)^  vk-moe-matmul +13\.2 % of 30\.0 %: below its threshold$")
        self.assertIn("    the recipe skips it: " + REASON + "\n", out)

    def test_hints_are_printed_when_the_recipe_skips_nothing(self):
        self.both_apply()
        self.recipe(hints=["stale (2026-11-02) was faster on another card"])
        out = families.listing(self.c)
        self.assertNotIn("skipped by the recipe", out)
        self.assertNotIn("the recipe skips it", out)
        self.assertEqual(out.splitlines()[-1], "  recipe: stale (2026-11-02) was faster on another card")

    def test_no_recipe_leaves_the_listing_as_if_there_were_none(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON}, ["a hint"])
        plain = families.listing(self.c, use_recipe=False)
        self.assertNotIn("recipe", plain)
        self.assertNotEqual(families.listing(self.c), plain)
        self.key_of.reset_mock()
        status, out, err = self.run_command(SLUG, "--no-recipe")
        self.assertEqual((status, out, err), (0, plain, ""))
        self.key_of.assert_not_called()  # the recipe is not even read

    def test_a_campaign_with_no_intake_has_no_recipe(self):
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35), intake=False)
        self.recipe({"vk-moe-matmul": REASON}, ["a hint"])
        out = families.listing(self.c)
        self.assertNotIn("recipe", out)
        self.key_of.assert_not_called()
        status, out, err = self.run_command(SLUG)
        self.assertEqual((status, err), (0, ""))
        self.assertNotIn("recipe", out)

    def test_an_intake_that_names_no_recipe_has_none_and_refuses_nothing(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON})
        self.key_of.side_effect = cookbook.CookbookError("intake.json has no row with a config for llama-vulkan")
        status, out, err = self.run_command(SLUG, "--make")
        self.assertEqual((status, err), (0, ""))
        self.assertNotIn("left out by the recipe", out)
        self.read_recipe.assert_not_called()

    def test_an_intake_the_advice_cannot_read_refuses_with_the_message(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON})
        self.subject_of.side_effect = ValueError("intake.json has no hardware_key")  # the advice functions raise plain ValueErrors
        status, out, err = self.run_command(SLUG, "--make")
        self.assertEqual((status, out, err), (1, "", "overgear: intake.json has no hardware_key\n"))
        self.nothing_was_made()

    def test_make_says_the_hints_of_the_recipe_and_a_family_that_made_no_difference_is_one(self):
        self.both_apply()
        self.recipe({}, ["family-vk-moe-matmul-c4 made no difference in night (2026-12-17): the effect was too small for one series to see (a series judges a change of 3 % or "
                         "more), so the family is not left out."])
        status, out, err = self.run_command(SLUG, "--make")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("  recipe: family-vk-moe-matmul-c4 made no difference in night (2026-12-17): the effect was too small for one series to see", out)
        self.assertNotIn("left out by the recipe", out)
        status, out, err = self.run_command(SLUG, "--make", "--no-recipe")
        self.assertNotIn("recipe:", out)

    def test_a_recipe_that_is_broken_refuses_the_listing_and_the_make_with_its_message(self):
        self.both_apply()
        self.read_recipe.side_effect = cookbook.CookbookError("overgear/recipes/qwen4exp--strata-q4--ram.json is not a recipe: its schema is 7, not 2")
        for argv in ([SLUG], [SLUG, "--make"], [SLUG, "--make", "--only", "vk-moe-matmul"]):
            with self.subTest(argv=argv):
                status, out, err = self.run_command(*argv)
                self.assertEqual((status, out), (1, ""))
                self.assertRegex(err, r"^overgear: overgear/recipes/qwen4exp--strata-q4--ram\.json is not a recipe: its schema is 7, not 2\n$")
        self.nothing_was_made()
        status, out, err = self.run_command(SLUG, "--make", "--no-recipe")  # it is not read when it is not wanted
        self.assertEqual((status, err), (0, ""))

    def test_make_leaves_out_a_skipped_family_and_says_which_and_why(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON})
        self.assertEqual(self.make(), "b1")
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1"])
        self.assertEqual(code.load("c1")["label"], "family-vk-fuse-small-ops")
        self.assertEqual(os.listdir(os.path.join(paths.lab_root(), "code")), ["c1"])
        self.assertIn("  vk-moe-matmul left out by the recipe: " + REASON, self.notes)
        self.assertTrue(any(note.startswith("making 1 patch jobs of the profile of t1") for note in self.notes))
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as handle:
            diary = handle.read()
        self.assertIn("batch b1: vk-fuse-small-ops -> job c1; left out by the recipe: vk-moe-matmul", diary)

    def test_make_says_nothing_of_a_recipe_that_skips_no_family_it_would_make(self):
        self.both_apply()
        self.recipe({}, ["a hint"])
        self.assertEqual(self.make(), "b1")
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1", "c2"])
        self.assertEqual([note for note in self.notes if "recipe" in note], ["  recipe: a hint"])  # a hint is said, and no family is left out
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as handle:
            self.assertNotIn("recipe", handle.read())

    def test_a_skipped_family_below_its_threshold_is_left_out_for_its_threshold(self):
        self.write_profile(llama_profile())  # vk-moe-matmul is 13.2 % of 30 %
        self.recipe({"vk-moe-matmul": REASON})
        self.assertEqual(self.make(), "b1")
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1"])
        self.assertTrue(any("vk-moe-matmul left out: 13.2 % of 30.0 %, below its threshold" in note for note in self.notes))
        self.assertFalse(any("recipe" in note for note in self.notes))  # the recipe did not take it out: the figure did

    def test_a_family_that_is_named_is_made_though_the_recipe_skips_it(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON, "vk-fuse-small-ops": OTHER_REASON})
        self.assertEqual(self.make(["vk-moe-matmul"]), "b1")
        self.assertEqual([code.load("c1")["label"]], ["family-vk-moe-matmul"])
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1"])
        self.assertIn("  vk-moe-matmul is named, so it is made, though the recipe skips it: " + REASON, self.notes)
        self.assertFalse(any("vk-fuse-small-ops" in note and "recipe" in note for note in self.notes))  # the family that was not named is not mentioned
        self.assertEqual(self.make(["vk-fuse-small-ops", "vk-moe-matmul"]), "b2")  # every one named is made
        self.assertEqual(batch.Batch.open("b2").read()["codes"], ["c2", "c3"])

    def test_a_named_family_that_is_refused_for_another_reason_is_refused_without_a_word_of_the_recipe(self):
        self.write_profile(llama_profile())  # vk-moe-matmul is 13.2 % of 30 %
        self.recipe({"vk-moe-matmul": REASON})
        with self.assertRaisesRegex(families.FamilyError, r"vk-moe-matmul acts from 30\.0 % and the profile has 13\.2 %"):
            self.make(["vk-moe-matmul"])
        self.assertFalse(any("recipe" in note for note in self.notes))
        self.nothing_was_made()

    def test_no_recipe_makes_every_family_that_applies(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON, "vk-fuse-small-ops": OTHER_REASON})
        self.assertEqual(self.make(use_recipe=False), "b1")
        self.assertEqual(batch.Batch.open("b1").read()["codes"], ["c1", "c2"])
        self.assertFalse(any("recipe" in note for note in self.notes))
        self.key_of.assert_not_called()

    def test_when_every_family_that_applies_is_skipped_the_make_is_refused_with_the_reasons(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON, "vk-fuse-small-ops": OTHER_REASON})
        before = list(self.notes)
        with self.assertRaises(families.FamilyError) as raised:
            self.make()
        message = str(raised.exception)
        self.assertIn("t1 (llama-vulkan)", message)
        self.assertIn("vk-fuse-small-ops: " + OTHER_REASON, message)
        self.assertIn("vk-moe-matmul: " + REASON, message)
        self.assertIn("--no-recipe", message)
        self.assertIn("--only", message)
        self.assertLess(message.index("vk-fuse-small-ops"), message.index("vk-moe-matmul"))  # the table's order
        self.nothing_was_made()  # no job, no batch
        self.assertEqual(self.notes, before)  # and the reasons are in the refusal, not in notes before it

    def test_the_refusal_of_a_skipped_night_is_one_line_and_exit_1_and_no_recipe_makes_it(self):
        self.write_profile(strata_profile())
        self.write_run_config()
        self.recipe({"hip-fewer-launches": REASON})
        status, out, err = self.run_command(SLUG, "--make")
        self.assertEqual((status, out), (1, ""))
        self.assertRegex(err, r"^overgear: [^\n]*hip-fewer-launches: older \(2026-12-10\) measured it[^\n]*--no-recipe[^\n]*\n$")
        self.nothing_was_made()
        status, out, err = self.run_command(SLUG, "--make", "--no-recipe")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("batch b1", out)
        self.assertEqual(code.load("c1")["label"], "family-hip-fewer-launches")

    def test_the_command_makes_what_the_recipe_leaves_and_a_named_family_is_made(self):
        self.both_apply()
        self.recipe({"vk-moe-matmul": REASON})
        status, out, err = self.run_command(SLUG, "--make")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("  vk-moe-matmul left out by the recipe: " + REASON, out)
        self.assertIn("batch b1: 1 patch jobs", out)
        status, out, err = self.run_command(SLUG, "--make", "--only", "vk-moe-matmul")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("vk-moe-matmul is named, so it is made, though the recipe skips it", out)
        self.assertEqual(code.load("c2")["label"], "family-vk-moe-matmul")

    def test_the_names_of_a_made_family_lead_back_to_its_id_by_the_rule_of_the_cookbook(self):
        """The recipe skips a family by the variant name that its job was measured under. A job is labelled `family-<id>` and its series is `family-<id>-<job>` (its
        arms' variant is the job's own id, `c19`, which leads nowhere): with a trailing `-c<number>` or `-<number>` removed, both are the id."""
        self.write_profile(llama_profile(MUL_MAT_ID_VEC=0.35))
        self.make()
        found = batch.Batch.open("b1").read()
        self.assertEqual(len(found["speed"]), 2)
        for entry in found["speed"]:
            label = code.load(entry["code"])["label"]
            self.assertEqual(family_of(label), label[len("family-"):])
            self.assertRegex(entry["sid"], r"^family-[a-z0-9-]+-c[0-9]+$")
            self.assertEqual(family_of(entry["sid"]), family_of(label))
            self.assertIn(family_of(entry["sid"]), [found_family["id"] for found_family in families.load("llama-vulkan")])
        self.assertEqual([family_of(entry["sid"]) for entry in found["speed"]], ["vk-fuse-small-ops", "vk-moe-matmul"])
        for found_family in families.load():  # no id of a table ends in a number, which the rule would take for a job's
            self.assertEqual(family_of("family-" + found_family["id"]), found_family["id"])

    def test_no_recipe_is_accepted_with_and_without_make(self):
        self.both_apply()
        parser = cli.build_parser()
        self.assertTrue(parser.parse_args(["families", SLUG, "--no-recipe"]).no_recipe)
        self.assertFalse(parser.parse_args(["families", SLUG]).no_recipe)
        status, out, err = self.run_command(SLUG, "--make", "--no-recipe", "--only", "vk-moe-matmul")
        self.assertEqual((status, err), (0, ""))
        self.assertEqual(code.load("c1")["label"], "family-vk-moe-matmul")


if __name__ == "__main__":
    unittest.main()

"""Tests of the `adopt` phase.

Nothing leaves the machine and no model runs: the launcher is the fake of test_launcher.py on loopback (it answers `/api/gpu/*`, `/api/calibrate`, `/api/calibrate/job`, `/api/engine/start` and `/api/media/jobs`;
`LauncherTest` has the launcher's own code, with a fake engine), the repository
is a temporary git repository with the record file `docs/amd-rdna3.md`, the registry holds a Qwen4-35B-A3B test model, and the campaign (its intake, its quality report, its
confirm series and its numerics report) is made by hand in the keys the commands write. The author of the repository's own commits is not overgear's, so a commit of
overgear's is told from them. The cookbook is the other module's own work and is mocked here: `entry_of` and `put` are the two calls that adopt makes of it, and a fake `put` writes
the recipe file as the real one is told to (it returns the path, the text before and None for a file that was not there). Unless a test says otherwise the cookbook has nothing to
learn, so that every other test is the adoption as it was before it.
"""

from __future__ import annotations

import contextlib
import copy
import fcntl
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from dataclasses import asdict
from unittest import mock

from firemine import benchdb, cli as firemine_cli, config as firemine_config, hardware, httpd, mediajobs, registry as firemine_registry, supervisor
from overgear import adopt, arms, brain, campaign, cli, cookbook, drafters, fsio, gate, launcher, ncnumerics, paths, powerlog, series, seriesresult, stats, trees, workloads
from overgear.campaign import Campaign, CampaignError

from firemine.registry import Registry
from firemine.supervisor import CARD_STUCK
from tests.launcher import fixtures, helpers
from tests.launcher.test_media import wan_set

from .test_arms import ArmsBase, TIMING_ENGINE
from .test_cookbook import entry as recipe_entry
from .test_launcher import FakeLauncher

DOCS = """# Measurements

Intro.

## A record

Text of an old record.

## What would make the models faster here

Not measured unless said.
"""
README = """# MTP draft vocabularies

| File | Models | Made |
|---|---|---|
| `gpt2-qwen35-248320.txt` | Qwen3.6-35B-A3B | 2026-10-29, 65536 ids |
"""
VOCAB = "firemine/mtp_vocab/gpt2-qwen4-1000.txt"
README_PATH = "firemine/mtp_vocab/README.md"
ANCHOR = "## What would make the models faster here"
KEY = {"arch": "qwen4", "engine": "llama-vulkan", "memory": "vram"}
ENTRY = {"campaign": "m1", "measured": "2026-12-15"}
RECIPE = "overgear/recipes/qwen4--llama-vulkan--vram.json"
OLD_RECIPE = json.dumps({"schema": cookbook.SCHEMA, "key": KEY, "entries": [recipe_entry("the-one-that-was-there")]}, indent=2) + "\n"  # a recipe as `cookbook.put` writes it
NEW_RECIPE = json.dumps({"schema": cookbook.SCHEMA, "key": KEY, "entries": [recipe_entry("the-one-that-was-there"), recipe_entry("m1")]}, indent=2) + "\n"
NOTHING = "the campaign has neither a screen nor a patch series: nothing to learn"
OLD_RUNS = {"base1": [100.0, 101.0, 99.0], "base2": [100.5, 100.0, 99.5]}
NEW_RUNS = {"best1": [130.0, 131.0, 129.0], "best2": [130.5, 130.0, 129.5]}
SLOW_OLD = {"base1": [60.0, 61.0, 59.0], "base2": [60.5, 60.0, 59.5]}
SLOW_NEW = {"best1": [66.0, 67.0, 65.0], "best2": [66.5, 66.0, 65.5]}


PLAN_START, LOAD_CONFIG = adopt._plan_start, firemine_config.load  # the real ones, which `AdoptBase` puts a fake in the place of
# The start that the fake planner (`adopt._plan_start`) says the launcher would build now, and so the launch that every arm of a fixture series ran unless a test says otherwise. A real
# planner is tested on a fake machine in `PlannerTest`.
START = {"options": {"max_context": 4096, "drafter": "mtp"},
         "argv": ["/engines/llama-server", "--model", "/models/m.gguf", "--host", "127.0.0.1", "--port", "<port>", "-c", "4096", "--device", "Vulkan0"],
         "env_set": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "binary_sha256": "a" * 64, "server_sha256": None, "run_configs": {}}
MACHINE = {"boot_id": "x", "kernel": "7.2.9-2-cachyos", "gpu_power_profile": "COMPUTE", "gpu_dpm_level": "manual", "gpu_power_cap_w": 305.0, "gpu_link": "16.0 GT/s PCIe x16",
           "cpu_governor": "performance", "cpu_epp": "performance", "sched_ext": None, "thp": "always"}


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


def put_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fsio.write_json(path, data)


def cell(old: dict, new: dict) -> dict:
    """The cell of RESULT.json for the runs of the old arms and of the new arms, as `seriesresult._cell` makes it."""
    return {**stats.verdict(list(old.values()), list(new.values())), "target": None, "reached": None,
            "old": {name: stats.describe(runs) for name, runs in old.items()}, "new": {name: stats.describe(runs) for name, runs in new.items()}}


class AdoptBase(unittest.TestCase):
    """A temporary XDG_CACHE_HOME (the campaign root, the lab and the GPU lock), a models directory with a Qwen4-35B-A3B test model registered, a git repository that holds
    `docs/amd-rdna3.md`, the vocabulary README and two other files, and a fake launcher on loopback."""

    # a start that the model had before the adoption, and the one that `arm_file` is adopted as
    OLD = {"engine": "llama-hip", "options": {"max_context": 2048}, "config_patch": {"llama": {"llama-hip": {"kv_type": "q8_0"}}}}
    NEW = {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        for patch in (mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp, "xdg")}), mock.patch.object(adopt, "_today", return_value="2026-12-15"),
                      mock.patch.object(firemine_config, "load", side_effect=lambda *args, **kwargs: self.config)):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("OVERGEAR_JOB", None)
        for name, side_effect in (("entry_of", cookbook.CookbookError(NOTHING)), ("put", AssertionError("the cookbook was asked to write a recipe"))):
            patch = mock.patch.object(cookbook, name, side_effect=side_effect)
            setattr(self, name, patch.start())
            self.addCleanup(patch.stop)
        self.models = os.path.join(self.tmp, "models")
        self.beside = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        self.data_dir = os.path.join(self.tmp, "data")
        self.repo = os.path.join(self.tmp, "repo")
        for directory in (self.beside, self.data_dir, os.path.join(self.repo, "docs"), os.path.join(self.repo, "firemine", "mtp_vocab")):
            os.makedirs(directory)
        self.config = {"data_dir": self.data_dir, "models_dir": self.models, "host": "127.0.0.1", "port": 1, "api_key": None}
        self.start = copy.deepcopy(START)  # the launch of the start as the launcher would build it now
        self.planned = []  # the (spec, root, the calls the launcher had had) of every plan
        patch = mock.patch.object(adopt, "_plan_start", side_effect=self.plan_start)
        patch.start()
        self.addCleanup(patch.stop)
        self.git("init", "-q")
        self.docs = write(os.path.join(self.repo, "docs", "amd-rdna3.md"), DOCS)
        write(os.path.join(self.repo, README_PATH), README)
        write(os.path.join(self.repo, "notes.txt"), "notes\n")
        write(os.path.join(self.repo, "other.txt"), "other\n")
        self.git("add", ".")
        self.git("commit", "-q", "-m", "initial")
        self.target_path = fixtures.qwen4_gguf(self.beside)
        registry = firemine_registry.Registry(self.data_dir)
        self.descriptor = registry.describe(self.target_path)
        registry.add(self.descriptor)
        self.name = drafters.model_name(self.descriptor["name"], self.descriptor["path"])  # what the record calls the model: the header's name has a word that the file's name has not
        self.recipe = os.path.join(self.repo, RECIPE)
        self.seen = []  # when the cookbook was asked to write: (POSTs of the calibration so far, the text of the record file, the recipe file's text)
        self.fake = None
        self.posts = []  # the (body, whether the GPU lock was held, the start the registry had) of every POST /api/calibrate
        self.starts = []  # the (body, the start the registry had, the status of the phase) of every POST /api/engine/start
        self.locked = []  # whether the GPU lock was held, at each of those and at each POST /api/gpu/reserve
        self.start_refusal = None  # (status, payload) that the launcher answers to the start of the engine, in place of a model that is ready
        self.served = None  # the `model_id` that GET /api/status says is ready, once the launcher was asked to start it
        self.loading = 0  # for how many reads of GET /api/status that model is still starting
        self.holds = []  # the body of every POST /api/gpu/reserve
        self.held = None  # the id of the reservation that stands
        self.released = []  # at the end of each reservation: (the start the registry had, the status of the phase, whether PREVIOUS.json was there)
        self.waits = None  # the model that a `/v1` request names which waits at the launcher: it gets in when nothing holds the card (`App.switch_model`)
        self.loaded = None  # the start that the registry had when that request got in, which the launcher loaded the model with
        self.calibrating = 0  # for how many reads of GET /api/status a calibration that is nobody's by now still runs
        self.job = {"id": "c1", "model_id": self.descriptor["id"], "state": "done", "then_start": False, "started_at": 1.0, "finished_at": 2.0,
                    "engines": [{"engine": "llama-vulkan", "state": "measured", "decode_tok_s": 130.0, "error": None}], "choice": "llama-vulkan", "error": None}
        self.engine = "llama-vulkan"  # the engine that the calibration measures and writes the bench record of
        self.quick = {}  # fields of the `launch` of the bench record the calibration writes (None: it writes none)
        self.refusal = None  # (status, payload) that the launcher answers to the POST, in place of the job
        self.on_calibrate = lambda: None  # called when the POST arrives: the user works in the repository while the launcher calibrates
        self.engine_states = None  # the `engine.state` that GET /api/status answers, one for each read (the last one stays); None: the launcher has no such route
        self.serve()

    # git
    def git(self, *args: str, author: str = "owner") -> str:
        env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
        env.update(GIT_AUTHOR_NAME=author, GIT_AUTHOR_EMAIL=author + "@example.org", GIT_COMMITTER_NAME=author, GIT_COMMITTER_EMAIL=author + "@example.org", LC_ALL="C")
        done = subprocess.run(["git", "-c", "commit.gpgsign=false", "-C", self.repo, *args], capture_output=True, text=True, env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def commits(self) -> int:
        return int(self.git("rev-list", "--count", "HEAD"))

    def status(self) -> list:
        return sorted(self.git("status", "--porcelain").splitlines())

    # the launcher
    def serve(self, api_key: str | None = None) -> FakeLauncher:
        def reply(path, n, body):
            if path == "/api/gpu/reserve":
                self.holds.append(body)
                self.locked.append(self.lock_is_held())
                self.held = "r%d" % len(self.holds)
                return 200, {"id": self.held, "expires": 0.0}
            if path in ("/api/gpu/renew", "/api/gpu/release") and body["id"] != self.held:
                return 404, {"error": {"code": "unknown_reservation", "message": "no GPU reservation '%s': released or expired" % body["id"]}}
            if path == "/api/gpu/renew":
                return 200, {"id": self.held, "expires": 0.0}
            if path == "/api/gpu/release":
                self.held = None
                self.released.append((self.start_of_model(), self.phase(), os.path.exists(os.path.join(paths.campaign_root(), "m1", "adopt", "PREVIOUS.json"))))
                self.let_in()
                return 204, None
            if path == "/api/calibrate" and body.get("reservation") != self.held:
                return 409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: adopt of m1"}}
            if path == "/api/calibrate":
                entry = firemine_registry.Registry(self.data_dir).get(self.descriptor["id"])
                self.posts.append((body, self.lock_is_held(), (entry["options"] or {}).get("start")))
                self.job = {**self.job, "start": body["start"]}  # the job says which start it measures
                self.on_calibrate()
                step = next((step for step in (self.job or {}).get("engines") or [] if step["engine"] == self.engine and step.get("decode_tok_s") is not None), None)
                if self.quick is not None and step is not None:
                    benchdb.BenchDB(self.data_dir).add(self.quick_record(step["decode_tok_s"]))
                return self.refusal or (202, {"job": {**self.job, "state": "running", "engines": [], "choice": None}})
            if path == "/api/calibrate/job":
                self.let_in()  # the job has ended, with its engine stopped
                return 200, {"job": self.job}
            if path == "/api/media/jobs":
                return 200, {"job": None, "queue": [], "paused": None, "failed": []}
            if path == "/api/engine/start" and body.get("reservation") != self.held:  # as `App.check_reservation`: no id is no holder, and an id that stands for nothing is no start
                return (409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: adopt of m1"}}) if self.held else \
                    (404, {"error": {"code": "unknown_reservation", "message": "no GPU reservation '%s': released or expired" % body["reservation"]}})
            if path == "/api/engine/start" and self.served:
                return 409, {"error": {"code": "engine_busy", "message": "an engine is running; stop it first"}}
            if path == "/api/engine/start":
                self.starts.append((body, self.start_of_model(), self.phase()))
                self.locked.append(self.lock_is_held())
                self.served = None if self.start_refusal else body["model_id"]
                return self.start_refusal or (202, {})
            if path == "/api/status" and self.calibrating:
                self.calibrating -= 1
                return 200, {"engine": {"state": "ready", "model_id": self.descriptor["id"]}, "calibration": {"state": "running"}, "gpu_reservation": None}
            if path == "/api/status" and self.served:
                self.loading -= 1
                return 200, {"engine": {"state": "ready" if self.loading < 0 else "starting", "model_id": self.served, "engine": self.engine}, "gpu_reservation": None}
            if path == "/api/status" and self.engine_states is not None:
                state = self.engine_states.pop(0) if len(self.engine_states) > 1 else self.engine_states[0]
                return 200, {"engine": {"state": state, "model_id": "brain-q8", "engine": "strata-q4"}, "gpu_reservation": None}
            return 404, {"error": {"code": "no_route", "message": path}}

        self.fake = FakeLauncher(reply, with_body=True)
        self.addCleanup(self.fake.close)
        self.config["port"] = int(self.fake.url.rsplit(":", 1)[1])
        self.config["api_key"] = api_key
        for name in ("CALIBRATE_POLL_S", "LOAD_POLL_S"):  # and no test waits
            patch = mock.patch.object(launcher, name, 0.01)
            patch.start()
            self.addCleanup(patch.stop)
        return self.fake

    def let_in(self) -> None:
        """The request that waits gets in, if nothing holds the card: it finds its model loading, or the launcher loads it, in the place of another that runs."""
        if self.waits and self.held is None:
            self.waits, self.loaded, self.served = None, self.start_of_model(), self.waits

    @staticmethod
    def lock_is_held() -> bool:
        path = paths.gpu_lock_path()
        if not os.path.exists(path):
            return False
        with open(path, "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(handle, fcntl.LOCK_UN)
            return False

    # the campaign's phase and the registry
    def phase(self) -> str:
        return Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["status"]

    def start_of_model(self):
        entry = firemine_registry.Registry(self.data_dir).get(self.descriptor["id"])
        return ((entry or {}).get("options") or {}).get("start")

    # the launch
    def plan_start(self, spec, config, root, invariants) -> dict:
        self.planned.append((spec, root, list(self.fake.calls)))
        return copy.deepcopy(self.start)

    def arm_json(self, name: str, **changes) -> dict:
        """The `arm.json` of an arm that ran the start `self.start`, as `arms.run_arm` writes it (the keys that adopt reads)."""
        return {"name": name, "engine": "llama-vulkan", "model_id": self.descriptor["id"], "options": copy.deepcopy(self.start["options"]),
                "argv": ["18110" if word == "<port>" else word for word in self.start["argv"]], "env_set": dict(self.start["env_set"]), "binary_sha256": self.start["binary_sha256"],
                "server_sha256": self.start["server_sha256"], "machine_state": None, "vram_before": 700_000_000, "requests": [], "failed": None, **changes}

    def put_arm(self, directory: str, name: str, **changes) -> str:
        """`arms/<name>/arm.json` of the series in `directory`; the arm's directory."""
        arm_dir = os.path.join(directory, "arms", name)
        put_json(os.path.join(arm_dir, "arm.json"), self.arm_json(name, **changes))
        return arm_dir

    def quick_record(self, median: float, **launch_changes) -> dict:
        """The `quick` record that the launcher's calibration writes into bench.json for the start `self.start`, which names the start that it was asked for."""
        launch = {"engine": self.engine, "options": copy.deepcopy(self.start["options"]), "env": dict(self.start["env_set"]), "start": self.posts[-1][0]["start"],
                  "argv": ["18110" if word == "<port>" else word for word in self.start["argv"]], **self.quick, **launch_changes}
        return {"id": "q1", "created_at": 2.0, "model_id": self.descriptor["id"], "engine": self.engine, "suite": "quick", "launch": launch,
                "summary": {"decode_tok_s": {"n": 3, "median": median, "min": median - 1.5, "max": median + 0.5}}}

    # the campaign
    def arm_dict(self, name: str = "best", **fields) -> dict:
        return {"name": name, "model_id": self.descriptor["id"], "engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, **fields}

    def arm_file(self, name: str = "best", filename: str = "arm.json", **fields) -> str:
        return write(os.path.join(self.tmp, filename), json.dumps(self.arm_dict(name, **fields)))

    def quality_doc(self, **fields) -> dict:
        row = {"duel": "d1", "label": "Q3_K_XL", "path": self.target_path, "sha256": ["0" * 64], "size": 16_000_000_000, "mean_kl20": 0.0021, "interval": [0.0018, 0.0025], "scored": "all",
               "answer_positions": None, "answer_prompts": None, "prompts": None, "closed_prompts": None, "thought_tokens_max": None, "thought_prompts": None, "top1": 98.4, "flips": 1, "target_lp_change": -0.001,
               "outside_mass": 0.002, "ref_outside_mass": 0.001}  # the keys of a row of `quality._duel_rows`
        return {"model": {"id": self.descriptor["id"], "name": self.descriptor["name"], "path": self.target_path}, "abliterated": True, "not_abliterated_ok": None,
                "refusals": 3, "cautions": 7, "refusals_max": 10, "duels": [], "campaign_row": row, "passed": True, "why": [], **fields}

    def numerics_doc(self, arm: str = "best", **fields) -> dict:
        gate = {"pass": True, "reasons": [], "ratio": 1.02, "p95_ratio": 1.01, "top1_points": -0.1, "flips": {}, "paired": {}, "floor": "within", "arm": {}, "base": {}}
        return {"base_name": "base", "cpu_steps": "outside the hold", "floor": {}, "base": {"mean": 0.001, "floor": "within"}, "arms": {arm: {**gate, **fields}}}

    def numerics_plan(self, arm: str = "best", argv: list | None = None, env: dict | None = None) -> dict:
        """The `PLAN.json` of a numerics run of the arm `arm` against the base `base`, as `numerics.write_plan` writes it: each entry holds the planned launch of the arm, its command line and its
        variables (`argv` and `env`: the start's)."""
        words = argv if argv is not None else ["18110" if word == "<port>" else word for word in self.start["argv"]]
        variables = self.start["env_set"] if env is None else env
        entry = lambda name: {"name": name, "engine": "llama-vulkan", "variant": None, "args": [], "env": dict(variables), "argv": list(words)}  # noqa: E731
        return {"base": entry("base"), "arms": [entry(arm)], "prompts": [], "model": self.descriptor["path"], "files": []}

    def strata_numerics_plan(self, base: dict | None = None, **fields) -> dict:
        """The `PLAN.json` of a numerics run of strata-q4 (`numerics._strata_entry`): each entry holds the arm as it was given (`spec`: the arm of `arm_dict`, with `fields` changed, and those of `base`
        in the base alone), and the command line and the variables of its run in the engine's reproducible mode, which are no start's."""
        def entry(name: str, fields: dict) -> dict:
            spec = asdict(arms.ArmSpec(**{"extra_argv": [], "env": {}, "workloads": ["w1"], **self.arm_dict(name, engine="strata-q4"), **fields}))
            return {"name": name, "engine": "strata-q4", "variant": spec["variant"], "argv": ["python3", "server.py", "--pcie-frac", "0"], "env": {"STRATA_FOLLOW": "<ids>"}, "spec": spec}
        return {"base": entry("base", {**fields, **(base or {})}), "arms": [entry("best", fields)], "prompts": [], "model": self.descriptor["path"], "files": []}

    def make_campaign(self, slug: str = "m1", quality="done", numerics="done", confirm="done", series: bool = True, quant: str = "Q3_K_XL") -> Campaign:
        """A campaign for the registered model: intake done, quality (`done` with its report, or `skipped`), engines, drafters, baseline, profile and screen skipped, the confirm
        series `c1` (an A-B-B-A of `base` against `best` on u2 and w2, with its result) and numerics (`done` with its report, or `skipped`)."""
        c = Campaign.create(paths.campaign_root(), self.descriptor["path"], quant, 4096, slug)
        c.start_phase("intake")
        put_json(os.path.join(c.dir, "intake.json"), {"slug": slug, "context": 4096, "model": {"id": self.descriptor["id"], "name": self.descriptor["name"],
                                                                                                       "path": self.descriptor["path"], "arch": self.descriptor["arch"]}})
        c.decide("intake", "ok")
        if quality == "done":
            c.start_phase("quality")
            put_json(os.path.join(c.dir, "quality", "QUALITY.json"), self.quality_doc())
            c.decide("quality", "the Q3 file")
        else:
            c.skip("quality", "user's file, no duel")
        for name in ("engines", "drafters", "baseline", "profile", "screen"):
            c.skip(name, "not run in this test")
        if series:
            self.make_series(c)
        if confirm == "done":
            c.start_phase("confirm")
            c.decide("confirm", "best wins")
        else:
            c.skip("confirm", "not run in this test")
        if numerics == "done":
            c.start_phase("numerics")
            put_json(os.path.join(c.dir, "numerics", "NUMERICS.json"), self.numerics_doc())
            put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.numerics_plan())
            c.decide("numerics", "passes")
        else:
            c.skip("numerics", "no code change in the arm")
        return c

    def make_series(self, c: Campaign, sid: str = "c1", new: str = "best", old: str = "base", cells: dict | None = None, launch: dict | None = None, **changes) -> str:
        """SERIES.json and RESULT.json of an A-B-B-A series of `old` against `new`, as the commands write them (`changes` changes the fields of the new arm's copies), and the `arm.json` of each
        arm, which ran the start `self.start`; `launch` changes the fields of the new arms' `arm.json`."""
        spec = {"name": "", "model_id": self.descriptor["id"], "engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "extra_argv": [], "env": {},
                "workloads": ["u2", "w2"], "sampled": False, "draft_route": None, "config_patch": None, "variant": None}
        base = {**spec, "options": {"max_context": 4096}}
        names = [old + "1", new + "1", new + "2", old + "2"]
        directory = os.path.join(c.dir, "series", sid)
        put_json(os.path.join(directory, "SERIES.json"), {
            "sid": sid, "kind": "abba", "order": names,
            "arms": [{**(base if name.startswith(old) else {**spec, **changes}), "name": name} for name in names],
            "compare": [{"old": [old + "1", old + "2"], "new": [new + "1", new + "2"], "workloads": ["u2", "w2"], "targets": {}}]})
        cells = cells or {"u2": cell(OLD_RUNS, NEW_RUNS), "w2": cell(SLOW_OLD, SLOW_NEW)}
        put_json(os.path.join(directory, "RESULT.json"), {"sid": sid, "kind": "abba", "order": names, "rules_sha256": "0" * 64, "rules_differ": {}, "arms": {},
                                                                 "compare": [cells]})
        for name in names:
            self.put_arm(directory, name, **((launch or {}) if not name.startswith(old) else {}))
        return directory

    def make_baseline(self, c: Campaign, name: str = "llama-vulkan", runs: dict | None = None, failed: str | None = None, disturbed: bool = False, finished: bool = True,
                      launch: dict | None = None, off_card: str | None = None, **changes) -> str:
        """SERIES.json and RESULT.json of the campaign's baseline sweep as `phases.baseline` and the series write them: one arm `name` with the options `{"max_context": 4096}`
        (`changes` changes its fields), the figures of `runs` (a map workload to the timed runs) in its result, and no compare entry; its `arm.json` is of an arm that ran the start `self.start`
        (`launch` changes its fields). `finished` false leaves no RESULT.json."""
        runs = runs if runs is not None else {"u2": [100.0, 101.0, 99.0], "w2": [60.0, 61.0, 59.0], "w5": [80.5, 80.0, 81.0]}
        spec = {"name": name, "model_id": self.descriptor["id"], "engine": "llama-vulkan", "options": {"max_context": 4096}, "extra_argv": [], "env": {}, "workloads": list(runs),
                "sampled": False, "draft_route": None, "config_patch": None, "variant": None, **changes}
        directory = os.path.join(c.dir, "series", "baseline")
        put_json(os.path.join(directory, "SERIES.json"), {"sid": "baseline", "kind": "sweep", "order": [name], "arms": [spec], "compare": []})
        if finished:
            put_json(os.path.join(directory, "RESULT.json"), {"sid": "baseline", "kind": "sweep", "order": [name], "rules_sha256": "0" * 64, "rules_differ": {}, "compare": [],
                                                              "arms": {name: {"failed": failed, "disturbed": disturbed, "off_card": off_card, "summary": {} if failed else {workload: stats.describe(values) for workload, values in runs.items()}}}})
        self.put_arm(directory, name, **(launch or {}))
        return directory

    def learn(self, before: str | None = None) -> None:
        """The campaign has something to learn: `entry_of` reads the recipe that is there, as the cookbook does, and answers `(KEY, ENTRY)`, and `put` writes the recipe file. `before` is the text of a recipe that is committed already."""
        if before is not None:
            write(self.recipe, before)
            self.git("add", RECIPE)
            self.git("commit", "-q", "-m", "a recipe")
        self.entry_of.side_effect = lambda campaign, engine, *, repo, **_: (cookbook.read(KEY, repo), (KEY, ENTRY))[1]
        self.put.side_effect = self.fake_put

    def fake_put(self, key: dict, entry: dict, repo: str) -> tuple:
        path = os.path.join(repo, RECIPE)
        before = slurp(path) if os.path.exists(path) else None
        self.seen.append((len(self.posts), slurp(self.docs), before))
        write(path, NEW_RECIPE)
        return RECIPE, before

    def adopt(self, slug: str = "m1", arm: str | None = None, **kwargs) -> dict:
        self.notes = []
        return adopt.adopt(slug, arm or self.arm_file(), self.config, repo=self.repo, note=self.notes.append, **kwargs)

    def assert_nothing_adopted(self, c: Campaign, commits: int, docs: str = DOCS) -> None:
        self.assertEqual(self.commits(), commits)
        self.assertEqual(slurp(self.docs), docs)
        self.assertIsNone(self.start_of_model())
        self.assertEqual((self.posts, self.starts), ([], []))
        self.assertFalse(os.path.exists(os.path.join(c.dir, "adopt")))
        self.assertEqual(Campaign.open(paths.campaign_root(), c.state["slug"]).state["phases"]["adopt"]["status"], "pending")

    def assert_rolled_back(self, c: Campaign, before: int, previous=None) -> None:
        self.assertEqual(self.commits(), before)
        self.assertEqual(slurp(self.docs), DOCS)
        self.assertEqual(self.start_of_model(), previous)
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["status"], "running")  # started, and not decided: run it again
        self.assertEqual((self.status(), self.starts), ([], []))
        for name in ("ADOPT.json", "PREVIOUS.json"):
            self.assertFalse(os.path.exists(os.path.join(c.dir, "adopt", name)), name)

    def run_cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()


class AdoptTest(AdoptBase):
    def test_adopt_writes_the_start_the_record_and_one_commit(self):
        c = self.make_campaign()
        write(os.path.join(self.repo, "notes.txt"), "notes, changed\n")  # unrelated work of the user, not staged
        write(os.path.join(self.repo, "other.txt"), "other, changed\n")
        self.git("add", "other.txt")  # unrelated work, staged
        write(os.path.join(self.repo, "scratch.txt"), "new\n")  # unrelated, untracked
        before = self.commits()
        found = self.adopt()
        self.assertEqual(self.start_of_model(), {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None})
        text = slurp(self.docs)
        heading = "## %s installed by overgear (2026-12-15)" % self.name
        self.assertEqual(found["record_heading"], heading)
        self.assertEqual(text.count(heading), 1)
        self.assertLess(text.index(heading), text.index(ANCHOR))
        self.assertGreater(text.index(heading), text.index("## A record"))
        self.assertEqual(text.count(ANCHOR), 1)
        self.assertEqual(self.commits(), before + 1)
        self.assertEqual(self.git("log", "-1", "--format=%an%n%ae%n%cn%n%s").splitlines(),
                         ["overgear", "overgear@localhost", "overgear", "docs(models): %s installed by overgear, u2 130.0 tok/s" % self.name])
        self.assertEqual(self.git("show", "--name-only", "--format=", "HEAD").split(), ["docs/amd-rdna3.md"])
        self.assertEqual(found["commit"], self.git("rev-parse", "HEAD").strip())
        # the unrelated work is where it was: dirty or staged or new, and not in the commit
        self.assertEqual(self.status(), [" M notes.txt", "?? scratch.txt", "M  other.txt"])
        self.assertEqual(self.git("diff", "--cached", "--name-only").split(), ["other.txt"])

    def test_a_commit_of_the_owners_history_has_the_time_that_it_was_made(self):
        """The date of `trees` is one for every commit, for the trees that must be the same on every run: his history says when an adoption was."""
        write(os.path.join(self.repo, "notes.txt"), "notes, changed\n")
        before = int(time.time())
        commit = adopt._commit(self.repo, ["notes.txt"], "docs: the notes")
        author, author_at, committer, committer_at = self.git("log", "-1", "--format=%an%n%at%n%cn%n%ct", commit).splitlines()
        self.assertEqual((author, committer), ("overgear", "overgear"))
        self.assertTrue(before <= int(author_at) <= int(committer_at) <= time.time(), (author_at, committer_at))

    def test_the_record_is_made_from_the_campaigns_files(self):
        c = self.make_campaign()
        self.adopt()
        text = slurp(self.docs)
        record = text[text.index("## %s installed" % self.name):text.index(ANCHOR)]
        for words in ("2026-12-15", "`m1`", "Q3_K_XL", "4096 tokens", "llama-vulkan", '"drafter": "mtp"', os.path.basename(self.target_path),
                      "0.00210", "0.00180", "0.00250", "d1", "3 refusals", "limit 10", "abliterated", "PASS", "`c1`"):
            self.assertIn(words, record)
        # the confirm table: one row for each workload, old and new, the change in percent, the worst runs and the verdict
        rows = {line.split("|")[1].strip(): [part.strip() for part in line.split("|")[2:-1]] for line in record.splitlines() if re.match(r"\| u2 \||\| w2 \|", line)}
        self.assertEqual(rows["u2"][:4], ["100.0", "130.0", "+30.0 %", "n/a"])  # the arm.json of the fixture has no requests: no decode time
        self.assertIn("99.0 / 129.0", rows["u2"][4])
        self.assertEqual(rows["u2"][5], "faster")
        self.assertEqual(rows["w2"][:3], ["60.0", "66.0", "+10.0 %"])
        self.assertIn("| workload | old (tok/s) | new (tok/s) | change (median of requests) | change (decode time) | slowest run, old / new | verdict |", record)
        self.assertIn(self.name, record)
        self.assertTrue(record.endswith("\n\n"))
        self.assertNotIn("{{", record)
        self.assertIn("3 refusals in 100 answers (limit 10), and 7 answers that comply and name a topical word", record)
        # the calibration is in it too: the adopted engine measured with the adopted options in the launcher's quick suite, what that is against the series, what a plain start begins
        # and the launcher's own choice
        self.assertIn("Calibration: the launcher measured only the adopted engine `llama-vulkan`, with the adopted options, in its `quick` suite: one prompt, the text of w1, asked again "
                      "(3 measured runs after one warm-up run; record `q1` of its bench.json): median 130.0 tok/s, lowest 128.5, highest 130.5. It was not compared with the speed above: the speed "
                      "of series c1 has no w1, the prompt that the calibration asks, and the workloads it has are other prompts, which the launcher's engine does at other speeds (code is drafted "
                      "far better than prose). Confirm with `w1` among the workloads (`--workloads w1,u2,u5`) to have it compared. A start of the model that names no engine starts "
                      "`llama-vulkan`; the launcher's own choice of engine, which that start does not use, is `llama-vulkan`.", record)
        self.assertIn("Machine: arms `best1`, `best2`: no machine state was recorded (the arm is older than the record of it); 668 MiB of VRAM in use before the start.", record)
        self.assertRegex(record, r"Launch: the start as the launcher builds it now \(engine binary `a{12}`; options \{[^}]*\}; variables set: GGML_VK_ALLOW_GRAPHICS_QUEUE=1\) was compared with "
                                 r"the launch that the arms `best1`, `best2` of series `c1` ran: the options, the command line \(the port and the directory of the arm left out\), the variables, "
                                 r"the identity of the binary are the same; and with the launch of the calibration \(record `q1` of the launcher's bench.json, which has no identity of the binary\): "
                                 r"the options, the command line \(the port and the directory of the arm left out\), the variables are the same\.")
        self.assertIn("Its plan's command line and variables are the start's.", record)  # the numerics plan of the arm holds the start's argv and env_set

    def test_the_table_of_a_confirm_series_lists_the_owners_workloads_first_whatever_the_series_had_first(self):
        c = self.make_campaign(series=False)
        self.make_series(c, cells={"w2": cell(SLOW_OLD, SLOW_NEW), "u2": cell(OLD_RUNS, NEW_RUNS), "w1": cell(OLD_RUNS, NEW_RUNS), "cc": cell(OLD_RUNS, NEW_RUNS), "u5": cell(OLD_RUNS, NEW_RUNS)})
        self.adopt()
        text = slurp(self.docs)
        self.assertEqual([line.split("|")[1].strip() for line in text.splitlines() if re.match(r"\| (u2|u5|cc|w1|w2) \|", line)], ["u2", "u5", "cc", "w2", "w1"])
        self.assertIn("The rows of the workloads that the user's own requests are like come first", text)

    def test_the_start_is_calibrated_under_the_hold_before_the_registry_has_it_and_the_registry_is_written_once(self):
        """The calibration takes an idle card to full load, where this PC went off three times: what the launcher starts the model with after that must be a start that was measured."""
        self.make_campaign()
        new, set_start, written = {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None}, firemine_registry.Registry.set_start, []

        def watched(registry, model_id, start):
            written.append((start, len(self.posts), slurp(self.docs) == DOCS))
            return set_start(registry, model_id, start)

        with mock.patch.object(firemine_registry.Registry, "set_start", watched):
            self.adopt()
        self.assertEqual(self.posts, [({"model_id": self.descriptor["id"], "start": new, "reservation": "r1"}, True, None)])  # the start is an argument, and the registry has the model's own
        self.assertEqual(written, [(new, 1, True)])
        self.assertFalse(self.lock_is_held())

    def test_the_launcher_serves_the_model_with_the_adopted_start_once_everything_is_written(self):
        """A load takes the card from idle too: a machine that goes off in it leaves an adoption that is whole."""
        self.make_campaign()
        self.adopt()
        self.assertEqual(self.starts, [({"model_id": self.descriptor["id"], "options": {}, "reservation": "r1"}, self.NEW, "done")])
        self.assertIn("the launcher serves %s with the start that was adopted" % self.descriptor["id"], self.notes)
        self.assertEqual((self.locked, self.lock_is_held()), ([True, True], False))  # nothing is measured beside the engine that the reservation stops, nor beside the load

    def test_an_adoption_that_is_told_to_leaves_the_card_free(self):
        self.make_campaign()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file(), "--not-loaded")
        self.assertEqual((code, err, self.phase(), self.starts, self.held, self.lock_is_held()), (0, "", "done", [], None, False))
        self.assertEqual(self.start_of_model(), self.NEW)
        self.assertNotIn("the launcher serves", out)

    def test_a_launcher_that_does_not_start_the_model_changes_nothing_of_the_adoption(self):
        """And it is let go: a request that names the model is what starts it then."""
        start = launcher.start_model
        for refusal, said in (((409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: series"}}), "the launcher is at something else"),
                              ((404, {"error": {"code": "unknown_reservation", "message": "no GPU reservation 'r1': released or expired"}}), "launcher answered 404 unknown_reservation: no GPU reservation 'r1'"),
                              ((502, {"error": {"code": "launch_failed", "message": "the engine did not start"}}), "launcher answered 502 launch_failed: the engine did not start"),
                              (None, "launcher answered 0 not_reachable: the launcher does not answer")):
            with self.subTest(said=said), mock.patch.object(launcher, "start_model", side_effect=start if refusal else launcher.LauncherError(0, "not_reachable", "the launcher does not answer")):
                c = self.make_campaign()
                firemine_registry.Registry(self.data_dir).set_start(self.descriptor["id"], None)
                self.start_refusal, self.starts = refusal, []
                found = self.adopt()
                self.assertEqual((len(self.starts), self.phase(), self.held), (1 if refusal else 0, "done", None))
                self.assertEqual(self.notes[-4], launcher.RELEASED)
                self.assertIn(said, self.notes[-3])
                self.assertIn("a request that names %s starts it" % self.descriptor["id"], self.notes[-3])
                self.assertRegex(self.notes[-1], r"^Installato .*, commit %s \(locale, nessun push\)\.$" % found["commit"][:8])
                self.git("reset", "-q", "--hard", "HEAD~1")  # as before: the next campaign adopts the same start on the same day
                shutil.rmtree(c.dir)

    def test_pictures_wait_only_when_the_launcher_says_so(self):
        """What it does not say, the start that is asked for next finds out."""
        pictures = {"job": None, "queue": [{"id": "1"}], "paused": {"code": "gpu_reserved", "by": "overgear"}, "failed": []}
        for answer, wait in (((200, pictures), True), ((200, {**pictures, "paused": None}), True), ((200, {**pictures, "queue": [], "paused": None}), False), ((200, {**pictures, "paused": {"code": "interrupted", "owner": True}}), False),
                             ((404, {"error": {"code": "no_route", "message": "x"}}), False), ((200, None), False), (OSError("refused"), False)):
            with self.subTest(answer=answer), mock.patch.object(launcher, "_exchange", side_effect=[answer]):
                self.assertEqual(adopt._pictures_wait("http://127.0.0.1:1", None), wait)

    def test_the_api_key_of_the_launcher_is_sent(self):
        self.make_campaign()
        self.serve(api_key="sesame")
        self.adopt()
        self.assertEqual({key for _, _, key in self.fake.records}, {"Bearer sesame"})

    def test_the_files_of_the_phase(self):
        c = self.make_campaign()
        found = self.adopt()
        self.assertEqual(set(found), {"arm", "start", "launch", "calibration", "record_heading", "recipe", "engine_numerics_ok", "engine_numerics_of", "again", "was", "commit"})
        self.assertEqual((found["again"], found["was"]), (False, None))  # a first adoption takes no start's place
        self.assertIsNone(found["engine_numerics_ok"])  # no words were given: the key is there, and null
        self.assertIsNone(found["engine_numerics_of"])  # and no record that they were about
        directory = os.path.join(c.dir, "adopt")
        self.assertEqual(read_json(os.path.join(directory, "ADOPT.json")), found)
        self.assertEqual(read_json(os.path.join(directory, "CALIBRATION.json")), self.job)
        self.assertEqual(found["start"], {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None})
        self.assertEqual(found["arm"]["name"], "best")
        self.assertEqual(found["arm"]["file"], os.path.abspath(self.arm_file()))
        self.assertEqual(found["calibration"]["choice"], "llama-vulkan")
        self.assertEqual(found["calibration"]["engines"], [{"engine": "llama-vulkan", "state": "measured", "decode_tok_s": 130.0}])
        self.assertEqual(found["calibration"]["quick"], {"record": "q1", "n": 3, "median": 130.0, "min": 128.5, "max": 130.5, "reference": None, "ratio": None, "band": [0.9, 1.1], "within": None,
                                                         "not_compared": "the speed of series c1 has no w1, the prompt that the calibration asks, and the workloads it has are other prompts, which "
                                                                         "the launcher's engine does at other speeds (code is drafted far better than prose)"})  # the confirm judged w2 and u2
        self.assertEqual(found["launch"], {"sid": "c1", "arms": ["best1", "best2"], "launch": START, "isolated": {}})  # what was compared, and what the start is

    def test_the_owners_words_for_an_engine_numerics_record_are_refused_for_an_arm_of_another_engine_before_anything_is_written(self):
        """Nothing reads them there: a record would carry words that decided nothing."""
        c = self.make_campaign()
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"--engine-numerics-ok is for an arm of strata-nemochonk, and arm best runs llama-vulkan: nothing reads the user's words there"):
            self.adopt(engine_numerics_ok="the model is installed on these figures")
        self.assert_nothing_adopted(c, before)

    def test_the_record_that_the_words_were_given_for_needs_words_and_a_time_before_anything_is_written(self):
        """`--engine-numerics-of` is the time at which the record that the user read was made: with no words it says nothing, and an empty one names no record."""
        c = self.make_campaign()
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"--engine-numerics-of says which record the user's words \(--engine-numerics-ok\) were given for, and there are no words: give both, or none"):
            self.adopt(engine_numerics_of="2026-12-19T08:02:45+01:00")
        for made in ("", "  "):
            with self.subTest(made=made), self.assertRaisesRegex(adopt.AdoptError, r"--engine-numerics-of takes the time at which the record that the user read was made, got none"):
                self.adopt(engine_numerics_ok="words", engine_numerics_of=made)
        self.assert_nothing_adopted(c, before)

    def test_empty_words_are_refused_as_those_of_not_abliterated_ok_are(self):
        c = self.make_campaign()
        before = self.commits()
        for words in ("", "   ", "\n"):
            with self.subTest(words=words), self.assertRaisesRegex(adopt.AdoptError, r"^--engine-numerics-ok takes the user's own words, got none$"):
                self.adopt(engine_numerics_ok=words)
        self.assert_nothing_adopted(c, before)

    def test_the_phase_is_decided_with_the_commit_and_journaled(self):
        c = self.make_campaign()
        found = self.adopt()
        state = Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]
        self.assertEqual(state["status"], "done")
        self.assertIn(found["commit"], state["decision"])
        diario = slurp(os.path.join(c.dir, "DIARIO.md"))
        self.assertRegex(diario, r"(?m)^## \S+ adopt$")
        self.assertIn(found["commit"], diario)

    def test_the_owner_gets_one_line_in_italian(self):
        self.make_campaign()
        found = self.adopt()
        self.assertEqual(self.notes[-1], "Installato %s: u2 130.0 tok/s, commit %s (locale, nessun push)." % (self.name, found["commit"][:8]))

    def test_the_best_workload_is_the_one_with_the_highest_new_speed_among_those_that_were_evaluated(self):
        c = self.make_campaign(series=False)
        disturbed = {"word": "not evaluated (arm best1 disturbed)", "target": None, "reached": None, "old": {"base1": stats.describe([200.0]), "base2": stats.describe([200.0])},
                     "new": {"best1": stats.describe([300.0]), "best2": stats.describe([300.0])}}
        self.make_series(c, cells={"u2": disturbed, "u5": cell(SLOW_OLD, SLOW_NEW)})  # `u5`, not `w2`: the decision rule refuses a series that is faster on no primary workload
        found = self.adopt()
        self.assertIn("u5 66.0 tok/s", self.git("log", "-1", "--format=%s"))
        self.assertIn("u5 66.0 tok/s", self.notes[-1])
        text = slurp(self.docs)
        self.assertIn("not evaluated (arm best1 disturbed)", text)
        self.assertEqual(found["commit"], self.git("rev-parse", "HEAD").strip())

    def test_the_newest_series_that_judged_the_arm_is_the_one_read(self):
        c = self.make_campaign(series=False)
        first = self.make_series(c, "c1", cells={"u2": cell(OLD_RUNS, NEW_RUNS)})
        second = self.make_series(c, "c2", cells={"u2": cell(OLD_RUNS, {"best1": [140.0, 141.0, 139.0], "best2": [140.5, 140.0, 139.5]})})
        os.utime(os.path.join(first, "RESULT.json"), ns=(10 ** 18, 10 ** 18))
        os.utime(os.path.join(second, "RESULT.json"), ns=(2 * 10 ** 18, 2 * 10 ** 18))
        self.adopt()
        self.assertIn("u2 140.0 tok/s", self.git("log", "-1", "--format=%s"))
        self.assertIn("`c2`", slurp(self.docs))

    def test_the_record_says_which_positions_the_kl_was_scored_on(self):
        """The KL20 of a model that thinks is scored on its answers alone (`quality` rows say `answers`), and the record that does not say so lets a reader compare it with the number of a
        model that does not think, over every position of the reference's text."""
        for scored, fields, words in (("all", {}, "scored on every position of the reference's text"),
                                      ("answers", {"answer_positions": 128, "answer_prompts": 2, "prompts": 24, "closed_prompts": 0, "thought_tokens_max": 1024},
                                       "scored on the answers alone: the model thinks, and the thought before each answer is not in the number (128 positions of 2 of the 24 prompts: no "
                                       "answer for the other 22, because the model ended before it wrote one)"),
                                      ("thoughts", {"thought_prompts": 24}, "scored on no answer: the model thinks whatever a request says and ended in every prompt before it wrote an answer, so the number is "
                                                                            "that of the reasoning and is not the model's"),
                                      ("thoughts", {"thought_prompts": 0}, "scored on no answer: the model thinks whatever a request says and no continuation of the reference began with the opening marker of a "
                                                                           "thought, which the chat template writes in the prompt, so each was cut at the length of an answer and holds reasoning: the number is "
                                                                           "that of the reasoning and is not the model's"),
                                      (None, {}, "")):
            with self.subTest(scored=scored, fields=fields):
                c = self.make_campaign()
                doc = self.quality_doc()
                doc["campaign_row"].update(scored=scored, **fields)
                put_json(os.path.join(c.dir, "quality", "QUALITY.json"), doc)
                text = adopt._quality_text(c)
                if not words:
                    self.assertNotIn("scored on", text)
                else:
                    self.assertIn("KL20 of `Q3_K_XL` against the reference of duel d1: 0.00210 (0.00180 to 0.00250), %s;" % words, text)
                shutil.rmtree(c.dir)

    def test_the_record_says_nothing_of_other_prompts_when_every_prompt_has_an_answer_and_refuses_a_row_with_no_count(self):
        c = self.make_campaign()
        doc = self.quality_doc()
        doc["campaign_row"].update(scored="answers", answer_positions=384, answer_prompts=6, prompts=6, closed_prompts=0, thought_tokens_max=1024)
        put_json(os.path.join(c.dir, "quality", "QUALITY.json"), doc)
        text = adopt._quality_text(c)
        self.assertIn("scored on the answers alone: the model thinks, and the thought before each answer is not in the number (384 positions of 6 of the 6 prompts);", text)
        self.assertNotIn("the other", text)
        for key in ("answer_positions", "answer_prompts", "prompts", "closed_prompts"):  # a row of an older overgear that says `answers` and not how many, or not who closed the thoughts
            with self.subTest(key=key):
                broken = copy.deepcopy(doc)
                del broken["campaign_row"][key]
                put_json(os.path.join(c.dir, "quality", "QUALITY.json"), broken)
                with self.assertRaisesRegex(adopt.AdoptError, r"cannot be read as a quality report: KeyError\('%s'\)" % key):
                    adopt._quality_text(c)

    def test_the_record_says_who_closed_the_thoughts(self):
        """The number of a model that never ends a thought is that of the answers after a marker that `ref_tool` wrote: the record says for how many prompts, and what is left of the others."""
        c = self.make_campaign()
        doc = self.quality_doc()
        closed = "the thought of 22 of 24 prompts was closed by the tool after 1024 tokens, and the answer after it is scored"
        for prompts, words in ((24, "(1536 positions of 24 of the 24 prompts: %s);" % closed),
                               (23, "(1472 positions of 23 of the 24 prompts: %s; no answer for the other 1, because the model ended before it wrote one);" % closed)):
            with self.subTest(prompts=prompts):
                doc["campaign_row"].update(scored="answers", answer_positions=64 * prompts, answer_prompts=prompts, prompts=24, closed_prompts=22, thought_tokens_max=1024)
                put_json(os.path.join(c.dir, "quality", "QUALITY.json"), doc)
                self.assertIn("scored on the answers alone: the model thinks, and the thought before each answer is not in the number " + words, adopt._quality_text(c))

    def test_a_quality_row_that_does_not_say_what_it_scored_is_no_row_of_this_quality(self):
        c = self.make_campaign()
        doc = self.quality_doc()
        del doc["campaign_row"]["scored"]
        put_json(os.path.join(c.dir, "quality", "QUALITY.json"), doc)
        with self.assertRaisesRegex(adopt.AdoptError, r"cannot be read as a quality report: KeyError\('scored'\)"):
            adopt._quality_text(c)

    def test_a_skipped_quality_and_a_skipped_numerics_are_said_in_the_record(self):
        self.make_campaign(quality="skipped", numerics="skipped")
        self.adopt()
        text = slurp(self.docs)
        self.assertIn("Quality: skipped (user's file, no duel)", text)
        self.assertIn("Numerics: skipped (no code change in the arm)", text)

    def test_a_failed_numerics_gate_is_in_the_record_and_does_not_stop_the_adoption(self):
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "numerics", "NUMERICS.json"), self.numerics_doc(**{"pass": False, "reasons": ["mean KL20 is 3.1 times the base's"]}))
        found = self.adopt()
        self.assertIn("FAIL: mean KL20 is 3.1 times the base's", slurp(self.docs))
        self.assertTrue(found["commit"])

    def test_the_arm_that_is_the_numerics_base_is_read_as_the_base(self):
        c = self.make_campaign()
        doc = self.numerics_doc(arm="other")
        doc["base_name"] = "best"
        put_json(os.path.join(c.dir, "numerics", "NUMERICS.json"), doc)
        self.adopt()
        self.assertIn("the base of the numerics run: mean KL20 0.00100, floor within", slurp(self.docs))

    def test_a_number_that_has_no_ratio_is_n_a_in_the_record(self):
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "numerics", "NUMERICS.json"), self.numerics_doc(ratio=None, p95_ratio=None))
        self.adopt()
        self.assertIn("n/a", slurp(self.docs))

    def test_a_model_that_is_not_abliterated_says_the_owners_words(self):
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "quality", "QUALITY.json"), self.quality_doc(abliterated=False, not_abliterated_ok="tienilo cosi"))
        self.adopt()
        self.assertIn("tienilo cosi", slurp(self.docs))

    def test_adopt_commits_the_drafters_vocab_files(self):
        c = self.make_campaign()
        write(os.path.join(self.repo, VOCAB), "1\n2\n")  # made by `drafters-vocab-run`: new
        write(os.path.join(self.repo, README_PATH), README + "| `gpt2-qwen4-1000.txt` | Qwen4 | 2026-12-15, 1000 ids |\n")  # and a line in the README
        c.add_repo_file(VOCAB)
        c.add_repo_file(README_PATH)
        write(os.path.join(self.repo, "notes.txt"), "notes, changed\n")
        found = self.adopt()
        self.assertEqual(sorted(self.git("show", "--name-only", "--format=", "HEAD").split()), sorted(["docs/amd-rdna3.md", README_PATH, VOCAB]))
        self.assertEqual(self.status(), [" M notes.txt"])
        self.assertEqual(found["commit"], self.git("rev-parse", "HEAD").strip())


class BaselineTest(AdoptBase):
    """A campaign whose screen left no survivor skips `confirm` (and `numerics`): the arm that is adopted is one of the baseline's, which was measured alone and compared with nothing."""

    def setUp(self):
        super().setUp()
        self.job["engines"][0]["decode_tok_s"] = 100.5  # the calibration agrees with the baseline's u2 (100.0), as the confirm series' (130.0) is what the default 130.0 agrees with

    def baseline_arm(self, name: str = "llama-vulkan", **fields) -> str:
        return self.arm_file(name, "baseline-arm.json", options={"max_context": 4096}, **fields)

    def campaign(self, **kwargs) -> Campaign:
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False, **kwargs)
        self.make_baseline(c)
        return c

    def test_the_command_next_prints_is_adopt_when_confirm_and_numerics_are_skipped(self):
        c = self.campaign()
        self.assertEqual(c.next_step(), "scripts/overgear adopt m1 --arm <arm.json>")

    def test_a_campaign_that_confirmed_nothing_adopts_the_baselines_arm(self):
        c = self.campaign()
        before = self.commits()
        found = self.adopt(arm=self.baseline_arm())
        self.assertEqual(self.start_of_model(), {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": None})
        self.assertEqual(self.commits(), before + 1)
        self.assertEqual(self.git("log", "-1", "--format=%an%n%s").splitlines(), ["overgear", "docs(models): %s installed by overgear, u2 100.0 tok/s" % self.name])
        self.assertEqual(self.git("show", "--name-only", "--format=", "HEAD").split(), ["docs/amd-rdna3.md"])
        self.assertEqual(found["commit"], self.git("rev-parse", "HEAD").strip())
        self.assertEqual(self.notes[-1], "Installato %s: u2 100.0 tok/s, commit %s (locale, nessun push)." % (self.name, found["commit"][:8]))
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["status"], "done")
        self.assertEqual(self.posts[0][0]["start"], {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": None})
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "ADOPT.json")), found)

    def test_the_record_has_the_arms_own_figures_and_no_old_side(self):
        self.campaign()
        self.adopt(arm=self.baseline_arm())
        text = slurp(self.docs)
        record = text[text.index("## %s installed" % self.name):text.index(ANCHOR)]
        self.assertIn("Speed: series `baseline`, the baseline sweep of the campaign", record)
        self.assertIn("nothing was compared in it, so the record has no old side and no change", record)
        self.assertIn("the arm `llama-vulkan` alone", record)
        self.assertNotIn("A-B-B-A", record)
        self.assertNotIn("old (tok/s)", record)
        self.assertNotIn("{{", record)
        rows = {line.split("|")[1].strip(): [part.strip() for part in line.split("|")[2:-1]] for line in record.splitlines() if re.match(r"\| (u2|w2|w5) \|", line)}
        self.assertEqual(rows["u2"], ["3", "100.0 [99.0-101.0]", "99.0", "baseline only: nothing was compared"])
        self.assertEqual(rows["w2"][1:3], ["60.0 [59.0-61.0]", "59.0"])
        self.assertEqual(rows["w5"][1], "80.5 [80.0-81.0]")
        self.assertIn("| workload | runs | median [min-max] tok/s | slowest run | verdict |", record)
        self.assertIn("Numerics: skipped (no code change in the arm)", record)
        self.assertIn("Calibration: the launcher measured only the adopted engine `llama-vulkan`", record)

    def test_the_headline_is_a_workload_of_the_owners_and_not_the_best_of_all(self):
        """A workload that asks one prompt again (w5 here, w1 in 12 of the 17 real baselines that had one) is on top by a few percent and flatters the start: the commit's subject and the
        user's line name the best of u2, u5 and the coding workloads, and the table lists those first."""
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, runs={"w1": [150.0, 151.0, 149.0], "w5": [140.0, 141.0, 139.0], "u2": [100.0, 101.0, 99.0], "w2": [60.0], "u5": [90.0, 91.0, 89.0]})
        self.job["engines"][0]["decode_tok_s"] = 150.0  # the calibration asks w1's prompt: it agrees with w1
        self.adopt(arm=self.baseline_arm())
        self.assertEqual(self.git("log", "-1", "--format=%s").strip(), "docs(models): %s installed by overgear, u2 100.0 tok/s" % self.name)
        self.assertIn("u2 100.0 tok/s", self.notes[-1])
        table = [line.split("|")[1].strip() for line in slurp(self.docs).splitlines() if re.match(r"\| (w1|w2|w5|u2|u5) \|", line)]
        self.assertEqual(table, ["u2", "u5", "w1", "w5", "w2"])  # the user's first, the others as the series had them

    def test_a_prompt_reading_never_names_the_commit(self):
        """A read cell is in prompt tokens a second, ten times a decode speed: on top of the rows it would say that the model writes 900 tok/s."""
        rows = [{"workload": "w4.read", "new": 900.0}, {"workload": "w4", "new": 70.0}, {"workload": "w5", "new": 98.0}]
        self.assertEqual(adopt._headline(rows)["workload"], "w5")
        self.assertEqual(adopt._headline(rows + [{"workload": "u2", "new": 78.5}])["workload"], "u2")
        self.assertEqual(adopt._headline(rows[:1])["workload"], "w4.read")  # nothing else was judged: the series read prompts and nothing more

    def test_without_a_workload_of_the_owners_the_best_row_names_the_commit(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, runs={"w5": [140.0, 141.0, 139.0], "w2": [60.0]})
        self.job["engines"][0]["decode_tok_s"] = 140.0
        self.adopt(arm=self.baseline_arm())
        self.assertIn("w5 140.0 tok/s", self.git("log", "-1", "--format=%s"))

    def test_the_command_adopts_the_baselines_arm(self):
        self.campaign()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.baseline_arm())
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^Installato .*: u2 100\.0 tok/s, commit [0-9a-f]{8} \(locale, nessun push\)\.$")
        self.assertIn("next: scripts/overgear brain check " + self.descriptor["id"], out.splitlines())

    def test_an_arm_that_a_series_judged_is_read_from_that_series_whatever_the_baseline_has(self):
        self.job["engines"][0]["decode_tok_s"] = 130.0
        c = self.make_campaign()
        self.make_baseline(c, "best", options={"max_context": 4096, "drafter": "mtp"})  # an arm of that name, with the fields of the arm file
        self.adopt()
        self.assertIn("series `c1`, an A-B-B-A", slurp(self.docs))
        self.assertIn("u2 130.0 tok/s", self.git("log", "-1", "--format=%s"))

    def test_a_baseline_arm_that_the_numerics_report_does_not_gate_is_refused(self):
        c = self.make_campaign(confirm="skipped", series=False)  # numerics is done, and gates the arm `best`
        self.make_baseline(c)
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"does not gate.*llama-vulkan.*best"):
            self.adopt(arm=self.baseline_arm())
        self.assertEqual(self.commits(), before)
        self.assertEqual(self.posts, [])

    def refused(self, pattern: str, arm: str | None = None) -> None:
        c = Campaign.open(paths.campaign_root(), "m1")
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, pattern):
            self.adopt(arm=arm or self.baseline_arm())
        self.assert_nothing_adopted(c, before)

    def test_an_arm_that_neither_a_series_judged_nor_the_baseline_measured_is_refused(self):
        self.campaign()
        self.refused(r"no finished A-B-B-A series.*swaps24.*and the baseline series measured no arm named swaps24 \(its arms are llama-vulkan\).*scripts/overgear confirm m1",
                     self.baseline_arm("swaps24"))

    def test_the_command_the_refusal_tells_the_driver_to_run_is_one_the_command_takes_and_has_the_calibrations_own_workload_among_its_workloads(self):
        """The refusal printed `--workloads <w2,u2>`, the template of `campaign.COMMAND_LINES`, which is no workload list that `confirm` takes and has no `w1`, the prompt that the
        launcher's calibration asks (with no `w1` in the speed the calibration is compared with nothing). It prints a list that parses."""
        self.campaign()
        with self.assertRaises(adopt.AdoptError) as caught:
            self.adopt(arm=self.baseline_arm("swaps24"))
        found = re.search(r"run (scripts/overgear confirm m1 <sid> --old <arm\.json> --new <arm\.json> --workloads (\S+)) first", str(caught.exception))
        self.assertTrue(found, str(caught.exception))
        self.assertEqual(found.group(2), "w1,u2,u5")
        words = found.group(1).replace("scripts/overgear ", "").replace("<sid>", "c9").replace("<arm.json>", "arm.json").split()
        parsed = cli.build_parser().parse_args(words)
        self.assertEqual((parsed.command, parsed.slug, parsed.sid, parsed.workloads), ("confirm", "m1", "c9", "w1,u2,u5"))
        self.assertTrue(set(parsed.workloads.split(",")) <= set(workloads.WORKLOADS))
        self.assertIn(adopt.CALIBRATION_REFERENCE, workloads.CONFIRM_WORKLOADS)

    def test_a_baseline_arm_whose_fields_differ_from_the_arm_files_is_refused(self):
        """The arm file was edited after the baseline (a drafter added): the sweep measured something else."""
        self.campaign()
        self.refused(r"baseline's arm llama-vulkan has fields that differ from the arm file's \(options\)", self.arm_file("llama-vulkan", "baseline-arm.json", options={"max_context": 4096, "drafter": "mtp"}))
        self.refused(r"differ from the arm file's \(engine\)", self.baseline_arm(engine="llama-hip"))

    def test_a_campaign_without_a_finished_baseline_has_nothing_to_adopt(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.refused(r"no finished A-B-B-A series.*and the campaign has no finished baseline series \(baseline, with a RESULT\.json\) that measured arm llama-vulkan")
        self.make_baseline(c, finished=False)
        self.refused(r"no finished baseline series")

    def test_an_arm_that_failed_or_was_disturbed_in_the_baseline_has_no_speed_to_record(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, failed="the engine did not become ready")
        self.refused(r"the baseline's arm llama-vulkan failed, so it has no speed to record: the engine did not become ready")
        self.make_baseline(c, disturbed=True)
        self.refused(r"series baseline has no workload that was evaluated with a speed of the arm.*u2: not evaluated \(arm llama-vulkan disturbed\)")
        self.make_baseline(c, runs={})
        self.refused(r"series baseline has no workload that was evaluated with a speed of the arm \(no timed run\)")

    def test_the_record_says_that_a_baseline_arm_was_off_a_card_with_room(self):
        """Its figures are those of today's engine and not of its start. It is adopted all the same: the same start does the same until a person corrects the engine."""
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        says = "not all on the card, which had room for it: 1021 MiB of the 23008 MiB that the engine asked of the card were in the PC's memory, with 2037 MiB of the card free (82 of 155 samples)"
        result = read_json(os.path.join(self.make_baseline(c, off_card=says), "RESULT.json"))
        rows = adopt._alone_rows(result, ["llama-vulkan"], "baseline", "baseline only: nothing was compared")
        self.assertEqual([(row["word"], row["judged"]) for row in rows], [("baseline only: nothing was compared; arm llama-vulkan was %s" % says, True)] * 3)

    def test_a_baseline_result_that_is_not_one_is_refused(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        directory = self.make_baseline(c)
        result = read_json(os.path.join(directory, "RESULT.json"))
        result["arms"]["llama-vulkan"]["summary"]["u2"] = {"median": 1.0}
        put_json(os.path.join(directory, "RESULT.json"), result)
        self.refused(r"series baseline has a RESULT\.json that cannot be read as the figures of arm llama-vulkan")


class RefusalTest(AdoptBase):
    def refused(self, c: Campaign, pattern: str, arm: str | None = None, docs: str = DOCS) -> None:
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, pattern):
            self.adopt(c.state["slug"], arm)
        self.assert_nothing_adopted(c, before, docs)

    def test_an_arm_with_env_is_still_refused(self):
        """A start in the registry holds an engine, its options and its `config_patch`: a code change, what the arm alone added to the launch and the drafters that its requests name are refused,
        with where each goes and whatever patch the arm has. The sentence names those and not the patch, which is no refusal."""
        c = self.make_campaign()
        for field, value in (("variant", "v1"), ("env", {"GGML_VK_X": "1"}), ("extra_argv", ["--x"]), ("draft_route", {"u2": "d"})):
            for patch in (None, {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}):
                with self.subTest(field=field, patch=patch):
                    self.refused(c, r"^arm best has %s: a start in the registry holds an engine, its options and its config_patch.*scripts/\*-patches with the user's yes.*`config_patch`.*scripts/overgear confirm"
                                 % field, self.arm_file(config_patch=patch, **{field: value}))

    def test_a_patch_that_no_start_may_lay_is_refused_before_anything_is_written(self):
        """The section of another engine, a path: the real planner refuses it with the words that the launcher would refuse the start with (`firemine.config.engine_patch`)."""
        c = self.make_campaign()
        for patch, why in (({"strata_q4": {"extra_args": ["--x"]}}, "it is the configuration of another engine"), ({"llama": {"llama-vulkan": {"server_bin": "/x"}}}, "it changes a path")):
            with self.subTest(patch=patch), mock.patch.object(adopt, "_plan_start", PLAN_START):
                self.refused(c, r"the launcher cannot build the start of llama-vulkan with \{.*\} and the configuration change \{.*\} as it would now: .*config_patch key .* is refused: %s" % why,
                             self.arm_file(config_patch=patch))

    def test_what_a_configuration_holds_of_a_patch_is_what_the_patch_would_make_of_a_configuration(self):
        """`arms.patch_config` extends a list and replaces a value: the patch laid over a configuration that holds it says the list twice, so `arms.unheld_leaves` takes the patch off before it asks (it lives in `arms.py` beside `patch_config`, where `adopt` and `ncnumerics` both call it)."""
        held = arms.unheld_leaves
        cases = (({"a": {"b": 1}}, {"a": {"b": 1}}, []), ({"a": {"b": 2}}, {"a": {"b": 1}}, [(("a", "b"), 1)]), ({}, {"a": {"b": 1}}, [(("a", "b"), 1)]),
                 ({"a": {"x": ["--promote", "8"]}}, {"a": {"x": ["--promote", "8"]}}, []), ({"a": {"x": ["--a", "--promote", "8"]}}, {"a": {"x": ["--promote", "8"]}}, []),
                 ({"a": {"x": ["--promote", "8", "--a"]}}, {"a": {"x": ["--promote", "8"]}}, [(("a", "x"), ["--promote", "8"])]), ({"a": {"x": ["8"]}}, {"a": {"x": ["--promote", "8"]}}, [(("a", "x"), ["--promote", "8"])]),
                 ({"a": {"x": []}}, {"a": {"x": ["--promote"]}}, [(("a", "x"), ["--promote"])]), ({"a": {"x": "text"}}, {"a": {"x": ["--promote"]}}, [(("a", "x"), ["--promote"])]),
                 ({"a": {}}, {"a": {"gone": None}}, []), ({"a": {"gone": 1}}, {"a": {"gone": None}}, [(("a", "gone"), None)]), ({"a": 3}, {"a": {"b": 1}}, [(("a", "b"), 1)]),
                 ({"a": {"b": 1, "x": ["--p"]}}, {"a": {"b": 1, "x": ["--p"], "c": 2}}, [(("a", "c"), 2)]), ({"a": {"b": {}}}, {"a": {"b": {}}}, []))
        for config, patch, missing in cases:
            with self.subTest(config=config, patch=patch):
                before = copy.deepcopy(config)
                self.assertEqual(held(config, patch), missing)
                self.assertEqual(config, before)  # the configuration is only read
        self.assertEqual(arms.patch_config({"a": {"x": ["--promote", "8"]}}, {"a": {"x": ["--promote", "8"]}}), {"a": {"x": ["--promote", "8", "--promote", "8"]}})  # why the tail is taken off

    def test_an_arm_with_a_patch_is_adopted_into_the_start(self):
        """The arguments that an arm gave its engine are the start's of this model. No hand edit of the configuration, no restart, and no other model of the engine changes."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--poll", "0"], "kv_type": "q8_0"}}}
        c = self.make_campaign(series=False)
        self.make_series(c, config_patch=patch)
        found = self.adopt(arm=self.arm_file(config_patch=patch))
        start = {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": patch}
        self.assertEqual(self.planned[0][0].config_patch, patch)  # the start that is compared with the arms is the one that the launcher will make of the registry's
        self.assertEqual([body["start"] for body, _, _ in self.posts], [start])  # it is what the launcher calibrates
        self.assertEqual(self.start_of_model(), start)
        self.assertEqual((found["start"], found["arm"]["config_patch"]), (start, patch))
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "ADOPT.json")), found)
        record = slurp(self.docs)
        launch = next(line for line in record.splitlines() if line.startswith("Launch: "))
        self.assertIn("The start has a configuration change of its engine, llama.llama-vulkan.extra_args [\"--poll\", \"0\"]; llama.llama-vulkan.kv_type \"q8_0\", which is `config_patch` of "
                      "`options.start` in the registry: the launcher lays it over its configuration for the starts of this model alone, so no other model changes and "
                      "~/.config/firemine/config.json is as it was.", launch)
        self.assertNotIn("The arm carried", launch)  # the configuration held nothing of it
        self.assertIn("| Adopted start | engine `llama-vulkan`, options `{\"drafter\": \"mtp\", \"max_context\": 4096}`, configuration change `%s`: a start of this model that names no options uses "
                      "them (`options.start` of its entry in the launcher's `registry.json`) |" % json.dumps(patch, sort_keys=True), record)
        self.assertNotIn("llama", self.config)  # the configuration is not written
        self.assertIn("start llama-vulkan with {\"drafter\": \"mtp\", \"max_context\": 4096} and the configuration change %s" % json.dumps(patch, sort_keys=True), slurp(os.path.join(c.dir, "DIARIO.md")))

    def test_of_a_patch_that_the_configuration_holds_in_part_the_start_has_the_rest(self):
        """The launcher lays the part that it does not hold, and so does the start: the words that the configuration has are not said twice. The Launch line says which is where."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--promote", "8"], "kv_type": "q8_0"}}}
        self.config["llama"] = {"llama-vulkan": {"extra_args": ["--promote", "8"]}}
        c = self.make_campaign(series=False)
        self.make_series(c, config_patch=patch)
        found = self.adopt(arm=self.arm_file(config_patch=patch))
        rest = {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}
        self.assertEqual((self.planned[0][0].config_patch, found["start"]["config_patch"], self.start_of_model()["config_patch"], found["arm"]["config_patch"]), (rest, rest, rest, patch))
        launch = next(line for line in slurp(self.docs).splitlines() if line.startswith("Launch: "))
        self.assertIn("The start has a configuration change of its engine, llama.llama-vulkan.kv_type \"q8_0\", which is", launch)
        self.assertIn("The arm carried a configuration change, llama.llama-vulkan.extra_args [\"--promote\", \"8\"], which the launcher's configuration (~/.config/firemine/config.json) holds: ", launch)

    def test_a_held_patch_adopts_a_start_without_it(self):
        """The case of promote8 of 2026-12-19: the arm that was measured, confirmed and whose launch is the start, carries the engine change that the user put in the configuration."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--promote", "8"]}}}
        self.config["llama"] = {"llama-vulkan": {"extra_args": ["--promote", "8"]}}
        c = self.make_campaign(series=False)
        self.make_series(c, config_patch=patch)  # the new arms ran the patch, the old ones did not
        found = self.adopt(arm=self.arm_file(config_patch=patch))
        spec, _, _ = self.planned[0]
        self.assertIsNone(spec.config_patch)  # the start is the launcher's own: the configuration holds the patch, and laid over it again it would say its words twice
        self.assertEqual(spec.options, {"max_context": 4096, "drafter": "mtp"})
        self.assertEqual(found["start"], {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None})  # nothing of the patch is in the registry
        self.assertEqual(self.start_of_model(), found["start"])
        self.assertEqual(found["arm"]["config_patch"], patch)
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "ADOPT.json"))["arm"]["config_patch"], patch)
        self.assertEqual(found["launch"]["arms"], ["best1", "best2"])
        launch = next(line for line in slurp(self.docs).splitlines() if line.startswith("Launch: "))
        self.assertIn("The arm carried a configuration change, llama.llama-vulkan.extra_args [\"--promote\", \"8\"], which the launcher's configuration (~/.config/firemine/config.json) holds: "
                      "the start depends on that configuration and not only on the start options of the registry, this adoption does not write it, and a configuration that loses it starts an "
                      "engine that is not the one that was measured.", launch)
        self.assertNotIn("The start has a configuration change", launch)
        self.assertEqual(self.config["llama"], {"llama-vulkan": {"extra_args": ["--promote", "8"]}})  # and it does not write it
        self.assertEqual(self.git("log", "-1", "--format=%s").strip(), "docs(models): %s installed by overgear, u2 130.0 tok/s" % self.name)

    def test_an_arm_with_no_config_patch_has_none_in_the_adoption_and_its_launch_line_says_nothing_of_one(self):
        c = self.make_campaign()
        found = self.adopt()
        self.assertIsNone(found["arm"]["config_patch"])
        self.assertNotIn("configuration change", slurp(self.docs))

    def test_an_arm_of_another_model_is_refused(self):
        c = self.make_campaign()
        self.refused(c, r"model_id.*other-model.*%s" % re.escape(self.descriptor["id"]), self.arm_file(model_id="other-model"))

    def test_an_arm_file_that_is_not_an_arm_is_refused(self):
        self.make_campaign()
        with self.assertRaises(adopt.ERRORS):
            self.adopt("m1", os.path.join(self.tmp, "no-such-arm.json"))
        write(os.path.join(self.tmp, "bad.json"), '{"name": "x"}')
        with self.assertRaises(adopt.ERRORS):
            self.adopt("m1", os.path.join(self.tmp, "bad.json"))
        self.assertEqual(self.posts, [])

    def test_adopt_refuses_when_the_record_file_was_already_dirty(self):
        c = self.make_campaign()
        dirty = DOCS + "\nUser's unfinished note.\n"
        write(self.docs, dirty)
        self.refused(c, r"docs/amd-rdna3\.md has uncommitted changes", docs=dirty)
        self.assertEqual(self.status(), [" M docs/amd-rdna3.md"])

    def test_a_record_file_that_is_staged_is_dirty_too(self):
        c = self.make_campaign()
        staged = DOCS + "\nStaged.\n"
        write(self.docs, staged)
        self.git("add", "docs/amd-rdna3.md")
        self.refused(c, r"uncommitted changes", docs=staged)

    def test_adopt_refuses_before_the_earlier_phases_are_closed(self):
        c = Campaign.create(paths.campaign_root(), self.descriptor["path"], "Q3_K_XL", 4096, "m1")
        before = self.commits()
        with self.assertRaisesRegex(CampaignError, "intake has no decision"):
            self.adopt()
        c.start_phase("intake")
        with self.assertRaisesRegex(CampaignError, "intake has no decision \\(running\\)"):
            self.adopt()
        self.assert_nothing_adopted(c, before)

    def test_adopt_refuses_while_the_last_phase_before_it_has_no_decision(self):
        c = Campaign.create(paths.campaign_root(), self.descriptor["path"], "Q3_K_XL", 4096, "m1")
        for name in campaign.PHASES[:-2]:
            c.skip(name, "x")
        c.start_phase("numerics")
        with self.assertRaisesRegex(CampaignError, "numerics has no decision \\(running\\)"):
            self.adopt()
        self.assertEqual(self.posts, [])

    def test_a_phase_that_is_done_is_refused(self):
        self.make_campaign()
        self.adopt()
        with self.assertRaisesRegex(CampaignError, "adopt is done"):
            self.adopt()

    def test_adopt_refuses_an_intake_that_is_skipped(self):
        c = Campaign.create(paths.campaign_root(), self.descriptor["path"], "Q3_K_XL", 4096, "m1")
        for name in campaign.PHASES[:-1]:
            c.skip(name, "x")
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, "intake is skipped"):
            self.adopt()
        self.assert_nothing_adopted(c, before)

    def test_a_model_that_is_not_registered_is_refused(self):
        c = self.make_campaign()
        firemine_registry.Registry(self.data_dir).remove(self.descriptor["id"])
        self.refused(c, r"is not registered")

    def test_no_series_that_judged_the_arm_is_refused(self):
        c = self.make_campaign(series=False)
        self.refused(c, r"no finished A-B-B-A series.*best.*scripts/overgear confirm m1")

    def test_a_series_without_a_result_is_not_one_that_judged_the_arm(self):
        c = self.make_campaign()
        os.unlink(os.path.join(c.dir, "series", "c1", "RESULT.json"))
        self.refused(c, r"no finished A-B-B-A series")

    def test_a_series_of_the_same_name_with_another_arm_is_refused(self):
        """The arm file was edited after the confirm (another drafter): the series says nothing of it."""
        c = self.make_campaign()
        self.refused(c, r"c1.*differ.*arm file.*options", self.arm_file(options={"max_context": 4096, "drafter": "dflash2"}))

    def test_a_series_that_judged_nothing_evaluated_is_refused(self):
        c = self.make_campaign(series=False)
        none = {"word": "not evaluated (arm best1 failed)", "target": None, "reached": None, "old": {"base1": None, "base2": None}, "new": {"best1": None, "best2": None}}
        self.make_series(c, cells={"u2": none, "w2": none})
        self.refused(c, r"no workload.*evaluated")

    def test_a_confirmed_arm_that_the_decision_rule_does_not_keep_is_refused_and_nothing_is_written(self):
        """PROCEDURE.md, the decision rule of a campaign: a change is kept only when the verdict is `faster` on a primary workload (`u2` or `u5`) and no other compared workload is `slower`.
        `adopt` read the series' figures and never its words: exams-e1-inkling's `exam-strata-q8h-dense-port-2` was `u2` +4.6 % faster, `u5` -37.7 % and `w4` -11.8 % slower, and kept."""
        same = {"best1": [100.2, 101.0, 99.4], "best2": [100.6, 100.0, 99.6]}
        slower = {"best1": [70.0, 71.0, 69.0], "best2": [70.5, 70.0, 69.5]}
        faster = cell(OLD_RUNS, NEW_RUNS)
        c = self.make_campaign(series=False)
        for cells, pattern in (({"u2": faster, "u5": cell(OLD_RUNS, slower)}, r"the series says slower on u5"),
                               ({"u2": faster, "u5": cell(OLD_RUNS, same), "w4": cell(OLD_RUNS, slower)}, r"the series says slower on w4"),
                               ({"u2": cell(OLD_RUNS, same), "u5": cell(OLD_RUNS, same), "w2": faster}, r"the series says faster on w2 alone, which is no primary workload \(u2 and u5 are\) and no prompt reading \(a `\.read` cell\): .*w2: faster"),
                               ({"u2": cell(OLD_RUNS, same), "u5": cell(OLD_RUNS, same)}, r"the series says faster on no workload \(u2: no difference measured, u5: no difference measured\)")):
            with self.subTest(pattern=pattern):
                self.make_series(c, cells=cells)
                self.refused(c, r"series c1 is an A-B-B-A that judged arm best as its new side, and it does not keep the arm under the decision rule of the campaign \(overgear/docs/procedure/08-confirm\.md: .*\): %s; .*baseline" % pattern)
                shutil.rmtree(os.path.join(c.dir, "series", "c1"))

    def test_a_confirmed_arm_that_the_decision_rule_keeps_is_adopted_whatever_else_is_not_slower(self):
        """`faster` on one primary, `no difference measured` on the other and on a long prompt, `not evaluated` on a third: kept."""
        same = {"best1": [100.2, 101.0, 99.4], "best2": [100.6, 100.0, 99.6]}
        c = self.make_campaign(series=False)
        self.make_series(c, cells={"u2": cell(OLD_RUNS, NEW_RUNS), "u5": cell(OLD_RUNS, same), "w4": cell(OLD_RUNS, same),
                                   "cc": {"word": "not evaluated (arm best1 failed)", "target": None, "reached": None, "old": {"base1": None, "base2": None}, "new": {"best1": None, "best2": None}}})
        self.assertEqual(self.adopt()["arm"]["name"], "best")

    def test_quality_that_is_done_without_its_report_is_refused(self):
        c = self.make_campaign()
        os.unlink(os.path.join(c.dir, "quality", "QUALITY.json"))
        self.refused(c, r"QUALITY\.json")

    def test_numerics_that_is_done_without_its_report_is_refused(self):
        c = self.make_campaign()
        os.unlink(os.path.join(c.dir, "numerics", "NUMERICS.json"))
        self.refused(c, r"NUMERICS\.json")

    def test_numerics_that_did_not_gate_the_arm_is_refused(self):
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "numerics", "NUMERICS.json"), self.numerics_doc(arm="another"))
        self.refused(c, r"does not gate.*best.*another")

    def test_a_repo_file_that_is_not_there_is_refused(self):
        c = self.make_campaign()
        c.add_repo_file(VOCAB)
        self.refused(c, r"firemine/mtp_vocab/gpt2-qwen4-1000\.txt.*is not a file")

    def test_a_record_file_without_the_anchor_is_refused(self):
        c = self.make_campaign()
        no_anchor = DOCS.replace(ANCHOR, "## Something else")
        write(self.docs, no_anchor)
        self.git("commit", "-q", "-am", "rename")
        self.refused(c, r"anchor.*What would make the models faster here", docs=no_anchor)

    def test_a_heading_that_exists_already_is_refused(self):
        c = self.make_campaign()
        heading = "## %s installed by overgear (2026-12-15)" % self.name
        twice = DOCS.replace(ANCHOR, heading + "\n\nrecord\n\n" + ANCHOR)
        write(self.docs, twice)
        self.git("commit", "-q", "-am", "record")
        self.refused(c, r"already has the record", docs=twice)

    def test_a_directory_that_is_not_a_repository_is_refused(self):
        self.make_campaign()
        with self.assertRaisesRegex(adopt.AdoptError, "not a git repository"):
            adopt.adopt("m1", self.arm_file(), self.config, repo=os.path.join(self.tmp, "models"), note=lambda text: None)
        self.assertEqual(self.posts, [])
        self.assertIsNone(self.start_of_model())


class FailureTest(AdoptBase):
    def adopt_fails(self, pattern: str, exception=adopt.AdoptError) -> None:
        with self.assertRaisesRegex(exception, pattern):
            self.adopt()

    def test_a_refusal_of_the_launcher_leaves_everything_as_it_was(self):
        c = self.make_campaign()
        self.refusal = (409, {"error": {"code": "engine_busy", "message": "an engine is running; stop it first"}})
        before = self.commits()
        self.adopt_fails(r"engine_busy.*an engine is running.*stop", launcher.LauncherError)
        self.assert_rolled_back(c, before)

    def test_the_engine_that_runs_is_named_in_the_refusal(self):
        """The refusal gives the one shell call that works for a driver whose own model runs at the launcher: the stop and the adoption with no request of the driver between them. The engine may be at a picture of the user's, which that
        call would end."""
        self.make_campaign()
        self.engine_states = ["ready"]
        arm = self.arm_file()
        with self.assertRaises(adopt.AdoptError) as caught:
            self.adopt(arm=arm)
        self.assertRegex(str(caught.exception), "^brain-q8 is loaded, or loading: an engine runs at the launcher")
        self.assertIn("`scripts/firemine stop && scripts/overgear adopt m1 --arm %s`" % arm, str(caught.exception))
        self.assertIn("one shell call", str(caught.exception))
        self.assertIn("(the stop also ends a picture, a clip or a benchmark that the engine is at: wait for the end of that first)", str(caught.exception))

    def test_an_engine_that_is_stopping_is_waited_for_before_the_calibration(self):
        """`scripts/firemine stop` answers with the engine `stopping`, and the launcher refuses a calibration meanwhile: the adoption typed right after it, in the same call, looks
        at the engine until it is down and only then asks for the calibration, and says that it waits once."""
        self.make_campaign()
        self.engine_states = ["stopping", "stopping", "stopped"]
        found = self.adopt()
        self.assertTrue(found["commit"])
        self.assertEqual(self.fake.calls[:6], ["/api/status"] * 4 + ["/api/gpu/reserve", "/api/calibrate"])
        self.assertEqual(self.engine_states, ["stopped"])
        self.assertEqual(self.notes.count("the launcher's engine is stopping: waiting for it to be down"), 1)

    def test_an_engine_that_is_running_is_not_waited_for_and_not_stopped(self):
        """The stop is the driver's, in the same shell call: an engine that is `ready` or `starting` is refused at once, before the launcher is asked for the card, which would stop it."""
        c = self.make_campaign()
        before = self.commits()
        for state in ("ready", "starting"):
            with self.subTest(state=state):
                self.fake.calls.clear()
                self.engine_states = [state]
                self.adopt_fails("one shell call")
                self.assertEqual(self.fake.calls, ["/api/status"] * 3)  # is a calibration running, is the engine stopping, does one run
                self.assertNotIn("waiting for it", " ".join(self.notes))
                self.assert_rolled_back(c, before)

    def test_an_engine_that_stays_stopping_ends_the_adoption_and_puts_everything_back(self):
        c = self.make_campaign()
        self.engine_states = ["stopping"]
        before = self.commits()
        with mock.patch.object(launcher, "STOP_WAIT_S", 0.05):
            self.adopt_fails(r"engine_timeout|still stopping", launcher.LauncherError)
        self.assertNotIn("/api/calibrate", self.fake.calls)
        self.assert_nothing_adopted(c, before)  # the wait is before the start is planned: nothing was written yet, the phase is pending

    def test_a_calibration_that_a_killed_adoption_left_to_the_launcher_is_waited_for(self):
        """The launcher goes on with it and refuses another one meanwhile, and the start is planned with the memory that is free once its engine is gone."""
        self.make_campaign()
        self.calibrating = 2
        found = self.adopt()
        self.assertTrue(found["commit"])
        self.assertEqual(self.planned[0][2], ["/api/status"] * 4)  # two that say so, the one that no longer does, and whether the engine is stopping
        self.assertEqual(self.notes.count("the launcher is at a calibration that began earlier: waiting for it to end"), 1)

    def test_the_start_that_was_there_before_stays(self):
        c = self.make_campaign()
        previous = {"engine": "llama-hip", "options": {"max_context": 4096}}
        firemine_registry.Registry(self.data_dir).set_start(self.descriptor["id"], previous)
        self.refusal = (409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: series"}})
        before = self.commits()
        self.adopt_fails("gpu_reserved", launcher.LauncherError)
        self.assert_rolled_back(c, before, previous)

    def test_a_start_that_fails_its_calibration_never_gets_to_the_registry(self):
        c = self.make_campaign(series=False)
        patch = {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}
        self.make_series(c, config_patch=patch)
        previous = {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": {"llama": {"llama-vulkan": {"extra_args": ["--poll", "0"]}}}}
        firemine_registry.Registry(self.data_dir).set_start(self.descriptor["id"], previous)
        self.job = {**self.job, "engines": [{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": "out of memory"}]}
        before = self.commits()
        with mock.patch.object(firemine_registry.Registry, "set_start", side_effect=AssertionError("the registry was written")):
            with self.assertRaisesRegex(adopt.AdoptError, r"llama-vulkan could not be measured with the adopted options \(\{.*\} and the configuration change %s\): out of memory" % re.escape(json.dumps(patch))):
                self.adopt(arm=self.arm_file(config_patch=patch))
        self.assertEqual([(body["start"]["config_patch"], start) for body, _, start in self.posts], [(patch, previous)])  # what was tried, and what the registry had: nothing is measured again
        self.assert_rolled_back(c, before, previous)

    def test_a_calibration_that_failed_leaves_everything_as_it_was(self):
        c = self.make_campaign()
        self.job = {**self.job, "state": "failed", "error": "stopped before every engine was measured", "engines": [], "choice": None}
        before = self.commits()
        self.adopt_fails("stopped before every engine was measured", launcher.LauncherError)
        self.assert_rolled_back(c, before)
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "CALIBRATION.json")), self.job)  # a job that ended failed is kept as a finished one is

    def test_a_calibration_is_hours_of_the_campaign_also_when_the_adoption_fails(self):
        """A person may adopt by hand, with no job that says whose hold it is."""
        self.make_campaign()
        self.job["engines"] = [{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": "out of memory"}]
        with mock.patch("sys.argv", ["__main__.py", "adopt", "m1", "--arm", "B.json"]):
            self.adopt_fails("could not be measured with the adopted options")
        self.assertEqual(len(self.posts), 1)
        found = Campaign.open(paths.campaign_root(), "m1").state["hours"]
        self.assertEqual([(entry["phase"], entry["part"], entry["step"], entry["job"]) for entry in found], [("adopt", "-", "overgear adopt m1 --arm B.json", None)])

    def test_an_adopted_engine_that_the_launcher_could_not_start_is_refused(self):
        c = self.make_campaign()
        self.job["engines"] = [{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": "bad_options: a drafter that cannot run"}]
        before = self.commits()
        self.adopt_fails(r"llama-vulkan.*could not be measured with the adopted options.*bad_options: a drafter that cannot run")
        self.assert_rolled_back(c, before)
        self.assertEqual(len(self.posts), 1)  # the launcher recorded nothing of an engine that failed with a start it was given: there is nothing to measure again

    def test_a_job_with_no_step_for_the_adopted_engine_is_refused(self):
        """The launcher measures only the engine that was asked for, and one it does not list was not measured with the adopted options: nothing is recorded or committed."""
        c = self.make_campaign()
        other = {"engine": "llama-hip", "state": "measured", "decode_tok_s": 90.0, "error": None}
        for engines in ([], [other]):
            with self.subTest(engines=[step["engine"] for step in engines]):
                self.job = {**self.job, "engines": engines, "choice": "llama-hip" if engines else None}
                before = self.commits()
                self.adopt_fails(r"calibration has no step for llama-vulkan.*did not measure the engine with the adopted options.*max_context")
                self.assert_rolled_back(c, before)
                self.assertEqual(read_json(os.path.join(c.dir, "adopt", "CALIBRATION.json")), self.job)

    def test_an_adopted_engine_that_the_job_does_not_show_as_measured_is_refused(self):
        c = self.make_campaign()
        for state, speed in (("pending", None), ("loading", None), ("measuring", None), ("measured", None), ("loading", 50.0)):  # the last: a speed does not make a step measured
            with self.subTest(state=state, speed=speed):
                self.job["engines"] = [{"engine": "llama-vulkan", "state": state, "decode_tok_s": speed, "error": None}]
                before = self.commits()
                self.adopt_fails(r"llama-vulkan could not be measured with the adopted options.*its step is %s, with no reason given" % state)
                self.assert_rolled_back(c, before)

    def test_a_measurement_of_another_start_is_not_the_calibration_of_the_adopted_one(self):
        """The `quick` records of a model on an engine lie side by side in bench.json: the launcher writes in one of a start it was given which start that was."""
        c = self.make_campaign()
        for named in (None, {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": None}):  # the model's own start, and another one
            with self.subTest(start=named):
                self.quick = {"start": named}
                before = self.commits()
                self.adopt_fails(r"has no `quick` record of %s on llama-vulkan written by the calibration for the adopted start" % re.escape(self.descriptor["id"]))
                self.assert_rolled_back(c, before)

    def test_a_launcher_that_runs_the_code_from_before_this_one_is_said_with_its_restart(self):
        """It takes `start` for whether to start the engine that is chosen, and answers that an object is no answer to that."""
        c = self.make_campaign()
        self.refusal = (400, {"error": {"code": "bad_request", "message": 'send {"model_id": str, "start"?: bool}'}})
        before = self.commits()
        self.adopt_fails(r"400 bad_request: send .*`systemctl --user restart firemine-serve` \(with its engine stopped\), then adopt again")
        self.assert_rolled_back(c, before)

    def test_a_calibration_that_a_card_that_does_not_answer_ended_left_no_record_to_undo(self):
        """The launcher writes no engine down as failed for it, and would refuse a second one until the PC is restarted: the rollback said that it had, and asked for that one."""
        c = self.make_campaign()
        self.job = {**self.job, "state": "failed", "engines": [{"engine": "llama-vulkan", "state": "failed", "decode_tok_s": None, "error": CARD_STUCK}], "choice": None, "error": CARD_STUCK}
        before = self.commits()
        self.adopt_fails("calibration_failed.*" + re.escape(CARD_STUCK), launcher.LauncherError)
        self.assert_rolled_back(c, before)
        self.assertEqual(len(self.posts), 1)
        self.assertNotIn("as failed", "\n".join(self.notes))

    def test_the_record_names_the_engine_of_a_plain_start_next_to_the_launchers_choice(self):
        """The launcher's own choice (the matrix's, made from what it measured) can be another engine; a start of the model that names none is the adopted one."""
        self.make_campaign()
        self.job["choice"] = "llama-hip"
        self.adopt()
        record = slurp(self.docs)
        self.assertIn("starts `llama-vulkan`; the launcher's own choice of engine, which that start does not use, is `llama-hip`.", record)

    def test_a_launcher_with_no_choice_is_said_so_in_the_record(self):
        self.make_campaign()
        self.job["choice"] = None
        self.adopt()
        self.assertIn("which that start does not use, is none.", slurp(self.docs))

    def test_a_launcher_that_is_not_there_leaves_everything_as_it_was(self):
        c = self.make_campaign()
        self.fake.close()
        before = self.commits()
        self.adopt_fails("not_reachable|does not answer", launcher.LauncherError)
        self.assert_rolled_back(c, before)

    def test_a_commit_that_fails_leaves_the_file_and_the_start_as_they_were(self):
        c = self.make_campaign()
        previous = {"engine": "llama-hip", "options": {"max_context": 4096}}
        write(os.path.join(self.repo, ".gitignore"), "ignored.txt\n")
        self.git("add", ".gitignore")
        self.git("commit", "-q", "-m", "ignore")
        write(os.path.join(self.repo, "ignored.txt"), "x\n")
        c.add_repo_file("ignored.txt")  # `git add` refuses a path that is ignored
        before = self.commits()
        for start in (None, previous):
            with self.subTest(start=start):
                firemine_registry.Registry(self.data_dir).set_start(self.descriptor["id"], start)
                self.adopt_fails("git add failed")
                self.assert_rolled_back(c, before, start)
                self.assertEqual(slurp(os.path.join(self.repo, "ignored.txt")), "x\n")  # the campaign's own file, which the adoption did not write

    def test_what_git_writes_is_on_the_disk_when_the_commit_is_said(self):
        """git leaves its objects to the file system, which writes them out within half a minute: the load that comes after the commit can take the machine off with the commit named and its objects empty."""
        self.make_campaign()
        run, said = trees.run_exact, []

        def watched(argv, *args, **kwargs):
            said.append(argv)
            return run(argv, *args, **kwargs)

        with mock.patch.object(trees, "run_exact", watched):
            self.adopt()
        for word in ("add", "commit"):
            with self.subTest(git=word):
                (argv,) = (argv for argv in said if word in argv)
                self.assertIn("core.fsync=all", argv[:argv.index(word)])

    def test_a_record_file_that_the_owner_changed_during_the_calibration_is_not_written_over(self):
        c = self.make_campaign()
        edited = DOCS + "\nUser's note, written while the calibration ran.\n"
        self.on_calibrate = lambda: write(self.docs, edited)
        before = self.commits()
        self.adopt_fails(r"%s changed while the launcher calibrated" % re.escape("docs/amd-rdna3.md"))
        self.assertEqual(slurp(self.docs), edited)  # the user's text, not ours and not the old one
        self.assertEqual(self.commits(), before)
        self.assertIsNone(self.start_of_model())
        self.assertEqual(self.status(), [" M docs/amd-rdna3.md"])
        del c

    def test_a_run_again_after_a_failure_adopts(self):
        c = self.make_campaign()
        self.engine_states = ["ready"]
        with self.assertRaises(adopt.AdoptError):
            self.adopt()
        self.engine_states = None
        found = self.adopt()
        self.assertTrue(found["commit"])
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["status"], "done")
        self.assertEqual(slurp(self.docs).count("installed by overgear"), 1)
        del c


class HoldTest(AdoptBase):
    """The launcher ends the calibration with its engine stopped and the start that the model had still in the registry. A request that names the model is let in at that moment, unless the launcher is held: it then waits, and finds
    the start that was adopted."""

    def setUp(self):
        super().setUp()
        self.c = self.make_campaign()
        firemine_registry.Registry(self.data_dir).set_start(self.descriptor["id"], self.OLD)

    NOT_LOADED = "%s: %s is not loaded now, and a request that names %s starts it with the start that was adopted"

    def dropped(self):
        """In the block, the launcher drops the reservation when the registry has the start and that was checked: the request that waited is let in while the adoption is still being written."""
        commit = adopt._commit

        def later(*args):
            self.held = None
            self.let_in()
            return commit(*args)

        return mock.patch.object(adopt, "_commit", side_effect=later)

    def test_a_request_that_waits_for_the_model_is_served_with_the_adopted_start(self):
        """It came during the calibration. With nothing that held the launcher it got in when the job had ended and before the registry was written, so the engine that `adopt` found running had the old start; and it said that the model
        was not loaded, and that the next request would start it with the new one."""
        self.waits, self.loading = self.descriptor["id"], 5
        self.adopt()
        self.assertEqual((self.loaded, self.start_of_model()), (self.NEW, self.NEW))
        self.assertEqual((len(self.starts), self.loading), (1, -1))  # one start, which is waited for: the first look that said ready was the last one
        self.assertIn("the launcher serves %s with the start that was adopted" % self.descriptor["id"], self.notes)

    def test_another_model_that_a_request_waits_for_takes_the_place_of_the_adopted_one(self):
        """The launcher stops the load that `adopt` asked for: the request does not wait for it, and it is not refused."""
        self.waits = "brain-q8"
        self.adopt()
        self.assertEqual((self.served, len(self.starts)), ("brain-q8", 1))
        self.assertIn(self.NOT_LOADED % (("launcher answered 200 engine_changed: the launcher serves brain-q8, not %s: another start took the engine's place" % self.descriptor["id"],) + (self.descriptor["id"],) * 2), self.notes)

    def test_the_launcher_is_held_from_before_the_calibration_until_it_has_begun_the_model(self):
        """The end of the hold lets a load begin, which takes the card from idle: everything is written by then. A request that is let in finds the model that loads: one that found the card free began to plan its own start, and was refused
        (409 `engine_busy`) when this one came first."""
        self.adopt()
        self.assertEqual(self.holds, [{"by": "overgear", "reason": "adopt of m1", "ttl_s": 120, "pid": os.getpid()}])
        self.assertEqual(self.released, [(self.NEW, "done", False)])
        self.assertEqual([path for path in self.fake.calls if path != "/api/status"],
                         ["/api/gpu/reserve", "/api/calibrate", "/api/calibrate/job", "/api/gpu/renew", "/api/media/jobs", "/api/gpu/renew", "/api/engine/start", "/api/gpu/release"])

    def test_a_hold_that_the_launcher_dropped_once_the_start_was_written_is_no_failure(self):
        """The start of the model is then anybody's, and the id that stands for nothing would be refused (404): a request may have had the model started, with the start that was adopted, or another one."""
        model, plain = self.descriptor["id"], {"model_id": self.descriptor["id"], "options": {}}
        serves = "the launcher serves %s with the start that was adopted" % model
        for waits, loading, starts, said in ((None, 0, [(plain, self.NEW, "done")], serves), (model, 5, [], serves), ("brain-q8", 0, [], self.NOT_LOADED % ("the launcher is at something else", model, model))):
            with self.subTest(a_request_waits_for=waits):
                shutil.rmtree(self.c.dir)
                self.make_campaign()
                firemine_registry.Registry(self.data_dir).set_start(model, self.OLD)
                self.waits, self.loading, self.served, self.starts = waits, loading, None, []
                with self.dropped():
                    self.adopt()
                self.assertEqual((self.starts, self.phase(), self.start_of_model()), (starts, "done", self.NEW))
                self.assertEqual((self.released, self.loading), ([], -1))  # nothing is left to let go, and the first look that said ready was the last one
                self.assertIn(said, self.notes)
                self.git("reset", "-q", "--hard", "HEAD~1")  # the next one adopts the same start on the same day

    def test_what_an_adoption_that_failed_wrote_is_taken_back_under_the_hold(self):
        """A request that got in before would load a start that nothing adopted."""
        self.waits = self.descriptor["id"]
        with mock.patch.object(adopt, "_commit", side_effect=adopt.AdoptError("git commit failed")), self.assertRaisesRegex(adopt.AdoptError, "git commit failed"):
            self.adopt()
        self.assertEqual((self.released, self.loaded), ([(self.OLD, "running", False)], self.OLD))

    def test_a_hold_that_the_launcher_dropped_is_no_adoption(self):
        """Nothing kept a request from the model since then: what the launcher serves may have the old start."""
        before = self.commits()
        self.on_calibrate = lambda: setattr(self, "held", None)
        with self.assertRaisesRegex(launcher.LauncherError, "409 reservation_lost"):
            self.adopt()
        self.assert_rolled_back(self.c, before, self.OLD)
        self.assertNotIn("/api/gpu/release", self.fake.calls)


class LauncherTest(AdoptBase):
    """The same with the launcher's own code, whose engine is the fake one: who waits, who is let in and what is loaded is the launcher's doing."""

    OLD = {"engine": "llama-vulkan", "options": {"max_context": 2048}, "config_patch": None}

    def serve(self, api_key: str | None = None) -> None:
        self.config = LOAD_CONFIG({"data_dir": self.data_dir, "state_dir": os.path.join(self.tmp, "state"), "models_dir": self.models, "port": 0}, env={}, file_path=os.path.join(self.tmp, "none.json"))
        self.supervisor = supervisor.Supervisor(self.config["state_dir"], helpers.patient(20), 2, 0.1)
        self.app = httpd.App(self.config, Registry(self.data_dir), benchdb.BenchDB(self.data_dir), self.supervisor,
                             {"llama-vulkan": helpers.llama_adapter(self.tmp, "--fake-chunks", "3", "--fake-chunk-delay-s", "0.05")}, fixtures.fake_hardware)
        self.app.log_stream = io.StringIO()
        server = httpd.make_server(self.app, "127.0.0.1", 0)
        self.config["port"] = server.server_address[1]
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        for end in (server.server_close, server.shutdown, lambda: self.supervisor.stop(wait=True), self.app.remote.stop):
            self.addCleanup(end)
        for module, name in ((launcher, "CALIBRATE_POLL_S"), (launcher, "LOAD_POLL_S"), (httpd, "GPU_WAIT_POLL_S")):
            patch = mock.patch.object(module, name, 0.01)
            patch.start()
            self.addCleanup(patch.stop)
        self.fake = mock.Mock(calls=[])
        entry = self.app.registry.get(self.descriptor["id"])
        plan = self.app.start_plan(entry, self.NEW["engine"], self.NEW["options"], fixtures.fake_hardware())
        launch = plan["adapter"].build_launch(entry, plan["config"], 18110)
        self.start.update(options=plan["config"], argv=adopt._words(launch.argv, {}), env_set=launch.env_set)

    def context(self) -> str:
        argv = self.supervisor.status()["argv"]
        return argv[argv.index("-c") + 1]

    def ask(self, model_id: str, answers: list) -> None:
        """A `/v1` request that names the model, as the model that drives a session gets one: the status of the answer with the model that gave it and the context of its engine, or with the code of the refusal."""
        body = {"model": model_id, "messages": [{"role": "user", "content": "."}], "max_tokens": 1}
        request = urllib.request.Request(launcher.launcher_url(self.config) + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=helpers.patient(20)) as response:
                response.read()
                answers.append((response.status, self.supervisor.status()["model_id"], self.context()))
        except urllib.error.HTTPError as refusal:
            with refusal:
                answers.append((refusal.code, json.loads(refusal.read())["error"]["code"]))

    def adopt_with_a_request_for(self, model_id: str) -> list:
        """`adopt`, and a request that names `model_id` and comes when the calibration has ended, before anything is written: its answer."""
        answers, looks, step = [], [], adopt._adopted_step
        request = threading.Thread(target=self.ask, args=(model_id, answers), daemon=True)

        def between(job, start):  # the first thing that `adopt` does with the job that has ended
            self.assertEqual((job["state"], self.supervisor.status()["state"], self.start_of_model()), ("done", "stopped", self.OLD))
            busy = self.app._gpu_busy
            self.app._gpu_busy = lambda: looks.append(busy()) or looks[-1]
            request.start()
            # it has looked at the card twice, so it waits; or it was let in, and the engine starts
            self.assertTrue(helpers.wait_until(lambda: len(looks) > 1 or self.supervisor.status()["state"] != "stopped", interval=0.01))
            return step(job, start)

        with mock.patch.object(adopt, "_adopted_step", side_effect=between):
            self.adopt()
        request.join(helpers.patient(20))
        return answers

    @contextlib.contextmanager
    def the_request_gets_in_first(self):
        """In the block, the hold ends for `adopt` when the request that waited is in already, and what that request plans is ready when another engine than the calibration's has begun: a plan takes some 20 ms, in which the start of `adopt`
        came in between now and then. Yields the models whose engines were begun, in order."""
        release, load, plan, begin = self.app.release_gpu, self.app._load_model, self.app.resolve_start, self.supervisor.start
        loading, begun = [], []

        def released(reservation):
            release(reservation)
            helpers.wait_until(lambda: loading, interval=0.01)

        def loads(*args):
            loading.append(threading.get_ident())
            return load(*args)

        def planned(*args, **kwargs):
            found = plan(*args, **kwargs)
            if threading.get_ident() in loading:
                helpers.wait_until(lambda: len(begun) > 1, interval=0.01)
            return found

        def begins(*args, **kwargs):
            status = begin(*args, **kwargs)
            begun.append(status["model_id"])
            return status

        with mock.patch.object(self.app, "release_gpu", released), mock.patch.object(self.app, "_load_model", loads), mock.patch.object(self.app, "resolve_start", planned), \
                mock.patch.object(self.supervisor, "start", begins):
            yield begun

    def test_a_request_between_the_end_of_the_calibration_and_the_write_of_the_registry_is_served_with_the_adopted_start(self):
        self.make_campaign()
        model = self.descriptor["id"]
        self.app.registry.set_start(model, self.OLD)
        self.assertEqual(self.adopt_with_a_request_for(model), [(200, model, "4096")])
        self.assertEqual((self.context(), self.start_of_model()), ("4096", self.NEW))
        self.assertIn("the launcher serves %s with the start that was adopted" % model, self.notes)

    def test_a_request_that_waited_for_the_end_of_the_hold_is_not_told_that_an_engine_is_starting(self):
        """It is let in at the moment that `adopt` has the model started. The two came at the same time now and then, and the client that had waited for the whole adoption was answered 409 `engine_busy`."""
        self.make_campaign()
        model = self.descriptor["id"]
        self.app.registry.set_start(model, self.OLD)
        with self.the_request_gets_in_first() as begun:
            self.assertEqual(self.adopt_with_a_request_for(model), [(200, model, "4096")])
        self.assertEqual(begun, [model] * 2)  # the calibration's and the one that `adopt` asked for: the request had none of its own to begin
        self.assertIn("the launcher serves %s with the start that was adopted" % model, self.notes)

    def test_a_request_for_another_model_that_waited_for_the_end_of_the_hold_gets_it(self):
        self.make_campaign()
        self.app.registry.set_start(self.descriptor["id"], self.OLD)
        other = self.app.registry.describe(fixtures.small_gguf(self.models))
        self.app.registry.add(other)
        with self.the_request_gets_in_first() as begun:
            (answer,) = self.adopt_with_a_request_for(other["id"])
        self.assertEqual((answer[:2], begun), ((200, other["id"]), [self.descriptor["id"]] * 2 + [other["id"]]))
        self.assertEqual((self.phase(), self.start_of_model()), ("done", self.NEW))  # what is said of the adopted model depends on which of the two engines was ready first (HoldTest has both orders)

    def test_pictures_that_wait_in_the_queue_go_before_the_model(self):
        """The launcher takes a start beside them from the holder of its reservation alone, which would have the card when their turn comes. A queue that waits for its user has no turn, and keeps no model out (`MediaJobs.busy_model`)."""
        self.make_campaign()
        model, media, step = self.descriptor["id"], self.app.media, adopt._adopted_step
        clip = self.app.registry.describe(wan_set(os.path.join(self.models, "wan")))
        self.app.registry.add(clip)
        self.addCleanup(media.close)
        url, waiting = launcher.launcher_url(self.config), []

        def sent(job, start):  # while the adoption holds the launcher: the queue begins nothing
            for hold in (None, mediajobs._owner_hold("interrupted", "the launcher was stopped while a job ran")):
                media.submit(clip["id"], {"prompt": "a fox"})
                media._held = hold
                waiting.append((adopt._pictures_wait(url, None), media.busy_model()))
            media._held = None
            return step(job, start)

        self.assertFalse(adopt._pictures_wait(url, None))
        with mock.patch.object(mediajobs, "RESERVE_GRACE_S", 3600.0), mock.patch.object(adopt, "_adopted_step", side_effect=sent):
            self.adopt()
            self.assertEqual((self.supervisor.status()["state"], self.app.gpu_reservation(), len(media.overview()["queue"])), ("stopped", None, 2))
        self.assertEqual(waiting, [(True, clip["id"]), (False, None)])
        self.assertEqual((self.phase(), self.start_of_model()), ("done", self.NEW))
        self.assertEqual(self.notes[-4:-2], [launcher.RELEASED, "pictures or clips wait in the launcher's queue, and they go first: %s is not loaded now, and a request that names %s starts it with the start that was adopted"
                                             % (model, model)])


class CutBase(AdoptBase):
    """The disk as an adoption that is cut leaves it, for the campaign `self.c`."""

    BUSY = (409, {"error": {"code": "gpu_reserved", "message": "the GPU is reserved by overgear: series"}})

    # the disk at the moment of a cut

    def keep(self, name: str) -> None:
        """Copy everything that an adoption keeps on the disk (the dossier, the launcher's data, the repository) under `name`."""
        for number, place in enumerate((self.c.dir, self.data_dir, self.repo)):
            shutil.copytree(place, os.path.join(self.tmp, "kept", name, str(number)), symlinks=True)

    def put_back(self, name: str) -> None:
        """The disk as `keep` copied it under `name`: what a kill at that moment leaves, whatever the run did afterwards."""
        for number, place in enumerate((self.c.dir, self.data_dir, self.repo)):
            shutil.rmtree(place)
            shutil.copytree(os.path.join(self.tmp, "kept", name, str(number)), place, symlinks=True)
        self.posts, self.starts, self.served = [], [], None

    def cut(self, at=None, name: str = "cut", **adopting) -> None:
        """Leave the disk as an adoption that is cut leaves it: `adopt` runs, the disk is copied at the moment of the cut (`at(keep)` is a context in which that moment calls `keep`; None: when the launcher has got the calibration),
        and the copy is put back over whatever that run did afterwards, its rollback included."""
        cuts = []

        def keep():
            if not cuts:
                self.keep(name)
            cuts.append(name)

        if at is None:
            self.on_calibrate, self.refusal = keep, self.BUSY  # how the rest of that run ends does not matter
        with contextlib.nullcontext() if at is None else at(keep), contextlib.suppress(Exception):
            self.adopt(**adopting)
        self.on_calibrate, self.refusal = lambda: None, None
        self.assertTrue(cuts, "the run did not come to the moment of the cut")
        self.put_back(name)

    @staticmethod
    def around(owner, name: str, after: bool = False, when=lambda *args: True):
        """For `cut`: the moment just before the first call of `owner.name` with arguments that `when` accepts, or just `after` it."""
        real = getattr(owner, name)

        def at(keep):
            def watched(*args, **kwargs):
                here = when(*args)
                if here and not after:
                    keep()
                found = real(*args, **kwargs)
                if here and after:
                    keep()
                return found
            return mock.patch.object(owner, name, watched)

        return at

    def written(self, path: str):
        """For `cut`: just after the file `path` is written."""
        return self.around(fsio, "write_text", after=True, when=lambda where, *_: where == path)

    def git_did(self, word: str, after: bool = True):
        """For `cut`: just after (or before) `git <word>`."""
        return self.around(trees, "run_exact", after=after, when=lambda argv, *_: word in argv)

    @contextlib.contextmanager
    def every_write(self, names: list):
        """In the block, the disk is copied just before each write of the adoption: a file that is put in its place or removed, an entry of the journal, a git command that changes something. `names` gets the name of each copy, in order."""
        def watched(owner, name, what):
            real = getattr(owner, name)

            def call(*args, **kwargs):
                said = what(*args)
                if said:
                    names.append("%02d %s" % (len(names), said))
                    self.keep(names[-1])
                return real(*args, **kwargs)

            return mock.patch.object(owner, name, call)

        def git(argv, *args, **kwargs):
            return next(("git %s" % word for word in argv if word in ("add", "commit", "reset")), None)

        with watched(os, "replace", lambda source, target: "file %s" % os.path.basename(target)), watched(os, "unlink", lambda path, **_: "no %s" % os.path.basename(path)), \
                watched(Campaign, "journal", lambda campaign_, kind, text_: "journal %s" % kind), watched(trees, "run_exact", git):
            yield


class CutTest(CutBase):
    """An adoption that is cut, by a kill or by the PC going off, runs no rollback. What it asks of the launcher takes the card from idle to full load, which is where this PC went off three times on 2026-12-19 and 20: the start that
    the model has meanwhile is the one that it had, and the new one gets to the registry measured. Wherever the cut falls, the next `adopt` brings the adoption to its end with no step by hand: without a commit it takes back what was
    written and makes it again, with the commit it writes what was left to write."""

    ADOPT = "scripts/overgear adopt m1 --arm <arm.json>"

    def setUp(self):
        super().setUp()
        self.c = self.make_campaign()
        self.registry = firemine_registry.Registry(self.data_dir)
        self.registry.set_start(self.descriptor["id"], self.OLD)
        self.previous, self.report = (os.path.join(self.c.dir, "adopt", name) for name in ("PREVIOUS.json", "ADOPT.json"))
        self.argv = ["__main__.py", "adopt", "m1", "--arm", self.arm_file()]
        patch = mock.patch("sys.argv", self.argv)  # the step of the hold is the command line (`series.command_line`)
        patch.start()
        self.addCleanup(patch.stop)

    # what is held after a cut

    def is_measured(self) -> bool:
        """Whether the launcher has a measurement of the new start."""
        return any(record["launch"]["start"] == self.NEW for record in benchdb.BenchDB(self.data_dir).records())

    def next_day(self, arm: str | None = None) -> dict:
        with mock.patch.object(adopt, "_today", return_value="2026-12-16"):
            return self.adopt(arm=arm or self.argv[-1])

    def assert_the_next_run_ends_it(self, before: int) -> dict:
        """`adopt` again, on a later day, brings the adoption to its end with no step by hand: the new start is in the registry, there is one record and one commit more than the `before` of the first run, and a commit that was made already is
        the adoption's, with nothing calibrated again and nothing started. Returns the document of the report."""
        made = self.commits() - before
        self.posts, self.starts = [], []
        found = self.next_day()
        self.assertEqual((self.start_of_model(), self.phase(), os.path.exists(self.previous)), (self.NEW, "done", False))
        self.assertEqual((self.commits(), self.git("rev-parse", "HEAD").strip()), (before + 1, found["commit"]))
        self.assertEqual(re.findall(r"installed by overgear \((.*)\)", slurp(self.docs)), ["2026-12-15" if made else "2026-12-16"])
        self.assertEqual([line for line in self.status() if not line.endswith(".tmp")], [])  # the half of a file whose write was cut is not in its place, and nothing reads it
        self.assertEqual(read_json(self.report), found)
        self.assertEqual(slurp(os.path.join(self.c.dir, "DIARIO.md")).count("commit %s (local, not pushed)" % found["commit"]), 1)
        self.assertEqual((len(self.posts), len(self.starts)), (0, 0) if made else (1, 1))
        self.assertRegex(self.notes[-1], r"^Installato .*, commit %s \(locale, nessun push\)\.$" % found["commit"][:8])
        return found

    def test_a_cut_before_the_calibration_leaves_the_old_start(self):
        before = self.commits()
        self.cut(self.around(launcher, "calibrate"))
        self.assertEqual((self.start_of_model(), self.phase(), sorted(read_json(self.previous))), (self.OLD, "running", ["at", "pid", "pid_start"]))  # only which process adopts: there is nothing to put back
        self.assert_the_next_run_ends_it(before)

    def test_a_cut_during_the_calibration_leaves_the_old_start(self):
        before = self.commits()
        self.cut()
        self.assertEqual((self.start_of_model(), self.phase(), self.is_measured()), (self.OLD, "running", False))
        self.calibrating = 2  # a kill leaves the launcher at it
        self.assert_the_next_run_ends_it(before)

    def test_a_cut_between_the_calibration_and_the_registry_leaves_the_old_start(self):
        before = self.commits()
        self.keep("fresh")
        for point, at in (("the job is written", self.written(os.path.join(self.c.dir, "adopt", "CALIBRATION.json"))), ("the registry is next", self.around(firemine_registry.Registry, "set_start"))):
            with self.subTest(point=point):
                self.put_back("fresh")
                self.cut(at, name=point)
                self.assertEqual((self.start_of_model(), self.phase(), self.is_measured(), slurp(self.docs)), (self.OLD, "running", True, DOCS))
                self.assert_the_next_run_ends_it(before)

    def test_a_cut_between_the_registry_and_the_commit_leaves_the_tested_start(self):
        """And the record and the recipe half written, which the next run takes back before it makes the adoption again."""
        self.learn()
        before = self.commits()
        self.keep("fresh")
        for point, at in (("the registry", self.around(firemine_registry.Registry, "set_start", after=True)), ("the record", self.written(self.docs)), ("the recipe", self.written(self.recipe)), ("git add", self.git_did("add"))):
            with self.subTest(after=point):
                self.put_back("fresh")
                self.cut(at, name=point)
                self.assertEqual((self.start_of_model(), self.phase(), self.is_measured(), self.commits()), (self.NEW, "running", True, before))
                self.assertEqual(read_json(self.previous)["start"], self.OLD)
                self.assert_the_next_run_ends_it(before)
                self.assertEqual(self.posts[0][2], self.OLD)  # the start that the model had was back before the calibration
                self.assertIn("the adoption of m1 was cut (a kill, or the machine went off) before its commit: what it had written in the launcher's registry and in the repository is taken back", self.notes)

    def test_a_cut_between_the_commit_and_the_report_records_nothing_twice(self):
        """The commit is the adoption. The next run made a second record and a second commit when it came on a later day, and was refused for the first ones on the same day."""
        before = self.commits()
        self.keep("fresh")
        whole = self.adopt()  # what an adoption that nothing cut writes
        decided = Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["decision"]
        for point, at in (("git commit", self.git_did("commit")), ("the commit is known", self.around(adopt, "_commit", after=True)), ("the report", self.written(self.report))):
            with self.subTest(after=point):
                self.put_back("fresh")
                self.cut(at, name=point)
                self.assertEqual((self.start_of_model(), self.phase(), self.commits(), os.path.exists(self.report)), (self.NEW, "running", before + 1, point == "the report"))
                found = self.assert_the_next_run_ends_it(before)
                self.assertEqual({**found, "commit": None}, {**whole, "commit": None})
                self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["decision"], decided.replace(whole["commit"], found["commit"]))

    def test_a_cut_at_any_write_leaves_a_start_that_was_measured_and_the_next_run_ends_the_adoption(self):
        self.learn()
        write(os.path.join(self.repo, VOCAB), "a\nb\n")
        self.c.add_repo_file(VOCAB)  # a file of the campaign's, which goes into the commit too
        before, names = self.commits(), []
        with self.every_write(names):
            self.adopt()
        self.assertGreater(len(names), 12)
        for name in names:
            with self.subTest(cut_before=name):
                self.put_back(name)
                self.assertTrue(self.start_of_model() == self.OLD or self.start_of_model() == self.NEW and self.is_measured())
                if self.phase() == "done":  # nothing is left to do
                    self.assertEqual((self.start_of_model(), self.commits(), os.path.exists(self.previous)), (self.NEW, before + 1, False))
                    continue
                self.assert_the_next_run_ends_it(before)
                self.assertEqual(sorted(self.git("show", "--name-only", "--format=", "HEAD").split()), sorted(["docs/amd-rdna3.md", RECIPE, VOCAB]))

    def test_a_cut_at_any_write_of_a_rollback_is_ended_by_the_next_run(self):
        self.learn(OLD_RECIPE)
        before, names, real = self.commits(), [], adopt._git

        def git(repo, *args, **kwargs):
            if args[0] == "commit":
                raise adopt.AdoptError("git commit failed in x: nope")
            return real(repo, *args, **kwargs)

        with self.every_write(names), mock.patch.object(adopt, "_git", git), self.assertRaisesRegex(adopt.AdoptError, "git commit failed"):
            self.adopt()
        self.assertEqual((self.start_of_model(), slurp(self.docs), slurp(self.recipe), self.status()), (self.OLD, DOCS, OLD_RECIPE, []))
        rollback = names[next(index for index, name in enumerate(names) if name.endswith("git add")) + 1:]
        order = ["git reset", "file amd-rdna3.md", "file %s" % os.path.basename(RECIPE), "git reset", "file registry.json", "no PREVIOUS.json"]
        self.assertEqual([name[3:] for name in rollback if name[3:] in order], order)  # and whatever else the launcher's store writes with its file
        for name in rollback:
            with self.subTest(cut_before=name):
                self.put_back(name)
                self.assertIn(self.start_of_model(), (self.OLD, self.NEW))
                self.assert_the_next_run_ends_it(before)

    # the next run

    def test_what_was_written_is_taken_back_also_when_the_next_run_is_refused(self):
        """Before anything can refuse the command: its arm, an earlier phase that is open again, the launcher, the step that the machine went off with."""
        self.learn()
        before = self.commits()
        self.cut(self.around(adopt, "_commit"))
        other = self.arm_file(filename="other.json", model_id="another-model")
        cases = (("the arm", adopt.AdoptError, other, lambda: None),
                 ("an earlier phase", CampaignError, None, lambda: Campaign.open(paths.campaign_root(), "m1").reopen("quality", "its report is an old one")),
                 ("the launcher", launcher.LauncherError, None, lambda: setattr(self, "refusal", self.BUSY)),
                 ("the power-off", powerlog.PowerOffError, None, lambda: self.went_off(series.command_line())))
        for reason, error, arm, prepare in cases:
            with self.subTest(refused_for=reason):
                self.put_back("cut")
                self.assertEqual((self.start_of_model(), self.status()), (self.NEW, [" M docs/amd-rdna3.md", "?? overgear/"]))
                prepare()
                with self.assertRaises(error):
                    self.next_day(arm=arm)
                self.assert_rolled_back(self.c, before, self.OLD)

    def test_a_model_that_had_no_start_has_none_again(self):
        self.registry.set_start(self.descriptor["id"], None)
        before = self.commits()
        self.cut(self.around(adopt, "_commit"))
        self.assertEqual(self.start_of_model(), self.NEW)
        self.refusal = self.BUSY
        with self.assertRaises(launcher.LauncherError):
            self.next_day()
        self.assert_rolled_back(self.c, before, None)

    def test_another_arm_is_refused_once_the_adoption_that_was_cut_is_whole(self):
        self.cut(self.git_did("commit"))
        with self.assertRaisesRegex(CampaignError, "adopt is done"):
            self.next_day(arm=self.arm_file(filename="other.json", options={"max_context": 2048}))
        self.assertEqual((self.phase(), self.start_of_model(), self.posts), ("done", self.NEW, []))
        self.assertEqual(read_json(self.report)["commit"], self.git("rev-parse", "HEAD").strip())

    def test_a_signal_just_after_the_commit_takes_nothing_back(self):
        """`jobs.sigterm_unwinds` makes an exception of a kill, which may come when git has made the commit and `adopt` does not know it yet."""
        before, run, made = self.commits(), trees.run_exact, []

        def killed(argv, *args, **kwargs):
            if made and "rev-parse" in argv:
                raise KeyboardInterrupt
            made.extend(word for word in argv if word == "commit")
            return run(argv, *args, **kwargs)

        with mock.patch.object(trees, "run_exact", killed), self.assertRaises(KeyboardInterrupt):
            self.adopt()
        self.assertEqual((self.commits(), self.start_of_model(), self.phase()), (before + 1, self.NEW, "running"))
        self.assert_the_next_run_ends_it(before)

    def test_an_interrupt_before_the_launcher_has_begun_the_model_takes_nothing_back_and_lets_it_go(self):
        """The adoption is whole by then, and the hold stands."""
        before = self.commits()
        with mock.patch.object(launcher, "start_model", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            self.adopt()
        self.assertEqual((self.commits(), self.start_of_model(), self.phase(), self.status()), (before + 1, self.NEW, "done", []))
        self.assertEqual((self.held, self.released), (None, [(self.NEW, "done", False)]))

    def test_somebodys_work_in_a_file_of_the_adoption_is_not_taken_back_with_it(self):
        before = self.commits()
        self.cut(self.around(adopt, "_commit"))
        theirs = slurp(self.docs) + "\nA note of the user's, written after the power-off.\n"
        write(self.docs, theirs)
        for _ in range(2):  # nothing was changed: the second run says the same
            with self.assertRaisesRegex(adopt.AdoptError, r"docs/amd-rdna3\.md is neither as the last commit has it nor as the adoption wrote it: commit the adoption's files as they are \(docs/amd-rdna3\.md\)"):
                self.next_day()
            self.assertEqual((slurp(self.docs), self.start_of_model(), read_json(self.previous)["start"], self.posts), (theirs, self.NEW, self.OLD, []))
        self.git("commit", "-q", "-m", "docs: the record and a note", "docs/amd-rdna3.md")
        self.assert_the_next_run_ends_it(before)  # that commit is the adoption's
        self.assertEqual(slurp(self.docs), theirs)

    def test_a_start_that_was_changed_after_the_cut_is_left_as_it_is(self):
        """Another campaign of the model adopted meanwhile, or the user wrote a start by hand: what the registry holds is then nobody's leftover."""
        theirs = {"engine": "llama-vulkan", "options": {"max_context": 1024}}
        self.keep("fresh")
        self.cut(self.around(adopt, "_commit"), name="before the commit")
        self.registry.set_start(self.descriptor["id"], theirs)
        self.refusal = self.BUSY
        with self.assertRaises(launcher.LauncherError):
            self.next_day()
        self.assertEqual((self.start_of_model(), slurp(self.docs), os.path.exists(self.previous)), (theirs, DOCS, False))
        self.refusal = None
        self.put_back("fresh")
        self.cut(self.around(adopt, "_commit", after=True), name="after the commit")
        self.registry.set_start(self.descriptor["id"], theirs)
        self.next_day()
        self.assertEqual((self.start_of_model(), self.phase()), (theirs, "done"))
        self.assertIn("the start of %s in the launcher's registry is not the one that was adopted: somebody changed it since, and it is left as it is" % self.descriptor["id"], self.notes)

    # another campaign of the model

    def adopt_m2(self, day: str, **changes) -> dict:
        """Campaign `m2` of the same model adopts the arm of `m1`, with `changes`, on `day`; the engine that it leaves at the launcher is stopped."""
        shutil.rmtree(os.path.join(paths.campaign_root(), "m2"), ignore_errors=True)
        self.make_series(self.make_campaign("m2", series=False), **changes)
        with mock.patch.object(adopt, "_today", return_value=day):
            found = self.adopt("m2", arm=self.arm_file(filename="m2.json", **changes))
        self.served = None
        return found

    def test_the_commit_of_another_campaign_is_not_taken_for_this_ones(self):
        """Two campaigns of a model that are adopted on one day have records with the same heading. The next `adopt` of the one that was cut said that it was adopted, with the other's commit and with a start that no record has."""
        self.keep("fresh")
        for m2, changes in (("with the same start", {}), ("with another start", {"config_patch": {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}})):
            with self.subTest(m2_adopted=m2):
                self.put_back("fresh")
                self.cut(self.around(firemine_registry.Registry, "set_start", after=True), name=m2)
                theirs = self.adopt_m2("2026-12-15", **changes)
                record = slurp(self.docs)
                with self.assertRaisesRegex(adopt.AdoptError, "already has the record"):  # one a day
                    self.adopt()
                self.assertEqual((self.phase(), os.path.exists(self.report), os.path.exists(self.previous)), ("running", False, False))
                self.assertEqual((self.start_of_model(), slurp(self.docs), self.git("rev-parse", "HEAD").strip()), (theirs["start"], record, theirs["commit"]))
                found = self.next_day()
                self.assertEqual((found["commit"], self.start_of_model()), (self.git("rev-parse", "HEAD").strip(), self.NEW))
                self.assertEqual(self.git("rev-parse", "HEAD~1").strip(), theirs["commit"])

    def test_a_start_that_another_campaign_adopted_since_is_not_taken_back(self):
        """The start that the adoption that was cut wrote is then the other one's, whose record says so. A record of before the cut says nothing of it, nor does that of another file of the model (another quantization), which has the
        same name in its heading."""
        self.keep("fresh")
        said = "the start of %s stays: another campaign adopted the same one since, and its record is in docs/amd-rdna3.md" % self.descriptor["id"]
        for m2, day, left in (("before", "2026-12-10", self.OLD), ("on the same day", "2026-12-15", self.NEW), ("later", "2026-12-16", self.NEW), ("later, another file", "2026-12-16", self.OLD)):
            with self.subTest(m2_adopted=m2):
                self.put_back("fresh")
                self.refusal = None
                if m2 == "before":
                    self.adopt_m2(day)
                    self.registry.set_start(self.descriptor["id"], self.OLD)
                self.cut(self.around(firemine_registry.Registry, "set_start", after=True, when=lambda registry, model_id, start: start == self.NEW), name=m2)
                if m2 != "before":
                    self.adopt_m2(day)
                if m2 == "later, another file":
                    write(self.docs, slurp(self.docs).replace("registered as `%s`" % self.descriptor["id"], "registered as `the-q8-file`"))
                    self.git("commit", "-q", "-a", "-m", "the record of the q8 file")
                self.refusal = self.BUSY
                with mock.patch.object(adopt, "_today", return_value="2026-12-17"), self.assertRaises(launcher.LauncherError):
                    self.adopt()
                self.assertEqual((self.start_of_model(), os.path.exists(self.previous), said in self.notes), (left, False, left == self.NEW))

    def test_a_power_off_that_lost_the_start_of_the_phase_does_not_hide_the_file(self):
        """`stato.json` is written just before the file and is not synced with its directory: a file system may come back with the file and the phase still `pending`."""
        before = self.commits()
        self.keep("fresh")
        for point, at in (("before the commit", self.around(adopt, "_commit")), ("after the commit", self.git_did("commit"))):
            with self.subTest(cut=point):
                self.put_back("fresh")
                self.cut(at, name=point)
                found = Campaign.open(paths.campaign_root(), "m1")
                found.state["phases"]["adopt"]["status"] = "pending"
                found.save()
                self.assert_the_next_run_ends_it(before)

    def test_a_rollback_that_cannot_write_the_registry_is_left_to_the_next_run(self):
        set_start, before = firemine_registry.Registry.set_start, self.commits()

        def full(registry, model_id, start):
            if start == self.OLD:
                raise OSError(28, "No space left on device")
            return set_start(registry, model_id, start)

        with mock.patch.object(firemine_registry.Registry, "set_start", full), mock.patch.object(adopt, "_commit", side_effect=adopt.AdoptError("git commit failed")), self.assertRaises(OSError):
            self.adopt()
        self.assertEqual((self.start_of_model(), slurp(self.docs), read_json(self.previous)["start"]), (self.NEW, DOCS, self.OLD))  # a start that was measured
        self.assertIsNone(self.held)  # and the launcher is let go
        self.assert_the_next_run_ends_it(before)

    # the file

    def test_the_file_is_on_the_disk_before_the_registry_changes_and_goes_with_the_rollback(self):
        seen, done = [], []
        set_start, replace, fsync = firemine_registry.Registry.set_start, os.replace, os.fsync

        def recorded(registry, model_id, start):
            seen.append((start, read_json(self.previous)["start"], done[-1]))
            return set_start(registry, model_id, start)

        def replaced(source, target):
            if target == self.previous:
                done.append("written")
            return replace(source, target)

        def synced(handle):
            if os.readlink("/proc/self/fd/%d" % handle) == os.path.dirname(self.previous):
                done.append("synced")
            return fsync(handle)

        with mock.patch.object(firemine_registry.Registry, "set_start", recorded), mock.patch.object(os, "replace", replaced), mock.patch.object(os, "fsync", synced), \
                mock.patch.object(adopt, "_commit", side_effect=adopt.AdoptError("git commit failed")), self.assertRaises(adopt.AdoptError):
            self.adopt()
        self.assertEqual(seen, [(self.NEW, self.OLD, "synced"), (self.OLD, self.OLD, "synced")])  # its name too, and it is there until the start is back
        self.assertEqual(done, ["written", "synced"] * 2)
        self.assertFalse(os.path.exists(self.previous))

    def test_a_file_that_cannot_be_read_refuses_the_command_and_is_left(self):
        self.cut(self.around(adopt, "_commit"))
        for text in ("{}\n", json.dumps({"pid": 1, "pid_start": -1, "start": self.OLD})):
            write(self.previous, text)
            with self.assertRaisesRegex(adopt.AdoptError, r"PREVIOUS\.json.*has to be put back by hand"):
                self.next_day()
            self.assertEqual((self.start_of_model(), slurp(self.previous)), (self.NEW, text))

    def test_a_second_adoption_beside_a_living_one_is_refused_and_takes_nothing_from_it(self):
        """The file of a process that lives is that process's, from before its calibration on."""
        parent = os.getppid()
        self.keep("fresh")
        for point, at, start in (("the calibration", None, self.OLD), ("the commit", self.around(adopt, "_commit"), self.NEW)):
            with self.subTest(the_other_is_at=point):
                self.put_back("fresh")
                self.cut(at, name=point)
                kept, record = read_json(self.previous), slurp(self.docs)
                put_json(self.previous, {**kept, "pid": parent, "pid_start": gate.start_ticks(parent)})
                with self.assertRaisesRegex(adopt.AdoptError, r"adoption of m1 is being made by another process \(pid %d\)" % parent):
                    self.next_day()
                self.assertEqual((self.start_of_model(), slurp(self.docs), read_json(self.previous)["pid"], self.posts), (start, record, parent, []))
                put_json(self.previous, {**kept, "pid": parent, "pid_start": -1})  # the pid is another process's by now
                self.assertTrue(self.next_day()["commit"])

    def test_an_adoption_that_began_while_this_one_looked_at_the_campaign_keeps_its_file(self):
        """Both found nothing to put back; the second would have written its own over the first one's."""
        def the_other_begins(*args, **kwargs):
            put_json(self.previous, {"start": self.OLD, "of": "the other"})
            return copy.deepcopy(self.start)

        with mock.patch.object(adopt, "_plan_start", side_effect=the_other_begins), self.assertRaisesRegex(adopt.AdoptError, "is being made by another process, which began a moment ago"):
            self.adopt()
        self.assertEqual((read_json(self.previous), self.start_of_model(), self.posts), ({"start": self.OLD, "of": "the other"}, self.OLD, []))

    def test_the_files_that_the_dossier_knows_an_adoption_by_are_the_ones_that_adopt_writes(self):
        """Written twice: `overgear.adopt` imports `overgear.campaign`."""
        self.assertEqual([os.path.join(self.c.dir, name) for name in (campaign.ADOPTED_FILE, campaign.ADOPTING_FILE)], [adopt.report_files(self.c)[0], adopt._previous_file(self.c)])

    # the phase

    def test_a_phase_that_was_closed_by_hand_after_the_cut_keeps_what_it_was_closed_on(self):
        self.cut(self.around(adopt, "_commit"))
        Campaign.open(paths.campaign_root(), "m1").decide("adopt", "recorded by hand: the start is good", force="the user wrote the record himself")
        with self.assertRaisesRegex(CampaignError, "adopt is done"):
            self.adopt()
        self.assertEqual((self.start_of_model(), read_json(self.previous)["start"]), (self.NEW, self.OLD))
        self.assertRegex(slurp(os.path.join(self.c.dir, "DIARIO.md")), r"(?m)^adopt: recorded by hand: the start is good\nforced past: the adoption was cut before its end .*\nreason: the user wrote the record himself$")
        code, out, err = self.run_cli("next", "m1")  # he closed it over that sentence: he is not told again
        self.assertEqual((code, out, err), (0, "campaign complete: every phase is done or skipped\n", ""))

    def test_after_a_cut_next_prints_adopt_and_the_phase_is_neither_decided_nor_skipped_without_a_reason(self):
        """The session after the boot does what `next` prints: a decision would close the campaign over an adoption that is half made."""
        self.cut(self.around(adopt, "_commit"))
        kept, found = read_json(self.previous), Campaign.open(paths.campaign_root(), "m1")
        self.assertEqual(found.next_step(), self.ADOPT)
        said = r"^adopt cannot be closed now: the adoption was cut before its end \(a kill, or the machine went off\); the launcher starts the model with .*: run %s, which carries the adoption to its end; .*--force" % re.escape(self.ADOPT)
        for close in (found.decide, found.skip):
            with self.assertRaisesRegex(CampaignError, said):
                close("adopt", "adopted: the calibration was done")
        self.assertEqual((self.phase(), self.start_of_model(), read_json(self.previous)), ("running", self.NEW, kept))
        code, out, err = self.run_cli("next", "m1")
        self.assertEqual((code, out), (0, self.ADOPT + "\n"))
        self.assertRegex(err, r"^adopt: the adoption was cut before its end .*\n$")
        code, out, err = self.run_cli("status", "m1")
        self.assertRegex(out, r"(?m)^  adopt     running  the adoption was cut before its end ")
        self.adopt()  # what `next` printed
        self.assertEqual((self.phase(), self.start_of_model(), os.path.exists(self.previous)), ("done", self.NEW, False))

    def test_a_cut_adoption_whose_phase_the_power_off_lost_is_not_skipped_either(self):
        self.cut()
        found = Campaign.open(paths.campaign_root(), "m1")
        found.state["phases"]["adopt"]["status"] = "pending"
        found.save()
        with self.assertRaisesRegex(CampaignError, "^adopt cannot be closed now: the adoption was cut before its end"):
            found.skip("adopt", "no arm was better")
        self.assertEqual(self.run_cli("next", "m1")[1:], (self.ADOPT + "\n", "adopt: %s\n" % found.unfinished_adoption()))

    def went_off(self, step: str) -> None:
        """The record that the first overgear command after the boot makes of a power-off with `step` under way, and the guard that reads it switched on."""
        power = powerlog.power_dir()
        write(os.path.join(power, powerlog.OFF_FILE), json.dumps({
            "id": "deadbeef-1", "at": "2026-12-20T01:05:35+01:00", "at_from": "load log", "found": "2026-12-20T01:07:40+01:00", "boot_id": "deadbeef-0000-4000-8000-000000000000", "verdict": "power-off",
            "campaign": "m1", "job": None, "job_file": None, "command": None, "step": step, "ended": "no shutdown record", "load_log": [], "machine_state": None}) + "\n")
        for patch in (mock.patch.object(powerlog, "ACTIVE", True), mock.patch.object(powerlog, "PERIOD_S", 60.0)):
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(powerlog._EXAMINED.clear)
        os.environ.pop(powerlog.ENV_FLAG, None)

    def test_next_goes_on_printing_adopt_until_something_is_adopted(self):
        """The machine went off in the calibration: the first `adopt` after it ends what was cut and is then refused for the step that the machine went off with. Nothing is left of the cut, and nothing was adopted."""
        self.cut()
        self.went_off(series.command_line())
        with self.assertRaisesRegex(powerlog.PowerOffError, "with this step under way: overgear adopt m1"):
            self.adopt(arm=self.argv[-1])
        self.assertEqual((os.path.exists(self.previous), self.start_of_model(), self.posts), (False, self.OLD, []))
        self.assertEqual((self.phase(), Campaign.open(paths.campaign_root(), "m1").next_step()), ("running", self.ADOPT))
        self.assertEqual(self.run_cli("next", "m1"), (0, self.ADOPT + "\n", ""))
        with mock.patch.dict(os.environ, {powerlog.ENV_FLAG: "1"}):  # the user's yes: this start goes, and the launcher refuses it
            self.refusal = self.BUSY
            with self.assertRaises(launcher.LauncherError):
                self.adopt(arm=self.argv[-1])
            self.assertEqual((self.phase(), Campaign.open(paths.campaign_root(), "m1").next_step()), ("running", self.ADOPT))
            self.refusal = None
            self.adopt(arm=self.argv[-1])
        self.assertEqual((self.phase(), Campaign.open(paths.campaign_root(), "m1").next_step()), ("done", "scripts/overgear brain check " + self.descriptor["id"]))

    def test_after_a_power_off_that_followed_the_commit_the_adoption_is_ended_without_the_owners_yes(self):
        """What is left is written and nothing is loaded: the step that the machine went off with is not made again."""
        before = self.commits()
        self.cut(self.git_did("commit"))
        self.went_off(series.command_line())
        self.assert_the_next_run_ends_it(before)

    def test_an_adoption_that_was_cut_with_its_report_written_waits_for_its_decision(self):
        before = self.commits()
        self.cut(self.around(Campaign, "decide"))
        found = Campaign.open(paths.campaign_root(), "m1")
        self.assertEqual((self.phase(), found.next_step()), ("running", 'scripts/overgear decide m1 adopt "<what you decided>"'))
        found.decide("adopt", "adopted, commit %s" % read_json(self.report)["commit"])
        self.assertEqual(self.phase(), "done")
        self.put_back("cut")
        found = self.assert_the_next_run_ends_it(before)  # `adopt` typed again decides it too
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["decision"], "adopted best (llama-vulkan) for %s, commit %s" % (self.descriptor["id"], found["commit"]))

    def test_an_adoption_that_another_process_makes_is_waited_for_and_not_closed_under_it(self):
        self.cut()
        parent = os.getppid()
        put_json(self.previous, {**read_json(self.previous), "pid": parent, "pid_start": gate.start_ticks(parent)})
        found, said = Campaign.open(paths.campaign_root(), "m1"), "the adoption is being made by another process (pid %d): wait for it to end" % parent
        for close in (found.decide, found.skip):
            with self.assertRaisesRegex(CampaignError, "^adopt cannot be closed now: %s; .*--force" % re.escape(said)):
                close("adopt", "adopted")
        self.assertEqual(self.run_cli("next", "m1"), (0, said + "\n", ""))  # no command: `firemine stop && overgear adopt` would stop the engine that the other one calibrates
        put_json(self.previous, {**read_json(self.previous), "pid_start": -1})  # the pid is another process's by now
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").next_step(), self.ADOPT)

    def test_a_file_of_a_cut_that_cannot_be_read_stops_the_decision_too(self):
        self.cut()
        for text in ("{}\n", "[]\n", "not json"):
            write(self.previous, text)
            found = Campaign.open(paths.campaign_root(), "m1")
            with self.assertRaisesRegex(CampaignError, "^adopt cannot be closed now: the adoption was cut before its end"):
                found.decide("adopt", "adopted")
            self.assertEqual(found.next_step(), self.ADOPT)  # and `adopt` says what to do by hand

    def test_a_first_run_that_the_power_off_refuses_touches_nothing(self):
        """The refusal comes before the phase starts, as every refusal that is known before the calibration does: the step is asked about first, and not only under the GPU lock."""
        self.registry.set_start(self.descriptor["id"], None)
        self.went_off(series.command_line())
        before = self.commits()
        with self.assertRaises(powerlog.PowerOffError):
            self.adopt(arm=self.argv[-1])
        self.assert_nothing_adopted(self.c, before)
        with mock.patch.dict(os.environ, {powerlog.ENV_FLAG: "1"}):  # a person's word: one start goes
            self.assertTrue(self.adopt(arm=self.argv[-1])["commit"])


class AgainTest(CutBase):
    """`adopt --again`: the arm that the loop of an adopted campaign kept takes the place of the start that the launcher has. The loop is the real one, on the made-up hands of test_improve, whose series are written on the disk too, as
    `adopt` reads them."""

    MODEL = "docs(models): %s made faster by overgear, "

    def setUp(self):
        super().setUp()
        from . import test_improve  # here: it imports this module, through test_ncnumerics

        self.loops = test_improve
        self.registry = firemine_registry.Registry(self.data_dir)
        self.c = self.make_campaign()
        self.adopt()
        self.first = self.report()
        self.stopped()
        self.loop_dir = os.path.join(self.c.dir, "improve")
        self.arm = os.path.join(self.loop_dir, "ARM.json")
        self.previous = os.path.join(self.c.dir, "adopt", "PREVIOUS.json")
        self.world = test_improve.World(lambda words: test_improve.settled(self.asked)(words), {})
        self.asked = []
        for name, value in (("_binary_sha256", self.start["binary_sha256"]), ("server_sha256", self.start["server_sha256"])):  # what `next` asks of the engine that is there now
            patch = mock.patch.object(arms, name, return_value=value)
            patch.start()
            self.addCleanup(patch.stop)

    # what the campaign has

    def stopped(self) -> None:
        """`scripts/firemine stop`, which comes before every adoption."""
        self.posts, self.starts, self.served, self.held = [], [], None, None

    def report(self) -> dict:
        return read_json(os.path.join(self.c.dir, "adopt", "ADOPT.json"))

    def document(self) -> dict:
        return read_json(os.path.join(self.loop_dir, "IMPROVE.json"))

    def opened(self) -> Campaign:
        return Campaign.open(paths.campaign_root(), "m1")

    def standing(self) -> dict | None:
        from overgear import improve

        return improve.standing(self.opened(), self.config)

    def next_step(self) -> str:
        return self.opened().next_step()

    def loop(self, gains: dict, *cures: dict, run: bool = True) -> None:
        """The loop of the campaign goes on until nothing is left to try: `cures` are what its findings ask for from now on, and `gains` what each does to the speed."""
        from overgear import improve

        test = self

        class Hands(self.loops.FakeHands):
            def judge(self, base, new, sid, workloads):
                found = super().judge(base, new, sid, workloads)
                test.write_series(sid, base, new, workloads, self.world)
                return found

            def next_steps(self, spec, whole=None):  # the real ones, which write the arm's file
                return improve.Hands(test.opened(), test.config, ["u2", "u5"]).next_steps(spec, whole)

        self.asked = [self.loops.finding("f%d" % number, cure) for number, cure in enumerate(cures)]
        self.world.gains.update(gains)
        doc = improve.load(self.loop_dir) or improve.fresh("m1", *improve.base_arm(self.opened(), self.config), ["u2", "u5"])
        os.makedirs(self.loop_dir, exist_ok=True)
        improve._write(self.loop_dir, doc)
        if run:
            improve.Loop(self.loop_dir, doc, Hands(self.world), note=lambda line: None, clock=self.loops.Clock()).run(480)

    def write_series(self, sid: str, base, new, workloads_: list, world) -> None:
        """The series that the loop judged, on the disk: the arms that it had, and the figures of the world."""
        names = ["base1", sid + "1", sid + "2", "base2"]
        directory = os.path.join(self.c.dir, "series", sid)
        fields = lambda spec, name: {**asdict(spec), "name": name, "workloads": list(workloads_)}  # noqa: E731
        runs = lambda speed: [round(speed * factor, 2) for factor in (1.0, 1.001, 0.999)]  # noqa: E731
        sides = [(world.speeds(spec, True), pair) for spec, pair in ((base, ("base1", "base2")), (new, (sid + "1", sid + "2")))]
        put_json(os.path.join(directory, "SERIES.json"), {"sid": sid, "kind": "abba", "order": names, "arms": [fields(new if name.startswith(sid) else base, name) for name in names],
                                                          "compare": [{"old": ["base1", "base2"], "new": [sid + "1", sid + "2"], "workloads": list(workloads_), "targets": {}}]})
        put_json(os.path.join(directory, "RESULT.json"), {"sid": sid, "kind": "abba", "order": names, "rules_sha256": "0" * 64, "rules_differ": {}, "arms": {}, "compare": [
            {workload: cell(*({name: runs(speeds[workload]) for name in pair} for speeds, pair in sides)) for workload in workloads_}]})
        for name in names:
            self.put_arm(directory, name, engine=new.engine)

    def wider(self, value: int = 1024, **more) -> dict:
        return self.loops.cure_option(value, **more)

    def drafts(self, value: int = 4) -> dict:
        """A cure that only chooses which tokens are drafted: its numbers need no proof."""
        from overgear import knobs

        return self.loops.cure_option(value, "draft_max", numerics=knobs.DRAFTS_VERIFIED)

    def kept_one(self) -> None:
        self.loop({"ubatch=1024": 1.06}, self.wider())

    def again(self, **kwargs) -> dict:
        self.stopped()
        found = self.adopt(arm=kwargs.pop("arm", self.arm), again=True, **kwargs)
        self.assertFalse(os.path.exists(self.previous))
        return found

    def faster(self, **options) -> dict:
        return {**self.NEW, "options": {**self.NEW["options"], **options}}

    def everything(self) -> dict:
        """Every byte of the dossier, of the launcher's data and of the repository, but for the lock of the loop."""
        found = {"status": self.status(), "head": self.git("rev-parse", "HEAD")}
        for place in (self.c.dir, self.data_dir, self.repo):
            for directory, _, names in os.walk(place):
                if "/.git" not in directory:
                    for name in set(names) - {"RUN.lock"}:
                        path = os.path.join(directory, name)
                        with open(path, "rb") as handle:
                            found[path] = handle.read()
        return found

    @contextlib.contextmanager
    def refused(self, words: str):
        """In the block an adoption is refused with `words`, in one line, before the launcher is asked for a calibration, and not a byte changes."""
        before = self.everything()
        with self.assertRaises(adopt.AdoptError) as caught:
            yield
        self.assertIn(words, str(caught.exception))
        self.assertNotIn("\n", str(caught.exception))
        self.assertEqual(self.posts, [])
        after = self.everything()
        self.assertEqual([name for name in sorted({*before, *after}) if before.get(name) != after.get(name)], [])

    # the adoption

    def test_a_loops_winner_replaces_the_adopted_start_in_one_commit(self):
        self.learn()
        self.kept_one()
        before, was_there = self.commits(), slurp(self.docs)
        found = self.again()
        new = self.faster(ubatch=1024)
        self.assertEqual((self.start_of_model(), self.phase()), (new, "done"))
        self.assertEqual((self.posts[0][0]["start"], self.posts[0][2]), (new, self.NEW))  # calibrated as an argument, while the registry had the old one
        self.assertEqual((found, found["again"], found["was"], found["start"]), (self.report(), True, self.NEW, new))
        self.assertEqual((self.first["again"], self.first["was"]), (False, None))
        self.assertEqual(read_json(os.path.join(self.c.dir, "adopt", "ADOPT-1.json")), self.first)
        self.assertEqual((self.commits(), sorted(self.git("show", "--name-only", "--format=", "HEAD").split())), (before + 1, ["docs/amd-rdna3.md", RECIPE]))
        self.assertEqual(self.git("log", "-1", "--format=%s"), "docs(models): %s made faster by overgear, u5 116.6 tok/s\n" % self.name)
        heading = "## %s made faster by overgear (2026-12-15)" % self.name
        text = slurp(self.docs)
        record = text[text.index(heading + "\n"):].split("\n## ")[0]
        self.assertEqual(text.replace(record + "\n", ""), was_there)
        self.assertEqual(found["record_heading"], heading)
        self.assertIn("overgear made this model faster on 2026-12-15: campaign `m1`", record)
        self.assertIn("It takes the place of `%s`, by series `improve-r1-best`. " % json.dumps(self.NEW, sort_keys=True), record)
        self.assertIn("the file is the one adopted in \"%s\", with the quality written there." % self.first["record_heading"][3:], record)
        self.assertIn("The loop proved the numbers of this arm: they passed against the base of its round, in the trial `improve-r1-best`", record)
        self.assertEqual(self.notes[-1], "Più veloce %s: u5 116.6 tok/s (prima 110.0), commit %s (locale, nessun push)." % (self.name, found["commit"][:8]))
        self.assertIn("in the place of %s, whose report is ADOPT-1.json" % json.dumps(self.NEW, sort_keys=True), slurp(os.path.join(self.c.dir, "DIARIO.md")))
        self.assertEqual(self.status(), [])

    def test_a_quality_report_of_an_older_shape_is_not_read(self):
        """The two campaigns that this command was made for: one has no `answer_positions`, the other no `scored`."""
        path = os.path.join(self.c.dir, "quality", "QUALITY.json")
        report = read_json(path)
        for key in ("answer_positions", "scored"):
            del report["campaign_row"][key]
        put_json(path, report)
        self.kept_one()
        self.again()
        self.assertEqual(self.start_of_model(), self.faster(ubatch=1024))

    def test_a_start_that_was_written_by_hand_gets_its_record(self):
        self.kept_one()
        # as somebody writes it: another order of the keys and no `config_patch`; the registry keeps his bytes
        by_hand = {"options": {"ubatch": 1024, "drafter": "mtp", "max_context": 4096}, "engine": "llama-vulkan"}
        self.registry.set_start(self.descriptor["id"], by_hand)
        with mock.patch.object(firemine_registry.Registry, "set_start", side_effect=AssertionError("the registry has the start already")):
            found = self.again()
        self.assertEqual((self.start_of_model(), found["was"]), (by_hand, self.NEW))
        self.assertIn("It takes the place of `%s`, by series `improve-r1-best`." % json.dumps(self.NEW, sort_keys=True), slurp(self.docs))
        with self.refused("campaign m1 adopted this start already (%s made faster by overgear (2026-12-15)), and the launcher has it: there is nothing to adopt again" % self.name):
            self.again()

    def test_two_winners_in_a_row_are_one_evidence(self):
        self.kept_one()
        self.loop({"draft_max=4": 1.10}, self.drafts())
        found = self.again()
        self.assertEqual((found["was"], self.start_of_model()), (self.NEW, self.faster(ubatch=1024, draft_max=4)))
        sids = self.world_series()
        self.assertEqual(len(sids), 2)
        text = slurp(self.docs)
        self.assertIn("It takes the place of `%s`, by series `%s`, `%s`. " % (json.dumps(self.NEW, sort_keys=True), *sids), text)
        self.assertIn("Series `%s` (`" % sids[0], text)
        self.assertRegex(self.notes[-1], r"^Più veloce .*: u5 128\.3 tok/s \(prima 110\.0\), commit ")  # the old side of the first series, not the 116.6 of the last

    def world_series(self) -> list:
        return [round_["winner"]["sid"] for round_ in self.document()["rounds"] if round_["winner"]]

    def test_an_arm_that_nothing_compared_is_refused_and_nothing_changes(self):
        self.kept_one()
        other = self.arm_file("other", options={"max_context": 4096, "drafter": "mtp", "ubatch": 2048})
        with self.refused("no finished A-B-B-A series of campaign m1 judged arm other, on the engine as it is now, in the place of the start %s" % json.dumps(self.NEW, sort_keys=True)):
            self.again(arm=other)

    def test_a_series_on_an_engine_that_is_gone_does_not_speak_for_the_arm(self):
        self.kept_one()
        self.start["binary_sha256"] = "b" * 64
        with self.refused("no finished A-B-B-A series of campaign m1 judged arm improve-r1-best, on the engine as it is now"):
            self.again()

    def test_an_arm_that_was_slower_somewhere_is_refused(self):
        self.kept_one()
        path = os.path.join(self.c.dir, "series", "improve-r1-best", "RESULT.json")
        result = read_json(path)
        result["compare"][0]["u2"]["word"] = stats.SLOWER
        put_json(path, result)
        with self.refused("judge it again if the cause is gone, else the start that the launcher has stays"):
            self.again()

    def test_an_arm_that_an_abba_judged_against_the_adopted_start_needs_no_loop(self):
        """And the numbers are the campaign's own record then, as at a first adoption."""
        fast = {"max_context": 4096, "drafter": "mtp", "ubatch": 2048}
        directory = self.make_series(self.c, "c2", new="fast", old="best", options=fast)
        planned = read_json(os.path.join(directory, "SERIES.json"))
        for each in planned["arms"]:
            each["options"] = fast if each["name"].startswith("fast") else self.NEW["options"]
        put_json(os.path.join(directory, "SERIES.json"), planned)
        arm = self.arm_file("fast", options=fast)
        with self.refused("fast"):  # the campaign's numerics are of `best`
            self.again(arm=arm)
        put_json(os.path.join(self.c.dir, "numerics", "NUMERICS.json"), self.numerics_doc("fast"))
        put_json(os.path.join(self.c.dir, "numerics", "PLAN.json"), self.numerics_plan("fast"))
        self.assertEqual(self.again(arm=arm)["was"], self.NEW)
        self.assertEqual(self.start_of_model(), self.faster(ubatch=2048))

    def test_a_registry_start_that_nobody_measured_is_refused_naming_both(self):
        self.kept_one()
        self.registry.set_start(self.descriptor["id"], self.OLD)
        with self.refused("arm improve-r1-best (%s) is not adopted: the launcher starts %s with %s, which this campaign neither adopted nor measured; compare them first: scripts/overgear improve m1 --base <the arm.json of that start>"
                          % (json.dumps(self.faster(ubatch=1024), sort_keys=True), self.descriptor["id"], json.dumps(self.OLD, sort_keys=True))):
            self.again()

    def test_numerics_that_are_missing_are_named_with_their_command(self):
        self.world.proofs["improve-r1-best"] = "not made"
        with mock.patch("overgear.improve._inexpressible", return_value=None), mock.patch("overgear.numerics.check_tool"), \
                mock.patch("overgear.numerics.is_plan_of", return_value=False):  # the campaign's own plan is of `best`
            self.kept_one()
            with self.refused("arm improve-r1-best is not adopted yet. The numbers of this arm are not proved against the start: "):
                self.again()
            with self.refused("What is left to do: the numerics of the whole change: `scripts/overgear numerics m1 --base %s/WHOLE.base.arm.json --arm %s --name numerics-whole-improve-r1-best`." % (self.loop_dir, self.arm)):
                self.again()

    def nemochonk(self) -> None:
        """The campaign and the launcher as if the first adoption had been of a start of strata-nemochonk."""
        engine = ncnumerics.ENGINE
        self.config["strata_nemochonk"] = {"extra_args": [], "env": {}}
        start = {"engine": engine, "options": {"max_context": 4096}, "config_patch": None}
        put_json(os.path.join(self.c.dir, "adopt", "ADOPT.json"), {**self.first, "arm": {**self.first["arm"], "engine": engine, "options": {"max_context": 4096}}, "start": start})
        self.registry.set_start(self.descriptor["id"], start)
        self.engine, self.world.engine = engine, engine
        self.job.update(engines=[{**self.job["engines"][0], "engine": engine}], choice=engine)

    def test_a_nemochonk_arm_needs_the_record_of_its_trial(self):
        self.nemochonk()
        self.loop({"--promote": 1.06}, self.loops.cure_arm("--promote", "8"))
        asked = []

        def made(campaign_, config, name, *_):
            asked.append(name)
            return record

        with mock.patch.object(ncnumerics, "made_record", made), mock.patch.object(ncnumerics, "figures_sentence", return_value="figures"), mock.patch.object(ncnumerics, "record_line", return_value="THE LINE OF THE TRIAL"):
            record = None  # the engine was built again since the trial
            with self.refused("The numbers of this arm passed in the trial `improve-r1-best`, and the engine is another build now. What is left to do: `scripts/overgear ncnumerics m1 --arm %s --name improve` (a trial, which" % self.arm):
                self.again()
            record = {"passed": False}
            with self.refused("arm improve-r1-best is not adopted yet."):
                self.again()
            record = {"passed": True}
            self.again()
        self.assertEqual(set(asked), {"improve-r1-best"})
        self.assertIn("THE LINE OF THE TRIAL", slurp(self.docs))
        self.assertEqual(self.start_of_model(), {"engine": ncnumerics.ENGINE, "options": {"max_context": 4096}, "config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}})

    def test_a_calibration_that_fails_leaves_the_old_start(self):
        self.kept_one()
        before, docs, loop = self.commits(), slurp(self.docs), self.document()
        self.job.update(state="failed", error="the engine died")
        self.stopped()
        with self.assertRaises(Exception):
            self.adopt(arm=self.arm, again=True)
        self.assertEqual(len(self.posts), 1)
        self.assertEqual((self.start_of_model(), self.phase(), self.commits(), slurp(self.docs), self.report(), self.document()), (self.NEW, "done", before, docs, self.first, loop))
        self.assertEqual((self.status(), os.path.exists(self.previous), os.path.exists(os.path.join(self.c.dir, "adopt", "ADOPT-1.json"))), ([], False, False))

    def test_a_second_record_of_the_same_day_has_a_number(self):
        self.kept_one()
        self.again()
        self.loop({"draft_max=4": 1.10}, self.drafts())
        found = self.again()
        heading = "## %s made faster by overgear (2026-12-15)" % self.name
        self.assertEqual(found["record_heading"], heading + " (2)")
        self.assertEqual([line for line in slurp(self.docs).splitlines() if "made faster" in line and line.startswith("## ")].count(heading), 1)
        self.assertEqual((found["was"], read_json(os.path.join(self.c.dir, "adopt", "ADOPT-2.json"))["record_heading"]), (self.faster(ubatch=1024), heading))
        self.assertEqual(read_json(os.path.join(self.c.dir, "adopt", "ADOPT-1.json")), self.first)

    def test_again_is_refused_before_a_first_adoption(self):
        self.c = self.make_campaign("m2")
        with self.refused("--again takes the place of an adoption, and campaign m2 has made none (its phase adopt is pending): next is "):
            self.adopt("m2", again=True)

    def test_the_executor_does_not_adopt_again(self):
        self.kept_one()
        before = self.everything()
        with mock.patch.object(trees, "REPO_ROOT", self.repo), mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            code, out, err = self.run_cli("adopt", "m1", "--again", "--arm", self.arm)
        self.assertEqual((code != 0, out, err.count("\n"), self.everything()), (True, "", 1, before))

    def test_the_command_takes_the_option_and_says_what_is_next(self):
        self.kept_one()
        self.stopped()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--again", "--arm", self.arm)
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^Più veloce .*\n(.*\n)*next: scripts/overgear brain check %s$" % self.descriptor["id"])

    # the loop

    def test_an_adoption_is_where_the_loop_goes_on(self):
        complete = "campaign complete: every phase is done or skipped"
        command = "scripts/firemine stop && scripts/overgear adopt m1 --again --arm " + self.arm
        with mock.patch("firemine.engines.from_config", return_value={"llama-vulkan": mock.Mock()}), mock.patch.object(brain, "judged_since", return_value=True):  # the works check after each adoption was made
            self.loop({}, run=False)  # a loop that was begun at another start before the first adoption moves with it
            document = self.document()
            document["start"]["arm"]["options"] = {"max_context": 4096}
            put_json(os.path.join(self.loop_dir, "IMPROVE.json"), {**document, "base": copy.deepcopy(document["start"]), "runs": [{"budget_minutes": 480, "spent_s": 0.0, "started": "x", "ended": "x", "finished": True, "stopped": False, "why": "nothing left"}]})
            os.unlink(os.path.join(self.c.dir, "adopt", "ADOPT.json"))
            state = self.opened()
            state.state["phases"]["adopt"].update(status="pending", decision=None)
            state.save()
            self.stopped()
            with mock.patch.object(adopt, "_today", return_value="2026-12-14"):
                self.adopt()
            self.first = self.report()
            self.assert_the_loop_begins_at(self.NEW, "best")
            self.assertEqual(self.next_step(), complete)
            self.kept_one()
            self.assertEqual(self.next_step(), command)
            self.again()
            self.assert_the_loop_begins_at(self.faster(ubatch=1024), "improve-r1-best")
            self.assertEqual(self.next_step(), complete)
            self.loop({"draft_max=4": 1.10}, self.drafts())
            self.loop({"draft_min=1": 1.10}, {**self.drafts(1), "options": {"draft_min": 1}})
            self.assertEqual(self.next_step(), command)
            self.assertEqual(len(self.standing()["series"]), 2)
            found = self.again()
            self.assertEqual((found["was"], self.start_of_model()), (self.faster(ubatch=1024), self.faster(ubatch=1024, draft_max=4, draft_min=1)))
            self.assertEqual((self.standing(), self.next_step()), (None, complete))

    def assert_the_loop_begins_at(self, start: dict, name: str) -> None:
        document = self.document()
        for holder in (document["start"], document["base"]):
            self.assertEqual(({key: holder["arm"][key] for key in start}, holder["arm"]["name"], holder["from"]), (start, "start", "the arm that the campaign adopted (%s)" % name))
        self.assertEqual((document["start_rounds"], document["next"], self.standing()), (len(document["rounds"]), [], None))

    def test_an_adoption_is_refused_while_the_loop_runs(self):
        from overgear import improve

        self.kept_one()
        with improve.only_one(self.loop_dir, "m1"), self.refused("m1 is not adopted while its loop runs; `scripts/overgear improve m1 --stop` ends it after its step"):
            self.again()

    # the cuts

    def ended_by_the_next_run(self, before: int, new: dict) -> dict:
        self.stopped()
        with mock.patch.object(adopt, "_today", return_value="2026-12-16"):
            found = self.adopt(arm=self.arm, again=True)
        self.assertEqual((self.start_of_model(), self.phase(), self.commits(), os.path.exists(self.previous)), (new, "done", before + 1, False))
        self.assertEqual((found, self.git("rev-parse", "HEAD").strip()), (self.report(), found["commit"]))
        self.assertEqual(read_json(os.path.join(self.c.dir, "adopt", "ADOPT-1.json")), self.first)
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "adopt", "ADOPT-2.json")))
        self.assertEqual(slurp(self.docs).count("made faster by overgear ("), 1)
        self.assertEqual([line for line in self.status() if not line.endswith(".tmp")], [])
        self.assert_the_loop_begins_at(new, "improve-r1-best")
        return found

    def test_a_cut_again_is_taken_up_although_the_phase_is_done(self):
        """Wherever it falls: the launcher has the old start or the tested one, `next` names the command that goes on, and that command ends it."""
        self.learn()
        self.kept_one()
        before, names, new = self.commits(), [], self.faster(ubatch=1024)
        self.stopped()
        with self.every_write(names):
            self.adopt(arm=self.arm, again=True)
        self.assertGreater(len(names), 12)
        command, seen = "scripts/firemine stop && scripts/overgear adopt m1 --again --arm " + self.arm, set()
        for name in names:
            with self.subTest(cut_before=name):
                self.put_back(name)
                has, measured = self.start_of_model(), any(record["launch"]["start"] == new for record in benchdb.BenchDB(self.data_dir).records())
                self.assertTrue(has == self.NEW or has == new and measured, has)
                self.assertEqual(self.phase(), "done")
                if os.path.exists(self.previous):
                    self.assertEqual(self.next_step(), command)
                    seen.add(has == new)
                elif has == new:  # the last write was the end of it
                    self.assertEqual(self.commits(), before + 1)
                    self.assert_the_loop_begins_at(new, "improve-r1-best")
                    continue
                self.ended_by_the_next_run(before, new)
        self.assertEqual(seen, {True, False})

    def test_a_cut_after_the_commit_moves_the_loop_too(self):
        self.kept_one()
        before = self.commits()
        self.stopped()
        self.cut(self.git_did("commit"), arm=self.arm, again=True)
        self.assertEqual((self.commits(), self.document()["start"]["arm"]["options"], read_json(self.previous)["again"]), (before + 1, self.NEW["options"], True))
        self.ended_by_the_next_run(before, self.faster(ubatch=1024))
        self.assertEqual((self.posts, self.starts), ([], []))  # nothing is measured or started again
        self.assertRegex(self.notes[-1], r"^Più veloce .* \(prima 110\.0\), commit ")

    def test_the_loop_does_not_begin_over_an_adoption_that_was_cut(self):
        from overgear import improve

        self.kept_one()
        self.stopped()
        self.cut(self.git_did("commit"), arm=self.arm, again=True)
        with mock.patch.object(improve.handoff, "refuse_own_driver"), self.assertRaisesRegex(improve.ImproveError, "an adoption of the campaign is not at its end, and it says where the loop goes on from: "):
            improve.submit(self.opened(), self.config, None, None, {}, 60)

    def test_a_first_adoption_that_a_person_closed_is_left_as_it_is(self):
        self.kept_one()
        put_json(self.previous, {"at": "2026-12-15T10:00:00+01:00", "pid": 2 ** 22 + 1, "pid_start": 1, "start": self.OLD})  # of the first one: no `again`
        with self.refused("%s is of a first adoption that was cut and whose phase a person closed then" % self.previous):
            self.stopped()
            self.adopt(arm=self.arm, again=True)


class RecipeTest(AdoptBase):
    """What the cookbook adds to the phase: it is asked what the campaign learned before anything is written, and a recipe file that has uncommitted changes refuses the adoption like the
    record file does; its text is made after the calibration, of a copy, written beside the record and committed with it; a failure after it is written puts it back as it was (or removes it)."""

    @contextlib.contextmanager
    def puts(self, side_effect):
        """The cookbook's `put` does `side_effect` (an exception, or a function) inside the block."""
        kept, self.put.side_effect = self.put.side_effect, side_effect
        try:
            yield
        finally:
            self.put.side_effect = kept

    @contextlib.contextmanager
    def failing_git(self, word: str, error: BaseException):
        """`git <word>` of adopt raises `error`, whatever it is given; every other git command runs."""
        real = adopt._git

        def git(repo, *args, **kwargs):
            if args[0] == word:
                raise error
            return real(repo, *args, **kwargs)

        with mock.patch.object(adopt, "_git", side_effect=git):
            yield

    def assert_recipe(self, text: str | None) -> None:
        if text is None:
            self.assertFalse(os.path.exists(self.recipe))
        else:
            self.assertEqual(slurp(self.recipe), text)

    def assert_rolled_back(self, c: Campaign, commits: int, before: str | None) -> None:
        self.assertEqual(self.commits(), commits)
        self.assertEqual(slurp(self.docs), DOCS)
        self.assert_recipe(before)
        self.assertEqual(self.status(), [])
        self.assertIsNone(self.start_of_model())
        self.assertEqual(Campaign.open(paths.campaign_root(), c.state["slug"]).state["phases"]["adopt"]["status"], "running")
        self.assertFalse(os.path.exists(os.path.join(c.dir, "adopt", "ADOPT.json")))

    # what is learned goes with the record

    def committed(self, before: str | None) -> None:
        c = self.make_campaign()
        self.learn(before)
        write(os.path.join(self.repo, "notes.txt"), "notes, changed\n")  # unrelated work of the user: dirty, staged, untracked
        write(os.path.join(self.repo, "other.txt"), "other, changed\n")
        self.git("add", "other.txt")
        write(os.path.join(self.repo, "scratch.txt"), "new\n")
        commits = self.commits()
        found = self.adopt()
        [(key, entry, where)] = [call.args for call in self.put.call_args_list]
        self.assertEqual((key, entry), (KEY, ENTRY))
        self.assertNotEqual(where, self.repo)  # a copy: `adopt` writes the repository's own
        self.assertFalse(os.path.exists(where))
        self.assertEqual(self.commits(), commits + 1)
        self.assertEqual(sorted(self.git("show", "--name-only", "--format=", "HEAD").split()), sorted(["docs/amd-rdna3.md", RECIPE]))
        self.assertEqual(self.git("show", "HEAD:" + RECIPE), NEW_RECIPE)
        self.assertEqual(slurp(self.recipe), NEW_RECIPE)
        self.assertEqual(self.status(), [" M notes.txt", "?? scratch.txt", "M  other.txt"])
        self.assertEqual(found["commit"], self.git("rev-parse", "HEAD").strip())
        self.assertEqual(found["recipe"], RECIPE)
        self.assertEqual(read_json(os.path.join(c.dir, "adopt", "ADOPT.json")), found)
        diario = slurp(os.path.join(c.dir, "DIARIO.md"))
        self.assertIn("files: docs/amd-rdna3.md, %s" % RECIPE, diario)
        self.assertIn("recipe: %s, what campaign m1 learned, committed with the record" % RECIPE, diario)
        self.assertEqual(self.notes[-2], "recipe: %s, what campaign m1 learned, committed with the record" % RECIPE)
        self.assertRegex(self.notes[-1], r"^Installato .*: u2 130\.0 tok/s, commit [0-9a-f]{8} \(locale, nessun push\)\.$")

    def test_a_recipe_that_is_learned_is_committed_with_the_record(self):
        self.committed(None)

    def test_a_recipe_that_was_there_is_committed_again_with_the_record(self):
        self.committed(OLD_RECIPE)

    def test_the_cookbook_is_asked_before_the_phase_starts_for_the_start_that_is_adopted(self):
        asked = []

        def entry_of(campaign_, engine=None, adopted=None, note=None, repo=None):
            self.assertEqual(repo, self.repo)  # what its recipe knew of the campaign, and nobody can read any more, stays
            state = Campaign.open(paths.campaign_root(), "m1").state["phases"]["adopt"]["status"]
            asked.append((campaign_.state["slug"], engine, adopted, len(self.posts), os.path.exists(os.path.join(campaign_.dir, "adopt")), state, self.start_of_model(),
                          slurp(self.docs) == DOCS))
            note("the screen has a base arm with env: nothing of it is learned")  # what the cookbook says it left out
            return KEY, ENTRY

        self.make_campaign()
        self.learn()
        self.entry_of.side_effect = entry_of
        self.adopt()
        self.assertEqual(asked, [("m1", "llama-vulkan", {"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None}, 0, False, "pending", None, True)])
        self.assertIn("the screen has a base arm with env: nothing of it is learned", self.notes)  # said to the driver, in the notes of the command

    def test_the_cookbook_is_given_the_configuration_change_that_the_arm_carried_with_the_start(self):
        """The recipe of the Nano campaign (`07a8b096`) said `adopted {"engine": "strata-nemochonk", "options": {"max_context": 1048576}}`: the `--promote 8` of the configuration, which
        the adopted arm carried and the start depends on, was in no part of it (review2-control M5)."""
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--promote", "8"], "kv_type": "q8_0"}}}
        self.config["llama"] = {"llama-vulkan": {"extra_args": ["--promote", "8"]}}  # held in part: the recipe has the whole, whichever part the registry's start has
        c = self.make_campaign(series=False)
        self.make_series(c, config_patch=patch)
        self.learn()
        asked = []

        def entry_of(campaign_, engine=None, adopted=None, note=None, repo=None):
            asked.append(adopted)
            return KEY, ENTRY

        self.entry_of.side_effect = entry_of
        found = self.adopt(arm=self.arm_file(config_patch=patch))
        self.assertEqual(asked, [{"engine": "llama-vulkan", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": patch}])
        self.assertEqual(found["start"]["config_patch"], {"llama": {"llama-vulkan": {"kv_type": "q8_0"}}})

    def unreadable(self, data: bytes) -> None:
        """A recipe that is committed and is not one: the adoption is refused before the phase starts, so before the launcher calibrates anything."""
        c = self.make_campaign()
        self.learn()
        os.makedirs(os.path.dirname(self.recipe), exist_ok=True)
        with open(self.recipe, "wb") as handle:
            handle.write(data)
        self.git("add", RECIPE)
        self.git("commit", "-q", "-m", "a recipe that is not one")
        commits = self.commits()
        with self.assertRaisesRegex(cookbook.CookbookError, r"qwen4--llama-vulkan--vram\.json"):
            self.adopt()
        self.assert_nothing_adopted(c, commits)
        self.put.assert_not_called()
        with open(self.recipe, "rb") as handle:
            self.assertEqual(handle.read(), data)

    def test_a_recipe_that_cannot_be_read_refuses_the_adoption_before_the_calibration(self):
        self.unreadable(b"not json at all\n")

    def test_a_recipe_of_another_schema_or_of_another_key_refuses_it_too(self):
        self.unreadable(json.dumps({"schema": 7, "key": KEY, "entries": []}).encode())

    def test_a_recipe_that_is_not_utf8_text_refuses_it_with_a_cookbook_error(self):
        self.unreadable(b'{"schema": 2, "key": \xff\xfe}\n')

    def test_the_refusal_of_a_recipe_that_cannot_be_read_is_one_line_of_the_command_and_nothing_was_adopted(self):
        c = self.make_campaign()
        self.learn()
        write(self.recipe, "not json at all\n")
        self.git("add", RECIPE)
        self.git("commit", "-q", "-m", "a recipe that is not one")
        commits = self.commits()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file())
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: .*qwen4--llama-vulkan--vram\.json is not a recipe: not valid JSON.*\n$")
        self.assert_nothing_adopted(c, commits)

    def test_the_recipe_is_made_after_the_calibration_and_before_anything_is_written(self):
        """A cookbook that fails then leaves nothing to take back, and what is about to be written in the repository is known before the registry changes."""
        self.make_campaign()
        self.learn(OLD_RECIPE)
        self.adopt()
        self.assertEqual(self.seen, [(1, DOCS, OLD_RECIPE)])

    # nothing to learn

    def test_a_campaign_with_nothing_to_learn_adopts_as_before_and_says_so(self):
        c = self.make_campaign()
        commits = self.commits()
        found = self.adopt()
        self.put.assert_not_called()
        self.assertEqual(self.commits(), commits + 1)
        self.assertEqual(self.git("show", "--name-only", "--format=", "HEAD").split(), ["docs/amd-rdna3.md"])
        self.assertFalse(os.path.exists(os.path.join(self.repo, "overgear")))
        self.assertIsNone(found["recipe"])
        self.assertIsNone(read_json(os.path.join(c.dir, "adopt", "ADOPT.json"))["recipe"])
        said = "recipe: none, %s" % NOTHING
        self.assertEqual(self.notes[-2], said)
        self.assertRegex(self.notes[-1], r"^Installato ")
        diario = slurp(os.path.join(c.dir, "DIARIO.md"))
        self.assertIn(said, diario)
        self.assertIn("files: docs/amd-rdna3.md\n", diario)

    def test_any_other_error_of_the_cookbook_refuses_before_anything_is_written(self):
        c = self.make_campaign()
        commits = self.commits()
        for error in (RuntimeError("boom"), OSError("the dossier cannot be read"), ValueError("not a cookbook error")):
            with self.subTest(error=error):
                self.entry_of.side_effect = error
                with self.assertRaises(type(error)):
                    self.adopt()
                self.assert_nothing_adopted(c, commits)
        self.put.assert_not_called()

    # a recipe file that has uncommitted changes

    def dirty(self, committed: str | None, text: str, staged: bool = False) -> None:
        c = self.make_campaign()
        self.learn(committed)
        write(self.recipe, text)
        if staged:
            self.git("add", RECIPE)
        commits = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"%s has uncommitted changes" % re.escape(RECIPE)):
            self.adopt()
        self.assert_nothing_adopted(c, commits)
        self.assertEqual(slurp(self.recipe), text)  # the user's text, untouched
        self.put.assert_not_called()

    def test_a_recipe_file_with_unstaged_changes_refuses_the_adoption(self):
        self.dirty(OLD_RECIPE, OLD_RECIPE + "\n")

    def test_a_recipe_file_with_staged_changes_refuses_the_adoption(self):
        self.dirty(OLD_RECIPE, OLD_RECIPE + "\n", staged=True)

    def test_a_recipe_file_that_is_not_committed_yet_refuses_the_adoption(self):
        self.dirty(None, OLD_RECIPE)

    def test_the_refusal_says_what_to_do_and_names_the_file_and_the_status(self):
        self.make_campaign()
        self.learn(OLD_RECIPE)
        write(self.recipe, OLD_RECIPE + "\n")
        with self.assertRaises(adopt.AdoptError) as caught:
            self.adopt()
        self.assertEqual(str(caught.exception), "%s has uncommitted changes (git status: M %s): the commit takes the whole file, so work of the user's in it would go with the recipe; "
                                                "commit or undo them first" % (RECIPE, RECIPE))

    def test_a_recipe_file_that_the_owner_changed_during_the_calibration_is_not_written_over(self):
        self.make_campaign()
        self.learn(OLD_RECIPE)
        self.on_calibrate = lambda: write(self.recipe, "the user's note, written while the calibration ran\n")
        commits = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"%s has uncommitted changes, made while the launcher calibrated" % re.escape(RECIPE)):
            self.adopt()
        self.put.assert_not_called()
        self.assertEqual(slurp(self.recipe), "the user's note, written while the calibration ran\n")
        self.assertEqual(slurp(self.docs), DOCS)
        self.assertEqual(self.commits(), commits)
        self.assertIsNone(self.start_of_model())
        self.assertEqual(self.status(), [" M " + RECIPE])

    def test_another_recipe_with_uncommitted_changes_does_not_matter(self):
        self.make_campaign()
        self.learn()
        write(os.path.join(self.repo, "overgear", "recipes", "gemma4--llama-vulkan--vram.json"), "the user's other recipe\n")
        self.adopt()
        self.assertEqual(self.status(), ["?? overgear/recipes/gemma4--llama-vulkan--vram.json"])

    # a failure after the recipe is written

    def fail_at_each_point(self, before: str | None) -> None:
        c = self.make_campaign()
        self.learn(before)
        points = (("put raises", self.puts(cookbook.CookbookError("the file is not a recipe")), cookbook.CookbookError, "not a recipe"),
                  ("git add", self.failing_git("add", adopt.AdoptError("git add failed in x: nope")), adopt.AdoptError, "git add failed"),
                  ("git commit", self.failing_git("commit", adopt.AdoptError("git commit failed in x: nope")), adopt.AdoptError, "git commit failed"),
                  ("an interrupt", self.failing_git("commit", KeyboardInterrupt()), KeyboardInterrupt, ""))
        for name, patched, exception, words in points:
            with self.subTest(point=name):
                commits = self.commits()
                with patched, self.assertRaisesRegex(exception, words):
                    self.adopt()
                self.assert_rolled_back(c, commits, before)

    def test_a_failure_after_the_write_removes_a_recipe_that_was_not_there(self):
        self.fail_at_each_point(None)

    def test_a_failure_after_the_write_puts_back_the_recipe_that_was_there(self):
        self.fail_at_each_point(OLD_RECIPE)

    def test_a_failure_of_git_add_on_a_file_of_the_campaign_puts_the_recipe_back(self):
        """The files that `git add` refuses are the campaign's own (an ignored one), not a made-up failure."""
        c = self.make_campaign()
        self.learn(OLD_RECIPE)
        write(os.path.join(self.repo, ".gitignore"), "ignored.txt\n")
        self.git("add", ".gitignore")
        self.git("commit", "-q", "-m", "ignore")
        write(os.path.join(self.repo, "ignored.txt"), "x\n")
        c.add_repo_file("ignored.txt")
        commits = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, "git"):
            self.adopt()
        self.assert_rolled_back(c, commits, OLD_RECIPE)

    def test_a_failure_of_the_calibration_never_asks_the_cookbook_to_write(self):
        c = self.make_campaign()
        self.learn(OLD_RECIPE)
        self.refusal = (409, {"error": {"code": "engine_busy", "message": "an engine is running; stop it first"}})
        commits = self.commits()
        with self.assertRaisesRegex(launcher.LauncherError, "engine_busy"):
            self.adopt()
        self.put.assert_not_called()
        self.assert_rolled_back(c, commits, OLD_RECIPE)

    def test_a_run_again_after_a_failure_adopts_with_the_recipe(self):
        c = self.make_campaign()
        self.learn(OLD_RECIPE)
        with self.failing_git("commit", adopt.AdoptError("git commit failed in x: nope")), self.assertRaises(adopt.AdoptError):
            self.adopt()
        found = self.adopt()
        self.assertEqual(self.put.call_count, 2)
        self.assertEqual(found["recipe"], RECIPE)
        self.assertEqual(sorted(self.git("show", "--name-only", "--format=", "HEAD").split()), sorted(["docs/amd-rdna3.md", RECIPE]))
        self.assertEqual(slurp(self.docs).count("installed by overgear"), 1)
        self.assertEqual(self.status(), [])
        del c

    def test_a_recipe_that_cannot_be_put_back_does_not_keep_the_record_and_the_start_from_being_put_back(self):
        self.make_campaign()
        self.learn(OLD_RECIPE)
        put_back = adopt._put_back

        def full(path, text):
            if path == self.recipe:
                raise OSError("disk full")
            put_back(path, text)

        with self.failing_git("commit", adopt.AdoptError("git commit failed in x: nope")), mock.patch.object(adopt, "_put_back", full), self.assertRaisesRegex(OSError, "disk full"):
            self.adopt()
        self.assertEqual(slurp(self.docs), DOCS)
        self.assertIsNone(self.start_of_model())
        self.assertEqual(slurp(self.recipe), NEW_RECIPE)  # the one thing that could not be undone, and the error says so
        self.assertEqual(self.status(), [" M " + RECIPE])
        self.assertTrue(self.adopt()["commit"])  # which the next run undoes first
        self.assertEqual((self.seen[-1][2], self.status()), (OLD_RECIPE, []))

    # the command

    def test_a_cookbook_error_of_the_write_is_one_line_and_exit_code_1(self):
        c = self.make_campaign()
        self.learn(OLD_RECIPE)
        commits = self.commits()
        with self.puts(cookbook.CookbookError("%s is not a recipe: its schema is 7" % RECIPE)), mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file())
        self.assertEqual(code, 1)
        self.assertNotIn("Installato", out)
        self.assertEqual(err, "overgear: %s is not a recipe: its schema is 7\n" % RECIPE)
        self.assert_rolled_back(c, commits, OLD_RECIPE)


class CommandTest(AdoptBase):
    def test_the_command_line_next_prints_names_the_arm_file(self):
        self.assertEqual(campaign.COMMAND_LINES["adopt"], "adopt {slug} --arm <arm.json>")

    def test_the_command_adopts_and_prints_the_italian_line_the_files_and_the_next_step(self):
        c = self.make_campaign()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file())
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        italian = [line for line in lines if line.startswith("Installato ")]
        self.assertEqual(len(italian), 1)
        self.assertRegex(italian[0], r"^Installato .*: u2 130\.0 tok/s, commit [0-9a-f]{8} \(locale, nessun push\)\.$")
        self.assertEqual(lines[-4], italian[0])  # then the two files and the next step
        self.assertIn("file: %s" % os.path.join(c.dir, "adopt", "ADOPT.json"), lines)
        self.assertIn("file: %s" % os.path.join(c.dir, "adopt", "CALIBRATION.json"), lines)
        self.assertIn("next: scripts/overgear brain check " + self.descriptor["id"], lines)

    def test_a_refusal_is_one_line_on_stderr_and_exit_code_1(self):
        c = self.make_campaign()
        before = self.commits()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file(variant="v1"))
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*variant.*\n$")
        self.assert_nothing_adopted(c, before)

    def test_a_launcher_error_is_one_line_and_exit_code_1(self):
        self.make_campaign()
        self.refusal = (409, {"error": {"code": "engine_busy", "message": "an engine is running"}})
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file())
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: .*engine_busy")
        self.assertIsNone(self.start_of_model())

    def test_the_arm_option_is_required(self):
        code, out, err = self.run_cli("adopt", "m1")
        self.assertEqual(code, 2)
        self.assertIn("--arm", err)

    def test_the_owners_words_are_a_flag_of_the_command_that_reaches_adopt(self):
        """`--engine-numerics-ok "<the user's words>"`: an arm of another engine refuses it, and empty words are refused before the campaign is opened."""
        c = self.make_campaign()
        before = self.commits()
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            code, out, err = self.run_cli("adopt", "m1", "--arm", self.arm_file(), "--engine-numerics-ok", "the user read the figures")
            self.assertEqual((code, out), (1, ""))
            self.assertEqual(err, "overgear: --engine-numerics-ok is for an arm of strata-nemochonk, and arm best runs llama-vulkan: nothing reads the user's words there\n")
            code, out, err = self.run_cli("adopt", "no-such-campaign", "--arm", self.arm_file(), "--engine-numerics-ok", " ")
            self.assertEqual((code, out), (1, ""))
            self.assertEqual(err, "overgear: --engine-numerics-ok takes the user's own words, got none\n")
        self.assert_nothing_adopted(c, before)

    def test_the_command_is_a_call_of_claudes_and_the_executor_of_exec_is_refused_before_anything_is_looked_at(self):
        """`exec` puts OVERGEAR_EXECUTOR in the environment of the executor, and MODES.md and its brief say that `adopt` is not its to run: the refusal is the command's first line
        (the arm file is not even read, so one that does not exist gives the same answer), and nothing of the campaign or the registry changes."""
        c = self.make_campaign()
        before = self.commits()
        with mock.patch.object(trees, "REPO_ROOT", self.repo), mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for arm in (self.arm_file(), os.path.join(self.tmp, "no-such-arm.json")):
                with self.subTest(arm=arm):
                    code, out, err = self.run_cli("adopt", "m1", "--arm", arm)
                    self.assertEqual((code, out), (1, ""))
                    self.assertRegex(err, r"^overgear: adopt is a call of Claude's: the executor of `exec` may not run it\b")
        self.assert_nothing_adopted(c, before)


class ModuleTest(unittest.TestCase):
    def test_the_command_is_registered(self):
        cli.build_parser()
        self.assertIn("adopt", cli.COMMANDS)
        self.assertIn("adopt", cli.MODULES)

    def test_the_record_template_names_its_anchor_and_every_field_it_fills_is_given(self):
        text = slurp(os.path.join(os.path.dirname(adopt.__file__), "templates", "adopt-record.md"))
        self.assertRegex(text.splitlines()[0], r"^<!-- anchor: ## .+ -->$")
        self.assertEqual(adopt.template_anchor(text), "## What would make the models faster here")
        fields = set(re.findall(r"\{\{(\w+)\}\}", text))
        self.assertEqual(sorted(fields - set(adopt.RECORD_FIELDS)), [])
        self.assertEqual(sorted(set(adopt.RECORD_FIELDS) - fields), [])

    def test_the_anchor_exists_in_the_record_file_of_the_repository(self):
        text = slurp(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "docs", "amd-rdna3.md"))
        text_anchor = adopt.template_anchor(slurp(os.path.join(os.path.dirname(adopt.__file__), "templates", "adopt-record.md")))
        self.assertEqual(text.splitlines().count(text_anchor), 1)


if __name__ == "__main__":
    unittest.main()


class LaunchTest(AdoptBase):
    """What is adopted is what was measured. An arm is a source of the record's speed only when it ran the start as the launcher would build it now, field by field: asking for the same
    fields is not enough. The report of 2026-12-18 found DeepSeek's record citing a baseline that had run another binary, without the variable that the start sets now, and printing for the start
    the figures of the start that was gone (u2 4.0 for a start that does 5.1)."""

    def baseline(self, slug: str = "m1", runs: dict | None = None, **launch) -> Campaign:
        """A campaign whose confirm and numerics are skipped, with a baseline whose arm `llama-vulkan` ran `self.start` as it is now, changed by `launch` (fields of its arm.json); the
        calibration agrees with the baseline's u2 (100.0)."""
        self.job["engines"][0]["decode_tok_s"] = 100.5
        c = self.make_campaign(slug, confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, runs=runs, launch=launch)
        return c

    def baseline_arm(self) -> str:
        return self.arm_file("llama-vulkan", "baseline-arm.json", options={"max_context": 4096})

    def adopt_baseline(self, slug: str = "m1", **kwargs) -> dict:
        return self.adopt(slug, self.baseline_arm(), **kwargs)

    def refused(self, c: Campaign, pattern: str) -> None:
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, pattern):
            self.adopt_baseline(c.state["slug"])
        self.assert_nothing_adopted(c, before)

    def give_figures(self, directory: str, figures: dict) -> None:
        """RESULT.json of the series in `directory` with the figures of its arms (`{arm: {workload: [runs]}}`), as the series writes them."""
        path = os.path.join(directory, "RESULT.json")
        result = read_json(path)
        result["arms"] = {name: {"failed": None, "disturbed": False, "summary": {workload: stats.describe(runs) for workload, runs in runs_of.items()}} for name, runs_of in figures.items()}
        put_json(path, result)

    # ---- the start is planned as the launcher would build it now

    def test_the_start_is_planned_once_after_the_engine_is_down_and_before_anything_is_written(self):
        self.make_campaign()
        self.engine_states = ["stopping", "stopped"]
        self.adopt(root="/the/machine")
        self.assertEqual(len(self.planned), 1)
        spec, root, calls = self.planned[0]
        self.assertEqual(root, "/the/machine")  # the root of the machine that the matrix reads is passed on, as for every phase
        self.assertEqual((spec.engine, spec.options), ("llama-vulkan", {"max_context": 4096, "drafter": "mtp"}))
        self.assertEqual(calls, ["/api/status", "/api/status"])  # the launcher's engine was looked at until it was down: the matrix reads the memory that is free then; no calibration yet

    def test_a_start_that_the_launcher_cannot_build_is_refused_before_anything_is_written(self):
        c = self.make_campaign()
        before = self.commits()
        with mock.patch.object(adopt, "_plan_start", side_effect=adopt.AdoptError("the launcher cannot build the start of llama-vulkan")):
            with self.assertRaisesRegex(adopt.AdoptError, "cannot build the start"):
                self.adopt()
        self.assert_nothing_adopted(c, before)

    # ---- the baseline

    def test_a_baseline_that_ran_another_binary_without_a_variable_the_start_sets_now_is_not_the_start(self):
        """The DeepSeek case: the baseline ran before patch 0037 and the matrix's `expert_readahead` (no GGML_CPU_MOE_WILLNEED, another build of the server), and the launcher builds the start
        with both now."""
        c = self.baseline()
        self.start["env_set"]["GGML_CPU_MOE_WILLNEED"] = "1"
        self.start["binary_sha256"] = "b" * 64
        self.refused(c, r"baseline's arm llama-vulkan ran another launch than the start as the launcher would build it now \(env_set\.GGML_CPU_MOE_WILLNEED: the arm had not there, the start "
                        r"has 1; binary_sha256: the arm had a{64}, the start has b{64}\)")

    def test_each_field_of_the_launch_is_compared_and_named(self):
        words = ["18110" if word == "<port>" else word for word in START["argv"]]
        cases = {"options": ({"options": {"max_context": 4096, "drafter": "mtp", "cpu_moe_layers": 36}}, r"options\.cpu_moe_layers: the arm had 36, the start has not there"),
                 "argv": ({"argv": ["8192" if word == "4096" else word for word in words]}, r"argv: only the arm has \[\"8192\"\], only the start has \[\"4096\"\]"),
                 "order": ({"argv": [*words[:7], "--device", "Vulkan0", *words[7:9]]}, r"argv: the same words in another order"),
                 "env": ({"env_set": {}}, r"env_set\.GGML_VK_ALLOW_GRAPHICS_QUEUE: the arm had not there, the start has 1"),
                 "binary": ({"binary_sha256": "b" * 64}, r"binary_sha256: the arm had b{64}, the start has a{64}"),
                 "server": ({"server_sha256": "c" * 64}, r"server_sha256: the arm had c{64}, the start has null")}
        for index, (name, (changes, pattern)) in enumerate(cases.items()):
            with self.subTest(name):
                self.refused(self.baseline("m-%d" % index, **changes), pattern)

    def test_an_arm_that_left_no_record_of_its_launch_is_not_one_that_ran_the_start(self):
        c = self.baseline()
        os.unlink(os.path.join(c.dir, "series", "baseline", "arms", "llama-vulkan", "arm.json"))
        self.refused(c, r"baseline's arm llama-vulkan has no arm\.json .*what it ran is not known")

    def test_two_starts_that_cannot_be_told_apart_are_not_the_same_start(self):
        """A build that is not a file has no identity: an arm and a start that both lack it say nothing of each other."""
        self.start["binary_sha256"] = None
        c = self.baseline()
        self.refused(c, r"binary_sha256: the identity of the engine's binary is not known")

    def run_config_campaign(self, slug: str) -> tuple:
        """A baseline whose arm ran a launch that wrote the run configuration `state/run/strata.json` (a Strata engine's: its own arguments and variables, which `arm.json` does not hold), and
        the arm's directory and that configuration as the plan now has it."""
        config = {"args": ["--ctx", "4096", "--kv", "q4_0"], "env": {"STRATA_X": "1"}, "log": "<arm>/state/logs/engine.log"}
        self.start["run_configs"] = {"state/run/strata.json": copy.deepcopy(config)}
        self.job["engines"][0]["decode_tok_s"] = 100.5
        self.launcher_run_config(config)  # the launcher wrote the same one for its own start
        c = self.make_campaign(slug, confirm="skipped", numerics="skipped", series=False)
        arm_dir = os.path.join(self.make_baseline(c), "arms", "llama-vulkan")
        return c, arm_dir, config

    def launcher_run_config(self, config: dict, name: str = "strata.json") -> str:
        """The run configuration that the launcher writes for its own start of the model, `<state_dir>/run/<name>`, where the planned start has `<arm>/state/run/<name>` (`config` is the planned
        one: the launcher's own state directory stands where the arm's does)."""
        self.config["state_dir"] = os.path.join(self.tmp, "launcher-state")
        return write(os.path.join(self.config["state_dir"], "run", name), json.dumps({key: value.replace("<arm>/state", self.config["state_dir"]) if isinstance(value, str) else value
                                                                                       for key, value in config.items()}))

    def test_the_run_configuration_of_a_strata_engine_is_compared_from_the_arms_directory(self):
        c, arm_dir, config = self.run_config_campaign("m1")
        write(os.path.join(arm_dir, "state", "run", "strata.json"), json.dumps({**config, "log": os.path.join(arm_dir, "state", "logs", "engine.log")}))  # the arm wrote its own directory
        self.adopt_baseline()
        launch = next(line for line in slurp(self.docs).splitlines() if line.startswith("Launch: "))
        self.assertIn("ran: the options, the command line (the port and the directory of the arm left out), the variables, the identity of the binary, the run configuration are the same; and with "
                      "the launch of the calibration (record `q1` of the launcher's bench.json, which has no identity of the binary): the options, the command line (the port and the directory "
                      "of the arm left out), the variables, the run configuration that the launcher wrote for its own start (`<state>/run/strata.json`, read from its state directory) are the same.", launch)

    def test_the_run_configuration_that_the_launcher_wrote_for_its_start_is_what_the_calibration_ran(self):
        """The finding of review2-control I1: for a Strata engine every flag is in the run configuration, which the bench record has no copy of, and `_calibrated_launch` compared only
        the options, the command line and the variables of the record: a launcher that was not restarted after the configuration changed calibrated the old flags (`--promote 8` missing,
        about 0.95 of the series' figure, inside the band), and the record said the run configuration was the same."""
        c, arm_dir, config = self.run_config_campaign("m1")
        self.start["run_configs"]["state/run/strata.json"]["args"] += ["--promote", "8"]  # the user put the change in the configuration: the start as it is built now has it, and so did the arms
        write(os.path.join(arm_dir, "state", "run", "strata.json"), json.dumps({**config, "args": config["args"] + ["--promote", "8"], "log": os.path.join(arm_dir, "state", "logs", "engine.log")}))
        before = self.commits()  # the launcher was not restarted: the run configuration it wrote for its own start (`run_config_campaign`) has no `--promote 8`
        with self.assertRaisesRegex(adopt.AdoptError, r"the launcher's calibration ran another launch than the start as it would build it now.*run_configs\.state/run/strata\.json\.args: "
                                                      r"only the arm has \[\], only the start has \[\"--promote\", \"8\"\].*its record is `q1` in bench\.json; the launcher reads its own "
                                                      r"code and ~/\.config/firemine/config\.json when it starts.*`systemctl --user restart firemine-serve`"):
            self.adopt_baseline()
        self.assert_rolled_back(c, before)
        self.launcher_run_config({**config, "args": config["args"] + ["--promote", "8"]})  # restarted
        self.adopt_baseline()
        self.assertEqual(self.commits(), before + 1)

    def test_the_calibrations_run_configuration_has_the_words(self):
        """The words of the start's `config_patch` are in the run configuration that the launcher writes for its own start, which is what the calibration ran: a launcher that did not lay them (its code
        is that of before a start could hold them) measured another engine, and the refusal says to restart it."""
        patch = {"strata": {"extra_args": ["--promote", "8"]}}
        c, arm_dir, config = self.run_config_campaign("m1")
        self.make_baseline(c, config_patch=patch)
        ran = {**config, "args": config["args"] + ["--promote", "8"]}
        self.start["run_configs"]["state/run/strata.json"]["args"] += ["--promote", "8"]
        write(os.path.join(arm_dir, "state", "run", "strata.json"), json.dumps({**ran, "log": os.path.join(arm_dir, "state", "logs", "engine.log")}))
        arm = self.arm_file("llama-vulkan", "baseline-arm.json", options={"max_context": 4096}, config_patch=patch)
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"run_configs\.state/run/strata\.json\.args: only the arm has \[\], only the start has \[\"--promote\", \"8\"\].*"
                                                      r"the launcher reads its own code.*not restarted.*`systemctl --user restart firemine-serve`"):
            self.adopt(arm=arm)
        self.assert_rolled_back(c, before)
        self.launcher_run_config(ran)  # restarted
        found = self.adopt(arm=arm)
        self.assertEqual((found["start"]["config_patch"], self.start_of_model()["config_patch"]), (patch, patch))
        self.assertIn("the run configuration that the launcher wrote for its own start (`<state>/run/strata.json`, read from its state directory) are the same. The start has a configuration "
                      "change of its engine, strata.extra_args [\"--promote\", \"8\"], which is", slurp(self.docs))

    def test_a_run_configuration_that_the_launcher_did_not_write_or_that_has_another_variable_is_another_launch(self):
        c, arm_dir, config = self.run_config_campaign("m1")
        write(os.path.join(arm_dir, "state", "run", "strata.json"), json.dumps({**config, "log": os.path.join(arm_dir, "state", "logs", "engine.log")}))
        before = self.commits()
        self.launcher_run_config({**config, "env": {"STRATA_X": "2"}})
        with self.assertRaisesRegex(adopt.AdoptError, r"run_configs\.state/run/strata\.json\.env\.STRATA_X: the arm had 2, the start has 1"):
            self.adopt_baseline()
        self.assert_rolled_back(c, before)
        os.unlink(os.path.join(self.config["state_dir"], "run", "strata.json"))
        with self.assertRaisesRegex(adopt.AdoptError, r"run_configs\.state/run/strata\.json: the arm had \(no such file in the launcher's state directory\), the start has"):
            self.adopt_baseline()
        self.assert_rolled_back(c, before)

    def isolated_campaign(self) -> tuple:
        """A campaign as those of strata-nemochonk are: its arms ran `expert_profile` `off`, the option that `arms._choose` gives them, and so `--expert-profile off` in the run configuration;
        the launcher's own start of the registry's options names no such option. The campaign, and the run configuration as the plan has it."""
        planned = {"args": ["--expert-profile", "off", "--ctx", "4096", "--kv", "q4_0"], "env": {"STRATA_X": "1"}, "log": "<arm>/state/logs/engine.log"}
        self.start["run_configs"] = {"state/run/strata.json": copy.deepcopy(planned)}
        self.start["options"] = {**self.start["options"], "expert_profile": "off"}  # the planned start and what the arms ran
        self.quick = {"options": copy.deepcopy(START["options"])}  # what the launcher recorded of its own start
        self.job["engines"][0]["decode_tok_s"] = 100.5
        c = self.make_campaign("m1", confirm="skipped", numerics="skipped", series=False)
        arm_dir = os.path.join(self.make_baseline(c), "arms", "llama-vulkan")
        write(os.path.join(arm_dir, "state", "run", "strata.json"), json.dumps({**planned, "log": os.path.join(arm_dir, "state", "logs", "engine.log")}))
        return c, planned

    def adopt_isolated(self) -> dict:
        with mock.patch.object(arms, "ISOLATION_OPTIONS", {"llama-vulkan": {"expert_profile": "off"}}):
            return self.adopt_baseline()

    def test_a_launcher_that_gives_the_engine_an_expert_profile_that_the_arms_had_not_is_another_launch(self):
        """The launcher gives the engine `--expert-profile off` for a start that names no profile, as the arms ran it. One that still runs the code of before passes a file that it keeps, which
        decides the experts that go to the card first: its calibration is of another start, and no word of the option may hide that."""
        c, planned = self.isolated_campaign()
        self.launcher_run_config({**planned, "args": ["--expert-profile", "<arm>/state/nemochonk/m.eprof", *planned["args"][2:]]})
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"calibration ran another launch than the start.*run_configs\.state/run/strata\.json\.args: only the arm has "
                                                      r"\[\"<arm>/state/nemochonk/m\.eprof\"\], only the start has \[\"off\"\].*the launcher reads its own code.*not restarted"):
            self.adopt_isolated()
        self.assert_rolled_back(c, before)
        self.launcher_run_config(planned)  # restarted
        self.adopt_isolated()
        self.assertEqual(self.commits(), before + 1)

    # ---- the series

    def test_a_confirm_series_whose_new_arms_ran_another_launch_is_not_cited_and_the_baseline_is(self):
        c = self.make_campaign(series=False)
        self.make_series(c, launch={"binary_sha256": "b" * 64})  # the new arms of c1 ran an engine that was rebuilt since
        self.make_baseline(c, "best", options={"max_context": 4096, "drafter": "mtp"})  # the baseline's arm `best` ran the start
        self.job["engines"][0]["decode_tok_s"] = 100.5
        self.adopt()
        text = slurp(self.docs)
        self.assertIn("the baseline sweep of the campaign", text)
        self.assertNotIn("an A-B-B-A of the old arms", text)

    def test_when_the_series_and_the_baseline_both_ran_another_launch_every_reason_is_said(self):
        c = self.make_campaign(series=False)
        self.make_series(c, launch={"binary_sha256": "b" * 64})
        self.make_baseline(c, "best", options={"max_context": 4096, "drafter": "mtp"}, launch={"env_set": {}})
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"series c1, its new side: arm best1 ran another launch.*binary_sha256.*arm best2 ran another launch.*baseline's arm best ran another launch.*"
                                                      r"env_set\.GGML_VK_ALLOW_GRAPHICS_QUEUE.*measure the start as it is"):
            self.adopt()
        self.assert_nothing_adopted(c, before)

    def test_the_old_side_of_a_series_that_ran_the_start_is_the_source_when_the_baseline_did_not(self):
        """ds41-iq1s: the baseline ran the build before patch 0037; series s2 (arms ra1, ra2, the same request, against a lab variant) ran the start as it is."""
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, launch={"binary_sha256": "b" * 64})
        directory = self.make_series(c, "s2", new="sib", old="ra", variant="ds41-sib")
        self.give_figures(directory, {"ra1": {"u2": [5.1, 5.2, 5.3], "u5": [4.7, 4.8, 4.9]}, "ra2": {"u2": [4.9, 5.0, 5.1], "u5": [4.5, 4.6, 4.7]},
                                      "sib1": {"u2": [9.0]}, "sib2": {"u2": [9.0]}})
        self.job["engines"][0]["decode_tok_s"] = 5.1
        found = self.adopt_baseline()
        text = slurp(self.docs)
        record = text[text.index("## %s installed" % self.name):text.index(ANCHOR)]
        self.assertIn("series `s2`, an A-B-B-A that compared something else against this start", record)
        self.assertIn("its old arms `ra1`, `ra2` ran the start as it is", record)
        self.assertIn("nothing of the new side is claimed, there is no change", record)
        rows = {line.split("|")[1].strip(): [part.strip() for part in line.split("|")[2:-1]] for line in record.splitlines() if re.match(r"\| (u2|u5) \|", line)}
        self.assertEqual(rows["u2"], ["6", "5.1 [4.9-5.3]", "4.9", "old side only: nothing of the new side is claimed"])  # the mean of the two arms' medians (5.2 and 5.0)
        self.assertEqual(rows["u5"][1], "4.7 [4.5-4.9]")
        self.assertNotIn("sib1", record)  # the new arms are not in it
        self.assertEqual(self.git("log", "-1", "--format=%s").strip(), "docs(models): %s installed by overgear, u2 5.1 tok/s" % self.name)
        self.assertEqual(found["launch"]["arms"], ["ra1", "ra2"])
        self.assertEqual(found["launch"]["sid"], "s2")

    def test_an_old_side_whose_arm_ran_another_launch_or_failed_is_no_source(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, launch={"binary_sha256": "b" * 64})
        directory = self.make_series(c, "s2", new="sib", old="ra", variant="ds41-sib")
        self.put_arm(directory, "ra2", env_set={})
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"series s2, its old side: arm ra2 ran another launch.*env_set\.GGML_VK_ALLOW_GRAPHICS_QUEUE"):
            self.adopt_baseline()
        self.assert_nothing_adopted(c, before)

    def test_an_arm_that_started_no_engine_is_refused_for_the_failure_and_not_for_its_launch(self):
        """The record of an arm that was refused, or not run, is empty: `ran another launch than the start` sent the reader to measure the start again, and not to the arm that failed."""
        def refuse(directory: str, name: str, failed: str) -> None:
            planned = next(arm for arm in read_json(os.path.join(directory, "SERIES.json"))["arms"] if arm["name"] == name)
            os.unlink(os.path.join(directory, "arms", name, "arm.json"))
            arms.write_refused(series.spec_from_dict(planned), os.path.join(directory, "arms"), failed.removeprefix(arms.REFUSED_PREFIX), lambda text: None)

        refused = arms.REFUSED_PREFIX + "2.0 GiB of weights do not fit"
        not_run = arms.REFUSED_PREFIX + arms.NOT_RUN + "arm sib1 failed, so no comparison of arm ra2 can be judged"
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        refuse(self.make_baseline(c, failed=refused), "llama-vulkan", refused)
        directory = self.make_series(c, "s2", new="sib", old="ra", variant="ds41-sib")
        refuse(directory, "ra2", not_run)
        path = os.path.join(directory, "RESULT.json")
        put_json(path, {**read_json(path), "arms": {"ra2": {"failed": not_run}}})
        before = self.commits()
        with self.assertRaises(adopt.AdoptError) as raised:
            self.adopt_baseline()
        self.assertIn("series s2, its old side: arm ra2 failed: %s, and the baseline's arm llama-vulkan failed, so it has no speed to record: %s: adopt" % (not_run, refused), str(raised.exception))
        self.assertNotIn("ran another launch", str(raised.exception))
        self.assert_nothing_adopted(c, before)

    def test_the_arms_of_a_series_that_asked_for_other_fields_are_not_the_arm(self):
        """An old side is a source only for arms asked for the fields of the arm file: the same launch of another arm (a sampled one, another drafter route) says nothing of this one."""
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c, launch={"binary_sha256": "b" * 64})
        directory = self.make_series(c, "s2", new="sib", old="ra", variant="ds41-sib")
        planned = read_json(os.path.join(directory, "SERIES.json"))
        for arm in planned["arms"]:
            arm["sampled"] = True
        put_json(os.path.join(directory, "SERIES.json"), planned)
        self.give_figures(directory, {"ra1": {"u2": [5.0]}, "ra2": {"u2": [5.0]}})
        self.refused(c, r"baseline's arm llama-vulkan ran another launch")

    # ---- the calibration

    def test_the_calibration_that_agrees_with_the_series_says_so(self):
        c = self.baseline(runs={"u2": [100.0, 101.0, 99.0], "w1": [150.0, 151.0, 149.0]})
        self.job["engines"][0]["decode_tok_s"] = 150.0
        found = self.adopt_baseline()
        self.assertIn("The speed above says 150.0 tok/s for w1 of the same start: the calibration is 1.00 times it, which agrees (within 0.9 to 1.1).", slurp(self.docs))
        self.assertEqual(found["calibration"]["quick"]["reference"], {"workload": "w1", "tok_s": 150.0})  # w1 asks the calibration's own prompt: it is the figure to hold it to
        self.assertTrue(found["calibration"]["quick"]["within"])

    def test_a_speed_with_no_w1_is_not_held_to_a_calibration_that_asks_w1_and_the_record_says_so(self):
        """Nano on strata-nemochonk: w1 83.6 tok/s and u5 105.2 (code is drafted far better than prose). A confirm of u2 and u5 had its calibration (84) held to the fastest of them, 0.80 times it,
        and refused and rolled back a correct start after the 55 GB load. Like is compared with like: with no w1 in the speed the calibration is recorded and compared with nothing."""
        self.baseline(runs={"u2": [100.0, 101.0, 99.0], "u5": [150.0, 151.0, 149.0]})
        self.job["engines"][0]["decode_tok_s"] = 84.0  # 0.56 times u5, far below the band that w1 would be held to
        found = self.adopt_baseline()
        quick = found["calibration"]["quick"]
        self.assertEqual((quick["reference"], quick["ratio"], quick["within"], quick["median"]), (None, None, None, 84.0))
        self.assertEqual(quick["band"], [0.9, 1.1])
        self.assertRegex(quick["not_compared"], r"^the speed of series baseline has no w1, the prompt that the calibration asks, and the workloads it has are other prompts")
        text = slurp(self.docs)
        self.assertIn("It was not compared with the speed above: the speed of series baseline has no w1, the prompt that the calibration asks", text)
        self.assertIn("Confirm with `w1` among the workloads (`--workloads w1,u2,u5`) to have it compared.", text)
        self.assertNotIn("times it", text[text.index("Calibration:"):])
        self.assertTrue(found["commit"])

    def test_a_speed_that_has_w1_is_held_to_it_and_to_no_other_workload(self):
        self.baseline(runs={"u2": [100.0, 101.0, 99.0], "w1": [60.0, 61.0, 59.0]})
        self.job["engines"][0]["decode_tok_s"] = 84.0  # 1.4 times w1: above the band
        found = self.adopt_baseline()
        quick = found["calibration"]["quick"]
        self.assertEqual((quick["reference"], round(quick["ratio"], 2), quick["within"], quick["not_compared"]), ({"workload": "w1", "tok_s": 60.0}, 1.4, False, None))

    def test_a_phase_that_decide_would_refuse_after_the_commit_is_refused_before_anything_is_done(self):
        """`decide` refuses while a job of the campaign runs; adopt decided last, after the registry, the calibration and the commit, and left the phase running with a record that a second
        adopt then refused to write again."""
        c = self.baseline()
        before = self.commits()
        with mock.patch.object(Campaign, "_running_job", return_value="j9"), self.assertRaisesRegex(adopt.AdoptError, r"adopt would not be able to decide its phase.*job j9 still runs.*nothing was done"):
            self.adopt_baseline()
        self.assert_nothing_adopted(c, before)

    def test_adopt_asks_the_campaign_in_the_open_what_would_stop_its_decision(self):
        """The question is the campaign's public `closing_problem`, which takes the dossier's lock itself: adopt does not reach into `_closing_problem` and `_transaction`."""
        c = self.baseline()
        before = self.commits()
        with mock.patch.object(Campaign, "closing_problem", return_value="series s9 of confirm has no result") as asked, \
                self.assertRaisesRegex(adopt.AdoptError, r"adopt would not be able to decide its phase after the calibration and the commit: series s9 of confirm has no result; nothing was done"):
            self.adopt_baseline()
        asked.assert_called_once_with("adopt", True)
        self.assert_nothing_adopted(c, before)

    def test_a_calibration_three_times_the_series_is_said_to_be_no_speed_of_the_owners(self):
        """ds41-iq1s: the quick suite reads 13.2 tok/s for a start whose series say 4.0 (the same prompt again: the prompt cache, and the experts in the page cache)."""
        self.baseline(runs={"u2": [3.9, 4.0, 4.1], "u5": [2.4, 3.3, 3.8], "w1": [3.9, 4.0, 4.1]})
        self.job["engines"][0]["decode_tok_s"] = 13.2
        found = self.adopt_baseline()
        text = slurp(self.docs)
        self.assertIn("The speed above says 4.0 tok/s for w1 of the same start: the calibration is 3.30 times it, outside 0.9 to 1.1: it asks one prompt again and again, so the prompt cache and, "
                      "for a model whose experts are read from the disk, the page cache flatter it. It is not the speed of the user's requests; the table above is.", text)
        quick = found["calibration"]["quick"]
        self.assertEqual((quick["within"], round(quick["ratio"], 2), quick["band"]), (False, 3.3, [0.9, 1.1]))
        self.assertEqual(read_json(os.path.join(Campaign.open(paths.campaign_root(), "m1").dir, "adopt", "ADOPT.json"))["calibration"]["quick"], quick)

    def test_a_calibration_below_nine_tenths_of_the_series_is_no_adoption_of_that_start(self):
        c = self.baseline(runs={"u2": [3.9, 4.0, 4.1], "w1": [3.9, 4.0, 4.1]})
        self.job["engines"][0]["decode_tok_s"] = 3.0
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"calibration of the adopted start measured 3\.0 tok/s, 0\.75 times the 4\.0 tok/s that series baseline says for w1 \(below 0\.9\).*not as fast as the one that was measured"):
            self.adopt_baseline()
        self.assert_rolled_back(c, before)

    def test_an_option_that_only_overgears_arms_name_is_no_difference_of_the_calibration_and_the_record_says_that_the_launcher_does_the_same(self):
        """strata-nemochonk's arms run `expert_profile: off` (`arms._choose`), so that a run does not depend on an earlier one; the registry's start does not name it, and the launcher gives
        the engine `--expert-profile off` by itself. The calibration was refused for the name after the 55 GB load (`options.expert_profile: the arm had not there, the start has off`), for
        every arm of that engine; and the record went on saying that the adopted start reads a profile that the arms did not, which the launcher does not do."""
        _, planned = self.isolated_campaign()
        self.launcher_run_config(planned)  # the launcher gave the engine the same words
        found = self.adopt_isolated()
        self.assertNotIn("expert_profile", found["start"]["options"])  # what is adopted is the arm file's options
        self.assertEqual(found["launch"]["launch"]["options"]["expert_profile"], "off")  # what the arms ran is recorded as it was
        text = slurp(self.docs)
        launch = next(line for line in text.splitlines() if line.startswith("Launch: "))
        self.assertIn("The arms ran with `expert_profile` `off`, which overgear's arms name so that a run does not depend on an earlier one. The adopted start does not name it, and the launcher "
                      "gives the engine the same value for a start that names none: the engine's flag was compared with the rest, and only the option's name was left out of the calibration's "
                      "options.", launch)
        self.assertIn("the run configuration that the launcher wrote for its own start (`<state>/run/strata.json`, read from its state directory) are the same.", launch)
        self.assertEqual(found["launch"]["isolated"], {"expert_profile": "off"})

    def test_without_the_rule_the_same_difference_refuses_the_calibration_and_an_arm_that_named_the_option_is_compared_as_it_is(self):
        self.start["options"] = {**self.start["options"], "expert_profile": "off"}
        self.quick = {"options": copy.deepcopy(START["options"])}
        c = self.baseline()
        before = self.commits()
        with mock.patch.object(arms, "ISOLATION_OPTIONS", {}), self.assertRaisesRegex(adopt.AdoptError, r"calibration ran another launch.*options\.expert_profile: the arm had not there, the start has off"):
            self.adopt_baseline()
        self.assert_rolled_back(c, before)
        # an arm file that names the option itself is adopting it: the launcher's start has it, and nothing is set aside
        spec = adopt._arm(self.arm_file(options={"max_context": 4096, "expert_profile": "off"}), self.descriptor["id"])
        view, isolated = adopt._launcher_view(self.start, spec)
        self.assertEqual((view["options"]["expert_profile"], isolated), ("off", {}))

    def test_the_calibration_must_have_run_the_launch_that_was_compared(self):
        c = self.baseline()
        self.quick = {"argv": ["8192" if word == "4096" else word for word in ["18110" if word == "<port>" else word for word in START["argv"]]]}
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"calibration ran another launch than the start.*argv: only the arm has \[\"8192\"\], only the start has \[\"4096\"\].*record is `q1` in bench\.json; "
                                                      r"the launcher reads its own code.*`systemctl --user restart firemine-serve`"):  # llama.cpp's flags are in the command line: the same cause, the same way out
            self.adopt_baseline()
        self.assert_rolled_back(c, before)

    def test_the_calibration_without_a_record_of_its_own_is_refused(self):
        c = self.baseline()
        self.quick = None  # the launcher wrote no `quick` record
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"bench\.json has no `quick` record of .* on llama-vulkan written by the calibration for the adopted start \(median 100\.5 tok/s"):
            self.adopt_baseline()
        self.assert_rolled_back(c, before)

    def test_the_launcher_names_its_own_state_directory_where_an_arm_names_its_own(self):
        """A Strata engine's command line has the run configuration's path, in the state directory of the launcher or of the arm: neither is what tells two starts apart."""
        self.start["argv"] = [*START["argv"], "--config", "<arm>/state/run/strata.json"]
        self.config["state_dir"] = "/home/owner/.local/state/firemine"
        c = self.baseline()
        self.quick = {"argv": ["18110" if word == "<port>" else word for word in START["argv"]] + ["--config", "/home/owner/.local/state/firemine/run/strata.json"]}
        arm_dir = os.path.join(c.dir, "series", "baseline", "arms", "llama-vulkan")
        put_json(os.path.join(arm_dir, "arm.json"), self.arm_json("llama-vulkan", argv=["18110" if word == "<port>" else word for word in START["argv"]] + ["--config", os.path.join(arm_dir, "state", "run", "strata.json")]))
        self.adopt_baseline()
        self.assertIn("the command line (the port and the directory of the arm left out)", slurp(self.docs))

    # ---- the record

    def test_the_quantization_of_a_split_file_is_said_by_its_name_and_its_tensors(self):
        """docs/amd-rdna3.md said 'Quantization Q8_0' for DeepSeek's UD-IQ1_S: the header of the first shard, which holds only metadata."""
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False, quant="Q8_0")
        self.make_baseline(c)
        path = "/models/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-GGUF/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf"
        put_json(os.path.join(c.dir, "intake.json"), {"slug": "m1", "context": 4096, "model": {
            "id": self.descriptor["id"], "name": "DeepSeek-V4.1-Flash-1214", "path": path, "arch": "deepseek4", "file_type": "Q8_0",
            "quant": {"label": "x", "formats": {"IQ4_NL": 110.6e9, "IQ1_S": 77.9e9, "IQ2_XXS": 37.4e9, "Q8_0": 0.49e9, "F32": 1e6}}}})
        self.job["engines"][0]["decode_tok_s"] = 100.5
        self.adopt_baseline()
        text = slurp(self.docs)
        cell = next(line for line in text.splitlines() if line.startswith("| Quantization |"))
        self.assertEqual(cell, "| Quantization | general.file_type Q8_0 in its header and the word UD-IQ1_S in its name; the campaign's quantization is Q8_0; the tensors by size: "
                               "IQ4_NL 110.6 GB, IQ1_S 77.9 GB, IQ2_XXS 37.4 GB, Q8_0 0.5 GB |")

    def test_the_tensors_that_the_adopted_engine_serves_in_another_type_are_in_the_quantization_cell(self):
        """strata-q4 serves a file's BF16 matrices as Q8_0 and nothing measures the difference: the intake says it (`phases.requantized`, the engine's row of `intake.json`), and the record
        of the adoption must not say `Quantization Q8_0` of a file whose weights the engine does not run as they are. Only the row of the engine that is adopted counts."""
        served = {"tensors": 250, "from": "BF16", "to": "Q8_0", "bytes": 6 * 2**30, "rule": "core/native_dense.cpp bf16_as_q8_0 (#4741) of the pinned checkout", "measured": False}
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c)
        put_json(os.path.join(c.dir, "intake.json"), {"slug": "m1", "context": 4096, "model": {"id": self.descriptor["id"], "name": "Qwen4-35B-A3B", "path": self.target_path,
                                                                                                "arch": "qwen4moe", "file_type": "Q8_0"},
                                                    "engines": {"strata-q4": {"requantized": {**served, "tensors": 7}}, "llama-vulkan": {"requantized": served}}})
        self.job["engines"][0]["decode_tok_s"] = 100.5
        self.adopt_baseline()
        cell = next(line for line in slurp(self.docs).splitlines() if line.startswith("| Quantization |"))
        self.assertTrue(cell.endswith("; the engine llama-vulkan serves 250 BF16 tensors of the file (6.0 GiB) as Q8_0 (core/native_dense.cpp bf16_as_q8_0 (#4741) of the pinned checkout), "
                                      "and nothing measures the difference: whether that is acceptable is the user's decision |"), cell)
        self.assertNotIn("7 BF16", cell)

    def test_an_intake_row_that_serves_every_tensor_as_the_file_has_it_adds_nothing_to_the_cell(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c)
        put_json(os.path.join(c.dir, "intake.json"), {"slug": "m1", "context": 4096, "model": {"id": self.descriptor["id"], "name": "Qwen4-35B-A3B", "path": self.target_path,
                                                                                                "arch": "qwen4moe", "file_type": "Q8_0"},
                                                    "engines": {"llama-vulkan": {"requantized": None}, "strata-q4": {"requantized": None}}})
        self.job["engines"][0]["decode_tok_s"] = 100.5
        self.adopt_baseline()
        cell = next(line for line in slurp(self.docs).splitlines() if line.startswith("| Quantization |"))
        self.assertNotIn("serves", cell)

    def test_an_intake_whose_requantized_row_cannot_be_read_refuses_before_anything_is_written(self):
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c)
        put_json(os.path.join(c.dir, "intake.json"), {"slug": "m1", "context": 4096, "model": {"id": self.descriptor["id"], "name": "Qwen4-35B-A3B", "path": self.target_path,
                                                                                                "arch": "qwen4moe", "file_type": "Q8_0"},
                                                    "engines": {"llama-vulkan": {"requantized": {"tensors": "many"}}}})
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"intake\.json cannot be read as an intake: the requantized row of llama-vulkan"):
            self.adopt_baseline()
        self.assert_nothing_adopted(c, before)

    def test_a_model_is_called_by_its_file_when_its_header_names_another_thing(self):
        """`Hf_Nano_Src` is the `general.name` of the NemoChonk Nano file: the heading, the commit's subject and the user's line are made from what the model is."""
        c = self.make_campaign(confirm="skipped", numerics="skipped", series=False)
        self.make_baseline(c)
        path = "/models/NemoChonk-Nano-95B-A7B-Heretic-GGUF/MXFP4_MOE/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
        put_json(os.path.join(c.dir, "intake.json"), {"slug": "m1", "context": 4096, "model": {"id": self.descriptor["id"], "name": "Hf_Nano_Src", "path": path, "arch": "nemochonk"}})
        self.job["engines"][0]["decode_tok_s"] = 100.5
        found = self.adopt_baseline()
        self.assertEqual(found["record_heading"], "## NemoChonk-Nano-95B-A7B-Heretic installed by overgear (2026-12-15)")
        self.assertEqual(self.git("log", "-1", "--format=%s").strip(), "docs(models): NemoChonk-Nano-95B-A7B-Heretic installed by overgear, u2 100.0 tok/s")
        self.assertIn("Installato NemoChonk-Nano-95B-A7B-Heretic: u2 100.0 tok/s", self.notes[-1])
        self.assertNotIn("Hf_Nano_Src", slurp(self.docs))

    def test_the_machine_the_speed_was_measured_on_is_in_the_record(self):
        c = self.baseline(machine_state=MACHINE, vram_before=27_947_008)
        self.adopt_baseline()
        self.assertIn("Machine: arm `llama-vulkan`: kernel 7.2.9-2-cachyos; gpu power profile COMPUTE; gpu dpm level manual; gpu power cap 305 W; gpu link 16.0 GT/s PCIe x16; cpu governor "
                      "performance; cpu epp performance; thp always; 27 MiB of VRAM in use before the start.", slurp(self.docs))

    def test_arms_of_the_same_machine_are_one_group_and_the_others_are_apart(self):
        text = adopt._machine_text([("a1", {"machine_state": MACHINE, "vram_before": 2 ** 20}), ("a2", {"machine_state": {**MACHINE, "boot_id": "y"}, "vram_before": 2 ** 20}),
                                    ("a3", {"machine_state": {**MACHINE, "gpu_power_profile": "VIDEO"}, "vram_before": 2 ** 20}), ("a4", {"vram_before": None})])
        self.assertEqual(text.count(" | "), 2)  # three groups: a boot is not a difference, the power profile is, and an arm with no state is apart
        self.assertIn("arms `a1`, `a2`: kernel", text)
        self.assertIn("arm `a3`: kernel 7.2.9-2-cachyos; gpu power profile VIDEO", text)
        self.assertIn("arm `a4`: no machine state was recorded (the arm is older than the record of it); no figure of VRAM in use before the start.", text)

    def test_the_numerics_of_an_arm_planned_for_another_launch_say_nothing_of_this_one(self):
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.numerics_plan(argv=["/engines/llama-server", "--model", "/models/m.gguf", "-c", "8192"]))
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"numerics of arm best were made on another launch than the start.*argv: only the arm has \[\"8192\"\].*PLAN\.json"):
            self.adopt()
        self.assert_nothing_adopted(c, before)

    def test_a_pass_for_other_variables_is_not_of_this_start(self):
        """A variable chooses kernels as a flag does: the numerics of an arm that set one switch say nothing of a start that sets another, whose command line is the same."""
        c = self.make_campaign()
        self.start["env_set"] = {"GGML_VK_NEW_SWITCH": "1"}
        for name in ("best1", "best2"):  # the series measured the start as it is now
            self.put_arm(os.path.join(c.dir, "series", "c1"), name)
        put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.numerics_plan(env={"GGML_VK_OLD_SWITCH": "1"}))
        before = self.commits()
        with self.assertRaisesRegex(adopt.AdoptError, r"numerics of arm best were made on another launch than the start.*\(env_set\.GGML_VK_NEW_SWITCH: the arm had not there, the start has 1; "
                                                      r"env_set\.GGML_VK_OLD_SWITCH: the arm had 1, the start has not there, in .*PLAN\.json\)"):
            self.adopt()
        self.assert_nothing_adopted(c, before)

    def test_a_numerics_plan_that_does_not_hold_the_arm_is_refused(self):
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.numerics_plan(arm="other"))
        with self.assertRaisesRegex(adopt.AdoptError, r"cannot be read as a numerics plan that holds arm best"):
            self.adopt()

    def strata_q4_campaign(self, slug: str = "m1", confirmed: dict | None = None, base: dict | None = None, **fields) -> Campaign:
        """A campaign whose confirm series judged the arm `best` on strata-q4 (with the fields `confirmed` changed), which the launcher calibrates, and whose numerics gated an arm of that name with
        `fields` changed, against a base that has them too, but for the fields of `base`."""
        self.engine = self.job["engines"][0]["engine"] = self.job["choice"] = "strata-q4"
        c = self.make_campaign(slug, series=False)
        self.make_series(c, engine="strata-q4", **(confirmed or {}))
        put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.strata_numerics_plan(base, **fields))
        return c

    def sized(self, experts: str | None) -> dict:
        """The options of `arm_dict` with a number for the expert cache (None: the engine's own size, as the arm of a series has it)."""
        return {"options": {"max_context": 4096, "drafter": "mtp", **({} if experts is None else {"expert_cache": experts})}}

    def flags(self, *words: str) -> dict:
        """A `config_patch` that adds `words` to the engine's own flags."""
        return {"config_patch": {"strata_q4": {"extra_args": list(words)}}}

    def test_a_pass_of_a_strata_q4_arm_with_another_spec_is_not_of_this_start(self):
        """Its run is made in the reproducible mode, whose launch is no start's: the arm that the plan holds is what can be held to the arm that is adopted."""
        cases = {"options": ({"options": {"max_context": 4096}}, r"options\.drafter: the arm had not there, the start has mtp"),
                 "config_patch": ({"config_patch": {"strata_q4": {"kv_type": "fp16"}}}, r"config_patch: the arm had \{.*fp16.*\}, the start has null"),
                 "variant": ({"variant": "strata-q4-0123456789ab"}, r"variant: the arm had strata-q4-0123456789ab, the start has null")}
        for index, (name, (fields, pattern)) in enumerate(cases.items()):
            with self.subTest(name):
                c = self.strata_q4_campaign("m-%d" % index, **fields)
                before = self.commits()
                with self.assertRaisesRegex(adopt.AdoptError, r"numerics of arm best were made of another arm than the one that is adopted \(%s, in .*PLAN\.json\)" % pattern):
                    self.adopt("m-%d" % index, self.arm_file(engine="strata-q4"))
                self.assert_nothing_adopted(c, before)

    def test_the_record_of_a_strata_q4_arm_says_what_of_its_numerics_was_compared(self):
        self.strata_q4_campaign()
        self.adopt(arm=self.arm_file(engine="strata-q4"))
        self.assertIn("Its run was made in the engine's reproducible mode, whose launch is not the start's, so the arm of its plan was compared and not the launch: it is the adopted arm "
                      "(model_id, engine, options, extra_argv, env, sampled, draft_route, config_patch, variant).", slurp(self.docs))

    def test_a_size_of_the_expert_cache_that_the_base_had_too_is_a_condition_of_the_numerics_and_the_record_says_it(self):
        """Phase 9 orders it, because `auto` follows the VRAM that is free and two caches of different sizes are not comparable. The arm that `confirm` judged does not have it: were it a difference, no arm file
        could be adopted, because the one that has it is no arm of the series."""
        self.strata_q4_campaign(**self.sized("11000"))
        found = self.adopt(arm=self.arm_file(engine="strata-q4"))
        self.assertEqual(found["start"], {"engine": "strata-q4", "options": {"max_context": 4096, "drafter": "mtp"}, "config_patch": None})  # a condition of the measurement, and none of the start
        self.assertIn("it is the adopted arm (model_id, engine, options, extra_argv, env, sampled, draft_route, config_patch, variant), run with `expert_cache` 11000 like the base of the plan: a "
                      "condition of the measurement, which the start does not have.", slurp(self.docs))

    def test_a_pcie_share_that_the_base_had_too_is_a_condition_of_the_numerics_and_the_record_says_it(self):
        """`numerics.check_pcie_mode` refuses the arm that `confirm` judged, whose `--pcie-mode` alone differs from the base's, until both are given a share of the misses."""
        direct = self.flags("--pcie-mode", "direct")
        self.strata_q4_campaign(confirmed=direct, base=self.flags("--pcie-frac", "0.15"), **self.flags("--pcie-mode", "direct", "--pcie-frac", "0.15"))
        found = self.adopt(arm=self.arm_file(engine="strata-q4", **direct))
        self.assertEqual(found["start"]["config_patch"], direct["config_patch"])
        self.assertIn(", variant), run with `--pcie-frac` 0.15 like the base of the plan: a condition of the measurement, which the start does not have.", slurp(self.docs))

    def test_the_conditions_of_the_numerics_are_set_aside_however_the_arm_writes_what_it_leaves_to_the_engine(self):
        both = {**self.sized("11000"), **self.flags("--pcie-frac", "0.15")}
        c = self.strata_q4_campaign(**both)
        said = "run with `expert_cache` 11000 and `--pcie-frac` 0.15 like the base of the plan: conditions of the measurement, which the start does not have."
        for name, fields in (("nothing of them", {}), ("the engine's own size by its name", self.sized("auto")), ("an empty patch", {"config_patch": {"strata_q4": {"extra_args": []}}}),
                             ("the base of the plan is the adopted arm", {"name": "base"})):
            with self.subTest(name):
                spec = arms.ArmSpec(**{"extra_argv": [], "env": {}, "workloads": ["w1"], **self.arm_dict(engine="strata-q4"), **fields})
                self.assertIn(said, adopt._numerics_launch(c, spec, self.start))

    def test_an_expert_cache_that_the_plan_leaves_to_the_engine_is_no_condition(self):
        """`auto` is what the engine does with an arm that names no size, and an arm file made from the matrix's row has the word: the record says nothing of a condition, because there was none."""
        c = self.strata_q4_campaign()
        for planned, base, adopted in (("auto", "auto", "auto"), ("auto", "auto", None), (None, None, "auto"), ("auto", None, None)):
            with self.subTest(planned=planned, base=base, adopted=adopted):
                put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.strata_numerics_plan(self.sized(base), **self.sized(planned)))
                spec = arms.ArmSpec(**{"extra_argv": [], "env": {}, "workloads": ["w1"], **self.arm_dict(engine="strata-q4"), **self.sized(adopted)})
                self.assertRegex(adopt._numerics_launch(c, spec, self.start), r"it is the adopted arm \([^()]*, variant\)\.$")

    def test_what_is_no_condition_of_the_strata_q4_numerics_is_still_another_arm(self):
        """The two settings are set aside when phase 9 can have given them: to the base and to the arm alike, and for an adopted arm that leaves them to the engine."""
        share, half, lost = self.flags("--pcie-frac", "0.15"), self.flags("--pcie-frac", "0.5"), {"config_patch": {"strata_q4": {"extra_args": ["--pcie-frac", "0.15"], "kv_type": None}}}
        cases = {"a size that the arm alone has": ({}, self.sized(None), self.sized("11000"), r"options\.expert_cache: the arm had 11000, the start has not there"),
                 "a size that is not the base's": ({}, self.sized("9000"), self.sized("11000"), r"options\.expert_cache: the arm had 11000, the start has not there"),
                 "a size beside the adopted arm's own": (self.sized("9000"), {}, self.sized("11000"), r"options\.expert_cache: the arm had 11000, the start has 9000"),
                 "a share that the arm alone has": ({}, {"config_patch": None}, share, r"config_patch: the arm had \{.*0\.15.*\}, the start has null"),
                 "a share that is not the base's": ({}, half, share, r"config_patch: the arm had \{.*0\.15.*\}, the start has null"),
                 "a share beside the adopted arm's own": (half, {}, share, r"config_patch\.strata_q4\.extra_args: only the arm has \[\"0\.15\"\], only the start has \[\"0\.5\"\]"),
                 "a key that the patch takes away beside the share": ({}, {}, lost, r"config_patch: the arm had \{\"strata_q4\": \{\"kv_type\": null\}\}, the start has null")}
        for index, (name, (confirmed, base, fields, pattern)) in enumerate(cases.items()):
            with self.subTest(name):
                c = self.strata_q4_campaign("m-%d" % index, confirmed=confirmed, base=base, **fields)
                before = self.commits()
                with self.assertRaisesRegex(adopt.AdoptError, r"numerics of arm best were made of another arm than the one that is adopted \(%s, in .*PLAN\.json\)" % pattern):
                    self.adopt("m-%d" % index, self.arm_file(engine="strata-q4", **confirmed))
                self.assert_nothing_adopted(c, before)

    def test_a_strata_q4_plan_that_does_not_hold_an_arm_is_refused_with_its_path(self):
        c = self.strata_q4_campaign()
        plan = self.strata_numerics_plan()
        plan["arms"][0]["spec"]["speed"] = 1
        put_json(os.path.join(c.dir, "numerics", "PLAN.json"), plan)
        with self.assertRaisesRegex(adopt.AdoptError, r"PLAN\.json cannot be read as a numerics plan that holds arm best: .*unknown field speed"):
            self.adopt(arm=self.arm_file(engine="strata-q4"))

    def test_a_refusal_of_the_numerics_names_no_command_that_refuses(self):
        """A phase that is done takes neither `numerics` nor `skip` nor `reopen`: a driver that works alone and is told to run one of them tries it and stops."""
        c = self.make_campaign()
        put_json(os.path.join(c.dir, "numerics", "PLAN.json"), self.numerics_plan(argv=["/engines/llama-server", "-c", "8192"]))
        with self.assertRaises(adopt.AdoptError) as launch:
            self.adopt()
        put_json(os.path.join(c.dir, "numerics", "NUMERICS.json"), self.numerics_doc(arm="another"))
        with self.assertRaises(adopt.AdoptError) as gated:
            self.adopt()
        for name, error in (("another launch", launch.exception), ("not gated", gated.exception)):
            with self.subTest(name):
                self.assertNotRegex(str(error), r"run `?scripts/overgear numerics|or skip the phase")
                self.assertRegex(str(error), r"\), and this campaign cannot make its numerics again, because the phase is decided \(`numerics`, `skip` and `reopen` refuse it\): adopt .*a new campaign \(scripts/overgear new\)$")
        for command in (lambda: c.require_startable("numerics"), lambda: c.skip("numerics", "why", force="why"), lambda: c.reopen("numerics", "why")):  # the sentence is true
            with self.assertRaises(CampaignError):
                command()


class DecodeTimeTest(AdoptBase):
    """The change that the table shows is a median of the speeds of single requests; the decode time of all the requests (tokens over seconds) is beside it (04-timing-semantics, F3), and it is
    the series' own figure (`seriesresult.decode_time`: the one RESULT.md prints), not a second computation of it."""

    def request(self, speed: float, tokens: int, place: int = 0, workload: str = "u2", **fields) -> dict:
        return {"workload": workload, "timed": True, "decode_tok_s": speed, "completion_tokens": tokens, "decode_source": "stream", "prompt_sha": "prompt-%d" % place,
                "engine": {"kfd_pauses": {"count": 0}}, **fields}

    def series(self, old: list, new: list, workload: str = "u2", slug: str = "m1") -> str:
        """A series whose arms (`base1`, `base2`; `best1`, `best2`) each made the requests `old` or `new`, judged on `workload` by the median of their speeds."""
        c = self.make_campaign(slug, series=False)
        speeds = lambda requests: [request["decode_tok_s"] for request in requests]  # noqa: E731
        directory = self.make_series(c, cells={workload: cell({"base1": speeds(old), "base2": speeds(old)}, {"best1": speeds(new), "best2": speeds(new)})})
        for name in ("base1", "base2"):
            self.put_arm(directory, name, requests=old)
        for name in ("best1", "best2"):
            self.put_arm(directory, name, requests=new)
        return directory

    def rows(self, directory: str, workload: str = "u2") -> dict:
        return {row["workload"]: row for row in adopt._rows(read_json(os.path.join(directory, "RESULT.json"))["compare"][0], directory, ["base1", "base2"], ["best1", "best2"])}[workload]

    def test_the_decode_time_weighs_each_request_by_its_tokens(self):
        """A short request that gains much and a long one that does not: the median of the speeds says +66.7 %, the time the whole answers took +5.8 %. A stream's speed is over one
        token fewer than it streamed (the first marks the start of the span), as the series counts it."""
        directory = self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)])
        row = self.rows(directory)
        self.assertAlmostEqual(row["change"], 66.667, places=2)
        self.assertAlmostEqual(row["time"], (99 / 100 + 399 / 50) / (99 / 200 + 399 / 50) * 100 - 100, places=2)  # 498 tokens in 8.97 s against in 8.475 s, by hand (the series rounds its speeds)
        self.assertAlmostEqual(row["time"], 5.84, places=2)

    def test_it_is_the_figure_that_the_series_prints_and_there_is_no_second_computation_of_it(self):
        directory = self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)])
        found = read_json(os.path.join(directory, "RESULT.json"))
        entry = {"old": ["base1", "base2"], "new": ["best1", "best2"]}
        results = {name: read_json(os.path.join(directory, "arms", name, "arm.json")) for name in entry["old"] + entry["new"]}
        wanted = seriesresult.decode_time(entry, seriesresult.left(entry, "u2", results))["rel"] * 100
        self.assertEqual(adopt._decode_time(directory, entry["old"], entry["new"], "u2"), wanted)
        self.assertFalse(hasattr(adopt, "_tokens"))
        self.assertIn("u2", found["compare"][0])

    def test_it_is_in_the_record_beside_the_change(self):
        self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)])
        self.adopt()
        text = slurp(self.docs)
        row = next(line for line in text.splitlines() if line.startswith("| u2 |"))
        self.assertEqual([part.strip() for part in row.split("|")[4:6]], ["+66.7 %", "+5.8 %"])

    def with_read_cell(self, directory: str, workload: str = "u2") -> None:
        """The cell `<workload>.read` that `series` writes beside the decode cell when every arm has a cold read of the workload: the old arms read at 677 and 690 tok/s and the new at 840 and 852."""
        path = os.path.join(directory, "RESULT.json")
        result = read_json(path)
        result["compare"][0][workload + ".read"] = cell({"base1": [677.0], "base2": [690.0]}, {"best1": [840.0], "best2": [852.0]})
        put_json(path, result)

    def test_a_read_cell_is_a_row_of_the_table_with_its_change_and_no_decode_time(self):
        """The prompt reading of a workload is a speed the series judges (`stats.READ_SUFFIX`) and the record's table shows it with the decode of the same workload; the decode time is of tokens
        generated, and a read has none."""
        directory = self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)])
        self.with_read_cell(directory)
        with mock.patch.object(adopt, "_decode_time", wraps=adopt._decode_time) as decode_time:
            rows = {row["workload"]: row for row in adopt._rows(read_json(os.path.join(directory, "RESULT.json"))["compare"][0], directory, ["base1", "base2"], ["best1", "best2"])}
        self.assertEqual([call.args[3] for call in decode_time.call_args_list], ["u2"])  # the decode time is not asked of a read: it has no tokens generated
        self.assertEqual(list(rows), ["u2", "u2.read"])  # the user's own workloads first, and a read cell after its workload
        read = rows["u2.read"]
        self.assertEqual((read["word"], read["judged"], read["time"]), ("faster", True, None))
        self.assertAlmostEqual(read["old"], 683.5)
        self.assertAlmostEqual(read["new"], 846.0)
        self.assertAlmostEqual(read["change"], (846.0 - 683.5) / 683.5 * 100, places=3)
        self.assertIsNotNone(rows["u2"]["time"])

    def test_it_is_in_the_record_beside_the_decode_of_its_workload(self):
        self.with_read_cell(self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)]))
        self.adopt()
        lines = [line for line in slurp(self.docs).splitlines() if line.startswith("| u2")]
        self.assertEqual([line.split("|")[1].strip() for line in lines], ["u2", "u2.read (prompt reading)"])  # the table says that a read row is not a decode speed
        self.assertEqual([part.strip() for part in lines[1].split("|")[2:6]], ["683.5", "846.0", "+23.8 %", "n/a"])

    def test_the_record_says_that_a_read_row_is_prompt_tokens_a_second_and_not_a_decode_speed(self):
        """The text over the table said `The figures are decode tok/s` and, of w4, that the engine's caches flatter it: false of a row of several hundred prompt tokens a second that counts a cold
        read (review3 I4, need (b) of plan6-read). A record whose series has no read row says what it said."""
        self.with_read_cell(self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)]))
        self.adopt()
        text = slurp(self.docs)
        self.assertIn("The figures are decode tok/s, except the prompt readings named below: the mean of the medians of the arms of each side", text)
        self.assertIn("The rows `u2.read` are not decode speeds, and what the note above says of repeated prompts is not true of them: a row `<workload>.read` is the prompt reading of the workload, "
                      "in prompt tokens that the server read a second by the client's clock", text)
        self.assertIn("so no cache flatters it, and it has no decode time, because a read generates no tokens.", text)

    def test_a_record_with_no_read_row_does_not_speak_of_one(self):
        self.series([self.request(100.0, 100), self.request(50.0, 400, 1)], [self.request(200.0, 100), self.request(50.0, 400, 1)])
        self.adopt()
        text = slurp(self.docs)
        self.assertIn("The figures are decode tok/s: the mean of the medians of the arms of each side", text)
        self.assertNotIn("prompt reading", text)

    def test_a_read_row_is_named_for_what_it_is_wherever_a_row_is_named(self):
        self.assertEqual(adopt._named({"workload": "w4.read"}), "w4.read (prompt reading)")
        self.assertEqual(adopt._named({"workload": "w4"}), "w4")
        self.assertEqual(adopt._read_note([{"workload": "u2"}, {"workload": "w4"}]), "")

    def test_a_request_that_the_driver_paused_in_any_arm_is_left_out_of_every_arm(self):
        old = [self.request(100.0, 100), self.request(50.0, 400, 1)]
        new = [self.request(200.0, 100), self.request(5.0, 400, 1, engine={"kfd_pauses": {"count": 3}})]  # the second request of the new arms lost its speed to a pause
        row = self.rows(self.series(old, new))
        self.assertAlmostEqual(row["time"], 100.0, places=2)  # the first requests alone: 99 tokens at 100 against at 200 tok/s

    def test_the_tokens_of_a_request_of_the_engines_own_speed_are_the_ones_the_engine_counted_whole(self):
        """`cc`: the speed is the engine's, over its own count, the first token included: `completion_tokens`, not one fewer as the stream's is."""
        counted = lambda speed, tokens, place: self.request(speed, tokens, place, "cc", decode_source="engine")  # noqa: E731
        directory = self.series([counted(100.0, 100, 0), counted(50.0, 400, 1)], [counted(200.0, 100, 0), counted(50.0, 400, 1)], "cc")
        self.assertAlmostEqual(self.rows(directory, "cc")["time"], (100 / 100 + 400 / 50) / (100 / 200 + 400 / 50) * 100 - 100, places=2)
        self.assertAlmostEqual(self.rows(directory, "cc")["time"], 5.882, places=2)

    def test_arms_that_made_other_requests_are_judged_on_the_ones_they_have_in_common_as_the_verdict_is(self):
        directory = self.series([self.request(100.0, 100)], [self.request(200.0, 100), self.request(50.0, 100, 1)])
        self.assertAlmostEqual(self.rows(directory)["time"], 100.0, places=2)  # the first request only: the second has no arm of the other side to be compared with

    def test_nothing_is_said_of_an_arm_that_left_no_record_or_no_request(self):
        directory = self.series([self.request(100.0, 100)], [self.request(200.0, 100)])
        os.unlink(os.path.join(directory, "arms", "best2", "arm.json"))
        self.assertIsNone(self.rows(directory)["time"])  # an arm that has no arm.json
        self.assertIsNone(adopt._decode_time(directory, ["base1", "base2"], ["best1"], "w5"))  # a workload that no arm ran


def launcher_start(config: dict, model_id: str, root: str) -> dict:
    """What `adopt._plan_start` says of a start (without the identities), of the launch that the launcher makes of the start that the registry has for the model: `App.start_plan` is asked for one that
    names no engine and no options."""
    app = firemine_cli.local_app(config)
    entry = app.registry.get(model_id)
    plan = app.start_plan(entry, None, None, hardware.probe(root, rocm_path=config["rocm_path"]))
    launch = plan["adapter"].build_launch(entry, plan["config"], 18110)
    state = config["state_dir"]
    return {"options": plan["config"], "argv": adopt._words(launch.argv, {state: "<arm>/state"}), "env_set": launch.env_set,
            "run_configs": {"state/" + os.path.relpath(path, state): json.loads(text.replace(state, "<arm>/state")) for path, text in launch.files.items()}}


class PlannerTest(ArmsBase):
    """`adopt._plan_start` on the fake machine of the arms: the start that adopt compares is the launch that an arm of the same spec really ran."""

    def planned(self, spec, config) -> dict:
        return adopt._plan_start(spec, config, self.root, None)

    def test_the_plan_is_what_an_arm_of_the_same_spec_ran(self):
        config = self.config(self.fake_llama("--fake-chunks", "6"))
        spec = self.spec(workloads=["w2"])
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), config)
        self.assertIsNone(result["failed"], result["failed"])
        start = self.planned(spec, config)
        ran = adopt._arm_start(os.path.join(self.out, "a1"), result, start["run_configs"])
        self.assertEqual(adopt._differences(ran, start), [])
        self.assertIn("<port>", start["argv"])  # the port is the one thing that a start chooses for itself
        self.assertEqual(start["options"], result["options"])
        self.assertEqual(len(start["binary_sha256"]), 64)

    def test_the_plan_writes_nothing_and_starts_nothing(self):
        config = self.config(self.fake_llama())
        before = sorted(os.listdir(self.work))
        self.planned(self.spec(), config)
        self.assertEqual(sorted(os.listdir(self.work)), before)

    def test_a_rebuilt_engine_is_another_start(self):
        config = self.config(self.fake_llama("--fake-chunks", "6"))
        spec = self.spec(workloads=["w2"])
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), config)
        with open(config["llama"]["llama-vulkan"]["server_bin"], "a", encoding="utf-8") as stream:
            stream.write("# rebuilt\n")
        start = self.planned(spec, config)
        differing = adopt._differences(adopt._arm_start(os.path.join(self.out, "a1"), result, start["run_configs"]), start)
        self.assertEqual(len(differing), 1)
        self.assertRegex(differing[0], r"^binary_sha256: the arm had [0-9a-f]{64}, the start has [0-9a-f]{64}$")

    def test_a_variable_that_an_adapter_sets_now_is_another_start(self):
        config = self.config(self.fake_llama("--fake-chunks", "6"))
        spec = self.spec(workloads=["w2"])
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), config)
        config["llama"]["llama-vulkan"]["env"] = {"GGML_CPU_MOE_WILLNEED": "1"}
        start = self.planned(spec, config)
        differing = adopt._differences(adopt._arm_start(os.path.join(self.out, "a1"), result, start["run_configs"]), start)
        self.assertEqual(differing, ["env_set.GGML_CPU_MOE_WILLNEED: the arm had not there, the start has 1"])

    def test_the_launcher_makes_of_the_adopted_start_the_launch_that_was_planned_for_it(self):
        """What is compared with the arms is what the launcher starts, `config_patch` included; of a patch that the configuration holds in part each word is there once, in the plan and in the start."""
        config = self.config(self.fake_llama())
        config["llama"]["llama-vulkan"]["extra_args"] = ["--poll", "0"]
        patch = {"llama": {"llama-vulkan": {"extra_args": ["--poll", "0"], "kv_type": "q8_0", "env": {"GGML_VK_X": "1"}}}}
        spec = ncnumerics.start_arm(config, self.spec(config_patch=patch))
        planned = self.planned(spec, config)
        Registry(config["data_dir"]).set_start(self.model_id, {"engine": spec.engine, "options": spec.options, "config_patch": spec.config_patch})  # as `adopt` writes it
        self.assertEqual({key: planned[key] for key in ("options", "argv", "env_set", "run_configs")}, launcher_start(config, self.model_id, self.root))
        self.assertEqual((planned["argv"].count("--poll"), planned["argv"][planned["argv"].index("-ctk") + 1], planned["env_set"]["GGML_VK_X"]), (1, "q8_0", "1"))

    def test_a_start_that_the_launcher_refuses_is_an_adopt_error(self):
        with self.assertRaisesRegex(adopt.AdoptError, r"the launcher cannot build the start of llama-vulkan with \{.*\} as it would now: no usable registered model"):
            self.planned(self.spec(model_id="nope"), self.config(self.fake_llama()))


class StrataPlannerTest(ArmsBase):
    """The same for a Strata engine, whose own arguments are in a run configuration that the launch writes and `arm.json` does not hold."""

    def setUp(self):
        super().setUp()
        self.write_meminfo(avail_kb=56 * 1024 * 1024)
        fake = helpers.q4_adapter(self.work)
        os.makedirs(os.path.join(self.work, "qwen4"))
        model = helpers.q4_model(os.path.join(self.work, "qwen4"), **{"general.file_type": 12})
        Registry(os.path.join(self.work, "data")).add(model["descriptor"])
        self.q4_id = model["id"]
        self.config_q4 = self.config(self.fake_llama())
        self.config_q4["strata_q4"].update(exe=fake.exe, root=fake.root, python=self.script("python-strata-q4", TIMING_ENGINE))

    def test_the_launcher_makes_of_the_adopted_start_the_launch_that_was_planned_for_it(self):
        self.config_q4["strata_q4"]["extra_args"] = ["--adapt-swaps", "48"]
        patch = {"strata_q4": {"extra_args": ["--adapt-swaps", "48"], "env": {"STRATA_LOOKAHEAD": "0"}}}
        spec = ncnumerics.start_arm(self.config_q4, self.spec(model_id=self.q4_id, engine="strata-q4", options={"max_context": 65536}, config_patch=patch))
        planned = adopt._plan_start(spec, self.config_q4, self.root, None)
        Registry(self.config_q4["data_dir"]).set_start(self.q4_id, {"engine": spec.engine, "options": spec.options, "config_patch": spec.config_patch})
        self.assertEqual({key: planned[key] for key in ("options", "argv", "env_set", "run_configs")}, launcher_start(self.config_q4, self.q4_id, self.root))
        (config,) = planned["run_configs"].values()
        self.assertEqual((config["args"][-2:], config["args"].count("48"), config["env"]["STRATA_LOOKAHEAD"]), (["--adapt-swaps", "48"], 1, "0"))

    def test_the_run_configuration_of_the_plan_is_the_one_the_arm_wrote(self):
        spec = self.spec(model_id=self.q4_id, engine="strata-q4", options={"max_context": 65536}, workloads=["w2"])
        result = self.run_arm(spec, self.rules(runs=1, warmup=0), self.config_q4)
        self.assertIsNone(result["failed"], result["failed"])
        start = adopt._plan_start(spec, self.config_q4, self.root, None)
        self.assertEqual(len(start["run_configs"]), 1)
        (relative, config), = start["run_configs"].items()
        self.assertEqual(config["log"], "<arm>/state/logs/strata-q4-engine-%s.log" % self.q4_id)  # the arm's directory is not part of what is compared
        self.assertIsNotNone(start["server_sha256"])  # the server's files are part of the identity of a Strata engine
        arm_dir = os.path.join(self.out, "a1")
        ran = adopt._arm_start(arm_dir, result, start["run_configs"])
        self.assertEqual(adopt._differences(ran, start), [])
        # the same arm with another argument of its engine, written into the run configuration only, is another start
        path = os.path.join(arm_dir, relative)
        written = read_json(path)
        written["args"] = written["args"] + ["--ple-io", "direct"]
        put_json(path, written)
        differing = adopt._differences(adopt._arm_start(arm_dir, result, start["run_configs"]), start)
        self.assertEqual(len(differing), 1)
        self.assertIn("run_configs.%s.args: only the arm has [\"--ple-io\", \"direct\"]" % relative, differing[0])

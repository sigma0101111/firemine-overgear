"""Tests of the cookbook's store and of what a campaign teaches it.

Nothing leaves the machine and no engine runs: the dossier of a campaign (its intake, its baseline, its screen, its patch series, its jobs and its adoption) is made by hand in the
keys the commands write, in a temporary cache directory; the repository the recipes go to is a temporary directory; the moment the build on disk was made, and today, are fixed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from datetime import datetime
from unittest import mock

from firemine import build_stamp
from firemine.registry import Registry
from overgear import adopt, arms, cli, cookbook, cookbook_advice, drafters, knobs, night, paths, phases, profile, scout, screen, trees
from overgear.arms import ArmSpec
from overgear.campaign import ENV_EXECUTOR, Campaign
from overgear.cookbook import CookbookError

BUILT = datetime.fromisoformat("2026-12-01T00:00:00+01:00").timestamp()  # the stamp of the build on disk was written then: before every arm below
EARLY, LATE = "2026-11-30T10:00:00+01:00", "2026-12-10T10:00:00+01:00"
FASTER, SLOWER, SAME = "faster", "slower", "no difference measured"
STAMP = {"pin": "a" * 40, "patches": "b" * 64}
BUILD = {"family": "llama", **STAMP}
# What the screen's base arm launched (its `arm.json`), and the row it was judged on (`screen/CANDIDATES.json`): llama-server's command line with a different port, alias and context
# in each campaign, which the entry must not keep.
ARGV = ["/b/llama-server", "--model", "/m/Model.Q8_0.gguf", "--host", "127.0.0.1", "--port", "18112", "--alias", "model-q8-0-abc", "--offline", "-np", "1", "--jinja", "-ngl", "all",
        "-c", "4096", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "--device", "Vulkan0"]
ENV_SET = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "DRI_PRIME": "pci-0000_03_00_0!"}
ROW = {"max_context": 4096, "gpu_layers": None, "cpu_moe_layers": None, "ubatch": None, "drafter": None, "spec": None, "draft_vocab": None, "kv_type": "q4_0"}
LAYERS = 32  # the layers of the model of the test intake
FACTS = {"drafter": None, "spec": None, "kv_type": "q4_0", "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"},
         "flags": ["--jinja", "--offline", "-ctk q4_0", "-ctv q4_0", "-fa on", "-np 1"], "ram_share": 0.0}
# What a Strata server was given (the python server's command line) and the run config that `--config` names, as the supervisor writes it: the engine's own arguments and variables.
STRATA_ARGV = ["/home/x/venv/bin/python", "/cache/strata-q4/terminal/serve/server.py", "--engine", "strata", "--config", "/state/run/strata-q4-model-7.json", "--port", "18160",
               "--host", "127.0.0.1", "--no-api-key", "--offline"]
STRATA_RUN = {"exe": "/b/build-strata-q4/strata", "cwd": "/cache/strata-q4", "tokenizer": "/m/strata/pack/tokenizer", "model_name": "model-7", "host": "127.0.0.1", "gpu": 0,
              "backend": "hip", "arch": "qwen4exp_q4_lite", "log": "/state/logs/strata-q4-engine-model-7.log",
              "args": ["--pack", "/m/strata/pack-resident", "--native", "/m/strata/trunk40.gguf", "--native-dense-gguf", "/m/strata/trunk40.gguf", "--ple-gguf", "/m/model-00002-of-00002.gguf",
                       "--expert-profile", "/m/strata/expert-profile-40x256.bin", "--expert-cache", "auto", "--prefill", "4096", "--kv", "q4_0", "--ple-io", "ram", "--max-context", "1048576",
                       "--vram-reserve-mib", "512", "--kv-resident", "32768", "--mtp", "/m/strata/rt", "--spec", "4", "--spec-min-p", "0.5", "--resident-experts", "--adapt-async", "1",
                       "--conversation-cache-mib", "2048", "--adapt-swaps", "24"],
              "env": {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_PLE_ANON_RAM": "1"}}
STRATA_ROW = {"max_context": 4096, "kv": "q4_0", "kv_resident": 32768, "vram_reserve_mib": 512, "expert_cache": "auto", "prefill": "4096", "spec": 4, "gpu": 0, "drafter": "mtp",
              "resident_experts": True, "conversation_cache_mib": 2048, "kv_type": "q4_0"}
STRATA_FACTS = {"drafter": "mtp", "spec": 4, "kv_type": "q4_0",
                "env": {"GPU_PINNED_MIN_XFER_SIZE": "1048576", "STRATA_ENGINE_NICE": "0", "STRATA_PLE_ANON_RAM": "1"},
                "flags": sorted(["--engine strata", "--no-api-key", "--offline", "--expert-cache auto", "--prefill 4096", "--kv q4_0", "--ple-io ram", "--vram-reserve-mib 512",
                                 "--kv-resident 32768", "--spec 4", "--spec-min-p 0.5", "--resident-experts", "--adapt-async 1", "--conversation-cache-mib 2048", "--adapt-swaps 24"]),
                "ram_share": None}
PLAIN_BASE = {"model_id": "model-q8-0-abc", "engine": "llama-vulkan", "options": {"max_context": 4096}, "extra_argv": [], "env": {}, "sampled": False, "draft_route": None,
              "config_patch": None}


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def write_json(path: str, data) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def intake(arch: str = "qwen35", configs: dict | None = None, formats: dict | None = None, model: dict | None = None) -> dict:
    """The keys of intake.json that the cookbook reads, as `phases.intake` writes them; `model` updates those of the model."""
    configs = {"llama-vulkan": {"max_context": 4096}, "llama-hip": {"max_context": 4096}, "strata-q4": {}} if configs is None else configs
    return {"slug": "model-q8-0", "context": 4096, "hardware_key": "AMD GPU [1002:744c]|gfx1100|24560 MiB|60 GiB",
            "model": {"id": "model-q8-0-abc", "name": "Model 4B", "arch": arch, "moe": False, "mtp": False, "layers": LAYERS,
                      "quant": {"label": "Model.Q8_0", "formats": formats or {"F32": 1000, "Q8_0": 4_000_000, "Q4_K": 5000}}, **(model or {})},
            "sizes": {"weights_bytes": 4_005_000},
            "engines": {engine: {"usable": bool(config), "config": config} for engine, config in configs.items()}}


def side(median: float | None) -> dict:
    return {"old": median, "new": median}


class CookbookBase(unittest.TestCase):
    """A temporary cache directory (the campaign root and the lab) with one campaign `model-q8-0`, a repository directory, a build whose stamp was written before any arm started,
    and a fixed date. `self.built` is the time that stamp was written (None: the build has no stamp). The launcher's data directory and its configuration are temporary too: `entry_of` lists the
    registry, which writes the file again when a model changed, and it must never be the user's."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.built = BUILT
        for patch in (mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp, "xdg"), "XDG_DATA_HOME": os.path.join(self.tmp, "data"), "XDG_CONFIG_HOME": os.path.join(self.tmp, "config")}),
                      mock.patch.object(cookbook, "_now", return_value="2026-12-18T10:00:00+01:00"),
                      mock.patch.object(cookbook, "_stamp_of", side_effect=lambda engine: None if self.built is None else (dict(STAMP), self.built))):
            patch.start()
            self.addCleanup(patch.stop)
        self.repo = os.path.join(self.tmp, "repo")
        os.makedirs(self.repo)
        self.model = os.path.join(self.tmp, "models", "Model.Q8_0.gguf")
        self.data_dir = os.path.join(self.tmp, "data", "firemine")
        self.campaign = Campaign.create(paths.campaign_root(), self.model, "Q8_0", 4096, slug="model-q8-0")
        self.dir = self.campaign.dir
        self.write_intake()

    # the dossier
    def write_intake(self, **kwargs) -> None:
        write_json(os.path.join(self.dir, "intake.json"), intake(**kwargs))

    def register(self, swa_layers: list | None = None) -> None:
        """The launcher's registry has the campaign's model (in place of the entry that it had), whose header says for each layer whether it sees a window alone (`swa_layers`; None: it says nothing of one)."""
        registry = Registry(self.data_dir)
        registry.remove("model-q8-0-abc")
        registry.add({"id": "model-q8-0-abc", "name": "Model 4B", "path": self.model, "files": [self.model], "arch": "qwen35", "params": {"swa_layers": swa_layers}})

    def write_drafters(self, head: bool, drafter: dict | None) -> None:
        """The report of the `drafters` phase: the file has an MTP head or not, and the DFlash2 drafter on disk that fits it, or None."""
        write_json(os.path.join(self.dir, cookbook.DRAFTERS_FILE), {"mtp": {"head": head, "vocab": None}, "dflash2": {"drafter": drafter, "problem": None if drafter else "no drafter on disk"}, "arms": []})

    def add_series(self, sid: str, arms: list, compare: list, started: str = LATE, summaries: dict | None = None, finished: bool = True, cells: list | None = None) -> None:
        """`arms` are (name, engine, variant) and `compare` (old names, new names, {workload: word}); the arms started at `started`. The series is finished (RESULT.json) unless
        `finished` is false; `summaries` is {arm: {workload: median} or the reason it failed}; `cells[i]` is {workload: what to add to the cell of compare entry i in RESULT.json}."""
        directory = os.path.join(self.dir, "series", sid)
        write_json(os.path.join(directory, "SERIES.json"), {
            "sid": sid, "kind": "abba" if compare else "sweep", "order": [arm[0] for arm in arms],
            "arms": [{"name": name, "model_id": "model-q8-0-abc", "engine": engine, "options": {}, "workloads": ["u2", "u5"], "variant": variant} for name, engine, variant in arms],
            "compare": [{"old": old, "new": new, "workloads": list(words), "targets": {}} for old, new, words in compare]})
        for name, engine, variant in arms:
            write_json(os.path.join(directory, "arms", name, "arm.json"), {"name": name, "engine": engine, "variant": variant, "started": started})
        if finished:
            result_arms = {}
            for name, _, _ in arms:
                found = (summaries or {}).get(name, {"u2": 100.0, "u5": 110.0})
                failed = found if isinstance(found, str) else None
                result_arms[name] = {"failed": failed, "disturbed": False,
                                     "summary": {} if failed else {workload: {"n": 10, "median": median} for workload, median in found.items()}}
            write_json(os.path.join(directory, "RESULT.json"), {
                "sid": sid, "order": [arm[0] for arm in arms], "arms": result_arms,
                "compare": [{workload: {"word": word, "old": {}, "new": {}, **((cells or [{}] * len(compare))[number].get(workload) or {})} for workload, word in words.items()}
                            for number, (_, _, words) in enumerate(compare)]})

    def add_baseline(self, engines=("llama-vulkan", "llama-hip"), summaries: dict | None = None) -> None:
        self.add_series("baseline", [(engine, engine, None) for engine in engines], [], summaries=summaries)

    def add_screen(self, arms: list, engine: str = "llama-vulkan", started: str = LATE, base: dict | None = None, row: dict | None = None, argv: list | None = None,
                   env_set: dict | None = None, gaps: dict | None = None, configs: list | None = None, whole_row: bool = False) -> None:
        """`arms` are (name, knob, {workload: word}, {workload: (old, new)}). The screen series has base1, the knob arms and base2, all started at `started`, and one compare entry
        for each knob arm (the two base arms against it) whose cells say how far apart the base arms were (`gaps`: {workload: tok/s}, default 0.5 on u2 and 0.55 on u5). `base`
        updates the base arm the screen was made on (a plain one), `row` the row it was judged on; `argv` and `env_set` are what base1 launched. Each knob arm ran what the catalog says of it (`runs`)."""
        names = ["base1"] + [arm[0] for arm in arms] + ["base2"]
        gaps = gaps or {"u2": 0.5, "u5": 0.55}
        means = {"u2": 100.0, "u5": 110.0}
        cell = {workload: {"old_gap": gap, "old": {"base1": {"median": means.get(workload, 100.0)}, "base2": {"median": means.get(workload, 100.0) + gap}}} for workload, gap in gaps.items()}
        self.add_series("screen", [(name, engine, None) for name in names], [(["base1", "base2"], [arm[0]], arm[2]) for arm in arms], started=started, cells=[cell] * len(arms))
        write_json(os.path.join(self.dir, "series", "screen", "arms", "base1", "arm.json"), {"name": "base1", "engine": engine, "variant": None, "started": started,
                                                                                              "argv": ARGV if argv is None else argv, "env_set": ENV_SET if env_set is None else env_set})
        for number, config in enumerate(configs or []):  # the run configs the supervisor wrote for the engine of base1
            write_json(os.path.join(self.dir, "series", "screen", "arms", "base1", "state", "run", "engine-%d.json" % number), config)
        base = {**PLAIN_BASE, "engine": engine, **(base or {})}
        write_json(os.path.join(self.dir, "screen", "CANDIDATES.json"), {
            "base": base, "row": row if whole_row else {**ROW, **(row or {})}, "workloads": ["u2", "u5"], "arms": [{"name": name, "knob": knob} for name, knob, _, _ in arms],
            "left_out": [], "not_applicable": [], "by_recipe": [], "hints": []})
        catalog = {(found["id"], value["name"]): value["change"] for found in knobs.load(engine) for value in knobs.every_value(found)}
        self.runs("screen", {name: catalog[knob, name] for name, knob, _, _ in arms if (knob, name) in catalog}, base)
        write_json(os.path.join(self.dir, "screen", "SCREEN.json"), {
            "base": base, "base_probe": "identical", "left_out": [], "not_applicable": [], "warnings": [],
            "arms": [{"name": name, "knob": knob, "exact_class": "bitwise", "numerics": "none", "verdicts": words,
                      "medians": {workload: {"old": old, "new": new} for workload, (old, new) in medians.items()}, "probe": "identical", "first_divergence": None,
                      "survivor": False, "needs_numerics": False, "contradiction": None} for name, knob, words, medians in arms]})

    def runs(self, sid: str, changes: dict, base: dict | None = None) -> None:
        """Have the arms of the series `sid` run the base arm (`base`, else a plain one) and those of `changes` ({arm: a change as the catalog writes it}) that change over it."""
        path = os.path.join(self.dir, "series", sid, "SERIES.json")
        planned = read_json(path)
        for arm in planned["arms"]:
            first = {**(base or {**PLAIN_BASE, "engine": arm["engine"]}), "variant": arm["variant"]}
            laid = knobs.laid(ArmSpec(**{**first, "name": arm["name"], "workloads": arm["workloads"]}), changes.get(arm["name"], {}), STRATA_ROW, arm["name"])
            arm.update(dataclasses.asdict(laid))
        write_json(path, planned)

    def add_job(self, name: str, argv: list, started: str | None, finished: str | None) -> None:
        job = {"id": name, "argv": argv, "state": "done" if finished else "running", "started": started}
        if finished:
            job["finished"] = finished
        write_json(os.path.join(self.dir, "jobs", name + ".json"), job)

    def add_code_job(self, code_id: str, label: str | None = None) -> None:
        write_json(os.path.join(paths.lab_root(), "code", code_id, "JOB.json"), {"id": code_id, "label": label, "state": "passed"})

    def screened(self) -> None:
        """A campaign with a baseline and a screen of five values of the llama catalog: one of each outcome class, and one that was not evaluated."""
        self.add_baseline()
        self.add_screen([
            ("ub128", "ub", {"u2": FASTER, "u5": SAME}, {"u2": (100.0, 105.0), "u5": (110.0, 110.0)}),
            ("nodes200", "vk_nodes", {"u2": SAME, "u5": SAME}, {"u2": (100.0, 99.5), "u5": (110.0, 110.5)}),
            ("queue_off", "queue_off", {"u2": SLOWER, "u5": SLOWER}, {"u2": (100.0, 80.0), "u5": (110.0, 90.0)}),
            ("kvq8", "kv", {"u2": FASTER, "u5": SLOWER}, {"u2": (100.0, 104.0), "u5": (110.0, 100.0)}),
            ("spec2", "spec", {"u2": "not evaluated (arm spec21 disturbed)", "u5": SAME}, {"u2": (None, None), "u5": (110.0, 110.0)})])


class MemoryTest(unittest.TestCase):
    def test_a_llama_row_that_places_nothing_in_ram_is_vram(self):
        for engine in ("llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip", "llama-fm-vulkan", "llama-fm-hip"):
            with self.subTest(engine=engine):
                self.assertEqual(cookbook.memory_of(engine, {"max_context": 4096, "gpu_layers": None, "cpu_moe_layers": None, "drafter": "mtp"}), cookbook.VRAM)

    def test_weights_in_ram_are_cpu_moe_layers_or_gpu_layers(self):
        self.assertEqual(cookbook.memory_of("llama-vulkan", {"cpu_moe_layers": 30}), cookbook.RAM)
        self.assertEqual(cookbook.memory_of("llama-hip", {"gpu_layers": 12}), cookbook.RAM)
        self.assertEqual(cookbook.memory_of("llama-hip", {"gpu_layers": 0}), cookbook.RAM)
        self.assertEqual(cookbook.memory_of("llama-vulkan", {"cpu_moe_layers": 0, "gpu_layers": None}), cookbook.VRAM)

    def test_every_strata_engine_is_ram(self):
        for engine in ("strata", "strata-q4", "strata-inkling"):
            with self.subTest(engine=engine):
                self.assertEqual(cookbook.memory_of(engine, {"max_context": 1048576, "resident_experts": True}), cookbook.RAM)

    def test_experts_read_from_the_disk_are_disk_even_when_they_are_also_in_ram(self):
        self.assertEqual(cookbook.memory_of("llama-vulkan", {"cpu_moe_layers": 36, "no_repack": True}), cookbook.DISK)
        self.assertEqual(cookbook.memory_of("llama-vulkan", {"cpu_moe_layers": 36, "expert_readahead": True}), cookbook.DISK)
        self.assertEqual(cookbook.memory_of("llama-vulkan", {"no_repack": False, "expert_readahead": None}), cookbook.VRAM)

    def test_an_engine_nobody_runs_is_refused(self):
        with self.assertRaisesRegex(CookbookError, "frobnicate"):
            cookbook.memory_of("frobnicate", {})


class KeyTest(unittest.TestCase):
    def test_the_key_names_the_architecture_the_engine_and_the_memory(self):
        found = intake("nemotron_h", {"llama-vulkan": {"max_context": 1, "cpu_moe_layers": 3}})
        self.assertEqual(cookbook.key_of(found, "llama-vulkan"), {"arch": "nemotron_h", "engine": "llama-vulkan", "memory": "ram"})

    def test_an_engine_without_a_row_or_without_a_config_has_no_key(self):
        found = intake()
        with self.assertRaisesRegex(CookbookError, "strata-q4"):
            cookbook.key_of(found, "strata-q4")  # its row is there and its config is empty: the engine cannot run the model
        with self.assertRaisesRegex(CookbookError, "llama-next-vulkan"):
            cookbook.key_of(found, "llama-next-vulkan")  # no row

    def test_an_intake_without_an_architecture_is_refused(self):
        found = intake()
        del found["model"]["arch"]
        with self.assertRaises(CookbookError):
            cookbook.key_of(found, "llama-vulkan")

    def test_two_written_models_share_no_recipe(self):
        """`fm-composed` is one name for every model that overgear wrote the engine support of, and what is in their files differs as two architectures differ: the key names the model too,
        by the base name in its header, in lower case, so that the sizes and the fine-tunes of one model share what they learned and two models do not."""
        rows = {"llama-fm-vulkan": {"max_context": 4096}, "llama-vulkan": {"max_context": 4096}}
        keys = []
        for base in ("Flint", "flint", "Kolibri-1"):
            found = intake("fm-composed", rows)
            found["model"]["basename"] = base
            keys.append(cookbook.key_of(found, "llama-fm-vulkan"))
        self.assertEqual(keys, [{"arch": "fm-composed:flint", "engine": "llama-fm-vulkan", "memory": "vram"}] * 2 + [{"arch": "fm-composed:kolibri-1", "engine": "llama-fm-vulkan", "memory": "vram"}])
        self.assertEqual([cookbook.path_of(key) for key in keys[1:]], ["overgear/recipes/fm-composed:flint--llama-fm-vulkan--vram.json", "overgear/recipes/fm-composed:kolibri-1--llama-fm-vulkan--vram.json"])
        found = intake("qwen35", rows)
        found["model"]["basename"] = "Qwen3.5"  # an architecture that llama.cpp has is one design: its models share a recipe, whatever they are called
        self.assertEqual(cookbook.key_of(found, "llama-vulkan")["arch"], "qwen35")

    def test_a_written_model_whose_file_does_not_say_its_name_has_no_recipe(self):
        """Without a base name nothing tells it from the other written models, and one that is no part of a file name is refused as every part is: no key, so nothing is learned and
        nothing is advised."""
        for base in (None, "", "a b", "a/b", "../x", "a:b", 7):
            with self.subTest(base=base):
                found = intake("fm-ergo", {"llama-fm-hip": {"max_context": 4096}})
                found["model"]["basename"] = base
                with self.assertRaisesRegex(CookbookError, "general.basename"):
                    cookbook.key_of(found, "llama-fm-hip")
        found = intake("fm-ergo", {"llama-fm-hip": {"max_context": 4096}})  # an intake that was made before it was kept
        with self.assertRaisesRegex(CookbookError, "general.basename"):
            cookbook.key_of(found, "llama-fm-hip")


class StampTest(unittest.TestCase):
    """What the cookbook says of the build of an engine is what the stamp beside its binary says (`firemine.build_stamp`, written by the build script): never what the repository
    holds now, which may name another pin or other patches than the binary was made from."""

    SINCE = "2026-11-20T08:00:00+01:00"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.config = {"llama": {}, "strata": {}, "strata_inkling": {}, "strata_q4": {}}
        for family, backend in (("llama", "vulkan"), ("llama", "hip"), ("llama-next", "vulkan")):
            build = os.path.join(self.dir, "build-" + family, backend)
            self.config["llama"]["%s-%s" % (family, backend) if family == "llama-next" else "llama-" + backend] = {"server_bin": os.path.join(build, "bin", "llama-server")}
            # what a build of llama.cpp has in bin/: the server, the libraries it loads, and a backend's library
            self.make(*[os.path.join(build, "bin", name) for name in ("llama-server", "libllama.so", "libggml.so", "libggml-base.so", "libggml-cpu.so", "libggml-%s.so" % backend)])
            self.stamp(build, pin=("a" if backend == "vulkan" else "c") * 40)
        self.make(os.path.join(self.dir, "build-strata", "strata"), os.path.join(self.dir, "build-strata", "src", "inkling2", "strata-inkling"))
        self.stamp(os.path.join(self.dir, "build-strata"), pin="d" * 40)
        self.make(os.path.join(self.dir, "build-strata-q4", "strata"))
        self.stamp(os.path.join(self.dir, "build-strata-q4"), pin="e" * 40)
        self.config["strata"]["exe"] = os.path.join(self.dir, "build-strata", "strata")
        self.config["strata_inkling"]["exe"] = os.path.join(self.dir, "build-strata", "src", "inkling2", "strata-inkling")
        self.config["strata_q4"]["exe"] = os.path.join(self.dir, "build-strata-q4", "strata")
        patcher = mock.patch.object(cookbook.firemine_config, "load", side_effect=lambda *args, **kwargs: self.config)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make(self, *files: str) -> None:
        for path in files:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("binary")
            os.utime(path, (1000.0, 1000.0))

    def stamp(self, build: str, pin: str = "a" * 40, patches: str = "b" * 64, written: float = 2000.0, since: str | None = None) -> str:
        path = os.path.join(build, "build-stamp.json")
        write_json(path, {"pin": pin, "patches": patches, "script": "f" * 64, "tools": {"cmake": "cmake version 4.0.1", "hipcxx": "missing"}, "since": since or self.SINCE})
        os.utime(path, (written, written))
        return path

    def test_the_build_is_the_family_of_the_engine_and_the_stamp_of_its_backend(self):
        self.assertEqual(cookbook.build_of("llama-vulkan"), {"family": "llama", "pin": "a" * 40, "patches": "b" * 64})
        self.assertEqual(cookbook.build_of("llama-hip"), {"family": "llama", "pin": "c" * 40, "patches": "b" * 64})
        self.assertEqual(cookbook.build_of("llama-next-vulkan"), {"family": "llama-next", "pin": "a" * 40, "patches": "b" * 64})
        self.assertEqual(cookbook.build_of("strata-q4"), {"family": "strata-q4", "pin": "e" * 40, "patches": "b" * 64})

    def test_strata_and_inkling_are_one_build_and_have_the_stamp_of_that_build(self):
        self.assertEqual(cookbook.build_of("strata"), {"family": "strata", "pin": "d" * 40, "patches": "b" * 64})
        self.assertEqual(cookbook.build_of("strata-inkling"), {"family": "strata", "pin": "d" * 40, "patches": "b" * 64})

    def test_the_time_is_the_since_of_the_stamp_not_the_time_of_its_file(self):
        """A rebuild with the same content keeps the `since` of the first build: the campaigns measured since then stay known. The stamp that an entry names holds the pin and the
        patches only: the script digest and the tools only decide when the content began."""
        found, since = cookbook._stamp_of("llama-vulkan")
        self.assertEqual(found, {"pin": "a" * 40, "patches": "b" * 64})
        self.assertEqual(since, datetime.fromisoformat(self.SINCE).timestamp())
        self.assertNotEqual(since, 2000.0)

    def test_the_repository_as_it_is_now_is_not_asked(self):
        """The pin and the patches of the stamp are what the binary was made from: a pin that moved or a patch that was added since changes nothing here."""
        with mock.patch.object(trees, "pin", return_value="f" * 40), mock.patch.object(scout, "patches", return_value=["0001-new.patch"]):
            self.assertEqual(cookbook.build_of("llama-vulkan")["pin"], "a" * 40)
        self.assertNotEqual(cookbook.build_of("llama-vulkan")["pin"], trees.pin("llama"))

    def test_a_build_with_no_stamp_has_no_build(self):
        os.unlink(os.path.join(self.dir, "build-llama", "vulkan", "build-stamp.json"))
        self.assertIsNone(cookbook.build_of("llama-vulkan"))
        self.assertIsNone(cookbook._stamp_of("llama-vulkan"))
        self.assertIsNotNone(cookbook.build_of("llama-hip"))

    def test_any_file_the_engine_loads_that_is_newer_than_its_stamp_leaves_the_build_unknown(self):
        """Not only libllama.so and the server: llama-server loads every library of its bin/, a backend's among them, and a Strata build holds two engines."""
        for engine, binary in (("llama-vulkan", ("build-llama", "vulkan", "bin", "llama-server")), ("llama-vulkan", ("build-llama", "vulkan", "bin", "libllama.so")),
                               ("llama-vulkan", ("build-llama", "vulkan", "bin", "libggml.so")), ("llama-vulkan", ("build-llama", "vulkan", "bin", "libggml-base.so")),
                               ("llama-vulkan", ("build-llama", "vulkan", "bin", "libggml-cpu.so")), ("llama-vulkan", ("build-llama", "vulkan", "bin", "libggml-vulkan.so")),
                               ("llama-hip", ("build-llama", "hip", "bin", "libggml-hip.so")), ("llama-next-vulkan", ("build-llama-next", "vulkan", "bin", "libggml-vulkan.so")),
                               ("strata-q4", ("build-strata-q4", "strata")), ("strata-inkling", ("build-strata", "src", "inkling2", "strata-inkling")),
                               ("strata", ("build-strata", "src", "inkling2", "strata-inkling")), ("strata-inkling", ("build-strata", "strata"))):
            with self.subTest(engine=engine, binary=binary[-1]):
                path = os.path.join(self.dir, *binary)
                self.assertIsNotNone(cookbook.build_of(engine))
                os.utime(path, (3000.0, 3000.0))
                self.assertIsNone(cookbook.build_of(engine))
                os.utime(path, (1000.0, 1000.0))

    def test_a_library_that_is_not_in_bin_does_not_count(self):
        elsewhere = os.path.join(self.dir, "build-llama", "vulkan", "CMakeCache.txt")
        self.make(elsewhere)
        os.utime(elsewhere, (3000.0, 3000.0))
        self.assertIsNotNone(cookbook.build_of("llama-vulkan"))

    def test_an_engine_whose_binary_is_not_there_has_no_build(self):
        os.unlink(os.path.join(self.dir, "build-strata-q4", "strata"))
        self.assertIsNone(cookbook.build_of("strata-q4"))
        shutil.rmtree(os.path.join(self.dir, "build-llama", "vulkan", "bin"))
        self.assertIsNone(cookbook.build_of("llama-vulkan"))

    def test_an_engine_that_the_configuration_does_not_name_has_no_build(self):
        del self.config["llama"]["llama-hip"]
        self.assertIsNone(cookbook.build_of("llama-hip"))

    def test_a_stamp_that_is_not_one_is_refused(self):
        path = os.path.join(self.dir, "build-llama", "vulkan", "build-stamp.json")
        good = {"pin": "a" * 40, "patches": "b" * 64, "script": "f" * 64, "tools": {"cmake": "cmake version 4.0.1"}, "since": self.SINCE}
        without = lambda key: {name: value for name, value in good.items() if name != key}
        for text in ("not json", "[]", json.dumps({"pin": "a" * 40, "patches": "b" * 64, "since": self.SINCE}), json.dumps(without("script")), json.dumps(without("tools")),
                     json.dumps({**good, "pin": "z" * 40}), json.dumps({**good, "patches": "b" * 63}), json.dumps({**good, "script": "f" * 63}), json.dumps({**good, "script": 7}),
                     json.dumps({**good, "tools": ["cmake"]}), json.dumps({**good, "tools": {"cmake": 4}}), json.dumps({**good, "more": 1}), json.dumps({**good, "since": "yesterday"}),
                     json.dumps({**good, "since": "2026-11-20T08:00:00"}), "\xff\xfe"):
            with self.subTest(text=text):
                with open(path, "wb") as handle:
                    handle.write(text.encode("latin-1"))
                os.utime(path, (2000.0, 2000.0))
                with self.assertRaisesRegex(CookbookError, "build-stamp.json"):
                    cookbook.build_of("llama-vulkan")

    def test_an_engine_nobody_runs_has_no_build(self):
        with self.assertRaises(CookbookError):
            cookbook.build_of("frobnicate")

    def test_a_configuration_that_cannot_be_read_is_refused(self):
        with mock.patch.object(cookbook.firemine_config, "load", side_effect=cookbook.firemine_config.ConfigError("bad port")):
            with self.assertRaisesRegex(CookbookError, "bad port"):
                cookbook.build_of("llama-vulkan")


CHANGE_UB128 = {"options": {"ubatch": 128}}
TRAITS = {"moe": False, "drafter": "dflash2", "swa": True}


def entry(campaign: str = "model-q8-0", **kwargs) -> dict:
    moment = "2026-12-18T10:00:00+01:00"
    found = {"campaign": campaign, "measured": moment, "values_measured": moment, "patches_measured": moment, "cures_measured": None, "model": "Model 4B", "traits": dict(TRAITS), "weights_bytes": 4_005_000, "format": "Q8_0",
             "context": 4096, "card": "CARD", "build": dict(BUILD), "base": json.loads(json.dumps(FACTS)), "base_gap_pct": {"u2": 0.5, "u5": 0.5},
             "values": [{"name": "ub128", "knob": "ub", "change": CHANGE_UB128, "verdicts": {"u2": FASTER, "u5": SAME}, "change_pct": {"u2": 5.0, "u5": 0.0}, "outcome": "faster"}],
             "patches": [{"name": "family-x-c3", "series": "family-x-c3", "verdicts": {"u2": SAME}, "outcome": "none"}], "cures": [], "tried": [], "closed_under": [], "singles": [],
             "baseline": {"llama-vulkan": {"u2": 100.0}}, "adopted": {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": None},
             "phase_minutes": {"baseline": 12.5}}
    found.update(kwargs)
    return found


KEY = {"arch": "qwen35", "engine": "llama-vulkan", "memory": "vram"}


def moment_entry(campaign: str, moment: str, **kwargs) -> dict:
    """An entry whose screen and research night both ran at `moment`."""
    return entry(campaign, measured=moment, values_measured=moment, patches_measured=moment, **kwargs)


class StoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = os.path.join(tmp.name, "repo")
        os.makedirs(self.repo)
        self.file = os.path.join(self.repo, "overgear", "recipes", "qwen35--llama-vulkan--vram.json")

    def test_a_recipe_that_is_not_there_has_no_entry(self):
        self.assertEqual(cookbook.read(KEY, self.repo), [])

    def test_put_makes_the_file_and_read_gives_the_entry_back(self):
        found = cookbook.put(KEY, entry(), self.repo)
        self.assertEqual(found, ("overgear/recipes/qwen35--llama-vulkan--vram.json", None))
        self.assertEqual(cookbook.read(KEY, self.repo), [entry()])

    def test_path_of_is_the_file_relative_to_the_repository(self):
        self.assertEqual(cookbook.path_of(KEY), os.path.join("overgear", "recipes", "qwen35--llama-vulkan--vram.json"))
        self.assertEqual(cookbook.path_of({"memory": "disk", "engine": "llama-next-hip", "arch": "nemotron_h"}), "overgear/recipes/nemotron_h--llama-next-hip--disk.json")
        self.assertEqual(cookbook.stem_of(KEY), "qwen35--llama-vulkan--vram")

    def test_put_returns_path_of_and_read_looks_where_put_wrote(self):
        found, _ = cookbook.put(KEY, entry(), self.repo)
        self.assertEqual(found, cookbook.path_of(KEY))
        self.assertTrue(os.path.isfile(os.path.join(self.repo, cookbook.path_of(KEY))))
        with mock.patch.object(cookbook, "path_of", return_value="overgear/recipes/elsewhere.json"):
            self.assertEqual(cookbook.read(KEY, self.repo), [])  # read asks path_of, not a name of its own
            self.assertEqual(cookbook.put(KEY, entry("second"), self.repo)[0], "overgear/recipes/elsewhere.json")
        self.assertEqual([found["campaign"] for found in cookbook.read(KEY, self.repo)], ["model-q8-0"])

    def test_a_part_that_is_not_safe_in_a_file_name_is_refused_and_not_rewritten(self):
        for part, value in (("arch", "a/b"), ("arch", "../x"), ("arch", ""), ("arch", "a b"), ("arch", "a\0b"), ("arch", "a--b"), ("arch", "-a"), ("arch", "a-"), ("arch", "ä"),
                            ("arch", "a\n"), ("engine", "llama/vulkan"), ("engine", " llama-vulkan"),
                            # only a written architecture has a model's name after a colon, and it always has one
                            ("arch", "qwen35:flint"), ("arch", "fm-composed"), ("arch", "fm-composed:"), ("arch", "fm-composed:a/b"), ("arch", "fm-composed:a:b"), ("engine", "llama:vulkan")):
            with self.subTest(part=part, value=value):
                key = {**KEY, part: value}
                for call in (lambda: cookbook.path_of(key), lambda: cookbook.stem_of(key), lambda: cookbook.read(key, self.repo), lambda: cookbook.put(key, entry(), self.repo)):
                    with self.assertRaises(CookbookError):
                        call()
        self.assertFalse(os.path.exists(os.path.join(self.repo, "overgear")))
        # what a real architecture, engine and memory look like is accepted as it is
        for arch in ("qwen35", "nemotron_h", "minicpm5_moe", "inkling2_loop", "deepseek41", "gemma4", "qwen4exp", "llama-4.1", "v1.5", "fm-composed:flint", "fm-ergo-2:ergo-2.1"):
            self.assertEqual(cookbook.path_of({**KEY, "arch": arch}), "overgear/recipes/%s--llama-vulkan--vram.json" % arch)

    def test_a_put_that_raises_writes_nothing(self):
        failures = (OSError("disk full"), TypeError("not JSON"), ValueError("circular"))
        for failure in failures:
            with self.subTest(failure=failure):
                with mock.patch.object(cookbook.fsio, "write_json", side_effect=failure), self.assertRaises(CookbookError):
                    cookbook.put(KEY, entry(), self.repo)
                self.assertEqual(os.listdir(self.repo), [])  # not the file, and not the directories that were made for it
        cookbook.put(KEY, entry("old"), self.repo)
        before = slurp(self.file)
        with mock.patch.object(cookbook.fsio, "write_json", side_effect=OSError("disk full")), self.assertRaises(CookbookError):
            cookbook.put(KEY, entry("new"), self.repo)
        self.assertEqual((slurp(self.file), os.listdir(os.path.dirname(self.file))), (before, ["qwen35--llama-vulkan--vram.json"]))

    def test_a_put_of_options_that_json_cannot_hold_writes_nothing(self):
        with self.assertRaises(CookbookError):
            cookbook.put(KEY, entry(adopted={"engine": "llama-vulkan", "options": {"max_context": {1, 2}}, "config_patch": None}), self.repo)
        self.assertEqual(os.listdir(self.repo), [])

    def test_a_put_that_refuses_the_entry_or_the_file_there_touches_nothing(self):
        for found in (entry(context=0), None, "text"):
            with self.subTest(found=found), self.assertRaises(CookbookError):
                cookbook.put(KEY, found, self.repo)
        self.assertEqual(os.listdir(self.repo), [])
        os.makedirs(os.path.dirname(self.file))
        with open(self.file, "w", encoding="utf-8") as handle:
            handle.write("not a recipe")
        with self.assertRaises(CookbookError):
            cookbook.put(KEY, entry(), self.repo)
        self.assertEqual((slurp(self.file), os.listdir(os.path.dirname(self.file))), ("not a recipe", ["qwen35--llama-vulkan--vram.json"]))

    def test_the_file_is_indented_json_with_a_stable_key_order_and_a_newline(self):
        cookbook.put({"memory": "vram", "engine": "llama-vulkan", "arch": "qwen35"}, entry(), self.repo)
        text = slurp(self.file)
        self.assertTrue(text.endswith("}\n"))
        document = json.loads(text)
        self.assertEqual(list(document), ["schema", "key", "entries"])
        self.assertEqual(document["schema"], 3)
        self.assertEqual(list(document["key"]), ["arch", "engine", "memory"])
        self.assertEqual(list(document["entries"][0]), ["campaign", "measured", "values_measured", "patches_measured", "cures_measured", "model", "traits", "weights_bytes", "format", "context", "card",
                                                        "build", "base", "base_gap_pct", "values", "patches", "cures", "tried", "closed_under", "singles", "baseline", "adopted", "phase_minutes"])
        self.assertEqual(list(document["entries"][0]["traits"]), ["moe", "drafter", "swa"])
        self.assertEqual(list(document["entries"][0]["values"][0]), ["name", "knob", "change", "verdicts", "change_pct", "outcome"])
        self.assertEqual(text, json.dumps(document, indent=2, ensure_ascii=False) + "\n")
        shuffled = dict(reversed(list(entry().items())))
        cookbook.put(KEY, shuffled, self.repo)
        self.assertEqual(slurp(self.file), text)  # the same entry in another key order is the same file

    def test_the_entries_are_in_the_order_of_their_measurements_and_a_campaign_has_one(self):
        cookbook.put(KEY, moment_entry("second", "2026-12-12T10:00:00+01:00"), self.repo)
        cookbook.put(KEY, moment_entry("third", "2026-12-14T04:07:22+01:00"), self.repo)
        cookbook.put(KEY, moment_entry("first", "2026-12-10T10:00:00+01:00"), self.repo)  # learned last, measured first: it goes first
        self.assertEqual([found["campaign"] for found in cookbook.read(KEY, self.repo)], ["first", "second", "third"])
        before = slurp(self.file)
        found = cookbook.put(KEY, moment_entry("first", "2026-12-20T09:00:00+01:00"), self.repo)
        self.assertEqual(found, ("overgear/recipes/qwen35--llama-vulkan--vram.json", before))
        self.assertEqual([(found["campaign"], found["measured"]) for found in cookbook.read(KEY, self.repo)],
                         [("second", "2026-12-12T10:00:00+01:00"), ("third", "2026-12-14T04:07:22+01:00"), ("first", "2026-12-20T09:00:00+01:00")])

    def test_the_order_is_by_the_moment_not_by_the_text_of_the_time(self):
        cookbook.put(KEY, moment_entry("late-in-rome", "2026-12-14T00:30:00+01:00"), self.repo)  # 23:30 UTC on the 13th
        cookbook.put(KEY, moment_entry("early-in-lima", "2026-12-13T20:00:00-05:00"), self.repo)  # 01:00 UTC on the 14th
        self.assertEqual([found["campaign"] for found in cookbook.read(KEY, self.repo)], ["late-in-rome", "early-in-lima"])

    def test_two_measurements_of_one_moment_keep_the_order_they_were_put_in(self):
        for name in ("a", "c", "b"):
            cookbook.put(KEY, entry(name), self.repo)
        self.assertEqual([found["campaign"] for found in cookbook.read(KEY, self.repo)], ["a", "c", "b"])

    def test_a_file_written_out_of_order_is_read_in_order(self):
        cookbook.put(KEY, moment_entry("old", "2026-12-10T10:00:00+01:00"), self.repo)
        cookbook.put(KEY, moment_entry("new", "2026-12-12T10:00:00+01:00"), self.repo)
        document = json.loads(slurp(self.file))
        document["entries"].reverse()
        with open(self.file, "w", encoding="utf-8") as handle:
            json.dump(document, handle)
        self.assertEqual([found["campaign"] for found in cookbook.read(KEY, self.repo)], ["old", "new"])

    def test_put_leaves_nothing_but_the_file_behind(self):
        cookbook.put(KEY, entry(), self.repo)
        cookbook.put(KEY, entry("other"), self.repo)
        self.assertEqual(os.listdir(os.path.dirname(self.file)), ["qwen35--llama-vulkan--vram.json"])

    def test_each_key_has_a_file_of_its_own(self):
        cookbook.put(KEY, entry(), self.repo)
        cookbook.put({**KEY, "memory": "ram"}, entry("other"), self.repo)
        self.assertEqual(sorted(os.listdir(os.path.dirname(self.file))), ["qwen35--llama-vulkan--ram.json", "qwen35--llama-vulkan--vram.json"])
        self.assertEqual([found["campaign"] for found in cookbook.read(KEY, self.repo)], ["model-q8-0"])

    def test_put_refuses_an_entry_that_is_not_one_and_writes_nothing(self):
        value = entry()["values"][0]
        later = "2026-12-19T10:00:00+01:00"
        broken = (entry(values_measured=None), entry(patches_measured=None), entry(values=[], values_measured=later), entry(patches=[], patches_measured=later),
                  entry(measured=later), entry(values_measured=later), entry(patches_measured="yesterday"), entry(values_measured="2026-12-18T10:00:00"),
                  entry(base={**FACTS, "ram_share": 1.5}), entry(base={**FACTS, "ram_share": "0.25"}), {k: v for k, v in entry().items() if k != "values_measured"},
                  entry(measured="2026-12-18"), entry(measured="2026-12-18T10:00:00"), entry(measured="yesterday"), entry(base="drafter mtp"), entry(base={**FACTS, "flags": "-fa on"}),
                  entry(base={**FACTS, "env": ["A=1"]}), {**entry(), "base": {k: v for k, v in FACTS.items() if k != "kv_type"}}, entry(base_gap_pct=[]), entry(base_gap_pct={"u2": "0.5"}),
                  entry(values=[{k: v for k, v in value.items() if k != "change"}]), entry(values=[{**value, "change": "-ub 128"}]), entry(values=[{**value, "change": None}]),
                  entry(build="llama"), entry(context="4096"), entry(values=[{**entry()["values"][0], "outcome": "better"}]), entry(patches=[{"name": "x"}]),
                  entry(adopted={"engine": "llama-vulkan"}), entry(adopted={"engine": "llama-vulkan", "options": {}}), entry(adopted={"engine": "llama-vulkan", "options": {}, "config_patch": []}),
                  {k: v for k, v in entry().items() if k != "card"}, {**entry(), "extra": 1}, entry(baseline=[]),
                  {k: v for k, v in entry().items() if k != "traits"}, entry(traits="dense"), entry(traits={**TRAITS, "drafter": "eagle"}), entry(traits={**TRAITS, "drafter": None}), entry(traits={**TRAITS, "moe": 1}),
                  entry(traits={**TRAITS, "swa": None}), entry(traits={**TRAITS, "engine": "llama-vulkan"}), entry(traits={"moe": False, "drafter": "none"}),
                  entry(values=[{**entry()["values"][0], "verdicts": {"u2": "better"}}]), entry(weights_bytes=True))
        for found in broken:
            with self.subTest(found=found):
                with self.assertRaises(CookbookError):
                    cookbook.put(KEY, found, self.repo)
        self.assertFalse(os.path.exists(os.path.dirname(self.file)))

    def test_a_recipe_that_is_not_utf8_is_a_cookbook_error_and_left_alone(self):
        os.makedirs(os.path.dirname(self.file))
        with open(self.file, "wb") as handle:
            handle.write(b'{"schema": 2, "key": \xff\xfe}')
        with self.assertRaisesRegex(CookbookError, "qwen35--llama-vulkan--vram.json"):
            cookbook.read(KEY, self.repo)
        with self.assertRaisesRegex(CookbookError, "qwen35--llama-vulkan--vram.json"):
            cookbook.put(KEY, entry(), self.repo)
        with open(self.file, "rb") as handle:
            self.assertEqual(handle.read(), b'{"schema": 2, "key": \xff\xfe}')

    def test_a_base_and_a_build_may_be_null(self):
        cookbook.put(KEY, entry(base=None, base_gap_pct={}, values=[], values_measured=None), self.repo)
        self.assertEqual(cookbook.read(KEY, self.repo), [entry(base=None, base_gap_pct={}, values=[], values_measured=None)])

    def test_a_build_and_the_traits_may_be_null(self):
        cookbook.put(KEY, entry(build=None, adopted=None, traits=None), self.repo)
        self.assertEqual(cookbook.read(KEY, self.repo), [entry(build=None, adopted=None, traits=None)])

    def test_a_recipe_of_schema_1_is_refused(self):
        """What was written before the traits is not read a second way: it is learned again."""
        os.makedirs(os.path.dirname(self.file))
        with open(self.file, "w", encoding="utf-8") as handle:
            json.dump({"schema": 1, "key": KEY, "entries": [{key: value for key, value in entry().items() if key != "traits"}]}, handle)
        before = slurp(self.file)
        for call in (lambda: cookbook.read(KEY, self.repo), lambda: cookbook.put(KEY, entry(), self.repo), lambda: cookbook.recipes(self.repo)):
            with self.assertRaisesRegex(CookbookError, r"qwen35--llama-vulkan--vram\.json has schema 1, expected 3$"):
                call()
        self.assertEqual(slurp(self.file), before)

    def test_every_recipe_of_the_repository_is_one_of_today(self):
        """One that was left behind by a change of the format stops `improve` on every engine, which reads them all: it is learned again."""
        cookbook.recipes(trees.REPO_ROOT)  # CookbookError, with its file, for one that is not

    def test_put_refuses_a_key_that_is_not_one(self):
        for key in ({**KEY, "memory": "swap"}, {**KEY, "arch": "a/b"}, {**KEY, "engine": "a--b"}, {"arch": "qwen35", "engine": "llama-vulkan"}, {**KEY, "more": 1}):
            with self.subTest(key=key), self.assertRaises(CookbookError):
                cookbook.put(key, entry(), self.repo)

    def test_a_file_that_is_not_a_recipe_is_refused_by_read_and_left_alone_by_put(self):
        os.makedirs(os.path.dirname(self.file))
        good = json.loads(json.dumps({"schema": 3, "key": KEY, "entries": [entry()]}))
        for text in ("not json", "[]", json.dumps({**good, "schema": 2}), json.dumps({**good, "key": {**KEY, "memory": "ram"}}), json.dumps({**good, "entries": {}}),
                     json.dumps({**good, "entries": [{**entry(), "outcome": 1}]}), json.dumps({"schema": 3, "key": KEY})):
            with self.subTest(text=text[:60]):
                with open(self.file, "w", encoding="utf-8") as handle:
                    handle.write(text)
                with self.assertRaises(CookbookError):
                    cookbook.read(KEY, self.repo)
                with self.assertRaises(CookbookError):
                    cookbook.put(KEY, entry("new"), self.repo)
                self.assertEqual(slurp(self.file), text)


class ClosedUnderTest(CookbookBase):
    """What an entry closed has the conditions of the arms that closed it, and the single runs that a person wrote beside it stay when it is learned again."""

    SINGLE = {"what": "a cache of 12,000 MiB", "key": "arm moe_cache_mib", "figures": {"without": 113.3, "with": 94.1}, "unit": "ms a token", "source": "quick/wt3 and quick/cache-90", "at": "2026-12-28T20:00:00+01:00",
              "under": {"disk": "FAST 2TB", "copy_queue": "compute"}}

    def ran(self, where: str, **record) -> None:
        """The arm in the directory `where` of the campaign ran under what `record` says."""
        path = os.path.join(self.dir, where, "arm.json")
        write_json(path, {**(read_json(path) if os.path.exists(path) else {}), **record})

    def learn(self) -> dict:
        return cookbook.entry_of(self.campaign, repo=self.repo)[1]

    def test_what_gave_nothing_or_was_slower_is_closed_and_what_was_faster_is_not(self):
        self.screened()
        queue = {"env_set": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}, "build_stamp": {**STAMP, "script": "x"}}
        for name in ("base1", "ub128", "nodes200", "queue_off", "kvq8", "spec2", "base2"):
            self.ran("series/screen/arms/" + name, **({**queue, "env_set": {}} if name == "queue_off" else queue))
        found = self.learn()
        self.assertEqual(found["closed_under"], [{"levers": ["nodes200", "queue_off"], "copy_queue": "universal", "build": STAMP}])  # the arm without the queue is the one that tried it
        self.assertEqual(list(cookbook.closed(found)), ["nodes200", "queue_off"])
        for name in ("base1", "ub128", "nodes200", "queue_off", "kvq8", "spec2", "base2"):
            self.ran("series/screen/arms/" + name, engine="strata-q4", build_stamp=None)
        self.assertEqual(self.learn()["closed_under"], [])  # nothing is known: nothing is claimed

    def test_a_model_on_the_disk_has_the_disk_and_the_room_too_and_each_series_has_its_own(self):
        self.screened()
        self.write_intake(configs={"llama-vulkan": {"max_context": 4096, "cpu_moe_layers": 36, "no_repack": True}})
        self.add_series("by-hand", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", None)], [(["old1"], ["new1"], {"u2": SAME})])
        self.runs("by-hand", {"new1": {"extra_argv": ["--flag", "3"]}})
        for name, free, disk in (("base1", 40, "SLOW 1TB"), ("nodes200", 46, "SLOW 1TB"), ("base2", 44, None)):
            self.ran("series/screen/arms/" + name, model_disk=disk, warm_s=0.005, memory_start={"mem_available": free * 2**30}, vram_before=300 * 2**20)
        for name in ("old1", "new1"):
            self.ran("series/by-hand/arms/" + name, model_disk="FAST 2TB", env_set={"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"})
        self.assertEqual(self.learn()["closed_under"], [
            {"levers": ["nodes200", "queue_off"], "disk": "SLOW 1TB", "disk_gb_s": 0.8, "ram_free_gib": 44, "card_taken_mib": 300, "copy_queue": "compute"},
            {"levers": ["arm --flag"], "disk": "FAST 2TB", "copy_queue": "universal"}])

    def test_conditions_that_are_not_those_of_a_lever_that_was_closed_are_refused(self):
        good = {"levers": ["nodes200"], "copy_queue": "universal"}
        closing = entry()
        closing["values"] = [{**closing["values"][0], "name": "nodes200", "verdicts": {"u2": SLOWER}, "outcome": "slower"}]
        cookbook.put(KEY, {**closing, "closed_under": [good]}, self.repo)
        for bad in ({}, [{"copy_queue": "universal"}], [{**good, "levers": ["ub128"]}], [good, good], [{"levers": ["nodes200"]}], [{**good, "moon": "full"}], [{**good, "disk": 3}], [{**good, "ram_free_gib": "54"}],
                    [{**good, "build": {"pin": "a"}}]):
            with self.subTest(bad=bad), self.assertRaises(CookbookError):
                cookbook.put(KEY, {**closing, "closed_under": bad}, self.repo)
        for bad in ({}, [{}], [{**self.SINGLE, "figures": {"with": 1.0}}], [{**self.SINGLE, "figures": {"without": 0, "with": 1.0}}], [{**self.SINGLE, "at": "yesterday"}], [{**self.SINGLE, "under": {}}], [{**self.SINGLE, "what": ""}]):
            with self.subTest(bad=bad), self.assertRaises(CookbookError):
                cookbook.put(KEY, {**closing, "singles": bad}, self.repo)

    def test_single_runs_go_beside_what_the_campaign_taught_and_stay_when_it_is_learned_again(self):
        self.screened()
        key, found = cookbook.entry_of(self.campaign, repo=self.repo)
        cookbook.put(key, found, self.repo)
        path = os.path.join(self.tmp, "singles.json")
        write_json(path, [self.SINGLE])
        with mock.patch.object(cookbook, "keep", side_effect=lambda lessons, repo: [cookbook.put(key, each, repo) for key, each in lessons] and "c" * 40), contextlib.redirect_stdout(io.StringIO()) as said:
            self.assertEqual(cli.main(["cookbook", "single", "model-q8-0", path, "--repo", self.repo]), 0)
            write_json(path, [{**self.SINGLE, "figures": {"without": 113.3, "with": 95.0}}])
            self.assertEqual(cli.main(["cookbook", "single", "model-q8-0", path, "--repo", self.repo]), 0)
        self.assertIn("a cache of 12,000 MiB: 113.3 -> 94.1 ms a token (quick/wt3 and quick/cache-90, 2026-12-28; disk FAST 2TB, compute queue)", said.getvalue())
        again = self.learn()
        self.assertEqual([item["figures"]["with"] for item in again["singles"]], [95.0])  # one with the same source takes its place
        self.assertEqual({**again, "singles": []}, found)  # no verdict, no value, no cure
        self.assertEqual(cookbook.closed(again), cookbook.closed(found))
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            self.assertEqual(cli.main(["cookbook", "show", "model-q8-0", "--repo", self.repo]), 0)
        self.assertIn("  single runs (no verdict, one run each side):\n    a cache of 12,000 MiB: 113.3 -> 95.0 ms a token", shown.getvalue())
        with contextlib.redirect_stderr(io.StringIO()) as refused:
            self.assertNotEqual(cli.main(["cookbook", "single", "another", path, "--repo", self.repo]), 0)
        self.assertIn("0 recipes have an entry of another", refused.getvalue())


class LearnTest(CookbookBase):
    def test_a_screen_gives_a_value_for_each_decided_switch(self):
        self.screened()
        key, found = cookbook.entry_of(self.campaign)
        self.assertEqual(key, {"arch": "qwen35", "engine": "llama-vulkan", "memory": "vram"})
        self.assertEqual(found["values"], [
            {"name": "ub128", "knob": "ub", "change": CHANGE_UB128, "verdicts": {"u2": FASTER, "u5": SAME}, "change_pct": {"u2": 5.0, "u5": 0.0}, "outcome": "faster"},
            {"name": "nodes200", "knob": "vk_nodes", "change": {"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}}, "verdicts": {"u2": SAME, "u5": SAME},
             "change_pct": {"u2": -0.5, "u5": 0.45}, "outcome": "none"},
            {"name": "queue_off", "knob": "queue_off", "change": {"env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": None}}, "verdicts": {"u2": SLOWER, "u5": SLOWER},
             "change_pct": {"u2": -20.0, "u5": -18.18}, "outcome": "slower"},
            {"name": "kvq8", "knob": "kv", "change": {"config_patch": {"llama": {"<engine>": {"kv_type": "q8_0"}}}}, "verdicts": {"u2": FASTER, "u5": SLOWER},
             "change_pct": {"u2": 4.0, "u5": -9.09}, "outcome": "mixed"}])
        # spec2 was not evaluated on u2: the value is left out

    READ_UNJUDGED = "not evaluated (0 of 1 w4 cold read requests left to judge in all 4 arms, at least 1 needed; paused by the graphics driver: a2 1 of 1)"

    def test_a_read_cell_that_was_not_evaluated_does_not_leave_the_value_out(self):
        """`w4.read` is one cold read an arm and is often paused (50 of 59 real arms of strata-q4): the value keeps what the decode decided, without that word, and a note says so. A decode
        cell that was not evaluated still leaves the value out."""
        self.add_screen([("ub128", "ub", {"u2": FASTER, "u5": SAME, "w4": SAME, "w4.read": self.READ_UNJUDGED}, {"u2": (100.0, 105.0), "u5": (110.0, 110.0), "w4": (50.0, 50.0)}),
                         ("spec2", "spec", {"u2": FASTER, "u5": SAME, "w4": "not evaluated (arm spec21 disturbed)", "w4.read": self.READ_UNJUDGED}, {"u2": (100.0, 105.0)})])
        notes = []
        values = cookbook.entry_of(self.campaign, note=notes.append)[1]["values"]
        self.assertEqual([(value["name"], value["outcome"], value["verdicts"]) for value in values], [("ub128", "faster", {"u2": FASTER, "u5": SAME, "w4": SAME})])
        self.assertEqual(values[0]["change_pct"], {"u2": 5.0, "u5": 0.0, "w4": 0.0})
        self.assertTrue(any(note.startswith("ub128: the prompt reading w4.read was not evaluated") for note in notes), notes)

    def test_the_change_of_a_value_is_what_its_arm_ran_in_the_words_of_the_catalog_when_that_still_says_it(self):
        """Recorded on five campaigns: `t12` ran as `-t 12` and the catalog has it as the option `threads` now, `t8` and `lazy_off` are in no catalog any more, and `swaps24` of a Strata engine ran as words of its configuration."""
        judged = {"u2": SAME, "u5": SAME}
        self.add_screen([("ub128", "ub", judged, {}), ("t12", "threads", judged, {}), ("t8", "threads", judged, {}), ("odd", "ub", judged, {}), ("same", "ub", judged, {})])
        self.runs("screen", {"ub128": CHANGE_UB128, "t12": {"extra_argv": ["-t", "12"]}, "t8": {"extra_argv": ["-t", "8"]},
                             "odd": {"options": {"ubatch": 96}, "env": {"NAME": "1"}, "config_patch": {"llama": {"llama-vulkan": {"extra_args": ["--odd"]}}}}})
        notes = []
        values = cookbook.entry_of(self.campaign, note=notes.append)[1]["values"]
        self.assertEqual({value["name"]: value["change"] for value in values}, {
            "ub128": CHANGE_UB128, "t12": {"extra_argv": ["-t", "12"]}, "t8": {"extra_argv": ["-t", "8"]},
            "odd": {"options": {"ubatch": 96}, "env": {"NAME": "1"}, "config_patch": {"llama": {"llama-vulkan": {"extra_args": ["--odd"]}}}}})
        self.assertEqual(notes, ["same (knob ub) is left out: no series of the screen says what it changed"])

    def test_a_change_that_the_catalog_says_as_a_difference_from_the_row_is_the_catalogs(self):
        """`depth5` was the row's depth and 2 more, and is 5 more now under the same name: the arm says which of the two was measured."""
        base = {**PLAIN_BASE, "name": "base1", "workloads": ["u2"]}
        arm = {**base, "name": "deeper", "options": {"max_context": 4096, "spec": 6}}
        for listed, change in (({"options": {"spec": {"row_delta": 2}}}, {"options": {"spec": {"row_delta": 2}}}), ({"options": {"spec": {"row_delta": 5}}}, {"options": {"spec": 6}}), (None, {"options": {"spec": 6}})):
            with self.subTest(listed=listed):
                self.assertEqual(cookbook._change_of_arm(listed, base, arm, {"spec": 4}), change)
        self.assertEqual(cookbook._change_of_arm({"options": {"spec": {"row_delta": 2}}}, base, arm, {}), {"options": {"spec": 6}})  # a row that does not say what to add to

    def test_a_value_that_was_edited_under_the_same_name_is_not_left_out_for_what_the_old_one_did(self):
        """nodes200 was slower on qwen3-5-2b (u2 -6.9 %). Learned again after an edit of the catalog, by a night, the entry took the change of today, and the screen of the next model left out a value that nobody had measured."""
        self.add_screen([("nodes200", "vk_nodes", {"u2": SLOWER, "u5": SAME}, {"u2": (100.0, 93.1), "u5": (110.0, 110.0)})])
        ran = {"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}}
        known = {**cookbook._catalog("llama-vulkan")}
        self.assertEqual(known["vk_nodes", "nodes200"], ran)
        other = {**intake(), "slug": "another"}

        def skipped() -> list:
            key, found = cookbook.entry_of(self.campaign, repo=self.repo)
            cookbook.put(key, {**found, "traits": TRAITS}, self.repo)
            self.assertEqual([value["change"] for value in found["values"]], [ran])
            with mock.patch.object(cookbook, "build_of", return_value=BUILD):
                return list(cookbook_advice.ask(other, "llama-vulkan", self.repo, TRAITS, ["u2", "u5"], found["base"], cookbook.catalog_changes("llama-vulkan"))[1].skip_values)

        self.assertEqual(skipped(), ["nodes200"])
        known["vk_nodes", "nodes200"] = {"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "400"}}
        with mock.patch.object(cookbook, "_catalog", return_value=known):
            self.assertEqual(skipped(), [])

    def test_the_entry_says_what_was_measured_and_on_what(self):
        self.screened()
        _, found = cookbook.entry_of(self.campaign)
        self.assertEqual({key: found[key] for key in ("campaign", "measured", "values_measured", "patches_measured", "cures_measured", "model", "traits", "weights_bytes", "format", "context", "card",
                                                      "build", "patches", "adopted")},
                         {"campaign": "model-q8-0", "measured": "2026-12-10T10:00:00+01:00", "values_measured": "2026-12-10T10:00:00+01:00", "patches_measured": None, "cures_measured": None, "model": "Model 4B", "traits": None, "weights_bytes": 4_005_000, "format": "Q8_0", "context": 4096,
                          "card": "AMD GPU [1002:744c]|gfx1100|24560 MiB|60 GiB", "build": BUILD, "patches": [], "adopted": None})
        self.assertEqual(found["baseline"], {"llama-vulkan": {"u2": 100.0, "u5": 110.0}, "llama-hip": {"u2": 100.0, "u5": 110.0}})
        self.assertEqual(list(found), ["campaign", "measured", "values_measured", "patches_measured", "cures_measured", "model", "traits", "weights_bytes", "format", "context", "card", "build", "base",
                                       "base_gap_pct", "values", "patches", "cures", "tried", "closed_under", "singles", "baseline", "adopted", "phase_minutes"])

    def test_the_moment_is_the_newest_arm_with_its_own_offset_to_the_second(self):
        self.screened()
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SAME})], started="2026-12-14T04:07:22.987654+01:00")
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["measured"], "2026-12-14T04:07:22+01:00")
        write_json(os.path.join(self.dir, "series", "family-x-c3", "arms", "old1", "arm.json"), {"name": "old1", "variant": None, "started": "2026-12-14T03:00:00-05:00"})  # 08:00 UTC
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["measured"], "2026-12-14T03:00:00-05:00")

    def test_the_screen_and_the_research_night_have_a_time_each_and_a_later_night_does_not_make_the_screen_new(self):
        """The reviewer's case: an old screen and a patch series of a night a week later were one `measured`, so the old screen was the newest word about its values."""
        self.screened()
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SAME})], started="2026-12-17T23:00:00+01:00")
        found = cookbook.entry_of(self.campaign)[1]
        self.assertEqual((found["measured"], found["values_measured"], found["patches_measured"]),
                         ("2026-12-17T23:00:00+01:00", "2026-12-10T10:00:00+01:00", "2026-12-17T23:00:00+01:00"))

    def test_an_entry_with_values_only_or_patches_only_has_one_time_and_a_null(self):
        self.screened()
        found = cookbook.entry_of(self.campaign)[1]
        self.assertEqual((found["patches_measured"], found["measured"] == found["values_measured"]), (None, True))
        shutil.rmtree(os.path.join(self.dir, "screen"))
        shutil.rmtree(os.path.join(self.dir, "series", "screen"))
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SAME})], started="2026-12-17T23:00:00+01:00")
        found = cookbook.entry_of(self.campaign, "llama-vulkan")[1]
        self.assertEqual((found["values_measured"], found["patches_measured"], found["measured"]), (None, "2026-12-17T23:00:00+01:00", "2026-12-17T23:00:00+01:00"))

    def test_the_format_is_the_one_with_the_most_bytes(self):
        self.screened()
        self.write_intake(formats={"Q8_0": 10, "Q4_K": 20, "F32": 15})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["format"], "Q4_K")

    def test_the_key_follows_the_memory_of_the_row(self):
        self.screened()
        self.write_intake(arch="deepseek41", configs={"llama-vulkan": {"max_context": 1, "cpu_moe_layers": 36, "no_repack": True}})
        self.assertEqual(cookbook.entry_of(self.campaign)[0], {"arch": "deepseek41", "engine": "llama-vulkan", "memory": "disk"})

    def test_a_change_without_medians_has_no_percentage(self):
        self.add_screen([("ub128", "ub", {"u2": FASTER, "u5": SAME}, {"u2": (None, 5.0), "u5": (0.0, 3.0)})])
        value = cookbook.entry_of(self.campaign)[1]["values"][0]
        self.assertEqual(value["change_pct"], {"u2": None, "u5": None})

    def test_a_change_is_rounded_to_two_decimals_and_never_negative_zero(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {"u2": (3.0, 3.0001), "u5": (3.0, 2.9999)})])
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["values"][0]["change_pct"], {"u2": 0.0, "u5": 0.0})
        self.assertEqual(str(cookbook.entry_of(self.campaign)[1]["values"][0]["change_pct"]["u5"]), "0.0")

    def test_a_baseline_alone_is_nothing_to_learn(self):
        self.add_baseline()
        with self.assertRaisesRegex(CookbookError, "screen"):
            cookbook.entry_of(self.campaign)

    def test_a_screen_none_of_whose_values_was_decided_is_nothing_to_learn(self):
        self.add_screen([("spec2", "spec", {"u2": "not evaluated (arm spec21 disturbed)", "u5": SAME}, {})])
        with self.assertRaisesRegex(CookbookError, "decided"):
            cookbook.entry_of(self.campaign)

    def test_a_campaign_without_an_intake_has_nothing_to_learn_from(self):
        self.screened()
        os.remove(os.path.join(self.dir, "intake.json"))
        with self.assertRaisesRegex(CookbookError, "intake.json"):
            cookbook.entry_of(self.campaign)

    def test_an_intake_that_misses_what_the_entry_needs_is_refused(self):
        self.screened()
        found = intake()
        del found["sizes"]
        write_json(os.path.join(self.dir, "intake.json"), found)
        with self.assertRaisesRegex(CookbookError, "intake"):
            cookbook.entry_of(self.campaign)

    def test_a_screen_report_that_cannot_be_read_is_refused(self):
        self.screened()
        write_json(os.path.join(self.dir, "screen", "SCREEN.json"), {"base": {"engine": "llama-vulkan"}, "arms": [{"name": "x"}]})
        with self.assertRaisesRegex(CookbookError, "SCREEN.json"):
            cookbook.entry_of(self.campaign)

    def test_the_screen_of_another_engine_teaches_nothing_about_this_one(self):
        self.screened()
        with self.assertRaisesRegex(CookbookError, "llama-hip"):
            cookbook.entry_of(self.campaign, "llama-hip")
        self.add_series("family-x-c3", [("old1", "llama-hip", "c9"), ("new1", "llama-hip", "c3")], [(["old1"], ["new1"], {"u2": SAME})])
        key, found = cookbook.entry_of(self.campaign, "llama-hip")
        self.assertEqual((key["engine"], found["values"], [patch["name"] for patch in found["patches"]]), ("llama-hip", [], ["family-x-c3"]))

    def test_the_baseline_leaves_out_an_arm_that_failed_was_disturbed_or_was_off_a_card_with_room(self):
        self.add_baseline(summaries={"llama-hip": "engine did not start"})
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["baseline"], {"llama-vulkan": {"u2": 100.0, "u5": 110.0}})
        result = read_json(os.path.join(self.dir, "series", "baseline", "RESULT.json"))
        for spoiled in ({"disturbed": True}, {"disturbed": False, "off_card": "not all on the card, which had room for it"}):
            result["arms"]["llama-hip"] = {"failed": None, "summary": {"u2": {"median": 50.0}}, **spoiled}
            write_json(os.path.join(self.dir, "series", "baseline", "RESULT.json"), result)
            self.assertEqual(list(cookbook.entry_of(self.campaign)[1]["baseline"]), ["llama-vulkan"])

    def test_without_a_baseline_the_entry_has_none(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["baseline"], {})

    def test_the_baseline_is_rounded_to_three_decimals(self):
        self.add_baseline(("llama-vulkan",), summaries={"llama-vulkan": {"u2": 146.87650000000002}})
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["baseline"], {"llama-vulkan": {"u2": 146.877}})

    def test_the_adoption_is_what_adopt_json_starts_the_engine_with(self):
        self.screened()
        write_json(os.path.join(self.dir, "adopt", "ADOPT.json"), {"arm": {"name": "ub128", "config_patch": None}, "start": {"engine": "llama-vulkan", "options": {"max_context": 4096, "ubatch": 512}},
                                                                    "calibration": {}, "commit": "0" * 40})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["adopted"], {"engine": "llama-vulkan", "options": {"max_context": 4096, "ubatch": 512}, "config_patch": None})

    def test_the_configuration_change_that_the_adopted_arm_carried_is_in_the_recipe_with_the_start(self):
        """The recipe of the Nano campaign said `adopted {"engine": "strata-nemochonk", "options": {"max_context": 1048576}}`: the `--promote 8` that the start depends on (the launcher's
        configuration holds it, the arm carried it) was nowhere in it, and a recipe that teaches that start teaches one that lacks it."""
        self.screened()
        patch = {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}
        write_json(os.path.join(self.dir, "adopt", "ADOPT.json"), {"arm": {"name": "promote8", "config_patch": patch}, "start": {"engine": "llama-vulkan", "options": {"max_context": 4096}},
                                                                    "calibration": {}, "commit": "0" * 40})
        found = cookbook.entry_of(self.campaign)[1]["adopted"]
        self.assertEqual(found, {"engine": "llama-vulkan", "options": {"max_context": 4096}, "config_patch": patch})
        text = "\n".join(cookbook._show_entry({**entry(), "adopted": found}))
        self.assertIn('adopted llama-vulkan {"max_context": 4096}, with the configuration change {"strata_nemochonk": {"extra_args": ["--promote", "8"]}}', text)
        self.assertIn("adopted llama-vulkan {\"max_context\": 4096}\n", "\n".join(cookbook._show_entry(entry())) + "\n")  # no change: the line says nothing of one
        for broken in ({"arm": {"name": "x", "config_patch": []}}, {}):  # an ADOPT.json whose arm.config_patch is neither an object nor null, or that has no arm, is not read
            with self.subTest(broken=broken):
                write_json(os.path.join(self.dir, "adopt", "ADOPT.json"), {**broken, "start": {"engine": "llama-vulkan", "options": {}}})
                with self.assertRaisesRegex(CookbookError, "cannot be read as an adoption: it has no arm, or one whose config_patch is neither an object nor null"):
                    cookbook.entry_of(self.campaign)

    def test_an_adoption_of_before_the_record_kept_the_configuration_change_carried_none(self):
        """`cookbook learn` of huihui-qwen3-5-4b (adopted 2026-12-10) and of ds41-iq1s ended with `its arm has no config_patch`, while `adopt` read the same file as an arm that carried none."""
        self.screened()
        write_json(os.path.join(self.dir, "adopt", "ADOPT.json"), {"arm": {"file": "arm.json", "name": "llama-vulkan", "engine": "llama-vulkan", "options": {"max_context": 262144}}, "start": {"engine": "llama-vulkan", "options": {"max_context": 262144}}})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["adopted"], {"engine": "llama-vulkan", "options": {"max_context": 262144}, "config_patch": None})

    def test_an_adoption_that_is_being_made_is_the_one_given(self):
        self.screened()
        write_json(os.path.join(self.dir, "adopt", "ADOPT.json"), {"start": {"engine": "llama-hip", "options": {}}})
        given = {"engine": "llama-vulkan", "options": {"ubatch": 128}, "config_patch": None}
        self.assertEqual(cookbook.entry_of(self.campaign, adopted=given)[1]["adopted"], given)

    def test_an_adopt_json_that_cannot_be_read_is_refused(self):
        self.screened()
        write_json(os.path.join(self.dir, "adopt", "ADOPT.json"), {"arm": {}})
        with self.assertRaisesRegex(CookbookError, "ADOPT.json"):
            cookbook.entry_of(self.campaign)

    def test_the_adopt_file_is_the_one_adopt_writes(self):
        self.assertEqual(cookbook.ADOPT_FILE, os.path.join(adopt.ADOPT_DIR, adopt.REPORT_FILE))

    def test_the_build_is_the_family_and_the_stamp_of_the_engine(self):
        self.screened()
        with mock.patch.object(cookbook, "_stamp_of", return_value=({"pin": "d" * 40, "patches": "e" * 64}, BUILT)) as stamp:
            found = cookbook.entry_of(self.campaign)[1]["build"]
        self.assertEqual(found, {"family": "llama", "pin": "d" * 40, "patches": "e" * 64})
        stamp.assert_called_with("llama-vulkan")

    def test_the_build_is_not_known_when_an_arm_has_no_time(self):
        self.screened()
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"], BUILD)
        write_json(os.path.join(self.dir, "series", "screen", "arms", "ub128", "arm.json"), {"name": "ub128"})  # it may be older than the build
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_the_build_is_unknown_when_an_arm_of_the_screen_started_before_it_was_made(self):
        self.screened()
        write_json(os.path.join(self.dir, "series", "screen", "arms", "ub128", "arm.json"), {"name": "ub128", "started": EARLY})
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_the_build_is_unknown_when_an_arm_of_a_patch_series_started_before_it_was_made(self):
        self.screened()
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SAME})], started=LATE)
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"], BUILD)
        write_json(os.path.join(self.dir, "series", "family-x-c3", "arms", "old1", "arm.json"), {"name": "old1", "variant": None, "started": EARLY})
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_the_arms_of_the_other_series_say_nothing_about_the_build(self):
        self.screened()
        self.add_series("c1-swaps24", [("base1", "llama-vulkan", None), ("swaps1", "llama-vulkan", None)], [(["base1"], ["swaps1"], {"u2": SAME})], started=EARLY)
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"], BUILD)

    def stamped(self, sid: str, name: str, patches: str | None, **more) -> None:
        """The arm recorded the build that it ran on, as `arms.run_arm` writes it (None: it recorded none)."""
        path = os.path.join(self.dir, "series", sid, "arms", name, "arm.json")
        write_json(path, {**read_json(path), "build_stamp": None if patches is None else {"pin": "1579b02545274244eb159d204218d8dfab37baf0", "patches": patches * 64, "script": "7" * 64, "tools": {}, "since": EARLY}, **more})

    def test_the_build_is_the_one_that_the_arms_recorded_when_they_agree_whatever_stands_on_the_disk_now(self):
        """All 16 arms of muse-glimmer-1-5-30b recorded the patches d03812ac and all 16 of qwen3-5-2b 4fe90364. The engine was built again since, so both entries said `build null`, and a recipe with no build leaves nothing out."""
        self.screened()
        names = os.listdir(os.path.join(self.dir, "series", "screen", "arms"))
        for name in names:
            self.stamped("screen", name, "d")
        recorded = {"family": "llama", "pin": "1579b02545274244eb159d204218d8dfab37baf0", "patches": "d" * 64}
        for built in (BUILT, datetime.fromisoformat(LATE).timestamp() + 1, None):  # built before the arms, built again since, no stamp
            with self.subTest(built=built):
                self.built = built
                self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"], recorded)
        self.stamped("screen", names[0], "4")  # another build is another engine: the entry has one build or none
        self.built = BUILT
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])
        self.stamped("screen", names[0], None)  # it says nothing, and the build that stands now is another one than the others say
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_the_arms_of_a_variant_do_not_say_the_build_of_the_launcher(self):
        self.screened()
        for name in os.listdir(os.path.join(self.dir, "series", "screen", "arms")):
            self.stamped("screen", name, "d")
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SAME})])
        self.stamped("family-x-c3", "old1", "d")
        self.built = None
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"]["patches"], "d" * 64)

    def test_the_build_is_unknown_when_it_has_no_stamp(self):
        self.screened()
        self.built = None
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_the_build_is_unknown_exactly_when_the_arm_started_before_the_stamp_was_written(self):
        self.screened()
        for built, expected in ((datetime.fromisoformat(LATE).timestamp() + 1, None), (datetime.fromisoformat(LATE).timestamp() - 1, BUILD)):
            with self.subTest(built=built):
                self.built = built
                self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"], expected)


class TraitsTest(CookbookBase):
    """What kind of model a campaign was of: whether it has experts, what the launcher drafts with by default, and whether some of its layers see a window alone."""

    DRAFTER = {"path": "/m/drafter.gguf", "bytes": 1, "hidden_size": 8, "block_size": 8, "target_layers": [1]}

    def of(self) -> dict | None:
        return cookbook.traits_of(self.campaign, self.data_dir)

    def test_the_traits_of_a_model(self):
        window = [1, 1, 1, 0] * 13  # 39 of 52 layers
        for what, model, head, drafter, swa_layers, traits in (
                ("a dense model with a drafter on disk and a window", {"moe": False, "mtp": False}, False, self.DRAFTER, window, {"moe": False, "drafter": "dflash2", "swa": True}),
                ("experts and a DSpark drafter on disk", {"moe": True, "mtp": False}, False, {**self.DRAFTER, "kind": "dspark"}, None, {"moe": True, "drafter": "dspark", "swa": False}),
                ("experts and a head", {"moe": True, "mtp": True}, True, None, None, {"moe": True, "drafter": "mtp", "swa": False}),
                ("a head beside a drafter: the launcher drafts with the head", {"moe": False, "mtp": True}, True, self.DRAFTER, [0] * 52, {"moe": False, "drafter": "mtp", "swa": False}),
                ("nothing to draft with", {"moe": False, "mtp": False}, False, None, None, {"moe": False, "drafter": "none", "swa": False})):
            with self.subTest(what):
                self.write_intake(model=model)
                self.write_drafters(head, drafter)
                self.register(swa_layers)
                self.assertEqual(self.of(), traits)

    def test_a_model_without_a_drafters_report_or_a_registry_entry_has_no_traits(self):
        report = os.path.join(self.dir, cookbook.DRAFTERS_FILE)
        self.write_drafters(False, None)
        self.assertIsNone(self.of())  # the registry has no entry of the file
        self.register()
        self.assertEqual(self.of(), {"moe": False, "drafter": "none", "swa": False})
        os.unlink(report)
        self.assertIsNone(self.of())  # the phase was skipped: whether a drafter fits a model with no head is not known
        self.write_intake(model={"mtp": True})
        self.assertEqual(self.of(), {"moe": False, "drafter": "mtp", "swa": False})  # the head is in the model's own file: no report is needed

    def test_a_model_that_was_deleted_has_no_traits(self):
        os.makedirs(os.path.dirname(self.model))
        with open(self.model, "w", encoding="utf-8") as handle:
            handle.write("a model")
        self.write_drafters(True, None)
        self.register()
        self.assertIsNotNone(self.of())
        os.unlink(self.model)
        self.assertIsNone(self.of())  # the registry holds the file and cannot read it any more

    def test_a_drafters_report_that_cannot_be_read_is_refused(self):
        self.register()
        for found in ({}, [], {"mtp": {"head": False}}, {"mtp": {}, "dflash2": {"drafter": None}}):
            with self.subTest(found=found):
                write_json(os.path.join(self.dir, cookbook.DRAFTERS_FILE), found)
                with self.assertRaisesRegex(CookbookError, r"DRAFTERS\.json cannot be read"):
                    self.of()

    def test_the_drafters_file_is_the_one_drafters_writes(self):
        self.assertEqual(cookbook.DRAFTERS_FILE, os.path.join(drafters.DRAFTERS_DIR, drafters.REPORT_FILE))

    def test_the_entry_has_the_traits_that_the_registry_of_the_configuration_says(self):
        self.screened()
        self.write_drafters(False, self.DRAFTER)
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["traits"])
        self.register([1, 0])
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["traits"], {"moe": False, "drafter": "dflash2", "swa": True})
        with mock.patch.dict(os.environ, {"FIREMINE_DATA_DIR": os.path.join(self.tmp, "elsewhere")}):
            self.assertIsNone(cookbook.entry_of(self.campaign)[1]["traits"])
        with mock.patch.object(cookbook.firemine_config, "load", side_effect=cookbook.firemine_config.ConfigError("bad port")), self.assertRaisesRegex(CookbookError, "bad port"):
            cookbook.entry_of(self.campaign)

    def test_show_says_the_traits(self):
        for traits, line in (({"moe": False, "drafter": "dflash2", "swa": True}, "  traits dense, dflash2, window"), ({"moe": True, "drafter": "mtp", "swa": False}, "  traits moe, mtp, no window"),
                             ({"moe": False, "drafter": "none", "swa": False}, "  traits dense, no drafter, no window"), (None, "  traits not known")):
            with self.subTest(traits=traits):
                self.assertIn(line, cookbook._show_entry(entry(traits=traits)))


def facts(argv=ARGV, env=ENV_SET, row=ROW, configs=(), layers=LAYERS) -> dict:
    return cookbook.base_facts(row, argv, env, configs, layers)


class BaseTest(unittest.TestCase):
    """`base_facts`: what a base arm was judged on, from the row it started with and the command line and environment it launched, without what names the model, the port, the alias,
    the context, the device or the number of experts or layers on the CPU: the same facts whichever campaign, port and device made them."""

    def test_the_facts_of_a_llama_base(self):
        self.assertEqual(facts(), FACTS)
        self.assertEqual(list(facts()), ["drafter", "spec", "kv_type", "env", "flags", "ram_share"])

    def test_the_drafter_the_draft_size_and_the_kv_type_come_from_the_row(self):
        found = facts(row={**ROW, "drafter": "mtp", "spec": 2, "kv_type": "q8_0"})
        self.assertEqual((found["drafter"], found["spec"], found["kv_type"]), ("mtp", 2, "q8_0"))

    def test_what_names_the_model_and_the_place_is_left_out(self):
        other = ["/other/llama-server", "--model", "/elsewhere/Another.gguf", "--host", "127.0.0.1", "--port", "19999", "--alias", "another-9", "--offline", "-np", "1", "--jinja",
                 "-ngl", "12", "--n-cpu-moe", "30", "-c", "131072", "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-dev", "Vulkan1", "--main-gpu", "1", "-ts", "1,1"]
        env = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "GGML_VK_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "0", "DRI_PRIME": "pci-0000_0a_00_0!"}
        self.assertEqual(facts(other, env), FACTS)

    def test_the_form_with_an_equals_sign_and_the_long_names_are_left_out_too(self):
        argv = ["llama-server", "--model=/m/x.gguf", "--ctx-size=4096", "--port=1", "--alias=x", "--device=Vulkan0", "--n-gpu-layers=all", "--cpu-moe", "-fa", "on"]
        self.assertEqual(facts(argv, {})["flags"], ["-fa on"])

    def test_a_flag_that_is_a_setting_is_kept_with_its_value(self):
        argv = ARGV + ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "-b", "-1", "--no-mmap", "-t=8"]
        self.assertEqual(facts(argv)["flags"], sorted(FACTS["flags"] + ["--spec-type draft-mtp", "--spec-draft-n-max 2", "-b -1", "--no-mmap", "-t 8"]))

    def test_the_flags_are_sorted_so_that_the_order_of_the_launch_does_not_matter(self):
        self.assertEqual(facts(["x", "-fa", "on", "--jinja", "-ctk", "q4_0", "--offline"], {})["flags"], ["--jinja", "--offline", "-ctk q4_0", "-fa on"])
        self.assertEqual(facts(["x", "--offline", "-ctk", "q4_0", "--jinja", "-fa", "on"], {})["flags"], ["--jinja", "--offline", "-ctk q4_0", "-fa on"])

    def test_the_expert_cache_and_the_load_mode_are_facts_of_the_base(self):
        """An expert cache changes what every other value does: its flags must be in the facts, and another size or share is another base."""
        argv = ARGV + ["--moe-cache-mib", "1024", "--moe-cache-cpu-share", "0.5", "-lzm", "off", "--no-mmap"]
        found = facts(argv)["flags"]
        for flag in ("--moe-cache-mib 1024", "--moe-cache-cpu-share 0.5", "-lzm off", "--no-mmap"):
            self.assertIn(flag, found)
        self.assertNotEqual(facts(ARGV + ["--moe-cache-mib", "2048"]), facts(ARGV + ["--moe-cache-mib", "1024"]))
        self.assertNotEqual(facts(ARGV + ["--moe-cache-cpu-share", "0.25"]), facts(ARGV + ["--moe-cache-cpu-share", "0.5"]))
        self.assertNotEqual(facts(ARGV + ["-lzm", "off"]), facts(ARGV))
        self.assertNotEqual(facts(ARGV + ["--no-mmap"]), facts(ARGV))

    def test_a_path_in_the_environment_is_its_file_name(self):
        found = facts(env={**ENV_SET, "LLAMA_MTP_DRAFT_VOCAB_FILE": "/home/a/firemine/firemine/mtp_vocab/gpt2-qwen35-248320.txt", "REMOVED": None})
        self.assertEqual(found["env"], {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1", "LLAMA_MTP_DRAFT_VOCAB_FILE": "gpt2-qwen35-248320.txt", "REMOVED": None})
        self.assertEqual(list(found["env"]), sorted(found["env"]))

    def test_another_setting_is_another_base(self):
        base = facts()
        for name, other in (("a flag", facts(ARGV[:-2] + ["-fa", "off"])), ("a flag value", facts([w if w != "q4_0" else "q8_0" for w in ARGV])),
                            ("a new flag", facts(ARGV + ["--no-mmap"])), ("a variable", facts(env={**ENV_SET, "X": "1"})),
                            ("a variable value", facts(env={**ENV_SET, "GGML_VK_ALLOW_GRAPHICS_QUEUE": "0"})), ("the drafter", facts(row={**ROW, "drafter": "mtp"})),
                            ("the draft size", facts(row={**ROW, "spec": 3})), ("the kv type", facts(row={**ROW, "kv_type": "f16"}))):
            with self.subTest(name):
                self.assertNotEqual(other, base)


class RamShareTest(unittest.TestCase):
    """The number of layers whose experts the host holds is part of the facts as a share of the model's layers: it is not equality that is asked of it (`cookbook_advice`)."""

    def test_the_share_is_the_layers_with_their_experts_in_ram_over_the_layers_of_the_model(self):
        self.assertEqual(cookbook.ram_share_of({**ROW, "cpu_moe_layers": 8}, 32), 0.25)
        self.assertEqual(cookbook.ram_share_of({**ROW, "cpu_moe_layers": 30}, 40), 0.75)
        self.assertEqual(cookbook.ram_share_of({**ROW, "cpu_moe_layers": 10}, 30), 0.333)
        self.assertEqual(cookbook.ram_share_of({**ROW, "cpu_moe_layers": 36}, 32), 1.0)  # not more than all

    def test_a_dense_model_partly_on_the_card_has_the_layers_that_are_not_on_it_in_ram(self):
        """`gpu_layers` is what the matrix sets for a model with no experts to move: the layers that the card does not hold are on the host."""
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 20}, 40), 0.5)
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 38}, 40), 0.05)
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 0}, 40), 1.0)
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 40}, 40), 0.0)
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 60}, 40), 0.0)  # not less than none
        self.assertEqual(cookbook.ram_share_of({"max_context": 4096, "gpu_layers": 10}, 40), 0.75)  # the real row drops the keys that are null

    def test_a_row_with_both_counts_has_the_larger_share(self):
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 20, "cpu_moe_layers": 30}, 40), 0.75)
        self.assertEqual(cookbook.ram_share_of({**ROW, "gpu_layers": 30, "cpu_moe_layers": 4}, 40), 0.25)

    def test_the_share_of_a_dense_model_is_in_the_facts(self):
        self.assertEqual(facts(row={**ROW, "gpu_layers": 20}, layers=40)["ram_share"], 0.5)
        self.assertEqual(facts(row={**ROW, "gpu_layers": 38}, layers=40)["ram_share"], 0.05)

    def test_no_experts_in_ram_is_a_share_of_zero(self):
        self.assertEqual(cookbook.ram_share_of(ROW, 32), 0.0)
        self.assertEqual(cookbook.ram_share_of({**ROW, "cpu_moe_layers": 0}, 32), 0.0)

    def test_a_row_that_has_dropped_the_key_for_a_null_is_a_share_of_zero(self):
        """`screen` keeps the options that are set: the real CANDIDATES.json of a model that fits the card has no `cpu_moe_layers` at all."""
        self.assertEqual(cookbook.ram_share_of({"max_context": 4096}, 32), 0.0)

    def test_an_engine_given_a_run_config_has_no_share_and_a_model_with_no_layers_has_none(self):
        self.assertIsNone(cookbook.base_facts(STRATA_ROW, STRATA_ARGV, {}, [STRATA_RUN], 40)["ram_share"])
        self.assertEqual(cookbook.base_facts(ROW, ARGV, {}, [], 40)["ram_share"], 0.0)
        for layers in (None, 0, -1, True, "32"):
            with self.subTest(layers=layers):
                self.assertIsNone(cookbook.ram_share_of({**ROW, "cpu_moe_layers": 8}, layers))

    def test_it_is_in_the_facts_and_only_the_share_not_the_count_is(self):
        self.assertEqual(facts(row={**ROW, "cpu_moe_layers": 8})["ram_share"], 0.25)
        self.assertEqual(facts(["x", "--n-cpu-moe", "8"], {}, {**ROW, "cpu_moe_layers": 8})["flags"], [])

    def test_the_knobs_that_depend_on_it_are_the_ones_the_catalog_says(self):
        self.assertEqual(cookbook.catalog_by_ram("llama-vulkan"), set(['mc_cs0', 'mc_cs05', 'mcache', 'mcache_cs09', 'moe_less', 'moe_more', 'nocache', 'pin16', 'poll0', 'poll100', 'readahead_off', 'readahead_on', 'short_ubatch_off', 't12', 't14', 't15', 'threads10', 'threads8', 'ub1024c2', 'ub1024p2', 'ub2048c6', 'ub2048p6']))  # threads8 and threads10 are the arms that only the ladder of `threads` makes
        self.assertEqual(cookbook.catalog_by_ram("strata-q4"), set())
        with self.assertRaises(CookbookError):
            cookbook.catalog_by_ram("frobnicate")


class LadderValuesTest(CookbookBase):
    """An arm that only a knob's ladder makes (`promote16`, which `screen --again` makes as `--promote 16`) is a value of the catalog for the cookbook: it was left out of the recipe with the
    note `no value of that name in that knob now` (review3, need of plan6-ladder)."""

    PROMOTE16 = {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", "16"]}}}

    def test_the_catalog_of_the_cookbook_has_the_numbers_of_the_ladder(self):
        changes = cookbook.catalog_changes("strata-nemochonk")
        for number in (16, 32, 64):
            self.assertEqual(changes["promote%d" % number], {"config_patch": {"strata_nemochonk": {"extra_args": ["--promote", str(number)]}}})
        self.assertIn("promote8", changes)  # the values of the file are there as before
        self.assertIn("promote16", cookbook.catalog_by_ram("strata-nemochonk"))  # the knob depends on how much of the experts the host holds: so do its numbers
        self.assertNotIn("promote16", cookbook.catalog_at_fill("strata-nemochonk"))
        self.assertIn("chunk256", cookbook.catalog_at_fill("strata-nemochonk"))

    def test_a_screen_value_that_only_the_ladder_made_is_learned_with_its_change(self):
        self.write_intake(configs={"strata-nemochonk": {"max_context": 4096}})
        self.add_screen([("promote16", "promote", {"u2": FASTER, "u5": SAME}, {"u2": (75.5, 78.8), "u5": (100.0, 100.0)})], engine="strata-nemochonk", argv=STRATA_ARGV, configs=[STRATA_RUN])
        notes = []
        values = cookbook.entry_of(self.campaign, note=notes.append)[1]["values"]
        self.assertEqual([(value["name"], value["knob"], value["change"], value["outcome"]) for value in values], [("promote16", "promote", self.PROMOTE16, "faster")])
        self.assertEqual(notes, [])


class StrataBaseTest(unittest.TestCase):
    """A Strata launch is the Python server's command line; the engine's own flags and variables are in the run config that `--config` names. The facts hold both, for `strata` and
    `strata-inkling`, so that two bases with another `--adapt-swaps`, `STRATA_ROUTE_WIN` or `extra_args` are not alike."""

    def facts(self, config=STRATA_RUN, **env):
        return cookbook.base_facts(STRATA_ROW, STRATA_ARGV, {"STRATA_PLE_ANON_RAM": "1", **env}, [config], None)

    def with_args(self, *words, drop=()):
        config = json.loads(json.dumps(STRATA_RUN))
        config["args"] = [word for word in config["args"] if word not in drop] + list(words)
        return config

    def test_the_facts_of_a_strata_base_hold_the_arguments_and_the_variables_of_the_engine(self):
        self.assertEqual(self.facts(), STRATA_FACTS)

    def test_what_names_the_model_the_context_or_the_log_is_left_out(self):
        text = json.dumps(self.facts())
        for named in ("pack-resident", "trunk40", "model-00002", "expert-profile", "/strata/rt", "logs", "model-7", "tokenizer", "--max-context", "--mtp", "--pack", "--native"):
            self.assertNotIn(named, text)

    def test_another_adapt_swaps_is_another_base(self):
        """The reviewer's case: ADAPT_SWAPS 24 against 96 gave equal facts, because only the server's command line was read."""
        self.assertNotEqual(self.facts(self.with_args("--adapt-swaps", "96")), self.facts())
        self.assertNotEqual(self.facts(self.with_args("--adapt-swaps", "48", drop=("--adapt-swaps", "24"))), self.facts())
        self.assertIn("--adapt-swaps 96", self.facts(self.with_args("--adapt-swaps", "96"))["flags"])

    def test_another_engine_variable_in_the_run_config_is_another_base(self):
        config = json.loads(json.dumps(STRATA_RUN))
        config["env"]["STRATA_ROUTE_WIN"] = "1"
        self.assertNotEqual(self.facts(config), self.facts())
        self.assertEqual(self.facts(config)["env"]["STRATA_ROUTE_WIN"], "1")

    def test_a_variable_of_the_process_the_server_is_started_with_is_a_fact_too(self):
        self.assertNotEqual(self.facts(STRATA_INKLING_SHARED_PREFIX="1"), self.facts())

    def test_the_extra_arguments_of_the_configuration_are_facts(self):
        """`strata_q4.extra_args` lands in the run config's args after the adapter's."""
        self.assertNotEqual(self.facts(self.with_args("--lookahead", "0")), self.facts())
        self.assertNotEqual(self.facts(self.with_args("--pcie-mode", "direct")), self.facts())

    def test_a_run_config_that_names_another_model_or_another_context_gives_the_same_facts(self):
        config = json.loads(json.dumps(STRATA_RUN))
        config["model_name"], config["log"], config["tokenizer"] = "another-model", "/elsewhere/logs/x.log", "/elsewhere/tokenizer"
        config["args"] = [word.replace("/m/", "/other/").replace("1048576", "262144") for word in config["args"]]
        self.assertEqual(self.facts(config), self.facts())

    def test_the_arguments_of_two_run_configs_are_both_read(self):
        found = cookbook.base_facts(STRATA_ROW, STRATA_ARGV, {}, [STRATA_RUN, {"args": ["--extra", "1"], "env": {"X": "1"}}], None)
        self.assertIn("--extra 1", found["flags"])
        self.assertEqual(found["env"]["X"], "1")

    def test_a_run_config_without_arguments_or_variables_adds_nothing(self):
        self.assertEqual(cookbook.base_facts(STRATA_ROW, STRATA_ARGV, {}, [{"exe": "/x"}], None), cookbook.base_facts(STRATA_ROW, STRATA_ARGV, {}, [], None))

    def test_a_pack_that_is_the_engines_argument_with_a_value_that_is_not_a_path_is_still_a_model_flag(self):
        config = json.loads(json.dumps(STRATA_RUN))
        config["args"] += ["--native=trunk.gguf", "--ctx", "4096"]
        self.assertEqual(self.facts(config), self.facts())


class PlainBaseTest(CookbookBase):
    """A recipe's values were judged against a plain base arm; a screen made on any other base teaches no value (`overgear.cookbook.beyond_plain`, the test `screen` applies too)."""

    NOT_PLAIN = (("options", {"options": {"max_context": 4096, "ubatch": 256}}, "options ubatch"), ("extra_argv", {"extra_argv": ["-t", "4"]}, "extra_argv"),
                 ("env", {"env": {"X": "1"}}, "env"), ("config_patch", {"config_patch": {"llama": {}}}, "config_patch"), ("variant", {"variant": "c19"}, "variant"),
                 ("sampled", {"sampled": True}, "sampl"), ("draft_route", {"draft_route": {"a": 1}}, "draft_route"))

    def test_the_test_is_one_function_for_a_dict_and_an_arm_spec(self):
        plain = screen.arms.ArmSpec(name="base1", model_id="m", engine="llama-vulkan", options={"max_context": 4096}, extra_argv=[], env={}, workloads=["u2"])
        self.assertEqual(cookbook.beyond_plain(plain), [])
        self.assertEqual(cookbook.beyond_plain(PLAIN_BASE), [])
        self.assertEqual(cookbook.beyond_plain({"options": {"max_context": 1}}), [])  # a base without the other fields has none of them
        for name, change, word in self.NOT_PLAIN:
            with self.subTest(name):
                as_dict = cookbook.beyond_plain({**PLAIN_BASE, **change})
                as_spec = cookbook.beyond_plain(dataclasses.replace(plain, **change))
                self.assertEqual(as_dict, as_spec)
                self.assertEqual(len(as_dict), 1)
                self.assertIn(word, as_dict[0])

    def test_the_screen_module_has_no_test_of_its_own(self):
        self.assertFalse(hasattr(screen, "beyond_plain"))

    def test_no_value_is_learned_from_a_screen_whose_base_is_not_plain_and_the_reason_is_said(self):
        for name, change, word in self.NOT_PLAIN:
            with self.subTest(name):
                self.add_baseline()
                self.add_screen([("ub128", "ub", {"u2": FASTER, "u5": SAME}, {"u2": (100.0, 105.0)})], base=change)
                self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SLOWER})])
                notes = []
                _, found = cookbook.entry_of(self.campaign, note=notes.append)
                self.assertEqual(found["values"], [])
                self.assertEqual([patch["name"] for patch in found["patches"]], ["family-x-c3"], "a patch series can still be learned")
                self.assertEqual((found["base"], found["base_gap_pct"]), (None, {}))
                self.assertEqual(len(notes), 1)
                self.assertIn(word, notes[0])
                self.assertRegex(notes[0], r"plain")
                shutil.rmtree(os.path.join(self.dir, "series"))

    def test_with_no_patch_either_it_is_nothing_to_learn_and_says_why(self):
        self.add_screen([("ub128", "ub", {"u2": FASTER, "u5": SAME}, {"u2": (100.0, 105.0)})], base={"extra_argv": ["-t", "4"]})
        with self.assertRaisesRegex(CookbookError, r"extra_argv.*plain"):
            cookbook.entry_of(self.campaign)

    def test_a_plain_base_keeps_its_values(self):
        self.screened()
        self.assertEqual(len(cookbook.entry_of(self.campaign, note=lambda text: self.fail(text))[1]["values"]), 4)

    def test_a_screen_without_the_fields_of_the_base_is_plain(self):
        self.screened()
        report = read_json(os.path.join(self.dir, "screen", "SCREEN.json"))
        report["base"] = {"model_id": "m", "engine": "llama-vulkan", "options": {"max_context": 4096}}
        write_json(os.path.join(self.dir, "screen", "SCREEN.json"), report)
        self.assertEqual(len(cookbook.entry_of(self.campaign)[1]["values"]), 4)


class BaseOfEntryTest(CookbookBase):
    def test_the_entry_keeps_the_facts_of_the_base_the_values_were_judged_on(self):
        self.screened()
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base"], FACTS)

    def test_they_are_made_from_the_row_of_candidates_json_and_the_launch_of_base1(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})], row={"drafter": "mtp", "spec": 1, "kv_type": "q8_0"},
                        argv=ARGV + ["--spec-type", "draft-mtp"], env_set={**ENV_SET, "LLAMA_MTP_DRAFT_VOCAB_FILE": "/r/vocab.txt"})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base"], {"drafter": "mtp", "spec": 1, "kv_type": "q8_0", "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1",
                                                                                                                         "LLAMA_MTP_DRAFT_VOCAB_FILE": "vocab.txt"},
                                                                         "flags": sorted(FACTS["flags"] + ["--spec-type draft-mtp"]), "ram_share": 0.0})

    def test_the_share_of_the_layers_with_their_experts_in_ram_is_made_from_the_row_and_the_layers_of_the_model(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})], row={"cpu_moe_layers": 8})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base"]["ram_share"], 0.25)
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})], row={"max_context": 4096, "kv_type": "q4_0"}, whole_row=True)  # as `screen` writes a row that keeps all on the card
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base"]["ram_share"], 0.0)
        found = intake()
        del found["model"]["layers"]
        write_json(os.path.join(self.dir, "intake.json"), found)
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["base"]["ram_share"])

    def strata_screen(self, **kwargs):
        self.write_intake(configs={"strata-q4": {"max_context": 4096}})
        self.add_screen([("swaps12", "adapt_swaps", {"u2": SAME, "u5": SAME}, {})], engine="strata-q4", argv=STRATA_ARGV, env_set={"STRATA_PLE_ANON_RAM": "1"}, row=STRATA_ROW,
                        whole_row=True, configs=kwargs.pop("configs", [STRATA_RUN]), **kwargs)

    def test_the_base_of_a_strata_screen_holds_what_the_run_config_of_its_engine_held(self):
        self.strata_screen()
        key, found = cookbook.entry_of(self.campaign)
        self.assertEqual(key, {"arch": "qwen35", "engine": "strata-q4", "memory": "ram"})
        self.assertEqual(found["base"], STRATA_FACTS)

    def test_another_adapt_swaps_in_the_run_config_is_another_base_in_the_entry(self):
        self.strata_screen()
        before = cookbook.entry_of(self.campaign)[1]["base"]
        other = json.loads(json.dumps(STRATA_RUN))
        other["args"][other["args"].index("--adapt-swaps") + 1] = "96"
        other["env"]["STRATA_ROUTE_WIN"] = "1"
        self.strata_screen(configs=[other])
        after = cookbook.entry_of(self.campaign)[1]["base"]
        self.assertNotEqual(after, before)
        self.assertIn("--adapt-swaps 96", after["flags"])
        self.assertEqual(after["env"]["STRATA_ROUTE_WIN"], "1")

    def test_a_strata_screen_whose_base_left_no_run_config_is_refused_not_learned_blind(self):
        self.strata_screen(configs=[])
        with self.assertRaisesRegex(CookbookError, r"no run config.*strata-q4"):
            cookbook.entry_of(self.campaign)

    def test_a_llama_screen_needs_no_run_config(self):
        self.screened()
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base"], FACTS)

    def test_a_screen_that_cannot_say_what_its_base_launched_is_refused(self):
        self.screened()
        os.unlink(os.path.join(self.dir, "screen", "CANDIDATES.json"))
        with self.assertRaisesRegex(CookbookError, "CANDIDATES.json"):
            cookbook.entry_of(self.campaign)
        self.screened()
        write_json(os.path.join(self.dir, "series", "screen", "arms", "base1", "arm.json"), {"name": "base1", "started": LATE})
        with self.assertRaisesRegex(CookbookError, "base1"):
            cookbook.entry_of(self.campaign)
        self.screened()
        write_json(os.path.join(self.dir, "screen", "CANDIDATES.json"), {"base": {}, "arms": []})
        with self.assertRaisesRegex(CookbookError, "row"):
            cookbook.entry_of(self.campaign)

    def test_a_campaign_with_only_patches_has_no_base(self):
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SLOWER})])
        found = cookbook.entry_of(self.campaign, "llama-vulkan")[1]
        self.assertEqual((found["base"], found["base_gap_pct"], found["values"]), (None, {}, []))

    def test_the_gap_between_the_base_arms_is_kept_for_each_workload_in_percent_of_their_mean(self):
        self.screened()
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base_gap_pct"], {"u2": 0.5, "u5": 0.5})
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})], gaps={"u2": 5.0, "u5": 0.0})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base_gap_pct"], {"u2": 4.88, "u5": 0.0})

    def test_a_workload_whose_gap_is_not_known_has_none(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})], gaps={"u2": 1.0})
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base_gap_pct"], {"u2": 1.0, "u5": None})

    def test_a_cell_that_was_not_evaluated_has_no_gap_and_does_not_refuse_the_screen(self):
        """A base arm that failed or was disturbed leaves the cells of the screen `not evaluated`: no `old_gap`, and the described old arm is null."""
        self.screened()
        path = os.path.join(self.dir, "series", "screen", "RESULT.json")
        result = read_json(path)
        for number, cells in enumerate(result["compare"]):
            if number != 0:
                cells["u2"] = {"word": "not evaluated (arm base2 disturbed)", "target": None, "reached": None, "old": {"base1": {"median": 100.0}, "base2": None}, "new": {"x": None}}
        write_json(path, result)
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base_gap_pct"], {"u2": 0.5, "u5": 0.5})  # the first arm's cell still has it
        for cells in result["compare"]:
            cells["u2"] = {"word": "not evaluated (arm base2 disturbed)", "old": {"base1": {"median": 100.0}, "base2": None}, "new": {}}
        write_json(path, result)
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["base_gap_pct"], {"u2": None, "u5": 0.5})

    def screened_again(self, base1: float, base2: float, started: str = LATE) -> None:
        """A screen of `ub128` whose base arms were 0.5 % apart, then `screen --again b --knobs vk_nodes`, whose base arms ran at `base1` and `base2` on u2: `nodes50` is 1.3 % over their mean, and the
        verdict is that no difference was measured. The report is of both series."""
        self.add_screen([("ub128", "ub", {"u2": FASTER, "u5": SAME}, {"u2": (100.0, 105.0), "u5": (110.0, 110.0)})])
        cells = {"u2": {"old_gap": abs(base1 - base2), "old": {"base1": {"median": base1}, "base2": {"median": base2}}},
                 "u5": {"old_gap": 0.2, "old": {"base1": {"median": 110.0}, "base2": {"median": 110.2}}}}
        words, mean = {"u2": SAME, "u5": SAME}, (base1 + base2) / 2
        self.add_series("screen-b", [(name, "llama-vulkan", None) for name in ("base1", "nodes50", "base2")], [(["base1", "base2"], ["nodes50"], words)], started=started, cells=[cells])
        self.runs("screen-b", {"nodes50": {"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "50"}}})
        path = os.path.join(self.dir, "screen", "SCREEN.json")
        report = read_json(path)
        report["series"] = ["screen", "screen-b"]
        report["arms"].append({**report["arms"][0], "name": "nodes50", "knob": "vk_nodes", "verdicts": words, "medians": {"u2": {"old": mean, "new": mean * 1.013}, "u5": {"old": 110.1, "new": 110.0}}})
        write_json(path, report)

    def test_the_gap_is_the_largest_of_the_series_of_the_screen(self):
        """`nodes50` of a later series whose base arms were 7.8 % apart was kept with the 0.5 % of the first series, and the next campaign left it out as `made no difference`: the knob that gave 7.1 % on
        another model."""
        self.screened_again(120.0, 111.0)
        found = cookbook.entry_of(self.campaign)[1]
        self.assertEqual([(value["name"], value["outcome"], value["change_pct"]["u2"]) for value in found["values"]], [("ub128", "faster", 5.0), ("nodes50", "none", 1.3)])
        self.assertEqual(found["base_gap_pct"], {"u2": 7.79, "u5": 0.5})
        item = found["values"][1]
        self.assertFalse(cookbook_advice._could_see(found, item, ["u2", "u5"]))
        self.screened_again(115.0, 115.5)  # base arms as close as the first series': the value was seen to give nothing
        found = cookbook.entry_of(self.campaign)[1]
        self.assertEqual(found["base_gap_pct"], {"u2": 0.5, "u5": 0.5})
        self.assertTrue(cookbook_advice._could_see(found, found["values"][1], ["u2", "u5"]))

    def test_a_series_that_was_added_to_the_screen_is_in_the_time_of_its_values(self):
        later = "2026-12-14T21:00:00+01:00"
        self.screened_again(115.0, 115.5, started=later)
        found = cookbook.entry_of(self.campaign)[1]
        self.assertEqual((found["values_measured"], found["build"]), (later, BUILD))
        self.built = datetime.fromisoformat("2026-12-12T00:00:00+01:00").timestamp()  # built between the two: the entry has values of two builds, and says neither
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_an_arm_that_started_no_engine_does_not_hide_the_build_of_the_others(self):
        """`screen --again b` with one knob whose arm died during a request: `base2` was then not run, and its record, which has no time, made the build of the whole entry unknown, as if that arm could be
        older than the stamp. An arm that was refused did the same."""
        self.screened_again(115.0, 115.5)
        for why in (arms.NOT_RUN + "arm nodes50 failed, so no comparison of arm base2 can be judged", "2.0 GiB of weights do not fit"):
            with self.subTest(why=why):
                write_json(os.path.join(self.dir, "series", "screen-b", "arms", "base2", "arm.json"), {"name": "base2", "started": None, "failed": arms.REFUSED_PREFIX + why})
                found = cookbook.entry_of(self.campaign)[1]
                self.assertEqual((found["build"], found["values_measured"]), (BUILD, LATE))

    def test_a_series_of_the_screen_with_no_result_is_named_and_refused(self):
        self.screened_again(115.0, 115.5)
        os.unlink(os.path.join(self.dir, "series", "screen-b", "RESULT.json"))
        with self.assertRaisesRegex(CookbookError, "screen-b.RESULT.json is missing: the result of the series screen-b of the screen"):
            cookbook.entry_of(self.campaign)

    def test_a_screen_with_no_result_has_no_gap_and_is_refused(self):
        self.screened()
        os.unlink(os.path.join(self.dir, "series", "screen", "RESULT.json"))
        with self.assertRaisesRegex(CookbookError, "RESULT.json"):
            cookbook.entry_of(self.campaign)


class PatchSeriesTest(CookbookBase):
    """A patch series is one whose new arms run a variant of a code job (`c<N>`): the pin, the bump and the switch series of the same dossier are not."""

    FAMILY = "family-hip-fewer-launches-c19"

    def add_patch(self, sid: str = FAMILY, new: str = "c19", old: str | None = "strata-q4-x-6c419faa12ea", words: dict | None = None, engine: str = "llama-vulkan", **kwargs) -> None:
        self.add_series(sid, [("old1", engine, old), ("new1", engine, new), ("new2", engine, new), ("old2", engine, old)],
                        [(["old1", "old2"], ["new1", "new2"], words or {"u2": SAME, "u5": FASTER})], **kwargs)

    def patches(self, engine: str | None = None) -> list:
        return cookbook.entry_of(self.campaign, engine)[1]["patches"]

    def test_the_series_of_the_real_campaign_gives_a_patch_named_by_its_series(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_code_job("c19", "family-hip-fewer-launches")
        self.add_patch()
        self.assertEqual(self.patches(), [{"name": self.FAMILY, "series": self.FAMILY, "verdicts": {"u2": SAME, "u5": FASTER}, "outcome": "faster"}])

    def test_the_name_is_the_series_and_not_the_variant_or_the_label_of_the_job(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_code_job("c19", "something-else")
        self.add_patch()
        found = self.patches()[0]
        self.assertEqual(found["name"], "family-hip-fewer-launches-c19")
        self.assertEqual(found["name"], found["series"])
        self.assertNotEqual(found["name"], "c19")

    def test_the_outcome_is_the_one_of_the_verdicts(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        for sid, words, outcome in (("p-fast", {"u2": FASTER, "u5": SAME}, "faster"), ("p-slow", {"u2": SLOWER, "u5": SAME}, "slower"),
                                    ("p-mixed", {"u2": FASTER, "u5": SLOWER}, "mixed"), ("p-none", {"u2": SAME, "u5": SAME}, "none")):
            self.add_patch(sid, "c3", None, words)
        self.assertEqual({patch["name"]: patch["outcome"] for patch in self.patches()}, {"p-fast": "faster", "p-slow": "slower", "p-mixed": "mixed", "p-none": "none"})

    def test_a_gain_of_a_build_that_was_not_proved_is_no_recipe(self):
        """The operator test of a scouted commit runs after its series: a kernel that computes something else may be faster, and the test that says so ends the job and leaves the series. What gave
        nothing is worth knowing all the same."""
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        for code_id, fields in (("c3", {"state": "failed"}), ("c4", {"state": "passed", "owed": ["backend-ops"]}), ("c5", {"state": "passed", "owed": []})):
            write_json(os.path.join(paths.lab_root(), "code", code_id, "JOB.json"), {"id": code_id, **fields})
            self.add_patch("p-fast-" + code_id, code_id, None, {"u2": FASTER, "u5": SAME})
            self.add_patch("p-mixed-" + code_id, code_id, None, {"u2": FASTER, "u5": SLOWER})
            self.add_patch("p-none-" + code_id, code_id, None, {"u2": SAME, "u5": SAME})
        self.assertEqual([patch["name"] for patch in self.patches()], ["p-fast-c5", "p-mixed-c5", "p-none-c3", "p-none-c4", "p-none-c5"])

    def test_a_job_whose_record_is_gone_is_a_patch_all_the_same(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch("p-gone", "c77", None)  # no c77 in the lab: the id looks like a code job's
        self.assertEqual([patch["name"] for patch in self.patches()], ["p-gone"])

    def test_pin_bump_and_hand_made_variants_are_not_patches(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch()
        self.add_code_job("c19")
        for sid, variant in (("pin-0.2.31-mtp", "q4-0.2.31"), ("pin33", "q4-0.2.33"), ("bump-mtp", "strata-q4-bump-3c18849d"), ("rdna23-fast", "q4-0.2.31-rdna23x"),
                             ("ds41-s1", "ds41-wn"), ("mtp-layer-1207", "q4-0.2.31-mtp1207")):
            self.add_patch(sid, variant, None)
        self.assertEqual([patch["name"] for patch in self.patches()], [self.FAMILY])

    def test_a_switch_series_and_a_series_of_a_switch_on_a_variant_are_not_patches(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch("c1-swaps24", None, None)  # no variant: a knob confirm
        self.add_patch("fa-cold", "c19", "c19")  # the same variant on both sides: a switch laid on a patch
        self.assertEqual(self.patches(), [])
        self.assertEqual(len(cookbook.entry_of(self.campaign)[1]["values"]), 1)

    def test_the_series_a_phase_makes_are_the_ones_named_in_the_cookbook(self):
        self.assertEqual(cookbook.PHASE_SERIES, (phases.BASELINE_SID, profile.PROFILE_SID, screen.SCREEN_SID))

    def test_the_series_of_the_phases_are_not_patches_even_when_they_judge_a_variant(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        for sid in ("baseline", "profile", "screen"):
            self.add_patch(sid, "c3", None)  # each one judges a code job's build against the pinned engine, as a patch series does
        self.changed_flag()
        self.assertEqual(self.patches(), [])

    def changed_flag(self) -> None:
        """A series of a start option, so that the campaign has something to teach."""
        self.add_series("spec5", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", None)], [(["old1"], ["new1"], {"u2": FASTER})])
        self.runs("spec5", {"new1": {"options": {"spec": 5}}})

    def test_a_series_that_has_not_finished_is_not_read(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch("p-open", "c3", None, finished=False)
        self.assertEqual(self.patches(), [])

    def test_a_patch_series_with_an_undecided_verdict_is_left_out(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch("p-open", "c3", None, {"u2": FASTER, "u5": "not evaluated (arm new2 failed)"})
        self.assertEqual(self.patches(), [])

    def test_a_read_cell_that_was_not_evaluated_does_not_leave_the_patch_out(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch("p-read", "c3", None, {"u2": FASTER, "u5": SAME, "w4.read": "not evaluated (0 of 1 w4 cold read requests left to judge)"})
        notes = []
        found = cookbook.entry_of(self.campaign, note=notes.append)[1]["patches"]
        self.assertEqual(found, [{"name": "p-read", "series": "p-read", "verdicts": {"u2": FASTER, "u5": SAME}, "outcome": "faster"}])
        self.assertEqual(notes, ["p-read: the prompt reading w4.read was not evaluated, and the recipe keeps no verdict of it"])

    def test_only_the_series_of_the_engine_is_taken(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.add_patch("p-vulkan", "c3", None)
        self.add_patch("p-hip", "c4", None, engine="llama-hip")
        self.assertEqual([patch["name"] for patch in self.patches()], ["p-vulkan"])
        self.assertEqual([patch["name"] for patch in self.patches("llama-hip")], ["p-hip"])

    def test_the_patches_come_in_the_order_of_their_series(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        for sid in ("p-b", "p-c", "p-a"):
            self.add_patch(sid, "c3", None)
        self.assertEqual([patch["name"] for patch in self.patches()], ["p-a", "p-b", "p-c"])

    def test_a_campaign_with_patches_and_no_screen_is_learned_from_them(self):
        self.add_baseline()
        self.add_patch("p-a", "c3", None)
        key, found = cookbook.entry_of(self.campaign)
        self.assertEqual((key["engine"], found["values"], [patch["name"] for patch in found["patches"]]), ("llama-vulkan", [], ["p-a"]))

    def test_without_a_screen_two_engines_need_to_be_named(self):
        self.add_patch("p-a", "c3", None)
        self.add_patch("p-b", "c4", None, engine="llama-hip")
        with self.assertRaisesRegex(CookbookError, "--engine"):
            cookbook.entry_of(self.campaign)
        self.assertEqual(cookbook.entry_of(self.campaign, "llama-hip")[0]["engine"], "llama-hip")

    def test_without_a_screen_the_adopted_engine_is_the_engine(self):
        self.add_patch("p-a", "c3", None)
        self.add_patch("p-b", "c4", None, engine="llama-hip")
        key = cookbook.entry_of(self.campaign, adopted={"engine": "llama-hip", "options": {}, "config_patch": None})[0]
        self.assertEqual(key["engine"], "llama-hip")


class PhaseMinutesTest(CookbookBase):
    def minutes(self) -> dict:
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})])
        return cookbook.entry_of(self.campaign)[1]["phase_minutes"]

    def test_the_jobs_are_summed_by_the_phase_their_argv_belongs_to(self):
        slug = "model-q8-0"
        self.add_job("j1", ["series", "run", slug, "baseline"], "2026-12-08T10:00:00+01:00", "2026-12-08T10:30:00+01:00")
        self.add_job("j2", ["series", "resume", slug, "baseline"], "2026-12-08T11:00:00+01:00", "2026-12-08T11:10:30+01:00")
        self.add_job("j3", ["series", "run", slug, "profile"], "2026-12-08T12:00:00+01:00", "2026-12-08T12:05:00+01:00")
        self.add_job("j4", ["series", "run", slug, "screen"], "2026-12-08T13:00:00+01:00", "2026-12-08T14:30:00+01:00")
        self.add_job("j5", ["series", "run", slug, "c1-swaps24"], "2026-12-08T15:00:00+01:00", "2026-12-08T15:20:00+01:00")
        self.add_job("j6", ["numerics-run", slug], "2026-12-08T16:00:00+01:00", "2026-12-08T16:45:00+01:00")
        self.add_job("j7", ["refusals-run", slug], "2026-12-08T17:00:00+01:00", "2026-12-08T17:03:00+01:00")
        self.add_job("j8", ["drafters-vocab-run", slug], "2026-12-08T18:00:00+01:00", "2026-12-08T18:04:30+01:00")
        self.add_job("j9", ["ncnumerics-run", slug], "2026-12-08T19:00:00+01:00", "2026-12-08T19:10:00+01:00")  # the numerics of strata-nemochonk, a check of its own
        self.assertEqual(self.minutes(), {"drafters": 4.5, "quality": 3.0, "baseline": 40.5, "profile": 5.0, "screen": 90.0, "confirm": 20.0, "numerics": 55.0})

    def test_the_phases_come_in_the_order_of_the_campaign(self):
        self.add_job("j1", ["numerics-run", "model-q8-0"], "2026-12-08T16:00:00+01:00", "2026-12-08T16:01:00+01:00")
        self.add_job("j2", ["series", "run", "model-q8-0", "baseline"], "2026-12-08T10:00:00+01:00", "2026-12-08T10:01:00+01:00")
        self.assertEqual(list(self.minutes()), ["baseline", "numerics"])

    def test_a_job_with_no_end_and_a_job_of_no_phase_are_left_out(self):
        slug = "model-q8-0"
        self.add_job("j1", ["series", "run", slug, "baseline"], "2026-12-08T10:00:00+01:00", None)
        self.add_job("j2", ["batch", "run", "b1", "--here"], "2026-12-08T10:00:00+01:00", "2026-12-08T11:00:00+01:00")
        self.add_job("j3", ["series", "run", slug, "screen"], "2026-12-08T13:00:00+01:00", "2026-12-08T13:06:00+01:00")
        self.assertEqual(self.minutes(), {"screen": 6.0})

    def test_a_job_file_that_cannot_be_read_costs_nothing(self):
        self.add_job("j1", ["series", "run", "model-q8-0", "screen"], "2026-12-08T13:00:00+01:00", "2026-12-08T13:06:00+01:00")
        with open(os.path.join(self.dir, "jobs", "j2.json"), "w", encoding="utf-8") as handle:
            handle.write("{")
        self.add_job("j3", ["series", "run", "model-q8-0", "screen"], "yesterday", "2026-12-08T13:06:00+01:00")
        self.assertEqual(self.minutes(), {"screen": 6.0})

    def test_no_job_is_no_minute(self):
        self.assertEqual(self.minutes(), {})


class CommandTest(CookbookBase):
    def setUp(self):
        super().setUp()
        self.git("init", "-q")
        self.git("commit", "-q", "--allow-empty", "-m", "base")

    def git(self, *words) -> str:
        return subprocess.run(["git", "-C", self.repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *words], check=True, capture_output=True, text=True).stdout.strip()

    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code_ = cli.main(["cookbook", *argv])
        return code_, out.getvalue(), err.getvalue()

    def learn(self, *argv: str) -> tuple:
        return self.run_command("learn", "model-q8-0", "--repo", self.repo, *argv)

    def test_the_command_is_registered(self):
        self.assertIn("cookbook", cli.MODULES)
        cli.build_parser()
        self.assertIn("cookbook", cli.COMMANDS)

    def test_learn_writes_the_recipe_and_says_what_it_found_in_each_outcome_class(self):
        self.screened()
        status, out, err = self.learn()
        self.assertEqual((status, err), (0, ""))
        path = os.path.join(self.repo, "overgear", "recipes", "qwen35--llama-vulkan--vram.json")
        self.assertIn(path, out.splitlines()[0])
        lines = {line.split(":")[0]: line for line in out.splitlines() if line.split(":")[0] in ("faster", "slower", "mixed", "none")}
        self.assertEqual(sorted(lines), ["faster", "mixed", "none", "slower"])
        self.assertEqual(lines["faster"], "faster: ub128")
        self.assertEqual(lines["slower"], "slower: queue_off")
        self.assertEqual(lines["mixed"], "mixed: kvq8")
        self.assertEqual(lines["none"], "none: nodes200")
        self.assertEqual(cookbook.read(cookbook.key_of(intake(), "llama-vulkan"), self.repo)[0]["campaign"], "model-q8-0")

    def test_learn_says_what_it_left_out_and_when_the_engine_has_no_stamp(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {}), ("ub512", "ub", {"u2": SAME, "u5": SAME}, {})])
        self.runs("screen", {"ub128": CHANGE_UB128})
        self.built = None
        status, out, _ = self.learn()
        self.assertEqual(status, 0)
        lines = out.splitlines()
        self.assertRegex(next(line for line in lines if line.startswith("campaign ")), r"^campaign model-q8-0, measured 2026-12-10T10:00:00\+01:00, .*; build not known \(its arms do not name one build\); traits not known$")
        self.assertEqual([line for line in lines if line.startswith("note: ")], ["note: ub512 (knob ub) is left out: no series of the screen says what it changed"])

    def test_learn_says_none_for_a_class_without_a_value_and_names_the_patches(self):
        self.add_screen([("ub128", "ub", {"u2": FASTER, "u5": SAME}, {"u2": (100.0, 105.0)})])
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SLOWER})])
        status, out, _ = self.learn()
        self.assertEqual(status, 0)
        self.assertIn("slower: -", out.splitlines())
        self.assertIn("patches slower: family-x-c3", out.splitlines())

    def test_learn_twice_replaces_the_entry_of_the_campaign(self):
        self.screened()
        self.learn()
        head = self.git("rev-parse", "HEAD")
        status, out, _ = self.learn()
        self.assertEqual((status, out.splitlines()[-1], self.git("rev-parse", "HEAD")), (0, "0 of 1 entries are new, in 0 recipes", head))  # the same measurements are no news, and no commit
        self.assertIn("(it has this already)", out)
        key = cookbook.key_of(intake(), "llama-vulkan")
        self.assertEqual(len(cookbook.read(key, self.repo)), 1)

    def another(self, slug: str) -> None:
        """A second campaign on the machine, a copy of this one's dossier under another name."""
        shutil.copytree(self.dir, os.path.join(paths.campaign_root(), slug))
        for name in ("stato.json", "intake.json"):
            path = os.path.join(paths.campaign_root(), slug, name)
            write_json(path, {**read_json(path), "slug": slug})

    def test_learn_commits_the_recipes_that_it_wrote_and_nothing_else_so_that_the_next_adoption_is_not_refused(self):
        """`adopt` refuses a recipe with a change that no commit has, and PROCEDURE.md named the `cookbook learn` of another campaign as its usual cause: a night that left one would have stopped the next unattended installation at its last step."""
        self.screened()
        for name, staged in (("mine.txt", False), ("staged.txt", True)):
            with open(os.path.join(self.repo, name), "w", encoding="utf-8") as handle:
                handle.write("the user's work\n")
            if staged:
                self.git("add", name)
        status, out, err = self.learn()
        self.assertEqual((status, err), (0, ""))
        relative = "overgear/recipes/qwen35--llama-vulkan--vram.json"
        self.assertEqual(self.git("show", "--name-only", "--format=%an <%ae>%n%s", "HEAD").splitlines(), ["overgear <overgear@localhost>", "docs(overgear): what model-q8-0 taught the recipes", "", relative])
        self.assertEqual(out.splitlines()[-1], "committed: %s (local, not pushed)" % self.git("rev-parse", "HEAD"))
        self.assertEqual(sorted(self.git("status", "--porcelain").splitlines()), ["?? mine.txt", "A  staged.txt"])
        adopt._require_clean(self.repo, relative, "recipe")

    def test_learn_refuses_a_recipe_that_somebody_changed_and_a_commit_that_fails_leaves_it_as_it_was(self):
        self.screened()
        self.learn()
        path = os.path.join(self.repo, "overgear", "recipes", "qwen35--llama-vulkan--vram.json")
        before = slurp(path)
        self.add_screen([("ub128", "ub", {"u2": SLOWER, "u5": SAME}, {"u2": (100.0, 95.0)})])
        with mock.patch.object(adopt, "_commit", side_effect=adopt.AdoptError("git commit failed")):
            self.assertEqual(self.learn()[0], 1)
        self.assertEqual((slurp(path), self.git("status", "--porcelain")), (before, ""))
        with open(path, "a", encoding="utf-8") as handle:
            handle.write("\n")
        status, out, err = self.learn()
        self.assertEqual((status, out), (1, ""))
        self.assertIn("has uncommitted changes", err)
        self.assertEqual(slurp(path), before + "\n")

    def test_learn_all_reads_every_campaign_and_a_dry_run_writes_nothing(self):
        self.screened()
        self.another("model-second")
        os.makedirs(os.path.join(paths.campaign_root(), "lab", "code"), exist_ok=True)  # a folder that is no campaign
        self.another("model-bare")
        shutil.rmtree(os.path.join(paths.campaign_root(), "model-bare", "screen"))  # a baseline alone teaches nothing, and is no error
        self.another("model-broken")
        os.unlink(os.path.join(paths.campaign_root(), "model-broken", "intake.json"))
        head = self.git("rev-parse", "HEAD")
        status, out, err = self.run_command("learn", "--all", "--dry-run", "--repo", self.repo)
        self.assertEqual((status, err, out.splitlines()[-1]), (0, "", "2 of 2 entries are new, in 1 recipes; nothing is written (--dry-run)"))
        self.assertEqual((os.path.exists(os.path.join(self.repo, "overgear")), self.git("rev-parse", "HEAD")), (False, head))
        self.assertTrue(any(line.startswith("note: model-broken: llama-vulkan: ") and "intake.json is missing" in line for line in out.splitlines()), out)
        status, out, _ = self.run_command("learn", "--all", "--repo", self.repo)
        self.assertEqual((status, [entry_["campaign"] for entry_ in cookbook.read(cookbook.key_of(intake(), "llama-vulkan"), self.repo)]), (0, ["model-q8-0", "model-second"]))
        self.assertEqual(self.git("log", "-1", "--format=%s"), "docs(overgear): what 2 campaigns taught the recipes")
        minutes = lambda: cookbook.entry_of(self.campaign, repo=self.repo)[1]["phase_minutes"]  # noqa: E731
        before = minutes()
        self.add_job("j1", ["series", "run", "model-q8-0", "screen"], "2026-12-10T10:00:00+01:00", "2026-12-10T11:00:00+01:00")  # the minutes on the card are no news
        self.assertNotEqual(minutes(), before)
        self.assertEqual(self.run_command("learn", "--all", "--repo", self.repo)[1].splitlines()[-1], "0 of 2 entries are new, in 0 recipes")

    def test_learn_takes_a_campaign_or_all_and_is_no_command_of_the_executor(self):
        self.screened()
        for words in ((), ("model-q8-0", "--all"), ("--all", "--engine", "llama-hip")):
            with self.subTest(words=words):
                status, _, err = self.run_command("learn", *words, "--repo", self.repo)
                self.assertEqual((status, "name one campaign" in err), (1, True), err)
        with mock.patch.dict(os.environ, {ENV_EXECUTOR: "1"}):
            status, _, err = self.learn()
            self.assertEqual((status, "cookbook learn is a call of Claude's" in err), (1, True), err)
            self.assertEqual(self.learn("--dry-run")[0], 0)

    def test_what_was_known_of_a_model_that_is_gone_and_of_a_build_that_was_made_again_stays_in_its_entry(self):
        self.screened()
        self.register()
        self.write_drafters(False, None)
        self.learn()
        first = cookbook.read(cookbook.key_of(intake(), "llama-vulkan"), self.repo)[0]
        dense = {"moe": False, "drafter": "none", "swa": False}
        self.assertEqual((first["traits"], first["build"]), (dense, BUILD))
        Registry(self.data_dir).remove("model-q8-0-abc")
        self.built = None
        self.assertEqual(self.learn()[1].splitlines()[-1], "0 of 1 entries are new, in 0 recipes")
        self.add_series("later", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", None)], [(["old1"], ["new1"], {"u2": SLOWER})], started="2026-12-11T10:00:00+01:00")
        path = os.path.join(self.dir, "series", "later", "SERIES.json")
        found = read_json(path)
        found["arms"][1]["options"] = {"spec": 5}
        write_json(path, found)
        self.learn()
        now = cookbook.read(cookbook.key_of(intake(), "llama-vulkan"), self.repo)[0]
        self.assertEqual((len(now["cures"]), now["traits"], now["build"]), (1, dense, None))  # it was measured on since: the build of the older arms is not that of the newer

    def test_the_build_that_was_known_stays_only_for_the_same_series_and_never_when_two_arms_say_two_builds(self):
        """`measured` is the time of the newest arm alone: a series of before the screen, added since, left it as it was, and the build of the screen was written over the one of a loss that was measured on another engine."""
        recorded = {"family": "llama", "pin": "1579b02545274244eb159d204218d8dfab37baf0", "patches": "d" * 64}

        def stamped(sid: str, digest: str | None) -> None:
            for name in os.listdir(os.path.join(self.dir, "series", sid, "arms")):
                path = os.path.join(self.dir, "series", sid, "arms", name, "arm.json")
                write_json(path, {**read_json(path), "build_stamp": digest and {"pin": recorded["pin"], "patches": digest * 64}})

        def learned() -> tuple:
            self.assertEqual(self.learn()[0], 0)
            [found] = cookbook.read(cookbook.key_of(intake(), "llama-vulkan"), self.repo)
            return found["build"], len(found["cures"])

        self.screened()
        self.built = None
        stamped("screen", "d")
        self.assertEqual(learned(), (recorded, 0))
        stamped("screen", None)  # the same series, and nothing says any more what they ran on
        self.assertEqual(learned(), (recorded, 0))
        self.add_series("earlier", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", None)], [(["old1"], ["new1"], {"u2": SLOWER})], started=EARLY)
        self.runs("earlier", {"new1": {"options": {"spec": 5}}})
        for screen_says, earlier_says in (("d", "4"), (None, None)):  # two builds; nothing is known of the series that the entry did not stand on
            with self.subTest(screen=screen_says, earlier=earlier_says):
                stamped("screen", screen_says)
                stamped("earlier", earlier_says)
                self.assertEqual(learned(), (None, 1))

    def test_whoever_learns_says_what_an_entry_loses_and_the_night_writes_it_in_its_journal(self):
        """An arm is off the card when somebody reads its memory again, a series was put away: the entry has less than before, and the night committed that in silence."""
        self.screened()
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SLOWER})])
        self.learn()
        shutil.rmtree(os.path.join(self.dir, "series", "family-x-c3"))
        path = os.path.join(self.dir, "screen", "SCREEN.json")
        report = read_json(path)
        write_json(path, {**report, "arms": [arm for arm in report["arms"] if arm["name"] != "queue_off"]})
        lost = "the entry of model-q8-0 in qwen35--llama-vulkan--vram loses 2: value queue_off, patch family-x-c3"
        self.assertIn("note: " + lost, self.learn("--dry-run")[1].splitlines())
        with mock.patch.object(trees, "REPO_ROOT", self.repo):
            hands = night.Hands(lambda line: None)
            wrote, *said = hands.learn()
            self.assertEqual(hands.learn(), [])
        self.assertEqual((wrote, said), ("model-q8-0 in 1 recipes, commit %s" % self.git("rev-parse", "HEAD"), [lost]))

    def test_a_recipe_that_cannot_be_read_stops_the_learning_of_every_campaign(self):
        """It is no campaign that has nothing to teach: what the recipe knows of it would be written over."""
        self.screened()
        path = os.path.join(self.repo, "overgear", "recipes", "qwen35--llama-vulkan--vram.json")
        os.makedirs(os.path.dirname(path))
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("not json")
        status, out, err = self.run_command("learn", "--all", "--repo", self.repo)
        self.assertEqual((status, out, slurp(path)), (1, "", "not json"))
        self.assertIn("is not a recipe", err)

    def test_learn_for_an_engine_that_was_not_screened(self):
        self.screened()
        status, out, err = self.learn("--engine", "llama-hip")
        self.assertEqual((status, out), (1, ""))
        self.assertIn("llama-hip", err)

    def test_learn_with_nothing_to_learn_says_so_in_one_line(self):
        self.add_baseline()
        status, out, err = self.learn()
        self.assertEqual((status, out), (1, ""))
        self.assertTrue(err.startswith("overgear: ") and err.count("\n") == 1, err)
        self.assertFalse(os.path.exists(os.path.join(self.repo, "overgear")))

    def test_learn_of_a_campaign_that_does_not_exist(self):
        status, _, err = self.run_command("learn", "nothing-here", "--repo", self.repo)
        self.assertEqual(status, 1)
        self.assertIn("nothing-here", err)

    def test_list_has_a_line_for_each_recipe(self):
        self.assertEqual(self.run_command("list", "--repo", self.repo), (0, "", ""))
        self.screened()
        self.learn()
        cookbook.put({"arch": "gemma4", "engine": "llama-hip", "memory": "ram"}, entry("other", values=[entry()["values"][0]] * 3), self.repo)
        cookbook.put({"arch": "gemma4", "engine": "llama-hip", "memory": "ram"}, entry("third", values=[], values_measured=None), self.repo)
        status, out, _ = self.run_command("list", "--repo", self.repo)
        self.assertEqual(status, 0)
        lines = out.splitlines()
        self.assertEqual(len(lines), 2)
        self.assertRegex(lines[0], r"^gemma4--llama-hip--ram\s+campaigns 2\s+values 3\s+patches 2$")
        self.assertRegex(lines[1], r"^qwen35--llama-vulkan--vram\s+campaigns 1\s+values 4\s+patches 0$")

    def test_show_by_the_file_stem_prints_the_entries_and_their_values(self):
        self.screened()
        self.learn()
        status, out, err = self.run_command("show", "qwen35--llama-vulkan--vram", "--repo", self.repo)
        self.assertEqual((status, err), (0, ""))
        for text in ("qwen35--llama-vulkan--vram", "model-q8-0", "2026-12-10", "Model 4B", "Q8_0", "4096", "ub128", "nodes200", "queue_off", "kvq8", "faster", "slower", "mixed",
                     "+5.0 %", "-20.0 %", "no difference measured"):
            self.assertIn(text, out)
        self.assertNotIn("spec2", out)
        self.assertRegex(out, r"base drafter None, spec None, kv_type q4_0, env \{\"GGML_VK_ALLOW_GRAPHICS_QUEUE\": \"1\"\}, flags --jinja --offline")
        self.assertIn("base gap u2 0.50 %, u5 0.50 %", out)
        self.assertIn("; experts in RAM: 0 % of the layers", out)
        self.assertIn("screen measured 2026-12-10T10:00:00+01:00, research nights measured never", out)

    def test_show_by_the_slug_prints_the_entries_of_that_campaign_in_every_recipe(self):
        self.screened()
        self.learn()
        cookbook.put({"arch": "gemma4", "engine": "llama-hip", "memory": "ram"}, entry("other"), self.repo)
        cookbook.put({"arch": "gemma4", "engine": "llama-hip", "memory": "ram"}, entry("model-q8-0"), self.repo)
        status, out, _ = self.run_command("show", "model-q8-0", "--repo", self.repo)
        self.assertEqual(status, 0)
        self.assertIn("qwen35--llama-vulkan--vram", out)
        self.assertIn("gemma4--llama-hip--ram", out)
        self.assertNotIn("other", out)

    def test_show_of_what_is_not_there(self):
        status, out, err = self.run_command("show", "nothing-here", "--repo", self.repo)
        self.assertEqual((status, out), (1, ""))
        self.assertIn("nothing-here", err)

    def test_a_path_of_named_for_another_key_is_refused(self):
        cookbook.put(KEY, entry(), self.repo)
        folder = os.path.join(self.repo, "overgear", "recipes")
        os.rename(os.path.join(folder, "qwen35--llama-vulkan--vram.json"), os.path.join(folder, "qwen35--llama-hip--vram.json"))
        status, _, err = self.run_command("list", "--repo", self.repo)
        self.assertEqual(status, 1)
        self.assertIn("qwen35--llama-hip--vram.json", err)


CURE = {"cure": "--elastic 1 --kv-init 32768", "key": "arm --elastic --kv-init", "change": {"extra_args": ["--elastic", "1", "--kv-init", "32768"]}, "class": {"exact": "rounding", "numerics": "kl"},
        "findings": ["idle-vram"], "with": [], "series": "improve-r1-best", "verdicts": {"u2": FASTER, "u5": SAME}, "change_pct": {"u2": 5.0, "u5": 0.4}, "outcome": "faster"}
NO_CLASS = {"exact": None, "numerics": None}


def change(ladder: dict | None = None, **what) -> dict:
    """The `change` of a plan entry of IMPROVE.json, as `improve` makes it: every key, whatever the cure changes, and, for a cure with a `ladder`, at the first value of it."""
    return {"options": {}, "extra_args": [], "env": {}, **what, "ladder": ladder, "patches": [], "variant": None, "says": None}


def tries(*values) -> list:
    """The explorations of a plan entry, one for each value of its ladder (None: it has none), each better."""
    return [{"name": "improve-r1-e%d" % number, "value": value, "says": "better", "cells": {}, "failed": None, "why": None} for number, value in enumerate(values, 1)]


def planned(name: str, **more) -> dict:
    """A plan entry of IMPROVE.json whose cure a series judged: an `arm` whose words are those of its id, which its one exploration found better."""
    words = name.split()[1:]
    return {"id": name, "kind": "arm", "key": "arm " + words[0], "findings": ["f-" + words[0].strip("-")], "cure": {}, "state": "tried", "did": None, "change": change(extra_args=words), "tries": tries(None),
            "best": 0, **more}


class CureKeyTest(unittest.TestCase):
    def test_a_key_names_what_the_cure_does_and_no_value(self):
        for cure, key in (({"kind": "arm", "extra_args": ["--elastic", "1", "--kv-init", "-1", "-x"]}, "arm --elastic --kv-init -x"), ({"kind": "make", "file": "{draft_vocab}"}, "make draft_vocab"),
                          ({"kind": "port", "patch": "scripts/a-patches/0002-x.patch"}, "port 0002-x.patch"), ({"kind": "simulate", "what": "the rule"}, "simulate the rule"), ({"kind": "patch", "finding": "isa"}, "patch isa")):
            self.assertEqual(cookbook.cure_key(cure), key)


class CuresTest(CookbookBase):
    """What the loop of `improve` judged: each cure with the finding that asked for it, what it gave and the series that says so."""

    def improved(self, *rounds: list, engine: str = "llama-vulkan", unproved: tuple = (), plan: dict | None = None, variant: str | None = None) -> None:
        """An IMPROVE.json whose rounds have these series: each `(sid, [cure ids], {workload: word})`; the series of `unproved` are those whose arm's numerics did not pass. `plan` updates the plan entries
        (`planned`) of the cures that it names; `variant` is the engine variant that the bases run."""
        found = []
        for judged in rounds:
            ids = list(dict.fromkeys(each for _, cures, _ in judged for each in cures))
            found.append({"base": {"arm": {"variant": variant}},
                          "plan": [planned(each, **(plan or {}).get(each, {})) for each in ids] + [planned("arm --never 1", change=None, tries=[], best=None)],
                          "series": [{"sid": sid, "cures": cures, "arm": {}, "verdicts": words, "change_pct": {workload: 5.0 if word == FASTER else 0.1 for workload, word in words.items()}, "outcome": None,
                                      "proof": {"says": "not passed", "name": sid, "directory": "/d", "file": None, "sentence": "x"} if sid in unproved else None}
                                     for sid, cures, words in judged]})
            for sid, cures, words in judged:
                self.add_series(sid, [("base1", engine, variant), ("new1", engine, variant)], [(["base1"], ["new1"], words)])
        write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": engine, "rounds": found})

    def test_a_cure_is_kept_with_its_finding_its_change_and_the_last_series_that_judged_it(self):
        self.improved([("improve-r1-bundle", ["arm --a 1", "arm --b 2"], {"u2": SAME, "u5": SAME}), ("improve-r1-best", ["arm --a 1"], {"u2": FASTER, "u5": SAME})])
        key, found = cookbook.entry_of(self.campaign)
        self.assertEqual(key["engine"], "llama-vulkan")
        self.assertEqual(found["cures"], [{"cure": "--a 1", "key": "arm --a", "change": {"extra_args": ["--a", "1"]}, "class": NO_CLASS, "findings": ["f-a"], "with": [], "series": "improve-r1-best",
                                           "verdicts": {"u2": FASTER, "u5": SAME}, "change_pct": {"u2": 5.0, "u5": 0.1}, "outcome": "faster"},
                                          {"cure": "--b 2", "key": "arm --b", "change": {"extra_args": ["--b", "2"]}, "class": NO_CLASS, "findings": ["f-b"], "with": ["arm --a"], "series": "improve-r1-bundle",
                                           "verdicts": {"u2": SAME, "u5": SAME}, "change_pct": {"u2": 0.1, "u5": 0.1}, "outcome": "none"}])
        self.assertEqual((found["values"], found["patches"], found["cures_measured"], found["measured"]), ([], [], found["measured"], found["cures_measured"]))

    def test_a_cure_of_improve_keeps_its_change_at_the_value_that_won(self):
        ubatch, draft, chunk = "arm ubatch=1024/2048", "arm --mtp-depth 5 --mtp-min-p 0.3/0.5/0.7", "arm chunk=2048/4096"
        self.improved([("improve-r1-bundle", [ubatch, draft, chunk], {"u2": FASTER})], plan={
            ubatch: {"key": "arm ubatch", "cure": {"exact": "rounding", "numerics": "kl"}, "change": change({"option": "ubatch", "values": [1024, 2048]}, options={"ubatch": 1024}), "tries": tries(1024, 2048), "best": 1},
            draft: {"key": "arm --mtp-depth --mtp-min-p", "change": change({"flag": "--mtp-min-p", "values": ["0.3", "0.5", "0.7"]}, extra_args=["--mtp-depth", "5", "--mtp-min-p", "0.3"]), "tries": tries("0.3", "0.5"),
                    "best": 1},
            chunk: {"key": "arm chunk", "change": change({"option": "chunk", "values": [2048, 4096]}, options={"chunk": 2048}, env={"CHUNKS": "1"}), "tries": tries(2048, 4096), "best": 0}})
        self.assertEqual({cure["key"]: (cure["change"], cure["class"]) for cure in cookbook.entry_of(self.campaign)[1]["cures"]}, {
            "arm ubatch": ({"options": {"ubatch": 2048}}, {"exact": "rounding", "numerics": "kl"}),
            "arm --mtp-depth --mtp-min-p": ({"extra_args": ["--mtp-depth", "5", "--mtp-min-p", "0.5"]}, NO_CLASS),
            "arm chunk": ({"options": {"chunk": 2048}, "env": {"CHUNKS": "1"}}, NO_CLASS)})

    def test_a_change_that_is_of_this_model_alone_is_null(self):
        """Another model cannot be given a file of this machine, an option that was sized for this model, or what is no change of the start: a file that was made, rules that were simulated, a patch."""
        for what, fields in {
                "a file": {"change": change(extra_args=["--draft-vocab", "/a/list.txt"])}, "a file after an equals sign": {"change": change(extra_args=["--draft-vocab=/a/list.txt"])},
                "a file in a variable": {"change": change(env={"TABLE": "/a/table.bin"})},
                **{flag: {"change": change(extra_args=["--threads", "8", flag, "8192"])} for flag in ("-c", "--ctx-size", "-ctk", "--cache-type-v")},
                **{option: {"change": change(options={"ubatch": 1024, option: 20})} for option in ("max_context", "gpu_layers", "cpu_moe_layers", "moe_cache_mib", "draft_vocab", "short_ubatch")},
                **{key.split()[0]: {"kind": key.split()[0], "key": key} for key in ("make draft_vocab", "port 0002-x.patch", "simulate the rule")}}.items():
            with self.subTest(what):
                self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})], plan={"arm --a 1": fields})
                [cure] = cookbook.entry_of(self.campaign)[1]["cures"]
                self.assertIsNone(cure["change"])

    def test_a_loss_on_a_base_that_runs_an_engine_variant_has_no_change(self):
        """The build of the entry is the launcher's, and nothing was slower on it: no model is told to leave the value out (`overgear.cookbook_advice.lost`). What was faster on a variant is a try for another model, as it was."""
        for word, variant, kept in ((SLOWER, None, True), (SLOWER, "v-port", False), (FASTER, "v-port", True)):
            with self.subTest(word=word, variant=variant):
                self.improved([("improve-r2-best", ["arm --a 1"], {"u2": word})], variant=variant)
                found = cookbook.entry_of(self.campaign)[1]
                self.assertEqual((found["build"], [(cure["outcome"], cure["change"]) for cure in found["cures"]]), (BUILD, [(word, {"extra_args": ["--a", "1"]} if kept else None)]))

    def test_an_entry_of_cures_alone_has_its_build(self):
        """A campaign that only ran `improve` measured an engine too, the one of the arms of its cures' series: every one of them started after the stamp, or the engine is not known."""
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})])
        self.assertEqual(cookbook.entry_of(self.campaign)[1]["build"], BUILD)
        for arm in ({"name": "base1", "started": EARLY}, {"name": "base1"}):
            with self.subTest(arm=arm):
                write_json(os.path.join(self.dir, "series", "improve-r1-best", "arms", "base1", "arm.json"), arm)
                self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])
        self.screened()  # its arms are newer than the stamp, and the build of an entry is that of all of it
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_a_cure_whose_arms_ran_a_variant_of_the_engine_has_its_build_too(self):
        """A loop that stands on a port runs a variant, which was built on the pin of the stamp: the entry names that build, as it does for the patches of a research night."""
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})], variant="c1-t1")
        found = cookbook.entry_of(self.campaign)[1]
        self.assertEqual((found["build"], [(cure["cure"], cure["outcome"]) for cure in found["cures"]]), (BUILD, [("--a 1", "faster")]))
        write_json(os.path.join(self.dir, "series", "improve-r1-best", "arms", "base1", "arm.json"), {"name": "base1", "engine": "llama-vulkan", "variant": "c1-t1", "started": EARLY})
        self.assertIsNone(cookbook.entry_of(self.campaign)[1]["build"])

    def test_a_later_round_is_the_newer_word_about_a_cure(self):
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": SAME})], [("improve-r2-best", ["arm --a 2"], {"u2": FASTER})])
        self.assertEqual([(cure["cure"], cure["series"]) for cure in cookbook.entry_of(self.campaign)[1]["cures"]], [("--a 2", "improve-r2-best")])

    def test_a_value_that_was_no_faster_leaves_the_word_to_another_one_that_was(self):
        """A round goes on with a ladder, or tries what an earlier one left of it, when the base has what won. With no gain of its own such a value says nothing against the one that won, which is what the next model is given. The value
        that won judged again is another matter: the newest series has the word."""
        won, again = ("2", {"u2": FASTER}), ("2", {"u2": SLOWER})
        for judged, kept in (([won, ("3", {"u2": SAME})], ("--a 2", 1, "faster")), ([won, ("3", {"u2": SLOWER})], ("--a 2", 1, "faster")), ([won, ("3", {"u2": FASTER, "u5": SLOWER})], ("--a 2", 1, "faster")),
                             ([won, ("3", {"u2": SAME}), ("4", {"u2": SAME})], ("--a 2", 1, "faster")), ([won, ("3", {"u2": FASTER}), ("4", {"u2": SAME})], ("--a 3", 2, "faster")), ([won, ("3", {"u2": FASTER})], ("--a 3", 2, "faster")),
                             ([won, again], ("--a 2", 2, "slower")), ([won, again, ("3", {"u2": SAME})], ("--a 3", 3, "none")), ([("2", {"u2": SAME}), ("3", {"u2": SLOWER})], ("--a 3", 2, "slower"))):
            with self.subTest(judged):
                self.improved(*([("improve-r%d-best" % number, ["arm --a " + value], words)] for number, (value, words) in enumerate(judged, 1)))
                [cure] = cookbook.entry_of(self.campaign)[1]["cures"]
                self.assertEqual((cure["cure"], cure["series"], cure["outcome"]), (kept[0], "improve-r%d-best" % kept[1], kept[2]))
        self.improved([("improve-r1-best", ["arm --a 2"], won[1])], [("improve-r2-best", ["arm --a 2"], again[1])], variant="c1-t1")  # no other model is given what lost on a variant, and it is the word all the same
        self.assertEqual([(cure["series"], cure["outcome"], cure["change"]) for cure in cookbook.entry_of(self.campaign)[1]["cures"]], [("improve-r2-best", "slower", None)])

    def test_a_later_round_has_the_newer_word_whatever_the_times_of_its_arms(self):
        self.improved([("improve-r1-best", ["arm --a 2"], {"u2": FASTER})], [("improve-r2-best", ["arm --a 3"], {"u2": FASTER})])
        self.add_series("improve-r2-best", [("base1", "llama-vulkan", None), ("new1", "llama-vulkan", None)], [(["base1"], ["new1"], {"u2": FASTER})], started=EARLY)
        self.assertEqual([cure["cure"] for cure in cookbook.entry_of(self.campaign)[1]["cures"]], ["--a 3"])

    def test_a_series_whose_numerics_did_not_pass_teaches_nothing_and_one_that_was_not_proved_does(self):
        self.improved([("improve-r1-bundle", ["arm --a 1", "arm --b 2"], {"u2": FASTER, "u5": SAME}), ("improve-r1-best", ["arm --a 1"], {"u2": FASTER, "u5": SAME})], unproved=("improve-r1-bundle",))
        found = cookbook.entry_of(self.campaign)[1]["cures"]
        self.assertEqual([(cure["cure"], cure["series"], cure["with"]) for cure in found], [("--a 1", "improve-r1-best", [])])  # nothing of `--b 2`: its only series broke the numbers
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})], unproved=("improve-r1-best",))
        with self.assertRaisesRegex(cookbook.CookbookError, "a baseline alone is not enough"):
            cookbook.entry_of(self.campaign)

    def test_a_series_that_decided_nothing_teaches_nothing(self):
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": "not evaluated (arm disturbed)"})])
        with self.assertRaisesRegex(cookbook.CookbookError, "a baseline alone is not enough"):
            cookbook.entry_of(self.campaign)

    def test_a_read_that_was_not_evaluated_is_left_out_and_said(self):
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})])
        path = os.path.join(self.dir, "improve", "IMPROVE.json")
        doc = read_json(path)
        doc["rounds"][0]["series"][0]["verdicts"]["w4.read"] = "not evaluated (paused)"
        write_json(path, doc)
        said = []
        self.assertEqual(cookbook.entry_of(self.campaign, note=said.append)[1]["cures"][0]["verdicts"], {"u2": FASTER})
        self.assertTrue(any("w4.read" in text for text in said), said)

    def test_the_series_of_the_loop_are_no_patches_and_a_screen_keeps_its_own_time(self):
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})])
        self.screened()
        found = cookbook.entry_of(self.campaign)[1]
        self.assertTrue(found["values"])
        self.assertEqual((len(found["cures"]), found["patches"]), (1, []))
        self.assertIsNotNone(found["values_measured"])

    def test_the_cures_of_another_engine_are_not_this_recipes(self):
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})], engine="llama-hip")
        self.screened()
        self.assertEqual(cookbook.entry_of(self.campaign, engine="llama-vulkan")[1]["cures"], [])

    def test_an_entry_with_a_bad_cure_is_refused_and_one_with_a_cure_alone_is_kept(self):
        moment = "2026-12-19T20:00:00+01:00"
        alone = entry(values=[], patches=[], values_measured=None, patches_measured=None, cures=[CURE], cures_measured=moment, measured=moment, base=None, base_gap_pct={})
        cookbook.put(KEY, alone, self.repo)
        self.assertEqual(cookbook.read(KEY, self.repo)[0]["cures"], [CURE])
        unnamed = {**alone, "cures": [{**CURE, "change": None, "class": NO_CLASS}]}
        cookbook.put(KEY, unnamed, self.repo)
        self.assertEqual(cookbook.read(KEY, self.repo), [unnamed])
        for broken in ({"outcome": "great"}, {"verdicts": {}}, {"series": ""}, {"key": ""}, {"findings": [""]}, {"findings": "x"}, {"with": "x"}, {"change_pct": {"u2": "five"}}, {"extra": 1},
                       {"change": {}}, {"change": "--elastic 1"}, {"change": {"options": {}}}, {"change": {"patches": ["0001-x.patch"]}}, {"change": {"options": ["ubatch"]}}, {"change": {"extra_args": "--elastic 1"}},
                       {"change": {"extra_args": ["--elastic", 1]}}, {"change": {"env": {"A": 1}}}, {"class": None}, {"class": {"exact": "rounding"}}, {"class": {"exact": "great", "numerics": None}},
                       {"class": {"exact": None, "numerics": 1}}):
            with self.subTest(broken=broken), self.assertRaises(cookbook.CookbookError):
                cookbook.put(KEY, {**alone, "cures": [{**CURE, **broken}]}, self.repo)
        for broken in ({"cures_measured": None}, {"cures": []}, {"cures": {}}):
            with self.subTest(broken=broken), self.assertRaises(cookbook.CookbookError):
                cookbook.put(KEY, {**alone, **broken}, self.repo)

    def test_show_prints_the_cures(self):
        self.improved([("improve-r1-best", ["arm --a 1"], {"u2": FASTER})])
        key, found = cookbook.entry_of(self.campaign)
        text = "\n".join(cookbook._show_entry(found))
        for words in ("cures:", "--a 1", "f-a", "improve-r1-best", "faster"):
            self.assertIn(words, text)
        told = [line.split() for line in cookbook._show_entry(entry(cures=[{**CURE, "cure": "one"}, {**CURE, "cure": "two", "change": None, "class": NO_CLASS}], cures_measured=entry()["measured"]))
                if line.split() and line.split()[0] in ("cure", "one", "two")]
        self.assertEqual([line[:3] for line in told], [["cure", "change", "class"], ["one", "--elastic", "1"], ["two", "-", "-"]])  # what another model is given, and that it is given nothing
        self.assertIn("rounding", told[1])


STRATA = "strata-nemochonk"
VERDICTS = {"u2": FASTER, "u5": SAME, "w4": FASTER}
FIGURES = {"u2": (100.0, 110.0), "u5": (110.0, 110.0), "w4": (70.0, 100.0)}


def nested(engine: str, args: list) -> dict:
    """The `config_patch` that gives `engine` these `extra_args`."""
    node: dict = {"extra_args": list(args)}
    for part in reversed(arms.config_path(engine)):
        node = {part: node}
    return node


class ChangedBase(CookbookBase):
    """A campaign of the engine that has no screen: series that the user made by hand, an engine variant or start options on each side, and explorations."""

    def setUp(self):
        super().setUp()
        self.write_intake(configs={STRATA: {"max_context": 4096}})

    def variant(self, name: str, patches: list) -> None:
        """The record of a hand-made variant of the lab: the patches its tree was made with, `[(file, sha256)]`."""
        write_json(os.path.join(paths.lab_root(), "variants", name, "variant", "VARIANT.json"), {"id": name, "family": STRATA, "tree": {"family": STRATA, "pin": "p" * 40, "patches": [
            {"name": file, "sha256": digest * 64} for file, digest in patches]}})

    def changed(self, sid: str, old: dict, new: dict, words: dict | None = None, figures: dict | None = None, started: str = LATE, engine: str = STRATA) -> None:
        """A series of two arms on each side: `old` and `new` are what the sides differ in, `{"variant", "args", "options", "env", "argv"}` (`args` the words of the engine's own section, `argv` the arm's `extra_argv`)."""
        arms = []
        for side, state in (("o", old), ("n", new)):
            for number in (1, 2):
                arms.append(("%s%d" % (side, number), engine, state.get("variant"), state))
        order = [arms[0], arms[2], arms[3], arms[1]]
        self.add_series(sid, [item[:3] for item in order], [(["o1", "o2"], ["n1", "n2"], words or VERDICTS)], started=started,
                        cells=[{workload: {"old": {"o1": {"median": old_median}, "o2": {"median": old_median}}, "new": {"n1": {"median": new_median}, "n2": {"median": new_median}}}
                                for workload, (old_median, new_median) in (figures or FIGURES).items()}])
        path = os.path.join(self.dir, "series", sid, "SERIES.json")
        found = read_json(path)
        for arm in found["arms"]:
            state = old if arm["name"].startswith("o") else new
            arm.update(options={"max_context": 4096, **state.get("options", {})}, env=state.get("env", {}), extra_argv=state.get("argv", []))
            arm["config_patch"] = nested(engine, state["args"]) if state.get("args") else None
        write_json(path, found)

    def cures(self, **kwargs) -> list:
        return cookbook.entry_of(self.campaign, STRATA, **kwargs)[1]["cures"]


class SeriesCuresTest(ChangedBase):
    """A series outside `improve` whose two sides differ in the engine variant's patches or in the `extra_args` of the engine teaches a cure, as the loop's series do: the Nano campaign's `avx512p`
    and `decode1` were such series, and `cookbook learn` gave `cures: []` for it."""

    def test_a_flag_that_the_new_side_gives_the_engine_is_a_cure_with_the_words_of_the_flag_and_the_series_that_says_so(self):
        self.changed("p8", {}, {"args": ["--promote", "8"]})
        self.assertEqual(self.cures(), [{"cure": "--promote 8", "key": "arm --promote", "change": {"extra_args": ["--promote", "8"]}, "class": NO_CLASS, "findings": [], "with": [], "series": "p8",
                                         "verdicts": VERDICTS, "change_pct": {"u2": 10.0, "u5": 0.0, "w4": 42.86}, "outcome": "faster"}])

    def test_a_cure_of_a_series_made_by_hand_has_its_flags_and_no_class(self):
        """The flags of its part, as the new side gives them; none for a part that is no `arm` (a patch, the file of a `make`, what a `simulate` ends in) and for one that names a file of this machine."""
        self.variant("v-old", [])
        self.variant("v-new", [("0002-avx512.patch", "b")])
        self.changed("d", {"variant": "v-old", "args": ["--promote", "8"]}, {"variant": "v-new", "args": [
            "--expert-heat", "128", "--elastic", "1", "--kv-init", "32768", "--promote", "16", "--draft-vocab", "/v/tekken.txt", "--table", "/v/table.bin", "--no-warmup"]})
        found = {cure["key"]: cure for cure in self.cures()}
        self.assertEqual({key: cure["change"] for key, cure in found.items()}, {
            "port 0002-avx512.patch": None, "make draft_vocab": None, "simulate the rule that decides which experts the card holds": None, "arm --table": None,
            "arm --elastic --kv-init": {"extra_args": ["--elastic", "1", "--kv-init", "32768"]}, "arm --promote": {"extra_args": ["--promote", "16"]}, "arm --no-warmup": {"extra_args": ["--no-warmup"]}})
        self.assertEqual({key: cure["class"] for key, cure in found.items()}, dict.fromkeys(found, NO_CLASS))

    def test_the_newest_series_of_a_value_has_the_word_also_for_a_cure_that_no_other_model_can_be_given(self):
        """The loop called the value faster, and a later series made by hand judged the same value alone and called it slower. What a rule or a file of a `make` sets is no change that a recipe keeps, and it is the same value all the same."""
        for key, kind, words in (("simulate the rule that decides which experts the card holds", "simulate", ["--expert-heat", "128"]), ("make draft_vocab", "make", ["--draft-vocab", "/v/tekken.txt"]),
                                 ("arm --promote", "arm", ["--promote", "8"])):
            with self.subTest(key=key):
                write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": STRATA, "rounds": [{
                    "base": {"arm": {"variant": None}}, "plan": [planned(key, key=key, kind=kind, change=change(extra_args=words))],
                    "series": [{"sid": "improve-r1-best", "cures": [key], "arm": {}, "verdicts": {"u2": FASTER}, "change_pct": {"u2": 5.0}, "outcome": None, "proof": None}]}]})
                self.add_series("improve-r1-best", [("base1", STRATA, None), ("new1", STRATA, None)], [(["base1"], ["new1"], {"u2": FASTER})], started=EARLY)
                self.changed("later", {}, {"args": words}, {"u2": SLOWER}, {"u2": (100.0, 94.0)}, started=LATE)
                [found] = self.cures()
                self.assertEqual((found["key"], found["series"], found["outcome"]), (key, "later", "slower"))

    def test_the_only_part_of_a_series_has_no_change_when_the_sides_differ_in_something_else_too(self):
        """The verdict is of all that the sides differ in. `with` says so of the other parts; of a setting that is gone, of another value of the configuration and of another engine only the words do, and a loss would be laid on the flag."""
        flag = {"args": ["--promote", "8"]}
        for what, old, new in (("an option that is gone", {"options": {"spec": 5}}, flag), ("another context", {}, {**flag, "options": {"max_context": 8192}}), ("a flag that is gone", {"args": ["--lookup", "3"]}, flag), ("another engine", {"variant": "v-gone"}, {**flag, "variant": "v-too"})):
            with self.subTest(what):
                self.changed("s", old, new)
                [cure] = self.cures()
                self.assertEqual((cure["key"], cure["with"], cure["change"]), ("arm --promote", [], None))
        self.changed("s", {}, {"args": ["--promote", "8", "--lookup", "3"], "options": {"spec": 5}})
        self.assertEqual({cure["key"]: (sorted(cure["with"]), cure["change"]) for cure in self.cures()}, {
            "arm --promote": (["arm --lookup", "arm spec"], {"extra_args": ["--promote", "8"]}), "arm --lookup": (["arm --promote", "arm spec"], {"extra_args": ["--lookup", "3"]}),
            "arm spec": (["arm --lookup", "arm --promote"], {"options": {"spec": 5}})})
        self.changed("s", {"variant": None}, {"variant": "v-gone", "args": ["--promote", "8", "--lookup", "3"]})  # nobody knows what the engine of the new side has: no part is the change
        self.assertEqual([cure["change"] for cure in self.cures()], [None, None])

    def test_a_flag_that_lost_on_an_engine_variant_has_no_change_and_no_other_campaign_leaves_it_out(self):
        """Both sides run the variant, so the flag is the whole difference, and the build of the entry is the launcher's all the same: a loss there is not one of that build."""
        self.variant("v-port", [("0002-avx512.patch", "b")])
        for word, variant, kept in ((SLOWER, None, True), (SLOWER, "v-port", False), (FASTER, "v-port", True)):
            with self.subTest(word=word, variant=variant):
                self.changed("s", {"variant": variant}, {"variant": variant, "args": ["--promote", "8"]}, {"u2": word})
                key, found = cookbook.entry_of(self.campaign, STRATA)
                [cure] = found["cures"]
                self.assertEqual((cure["outcome"], cure["with"], cure["change"]), (word, [], {"extra_args": ["--promote", "8"]} if kept else None))
                cookbook.put(key, {**found, "traits": TRAITS}, self.repo)
                other = {**intake(configs={STRATA: {"max_context": 4096}}), "slug": "another"}
                self.assertEqual([loss["skips"] for loss in cookbook_advice.lost(other, STRATA, self.repo, TRAITS, found["build"], ["u2"])], [True] if word == SLOWER and kept else [])

    def test_a_flag_whose_value_changed_is_a_cure_and_one_that_both_sides_have_alike_is_not(self):
        self.changed("p16", {"args": ["--promote", "8", "--cpu-threads", "12"]}, {"args": ["--promote", "16", "--cpu-threads", "12"]}, {"u2": SAME}, {"u2": (100.0, 99.0)})
        [cure] = self.cures()
        self.assertEqual((cure["cure"], cure["key"], cure["with"], cure["outcome"]), ("--promote 16", "arm --promote", [], "none"))

    def test_flags_that_the_findings_table_gives_together_are_one_part_under_the_key_the_loop_keeps_the_cure_by_and_the_others_one_each(self):
        """`--elastic --kv-init` is one `arm` cure of the table, `--draft-vocab` is the arm of the `make` that writes the file, `--expert-heat` is what the `simulate` cure ends in: the loop looks a cure up by
        those keys, so a series made by hand teaches them under the same."""
        self.changed("d", {}, {"args": ["--expert-heat", "128", "--elastic", "1", "--kv-init", "32768", "--mtp-min-p", "0.5", "--draft-vocab", "/v/tekken.txt", "--chunk", "2048"]})
        found = {cure["key"]: cure for cure in self.cures()}
        self.assertEqual(sorted(found), ["arm --chunk", "arm --elastic --kv-init", "arm --mtp-min-p", "make draft_vocab", "simulate the rule that decides which experts the card holds"])
        self.assertEqual(found["arm --elastic --kv-init"]["cure"].split(" (")[0], "--elastic 1 --kv-init 32768")
        self.assertEqual(found["make draft_vocab"]["cure"].split(" (")[0], "--draft-vocab tekken.txt")  # a file of this machine is its name: no directory of the user's is written to the repository
        self.assertEqual(found["simulate the rule that decides which experts the card holds"]["cure"].split(" (")[0], "--expert-heat 128")
        self.assertEqual(sorted(found["arm --chunk"]["with"]), sorted(key for key in found if key != "arm --chunk"))

    def test_a_side_that_changes_several_things_is_one_cure_of_several_parts_and_the_words_say_that_nothing_tells_them_apart(self):
        self.variant("v-pin", [])
        self.variant("v-two", [("0001-dump.patch", "a"), ("0002-avx512.patch", "b")])
        self.changed("two", {"variant": "v-pin"}, {"variant": "v-two", "args": ["--expert-heat", "128"]})
        found = {cure["key"]: cure for cure in self.cures()}
        self.assertEqual(sorted(found), ["port 0001-dump.patch", "port 0002-avx512.patch", "simulate the rule that decides which experts the card holds"])
        for key, cure in found.items():
            self.assertEqual((cure["series"], cure["verdicts"], cure["outcome"], cure["findings"]), ("two", VERDICTS, "faster", []))
            self.assertEqual(sorted(cure["with"]), sorted(other for other in found if other != key))
            self.assertIn("one of 3 parts", cure["cure"])
            self.assertIn("nothing tells the parts apart", cure["cure"])
        self.assertIn("patch 0002-avx512.patch added", found["port 0002-avx512.patch"]["cure"])

    def test_a_patch_that_changed_between_the_sides_is_a_part_and_one_that_both_have_is_not(self):
        self.variant("v-a", [("0001-dump.patch", "a"), ("0002-avx512.patch", "b")])
        self.variant("v-b", [("0001-dump.patch", "a"), ("0002-avx512.patch", "c")])
        self.changed("change", {"variant": "v-a"}, {"variant": "v-b"})
        [cure] = self.cures()
        self.assertEqual((cure["key"], cure["with"]), ("port 0002-avx512.patch", []))
        self.assertIn("patch 0002-avx512.patch changed", cure["cure"])
        self.assertNotIn("nothing tells", cure["cure"])  # one part alone: nothing to tell apart

    def test_a_patch_that_the_new_side_does_not_have_is_a_part_too(self):
        self.variant("v-a", [("0001-dump.patch", "a"), ("0002-avx512.patch", "b")])
        self.variant("v-b", [("0001-dump.patch", "a")])
        self.changed("gone", {"variant": "v-a"}, {"variant": "v-b"}, {"u2": SLOWER}, {"u2": (100.0, 80.0)})
        [cure] = self.cures()
        self.assertEqual((cure["key"], cure["outcome"]), ("port 0002-avx512.patch", "slower"))
        self.assertIn("patch 0002-avx512.patch removed", cure["cure"])

    def test_the_other_differences_of_the_arms_are_in_the_words_because_the_verdict_covers_them(self):
        self.changed("spec", {"options": {"spec": 5}}, {"args": ["--elastic", "1", "--kv-init", "32768"], "options": {"max_context": 8192}})
        [cure] = self.cures()
        self.assertEqual(cure["cure"], "--elastic 1 --kv-init 32768 (the arms differ in options max_context 8192, without spec as well)")

    def test_an_option_a_variable_and_a_word_of_the_server_are_cures_as_the_flags_of_the_engine_are(self):
        """The recorded series that taught nothing: Nemotron's nodes50, Strata's STRATA_ROUTE_WIN, gemma-4-e4b's `-ub 256`, Muse's drafter."""
        self.write_intake(configs={"llama-vulkan": {"max_context": 4096}})
        for number, (new, figures, key, change) in enumerate((
                ({"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "50"}}, (93.4, 100.0), "arm GGML_VK_MAX_NODES_PER_SUBMIT", {"env": {"GGML_VK_MAX_NODES_PER_SUBMIT": "50"}}),
                ({"options": {"ubatch": 1024}}, (100.0, 109.4), "arm ubatch", {"options": {"ubatch": 1024}}),
                ({"argv": ["-ub", "256"]}, (100.0, 104.0), "arm -ub", {"extra_args": ["-ub", "256"]}),
                ({"options": {"drafter": "dflash2", "spec": 3}}, (45.6, 81.4), "arm drafter spec", None),  # the loop's own key for the two; the drafter is a file that was trained for this model
                ({"argv": ["-ctk", "f16"]}, (100.0, 103.6), "arm -ctk", None),  # the K/V type is the campaign's
                ({"options": {"spec": 0}}, (100.0, 104.0), "arm spec", None),  # every model drafts
                ({"env": {"LLAMA_UBATCH_SHORT": "1024:393216,2048:180224"}}, (100.0, 112.3), "arm LLAMA_UBATCH_SHORT", None))):  # sized for the memory of this model
            with self.subTest(new=new):
                shutil.rmtree(os.path.join(self.dir, "series"), ignore_errors=True)
                self.changed("s", {}, new, {"u2": FASTER}, {"u2": figures}, engine="llama-vulkan")
                [cure] = cookbook.entry_of(self.campaign, "llama-vulkan")[1]["cures"]
                self.assertEqual((cure["key"], cure["change"], cure["outcome"], cure["series"], cure["with"], cure["findings"]), (key, change, "faster", "s", [], []))

    def test_an_option_that_lost_is_left_out_for_a_like_model_on_that_build_and_for_no_other(self):
        """What the user asked for: a loss never takes a value from a model unlike the one that it was measured on."""
        self.changed("s", {}, {"options": {"spec": 5}}, {"u2": SLOWER}, {"u2": (100.0, 92.0)})
        key, found = cookbook.entry_of(self.campaign, STRATA)
        dense = {"moe": False, "drafter": "mtp", "swa": False}
        other = {**intake(configs={STRATA: {"max_context": 4096}}), "slug": "another"}
        for there, here, build, skips in ((dense, dense, found["build"], [True]), (dense, {**dense, "moe": True}, found["build"], [False]), (None, dense, found["build"], [False]), (dense, dense, {**BUILD, "patches": "c" * 64}, [])):
            with self.subTest(there=there, here=here):
                shutil.rmtree(os.path.join(self.repo, "overgear"), ignore_errors=True)
                cookbook.put(key, {**found, "traits": there}, self.repo)
                self.assertEqual([loss["skips"] for loss in cookbook_advice.lost(other, STRATA, self.repo, here, build, ["u2"])], skips)

    def test_a_series_that_was_judged_and_differs_in_no_setting_and_no_patch_teaches_nothing_and_says_so(self):
        self.changed("same", {"args": ["--promote", "8"]}, {"args": ["--promote", "8"]})
        said = []
        with self.assertRaisesRegex(CookbookError, "a baseline alone is not enough"):
            cookbook.entry_of(self.campaign, STRATA, note=said.append)
        self.assertEqual(said, ["series same: faster, and its sides differ in nothing that is known: that is no change that a recipe keeps, so it teaches no cure"])

    def test_a_side_whose_arms_differ_among_themselves_is_not_one_change_and_is_said(self):
        self.changed("mixed", {}, {"args": ["--promote", "8"]})
        path = os.path.join(self.dir, "series", "mixed", "SERIES.json")
        found = read_json(path)
        next(arm for arm in found["arms"] if arm["name"] == "n2")["config_patch"] = nested(STRATA, ["--promote", "16"])
        write_json(path, found)
        said = []
        with self.assertRaisesRegex(CookbookError, "a baseline alone is not enough"):
            cookbook.entry_of(self.campaign, STRATA, note=said.append)
        self.assertTrue(any("mixed" in text and "arms of one side differ" in text for text in said), said)

    def test_a_variant_that_is_not_known_is_said_and_the_flags_are_learned_all_the_same(self):
        self.changed("unknown", {"variant": "v-gone"}, {"variant": "v-also-gone", "args": ["--promote", "8"]})
        said = []
        self.assertEqual([cure["key"] for cure in self.cures(note=said.append)], ["arm --promote"])
        self.assertTrue(any("unknown" in text and "patches" in text and "not known" in text for text in said), said)

    def repository(self, name: str, files: dict) -> str:
        """A git repository with one commit of `files`, `{path: text}`."""
        root = os.path.join(self.dir, name)
        os.makedirs(root)
        self.git(root, "init", "-q")
        self.commit(root, files, "base")
        return root

    def git(self, root: str, *words) -> str:
        return subprocess.run(["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *words], check=True, capture_output=True, text=True).stdout.strip()

    def commit(self, root: str, files: dict, subject: str) -> str:
        for name, text in files.items():
            os.makedirs(os.path.dirname(os.path.join(root, name)), exist_ok=True)
            with open(os.path.join(root, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        self.git(root, "add", "-A")
        self.git(root, "commit", "-q", "-m", subject)
        return self.git(root, "rev-parse", "HEAD")

    def hand_made(self, name: str, subjects: list) -> str:
        """A hand-made variant whose tree has one commit for each subject after the commit of its patches; the tree."""
        tree = self.repository(name, {"kernel.c": "0\n"})
        base = self.git(tree, "rev-parse", "HEAD")
        for number, subject in enumerate(subjects):
            self.commit(tree, {"kernel.c": "%d\n" % (number + 1)}, subject)
        self.variant(name, [("0001-first.patch", "a")])
        path = os.path.join(paths.lab_root(), "variants", name, "variant", "VARIANT.json")
        found = read_json(path)
        found["tree"].update(base_commit=base, dest=tree)
        write_json(path, found)
        return tree

    def test_a_patch_that_is_a_commit_on_a_hand_made_tree_is_a_cure_under_the_name_of_its_file(self):
        self.variant("plain", [("0001-first.patch", "a")])
        tree = self.hand_made("hand", ["vulkan: read a row in one go", "a try that nobody kept"])
        repo = self.repository("repo", {"scripts/llama-patches/0044-vulkan-read-a-row-in-one-go.patch": self.git(tree, "format-patch", "--stdout", "HEAD~2..HEAD~1") + "\n"})
        self.changed("hand-made", {"variant": "plain"}, {"variant": "hand"})
        with mock.patch.object(trees, "REPO_ROOT", repo):
            keys = [cure["key"] for cure in self.cures()]
            self.assertEqual(keys, ["port 0044-vulkan-read-a-row-in-one-go.patch", "port a-try-that-nobody-kept.patch"])
            shutil.rmtree(tree)  # what was put on a tree that is gone is not known: nothing is learned, and it is said
            said = []
            with self.assertRaises(CookbookError):
                self.cures(note=said.append)
        self.assertTrue(any("hand" in text and "not known" in text for text in said), said)

    def cleaned(self, name: str) -> None:
        """The build of a variant that a clean took away (`leftovers.remove`): its record is there, its tree is not."""
        path = os.path.join(paths.lab_root(), "variants", name, "variant", "VARIANT.json")
        found = read_json(path)
        found["tree"].update(base_commit="b" * 40, dest=os.path.join(self.tmp, "cleaned", name))
        write_json(path, found)

    def test_the_patches_of_a_variant_whose_tree_was_cleaned_stay_in_the_entry(self):
        """The recorded campaigns, learned again without the trees of their variants: ds41-iq1s went from 8 cures to 2, muse-glimmer from 8 to 2, nemochonk from 13 to 9, huihui from 7 to 1. The night does it by itself."""
        self.variant("plain", [("0001-first.patch", "a")])
        self.variant("two", [("0001-first.patch", "a"), ("0047-one.patch", "b"), ("0048-two.patch", "c")])
        self.variant("other", [("0001-first.patch", "a"), ("0049-three.patch", "d")])
        self.changed("s6", {"variant": "plain"}, {"variant": "two", "args": ["--promote", "8"]})
        self.changed("s7", {"variant": "plain"}, {"variant": "other"}, {"u2": SAME}, {"u2": (100.0, 100.5)})
        self.changed("base", {}, {}, {"u2": SAME}, {"u2": (100.0, 100.0)}, started=EARLY)  # what the exploration is beside
        write_json(os.path.join(self.dir, "explore", "hand", "EXPLORE.json"), {
            "name": "hand", "at": LATE, "against": "base/n1", "says": "worse", "cells": {"u2": {"vs_base": -0.03}}, "withheld": None, "failed": None, "incomparable": [],
            "arm": {**PLAIN_BASE, "engine": STRATA, "name": "hand", "workloads": ["u2"], "variant": "third"}})
        self.variant("third", [("0050-four.patch", "e")])
        path = os.path.join(self.dir, "series", "base", "SERIES.json")
        planned = read_json(path)
        write_json(path, {**planned, "arms": [{**arm, "variant": "plain"} for arm in planned["arms"]]})
        key, first = cookbook.entry_of(self.campaign, STRATA, repo=self.repo)
        self.assertEqual([(cure["key"], len(cure["with"]), cure["series"]) for cure in first["cures"]], [
            ("port 0047-one.patch", 2, "s6"), ("port 0048-two.patch", 2, "s6"), ("arm --promote", 2, "s6"), ("port 0049-three.patch", 0, "s7")])
        self.assertEqual([item["key"] for item in first["tried"]], ["port 0001-first.patch", "port 0050-four.patch"])
        cookbook.put(key, first, self.repo)
        for name in ("two", "other", "third"):
            self.cleaned(name)
        said = []
        self.assertEqual(cookbook.entry_of(self.campaign, STRATA, note=said.append, repo=self.repo)[1], first)
        self.assertEqual([text for text in said if "not known" in text], [])
        self.changed("s8", {}, {"args": ["--promote", "16"]}, started="2026-12-11T10:00:00+01:00")  # the campaign goes on: what is new is learned, and nothing is lost for it
        now = cookbook.entry_of(self.campaign, STRATA, repo=self.repo)[1]
        self.assertEqual({cure["key"]: cure["series"] for cure in now["cures"]}, {**{cure["key"]: cure["series"] for cure in first["cures"]}, "arm --promote": "s8"})
        self.changed("s7", {"variant": "plain"}, {"variant": "other"}, {"u2": SLOWER}, {"u2": (100.0, 90.0)})  # another measurement under that name: the patches that the entry has are not known to be its own
        self.assertNotIn("port 0049-three.patch", [cure["key"] for cure in cookbook.entry_of(self.campaign, STRATA, repo=self.repo)[1]["cures"]])

    def test_the_patches_of_the_launchers_own_build_are_those_of_the_commit_that_its_stamp_was_made_from(self):
        files = {"scripts/x-patches/0001-first.patch": "one\n", "scripts/build-x.sh": "PIN=%s\n" % ("b" * 40)}
        repo = self.repository("repo", files)
        stamp = build_stamp.stamp(os.path.join(repo, "scripts", "build-x.sh"), os.path.join(repo, "scripts", "x-patches"))
        self.commit(repo, {"scripts/x-patches/0002-second.patch": "two\n"}, "later")
        with mock.patch.object(trees, "REPO_ROOT", repo):
            self.assertEqual(list(cookbook._stamp_patches(stamp)), ["0001-first.patch"])
            self.assertIsNone(cookbook._stamp_patches({**stamp, "patches": "0" * 64}))
            self.assertIsNone(cookbook._stamp_patches(None))

    def test_the_series_of_the_phases_of_the_loop_and_of_code_jobs_are_not_cures(self):
        self.add_screen([("ub128", "ub", {"u2": SAME, "u5": SAME}, {})], engine=STRATA)
        self.add_code_job("c19", "family-x")
        self.changed("improve-r1-best", {}, {"args": ["--promote", "8"]})
        self.changed("family-c19", {"variant": "v-old"}, {"variant": "c19", "args": ["--promote", "8"]})
        self.changed("baseline", {}, {"args": ["--promote", "8"]})
        self.assertEqual(self.cures(), [])

    def test_a_series_that_judged_nothing_teaches_nothing_and_a_read_that_was_not_evaluated_is_left_out(self):
        self.changed("none", {}, {"args": ["--promote", "8"]}, {"u2": "not evaluated (arm n1 disturbed)"})
        self.changed("read", {}, {"args": ["--promote", "16"]}, {"u2": FASTER, "w4.read": "not evaluated (paused)"}, {"u2": (100.0, 110.0), "w4.read": (1000.0, 1100.0)})
        said = []
        [cure] = self.cures(note=said.append)
        self.assertEqual((cure["series"], cure["verdicts"], list(cure["change_pct"])), ("read", {"u2": FASTER}, ["u2"]))
        self.assertTrue(any("w4.read" in text for text in said), said)

    def test_a_series_that_an_older_overgear_judged_on_arms_off_a_card_with_room_teaches_nothing(self):
        """A written result stays as it is, and one of 2026-12-29 called the larger prompt steps of Muse 41.6 % slower for 1 GiB that a buffer had left in the PC's memory."""
        memory = {"requested": 24125730816, "vram": 23054499840, "gtt": 1658187776, "evicted": 0, "short": 1071230976, "request": 17, "samples": 155, "samples_off": 82}
        for free, learned in ((2135973888, []), (memory["short"] - 1, ["slower"])):
            with self.subTest(free=free):
                self.changed("short3", {}, {"args": ["--promote", "8"]}, {"w4.read": SLOWER}, {"w4.read": (801.2, 468.0)})
                self.changed("p16", {}, {"args": ["--lookup", "3"]}, {"u2": FASTER}, {"u2": (100.0, 105.0)})
                path = os.path.join(self.dir, "series", "short3", "arms", "n2", "arm.json")
                write_json(path, {**read_json(path), "engine_memory": {**memory, "free": free}})
                said = []
                self.assertEqual([cure["outcome"] for cure in self.cures(note=said.append) if cure["key"] == "arm --promote"], learned)
                self.assertEqual([text for text in said if "short3" in text], [] if learned else [
                    "series short3: arm n2 was not all on the card, which had room for it: 1021 MiB of the 23008 MiB that the engine asked of the card were in the PC's memory, with 2037 MiB of the card free "
                    "(82 of 155 samples): it teaches no cure"])

    def test_an_arm_off_a_card_with_room_teaches_no_patch_no_value_and_no_cure_of_the_loop(self):
        memory = {"requested": 24125730816, "vram": 23054499840, "gtt": 1658187776, "evicted": 0, "short": 1071230976, "free": 2135973888, "request": 17, "samples": 155, "samples_off": 82}

        def away(sid: str, name: str) -> None:
            path = os.path.join(self.dir, "series", sid, "arms", name, "arm.json")
            write_json(path, {**read_json(path), "engine_memory": memory})

        self.write_intake()
        self.add_series("family-x-c3", [("old1", "llama-vulkan", None), ("new1", "llama-vulkan", "c3")], [(["old1"], ["new1"], {"u2": SLOWER})])
        self.screened()
        self.assertEqual([len(cookbook.entry_of(self.campaign)[1][kind]) for kind in ("values", "patches")], [4, 1])
        away("family-x-c3", "new1")
        away("screen", "queue_off")
        said = []
        found = cookbook.entry_of(self.campaign, note=said.append)[1]
        self.assertEqual(([value["name"] for value in found["values"]], found["patches"]), (["ub128", "nodes200", "kvq8"], []))
        self.assertEqual([text.partition(": arm ")[0].partition(" is left")[0] for text in said if "had room" in text], ["series family-x-c3", "queue_off"])
        away("screen", "base2")  # every value was judged against it
        with self.assertRaisesRegex(CookbookError, "nothing to learn"):
            cookbook.entry_of(self.campaign)

    def test_an_arm_of_the_loop_that_was_off_a_card_with_room_teaches_no_cure(self):
        memory = {"requested": 24125730816, "vram": 23054499840, "gtt": 1658187776, "evicted": 0, "short": 1071230976, "free": 2135973888, "request": 17, "samples": 155, "samples_off": 82}
        write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": STRATA, "rounds": [{
            "base": {"arm": {"variant": None}}, "plan": [planned("arm --promote 8", key="arm --promote", change=change(extra_args=["--promote", "8"])), planned("arm --lookup 3", key="arm --lookup", change=change(extra_args=["--lookup", "3"]))],
            "series": [{"sid": sid, "cures": [name], "arm": {}, "verdicts": {"u2": word}, "change_pct": {"u2": pct}, "outcome": None, "proof": None}
                       for sid, name, word, pct in (("improve-r1-best", "arm --promote 8", SLOWER, -41.6), ("improve-r1-next", "arm --lookup 3", FASTER, 5.0))]}]})
        for sid in ("improve-r1-best", "improve-r1-next"):
            self.add_series(sid, [("base1", STRATA, None), ("new1", STRATA, None)], [(["base1"], ["new1"], {"u2": SLOWER})])
        self.assertEqual([cure["key"] for cure in self.cures()], ["arm --promote", "arm --lookup"])
        path = os.path.join(self.dir, "series", "improve-r1-best", "arms", "new1", "arm.json")
        write_json(path, {**read_json(path), "engine_memory": memory})
        said = []
        self.assertEqual([cure["key"] for cure in self.cures(note=said.append)], ["arm --lookup"])
        self.assertEqual([text.partition(" was not all")[0] for text in said], ["series improve-r1-best: arm new1"])

    def test_the_newest_series_that_judged_a_cure_is_the_word_about_it(self):
        self.changed("old", {}, {"args": ["--promote", "8"]}, {"u2": SAME}, {"u2": (100.0, 100.0)}, started=EARLY)
        self.changed("new", {}, {"args": ["--promote", "16"]}, {"u2": FASTER}, {"u2": (100.0, 105.0)}, started=LATE)
        self.assertEqual([(cure["cure"], cure["series"], cure["outcome"]) for cure in self.cures()], [("--promote 16", "new", "faster")])

    def test_a_value_that_was_no_faster_leaves_the_word_to_another_one_that_was_whoever_made_the_series(self):
        """8 was faster in a series made by hand, then 16 was not, in another one or in the loop's; when the loop calls it faster it is the newer word. 8 judged again, here on an engine variant, takes the word from itself."""
        self.changed("p8", {}, {"args": ["--promote", "8"]}, {"u2": FASTER}, {"u2": (100.0, 105.0)}, started=EARLY)
        self.changed("p16", {"args": ["--promote", "8"]}, {"args": ["--promote", "16"]}, {"u2": SLOWER}, {"u2": (100.0, 95.0)}, started=LATE)
        self.assertEqual([(cure["cure"], cure["series"]) for cure in self.cures()], [("--promote 8", "p8")])
        shutil.rmtree(os.path.join(self.dir, "series", "p16"))
        for word, kept in ((SAME, ("--promote 8", "p8")), (FASTER, ("--promote 16", "improve-r1-best"))):
            write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": STRATA, "rounds": [{
                "base": {"arm": {"variant": None}}, "plan": [planned("arm --promote 16")],
                "series": [{"sid": "improve-r1-best", "cures": ["arm --promote 16"], "arm": {}, "verdicts": {"u2": word}, "change_pct": {"u2": 0.1}, "outcome": None, "proof": None}]}]})
            self.add_series("improve-r1-best", [("base1", STRATA, None), ("new1", STRATA, None)], [(["base1"], ["new1"], {"u2": word})], started=LATE)
            self.assertEqual([(cure["cure"], cure["series"]) for cure in self.cures()], [kept])
        os.remove(os.path.join(self.dir, "improve", "IMPROVE.json"))
        self.variant("engine-one", [("0001-fast.patch", "a")])
        self.changed("again", {"variant": "engine-one"}, {"variant": "engine-one", "args": ["--promote", "8"]}, {"u2": SLOWER}, {"u2": (100.0, 95.0)}, started=LATE)
        self.assertEqual([(cure["cure"], cure["series"], cure["outcome"]) for cure in self.cures()], [("--promote 8", "again", "slower")])

    def test_the_cures_of_the_series_made_by_hand_are_in_the_order_in_which_they_were_judged(self):
        self.changed("a-last", {}, {"args": ["--promote", "8"]}, started=LATE)
        self.changed("z-first", {}, {"args": ["--lookup", "3"]}, started=EARLY)
        self.assertEqual([cure["key"] for cure in self.cures()], ["arm --lookup", "arm --promote"])

    def test_a_loop_series_and_a_hand_made_one_of_one_cure_keep_the_newer_and_the_time_is_the_series_own(self):
        self.write_intake(configs={STRATA: {"max_context": 4096}})
        write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": STRATA, "rounds": [{
            "base": {"arm": {"variant": None}}, "plan": [planned("arm --promote 8")],
            "series": [{"sid": "improve-r1-best", "cures": ["arm --promote 8"], "arm": {}, "verdicts": {"u2": SAME}, "change_pct": {"u2": 0.1}, "outcome": None, "proof": None}]}]})
        self.add_series("improve-r1-best", [("base1", STRATA, None), ("new1", STRATA, None)], [(["base1"], ["new1"], {"u2": SAME})], started=EARLY)
        self.changed("later", {}, {"args": ["--promote", "8"]}, {"u2": FASTER}, {"u2": (100.0, 110.0)}, started=LATE)
        [cure] = self.cures()
        self.assertEqual((cure["series"], cure["findings"], cure["outcome"]), ("later", [], "faster"))
        found = cookbook.entry_of(self.campaign, STRATA)[1]
        self.assertEqual(found["cures_measured"], LATE)

    def test_a_series_of_another_engine_is_not_this_recipes(self):
        self.write_intake(configs={STRATA: {"max_context": 4096}, "llama-vulkan": {"max_context": 4096}})
        self.changed("other", {}, {"args": ["--promote", "8"]}, engine="llama-vulkan")
        with self.assertRaisesRegex(CookbookError, "nothing to learn on strata-nemochonk"):
            self.cures()
        self.assertEqual([cure["key"] for cure in cookbook.entry_of(self.campaign, "llama-vulkan")[1]["cures"]], ["arm --promote"])

    def test_a_cure_with_no_finding_is_a_cure_and_is_written_and_read_back(self):
        self.changed("p8", {}, {"args": ["--promote", "8"]})
        key, found = cookbook.entry_of(self.campaign, STRATA)
        cookbook.put(key, found, self.repo)
        self.assertEqual(cookbook.read(key, self.repo)[0]["cures"][0]["findings"], [])
        self.assertIn("cures:", "\n".join(cookbook._show_entry(found)))


class TriedTest(ChangedBase):
    """The explorations that gave nothing or were worse, and the tries of `improve` that did: kept with their figures and no verdict (an exploration is one arm), so that the next loop on this engine and
    memory placement tries them later and never leaves them out."""

    def setUp(self):
        super().setUp()
        self.changed("base", {"args": ["--promote", "8"]}, {"args": ["--promote", "8"]}, {"u2": SAME}, {"u2": (100.0, 100.0)}, started=EARLY)  # the series that explorations are beside: it changes nothing

    def explored(self, name: str, args: list, says: str = "worse", ratios: dict | None = None, at: str = "2026-12-19T10:00:00+01:00", against: str = "base/n1", **more) -> None:
        arm = {"name": name, "model_id": "model-q8-0-abc", "engine": STRATA, "options": {"max_context": 4096}, "extra_argv": [], "env": {}, "workloads": ["u2"], "variant": None,
               "config_patch": nested(STRATA, ["--promote", "8", *args])}
        write_json(os.path.join(self.dir, "explore", name, "EXPLORE.json"), {
            "name": name, "slug": "model-q8-0", "at": at, "against": against, "twins": [], "workloads": ["u2"], "arm": arm, "says": says,
            "cells": {workload: {"says": says, "vs_base": ratio} for workload, ratio in (ratios or {"u2": -0.263}).items()}, "incomparable": [], "withheld": None, "failed": None, "notes": [], **more})

    def tried(self, **kwargs) -> list:
        return cookbook.entry_of(self.campaign, STRATA, **kwargs)[1]["tried"]

    def with_a_cure(self) -> None:
        self.changed("p16", {}, {"args": ["--promote", "16"]}, {"u2": SAME}, {"u2": (100.0, 100.0)})

    def test_an_exploration_that_was_worse_is_kept_with_its_words_its_figures_and_when(self):
        self.with_a_cure()
        self.explored("try-heat", ["--expert-heat", "64"], ratios={"u2": -0.0526, "u5": 0.0})
        self.assertEqual(self.tried(), [{"cure": "--expert-heat 64", "key": "simulate the rule that decides which experts the card holds", "with": [], "says": "worse", "change_pct": {"u2": -5.26, "u5": 0.0}, "source": "try-heat",
                                         "at": "2026-12-19T10:00:00+01:00"}])

    def test_one_that_saw_nothing_is_kept_and_one_that_saw_a_gain_or_could_not_be_compared_is_not(self):
        self.with_a_cure()
        self.explored("nothing", ["--expert-heat", "64"], "unclear", {"u2": 0.004})
        self.explored("gain", ["--lookup", "3"], "better", {"u2": 0.08})
        self.explored("held", ["--cuda-graph", "1"], "unclear", {"u2": 0.0}, withheld="the machine was not quiet")
        self.explored("broken", ["--chunk", "2048"], "unclear", {}, failed="engine did not start")
        self.explored("apart", ["--kv-init", "1024"], "unclear", {}, incomparable=["the binary changed"])
        self.assertEqual([(item["key"], item["says"]) for item in self.tried()], [("simulate the rule that decides which experts the card holds", "unclear")])

    def test_a_cure_that_a_series_judged_or_an_exploration_saw_better_is_not_a_cure_that_gave_nothing(self):
        self.with_a_cure()  # `--promote`: judged by the series p16
        self.explored("again", ["--promote", "16"], "worse")
        self.explored("a", ["--expert-heat", "64"], "worse")
        self.explored("b", ["--expert-heat", "128"], "better", {"u2": 0.06})  # the same flag was better at another value
        self.assertEqual(self.tried(), [])

    def test_the_newest_word_of_a_cure_is_the_one_that_is_kept(self):
        self.with_a_cure()
        self.explored("first", ["--expert-heat", "64"], "worse", {"u2": -0.1}, at="2026-12-19T10:00:00+01:00")
        self.explored("second", ["--expert-heat", "128"], "unclear", {"u2": 0.001}, at="2026-12-19T12:00:00+01:00")
        self.assertEqual([(item["cure"], item["source"], item["says"]) for item in self.tried()], [("--expert-heat 128", "second", "unclear")])

    def test_what_the_loop_tried_is_kept_by_its_cure_and_the_exploration_it_made_is_counted_once(self):
        self.with_a_cure()
        write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": STRATA, "rounds": [{
            "plan": [{"id": "simulate the rule that decides which experts the card holds", "kind": "simulate", "key": "simulate the rule that decides which experts the card holds",
                      "findings": ["cpu-experts"], "cure": {}, "state": "tried", "did": None,
                      "tries": [{"name": "improve-r1-e1", "value": None, "says": "worse", "cells": {"u2": {"says": "worse", "vs_base": -0.03}}, "failed": None, "why": None}]},
                     {"id": "arm --lookup 3", "kind": "arm", "key": "arm --lookup", "findings": ["few-accepted"], "cure": {}, "state": "tried", "did": "--lookup 3",
                      "tries": [{"name": "improve-r1-e2", "value": None, "says": "better", "cells": {"u2": {"says": "better", "vs_base": 0.04}}, "failed": None, "why": None}]},
                     {"id": "arm --cuda-graph 1", "kind": "arm", "key": "arm --cuda-graph", "findings": ["card-launches"], "cure": {}, "state": "tried", "did": None,
                      "tries": [{"name": "improve-r1-e3", "value": None, "says": "unclear", "cells": {}, "failed": None, "why": "the machine was not quiet"}]}],
            "series": []}]})
        self.explored("improve-r1-e1", ["--expert-heat", "128"], "worse", {"u2": -0.03}, at="2026-12-19T14:00:00+01:00")
        self.explored("improve-r1-e2", ["--lookup", "3"], "better", {"u2": 0.04})
        found = self.tried()
        self.assertEqual([(item["key"], item["cure"], item["says"], item["change_pct"], item["source"], item["at"]) for item in found],
                         [("simulate the rule that decides which experts the card holds", "the rule that decides which experts the card holds", "worse", {"u2": -3.0}, "improve-r1-e1",
                           "2026-12-19T14:00:00+01:00")])

    def test_the_values_of_a_ladder_that_were_tried_are_what_is_learned(self):
        self.with_a_cure()
        seen = {"says": "unclear", "cells": {"u2": {"says": "unclear", "vs_base": 0.01}}, "failed": None, "why": None}
        write_json(os.path.join(self.dir, "improve", "IMPROVE.json"), {"schema": 1, "engine": STRATA, "rounds": [{"started": EARLY, "ended": LATE, "series": [], "plan": [
            {"id": "arm chunk=2048/4096/8192", "kind": "arm", "key": "arm chunk", "findings": ["read-chunk"], "cure": {"options": {"chunk": 2048}, "ladder": {"option": "chunk", "values": [2048, 4096, 8192]}}, "state": "tried",
             "did": None, "tries": [{"name": "improve-r1-e%d" % number, "value": value, **seen} for number, value in ((1, 2048), (2, 4096))]},
            {"id": "arm --lookup 3", "kind": "arm", "key": "arm --lookup", "findings": ["few-accepted"], "cure": {}, "state": "tried", "did": None, "tries": [{"name": "improve-r1-e3", "value": None, **seen}]}]}]})
        self.assertEqual([(item["key"], item["cure"]) for item in self.tried()], [("arm chunk", "chunk=2048/4096"), ("arm --lookup", "--lookup 3")])

    def test_tried_alone_is_not_something_to_learn_from(self):
        self.explored("only", ["--expert-heat", "64"])
        with self.assertRaisesRegex(CookbookError, "a baseline alone is not enough"):
            cookbook.entry_of(self.campaign, STRATA)

    def test_tried_is_checked_written_and_shown(self):
        self.with_a_cure()
        self.explored("try-heat", ["--expert-heat", "64"])
        key, found = cookbook.entry_of(self.campaign, STRATA)
        cookbook.put(key, found, self.repo)
        self.assertEqual(cookbook.read(key, self.repo)[0]["tried"], found["tried"])
        for broken in ({"says": "better"}, {"says": ""}, {"key": ""}, {"change_pct": {"u2": "x"}}, {"at": "yesterday"}, {"source": ""}, {"with": "x"}, {"extra": 1}):
            with self.subTest(broken=broken), self.assertRaises(CookbookError):
                cookbook.put(key, {**found, "tried": [{**found["tried"][0], **broken}]}, self.repo)
        with self.assertRaises(CookbookError):
            cookbook.put(key, {**found, "tried": {}}, self.repo)
        text = "\n".join(cookbook._show_entry(found))
        for words in ("tried (no verdict", "--expert-heat 64", "worse", "try-heat", "-26.3"):
            self.assertIn(words, text)


if __name__ == "__main__":
    unittest.main()

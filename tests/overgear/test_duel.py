"""Tests of `duel` and `duel-run`: a published quant (a file) scored teacher-forced on the CPU against a reference file, with the same KL20 as numerics.

Nothing real runs: the ids server is tests/overgear/timing_engine.py (a llama-server that answers /apply-template and /tokenize), `ref_tool` is
tests/overgear/fake_ref_tool.py (a candidate differs from the reference by the amount `FAKE_SHIFTS` gives its file), the models are GGUF headers of a few
kilobytes (sparse files of gigabytes where a test needs a size), the machine is the fake sysfs of test_arms.py. No GPU, no model and no real launcher is touched.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import time
import unittest
from unittest import mock

from firemine import classify, config as firemine_config
from firemine.registry import Registry
from overgear import cli, duel, gate, handoff, jobs, kl, launcher, numerics, paths, phases, rules, series, workloads
from tests.launcher import fixtures

from .test_arms import stat_record
from .test_numerics import CPU_VALUES, FAST_RULES, FEW_PROMPTS, HERE, NumericsBase, cut_copy, listening, read_log_lines, slurp, waited
from .test_series import read_json, unused_port

NAME = "d1"
REAL_SUBMIT = jobs.submit  # NumericsBase puts a submit that starts nothing in its place; the test of the real dossier wants the real one
GIB = 1 << 30


class DuelBase(NumericsBase):
    """The fake machine, the timing engine as llama-server, the fake ref_tool and models whose headers carry a vocabulary; the job `duel` submits is not
    started."""

    def setUp(self):
        super().setUp()
        self.patch(jobs, "announce", lambda dossier, job_id, command="wait": print("announced %s %s %s" % (job_id, command, dossier.state["slug"])))
        self.patch(firemine_config, "load", lambda *args, **kwargs: self.cfg)
        self.real_hash_files = phases.hash_files
        self.patch(phases, "hash_files", self.hash_files)
        self.models = os.path.join(self.work, "duel-models")
        os.makedirs(self.models)
        self.reference = self.gguf("reference.gguf")

    # the models
    def hash_files(self, paths: list, note=print) -> list:
        """`phases.hash_files` for a file of a few kilobytes; a sparse file of gigabytes (`gguf(gib=...)`) gets `stat_record`'s stand-in hash, because hashing the
        zeros of a model of 70 GiB takes a minute."""
        return [self.real_hash_files([path], note)[0] if os.path.getsize(path) < 1 << 20 else stat_record(path) for path in paths]

    @staticmethod
    def record(path: str) -> dict:
        """What the plan keeps of a part: its path, size, mtime and the sha256 of its bytes (`hash_files`' stand-in for a sparse file)."""
        status = os.stat(path)
        if status.st_size >= 1 << 20:
            return stat_record(path)
        with open(path, "rb") as stream:
            return {"path": path, "size": status.st_size, "mtime_ns": status.st_mtime_ns, "sha256": hashlib.sha256(stream.read()).hexdigest()}

    def gguf(self, name: str, tokens=("a", "b", "c"), arch: str = "llama", blocks: int = 2, bos: int = 1, eos: int = 2, gib: float | None = None,
             **extra) -> str:
        """A GGUF header with a vocabulary, in the models' folder. With `gib` the file is that many GiB, sparse."""
        metadata = {"general.architecture": arch, "%s.block_count" % arch: blocks, "tokenizer.ggml.tokens": list(tokens), "tokenizer.ggml.bos_token_id": bos,
                    "tokenizer.ggml.eos_token_id": eos, **extra}
        rows = 100 if gib is None else int(gib * GIB * 32 / 34 / 64)
        return fixtures.write_gguf(os.path.join(self.models, name), metadata, [("token_embd.weight", (64, rows), "Q8_0")])

    def split(self, stem: str, parts: int = 2, **kwargs) -> list:
        """The files of a split model: part 1 holds the header, the others a tensor each."""
        found = []
        for number in range(1, parts + 1):
            name = "%s-%05d-of-%05d.gguf" % (stem, number, parts)
            if number == 1:
                found.append(self.gguf(name, **kwargs))
            else:
                found.append(fixtures.write_gguf(os.path.join(self.models, name), {"split.no": number - 1, "split.count": parts},
                                                 [("blk.%d.weight" % number, (64, 100), "Q8_0")]))
        return found

    def rewrite_with_the_same_size(self, path: str) -> None:
        """What a re-upload does: the same number of bytes, other contents, a new modification time."""
        before = os.stat(path)
        with open(path, "r+b") as stream:
            stream.seek(before.st_size - 4)
            stream.write(b"\xff\xff\xff\xff")
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
        self.assertEqual(os.stat(path).st_size, before.st_size)

    def register(self, path: str) -> str:
        """The registered id of the model at `path`: the id that `ANTHROPIC_MODEL` carries when that model drives the command."""
        descriptor = classify.classify(path)
        Registry(self.cfg["data_dir"]).add(descriptor)
        return descriptor["id"]

    # the duel
    def duel_dir(self, *names: str) -> str:
        return os.path.join(paths.campaign_root(), "duels", NAME, *names)

    def plan_duel(self, reference=None, candidates=None, rules_=None, name: str = NAME, **kwargs) -> dict:
        reference = self.reference if reference is None else reference
        candidates = {"a": self.gguf("a.gguf")} if candidates is None else candidates
        kwargs.setdefault("note", self.notes.append)
        return duel.plan(name, reference, candidates, kwargs.pop("config", self.cfg), rule_overrides=FAST_RULES if rules_ is None else rules_, **kwargs)

    def run_duel(self, name: str = NAME, **kwargs) -> dict:
        return duel.run(duel.Duel.open(name), kwargs.pop("config", self.cfg), root=self.root, note=self.notes.append)

    def shifts(self, candidates: dict, shifts: dict) -> None:
        """What each candidate file differs from the reference by: the amplitude the fake ref_tool gives its file (0: the reference itself)."""
        os.environ["FAKE_SHIFTS"] = json.dumps({candidates[label]: shift for label, shift in shifts.items()})

    def full_duel(self, candidates: dict, shifts: dict | None = None, rules_=None) -> dict:
        self.shifts(candidates, shifts or {})
        self.plan_duel(candidates=candidates, rules_=rules_)
        self.run_duel()
        return read_json(self.duel_dir("DUEL.json"))

    def two_candidates(self) -> dict:
        return {"a": self.gguf("a.gguf"), "b": self.gguf("b.gguf", gib=0.5)}

    def rerun(self) -> dict:
        return self.run_duel()

    def use_server(self, *args: str) -> None:
        """Another llama-server for the ids (the timing engine with `args`), the launcher's address still one nobody answers at."""
        self.cfg = self.timing_config(*args)
        self.cfg["port"] = unused_port()

    def hold_spy(self) -> list:
        """Patch `series.gpu_hold` to log when it is entered and left, with how many ref_tool calls had been made and whether `ids.jsonl` existed."""
        entered = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def spy(*args, **kwargs):
            entered.append(("in", len(self.fake_calls()), os.path.exists(self.duel_dir("ids.jsonl"))))
            with real(*args, **kwargs):
                yield
            entered.append(("out", len(self.fake_calls()), os.path.exists(self.duel_dir("ids.jsonl"))))

        patch = mock.patch.object(series, "gpu_hold", spy)
        patch.start()
        self.addCleanup(patch.stop)
        return entered

    def forget_the_plan(self) -> None:
        """Start again: no directory of the duel, and no job submitted."""
        shutil.rmtree(self.duel_dir())
        self.submitted.clear()

    def nothing_planned(self) -> None:
        self.assertFalse(os.path.exists(self.duel_dir()))
        self.assertEqual(self.submitted, [])

    def refused(self, pattern: str, exception=duel.ERRORS, **kwargs) -> None:
        with self.assertRaisesRegex(exception, pattern):
            self.plan_duel(**kwargs)
        self.nothing_planned()


# ------------------------------------------------------------------ the plan

class PlanTest(DuelBase):
    def test_a_candidate_with_another_tokenizer_is_refused(self):
        with self.assertRaises(duel.DuelError) as caught:
            self.plan_duel(reference=self.gguf("r.gguf", tokens=["a", "b"]), candidates={"x": self.gguf("x.gguf", tokens=["a", "c"])})
        self.assertEqual(str(caught.exception), "x: tokenizer differs from the reference: teacher forcing needs one tokenizer")
        self.nothing_planned()

    def test_the_tokenizer_is_its_tokens_in_order_and_its_bos_and_eos_ids(self):
        reference = self.gguf("r.gguf", tokens=["a", "b"])
        for what, other in (("the tokens in another order", self.gguf("o.gguf", tokens=["b", "a"])), ("one token more", self.gguf("m.gguf", tokens=["a", "b", "c"])),
                            ("another bos", self.gguf("bos.gguf", tokens=["a", "b"], bos=7)), ("another eos", self.gguf("eos.gguf", tokens=["a", "b"], eos=7))):
            with self.subTest(what):
                self.refused("x: tokenizer differs from the reference", reference=reference, candidates={"x": other})
        self.plan_duel(reference=reference, candidates={"x": self.gguf("same.gguf", tokens=["a", "b"])})  # everything else may differ

    def test_a_vocabulary_that_the_header_does_not_have_is_refused_for_the_file_that_lacks_it(self):
        bare = fixtures.write_gguf(os.path.join(self.models, "bare.gguf"), {"general.architecture": "llama", "llama.block_count": 2}, [])
        self.refused(r"x: the header has no tokenizer\.ggml\.tokens", candidates={"x": bare})
        self.refused(r"reference: the header has no tokenizer\.ggml\.tokens", reference=bare)

    def test_the_architecture_and_the_block_count_must_be_the_references(self):
        self.refused("x: architecture qwen4exp differs from the reference's llama", candidates={"x": self.gguf("q.gguf", arch="qwen4exp")})
        self.refused("x: block count 3 differs from the reference's 2", candidates={"x": self.gguf("b.gguf", blocks=3)})

    def test_a_missing_file_is_refused_naming_it(self):
        missing = os.path.join(self.models, "nope.gguf")
        self.refused("reference: %s is not a file" % re.escape(missing), reference=missing)
        self.refused("x: %s is not a file" % re.escape(missing), candidates={"x": missing})

    def test_a_file_that_is_not_a_gguf_is_refused_naming_the_file(self):
        text = os.path.join(self.models, "x.gguf")
        with open(text, "wb") as stream:
            stream.write(b"PK\x03\x04" + b"\0" * 64)
        self.refused("x: .*x.gguf is not a GGUF file", candidates={"x": text})

    def test_a_split_file_is_named_by_its_first_part_and_every_part_must_exist_beside_it(self):
        first, second, third = self.split("big", parts=3, tokens=["a", "b", "c"])
        found = self.plan_duel(candidates={"x": first})
        self.assertEqual(found["candidates"], ["x"])
        doc = read_json(self.duel_dir("PLAN.json"))
        entry = doc["candidates"][0]
        self.assertEqual((entry["label"], entry["path"], [part["path"] for part in entry["parts"]]), ("x", first, [first, second, third]))
        self.assertEqual(entry["size"], sum(os.path.getsize(part) for part in (first, second, third)))
        self.forget_the_plan()
        self.refused("x: .*%s.*is part 2 of 3: name the first part, %s" % (re.escape(os.path.basename(second)), re.escape(first)), candidates={"x": second})
        os.unlink(third)
        self.refused(r"x: .*missing model shard .*big-00003-of-00003\.gguf", candidates={"x": first})

    def test_a_split_reference_is_checked_the_same_way(self):
        first, second = self.split("ref", parts=2)
        self.refused("reference: .*is part 2 of 2", reference=second)
        os.unlink(second)
        self.refused(r"reference: .*missing model shard .*ref-00002-of-00002\.gguf", reference=first)

    def test_the_plan_records_the_reference_the_candidates_their_sizes_and_parts_the_prompts_the_rules_and_the_engine(self):
        candidates = {"a": self.gguf("a.gguf"), "b": self.gguf("b.gguf", gib=0.25)}
        found = self.plan_duel(candidates=candidates)
        self.assertEqual((found["job"], found["reference"], found["candidates"]), ("j1", self.reference, ["a", "b"]))
        doc = read_json(self.duel_dir("PLAN.json"))
        self.assertEqual(sorted(doc), ["candidates", "engine", "prompts", "reference", "rules"])
        self.assertEqual(doc["engine"], "llama-vulkan")
        self.assertEqual(doc["reference"], {"path": self.reference, "size": os.path.getsize(self.reference), "bits_per_weight": doc["reference"]["bits_per_weight"],
                                            "parts": [self.record(self.reference)]})
        self.assertAlmostEqual(doc["reference"]["bits_per_weight"], 8.5, delta=0.2)  # one Q8_0 tensor: 34 bytes for 32 weights, and its alignment
        self.assertEqual(doc["candidates"], [{"label": label, "path": path, "size": os.path.getsize(path), "bits_per_weight": doc["candidates"][number]["bits_per_weight"],
                                              "parts": [self.record(path)]} for number, (label, path) in enumerate(candidates.items())])
        self.assertGreater(doc["candidates"][1]["size"], 0.25 * GIB)
        self.assertEqual([entry["file"] for entry in doc["prompts"]], list(FEW_PROMPTS))
        self.assertEqual(doc["prompts"], numerics.prompt_record())
        self.assertEqual(doc["rules"], rules.resolve(FAST_RULES))

    def test_every_part_of_every_file_is_recorded_with_its_size_its_mtime_and_its_sha256(self):
        reference = self.split("ref", parts=2)
        candidate = self.split("big", parts=3, tokens=["a", "b", "c"])
        self.reference = reference[0]
        self.plan_duel(candidates={"x": candidate[0]})
        doc = read_json(self.duel_dir("PLAN.json"))
        for entry, parts in ((doc["reference"], reference), (doc["candidates"][0], candidate)):
            self.assertEqual(entry["parts"], [self.record(part) for part in parts])
            for part in entry["parts"]:
                self.assertEqual(sorted(part), ["mtime_ns", "path", "sha256", "size"])
                self.assertRegex(part["sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(entry["size"], sum(part["size"] for part in entry["parts"]))  # the entry's size is the sum of its parts'

    def test_a_line_is_said_for_every_file_as_intake_says_it_and_a_file_in_two_places_is_hashed_once(self):
        candidates = {"a": self.gguf("a.gguf"), "b": self.gguf("b.gguf")}
        self.notes.clear()  # the setup hashed the campaign's own model
        self.plan_duel(candidates=candidates)
        lines = [note for note in self.notes if note.startswith("hashing ")]
        self.assertEqual(lines, ["hashing %s (0.0 GB)" % name for name in ("reference.gguf", "a.gguf", "b.gguf")])
        self.forget_the_plan()
        self.notes.clear()
        self.plan_duel(candidates={"again": self.reference})  # the reference as its own candidate
        self.assertEqual([note for note in self.notes if note.startswith("hashing ")], ["hashing reference.gguf (0.0 GB)"])
        self.assertEqual(read_json(self.duel_dir("PLAN.json"))["candidates"][0]["parts"], read_json(self.duel_dir("PLAN.json"))["reference"]["parts"])

    def test_the_hash_is_made_after_the_checks_that_cost_nothing_and_a_file_that_cannot_be_hashed_leaves_nothing(self):
        hashed = []
        self.patch(phases, "hash_files", lambda paths, note=print: hashed.append(list(paths)) or self.hash_files(paths, note))
        self.refused("x: tokenizer differs from the reference", candidates={"x": self.gguf("x.gguf", tokens=["z"])})
        self.refused("x: .*is not a file", candidates={"x": os.path.join(self.models, "none.gguf")})
        self.assertEqual(hashed, [])  # nothing was read for a duel that the headers refuse
        self.patch(phases, "hash_files", lambda paths, note=print: (_ for _ in ()).throw(phases.PhaseError("cannot hash %s: Input/output error" % paths[0])))
        self.refused("cannot hash .*reference.gguf: Input/output error", exception=phases.PhaseError)

    def test_the_job_is_duel_run_of_the_name_and_the_plan_is_written_before_it_is_submitted(self):
        written = []
        self.patch(jobs, "submit", lambda dossier, argv: written.append((os.path.exists(os.path.join(dossier.dir, "PLAN.json")), list(argv))) or "j9")
        self.assertEqual(self.plan_duel()["job"], "j9")
        self.assertEqual(written, [(True, ["duel-run", NAME])])

    def test_the_rules_are_the_defaults_with_the_overrides_and_a_rule_that_is_refused_leaves_nothing(self):
        self.plan_duel(rules_={"kl": {"bootstrap": 40, "topk": 10, "continuation_tokens": 8, "seed": 3}, "guard": {"mem_available_min_gib": 6}})
        doc = read_json(self.duel_dir("PLAN.json"))
        self.assertEqual({key: doc["rules"]["kl"][key] for key in ("bootstrap", "topk", "continuation_tokens", "seed", "max_ratio")}, {
            "bootstrap": 40, "topk": 10, "continuation_tokens": 8, "seed": 3, "max_ratio": 1.1})
        self.assertEqual(doc["rules"]["guard"], {"mem_available_min_gib": 6, "swap_in_max_mib_s": 256, "swap_in_window_s": 15, "swap_in_mem_gib": 6.0})
        self.forget_the_plan()
        self.refused("unknown rules key kl.nope", rules_={"kl": {"nope": 1}})
        self.refused("rules key kl.topk must be an integer", rules_={"kl": {"topk": 2.5}})

    def test_the_overrides_are_in_the_journal(self):
        self.plan_duel(rules_={"kl": {"bootstrap": 40, "topk": 10}})
        self.assertIn("kl.bootstrap 40 (default 2000); kl.topk 10 (default 20)", slurp(self.duel_dir("DIARIO.md")))

    def test_a_duel_is_planned_once(self):
        self.plan_duel()
        with self.assertRaisesRegex(duel.DuelError, r"PLAN\.json exists: a duel is planned once; `scripts/overgear duel-run d1` continues it from its files"):
            self.plan_duel()
        self.assertEqual(len(self.submitted), 1)

    def test_a_name_and_the_labels_are_file_names_and_a_candidate_is_needed(self):
        self.refused("bad duel name", name="Bad Name")
        self.refused("bad duel name", name="../x")
        self.refused("bad duel name", name="")
        for label in ("", "a b", "x/y", ".hidden", "a vs b"):
            with self.subTest(label):
                self.refused("bad candidate label", candidates={label: self.reference})
        self.refused("a duel needs at least one candidate", candidates={})

    def test_the_model_that_drives_the_command_is_refused_when_it_is_the_reference_or_a_candidate_and_nothing_is_written(self):
        candidate = self.gguf("c.gguf")
        for path, which in ((self.reference, "the reference"), (candidate, "a candidate")):
            with self.subTest(which), mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.register(path)}):
                with self.assertRaises(handoff.HandoffError) as caught:
                    self.plan_duel(candidates={"c": candidate})
                self.assertEqual(str(caught.exception), handoff.OWN_DRIVER_FILES % os.environ["ANTHROPIC_MODEL"])
                self.nothing_planned()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):  # another registered model drives: it goes through
            self.plan_duel(candidates={"c": candidate})

    def test_the_driver_is_refused_before_the_files_are_read(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.register(self.reference)}):
            with self.assertRaises(handoff.HandoffError):
                self.plan_duel(candidates={"x": os.path.join(self.models, "nope.gguf")})

    def test_a_tool_that_is_missing_or_older_than_what_it_is_built_from_is_refused_with_the_command_that_builds_it(self):
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": os.path.join(self.work, "no-such-tool"), "llama-hip": self.tool})
        self.refused(r"no-such-tool is missing: rebuild it: scripts/build-ref-tool\.sh llama vulkan")
        self.patch(numerics, "REF_TOOL", {"llama-vulkan": self.tool, "llama-hip": self.tool})
        later = time.time() + 100
        os.utime(self.library, (later, later))
        self.refused(r"is older than .*libllama\.so: rebuild it: scripts/build-ref-tool\.sh llama vulkan")

    def test_the_engine_picks_the_server_and_a_server_that_is_not_built_is_refused_with_the_build_command_of_its_family(self):
        self.refused(r"llama-hip's server .*is missing: scripts/build-llama\.sh --backend hip builds llama\.cpp", engine="llama-hip")
        self.refused(r"llama-next-vulkan's server .*is missing: scripts/build-llama-next\.sh --backend vulkan builds llama\.cpp", engine="llama-next-vulkan")
        self.refused(r"llama-next-hip's server .*is missing: scripts/build-llama-next\.sh --backend hip builds llama\.cpp", engine="llama-next-hip")
        self.refused(r"llama-fm-vulkan's server .*is missing: scripts/build-llama-fm\.sh --backend vulkan builds llama\.cpp", engine="llama-fm-vulkan")
        for name in ("cuda", "vulkan", "llama", "llama-next", "llama-fm", "strata"):  # a flavour, a family and an engine of another kind are no llama.cpp engine
            with self.assertRaisesRegex(duel.DuelError, r"the engine is one of llama-vulkan, llama-hip, llama-next-vulkan, llama-next-hip, llama-fm-vulkan, llama-fm-hip, got %r" % name):
                self.plan_duel(engine=name)
        self.nothing_planned()
        self.cfg["llama"]["llama-hip"]["server_bin"] = self.cfg["llama"]["llama-vulkan"]["server_bin"]
        self.plan_duel(engine="llama-hip")
        self.assertEqual(read_json(self.duel_dir("PLAN.json"))["engine"], "llama-hip")

    def builds(self, lists: dict) -> None:
        """Give each engine of `lists` a build of its own (`<work>/builds/<engine>/bin/llama-server`, the real fake server linked there) with the `architectures.txt` its build script writes."""
        real = self.cfg["llama"]["llama-vulkan"]["server_bin"]
        self.patch(numerics, "REF_TOOL", {**numerics.REF_TOOL, "llama-next-vulkan": self.tool, "llama-next-hip": self.tool})
        for engine, architectures in lists.items():
            build = os.path.join(self.work, "builds", engine)
            os.makedirs(os.path.join(build, "bin"))
            os.symlink(real, os.path.join(build, "bin", "llama-server"))
            self.cfg["llama"][engine]["server_bin"] = os.path.join(build, "bin", "llama-server")
            if architectures is not None:
                with open(os.path.join(build, "architectures.txt"), "w", encoding="utf-8") as stream:
                    stream.write("".join(name + "\n" for name in architectures))

    def test_the_plan_says_the_bits_per_weight_of_every_file_and_warns_of_a_candidate_with_more_than_the_reference(self):
        """A file named `Q8_0` that is 4.6 bits a weight, or a reference that has fewer bits than a candidate, is no yardstick: the name says nothing, the tensors do."""
        reference = self.gguf("small-ref.gguf", gib=0.5)
        rich = fixtures.write_gguf(os.path.join(self.models, "rich.gguf"), {"general.architecture": "llama", "llama.block_count": 2, "tokenizer.ggml.tokens": ["a", "b", "c"],
                                                                           "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2}, [("token_embd.weight", (64, 100), "F16")])
        notes = []
        self.plan_duel(reference=reference, candidates={"same": self.gguf("same.gguf", gib=0.25), "rich": rich}, note=notes.append)
        doc = read_json(self.duel_dir("PLAN.json"))
        self.assertAlmostEqual(doc["candidates"][1]["bits_per_weight"], 16.0, delta=0.5)
        line = next(text for text in notes if text.startswith("duel: bits per weight: "))
        self.assertRegex(line, r"reference 8\.5\d*, same 8\.5\d*, rich 1[56]\.\d+")
        warnings = [text for text in notes if text.startswith("warning: ")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("rich holds", warnings[0])
        self.assertIn("more than the reference's", warnings[0])

    def test_an_engine_whose_build_does_not_read_the_architecture_is_refused_before_anything_is_hashed(self):
        """A file that only llama-next reads (Mistral 5 Nano) planned with the default engine hashed two files of 55-60 GB, wrote PLAN.json ('a duel is planned once': the name was
        spent), took the GPU hold and failed in the job at the ids server, with a failure row that says to read ids.jsonl.log."""
        self.builds({"llama-vulkan": ["llama", "qwen3"], "llama-next-vulkan": ["llama", "nemo-moe"]})
        reference = self.gguf("nano.gguf", arch="nemo-moe")
        hashed = []
        self.patch(phases, "hash_files", lambda paths, note=print: hashed.append(paths) or self.hash_files(paths, note))
        self.refused(r"llama-vulkan's build does not read the architecture nemo-moe \(it lists 2 architectures\): llama-next-vulkan reads it, run the duel with `--engine llama-next-vulkan`",
                     reference=reference, candidates={"a": self.gguf("na.gguf", arch="nemo-moe")})
        self.assertEqual(hashed, [])
        self.plan_duel(reference=reference, candidates={"a": self.gguf("nb.gguf", arch="nemo-moe")}, engine="llama-next-vulkan")  # the engine that reads it plans
        self.assertEqual(len(hashed), 1)

    def test_an_architecture_that_no_engine_lists_is_refused_with_no_engine_to_suggest_and_a_build_with_no_list_says_nothing(self):
        self.builds({"llama-vulkan": ["llama"], "llama-next-vulkan": None})
        self.refused(r"llama-vulkan's build does not read the architecture odd \(it lists 1 architectures\); no llama.cpp engine of this machine lists it",
                     reference=self.gguf("odd.gguf", arch="odd"), candidates={"a": self.gguf("odd2.gguf", arch="odd")})
        self.plan_duel(reference=self.gguf("odd3.gguf", arch="odd"), candidates={"a": self.gguf("odd4.gguf", arch="odd")}, engine="llama-next-vulkan")  # no list: found out by starting it

    def test_engine_option_is_the_words_a_duel_line_adds_for_a_file_the_default_engine_cannot_read(self):
        self.builds({"llama-vulkan": ["llama"], "llama-next-vulkan": ["llama", "nemo-moe"], "llama-next-hip": ["nemo-moe"]})
        self.assertEqual(duel.engine_option(self.cfg, "nemo-moe"), " --engine llama-next-vulkan")  # the first of them in their order
        self.assertEqual(duel.engine_option(self.cfg, "llama"), "")  # the default reads it
        self.assertEqual(duel.engine_option(self.cfg, "odd"), "")  # none does: the plan says so
        self.assertEqual(duel.engine_option(self.cfg, None), "")
        self.assertEqual(duel.engine_option({"llama": {}}, "nemo-moe"), "")  # no build at all
        self.assertEqual(duel.engine_option({}, "nemo-moe"), "")

    def test_a_duel_on_a_llama_next_engine_is_scored_by_the_ref_tool_of_its_own_family_and_asked_its_own_server(self):
        self.cfg["llama"]["llama-next-vulkan"]["server_bin"] = self.cfg["llama"]["llama-vulkan"]["server_bin"]
        missing = os.path.join(self.work, "no-next-tool")
        self.patch(numerics, "REF_TOOL", {**numerics.REF_TOOL, "llama-next-vulkan": missing})
        self.refused(r"no-next-tool is missing: rebuild it: scripts/build-ref-tool\.sh llama-next vulkan$", engine="llama-next-vulkan")
        self.patch(numerics, "REF_TOOL", {**numerics.REF_TOOL, "llama-next-vulkan": self.tool})
        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.0, "b": 0.5})
        self.plan_duel(candidates=candidates, engine="llama-next-vulkan")
        self.assertEqual(read_json(self.duel_dir("PLAN.json"))["engine"], "llama-next-vulkan")
        self.run_duel()
        self.assertTrue(os.path.isfile(self.duel_dir("DUEL.md")))
        argv = duel.server_argv(self.cfg, "llama-next-vulkan", self.reference)
        self.assertEqual((argv[0], argv[argv.index("--port") + 1]), (self.cfg["llama"]["llama-next-vulkan"]["server_bin"], str(self.cfg["llama"]["llama-next-vulkan"]["port_base"])))

    def test_a_prompt_whose_frozen_hash_is_wrong_is_refused(self):
        copy = os.path.join(self.work, "prompts")
        shutil.copytree(workloads.PROMPT_DIR, copy)
        with open(os.path.join(copy, "quick.txt"), "a", encoding="utf-8") as stream:
            stream.write("changed")
        with mock.patch.object(workloads, "PROMPT_DIR", copy):
            self.refused("quick.txt")


# ------------------------------------------------------------------ the run

class RunTest(DuelBase):
    def test_a_file_against_itself_scores_zero(self):
        doc = self.full_duel(candidates={"same": self.reference}, shifts={"same": 0.0})
        self.assertEqual(doc["candidates"]["same"]["all"]["mean"], 0.0)
        self.assertEqual(doc["candidates"]["same"]["all"]["top1"], 100.0)
        self.assertEqual(doc["candidates"]["same"]["all"]["flips"], 0)
        self.assertEqual(doc["candidates"]["same"]["mean_interval"], [0.0, 0.0])
        self.assertEqual(doc["pairs"], {})

    def test_a_full_duel_writes_groups_and_pairs_and_resumes_from_its_files(self):
        candidates = self.two_candidates()
        doc = self.full_duel(candidates=candidates, shifts={"a": 0.1, "b": 0.4})
        self.assertIn("italiano", doc["candidates"]["a"]["groups"])
        self.assertLess(doc["pairs"]["a vs b"]["high"], 0)  # a is closer to the reference than b
        calls = self.fake_calls()
        self.rerun()  # every output exists: no ref_tool call
        self.assertEqual(self.fake_calls(), calls)

    def test_the_document_has_the_reference_each_candidates_summary_interval_and_groups_and_each_pair(self):
        candidates = self.two_candidates()
        doc = self.full_duel(candidates=candidates, shifts={"a": 0.1, "b": 0.4})
        self.assertEqual(sorted(doc), ["candidates", "largest_set_bytes", "mem_available_bytes", "mem_total_bytes", "pairs", "reference", "reference_from", "thinking"])
        self.assertIsNone(doc["reference_from"])  # made here
        self.assertEqual(doc["reference"], {"path": self.reference, "size": os.path.getsize(self.reference), "parts": [self.record(self.reference)]})
        self.assertEqual(list(doc["candidates"]), ["a", "b"])
        for label, path in candidates.items():
            entry = doc["candidates"][label]
            self.assertEqual(sorted(entry), ["all", "answer", "groups", "mean_interval", "parts", "size"])
            self.assertEqual(entry["size"], os.path.getsize(path))
            self.assertEqual(entry["parts"], [self.record(path)])
            self.assertEqual(sorted(entry["all"]), ["first", "flips", "max", "mean", "median", "n", "outside_mass", "p95", "ref_outside_mass", "target_lp_change", "top1"])
            self.assertEqual(entry["all"]["n"], len(FEW_PROMPTS) * 63)  # the rule's 64 tokens: 63 continuation positions each
            low, high = entry["mean_interval"]
            self.assertLessEqual(low, entry["all"]["mean"])
            self.assertLessEqual(entry["all"]["mean"], high)
            self.assertEqual(list(entry["groups"]), ["quick", "italiano", "code", "math", "u2", "u5"])
            self.assertEqual({group: summary["n"] for group, summary in entry["groups"].items()}, {group: 63 for group in entry["groups"]})
        self.assertEqual(list(doc["pairs"]), ["a vs b"])
        self.assertEqual(sorted(doc["pairs"]["a vs b"]), ["high", "low", "mean"])

    def test_the_numbers_are_the_kl_modules_over_the_reference_and_each_candidates_rows(self):
        candidates = {"a": self.gguf("a.gguf")}
        doc = self.full_duel(candidates=candidates, shifts={"a": 0.2}, rules_=FAST_RULES)
        ids = [json.loads(line) for line in slurp(self.duel_dir("ids.jsonl")).splitlines()]
        points = kl.positions(kl.read_rows(self.duel_dir("ref.tsv")), kl.read_rows(self.duel_dir("cand-a.tsv")), {row["name"]: len(row["ids"]) for row in ids}, 1.0, 20)
        self.assertEqual(doc["candidates"]["a"]["all"], kl.summary(points))
        continuation = [point for point in points if not point["first"]]
        self.assertEqual(doc["candidates"]["a"]["mean_interval"], list(kl.bootstrap(continuation, kl.mean_of, 40, 7)))
        by_group = {"italiano": [point for point in points if point["name"] == "italiano"], "u2": [point for point in points if point["name"].startswith("u2_")]}
        for group, wanted in by_group.items():
            self.assertEqual(doc["candidates"]["a"]["groups"][group], kl.summary(wanted))

    def test_the_further_a_file_is_from_the_reference_the_worse_every_number(self):
        candidates = {label: self.gguf("%s.gguf" % label) for label in ("near", "mid", "far")}
        doc = self.full_duel(candidates=candidates, shifts={"near": 0.05, "mid": 0.2, "far": 0.6})["candidates"]
        means = [doc[label]["all"]["mean"] for label in ("near", "mid", "far")]
        self.assertEqual(means, sorted(means))
        self.assertGreater(means[0], 0.0)
        self.assertGreaterEqual(doc["near"]["all"]["top1"], doc["far"]["all"]["top1"])
        self.assertLessEqual(doc["near"]["all"]["p95"], doc["far"]["all"]["p95"])

    def test_every_pair_of_candidates_in_the_order_given_has_its_interval(self):
        candidates = {label: self.gguf("%s.gguf" % label) for label in ("a", "b", "c")}
        doc = self.full_duel(candidates=candidates, shifts={"a": 0.05, "b": 0.2, "c": 0.6})
        self.assertEqual(list(doc["pairs"]), ["a vs b", "a vs c", "b vs c"])
        for pair, found in doc["pairs"].items():
            self.assertLess(found["high"], 0, pair)  # each is closer to the reference than the one after it

    def test_two_candidates_that_are_one_file_are_not_told_apart(self):
        same = self.gguf("same.gguf")
        doc = self.full_duel(candidates={"a": same, "b": same}, shifts={"a": 0.2, "b": 0.2})
        self.assertEqual(doc["pairs"]["a vs b"], {"mean": 0.0, "low": 0.0, "high": 0.0})

    def test_the_files_of_the_run(self):
        self.full_duel(candidates=self.two_candidates(), shifts={"a": 0.1, "b": 0.4})
        for name in ("ids.jsonl", "gen-in.tsv", "ref-gen.tsv", "score-in.tsv", "ref.tsv", "cand-a.tsv", "cand-b.tsv", "DUEL.json", "DUEL.md", "PLAN.json",
                     "ids.jsonl.log", "ref.tsv.log", "cand-a.tsv.log", "cand-b.tsv.log"):
            self.assertTrue(os.path.exists(self.duel_dir(name)), name)
        self.assertFalse([name for name in os.listdir(self.duel_dir()) if name.endswith(".part")])
        self.assertEqual(self.kinds(), [("cpu", "gen"), ("cpu", "score"), ("cpu", "score"), ("cpu", "score")])

    def test_no_run_uses_a_gpu_and_every_one_has_the_variables_that_hide_them(self):
        self.full_duel(candidates=self.two_candidates(), shifts={"a": 0.1, "b": 0.4})
        calls = self.fake_calls()
        self.assertEqual(len(calls), 4)
        for call in calls:
            self.assertEqual(self.option(call, "--dev"), "cpu")
            self.assertEqual({name: call["env"][name] for name in CPU_VALUES}, CPU_VALUES)
            self.assertNotIn("--topk", call["args"])  # every row lists 64 ids
            self.assertNotIn("--gpu-match", call["args"])
        self.assertEqual(read_log_lines(self.duel_dir("ids.jsonl.log"), "CPUENV"), [CPU_VALUES])

    def test_each_run_is_its_own_file_on_the_references_text_and_the_candidates_are_scored_not_generated(self):
        candidates = self.two_candidates()
        self.full_duel(candidates=candidates, shifts={"a": 0.1, "b": 0.4})
        gen, ref, a, b = self.fake_calls()
        self.assertEqual([(self.option(call, "--model"), self.option(call, "--mode"), self.option(call, "--in")) for call in (gen, ref, a, b)],
                         [(self.reference, "gen", self.duel_dir("gen-in.tsv")), (self.reference, "score", self.duel_dir("score-in.tsv")),
                          (candidates["a"], "score", self.duel_dir("score-in.tsv")), (candidates["b"], "score", self.duel_dir("score-in.tsv"))])
        self.assertEqual([self.option(call, "--out") for call in (gen, ref, a, b)],
                         [self.duel_dir(name + ".part") for name in ("ref-gen.tsv", "ref.tsv", "cand-a.tsv", "cand-b.tsv")])

    def test_a_split_candidate_is_run_by_its_first_part_and_its_size_is_the_sum_of_its_parts(self):
        parts = self.split("big", parts=3)
        doc = self.full_duel(candidates={"big": parts[0]}, shifts={"big": 0.1})
        self.assertEqual(self.option(self.fake_calls()[2], "--model"), parts[0])
        self.assertEqual(doc["candidates"]["big"]["size"], sum(os.path.getsize(part) for part in parts))

    def test_a_plan_made_before_a_key_of_the_rules_existed_runs_under_its_default(self):
        """The review of 2026-12-19 (M5): `rules.validate(doc["rules"])` refused a plan that lacked `request_stall_s`, where a series frozen without it is resumed under 600 s."""
        candidates = {"a": self.gguf("a.gguf")}
        self.shifts(candidates, {"a": 0.1})
        self.plan_duel(candidates=candidates)
        path = self.duel_dir("PLAN.json")
        doc = read_json(path)
        del doc["rules"]["request_stall_s"], doc["rules"]["max_start_failures"]
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(doc, stream)
        self.assertEqual(sorted(self.run_duel()["candidates"]), ["a"])

    def test_a_split_reference_is_run_by_its_first_part(self):
        parts = self.split("ref", parts=2)
        self.reference = parts[0]
        doc = self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": 0.1})
        self.assertEqual({self.option(call, "--model") for call in self.fake_calls()[:2]}, {parts[0]})
        self.assertEqual(doc["reference"], {"path": parts[0], "size": sum(os.path.getsize(part) for part in parts), "parts": [self.record(part) for part in parts]})

    def test_ids_json_has_the_prompts_ids_and_the_references_continuation_of_the_rules_length(self):
        self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": 0.1})
        rows = [json.loads(line) for line in slurp(self.duel_dir("ids.jsonl")).splitlines()]
        self.assertEqual([row["file"] for row in rows], list(FEW_PROMPTS))
        self.assertTrue(all(len(row["cont"]) == 64 for row in rows))

    def test_the_ids_server_is_the_references_on_the_cpu_only(self):
        self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": 0.1})
        (argv,) = read_log_lines(self.duel_dir("ids.jsonl.log"), "ARGV")
        self.assertEqual(argv[argv.index("--model") + 1], self.reference)
        self.assertEqual(argv[-10:], ["--device", "none", "-ngl", "0", "--no-repack", "--no-warmup", "-c", "8192", "-cram", "0"])  # no prompt cache: the prompts never repeat
        self.assertEqual(argv[argv.index("-np") + 1], "1")
        self.assertIn("--jinja", argv)
        self.assertNotIn(os.path.join(self.models, "a.gguf"), argv)  # the candidates are not loaded by the server: the vocabulary is the same
        self.assertFalse(listening(int(argv[argv.index("--port") + 1])))  # stopped by its group

    def test_the_whole_run_is_one_hold(self):
        entered = self.hold_spy()
        self.full_duel(candidates=self.two_candidates(), shifts={"a": 0.1, "b": 0.4})
        self.assertEqual(entered, [("in", 0, False), ("out", 4, True)])  # before the ids server, after the last candidate
        self.assertTrue(self.lock_is_free())

    LOST = "the launcher holds no GPU reservation for this command any more (test)"

    def lose_after(self, calls: int) -> list:
        """Patch `series.gpu_hold` to yield a `launcher.Hold` that the tool marks lost once it has made `calls` calls, as the renewal thread does when the launcher answers a
        renewal that it holds no such reservation; patches `numerics.run_ref_tool` for it. Returns the holds."""
        holds = []
        real_hold, real_run = series.gpu_hold, numerics.run_ref_tool

        @contextlib.contextmanager
        def holding(*args, **kwargs):
            with real_hold(*args, **kwargs):
                holds.append(launcher.Hold("r1"))
                yield holds[-1]

        def run_ref_tool(*args, **kwargs):
            out = real_run(*args, **kwargs)
            if len(self.fake_calls()) == calls:
                holds[0].why = self.LOST
                holds[0].lost.set()
            return out

        for patch in (mock.patch.object(series, "gpu_hold", holding), mock.patch.object(numerics, "run_ref_tool", run_ref_tool)):
            patch.start()
            self.addCleanup(patch.stop)
        return holds

    def test_a_reservation_lost_between_the_steps_of_the_reference_stops_the_duel_and_the_next_run_goes_on_from_the_files(self):
        """The hold of a duel is for the RAM: a model that the launcher loads after it dropped the reservation takes it back, under a reference of 60 GB on the CPU."""
        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.1, "b": 0.4})
        self.plan_duel(candidates=candidates)
        self.lose_after(1)  # the continuations are made; the distributions are not
        with self.assertRaises(launcher.LauncherError) as raised:
            self.run_duel()
        self.assertEqual((raised.exception.status, raised.exception.code), (409, "reservation_lost"))
        self.assertIn(self.LOST, str(raised.exception))
        self.assertEqual(self.kinds(), [("cpu", "gen")])
        self.assertFalse(os.path.exists(self.duel_dir("ref.tsv")))
        self.assertFalse(os.path.exists(self.duel_dir("DUEL.json")))
        self.run_duel()  # the next run takes a new hold... of the real function, as the patch only loses the first
        self.assertEqual(len(self.fake_calls()), 4)

    def test_a_reservation_lost_between_two_candidates_stops_before_the_next_one(self):
        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.1, "b": 0.4})
        self.plan_duel(candidates=candidates)
        self.lose_after(3)  # the reference's two calls and candidate a
        with self.assertRaises(launcher.LauncherError):
            self.run_duel()
        self.assertTrue(os.path.exists(self.duel_dir("cand-a.tsv")))
        self.assertFalse(os.path.exists(self.duel_dir("cand-b.tsv")))
        self.assertEqual(len(self.fake_calls()), 3)

    def test_the_hold_is_for_the_ram_and_says_so_in_the_log(self):
        self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": 0.1})
        self.assertTrue(any("no step uses the GPU" in note and "RAM" in note for note in self.notes), self.notes)

    def test_nothing_is_held_when_every_file_exists_and_only_a_missing_candidate_takes_the_hold(self):
        entered = self.hold_spy()
        self.full_duel(candidates=self.two_candidates(), shifts={"a": 0.1, "b": 0.4})
        self.assertEqual(len(entered), 2)
        self.rerun()
        self.assertEqual(len(entered), 2)  # the report is made from the files, with the machine left alone
        os.unlink(self.duel_dir("cand-b.tsv"))
        self.rerun()
        self.assertEqual(entered[2:], [("in", 4, True), ("out", 5, True)])
        self.assertEqual(self.kinds()[-1], ("cpu", "score"))
        self.assertEqual(self.option(self.fake_calls()[-1], "--model"), self.two_candidates()["b"])

    def test_the_report_is_made_again_from_the_files_at_every_run(self):
        self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": 0.1})
        os.unlink(self.duel_dir("DUEL.json"))
        os.unlink(self.duel_dir("DUEL.md"))
        self.rerun()
        self.assertTrue(os.path.exists(self.duel_dir("DUEL.json")) and os.path.exists(self.duel_dir("DUEL.md")))

    def test_a_step_that_failed_is_made_again_and_the_files_before_it_are_kept(self):
        self.shifts({"a": self.gguf("a.gguf")}, {"a": 0.1})
        self.plan_duel(candidates={"a": self.gguf("a.gguf")})
        os.environ["FAKE_FAIL"] = "gen"
        with self.assertRaisesRegex(numerics.NumericsError, r"ref_tool exited with code 6 \(a decode failed\): .*ref-gen\.tsv\.log"):
            self.run_duel()
        self.assertTrue(os.path.exists(self.duel_dir("ids.jsonl")))
        self.assertFalse(os.path.exists(self.duel_dir("ref-gen.tsv")))
        self.assertTrue(self.lock_is_free())  # the hold was let go
        made = os.stat(self.duel_dir("ids.jsonl.log")).st_mtime_ns
        del os.environ["FAKE_FAIL"]
        self.run_duel()
        self.assertEqual(os.stat(self.duel_dir("ids.jsonl.log")).st_mtime_ns, made)  # the ids server was not started again
        self.assertTrue(os.path.exists(self.duel_dir("DUEL.json")))

    def test_an_empty_continuation_of_the_reference_is_refused_naming_the_prompt(self):
        self.plan_duel()
        os.environ["FAKE_EMPTY_GEN"] = "math"
        with self.assertRaisesRegex(numerics.NumericsError, r"math\.txt: the reference wrote an empty continuation \(the model ended at once\), so there is no "
                                                             r"position to score"):
            self.run_duel()
        self.assertFalse(os.path.exists(self.duel_dir("DUEL.json")))

    def test_ids_that_the_server_does_not_read_alike_stop_the_run_before_any_ref_tool(self):
        self.use_server("--prompt-offset", "1")
        self.plan_duel()
        with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt: \d+ ids from /tokenize, the server reads \d+ tokens for the same chat request"):
            self.run_duel()
        self.assertEqual(self.fake_calls(), [])

    def test_a_prompt_too_long_for_ref_tools_context_is_refused(self):
        self.plan_duel()
        with mock.patch.object(numerics, "REF_CONTEXT", 40):
            with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt: \d+ tokens and a continuation of 64 do not fit ref_tool's context of 40"):
                self.run_duel()


class RulesReachTheCodeTest(DuelBase):
    """The frozen rules decide what the run asks of ref_tool and of the arithmetic."""

    RULES = {"kl": {"bootstrap": 40, "continuation_tokens": 8, "topk": 5, "seed": 3, "flip_margin_nats": 0.5}}

    def test_continuation_tokens_is_the_n_gen_of_the_reference_and_topk_is_the_k_of_the_points(self):
        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.1, "b": 0.4})
        self.plan_duel(candidates=candidates, rules_=self.RULES)
        with mock.patch.object(kl, "positions", wraps=kl.positions) as spy:
            self.run_duel()
        self.assertEqual(len(spy.call_args_list), 2)
        for call in spy.call_args_list:
            self.assertEqual((call.args[3], call.args[4]), (0.5, 5))  # the margin of a confident flip, then the ids KL20 looks at
        self.assertEqual({line.split("\t")[1] for line in slurp(self.duel_dir("gen-in.tsv")).splitlines()}, {"8"})
        self.assertEqual({len(json.loads(line)["cont"]) for line in slurp(self.duel_dir("ids.jsonl")).splitlines()}, {8})
        self.assertEqual(read_json(self.duel_dir("DUEL.json"))["candidates"]["a"]["all"]["n"], len(FEW_PROMPTS) * 7)

    def test_the_bootstrap_size_and_seed_are_the_rules_in_the_interval_and_in_every_pair(self):
        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.1, "b": 0.4})
        self.plan_duel(candidates=candidates, rules_=self.RULES)
        with mock.patch.object(kl, "bootstrap", wraps=kl.bootstrap) as boot, mock.patch.object(kl, "paired", wraps=kl.paired) as paired:
            self.run_duel()
        self.assertEqual([(call.args[2], call.args[3]) for call in boot.call_args_list], [(40, 3), (40, 3)])
        self.assertEqual([(call.args[2], call.args[3]) for call in paired.call_args_list], [(40, 3)])

    def test_the_default_rules_are_the_ones_of_the_kl_gate(self):
        self.plan_duel(rules_={})
        doc = read_json(self.duel_dir("PLAN.json"))
        self.assertEqual(doc["rules"]["kl"], rules.DEFAULTS["kl"])
        self.assertEqual(doc["rules"]["guard"], {"mem_available_min_gib": 3.0, "swap_in_max_mib_s": 256, "swap_in_window_s": 15, "swap_in_mem_gib": 6.0})

    def test_a_guard_is_made_for_the_ids_server_and_every_ref_tool_run_from_the_rules_numbers(self):
        made = []

        class Spy(gate.Guard):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                made.append(self)

        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.1, "b": 0.4})
        self.plan_duel(candidates=candidates, rules_={"kl": {"bootstrap": 40}, "guard": {"mem_available_min_gib": 5.0, "swap_in_max_mib_s": 48, "swap_in_window_s": 20, "swap_in_mem_gib": 7.0}})
        with mock.patch.object(gate, "Guard", Spy):
            self.run_duel()
        self.assertEqual(len(made), 5)  # the ids server, the reference's two runs and the two candidates
        self.assertEqual({(guard.mem_min_gib, guard.swap_in_max_mib_s, guard.swap_in_window_s, guard.swap_in_mem_gib, guard.root) for guard in made},
                         {(5.0, 48, 20, 7.0, self.root)})
        self.assertEqual(self.guard_threads(), [])

    def test_a_memory_that_falls_during_a_step_stops_it_by_the_guard_and_nothing_of_it_is_written(self):
        self.plan_duel()
        real = numerics.make_ids

        def starved(*args, **kwargs):
            self.write_meminfo(avail_kb=1 << 20)  # 1 GiB: below the rules' 3, after the run began
            return real(*args, **kwargs)

        with mock.patch.object(numerics, "make_ids", starved):
            with self.assertRaisesRegex(numerics.NumericsError, r"ids\.jsonl: stopped by the memory guard: MemAvailable 1\.00 GiB is below 3\.00 GiB"):
                self.run_duel()
        self.assertFalse(os.path.exists(self.duel_dir("ids.jsonl")))
        self.assertEqual(self.fake_calls(), [])
        self.assertTrue(self.lock_is_free())


class MemoryTest(DuelBase):
    """`ref_tool` reads a model through mmap (its `--dev cpu` load mode is `mmap`): the pages are page cache, which the kernel evicts and reads again, and they never go to
    swap. A model that is larger than the RAM therefore costs disk reads and is never refused for its size. Inside the hold the run says the largest model of the steps still
    to make, MemAvailable and MemTotal, and records them; the memory guard of the rules watches every step and is the one that stops."""

    def duel_of(self, reference_gib: float, candidate_gib: float) -> None:
        self.reference = self.gguf("reference.gguf", gib=reference_gib)
        self.plan_duel(candidates={"a": self.gguf("a.gguf", gib=candidate_gib)})

    def available(self, gib: float) -> None:
        self.write_meminfo(avail_kb=int(gib * (1 << 20)))  # MemTotal is the fake machine's 65536000 kB, 62.5 GiB

    def memory_lines(self) -> list:
        return [note for note in self.notes if note.startswith("duel: the largest model to run")]

    def line(self, path: str, size_gib: float, files: str, available_gib: float, mmap: bool) -> str:
        found = "duel: the largest model to run is %s (%.1f GiB in %s); MemAvailable is %.1f GiB, MemTotal 62.5 GiB, with the launcher's model stopped" % (
            path, size_gib, files, available_gib)
        return found + "; " + duel.MMAP_NOTE if mmap else found

    def test_a_model_larger_than_the_available_memory_is_not_refused_and_one_line_says_it_is_read_through_mmap(self):
        self.duel_of(10, 2)
        self.available(8)  # the reference is larger than MemAvailable and, with the guard's 3 GiB, than 8 GiB
        entered = self.hold_spy()
        self.run_duel()
        self.assertEqual([entered[0][0], entered[-1][0]], ["in", "out"])
        self.assertTrue(os.path.exists(self.duel_dir("DUEL.json")))
        self.assertEqual(self.memory_lines(), [self.line(self.reference, 10.0, "1 file", 8.0, mmap=True)])
        self.assertEqual(duel.MMAP_NOTE, "read through mmap: the pages beyond the RAM are read again from the disk, which is slower, not unsafe; the memory guard watches "
                                         "MemAvailable and the swap-ins")
        self.assertTrue(self.lock_is_free())

    def test_the_line_is_said_inside_the_hold_before_the_first_step(self):
        self.duel_of(1, 1)
        said = []
        real = series.gpu_hold

        @contextlib.contextmanager
        def spy(*args, **kwargs):
            with real(*args, **kwargs):
                said.append(("in", len(self.memory_lines()), len(self.fake_calls())))
                yield
                said.append(("out", len(self.memory_lines()), len(self.fake_calls())))

        with mock.patch.object(series, "gpu_hold", spy):
            self.run_duel()
        self.assertEqual(said, [("in", 0, 0), ("out", 1, 3)])

    def test_a_model_that_fits_is_read_the_same_way_and_the_line_has_no_mmap_sentence(self):
        self.duel_of(2, 1)
        self.available(20)
        self.run_duel()
        self.assertEqual(self.memory_lines(), [self.line(self.reference, 2.0, "1 file", 20.0, mmap=False)])
        self.assertNotIn("mmap", self.memory_lines()[0])

    def test_a_model_larger_than_the_whole_memory_is_planned_and_run_like_any_other(self):
        self.duel_of(70, 2)  # the real Qwen4 Q8 pair is 58 GiB with its n-gram shard, and this machine has 59.9 GiB: larger than the fake's 62.5 is the same case
        self.available(20)
        self.run_duel()
        (line,) = self.memory_lines()
        self.assertIn("(70.0 GiB in 1 file); MemAvailable is 20.0 GiB, MemTotal 62.5 GiB", line)
        self.assertTrue(line.endswith(duel.MMAP_NOTE))
        self.assertTrue(os.path.exists(self.duel_dir("DUEL.json")))

    def test_every_part_of_a_split_model_counts_and_a_candidate_may_be_the_largest(self):
        self.reference = self.gguf("reference.gguf", gib=1)
        parts = self.split("big", parts=2, gib=6)
        fixtures.write_gguf(parts[1], {"split.no": 1, "split.count": 2}, [("blk.2.weight", (64, int(5 * GIB * 32 / 34 / 64)), "Q8_0")])
        self.plan_duel(candidates={"big": parts[0]})
        self.available(10)
        self.run_duel()
        self.assertEqual(self.memory_lines(), [self.line(parts[0], 11.0, "2 files", 10.0, mmap=True)])

    def test_the_facts_of_the_run_are_in_duel_json_and_in_memory_json_under_the_names_the_reference_gives(self):
        self.duel_of(10, 2)
        self.available(8)
        self.run_duel()
        wanted = {"largest_set_bytes": os.path.getsize(self.reference), "mem_available_bytes": 8 * GIB, "mem_total_bytes": 65536000 * 1024}
        doc = read_json(self.duel_dir("DUEL.json"))
        self.assertEqual({key: doc[key] for key in wanted}, wanted)
        self.assertEqual(read_json(self.duel_dir("MEMORY.json")), wanted)

    def test_a_run_that_makes_steps_measures_again_and_a_report_only_run_keeps_the_last_measure(self):
        self.duel_of(10, 2)
        self.available(40)
        self.run_duel()
        os.unlink(self.duel_dir("cand-a.tsv"))
        self.available(5.5)  # the candidate is the only step left: it is the largest of the steps still to make, and the reference's 10 GiB is not read
        self.run_duel()
        candidate = os.path.join(self.models, "a.gguf")
        self.assertEqual(self.option(self.fake_calls()[-1], "--model"), candidate)
        self.assertEqual(self.memory_lines()[-1], self.line(candidate, os.path.getsize(candidate) / GIB, "1 file", 5.5, mmap=False))
        wanted = {"largest_set_bytes": os.path.getsize(candidate), "mem_available_bytes": int(5.5 * GIB), "mem_total_bytes": 65536000 * 1024}
        self.assertEqual({key: read_json(self.duel_dir("DUEL.json"))[key] for key in wanted}, wanted)
        lines = len(self.memory_lines())
        self.available(50)  # nothing is made: no hold, no new line, and the report still says what the run that made the last step saw
        self.run_duel()
        self.assertEqual(len(self.memory_lines()), lines)
        self.assertEqual({key: read_json(self.duel_dir("DUEL.json"))[key] for key in wanted}, wanted)

    def test_the_report_says_it_in_words_too(self):
        self.duel_of(10, 2)
        self.available(8)
        self.run_duel()
        text = slurp(self.duel_dir("DUEL.md"))
        self.assertIn("The largest model the run read was 10.0 GiB, with MemAvailable 8.0 GiB of MemTotal 62.5 GiB inside the hold", text)
        self.assertIn(duel.MMAP_NOTE, text)

    def test_the_memory_guard_still_stops_a_step_whatever_the_size_of_the_model(self):
        self.duel_of(10, 2)
        self.available(2)  # below the guard's 3 GiB at its first sample: the size was never the reason, the guard is
        with self.assertRaisesRegex(numerics.NumericsError, r"ids\.jsonl: stopped by the memory guard: MemAvailable 2\.00 GiB is below 3\.00 GiB"):
            self.run_duel()
        self.assertEqual(len(self.memory_lines()), 1)
        self.assertFalse(os.path.exists(self.duel_dir("ids.jsonl")))
        self.assertFalse(os.path.exists(self.duel_dir("DUEL.json")))
        self.assertEqual(self.fake_calls(), [])
        self.assertTrue(self.lock_is_free())
        self.available(20)  # the next run makes the step again
        self.run_duel()
        self.assertTrue(os.path.exists(self.duel_dir("DUEL.json")))


class RunRefusalTest(DuelBase):
    def test_a_run_without_a_plan_says_how_to_make_one(self):
        with self.assertRaisesRegex(duel.DuelError, r"no duel d1: `scripts/overgear duel d1 --reference <gguf> --candidate <label>=<gguf>` makes it"):
            self.run_duel()

    def test_a_file_that_is_gone_or_changed_since_the_plan_is_refused_before_anything_runs(self):
        candidate = self.gguf("a.gguf")
        self.plan_duel(candidates={"a": candidate})
        with open(candidate, "r+b") as stream:
            stream.truncate(os.path.getsize(candidate) + 100)
        with self.assertRaisesRegex(duel.DuelError, r"a: .*a\.gguf changed since the plan was made \(size \d+ -> \d+, mtime_ns \d+ -> \d+\)"):
            self.run_duel()
        os.unlink(candidate)
        with self.assertRaisesRegex(duel.DuelError, r"a: .*a\.gguf cannot be read, it was in the plan"):
            self.run_duel()
        self.assertEqual(self.fake_calls(), [])
        self.assertFalse(os.path.exists(self.duel_dir("ids.jsonl")))

    def test_a_file_replaced_by_another_of_the_same_size_is_refused_naming_it(self):
        candidate = self.gguf("a.gguf")
        self.plan_duel(candidates={"a": candidate})
        self.rewrite_with_the_same_size(candidate)
        with self.assertRaisesRegex(duel.DuelError, r"^a: %s changed since the plan was made \((size (\d+) -> \2), mtime_ns \d+ -> \d+\)$" % re.escape(candidate)):
            self.run_duel()
        self.assertEqual(self.fake_calls(), [])
        self.assertFalse(os.path.exists(self.duel_dir("ids.jsonl")))

    def test_only_a_changed_modification_time_is_enough_and_the_same_one_is_not_a_change(self):
        candidate = self.gguf("a.gguf")
        self.plan_duel(candidates={"a": candidate})
        status = os.stat(candidate)
        os.utime(candidate, ns=(status.st_atime_ns, status.st_mtime_ns))  # touched with the time it had: nothing changed
        self.run_duel()
        os.utime(candidate, ns=(status.st_atime_ns, status.st_mtime_ns + 1))
        with self.assertRaisesRegex(duel.DuelError, r"a: .*a\.gguf changed since the plan was made"):
            self.run_duel()

    def test_the_part_that_changed_is_the_one_named_and_the_reference_is_checked_too(self):
        parts = self.split("big", parts=3)
        self.plan_duel(candidates={"big": parts[0]})
        self.rewrite_with_the_same_size(parts[2])
        with self.assertRaisesRegex(duel.DuelError, r"^big: %s changed since the plan was made" % re.escape(parts[2])):
            self.run_duel()
        self.forget_the_plan()
        self.plan_duel()
        self.rewrite_with_the_same_size(self.reference)
        with self.assertRaisesRegex(duel.DuelError, r"^reference: %s changed since the plan was made" % re.escape(self.reference)):
            self.run_duel()

    def test_a_reference_that_changed_since_the_plan_is_refused_too(self):
        self.plan_duel()
        with open(self.reference, "r+b") as stream:
            stream.truncate(os.path.getsize(self.reference) + 100)
        with self.assertRaisesRegex(duel.DuelError, r"reference: .*reference\.gguf changed since the plan was made"):
            self.run_duel()
        self.assertEqual(self.fake_calls(), [])

    def test_a_part_that_is_gone_since_the_plan_is_refused(self):
        parts = self.split("big", parts=2)
        self.plan_duel(candidates={"big": parts[0]})
        os.unlink(parts[1])
        with self.assertRaisesRegex(duel.DuelError, r"big-00002-of-00002\.gguf cannot be read, it was in the plan"):
            self.run_duel()

    def test_a_ref_tool_that_went_stale_after_the_plan_is_refused_at_the_run(self):
        self.plan_duel()
        later = time.time() + 100
        os.utime(self.library, (later, later))
        with self.assertRaisesRegex(numerics.NumericsError, "rebuild it: scripts/build-ref-tool.sh llama vulkan"):
            self.run_duel()
        self.assertEqual(self.fake_calls(), [])

    def test_a_prompt_that_changed_since_the_plan_is_refused(self):
        self.plan_duel()
        copy = os.path.join(self.work, "prompts")
        shutil.copytree(workloads.PROMPT_DIR, copy)
        with open(os.path.join(copy, "quick.txt"), "a", encoding="utf-8") as stream:
            stream.write("changed")
        with mock.patch.object(workloads, "PROMPT_DIR", copy):
            with self.assertRaisesRegex(numerics.NumericsError, r"quick\.txt changed since the plan was made"):
                self.run_duel()
        self.assertEqual(self.fake_calls(), [])

    def test_the_model_that_drives_the_job_is_refused_before_the_hold_and_every_step(self):
        candidate = self.gguf("a.gguf")
        self.plan_duel(candidates={"a": candidate})
        entered = self.hold_spy()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.register(candidate)}):
            with self.assertRaisesRegex(handoff.HandoffError, "the model that drives you"):
                self.run_duel()
        self.assertEqual((entered, self.fake_calls(), os.path.exists(self.duel_dir("ids.jsonl"))), ([], [], False))

    def test_a_plan_whose_rules_are_not_the_rules_is_refused(self):
        self.plan_duel()
        doc = read_json(self.duel_dir("PLAN.json"))
        doc["rules"]["kl"]["topk_typo"] = 20  # a key that is no rule is refused; one that is missing is the default's (`rules.fill`)
        with open(self.duel_dir("PLAN.json"), "w", encoding="utf-8") as stream:
            json.dump(doc, stream)
        with self.assertRaisesRegex(rules.RulesError, "unknown rules key kl.topk_typo"):
            self.run_duel()
        self.assertEqual(self.fake_calls(), [])


# ------------------------------------------------------------------ the report

class ReportTest(DuelBase):
    def report(self, **kwargs) -> str:
        candidates = {"a": self.gguf("a.gguf", gib=0.4), "b": self.gguf("b.gguf", gib=1.5)}
        self.full_duel(candidates=candidates, shifts={"a": 0.1, "b": 0.4}, **kwargs)
        return slurp(self.duel_dir("DUEL.md"))

    def test_one_row_for_each_candidate_with_size_in_gb_the_mean_with_its_interval_the_p95_top1_and_flips(self):
        text = self.report()
        doc = read_json(self.duel_dir("DUEL.json"))
        for label, gb in (("a", 0.4), ("b", 1.5)):
            entry = doc["candidates"][label]
            low, high = entry["mean_interval"]
            row = re.search(r"^\| %s \| ([^|]*) \| ([^|]*) \| ([^|]*) \| ([^|]*) \| ([^|]*) \|$" % label, text, flags=re.M)
            self.assertIsNotNone(row, label)
            self.assertEqual(row.groups(), ("%.1f" % (entry["size"] / 1e9), "%.5f (%.5f to %.5f)" % (entry["all"]["mean"], low, high), "%.5f" % entry["all"]["p95"],
                                            "%.2f" % entry["all"]["top1"], str(entry["all"]["flips"])))
        self.assertIn("| candidate | size (GB) | mean KL20 (95 % interval) | p95 | top-1 % | confident flips |", text)

    def test_the_italian_and_code_rows_follow_the_candidates_and_the_pairs_follow_them(self):
        text = self.report()
        doc = read_json(self.duel_dir("DUEL.json"))
        self.assertLess(text.index("| candidate | size (GB)"), text.index("## Italian and code"))
        self.assertLess(text.index("## Italian and code"), text.index("## Pairs"))
        section = text[text.index("## Italian and code"):text.index("## Pairs")]
        for label in ("a", "b"):
            for group in ("italiano", "code"):
                entry = doc["candidates"][label]["groups"][group]
                self.assertIn("| %s | %s | %.5f | %.5f | %.2f | %d |" % (label, group, entry["mean"], entry["p95"], entry["top1"], entry["flips"]), section)
        self.assertNotIn("| math |", section)

    def test_each_pair_with_its_interval_and_the_sentence_about_an_interval_that_contains_zero(self):
        text = self.report()
        found = read_json(self.duel_dir("DUEL.json"))["pairs"]["a vs b"]
        section = text[text.index("## Pairs"):]
        self.assertIn("| a vs b | %+.5f (%+.5f to %+.5f) | a is closer to the reference |" % (found["mean"], found["low"], found["high"]), section)
        self.assertIn("a difference whose interval contains 0 is not measured", section)

    def test_a_pair_whose_interval_contains_zero_is_not_measured_and_the_further_one_is_named(self):
        same = self.gguf("same.gguf")
        self.full_duel(candidates={"x": same, "y": same}, shifts={"x": 0.2, "y": 0.2})
        self.assertIn("| x vs y | +0.00000 (+0.00000 to +0.00000) | not measured |", slurp(self.duel_dir("DUEL.md")))
        far = self.gguf("far.gguf")
        self.forget_the_plan()
        self.full_duel(candidates={"near": same, "far": far}, shifts={"near": 0.05, "far": 0.6})
        self.assertIn("| near vs far | ", slurp(self.duel_dir("DUEL.md")))
        self.assertRegex(slurp(self.duel_dir("DUEL.md")), r"\| near vs far \|.*\| near is closer to the reference \|")
        self.forget_the_plan()
        self.full_duel(candidates={"far": far, "near": same}, shifts={"far": 0.6, "near": 0.05})
        self.assertRegex(slurp(self.duel_dir("DUEL.md")), r"\| far vs near \|.*\| near is closer to the reference \|")

    def test_the_files_are_listed_part_by_part_with_their_sha256(self):
        parts = self.split("big", parts=2)
        small = self.gguf("small.gguf")
        self.full_duel(candidates={"big": parts[0], "small": small}, shifts={"big": 0.1, "small": 0.2})
        text = slurp(self.duel_dir("DUEL.md"))
        section = text[text.index("## Files"):]
        self.assertIn("| file | part | size (bytes) | sha256 |", section)
        for label, path in (("reference", self.reference), ("big", parts[0]), ("big", parts[1]), ("small", small)):
            found = self.record(path)
            self.assertIn("| %s | `%s` | %d | %s |" % (label, path, found["size"], found["sha256"]), section)
        self.assertLess(section.index("| reference |"), section.index("| big |"))  # the reference first, then the candidates in the order given
        self.assertLess(text.index("## Pairs"), text.index("## Files"))
        self.assertIn("computed when the duel was planned", section)

    def test_the_report_says_what_the_numbers_are_and_names_the_reference_and_the_rules_that_differ(self):
        text = self.report()
        self.assertIn("# Duel d1", text)
        self.assertIn("`%s`" % self.reference, text)
        self.assertIn("teacher-forced", text)
        self.assertIn("on the CPU", text)
        self.assertIn("20 most likely", text)
        self.assertIn("Rules that differ from the defaults: kl.bootstrap 40 (default 2000).", text)
        self.assertIn("%d prompts" % len(FEW_PROMPTS), text)
        self.assertIn("%d continuation positions" % (len(FEW_PROMPTS) * 63), text)

    def test_a_duel_with_the_default_rules_says_so(self):
        candidates = {"a": self.gguf("a.gguf")}
        self.shifts(candidates, {"a": 0.1})
        self.plan_duel(candidates=candidates, rules_={})
        self.run_duel()
        self.assertIn("Rules: the defaults.", slurp(self.duel_dir("DUEL.md")))

    def test_the_document_never_holds_infinity_or_nan(self):
        self.report()
        json.loads(slurp(self.duel_dir("DUEL.json")), parse_constant=lambda word: self.fail("%s in DUEL.json" % word))

    def test_the_report_is_in_the_journal(self):
        self.report()
        diary = slurp(self.duel_dir("DIARIO.md"))
        self.assertIn("a: mean KL20 ", diary)
        self.assertIn("file: %s" % self.duel_dir("DUEL.json"), diary)


class ThinkingTest(DuelBase):
    """The finding of 2026-12-18 (05, 1; 07, 2), reproduced with the real chat template of Mistral 5 Nano (tests/overgear/fixtures/templates/nemochonk.jinja: no
    `enable_thinking`): the duel nano2 scored the first 64 tokens of the reasoning of each of 24 prompts and reported them under `italiano` and `code`. Now the report
    scores the thought and the answer as two groups for each group of prompts, says what the template says, and names a thought that did not close."""

    TEMPLATE = os.path.join(HERE, "fixtures", "templates", "nemochonk.jinja")

    def forced(self) -> None:
        """A reference whose header and server carry the template that has no switch for thinking."""
        text = slurp(self.TEMPLATE)
        self.reference = self.gguf("reference.gguf", **{"tokenizer.chat_template": text})
        self.use_server("--template-file", self.TEMPLATE)

    def run_forced(self, shift: float = 0.2) -> dict:
        self.forced()
        return self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": shift})

    def test_the_plan_says_before_the_cpu_hours_that_the_model_cannot_think_off(self):
        self.forced()
        found = self.plan_duel()
        self.assertEqual(found["thinking"]["mode"], "forced")
        self.assertEqual((found["thinking"]["open"], found["thinking"]["close"], found["thinking"]["off"]), ("[THINK]", "[/THINK]", None))
        said = [note for note in self.notes if note.startswith("duel: the chat template cannot turn thinking off")]
        self.assertEqual(len(said), 1, self.notes)
        self.assertIn("between [THINK] and [/THINK]", said[0])
        self.assertIn("up to %d tokens of thought before the answer of each prompt" % numerics.THOUGHT_TOKENS_MAX, said[0])

    def test_the_plan_of_a_model_with_a_switch_says_that_thinking_is_turned_off(self):
        self.reference = self.gguf("reference.gguf", **{"tokenizer.chat_template": slurp(os.path.join(HERE, "fixtures", "templates", "qwen4.jinja"))})  # Qwen4's own template
        found = self.plan_duel()
        self.assertEqual(found["thinking"]["mode"], "off")
        self.assertIn("duel: thinking is turned off with enable_thinking=false", self.notes)

    def test_the_plan_of_a_model_whose_template_says_nothing_says_that(self):
        self.reference = self.gguf("reference.gguf", **{"tokenizer.chat_template": "{{ messages }}"})
        found = self.plan_duel()
        self.assertEqual(found["thinking"]["mode"], "none")
        self.assertIn("duel: the chat template says nothing about thinking", self.notes)

    def test_each_group_of_prompts_is_two_groups_the_thought_and_the_answer_and_never_one_under_a_name_that_is_both(self):
        doc = self.run_forced()
        groups = doc["candidates"]["a"]["groups"]
        self.assertEqual(list(groups), [name for group in ("quick", "italiano", "code", "math", "u2", "u5") for name in ("%s (thought)" % group, "%s (answer)" % group)])
        for group in ("quick", "italiano", "code", "math", "u2", "u5"):
            self.assertEqual(groups["%s (answer)" % group]["n"], 64, group)  # the answer's tokens of the one prompt; the first token of a prompt is the opening marker
            self.assertGreater(groups["%s (thought)" % group]["n"], 0, group)
        self.assertNotIn("italiano", groups)
        scored = doc["thinking"]
        self.assertEqual((scored["mode"], scored["thought_prompts"], scored["unfinished"], scored["closed_here"], scored["unanswered"], scored["positions"]["answer"]),
                         ("forced", 6, [], [], [], 6 * 64))
        self.assertEqual(scored["positions"]["thought"] + scored["positions"]["answer"], doc["candidates"]["a"]["all"]["n"])

    def test_the_answers_alone_have_their_own_summary_and_interval_and_the_whole_keeps_its_own(self):
        doc = self.run_forced()
        entry = doc["candidates"]["a"]
        self.assertEqual(entry["answer"]["n"], 6 * 64)
        self.assertEqual(len(entry["answer"]["mean_interval"]), 2)
        self.assertLessEqual(entry["answer"]["mean_interval"][0], entry["answer"]["mean"])
        self.assertLessEqual(entry["answer"]["mean"], entry["answer"]["mean_interval"][1])
        self.assertGreater(entry["all"]["n"], entry["answer"]["n"])  # the whole is thought and answer: the thought is the larger part
        self.assertEqual(sorted(entry["answer"]), ["first", "flips", "max", "mean", "mean_interval", "median", "n", "outside_mass", "p95", "ref_outside_mass", "target_lp_change", "top1"])

    def test_the_report_says_what_the_template_says_and_prints_the_two_groups(self):
        self.run_forced()
        text = slurp(self.duel_dir("DUEL.md"))
        self.assertIn("## What was scored", text)
        self.assertIn("Thinking cannot be turned off", text)
        self.assertIn("`[THINK]` and `[/THINK]`", text)
        self.assertIn("6 of the prompts start with `[THINK]`", text)
        section = text[text.index("## Italian and code"):text.index("## Pairs")]
        for group in ("italiano", "code"):
            self.assertIn("| a | %s (thought) |" % group, section)
            self.assertIn("| a | %s (answer) |" % group, section)
            self.assertNotIn("| a | %s |" % group, section)
        self.assertIn("`<group> (thought)` and `<group> (answer)`", section)
        self.assertIn("The answers alone, the positions after the closing marker of each thought:", text)
        self.assertRegex(text, r"\| a \| 384 \| [0-9.]+ \([0-9.]+ to [0-9.]+\) \|")

    def test_a_duel_of_a_model_that_never_stops_thinking_scores_its_answers(self):
        """The duel nano3 of 2026-12-18 scored the answers of 2 of its 24 prompts: the thought of the other 22 went past the 1024 tokens."""
        names = [os.path.splitext(file)[0] for file in FEW_PROMPTS]
        os.environ["FAKE_NO_CLOSE"] = ",".join(names)
        doc = self.run_forced()
        scored = doc["thinking"]
        self.assertEqual((scored["closed_here"], scored["unfinished"], scored["positions"]), (names, [], {"thought": 6 * 1024, "answer": 6 * 64}))
        entry = doc["candidates"]["a"]
        self.assertEqual(entry["answer"]["n"], 6 * 64)
        self.assertEqual([group["n"] for name, group in entry["groups"].items() if name.endswith("(answer)")], [64] * 6)
        words = "the thought of 6 of 6 prompts was closed by the tool after 1024 tokens, and the answer after it is scored"
        for text in (slurp(self.duel_dir("DUEL.md")), "\n".join(duel.summary_lines(doc)), slurp(self.duel_dir("DIARIO.md"))):
            self.assertIn(words, text)
            self.assertNotIn("not scored", text)

    def test_the_marker_that_the_tool_wrote_is_in_no_change_of_the_references_own_token(self):
        os.environ["FAKE_NO_CLOSE"] = "math"
        entry = self.run_forced()["candidates"]["a"]
        with open(self.duel_dir(numerics.IDS_FILE), encoding="utf-8") as stream:
            first = {row["name"]: len(row["ids"]) - 1 for row in map(json.loads, stream)}
        ref, run = kl.read_rows(self.duel_dir(numerics.REF_FILE)), kl.read_rows(self.duel_dir("cand-a.tsv"))
        moved = [mine.lp_target - its.lp_target for name in ref for its, mine in zip(ref[name], run[name]) if its.pos > first[name] and (name, its.pos) != ("math", first["math"] + 1024)]
        self.assertEqual(len(moved), entry["all"]["n"] - 1)
        self.assertAlmostEqual(entry["all"]["target_lp_change"], math.fsum(moved) / len(moved), places=12)

    def test_a_duel_whose_reference_an_older_tool_wrote_is_not_reported_again(self):
        """22 of the 24 continuations of nano3 are 1088 tokens of thought, cut where the tokens ended. A report made from them now would say that the tool closed no thought, and `quality` would take
        the answers of 2 prompts for those of a duel of today."""
        self.run_forced()
        gen, close = self.duel_dir(numerics.GEN_FILE), read_json(self.duel_dir("THINKING.json"))["close_id"]
        lines = dict(line.split("\t") for line in slurp(gen).splitlines())
        lines["math"] = ",".join([lines["math"].split(",")[0]] + ["1000"] * 1087)
        with open(gen, "w", encoding="utf-8") as stream:
            stream.writelines("%s\t%s\n" % line for line in lines.items())
        report, calls = slurp(self.duel_dir("DUEL.json")), len(self.fake_calls())
        with self.assertRaises(numerics.NumericsError) as raised:
            self.run_duel()
        self.assertEqual(str(raised.exception), "math.txt: the reference's thought has no [/THINK] (id %d) in its first 1025 tokens, so an older ref_tool wrote it and its answer is not there: delete %s, %s and "
                                                "the files made from them to make them again" % (close, gen, self.duel_dir(numerics.REF_FILE)))
        self.assertEqual((slurp(self.duel_dir("DUEL.json")), len(self.fake_calls())), (report, calls))

    def test_a_thought_that_never_closed_is_named_and_its_answer_is_not_scored(self):
        """The model ended inside its thought: there is nothing after it."""
        os.environ["FAKE_ENDS_IN_THOUGHT"] = "math"
        doc = self.run_forced()
        self.assertEqual((doc["thinking"]["unfinished"], doc["thinking"]["closed_here"]), (["math"], []))
        self.assertEqual(doc["candidates"]["a"]["answer"]["n"], 5 * 64)
        self.assertNotIn("math (answer)", doc["candidates"]["a"]["groups"])
        self.assertIn("math (thought)", doc["candidates"]["a"]["groups"])
        text = slurp(self.duel_dir("DUEL.md"))
        self.assertIn("**1 prompts never closed their thought, so their answer is not scored:** math.", text)
        self.assertTrue(any("1 prompts never closed their thought" in line and "math" in line for line in duel.summary_lines(doc)))

    def test_a_prompt_whose_model_ended_at_the_marker_is_named_and_is_not_among_the_scored(self):
        names = [os.path.splitext(file)[0] for file in FEW_PROMPTS]
        os.environ["FAKE_NO_CLOSE"], os.environ["FAKE_ENDS_AT_MARKER"] = ",".join(names), "code,math"
        doc = self.run_forced()
        self.assertEqual((doc["thinking"]["closed_here"], doc["thinking"]["unanswered"], doc["thinking"]["unfinished"]), (names, ["code", "math"], []))
        self.assertEqual(doc["candidates"]["a"]["answer"]["n"], 4 * 64)
        self.assertNotIn("math (answer)", doc["candidates"]["a"]["groups"])
        for text in (slurp(self.duel_dir("DUEL.md")), "\n".join(duel.summary_lines(doc))):
            self.assertIn("the thought of 4 of 6 prompts was closed by the tool after 1024 tokens, and the answer after it is scored", text)
            self.assertIn("2 prompts have no answer, because the model ended right after the closing marker of their thought: code, math", text)

    def test_a_duel_with_no_answer_does_not_say_that_one_was_scored(self):
        """Every thought closed, by the tool, and the model ended there: DUEL.md said that the answer after the marker was scored, and further down that no answer was, because no thought had closed."""
        names = [os.path.splitext(file)[0] for file in FEW_PROMPTS]
        os.environ["FAKE_NO_CLOSE"] = os.environ["FAKE_ENDS_AT_MARKER"] = ",".join(names)
        doc = self.run_forced()
        self.assertIsNone(doc["candidates"]["a"]["answer"])
        text = slurp(self.duel_dir("DUEL.md"))
        self.assertIn("No answer was scored: in every prompt the model ended before it wrote one.", text)
        self.assertNotIn("the answer after it is scored", text + "\n".join(duel.summary_lines(doc)))
        self.assertIn("**6 prompts have no answer, because the model ended right after the closing marker of their thought: %s.**" % ", ".join(names), text)
        self.assertEqual((doc["thinking"]["closed_here"], doc["thinking"]["unanswered"]), (names, names))

    def test_a_model_that_does_not_think_has_one_group_and_no_answers_alone(self):
        doc = self.full_duel(candidates={"a": self.gguf("a.gguf")}, shifts={"a": 0.2})
        self.assertEqual(doc["thinking"]["mode"], "off")
        self.assertEqual(list(doc["candidates"]["a"]["groups"]), ["quick", "italiano", "code", "math", "u2", "u5"])
        self.assertIsNone(doc["candidates"]["a"]["answer"])
        text = slurp(self.duel_dir("DUEL.md"))
        self.assertIn("Thinking is off", text)
        self.assertNotIn("(thought)", text)
        self.assertNotIn("The answers alone", text)
        self.assertIn("| a | italiano |", text)

    def test_a_duel_made_before_the_record_of_the_template_is_refused_naming_what_to_delete(self):
        """The real duel nano2 has ids.jsonl, ref-gen.tsv and ref.tsv and no THINKING.json: a new run of it is refused before the ids server, the reference or the hold
        spend anything, with the files to delete, and its report is left as it is."""
        self.plan_duel(candidates={"a": self.gguf("a.gguf")})
        self.run_duel()
        os.unlink(self.duel_dir("THINKING.json"))
        os.unlink(self.duel_dir("DUEL.json"))
        calls = len(self.fake_calls())
        with self.assertRaises(numerics.NumericsError) as raised:
            self.run_duel()
        text = str(raised.exception)
        self.assertIn(self.duel_dir("THINKING.json") + " is missing", text)
        self.assertIn("delete ", text)
        for name in (numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE):
            self.assertIn(name, text)
        self.assertEqual(len(self.fake_calls()), calls)  # nothing ran
        self.assertFalse(os.path.exists(self.duel_dir("DUEL.json")))  # and no report was made of what cannot be told from reasoning
        self.assertTrue(os.path.exists(self.duel_dir("DUEL.md")))  # the old report is where it was


# ------------------------------------------------------------------ the steps that another duel made

class TakenTest(DuelBase):
    """The steps of another duel of the same reference (`duel.take_steps`): `d1` scored the file `old.gguf`, and the duels after it are of the same reference."""

    def setUp(self):
        super().setUp()
        self.old, self.new = (self.gguf(name + ".gguf", **{"general.name": name}) for name in ("old", "new"))  # each has bytes of its own: a sha256 is what tells them apart
        self.shifts({"old": self.old, "new": self.new}, {"old": 0.2, "new": 0.4})
        self.first = self.duel_of("d1", {"old": self.old})
        self.made = len(self.fake_calls())

    def duel_of(self, name: str, candidates: dict, **kwargs) -> dict:
        """The duel `name` planned and run: its document."""
        self.plan_duel(candidates=candidates, name=name, **kwargs)
        return self.run_duel(name)

    def scored(self) -> list:
        """The models that `ref_tool` loaded after `d1`, one for each CPU step."""
        return [self.option(call, "--model") for call in self.fake_calls()[self.made:]]

    def path(self, name: str, *names: str) -> str:
        return os.path.join(duel.duel_root(), name, *names)

    def test_a_second_duel_of_a_reference_scores_only_the_new_candidate(self):
        found = self.duel_of("d2", {"again": self.old, "new": self.new})
        self.assertEqual(self.scored(), [self.new])
        self.assertEqual((self.first["reference_from"], found["reference_from"]), (None, "d1"))
        self.assertEqual(found["candidates"]["again"], self.first["candidates"]["old"])  # under the label that it has here
        for text in (slurp(self.path("d2", "DUEL.md")), slurp(self.path("d2", "DIARIO.md")), "\n".join(self.notes)):
            self.assertIn("the reference's files, and the rows of each candidate that it had scored, are those of duel d1", text)
        with mock.patch.object(shutil, "copy2", side_effect=AssertionError("copied again")):
            self.assertEqual(self.run_duel("d2"), found)  # the report is made again, and still says where the reference came from
        self.assertEqual(self.scored(), [self.new])

    def test_a_duel_whose_steps_were_all_taken_takes_no_hold(self):
        entered = self.hold_spy()
        found = self.duel_of("d2", {"b": self.old})
        self.assertEqual((entered, self.scored(), found["reference_from"]), ([], [], "d1"))
        self.assertIsNone(found["largest_set_bytes"])  # no step loaded a model
        with mock.patch.object(shutil, "copy2", side_effect=AssertionError("copied again")):
            self.assertEqual(self.run_duel("d2"), found)

    def test_a_candidate_that_the_other_duel_has_not_scored_is_scored_on_its_reference(self):
        os.unlink(self.path("d1", "cand-old.tsv"))  # a duel whose job is not finished
        self.assertEqual(self.duel_of("d2", {"b": self.old})["reference_from"], "d1")
        self.assertEqual(self.scored(), [self.old])

    def test_a_duel_of_another_engine_or_of_other_prompts_is_not_taken(self):
        plan = read_json(self.path("d1", "PLAN.json"))
        for number, other in enumerate(({"engine": "llama-hip"}, {"prompts": plan["prompts"][:-1]})):
            with self.subTest(list(other)):
                with open(self.path("d1", "PLAN.json"), "w", encoding="utf-8") as stream:
                    json.dump({**plan, **other}, stream)
                before = len(self.scored())
                self.assertIsNone(self.duel_of("e%d" % number, {"b": self.old})["reference_from"])
                self.assertEqual(self.scored()[before:], [self.reference, self.reference, self.old])
                shutil.rmtree(self.path("e%d" % number))  # it has the reference that the next one would make

    def test_a_duel_with_another_continuation_length_makes_its_own(self):
        found = self.duel_of("d2", {"b": self.old}, rules_={"kl": {"bootstrap": 40, "continuation_tokens": 32}})
        self.assertEqual((self.scored(), found["reference_from"]), ([self.reference, self.reference, self.old], None))

    def test_a_tool_built_since_makes_them_again(self):
        later = time.time() + 50
        os.utime(self.tool, (later, later))
        found = self.duel_of("d2", {"b": self.old})
        self.assertEqual((self.scored(), found["reference_from"]), ([self.reference, self.reference, self.old], None))

    def test_a_duel_whose_text_is_of_the_tool_before_is_not_taken(self):
        built = os.stat(self.tool).st_mtime_ns
        os.utime(self.path("d1", "ref-gen.tsv"), ns=(built, built))  # its distributions were made again on it by the tool of now
        found = self.duel_of("d2", {"b": self.old})
        self.assertEqual((self.scored(), found["reference_from"]), ([self.reference, self.reference, self.old], None))

    def test_another_file_at_the_same_path_is_not_taken(self):
        def replace(path: str) -> None:
            status = os.stat(path)
            self.rewrite_with_the_same_size(path)
            os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns))  # its time too: only the bytes say that it is another file

        replace(self.old)
        self.assertEqual(self.duel_of("d2", {"b": self.old})["reference_from"], "d1")
        self.assertEqual(self.scored(), [self.old])  # the reference is the same file, the candidate is not
        replace(self.reference)
        self.assertIsNone(self.duel_of("d3", {"b": self.old})["reference_from"])
        self.assertEqual(self.scored()[1:], [self.reference, self.reference, self.old])

    def test_a_copy_that_was_cut_is_made_again(self):
        for number, file in enumerate(("THINKING.json", "ids.jsonl", "ref-gen.tsv", "cand-old.tsv", "ref.tsv")):
            name = "e%d" % number
            with self.subTest(file):
                with cut_copy(file), self.assertRaises(SystemExit):
                    self.duel_of(name, {"b": self.old})
                self.assertFalse(os.path.exists(self.path(name, "ref.tsv")))  # the last one: what is there is no reference yet
                self.assertEqual(self.run_duel(name)["reference_from"], "d1")
                self.assertEqual(slurp(self.path(name, "cand-b.tsv")), slurp(self.path("d1", "cand-old.tsv")))
        self.assertEqual(self.scored(), [])

    def test_a_copy_that_was_cut_and_whose_duel_is_gone_is_a_reference_of_the_duels_own(self):
        away = os.path.join(self.work, "away")
        for file, taken, made in (("THINKING.json", None, [self.reference, self.reference, self.old]), ("ref-gen.tsv", None, [self.reference, self.reference, self.old]),  # the ids alone are here
                                  ("ref.tsv", "d1", [self.reference])):  # the whole text is here, and the rows of the candidate: only the distributions are made
            with self.subTest(file):
                with cut_copy(file), self.assertRaises(SystemExit):
                    self.duel_of("d2", {"b": self.old})
                self.assertEqual(numerics.taken_from(self.path("d2")), {"reference": "d1"})  # written down before the first copy
                os.rename(self.path("d1"), away)
                before = len(self.scored())
                self.assertEqual(self.run_duel("d2")["reference_from"], taken)
                self.assertEqual(self.scored()[before:], made)
                shutil.rmtree(self.path("d2"))
                os.rename(away, self.path("d1"))

    def test_a_text_that_is_made_again_here_is_the_duels_own(self):
        self.assertEqual(self.duel_of("d2", {"b": self.old})["reference_from"], "d1")
        later = time.time() + 50
        os.utime(self.tool, (later, later))  # the tool was built again, and the user deletes the continuations and all that was made from them
        for file in ("ref-gen.tsv", "ref.tsv", "cand-b.tsv"):
            os.unlink(self.path("d2", file))
        self.assertIsNone(self.run_duel("d2")["reference_from"])
        self.assertEqual(self.scored(), [self.reference, self.reference, self.old])

    def test_continuations_that_are_made_again_beside_the_distributions_that_were_taken_are_the_duels_own(self):
        self.duel_of("d2", {"b": self.old})
        os.unlink(self.path("d2", "ref-gen.tsv"))
        self.assertIsNone(self.run_duel("d2")["reference_from"])
        self.assertEqual(self.kinds()[self.made:], [("cpu", "gen")])

    def test_what_another_duel_made_while_this_one_waited_for_the_hold_is_taken(self):
        for file, candidates, made in (("ref.tsv", {"b": self.old}, []), ("cand-old.tsv", {"b": self.old}, []),  # d1 makes the reference when this one starts, or has it and scores its candidate
                                       ("ref.tsv", {"b": self.old, "c": self.new}, [self.new])):
            with self.subTest("%s, %s" % (file, list(candidates))):
                place, before = self.path("d1", file), len(self.scored())
                os.rename(place, place + ".x")
                with waited(lambda: os.rename(place + ".x", place)):
                    found = self.duel_of("d2", candidates)
                self.assertEqual((self.scored()[before:], found["reference_from"]), (made, "d1"))
                self.assertEqual(found["largest_set_bytes"], os.path.getsize(self.new) if made else None)  # the memory is that of the steps that are left then
                self.assertEqual(slurp(self.path("d2", "cand-b.tsv")), slurp(self.path("d1", "cand-old.tsv")))
                shutil.rmtree(self.path("d2"))

    def test_what_a_try_that_was_stopped_left_goes_when_every_step_is_taken(self):
        distributions = self.path("d1", "ref.tsv")
        os.rename(distributions, distributions + ".x")
        with mock.patch.dict(os.environ, {"FAKE_FAIL": "gen"}), self.assertRaises(numerics.NumericsError):
            self.duel_of("d2", {"b": self.old})
        self.assertTrue(os.path.exists(self.path("d2", "MEMORY.json")) and os.path.exists(self.path("d2", "ids.jsonl.log")))
        os.rename(distributions + ".x", distributions)
        found = self.run_duel("d2")
        self.assertEqual((found["reference_from"], found["largest_set_bytes"]), ("d1", None))
        self.assertNotIn("The largest model the run read", slurp(self.path("d2", "DUEL.md")))
        for file in ("ids.jsonl", "ref-gen.tsv", "ref.tsv", "cand-b.tsv"):
            self.assertFalse(os.path.exists(self.path("d2", file + ".log")), file)  # the stopped try's: a file that was taken has none here

    def test_rows_that_a_cut_copy_left_of_a_duel_that_is_gone_are_not_kept_beside_those_of_another(self):
        with cut_copy("ref.tsv"), self.assertRaises(SystemExit):
            self.duel_of("d2", {"b": self.old, "c": self.new})
        self.assertTrue(os.path.exists(self.path("d2", "cand-b.tsv")))
        self.duel_of("d3", {"new": self.new})
        shutil.rmtree(self.path("d1"))
        self.assertEqual(self.run_duel("d2")["reference_from"], "d3")
        self.assertEqual(self.scored(), [self.new, self.old])  # by d3, and by d2 what d3 had not scored

    def test_of_several_duels_the_one_that_scored_the_most_of_the_candidates_is_taken(self):
        both = {"old": self.old, "new": self.new}
        self.duel_of("d2", both)
        self.assertEqual(self.duel_of("d3", both)["reference_from"], "d2")
        self.assertEqual(self.scored(), [self.new])

    def test_a_duel_that_cannot_be_read_or_has_no_whole_reference_is_passed_over(self):
        for name, text in (("a-junk", "{"), ("a-list", "[]")):
            os.makedirs(self.path(name))
            with open(self.path(name, "PLAN.json"), "w", encoding="utf-8") as stream:
                stream.write(text)
        for file in ("THINKING.json", "ref.tsv"):  # a duel of before the record of the template, and one that was not finished
            shutil.copytree(self.path("d1"), self.path("a-no-" + file.split(".")[0].lower()))
            os.unlink(self.path("a-no-" + file.split(".")[0].lower(), file))
        self.assertEqual(self.duel_of("d2", {"b": self.old})["reference_from"], "d1")
        self.assertEqual(self.scored(), [])

    def test_a_reference_deleted_after_a_candidate_was_scored_here_is_made_again_on_that_text(self):
        self.duel_of("d2", {"new": self.new})
        os.unlink(self.path("d2", "ref.tsv"))
        self.assertEqual(self.run_duel("d2")["reference_from"], "d1")  # where the text came from
        self.assertEqual(self.scored(), [self.new, self.reference])
        os.unlink(self.path("d2", "ref.tsv"))
        os.unlink(self.path("d2", "cand-new.tsv"))  # and not its log: no rows are left that were made on the text
        self.assertEqual(self.run_duel("d2")["reference_from"], "d1")
        self.assertEqual(self.scored(), [self.new, self.reference, self.new])


# ------------------------------------------------------------------ the dossier of a duel

class DossierTest(DuelBase):
    def test_a_duel_is_a_study_in_a_directory_of_the_duels_under_the_campaign_root(self):
        self.plan_duel()
        self.assertEqual(duel.duel_root(), os.path.join(paths.campaign_root(), "duels"))
        self.assertEqual(self.duel_dir(), os.path.join(paths.campaign_root(), "duels", NAME))
        dossier = duel.Duel.open(NAME)
        self.assertEqual((dossier.dir, dossier.state["slug"], dossier.state["invariants"]["model"]), (self.duel_dir(), NAME, self.reference))

    def test_the_dossier_has_the_interface_that_jobs_and_the_hold_ask_of_a_campaign(self):
        self.plan_duel()
        dossier = duel.Duel.open(NAME)
        dossier.add_job("j1")
        dossier.journal("job", "job j1 started")
        self.assertIn("job j1 started", slurp(self.duel_dir("DIARIO.md")))
        self.assertRegex(slurp(self.duel_dir("DIARIO.md")), r"## \d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\S* job\njob j1 started\n")

    def test_the_hold_refuses_the_reference_when_it_drives(self):
        self.plan_duel()
        dossier = duel.Duel.open(NAME)
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.register(self.reference)}):
            with self.assertRaises(handoff.HandoffError):
                with series.gpu_hold(dossier, self.cfg, "duel", self.notes.append):
                    self.fail("the hold was taken")

    def test_the_real_submit_runs_a_job_in_the_duels_own_jobs_directory_and_duel_wait_waits_for_it(self):
        self.plan_duel()
        dossier = duel.Duel.open(NAME)
        job = REAL_SUBMIT(dossier, ["selftest-sleep", "0.1"])
        self.assertEqual(job, "j1")
        self.assertTrue(os.path.exists(self.duel_dir("jobs", "j1.json")))
        self.assertIn("job j1 started", slurp(self.duel_dir("DIARIO.md")))
        code, out, err = self.cli("duel-wait", NAME, "j1", "--max-minutes", "2")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("job j1 done: exit code 0", out)
        self.assertIn("selftest-sleep: slept", out)

    def kill_job(self, job: str) -> None:
        try:
            os.killpg(read_json(self.duel_dir("jobs", job + ".json"))["pgid"], 9)
        except (ProcessLookupError, FileNotFoundError):
            pass

    def test_duel_wait_says_the_command_that_waits_again_and_refuses_a_duel_that_does_not_exist(self):
        self.plan_duel()
        job = REAL_SUBMIT(duel.Duel.open(NAME), ["selftest-sleep", "5"])
        self.addCleanup(self.kill_job, job)
        code, out, err = self.cli("duel-wait", NAME, job, "--max-minutes", "0.01")
        self.assertEqual((code, err), (124, ""))
        self.assertIn("wait again: scripts/overgear duel-wait d1 j1", out)
        code, out, err = self.cli("duel-wait", "nope", "j1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no duel nope: `scripts/overgear duel nope --reference")


# ------------------------------------------------------------------ the commands

class CommandTest(DuelBase):
    def test_the_commands_are_registered_and_duel_run_is_one_a_job_can_run(self):
        cli.build_parser()
        for name in ("duel", "duel-run", "duel-wait"):
            self.assertIn(name, cli.COMMANDS)

    def test_duel_plans_prints_what_it_made_and_the_next_step(self):
        candidates = self.two_candidates()
        code, out, err = self.cli("duel", NAME, "--reference", self.reference, "--candidate", "a=" + candidates["a"], "--candidate", "b=" + candidates["b"],
                                  "--rule", "kl.bootstrap=40")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("planned duel d1: reference reference.gguf, candidates a b", out)
        self.assertIn("file: %s" % self.duel_dir("PLAN.json"), out)
        self.assertIn("announced j1 duel-wait d1", out)  # the job's lines, and the command that waits for it
        self.assertEqual(self.submitted, [["duel-run", NAME]])
        self.assertEqual(read_json(self.duel_dir("PLAN.json"))["rules"]["kl"]["bootstrap"], 40)

    def test_the_engine_defaults_to_llama_vulkan_and_is_one_of_the_llama_cpp_engines(self):
        self.cli("duel", NAME, "--reference", self.reference, "--candidate", "a=" + self.gguf("a.gguf"))
        self.assertEqual(read_json(self.duel_dir("PLAN.json"))["engine"], "llama-vulkan")
        for engine in ("cuda", "vulkan", "llama-next", "strata-q4"):
            code, out, err = self.cli("duel", "d2", "--reference", self.reference, "--candidate", "a=" + self.gguf("b.gguf"), "--engine", engine)
            self.assertEqual(code, 2, engine)
        self.assertIn("llama-next-hip", err)  # the usage lists the choices

    def test_the_flavour_option_is_gone(self):
        code, out, err = self.cli("duel", "d2", "--reference", self.reference, "--candidate", "a=" + self.gguf("b.gguf"), "--flavour", "vulkan")
        self.assertEqual(code, 2)
        self.assertIn("--flavour", err)

    def test_a_reference_and_a_candidate_are_needed_and_a_candidate_is_label_equals_path(self):
        self.assertEqual(self.cli("duel", NAME, "--candidate", "a=" + self.reference)[0], 2)
        self.assertEqual(self.cli("duel", NAME, "--reference", self.reference)[0], 2)
        code, out, err = self.cli("duel", NAME, "--reference", self.reference, "--candidate", "nolabel")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: --candidate takes label=path, got 'nolabel'\n")
        code, out, err = self.cli("duel", NAME, "--reference", self.reference, "--candidate", "a=" + self.reference, "--candidate", "a=" + self.reference)
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: candidate label 'a' is given twice\n")
        self.nothing_planned()

    def test_a_refusal_is_one_line_and_exit_1(self):
        code, out, err = self.cli("duel", NAME, "--reference", self.gguf("r.gguf", tokens=["a"]), "--candidate", "x=" + self.gguf("x.gguf", tokens=["b"]))
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: x: tokenizer differs from the reference: teacher forcing needs one tokenizer\n")

    def test_a_rule_that_is_not_key_equals_value_is_refused(self):
        code, out, err = self.cli("duel", NAME, "--reference", self.reference, "--candidate", "a=" + self.reference, "--rule", "bootstrap")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: --rule takes key=value")

    def test_duel_run_prints_the_report_and_the_files_and_exits_0(self):
        candidates = self.two_candidates()
        self.shifts(candidates, {"a": 0.1, "b": 0.4})
        self.plan_duel(candidates=candidates)
        code, out, err = self.cli("duel-run", NAME, "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("# Duel d1", out)
        self.assertIn("| a vs b |", out)
        self.assertIn("file: %s" % self.duel_dir("DUEL.json"), out)
        self.assertIn("file: %s" % self.duel_dir("DUEL.md"), out)

    def test_duel_run_exits_1_on_an_error_with_the_message_on_stderr(self):
        self.plan_duel()
        os.environ["FAKE_FAIL"] = "gen"
        code, out, err = self.cli("duel-run", NAME, "--root", self.root)
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: ref_tool exited with code 6 \(a decode failed\): .*ref-gen\.tsv\.log")

    def test_duel_run_of_a_duel_that_does_not_exist_says_how_to_make_it(self):
        code, out, err = self.cli("duel-run", "nope")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no duel nope: `scripts/overgear duel nope --reference <gguf> --candidate <label>=<gguf>` makes it")

    def test_the_exit_codes_are_0_and_1(self):
        self.assertIn("exit code 0", duel.EXIT_CODES)
        self.assertIn("1: an error", duel.EXIT_CODES)


if __name__ == "__main__":
    unittest.main()

"""Tests of the first phases as commands: intake, baseline and confirm.

The machine is the fake sysfs/procfs tree of test_arms.py (an RX 7900 XTX with 24 GB, a display on it), the engines are the
launcher's fake engine, the registry and the campaigns live in temporary directories. The detached jobs are real processes
(test_jobs.py): the series that `baseline` and `confirm` make are run to the end by them. No GPU is touched.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
import re
import tempfile
import unittest
from unittest import mock

from firemine import hardware, matrix
from firemine.registry import Registry
from overgear import arms, campaign, cli, gate, handoff, jobs, launcher, phases, rules, series, workloads
from overgear.campaign import Campaign
from tests.launcher import fixtures

from .test_arms import CONTEXT
from .test_jobs import JobsBase
from .test_series import FAST, SeriesBase, read_json


def small_split_gguf(directory: str, stem: str, shards: int = 2) -> list:
    """A llama model of `shards` files of a few kilobytes that the classifier reads as one model: shard 1 holds the metadata and
    the others the tensors (`fixtures.split_gguf` makes the same split of a sparse model of tens of gigabytes: hashing that one
    reads zeros for seconds)."""
    paths = []
    for index in range(shards):
        metadata = {"general.architecture": "llama", "llama.block_count": 2, "general.file_type": 7} if index == 0 else {}
        metadata.update({"split.no": index, "split.count": shards, "split.tensors.count": shards - 1})
        tensors = [("blk.%d.weight" % index, (64, 1000), "Q8_0")] if index else []
        paths.append(fixtures.write_gguf(os.path.join(directory, "%s-%05d-of-%05d.gguf" % (stem, index + 1, shards)), metadata, tensors))
    return paths


class PhasesBase(SeriesBase):
    def open_phase(self, name: str, c: Campaign | None = None) -> None:
        """Close every phase before `name` (skipped, with a reason), as a driver does before it starts `name`."""
        c = c or self.c
        for earlier in campaign.PHASES[: campaign.PHASES.index(name)]:
            if c.state["phases"][earlier]["status"] in ("pending", "running"):
                c.skip(earlier, "test")

    def second_campaign(self, slug: str = "t2", quant: str = "Q8_0", context: int = CONTEXT, file_name: str | None = None, **metadata) -> Campaign:
        """A campaign for a model that is not in the registry yet (its file is `<slug>.gguf`, or `file_name`)."""
        path = fixtures.small_gguf(self.work, file_name or slug + ".gguf", **{"general.file_type": 7, **metadata})
        return Campaign.create(os.path.dirname(self.c.dir), path, quant, context, slug)

    def registry(self) -> Registry:
        return Registry(self.cfg["data_dir"])

    def with_llama_hip(self) -> dict:
        """The configuration with llama-hip built too (the same fake engine)."""
        config = self.series_config()
        config["llama"]["llama-hip"]["server_bin"] = fixtures.engine_wrapper(self.work, "llama-hip", "llama", "--fake-chunks", "6", *FAST)
        return config

    def read_intake(self, c: Campaign | None = None) -> dict:
        return read_json(os.path.join((c or self.c).dir, "intake.json"))

    def cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def stato(self, slug: str = "t1") -> dict:
        return Campaign.open(os.path.dirname(self.c.dir), slug).state

    def short_of_memory(self) -> None:
        """A card of 100 MiB and 1 GiB of RAM left: the matrix finds no room for the weights of llama-vulkan (llama-hip is not built
        here either). Whether that refuses an arm depends on the card: free, the reading is the machine's own."""
        self.put("sys/class/drm/card1/device/mem_info_vram_total", "%d\n" % (100 << 20))
        self.write_meminfo(avail_kb=1024 * 1024)

    def card_in_use(self) -> None:
        """The launcher's own engine holds the card (21 GB of VRAM in use)."""
        self.write_vram(21_000_000_000)

    def spec_file(self, name: str, *extra: str, **fields) -> str:
        path = os.path.join(self.work, name + ".json")
        data = {"name": name, "model_id": self.model_id, "engine": "llama-vulkan", "options": {"max_context": CONTEXT},
                "extra_argv": list(extra), **fields}
        with open(path, "w", encoding="utf-8") as stream:
            json.dump(data, stream)
        return path


class RowDocumentTest(unittest.TestCase):
    """What `intake.json` keeps of a matrix row: the verdict of the architecture gate, which the `engines` phase reads."""

    @staticmethod
    def matrix_row(*gates) -> dict:
        found = [dict({"hard": True, "kind": "model", "params": {}}, **gate) for gate in gates]
        ok = all(gate["ok"] for gate in found)
        return {"eligible": ok, "supported": ok, "runnable": ok, "gates": found, "warnings": [], "config": {"max_context": 4096}, "estimate": None}

    def test_the_row_keeps_the_message_of_its_architecture_gate(self):
        refused = self.matrix_row({"code": "architecture", "ok": False, "message": "nemochonk is read by llama-next-vulkan; this build does not", "params": {"read_by": ["llama-next-vulkan"]}})
        self.assertEqual(phases._row_document(refused, 4096)["architecture"],
                         {"ok": False, "message": "nemochonk is read by llama-next-vulkan; this build does not", "read_by": ["llama-next-vulkan"]})
        passed = self.matrix_row({"code": "language_model", "ok": True, "message": "ok"}, {"code": "architecture", "ok": True, "message": "llama is read"})
        document = phases._row_document(passed, 4096)
        self.assertEqual(document["architecture"], {"ok": True, "message": "llama is read", "read_by": []})  # a gate with no `read_by` among its params: no engine named
        self.assertEqual((document["supported"], document["runnable"], document["problems"]), (True, True, []))

    def test_the_gate_of_a_build_that_defers_is_the_architecture_gate_of_its_row_too(self):
        # the second llama.cpp reads the architecture and refuses it for the first one's patches: the gate has a code of its own (`architecture_deferred`)
        # and the row keeps it as it keeps the other, with the engines that run the model
        deferred = self.matrix_row({"code": "architecture_deferred", "ok": False, "message": "qwen35 runs on llama-vulkan, which this build defers to",
                                    "params": {"arch": "qwen35", "read_by": ["llama-vulkan"]}})
        self.assertEqual(phases._row_document(deferred, 4096)["architecture"],
                         {"ok": False, "message": "qwen35 runs on llama-vulkan, which this build defers to", "read_by": ["llama-vulkan"]})
        self.assertEqual(matrix.ARCHITECTURE_GATES, ("architecture", "architecture_deferred"))

    def test_an_engine_whose_row_has_no_architecture_gate_says_none(self):
        self.assertIsNone(phases._row_document(self.matrix_row({"code": "memory", "ok": True, "kind": "resource", "message": "fits"}), 4096)["architecture"])


class IntakeTest(PhasesBase):
    def test_intake_writes_the_model_the_engines_and_the_sizes(self):
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(self.read_intake(), json.loads(json.dumps(doc)))
        self.assertEqual(doc["model"]["id"], self.model_id)
        self.assertEqual(doc["model"]["path"], os.path.realpath(self.model))
        self.assertEqual(doc["model"]["file_type"], "Q8_0")
        self.assertEqual(doc["model"]["arch"], "llama")
        self.assertIn("engines", doc)
        machine = hardware.probe(self.root)
        sizes = doc["sizes"]
        self.assertEqual((sizes["vram_bytes"], sizes["ram_total_bytes"], sizes["ram_available_bytes"]),
                         (machine["gpus"][0]["vram_total_mib"] << 20, machine["ram_total_mib"] << 20, machine["ram_available_mib"] << 20))
        self.assertEqual((sizes["files_bytes"], sizes["weights_bytes"]), (68192, 68000))
        self.assertEqual((sizes["weights_fit_vram"], sizes["weights_fit_vram_and_ram"]), (True, True))

    def test_the_rows_say_what_each_engine_can_do_at_the_campaign_context(self):
        engines = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)["engines"]
        vulkan = engines["llama-vulkan"]
        self.assertEqual((vulkan["eligible"], vulkan["supported"], vulkan["runnable"], vulkan["usable"]), (True, True, True, True))
        self.assertEqual((vulkan["problems"], vulkan["memory_problems"]), ([], []))
        self.assertEqual(vulkan["config"]["max_context"], CONTEXT)
        self.assertNotIn("drafter", vulkan["config"])  # the settings the matrix leaves unset are not listed
        self.assertIn("display_on_gpu", [warning["code"] for warning in vulkan["warnings"]])
        hip = engines["llama-hip"]  # eligible for the model, not built here
        self.assertEqual((hip["eligible"], hip["supported"], hip["runnable"], hip["usable"]), (True, True, False, False))
        self.assertRegex(hip["problems"][0], "llama-hip is not built")
        self.assertEqual(hip["memory_problems"], [])
        strata = engines["strata"]
        self.assertEqual((strata["eligible"], strata["supported"], strata["usable"]), (False, False, False))
        self.assertRegex(strata["problems"][0], "architecture")

    def test_a_problem_that_only_the_memory_left_now_makes_is_listed_apart(self):
        self.short_of_memory()
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        vulkan = doc["engines"]["llama-vulkan"]
        self.assertEqual((vulkan["eligible"], vulkan["supported"], vulkan["runnable"], vulkan["usable"]), (False, True, False, False))
        self.assertEqual(vulkan["problems"], [])  # nothing stands whatever the memory is
        self.assertEqual(len(vulkan["memory_problems"]), 1)
        self.assertRegex(vulkan["memory_problems"][0], "of weights do not fit")
        hip = doc["engines"]["llama-hip"]  # both lists at once: not built stands whatever the memory is
        self.assertEqual(len(hip["problems"]), 1)
        self.assertRegex(hip["problems"][0], "llama-hip is not built")
        self.assertRegex(hip["memory_problems"][0], "of weights do not fit")
        text = "\n".join(phases.summary(doc))
        self.assertRegex(text, r"llama-vulkan: eligible, cannot run here: .* of weights do not fit")
        self.assertIn("strata: not eligible: GGUF architecture 'llama' is not supported", text)

    def test_the_model_block_holds_what_the_header_says(self):
        model = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)["model"]
        self.assertEqual({key: model[key] for key in ("arch", "basename", "moe", "mtp", "layers", "num_experts", "trained_context", "files", "registered_now")},
                         {"arch": "llama", "basename": None, "moe": False, "mtp": False, "layers": 2, "num_experts": None, "trained_context": None,
                          "files": 1, "registered_now": False})
        self.assertEqual((model["name"], model["quant"]["label"]), ("m", "m"))
        c = self.second_campaign("rich", **{"llama.block_count": 5, "llama.context_length": 262144, "llama.expert_count": 8,
                                            "llama.expert_used_count": 2, "llama.nextn_predict_layers": 1, "general.basename": "Rich-Model"})
        model = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)["model"]
        self.assertEqual({key: model[key] for key in ("basename", "moe", "mtp", "layers", "num_experts", "trained_context", "files", "registered_now")},
                         {"basename": "Rich-Model", "moe": True, "mtp": True, "layers": 5, "num_experts": 8, "trained_context": 262144, "files": 1,
                          "registered_now": True})

    def test_only_the_engines_of_language_models_are_listed(self):
        engines = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)["engines"]
        self.assertEqual(sorted(engines), sorted(name for name in engines if name.startswith(("llama", "strata"))))
        self.assertNotIn("comfyui", engines)
        self.assertNotIn("sdcpp", engines)

    def test_the_choice_of_the_launcher_is_recorded(self):
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(doc["choice"], "llama-vulkan")

    def test_the_phase_is_running_and_the_journal_has_the_summary(self):
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(self.stato()["phases"]["intake"]["status"], "running")
        diary = self.diario()
        self.assertIn("intake", diary)
        self.assertIn(self.model_id, diary)
        self.assertIn("llama-vulkan: usable", diary)
        self.assertIn("llama-hip: eligible, cannot run here", diary)
        self.assertIn(os.path.join(self.c.dir, "intake.json"), diary)

    def test_the_files_of_a_split_model_are_counted(self):
        shards = fixtures.split_gguf(self.work, "split-test", shards=3)
        c = Campaign.create(os.path.dirname(self.c.dir), shards[0], "Q8_0", CONTEXT, "t8")
        with mock.patch.object(hashlib, "file_digest", lambda handle, algorithm: hashlib.sha256()):  # these shards are sparse files of 31 GB
            doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual((doc["model"]["files"], doc["model"]["arch"], doc["model"]["layers"]), (3, "qwen4exp", 48))
        self.assertEqual((doc["model"]["moe"], doc["model"]["num_experts"], doc["model"]["trained_context"]), (True, 512, 262144))
        self.assertIn("3 files)", "\n".join(phases.summary(doc)))

    def intake_split_model(self, slug: str = "t9") -> Campaign:
        """A two-shard model, one entry of the registry, whose campaign has had its intake."""
        shards = small_split_gguf(self.work, "m", shards=2)
        c = Campaign.create(os.path.dirname(self.c.dir), shards[0], "Q8_0", CONTEXT, slug)
        phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        return c

    def test_intake_records_the_size_the_mtime_and_the_hash_of_the_file(self):
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        status = os.stat(self.model)
        with open(self.model, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        wanted = [{"path": os.path.realpath(self.model), "size": status.st_size, "mtime_ns": status.st_mtime_ns, "sha256": digest}]
        self.assertEqual(self.stato()["invariants"]["files"], wanted)
        self.assertEqual(self.c.state["invariants"]["files"], wanted)  # the object the command holds is current too

    def test_intake_hashes_every_shard_in_order(self):
        c = self.intake_split_model()
        files = self.stato("t9")["invariants"]["files"]
        self.assertEqual([os.path.basename(f["path"]) for f in files], ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"])
        for found in files:
            with open(found["path"], "rb") as stream:
                self.assertEqual(found["sha256"], hashlib.sha256(stream.read()).hexdigest())
            self.assertEqual(found["size"], os.path.getsize(found["path"]))
        self.assertEqual(c.state["invariants"]["files"], files)
        with open(os.path.join(c.dir, "DIARIO.md"), encoding="utf-8") as stream:
            self.assertIn("2 files, %d bytes" % sum(f["size"] for f in files), stream.read())

    def test_the_shards_come_from_the_descriptor_of_the_registry(self):
        c = self.intake_split_model()
        entry = phases._registered(self.registry(), c.state["invariants"]["model"])
        self.assertEqual([f["path"] for f in c.state["invariants"]["files"]], entry["descriptor"]["files"])

    def test_intake_says_which_file_it_hashes(self):
        self.notes.clear()  # the setUp recorded the file once already
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual([line for line in self.notes if line.startswith("hashing")], ["hashing m.gguf (0.0 GB)"])
        self.intake_split_model()
        self.assertEqual([line for line in self.notes if line.startswith("hashing m-")],
                         ["hashing m-00001-of-00002.gguf (0.0 GB)", "hashing m-00002-of-00002.gguf (0.0 GB)"])

    def test_the_command_prints_what_it_hashes(self):
        code, out, err = self.cli("intake", "t1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("hashing m.gguf (0.0 GB)\n", out)

    def test_the_hash_does_not_stay_in_the_page_cache(self):
        with mock.patch.object(gate, "drop_model_cache") as drop:
            phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        drop.assert_called_once_with([os.path.realpath(self.model)])

    def test_a_file_that_cannot_be_read_leaves_the_phase_pending_and_intake_can_be_run_again(self):
        c = self.second_campaign("t7")  # not registered: the registration must wait for the hash too
        with mock.patch.object(hashlib, "file_digest", side_effect=OSError(errno.EIO, "Input/output error")):
            with self.assertRaisesRegex(phases.PhaseError, r"^cannot hash .*t7\.gguf: Input/output error$"):
                phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        state = self.stato("t7")
        self.assertEqual(state["phases"]["intake"]["status"], "pending")
        self.assertIsNone(state["invariants"]["files"])
        self.assertFalse(os.path.exists(os.path.join(c.dir, "intake.json")))
        self.assertEqual([entry["id"] for entry in self.registry().list()], [self.model_id])  # nothing was registered
        self.assertEqual(c.next_step(), "scripts/overgear intake t7")  # not `decide intake`
        doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)  # the file can be read now
        state = self.stato("t7")
        self.assertEqual(state["phases"]["intake"]["status"], "running")
        self.assertEqual([found["path"] for found in state["invariants"]["files"]], [os.path.realpath(c.state["invariants"]["model"])])
        self.assertTrue(os.path.exists(os.path.join(c.dir, "intake.json")))
        self.assertIn(doc["model"]["id"], [entry["id"] for entry in self.registry().list()])

    def test_a_file_that_changes_while_it_is_hashed_leaves_the_phase_pending(self):
        real = hashlib.file_digest

        def writing(handle, algorithm):
            digest = real(handle, algorithm)
            os.utime(self.model, ns=(1, 1))
            return digest

        with mock.patch.object(hashlib, "file_digest", writing), self.assertRaisesRegex(phases.PhaseError, "changed while it was hashed"):
            phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(self.stato()["phases"]["intake"]["status"], "pending")

    def test_a_closed_phase_refuses_before_the_hash(self):
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.c.decide("intake", "llama-vulkan only")
        with mock.patch.object(phases, "hash_files") as hashed, self.assertRaisesRegex(campaign.CampaignError, "intake is done"):
            phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        hashed.assert_not_called()

    def reopened_intake(self) -> dict:
        """The intake run, decided and reopened (`reopen`), the way the Nano campaign's was: its `intake.json` is an older overgear's, with no row for an engine that the launcher
        has now (here llama-vulkan's). Returns the campaign's invariants as they were recorded."""
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.c.decide("intake", "pursue llama-vulkan")
        path = os.path.join(self.c.dir, "intake.json")
        old = self.read_intake()
        del old["engines"]["llama-vulkan"]
        phases.fsio.write_json(path, old)
        self.c.reopen("intake", "its engines have no row for an engine that the launcher has now")
        return json.loads(json.dumps(self.stato()["invariants"]))

    def test_a_reopened_intake_is_made_again_over_the_same_file_and_keeps_the_quantization_the_context_and_the_files(self):
        recorded = self.reopened_intake()
        self.assertEqual(self.c.next_step(), "scripts/overgear intake t1")
        self.assertNotIn("llama-vulkan", self.read_intake()["engines"])
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertIn("llama-vulkan", self.read_intake()["engines"])  # the engines as the launcher has them now
        self.assertEqual(doc["context"], recorded["context"])
        state = self.stato()
        self.assertEqual(state["invariants"], recorded)  # the quantization, the context and the files with their size, time and hash: what every later phase measured
        self.assertEqual(state["phases"]["intake"]["status"], "running")
        self.assertNotIn("reopened", state["phases"]["intake"])
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 intake "<what you decided>"')
        self.c.decide("intake", "pursue llama-vulkan, the engines as they are now")
        self.assertEqual(self.stato()["phases"]["intake"]["status"], "done")

    def test_a_reopened_intake_refuses_a_file_that_is_not_the_one_the_campaign_recorded(self):
        """Every later phase measured the recorded bytes, and every arm checks the files against the record: a changed file is another model, not a new intake."""
        recorded = self.reopened_intake()
        original, status = open(self.model, "rb").read(), os.stat(self.model)
        before = open(os.path.join(self.c.dir, "intake.json"), "rb").read()

        def append():
            with open(self.model, "ab") as handle:
                handle.write(b"x")

        def touch():
            os.utime(self.model, ns=(status.st_atime_ns, status.st_mtime_ns + 10 ** 9))

        def flip():  # one byte of the weights, the size and the time as they were
            with open(self.model, "wb") as handle:
                handle.write(original[:-1] + bytes([original[-1] ^ 1]))
            os.utime(self.model, ns=(status.st_atime_ns, status.st_mtime_ns))

        for what, change, differs, read in (("size", append, "size, mtime_ns", False), ("mtime", touch, "mtime_ns", False), ("bytes", flip, "sha256", True)):
            with self.subTest(what):
                change()
                with mock.patch.object(phases, "hash_files", wraps=phases.hash_files) as hashed:
                    with self.assertRaisesRegex(phases.PhaseError, r"^the intake was reopened and the model's files are not the ones that campaign t1 recorded \(%s: %s\): every later phase "
                                                                    r"measured those bytes, so the record is not replaced; put the file back" % (re.escape(os.path.realpath(self.model)), differs)):
                        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
                self.assertEqual(hashed.called, read)  # a size or a time that is not the record's is refused before the disk is read for minutes
                state = self.stato()
                self.assertEqual((state["invariants"], state["phases"]["intake"]["status"], "reopened" in state["phases"]["intake"]), (recorded, "running", True))
                self.assertEqual(open(os.path.join(self.c.dir, "intake.json"), "rb").read(), before)
                with open(self.model, "wb") as handle:
                    handle.write(original)
                os.utime(self.model, ns=(status.st_atime_ns, status.st_mtime_ns))

    def test_a_second_intake_records_the_file_as_it_is_then(self):
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        before = self.stato()["invariants"]["files"][0]
        os.utime(self.model, ns=(1, 1))
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        after = self.stato()["invariants"]["files"][0]
        self.assertEqual((after["mtime_ns"], after["sha256"], after["size"]), (1, before["sha256"], before["size"]))

    def test_a_model_that_is_not_registered_is_registered(self):
        c = self.second_campaign()
        before = [entry["id"] for entry in self.registry().list()]
        doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        entries = {entry["id"]: entry for entry in self.registry().list()}
        self.assertEqual(sorted(entries), sorted(before + [doc["model"]["id"]]))
        self.assertEqual(entries[doc["model"]["id"]]["path"], os.path.realpath(c.state["invariants"]["model"]))
        self.assertTrue(doc["model"]["registered_now"])

    def test_a_model_that_is_registered_is_not_registered_again(self):
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertFalse(doc["model"]["registered_now"])
        self.assertEqual([entry["id"] for entry in self.registry().list()], [self.model_id])
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)  # a second run of the same phase is allowed and changes nothing more
        self.assertEqual([entry["id"] for entry in self.registry().list()], [self.model_id])

    def test_a_quantization_that_is_not_the_campaigns_is_reported(self):
        c = self.second_campaign("t3", quant="Q4_K_M")
        doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(doc["invariants"]["quant"], {"campaign": "Q4_K_M", "file": "Q8_0", "name": None, "ok": False})
        self.assertIn("quantization: the file has general.file_type Q8_0 in its header and no quantization word in its name, the campaign's is Q4_K_M",
                      "\n".join(phases.summary(doc)))
        ok = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(ok["invariants"]["quant"], {"campaign": "Q8_0", "file": "Q8_0", "name": None, "ok": True})
        self.assertNotIn("quantization:", "\n".join(phases.summary(ok)))

    def test_the_quantization_word_of_the_file_name_is_the_campaigns_too(self):
        """unsloth's `...-UD-IQ1_S-...` files say Q8_0 in the header: the campaign may name either, and the intake records both readings."""
        for slug, quant in (("t4", "UD-IQ1_S"), ("t5", "Q8_0")):
            with self.subTest(quant=quant):
                c = self.second_campaign(slug, quant=quant, file_name="%s-UD-IQ1_S.gguf" % slug)
                doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
                self.assertEqual(doc["invariants"]["quant"], {"campaign": quant, "file": "Q8_0", "name": "UD-IQ1_S", "ok": True})
                self.assertNotIn("quantization:", "\n".join(phases.summary(doc)))
                with open(os.path.join(c.dir, "intake.json"), encoding="utf-8") as handle:
                    self.assertEqual(json.load(handle)["invariants"]["quant"]["name"], "UD-IQ1_S")

    def test_a_quantization_that_neither_the_header_nor_the_name_gives_names_both_readings(self):
        c = self.second_campaign("t6", quant="Q4_K_M", file_name="Model-UD-IQ1_S.gguf")
        doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(doc["invariants"]["quant"], {"campaign": "Q4_K_M", "file": "Q8_0", "name": "UD-IQ1_S", "ok": False})
        self.assertIn("quantization: the file has general.file_type Q8_0 in its header and the word UD-IQ1_S in its name, the campaign's is Q4_K_M",
                      "\n".join(phases.summary(doc)))

    def a_split_file(self, name: str, tensors: list, file_type: int = 7) -> str:
        """A llama model file named `name` whose tensors are `tensors` ((name, dims, type name)) and whose header says `file_type`."""
        return fixtures.write_gguf(os.path.join(self.work, name), {"general.architecture": "llama", "llama.block_count": 2, "general.file_type": file_type}, tensors)

    def test_a_quantization_that_only_the_header_names_is_refused_when_the_weights_are_of_another_kind(self):
        """The first shard of `DeepSeek-V4.1-Flash-1214-UD-IQ1_S` says Q8_0 in its header, the file is 0.2 % Q8_0: `--quant Q8_0` went into the record of an adoption."""
        path = self.a_split_file("ds-UD-IQ1_S.gguf", [("token_embd.weight", (64, 100), "Q8_0"), ("blk.0.ffn_gate_exps.weight", (256, 64, 8), "IQ1_S"),
                                                      ("blk.1.ffn_gate_exps.weight", (256, 64, 8), "IQ2_XXS")])
        c = Campaign.create(os.path.dirname(self.c.dir), path, "Q8_0", CONTEXT, "ds")
        hashed_before = list(self.notes)
        with self.assertRaisesRegex(phases.PhaseError, r"the quantization Q8_0 is only what the header of ds-UD-IQ1_S.gguf says \(general.file_type Q8_0\), and only 10\.3 % of its weights "
                                                       r"are of that kind: they are IQ2_XXS 51\.0 %, IQ1_S 38\.7 %, Q8_0 10\.3 %; the name of the file says UD-IQ1_S; "
                                                       r"make the campaign again"):
            phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(Campaign.open(os.path.dirname(self.c.dir), "ds").state["phases"]["intake"]["status"], "pending")  # nothing was recorded: `intake` can be run again
        self.assertIsNone(Campaign.open(os.path.dirname(self.c.dir), "ds").state["invariants"]["files"])
        self.assertFalse(os.path.exists(os.path.join(c.dir, "intake.json")))
        self.assertEqual(self.notes, hashed_before)  # refused before the hash of the files

    def test_the_quantization_word_of_that_file_is_accepted_and_so_is_a_header_that_is_the_weights(self):
        path = self.a_split_file("ds-UD-IQ1_S.gguf", [("token_embd.weight", (64, 100), "Q8_0"), ("blk.0.ffn_gate_exps.weight", (256, 64, 8), "IQ1_S")])
        doc = phases.intake(Campaign.create(os.path.dirname(self.c.dir), path, "UD-IQ1_S", CONTEXT, "ds"), self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(doc["invariants"]["quant"], {"campaign": "UD-IQ1_S", "file": "Q8_0", "name": "UD-IQ1_S", "ok": True})
        # the file of the real campaign qwen4-q8-1m: UD-Q8_K_XL in its name, Q8_0 in its header and 92 % Q8_0 in its weights, with 8 % BF16
        path = self.a_split_file("q4-UD-Q8_K_XL.gguf", [("token_embd.weight", (64, 1000), "Q8_0"), ("blk.0.attn_q.weight", (64, 64), "BF16")])
        doc = phases.intake(Campaign.create(os.path.dirname(self.c.dir), path, "Q8_0", CONTEXT, "q4"), self.cfg, root=self.root, note=self.notes.append)
        self.assertTrue(doc["invariants"]["quant"]["ok"])

    def test_a_header_that_has_no_name_to_check_against_is_refused_by_the_weights_alone(self):
        path = self.a_split_file("model.gguf", [("token_embd.weight", (64, 100), "Q8_0"), ("blk.0.ffn_gate_exps.weight", (256, 64, 8), "IQ1_S"), ("blk.1.ffn_gate_exps.weight", (256, 64, 8), "IQ1_S")])
        with self.assertRaisesRegex(phases.PhaseError, r"the quantization Q8_0 is only what the header of model.gguf says .* they are IQ1_S [0-9.]+ %, Q8_0 [0-9.]+ %; make the campaign again"):
            phases.intake(Campaign.create(os.path.dirname(self.c.dir), path, "Q8_0", CONTEXT, "m2"), self.cfg, root=self.root, note=self.notes.append)

    def test_the_header_is_the_weights_kind_by_bit_width_and_a_kind_that_holds_the_most_passes(self):
        share = phases.header_share
        self.assertEqual(share("Q8_0", {"Q8_0": 90, "BF16": 10}), (0.9, True))
        self.assertEqual(share("Q4_K_M", {"Q4_K": 60, "Q6_K": 40}), (0.6, True))
        self.assertEqual(share("Q2_K", {"Q2_K": 40, "Q3_K": 30, "Q4_K": 30}), (0.4, True))  # under half, but the most: a Q2_K file is mostly Q2_K
        self.assertEqual(share("IQ3_M", {"IQ3_S": 70, "IQ4_NL": 30}), (0.7, True))
        self.assertEqual(share("MXFP4_MOE", {"MXFP4": 99, "F32": 1}), (0.99, True))
        self.assertEqual(share("Q8_0", {"IQ1_S": 99, "Q8_0": 1}), (0.01, False))
        self.assertIsNone(share(None, {"Q8_0": 1}))
        self.assertIsNone(share("file type 40", {"Q8_0": 1}))
        self.assertIsNone(share("Q8_0", {}))

    def test_a_quantization_that_is_neither_reading_is_not_this_checks_to_refuse(self):
        phases.check_quantization("Q4_K_M", "Q8_0", "UD-IQ1_S", {"IQ1_S": 99, "Q8_0": 1}, "/m/x.gguf")  # `ok` false in the intake, every arm refused: the other check

    def a_dense_bf16_model(self, name: str = "dense.gguf") -> str:
        """The weights of a Q8_0 model with a few BF16 matrices (the shape of Qwen4-35B-A3B-UD-Q8_K_XL, 92 % Q8_0): two of them are what strata-q4 serves as Q8_0."""
        return self.a_split_file(name, [("token_embd.weight", (64, 4000), "Q8_0"), ("blk.0.attn_q.weight", (64, 32), "BF16"), ("blk.0.attn_k.weight", (33, 32), "BF16"),
                                        ("blk.0.attn_v.weight", (64, 32), "Q8_0"), ("blk.0.ffn_down_exps.weight", (64, 32, 4), "BF16"), ("blk.0.attn_norm.weight", (64,), "BF16"),
                                        ("blk.1.ple_key.weight", (64, 32), "BF16"), ("blk.1.ssm_out.weight", (64, 64), "BF16")])

    def test_what_strata_q4_serves_in_another_type_is_in_the_intake_and_its_summary(self):
        """Every start of Qwen4-35B-A3B-UD-Q8_K_XL logs 250 `native dense: <tensor> is BF16 in the file: served as Q8_0`: the intake says how many tensors of the file those are."""
        c = Campaign.create(os.path.dirname(self.c.dir), self.a_dense_bf16_model(), "Q8_0", CONTEXT, "dense")
        doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        served = doc["engines"]["strata-q4"]["requantized"]
        self.assertEqual(served, {"tensors": 2, "from": "BF16", "to": "Q8_0", "bytes": served["bytes"], "rule": phases.SERVED_AS_Q8_0_RULE, "measured": False})
        self.assertGreaterEqual(served["bytes"], 64 * 32 * 2 + 64 * 64 * 2)  # the file's own bytes of attn_q and ssm_out (and their padding)
        self.assertEqual([name for name, row in doc["engines"].items() if row["requantized"]], ["strata-q4"])  # no other engine is said to
        self.assertEqual(self.read_intake(c)["engines"]["strata-q4"]["requantized"], served)
        text = "\n".join(phases.summary(doc))
        self.assertIn("[served as another type] 2 BF16 tensors", text)
        self.assertIn("are served as Q8_0 (%s): the engine does not run the file's own numbers, and nothing measures the difference; whether that is acceptable is the user's decision" % phases.SERVED_AS_Q8_0_RULE, text)

    def test_a_file_with_no_dense_bf16_says_nothing_and_its_header_is_not_read_again(self):
        with mock.patch.object(phases.gguf, "open_model", wraps=phases.gguf.open_model) as opened:
            doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual({name: row["requantized"] for name, row in doc["engines"].items()}, {name: None for name in doc["engines"]})
        self.assertNotIn("served as another type", "\n".join(phases.summary(doc)))
        opened.assert_not_called()  # the registry knows the file already, and the check has no dense BF16 tensor to look for

    def test_a_card_that_another_engine_holds_is_said_because_the_rows_depend_on_the_memory_left(self):
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(doc["card"], {"free": True, "vram_used_bytes": 700_000_000})
        self.assertNotIn("the card is not free", "\n".join(phases.summary(doc)))
        self.write_vram(21_000_000_000)
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(doc["card"], {"free": False, "vram_used_bytes": 21_000_000_000})
        self.assertIn("WARNING the card is not free (21.0 GB of VRAM in use)", "\n".join(phases.summary(doc)))

    def test_a_card_that_cannot_be_read_is_not_an_error_of_the_intake(self):
        os.remove(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))
        doc = phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertIsNone(doc["card"])
        self.assertNotIn("the card is not free", "\n".join(phases.summary(doc)))

    def test_a_file_that_is_not_a_model_is_refused_and_the_phase_stays_pending(self):
        path = os.path.join(self.work, "notes.txt")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("not a gguf\n")
        c = Campaign.create(os.path.dirname(self.c.dir), path, "Q8_0", CONTEXT, "t4")
        with self.assertRaisesRegex(phases.PhaseError, "notes.txt is not a GGUF file"):
            phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(self.stato("t4")["phases"]["intake"]["status"], "pending")
        self.assertIsNone(self.stato("t4")["invariants"]["files"])  # nothing was hashed
        self.assertFalse(os.path.exists(os.path.join(c.dir, "intake.json")))
        self.assertEqual([entry["id"] for entry in self.registry().list()], [self.model_id])

    def test_a_registered_file_that_stopped_being_a_model_is_refused_with_the_registrys_reason(self):
        c = self.second_campaign("t6")
        phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        with open(c.state["invariants"]["model"], "w", encoding="utf-8") as stream:
            stream.write("overwritten, no longer a GGUF file\n")
        with self.assertRaisesRegex(phases.PhaseError, r"the registry holds .*t6.gguf as t6-[0-9a-f]+ but cannot read it: .* is not a GGUF file"):
            phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        self.open_phase("baseline", c)
        with self.assertRaisesRegex(phases.PhaseError, "cannot read it"):
            phases.baseline(c, self.cfg, root=self.root)

    def test_a_missing_file_is_refused(self):
        c = Campaign.create(os.path.dirname(self.c.dir), os.path.join(self.work, "gone.gguf"), "Q8_0", CONTEXT, "t5")
        with self.assertRaisesRegex(phases.PhaseError, "gone.gguf does not exist"):
            phases.intake(c, self.cfg, root=self.root, note=self.notes.append)

    def test_a_phase_that_is_done_is_not_written_over(self):
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        before = self.read_intake()
        self.c.decide("intake", "llama-vulkan only")
        with self.assertRaisesRegex(campaign.CampaignError, "intake is done"):
            phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        self.assertEqual(self.read_intake(), before)

    def test_the_summary_lines_name_the_model_the_sizes_and_every_engine(self):
        text = "\n".join(phases.summary(phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)))
        self.assertIn(self.model_id, text)
        self.assertRegex(text, r"weights [\d.]+ GiB, VRAM [\d.]+ GiB, RAM [\d.]+ GiB \([\d.]+ GiB available\)")
        self.assertIn("llama-vulkan: usable", text)
        self.assertIn("llama-hip: eligible, cannot run here: llama-hip is not built", text)
        self.assertIn("strata: not eligible: GGUF architecture 'llama' is not supported", text)

    def test_the_command_prints_the_summary_and_the_next_command(self):
        code, out, err = self.cli("intake", "t1", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("llama-vulkan: usable", out)
        self.assertIn(os.path.join(self.c.dir, "intake.json"), out)
        self.assertIn('next: scripts/overgear decide t1 intake "<what you decided>"', out)

    def test_the_command_says_one_line_and_returns_1_when_it_cannot_go_on(self):
        code, out, err = self.cli("intake", "nocampaign", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no campaign 'nocampaign'.*\n$")
        c = Campaign.create(os.path.dirname(self.c.dir), os.path.join(self.work, "gone.gguf"), "Q8_0", CONTEXT, "t5")
        code, out, err = self.cli("intake", c.state["slug"], "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*gone.gguf does not exist: the GGUF files in .* are m.gguf\n$")

    def test_the_root_option_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["intake", "--help"])
        self.assertNotIn("--root", out.getvalue())


class HashFilesTest(unittest.TestCase):
    """`hash_files`: the record intake keeps of the model files, one entry per file in the order given."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = scratch.name
        self.first = self.write("a-00001-of-00002.gguf", b"first shard\n")
        self.second = self.write("a-00002-of-00002.gguf", b"the second one, longer\n" * 3)
        self.notes: list = []

    def write(self, name: str, data: bytes) -> str:
        path = os.path.join(self.directory, name)
        with open(path, "wb") as stream:
            stream.write(data)
        return path

    def hash_files(self, paths: list) -> list:
        return phases.hash_files(paths, note=self.notes.append)

    def test_one_entry_per_path_in_the_order_given(self):
        found = self.hash_files([self.second, self.first])
        self.assertEqual([entry["path"] for entry in found], [self.second, self.first])
        for entry in found:
            status = os.stat(entry["path"])
            with open(entry["path"], "rb") as stream:
                digest = hashlib.sha256(stream.read()).hexdigest()
            self.assertEqual(entry, {"path": entry["path"], "size": status.st_size, "mtime_ns": status.st_mtime_ns, "sha256": digest})
            self.assertEqual(list(entry), ["path", "size", "mtime_ns", "sha256"])

    def test_it_says_which_file_it_hashes_and_how_big_it_is(self):
        self.hash_files([self.first, self.second])
        self.assertEqual(self.notes, ["hashing a-00001-of-00002.gguf (0.0 GB)", "hashing a-00002-of-00002.gguf (0.0 GB)"])

    def test_the_size_is_in_decimal_gigabytes(self):
        big = self.write("big.gguf", b"")
        os.truncate(big, 37_400_000_000)  # a sparse file: nothing is read from the disk, the hash is replaced
        with mock.patch.object(hashlib, "file_digest", lambda handle, algorithm: hashlib.sha256()):
            found = self.hash_files([big])
        self.assertEqual((self.notes, found[0]["size"]), (["hashing big.gguf (37.4 GB)"], 37_400_000_000))

    def test_a_relative_path_is_recorded_as_an_absolute_one(self):
        with contextlib.chdir(self.directory):
            found = self.hash_files(["a-00001-of-00002.gguf"])
        self.assertEqual(found[0]["path"], os.path.realpath(self.first))

    def test_the_page_cache_of_every_file_is_dropped_after_the_hash(self):
        calls: list = []
        real = hashlib.file_digest

        def counting(handle, algorithm):
            calls.append("hash")
            return real(handle, algorithm)

        with mock.patch.object(hashlib, "file_digest", counting), \
                mock.patch.object(gate, "drop_model_cache", lambda paths: calls.append(list(paths))):
            self.hash_files([self.first, self.second])
        self.assertEqual(calls, ["hash", "hash", [self.first, self.second]])

    def test_the_page_cache_is_dropped_also_when_a_file_cannot_be_read(self):
        with mock.patch.object(gate, "drop_model_cache") as drop, self.assertRaises(phases.PhaseError):
            self.hash_files([self.first, os.path.join(self.directory, "gone.gguf")])
        drop.assert_called_once()

    def test_a_file_that_cannot_be_read_is_a_phase_error_that_names_it(self):
        gone = os.path.join(self.directory, "gone.gguf")
        with self.assertRaisesRegex(phases.PhaseError, "^cannot hash %s: " % gone):
            self.hash_files([self.first, gone])

    def test_a_file_that_changes_while_it_is_hashed_is_refused(self):
        real = hashlib.file_digest

        def writing(handle, algorithm):
            digest = real(handle, algorithm)
            os.utime(self.first, ns=(1, 1))  # a download that is not finished, an editor
            return digest

        with mock.patch.object(hashlib, "file_digest", writing), \
                self.assertRaisesRegex(phases.PhaseError, "^%s changed while it was hashed" % self.first):
            self.hash_files([self.first])

    def test_a_note_that_fails_is_not_reported_as_an_unreadable_file(self):
        def broken(text):
            raise BrokenPipeError(errno.EPIPE, "Broken pipe")

        with mock.patch.object(gate, "drop_model_cache") as drop, self.assertRaises(BrokenPipeError):
            phases.hash_files([self.first], note=broken)
        drop.assert_called_once()

    def test_no_file_gives_no_entry(self):
        self.assertEqual(self.hash_files([]), [])


class BaselinePlanTest(PhasesBase):
    """What `baseline` makes of the matrix; the job it submits is a real process (the tests of the next class run it)."""

    def setUp(self):
        super().setUp()
        self.submitted: list = []

        def fake_submit(campaign_, argv):
            self.submitted.append(list(argv))
            campaign_.add_job("j%d" % len(self.submitted))
            return "j%d" % len(self.submitted)

        patch = mock.patch.object(jobs, "submit", fake_submit)
        patch.start()
        self.addCleanup(patch.stop)
        self.open_phase("baseline")

    def baseline(self, config=None, **kwargs) -> dict:
        return phases.baseline(self.c, config or self.cfg, root=self.root, **kwargs)

    def made(self, sid: str = "baseline") -> dict:
        return read_json(self.series_file(sid))

    def test_one_sweep_arm_per_engine_that_can_run_with_the_matrix_config(self):
        result = self.baseline(self.with_llama_hip())
        self.assertEqual((result["sid"], result["job"], result["arms"]), ("baseline", "j1", ["llama-vulkan", "llama-hip"]))
        data = self.made()
        self.assertEqual((data["sid"], data["kind"], data["order"]), ("baseline", "sweep", ["llama-vulkan", "llama-hip"]))
        self.assertEqual(data["compare"], [])  # a baseline measures, it judges nothing
        for arm, engine in zip(data["arms"], ("llama-vulkan", "llama-hip")):
            self.assertEqual((arm["name"], arm["engine"], arm["model_id"]), (engine, engine, self.model_id))
            self.assertEqual(arm["options"], {"max_context": CONTEXT})  # the context of the campaign; the rest is the matrix's row
            self.assertEqual((arm["extra_argv"], arm["env"], arm["sampled"], arm["draft_route"]), ([], {}, False, None))

    def test_a_baseline_whose_files_are_not_recorded_is_refused_before_its_phase_starts(self):
        self.c.state["invariants"]["files"] = None
        with self.assertRaisesRegex(phases.PhaseError, r"^files: the model files are not recorded: run scripts/overgear intake <slug> first$"):
            self.baseline()
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "pending")
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual(self.submitted, [])

    def test_the_job_is_the_run_of_the_series_and_is_listed_in_the_dossier(self):
        result = self.baseline()
        self.assertEqual(self.submitted, [["series", "run", "t1", "baseline"]])
        self.assertEqual(self.stato()["jobs"], [result["job"]])

    def test_the_default_workloads_are_all_of_them_that_the_context_holds(self):
        self.baseline()
        self.assertEqual(self.made()["arms"][0]["workloads"], ["w1", "w2", "w5", "u2", "u5"])  # w4's prompt does not fit CONTEXT tokens
        big = self.second_campaign("big", context=131072)
        phases.intake(big, self.cfg, root=self.root, note=self.notes.append)  # registers the model
        self.open_phase("baseline", big)
        phases.baseline(big, self.cfg, root=self.root)
        data = read_json(os.path.join(big.dir, "series", "baseline", "SERIES.json"))
        self.assertEqual(data["arms"][0]["workloads"], ["w1", "w2", "w5", "w4", "u2", "u5"])
        self.assertEqual(data["arms"][0]["options"], {"max_context": 131072})

    def test_the_brain_workload_is_not_a_default_workload(self):
        self.baseline()
        self.assertNotIn("cc", self.made()["arms"][0]["workloads"])  # its bodies are the lab's, frozen on purpose: a baseline of a lab that has none must not be refused for it

    def test_the_exactness_probe_is_not_a_default_workload(self):
        self.baseline()
        self.assertNotIn("x3", self.made()["arms"][0]["workloads"])  # a baseline measures speed, and a Strata arm may not run the probe

    def test_the_exactness_probe_is_kept_when_asked_for(self):
        self.baseline(workload_names=["w2", "x3"])
        self.assertEqual(self.made()["arms"][0]["workloads"], ["w2", "x3"])

    def test_w4_is_a_default_workload_from_the_smallest_context_that_holds_its_prompt(self):
        self.assertEqual(workloads.W4_MIN_CONTEXT, 98304)  # 96 Ki tokens: the prompt is about 89,000 tokens (a heuristic: see workloads.py)
        for context, expected in ((workloads.W4_MIN_CONTEXT - 1, False), (workloads.W4_MIN_CONTEXT, True)):
            with self.subTest(context=context):
                c = self.second_campaign("c%d" % context, context=context)
                phases.intake(c, self.cfg, root=self.root, note=self.notes.append)  # registers the model
                self.open_phase("baseline", c)
                phases.baseline(c, self.cfg, root=self.root)
                data = read_json(os.path.join(c.dir, "series", "baseline", "SERIES.json"))
                self.assertEqual("w4" in data["arms"][0]["workloads"], expected)

    def test_the_workloads_asked_for_are_kept_as_they_are(self):
        self.baseline(workload_names=["u2", "w4", "w2"])
        self.assertEqual(self.made()["arms"][0]["workloads"], ["u2", "w4", "w2"])

    def test_an_unknown_workload_is_refused_and_leaves_nothing(self):
        with self.assertRaisesRegex(phases.PhaseError, "unknown workload 'w9'"):
            self.baseline(workload_names=["w2", "w9"])
        with self.assertRaisesRegex(phases.PhaseError, "names no workload"):
            self.baseline(workload_names=[])
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual((self.submitted, self.stato()["jobs"]), ([], []))
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "pending")

    def test_sampled_too_adds_a_sampled_arm_of_each_engine(self):
        result = self.baseline(self.with_llama_hip(), sampled_too=True, workload_names=["w2"])
        self.assertEqual(result["arms"], ["llama-vulkan", "llama-vulkan-sampled", "llama-hip", "llama-hip-sampled"])
        sampled = {arm["name"]: arm["sampled"] for arm in self.made()["arms"]}
        self.assertEqual(sampled, {"llama-vulkan": False, "llama-vulkan-sampled": True, "llama-hip": False, "llama-hip-sampled": True})

    def test_an_engine_that_is_eligible_and_cannot_run_is_left_out_and_said(self):
        result = self.baseline()
        self.assertEqual(result["arms"], ["llama-vulkan"])
        self.assertEqual(list(result["left_out"]), ["llama-hip"])
        self.assertRegex(result["left_out"]["llama-hip"][0], "llama-hip is not built")

    def test_engines_asked_for_are_the_only_arms(self):
        self.assertEqual(self.baseline(self.with_llama_hip(), engines=["llama-hip"])["arms"], ["llama-hip"])

    def test_an_engine_asked_for_that_cannot_run_is_refused_with_the_reason(self):
        with self.assertRaisesRegex(phases.PhaseError, "llama-hip cannot run .*: llama-hip is not built"):
            self.baseline(engines=["llama-vulkan", "llama-hip"])
        with self.assertRaisesRegex(phases.PhaseError, "strata cannot run .*: GGUF architecture"):
            self.baseline(engines=["strata"])
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual(self.submitted, [])

    def test_an_engine_nobody_knows_is_refused_with_the_list(self):
        with self.assertRaisesRegex(phases.PhaseError, "unknown engine 'vulkan'.*llama-vulkan"):
            self.baseline(engines=["vulkan"])
        with self.assertRaisesRegex(phases.PhaseError, "unknown engine 'comfyui'"):
            self.baseline(engines=["comfyui"])

    def test_an_engine_named_twice_is_refused_before_the_phase_starts(self):
        with self.assertRaisesRegex(phases.PhaseError, "engine 'llama-vulkan' is named twice in --engines"):
            self.baseline(engines=["llama-vulkan", "llama-vulkan"])
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual((self.submitted, self.stato()["phases"]["baseline"]["status"]), ([], "pending"))

    def test_a_series_that_cannot_be_made_leaves_the_phase_pending(self):
        os.makedirs(self.series_dir("baseline"))  # what series.check refuses and nothing before it does
        with self.assertRaisesRegex(series.SeriesError, "series 'baseline' exists"):
            self.baseline()
        self.assertEqual((self.submitted, self.stato()["phases"]["baseline"]["status"]), ([], "pending"))

    def test_what_the_memory_left_now_says_against_an_engine_refuses_it_when_the_card_is_free(self):
        self.short_of_memory()
        with self.assertRaisesRegex(phases.PhaseError, r"no engine can run .*llama-vulkan \(.*of weights do not fit"):
            self.baseline()
        with self.assertRaisesRegex(phases.PhaseError, r"llama-vulkan cannot run .* at context 8192: .* of weights do not fit"):
            self.baseline(engines=["llama-vulkan"])
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual((self.submitted, self.stato()["phases"]["baseline"]["status"]), ([], "pending"))

    def test_with_the_card_in_use_the_same_problem_is_a_warning_and_the_engine_stays(self):
        # the launcher's own engine holds the card and its RAM: the reading is pessimistic, the arm decides again after the reservation
        self.short_of_memory()
        self.card_in_use()
        result = self.baseline()
        self.assertEqual(result["arms"], ["llama-vulkan"])
        self.assertEqual(list(result["warnings"]), ["llama-vulkan"])
        self.assertRegex(result["warnings"]["llama-vulkan"][0], "of weights do not fit")
        self.assertEqual(list(result["left_out"]), ["llama-hip"])  # not built stands whatever the memory is
        self.assertEqual(self.submitted, [["series", "run", "t1", "baseline"]])
        self.assertEqual(self.made()["order"], ["llama-vulkan"])

    def test_with_the_launchers_engine_counted_the_same_problem_refuses_the_engine_with_the_card_in_use(self):
        self.short_of_memory()
        self.card_in_use()
        with mock.patch.object(launcher, "engine_pid", return_value=4242), mock.patch.object(hardware, "process_ram_mib", return_value=1):
            with self.assertRaisesRegex(phases.PhaseError, r"no engine can run .*llama-vulkan \(.*of weights do not fit"):
                self.baseline()
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual((self.submitted, self.stato()["phases"]["baseline"]["status"]), ([], "pending"))
        with mock.patch.object(launcher, "engine_pid", return_value=4242), mock.patch.object(hardware, "process_ram_mib", return_value=30000):
            self.assertEqual(self.baseline()["warnings"], {})  # the engine's RAM comes back: the engine fits

    def test_an_engine_asked_for_stays_with_the_card_in_use_and_a_card_that_cannot_be_read_is_not_free(self):
        self.short_of_memory()
        self.card_in_use()
        result = self.baseline(engines=["llama-vulkan"], workload_names=["w2"])
        self.assertEqual((result["arms"], list(result["warnings"])), (["llama-vulkan"], ["llama-vulkan"]))
        os.remove(os.path.join(self.root, "sys/class/drm/card1/device/mem_info_vram_used"))
        os.rename(self.series_dir("baseline"), self.series_dir("baseline") + "-first")
        result = self.baseline(engines=["llama-vulkan"], workload_names=["w2"])
        self.assertEqual((result["arms"], list(result["warnings"])), (["llama-vulkan"], ["llama-vulkan"]))

    def test_what_stands_whatever_the_memory_is_refuses_with_the_card_in_use_too(self):
        self.short_of_memory()
        self.card_in_use()
        with self.assertRaisesRegex(phases.PhaseError, "llama-hip cannot run .*: llama-hip is not built"):
            self.baseline(engines=["llama-hip"])
        with self.assertRaisesRegex(phases.PhaseError, "strata cannot run .*: GGUF architecture"):
            self.baseline(engines=["strata"])
        config = self.series_config()
        config["llama"]["llama-vulkan"]["server_bin"] = os.path.join(self.work, "not-built")
        with self.assertRaisesRegex(phases.PhaseError, r"no engine can run .*llama-vulkan \(llama-vulkan is not built"):
            self.baseline(config)
        self.assertEqual((self.submitted, self.stato()["phases"]["baseline"]["status"]), ([], "pending"))

    def test_with_the_card_in_use_and_enough_memory_there_is_nothing_to_warn_of(self):
        self.card_in_use()
        self.assertEqual(self.baseline()["warnings"], {})

    def test_no_engine_that_can_run_the_model_is_an_error_that_says_why_each_cannot(self):
        config = self.series_config()
        config["llama"]["llama-vulkan"]["server_bin"] = os.path.join(self.work, "not-built")
        with self.assertRaisesRegex(phases.PhaseError, r"no engine can run .* at context 8192: .*llama-vulkan \(llama-vulkan is not built.*llama-hip \("):
            self.baseline(config)
        self.assertFalse(os.path.exists(self.series_dir("baseline")))
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "pending")

    def test_the_model_must_be_registered(self):
        c = self.second_campaign()
        self.open_phase("baseline", c)
        with self.assertRaisesRegex(phases.PhaseError, "is not registered: run `scripts/overgear intake t2`"):
            phases.baseline(c, self.cfg, root=self.root)

    def test_the_phase_is_started_and_refused_while_an_earlier_one_has_no_decision(self):
        fresh = self.second_campaign()
        phases.intake(fresh, self.cfg, root=self.root, note=self.notes.append)  # registered and running, not decided
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            phases.baseline(fresh, self.cfg, root=self.root)
        self.assertFalse(os.path.exists(os.path.join(fresh.dir, "series")))
        self.baseline()
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "running")

    def test_a_second_baseline_is_refused_because_the_series_exists(self):
        self.baseline()
        with self.assertRaisesRegex(series.SeriesError, "series 'baseline' exists"):
            self.baseline()
        self.assertEqual(len(self.submitted), 1)

    def test_the_rules_are_the_defaults_and_not_frozen(self):
        self.baseline()
        self.assertTrue(os.path.exists(os.path.join(self.series_dir("baseline"), "RULES.json")))
        self.assertFalse(os.path.exists(os.path.join(self.series_dir("baseline"), "RULES.lock")))


class EngineChoiceTest(unittest.TestCase):
    """`phases._engines` on rows made by hand: the file gates, the build and the memory left now each say no in their own way."""

    @staticmethod
    def row(supported: bool = True, **findings) -> dict:
        """A row that cannot run: `findings` names the gates that failed (kind "model" or "resource") and the warnings."""
        gates = [{"code": code, "ok": False, "hard": True, "kind": kind, "params": {}, "message": message}
                 for code, (kind, message) in findings.items() if kind in ("model", "resource")]
        warnings = [{"code": "engine_not_built", "params": {}, "message": findings["engine_not_built"][1]}] if "engine_not_built" in findings else []
        return {"eligible": False, "supported": supported, "runnable": False, "gates": gates, "warnings": warnings}

    def rows(self) -> dict:
        ok = {"eligible": True, "supported": True, "runnable": True, "gates": [], "warnings": []}
        return {"fits": ok,
                "tight": self.row(memory=("resource", "weights do not fit")),
                "unbuilt": self.row(engine_not_built=("warning", "unbuilt is not built")),
                "other": self.row(supported=False, architecture=("model", "not for this architecture"))}

    def test_with_the_memory_judged_it_refuses_like_any_other_problem_and_says_so_when_it_leaves_an_engine_out(self):
        chosen, left_out, warned = phases._engines(self.rows(), None, "m", 8192, judge_memory=True)
        self.assertEqual((chosen, warned), (["fits"], {}))
        self.assertEqual(left_out, {"tight": ["weights do not fit"], "unbuilt": ["unbuilt is not built"]})  # "other" is not the model's engine

    def test_without_the_memory_judged_what_the_memory_says_is_a_warning_of_the_engine_that_stays(self):
        chosen, left_out, warned = phases._engines(self.rows(), None, "m", 8192, judge_memory=False)
        self.assertEqual(chosen, ["fits", "tight"])
        self.assertEqual(left_out, {"unbuilt": ["unbuilt is not built"]})
        self.assertEqual(warned, {"tight": ["weights do not fit"]})

    def test_engines_asked_for_follow_the_same_rule_and_keep_their_order(self):
        self.assertEqual(phases._engines(self.rows(), ["tight", "fits"], "m", 8192, judge_memory=False), (["tight", "fits"], {}, {"tight": ["weights do not fit"]}))
        with self.assertRaisesRegex(phases.PhaseError, "tight cannot run m at context 8192: weights do not fit"):
            phases._engines(self.rows(), ["fits", "tight"], "m", 8192, judge_memory=True)
        with self.assertRaisesRegex(phases.PhaseError, "unbuilt cannot run m at context 8192: unbuilt is not built"):
            phases._engines(self.rows(), ["unbuilt"], "m", 8192, judge_memory=False)

    def test_an_engine_named_twice_is_refused_by_its_name(self):
        with self.assertRaisesRegex(phases.PhaseError, "engine 'fits' is named twice in --engines"):
            phases._engines(self.rows(), ["fits", "fits"], "m", 8192, judge_memory=True)

    def test_when_nothing_can_run_every_engine_gives_its_reasons(self):
        rows = {name: row for name, row in self.rows().items() if name != "fits"}
        with self.assertRaisesRegex(phases.PhaseError, r"no engine can run m at context 8192: tight \(weights do not fit\); unbuilt \(unbuilt is not built\); "
                                                       r"other \(not for this architecture\)"):
            phases._engines(rows, None, "m", 8192, judge_memory=True)
        chosen, _, warned = phases._engines(rows, None, "m", 8192, judge_memory=False)
        self.assertEqual((chosen, warned), (["tight"], {"tight": ["weights do not fit"]}))  # the memory alone is not a reason to give up


class BaselineCommandTest(PhasesBase):
    def setUp(self):
        super().setUp()
        self.open_phase("baseline")
        patch = mock.patch.object(jobs, "submit", lambda campaign_, argv: campaign_.add_job("j1") or "j1")
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(jobs, "announce", lambda campaign_, job_id: print("announced %s" % job_id))
        patch.start()
        self.addCleanup(patch.stop)

    def test_it_prints_the_series_the_arms_and_the_job(self):
        code, out, err = self.cli("baseline", "t1", "--root", self.root, "--workloads", "w2,u2")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("created series baseline: sweep, order llama-vulkan\n", out)
        self.assertIn("workloads: w2 u2\n", out)
        self.assertIn("left out: llama-hip (llama-hip is not built", out)
        self.assertIn(self.series_file("baseline"), out)
        self.assertIn("announced j1", out)  # the lines of jobs.announce: the job id and the wait command
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "running")

    def test_a_warning_of_the_memory_left_now_is_printed_with_the_engine(self):
        self.short_of_memory()
        self.card_in_use()
        code, out, err = self.cli("baseline", "t1", "--root", self.root, "--workloads", "w2")
        self.assertEqual((code, err), (0, ""))
        self.assertRegex(out, r"(?m)^warning: llama-vulkan: .* of weights do not fit: .* are usable; other programs hold 20027 MiB of the card \(judged on the memory left now, and the card is not free "
                              r"or cannot be read: the arm decides again when it starts, after the GPU was reserved\)$")
        self.assertIn("left out: llama-hip (llama-hip is not built", out)

    def test_the_rules_of_the_series_are_given_with_rule(self):
        code, out, err = self.cli("baseline", "t1", "--root", self.root, "--workloads", "w2", "--rule", "ready_timeout_s=1200", "--rule", "runs=7")
        self.assertEqual((code, err), (0, ""))
        written = read_json(os.path.join(self.series_dir("baseline"), "RULES.json"))
        self.assertEqual((written["ready_timeout_s"], written["runs"]), (1200, 7))

    def test_the_own_model_as_driver_is_refused_at_once_and_nothing_is_made(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            code, out, err = self.cli("baseline", "t1", "--root", self.root, "--workloads", "w2")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the model that drives you \(%s\) is this campaign's own model: .*\n$" % self.model_id)
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "pending")
        self.assertEqual(self.stato()["jobs"], [])
        self.assertFalse(os.path.exists(self.series_dir("baseline")))

    def test_another_driver_starts_the_baseline(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": "claude-opus"}):
            code, out, err = self.cli("baseline", "t1", "--root", self.root, "--workloads", "w2")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "running")

    def test_a_rule_that_is_refused_leaves_the_phase_pending(self):
        code, out, err = self.cli("baseline", "t1", "--root", self.root, "--workloads", "w2", "--rule", "runs=3.5")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: rules key runs must be an integer at least 1, got 3.5\n$")
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "pending")
        self.assertFalse(os.path.exists(self.series_dir("baseline")))

    def test_the_options_reach_the_plan(self):
        code, out, err = self.cli("baseline", "t1", "--root", self.root, "--engines", "llama-vulkan", "--sampled-too", "--workloads", "w2")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(read_json(self.series_file("baseline"))["order"], ["llama-vulkan", "llama-vulkan-sampled"])
        self.assertIn("sweep, order llama-vulkan llama-vulkan-sampled\n", out)

    def test_what_cannot_go_on_is_one_line_and_code_1(self):
        for argv, pattern in ((("--engines", "nope"), r"unknown engine 'nope'"),
                              (("--engines", "llama-hip"), r"llama-hip cannot run"),
                              (("--workloads", "w9"), r"unknown workload 'w9'"),
                              (("--workloads", ","), r"no workload")):
            with self.subTest(argv=argv):
                code, out, err = self.cli("baseline", "t1", "--root", self.root, *argv)
                self.assertEqual((code, out), (1, ""))
                self.assertRegex(err, r"^overgear: .*" + pattern + r".*\n$")
        self.assertFalse(os.path.exists(self.series_dir("baseline")))

    def test_the_root_option_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["baseline", "--help"])
        self.assertNotIn("--root", out.getvalue())
        self.assertIn("--sampled-too", out.getvalue())


class JobsOfPhasesBase(PhasesBase, JobsBase):
    """The series that the phase commands make are run by detached jobs, on the fake machine (the job's own `--root`)."""

    def setUp(self):
        super().setUp()
        self.submitted: list = []
        real = jobs.submit

        def submit(campaign_, argv):
            self.submitted.append(list(argv))
            job_id = real(campaign_, list(argv) + ["--root", self.root])  # the job is a process of its own: it reads the fake machine too
            self.addCleanup(self.kill, job_id)
            return job_id

        patch = mock.patch.object(jobs, "submit", submit)
        patch.start()
        self.addCleanup(patch.stop)


class BaselineRunTest(JobsOfPhasesBase):
    def test_the_job_runs_the_baseline_to_a_result_that_lists_the_arms(self):
        self.open_phase("baseline")
        result = phases.baseline(self.c, self.cfg, root=self.root, workload_names=["w2"])
        self.assertEqual(self.stato()["jobs"], [result["job"]])
        self.assertEqual(self.job(result["job"])["argv"], ["series", "run", "t1", "baseline", "--root", self.root])
        code, log = self.wait(result["job"])
        self.assertEqual(code, 0, log)
        self.assertEqual(self.job(result["job"])["state"], "done")
        self.assertEqual(self.progress("baseline")["finished"], ["llama-vulkan"])
        with open(os.path.join(self.series_dir("baseline"), "RESULT.md"), encoding="utf-8") as stream:
            text = stream.read()
        self.assertRegex(text, r"\| llama-vulkan \| w2 \| 5 \| [\d.]+ \[[\d.]+-[\d.]+\] \| [\d.]+ \|")
        self.assertEqual(self.stato()["phases"]["baseline"]["status"], "running")

    def test_next_says_wait_while_the_job_runs_and_decide_after(self):
        self.open_phase("baseline")
        result = phases.baseline(self.c, self.cfg, root=self.root, workload_names=["w2"])
        self.assertEqual(self.c.next_step(), "scripts/overgear wait t1 %s" % result["job"])
        self.assertEqual(self.wait(result["job"])[0], 0)
        self.assertEqual(self.c.next_step(), 'scripts/overgear decide t1 baseline "<what you decided>"')


class ConfirmTest(JobsOfPhasesBase):
    def setUp(self):
        super().setUp()
        self.open_phase("confirm")

    def confirm(self, sid: str = "s1", old=None, new=None, workload_names=("u2", "u5"), targets=None, **kwargs) -> dict:
        return phases.confirm(self.c, self.cfg, sid, old or self.spec_file("A"), new or self.spec_file("B"), list(workload_names),
                              targets or {}, root=self.root, **kwargs)

    def test_it_makes_an_abba_and_submits_its_run(self):
        result = self.confirm(targets={"u2": 20.0})
        self.assertEqual((result["sid"], result["arms"]), ("s1", ["A1", "B1", "B2", "A2"]))
        data = read_json(self.series_file("s1"))
        self.assertEqual((data["kind"], data["order"]), ("abba", ["A1", "B1", "B2", "A2"]))
        self.assertEqual(data["compare"], [{"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2", "u5"], "targets": {"u2": 20.0}}])
        self.assertEqual(result["warnings"], {})
        self.assertEqual(self.submitted, [["series", "run", "t1", "s1"]])
        self.assertEqual(self.stato()["jobs"], [result["job"]])
        self.assertEqual(self.stato()["phases"]["confirm"]["status"], "running")

    def test_the_job_runs_it_to_a_verdict_in_the_order_a_b_b_a(self):
        self.at_the_engines_pace()
        job_id = self.confirm(old=self.spec_file("A"), new=self.spec_file("B", "--fake-chunk-delay-s", "0.05"), workload_names=("w2",),
                              without_primary="the order of the arms and their verdict are what this tests")["job"]  # w2 asks one prompt: a quarter of the requests of the two rotations
        code, log = self.wait(job_id, minutes=3)
        self.assertEqual(code, 0, log)
        self.assertEqual(self.progress("s1")["finished"], ["A1", "B1", "B2", "A2"])
        res = read_json(os.path.join(self.series_dir("s1"), "RESULT.json"))
        self.assertEqual(res["compare"][0]["w2"]["word"], "slower")  # B's chunks come at two fifths of A's pace

    def test_a_set_without_the_owners_own_prose_and_code_is_refused_and_nothing_is_made(self):
        """The template said `--workloads <w2,u2>` and a driver that filled it judged prose only: of the 38 real A-B-B-A series with `u2` and `u5` evaluated, 4 gains were dropped (all `no
        difference` on `u2`) and 3 losses kept (`w4` slower) by that set. `confirm` takes the workloads that the decision rule keeps a change for, or a written reason."""
        for names, missing in ((("w2",), "u2 and u5 are"), (("w2", "u2"), "u5 is"), (("u5", "w4"), "u2 is"), (("w1", "w2", "w5", "w4"), "u2 and u5 are")):
            with self.subTest(names=names):
                with self.assertRaisesRegex(phases.PhaseError, r"^confirm judges the workloads that the decision rule of the campaign keeps a change for, `u2` and `u5` \(overgear/docs/procedure/08-confirm\.md\): %s "
                                                               r"not in --workloads %s;" % (missing, ",".join(names))):
                    self.confirm(sid="s9", workload_names=names)
                self.assertFalse(os.path.exists(self.series_dir("s9")))
                self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["confirm"]["status"]), ([], [], "pending"))
        code, out, err = self.cli("confirm", "t1", "s9", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "w2,u2", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: confirm judges the workloads .*`u2` and `u5`.*u5 is not in --workloads w2,u2;.*--without-primary.*\n$")

    def test_a_reason_in_words_lets_a_series_judge_without_one_of_them_and_the_journal_keeps_it(self):
        """A drafter that only code shows is compared on `u5`: 8 of the 58 real A-B-B-A series (the DFlash 2 ones of qwen4-q8-1m) had no `u2`."""
        for blank in ("", "  "):
            with self.subTest(blank=blank):
                code, out, err = self.cli("confirm", "t1", "s9", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "u5,w4", "--without-primary", blank, "--root", self.root)
                self.assertEqual(code, 1)
                self.assertIn("u2 is not in --workloads u5,w4", err)
        code, out, err = self.cli("confirm", "t1", "s1", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "u5,w4",
                                  "--without-primary", "a drafter only code shows", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(read_json(self.series_file("s1"))["compare"][0]["workloads"], ["u5", "w4"])
        with open(os.path.join(self.c.dir, "DIARIO.md"), encoding="utf-8") as stream:
            journal = stream.read()
        self.assertIn("series s1 judged u5, w4 without u2: a drafter only code shows", journal)

    def test_a_phase_before_it_without_a_decision_refuses_and_makes_nothing(self):
        c = self.second_campaign()
        own = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)["model"]["id"]  # its model is registered and its files recorded: the arms are its own
        with self.assertRaisesRegex(campaign.CampaignError, "intake has no decision"):
            phases.confirm(c, self.cfg, "s1", self.spec_file("A", model_id=own), self.spec_file("B", model_id=own), ["u2", "u5"], {}, root=self.root)
        self.assertFalse(os.path.exists(os.path.join(c.dir, "series")))
        self.assertEqual(self.submitted, [])

    def test_what_the_series_refuses_makes_no_series_and_no_job(self):
        a, b = self.spec_file("A"), self.spec_file("B")
        for old, new, workload_names, targets, pattern in (
                (a, a, ["w2"], {}, "twice"),
                (a, os.path.join(self.work, "none.json"), ["w2"], {}, "none.json"),
                (a, b, ["w9"], {}, "workload"),
                (a, b, ["w2"], {"u2": 1.0}, "target")):
            with self.subTest(pattern=pattern), self.assertRaisesRegex(series.SeriesError, pattern):
                phases.confirm(self.c, self.cfg, "s9", old, new, workload_names, targets, root=self.root)
            self.assertFalse(os.path.exists(self.series_dir("s9")))
            self.assertEqual(self.stato()["phases"]["confirm"]["status"], "pending")  # a refusal leaves the phase as it was
        self.assertEqual((self.submitted, self.stato()["jobs"]), ([], []))

    def test_the_command_prints_the_series_and_the_job_and_takes_targets(self):
        code, out, err = self.cli("confirm", "t1", "s1", "--old", self.spec_file("A"), "--new", self.spec_file("B"),
                                  "--workloads", "w2,u2,u5", "--target", "u2=100", "--target", "w2=20.5", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("created series s1: abba, order A1 B1 B2 A2\n", out)
        self.assertIn(self.series_file("s1"), out)
        self.assertIn("job j1 started", out)
        self.assertIn("scripts/overgear wait t1 j1", out)
        self.assertEqual(read_json(self.series_file("s1"))["compare"][0]["targets"], {"u2": 100.0, "w2": 20.5})
        self.assertEqual(self.job("j1")["argv"][:4], ["series", "run", "t1", "s1"])

    def test_the_rules_it_is_given_are_written_and_a_bad_one_is_refused_before_the_phase_starts(self):
        phases.confirm(self.c, self.cfg, "s1", self.spec_file("A"), self.spec_file("B"), ["u2", "u5"], {}, root=self.root,
                       rule_overrides={"runs": 3, "targets": {"u2": 100}})
        written = read_json(os.path.join(self.series_dir("s1"), "RULES.json"))
        self.assertEqual((written["runs"], written["targets"], written["warmup"]), (3, {"u2": 100}, 1))
        self.c = campaign.Campaign.open(os.path.dirname(self.c.dir), "t1")
        for overrides in ({"runs": 2.5}, {"max_hold_minute": 240}, {"guard": 3}):
            with self.subTest(overrides=overrides), self.assertRaises(rules.RulesError):
                phases.confirm(self.c, self.cfg, "s9", self.spec_file("A"), self.spec_file("B"), ["w2"], {}, root=self.root,
                               rule_overrides=overrides)
            self.assertFalse(os.path.exists(self.series_dir("s9")))
        self.assertEqual(self.submitted, [["series", "run", "t1", "s1"]])  # the refusals started nothing

    def test_the_command_takes_rule_words_and_refuses_a_misspelled_one_in_one_line(self):
        code, out, err = self.cli("confirm", "t1", "s1", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "u2,u5",
                                  "--rule", "runs=3", "--rule", "guard.mem_available_min_gib=4", "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        written = read_json(os.path.join(self.series_dir("s1"), "RULES.json"))
        self.assertEqual((written["runs"], written["guard"]["mem_available_min_gib"]), (3, 4))
        code, out, err = self.cli("confirm", "t1", "s9", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "w2",
                                  "--rule", "max_hold_minute=240", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: unknown rules key max_hold_minute\n$")
        self.assertFalse(os.path.exists(self.series_dir("s9")))

    def test_the_own_model_as_driver_is_refused_before_the_phase_starts_and_no_job_is_submitted(self):
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": self.model_id}):
            with self.assertRaisesRegex(handoff.HandoffError, r"the model that drives you \(%s\)" % self.model_id):
                self.confirm(sid="s9")
            code, out, err = self.cli("confirm", "t1", "s9", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "w2",
                                      "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the model that drives you \(%s\) is this campaign's own model: .*\n$" % self.model_id)
        self.assertFalse(os.path.exists(self.series_dir("s9")))
        self.assertEqual(self.stato()["phases"]["confirm"]["status"], "pending")
        self.assertEqual((self.submitted, self.stato()["jobs"]), ([], []))

    def test_the_command_needs_old_new_and_workloads(self):
        a = self.spec_file("A")
        for argv in (("--new", a, "--workloads", "w2"), ("--old", a, "--workloads", "w2"), ("--old", a, "--new", a)):
            with self.subTest(argv=argv):
                code, out, err = self.cli("confirm", "t1", "s1", *argv)
                self.assertEqual(code, 2)
                self.assertIn("required", err)

    def test_the_command_refuses_in_one_line_with_code_1(self):
        a, b = self.spec_file("A"), self.spec_file("B")
        code, out, err = self.cli("confirm", "t1", "s9", "--old", a, "--new", a, "--workloads", "w2", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*twice.*\n$")
        code, out, err = self.cli("confirm", "t1", "s9", "--old", a, "--new", b, "--workloads", "w2", "--target", "w2", "--root", self.root)
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*w=value.*\n$")
        self.assertEqual(self.submitted, [])


class ConfirmPlanTest(PhasesBase):
    """What `confirm` checks of the two arms before it starts the phase, against the registry and the matrix (no job is run)."""

    def setUp(self):
        super().setUp()
        self.submitted: list = []

        def fake_submit(campaign_, argv):
            self.submitted.append(list(argv))
            campaign_.add_job("j%d" % len(self.submitted))
            return "j%d" % len(self.submitted)

        patch = mock.patch.object(jobs, "submit", fake_submit)
        patch.start()
        self.addCleanup(patch.stop)
        patch = mock.patch.object(jobs, "announce", lambda campaign_, job_id: print("announced %s" % job_id))
        patch.start()
        self.addCleanup(patch.stop)
        self.open_phase("confirm")

    def confirm(self, old=None, new=None) -> dict:
        return phases.confirm(self.c, self.cfg, "s1", old or self.spec_file("A"), new or self.spec_file("B"), ["u2", "u5"], {}, root=self.root)

    def refused(self, pattern: str, **kwargs) -> None:
        with self.assertRaisesRegex(phases.PhaseError, pattern):
            self.confirm(**kwargs)
        self.assertFalse(os.path.exists(self.series_dir("s1")))
        self.assertEqual((self.submitted, self.stato()["jobs"], self.stato()["phases"]["confirm"]["status"]), ([], [], "pending"))

    def test_an_arm_that_the_first_hold_would_refuse_is_refused_before_the_phase_starts(self):
        self.refused("no usable registered model 'nonexistent'", old=self.spec_file("X", model_id="nonexistent"))
        self.refused("unknown engine 'strata-nope'", new=self.spec_file("X", engine="strata-nope"))
        self.refused("llama-hip cannot run .*: llama-hip is not built", new=self.spec_file("X", engine="llama-hip"))
        self.refused("options: unknown llama-vulkan option 'nope'", new=self.spec_file("X", options={"max_context": CONTEXT, "nope": 1}))

    def test_an_arms_config_patch_is_the_config_its_row_is_checked_against(self):
        def patch(kv_type: str) -> dict:
            return {"llama": {"llama-vulkan": {"kv_type": kv_type}}}

        self.refused("config_patch: .*kv_type must be one of", new=self.spec_file("X", config_patch=patch("f32")))
        result = self.confirm(new=self.spec_file("X", config_patch=patch("q8_0")))
        self.assertEqual(result["arms"], ["A1", "X1", "X2", "A2"])

    def test_two_good_arms_are_made_and_submitted(self):
        result = self.confirm()
        self.assertEqual((result["arms"], result["warnings"]), (["A1", "B1", "B2", "A2"], {}))
        self.assertEqual(self.submitted, [["series", "run", "t1", "s1"]])

    def test_what_the_memory_left_now_says_against_an_arm_refuses_it_when_the_card_is_free(self):
        self.short_of_memory()
        self.refused("llama-vulkan cannot run .*: .* of weights do not fit")

    def test_with_the_card_in_use_it_is_a_warning_of_each_arm_and_they_stay(self):
        self.short_of_memory()
        self.card_in_use()
        result = self.confirm()
        self.assertEqual(sorted(result["warnings"]), ["A", "B"])
        self.assertRegex(result["warnings"]["A"], "llama-vulkan cannot run .*: .* of weights do not fit")
        self.assertEqual(self.submitted, [["series", "run", "t1", "s1"]])
        self.assertEqual(self.stato()["phases"]["confirm"]["status"], "running")

    def test_what_stands_whatever_the_memory_is_refuses_with_the_card_in_use_too(self):
        self.short_of_memory()
        self.card_in_use()
        self.refused("llama-hip cannot run .*llama-hip is not built", new=self.spec_file("X", engine="llama-hip"))

    def test_the_command_prints_a_warning_for_each_arm_that_the_memory_doubts(self):
        self.short_of_memory()
        self.card_in_use()
        code, out, err = self.cli("confirm", "t1", "s1", "--old", self.spec_file("A"), "--new", self.spec_file("B"), "--workloads", "u2,u5",
                                  "--root", self.root)
        self.assertEqual((code, err), (0, ""))
        for arm in ("A", "B"):
            self.assertRegex(out, r"(?m)^warning: arm %s: llama-vulkan cannot run .*: .* are usable; other programs hold 20027 MiB of the card \(judged on the memory left now, and "
                                  r"the card is not free or cannot be read: the arm decides again when it starts, after the GPU was reserved\)$" % arm)

    def test_the_root_option_is_not_in_the_help(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["confirm", "--help"])
        self.assertNotIn("--root", out.getvalue())


class CheckArmsTest(PhasesBase):
    """`phases.check_arms` hands the adapter's K/V type to `arms.check_additions`, so that a draft K/V flag on a target that is not f16 is
    refused when a series is planned, not when the arm starts."""

    def flagged(self, name: str = "x", **fields) -> arms.ArmSpec:
        return self.spec(name=name, extra_argv=["-ctkd", "q8_0"], workloads=["w2"], **fields)

    def test_a_draft_kv_flag_is_refused_when_the_configured_kv_type_is_not_f16(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        with self.assertRaisesRegex(phases.PhaseError, r"^arm 'x': -ctkd is refused: .*; the K/V type of this arm is q8_0$"):
            phases.check_arms(self.cfg, [self.flagged()], self.root, self.c)

    def test_the_same_flag_is_allowed_on_an_f16_target(self):
        self.assertEqual(phases.check_arms(self.cfg, [self.flagged()], self.root, self.c), {})

    def test_the_arms_own_kv_type_patch_decides_over_the_configured_one(self):
        patch = lambda kv_type: {"llama": {"llama-vulkan": {"kv_type": kv_type}}}
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        self.assertEqual(phases.check_arms(self.cfg, [self.flagged(config_patch=patch("f16"))], self.root, self.c), {})
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "f16"
        with self.assertRaisesRegex(phases.PhaseError, "the K/V type of this arm is q8_0"):
            phases.check_arms(self.cfg, [self.flagged(config_patch=patch("q8_0"))], self.root, self.c)

    def test_a_kv_type_is_judged_as_the_one_that_the_model_gets(self):
        """Heads of 80 values, which no quantized type can pack: the target runs f16 whatever is configured, so a draft type of f16 is no other type, and a patch for q8_0 is refused at the plan."""
        c = self.second_campaign("odd", **{"llama.embedding_length": 2560, "llama.attention.head_count": 32})
        model_id = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)["model"]["id"]
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q4_0"
        self.assertEqual(phases.check_arms(self.cfg, [self.spec(model_id=model_id, extra_argv=["-ctkd", "f16"])], self.root, c), {})
        with self.assertRaisesRegex(phases.PhaseError, r"^arm 'a1': config_patch llama\.llama-vulkan\.kv_type q8_0 is refused: .* a head of this model has 80$"):
            phases.check_arms(self.cfg, [self.spec(model_id=model_id, config_patch={"llama": {"llama-vulkan": {"kv_type": "q8_0"}}})], self.root, c)

    def launchers_engine(self, ram_mib=30000, pid=4242):
        """The launcher's own engine runs (its pid is what `GET /api/status` says) and holds `ram_mib` of anonymous RAM."""
        for patch in (mock.patch.object(launcher, "engine_pid", return_value=pid),
                      mock.patch.object(hardware, "process_ram_mib", return_value=ram_mib)):
            patch.start()
            self.addCleanup(patch.stop)

    def test_the_ram_the_launchers_engine_holds_is_added_back_to_the_reading_the_matrix_decides_on(self):
        seen = []
        real = arms.check_arm

        def spy(app, spec, reading, memory=True, measured=None):
            if memory:  # the planned launch of the arm (`check_launch`) asks again, on the machine as it is, with no judgement of the memory
                seen.append((reading["ram_available_mib"], memory))
            return real(app, spec, reading, memory, measured)

        raw = hardware.probe(self.root)["ram_available_mib"]
        with mock.patch.object(arms, "check_arm", spy):
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)
            self.launchers_engine(ram_mib=30000)
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)
        self.assertEqual(seen, [(raw, True), (raw + 30000, True)])  # no engine: the machine as it is; an engine: as it will be after the hand-over

    def test_what_does_not_fit_once_the_launchers_engine_stops_is_refused_at_plan_time_with_the_card_in_use(self):
        self.short_of_memory()
        self.card_in_use()
        self.assertEqual(list(phases.check_arms(self.cfg, [self.spec()], self.root, self.c)), ["a1"])  # no engine named: only a warning, the arm decides later
        self.launchers_engine(ram_mib=1)  # it gives back too little: what does not fit now does not fit then
        with self.assertRaisesRegex(phases.PhaseError, r"^llama-vulkan cannot run .*: .* of weights do not fit"):
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)

    def test_an_engine_that_ends_while_the_card_is_read_refuses_nothing(self):
        """The reading has the VRAM of an engine that is gone when the card is looked at: on 2026-12-29 that refused for good a cure whose start had just run at the same context."""
        self.short_of_memory()
        self.card_in_use()
        real = phases._machine

        def last_moment(config, root):
            reading = real(config, root)
            self.write_vram(0)
            return reading

        with mock.patch.object(phases, "_machine", last_moment):
            self.assertRegex(phases.check_arms(self.cfg, [self.spec()], self.root, self.c)["a1"], "of weights do not fit")  # a warning: whoever has just had the card asks again
        with self.assertRaisesRegex(phases.PhaseError, "of weights do not fit"):  # free before and after: the reading is the machine's own
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)

    def test_what_fits_once_the_launchers_engine_stops_is_neither_refused_nor_warned_of(self):
        self.short_of_memory()  # 1 GiB left: the weights do not fit in what is available now
        self.card_in_use()
        self.assertEqual(list(phases.check_arms(self.cfg, [self.spec()], self.root, self.c)), ["a1"])
        self.launchers_engine(ram_mib=30000)  # the engine's own 30 GB come back at the hand-over
        self.assertEqual(phases.check_arms(self.cfg, [self.spec()], self.root, self.c), {})

    def test_a_context_past_the_trained_length_is_refused_at_plan_time_whoever_holds_the_card(self):
        """llama-server gives a slot no more than the length that the model was trained for: with another program on the card the arm got a warning of the memory left now and stayed, and the
        first start of its series refused it."""
        c = self.second_campaign("trained", **{"llama.context_length": CONTEXT // 2})
        self.short_of_memory()
        self.card_in_use()
        doc = phases.intake(c, self.cfg, root=self.root, note=self.notes.append)
        said = "max_context 8192 does not fit: 8192 tokens are wanted and 4096 is the most llama-vulkan serves here: the model's trained length"
        self.assertEqual(doc["engines"]["llama-vulkan"]["problems"], [said])
        self.assertRegex(doc["engines"]["llama-vulkan"]["memory_problems"][0], "of weights do not fit")
        with self.assertRaisesRegex(phases.PhaseError, "^llama-vulkan cannot run .*: %s$" % said):
            phases.check_arms(self.cfg, [self.spec(model_id=doc["model"]["id"])], self.root, c)

    def test_an_engine_whose_ram_cannot_be_read_does_not_make_the_memory_a_refusal(self):
        self.short_of_memory()
        self.card_in_use()
        self.launchers_engine(ram_mib=None)  # the process is gone, or its /proc cannot be read: the reading is not the machine's after the hand-over
        self.assertEqual(list(phases.check_arms(self.cfg, [self.spec()], self.root, self.c)), ["a1"])

    def test_a_card_that_is_in_use_by_something_else_stays_a_warning(self):
        self.short_of_memory()
        self.card_in_use()
        with mock.patch.object(launcher, "engine_pid", return_value=None):  # the launcher has no engine, or does not answer
            self.assertEqual(list(phases.check_arms(self.cfg, [self.spec()], self.root, self.c)), ["a1"])

    def test_it_is_refused_at_plan_time_by_confirm_and_leaves_the_phase_pending(self):
        self.cfg["llama"]["llama-vulkan"]["kv_type"] = "q8_0"
        self.open_phase("confirm")
        with self.assertRaisesRegex(phases.PhaseError, "-ctkd is refused"):
            phases.confirm(self.c, self.cfg, "s1", self.spec_file("A"), self.spec_file("B", "-ctkd", "q8_0"), ["w2"], {}, root=self.root)
        self.assertEqual(self.stato()["phases"]["confirm"]["status"], "pending")
        self.assertFalse(os.path.exists(self.series_dir("s1")))

    def test_an_engine_that_an_update_broke_is_the_machines_error_and_no_fault_of_the_arm(self):
        """A `PhaseError` is read as the arm's fault: `improve` refused the cure for good, and a screen left the candidate out."""
        self.break_engine()
        with self.assertRaisesRegex(arms.EngineBroken, "manca la libreria libvulkan.so.1"):
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)
        with self.assertRaises(arms.EngineBroken):
            phases.check_launch(self.c, self.cfg, [self.spec()], self.root)
        self.open_phase("confirm")
        with self.assertRaises(arms.EngineBroken):
            phases.confirm(self.c, self.cfg, "s1", self.spec_file("A"), self.spec_file("B"), ["w2"], {}, root=self.root)
        self.assertEqual(self.stato()["phases"]["confirm"]["status"], "pending")
        self.assertFalse(os.path.exists(self.series_dir("s1")))

    def test_an_arm_that_breaks_what_the_campaign_promised_is_refused_at_plan_time_and_not_in_the_hold(self):
        """`arms.check_invariants` runs in the hold, after the reservation stopped the launcher's engine; the series of confirm, screen and profile passed it unread."""
        invariants = self.c.state["invariants"]
        other_context = self.spec(options={"max_context": CONTEXT * 2})
        with self.assertRaisesRegex(phases.PhaseError, r"^context: -c is %d, the campaign's context is %d$" % (CONTEXT * 2, CONTEXT)):
            phases.check_arms(self.cfg, [other_context], self.root, self.c)
        invariants["quant"] = "Q4_K_M"
        with self.assertRaisesRegex(phases.PhaseError, r"^quantization: .* has general.file_type Q8_0 in its header and no quantization word in its name, the campaign's quantization is Q4_K_M$"):
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)
        invariants["quant"] = "Q8_0"
        recorded, invariants["files"] = invariants["files"], None
        with self.assertRaisesRegex(phases.PhaseError, r"^files: the model files are not recorded: run scripts/overgear intake <slug> first$"):
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)
        invariants["files"] = [{**recorded[0], "size": recorded[0]["size"] + 1}]
        with self.assertRaisesRegex(phases.PhaseError, r"^files: .* changed since intake"):
            phases.check_arms(self.cfg, [self.spec()], self.root, self.c)
        invariants["files"] = recorded
        self.assertEqual(phases.check_arms(self.cfg, [self.spec()], self.root, self.c), {})
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "check")))  # nothing was written

    def test_confirm_refuses_an_arm_at_another_context_and_leaves_the_phase_pending(self):
        self.open_phase("confirm")
        with self.assertRaisesRegex(phases.PhaseError, r"^context: -c is %d, the campaign's context is %d$" % (CONTEXT * 2, CONTEXT)):
            phases.confirm(self.c, self.cfg, "s1", self.spec_file("A"), self.spec_file("B", options={"max_context": CONTEXT * 2}), ["w2"], {}, root=self.root)
        self.assertEqual(self.stato()["phases"]["confirm"]["status"], "pending")
        self.assertFalse(os.path.exists(self.series_dir("s1")))


class CampaignForModelTest(PhasesBase):
    """`phases.campaign_for_model`: a campaign for a registered model without the intake, as an exam run makes one."""

    def test_campaign_for_model_hashes_once(self):
        entry = self.registry().get(self.model_id)
        with mock.patch.object(phases, "hash_files", wraps=phases.hash_files) as hashing:
            made = phases.campaign_for_model(self.cfg, self.model_id, CONTEXT, "exams-e1-t1", note=self.notes.append)
        hashing.assert_called_once()
        self.assertEqual(hashing.call_args.args[0], entry["descriptor"]["files"])
        with open(self.model, "rb") as stream:
            digest = hashlib.sha256(stream.read()).hexdigest()
        reread = Campaign.open(os.path.dirname(self.c.dir), "exams-e1-t1")
        self.assertEqual(reread.state, made.state)
        invariants = reread.state["invariants"]
        self.assertEqual((invariants["model"], invariants["quant"], invariants["context"]), (entry["path"], "Q8_0", CONTEXT))
        self.assertEqual([(each["path"], each["size"], each["sha256"]) for each in invariants["files"]],
                         [(os.path.abspath(self.model), os.path.getsize(self.model), digest)])
        self.assertIn("hashing m.gguf", " ".join(self.notes))
        # what an arm needs of the campaign: a series of the registered model runs in it
        self.assertEqual(sorted(os.listdir(made.dir)), ["DIARIO.md", "PIANO.md", "stato.json"])

    def test_a_slug_that_exists_is_refused_before_anything_is_hashed(self):
        with mock.patch.object(phases, "hash_files", wraps=phases.hash_files) as hashing:
            with self.assertRaisesRegex(campaign.CampaignError, "campaign 't1' exists"):
                phases.campaign_for_model(self.cfg, self.model_id, CONTEXT, "t1")
        hashing.assert_not_called()

    def test_a_model_that_is_not_registered_is_refused_and_makes_no_campaign(self):
        with self.assertRaisesRegex(phases.PhaseError, "no registered model 'nothing'"):
            phases.campaign_for_model(self.cfg, "nothing", CONTEXT, "exams-e1-nothing")
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.c.dir), "exams-e1-nothing")))

    def test_a_model_whose_file_cannot_be_hashed_leaves_no_campaign(self):
        os.unlink(self.model)
        with self.assertRaises(phases.PhaseError):
            phases.campaign_for_model(self.cfg, self.model_id, CONTEXT, "exams-e1-t1")
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.c.dir), "exams-e1-t1")))

    def test_the_context_is_the_campaigns(self):
        with self.assertRaisesRegex(campaign.CampaignError, "context must be a positive integer"):
            phases.campaign_for_model(self.cfg, self.model_id, 0, "exams-e1-t1")
        self.assertFalse(os.path.exists(os.path.join(os.path.dirname(self.c.dir), "exams-e1-t1")))


if __name__ == "__main__":
    unittest.main()

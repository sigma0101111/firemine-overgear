"""Tests of the `drafters` phase and of the draft vocabulary job.

Nothing leaves the machine and no model runs: Hugging Face is the fake server of fake_hf.py on loopback, the launcher is the fake of test_launcher.py on loopback, and
`scripts/make-mtp-vocab.py` is replaced by a fake script (through `drafters.MAKE_VOCAB`) that writes what the real one writes. The campaigns, the registry, the models
directory and the repository (its `firemine/mtp_vocab/` and its README) are temporary.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from unittest import mock

from firemine import config as firemine_config, matrix, modelname, registry as firemine_registry
from overgear import campaign, cli, drafters, fsio, jobs, paths, trees
from overgear.campaign import Campaign, CampaignError

from tests.launcher import fixtures

from . import documents
from .fake_hf import FakeHf
from .test_launcher import FakeLauncher

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SHA = "a" * 40
LIST_IDS = 40  # the ids the fake script writes into a list
README = """# MTP draft vocabularies

One file per tokenizer.

| File | Models | Made |
|---|---|---|
| `gpt2-qwen35-248320.txt` | Qwen3.6-35B-A3B | 2026-10-29, 65536 ids |
| `gpt2-qwen4-248320.txt` | Qwen4-35B-A3B | 2026-12-04, 65536 ids |

Make a list with `scripts/make-mtp-vocab.py`.
"""

# What the real make-mtp-vocab.py leaves, in the way it leaves it (its arguments, its files), recording each call: which step, its arguments, FIREMINE_API_KEY, whether the GPU
# lock was held by another process when it started, and its pid. FAKE_MODE `fail:<step>` makes a step fail, `hang:<step>` make it wait, `bad-list` makes `list` write text that
# is not ids, `racing-list` makes it also write the file the list is copied to.
FAKE_SCRIPT = r'''#!/usr/bin/env python3
import fcntl, json, os, sys, time
record, lock = os.environ["FAKE_RECORD"], os.environ["FAKE_LOCK"]
step = sys.argv[1]
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
held = None
with open(lock, "a") as handle:
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = False
    except BlockingIOError:
        held = True
with open(record, "a") as stream:
    stream.write(json.dumps({"step": step, "args": args, "api_key": os.environ.get("FIREMINE_API_KEY"), "lock_held": held, "pid": os.getpid()}) + "\n")
mode = os.environ.get("FAKE_MODE", "")
if mode == "fail:" + step:
    print("boom in " + step)
    sys.exit(3)
if mode == "hang:" + step:
    time.sleep(60)
if step == "answers":
    open(os.path.join(args["--out"], "answers.txt"), "w").write("an answer\n")
    print("100/100")
elif step == "text":
    for kind in ("italian", "english", "code"):
        open(os.path.join(args["--out"], "text-%s.txt" % kind), "w").write(kind)
    print("3 texts")
elif step == "list":
    if mode == "bad-list":
        open(args["--out"], "w").write("not ids\n")
    else:
        open(args["--out"], "w").write("".join("%d\n" % i for i in range(LIST_IDS)))
    if mode == "racing-list":
        open(os.environ["FAKE_RACE"], "w").write("1\n")
    print("%s: %d ids" % (args["--out"], LIST_IDS))
'''.replace("LIST_IDS", str(LIST_IDS))


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class DraftersBase(unittest.TestCase):
    """A temporary XDG_CACHE_HOME (the campaign root and the lab), a models directory with a Qwen4-35B-A3B test model registered, a repository with `firemine/mtp_vocab/`, a
    fake Hugging Face on loopback, and a fake launcher on loopback."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        for patch in (mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.tmp, "xdg")}),):
            patch.start()
            self.addCleanup(patch.stop)
        os.environ.pop("OVERGEAR_JOB", None)
        self.models = os.path.join(self.tmp, "models")
        self.beside = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        self.data_dir = os.path.join(self.tmp, "data")
        self.repo = os.path.join(self.tmp, "repo")
        self.lists = os.path.join(self.repo, "firemine", "mtp_vocab")
        for directory in (self.beside, self.data_dir, self.lists):
            os.makedirs(directory)
        with open(os.path.join(self.lists, "README.md"), "w", encoding="utf-8") as handle:
            handle.write(README)
        # the llama.cpp engines of the launcher's configuration: the first pair carries firemine's patches, the second does not (firemine.config.defaults)
        self.config = {"data_dir": self.data_dir, "models_dir": self.models, "host": "127.0.0.1", "port": 1, "api_key": None,
                       "llama": {"llama-vulkan": {"patched": True}, "llama-hip": {"patched": True}, "llama-next-vulkan": {"patched": False}, "llama-next-hip": {"patched": False}}}
        self.record = os.path.join(self.tmp, "record.jsonl")
        self.script = os.path.join(self.tmp, "make-mtp-vocab.py")
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(FAKE_SCRIPT)
        self.tokenize = os.path.join(self.tmp, "llama-tokenize")
        with open(self.tokenize, "w", encoding="utf-8") as handle:
            handle.write("#!/bin/sh\n")
        os.chmod(self.tokenize, 0o755)
        for patch in (mock.patch.object(trees, "REPO_ROOT", self.repo), mock.patch.object(matrix, "MTP_VOCAB_DIR", self.lists),
                      mock.patch.object(drafters, "MAKE_VOCAB", self.script), mock.patch.object(drafters, "TOKENIZE", self.tokenize),
                      mock.patch.object(drafters, "RESERVATION_GRACE_S", 0.3), mock.patch.object(drafters, "RESERVATION_POLL_S", 0.02),
                      mock.patch.object(drafters, "STEP_POLL_S", 0.05),
                      mock.patch.object(firemine_config, "load", side_effect=lambda *args, **kwargs: self.config),
                      mock.patch.dict(os.environ, {"FAKE_RECORD": self.record, "FAKE_LOCK": paths.gpu_lock_path(), "FAKE_RACE": os.path.join(self.lists, "gpt2-qwen4-1000.txt")})):
            patch.start()
            self.addCleanup(patch.stop)
        self.hf = FakeHf()
        self.addCleanup(self.hf.close)
        self.fake = None
        self.reservation = lambda status_calls: None  # what /api/status shows as `gpu_reservation`, from the number of status requests so far
        self.target_path = fixtures.qwen4_gguf(self.beside)
        self.descriptor = self.register(self.target_path)

    # the model and its campaign
    def register(self, path: str) -> dict:
        registry = firemine_registry.Registry(self.data_dir)
        descriptor = registry.describe(path)
        registry.add(descriptor)
        return descriptor

    def register_other(self, directory: str, stem: str, **metadata) -> dict:
        """Another Qwen4-35B-A3B test model in `<models>/<directory>/`, registered (`metadata` changes its header; None drops a key)."""
        path = os.path.join(self.models, directory)
        os.makedirs(path)
        return self.register(fixtures.qwen4_gguf(path, stem=stem, **metadata))

    @staticmethod
    def rows(*engines: str, **others) -> dict:
        """The engine rows of an `intake.json` that the model suits and runs on (`supported`, `runnable`): `engines`; `others` are by name the rows of engines it does not suit."""
        return {**{name: {"supported": True, "runnable": True} for name in engines}, **{name: {"supported": False, "runnable": False} for name in others}}

    def next_only(self) -> dict:
        """The engine rows of a model that only the second llama.cpp pair reads (Mistral 5 Nano): the first pair's architecture gate refuses it."""
        return {**self.rows("llama-next-vulkan", "llama-next-hip", **{"llama-vulkan": 0, "llama-hip": 0})}

    def make_campaign(self, slug: str = "m1", descriptor: dict | None = None, intake: str = "done", skip_earlier: bool = True, engines: dict | None = None) -> Campaign:
        """A campaign for the registered model, its intake closed (`done`, `running` or `pending`), quality and engines skipped (when the intake is done and `skip_earlier`), and its
        `intake.json`, whose engine rows are `engines` (the first llama.cpp pair and strata-q4 run the model by default, the second llama.cpp pair does not suit it)."""
        descriptor = descriptor or self.descriptor
        if engines is None:
            engines = {**self.rows("llama-vulkan", "llama-hip", "strata-q4"), "llama-next-vulkan": {"supported": False, "runnable": False},
                       "llama-next-hip": {"supported": False, "runnable": False}}
        c = Campaign.create(paths.campaign_root(), descriptor["path"], "Q3_K_XL", 4096, slug)
        if intake != "pending":
            c.start_phase("intake")
            fsio.write_json(os.path.join(c.dir, "intake.json"), {"slug": slug, "model": {"id": descriptor["id"], "name": descriptor["name"], "path": descriptor["path"],
                                                                                          "arch": descriptor["arch"], "mtp": descriptor["mtp"]}, "engines": engines})
        if intake == "done":
            c.decide("intake", "ok")
            if skip_earlier:
                c.skip("quality", "not run in this test")
                c.skip("engines", "not run in this test")
        return c

    def write_list(self, ids: int = 700, name: str = "gpt2-qwen4-1000.txt") -> str:
        path = os.path.join(self.lists, name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("".join("%d\n" % i for i in range(ids)))
        return path

    def drafters(self, slug: str = "m1", **kwargs) -> dict:
        return drafters.drafters(slug, self.config, base_url=self.hf.url, note=lambda text: None, **kwargs)

    def add_drafter_repo(self, repo: str = "RadixArk/Qwen4-35B-A3B-DFlash2-GGUF", files: dict | None = None, **kwargs) -> str:
        self.hf.add_repo(repo, SHA, files or {"DFlash2-Q8_0.gguf": b"gguf", "config.json": b"{}"}, **kwargs)
        return repo

    def put_drafter(self, repo: str = "RadixArk/Qwen4-35B-A3B-DFlash2-GGUF", name: str = "DFlash2-Q8_0.gguf", **metadata) -> str:
        """A DFlash2 drafter GGUF where `fetch` would put `name` of `repo`."""
        directory = os.path.join(self.models, repo.split("/", 1)[-1])
        os.makedirs(directory, exist_ok=True)
        return fixtures.dflash2_gguf(directory, name, **metadata)

    # the launcher
    def serve(self, ready: bool = True, api_key: str | None = None) -> FakeLauncher:
        """A launcher whose engine serves the campaign's model (`ready`) or is stopped; `self.reservation` says whether a reservation stands."""
        self.status_calls = 0

        def reply(path, n, body):
            if path == "/api/status":
                self.status_calls += 1
                return 200, {"engine": {"state": "ready" if ready else "stopped", "model_id": self.descriptor["id"] if ready else None}, "gpu_reservation": self.reservation(self.status_calls)}
            if path == "/v1/chat/completions":
                return 200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": "."}}]}
            return 404, {"error": {"code": "no_route", "message": path}}

        self.fake = FakeLauncher(reply, with_body=True)
        self.addCleanup(self.fake.close)
        self.config["port"] = int(self.fake.url.rsplit(":", 1)[1])
        self.config["api_key"] = api_key
        return self.fake

    def calls(self) -> list:
        """What the fake script recorded, call by call."""
        if not os.path.exists(self.record):
            return []
        return [json.loads(line) for line in slurp(self.record).splitlines()]

    # the command line
    def run_cli(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def files(self, c: Campaign) -> tuple:
        return os.path.join(c.dir, "drafters", "DRAFTERS.json"), os.path.join(c.dir, "drafters", "DRAFTERS.md")

    def diario(self, c: Campaign) -> str:
        return slurp(os.path.join(c.dir, "DIARIO.md"))


class NamesTest(unittest.TestCase):
    def test_the_search_name_is_the_models_name_without_its_quantization_and_the_marker_words(self):
        for name, base in (("Qwen4-35B-A3B-UD-Q3_K_XL-heretic", "Qwen4-35B-A3B"), ("Qwen4-35B-A3B-Abliterated", "Qwen4-35B-A3B"), ("Qwen4 35B A3B test", "Qwen4 35B A3B test"),
                           ("Gemma-4-E4B-Q8_0.gguf", "Gemma-4-E4B"), ("Model-GGUF", "Model"), ("m-heretic-Q4_K_M-00001-of-00003.gguf", "m"),
                           ("Foo-BF16-HERETIC", "Foo"), ("Qwen3.6-35B-A3B-UD-IQ3_XXS", "Qwen3.6-35B-A3B"), ("Qwen3.5-9B-Uncensored-i1-GGUF", "Qwen3.5-9B"), ("Kimi-K3.imatrix-Q4_K_M.gguf", "Kimi-K3")):
            with self.subTest(name):
                self.assertEqual(drafters.base_name(name), base)

    def test_the_search_name_is_made_with_the_stem_of_the_one_rule_of_a_models_name(self):
        """`firemine.modelname.stem` and `joined` are the helpers of the rule that the classifier names a model by: the search name is made with them and no copy of them stays here."""
        with mock.patch.object(modelname, "stem", return_value=" Foo-bar- heretic ") as stem:
            self.assertEqual(drafters.base_name("whatever.gguf"), "Foo-bar")
        stem.assert_called_once_with("whatever.gguf")
        self.assertEqual([name for name in ("_SHARD", "_MOE_TAIL", "_stem", "_joined") if hasattr(drafters, name)], [])

    def test_a_quantization_that_is_two_words_leaves_nothing_of_itself(self):
        """`MXFP4_MOE` is llama.cpp's name of one quantization: the `_MOE` after `MXFP4` is not a word of the model's name."""
        self.assertEqual(drafters.base_name("NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"), "NemoChonk-Nano-95B-A7B")

    def test_a_model_is_called_by_its_headers_name_only_when_that_is_the_files(self):
        nano = "/m/NemoChonk-Nano-95B-A7B-Heretic-GGUF/MXFP4_MOE/NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf"
        for name, path, called in (
                ("Hf_Nano_Src", nano, "NemoChonk-Nano-95B-A7B-Heretic"),  # what the publisher's tool wrote: no word of it but `Nano` is the file's
                ("Qwen4-35B-A3B", "/m/Qwen4-35B-A3B-UD-Q8_K_XL-heretic-00001-of-00002.gguf", "Qwen4-35B-A3B"),
                ("Huihui Qwen3.5 4B Abliterated", "/m/Huihui-Qwen3.5-4B-abliterated.Q8_0.gguf", "Huihui Qwen3.5 4B Abliterated"),
                ("DeepSeek-V4.1-Flash-1214", "/m/DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf", "DeepSeek-V4.1-Flash-1214"),
                ("Qwen4 35B A3B test", "/m/Qwen4-35B-A3B-UD-Q3_K_XL-heretic-00001-of-00002.gguf", "Qwen4-35B-A3B heretic"),  # `test` is not a word of the file's
                (None, "/m/Gemma-4-E4B-Q8_0.gguf", "Gemma-4-E4B"), ("", "/m/Gemma-4-E4B-Q8_0.gguf", "Gemma-4-E4B")):
            with self.subTest(name):
                self.assertEqual(drafters.model_name(name, path), called)
        self.assertEqual(drafters.model_name(None, "/m/Q8_0.gguf"), "Q8_0.gguf")  # nothing is left of a name that is only a quantization: the file's name as it is

    def test_the_counts_of_a_report_are_in_plain_plurals(self):
        self.assertEqual([drafters._plural(count, "repository") for count in (0, 1, 2)], ["0 repositories", "1 repository", "2 repositories"])
        self.assertEqual(drafters._plural(2, "model"), "2 models")

    def test_nothing_left_of_a_name_is_an_error(self):
        with self.assertRaisesRegex(drafters.DraftersError, "cannot make a search name"):
            drafters.base_name("heretic-Q8_0.gguf")

    def test_the_queries_are_the_four_of_the_plan(self):
        self.assertEqual(drafters.DRAFTER_QUERIES, ("{base} dflash", "{base} eagle", "{base} draft", "{base} mtp"))

    def test_the_list_file_is_named_by_the_tokenizer(self):
        self.assertEqual(drafters.vocab_name({"vocab": {"model": "gpt2", "pre": "qwen4", "size": 1000}}), "gpt2-qwen4-1000.txt")
        for vocab in ({"model": "gpt2", "pre": None, "size": 1000}, {"model": None, "pre": "x", "size": 1}, {"model": "gpt2", "pre": "x", "size": None}, {}):
            self.assertIsNone(drafters.vocab_name({"vocab": vocab}))
        self.assertIsNone(drafters.vocab_name({}))


class MtpTest(DraftersBase):
    def test_a_model_with_an_mtp_head_and_a_list_proposes_the_mtp_arm(self):
        c = self.make_campaign()
        listed = self.write_list(700)
        doc = self.drafters()
        self.assertTrue(doc["mtp"]["head"])
        self.assertEqual(doc["mtp"]["vocab"]["path"], listed)
        self.assertEqual(doc["mtp"]["vocab"]["ids"], 700)
        self.assertEqual(doc["mtp"]["vocab_name"], "gpt2-qwen4-1000.txt")
        self.assertIsNone(doc["mtp"]["command"])
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}])
        json_path, md_path = self.files(c)
        self.assertEqual(read_json(json_path), json.loads(json.dumps(doc)))
        self.assertIn("700 ids", slurp(md_path))
        self.assertIn("MTP head: yes, draft vocabulary gpt2-qwen4-1000.txt (700 ids)", "\n".join(drafters.summary_lines(doc)))

    def test_a_model_without_a_list_names_the_vocab_command(self):
        c = self.make_campaign()
        doc = self.drafters()
        self.assertTrue(doc["mtp"]["head"])
        self.assertIsNone(doc["mtp"]["vocab"])
        self.assertEqual(doc["mtp"]["command"], "scripts/overgear drafters-vocab m1")
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}])  # the head drafts without a list too, only slower
        text = slurp(self.files(c)[1])
        self.assertIn("scripts/overgear drafters-vocab m1", text)
        self.assertIn("firemine/mtp_vocab/gpt2-qwen4-1000.txt", text)

    def test_a_model_without_an_mtp_head_has_no_mtp_arm_and_no_command(self):
        descriptor = self.register_other("Other", "Qwen4-nohead", **{"qwen4exp.nextn_predict_layers": None})
        self.assertFalse(descriptor["mtp"])
        self.make_campaign(descriptor=descriptor)
        doc = self.drafters()
        self.assertFalse(doc["mtp"]["head"])
        self.assertIsNone(doc["mtp"]["command"])
        self.assertIsNone(doc["mtp"]["vocab"])
        self.assertEqual(doc["arms"], [])
        self.assertIn("MTP head: none", "\n".join(drafters.summary_lines(doc)))

    def test_a_header_that_does_not_name_the_tokenizer_has_no_command(self):
        descriptor = self.register_other("Anon", "Qwen4-anon", **{"tokenizer.ggml.pre": None})
        c = self.make_campaign(descriptor=descriptor)
        doc = self.drafters()
        self.assertTrue(doc["mtp"]["head"])
        self.assertIsNone(doc["mtp"]["vocab_name"])
        self.assertIsNone(doc["mtp"]["command"])
        self.assertIn("does not name the tokenizer", slurp(self.files(c)[1]))


class UnpatchedBuildTest(DraftersBase):
    """The draft vocabulary is a patch of the first llama.cpp: a model that only the second one (the build without patches) runs has the head and no use for a list."""

    def test_a_model_that_only_the_unpatched_builds_run_reports_the_head_and_offers_no_command(self):
        c = self.make_campaign(engines=self.next_only())
        doc = self.drafters()
        self.assertTrue(doc["mtp"]["head"])
        self.assertEqual(doc["mtp"]["vocab_name"], "gpt2-qwen4-1000.txt")  # the header names the tokenizer: only the build has no use for the list
        self.assertIsNone(doc["mtp"]["vocab"])
        self.assertEqual(doc["mtp"]["builds"], {"reads": [], "no_port": [], "unpatched": ["llama-next-vulkan", "llama-next-hip"]})
        self.assertEqual(doc["mtp"]["unread"], "llama-next-vulkan and llama-next-hip have none of firemine's patches")
        self.assertIsNone(doc["mtp"]["command"])
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}])  # the head drafts on that build too, with the whole LM head
        summary = "\n".join(drafters.summary_lines(doc))
        self.assertIn("MTP head: yes, but no engine that runs the model reads a draft vocabulary for it (llama-next-vulkan and llama-next-hip have none of firemine's patches)", summary)
        self.assertNotIn("drafters-vocab", summary)
        text = slurp(self.files(c)[1])
        self.assertIn("have none of firemine's patches", text)
        self.assertIn("`drafters-vocab` refuses the model", text)
        self.assertNotIn("scripts/overgear drafters-vocab m1", text)
        self.assertEqual(read_json(self.files(c)[0]), json.loads(json.dumps(doc)))

    def test_a_list_that_exists_is_not_the_use_of_a_build_that_has_no_patch(self):
        self.make_campaign(engines=self.next_only())
        self.write_list(700)
        doc = self.drafters()
        self.assertEqual(doc["mtp"]["vocab"]["ids"], 700)  # the file system has it, as it is a fact of the repository
        self.assertTrue(doc["mtp"]["unread"])
        self.assertIn("no list is made for it", "\n".join(drafters.summary_lines(doc)))

    def test_one_engine_with_the_patches_that_suits_or_runs_the_model_keeps_the_command(self):
        for number, (name, rows) in enumerate((("both pairs run it", self.rows("llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip")),
                                               ("the first pair suits it and is not built", {**self.next_only(), "llama-hip": {"supported": True, "runnable": False}}),
                                               ("the first pair runs it with no row of the second", self.rows("llama-vulkan")))):
            with self.subTest(name):
                slug = "m%d" % number
                self.make_campaign(slug=slug, engines=rows)
                doc = self.drafters(slug)
                self.assertIsNone(doc["mtp"]["unread"])
                self.assertEqual(doc["mtp"]["command"], "scripts/overgear drafters-vocab %s" % slug)

    def test_a_patched_build_whose_source_has_no_port_for_the_architecture_has_no_use_for_a_list(self):
        build = os.path.join(self.tmp, "build")
        os.makedirs(os.path.join(build, "bin"))
        for name in ("llama-vulkan", "llama-hip"):
            self.config["llama"][name]["server_bin"] = os.path.join(build, "bin", "llama-server")
        arch = {"reads": "qwen35\nqwen4exp\n", "no_port": "qwen35\n"}
        for number, (key, names) in enumerate(arch.items()):
            with self.subTest(key):
                fsio.write_text(os.path.join(build, "draft-vocabulary.txt"), names)
                slug = "m%d" % number
                c = self.make_campaign(slug=slug, engines=self.rows("llama-vulkan", "llama-hip"))
                doc = self.drafters(slug)
                self.assertEqual(doc["mtp"]["builds"], {"reads": [], "no_port": [], "unpatched": [], key: ["llama-vulkan", "llama-hip"]})
                self.assertEqual(doc["mtp"]["command"], "scripts/overgear drafters-vocab m0" if key == "reads" else None)
        self.assertEqual(doc["mtp"]["unread"], "no patch of llama-vulkan and llama-hip teaches the graph of qwen4exp to read it")
        self.assertIn("until a patch does for `qwen4exp` what `scripts/llama-patches/0007` does for qwen35", slurp(self.files(c)[1]))

    def test_the_rows_are_the_intakes_and_the_patches_the_configurations(self):
        # an engine of the rows that the configuration does not know as llama.cpp's (a Strata engine) is no build here, and nothing is said of the list of a model that no llama.cpp engine suits
        self.make_campaign(engines=self.rows("strata-q4", "strata", **{"llama-next-vulkan": 0, "llama-vulkan": 0}))
        doc = self.drafters()
        self.assertEqual(doc["mtp"]["builds"], {"reads": [], "no_port": [], "unpatched": []})
        self.assertIsNone(doc["mtp"]["unread"])
        # the build's setting is the configuration's: the second pair patched, and the model it only reads is back to the first case
        self.config["llama"]["llama-next-vulkan"]["patched"] = True
        self.make_campaign(slug="m2", engines=self.rows("llama-next-vulkan", "llama-next-hip", **{"llama-vulkan": 0, "llama-hip": 0}))
        doc = self.drafters("m2")
        self.assertEqual(doc["mtp"]["builds"], {"reads": ["llama-next-vulkan"], "no_port": [], "unpatched": ["llama-next-hip"]})
        self.assertEqual(doc["mtp"]["command"], "scripts/overgear drafters-vocab m2")

    def test_an_intake_without_engine_rows_or_a_configuration_that_is_no_true_or_false_is_refused(self):
        self.make_campaign()
        path = os.path.join(Campaign.open(paths.campaign_root(), "m1").dir, "intake.json")
        intake = read_json(path)
        for bad in (None, [], {"llama-vulkan": {"supported": True}}, {"llama-vulkan": "yes"}):
            with self.subTest(engines=bad):
                fsio.write_json(path, {**intake, "engines": bad})
                with self.assertRaisesRegex(drafters.DraftersError, "its engines are not rows with `supported` and `runnable`"):
                    self.drafters()
        fsio.write_json(path, intake)
        self.config["llama"]["llama-vulkan"]["patched"] = "false"
        with self.assertRaisesRegex(drafters.DraftersError, "llama.llama-vulkan.patched .* is not true or false"):
            self.drafters()
        self.assertFalse(os.path.exists(self.files(Campaign.open(paths.campaign_root(), "m1"))[0]))  # refused before the phase started


class Dflash2Test(DraftersBase):
    def test_a_fitting_dflash2_gguf_on_disk_proposes_the_dflash2_arm(self):
        c = self.make_campaign()
        self.write_list()
        repo = self.add_drafter_repo()
        local = self.put_drafter(repo)
        doc = self.drafters()
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}, {"drafter": "dflash2"}])
        self.assertEqual(doc["dflash2"]["drafter"]["path"], local)
        self.assertEqual((doc["dflash2"]["drafter"]["hidden_size"], doc["dflash2"]["drafter"]["block_size"], doc["dflash2"]["drafter"]["target_layers"]), (2048, 8, [20, 24, 28, 32, 36]))
        self.assertIsNone(doc["dflash2"]["problem"])
        entry = doc["published"][0]
        gguf = next(item for item in entry["ggufs"] if item["path"] == "DFlash2-Q8_0.gguf")
        self.assertEqual((gguf["on_disk"], gguf["dflash2"], gguf["fits"], gguf["quant"]), (local, True, True, "Q8_0"))
        self.assertEqual(entry["fetch"], [])  # it is on disk: nothing to fetch
        self.assertIsNone(entry["find"])
        self.assertIn(local, slurp(self.files(c)[1]))

    def test_a_model_with_no_head_has_no_dflash2_arm_because_that_drafter_is_the_base_s_own(self):
        # a GGUF with no MTP head drafts with the DFlash2 drafter that fits it by default (matrix._llama_drafting): the baseline measures it, and an arm that asks for it
        # again would repeat the base in a series of the GPU
        descriptor = self.register_other("Other", "Qwen4-nohead", **{"qwen4exp.nextn_predict_layers": None})
        c = self.make_campaign(descriptor=descriptor)
        local = self.put_drafter()
        doc = self.drafters()
        self.assertEqual(doc["dflash2"]["drafter"]["path"], local)
        self.assertEqual(doc["arms"], [])
        text = slurp(self.files(c)[1])
        self.assertIn("The launcher drafts with `%s`" % local, text)
        self.assertIn("by default", text)
        self.assertIn("arms: none", "\n".join(drafters.summary_lines(doc)))

    def test_the_drafter_of_a_model_with_a_head_is_one_the_launcher_uses_when_asked(self):
        c = self.make_campaign()
        local = self.put_drafter()
        self.drafters()
        text = slurp(self.files(c)[1])
        self.assertIn("The MTP head is the launcher's default; it drafts with `%s`" % local, text)
        self.assertIn("when a start asks for `drafter` `dflash2`", text)

    def test_a_drafter_that_does_not_fit_is_not_proposed(self):
        self.make_campaign()
        repo = self.add_drafter_repo()
        self.put_drafter(repo, **{"dflash.embedding_length": 2560})
        doc = self.drafters()
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}])
        self.assertIsNone(doc["dflash2"]["drafter"])
        self.assertIn("no drafter fits", doc["dflash2"]["problem"])
        gguf = doc["published"][0]["ggufs"][0]
        self.assertEqual((gguf["dflash2"], gguf["fits"]), (True, False))
        self.assertIn("drafter file on disk: no drafter fits", "\n".join(drafters.summary_lines(doc)))

    def test_a_dspark_drafter_is_an_arm_of_its_own_kind(self):
        c = self.make_campaign()
        local = fixtures.dspark_gguf(self.beside)
        doc = self.drafters()
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}, {"drafter": "dspark"}])
        self.assertEqual((doc["dflash2"]["drafter"]["path"], doc["dflash2"]["drafter"]["kind"], doc["dflash2"]["problem"]), (local, "dspark", None))
        self.assertIn("DSpark drafter on disk: %s" % local, "\n".join(drafters.summary_lines(doc)))
        text = slurp(self.files(c)[1])
        self.assertIn("it drafts with `%s` (DSpark, " % local, text)
        self.assertIn("when a start asks for `drafter` `dspark`", text)

    def test_a_model_with_no_head_drafts_with_a_dspark_file_by_itself(self):
        descriptor = self.register_other("Other", "Qwen4-nohead", **{"qwen4exp.nextn_predict_layers": None})
        c = self.make_campaign(descriptor=descriptor)
        local = fixtures.dspark_gguf(os.path.join(self.models, "Other"))
        doc = self.drafters()
        self.assertEqual((doc["arms"], doc["dflash2"]["drafter"]["path"]), ([], local))
        self.assertIn("The launcher drafts with `%s`" % local, slurp(self.files(c)[1]))

    def test_a_gguf_on_disk_that_is_not_a_drafter_is_said_so(self):
        self.make_campaign()
        repo = self.add_drafter_repo()
        directory = os.path.join(self.models, repo.split("/", 1)[-1])
        os.makedirs(directory)
        with open(os.path.join(directory, "DFlash2-Q8_0.gguf"), "wb") as handle:
            handle.write(b"not a gguf")
        doc = self.drafters()
        gguf = doc["published"][0]["ggufs"][0]
        self.assertEqual((gguf["on_disk"] is not None, gguf["dflash2"], gguf["fits"]), (True, False, None))
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}])

    def test_a_drafter_beside_the_model_counts_though_no_search_finds_it(self):
        self.make_campaign()
        beside = fixtures.dflash2_gguf(self.beside)
        doc = self.drafters()
        self.assertEqual(doc["dflash2"]["drafter"]["path"], beside)
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}, {"drafter": "dflash2"}])
        self.assertEqual(doc["published"], [])

    def test_a_published_drafter_not_on_disk_is_listed_with_its_fetch_command(self):
        c = self.make_campaign()
        repo = self.add_drafter_repo(files={"Qwen4-DFlash2-Q8_0.gguf": b"q8" * 5, "Qwen4-DFlash2-BF16.gguf": b"bf16" * 9, "config.json": b"{}", "README.md": b"card",
                                            "mmproj-F16.gguf": b"mm"}, downloads=7)
        doc = self.drafters()
        entry = doc["published"][0]
        self.assertEqual((entry["repo"], entry["sha"], entry["config_json"]), (repo, SHA, True))
        self.assertEqual([item["path"] for item in entry["ggufs"]], ["Qwen4-DFlash2-Q8_0.gguf", "Qwen4-DFlash2-BF16.gguf"])  # no mmproj, no README
        self.assertEqual([(item["on_disk"], item["dflash2"], item["fits"]) for item in entry["ggufs"]], [(None, None, None)] * 2)
        self.assertEqual(entry["find"], "scripts/overgear find m1-drafters %s" % repo)
        self.assertEqual([(item["quant"], item["size"], item["command"]) for item in entry["fetch"]],
                         [("BF16", 36, "scripts/overgear fetch m1-drafters %s BF16" % repo), ("Q8_0", 10, "scripts/overgear fetch m1-drafters %s Q8_0" % repo)])  # the largest first, as find
        self.assertEqual(doc["arms"], [{"drafter": "mtp"}])  # not on disk: no arm for it yet
        text = slurp(self.files(c)[1])
        self.assertIn("scripts/overgear find m1-drafters %s" % repo, text)
        self.assertIn("scripts/overgear fetch m1-drafters %s Q8_0" % repo, text)
        self.assertEqual(set(doc["published"][0]["queries"]), {"Qwen4-35B-A3B dflash", "Qwen4-35B-A3B eagle", "Qwen4-35B-A3B draft", "Qwen4-35B-A3B mtp"})

    def test_the_find_and_fetch_commands_of_a_listed_drafter_are_commands_overgear_has(self):
        self.make_campaign()
        self.add_drafter_repo(files={"d-Q8_0.gguf": b"q8"})
        entry = self.drafters()["published"][0]
        cli.build_parser()
        for line in [entry["find"]] + [item["command"] for item in entry["fetch"]]:
            argv = line.split()[1:]
            self.assertIn(argv[0], cli.COMMANDS)
            cli.build_parser().parse_args(argv)

    def test_a_file_with_no_quantization_in_its_name_is_listed_as_not_fetchable_by_name(self):
        self.make_campaign()
        self.add_drafter_repo(files={"drafter.gguf": b"x"})
        entry = self.drafters()["published"][0]
        self.assertEqual(entry["fetch"], [])
        self.assertEqual(entry["other"], ["drafter.gguf"])
        self.assertIsNone(entry["find"])

    def test_a_split_drafter_is_one_quantization_and_one_on_disk_part_does_not_make_it_whole(self):
        self.make_campaign()
        repo = self.add_drafter_repo(files={"d-Q8_0-00001-of-00002.gguf": b"aa", "d-Q8_0-00002-of-00002.gguf": b"bb"})
        directory = os.path.join(self.models, repo.split("/", 1)[-1])
        os.makedirs(directory)
        with open(os.path.join(directory, "d-Q8_0-00001-of-00002.gguf"), "wb") as handle:
            handle.write(b"aa")
        entry = self.drafters()["published"][0]
        self.assertEqual([(item["quant"], item["size"]) for item in entry["fetch"]], [("Q8_0", 4)])

    def test_a_repository_with_neither_a_gguf_file_nor_a_config_is_left_out(self):
        self.make_campaign()
        self.add_drafter_repo("someone/Notes-GGUF", files={"README.md": b"x", "model.safetensors": b"y"})
        self.add_drafter_repo("someone/Real-GGUF", files={"r-Q8_0.gguf": b"z"})
        self.assertEqual([entry["repo"] for entry in self.drafters()["published"]], ["someone/Real-GGUF"])

    def test_a_config_json_repository_is_listed_without_a_gguf(self):
        self.make_campaign()
        self.add_drafter_repo("someone/Checkpoint", files={"config.json": b"{}", "model.safetensors": b"y"})  # a safetensors checkpoint: the Hub does not tag it gguf
        self.assertNotIn("gguf", self.hf.listing[0]["tags"])
        entry = self.drafters()["published"][0]
        self.assertEqual((entry["repo"], entry["config_json"], entry["ggufs"], entry["fetch"]), ("someone/Checkpoint", True, [], []))

    def test_each_repository_is_read_once_and_each_search_names_the_model(self):
        self.make_campaign()
        self.add_drafter_repo("a/One-GGUF", files={"o-Q8_0.gguf": b"1"})
        self.add_drafter_repo("a/Two-GGUF", files={"t-Q8_0.gguf": b"2"})
        self.drafters()
        searches = [urllib.parse.parse_qs(urllib.parse.urlsplit(path).query) for path, _ in self.hf.requests if path.startswith("/api/models?")]
        # the header's `general.name` of this fixture, `Qwen4 35B A3B test`, has a word that the file's name has not: the search is made from the file's name
        self.assertEqual([query["search"][0] for query in searches], ["Qwen4-35B-A3B " + word for word in ("dflash", "eagle", "draft", "mtp")])
        self.assertEqual([query.get("filter") for query in searches], [None] * 4)  # not limited to GGUF repositories: a checkpoint is published without a GGUF file
        paths_ = self.hf.paths()
        self.assertEqual([path for path in paths_ if path == "/api/models/a/One-GGUF"], ["/api/models/a/One-GGUF"])
        self.assertEqual(len([path for path in paths_ if "/tree/" in path and "a/One-GGUF" in path]), 1)
        for _, headers in self.hf.requests:
            self.assertEqual(headers["user-agent"], "overgear")
            self.assertNotIn("authorization", headers)

    def test_a_header_name_that_is_not_the_models_does_not_make_the_search(self):
        """The controller's find of 2026-12-18: the search for a drafter of Mistral 5 Nano was `Hf_Nano_Src dflash`, the `general.name` of its file, which no repository is named after, and
        the report said `0 repositorys`."""
        directory = os.path.join(self.models, "NemoChonk-Nano-95B-A7B-Heretic-GGUF", "MXFP4_MOE")
        os.makedirs(directory)
        descriptor = self.register(fixtures.qwen4_gguf(directory, stem="NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE", **{"general.name": "Hf_Nano_Src"}))
        self.assertEqual(descriptor["name"], "NemoChonk-Nano-95B-A7B-Heretic")  # the classifier makes the name by the same rule (`firemine.modelname`, descriptor version 18)
        older = {**descriptor, "name": "Hf_Nano_Src"}  # a campaign whose intake was written before it still holds the header's name, and its search is the model's as well
        c = self.make_campaign(descriptor=older)
        doc = self.drafters()
        self.assertEqual(doc["base"], "NemoChonk-Nano-95B-A7B")
        self.assertEqual(doc["queries"], ["NemoChonk-Nano-95B-A7B " + word for word in ("dflash", "eagle", "draft", "mtp")])
        self.assertEqual(doc["model"]["name"], "Hf_Nano_Src")  # the report keeps what the intake says
        searches = [urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)["search"][0] for path, _ in self.hf.requests if path.startswith("/api/models?")]
        self.assertEqual(searches, doc["queries"])
        self.assertIn("published: 0 repositories read, 0 repositories to fetch", "\n".join(drafters.summary_lines(doc)))
        self.assertIn("Searches for a published drafter use the name `NemoChonk-Nano-95B-A7B`", slurp(self.files(c)[1]))

    def test_a_repository_that_cannot_be_read_is_listed_and_the_others_are_read(self):
        c = self.make_campaign()
        self.add_drafter_repo("a/Broken-GGUF", files={"b-Q8_0.gguf": b"1"})
        self.add_drafter_repo("a/Fine-GGUF", files={"f-Q8_0.gguf": b"2"})
        self.hf.api["/api/models/a/Broken-GGUF/tree/%s" % SHA] = lambda query: (500, {}, {"error": "down"})
        doc = self.drafters()
        self.assertEqual([entry["repo"] for entry in doc["published"]], ["a/Fine-GGUF"])
        self.assertEqual([item["repo"] for item in doc["errors"]], ["a/Broken-GGUF"])
        self.assertIn("500", doc["errors"][0]["error"])
        self.assertEqual(len([path for path in self.hf.paths() if "Broken-GGUF/tree" in path]), 1)  # asked once, not by each of the four searches
        self.assertIn("a/Broken-GGUF", slurp(self.files(c)[1]))
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["drafters"]["status"], "running")

    def test_a_search_that_fails_leaves_the_phase_pending_and_writes_nothing(self):
        c = self.make_campaign()
        self.hf.api["/api/models"] = lambda query: (503, {}, {"error": "down"})
        with self.assertRaisesRegex(drafters.hf.HfError, "503"):
            self.drafters()
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["drafters"]["status"], "pending")
        self.assertFalse(os.path.exists(os.path.join(c.dir, "drafters")))

    def test_each_search_reads_at_most_the_search_limit(self):
        self.make_campaign()
        for index in range(drafters.SEARCH_LIMIT + 3):
            self.add_drafter_repo("a/R%d-GGUF" % index, files={"r-Q8_0.gguf": b"1"})
        self.assertEqual(len(self.drafters()["published"]), drafters.SEARCH_LIMIT)


class PhaseTest(DraftersBase):
    def test_the_phase_is_started_journalled_and_left_running_for_the_driver(self):
        c = self.make_campaign()
        self.write_list()
        self.drafters()
        c = Campaign.open(paths.campaign_root(), "m1")
        self.assertEqual(c.state["phases"]["drafters"], {"status": "running", "decision": None, "skip_reason": None})
        text = self.diario(c)
        self.assertIn(" drafters\n", text)
        self.assertIn("arms: {\"drafter\": \"mtp\"}", text)
        self.assertIn("file: %s" % self.files(c)[0], text)
        self.assertIn("scripts/overgear decide m1 drafters", slurp(self.files(c)[1]))
        self.assertTrue(c.next_step().startswith("scripts/overgear decide m1 drafters"))

    def test_a_second_run_while_running_makes_the_files_again(self):
        c = self.make_campaign()
        self.drafters()
        self.write_list()
        doc = self.drafters()
        self.assertEqual(read_json(self.files(c)[0])["mtp"]["vocab"]["ids"], 700)
        self.assertIsNotNone(doc["mtp"]["vocab"])

    def test_a_closed_phase_or_an_open_earlier_one_is_refused_and_nothing_is_written(self):
        c = self.make_campaign()
        self.drafters()
        Campaign.open(paths.campaign_root(), "m1").decide("drafters", "done")
        with self.assertRaisesRegex(CampaignError, "drafters is done"):
            self.drafters()
        requests = len(self.hf.requests)
        other = self.make_campaign("m2", skip_earlier=False)
        with self.assertRaisesRegex(CampaignError, "quality has no decision"):
            self.drafters("m2")
        self.assertFalse(os.path.exists(os.path.join(other.dir, "drafters")))
        self.assertEqual(len(self.hf.requests), requests)  # refused before anything was asked of Hugging Face

    def test_an_intake_that_is_not_done_is_refused(self):
        for state in ("pending", "running"):
            self.make_campaign("m-" + state, intake=state)
            with self.subTest(state), self.assertRaisesRegex(CampaignError, "intake has no decision"):
                self.drafters("m-" + state)
        skipped = self.make_campaign("m-skipped", intake="pending")
        for phase in ("intake", "quality", "engines"):
            skipped.skip(phase, "test")
        with self.assertRaisesRegex(drafters.DraftersError, "intake is skipped"):
            self.drafters("m-skipped")
        self.assertEqual(self.hf.requests, [])

    def test_a_model_that_is_not_registered_is_refused_before_the_search(self):
        self.make_campaign()
        firemine_registry.Registry(self.data_dir).remove(self.descriptor["id"])
        with self.assertRaisesRegex(drafters.DraftersError, "is not registered"):
            self.drafters()
        self.assertEqual(self.hf.requests, [])
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["phases"]["drafters"]["status"], "pending")

    def test_the_command_prints_the_report_and_the_next_command(self):
        c = self.make_campaign()
        self.write_list()
        self.add_drafter_repo(files={"d-Q8_0.gguf": b"q"})
        code, out, err = self.run_cli("drafters", "m1", "--base-url", self.hf.url)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("MTP head: yes, draft vocabulary gpt2-qwen4-1000.txt (700 ids)", out)
        self.assertIn("arms: {\"drafter\": \"mtp\"}", out)
        for path in self.files(c):
            self.assertIn("file: %s" % path, out)
        self.assertIn("next: scripts/overgear decide m1 drafters", out)

    def test_the_hidden_base_url_speaks_to_loopback_only(self):
        self.make_campaign()
        code, out, err = self.run_cli("drafters", "m1", "--base-url", "https://example.com")
        self.assertEqual(code, 2)
        self.assertIn("nothing else is spoken to", err)

    def test_the_commands_are_registered_and_the_phase_has_the_default_command_line(self):
        self.assertIn("drafters", cli.MODULES)
        cli.build_parser()
        for name in ("drafters", "drafters-vocab", "drafters-vocab-run"):
            self.assertIn(name, cli.COMMANDS)
        self.assertNotIn("drafters", campaign.COMMAND_LINES)  # `drafters <slug>`, as the default of next_step says


class VocabCommandTest(DraftersBase):
    def patch_jobs(self) -> list:
        started = []
        for patch in (mock.patch.object(jobs, "submit", side_effect=lambda dossier, argv: started.append((dossier.state["slug"], list(argv))) or "j1"),
                      mock.patch.object(jobs, "announce", side_effect=lambda dossier, job, command="wait": print("announced %s %s" % (dossier.state["slug"], job)))):
            patch.start()
            self.addCleanup(patch.stop)
        return started

    def test_drafters_vocab_submits_the_job(self):
        self.make_campaign()
        started = self.patch_jobs()
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(started, [("m1", ["drafters-vocab-run", "m1"])])
        self.assertIn("announced m1 j1", out)

    def test_it_is_refused_when_another_registered_model_drives_the_command_with_the_reason(self):
        """The launcher no longer cuts the streams of another model, but the driver's own requests still switch the engine under the job: a full load each time, the job's
        next request loads the campaign's model back, and each waits behind the other."""
        self.make_campaign()
        other = self.register_other("Driver", "Qwen4-driver")
        started = self.patch_jobs()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": other["id"]}):
            code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: the model that drives you \(%s\) is another registered model than this campaign's \(.*\), and `drafters-vocab` serves the campaign's model" % other["id"])
        self.assertIn("every request that your own session makes asks the launcher for %s, which stops the engine under the job" % other["id"], err)
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(started, [])

    def test_the_campaigns_own_model_and_a_model_that_is_not_registered_may_drive_it(self):
        self.make_campaign()
        started = self.patch_jobs()
        for driver in (self.descriptor["id"], "claude-opus-4"):
            with self.subTest(driver), mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": driver}):
                code, out, err = self.run_cli("drafters-vocab", "m1")
                self.assertEqual((code, err), (0, ""))
        self.assertEqual(len(started), 2)

    def test_it_is_refused_for_a_model_without_an_mtp_head(self):
        descriptor = self.register_other("Other", "Qwen4-nohead", **{"qwen4exp.nextn_predict_layers": None})
        self.make_campaign(descriptor=descriptor)
        started = self.patch_jobs()
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .* stores no MTP head")
        self.assertEqual(started, [])

    def test_it_is_refused_for_a_model_that_only_builds_without_the_patch_run(self):
        self.make_campaign(engines=self.next_only())
        started = self.patch_jobs()
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no engine would read a list made for .*: llama-next-vulkan and llama-next-hip have none of firemine's patches")
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(started, [])
        self.assertEqual(os.listdir(self.lists), ["README.md"])

    def test_it_is_refused_when_the_list_exists(self):
        self.make_campaign()
        listed = self.write_list()
        started = self.patch_jobs()
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual((code, out), (1, ""))
        self.assertIn("exists: %s" % listed, err)
        self.assertEqual(started, [])

    def test_it_is_refused_for_a_header_that_does_not_name_the_tokenizer(self):
        descriptor = self.register_other("Anon", "Qwen4-anon", **{"tokenizer.ggml.pre": None})
        self.make_campaign(descriptor=descriptor)
        started = self.patch_jobs()
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual(code, 1)
        self.assertIn("does not name the tokenizer", err)
        self.assertEqual(started, [])

    def test_it_is_refused_while_the_intake_is_not_done(self):
        self.make_campaign(intake="running")
        started = self.patch_jobs()
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: intake is running")
        self.assertEqual(started, [])

    def test_it_is_refused_when_the_tokenizer_or_the_tool_or_the_readme_is_missing(self):
        self.make_campaign()
        started = self.patch_jobs()
        os.chmod(self.tokenize, 0o644)
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual(code, 1)
        self.assertIn("is not built", err)
        os.chmod(self.tokenize, 0o755)
        os.unlink(self.script)
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertIn("%s is missing" % self.script, err)
        with open(self.script, "w", encoding="utf-8") as handle:
            handle.write(FAKE_SCRIPT)
        with open(os.path.join(self.lists, "README.md"), "w", encoding="utf-8") as handle:
            handle.write("# no table here\n")
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertIn("has no table of lists", err)
        os.unlink(os.path.join(self.lists, "README.md"))
        code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertIn("cannot read", err)
        self.assertEqual(started, [])

    def test_a_list_outside_the_repository_is_refused(self):
        self.make_campaign()
        started = self.patch_jobs()
        elsewhere = os.path.join(self.tmp, "elsewhere")
        os.makedirs(elsewhere)
        with mock.patch.object(matrix, "MTP_VOCAB_DIR", elsewhere):
            code, out, err = self.run_cli("drafters-vocab", "m1")
        self.assertEqual(code, 1)
        self.assertIn("outside the repository", err)
        self.assertEqual(started, [])


class VocabJobTest(DraftersBase):
    def run_job(self, slug: str = "m1") -> tuple:
        return self.run_cli("drafters-vocab-run", slug)

    def repo_state(self) -> tuple:
        return sorted(os.listdir(self.lists)), slurp(os.path.join(self.lists, "README.md"))

    def test_vocab_job_writes_the_list_and_records_the_repo_files(self):
        c = self.make_campaign()
        self.serve()
        code, out, err = self.run_job()
        self.assertEqual((code, err), (0, ""))
        destination = os.path.join(self.lists, "gpt2-qwen4-1000.txt")
        self.assertEqual(slurp(destination), "".join("%d\n" % i for i in range(LIST_IDS)))
        # the launcher finds it: it is the name `mtp_draft_vocab` looks for
        found = matrix.mtp_draft_vocab(self.descriptor)
        self.assertEqual((found["path"], found["ids"]), (destination, LIST_IDS))
        # one line in the README table, after the last row and before the text that follows it, in the format of the others
        readme = slurp(os.path.join(self.lists, "README.md")).split("\n")
        rows = [line for line in readme if line.startswith("|")]
        self.assertEqual(len(rows), 5)
        self.assertEqual(readme.index(rows[-1]) - readme.index(rows[-2]), 1)
        self.assertEqual(readme[readme.index(rows[-1]) + 1:], ["", "Make a list with `scripts/make-mtp-vocab.py`.", ""])
        self.assertRegex(rows[-1], r"^\| `gpt2-qwen4-1000\.txt` \| Qwen4-35B-A3B heretic \(`tokenizer\.ggml\.pre` `qwen4`\) \| \d{4}-\d\d-\d\d, %d ids, made by" % LIST_IDS)
        self.assertEqual(rows[-1].count("|"), 4)
        self.assertEqual(slurp(os.path.join(self.lists, "README.md")).replace(rows[-1] + "\n", "", 1), README)  # nothing else of the README changed
        # both files are the campaign's repository files, relative to the repository's root, and survive a reopen
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["repo_files"], ["firemine/mtp_vocab/gpt2-qwen4-1000.txt", "firemine/mtp_vocab/README.md"])
        self.assertIn("file: %s" % destination, out)
        self.assertIn("next: scripts/overgear drafters m1", out)
        text = self.diario(c)
        self.assertIn("drafters-vocab", text)
        self.assertIn("%d ids" % LIST_IDS, text)
        # the work was kept in the campaign
        self.assertEqual(sorted(os.listdir(os.path.join(c.dir, "drafters", "vocab"))), ["answers.log", "answers.txt", "gpt2-qwen4-1000.txt", "list.log", "text-code.txt", "text-english.txt",
                                                                                      "text-italian.txt", "text.log"])

    def test_the_job_refuses_when_another_registered_model_drives_it_before_the_launcher_is_asked_for_anything(self):
        """The job inherits the driver's environment: a job that was started by `run` and not by the command is refused the same."""
        self.make_campaign()
        other = self.register_other("Driver", "Qwen4-driver")
        fake = self.serve()
        before = repo = self.repo_state()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": other["id"]}):
            code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("is another registered model than this campaign's", err)
        self.assertEqual(fake.calls, [])  # not even the status
        self.assertEqual(self.calls(), [])  # no step of the tool
        self.assertEqual(self.repo_state(), before)
        self.assertEqual(repo, before)

    def test_the_three_steps_run_in_order_under_the_gpu_lock_with_the_arguments_of_the_tool(self):
        c = self.make_campaign()
        self.serve()
        self.run_job()
        calls = self.calls()
        self.assertEqual([call["step"] for call in calls], ["answers", "text", "list"])
        self.assertEqual([call["lock_held"] for call in calls], [True, True, True])
        directory = os.path.join(c.dir, "drafters", "vocab")
        url = "http://127.0.0.1:%d/v1" % self.config["port"]
        self.assertEqual(calls[0]["args"], {"--model": self.descriptor["id"], "--out": directory, "--url": url})
        self.assertEqual(calls[1]["args"], {"--out": directory})
        self.assertEqual(calls[2]["args"], {"--gguf": self.descriptor["path"], "--dir": directory, "--out": os.path.join(directory, "gpt2-qwen4-1000.txt"), "--tokenize": self.tokenize})
        self.assertFalse(drafters_lock_is_held())  # let go at the end

    def test_the_model_is_loaded_when_the_launcher_does_not_serve_it(self):
        self.make_campaign()
        self.serve(ready=False)
        self.run_job()
        loads = [body for path, body, _ in self.fake.records if path == "/v1/chat/completions"]
        self.assertEqual([(body["model"], body["max_tokens"]) for body in loads], [(self.descriptor["id"], 1)])

    def test_the_launchers_api_key_goes_to_the_tool_and_to_the_load(self):
        self.make_campaign()
        self.serve(ready=False, api_key="sekret")
        self.run_job()
        self.assertEqual({call["api_key"] for call in self.calls()}, {"sekret"})
        self.assertEqual({auth for path, _, auth in self.fake.records if path == "/v1/chat/completions"}, {"Bearer sekret"})

    def test_without_a_key_the_tool_gets_none(self):
        self.make_campaign()
        self.serve()
        with mock.patch.dict(os.environ):
            os.environ.pop("FIREMINE_API_KEY", None)
            self.run_job()
        self.assertEqual({call["api_key"] for call in self.calls()}, {None})

    def test_a_step_that_fails_names_it_and_writes_nothing_to_the_repository(self):
        self.make_campaign()
        self.serve()
        before = self.repo_state()
        for step in ("answers", "text", "list"):
            with self.subTest(step), mock.patch.dict(os.environ, {"FAKE_MODE": "fail:" + step}):
                code, out, err = self.run_job()
                self.assertEqual(code, 1)
                self.assertIn("make-mtp-vocab.py %s failed (exit code 3): boom in %s" % (step, step), err)
                self.assertIn("%s.log" % step, err)
                self.assertEqual(self.repo_state(), before)
                self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["repo_files"], [])
                self.assertFalse(drafters_lock_is_held())

    def test_a_list_that_is_not_ids_is_refused_and_nothing_is_written_to_the_repository(self):
        self.make_campaign()
        self.serve()
        before = self.repo_state()
        with mock.patch.dict(os.environ, {"FAKE_MODE": "bad-list"}):
            code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("is not a list of token ids", err)
        self.assertEqual(self.repo_state(), before)

    def test_a_list_that_appears_meanwhile_is_not_written_over(self):
        self.make_campaign()
        self.serve()
        with mock.patch.dict(os.environ, {"FAKE_MODE": "racing-list"}):
            code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("appeared while this one was made", err)
        self.assertEqual(slurp(os.path.join(self.lists, "gpt2-qwen4-1000.txt")), "1\n")  # the other one stays
        self.assertNotIn("gpt2-qwen4-1000", slurp(os.path.join(self.lists, "README.md")))
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["repo_files"], [])

    def test_a_name_that_the_launcher_would_not_read_is_taken_back(self):
        self.make_campaign()
        self.serve()
        with mock.patch.object(matrix, "mtp_draft_vocab", return_value=None):
            code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("does not find", err)
        self.assertFalse(os.path.exists(os.path.join(self.lists, "gpt2-qwen4-1000.txt")))
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["repo_files"], [])

    def test_a_job_for_a_model_that_only_builds_without_the_patch_run_is_refused_before_the_gpu(self):
        self.make_campaign(engines=self.next_only())
        self.serve()
        before = self.repo_state()
        code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("no engine would read a list made for", err)
        self.assertEqual(self.calls(), [])
        self.assertEqual(self.repo_state(), before)
        self.assertFalse(drafters_lock_is_held())

    def test_a_job_for_a_model_that_has_a_list_is_refused(self):
        self.make_campaign()
        self.serve()
        self.write_list()
        code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("exists", err)
        self.assertEqual(self.calls(), [])

    def test_a_reservation_that_stands_before_the_load_ends_the_job_before_the_tool_runs(self):
        self.make_campaign()
        self.reservation = lambda calls: {"by": "series", "reason": "arm A1", "since": 1, "expires": 2}
        self.serve(ready=False)
        before = self.repo_state()
        code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("the GPU is reserved by series (arm A1) before %s was loaded" % self.descriptor["id"], err)
        self.assertIn("run `scripts/overgear drafters-vocab m1` again", err)
        self.assertEqual(self.calls(), [])
        self.assertEqual([path for path, _, _ in self.fake.records if path == "/v1/chat/completions"], [])  # the model was not loaded
        self.assertEqual(self.repo_state(), before)
        self.assertFalse(drafters_lock_is_held())

    def test_the_reservation_of_the_holder_that_ran_before_is_waited_for(self):
        self.make_campaign()
        self.reservation = lambda calls: {"by": "series", "reason": "arm", "since": 1, "expires": 2} if calls <= 3 else None
        self.serve()
        code, out, err = self.run_job()
        self.assertEqual((code, err), (0, ""))

    def test_a_reservation_that_lands_while_the_answers_are_made_kills_the_tool_and_lets_go_of_the_lock(self):
        self.make_campaign()
        self.reservation = lambda calls: {"by": "series", "reason": "arm A2", "since": 1, "expires": 2} if calls >= 4 else None
        self.serve()
        before = self.repo_state()
        with mock.patch.dict(os.environ, {"FAKE_MODE": "hang:answers"}):
            code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertIn("(arm A2) while `answers` ran", err)
        self.assertEqual([call["step"] for call in self.calls()], ["answers"])
        pid = self.calls()[0]["pid"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            with open("/proc/%d/stat" % pid) as stat_file:  # a child that is killed and not yet reaped is a zombie: the job waited for it, so it is gone
                if stat_file.read().split(") ")[1][0] == "Z":
                    break
            time.sleep(0.02)
        else:
            self.fail("the tool is still running")
        self.assertEqual(self.repo_state(), before)
        self.assertFalse(drafters_lock_is_held())

    def test_a_job_is_refused_while_the_intake_is_not_done(self):
        self.make_campaign(intake="running")
        self.serve()
        code, out, err = self.run_job()
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: intake is running")
        self.assertEqual(self.calls(), [])

    def test_the_status_line_of_a_running_step_is_the_last_line_of_its_output(self):
        self.make_campaign()
        self.serve()
        seen = []
        with mock.patch.object(jobs, "set_status", side_effect=seen.append), mock.patch.dict(os.environ, {"FAKE_MODE": "hang:answers"}):
            def stop(calls):  # the reservation lands after the status line was written
                return {"by": "x", "reason": "y", "since": 1, "expires": 2} if calls >= 5 else None

            self.reservation = stop
            self.run_job()
        self.assertTrue(any(text.startswith("drafters-vocab: answers") for text in seen), seen)
        self.assertIn("drafters-vocab: loading %s" % self.descriptor["id"], seen)


def drafters_lock_is_held() -> bool:
    """Whether another open file description holds the GPU lock now."""
    import fcntl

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


class ListForAnArmTest(DraftersBase):
    """The list made for one arm (`improve` names it in the arm's engine arguments): the three steps of the job into a directory of the caller's, and nothing in the repository."""

    def setUp(self):
        super().setUp()
        self.c = self.make_campaign(engines={**self.rows("strata-nemochonk"), "llama-next-vulkan": {"supported": True, "runnable": True}})  # no patched llama.cpp runs it: `drafters-vocab` refuses it
        self.directory = os.path.join(self.c.dir, "improve", "make")
        self.notes: list = []

    def make(self, **fields) -> str:
        return drafters.make_list(self.c, self.config, self.directory, self.notes.append, **fields)

    def test_the_steps_run_with_the_engines_tokenizer_and_the_repository_is_not_touched(self):
        self.serve()
        before = sorted(os.listdir(self.lists)), slurp(os.path.join(self.lists, "README.md"))
        python = os.path.join(self.tmp, "venv-python")
        with open(python, "w", encoding="utf-8") as handle:
            handle.write('#!/bin/sh\necho used >> "%s"\nexec "%s" "$@"\n' % (os.path.join(self.tmp, "used"), sys.executable))
        os.chmod(python, 0o755)
        path = self.make(python=python, engine_tools="/engine/terminal/tools")
        self.assertEqual(path, os.path.join(self.directory, "gpt2-qwen4-1000.txt"))
        self.assertEqual(slurp(path), "".join("%d\n" % i for i in range(LIST_IDS)))
        calls = self.calls()
        self.assertEqual([(call["step"], call["lock_held"]) for call in calls], [("answers", True), ("text", True), ("list", True)])
        self.assertEqual(calls[2]["args"]["--engine-tools"], "/engine/terminal/tools")
        self.assertNotIn("--engine-tools", calls[1]["args"])
        self.assertEqual(slurp(os.path.join(self.tmp, "used")), "used\n" * 3)
        self.assertEqual((sorted(os.listdir(self.lists)), slurp(os.path.join(self.lists, "README.md"))), before)
        self.assertEqual(Campaign.open(paths.campaign_root(), "m1").state["repo_files"], [])

    def test_a_list_that_is_there_is_not_made_again(self):
        self.serve()
        path = self.make()
        self.assertEqual(self.make(), path)
        self.assertEqual(len(self.calls()), 3)

    def test_a_list_that_a_killed_step_left_bad_is_made_again(self):
        self.serve()
        os.makedirs(self.directory)
        with open(os.path.join(self.directory, "gpt2-qwen4-1000.txt"), "w", encoding="utf-8") as handle:
            handle.write("1\n1\n")
        self.make()
        self.assertEqual(len(self.calls()), 3)


class RepoFilesTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = os.path.join(scratch.name, "overgear")

    def make(self) -> Campaign:
        return Campaign.create(self.root, "/m/a.gguf", "Q8_0", 4096, "t1")

    def test_repo_files_survive_a_reopen_and_an_old_dossier_opens(self):
        c = self.make()
        self.assertEqual(c.state["repo_files"], [])  # `create` keeps the key
        c.add_repo_file("firemine/mtp_vocab/a.txt")
        c.add_repo_file("firemine/mtp_vocab/README.md")
        c.add_repo_file("firemine/mtp_vocab/a.txt")  # once
        self.assertEqual(Campaign.open(self.root, "t1").state["repo_files"], ["firemine/mtp_vocab/a.txt", "firemine/mtp_vocab/README.md"])
        self.assertEqual(read_json(os.path.join(c.dir, "stato.json"))["repo_files"], ["firemine/mtp_vocab/a.txt", "firemine/mtp_vocab/README.md"])
        # a dossier made before the key existed opens, with no files, and takes one
        old = os.path.join(c.dir, "stato.json")
        state = read_json(old)
        del state["repo_files"]
        fsio.write_json(old, state)
        opened = Campaign.open(self.root, "t1")
        self.assertEqual(opened.state["repo_files"], [])
        opened.add_repo_file("firemine/mtp_vocab/b.txt")
        self.assertEqual(Campaign.open(self.root, "t1").state["repo_files"], ["firemine/mtp_vocab/b.txt"])

    def test_a_campaign_opened_before_a_file_was_added_keeps_it(self):
        first, second = self.make(), None
        second = Campaign.open(self.root, "t1")
        first.add_repo_file("a.txt")
        second.add_repo_file("b.txt")  # from the file as it is now, not from the old copy
        self.assertEqual(Campaign.open(self.root, "t1").state["repo_files"], ["a.txt", "b.txt"])

    def test_a_path_outside_the_repository_or_empty_is_refused(self):
        c = self.make()
        for path in ("/etc/passwd", "../x", "a/../../x", "..", ".", "", "  "):
            with self.subTest(path):
                with self.assertRaises(CampaignError):
                    c.add_repo_file(path)
        self.assertEqual(Campaign.open(self.root, "t1").state["repo_files"], [])

    def test_a_path_is_kept_in_its_normal_form(self):
        c = self.make()
        c.add_repo_file("firemine/./mtp_vocab//a.txt")
        self.assertEqual(Campaign.open(self.root, "t1").state["repo_files"], ["firemine/mtp_vocab/a.txt"])


class RealScriptTest(unittest.TestCase):
    """The real scripts/make-mtp-vocab.py, against a server on loopback: `answers` sends the launcher's API key as the job hands it over."""

    def serve(self) -> tuple:
        seen = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                seen.append((self.path, self.headers.get("Authorization")))
                raw = json.dumps({"choices": [{"message": {"content": "an answer", "reasoning_content": "thoughts"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:%d/v1" % server.server_address[1], seen

    def answers(self, key: str | None) -> list:
        url, seen = self.serve()
        with tempfile.TemporaryDirectory() as out:
            env = {name: value for name, value in os.environ.items() if name != "FIREMINE_API_KEY"}
            if key:
                env["FIREMINE_API_KEY"] = key
            done = subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "make-mtp-vocab.py"), "answers", "--model", "m", "--out", out, "--url", url],
                                  capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("thoughts", slurp(os.path.join(out, "answers.txt")))
        return seen

    def test_answers_sends_the_key_when_there_is_one(self):
        seen = self.answers("sekret")
        self.assertEqual(len(seen), 100)
        self.assertEqual({path for path, _ in seen}, {"/v1/chat/completions"})
        self.assertEqual({auth for _, auth in seen}, {"Bearer sekret"})

    def test_answers_sends_no_authorization_without_one(self):
        self.assertEqual({auth for _, auth in self.answers(None)}, {None})


class ReferenceTest(DraftersBase):
    """REFERENCE.md explains every key of DRAFTERS.json (the real one) and the three commands."""

    def test_the_keys_of_the_drafters_report_are_explained(self):
        self.make_campaign()
        self.write_list()
        repo = self.add_drafter_repo()
        self.put_drafter(repo)
        self.add_drafter_repo("a/Broken-GGUF", files={"b-Q8_0.gguf": b"1"})
        self.hf.api["/api/models/a/Broken-GGUF/tree/%s" % SHA] = lambda query: (500, {}, {"error": "down"})
        self.add_drafter_repo("a/Other-GGUF", files={"o-Q4_K_M.gguf": b"1", "o-Q8_0-00001-of-00003.gguf": b"2", "x.gguf": b"3"})
        doc = self.drafters()
        keys = set(doc) | set(doc["model"]) | set(doc["mtp"]) | set(doc["mtp"]["vocab"]) | set(doc["dflash2"]) | set(doc["dflash2"]["drafter"]) | set(doc["errors"][0])
        entry = next(item for item in doc["published"] if item["fetch"])
        keys |= set(entry) | set(entry["ggufs"][0]) | set(entry["fetch"][0])
        self.assertEqual(sorted(key for key in keys if "`%s`" % key not in documents.section("REFERENCE.md", "DRAFTERS.json")), [])
        text = documents.flat(documents.doc("REFERENCE.md"))
        self.assertIn("`drafters/DRAFTERS.json`", text)
        self.assertIn("`repo_files`", documents.section("REFERENCE.md", "stato.json"))
        for query in drafters.DRAFTER_QUERIES:
            self.assertIn("`%s`" % query.format(base="<base>"), text)  # the four searches of the code, as the reference writes them


if __name__ == "__main__":
    unittest.main()

"""archs: the record of an engine that overgear writes by itself, one job for a repository, eight steps. The tools of the test play the judge, the table, the file and the brain: each leaves on the disk what the
real one leaves and says that it was asked. No network, no card, no engine."""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import os
import shutil
import tempfile
import types
import unittest
from unittest import mock

from overgear import archfile, archs, archtable, campaign, cli, drivers, hf, trees

from . import test_archtable
from .fake_hf import FakeHf
from .test_archtable import DEFAULTS, of, tensors
from .test_upgrade import PROGRAMMERS, Killed, slurp

REPO, NAME = "flint-lab/Flint-40B", "Flint-40B"
WEIGHTS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
PUBLISHED = ("config.json", *WEIGHTS, "tokenizer.json")
RIGHT = {"passed": True, "step": "comparison", "model": "moved", "layer": None, "point": None, "message": "", "error": 3e-13, "limit": 5e-11, "unread": {}, "ignored": {}}
WRONG = {**RIGHT, "passed": False, "model": "asis", "layer": 2, "point": "Qcur_rope", "message": "layer 2, point Qcur_rope: 3.1e-01 over the limit 5.1e-11", "error": 3.1e-1}
STOPPED = {**RIGHT, "passed": None, "step": "conversion", "message": "KeyError: 'rope_theta'"}
FOUND = {"passed": True, "tries": 9, "seconds": 10.0, "steps": [["rope_size", "windowed"]], "first": {"layer": 0, "point": "Qcur_rope", "error": 3.1e-1}, "end": {}, "tried": {"rope_size": [0, "windowed"]}}
LOST = {**FOUND, "passed": False, "end": {"layer": 2, "point": "Qcur_rope", "error": 3.1e-1}}
DOUBT = {"key": "use_sliding_window", "value": False, "by": "doubt", "why": "the reference never reads it"}
KNOWN = {"key": "softmax_type", "value": "full", "by": "list", "why": "a name of the only kind there is"}


class Refused(ValueError):
    """What a tool raises when it cannot do its part: the errors of the tools are ValueErrors, some with the sentence for the user (`says`) or the bytes that it needs and that are missing (`needed`, `lacks`)."""

    def __init__(self, text: str, **more):
        super().__init__(text)
        self.__dict__.update(more)


class Played:
    """The tools, with the signatures of the real ones. `calls` says who was asked, in order (what only looks, `environment`, `engine`, `seal`, is not in it); `says` has an answer of the test in place of the good one, and
    `breaks` what a tool raises."""

    def __init__(self):
        self.calls, self.says, self.breaks, self.parts = [], {}, {}, []
        self.releases = {"5.26.0": {"flint": "FlintForCausalLM"}}
        self.config, self.own_program, self.library, self.words, self.vocabulary = {"model_type": "flint", "num_hidden_layers": 4}, False, "4.57.1", "the words", "rules"
        self.stamp, self.sealed = "engine-1", "judge-1"
        self.site, self.quant_was_asked_with, self.laid_on = {}, None, None
        self.tensors = {"model.embed_tokens.weight": ["BF16", [8, 8]]}
        self.changed, self.defaults = {}, {}  # what the small model has in place of the real numbers, and what the maker's class adds to his file

    def _asked(self, name: str, good=None):
        self.calls.append(name)
        if name in self.breaks:
            raise self.breaks[name]
        return copy.deepcopy(self.says.get(name, good))

    @staticmethod
    def _leave(path: str, content) -> str:
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(content if isinstance(content, str) else json.dumps(content))
        return path

    # ---- the judge

    def environment(self, release=None):
        release = release or max(self.releases)
        if release not in self.releases:
            raise Refused("transformers %s is not installed; run scripts/build-arch-env.sh --transformers %s" % (release, release))
        return types.SimpleNamespace(python="python3", transformers=release, path=None, classes=self.releases[release])

    def engine(self, family="llama-fm", checkout=None, build=None, note=print):
        return types.SimpleNamespace(family=family, stamp=self.stamp)

    def seal(self):
        return self.sealed

    def prepare(self, env, source, out, own_code=False):
        os.mkdir(out)  # what another program left would be taken for this one's
        numbers = {"digest": hashlib.sha256(slurp(os.path.join(source, "config.json")).encode()).hexdigest()}
        made = self._asked("prepare %s %s" % ("program" if own_code else "class", env.transformers),
                           {"class": "FlintForCausalLM", "own_code": own_code, "transformers": env.transformers, "agree": None, "models": {"asis": numbers, "moved": numbers}, "seal": self.sealed})
        self._leave(os.path.join(out, "MAKER.json"), made)
        os.mkdir(os.path.join(out, "asis"))
        self._leave(os.path.join(out, "asis", "tiny.json"), {"changed": self.changed})
        return made

    def verdict(self, env, engine, maker, table, out, library=None):
        written = json.loads(slurp(table))["architecture"]
        return self._asked("verdict", {**(RIGHT if written in ("fm-composed", *self.parts) else STOPPED), "table": hashlib.sha256(slurp(table).encode()).hexdigest()})

    # ---- the table

    def read_source(self, repo, directory, revision=None, base_url=hf.BASE_URL, note=print):
        left = {"config.json": json.dumps({**self.config, "transformers_version": self.library}), "tokenizer.json": self.words, **({"modeling_flint.py": "class Flint: ..."} if self.own_program else {})}
        for name, content in left.items():
            self._leave(os.path.join(directory, name), content)
        self.site = {**left, **{name: name for name in WEIGHTS}}
        files = [{"path": name, "bytes": len(content), "sha256": hashlib.sha256(content.encode()).hexdigest()} for name, content in self.site.items()]
        source = {"repo": repo, "sha": revision, "model_type": self.config["model_type"], "classes": ["FlintForCausalLM"], "own_program": self.own_program, "library": self.library, "files": files,
                  "tensors": self.tensors, "parameters": 64, "bits": 16}
        source = self._asked("read_source", source)
        self._leave(os.path.join(directory, "SOURCE.json"), source)
        return source

    def look(self, source, directory):
        found = self._asked("look", {"way": "table", "says": "", "why": "every tensor has a place", "part": None})
        self._leave(os.path.join(directory, "LOOK.json"), found)
        return found

    def search(self, env, engine, maker, directory, start=None, library=None, most=700, seconds=600.0):
        found = self._asked("search", FOUND)
        self._leave(os.path.join(directory, "TABLE.json"), {**found, "defaults": self.defaults})
        self._leave(os.path.join(directory, "table.json"), {"architecture": "fm-composed", "options": {"n_layer": self.config["num_hidden_layers"], "expert_layers": False}})
        return found

    def on_the_real_names(self, table, config, tensors):
        """It looks, and is not in `calls`."""
        return table

    def misfits(self, table, config, tensors):
        """It looks, and is not in `calls`."""
        self.laid_on = config
        return self.says["misfits"](table, config, tensors) if "misfits" in self.says else []

    def keys(self, env, engine, maker, directory):
        return self._asked("keys", [dict(KNOWN)])

    # ---- the file

    measured_there = True

    def measured(self):
        """It looks, and is not in `calls`."""
        return self.measured_there

    def need(self, source, quant):
        return self._asked("need", {"weights": 32, "whole": 32, "whole_type": "bf16", "file": 9, "peak": 73})

    def quant_for(self, app, source, context, quant, maker_config=None):
        self.quant_was_asked_with = maker_config
        return quant or self._asked("quant_for", "Q4_K_M")

    def text(self, env, engine, maker, source_dir, table_path, directory):
        read = self._asked("text", {"passed": True, "vocabulary": "rules", "texts": {"italiano": 400}, "first_difference": None, "prompt": "same", "message": None})
        self._leave(os.path.join(directory, "table-text.json"), {**json.loads(slurp(table_path)), "vocabulary": self.vocabulary})
        return read

    def weights(self, source, directory, base_url=hf.BASE_URL, note=print):
        self._asked("weights")
        paths = {os.path.join(directory, file["path"]): self.site[file["path"]] for file in source["files"]}
        for path, content in paths.items():
            if not os.path.exists(path):
                self._leave(path, content)
            elif slurp(path) != content:
                raise hf.HfError("%s exists and is another file: it is not replaced; move it away" % path)
        files = [{"path": path, "bytes": os.path.getsize(path), "mtime_ns": os.stat(path).st_mtime_ns} for path in paths]
        return {"repo": source["repo"], "quant": "BF16", "files": files, "bytes": sum(file["bytes"] for file in files)}

    def cut(self, env, engine, maker, source, weights_dir, table_path, directory, config):
        self.assert_there(weights_dir)
        return self._asked("cut", RIGHT)

    def whole(self, env, engine, weights_dir, table_path, out, outtype):
        self._asked("whole")
        self.assert_there(weights_dir)
        return self._leave(out, {"type": outtype, "words": slurp(os.path.join(weights_dir, "tokenizer.json")), "table": json.loads(slurp(table_path))})

    def smaller(self, engine, whole, quant, out, keys):
        self._asked("smaller")
        return self._leave(out, {"whole": json.loads(slurp(whole)), "quant": quant, "keys": keys})

    @staticmethod
    def assert_there(weights_dir):
        """What reads the weights finds all that the maker published of them."""
        missing = {*PUBLISHED} - {*os.listdir(weights_dir)}
        if missing:
            raise AssertionError("not in %s: %s" % (weights_dir, ", ".join(sorted(missing))))

    def card(self, path, directory, config, again=None, engine_name="llama-fm-vulkan", note=print):
        judged = self._asked("card", {"passed": True, "surprise": {"italiano": 1.1}, "limit": {"italiano": 1.6}, "guards": False})
        if judged == "again":
            again()
            judged = {"passed": True, "surprise": {"italiano": 1.2}, "limit": {"italiano": 1.6}, "guards": True}
        return judged

    # ---- the brain

    def Brain(self, config, directory, note=print):  # noqa: N802 - the name of the class that it plays
        return self._asked("Brain", types.SimpleNamespace(directory=directory))

    def values(self, brain, env, engine, maker, found, directory):
        return self._asked("values", FOUND)

    def key(self, brain, item, source_dir):
        answer = self._asked("key %s" % item["key"], {"matters": False, "why": "the window is given by another key"})
        if not answer["matters"]:
            item.update(by="brain", why=answer["why"])
        return answer

    def block(self, brain, env, engine, maker, look, table, directory, most=12, seconds=1800.0, tools=None):
        if not (look["part"]["block"] and table["options"] is not None):  # both are documents, and no paths: `archbrain.block` reads them
            raise AssertionError("no part and no table")
        written = self._asked("block", {"name": "flint", "passed": True, "tries": 3, "best": {"error": 1e-13, "layer": None, "point": None}, "seconds": 60.0})
        self._leave(os.path.join(directory, "fm-flint.json"), {"architecture": "fm-flint", "options": {"n_layer": self.config["num_hidden_layers"], "own_blocks": ["residual"]}})
        return written

    def land(self, name, directory, note=print):
        landed = self._asked("land %s" % name, "abc123")
        with open(os.path.join(trees.SCRIPTS, "llama-fm-patches", "0002-%s.patch" % name), "w", encoding="utf-8") as stream:
            stream.write("+ a part\n")
        self.stamp = "engine-with-%s" % name
        self.parts.append("fm-" + name)
        return landed

    # ---- those that are of archs itself

    def install(self, release):
        self._asked("install %s" % release)
        self.releases[release] = {"flint": "FlintForCausalLM"}

    def public(self, model_type, name):
        return self.says.get("public", False)


class Looks(Played):
    """The tools with the real `read_source` and `look`: the repository of the job is on a site of loopback, with the configuration and the shapes of a model of `fixtures/archs`."""

    look = staticmethod(archtable.look)

    def __init__(self, test: unittest.TestCase, name: str, more: dict | None = None, **changed):
        super().__init__()
        self.hub = FakeHf()
        test.addCleanup(self.hub.close)
        self.config = {**test_archtable.of(name, "config"), **changed}
        self.site = {"config.json": json.dumps(self.config), "tokenizer.json": self.words, **{name: name for name in WEIGHTS}}
        published = {**{name: content.encode() for name, content in self.site.items()}, WEIGHTS[0]: test_archtable.weights({**test_archtable.tensors(name), **(more or {})}, 2), WEIGHTS[1]: test_archtable.weights({})}
        self.hub.add_repo(REPO, test.sha, published)
        shutil.copy(os.path.join(trees.REPO_ROOT, "scripts", "llama-fm-patches", "options.json"), test.general)

    def read_source(self, repo, directory, revision=None, base_url=hf.BASE_URL, note=print):
        return archtable.read_source(repo, directory, revision=revision, base_url=self.hub.url, note=note)


class ArchsTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="og-archs-")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.models, self.general = os.path.join(self.root, "models"), os.path.join(self.root, "scripts", "llama-fm-patches")
        os.makedirs(self.general)
        self.leave(os.path.join(self.general, "0001-fm-composed.patch"), "+ the general file\n")
        self.leave(os.path.join(self.general, "options.json"), "{}")
        self.config, self.tools, self.said = {"models_dir": self.models}, Played(), []
        self.sha, self.brain = "1" * 40, "nano"
        for patch in (mock.patch.dict(os.environ, {"HOME": self.root, "XDG_CACHE_HOME": os.path.join(self.root, "cache")}),
                      mock.patch.object(trees, "SCRIPTS", os.path.dirname(self.general)),
                      mock.patch.object(hf, "revision", lambda repo, base_url=hf.BASE_URL: {"repo": repo, "sha": self.sha}),
                      mock.patch.object(drivers, "brain", lambda config, kind=None: self.brain),
                      mock.patch.object(archs.firemine_cli, "local_app", lambda config: None),
                      mock.patch.object(os, "sync", lambda: None),
                      mock.patch.object(archs.firemine_config, "load", lambda: self.config),
                      mock.patch.object(archs, "TOOLS", self.tools)):
            patch.start()
            self.addCleanup(patch.stop)
        self.arch = archs.make(REPO)

    @staticmethod
    def leave(path: str, text: str) -> str:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)
        return path

    def go(self, **asked) -> dict:
        """One run of the job; `tools.calls` is what it asked for."""
        self.tools.calls.clear()
        self.said.clear()
        doc = archs.run(self.arch, self.config, tools=self.tools, note=self.said.append, **asked)
        self.assertEqual(doc, self.arch.read())
        self.assertIn(doc["state"], archs.STATES)
        return doc

    def land(self) -> dict:
        self.tools.calls.clear()
        self.said.clear()
        doc = archs.land(self.arch, self.config, tools=self.tools, note=self.said.append)
        self.assertEqual(doc, self.arch.read())
        return doc

    def step(self, doc: dict, name: str) -> dict:
        return doc["steps"][archs.STEPS.index(name)]

    def consent(self) -> None:
        self.leave(os.path.join(archs.archs_root(), archs.CONSENT_FILE), json.dumps({"answer": "always", "upgrade": "u1", "ask": "u1-q1", "at": "2026-12-22T08:00:00+01:00"}))

    def here(self) -> list:
        """The files of the model's folder."""
        folder = os.path.join(self.models, NAME)
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []

    def command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["arch", *argv])
        return code, out.getvalue(), err.getvalue()

    # ---- the eight steps

    def test_a_model_of_known_parts_goes_through_eight_steps(self):
        doc = self.go()
        self.assertEqual((doc["id"], doc["repo"], doc["state"], doc["way"], doc["reference"], doc["library"], doc["quant"]), ("a1", REPO, "ready", "table", "class", "5.26.0", "Q4_K_M"))
        self.assertEqual([(step["name"], step["state"]) for step in doc["steps"]], [(name, "done") for name in archs.STEPS])
        self.assertEqual(doc["says"], "Ho scritto io la parte che mancava: i numeri sono quelli del programma di chi l'ha fatto.")
        self.assertEqual(doc["file"], os.path.join(self.models, NAME, "Flint-40B-Q4_K_M.gguf"))
        made = json.loads(slurp(doc["file"]))
        self.assertEqual((made["quant"], made["keys"]), ("Q4_K_M", {"general.basename": NAME, "general.source.url": "https://huggingface.co/" + REPO, "overgear.arch": "a1"}))
        self.assertEqual(self.said, ["Nessun motore sa ancora leggere «Flint-40B»: lo sto scrivendo io (parte %d di 8).%s" % (number, " È fatto di pezzi che conosco." if number > 1 else "") for number in range(1, 9)])
        self.assertEqual(len({step["says"] for step in doc["steps"]}), 8)
        self.assertEqual(self.tools.quant_was_asked_with["num_hidden_layers"], 4)  # what his configuration says of the context and of the windows
        self.assertEqual(self.tools.calls, ["read_source", "look", "prepare class 5.26.0", "search", "keys", "verdict", "text", "quant_for", "need", "weights", "cut", "need", "whole", "smaller", "card"])

    def test_a_new_memory_stops_at_the_look(self):
        self.tools.says["look"] = {"way": "wait", "says": "", "why": "layer_types has linear_attention", "part": None}
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"]), ("waits", "Flint-40B ha una memoria di tipo nuovo, che non so scrivere: aspetto il motore ufficiale e riprovo ogni giorno."))
        self.assertEqual((doc["why"], self.tools.calls, self.here()), ("layer_types has linear_attention", ["read_source", "look"], []))
        self.go()
        self.assertEqual(self.tools.calls, [])
        self.leave(os.path.join(self.general, "0001-fm-composed.patch"), "+ the general file, which knows this memory now\n")
        del self.tools.says["look"]
        self.assertEqual(self.go()["state"], "ready")

    def test_what_the_look_says_of_two_parts_is_what_he_reads(self):
        self.tools.says["look"] = {"way": "wait", "says": "Flint-40B ha due pezzi che non conosco: aspetto il motore ufficiale e riprovo ogni giorno.", "why": "residual and attention_gate", "part": None}
        self.tools.says["public"] = True
        self.assertEqual(self.go()["says"], "Flint-40B ha due pezzi che non conosco: aspetto il motore ufficiale e riprovo ogni giorno. Qualcuno lo sta già scrivendo in pubblico, ma non uso il codice di estranei.")

    # ---- what is made again, and what is not

    def test_a_step_cut_in_the_middle_is_made_again(self):
        self.tools.breaks["cut"] = Killed()
        with self.assertRaises(Killed):
            self.go()
        doc = self.arch.read()
        self.assertEqual((doc["state"], self.step(doc, "cut")["state"], self.step(doc, "weights")["state"]), ("running", "running", "done"))
        del self.tools.breaks["cut"]
        self.assertEqual(self.go()["state"], "ready")
        self.assertEqual(self.tools.calls, ["cut", "need", "whole", "smaller", "card"])

    def test_what_a_step_left_is_on_the_disk_before_the_record_says_so(self):
        seen = []

        def sync():
            step = next(step for step in self.arch.read()["steps"] if step["state"] != "done")
            seen.append((step["name"], step["state"], os.path.exists(os.path.join(self.arch.work, "table.json"))))
        with mock.patch.object(os, "sync", sync):  # a power-off takes away what was not
            self.go(until="text")
        self.assertEqual(seen, [("look", "running", False), ("maker", "running", False), ("table", "running", True), ("text", "running", True)])

    def test_a_day_later_with_nothing_changed_no_step_is_made(self):
        record = os.path.join(self.arch.dir, "ARCH.json")
        for name, answer, state in (("verdict", WRONG, "waits"), ("cut", WRONG, "waits"), (None, None, "ready")):
            with self.subTest(name):
                self.tools.says = {name: answer} if name else {}
                self.tools.stamp += "+"  # another engine: what waits is made again
                self.assertEqual(self.go()["state"], state)
                self.assertTrue(self.tools.calls)
                before = slurp(record), os.stat(record).st_mtime_ns
                self.assertEqual((self.go()["state"], self.tools.calls, self.said), (state, [], []))
                self.assertEqual((slurp(record), os.stat(record).st_mtime_ns), before)

    def test_another_brain_or_a_new_general_patch_starts_again_at_the_table(self):
        self.tools.says.update(search=LOST, values=LOST)
        again = ["search", "Brain", "values"]
        self.assertEqual((self.go()["state"], self.tools.calls[3:]), ("waits", again))
        self.brain = "muse"
        self.assertEqual((self.go()["state"], self.tools.calls), ("waits", again))
        self.leave(os.path.join(self.general, "0002-another.patch"), "+ a part of another model\n")
        self.assertEqual((self.go()["state"], self.tools.calls), ("waits", again))
        self.go()
        self.assertEqual(self.tools.calls, [])

    def test_words_that_were_not_read_are_tried_again_with_a_new_reader(self):
        """On 2026-12-29 the program that reads the words learned a rule, and the job that waited for it did nothing: no digest of the job had that file in it."""
        programs = os.path.join(os.path.dirname(self.general), "programs")
        self.leave(os.path.join(programs, "tokens.py"), "one\n")
        with mock.patch.object(archs.archfile, "JUDGE", programs):
            self.tools.says["text"] = {"passed": False, "vocabulary": None, "texts": {}, "first_difference": None, "prompt": "none", "message": "the engine has no \\d"}
            self.assertEqual(self.go()["state"], "waits")
            self.assertEqual((self.go()["state"], self.tools.calls), ("waits", []))
            self.leave(os.path.join(programs, "tokens.py"), "two\n")
            del self.tools.says["text"]
            self.assertEqual((self.go()["state"], self.tools.calls[0]), ("ready", "text"))
            self.leave(os.path.join(programs, "tokens.py"), "three\n")  # what stands is not made again
            self.assertEqual((self.go()["state"], self.tools.calls), ("ready", []))

    def test_a_new_revision_of_the_repository_starts_again_at_the_look(self):
        self.tools.says["verdict"] = WRONG
        self.go()
        self.sha = "2" * 40  # its card alone was written again: the steps read nothing else than before
        self.go()
        self.assertEqual(self.tools.calls, ["read_source", "look"])
        self.sha, self.tools.config = "3" * 40, {**self.tools.config, "num_hidden_layers": 5}
        self.assertEqual(self.go()["state"], "waits")
        self.assertEqual(self.tools.calls, ["read_source", "look", "prepare class 5.26.0", "search", "keys", "verdict"])

    def test_a_site_that_does_not_answer_changes_nothing(self):
        self.tools.says["verdict"] = WRONG
        before = self.go()
        with mock.patch.object(hf, "revision", side_effect=hf.HfError("no answer")):
            self.assertEqual((self.go(), self.tools.calls), (before, []))

    # ---- whose program is the reference

    def test_no_program_runs_without_his_yes(self):
        self.tools.own_program = True
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"]), ("asks", "Per controllare «Flint-40B» devo eseguire il programma Python di chi l'ha fatto, chiuso in una scatola senza rete e senza i tuoi file. Posso?"))
        self.assertEqual((self.tools.calls, doc["reference"], archs.consent()), (["read_source", "look"], None, None))
        self.go()
        self.assertEqual(self.tools.calls, [])
        self.consent()
        self.assertEqual((self.go()["reference"], self.tools.calls[0]), ("program", "prepare program 5.26.0"))

    def test_the_release_that_the_configuration_names_is_tried_second(self):
        self.tools.own_program, self.tools.library = True, "4.57.1.dev0"
        self.tools.breaks["prepare program 5.26.0"] = Refused("the maker's program: ImportError: cannot import name 'Cache'")
        self.consent()
        doc = self.go()
        self.assertEqual((doc["state"], doc["reference"], doc["library"]), ("ready", "program", "4.57.1"))
        self.assertEqual(self.tools.calls[2:5], ["prepare program 5.26.0", "install 4.57.1", "prepare program 4.57.1"])
        self.assertIn("cannot import name 'Cache'", self.step(doc, "maker")["why"])
        self.tools.breaks["prepare program 4.57.1"] = Refused("the maker's program: it needs flash_attn")
        self.tools.sealed = "judge-2"
        self.assertEqual((self.go()["reference"], self.tools.calls[:3]), ("class", ["prepare program 5.26.0", "prepare program 4.57.1", "prepare class 5.26.0"]))

    def test_a_class_that_gives_other_numbers_than_the_program_is_named(self):
        self.tools.own_program = True
        self.tools.says["prepare program 5.26.0"] = {"class": "Flint", "own_code": True, "transformers": "5.26.0", "agree": False, "models": {}, "seal": "judge-1"}
        self.consent()
        doc = self.go()
        self.assertEqual((doc["state"], doc["reference"], self.step(doc, "maker")["why"]), ("ready", "program", "the official class gives other numbers than the maker's program"))

    def test_a_release_that_cannot_be_had_leaves_the_newest_and_the_record_says_so(self):
        self.tools.own_program = True
        self.tools.breaks.update({"prepare program 5.26.0": Refused("the maker's program: ImportError"), "install 4.57.1": Refused("transformers 4.57.1 is not installed: no wheel for this Python")})
        self.consent()
        doc = self.go()
        self.assertEqual((doc["state"], doc["reference"], doc["library"]), ("ready", "class", "5.26.0"))
        self.assertEqual(self.tools.calls[2:5], ["prepare program 5.26.0", "install 4.57.1", "prepare class 5.26.0"])
        self.assertEqual(self.step(doc, "maker")["why"], "program with transformers 5.26.0: the maker's program: ImportError; transformers 4.57.1 is not installed: no wheel for this Python")

    def test_a_release_that_went_with_the_old_environment_is_installed_again(self):
        self.tools.releases = {"5.26.0": {}}
        self.tools.says["verdict"] = WRONG
        self.assertEqual(self.go()["library"], "4.57.1")
        del self.tools.releases["4.57.1"]
        self.tools.stamp = "engine-2"
        self.assertEqual((self.go()["says"][:40], self.tools.calls), ("Il motore scritto qui per «Flint-40B» no", ["install 4.57.1", "search", "keys", "verdict"]))
        del self.tools.releases["4.57.1"]
        self.tools.stamp, self.tools.breaks["install 4.57.1"] = "engine-3", Refused("the index does not answer")
        for _ in range(2):
            self.assertEqual((self.go()["why"], self.tools.calls), ("the index does not answer", ["install 4.57.1"]))

    def test_a_release_with_a_command_in_its_name_is_not_installed(self):
        for named in ("--index-url=https://evil.example", "git+https://evil.example/x", "$(id)", "latest", "5.10", 5, None):
            with self.subTest(named=named):
                self.tools.library, self.tools.releases = named, {"5.26.0": {}}
                self.sha = hashlib.sha1(repr(named).encode()).hexdigest()
                self.assertEqual(self.go()["state"], "waits")
                self.assertEqual([call for call in self.tools.calls if call.startswith("install")], [])

    def test_with_no_the_official_class_is_the_reference_and_unread_keys_are_doubts(self):
        self.tools.own_program = True
        self.tools.says["keys"] = [dict(KNOWN), dict(DOUBT)]
        self.consent()  # of another day: what he says now counts
        doc = self.go(official_only=True)
        self.assertEqual((doc["state"], doc["reference"]), ("ready", "class"))
        self.assertEqual([call for call in self.tools.calls if call.startswith(("prepare", "key ", "Brain"))], ["prepare class 5.26.0"])
        self.assertEqual(doc["asked"], [{"key": "use_sliding_window", "value": False, "matters": None, "why": "the reference never reads it"}])
        self.assertTrue(self.said[4].endswith("Una riga delle istruzioni di «Flint-40B» non è chiara: decide la prova sul testo."), self.said[4])

    def test_his_no_counts_when_the_part_of_the_model_lands_too(self):
        self.a_part_is_missing()
        self.tools.own_program = True
        self.tools.says["keys"] = [dict(DOUBT)]
        self.go(official_only=True)
        doc = self.land()
        self.assertEqual((doc["part"]["landed"], [key["matters"] for key in doc["asked"]], [call for call in self.tools.calls if call.startswith("key ")]), (True, [None], []))

    def test_neither_program_nor_class_waits(self):
        self.tools.releases = {"5.26.0": {}}
        self.tools.breaks["install 4.57.1"] = Refused("no such release yet")
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"]), ("waits", "Non ho un programma con cui controllare i numeri di «Flint-40B»: aspetto il motore ufficiale e riprovo ogni giorno."))
        self.assertEqual((doc["reference"], self.here()), (None, []))
        self.go()
        self.assertEqual(self.tools.calls, ["install 4.57.1"])  # whether it is there by now is all that a day later asks
        del self.tools.breaks["install 4.57.1"]
        self.assertEqual((self.go()["library"], self.tools.calls[:2]), ("4.57.1", ["install 4.57.1", "prepare class 4.57.1"]))

    def test_a_judge_that_is_not_installed_waits_and_is_looked_for_again(self):
        self.tools.releases = {}
        with mock.patch.object(self.tools, "environment", side_effect=Refused("no environment of the makers; run scripts/build-arch-env.sh")):
            for _ in range(2):
                doc = self.go()
                self.assertEqual((doc["state"], doc["says"], doc["why"]), ("waits", "Aspetto che siano installati i programmi che servono a scrivere un motore.", "no environment of the makers; run scripts/build-arch-env.sh"))
        self.tools.releases = {"5.26.0": {"flint": "FlintForCausalLM"}}
        self.assertEqual(self.go()["state"], "ready")
        for gone in ("environment", "engine"):  # a job that was ready says what it waits for, and is ready again once it is back
            with self.subTest(gone), mock.patch.object(self.tools, gone, side_effect=Refused("it is not here any more")):
                self.assertEqual((self.go()["state"], self.arch.read()["why"]), ("waits", "it is not here any more"))
            self.assertEqual(self.go()["state"], "ready")

    def test_his_yes_is_asked_before_the_judge_is_installed(self):
        self.tools.own_program = True
        with mock.patch.object(self.tools, "environment", side_effect=Refused("no environment of the makers")):
            for _ in range(2):
                self.assertEqual(self.go()["state"], "asks")
        self.consent()
        self.assertEqual(self.go()["state"], "ready")

    # ---- the table, and what the brain is asked

    def test_the_table_is_done_only_by_the_judges_word(self):
        self.tools.says["verdict"] = WRONG
        doc = self.go()
        self.assertEqual((doc["state"], self.step(doc, "table")["state"]), ("waits", "waits"))
        self.assertEqual(doc["says"], "Il motore scritto qui per «Flint-40B» non è ancora giusto: i numeri si separano allo strato 3. Non lo installo; riprendo da lì.")
        self.assertIn("layer 2, point Qcur_rope", doc["why"])
        self.assertEqual((self.tools.calls[-1], doc["tried"], self.here()), ("verdict", {"rope_size": [0, "windowed"]}, []))
        self.tools.stamp, self.tools.says["verdict"] = "engine-2", STOPPED
        self.assertEqual(self.go()["says"], "Il motore scritto qui per «Flint-40B» non parte ancora. Non lo installo; riprendo da lì.")

    def test_the_brain_is_asked_only_when_the_search_ends_wrong(self):
        self.go()
        self.assertEqual({"Brain", "values", "block"} & set(self.tools.calls), set())
        self.tools.stamp, self.tools.says["search"] = "engine-2", LOST
        self.assertEqual((self.go()["state"], self.tools.calls[:5]), ("ready", ["search", "Brain", "values", "keys", "verdict"]))

    def test_a_brain_that_does_not_answer_is_asked_again_the_next_day(self):
        self.tools.says["search"], self.tools.breaks["values"] = LOST, OSError("connection refused")
        for _ in range(2):
            doc = self.go()
            self.assertEqual((doc["state"], self.tools.calls[-1]), ("waits", "values"))
            self.assertIn("i numeri si separano allo strato 3", doc["says"])
        self.assertEqual(slurp(self.arch.diary).count("OSError: connection refused"), 2)
        with mock.patch.object(drivers, "brain", side_effect=drivers.DriverError("no brain")):
            self.tools.breaks["Brain"] = drivers.DriverError("no brain")
            self.assertEqual(self.go()["state"], "waits")
            self.go()
            self.assertEqual(self.tools.calls, [])  # there is none: nothing changes until he chooses one

    def a_part_is_missing(self) -> None:
        self.tools.says.update(look={"way": "part", "says": "", "why": "residual", "part": {"block": "residual", "tensors": {}, "keys": []}}, search=LOST)

    def test_a_part_of_its_own_enters_the_family_before_the_last_word(self):
        self.a_part_is_missing()
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"], doc["way"], self.tools.calls[3:]), ("waits", "Il pezzo che mancava è giusto: lo aggiungo al motore.", "part", ["search", "Brain", "block"]))
        self.assertEqual((doc["part"]["name"], doc["part"]["landed"]), ("flint", False))
        self.assertIn("Ha un pezzo che non conosco: provo a scriverlo.", self.said[1])
        self.brain = "muse"  # what the judge found right is not written again
        self.assertEqual((self.go()["state"], self.tools.calls), ("waits", []))
        self.sha, self.tools.config = "2" * 40, {**self.tools.config, "num_hidden_layers": 5}  # it was right for other numbers than these
        self.go(until="maker")
        with self.assertRaisesRegex(archs.ArchError, "a1 has no part to bring into the engine; "):
            self.land()
        self.assertEqual((self.go()["part"]["landed"], self.tools.calls), (False, ["search", "Brain", "block"]))
        doc = self.land()
        self.assertEqual((doc["state"], self.step(doc, "table")["state"], doc["part"]["landed"], self.tools.calls), ("running", "done", True, ["land flint", "verdict", "keys", "verdict"]))
        self.assertEqual(self.said[0], "Nessun motore sa ancora leggere «Flint-40B»: lo sto scrivendo io (parte 3 di 8). Il pezzo che mancava è giusto: lo aggiungo al motore.")
        self.assertEqual(json.loads(slurp(os.path.join(self.arch.work, "table.json")))["architecture"], "fm-flint")
        self.assertEqual((self.go()["state"], self.tools.calls[0]), ("ready", "text"))
        self.go()
        self.assertEqual(self.tools.calls, [])
        with self.assertRaisesRegex(archs.ArchError, "a1 has no part to bring into the engine; "):
            self.land()

    def test_a_landing_that_was_cut_is_made_again_and_the_brain_is_not_asked(self):
        self.a_part_is_missing()
        self.go()
        self.tools.breaks["land flint"] = Killed()
        with self.assertRaises(Killed):
            self.land()
        self.leave(os.path.join(self.general, "0002-flint.patch"), "+ half of it\n")
        del self.tools.breaks["land flint"]
        with mock.patch.object(self.tools, "engine", side_effect=Refused("the build of the engine is not whole")):  # which only the landing puts right
            self.assertEqual((self.go()["says"], self.tools.calls), ("Il pezzo che mancava è giusto: lo aggiungo al motore.", []))
        self.assertEqual((self.land()["part"]["landed"], self.go()["state"]), (True, "ready"))

    def test_a_part_that_breaks_an_older_one_is_not_installed(self):
        self.a_part_is_missing()
        self.go()
        self.tools.breaks["land flint"] = Refused("the part breaks a2; the family is as it was", part_is_wrong=True)
        doc = self.land()
        self.assertEqual((doc["state"], doc["says"]), ("waits", "Il pezzo che ho scritto per «Flint-40B» non va d'accordo con quelli che c'erano: non lo installo."))
        self.assertEqual((doc["why"], doc["part"], self.here()), ("the part breaks a2; the family is as it was", None, []))
        self.go()
        self.assertEqual(self.tools.calls, [])
        self.brain = "muse"
        self.assertEqual((self.go()["says"], self.tools.calls), ("Il pezzo che mancava è giusto: lo aggiungo al motore.", ["search", "Brain", "block"]))

    def test_a_landing_that_something_else_stopped_keeps_the_part(self):
        self.a_part_is_missing()
        self.go()
        self.tools.breaks["land flint"] = Refused("scripts/llama-fm-patches has uncommitted changes")
        doc = self.land()
        self.assertEqual((doc["state"], doc["says"], doc["why"]), ("waits", "Qualcosa non è riuscito mentre scrivevo il motore per «Flint-40B»: ci riprovo.", "scripts/llama-fm-patches has uncommitted changes"))
        self.assertEqual((self.go()["part"]["landed"], self.tools.calls), (False, []))  # nobody writes it again
        del self.tools.breaks["land flint"]
        self.assertEqual((self.land()["part"]["landed"], self.go()["state"]), (True, "ready"))

    def test_a_part_that_cannot_be_written_is_not_asked_for_every_day(self):
        self.a_part_is_missing()
        self.tools.breaks["block"] = Refused("another part is in the family as fm-flint", part_is_wrong=True)
        self.assertEqual((self.go()["state"], "block" in self.tools.calls), ("waits", True))
        self.assertEqual((self.go()["state"], self.tools.calls), ("waits", []))

    def test_a_part_that_is_in_the_family_serves_the_next_model_of_its_kind(self):
        self.tools.defaults = {"norm_topk_prob": True}
        self.a_part_is_missing()
        self.go()
        first, self.arch, self.tools.defaults = self.arch, archs.make("flint-lab/Flint-1B"), {}
        self.assertEqual((self.go()["state"], self.tools.calls[3:]), ("waits", ["search", "Brain", "block"]))  # it is not in the engine yet
        self.arch = first
        self.land()
        self.arch, self.tools.config = archs.make("flint-lab/Flint-7B"), {**self.tools.config, "num_hidden_layers": 2}
        doc = self.go()
        self.assertEqual((doc["id"], doc["state"], doc["part"]["name"], self.tools.calls[3:6]), ("a3", "ready", "flint", ["verdict", "keys", "verdict"]))
        self.assertIs(self.tools.laid_on["norm_topk_prob"], True)  # the job that wrote the part knows what the class adds
        self.arch, self.tools.config = archs.make("flint-lab/Flint-X"), {**self.tools.config, "num_hidden_layers": 3}
        with mock.patch.object(self.tools, "parts", []):  # for this one the numbers are others: it gets a part of its own
            self.assertEqual((self.go()["state"], self.tools.calls[3:]), ("waits", ["verdict", "search", "Brain", "block"]))

    # ---- the real sizes

    def test_a_configuration_whose_type_is_no_word_has_no_official_class(self):
        for config in ({}, {"model_type": ["flint"]}, {"model_type": "flint", "text_config": {"model_type": {}}}):
            with self.subTest(config):
                self.assertIsNone(archs.official_class(types.SimpleNamespace(classes={"flint": "FlintForCausalLM"}), config))

    def test_a_text_model_inside_another_has_the_class_of_its_own_type(self):
        self.tools.config = {"model_type": "flint_sees", "text_config": {"model_type": "flint", "num_hidden_layers": 4}, "num_hidden_layers": 4}
        doc = self.go()
        self.assertEqual((doc["reference"], doc["state"]), ("class", "ready"))
        self.assertIn("prepare class 5.26.0", self.tools.calls)

    def test_a_table_that_does_not_fit_the_real_model_downloads_nothing(self):
        lines = ["tensor 'model.vision.weight' [7, 9] of the checkpoint: no line of the table takes it"]
        self.tools.says["misfits"] = lambda *given: lines
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"]), ("waits", "Il motore scritto qui per «Flint-40B» dà i numeri giusti sui modelli piccoli, ma non torna con le misure di quello vero: non lo scarico."))
        self.assertEqual((self.step(doc, "table")["state"], [call for call in self.tools.calls if call in ("text", "weights")], doc["brought"]), ("waits", [], []))
        self.assertEqual(doc["why"], lines[0])
        self.assertEqual((self.go()["state"], self.tools.calls), ("waits", []))  # nothing has changed
        del self.tools.says["misfits"]
        self.tools.stamp = "engine-2"
        self.assertEqual(self.go()["state"], "ready")

    def test_the_table_is_laid_on_the_numbers_of_the_real_model(self):
        """The maker's file says what it says; of what his class adds, the numbers of the small model are not those of the real one."""
        self.tools.defaults = {"norm_topk_prob": True, "head_dim": 16, "num_hidden_layers": 2}
        self.tools.changed = {"num_hidden_layers": [4, 2], "head_dim": [128, 16], "layer_types": [["full"] * 4, ["full"] * 2], "rope_parameters": [{"rope_theta": 1.0}, {"rope_theta": 2.0}],
                              "n_heads": ["24 is refused: ValueError", 8]}
        self.go()
        self.assertEqual(self.tools.laid_on, {"norm_topk_prob": True, "head_dim": 128, "layer_types": ["full"] * 4, **self.tools.config, "transformers_version": "4.57.1"})

    def test_the_real_check_takes_a_real_model_and_refuses_one_tensor_more(self):
        config, table, real = of("flint", "config"), of("flint", "table"), tensors("flint")
        self.tools.says["misfits"] = lambda _, laid_on, given: archtable.misfits(table, {**laid_on, **config}, given)
        self.tools.defaults = DEFAULTS
        for more, state in (({}, "ready"), ({"model.vision.weight": ["BF16", [7, 9]]}, "waits")):
            with self.subTest(state):
                self.arch, self.sha = archs.make("flint-lab/Flint-%s" % state), hashlib.sha1(state.encode()).hexdigest()
                self.tools.tensors = {**real, **more}
                self.assertEqual(self.go()["state"], state)

    def test_a_key_that_the_brain_settles_is_no_doubt(self):
        self.tools.says["keys"] = [dict(KNOWN), dict(DOUBT)]
        doc = self.go()
        self.assertEqual(doc["asked"], [{"key": "use_sliding_window", "value": False, "matters": False, "why": "the window is given by another key"}])
        self.assertNotIn("istruzioni", " ".join(self.said))
        self.assertEqual([item["by"] for item in json.loads(slurp(os.path.join(self.arch.work, "KEYS.json")))], ["list", "brain"])
        self.tools.stamp, self.tools.breaks["key use_sliding_window"] = "engine-2", OSError("connection refused")
        self.assertEqual((self.go()["state"], self.arch.read()["asked"][0]["matters"]), ("ready", None))
        self.assertIn("Una riga delle istruzioni", " ".join(self.said))
        self.tools.stamp = "engine-3"  # it is asked again: until then there is no doubt
        self.go()
        self.assertEqual(self.said[0], "Nessun motore sa ancora leggere «Flint-40B»: lo sto scrivendo io (parte 3 di 8). È fatto di pezzi che conosco.")

    # ---- words, weights, file, card

    def test_words_that_are_cut_in_another_way_stop_before_the_weights(self):
        self.tools.says["text"] = {"passed": False, "vocabulary": "rules", "texts": {}, "first_difference": {"text": "table", "at": 41, "maker": 220, "engine": 256}, "prompt": "same", "message": "table, token 41"}
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"]), ("waits", "Il motore scritto qui legge le parole di «Flint-40B» in modo diverso da chi l'ha fatto: non lo installo."))
        self.assertIn('"at": 41', doc["why"])
        self.assertEqual(self.here(), [])
        self.tools.stamp = "engine-2"
        self.tools.says["text"] = {"passed": False, "vocabulary": None, "texts": {}, "first_difference": None, "prompt": "none", "message": "a rule mixes categories with signs outside ASCII"}
        self.assertIn("a rule mixes categories", self.go()["why"])

    def test_too_little_room_waits_and_says_how_much(self):
        self.tools.breaks["need"] = Refused("12300000000 bytes lack", needed=97000000000, lacks=12300000000)
        for _ in range(2):  # the room can be there the next day
            doc = self.go()
            self.assertEqual((doc["state"], doc["says"], doc["needed"], self.tools.calls[-1]), ("waits", "Per «Flint-40B» mancano 12,3 GB sul disco: aspetto che si liberino.", 97000000000, "need"))
        self.assertEqual(self.here(), [])
        room = self.tools.breaks.pop("need")
        self.assertEqual((self.go()["state"], self.arch.read()["needed"]), ("ready", None))
        self.tools.breaks["need"] = room  # for another file, with the weights here
        self.assertEqual(self.go(quant="Q8_0")["state"], "waits")
        del self.tools.breaks["need"]
        self.assertEqual(self.go()["state"], "ready")

    def test_nothing_is_downloaded_for_a_file_that_the_card_could_not_judge(self):
        self.tools.measured_there = False
        for _ in range(2):  # they can be there the next day
            doc = self.go()
            self.assertEqual((doc["state"], doc["says"], "weights" in self.tools.calls, self.here()), ("waits", archs.SAYS["not measured"] % NAME, False, []))
        self.tools.measured_there = True
        self.assertEqual(self.go()["state"], "ready")

    def test_a_model_that_is_too_large_is_said_so_and_nothing_is_downloaded(self):
        no_file = archfile.ArchFileError("no file of flint-lab/Flint-40B from Q8_0 down to Q4_K_M fits this machine at 131072 tokens of context")
        for his, says in (({"context": 1048576}, "Per questo PC «Flint-40B» è troppo grande con così tanto contesto, anche nel file più piccolo che so preparare: chiedilo con un contesto più corto."),
                          ({"quant": "q3_k_l"}, "Non so preparare «Flint-40B» in Q3_K_L: chiedilo senza dire quanto comprimerlo, e scelgo io.")):
            with self.subTest(his), mock.patch.object(self.tools, "quant_for", side_effect=no_file) as asked:
                for times in (1, 2):  # the machine can be a larger one the next day
                    doc = self.go(**his)
                    self.assertEqual((doc["state"], doc["says"], doc["why"], asked.call_count, self.here()), ("waits", says, str(no_file), times, []))
        doc = self.go()  # asked again without: what could not be done is not asked for any more
        self.assertEqual((doc["state"], doc["quant"], doc["context"]), ("ready", "Q4_K_M", None))

    def test_an_error_of_the_count_is_not_a_model_that_is_too_large(self):
        with mock.patch.object(self.tools, "quant_for", side_effect=ValueError("max() iterable argument is empty")):
            doc = self.go()
        self.assertEqual((doc["state"], doc["says"], doc["why"]), ("failed", archs.SAYS["failed"] % NAME, "weights: ValueError: max() iterable argument is empty"))

    def test_a_configuration_that_is_none_is_waited_for_in_plain_words(self):
        """What the maker published is not what every model has: the job says so before anything reads it, looks again the next time, and goes on once it is right."""
        real = self.tools.read_source
        for text in ("{", "[]", "null", '{"layer_types": 3}', '{"text_config": {"layer_types": [1, 2]}}', '{"sliding_window": "4096"}', "\udcff"):
            def read_source(repo, directory, text=text, **more):
                source = real(repo, directory, **more)
                with open(os.path.join(directory, "config.json"), "w", encoding="utf-8", errors="surrogateescape") as stream:
                    stream.write(text)
                return source
            with self.subTest(text), mock.patch.object(self.tools, "read_source", read_source):
                self.tools.calls.clear()
                doc = self.go()
                self.assertEqual((doc["state"], doc["says"], self.tools.calls), ("waits", "La configurazione di «Flint-40B» non è scritta come dovrebbe: aspetto che chi l'ha fatto la corregga.", ["read_source"]))
                self.assertRegex(doc["why"], r"^config\.json of Flint-40B is not what a model has: [^\n]+; its maker has to correct it$")
                self.assertNotRegex(doc["why"], "Error|object|attribute")
        self.assertEqual(self.go()["state"], "ready")

    def test_the_room_is_counted_before_the_weights_and_again_before_they_are_one_file(self):
        counted = []

        def need(source, quant):
            counted.append(self.here())
            if len(counted) == 2:  # something else has come to the disk meanwhile
                raise Refused("no room", needed=41, lacks=300000000)
            return {"weights": 32, "whole": 32, "whole_type": "bf16" if len(counted) == 1 else "q8_0", "file": 9, "peak": 73}
        with mock.patch.object(self.tools, "need", need):
            doc = self.go()
            self.assertEqual((doc["state"], doc["needed"], self.tools.calls[-1], counted), ("waits", 41, "cut", [[], [*PUBLISHED]]))
            self.leave(os.path.join(self.models, NAME, "Flint-40B-Q4_K_M.gguf.whole.part"), "half of it, of a run that was cut: its room is free")
            doc = self.go()
        self.assertEqual((doc["state"], doc["needed"], json.loads(slurp(doc["file"]))["whole"]["type"], counted[2]), ("ready", None, "q8_0", [*PUBLISHED]))

    def test_what_it_brings_is_in_the_record_before_the_first_byte(self):
        folder = os.path.join(self.models, NAME)
        self.leave(os.path.join(folder, WEIGHTS[0]), WEIGHTS[0])  # his, from before
        paths = [os.path.join(folder, name) for name in ("config.json", "tokenizer.json", WEIGHTS[1])]

        def weights(*asked, **more):  # a power-off here leaves this record
            self.assertEqual(self.arch.read()["brought"], [{"repo": REPO, "quant": None, "files": [{"path": path, "bytes": None, "mtime_ns": None} for path in paths], "bytes": 0}])
            raise Killed
        with mock.patch.object(self.tools, "weights", weights), self.assertRaises(Killed):
            self.go()
        self.tools.breaks["smaller"] = Killed()
        with self.assertRaises(Killed):
            self.go()
        self.assertEqual([file["path"] for entry in self.arch.read()["brought"] for file in entry["files"] if file["bytes"]], [*paths, os.path.join(folder, "Flint-40B-Q4_K_M.gguf.whole")])
        del self.tools.breaks["smaller"]
        doc = self.go()
        for entry, (quant, files) in zip(doc["brought"], (("BF16", paths), ("Q4_K_M", [doc["file"]])), strict=True):
            self.assertEqual(entry, {"repo": REPO, "quant": quant, "files": [{"path": path, "bytes": os.path.getsize(path), "mtime_ns": os.stat(path).st_mtime_ns} for path in files], "bytes": sum(map(os.path.getsize, files))})
        self.assertEqual(self.arch.uses(self.config), [*(os.path.join(folder, name) for name in self.tools.site), doc["file"]])  # his too: the job needs them all

    def test_what_the_maker_wrote_again_is_in_the_file(self):
        self.tools.says["card"] = surprised = {"passed": False, "surprise": {"italiano": 5.1}, "limit": {"italiano": 1.6}, "guards": True}
        self.go()
        self.tools.says.clear()
        made = ["need", "weights", "need", "whole", "smaller", "card"]
        self.sha, self.tools.words = "2" * 40, "the words, with the talk corrected"  # the names of the table stay as they are
        doc = self.go()
        self.assertEqual((doc["state"], self.tools.calls), ("ready", ["read_source", "look", "text", *made]))
        self.assertEqual(json.loads(slurp(doc["file"]))["whole"]["words"], self.tools.words)
        self.sha, self.tools.config, self.tools.says["card"] = "3" * 40, {**self.tools.config, "rope_theta": 1000000}, surprised
        self.assertEqual(self.go()["state"], "waits")
        self.assertEqual(self.tools.calls, ["read_source", "look", "prepare class 5.26.0", "search", "keys", "verdict", *made[:2], "cut", *made[2:]])
        self.assertIn("rope_theta", slurp(os.path.join(self.models, NAME, "config.json")))

    def test_a_file_of_his_beside_the_weights_is_not_written_over(self):
        his = self.leave(os.path.join(self.models, NAME, "config.json"), "his")
        doc = self.go()
        self.assertEqual((doc["state"], slurp(his), self.tools.calls[-1]), ("failed", "his", "weights"))
        self.assertIn("it is not replaced; move it away", doc["why"])

    def test_the_weights_in_one_file_that_another_table_made_are_not_used(self):
        self.tools.breaks["smaller"] = Killed()
        with self.assertRaises(Killed):
            self.go()
        del self.tools.breaks["smaller"]
        self.tools.stamp, self.tools.vocabulary = "engine-2", "llama-bpe"
        self.assertEqual(json.loads(slurp(self.go()["file"]))["whole"]["table"]["vocabulary"], "llama-bpe")

    def test_before_the_look_nobody_knows_which_files_it_needs(self):
        self.assertEqual(self.arch.uses(self.config), [])
        self.go(until="look")
        self.assertEqual(self.arch.uses(self.config), [os.path.join(self.models, NAME, name) for name in self.tools.site])

    def test_what_only_served_a_step_goes_when_the_next_has_passed(self):
        self.tools.breaks["card"] = Killed()
        with self.assertRaises(Killed):
            self.go()
        self.assertEqual(self.here(), ["Flint-40B-Q4_K_M.gguf", "Flint-40B-Q4_K_M.gguf.whole", *PUBLISHED])
        del self.tools.breaks["card"]
        self.go()
        self.assertEqual(self.here(), ["Flint-40B-Q4_K_M.gguf", *PUBLISHED])

    def test_a_file_of_his_with_that_name_is_not_written_over(self):
        his = self.leave(os.path.join(self.models, NAME, "Flint-40B-Q4_K_M.gguf"), "his")
        doc = self.go()
        self.assertEqual((doc["state"], slurp(his)), ("failed", "his"))
        self.assertIn("is there already", doc["why"])

    def test_a_text_that_surprises_is_not_installed(self):
        self.tools.says["card"] = {"passed": False, "surprise": {"italiano": 5.1}, "limit": {"italiano": 1.6}, "guards": True}
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"]), ("waits", "Con il motore scritto qui «Flint-40B» legge male i testi di prova: non lo installo."))
        self.assertIn("italiano", doc["why"])
        self.go()
        self.assertEqual(self.tools.calls, [])

    def test_the_guards_for_rounding_are_put_in_the_same_file(self):
        self.tools.says["card"] = "again"
        doc = self.go()
        self.assertEqual((doc["state"], self.tools.calls[-3:]), ("ready", ["smaller", "card", "smaller"]))
        self.assertEqual({key: value for key, value in json.loads(slurp(doc["file"]))["keys"].items() if "guard" in key}, {"fm-composed.compose.f16_guard_matrices": True})
        self.assertEqual(self.here(), ["Flint-40B-Q4_K_M.gguf", *PUBLISHED])
        self.go()
        self.assertEqual(self.tools.calls, [])

    def test_a_ready_file_outlives_its_weights(self):
        doc = self.go()
        for name in WEIGHTS:
            os.unlink(os.path.join(self.models, NAME, name))
        self.assertEqual((self.go()["state"], self.tools.calls), ("ready", []))
        self.tools.stamp = "engine-2"  # another build: what can be judged without the weights is
        self.assertEqual((self.go()["state"], self.tools.calls), ("ready", ["search", "keys", "verdict", "text", "card"]))
        os.unlink(doc["file"])
        self.assertEqual((self.go()["state"], self.tools.calls), ("ready", ["need", "weights", "need", "whole", "smaller", "card"]))

    def test_another_quantization_or_context_makes_another_file(self):
        self.go()
        doc = self.go(quant="q8_0")
        self.assertEqual((doc["quant"], os.path.basename(doc["file"]), self.tools.calls), ("Q8_0", "Flint-40B-Q8_0.gguf", ["need", "weights", "need", "whole", "smaller", "card"]))
        doc = self.go(context=1048576)
        self.assertEqual((doc["quant"], doc["context"], self.tools.calls[0]), ("Q4_K_M", 1048576, "quant_for"))
        doc = self.go(context=524288)  # the same file fits at it
        self.assertEqual((doc["quant"], doc["state"], self.tools.calls), ("Q4_K_M", "ready", ["quant_for", "need", "weights"]))

    # ---- the job

    def test_two_runs_of_one_job_do_not_mix(self):
        def meanwhile(*asked, **more):
            with self.assertRaisesRegex(archs.ArchError, "a1 is being made by another process"):
                archs.run(archs.make(REPO), self.config, tools=self.tools, note=self.said.append)
            return RIGHT
        with mock.patch.object(self.tools, "verdict", meanwhile):
            self.assertEqual(self.go()["state"], "ready")
        self.assertEqual(self.tools.calls.count("search"), 1)

    def test_a_repository_has_one_job(self):
        self.assertEqual((archs.make(REPO.upper()).id, archs.make("other/Model").id, [arch.id for arch in archs.every()]), ("a1", "a2", ["a1", "a2"]))
        for wrong in ("Flint", "https://huggingface.co/" + REPO, "../x", "a/b/c", ""):
            with self.subTest(wrong), self.assertRaisesRegex(archs.ArchError, "owner"):
                archs.make(wrong)

    def test_an_error_of_the_program_is_kept_for_who_repairs_it(self):
        self.tools.breaks["search"] = TypeError("search() got 5")
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"], doc["why"]), ("failed", "Qualcosa non è riuscito mentre scrivevo il motore per «Flint-40B»: ci riprovo.", "table: TypeError: search() got 5"))
        self.assertIn("Traceback", slurp(os.path.join(self.arch.dir, "DIARIO.md")))
        del self.tools.breaks["search"]
        self.assertEqual((self.go()["state"], self.tools.calls[0]), ("ready", "search"))

    def test_the_commands(self):
        self.assertEqual(self.command("new", "other/Model")[0], 0)
        self.assertEqual(self.command("run", "a1", "--until", "look")[0], 0)
        self.assertEqual(self.arch.read()["state"], "running")
        self.tools.says["verdict"] = WRONG
        code, out, _ = self.command("run", "a1", "--quant", "Q5_K_M", "--context", "65536")
        self.assertEqual((code, self.arch.read()["quant"], self.arch.read()["context"]), (3, "Q5_K_M", 65536))
        self.assertIn("i numeri si separano allo strato 3", out)
        self.assertEqual(self.command("run", "a1", "--until", "maker")[0], 0)  # what is after it still waits
        self.tools.own_program, self.sha = True, "2" * 40
        self.assertEqual(self.command("run", "a1")[0], 4)
        self.tools.breaks["prepare class 5.26.0"] = TypeError("broken")
        self.assertEqual(self.command("run", "a1", "--official-only")[::2], (1, "overgear: maker: TypeError: broken; %s has the rest\n" % os.path.join(self.arch.dir, "DIARIO.md")))
        code, out, _ = self.command("show")
        self.assertEqual((code, [line.split(":")[0] for line in out.splitlines()]), (0, ["a1 failed " + REPO, "a2 running other/Model"]))
        self.assertIn("Qualcosa non è riuscito", self.command("show", "a1")[1])
        for argv in (("run", "a9"), ("show", "../a1"), ("new", "Flint"), ("land", "a1")):
            code, _, err = self.command(*argv)
            self.assertEqual(code, 1)
            self.assertRegex(err, r"\Aovergear: [^\n]+; [^\n]+\n\Z")
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            self.assertEqual([self.command(*argv)[0] for argv in (("run", "a1"), ("new", REPO), ("land", "a1"), ("show",))], [1, 1, 1, 0])

    def test_the_command_that_brings_a_part_in(self):
        self.a_part_is_missing()
        code, out, _ = self.command("run", "a1", "--until", "table")
        self.assertEqual((code, out.splitlines()[-1]), (3, "next: scripts/overgear arch land a1"))
        self.assertIn("part: flint, right and not in the engine yet", self.command("show", "a1")[1])
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            code, _, err = self.command("land", "a1")
            self.assertEqual((code, self.arch.read()["part"]["landed"]), (1, False))
            self.assertIn("the executor", err)
        self.tools.breaks["land flint"] = TypeError("broken")
        self.assertEqual(self.command("land", "a1")[0], 1)
        del self.tools.breaks["land flint"]
        self.assertEqual(self.command("run", "a1", "--until", "table")[0], 3)  # the part is still right
        self.assertEqual(self.command("land", "a1")[0], 0)
        self.assertIn("part: flint, in the engine", self.command("show", "a1")[1])
        self.assertEqual(self.command("run", "a1")[0], 0)

    def test_every_sentence_is_in_his_words(self):
        for name, sentence in archs.SAYS.items():
            with self.subTest(name):
                self.assertNotRegex(sentence, PROGRAMMERS)
                self.assertRegex(sentence, r"\A(?:%s|[A-ZÈ]).*[.?]\Z")

    # ---- the tools

    def test_a_release_is_installed_by_the_script_of_the_judge(self):
        said = os.path.join(self.root, "said")
        script = self.leave(os.path.join(trees.SCRIPTS, "build-arch-env.sh"), '#!/bin/sh\necho "$@" > %s\n' % said)
        os.chmod(script, 0o755)
        archs.Tools().install("4.57.1")
        self.assertEqual(slurp(said), "--transformers 4.57.1\n")
        self.leave(script, "#!/bin/sh\necho one\necho no release 4.57.9 >&2\nexit 3\n")
        with self.assertRaisesRegex(archs.ArchError, "4.57.9 is not installed: no release 4.57.9"):
            archs.Tools().install("4.57.9")

    def test_a_public_request_is_known_by_the_name_of_the_model(self):
        for title, state, known in (("model: add Flint support", "open", True), ("Flint-40B: fix", "open", True), ("model: add Flint support", "merged", False), ("server: flintstone", "open", False)):
            with self.subTest(title, state=state), mock.patch.object(archs.prscout, "run", return_value="r1") as run, \
                    mock.patch.object(archs.prscout, "read", return_value={"candidates": [{"title": title, "state": state, "named": True}]}):
                self.assertEqual((archs.Tools().public("flint", NAME), run.call_args[0]), (known, ("llama-next",)))
        with mock.patch.object(archs.prscout, "run", side_effect=archs.prscout.PrScoutError("no answer")):
            self.assertFalse(archs.Tools().public("flint", NAME))

    # ---- with the real `archtable`, on a site on loopback

    def test_the_real_look_reads_a_model_and_its_job_goes_on(self):
        self.tools = Looks(self, "flint")
        doc = self.go()
        self.assertEqual((doc["state"], doc["way"], doc["library"], self.step(doc, "look")["says"]), ("ready", "table", "5.26.0", "È fatto di pezzi che conosco."), doc)
        self.assertEqual(self.tools.calls[:2], ["prepare class 5.26.0", "search"])
        self.assertEqual((self.arch.source()["model_type"], self.arch.source()["sha"], self.arch.source()["bits"]), ("flint", self.sha, 16))
        self.assertTrue({"SOURCE.json", "LOOK.json", "config.json", "tokenizer.json"} <= set(os.listdir(self.arch.work)))

    def test_the_real_look_says_the_part_that_the_brain_writes(self):
        self.tools = Looks(self, "flint", {"model.layers.%d.mlp.memory.weight" % i: ["BF16", [8, 8]] for i in range(49)}, memory_slots=8)
        self.tools.says["search"] = LOST
        doc = self.go()
        self.assertEqual(doc["way"], "part", doc)
        self.assertIn("block", self.tools.calls)  # which reads the part of LOOK.json

    def test_the_real_look_leaves_a_new_memory_alone(self):
        self.tools = Looks(self, "flint", layer_types=["linear_attention"] * 49)
        doc = self.go()
        self.assertEqual((doc["state"], doc["says"], self.tools.calls), ("waits", "Flint-40B ha una memoria di tipo nuovo, che non so scrivere: aspetto il motore ufficiale e riprovo ogni giorno.", []))

    def test_the_tools_are_asked_as_they_are_written(self):
        checked = 0
        for module, names in archs.TOOLS_OF.items():
            if importlib.util.find_spec("overgear." + module):
                for name in names.split():
                    with self.subTest(module + "." + name):
                        real = inspect.signature(getattr(importlib.import_module("overgear." + module), name)).parameters
                        played = list(inspect.signature(getattr(self.tools, name)).parameters)
                        self.assertEqual([given for given in real if given in played], played)
                        self.assertEqual([given for given, parameter in real.items() if given not in played and parameter.default is parameter.empty], [])
                        checked += 1
        if not checked:
            self.skipTest("overgear.%s are not written yet" % ", overgear.".join(archs.TOOLS_OF))


if __name__ == "__main__":
    unittest.main()

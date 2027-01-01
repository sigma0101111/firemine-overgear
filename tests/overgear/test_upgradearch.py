"""upgradearch: what an upgrade does about a model that no engine reads, from the words that the user typed to the campaign of the file that was written for it.

The runner is the real one, and so are the job of the engine and its commands; its tools are those of test_archs.py, with the real `archfile` for the room, the quantization and the download. The site publishes weights beside files, and the upstream of llama.cpp is a small repository of the test. No network, no card, no engine."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import types
import unittest
from unittest import mock

from firemine import gguf
from firemine.registry import Registry
from overgear import archfile, archjudge, archs, find, fsio, hf, launcher, scout, trees, upgrade, upgradearch

from . import test_upgrade
from .test_archfile import tensors
from .test_archs import LOST, NAME, REPO, WEIGHTS, WRONG, Played, Refused
from .test_settle import PhasesBase
from .test_upgrade import AWAIT, FILE_TYPES, GB, LAST, MADE_ROOM, UNKNOWN, Killed, Site, UpgradeBase, git, slurp, write_model

FORK, FREE = "fork/Flint-40B-heretic-GGUF", "free/Flint-40B-heretic-GGUF"
STEP = "Nessun motore sa ancora leggere «Flint-40B»: lo sto scrivendo io (parte %d di 8)."
ALONE = "Nessuno ha ancora pubblicato i suoi file per questo PC: li preparo qui."
FILES_WILL_COME = "Aspetto che qualcuno pubblichi i file di questo modello."
WRITTEN = "Ho scritto io la parte che mancava: i numeri sono quelli del programma di chi l'ha fatto."
YES, NO = "Sì, sempre, nella scatola chiusa", "No, aspetta il motore ufficiale"
MIRROR = scout.mirror  # what `UpgradeBase` stands in for: the upstream here is on the disk


class Tools(Played):
    """The tools of a job. What counts the room, chooses the quantization and brings the weights is the real `archfile`, on the site and the disk of the test; the file is one that the launcher reads: of an architecture that
    the engines of the test have."""

    def __init__(self, published: Site):
        super().__init__()
        self.published = published

    def read_source(self, repo, directory, revision=None, base_url=hf.BASE_URL, note=print):
        """What the site has of the repository, with the tensors of a model of 33 billion numbers, whose context takes little: at the longest that is tried, Q4_K_M is what this card holds."""
        source = super().read_source(repo, directory, revision)
        shapes = tensors(2, 64, 86_000_000, keys=64, vocab=64)
        paths = self.published.repos[repo]["files"]
        self.site = {path: slurp(place) for path, place in paths.items()}
        source.update(sha="a" * 40, files=[{"path": path, "bytes": len(content), "sha256": hashlib.sha256(content.encode()).hexdigest()} for path, content in self.site.items()], tensors=shapes,
                      parameters=sum(math.prod(shape) for _, shape in shapes.values()))
        for path, content in {**{path: content for path, content in self.site.items() if not path.endswith(".safetensors")}, "SOURCE.json": source}.items():
            self._leave(os.path.join(directory, path), content)
        return source

    def need(self, source, quant):
        self._asked("need")
        return archfile.need(source, quant)

    def quant_for(self, app, source, context, quant, maker_config=None):
        self._asked("quant_for")
        return archfile.quant_for(app, source, context, quant, maker_config)

    def weights(self, source, directory, base_url=hf.BASE_URL, note=print):
        self._asked("weights")
        return archfile.weights(source, directory, base_url, note)

    def smaller(self, engine, whole, quant, out, keys):
        self._asked("smaller")
        return write_model(out, 17, **{"general.file_type": FILE_TYPES[quant], **keys})


class WeightsSite(Site):
    """The site with repositories of weights beside those of files, which a search for files does not list; it gives the header of a file and the configuration of a model too."""

    def __init__(self, directory: str):
        super().__init__(directory)
        self.headers: list = []

    def weights(self, repo: str = REPO, downloads: int = 10, names=WEIGHTS, tags=("safetensors",), **config) -> None:
        listed = {}
        for name, content in {"config.json": json.dumps({"architectures": ["FlintForCausalLM"], "model_type": "flint", **config}), "tokenizer.json": "the words", **{name: name for name in names}}.items():
            listed[name] = os.path.join(self.directory, repo, name)
            os.makedirs(os.path.dirname(listed[name]), exist_ok=True)
            fsio.write_text(listed[name], content)
        self.repos[repo] = {"downloads": downloads, "tags": list(tags), "modified": None, "files": listed}

    def search(self, query: str, limit: int = 50, gguf: bool = True, base_url: str = "") -> list:
        return [item for item in super().search(query, len(self.repos), gguf, base_url) if not gguf or any(path.endswith(".gguf") for path in self.repos[item["id"]]["files"])][:limit]

    def revision(self, repo: str, base_url: str = "") -> dict:
        if repo not in self.repos:
            raise hf.HfError("%s: HTTP 404 Not Found" % repo, 404)
        return super().revision(repo, base_url)

    def header(self, repo: str, sha: str, path: str, size: int, base_url: str = ""):
        self.headers.append((repo, path))
        with open(self.repos[repo]["files"][path], "rb") as stream:
            return gguf.read_header(stream, size, "%s/%s" % (repo, path))

    def download(self, repo, sha, path, size, sha256, dest, base_url="", note=print) -> str:
        if os.path.exists(dest) and slurp(dest) == slurp(self.repos[repo]["files"][path]):
            return dest  # as `hf.download` says of what is there
        return super().download(repo, sha, path, size, sha256, dest, base_url, note)

    def json(self, url: str) -> tuple:
        repo, _, path = url.removeprefix(hf.BASE_URL + "/").partition("/resolve/%s/" % ("a" * 40))
        try:
            return json.loads(slurp(self.repos[repo]["files"][path])), {}
        except ValueError as error:
            raise hf.HfError("%s: the answer is not JSON" % url) from error


class UpgradeArchBase(UpgradeBase):
    def setUp(self):
        with mock.patch.object(test_upgrade, "Site", WeightsSite):
            super().setUp()
        self.tools, scripts = Tools(self.site), os.path.join(self.work, "scripts")
        os.makedirs(os.path.join(scripts, "llama-fm-patches"))
        self.upstream = os.path.join(self.work, "upstream")
        os.makedirs(self.upstream)
        git(self.upstream, "init", "-q", "-b", "master")
        self.release("b13448")
        fsio.write_text(os.path.join(scripts, "build-llama-next.sh"), "PIN=%s\nUPSTREAM=%s\n" % (git(self.upstream, "rev-parse", "HEAD").strip(), self.upstream))
        for patch in (mock.patch.object(hf, "header", self.site.header), mock.patch.object(hf, "_json", self.site.json), mock.patch.object(trees, "SCRIPTS", scripts),
                      mock.patch.dict(trees.FAMILIES, {"llama-next": dataclasses.replace(trees.FAMILIES["llama-next"], build_script=os.path.join(scripts, "build-llama-next.sh"))}), mock.patch.object(archs, "TOOLS", self.tools),
                      mock.patch.object(os, "sync", lambda: None), mock.patch.object(scout, "mirror", MIRROR)):
            patch.start()
            self.addCleanup(patch.stop)

    def release(self, tag: str, *architectures: str, classes: tuple = ()) -> None:
        """The upstream of llama.cpp publishes `tag`, which reads these architectures beside the one that it always read, and whose converter knows these classes."""
        for name, text in (("src/llama-arch.cpp", "".join('    { LLM_ARCH_%s, "%s" },\n' % (name.upper(), name) for name in ("llama", *architectures))),
                           ("conversion/__init__.py", 'from . import gone\n\nTEXT_MODEL_MAP: dict[str, str] = {%s}\nMMPROJ_MODEL_MAP: dict[str, str] = {"FlintForCausalLM": "flint"}\n' % ", ".join('"%s": "x"' % name for name in ("LlamaForCausalLM", *classes)))):
            os.makedirs(os.path.dirname(os.path.join(self.upstream, name)), exist_ok=True)
            fsio.write_text(os.path.join(self.upstream, name), text)
        git(self.upstream, "add", "-A")
        git(self.upstream, "commit", "-q", "--allow-empty", "-m", tag)
        git(self.upstream, "tag", tag)

    def share(self, quants: dict, repo: str, of: str | None = REPO, **more) -> None:
        """Files that a repository says it made from the model `of`."""
        self.publish_free(quants, repo, tags=["base_model:quantized:" + of] if of else [], **more)

    def published(self, quants: dict, repo: str = FREE, of: str | None = REPO, **header) -> None:
        """A repository of files, which says that it was made from the weights of `of`."""
        self.publish_free(quants, repo, tags=["base_model:quantized:" + of] if of else [], **header)

    def upgraded(self, words: str | None = "Flint 40B", until: str | None = None, **asked) -> dict:
        return super().upgraded(words, until, **asked)

    def again(self, doc: dict) -> dict:
        """The next run of an upgrade, with what the tools are asked in it alone."""
        self.tools.calls.clear(), self.hands.ran.clear()
        return self.go(upgrade.Upgrade.open(doc["id"]))

    def steps(self) -> list:
        """What was run for the engine: the step of each `run`, and `land`."""
        return [argv[2].removeprefix("--until=") if argv[1] == "run" else argv[1] for argv in self.hands.ran if argv[0] == "arch"]

    def file(self, quant: str = "Q4_K_M") -> str:
        return os.path.join(self.models, NAME, "%s-%s.gguf" % (NAME, quant))


class UpgradeArchTest(UpgradeArchBase):
    # ---- what somebody published comes first

    def test_a_model_that_an_engine_reads_is_not_written(self):
        self.site.weights()
        self.share({"Q4_K_M": 17, "Q4_K_S": 16}, repo=FREE)
        doc = self.upgraded()
        self.assertEqual((doc["original"], doc["arch"], self.steps(), archs.every(), doc["reference"]["path"]), (REPO, None, [], [], self.local(FREE, "Flint-40B-heretic-Q4_K_M.gguf")))
        self.assertEqual((self.site.headers, doc["slug"]), ([(FREE, "Flint-40B-heretic-Q4_K_S.gguf"), (FREE, "Flint-40B-heretic-Q4_K_M.gguf")], "flint-40b-heretic-q4-k-m"))  # the smallest file says it for all, and then the one that is taken
        # of a file of his, and of a model whose maker nobody knows, nothing is asked
        self.assertEqual(self.upgraded(write_model(os.path.join(self.work, "Of-Nobody-Q4_K_M.gguf"), 17))["slug"], "of-nobody-q4-k-m")
        self.share({"Q4_K_M": 17}, repo="other/Mica-7B-heretic-GGUF", of=None)
        self.assertEqual((self.upgraded("Mica 7B")["slug"], self.steps(), len(self.site.headers)), ("mica-7b-heretic-q4-k-m", [], 3))

    def test_a_model_that_draws_is_not_written(self):
        self.site.weights()
        self.share({"Q4_K_M": 17}, repo=FREE, arch="flux")
        with mock.patch.object(find, "descriptor", return_value={"media": "image", "arch": "flux"}):
            doc = self.upgraded(until="reference")
        self.assertEqual((doc["arch"], self.steps(), doc["reference"]["original"]), (None, [], False))  # the step `bump` tells him what it is

    def test_a_released_engine_comes_before_a_written_one(self):
        self.site.weights()
        self.share({"Q4_K_M": 17}, repo=FREE, arch="flint")
        self.release("b13500", "flint")
        doc = self.upgraded(until="reference")
        self.assertEqual((doc["arch"], doc["reference"]["repo"]), (None, FREE))  # the step `bump` moves the engine to that release
        self.assertEqual((self.steps(), archs.every()), ([], []))

    def test_a_release_that_reads_the_makers_program_is_waited_for(self):
        """Its converter knows the class of the program, and nobody has made a file yet."""
        self.site.weights()
        self.release("b13500", classes=("FlintForCausalLM",))
        for repo in (None, FORK):  # the file of a fork calls the model otherwise, and is not downloaded
            with self.subTest(repo):
                if repo:
                    self.share({"Q4_K_M": 17}, repo=repo, arch="flint-fork")
                doc = self.upgraded()
                self.assertEqual((doc["state"], doc["waits_for"], doc["arch"], self.site.downloads, archs.every()), ("waits", FILES_WILL_COME, None, [], []))

    def test_the_release_that_is_pinned_can_be_the_newest(self):
        self.site.weights(architectures=["LlamaForCausalLM"])
        doc = self.upgraded()
        self.assertEqual((doc["waits_for"], self.steps()), (FILES_WILL_COME, []))

    def test_a_release_whose_list_cannot_be_read_stops_nothing(self):
        for number, text in enumerate(("TEXT_MODEL_MAP = made(", "TEXT_MODEL_MAP = made()\n", "OTHER = 1\n", None)):
            with self.subTest(text):
                self.site.weights("flint-lab/Flint-%dB" % (40 + number))  # one of its own: a job whose numbers are right asks no release
                place = os.path.join(self.upstream, "conversion", "__init__.py")
                fsio.write_text(place, text) if text else os.unlink(place)
                git(self.upstream, "add", "-A")
                git(self.upstream, "commit", "-q", "-m", "x")
                git(self.upstream, "tag", "b1400%d" % number)
                doc = self.upgraded("Flint %dB" % (40 + number), until="reference")
                self.assertEqual(self.said_of(doc, "reference"), WRITTEN)
                self.assertIn("conversion/__init__.py", slurp(os.path.join(upgrade.upgrades_root(), doc["id"], "DIARIO.md")))

    # ---- an engine is written

    def test_a_configuration_that_is_none_is_waited_for_in_plain_words(self):
        for number, text in enumerate(("{", "[]", '{"architectures": 3}', '{"architectures": ["FlintForCausalLM"], "layer_types": 3}')):
            with self.subTest(text):
                name = "Flint-%dB" % (50 + number)
                self.site.weights("flint-lab/" + name)
                fsio.write_text(self.site.repos["flint-lab/" + name]["files"]["config.json"], text)
                doc = self.upgraded(name)
                self.assertEqual((doc["state"], doc["waits_for"], doc["brought"]), ("waits", "La configurazione di «%s» non è scritta come dovrebbe: aspetto che chi l'ha fatto la corregga." % name, []))

    def test_a_model_with_no_file_is_written_from_its_weights(self):
        self.site.weights()
        doc = self.upgraded("flint 40b")
        self.assertEqual((doc["model"], doc["original"], doc["arch"], archs.Arch.open("a1").read()["repo"]), (NAME, REPO, "a1", REPO))
        self.assertEqual((self.said_of(doc, "find"), self.said_of(doc, "reference")), (ALONE, WRITTEN))
        self.assertEqual((self.steps(), self.site.downloads), ([*archs.STEPS], [(REPO, name) for name in WEIGHTS]))
        self.assertEqual((doc["state"], doc["waits_for"], doc["questions"], doc["slug"]), ("waits", "Aspetto le misure.", 0, "flint-40b-q4-k-m"))
        self.assertEqual([rule["what"] for rule in doc["rules"]], ["kl"])

    def test_a_model_of_which_only_other_files_are_published_is_written_too(self):
        self.site.weights()
        self.site.publish(FREE, {"Flint-40B-heretic-DFlash-Q8_0.gguf": (1, {"drafter": True})}, downloads=90, tags=["base_model:quantized:" + REPO])
        doc = self.upgraded()
        self.assertEqual((self.said_of(doc, "find"), self.said_of(doc, "reference"), doc["arch"]), (ALONE, WRITTEN, "a1"))
        del self.site.repos[REPO]  # without its weights there is nothing to make a file of
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["waits_for"], doc["arch"]), ("waits", FILES_WILL_COME, None))

    def test_what_he_reads_is_said_before_it_is_done(self):
        self.site.weights()
        self.tools.says.update(look={"way": "part", "says": "", "why": "residual", "part": {"block": "residual"}}, search=LOST)
        made, read = self.made("Flint 40B"), []

        def arch(argv):
            read.append((self.steps()[-1], self.said_of(made.read(), "reference")))
            return self.hands.real(argv)
        self.hands.plays["arch"] = arch
        self.go(made)
        missing = STEP + " Ha un pezzo che non conosco: provo a scriverlo."
        self.assertEqual(read, [("look", STEP % 1), ("maker", missing % 2), ("table", missing % 3), ("land", STEP % 3 + " Il pezzo che mancava è giusto: lo aggiungo al motore."),
                                *((name, missing % number) for number, name in enumerate(archs.STEPS[3:], 4))])

    def test_a_file_of_a_fork_is_never_opened(self):
        self.site.weights()
        self.share({"Q4_K_M": 17, "Q4_K_S": 16}, repo=FORK, arch="flint-fork")
        doc = self.upgraded()
        self.assertEqual((self.site.headers, self.site.downloads, doc["reference"]["path"], doc["slug"]), ([(FORK, "Flint-40B-heretic-Q4_K_S.gguf")], [(REPO, name) for name in WEIGHTS], self.file(), "flint-40b-q4-k-m"))

    def test_a_file_of_a_fork_gives_way_to_one_that_an_engine_reads(self):
        """It is the larger of the two, and the better one by all that a name says."""
        self.share({"Q5_K_M": 18}, repo=FORK, arch="flint-fork", downloads=99)
        self.share({"Q4_K_M": 17}, repo=FREE)
        doc = self.upgraded()
        self.assertEqual((doc["reference"]["path"], [name for name in self.site.downloads if "fork" in str(name)], doc["slug"]), (self.local(FREE, "Flint-40B-heretic-Q4_K_M.gguf"), [], "flint-40b-heretic-q4-k-m"))

    def test_a_file_of_a_fork_is_not_downloaded_beside_an_original(self):
        self.publish_free({"Q5_K_M": 18}, repo="fork/Test-Model-7B-heretic-GGUF", arch="flint-fork", downloads=99)
        doc = self.upgraded("Test Model 7B")
        self.assertEqual([name for name in self.site.downloads if "fork" in str(name)], [])
        self.assertTrue(doc["files"])
        self.assertNotIn("Q5_K_M", [file["quant"] for file in doc["files"]])

    def test_a_header_that_cannot_be_read_says_nothing(self):
        self.site.weights()
        self.share({"Q4_K_M": 17}, repo=FORK, arch="flint-fork")
        self.share({"Q4_K_S": 16}, repo="broken/Flint-40B-heretic-GGUF", downloads=99)
        fsio.write_text(self.site.repos["broken/Flint-40B-heretic-GGUF"]["files"]["Flint-40B-heretic-Q4_K_S.gguf"], "no file of a model")
        doc = self.upgraded(until="reference")
        self.assertEqual((self.said_of(doc, "reference"), len(self.site.headers)), (WRITTEN, 2))
        self.assertIn("broken/Flint-40B-heretic-GGUF", slurp(os.path.join(upgrade.upgrades_root(), doc["id"], "DIARIO.md")))

    def test_a_ready_job_goes_on_as_a_file_that_he_named(self):
        self.site.weights()
        doc = self.upgraded(until="reference")
        weights = [os.path.join(self.models, NAME, name) for name in self.tools.site]
        self.assertEqual((doc["asked"]["path"], doc["reference"]), (self.file(), {"path": self.file(), "original": False}))
        self.assertEqual([(record["quant"], [file["path"] for file in record["files"]]) for record in doc["brought"]], [("BF16", weights), ("Q4_K_M", [self.file()])])
        self.assertEqual(doc["brought"], archs.Arch.open("a1").read()["brought"])
        self.assertEqual(doc["uses"], [*weights, self.file()])
        doc = self.again(doc)
        self.assertEqual((self.steps(), self.hands.names()), ([], ["new"]))
        self.assertEqual((doc["files"], doc["context"]), ([{"label": "Q4_K_M", "path": self.file(), "quant": "Q4_K_M", "size": os.path.getsize(self.file())}], 1048576))
        self.assertIn(("kl", 17), [(rule["what"], rule["gap"]) for rule in doc["rules"]])

    def test_the_file_is_the_one_that_he_asked_for(self):
        self.site.weights()
        doc = self.upgraded("Flint 40B q8_0", context=524288)
        self.assertEqual({tuple(argv[3:-2]) for argv in self.hands.ran if argv[0] == "arch"}, {("--quant=Q8_0", "--context=524288")})
        self.assertEqual((doc["asked"]["path"], doc["context"], self.hands.ran[-1][1:3]), (self.file("Q8_0"), 524288, ["--quant=Q8_0", "--context=524288"]))

    # ---- which model he means

    def test_two_models_with_his_words_are_a_question(self):
        self.site.weights()
        self.site.weights("quarry/Flint-8B", downloads=9)
        doc = self.upgraded("Flint")
        self.assertEqual(self.ask(doc, "name", "Flint-40B, di flint-lab", "Flint-8B, di quarry")["says"], "Quale di questi è «Flint»?")
        self.assertEqual(self.steps(), [])
        doc = self.go(self.answer(doc, 2))
        self.assertEqual((doc["original"], doc["questions"], self.said_of(doc, "reference")), ("quarry/Flint-8B", 1, WRITTEN))

    def test_a_model_that_is_out_in_another_form_is_waited_for(self):
        """It has a name, and nothing that a file could be made of."""
        self.site.weights(names=("pytorch_model.bin",), tags=("pytorch",))
        self.site.weights("flint-lab/Flint-8B", names=("adapter.bin",))  # it says that it has them
        for words, repo in (("Flint 40B", REPO), ("Flint 8B", "flint-lab/Flint-8B")):
            with self.subTest(words):
                doc = self.upgraded(words)
                self.assertEqual((doc["state"], doc["waits_for"], doc["original"], doc["wait"]["what"]), ("waits", FILES_WILL_COME, repo, "name"))
        self.assertEqual(archs.every(), [])

    def test_words_that_no_model_has_are_asked_about(self):
        self.site.weights()
        for words, *more in (("Granite 9B", AWAIT), ("nobody/Granite-9B", AWAIT), ("GGUF",)):
            with self.subTest(words):
                doc = self.upgraded(words)
                self.assertEqual(self.ask(doc, "name", *more)["says"], (UNKNOWN if more else "Non trovo nessun modello che si chiami «%s».") % words)
                self.assertEqual((doc["original"], doc["rules"]), (None, []))
        self.assertEqual(archs.every(), [])

    def test_a_site_that_does_not_answer_has_not_said_that_there_are_no_weights(self):
        self.site.weights()
        with mock.patch.object(self.site, "revision", side_effect=hf.HfError("HTTP 503", 503)), mock.patch.object(hf, "revision", side_effect=hf.HfError("HTTP 503", 503)):
            doc = self.upgraded()
        self.assertEqual((doc["ask"]["what"], doc["ask"]["answers"], archs.every()), ("failed", ["Riprova", LAST], []))
        self.assertEqual(self.said_of(self.go(self.answer(doc, 1)), "reference"), WRITTEN)

    def test_a_site_that_goes_down_during_the_job_is_waited_for(self):
        self.site.weights()

        def arch(argv):
            if "--until=weights" not in argv or self.up:
                return self.hands.real(argv)
            self.site.search = mock.Mock(side_effect=hf.HfError("HTTP 503", 503))
            return 1, "overgear: the site does not answer\n"
        self.up, self.hands.plays["arch"] = False, arch
        with mock.patch.object(hf, "search", lambda *args, **more: self.site.search(*args, **more)):
            doc = self.upgraded()
            self.assertEqual((doc["state"], doc["waits_for"], doc["arch"]), ("waits", "Aspetto che il sito dei modelli risponda.", "a1"))
            del self.site.search
            self.up = True
            self.assertEqual(self.said_of(self.again(doc), "reference"), WRITTEN)

    def test_files_for_another_program_of_a_model_without_weights_are_left_to_the_step_bump(self):
        """Nothing can be made of it, and nobody asks for the configuration that it has not."""
        self.share({"Q4_K_M": 17}, repo=FREE, arch="flint-fork")
        doc = self.upgraded(until="reference")
        self.assertEqual((doc["original"], doc["arch"], self.steps(), doc["reference"]["repo"]), (REPO, None, [], FREE))

    def test_the_steps_that_hold_the_card_begin_with_its_limits_in_force(self):
        """The steps before them can have taken hours, and a restart has other limits."""
        self.site.weights()
        asked = []
        with mock.patch.object(upgrade, "_need_the_limits", lambda: asked.append(self.steps()[-1:])):
            self.upgraded(until="reference")
        self.assertEqual([each for each in asked if each], [["weights"], ["file"]])

    # ---- his yes to the makers' programs

    def test_the_question_has_three_answers_and_is_asked_once(self):
        self.site.weights()
        self.site.weights("flint-lab/Flint-8B")
        self.tools.own_program = True
        doc = self.upgraded()
        self.assertEqual(self.ask(doc, "maker-code", YES, NO)["says"], "Per controllare «Flint-40B» devo eseguire il programma Python di chi l'ha fatto, chiuso in una scatola senza rete e senza i tuoi file. Posso?")
        self.assertEqual((self.steps(), self.tools.calls, archs.consent()), (["look", "maker"], ["read_source", "look"], None))  # nothing of his ran
        doc = self.go(self.answer(doc, 1))
        self.assertEqual((self.said_of(doc, "reference"), doc["questions"], "prepare program 5.26.0" in self.tools.calls), (WRITTEN, 1, True))
        self.assertEqual(archs.consent(), {"answer": "always", "upgrade": "u1", "ask": "u1-q1", "at": doc["answered"][0]["at"]})
        self.assertFalse([argv for argv in self.hands.ran if "--official-only" in argv])
        self.tools.calls.clear()
        doc = self.upgraded("Flint 8B")
        self.assertEqual((self.said_of(doc, "reference"), doc["questions"], "prepare program 5.26.0" in self.tools.calls), (WRITTEN, 0, True))

    def test_a_yes_that_was_taken_back_is_asked_for_again(self):
        self.site.weights()
        self.tools.own_program = True
        self.tools.breaks["prepare program 5.26.0"] = Killed()
        with self.assertRaises(Killed):
            self.go(self.answer(self.upgraded(), 1))
        del self.tools.breaks["prepare program 5.26.0"]
        os.unlink(os.path.join(archs.archs_root(), archs.CONSENT_FILE))
        self.assertEqual(self.again({"id": "u1"})["ask"]["what"], "maker-code")

    def test_no_waits_for_the_official_engine(self):
        self.site.weights()
        self.site.weights("flint-lab/Flint-8B")
        self.tools.own_program, self.tools.releases = True, {"5.26.0": {}}
        self.tools.breaks["install 4.57.1"] = Refused("no such release yet")
        doc = self.upgraded()
        self.hands.ran.clear()
        doc = self.go(self.answer(doc, 2))
        self.assertEqual((doc["state"], doc["waits_for"]), ("waits", "Non ho un programma con cui controllare i numeri di «Flint-40B»: aspetto il motore ufficiale e riprovo ogni giorno."))
        self.assertEqual({argv[3] for argv in self.hands.ran if argv[0] == "arch"}, {"--official-only"})
        self.assertEqual((archs.consent(), [call for call in self.tools.calls if call.startswith("prepare program")]), (None, []))
        self.release("b13500", classes=("FlintForCausalLM",))
        self.assertEqual((self.again(doc)["waits_for"], self.steps()), (FILES_WILL_COME, []))
        self.site.repos["flint-lab/Flint-8B"]["files"]["config.json"] = write_config = os.path.join(self.work, "config.json")
        fsio.write_json(write_config, {"architectures": ["Flint2ForCausalLM"]})
        self.assertEqual(self.upgraded("Flint 8B")["ask"]["what"], "maker-code")  # his no was for that model

    # ---- the disk

    def no_room_for_the_file(self, needed: int):
        """The tool that counts the room, which finds too little once the weights are here."""
        counted = []

        def need(source, quant):
            counted.append(quant)
            if len(counted) == 2:
                raise archfile.Room(needed, needed, self.models)
            return {"weights": 32, "whole": 32, "whole_type": "bf16", "file": 9, "peak": 73}
        return mock.patch.object(self.tools, "need", need)

    def test_too_little_room_is_the_question_about_the_disk(self):
        self.site.weights()
        old = self.brought("done", "Old-7B-Q4_K_M", 40)
        self.leave(130)
        with self.no_room_for_the_file(97 * GB):
            doc = self.upgraded()
            ask = doc["ask"]
            self.assertEqual((doc["state"], ask["what"], ask["says"], ask["names"]["needed"], ask["answers"][1:]), ("asks", "disk", "Mancano 31,5 GB per scaricare il modello.", 97 * GB, [MADE_ROOM, LAST]))
            self.assertEqual((ask["names"]["files"], self.steps()[-1]), ([old], "file"))
            doc = self.go(self.answer(doc, 1))
        self.assertEqual((os.path.exists(old), self.said_of(doc, "reference")), (False, WRITTEN))

    def test_room_that_nobody_can_make_is_waited_for(self):
        self.site.weights()
        self.leave(130)
        with self.no_room_for_the_file(97 * GB):
            doc = self.upgraded()
            self.assertEqual((doc["state"], doc["waits_for"]), ("waits", "Aspetto che si liberino 31,5 GB sul disco."))
            self.assertEqual(self.said_of(self.again(doc), "reference"), WRITTEN)

    def test_what_was_downloaded_is_offered_when_he_leaves_it(self):
        self.site.weights()
        self.hands.plays["arch"] = lambda argv: (1, self.power_off()) if "--until=card" in argv else self.hands.real(argv)
        doc = self.upgraded()
        self.assertEqual(doc["ask"]["what"], "power")
        doc = self.answer(doc, 2).read()
        files = [os.path.join(self.models, NAME, name) for name in (*self.tools.site, NAME + "-Q4_K_M.gguf", NAME + "-Q4_K_M.gguf.whole")]
        self.assertEqual((doc["state"], doc["ask"]["what"], sorted(doc["ask"]["names"]["files"])), ("stopped", "discard", sorted(files)))
        self.answer(doc, 1)
        self.assertEqual(os.listdir(os.path.join(self.models, NAME)) if os.path.isdir(os.path.join(self.models, NAME)) else [], [])

    def test_what_a_run_brought_before_the_machine_went_off_is_in_the_record_of_the_next(self):
        self.site.weights()
        made, records = self.made("Flint 40B"), []

        def cut(argv):
            if "--until=weights" in argv:
                records.append(made.read())
                self.hands.real(argv)
                raise Killed
            return self.hands.real(argv)

        def first(argv):
            records.append(made.read())
            raise Killed
        for play in (cut, first):
            self.hands.plays["arch"] = play
            with self.assertRaises(Killed):
                self.go(made)
            records.append(made.read())
            made.write(records[0])  # of a machine that went off: nobody wrote what the command had brought
        before, paused, begun, _ = records
        self.assertEqual([[record["quant"] for record in doc["brought"]] for doc in (before, paused, begun)], [[], ["BF16"], ["BF16"]])

    # ---- what it waits for, and what goes wrong

    def test_the_wait_is_tried_again_each_day_and_published_files_come_first(self):
        self.site.weights()
        self.tools.says["verdict"] = WRONG
        doc = self.upgraded()
        says = "Il motore scritto qui per «Flint-40B» non è ancora giusto: i numeri si separano allo strato 3. Non lo installo; riprendo da lì."
        self.assertEqual((doc["state"], doc["waits_for"], self.steps(), [rule["gap"] for rule in doc["rules"]]), ("waits", says, ["look", "maker", "table"], [None]))
        doc = self.again(doc)
        self.assertEqual((doc["waits_for"], self.steps(), self.tools.calls, [notice["says"] for notice in doc["notices"]]), (says, ["look", "maker", "table"], [], ["«Flint 40B»: " + says]))  # nothing is tried twice, and it is news once
        self.share({"Q4_K_M": 17}, repo=FREE)
        doc = self.again(doc)
        self.assertEqual((self.steps(), doc["arch"], doc["reference"]["path"], doc["slug"]), ([], None, self.local(FREE, "Flint-40B-heretic-Q4_K_M.gguf"), "flint-40b-heretic-q4-k-m"))

    def test_a_job_whose_numbers_are_right_goes_on_until_somebody_publishes_a_file(self):
        self.site.weights()
        self.tools.says["cut"] = WRONG
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.steps()[-1]), ("waits", "cut"))
        self.release("b13500", "flint", classes=("FlintForCausalLM",))
        doc = self.again(doc)
        self.assertEqual((doc["arch"], self.steps()[-1]), ("a1", "cut"))  # the release reads the model, and there is no file for it
        self.share({"Q4_K_M": 17}, repo=FREE, arch="flint")
        doc = self.go(upgrade.Upgrade.open(doc["id"]), until="reference")
        self.assertEqual((doc["arch"], doc["reference"]["repo"]), (None, FREE))
        self.assertEqual(sorted(name for record in doc["brought"] for file in record["files"] for name in [os.path.basename(file["path"])])[-1], "tokenizer.json")  # the weights of the job are offered at the end

    def test_a_job_that_another_upgrade_began_goes_on(self):
        self.site.weights()
        self.tools.says["cut"] = WRONG
        self.upgraded()
        self.release("b13500", classes=("FlintForCausalLM",))
        del self.tools.says["cut"]
        self.tools.sealed = "judge-2"  # what it waits for
        self.hands.ran.clear()
        doc = self.upgraded(until="reference")
        self.assertEqual((doc["id"], doc["arch"], self.said_of(doc, "reference"), len(archs.every())), ("u2", "a1", WRITTEN, 1))  # its numbers are right: no file of others is waited for

    def test_an_error_of_the_job_is_tried_once_more_and_then_asked(self):
        self.site.weights()
        self.tools.breaks["prepare class 5.26.0"] = RuntimeError("the judge is broken")
        doc = self.upgraded()
        self.assertEqual((self.steps(), self.ask(doc, "failed", "Riprova")["names"]["step"]), (["look", "maker"] * 2, "reference"))
        self.assertIn("the judge is broken", slurp(os.path.join(upgrade.upgrades_root(), "u1", "DIARIO.md")))

    def test_a_job_that_somebody_else_makes_is_waited_for(self):
        self.site.weights()
        made, slept = self.made("Flint 40B"), []

        def arch(argv):
            if len(self.steps()) > 1:
                return self.hands.real(argv)
            with archs.Arch.open("a1").only_one():
                return self.hands.real(argv)
        self.hands.plays["arch"] = arch
        with mock.patch.object(upgrade, "time", types.SimpleNamespace(sleep=slept.append, time=upgrade.time.time)):
            doc = self.go(made)
        self.assertEqual((slept, self.said_of(doc, "reference")), ([upgrade.BUSY_S], WRITTEN))


class OfficialTest(PhasesBase, UpgradeArchBase):
    """The official engine of a model that runs on a written one: what a release has to know, what the judge has to say, and what takes whose place."""

    def setUp(self):
        super().setUp()
        self.verdicts, self.judged = [], []  # what the judge says, the next one first, and where it left it
        self.loaded = None
        for name, value in (("environment", lambda release=None: "env " + str(release)), ("engine", lambda family, note=print: "engine " + family), ("verdict", self.verdict)):
            patch = mock.patch.object(archjudge, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.object(launcher, "ready_model", lambda *_: self.loaded)
        patch.start()
        self.addCleanup(patch.stop)

    def verdict(self, env, engine, maker, table, out):
        self.judged.append((env, engine, os.path.relpath(maker, archs.archs_root()), table, os.path.relpath(out, archs.archs_root())))
        said = self.verdicts.pop(0) if self.verdicts else {"passed": True, "message": ""}
        if isinstance(said, Exception):
            raise said
        return said

    def written(self) -> tuple:
        """A model that runs on a written engine: (its job, its entry in the launcher's list)."""
        self.site.weights()
        doc = self.upgraded("Flint 40B")
        while doc["state"] == "asks":  # the maker's own version refuses: it is good for him
            doc = self.go(self.answer(doc, 1))
        self.assertEqual(doc["state"], "done")
        (entry,) = self.listed()
        self.assertEqual(entry["path"], self.file())
        return archs.Arch.open("a1"), entry

    def listed(self) -> list:
        return [entry for entry in Registry(self.launcher_config["data_dir"]).list() if "Flint" in entry["path"]]

    def official(self, job, entry: dict) -> dict:
        """The upgrade that a night makes, once somebody published files that an engine reads."""
        self.share({"Q4_K_M": 17, "Q5_K_M": 18}, repo=FREE)
        self.tools.calls.clear(), self.hands.ran.clear()
        return self.go(upgrade.make(upgradearch.asks(job, entry["id"], self.launcher_config)))

    def test_an_official_engine_with_the_right_numbers_takes_the_place(self):
        job, entry = self.written()
        doc = self.official(job, entry)
        self.assertEqual((doc["state"], doc["asked"]["words"], doc["asked"]["quant"], doc["asked"]["context"], doc["arch"], self.steps()), ("done", REPO, "Q4_K_M", job.read()["context"], None, []))
        self.assertEqual(self.judged, [("env " + job.read()["library"], "engine llama-next", "a1/work/maker", None, "a1/work/official")])
        self.assertEqual((doc["official"]["passed"], doc["official"]["pin"]), (True, trees.pin("llama-next")))
        self.assertEqual([each["path"] for each in self.listed()], [self.local(FREE, "Flint-40B-heretic-Q4_K_M.gguf")])
        self.assertTrue(os.path.exists(self.file()))  # it goes only by his press
        self.assertIn(self.file(), doc["ask"]["names"]["files"])
        self.assertIsNone(upgradearch.official(job))

    def test_the_written_one_stays_while_he_uses_it(self):
        job, entry = self.written()
        self.loaded = entry["id"]
        self.assertEqual((self.official(job, entry)["state"], len(self.listed())), ("done", 2))

    def test_an_official_engine_with_wrong_numbers_does_not(self):
        job, entry = self.written()
        self.verdicts = [{"passed": False, "message": "layer 1"}]
        self.release("b13500", classes=("FlintForCausalLM",))
        doc = self.official(job, entry)
        self.assertEqual((doc["state"], doc["notices"][-1]["says"], doc["campaigns"]), ("failed", "Il motore ufficiale di «Flint-40B» dà numeri diversi dal programma di chi l'ha fatto: tengo il mio.", []))
        self.assertEqual(([each["path"] for each in self.listed()], os.path.exists(self.file()), self.site.downloads[len(WEIGHTS):]), ([entry["path"]], True, []))
        # the same engine would say the same; one that has moved is judged anew
        self.assertIsNone(upgradearch.official(job))
        fsio.write_text(os.path.join(trees.SCRIPTS, "build-llama-next.sh"), "PIN=%s\nUPSTREAM=%s\n" % (git(self.upstream, "rev-parse", "HEAD").strip(), self.upstream))
        self.assertIsNotNone(upgradearch.official(job))

    def test_numbers_that_nobody_can_judge_are_no_right_ones(self):
        """The maker's side is made again once, because the judge may have changed since the job."""
        job, entry = self.written()
        self.verdicts = [archjudge.ArchJudgeError("the judge changed")] * 2
        doc = self.official(job, entry)
        self.assertEqual((doc["state"], doc["official"]["passed"], doc["notices"][-1]["says"]), ("failed", None, "Non riesco a controllare i numeri del motore ufficiale di «Flint-40B»: tengo il mio."))
        self.assertEqual((self.steps(), [each["path"] for each in self.listed()]), (["maker"], [entry["path"]]))
        self.assertEqual(self.official(job, entry)["state"], "done")  # and after a judge that works again it passes

    def test_a_model_that_no_release_names_makes_no_upgrade(self):
        job, _ = self.written()
        self.assertIsNone(upgradearch.official(job))
        self.release("b13500", classes=("FlintForCausalLM",))
        self.assertIsNone(upgradearch.official(job))  # the releases are fetched once a day
        with mock.patch.object(upgradearch, "FRESH_S", 0):
            self.assertEqual(upgradearch.official(job), git(self.upstream, "rev-parse", "HEAD").strip())

    def test_files_that_nobody_published_are_waited_for_and_one_that_he_left_is_not_made_again(self):
        job, entry = self.written()
        self.release("b13500", classes=("FlintForCausalLM",))
        with mock.patch.object(upgradearch, "FRESH_S", 0):
            self.assertIsNotNone(upgradearch.official(job))
            doc = self.go(upgrade.make(upgradearch.asks(job, entry["id"], self.launcher_config)))
            self.assertEqual((doc["state"], doc["waits_for"], self.steps()[len(archs.STEPS):]), ("waits", FILES_WILL_COME, []))
            self.assertIsNone(upgradearch.official(job))
            self.answer(doc, len(doc["ask"]["answers"]))
            self.assertIsNone(upgradearch.official(job))

    def test_it_is_asked_what_he_said_of_the_written_one(self):
        job, entry = self.written()
        made = upgrade.Upgrade.open("u1")
        made.write({**made.read(), "asked": {**made.read()["asked"], "abliterated": False}})
        self.launcher_config["claude_code"] = {"model": entry["id"]}
        self.assertEqual(upgradearch.asks(job, entry["id"], self.launcher_config),
                         {"words": REPO, "quant": "Q4_K_M", "context": job.read()["context"], "abliterated": False, "brain": True, "official": "a1"})


if __name__ == "__main__":
    unittest.main()

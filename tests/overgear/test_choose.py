"""Tests of `choose`: what the driver of a campaign decides by hand, as functions: the model and its original, the context, the files, the drafter, the file of a duel, the baseline's winner, what the screen sends to
`confirm` and what a verdict keeps.

`fixtures/choose/` holds the records of the campaigns whose choices a driver made by hand, with the machine's paths put under `/models`: Muse's find and the three finds of its original joined in one, Nano's
find, Muse's duel, the baselines of both, Nano's screen with its series. What is not the record's in them is what today's commands write and the older ones did not: `originals` and `listed` of the finds
(`listed` is made of the ids of every find of that model, the most downloaded first, because what the search returned was not kept), the grouping of Nano's find by today's rule of a name with two quantization
words, and `series` of its SCREEN.json. What `find` writes since it knows which model each repository is, `models` and `beyond`, is made by `fixture`.

`fixtures/model-names.json` is what Hugging Face answered on 2026-12-22 to 26 names that the user can type: `listings`, for each name the search (`[id, downloads, the tags that say what it was made from, and one
that says that it is abliterated when its id does not]`), and `repositories`, the tags of each one that had to be asked for beside them, null for one that the site does not show and for
`deepseek-ai/DeepSeek-V4-Pro-0813`, which nobody asked the site for that day.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import tempfile
import unittest
from unittest import mock

from firemine.classify import classify
from firemine.engines.llama import LlamaAdapter
from overgear import arms, choose, find, hf, knobs, numerics, screen, stats
from tests.launcher import fixtures

GIB = 2**30
MILLION, HALF = choose.CONTEXT_MAX, choose.CONTEXT_FLOOR
ROOM = 500 * GIB
SYNTHETIC, FAKENAME, SATELLITE = ("synthetic0x/Muse-Glimmer-1.5-30B-Heretic-GGUF", "mrfakename/Muse-Glimmer-1.5-30B-abliterated-GGUF", "satellitedown/Muse-Glimmer-1.5-30B-Abliterated-GGUF")
KARLKINDA, JOAO = "KarlKinda/Muse-Glimmer-1.5-30B-Uncensored-GGUF", "joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored"
MUSE, NANO = "meta-models/Muse-Glimmer-1.5-30B", "mistralai/NemoChonk-Nano-95B-A7B-Preview"
UNSLOTH, BARTOWSKI = "unsloth/Muse-Glimmer-1.5-30B-GGUF", "bartowski/Muse-Glimmer-1.5-30B-GGUF"


def fixture(name: str) -> dict:
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "choose", name + ".json"), encoding="utf-8") as stream:
        document = json.load(stream)
    if name.startswith("find-"):  # a repository whose name has no word that the model has not is the model, any other is its own
        real, free = MUSE if "muse" in name else NANO, {repo["id"] for repo in document["repos"] if repo["abliterated"]}
        own = {each: real if set(choose.words(each)) <= set(choose.words(real)) else each for each in document["listed"]}
        document["models"] = [{"id": each, "model": model, "line": [], "abliterated": each in free, "downloads": 0} for each, model in own.items()]
        for repo in document["repos"]:
            repo["beyond"] = choose.beyond([repo["id"], own[repo["id"]]], own[repo["id"]])
    return document


def repository(repo_id: str, files: dict, downloads: int = 0, abliterated: bool = True, beyond: int = 0) -> dict:
    """A repository of FIND.json as `find` writes it on a card of 24 GiB with 60 GiB of RAM, from `{path: size in GB}`."""
    grouped = find.group([{"path": path, "size": round(size * 1e9), "sha256": None} for path, size in files.items()])
    quants = {quant: {**entry, "fit": find.fit(entry["size"], 24 * GIB, 60 * GIB)} for quant, entry in grouped["quants"].items()}
    return {"id": repo_id, "sha": "a" * 40, "abliterated": abliterated, "beyond": beyond, "downloads": downloads, "reference": next((quant for quant in find.REFERENCE_ORDER if quant in quants), None), **grouped, "quants": quants}


def found_of(model: str, *repos: dict) -> dict:
    """The document of a find that read these repositories, all of them of one model."""
    return {"models": [{"id": repo["id"], "model": model, "line": [], "abliterated": repo["abliterated"], "downloads": repo["downloads"]} for repo in repos], "repos": list(repos)}


def versions(model: str, free: int, rest: int = 0, called: str | None = None, line=()) -> list:
    """What `find` writes in `models` of the repositories of one model: `free` without refusals and `rest` that have it as it is, each with the model's name or `called` so. `line` is what the model was made from."""
    name = called or model.split("/")[1]
    return [{"id": "p%d/%s%s-GGUF" % (number, name, "-heretic" if number < free else ""), "model": model, "line": list(line), "abliterated": number < free, "downloads": 1000 - number} for number in range(free + rest)]


def muse() -> list:
    """The repositories of Muse in its find."""
    return choose.of(fixture("find-muse"), MUSE)


def up_to(gigabytes: float, *contexts: int):
    """What fits: a file of at most so many GB, at the contexts given (at any when none is)."""
    return lambda size, context: size <= gigabytes * 1e9 and (not contexts or context in contexts)


class ChoiceCase(unittest.TestCase):
    def question(self, what: str, call, *args, **kwargs) -> str:
        """The sentence of the question that the call asks, which must be the one named `what`."""
        with self.assertRaises(choose.Unsettled) as caught:
            call(*args, **kwargs)
        self.assertEqual(caught.exception.question, what)
        self.assertIn(what, choose.QUESTIONS)
        self.assertEqual(str(caught.exception), caught.exception.figures)
        return caught.exception.figures

    def holds(self, text: str, *parts: str) -> None:
        for part in parts:
            self.assertIn(part, text)


class NameTest(ChoiceCase):
    def test_the_words_of_a_name(self):
        for name in (FAKENAME, SYNTHETIC, "muse glimmer 1.5 30b", "Muse_Glimmer-1.5-30B-heretic-Q4_K_M.gguf", "BF16/Muse-Glimmer-1.5-30B-BF16-00001-of-00002.gguf"):
            self.assertEqual(choose.words(name), ["muse", "glimmer", "1.5", "30b"], name)
        for name, words in (("Qwen/Qwen3.5-4B", ["qwen", "3.5", "4b"]), ("gemma4-E4B-it", ["gemma", "4", "e4b", "it"]), ("DeepSeek V4.1 Flash", ["deepseek", "4.1", "flash"]), ("MiniMax-M3-imatrix-GGUF", ["minimax", "m3"]),
                            ("mradermacher/Flint-v1.1-Uncensored-i1-GGUF", ["flint", "1.1"]), ("Kimi-K3-A3B-128K", ["kimi", "k3", "a3b", "128k"])):  # publishers write one name in several ways
            self.assertEqual(choose.words(name), words, name)
        self.assertEqual(choose.model_of(FAKENAME), "Muse-Glimmer-1.5-30B")  # what a search of the original takes: not the user, who published only his own
        self.assertEqual((choose.model_of("someone/Q8_0-GGUF"), choose.words("someone/Q8_0-GGUF")), ("", []))

    def test_the_repositories_of_a_name(self):
        self.assertEqual([repo["id"] for repo in muse()], [FAKENAME, KARLKINDA, JOAO, SYNTHETIC, SATELLITE])  # in the find's order; `VAL-APEX-...` are words more

    def test_the_name_of_a_model_is_never_empty(self):
        """It is what is searched for and what he reads. A model can be called by words that say how a file was made."""
        self.assertEqual((choose.name_of(NANO), choose.name_of("maker/Test-Model-7B-GGUF"), choose.name_of("maker/Heretic")), ("NemoChonk-Nano-95B-A7B-Preview", "Test-Model-7B", "Heretic"))

    def test_a_question_says_how_many_names_it_leaves_out(self):
        models = [each for letter in "ABCDEFGHIJKLM" for each in versions("a/Model-%s-9B" % letter, 1)]
        self.holds(self.question("name", choose.meant, models, "Other"), "a/Model-A-9B", "a/Model-J-9B e altri 3.")
        self.holds(self.question("name", choose.meant, models[:11], "Other"), "a/Model-J-9B e a/Model-K-9B.")


class MeaningTest(ChoiceCase):
    """What the words that the user types mean, from the `models` of a find: what the site says that each repository is."""

    def meant(self, models: list, asked: str) -> str | list:
        """The id of the model, or the ids of the question."""
        try:
            return choose.meant(models, asked)
        except choose.Unsettled as question:
            self.assertEqual(question.question, "name")
            return question.names

    def test_the_names_he_types_mean_what_a_person_would_say(self):
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "model-names.json"), encoding="utf-8") as stream:
            site = json.load(stream)

        def revision(repo: str, base_url: str = "") -> dict:
            tags = site["repositories"][repo]  # a KeyError is a repository that nothing needed to ask for
            if tags is None:
                raise hf.HfError("%s: HTTP 401 Unauthorized" % repo, 401)
            return {"repo": repo, "sha": "a" * 40, "tags": tags, "card": {}, "last_modified": None}

        for asked, wanted in (
                ("qwen3 4b", ["Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B"]),
                ("Nemotron Cascade 3", "nvidia/Nemotron-Labs-Cascade-3-30B-A3B"),
                ("Mistral 5 Nano", ["mistralai/NemoChonk-Nano-95B-A7B-Preview", "grokked-it/Mistral-5-Nano-95B-A7B-Preview-abliterated-GGUF"]),
                ("Flint 1.1", "RecursiveSI/flint-v1.1"),
                ("gemma 4 e4b", "google/gemma-4-E4B-it"),
                ("gemma 4 31b", "google/gemma-4-31B-it"),
                ("Olmo 3 7B", ["allenai/Olmo-3-7B-Instruct", "allenai/Olmo-3-7B-Think"]),
                ("ministral 3 3b", ["mistralai/Ministral-3-3B-Instruct-2512", "mistralai/Ministral-3-3B-Reasoning-2512"]),
                ("DeepSeek V4 Pro", ["Jackrong/DeepSeek-V4-Pro-Qwen3.5-9B", "Jackrong/DeepSeek-V4-Pro-Qwen3.5-4B", "deepseek-ai/DeepSeek-V4-Pro-0813"]),
                ("DeepSeek V4.1 Flash", ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "deepseek-ai/DeepSeek-V4.1-Flash-1214"]),
                ("qwen 3.5 9b", "Qwen/Qwen3.5-9B"),
                ("Muse", ["meta-models/Muse-Glimmer-1.5-30B", "meta-models/Muse-Glimmer-30B"]),
                ("Bonsai 2.5", ["Qwen/Qwen3.8-27B", "AtomicChat/Ternary-Bonsai-2.5-27B-Uncensored-GGUF"]),
                ("Aion 1.0 Instruct", "microsoft/Aion-1.0-Instruct-2.3B"),
                ("Muse Glimmer 1.5", "meta-models/Muse-Glimmer-1.5-30B"),
                ("Inkling 2 Mini", "thinkingmachines/Inkling-2-Mini"),
                ("gpt oss 20b", "openai/gpt-oss-20b"),
                ("qwen4 35b", "Qwen/Qwen4-35B-A3B"),
                ("Ling 3.2 air", "inclusionAI/Ling-3.2-air"),
                ("mistral small 4", "mistralai/Mistral-Small-4-119B-2603"),
                ("llama 4 scout", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
                ("phi 4", "microsoft/phi-4"),
                ("llama 3.3 8b", "allura-forge/Llama-3.3-8B-Instruct"),
                ("qwen 2.5 coder 7b", "Qwen/Qwen2.5-Coder-7B-Instruct"),
                ("kimi k3", "moonshotai/Kimi-K3"),
                ("minimax m3", "MiniMaxAI/MiniMax-M3")):
            listed = [{"id": each[0], "downloads": each[1], "tags": each[2:]} for each in site["listings"][asked]]
            with self.subTest(asked), mock.patch.object(hf, "revision", side_effect=revision):
                self.assertEqual(self.meant(find.Origins(listed).models(asked), asked), wanted)

    def test_a_strangers_upload_is_not_the_model(self):
        real, stranger = versions("google/gemma-4-31B-it", 2, 9), versions("someone/Gemma-4-31B-Heretic", 2)
        self.assertEqual(self.meant([*stranger, *real], "gemma 4 31b"), "google/gemma-4-31B-it")  # an end of the line that has no refusals is no original, whatever its name
        second = versions("someone/Gemma-4-31B-abliterated-v2", 3)  # common enough, and by its number another version of the model: no other rule takes it out
        self.assertEqual(self.meant([*second, *real], "gemma 4 31b"), "google/gemma-4-31B-it")
        quiet = versions("someone/Gemma-4-31B-2512", 3)
        self.assertEqual(self.meant([{**quiet[0], "id": "someone/Gemma-4-31B-2512"}, *quiet[1:], *real], "gemma 4 31b"), "google/gemma-4-31B-it")  # so too when only its tags say that it has none
        self.assertEqual(self.meant([*stranger, *second], "gemma 4 31b v2"), "someone/Gemma-4-31B-abliterated-v2")  # and with no other it is what there is
        alone, tuned = versions("someone/Gemma-4-31B", 1), versions("someone/Gemma-4-31B-Voice", 2)
        self.assertEqual(self.meant([*alone, *real, *tuned], "gemma 4 31b"), "google/gemma-4-31B-it")  # nor is what one repository is beside eleven of another, though its name is his words and no more
        copies = versions("someone/gemma-4-31B-it", 3)
        self.assertEqual(self.meant([*copies, *versions("google/gemma-4-31B-it-heretic", 5), *versions("google/gemma-4-31B-it", 4)], "gemma 4 31b"), "google/gemma-4-31B-it")  # one name is one model: of whom most are

    def test_a_version_is_not_made_from_the_one_before(self):
        old, new, coder = versions("m/Muse-30B", 3), versions("m/Muse-1.5-30B", 5, 2), versions("m/Muse-Coder-30B", 5)
        self.assertEqual(self.meant([*old, *new], "muse"), ["m/Muse-1.5-30B", "m/Muse-30B"])  # a number more is another version: the most common first
        often = [{**each, "downloads": 10**6} for each in old]
        self.assertEqual(self.meant([*often, *new], "muse"), ["m/Muse-1.5-30B", "m/Muse-30B"])  # and not the most downloaded, which an older one is
        self.assertEqual(self.meant([*new[:3], *often], "muse"), ["m/Muse-30B", "m/Muse-1.5-30B"])  # but of two that are as common
        self.assertEqual(self.meant([*old, *new], "muse 1.5"), "m/Muse-1.5-30B")
        self.assertEqual(self.meant([*versions("d/Flash-1017", 2), *versions("d/Flash-1214", 3), *versions("d/Flash-1214-Coder", 3)], "flash"), ["d/Flash-1214", "d/Flash-1017"])  # a date too
        self.assertEqual(self.meant([*old, *coder], "muse 30b"), "m/Muse-30B")  # and a word more is something made from it
        self.assertEqual(self.meant([*new, *coder], "muse 30b"), ["m/Muse-1.5-30B", "m/Muse-Coder-30B"])  # neither has the words of the other
        many = [each for number in range(7) for each in versions("m/Muse-%d-30B" % number, 1 + number)]
        self.assertEqual(self.meant(many, "muse"), ["m/Muse-%d-30B" % number for number in (6, 5, 4, 3, 2)])  # five at most

    def test_the_model_that_talks_goes_before_the_raw_one(self):
        raw, talks = versions("m/Scout-17B", 5, 2), versions("m/Scout-17B-Instruct", 3)
        self.assertEqual(self.meant([*raw, *talks], "scout"), "m/Scout-17B-Instruct")
        self.assertEqual(self.meant([*raw, *versions("m/Scout-17B-Instruct-2507", 3)], "scout"), ["m/Scout-17B", "m/Scout-17B-Instruct-2507"])  # with a date it is another version
        self.assertEqual(self.meant([*versions("m/Scout-17B-Base", 5), *versions("m/Scout-17B-Think", 2)], "scout"), "m/Scout-17B-Think")
        self.assertEqual(self.meant(versions("m/Scout-17B-Base", 5), "scout"), "m/Scout-17B-Base")  # when there is another
        self.assertEqual(self.meant([*versions("m/Scout-17B-Base", 5), *versions("m/Scout-17B-Think", 2, called="Scout-17B-Base-Think")], "scout base"), "m/Scout-17B-Base")  # and when he does not say it himself

    def test_the_real_one_is_named_beside_what_was_made_with_its_name(self):
        nine, four, real = versions("j/Seek-4-Pro-Qwen-9B", 6), versions("j/Seek-4-Pro-Qwen-4B", 3), versions("seek/Seek-4-Pro-0813", 0, 2)
        self.assertEqual(self.meant([*nine, *four, *real], "seek 4 pro"), ["j/Seek-4-Pro-Qwen-9B", "j/Seek-4-Pro-Qwen-4B", "seek/Seek-4-Pro-0813"])  # nobody took its refusals out: it is the last
        self.assertIn("Di seek/Seek-4-Pro-0813 non c'è nessuna versione senza rifiuti.", self.question("name", choose.meant, [*nine, *real], "seek 4 pro"))
        self.assertEqual(self.meant([*nine, *versions("seek/Seek-4-Pro-Max-Large-0813", 0, 1)], "seek 4 pro"), "j/Seek-4-Pro-Qwen-9B")  # neither common nor nearer to his words
        self.assertEqual(self.meant([*nine, *versions("seek/Seek-4-Pro-Max-Large-0813", 0, 2)], "seek 4 pro"), ["j/Seek-4-Pro-Qwen-9B", "seek/Seek-4-Pro-Max-Large-0813"])  # common
        self.assertEqual(self.meant([*nine, *versions("z/Seek-4-Pro-Qwen-9B-Coder", 0, 9)], "seek 4 pro"), "j/Seek-4-Pro-Qwen-9B")  # what has all its words was made from it
        self.assertEqual(self.meant([*versions("m/Muse-Chat-9B", 6, line=["m/Muse-9B"]), *versions("m/Muse-9B", 0, 6)], "muse"), "m/Muse-Chat-9B")  # and this one it was made from
        self.assertEqual(self.meant([*versions("j/Muse-Qwen-4B", 7), *versions("m/Muse-Chat-9B", 6, line=["m/Muse-9B"]), *versions("m/Muse-9B", 0, 6)], "muse"), ["j/Muse-Qwen-4B", "m/Muse-Chat-9B"])  # or another of the winners
        self.assertEqual(self.meant([*nine, *versions("j/Seek-4-Pro-Lite", 3), *versions("seek/Seek-4-Pro-0813", 0, 1)], "seek 4 pro"), ["j/Seek-4-Pro-Qwen-9B", "j/Seek-4-Pro-Lite"])  # nearer than one of them is not nearer
        raw, talks = versions("m/Seek-4-Pro-9B", 20), versions("m/Seek-4-Pro-9B-Instruct", 5)
        self.assertEqual(self.meant([*raw, *talks, *versions("seek/Seek-4-Pro-Max-0813", 0, 2)], "seek 4 pro"), ["m/Seek-4-Pro-9B-Instruct", "seek/Seek-4-Pro-Max-0813"])  # as common as a winner is, not as one that went
        self.assertEqual(self.meant([*nine, *real, *versions("z/Seek-4-Pro-0813-Coder", 0, 2)], "seek 4 pro"), ["j/Seek-4-Pro-Qwen-9B", "seek/Seek-4-Pro-0813"])  # what was made from the real one is not the real one
        self.assertEqual(self.meant([*real, *versions("z/Seek-4-Pro-Coder", 0, 2)], "seek 4 pro"), ["seek/Seek-4-Pro-0813", "z/Seek-4-Pro-Coder"])  # with no version without refusals of any, these are all there is

    def test_a_nickname_is_asked_about(self):
        """The site calls so what is another model by its own name: he can mean the one or the other."""
        called = [*versions("m/Chonk-95B", 2, 2, called="Mistral-5-Nano-95B"), *versions("m/Chonk-95B", 1, called="Mistral-5-Nano-mini"), *versions("m/Chonk-95B", 4)]
        self.assertEqual(self.meant(called, "mistral 5 nano"), ["m/Chonk-95B", "p0/Mistral-5-Nano-95B-heretic-GGUF"])  # of the name that most have, one without refusals
        self.holds(self.question("name", choose.meant, called, "mistral 5 nano"), "Nessun modello si chiama «mistral 5 nano»", "m/Chonk-95B", "p0/Mistral-5-Nano-95B-heretic-GGUF")
        self.assertEqual(self.meant(versions("m/Chonk-95B", 0, 2, called="Mistral-5-Nano-95B"), "mistral 5 nano"), ["m/Chonk-95B", "p0/Mistral-5-Nano-95B-GGUF"])
        self.assertEqual(self.meant(called, "chonk"), "m/Chonk-95B")
        self.assertEqual(self.meant(called[:5], "chonk"), "m/Chonk-95B")  # by its own name, though every repository is called otherwise
        self.assertEqual(self.meant([*called, *versions("m/Mistral-5-Nano-Concise", 1)], "mistral 5 nano"), ["m/Chonk-95B", "m/Mistral-5-Nano-Concise"])  # more than one is a question already

    def test_an_id_is_that_model(self):
        models = [*versions("Qwen/Qwen3-4B", 2, 2), *versions("Qwen/Qwen3-4B-Instruct-2507", 2, 2)]
        self.assertEqual(self.meant(models, "qwen3 4b"), ["Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Instruct-2507"])
        for asked in ("Qwen/Qwen3-4B", "qwen/qwen3-4b", "p3/Qwen3-4B-GGUF", "p0/Qwen3-4B-heretic-GGUF"):  # each answer of the question, and each repository of the model
            self.assertEqual(self.meant(models, asked), "Qwen/Qwen3-4B", asked)
        self.assertEqual(self.meant(models, "someone/Other-9B"), "someone/Other-9B")  # the search did not find it: it is still what he named

    def test_a_name_that_nobody_has_is_a_question_with_no_answers(self):
        models = [*versions("m/Muse-9B", 1), *versions("m/Muse-30B", 2)]
        self.assertEqual(self.question("name", choose.meant, models, "Other 9B"), "Nessun repository ha nel nome tutte le parole di «Other 9B». Trovati: m/Muse-9B e m/Muse-30B.")
        for found, asked in ((models, "Other 9B"), (models, "GGUF"), ([], "Muse")):
            self.assertEqual(self.meant(found, asked), [], asked)

    def test_the_repositories_that_are_the_model(self):
        """A publisher's copy of an original is that original, and what was made of it is not."""
        models = [*versions("Qwen/Qwen3-4B", 1, 1), {"id": "unsloth/Qwen3-4B-GGUF", "model": "unsloth/Qwen3-4B", "line": [], "abliterated": False, "downloads": 1}, *versions("m/Qwen3-4B-Coder", 1)]
        read = [{"id": each["id"]} for each in models[::-1]]
        self.assertEqual([repo["id"] for repo in choose.of({"models": models, "repos": read}, "Qwen/Qwen3-4B")], ["unsloth/Qwen3-4B-GGUF", "p1/Qwen3-4B-GGUF", "p0/Qwen3-4B-heretic-GGUF"])  # in the order of the find
        self.assertEqual(choose.of({"models": models, "repos": read[:1]}, "Qwen/Qwen3-4B"), [])  # none of them was read

    def test_the_name_of_a_file_is_one_model(self):
        """Nobody is asked: the name is all there. Of the models that have its words, the one that has the fewest more, whatever is more common."""
        models = [*versions("Qwen/Qwen3-4B-Instruct-2507", 9, 9), *versions("Qwen/Qwen3-4B", 1, 1), *versions("Qwen/Qwen3-4B", 1, called="mlabonne_Qwen3-4B"), *versions("s/Qwen3-4B-Heretic", 1)]
        for name, wanted in (("Qwen3-4B", "Qwen/Qwen3-4B"), ("mlabonne_Qwen3-4B", "Qwen/Qwen3-4B"), ("Qwen3-4B-Instruct", "Qwen/Qwen3-4B-Instruct-2507"), ("Qwen3-9B", None), ("", None)):
            self.assertEqual(choose.nearest(models, name), wanted, name)
        self.assertEqual(choose.nearest(models[-1:], "Qwen3-4B"), "s/Qwen3-4B-Heretic")  # with no original among them

    def test_how_much_a_name_says_beyond_its_model(self):
        """Which model a repository is, the site says; that it was trained since then, sometimes only its name. A plain file of the model says nothing more, whoever made it and in whatever way."""
        model = "allura-forge/Llama-3.3-8B-Instruct"
        for repo, line, more in (("bartowski/allura-forge_Llama-3.3-8B-Instruct-GGUF", [], 0), ("shb777/Llama-3.3-8B-Instruct-128K-GGUF", [], 1), ("a/Llama-3.3-8B-Instruct-abliterated-v2-i1-GGUF", [], 0),
                                 ("mradermacher/Llama3.3-8B-Instruct-Thinking-Claude-4.5-Opus-High-Reasoning-GGUF", [], 5), ("unsloth/Llama-3.3-8B-Instruct-UD-MTP-GGUF", [], 0),
                                 ("mradermacher/Huihui-Llama-3.3-8B-Instruct-abliterated-GGUF", ["huihui-ai/Huihui-Llama-3.3-8B-Instruct-abliterated"], 0), ("mradermacher/Huihui-Llama-3.3-8B-Instruct-abliterated-GGUF", [], 1)):
            self.assertEqual(choose.beyond([repo, *line, model], model), more, (repo, line))


class ReferenceTest(ChoiceCase):
    def test_the_originals_repository(self):
        found = fixture("find-muse-originals")
        for repos in (found["repos"][::-1], found["repos"]):  # by the downloads, whatever the order of the find
            tried, says = choose.reference({**found, "repos": repos}, MUSE, set())
            self.assertEqual([(repo["id"], quant) for repo, quant in tried], [(UNSLOTH, "Q8_0"), (BARTOWSKI, "Q8_0")])  # meta-models has the most downloads and no reference file
        self.holds(says, "Q8_0", UNSLOTH, "29,6 GB", "134.024")
        on_disk = {BARTOWSKI + "/Muse-Glimmer-1.5-30B-Q8_0.gguf"}
        self.assertEqual([(repo["id"], quant) for repo, quant in choose.reference(found, MUSE, on_disk)[0]], [(BARTOWSKI, "Q8_0"), (UNSLOTH, "Q8_0")])
        tried, says = choose.reference(fixture("find-nano"), NANO, set())
        self.assertEqual([(repo["id"], quant, repo["quants"][quant]["size"]) for repo, quant in tried],  # the one Q8_0 is 101.3 GB: the largest file that the machine holds
                         [("ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF", "MXFP4", 59897383776), ("mrfakename/NemoChonk-Nano-95B-A7B-Preview-GGUF", "Q4_K_M", 59155273408)])
        self.holds(says, "MXFP4", "59,9 GB")

    def test_the_plainest_file_is_the_original(self):
        """The site calls a copy what somebody trained and said nothing of. Scored against it, every file of the model itself would be the one that is far off."""
        for quant in ("Q8_0", "Q2_K"):  # a file of the kind that a duel wants, and one that is only the largest that the machine holds
            trained = repository("z/Model-9B-Opus-GGUF", {"Model-9B-Opus-%s.gguf" % quant: 9.9}, 9000, abliterated=False, beyond=1)
            plain = repository("a/Model-9B-GGUF", {"Model-9B-%s.gguf" % quant: 9.6}, 5, abliterated=False)
            self.assertEqual([repo["id"] for repo, _ in choose.reference(found_of("m/Model-9B", trained, plain), "m/Model-9B", {"z/Model-9B-Opus-GGUF/Model-9B-Opus-%s.gguf" % quant})[0]], [plain["id"], trained["id"]])

    def test_the_reference_is_never_a_drafter(self):
        """The drafter's name comes first by path, so it has the plain word, and the find's own `reference` is the drafter."""
        original = repository("a/Model-9B-GGUF", {"dflash-Model-9B-Q8_0.gguf": 0.9, "model-9b-q8_0.gguf": 9.6}, abliterated=False)
        self.assertEqual(original["quants"][original["reference"]]["size"], 900_000_000)
        self.assertEqual(choose.reference(found_of("a/Model-9B", original), "a/Model-9B", set())[0], [(original, "Q8_0 (model-9b-q8_0.gguf)")])

    def test_no_original_and_no_original_that_fits_are_questions(self):
        found = fixture("find-muse")  # eight repositories, all abliterated
        self.holds(self.question("name", choose.reference, found, MUSE, set()), "Muse-Glimmer-1.5-30B")
        huge = repository("a/Model-900B-GGUF", {"Model-900B-Q8_0.gguf": 950, "Model-900B-Q2_K.gguf": 300}, abliterated=False)
        self.holds(self.question("kl", choose.reference, found_of("a/Model-900B", huge), "a/Model-900B", set()), "Q2_K", "300,0 GB")


class DiskTest(ChoiceCase):
    def test_a_file_of_the_disk_is_neither_an_original_nor_a_candidate(self):
        """A duel would read it from there for each token that it scores, and an answer for each token that it writes."""
        original = repository("a/Model-90B-GGUF", {"Model-90B-Q8_0.gguf": 95, "Model-90B-Q4_K_M.gguf": 50}, abliterated=False)
        self.assertEqual([original["quants"][quant]["fit"] for quant in ("Q8_0", "Q4_K_M")], ["disk", "card+ram"])
        self.assertEqual([quant for _, quant in choose.reference(found_of("a/Model-90B", original), "a/Model-90B", set())[0]], ["Q4_K_M"])
        free = repository("b/Model-90B-heretic-GGUF", {"m-Q8_0.gguf": 95, "m-Q4_K_M.gguf": 50})
        self.assertEqual([item["quant"] for item in choose.candidates([free], None, [HALF], up_to(1000), ROOM, dense=False)[1]], ["Q4_K_M"])
        larger = repository("b/Model-90B-heretic-GGUF", {"m-Q8_0.gguf": 95})
        self.holds(self.question("context", choose.candidates, [larger], None, [HALF], up_to(1000), ROOM, dense=False), "95,0 GB")


class ContextTest(ChoiceCase):
    def test_contexts(self):
        for trained, asked, expected in ((1048576, None, [1048576, 524288]), (2097152, None, [1048576, 524288]), (524288, None, [524288]), (262144, None, [262144]),
                                         (1048576, 131072, [131072]), (None, None, [524288])):
            with self.subTest(trained=trained, asked=asked):
                self.assertEqual(choose.contexts(trained, asked), expected)

    def test_a_descriptor_is_scaled_to_the_size_of_a_file(self):
        reference = {"arch": "x", "moe": True, "params": {"layers": 2}, "mtp_head_row_bytes": 64,
                     "bytes": {"files": 1000, "weights": 900, "experts": 600, "experts_by_layer": [200, 400], "expert_largest_by_layer": [100, 200], "host_only": 50, "mtp": 0, "token_embd": 40,
                               "weights_elements": 7000, "expert_elements": 5000},
                     "quant": {"label": "Q8_0", "formats": {"F32": 100, "Q8_0": 800}, "dense_formats": {"F32": 100, "Q8_0": 200}, "expert_down": ["Q8_0"]}}
        before = copy.deepcopy(reference)
        half = choose.scaled(reference, 500)
        self.assertEqual(half["bytes"], {"files": 500, "weights": 450, "experts": 300, "experts_by_layer": [100, 200], "expert_largest_by_layer": [50, 100], "host_only": 25, "mtp": 0, "token_embd": 20,
                                         "weights_elements": 7000, "expert_elements": 5000})  # the tensors have as many elements in either file
        self.assertEqual(half["quant"], {"label": "Q8_0", "formats": {"F32": 50, "Q8_0": 400}, "dense_formats": {"F32": 50, "Q8_0": 100}, "expert_down": ["Q8_0"]})
        self.assertEqual((half["mtp_head_row_bytes"], half["params"], half["moe"]), (32, {"layers": 2}, True))
        self.assertIsNone(choose.scaled({**reference, "mtp_head_row_bytes": None}, 500)["mtp_head_row_bytes"])
        self.assertEqual(reference, before)
        with tempfile.TemporaryDirectory() as directory:
            descriptor = classify(fixtures.nemochonk_gguf(directory))
        self.assertEqual(choose.scaled(descriptor, descriptor["bytes"]["files"]), descriptor)  # the launcher's own descriptor has these keys, and at its own size it is itself
        half = choose.scaled(descriptor, descriptor["bytes"]["files"] // 2)
        self.assertEqual({key for key in descriptor if half[key] != descriptor[key]}, {"bytes", "quant", "mtp_head_row_bytes"})

    def test_the_speed_from_the_disk(self):
        """The one model that was measured so: DeepSeek, 107.3 GiB of experts of which a token uses 6 of 384, on this card (23.98 GiB) with this RAM (59.92 GiB)."""
        def speed(experts: float, used: int = 6) -> float:
            return choose.from_disk(round(experts * GIB), used, 384, round(23.98 * GIB), round(59.92 * GIB))

        self.assertEqual(round(speed(107.3), 1), 5.0)
        self.assertEqual((speed(30), speed(67.9)), (13, 13))  # experts that all fit: nothing is read from the disk
        self.assertEqual(round(speed(107.3) / speed(107.3, used=12), 3), 2)  # twice the experts a token, twice the time


class DrafterTest(ChoiceCase):
    def test_a_path_says_whether_it_is_a_drafter(self):
        for path in ("dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "dflash/Muse-Q8_0.gguf", "Qwen4-EAGLE3-Q8_0.gguf", "m-draft-Q4_0.gguf", "Draft/m-Q4_0.gguf", "dspark-DeepSeek-V4.1-Flash-Q8_0.gguf"):
            self.assertTrue(choose.is_drafter(path), path)
        for path in ("Muse-Glimmer-1.5-30B-Q4_0.gguf", "NeuralBeagle14-7B-Q4_K_M.gguf"):
            self.assertFalse(choose.is_drafter(path), path)

    def test_the_bits_of_a_quantization(self):
        for quant, bits in (("Q4_K_M", 4), ("MXFP4", 4), ("UD-IQ1_S", 1), ("BF16", 16), ("Q8_0", 8), ("IQ4_NL", 4), ("Q4_0 (Model-30B-Q4_0_4_4.gguf)", 4)):
            self.assertEqual(choose.bits(quant), bits, quant)

    def test_the_drafter_of_muse(self):
        found, small = fixture("find-muse-originals"), repository("z/Muse-Glimmer-1.5-4B-GGUF", {"Muse-Glimmer-1.5-4B-Q8_0.gguf": 4, "dflash-Muse-Glimmer-1.5-4B-Q4_0.gguf": 0.3}, abliterated=False)
        found = {"models": [*found["models"], *found_of("meta-models/Muse-Glimmer-1.5-4B", small)["models"]], "repos": [*found["repos"], small]}
        files = choose.files([*muse(), *choose.of(found, MUSE)])  # not those of a smaller model of the family, whose drafter would be the smallest
        files.append({"repo": BARTOWSKI, "abliterated": False, "quant": "Q2_K", "path": "dflash-Muse-Glimmer-1.5-30B-Q2_K.gguf", "size": 930_000_000})
        found, says = choose.drafter(files)
        self.assertEqual((found["repo"], found["quant"], found["size"]), (BARTOWSKI, "Q4_0 (dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf)", 1587678304))
        self.holds(says, BARTOWSKI, "1,6 GB")
        theirs, _ = choose.drafter([item for item in files if item["abliterated"]])
        self.assertEqual((theirs["repo"], theirs["size"]), (SATELLITE, 1573620736))  # smaller, and only when no original has one

    def test_a_drafter_that_the_launcher_does_not_find_or_fetch_cannot_take_is_none(self):
        def item(path: str, quant: str | None = "Q4_0") -> dict:
            return {"repo": "a/M-9B-GGUF", "abliterated": False, "quant": quant, "path": path, "size": 1_000_000_000}

        self.assertIsNone(choose.drafter([item("dflash/dflash-M-9B-Q4_0.gguf"), item("dflash-M-9B-Q8_0-00001-of-00002.gguf", "Q8_0"), item("M-9B-eagle3-Q4_0.gguf"), item("dflash-M-9B.gguf", None),
                                          item("dflash-M-9B-IQ2_M.gguf", "IQ2_M"), item("M-9B-Q4_0.gguf")])[0])
        self.assertIsNone(choose.drafter([])[0])
        found, says = choose.drafter([item("dspark-M-9B-Q8_0.gguf", "Q8_0"), item("M-9B-eagle3-Q4_0.gguf")])
        self.assertEqual(found["path"], "dspark-M-9B-Q8_0.gguf")
        self.holds(says, "DSpark", "a/M-9B-GGUF")


class CandidatesTest(ChoiceCase):
    def test_candidates_of_muse(self):
        context, files, says = choose.candidates(muse(), None, [MILLION, HALF], up_to(18.1), ROOM, dense=True)
        self.assertEqual(context, MILLION)
        self.assertEqual([(item["repo"], item["quant"], item["size"]) for item in files], [(SYNTHETIC, "Q4_K_L", 17933433536), (SYNTHETIC, "Q4_K_M", 16935316416), (FAKENAME, "Q4_K_M", 16935316096)])
        self.holds(says, "1.048.576", "Q4_K_L", "17,9 GB", FAKENAME)

    def test_a_dense_model_takes_only_what_the_card_holds(self):
        files = choose.candidates(muse(), None, [MILLION, HALF], up_to(1000), ROOM, dense=True)[1]
        self.assertEqual([(item["repo"], item["quant"]) for item in files], [(SYNTHETIC, "Q6_K_L"), (SATELLITE, "Q6_K"), (SYNTHETIC, "Q6_K")])
        files = choose.candidates(muse(), None, [MILLION, HALF], up_to(1000), ROOM, dense=False)[1]  # the same files as those of a mixture of experts: the RAM holds the rest
        self.assertEqual([(item["repo"], item["quant"], item["fit"]) for item in files], [(SYNTHETIC, "BF16", "card+ram"), (SYNTHETIC, "Q8_0", "card+ram"), (FAKENAME, "Q8_0", "card+ram")])

    def test_the_files_of_the_plain_repository_go_before_a_larger_one_of_what_was_trained_from_it(self):
        """The site counts for the model what somebody trained from it and said nothing of: its name alone tells it, and a larger or more downloaded file does not bring it in front."""
        trained = repository("a/Model-9B-Opus-Reasoning-heretic-GGUF", {"m-Q8_0.gguf": 12, "m-Q6_K.gguf": 9}, downloads=900, beyond=2)
        plain = repository("b/Model-9B-heretic-GGUF", {"m-Q6_K.gguf": 8, "m-Q4_K_M.gguf": 6}, downloads=10)
        files = choose.candidates([trained, plain], None, [HALF], up_to(20), ROOM, dense=True)[1]
        self.assertEqual([(item["repo"], item["quant"]) for item in files], [(plain["id"], "Q6_K"), (plain["id"], "Q4_K_M"), (trained["id"], "Q8_0")])

    def test_a_lower_case_model_beside_its_drafter_is_found(self):
        repo = repository("a/Model-9B-heretic-GGUF", {"dflash-Model-9B-Q4_0.gguf": 1.2, "model-9b-heretic-q4_0.gguf": 9})
        self.assertEqual(repo["quants"]["Q4_0"]["parts"], ["dflash-Model-9B-Q4_0.gguf"])
        for quant in (None, "q4_0"):
            _, files, _ = choose.candidates([repo], quant, [HALF], up_to(20), ROOM, dense=True)
            self.assertEqual([(item["quant"], item["path"]) for item in files], [("Q4_0 (model-9b-heretic-q4_0.gguf)", "model-9b-heretic-q4_0.gguf")])

    def test_one_file_of_a_word_in_a_repository(self):
        repo = repository("a/Model-9B-heretic-GGUF", {"Model-9B-Q4_0.gguf": 9, "Model-9B-Q4_0_4_4.gguf": 9.1, "old/Model-9B-Q4_0.gguf": 9.2})
        self.assertEqual([item["path"] for item in choose.candidates([repo], None, [HALF], up_to(20), ROOM, dense=True)[1]], ["Model-9B-Q4_0.gguf"])

    def test_candidates_drop_to_the_floor_context(self):
        context, files, says = choose.candidates(muse(), None, [MILLION, HALF], up_to(18.1, HALF), ROOM, dense=True)
        self.assertEqual((context, len(files)), (HALF, 3))
        self.holds(says, "1.048.576", "524.288")

    def test_a_file_of_four_bits_at_the_floor_goes_before_two_bits_at_a_million(self):
        def fits(size: int, context: int) -> bool:
            return size <= (12e9 if context == MILLION else 18.1e9)

        context, files, _ = choose.candidates(muse(), None, [MILLION, HALF], fits, ROOM, dense=True)
        self.assertEqual((context, [choose.bits(item["quant"]) for item in files]), (HALF, [4, 4, 4]))
        context, files, says = choose.candidates(muse(), None, [MILLION, HALF], up_to(12), ROOM, dense=True)  # no file of 4 bits at either: the longest context for what there is
        self.assertEqual((context, [item["quant"] for item in files]), (MILLION, ["IQ3_XS", "IQ3_XXS"]))
        self.holds(says, "nessun file da 4 bit in su")  # why files of 3 bits are tried at all

    def test_the_files_have_the_bits_that_the_context_was_chosen_for(self):
        """Muse's `Q3_K_XL` (15.86 GB) is larger than its `Q4_K` and its `IQ4_XS`: at half the context, which is taken for a file of 4 bits, the duel could have chosen it."""
        def fits(size: int, context: int) -> bool:
            return size <= (15e9 if context == MILLION else 15.95e9)

        context, files, _ = choose.candidates(muse(), None, [MILLION, HALF], fits, ROOM, dense=True)
        self.assertEqual((context, [(item["repo"], item["quant"], item["size"]) for item in files]), (HALF, [(FAKENAME, "Q4_K", 15686273440), (JOAO, "Q4_K", 15686273440), (SYNTHETIC, "IQ4_XS", 15218454464)]))

    def test_nothing_fits_at_the_floor_is_a_question(self):
        says = self.question("context", choose.candidates, muse(), None, [MILLION, HALF], up_to(5), ROOM, dense=True)
        self.holds(says, "IQ1_S", "6,5 GB", "524.288")
        self.question("context", choose.candidates, [repository("a/Model-900B-heretic-GGUF", {"Model-900B-Q4_0.gguf": 500})], None, [HALF], up_to(1000), ROOM, dense=False)  # no memory of this machine holds it

    def test_the_disk_takes_files_away_from_the_end(self):
        def labels(room: float, on_disk=()) -> list:
            return [item["quant"] for item in choose.candidates(muse(), None, [MILLION, HALF], up_to(18.1), hf.FREE_FLOOR_BYTES + round(room * 1e9), dense=True, on_disk=set(on_disk))[1]]

        self.assertEqual(labels(52), ["Q4_K_L", "Q4_K_M", "Q4_K_M"])
        self.assertEqual(labels(35), ["Q4_K_L", "Q4_K_M"])
        self.assertEqual(labels(18), ["Q4_K_L"])
        first = SYNTHETIC + "/Muse-Glimmer-1.5-30B-Heretic-Q4_K_L.gguf"
        self.assertEqual(labels(17, [first]), ["Q4_K_L", "Q4_K_M"])  # a file that is here takes no room
        self.assertEqual(labels(-10, [first]), ["Q4_K_L"])
        self.holds(self.question("disk", labels, 17), "17,9 GB", "64,4 GB")
        self.holds(choose.candidates(muse(), None, [MILLION], up_to(18.1), hf.FREE_FLOOR_BYTES + 35 * 10**9, dense=True)[2], "disco", FAKENAME)  # what was left out is said

    def test_no_abliterated_file_is_a_question(self):
        originals = fixture("find-muse-originals")["repos"]
        self.holds(self.question("abliterated", choose.candidates, originals, None, [HALF], up_to(18.1), ROOM, dense=True), "Muse-Glimmer-1.5-30B")
        files = choose.candidates(originals, None, [HALF], up_to(18.1), ROOM, abliterated=False, dense=True)[1]  # after the user's words
        self.assertEqual([(item["repo"], item["quant"]) for item in files], [(BARTOWSKI, "Q4_1"), (BARTOWSKI, "Q4_K_M"), ("meta-models/Muse-Glimmer-1.5-30B-GGUF", "Q4_K")])

    def test_the_owners_quantization_is_the_only_one(self):
        files = choose.candidates(muse(), "q4_k_m", [MILLION, HALF], up_to(18.1), ROOM, dense=True)[1]
        self.assertEqual([(item["repo"], item["quant"]) for item in files], [(SYNTHETIC, "Q4_K_M"), (FAKENAME, "Q4_K_M")])
        self.holds(self.question("quant", choose.candidates, muse(), "UD-Q4_K_XL", [MILLION], up_to(18.1), ROOM, dense=True), "UD-Q4_K_XL", "Q4_K_L")  # only an original has it
        context, files, says = choose.candidates(muse(), "IQ3_XXS", [MILLION, HALF], up_to(18.1, HALF), ROOM, dense=True)
        self.assertEqual((context, {item["quant"] for item in files}), (HALF, {"IQ3_XXS"}))
        self.holds(says, "a 1.048.576 non ci sta nessun file in IQ3_XXS")
        self.assertNotIn("4 bit", says)  # the rule of the 4 bits is for a choice that the user left open
        self.holds(self.question("context", choose.candidates, muse(), "Q8_0", [HALF], up_to(18.1), ROOM, dense=True), "nessun file in Q8_0")  # others fit, and he asked for this one


class DuelTest(ChoiceCase):
    def setUp(self):
        self.duel = fixture("duel-muse")
        self.q5, self.q4, self.int4 = self.duel["candidates"]
        self.all = dict.fromkeys(self.duel["candidates"], True)

    def test_the_file_of_the_duel(self):
        self.assertEqual((self.q5, self.q4, self.int4), ("heretic-Q5_K_M", "heretic-Q4_K_M", "abliterated-INT4-Q4_K"))
        order, says = choose.file_of(self.duel, {**self.all, self.q5: False})
        self.assertEqual(order, [self.q4, self.int4])  # what the user runs
        self.holds(says, self.q4, "0,0113", self.q5)
        order, says = choose.file_of(self.duel, self.all)
        self.assertEqual(order, [self.q5, self.q4, self.int4])  # 0.0101 against 0.0113, with an interval that excludes 0
        self.holds(says, "0,0101")

    def test_a_difference_not_measured_goes_to_the_smaller_file(self):
        pair = self.duel["pairs"].pop("%s vs %s" % (self.q5, self.q4))
        self.assertEqual(choose.file_of(self.duel, self.all)[0], [self.q4, self.q5, self.int4])  # a pair that was not made measured nothing
        self.duel["pairs"]["%s vs %s" % (self.q5, self.q4)] = {**pair, "low": -0.0022, "high": 0.0003}
        order, says = choose.file_of(self.duel, self.all)
        self.assertEqual(order, [self.q4, self.q5, self.int4])  # and then the same rule for the rest: the Q5 is measured better than the INT4
        self.holds(says, "16,9 GB", "19,8 GB", "da -0,0022 a 0,0003")
        del self.duel["pairs"]["%s vs %s" % (self.q5, self.q4)]  # the same pair written in the other order: `low` and `high` change sign and place
        self.duel["pairs"]["%s vs %s" % (self.q4, self.q5)] = {**pair, "mean": -pair["mean"], "low": -0.0003, "high": 0.0022}
        self.assertEqual(choose.file_of(self.duel, self.all), (order, says))

    def test_one_candidate_needs_no_pair(self):
        self.duel["candidates"], self.duel["pairs"] = {self.q4: self.duel["candidates"][self.q4]}, {}
        self.assertEqual(choose.file_of(self.duel, {self.q4: True})[0], [self.q4])

    def test_a_duel_with_no_answer_scored_is_a_question(self):
        self.duel["thinking"].update(mode="forced", thought_prompts=24)
        self.holds(self.question("kl", choose.file_of, self.duel, self.all), "ogni volta ha smesso di scrivere prima della risposta")  # inside the thought, or right after its end
        self.duel["candidates"][self.int4]["answer"] = {**self.duel["candidates"][self.int4]["all"], "n": 128, "mean": 0.001}
        order, says = choose.file_of(self.duel, self.all)
        self.assertEqual(order, [self.q5, self.q4, self.int4])  # the answers' figure is said and decides nothing
        self.holds(says, "0,0010")

    def test_a_duel_that_cut_the_text_of_a_model_while_it_reasoned_says_so(self):
        """The chat template writes the opening marker in the prompt, so no text begins with it (`thought_prompts` 0) and each was cut at the length of an answer: the model did not stop before its answer."""
        self.duel["thinking"].update(mode="forced", thought_prompts=0)
        says = self.question("kl", choose.file_of, self.duel, self.all)
        self.holds(says, "il modello pensa sempre, e il suo testo è stato tagliato mentre stava ancora ragionando, prima della risposta")
        self.assertNotIn("ha smesso di scrivere", says)

    def test_no_file_of_the_duel_that_fits_is_a_question(self):
        self.holds(self.question("context", choose.file_of, self.duel, dict.fromkeys(self.all, False)), self.int4, "15,7 GB")


class BaselineTest(ChoiceCase):
    def test_the_winner_of_two_real_baselines(self):
        winner, challenger, says = choose.baseline_winner(fixture("baseline-muse"))
        self.assertEqual((winner, challenger), ("llama-vulkan", None))
        self.holds(says, "llama-vulkan", "40,05", "llama-hip", "38,92")
        winner, challenger, says = choose.baseline_winner(fixture("baseline-nano"))
        self.assertEqual((winner, challenger), ("strata-nemochonk", None))
        self.holds(says, "88,88", "llama-next-hip", "memory guard")

    def test_a_disturbed_arm_that_read_faster_is_the_challenger(self):
        result = fixture("baseline-muse")
        slower = result["arms"]["llama-hip"]
        slower["disturbed"] = True
        self.assertEqual(choose.baseline_winner(result)[:2], ("llama-vulkan", None))  # disturbed and slower all the same: nothing to measure again
        for cell in ("u2", "u5"):
            slower["summary"][cell]["median"] += 3
        winner, challenger, says = choose.baseline_winner(result)
        self.assertEqual((winner, challenger), ("llama-vulkan", "llama-hip"))
        self.holds(says, "41,92")

    def test_an_engine_whose_memory_was_off_a_card_with_room_does_not_lose_in_silence(self):
        """Its engine put a buffer in the PC's memory, and its speed is not the one of its start: he reads why it was left out, and one that read faster all the same is measured again against the winner."""
        result = fixture("baseline-muse")
        away = result["arms"]["llama-vulkan"]
        away["off_card"] = "not all on the card, which had room for it: 1021 MiB of the 23008 MiB ..."
        winner, challenger, says = choose.baseline_winner(result)
        self.assertEqual((winner, challenger), ("llama-hip", "llama-vulkan"))
        self.holds(says, "Fuori: llama-vulkan, 40,05 tok/s, aveva una parte della memoria nella RAM invece che sulla scheda, dove c'era posto", "si rimisura contro llama-hip")
        for cell in ("u2", "u5"):
            away["summary"][cell]["median"] -= 5
        winner, challenger, says = choose.baseline_winner(result)
        self.assertEqual((winner, challenger), ("llama-hip", None))
        self.holds(says, "Fuori: llama-vulkan, 35,05 tok/s, aveva una parte della memoria nella RAM")
        away["disturbed"] = True  # what else was on the card may be why the buffer found no place
        self.holds(choose.baseline_winner(result)[2], "llama-vulkan, 35,05 tok/s, è stato misurato con la macchina occupata")

    def test_the_fastest_engine_is_taken_when_each_had_its_memory_off_a_card_with_room(self):
        """Nothing makes them better before a person corrects the engine, and a model that runs is not refused for it."""
        result = fixture("baseline-muse")
        for arm in result["arms"].values():
            arm["off_card"] = "not all on the card, which had room for it: 1021 MiB of the 23008 MiB ..."
        winner, challenger, says = choose.baseline_winner(result)
        self.assertEqual((winner, challenger), ("llama-vulkan", None))
        self.holds(says, "llama-vulkan, 40,05 tok/s", "contro 38,92 di llama-hip", "Una parte della memoria era nella RAM invece che sulla scheda, dove c'era posto: può andare più forte di così.")
        self.assertNotIn("Fuori", says)
        result["arms"]["llama-vulkan"]["disturbed"] = True
        self.assertEqual(choose.baseline_winner(result)[:2], ("llama-hip", "llama-vulkan"))

    def test_an_engine_that_repeats_itself_is_not_said_to_have_stopped_half_way(self):
        """It answered everything, and its figures are those of a model that says nothing: the fastest one is left out, and he reads why in his own language."""
        result = fixture("baseline-muse")
        result["arms"]["llama-vulkan"]["failed"] = "the model repeats itself without end: 10 of 10 long answers of cc turn in a circle, so its speed is no speed"
        winner, challenger, says = choose.baseline_winner(result)
        self.assertEqual((winner, challenger), ("llama-hip", None))
        self.holds(says, "llama-vulkan ha risposto a tutto ma ripete le stesse parole senza fine, quindi la sua velocità non vale")
        self.assertNotIn("non è arrivato in fondo", says)
        self.assertNotIn("repeats itself", says)
        result["arms"]["llama-hip"]["failed"] = result["arms"]["llama-vulkan"]["failed"]
        self.holds(self.question("baseline", choose.baseline_winner, result), "llama-vulkan ha risposto a tutto", "llama-hip ha risposto a tutto")

    def test_an_exact_tie_goes_to_the_faster_read(self):
        result = fixture("baseline-muse")
        result["arms"]["llama-hip"]["summary"] = copy.deepcopy(result["arms"]["llama-vulkan"]["summary"])
        self.assertEqual(choose.baseline_winner(result)[0], "llama-hip")  # 844 tokens a second of the long prompt against 609

    def test_a_sampled_arm_is_no_engine(self):
        result = fixture("baseline-muse")
        result["arms"]["llama-vulkan-sampled"] = copy.deepcopy(result["arms"]["llama-vulkan"])
        for cell in ("u2", "u5"):
            result["arms"]["llama-vulkan-sampled"]["summary"][cell]["median"] = 90.0
        self.assertEqual(choose.baseline_winner(result)[:2], ("llama-vulkan", None))

    def test_no_clean_arm_is_a_question(self):
        result = fixture("baseline-nano")
        result["arms"]["strata-nemochonk"]["disturbed"] = True
        self.holds(self.question("baseline", choose.baseline_winner, result), "strata-nemochonk", "llama-next-hip")


ENGINE = "llama-vulkan"
INTAKE = {"model": {"mtp": True, "moe": True}}
# the row of a mixture of experts of which the card holds only a part, drafting with its MTP head
ROW = {"max_context": HALF, "ubatch": 512, "cpu_moe_layers": 24, "threads": 16, "spec": 2, "drafter": "mtp", "draft_vocab": "/lists/x.txt", "kv_type": "q4_0"}
ENV = {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}  # the variable that the launcher's configuration gives the Vulkan builds
HEAD = {"mtp": {"head": True}, "arms": [{"drafter": "mtp"}]}
BOTH = {"mtp": {"head": True}, "arms": [{"drafter": "mtp"}, {"drafter": "dflash2"}]}


def start(engine: str = ENGINE, **fields) -> arms.ArmSpec:
    return arms.ArmSpec(**{"name": engine, "model_id": "m", "engine": engine, "options": {"max_context": HALF}, "extra_argv": [], "env": {}, "workloads": ["u2", "u5"], **fields})


def patch(engine: str = ENGINE, **section) -> dict:
    return {"llama": {engine: section}}


def applies(row: dict = ROW, engine: str = ENGINE):
    """What the caller of `confirm_steps` gives it: the catalog's own rule on a row."""
    catalog = {found["id"]: found for found in knobs.load(engine)}
    return lambda knob: knobs.applicable(catalog[knob], engine, INTAKE, row) is None


def screened(moves: dict, base: arms.ArmSpec | None = None) -> tuple:
    """(SCREEN.json, the arms of its series) of a screen of `base`, `{arm: {cell: gain in percent}}`: the arms are those that the catalog makes and each says what `screen` says of such a gain."""
    first = dataclasses.replace(base or start(), name=screen.FIRST)
    rows, ran = [], {screen.FIRST: dataclasses.asdict(first)}
    for found in knobs.load(first.engine):
        for spec in knobs.arm_specs(first, found, ROW) if set(knobs.value_names(found)) & set(moves) else []:
            if spec.name in moves:
                ran[spec.name] = dataclasses.asdict(spec)
                words = {cell: stats.FASTER if gain > 3 else stats.SLOWER if gain < -3 else stats.NO_DIFFERENCE for cell, gain in moves[spec.name].items()}
                survivor = stats.FASTER in words.values() and stats.SLOWER not in words.values()
                rows.append({"name": spec.name, "knob": found["id"], "exact_class": found["exact"], "numerics": found["numerics"], "verdicts": words,
                             "medians": {cell: {"old": 100.0, "new": 100.0 + gain} for cell, gain in moves[spec.name].items()}, "probe": screen.IDENTICAL, "first_divergence": None, "survivor": survivor,
                             "needs_numerics": screen.needs_numerics(survivor, found["exact"], screen.IDENTICAL, found["numerics"]), "contradiction": None, "moved": {}})
    assert set(ran) == {screen.FIRST, *moves}, "the catalog has no arm %s" % (set(moves) - set(ran))
    return {"base": {key: value for key, value in ran[screen.FIRST].items() if key not in ("name", "workloads")}, "series": ["screen"], "arms": rows}, ran


class StepsTest(ChoiceCase):
    def steps(self, moves: dict, base: arms.ArmSpec | None = None, drafters: dict = HEAD, row: dict = ROW, **more) -> list:
        return choose.confirm_steps(*screened(moves), drafters, base or start(), applies(row), env=ENV, **more)

    def launch(self, spec: arms.ArmSpec) -> dict:
        """The launch of the arm as `numerics` compares it: the row's options with the arm's on top."""
        made = LlamaAdapter(ENGINE, "/x/bin/llama-server").build_launch({"path": "/models/m.gguf", "id": "m", "descriptor": {}}, {**ROW, **spec.options}, 8099)
        return {"argv": made.argv, "env_set": made.env_set}

    def test_the_survivors_of_the_nano_screen(self):
        doc, ran = fixture("screen-nano"), {arm["name"]: arm for arm in fixture("series-screen-nano")["arms"]}
        base = arms.ArmSpec(**doc["base"], name="strata-nemochonk", workloads=["u2", "u5"])
        given = (doc, ran, HEAD, base, applies({"spec": 3}, "strata-nemochonk"))
        steps = choose.confirm_steps(*given, env={})
        self.assertEqual([(step["sid"], step["gated"], step["best"]) for step in steps], [("bundle", False, None)])
        self.assertEqual(steps[0]["arm"], dataclasses.replace(base, name="bundle", config_patch={"strata_nemochonk": {"extra_args": ["--promote", "8"]}}))
        self.holds(steps[0]["says"], "promote8", "+4,4 %")
        kept, says = choose.survivors(*given, env={})
        self.assertEqual([change["name"] for change in kept], ["promote8"])
        self.holds(says, "promote8 (+4,4 %)", *(arm["name"] for arm in doc["arms"]))  # every arm of the screen is in the sentence: chunk256, faster on the decode of w4 alone, is out

    def test_a_change_the_gate_cannot_judge_is_confirmed_before_the_ones_it_judges(self):
        steps = self.steps({"t12": {"u2": 5, "u5": 1}, "ub1024": {"u2": 0, "u5": 4}})
        self.assertEqual([(step["sid"], step["arm"].name, step["gated"], step["best"], step["arm"].options) for step in steps],
                         [("same", "same", False, None, {"max_context": HALF, "threads": 12}), ("numbers", "numbers", True, None, {"max_context": HALF, "threads": 12, "ubatch": 1024})])
        base, same, both = (self.launch(spec) for spec in (start(), steps[0]["arm"], steps[1]["arm"]))
        with self.assertRaisesRegex(numerics.NumericsError, "-t is not measurable"):
            numerics.ref_args(base, both)  # why the order: one bundle of the two cannot be judged
        judged, _ = numerics.ref_args(same, both)
        self.assertEqual(judged[judged.index("--ubatch") + 1], "1024")

    def test_a_step_of_two_changes_has_its_best_alone(self):
        moves = {"t12": {"u2": 4}, "nodes200": {"u2": 6}, "spec3": {"u5": 5}, "ub1024": {"u2": 5}, "kvq8": {"u2": 4}}
        same, gated = self.steps(moves)
        self.assertEqual(same["arm"], start(name="same", options={"max_context": HALF, "threads": 12, "spec": 3}, config_patch=patch(env={"GGML_VK_MAX_NODES_PER_SUBMIT": "200"})))
        self.assertEqual(same["best"], {"sid": "same-best", "arm": start(name="same-best", config_patch=patch(env={"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}))})
        self.assertEqual(gated["best"], {"sid": "numbers-best", "arm": dataclasses.replace(same["arm"], name="numbers-best", options={**same["arm"].options, "ubatch": 1024})})
        self.holds(same["says"], "nodes200 (+6,0 %)", "spec3 (+5,0 %)", "t12 (+4,0 %)")

    def test_what_follows_a_step_is_built_over_the_arm_that_was_kept(self):
        """The caller asks again after each step, with the arm that was kept as the base and the steps that have their verdict."""
        moves = {"t12": {"u2": 4}, "nodes200": {"u2": 6}, "ub1024": {"u2": 5}, "ub256": {"u2": 4}}
        same, _ = self.steps(moves)
        self.assertEqual([(step["sid"], step["arm"].options) for step in self.steps(moves, same["arm"])], [("numbers", {"max_context": HALF, "threads": 12, "ubatch": 1024})])  # kept
        for base in (start(), same["best"]["arm"]):  # not kept, and then the best of it kept: what lost its verdict is in no arm that follows
            step, = self.steps(moves, base, judged=["same"])
            self.assertEqual(step["arm"], dataclasses.replace(base, name="numbers", options={"max_context": HALF, "ubatch": 1024}))
        self.assertEqual(self.steps(moves, dataclasses.replace(same["arm"], options={**same["arm"].options, "ubatch": 1024})), [])  # everything is in the base, and ub256 does not take its knob's place
        self.assertEqual(self.steps(moves, judged=["same", "numbers"]), [])

    def test_what_the_base_of_the_screen_says_is_no_change(self):
        """A step that was kept has changed what the other arms of the screen still say as their base did."""
        base = start(options={"max_context": HALF, "threads": 16}, config_patch=patch(extra_args=["--poll", "50"]))
        moves = {"t12": {"u2": 6}, "poll0": {"u2": 5}, "pin16": {"u2": 4}, "ub1024": {"u2": 4}}
        same, gated = choose.confirm_steps(*screened(moves, base), HEAD, base, applies(), env=ENV)
        self.assertEqual((same["arm"].options, same["arm"].config_patch), ({"max_context": HALF, "threads": 12}, patch(extra_args=["--poll", "0", "-Cr", "0-15", "--cpu-strict", "1"])))
        self.assertEqual(gated["arm"], dataclasses.replace(same["arm"], name="numbers", options={"max_context": HALF, "threads": 12, "ubatch": 1024}))

    def test_a_knob_that_no_longer_applies_is_left_out(self):
        step, = self.steps({"moe_less": {"u2": 5}, "t12": {"u2": 4}}, start(options={"max_context": HALF, "moe_cache_mib": 1024}), row={**ROW, "moe_cache_mib": 1024})
        self.assertEqual(step["arm"].options, {"max_context": HALF, "moe_cache_mib": 1024, "threads": 12})  # the layers of the experts are the cache's to place

    def test_a_relative_value_is_the_number_that_ran(self):
        step, = self.steps({"moe_less": {"u2": 4}})
        self.assertEqual((step["sid"], step["arm"].options), ("numbers", {"max_context": HALF, "cpu_moe_layers": 23}))

    def test_an_env_knob_becomes_a_patch(self):
        step, = self.steps({"nodes200": {"u2": 4}, "poll0": {"u5": 4}})
        self.assertEqual((step["arm"].env, step["arm"].extra_argv), ({}, []))  # an arm that is adopted is one that a model's start in the registry can hold: its engine, its options and its `config_patch`
        self.assertEqual(step["arm"].config_patch, patch(env={"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}, extra_args=["--poll", "0"]))

    def test_a_variable_that_only_the_adapter_sets_is_left_out(self):
        moves = {"vocab_off": {"u2": 5}, "queue_off": {"u2": 4}}
        step, = self.steps(moves)
        self.assertEqual(step["arm"].config_patch, patch(env={"GGML_VK_ALLOW_GRAPHICS_QUEUE": None}))  # the configuration has this one: the patch takes it away
        self.assertEqual(arms.patch_config({"llama": {ENGINE: {"env": ENV}}}, step["arm"].config_patch), {"llama": {ENGINE: {"env": {}}}})
        kept, says = choose.survivors(*screened(moves), HEAD, start(), applies(), env={})
        self.assertEqual(kept, [])
        self.holds(says, "vocab_off", "queue_off")

    def test_a_kv_type_is_laid_as_the_knob_says(self):
        step, = self.steps({"kvq8": {"u2": 4}, "mmvq_off": {"u2": 5}})
        self.assertEqual((step["sid"], step["arm"].config_patch), ("numbers", patch(kv_type="q8_0", env={"GGML_VK_DISABLE_MMVQ": "1"})))

    def test_two_values_of_a_knob_never_meet(self):
        moves = {"ub256": {"u2": 4}, "ub1024": {"u2": 6}, "ub2048p6": {"u2": 5}, "mmvq_off": {"u2": 4}}
        step, = self.steps(moves)
        self.assertEqual(step["arm"].options, {"max_context": HALF, "ubatch": 1024})  # and the knob `ub_moe` sets the micro-batch too
        self.assertEqual(step["arm"].config_patch, patch(env={"GGML_VK_DISABLE_MMVQ": "1"}))
        self.holds(choose.survivors(*screened(moves), HEAD, start(), applies(), env=ENV)[1], "ub256", "ub2048p6")
        doc, ran = screened({"t12": {"u2": 4}, "nodes200": {"u2": 6}})
        for arm in doc["arms"]:
            arm["knob"] = "threads"  # a knob whose values set different things
        self.assertEqual([change["name"] for change in choose.survivors(doc, ran, HEAD, start(), applies(), env=ENV)[0]], ["nodes200"])
        kept = start(config_patch=patch(env={"GGML_VK_MAX_NODES_PER_SUBMIT": "200"}))
        self.assertEqual(choose.survivors(doc, ran, HEAD, kept, applies(), env=ENV)[0], [])  # nor over the arm that has the faster one

    def test_a_slower_change_that_holds_a_faster_one_is_left_out(self):
        """`s3pmin06` is `spec3` and a flag: laid over `spec3` it makes its own arm, which the screen measured slower than `spec3` alone, and a verdict against the base says nothing of that."""
        for engine, row, sid, small, large, options in ((ENGINE, ROW, "same", "spec3", "s3pmin06", {"spec": 3}), (ENGINE, ROW, "numbers", "ub1024", "ub1024p2", {"ubatch": 1024}),
                                                        ("strata-nemochonk", {"spec": 3}, "bundle", "depth5", "minp50", {"spec": 5})):
            with self.subTest(faster=small, slower=large):
                base, rule = start(engine), applies(row, engine)
                given = (*screened({small: {"u2": 6}, large: {"u2": 4}}, base), HEAD)
                step, = choose.confirm_steps(*given, base, rule, env=ENV)
                self.assertEqual((step["arm"], step["best"]), (start(engine, name=sid, options={"max_context": HALF, **options}), None))
                self.holds(choose.survivors(*given, base, rule, env=ENV)[1], "toccano la stessa cosa di un cambio più veloce: %s." % large)
                self.assertEqual(choose.confirm_steps(*given, step["arm"], rule, env=ENV), [])  # and it is no change to try over the arm that was kept
                faster = (*screened({small: {"u2": 4}, large: {"u2": 6}}, base), HEAD)
                kept, says = choose.survivors(*faster, base, rule, env=ENV)
                self.assertEqual([change["name"] for change in kept], [large])  # the other way round it is the faster one, and the smaller is in it
                self.holds(says, "già nell'avvio: %s." % small)

    def test_a_value_that_is_left_out_does_not_take_its_knob(self):
        step, = self.steps({"spec1": {"u2": 6}, "s3pmin06": {"u2": 5}, "pmin05": {"u2": 4}})  # `s3pmin06` sets the length too, and `pmin05` does not
        self.assertEqual((step["arm"].options, step["arm"].config_patch), ({"max_context": HALF, "spec": 1}, patch(extra_args=["--spec-draft-p-min", "0.5"])))

    def test_a_kept_drafter_drops_the_heads_knobs(self):
        moves = {"spec3": {"u2": 6}, "vocab_off": {"u2": 5}, "dub128": {"u2": 4}, "t12": {"u2": 5}}
        step, = self.steps(moves, drafters=BOTH)  # alone: what follows depends on it
        self.assertEqual((step["sid"], step["gated"], step["best"], step["arm"]), ("drafter", False, None, start(name="drafter", options={"max_context": HALF, "drafter": "dflash2"})))
        after, = self.steps(moves, step["arm"], BOTH, {**ROW, "drafter": "dflash2", "draft_vocab": None})
        self.assertEqual((after["sid"], after["arm"].options), ("same", {"max_context": HALF, "drafter": "dflash2", "threads": 12}))  # the draft length was measured with the head
        head, = self.steps(moves, drafters=BOTH, judged=["drafter"])  # not kept: the head drafts on, and its knobs with it
        self.assertEqual(head["arm"].options, {"max_context": HALF, "spec": 3, "draft_ubatch": 128, "threads": 12})

    def test_a_drafter_that_the_base_runs_is_no_step(self):
        for drafters in (HEAD, {"mtp": {"head": False}, "arms": []}, {"mtp": {"head": False}, "arms": [{"drafter": "dflash2"}]}):  # a model with no head drafts with the drafter on the disk by itself
            self.assertEqual(self.steps({"t12": {"u2": 0}}, drafters=drafters), [])
        self.assertEqual([step["sid"] for step in choose.confirm_steps(None, {}, BOTH, start(), applies(), env=ENV)], ["drafter"])  # a screen that was skipped leaves the drafter to confirm
        self.assertEqual(choose.confirm_steps(None, {}, BOTH, start("strata-nemochonk"), applies(engine="strata-nemochonk"), env={}), [])  # an engine with no option for it

    def test_an_arm_that_nothing_judges_is_left_out(self):
        doc, ran = screened({"mmvq_off": {"u2": 5}, "t12": {"u2": 4}})
        row = next(arm for arm in doc["arms"] if arm["name"] == "mmvq_off")
        row.update(numerics="not built: the engine writes no distribution", needs_numerics=False)
        kept, says = choose.survivors(doc, ran, HEAD, start(), applies(), env=ENV)
        self.assertEqual([change["name"] for change in kept], ["t12"])
        self.holds(says, "mmvq_off")

    def test_a_contradiction_is_a_question(self):
        doc, ran = screened({"t12": {"u2": 5}})
        doc["arms"][0]["contradiction"] = "the catalog says bitwise and the probe differs at token 12"
        self.holds(self.question("contradiction", choose.confirm_steps, doc, ran, HEAD, start(), applies(), env=ENV), "t12", "threads", "token 12")

    def test_nothing_that_is_given_is_changed(self):
        doc, ran = screened({"t12": {"u2": 4}, "nodes200": {"u2": 6}, "kvq8": {"u2": 5}, "poll0": {"u2": 4}})
        base = start(config_patch=patch(env={"GGML_X": "1"}, extra_args=["--mlock"]))
        given = copy.deepcopy((doc, ran, base))
        steps = choose.confirm_steps(doc, ran, HEAD, base, applies(), env=ENV)
        self.assertEqual((doc, ran, base), given)
        self.assertEqual(steps[1]["arm"].config_patch, patch(env={"GGML_X": "1", "GGML_VK_MAX_NODES_PER_SUBMIT": "200"}, extra_args=["--mlock", "--poll", "0"], kv_type="q8_0"))


def confirmed(**cells) -> dict:
    """RESULT.json of a confirm, `{cell: (word, old tok/s, new tok/s)}`; None is a side with no figure."""
    def side(name: str, value) -> dict:
        return {"%s%d" % (name, number): None if value is None else {"n": 10, "median": value} for number in (1, 2)}

    return {"compare": [{name: {"word": word, "old": side("base", old), "new": side("same", new)} for name, (word, old, new) in cells.items()}]}


class KeptTest(ChoiceCase):
    def test_a_change_is_kept_by_the_rule_of_a_campaign(self):
        kept, says = choose.kept(confirmed(u2=("faster", 75.105, 78.511), u5=("no difference measured", 104.6, 105.9)))
        self.assertIs(kept, True)
        self.holds(says, "u2", "75,1", "78,5", "+4,5 %", "u5")
        read = confirmed(u2=("no difference measured", 40, 40), u5=("no difference measured", 40, 40), w4=("no difference measured", 37, 37))
        self.assertIs(choose.kept(read)[0], False)
        read["compare"][0]["w4.read"] = read["compare"][0]["u2"] | {"word": "faster"}
        kept, says = choose.kept(read)
        self.assertIs(kept, True)  # the wait for the first token counts as much as the decode
        self.holds(says, "lettura di w4 più veloce")
        self.assertIs(choose.kept(confirmed(u2=("no difference measured", 40, 40), u5=("no difference measured", 40, 40), w4=("faster", 37, 40)))[0], False)

    def test_slower_beats_not_evaluated(self):
        self.assertIs(choose.kept(confirmed(u2=("not evaluated (arm base2 failed)", 40, None), u5=("slower", 40, 37)))[0], False)

    def test_an_unjudged_series_is_neither_kept_nor_dropped(self):
        kept, says = choose.kept(confirmed(u2=("faster", 40, 44), u5=("not evaluated (arm base2 failed)", 40, None)))
        self.assertIsNone(kept)
        self.holds(says, "arm base2 failed")
        self.assertIs(choose.kept(confirmed(u2=("faster", 40, 44), u5=("no difference measured", 40, 40), w4=("not evaluated (arm base2 failed)", None, None)))[0], True)  # w4 is no cell that the rule needs

    def test_a_word_with_a_parenthesis_is_the_word(self):
        self.assertIsNone(stats.decision_problem({"u2": "faster", "u5": "slower (10 of 10 requests)"}))  # what the rule alone would make of it
        self.assertIs(choose.kept(confirmed(u2=("faster", 40, 44), u5=("slower (10 of 10 requests)", 40, 37)))[0], False)
        self.assertIs(choose.kept(confirmed(u2=("faster (10 of 10 requests)", 40, 44), u5=("no difference measured", 40, 40)))[0], True)


if __name__ == "__main__":
    unittest.main()

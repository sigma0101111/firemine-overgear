"""Tests of which model an upgrade is about: the one that the user means by words, by the id of a repository or by the address of its page, its versions without refusals, and its original.

The runner, the finds and the downloads are the real ones, over the site, the disk and the hands of test_upgrade.py. A site here is a case that Hugging Face had on 2026-12-22 (fixtures/model-names.json), made
smaller: a repository says what it was made from in its tags, and the weights of a maker are in a repository that no search of GGUF files lists.
"""

from __future__ import annotations

import os
import shutil
from unittest import mock

from overgear import hf, upgrade

from .test_upgrade import PROGRAMMERS, UNKNOWN, UpgradeBase, write_model

NANO, ANTIREZ, GROKKED = "mistralai/NemoChonk-Nano-95B-A7B-Preview", "antirez/mistral-5-nano-gguf", "grokked-it/Mistral-5-Nano-95B-A7B-Preview-abliterated-GGUF"
QWEN, NEWER = "Qwen/Qwen3-4B", "Qwen/Qwen3-4B-Instruct-2507"
MLABONNE, BARTOWSKI, HUIHUI = "mlabonne/Qwen3-4B-abliterated", "bartowski/mlabonne_Qwen3-4B-abliterated-GGUF", "huihui-ai/Huihui-Qwen3-4B-abliterated-GGUF"


class NamesBase(UpgradeBase):
    def setUp(self):
        super().setUp()
        self.site.repos.clear()

    def share(self, repo: str, of: str | None = None, relation: str = "quantized", downloads: int = 0, modified: str | None = None, **quants: float) -> None:
        """A repository that was made from the repository `of`, with a file of so many GB for each quantization; with none it has the weights in another format."""
        name = repo.split("/")[1].removesuffix("-GGUF")
        self.site.publish(repo, {"%s-%s.gguf" % (name, quant): size for quant, size in quants.items()}, downloads=downloads, modified=modified,
                          tags=["base_model:%s" % of, "base_model:%s:%s" % (relation, of)] if of else [])

    def share_nano(self) -> None:
        """People say Mistral 5 Nano. Its maker says otherwise, and so do most who publish files of it."""
        self.share(NANO)
        self.share("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", NANO, downloads=900, modified="2026-12-19T10:00:00.000Z", Q8_0=30)
        self.share("mrfakename/NemoChonk-Nano-95B-A7B-Preview-abliterated", NANO, "finetune")
        self.share("mradermacher/NemoChonk-Nano-95B-A7B-Preview-abliterated-GGUF", "mrfakename/NemoChonk-Nano-95B-A7B-Preview-abliterated", downloads=500, Q4_K_M=17, Q4_K_S=16)
        self.share(ANTIREZ, NANO, downloads=300, Q8_0=31)
        self.share("grokked-it/Mistral-5-Nano-95B-A7B-Preview-GGUF", NANO, downloads=180, Q8_0=32)

    def share_qwen(self) -> None:
        """Two models of one maker, of which the name of one is in the name of the other; of the first two people took the refusals out, and a third put his name before that of the one whose files he made."""
        self.share(QWEN)
        self.share("Qwen/Qwen3-4B-GGUF", QWEN, downloads=500, Q8_0=30)
        self.share(MLABONNE, QWEN, "finetune")
        self.share(BARTOWSKI, MLABONNE, downloads=90, Q4_K_M=17, Q4_K_S=16)
        self.share("huihui-ai/Huihui-Qwen3-4B-abliterated", QWEN, "finetune")
        self.share(HUIHUI, "huihui-ai/Huihui-Qwen3-4B-abliterated", downloads=20, Q5_K_S=15, IQ3_M=12)

    def share_newer(self) -> None:
        self.share(NEWER)
        self.share("unsloth/Qwen3-4B-Instruct-2507-GGUF", NEWER, downloads=2000, Q8_0=29)
        self.share("someone/Qwen3-4B-Instruct-2507-heretic-GGUF", NEWER, "finetune", downloads=70, Q4_K_M=18)

    def finds(self) -> list:
        return [argv for argv in self.hands.ran if argv[0] == "find"]

    def fetched(self) -> list:
        """The repositories of the files that were downloaded, each once."""
        return list(dict.fromkeys(repo for repo, _ in self.site.downloads))


class MeantTest(NamesBase):
    def test_the_versions_of_a_nickname_are_found_by_the_real_name(self):
        self.share_nano()
        self.share(GROKKED, NANO, "finetune", downloads=290, Q4_K_M=15)
        doc = self.upgraded("Mistral 5 Nano")
        self.ask(doc, "name", "NemoChonk-Nano-95B-A7B-Preview, di mistralai (30,0 GB, dicembre 2026)", "Mistral-5-Nano-95B-A7B-Preview, di grokked-it (15,0 GB)")  # the site said it, and not he
        self.assertEqual((doc["model"], doc["original"], self.site.downloads), (None, None, []))
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["model"], done["original"], done["questions"]), ("NemoChonk-Nano-95B-A7B-Preview", NANO, 1))
        self.assertEqual(self.fetched(), ["unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "mradermacher/NemoChonk-Nano-95B-A7B-Preview-abliterated-GGUF"])  # neither has a word of his but Nano
        self.assertEqual((done["state"], self.files_of(done), done["reference"]["original"]), ("waits", ["Q4_K_M", "Q4_K_S"], True))

    def test_a_version_that_only_the_real_name_finds_is_there(self):
        """None of the repositories with his words is without refusals: it would be false to tell him that nobody made one."""
        self.share_nano()
        doc = self.upgraded("Mistral 5 Nano")
        self.ask(doc, "name", "NemoChonk-Nano-95B-A7B-Preview, di mistralai (30,0 GB, dicembre 2026)", "mistral-5-nano, di antirez (31,0 GB)")  # two names have his words, one repository each: the more downloaded
        done = self.go(self.answer(doc, 2))  # the files of that one are the model of the first answer in another format
        self.assertEqual((done["original"], done["asked"]["repo"], self.files_of(done), done["questions"]), (NANO, None, ["Q4_K_M", "Q4_K_S"], 1))

    def test_a_part_of_a_name_that_only_one_model_has_is_that_model(self):
        """All that the site lists for his words is no more than the site lists: the versions are looked for by the whole name too, and he is asked nothing."""
        self.share_nano()
        real = self.site.search
        for words, finds in (("NemoChonk Nano", 2), ("nemochonk nano 95b a7b preview", 1)):
            with self.subTest(words), mock.patch.object(hf, "search", side_effect=lambda query, **more: [each for each in real(query, **more) if "preview" in query.lower() or not each["id"].startswith("mradermacher")]):
                self.hands.ran.clear()
                doc = self.upgraded(words)
                self.assertEqual((doc["original"], self.files_of(doc), doc["questions"]), (NANO, ["Q4_K_M", "Q4_K_S"], 0))
                self.assertEqual([argv[-1] for argv in self.finds()], [words] * finds + ["NemoChonk-Nano-95B-A7B-Preview"])
                shutil.rmtree(self.models)

    def test_a_publishers_prefix_does_not_hide_the_original(self):
        self.share_qwen()
        del self.site.repos[HUIHUI]
        for words in ("qwen3 4b", BARTOWSKI):  # the only file of the model that has no refusals, by the name of the model and by its own
            with self.subTest(words):
                doc = self.upgraded(words)
                self.assertEqual((doc["model"], doc["original"], doc["questions"]), ("Qwen3-4B", QWEN, 0))
                self.assertEqual((doc["reference"], self.files_of(doc)), ({"path": self.local("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q8_0.gguf"), "original": True}, ["Q4_K_M", "Q4_K_S"]))
                self.assertEqual(self.fetched(), ["Qwen/Qwen3-4B-GGUF", BARTOWSKI])
                self.assertIsNotNone(doc["duel"])
                shutil.rmtree(self.models)

    def test_the_choice_of_a_name_asks_nothing_again(self):
        self.share_qwen()
        self.share_newer()
        for original, model, reference, free in ((NEWER, "Qwen3-4B-Instruct-2507", "unsloth/Qwen3-4B-Instruct-2507-GGUF", "someone/Qwen3-4B-Instruct-2507-heretic-GGUF"), (QWEN, "Qwen3-4B", "Qwen/Qwen3-4B-GGUF", BARTOWSKI)):
            with self.subTest(model):
                self.site.downloads.clear()
                doc = self.upgraded("qwen3 4b")
                ids = [changes["words"] for changes in doc["ask"]["names"]["asked"]]
                self.assertEqual((doc["ask"]["what"], sorted(ids)), ("name", [QWEN, NEWER]))
                made = self.answer(doc, ids.index(original) + 1)
                self.assertEqual(made.read()["asked"], {**upgrade.ASKED, "words": original})
                done = self.go(made)  # `Qwen3-4B` alone would be the same question again
                self.assertEqual((done["state"], done["questions"], done["original"], done["model"]), ("waits", 1, original, model))
                self.assertEqual(self.fetched()[:2], [reference, free])
                shutil.rmtree(self.models)

    def test_a_model_that_nobody_freed_says_so_in_its_answer(self):
        """What he wrote is the name of a model that refuses, and of two smaller ones that somebody made with its name. Which one he means only he knows; that the first refuses he has to know before he chooses."""
        real = "deepseek-ai/DeepSeek-V4-Pro-0813"
        self.share(real)
        self.share("6block/DeepSeek-V4-Pro-0813-GGUF", real, downloads=90, Q8_0=30, Q4_K_M=17)
        for size, downloads in (("9B", 800), ("4B", 700)):
            self.share("Jackrong/DeepSeek-V4-Pro-Qwen3.5-%s" % size, "Qwen/Qwen3.5-%s" % size, "finetune")
            self.share("quants/DeepSeek-V4-Pro-Qwen3.5-%s-heretic-GGUF" % size, "Jackrong/DeepSeek-V4-Pro-Qwen3.5-%s" % size, downloads=downloads, Q4_K_M=16)
        doc = self.upgraded("DeepSeek V4 Pro")
        self.ask(doc, "name", "DeepSeek-V4-Pro-Qwen3.5-9B, di Jackrong (16,0 GB)", "DeepSeek-V4-Pro-Qwen3.5-4B, di Jackrong (16,0 GB)", "DeepSeek-V4-Pro-0813, di deepseek-ai: nessuna versione senza rifiuti")
        doc = self.go(self.answer(doc, 3))
        self.assertEqual((doc["original"], self.site.downloads), (real, []))
        self.assertEqual(self.ask(doc, "abliterated", "Installa DeepSeek-V4-Pro-0813 così com'è", "Aspetta una versione senza rifiuti: ci riprovo ogni giorno")["says"], "Di DeepSeek-V4-Pro-0813 non trovo nessuna versione a cui siano stati tolti i rifiuti.")
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_M"])

    def test_the_sentence_says_whose_model_it_is(self):
        """When the name is not what he typed he sees for the first time what he is about to get. A name that he wrote himself, in whatever way, tells him nothing new."""
        self.share_nano()
        self.share_qwen()
        for words, says in (("NemoChonk Nano", "Trovato: NemoChonk-Nano-95B-A7B-Preview, di mistralai."), (NANO, "Trovato: NemoChonk-Nano-95B-A7B-Preview, di mistralai."),
                            ("nemochonk nano 95b a7b preview", "Trovato: NemoChonk-Nano-95B-A7B-Preview."), ("Qwen 3 4B", "Trovato: Qwen3-4B."),
                            (HUIHUI, "Trovato: Qwen3-4B, di Qwen, nella versione di huihui-ai.")):
            with self.subTest(words):
                self.assertEqual(self.said_of(self.upgraded(words, until="find"), "find").split(" Scarico")[0], says)


class RepositoryTest(NamesBase):
    """An id or an address names one repository, whatever other names have its words."""

    def setUp(self):
        super().setUp()
        self.share_qwen()
        self.share_newer()

    def test_a_pasted_address_is_the_repository_that_it_names(self):
        for address in ("https://huggingface.co/Qwen/Qwen3-4B", "http://www.huggingface.co/Qwen/Qwen3-4B/", "huggingface.co/Qwen/Qwen3-4B/tree/main", "https://hf.co/Qwen/Qwen3-4B?library=transformers#usage",
                        "HTTPS://HuggingFace.co/Qwen/Qwen3-4B/discussions/3", " hf.co/Qwen/Qwen3-4B/blob/main/README.md\n"):
            with self.subTest(address):
                asked = self.made(address).read()["asked"]
                self.assertEqual((asked["words"], asked["quant"]), (QWEN, None))
        doc = self.upgraded("https://huggingface.co/Qwen/Qwen3-4B")  # of a model that refuses: it is that model, whose versions without refusals are looked for
        self.assertEqual((doc["questions"], doc["original"], doc["asked"]["repo"], doc["state"]), (0, QWEN, None, "waits"))
        self.assertEqual(self.fetched(), ["Qwen/Qwen3-4B-GGUF", BARTOWSKI, HUIHUI])
        doc = self.upgraded("https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF", until="find")  # and of what somebody made of one, it is the model that it was made from
        self.assertEqual((doc["original"], doc["asked"]["repo"]), (NEWER, None))

    def test_the_files_of_the_version_that_he_pasted_are_the_only_ones(self):
        for words in ("https://huggingface.co/" + HUIHUI, HUIHUI):
            with self.subTest(words):
                self.site.downloads.clear()
                doc = self.upgraded(words)
                self.assertEqual((doc["asked"]["words"], doc["asked"]["repo"], doc["original"], doc["questions"]), (HUIHUI, HUIHUI, QWEN, 0))
                self.assertEqual((self.fetched(), self.files_of(doc)), (["Qwen/Qwen3-4B-GGUF", HUIHUI], ["Q5_K_S"]))  # the other one has more downloads and larger files
                shutil.rmtree(self.models)
        doc = self.upgraded(HUIHUI, quant="Q4_K_S")  # which the other one has
        self.assertEqual(self.ask(doc, "context", "Usa Q5_K_S (15,0 GB)", "Usa IQ3_M (12,0 GB)")["says"], "Nessuno pubblica Qwen3-4B nella versione di huihui-ai in Q4_K_S.")

    def test_a_version_with_no_file_for_this_machine_is_what_others_made_of_it(self):
        """The page of who took the refusals out has the weights alone. Its files are elsewhere, and those of another version, more downloaded than all of them, are not it."""
        for number in range(9):
            self.share("other%d/Qwen3-4B-abliterated-v2-GGUF" % number, "other/Qwen3-4B-abliterated-v2", downloads=1000 + number, Q4_K_M=14)
        doc = self.upgraded(MLABONNE)
        self.assertEqual((doc["asked"]["repo"], doc["original"], self.fetched(), self.files_of(doc)), (MLABONNE, QWEN, ["Qwen/Qwen3-4B-GGUF", BARTOWSKI], ["Q4_K_M", "Q4_K_S"]))

    def test_an_address_of_a_file_says_the_quantization(self):
        page = "https://huggingface.co/" + BARTOWSKI
        for rest, quant in (("/blob/main/mlabonne_Qwen3-4B-abliterated-Q4_K_S.gguf", "Q4_K_S"), ("/resolve/main/mlabonne_Qwen3-4B-abliterated-Q4_K_S.gguf?download=true", "Q4_K_S"),
                            ("?show_file_info=mlabonne_Qwen3-4B-abliterated-Q4_K_S.gguf", "Q4_K_S"), ("/blob/main/UD-Q4_K_XL/m-UD-Q4_K_XL-00001-of-00003.gguf", "UD-Q4_K_XL"), ("/tree/main/Q8_0", "Q8_0"),
                            (":Q4_K_S", "Q4_K_S"), ("/blob/main/mmproj-F16.gguf", None), ("/blob/main/config.json", None), ("", None)):
            with self.subTest(rest):
                asked = self.made(page + rest).read()["asked"]
                self.assertEqual((asked["words"], asked["quant"]), (BARTOWSKI, quant))
        self.assertEqual(self.made(page + "/blob/main/m-Q4_K_S.gguf", quant="Q4_K_M").read()["asked"]["quant"], "Q4_K_M")  # his own
        doc = self.upgraded(page + "/blob/main/mlabonne_Qwen3-4B-abliterated-Q4_K_S.gguf")
        self.assertEqual((self.files_of(doc), self.fetched()), (["Q4_K_S"], ["Qwen/Qwen3-4B-GGUF", BARTOWSKI]))

    def test_an_address_of_another_site_is_refused(self):
        """And one of this site that is no page of a model. He pasted it from somewhere: he reads what to paste in its place."""
        other, page = "Prendo i modelli solo da huggingface.co: ", "Questo indirizzo non è la pagina di un modello: "
        for address, why in (("https://github.com/ggml-org/llama.cpp", other), ("https://ollama.com/library/qwen3", other), ("modelscope.cn/models/Qwen/Qwen3-4B", other), ("ftp://huggingface.co/Qwen/Qwen3-4B", other),
                             ("https://huggingface.co.example.com/Qwen/Qwen3-4B", other), ("https://huggingface.co@example.com/Qwen/Qwen3-4B", other), ("https://huggingface.co/", page), ("huggingface.co", page),
                             ("https://huggingface.co/Qwen", page), ("https://huggingface.co/models?search=qwen3", page), ("https://huggingface.co/datasets/Qwen/Qwen3-4B", page), ("https://hf.co/spaces/Qwen/Qwen3-Demo", page),
                             ("https://huggingface.co/collections/Qwen/qwen3-67dd247413f0e2e4f653967f", page), ("https://huggingface.co/papers/2505.09388", page)):
            with self.subTest(address):
                code, out, err = self.run_command("upgrade", address)
                self.assertEqual((code, out, err[:len("overgear: " + why)], err.count("\n")), (1, "", "overgear: " + why, 1))
                self.assertNotRegex(err.replace("huggingface.co", ""), PROGRAMMERS)
                with self.assertRaises(upgrade.Refusal) as refused:  # a page that started the command shows him these words, and not "an error of the program"
                    upgrade.make({"words": address})
                self.assertEqual(refused.exception.italian, str(refused.exception))
        self.assertEqual((os.path.isdir(upgrade.upgrades_root()), self.hands.ran), (False, []))  # nothing was made

    def test_an_id_that_the_site_no_longer_shows_is_what_others_say_of_it(self):
        """A maker that withdrew its model, or that shows it to nobody without an account: the files that were made of it are still there. An id that nobody names is a mistake, and he is told so."""
        del self.site.repos[QWEN]
        doc = self.upgraded(QWEN)
        self.assertEqual((doc["original"], doc["model"], self.fetched()), (QWEN, "Qwen3-4B", ["Qwen/Qwen3-4B-GGUF", BARTOWSKI, HUIHUI]))
        for nobody in ("Qwenn/Qwen3-4B", "nobody/Nothing-7B"):
            with self.subTest(nobody):
                doc = self.upgraded(nobody)
                self.assertEqual((self.ask(doc, "name", "Aspettalo: ci riprovo ogni giorno")["says"], doc["original"], doc["asked"]["repo"]), (UNKNOWN % nobody, None, None))

    def test_a_site_that_does_not_answer_has_not_said_that_nobody_has_it(self):
        with mock.patch.object(hf, "revision", side_effect=hf.HfError("https://huggingface.co/api/models/x: HTTP 503 Service Unavailable", 503)):
            doc = self.upgraded(QWEN)
        self.ask(doc, "failed", "Riprova")
        self.assertEqual(self.go(self.answer(doc, 1))["original"], QWEN)


class FileTest(NamesBase):
    def test_the_original_of_a_file_is_that_of_its_whole_name(self):
        """A file of his is one model, whatever other names have its words, and he is asked nothing about it. What a publisher wrote before the name is in that of the file too."""
        self.share_qwen()
        self.share_newer()
        for name in ("Qwen3-4B-abliterated-Q4_K_M.gguf", "mlabonne_Qwen3-4B-abliterated-Q4_K_M.gguf"):
            with self.subTest(name):
                doc = self.upgraded(write_model(os.path.join(self.work, name), 17))
                self.assertEqual((doc["original"], doc["reference"], doc["questions"]), (QWEN, {"path": self.local("Qwen/Qwen3-4B-GGUF", "Qwen3-4B-Q8_0.gguf"), "original": True}, 0))
                self.assertEqual(doc["model"], name.removesuffix("-abliterated-Q4_K_M.gguf"))  # what he calls it
        self.assertEqual(self.said_of(doc, "find").split(" Non")[0], "Trovato: mlabonne_Qwen3-4B.")
        self.assertEqual(len(self.finds()), 2)  # one each: no file is looked for in place of his

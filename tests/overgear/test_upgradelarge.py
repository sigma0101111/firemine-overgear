"""Tests of two things that an upgrade settles before anything is downloaded: a name that only the cards of the site say (`overgear.upgradenames`), and a model larger than the memory (`overgear.upgradelarge`).

The runner, the finds and the downloads are the real ones, over the site, the disk and the hands of test_upgrade.py; the campaign of a model larger than the memory is played as in test_remedies.py.
"""

from __future__ import annotations

import os
from unittest import mock

from overgear import find, hf, upgrade, upgradelarge, upgradenames
from tests.launcher import fixtures

from .test_remedies import RemedyBase, report, rules
from .test_upgrade import AWAIT, FREE, GB, ORIGINAL, UNKNOWN, write_model
from .test_upgradenames import NANO, NamesBase

NANO_FILES, NANO_FREE = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "mradermacher/NemoChonk-Nano-95B-A7B-Preview-abliterated-GGUF"
SAID = "Mistral 5 Nano"
ONE = "È questo il modello che chiami «%s»?" % SAID
SILENT = "Aspetto che il sito dei modelli risponda."
USED = {"llama.expert_used_count": 1}  # of the 8 experts that a mixture of a test has, how many a token uses


class CardsBase(NamesBase):
    """The site of 2026-12-22, less the repositories that are called as people say: only two cards say `Mistral 5 Nano`."""

    def setUp(self):
        super().setUp()
        self.share(NANO, modified="2026-12-14T09:00:00.000Z")
        self.share(NANO_FILES, NANO, downloads=900, Q8_0=30)
        self.share("mrfakename/NemoChonk-Nano-95B-A7B-Preview-abliterated", NANO, "finetune")
        self.share(NANO_FREE, "mrfakename/NemoChonk-Nano-95B-A7B-Preview-abliterated", downloads=500, Q4_K_M=17, Q4_K_S=16)
        self.site.texts.update({NANO: "# %s" % SAID, NANO_FILES: "GGUF files of **%s**." % SAID})

    def kept(self) -> dict:
        return upgradenames._names()


class CardTest(CardsBase):
    def test_a_name_that_only_a_card_says_is_one_question(self):
        doc = self.upgraded(SAID)
        self.assertEqual(self.ask(doc, "name", "NemoChonk-Nano-95B-A7B-Preview, di mistralai (dicembre 2026)")["says"], ONE)  # one model, and still asked: the site said it, and not he
        self.assertEqual((self.site.downloads, doc["model"], self.kept()), ([], None, {}))
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], done["questions"], done["original"], self.files_of(done)), ("waits", 1, NANO, ["Q4_K_M", "Q4_K_S"]))
        for words in ("Mistral 6 Nano", SAID + " 1M"):  # no card says it; of the second, for a word that is no part of the name
            doc = self.upgraded(words)
            self.assertEqual(self.ask(doc, "name", AWAIT)["says"], UNKNOWN % words)

    def test_more_models_that_the_cards_say_are_one_question(self):
        self.share("small/Tiny-Chonk-Nano")
        self.site.texts["small/Tiny-Chonk-Nano"] = "Trained on the answers of %s." % SAID
        doc = self.upgraded(SAID)
        ask = self.ask(doc, "name", "NemoChonk-Nano-95B-A7B-Preview, di mistralai (dicembre 2026)", "Tiny-Chonk-Nano, di small")
        self.assertEqual(ask["says"], "Quale di questi è «%s»?" % SAID)
        self.assertEqual(self.answer(doc, 3).read()["state"], "stopped")
        self.assertEqual(self.kept(), {})  # he chose none

    def test_the_duels_original_is_the_one_the_cards_lead_to(self):
        done = self.go(self.answer(self.upgraded(SAID), 1))
        self.assertEqual(done["reference"], {"path": self.local(NANO_FILES, "NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"), "original": True})
        self.assertEqual(self.fetched(), [NANO_FILES, NANO_FREE])
        self.assertIsNotNone(done["duel"])

    def test_the_choice_of_a_name_is_kept(self):
        self.go(self.answer(self.upgraded(SAID), 1))
        self.assertEqual(self.kept(), {"mistral 5 nano": NANO})
        with mock.patch.object(find, "by_card", side_effect=AssertionError("he has said which one it is")):
            doc = self.upgraded("MISTRAL 5 nano")
        self.assertEqual((doc["questions"], doc["original"], self.files_of(doc)), (0, NANO, ["Q4_K_M", "Q4_K_S"]))
        self.assertEqual(self.said_of(doc, "find").split(". ")[0], "Trovato: NemoChonk-Nano-95B-A7B-Preview, di mistralai")
        del self.site.repos[NANO], self.site.texts[NANO]  # the site has it no more: what the cards say today is asked
        doc = self.upgraded(SAID)
        self.assertEqual((doc["ask"]["what"], doc["ask"]["says"], doc["original"]), ("name", ONE, None))
        self.go(self.answer(doc, 1))
        self.assertEqual(self.kept(), {"mistral 5 nano": NANO_FILES})

    def test_a_list_of_names_that_cannot_be_read_is_none(self):
        os.makedirs(find.find_root())
        for text in ("{", "[]", '{"mistral 5 nano": 5}', '{"mistral 5 nano": "no id"}'):
            with self.subTest(text):
                with open(os.path.join(find.find_root(), upgradenames.NAMES_FILE), "w", encoding="utf-8") as stream:
                    stream.write(text)
                self.assertEqual(self.upgraded(SAID)["ask"]["says"], ONE)

    def test_a_chosen_original_with_no_file_waits_and_asks_nothing(self):
        for repo in (NANO_FILES, NANO_FREE):
            del self.site.repos[repo]
        del self.site.texts[NANO_FILES]
        chosen = self.go(self.answer(self.upgraded(SAID), 1))
        for doc in (chosen, self.go(upgrade.Upgrade.open(chosen["id"])), self.upgraded(SAID)):
            self.assertEqual((doc["state"], doc["wait"]["what"], doc["original"], doc["waits_for"]), ("waits", "name", NANO, "Aspetto che qualcuno pubblichi i file di questo modello."))
        self.assertEqual((chosen["questions"], doc["questions"]), (2, 1))  # the second question is that of every wait
        self.assertEqual(self.site.downloads, [])

    def test_a_model_that_is_out_with_no_file_is_asked_about_by_nobody(self):
        """A name of the site has his words, in a form that no engine reads: the cards are not asked."""
        self.share("lab/Mistral-5-Nano")
        with mock.patch.object(find, "by_card", side_effect=AssertionError("a name has his words")):
            doc = self.upgraded(SAID)
        self.assertEqual((doc["state"], doc["wait"]["what"], doc["original"]), ("waits", "name", "lab/Mistral-5-Nano"))

    def test_a_search_of_the_cards_that_does_not_answer_is_waited_for(self):
        """The names answered. He could answer nothing to a question, and a step that failed would ask him one."""
        self.site.texts.clear()
        for status in (None, 429, 503):
            with self.subTest(status), mock.patch.object(hf, "cards", side_effect=hf.HfError("https://huggingface.co: no", status)):
                doc = self.upgraded(SAID)
                self.assertEqual((doc["state"], doc["waits_for"], doc["wait"]["what"]), ("waits", SILENT, "site"))
        with mock.patch.object(hf, "cards", side_effect=hf.HfError("https://huggingface.co: no", 404)):  # it is gone, and no waiting mends it
            self.ask(self.upgraded(SAID), "name", AWAIT)

    def test_who_waits_for_a_model_is_told_when_a_card_says_it(self):
        texts = dict(self.site.texts)
        self.site.texts.clear()
        doc = self.go(self.answer(self.upgraded(SAID), 1))
        self.assertEqual((doc["state"], doc["wait"]["what"]), ("waits", "name"))
        self.site.texts.update(texts)
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["ask"]["says"], ONE)


class LargeTest(RemedyBase):
    """A machine whose card and RAM hold 75.7 GB of a model together, less what they must leave free."""

    def setUp(self):
        super().setUp()
        self.headers, real = [], self.site.header

        def header(repo, sha, path, size, base_url=""):
            self.headers.append((repo, path))
            return real(repo, sha, path, size, base_url)

        patch = mock.patch.object(hf, "header", header)
        patch.start()
        self.addCleanup(patch.stop)

    def publish_parts(self, size: float, count: int = 5) -> list:
        """The one file of the model, a mixture of experts in `count` parts; their names."""
        whole, paths = {"split.count": count, "split.tensors.count": 2 + 6 * count}, {}
        for number in range(count):
            name = "Test-Model-7B-heretic-Q4_K_M-%05d-of-%05d.gguf" % (number + 1, count)
            place = os.path.join(self.site.directory, FREE, name)
            os.makedirs(os.path.dirname(place), exist_ok=True)
            header = {"split.no": number, **whole}
            tensors = [("blk.%d.ffn_%s_exps.weight" % (2 * number + layer, which), (64, int(size * GB / count) // 6 // 64 // 8, 8), "I8") for layer in (0, 1) for which in ("gate", "up", "down")]
            if number == 0:
                header.update({"general.architecture": "llama", "general.name": "Test Model 7B", "general.file_type": 15, "llama.block_count": 2 * count, "llama.embedding_length": 64, "llama.attention.head_count": 1,
                               "llama.attention.head_count_kv": 1, "llama.attention.key_length": 128, "llama.context_length": 1048576, "llama.expert_count": 384, "llama.expert_used_count": 6,
                               "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "test", "tokenizer.ggml.tokens": ["t%d" % n for n in range(8)], "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2})
                tensors += [("token_embd.weight", (64, 8), "Q8_0"), ("output.weight", (64, 8), "Q8_0")]
            paths[name] = fixtures.write_gguf(place, header, tensors)
        self.site.repos[FREE] = {"downloads": 90, "tags": [], "modified": None, "files": paths}
        return list(paths)

    def test_a_model_larger_than_the_memory_is_one_question_before_any_download(self):
        parts = self.publish_parts(233)
        doc = self.upgraded()
        ask = self.ask(doc, "large", "Sì, a circa 1 token al secondo")
        self.assertEqual(ask["says"], "«Test Model 7B» è più grande della memoria: a ogni parola una parte va letta dal disco (233,0 GB da scaricare).")
        self.assertEqual((self.site.downloads, self.headers, self.hands.names().count("fetch"), rules(doc, "large")), ([], [(FREE, part) for part in parts], 0, []))
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], done["questions"], done["duel"], self.files_of(done)), ("done", 1, None, ["Q4_K_M"]))
        self.assertEqual(self.site.downloads, [(FREE, part) for part in parts])
        self.assertEqual(self.hands.names()[:5], ["find", "find", "find", "fetch", "new"])  # the step was made again after his answer
        self.assertEqual(self.ran()[:4], ["intake", "decide intake", "refusals", "skip quality"])
        self.assertEqual(self.decided("quality", "skip"), "nessun confronto con l'originale: %s; 4 rifiuti su 100; il proprietario lo vuole: «Sì, a circa 1 token al secondo» (upgrade u1)" % upgradelarge.WHY)
        self.assertEqual(rules(done, "kl")[0], upgradelarge.NO_DUEL)
        self.assertIn(upgradelarge.NO_DUEL, report(done))

    def test_no_to_a_model_larger_than_the_memory_downloads_nothing(self):
        self.publish_parts(233)
        doc = self.upgraded()
        self.assertEqual(self.answer(doc, 2).read()["state"], "stopped")
        self.assertEqual((self.site.downloads, self.hands.names()), ([], ["find"]))

    def test_the_answer_says_the_speed_to_expect(self):
        """By what the memory does not hold of the experts, and how many of them a token uses (`choose.from_disk`)."""
        for size, answer in ((80, "Sì, a circa 6 token al secondo"), (104, "Sì, a meno di 1 token al secondo")):
            with self.subTest(size):
                self.publish_free({"Q4_K_M": size + 20, "IQ1_S": size}, moe=True, **USED)
                doc = self.upgraded()
                self.assertIn("(%d,0 GB da scaricare)" % size, self.ask(doc, "large", answer)["says"])
                self.assertEqual({path for _, path in self.headers}, {"Test-Model-7B-heretic-IQ1_S.gguf"})  # of the smallest alone
                self.headers.clear()
        self.on_disk(FREE, "Test-Model-7B-heretic-IQ1_S.gguf")
        self.assertIn("(già scaricato, 104,0 GB)", self.upgraded()["ask"]["says"])

    def test_a_file_whose_header_cannot_be_read_gives_way_to_the_next(self):
        self.publish_free({"Q4_K_M": 100, "IQ1_S": 90}, moe=True, **USED)
        with open(self.site.repos[FREE]["files"]["Test-Model-7B-heretic-IQ1_S.gguf"], "r+b") as stream:
            stream.write(b"none")
        self.assertIn("100,0 GB", self.ask(self.upgraded(), "large", "Sì, a circa 1 token al secondo")["says"])
        self.assertEqual(self.site.downloads, [])

    def test_a_file_of_another_quantization_than_he_asked_for_says_so(self):
        """His yes would be for a file that he did not ask for."""
        self.publish_free({"IQ1_S": 104}, moe=True, **USED)
        says = self.ask(self.upgraded(quant="Q8_0"), "large", "Sì, a meno di 1 token al secondo")["says"]
        self.assertTrue(says.endswith(" (104,0 GB da scaricare). Il file è in IQ1_S, non in Q8_0."), says)

    def test_the_smallest_file_of_a_dense_model_is_named_whatever_he_asked_for(self):
        self.publish_free({"Q8_0": 120, "Q4_K_M": 101.3})
        self.assertIn("il più piccolo è di 101,3 GB", self.upgraded(quant="Q8_0")["waits_for"])

    def test_a_dense_model_that_does_not_fit_waits_with_its_reason(self):
        self.publish_free({"Q8_0": 120, "Q4_K_M": 101.3})
        doc = self.upgraded()
        says = "Aspetto un file più piccolo di «Test-Model-7B»: il più piccolo è di 101,3 GB, e a ogni parola andrebbe riletto tutto dal disco."
        for _ in range(2):
            self.assertEqual((doc["state"], doc["waits_for"], doc["wait"]["what"], doc["wait"]["step"], doc["ask"]["what"]), ("waits", says, "context", "find", "waits"))
            self.assertEqual((self.site.downloads, doc["questions"]), ([], 1))
            doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.publish_free({"Q4_K_M": 17})
        self.assertEqual(self.files_of(self.go(upgrade.Upgrade.open(doc["id"]))), ["Q4_K_M"])

    def test_the_file_that_comes_in_the_place_of_one_of_the_disk_is_compared(self):
        """His yes was for a file that somebody else's stands in the way of. The other one stays in the memory, and its original is fetched then."""
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 40}, moe=True, **USED)
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 60}, downloads=500, moe=True)
        self.on_disk(FREE, "Test-Model-7B-heretic-Q8_0.gguf", size=5)
        doc = self.go(self.answer(self.upgraded(quant="Q8_0"), 2))
        self.assertEqual((doc["reference"]["original"], self.site.downloads), (False, []))
        self.assertEqual(rules(doc, "kl"), [upgradelarge.NO_DUEL])
        done = self.go(self.answer(doc, 1))
        self.assertEqual(rules(done, "kl"), [])
        self.assertEqual((done["state"], done["reference"]["original"], self.files_of(done)), ("done", True, ["Q4_K_M"]))
        self.assertIsNotNone(done["duel"])

    def test_a_large_file_of_his_is_not_compared_either(self):
        """That it is slow he is asked when its context is known, and by then its original is here."""
        path = write_model(os.path.join(self.work, "Test-Model-7B-IQ1_S.gguf"), 85.7, moe=True)
        doc = self.upgraded(path)
        self.ask(doc, "large", "Sì, anche se sarà lento")
        self.assertTrue(doc["reference"]["original"])
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["reference"], done["duel"]), ({"path": path, "original": False}, None))
        self.assertNotIn("duel", self.hands.names())

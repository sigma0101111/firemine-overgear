"""Tests of `overgear.strangers`: the engines that are not here, found in what a server on loopback says of a model's repositories. Nothing is asked of the real site."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from datetime import datetime
from unittest import mock

from overgear import cli, hf, prscout, strangers
from tests.overgear.fake_hf import FakeHf

BASE = "maker/Tern-3-9B"
AMD_CARD = """# Tern for Quill
Quill serves it on AMD cards with ROCm: https://github.com/someone/quill, see also https://github.com/someone/notes.

| engine | card | speed |
|---|---|---|
| Quill | RX 7900 XTX | 151.5 tok/s |
| llama.cpp | RX 7900 XTX | 99.0 tok/s |
"""


class ShelfBase(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": held.name})
        patch.start()
        self.addCleanup(patch.stop)
        self.hub, self.this, self.time = FakeHf(), prscout.card("gfx1100"), 1_798_000_000.0
        self.addCleanup(self.hub.close)

    def clock(self) -> float:
        return self.time

    def repo(self, name: str, files, library: str | None = None, card: str | None = None, downloads: int = 1, base: str | None = BASE, modified: str = "2026-12-20T00:00:00.000Z") -> None:
        self.hub.add_repo(name, "a" * 40, {path: b"x" for path in files}, card={"base_model": base} if base else None, downloads=downloads, modified=modified, library=library)
        if card is not None:
            self.hub.cards["/%s/raw/main/README.md" % name] = card

    def quill(self, card: str = AMD_CARD) -> None:
        self.repo("one/Tern-3-9B-quill", ["README.md", "tern.qll"], "Quill", card, 30)
        self.repo("two/Tern-3-9B-Quill-4bit", ["README.md", "tern-4.qll"], "quill", card, 20)

    def look(self, words: str = "Tern 3 9B") -> dict:
        return strangers.look(words, self.this, self.hub.url, self.clock)

    def engines(self, **more) -> dict:
        return {engine["name"]: engine for engine in self.look(**more)["engines"]}


class GroupTest(ShelfBase):
    def test_known_formats_are_no_engine(self):
        self.repo("a/Tern-GGUF", ["tern-Q8_0.gguf", "README.md"], "gguf", "tok/s")
        self.repo("b/Tern", ["model.safetensors", "config.json", ".gitattributes", "LICENSE"], "transformers")
        self.repo("c/Tern-strata", ["pack.strata"], "Strata")
        self.repo("d/Tern-strata", ["pack.strata"])
        self.assertEqual({key: self.look()[key] for key in ("engines", "few", "judged", "listed")}, {"engines": [], "few": [], "judged": [], "listed": 4})

    def test_a_library_that_is_no_known_one_is_an_engine_however_it_is_spelled(self):
        self.quill()
        found = self.engines()
        self.assertEqual(list(found), ["Quill"])
        self.assertEqual(([repo["id"] for repo in found["Quill"]["repos"]], found["Quill"]["endings"], found["Quill"]["downloads"]), (["one/Tern-3-9B-quill", "two/Tern-3-9B-Quill-4bit"], ["qll"], 50))

    def test_a_repository_of_many_formats_is_the_engines_by_its_file(self):
        self.quill()
        self.repo("three/Tern-all", ["GGUF/tern.gguf", "Quill/tern.qll"], "transformers", "", 5)
        self.assertEqual(len(self.engines()["Quill"]["repos"]), 3)

    def test_an_ending_is_an_engine_when_no_known_weights_are_beside_it(self):
        for name in "ab":
            self.repo(name + "/Tern-zed", ["tern.zed", "README.md"], None, "")
            self.repo(name + "/Tern-GGUF", ["tern.gguf", "paper.bib"], "gguf", "")
        self.assertEqual(list(self.engines()), [".zed"])

    def test_one_repository_alone_is_counted_and_not_read(self):
        self.repo("a/Tern-solo", ["t.solo"], "solo", "")
        doc = self.look()
        self.assertEqual((doc["engines"], doc["few"]), ([], ["solo"]))
        self.assertFalse([path for path in self.hub.paths() if "README" in path])

    def test_who_calls_the_model_by_another_name_is_found_by_what_it_was_made_from(self):
        self.hub.by_words = True
        self.repo("a/Tern-3-9B-GGUF", ["t.gguf"], "gguf")
        self.quill()
        self.repo("three/Seabird", ["bird.qll"], "quill", "", 1)
        self.repo("four/Other", ["other.qll"], "quill", "", 1, base="maker/Other")
        self.assertEqual([repo["id"] for repo in self.engines()["Quill"]["repos"]], ["one/Tern-3-9B-quill", "two/Tern-3-9B-Quill-4bit", "three/Seabird"])

    def test_a_judged_engine_is_named_with_its_reason_and_not_read(self):
        for name in "ab":
            self.repo(name + "/Tern-basalt", ["t.basalt"], "basalt", "")
        doc = self.look()
        self.assertEqual((doc["engines"], doc["judged"]), ([], [{"name": "basalt", "repos": 2, **strangers.known()["judged"]["basalt"]}]))
        self.assertIn("NVIDIA cards alone", strangers.markdown(doc))


class CardTest(ShelfBase):
    def test_a_measurement_on_this_card_comes_with_its_line_and_the_source(self):
        self.quill()
        engine = self.engines()["Quill"]
        self.assertEqual((engine["tier"], engine["source"]), (1, "https://github.com/someone/quill"))
        self.assertEqual({line["line"] for line in engine["evidence"]}, {"| Quill | RX 7900 XTX | 151.5 tok/s |"})

    def test_a_line_that_names_another_engine_is_no_word_about_this_one(self):
        self.quill("Fast.\n\n| card | how |\n|---|---|\n| RX 7900 XTX | llama.cpp 99.0 tok/s, or tern.qll |\n")
        engine = self.engines()["Quill"]
        self.assertEqual((engine["tier"], engine["evidence"]), (4, []))

    def test_the_nearest_card_comes_first(self):
        self.quill("150 tok/s on an RTX 5090")
        for name, card in (("wing", "150 tok/s on gfx1151"), ("beak", "For ROCm.")):
            for owner in "ab":
                self.repo("%s/Tern-%s" % (owner, name), ["t." + name], name, card)
        doc = self.look()
        self.assertEqual([(engine["name"], engine["tier"]) for engine in doc["engines"]], [("wing", 2), ("beak", 3), ("Quill", 4)])

    def test_a_processor_of_amd_is_no_card(self):
        self.quill("150 tok/s on 4x RTX PRO 6000 beside an AMD Threadripper PRO 9975WX, an AMD EPYC and an AMD CPU, started with amd_iommu=off")
        self.assertEqual(self.engines()["Quill"]["tier"], 4)

    def test_a_card_that_cannot_be_read_does_not_stop_the_look(self):
        for owner in ("one", "two"):
            self.repo(owner + "/Tern-quill", ["t.qll"], "quill", AMD_CARD)
        read = hf.card_text

        def card_text(repo, *rest):
            if repo == "one/Tern-quill":
                raise hf.HfError("no answer")
            return read(repo, *rest)

        with mock.patch.object(hf, "card_text", card_text):
            engine = self.engines()["quill"]
        self.assertEqual((engine["unread"], engine["tier"]), (["one/Tern-quill"], 1))

    def test_what_a_card_says_cannot_break_out_of_the_report(self):
        self.quill("Quill 150 tok/s on RX 7900 XTX `run` | \x1b[31m <b>\n")
        line = next(line for line in strangers.markdown(self.look()).split("\n") if "150 tok/s" in line)
        self.assertEqual((line.count("`"), "\x1b" in line, "|" in line), (4, False, False))


class CommandTest(ShelfBase):
    def run_cli(self, *argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["strangers", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_the_command_writes_the_report_and_ends_with_the_gate(self):
        self.quill()
        code, out, _ = self.run_cli("Tern 3 9B Q8_0 GGUF", "--gfx", "gfx1100", "--base-url", self.hub.url)
        self.assertEqual(code, 0)
        self.assertIn("Quill: measured on this card; 2 repositories, 50 downloads; https://github.com/someone/quill", out)
        self.assertTrue(out.endswith(strangers.GATE_RULE + "\n"))
        path = out.split("file: ")[1].split("\n")[0]
        with open(path, encoding="utf-8") as stream:
            self.assertIn(strangers.GATE_RULE, stream.read())

    def test_a_question_without_a_model_and_a_site_that_does_not_answer_are_refused(self):
        self.assertEqual(self.run_cli("GGUF", "--gfx", "gfx1100", "--base-url", self.hub.url)[0], 1)
        self.hub.api["/api/models"] = lambda query: (500, {}, {})
        with mock.patch.object(hf.time, "sleep", lambda seconds: None, create=True):
            code, _, err = self.run_cli("Tern", "--gfx", "gfx1100", "--base-url", self.hub.url)
        self.assertEqual((code, os.path.exists(strangers.root())), (1, False), err)

    def test_no_other_site_is_spoken_to(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.main(["strangers", "Tern", "--base-url", "https://example.com"])


class NightTest(ShelfBase):
    def refresh(self, *names) -> list:
        with mock.patch.object(prscout, "machine_card", lambda: self.this):
            return strangers.refresh(list(names), self.hub.url, self.clock)

    def test_a_model_is_looked_for_once_a_week(self):
        self.quill()
        self.assertEqual(self.refresh("Tern-3-9B-Heretic", "Tern 3 9B GGUF"), ["Tern-3-9B: 1 engines that are not here"])
        self.time += 6 * 86400
        self.assertEqual(self.refresh("Tern-3-9B-Heretic"), [])
        self.time += 86400
        self.assertEqual(len(self.refresh("Tern-3-9B-Heretic")), 1)

    def test_without_the_network_the_last_look_stands(self):
        self.quill()
        self.refresh("Tern-3-9B")
        self.time += 8 * 86400
        self.hub.api["/api/models"] = lambda query: (404, {}, {})
        said = self.refresh("Tern-3-9B", "Other-1B")
        self.assertEqual(len(said), 1)
        self.assertIn("the engines of others were not looked for", said[0])
        self.assertIn("Quill (Tern-3-9B)", strangers.for_a_person(["Tern-3-9B"])[0])

    def test_the_page_has_the_engines_for_amd_cards_that_nobody_judged(self):
        self.quill()
        for owner in "ab":
            self.repo(owner + "/Tern-green", ["t.green"], "green", "150 tok/s on an RTX 5090, https://github.com/x/green")
            self.repo(owner + "/Tern-dark", ["t.dark"], "dark", "For ROCm; the source is closed.")
        self.refresh("Tern-3-9B")
        said = strangers.for_a_person(["Tern-3-9B-Heretic", "Unseen-1B"])
        self.assertEqual(said, ["Altri fanno girare i tuoi modelli su schede AMD con motori che qui non ci sono: Quill (Tern-3-9B). Prima di provarne uno serve un controllo di sicurezza del suo codice, e il tuo sì."])
        table = {**strangers.known(), "judged": {"quill": {"date": "2026-12-29", "why": "x"}}}
        with mock.patch.object(strangers, "known", lambda **more: table):
            self.assertEqual(strangers.for_a_person(["Tern-3-9B"]), [])

    def test_a_look_that_cannot_be_read_is_made_again(self):
        self.quill()
        self.refresh("Tern-3-9B")
        path = os.path.join(strangers.root(), "tern39b", strangers.DATA_FILE)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("{")
        self.assertEqual(strangers.for_a_person(["Tern-3-9B"]), [])
        self.assertEqual(len(self.refresh("Tern-3-9B")), 1)


class TableTest(unittest.TestCase):
    def test_the_table_is_sorted_and_each_judged_engine_has_a_day_and_a_reason(self):
        with open(strangers.KNOWN_PATH, encoding="utf-8") as stream:
            table = json.load(stream)
        for name in ("libraries", "endings"):
            self.assertEqual(table["plain"][name], sorted(set(table["plain"][name])))
        for name, entry in table["judged"].items():
            self.assertRegex(entry["date"], r"^\d{4}-\d\d-\d\d$", name)
            self.assertTrue(entry["why"], name)
            self.assertRegex(entry.get("again", "2027-01-01"), r"^\d{4}-\d\d-\d\d$", name)

    def test_a_judgement_holds_until_its_day(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as stream:
            json.dump({"plain": {"libraries": [], "endings": []}, "judged": {"Quill": {"date": "2026-12-29", "why": "no kernel yet", "again": "2027-01-12"}, "ink": {"date": "2026-12-29", "why": "x"}}}, stream)
            stream.flush()
            for day, names in ((datetime(2027, 1, 11, 12), ["ink", "quill"]), (datetime(2027, 1, 12, 12), ["ink"])):
                self.assertEqual(sorted(strangers.known(stream.name, day.timestamp)["judged"]), names)
            self.assertEqual([strangers.put_off(stream.name, day.timestamp) for day in (datetime(2027, 1, 11, 12), datetime(2027, 1, 12, 12))], [[("Quill", "2027-01-12")], []])

    def test_a_broken_table_is_a_refusal(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as stream:
            stream.write("{}")
            stream.flush()
            with self.assertRaises(strangers.StrangersError):
                strangers.known(stream.name)


if __name__ == "__main__":
    unittest.main()

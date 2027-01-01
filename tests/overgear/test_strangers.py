"""Tests of `overgear.strangers`: the engines that are not here, found in what two servers on loopback say of a model: one as Hugging Face, one as GitHub. Nothing is asked of the real sites, and the launcher's registry and
records are a temporary folder's."""

import base64
import contextlib
import io
import json
import os
import re
import tempfile
import unittest
import urllib.parse
import urllib.request
from datetime import datetime
from unittest import mock

from firemine.benchdb import BenchDB
from firemine.registry import Registry
from overgear import cli, hf, prscout, strangers
from tests.overgear.fake_hf import FakeHf
from tests.overgear.test_prscout import FakeGitHub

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
        self.data = os.path.join(held.name, "data")
        kept = {name: value for name, value in os.environ.items() if not name.startswith("FIREMINE_") and name != "GITHUB_TOKEN"}
        patch = mock.patch.dict(os.environ, {**kept, "XDG_CACHE_HOME": held.name, "XDG_CONFIG_HOME": held.name, "XDG_STATE_HOME": held.name, "FIREMINE_DATA_DIR": self.data}, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.hub, self.github, self.this, self.time = FakeHf(), FakeGitHub(), prscout.card("gfx1100"), 1_798_000_000.0
        self.addCleanup(self.hub.close)
        self.addCleanup(self.github.close)
        self.github.remaining = {"core": 1000, "search": 1000}
        self.texts, self.sources = [], []  # what GitHub has: issues and pull requests, and repositories
        self.github.routes.update({"/search/issues": self.searched(self.texts, ("title", "body")), "/search/repositories": self.searched(self.sources, ("description", "page"))})
        real_open = urllib.request.OpenerDirector.open

        def only_loopback(opener, request, *rest, **more):
            url = request if isinstance(request, str) else request.full_url
            self.assertTrue(url.startswith("http://127.0.0.1:"), "a test would have asked " + url)
            return real_open(opener, request, *rest, **more)

        patch = mock.patch.object(urllib.request.OpenerDirector, "open", only_loopback)
        patch.start()
        self.addCleanup(patch.stop)

    def clock(self) -> float:
        return self.time

    @staticmethod
    def searched(items: list, fields: tuple):
        """The answer of GitHub's search: the `items` with every quoted word of the query in one of their `fields`, a hyphen and a space being the same there."""
        def answer(query, headers):
            words = [word.lower().replace("-", " ") for word in re.findall('"([^"]+)"', query["q"][0])]
            found = [item for item in items if all(word in " ".join(item[field] for field in fields).lower().replace("-", " ") for word in words)]
            return 200, {}, {"total_count": len(found), "items": found}
        return answer

    def said(self, repository: str, body: str, title: str = "Tern-3-9B on an RX 7900 XTX (gfx1100)", kind: str = "issues") -> None:
        """Somebody writes an issue (`kind` `pull` for a pull request) in a repository of GitHub."""
        number = len(self.texts) + 1
        self.texts.append({"number": number, "title": title, "body": body, "html_url": "https://github.com/%s/%s/%d" % (repository, kind, number), "updated_at": "2026-12-30T00:00:00Z",
                           "repository_url": "https://api.github.com/repos/" + repository, "user": {"login": "somebody"}})

    def source(self, repository: str, description: str = "An engine.", page: str = "", language: str = "C++", stars: int = 1) -> None:
        """A repository of GitHub with its first `page`."""
        item = {"full_name": repository, "fork": False, "default_branch": "main", "description": description, "language": language, "stargazers_count": stars, "pushed_at": "2026-12-31T00:00:00Z", "page": page}
        self.sources.append(item)
        self.github.routes.update({"/repos/" + repository: item, "/repos/%s/readme" % repository: {"content": base64.b64encode(page.encode()).decode(), "encoding": "base64"}})

    def measured(self, tok_s: float = 100.0, name: str = "Tern-3-9B-Heretic", gfx: str = "gfx1100", at: float = 1_797_900_000.0, **launch) -> None:
        """The launcher has the model and its calibration measured it."""
        path = os.path.join(self.data, name + "-Q4_K_M.gguf")
        if not any(entry["id"] == name for entry in Registry(self.data).list()):
            Registry(self.data).add({"id": name, "name": name, "path": path, "files": [path], "arch": "tern3"})
        BenchDB(self.data).add({"id": "q%s" % at, "created_at": at, "model_id": name, "engine": "llama-vulkan", "suite": "quick", "hardware_key": "%s|cpu" % gfx, "hardware": {"ram_total_mib": 61000},
                                "launch": {"options": {"max_context": 131072, "drafter": "mtp"}, **launch}, "summary": {"decode_tok_s": {"median": tok_s}}})

    def repo(self, name: str, files, library: str | None = None, card: str | None = None, downloads: int = 1, base: str | None = BASE, modified: str = "2026-12-20T00:00:00.000Z") -> None:
        self.hub.add_repo(name, "a" * 40, {path: b"x" for path in files}, card={"base_model": base} if base else None, downloads=downloads, modified=modified, library=library)
        if card is not None:
            self.hub.cards["/%s/raw/main/README.md" % name] = card

    def quill(self, card: str = AMD_CARD) -> None:
        self.repo("one/Tern-3-9B-quill", ["README.md", "tern.qll"], "Quill", card, 30)
        self.repo("two/Tern-3-9B-Quill-4bit", ["README.md", "tern-4.qll"], "quill", card, 20)

    def look(self, words: str = "Tern 3 9B") -> dict:
        return strangers.look(words, self.this, self.hub.url, self.clock, self.github.url)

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
        lines = [line for line in strangers.markdown(self.look()).split("\n") if "150 tok/s" in line]
        self.assertEqual([(line.count("`"), "\x1b" in line, "|" in line) for line in lines], [(2, False, False), (4, False, False), (4, False, False)])


class GitHubTest(ShelfBase):
    def names(self) -> list:
        return [engine["name"] for engine in self.look()["engines"]]

    def test_an_engine_that_reads_ordinary_files_is_found_by_what_people_measured(self):
        self.said("fast/Kiln", "64 GB of RAM, UD-Q4_K_XL, context 131,072, with MTP\n\n- writes 225 tok/s\n- reads 5,000 tok/s\n")
        self.said("fast/Kiln", "decode 180 tok/s", kind="pull")
        self.source("fast/Kiln", "Models on one Radeon card.", "# Kiln\n\nTern-3-9B on an RX 7900 XTX writes 237 tok/s.\n", "Rust", 265)
        doc = self.look()
        [engine] = doc["engines"]
        self.assertEqual((engine["name"], engine["tier"], engine["source"], engine["stars"], engine["texts"], engine["repos"], engine["unread"]), ("Kiln", 1, "https://github.com/fast/Kiln", 265, 3, [], []))
        self.assertEqual([(line["tok_s"], line["url"].partition("fast/")[2]) for line in engine["evidence"]], [(237.0, "Kiln"), (225.0, "Kiln/issues/1"), (180.0, "Kiln/pull/2")])
        self.assertEqual({key: engine["evidence"][1][key] for key in ("scope", "card", "file", "ram_gb", "context", "drafts", "date")},
                         {"scope": "this-card", "card": "RX 7900 XTX", "file": "UD-Q4_K_XL", "ram_gb": 64, "context": 131072, "drafts": "MTP", "date": "2026-12-30T00:00:00Z"})
        self.assertEqual(doc["github"], {"searches": 4, "repositories": 1, "others": []})
        said = strangers.markdown(doc)
        for part in ("## Kiln: measured on this card", "writes 237.0 tok/s (RX 7900 XTX)", "`fast/Kiln/issues/1` says (this-card): `- writes 225 tok/s`", "265 stars", "1 of GitHub"):
            self.assertIn(part, said)

    def test_the_searches_name_the_card_every_name_of_the_model_and_a_speed_and_nothing_of_the_owner(self):
        for owner in "abc":
            self.repo(owner + "/Seabird-9B", ["bird.gguf"], "gguf")
        self.look()
        asked = [(urllib.parse.urlsplit(path).path, urllib.parse.parse_qs(urllib.parse.urlsplit(path).query)["q"][0]) for path in self.github.paths()]
        self.assertEqual(asked, [pair for name in ("seabird 9b", "Tern 3 9B") for card in ("gfx1100", "7900 XTX")
                                 for pair in (("/search/issues", '"%s" "%s" "tok/s"' % (name, card)), ("/search/repositories", '"%s" "%s" in:readme,description' % (name, card)))])
        self.assertEqual({headers["user-agent"] for _, headers in self.github.requests}, {prscout.USER_AGENT})
        self.assertFalse([headers for _, headers in self.github.requests if "authorization" in headers])

    def test_the_engines_that_are_here_the_known_and_this_project_are_left_out(self):
        for repository in ("Niko1221/Strata", "ggml-org/llama.cpp", "somebody/vLLM", "sigma0101111/firemine-overgear"):
            self.said(repository, "decode 150 tok/s")
            self.source(repository)
        doc = self.look()
        self.assertEqual((doc["engines"], doc["github"]["repositories"], doc["judged"]), ([], 0, []))

    def test_a_judged_one_is_named_with_its_reason_and_not_read(self):
        self.said("dntwaritag/LocalMaxxer", "decode 400 tok/s")
        self.source("dntwaritag/LocalMaxxer")
        doc = self.look()
        self.assertEqual((doc["engines"], doc["judged"]), ([], [{"name": "LocalMaxxer", "repos": 1, **strangers.known()["judged"]["localmaxxer"]}]))
        self.assertFalse([path for path in self.github.paths() if path.startswith("/repos/")])

    def test_what_is_no_engine_or_says_no_speed_is_named_and_no_more(self):
        self.said("a/awesome-cards", "decode 150 tok/s")
        self.source("a/awesome-cards", "A curated list.")
        self.said("b/pages", "decode 150 tok/s")
        self.source("b/pages", language="TypeScript")
        self.said("c/Mute", "It stops after one word, with no tok/s to tell.")
        self.source("c/Mute")
        self.said("d/Other", "Qwen4-35B-A3B: decode 150 tok/s")
        doc = self.look()
        self.assertEqual((doc["engines"], sorted(doc["github"]["others"])), ([], ["a/awesome-cards", "b/pages", "c/Mute", "d/Other"]))
        self.assertIn("are no engine or say no speed that could be read: ", strangers.markdown(doc))

    def test_a_line_about_an_engine_that_is_here_is_no_word_about_this_one(self):
        self.source("fast/Kiln", page="Tern-3-9B on an RX 7900 XTX\n\n- llama.cpp: decode 99 tok/s\n- Kiln: decode 150 tok/s\n")
        self.assertEqual([engine["best"]["tok_s"] for engine in self.look()["engines"]], [150.0])

    def test_one_engine_on_both_sites_is_one_and_two_with_the_same_name_are_two(self):
        self.quill()
        self.said("someone/quill", "decode 160 tok/s")
        self.source("someone/quill", stars=7)
        for owner, speed in (("one", 120), ("two", 110)):
            self.said(owner + "/Kiln", "decode %d tok/s" % speed)
            self.source(owner + "/Kiln")
        doc = self.look()
        self.assertEqual([(engine["name"], engine["best"]["tok_s"]) for engine in doc["engines"]], [("Quill", 160.0), ("one/Kiln", 120.0), ("two/Kiln", 110.0)])
        self.assertEqual((len(doc["engines"][0]["repos"]), doc["engines"][0]["texts"], doc["engines"][0]["stars"], len(doc["engines"][0]["evidence"])), (2, 3, 7, 3))

    def test_the_first_pages_of_those_with_most_texts_and_of_those_for_this_card_are_read(self):
        for at in range(strangers.PAGES_READ):
            self.source("big/Engine%d" % at, "Runs everything.", "Tern 3 9B, RX 7900 XTX", stars=100 + at)
        self.source("small/Ember", "For the RX 7900 XTX", "Tern 3 9B: decode 130 tok/s on the RX 7900 XTX", stars=1)
        self.said("spoken/Anvil", "decode 140 tok/s")
        self.source("spoken/Anvil", stars=0)
        self.assertEqual(self.names(), ["Anvil", "Ember"])
        read = [path for path in self.github.paths() if path.endswith("/readme")]
        self.assertEqual((read[:2], len(read)), (["/repos/spoken/Anvil/readme", "/repos/small/Ember/readme"], strangers.PAGES_READ))

    def test_the_limit_of_the_searches_is_waited_for(self):
        self.github.remaining["search"], self.github.reset, slept = 1, int(self.time) + 40, []

        def sleep(seconds):
            slept.append(seconds)
            self.time += seconds
            self.github.remaining["search"], self.github.reset = 10, int(self.time) + 60

        self.said("fast/Kiln", "decode 150 tok/s")
        self.source("fast/Kiln")
        with mock.patch.object(prscout.time, "sleep", sleep):
            self.assertEqual(self.names(), ["Kiln"])
        self.assertEqual(slept, [41.0])

    def test_a_page_that_cannot_be_asked_for_is_told(self):
        self.said("fast/Kiln", "decode 150 tok/s")
        self.source("fast/Kiln")
        self.said("slow/Ember", "decode 110 tok/s")
        self.source("slow/Ember", stars=3)
        self.github.remaining["core"], self.github.reset = prscout.CORE_FLOOR + 1, int(self.time) + 3000  # one request, and the limit's floor
        doc = self.look()
        self.assertEqual([(engine["name"], engine["best"]["tok_s"], engine["stars"], engine["unread"]) for engine in doc["engines"]], [("Kiln", 150.0, 1, ["fast/Kiln"]), ("Ember", 110.0, None, ["slow/Ember"])])
        self.assertIn("- not read: slow/Ember", strangers.markdown(doc))

    def test_a_search_that_is_refused_writes_nothing(self):
        self.look()
        before = os.stat(os.path.join(strangers.root(), "tern39b", strangers.DATA_FILE)).st_mtime_ns
        for answer in (lambda query, headers: (422, {}, {"message": "Validation Failed"}), lambda query, headers: (500, {}, {})):
            self.time += 2 * prscout.DAY_S
            self.github.routes["/search/issues"] = answer
            with self.assertRaisesRegex(strangers.StrangersError, "^GitHub was not searched for \"Tern 3 9B\" \"gfx1100\" \"tok/s\": "):
                self.look()
        self.assertEqual(os.stat(os.path.join(strangers.root(), "tern39b", strangers.DATA_FILE)).st_mtime_ns, before)


class OursTest(ShelfBase):
    """The fastest stranger beside what the launcher measured here."""

    def setUp(self):
        super().setUp()
        self.said("fast/Kiln", "64 GB of RAM, context 131,072, drafts on: writes 150 tok/s")
        self.source("fast/Kiln")

    def test_the_fastest_stands_in_one_row_beside_ours(self):
        self.measured(100.0)
        doc = self.look()
        self.assertEqual((doc["best"]["engine"], doc["best"]["tok_s"], doc["best"]["url"]), ("Kiln", 150.0, "https://github.com/fast/Kiln/issues/1"))
        self.assertEqual(doc["ours"], {"tok_s": 100.0, "engine": "llama-vulkan", "model": "Tern-3-9B-Heretic", "card": "gfx1100", "file": "Q4_K_M", "ram_gb": 64, "context": 131072, "drafts": "mtp", "date": "2026-12-22"})
        said = strangers.markdown(doc)
        self.assertIn("| [Kiln](https://github.com/fast/Kiln/issues/1) | 150.0 | RX 7900 XTX | not said | 64 | 131072 | yes |\n| ours, llama-vulkan | 100.0 | gfx1100 | Q4_K_M | 64 | 131072 | mtp |\n\n1.50 times ours.", said)
        self.assertIn("  the fastest beside ours: Kiln writes 150.0 tok/s (RX 7900 XTX, 64 GB of RAM, context 131,072, drafts); here llama-vulkan writes 100.0 (gfx1100, Q4_K_M, 64 GB of RAM, context 131,072, "
                      "drafts: mtp): 1.50 times ours\n", strangers.summary(doc))

    def test_ours_is_the_newest_record_of_this_card_and_of_the_start_that_is_installed(self):
        self.measured(90.0)
        self.measured(110.0, at=1_797_950_000.0)
        self.measured(500.0, at=1_797_960_000.0, gfx="gfx1201")
        self.measured(600.0, at=1_797_970_000.0, start={"options": {}})
        self.measured(700.0, "Other-1B", at=1_797_980_000.0)
        self.assertEqual(self.look()["ours"]["tok_s"], 110.0)

    def test_without_a_record_the_row_is_the_strangers_alone(self):
        doc = self.look()
        self.assertIsNone(doc["ours"])
        self.assertIn("here nothing is measured", strangers.summary(doc))
        self.assertNotIn("times ours", strangers.markdown(doc))

    def test_a_figure_of_another_card_is_told_and_not_compared(self):
        self.texts.clear()
        self.said("fast/Kiln", "gfx1151 writes 150 tok/s\n\nNobody tried it on gfx1100.", "Tern-3-9B")
        self.measured(50.0)
        doc = self.look()
        self.assertEqual((doc["best"]["scope"], doc["best"]["tok_s"], "times ours" in strangers.markdown(doc)), ("same-family", 150.0, False))


class CommandTest(ShelfBase):
    def run_cli(self, *argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(["strangers", *argv])
        return code, out.getvalue(), err.getvalue()

    def test_the_command_writes_the_report_and_ends_with_the_gate(self):
        self.quill()
        code, out, _ = self.run_cli("Tern 3 9B Q8_0 GGUF", "--gfx", "gfx1100", "--base-url", self.hub.url, "--github-url", self.github.url)
        self.assertEqual(code, 0)
        self.assertIn("Quill: measured on this card; 2 repositories, 50 downloads; https://github.com/someone/quill", out)
        self.assertTrue(out.endswith(strangers.GATE_RULE + "\n"))
        path = out.split("file: ")[1].split("\n")[0]
        with open(path, encoding="utf-8") as stream:
            self.assertIn(strangers.GATE_RULE, stream.read())

    def test_a_question_without_a_model_and_a_site_that_does_not_answer_are_refused(self):
        self.assertEqual(self.run_cli("GGUF", "--gfx", "gfx1100", "--base-url", self.hub.url, "--github-url", self.github.url)[0], 1)
        self.hub.api["/api/models"] = lambda query: (500, {}, {})
        with mock.patch.object(hf.time, "sleep", lambda seconds: None, create=True):
            code, _, err = self.run_cli("Tern", "--gfx", "gfx1100", "--base-url", self.hub.url, "--github-url", self.github.url)
        self.assertEqual((code, os.path.exists(strangers.root())), (1, False), err)

    def test_no_other_site_is_spoken_to(self):
        for option in ("--base-url", "--github-url"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                cli.main(["strangers", "Tern", option, "https://example.com"])


class NightTest(ShelfBase):
    OTHERS = "Altri fanno girare i tuoi modelli su schede AMD con motori che qui non ci sono: %s. Prima di provarne uno serve un controllo di sicurezza del suo codice, e il tuo sì."
    LEAD = {"name": "Kiln", "date": "2027-01-01", "source": "https://github.com/fast/Kiln", "why": "a reader wrote of it", "italian": "È fatto per la tua scheda."}

    def setUp(self):
        super().setUp()
        self.table = {**strangers.known(), "judged": {}, "leads": {}}
        patch = mock.patch.object(strangers, "known", lambda **more: self.table)
        patch.start()
        self.addCleanup(patch.stop)

    def refresh(self, *names) -> list:
        with mock.patch.object(prscout, "machine_card", lambda: self.this):
            return strangers.refresh(list(names), self.hub.url, self.clock, self.github.url)

    def test_a_model_is_looked_for_once_a_week(self):
        self.quill()
        self.assertEqual(self.refresh("Tern-3-9B-Heretic", "Tern 3 9B GGUF"), ["Tern-3-9B: 1 engines that are not here; Quill writes 151.5 tok/s (RX 7900 XTX); here nothing is measured"])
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
        self.assertEqual(strangers.for_a_person(["Tern-3-9B-Heretic", "Unseen-1B"]), [self.OTHERS % "Quill (Tern-3-9B)"])
        self.table["judged"] = {"quill": {"date": "2026-12-29", "why": "x"}}
        self.assertEqual(strangers.for_a_person(["Tern-3-9B"]), [])

    def test_a_search_on_github_that_fails_leaves_the_last_look_too(self):
        self.quill()
        self.refresh("Tern-3-9B")
        self.time += 8 * 86400
        self.github.close()
        [said] = self.refresh("Tern-3-9B")
        self.assertIn("the engines of others were not looked for: GitHub was not searched for", said)
        self.assertEqual(strangers.for_a_person(["Tern-3-9B"]), [self.OTHERS % "Quill (Tern-3-9B)"])
        self.github = FakeGitHub()  # what the clean-up closes

    def test_the_first_sentence_is_the_stranger_that_is_far_faster_than_we_are(self):
        self.quill()
        self.said("fast/Kiln", "64 GB of RAM, context 131,072: writes 225 tok/s")
        self.source("fast/Kiln")
        self.measured(100.0)
        self.refresh("Tern-3-9B")
        self.table["leads"] = {"kiln": self.LEAD}
        first, others = strangers.for_a_person(["Tern-3-9B-Heretic"])  # what is written of the lead goes with it: one sentence for each engine
        self.assertEqual(first, "Un motore di altri è molto più veloce del nostro: Kiln. Con Tern-3-9B-Heretic scrive 225 token al secondo contro 100, 2,2 volte tanto (la sua prova: RX 7900 XTX, RAM 64 GB, contesto 131.072; la nostra: "
                                "Q4_K_M, RAM 64 GB, contesto 131.072, con le bozze; lo dice https://github.com/fast/Kiln/issues/1). Sono parole di altri, con testi loro: va guardato prima di lavorare ancora sul nostro. È fatto per la tua scheda.")
        self.assertEqual(others, self.OTHERS % "Quill (Tern-3-9B)")
        self.table.update(judged={"kiln": {"date": "2027-01-02", "why": "x"}}, leads={})  # then the next one, Quill with 151.5
        [first] = strangers.for_a_person(["Tern-3-9B"])
        self.assertTrue(first.startswith("Un motore di altri è molto più veloce del nostro: Quill. Con Tern-3-9B-Heretic scrive 152 token al secondo contro 100, 1,5 volte"))

    def test_an_engine_that_is_faster_with_two_models_has_one_sentence_the_larger_difference_first(self):
        for name, ours, title in (("Tern-3-9B-Heretic", 150.0, "Tern-3-9B on gfx1100"), ("Wren-2-4B-Heretic", 100.0, "Wren-2-4B on gfx1100")):
            self.said("fast/Kiln", "writes 225 tok/s", title)
            self.measured(ours, name)
        self.source("fast/Kiln")
        self.refresh("Tern-3-9B-Heretic", "Wren-2-4B-Heretic")
        [said] = strangers.for_a_person(["Tern-3-9B-Heretic", "Wren-2-4B-Heretic"])
        self.assertRegex(said, r"^Un motore di altri è molto più veloce del nostro: Kiln\. Con Wren-2-4B-Heretic scrive 225 .* 2,2 volte .*/issues/2\)\. Con Tern-3-9B-Heretic scrive 225 .* 1,5 volte .*/issues/1\)\. Sono parole di altri")

    def test_below_the_threshold_it_is_no_first_sentence_and_ours_is_what_is_measured_now(self):
        self.quill()
        self.measured(151.5 / strangers.WORTH + 0.1)
        self.refresh("Tern-3-9B")
        self.assertEqual(strangers.for_a_person(["Tern-3-9B"]), [self.OTHERS % "Quill (Tern-3-9B)"])
        self.measured(151.5 / strangers.WORTH - 0.1, at=1_797_950_000.0)
        [said] = strangers.for_a_person(["Tern-3-9B"])
        self.assertIn("molto più veloce del nostro: Quill.", said)

    def test_a_lead_is_on_every_page_until_it_is_judged(self):
        self.table["leads"] = {"kiln": self.LEAD}
        for day in range(3):
            self.time += 86400
            self.assertEqual(strangers.for_a_person([], self.clock), ["Un motore segnato e non ancora giudicato: Kiln (https://github.com/fast/Kiln). È fatto per la tua scheda."])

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
        for name in ("libraries", "endings", "repositories"):
            self.assertEqual(table["plain"][name], sorted(set(table["plain"][name])))
        for name, entry in table["judged"].items():
            self.assertRegex(entry["date"], r"^\d{4}-\d\d-\d\d$", name)
            self.assertTrue(entry["why"], name)
            self.assertRegex(entry.get("again", "2027-01-01"), r"^\d{4}-\d\d-\d\d$", name)
        for name, entry in table["leads"].items():
            self.assertEqual(sorted(entry), ["date", "italian", "source", "why"], name)
            self.assertRegex(entry["date"], r"^\d{4}-\d\d-\d\d$", name)
            self.assertRegex(entry["source"], "^https://", name)
            self.assertNotIn(name.lower(), table["judged"], "one that is judged is no lead any more")

    def test_a_judgement_holds_until_its_day(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as stream:
            lead = {"date": "2026-12-29", "source": "https://github.com/a/quill", "why": "x", "italian": "y"}
            json.dump({"plain": {"libraries": [], "endings": [], "repositories": ["A/B"]}, "judged": {"Quill": {"date": "2026-12-29", "why": "no kernel yet", "again": "2027-01-12"}, "ink": {"date": "2026-12-29", "why": "x"}},
                       "leads": {"Quill": lead}}, stream)
            stream.flush()
            for day, names, leads in ((datetime(2027, 1, 11, 12), ["ink", "quill"], {}), (datetime(2027, 1, 12, 12), ["ink"], {"quill": {"name": "Quill", **lead}})):
                table = strangers.known(stream.name, day.timestamp)
                self.assertEqual((sorted(table["judged"]), table["leads"], table["repositories"]), (names, leads, {"a/b"}))
            self.assertEqual([strangers.put_off(stream.name, day.timestamp) for day in (datetime(2027, 1, 11, 12), datetime(2027, 1, 12, 12))], [[("Quill", "2027-01-12")], []])

    def test_a_broken_table_is_a_refusal(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json") as stream:
            stream.write("{}")
            stream.flush()
            with self.assertRaises(strangers.StrangersError):
                strangers.known(stream.name)


if __name__ == "__main__":
    unittest.main()

"""Tests of `find` and `fetch`: a model's published GGUF files from its name, and their checked download.

Nothing leaves the machine: huggingface.co is the fake of `fake_hf.py` on loopback, the lab and the models directory are temporary directories, the machine's VRAM
and RAM are numbers a test gives. The files a test publishes are a few bytes; their sizes are what the tests of the fit and of the report give by hand.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import tempfile
import unittest
import urllib.parse
from collections import namedtuple
from unittest import mock

from firemine import classify, config as firemine_config
from overgear import campaign, choose, cli, find, hf, jobs, paths
from tests.launcher import fixtures

from .documents import section
from .fake_hf import FakeHf

GIB = 2**30
SHA_A, SHA_B, SHA_C = "a" * 40, "b" * 40, "c" * 40
DISK = namedtuple("DiskUsage", "total used free")
NAME = "f1"


def blob(text: str) -> bytes:
    return text.encode() * 10  # 10 times the text: a few bytes, and a different content for a different text


def entry(path: str, size: int = 1) -> dict:
    return {"path": path, "size": size, "sha256": None}


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def slurp_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def read_json(path: str):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class GroupTest(unittest.TestCase):
    def test_group_sums_the_parts_and_leaves_out_an_incomplete_quant(self):
        found = find.group([
            {"path": "m-Q8_0-00002-of-00002.gguf", "size": 30, "sha256": None},
            {"path": "m-Q8_0-00001-of-00002.gguf", "size": 70, "sha256": None},
            {"path": "BF16/m-BF16-00001-of-00003.gguf", "size": 90, "sha256": None},
            {"path": "BF16/m-BF16-00003-of-00003.gguf", "size": 90, "sha256": None},
            {"path": "m-Q4_K_M.gguf", "size": 25, "sha256": None},
            {"path": "mmproj-m-F16.gguf", "size": 5, "sha256": None},
            {"path": "m-imatrix.gguf", "size": 4, "sha256": None},
            {"path": "README.md", "size": 3, "sha256": None},
            {"path": "config.json", "size": 3, "sha256": None}])
        self.assertEqual(found["quants"], {"Q8_0": {"parts": ["m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf"], "size": 100},
                                           "Q4_K_M": {"parts": ["m-Q4_K_M.gguf"], "size": 25}})
        self.assertEqual(list(found["quants"]), ["Q8_0", "Q4_K_M"])  # the largest first
        self.assertEqual(found["incomplete"], ["BF16"])
        self.assertEqual(found["mmproj"], ["mmproj-m-F16.gguf"])
        self.assertEqual(found["other"], ["m-imatrix.gguf"])

    def test_an_mmproj_is_never_a_quantization(self):
        found = find.group([entry("mmproj-m-F16.gguf"), entry("m-mmproj-Q8_0.gguf"), entry("m-Q8_0.gguf")])
        self.assertEqual(list(found["quants"]), ["Q8_0"])
        self.assertEqual(found["mmproj"], ["m-mmproj-Q8_0.gguf", "mmproj-m-F16.gguf"])

    def test_parts_of_different_totals_or_a_repeated_part_are_not_a_whole_quant(self):
        found = find.group([entry("a-Q8_0-00001-of-00002.gguf"), entry("a-Q8_0-00002-of-00003.gguf"),
                            entry("a-Q4_0-00001-of-00002.gguf"), entry("a-Q4_0-00001-of-00002.GGUF"),
                            entry("a-Q5_0.gguf"), entry("a-Q5_0-00001-of-00002.gguf"), entry("a-Q5_0-00002-of-00002.gguf")])
        self.assertEqual(found["quants"], {})
        self.assertEqual(found["incomplete"], ["Q4_0", "Q5_0", "Q8_0"])

    def test_two_files_with_one_word_in_one_repository_are_two_quantizations_and_neither_is_incomplete(self):
        """`Model-Q4_0.gguf` and `Model-Q4_0_4_4.gguf` both read `Q4_0`, and so do `m-Q8_0.gguf` and `Q8_0/m-Q8_0.gguf`: both used to be 'incomplete: a part is not published'
        (the real danil-van/NemoChonk-Nano-95B-A7B-MC-GGUF MXFP4 is listed so)."""
        found = find.group([entry("Model-Q4_0.gguf", 5), entry("Model-Q4_0_4_4.gguf", 4), entry("m-Q8_0.gguf", 9), entry("Q8_0/m-Q8_0.gguf", 8)])
        self.assertEqual(found["quants"], {"Q8_0": {"parts": ["m-Q8_0.gguf"], "size": 9}, "Q8_0 (Q8_0/m-Q8_0.gguf)": {"parts": ["Q8_0/m-Q8_0.gguf"], "size": 8},
                                           "Q4_0": {"parts": ["Model-Q4_0.gguf"], "size": 5}, "Q4_0 (Model-Q4_0_4_4.gguf)": {"parts": ["Model-Q4_0_4_4.gguf"], "size": 4}})
        self.assertEqual(found["incomplete"], [])

    def test_an_incomplete_copy_of_a_word_does_not_hide_the_whole_one(self):
        found = find.group([entry("a-Q4_0-00001-of-00002.gguf", 3), entry("a-Q4_0-00002-of-00002.gguf", 3), entry("b/a-Q4_0-00001-of-00002.gguf", 3)])
        self.assertEqual(list(found["quants"]), ["Q4_0"])
        self.assertEqual(found["quants"]["Q4_0"]["parts"], ["a-Q4_0-00001-of-00002.gguf", "a-Q4_0-00002-of-00002.gguf"])
        self.assertEqual(found["incomplete"], ["Q4_0 (b/a-Q4_0-00001-of-00002.gguf)"])

    def test_a_name_with_two_different_words_is_not_offered_as_either(self):
        """The real `nano` find offered these two files as `BF16` and `Q8_0` and as the `reference` of their repositories."""
        found = find.group([entry("NemoChonk-Nano-95B-A7B-3MPER0RR-Abliterated-BF16-MXFP4-00001-of-00002.gguf", 30), entry("NemoChonk-Nano-95B-A7B-3MPER0RR-Abliterated-BF16-MXFP4-00002-of-00002.gguf", 30),
                            entry("NemoChonk-Nano-95B-A7B-Uncensored-Q8_0_ROCMFPX-MXFP4.gguf", 55), entry("m-Q4_K_M.gguf", 5)])
        self.assertEqual(list(found["quants"]), ["Q4_K_M"])
        self.assertEqual(found["incomplete"], [])
        self.assertEqual(found["other"], ["NemoChonk-Nano-95B-A7B-3MPER0RR-Abliterated-BF16-MXFP4-00001-of-00002.gguf", "NemoChonk-Nano-95B-A7B-3MPER0RR-Abliterated-BF16-MXFP4-00002-of-00002.gguf",
                                          "NemoChonk-Nano-95B-A7B-Uncensored-Q8_0_ROCMFPX-MXFP4.gguf"])

    def test_a_file_with_no_size_counts_as_zero_bytes(self):
        self.assertEqual(find.group([{"path": "m-Q8_0.gguf", "size": None, "sha256": None}])["quants"]["Q8_0"]["size"], 0)


class FitTest(unittest.TestCase):
    def test_what_only_the_disk_holds_is_called_so(self):
        vram, ram = 24 * GIB, 60 * GIB
        self.assertEqual(find.fit(vram - 2 * GIB, vram, ram), "card")
        self.assertEqual(find.fit(vram - 2 * GIB + 1, vram, ram), "card+ram")
        self.assertEqual(find.fit(vram + ram - 16 * GIB, vram, ram), "card+ram")
        self.assertEqual(find.fit(vram + ram - 16 * GIB + 1, vram, ram), "disk")

    def test_a_card_too_small_for_its_headroom_fits_nothing_on_the_card(self):
        self.assertEqual(find.fit(1, 2 * GIB - 1, 40 * GIB), "card+ram")


class AbliteratedTest(unittest.TestCase):
    def test_abliterated_or_heretic_in_the_id_a_tag_or_the_cards_tags(self):
        self.assertTrue(find.is_abliterated("a/Qwen-heretic-GGUF", [], {}))
        self.assertTrue(find.is_abliterated("a/Qwen-ABLITERATED-GGUF", [], {}))
        self.assertTrue(find.is_abliterated("a/Qwen-GGUF", ["gguf", "Abliterated"], {}))
        self.assertTrue(find.is_abliterated("a/Qwen-GGUF", ["gguf"], {"tags": ["text", "heretic"]}))
        for word in ("Uncensored", "OBLITERATED", "heresy"):  # publishers call it so too: in the id, for a tag of these says what the answers can be about
            self.assertTrue(find.is_abliterated("a/Qwen-%s-GGUF" % word, [], {}), word)
            self.assertFalse(find.is_abliterated("a/Qwen-GGUF", [word], {"tags": [word]}), word)
        self.assertFalse(find.is_abliterated("a/Qwen-GGUF", ["gguf", "qwen"], {"tags": ["text"], "license": "apache-2.0"}))
        self.assertFalse(find.is_abliterated("a/Qwen-GGUF", [], {"tags": "heretic"}))  # a card whose tags are not a list says nothing
        self.assertFalse(find.is_abliterated("a/Qwen-GGUF", None, None))


class FindBase(unittest.TestCase):
    """The fake Hugging Face, a temporary lab and models directory, and a machine of 24 GiB of VRAM and 60 GiB of RAM."""

    def setUp(self):
        self.fake = FakeHf()
        self.addCleanup(self.fake.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = tmp.name
        self.lab = os.path.join(self.tmp, "lab")
        self.models = os.path.join(self.tmp, "models")
        self.config = {"models_dir": self.models, "rocm_path": "/opt/rocm", "gpu": 0}
        self.machine = (24 * GIB, 60 * GIB)
        for patch in (mock.patch.object(paths, "lab_root", return_value=self.lab),
                      mock.patch.object(hf, "FREE_FLOOR_BYTES", 0),  # the disk of the test machine has less than the floor free; the tests of the floor give their own
                      mock.patch.object(hf, "_sleep"),  # a download that broke off is resumed after a pause, which a test does not wait for
                      mock.patch.object(find, "machine_bytes", side_effect=lambda config: self.machine),
                      mock.patch.object(firemine_config, "load", side_effect=lambda *args, **kwargs: self.config)):
            patch.start()
            self.addCleanup(patch.stop)

    def dossier(self, *parts: str) -> str:
        return os.path.join(self.lab, find.FINDS_DIR, NAME, *parts)

    def find(self, query: str = "qwen", limit: int = 8, name: str = NAME, **more) -> dict:
        return find.find(name, query, limit, self.config, base_url=self.fake.url, **more)

    def fetch(self, repo: str, quant: str, mmproj: bool = False, notes: list | None = None) -> list:
        return find.fetch(NAME, repo, quant, mmproj, self.config, base_url=self.fake.url, note=(notes if notes is not None else []).append)

    def resolve_paths(self) -> list:
        return [path for path in self.fake.paths() if "/resolve/" in path and not path.startswith("/cdn/")]


class FindTest(FindBase):
    def test_find_lists_abliterated_repositories_first(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"Qwen-Q8_0.gguf": blob("q8"), "Qwen-BF16.gguf": blob("bf16bf16"), "README.md": b"card"}, downloads=900)
        self.fake.add_repo("b/Qwen-heretic-GGUF", SHA_B, {"Qwen-heretic-Q4_K_M.gguf": blob("q4")}, tags=["heretic"], downloads=5)
        found = self.find()
        self.assertEqual([repo["id"] for repo in found["repos"]], ["b/Qwen-heretic-GGUF", "a/Qwen-GGUF"])
        self.assertEqual([repo["abliterated"] for repo in found["repos"]], [True, False])
        self.assertEqual([repo["sha"] for repo in found["repos"]], [SHA_B, SHA_A])  # each repository's commit is pinned
        self.assertEqual([repo["downloads"] for repo in found["repos"]], [5, 900])
        self.assertEqual(found["query"], "qwen")
        self.assertRegex(found["written"], r"^\d{4}-\d\d-\d\dT")
        self.assertEqual(read_json(self.dossier("FIND.json")), found)

    def test_the_reference_of_a_repository_is_its_first_quantization_in_the_order_q8_before_bf16(self):
        self.fake.add_repo("a/Both-GGUF", SHA_A, {"m-BF16.gguf": blob("bf16bf16"), "m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")})
        self.fake.add_repo("b/Unsloth-GGUF", SHA_B, {"m-BF16.gguf": blob("bf16bf16"), "m-UD-Q8_K_XL.gguf": blob("udq8"), "m-Q4_K_M.gguf": blob("q4")})
        self.fake.add_repo("c/Small-GGUF", SHA_C, {"m-Q4_K_M.gguf": blob("q4"), "m-IQ3_XXS.gguf": blob("iq3")})
        self.fake.add_repo("d/Half-GGUF", "d" * 40, {"m-Q8_0-00001-of-00002.gguf": blob("q8")})
        by_id = {repo["id"]: repo for repo in self.find()["repos"]}
        self.assertEqual(find.REFERENCE_ORDER, ("Q8_0", "UD-Q8_K_XL", "Q8_K_XL", "BF16", "F16"))
        self.assertEqual(by_id["a/Both-GGUF"]["reference"], "Q8_0")
        self.assertEqual(by_id["b/Unsloth-GGUF"]["reference"], "UD-Q8_K_XL")
        self.assertIsNone(by_id["c/Small-GGUF"]["reference"])
        self.assertIsNone(by_id["d/Half-GGUF"]["reference"])  # an incomplete Q8_0 is not a reference
        self.assertEqual(by_id["d/Half-GGUF"]["incomplete"], ["Q8_0"])

    def test_a_repository_is_abliterated_by_its_cards_tags_too(self):
        self.fake.add_repo("a/Plain-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")}, downloads=500)
        self.fake.add_repo("b/Quiet-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")}, card={"tags": ["abliterated"]}, downloads=1)
        found = self.find()
        self.assertEqual([(repo["id"], repo["abliterated"]) for repo in found["repos"]], [("b/Quiet-GGUF", True), ("a/Plain-GGUF", False)])

    def test_a_find_keeps_the_date_of_a_repository(self):
        """It is what tells two models of one name apart for the user. The site's listing has no date: the repository's own answer, which a find reads anyway, has it."""
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8a")}, downloads=9, modified="2026-12-01T10:00:00.000Z")
        self.fake.add_repo("b/Qwen-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")}, downloads=8, modified="2026-11-02T10:00:00.000Z")
        self.fake.add_repo("c/Qwen-GGUF", SHA_C, {"m-Q8_0.gguf": blob("q8c")}, downloads=7)
        found = self.find()
        self.assertEqual([repo["modified"] for repo in found["repos"]], ["2026-12-01T10:00:00.000Z", "2026-11-02T10:00:00.000Z", None])
        self.assertEqual(read_json(self.dossier("FIND.json")), found)

    def test_the_quantizations_carry_their_size_their_parts_and_their_fit(self):
        self.machine = (2 * GIB + 150, 14 * GIB + 200)  # a file of 150 bytes fits the card, one of 350 the card and the RAM
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0-00001-of-00002.gguf": b"x" * 100, "m-Q8_0-00002-of-00002.gguf": b"y" * 150, "m-Q4_K_M.gguf": b"z" * 100,
                                                   "m-BF16.gguf": b"w" * 900, "mmproj-m-F16.gguf": b"v" * 30, "README.md": b"card"})
        repo = self.find()["repos"][0]
        self.assertEqual(repo["quants"], {"BF16": {"parts": ["m-BF16.gguf"], "size": 900, "fit": "disk"},
                                          "Q8_0": {"parts": ["m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf"], "size": 250, "fit": "card+ram"},
                                          "Q4_K_M": {"parts": ["m-Q4_K_M.gguf"], "size": 100, "fit": "card"}})
        self.assertEqual(repo["mmproj"], ["mmproj-m-F16.gguf"])
        self.assertEqual(repo["incomplete"], [])
        self.assertEqual(repo["reference"], "Q8_0")

    def test_limit_bounds_the_repositories_read_and_an_abliterated_one_is_read_first(self):
        self.fake.add_repo("a/Qwen-One-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8a")}, downloads=900)
        self.fake.add_repo("b/Qwen-Two-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")}, downloads=500)
        self.fake.add_repo("c/Qwen-Free-GGUF", SHA_C, {"m-Q8_0.gguf": blob("q8c")}, tags=["heretic"], downloads=1)  # its tags say it, which the listing has
        found = self.find(limit=2)
        self.assertEqual([repo["id"] for repo in found["repos"]], ["c/Qwen-Free-GGUF", "a/Qwen-One-GGUF"])
        self.assertFalse(any("Qwen-Two" in path for path in self.fake.paths()))  # the repository left out is never read

    def test_listed_names_everything_that_the_search_returned(self):
        """`overgear.choose` compares the names of `listed`: X can be the name of two models, of which the find read one."""
        self.fake.add_repo("a/Qwen4-4B-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8a")}, downloads=900)
        self.fake.add_repo("b/Qwen4-35B-A3B-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")}, downloads=500)
        self.fake.add_repo("c/Qwen4-4B-heretic-GGUF", SHA_C, {"m-Q8_0.gguf": blob("q8c")}, tags=["heretic"], downloads=1)
        found = self.find(limit=1)
        self.assertIs(found["originals"], False)
        self.assertEqual(found["listed"], ["a/Qwen4-4B-GGUF", "b/Qwen4-35B-A3B-GGUF", "c/Qwen4-4B-heretic-GGUF"])  # in the search's order, the most downloaded first
        self.assertEqual([repo["id"] for repo in found["repos"]], ["c/Qwen4-4B-heretic-GGUF"])
        self.assertEqual(read_json(self.dossier("FIND.json"))["listed"], found["listed"])

    def test_originals_are_the_repositories_that_are_not_abliterated(self):
        """`find "Muse Glimmer 1.5"` read eight repositories, all abliterated: the original's file took four more finds."""
        self.fake.add_repo("a/Qwen-heretic-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8a")}, downloads=900)
        self.fake.add_repo("b/Qwen-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")}, card={"tags": ["abliterated"]}, downloads=800)
        self.fake.add_repo("c/Qwen-GGUF", SHA_C, {"m-Q8_0.gguf": blob("q8c")}, downloads=700)
        found = self.find(limit=2, originals=True)
        self.assertEqual([(repo["id"], repo["abliterated"]) for repo in found["repos"]], [("c/Qwen-GGUF", False)])  # the second says it only in its card, which is read with its commit
        self.assertEqual((found["originals"], found["listed"]), (True, ["a/Qwen-heretic-GGUF", "b/Qwen-GGUF", "c/Qwen-GGUF"]))
        self.assertFalse(any("Qwen-heretic" in path for path in self.fake.paths()))  # the listing says it of the first: it is not read, and does not count in the limit

    def test_originals_with_none_published_is_a_refusal_that_writes_nothing(self):
        self.fake.add_repo("a/Qwen-heretic-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8a")})
        self.fake.add_repo("b/Qwen-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")}, card={"tags": ["abliterated"]})
        with self.assertRaisesRegex(find.FindError, r"^no GGUF repository found for 'qwen' on Hugging Face that is not abliterated \(2 listed, 1 read\)$"):
            self.find(originals=True)
        self.fake.listing.clear()  # a search that finds nothing: there is nothing to say of what is abliterated
        with self.assertRaisesRegex(find.FindError, "^no GGUF repository found for 'nothing' on Hugging Face$"):
            self.find("nothing", originals=True)
        self.assertFalse(os.path.exists(self.dossier()))

    def test_find_asks_for_gguf_repositories_most_downloaded_first(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")})
        self.find("Qwen4 35B")
        query = re.search(r"\?(.*)", self.fake.paths()[0]).group(1)
        self.assertIn("filter=gguf", query)
        self.assertIn("search=Qwen4+35B", query)

    def test_find_writes_a_report_with_one_table_for_each_repository(self):
        self.machine = (2 * GIB + 150, 16 * GIB + 200)
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": b"x" * 100, "m-Q4_K_M.gguf": b"z" * 60, "m-BF16-00001-of-00002.gguf": b"w" * 10}, downloads=900)
        self.fake.add_repo("b/Qwen-heretic-GGUF", SHA_B, {"m-Q4_K_M.gguf": b"q" * 50}, tags=["heretic"], downloads=5)
        self.find()
        text = slurp(self.dossier("FIND.md"))
        self.assertLess(text.index("b/Qwen-heretic-GGUF"), text.index("a/Qwen-GGUF"))
        self.assertEqual(text.count("| quantization | size (GB) | fit | reference |"), 2)
        self.assertIn("| Q8_0 | 0.0 | card | reference |", text)
        self.assertIn("| Q4_K_M | 0.0 | card |  |", text)
        self.assertIn(SHA_A, text)
        self.assertIn("BF16", text[text.index("incomplete"):])

    def test_the_report_gives_sizes_in_gb_with_one_decimal_and_the_machine_it_judged_by(self):
        repo = {"id": "a/X-GGUF", "sha": SHA_A, "abliterated": False, "downloads": 1, "reference": "Q8_0",
                "quants": {"Q8_0": {"parts": ["m-Q8_0.gguf"], "size": 7_540_000_000, "fit": "card"}, "BF16": {"parts": ["m-BF16.gguf"], "size": 20_000_000_000, "fit": "disk"}},
                "mmproj": ["mmproj-m-F16.gguf"], "incomplete": [], "other": ["m-BF16-MXFP4.gguf"]}
        text = find.report({"query": "x", "written": "2026-12-15T10:00:00+01:00", "repos": [repo]}, 24 * GIB, 60 * GIB)
        self.assertIn("| Q8_0 | 7.5 | card | reference |", text)
        self.assertIn("| BF16 | 20.0 | disk |  |", text)
        self.assertIn("24.0 GiB of VRAM", text)
        self.assertIn("60.0 GiB of RAM", text)
        self.assertIn("mmproj-m-F16.gguf", text)
        self.assertIn("not offered (no quantization word in the name, or two different ones, so the name does not say what the file is): `m-BF16-MXFP4.gguf`", text)

    def test_find_with_nothing_published_is_a_refusal_that_writes_nothing(self):
        with self.assertRaisesRegex(find.FindError, "no GGUF repository"):
            self.find("nothing")
        self.assertFalse(os.path.exists(self.dossier()))

    def test_a_repository_the_listing_cannot_be_read_of_is_an_error_that_writes_nothing(self):
        self.fake.listing.append({"id": "a/Gone-GGUF", "downloads": 1, "tags": ["gguf"]})  # listed by the search, absent from the API
        with self.assertRaisesRegex(hf.HfError, "404"):
            self.find()
        self.assertFalse(os.path.exists(self.dossier("FIND.json")))

    def test_a_bad_name_is_refused(self):
        for name in ("", "Has Caps", "a/b", "-x", "a--b"):
            with self.subTest(name):
                with self.assertRaisesRegex(find.FindError, "bad find name"):
                    self.find(name=name)

    def test_a_find_can_be_made_again_and_the_journal_keeps_both(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")})
        self.find()
        self.fake.add_repo("b/Qwen-More-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8b")})
        self.assertEqual(len(self.find()["repos"]), 2)
        self.assertEqual(len(read_json(self.dossier("FIND.json"))["repos"]), 2)
        self.assertEqual(slurp(self.dossier("DIARIO.md")).count("find\n"), 2)

    def test_find_sends_only_get_requests_to_the_one_host(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")})
        self.find()
        self.assertTrue(all(headers["user-agent"] == "overgear" for _, headers in self.fake.requests))
        self.assertFalse(any("/resolve/" in path for path in self.fake.paths()))  # a find downloads no model file


class ModelsTest(FindBase):
    """Which model each repository of a search is, from what the site says that it was made from."""

    ORIGINAL, FREE = "Qwen/Qwen3.5-4B", "tuner/Qwen3.5-4B-heretic"

    def publish(self, repo: str, base=None, gguf: bool = True, relation: str | None = None, **more) -> None:
        """A repository that says it was made from `base`: files of another format of it, or with `gguf` False something new that has no GGUF file, so that no search of GGUF files gives it."""
        self.fake.add_repo(repo, SHA_A, {"m-Q8_0.gguf" if gguf else "model.safetensors": blob(repo)}, card={"base_model": base, "base_model_relation": relation} if base else None, **more)

    def revisions(self) -> list:
        """The repositories that were asked for, one for each request."""
        return [path[len("/api/models/"):] for path in self.fake.paths() if path.startswith("/api/models/") and "/tree/" not in path]

    def test_the_listing_says_the_model_of_each_repository(self):
        self.publish("unsloth/Qwen3.5-4B-GGUF", self.ORIGINAL, downloads=90)
        self.publish("mradermacher/Qwen3.5-4B-heretic-GGUF", self.FREE, downloads=80)  # through a repository that has no GGUF file, so that the search does not list it
        self.publish("tuner/Qwen3.5-4B-Tuned-GGUF", self.ORIGINAL, relation="finetune", downloads=70)
        self.publish("again/Qwen3.5-4B-Tuned-uncensored", "tuner/Qwen3.5-4B-Tuned-GGUF", relation="adapter", downloads=60)
        self.publish("a/Qwen-Round-GGUF", "b/Qwen-Round-GGUF", downloads=50)
        self.publish("b/Qwen-Round-GGUF", "a/Qwen-Round-GGUF", downloads=40)
        self.publish("m/Qwen-Merged-GGUF", [self.ORIGINAL, "google/gemma-4-E4B"], downloads=30)
        self.publish("n/Qwen-Alone-GGUF", downloads=20)
        self.publish("x/Qwen-Closed-heretic-GGUF", "closed/Qwen-heretic", downloads=10)
        self.publish(self.FREE, self.ORIGINAL, gguf=False)
        self.publish(self.ORIGINAL, self.ORIGINAL + "-Base", gguf=False, relation="quantized")  # the site says so of a real one: it is still the model
        self.publish(self.ORIGINAL + "-Base", gguf=False)
        self.fake.api["/api/models/closed/Qwen-heretic"] = lambda query: (401, {}, {})
        found = self.find("qwen3.5 4b", limit=1)
        line = [self.ORIGINAL + "-Base"]
        self.assertEqual(found["models"], [
            {"id": "unsloth/Qwen3.5-4B-GGUF", "model": self.ORIGINAL, "line": line, "abliterated": False, "downloads": 90},
            {"id": "mradermacher/Qwen3.5-4B-heretic-GGUF", "model": self.ORIGINAL, "line": line, "abliterated": True, "downloads": 80},
            {"id": "tuner/Qwen3.5-4B-Tuned-GGUF", "model": "tuner/Qwen3.5-4B-Tuned-GGUF", "line": [self.ORIGINAL, *line], "abliterated": False, "downloads": 70},  # something new, made from it
            {"id": "again/Qwen3.5-4B-Tuned-uncensored", "model": "tuner/Qwen3.5-4B-Tuned-GGUF", "line": [self.ORIGINAL, *line], "abliterated": True, "downloads": 60},  # that, without its refusals
            {"id": "a/Qwen-Round-GGUF", "model": "a/Qwen-Round-GGUF", "line": ["b/Qwen-Round-GGUF"], "abliterated": False, "downloads": 50},  # what goes round, what was made from two and what says nothing
            {"id": "b/Qwen-Round-GGUF", "model": "b/Qwen-Round-GGUF", "line": ["a/Qwen-Round-GGUF"], "abliterated": False, "downloads": 40},  # is its own model
            {"id": "m/Qwen-Merged-GGUF", "model": "m/Qwen-Merged-GGUF", "line": [], "abliterated": False, "downloads": 30},
            {"id": "n/Qwen-Alone-GGUF", "model": "n/Qwen-Alone-GGUF", "line": [], "abliterated": False, "downloads": 20},
            {"id": "x/Qwen-Closed-heretic-GGUF", "model": "closed/Qwen-heretic", "line": [], "abliterated": True, "downloads": 10}])  # as far as the site shows
        self.assertEqual([each["id"] for each in found["models"]], found["listed"])
        self.assertEqual(read_json(self.dossier("FIND.json"))["models"], found["models"])
        self.assertEqual(found["repos"][0]["chain"], [{"id": each, "abliterated": each not in (self.ORIGINAL, *line)} for each in ("mradermacher/Qwen3.5-4B-heretic-GGUF", self.FREE, self.ORIGINAL, *line)])
        self.assertEqual(self.revisions(), [self.FREE, "closed/Qwen-heretic", self.ORIGINAL, self.ORIGINAL + "-Base", "mradermacher/Qwen3.5-4B-heretic-GGUF"])  # each once, and the last to read its files

    def test_a_model_that_talks_is_no_version_of_the_raw_one(self):
        """The card of a file can have kept the lines of the model's own, which name what its maker trained it from. The names tell."""
        raw, talks, free = "Qwen/Qwen2.5-Coder-7B", "Qwen/Qwen2.5-Coder-7B-Instruct", "t/Qwen2.5-Coder-7B-Instruct-heretic"
        self.publish("b/Qwen2.5-Coder-7B-Instruct-GGUF", talks, downloads=9)
        self.publish("q/Qwen2.5-Coder-7B-Instruct-GGUF", raw, downloads=8)
        self.publish("m/Qwen2.5-Coder-7B-Instruct-heretic-GGUF", free, downloads=7)
        self.publish("r/Qwen2.5-Coder-7B-GGUF", raw, downloads=6)
        self.publish(free, raw, gguf=False)
        found = self.find("qwen2.5 coder 7b")
        self.assertEqual(choose.meant(found["models"], "qwen2.5 coder 7b"), talks)
        self.assertEqual([repo["id"] for repo in choose.of(found, talks)], ["m/Qwen2.5-Coder-7B-Instruct-heretic-GGUF", "b/Qwen2.5-Coder-7B-Instruct-GGUF", "q/Qwen2.5-Coder-7B-Instruct-GGUF"])

    def test_a_name_that_a_model_had_before_is_no_other_model(self):
        """The site answers under the old name too, and the tags of what was made before have it."""
        self.publish("a/Zeta-heretic-GGUF", "old/Zeta")
        self.publish("b/Zeta-9B-heretic-GGUF", "new/Zeta-9B")
        self.publish("new/Zeta-9B", gguf=False)
        self.fake.api["/api/models/old/Zeta"] = lambda query: (307, {"Location": "/api/models/new/Zeta-9B"}, {})
        models = self.find("zeta", limit=1)["models"]
        self.assertEqual([each["model"] for each in models], ["new/Zeta-9B", "new/Zeta-9B"])
        self.assertEqual(choose.meant(models, "zeta"), "new/Zeta-9B")
        self.fake.api["/api/models/old/Zeta"] = lambda query: (307, {"Location": "/api/models/a/Zeta-heretic-GGUF"}, {})
        origins = find.Origins(self.fake.listing, self.fake.url)
        self.assertEqual([origins.about("old/Zeta", ask=True)[0], origins.about("a/Zeta-heretic-GGUF")[0]], [False, True])  # what the old name does not say takes nothing from the new one

    def test_a_copy_that_most_files_are_made_from_is_not_the_model(self):
        """A publisher puts an original up again under its own name, and others make their files from that one. The site calls it a finetune."""
        self.publish("a/Zeta-9B-heretic-GGUF", "unsloth/Zeta-9B")
        self.publish("b/Zeta-9B-GGUF", "unsloth/Zeta-9B")
        self.publish("c/Zeta-9B-GGUF", "maker/Zeta-9B")
        self.publish("unsloth/Zeta-9B", "maker/Zeta-9B", gguf=False)
        self.publish("maker/Zeta-9B", "maker/Zeta-9B-Base", gguf=False)
        models = self.find("zeta 9b", limit=1)["models"]
        self.assertEqual([(each["model"], each["line"]) for each in models], [("maker/Zeta-9B", ["maker/Zeta-9B-Base"])] * 3)

    def test_a_copy_of_a_model_that_nobody_has_freed_is_not_the_model(self):
        """The owner of the id is whose model it is, for him who reads it: also of a model that has no version without refusals, the only one of its name or beside others."""
        self.publish("unsloth/Zeta-9B-0813-GGUF", "unsloth/Zeta-9B-0813", downloads=90)
        self.publish("unsloth/Zeta-9B-0813", "maker/Zeta-9B-0813", gguf=False)
        self.publish("maker/Zeta-9B-0813", gguf=False)
        models = self.find("zeta 9b", limit=1)["models"]
        self.assertEqual(choose.meant(models, "zeta 9b"), "maker/Zeta-9B-0813")
        self.publish("j/Zeta-9B-Qwen-4B-heretic-GGUF", "j/Zeta-9B-Qwen-4B", downloads=80)
        with self.assertRaises(choose.Unsettled) as caught:
            choose.meant(self.find("zeta 9b", limit=1)["models"], "zeta 9b")
        self.assertEqual(caught.exception.names, ["j/Zeta-9B-Qwen-4B", "maker/Zeta-9B-0813"])

    def test_every_model_that_a_question_names_was_asked_about(self):
        """What the site says of one of them can put another in its place: a copy under a name of its own is no model beside the one that it is a copy of."""
        self.publish("p/Zeta-Quick-9B-GGUF", "a/Zeta-Quick-9B", downloads=90)
        self.publish("a/Zeta-Quick-9B", "maker/Zeta-1-9B", gguf=False, relation="quantized")
        for number in range(1, 7):
            self.publish("p/Zeta-%d-9B-GGUF" % number, "unsloth/Zeta-%d-9B" % number, downloads=80 - number)
            self.publish("unsloth/Zeta-%d-9B" % number, "maker/Zeta-%d-9B" % number, gguf=False)
            self.publish("maker/Zeta-%d-9B" % number, gguf=False)
        with self.assertRaises(choose.Unsettled) as caught:
            choose.meant(self.find("zeta 9b", limit=1)["models"], "zeta 9b")
        self.assertEqual(caught.exception.names, ["maker/Zeta-%d-9B" % number for number in range(1, 6)])
        self.assertNotIn("unsloth/Zeta-6-9B", self.revisions())  # and no other was
        self.fake.requests.clear()
        self.find("someone/Zeta-7-9B", limit=1)
        self.assertEqual(self.revisions(), ["p/Zeta-Quick-9B-GGUF"])  # nor is an id that the search does not have: the find has no repository of it

    def test_what_the_site_says_of_a_later_repository_is_known_of_an_earlier_one(self):
        """The words mean no model, so that nothing is asked for a line: what the site was asked to know the model of the second is said of the first too."""
        self.publish("z/Zeta-9B-Coder", "t/Zeta-9B-Uncensored", relation="finetune", downloads=9)
        self.publish("q/Zeta-9B-Uncensored-GGUF", "t/Zeta-9B-Uncensored", downloads=8)
        self.publish("t/Zeta-9B-Uncensored", "maker/Zeta-9B", gguf=False)
        models = self.find("zeta 9", limit=1)["models"]
        self.assertEqual([(each["model"], each["line"]) for each in models], [("z/Zeta-9B-Coder", ["t/Zeta-9B-Uncensored", "maker/Zeta-9B"]), ("maker/Zeta-9B", [])])

    def test_a_site_that_is_down_has_not_said_what_a_repository_is(self):
        self.publish("mradermacher/Qwen3.5-4B-heretic-GGUF", self.FREE)
        self.fake.api["/api/models/" + self.FREE] = lambda query: (503, {}, {})
        with self.assertRaisesRegex(hf.HfError, "503"):
            self.find()
        self.assertFalse(os.path.exists(self.dossier("FIND.json")))

    def test_no_more_than_the_requests_that_it_may_make(self):
        for number in range(30):
            self.publish("q/Qwen-%d-heretic-GGUF" % number, "tuner/Qwen-%d-heretic" % number)
            self.publish("tuner/Qwen-%d-heretic" % number, "maker/Qwen-%d" % number, gguf=False)
        models = self.find(limit=1)["models"]
        self.assertEqual([each["model"] for each in models], ["maker/Qwen-%d" % number if number < 25 else "tuner/Qwen-%d-heretic" % number for number in range(30)])  # what cannot be followed any more is its own model
        self.assertEqual((find.MAX_ASKED, self.revisions()), (25, [*("tuner/Qwen-%d-heretic" % number for number in range(25)), "q/Qwen-0-heretic-GGUF"]))

    def test_the_chain_says_what_the_tags_say_of_each_repository(self):
        """The name of what a repository was made from can leave out that its refusals were taken out: its tags say it."""
        file, free = "m/Qwen3.5-4B-Free-heretic-GGUF", "tuner/Qwen3.5-4B-Free"
        self.publish(file, free)
        self.publish(free, self.ORIGINAL, gguf=False, tags=["heretic"])
        self.publish(self.ORIGINAL, gguf=False)
        found = self.find("qwen3.5 4b")
        self.assertEqual(found["repos"][0]["chain"], [{"id": file, "abliterated": True}, {"id": free, "abliterated": True}, {"id": self.ORIGINAL, "abliterated": False}])
        self.assertEqual(found["models"][0]["model"], self.ORIGINAL)

    def test_the_repositories_of_the_model_are_read_first(self):
        for number in range(3):
            self.publish("q/Qwen3.5-4B-Coder-heretic-%d-GGUF" % number, "maker/Qwen3.5-4B-Coder", tags=["heretic"], downloads=900 - number)
        self.publish("unsloth/Qwen3.5-4B-Coder-GGUF", "maker/Qwen3.5-4B-Coder", downloads=800)
        self.publish("unsloth/Qwen3.5-4B-GGUF", self.ORIGINAL, downloads=30)
        self.publish("q/Qwen3.5-4B-heretic-GGUF", self.ORIGINAL, downloads=20)
        self.publish("copy/Qwen3.5-4B-abliterated-GGUF", "unsloth/Qwen3.5-4B", downloads=10)  # a publisher's copy of the original is the original
        read = [repo["id"] for repo in self.find("qwen3.5 4b", limit=3)["repos"]]
        self.assertEqual(read, ["q/Qwen3.5-4B-heretic-GGUF", "copy/Qwen3.5-4B-abliterated-GGUF", "unsloth/Qwen3.5-4B-GGUF"])
        self.assertEqual([repo["id"] for repo in self.find("qwen3.5 4b", limit=1, originals=True)["repos"]], ["unsloth/Qwen3.5-4B-GGUF"])
        self.assertEqual([repo["id"] for repo in self.find("qwen3.5 4b coder", limit=2)["repos"]], ["q/Qwen3.5-4B-Coder-heretic-%d-GGUF" % number for number in range(2)])
        self.publish("q/Qwen3.5-4B-2507-heretic-GGUF", "Qwen/Qwen3.5-4B-2507", downloads=850)  # his words can mean this one too: nothing is settled, and the most downloaded without refusals are read, whatever they are
        self.assertEqual([repo["id"] for repo in self.find("qwen3.5 4b", limit=2)["repos"]], ["q/Qwen3.5-4B-Coder-heretic-%d-GGUF" % number for number in range(2)])

    def test_a_model_that_is_known_is_searched_for_by_its_own_name(self):
        """`Mistral 5 Nano` is what people say. Most who publish files of the model call it by its real name, which has none of these words but one."""
        nano, self.fake.by_words = "mistralai/NemoChonk-Nano-95B", True
        self.publish("antirez/mistral-5-nano-gguf", nano, downloads=300)
        self.publish("unsloth/NemoChonk-Nano-95B-GGUF", nano, downloads=900)
        self.publish("q/NemoChonk-Nano-95B-heretic-GGUF", nano, downloads=5)
        self.assertEqual(self.find("mistral 5 nano")["listed"], ["antirez/mistral-5-nano-gguf"])
        self.fake.requests.clear()
        found = self.find("mistral 5 nano", limit=2, of=[nano])
        self.assertEqual(found["listed"], ["unsloth/NemoChonk-Nano-95B-GGUF", "antirez/mistral-5-nano-gguf", "q/NemoChonk-Nano-95B-heretic-GGUF"])  # the two answers are one listing
        self.assertEqual([repo["id"] for repo in found["repos"]], ["q/NemoChonk-Nano-95B-heretic-GGUF", "unsloth/NemoChonk-Nano-95B-GGUF"])
        self.fake.requests.clear()
        self.find("nemochonk_nano 95b", of=[nano])
        self.assertEqual(sum("search=" in path for path in self.fake.paths()), 1)  # the same words are one search

    def test_the_models_of_a_question_are_read_in_turn(self):
        """He is told how large each is: the many repositories of the first do not take the place of the others."""
        for number in range(4):
            self.publish("q/Qwen3.5-4B-heretic-%d-GGUF" % number, self.ORIGINAL, tags=["heretic"], downloads=900 - number)
        self.publish("q/Qwen3.5-4B-2507-heretic-GGUF", "Qwen/Qwen3.5-4B-2507", downloads=3)
        self.publish("q/Qwen3.5-4B-2507-GGUF", "Qwen/Qwen3.5-4B-2507", downloads=9)
        read = {repo["id"] for repo in self.find("qwen3.5 4b", limit=4, of=[self.ORIGINAL, "Qwen/Qwen3.5-4B-2507"])["repos"]}
        self.assertEqual(read, {"q/Qwen3.5-4B-heretic-0-GGUF", "q/Qwen3.5-4B-heretic-1-GGUF", "q/Qwen3.5-4B-2507-heretic-GGUF", "q/Qwen3.5-4B-2507-GGUF"})

    def test_the_files_of_a_version_are_read_before_those_of_the_others(self):
        self.publish("other/Qwen3.5-4B-abliterated-GGUF", self.ORIGINAL, downloads=900)
        self.publish("q/Qwen3.5-4B-heretic-GGUF", self.FREE, downloads=1)
        self.publish(self.FREE, self.ORIGINAL, gguf=False, relation="finetune")
        self.assertEqual([repo["id"] for repo in self.find("qwen3.5 4b", limit=1, of=[self.FREE])["repos"]], ["q/Qwen3.5-4B-heretic-GGUF"])

    def test_the_plain_files_of_a_model_are_read_before_what_was_trained_from_it(self):
        """The site calls both copies, and the second is what most people download."""
        self.publish("t/Qwen3.5-4B-Opus-Reasoning-heretic-GGUF", self.ORIGINAL, downloads=900)
        self.publish("q/Qwen3.5-4B-heretic-GGUF", self.ORIGINAL, downloads=1)
        found = self.find("qwen3.5 4b")
        self.assertEqual({repo["id"]: repo["beyond"] for repo in found["repos"]}, {"t/Qwen3.5-4B-Opus-Reasoning-heretic-GGUF": 2, "q/Qwen3.5-4B-heretic-GGUF": 0})
        self.assertEqual([repo["id"] for repo in self.find("qwen3.5 4b", limit=1)["repos"]], ["q/Qwen3.5-4B-heretic-GGUF"])


class CardsTest(FindBase):
    """What the site says of a model before anything of it is downloaded: whose it is and what it was made from, by the cards, and what a file is, by its header."""

    QUANTS, FREE, ORIGINAL = "mradermacher/Huihui-Qwen3.5-4B-abliterated-GGUF", "huihui-ai/Huihui-Qwen3.5-4B-abliterated", "Qwen/Qwen3.5-4B"
    NANO = "mistralai/NemoChonk-Nano-95B-A7B"

    def publish(self, repo: str, text: str = "", base=None, files: dict | None = None, relation: str | None = None, **more) -> None:
        card = {"base_model": base, **({"base_model_relation": relation} if relation else {})} if base else None
        self.fake.add_repo(repo, SHA_A, {"README.md": text.encode(), **({"m-Q8_0.gguf": blob(repo)} if files is None else files)}, card=card, **more)

    def by_card(self, words: str) -> list:
        self.fake.requests.clear()
        return find.by_card(words, self.fake.url)

    def offered(self, words: str) -> list:
        return [each["id"] for each in self.by_card(words)]

    def searches(self) -> list:
        return [urllib.parse.parse_qs(path.split("?", 1)[1]) for path in self.fake.paths() if path.startswith("/api/models?")]

    def cards_read(self) -> list:
        return [path.split("/raw/")[0].strip("/") for path in self.fake.paths() if "/raw/" in path]

    def test_a_public_name_finds_the_original_by_its_card(self):
        """He says "Mistral 5 Nano", and no repository has these words in its name."""
        self.fake.by_words = True
        self.publish("mistralai/Mistral-7B", "Mistral 7B: 1.5 x Nano 95B, v0.5.1.")  # a 5 that stands in another number is no 5
        self.publish("unsloth/NemoChonk-Nano-95B-A7B-GGUF", "GGUF files of **Mistral-5-Nano**.", self.NANO)
        self.publish("bartowski/NemoChonk-Nano-95B-A7B-GGUF", "Quantizations of mistral 5 nano.", [self.NANO])
        self.publish(self.NANO, "# Mistral 5 Nano\n", files={"model-00001-of-000002.safetensors": b"x" * 70, "model-00002-of-000002.safetensors": b"x" * 40, "consolidated.safetensors": b"x" * 90, "a.json": b"x" * 500},
                     modified="2026-12-14T09:00:00.000Z")  # the total of the parts in six digits, as DeepSeek writes it
        found = [{"id": self.NANO, "maker": "mistralai", "size": 110, "date": "2026-12-14T09:00:00.000Z"}]  # its weights once, though they are there in two forms
        self.assertEqual(self.by_card("Mistral 5 Nano"), found)
        self.assertEqual([query["search"] for query in self.searches()], [["mistral"], ["nano"]])
        self.assertFalse(any("filter" in query for query in self.searches()))  # an original can have no GGUF file
        self.assertEqual(self.by_card("Mistral 6 Nano"), [])
        self.publish("a/Tiny-Nano-5", "A small Mistral.", files={})
        self.assertEqual(self.by_card("Mistral 5 Nano"), [*found, {"id": "a/Tiny-Nano-5", "maker": "a", "size": None, "date": None}])  # his words are in the card or in the name
        self.assertEqual((self.by_card("GGUF"), self.fake.requests), ([], []))  # no word of a model
        self.publish("a/Small-Nano", "Qwen3.5-Nano.", files={})
        self.assertEqual(self.offered("Qwen3.5 Nano"), ["a/Small-Nano"])
        self.assertEqual([query["search"] for query in self.searches()], [["qwen3.5"], ["nano"]])  # his words as he wrote them
        self.fake.listing.clear()  # what the search of the cards gives is enough
        self.fake.hits = ["unsloth/NemoChonk-Nano-95B-A7B-GGUF"]
        self.assertEqual(self.by_card("Mistral 5 Nano"), found)

    def test_what_a_model_was_trained_from_is_not_offered_in_its_place(self):
        """The maker of a model that talks names the raw one that he trained it from, which does not."""
        raw = self.NANO + "-Base"
        self.publish(raw, "The pretrained model.", files={})
        self.publish("unsloth/NemoChonk-Nano-95B-A7B-GGUF", "Mistral 5 Nano", self.NANO)
        for relation in ("finetune", "quantized"):  # the site says `quantized` of a model that its maker publishes in fewer bits: mistralai/Ministral-3-3B-Instruct-2512, of its -Base
            self.publish(self.NANO, "# Mistral 5 Nano", [raw], {}, relation)
            self.assertEqual(self.offered("Mistral 5 Nano"), [self.NANO], relation)
        self.fake.listing.clear()
        talks = "Qwen/Qwen2.5-Coder-7B-Instruct"  # a raw model with no `Base` in its name
        self.publish(talks, "# Tongyi 7", "Qwen/Qwen2.5-Coder-7B", {}, "quantized")
        self.publish("Qwen/Qwen2.5-Coder-7B", "The pretrained model.", files={})
        self.assertEqual(self.offered("Tongyi 7"), [talks])
        for copy in ("Mungert/Ministral-3-3B-Reasoning-2512-GGUF", "x/Ministral-3-3B-heretic"):  # whose card has kept the lines of the model's own: what it is a copy of is not said
            self.fake.listing.clear()
            self.publish("mistralai/Ministral-3-3B-Base-2512", "The pretrained model.", files={})
            self.publish(copy, "Tiny Mistral 3", "mistralai/Ministral-3-3B-Base-2512")
            self.assertEqual(self.offered("Tiny Mistral 3"), [copy])

    def test_a_finetune_is_offered_and_not_somebody_elses_model_behind_it(self):
        self.publish("dphn/D3-Llama3.1-8B", "# Dolphin 3 8B", ["meta-llama/Llama-3.1-8B"], {})
        self.publish("meta-llama/Llama-3.1-8B", "# Llama 3.1", files={})
        self.publish("bartowski/D3-Llama3.1-8B-GGUF", "Dolphin 3 8B in GGUF", "dphn/D3-Llama3.1-8B")
        self.assertEqual(self.offered("Dolphin 3 8B"), ["dphn/D3-Llama3.1-8B"])
        self.fake.listing.clear()
        self.publish("a/Llama3.1-8B-Orca-GGUF", "# Killer Whale 3", "meta-llama/Llama-3.1-8B", relation="finetune")  # one that is published in GGUF files alone
        self.assertEqual(self.offered("Killer Whale 3"), ["a/Llama3.1-8B-Orca-GGUF"])
        # The two that count for the model behind them, as REFERENCE.md says.
        self.fake.listing.clear()
        self.publish("a/Llama3.1-8B-Orca-GGUF", "# Killer Whale 3", "meta-llama/Llama-3.1-8B")  # the same with no relation in its card: the site's tags are then those of a copy
        self.assertEqual(self.offered("Killer Whale 3"), ["meta-llama/Llama-3.1-8B"])
        self.publish("huihui-ai/Huihui-Llama-3.1-8B-abliterated", base="meta-llama/Llama-3.1-8B", files={})
        self.publish("a/Storyteller-8B", "# Zebra 3", "huihui-ai/Huihui-Llama-3.1-8B-abliterated", {})  # trained from a model without refusals, whose name is in its tags
        self.assertEqual(self.offered("Zebra 3"), ["meta-llama/Llama-3.1-8B"])

    def test_a_copy_stands_for_the_model_that_it_is_a_copy_of(self):
        """In the forms that the site gave on 2026-12-22: with its refusals taken out, in another format, or put up again under its own name."""
        self.publish(self.NANO, "# The model", files={})
        freed, same = "synthetic0x/NemoChonk-Nano-95B-A7B-Heretic", "unsloth/NemoChonk-Nano-95B-A7B-BF16"
        copies = {freed: self.NANO, "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored": self.NANO, "huihui-ai/Huihui-NemoChonk-Nano-95B-A7B-abliterated": self.NANO, same: self.NANO,
                  "L3Digital/NemoChonk-Nano-95B-A7B-Heretic-Basalt": freed, "a/NemoChonk-Nano-GGUF": same}
        for copy, base in copies.items():
            self.publish(copy, "Mistral 5 Nano", base, None if copy.endswith("GGUF") else {}, "quantized" if copy.endswith("Basalt") else None)
            self.assertEqual(self.offered("Mistral 5 Nano"), [self.NANO], copy)
            self.fake.cards["/%s/raw/%s/README.md" % (copy, SHA_A)] = "Another text."

    def test_a_model_that_was_renamed_is_one_model(self):
        """The site answers under the old name too, and the cards that were written before have it."""
        self.publish("neworg/Zeta-9B", "# Zeta 9B", files={})
        self.fake.api["/api/models/oldorg/Zeta-9B"] = lambda query: (307, {"Location": "/api/models/neworg/Zeta-9B"}, {})
        self.publish("a/Zeta-9B-GGUF", "Zeta 9B", "oldorg/Zeta-9B")
        self.publish("b/Zeta-9B-GGUF", "Zeta 9B", "neworg/Zeta-9B")
        self.assertEqual(self.offered("Zeta 9B"), ["neworg/Zeta-9B"])
        self.fake.api["/api/models/neworg/Zeta-9B"]["tags"] = ["base_model:finetune:oldorg/Zeta-9B"]  # nor is it what it was made from
        self.assertEqual(self.offered("Zeta 9B"), ["neworg/Zeta-9B"])
        self.assertEqual(find.Origins([], self.fake.url).line("a/Zeta-9B-GGUF", ask=True), ["a/Zeta-9B-GGUF", "neworg/Zeta-9B"])

    def test_a_version_is_found_in_the_ways_it_is_written(self):
        """He leaves the V of a version out, or writes a number apart from the name before it."""
        for words, card, found in (("DeepSeek 4.1 Flash", "DeepSeek-V4.1-Flash", True), ("DeepSeek V4.1 Flash", "DeepSeek 4.1 Flash", True), ("Qwen 3.5 4B", "Qwen3.5-4B", True),
                                   ("Qwen3.5 4B", "Qwen 3.5 (4B)", True), ("Qwen 35B", "Qwen4-35B-A3B", True), ("Kimi K3", "Kimi-K3", True), ("Muse 1.5", "Muse-Glimmer-1.5-30B", True),
                                   ("Qwen 4 35B", "Qwen3.6-35B-A3B: Q4_K_M, IQ4_XS", False), ("Qwen 4 35B", "Qwen3.6-35B: 14, v4.5, 1.4", False), ("Qwen 5 4B", "Qwen3.5-4B", False),
                                   ("DeepSeek 4 Flash", "DeepSeek-V4.1-Flash", False), ("Kimi 3", "Kimi-K3", False), ("Kimi K3", "Kimi: OK3, K3.1", False), ("Muse 1.5", "Muse-Glimmer-1.5.2 of 11.5 GB", False),
                                   ("Nano 5", "Nanotron 5", False)):
            self.fake.listing.clear()
            self.publish("a/Model", card)
            self.assertEqual(self.offered(words), ["a/Model"] if found else [], (words, card))

    def test_a_card_says_a_name_when_its_words_stand_together(self):
        """A card has most numbers somewhere: of the 20 that the site gave for "Mistral 5 Nano" ten have a 6 by itself too, and no "Mistral 6 Nano" is out."""
        self.publish(self.NANO, "# Mistral 5 Nano\n\nA model of Mistral AI for one machine, with 6 experts for each word and a context of 1 million tokens. Nano runs on 4 cards.")
        for words, found in (("Mistral 5 Nano", True), ("Nano Mistral 5", True), ("Mistral Nano 95B", True), ("Mistral 6 Nano", False), ("Mistral 4 Nano", False), ("Mistral 1 Nano", False),
                             ("Mistral 5 Nano experts", False)):  # nor does it say the name with a word that it has elsewhere
            self.assertEqual(self.offered(words), [self.NANO] if found else [], words)

    def test_the_size_of_a_model_is_that_of_all_its_parts(self):
        for part in ("model-%05d-of-%05d.safetensors", "model-%05d-of-%06d.safetensors", "model-%d-of-%d.safetensors"):  # the usual form, and those of DeepSeek and of Kimi
            self.publish("a/Nano-5", files={part % (number, 12): b"x" * 100 for number in range(1, 13)})
            self.assertEqual([each["size"] for each in self.by_card("Nano 5")], [1200], part)
            self.fake.listing.clear()

    def test_at_most_five_originals(self):
        for number in range(7):
            self.publish("o%d/Model" % number, "Nano 5")
        self.assertEqual(self.offered("Nano 5"), ["o%d/Model" % number for number in range(5)])
        self.publish(self.NANO, "# Nano 5", files={})
        self.publish("unsloth/NemoChonk-Nano-95B-A7B-GGUF", "Nano 5", self.NANO)
        self.assertEqual(self.offered("Nano 5"), [self.NANO, *("o%d/Model" % number for number in range(4))])  # the one that most cards lead to is the first, wherever it was found
        self.fake.listing.clear()
        self.fake.by_words = True
        for number in range(50):
            for name in ("Mistral", "Nano"):
                self.publish("a/%s-%d" % (name, number), "Another model.")
        self.assertEqual(self.by_card("Nano 5 Mistral"), [])
        self.assertEqual((find.MAX_CARDS, self.cards_read()), (60, ["a/Mistral-%d" % number for number in range(30)] + ["a/Nano-%d" % number for number in range(30)]))  # the longest word first, and room for the others

    def test_a_site_that_is_down_has_not_said_that_nobody_has_it(self):
        self.publish("a/Closed-Nano-5")
        self.publish("a/Nano-5")
        for status in (401, 403, 404):  # a repository behind an account, or gone, is passed over
            self.fake.api["/api/models/a/Closed-Nano-5"] = lambda query, status=status: (status, {}, {})
            self.assertEqual(self.offered("Nano 5"), ["a/Nano-5"])
        for status in (429, 503):
            self.fake.api["/api/models/a/Closed-Nano-5"] = lambda query, status=status: (status, {}, {})
            with self.assertRaises(hf.HfError) as caught:
                self.by_card("Nano 5")
            self.assertEqual(caught.exception.status, status)
        del self.fake.api["/api/models/a/Closed-Nano-5"]
        nowhere = {"Location": "http://127.0.0.1:1"}  # where nobody listens: no status at all
        for status in (None, 429, 500, 503):  # the search of the cards alone does not answer: the names are still there, and when they give nothing either, nobody has said so
            self.fake.api["/api/search/full-text"] = lambda query, status=status: (status or 307, nowhere, {})
            self.assertEqual(self.offered("Nano 5"), ["a/Nano-5"])
            for words in ("Nano 6", "R1 8B"):  # of the second no word is long enough for a search by name
                with self.assertRaises(hf.HfError) as caught:
                    self.by_card(words)
                self.assertEqual(caught.exception.status, status)
        for status in (200, 400, 401, 403, 404, 410):  # any other status is an answer, and no waiting mends it: the names are all there is, also when they give nothing
            self.fake.api["/api/search/full-text"] = lambda query, status=status: (status, {}, {})
            self.assertEqual([self.offered(words) for words in ("Nano 5", "Nano 6", "R1 8B")], [["a/Nano-5"], [], []], status)

    def test_a_chain_of_cards_ends_at_the_original(self):
        self.publish(self.QUANTS, base=self.FREE, downloads=9)
        self.publish(self.FREE, base=[self.ORIGINAL], files={})
        self.publish(self.ORIGINAL, files={})
        self.publish("a/Qwen3.5-4B-GGUF", base=self.ORIGINAL, downloads=8)
        first = [{"id": self.QUANTS, "abliterated": True}, {"id": self.FREE, "abliterated": True}]
        whole = [*first, {"id": self.ORIGINAL, "abliterated": False}]
        self.assertEqual([repo.get("chain") for repo in self.find()["repos"]], [whole, None])  # only an abliterated repository has a chain to tell
        self.assertEqual(read_json(self.dossier("FIND.json"))["repos"][0]["chain"], whole)
        for named in ([self.ORIGINAL, "google/gemma-4b"], [], self.QUANTS, self.FREE, None, "/workspace/out", "https://huggingface.co/Qwen/Qwen3.5-4B"):  # a merge of two, a circle, no repository
            self.publish(self.FREE, base=named, files={})
            self.assertEqual(self.find()["repos"][0]["chain"], first, named)
        self.publish(self.FREE, base="gone/Qwen3.5-4B", files={})
        self.assertEqual(self.find()["repos"][0]["chain"], [*first, {"id": "gone/Qwen3.5-4B", "abliterated": False}])  # one that does not answer is the last
        self.publish("b/Nano-5-GGUF", base="gone/Nano-5")
        self.assertEqual(self.offered("Nano 5"), ["b/Nano-5-GGUF"])  # and what the site has no more is no model to offer
        for number in range(7):
            self.publish("o/M%d" % number, "" if number else "Zeta 9", base="o/M%d" % (number + 1))
        self.assertEqual(self.offered("Zeta 9"), ["o/M4"])  # from one to the next over five at most

    def test_a_file_is_described_before_it_is_downloaded(self):
        header = {"general.architecture": "llama", "llama.block_count": 5, "llama.context_length": 1048576, "llama.expert_count": 8, "llama.expert_used_count": 2}
        files, here = {}, os.path.join(self.tmp, "site")
        os.makedirs(here)
        for number in range(5):  # each part is larger than what is asked of it
            name = "m-Q8_0-%05d-of-00005.gguf" % (number + 1)
            path = fixtures.write_gguf(os.path.join(here, name), {**({} if number else header), "split.no": number, "split.count": 5, "split.tensors.count": 5},
                                       [("blk.%d.ffn_up_exps.weight" % number, (1024, 256, 8), "I8")])
            files[name] = slurp_bytes(path)
        self.fake.add_repo("a/Model-GGUF", SHA_A, {**files, "m-Q4_K_M.gguf": blob("no header")})
        repo = self.find()["repos"][0]
        self.fake.requests.clear()
        described, names = find.descriptor(repo, "q8_0", self.fake.url), ["a/Model-GGUF/" + name for name in files]
        self.assertEqual(described, {**classify.classify(here), "id": classify.model_id("m-Q8_0", names[0]), "path": names[0], "files": names})
        self.assertEqual((described["arch"], described["moe"], described["params"]["max_position_embeddings"], described["bytes"]["experts"]), ("llama", True, 1048576, 10 * 2**20))
        self.assertEqual([(path, headers.get("range")) for path, headers in self.fake.requests if path in self.resolve_paths()],
                         [("/a/Model-GGUF/resolve/%s/%s" % (SHA_A, name), "bytes=0-1048575") for name in files])
        with self.assertRaises(classify.Rejection) as caught:  # as the file itself would be refused, once it is here
            find.descriptor(repo, "Q4_K_M", self.fake.url)
        self.assertEqual(caught.exception.code, "not_gguf")
        with self.assertRaisesRegex(find.FindError, "a/Model-GGUF has no quantization Q2_K: it lists Q8_0, Q4_K_M"):
            find.descriptor(repo, "Q2_K", self.fake.url)


class FetchTest(FindBase):
    SPLIT = {"m-Q8_0-00001-of-00002.gguf": b"first part " * 20, "m-Q8_0-00002-of-00002.gguf": b"second part " * 20,
             "m-Q4_K_M.gguf": b"small " * 20, "mmproj-m-F16.gguf": b"vision " * 20, "README.md": b"card"}

    def published(self, files: dict | None = None, repo: str = "a/Model-GGUF", sha: str = SHA_A, **extra) -> str:
        self.fake.add_repo(repo, sha, self.SPLIT if files is None else files, **extra)
        self.find()
        return repo

    def test_fetch_downloads_every_part_at_the_pinned_revision(self):
        repo = self.published()
        self.fake.requests.clear()
        paths_ = self.fetch(repo, "Q8_0")
        directory = os.path.join(self.models, "Model-GGUF")
        self.assertEqual(paths_, [os.path.join(directory, "m-Q8_0-00001-of-00002.gguf"), os.path.join(directory, "m-Q8_0-00002-of-00002.gguf")])
        for path, name in zip(paths_, ("m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf")):
            with open(path, "rb") as handle:
                self.assertEqual(handle.read(), self.SPLIT[name])
        self.assertEqual(self.resolve_paths(), ["/%s/resolve/%s/%s" % (repo, SHA_A, name) for name in ("m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf")])
        self.assertEqual(sorted(os.listdir(directory)), ["m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf"])  # no .part left, no mmproj
        entries = read_json(self.dossier("FETCH.json"))
        self.assertEqual(entries, [{"repo": repo, "sha": SHA_A, "quant": "Q8_0", "files": [
            {"path": name, "size": len(self.SPLIT[name]), "sha256": hashlib.sha256(self.SPLIT[name]).hexdigest()}
            for name in ("m-Q8_0-00001-of-00002.gguf", "m-Q8_0-00002-of-00002.gguf")]}])

    def test_fetch_goes_on_at_the_commit_the_find_pinned_when_the_repository_moves(self):
        repo = self.published()
        self.fake.api["/api/models/" + repo] = {"id": repo, "sha": SHA_B, "tags": ["gguf"]}  # the repository's head moves on to a commit with other bytes
        self.fake.blobs["%s/resolve/%s/m-Q4_K_M.gguf" % (repo, SHA_B)] = b"moved " * 20
        self.fake.requests.clear()
        [path] = self.fetch(repo, "Q4_K_M")
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), self.SPLIT["m-Q4_K_M.gguf"])
        self.assertEqual(self.resolve_paths(), ["/%s/resolve/%s/m-Q4_K_M.gguf" % (repo, SHA_A)])
        self.assertFalse(any(SHA_B in request for request in self.fake.paths()))  # a fetch never asks for the head: it reads the commit the find pinned

    def test_a_find_names_the_repository_it_fetched_in_the_models_directory_by_the_name_after_the_slash(self):
        repo = self.published(repo="someone/Qwen4-heretic-GGUF")
        self.assertEqual(self.fetch(repo, "Q4_K_M"), [os.path.join(self.models, "Qwen4-heretic-GGUF", "m-Q4_K_M.gguf")])

    def test_parts_in_a_subdirectory_stay_together_in_it(self):
        files = {"BF16/m-BF16-00001-of-00002.gguf": b"aaa" * 10, "BF16/m-BF16-00002-of-00002.gguf": b"bbb" * 10, "m-Q4_K_M.gguf": b"cc" * 10}
        repo = self.published(files)
        paths_ = self.fetch(repo, "bf16")  # the quantization is read without case
        self.assertEqual(paths_, [os.path.join(self.models, "Model-GGUF", "BF16", "m-BF16-0000%d-of-00002.gguf" % number) for number in (1, 2)])
        self.assertTrue(all(os.path.isfile(path) for path in paths_))

    def test_fetch_refuses_a_quant_the_find_does_not_list(self):
        repo = self.published()
        with self.assertRaises(find.FindError) as caught:
            self.fetch(repo, "Q5_K_M")
        self.assertIn("Q5_K_M", str(caught.exception))
        self.assertIn("Q8_0", str(caught.exception))  # what it does list
        self.assertFalse(os.path.exists(self.models))
        self.assertFalse(os.path.exists(self.dossier("FETCH.json")))

    def test_fetch_refuses_a_repository_the_find_does_not_list_and_a_find_that_does_not_exist(self):
        self.published()
        with self.assertRaisesRegex(find.FindError, "other/Repo-GGUF"):
            self.fetch("other/Repo-GGUF", "Q8_0")
        with self.assertRaisesRegex(find.FindError, "no find nope: `scripts/overgear find nope"):
            find.fetch("nope", "a/Model-GGUF", "Q8_0", False, self.config, base_url=self.fake.url)
        self.assertFalse(os.path.exists(self.models))

    def test_fetch_refuses_a_quant_with_a_missing_part_and_says_so(self):
        repo = self.published({"m-BF16-00001-of-00003.gguf": b"a" * 10, "m-BF16-00003-of-00003.gguf": b"c" * 10, "m-Q4_K_M.gguf": b"d" * 10})
        with self.assertRaisesRegex(find.FindError, "BF16.*not all of its parts are published"):
            self.fetch(repo, "BF16")
        self.assertFalse(os.path.exists(self.models))

    def test_fetch_refuses_under_the_floor(self):
        repo = self.published()
        free = shutil.disk_usage(self.tmp).free
        with mock.patch.object(hf, "FREE_FLOOR_BYTES", free + 10**9):
            with self.assertRaises(find.FindError) as caught:
                self.fetch(repo, "Q8_0")
        self.assertIn("Q8_0", str(caught.exception))
        self.assertIn("floor of", str(caught.exception))
        self.assertIn("GiB", str(caught.exception))
        self.assertFalse(os.path.exists(self.models))
        self.assertFalse(os.path.exists(self.dossier("FETCH.json")))

    def test_the_floor_counts_the_bytes_still_missing_and_not_the_parts_already_there(self):
        repo = self.published()
        first = len(self.SPLIT["m-Q8_0-00001-of-00002.gguf"])
        second = len(self.SPLIT["m-Q8_0-00002-of-00002.gguf"])
        directory = os.path.join(self.models, "Model-GGUF")
        os.makedirs(directory)
        with open(os.path.join(directory, "m-Q8_0-00001-of-00002.gguf"), "wb") as handle:
            handle.write(self.SPLIT["m-Q8_0-00001-of-00002.gguf"])
        with open(os.path.join(directory, "m-Q8_0-00002-of-00002.gguf.part"), "wb") as handle:
            handle.write(self.SPLIT["m-Q8_0-00002-of-00002.gguf"][:100])
        seen = []
        with mock.patch.object(hf, "FREE_FLOOR_BYTES", 60 * GIB), \
                mock.patch("overgear.hf.shutil.disk_usage", side_effect=lambda path: seen.append(path) or DISK(0, 0, 60 * GIB + second - 100)):
            self.fetch(repo, "Q8_0")  # exactly the floor: passes
        self.assertEqual(len(seen), 1)  # the check is made once for the whole quantization
        self.assertGreater(first, 0)
        os.unlink(os.path.join(directory, "m-Q8_0-00001-of-00002.gguf"))
        os.unlink(os.path.join(directory, "m-Q8_0-00002-of-00002.gguf"))
        with mock.patch.object(hf, "FREE_FLOOR_BYTES", 60 * GIB), mock.patch("overgear.hf.shutil.disk_usage", return_value=DISK(0, 0, 60 * GIB + second - 100)):
            with self.assertRaisesRegex(find.FindError, "floor of 60 GiB"):
                self.fetch(repo, "Q8_0")  # nothing on the disk now: the whole quantization is missing

    def test_a_part_larger_than_its_file_counts_for_nothing_in_the_floor(self):
        repo = self.published()
        size = len(self.SPLIT["m-Q4_K_M.gguf"])
        os.makedirs(os.path.join(self.models, "Model-GGUF"))
        with open(os.path.join(self.models, "Model-GGUF", "m-Q4_K_M.gguf.part"), "wb") as handle:
            handle.write(b"x" * (size + 50))  # `hf.download` starts this file again from zero: the whole of it is still to come
        with mock.patch.object(hf, "FREE_FLOOR_BYTES", 60 * GIB), mock.patch("overgear.hf.shutil.disk_usage", return_value=DISK(0, 0, 60 * GIB + size - 1)):
            with self.assertRaisesRegex(find.FindError, "floor of 60 GiB"):
                self.fetch(repo, "Q4_K_M")
        with mock.patch.object(hf, "FREE_FLOOR_BYTES", 60 * GIB), mock.patch("overgear.hf.shutil.disk_usage", return_value=DISK(0, 0, 60 * GIB + size)):
            [path] = self.fetch(repo, "Q4_K_M")
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), self.SPLIT["m-Q4_K_M.gguf"])

    def test_a_download_that_is_already_whole_is_not_checked_against_the_floor(self):
        repo = self.published()
        self.fetch(repo, "Q4_K_M")
        with mock.patch.object(hf, "FREE_FLOOR_BYTES", 10**30):
            self.assertEqual(len(self.fetch(repo, "Q4_K_M")), 1)

    def test_fetch_leaves_the_mmproj_unless_asked(self):
        repo = self.published()
        directory = os.path.join(self.models, "Model-GGUF")
        self.fetch(repo, "Q4_K_M")
        self.assertEqual(os.listdir(directory), ["m-Q4_K_M.gguf"])
        paths_ = self.fetch(repo, "Q4_K_M", mmproj=True)
        self.assertEqual(paths_, [os.path.join(directory, "m-Q4_K_M.gguf"), os.path.join(directory, "mmproj-m-F16.gguf")])  # the quantization first, the mmproj last
        self.assertEqual(sorted(os.listdir(directory)), ["m-Q4_K_M.gguf", "mmproj-m-F16.gguf"])
        entries = read_json(self.dossier("FETCH.json"))
        self.assertEqual(len(entries), 1)  # the same repository and quantization: its entry is made again, not repeated
        self.assertEqual([item["path"] for item in entries[0]["files"]], ["m-Q4_K_M.gguf", "mmproj-m-F16.gguf"])

    def test_an_mmproj_is_refused_for_a_repository_that_has_none(self):
        repo = self.published({"m-Q4_K_M.gguf": b"s" * 10})
        with self.assertRaisesRegex(find.FindError, "no mmproj"):
            self.fetch(repo, "Q4_K_M", mmproj=True)
        self.assertFalse(os.path.exists(self.models))

    def test_fetch_appends_an_entry_for_each_quantization(self):
        repo = self.published()
        self.fetch(repo, "Q8_0")
        self.fetch(repo, "Q4_K_M")
        self.assertEqual([(item["repo"], item["quant"]) for item in read_json(self.dossier("FETCH.json"))], [(repo, "Q8_0"), (repo, "Q4_K_M")])

    def test_fetch_resumes_a_download_that_broke_off_by_itself_and_says_so(self):
        repo = self.published()
        self.fake.cuts = [30, 30]
        notes = []
        [path] = self.fetch(repo, "Q4_K_M", notes=notes)
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), self.SPLIT["m-Q4_K_M.gguf"])
        self.assertEqual(len([note for note in notes if "broke off at" in note]), 2, notes)
        self.assertEqual(len([note for note in notes if ": resuming at" in note]), 2, notes)
        self.assertEqual(len(read_json(self.dossier("FETCH.json"))), 1)

    def test_fetch_that_gave_up_keeps_the_part_and_the_next_fetch_resumes_it(self):
        repo = self.published()
        self.fake.cuts = [10] * hf.DOWNLOAD_TRIES
        with self.assertRaisesRegex(hf.HfError, r"8 tries did not finish it; the part stays, run it again to resume"):
            self.fetch(repo, "Q4_K_M")
        self.assertFalse(os.path.exists(self.dossier("FETCH.json")))  # nothing is recorded for a download that is not whole
        self.assertEqual(os.path.getsize(os.path.join(self.models, "Model-GGUF", "m-Q4_K_M.gguf.part")), 10 * hf.DOWNLOAD_TRIES)
        self.fake.cuts = []
        notes = []
        self.fetch(repo, "Q4_K_M", notes=notes)
        self.assertTrue(any("resuming" in note for note in notes), notes)
        self.assertEqual(len(read_json(self.dossier("FETCH.json"))), 1)

    def test_a_path_that_leaves_the_destination_is_refused(self):
        repo = self.published()
        found = read_json(self.dossier("FIND.json"))
        found["repos"][0]["quants"]["Q4_K_M"]["parts"] = ["../escape-Q4_K_M.gguf"]
        with open(self.dossier("FIND.json"), "w", encoding="utf-8") as handle:
            json.dump(found, handle)
        with self.assertRaisesRegex(find.FindError, "outside"):
            self.fetch(repo, "Q4_K_M")
        self.assertFalse(os.path.exists(self.models))

    def test_a_repository_name_that_is_not_one_directory_name_is_refused(self):
        for repo in ("a/..", "a/.", "a/b c", "a/.hidden"):
            with self.subTest(repo):
                with self.assertRaisesRegex(find.FindError, "not a directory name"):
                    find._directory(self.config, repo)
        self.assertEqual(find._directory(self.config, "someone/Qwen4-heretic-GGUF"), os.path.join(self.models, "Qwen4-heretic-GGUF"))

    def test_a_file_the_repository_lists_no_size_for_is_refused(self):
        repo = self.published()
        tree = self.fake.api["/api/models/%s/tree/%s" % (repo, SHA_A)]
        for item in tree:
            if item["path"] == "m-Q4_K_M.gguf":
                item["lfs"] = {"oid": "a" * 64}
                del item["size"]
        with self.assertRaisesRegex(find.FindError, "lists no size for m-Q4_K_M.gguf"):
            self.fetch(repo, "Q4_K_M")
        self.assertFalse(os.path.exists(self.models))

    def put(self, name: str, content: bytes, repo_directory: str = "Model-GGUF") -> str:
        directory = os.path.join(self.models, repo_directory)
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, name)
        with open(path, "wb") as handle:
            handle.write(content)
        return path

    def assertNothingTouched(self, before: dict):
        """Every file under the models directory is as it was (bytes included), none was added, and no download, record or `fetch` journal entry was made."""
        after = {}
        for directory, _, names in os.walk(self.models):
            for name in names:
                after[os.path.join(directory, name)] = slurp_bytes(os.path.join(directory, name))
        self.assertEqual(after, before)
        self.assertEqual(self.resolve_paths(), [])
        self.assertFalse(os.path.exists(self.dossier("FETCH.json")))
        self.assertNotRegex(slurp(self.dossier("DIARIO.md")), r"## \S+ fetch\n")

    def test_fetch_refuses_to_replace_a_different_file_of_the_same_name(self):
        repo = self.published()
        self.fake.requests.clear()
        size = len(self.SPLIT["m-Q4_K_M.gguf"])
        other = b"the user's own quantization, of another size"
        for content, why in ((other, "%d bytes (the repository lists %d)" % (len(other), size)),
                             (b"z" * size, "of the listed size but of another sha256")):
            owner_file = self.put("m-Q4_K_M.gguf", content)
            with self.assertRaises(find.FindError) as caught:
                self.fetch(repo, "Q4_K_M")
            message = str(caught.exception)
            self.assertIn("%s exists and is %s" % (owner_file, why), message)
            self.assertIn("m-Q4_K_M.gguf of %s at %s" % (repo, SHA_A), message)
            self.assertIn("it is not replaced; move it away (a model file is deleted only by the user's press on its name)", message)
            self.assertNothingTouched({owner_file: content})

    def test_a_refused_destination_is_refused_before_any_other_part_is_downloaded(self):
        repo = self.published()
        self.fake.requests.clear()
        first = self.put("m-Q8_0-00001-of-00002.gguf", self.SPLIT["m-Q8_0-00001-of-00002.gguf"])  # the listed file: fine
        second = self.put("m-Q8_0-00002-of-00002.gguf", b"another file")
        with self.assertRaisesRegex(find.FindError, "m-Q8_0-00002-of-00002.gguf exists and is 12 bytes"):
            self.fetch(repo, "Q8_0")
        self.assertNothingTouched({first: self.SPLIT["m-Q8_0-00001-of-00002.gguf"], second: b"another file"})

    def test_a_directory_at_a_destination_is_refused(self):
        repo = self.published()
        self.fake.requests.clear()
        os.makedirs(os.path.join(self.models, "Model-GGUF", "m-Q4_K_M.gguf"))
        with self.assertRaisesRegex(find.FindError, "not a regular file"):
            self.fetch(repo, "Q4_K_M")
        self.assertEqual(os.listdir(os.path.join(self.models, "Model-GGUF", "m-Q4_K_M.gguf")), [])
        self.assertEqual(self.resolve_paths(), [])

    def test_a_find_made_again_after_the_repository_changed_does_not_replace_what_was_fetched(self):
        repo = self.published()
        [path] = self.fetch(repo, "Q4_K_M")
        fetched = slurp_bytes(path)
        self.fake.add_repo(repo, SHA_B, {**self.SPLIT, "m-Q4_K_M.gguf": b"re-up " * 20})  # the same file name, other bytes, at a new commit
        self.find()
        self.fake.requests.clear()
        with self.assertRaisesRegex(find.FindError, "another sha256"):
            self.fetch(repo, "Q4_K_M")
        self.assertEqual(slurp_bytes(path), fetched)
        self.assertEqual(self.resolve_paths(), [])
        self.assertFalse(os.path.exists(path + ".part"))

    def test_a_file_that_is_already_whole_is_hashed_once_and_not_requested(self):
        repo = self.published()
        self.fetch(repo, "Q8_0")
        self.fake.requests.clear()
        notes = []
        with mock.patch.object(hf, "_sha256_of", wraps=hf._sha256_of) as hashed:
            self.fetch(repo, "Q8_0", notes=notes)
        self.assertEqual(hashed.call_count, 2)  # once for each part, by the check before the floor
        self.assertEqual(self.resolve_paths(), [])
        self.assertEqual(len([note for note in notes if "already downloaded and checked" in note]), 2, notes)
        self.assertEqual(len(read_json(self.dossier("FETCH.json"))), 1)

    def test_the_journal_says_what_was_fetched(self):
        repo = self.published()
        self.fetch(repo, "Q4_K_M")
        text = slurp(self.dossier("DIARIO.md"))
        self.assertRegex(text, r"## \S+ fetch\n")
        self.assertIn("%s Q4_K_M" % repo, text)
        self.assertIn(SHA_A, text)


class DossierTest(FindBase):
    def test_a_find_has_what_the_jobs_ask_of_a_campaign(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")})
        self.find()
        dossier = find.Find.open(NAME)
        self.assertEqual((dossier.dir, dossier.state["slug"]), (self.dossier(), NAME))
        job = jobs.submit(dossier, ["selftest-sleep", "0.1"])
        self.assertEqual(job, "j1")
        self.assertTrue(os.path.exists(self.dossier("jobs", "j1.json")))
        self.assertIn("job j1 started", slurp(self.dossier("DIARIO.md")))
        with contextlib.redirect_stdout(io.StringIO()) as out:
            jobs.announce(dossier, job, command="find-wait")
            self.assertEqual(jobs.wait(dossier, job, 2), 0)
        self.assertIn("next: scripts/overgear find-wait %s j1" % NAME, out.getvalue())

    def test_a_find_that_does_not_exist_names_the_command_that_makes_it(self):
        with self.assertRaisesRegex(find.FindError, r"no find nope: `scripts/overgear find nope \"<query>\"` makes it"):
            find.Find.open("nope")


class CommandTest(FindBase):
    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([*argv, "--base-url", self.fake.url])
        return code, out.getvalue(), err.getvalue()

    def test_the_commands_are_registered(self):
        self.assertIn("find", cli.MODULES)
        cli.build_parser()
        self.assertIn("find", cli.COMMANDS)
        self.assertIn("fetch", cli.COMMANDS)

    def test_the_model_of_a_find_is_an_id(self):
        self.fake.add_repo("a/Chonk-9B-heretic-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")}, tags=["base_model:quantized:m/Chonk-9B"])
        code, _, err = self.run_command("find", NAME, "nano", "--model", "m/Chonk-9B")
        self.assertEqual((code, err, read_json(self.dossier("FIND.json"))["listed"]), (0, "", ["a/Chonk-9B-heretic-GGUF"]))
        self.assertIn("of m/Chonk-9B", slurp(self.dossier("DIARIO.md")))
        said = io.StringIO()
        with contextlib.redirect_stderr(said), self.assertRaises(SystemExit):
            cli.build_parser().parse_args(["find", NAME, "nano", "--model", "Chonk 9B"])
        self.assertIn("is not the id of a model (<owner>/<name>)", said.getvalue())

    def test_find_prints_the_repositories_the_files_the_fetch_of_the_file_to_install_and_the_fetch_of_the_original_models_reference(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")}, downloads=900)
        self.fake.add_repo("b/Qwen-heretic-GGUF", SHA_B, {"m-Q4_K_M.gguf": blob("q4h"), "m-BF16.gguf": blob("bf16h")}, tags=["heretic"], downloads=5)
        code, out, err = self.run_command("find", NAME, "qwen")
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        self.assertEqual(lines[-4:], ["file: %s" % self.dossier("FIND.json"), "file: %s" % self.dossier("FIND.md"),
                                      "next: scripts/overgear fetch %s b/Qwen-heretic-GGUF <Y>" % NAME,  # the abliterated repository, the user's quantization
                                      "then the reference a duel scores it against: scripts/overgear fetch %s a/Qwen-GGUF Q8_0" % NAME])  # the original model's, not the abliterated BF16
        self.assertIn("b/Qwen-heretic-GGUF", lines[0])
        self.assertIn("abliterated", lines[0])
        self.assertIn("a/Qwen-GGUF", lines[1])
        self.assertNotIn("abliterated", lines[1])

    def test_find_originals_prints_the_fetch_of_the_reference(self):
        self.fake.add_repo("a/Qwen-heretic-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8a")}, downloads=900)
        self.fake.add_repo("b/Qwen-GGUF", SHA_B, {"m-Q4_K_M.gguf": blob("q4b")}, downloads=800)
        self.fake.add_repo("c/Qwen-GGUF", SHA_C, {"m-Q8_0.gguf": blob("q8c"), "m-Q4_K_M.gguf": blob("q4c")}, downloads=700)
        code, out, err = self.run_command("find", NAME, "qwen", "--originals")
        self.assertEqual((code, err), (0, ""))
        lines = out.splitlines()
        self.assertEqual((lines[0].split(":")[0], lines[1].split(":")[0]), ("b/Qwen-GGUF", "c/Qwen-GGUF"))
        self.assertEqual(lines[2:], ["file: %s" % self.dossier("FIND.json"), "file: %s" % self.dossier("FIND.md"),
                                     "next: scripts/overgear fetch %s c/Qwen-GGUF Q8_0" % NAME])  # nothing of an original is installed: what is fetched of it is the zero of a duel

    def test_find_with_a_reference_nowhere_says_so_and_names_the_repository_to_fetch_from(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q4_K_M.gguf": b"x" * 20, "m-IQ3_XXS.gguf": b"y" * 10})
        code, out, err = self.run_command("find", NAME, "qwen")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("no repository lists a reference file", out)
        self.assertEqual(out.splitlines()[-1], "next: scripts/overgear fetch %s a/Qwen-GGUF <Y>" % NAME)  # and no line about a reference: there is none

    def test_find_that_finds_no_quantization_is_an_error(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"README.md": b"card", "m-BF16-00001-of-00002.gguf": b"x"})
        code, out, err = self.run_command("find", NAME, "qwen")
        self.assertEqual(code, 1)
        self.assertRegex(err, r"^overgear: no repository lists a complete quantization")
        self.assertIn("file: %s" % self.dossier("FIND.json"), out)

    def test_find_with_no_repository_is_one_line_and_exit_1(self):
        code, out, err = self.run_command("find", NAME, "nothing")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no GGUF repository")
        self.assertEqual(err.count("\n"), 1)

    def test_a_network_error_is_one_line_and_exit_1(self):
        with mock.patch.object(hf, "search", side_effect=hf.HfError("http://x/api/models: HTTP 503 Service Unavailable", 503)):
            code, out, err = self.run_command("find", NAME, "qwen")
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err, "overgear: http://x/api/models: HTTP 503 Service Unavailable\n")

    def test_limit_must_be_a_positive_whole_number(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            cli.main(["find", NAME, "qwen", "--limit", "0"])
        self.assertEqual(stop.exception.code, 2)

    def test_the_hidden_base_url_is_huggingface_or_a_server_on_this_machine(self):
        for url in ("https://huggingface.co", "https://huggingface.co/", "http://127.0.0.1:8123", "http://localhost:9"):
            self.assertEqual(hf.base_url(url), url)
        for url in ("http://example.com", "https://huggingface.co.evil.example", "http://10.0.0.5:80"):
            with self.subTest(url):
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                    cli.main(["find", NAME, "qwen", "--base-url", url])
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("nothing else is spoken to", err.getvalue())

    def fetch_next(self, repo: str, quant: str) -> str:
        code, out, err = self.run_command("fetch", NAME, repo, quant)
        self.assertEqual((code, err), (0, ""))
        return out.splitlines()[-1]

    def test_fetch_is_a_call_of_claudes_and_the_executor_of_exec_is_refused_before_the_network_is_asked(self):
        """`exec` puts OVERGEAR_EXECUTOR in the environment of the executor, and MODES.md and its brief say that `fetch` is not its to run: a download of gigabytes is the user's
        decision. The refusal is one line, nothing is asked of Hugging Face, no file is made; `find`, which only lists, still runs."""
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")})
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            self.assertEqual(self.run_command("find", NAME, "qwen")[0], 0)
            asked = len(self.fake.paths())
            code, out, err = self.run_command("fetch", NAME, "a/Qwen-GGUF", "Q8_0")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: fetch is a call of Claude's: the executor of `exec` may not run it\b")
        self.assertEqual(err.count("\n"), 1)
        self.assertEqual(len(self.fake.paths()), asked)
        self.assertFalse(os.path.exists(self.models))
        self.assertFalse(os.path.exists(self.dossier("FETCH.json")))
        self.assertEqual(self.run_command("fetch", NAME, "a/Qwen-GGUF", "Q8_0")[0], 0)  # without the variable the same command runs

    def test_fetch_of_the_reference_alone_asks_for_the_file_to_install_and_never_installs_the_reference(self):
        """The reference is the zero of the duel's scale: `next: new <reference>` made a driver that followed it install the reference, not the user's file."""
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")})
        self.run_command("find", NAME, "qwen")
        code, out, err = self.run_command("fetch", NAME, "a/Qwen-GGUF", "Q8_0")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("file: %s" % os.path.join(self.models, "Qwen-GGUF", "m-Q8_0.gguf"), out)
        self.assertEqual(out.splitlines()[-1], "next: scripts/overgear fetch %s a/Qwen-GGUF <Y>" % NAME)
        self.assertNotIn("overgear new", out)

    def test_fetch_of_a_candidate_alone_asks_for_the_reference(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")})
        self.run_command("find", NAME, "qwen")
        self.assertEqual(self.fetch_next("a/Qwen-GGUF", "Q4_K_M"), "next: scripts/overgear fetch %s a/Qwen-GGUF Q8_0" % NAME)

    def test_the_duel_is_printed_whichever_of_the_two_is_fetched_first(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")})
        reference, candidate = (os.path.join(self.models, "Qwen-GGUF", name) for name in ("m-Q8_0.gguf", "m-Q4_K_M.gguf"))
        wanted = "next: scripts/overgear duel %s --reference %s --candidate Q4_K_M=%s" % (NAME, reference, candidate)
        for order in (("Q8_0", "Q4_K_M"), ("Q4_K_M", "Q8_0")):
            with self.subTest(order):
                self.run_command("find", NAME, "qwen")
                self.fetch_next("a/Qwen-GGUF", order[0])
                self.assertEqual(self.fetch_next("a/Qwen-GGUF", order[1]), wanted)
                os.unlink(self.dossier("FETCH.json"))  # the next order starts from a find that has fetched nothing

    def test_the_duel_scores_every_candidate_that_was_fetched_and_labels_two_of_one_word_by_their_repository(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4"), "m-IQ3_XXS.gguf": blob("iq3")})
        self.fake.add_repo("b/Qwen-heretic-GGUF", SHA_B, {"m-Q4_K_M.gguf": blob("q4h")}, tags=["heretic"])
        self.run_command("find", NAME, "qwen")
        self.fetch_next("a/Qwen-GGUF", "Q8_0")
        self.fetch_next("a/Qwen-GGUF", "Q4_K_M")
        last = self.fetch_next("b/Qwen-heretic-GGUF", "Q4_K_M")
        base = os.path.join(self.models)
        self.assertEqual(last, "next: scripts/overgear duel %s --reference %s --candidate Q4_K_M-Qwen-GGUF=%s --candidate Q4_K_M-Qwen-heretic-GGUF=%s" % (
            NAME, os.path.join(base, "Qwen-GGUF", "m-Q8_0.gguf"), os.path.join(base, "Qwen-GGUF", "m-Q4_K_M.gguf"), os.path.join(base, "Qwen-heretic-GGUF", "m-Q4_K_M.gguf")))

    def test_an_abliterated_file_is_scored_against_the_original_models_reference_not_against_its_own_repositorys(self):
        """Both repositories have a Q8_0 reference; the abliterated file is the candidate, the other repository's is the reference: so the KL20 measures the abliteration's damage."""
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")})
        self.fake.add_repo("b/Qwen-heretic-GGUF", SHA_B, {"m-Q8_0.gguf": blob("q8h")}, tags=["heretic"])
        self.run_command("find", NAME, "qwen")
        self.fetch_next("b/Qwen-heretic-GGUF", "Q8_0")
        self.assertEqual(self.fetch_next("a/Qwen-GGUF", "Q8_0"), "next: scripts/overgear duel %s --reference %s --candidate Q8_0=%s" % (
            NAME, os.path.join(self.models, "Qwen-GGUF", "m-Q8_0.gguf"), os.path.join(self.models, "Qwen-heretic-GGUF", "m-Q8_0.gguf")))

    def test_what_is_fetched_of_an_original_is_no_candidate(self):
        """Nothing of an original is installed: with `fetch ... <Y>` a driver that follows the `next:` lines would download a file of the original for nothing."""
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "dflash-m-Q4_0.gguf": blob("q4")})
        self.run_command("find", NAME, "qwen", "--originals")
        self.assertEqual(self.fetch_next("a/Qwen-GGUF", "Q4_0"), "next: scripts/overgear fetch %s a/Qwen-GGUF Q8_0" % NAME)
        self.assertEqual(self.fetch_next("a/Qwen-GGUF", "Q8_0"), "next: scripts/overgear duel %s --reference %s --candidate <Y>=<the file to install, of another find>" % (
            NAME, os.path.join(self.models, "Qwen-GGUF", "m-Q8_0.gguf")))

    def test_a_file_that_only_the_second_llama_cpp_reads_gets_the_engine_on_the_duel_line(self):
        for engine, architectures in (("llama-vulkan", ["llama"]), ("llama-next-vulkan", ["llama", "nemo-moe"])):
            build = os.path.join(self.tmp, "builds", engine)
            os.makedirs(os.path.join(build, "bin"))
            with open(os.path.join(build, "architectures.txt"), "w", encoding="utf-8") as handle:
                handle.write("\n".join(architectures) + "\n")
            self.config.setdefault("llama", {})[engine] = {"server_bin": os.path.join(build, "bin", "llama-server")}
        self.fake.add_repo("a/Nano-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "m-Q4_K_M.gguf": blob("q4")})
        self.run_command("find", NAME, "nano")
        self.fetch_next("a/Nano-GGUF", "Q8_0")
        with mock.patch.object(find, "_architecture", return_value="nemo-moe"):
            line = self.fetch_next("a/Nano-GGUF", "Q4_K_M")
        self.assertTrue(line.endswith(" --engine llama-next-vulkan"), line)
        with mock.patch.object(find, "_architecture", return_value="llama"):
            self.assertNotIn("--engine", self.fetch_next("a/Nano-GGUF", "Q4_K_M"))

    def test_with_no_reference_in_any_repository_fetch_says_so_and_prints_no_next(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q4_K_M.gguf": blob("q4"), "m-IQ3_XXS.gguf": blob("iq3")})
        self.run_command("find", NAME, "qwen")
        line = self.fetch_next("a/Qwen-GGUF", "Q4_K_M")
        self.assertRegex(line, r"^no repository of find f1 lists a reference file")
        self.assertNotIn("next:", line)

    def test_a_second_file_of_one_word_is_fetched_by_the_name_the_find_gave_it_without_regard_to_case(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"Model-Q4_0.gguf": blob("aa"), "Model-Q4_0_4_4.gguf": blob("bb")})
        self.assertEqual(sorted(self.find()["repos"][0]["quants"]), ["Q4_0", "Q4_0 (Model-Q4_0_4_4.gguf)"])
        code, out, err = self.run_command("fetch", NAME, "a/Qwen-GGUF", "q4_0 (model-q4_0_4_4.gguf)")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("file: %s" % os.path.join(self.models, "Qwen-GGUF", "Model-Q4_0_4_4.gguf"), out)

    def test_fetch_with_a_mistake_is_one_line_and_exit_1(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8")})
        self.run_command("find", NAME, "qwen")
        code, out, err = self.run_command("fetch", NAME, "a/Qwen-GGUF", "Q2_K")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*Q2_K")
        self.assertEqual(err.count("\n"), 1)

    def test_fetch_takes_mmproj_as_a_flag(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "mmproj-m-F16.gguf": blob("v")})
        self.run_command("find", NAME, "qwen")
        code, out, err = self.run_command("fetch", NAME, "a/Qwen-GGUF", "Q8_0", "--mmproj")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("file: %s" % os.path.join(self.models, "Qwen-GGUF", "mmproj-m-F16.gguf"), out)


class ReferenceTest(FindBase):
    """REFERENCE.md explains every key of the files a find writes (the files are the real ones, made on the fake)."""

    def test_the_keys_of_the_find_files_are_explained(self):
        self.fake.add_repo("a/Qwen-GGUF", SHA_A, {"m-Q8_0.gguf": blob("q8"), "mmproj-m-F16.gguf": blob("v")}, tags=["heretic"])  # an abliterated repository has every key
        self.find()
        self.fetch("a/Qwen-GGUF", "Q8_0")
        told = "".join(section("REFERENCE.md", heading) for heading in ("Files of a find", "FIND.json", "FETCH.json"))
        found = read_json(self.dossier("FIND.json"))
        fetched = read_json(self.dossier("FETCH.json"))
        keys = set(found) | set(found["models"][0]) | set(found["repos"][0]) | set(found["repos"][0]["quants"]["Q8_0"]) | set(fetched[0]) | set(fetched[0]["files"][0])
        self.assertEqual(sorted(key for key in keys if "`%s`" % key not in told), [])
        for name in sorted(os.listdir(self.dossier())):
            self.assertIn("`%s`" % name, told, name)


if __name__ == "__main__":
    unittest.main()

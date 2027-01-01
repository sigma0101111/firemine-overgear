"""overgear.leftovers: which files nobody uses any more, and the removal of a list that the user was shown.

Nothing of the user's is read or deleted: the models folder, the launcher's registry and configuration, the campaigns and the lab are made up in the temporary folder of test_code.py's base, whose
trees are worktrees of a small checkout of its own. What an upgrade writes in UPGRADE.json is written here by hand."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
from unittest import mock

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import campaign, cli, code, exams, leftovers, paths, trees, variants

from tests.launcher import fixtures
from .documents import section
from .test_code import CORE_FIVE, CodeBase
from .test_trees import PATCH_ONE, PATCH_TWO, git, read, write

DAY_S = 24 * 3600


class LeftoversBase(CodeBase):
    def setUp(self):
        super().setUp()
        self.now = time.time()
        self.models = os.path.join(self.scratch, "models")
        os.makedirs(self.models)
        write(self.scratch, "config.json", json.dumps({**json.loads(read(self.scratch, "config.json")), "models_dir": self.models}))
        os.environ.update(XDG_CACHE_HOME=os.path.join(self.scratch, "cache"), FIREMINE_CONFIG=os.path.join(self.scratch, "config.json"))  # CodeBase puts the environment back
        self.config = firemine_config.load()
        self.registry = Registry(self.config["data_dir"])
        write(self.scratch, "exams/an-exam.json", "{}")
        patcher = mock.patch.object(exams, "EXAMS_DIR", os.path.join(self.scratch, "exams"))
        patcher.start()
        self.addCleanup(patcher.stop)

    # ---- model files, and who uses them

    def facts(self, path):
        """What an upgrade records of a file that it brought."""
        found = os.stat(path)
        return {"path": path, "bytes": found.st_size, "mtime_ns": found.st_mtime_ns}

    def model(self, name, text="weights"):
        write(self.models, name, text)
        return self.facts(os.path.join(self.models, name))

    def offered(self, *files):
        return [item["path"] for item in leftovers.models(list(files), self.config)]

    def register(self, path, **fields):
        name = os.path.basename(path)
        return self.registry.add({"id": name.lower(), "name": name, "path": path, "files": [path], **fields})["id"]

    def upgrade(self, name, state, **fields):
        record = {"id": name, "state": state, "slug": None, "asked": {"words": "un modello", "path": None, "campaign": None}, "brought": [], "files": [], "reference": None, "drafter": None,
                  "ask": None, **fields}
        write(self.lab, f"upgrades/{name}/UPGRADE.json", json.dumps(record))

    @staticmethod
    def brought(*files):
        return [{"repo": "someone/Model-GGUF", "quant": "Q4_K_M", "files": list(files), "bytes": sum(file["bytes"] for file in files)}]

    def campaign(self, slug, path, adopt="pending"):
        found = campaign.Campaign.create(paths.campaign_root(), path, "Q4_K_M", 4096, slug)
        self.adopt(found, adopt)
        return found

    @staticmethod
    def adopt(found, status):
        found.state["phases"]["adopt"]["status"] = status
        found.save()

    # ---- the builds of the lab

    def a_home(self, name, older=False, days=30.0, **record):
        """The home of a variant with a build and no tree, whose record is `days` old: in `variant/`, or in the home itself as before (`older`). Returns the home."""
        place = "code" if re.fullmatch("c[0-9]+", name) else "variants"
        home = os.path.join(self.lab, place, name)
        inside = home if older else os.path.join(home, "variant")
        write(inside, "build/strata", "engine\n")
        write(inside, "build.log", "built\n")
        write(inside, "VARIANT.json", json.dumps({"id": name, "family": "fake", "flavour": None, "tree": None, "binaries": {"exe": os.path.join(inside, "build", "strata")}, "sha256": "0" * 64,
                                                  **record}))
        if place == "code":
            write(home, "JOB.json", json.dumps({"id": name, "state": "passed", "variant": name}))
        self.age(home, days)
        return home

    def age(self, home, days=30.0, names=("VARIANT.json", "variant/VARIANT.json", "tree")):
        """The home as if it had been made `days` ago: its record and, when there is one, its tree with every file in it. With `names`, these alone."""
        for path in (os.path.join(home, name) for name in names):
            for each in [os.path.join(folder, name) for folder, _, files in os.walk(path) for name in files] or [path]:
                if os.path.lexists(each):
                    os.utime(each, (self.now - days * DAY_S,) * 2)

    def job(self, change=CORE_FIVE, attempt=False):
        """A code job that passed a month ago, with its tree and its build; returns its home and its record. With `attempt` a session made it, and the text of its change is in `attempts/1/diff.patch` too."""
        job = self.make()
        with open(os.path.join(job["tree"]["dest"], "src", "core.c"), "ab") as handle:
            handle.write(change.encode("utf-8", "surrogateescape"))
        if attempt:
            code.set_state(job, "ready")
            self.attempt(job, "nothing")  # it finds the change there, and adds nothing to it
        else:
            code.build(job["id"], note=self.notes.append)
        code.set_state(code.load(job["id"]), "passed")
        self.age(self.job_dir(job))
        return self.job_dir(job), variants.load(job["id"])

    def make_again(self, home):
        """Somebody makes the tree of the home again, ten days ago, and writes a file in it. Nothing is built from it."""
        trees.make_tree("fake", os.path.join(home, "tree"), [PATCH_ONE, PATCH_TWO])
        write(home, "tree/src/six.c", "int six(void);\n")
        self.age(home, 10, ["tree"])

    def new_checkout(self):
        """A build script removes the checkout and makes it again at another pin, and a new tree is made from it. Returns the tree, which git calls as it called the first one that was made from the old checkout."""
        shutil.rmtree(self.checkout)
        git(self.scratch, "init", "-q", self.checkout)
        write(self.checkout, "src/core.c", "int zero(void);\n")
        git(self.checkout, "add", "-A")
        git(self.checkout, "commit", "-q", "-m", "another pin")
        tree = os.path.join(self.lab, "variants", "new", "tree")
        git(self.checkout, "worktree", "add", "-q", "--detach", tree)
        return tree

    def cut(self, place, name, effect=KeyboardInterrupt):
        """The machine goes off during a removal of all that `builds` lists, when it calls `place.name`."""
        with mock.patch.object(place, name, side_effect=effect), self.assertRaises(KeyboardInterrupt):
            leftovers.remove(leftovers.builds(self.now), self.config)

    def builds(self):
        return [os.path.basename(item["path"]) for item in leftovers.builds(self.now)]

    def snapshot(self, *folders):
        """Every file under the folders, with its bytes."""
        found = {}
        for folder in folders:
            for root, _, names in os.walk(folder):
                for name in names:
                    with open(os.path.join(root, name), "rb") as handle:
                        found[os.path.join(root, name)] = handle.read()
        return found

    @staticmethod
    def overgear(*argv):
        """A command: (its exit code, what it printed, what it said of a refusal)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            done = cli.main(list(argv))
        return done, out.getvalue(), err.getvalue()

    def clean(self, *args):
        return self.overgear("clean", *args)

    def list_file(self):
        return json.loads(read(self.lab, "CLEAN.json"))


class ModelsTest(LeftoversBase):
    def test_what_a_registered_model_uses_is_never_offered(self):
        folder = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        os.makedirs(folder)
        first = fixtures.qwen4_gguf(folder)
        second = first.replace("-00001-of-", "-00002-of-")
        drafter = fixtures.dflash2_gguf(folder, "small.gguf")
        checkpoint = fixtures.dflash2_checkpoint(os.path.join(self.models, "DFlash2"))
        projector = self.model("Qwen4-35B-A3B-GGUF/mmproj-Qwen4-35B-A3B-BF16.gguf")["path"]
        words, lora, nobody = self.model("Words/words.bin"), self.model("Pictures/loras/style.safetensors"), self.model("Old/old.gguf")
        found = self.registry.describe(first)
        self.registry.add(found)
        self.registry.set_start(found["id"], {"engine": "llama-vulkan", "options": {}, "config_patch": {"llama-vulkan": {"extra_args": ["--draft-vocab=" + words["path"], "-v"]}}})
        self.register("/m/picture.gguf", media={"watch": [os.path.join(self.models, "Pictures", "loras")]})
        registry = read(self.config["data_dir"], "registry.json")
        for path in (drafter, checkpoint, projector):
            self.assertNotIn(path, registry)  # the launcher finds it by itself
        used = [first, second, drafter, checkpoint, os.path.join(os.path.dirname(checkpoint), "config.json"), projector]
        self.assertEqual(leftovers.models([*map(self.facts, used), words, lora, nobody], self.config), [{"kind": "model", **nobody}])
        self.assertEqual(leftovers.models([nobody], {**self.config, "engine": {"args": ["-md", nobody["path"]]}}), [])  # nor what the configuration names

    def test_a_file_that_a_link_leads_to_is_in_use(self):
        whole, argument, second, nobody = (self.model(name) for name in ("New/new.gguf", "His words/words.bin", "Small/small.gguf", "Old/old.gguf"))
        linked = os.path.join(self.scratch, "shortcut")
        os.symlink(self.models, linked)
        entry = self.register(os.path.join(linked, "New", "new.gguf"))
        self.registry.set_start(entry, {"engine": "llama-vulkan", "options": {}, "config_patch": {"llama-vulkan": {"extra_args": [f"--draft-vocab={linked}/His words/words.bin"]}}})
        self.config = {**self.config, "engine": {"command": f"server -m {linked}/New/new.gguf -md {linked}/Small/small.gguf"}}
        self.assertEqual(self.offered(whole, argument, second, nobody), [nobody["path"]])

    def test_the_folder_of_the_models_may_be_on_another_disk(self):
        """The configuration names a link to it: the files are still judged, however the record spells their paths, and only what is behind a link inside it is not."""
        linked = os.path.join(self.scratch, "shortcut")
        os.symlink(self.models, linked)
        self.config = {**self.config, "models_dir": linked}
        by_link, by_disk, nobody = self.model("A/a.gguf"), self.model("B/b.gguf"), self.model("C/c.gguf")
        self.register(os.path.join(linked, "A", "a.gguf"))
        self.register(by_disk["path"])
        os.symlink(os.path.join(self.models, "C"), os.path.join(self.models, "D"))
        names = ((by_link, "A/a.gguf"), (by_disk, "B/b.gguf"), (nobody, "C/c.gguf"), (nobody, "D/c.gguf"))
        items = [{"kind": "model", **file, "path": os.path.join(linked, name)} for file, name in names]
        self.assertEqual(leftovers.models(items, self.config), items[2:3])
        self.assertEqual(leftovers.remove(items, self.config)[0], items[2:3])
        self.assertEqual(sorted(os.listdir(self.models)), ["A", "B", "D"])

    def test_of_two_drafters_that_fit_one_may_go_and_the_other_is_then_in_use(self):
        folder = os.path.join(self.models, "Qwen4-35B-A3B-GGUF")
        os.makedirs(folder)
        self.registry.add(self.registry.describe(fixtures.qwen4_gguf(folder)))
        pair = [self.facts(fixtures.dflash2_gguf(folder, name)) for name in ("a.gguf", "b.gguf")]
        items = leftovers.models(pair, self.config)
        self.assertEqual([item["path"] for item in items], [file["path"] for file in pair])  # the launcher takes neither
        removed, kept = leftovers.remove(items, self.config)
        self.assertEqual(removed, items[:1])
        self.assertEqual([item["path"] for item in kept], [pair[1]["path"]])
        self.assertIn("serve a «", kept[0]["why"])
        self.assertTrue(os.path.isfile(pair[1]["path"]))

    def test_a_file_that_is_not_the_downloaded_one_is_never_offered(self):
        file, other = self.model("New/new.gguf"), self.model("New/other.gguf")
        self.assertEqual(leftovers.models([file, file], self.config), [{"kind": "model", **file}])  # `other` is not in the record
        for what, recorded in (("another size", {**file, "bytes": file["bytes"] + 1}), ("another time", {**file, "mtime_ns": file["mtime_ns"] - 1}),
                               ("gone", {**file, "path": file["path"] + "x"}), ("a folder", self.facts(os.path.dirname(file["path"])))):
            with self.subTest(what):
                self.assertEqual(self.offered(recorded), [])
        removed, kept = leftovers.remove([{"kind": "model", **file, "bytes": 1}, {"kind": "photo", **other}], self.config)
        self.assertEqual((removed, [item["why"] for item in kept]), ([], ["non è più il file della lista", "non so che cosa sia"]))
        self.assertTrue(os.path.isfile(file["path"]) and os.path.isfile(other["path"]))

    def test_nothing_behind_a_link_or_outside_the_models_is_offered(self):
        inside = self.model("New/new.gguf")
        write(self.scratch, "elsewhere/his.gguf", "his")
        write(self.scratch, "models-old/his.gguf", "his")
        his = os.path.join(self.scratch, "elsewhere", "his.gguf")
        os.symlink(his, os.path.join(self.models, "New", "link.gguf"))
        os.symlink(os.path.dirname(his), os.path.join(self.models, "Linked"))
        os.symlink(self.models, os.path.join(self.scratch, "shortcut"))
        spelled = [his, os.path.join(self.scratch, "models-old", "his.gguf"), os.path.join(self.models, "..", "elsewhere", "his.gguf"),
                   os.path.join(self.models, "New", "link.gguf"), os.path.join(self.models, "Linked", "his.gguf"),
                   os.path.join(self.models, "Old", "..", "New", "new.gguf"), os.path.join(self.scratch, "shortcut", "New", "new.gguf"), os.path.relpath(inside["path"])]
        os.makedirs(os.path.join(self.models, "Old"))
        before = self.snapshot(self.scratch)
        for path in spelled:
            with self.subTest(path):
                item = self.facts(path)
                self.assertEqual(self.offered(item), [])
                removed, kept = leftovers.remove([{"kind": "model", **item}], self.config)
                self.assertEqual((removed, len(kept)), ([], 1))
        os.unlink(os.path.join(self.lab, "CLEAN.lock"))
        self.assertEqual(self.snapshot(self.scratch), before)

    def test_a_cut_download_offers_its_part(self):
        whole = os.path.join(self.models, "New", "new.gguf")
        recorded = {"path": whole, "bytes": 100, "mtime_ns": None}
        self.assertEqual(self.offered(recorded), [])  # nothing of it came
        part = self.model("New/new.gguf.part", "half")
        items = leftovers.models([recorded], self.config)
        self.assertEqual(items, [{"kind": "model", **part}])
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertFalse(os.path.exists(os.path.dirname(whole)))
        self.model("New/new.gguf", "x" * 100)  # whole, and of a time that nobody wrote down
        self.assertEqual(self.offered(recorded), [])

    def test_what_an_open_upgrade_will_use_is_never_offered(self):
        original, other = self.model("Original/original.gguf"), self.model("Other/other.gguf")
        both = [original["path"], other["path"]]
        self.upgrade("u1", "failed", brought=self.brought(original, other))
        self.assertEqual(self.offered(original, other), both)
        for state in ("running", "asks", "paused", "waits"):
            with self.subTest(state=state):  # the file that its question offers is not kept by the question
                self.upgrade("u2", state, uses=[original["path"]], ask={"id": "u2-q1", "what": "disk", "names": {"files": [other["path"]], "bytes": other["bytes"]}})
                self.assertEqual(self.offered(original, other), [other["path"]])
        for field, value in (("brought", self.brought(original)), ("files", [{"label": "Q4", "path": original["path"], "quant": "Q4_K_M", "size": 7}]),
                             ("reference", {"path": original["path"], "original": True}), ("drafter", {"path": original["path"]}),
                             ("asked", {"words": "un file", "path": original["path"], "campaign": None})):
            with self.subTest(field=field):
                self.upgrade("u2", "asks", **{field: value})
                self.assertEqual(self.offered(original, other), [other["path"]])
        self.upgrade("u2", "waits")  # it has chosen nothing yet: a model can wait for months
        self.assertEqual(self.offered(original, other), both)
        for state in ("done", "failed", "stopped"):
            with self.subTest(state=state):
                self.upgrade("u2", state, uses=both)
                self.assertEqual(self.offered(original, other), both)

    def test_a_record_that_cannot_be_read_keeps_every_model(self):
        file = self.model("New/new.gguf")
        item = {"kind": "model", **file}
        self.assertEqual(leftovers.models([file], self.config), [item])
        registry = os.path.join(self.config["data_dir"], "registry.json")
        for path, text in ((os.path.join(self.lab, "upgrades", "u3", "UPGRADE.json"), '{"state": "do'), (os.path.join(self.lab, "upgrades", "u3", "UPGRADE.json"), "[]"),
                           (os.path.join(paths.campaign_root(), "cut", "stato.json"), ""), (registry, '{"schema_version": 1, "models": '), (registry, None)):
            with self.subTest(path=path, text=text):
                before = self.snapshot(os.path.dirname(path))
                if text is None:  # with no registry every model would look unused
                    os.unlink(path)
                else:
                    write(os.path.dirname(path), os.path.basename(path), text)
                self.assertEqual(leftovers.models([file], self.config), [])
                removed, kept = leftovers.remove([item], self.config)
                self.assertEqual(removed, [])
                self.assertIn(path, kept[0]["why"])
                shutil.rmtree(os.path.dirname(path))
                for name, data in before.items():
                    write(os.path.dirname(name), os.path.basename(name), data.decode())
        self.assertEqual(leftovers.models([file], self.config), [item])

    def test_a_model_of_several_parts_is_in_use_whole(self):
        parts = [self.model(f"Big/big-Q4-0000{n}-of-00003.gguf") for n in (1, 2, 3)]
        cut = self.model("Big/big-Q4-00003-of-00003.gguf.part")
        others = [self.model(name) for name in ("Big/big-Q4-00001-of-00002.gguf", "Big/big-Q4.gguf", "Big/big-Q4-00001-of-00003.gguf-old")]
        self.campaign("big", parts[0]["path"])
        self.assertEqual(self.offered(*parts, cut, *others), [file["path"] for file in others])

    def test_the_files_of_an_upgrade_that_failed_are_offered(self):
        file = self.model("New/new.gguf")
        self.campaign("new", file["path"])
        self.assertEqual(self.offered(file), [])
        self.upgrade("u1", "failed", slug="new", brought=self.brought(file))
        self.assertEqual(self.offered(file), [file["path"]])  # the campaign that a failed install left behind is not in the way
        self.upgrade("u2", "running", slug=None, asked={"words": "new", "path": None, "campaign": "new"})  # another upgrade took it up
        self.assertEqual(self.offered(file), [])
        self.upgrade("u2", "stopped", slug="new")
        self.assertEqual(self.offered(file), [file["path"]])
        by_hand = self.campaign("by-hand", file["path"])
        self.assertEqual(self.offered(file), [])
        for status in ("done", "skipped"):
            self.adopt(by_hand, status)
            self.assertEqual(self.offered(file), [file["path"]])

    def test_a_folder_with_a_file_of_his_stays(self):
        shared, alone, deep = self.model("Shared/new.gguf"), self.model("Alone/alone.gguf"), self.model("Deep/UD-Q4/deep.gguf")
        write(self.models, "Shared/.directory", "his")
        items = leftovers.models([shared, alone, deep], self.config)
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertEqual(self.snapshot(self.models), {os.path.join(self.models, "Shared", ".directory"): b"his"})
        self.assertEqual(sorted(os.listdir(self.models)), ["Shared"])
        last = leftovers.models([self.model("last.gguf")], self.config)
        shutil.rmtree(os.path.join(self.models, "Shared"))
        self.assertEqual(leftovers.remove(last, self.config), (last, []))
        self.assertTrue(os.path.isdir(self.models))  # the folder of the models itself never goes


class BuildsTest(LeftoversBase):
    def test_a_build_that_an_open_dossier_names_is_kept(self):
        file = self.model("New/new.gguf")["path"]
        unfinished = self.make()
        base = code.base_variant_id(unfinished["tree"], unfinished["flavour"])
        open_, adopted, closed, gone = (self.campaign(slug, path, status) for slug, path, status in (
            ("open", file, "pending"), ("adopted", file, "done"), ("closed", file, "skipped"), ("gone", os.path.join(self.models, "gone.gguf"), "pending")))
        named = {
            "a campaign's state": ("v-state", os.path.join(open_.dir, "stato.json"), lambda name: {**open_.state, "best": {"w1": {"variant": name}}}),
            "a campaign's arm": ("v-arm", os.path.join(open_.dir, "arms-input", "a.json"), lambda name: {"engine": "llama-vulkan", "variant": name}),
            "a campaign's series": ("v-series", os.path.join(open_.dir, "series", "s1", "SERIES.json"), lambda name: {"arms": {"B": {"variant": name}}}),
            "a campaign's loop": ("v-loop", os.path.join(open_.dir, "improve", "IMPROVE.json"), lambda name: {"tried": {name: "slower"}}),
            "the loop of an adopted campaign": ("v-goes-on", os.path.join(adopted.dir, "improve", "IMPROVE.json"), lambda name: {"best": {"variant": name}}),
            "a batch": ("v-batch", os.path.join(self.lab, "batches", "b1", "BATCH.json"), lambda name: {"id": "b1", "state": "paused", "speed": [{"old_variant": name}]}),
            "a bump": ("v-bump", os.path.join(self.lab, "bumps", "p1", "BUMP.json"), lambda name: {"id": "p1", "state": "replayed", "final": {"cells": [{"old_variant": name}]}}),
            "a recipe": ("v-recipe", os.path.join(self.repo, "overgear", "recipes", "arch--engine--ram.json"), lambda name: {"entries": [{"variant": name}]}),
            "the registry": ("v-registry", os.path.join(self.config["data_dir"], "registry.json"),
                             lambda name: {"schema_version": 1, "models": [{"id": "m", "options": {"start": {"config_patch": {"exe": f"{self.lab}/variants/{name}/variant/build/strata"}}}}]}),
        }
        for what, (name, path, record) in named.items():
            write(os.path.dirname(path), os.path.basename(path), json.dumps(record(name)))
        names = [*(name for name, _, _ in named.values()), base, "an-exam-base", "an-exam-answer"]
        kept = [self.a_home(name) for name in names]
        for folder, record in ((closed.dir, "arms-input/a.json"), (gone.dir, "arms-input/a.json"), (adopted.dir, "arms-input/a.json")):  # what is over names nothing
            write(folder, record, json.dumps({"variant": "v-free"}))
        write(self.lab, "batches/b2/BATCH.json", json.dumps({"id": "b2", "state": "done", "speed": [{"old_variant": "v-free"}]}))
        for name, state in (("p2", "adopted"), ("p3", "failed"), ("p4", "undone")):
            write(self.lab, f"bumps/{name}/BUMP.json", json.dumps({"id": name, "state": state, "final": {"old": "v-free"}}))
        free = self.a_home("v-free")
        self.age(self.job_dir(unfinished))
        self.assertEqual(self.builds(), ["v-free"])
        for home in kept:
            with self.subTest(home=home):  # asked by its name, each says who uses it, and stays
                before = self.snapshot(home)
                removed, stays = leftovers.remove([{"kind": "build", **self.facts(home), "mtime_ns": self.facts(os.path.join(home, "variant", "VARIANT.json"))["mtime_ns"]}], self.config)
                self.assertEqual((removed, self.snapshot(home)), ([], before))
                self.assertIn("serve ", stays[0]["why"])
        self.assertTrue(os.path.isdir(os.path.join(free, "variant", "build")))

    def test_a_dossier_that_is_over_names_nothing(self):
        found = self.campaign("open", self.model("New/new.gguf")["path"])
        write(found.dir, "arms-input/a.json", json.dumps({"variant": "v1"}))
        write(self.lab, "batches/b1/BATCH.json", json.dumps({"state": "running", "old": "v2"}))
        write(self.lab, "bumps/p1/BUMP.json", json.dumps({"state": "adopting", "old": "v3"}))
        for name in ("v1", "v2", "v3"):
            self.a_home(name)
        self.a_home("c7")
        job = os.path.join(self.lab, "code", "c7")
        write(job, "JOB.json", json.dumps({"id": "c7", "state": "built", "variant": "c7"}))
        self.assertEqual(self.builds(), [])
        self.adopt(found, "skipped")
        self.assertEqual(self.builds(), ["v1"])
        write(self.lab, "batches/b1/BATCH.json", json.dumps({"state": "done", "old": "v2"}))
        write(self.lab, "bumps/p1/BUMP.json", json.dumps({"state": "adopted", "old": "v3"}))
        write(job, "JOB.json", json.dumps({"id": "c7", "state": "failed", "variant": "c7"}))
        self.assertEqual(self.builds(), ["v1", "v2", "v3", "c7"])
        os.unlink(os.path.join(job, "JOB.json"))  # nobody can say what became of the job
        self.assertEqual(self.builds(), ["v1", "v2", "v3"])

    def test_an_older_home_is_named_by_its_path_alone(self):
        for name in ("old-1", "old-2"):
            self.a_home(name, older=True)
        write(self.repo, "overgear/recipes/one.json", json.dumps({"variant": "old-1", "binary": f"{self.lab}/variants/old-2/build/strata"}))
        self.assertEqual(self.builds(), ["old-1"])  # `variants.load` finds no older one by its id: no record can mean it with that word

    def test_an_older_home_with_the_id_of_an_exam_is_offered(self):
        self.a_home("an-exam-base", older=True)  # `exams verify` builds it again, in `variant/`
        self.a_home("an-exam-answer")
        self.assertEqual(self.builds(), ["an-exam-base"])

    def test_a_build_of_this_week_is_kept(self):
        self.a_home("young", days=6.9)
        self.a_home("old", days=7.1)
        self.assertEqual(self.builds(), ["old"])
        # `exams verify` makes the tree of an older home again beside the record of the old build: it works there now
        home = self.a_home("again", older=True)
        tree = trees.make_tree("fake", os.path.join(home, "tree"), [PATCH_ONE])
        write(home, "VARIANT.json", json.dumps({"id": "again", "tree": tree}))
        self.age(home)
        self.assertEqual(self.builds(), ["again", "old"])
        os.utime(os.path.join(home, "tree", ".git"))
        self.assertEqual(self.builds(), ["old"])

    def test_what_a_build_in_use_runs_is_in_use(self):
        engine = self.a_home("engine", older=True)
        self.a_home("runner", days=1, binaries={"exe": os.path.join(engine, "build", "strata")})
        self.assertEqual(self.builds(), [])
        self.age(os.path.join(self.lab, "variants", "runner"))
        self.assertEqual(self.builds(), ["engine", "runner"])

    def test_the_list_says_what_goes(self):
        home, _ = self.job()
        write(home, "attempts/1/session.log", "x" * 5000)  # what the job left written stays, and is not counted
        write(home, "variant/build/deep/more.o", "y" * 1000)
        os.link(os.path.join(home, "variant", "build", "deep", "more.o"), os.path.join(home, "variant", "build", "twice.o"))
        goes = {**self.snapshot(os.path.join(home, "tree")), **self.snapshot(os.path.join(home, "variant", "build"))}
        self.assertEqual(leftovers.builds(self.now), [{"kind": "build", "path": home, "bytes": sum(map(len, goes.values())) - 1000,
                                                       "mtime_ns": os.stat(os.path.join(home, "variant", "VARIANT.json")).st_mtime_ns}])

    def test_a_link_is_never_followed(self):
        write(self.scratch, "elsewhere/build/his", "his")
        home = self.a_home("v1")
        shutil.rmtree(os.path.join(home, "variant", "build"))
        os.symlink(os.path.join(self.scratch, "elsewhere", "build"), os.path.join(home, "variant", "build"))
        os.symlink(self.a_home("v2"), os.path.join(self.lab, "variants", "v3"))
        self.assertEqual(self.builds(), ["v2"])
        items = leftovers.builds(self.now)
        self.assertEqual(leftovers.remove([{**items[0], "path": home}, {**items[0], "path": os.path.join(self.lab, "variants", "v3")}], self.config)[0], [])
        self.assertEqual(self.snapshot(os.path.join(self.scratch, "elsewhere")), {os.path.join(self.scratch, "elsewhere", "build", "his"): b"his"})


class RemoveTest(LeftoversBase):
    def test_the_change_of_a_tree_survives_it(self):
        home, built = self.job(change=CORE_FIVE + "/* a\r\nline, \udce8 and no end */")  # a carriage return, a byte that is no UTF-8, no line feed at the end
        write(home, "attempts/1/session.log", "what the session said")
        items = leftovers.builds(self.now)
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertEqual(sorted(os.listdir(home)), ["JOB.json", "TASK.md", "attempts", "variant"])
        self.assertEqual(sorted(os.listdir(os.path.join(home, "variant"))), ["VARIANT.json", "build.log", "change.patch"])
        self.assertNotIn(os.path.join(home, "tree"), self.worktrees())
        change = os.path.join(home, "variant", "change.patch")
        with open(change, "rb") as handle:
            text = handle.read().decode("utf-8", "surrogateescape")
        again = trees.make_tree("fake", os.path.join(self.lab, "again"), [PATCH_ONE, PATCH_TWO])
        self.assertTrue(trees.apply_change(again["dest"], text)["clean"])
        self.assertEqual(hashlib.sha256(trees.diff(again["dest"], again["base_commit"]).encode("utf-8", "surrogateescape")).hexdigest(), built["diff_sha256"])
        record = json.loads(read(home, "variant/VARIANT.json"))
        self.assertEqual({key: record[key] for key in built}, built)
        with self.assertRaises(variants.VariantError) as refused:
            variants.load("c1")
        self.assertEqual(str(refused.exception), f"variant c1 was cleaned on {record['cleaned'][:10]}: its change is in {change}, build it again")
        self.assertEqual(leftovers.builds(self.now + 60 * DAY_S), [])

    def test_a_tree_whose_change_cannot_be_read_is_kept(self):
        home, _ = self.job()
        write(home, "attempts/1/diff.patch", "what an earlier session changed\n")  # not the text that the record has the digest of
        items = leftovers.builds(self.now)
        self.assertEqual(len(items), 1)
        before = self.snapshot(home)
        with mock.patch.object(trees, "diff", side_effect=trees.TreeError("git diff failed")):
            removed, kept = leftovers.remove(items, self.config)
        self.assertEqual((removed, [item["why"] for item in kept]), ([], ["non riesco a leggere che cosa cambiava"]))
        shutil.rmtree(self.checkout)  # a new pin takes the old checkout away, and its trees lead nowhere
        self.assertEqual(leftovers.builds(self.now), [])  # what could not go is not offered
        self.assertEqual(leftovers.remove(items, self.config), ([], kept))
        self.assertEqual(self.snapshot(home), before)
        write(self.a_home("no-base"), "tree/src/his.c", "his")  # nor one whose record does not say what its tree was made at
        self.assertEqual(leftovers.builds(self.now), [])

    def test_a_tree_that_git_cannot_read_goes_when_its_change_is_known_without_it(self):
        """A new checkout knows none of the trees of the old one, and gives their names to its own. The record has the digest of what each changed: here the text of an attempt, which the job still has, and no text
        at all."""
        job, built = self.job(change=CORE_FIVE + "/* a\r\nline, \udce8 and no end */", attempt=True)
        base = os.path.join(self.lab, "variants", "base")
        variants.build("fake", trees.make_tree("fake", os.path.join(base, "tree"), [PATCH_ONE]), "base", None, False, note=self.notes.append)
        self.age(base)
        attempt = self.snapshot(os.path.join(job, "attempts"))
        change = attempt[os.path.join(job, "attempts", "1", "diff.patch")]
        self.assertEqual(hashlib.sha256(change).hexdigest(), built["diff_sha256"])
        new = self.new_checkout()
        write(new, "src/core.c", "int his(void);\n")
        self.assertEqual(read(job, "tree/.git"), read(new, ".git"))  # the link of the job's tree leads to the new one's directory; that of the base leads nowhere
        theirs = self.snapshot(new)
        write(job, "tree/src/__pycache__/tool.pyc", "")  # these two are newer than the record, and say nothing of the change
        self.age(job, 10, ["tree/.git"])
        items = leftovers.builds(self.now)
        self.assertEqual([item["path"] for item in items], [base, job])
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertEqual((self.snapshot(new), self.worktrees(), git(new, "status", "--porcelain")), (theirs, [self.checkout, new], " M src/core.c\n"))
        for home, text in ((base, b""), (job, change)):
            with self.subTest(home=home):
                self.assertFalse(os.path.exists(os.path.join(home, "tree")) or os.path.exists(os.path.join(home, "variant", "build")))
                self.assertEqual(self.snapshot(home)[os.path.join(home, "variant", "change.patch")], text)
                record = json.loads(read(home, "variant/VARIANT.json"))
                self.assertEqual((record["change"], record["cleaned"][:4].isdigit()), ("change.patch", True))
        self.assertEqual(self.snapshot(os.path.join(job, "attempts")), attempt)

    def test_a_tree_that_git_cannot_read_is_kept_when_it_is_not_the_one_that_was_built(self):
        """The digest is that of the tree that was built. One that was made again since (of a job that was cleaned, beside the record of an older build, after a removal that was cut) and one that somebody wrote in
        after the build have a change that no text says."""
        cleaned, begun, edited = (self.job(attempt=True)[0] for _ in range(3))
        items = leftovers.builds(self.now)
        self.assertEqual(leftovers.remove(items[:1], self.config), (items[:1], []))
        with mock.patch.object(shutil, "rmtree", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            leftovers.remove(items[1:2], self.config)
        self.age(begun, 20, ["variant/change.patch"])
        base = trees.make_tree("fake", os.path.join(self.lab, "base"), [PATCH_ONE, PATCH_TWO])
        older = self.a_home("older", older=True, tree=base, diff_sha256=hashlib.sha256(b"").hexdigest())
        for home in (cleaned, begun, older):
            self.make_again(home)
        self.age(cleaned)  # no tree of a cleaned job is the one that was built, whatever its files say
        write(edited, "tree/src/six.c", "int six(void);\n")
        homes = [older, cleaned, begun, edited]
        items = leftovers.builds(self.now)
        self.assertEqual([item["path"] for item in items], homes)  # git reads each of them: its change can be saved
        shutil.rmtree(self.checkout)
        before = self.snapshot(*homes)
        self.assertEqual(leftovers.builds(self.now), [])
        self.assertEqual(leftovers.remove(items, self.config), ([], [{**item, "why": "non riesco a leggere che cosa cambiava"} for item in items]))
        self.assertEqual(self.snapshot(*homes), before)

    def test_a_tree_that_git_can_read_is_read_whatever_the_record_says(self):
        """Somebody can work in a tree after its build: what the record and the attempts have is not all of its change then. Here he deletes a file, and no other one is newer."""
        home, _ = self.job(attempt=True)
        os.unlink(os.path.join(home, "tree", "src", "extra.c"))
        items = leftovers.builds(self.now)
        with mock.patch.object(trees, "diff", side_effect=trees.TreeError("Unable to create index.lock: File exists")):  # git finds the tree, and is only busy
            self.assertEqual([item["why"] for item in leftovers.remove(items, self.config)[1]], ["non riesco a leggere che cosa cambiava"])
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertIn("--- a/src/extra.c\n+++ /dev/null\n", read(home, "variant/change.patch"))

    def test_a_tree_that_git_does_not_remove_is_read_again_the_next_time(self):
        home, built = self.job()
        items = leftovers.builds(self.now)
        subprocess.run(["git", "-C", self.checkout, "worktree", "lock", os.path.join(home, "tree")], check=True)
        removed, kept = leftovers.remove(items, self.config)
        self.assertEqual((removed, [item["why"] for item in kept]), ([], ["i suoi sorgenti non si lasciano togliere"]))
        self.assertEqual(variants.load("c1"), built)  # all of it is there, and the record is the one before
        with open(os.path.join(home, "tree", "src", "core.c"), "a", encoding="utf-8") as handle:
            handle.write("/* what he wrote after that */\n")
        subprocess.run(["git", "-C", self.checkout, "worktree", "unlock", os.path.join(home, "tree")], check=True)
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertIn("what he wrote after that", read(home, "variant/change.patch"))

    def test_one_removal_at_a_time(self):
        """A second one could read the change of a tree that the first is deleting."""
        home = self.a_home("v1")
        items, done = leftovers.builds(self.now), []
        with open(os.path.join(self.lab, "CLEAN.lock"), "w", encoding="utf-8") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            waits = threading.Thread(target=lambda: done.append(leftovers.remove(items, self.config)))
            waits.start()
            waits.join(0.5)
            self.assertTrue(waits.is_alive() and os.path.isfile(os.path.join(home, "variant", "build", "strata")))
        waits.join()
        self.assertEqual(done, [(items, [])])

    def test_a_change_that_cannot_be_written_keeps_everything(self):
        home, _ = self.job()
        items, before = leftovers.builds(self.now), self.snapshot(home)
        with mock.patch.object(os, "replace", side_effect=OSError(28, "No space left on device")):
            removed, kept = leftovers.remove(items, self.config)
        self.assertEqual((removed, len(kept)), ([], 1))
        self.assertIn("non ci sono riuscito", kept[0]["why"])
        self.assertEqual(self.snapshot(home), before)

    def test_a_home_with_no_tree_loses_its_build_alone(self):
        for name, older in (("older", True), ("newer", False)):
            with self.subTest(name):
                home = self.a_home(name, older=older)
                inside = home if older else os.path.join(home, "variant")
                write(home, "notes.md", "his")
                items = leftovers.builds(self.now)
                self.assertEqual(leftovers.remove(items, self.config), (items, []))
                self.assertEqual(sorted({*os.listdir(home), *os.listdir(inside)} - {"variant"}), ["VARIANT.json", "build.log", "notes.md"])
                record = json.loads(read(inside, "VARIANT.json"))
                self.assertEqual((record["id"], record["cleaned"][:4].isdigit(), record["change"]), (name, True, None))
        with self.assertRaisesRegex(variants.VariantError, r"^variant newer was cleaned on [0-9-]{10}: build it again$"):
            variants.load("newer")

    def test_a_clean_that_was_cut_is_finished_by_the_next_one(self):
        """The machine goes off, or a file cannot be deleted, when a part of the tree is gone: the files go first, and the link to its checkout last. What is left is not read again, also when the tree is newer than
        its record (it was made again beside an older one) and when its link was written again since."""
        for error, gone in ((KeyboardInterrupt, ["src/core.c"]), (KeyboardInterrupt, ["src/core.c", ".git"]), (trees.TreeError, ["src/core.c"])):
            with self.subTest(error=error, gone=gone):
                home, _ = self.job()
                self.age(home, 25, ["tree"])
                items = leftovers.builds(self.now)

                def half(tree):
                    for name in gone:
                        os.unlink(os.path.join(tree, name))
                    raise error

                with mock.patch.object(trees, "remove_tree", side_effect=half), contextlib.suppress(KeyboardInterrupt):
                    self.assertEqual(leftovers.remove(items, self.config)[0], [])
                change = read(home, "variant/change.patch")
                self.assertIn("+" + CORE_FIVE, change)
                self.age(home, 20, ["variant/change.patch"])
                self.age(home, 10, ["tree/.git"])
                self.assertIn(home, self.clean()[1])  # a list offers what is left, and does not say that it is over
                self.assertEqual([item["path"] for item in leftovers.builds(self.now)], [home])
                self.assertEqual(leftovers.remove(items, self.config), (items, []))
                self.assertFalse(os.path.exists(os.path.join(home, "tree")))
                self.assertEqual(read(home, "variant/change.patch"), change)  # not the one of a tree with a file less
                self.assertEqual(json.loads(read(home, "variant/VARIANT.json"))["change"], "change.patch")

    def test_a_removal_that_was_cut_before_its_last_word_is_finished(self):
        """The machine goes off when all that goes has gone and the record does not say so yet. The same yes says it, and so does the removal of anything else and the next list."""
        def last(folder, rmtree=shutil.rmtree):
            rmtree(folder)
            raise KeyboardInterrupt

        another = {"kind": "model", "path": "/m/gone.gguf", "bytes": 1, "mtime_ns": 1}
        ways = {"the same yes": lambda items: leftovers.remove(items, self.config), "another removal": lambda items: leftovers.remove([another], self.config), "a list": lambda items: self.clean()}
        for way, finish in ways.items():
            for home, name, change in ((self.job()[0], "variant/VARIANT.json", "change.patch"), (self.a_home("older", older=True), "VARIANT.json", None)):
                with self.subTest(way, home=home):
                    items = [item for item in leftovers.builds(self.now) if item["path"] == home]
                    with mock.patch.object(shutil, "rmtree", side_effect=last), self.assertRaises(KeyboardInterrupt):
                        leftovers.remove(items, self.config)
                    left = self.snapshot(home)
                    self.assertFalse(json.loads(read(home, name)).get("cleaned"))
                    self.assertNotIn(home, [item["path"] for item in leftovers.builds(self.now)])
                    self.assertEqual(self.snapshot(home), left)  # who only asks what may go writes nothing
                    finish(items)
                    record = json.loads(read(home, name))
                    self.assertEqual((record["change"], record["cleaned"][:4].isdigit()), (change, True))
                    self.assertEqual({**self.snapshot(home), os.path.join(home, name): None}, {**left, os.path.join(home, name): None})
                    self.assertEqual(leftovers.remove(items, self.config)[1], [{**items[0], "why": "non c'è più niente da togliere"}])

    def test_what_is_written_in_a_tree_after_a_removal_was_cut_is_saved(self):
        """The text that the removal had saved says nothing of a tree that was made again since, nor of what somebody wrote in the one that it had not touched yet."""
        for place, name, again in ((shutil, "rmtree", True), (trees, "remove_tree", False)):
            with self.subTest(again=again):
                home, _ = self.job()
                self.cut(place, name)
                self.assertEqual((os.path.isdir(os.path.join(home, "tree")), json.loads(read(home, "variant/VARIANT.json"))["cleaned"]), (not again, None))
                self.age(home, 20, ["variant/change.patch"])
                if again:
                    self.make_again(home)
                else:
                    write(home, "tree/src/six.c", "int six(void);\n")
                items = leftovers.builds(self.now)
                self.assertEqual(leftovers.remove(items, self.config), (items, []))
                self.assertEqual(re.findall(r"^\+int (\w+)", read(home, "variant/change.patch"), re.M), ["six"] if again else ["five", "six"])

    def test_the_change_of_a_build_that_was_made_again_is_its_own(self):
        """A cleaned variant is made again at the same place, with another change: the old text says nothing of it, also while the record is still the cleaned one because the build did not end. It is not lost
        either when the removal is cut."""
        home, _ = self.job()
        leftovers.remove(leftovers.builds(self.now), self.config)
        for word, built in (("seven", False), ("eight", True)):
            with self.subTest(built=built):
                tree = trees.make_tree("fake", os.path.join(home, "tree"), [PATCH_ONE, PATCH_TWO])
                write(home, f"tree/src/{word}.c", f"int {word}(void);\n")
                if built:
                    variants.build("fake", tree, "c1", None, False, note=self.notes.append)
                    self.assertEqual(variants.load("c1")["id"], "c1")
                self.age(home)
                items = leftovers.builds(self.now)

                def half(tree):
                    os.unlink(os.path.join(tree, "src", f"{word}.c"))
                    raise KeyboardInterrupt

                with mock.patch.object(trees, "remove_tree", side_effect=half), self.assertRaises(KeyboardInterrupt):
                    leftovers.remove(items, self.config)
                self.assertEqual(leftovers.remove(items, self.config), (items, []))
                self.assertEqual(re.findall(r"^\+int (\w+)", read(home, "variant/change.patch"), re.M), [word])

    def test_the_commands_of_a_cleaned_job_say_where_its_change_is(self):
        home, _ = self.job()
        leftovers.remove(leftovers.builds(self.now), self.config)
        date = json.loads(read(home, "variant/VARIANT.json"))["cleaned"][:10]
        said = f"job c1 was cleaned on {date}: its tree is gone, and what it changed is in {os.path.join(home, 'variant', 'change.patch')}"
        for command in ("build", "diff"):
            with self.subTest(command):
                self.assertEqual(self.overgear("code", command, "c1"), (1, "", f"overgear: {said}\n"))
        done, shown, _ = self.overgear("code", "show", "c1")
        self.assertEqual((done, [line for line in shown.splitlines() if "tree" in line]), (0, [said]))
        trees.make_tree("fake", os.path.join(home, "tree"), [PATCH_ONE, PATCH_TWO])  # made again: it is there, whatever the record says
        self.assertIn(f"tree {home}/tree: healthy", self.overgear("code", "show", "c1")[1])
        self.assertEqual(self.overgear("code", "diff", "c1"), (0, "", ""))
        os.rename(self.checkout, self.checkout + ".away")  # and its files are there also when git cannot read them
        self.assertNoWordOfAChange("c1")
        os.rename(self.checkout + ".away", self.checkout)
        self.assertEqual(self.overgear("code", "build", "c1")[0], 0)

    def test_the_commands_of_a_job_whose_removal_was_cut_say_where_its_change_is(self):
        """The machine goes off when the tree has gone and the build has not, or in the middle of the tree, whose link is the first entry of its folder on a btrfs disk."""
        def half(tree):
            os.unlink(os.path.join(tree, ".git"))
            raise KeyboardInterrupt

        for name, place, effect in (("rmtree", shutil, KeyboardInterrupt), ("remove_tree", trees, half)):
            with self.subTest(name):
                home, _ = self.job()
                self.cut(place, name, effect)
                said = f"job {os.path.basename(home)} was cleaned: its tree is gone, and what it changed is in {home}/variant/change.patch"
                for command in ("build", "diff"):
                    self.assertEqual(self.overgear("code", command, os.path.basename(home)), (1, "", f"overgear: {said}\n"))
                self.assertIn(f"\n{said}\n", self.overgear("code", "show", os.path.basename(home))[1])
                shutil.rmtree(home)

    def assertNoWordOfAChange(self, code_id):
        """The commands say that the tree is gone in the words of any other tree, and name no file with its change."""
        for command in ("show", "build", "diff"):
            with self.subTest(command):
                _, out, err = self.overgear("code", command, code_id)
                self.assertIn(f"tree {self.lab}/code/{code_id}/tree is gone (", out + err)
                self.assertNotIn("cleaned", out + err)

    def test_a_tree_that_was_gone_before_the_cleaning_is_not_said_to_be_cleaned(self):
        home, _ = self.job()
        shutil.rmtree(os.path.join(home, "tree"))
        items = leftovers.builds(self.now)
        self.assertEqual(leftovers.remove(items, self.config), (items, []))
        self.assertIsNone(json.loads(read(home, "variant/VARIANT.json"))["change"])
        self.assertNoWordOfAChange("c1")


class CleanTest(LeftoversBase):
    def test_clean_deletes_only_the_list_that_was_shown(self):
        first, model = self.a_home("v1"), self.model("Old/old.gguf")
        done, said, _ = self.clean()
        self.assertEqual((done, said.splitlines()[-1]), (0, "next: scripts/overgear clean --yes l1"))
        self.assertIn(f"{first}: 0,0 GB", said)
        self.assertIn("In tutto 1 cartella, 0,0 GB", said)
        listed = self.list_file()
        self.assertEqual((listed["id"], listed["items"]), ("l1", leftovers.builds(self.now)))
        self.assertTrue(os.path.isfile(os.path.join(first, "variant", "build", "strata")))  # a list deletes nothing
        second = self.a_home("v2")
        write(self.lab, "CLEAN.json", json.dumps({**listed, "items": [*listed["items"], {"kind": "model", **model}]}))
        done, said, _ = self.clean("--yes", "l1")
        self.assertEqual(done, 0)
        self.assertIn(first, said)
        self.assertNotIn(second, said)
        self.assertFalse(os.path.exists(os.path.join(first, "variant", "build")))
        self.assertTrue(os.path.isfile(os.path.join(second, "variant", "build", "strata")))  # new since the list
        self.assertTrue(os.path.isfile(model["path"]))  # no model is `clean`'s to delete
        self.assertEqual(self.clean()[0], 0)
        self.assertEqual((self.list_file()["id"], [item["path"] for item in self.list_file()["items"]]), ("l2", [second]))
        before = self.snapshot(self.lab)
        for old in ("l1", "l3", ""):
            with self.subTest(old):
                self.assertEqual(self.clean("--yes", old), (1, "", "overgear: la lista è cambiata: guarda quella nuova con clean\n"))
        self.assertEqual(self.snapshot(self.lab), before)

    def test_a_list_that_is_shown_during_a_removal_keeps_its_name(self):
        first = self.a_home("v1")
        self.clean()
        second = self.a_home("v2")
        shown = []

        def and_a_list(items, config, remove=leftovers.remove):
            shown.append(self.clean()[1])
            return remove(items, config)

        with mock.patch.object(leftovers, "remove", side_effect=and_a_list):
            self.assertIn(f"Tolta {first}", self.clean("--yes", "l1")[1])
        self.assertIn(f"{second}: ", shown[0])
        self.assertIn("clean --yes l2\n", shown[0])
        third = self.a_home("v3")
        done, said, _ = self.clean("--yes", "l2")  # the list that he saw, and no other
        self.assertEqual((done, f"Tolta {second}" in said, third in said), (0, True, False))
        self.assertIn(f"{third}: ", self.clean()[1])
        self.assertEqual(self.list_file()["id"], "l3")

    def test_nobody_else_writes_a_list_between_its_number_and_its_items(self):
        """Another process holds the lock, and shows a list of its own, when a removal comes to write what is left of l1 and when a list comes to take its number."""
        self.a_home("v1")
        self.clean()
        for args, theirs, last in ((("--yes", "l1"), "l2", "l2"), ((), "l3", "l4")):
            with (self.subTest(args), mock.patch.object(leftovers, "remove", side_effect=lambda items, config: (items, [])),
                  open(os.path.join(self.lab, "CLEAN.lock"), "w", encoding="utf-8") as other):
                fcntl.flock(other, fcntl.LOCK_EX)
                waits = threading.Thread(target=self.clean, args=args)
                waits.start()
                waits.join(0.5)
                self.assertTrue(waits.is_alive())
                write(self.lab, "CLEAN.json", json.dumps({"id": theirs, "at": "now", "items": []}))
                fcntl.flock(other, fcntl.LOCK_UN)
                waits.join()
            self.assertEqual(self.list_file()["id"], last)

    def test_a_list_finishes_a_removal_that_was_cut_and_touches_no_other_record(self):
        cut, whole = self.a_home("v1", change=None), self.a_home("v2")
        cleaned, by_hand = self.a_home("v3", change=None, cleaned="2026-12-01T10:00:00+01:00"), self.a_home("v4")
        for home in (cut, cleaned, by_hand):
            shutil.rmtree(os.path.join(home, "variant", "build"))
        others = self.snapshot(whole, cleaned, by_hand)
        for mode, finished in ((0o500, False), (0o700, True)):  # a record that cannot be written does not stop the list
            with self.subTest(finished=finished):
                os.chmod(os.path.join(cut, "variant"), mode)
                self.assertIn(f"{whole}: ", self.clean()[1])
                self.assertEqual("cleaned" in json.loads(read(cut, "variant/VARIANT.json")), finished)
        self.assertEqual(self.snapshot(whole, cleaned, by_hand), others)

    def test_a_lab_that_cannot_be_written_is_said(self):
        home = self.a_home("v1")
        items = leftovers.builds(self.now)
        os.makedirs(os.path.join(self.lab, "CLEAN.lock"))
        why = f"non riesco a scrivere {os.path.join(self.lab, 'CLEAN.lock')} (Is a directory)"
        self.assertEqual(self.clean(), (1, "", f"overgear: {why}\n"))
        self.assertEqual(leftovers.remove(items, self.config), ([], [{**items[0], "why": why}]))
        self.assertTrue(os.path.isfile(os.path.join(home, "variant", "build", "strata")))

    def test_what_came_into_use_after_the_list_is_kept_and_said(self):
        homes = [self.a_home(name) for name in ("v1", "v2", "v3")]
        self.clean()
        write(self.lab, "batches/b1/BATCH.json", json.dumps({"id": "b1", "state": "waiting", "speed": [{"old_variant": "v2"}]}))
        write(homes[2], "variant/VARIANT.json", json.dumps({"id": "v3", "built": "just now"}))
        self.age(homes[2], 20)
        before = self.snapshot(*homes[1:])
        done, said, _ = self.clean("--yes", "l1")
        self.assertEqual(done, 0)
        self.assertIn(f"Tolta {homes[0]}: 0,0 GB", said)
        self.assertIn(f"Resta {homes[1]}: serve al gruppo di prove b1, che non è finito", said)
        self.assertIn(f"Resta {homes[2]}: è stata rifatta dopo la lista", said)
        self.assertEqual(self.snapshot(*homes[1:]), before)
        self.assertEqual([(item["path"], item["why"][:9]) for item in self.list_file()["items"]], [(homes[1], "serve al "), (homes[2], "è stata r")])  # the list has what is left of it

    def test_a_second_clean_finds_nothing(self):
        self.job()
        self.a_home("older", older=True)
        self.clean()
        done, said, _ = self.clean("--yes", "l1")
        self.assertEqual((done, said.count("Tolta ")), (0, 2))
        self.assertEqual(self.clean(), (0, "Non c'è niente da togliere.\n", ""))
        self.assertEqual(self.list_file()["items"], [])
        self.assertEqual(self.clean("--yes", "l1")[0], 1)  # the list that he pressed is over

    def test_a_record_that_cannot_be_read_stops_clean(self):
        self.a_home("v1")
        for path in ("batches/b1/BATCH.json", "bumps/p1/BUMP.json", "code/c9/JOB.json", "../cache/firemine/overgear/cut/stato.json"):
            with self.subTest(path):
                broken = os.path.normpath(os.path.join(self.lab, path))
                write(os.path.dirname(broken), os.path.basename(broken), "{")
                self.assertEqual(leftovers.builds(self.now), [])
                self.assertEqual(self.clean(), (1, "", f"overgear: non riesco a leggere {broken}: finché è così non tolgo niente\n"))
                shutil.rmtree(os.path.dirname(broken))
        write(self.a_home("v2"), "variant/VARIANT.json", "{")  # the record of a build that cannot be read keeps that build alone
        self.assertEqual(self.builds(), ["v1"])

    def test_the_reference_explains_the_list_and_what_stays_of_a_build(self):
        cleaned, kept = self.a_home("v1"), self.a_home("v2")
        self.clean()
        listed = self.list_file()
        write(self.lab, "batches/b1/BATCH.json", json.dumps({"state": "waiting", "old": "v2"}))
        self.clean("--yes", "l1")
        added = set(json.loads(read(cleaned, "variant/VARIANT.json"))) - set(json.loads(read(kept, "variant/VARIANT.json")))
        self.assertEqual(added, {"change", "cleaned"})
        told = section("REFERENCE.md", "overgear clean")
        self.assertEqual([key for key in {*listed, *listed["items"][0], *self.list_file()["items"][0], *added} if f"`{key}`" not in told], [])

    def test_the_executor_does_not_clean(self):
        home = self.a_home("v1")
        self.clean()
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for args in ((), ("--yes", "l1")):
                done, said, why = self.clean(*args)
                self.assertEqual((done, said), (1, ""))
                self.assertIn("clean", why)
        self.assertTrue(os.path.isfile(os.path.join(home, "variant", "build", "strata")))

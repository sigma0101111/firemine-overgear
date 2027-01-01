"""Tests of `upgrade`: a model from the words that the user typed to its campaign, with nobody to drive it.

The runner is the real one, and so are `find`, `fetch` and `new`, which run in this process. The site is five functions of `overgear.hf` (`Site`): it publishes GGUF files with a real header and sparse
tensors, so that a file of 17 GB is 17 GB to everything that reads its size and takes nothing of the disk. The launcher's own matrix judges them on the fake machine of test_gate.py, an RX 7900 XTX whose
card has 24.1 GB for an engine. What needs the card or hours (a duel, the build of its tool, a pin bump) is played by the hands of the test (`FakeHands`), which leave on the disk what the real commands
leave there. No network, no engine and no detached job.
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from collections import namedtuple
from unittest import mock

from firemine import config as firemine_config, gguf, httpd
from firemine.registry import Registry
import overgear.night  # noqa: F401 (its hands are a class of `upgrade.Hands`, which the tests replace: it must be made before)
from overgear import batch, board, bump, bumpadopt, bumpfile, bumpjudge, campaign, choose, cli, clues, duel, find, fsio, gate, hf, jobs, launcher, leftovers, memfit, numerics, paths, powerlog, prscout, remedies, scout, trees, upgrade, upgrademeasure
from tests.launcher import fixtures, test_media

from . import fast
from .documents import doc as document, flat, items, section
from .fake_hf import SHA, FakeHf
from .test_arms import ArmsBase

GB, MIB = 10**9, 2**20
DISK = namedtuple("DiskUsage", "total used free")
ORIGINAL, FREE = "maker/Test-Model-7B-GGUF", "free/Test-Model-7B-heretic-GGUF"
FILE_TYPES = {"Q8_0": 7, "Q6_K": 18, "Q5_K_M": 17, "Q5_K_S": 16, "Q4_K_M": 15, "Q4_K_S": 14, "IQ3_M": 27, "IQ1_S": 24}
# What an engine may hold of the fake card: its 24,560 MiB less what the desktop holds, the margin for it and the reserve of the driver.
ROOM = (24560 - 668 - 384 - 512) * MIB
LAST, KEEP, MADE_ROOM = "Lascia stare, resta il modello di prima", "Tieni tutto", "Ho fatto spazio io: riprova"
AWAIT = "Aspettalo: ci riprovo ogni giorno"  # an answer of `name`, for a model that is not out yet
UNKNOWN = "Non trovo nessun modello che si chiami «%s». Scrivi solo il nome del modello, senza contesto né altre parole."  # the question that has `AWAIT` and no model
LEAVE = "Lascia stare, il modello resta installato"  # the last answer of a pause that came once the model was installed
FINAL = {"jobs": {}, "batch": "b1", "series": {}, "cells": {}, "numerics": {}}  # of a bump whose measurements are made
REAL_SITE = {name: getattr(hf, name) for name in ("search", "revision", "files", "header", "download")}  # what `Site` stands in for
REAL_PHASES = upgrade.Runner._phases  # what `no_phases` stands in for
REAL_NEEDED, REAL_LOOK = memfit.needed, upgrademeasure.look_again  # an architecture that was started here before, in every test but those of test_upgrademeasure.py
# What only a programmer knows: no sentence that the user reads has one of these words.
PROGRAMMERS = re.compile(r"\b(?:gguf|kl\d*|drafter|dflash|repositor\w*|repo|commit|pin|job|hash|header|mtp|moe|argv|slug|json|log|script|tok/s|kernel|build|runner|download|tag|exit|scripts/\w+|none|null)\b", re.IGNORECASE)


class Killed(BaseException):
    """The runner's process dies here."""


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as stream:
        return stream.read()


def italian(number: int) -> str:
    """A number as the sentences for the user write it."""
    return "{:,}".format(number).replace(",", ".")


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@localhost", *args], check=True, capture_output=True, encoding="utf-8").stdout


def no_phases(runner: upgrade.Runner) -> bool:
    """The phases of the campaign are test_settle.py's and test_upgradephases.py's: their intake reads every byte of files that are 17 GB here. The upgrade of the other tests waits when its campaign is ready."""
    runner._wait(upgrade.Waits(None, "Aspetto le misure."))
    return False


class Site:
    """What a test publishes on Hugging Face, and the functions of `overgear.hf` that ask it. `texts` has the cards of the repositories that say something, which its search of the cards looks in. A file is `{path: GB}` or `{path: (GB, {more of its header})}`, a real GGUF on the disk of the test."""

    def __init__(self, directory: str):
        self.directory, self.repos, self.downloads, self.broken, self.texts = directory, {}, [], [], {}

    def publish(self, repo: str, files: dict, downloads: int = 0, tags=(), modified: str | None = None, **header) -> None:
        listed = {}
        for path, what in files.items():
            size, more = what if isinstance(what, tuple) else (what, {})
            place = os.path.join(self.directory, repo, path)
            os.makedirs(os.path.dirname(place), exist_ok=True)
            write_model(place, size, **{**header, **more})
            listed[path] = place
        self.repos[repo] = {"downloads": downloads, "tags": list(tags), "modified": modified, "files": listed}

    def search(self, query: str, limit: int = 50, gguf: bool = True, base_url: str = "") -> list:
        wanted = re.split(r"[-_\s]+", query.lower())
        found = [name for name in self.repos if all(word in name.lower() for word in wanted) and (self.repos[name]["files"] or not gguf)]
        return [{"id": name, "downloads": self.repos[name]["downloads"], "likes": 0, "tags": self.repos[name]["tags"], "last_modified": None}
                for name in sorted(found, key=lambda name: -self.repos[name]["downloads"])][:limit]

    def cards(self, words: str, base_url: str = "") -> list:
        return [repo for repo, text in self.texts.items() if words.lower() in text.lower()]

    def card_text(self, repo: str, sha: str, base_url: str = "") -> str:
        return self.texts.get(repo, "")

    def revision(self, repo: str, base_url: str = "") -> dict:
        if repo not in self.repos:
            raise hf.HfError("%s: HTTP 404 Not Found" % repo, 404)
        return {"repo": repo, "sha": "a" * 40, "tags": self.repos[repo]["tags"], "card": {}, "last_modified": self.repos[repo]["modified"]}  # the date is here alone, as on the real site

    def files(self, repo: str, sha: str, base_url: str = "") -> list:
        return [{"path": path, "size": os.path.getsize(place), "sha256": None} for path, place in self.repos[repo]["files"].items()]

    def header(self, repo: str, sha: str, path: str, size: int, base_url: str = "") -> gguf.GgufFile:
        with open(self.repos[repo]["files"][path], "rb") as stream:
            return gguf.read_header(stream, size, "%s/%s" % (repo, path))

    def download(self, repo, sha, path, size, sha256, dest, base_url="", note=print) -> str:
        if self.broken:
            raise hf.HfError(self.broken.pop(0))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        os.link(self.repos[repo]["files"][path], dest)
        self.downloads.append((repo, path))
        return dest


def write_model(path: str, size: float, arch: str = "llama", kv: int = 1, moe: bool = False, trained: int | None = 1048576, tokens: int = 8, drafter: bool = False, **more) -> str:
    """A model of `size` GB in the file `path`: two layers whose K/V takes `kv` KiB a token on llama-vulkan (beside 1 KiB of its mask); its weights are experts with `moe`. With `drafter` the DFlash2 drafter
    that fits the others."""
    size = int(size * GB)
    word = next((word for word in FILE_TYPES if path.endswith(word + ".gguf")), None)
    header = {"general.architecture": arch, "general.name": "Test Model 7B", **({"general.file_type": FILE_TYPES[word]} if word else {}), arch + ".block_count": 2, arch + ".embedding_length": 64,
              arch + ".attention.head_count": 1, arch + ".attention.head_count_kv": 1, arch + ".attention.key_length": 128 * kv, **({arch + ".context_length": trained} if trained else {}),
              "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "test", "tokenizer.ggml.tokens": ["t%d" % n for n in range(tokens)], "tokenizer.ggml.bos_token_id": 1, "tokenizer.ggml.eos_token_id": 2}
    tensors = [("token_embd.weight", (64, 8), "Q8_0"), ("output.weight", (64, 8), "Q8_0")]
    if drafter:
        header = {**{key: value for key, value in header.items() if key.startswith("tokenizer.")}, "general.architecture": "dflash", "dflash.embedding_length": 64, "dflash.block_size": 8, "dflash.target_layers": [0, 1]}
        tensors = [("selector_hidden.weight", (64, 8), "BF16"), ("fc.weight", (64, size // 64), "I8")]
    elif moe:
        header[arch + ".expert_count"] = 8
        tensors += [("blk.%d.ffn_%s_exps.weight" % (layer, which), (64, size // 6 // 64 // 8, 8), "I8") for layer in (0, 1) for which in ("gate", "up", "down")]
    else:
        tensors.append(("blk.0.ffn_up.weight", (64, size // 64), "I8"))
    return fixtures.write_gguf(path, {**header, **more}, tensors)


class FakeHands:
    """The hands of a runner that a test looks at. `ran` has every argument list in the order they ran. A command whose first word is in `plays` is played by that function of its arguments, which returns
    `(exit code, text)`; every other one is the real command, in this process."""

    def __init__(self):
        self.ran, self.waited, self.plays, self.codes = [], [], {}, []

    def command(self, argv: list, started=lambda pgid: None) -> tuple:
        self.ran.append(list(argv))
        started(os.getpid())
        if argv[0] in self.plays:
            return self.plays[argv[0]](list(argv))
        return self.real(argv)

    script = command

    def real(self, argv: list) -> tuple:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def wait(self, dossier, job_id: str) -> int:
        self.waited.append((dossier.state["slug"], job_id))
        return self.codes.pop(0) if self.codes else 0

    def names(self) -> list:
        return [argv[0] for argv in self.ran]


class UpgradeBase(ArmsBase):
    """A machine with the six builds of llama.cpp, an empty registry of campaigns, a disk with 300 GB for the models, a repository of the test's own, and one model on the site: its original at 8 bits, and what
    was made of it at 6, 5, 4 and 3. Nothing is asked of the network: the upstream of llama.cpp, its pull requests and the leaderboard do not answer."""

    def setUp(self):
        super().setUp()
        self.models, self.repo, self.space, self.status, self.said = os.path.join(self.work, "models"), os.path.join(self.work, "repo"), 300 * GB, {"engine": {}}, []
        self.archs = {"llama": ["llama", "dflash"], "llama-next": ["llama", "dflash", "nemochonk"], "llama-fm": ["fm-composed"]}
        config = self.config(self.build("llama", "vulkan"))
        for name, (family, flavour) in trees.LLAMA_ENGINES.items():
            config["llama"][name]["server_bin"] = self.build(family, flavour)
        config["models_dir"] = self.models
        self.launcher_config = config
        self.site, self.hands = Site(os.path.join(self.work, "site")), FakeHands()
        self.hands.plays.update({"duel": self.play_duel, "duel-run": self.play_duel_run})
        self.kl, self.thinking = {}, "none"
        os.makedirs(os.path.join(self.repo, "docs"))
        self.write("docs/amd-rdna3.md", "# Results\n")
        self.write("overgear/recipes/one.json", "{}\n")
        self.write("README.md", "firemine\n")
        git(self.repo, "init", "-q")
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "all of it")
        environment = {"XDG_CACHE_HOME": os.path.join(self.work, "cache"), "FIREMINE_ROOT": self.root}
        for patch in (mock.patch.dict(os.environ, environment), mock.patch.object(hf, "search", self.site.search), mock.patch.object(hf, "revision", self.site.revision),
                      mock.patch.object(hf, "files", self.site.files), mock.patch.object(hf, "download", self.site.download),
                      mock.patch.object(os, "sync"),  # a real one writes down what the whole machine has open, and the disk of a test shows everything at once
                      mock.patch.object(find, "machine_bytes", return_value=(24560 * MIB, 64000 * MIB)), mock.patch.object(firemine_config, "load", side_effect=lambda *args, **kwargs: self.launcher_config),
                      mock.patch.object(launcher, "_status", side_effect=lambda *args: self.status), mock.patch.object(trees, "REPO_ROOT", self.repo),
                      mock.patch.object(shutil, "disk_usage", side_effect=self.disk), mock.patch.object(numerics, "check_tool", side_effect=lambda engine: "/ref_tool"),
                      mock.patch.object(scout, "mirror", side_effect=scout.MirrorError("no network")), mock.patch.object(prscout, "run", side_effect=prscout.PrScoutError("no network")),
                      mock.patch.object(board, "load", side_effect=board.BoardError("no network")),
                      mock.patch.object(hf, "header", self.site.header), mock.patch.object(hf, "cards", self.site.cards), mock.patch.object(hf, "card_text", self.site.card_text), mock.patch.object(upgrade, "RETRY_S", 0.0), mock.patch.object(upgrade.Runner, "_phases", no_phases),
                      mock.patch.object(memfit, "needed", return_value=None), mock.patch.object(upgrademeasure, "look_again", return_value=False),
                      mock.patch.object(upgrade.Runner, "_try_the_model", lambda runner: None)):  # tests/overgear/test_upgradeengines.py has the check of the adopted model
            patch.start()
            self.addCleanup(patch.stop)
        for name in (campaign.ENV_JOB, campaign.ENV_EXECUTOR, powerlog.ENV_FLAG):
            os.environ.pop(name, None)  # `patch.dict` puts the environment back whole
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500)
        self.publish_free({"Q6_K": 24.5, "Q5_K_M": 20.5, "Q4_K_M": 17, "Q4_K_S": 16, "IQ3_M": 13})

    def build(self, family: str, flavour: str) -> str:
        place = os.path.join(self.work, "build-" + family, flavour, "bin")
        if not os.path.isdir(place):
            os.makedirs(place)
            fsio.write_text(os.path.join(os.path.dirname(place), "architectures.txt"), "\n".join(self.archs[family]) + "\n")
        return fixtures.engine_wrapper(place, "llama-server", "llama")

    def second_build_reads(self, *archs: str) -> None:
        for flavour in ("vulkan", "hip"):
            fsio.write_text(os.path.join(self.work, "build-llama-next", flavour, "architectures.txt"), "\n".join(archs) + "\n")

    def write(self, path: str, text: str) -> None:
        place = os.path.join(self.repo, path)
        os.makedirs(os.path.dirname(place), exist_ok=True)
        with open(place, "w", encoding="utf-8") as stream:
            stream.write(text)

    def publish_free(self, quants: dict, repo: str = FREE, downloads: int = 90, **header) -> None:
        name = repo.split("/")[1].removesuffix("-GGUF")
        self.site.publish(repo, {"%s-%s.gguf" % (name, quant): what for quant, what in quants.items()}, downloads=downloads, **header)

    def disk(self, path: str) -> DISK:
        here = sum(os.path.getsize(os.path.join(place, name)) for place, _, names in os.walk(self.models) for name in names)
        return DISK(2000 * GB, 2000 * GB - self.space + here, self.space - here)

    def leave(self, free: float) -> None:
        """Something else takes the disk, all but `free` GB of it."""
        self.space += int(free * GB) - self.disk("").free

    def local(self, repo: str, name: str) -> str:
        return os.path.join(self.models, repo.split("/")[1], name)

    def on_disk(self, repo: str, name: str, size: float | None = None) -> str:
        """A file that is in the models' directory before the upgrade: the one that `repo` publishes, or one of `size` GB."""
        place = self.local(repo, name)
        os.makedirs(os.path.dirname(place), exist_ok=True)
        if size is None:
            os.link(self.site.repos[repo]["files"][name], place)
        else:
            write_model(place, size)
        return place

    # ---- what the commands that are played leave

    def play_duel(self, argv: list) -> tuple:
        """`duel`: the plan and its job, which has ended; `self.kl` has the distance of each candidate, the smallest file the largest when a test gives none."""
        args = cli.build_parser().parse_args(argv)
        directory = os.path.join(duel.duel_root(), args.name)
        named = dict(word.split("=", 1) for word in args.candidate)
        os.makedirs(os.path.join(directory, "jobs"))
        fsio.write_json(os.path.join(directory, "PLAN.json"), {"engine": args.engine, "reference": {"path": args.reference}, "candidates": [{"label": label, "path": path} for label, path in named.items()]})
        self.job(directory, ["duel-run", args.name])
        self.play_duel_run(["duel-run", args.name])
        return 0, "next: scripts/overgear duel-wait %s j1\n" % args.name

    def play_duel_run(self, argv: list) -> tuple:
        directory = os.path.join(duel.duel_root(), argv[-1])
        with open(os.path.join(directory, "PLAN.json"), encoding="utf-8") as stream:
            planned = {each["label"]: each["path"] for each in json.load(stream)["candidates"]}
        scored = {label: {"size": os.path.getsize(path), "all": {"mean": self.kl.get(label, GB / os.path.getsize(path))}, "answer": None} for label, path in planned.items()}
        pairs = {"%s vs %s" % (one, other): {"low": -0.02, "high": -0.01} for one in scored for other in scored if scored[one]["all"]["mean"] < scored[other]["all"]["mean"]}
        fsio.write_json(os.path.join(directory, "DUEL.json"), {"candidates": scored, "pairs": pairs, "thinking": {"mode": self.thinking, "thought_prompts": 24}})
        return 0, ""

    def job(self, directory: str, argv: list, log: str = "", **changes) -> str:
        """The file of a job of the dossier at `directory` that has ended well, unless `changes` says otherwise; its path."""
        os.makedirs(os.path.join(directory, "jobs"), exist_ok=True)
        number = 1 + sum(name.endswith(".json") for name in os.listdir(os.path.join(directory, "jobs")))
        path = os.path.join(directory, "jobs", "j%d.json" % number)
        fsio.write_text(path.removesuffix("json") + "log", log)
        fsio.write_json(path, {"id": "j%d" % number, "argv": argv, "pid": 1, "pid_start": 1, "pgid": 1, "scope": None, "boot_id": "b", "state": "done", "started": "2026-12-22T10:00:00+01:00",
                               "log": path.removesuffix("json") + "log", "status": None, "finished": "2026-12-22T11:00:00+01:00", "exit_code": 0, **changes})
        return path

    # ---- the upgrade

    def made(self, words: str | None = "Test Model 7B", **asked) -> upgrade.Upgrade:
        return upgrade.make({"words": words, **asked})

    def go(self, made: upgrade.Upgrade, until: str | None = None) -> dict:
        """The record after the runner went on with it, once what the user reads in it and on the terminal was looked at."""
        before = len(self.said)
        doc = upgrade.Runner(made.dir, self.launcher_config, self.hands, note=self.said.append).run(until)
        self.assertEqual(made.read(), doc)
        self.readable(doc)
        for line in self.said[before:]:
            self.plain(re.sub(r"\S+/\S+", "", line), doc["asked"]["words"])  # the name of a repository is its name
        return doc

    def upgraded(self, words: str | None = "Test Model 7B", until: str | None = None, **asked) -> dict:
        return self.go(self.made(words, **asked), until)

    def with_reference(self, path: str) -> upgrade.Upgrade:
        """An upgrade that has done all up to its reference, the file `path`."""
        made = self.made()
        made.write({**made.read(), "reference": {"path": path, "original": True}, "steps": [{"name": name, "state": "done", "says": "", "at": ""} for name in ("limits", "find", "reference")]})
        return made

    def answer(self, doc: dict, number: int) -> upgrade.Upgrade:
        """The upgrade after the user gave the answer `number` to its open question. The job that goes on with it is not started: the test runs it (`go`)."""
        with mock.patch.object(jobs, "submit", return_value="j1") as submit:
            upgrade.answer(doc["id"], doc["ask"]["id"], number, self.launcher_config, note=self.said.append)
        made = upgrade.Upgrade.open(doc["id"])
        self.readable(made.read())
        self.assertEqual([call.args[1] for call in submit.call_args_list], [["upgrade-run", doc["id"]]] if made.read()["state"] == "running" else [])
        return made

    def readable(self, doc: dict) -> None:
        """Every sentence of the record that the user reads is Italian for somebody who is no programmer, and a question is one of his, with its answers. It stops the upgrade, or is that of one that he stopped; what is left
        over is asked beside its end, and what he can do about a wait beside the wait. The wait for the turn asks nothing."""
        self.assertIn(doc["state"], upgrade.STATES)
        self.assertEqual(doc["waits_for"] is not None, doc["state"] == "waits")
        ask = doc["ask"] or {"what": None, "says": "", "names": {}, "answers": []}
        beside, waits, installed = ask["what"] == "discard", ask["what"] == "waits", ask["names"].get("installed", False)
        self.assertEqual(doc["ask"] is not None, doc["state"] in (leftovers.ENDED if beside else ["waits"] if waits else ["asks", "paused"]))
        self.assertEqual(ask["what"] == "paused", doc["state"] == "paused")
        if waits:
            self.assertEqual((set(doc["wait"]), ask["answers"]), ({"what", "step", "tried", *(["boot_id"] if doc["wait"]["what"] == "card" else [])}, ["Riprova adesso", LAST]))
        self.assertTrue(waits or doc["wait"] is None or doc["state"] in ("running", "waits"), doc["wait"])  # it is kept while a run tries again
        sentences = [*(step["says"] for step in doc["steps"]), *(notice["says"] for notice in doc["notices"]), *(rule["says"] for rule in doc["rules"]), *(given["text"] for given in doc["answered"]),
                     doc["waits_for"] or "", ask["says"], *ask["answers"]]
        for sentence in sentences:
            self.plain(sentence, doc["asked"]["words"])
        if doc["ask"]:
            self.assertEqual(set(ask), {"id", "what", "says", "names", "answers"})
            self.assertIn(ask["what"], upgrade.QUESTIONS)
            self.assertEqual(ask["answers"][-1], KEEP if beside else LEAVE if installed else LAST)
            self.assertLessEqual(len(ask["answers"]), 6 if ask["what"] == "name" else 3)
            self.assertEqual(upgrade.answered(ask, len(ask["answers"])), {"state": None if beside else "done" if installed else "stopped", "asked": {}, "delete": []})
            for number, words in enumerate(ask["answers"][:-1], 1):
                said = upgrade.answered(ask, number)
                self.assertEqual((said["state"], bool(said["delete"])), (None if beside else "running", words.startswith("Cancella ")))  # only an answer that says so deletes

    def plain(self, sentence: str, words: str | None = None) -> None:
        """The sentence is for somebody who is no programmer. `words`, his own, are his, and the name of a file is its name."""
        self.assertNotRegex(re.sub(r"\S+\.gguf", "", sentence.replace("«%s»" % words, "")), PROGRAMMERS)
        self.assertNotIn("%", sentence.replace(" %", ""))  # a figure that was never filled in

    def ask(self, doc: dict, what: str, *answers: str) -> dict:
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["ask"]["answers"]), ("asks", what, [*answers, LAST]))
        return doc["ask"]

    def published(self, *quants: str) -> list:
        """The files of the site in these quantizations: the original at 8 bits, and what was made of it at fewer."""
        return [path for quant in quants for repo in (ORIGINAL, FREE) for name, path in self.site.repos[repo]["files"].items() if name.endswith("-%s.gguf" % quant)]

    def part(self, path: str) -> dict:
        """The file `path` as `brought` has it; one that is not there never became whole."""
        whole = os.path.isfile(path)
        return {"path": path, "bytes": os.path.getsize(path) if whole else None, "mtime_ns": os.stat(path).st_mtime_ns if whole else None}

    def brought(self, state: str, name: str, size: float, more=(), **record) -> str:
        """An earlier upgrade in the state `state` that downloaded one file of `size` GB, unless it is there already, and the files `more`; the path of the first."""
        path = self.local("old/%s-GGUF" % name, name + ".gguf")
        if not any(map(os.path.lexists, (path, path + ".part"))):
            self.on_disk("old/%s-GGUF" % name, name + ".gguf", size=size)
        made = self.made("Old")
        made.write({**made.read(), "state": state, "brought": [{"repo": "old/%s-GGUF" % name, "quant": "Q4_K_M", "files": [self.part(file)], "bytes": 0} for file in (path, *more)], **record})
        return path

    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def plain(self, sentence: str, words: str | None = None) -> None:
        """The sentence is for somebody who is no programmer. `words`, his own, are his, and the name of a file is its name."""
        self.assertNotRegex(re.sub(r"\S+\.gguf", "", sentence.replace("«%s»" % words, "")), PROGRAMMERS)
        self.assertNotIn("%", sentence.replace(" %", ""))  # a figure that was never filled in

    def run_command(self, *argv: str) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = cli.main(list(argv))
            except SystemExit as stop:
                code = stop.code
        return code, out.getvalue(), err.getvalue()

    def journal(self, upgrade_id: str) -> str:
        return slurp(os.path.join(upgrade.upgrades_root(), upgrade_id, "DIARIO.md"))

    def files_of(self, doc: dict) -> list:
        return [entry["quant"] for entry in doc["files"]]

    def said_of(self, doc: dict, step: str) -> str:
        return next(each["says"] for each in doc["steps"] if each["name"] == step)

    def open_clue(self, kind: str, key: str, italian: str = "Il conto della memoria può essere sbagliato.") -> str:
        clues.merge(clues.register_path(), "of-" + clues.clue_id(kind, key), [{"kind": kind, "key": key, "says": "it says", "italian": italian, "at": "2026-12-21T10:00:00+01:00", "evidence": []}], "2026-12-21T12:00:00+01:00")
        return clues.clue_id(kind, key)

    def power_off(self, twice: bool = False) -> str:
        """What a command that `powerlog` stops prints: the machine went off with its step under way, or two times in a day."""
        item = {"at": "2026-12-22T03:10:00+01:00", "at_from": "load log", "step": "duel u1", "job": None, "campaign": None, "ended": "the boot has no shutdown record", "load_log": []}
        return "overgear: %s\n" % powerlog.sentence(item, (item, item) if twice else None, self.work)

    def register(self, path: str, **options) -> str:
        registry = Registry(self.launcher_config["data_dir"])
        return registry.add(registry.describe(path), options)["id"]


class NameToCampaignTest(UpgradeBase):
    def test_a_name_becomes_a_campaign(self):
        doc = self.upgraded("test model 7b")
        name, reference = "u1-test-model-7b", self.local(ORIGINAL, "Test-Model-7B-Q8_0.gguf")
        first, second = (self.local(FREE, "Test-Model-7B-heretic-%s.gguf" % quant) for quant in ("Q4_K_M", "Q4_K_S"))
        self.assertEqual(self.hands.ran, [["find", "--", name, "test model 7b"], ["find", "--originals", "--model=" + ORIGINAL, "--", name + "-original", "Test-Model-7B"], ["fetch", "--", name + "-original", ORIGINAL, "Q8_0"],
                                          ["fetch", "--", name, FREE, "Q4_K_M"], ["fetch", "--", name, FREE, "Q4_K_S"],
                                          ["duel", "--reference=" + reference, "--candidate=Q4_K_M=" + first, "--candidate=Q4_K_S=" + second, "--", name],
                                          ["new", "--quant=Q4_K_M", "--context=1048576", "--slug=test-model-7b-heretic-q4-k-m", "--", first]])
        made = campaign.Campaign.open(paths.campaign_root(), "test-model-7b-heretic-q4-k-m")
        self.assertEqual({key: made.state["invariants"][key] for key in ("model", "quant", "context")}, {"model": first, "quant": "Q4_K_M", "context": 1048576})
        self.assertEqual([step["name"] for step in doc["steps"]], list(upgrade.STEPS))
        self.assertEqual({step["state"] for step in doc["steps"]}, {"done"})
        self.assertEqual((doc["slug"], doc["context"], doc["duel"], self.files_of(doc)), ("test-model-7b-heretic-q4-k-m", 1048576, name, ["Q4_K_M", "Q4_K_S"]))
        self.assertEqual((doc["state"], doc["waits_for"]), ("waits", "Aspetto le misure."))  # what follows are its phases

    def test_the_order_of_the_duel_is_the_order_of_the_files(self):
        self.kl = {"Q4_K_M": 0.02, "Q4_K_S": 0.01}
        doc = self.upgraded()
        self.assertEqual(self.files_of(doc), ["Q4_K_S", "Q4_K_M"])
        self.assertIn("--quant=Q4_K_S", self.hands.ran[-1])
        self.assertIn("Q4_K_S", self.said_of(doc, "duel"))

    def test_y_and_z_of_the_owner_are_never_changed(self):
        doc = self.upgraded(quant="q4_k_s", context=300000)
        self.assertEqual([path for _, path in self.site.downloads], ["Test-Model-7B-Q8_0.gguf", "Test-Model-7B-heretic-Q4_K_S.gguf"])
        self.assertEqual([word for word in self.hands.ran[-1] if word.startswith(("--quant", "--context"))], ["--quant=Q4_K_S", "--context=300000"])
        self.assertEqual((doc["asked"]["quant"], doc["asked"]["context"]), ("q4_k_s", 300000))
        # one that does not fit is his to change
        doc = self.upgraded(quant="Q5_K_M", context=1048576)
        self.assertEqual((doc["state"], doc["ask"]["what"], doc["files"]), ("asks", "context", []))
        # one among the words of the name is his too, and so is that of a file whose name he copied from the site
        for words in ("Test Model 7B q4_k_s", "Test-Model-7B-heretic-Q4_K_S.gguf"):
            doc = self.upgraded(words)
            self.assertEqual((self.files_of(doc), doc["model"]), (["Q4_K_S"], "Test-Model-7B"))

    def test_the_limits_are_said_before_any_download(self):
        doc = self.upgraded(until="find")
        self.assertEqual(self.site.downloads, [])
        says = self.said_of(doc, "find")
        for part in ("Test-Model-7B", "91,0 GB", "30,0 GB", "209,0 GB"):  # the original, the two largest that this machine may hold and the one to measure the memory with, and what they leave of the 300 GB
            self.assertIn(part, says)
        self.assertIsNone(doc["context"])  # it is in the header of the original, which is not here
        self.assertIn("contesto", says)
        self.assertNotIn("contesto", self.said_of(self.upgraded(until="find", context=524288), "find"))  # he has said it himself
        self.on_disk(ORIGINAL, "Test-Model-7B-Q8_0.gguf")
        self.assertIn("61,0 GB", self.said_of(self.upgraded(until="find"), "find"))  # what is here is not downloaded
        self.assertEqual((doc["state"], [step["name"] for step in doc["steps"]]), ("running", ["limits", "find"]))
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertIn("1.048.576", self.said_of(doc, "files"))  # and the job says it

    def test_a_second_run_repeats_no_finished_step(self):
        made = self.made()
        self.go(made, until="reference")
        self.assertEqual(self.hands.names(), ["find", "find", "fetch"])
        self.go(made)
        self.assertEqual(self.hands.names(), ["find", "find", "fetch", "fetch", "fetch", "duel", "new"])
        ran = list(self.hands.ran)
        self.go(made)  # everything is done: nothing runs again
        self.assertEqual(self.hands.ran, ran)

    def test_a_run_that_is_killed_goes_on_from_its_files(self):
        for killed in ("find", "fetch", "duel", "new"):
            with self.subTest(killed):
                made, played, times = self.made(), self.hands.plays.get(killed), []
                real = played or self.hands.real

                def dies(argv, after=killed in ("duel", "new")):
                    times.append(argv)
                    if len(times) > 1:
                        return real(argv)
                    if after:  # the command had done its work when the machine went off
                        real(argv)
                    raise Killed

                self.hands.plays[killed] = dies
                with self.assertRaises(Killed):
                    self.go(made)
                self.assertEqual(made.read()["state"], "running")
                doc = self.go(made)
                self.assertEqual((doc["state"], self.files_of(doc)), ("waits", ["Q4_K_M", "Q4_K_S"]))
                self.assertEqual(len(times), {"find": 3, "fetch": 4, "duel": 1, "new": 1}[killed])
                del self.hands.plays[killed]
                if played:
                    self.hands.plays[killed] = played
                shutil.rmtree(self.models)

    def test_a_duel_that_was_cut_goes_on_from_its_files(self):
        """A plan with no verdict: its job is waited for while it runs, and made again from what it wrote when it is gone."""
        for state, ran, waited in (("running", [], 1), ("failed", ["duel-run"], 0)):
            with self.subTest(state):
                made = self.made()
                self.go(made, until="tool")
                name = made.state["slug"] + "-test-model-7b"
                self.hands.plays["duel"](["duel", "--reference=" + self.local(ORIGINAL, "Test-Model-7B-Q8_0.gguf"), *("--candidate=%s=%s" % (quant, self.local(FREE, "Test-Model-7B-heretic-%s.gguf" % quant)) for quant in ("Q4_K_M", "Q4_K_S")), "--", name])
                directory = os.path.join(duel.duel_root(), name)
                os.unlink(os.path.join(directory, "DUEL.json"))
                path = os.path.join(directory, "jobs", "j1.json")
                with open(path, encoding="utf-8") as stream:
                    job = json.load(stream)
                fsio.write_json(path, {**job, "state": state, "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid())})
                self.hands.ran.clear(), self.hands.waited.clear()

                def wait(dossier, job_id):
                    self.hands.waited.append((dossier.state["slug"], job_id))
                    self.play_duel_run([name])
                    return 0

                with mock.patch.object(self.hands, "wait", wait):
                    doc = self.go(made)
                self.assertEqual((self.hands.names(), self.hands.waited), ([*ran, "new"], [(name, "j1")] * waited))
                self.assertEqual(self.files_of(doc), ["Q4_K_M", "Q4_K_S"])

    def test_a_path_skips_the_search_of_candidates(self):
        path = write_model(os.path.join(self.work, "Test-Model-7B-abliterated-Q4_K_M.gguf"), 17)
        doc = self.upgraded(path)
        self.assertEqual(self.hands.names(), ["find", "fetch", "duel", "new"])
        self.assertIn("--originals", self.hands.ran[0])
        self.assertEqual((doc["files"][0]["path"], doc["context"], self.hands.ran[-1][-1]), (path, 1048576, path))
        self.assertEqual([repo for repo, _ in self.site.downloads], [ORIGINAL])
        # a file whose original nobody publishes is its own header, and no other file is searched for it
        path = write_model(os.path.join(self.work, "Of-Nobody-Q4_K_M.gguf"), 17, trained=262144)
        self.hands.ran.clear()
        doc = self.upgraded(path)
        self.assertEqual((self.hands.names(), doc["context"], doc["files"][0]["path"]), (["new"], 262144, path))
        # nor is one whose name says nothing but its quantization
        path = write_model(os.path.join(self.work, "abliterated-Q4_K_M.gguf"), 17)
        self.hands.ran.clear()
        self.assertEqual((self.upgraded(path)["files"][0]["path"], self.hands.names()), (path, ["new"]))

    def test_the_quantization_of_a_file_of_his_is_what_a_campaign_takes(self):
        """The word of its name, else what its header says: `new` takes any word, and no arm starts with one that is neither."""
        for name, header, asked, quant in (("Of-Nobody-Q4_K_M.gguf", {"general.file_type": 7}, "q4_k_m", "Q4_K_M"), ("Of-Nobody.gguf", {"general.file_type": 15}, None, "Q4_K_M"),
                                           ("Of-Nobody-2.gguf", {"general.file_type": 99}, None, "file type 99")):
            with self.subTest(name):
                doc = self.upgraded(write_model(os.path.join(self.work, name), 17, **header), quant=asked)
                self.assertEqual((self.files_of(doc), self.hands.ran[-1][1]), ([quant], "--quant=" + quant))

    def test_a_campaign_is_taken_up_where_it_is(self):
        self.open_clue("header-keys", "llama")
        made = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        before = slurp(os.path.join(made.dir, "stato.json"))
        doc = self.upgraded(None, campaign="mine")
        self.assertEqual((self.hands.ran, doc["slug"], [step["name"] for step in doc["steps"]], doc["rules"]), ([], "mine", ["limits"], []))  # no other is made, and no clue stands in its way
        self.assertEqual(slurp(os.path.join(made.dir, "stato.json")), before)

    def test_a_campaign_of_the_file_that_exists_is_left_alone(self):
        path = self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf")
        mine = campaign.Campaign.create(paths.campaign_root(), path, "Q4_K_M", 8192)
        before = slurp(os.path.join(mine.dir, "stato.json"))
        doc = self.upgraded()
        self.assertEqual(doc["slug"], "test-model-7b-heretic-q4-k-m-u1")
        self.assertIn("--slug=test-model-7b-heretic-q4-k-m-u1", self.hands.ran[-1])
        self.assertIn(path, [entry["path"] for entry in doc["files"]])
        self.assertNotIn(path, [part["path"] for record in doc["brought"] for part in record["files"]])  # it was here before: it is his, and no upgrade ever offers to delete it
        self.assertEqual(slurp(os.path.join(mine.dir, "stato.json")), before)

    def test_the_client_of_the_site_asks_for_the_same_things(self):
        """The same upgrade with the client of the site as it is, against a server on this machine."""
        site = FakeHf()
        self.addCleanup(site.close)
        for number, (repo, quants) in enumerate(((ORIGINAL, ("Q8_0",)), (FREE, ("Q4_K_M", "Q4_K_S")))):
            files = {}
            for quant in quants:
                name = "%s-%s.gguf" % (repo.split("/")[1].removesuffix("-GGUF"), quant)
                with open(write_model(os.path.join(self.work, name), 0.002 if quant == "Q4_K_M" else 0.001), "rb") as stream:
                    files[name] = stream.read()
            site.add_repo(repo, SHA, files, tags=("gguf",), downloads=9 - number)
        opened, elsewhere = hf._open, []

        def only_here(url: str, headers: dict | None = None):
            if not url.startswith(site.url + "/"):
                elsewhere.append(url)
                raise hf.HfError("%s: this test asks nobody else" % url)
            return opened(url, headers)

        with mock.patch.multiple(hf, BASE_URL=site.url, _open=only_here, **REAL_SITE):
            doc = self.upgraded()
        self.assertEqual(elsewhere, [])
        self.assertTrue(site.requests)
        self.assertEqual((doc["state"], self.files_of(doc), doc["slug"]), ("waits", ["Q4_K_M", "Q4_K_S"], "test-model-7b-heretic-q4-k-m"))
        self.assertEqual(len(doc["brought"]), 3)
        for record in doc["brought"]:
            self.assertEqual(record["files"], [self.part(part["path"]) for part in record["files"]])
            self.assertEqual(sum(part["bytes"] for part in record["files"]), record["bytes"])

    def test_finds_and_duels_of_two_upgrades_are_two(self):
        self.upgraded()
        self.upgraded()
        self.assertEqual(sorted(os.listdir(find.find_root())), ["u1-test-model-7b", "u1-test-model-7b-original", "u2-test-model-7b", "u2-test-model-7b-original"])
        self.assertEqual(sorted(os.listdir(duel.duel_root())), ["u1-test-model-7b", "u2-test-model-7b"])


class ChoiceOfFilesTest(UpgradeBase):
    def test_a_reference_that_cannot_be_fetched_gives_way_to_the_next(self):
        self.site.publish("other/Test_Model_7B-GGUF", {"Test_Model_7B-Q8_0.gguf": 31}, downloads=40)
        mine = self.on_disk(ORIGINAL, "Test-Model-7B-Q8_0.gguf", size=5)  # a file of his with the same name: nothing replaces it
        doc = self.upgraded()
        self.assertEqual([argv[3] for argv in self.hands.ran if argv[0] == "fetch"][:2], [ORIGINAL, "other/Test_Model_7B-GGUF"])
        self.assertEqual(doc["reference"]["path"], self.local("other/Test_Model_7B-GGUF", "Test_Model_7B-Q8_0.gguf"))
        self.assertTrue(5 * GB <= os.path.getsize(mine) < 6 * GB)
        self.assertEqual(doc["state"], "waits")

    def test_a_file_that_the_site_does_not_give_to_everybody_gives_way(self):
        """A repository whose licence must be accepted by hand lists its files and refuses them: nobody is asked, and nothing is tried twice."""
        self.site.publish("other/Test_Model_7B-GGUF", {"Test_Model_7B-Q8_0.gguf": 31}, downloads=40)
        self.site.broken = ["https://huggingface.co/%s/resolve/x/y: HTTP 403 Forbidden" % ORIGINAL]
        doc = self.upgraded()
        self.assertEqual([argv[3] for argv in self.hands.ran if argv[0] == "fetch"][:2], [ORIGINAL, "other/Test_Model_7B-GGUF"])
        self.assertEqual((doc["state"], [record["repo"] for record in doc["brought"]]), ("waits", ["other/Test_Model_7B-GGUF", FREE, FREE]))

    def test_without_an_original_the_largest_file_that_fits_is_taken(self):
        """Gap 17: with nothing to measure against there is no duel. The header of a file of the model, read on the site, says what that of the original would."""
        del self.site.repos[ORIGINAL]
        doc = self.upgraded()
        self.assertEqual((doc["duel"], doc["reference"]["original"], self.files_of(doc)), (None, False, ["Q4_K_M"]))
        self.assertNotIn("duel", self.hands.names())
        self.assertEqual([path for _, path in self.site.downloads], ["Test-Model-7B-heretic-Q4_K_M.gguf"])  # the largest that the card holds is not one at that context
        self.assertEqual([(rule["what"], rule["gap"]) for rule in doc["rules"]], [("kl", 17)])
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0-00001-of-00002.gguf": 15}, downloads=500)  # half of one is none
        doc = self.upgraded()
        self.assertEqual((doc["duel"], self.files_of(doc), [rule["what"] for rule in doc["rules"]]), (None, ["Q4_K_M"], ["kl"]))

    def test_without_an_original_the_header_is_read_from_a_file_that_can_be_chosen(self):
        """Experts stay in the RAM too: the one of few bits is not downloaded because the card holds it alone."""
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q4_K_M": 40, "IQ3_M": 20}, moe=True)
        self.assertEqual(self.files_of(self.upgraded()), ["Q4_K_M"])
        self.assertEqual([path for _, path in self.site.downloads], ["Test-Model-7B-heretic-Q4_K_M.gguf"])

    def test_a_file_that_this_machine_cannot_use_is_not_downloaded_for_its_header(self):
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q8_0": 100, "Q4_K_M": 17})
        self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf", size=5)  # a file of his has the name of the only one that would do
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["ask"]["what"], self.site.downloads), ("waits", "waits", []))  # its header, read on the site, says that the other one runs at no context
        self.publish_free({"Q4_K_M": 17})
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["waits_for"], self.site.downloads), ("waits", "Aspetto che esca un file di questo modello che questo PC possa usare.", []))
        self.publish_free({"Q4_K_S": 16}, repo="other/Test-Model-7B-abliterated-GGUF")  # the next run searches the site again
        self.assertEqual(self.files_of(self.go(upgrade.Upgrade.open(doc["id"]))), ["Q4_K_S"])

    def test_the_drafter_is_fetched_before_the_files_are_chosen(self):
        """A file that fits only without the drafter does not start at that context once it is there."""
        self.publish_free({"Q5_K_S": 19.5, "Q4_K_M": 17, "Q4_K_S": 16})
        self.assertEqual(self.files_of(self.upgraded()), ["Q5_K_S", "Q4_K_M"])
        shutil.rmtree(self.models)
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "dflash-Test-Model-7B-Q8_0.gguf": (1.9, {"drafter": True})}, downloads=500)
        self.hands.ran.clear()
        doc = self.upgraded()
        self.assertEqual([argv[4] for argv in self.hands.ran if argv[0] == "fetch"], ["Q8_0", "Q8_0 (dflash-Test-Model-7B-Q8_0.gguf)", "Q4_K_M", "Q4_K_S"])
        self.assertEqual((self.files_of(doc), doc["context"], doc["drafter"]["path"]), (["Q4_K_M", "Q4_K_S"], 1048576, self.local(ORIGINAL, "dflash-Test-Model-7B-Q8_0.gguf")))
        # the one that is here is used, and no other is fetched beside it: with two in one place the launcher takes neither
        self.site.publish("other/Test-Model-7B-GGUF", {"dflash-Test-Model-7B-Q4_K_M.gguf": (1.0, {"drafter": True})}, downloads=1)
        self.hands.ran.clear()
        self.upgraded()
        self.assertNotIn("other/Test-Model-7B-GGUF", [argv[3] for argv in self.hands.ran if argv[0] == "fetch"])

    def test_a_drafter_that_is_of_no_use_is_left(self):
        """One that `fetch` refuses, because a file of his has its name, and one made for another tokenizer: the model goes on without."""
        for refused, more in ((True, {}), (False, {"tokens": 9})):
            with self.subTest(refused=refused):
                self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "dflash-Test-Model-7B-Q8_0.gguf": (1.9, {"drafter": True, **more})}, downloads=500)
                if refused:
                    self.on_disk(ORIGINAL, "dflash-Test-Model-7B-Q8_0.gguf", size=1)
                doc = self.upgraded()
                self.assertEqual((doc["drafter"], self.files_of(doc), doc["rules"]), (None, ["Q4_K_M", "Q4_K_S"], []))
                self.assertIn("ne fa a meno", self.said_of(doc, "drafter"))
                self.assertEqual(self.local(ORIGINAL, "dflash-Test-Model-7B-Q8_0.gguf") in [part["path"] for record in doc["brought"] for part in record["files"]], not refused)
                shutil.rmtree(self.models)

    def test_a_model_beside_a_drafter_of_its_own_quantization_is_that_quantization(self):
        """`find` gives the plain word to the name that comes first, the drafter's: the key of the model's file is the word and its path."""
        self.site.publish(FREE, {"dflash-test-model-7b-Q4_K_M.gguf": (1, {"drafter": True}), "test-model-7b-heretic-Q4_K_M.gguf": 17}, downloads=90)
        doc = self.upgraded()
        self.assertEqual([argv[4] for argv in self.hands.ran if argv[0] == "fetch"], ["Q8_0", "Q4_K_M", "Q4_K_M (test-model-7b-heretic-Q4_K_M.gguf)"])
        self.assertEqual((self.files_of(doc), self.hands.ran[-1][1]), (["Q4_K_M"], "--quant=Q4_K_M"))

    def test_a_model_with_a_head_of_its_own_needs_no_drafter(self):
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (30, {"llama.nextn_predict_layers": 1}), "dflash-Test-Model-7B-Q8_0.gguf": (1.9, {"drafter": True})}, downloads=500)
        doc = self.upgraded(until="drafter")
        self.assertEqual((doc["drafter"], self.hands.names()), (None, ["find", "find", "fetch"]))

    def test_a_file_whose_header_does_not_fit_gives_way_to_the_next(self):
        self.publish_free({"Q5_K_M": 20.5, "Q4_K_M": (17, {"kv": 16}), "Q4_K_S": 16, "IQ3_M": 13})
        doc = self.upgraded()
        self.assertEqual((self.files_of(doc), doc["context"]), (["Q4_K_S"], 1048576))
        self.assertEqual(sum(word.startswith("--candidate") for word in next(argv for argv in self.hands.ran if argv[0] == "duel")), 1)  # the quality of the campaign asks for its row
        # none is left at that context: the choice is made again without them, and the 4 bits at the shorter context go before the 3 at the longest
        self.publish_free({"Q5_K_M": 20.5, "Q4_K_M": (17, {"kv": 16}), "Q4_K_S": (16, {"kv": 16}), "IQ3_M": 13})
        shutil.rmtree(self.models)
        doc = self.upgraded()
        self.assertEqual((self.files_of(doc), doc["context"]), (["Q5_K_M"], 524288))

    def test_a_file_whose_own_header_holds_the_second_context_is_taken_at_that_one(self):
        """By its size it was for the first. It is no question: the shorter of the two contexts that the rules try is taken and said."""
        self.publish_free({"Q4_K_M": (17, {"kv": 5})})
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["questions"], self.files_of(doc), doc["context"]), ("waits", 0, ["Q4_K_M"], 524288))
        self.assertEqual([rule["says"] for rule in doc["rules"]], ["Nessun file di buona qualità ci sta con 1.048.576 token di contesto: il contesto è di 524.288."])

    def test_a_file_that_the_launcher_does_not_take_gives_way_to_the_next(self):
        """It is published among the files of the model, and its header says that it is none."""
        self.publish_free({"Q4_K_M": (17, {"arch": "clip"}), "Q4_K_S": 16})
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.files_of(doc)), ("waits", ["Q4_K_S"]))
        self.assertIn("is a vision projector", self.journal(doc["id"]))

    def test_a_context_that_the_launcher_would_shorten_does_not_fit(self):
        """The row of a mixture of experts can run and name a shorter context than the one that was asked: the start is refused then."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (31, {"kv": 24})}, downloads=500, moe=True)
        self.publish_free({"Q4_K_M": (24, {"kv": 24})}, moe=True)
        self.assertEqual(self.upgraded()["context"], 524288)

    def test_weights_that_are_read_from_the_disk_are_slow_whichever_engine_reads_them(self):
        """llama.cpp and Strata have a warning each for it."""
        runner = upgrade.Runner(self.made().dir, self.launcher_config, self.hands)
        runner._look_at_the_machine()
        for codes, fits in (((), True), (("disk_backed",), False), (("ssd_streaming",), False)):
            row = {"runnable": True, "config": {}, "warnings": [{"code": code, "message": ""} for code in codes]}
            with self.subTest(codes), mock.patch.object(runner.app, "decide", return_value={"engines": {"strata": row}}):
                self.assertEqual((runner._fits({}, 1024), runner._fits({}, 1024, slow=True)), (fits, True))

    def test_the_second_context_is_said_with_what_does_not_fit_at_the_first(self):
        path = write_model(os.path.join(self.work, "Of-Nobody-Q5_K_M.gguf"), 20.5)
        self.publish_free({"Q5_K_M": 20.5, "IQ3_M": 13})
        for words, asked, says in ((path, {}, "Questo file non ci sta con"), ("Test Model 7B", {"quant": "Q5_K_M"}, "Q5_K_M non ci sta con"), ("Test Model 7B", {}, "Nessun file di buona qualità ci sta con")):
            with self.subTest(says):
                doc = self.upgraded(words, **asked)
                self.assertEqual((doc["context"], self.files_of(doc)), (524288, ["Q5_K_M"]))
                self.assertIn("%s 1.048.576 token di contesto: il contesto è di 524.288." % says, [rule["says"] for rule in doc["rules"]])

    def test_a_model_of_which_only_small_files_fit_says_so(self):
        self.publish_free({"Q5_K_M": 22, "IQ3_M": 13})
        doc = self.upgraded()
        self.assertEqual((self.files_of(doc), doc["context"], [rule["what"] for rule in doc["rules"]]), (["IQ3_M"], 1048576, ["quant"]))

    def test_a_file_that_is_no_copy_of_the_original_is_not_measured_and_goes_last(self):
        self.publish_free({"Q4_K_M": (17, {"tokens": 9})})
        self.publish_free({"Q4_K_S": 16}, repo="other/Test-Model-7B-abliterated-GGUF")
        doc = self.upgraded()
        self.assertEqual(sum(word.startswith("--candidate") for word in next(argv for argv in self.hands.ran if argv[0] == "duel")), 1)
        self.assertEqual(self.files_of(doc), ["Q4_K_S", "Q4_K_M"])

    def test_an_original_that_nothing_here_can_score_makes_no_duel(self):
        """Gap 21: the tools that score a file are those of the llama.cpp builds, and none of them reads this one."""
        with mock.patch.object(duel, "architectures_of", return_value=["another"]):
            doc = self.upgraded()
        self.assertEqual((doc["duel"], self.files_of(doc), doc["context"]), (None, ["Q4_K_M"], 1048576))
        self.assertEqual([(rule["what"], rule["gap"]) for rule in doc["rules"]], [("kl", 21)])
        self.assertNotIn("duel", self.hands.names())

    def test_a_duel_that_scored_no_answer_takes_the_largest_file(self):
        """Gap 17: a model that always thinks, and closed no thought within the tokens of the duel."""
        self.kl, self.thinking = {"Q4_K_M": 0.02, "Q4_K_S": 0.01}, "forced"
        doc = self.upgraded()
        self.assertEqual((self.files_of(doc), [(rule["what"], rule["gap"]) for rule in doc["rules"]]), (["Q4_K_M", "Q4_K_S"], [("kl", 17)]))
        self.assertIn("--quant=Q4_K_M", self.hands.ran[-1])

    def test_a_duel_of_other_files_that_has_the_name_is_left_alone(self):
        """The numbers of the upgrades start again when somebody empties their folder, and a duel is planned once: one of other candidates, or against another original, says nothing of these."""
        files, original = {quant: self.on_disk(FREE, "Test-Model-7B-heretic-%s.gguf" % quant) for quant in ("IQ3_M", "Q4_K_M", "Q4_K_S")}, self.on_disk(ORIGINAL, "Test-Model-7B-Q8_0.gguf")
        for name, reference, quants in (("u1-test-model-7b", original, ["IQ3_M"]), ("u2-test-model-7b", files["IQ3_M"], ["Q4_K_M", "Q4_K_S"])):
            with self.subTest(name):
                self.play_duel(["duel", "--reference=" + reference, *("--candidate=%s=%s" % (quant, files[quant]) for quant in quants), "--", name])
                before = slurp(os.path.join(duel.duel_root(), name, "DUEL.json"))
                doc = self.upgraded()
                self.assertEqual((doc["duel"], self.files_of(doc)), (name + "-2", ["Q4_K_M", "Q4_K_S"]))
                self.assertEqual(slurp(os.path.join(duel.duel_root(), name, "DUEL.json")), before)

    def test_the_tool_is_built_when_the_duel_needs_it(self):
        built = []

        def check(engine):
            if not built:
                raise numerics.NumericsError("the tool is missing")
            return "/ref_tool"

        def build(argv):
            built.append(argv)
            return 0, ""

        self.hands.plays["scripts/build-ref-tool.sh"] = build
        with mock.patch.object(numerics, "check_tool", side_effect=check):
            self.upgraded()
        self.assertEqual(built, [["scripts/build-ref-tool.sh", "llama", "vulkan"]])
        self.assertEqual(self.hands.names()[-3:], ["scripts/build-ref-tool.sh", "duel", "new"])

    def test_a_model_of_the_second_build_is_measured_by_its_tool(self):
        self.second_build_reads("llama", "newarch")
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500, arch="newarch")
        self.publish_free({"Q4_K_M": 17}, arch="newarch")
        self.upgraded()
        self.assertIn("--engine=llama-next-vulkan", next(argv for argv in self.hands.ran if argv[0] == "duel"))


class RuleTest(UpgradeBase):
    """What was a question of a programmer's and is a written rule now, told in the report."""

    def test_an_open_clue_is_passed_and_named(self):
        memory = self.open_clue("memory-prediction", "under:llama-vulkan:llama", "Il conto della memoria di questa famiglia è sbagliato di 1,2 GB.")
        header = self.open_clue("header-keys", "llama", "Il file scrive di sé una cosa che nessuno legge.")
        self.open_clue("header-keys", "deepseek41", "Riguarda un altro modello.")
        doc = self.upgraded()
        self.assertEqual(doc["state"], "waits")
        self.assertEqual([word for word in self.hands.ran[-1] if word in (memory, header, "--despite")], ["--despite", memory, "--despite", header])
        self.assertEqual([(rule["what"], rule["says"], rule["gap"]) for rule in doc["rules"]],
                         [("clues", "Il conto della memoria di questa famiglia è sbagliato di 1,2 GB.", None), ("clues", "Il file scrive di sé una cosa che nessuno legge.", None)])
        journal = slurp(os.path.join(paths.campaign_root(), doc["slug"], "DIARIO.md"))
        self.assertIn("not the user's words", journal)  # `new` takes them as his: what is written says whose they are

    def test_despite_goes_to_new_only_while_the_clue_is_open(self):
        self.open_clue("header-keys", "llama")
        self.hands.plays["duel"] = lambda argv: (os.unlink(clues.register_path()), self.play_duel(argv))[1]  # it is closed while the duel runs
        self.assertNotIn("--despite", (self.upgraded(), self.hands.ran[-1])[1])
        opened = []

        def new(argv):  # and one opens just before the command reads the register
            if not opened:
                opened.append(self.open_clue("header-keys", "llama"))
            return self.hands.real(argv)

        self.hands.plays.update(duel=self.play_duel, new=new)
        doc = self.upgraded()
        self.assertEqual((self.hands.names()[-2:], self.hands.ran[-1][4:6], doc["state"]), (["new", "new"], ["--despite", opened[0]], "waits"))

    def test_a_dirty_record_is_committed_and_said(self):
        self.write("docs/amd-rdna3.md", "# Results\nmore\n")
        self.write("overgear/recipes/two.json", "{}\n")
        self.write("README.md", "his own work\n")
        doc = self.upgraded(until="limits")
        self.assertEqual(git(self.repo, "status", "--porcelain").split(), ["M", "README.md"])  # his own work is his to commit
        self.assertEqual(git(self.repo, "show", "--format=%an", "--name-only", "HEAD").split(), ["overgear", "docs/amd-rdna3.md", "overgear/recipes/two.json"])
        self.assertEqual([rule["what"] for rule in doc["rules"]], ["record"])
        self.assertEqual(self.upgraded(until="limits")["rules"], [])

    def test_the_record_of_an_adoption_under_way_is_left_to_it(self):
        """`adopt` commits what it wrote as its last act: with nothing left to commit it would undo the installation."""
        other, parent = campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "other"), os.getppid()
        kept = os.path.join(other.dir, *campaign.ADOPTING_FILE.split("/"))
        os.makedirs(os.path.dirname(kept))
        fsio.write_json(kept, {"pid": parent, "pid_start": gate.start_ticks(parent)})
        self.write("docs/amd-rdna3.md", "# Results\nmore\n")
        head = git(self.repo, "rev-parse", "HEAD")
        doc = self.upgraded(until="limits")
        self.assertEqual((git(self.repo, "rev-parse", "HEAD"), git(self.repo, "status", "--porcelain").split(), doc["rules"]), (head, ["M", "docs/amd-rdna3.md"], []))
        with mock.patch.object(upgrade.Runner, "_changed", side_effect=lambda *words: fsio.write_json(kept, {"pid": 0, "pid_start": 0}) or True):  # it ends while its changes are looked at
            self.upgraded(until="limits")
        self.assertEqual(git(self.repo, "rev-parse", "HEAD"), head)
        fsio.write_json(kept, {"pid": parent, "pid_start": gate.start_ticks(parent) + 1})  # it was cut: its process is gone
        self.assertEqual([rule["what"] for rule in self.upgraded(until="limits")["rules"]], ["record"])
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")

    def test_every_run_looks_again_whether_all_is_ready(self):
        """One that goes on after his answer, or after a release came out, does so days later."""
        doc = self.upgraded(until="find")
        self.write("docs/amd-rdna3.md", "# Results\nmore\n")
        self.status = None
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], len(self.hands.ran)), ("waits", 2))
        self.status = {"engine": {}}
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["slug"], [step["name"] for step in doc["steps"]]), ("test-model-7b-heretic-q4-k-m", list(upgrade.STEPS)))
        self.assertEqual(git(self.repo, "status", "--porcelain"), "")

    def test_a_launcher_that_does_not_answer_is_waited_for(self):
        self.status = None
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.hands.ran), ("waits", []))
        self.assertIn("firemine", doc["waits_for"])
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual([notice["says"] for notice in doc["notices"]], ["«Test Model 7B»: " + doc["waits_for"]])  # it is tried at each start of the PC, and is news once
        self.status = {"engine": {}}
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["slug"], "test-model-7b-heretic-q4-k-m")  # and gone on with when it does

    def test_a_model_with_no_whole_file_is_waited_for(self):
        del self.site.repos[ORIGINAL]
        self.site.publish(FREE, {"Test-Model-7B-heretic-Q4_K_M-00001-of-00002.gguf": 8}, downloads=90)  # they are still sending it
        doc = self.upgraded()
        self.assertEqual((doc["state"], [(rule["what"], rule["gap"]) for rule in doc["rules"]], self.site.downloads), ("waits", [("name", None)], []))
        self.publish_free({"Q4_K_M": 17})
        self.assertEqual(self.files_of(self.go(upgrade.Upgrade.open(doc["id"]))), ["Q4_K_M"])

    # ---- an architecture that no engine reads

    def unread(self) -> str:
        """The model is of an architecture that no build reads; the brain is a model that the second llama.cpp runs. Returns the brain's id."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500, arch="newarch")
        self.publish_free({"Q4_K_M": 17, "Q4_K_S": 16}, arch="newarch")
        brain = self.register(write_model(os.path.join(self.work, "Brain-Q4_K_M.gguf"), 5), start={"engine": "llama-next-vulkan", "options": {"max_context": 8192}})
        self.launcher_config["claude_code"]["model"] = brain
        self.reasons = []
        self.hands.plays["bump"] = self.play_bump
        for patch in (mock.patch.object(bumpjudge, "adoptable", side_effect=lambda data: [] if data["final"] and not self.reasons else self.reasons or ["the final batch is not done"]), mock.patch.object(bumpfile, "save", self.save_bump)):
            patch.start()
            self.addCleanup(patch.stop)
        return brain

    def save_bump(self, data: dict) -> None:
        os.makedirs(bumpfile.bump_dir(data["id"]), exist_ok=True)
        fsio.write_json(os.path.join(bumpfile.bump_dir(data["id"]), "BUMP.json"), data)

    def play_bump(self, argv: list) -> tuple:
        args = cli.build_parser().parse_args(argv)
        if args.bump_command == "new":
            number = 1 + len(os.listdir(bumpfile.bumps_root())) if os.path.isdir(bumpfile.bumps_root()) else 1
            self.save_bump({"id": "p%d" % number, "family": args.family, "pin_from": "a" * 40, "pin_to": "b" * 40, "ref": "b14000", "date": "2026-12-20", "created": "2026-12-22", "patches": [], "jobs": [], "final": None,
                            "finals_failed": [], "batch": None, "adopt": None, "undo": None, "state": "replayed", "why": None, "carry": None})
            return 0, "bump p%d made: %s\n" % (number, bumpfile.bump_dir("p%d" % number))
        data = bumpfile.load(args.id)
        if args.bump_command == "run":
            self.job(bumpfile.bump_dir(args.id), ["bump-run", args.id])
            if not self.hands.codes:  # its job ends well: what it measured is there
                data["final"] = FINAL
        elif args.bump_command == "adopt":
            data.update(state="adopted", adopt={"started": "", "date": "", "ref_from": "b13448", "steps": [], "basis": {}, "accepted": {}, "mentions": [{"path": "README.md", "line": 1, "text": "b13448"}] * 7, "reread": [{}] * 2, "commit": None})
            self.second_build_reads("llama", "newarch")
        else:
            data["adopt"]["commit"] = "c" * 40
        self.save_bump(data)
        return 0, ""

    def test_an_unread_architecture_is_bumped_before_the_files(self):
        brain = self.unread()
        doc = self.upgraded()
        self.assertEqual([argv for argv in self.hands.ran if argv[0] == "bump"],
                         [["bump", "new", "--for-arch=newarch", "--", "llama-next"], ["bump", "run", "--model=" + brain, "--driver=local", "--", "p1"], ["bump", "adopt", "--", "p1"], ["bump", "commit", "--", "p1"]])
        self.assertLess(self.hands.names().index("bump"), self.hands.names().index("fetch", 3))  # nothing of the model was downloaded but the original
        self.assertEqual((doc["state"], self.files_of(doc), self.hands.waited[0]), ("waits", ["Q4_K_M", "Q4_K_S"], ("p1", "j1")))
        self.assertEqual({key: doc["bump"][key] for key in ("id", "measured", "unmeasured", "left", "commit")}, {"id": "p1", "measured": [brain], "unmeasured": [], "left": 9, "commit": "c" * 40})
        self.assertIn("9", next(rule["says"] for rule in doc["rules"] if rule["what"] == "bump"))

    def undo(self, state: str, reads: bool) -> None:
        """Somebody took the adoption of p1 back by hand (`undone`), or is at it (`undoing`); whether the build that is in use still reads the new model."""
        self.save_bump({**bumpfile.load("p1"), "state": state, "undo": {"started": "", "date": "", "steps": [], "why": None, "rebuilt": None, "commit": None}})
        self.second_build_reads("llama", *(["newarch"] if reads else []))

    def test_a_move_that_was_undone_by_hand_is_not_adopted_again(self):
        """`bump adopt` refuses such a bump for ever, and a new one would bring the same release back. Whether the upgrade died before the commit of the adoption, or had gone on to the files."""
        self.unread()
        played = self.hands.plays["bump"]

        def dies(argv):
            if argv[1] == "commit":
                raise Killed
            return played(argv)

        for cut in (True, False):
            with self.subTest(cut=cut):
                shutil.rmtree(bumpfile.bumps_root(), ignore_errors=True)
                self.second_build_reads("llama")
                made, self.hands.plays["bump"] = self.made(), dies if cut else played
                with self.assertRaises(Killed) if cut else contextlib.nullcontext():
                    self.go(made, until="bump")
                self.hands.ran.clear()
                self.undo("undone", reads=False)
                for _ in range(2):  # it is tried every day
                    doc = self.go(made)
                    self.assertEqual((doc["state"], doc["questions"], doc["bump"]["left"], self.hands.ran), ("waits", 1, None, []))
                    self.assertIn("tolta a mano", doc["waits_for"])
                self.second_build_reads("llama", "newarch")  # until an engine reads the model, however that came about
                self.assertEqual(self.files_of(self.go(made)), ["Q4_K_M", "Q4_K_S"])

    def test_nothing_is_chosen_for_an_engine_that_is_going_back(self):
        """The build that reads the model is there until the last moment of the undo."""
        self.unread()
        doc = self.upgraded(until="bump")
        self.hands.ran.clear()
        self.undo("undoing", reads=True)
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], self.hands.ran, doc["waits_for"]), ("waits", [], "Aspetto che il motore di prima sia di nuovo al suo posto."))

    def test_a_bump_that_another_process_adopts_or_undoes_is_waited_for(self):
        self.unread()
        self.play_bump(["bump", "new", "--", "llama-next"])
        with bumpadopt._engine_work("p1", "undo", "undone"), self.assertRaises(bumpfile.BumpError) as caught:
            with bumpadopt._engine_work("p1", "adoption", "adopted"):
                pass
        self.assertIsNotNone(remedies.in_the_way(str(caught.exception)))

    def test_an_engine_that_is_not_built_and_lists_nothing_is_not_taken_for_one_that_reads_it(self):
        self.unread()
        shutil.rmtree(os.path.join(self.work, "build-llama"))
        self.hands.plays[trees.FAMILIES["llama"].build_script] = lambda argv: (1, "error: no network\n")
        self.upgraded(until="bump")
        self.assertIn(["bump", "adopt", "--", "p1"], self.hands.ran)

    def test_the_words_of_a_bump_that_are_read_are_those_that_it_prints(self):
        """No real bump runs in these tests: other words would leave a step that failed in place of one that waits."""
        for words, module in (('f"bump {bump_id} made: ', bump), ('f"no tag of {family} ', bumpfile), ('f"no tag after the pin ', bumpfile)):
            self.assertIn(words, slurp(module.__file__))

    def test_the_models_that_he_does_not_use_are_tried_and_not_measured(self):
        """A bump measures in full the brain and the model of the chat; another adopted model gets the works check of `overgear.brain` on the new engine, and is named."""
        self.unread()
        start = {"engine": "llama-next-vulkan", "options": {"max_context": 8192}}
        chat, other = (self.register(write_model(os.path.join(self.work, name + "-Q4_K_M.gguf"), 5), start=start) for name in ("Chat", "Other"))
        self.status = {"engine": {"state": "ready", "model_id": chat}}
        checked = []

        def works_check(model_id, config, directory, runner=None, note=print):
            checked.append(model_id)
            note("tool call: none")
            return {"passed": False, "why": "no answer", "log": "", "seconds": 1.0}

        with mock.patch("overgear.brain.works_check", works_check):
            doc = self.upgraded()
        self.assertEqual((len(doc["bump"]["measured"]), doc["bump"]["unmeasured"], checked), (2, [other], [other]))
        self.assertIn(chat, doc["bump"]["measured"])
        self.assertEqual([rule["gap"] for rule in doc["rules"] if "Other" in rule["says"]], [24])  # the engine of before is not kept yet, and would mend it
        self.assertRegex(self.journal(doc["id"]), r" works-check\n%s\n    tool call: none\n    \{'passed': False, " % other)

    def test_each_model_of_the_engine_can_be_the_chats_when_none_is_loaded(self):
        """A measurement stops the engine of the chat, and a clip takes its place: nothing says then which of them is his, so none is left without its measurements."""
        brain = self.unread()
        chat = self.register(write_model(os.path.join(self.work, "Chat-Q4_K_M.gguf"), 5), start={"engine": "llama-next-vulkan", "options": {"max_context": 8192}})
        with test_media.klein_fingerprint():
            draws = self.register(test_media.klein_set(os.path.join(self.work, "klein")))
        for engine in ({}, {"state": "stopped", "model_id": chat}, {"state": "stopped", "model_id": brain}, {"state": "ready", "model_id": draws}):
            with self.subTest(engine):
                self.status = {"engine": engine}
                self.second_build_reads("llama")
                record = self.upgraded(until="bump")["bump"]
                self.assertEqual((sorted(record["measured"]), record["unmeasured"]), (sorted([brain, chat]), []))

    def test_a_bump_that_was_cut_after_its_adoption_is_finished(self):
        """The new engine reads the model, and what the adoption changed in the repository is still to be committed; or it is, and the record does not know."""
        self.unread()
        played = self.hands.plays["bump"]
        for committed, left in ((False, [["bump", "commit", "--", "p1"]]), (True, [])):
            with self.subTest(committed=committed):
                def dies(argv):
                    answer = played(argv) if argv[1] != "commit" or committed else None
                    if argv[1] == "commit":
                        raise Killed
                    return answer

                self.second_build_reads("llama")
                made, self.hands.plays["bump"] = self.made(), dies
                with self.assertRaises(Killed):
                    self.go(made)
                self.hands.plays["bump"] = played
                self.hands.ran.clear()
                doc = self.go(made)
                self.assertEqual(([argv for argv in self.hands.ran if argv[0] == "bump"], doc["bump"]["commit"], doc["bump"]["left"], doc["state"]), (left, "c" * 40, 9, "waits"))

    def test_a_bump_that_is_not_adoptable_waits(self):
        self.unread()
        self.reasons = ["the series of the brain says slower"]
        doc = self.upgraded()
        self.assertEqual((doc["state"], [argv[1] for argv in self.hands.ran if argv[0] == "bump"]), ("waits", ["new", "run"]))
        self.assertEqual([(rule["what"], rule["gap"]) for rule in doc["rules"]], [("bump", 24)])
        self.assertNotIn(FREE, [repo for repo, _ in self.site.downloads])
        # a day later the same release would hold the card for hours to say the same: it is not measured again
        self.hands.ran.clear()
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((doc["state"], self.hands.ran), ("waits", []))
        self.second_build_reads("llama", "newarch")  # until an engine reads the model, however that came about
        self.assertEqual(self.files_of(self.go(upgrade.Upgrade.open(doc["id"]))), ["Q4_K_M", "Q4_K_S"])

    def test_a_bump_that_failed_waits_too(self):
        """A build that breaks, or a patch that nobody can carry, ends the bump: there is nothing to adopt."""
        self.unread()
        played, self.hands.codes = self.hands.plays["bump"], [1]

        def bump_(argv):
            answer = played(argv)
            if argv[1] == "run":
                self.save_bump({**bumpfile.load("p1"), "state": "failed", "why": "it does not build"})
            return answer

        self.hands.plays["bump"] = bump_
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["bump"]["refused"], [argv[1] for argv in self.hands.ran if argv[0] == "bump"]), ("waits", ["it does not build"], ["new", "run"]))

    def test_a_bump_that_stops_is_run_again_and_then_waited_for(self):
        self.unread()
        self.hands.codes = [batch.STOPPED_CODE] * 3
        doc = self.upgraded()
        self.assertEqual((doc["state"], [argv[1] for argv in self.hands.ran if argv[0] == "bump"]), ("waits", ["new", "run", "run", "run"]))
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["bump"]["id"], "p1")  # the same bump, gone on with
        self.assertEqual([argv[1] for argv in self.hands.ran if argv[0] == "bump"][4:], ["run", "adopt", "commit"])

    def test_a_bump_whose_job_runs_is_waited_for_and_not_run_again(self):
        """The runner died with the machine's session, and the job that measures the new engine did not."""
        self.unread()
        self.hands.codes = [0]  # its job has measured nothing when it starts
        waited = []

        def wait(dossier, job_id):
            waited.append((dossier.state["slug"], job_id))
            if len(waited) == 1:
                raise Killed
            self.save_bump({**bumpfile.load("p1"), "final": FINAL})
            return 0

        made = self.made()
        with mock.patch.object(self.hands, "wait", wait):
            with self.assertRaises(Killed):
                self.go(made)
            path = os.path.join(bumpfile.bump_dir("p1"), "jobs", "j1.json")
            fsio.write_json(path, {**json.loads(slurp(path)), "state": "running", "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "exit_code": None})
            self.go(made, until="bump")
        self.assertEqual((waited, [argv[1] for argv in self.hands.ran if argv[0] == "bump"]), ([("p1", "j1")] * 2, ["new", "run", "adopt", "commit"]))

    def test_a_step_that_another_measurement_is_in_the_way_of_looks_again(self):
        """The lab runs one batch at a time, and an engine is not replaced under a measurement: that is no failure, and there is nothing to ask. One that does fail is made once more all the same."""
        self.unread()
        played, made, slept, ends = self.hands.plays["bump"], self.made(), [], {"run": ["busy", "busy", "it is on fire"], "adopt": ["busy"]}

        def refusal(which):
            """What the real one says while another batch runs."""
            with batch.hold_lab("b7", None), self.assertRaises((batch.BatchError, bumpfile.BumpError)) as caught:
                if which == "adopt":
                    bumpadopt.adopt("p1")
                else:
                    batch._one_runner(types.SimpleNamespace(id="b8")).__enter__()
            return "overgear: %s\n" % caught.exception

        def bump_(argv):
            which = argv[1]
            if not ends.get(which):
                return played(argv)
            says = ends[which].pop(0).replace("busy", refusal(which))
            if which == "adopt":
                return 1, says
            self.hands.codes = [1]  # the job is made, and ends with that line
            self.job(bumpfile.bump_dir("p1"), ["bump-run", "p1"], log=says)
            return 0, ""

        self.hands.plays["bump"] = bump_
        with mock.patch.object(time, "sleep", side_effect=lambda seconds: slept.append((seconds, self.said_of(made.read(), "bump")))):
            doc = self.go(made)
        waits = [(upgrade.BUSY_S, "Aspetto che il PC finisca un altro lavoro")] * 2
        self.assertEqual(slept, [*waits, (upgrade.RETRY_S, upgrade.DOING["bump"]), waits[0]])
        self.assertEqual((self.files_of(doc), [rule["what"] for rule in doc["rules"]]), (["Q4_K_M", "Q4_K_S"], ["busy", "bump"]))

    def test_a_launcher_that_is_busy_is_no_failure_of_a_step(self):
        """A calibration, a clip or another holder of the card: the launcher is asked for an hour, and the command gives up then (`launcher.BUSY_WAIT_S`). Nothing was wrong with the step, nor with one that wanted a calibration
        of its own (`calibration_running`)."""
        source = slurp(httpd.__file__)
        refusals = set(re.findall(r'ApiError\(409, "(\w+)"', source[source.index("def reserve_gpu("):source.index("def renew_gpu(")]))
        self.assertIn("media_running", refusals)
        for code in sorted(refusals.union(launcher.BUSY_CODES, ["calibration_running"])):
            with self.subTest(code):
                says, again = "overgear: %s\n" % launcher.LauncherError(409, code, "the GPU is somebody else's"), [True]

                def duel_(argv):
                    """Its job is made, and is refused the card."""
                    answer, directory = self.play_duel(argv), os.path.join(duel.duel_root(), argv[-1])
                    os.unlink(os.path.join(directory, "DUEL.json"))
                    self.job(directory, ["duel-run"], log=says, state="failed", exit_code=1)
                    return answer

                self.hands.plays.update({"duel": duel_, "duel-run": lambda argv: (1, says) if again and again.pop() else self.play_duel_run(argv)})
                self.hands.codes = [1]
                with mock.patch.object(time, "sleep") as slept:
                    doc = self.upgraded()
                self.assertEqual(slept.call_args_list, [mock.call(upgrade.BUSY_S)] * 2)
                self.assertEqual((self.files_of(doc), [rule["what"] for rule in doc["rules"]]), (["Q4_K_M", "Q4_K_S"], ["busy"]))
        # a hold that was lost in the middle is a step that failed: it is made again at once, and not for ever
        self.assertIsNone(remedies.in_the_way(str(launcher.LauncherError(409, "reservation_lost", "it was dropped"))))

    def test_an_engine_that_reads_it_and_cannot_be_built_is_waited_for(self):
        """Gap 8: nothing repairs an engine whose script fails; and no other engine is moved for a model that this one is made for."""
        script = trees.FAMILIES["strata"].build_script
        self.hands.plays[script] = lambda argv: (1, "error: no network\n")
        doc = self.go(self.with_reference(fixtures.inkling_gguf(self.work)))
        self.assertEqual((doc["state"], [(rule["what"], rule["gap"]) for rule in doc["rules"]], self.hands.ran), ("waits", [("engine", 8)] * 2, [[script]]))

    def test_a_bump_that_the_machine_went_off_with_is_not_run_again_by_itself(self):
        """Its job ends as one that stopped, with the reason in its log."""
        self.unread()
        played, self.hands.codes = self.hands.plays["bump"], [batch.STOPPED_CODE]

        def bump_(argv):
            answer = played(argv)
            if argv[1] == "run":
                fsio.write_text(os.path.join(bumpfile.bump_dir("p1"), "jobs", "j1.log"), self.power_off())
            return answer

        self.hands.plays["bump"] = bump_
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["ask"]["what"], [argv[1] for argv in self.hands.ran if argv[0] == "bump"]), ("asks", "power", ["new", "run"]))

    def test_an_architecture_that_no_release_reads_waits_for_one(self):
        self.unread()
        self.hands.plays["bump"] = lambda argv: (1, "overgear: no tag after the pin names the architecture newarch: none of the 12 tags\n")
        doc = self.upgraded()
        self.assertEqual((doc["state"], [(rule["what"], rule["gap"]) for rule in doc["rules"]]), ("waits", [("engine", None)]))
        self.assertEqual([argv[1] for argv in self.hands.ran if argv[0] == "bump"], ["new"])


class QuestionTest(UpgradeBase):
    def test_the_twelve_questions(self):
        self.assertEqual(sorted(upgrade.QUESTIONS), ["abliterated", "context", "discard", "disk", "drafter", "failed", "large", "maker-code", "name", "paused", "power", "waits"])

    def test_a_name_of_two_models_lists_them_and_his_choice_is_that_model(self):
        for size in ("4B", "30B", "9B", "70B", "2B", "12B"):
            self.publish_free({"Q4_K_M": 17}, repo="free/Test-Model-%s-heretic-GGUF" % size, tags=["base_model:quantized:free/Test-Model-%s" % size])
        doc = self.upgraded("Test Model")
        ask = self.ask(doc, "name", *doc["ask"]["answers"][:-1])
        self.assertEqual(len(ask["answers"]), upgrade.MAX_NAMES + 1)
        self.assertEqual((ask["id"], self.site.downloads), ("u1-q1", []))
        self.assertEqual(self.hands.names(), ["find", "find"])  # the second reads the models of the question: his words alone had not said how large each is
        number = ask["answers"].index("Test-Model-7B, di maker (30,0 GB)") + 1
        self.assertEqual(self.go(self.answer(doc, number))["slug"], "test-model-7b-heretic-q4-k-m")

    def test_a_model_whose_name_is_all_that_he_wrote_is_that_model(self):
        """What was made with its name has a word more, which is no version of it: he is asked nothing."""
        for name in ("small/Test-Model", "free/Test-Model-30B"):
            self.publish_free({"Q4_K_M": 17}, repo=name + "-heretic-GGUF", tags=["base_model:quantized:" + name])
        doc = self.upgraded("Test Model")
        self.assertEqual((doc["questions"], doc["original"], doc["slug"]), (0, "small/Test-Model", "test-model-heretic-q4-k-m"))

    def test_a_name_that_nobody_has(self):
        doc = self.upgraded("Test Modello")
        self.assertEqual(self.ask(doc, "name", AWAIT)["says"], UNKNOWN % "Test Modello")  # neither a name nor a card has it: he can wait for it
        self.assertEqual(doc["rules"], [])
        # it finds others: those are what he can press
        with mock.patch.object(hf, "search", side_effect=lambda query, **more: self.site.search("Test", **more)):
            doc = self.upgraded("Test Modello")
        self.assertEqual(self.ask(doc, "name", "Test-Model-7B, di maker (30,0 GB)", AWAIT)["says"], "Quale di questi è «Test Modello»? Scrivi solo il nome del modello, senza contesto né altre parole.")

    def test_a_model_that_draws_is_no_model_for_the_chat(self):
        with test_media.klein_fingerprint():
            doc = self.go(self.with_reference(test_media.klein_set(os.path.join(self.work, "klein"))))
        self.assertIn("immagini", self.ask(doc, "name")["says"])
        self.assertEqual(self.hands.ran, [])

    def test_words_that_name_no_model_are_not_searched(self):
        self.ask(self.upgraded("GGUF"), "name")
        self.assertEqual(self.hands.ran, [])

    def test_a_repository_that_he_named_is_read_whatever_is_more_downloaded(self):
        """He typed the id of one repository, and a search of the name of its model reads eight others, of versions that the name can mean too."""
        del self.site.repos[FREE]
        for number in range(2501, 2510):
            self.publish_free({"Q4_K_M": 17}, repo="free/Test-Model-7B-%d-heretic-GGUF" % number, tags=["base_model:quantized:maker/Test-Model-7B-%d" % number])
        self.publish_free({"Q4_K_M": 17}, repo="late/Test-Model-7B-heretic-GGUF", downloads=1)
        doc = self.upgraded("late/Test-Model-7B-heretic-GGUF")
        self.assertEqual((doc["asked"]["repo"], doc["model"], doc["questions"], [repo for repo, _ in self.site.downloads]), ("late/Test-Model-7B-heretic-GGUF", "Test-Model-7B", 0, [ORIGINAL, "late/Test-Model-7B-heretic-GGUF"]))

    def test_no_abliterated_file_is_a_question_that_names_the_others(self):
        del self.site.repos[FREE]
        self.publish_free({"Q4_K_M": 17}, repo="other/Fine-Test-Model-7B-heretic-GGUF", downloads=3)
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "Test-Model-7B-Q4_K_M.gguf": 17}, downloads=500)
        doc = self.upgraded("Test Model 7B")
        ask = self.ask(doc, "abliterated", "Usa Fine-Test-Model-7B, di other (17,0 GB)", "Installa Test-Model-7B così com'è")
        self.assertEqual(self.site.downloads, [])
        as_it_is = self.go(self.answer(doc, 2))
        self.assertEqual((as_it_is["slug"], as_it_is["asked"]["abliterated"]), ("test-model-7b-q4-k-m", False))
        doc = self.upgraded("Test Model 7B")
        self.assertEqual(self.go(self.answer(doc, 1))["slug"], "fine-test-model-7b-heretic-q4-k-m")
        self.assertEqual(ask["id"], "u1-q1")

    def test_a_context_that_does_not_fit_is_a_question_with_the_longest_that_does(self):
        doc = self.upgraded(quant="Q5_K_M", context=1048576)
        ask = self.ask(doc, "context", *doc["ask"]["answers"][:2])
        self.assertIn("1.048.576", ask["says"])
        longest = int(re.fullmatch(r"Usa ([\d.]+) token di contesto", ask["answers"][0]).group(1).replace(".", ""))
        # what the launcher counts for a start of that file: its weights, 2 GiB of buffers and 2 KiB a token (`write_model`)
        fixed = os.path.getsize(self.site.repos[FREE]["files"]["Test-Model-7B-heretic-Q5_K_M.gguf"]) + 2048 * MIB
        self.assertTrue(fixed + longest * 2048 <= ROOM + 4096 < fixed + (longest + 1024) * 2048 + 8192)
        self.assertEqual(ask["answers"][1], "Usa un file più piccolo (Q4_K_M, 17,0 GB)")
        shorter, smaller = self.go(self.answer(doc, 1)), None
        self.assertEqual((shorter["context"], self.files_of(shorter)), (longest, ["Q5_K_M"]))
        doc = self.upgraded(quant="Q5_K_M", context=1048576)
        smaller = self.go(self.answer(doc, 2))
        self.assertEqual((smaller["context"], self.files_of(smaller)), (1048576, ["Q4_K_M"]))

    def test_the_longest_context_is_the_last_step_that_fits(self):
        """From the memory, or slowly when that is what is asked; and his own context whole, which may be no multiple of the step."""
        runner, step = upgrade.Runner(self.made().dir, self.launcher_config, self.hands), upgrade.CONTEXT_STEP
        for last in range(10):
            with mock.patch.object(runner, "_fits", side_effect=lambda descriptor, context, slow: context <= (last * step if slow else last * step // 2)):
                self.assertEqual((runner._longest({}, 9 * step), runner._longest({}, 9 * step, slow=True)), (last // 2 * step, last * step))
        for held, longest in ((5000, 5000), (4999, 4096), (500, 0)):
            with mock.patch.object(runner, "_fits", side_effect=lambda descriptor, context, slow: context <= held):
                self.assertEqual(runner._longest({}, 5000), longest)

    def test_a_shorter_context_is_never_taken_without_asking(self):
        """He named no context: 1,048,576 and 524,288 are tried, and a shorter one is his to accept (gap 3)."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (30, {"kv": 16})}, downloads=500)
        self.publish_free({"Q4_K_M": (17, {"kv": 16}), "Q4_K_S": (16, {"kv": 16})})
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["ask"]["what"], len(doc["ask"]["answers"])), ("asks", "context", 2))
        self.assertIn("524.288", doc["ask"]["says"])
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done)[0]), ("waits", "Q4_K_S"))  # the longest is the smaller file's
        self.assertLess(done["context"], 524288)

    def test_the_context_that_is_offered_is_what_the_files_own_header_holds(self):
        """By its size it would hold twice as much: his answer has to be the last one."""
        self.publish_free({"Q4_K_M": (17, {"kv": 16})})
        doc = self.upgraded()
        self.assertEqual((doc["ask"]["what"], len(doc["ask"]["answers"])), ("context", 2))
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done)), ("waits", ["Q4_K_M"]))
        self.assertLess(done["context"], 524288)

    def test_a_quantization_that_nobody_publishes_is_asked_about_before_a_download(self):
        doc = self.upgraded(quant="Q4_0")
        self.ask(doc, "context", "Usa Q4_K_M (17,0 GB)", "Usa Q4_K_S (16,0 GB)")
        self.assertEqual(self.site.downloads, [])
        self.assertEqual(self.files_of(self.go(self.answer(doc, 2))), ["Q4_K_S"])

    def test_a_quantization_that_cannot_be_downloaded_is_asked_about(self):
        self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf", size=5)  # a file of his with the same name
        doc = self.upgraded(quant="Q4_K_M")
        ask = self.ask(doc, "context", "Usa un file più piccolo (Q4_K_S, 16,0 GB)")
        self.assertNotIn("contesto", ask["says"])  # its size is not why
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_S"])
        os.unlink(self.local(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf"))
        self.on_disk(FREE, "Test-Model-7B-heretic-IQ3_M.gguf", size=5)
        self.ask(self.upgraded(quant="IQ3_M"), "context", "Usa Q4_K_M (17,0 GB)")  # which is no smaller one

    def test_a_file_that_cannot_be_downloaded_is_not_offered_again(self):
        """The question about one of two such files would bring back the question about the other, for ever."""
        self.publish_free({"Q4_K_M": 17, "Q4_K_S": 16})
        names = ["Test-Model-7B-heretic-%s.gguf" % quant for quant in ("Q4_K_M", "Q4_K_S")]
        for name in names:
            self.on_disk(FREE, name, size=5)  # files of his with the same names
        doc = self.upgraded(quant="Q4_K_M")
        self.ask(doc, "context", "Usa un file più piccolo (Q4_K_S, 16,0 GB)")
        doc = self.go(self.answer(doc, 1))
        self.assertEqual((doc["state"], doc["questions"], doc["refused"]), ("waits", 2, ["%s/%s" % (FREE, name) for name in names]))
        os.unlink(self.local(FREE, names[1]))  # the next run looks at the site again, and tries both
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual((self.files_of(doc), doc["refused"]), (["Q4_K_S"], []))

    def test_with_no_original_a_file_that_cannot_be_downloaded_is_as_one_that_nobody_publishes(self):
        """The header that was read on the site judges the others: the one that the rules choose is offered."""
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q4_K_M": 17, "Q4_K_S": 16, "IQ3_M": 12})
        self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf", size=5)  # a file of his with the same name
        doc = self.upgraded(quant="Q4_K_M")
        ask = self.ask(doc, "context", "Usa un file più piccolo (Q4_K_S, 16,0 GB)")
        self.assertEqual((ask["says"], self.site.downloads), ("Q4_K_M di questo modello non si può scaricare.", []))
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_S"])
        shutil.rmtree(self.models)
        for quant in ("Q4_K_M", "Q4_K_S"):
            self.on_disk(FREE, "Test-Model-7B-heretic-%s.gguf" % quant, size=5)
        doc = self.upgraded()  # he named none: the next one is taken, and is said to be of few bits
        self.assertEqual((self.files_of(doc), doc["questions"], [rule["what"] for rule in doc["rules"]]), (["IQ3_M"], 0, ["kl", "quant"]))

    def test_with_no_original_a_slow_file_that_cannot_be_downloaded_gives_way_too(self):
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 40}, moe=True)
        self.on_disk(FREE, "Test-Model-7B-heretic-Q8_0.gguf", size=5)  # a file of his with the same name
        doc = self.go(self.answer(self.upgraded(quant="Q8_0"), 2))
        self.assertEqual(self.ask(doc, "context", "Usa un file più piccolo (Q4_K_M, 40,0 GB)")["says"], "Q8_0 di questo modello non si può scaricare.")
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_M"])
        shutil.rmtree(self.models)
        self.publish_free({"Q8_0": 142, "Q6_K": 112}, moe=True)  # what is left is a slow one too
        self.on_disk(FREE, "Test-Model-7B-heretic-Q6_K.gguf", size=5)
        doc = self.go(self.answer(self.upgraded(), 1))
        self.ask(doc, "context", "Usa Q8_0 (142,0 GB), anche se sarà lento")
        self.assertEqual((self.files_of(self.go(self.answer(doc, 1))), doc["questions"]), (["Q8_0"], 2))

    def test_what_comes_out_later_takes_the_place_of_a_slow_file_that_cannot_be_downloaded(self):
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q6_K": 112}, moe=True)
        self.on_disk(FREE, "Test-Model-7B-heretic-Q6_K.gguf", size=5)  # a file of his with the same name
        doc = self.go(self.answer(self.upgraded(), 1))
        self.assertEqual((doc["state"], doc["questions"], self.site.downloads), ("waits", 2, []))
        self.publish_free({"Q6_K": 112, "Q4_K_M": 40, "Q5_K_M": 44}, moe=True)
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        ask = self.ask(doc, "context", "Usa un file più piccolo (Q4_K_M, 40,0 GB)")
        self.assertEqual(ask["says"], "Il file che avevi scelto non si può scaricare.")

    def test_a_model_that_only_the_disk_holds_is_one_question(self):
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q4_K_M": 170, "IQ1_S": 104}, moe=True)
        doc = self.upgraded()
        ask = self.ask(doc, "large", "Sì, anche se sarà lento")
        self.assertIn("104,0 GB", ask["says"])
        self.assertEqual((self.site.downloads, [(rule["what"], rule["gap"]) for rule in doc["rules"]]), ([], [("large", 26)]))  # how fast is not known before it is measured
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done), done["context"]), ("waits", ["IQ1_S"], 1048576))
        self.assertIn("Il file che si può usare è di 104,0 GB", self.ask(self.upgraded(quant="Q8_0"), "large", "Sì, anche se sarà lento")["says"])  # his is nowhere

    def test_a_quantization_of_his_that_does_not_stay_in_the_memory_is_asked_about_beside_a_file_that_does(self):
        """`large` is for a model of which no file stays there: of this one, two do."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 60}, downloads=500, moe=True)
        self.publish_free({"Q8_0": 101.3, "Q6_K": 80, "Q4_K_M": 40, "IQ3_M": 30}, moe=True)
        for number, quant in ((1, "Q4_K_M"), (2, "Q8_0")):
            with self.subTest(quant):
                doc = self.upgraded(quant="q8_0")
                ask = self.ask(doc, "context", "Usa un file più piccolo (Q4_K_M, 40,0 GB)", "Usa Q8_0 anche se sarà lento")
                self.assertIn("Q8_0 è di 101,3 GB", ask["says"])
                self.assertEqual((self.site.downloads, [(rule["what"], rule["gap"]) for rule in doc["rules"]]), ([], [("large", 26)]))
                done = self.go(self.answer(doc, number))
                self.assertEqual((done["state"], self.files_of(done)), ("waits", [quant]))
                self.assertEqual([argv[3:] for argv in self.hands.ran if argv[0] == "fetch"], [*([[ORIGINAL, "Q8_0"]] if quant == "Q4_K_M" else []), [FREE, quant]])  # one that only the disk holds is not scored
                self.assertEqual([path for repo, path in self.site.downloads if repo == FREE], ["Test-Model-7B-heretic-%s.gguf" % quant])
                self.site.downloads.clear(), self.hands.ran.clear()
                shutil.rmtree(self.models)

    def test_a_smaller_file_at_a_shorter_context_is_said_before_a_slow_one(self):
        """No file holds a context that the rules try. His does not stay in the memory at any, and a smaller one does."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (30, {"kv": 16})}, downloads=500)
        self.publish_free({"Q5_K_M": (23, {"kv": 16}), "Q4_K_M": (17, {"kv": 16}), "Q4_K_S": (16, {"kv": 16})})
        doc = self.upgraded(quant="Q5_K_M")
        ask = self.ask(doc, "context", doc["ask"]["answers"][0], "Usa Q5_K_M anche se sarà lento")
        said = re.fullmatch(r"Usa un file più piccolo \(Q4_K_S, 16,0 GB\) con ([\d.]+) token di contesto", ask["answers"][0])
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done), italian(done["context"])), ("waits", ["Q4_K_S"], said.group(1)))

    def test_a_file_of_few_bits_that_stays_in_the_memory_is_said_before_a_slow_one(self):
        """The same with no quantization of his: the files of 4 bits or more go first, and here none of them stays there."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (30, {"kv": 16})}, downloads=500)
        self.publish_free({"Q4_K_M": (23, {"kv": 16}), "IQ3_M": (16, {"kv": 16})})
        doc = self.upgraded()
        ask = self.ask(doc, "context", doc["ask"]["answers"][0])
        self.assertRegex(ask["answers"][0], r"^Usa [\d.]+ token di contesto$")
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done), [rule["what"] for rule in done["rules"]]), ("waits", ["IQ3_M"], ["quant"]))

    def test_the_longest_context_is_that_of_a_file_of_4_bits_or_more(self):
        """One of fewer bits is smaller and would hold a longer one: it is no reason to take it."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (30, {"kv": 16})}, downloads=500)
        self.publish_free({"Q4_K_M": (17, {"kv": 16}), "IQ3_M": (16, {"kv": 16})})
        doc = self.upgraded()
        self.ask(doc, "context", doc["ask"]["answers"][0])
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_M"])

    def test_a_slow_file_that_no_engine_would_start_is_not_downloaded(self):
        """A dense model is never read from the disk: what the card and the RAM do not hold is too much. The header of the original says so before the hour of a download."""
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 17})
        doc = self.go(self.answer(self.upgraded(quant="Q8_0"), 2))
        ask = self.ask(doc, "context", "Usa un file più piccolo (Q4_K_M, 17,0 GB)")
        self.assertIn("Q8_0", ask["says"])
        self.assertEqual(self.site.downloads, [])
        doc = self.go(self.answer(doc, 1))
        self.assertEqual((self.files_of(doc), doc["reference"]["original"], [repo for repo, _ in self.site.downloads]), (["Q4_K_M"], True, [ORIGINAL, FREE]))  # the smaller one is scored
        # with no other file there is one to wait for, and nothing to ask, today or tomorrow, until it is there
        self.publish_free({"Q8_0": 101.3})
        self.site.downloads.clear()
        doc = self.upgraded()
        for _ in range(2):
            self.assertEqual((doc["state"], doc["questions"], self.site.downloads), ("waits", 1, []))
            doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 17})
        self.assertEqual(self.files_of(self.go(upgrade.Upgrade.open(doc["id"]))), ["Q4_K_M"])

    def test_a_slow_file_that_cannot_be_downloaded_gives_way_as_any_other(self):
        """It is no step that fails: to make it again would end in the same refusal."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 60}, downloads=500, moe=True)
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 40}, moe=True)
        self.on_disk(FREE, "Test-Model-7B-heretic-Q8_0.gguf", size=5)  # a file of his with the same name
        doc = self.go(self.answer(self.upgraded(quant="Q8_0"), 2))
        self.assertIn("Q8_0 di questo modello non si può scaricare", self.ask(doc, "context", "Usa un file più piccolo (Q4_K_M, 40,0 GB)")["says"])
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_M"])

    def test_the_context_of_a_slow_file_is_the_one_that_its_own_header_holds(self):
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 60}, downloads=500, moe=True)
        self.publish_free({"Q8_0": (101.3, {"kv": 30}), "Q4_K_M": 40}, moe=True)
        done = self.go(self.answer(self.upgraded(quant="Q8_0"), 2))
        self.assertEqual((done["state"], self.files_of(done), done["context"]), ("waits", ["Q8_0"], 524288))

    def test_a_slow_file_is_asked_about_when_the_others_cannot_be_downloaded(self):
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 60}, downloads=500, moe=True)
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 40}, moe=True)
        self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf", size=5)  # a file of his with the same name
        doc = self.upgraded()
        self.assertIn("101,3 GB", self.ask(doc, "large", "Sì, anche se sarà lento")["says"])
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q8_0"])
        doc = self.upgraded(quant="Q4_K_M")  # the same when it is the one that he asked
        ask = self.ask(doc, "context", "Usa Q8_0 (101,3 GB), anche se sarà lento")
        self.assertEqual((ask["says"], [(rule["what"], rule["gap"]) for rule in doc["rules"]]), ("Q4_K_M di questo modello non si può scaricare.", [("large", 26)]))
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q8_0"])

    def test_his_yes_to_a_slow_file_is_for_that_file(self):
        del self.site.repos[ORIGINAL]
        self.publish_free({"Q4_K_M": 170, "IQ1_S": 104}, moe=True)
        doc = self.upgraded()
        self.publish_free({"Q4_K_M": 170}, moe=True)  # the site no longer has it
        doc = self.go(self.answer(doc, 1))
        ask = self.ask(doc, "large", "Sì, anche se sarà lento")
        self.assertEqual((ask["id"], self.site.downloads, len(doc["rules"])), ("u1-q2", [], 1))  # the report says a rule once
        self.assertIn("170,0 GB", ask["says"])

    def test_a_model_that_is_slow_by_its_own_header_is_the_same_question(self):
        """The size alone let it through: a dense model that keeps layers in the RAM, and experts that the RAM of this moment does not hold."""
        for size, moe in ((30, False), (70, True)):
            with self.subTest(moe=moe):
                self.publish_free({"Q5_K_M": size + 2, "Q4_K_M": size}, moe=moe)
                self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 31}, downloads=500, moe=moe)
                doc = self.upgraded()
                ask = self.ask(doc, "large", "Sì, anche se sarà lento")
                self.assertIn("%d,0 GB" % size, ask["says"])
                self.assertEqual([repo for repo, _ in self.site.downloads], [ORIGINAL])
                done = self.go(self.answer(doc, 1))
                self.assertEqual((done["state"], self.files_of(done), done["asked"]["large"]), ("waits", ["Q4_K_M"], "%s/Test-Model-7B-heretic-Q4_K_M.gguf" % FREE))
                self.site.downloads.clear()
                shutil.rmtree(self.models)

    def test_a_slow_file_that_he_named_by_its_path_is_the_same_question(self):
        del self.site.repos[ORIGINAL]
        path = write_model(os.path.join(self.work, "Mine-Q4_K_M.gguf"), 30)
        doc = self.upgraded(path)
        self.assertIn("Questo file è di 30,0 GB", self.ask(doc, "large", "Sì, anche se sarà lento")["says"])
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], done["files"][0]["path"], done["questions"]), ("waits", path, 1))

    def slowly(self, kv: int) -> int:
        """The longest context that a mixture of experts of any size runs at, of `kv` KiB a token (`write_model`): its experts are in the RAM or on the disk, and the card has the context alone, beside 2 GiB of buffers."""
        return (ROOM - 2048 * MIB) // ((kv + 1) * 1024) // upgrade.CONTEXT_STEP * upgrade.CONTEXT_STEP

    def test_a_slow_file_of_his_and_the_longest_context_that_it_runs_at_are_one_question(self):
        """A mixture of experts larger than the memory, of which the card does not hold the context: the trained one, or the one that he asked."""
        del self.site.repos[ORIGINAL]
        path, longest = write_model(os.path.join(self.work, "Mine-IQ1_S.gguf"), 85.7, moe=True, kv=96, trained=262144), self.slowly(96)
        for context in (None, 262144):
            with self.subTest(context):
                doc = self.upgraded(path, context=context)
                ask = self.ask(doc, "large", "Sì, con %s token di contesto, anche se sarà lento" % italian(longest))
                self.assertEqual(ask["says"], "Questo file è di 85,7 GB: in questo PC non ci sta tutto in memoria, quindi risponderà piano. Regge al massimo %s token di contesto." % italian(longest))
                self.assertEqual([(rule["what"], rule["gap"]) for rule in doc["rules"] if rule["what"] == "large"], [("large", 26)])
                done = self.go(self.answer(doc, 1))
                self.assertEqual((done["state"], [entry["path"] for entry in done["files"]], done["context"], done["questions"]), ("waits", [path], longest, 1))
                self.assertIsNotNone(done["slug"])
        doc = self.upgraded(path, context=longest)  # one that it runs at is his, and nothing is said of it
        self.assertNotIn("contesto", self.ask(doc, "large", "Sì, anche se sarà lento")["says"])
        self.assertEqual(self.go(self.answer(doc, 1))["context"], longest)

    def test_a_slow_file_of_his_that_the_card_holds_no_longer_is_asked_about_again(self):
        """The desktop took more of the card between the question and his yes."""
        del self.site.repos[ORIGINAL]
        path = write_model(os.path.join(self.work, "Mine-IQ1_S.gguf"), 85.7, moe=True, kv=96, trained=262144)
        doc, before = self.upgraded(path), self.slowly(96)
        self.write_vram(1_700_000_000)
        doc = self.go(self.answer(doc, 1))
        ask = self.ask(doc, "context", doc["ask"]["answers"][0])
        self.assertEqual(ask["says"], "Questo file non può funzionare in questo PC con %s token di contesto, nemmeno piano." % italian(before))
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], ask["answers"][0]), ("waits", "Usa %s token di contesto" % italian(done["context"])))
        self.assertTrue(before - 12 * upgrade.CONTEXT_STEP < done["context"] < before)  # 954 MiB more, at 97 KiB a token

    def test_a_file_of_his_that_runs_at_no_context_is_told_so(self):
        """Neither from the memory nor slowly: a dense model that the card and the RAM do not hold, and a mixture of experts of which the card holds no context at all."""
        del self.site.repos[ORIGINAL]
        for name, size, more in (("Dense", 101.3, {}), ("Experts", 17, {"moe": True, "kv": 400000})):
            with self.subTest(name):
                doc = self.upgraded(write_model(os.path.join(self.work, name + "-Q4_K_M.gguf"), size, **more))
                self.assertEqual(self.ask(doc, "context")["says"], "Questo file non ci sta in questo PC, a nessun contesto.")

    def test_a_slow_file_that_runs_only_at_a_shorter_context_is_not_waited_for(self):
        """The first question comes before anything is downloaded, and the context that a model runs at is known once a header is here."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 250}, downloads=500, moe=True, kv=96, trained=262144)
        self.publish_free({"Q4_K_M": 142, "IQ3_M": 112, "IQ1_S": 85.7}, moe=True, kv=96, trained=262144)
        for quant in (None, "Q8_0"):  # he named none, or one that nobody publishes: the file is not in it
            with self.subTest(quant):
                doc, longest = self.upgraded(quant=quant), self.slowly(96)
                self.assertIn("85,7 GB", self.ask(doc, "large", "Sì, anche se sarà lento")["says"])
                doc = self.go(self.answer(doc, 1))
                ask = self.ask(doc, "context", "Usa %s token di contesto" % italian(longest))
                self.assertEqual(ask["says"], "Il file che avevi scelto non può funzionare in questo PC con 262.144 token di contesto, nemmeno piano.")
                done = self.go(self.answer(doc, 1))
                self.assertEqual((done["state"], self.files_of(done), done["context"], done["questions"]), ("waits", ["IQ1_S"], longest, 2))
                self.assertIsNotNone(done["slug"])
                self.assertEqual([path for _, path in self.site.downloads], ["Test-Model-7B-heretic-IQ1_S.gguf"])
                self.site.downloads.clear()
                shutil.rmtree(self.models)

    def test_after_his_yes_to_a_slow_file_a_shorter_context_is_said_beside_the_smaller_file(self):
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 250}, downloads=500, moe=True, kv=96, trained=262144)
        self.publish_free({"Q4_K_M": 80, "IQ3_M": 40}, moe=True, kv=96, trained=262144)
        for number, quant in ((1, "Q4_K_M"), (2, "IQ3_M")):
            with self.subTest(quant):
                doc = self.upgraded(quant="Q4_K_M", context=262144)
                self.ask(doc, "context", "Usa un file più piccolo (IQ3_M, 40,0 GB)", "Usa Q4_K_M anche se sarà lento")
                doc = self.go(self.answer(doc, 2))
                ask = self.ask(doc, "context", "Usa %s token di contesto" % italian(self.slowly(96)), doc["ask"]["answers"][1])
                self.assertEqual(ask["says"], "Q4_K_M di questo modello non può funzionare in questo PC con 262.144 token di contesto, nemmeno piano.")
                self.assertRegex(ask["answers"][1], r"^Usa un file più piccolo \(IQ3_M, 40,0 GB\) con [\d.]+ token di contesto$")
                done = self.go(self.answer(doc, number))
                self.assertEqual((done["state"], self.files_of(done), done["questions"]), ("waits", [quant], 2))
                self.assertIn("%s token di contesto" % italian(done["context"]), ask["answers"][number - 1])
                self.assertIsNotNone(done["slug"])

    def test_a_slow_file_is_asked_about_with_its_context_once_that_is_known(self):
        """The find counts the whole RAM and lets them through: the header of the original is read before the first question."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 70}, downloads=500, moe=True, kv=96)
        self.publish_free({"Q4_K_M": 60, "IQ3_M": 40}, moe=True, kv=96)
        doc, longest = self.upgraded(quant="Q4_K_M"), self.slowly(96)
        ask = self.ask(doc, "context", doc["ask"]["answers"][0], "Usa Q4_K_M con %s token di contesto, anche se sarà lento" % italian(longest))
        self.assertRegex(ask["answers"][0], r"^Usa un file più piccolo \(IQ3_M, 40,0 GB\) con [\d.]+ token di contesto$")
        self.assertIn("Regge al massimo %s token di contesto." % italian(longest), ask["says"])
        done = self.go(self.answer(doc, 2))
        self.assertEqual((done["state"], self.files_of(done), done["context"], done["questions"]), ("waits", ["Q4_K_M"], longest, 1))
        self.publish_free({"Q4_K_M": 62, "Q4_K_S": 60, "IQ3_M": 50}, moe=True, kv=96)  # none of them stays in the memory: the smallest of 4 bits or more
        doc = self.upgraded()
        self.assertIn("60,0 GB", self.ask(doc, "large", "Sì, con %s token di contesto, anche se sarà lento" % italian(longest))["says"])
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done), done["context"], done["questions"]), ("waits", ["Q4_K_S"], longest, 1))

    def test_a_slow_file_is_no_reason_to_wait_when_the_one_that_he_asked_never_runs(self):
        """A dense model: what the card and the RAM do not hold does not run at all, and of a smaller file some layers are kept in the RAM."""
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 35})
        doc = self.go(self.answer(self.upgraded(quant="Q8_0"), 2))
        ask = self.ask(doc, "context", "Usa un file più piccolo (Q4_K_M, 35,0 GB), anche se sarà lento")
        self.assertEqual(ask["says"], "Q8_0 di questo modello non può funzionare in questo PC, nemmeno piano.")
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done), done["context"], done["questions"]), ("waits", ["Q4_K_M"], 1048576, 2))
        # the same when his cannot be downloaded, and the other is a mixture of experts of which the card does not hold the context
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 70}, downloads=500, moe=True, kv=96)
        self.publish_free({"Q8_0": 101.3, "Q4_K_M": 60}, moe=True, kv=96)
        shutil.rmtree(self.models)
        self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_M.gguf", size=5)  # a file of his with the same name
        doc = self.go(self.answer(self.upgraded(quant="Q4_K_M"), 1))  # his yes was for the context too
        ask = self.ask(doc, "context", "Usa Q8_0 (101,3 GB), anche se sarà lento")
        self.assertEqual((ask["says"], [rule["what"] for rule in doc["rules"]]), ("Q4_K_M di questo modello non si può scaricare.", ["large"]))
        done = self.go(self.answer(doc, 1))
        self.assertEqual((done["state"], self.files_of(done), done["context"], done["questions"]), ("waits", ["Q8_0"], self.slowly(96), 2))

    def test_a_slow_file_of_few_bits_goes_before_waiting_for_another(self):
        """The files of 4 bits or more go first, and here none of them runs at all."""
        self.publish_free({"Q4_K_M": 60, "IQ3_M": 35})
        doc = self.upgraded()
        self.assertIn("35,0 GB", self.ask(doc, "large", "Sì, anche se sarà lento")["says"])
        self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["IQ3_M"])

    def test_a_model_that_nothing_here_can_run_waits_for_a_smaller_file(self):
        self.publish_free({"Q4_K_M": (17, {"kv": 400})})
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": (30, {"kv": 400000})}, downloads=500)
        doc = self.upgraded()
        self.assertEqual(doc["state"], "waits")
        self.publish_free({"Q4_K_M": 17})  # one that fits is published: the next run looks at the site again
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500)
        shutil.rmtree(self.models)
        self.assertEqual(self.files_of(self.go(upgrade.Upgrade.open(doc["id"]))), ["Q4_K_M"])

    # ---- the disk

    def test_a_full_disk_offers_what_earlier_upgrades_brought_and_nobody_uses(self):
        used = self.brought("done", "Used", 26)
        self.register(used)
        self.brought("asks", "Open", 27)
        campaign.Campaign.create(paths.campaign_root(), self.brought("failed", "Tried", 0.5), "Q4_K_M", 8192)  # it is measured by hand, whatever became of the upgrade
        small, large, middle = self.brought("done", "Small", 3), self.brought("failed", "Large", 20), self.brought("done", "Middle", 12)
        mine = self.on_disk("his/Mine-GGUF", "Mine.gguf", size=40)
        self.space = 230 * GB  # 128.5 of them taken; the original and the smallest file ask for 46 beside the 64.4 that stay free
        ask = self.ask(self.upgraded(), "disk", "Cancella questo file (20,0 GB)", MADE_ROOM)
        self.assertIn("9,0 GB", ask["says"])
        self.assertEqual(upgrade.answered(ask, 1), {"state": "running", "asked": {}, "delete": [large]})
        self.space = 215 * GB
        ask = self.ask(self.upgraded(), "disk", "Cancella questi 2 file (32,0 GB)", MADE_ROOM)
        self.assertEqual(ask["names"], {"files": [large, middle], "builds": [], "bytes": os.path.getsize(large) + os.path.getsize(middle), "needed": sum(map(os.path.getsize, self.published("Q8_0", "Q4_K_S"))),
                                        "stats": {path: [os.path.getsize(path), os.stat(path).st_mtime_ns] for path in (large, middle)}})
        for path in (used, small, large, middle, mine):
            self.assertTrue(os.path.exists(path))  # a question deletes nothing
        self.assertEqual(self.site.downloads, [])

    def test_a_full_disk_with_nothing_to_offer_waits(self):
        self.space = 100 * GB
        self.brought("done", "Small", 3)
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.site.downloads), ("waits", []))
        self.assertRegex(doc["waits_for"], r"^Aspetto che si liberino \d+,\d GB sul disco\.$")
        self.space = 300 * GB
        self.assertEqual(self.go(upgrade.Upgrade.open(doc["id"]))["slug"], "test-model-7b-heretic-q4-k-m")

    def test_files_that_are_here_need_no_room(self):
        for repo, name in ((ORIGINAL, "Test-Model-7B-Q8_0.gguf"), (FREE, "Test-Model-7B-heretic-Q4_K_M.gguf"), (FREE, "Test-Model-7B-heretic-Q4_K_S.gguf")):
            self.on_disk(repo, name)
        self.space = 70 * GB  # 63 of them taken
        doc = self.upgraded()
        self.assertIn("Non c'è niente da scaricare", self.said_of(doc, "find"))
        self.assertEqual((self.files_of(doc), doc["brought"], self.site.downloads), (["Q4_K_M", "Q4_K_S"], [], []))

    def test_a_disk_that_fills_on_the_way_is_the_same_question(self):
        """Something else takes the room between the first count and the download of the original, of the drafter, or of a file; or before the files are chosen."""
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30, "dflash-Test-Model-7B-Q8_0.gguf": (1.9, {"drafter": True})}, downloads=500)
        for downloads, step in ((0, "reference"), (1, "drafter"), (2, "files"), (None, "files")):
            with self.subTest(downloads=downloads):
                self.space = 400 * GB
                old, made = self.brought("done", "Old", 100), self.made()

                last = len(self.site.downloads) + (3 if downloads is None else downloads)

                def fetch(argv):
                    if len(self.site.downloads) == last:
                        self.leave(65)  # half a GB more than what `fetch` leaves
                    return self.hands.real(argv)

                self.hands.plays["fetch"] = fetch
                if downloads is None:
                    self.go(made, until="drafter")
                    self.leave(65)
                doc = self.go(made)
                ask = self.ask(doc, "disk", "Cancella questo file (100,0 GB)", MADE_ROOM)
                self.assertEqual((ask["names"]["files"], doc["steps"][-1]["name"], len(doc["brought"])), ([old], step, 2 if downloads is None else downloads))
                self.hands.plays.pop("fetch", None)
                self.assertEqual(self.files_of(self.go(self.answer(doc, 1))), ["Q4_K_M", "Q4_K_S"])
                shutil.rmtree(self.models)

    def test_room_that_is_back_by_now_is_no_question(self):
        full = ["overgear: cannot fetch a/b Q8_0: Q8_0.gguf: 59.0 GiB free after the download, under the floor of 60 GiB (27.9 GiB to download)\n"]
        self.hands.plays["fetch"] = lambda argv: (1, full.pop()) if full else self.hands.real(argv)
        self.assertEqual(self.files_of(self.upgraded()), ["Q4_K_M", "Q4_K_S"])

    def test_what_this_upgrade_is_to_use_is_not_deleted_to_make_room_for_it(self):
        """An earlier upgrade of the same model brought the original, and half of a file."""
        here = [self.on_disk(ORIGINAL, "Test-Model-7B-Q8_0.gguf"), self.local(FREE, "Test-Model-7B-heretic-Q4_K_S.gguf")]
        os.makedirs(os.path.dirname(here[1]))
        write_model(here[1] + ".part", 5)
        self.brought("failed", "Old", 4, more=here)
        self.leave(78)  # beside the 64.4 that stay free there is no room for the smallest file, of 16
        self.ask(self.upgraded(), "disk", "Cancella questo file (4,0 GB)", MADE_ROOM)

    def test_what_is_in_use_is_never_offered(self):
        """The drafter that a registered model starts with, the file of a campaign that a later upgrade took up, what an open upgrade downloads or reads; and of what nobody uses, the part of a download that never ended."""
        drafter = self.local("old/Drafter-GGUF", "Drafter.gguf")
        os.makedirs(os.path.dirname(drafter))
        write_model(drafter, 7, drafter=True)
        self.register(write_model(drafter.replace("Drafter.gguf", "Uses.gguf"), 5))
        self.brought("done", "Drafter", 7)
        taken, tried = self.brought("failed", "Taken", 6, slug="taken"), self.brought("failed", "Tried", 4, slug="tried")
        for path, slug in ((taken, "taken"), (tried, "tried")):
            campaign.Campaign.create(paths.campaign_root(), path, "Q4_K_M", 8192, slug)
        self.go(self.made(None, campaign="taken"))
        for name, uses in (("Coming", lambda path: {"brought": [{"repo": "", "quant": "", "files": [self.part(path)], "bytes": 0}]}), ("Read", lambda path: {"reference": {"path": path, "original": True}})):
            path, made = self.brought("done", name, 9), self.made("Open")
            made.write({**made.read(), **uses(path)})
        cut = self.on_disk("old/Cut-GGUF", "Cut.gguf", size=3)
        os.rename(cut, cut + ".part")
        self.brought("failed", "Cut", 3)
        self.leave(105.5)  # 5 GB too little for the original, the smallest file and what stays free
        self.assertEqual(self.ask(self.upgraded(), "disk", "Cancella questi 2 file (7,0 GB)", MADE_ROOM)["names"]["files"], [tried, cut + ".part"])

    def test_what_he_has_moved_since_is_his(self):
        """A file or a folder that he put elsewhere, with a link in its place, and one of a models' directory that is no longer the one: deleting it frees nothing here, or takes what he put away."""
        file, folder, elsewhere = self.brought("done", "File", 8), self.brought("done", "Folder", 9), os.path.join(self.work, "elsewhere")
        os.makedirs(elsewhere)
        for path in (file, os.path.dirname(folder)):
            os.symlink(shutil.move(path, elsewhere), path)
        self.brought("done", "Left", 4, more=[write_model(os.path.join(elsewhere, "Other-Q4_K_M.gguf"), 7)])
        real = self.models + "-real"  # the directory itself may be a link: it was one when the files came
        os.rename(self.models, real)
        os.symlink(real, self.models)
        self.leave(107.4)  # 3 GB too little for the original, the smallest file and what stays free
        self.assertEqual(self.ask(self.upgraded(), "disk", "Cancella questo file (4,0 GB)", MADE_ROOM)["names"]["files"], [self.local("old/Left-GGUF", "Left.gguf")])

    # ---- what goes wrong

    def test_a_site_that_does_not_answer_has_not_said_that_there_is_nothing(self):
        with mock.patch.object(hf, "search", side_effect=hf.HfError("https://huggingface.co: no route to host")):
            doc = self.upgraded()
        self.assertEqual((doc["state"], doc["wait"]["what"], self.hands.names()), ("waits", "site", ["find", "find"]))

    def test_a_step_that_fails_twice_is_a_question(self):
        self.hands.plays["duel"] = lambda argv: (1, "overgear: the disk is on fire\n")
        with mock.patch.object(time, "sleep") as slept:
            doc = self.upgraded()
        self.assertEqual(self.hands.names().count("duel"), 2)
        slept.assert_called_once_with(upgrade.RETRY_S)
        ask = self.ask(doc, "failed", "Riprova")
        self.assertEqual(ask["names"], {"step": "duel"})
        self.assertIn("the disk is on fire", slurp(os.path.join(upgrade.upgrades_root(), "u1", "DIARIO.md")))  # for whoever repairs it
        self.hands.plays["duel"] = self.play_duel
        self.assertEqual(self.go(self.answer(doc, 1))["slug"], "test-model-7b-heretic-q4-k-m")

    def test_a_download_that_breaks_once_is_made_once_more(self):
        self.site.broken = ["https://huggingface.co: the connection was reset"]
        doc = self.upgraded()
        self.assertEqual((doc["state"], self.hands.names()[:3], self.hands.ran[2]), ("waits", ["find", "find", "fetch"], self.hands.ran[3]))

    def test_an_error_of_the_program_itself_is_a_failure_too(self):
        with mock.patch.object(choose, "candidates", side_effect=KeyError("size")):
            doc = self.upgraded(until=None)
        self.ask(doc, "failed", "Riprova")
        self.assertIn("KeyError", slurp(os.path.join(upgrade.upgrades_root(), "u1", "DIARIO.md")))

    def test_a_power_off_is_a_question_at_once(self):
        for twice in (False, True):
            with self.subTest(twice=twice):
                self.hands.ran.clear()

                def duel_(argv):
                    code, text = self.play_duel(argv)
                    directory = os.path.join(duel.duel_root(), argv[-1])
                    os.unlink(os.path.join(directory, "DUEL.json"))
                    self.job(directory, ["duel-run"], log=self.power_off(twice), state="failed", exit_code=1)
                    return code, text

                self.hands.plays["duel"], self.hands.codes = duel_, [1]
                doc = self.upgraded()
                self.ask(doc, "power", "Riprova una volta")
                self.assertEqual(self.hands.names().count("duel"), 1)  # not once more by itself: nothing takes the card
                seen = []
                self.hands.plays["duel-run"] = lambda argv: (seen.append(os.environ.get(powerlog.ENV_FLAG)), self.play_duel_run(argv))[1]
                with mock.patch.dict(os.environ):
                    doc = self.go(self.answer(doc, 1))
                self.assertEqual((seen, doc["asked"]["after_power_off"], doc["slug"][:13]), (["1"], False, "test-model-7b"))  # his word is for one start

    def test_an_answer_that_is_none_of_them_is_refused(self):
        ask = self.upgraded("Test Modello")["ask"]
        for number in (0, 3, -1, True, "1"):
            with self.assertRaises(upgrade.UpgradeError):
                upgrade.answered(ask, number)


class RecordTest(UpgradeBase):
    def test_the_record_has_the_shape_that_a_page_reads(self):
        doc = self.upgraded("Test Modello", brain=True)
        self.assertEqual((doc["id"], doc["state"], doc["waits_for"], doc["asked"]["words"], doc["asked"]["brain"]), ("u1", "asks", None, "Test Modello", True))
        self.assertEqual(upgrade.STATES, ("running", "asks", "paused", "waits", "stopped", "failed", "done"))
        moment = r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d$"
        for step in doc["steps"]:
            self.assertEqual(set(step), {"name", "state", "says", "at"})
            self.assertRegex(step["at"], moment)
        for notice in doc["notices"]:
            self.assertEqual(set(notice), {"at", "says"})
            self.assertRegex(notice["at"], moment)
        self.assertEqual(len(doc["notices"]), 1)  # he is told of a question once
        self.assertNotIn("command", doc["ask"])
        with open(os.path.join(upgrade.upgrades_root(), "u1", "UPGRADE.json"), encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), doc)

    def test_the_reference_explains_every_word_of_it(self):
        """The page and the commands of later plans are written from REFERENCE.md: a key, a state, a step or a question that is not there is one that nobody handles."""
        command, record = flat(document("reference/upgrade.md") + document("reference/upgrade-rules.md")), section("REFERENCE.md", "UPGRADE.json")
        explained = [each.split(":")[0] for each in items("reference/upgrade.md") + items("reference/upgrade-rules.md")]
        doc, asks = self.upgraded(), self.upgraded("Test Modello")
        del self.site.repos[ORIGINAL]
        ruled = self.upgraded()
        for part in (doc, doc["asked"], doc["find"], doc["reference"], doc["steps"][0], doc["files"][0], doc["brought"][0], asks["ask"], asks["notices"][0], ruled["rules"][0]):
            for key in part:
                self.assertRegex(record, "[`\"]%s[`\"]" % key)
        for word in upgrade.STATES:
            self.assertIn("`%s`" % word, record)
        for word in (*upgrade.STEPS, *upgrade.QUESTIONS):
            self.assertTrue(any("`%s`" % word in each for each in explained), "%s has no item" % word)
        self.assertIn(LAST, command)

    def test_each_question_has_an_id_of_its_own(self):
        doc = self.upgraded("Test Modello")
        doc = self.go(self.changed(doc, words="Test Modella"))
        self.assertEqual(doc["ask"]["id"], "u1-q2")

    def changed(self, doc: dict, **asked) -> upgrade.Upgrade:
        made = upgrade.Upgrade.open(doc["id"])
        made.write({**doc, "state": "running", "ask": None, "asked": {**doc["asked"], **asked}})
        return made

    def test_a_question_and_an_end_are_left_as_they_are(self):
        for state in ("asks", "paused", "stopped", "failed", "done"):
            made = self.made()
            made.write({**made.read(), "state": state})
            before = made.read()
            upgrade.Runner(made.dir, self.launcher_config, self.hands, note=self.said.append).run()
            self.assertEqual((made.read(), self.hands.ran), (before, []))

    def test_two_runners_never_work_on_one_upgrade(self):
        made = self.made()

        def find_(argv):
            with self.assertRaisesRegex(upgrade.UpgradeError, "u1 is run by another process"):
                upgrade.Runner(made.dir, self.launcher_config, self.hands, note=self.said.append).run()
            raise Killed

        self.hands.plays["find"] = find_
        with self.assertRaises(Killed):
            self.go(made)

    def test_a_second_upgrade_waits_for_its_turn(self):
        """He typed two names, or one name twice: two downloads of one file would write in one place, and one would slow what the other measures."""
        made, turn, seen = self.made(), os.path.join(upgrade.upgrades_root(), "RUN.lock"), []
        self.hands.plays["fetch"] = lambda argv: (seen.append(made.read()), self.hands.real(argv))[1]
        with mock.patch.object(gate, "gpu_lock", side_effect=AssertionError("whoever looks on would wait for hours")):
            self.go(made, until="find")  # its limits are said at once all the same
        ran = len(self.hands.ran)
        with open(turn, "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)  # another one is being made
            job = threading.Thread(target=self.go, args=(made,), daemon=True)
            job.start()
            waits = fast.until(lambda: (doc := made.read())["state"] == "waits" and doc)
            self.readable(waits)
            self.assertIn("l'altro modello", waits["waits_for"])
            self.assertEqual(len(self.hands.ran), ran)
        job.join(fast.HANG_S)
        doc = made.read()
        self.assertEqual((seen[0]["state"], seen[0]["waits_for"], doc["slug"]), ("running", None, "test-model-7b-heretic-q4-k-m"))
        self.assertEqual([notice["says"] for notice in doc["notices"]], ["«Test Model 7B»: " + each["waits_for"] for each in (waits, doc)])
        with open(turn, "a", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)  # and the next one has its turn

    def test_a_command_left_running_by_a_killed_runner_is_stopped_first(self):
        """Two downloads of one file would write in one place. A job is no command: it goes on, and its step waits for it."""
        made = self.made()
        asleep = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%d)" % fast.LIVES_S], start_new_session=True)
        self.addCleanup(lambda: (asleep.kill(), asleep.wait()))
        started = gate.start_ticks(asleep.pid)
        for start_ticks, job, lives in ((started + 1, None, True), (started, "j1.json", True), (started, None, False)):  # a process that has the number of one that is gone is not ours
            made.write({**made.read(), "child": {"argv": ["fetch"], "pgid": asleep.pid, "start_ticks": start_ticks, "job": job}})
            self.assertIsNone(self.go(made, until="limits")["child"])
            self.assertEqual(asleep.poll() is None, lives)

    def test_the_child_that_runs_is_in_the_record(self):
        made, seen = self.made(), []
        self.hands.plays["find"] = lambda argv: (seen.append(made.read()["child"]), self.hands.real(argv))[1]
        self.hands.wait = lambda dossier, job_id: (seen.append(made.read()["child"]), 0)[1]
        self.assertIsNone(self.go(made)["child"])
        self.assertEqual((seen[0]["argv"][0], seen[0]["pgid"], seen[0]["start_ticks"], seen[0]["job"]), ("find", os.getpid(), gate.start_ticks(os.getpid()), None))
        self.assertEqual((seen[-1]["pgid"], seen[-1]["job"]), (1, os.path.join(duel.duel_root(), "u1-test-model-7b", "jobs", "j1.json")))

    def test_a_campaign_is_named_in_the_record_before_it_is_made(self):
        """One that is there and that the record does not name would be taken for his, and a second one made beside it."""
        made, named, command = self.made(), [], self.hands.command

        def watched(argv, started):
            named.append(made.read()["slug"])
            return command(argv, started)

        with mock.patch.object(self.hands, "command", watched):
            self.go(made)
        self.assertEqual(named[-2:], [None, "test-model-7b-heretic-q4-k-m"])

    def test_what_he_types_stays_one_word_of_an_argument_list(self):
        for words in ("; rm -rf ~", "--discard", "$(reboot) Test"):
            with self.subTest(words):
                self.hands.ran.clear()
                self.upgraded(words, until="find")
                for argv in self.hands.ran:
                    self.assertEqual(argv[argv.index("--") + 2], choose.model_of(words))
                    self.assertEqual(cli.build_parser().parse_args(argv).query, choose.model_of(words))


class CommandTest(UpgradeBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(upgrade, "Hands", side_effect=lambda *args: self.hands)
        patch.start()
        self.addCleanup(patch.stop)

    def submitted(self):
        """The jobs that the command starts, as their argument lists: none runs."""
        started = []

        def submit(dossier, argv):
            started.append(argv)
            self.job(dossier.dir, argv, state="running")
            return "j%d" % len(started)

        patch = mock.patch.object(jobs, "submit", side_effect=submit)
        patch.start()
        self.addCleanup(patch.stop)
        return started

    def test_the_command_searches_says_the_limits_and_leaves_the_rest_to_a_job(self):
        started = self.submitted()
        code, out, err = self.run_command("upgrade", "--quant", "Q4_K_M", "--context", "524288", "--brain", "--", "Test Model 7B")
        self.assertEqual((code, err, started, self.site.downloads), (0, "", [["upgrade-run", "u1"]], []))
        self.assertEqual({key: value for key, value in upgrade.Upgrade.open("u1").read()["asked"].items() if value}, {"words": "Test Model 7B", "quant": "Q4_K_M", "context": 524288, "brain": True, "abliterated": True})
        self.assertIn("Scarico al massimo", out)
        self.assertTrue(out.endswith("next: scripts/overgear upgrade-wait u1 j1\n"))

    def test_a_question_makes_no_job(self):
        started = self.submitted()
        code, out, err = self.run_command("upgrade", "Test Modello")
        self.assertEqual((code, err, started), (0, "", []))
        self.assertIn("1. %s\n2. %s\n" % (AWAIT, LAST), out)
        self.assertNotIn("next:", out)

    def test_a_search_that_fails_is_made_again_by_the_job(self):
        started = self.submitted()
        with mock.patch.object(hf, "search", side_effect=hf.HfError("https://huggingface.co: no route to host")), mock.patch.object(time, "sleep") as slept:
            code, out, _ = self.run_command("upgrade", "Test Model 7B")
        self.assertEqual((code, started, upgrade.Upgrade.open("u1").read()["state"]), (0, [["upgrade-run", "u1"]], "running"))
        self.assertIn("ci riprovo", out)
        self.assertNotIn("no route to host", out)
        self.assertIn("no route to host", self.journal("u1"))  # for whoever repairs it
        slept.assert_not_called()

    def test_the_job_goes_on_with_its_upgrade(self):
        job = self.job(self.made().dir, ["upgrade-run", "u1"], state="running")
        with mock.patch.dict(os.environ, {campaign.ENV_JOB: job}):
            code, out, err = self.run_command("upgrade-run", "u1")
        self.assertEqual(json.loads(slurp(job))["status"], upgrade.Upgrade.open("u1").read()["steps"][-1]["says"])
        self.assertEqual((code, err, upgrade.Upgrade.open("u1").read()["slug"]), (0, "", "test-model-7b-heretic-q4-k-m"))
        self.assertTrue(out.endswith("next: scripts/overgear upgrade-run u1\n"))
        self.assertEqual(self.run_command("upgrade-run", "u7")[0], 1)

    def test_one_that_waits_says_how_it_goes_on(self):
        started, self.status = self.submitted(), None
        code, out, _ = self.run_command("upgrade", "Test Model 7B")
        self.assertEqual((code, started), (0, []))
        self.assertTrue(out.endswith("\nPer rispondere: scripts/overgear upgrade --answer u1 u1-q1 <numero>\n"), out)  # which can be to try now
        made = upgrade.Upgrade.open("u1")
        made.write({**made.read(), "waits_for": "Aspetto di finire con l'altro modello che sto aggiungendo.", "wait": None, "ask": None})  # it was waiting for its turn, and its job is gone
        self.assertTrue(self.run_command("upgrade", "--show", "u1")[1].endswith("next: scripts/overgear upgrade-run u1\n"))

    def test_a_campaign_that_is_taken_up_goes_on_as_a_job(self):
        """Its phases take hours: the command gives the prompt back."""
        started = self.submitted()
        campaign.Campaign.create(paths.campaign_root(), self.model, "Q8_0", 8192, "mine")
        self.assertTrue(self.run_command("upgrade", "--campaign", "mine")[1].endswith("next: scripts/overgear upgrade-wait u1 j1\n"))
        self.assertEqual(started, [["upgrade-run", "u1"]])

    def test_what_cannot_be_an_upgrade_makes_none(self):
        started = self.submitted()
        mine, says_none = write_model(os.path.join(self.work, "Mine-Q4_K_M.gguf"), 17), write_model(os.path.join(self.work, "Mine.gguf"), 17)
        projector, half = fixtures.write_gguf(os.path.join(self.work, "mmproj-Mine-Q8_0.gguf"), {"general.architecture": "clip"}, []), write_model(os.path.join(self.work, "Mine-Q4_K_M-00001-of-00002.gguf"), 9)
        for argv, why in ((("upgrade",), "Manca il nome"), (("upgrade", " "), "Manca il nome"), (("upgrade", "Test", "--campaign", "x"), "non tutti e due"), (("upgrade", "--campaign", "x", "--quant", "Q4_K_M"), "togli --quant"),
                          (("upgrade", "/no/such-Q4_K_M.gguf"), "nessun file"), (("upgrade", projector), "non è un modello"), (("upgrade", half), "ne manca un pezzo"), (("upgrade", says_none), "Mine.gguf non dice"),
                          (("upgrade", mine, "--quant", "Q8_0"), "è in Q4_K_M, non in Q8_0"), (("upgrade", "Test", "--quant", "best"), "«best»"), (("upgrade", "--campaign", "nobody"), "nobody")):
            with self.subTest(argv):
                code, out, err = self.run_command(*argv)
                self.assertEqual((code, out), (1, ""))
                self.assertIn(why, err)
                self.assertTrue(err.startswith("overgear: ") and err.count("\n") == 1)
                if argv[-1] != "nobody":  # what no campaign has is an error of whoever drives it
                    self.assertNotRegex(re.sub(r"\S+\.gguf", "", err), PROGRAMMERS)
        self.assertEqual(self.run_command("upgrade", "Test", "--context", "0")[0], 2)
        self.assertEqual((started, os.path.isdir(upgrade.upgrades_root())), ([], False))

    def test_the_executor_may_not_start_one(self):
        self.made()
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for argv in (("upgrade", "Test Model 7B"), ("upgrade-run", "u1")):
                code, _, err = self.run_command(*argv)
                self.assertEqual((code, self.hands.ran), (1, []))
                self.assertIn(campaign.ENV_EXECUTOR, err)

    def test_the_wait_is_the_wait_of_its_job(self):
        made = self.made()
        self.job(made.dir, ["upgrade-run", "u1"], log="Cerco il modello\n", state="failed", exit_code=1)
        code, out, _ = self.run_command("upgrade-wait", "u1", "j1")
        self.assertEqual((code, out), (1, "Cerco il modello\njob j1 failed: exit code 1\n"))


class HandsTest(UpgradeBase):
    """The hands that act on the machine, with a stand-in for `scripts/overgear` that says how it was started."""

    def setUp(self):
        super().setUp()
        self.write("scripts/overgear", "#!/bin/sh\n[ \"$1\" = sleep ] && { echo asleep; sleep %d; }\nenv\necho \"group $(ps -o pgid= -p $$ | tr -d ' ') of $$\"\necho \"args: $*\" >&2\nexit 7\n" % fast.LIVES_S)
        os.chmod(os.path.join(self.repo, "scripts", "overgear"), 0o755)
        self.real = upgrade.Hands(self.said.append)

    def test_a_child_has_a_group_of_its_own_and_its_words_come_back(self):
        started = []
        code, text = self.real.command(["find", "--", "a", "b c"], started.append)
        self.assertEqual(code, 7)
        self.assertIn("group %d of %d\n" % (started[0], started[0]), text)
        self.assertNotEqual(started[0], os.getpgid(0))
        self.assertIn("args: find -- a b c\n", text)
        self.assertIn("args: find -- a b c", self.said)  # and whoever gave the hands has them as they come

    def test_what_the_commands_print_is_for_the_journal(self):
        """It is English, and among it are `next:` lines that are not the upgrade's: the one of `find` would download one of the two models while he is asked which of them he wants."""
        for size in ("4B", "30B"):
            self.publish_free({"Q4_K_M": 17}, repo="free/Test-Model-%s-heretic-GGUF" % size, tags=["base_model:quantized:maker/Test-Model-%s" % size])
        self.made("Test Model")
        for upgrade_id, argv in (("u1", ("upgrade-run", "u1")), ("u2", ("upgrade", "Test Model"))):  # in the log of its job, and at the terminal
            with self.subTest(argv):
                _, printed = self.hands.real(["find", "--", upgrade_id + "-test-model", "Test Model"])  # the real one: its find is on the disk, and its words go to the stand-in
                self.assertIn("\nnext: scripts/overgear fetch %s-test-model " % upgrade_id, printed)
                self.write("scripts/overgear", "#!/bin/sh\ncat <<'END'\n%sEND\n" % printed)
                code, out, err = self.run_command(*argv)
                self.assertEqual((code, err, upgrade.Upgrade.open(upgrade_id).read()["ask"]["what"]), (0, "", "name"))
                self.assertNotIn("next:", out)
                said, file, _ = out.partition("file: ")  # what follows is for whoever drives it
                self.assertEqual(file, "file: ")
                self.assertIn("Quale di questi è «Test Model»?\n1. Test-Model-", said)
                for line in said.splitlines():
                    self.plain(line, "Test Model")
                for line in printed.splitlines():
                    self.assertIn(line + "\n", self.journal(upgrade_id))

    def test_the_runner_drops_the_sessions_variables(self):
        """A session of the brain that starts an upgrade would be refused by its phases (`handoff.refuse_own_driver`), and a child must not write in the file of the runner's own job."""
        made = self.made()
        with mock.patch.dict(os.environ, {"ANTHROPIC_MODEL": "m", "ANTHROPIC_BASE_URL": "http://127.0.0.1", campaign.ENV_JOB: "/none/j1.json", "KEPT": "yes"}):
            _, text = self.real.command(["find"])
            self.assertNotIn("ANTHROPIC_", text)
            self.assertNotIn(campaign.ENV_JOB, text)
            self.assertIn("KEPT=yes\n", text)
            self.go(made, until="limits")
            self.assertEqual([name for name in os.environ if name.startswith("ANTHROPIC_")], [])

    def test_a_runner_that_is_stopped_ends_its_child(self):
        started = []

        def stop(pgid):
            started.append(pgid)
            threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM)).start()

        with self.assertRaises(SystemExit), jobs.sigterm_unwinds():
            self.real.command(["sleep"], stop)
        self.assertTrue(fast.until(lambda: not gate.group_alive(started[0])))

    def test_a_job_is_waited_for_until_it_ends(self):
        made = self.made()
        path = self.job(made.dir, ["duel-run"], state="running", pid=os.getpid(), pid_start=gate.start_ticks(os.getpid()), exit_code=None)
        looks = []

        def look(seconds):
            looks.append(seconds)
            if len(looks) == 3:
                fsio.write_json(path, {**json.loads(slurp(path)), "state": "failed", "exit_code": 4})

        with mock.patch.object(time, "sleep", side_effect=look):
            self.assertEqual(self.real.wait(made, "j1"), 4)
        self.assertEqual(looks, [upgrade.POLL_S] * 3)
        fsio.write_json(path, {**json.loads(slurp(path)), "exit_code": None})  # one that was killed wrote no code
        self.assertEqual(self.real.wait(made, "j1"), jobs.LOST_CODE)

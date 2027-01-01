"""Tests of `overgear mend`: which script each lost part of an engine gets, under which locks it runs, and what the user reads of it.

The engines are made up: small files that the launcher's own look (`firemine.system.Health`) finds whole or broken. The loader (`ldd`) and the Python of an engine are scripts that say what the test
wrote in a file. The build scripts are one program under each of their names: it writes down how it was called and puts back what the real one makes (`MAKES`), or it does what the test says
(`MendBase.scripts_do`). No engine, checkout, environment or network of this machine is touched: `HOME`, the XDG folders, the configuration and the repository of the scripts are in a temporary folder.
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
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timedelta
from unittest import mock

from firemine import classify, limits
from firemine import cli as firemine_cli
from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import batch, campaign, cli, fsio, gate, jobs, launcher, mend, paths, powerlog, series
from tests.launcher import fixtures, test_media

from . import fast
from .test_jobs import JOB_ENV
from .test_launcher import FakeLauncher
from .test_series import read_json

STRATA = ("strata", "strata-inkling", "strata-q4", "strata-nemochonk")
LLAMA = ("llama-vulkan", "llama-hip", "llama-next-vulkan", "llama-next-hip", "llama-fm-vulkan", "llama-fm-hip")
VENVS = {"strata": "venv-strata", "strata-inkling": "venv-strata", "strata-q4": "venv-strata-q4", "strata-nemochonk": "venv-strata-q4", "comfyui": "data/firemine/venv-comfyui"}
COMFYUI = "cache/firemine/comfyui"
# The program of each engine, under the folder of the test. Those of the last two are where their scripts make them, in the engine's one folder.
FILES = {**{engine: "engines/" + engine for engine in (*STRATA, *LLAMA)}, "comfyui": COMFYUI + "/main.py", "sdcpp": "repository/build-sdcpp/hip/bin/sd-server"}
PACKAGES = ["jinja2", "regex"]
# What is run for each lost part of each engine.
ROWS = [("strata-nemochonk", "python", "build-strata-q4.sh --python"), ("strata-nemochonk", "packages", "build-strata-q4.sh --python"),
        ("strata-nemochonk", "libraries", "build-strata-nemochonk.sh --again"), ("strata-nemochonk", "build", "build-strata-nemochonk.sh --again"),
        ("strata-q4", "python", "build-strata-q4.sh --python"), ("strata-q4", "packages", "build-strata-q4.sh --python"),
        ("strata-q4", "libraries", "build-strata-q4.sh --again"), ("strata-q4", "build", "build-strata-q4.sh --again"),
        ("strata", "python", "build-strata.sh --python"), ("strata", "packages", "build-strata.sh --python"),
        ("strata", "libraries", "build-strata.sh --again"), ("strata", "build", "build-strata.sh --again"),
        ("strata-inkling", "python", "build-strata.sh --python"), ("strata-inkling", "packages", "build-strata.sh --python"),
        ("strata-inkling", "libraries", "build-strata.sh --again"), ("strata-inkling", "build", "build-strata.sh --again"),
        ("llama-vulkan", "libraries", "build-llama.sh --backend vulkan --again"), ("llama-vulkan", "build", "build-llama.sh --backend vulkan --again"),
        ("llama-hip", "libraries", "build-llama.sh --backend hip --again"), ("llama-hip", "build", "build-llama.sh --backend hip --again"),
        ("llama-next-vulkan", "libraries", "build-llama-next.sh --backend vulkan --again"), ("llama-next-vulkan", "build", "build-llama-next.sh --backend vulkan --again"),
        ("llama-next-hip", "libraries", "build-llama-next.sh --backend hip --again"), ("llama-next-hip", "build", "build-llama-next.sh --backend hip --again"),
        ("llama-fm-vulkan", "libraries", "build-llama-fm.sh --backend vulkan --again"), ("llama-fm-vulkan", "build", "build-llama-fm.sh --backend vulkan --again"),
        ("llama-fm-hip", "libraries", "build-llama-fm.sh --backend hip --again"), ("llama-fm-hip", "build", "build-llama-fm.sh --backend hip --again"),
        ("comfyui", "python", "build-comfyui.sh"), ("comfyui", "packages", "build-comfyui.sh"), ("comfyui", "build", "build-comfyui.sh"),
        ("sdcpp", "libraries", "build-sdcpp.sh"), ("sdcpp", "build", "build-sdcpp.sh")]
# What each of those calls makes, under the folder of the test.
MAKES = {"build-strata-q4.sh --python": ["venv-strata-q4/bin/python"], "build-strata.sh --python": ["venv-strata/bin/python"], "build-strata-q4.sh --again": ["engines/strata-q4"],
         "build-strata.sh --again": ["engines/strata", "engines/strata-inkling"], "build-strata-nemochonk.sh --again": ["engines/strata-nemochonk"],
         "build-comfyui.sh": [VENVS["comfyui"] + "/bin/python", FILES["comfyui"]], "build-sdcpp.sh": [FILES["sdcpp"]],
         **{"build-llama%s.sh --backend %s --again" % (build, backend): ["engines/llama%s-%s" % (build, backend)] for build in ("", "-next", "-fm") for backend in ("vulkan", "hip")}}
BUILD_SCRIPT = r"""#!/bin/bash
work="$(dirname "$(dirname "$(dirname "$0")")")"
call="$(basename "$0")${*:+ $*}"
echo "$call" >> "$work/calls"
[[ "$PWD" == "$work/repository" && -z "$(cat)" && "$XDG_DATA_HOME" == "$work/data" ]] || echo "$call was called from $PWD, was given an input or lacks our environment" >> "$work/calls"
whole() {
    while read -r file; do
        mkdir -p "$(dirname "$work/$file")"
        cp "$work/whole/$file" "$work/$file.new"
        mv "$work/$file.new" "$work/$file"
    done < "$work/makes/$call"
}
if [[ -f "$work/does" ]]; then source "$work/does"; else whole; fi
"""
WAITS_FOR_GO = 'touch "$work/began"; until [[ -e "$work/go" ]]; do sleep 0.05; done; whole'
SOON, MENDING, MENDED = "Tra poco sistemo il motore %s.", "Sto sistemando il motore %s: ci vogliono alcuni minuti, e intanto il resto funziona. Il modello torna da solo quando è pronto.", "Il motore %s è di nuovo a posto."
BUSY = "Il motore %s aspetta: overgear sta misurando, e lo sistema appena ha finito."
IN_USE = "Il motore %s aspetta: il modello acceso ne usa una parte, e lo sistemo appena lo fermi."
AT_WORK = "Il motore %s aspetta: la scheda video sta lavorando, e lo sistemo appena ha finito."
STOPPED, NOTHING = "La riparazione è ferma: premi Continua.", "Nessun motore da sistemare."
FAILED, SNAPSHOTS = "Non sono riuscito a sistemare il motore %s: %s.", "Il sistema di prima è nel menu di avvio, sotto «Snapshots»."
WENT_OFF = "il PC si è spento mentre lavorava: premi Sistema adesso per riprovare"


def write(path: str, text: str | bytes, mode: int = 0o644) -> str:
    """The file `path`, a new one each time: the launcher looks at an engine again when a file of it is another than it was."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".new", "wb") as stream:
        stream.write(text.encode() if isinstance(text, str) else text)
    os.chmod(path + ".new", mode)
    os.replace(path + ".new", path)
    return path


class MendBase(unittest.TestCase):
    def setUp(self):
        self.work = os.path.realpath(tempfile.mkdtemp(prefix="mend-"))
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        ours = {key: value for key, value in os.environ.items() if not key.startswith(("FIREMINE_", "OVERGEAR_", "XDG_")) and key != "ANTHROPIC_MODEL" or key == "FIREMINE_NOTICES"}
        ours.update({"HOME": self.path("home"), "FIREMINE_CONFIG": self.path("config.json"), "FIREMINE_ROOT": fixtures.fake_sysfs(self.path("machine")), "PYTHONPATH": JOB_ENV,
                     "PATH": self.path("bin") + os.pathsep + os.environ["PATH"], "XDG_RUNTIME_DIR": self.path("run")},  # with no user manager there, a job has no scope of the machine's systemd
                    **{"XDG_%s_HOME" % kind.upper(): self.path(kind) for kind in ("cache", "data", "state", "config")})
        self.start(mock.patch.dict(os.environ, ours, clear=True))
        self.start(mock.patch.multiple(mend, **fast.MEND))
        self.make_engines()
        self.config = firemine_config.load()
        self.lab = os.path.join(paths.lab_root(), "mend")
        self.record = os.path.join(self.lab, "MEND.json")
        self.notes: list = []
        self.ended = False
        self.addCleanup(signal.signal, signal.SIGTERM, signal.signal(signal.SIGTERM, self.not_expected))
        # a shell that starts the tests in the background has them ignore Ctrl-C, and the repair of a test that presses it would never end
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))

    @staticmethod
    def not_expected(signum, frame):
        raise AssertionError("SIGTERM came while no repair was there to stop")  # and not the end of the whole run

    def start(self, patch):
        self.addCleanup(patch.stop)
        return patch.start()

    def path(self, *names: str) -> str:
        return os.path.join(self.work, *names)

    # ------------------------------------------------------------ the engines

    def make_engines(self):
        """Every engine of the launcher, whole."""
        write(self.path("bin", "ldd"), "#!/bin/sh\nexec sed -n 's/^lost \\(.*\\)$/\\t\\1 => not found/p' \"$1\"\n", 0o755)
        for engine in (*STRATA, *LLAMA, "sdcpp"):
            for folder in ("", "whole"):
                write(self.path(folder, FILES[engine]), b"\x7fELF\n", 0o755)
        for venv in sorted(set(VENVS.values())):
            for folder in ("", "whole"):
                self.write_python(self.path(folder, venv), PACKAGES, [])
        for path in ("checkout/terminal/serve/server.py", FILES["comfyui"], "whole/" + FILES["comfyui"], COMFYUI + "/custom_nodes/ComfyUI-GGUF/nodes.py"):
            write(self.path(path), "")
        for path in ("checkout/terminal/requirements.txt", COMFYUI + "/requirements.txt"):
            write(self.path(path), "".join(name + "\n" for name in PACKAGES))
        for call, files in MAKES.items():
            write(self.path("makes", call), "".join(name + "\n" for name in files))
            write(self.path("repository", "scripts", call.split()[0]), BUILD_SCRIPT, 0o755)
        strata = {engine.replace("-", "_"): {"exe": self.path("engines", engine), "python": self.path(VENVS[engine], "bin", "python"), "root": self.path("checkout")} for engine in STRATA}
        write(self.path("config.json"), json.dumps({
            "repo_root": self.path("repository"), "data_dir": self.path("data", "firemine"), "state_dir": self.path("state", "firemine"), "models_dir": self.path("models"), "port": 1, **strata,
            "llama": {engine: {"server_bin": self.path("engines", engine)} for engine in LLAMA}, "sdcpp": {"server_bin": self.path(FILES["sdcpp"])},
            "comfyui": {"python": self.path(VENVS["comfyui"], "bin", "python"), "root": self.path(COMFYUI)}}))

    @staticmethod
    def write_python(venv: str, found: list, missing: list) -> None:
        write(os.path.join(venv, "bin", "python"), "#!/bin/sh\necho '%s'\n" % json.dumps([found, missing]), 0o755)

    def lose(self, engine: str, part: str) -> None:
        """An update of the system takes a part from under `engine`, or somebody its whole build."""
        program = self.path(FILES[engine])
        if part == "build":
            os.unlink(program)
        elif part == "libraries":
            write(program, b"\x7fELF\nlost libvulkan.so.1\n", 0o755)
        elif part == "python":
            os.unlink(self.path(VENVS[engine], "bin", "python"))
        else:  # a package that was there at the last good start
            self.app().health.remember(engine)
            self.write_python(self.path(VENVS[engine]), PACKAGES[:1], PACKAGES[1:])

    def app(self):
        return firemine_cli.local_app(self.config)

    def model(self, name: str, engine: str | None = None) -> str:
        """Register a model of a few kilobytes, with an adopted start on `engine`."""
        return self.register(fixtures.small_gguf(self.folder("models"), name + ".gguf", **{"general.name": name}), engine)

    def register(self, path: str, engine: str | None = None) -> str:
        registry = Registry(self.config["data_dir"])
        model_id = registry.add(classify.classify(path))["id"]
        if engine:
            registry.set_start(model_id, {"engine": engine, "options": {}})
        return model_id

    def folder(self, *names: str) -> str:
        os.makedirs(self.path(*names), exist_ok=True)
        return self.path(*names)

    # ------------------------------------------------------------ a repair

    def calls(self) -> list:
        """How the build scripts were called since the last look."""
        try:
            with open(self.path("calls"), encoding="utf-8") as stream:
                lines = stream.read().splitlines()
        except FileNotFoundError:
            return []
        os.unlink(self.path("calls"))
        return lines

    def scripts_do(self, text: str) -> None:
        """What every build script does from now on, in place of what the real one does (`whole` is that)."""
        write(self.path("does"), text + "\n")

    def mend(self, engine: str | None = None) -> int:
        self.notes.clear()
        return mend.mend(engine, self.notes.append)

    def command(self, *words: str) -> tuple:
        """(exit code, output, error output) of an overgear command in this process."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(words))
        return code, out.getvalue(), err.getvalue()

    def child(self, *words: str) -> subprocess.Popen:
        """An overgear command as a process of its own, in a group of its own, with something on its input: as a terminal or an upgrade starts it."""
        with open(write(self.path("typed"), "y\n"), encoding="utf-8") as typed:
            child = subprocess.Popen([sys.executable, "-m", "overgear", *words], env={**os.environ, "PYTHONPATH": os.pathsep.join([jobs.REPO_ROOT, JOB_ENV])}, stdin=typed,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
        self.addCleanup(child.stdout.close)
        self.addCleanup(child.wait)
        self.addCleanup(child.kill)
        return child

    def states(self) -> list:
        """The list that gets (the engine, its state, what the user reads) at each change of the record from now on."""
        seen, write_json = [], fsio.write_json

        def spy(path, data):
            write_json(path, data)
            if path == self.record:
                seen.append((data["engine"], data["state"], data["says"]))

        self.start(mock.patch.object(fsio, "write_json", spy))
        return seen

    def meanwhile(self, *steps) -> threading.Thread:
        """Do the steps, one after the other, while this test's thread mends. When one goes wrong the repair is stopped, for it may wait for a step after it, and the error is raised at the end of
        the test. When the test goes wrong the waits of the steps end (`until`): those after them would stop the test that comes next."""
        wrong = []

        def run():
            try:
                for step in steps:
                    step()
            except BaseException as error:
                wrong.append(error)
                if not self.ended:
                    os.kill(os.getpid(), signal.SIGTERM)

        def end():
            self.ended = True
            thread.join()
            if wrong:
                raise wrong[0]

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.addCleanup(end)
        return thread

    def until(self, condition):
        """`fast.until`, which ends with the test."""
        def met():
            if self.ended:
                raise AssertionError("the test ended before what its other thread waited for")
            return condition()

        return fast.until(met)

    def wait_for(self, **values):
        """Until the record has these values."""
        def reads():
            with contextlib.suppress(FileNotFoundError):
                record = read_json(self.record)
                return all(record[key] == value for key, value in values.items())

        if not self.until(reads):
            raise AssertionError("the record never had %s: %s" % (values, read_json(self.record)))

    def assertRecord(self, **values):
        record = read_json(self.record)
        self.assertEqual({key: record[key] for key in values}, values)
        return record

    # ------------------------------------------------------------ the launcher

    def launcher(self, engine: str | None = None, state: str = "ready", **status) -> dict:
        """A launcher that answers at the address of the configuration: this engine is up there, or none. What it says can be changed in what is given back."""
        now = {"engine": {"state": state if engine else "stopped", "engine": engine}, **status}
        fake = FakeLauncher(lambda path, n: (200, now if path == "/api/status" else {"job": None}))
        self.addCleanup(fake.close)
        config = read_json(self.path("config.json"))
        write(self.path("config.json"), json.dumps({**config, "port": int(fake.url.rpartition(":")[2])}))
        return now

    # ------------------------------------------------------------ the power-offs

    def power_offs(self, engine: str, *hours_ago: float) -> str:
        """The records of the times that the PC went off with the repair of `engine` under way, each in a boot of its own. Returns the folder of the records, which the guard reads from now on."""
        self.start(mock.patch.object(powerlog, "ACTIVE", True))
        self.start(mock.patch.object(powerlog, "examine", lambda *args, **options: []))  # the old boots of this machine are not looked at
        folder = powerlog.power_dir()
        write(os.path.join(folder, powerlog.OFF_FILE), "".join(json.dumps({
            "id": "0000000%d-1" % number, "at": (datetime.now().astimezone() - timedelta(hours=hours)).isoformat(timespec="seconds"), "boot_id": "boot %d" % number, "verdict": powerlog.POWER_OFF,
            "step": "mend " + engine, "ended": "no shutdown", "load_log": []}) + "\n" for number, hours in enumerate(hours_ago)))
        return folder


class MendTest(MendBase):
    # ------------------------------------------------------------ what is run

    def test_each_part_of_each_engine_runs_its_script(self):
        self.assertEqual({engine for engine, _, _ in ROWS}, set(self.app().adapters), "an engine of the launcher that no script makes again")
        for engine, part, call in ROWS:
            with self.subTest(engine=engine, part=part):
                self.lose(engine, part)
                self.assertEqual((self.mend(engine), self.calls()), (0, [call]))
                self.assertRecord(engine=engine, part=part, state="done", why=None)
                self.assertEqual((self.app().engine_problems(), [name for name, built in self.app().builds().items() if not built]), ({}, []))

    def test_without_a_name_every_broken_engine_of_an_installed_model_is_mended(self):
        self.model("Nano", "strata-nemochonk")
        self.model("Bruno", "llama-vulkan")
        self.model("Clara", "llama-vulkan")
        self.model("Dora", "strata")
        self.register(test_media.qwen_image_set(self.folder("models", "pictures")))
        self.assertEqual(mend.broken(self.config), [])
        self.lose("strata-nemochonk", "packages")
        self.lose("llama-vulkan", "libraries")
        self.lose("strata", "build")
        self.lose("comfyui", "python")
        self.assertEqual(mend.broken(self.config), [
            {"engine": "strata-nemochonk", "whose": "di Nano", "part": "packages", "names": ["regex"], "text": "Il motore di Nano non parte: al suo ambiente Python manca il pacchetto regex."},
            {"engine": "llama-vulkan", "whose": "di Bruno e Clara", "part": "libraries", "names": ["libvulkan.so.1"], "text": "Il motore di Bruno e Clara non parte: manca la libreria libvulkan.so.1."},
            {"engine": "comfyui", "whose": "delle immagini e dei filmati", "part": "python", "names": [], "text": "Il motore delle immagini e dei filmati non parte: manca il suo ambiente Python."},
            {"engine": "strata", "whose": "di Dora", "part": "build", "names": [], "text": "Il motore di Dora non è installato."}])
        states = self.states()
        self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-q4.sh --python", "build-llama.sh --backend vulkan --again", "build-comfyui.sh", "build-strata.sh --again"]))
        self.assertEqual(states, [(engine, state, says % whose) for engine, whose in (("strata-nemochonk", "di Nano"), ("llama-vulkan", "di Bruno e Clara"),
                                                                                    ("comfyui", "delle immagini e dei filmati"), ("strata", "di Dora"))
                                  for state, says in (("waits", SOON), ("mending", MENDING), ("done", MENDED))])
        self.assertEqual((mend.broken(self.config), self.notes[-1]), ([], MENDED % "di Dora"))

    def test_an_engine_that_no_model_starts_on_is_left_unless_it_is_named(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("llama-hip", "libraries")
        self.lose("strata", "build")
        self.assertEqual((mend.broken(self.config), self.mend(), self.calls(), self.notes), ([], 0, [], [NOTHING]))
        self.assertEqual((self.mend("llama-hip"), self.calls(), self.notes), (0, ["build-llama.sh --backend hip --again"], [says % "llama-hip" for says in (SOON, MENDING, MENDED)]))
        self.assertEqual((self.mend("strata"), self.calls()), (0, ["build-strata.sh --again"]))

    def test_nothing_broken_is_said_and_starts_no_job(self):
        self.model("Nano", "strata-nemochonk")
        for words in ((), ("strata-nemochonk",), ("--here",), ("--here", "--", "strata-nemochonk")):
            with self.subTest(words=words):
                self.assertEqual(self.command("mend", *words), (0, NOTHING + "\n", ""))
        self.assertEqual((self.calls(), mend.read(), paths.job_files()), ([], None, []))

    def test_two_engines_of_one_environment_are_mended_by_one_run(self):
        self.model("Nano", "strata-nemochonk")
        self.model("Quinta", "strata-q4")
        self.lose("strata-q4", "python")
        self.assertEqual([lost["engine"] for lost in mend.broken(self.config)], ["strata-nemochonk", "strata-q4"])
        self.assertEqual((self.mend(), self.calls(), mend.broken(self.config)), (0, ["build-strata-q4.sh --python"], []))

    def test_an_engine_that_lost_two_parts_gets_both_scripts(self):
        """An update of Python and of a library at once: what the launcher names is the first part, and the second when that one is there again."""
        self.lose("strata-nemochonk", "python")
        self.lose("strata-nemochonk", "libraries")
        states = self.states()
        self.assertEqual((self.mend("strata-nemochonk"), self.calls()), (0, ["build-strata-q4.sh --python", "build-strata-nemochonk.sh --again"]))
        self.assertEqual([state for _, state, _ in states], ["waits", "mending", "mending", "done"])

    # ------------------------------------------------------------ the command and its job

    def test_the_command_answers_at_once_and_the_job_does_the_work(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        for words, argv in (((), ["mend", "--here"]), (("strata-nemochonk",), ["mend", "--here", "--", "strata-nemochonk"])):
            with self.subTest(words=words):
                with batch.hold_lab("b7", RuntimeError):  # the job can do nothing yet
                    code, out, err = self.command("mend", *words)
                    record = read_json(self.record)
                    job_file = os.path.join(self.lab, "jobs", "%s.json" % record["job"])
                    job = read_json(job_file)
                    self.addCleanup(fast.until, lambda: not gate.alive(job["pid"]))
                    self.assertEqual((code, out, err), (0, "log: %s\n%s\n" % (job["log"], SOON % "di Nano"), ""))
                    self.assertEqual((job["argv"], self.calls()), (argv, []))
                    self.assertEqual((record["engine"], record["whose"], record["part"], record["names"], record["state"]), ("strata-nemochonk", "di Nano", "libraries", ["libvulkan.so.1"], "waits"))
                    self.assertEqual([record[key] for key in ("pid", "pid_start", "boot_id")], [job[key] for key in ("pid", "pid_start", "boot_id")], "the record is of the process that mends")
                    self.wait_for(says=BUSY % "di Nano")
                    self.assertRecord(job=record["job"], pid=record["pid"], finished=None)
                    self.assertEqual(read_json(job_file)["status"], "waiting for the lab: batch b7")
                    self.assertEqual((mend.read()["state"], self.calls()), ("waits", []))
                fast.until(lambda: read_json(job_file)["state"] != "running")
                self.assertEqual((read_json(job_file)["exit_code"], self.calls()), (0, ["build-strata-nemochonk.sh --again"]))
                record = self.assertRecord(state="done", says=MENDED % "di Nano", why=None, job=job["id"])
                self.assertLessEqual(record["started"], record["finished"])
                self.lose("strata-nemochonk", "libraries")

    def test_a_job_that_starts_quickly_waits_for_the_command_that_submitted_it(self):
        """The command holds the lock until the record names the process of its job. For the job that is no second repair."""
        self.lose("sdcpp", "libraries")
        with open(os.path.join(self.folder("cache", "firemine", "overgear", "lab", "mend"), mend.RUN_LOCK), "a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.meanwhile(lambda: time.sleep(0.3), lambda: fcntl.flock(lock, fcntl.LOCK_UN))
            with mock.patch.dict(os.environ, {campaign.ENV_JOB: os.path.join(self.lab, "jobs", "j1.json")}):
                self.assertEqual((self.mend("sdcpp"), self.calls()), (0, ["build-sdcpp.sh"]))
        self.assertRecord(state="done", job="j1")

    def test_the_jobs_of_a_repair_are_among_the_job_files(self):
        self.lose("sdcpp", "libraries")
        self.assertEqual(self.command("mend", "sdcpp")[0], 0)
        self.assertEqual(paths.job_files(), [os.path.join(self.lab, "jobs", "j1.json")])
        fast.until(lambda: read_json(paths.job_files()[0])["state"] != "running")

    def test_a_repair_that_finds_the_engine_whole_says_so(self):
        """Somebody mended it while the job was on its way, or since a repair failed or was stopped: the page has no other record."""
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        self.scripts_do("exit 1")
        self.assertEqual(self.mend(), 1)
        failed = read_json(self.record)
        self.assertEqual(self.mend("strata-q4"), 0)
        self.assertEqual(read_json(self.record), failed, "the engine that was named is whole, and the one of the record is not")
        write(self.path("engines", "strata-nemochonk"), b"\x7fELF\n", 0o755)
        self.calls()
        for state, job in (("failed", {}), ("stopped", {}), ("waits", {campaign.ENV_JOB: os.path.join(self.lab, "jobs", "j1.json")})):
            with self.subTest(state=state), mock.patch.dict(os.environ, job):
                fsio.write_json(self.record, {**failed, "state": state})
                self.assertEqual((self.mend(), self.calls(), self.notes), (0, [], [NOTHING]))
                self.assertRecord(engine="strata-nemochonk", state="done", says=MENDED % "di Nano", why=None)
        fsio.write_json(self.record, {**read_json(self.record), "finished": "2026-12-22T09:00:00+01:00"})
        self.assertEqual(self.mend(), 0)
        self.assertRecord(state="done", finished="2026-12-22T09:00:00+01:00")  # when it was mended, not when somebody asked again

    def test_a_job_of_something_else_is_not_the_repairs_own(self):
        """An upgrade that mends an engine as one of its steps is a job too: its number is of another folder, where whoever reads the record would not find it."""
        self.lose("llama-hip", "libraries")
        with mock.patch.dict(os.environ, {campaign.ENV_JOB: os.path.join(paths.lab_root(), "upgrades", "u1", "jobs", "j4.json")}):
            self.assertEqual(self.mend("llama-hip"), 0)
        self.assertRecord(job=None, pid=os.getpid(), pid_start=gate.start_ticks(os.getpid()), boot_id=powerlog.boot_id())

    def test_a_second_repair_is_refused_with_the_state_of_the_first(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        self.scripts_do(WAITS_FOR_GO)
        refused = []

        def second():
            self.wait_for(state="mending")
            for words in ((), ("strata-nemochonk",), ("--here",)):
                child = self.child("mend", *words)
                refused.append((child.communicate()[0], child.returncode))
            write(self.path("go"), "")

        self.meanwhile(second)
        self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-nemochonk.sh --again"]))
        self.assertEqual(refused, [("overgear: una riparazione è già in corso: %s\n" % (MENDING % "di Nano"), 1)] * 3)
        self.assertEqual(paths.job_files(), [])
        self.lose("strata-nemochonk", "libraries")

        def assert_refused(says: str) -> None:
            with self.assertRaises(mend.MendError) as raised:
                self.mend()
            self.assertEqual((raised.exception.italian, str(raised.exception), self.calls()), (says, says, []))

        with open(os.path.join(self.lab, mend.RUN_LOCK), "a", encoding="utf-8") as lock:  # the first one still looks at the engines, and has written nothing
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert_refused("una riparazione è già in corso")  # the record is of the repair before it
            os.rename(self.record, self.path("record"))
            assert_refused("una riparazione è già in corso")
        # between the command and its job nobody holds the lock, and the record names a process that lives
        write(self.record, json.dumps({**read_json(self.path("record")), "state": "waits", "says": SOON % "di Nano", "pid": os.getppid(), "pid_start": gate.start_ticks(os.getppid())}))
        assert_refused("una riparazione è già in corso: " + SOON % "di Nano")

    def test_the_executor_does_not_mend(self):
        self.lose("sdcpp", "libraries")
        with mock.patch.dict(os.environ, {campaign.ENV_EXECUTOR: "1"}):
            for words in ((), ("--here",), ("sdcpp",)):
                code, out, err = self.command("mend", *words)
                self.assertEqual((code, out), (1, ""))
                self.assertIn("overgear: mend is a call of Claude's: ", err)
        self.assertEqual((self.calls(), os.path.exists(self.lab)), ([], False))

    def test_an_unknown_engine_is_one_word_and_is_refused(self):
        for words in (("x; rm -rf ~",), ("--here", "--", "x; rm -rf ~")):
            code, out, err = self.command("mend", *words)
            self.assertEqual((code, out), (1, ""))
            self.assertRegex(err, r"\Aovergear: no engine is named 'x; rm -rf ~'; the engines are (?:[a-z0-9-]+, )+[a-z0-9-]+\n\Z")
            for engine in self.app().adapters:
                self.assertIn(engine, err)
        self.assertEqual((self.calls(), os.path.exists(self.lab)), ([], False))

    def test_what_cannot_be_read_or_started_is_one_line(self):
        self.model("Bruno")
        self.lose("llama-hip", "libraries")
        with mock.patch.object(jobs, "submit", side_effect=jobs.JobError("no job can be started")):
            self.assertEqual(self.command("mend", "llama-hip"), (1, "", "overgear: no job can be started\n"))
        for name in ("data/firemine/calibration.json", "config.json"):
            with self.subTest(name=name):
                write(self.path(name), '{"cut in the mid')
                code, out, err = self.command("mend", "llama-hip")
                self.assertEqual((code, out), (1, ""))
                self.assertRegex(err, r"\Aovergear: .*%s.*\n\Z" % re.escape(os.path.basename(name)))
        self.assertEqual((self.calls(), paths.job_files(), os.path.exists(self.record)), ([], [], False))

    # ------------------------------------------------------------ what a repair waits for

    def test_the_repair_waits_for_the_batch_and_for_the_gpu_lock(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        states, lab, card = self.states(), batch.hold_lab("b7", RuntimeError), gate.gpu_lock(paths.gpu_lock_path())
        lab.__enter__()

        def others():
            self.wait_for(says=BUSY % "di Nano")
            card.__enter__()
            lab.__exit__(None, None, None)
            self.until(lambda: batch._holder() == "the repair of strata-nemochonk")
            self.assertEqual((self.calls(), read_json(self.record)["state"]), ([], "waits"))
            card.__exit__(None, None, None)

        self.meanwhile(others)
        self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-nemochonk.sh --again"]))
        said = [says % "di Nano" for says in (SOON, BUSY, MENDING, MENDED)]
        self.assertEqual(states, [("strata-nemochonk", state, says) for state, says in zip(("waits", "waits", "mending", "done"), said)])
        self.assertEqual([note for note in self.notes if note in said], said, "each is said once, however often it asked")

    def test_a_repair_that_waits_for_the_card_alone_says_so(self):
        self.lose("sdcpp", "libraries")
        states = self.states()
        with contextlib.ExitStack() as held:
            held.enter_context(gate.gpu_lock(paths.gpu_lock_path()))
            release = held.pop_all()
        self.meanwhile(lambda: self.wait_for(says=BUSY % "dei filmati"), release.close)
        self.assertEqual(self.mend("sdcpp"), 0)
        self.assertEqual([state for _, state, _ in states], ["waits", "waits", "mending", "done"])

    def test_a_repair_waits_while_the_launcher_uses_the_engine_and_holds_nothing(self):
        """strata-q4 runs in the environment that is made for strata-nemochonk. The user may leave it on for hours: overgear works meanwhile."""
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "python")
        now, states = self.launcher("strata-q4"), self.states()

        def stops_it():
            self.wait_for(state="waits", says=IN_USE % "di Nano", on="model")
            locks = [path for path in (paths.gpu_lock_path(), os.path.join(batch.batch_root(), batch.RUN_LOCK)) if os.path.exists(path)]
            self.assertEqual((self.calls(), locks), ([], []), "it takes no lock before the engine is free")
            now["engine"] = {"state": "stopped", "engine": None}

        self.meanwhile(stops_it)
        self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-q4.sh --python"]))
        self.assertEqual([(state, says) for _, state, says in states], [("waits", SOON % "di Nano"), ("waits", IN_USE % "di Nano"), ("mending", MENDING % "di Nano"), ("done", MENDED % "di Nano")])
        self.assertRecord(on=None)

    def test_a_repair_waits_while_the_card_works_at_the_launcher(self):
        self.lose("sdcpp", "libraries")
        now, states = self.launcher("llama-vulkan", calibration={"state": "running"}), self.states()

        def ends():
            self.wait_for(state="waits", says=AT_WORK % "dei filmati", on="card")
            self.assertEqual(self.calls(), [])
            now["calibration"] = {"state": "done"}  # the model stays on, and uses nothing that is replaced: the chat goes on

        self.meanwhile(ends)
        self.assertEqual((self.mend("sdcpp"), self.calls(), len(states)), (0, ["build-sdcpp.sh"], 4))

    def test_only_the_engines_of_the_same_scripts_hold_a_repair(self):
        self.launcher("strata-nemochonk")
        for engine, waits in (("strata-nemochonk", True), ("strata-q4", True), ("strata", False), ("llama-vulkan", False), ("comfyui", False)):
            with self.subTest(engine=engine), mock.patch.object(mend, "LAB_WAIT_S", -1):
                part = "libraries" if engine != "comfyui" else "packages"
                self.lose(engine, part)
                self.assertEqual((self.mend(engine), len(self.calls())), (1, 0) if waits else (0, 1))

    def test_what_begins_at_the_launcher_while_the_repair_waits_for_the_card_is_waited_for(self):
        self.lose("sdcpp", "libraries")
        with mock.patch.object(launcher, "at_work", side_effect=[(None, False), (None, True), ("sdcpp", False), (None, False), (None, False)]) as asked:
            self.assertEqual((self.mend("sdcpp"), self.calls(), asked.call_count), (0, ["build-sdcpp.sh"], 5))

    def test_a_launcher_that_is_busy_for_twelve_hours_is_said(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        for engine, state, why in (("strata-nemochonk", "ready", "il modello acceso lo ha usato per dodici ore: fermalo, poi premi di nuovo Sistema adesso"),
                                   ("llama-vulkan", "starting", "la scheda video ha lavorato per dodici ore: quando ha finito premi di nuovo Sistema adesso")):
            with self.subTest(engine=engine), mock.patch.object(mend, "LAB_WAIT_S", 0.2):
                self.launcher(engine, state)
                self.assertEqual((self.mend(), self.calls()), (1, []))
                self.assertRecord(state="failed", why=why, log=None, on=None, says=" ".join([FAILED % ("di Nano", why), "Niente è stato sostituito.", SNAPSHOTS]))

    def test_a_repair_waits_for_a_missing_limit_and_goes_on(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        self.power_offs("strata-nemochonk")
        lacking, looks = [{"name": "il limite di 2500 MHz della scheda video", "installed": 2500, "now": None}], []
        self.start(mock.patch.object(limits, "missing", lambda root="/": looks.append(1) or list(lacking)))
        says, statuses, later, hold_lab, holders = limits.sentence(), [], [0], batch.hold_lab, []
        lab = hold_lab("b7", RuntimeError)
        self.start(mock.patch.object(batch, "hold_lab", lambda holder, refusal: holders.append(holder) or hold_lab(holder, refusal)))
        self.start(mock.patch.object(jobs, "set_status", statuses.append))
        self.start(mock.patch.object(mend, "time", types.SimpleNamespace(monotonic=lambda: time.monotonic() + later[0], sleep=time.sleep)))

        def restart():
            self.wait_for(state="waits", says=says)
            for _ in range(3):  # it asks again and again, and holds nothing meanwhile: another job that needs no card can run
                looks.clear()
                self.until(lambda: len(looks) > 1)
                with hold_lab("b7", RuntimeError), open(paths.gpu_lock_path(), "a", encoding="utf-8") as card:
                    fcntl.flock(card, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual((self.calls(), holders, statuses[-1]), ([], ["the repair of strata-nemochonk"], "waiting for a clock limit against the power-offs"))
            lab.__enter__()  # the limit was missing for longer than a repair asks for the lab, and a batch runs when it is back
            later[0] = mend.LAB_WAIT_S + 1
            lacking.clear()
            self.wait_for(says=BUSY % "di Nano")
            lab.__exit__(None, None, None)

        states = self.states()
        self.meanwhile(restart)
        self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-nemochonk.sh --again"]))
        self.assertEqual([(state, said) for _, state, said in states], [("waits", SOON % "di Nano"), ("waits", says), ("waits", BUSY % "di Nano"), ("mending", MENDING % "di Nano"),
                                                                       ("done", MENDED % "di Nano")])

    def test_one_power_off_is_let_go_and_two_in_a_day_are_not(self):
        self.model("Nano", "strata-nemochonk")
        for hours_ago, lacking, mended in (((3,), [], True), ((30, 3), [], True), ((8, 3), [], False), ((3,), None, False)):  # None: nobody can say which limits are in force
            with self.subTest(hours_ago=hours_ago, lacking=lacking), mock.patch.object(limits, "missing", lambda root="/": lacking):
                self.lose("strata-nemochonk", "libraries")
                let_go = os.path.join(self.power_offs("strata-nemochonk", *hours_ago), powerlog.AFTER_FILE)
                self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-nemochonk.sh --again"]) if mended else (1, []))
                self.assertEqual(os.path.exists(let_go), mended)
                self.assertNotIn(powerlog.ENV_FLAG, os.environ)  # the word was for that one hold
                if mended:
                    self.assertRecord(state="done")
                    os.unlink(let_go)
                else:
                    self.assertRecord(state="failed", why=WENT_OFF, says=" ".join([FAILED % ("di Nano", WENT_OFF), "Niente è stato sostituito.", SNAPSHOTS]))
        self.power_offs("strata-nemochonk")
        with self.subTest("a hold that refuses all the same"), mock.patch.object(limits, "missing", lambda root="/": []), \
                mock.patch.object(series, "gpu_lock", side_effect=powerlog.PowerOffError("the machine went off")) as hold:
            self.assertEqual((self.mend(), hold.call_count), (1, 2))
            self.assertRecord(state="failed", why=WENT_OFF)

    def test_a_press_after_a_power_off_mends(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        self.power_offs("strata-nemochonk", 8, 3)
        code, out, err = self.command(powerlog.FLAG, "mend", "--here", "--", "strata-nemochonk")
        self.assertEqual((code, out.splitlines()[-1], err, self.calls()), (0, MENDED % "di Nano", "", ["build-strata-nemochonk.sh --again"]))

    # ------------------------------------------------------------ how it ends

    def test_a_repair_that_ferma_stops_is_no_failure(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")

        def press_stop():
            os.kill(os.getpid(), signal.SIGTERM)

        with self.subTest("while it waits for the lab"), batch.hold_lab("b7", RuntimeError):
            self.meanwhile(lambda: self.wait_for(says=BUSY % "di Nano"), press_stop)
            with self.assertRaises(SystemExit) as stopped:
                self.mend()
            self.assertEqual((stopped.exception.code, self.calls(), self.notes[-1]), (jobs.TERM_CODE, [], STOPPED))
            self.assertRecord(state="stopped", says=STOPPED, why=None)
        with self.subTest("Ctrl-C"), batch.hold_lab("b7", RuntimeError):
            self.meanwhile(lambda: self.wait_for(says=BUSY % "di Nano"), lambda: os.kill(os.getpid(), signal.SIGINT))
            with self.assertRaises(KeyboardInterrupt):
                self.mend()
            self.assertRecord(state="stopped", says=STOPPED, why=None)
        with self.subTest("while it waits for the card"), gate.gpu_lock(paths.gpu_lock_path()):
            self.meanwhile(lambda: self.wait_for(state="waits", says=BUSY % "di Nano"), press_stop)
            with self.assertRaises(SystemExit):
                self.mend()
            self.assertRecord(state="stopped")
        with self.subTest("while the script runs"):
            self.scripts_do('sleep %d & echo $$ $! > "$work/pids.new"; mv "$work/pids.new" "$work/pids"; wait' % fast.LIVES_S)
            self.meanwhile(lambda: self.until(lambda: os.path.exists(self.path("pids"))), press_stop)
            with self.assertRaises(SystemExit):
                self.mend()
            self.assertEqual(self.calls(), ["build-strata-nemochonk.sh --again"])
            record = self.assertRecord(state="stopped", says=STOPPED, why=None)
            self.assertIsNotNone(record["finished"])
            with open(self.path("pids"), encoding="utf-8") as stream:
                self.assertEqual([pid for pid in stream.read().split() if gate.alive(int(pid))], [], "a process of the script is left")
            self.assertEqual(mend.read(), record)
        os.unlink(self.path("does"))
        looks = [SystemExit(jobs.TERM_CODE), mend.broken(self.config), SystemExit(jobs.TERM_CODE)]
        with self.subTest("before it has begun, and after its end"), mock.patch.object(mend, "_to_mend", side_effect=looks):
            write(self.record, json.dumps({**record, "state": "mending", "pid_start": 1}))
            with self.assertRaises(SystemExit):
                self.mend()
            self.assertRecord(state="mending", pid_start=1)  # the one of a repair that was killed, and not of this one
            with self.assertRaises(SystemExit):
                self.mend()
            self.assertRecord(state="done", pid_start=record["pid_start"])
            self.calls()
            self.lose("strata-nemochonk", "libraries")
        self.assertEqual((self.mend(), self.calls()), (0, ["build-strata-nemochonk.sh --again"]), "the same words begin again")
        self.assertRecord(state="done")

    def test_a_script_that_fails_says_what_still_works_and_that_nothing_was_replaced(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        self.lose("sdcpp", "libraries")
        self.scripts_do('echo "the compiler said no" >&2; exit 3')
        self.assertEqual(self.mend("strata-nemochonk"), 1)
        log = read_json(self.record)["log"]
        why = "la costruzione non è riuscita, i dettagli sono in " + log
        self.assertRecord(state="failed", why=why, says="%s Niente è stato sostituito. %s" % (FAILED % ("di Nano", why), SNAPSHOTS))  # no model is left to name
        self.assertEqual(self.notes[-1], read_json(self.record)["says"])
        self.assertRegex(os.path.relpath(log, self.lab), r"\A\d{4}-\d\d-\d\dT\d{6}-strata-nemochonk\.log\Z")
        with open(log, encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "$ build-strata-nemochonk.sh --again\nthe compiler said no\n")
        self.lose("llama-vulkan", "build")
        self.model("Clara", "llama-vulkan")
        self.assertEqual(self.mend("strata-nemochonk"), 1)
        self.assertIn(" Niente è stato sostituito. " + SNAPSHOTS, read_json(self.record)["says"], "a model whose engine is not there does not work")
        self.model("Bruno")
        self.assertEqual(self.mend("strata-nemochonk"), 1)
        self.assertIn(" Niente è stato sostituito. Bruno funziona. " + SNAPSHOTS, read_json(self.record)["says"])
        self.assertEqual(self.mend("sdcpp"), 1)  # it is repaired in its place, which is put back
        self.assertRegex(read_json(self.record)["says"], r"\ANon sono riuscito a sistemare il motore dei filmati: la costruzione .*\.log\. Niente è stato sostituito\. Bruno funziona\. Il sistema di prima")
        write(os.path.join(self.config["data_dir"], "registry.json"), '{"models": [')  # cut in the middle: the engine is as broken, and has its own name
        self.assertEqual(self.mend("strata-nemochonk"), 1)
        self.assertRegex(read_json(self.record)["says"], r"\ANon sono riuscito a sistemare il motore strata-nemochonk: la costruzione .*\.log\. Niente è stato sostituito\. Il sistema di prima")

    # ------------------------------------------------------------ an engine that has one folder

    def tree(self, *folders: str) -> dict:
        """What is in these folders under the folder of the test: the content and the time of each file."""
        found = {}
        for folder in folders:
            for at, _, names in os.walk(self.path(folder)):
                for name in names:
                    with open(os.path.join(at, name), "rb") as stream:
                        found[os.path.relpath(os.path.join(at, name), self.work)] = (stream.read(), os.stat(os.path.join(at, name)).st_mtime_ns)
        return found

    def test_an_engine_that_is_repaired_in_its_place_is_put_back_when_that_fails(self):
        for engine, part, folders in (("comfyui", "packages", (COMFYUI, VENVS["comfyui"])), ("sdcpp", "libraries", ("repository/build-sdcpp",))):
            self.lose(engine, part)
            before = self.tree(*folders)
            spoils = "".join('rm -r "$work/%s"; mkdir -p "$work/%s"; echo half > "$work/%s/half"\n' % (folder, folder, folder) for folder in folders)
            with self.subTest(engine, how="it fails"):
                self.scripts_do(spoils + "exit 1")
                self.assertEqual((self.mend(engine), len(self.calls())), (1, 1))
                self.assertIn(" Niente è stato sostituito. ", read_json(self.record)["says"])
                self.assertEqual((self.tree(*folders), self.copies()), (before, []))
            with self.subTest(engine, how="it is stopped"):
                self.scripts_do(spoils + WAITS_FOR_GO)
                self.meanwhile(lambda: self.until(lambda: os.path.exists(self.path("began"))), lambda: os.kill(os.getpid(), signal.SIGTERM))
                with self.assertRaises(SystemExit):
                    self.mend(engine)
                self.assertEqual((self.tree(*folders), self.copies(), self.calls()[1:]), (before, [], []))
                os.unlink(self.path("began"))
            with self.subTest(engine, how="the one before it was killed"):
                for folder in folders:
                    os.rename(self.path(folder), self.path(folder + ".before"))
                    write(self.path(folder, "half"), "half")
                    write(self.path(folder + ".before.new", "half"), "a copy that was cut")
                self.scripts_do("exit 1")
                self.assertEqual((self.mend(engine), len(self.calls())), (1, 1))
                self.assertEqual((self.tree(*folders), self.copies()), (before, []))
            with self.subTest(engine, how="it ends well"):
                os.unlink(self.path("does"))
                self.assertEqual((self.mend(engine), len(self.calls()), self.copies()), (0, 1, []))

    def copies(self) -> list:
        return [name for folder in ("cache/firemine", "data/firemine", "repository") for name in os.listdir(self.path(folder)) if ".before" in name]

    def test_a_folder_that_is_a_link_is_put_back_where_it_is(self):
        """He may have moved the 17 GB to another disk."""
        self.lose("comfyui", "packages")
        os.rename(self.path(VENVS["comfyui"]), self.path("moved"))
        os.symlink(self.path("moved"), self.path(VENVS["comfyui"]))
        before = self.tree("moved")
        self.scripts_do('echo half > "$work/%s/half"; exit 1' % VENVS["comfyui"])
        self.assertEqual((self.mend("comfyui"), len(self.calls())), (1, 1))
        self.assertEqual((self.tree("moved"), os.readlink(self.path(VENVS["comfyui"])), os.path.exists(self.path("moved.before"))), (before, self.path("moved"), False))

    def test_an_engine_that_cannot_be_kept_is_not_touched(self):
        self.lose("sdcpp", "libraries")
        before = self.tree("repository")
        write(self.path("bin", "cp"), "#!/bin/sh\necho 'cp: error writing: No space left on device' >&2\nexit 1\n", 0o755)
        self.assertEqual((self.mend("sdcpp"), self.calls()), (1, []))
        self.assertRecord(state="failed", why="il disco è pieno")
        self.assertEqual((self.tree("repository"), self.copies()), (before, []))

    def test_a_chat_goes_before_a_build(self):
        self.lose("sdcpp", "libraries")
        self.scripts_do('nice > "$work/nice"; whole')
        self.assertEqual(self.mend("sdcpp"), 0)
        with open(self.path("nice"), encoding="utf-8") as stream:
            self.assertEqual(int(stream.read()), min(19, os.nice(0) + 15))

    def test_a_script_that_ends_well_and_leaves_the_engine_broken_is_a_failure(self):
        self.lose("strata-q4", "packages")
        self.scripts_do("true")
        self.assertEqual((self.mend("strata-q4"), self.calls()), (1, ["build-strata-q4.sh --python"]))
        record = self.assertRecord(state="failed", part="packages")
        self.assertEqual(record["why"], "la costruzione non è riuscita, i dettagli sono in " + record["log"])
        self.assertEqual(record["says"], "%s %s" % (FAILED % ("strata-q4", record["why"]), SNAPSHOTS), "the script put another environment in place")

    def test_a_failure_is_not_hidden_by_the_engine_after_it(self):
        self.model("Nano", "strata-nemochonk")
        self.model("Bruno", "llama-vulkan")
        self.lose("strata-nemochonk", "libraries")
        self.lose("llama-vulkan", "libraries")
        self.scripts_do('[[ "$call" != build-strata-nemochonk* ]] || exit 1; whole')
        self.assertEqual((self.mend(), self.calls()), (1, ["build-strata-nemochonk.sh --again", "build-llama.sh --backend vulkan --again"]))
        self.assertRecord(engine="strata-nemochonk", state="failed")  # the page shows one record, and what does not start is what it is for
        self.assertEqual([lost["engine"] for lost in mend.broken(self.config)], ["strata-nemochonk"])

    def test_a_script_that_two_engines_share_runs_once_also_when_it_mends_neither(self):
        """One script makes strata and strata-inkling. What it could not do for the first it is not asked again for the second, which would hold the lab and the card for another compile."""
        self.model("Dora", "strata")
        self.model("Ines", "strata-inkling")
        states, holders, hold_lab = self.states(), [], batch.hold_lab
        self.start(mock.patch.object(batch, "hold_lab", lambda holder, refusal: holders.append(holder) or hold_lab(holder, refusal)))
        network = "non riesco a scaricare i pacchetti, controlla la connessione"
        for what, does, first, why, kept in (("it fails", 'echo "Connection refused"; exit 1', "failed", network, " Niente è stato sostituito."),
                                             ("it mends the first alone", 'whole; printf "\\x7fELF\\nlost libvulkan.so.1\\n" > "$work/engines/strata-inkling"', "done",
                                              "la costruzione non è riuscita, i dettagli sono in <log>", "")):
            with self.subTest(what):
                self.lose("strata", "libraries")
                self.lose("strata-inkling", "libraries")
                self.scripts_do(does)
                states.clear(), holders.clear()
                self.assertEqual((self.mend(), self.calls(), holders), (1, ["build-strata.sh --again"], ["the repair of strata"]))
                record = self.assertRecord(engine="strata-inkling", part="libraries", state="failed")
                self.assertRegex(record["log"], r"-strata\.log\Z", "where the output of the one run is")
                self.assertEqual(record["why"].replace(record["log"], "<log>"), why)
                self.assertEqual(record["says"], "%s%s %s" % (FAILED % ("di Ines", record["why"]), kept, SNAPSHOTS))
                self.assertEqual([(engine, state) for engine, state, _ in states], [("strata", "waits"), ("strata", "mending"), ("strata", first), ("strata-inkling", "failed")])

    def test_a_shared_environment_that_was_replaced_is_not_called_untouched(self):
        """The environment is made for strata-nemochonk, and strata-q4 runs in it: when its program cannot be made after that, something of it is another all the same. Of llama-vulkan nothing is."""
        self.model("Nano", "strata-nemochonk")
        self.model("Quinta", "strata-q4")
        self.model("Bruno", "llama-vulkan")
        self.lose("strata-q4", "python")
        self.lose("strata-q4", "libraries")
        self.lose("llama-vulkan", "libraries")
        self.scripts_do('[[ "$call" == *--python ]] || exit 1; whole')
        states = self.states()
        self.assertEqual((self.mend(), self.calls()), (1, ["build-strata-q4.sh --python", "build-strata-q4.sh --again", "build-llama.sh --backend vulkan --again"]))
        self.assertEqual([(engine, "Niente è stato sostituito." in says) for engine, state, says in states if state == "failed"], [("strata-q4", False), ("llama-vulkan", True)])

    def test_an_environment_that_the_build_of_another_engine_made_anew_is_not_called_untouched(self):
        """`build-strata-q4.sh --again` makes the environment too when it has no record or lacks a package, and the server of strata-nemochonk runs in it."""
        self.model("Quinta", "strata-q4")
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-q4", "libraries")
        self.lose("strata-nemochonk", "libraries")
        self.scripts_do('[[ "$call" == build-strata-q4.sh* ]] || exit 1; whole')
        states = self.states()
        self.assertEqual((self.mend(), self.calls()), (1, ["build-strata-q4.sh --again", "build-strata-nemochonk.sh --again"]))
        self.assertEqual([(engine, "Niente è stato sostituito." in says) for engine, state, says in states if state == "failed"], [("strata-nemochonk", False)])

    def test_each_cause_has_its_words(self):
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")

        def why(text: str) -> str:
            self.scripts_do("cat <<'END'\n%s\nEND\nexit 1" % text)
            self.assertEqual(self.mend(), 1)
            record = self.assertRecord(state="failed")
            self.assertTrue(record["says"].startswith(FAILED % ("di Nano", record["why"])), record["says"])
            return record["why"].replace(record["log"], "<log>")

        network, build = "non riesco a scaricare i pacchetti, controlla la connessione", "la costruzione non è riuscita, i dettagli sono in <log>"
        pip = ("WARNING: Retrying (Retry(total=0, connect=None, read=None, redirect=None, status=None)) after connection broken by '%s': /simple/jinja2/\n"
               "ERROR: No matching distribution found for jinja2==3.1.6")
        uv = "error: Failed to fetch: https://pypi.org/simple/jinja2/\n  cause: error sending request for url (https://pypi.org/simple/jinja2/)\n  cause: %s"
        for words in ("Temporary failure in name resolution", "Connection refused", "Network is unreachable", "fatal: unable to access 'https://x/': Could not resolve host: x",
                      "WARNING: Retrying after connection broken by 'NewConnectionError(...)'",
                      # what pip 26.2.1, git 2.56 and uv 0.12.24 print when nobody knows the name, when nothing leads to the address, when nobody answers there and when a download is cut
                      pip % """NameResolutionError("HTTPSConnection(host='pypi.org', port=443): Failed to resolve 'pypi.org' ([Errno -3] Errore temporaneo nella risoluzione del nome)")""",
                      "fatal: unable to access 'https://github.com/x.git/': Failed to connect to github.com:443 after 41 ms: Could not connect to server",
                      pip % "ConnectTimeoutError(<HTTPSConnection(host='pypi.org', port=443) at 0x7fe19ab78c20>, 'Connection to pypi.org timed out. (connect timeout=15.0)')",
                      uv % "operation timed out", uv % "client error (Connect)\n  cause: tcp connect error\n  cause: No route to host (os error 113)",
                      "error: RPC failed; curl 18 transfer closed with outstanding read data remaining\nerror: 6332 bytes of body are still expected\nfatal: early EOF",
                      "error: incomplete-download\n\n× Download failed after 6 attempts because not enough bytes were received (1.3 MB/3.0 MB)",
                      "error: Failed to download `x==1`\n  cause: Failed to download distribution due to network timeout. Try increasing UV_HTTP_TIMEOUT (current value: 30s).",
                      "error: Failed to download `x==1`\n  cause: error reading a body from connection\n  cause: end of file before message length reached"):
            with self.subTest(words=words):
                self.assertEqual(why("fetching\n%s\nerror: it could not be fetched" % words), network)
        with self.subTest("a tool speaks the user's language when nobody asks for another"), mock.patch.dict(os.environ, {"LC_ALL": "it_IT.UTF-8"}):
            self.scripts_do('[[ "$LC_ALL" == C.UTF-8 ]] && echo "Temporary failure in name resolution" || echo "Errore temporaneo nella risoluzione del nome"; exit 1')
            self.assertEqual((self.mend(), read_json(self.record)["why"]), (1, network))
        self.assertEqual(why("Connection refused\n" + "a line of the compiler\n" * 5000 + "error: it does not compile"), build, "a cause of long before is not the cause")
        for error, package in (("error: hipblas is missing from /opt/rocm (sudo pacman -S hipblas)", "hipblas"), ("error: no host C++ compiler (sudo pacman -S gcc)", "gcc"),
                               ("error: ROCm clang++ not found under /opt/rocm (sudo pacman -S rocm-hip-sdk)", "rocm-hip-sdk")):
            with self.subTest(error=error):
                self.assertEqual(why(error), "manca %s del sistema (sudo pacman -S %s)" % (package, package))
        self.assertEqual(why("a line that names (sudo pacman -S gcc)\nerror: something else"), build)
        self.assertEqual(why("Connection refused\nerror: glslc is missing (sudo pacman -S shaderc)"), "manca shaderc del sistema (sudo pacman -S shaderc)", "the script's own error is what ended it")
        with self.subTest("the script before it"):
            self.lose("strata-nemochonk", "python")
            self.scripts_do('echo "Connection refused"; whole; [[ "$call" == *--python ]]')
            self.assertEqual((self.mend(), self.calls()[-2:]), (1, ["build-strata-q4.sh --python", "build-strata-nemochonk.sh --again"]))
            self.assertEqual(read_json(self.record)["why"], "non riesco a scaricare i pacchetti, controlla la connessione")
            self.lose("strata-nemochonk", "python")
            self.lose("strata-nemochonk", "libraries")
            self.scripts_do('[[ "$call" == *--python ]] || exit 1; echo "Connection refused"; whole')
            self.assertEqual(self.mend(), 1)
            self.assertIn("la costruzione non è riuscita", read_json(self.record)["why"])
        os.unlink(self.path("repository", "scripts", "build-strata-nemochonk.sh"))
        self.assertEqual(why(""), build)  # the script cannot be started
        self.assertIn(" Niente è stato sostituito. ", read_json(self.record)["says"])
        with self.subTest("the hours"), mock.patch.object(mend, "LAB_WAIT_S", 0.2), batch.hold_lab("b7", RuntimeError):
            self.assertEqual(self.mend(), 1)
            hours = "overgear ha usato la scheda video per dodici ore: premi Ferma, poi di nuovo Sistema adesso"
            self.assertRecord(state="failed", why=hours, log=None, says=" ".join([FAILED % ("di Nano", hours), "Niente è stato sostituito.", SNAPSHOTS]))
        with self.subTest("the power-offs"):
            self.power_offs("strata-nemochonk", 8, 3)
            self.assertEqual(self.mend(), 1)
            self.assertRecord(state="failed", why=WENT_OFF, log=None)

    # ------------------------------------------------------------ who reads it

    def test_a_repair_that_was_killed_is_failed_for_the_next_reader(self):
        self.assertIsNone(mend.read())
        gone = subprocess.Popen(["true"], start_new_session=True)
        self.addCleanup(gone.wait)
        fast.until(lambda: not gate.alive(gone.pid))  # it has ended, and nobody has asked for its exit code: an upgrade has a repair as its child
        record = {"engine": "strata-nemochonk", "whose": "di Nano", "part": "libraries", "names": ["libvulkan.so.1"], "state": "mending", "on": "card", "says": MENDING % "di Nano", "why": None, "log": None,
                  "job": "j1", "pid": gone.pid, "pid_start": gate.start_ticks(gone.pid), "boot_id": powerlog.boot_id(), "started": "2026-12-22T09:00:00+01:00", "finished": None}
        cut = "la riparazione si è fermata prima della fine"
        another = {"pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid())}  # a process that has its number now
        for changes, why in (({}, cut), ({"state": "waits"}, cut), ({**another, "pid_start": 1}, cut), ({"boot_id": "another"}, WENT_OFF), ({"boot_id": "another", "state": "waits"}, None),
                             ({**another, "boot_id": "another"}, WENT_OFF)):
            with self.subTest(changes=changes):
                write(self.record, json.dumps({**record, **changes}))
                self.assertEqual(mend.read(), why and {**record, **changes, "state": "failed", "on": None, "why": why, "says": "%s %s" % (FAILED % ("di Nano", why), SNAPSHOTS)})
                self.assertEqual(read_json(self.record), {**record, **changes}, "a reader writes nothing")
        for state in ("done", "failed", "stopped"):
            write(self.record, json.dumps({**record, "state": state}))
            self.assertEqual(mend.read(), {**record, "state": state})
        write(self.record, json.dumps(record))
        with mock.patch.object(mend, "_lives", lambda record: write(self.record, json.dumps({**record, "state": "done"})) and False):
            self.assertEqual(mend.read(), {**record, "state": "done"}, "it wrote its end while the reader looked at its process")

    def test_a_repair_with_no_job_of_its_own_is_read_as_running(self):
        """As a terminal and an upgrade start it."""
        self.model("Nano", "strata-nemochonk")
        self.lose("strata-nemochonk", "libraries")
        self.scripts_do(WAITS_FOR_GO)
        child = self.child("mend", "--here", "--", "strata-nemochonk")
        self.wait_for(state="mending")
        fast.until(lambda: os.path.exists(self.path("began")))
        record = mend.read()
        self.assertEqual((record["state"], record["job"], record["pid"], record["pid_start"]), ("mending", None, child.pid, gate.start_ticks(child.pid)))
        write(self.path("go"), "")
        out, _ = child.communicate()
        self.assertEqual((child.returncode, out.splitlines()), (0, [says % "di Nano" for says in (SOON, MENDING, MENDED)]))
        self.assertEqual((mend.read()["state"], self.calls(), paths.job_files()), ("done", ["build-strata-nemochonk.sh --again"], []))

    def test_the_reference_has_the_keys_of_the_record_and_the_table_of_the_scripts(self):
        self.lose("sdcpp", "libraries")
        self.assertEqual(self.mend("sdcpp"), 0)
        with open(os.path.join(jobs.REPO_ROOT, "overgear", "docs", "reference", "mend.md"), encoding="utf-8") as stream:
            command, files, record = re.split(r"(?m)^## (?:Files of a repair|MEND\.json)$", stream.read())
        self.assertEqual([word for word in (*read_json(self.record), "waits", "mending", "done", "failed", "stopped", *mend.WAITS, "limits") if "`%s`" % word not in record], [])
        self.assertEqual([word for word in (*mend.WAITS, "limits") if "- `%s`: " % word not in command], [])
        for engine, part, call in ROWS:
            lines = [line for line in command.splitlines() if "`%s`" % re.sub("vulkan|hip", "<vulkan or hip>", call) in line]
            self.assertTrue([line for line in lines if "`%s`" % engine in line and ("`%s`" % part in line or "any part of" in line)], (engine, part, call))


if __name__ == "__main__":
    unittest.main()

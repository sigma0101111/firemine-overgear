import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from firemine import config, engines, system
from firemine.engines import EngineAdapter

BEFORE = {"kernel": "7.2.9-2-cachyos", "mesa": "26.2.4", "rocm": "7.2.4", "python": "3.14.7"}


class Engine(EngineAdapter):
    """An engine that needs what the test says."""

    name = "engine"

    def __init__(self, program=None, python=None, requirements=(), env=None):
        self.program, self.python, self.requirements, self.env = program, python, list(requirements), env or {}

    def needs(self):
        return {"program": self.program, "python": self.python, "requirements": self.requirements}


class SystemTest(unittest.TestCase):
    """A machine that is a made-up root, and engines that are a few files of it: nothing is read from this computer but its Python and `/usr/bin/true`."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.root = os.path.join(self.dir, "root")
        self.state = os.path.join(self.dir, "state")
        self.asked = []  # the programs that were run to look at an engine
        self.update(**BEFORE)

    def path(self, *parts):
        path = os.path.join(self.dir, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return path

    def write(self, *parts, text="", mode=0o644):
        path = self.path(*parts)
        with open(path, "w") as stream:
            stream.write(text)
        os.chmod(path, mode)
        return path

    def update(self, kernel, mesa, rocm, python):
        """The made-up machine with these versions, as an update of the system leaves it: the packages of before are gone."""
        self.write("root", "proc", "sys", "kernel", "osrelease", text=kernel + "\n")
        self.write("root", "opt", "rocm", ".info", "version", text=rocm + "\n")
        local = os.path.join(self.root, "var", "lib", "pacman", "local")
        shutil.rmtree(local, ignore_errors=True)
        for name in ("vulkan-radeon-3:%s-1" % mesa, "lib32-vulkan-radeon-3:1.0-1", "python-%s-2" % python, "python-numpy-2.5.3-1", "python-build-1.2-3"):
            os.makedirs(os.path.join(local, name))

    def run_counted(self, argv, **kwargs):
        self.asked.append(argv[0])
        return subprocess.run(argv, **kwargs)

    def health(self, **adapters):
        return system.Health(self.state, adapters, self.root, run=self.run_counted)

    def environment(self, *packages):
        """The Python of a new environment that has these packages."""
        folder = self.path("venv")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", folder], check=True)
        for package in packages:
            self.install(package)
        return os.path.join(folder, "bin", "python")

    def site(self, name):
        major, minor = sys.version_info[:2]
        return os.path.join("venv", "lib", "python%d.%d" % (major, minor), "site-packages", name + "-1.0.dist-info")

    def install(self, package):
        self.write(self.site(package), "METADATA", text="Metadata-Version: 2.1\nName: %s\nVersion: 1.0\n" % package)

    def remove(self, package):
        shutil.rmtree(os.path.join(self.dir, self.site(package)))

    def script(self, name="server"):
        return self.write("bin", name, text="#!/bin/sh\nexit 0\n", mode=0o755)

    def linked_program(self, *lines):
        """An ELF program for which the `ldd` that is first on PATH prints `lines`."""
        program = self.path("bin", "engine")
        shutil.copy("/usr/bin/true", program)
        self.loader(*lines)
        return program

    def loader(self, *lines, script="cat <<'END'\n%s\nEND\n"):
        folder = os.path.dirname(self.write("tools", "ldd", text="#!/bin/sh\n" + (script % "\n".join(lines) if "%s" in script else script), mode=0o755))
        patch = mock.patch.dict(os.environ, {"PATH": folder + os.pathsep + os.environ["PATH"]})
        patch.start()
        self.addCleanup(patch.stop)


class VersionsTest(SystemTest):
    def test_the_fingerprint_reads_the_four_versions_and_no_other_package(self):
        self.assertEqual(system.fingerprint(self.root), BEFORE)  # neither python-numpy nor lib32-vulkan-radeon, and Mesa without the `3:` that is the package's own

    def test_what_is_not_there_is_none(self):
        self.assertEqual(system.fingerprint(self.path("nothing")), dict.fromkeys(BEFORE))

    def test_changes_are_told_in_italian(self):
        now = {"kernel": "7.3.1-1-cachyos", "mesa": "26.3.0", "rocm": "7.3.0", "python": "3.15.0"}
        self.assertEqual(system.changes(BEFORE, now), ["Linux da 7.2.9-2-cachyos a 7.3.1-1-cachyos", "Mesa da 26.2.4 a 26.3.0", "ROCm da 7.2.4 a 7.3.0", "Python da 3.14.7 a 3.15.0"])
        self.assertEqual(system.changes(BEFORE, {**BEFORE, "mesa": "26.3.0"}), ["Mesa da 26.2.4 a 26.3.0"])
        self.assertEqual(system.changes(BEFORE, BEFORE), [])
        self.assertEqual(system.changes(BEFORE, dict.fromkeys(BEFORE)), [])  # a version that cannot be read says of no change
        self.assertEqual(system.changes({}, now), [])


class PythonTest(SystemTest):
    def test_an_environment_with_no_packages_is_a_missing_python(self):
        """What an update of the system's Python leaves: `bin/python` can be executed, and the folder of its packages is that of the old version."""
        python = self.environment()
        health = self.health(strata=Engine(self.script(), python, [self.write("list", text="numpy==2.5.3\nregex\n")]))
        self.assertEqual(health.problems(), {"strata": {"part": "python", "names": [], "changed": []}})

    def test_an_environment_whose_python_is_gone(self):
        python = self.path("venv", "bin", "python")
        os.symlink("/nowhere/python3", python)
        for python in (python, self.write("other", "bin", "python", mode=0o644)):
            health = self.health(strata=Engine(self.script(), python, [self.write("list", text="numpy\n")]))
            self.assertEqual(health.problems(), {"strata": {"part": "python", "names": [], "changed": []}})
        self.assertEqual(self.asked, [])

    def test_an_environment_with_no_list_is_not_asked(self):
        health = self.health(strata=Engine(self.script(), self.environment(), [os.path.join(self.dir, "gone")]))
        self.assertEqual((health.problems(), self.asked), ({}, []))

    def test_a_package_that_was_there_at_the_last_good_start_is_named(self):
        python = self.environment("numpy", "charset_normalizer", "regex")
        health = self.health(strata=Engine(self.script(), python, [self.write("list", text="numpy\nCharset-Normalizer>=3 ; python_version >= '3.0'\nregex[extra]==1.0\nrequests\n")]))
        self.assertEqual(health.problems(), {})
        health.remember("strata")
        self.assertEqual(health.problems(), {})
        self.remove("charset_normalizer")
        self.update(**{**BEFORE, "mesa": "26.3.0"})
        self.assertEqual(health.problems(), {"strata": {"part": "packages", "names": ["charset-normalizer"], "changed": ["Mesa da 26.2.4 a 26.3.0"]}})
        self.remove("numpy")
        self.remove("regex")  # nothing of the list is left: the whole environment is lost, and not its packages one by one
        self.assertEqual(health.problems(), {"strata": {"part": "python", "names": [], "changed": ["Mesa da 26.2.4 a 26.3.0"]}})
        self.install("numpy")
        self.install("regex")
        health.remember("strata")  # it started without the package: the last good start is the one that counts
        self.assertEqual(health.problems(), {})

    def test_a_package_that_was_missing_while_the_engine_ran_is_no_problem(self):
        """The list is upstream's, and names what the server never loads: the environment of `strata` lacks six of its packages and serves for weeks."""
        python = self.environment("numpy")
        listed = self.write("list", text="numpy\nrequests\nidna\n")
        health = self.health(strata=Engine(self.script(), python, [listed]))
        health.remember("strata")
        self.assertEqual(self.health(strata=Engine(self.script(), python, [listed])).problems(), {})
        self.write("list", text="numpy\nrequests\nidna\nzstandard\n")  # the engine moved to a release whose list has one more
        self.assertEqual(health.problems(), {})
        record = json.loads(self.read("state", "system.json"))["engines"]["strata"]
        self.assertEqual((record["missing"], record["found"]), (["requests", "idna"], ["numpy"]))
        self.assertEqual({key: record[key] for key in BEFORE}, BEFORE)
        self.assertIsInstance(record["at"], float)

    def test_an_engine_that_served_with_none_of_its_list_is_no_problem(self):
        python = self.environment()
        health = self.health(strata=Engine(self.script(), python, [self.write("list", text="numpy\n")]))
        health.remember("strata")
        self.assertEqual(health.problems(), {})

    def read(self, *parts):
        with open(self.path(*parts)) as stream:
            return stream.read()

    def test_a_missing_package_with_no_good_start_on_record_is_no_problem(self):
        python = self.environment("numpy")
        health = self.health(strata=Engine(self.script(), python, [self.write("list", text="numpy\nrequests\n")]))
        self.assertEqual(health.problems(), {})
        self.assertFalse(os.path.exists(os.path.join(self.state, "system.json")))  # to look writes nothing
        self.write("state", "system.json", text='{"engines": {"stra')  # and a record that cannot be read is none
        self.assertEqual(health.problems(), {})

    def test_markers_of_windows_and_of_another_python_ask_for_nothing(self):
        python = self.environment("numpy")
        version = "%d.%d" % sys.version_info[:2]
        self.write("list", text="""# packages, pinned
--index-url https://example.org/simple
-r other.txt
numpy==2.5.3; python_version >= "%(version)s"   # the newest
colorama==0.4.6; sys_platform == "win32"
tomli; python_version < "%(version)s"
six ; python_version != '%(version)s'
exceptiongroup; python_version > "%(version)s"
dataclasses; python_version <= "2.7"
pywin32; platform_system == "Windows"
uvloop; sys_platform != "win32" and python_version >= "3.0"
./local/package
git+https://example.org/project.git
https://example.org/project.whl

""" % {"version": version})
        asked = system.packages(python, [self.path("list")])
        self.assertEqual(asked, (["numpy"], []))
        self.write("list", text="""numpy==2.5.3 \\
    --hash=sha256:0
pywin32==308 \\
    ; sys_platform == "win32"
regex; sys_platform == "%s"
Jinja2 == 3.1 ; python_version == "%s"
torch @ https://example.org/torch.whl
NumPy
jinja2
""" % (sys.platform, version))
        self.assertEqual(system.packages(python, [self.path("list"), self.write("second", text="regex\nprotobuf\n")]), (["numpy"], ["regex", "jinja2", "torch", "protobuf"]))

    def test_the_command_prints_the_missing_names(self):
        """What a build script asks of an environment that it made (`place_python` of scripts/build-place.sh)."""
        lists = [self.write("list", text="numpy==2.5.3\nregex\ncolorama; sys_platform == \"win32\"\n"), self.write("other", text="Jinja2\n")]

        def ask(python):
            done = subprocess.run([sys.executable, "-m", "firemine.system", "missing", python, *lists], cwd=config.REPO_ROOT, capture_output=True, text=True)
            return done.returncode, done.stdout, done.stderr

        python = self.environment("numpy")
        self.assertEqual(ask(python), (1, "regex\njinja2\n", ""))
        self.install("regex")
        self.install("jinja2")
        self.assertEqual(ask(python), (0, "", ""))
        gone = self.path("gone", "bin", "python")
        self.assertEqual(ask(gone), (2, "", "system: %s does not say which packages it has\n" % gone))

    def test_an_answer_that_is_no_list_is_no_fault(self):
        """What cannot be asked refuses nothing, and a good start in that moment does not say that everything was there."""
        listed = self.write("list", text="numpy\n")
        for number, said in enumerate(("exit 1", "echo no list", "echo 5", "echo '[1, 2]'", "echo '[[\"numpy\"]]'", "echo '{}'")):
            with self.subTest(said=said):
                python = self.write("venv%d" % number, "bin", "python", text="#!/bin/sh\n%s\n" % said, mode=0o755)
                health = self.health(strata=Engine(self.script(), python, [listed]))
                self.assertEqual(health.problems(), {})
                health.remember("strata")
                record = json.loads(self.read("state", "system.json"))["engines"]["strata"]
                self.assertEqual((record["missing"], record["found"]), ([], []))
        slow = system.Health(self.state, {"strata": Engine(self.script(), self.write("slow", "bin", "python", text="#!/bin/sh\n", mode=0o755), [listed])}, self.root,
                             run=mock.Mock(side_effect=subprocess.TimeoutExpired("python", system.ASK_TIMEOUT_S)))
        self.assertEqual(slow.problems(), {})


class ProgramTest(SystemTest):
    def test_a_library_that_is_not_found_is_named(self):
        program = self.linked_program("\tlinux-vdso.so.1 (0x00007ffe)", "\tlibamdhip64.so.7 => not found", "\tlibc.so.6 => /usr/lib/libc.so.6 (0x00007f)", "\tlibamdhip64.so.7 => not found",
                                      "\tlibhipblas.so.3 => not found", "\t/lib64/ld-linux-x86-64.so.2 (0x00007f)")
        health = self.health(sdcpp=Engine(program))
        self.assertEqual(health.problems(), {"sdcpp": {"part": "libraries", "names": ["libamdhip64.so.7", "libhipblas.so.3"], "changed": []}})

    def test_a_library_that_the_loader_found_otherwise_is_no_problem(self):
        """`ldd` is asked with the engine's own LD_LIBRARY_PATH, which may lead to a library of its own; and one that it did not find while the engine was ready is not needed."""
        self.loader(script="[ \"$LD_LIBRARY_PATH\" = /opt/own/lib ] || echo '\tlibown.so.1 => not found'\n")
        program = self.path("bin", "engine")
        shutil.copy("/usr/bin/true", program)
        self.assertEqual(self.health(engine=Engine(program, env={"LD_LIBRARY_PATH": "/opt/own/lib"})).problems(), {})
        health = self.health(engine=Engine(program))
        self.assertEqual(health.problems()["engine"]["names"], ["libown.so.1"])
        health.remember("engine")
        self.assertEqual(health.problems(), {})
        with mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/opt/own/lib"}):  # the launcher's own, which the engine gets too unless its configuration removes it
            self.assertEqual(self.health(other=Engine(program)).problems(), {})
            self.assertEqual(self.health(other=Engine(program, env={"LD_LIBRARY_PATH": None})).problems()["other"]["names"], ["libown.so.1"])

    def test_no_other_variable_of_the_engine_reaches_what_looks_at_it(self):
        """The recorder that overgear loads into the engine of a profile (LD_PRELOAD) empties the file of its records in every program that starts with it: to look at the engine must not
        lose a profile that was made."""
        run = mock.Mock(side_effect=self.run_counted)
        own = {"LD_PRELOAD": "/opt/own/recorder.so", "KPROF_OUT": self.path("kept.records")}
        engine = Engine(self.linked_program(), self.environment("numpy"), [self.write("list", text="numpy\n")], env=own)
        self.assertEqual(system.Health(self.state, {"strata": engine}, self.root, run=run).problems(), {})
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertFalse(set(own) & set(call.kwargs.get("env") or os.environ), call)

    def test_a_program_that_is_a_script_is_not_asked(self):
        self.loader("\tlibgone.so.1 => not found")
        self.assertEqual(self.health(llama=Engine(self.script())).problems(), {})
        self.assertEqual(self.asked, [])

    def test_a_machine_with_no_ldd_and_a_loader_that_hangs_are_no_fault(self):
        for error in (FileNotFoundError("ldd"), subprocess.TimeoutExpired("ldd", system.ASK_TIMEOUT_S)):
            with self.subTest(error=error):
                run = mock.Mock(side_effect=error)
                self.assertEqual(system.Health(self.state, {"sdcpp": Engine(self.linked_program())}, self.root, run=run).problems(), {})
                self.assertEqual(run.call_count, 1)


class LookTest(SystemTest):
    def test_the_look_runs_once_while_nothing_changed(self):
        """The page asks every few seconds, for every model."""
        python = self.environment("numpy", "regex")
        strata = Engine(self.script(), python, [self.write("list", text="numpy\nregex\n")])
        health = self.health(strata=strata)
        for _ in range(100):
            self.assertEqual(health.problems(), {})
        self.assertEqual(self.asked, [python])
        os.makedirs(os.path.join(self.root, "var", "lib", "pacman", "local", "zstd-1.5.7-3"))  # a package of the system
        health.problems()
        self.assertEqual(self.asked, [python] * 2)
        self.install("idna")  # one of the environment
        health.problems()
        self.write("list", text="numpy\nregex\nidna\n")  # another list
        health.problems()
        self.assertEqual(self.asked, [python] * 4)
        self.assertEqual(self.health(strata=strata).problems(), {})  # another App of this process: overgear makes one for each arm
        self.assertEqual(self.asked, [python] * 4)
        os.remove(python)
        self.assertEqual(health.problems()["strata"]["part"], "python")

    def test_a_look_in_the_middle_of_an_update_is_made_again_when_the_update_ends(self):
        """pacman makes the folder of a package and then unpacks its files, for 11 s with one of ROCm's (hipblaslt, 2026-10-09): a library that is not found in between is there a moment later, and
        nothing but pacman's lock tells of it. An engine that starts would be refused until the launcher is started again."""
        lock = self.write("root", "var", "lib", "pacman", "db.lck")
        health = self.health(sdcpp=Engine(self.linked_program("\tlibamdhip64.so.7 => not found")))
        self.assertEqual(health.problems()["sdcpp"]["names"], ["libamdhip64.so.7"])
        self.loader("\tlibamdhip64.so.7 => /opt/rocm/lib/libamdhip64.so.7 (0x00007f)")
        os.remove(lock)
        self.assertEqual(health.problems(), {})

    def test_an_engine_that_is_not_there_is_not_looked_at(self):
        """It is not built, as before: only an engine that is there can have lost a part."""
        python, listed = self.environment(), self.write("list", text="numpy\n")
        locked = self.write("bin", "locked", mode=0o644)
        health = self.health(strata=Engine(os.path.join(self.dir, "gone"), python, [listed]), locked=Engine(locked, python, [listed]), empty=Engine("", None, []), base=EngineAdapter(),
                             comfyui=Engine(None, os.path.join(self.dir, "gone"), [os.path.join(self.dir, "gone", "requirements.txt")]))
        self.assertEqual((health.problems(), self.asked), ({}, []))

    def test_an_engine_with_no_program_of_its_own_is_there_when_its_checkout_is(self):
        """ComfyUI is a Python and a checkout: with the checkout there and the Python gone it has lost its environment, which its build script makes again."""
        listed = self.write("checkout", "requirements.txt", text="torch\n")
        self.assertEqual(self.health(comfyui=Engine(None, os.path.join(self.dir, "gone"), [listed])).problems()["comfyui"]["part"], "python")
        health = self.health(comfyui=Engine(None, self.environment(), [listed, os.path.join(self.dir, "gone")]))  # a node with no list of its own
        self.assertEqual(health.problems()["comfyui"]["part"], "python")
        self.install("torch")
        self.assertEqual(health.problems(), {})

    def test_every_engine_says_what_it_needs(self):
        loaded = config.load(env={}, file_path=os.path.join(self.dir, "none.json"))
        needs = {name: adapter.needs() for name, adapter in engines.from_config(loaded).items()}
        for name in ("strata", "strata_inkling", "strata_q4", "strata_nemochonk"):
            section = loaded[name]
            self.assertEqual(needs.pop(name.replace("_", "-")), {"program": section["exe"], "python": section["python"], "requirements": [os.path.join(section["root"], "terminal", "requirements.txt")]})
        for name, section in loaded["llama"].items():
            self.assertEqual(needs.pop(name), {"program": section["server_bin"], "python": None, "requirements": []})
        self.assertEqual(needs.pop("sdcpp"), {"program": loaded["sdcpp"]["server_bin"], "python": None, "requirements": []})
        root = loaded["comfyui"]["root"]
        self.assertEqual(needs.pop("comfyui"), {"program": None, "python": loaded["comfyui"]["python"],
                                                "requirements": [os.path.join(root, "requirements.txt"), os.path.join(root, "custom_nodes", "ComfyUI-GGUF", "requirements.txt")]})
        self.assertEqual(needs, {})
        self.assertEqual(EngineAdapter().needs(), {})


class SentenceTest(SystemTest):
    def test_the_sentences_are_these(self):
        python = {"part": "python", "names": [], "changed": ["Python da 3.14.7 a 3.15.0"]}
        packages, libraries = {**python, "part": "packages"}, {**python, "part": "libraries"}
        for whose, problem, text in (
                ("di Nano", python, "Il motore di Nano non parte dopo l'aggiornamento: manca il suo ambiente Python."),
                ("di Nano", {**python, "changed": []}, "Il motore di Nano non parte: manca il suo ambiente Python."),
                ("di Nano", {**packages, "names": ["numpy"]}, "Il motore di Nano non parte dopo l'aggiornamento: al suo ambiente Python manca il pacchetto numpy."),
                ("di Nano", {**packages, "names": ["numpy", "regex"]}, "Il motore di Nano non parte dopo l'aggiornamento: al suo ambiente Python mancano i pacchetti numpy e regex."),
                ("di Nano", {**packages, "names": list("abcde")}, "Il motore di Nano non parte dopo l'aggiornamento: al suo ambiente Python mancano i pacchetti a, b, c e altri 2."),
                ("di Nano", {**packages, "names": list("abcd")}, "Il motore di Nano non parte dopo l'aggiornamento: al suo ambiente Python mancano i pacchetti a, b, c e un altro."),
                ("llama-hip", {**libraries, "names": ["a.so"]}, "Il motore llama-hip non parte dopo l'aggiornamento: manca la libreria a.so."),
                ("llama-hip", {**libraries, "names": ["a", "b", "c"]}, "Il motore llama-hip non parte dopo l'aggiornamento: mancano le librerie a, b e c."),
                ("llama-hip", {**libraries, "names": list("abcd")}, "Il motore llama-hip non parte dopo l'aggiornamento: mancano le librerie a, b, c e un'altra."),
                ("llama-hip", {**libraries, "names": list("abcde"), "changed": []}, "Il motore llama-hip non parte: mancano le librerie a, b, c e altre 2.")):
            with self.subTest(text=text):
                self.assertEqual(system.sentence(whose, problem), text)
        for engine, models, whose in (("strata-q4", [], "strata-q4"), ("strata-q4", ["A"], "di A"), ("strata-q4", ["A", "B"], "di A e B"), ("strata-q4", ["A", "B", "C"], "di A, B e C"),
                                      ("strata-q4", ["A", "B", "C", "D"], "di A, B e altri 2 modelli"), ("comfyui", [], "delle immagini e dei filmati"), ("sdcpp", [], "dei filmati")):
            with self.subTest(whose=whose):
                self.assertEqual(system.whose(engine, models), whose)

    def test_the_kernel_is_news_until_an_engine_started_on_it(self):
        health = self.health(one=Engine(self.script("one")), two=Engine(self.script("two")))
        self.assertIsNone(health.kernel_news())  # no engine has ever started here: nothing is known to have worked
        health.remember("one")
        self.assertIsNone(health.kernel_news())
        self.update(**{**BEFORE, "kernel": "7.2.10-1-cachyos"})
        news = "Linux è passato da 7.2.9-2-cachyos a 7.2.10-1-cachyos. Se la scheda video si blocca, al riavvio scegli il sistema di prima nel menu di avvio, sotto «Snapshots»."
        self.assertEqual(health.kernel_news(), news)
        health.remember("two")
        self.assertIsNone(health.kernel_news())
        self.update(**BEFORE)  # the system of before, on which the other engine has started
        self.assertIsNone(health.kernel_news())
        for kernel in ("7.3.0-1-cachyos", "7.3.1-2-cachyos"):
            self.update(**{**BEFORE, "kernel": kernel})
            self.assertEqual(health.kernel_news(), news.replace("da 7.2.9-2-cachyos a 7.2.10-1-cachyos", "da 7.2.10-1-cachyos a " + kernel) + " Di questa versione è stato segnalato che blocca questa scheda.")
        self.update(**{**BEFORE, "kernel": "7.3.10-1-cachyos"})
        self.assertNotIn("segnalato", health.kernel_news())
        os.remove(os.path.join(self.root, "proc", "sys", "kernel", "osrelease"))
        self.assertIsNone(health.kernel_news())


if __name__ == "__main__":
    unittest.main()

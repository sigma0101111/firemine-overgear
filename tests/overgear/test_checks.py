"""overgear.checks: a command with an expected outcome, run against a variant.

A check here is a small Python or shell command, never a GPU one: the module only defines, validates and runs a check, and a later task
decides when a `gpu` check may run. The variant is a dict like the one `overgear.variants.build` writes to `VARIANT.json` (nothing is built:
the paths in it are only compared), and the lab root is a temporary directory (`XDG_CACHE_HOME`), so `variants.variant_dir` and the registry
of the launcher point at the test's own files."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from firemine import config as firemine_config, hardware
from firemine.registry import Registry
from overgear import arms, bumpfinal, checks, trees, variants


def python(code: str, *arguments: str) -> list[str]:
    return [sys.executable, "-c", code, *arguments]


def check(name: str = "probe", argv: list[str] | None = None, **fields) -> dict:
    return {"name": name, "argv": argv if argv is not None else python("pass"), **fields}


def alive(pid: int) -> bool:
    """Whether process `pid` still runs (a zombie, which nobody has waited for yet, has stopped)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as handle:
            return handle.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def blocks_sigterm(thread) -> bool:
    """Whether the thread (a started `threading.Thread`) blocks SIGTERM: a SIGTERM sent to the process is then never given to it (`SigBlk` of its
    `/proc/self/task/<tid>/status`)."""
    with open("/proc/self/task/%d/status" % thread.native_id, encoding="ascii") as handle:
        mask = next(line for line in handle if line.startswith("SigBlk:")).split()[1]
    return bool(int(mask, 16) & (1 << (signal.SIGTERM - 1)))


class ChecksBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.work = scratch.name
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.work, "cache")})
        patch.start()
        self.addCleanup(patch.stop)
        self.out_dir = os.path.join(self.work, "out")
        self.config = {"data_dir": os.path.join(self.work, "data"), "llama": firemine_config.defaults()["llama"]}

    def llama_variant(self) -> dict:
        return {"id": "v1", "family": "llama", "flavour": "vulkan", "tree": {"family": "llama", "dest": os.path.join(self.work, "tree")},
                "binaries": {"server_bin": os.path.join(self.work, "llama-build", "bin", "llama-server"), "test_backend_ops": None}}

    def strata_variant(self) -> dict:
        return {"id": "s2", "family": "strata", "flavour": None, "tree": {"family": "strata", "dest": os.path.join(self.work, "strata-tree")},
                "binaries": {"exe": os.path.join(self.work, "strata-build", "strata"),
                             "inkling_exe": os.path.join(self.work, "strata-build", "src", "inkling2", "strata-inkling")}}

    def run_check(self, spec: dict, variant: dict | None = None) -> dict:
        return checks.run(spec, variant or self.llama_variant(), self.config, self.out_dir)

    def run_check_with(self, spec: dict, **options) -> dict:
        return checks.run(spec, self.llama_variant(), self.config, self.out_dir, **options)

    def log_text(self, result: dict) -> str:
        with open(result["log"], encoding="utf-8") as handle:
            return handle.read()


class ValidateTest(unittest.TestCase):
    def test_validate_refuses_unknown_keys(self):
        with self.assertRaisesRegex(checks.CheckError, "'typo'"):
            checks.validate(check(typo=1))
        with self.assertRaisesRegex(checks.CheckError, "'exitt'"):
            checks.validate(check(expect={"exitt": 0}))
        with self.assertRaisesRegex(checks.CheckError, "'maximum'"):
            checks.validate(check(expect={"count": {"pattern": "x", "min": 1, "maximum": 2}}))
        self.assertTrue(issubclass(checks.CheckError, ValueError))

    def test_validate_fills_the_defaults_and_copies(self):
        given = check(env={"A": "1"})
        done = checks.validate(given)
        self.assertEqual(done, {"name": "probe", "argv": python("pass"), "gpu": False, "took_effect": False, "timeout_s": checks.DEFAULT_TIMEOUT_S,
                                "env": {"A": "1"}, "expect": {"exit": 0}})
        done["env"]["B"] = "2"
        done["argv"].append("x")
        self.assertEqual(given["env"], {"A": "1"})
        self.assertEqual(given["argv"], python("pass"))
        self.assertEqual(checks.validate(done), done)  # a validated check validates to itself

    def test_validate_keeps_what_the_check_names(self):
        full = check("full.1", gpu=True, took_effect=True, timeout_s=7, env={"K": "v"},
                     expect={"exit": 3, "stdout_matches": "ok", "count": {"pattern": "line", "min": 1, "max": 4}})
        self.assertEqual(checks.validate(full), full)
        only_max = checks.validate(check(expect={"count": {"pattern": "x", "max": 0}}))
        self.assertEqual(only_max["expect"], {"exit": 0, "count": {"pattern": "x", "max": 0}})

    def test_validate_names_the_bad_key(self):
        cases = [
            (check(name=None), "'name'"),
            (check(name="a/b"), "'name'"),
            (check(name=".hidden"), "'name'"),
            (check(name="has space"), "'name'"),
            (check(name=""), "'name'"),
            (check(argv=[]), "'argv'"),
            (check(argv="ls"), "'argv'"),
            (check(argv=["ls", 1]), "'argv'"),
            (check(argv=["", "x"]), "'argv'"),
            (check(argv=["ls", "a\0b"]), "'argv'"),
            (check(gpu=1), "'gpu'"),
            (check(took_effect="yes"), "'took_effect'"),
            (check(timeout_s=0), "'timeout_s'"),
            (check(timeout_s=1.5), "'timeout_s'"),
            (check(timeout_s=True), "'timeout_s'"),
            (check(env=["A=1"]), "'env'"),
            (check(env={"A": 1}), "'env'"),
            (check(env={"A=B": "1"}), "'env'"),
            (check(env={"": "1"}), "'env'"),
            (check(expect=3), "'expect'"),
            (check(expect={"exit": "0"}), "'expect.exit'"),
            (check(expect={"exit": True}), "'expect.exit'"),
            (check(expect={"stdout_matches": 4}), "'expect.stdout_matches'"),
            (check(expect={"stdout_matches": "("}), "'expect.stdout_matches'"),
            (check(expect={"count": "x"}), "'expect.count'"),
            (check(expect={"count": {"min": 1}}), "'expect.count.pattern'"),
            (check(expect={"count": {"pattern": "["}}), "'expect.count.pattern'"),
            (check(expect={"count": {"pattern": "x"}}), "'expect.count'"),  # neither bound: it would always pass
            (check(expect={"count": {"pattern": "x", "min": -1}}), "'expect.count.min'"),
            (check(expect={"count": {"pattern": "x", "max": 1.5}}), "'expect.count.max'"),
            (check(expect={"count": {"pattern": "x", "min": 3, "max": 2}}), "'expect.count'"),
        ]
        for bad, key in cases:
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(checks.CheckError, key):
                    checks.validate(bad)

    def test_base_exit_is_the_exit_code_a_took_effect_check_gives_on_the_base(self):
        named = check("proof", took_effect=True, base_exit=3)
        done = checks.validate(named)
        self.assertEqual(done["base_exit"], 3)
        self.assertEqual(checks.validate(done), done)  # a validated check validates to itself
        self.assertEqual(checks.validate(check("proof", took_effect=True, base_exit=0))["base_exit"], 0)  # 0 is a code too
        self.assertNotIn("base_exit", checks.validate(check("proof", took_effect=True)))  # absent stays absent: any failure on the base will do
        self.assertNotIn("base_exit", checks.validate(check("plain")))

    def test_base_exit_is_an_integer_and_only_for_a_took_effect_check(self):
        for bad, why in ((check(took_effect=True, base_exit="3"), "an integer"), (check(took_effect=True, base_exit=3.0), "an integer"),
                         (check(took_effect=True, base_exit=True), "an integer"), (check(took_effect=True, base_exit=None), "an integer"),
                         (check(base_exit=3), "only for a check with took_effect"), (check(took_effect=False, base_exit=3), "only for a check with took_effect")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(checks.CheckError, "key 'base_exit' .*%s" % why):
                    checks.validate(bad)

    def test_base_stdout_matches_is_the_proof_that_a_took_effect_check_measured_on_the_base(self):
        named = check("proof", took_effect=True, base_stdout_matches=r"^kernels/token: base [1-9]")
        done = checks.validate(named)
        self.assertEqual(done["base_stdout_matches"], r"^kernels/token: base [1-9]")
        self.assertEqual(checks.validate(done), done)
        self.assertNotIn("base_stdout_matches", checks.validate(check("proof", took_effect=True)))
        for bad, why in ((check(base_stdout_matches="x"), "only for a check with took_effect"), (check(took_effect=True, base_stdout_matches="("), "not a regular expression"),
                         (check(took_effect=True, base_stdout_matches=3), "must be a regular expression")):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(checks.CheckError, "key 'base_stdout_matches' .*%s" % why):
                    checks.validate(bad)

    def test_sources_are_paths_of_the_repository_to_show_the_driver(self):
        done = checks.validate(check("shown", sources=["engines/strata/bench/ktrace/ktrace.cpp", "scripts"]))
        self.assertEqual(done["sources"], ["engines/strata/bench/ktrace/ktrace.cpp", "scripts"])
        self.assertEqual(checks.validate(done), done)
        self.assertNotIn("sources", checks.validate(check("plain")))
        self.assertNotIn("sources", checks.validate(check("plain", sources=[])))
        for bad in ("a/b", ["/etc/passwd"], ["../x"], ["a/../b"], ["a//b"], ["a/./b"], [""], ["a", "a"], [3], ["a\0b"]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(checks.CheckError, "key 'sources'"):
                    checks.validate(check(sources=bad))

    def test_validate_refuses_a_check_that_is_not_a_dict(self):
        with self.assertRaises(checks.CheckError):
            checks.validate(["probe"])
        with self.assertRaisesRegex(checks.CheckError, "'name'"):
            checks.validate({"argv": ["true"]})
        with self.assertRaisesRegex(checks.CheckError, "'argv'"):
            checks.validate({"name": "probe"})

    def test_require_took_effect(self):
        message = "no check that can fail: name one with took_effect"
        with self.assertRaisesRegex(checks.CheckError, message):
            checks.require_took_effect([])
        with self.assertRaisesRegex(checks.CheckError, message):
            checks.require_took_effect([check("a"), check("b", took_effect=False)])
        checks.require_took_effect([check("a"), check("b", took_effect=True)])
        checks.require_took_effect([checks.validate(check("c", took_effect=True))])


class RunTest(ChecksBase):
    def test_placeholders_are_filled(self):
        dump = ("import json, os, sys; print(json.dumps({'argv': sys.argv[1:], 'env': os.environ.get('PROBE_DIR'), 'cwd': os.getcwd(), "
                "'inherited': os.environ.get('XDG_CACHE_HOME')}))")
        spec = check("fill", python(dump, "{tree}", "{build}", "{bin}", "{out}", "a{tree}b", "{unknown}", "{2}", "{tree"),
                     env={"PROBE_DIR": "{build}/x"})
        variant = self.llama_variant()
        result = self.run_check(spec, variant)
        self.assertTrue(result["passed"], result)
        seen = json.loads(self.log_text(result))
        directory = variants.variant_dir("v1")
        out = os.path.join(self.out_dir, "fill.out")
        self.assertEqual(seen["argv"], [variant["tree"]["dest"], os.path.join(directory, "build"), os.path.dirname(variant["binaries"]["server_bin"]),
                                        out, "a" + variant["tree"]["dest"] + "b", "{unknown}", "{2}", "{tree"])
        self.assertEqual(seen["env"], os.path.join(directory, "build") + "/x")
        self.assertEqual(seen["inherited"], os.environ["XDG_CACHE_HOME"])  # the environment is the caller's plus the check's
        self.assertEqual(seen["cwd"], out)
        self.assertTrue(os.path.isdir(out))
        self.assertEqual(result["log"], os.path.join(self.out_dir, "fill.log"))

    def test_repo_is_the_root_of_the_repository(self):
        dump = "import os, sys; print(sys.argv[1], os.environ['PROBE_REPO'], os.path.isfile(os.path.join(sys.argv[1], 'scripts', 'overgear')))"
        result = self.run_check(check("repo", python(dump, "{repo}"), env={"PROBE_REPO": "{repo}"}), {"id": "v1"})  # no tree or binary is needed
        self.assertTrue(result["passed"], result)
        self.assertEqual(self.log_text(result).split(), [trees.REPO_ROOT, trees.REPO_ROOT, "True"])
        self.assertTrue(os.path.isabs(trees.REPO_ROOT))

    def test_vulkan_device_is_the_launchers_selector_for_the_configured_gpu(self):
        gpus = [{"index": 0, "pci": "0000:03:00.0"}, {"index": 1, "pci": "0000:0b:00.0"}]
        dump = "import os, sys; print(sys.argv[1], os.environ['DRI_PRIME'])"
        spec = check("device", python(dump, "{vulkan_device}"), env={"DRI_PRIME": "{vulkan_device}"})
        with mock.patch.object(hardware, "gpus", return_value=gpus):
            result = self.run_check(spec, {"id": "v1"})  # no tree or binary is needed
            self.assertEqual(self.log_text(result).split(), ["pci-0000_03_00_0!"] * 2)  # the launcher's default GPU is 0
            self.config = {**self.config, "gpu": 1}
            result = self.run_check(spec, {"id": "v1"})
            self.assertEqual(self.log_text(result).split(), ["pci-0000_0b_00_0!"] * 2)  # `config["gpu"]` is the card the launcher runs on
            self.config = {**self.config, "gpu": 2}
            with self.assertRaisesRegex(checks.CheckError, r"\{vulkan_device\}.*GPU 2"):
                self.run_check(spec, {"id": "v1"})

    def test_a_check_of_a_llama_build_runs_with_the_variables_of_the_launchers_engine(self):
        """Every engine of llama.cpp computes on the card and on the queue that the launcher's configuration says, and a program that a check starts was on another queue (2026-12-29: copies at 8.8 GB/s and not 24)."""
        gpus = [{"index": 0, "pci": "0000:03:00.0"}, {"index": 1, "pci": "0000:0b:00.0"}]
        spec = check("env", python("import json, os; print(json.dumps([os.environ.get(name) for name in ('GGML_VK_ALLOW_GRAPHICS_QUEUE', 'DRI_PRIME', 'OWN')]))"), gpu=True, env={"OWN": "1"})

        def seen(family="llama", flavour="vulkan", **fields):
            return json.loads(self.log_text(self.run_check({**spec, **fields}, {**self.llama_variant(), "family": family, "flavour": flavour})))

        with mock.patch.object(hardware, "gpus", return_value=gpus), mock.patch.dict(os.environ, {"DRI_PRIME": "the caller's"}):
            for family in trees.LLAMA_FAMILIES:
                self.assertEqual(seen(family), ["1", "pci-0000_03_00_0!", "1"], family)
                self.assertEqual(seen(family, "hip"), [None, "the caller's", "1"], family)  # the HIP build's engine has neither
            self.assertEqual(seen(env={"DRI_PRIME": "{vulkan_device}", "GGML_VK_ALLOW_GRAPHICS_QUEUE": "0"}), ["0", "pci-0000_03_00_0!", None])  # what a check sets itself is what it runs with
            llama = self.config["llama"]
            self.config = {**self.config, "gpu": 1, "llama": {**llama, "llama-vulkan": {**llama["llama-vulkan"], "env": {"GGML_VK_ALLOW_GRAPHICS_QUEUE": None}}}}
            with mock.patch.dict(os.environ, {"GGML_VK_ALLOW_GRAPHICS_QUEUE": "1"}):
                self.assertEqual(seen(), [None, "pci-0000_0b_00_0!", "1"])  # the user's configuration, not the defaults
            self.assertEqual(json.loads(self.log_text(self.run_check(spec, self.strata_variant()))), [None, "the caller's", "1"])
        with mock.patch.object(hardware, "gpus", return_value=[]):  # nothing says which device `Vulkan0` is
            with self.assertRaisesRegex(checks.CheckError, "check env: no AMD GPU 1 on this machine"):
                seen()
            self.assertEqual(seen(gpu=False)[1:], [os.environ.get("DRI_PRIME"), "1"])
        with self.assertRaisesRegex(checks.CheckError, "no engine of llama.cpp for a llama/None build"):
            seen(flavour=None)

    def test_bin_is_the_directory_of_the_engines_executable(self):
        result = self.run_check(check("strata-bin", python("import sys; print(sys.argv[1])", "{bin}")), self.strata_variant())
        self.assertEqual(self.log_text(result).strip(), os.path.join(self.work, "strata-build"))

    def test_bin_of_a_llama_next_variant_is_the_directory_of_its_server(self):
        variant = dict(self.llama_variant(), family="llama-next", tree={"family": "llama-next", "dest": os.path.join(self.work, "tree")})
        result = self.run_check(check("next-bin", python("import sys; print(sys.argv[1])", "{bin}")), variant)
        self.assertEqual(self.log_text(result).strip(), os.path.join(self.work, "llama-build", "bin"))

    def test_a_placeholder_the_variant_cannot_fill_is_an_error(self):
        variant = self.llama_variant()
        del variant["binaries"]["server_bin"]
        with self.assertRaisesRegex(checks.CheckError, r"\{bin\}"):
            self.run_check(check(argv=python("pass", "{bin}")), variant)
        with self.assertRaisesRegex(checks.CheckError, r"\{bin\}"):
            self.run_check(check(env={"B": "{bin}"}), variant)
        no_tree = self.llama_variant()
        del no_tree["tree"]
        with self.assertRaisesRegex(checks.CheckError, r"\{tree\}"):
            self.run_check(check(argv=python("pass", "{tree}")), no_tree)
        bad_id = self.llama_variant()
        bad_id["id"] = "Not Valid"
        with self.assertRaisesRegex(checks.CheckError, r"\{build\}"):
            self.run_check(check(argv=python("pass", "{build}")), bad_id)
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "probe.log")))  # nothing ran
        # a check that uses no placeholder runs for any variant
        self.assertTrue(self.run_check(check(), {"id": "v1"})["passed"])

    def test_out_is_fresh_for_every_run(self):
        spec = check("fresh", python("import os, sys; print(sorted(os.listdir(sys.argv[1]))); open(os.path.join(sys.argv[1], 'x'), 'w').close()",
                                     "{out}"))
        first = self.run_check(spec)
        second = self.run_check(spec)
        self.assertEqual(self.log_text(first).strip(), "[]")
        self.assertEqual(self.log_text(second).strip(), "[]")
        self.assertEqual(sorted(os.listdir(self.out_dir)), ["fresh.log", "fresh.out"])

    def test_exit_and_regex_decide(self):
        talk = "import sys; print('alpha 12'); print('omega', file=sys.stderr); sys.exit(%d)"
        result = self.run_check(check("ok", python(talk % 0)))
        self.assertEqual((result["passed"], result["exit"], result["why"]), (True, 0, None))
        self.assertGreaterEqual(result["seconds"], 0)
        self.assertEqual(sorted(self.log_text(result).split()), ["12", "alpha", "omega"])  # stdout and stderr share the log

        wrong = self.run_check(check("wrong-exit", python(talk % 3)))
        self.assertEqual((wrong["passed"], wrong["exit"]), (False, 3))
        self.assertIn("exited 3", wrong["why"])
        self.assertIn("expected 0", wrong["why"])

        expected = self.run_check(check("exit-three", python(talk % 3), expect={"exit": 3}))
        self.assertEqual((expected["passed"], expected["exit"], expected["why"]), (True, 3, None))

        match = self.run_check(check("match", python(talk % 0), expect={"stdout_matches": r"^alpha \d+$"}))
        self.assertTrue(match["passed"], match)
        on_stderr = self.run_check(check("stderr-match", python(talk % 0), expect={"stdout_matches": "omega"}))
        self.assertTrue(on_stderr["passed"], on_stderr)
        none = self.run_check(check("no-match", python(talk % 0), expect={"stdout_matches": "beta"}))
        self.assertFalse(none["passed"])
        self.assertEqual(none["exit"], 0)
        self.assertIn("stdout_matches", none["why"])
        self.assertIn("beta", none["why"])
        both = self.run_check(check("both", python(talk % 2), expect={"exit": 0, "stdout_matches": "beta"}))
        self.assertFalse(both["passed"])
        self.assertIn("exited 2", both["why"])
        self.assertIn("beta", both["why"])

    def test_count_min_and_max(self):
        lines = python("print('\\n'.join(['PASS a', 'FAIL b', 'PASS c', 'PASS d']))")

        def verdict(**count):
            return self.run_check(check("count", lines, expect={"count": {"pattern": r"^PASS", **count}}))

        self.assertTrue(verdict(min=3)["passed"])
        self.assertTrue(verdict(min=3, max=3)["passed"])
        self.assertTrue(verdict(max=3)["passed"])
        low = verdict(min=4)
        self.assertFalse(low["passed"])
        self.assertIn("3", low["why"])
        self.assertIn("at least 4", low["why"])
        high = verdict(max=2)
        self.assertFalse(high["passed"])
        self.assertIn("at most 2", high["why"])
        self.assertTrue(self.run_check(check("zero", lines, expect={"count": {"pattern": "ERROR", "max": 0}}))["passed"])
        zero = self.run_check(check("zero-min", lines, expect={"count": {"pattern": "ERROR", "min": 1}}))
        self.assertFalse(zero["passed"])
        self.assertIn("0", zero["why"])
        # a pattern with groups counts matches, not groups
        self.assertTrue(self.run_check(check("groups", lines, expect={"count": {"pattern": r"(PASS) (\w)", "min": 3, "max": 3}}))["passed"])

    def test_timeout_fails_the_check(self):
        started = time.monotonic()
        result = self.run_check(check("slow", python("import time; print('started', flush=True); time.sleep(60)"), timeout_s=1,
                                      expect={"stdout_matches": "started"}))
        self.assertLess(time.monotonic() - started, 30)
        self.assertEqual((result["passed"], result["exit"], result["why"]), (False, None, "timed out after 1 s"))
        self.assertGreaterEqual(result["seconds"], 1)
        self.assertEqual(self.log_text(result).strip(), "started")

    def started_child(self, shell: str, **fields) -> tuple[dict, int]:
        """Runs `sh -c <shell>` as a check; the shell writes the pid of the process it leaves behind to a file. Returns the result and that pid."""
        pids = os.path.join(self.work, "pids")
        result = self.run_check(check("group", ["sh", "-c", shell.replace("PIDS", pids)], **fields))
        with open(pids, encoding="ascii") as handle:
            return result, int(handle.read())

    def test_a_timeout_stops_the_group_before_run_returns(self):
        result, child = self.started_child("sleep 60 & echo $! > PIDS; wait", timeout_s=1)
        self.assertEqual(result["why"], "timed out after 1 s")
        self.assertFalse(alive(child), "the sleep the check started is still running when run returned")

    def test_a_group_member_left_by_a_command_that_exited_is_stopped(self):
        result, child = self.started_child("sleep 60 & echo $! > PIDS", timeout_s=30)  # the shell exits 0 at once, the sleep stays
        self.assertEqual((result["passed"], result["exit"], result["why"]), (True, 0, None))
        self.assertLess(result["seconds"], 10)
        self.assertFalse(alive(child), "the sleep the check left behind is still running when run returned")

    def test_a_member_that_ignores_sigterm_is_killed_after_the_grace(self):
        grace = mock.patch.object(arms, "KILL_GRACE_S", 0.3)
        grace.start()
        self.addCleanup(grace.stop)
        started = time.monotonic()
        result, child = self.started_child("trap '' TERM; sleep 60 & echo $! > PIDS; wait", timeout_s=1)
        self.assertEqual(result["why"], "timed out after 1 s")
        self.assertLess(time.monotonic() - started, 20)
        deadline = time.monotonic() + 5  # SIGKILL is delivered at once, the kernel takes a moment to finish the process
        while alive(child) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(alive(child), "a member that ignores SIGTERM survived")

    def test_an_interrupt_stops_the_group_and_goes_on(self):
        def interrupt(*_):
            raise KeyboardInterrupt

        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, interrupt))
        self.addCleanup(signal.setitimer, signal.ITIMER_REAL, 0)
        signal.setitimer(signal.ITIMER_REAL, 0.5)
        pids = os.path.join(self.work, "pids")
        with self.assertRaises(KeyboardInterrupt):
            self.run_check(check("group", ["sh", "-c", f"sleep 60 & echo $! > {pids}; wait"], timeout_s=60))
        signal.setitimer(signal.ITIMER_REAL, 0)
        with open(pids, encoding="ascii") as handle:
            child = int(handle.read())
        self.assertFalse(alive(child), "the sleep the check started is still running after the interrupt")

    def test_a_command_that_cannot_start_fails_the_check(self):
        result = self.run_check(check("missing", [os.path.join(self.work, "no-such-binary"), "x"]))
        self.assertEqual((result["passed"], result["exit"]), (False, None))
        self.assertIn("cannot run", result["why"])
        self.assertIn("no-such-binary", result["why"])

    def test_on_start_is_told_the_group_of_the_command_while_it_runs(self):
        seen = []

        def on_start(pgid):
            seen.append((pgid, alive(pgid), os.getpgid(pgid)))  # the command runs, and leads a group of its own

        self.run_check_with(check("noted", python("import time; time.sleep(0.3)")), on_start=on_start)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0], (seen[0][0], True, seen[0][0]))
        self.assertNotEqual(seen[0][0], os.getpgrp())
        self.run_check_with(check("never", [os.path.join(self.work, "no-such-binary")]), on_start=lambda pgid: seen.append("started"))
        self.assertEqual(len(seen), 1)  # a command that cannot start is not announced

    def test_a_failing_on_start_still_stops_the_group(self):
        pids = os.path.join(self.work, "pids")

        def refuse(pgid):
            time.sleep(0.3)  # long enough for the shell to have started its child
            raise RuntimeError("the record could not be written")

        with self.assertRaisesRegex(RuntimeError, "could not be written"):
            self.run_check_with(check("group", ["sh", "-c", f"sleep 60 & echo $! > {pids}; wait"], timeout_s=60), on_start=refuse)
        with open(pids, encoding="ascii") as handle:
            child = int(handle.read())
        self.assertFalse(alive(child))

    def test_a_signal_is_a_failed_exit(self):
        result = self.run_check(check("killed", python("import os, signal; os.kill(os.getpid(), signal.SIGKILL)")))
        self.assertEqual((result["passed"], result["exit"]), (False, -9))

    def test_run_validates_the_check(self):
        with self.assertRaisesRegex(checks.CheckError, "'timeout_s'"):
            self.run_check(check(timeout_s=-1))
        self.assertFalse(os.path.exists(self.out_dir))

    def test_the_variants_gpu_flag_does_not_stop_a_check_here(self):
        # a later task decides when a gpu check may run; this module runs what it is given
        self.assertTrue(self.run_check(check("gpu", gpu=True))["passed"])


class MeasureTest(ChecksBase):
    """`measure_problem`: the check's own run on the unchanged base has to show the numbers it compares."""

    def test_a_check_that_names_nothing_to_show_is_never_a_problem(self):
        result = self.run_check(check("plain"))
        self.assertIsNone(checks.measure_problem(checks.validate(check("plain")), result))

    def test_the_output_of_the_base_run_must_match(self):
        spec = checks.validate(check("count", python("import sys; print(sys.argv[1]); sys.exit(3)", "kernels/token: base 934.0, now 934.0"), took_effect=True,
                                     base_stdout_matches=r"^kernels/token: base [1-9][0-9.]*, now [1-9][0-9.]*$"))
        result = self.run_check(spec)
        self.assertEqual(result["exit"], 3)
        self.assertIsNone(checks.measure_problem(spec, result))
        guard = checks.validate(check("count", python("import sys; print(sys.argv[1]); sys.exit(3)", "the base and the variant are one build"), took_effect=True,
                                      base_stdout_matches=r"^kernels/token: base [1-9]"))
        problem = checks.measure_problem(guard, self.run_check(guard))
        self.assertIn("check count did not measure on the base", problem)
        self.assertIn(r"^kernels/token: base [1-9]", problem)
        self.assertIn(os.path.join(self.out_dir, "count.log"), problem)

    def test_the_value_the_check_measured_on_the_base_is_what_base_value_captures_of_its_output(self):
        spec = checks.validate(check("count", python("import sys; print(sys.argv[1]); sys.exit(3)", "kernels/token: base 934.0, now 934.0"), took_effect=True,
                                     base_stdout_matches=r"^kernels/token: base [1-9]", base_value=r"^kernels/token: base ([0-9.]+),"))
        self.assertEqual(spec["base_value"], r"^kernels/token: base ([0-9.]+),")
        result = self.run_check(spec)
        self.assertEqual(checks.base_value_of(spec, result), "934.0")
        self.assertIsNone(checks.base_value_of(checks.validate(check("plain")), result))  # a check that names none has none
        silent = self.run_check(checks.validate(check("count", python("print('the base and the variant are one build')"), took_effect=True, base_value=r"^kernels/token: base ([0-9.]+),")))
        self.assertIsNone(checks.base_value_of(spec, silent))  # what it printed has no such line
        self.assertIsNone(checks.base_value_of(spec, {"log": None}))
        self.assertIsNone(checks.base_value_of(spec, {"log": os.path.join(self.work, "missing.log")}))

    def test_a_run_with_no_log_shows_nothing(self):
        spec = checks.validate(check("count", took_effect=True, base_stdout_matches="x"))
        self.assertIn("has no log of its run on the base", checks.measure_problem(spec, {"log": None}))
        self.assertIn("has no log of its run on the base", checks.measure_problem(spec, {"log": os.path.join(self.work, "missing.log")}))


class BaseValueTest(ChecksBase):
    """`base_value`: a check that measures the base (the launch count of the unchanged engine) is given the value that its run on the base printed, instead of measuring it again for
    every attempt: the environment variable `OVERGEAR_BASE_VALUE` of the run on the variant, and of no other run."""

    ECHO = python("import os; print('value', os.environ.get('OVERGEAR_BASE_VALUE', 'none'))")

    def test_the_run_on_the_variant_is_given_the_value_and_a_run_that_is_given_none_has_none_even_when_the_caller_has_one(self):
        with mock.patch.dict(os.environ, {"OVERGEAR_BASE_VALUE": "from the caller"}):
            first = self.log_text(self.run_check_with(check("echo", self.ECHO))).strip()  # (both runs write the one log: read it between them)
            given = self.log_text(self.run_check_with(check("echo", self.ECHO), base_value="934.0")).strip()
        self.assertEqual((first, given), ("value none", "value 934.0"))

    def test_the_key_needs_a_check_that_took_effect_and_a_regular_expression_with_one_group(self):
        good = dict(took_effect=True, base_value=r"^base ([0-9.]+)")
        self.assertEqual(checks.validate(check(**good))["base_value"], r"^base ([0-9.]+)")
        for label, fields, why in (("not took_effect", dict(base_value=r"(x)"), "'base_value'.*only for a check with took_effect"),
                                   ("no group", dict(took_effect=True, base_value=r"x"), "'base_value'.*exactly one group"),
                                   ("two groups", dict(took_effect=True, base_value=r"(x)(y)"), "'base_value'.*exactly one group"),
                                   ("not a regex", dict(took_effect=True, base_value=r"(x"), "'base_value'.*regular expression"),
                                   ("not text", dict(took_effect=True, base_value=3), "'base_value'.*regular expression")):
            with self.subTest(label), self.assertRaisesRegex(checks.CheckError, why):
                checks.validate(check(**fields))


class ChangePlaceholderTest(ChecksBase):
    """`{diff}`, `{kernels}` and `{base_tree}`: what a check that holds the change to account is given."""

    def setUp(self):
        super().setUp()
        self.job = os.path.join(self.work, "job")
        self.tree = os.path.join(self.job, "tree")
        os.makedirs(self.tree)
        for command in (["init", "-q"], ["config", "user.name", "t"], ["config", "user.email", "t@localhost"]):
            subprocess.run(["git", "-C", self.tree, *command], check=True)
        with open(os.path.join(self.tree, "a.cu"), "w", encoding="utf-8") as handle:
            handle.write("int one;\n")
        subprocess.run(["git", "-C", self.tree, "add", "-A"], check=True)
        subprocess.run(["git", "-C", self.tree, "commit", "-q", "-m", "base"], check=True)
        self.base_commit = subprocess.run(["git", "-C", self.tree, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def variant(self) -> dict:
        return {"id": "c1", "family": "strata-q4", "tree": {"family": "strata-q4", "dest": self.tree, "base_commit": self.base_commit},
                "binaries": {"exe": os.path.join(self.job, "variant", "build", "strata")}}

    def dump(self) -> dict:
        spec = check("change", python("import json, sys; print(json.dumps([open(path).read() for path in sys.argv[1:]]))", "{diff}", "{kernels}"))
        return json.loads(self.log_text(checks.run(spec, self.variant(), self.config, self.out_dir)))

    def test_the_diff_is_the_change_of_the_tree_against_its_base_and_empty_for_the_base_itself(self):
        self.assertEqual(self.dump(), ["", ""])
        with open(os.path.join(self.tree, "a.cu"), "w", encoding="utf-8") as handle:
            handle.write("int two;\n")
        with open(os.path.join(self.tree, "b.cu"), "w", encoding="utf-8") as handle:
            handle.write("int three;\n")
        diff, _kernels = self.dump()
        self.assertIn("diff --git a/a.cu b/a.cu", diff)
        self.assertIn("+int two;", diff)
        self.assertIn("diff --git a/b.cu b/b.cu", diff)  # a new file is in it
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, "change.out", "change.diff")))

    def test_the_kernels_are_the_lines_beside_the_tree(self):
        with open(os.path.join(self.job, checks.KERNELS_FILE), "w", encoding="utf-8") as handle:
            handle.write("router_top10\nbf16_gemv_fp32_mmvf_cols\n")
        self.assertEqual(self.dump()[1], "router_top10\nbf16_gemv_fp32_mmvf_cols\n")

    def test_a_tree_that_cannot_give_its_diff_is_an_error_before_anything_runs(self):
        variant = self.variant()
        variant["tree"]["dest"] = os.path.join(self.work, "no-tree")
        with self.assertRaisesRegex(checks.CheckError, r"\{diff\}: the variant's change cannot be read"):
            checks.run(check("change", python("pass", "{diff}")), variant, self.config, self.out_dir)
        no_tree = {"id": "v1"}
        with self.assertRaisesRegex(checks.CheckError, r"\{diff\}"):
            checks.run(check("change", python("pass", "{diff}")), no_tree, self.config, self.out_dir)
        with self.assertRaisesRegex(checks.CheckError, r"\{kernels\}"):
            checks.run(check("change", python("pass", "{kernels}")), no_tree, self.config, self.out_dir)

    def test_base_tree_is_the_base_variants_worktree(self):
        base = {"id": "base1", "family": "strata-q4", "tree": {"family": "strata-q4", "dest": os.path.join(self.work, "base-tree"), "base_commit": "0" * 40},
                "binaries": {"exe": os.path.join(self.work, "base-build", "strata")}}
        spec = check("base-tree", python("import sys; print(sys.argv[1])", "{base_tree}"))
        result = checks.run(spec, self.variant(), self.config, self.out_dir, base_variant=base)
        self.assertEqual(self.log_text(result).strip(), os.path.join(self.work, "base-tree"))
        with self.assertRaisesRegex(checks.CheckError, r"\{base_tree\}: no base variant was given"):
            checks.run(spec, self.variant(), self.config, self.out_dir)
        with self.assertRaisesRegex(checks.CheckError, r"\{base_tree\}: the base variant cannot give it"):
            checks.run(spec, self.variant(), self.config, self.out_dir, base_variant={"id": "x"})


class BaseBinTest(ChecksBase):
    """`{base_bin}`: the binary directory of the job's base variant, which `run` is given as `base_variant`."""

    def llama_base(self) -> dict:
        return {"id": "base1", "family": "llama", "flavour": "vulkan", "tree": {"family": "llama", "dest": os.path.join(self.work, "base-tree")},
                "binaries": {"server_bin": os.path.join(self.work, "base-build", "bin", "llama-server"), "test_backend_ops": None}}

    def strata_base(self) -> dict:
        return {"id": "base2", "family": "strata", "flavour": None, "tree": {"family": "strata", "dest": os.path.join(self.work, "strata-base-tree")},
                "binaries": {"exe": os.path.join(self.work, "strata-base-build", "strata"), "inkling_exe": None}}

    def test_base_bin_is_the_base_variant_and_bin_on_the_base(self):
        dump = "import os, sys; print(sys.argv[1]); print(sys.argv[2]); print(os.environ['BASE'])"
        spec = check("bases", python(dump, "{bin}", "{base_bin}"), env={"BASE": "{base_bin}/x"})
        variant, base = self.llama_variant(), self.llama_base()
        result = checks.run(spec, variant, self.config, self.out_dir, base_variant=base)
        self.assertTrue(result["passed"], result)
        self.assertEqual(self.log_text(result).split(), [os.path.join(self.work, "llama-build", "bin"), os.path.join(self.work, "base-build", "bin"),
                                                         os.path.join(self.work, "base-build", "bin") + "/x"])
        # in the precheck, the check runs on the base itself: the two are one directory
        result = checks.run(spec, base, self.config, self.out_dir, base_variant=base)
        self.assertEqual(self.log_text(result).split()[:2], [os.path.join(self.work, "base-build", "bin")] * 2)
        # a Strata base is its build directory, the one `{bin}` is
        strata, strata_base = self.strata_variant(), self.strata_base()
        result = checks.run(spec, strata, self.config, self.out_dir, base_variant=strata_base)
        self.assertEqual(self.log_text(result).split()[:2], [os.path.join(self.work, "strata-build"), os.path.join(self.work, "strata-base-build")])

    def test_a_check_that_names_no_base_bin_needs_no_base_variant(self):
        self.assertTrue(checks.run(check(), self.llama_variant(), self.config, self.out_dir)["passed"])
        self.assertTrue(checks.run(check(), self.llama_variant(), self.config, self.out_dir, base_variant=None)["passed"])

    def test_uses_base_bin_tells_a_check_that_names_it_in_its_argv_or_its_env(self):
        self.assertTrue(checks.uses_base_bin(check(argv=python("pass", "a{base_bin}b"))))
        self.assertTrue(checks.uses_base_bin(check(env={"B": "{base_bin}/x"})))
        self.assertFalse(checks.uses_base_bin(check(argv=python("pass", "{bin}", "{base_bin"), env={"B": "{build}"})))
        self.assertFalse(checks.uses_base_bin(check()))

    def test_a_base_variant_that_is_not_given_or_cannot_give_it_is_an_error(self):
        spec = check("nobase", python("pass", "{base_bin}"))
        with self.assertRaisesRegex(checks.CheckError, r"\{base_bin\}.*base variant"):
            checks.run(spec, self.llama_variant(), self.config, self.out_dir)
        with self.assertRaisesRegex(checks.CheckError, r"\{base_bin\}.*base variant"):
            checks.run(check("nobase", env={"B": "{base_bin}"}), self.llama_variant(), self.config, self.out_dir, base_variant=None)
        broken = self.llama_base()
        del broken["binaries"]["server_bin"]
        with self.assertRaisesRegex(checks.CheckError, r"\{base_bin\}.*base variant"):
            checks.run(spec, self.llama_variant(), self.config, self.out_dir, base_variant=broken)
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "nobase.log")))  # nothing ran

    def test_the_check_of_a_final_job_with_no_change_fails_on_the_base_and_passes_on_a_variant_built_apart(self):
        """`bumpfinal.NO_CHANGE_CHECK` (`differs`), which no scout table has any more: the variant's binary directory must differ from the base's. It is the one check that a job with no
        change can have and `code.new` accepts, and it proves that the variant was built apart from the base, which is all it can prove."""
        differs = checks.validate(bumpfinal.NO_CHANGE_CHECK)
        self.assertTrue(differs["took_effect"])
        base, changed, copy = self.llama_base(), self.llama_variant(), dict(self.llama_variant(), id="v2")
        copy["binaries"] = {"server_bin": os.path.join(self.work, "copy-build", "bin", "llama-server"), "test_backend_ops": None}
        for variant, text in ((base, "base\n"), (changed, "changed\n"), (copy, "base\n")):
            directory = os.path.dirname(variant["binaries"]["server_bin"])
            os.makedirs(directory, exist_ok=True)
            with open(os.path.join(directory, "llama-server"), "w", encoding="ascii") as handle:
                handle.write(text)
        on_base = checks.run(differs, base, self.config, self.out_dir, base_variant=base)
        self.assertEqual((on_base["passed"], on_base["exit"]), (False, 1), on_base)  # bin and base_bin are one directory: it fails, as a check that took effect must
        on_changed = checks.run(differs, changed, self.config, self.out_dir, base_variant=base)
        self.assertTrue(on_changed["passed"], on_changed)
        on_copy = checks.run(differs, copy, self.config, self.out_dir, base_variant=base)  # the same bytes in another directory: nothing changed
        self.assertFalse(on_copy["passed"], on_copy)


class ModelPlaceholderTest(ChecksBase):
    def register(self, model_id: str, path: str) -> None:
        with open(path, "w", encoding="ascii") as handle:
            handle.write("gguf")
        Registry(self.config["data_dir"]).add({"id": model_id, "name": model_id, "path": path, "files": [path]})

    def test_model_placeholder_reads_the_registry(self):
        first, second = os.path.join(self.work, "a.gguf"), os.path.join(self.work, "b.gguf")
        self.register("model-a", first)
        self.register("model-b", second)
        spec = check("model", python("import os, sys; print(sys.argv[1]); print(os.environ['M'])", "{model:model-a}", "x"),
                     env={"M": "{model:model-b}"})
        result = self.run_check(spec)
        self.assertTrue(result["passed"], result)
        self.assertEqual(self.log_text(result).split(), [first, second])

    def test_an_unknown_model_names_the_id(self):
        self.register("model-a", os.path.join(self.work, "a.gguf"))
        with self.assertRaisesRegex(checks.CheckError, "no-such-model"):
            self.run_check(check("model", python("pass", "{model:no-such-model}")))
        with self.assertRaisesRegex(checks.CheckError, "gone"):
            self.run_check(check("model", env={"M": "{model:gone}"}))
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "model.log")))

    def test_the_registry_is_needed_only_when_a_model_is_named(self):
        del self.config["data_dir"]  # a check without {model:...} never needs it
        self.assertTrue(self.run_check(check())["passed"])
        with self.assertRaisesRegex(checks.CheckError, "data_dir"):
            self.run_check(check(argv=python("pass", "{model:model-a}")))


if __name__ == "__main__":
    unittest.main()

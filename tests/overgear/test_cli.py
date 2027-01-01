from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from overgear import brain, cli, leftovers, paths, pause, powerlog, upgrade

REPO = Path(__file__).resolve().parents[2]


class PathsTest(unittest.TestCase):
    def test_roots_follow_xdg_cache(self):
        env = {"XDG_CACHE_HOME": "/x/cache", "HOME": "/h"}
        self.assertEqual(paths.campaign_root(env), "/x/cache/firemine/overgear")
        self.assertEqual(paths.gpu_lock_path(env), "/x/cache/firemine/gpu-gate/gpu.lock")

    def test_default_is_home_cache(self):
        self.assertEqual(paths.campaign_root({"HOME": "/h"}), "/h/.cache/firemine/overgear")

    def test_relative_xdg_cache_is_ignored(self):
        env = {"XDG_CACHE_HOME": "rel", "HOME": "/h"}
        self.assertEqual(paths.campaign_root(env), "/h/.cache/firemine/overgear")
        self.assertEqual(paths.gpu_lock_path(env), "/h/.cache/firemine/gpu-gate/gpu.lock")

    def test_empty_home_falls_back_to_the_user_home(self):
        home = os.path.expanduser("~")
        for env in ({"HOME": ""}, {}):
            with self.subTest(env=env):
                self.assertEqual(paths.campaign_root(env), os.path.join(home, ".cache", "firemine", "overgear"))

    def test_default_env_is_the_process_environment(self):
        patcher = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/p/cache"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.assertEqual(paths.campaign_root(), "/p/cache/firemine/overgear")
        self.assertEqual(paths.gpu_lock_path(), "/p/cache/firemine/gpu-gate/gpu.lock")


class CliTest(unittest.TestCase):
    def test_help_lists_commands(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            cli.main(["--help"])
        self.assertEqual(stop.exception.code, 0)
        self.assertIn("overgear", out.getvalue())

    def test_registered_command_runs_and_no_command_returns_2(self):
        calls = []

        def hello(args):
            calls.append(args.who)
            return 7

        def register(subparsers):
            parser = cli.add_command(subparsers, "hello", "say hello to someone", hello)
            parser.add_argument("who", nargs="?", default="world")

        module = types.ModuleType("overgear._fake_command")
        module.register = register
        sys.modules["overgear._fake_command"] = module
        self.addCleanup(sys.modules.pop, "overgear._fake_command", None)
        cli.MODULES.append("_fake_command")
        self.addCleanup(cli.MODULES.remove, "_fake_command")

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["--help"])
        self.assertIn("hello", out.getvalue())
        self.assertIn("say hello to someone", out.getvalue())

        self.assertEqual(cli.main(["hello", "ada"]), 7)
        self.assertEqual(calls, ["ada"])
        self.assertIn("hello", cli.COMMANDS)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main([]), 2)
        self.assertIn("usage: overgear", out.getvalue())

    def test_guarded_prints_the_named_errors_as_one_line_and_lets_the_others_through(self):
        def command(args):
            raise args.error

        guarded = cli.guarded(command, (KeyError, ValueError))
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(guarded(types.SimpleNamespace(error=ValueError("no such thing"))), 1)
        self.assertEqual(err.getvalue(), "overgear: no such thing\n")
        with self.assertRaises(RuntimeError):
            guarded(types.SimpleNamespace(error=RuntimeError("a bug")))
        self.assertEqual(cli.guarded(lambda args: 5, (ValueError,))(None), 5)

    def command(self, run):
        """A command named `hello` that does what `run(args)` does, and the module that registers it."""
        def register(subparsers):
            parser = cli.add_command(subparsers, "hello", "say hello", run)
            parser.add_argument("who", nargs="?", default="world")

        module = types.ModuleType("overgear._fake_command")
        module.register = register
        sys.modules["overgear._fake_command"] = module
        self.addCleanup(sys.modules.pop, "overgear._fake_command", None)
        cli.MODULES.append("_fake_command")
        self.addCleanup(cli.MODULES.remove, "_fake_command")

    def test_the_flag_before_the_command_is_the_word_of_a_person_that_the_jobs_it_starts_inherit(self):
        seen = []
        self.command(lambda args: seen.append(os.environ.get(powerlog.ENV_FLAG)) or 0)
        with mock.patch.dict(os.environ):
            os.environ.pop(powerlog.ENV_FLAG, None)
            self.assertEqual(cli.main(["hello"]), 0)
            self.assertEqual(cli.main(["--after-power-off", "hello"]), 0)
            self.assertEqual(os.environ.get(powerlog.ENV_FLAG), "1")
        self.assertEqual(seen, [None, "1"])

    def test_the_flag_is_in_the_help_and_is_not_an_option_of_a_command(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.main(["--help"])
        self.assertIn("--after-power-off", out.getvalue())
        self.command(lambda args: 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            cli.main(["hello", "--after-power-off"])  # after the command it is nobody's option: the word goes before it
        self.assertEqual(stop.exception.code, 2)

    def test_a_hold_that_was_refused_is_one_line_with_its_sentence_and_code_1_whatever_the_command(self):
        def refused(args):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way")

        self.command(refused)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(cli.main(["hello"]), 1)
        self.assertEqual(err.getvalue(), "overgear: the machine went off at 01:05 with this step under way\n")

    def hello(self) -> tuple:
        """(what the command `hello` returns, its stderr)."""
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            return cli.main(["hello"]), err.getvalue()

    def test_every_refusal_of_a_press_ends_in_italian(self):
        """The page shows the last line of a press that failed: what an error has for the user (`italian`), or where the words of a programmer are. At a terminal, and in a job that a press started, there is one line."""
        press, seen, raised = {"FIREMINE_PRESS_LOG": "/state/logs/overgear-press.log"}, [], []
        generic = "C'è stato un errore del programma: i dettagli sono in /state/logs/overgear-press.log.\n"
        errors = tuple(dict.fromkeys((*upgrade.ERRORS, upgrade.AnswerError, *leftovers.ERRORS, brain.BrainError, brain.BusyError, brain.UnknownModel)))
        says = {**dict.fromkeys((pause.PauseError, upgrade.AnswerError, leftovers.LeftoversError), ""), brain.BusyError: "overgear sta misurando: premi Ferma, o riprova quando ha finito.\n",
                brain.UnknownModel: "Non conosco questo modello.\n"}  # what the first three say is for him already

        def refuses(args):
            seen.append("FIREMINE_PRESS_LOG" in os.environ)
            raise raised[-1]

        self.command(cli.guarded(refuses, errors))
        for error in errors:
            raised.append(error("it went wrong"))
            with self.subTest(error.__name__):
                self.assertEqual(self.hello(), (1, "overgear: it went wrong\n"))
                with mock.patch.dict(os.environ, press):
                    self.assertEqual(self.hello(), (1, "overgear: it went wrong\n" + says.get(error, generic)))
        raised.append(RuntimeError("a bug"))  # what no command expects
        with self.assertRaisesRegex(RuntimeError, "a bug"):
            self.hello()
        with mock.patch.dict(os.environ, press):
            code, err = self.hello()
        self.assertEqual((code, err.splitlines(keepends=True)[-2:]), (1, ["RuntimeError: a bug\n", generic]))
        self.assertTrue(err.startswith("Traceback (most recent call last):\n"), err)
        self.assertEqual(set(seen), {False})  # a job that it starts is no press

    def test_a_hold_that_a_press_is_refused_ends_in_italian_too(self):
        def refused(args):
            raise powerlog.PowerOffError("the machine went off at 01:05 with this step under way")

        self.command(refused)
        with mock.patch.dict(os.environ, {"FIREMINE_PRESS_LOG": "/state/logs/overgear-press.log"}):
            self.assertEqual(self.hello(), (1, "overgear: the machine went off at 01:05 with this step under way\nC'è stato un errore del programma: i dettagli sono in /state/logs/overgear-press.log.\n"))

    def test_the_last_line_of_a_press_is_the_last_of_its_log(self):
        """One file takes both outputs of a press, and what a command says on the first of them is kept back until there is enough of it."""
        def refuses(args):
            print("file: /lab/upgrades/u1/UPGRADE.json")
            raise ValueError("it went wrong")

        self.command(cli.guarded(refuses, (ValueError,)))
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder, "overgear-press.log")
            with open(log, "a") as out, open(log, "a", buffering=1) as err, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), mock.patch.dict(os.environ, {"FIREMINE_PRESS_LOG": str(log)}):
                self.assertEqual(cli.main(["hello"]), 1)
            self.assertEqual(log.read_text().splitlines(), ["file: /lab/upgrades/u1/UPGRADE.json", "overgear: it went wrong", f"C'è stato un errore del programma: i dettagli sono in {log}."])

    def test_a_press_of_a_program_that_does_not_start_ends_in_italian_too(self):
        """One module that cannot be read stops every command, `pause` also."""
        with mock.patch.object(cli, "MODULES", ["no_such_module"]):
            with self.assertRaises(ImportError):
                self.hello()
            with mock.patch.dict(os.environ, {"FIREMINE_PRESS_LOG": "/state/logs/overgear-press.log"}):
                code, err = self.hello()
        self.assertEqual((code, err.splitlines()[-1]), (1, "C'è stato un errore del programma: i dettagli sono in /state/logs/overgear-press.log."))

    def test_unknown_command_exits_2(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as stop:
            cli.main(["frobnicate"])
        self.assertEqual(stop.exception.code, 2)


class WrapperTest(unittest.TestCase):
    def test_wrapper_runs_this_repository_not_the_callers_directory(self):
        with tempfile.TemporaryDirectory() as scratch:
            stub = Path(scratch, "overgear")
            stub.mkdir()
            (stub / "__init__.py").write_text("")
            (stub / "__main__.py").write_text("print('STUB')\n")
            (stub / "cli.py").write_text("def main(argv=None):\n    print('STUB')\n    return 0\n")
            done = subprocess.run(
                [str(REPO / "scripts" / "overgear"), "--help"],
                cwd=scratch, capture_output=True, text=True, timeout=60,
            )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("STUB", done.stdout)
        self.assertIn("usage: overgear", done.stdout)


if __name__ == "__main__":
    unittest.main()

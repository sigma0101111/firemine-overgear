"""Tests of the mode 2 hand-off: the brief, the executor (`exec`) and the driver's journal line (`note`).

The executor never starts here: `exec` takes its runner as an argument, and the commands are run with a runner that only records
what it was given. The one test of the real runner starts a Python one-liner. No GPU, no launcher, no Claude Code.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import socket
import sys
import tempfile
import unittest
from datetime import datetime
from unittest import mock

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import campaign, cli, handoff, launcher, repeats

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TASK = "Run the baseline of w2 on llama-vulkan and report the median."
# The registered id of the model that drives the step, and the campaign's own model: /m/a.gguf is registered as `a-q8`.
DRIVER = "drv-q8"
OWN = "a-q8"


def unused_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def slurp(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


class HandoffBase(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.cache_home = scratch.name
        self.root = os.path.join(scratch.name, "firemine", "overgear")
        self.c = campaign.Campaign.create(self.root, "/m/a.gguf", "Q8_0", 32768, slug="t1")
        # the launcher's configuration `exec` reads (never the user's own file): a registry that holds the campaign's model as OWN
        # and the driver as DRIVER, and a launcher address nobody answers at
        patch = mock.patch.dict(os.environ)  # the launcher's address and key come from the file below, never from this shell's FIREMINE_*
        patch.start()
        self.addCleanup(patch.stop)
        for name in [name for name in os.environ if name.startswith("FIREMINE_")]:
            del os.environ[name]
        os.environ["FIREMINE_NOTICES"] = "off"  # gone with the others above: a test shows no notice on the desktop
        self.config_file = os.path.join(scratch.name, "config.json")
        data_dir = os.path.join(scratch.name, "data")
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump({"data_dir": data_dir, "state_dir": os.path.join(scratch.name, "state"), "port": unused_port()}, stream)
        self.config = firemine_config.load(file_path=self.config_file)
        registry = Registry(self.config["data_dir"])
        for model_id, path in ((OWN, "/m/a.gguf"), (DRIVER, "/m/driver.gguf")):
            registry.add({"id": model_id, "name": model_id, "path": path, "files": [path]})

    def diario(self) -> str:
        return slurp(os.path.join(self.c.dir, "DIARIO.md"))

    def launcher_ready(self, model):
        """Make the launcher's status say that `model` is the ready one (None: nothing is ready); return the mock of the call."""
        patch = mock.patch.object(launcher, "ready_model", return_value=model)
        self.addCleanup(patch.stop)
        return patch.start()

    def assert_nothing_started(self, runner):
        self.assertEqual(runner.calls, [])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "exec")))
        self.assertNotIn(" exec\n", self.diario())

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self.cache_home, "FIREMINE_CONFIG": self.config_file}):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    code = cli.main(list(argv))
                except SystemExit as stop:
                    code = stop.code
        return code, out.getvalue(), err.getvalue()


class Recorder:
    """A runner for `exec` that records its arguments, writes a line into the log it is given, and returns `code`."""

    def __init__(self, code: int = 0):
        self.code = code
        self.calls = []

    def __call__(self, argv, stdout, cwd):
        self.calls.append({"argv": argv, "log": stdout.name, "cwd": cwd})
        stdout.write("executor output\n")
        return self.code


class BriefTest(HandoffBase):
    def test_the_brief_holds_the_dossier_the_next_command_the_task_and_the_three_docs(self):
        text = handoff.brief(self.c, TASK)
        self.assertIn(os.path.abspath(self.c.dir), text)
        self.assertIn(self.c.next_step(), text)
        self.assertIn("scripts/overgear intake t1", text)
        self.assertIn(TASK, text)
        for name in ("procedure/01-intake.md", "RULES.md", "PITFALLS.md"):
            self.assertIn(os.path.join(REPO, "overgear", "docs", name), text)

    def test_the_brief_gives_the_page_of_the_phase_and_the_index_when_none_is_left(self):
        for phase in campaign.PHASES:
            with self.subTest(phase):
                page = re.search(r"READ THESE FIRST \(absolute paths\)\n  (.*)\n      the steps of phase %s\n" % phase, handoff.brief(self.c, TASK))[1]
                self.assertTrue(os.path.isfile(page), page)
                self.assertRegex(page, r"/procedure/\d\d-%s\.md$" % phase)
            self.c.state["phases"][phase]["status"] = "done"
        self.assertIn(os.path.join(REPO, "overgear", "docs", "PROCEDURE.md"), handoff.brief(self.c, TASK))

    def test_the_brief_names_the_invariants_and_the_repository(self):
        text = handoff.brief(self.c, TASK)
        for wanted in ("/m/a.gguf", "Q8_0", "32768", REPO):
            self.assertIn(wanted, text)

    def test_the_brief_says_where_the_campaign_is(self):
        self.c.start_phase("intake")
        text = handoff.brief(self.c, TASK)
        self.assertIn("phase: intake (running)", text)
        self.assertIn('scripts/overgear decide t1 intake "<what you decided>"', text)
        self.assertIn("the steps of phase intake", text)

    def test_the_brief_follows_the_campaign_to_the_next_open_phase(self):
        self.c.skip("intake", "known")
        self.assertIn("phase: quality (pending)", handoff.brief(self.c, TASK))

    def test_the_brief_of_a_finished_campaign_says_so(self):
        for name in campaign.PHASES:
            self.c.skip(name, "x")
        text = handoff.brief(self.c, TASK)
        self.assertIn("phase: none", text)
        self.assertIn("campaign complete", text)

    def test_a_campaign_that_the_owner_stopped_has_no_brief_and_so_no_executor(self):
        """The brief tells the executor to run what `next` prints, and the executor's model takes the card that the user has just asked for."""
        os.makedirs(os.path.join(self.root, "lab"))
        with open(os.path.join(self.root, "lab", "PAUSED.json"), "w", encoding="utf-8") as handle:
            json.dump({"at": "2026-12-22T10:00:00+01:00", "works": [{"dossier": "t1", "argv": ["series", "run", "t1", "baseline"]}], "batches": []}, handle)
        said = "stopped by the user (overgear pause, 2026-12-22T10:00:00+01:00): start nothing and end here; it goes on when they press Continua"
        self.assertEqual(self.run_cli("brief", "t1", "--task", TASK), (1, "", "overgear: %s\n" % said))
        runner = Recorder()
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self.cache_home}), self.assertRaisesRegex(handoff.HandoffError, "^" + re.escape(said) + "$"):
            handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner)
        self.assert_nothing_started(runner)

    def test_the_brief_tells_how_to_run_gpu_commands_how_to_journal_and_to_stop(self):
        text = handoff.brief(self.c, TASK)
        self.assertIn("scripts/overgear run t1 -- <command...>", text)
        self.assertIn("scripts/overgear wait t1 <job>", text)
        self.assertIn("124", text)
        self.assertIn('scripts/overgear note t1 "<text>"', text)
        self.assertIn("Stop after the task", text)

    def test_the_brief_tells_a_job_that_the_owner_stopped_from_one_that_failed(self):
        text = " ".join(handoff.brief(self.c, TASK).split())
        self.assertIn("Exit code 143 means that somebody stopped the job: run `scripts/overgear next t1`, and when it says `stopped by the user`, start nothing and stop.", text)

    def test_the_brief_says_which_commands_start_their_own_job_and_that_wait_runs_in_the_foreground(self):
        """`profile`, `screen`, `numerics` and `duel`-style commands submit a job themselves: wrapped in `run` the outer job only starts the inner one and
        `wait` on it returns at once, so the executor would take the phase for finished."""
        text = " ".join(handoff.brief(self.c, TASK).split())
        self.assertIn("`baseline`, `profile`, `screen`, `confirm` and `numerics` start their own job and print its id: do not wrap them in `run`", text)
        self.assertIn("Run `wait` in the foreground (not in the background)", text)

    def test_the_brief_leaves_the_steps_marked_claude_and_the_templates_to_claude(self):
        text = " ".join(handoff.brief(self.c, TASK).split())
        self.assertIn('A step of the procedure marked "(Claude)"', text)
        self.assertIn("running a duel, `refusals`, `drafters-vocab` and `adopt`) is not yours", text)  # the jobs that hold the lock with no reservation, and the adoption
        self.assertIn("a command line with `<...>` in it that the task does not fill in", text)
        self.assertIn("write a note that names the step and stop", text)

    def test_the_default_task_does_not_say_to_run_a_template_as_it_is_printed(self):
        text = " ".join(handoff.brief(self.c, None).split())
        self.assertIn("a line with <...> in it is a template: if the task does not name the files, write a note and stop", text)

    def test_the_brief_says_which_commands_are_refused_to_the_executor_and_why_it_knows(self):
        text = " ".join(handoff.brief(self.c, TASK).split())
        self.assertIn("`new`, `decide`, `skip`, `reopen`, `drop-series`, `adopt`, `bump`, `fetch`, `mend`, `memfit`, `steps`, `arch new`, `arch run`, `arch land`, `upgrade`, `clean`, `pause`, `resume`, `brain set`, `clues close`, `clues land`, `clues undo`, `cookbook learn`, `review`, `night` and `ncnumerics --again` are Claude's calls and are refused to you "
                      "(OVERGEAR_EXECUTOR is set in your environment", text)

    def test_a_brief_without_a_task_says_so_and_still_names_the_next_command(self):
        text = handoff.brief(self.c, None)
        self.assertNotIn("None", text)
        self.assertIn("no task text", text)
        self.assertIn("scripts/overgear intake t1", text)
        self.assertEqual(text, handoff.brief(self.c, "  \n "))

    def test_a_multi_line_task_is_kept_as_written(self):
        task = "First line.\n  Indented second line.\n\nAfter a blank line."
        self.assertIn(task, handoff.brief(self.c, task))

    def test_the_brief_is_the_same_text_every_time_for_the_same_campaign(self):
        self.assertEqual(handoff.brief(self.c, TASK), handoff.brief(self.c, TASK))


class NoteTest(HandoffBase):
    def test_note_appends_a_driver_entry_to_the_journal(self):
        handoff.note(self.c, "w2 median 91.4 tok/s on llama-vulkan")
        self.assertRegex(self.diario(), r"(?m)^## \S+ driver\nw2 median 91\.4 tok/s on llama-vulkan\n$")

    def test_two_notes_are_two_entries_in_order(self):
        handoff.note(self.c, "first")
        handoff.note(self.c, "second")
        text = self.diario()
        self.assertEqual(text.count(" driver\n"), 2)
        self.assertLess(text.index("first"), text.index("second"))

    def test_an_empty_note_is_refused_and_writes_nothing(self):
        before = self.diario()
        for text in ("", "  \n"):
            with self.subTest(text=text), self.assertRaisesRegex(handoff.HandoffError, "note is empty"):
                handoff.note(self.c, text)
        self.assertEqual(self.diario(), before)


class ExecuteTest(HandoffBase):
    def setUp(self):
        super().setUp()
        seconds = iter(range(60))
        # a clock that moves on by one second at every reading, shared by the runs of one test
        self.clock = lambda: datetime(2026, 12, 6, 10, 15, next(seconds))

    def test_exec_builds_the_firemine_claude_command_from_the_brief(self):
        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner)
        self.assertEqual(len(runner.calls), 1)
        self.assertEqual(runner.calls[0]["argv"],
                         ["scripts/firemine", "claude", "--model", DRIVER, "--no-skip-permissions", "--", "--permission-mode=dontAsk",
                          "--allowedTools=Bash(scripts/overgear:*),Read", "-p", handoff.brief(self.c, TASK), "--max-turns", "40"])

    def test_exec_allows_overgear_and_reading_only_and_never_skips_the_permissions(self):
        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner)
        argv = runner.calls[0]["argv"]
        allowed = [word for word in argv if word.startswith("--allowedTools")]
        self.assertEqual(allowed, ["--allowedTools=Bash(scripts/overgear:*),Read"])  # one word: the list cannot swallow -p
        self.assertNotIn("--dangerously-skip-permissions", argv)
        self.assertIn("--no-skip-permissions", argv[:argv.index("--")])  # `firemine claude`'s own option, before what goes to claude
        # what is not pre-approved is refused, not left to Claude Code's default mode (`auto` lets its classifier approve commands)
        self.assertEqual([word for word in argv if word.startswith("--permission-mode")], ["--permission-mode=dontAsk"])
        self.assertGreater(argv.index("--permission-mode=dontAsk"), argv.index("--"))  # an option of claude, not of firemine claude
        self.assertIn("Run `wait` in the foreground", handoff.brief(self.c, TASK))

    def test_with_skip_permissions_configured_the_command_firemine_claude_runs_has_no_skip_flag(self):
        """`--allowedTools` only pre-approves: the restriction holds only when `firemine claude` does not add
        --dangerously-skip-permissions, as the user's `claude_code.skip_permissions` makes it do for any other run."""
        from firemine import cli as firemine_cli

        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner)
        args = firemine_cli.build_parser().parse_args(runner.calls[0]["argv"][1:])
        models = {DRIVER: {"limit": {"context": 1000}}}

        def fake_call(config, method, path, body=None):
            return 200, ({"entry": {"models": models}} if path == "/api/opencode" else {"engine": {"state": "stopped", "model_id": None}})

        def started(config, parsed):
            with mock.patch.object(firemine_cli, "call", fake_call), mock.patch.object(firemine_cli.os, "execvpe") as execute, \
                    contextlib.redirect_stderr(io.StringIO()):
                firemine_cli.cmd_claude(config, parsed)
            return execute.call_args.args[1]

        config = {"host": "127.0.0.1", "port": 8080, "api_key": None, "claude_code": {"bin": "/bin/echo", "skip_permissions": True}}
        argv = started(config, args)
        self.assertNotIn("--dangerously-skip-permissions", argv)
        rest = args.claude_args[1:]
        self.assertEqual(argv[-len(rest):], rest)  # what follows `--` reaches claude unchanged
        self.assertIn("--allowedTools=Bash(scripts/overgear:*),Read", argv)
        # the same configuration without the flag does skip, so the assertion above is the flag's doing
        plain = firemine_cli.build_parser().parse_args(["claude", "--model", DRIVER, "--", "-p", "hi"])
        self.assertIn("--dangerously-skip-permissions", started(config, plain))

    def test_exec_runs_from_the_repository_root_so_the_relative_script_path_resolves(self):
        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner)
        self.assertEqual(runner.calls[0]["cwd"], REPO)
        self.assertTrue(os.path.isfile(os.path.join(runner.calls[0]["cwd"], "scripts", "firemine")))

    def test_exec_takes_the_turn_budget_it_is_given(self):
        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 7, runner=runner)
        self.assertEqual(runner.calls[0]["argv"][-2:], ["--max-turns", "7"])

    def test_exec_returns_the_exit_code_of_the_executor(self):
        for code in (0, 3):
            with self.subTest(code=code):
                self.assertEqual(handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=Recorder(code), now=self.clock), code)

    def test_the_output_goes_to_a_log_named_by_the_time_in_the_exec_directory(self):
        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner, now=lambda: datetime(2026, 12, 6, 10, 15, 30))
        log = os.path.join(self.c.dir, "exec", "20261206-101530.log")
        self.assertEqual(runner.calls[0]["log"], log)
        self.assertEqual(slurp(log), "executor output\n")

    def test_two_runs_keep_two_logs(self):
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=Recorder(), now=self.clock)
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=Recorder(), now=self.clock)
        self.assertEqual(len(os.listdir(os.path.join(self.c.dir, "exec"))), 2)

    def test_a_log_that_exists_is_not_overwritten(self):
        now = lambda: datetime(2026, 12, 6, 10, 15, 30)  # noqa: E731
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=Recorder(), now=now)
        runner = Recorder()
        with self.assertRaisesRegex(handoff.HandoffError, "exists"):
            handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner, now=now)
        self.assertEqual(runner.calls, [])
        self.assertEqual(slurp(os.path.join(self.c.dir, "exec", "20261206-101530.log")), "executor output\n")

    def test_the_journal_records_the_start_and_the_end(self):
        handoff.execute(self.c, self.config, DRIVER, TASK, 12, runner=Recorder(3), now=lambda: datetime(2026, 12, 6, 10, 15, 30))
        text = self.diario()
        log = os.path.join(self.c.dir, "exec", "20261206-101530.log")
        self.assertRegex(text, r"(?m)^## \S+ exec\nstarted: driver drv-q8, at most 12 turns, log " + re.escape(log))
        self.assertRegex(text, r"(?m)^## \S+ exec\nended with exit code 3$")
        self.assertLess(text.index("started"), text.index("ended"))

    def test_an_executor_that_does_not_return_is_still_journaled(self):
        def interrupted(argv, stdout, cwd):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=interrupted)
        self.assertIn("ended without an exit code", self.diario())

    def test_an_executor_that_repeats_itself_is_told_in_the_journal(self):
        def repeating(argv, stdout, cwd):
            raise repeats.Repeats("Read", "Read {}", 5)

        with self.assertRaisesRegex(handoff.HandoffError, r"^the session of drv-q8 repeats itself and was stopped, the same call 5 times in a row: Read \{\}; "):
            handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=repeating)
        self.assertRegex(self.diario(), r"(?m)^La sessione di drv-q8 ha ripetuto 5 volte di fila la stessa azione \(Read \{\}\) ed è stata fermata\.$")

    def test_a_budget_below_one_turn_is_refused_before_anything_is_written(self):
        runner = Recorder()
        for turns in (0, -5):
            with self.subTest(turns=turns), self.assertRaisesRegex(handoff.HandoffError, "max-turns"):
                handoff.execute(self.c, self.config, DRIVER, TASK, turns, runner=runner)
        self.assertEqual(runner.calls, [])
        self.assertFalse(os.path.exists(os.path.join(self.c.dir, "exec")))

    def test_the_real_runner_writes_the_output_and_returns_the_exit_code(self):
        path = os.path.join(self.c.dir, "real.log")
        code = "import sys; print('out'); print('err', file=sys.stderr); sys.exit(5)"
        with open(path, "w", encoding="utf-8") as stdout:
            self.assertEqual(handoff.run_process([sys.executable, "-c", code], stdout, self.c.dir), 5)
        self.assertEqual(sorted(slurp(path).split()), ["err", "out"])

    def test_the_real_runner_puts_the_executor_variable_in_the_environment_of_the_run(self):
        """Every command and job of the executor inherits it, and the commands that only Claude gives refuse when they see it (`campaign.refuse_under_executor`)."""
        path = os.path.join(self.c.dir, "real.log")
        code = "import os; print(os.environ.get(%r), os.environ.get('PATH') == %r)" % (campaign.ENV_EXECUTOR, os.environ.get("PATH"))
        with mock.patch.dict(os.environ):
            os.environ.pop(campaign.ENV_EXECUTOR, None)
            with open(path, "w", encoding="utf-8") as stdout:
                self.assertEqual(handoff.run_process([sys.executable, "-c", code], stdout, self.c.dir), 0)
            self.assertNotIn(campaign.ENV_EXECUTOR, os.environ)  # this process is not made an executor by starting one
        self.assertEqual(slurp(path), "1 True\n")

    def test_a_decision_asked_by_the_process_the_runner_starts_is_refused_whatever_the_brief_said(self):
        """The executor may run `scripts/overgear`: `decide` through the real runner and the real command line is refused and changes nothing."""
        self.c.start_phase("intake")
        path = os.path.join(self.c.dir, "real.log")
        before = slurp(os.path.join(self.c.dir, "stato.json"))
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self.cache_home}):
            with open(path, "w", encoding="utf-8") as stdout:
                code = handoff.run_process([sys.executable, "-m", "overgear", "decide", "t1", "intake", "the executor decided"], stdout, REPO)
        self.assertEqual(code, 1)
        self.assertIn("overgear: decide is a call of Claude's: the executor of `exec` may not run it", slurp(path))
        self.assertEqual(slurp(os.path.join(self.c.dir, "stato.json")), before)
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": self.cache_home}):
            with open(path, "w", encoding="utf-8") as stdout:
                self.assertEqual(handoff.run_process([sys.executable, "-m", "overgear", "note", "t1", "a note is the executor's"], stdout, REPO), 0)

    def test_the_real_runner_gives_the_executor_no_input(self):
        path = os.path.join(self.c.dir, "real.log")
        code = "import sys; print(repr(sys.stdin.read()))"
        with open(path, "w", encoding="utf-8") as stdout:
            self.assertEqual(handoff.run_process([sys.executable, "-c", code], stdout, self.c.dir), 0)
        self.assertEqual(slurp(path), "''\n")


class DriverModelTest(HandoffBase):
    """The model that drives the executor: named, or the one ready at the launcher; never the campaign's own."""

    def test_a_model_that_is_given_drives_and_the_launcher_is_not_asked(self):
        ready = self.launcher_ready("other-q8")
        self.assertEqual(handoff.driver_model(self.c, self.config, DRIVER), DRIVER)
        ready.assert_not_called()

    def test_without_a_model_the_one_ready_at_the_launcher_drives(self):
        ready = self.launcher_ready("ready-q8")
        self.assertEqual(handoff.driver_model(self.c, self.config, None), "ready-q8")
        ready.assert_called_once_with("http://127.0.0.1:%d" % self.config["port"], None)  # the launcher's address and API key of the config

    def test_the_api_key_of_the_launcher_is_given_to_the_status_call(self):
        ready = self.launcher_ready("ready-q8")
        handoff.driver_model(self.c, {**self.config, "api_key": "sesame"}, None)
        self.assertEqual(ready.call_args.args[1], "sesame")

    def test_with_no_model_ready_it_refuses_and_says_what_to_pass(self):
        self.launcher_ready(None)
        with self.assertRaises(handoff.HandoffError) as caught:
            handoff.driver_model(self.c, self.config, None)
        self.assertEqual(str(caught.exception),
                         "no model is ready at the launcher: pass --model <id> (the local model that drives the step)")

    def test_with_the_launcher_unreachable_it_refuses_the_same_way(self):  # the real status call, at a port nobody listens on
        with self.assertRaises(handoff.HandoffError) as caught:
            handoff.driver_model(self.c, self.config, None)
        self.assertEqual(str(caught.exception), handoff.NO_DRIVER)

    def test_the_campaigns_own_model_cannot_drive_it_when_it_is_given(self):
        ready = self.launcher_ready("ready-q8")
        with self.assertRaisesRegex(handoff.HandoffError, r"--model, a-q8, is the model of this campaign \(/m/a\.gguf\): "
                                                          r"the measured model cannot drive its own campaign.*reservation would stop it"):
            handoff.driver_model(self.c, self.config, OWN)
        ready.assert_not_called()

    def test_the_campaigns_own_model_cannot_drive_it_when_it_is_the_ready_one(self):
        self.launcher_ready(OWN)
        with self.assertRaisesRegex(handoff.HandoffError, r"the model ready at the launcher, a-q8, is the model of this campaign.*"
                                                          r"cannot drive its own campaign"):
            handoff.driver_model(self.c, self.config, None)

    def test_the_own_model_is_found_by_its_file_not_by_the_path_as_it_was_typed(self):
        directory = os.path.join(self.cache_home, "models")
        os.makedirs(directory)
        real, link = os.path.join(directory, "real.gguf"), os.path.join(directory, "link.gguf")
        open(real, "w").close()
        os.symlink(real, link)
        Registry(self.config["data_dir"]).add({"id": "real-q8", "name": "real", "path": real, "files": [real]})
        linked = campaign.Campaign.create(self.root, link, "Q8_0", 32768, slug="t2")
        with self.assertRaisesRegex(handoff.HandoffError, "real-q8, is the model of this campaign"):
            handoff.driver_model(linked, self.config, "real-q8")
        self.assertEqual(handoff.driver_model(linked, self.config, DRIVER), DRIVER)

    def test_an_empty_model_is_refused_and_does_not_fall_back_to_the_ready_one(self):
        ready = self.launcher_ready("ready-q8")
        for text in ("", "  "):
            with self.subTest(text=text), self.assertRaisesRegex(handoff.HandoffError, "--model is empty"):
                handoff.driver_model(self.c, self.config, text)
        ready.assert_not_called()


class RefuseOwnDriverTest(HandoffBase):
    """A GPU command refuses the model that drives it: the driver is known by the `ANTHROPIC_MODEL` of its own environment (`firemine
    claude` puts the registered id there), and the ready model of the launcher is not asked."""

    def test_the_campaigns_own_id_is_refused_and_the_message_says_what_to_do(self):
        with self.assertRaisesRegex(handoff.HandoffError, r"the model that drives you \(a-q8\) is this campaign's own model: the GPU "
                                                          r"reservation would stop it\. Drive this campaign from another model "
                                                          r"\(scripts/overgear exec <slug> --model <id>\) or from Claude"):
            handoff.refuse_own_driver(self.c, self.config, {"ANTHROPIC_MODEL": OWN})

    def test_the_message_is_the_constant_with_the_id(self):
        with self.assertRaises(handoff.HandoffError) as caught:
            handoff.refuse_own_driver(self.c, self.config, {"ANTHROPIC_MODEL": OWN})
        self.assertEqual(str(caught.exception), handoff.OWN_DRIVER % OWN)

    def test_the_own_model_is_found_by_its_file_not_by_the_path_as_it_was_typed(self):
        directory = os.path.join(self.cache_home, "models")
        os.makedirs(directory)
        real, link = os.path.join(directory, "real.gguf"), os.path.join(directory, "link.gguf")
        open(real, "w").close()
        os.symlink(real, link)
        Registry(self.config["data_dir"]).add({"id": "real-q8", "name": "real", "path": real, "files": [real]})
        linked = campaign.Campaign.create(self.root, link, "Q8_0", 32768, slug="t2")
        with self.assertRaisesRegex(handoff.HandoffError, r"drives you \(real-q8\)"):
            handoff.refuse_own_driver(linked, self.config, {"ANTHROPIC_MODEL": "real-q8"})
        handoff.refuse_own_driver(linked, self.config, {"ANTHROPIC_MODEL": DRIVER})

    def test_another_driver_a_claude_model_and_no_driver_go_through(self):
        for env in ({"ANTHROPIC_MODEL": DRIVER}, {"ANTHROPIC_MODEL": "claude-opus"}, {"ANTHROPIC_MODEL": ""}, {}):
            with self.subTest(env=env):
                self.assertIsNone(handoff.refuse_own_driver(self.c, self.config, env))

    def test_the_launcher_is_not_asked(self):
        ready = self.launcher_ready(OWN)  # the model that is loaded says nothing about the one that drives
        handoff.refuse_own_driver(self.c, self.config, {"ANTHROPIC_MODEL": DRIVER})
        handoff.refuse_own_driver(self.c, self.config, {})
        ready.assert_not_called()


class RefuseOwnDriverFilesTest(HandoffBase):
    """The same refusal for plain files (a study that has no campaign, as `duel`): the driver is the `ANTHROPIC_MODEL` of the environment, and it is one
    of the files when it is the registered id of one of them. `refuse_own_driver` is this with the campaign's model."""

    def test_a_file_of_the_driver_is_refused_wherever_it_is_in_the_list_and_the_message_says_what_to_do(self):
        for paths in (["/m/a.gguf"], ["/m/other.gguf", "/m/a.gguf"], ["/m/a.gguf", "/m/other.gguf"]):
            with self.subTest(paths), self.assertRaises(handoff.HandoffError) as caught:
                handoff.refuse_own_driver_files(paths, self.config, {"ANTHROPIC_MODEL": OWN})
            self.assertEqual(str(caught.exception), handoff.OWN_DRIVER_FILES % OWN)
        self.assertRegex(handoff.OWN_DRIVER_FILES, r"^the model that drives you \(%s\) is one of the model files of this command: the GPU hold would stop it\. "
                                                  r"Run the command from another model or from Claude$")

    def test_the_file_is_found_by_its_real_path_not_by_the_path_as_it_was_typed(self):
        directory = os.path.join(self.cache_home, "models")
        os.makedirs(directory)
        real, link = os.path.join(directory, "real.gguf"), os.path.join(directory, "link.gguf")
        open(real, "w").close()
        os.symlink(real, link)
        Registry(self.config["data_dir"]).add({"id": "real-q8", "name": "real", "path": real, "files": [real]})
        with self.assertRaisesRegex(handoff.HandoffError, r"drives you \(real-q8\)"):
            handoff.refuse_own_driver_files(["/m/other.gguf", link], self.config, {"ANTHROPIC_MODEL": "real-q8"})

    def test_another_driver_a_claude_model_no_driver_and_no_file_go_through(self):
        for env in ({"ANTHROPIC_MODEL": DRIVER}, {"ANTHROPIC_MODEL": "claude-opus"}, {"ANTHROPIC_MODEL": ""}, {}):
            with self.subTest(env=env):
                self.assertIsNone(handoff.refuse_own_driver_files(["/m/a.gguf", "/m/other.gguf"], self.config, env))
        self.assertIsNone(handoff.refuse_own_driver_files([], self.config, {"ANTHROPIC_MODEL": OWN}))

    def test_the_campaigns_refusal_is_this_one_with_the_campaigns_model_and_its_own_message(self):
        env = {"ANTHROPIC_MODEL": OWN}
        with mock.patch.object(handoff, "refuse_own_driver_files") as files:
            handoff.refuse_own_driver(self.c, self.config, env)
        files.assert_called_once_with(["/m/a.gguf"], self.config, env, handoff.OWN_DRIVER)
        with self.assertRaises(handoff.HandoffError) as caught:  # and for real: the campaign's sentence, not the files'
            handoff.refuse_own_driver(self.c, self.config, env)
        self.assertEqual(str(caught.exception), handoff.OWN_DRIVER % OWN)


class ExecuteDriverTest(HandoffBase):
    """What `execute` does with the driver: it is in the command, in the journal and in what is said, and a refusal writes nothing."""

    def test_the_driver_is_in_the_command_before_the_double_dash_and_the_real_parser_reads_it_there(self):
        from firemine import cli as firemine_cli

        runner = Recorder()
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=runner)
        argv = runner.calls[0]["argv"]
        self.assertEqual(argv[:6], ["scripts/firemine", "claude", "--model", DRIVER, "--no-skip-permissions", "--"])
        parsed = firemine_cli.build_parser().parse_args(argv[1:])  # what `firemine claude` receives; nothing is started
        self.assertEqual((parsed.command, parsed.model, parsed.no_skip_permissions), ("claude", DRIVER, True))
        self.assertEqual(parsed.claude_args, argv[5:])
        self.assertEqual(parsed.claude_args[0], "--")

    def test_without_a_model_the_command_names_the_ready_one(self):
        self.launcher_ready("ready-q8")
        runner = Recorder()
        handoff.execute(self.c, self.config, None, TASK, 40, runner=runner)
        self.assertEqual(runner.calls[0]["argv"][2:4], ["--model", "ready-q8"])

    def test_the_journal_names_the_driver_the_ready_one_too(self):
        self.launcher_ready("ready-q8")
        handoff.execute(self.c, self.config, None, TASK, 12, runner=Recorder(), now=lambda: datetime(2026, 12, 6, 10, 15, 30))
        log = os.path.join(self.c.dir, "exec", "20261206-101530.log")
        self.assertRegex(self.diario(), r"(?m)^## \S+ exec\nstarted: driver ready-q8, at most 12 turns, log " + re.escape(log) + "$")

    def test_it_says_the_driver_before_the_log(self):
        said = []
        handoff.execute(self.c, self.config, DRIVER, TASK, 40, runner=Recorder(), now=lambda: datetime(2026, 12, 6, 10, 15, 30),
                        say=said.append)
        log = os.path.join(self.c.dir, "exec", "20261206-101530.log")
        self.assertEqual(said, ["exec t1: driver drv-q8", "exec t1: log " + log])

    def test_a_refused_driver_starts_nothing_and_writes_nothing(self):
        said = []
        for label, model, ready in (("nothing ready", None, None), ("own model given", OWN, "ready-q8"), ("own model ready", None, OWN)):
            with self.subTest(label), mock.patch.object(launcher, "ready_model", return_value=ready):
                runner = Recorder()
                with self.assertRaises(handoff.HandoffError):
                    handoff.execute(self.c, self.config, model, TASK, 40, runner=runner, say=said.append)
                self.assert_nothing_started(runner)
        self.assertEqual(said, [])

    def test_the_turn_budget_is_checked_before_the_launcher_is_asked(self):
        ready = self.launcher_ready(None)
        with self.assertRaisesRegex(handoff.HandoffError, "max-turns"):
            handoff.execute(self.c, self.config, None, TASK, 0, runner=Recorder())
        ready.assert_not_called()


class CommandLineTest(HandoffBase):
    def test_the_three_commands_are_registered(self):
        cli.build_parser()
        for name in ("brief", "note", "exec"):
            self.assertIn(name, cli.COMMANDS)

    def test_brief_prints_the_brief_and_the_task(self):
        code, out, err = self.run_cli("brief", "t1", "--task", TASK)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, handoff.brief(self.c, TASK) + "\n")
        self.assertIn(TASK, out)

    def test_brief_changes_nothing_in_the_dossier(self):
        before = (self.diario(), slurp(os.path.join(self.c.dir, "stato.json")))
        self.run_cli("brief", "t1", "--task", TASK)
        self.assertEqual((self.diario(), slurp(os.path.join(self.c.dir, "stato.json"))), before)

    def test_brief_of_a_missing_campaign_fails_cleanly(self):
        code, out, err = self.run_cli("brief", "nope")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: no campaign 'nope'")

    def test_note_joins_its_words_and_prints_the_next_command(self):
        code, out, err = self.run_cli("note", "t1", "w2", "median", "91.4")
        self.assertEqual((code, err), (0, ""))
        self.assertIn("noted", out)
        self.assertIn("next: scripts/overgear intake t1", out)
        self.assertRegex(self.diario(), r"(?m)^## \S+ driver\nw2 median 91\.4$")

    def test_an_empty_note_fails_with_a_message(self):
        code, out, err = self.run_cli("note", "t1", " ")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: note is empty")

    def test_exec_runs_the_executor_and_returns_its_exit_code(self):
        runner = Recorder(4)
        with mock.patch.object(handoff, "run_process", runner):
            code, out, err = self.run_cli("exec", "t1", "--model", DRIVER, "--task", TASK)
        self.assertEqual((code, err), (4, ""))
        argv = runner.calls[0]["argv"]
        self.assertEqual(argv[:9], ["scripts/firemine", "claude", "--model", DRIVER, "--no-skip-permissions", "--", handoff.EXECUTOR_MODE,
                                    handoff.EXECUTOR_TOOLS, "-p"])
        self.assertIn(TASK, argv[9])
        self.assertEqual(argv[10:], ["--max-turns", "40"])
        self.assertIn(runner.calls[0]["log"], out)
        self.assertIn("exit code 4", out)
        self.assertEqual(out.splitlines()[-1], "next: scripts/overgear intake t1")  # the executor is done: where the campaign is now

    def test_exec_without_a_model_runs_the_one_ready_at_the_launcher_and_says_so(self):
        self.launcher_ready("ready-q8")
        runner = Recorder()
        with mock.patch.object(handoff, "run_process", runner):
            code, out, err = self.run_cli("exec", "t1", "--task", TASK)
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(runner.calls[0]["argv"][:6], ["scripts/firemine", "claude", "--model", "ready-q8", "--no-skip-permissions", "--"])
        self.assertEqual(out.splitlines()[:2], ["exec t1: driver ready-q8", "exec t1: log " + runner.calls[0]["log"]])
        self.assertIn("started: driver ready-q8,", self.diario())

    def test_exec_with_no_model_given_and_none_ready_fails_with_what_to_pass(self):
        self.launcher_ready(None)
        runner = Recorder()
        with mock.patch.object(handoff, "run_process", runner):
            code, out, err = self.run_cli("exec", "t1", "--task", TASK)
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err.strip(), "overgear: " + handoff.NO_DRIVER)
        self.assert_nothing_started(runner)

    def test_exec_with_the_launcher_unreachable_fails_the_same_way(self):
        runner = Recorder()
        with mock.patch.object(handoff, "run_process", runner):
            code, out, err = self.run_cli("exec", "t1", "--task", TASK)
        self.assertEqual((code, out), (1, ""))
        self.assertEqual(err.strip(), "overgear: " + handoff.NO_DRIVER)
        self.assert_nothing_started(runner)

    def test_exec_refuses_the_campaigns_own_model_given_or_ready(self):
        for label, model_args, ready in (("given", ["--model", OWN], "other"), ("ready", [], OWN)):
            with self.subTest(label), mock.patch.object(launcher, "ready_model", return_value=ready):
                runner = Recorder()
                with mock.patch.object(handoff, "run_process", runner):
                    code, out, err = self.run_cli("exec", "t1", *model_args)
                self.assertEqual((code, out), (1, ""))
                self.assertRegex(err, r"^overgear: .*a-q8, is the model of this campaign .*cannot drive its own campaign")
                self.assert_nothing_started(runner)

    def test_exec_takes_max_turns(self):
        runner = Recorder()
        with mock.patch.object(handoff, "run_process", runner):
            self.assertEqual(self.run_cli("exec", "t1", "--model", DRIVER, "--max-turns", "9")[0], 0)
        self.assertEqual(runner.calls[0]["argv"][-2:], ["--max-turns", "9"])

    def test_exec_with_no_turns_fails_with_a_message(self):
        runner = Recorder()
        with mock.patch.object(handoff, "run_process", runner):
            code, out, err = self.run_cli("exec", "t1", "--model", DRIVER, "--max-turns", "0")
        self.assertEqual((code, out), (1, ""))
        self.assertRegex(err, r"^overgear: .*max-turns")
        self.assertEqual(runner.calls, [])


if __name__ == "__main__":
    unittest.main()

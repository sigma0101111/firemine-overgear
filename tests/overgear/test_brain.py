"""overgear.brain: the works check, the switch, the exams and the kinds that move, with a session that is a function.

The launcher is the fake one of test_batch.py; the configuration, the registry, the lab, the exams and the firemine repository are temporary. A session is a function that is given what the works check
would start, and that runs `scripts/overgear status` in its environment, in this process, as a model with a Bash tool does. No Claude Code, no model and no network: a session that a test did not
give is `scripts/firemine` of the temporary repository, which has none."""

from __future__ import annotations

import contextlib
import io
import json
import os
import signal
import unittest
from datetime import datetime, timedelta
from unittest import mock

from firemine import config as firemine_config
from firemine import supervisor
from firemine.registry import Registry
from overgear import batch, brain, cli, code, drivers, exams, fsio, gate, jobs, launcher, paths, powerlog, repeats
from overgear.campaign import ENV_EXECUTOR, ENV_JOB, ENV_WORKS_WORD, Campaign
from tests.launcher import fixtures

from .documents import flat, section
from .test_batch import CLAUDE
from .test_checks import alive
from .test_code import BRAIN
from .test_exams import OLD_TEXT, OTHER, ReportBase
from .test_launcher import refused_url
from .test_trees import PATCH_ONE, git, read, write

THIRD = "third-q4"  # a third registered model: an earlier brain, or one that somebody chooses meanwhile
WHOLE = "0123456789abcdef\nt1: intake pending\n"  # what a session says that made the output up


def reports(env: dict) -> str:
    """What `scripts/overgear status` prints in the environment of the session."""
    out = io.StringIO()
    with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out):
        cli.main(["status"])
    return "Here it is.\n" + out.getvalue()


class BrainBase(ReportBase):
    """`OTHER` is the model that is chosen, `BRAIN` the brain until then."""

    def setUp(self):
        super().setUp()
        for name in (ENV_JOB, ENV_EXECUTOR, ENV_WORKS_WORD):
            os.environ.pop(name, None)
        self.installed(THIRD)
        self.begun: list = []  # (argv, env, cwd) of every session of a works check
        self.naps: list = []
        self.submitted: list = []  # the words of every job that was started
        patcher = mock.patch.object(brain, "_sleep", self.naps.append)
        patcher.start()
        self.addCleanup(patcher.stop)

    # ---- the configuration

    def write_config(self, overgear: dict | None = None, **extra) -> None:
        """The configuration of the batch's tests with the section `overgear` as the test gives it, and none when it gives none: no session of these tests is of the driver `claude`, whose model a section would
        have to name."""
        super().write_config(**extra)
        now = json.loads(self.written())
        del now["overgear"]
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump({**now, **({} if overgear is None else {"overgear": overgear})}, stream)
        self.config = firemine_config.load(file_path=self.config_file)

    def configured(self, model=BRAIN, **overgear) -> None:
        """firemine's configuration with this brain (None: no brain) and this section `overgear`."""
        self.write_config(claude_code={"bin": CLAUDE, **({"model": model} if model else {})}, **({"overgear": overgear} if overgear else {}))

    def written(self) -> bytes:
        with open(self.config_file, "rb") as stream:
            return stream.read()

    def choose(self, model) -> None:
        """Somebody makes another registered model the brain, or none (None), and leaves the rest of the file."""
        now = json.loads(self.written())
        now["claude_code"].pop("model", None)
        now["claude_code"].update({"model": model} if model else {})
        with open(self.config_file, "w", encoding="utf-8") as stream:
            json.dump(now, stream)

    def chosen(self) -> tuple:
        """(the brain, the section `overgear`) of the file now."""
        now = json.loads(self.written())
        return now["claude_code"].get("model"), now.get("overgear")

    # ---- the commands

    def cli(self, *argv) -> tuple:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code_ = cli.main(list(argv))
            except SystemExit as stop:
                code_ = stop.code
        return code_, out.getvalue(), err.getvalue()

    def session(self, *answers):
        """The sessions of a works check, one for each of `answers`, and the last of them for any after it. An answer is what the session prints, or a function that is given its environment and
        returns that."""
        left = list(answers)

        def run(argv, env, cwd, log_path, timeout_s=None):
            self.begun.append((argv, env, cwd))
            answer = left.pop(0) if len(left) > 1 else left[0]
            with open(log_path, "w", encoding="utf-8") as stream:
                stream.write(answer(env) if callable(answer) else answer)
            return 0

        return run

    def brain_run(self, *answers, brain_id="r1", check=False) -> tuple:
        """(exit code, the lines printed) of `brain-run`, as the job of `brain set` or `brain check` runs it; the session reports what it is asked to when no answer is given."""
        with mock.patch.object(code, "_run_session", self.session(*answers or (reports,))):
            code_, out, err = self.cli("brain-run", brain_id, *(["--check"] if check else []))
        self.assertEqual(err, "")
        return code_, out.splitlines()

    def new_run(self, model=OTHER) -> str:
        return brain.new(model, self.config)

    # ---- the launcher's engine, as its status gives it from now on

    def engine_is(self, state, model=OTHER, **fields) -> None:
        self.engine.state = {"state": state, "model_id": model, "engine": "llama-vulkan", "error": None, "log_file": "/state/logs/llama-vulkan-%s.log" % model, **fields}

    def engine_ended(self, code=None, sent=None, serving=False, said="the last line that it wrote", kills=0) -> None:
        """The engine of OTHER ended with an exit code, or at a signal that the launcher did not send, while it loaded or once it was `serving`."""
        end = {"code": code, "signal": sent, "oom_kill": kills, "at": 0.0}
        self.engine_is("failed", error="llama-vulkan %s\n%s" % (supervisor.exit_reason(end, "while serving" if serving else "while loading"), said), exit=end, ready_at=1.0 if serving else None)

    @staticmethod
    def fails_as(act):
        """A session that fails while `act()` happens to the launcher's engine."""
        def answer(env):
            act()
            return "API Error\n"

        return answer

    @contextlib.contextmanager
    def batches(self, *modes):
        """The jobs that are started meanwhile are batches, run in this process: the driver is the fake Claude Code in the next of `modes`, or the user pauses the batch as it begins ("paused")."""
        left = list(modes)

        def submit(dossier, argv):
            self.submitted.append(argv)
            self.assertEqual(exams.load_run(brain.load("r1")["exams_run"])["batch"], argv[2])  # where a pause looks for it
            mode = left.pop(0)
            if mode == "paused":
                batch.pause(argv[2])
            self.run_batch(argv[2], mode)
            return "j1"

        with mock.patch.object(jobs, "submit", submit), mock.patch.object(jobs, "announce"):
            yield

    def pause_file(self) -> str:
        return os.path.join(self.lab, "batches", "b1", "PAUSE")

    @contextlib.contextmanager
    def at_the_exams(self, act):
        """`act()` is done when the run comes to the exams."""
        real = exams.latest

        def latest(*args):
            act()
            return real(*args)

        with mock.patch.object(exams, "latest", latest):
            yield

    def graded(self, model=OTHER, left_out=(), **grades) -> None:
        """A finished run of exams of `model`, e1: `grades` says for each kind which of its exams it did. The exams are those of the catalog; `left_out` are exams that nobody verified."""
        for kind, each in grades.items():
            fields = {"kind": "port", "change": OLD_TEXT, "patches": [PATCH_ONE]} if kind == "port" else {}
            for n, good in enumerate(each, 1):
                exam_id = "%s-%d" % (kind, n)
                self.write_exam(self.port_data(exam_id) if kind == "port" else self.exam_data(exam_id))
                if good:
                    self.passed(exam_id, with_speed=False, **fields)
                else:
                    self.add(exam_id, "failed", [self.attempt("failed", "no change")], with_speed=False, **fields)
        digests = {exam["id"]: exams.exam_sha256(exam) for exam in exams.catalog()}
        for exam_id in left_out:
            self.write_exam(self.port_data(exam_id))
        self.finish(model=model, exam_sha256=digests, left_out={exam_id: "exam %s is not verified" % exam_id for exam_id in left_out})

    def job_file(self, directory: str, started: datetime | None = None, **fields) -> str:
        """The file of a job of the dossier `directory` that this very process is, so that it runs."""
        os.makedirs(os.path.join(directory, "jobs"), exist_ok=True)
        path = os.path.join(directory, "jobs", "j1.json")
        fsio.write_json(path, {"id": "j1", "argv": [], "pid": os.getpid(), "pid_start": gate.start_ticks(os.getpid()), "pgid": 0, "scope": None, "boot_id": powerlog.boot_id(), "state": "running",
                               "started": (started or datetime.now().astimezone()).isoformat(timespec="seconds"), "log": path[:-len("json")] + "log", "status": None, **fields})
        return path


class WorksCheckTest(BrainBase):
    def works(self, *answers) -> dict:
        return brain.works_check(OTHER, self.config, self.scratch, self.session(*answers), self.notes.append)

    def test_a_session_that_reports_the_word_passes(self):
        os.environ.update({ENV_JOB: "/jobs/j1.json", "ANTHROPIC_MODEL": BRAIN})
        held = []

        def answer(env):
            held.append((self.lock_is_free(), launcher.ready_model(self.fake.url, None)))
            return reports(env)

        found = self.works(answer)
        self.assertEqual((found["passed"], found["why"], found["log"], type(found["seconds"])), (True, None, os.path.join(self.scratch, "works-1.log"), float))
        [(argv, env, cwd)] = self.begun
        self.assertEqual(argv, ["scripts/firemine", "claude", "--model", OTHER, "--no-skip-permissions", "--", "--permission-mode=dontAsk", "--allowedTools=Bash(scripts/overgear status:*)",
                                "-p", brain.PROMPT, "--max-turns", "10"])
        self.assertEqual(brain.PROMPT, "Run `scripts/overgear status` with your Bash tool, once. Then answer with the whole output of the command, copied as it is, and nothing else.")
        self.assertEqual(cwd, self.repo)
        self.assertRegex(env[ENV_WORKS_WORD], "^[0-9a-f]{16}$")
        self.assertIn(env[ENV_WORKS_WORD], read(self.scratch, "works-1.log"))
        self.assertTrue(env[ENV_EXECUTOR])
        self.assertFalse({ENV_JOB, "ANTHROPIC_MODEL"} & set(env))  # the status of the session would be written into this job's file
        self.assertEqual(held, [(False, OTHER)])  # under the GPU lock, with the model loaded
        self.assertTrue(self.lock_is_free())
        again = self.works(reports)  # each session has a word and a log of its own
        self.assertEqual(os.path.basename(again["log"]), "works-2.log")
        self.assertNotEqual(self.begun[1][1][ENV_WORKS_WORD], env[ENV_WORKS_WORD])

    def test_a_made_up_word_does_not_pass(self):
        found = self.works(WHOLE)
        self.assertEqual((found["passed"], found["why"]), (False, "la sua risposta non riporta quello che il comando ha scritto"))
        self.assertEqual(len(self.begun), brain.WORKS_TRIES)

    def test_the_second_try_counts(self):
        self.assertTrue(self.works("no tool, sorry\n", reports)["passed"])

    def test_the_word_in_a_session_that_ends_badly_is_no_pass(self):
        def run(argv, env, cwd, log_path):
            with open(log_path, "w", encoding="utf-8") as stream:
                stream.write(reports(env))
            return 1

        found = brain.works_check(OTHER, self.config, self.scratch, run, self.notes.append)
        self.assertEqual((found["passed"], found["why"]), (False, "la sessione di prova è finita con un errore (codice 1)"))

    def test_a_session_that_repeats_itself_fails(self):
        found = brain.works_check(OTHER, self.config, self.scratch, mock.Mock(side_effect=repeats.Repeats("Bash", "Bash {}", 5)), self.notes.append)
        self.assertEqual((found["passed"], found["why"]), (False, "la sessione di prova ha ripetuto 5 volte di fila la stessa azione (Bash {})"))

    def test_a_session_past_its_time_is_stopped_and_fails(self):
        """With the runner of its own: the process that it began does not outlive it."""
        write(self.repo, "scripts/firemine", "#!/bin/sh\necho $$ >> \"%s\"\nexec sleep 3600\n" % os.path.join(self.scratch, "pids"))
        os.chmod(os.path.join(self.repo, "scripts", "firemine"), 0o755)
        with mock.patch.object(brain, "WORKS_TIMEOUT_S", 2.0):
            found = brain.works_check(OTHER, self.config, self.scratch, note=self.notes.append)
        self.assertFalse(found["passed"])
        self.assertRegex(found["why"], "^la sessione di prova non è finita in ")
        pids = [int(line) for line in read(self.scratch, "pids").split()]
        self.assertEqual([len(pids), *map(alive, pids)], [2, False, False])

    def test_a_model_that_does_not_load_fails_the_check(self):
        self.engine.refuse = (502, "launch_failed", "%s did not load: llama-vulkan exited with code 1 while loading" % OTHER)
        self.engine_ended(1, said="unknown model architecture: 'other'")
        found = self.works(reports)
        self.assertEqual((found["passed"], found["why"], self.begun), (False, "il suo motore non parte", []))
        said = read(self.scratch, "works-1.log")
        self.assertIn("other-q4 did not load: llama-vulkan exited with code 1 while loading", said)
        self.assertIn("\nunknown model architecture: 'other'\n", said)  # the engine's own last words, which the refusal does not have
        self.assertEqual(self.engine.asked("/v1/chat/completions"), ["/v1/chat/completions"])  # an engine that does not start is not started again

    def test_an_engine_that_ends_under_the_session_fails_it(self):
        """A crash is the model's doing: it is not made again as if somebody had taken the card, and the log that the user is given says how the engine ended."""
        crash = self.fails_as(lambda: self.engine_ended(3, serving=True, said="GGML_ASSERT(n > 0) failed"))
        starts_again = self.fails_as(lambda: self.engine_is("starting"))  # a request of the session, made after the crash, had the launcher start it
        for ends, words in ((crash, "API Error\n\nthe engine of other-q4 ended: llama-vulkan exited with code 3 while serving\nGGML_ASSERT(n > 0) failed\n"),
                            (starts_again, "API Error\n\nthe engine of other-q4 ended: it is starting again, and /state/logs/llama-vulkan-other-q4.log says how it ended\n")):
            with self.subTest(words=words):
                self.begun.clear()
                found = self.works(ends)
                self.assertEqual((found["passed"], found["why"], len(self.begun)), (False, "il suo motore si è chiuso durante la prova", brain.WORKS_TRIES))
                self.assertEqual(read(self.scratch, os.path.basename(found["log"])), words)
        self.assertTrue(self.works(crash, reports)["passed"])

    def test_a_session_that_lost_the_gpu_does_not_count(self):
        """The user's chat took the card, and the session talked to nobody: that says nothing of the model."""
        def lost(env):
            self.engine.state = {"state": "ready", "model_id": BRAIN, "engine": "strata-q4"}
            return "API Error\n"

        self.assertTrue(self.works(lost, "no tool, sorry\n", lost, lost, reports)["passed"])
        self.assertEqual(self.engine.asked("/v1/chat/completions"), ["/v1/chat/completions"] * 4)  # loaded again each time that it was gone
        self.begun.clear()
        with self.assertRaises(brain.BrainError) as caught:
            self.works(lost)
        self.assertEqual((len(self.begun), caught.exception.why), (4, "qualcos'altro ha usato la scheda video ogni volta"))
        self.assertTrue(self.lock_is_free())

    def test_a_session_whose_engine_was_stopped_does_not_count(self):
        """By the user's Ferma, a restart of the launcher (which then names no model) or a kill: that says nothing of the model either."""
        for stop in (lambda: self.engine_is("stopping"), lambda: self.engine_is("stopped"), lambda: self.engine_is("stopped", model=None), lambda: self.engine_ended(sent="SIGTERM", serving=True),
                     lambda: self.engine_ended(0, serving=True)):
            stop()
            with self.subTest(engine=self.engine.state):
                self.begun.clear()
                self.notes.clear()
                self.assertTrue(self.works(self.fails_as(stop), reports)["passed"])
                self.assertEqual((len(self.begun), self.notes), (2, ["Il suo motore è stato fermato: rifaccio la prova."]))
                with self.assertRaises(brain.BrainError) as caught:
                    self.works(self.fails_as(stop))
                self.assertEqual((len(self.begun), caught.exception.why), (2 + 4, "il suo motore è stato fermato ogni volta"))

    def test_a_session_after_which_the_launcher_is_gone_does_not_count(self):
        """A restart leaves it so for some seconds."""
        real, gone = launcher._engine_status, []
        with mock.patch.object(launcher, "_engine_status", lambda *args: None if gone and gone.pop() else real(*args)):
            self.assertTrue(self.works(self.fails_as(lambda: gone.append(True)), reports)["passed"])
        self.assertEqual((len(self.begun), self.notes), (2, ["Il launcher si è fermato: rifaccio la prova."]))

    def test_an_engine_that_somebody_told_to_stop_is_known_from_the_status(self):
        """The launcher's own answer to that (`Supervisor.told_to_stop`) is not in its status: both, of real processes."""
        from tests.launcher import helpers  # here, for this test alone: a process that has it holds one of the machine's few blocks of test ports to its end

        directory = os.path.join(self.scratch, "engine")
        os.makedirs(directory)
        engine = supervisor.Supervisor(os.path.join(directory, "state"), start_timeout_s=helpers.patient(20), stop_grace_s=2, poll_interval_s=0.1)
        self.addCleanup(engine.stop, wait=True)
        model = helpers.llama_model(directory)

        def ended(*fake_args, sent=None, serving=False, script=None) -> tuple:
            """(what the launcher says, what its status is read as) of an engine that ended at the signal `sent` of somebody else, or by itself."""
            adapter = helpers.llama_adapter(directory, *fake_args)
            if script:
                write(directory, "fake.sh", read(directory, os.path.basename(adapter.server_bin)))
                write(directory, os.path.basename(adapter.server_bin), "#!/bin/sh\n%s\n" % script.replace("FAKE", "sh '%s' \"$@\"" % os.path.join(directory, "fake.sh")))
            engine.start(adapter, model, {})
            if sent:
                self.assertTrue(engine.wait_for(("ready",), helpers.patient(15)) if serving else helpers.wait_until(lambda: any("loading the model" in line for line in engine.logs())))
                os.kill(engine.status()["pid"], sent)
            self.assertTrue(engine.wait_for(("failed",), helpers.patient(15)), engine.status())
            return engine.told_to_stop(), brain._told_to_stop(engine.status())

        slow = ("--fake-load-s", "30")
        self.assertEqual(ended(*slow, sent=signal.SIGTERM), (True, True))
        self.assertEqual(ended(sent=signal.SIGTERM, serving=True), (True, True))
        self.assertEqual(ended(sent=signal.SIGTERM, serving=True, script="trap 'exit 0' TERM; FAKE & wait"), (True, True))  # as a real one ends once it is loaded
        self.assertEqual(ended(script="exit 0"), (False, False))  # it never served
        self.assertEqual(ended(*slow, sent=signal.SIGKILL), (False, False))
        self.assertEqual(ended(*slow, "--fake-die-after-s", "0.2"), (False, False))
        engine.start_timeout_s = 1.0  # the SIGTERM is the launcher's own: a start that was too slow
        self.assertEqual(ended(*slow), (False, False))

    def test_without_claude_code_nothing_is_judged(self):
        for program in ({}, {"bin": os.path.join(self.scratch, "gone", "claude")}):  # none on the path; one that the configuration names, and that was removed
            with self.subTest(program=program), mock.patch.dict(os.environ, {"PATH": self.scratch, "HOME": self.scratch}):
                self.write_config(claude_code={"model": BRAIN, **program})
                with self.assertRaises(brain.BrainError) as caught:
                    self.works(reports)
                self.assertEqual((caught.exception.why, self.engine.calls, self.begun), ("Claude Code non è installato", [], []))


class RunTest(BrainBase):
    """`brain-run`: from the works check to the kinds, over BRAIN.json."""

    # ---- the check

    def test_a_session_that_reports_no_word_keeps_the_old_brain(self):
        self.configured(brain_options={"drafter": "mtp"}, local_models={"patch": THIRD})
        before = self.written()
        self.new_run()
        code_, lines = self.brain_run("no tool, sorry\n")
        self.assertEqual((code_, self.written()), (5, before))
        self.assertFalse(os.path.exists(self.config_file + ".before"))
        log = os.path.join(self.lab, "brains", "r1", "works-2.log")
        self.assertEqual(lines[-1], "Il cervello resta %s: %s non ha superato la prova di funzionamento (la sua risposta non riporta quello che il comando ha scritto). Registro: %s." % (BRAIN, OTHER, log))
        record = brain.load("r1")
        self.assertEqual((record["state"], record["works"]["passed"], record["works"]["log"], record["switched_at"], record["exams_run"], record["kinds"]), ("kept", False, log, None, None, {}))
        self.assertEqual(record["why"], record["works"]["why"])
        self.assertEqual(self.brain_run(), (5, []))  # it is over: the same words judge nothing again
        self.assertEqual(len(self.begun), 2)

    def test_the_brain_itself_can_fail(self):
        self.new_run(BRAIN)
        code_, lines = self.brain_run("no tool, sorry\n")
        self.assertEqual(code_, 5)
        self.assertRegex(lines[-1], r"^Il cervello resta %s, ma non ha superato la prova di funzionamento \(.*\)\. Registro: " % BRAIN)

    def not_judged(self, why: str) -> None:
        """The run ended with nothing judged: the user is told why and what to do, and the configuration is what it was."""
        before = self.written()
        brain_id = self.new_run()
        code_, lines = self.brain_run(brain_id=brain_id)
        self.assertEqual((code_, self.written(), self.begun), (1, before, []))
        self.assertEqual(lines[-1], "La prova di %s non è stata fatta (%s): il cervello resta %s. Riprova con scripts/overgear brain set %s." % (OTHER, why, BRAIN, OTHER))
        record = brain.load(brain_id)
        self.assertEqual((record["state"], record["why"], record["works"], record["switched_at"]), ("stopped", why, None, None))

    def test_a_launcher_that_is_down_judges_nothing(self):
        self.write_config(port=int(refused_url().rsplit(":", 1)[1]))
        self.not_judged("il launcher non risponde")

    def test_a_reservation_and_a_picture_job_judge_nothing(self):
        self.engine.holder = "r1"
        self.not_judged("la scheda video è prenotata da un altro lavoro")
        self.assertEqual(self.engine.asked("/v1/chat/completions"), [])  # the request would wait behind the reservation, for hours
        self.engine.holder = None
        for refusal, why in (((409, "media_running", "pictures or clips are being made"), "si stanno creando immagini o video"),
                             ((503, "bench_running", "a benchmark runs"), "il launcher sta misurando un modello"),
                             ((400, "no_eligible_engine", "no engine"), "nessun motore di questo PC può farlo partire adesso"),
                             ((503, "card_stuck", "La scheda video non risponde: riavvia il PC."), "la scheda video non risponde: riavvia il PC"),
                             ((500, "internal_error", "KeyError"), "il launcher non l'ha caricato (internal_error)")):
            with self.subTest(code=refusal[1]):
                self.engine.refuse = refusal
                self.not_judged(why)

    def test_an_engine_that_was_stopped_while_it_loaded_judges_nothing(self):
        """The launcher answers `launch_failed` for such a load too: `firemine stop`, the page's Ferma, a restart of the launcher, a kill."""
        self.engine.refuse = (502, "launch_failed", "%s did not load: stopped" % OTHER)
        for now, why in ((lambda: self.engine_is("stopped"), "il suo motore è stato fermato"), (lambda: self.engine_is("stopping"), "il suo motore è stato fermato"),
                         (lambda: self.engine_is("stopped", model=None), "il suo motore è stato fermato"), (lambda: self.engine_ended(sent="SIGTERM"), "il suo motore è stato fermato"),
                         (lambda: self.engine_is("ready", model=BRAIN), "qualcos'altro ha usato la scheda video")):
            now()
            with self.subTest(engine=self.engine.state):
                self.not_judged(why)

    def test_an_engine_that_the_pc_had_no_memory_for_judges_nothing(self):
        """The launcher's memory guard stopped the Nano twice in the night of 2026-12-18, and the start of a few minutes later became ready: what other programs held says nothing of the model."""
        self.engine.refuse = (502, "launch_failed", "%s did not load" % OTHER)
        guard = supervisor.GUARD_STOPPED + ": MemAvailable fell to 2400 MiB (MemFree 300 MiB, Cached 2100 MiB), under the 2560 MiB the machine needs to go on\nthe last line that it wrote"
        for now in (lambda: self.engine_is("failed", error=guard, exit={"code": None, "signal": "SIGTERM", "oom_kill": 0, "at": 0.0}, ready_at=None),
                    lambda: self.engine_ended(sent="SIGKILL", kills=1), lambda: self.engine_ended(3, kills=1)):
            now()
            with self.subTest(engine=self.engine.state):
                self.not_judged("la memoria del PC non bastava: chiudi gli altri programmi")

    def test_a_launcher_that_is_gone_after_the_load_judges_nothing(self):
        """One that is restarted answers the load that it cuts, and then nobody answers for some seconds."""
        self.engine.refuse = (502, "launch_failed", "%s did not load: stopped" % OTHER)
        real = launcher._post

        def post(*args):
            answer = real(*args)
            self.fake.close()
            return answer

        with mock.patch.object(launcher, "_post", post):
            self.not_judged("il launcher si è fermato")

    def test_an_engine_that_ends_under_every_session_keeps_the_old_brain(self):
        self.new_run()
        code_, lines = self.brain_run(self.fails_as(lambda: self.engine_ended(3, serving=True)))
        log = os.path.join(self.lab, "brains", "r1", "works-2.log")
        self.assertEqual((code_, len(self.begun), brain.load("r1")["state"]), (5, 2, "kept"))
        self.assertEqual(lines[-1], "Il cervello resta %s: %s non ha superato la prova di funzionamento (il suo motore si è chiuso durante la prova). Registro: %s." % (BRAIN, OTHER, log))

    def test_a_lab_that_is_busy_judges_nothing(self):
        """A batch would load its own brain over the model, and none begins while the check runs."""
        with batch.hold_lab("b7", lambda running: AssertionError(running)):
            self.not_judged("overgear sta facendo un altro lavoro")
        self.assertEqual(self.engine.calls, [])

        def answer(env):
            with self.assertRaisesRegex(batch.BatchError, "^the works check of other-q4$"), batch.hold_lab("b8", batch.BatchError):
                pass
            return reports(env)

        self.assertEqual(self.brain_run(answer, brain_id=self.new_run())[0], 0)

    def test_a_power_off_during_the_check_has_its_own_way_out(self):
        self.new_run()
        off = powerlog.PowerOffError("the machine went off with this step under way. One more start: scripts/overgear --after-power-off <the command>")
        with mock.patch.object(powerlog, "watching", side_effect=off):
            code_, lines = self.brain_run()
        self.assertEqual((code_, lines[-1]), (1, "La prova di %s non è stata fatta (il PC si è spento da solo durante un lavoro come questo): il cervello resta %s. Riprova con "
                                                 "scripts/overgear --after-power-off brain set %s." % (OTHER, BRAIN, OTHER)))

    def test_a_clock_limit_that_is_missing_judges_nothing(self):
        """Its sentence is the user's already, whole and with the way back: the last line says it in a few words."""
        self.new_run()
        lacking = "Il limite del processore, messo contro gli spegnimenti, non è attivo (adesso: nessun limite). Riavvia il PC."
        with mock.patch.object(powerlog, "watching", side_effect=powerlog.LimitsError(lacking)):
            code_, lines = self.brain_run()
        self.assertEqual((code_, lines[-2:]), (1, [lacking, "La prova di %s non è stata fatta (manca un limite contro gli spegnimenti): il cervello resta %s. Riprova con scripts/overgear brain set %s."
                                                   % (OTHER, BRAIN, OTHER)]))

    def test_a_pause_during_the_check_judges_nothing(self):
        """The SIGTERM of a pause: the run goes on from the check, with the same words."""
        def paused(env):
            raise SystemExit(jobs.TERM_CODE)

        self.new_run()
        self.assertEqual(self.brain_run(paused)[0], jobs.TERM_CODE)
        record = brain.load("r1")
        self.assertEqual((record["state"], record["works"], record["why"], self.chosen()[0], self.lock_is_free()), ("checking", None, None, BRAIN, True))
        self.assertEqual((self.brain_run()[0], brain.load("r1")["state"]), (0, "done"))

    def test_the_first_load_waits_for_the_session_that_typed_it(self):
        """Its last request goes out after the command returned, and it would load the old brain over the model."""
        def nap(seconds):
            self.assertEqual(self.engine.calls, [])
            self.naps.append(seconds)

        with mock.patch.object(brain, "_sleep", nap):
            os.environ[ENV_JOB] = self.job_file(self.scratch, datetime.now().astimezone() - timedelta(seconds=20))
            self.assertEqual(self.brain_run(brain_id=self.new_run())[0], 0)
        [seconds] = self.naps
        self.assertTrue(20.0 < seconds <= 40.0, seconds)
        self.naps.clear()
        for started in (datetime.now().astimezone() - timedelta(hours=1), None):  # the job of an upgrade that has worked for hours; no job at all
            with self.subTest(started=started):
                os.environ.pop(ENV_JOB, None)
                if started:
                    os.environ[ENV_JOB] = self.job_file(self.scratch, started)
                self.assertEqual(self.brain_run(brain_id=self.new_run())[0], 0)
                self.assertEqual(self.naps, [])

    def test_a_check_alone_writes_no_configuration(self):
        self.configured(brain_options={"drafter": "mtp"})
        before = self.written()
        self.new_run()
        self.assertEqual(self.brain_run(check=True), (0, ["Provo %s: lo carico e gli faccio usare uno strumento." % OTHER,
                                                          "%s ha superato la prova di funzionamento: sa usare uno strumento. Il cervello resta %s." % (OTHER, BRAIN)]))
        record = brain.load("r1")
        self.assertEqual((record["state"], record["works"]["passed"], record["switched_at"], record["exams_run"], record["kinds"], self.written()), ("done", True, None, None, {}, before))
        self.new_run()
        self.assertEqual(self.brain_run("no tool, sorry\n", brain_id="r2", check=True)[0], 5)

    def test_a_check_that_was_not_made_is_asked_for_again_as_a_check(self):
        self.new_run()
        self.engine.holder = "r1"
        self.assertTrue(self.brain_run(check=True)[1][-1].endswith("Riprova con scripts/overgear brain check %s." % OTHER))

    # ---- the switch

    def test_the_page_moves_before_the_exams_and_the_kinds_stay_with_the_old_brain(self):
        self.configured(window={"start": "22:00", "end": "07:00"})
        self.graded(patch=[True])
        self.new_run()
        seen = []
        with self.at_the_exams(lambda: seen.append((self.chosen(), brain.load("r1")["state"]))):
            code_, lines = self.brain_run()
        self.assertEqual(code_, 0)
        self.assertEqual(seen, [((OTHER, {"window": {"start": "22:00", "end": "07:00"}, "local_models": dict.fromkeys(drivers.KINDS, BRAIN)}), "examining")])
        self.assertIn("Il cervello di overgear è %s. Le prossime sessioni partono con lui; per tornare indietro: scripts/overgear brain set %s." % (OTHER, BRAIN), lines)
        record = brain.load("r1")
        self.assertEqual((record["model"], record["old"], record["engine"]), (OTHER, BRAIN, "strata-q4"))
        self.assertRegex(record["switched_at"], r"^\d{4}-\d\d-\d\dT")
        path = Registry(self.config["data_dir"]).get(OTHER)["path"]
        self.assertEqual(record["file"], {"path": path, "bytes": os.stat(path).st_size, "mtime_ns": os.stat(path).st_mtime_ns})

    def test_a_second_switch_leaves_a_kind_with_the_model_it_had(self):
        """An earlier brain had failed `patch`: that work was the third model's, and not the brain's."""
        self.configured(local_models={"patch": THIRD, "fix": OTHER})
        self.new_run()
        with self.at_the_exams(lambda: self.assertEqual(self.chosen()[1], {"local_models": {**{kind: BRAIN for kind in drivers.KINDS if kind != "fix"}, "patch": THIRD}})):
            self.assertEqual(self.brain_run()[0], 0)

    def test_a_kind_whose_model_is_gone_goes_to_the_new_brain(self):
        self.configured(local_models={"patch": "deleted-q4"})
        os.unlink(self.brain_file)
        self.new_run()
        code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()), (0, (OTHER, {})))
        self.assertEqual({each["local"] for each in brain.load("r1")["kinds"].values()}, {OTHER})
        self.assertIn("Il cervello di overgear è %s. Le prossime sessioni partono con lui." % OTHER, lines)  # there is no way back to a file that is gone

    def test_the_old_models_brain_options_are_removed_and_said(self):
        self.configured(brain_options={"drafter": "mtp"}, claude_model="sonnet")
        self.new_run()
        code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()), (0, (OTHER, {"claude_model": "sonnet", "local_models": dict.fromkeys(drivers.KINDS, BRAIN)})))
        self.assertIn('Ho tolto le opzioni di avvio del cervello di prima (brain_options), che valevano solo per %s: {"drafter": "mtp"}.' % BRAIN, lines)

    def test_set_on_the_current_brain_writes_nothing(self):
        self.configured(brain_options={"drafter": "mtp"})
        self.graded(model=BRAIN, patch=[True])
        before = self.written()
        self.new_run(BRAIN)
        code_, lines = self.brain_run()
        self.assertEqual((code_, self.written(), os.path.exists(self.config_file + ".before")), (0, before, False))
        self.assertIn("Il cervello di overgear è già %s, e la prova di funzionamento è riuscita." % BRAIN, lines)
        self.assertEqual({each["local"] for each in brain.load("r1")["kinds"].values()}, {BRAIN})

    def test_a_run_that_was_cut_at_the_switch_knows_the_brain_of_before(self):
        self.new_run()
        real = brain._save

        def save(record):
            if record["switched_at"]:
                raise SystemExit(143)
            real(record)

        with mock.patch.object(brain, "_save", save):
            self.assertEqual(self.brain_run()[0], 143)
        self.assertEqual((self.chosen()[0], brain.load("r1")["switched_at"]), (OTHER, None))
        code_, lines = self.brain_run()
        self.assertEqual((code_, len(self.begun), brain.load("r1")["old"]), (0, 1, BRAIN))
        self.assertEqual(self.chosen(), (OTHER, {"local_models": dict.fromkeys(drivers.KINDS, BRAIN)}))
        self.assertTrue(any(line.endswith("per tornare indietro: scripts/overgear brain set %s." % BRAIN) for line in lines), lines)

    # ---- the exams and the kinds

    def test_the_passed_kinds_move_and_the_others_stay(self):
        self.graded(port=[True], patch=[True, True, False])
        self.new_run()
        code_, lines = self.brain_run()
        self.assertEqual(code_, 0)
        after = [kind for kind in drivers.KINDS if kind != "port"]
        self.assertEqual(self.chosen(), (OTHER, {"local_models": dict.fromkeys(after, BRAIN)}))
        self.assertEqual(lines[-len(drivers.KINDS):], ["%s: %s" % (kind, "%s (1 prova su 1)" % OTHER if kind == "port" else "resta %s (2 prove su 3)" % BRAIN) for kind in drivers.KINDS])
        record = brain.load("r1")
        self.assertEqual((record["state"], record["exams_run"], record["left_out"], record["commit"], record["why"]), ("done", "e1", {}, None, None))
        self.assertEqual(record["kinds"], {kind: {"passed": True, "good": 1, "counted": 1, "local": OTHER} if kind == "port" else {"passed": False, "good": 2, "counted": 3, "local": BRAIN}
                                           for kind in drivers.KINDS})

    def test_a_model_that_passed_everything_has_no_other_beside_it(self):
        self.configured(local_models={"patch": THIRD})
        self.graded(port=[True], patch=[True])
        self.new_run()
        self.assertEqual(self.brain_run()[0], 0)
        self.assertEqual(self.chosen(), (OTHER, {}))

    def test_a_kind_whose_exams_were_left_out_stays(self):
        self.graded(patch=[True], left_out=["port-9"])
        self.new_run()
        code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()), (0, (OTHER, {"local_models": {"port": BRAIN}})))
        self.assertIn("port: resta %s (nessuna prova eseguibile)" % BRAIN, lines)
        self.assertEqual(list(brain.load("r1")["left_out"]), ["port-9"])

    def test_with_no_exam_that_can_run_every_kind_stays(self):
        self.write_exam(self.exam_data("patch-1"))  # not verified, and nobody committed it: it is somebody's work
        self.new_run()
        code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()), (0, (OTHER, {"local_models": dict.fromkeys(drivers.KINDS, BRAIN)})))
        self.assertEqual(lines[-len(drivers.KINDS):], ["%s: resta %s (nessuna prova eseguibile)" % (kind, BRAIN) for kind in drivers.KINDS])
        record = brain.load("r1")
        self.assertEqual((record["state"], record["exams_run"], list(record["left_out"])), ("done", None, ["patch-1"]))

    def test_with_no_old_brain_every_kind_is_x(self):
        self.configured(model=None)
        self.graded(port=[True], patch=[True, False])
        self.new_run()
        code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()), (0, (OTHER, None)))
        self.assertIn("Il cervello di overgear è %s. Le prossime sessioni partono con lui." % OTHER, lines)
        self.assertIn("port: %s (1 prova su 1)" % OTHER, lines)
        self.assertIn("patch: %s (1 prova su 2, nessun altro modello locale)" % OTHER, lines)
        self.assertIsNone(brain.load("r1")["old"])

    def test_with_no_old_brain_a_failure_says_that_there_is_none(self):
        self.configured(model=None)
        self.new_run()
        self.assertRegex(self.brain_run("no tool, sorry\n")[1][-1], r"^Overgear resta senza cervello: %s non ha superato la prova di funzionamento \(.*\)\. Registro: " % OTHER)
        self.engine.holder = "r1"
        self.new_run()
        self.assertIn("): overgear resta senza cervello. Riprova con", self.brain_run(brain_id="r2")[1][-1])

    def test_a_finished_exam_run_of_the_same_files_is_not_made_again(self):
        self.graded(patch=[True])
        self.new_run()
        with mock.patch.object(exams, "start", side_effect=AssertionError("a run is there")), mock.patch.object(exams, "refresh", side_effect=AssertionError("and its exams are verified")):
            self.assertEqual(self.brain_run()[0], 0)
        self.assertEqual(brain.load("r1")["exams_run"], "e1")

    def test_a_run_makes_its_exams_and_waits_for_them(self):
        self.verified(self.exam_data("fa"))
        self.write_exam(self.exam_data("fb"))
        self.new_run()
        with self.batches("edit"):
            code_, lines = self.brain_run()
        self.assertEqual((code_, self.submitted), (0, [["batch", "run", "b1", "--here"]]))
        record = self.run_record("e1")
        self.assertEqual((record["model"], record["exams"], list(record["left_out"]), self.data("b1")["budget_minutes"]), (OTHER, ["fa"], ["fb"], 1440))
        self.assertEqual((brain.load("r1")["exams_run"], brain.load("r1")["left_out"], self.chosen()), ("e1", record["left_out"], (OTHER, {})))
        self.assertEqual(lines[-1], "%s: %s (1 prova su 1)" % (drivers.KINDS[-1], OTHER))

    def test_a_run_killed_during_the_exams_goes_on_with_resume(self):
        """The batch has a job of its own, which a signal to this one does not reach: it is waited for again, and not begun again."""
        self.verified(self.exam_data("fa"))
        self.new_run()
        ran = os.path.join(self.lab, "batches", "b1")

        def submit(dossier, argv):
            self.submitted.append(argv)
            self.job_file(ran)
            return "j1"

        def ends(dossier, job_id, max_minutes, command):
            self.assertEqual((dossier.dir, job_id, command), (ran, "j1", "batch wait"))
            self.run_batch("b1")
            self.job_file(ran, state="done", exit_code=0)
            return 0

        with mock.patch.object(jobs, "submit", submit), mock.patch.object(jobs, "announce"):
            with mock.patch.object(jobs, "wait", side_effect=SystemExit(143)):
                self.assertEqual(self.brain_run()[0], 143)
            self.assertEqual((brain.load("r1")["state"], brain.load("r1")["exams_run"], self.chosen()[0]), ("examining", "e1", OTHER))
            code_, out, err = self.cli("brain", "set", "--resume", "r1")
            self.assertEqual((code_, err, self.submitted[1:]), (0, "", [["brain-run", "r1"]]))
            with mock.patch.object(jobs, "wait", ends):
                self.assertEqual(self.brain_run()[0], 0)
        self.assertEqual((len(self.begun), self.submitted[0], len(self.submitted), os.listdir(os.path.join(self.lab, "exams"))), (1, ["batch", "run", "b1", "--here"], 2, ["e1"]))
        self.assertEqual((brain.load("r1")["state"], self.chosen()), ("done", (OTHER, {})))

    def test_a_paused_exam_batch_stops_the_run_and_resume_takes_it_up(self):
        self.verified(self.exam_data("fa"))
        self.new_run()
        with self.batches("paused", "edit"):
            code_, lines = self.brain_run()
            self.assertEqual((code_, lines[-1]), (1, "Il cervello di overgear è %s, ma le sue prove si sono fermate (sono in pausa): i lavori sul codice restano ai modelli di prima. "
                                                     "Per continuare: scripts/overgear brain set --resume r1." % OTHER))
            record = brain.load("r1")
            self.assertEqual((record["state"], record["exams_run"], self.chosen()), ("stopped", "e1", (OTHER, {"local_models": dict.fromkeys(drivers.KINDS, BRAIN)})))
            self.assertEqual(self.brain_run()[0], 0)
        self.assertEqual((self.submitted, len(self.begun)), ([["batch", "run", "b1", "--here"]] * 2, 1))
        self.assertEqual((brain.load("r1")["state"], brain.load("r1")["why"], self.chosen()), ("done", None, (OTHER, {})))

    def test_exams_that_find_the_lab_taken_say_it_to_the_owner(self):
        """Another work of overgear began after the works check: before the exams are looked at, and before a batch that was paused is run again."""
        said = ("Il cervello di overgear è %s, ma le sue prove si sono fermate (overgear sta facendo un altro lavoro): i lavori sul codice restano ai modelli di prima. "
                "Per continuare: scripts/overgear brain set --resume r1." % OTHER)
        self.verified(self.exam_data("fa"))
        self.new_run()
        with contextlib.ExitStack() as held, self.at_the_exams(lambda: held.enter_context(batch.hold_lab("b9", AssertionError))):
            code_, lines = self.brain_run()
            self.assertEqual((code_, lines[-1], brain.load("r1")["exams_run"]), (1, said, None))
        with self.batches("paused", "edit"):
            self.assertEqual(self.brain_run()[0], 1)
            with batch.hold_lab("b9", AssertionError):
                code_, lines = self.brain_run()
            self.assertEqual((code_, lines[-1], len(self.submitted), os.path.exists(self.pause_file())), (1, said, 1, True))
            self.assertEqual((self.brain_run()[0], len(self.submitted)), (0, 2))

    def test_exams_that_stop_under_another_brain_name_that_one(self):
        """Somebody chose another model after the switch, and the exams of this one were gone on with."""
        self.verified(self.exam_data("fa"))
        self.new_run()
        with self.batches("paused", "paused", "paused"):
            self.assertEqual(self.brain_run()[0], 1)
            for now, name in ((THIRD, THIRD), (None, "nessuno")):
                self.choose(now)
                with self.subTest(now=now):
                    code_, lines = self.brain_run()
                    self.assertEqual((code_, lines[-1]), (1, "Le prove di %s si sono fermate (sono in pausa). Il cervello di overgear adesso è %s. Per continuare: scripts/overgear brain set --resume r1." % (OTHER, name)))
                    self.assertEqual((brain.load("r1")["state"], brain.load("r1")["why"], self.chosen()[0]), ("stopped", "sono in pausa", now))

    def while_its_batch_still_runs(self, end) -> tuple:
        """(exit code, last line) of a run that is gone on with after a pause, while the job of its batch is still there; `end()` is what happens until that has ended."""
        self.verified(self.exam_data("fa"))
        self.new_run()
        with self.batches("paused"):
            self.assertEqual(self.brain_run()[0], 1)
        ran = os.path.join(self.lab, "batches", "b1")
        self.job_file(ran)

        def wait(dossier, job_id, max_minutes, command):
            end()
            self.job_file(ran, state="done", exit_code=batch.PAUSED_CODE)
            return batch.PAUSED_CODE

        with self.batches("edit"), mock.patch.object(jobs, "wait", wait):
            code_, lines = self.brain_run()
        return code_, lines[-1]

    def test_a_batch_whose_pause_was_taken_back_goes_on(self):
        """`batch.lift` takes the file away and starts nothing: BATCH.json still says `paused`."""
        self.assertEqual(self.while_its_batch_still_runs(lambda: os.unlink(self.pause_file()))[0], 0)
        self.assertEqual((len(self.submitted), brain.load("r1")["state"], self.chosen()), (2, "done", (OTHER, {})))

    def test_a_resume_takes_up_a_batch_that_is_still_stopping(self):
        self.assertEqual(self.while_its_batch_still_runs(lambda: None)[0], 0)
        self.assertEqual((len(self.submitted), os.path.exists(self.pause_file())), (2, False))

    def test_a_pause_is_not_undone_by_a_run_that_was_gone_on_with(self):
        """`overgear resume` had taken the batch up already, and the user paused it again."""
        batch_dir = os.path.join(self.lab, "batches", "b1")
        real = self.job_file

        def job_file(directory, *args, **fields):  # the pause is gone when the run begins, and there again when its batch has ended
            if directory == batch_dir:
                (os.unlink if "state" not in fields else lambda path: write(batch_dir, "PAUSE", "now\n"))(self.pause_file())
            return real(directory, *args, **fields)

        with mock.patch.object(self, "job_file", job_file):
            code_, line = self.while_its_batch_still_runs(lambda: None)
        self.assertEqual((code_, len(self.submitted), brain.load("r1")["state"]), (1, 1, "stopped"))
        self.assertIn("(sono in pausa)", line)

    def test_a_batch_that_stopped_is_run_again_once_by_a_resume(self):
        self.verified(self.exam_data("fa"))
        self.new_run()
        stops = mock.patch.object(batch._Run, "check_budget", side_effect=batch._Stop("the time budget of 1440 minutes is used"))
        with self.batches("edit", "edit", "edit"):
            for submitted in (1, 2):
                with stops:
                    code_, lines = self.brain_run()
                self.assertEqual((code_, len(self.submitted)), (1, submitted))
                self.assertIn("(il gruppo b1 non è arrivato in fondo)", lines[-1])
            self.assertEqual(self.brain_run()[0], 0)

    def test_the_exam_files_that_were_verified_again_are_committed_alone(self):
        directory = os.path.join(self.repo, "overgear", "exams")
        os.makedirs(directory)
        with mock.patch.object(exams, "EXAMS_DIR", directory):
            self.exams_dir = directory
            self.write_exam(self.exam_data("fa"))
            self.write_exam(self.exam_data("fb", checks=[self.check("five", True, argv=["test", "-f", "{model:gone-q4}"])]))
            git(self.repo, "add", "-A")
            git(self.repo, "commit", "-q", "-m", "exams")
            write(self.repo, "README.md", "somebody is writing here\n")
            write(self.repo, "new.txt", "and here\n")
            git(self.repo, "add", "new.txt")
            self.new_run()
            with self.batches("edit"):
                self.assertEqual(self.brain_run()[0], 0)
        self.assertEqual(git(self.repo, "log", "-1", "--format=%s", "--name-only").split("\n")[:3], ["test(overgear): exams verified again", "", "overgear/exams/fa.json"])
        self.assertEqual(git(self.repo, "show", "--format=", "--name-only", "HEAD").split(), ["overgear/exams/fa.json"])
        self.assertEqual(git(self.repo, "status", "--porcelain").splitlines(), [" M README.md", "A  new.txt"])
        self.assertEqual(brain.load("r1")["commit"], git(self.repo, "rev-parse", "HEAD").strip())

    def test_a_brain_changed_during_the_exams_gets_no_kind(self):
        """The kinds would go to a model that passed nothing."""
        self.graded(patch=[True])
        self.new_run()
        with self.at_the_exams(lambda: self.choose(THIRD)):
            code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()), (0, (THIRD, {"local_models": dict.fromkeys(drivers.KINDS, BRAIN)})))
        record = brain.load("r1")
        self.assertEqual((record["state"], record["why"]), ("done", "il cervello è stato cambiato durante le prove: adesso è %s" % THIRD))
        self.assertIn("Il cervello di overgear adesso è %s, scelto mentre %s faceva le prove: nessun tipo di lavoro cambia modello." % (THIRD, OTHER), lines)

    def test_what_stops_the_exams_is_said_and_gone_on_with(self):
        self.new_run()
        for error, why in ((exams.ExamError("no exams: a file is broken"), "errore del programma (no exams: a file is broken)"),
                           (launcher.LauncherError(0, "not_reachable", "nobody answers"), "il launcher non risponde")):
            with self.subTest(why=why), mock.patch.object(exams, "refresh", side_effect=error):
                code_, lines = self.brain_run()
                self.assertEqual((code_, brain.load("r1")["state"], brain.load("r1")["why"], self.chosen()[0]), (1, "stopped", why, OTHER))
                self.assertEqual(lines[-1], "Il cervello di overgear è %s, ma le sue prove si sono fermate (%s): i lavori sul codice restano ai modelli di prima. Per continuare: "
                                            "scripts/overgear brain set --resume r1." % (OTHER, why))
        self.assertEqual((self.brain_run()[0], len(self.begun)), (0, 1))

    def test_a_configuration_that_cannot_be_written_leaves_the_old_brain(self):
        self.new_run()
        with mock.patch.object(firemine_config, "write", side_effect=firemine_config.ConfigError("the file is no JSON object")):
            code_, lines = self.brain_run()
        self.assertEqual((code_, self.chosen()[0], brain.load("r1")["state"], brain.load("r1")["old"]), (1, BRAIN, "stopped", BRAIN))
        self.assertEqual(lines[-1], "%s ha superato la prova di funzionamento, ma il cervello resta %s (errore del programma (the file is no JSON object)). Per continuare: "
                                    "scripts/overgear brain set --resume r1." % (OTHER, BRAIN))
        self.assertEqual((self.brain_run()[0], len(self.begun), self.chosen()[0]), (0, 1, OTHER))

    def test_a_program_makes_the_run_in_its_own_process(self):
        """As an upgrade does: the record comes back whole, and it is the file."""
        self.graded(patch=[True])
        os.environ["ANTHROPIC_MODEL"] = BRAIN
        brain_id = brain.new(brain.resolve(OTHER, self.config), self.config)
        self.assertEqual((brain_id, brain.load(brain_id)["state"], brain.load(brain_id)["old"]), ("r1", "checking", BRAIN))
        with mock.patch.object(code, "_run_session", self.session(reports)):
            record = brain.run(brain_id, self.config, self.notes.append)
        self.assertEqual((record, record["state"]), (brain.load("r1"), "done"))
        self.assertNotIn("ANTHROPIC_MODEL", os.environ)  # a phase would be refused as one that the brain drives
        self.assertEqual(list(record), ["id", "model", "file", "engine", "old", "state", "works", "switched_at", "exams_run", "left_out", "kinds", "commit", "why"])


class CommandTest(BrainBase):
    """`brain`, `brain check`, `brain set` and `brain wait`."""

    def jobs(self):
        """What `brain set` and `brain check` start is written down and not started."""
        def submit(dossier, argv):
            self.submitted.append(argv)
            self.job_file(dossier.dir, argv=argv)
            return "j1"

        return mock.patch.object(jobs, "submit", submit)

    def refused(self, *argv) -> str:
        """The one line of a command that is refused before anything is made."""
        with self.jobs():
            code_, out, err = self.cli(*argv)
        self.assertEqual((code_, out, len(err.splitlines()), self.submitted), (1, "", 1, []))
        self.assertFalse(os.path.exists(os.path.join(self.lab, "brains", "r1")))
        return err.strip()

    def test_set_and_check_start_a_job_and_say_what_waits_for_it(self):
        for words, argv in ((["set", "other"], ["brain-run", "r1"]), (["set", "--", OTHER], ["brain-run", "r2"]), (["check", "Other", "Q4"], ["brain-run", "r3", "--check"])):
            with self.subTest(words=words), self.jobs():
                code_, out, err = self.cli("brain", *words)
                self.assertEqual((code_, err, self.submitted[-1]), (0, "", argv))
                self.assertEqual(out.splitlines()[-1], "next: scripts/overgear brain wait %s j1" % argv[1])
                self.assertEqual((brain.load(argv[1])["model"], brain.load(argv[1])["state"]), (OTHER, "checking"))

    def test_wait_gives_the_exit_code_of_the_job(self):
        path = self.job_file(os.path.join(self.lab, "brains", self.new_run()), state="failed", exit_code=5)
        write(os.path.dirname(path), "j1.log", "Il cervello resta\n")
        self.assertEqual(self.cli("brain", "wait", "r1", "j1"), (5, "Il cervello resta\njob j1 failed: exit code 5\n", ""))
        self.assertEqual(self.cli("brain", "wait", "r9", "j1")[0], 1)

    def test_a_second_brain_run_is_refused(self):
        with brain._only_one("r7"):
            self.assertEqual(self.refused("brain", "set", OTHER), "overgear: brain run r7 is under way: one model is checked at a time; wait until it has ended")
            brain_id = brain.new(OTHER, self.config)
            self.assertEqual(self.cli("brain-run", brain_id)[::2], (1, "overgear: brain run r7 is under way: one model is checked at a time; wait until it has ended\n"))
        self.assertEqual((brain.load(brain_id)["state"], self.engine.calls), ("checking", []))

    def test_a_lab_that_is_held_refuses_it_at_once(self):
        for holder, words in (("b7", r"batch b7 is being run by another process \(look at `scripts/overgear batch show b7`\)"), ("the adoption of p3", "the adoption of p3 is being run by another process")):
            with self.subTest(holder=holder), batch.hold_lab(holder, lambda running: AssertionError(running)):
                self.assertRegex(self.refused("brain", "set", OTHER), "^overgear: %s; ask again when it has ended$" % words)
                self.assertRegex(self.refused("brain", "check", OTHER), "^overgear: %s; ask again when it has ended$" % words)

    def test_resume_is_for_a_run_that_is_not_over(self):
        self.verified(self.exam_data("fa"))
        self.new_run()
        with self.batches("paused"):
            self.assertEqual(self.brain_run()[0], 1)
        with self.jobs(), batch.hold_lab("b1", lambda running: AssertionError(running)):  # the batch of its own exams, which somebody took up already
            self.assertEqual(self.cli("brain", "set", "--resume", "r1")[0], 0)
        self.assertEqual(self.submitted[-1], ["brain-run", "r1"])
        self.submitted.clear()
        fsio.write_json(os.path.join(self.lab, "brains", "r1", "BRAIN.json"), {**brain.load("r1"), "state": "done"})
        for argv, words in ((["--resume", "r1"], "brain run r1 is over (done): `scripts/overgear brain set <model>` begins a new one"), (["--resume", "r9"], "no brain run r9: "),
                            (["--resume", "../x"], "no brain run '../x' "), (["--resume", "r1", OTHER], "a run that is gone on with has its model: name a model or `--resume`, not both")):
            with self.subTest(argv=argv), self.jobs():
                code_, out, err = self.cli("brain", "set", *argv)
                self.assertEqual((code_, out, self.submitted), (1, "", []))
                self.assertTrue(err.startswith("overgear: " + words), err)

    def test_resolve_refuses_two_matches_and_a_picture_model(self):
        for name in ("muse-4b-q4", "muse-4b-q4-long", "muse-gone-q4"):
            self.installed(name)
        path = self.installed("muse-image-q8")
        Registry(self.config["data_dir"]).remove("muse-image-q8")
        Registry(self.config["data_dir"]).add({"id": "muse-image-q8", "name": "Muse Image", "path": path, "files": [path], "media": {"kind": "image"}})
        os.unlink(os.path.join(self.scratch, "models", "muse-gone-q4.gguf"))
        for words, model in (("muse-4b-q4", "muse-4b-q4"), ("Muse 4B Q4 long", "muse-4b-q4-long"), ("LONG", "muse-4b-q4-long"), ("third", THIRD)):
            with self.subTest(words=words):
                self.assertEqual(brain.resolve(words, self.config), model)
        self.assertEqual(self.refused("brain", "set", "muse"), "overgear: 'muse' is a part of 2 models: muse-4b-q4, muse-4b-q4-long; name one of them whole")
        for words, why in (("muse-image-q8", "muse-image-q8 is a model for pictures or videos, and drives no tool"), ("muse gone", "the file of muse-gone-q4 is not on the disk any more, or cannot be read"),
                           ("nobody", "no registered model is called 'nobody'"), ("  ", "no registered model is called '  '"),
                           ("hird-q4", "no registered model is called 'hird-q4'")):  # `5b` is no part of `95b`
            with self.subTest(words=words):
                self.assertEqual(self.refused("brain", "set", words), "overgear: %s; `scripts/firemine models` lists them" % why)
                with self.assertRaises(brain.UnknownModel):
                    brain.resolve(words, self.config)

    def test_set_without_a_model_takes_the_last_adopted(self):
        self.assertEqual(self.refused("brain", "set"), "overgear: no model was adopted yet; name one: `scripts/overgear brain set <model>`")
        for age, (slug, model) in enumerate((("newest", OTHER), ("older", THIRD))):
            made = Campaign.create(paths.campaign_root(), "/m/x.gguf", "Q8_0", 4096, slug)
            path = os.path.join(made.dir, "adopt", "ADOPT.json")
            os.makedirs(os.path.dirname(path))
            fsio.write_json(path, {"arm": {"model_id": model}})
            os.utime(path, (2e9 - age, 2e9 - age))
        with self.jobs():
            self.assertEqual(self.cli("brain", "set")[0], 0)
        self.assertEqual(brain.load("r1")["model"], OTHER)

    def test_every_refusal_has_a_sentence_for_the_owner(self):
        """A page that gave the command shows it: he reads no English."""
        def italian(*argv) -> str:
            with self.assertRaises(brain.BrainError) as caught:
                brain._cmd_brain(cli.build_parser().parse_args(["brain", *argv]))
            return caught.exception.italian

        self.installed("third-q8")
        fsio.write_json(os.path.join(self.lab, "brains", self.new_run(), "BRAIN.json"), {**brain.load("r1"), "state": "kept"})
        for argv, said in ((["set", "nobody"], "Non conosco questo modello."), (["set", "third"], "Più di un modello ha questo nome (third-q4, third-q8): scrivilo intero."),
                           (["set"], "Overgear non ha ancora installato nessun modello: scegline uno."), (["set", "--resume", "r1"], "Questa prova è già finita."),
                           (["set", "--resume", "r9"], "Non c'è nessuna prova con questo nome."), (["set", "--resume", "r1", OTHER], "Scegli un modello, oppure riprendi una prova.")):
            with self.subTest(argv=argv):
                self.assertEqual(italian(*argv), said)
        for held in (brain._only_one("r7"), batch.hold_lab("b7", batch.BatchError)):
            with held:
                self.assertEqual(italian("set", OTHER), "overgear sta misurando: premi Ferma, o riprova quando ha finito.")
        self.assertIsNone(brain.BrainError("an error of the program").italian)

    def test_set_is_refused_to_the_executor(self):
        self.new_run()
        os.environ[ENV_EXECUTOR] = "1"
        for argv in (["brain", "set", OTHER], ["brain", "set", "--resume", "r1"], ["brain-run", "r1"]):
            with self.subTest(argv=argv), self.jobs():
                code_, out, err = self.cli(*argv)
                self.assertEqual((code_, out, self.submitted), (1, "", []))
                self.assertIn("brain set is a call of Claude's: the executor of `exec` may not run it", err)
        self.assertEqual((os.listdir(os.path.join(self.lab, "brains")), self.engine.calls), (["r1"], []))

    def test_a_section_that_cannot_be_read_is_refused_before_the_check(self):
        self.configured(local_models={"patches": THIRD})
        self.assertRegex(self.refused("brain", "set", OTHER), "names the unknown kind 'patches'")

    def test_brain_shows_the_exams_and_a_brain_whose_file_is_gone(self):
        self.configured(local_models={"port": THIRD})
        self.graded(model=BRAIN, patch=[True, False])
        others = ["%s: %s (1 prova su 2, e1)" % (kind, BRAIN) for kind in drivers.KINDS if kind != "port"]
        self.assertEqual(self.cli("brain"), (0, "\n".join(["Il cervello di overgear è %s." % BRAIN, "port: %s (nessuna prova)" % THIRD, *others]) + "\n", ""))
        os.unlink(self.brain_file)
        code_, out, err = self.cli("brain")
        self.assertEqual((code_, err), (0, ""))
        self.assertEqual(out.splitlines()[0], "Il cervello di overgear è %s, ma il suo file non c'è più: scegline un altro con scripts/overgear brain set <modello>." % BRAIN)
        self.assertEqual(out.splitlines()[1], "port: %s (nessuna prova)" % THIRD)
        self.configured(model=None)
        self.assertEqual(self.cli("brain"), (0, "Overgear non ha un cervello: sceglilo con scripts/overgear brain set <modello>.\n", ""))
        self.configured(model="nobody-q4")  # never registered, or taken off the launcher's list
        self.assertRegex(self.cli("brain")[1], "^Il cervello di overgear è nobody-q4, ma il suo file non c'è più: ")


class PassedTest(BrainBase):
    """`brain.passed`: the models that can take the place of a brain that does not start, from the records of their checks."""

    def tried(self, model: str, *answers) -> str:
        """The id of the run of a `brain check` of the model."""
        brain_id = self.new_run(model)
        self.brain_run(*answers, brain_id=brain_id, check=True)
        return brain_id

    def test_a_check_keeps_its_record(self):
        path = Registry(self.config["data_dir"]).get(OTHER)["path"]
        record = brain.load(self.tried(OTHER))
        self.assertEqual((record["model"], record["state"], record["works"]["passed"], record["exams_run"], record["engine"]), (OTHER, "done", True, None, "strata-q4"))
        self.assertEqual(record["file"], {"path": path, "bytes": os.stat(path).st_size, "mtime_ns": os.stat(path).st_mtime_ns})
        self.assertEqual(sorted(os.listdir(os.path.join(self.lab, "brains", "r1"))), ["BRAIN.json", "works-1.log"])

    def test_the_brains_that_passed_come_newest_first(self):
        self.assertEqual(brain.passed(self.config), [])  # no model was ever checked
        os.makedirs(os.path.join(self.lab, "brains", "r7"))  # a run that was cut before it had its record
        for model in (BRAIN, OTHER, THIRD):  # r8, r9, r10
            self.tried(model)
        self.assertEqual(brain.passed(self.config), [THIRD, OTHER, BRAIN])
        self.tried(BRAIN)
        self.assertEqual(brain.passed(self.config), [BRAIN, THIRD, OTHER])
        self.tried(THIRD, "no tool, sorry\n")  # its newest check is the one that counts
        self.assertEqual(brain.passed(self.config), [BRAIN, OTHER])
        self.engine.holder = "r1"  # a check that was not made, because the card is taken, says nothing of the model
        self.tried(OTHER)
        self.assertEqual(brain.passed(self.config), [BRAIN, OTHER])

    def test_a_file_or_an_engine_that_changed_is_no_longer_a_brain_that_passed(self):
        registry, models = Registry(self.config["data_dir"]), os.path.join(self.scratch, "models")
        start = {"engine": "strata-q4", "options": {}, "config_patch": None}

        def longer(model, path):
            before = os.stat(path)
            with open(path, "ab") as stream:
                stream.write(bytes(32))
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))

        for n, (what, change) in enumerate((("another size", longer), ("another time", lambda model, path: os.utime(path, (1, 1))),
                                            ("another engine", lambda model, path: registry.set_start(model, {**start, "engine": "llama-vulkan"})), ("gone", lambda model, path: os.unlink(path)))):
            with self.subTest(what):
                path = fixtures.small_gguf(models, "whole-%d.gguf" % n)  # one that the launcher can read again after a change
                model = registry.add(registry.describe(path))["id"]
                self.tried(model)
                self.assertIn(model, brain.passed(self.config))  # no start is adopted for it: the launcher chooses the engine, as it did for the check
                registry.set_start(model, {**start, "options": {"max_context": 4096}})  # the same engine, built again or started otherwise
                self.assertIn(model, brain.passed(self.config))
                change(model, path)
                self.assertEqual(drivers.startable(self.config, model), what != "gone")
                self.assertNotIn(model, brain.passed(self.config))


class DocsTest(BrainBase):
    """REFERENCE.md explains every key and every state of BRAIN.json, as a run leaves it."""

    def test_the_keys_of_brain_json(self):
        told = section("REFERENCE.md", "Files of a brain") + section("REFERENCE.md", "BRAIN.json")
        self.graded(patch=[True])
        self.new_run()
        self.assertEqual(self.brain_run()[0], 0)
        record = brain.load("r1")
        names = {*record, *record["works"], *record["file"], *next(iter(record["kinds"].values())), "checking", "examining", "stopped", *brain.OVER, "works-<n>.log"}
        self.assertEqual(sorted(name for name in names if "`%s`" % name not in told), [])

    def test_the_exit_codes_and_the_numbers_are_the_codes(self):
        told = flat(section("REFERENCE.md", "overgear brain") + section("REFERENCE.md", "overgear brain-run"))
        for words in ("`%d`" % brain.KEPT_CODE, "%d minutes" % (brain.WORKS_TIMEOUT_S / 60), "%d s" % brain.SETTLE_S, "%d minutes" % brain.EXAMS_BUDGET_MINUTES, brain.PROMPT.split(". ")[0]):
            self.assertIn(words, told)


if __name__ == "__main__":
    unittest.main()

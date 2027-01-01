"""What the launcher knows of overgear (firemine/overgear_link.py) and answers on `/api/overgear`: the state it reads from the files that overgear's jobs write, and the presses that start
`scripts/overgear`, in whose place there is a script of the test here. That the two programs mean the same places and the same jobs is in tests/overgear/test_link.py."""
import contextlib
import datetime
import json
import os
import subprocess
import sys
import time
from unittest import mock

from firemine import overgear_link, supervisor

from . import helpers
from .test_httpd import ServerTest

# Written in place of scripts/overgear: it says in a file, a line a start, how it was started, and then does what the test asks
PROGRAM = """#!%(python)s
import json, os, sys, time
with open(%(starts)r, "a") as stream:
    stream.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "env": dict(os.environ), "leads": os.getsid(0) == os.getpid()}) + "\\n")
%(does)s
"""


class LinkTest(ServerTest):
    def setUp(self):
        super().setUp()
        self.link = self.app.overgear  # ServerTest gives it a campaign root and a program of the test's folder
        self.starts_file = os.path.join(self.dir, "starts")
        self.program("")
        with open("/proc/sys/kernel/random/boot_id") as stream:
            self.boot = stream.read().strip()

    def tearDown(self):
        self.go()  # no program outlives its test
        helpers.wait_until(lambda: not (self.link.state()["press"] or {}).get("running"))
        super().tearDown()

    def go(self) -> None:
        """What a program that `WAITS` waits for."""
        open(os.path.join(self.dir, "go"), "w").close()

    def program(self, does: str) -> None:
        with open(self.link.program, "w") as stream:
            stream.write(PROGRAM % {"python": sys.executable, "starts": self.starts_file, "does": does})
        os.chmod(self.link.program, 0o755)

    def starts(self) -> list:
        """How the program was started, once a start."""
        if not os.path.exists(self.starts_file):
            return []
        with open(self.starts_file) as stream:
            return [json.loads(line) for line in stream]

    def write(self, relative: str, holds) -> str:
        path = os.path.join(self.link.root, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as stream:
            stream.write(holds if isinstance(holds, bytes) else json.dumps(holds).encode())
        return path

    def job(self, dossier: str = "nano", number: int = 1, kind: str = "series", **more) -> str:
        """The file of a job that runs: its process is this one."""
        return self.write("%s/jobs/j%d.json" % (dossier, number), {
            "id": "j%d" % number, "argv": [kind, "run", dossier], "pid": os.getpid(), "pid_start": supervisor.start_ticks(os.getpid()), "pgid": os.getpid(), "scope": None,
            "boot_id": self.boot, "state": "running", "started": "2026-12-22T0%d:00:00+01:00" % number, "log": "x", "status": None, **more})

    def adoption(self, campaign: str = "nano", **more) -> str:
        return self.write("%s/adopt/PREVIOUS.json" % campaign, {"model_id": "m", "start": None, "adopting": {}, "heading": "x", "at": "2026-12-22T05:00:00+01:00",
                                                                "pid": os.getpid(), "pid_start": supervisor.start_ticks(os.getpid()), **more})

    def upgrade(self, number: int = 1, state: str = "running", **more) -> str:
        """The record of an upgrade, with what the page reads of it."""
        return self.write("lab/upgrades/u%d/UPGRADE.json" % number, {
            "id": "u%d" % number, "state": state, "asked": {"words": "Gemma %d" % number, "campaign": None}, "steps": [], "ask": None, "child": None, "notices": [], "waits_for": None,
            "installed": None, **more})

    def question(self, number: int = 1, asked: int = 2, answers=("Riprova", "Lascia stare, resta il modello di prima"), what: str = "failed") -> dict:
        return {"id": "u%d-q%d" % (number, asked), "what": what, "says": "Che faccio?", "names": {}, "answers": list(answers)}

    def state(self) -> dict:
        status, payload, _ = self.request("GET", "/api/overgear")
        self.assertEqual(status, 200, payload)
        return payload

    def ended(self) -> dict:
        """The press, once its program has ended."""
        self.assertTrue(helpers.wait_until(lambda: not self.link.state()["press"]["running"]))
        return self.state()["press"]


class StateTest(LinkTest):
    def test_the_state_reads_files_and_starts_no_program(self):
        gone = subprocess.Popen(["true"])
        gone.wait()
        self.job()
        self.job(number=2, state="done")
        self.job(number=3, pid=gone.pid, pid_start=1)  # killed: nobody wrote its end
        self.job(number=4, pid_start=supervisor.start_ticks(os.getpid()) - 1)  # its number is another process's now
        self.job(number=5, boot_id="b0070002-0000-4000-8000-000000000000")
        self.job(number=6, pid=None, pid_start=None)  # its process is about to start
        self.assertEqual(self.state(), {"works": [{"kind": "series", "name": "nano", "says": "confronto delle velocità", "since": "2026-12-22T01:00:00+01:00"}],
                                        "paused": None, "reserved": None, "upgrades": [], "press": None, "alarms": [], "mend": None, "night": None})
        self.assertEqual(self.starts(), [])

    def test_the_works_are_told_from_the_one_that_began_first(self):
        self.job("lab/bumps/p1", 3, "bump-run")
        self.job("nano", 1, "improve-run")
        self.job("duels/d1", 2, "tomorrow-run")
        self.assertEqual([(work["name"], work["says"]) for work in self.state()["works"]],
                         [("nano", "ricerca di velocità"), ("d1", "lavoro «tomorrow-run»"), ("p1", "passaggio a un motore più nuovo")])

    def test_an_adoption_is_a_work_while_its_process_lives(self):
        self.adoption()
        self.adoption("cut", pid_start=1)
        self.assertEqual(self.state()["works"], [{"kind": "adopt", "name": "nano", "says": "installazione del modello", "since": "2026-12-22T05:00:00+01:00"}])

    def test_the_card_is_said_to_be_used_only_when_no_work_tells_why(self):
        self.assertIsNone(self.state()["reserved"])
        held = self.app.reserve_gpu("another", "its own reason", 60)
        self.assertIsNone(self.state()["reserved"])
        self.app.release_gpu(held["id"])
        self.app.reserve_gpu("overgear", "overgear machine", 60)
        self.assertEqual(self.state()["reserved"], "overgear machine")
        self.job()
        state = self.state()
        self.assertEqual((state["reserved"], len(state["works"])), (None, 1))

    def test_a_file_that_cannot_be_read_hides_no_other(self):
        for number, holds in enumerate((b"", b"{half", b"\xff", [1], None, {}, {"state": "running", "boot_id": self.boot}, {"state": "running", "boot_id": self.boot, "pid": "x", "argv": []}), 1):
            self.write("broken/jobs/j%d.json" % number, holds)
        self.write("broken/adopt/PREVIOUS.json", [])
        self.write("lab/PAUSED.json", b"{")
        self.job()
        state = self.state()
        self.assertEqual(([work["name"] for work in state["works"]], state["paused"]), (["nano"], None))

    def test_a_file_is_read_again_only_when_it_changed(self):
        path = self.job()
        self.job(number=2, state="done")
        self.assertEqual(len(self.link.state()["works"]), 1)
        with mock.patch.object(overgear_link.json, "load", side_effect=json.load) as reading:
            self.link.state()
            self.assertEqual(reading.call_count, 0)
            self.job(state="failed", finished="2026-12-22T02:00:00+01:00")
            os.utime(path, ns=(1, 1))
            self.assertEqual(self.link.state()["works"], [])
            self.assertEqual(reading.call_count, 1)


class NightStateTest(LinkTest):
    """What overgear did alone."""

    def night(self, number: int, *steps: dict, state: str = "done", says: str | None = "Ho provato 1 cosa.", page: str | None = "# Cosa ha fatto\n") -> None:
        self.write("lab/nights/n%d/NIGHT.json" % number, {"id": "n%d" % number, "state": state, "says": says, "steps": list(steps)})
        if page is not None:
            self.write("lab/nights/n%d/NIGHT.md" % number, page.encode())

    def test_the_page_of_the_last_night_is_in_the_state(self):
        now = time.time()
        landed = {"kind": "repair", "says": "Corregge il conto.", "state": "done", "undo": ["clues", "x-1"], "undone": None, "ended": datetime.datetime.fromtimestamp(now).astimezone().isoformat()}
        self.night(9, landed, {**landed, "undone": "x"}, {**landed, "ended": "2026-01-01T09:00:00+01:00"}, {**landed, "undo": None})
        self.night(10, {**landed, "says": "Un'altra."}, page="è" * 30000)
        self.night(11, page=None, says=None, state="stopped")
        os.unlink(os.path.join(self.link.root, "lab/nights/n11/NIGHT.json"))
        self.assertEqual(self.state()["night"], {"id": "n10", "state": "done", "says": "Ho provato 1 cosa.", "text": "è" * 20000,
                                                 "undo": [{"night": "n10", "step": 1, "says": "Un'altra."}, {"night": "n9", "step": 1, "says": "Corregge il conto."}]})
        self.assertEqual(self.starts(), [])

    def test_a_night_that_works_is_the_only_work_with_the_words_of_its_step(self):
        self.night(3, {"says": "Il tentativo di rendere più veloce Nano", "state": "running"}, state="running", says=None)
        self.job("lab/nights/n3", 2, "night-run")
        self.job("nano", 1, "improve-run")
        state = self.state()
        self.assertEqual([(work["kind"], work["name"], work["says"]) for work in state["works"]], [("night-run", "Il tentativo di rendere più veloce Nano", "miglioramenti")])
        self.assertEqual(state["night"]["says"], "Il tentativo di rendere più veloce Nano")

    def test_why_no_night_begins_is_said(self):
        self.write("lab/nights/HELD.json", {"at": "x", "says": "Il PC si è spento due volte in 24 ore."})
        self.assertEqual(self.state()["night"], {"id": None, "state": None, "says": "Il PC si è spento due volte in 24 ore.", "text": "", "undo": []})
        self.night(1)
        self.assertEqual(self.state()["night"]["says"], "Il PC si è spento due volte in 24 ore.")


class UpgradeStateTest(LinkTest):
    def test_the_open_upgrades_are_shown_and_the_newest_when_it_has_ended(self):
        for number, state in enumerate(("done", "waits", "stopped", "paused", "failed", "asks", "running", "done"), 1):
            self.upgrade(number, state)
        self.upgrade(10, "tomorrow")
        self.assertEqual([(doc["id"], doc["state"]) for doc in self.state()["upgrades"]], [("u10", "tomorrow"), ("u7", "running"), ("u6", "asks"), ("u4", "paused"), ("u2", "waits")])
        self.assertEqual(self.state()["upgrades"][0]["asked"]["words"], "Gemma 10")  # the record, as it is
        self.assertEqual(self.starts(), [])

    def test_a_half_written_file_is_left_out(self):
        for number, holds in enumerate((b"", b'{"state": "run', b"\xff", [1], None, {}, {"state": 3}), 1):
            self.write("lab/upgrades/u%d/UPGRADE.json" % number, holds)
        self.write("lab/upgrades/uno/UPGRADE.json", {"state": "running"})
        self.assertEqual(self.state()["upgrades"], [])
        self.upgrade(1, "waits")
        self.assertEqual([doc["id"] for doc in self.state()["upgrades"]], ["u1"])

    def test_an_upgrade_that_installs_is_an_adoption_in_the_strip(self):
        self.job("lab/upgrades/u1", 1, "upgrade-run")
        self.job("nano", 2, "series")  # what works for it is not told beside it
        self.adoption()
        for argv, kind in ((["adopt", "nano"], "adopt"), (["bump", "adopt", "p1"], "adopt"), (["bump", "commit", "p1"], "adopt"), (["bump", "undo", "p1"], "adopt"),
                           (["bump", "run", "p1"], "upgrade-run"), (["duel", "run", "d1"], "upgrade-run"), (["bump"], "upgrade-run"), ([], "upgrade-run"), (None, "upgrade-run")):
            with self.subTest(argv=argv):
                self.upgrade(child=argv and {"argv": argv, "pgid": 1, "start_ticks": 1, "job": None})
                self.assertEqual(self.state()["works"], [{"kind": kind, "name": "Gemma 1", "says": "aggiunta di un modello", "since": "2026-12-22T01:00:00+01:00"}])
        self.upgrade(asked={"words": None, "campaign": "nano"})  # a campaign that was taken up in place of a name
        self.assertEqual(self.state()["works"][0]["name"], "nano")

    def test_an_upgrade_whose_runner_is_gone_is_not_alive(self):
        self.upgrade()
        self.assertEqual([doc["alive"] for doc in self.state()["upgrades"]], [False])
        self.job("lab/upgrades/u1", 1, "upgrade-run", pid_start=1)
        self.job("lab/upgrades/u2", 1, "upgrade-run")  # another one's
        self.assertEqual([doc["alive"] for doc in self.state()["upgrades"]], [False])
        self.job("lab/upgrades/u1", 2, "upgrade-run")
        self.assertEqual([doc["alive"] for doc in self.state()["upgrades"]], [True])


class MendStateTest(LinkTest):
    """The repair of an engine, from the record that overgear's `mend` keeps of it (`<campaign root>/lab/mend/MEND.json`)."""

    LOST = "Non sono riuscito a sistemare il motore di Nano: "
    CUT = LOST + "la riparazione si è fermata prima della fine."

    def mend(self, state: str = "mending", **more) -> None:
        self.write("lab/mend/MEND.json", {
            "engine": "strata-q4", "whose": "di Nano", "part": "python", "names": [], "state": state, "says": "le parole di " + state, "why": None, "log": "x", "job": "j1", "pid": os.getpid(),
            "pid_start": supervisor.start_ticks(os.getpid()), "boot_id": self.boot, "started": self.ago(300), "finished": None, **more})

    @staticmethod
    def ago(seconds: float) -> str:
        return (datetime.datetime.now().astimezone() - datetime.timedelta(seconds=seconds)).isoformat(timespec="seconds")

    def shown(self):
        return self.state()["mend"]

    def test_the_repair_is_shown_while_it_waits_and_runs_and_for_a_while_after(self):
        self.assertIsNone(self.shown())
        for state in ("waits", "mending"):
            self.mend(state, started=self.ago(90000))  # a repair may wait for days
            self.assertEqual(self.shown(), {"engine": "strata-q4", "state": state, "says": "le parole di " + state})
        for state, seconds in (("done", 600), ("failed", 86400), ("stopped", 86400)):
            for off, there in ((-30, True), (30, False)):
                with self.subTest(state=state, off=off):
                    self.mend(state, pid_start=1, started=self.ago(200000), finished=self.ago(seconds + off))
                    self.assertEqual(self.shown(), {"engine": "strata-q4", "state": state, "says": "le parole di " + state} if there else None)
        self.mend("failed", pid_start=1, started=self.ago(60))  # with no end of its own the hours count from its beginning
        self.assertEqual(self.shown()["state"], "failed")
        for holds in (b"{half", [], {"state": "tomorrow"}, {"state": "done"}, {"state": "done", "finished": "x"}, {"state": "failed", "finished": 3}):
            self.write("lab/mend/MEND.json", holds)
            self.assertIsNone(self.shown())
        self.assertEqual(self.starts(), [])

    def test_a_repair_whose_process_is_gone_is_shown_as_failed(self):
        off = self.LOST + "il PC si è spento mentre lavorava: premi Sistema adesso per riprovare."
        other = "b0070002-0000-4000-8000-000000000000"
        for state, more, says in (("mending", {"pid_start": 1}, self.CUT), ("waits", {"pid_start": 1}, self.CUT), ("mending", {"boot_id": other}, off), ("waits", {"boot_id": other}, None),
                                  ("mending", {"pid_start": 1, "started": self.ago(90000)}, None)):
            with self.subTest(state=state, **more):
                self.mend(state, **more)
                self.assertEqual(self.shown(), says and {"engine": "strata-q4", "state": "failed", "says": says})

    def test_the_job_of_a_repair_is_a_work_named_by_the_engine(self):
        """So `Ferma` is there to stop it. Its folder has one name for every engine, which says nothing to him."""
        self.job("lab/mend", 1, "mend")
        self.mend("waits")
        work = {"kind": "mend", "name": "di Nano", "says": "riparazione del motore", "since": "2026-12-22T01:00:00+01:00"}
        self.assertEqual(self.state()["works"], [work])
        self.write("lab/mend/MEND.json", b"{half")
        self.assertEqual(self.state()["works"], [{**work, "name": "mend"}])

    def test_a_repair_that_an_upgrade_makes_is_shown_as_running(self):
        """It is a step of that work and has no job file of its own: only its process says that it lives."""
        self.mend(job=None)
        self.assertEqual(self.shown()["state"], "mending")
        self.assertFalse(os.path.exists(os.path.join(self.link.root, "lab/mend/jobs")))


class PressTest(LinkTest):
    WAITS = 'while not os.path.exists(os.path.join(os.path.dirname(sys.argv[0]), "go")): time.sleep(0.01)\n'

    def press(self, action: str, expected: int = 202, **more):
        status, payload, _ = self.request("POST", "/api/overgear/" + action, **more)
        self.assertEqual(status, expected, payload)
        return payload

    def test_pause_answers_at_once_while_the_program_runs(self):
        self.program(self.WAITS + 'print("overgear finisce l\'installazione in corso, poi si ferma.")\nprint("overgear è fermo: la scheda video è libera.\\n")')
        self.job()
        asked = time.monotonic()
        with contextlib.chdir(self.dir):  # wherever the launcher runs
            state = self.press("pause")
        self.assertLess(time.monotonic() - asked, helpers.patient(1))
        self.assertEqual((state["press"]["action"], state["press"]["running"], state["press"]["code"], len(state["works"])), ("pause", True, None, 1))
        for again in ("pause", "resume"):  # a second press, or one from the other page
            self.assertEqual(self.error_code(self.press(again, 409)), "overgear_busy")
        self.go()
        press = self.ended()
        self.assertEqual((press["action"], press["code"], press["says"]), ("pause", 0, "overgear è fermo: la scheda video è libera."))
        self.assertEqual([(start["argv"], start["cwd"], start["leads"]) for start in self.starts()], [(["pause"], self.app.config["repo_root"], True)])
        self.press("resume")
        self.assertEqual(self.ended()["action"], "resume")
        self.assertEqual([start["argv"] for start in self.starts()], [["pause"], ["resume"]])

    def test_a_foreign_page_is_refused_on_every_method(self):
        here = "127.0.0.1:%d" % self.port
        for method, path in (("GET", "/api/overgear"), ("HEAD", "/api/overgear"), ("POST", "/api/overgear/pause"), ("POST", "/api/overgear/resume"), ("POST", "/api/overgear/add"),
                             ("POST", "/api/overgear/answer"), ("POST", "/api/overgear/brain"), ("POST", "/api/overgear/mend")):
            for headers in ({"Origin": "http://evil.example"}, {"Origin": "http://127.0.0.1:1"}, {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"},
                            {"Origin": "http://" + here, "Sec-Fetch-Site": "cross-site"}):
                with self.subTest(method=method, path=path, **headers):
                    status, payload, _ = self.request(method, path, headers=headers)
                    self.assertEqual(status, 403, payload)
                    if method != "HEAD":
                        self.assertEqual(self.error_code(payload), "forbidden_origin")
        self.assertEqual((self.starts(), self.link.state()["press"]), ([], None))
        for headers in ({}, {"Sec-Fetch-Site": "none"}, {"Sec-Fetch-Site": "same-origin"}, {"Origin": "http://" + here, "Sec-Fetch-Site": "same-origin"}):
            with self.subTest(**headers):
                self.assertEqual(self.request("GET", "/api/overgear", headers=headers)[0], 200)
        self.press("pause", headers={"Origin": "http://" + here, "Sec-Fetch-Site": "same-origin"})

    def test_a_press_has_no_variables_of_a_driver(self):
        """The launcher may have been started by a session of Claude Code or by a job of overgear, whose variables would make overgear refuse the command or take itself for the driver's."""
        with mock.patch.dict(os.environ, {"OVERGEAR_EXECUTOR": "1", "OVERGEAR_JOB": "/x", "ANTHROPIC_BASE_URL": "http://127.0.0.1:1", "ANTHROPIC_MODEL": "m", "KEPT": "yes"}):
            self.press("pause")
            self.ended()
        env = self.starts()[0]["env"]
        self.assertEqual([name for name in env if name.startswith(("ANTHROPIC_", "OVERGEAR_"))], [])
        self.assertEqual((env["KEPT"], env["PATH"]), ("yes", os.environ["PATH"]))

    def test_a_program_that_fails_says_its_last_line(self):
        for does, code, says in (
                # what it printed before the error must not come after it in the log
                ('print("overgear finisce l\'installazione in corso, poi si ferma.")\nprint("overgear: premi di nuovo Ferma\\n", file=sys.stderr)\nsys.exit(1)', 1, "premi di nuovo Ferma"),
                ('print("è" * 500)\nsys.exit(3)', 3, "è" * 400),
                ("os.kill(os.getpid(), 9)", -9, None)):  # and it says nothing of the program before it
            with self.subTest(says=says):
                self.program(does)
                self.press("pause")
                press = self.ended()
                self.assertEqual((press["code"], press["says"]), (code, says))
        self.assertIn("overgear pause: exit code 1: premi di nuovo Ferma", self.log_lines())

    def test_a_program_that_cannot_start_is_a_press_that_failed(self):
        os.chmod(self.link.program, 0o644)
        press = self.press("pause")["press"]
        self.assertEqual((press["running"], press["code"]), (False, None))
        self.assertIn(self.link.program, press["says"])
        self.program("")
        self.press("pause")  # and the next one is not kept out by it
        self.assertEqual(self.ended()["code"], 0)

    def test_the_time_of_a_press_is_the_one_of_its_end(self):
        """The page tells a failure for ten minutes, and a pause may wait for an adoption for longer than that."""
        self.program(self.WAITS)
        with mock.patch.object(overgear_link, "_now", return_value="2026-12-22T01:00:00+01:00"):
            self.assertEqual(self.press("pause")["press"]["at"], "2026-12-22T01:00:00+01:00")
        self.go()
        self.assertNotEqual(self.ended()["at"], "2026-12-22T01:00:00+01:00")

    def test_a_word_that_is_no_press_is_not_found(self):
        self.assertEqual(self.error_code(self.press("adopt", 404)), "not_found")
        self.assertEqual(self.error_code(self.press("--help", 404)), "not_found")
        status, payload, _ = self.request("GET", "/api/overgear/pause")
        self.assertEqual((status, self.error_code(payload)), (405, "method_not_allowed"))
        self.assertEqual(self.starts(), [])

    def test_a_pause_is_known_after_the_launcher_restarted(self):
        self.write("lab/PAUSED.json", {"at": "2026-12-22T06:30:00+01:00", "works": [{"dossier": "nano", "argv": ["series", "run", "nano", "s1"]}], "batches": []})
        again = overgear_link.Link(self.app.config, self.app.log, self.app.gpu_reservation, lambda model_id: False, list)
        again.root = self.link.root
        self.assertEqual(again.state(), {"works": [], "paused": "2026-12-22T06:30:00+01:00", "reserved": None, "upgrades": [], "press": None, "alarms": [], "mend": None, "night": None})
        os.unlink(os.path.join(self.link.root, "lab/PAUSED.json"))
        self.assertIsNone(again.state()["paused"])

    # ------------------------------------------------------------ a model, its questions and the brain

    def refused(self, action: str, body: dict, status: int) -> str:
        return self.error_code(self.press(action, status, body=body))

    def argv(self, action: str, body: dict) -> list:
        """What the program was started with for this press."""
        self.press(action, body=body)
        self.assertEqual(self.ended()["code"], 0)
        return self.starts()[-1]["argv"]

    def test_a_press_starts_a_night(self):
        self.assertEqual(self.argv("night", {}), ["--after-power-off", "night"])
        self.assertEqual(self.argv("night", {"minutes": "; ls"}), ["--after-power-off", "night"])

    def test_a_press_names_a_night_and_a_step(self):
        self.assertEqual(self.argv("undo", {"night": "n3", "step": 2}), ["night", "--undo", "n3", "2"])
        before = len(self.starts())
        for night, step in (("../n3", 1), ("n3 --due", 1), ("n3\n", 1), ("n\u0663", 1), ("--due", 1), (3, 1), (None, 1), ("n3", 0), ("n3", -1), ("n3", "2"), ("n3", 1.0), ("n3", True), ("n3", None)):
            with self.subTest(night=night, step=step):
                self.assertEqual(self.refused("undo", {"night": night, "step": step}, 400), "bad_request")
        self.assertEqual(len(self.starts()), before)

    def test_what_he_types_stays_one_word(self):
        for words in ("; rm -rf ~", "--discard", 'a "b" $(c)', "-", "è `id` | x > /tmp/y", "Gemma 4\u00a0E4B"):
            with self.subTest(words=words):
                self.assertEqual(self.argv("add", {"words": " %s \n" % words}), ["upgrade", "--", words])
        self.assertEqual(self.argv("add", {"words": "--quant", "quant": "Q4_K_M", "context": 131072, "brain": True}),
                         ["upgrade", "--quant", "Q4_K_M", "--context", "131072", "--brain", "--", "--quant"])
        self.assertEqual(self.argv("add", {"words": "x", "quant": None, "context": None, "brain": False}), ["upgrade", "--", "x"])

    def test_what_the_fields_do_not_take_is_a_400(self):
        for body in ({}, {"words": ""}, {"words": "  "}, {"words": 3}, {"words": ["a"]}, {"words": "x" * 201}, {"words": "a\nb"}, {"words": "a\x00b"}, {"words": "a\x1b[0m"}, {"words": "\ud800"},
                     *({"words": "x", "quant": quant} for quant in ("", "Q", "--brain", "Q4 K", "Q4\n", "Q" * 25, 4)),
                     *({"words": "x", "context": context} for context in (0, 1023, 1048577, "4096", 4096.0, True)), {"words": "x", "brain": "yes"}):
            with self.subTest(body=body):
                self.assertEqual(self.refused("add", body, 400), "bad_request")
        self.assertEqual((self.starts(), self.link.state()["press"]), ([], None))
        self.argv("add", {"words": "x" * 200, "quant": "Q8", "context": 1024})
        self.argv("add", {"words": "x", "quant": "Q" * 24, "context": 1048576})

    def test_a_second_name_waits_for_the_first(self):
        for state in ("running", "asks", "paused"):
            with self.subTest(state=state):
                self.upgrade(1, state)
                self.upgrade(2, "done")
                self.assertEqual(self.refused("add", {"words": "x"}, 409), "upgrade_open")
        self.assertEqual(self.starts(), [])

    def test_a_waiting_upgrade_keeps_nobody_out(self):
        for number, state in enumerate(("waits", "failed", "stopped", "done"), 1):
            self.upgrade(number, state)
        self.assertEqual(self.argv("add", {"words": "x"}), ["upgrade", "--", "x"])

    def test_an_answer_is_given_by_its_number(self):
        self.upgrade(3, "waits", ask=self.question(3))
        self.upgrade(4, "done", ask=self.question(4, 1, ("Cancella i file che non servono (3 GB)", "Tieni tutto"), "discard"))
        self.assertEqual(self.argv("answer", {"upgrade": "u3", "ask": "u3-q2", "answer": 2}), ["upgrade", "--answer", "u3", "u3-q2", "2"])
        self.assertEqual(self.argv("answer", {"upgrade": "u4", "ask": "u4-q1", "answer": 1}), ["upgrade", "--answer", "u4", "u4-q1", "1"])

    def test_an_old_press_starts_nothing(self):
        self.upgrade(1, "asks", ask=self.question(1, 2))
        self.upgrade(2, "running")
        for upgrade, ask in (("u1", "u1-q1"), ("u2", "u2-q1"), ("u2", None), ("u9", "u9-q1"), (None, None), ("../u1", "u1-q2"), (["u1"], "u1-q2")):
            with self.subTest(upgrade=upgrade, ask=ask):
                self.assertEqual(self.refused("answer", {"upgrade": upgrade, "ask": ask, "answer": 1}, 409), "question_changed")
        self.assertEqual((self.starts(), self.link.state()["press"]), ([], None))

    def test_an_answer_the_question_lacks_is_a_400(self):
        self.upgrade(1, "asks", ask=self.question())
        for number in (0, 3, -1, "1", 1.0, True, None):
            with self.subTest(number=number):
                self.assertEqual(self.refused("answer", {"upgrade": "u1", "ask": "u1-q2", "answer": number}, 400), "no_such_answer")
        self.assertEqual(self.starts(), [])

    def test_the_brain_is_a_model_that_is_registered(self):
        for model in ("nope", "", None, ["x"]):
            with self.subTest(model=model):
                self.assertEqual(self.refused("brain", {"model": model}, 404), "unknown_model")
        self.assertEqual(self.starts(), [])
        model_id = self.register_dense()["id"]
        self.assertEqual(self.argv("brain", {"model": model_id}), ["brain", "set", "--", model_id])

    # ------------------------------------------------------------ the repair of an engine

    def broken(self, *engines: str):
        """These engines lost a part, and models start on them."""
        said = [{"engine": engine, "whose": "di Nano", "part": "python", "names": [], "text": "Il motore di Nano non parte."} for engine in engines]
        return mock.patch.object(self.app, "broken_engines", return_value=said)

    def test_a_press_mends_one_engine_by_its_name(self):
        repository = os.path.join(self.dir, "repository")  # one whose overgear can mend an engine
        os.makedirs(os.path.join(repository, "overgear"))
        open(os.path.join(repository, "overgear", "mend.py"), "w").close()
        self.app.config["repo_root"] = repository
        with self.broken("strata", "strata-nemochonk"):
            self.assertEqual(self.argv("mend", {"engine": "strata-nemochonk"}), ["--after-power-off", "mend", "--", "strata-nemochonk"])

    def test_a_name_that_no_alarm_has_starts_nothing(self):
        self.limits.return_value = "Il limite manca."  # an alarm that no press can mend, about ""
        with self.broken("strata"):
            for body in ({"engine": "x; rm -rf ~"}, {"engine": "--here"}, {"engine": "llama-vulkan"}, {"engine": ""}, {"engine": None}, {"engine": ["strata"]}, {}):
                with self.subTest(**body):
                    self.assertEqual(self.refused("mend", body, 404), "not_broken")
        self.assertEqual(self.refused("mend", {"engine": "strata"}, 404), "not_broken")  # mended meanwhile
        self.assertEqual((self.starts(), self.link.state()["press"]), ([], None))

    def test_a_foreign_page_does_not_mend(self):
        with self.broken("strata"):
            for headers in ({"Origin": "http://evil.example"}, {"Sec-Fetch-Site": "cross-site"}):
                status, payload, _ = self.request("POST", "/api/overgear/mend", {"engine": "strata"}, headers=headers)
                self.assertEqual((status, self.error_code(payload)), (403, "forbidden_origin"))
        self.assertEqual(self.starts(), [])

    def test_a_press_knows_the_log_that_it_writes_in(self):
        self.program('print("il resto è nel log")')
        self.press("resume")
        self.ended()
        with open(self.starts()[0]["env"]["FIREMINE_PRESS_LOG"], encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "il resto è nel log\n")

    # a search: it starts a process of its own, and says in a file what ended it
    SEARCHES = """
import signal, subprocess
if sys.argv[1] == "upgrade":
    child = subprocess.Popen(["sleep", "60"])
    def end(number, frame):
        child.wait()  # the signal is for the whole group
        with open(%(ends)r, "a") as stream:
            stream.write("%%d\\n" %% child.returncode)
        time.sleep(0.3)
        sys.exit(1)
    signal.signal(signal.SIGTERM, %(end)s)
    print("Cerco...", flush=True)
    while True: time.sleep(0.05)
print("fermo", len(open(%(starts)r).readlines()))
"""

    def search(self, end: str = "end") -> str:
        """Start an `add` whose program searches until it is told to stop; the file with what became of its child."""
        ends = os.path.join(self.dir, "ends")
        self.program(self.SEARCHES % {"ends": ends, "starts": self.starts_file, "end": end})
        press = self.press("add", body={"words": "Gemma 4"})["press"]
        self.assertEqual((press["action"], press["words"], press["running"]), ("add", "Gemma 4", True))
        self.assertTrue(helpers.wait_until(lambda: self.link.state()["press"]["says"] == "Cerco..."))
        return ends

    def test_a_pause_ends_a_search_that_runs(self):
        ends = self.search()
        for action, body in (("resume", None), ("add", {"words": "x"}), ("answer", {"upgrade": "u1", "ask": "u1-q1", "answer": 1})):
            self.assertEqual(self.refused(action, body, 409), "overgear_busy")
        press = self.press("pause")["press"]
        self.assertEqual((press["action"], press["running"], press["code"]), ("pause", True, None))
        self.assertEqual(self.refused("pause", None, 409), "overgear_busy")
        press = self.ended()
        self.assertEqual((press["action"], press["code"], press["says"]), ("pause", 0, "fermo 2"))  # it began when the search had ended
        with open(ends) as stream:
            self.assertEqual(stream.read(), "-15\n")
        self.assertEqual([start["argv"] for start in self.starts()], [["upgrade", "--", "Gemma 4"], ["pause"]])

    def test_a_search_that_does_not_end_is_killed(self):
        with mock.patch.object(overgear_link, "ADD_STOP_S", 0.3):
            self.search(end="signal.SIG_IGN")
            self.press("pause")
            press = self.ended()
        self.assertEqual((press["action"], press["code"], press["says"]), ("pause", 0, "fermo 2"))
        self.assertIn("overgear add: stopped by a press of pause: exit code -9", self.log_lines())

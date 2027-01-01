"""The user's first two days, whole: a model from its name to the chat, and a PC that goes off by itself twice. The third day is in test_third_day.py.

What he does he does on the page: each press goes through `firemine.overgear_link.Link.press`, and the words that it would start are run by `cli.main` in this process, as its program would run them. What he sees is `Link.state`
and the notices of the desktop. The machine whose clock and boots a test moves is that of test_again.py; the site, the disk and the phases of a campaign, whose jobs are played, are those of test_settle.py.
No engine, no network, no `systemctl` and no real notice.
"""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
import unittest
from unittest import mock

from firemine import overgear_link
from firemine.registry import Registry
from overgear import cli, fsio, gate, pause, powerlog, upgrade

from . import fast
from .test_again import AgainBase
from .test_settle import PhasesBase, read
from .test_upgrade import KEEP, LAST, MADE_ROOM, Killed, slurp

WORDS = "Test Model 7B"
SLUG = "test-model-7b-heretic-q4-k-m"
RUNS = [["upgrade-run", "u1"]]


class DaysBase(PhasesBase, AgainBase):
    """His PC, with the page open. `measured_arms` has the arms that each job of a series measured, `meets` what happens while the next job of a series runs, by the name of the series."""

    def setUp(self):
        super().setUp()
        self.measured_arms, self.meets, self.pressing = [], {}, []
        self.link = overgear_link.Link({"repo_root": "/nowhere", "state_dir": os.path.join(self.work, "state")}, lambda text: None, lambda: None,
                                       lambda model_id: Registry(self.launcher_config["data_dir"]).get(model_id) is not None, list)
        os.makedirs(os.path.dirname(self.link._output))
        self.begun, self.signals = [], []  # the programs that the link starts, and the signals that it sends to the one that runs
        for owner, name, value in ((overgear_link, "_boot_id", self.boot), (self.link, "_start", self.begun.append), (self.link, "_signal", lambda process, number: self.signals.append(number)), (self.hands, "wait", self.wait),
                                   (upgrade, "POLL_S", 0.02), (pause, "POLL_S", 0.02), (upgrade, "STOP_S", fast.HANG_S)):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    # ---- the page

    def page(self) -> dict:
        return self.link.state()

    def card(self) -> dict:
        """The newest upgrade as the page shows it."""
        return self.page()["upgrades"][0]

    def press(self, action: str, **body) -> str | None:
        """The line that the page shows when the program of the press has ended (`Link._start` and `Link._follow`, which run it as a process of its own)."""
        self.link.press(action, body)
        while self.begun:
            press, self.link._process = self.link._press, object()
            code, out, err = self.run_program(self.begun.pop(0))
            with self.link._lock:
                self.link._process = None
                fsio.write_text(self.link._output, out + err)
                if self.link._press is press:
                    self.link._ended(code, self.link._last_line())
                else:  # `Ferma`, pressed while a search ran, takes its place
                    self.link._later.cancel()
                    self.link._start([self.link.program, self.link._press["action"]])
        done = self.page()["press"]
        if done["code"]:  # the page shows the line of a press that did not end well
            self.plain(done["says"], WORDS)
        return done["says"]

    def run_program(self, argv: list) -> tuple:
        self.assertEqual(argv[0], self.link.program)
        powerlog._EXAMINED.clear()  # another process each time
        with mock.patch.dict(os.environ, {cli.PRESS_LOG: self.link._output}):
            return self.run_command(*argv[1:])

    def answers(self, words: str) -> str | None:
        """He presses the answer that begins with these words."""
        card = self.card()
        number, = [number for number, answer in enumerate(card["ask"]["answers"], 1) if answer.startswith(words)]
        return self.press("answer", upgrade=card["id"], ask=card["ask"]["id"], answer=number)

    def stops_here(self) -> None:
        """He presses `Ferma` while something works: the press waits for its end, and what works is cut where it is."""
        presses = threading.Thread(target=self.press, args=("pause",))
        self.pressing.append(presses)
        presses.start()
        time.sleep(fast.LIVES_S)  # until the pause cuts it

    def is_stopped(self) -> None:
        """What he sees once the press has ended: it says so, nothing works, and `Continua` is there."""
        for presses in self.pressing:
            presses.join(fast.HANG_S)
            self.assertFalse(presses.is_alive())
        self.pressing.clear()
        page = self.page()
        self.assertEqual((page["works"], bool(page["paused"]), page["press"]["code"], page["press"]["says"]), ([], True, 0, "overgear è fermo: la scheda video è libera."))
        self.assertEqual((page["upgrades"][0]["state"], page["upgrades"][0]["ask"]["answers"]), ("paused", ["Continua", LAST]))

    # ---- the jobs

    def submit(self, made, argv: list) -> str:
        """A job that runs. That of a series which something happens to is a process of its own, which can be stopped; any other one is this process."""
        self.started.append([str(word) for word in argv])
        pid, group = os.getpid(), 1
        if argv[0] == "series" and argv[3] in self.meets:
            process = subprocess.Popen(["sleep", str(fast.LIVES_S)], start_new_session=True)
            self.addCleanup(process.wait)
            self.addCleanup(process.kill)
            threading.Thread(target=process.wait, daemon=True).start()
            pid = group = process.pid
        path = self.job(made.dir, self.started[-1], state="running", pid=pid, pgid=group, pid_start=gate.start_ticks(pid), boot_id=self.boot(), started=self.now(), finished=None, exit_code=None)
        made.add_job(os.path.basename(path).removesuffix(".json"))
        return os.path.basename(path).removesuffix(".json")

    def wait(self, dossier, job_id: str) -> int:
        self.hands.waited.append((dossier.state["slug"], job_id))
        path = os.path.join(dossier.dir, "jobs", job_id + ".json")
        job = read(path)
        if job["argv"][0] == "series" and job["argv"][3] in self.meets:
            meets, directory = self.meets.pop(job["argv"][3]), os.path.join(dossier.dir, "series", job["argv"][3])
            arms = [arm["name"] for arm in read(directory, "SERIES.json")["arms"]]
            self.measured_arms.append((job["argv"][3], arms[:1]))
            fsio.write_json(os.path.join(directory, "progress.json"), {"finished": arms[:1], "timing": {}, "disturbed": {}, "running": arms[1]})  # the first arm has its result, and the second is under way
            meets()
        return self.play_job(dossier, job_id)

    def measured(self, made, sid: str) -> int:
        progress = os.path.join(made.dir, "series", sid, "progress.json")
        finished = read(progress)["finished"] if os.path.isfile(progress) else []
        self.measured_arms.append((sid, [arm["name"] for arm in read(made.dir, "series", sid, "SERIES.json")["arms"] if arm["name"] not in finished]))
        return super().measured(made, sid)

    def goes_off(self) -> None:
        """The PC goes off by itself while the card works."""
        self.takes_the_card("series")
        raise Killed

    def newest(self) -> upgrade.Upgrade:
        return upgrade._every()[-1]

    def on_the_disk(self) -> list:
        """The names in the folder of the models."""
        return sorted(name for _, _, names in os.walk(self.models) for name in names)

    def off_during(self, made: upgrade.Upgrade, sid: str) -> None:
        """The upgrade works until the PC goes off, in the middle of this series; and the PC starts again."""
        self.meets[sid] = self.goes_off
        self.runs(made)
        self.assertEqual(self.meets, {})
        self.restart(off=True)

    def once_each(self, sid: str) -> None:
        """No arm of the series was measured again."""
        arms = [arm for name, found in self.measured_arms if name == sid for arm in found]
        self.assertEqual((len(arms), len(set(arms))), (2, 2))


class DaysTest(DaysBase):
    def test_day_one_from_a_name_to_the_model(self):
        """He writes a name. Two models have it; the disk is short; he wants the card back for an hour; the model is in the chat, and he keeps the files that it was compared with."""
        self.publish_free({"Q4_K_M": 40}, repo="free/Test-Model-30B-heretic-GGUF", tags=["base_model:quantized:free/Test-Model-30B"])
        others = [self.on_disk("old/Old-GGUF", "Old-%s.gguf" % name, size=size) for name, size in (("second", 6), ("third", 5))]
        gone = [self.brought("failed", "Old", 12, more=others), *others]
        kept = [self.on_disk("his/Mine-GGUF", "Mine.gguf", size=40), self.brought("done", "Small", 1)]  # his own, and one that would go too if there were still too little room
        self.leave(90)
        self.told.clear()

        self.press("add", words="Test Model")
        self.assertEqual((self.card()["ask"]["what"], self.site.downloads), ("name", []))
        self.answers("Test-Model-7B")
        made = self.newest()
        self.runs(made)
        ask = self.card()["ask"]
        self.assertEqual((ask["what"], ask["answers"][1:], self.site.downloads, [os.path.exists(path) for path in gone]), ("disk", [MADE_ROOM, LAST], [], [True] * 3))
        self.assertRegex(ask["answers"][0], r"^Cancella questi 3 file \(23,0 GB\)$")
        self.answers("Cancella questi 3 file")
        self.assertEqual(([os.path.exists(path) for path in gone], [os.path.exists(path) for path in kept]), ([False] * 3, [True] * 2))

        seen = []
        self.hands.plays["fetch"] = lambda argv: (seen.append((list(self.site.downloads), self.card()["steps"][-2:])), self.hands.real(argv))[1]
        self.meets["baseline"] = self.stops_here
        self.runs(made)
        self.is_stopped()
        before, (found, _) = seen[0]
        self.assertEqual((before, found["name"]), ([], "find"))
        self.assertRegex(found["says"], r"Scarico al massimo [\d,]+ GB .*sul disco restano liberi [\d,]+ GB\.")
        self.press("resume")
        self.assertEqual((self.page()["paused"], self.page()["works"][0]["name"]), (None, "maker/Test-Model-7B-GGUF"))
        self.hands.ran.clear()
        self.runs(made)
        self.assertEqual(self.hands.ran[0], ["run", SLUG, "--", "series", "resume", SLUG, "baseline"])
        self.once_each("baseline")
        card, name = self.card(), "«maker/Test-Model-7B-GGUF»"
        self.assertEqual((card["state"], card["installed"]["quant"], card["installed"]["context"], card["ask"]["what"]), ("done", "Q4_K_M", 1048576, "discard"))
        self.assertEqual(self.told, ["Serve una tua risposta per «Test Model»: quale modello vuoi.", "Serve una tua risposta per %s: spazio sul disco." % name, name + " è installato: 1.048.576 token di contesto."])
        here = self.on_the_disk()
        self.assertIn(os.path.basename(self.published("Q8_0")[0]), here)
        self.answers(KEEP)
        self.assertEqual((self.on_the_disk(), self.card()["ask"], self.page()["works"], len(self.told)), (here, None, [], 3))

    def test_day_two_the_pc_goes_off_twice(self):
        """Once, and it goes on alone. Twice in a day, and it is his to say: he leaves it, and has what he had before."""
        self.register(self.on_disk("his/Mine-GGUF", "Mine.gguf", size=10))
        place = os.path.join(self.launcher_config["data_dir"], "registry.json")
        registry = slurp(place)
        self.press("add", words=WORDS)
        made = self.newest()
        self.off_during(made, "baseline")
        self.told.clear()
        self.assertEqual(self.continues(), RUNS)
        self.assertEqual((self.told[1:], self.page()["works"][0]["name"]), (["«Test Model 7B» riprende da dove era: misuro la velocità di partenza."], WORDS))
        self.later(5)
        self.hands.ran.clear()
        self.off_during(made, "screen")
        self.assertEqual(self.hands.ran[0], ["run", SLUG, "--", "series", "resume", SLUG, "baseline"])
        self.once_each("baseline")

        waited, ran = len(self.hands.waited), len(self.hands.ran)
        self.assertEqual(self.continues(), [])
        ask = self.card()["ask"]
        self.assertEqual((ask["what"], ask["answers"]), ("power", ["Riprova una volta", LAST]))
        self.assertRegex(ask["says"], r"^Il PC si è spento da solo due volte in 24 ore, .*«Provo le impostazioni»\.$")
        self.assertEqual(self.told[-1], "Serve una tua risposta per «Test Model 7B»: il PC si è spento.")
        self.untouched(made)
        self.restart()  # nor after another start of the PC
        self.untouched(made)
        self.answers(LAST)
        self.assertEqual((self.card()["state"], slurp(place)), ("stopped", registry))
        self.untouched(made)
        self.assertEqual((len(self.hands.waited), len(self.hands.ran), self.page()["works"]), (waited, ran, []))

    def test_a_restart_after_ferma_starts_nothing(self):
        """He stops one upgrade three times, each time in another work, and starts the PC again. It stands until `Continua`, which goes on from there."""
        def search(argv):
            self.link.press("pause", {})
            self.assertEqual(self.signals, [signal.SIGTERM])
            signal.raise_signal(signal.SIGTERM)

        def fetch(argv):
            if fetched:
                return self.hands.real(argv)
            fetched.append(argv)
            self.stops_here()

        fetched = []
        self.hands.plays["find"] = search
        self.press("add", words=WORDS)
        self.hands.plays.update(find=self.hands.real, fetch=fetch)
        self.meets["baseline"] = self.stops_here
        made = self.newest()
        for name, step, first in (("the search", "find", "find"), ("a download", "reference", "fetch"), ("a measurement", "baseline", "run")):
            with self.subTest(name):
                self.is_stopped()
                self.assertEqual(self.card()["steps"][-1]["name"], step)
                self.restart()
                self.untouched(made)
                self.is_stopped()
                self.started.clear()
                self.press("resume")
                self.assertEqual((self.started, self.card()["state"], self.page()["works"][0]["name"]), (RUNS, "running", WORDS))
                self.hands.ran.clear()
                self.runs(made)
                self.assertEqual(self.hands.ran[0][0], first)
        self.assertEqual((len(fetched), self.card()["state"]), (1, "done"))
        self.once_each("baseline")


if __name__ == "__main__":
    unittest.main()

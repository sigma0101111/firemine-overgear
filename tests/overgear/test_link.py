"""What overgear and the launcher's link with it (`firemine.overgear_link`) must agree on. The launcher never imports overgear, so it has the places of overgear's files, their fields and the
names of its jobs written again: what only one of the two knows is a work that the user does not see on the page. The files here are written by overgear's own code."""

from __future__ import annotations

import glob
import os
import re
import subprocess
import tempfile
import types
import unittest
from unittest import mock

from firemine import overgear_link
from overgear import adopt, cli, jobs, paths, upgrade

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def link() -> overgear_link.Link:
    return overgear_link.Link({"repo_root": "/nowhere", "state_dir": "/nowhere"}, lambda text: None, lambda: None, lambda model_id: False, list)


def dossier(directory: str) -> types.SimpleNamespace:
    """What `jobs.submit` and `adopt._mark` ask of a campaign."""
    return types.SimpleNamespace(dir=directory, state={"slug": os.path.basename(directory)}, add_job=lambda job_id: None, journal=lambda *words: None)


class LinkTest(unittest.TestCase):
    def test_the_launcher_and_overgear_look_in_the_same_places(self):
        with tempfile.TemporaryDirectory() as home:
            for cache in (os.path.join(home, "elsewhere"), "relative/cache", None):
                with self.subTest(XDG_CACHE_HOME=cache), mock.patch.dict(os.environ, {"HOME": home, "XDG_CACHE_HOME": cache or ""}):
                    if cache is None:
                        del os.environ["XDG_CACHE_HOME"]
                    self.assertEqual(link().root, paths.campaign_root())
            seen = link()
            seen.root = os.path.join(home, "a[1]*", "campaigns")  # with the signs of a pattern
            with mock.patch.object(glob, "glob", return_value=[]) as asked:  # the places are overgear's own, so that one that it gains is missed here
                paths.job_files(seen.root)
            places = [os.path.relpath(call.args[0], glob.escape(seen.root)) for call in asked.call_args_list]
            self.assertGreater(len(places), 6)
            names = ["d%d" % number if "*" in os.path.dirname(place) else os.path.basename(os.path.dirname(os.path.dirname(place))) for number, place in enumerate(places)]  # the repairs have one dossier
            with mock.patch.object(subprocess, "Popen", return_value=types.SimpleNamespace(pid=os.getpid(), wait=lambda: 0)):  # every job is this process: nothing starts
                for name, place in zip(names, places):
                    jobs.submit(dossier(os.path.join(seen.root, os.path.dirname(os.path.dirname(place)).replace("*", name))), ["series", "run", "s1"])
            self.assertEqual(len(paths.job_files(seen.root)), len(places))
            self.assertEqual(sorted(work["name"] for work in seen.state()["works"]), sorted(names))

    def test_the_launcher_reads_the_adoption_that_overgear_writes(self):
        with tempfile.TemporaryDirectory() as home:
            seen = link()
            seen.root = home
            campaign = dossier(os.path.join(home, "nano"))
            os.makedirs(adopt.adopt_dir(campaign))
            adopt._mark(campaign)
            (work,) = seen.state()["works"]
            self.assertEqual((work["kind"], work["name"], work["says"]), ("adopt", "nano", "installazione del modello"))
            self.assertRegex(work["since"], r"^\d{4}-\d\d-\d\dT")

    def test_every_command_that_runs_as_a_job_has_words(self):
        cli.build_parser()
        names = {name for name in cli.COMMANDS if name.endswith("-run")} | {"series", "batch", "experts", "bump-repair", "mend"}
        self.assertEqual(names - set(cli.COMMANDS), set())  # each is a command of today
        self.assertEqual(names - set(overgear_link.KINDS), set())

    def upgrades(self, seen: overgear_link.Link) -> None:
        """The upgrades of overgear are in a place of this test, which the link looks in too."""
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        environment = mock.patch.dict(os.environ, {"HOME": home.name, "XDG_CACHE_HOME": os.path.join(home.name, "cache")})
        environment.start()
        self.addCleanup(environment.stop)
        seen.root = paths.campaign_root()

    def test_the_parser_takes_the_words_as_a_name(self):
        """What the link starts for each press is a command of today, and what the user typed is a name in it, whatever it looks like."""
        seen, started = link(), []
        self.upgrades(seen)
        seen._registered, seen._alarms = lambda model_id: True, lambda: [{"code": "engine_broken", "about": "strata-q4", "text": "x", "mend": True}]
        runner = upgrade.Runner(upgrade.make({"words": "Flint 40B"}).dir, {}, None, note=lambda text: None)
        runner.doc = runner.dossier.read()
        runner._ask(upgrade.Ask("name", "Quale di questi è «Flint 40B»?", [("Flint-40B", {"words": "flint-lab/Flint-40B"})]))
        asked = runner.dossier.read()["ask"]["id"]
        presses = [("pause", {}, "pause", {}), ("resume", {}, "resume", {}), ("brain", {"model": "--check"}, "brain", {"brain_command": "set", "model": ["--check"], "resume": None}),
                   ("mend", {"engine": "strata-q4"}, "mend", {"engine": "strata-q4", "here": False}), ("night", {}, "night", {"due": False, "undo": None, "wait": None}), ("undo", {"night": "n3", "step": 2}, "night", {"due": False, "undo": ["n3", "2"], "wait": None}),
                   ("answer", {"upgrade": "u1", "ask": asked, "answer": 2}, "upgrade", {"words": [], "answer": ["u1", asked, "2"]})]
        for words in ("--discard", "--pause=u1", "-h", "--", "Flint 40B; rm -rf /", "u1"):
            presses.append(("add", {"words": words, "quant": "Q4_K_M", "context": 131072, "brain": True}, "upgrade",
                            {"words": [words], "quant": "Q4_K_M", "context": 131072, "brain": True, "answer": None, "pause": None}))
            presses.append(("add", {"words": words}, "upgrade", {"words": [words], "quant": None, "context": None, "brain": False, "answer": None, "pause": None}))
        parser = cli.build_parser()
        for action, body, command, given in presses:
            if action == "add":
                runner.dossier.write({**runner.dossier.read(), "state": "stopped"})  # one model at a time
            with self.subTest(action, **body), mock.patch.object(seen, "_start", started.append):
                seen.press(action, body)
                seen._press = None  # its program has ended
                program, *argv = started.pop()
                args = parser.parse_args(argv)
                self.assertEqual((program, args.run), (seen.program, cli.COMMANDS[command]))
                self.assertEqual({name: getattr(args, name) for name in given}, given)

    def test_the_link_reads_what_an_upgrade_writes(self):
        """The records are those that the runner leaves when it comes to each state."""
        ends = {"running": lambda runner: runner._write(), "asks": lambda runner: runner._ask(upgrade.Ask("name", "Quale di questi è «Flint 40B»?", [("Flint-40B", {"words": "flint-lab/Flint-40B"})])),
                "waits": lambda runner: runner._wait(upgrade.Waits("name", "Aspetto che qualcuno pubblichi i file di questo modello.", 7)), "paused": lambda runner: runner._paused(),
                **{state: lambda runner, state=state: runner._close(state) for state in ("stopped", "failed", "done")}}
        self.assertEqual(set(ends), set(upgrade.STATES))
        for state in upgrade.STATES:
            with self.subTest(state):
                seen = link()
                self.upgrades(seen)
                runner = upgrade.Runner(upgrade.make({"words": "Flint 40B"}).dir, {}, None, note=lambda text: None)
                runner.doc = runner.dossier.read()
                runner._say("find", "running", "Cerco il modello")
                with mock.patch.object(runner, "_ask_what_is_left", return_value=None), mock.patch.object(upgrade, "_who_has_the_card", return_value=[]):  # the disk and the launcher of the machine
                    ends[state](runner)
                record = runner.dossier.read()
                (read,) = seen.state()["upgrades"]
                self.assertEqual((read["state"], read["alive"]), (state, False))
                self.assertEqual(read, {**record, "alive": False})
                self.assertEqual((read["asked"]["words"], read["steps"][-1]["says"][:16], bool(read["waits_for"]), bool(read["ask"])), ("Flint 40B", "Cerco il modello", state == "waits", state in ("asks", "paused", "waits")))
                upgrade.make({"words": "Mica 7B"})  # one that has ended is left out when there is a newer one
                self.assertEqual([each["id"] for each in seen.state()["upgrades"]], ["u2", "u1"] if state in ("running", "asks", "paused", "waits") else ["u2"])

    def test_the_guide_quotes_the_words_of_the_page(self):
        """A driver, or the user, looks on the Control Center for what MODES.md says of it while a job holds the GPU: the words of the strip, not those of a holder that is not overgear."""
        with open(os.path.join(REPO, "overgear", "docs", "MODES.md"), encoding="utf-8") as stream:
            guide = re.search(r"^## The GPU hand-off$.*?(The Control Center .*?)`GET /api/status`", stream.read(), re.M | re.S).group(1)
        with open(os.path.join(REPO, "firemine", "gui", "overgear.js"), encoding="utf-8") as stream:
            script = stream.read()
        for words in ("overgear lavora: ", "overgear usa la scheda video: ", "Ferma"):
            with self.subTest(words):
                self.assertIn("`" + words, guide)
                self.assertIn(words, script)
        self.assertIn("`overgear lavora: %s (" % overgear_link.KINDS["series"], guide)
        self.assertNotIn("GPU riservata", guide)


if __name__ == "__main__":
    unittest.main()

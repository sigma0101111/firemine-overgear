"""overgear.review: a fresh session reads a repair of firemine before it lands, with a session that is a function.

The repository, the register, the campaign and the code jobs are those of test_cluefix.py, all temporary; the launcher is the fake one of test_batch.py. No Claude Code, no model and no network."""

from __future__ import annotations

import json
import os
import signal
import subprocess
from unittest import mock

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import brain, cluefix, code, gate, jobs, paths, repeats, review
from overgear.campaign import ENV_EXECUTOR, ENV_JOB

from . import test_cluefix as made
from .test_batch import CLAUDE, Engine
from .test_code import BRAIN
from .test_launcher import FakeLauncher

WHAT = "corregge un termine del conto della memoria"
APPROVE = json.dumps({"verdict": "approve", "findings": [], "what": WHAT})
FINDING = {"file": "firemine/matrix.py", "line": 1, "what": "the other term is wrong too"}
REJECT = json.dumps({"verdict": "reject", "findings": [FINDING], "what": WHAT})


class ReviewTest(made.FixBase):
    def settings(self) -> dict:
        self.engine = Engine()
        self.fake = FakeLauncher(self.engine.answer, with_body=True)
        self.addCleanup(self.fake.close)
        return {**super().settings(), "port": int(self.fake.url.rsplit(":", 1)[1]), "claude_code": {"model": BRAIN, "bin": CLAUDE}}

    def setUp(self):
        super().setUp()
        self.config = firemine_config.load()
        Registry(self.config["data_dir"]).add({"id": BRAIN, "name": BRAIN, "path": "/m/brain.gguf", "files": ["/m/brain.gguf"]})
        self.begun: list = []  # (argv, env, cwd, the names in the folder) of every session
        self.merge(made.MEMORY)
        self.fix(made.MEMORY)
        self.diff = self.passed("c1")
        self.folder = os.path.join(code.job_dir("c1"), "review")

    def session(self, says: str = APPROVE, ends: int | BaseException = 0, meanwhile=lambda: None):
        """A session that prints `says` and ends with the exit code `ends`, or is cut by that error."""
        def run(argv, env, cwd, log_path, timeout_s=None):
            self.begun.append((argv, env, cwd, sorted(os.listdir(cwd))))
            with open(log_path, "w", encoding="utf-8") as stream:
                stream.write(says)
            meanwhile()
            if isinstance(ends, BaseException):
                raise ends
            return ends

        return run

    def review(self, *session, code_id: str = "c1", **more) -> dict:
        return review.review(code_id, self.config, lambda line: None, self.session(*session, **more))

    def kept(self) -> dict:
        return made.read_json(os.path.join(self.folder, "REVIEW.json"))

    def command(self, *session, code_id: str = "c1") -> tuple:
        with mock.patch.object(code, "_run_session", self.session(*session)):
            return self.run_command("review", code_id)

    def test_a_fresh_session_sees_the_diff_and_the_clue_alone(self):
        self.write(self.folder, "REVIEW.json", "{}")  # an earlier verdict is not shown to the next session
        locked, seen, source = [], {}, os.path.join(code.job_dir("c1"), "review-source")
        self.write(code.load("c1")["tree"]["dest"], "notes.txt", "why I did it so\n")  # what the writer left in its tree is not shown either

        def look() -> None:
            seen.update({name: made.slurp(os.path.join(source, name)) for name in self.CHANGE}, notes=os.path.exists(os.path.join(source, "notes.txt")))
            try:
                with gate.gpu_lock(paths.gpu_lock_path(), wait_note=mock.Mock(side_effect=BlockingIOError)):
                    locked.append(False)
            except BlockingIOError:
                locked.append(True)

        with mock.patch.dict(os.environ, {ENV_JOB: "/jobs/j1.json", "ANTHROPIC_MODEL": "x"}):
            found = self.review(meanwhile=look)
        [(argv, env, cwd, names)] = self.begun
        self.assertEqual((cwd, names, locked), (self.folder, ["CLUE.json", "DIFF.patch"], [True]))
        self.assertEqual(made.slurp(os.path.join(self.folder, "DIFF.patch")), self.diff)
        entry = self.entry(made.MEMORY)
        self.assertEqual(made.read_json(os.path.join(self.folder, "CLUE.json")), {key: value for key, value in entry.items() if key != "fix"})
        prompt = argv[argv.index("-p") + 1]
        self.assertEqual(argv, [os.path.join(self.repo, "scripts", "firemine"), "claude", "--model", BRAIN, "--no-skip-permissions", "--", "--permission-mode=dontAsk", "--allowedTools=" + ",".join(f"{tool}(/{place}/**)" for tool in ("Read", "Grep", "Glob") for place in (self.folder, source)),
                                "-p", prompt, "--max-turns", "80"])
        self.assertEqual((seen, os.path.exists(source)), ({**self.CHANGE, "notes": False}, False))  # the source with the change in it, while it is read
        self.assertFalse([word for word in argv if word != prompt and any(tool in word for tool in ("Edit", "Write", "Bash"))])
        for words in (f"{self.folder}/DIFF.patch", f"{self.folder}/CLUE.json", f"`{source}`", "could not settle with the tools is a `reject`", "The neighbours", "The names", "The cause", "more than the clue needs"):
            self.assertIn(words, prompt)
        self.assertNotIn("{{", prompt)
        self.assertTrue(env[ENV_EXECUTOR])
        self.assertFalse({ENV_JOB, "ANTHROPIC_MODEL"} & set(env))
        self.assertEqual(self.engine.asked("/v1/chat/completions", "/api/gpu/reserve"), ["/v1/chat/completions"])  # loaded, with no reservation
        self.assertEqual(found, self.kept())
        self.assertEqual({key: found[key] for key in ("verdict", "findings", "minor", "what", "model", "diff_sha256")},
                         {"verdict": "approve", "findings": [], "minor": [], "what": WHAT, "model": BRAIN, "diff_sha256": code._read_result("c1", 1)["diff_sha256"]})
        self.assertRegex(found["at"], r"^\d{4}-\d\d-\d\dT")
        self.assertEqual(set(found), {"verdict", "findings", "minor", "what", "model", "diff_sha256", "at"})

    FOUND = [{**FINDING, "line": line, "what": what} for line, what in ((1, "the term was right before"), (2, "the other term is still wrong"), (3, "a term is lost"), (4, "a name that nobody writes"))]
    # What the four are run as: with the change `TERM` is 2 and was 1, and `OTHER` is 1 on both sides.
    MODULE = ("import unittest\nfrom firemine import matrix\n\n\nclass FoundTest(unittest.TestCase):\n    def test_found_1(self):\n        self.assertEqual(matrix.TERM, 1)\n\n"
              "    def test_found_2(self):\n        self.assertEqual(matrix.OTHER, 2)\n\n    def test_found_3(self):\n        self.assertEqual(matrix.OTHER, 1)\n")

    def showing(self, *modules, says: str = "", ends: int | BaseException = 0) -> dict:
        """The review of a first session that finds `FOUND`, and of others that write each of `modules` in turn; the last one ends with `ends`."""
        self.begun.clear()
        file = os.path.join(code.job_dir("c1"), "review-source", "tests", "overgear", "test_found.py")
        first = json.dumps({"verdict": "reject", "findings": self.FOUND, "what": WHAT})
        sessions = iter((self.session(first), *(self.session(says, ends if module is modules[-1] else 0, lambda module=module: self.write(*os.path.split(file), module)) for module in modules)))
        return review.review("c1", self.config, lambda line: None, lambda *asked: next(sessions)(*asked))

    def test_what_was_found_is_shown_by_a_test_that_the_program_runs(self):
        says = json.dumps({"shown": [{"n": 1, "test": True, "why": "the term is\none"}, {"n": 4, "test": False, "why": "nobody writes it"}, {"n": 2, "why": 3}, "4"]})
        found = self.showing(self.MODULE, says=says)
        first, second, third, fourth = self.FOUND
        self.assertEqual(found["findings"], [{**first, "why": "the term is one", "test": "test_found_1", "before": False}, {**second, "test": "test_found_2", "before": True}])
        self.assertEqual((found["verdict"], found["minor"], found["what"], self.kept()), ("reject", [third, {**fourth, "why": "nobody writes it"}], WHAT, found))
        self.assertEqual(made.slurp(os.path.join(self.folder, "found_tests.py")), self.MODULE)
        self.assertFalse([name for name in os.listdir(code.job_dir("c1")) if name in ("review-source", "review-base")])
        (argv, *_), (then, *_) = self.begun
        file = f"{code.job_dir('c1')}/review-source/tests/overgear/test_found.py"
        self.assertEqual([[word for word in words if word.startswith("--allowedTools=")][0].count("Edit(") for words in (argv, then)], [0, 1])
        self.assertIn(f",Edit(/{file})", then[then.index("-p") - 1])
        prompt = then[then.index("-p") + 1]
        self.assertNotIn(first["what"], argv[argv.index("-p") + 1])
        for words in (f"1. `firemine/matrix.py`, line 1: {first['what']}\n2. `firemine/matrix.py`, line 2: {second['what']}\n", f"`{file}`", "unittest tests.overgear.test_found`"):
            self.assertIn(words, prompt)
        self.assertNotIn("{{", prompt)
        self.assertNotIn("Your module was run", prompt)

    def test_a_change_with_nothing_that_can_be_shown_is_approved(self):
        nobody = [{"n": n, "test": False, "why": "nobody gives it"} for n in (1, 2, 3, 4)]
        for module, said, whys in ((self.MODULE.replace("TERM, 1", "TERM, 2").replace("OTHER, 2", "OTHER, 1"), nobody[3:], [{}] * 3 + [{"why": "nobody gives it"}]), ("import unittest\n", nobody, [{"why": "nobody gives it"}] * 4)):
            with self.subTest(module):
                found = self.showing(module, says=json.dumps({"shown": said}))
                self.assertEqual((found["verdict"], found["findings"], found["minor"], os.path.exists(os.path.join(self.folder, "found_tests.py"))),
                                 ("approve", [], [{**each, **why} for each, why in zip(self.FOUND, whys)], False))

    def test_a_finding_that_nobody_says_anything_of_blocks(self):
        for says in ("they look fine", json.dumps({"shown": [{"n": 5, "why": "x"}, {"n": 1, "test": False}, "2"]}), json.dumps({"shown": {"n": 1, "why": "x"}})):
            with self.subTest(says):
                found = self.showing("import unittest\n", says=says)
                self.assertEqual((found["verdict"], found["findings"], found["minor"]), ("reject", self.FOUND, []))

    def test_a_test_that_ends_in_an_error_is_told_once_and_then_the_finding_blocks(self):
        broken = self.MODULE.replace("matrix.OTHER, 2", "matrix.LOST, 2")
        nobody = json.dumps({"shown": [{"n": 4, "test": False, "why": "nobody writes it"}]})
        found = self.showing(broken, self.MODULE, says=nobody)
        self.assertEqual([each["test"] for each in found["findings"]], ["test_found_1", "test_found_2"])
        told = self.begun[2][0][self.begun[2][0].index("-p") + 1]
        self.assertIn("has no attribute 'LOST'", told[told.index("## Your module was run"):])
        for module, blocks in ((broken, [("test_found_1", False), (None, None)]), ("import lost\n" + self.MODULE, [(None, None)] * 3)):
            with self.subTest(module[:12]):
                found = self.showing(module, module, says=nobody)
                self.assertEqual((len(self.begun), [(each.get("test"), each.get("before")) for each in found["findings"]]), (3, blocks))

    def test_what_a_session_that_was_cut_did_not_show_blocks(self):
        for ends in (1, subprocess.TimeoutExpired("claude", 1)):
            with self.subTest(ends=ends):
                found = self.showing(self.MODULE, ends=ends)
                self.assertEqual((found["verdict"], found["findings"], found["minor"]), ("reject", self.FOUND, []))

    def test_what_was_wrong_before_keeps_no_change_out_for_ever(self):
        """After two changes that were refused, a finding that is true of the source of before too is told and does not block; one that the change brings always does, also when the test asks for a name that was not there before."""
        name, right = self.name(made.MEMORY), self.MODULE.replace("TERM, 1", "TERM, 2") + "\n    def test_found_4(self):\n        pass\n"
        for number, clue in enumerate((name, "another", name), 2):
            self.assertEqual(self.showing(right)["verdict"], "reject")
            made.write_json(os.path.join(code.job_dir(f"c{number}"), "JOB.json"), {**code.load("c1"), "id": f"c{number}", "clue": clue, "state": "failed", "why": cluefix.REFUSED_WHY + "x"})
        found = self.showing(right)
        self.assertEqual((found["verdict"], found["findings"], [each.get("before") for each in found["minor"]]), ("approve", [], [None, None, None, True]))
        self.assertEqual([each["line"] for each in self.showing(self.MODULE)["findings"]], [1, 4])  # and one that nobody says anything of
        added = right.replace("matrix.TERM, 2", "open('tests/launcher/test_new.py').read(), ''")  # a file that the change adds
        self.assertEqual([(each["line"], each["before"]) for each in self.showing(added)["findings"]], [(1, False)])
        self.assertEqual(self.showing(right, ends=1)["findings"], self.FOUND)  # nobody showed them

    def test_what_blocks_a_change_is_said_to_who_makes_it_again(self):
        ended, out, err = self.command(REJECT)
        words = f"firemine/matrix.py:1: {FINDING['what']}"
        self.assertEqual((ended, err, out.splitlines()[-1]), (review.REJECTED_CODE, "", f"to have it made again: scripts/overgear clues fix {self.name(made.MEMORY)} --again '{words}'"))
        self.assertEqual(review.words_of([FINDING, {**FINDING, "line": 2, "what": "two\nlines", "test": "test_found_2"}]), f"{words}; firemine/matrix.py:2: two lines")

    def test_the_verdict_is_the_last_object_it_prints(self):
        for says, verdict, findings in ((f"I first thought {REJECT}, and then:\n```json\n{APPROVE}\n```\n", "approve", []), (f"{APPROVE}\n{{not json}} but no: {REJECT}", "reject", [FINDING]),
                                        (APPROVE.replace(", ", ",\n  "), "approve", [])):
            with self.subTest(says):
                found = self.review(says)
                self.assertEqual((found["verdict"], found["findings"], found["what"]), (verdict, findings, WHAT))

    def test_no_verdict_is_a_refusal(self):
        nothing = "la sessione non ha dato un giudizio"
        for says, ends, what in (("it looks right", 0, nothing), (APPROVE.replace("approve", "maybe"), 0, WHAT), (json.dumps({"verdict": "approve", "findings": [FINDING], "what": WHAT}), 0, WHAT),
                                 (json.dumps({"verdict": "approve", "findings": "none", "what": WHAT}), 0, WHAT), (json.dumps({"verdict": "approve", "findings": []}), 0, nothing),
                                 (f"{APPROVE}\nno, wait: {REJECT[:40]}", 0, nothing), (APPROVE, 1, "la sessione è finita con un errore (codice 1)"),
                                 (APPROVE, subprocess.TimeoutExpired("claude", 1), "la sessione non è finita in 60 minuti")):
            with self.subTest(says=says, ends=ends):
                found = self.review(says, ends)
                self.assertEqual((found["verdict"], found["what"]), ("reject", what))
                self.assertEqual(self.kept(), found)
        ended, out, err = self.command(REJECT)
        self.assertEqual((ended, err), (review.REJECTED_CODE, ""))
        self.assertEqual(out.splitlines()[-4:-1], [f"firemine/matrix.py:1: {FINDING['what']}", f"file: {self.folder}/REVIEW.json", f"reject ({BRAIN}): {WHAT}"])
        ended, out, err = self.command()
        self.assertEqual((ended, err, out.splitlines()[-1]), (0, "", "to land it: scripts/overgear clues land c1 --by-review"))

    def test_a_session_that_something_else_cut_judged_nothing(self):
        """The user's chat took the card, or he pressed Ferma: a `reject` would leave a good repair to a person."""
        def taken() -> None:
            self.engine.state = {"state": "ready", "model_id": "another", "engine": "strata-q4"}

        with self.assertRaises(review.ReviewError) as caught:
            self.review("API Error", 1, meanwhile=taken)
        self.assertEqual(caught.exception.italian, "Qualcos'altro ha usato la scheda video.")
        self.assertFalse(os.path.exists(os.path.join(self.folder, "REVIEW.json")))
        self.engine.refuse = (503, "media_running", "a clip is being made")
        with self.assertRaises(review.ReviewError) as caught:
            self.review()
        self.assertEqual((caught.exception.italian, len(self.begun)), (brain.WHYS["media_running"].capitalize() + ".", 1))
        ended, out, err = self.command()
        self.assertEqual((ended, len(err.splitlines())), (1, 1))
        self.assertRegex(err, f"^overgear: {BRAIN} could not be loaded, so nobody read the change: .*; run the review again when it can be$")

    def test_the_brain_is_put_out_and_no_model_that_the_review_did_not_load(self):
        self.review()
        self.assertEqual((self.engine.stopped_by_request, self.engine.state["state"]), (1, "stopped"))

        def his() -> None:
            self.engine.state = {"state": "ready", "model_id": "second", "engine": "strata-q4"}

        with mock.patch.object(brain, "passed", return_value=["second"]):  # a model that could have read the change too, and that he loaded for himself
            self.assertEqual(self.review(meanwhile=his)["verdict"], "approve")
        self.assertEqual((self.engine.stopped_by_request, self.engine.state["model_id"]), (1, "second"))

    def test_a_stop_puts_the_brain_out(self):
        """A night that is stopped sends a SIGTERM to the review that it runs."""
        self.assertEqual(self.command(APPROVE, 0, lambda: os.kill(os.getpid(), signal.SIGTERM))[0], jobs.TERM_CODE)
        self.assertEqual((self.engine.stopped_by_request, self.engine.state["state"]), (1, "stopped"))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "REVIEW.json")))

    def test_a_session_that_repeats_itself_judged_nothing(self):
        found, verdict = repeats.Repeats("Read", 'Read {"file_path": "/a.py"}', 5), self.session()
        for repeated, models in ((1, [BRAIN] * 2), (2, [BRAIN] * 2 + ["second"]), (4, [BRAIN] * 2 + ["second"] * 2)):
            self.begun.clear()

            def run(argv, env, cwd, log_path):
                if len(self.begun) == repeated:
                    return verdict(argv, env, cwd, log_path)
                self.begun.append((argv, env, cwd, []))
                raise found

            with self.subTest(repeated=repeated), mock.patch.object(brain, "passed", return_value=[BRAIN, "second"]):
                if repeated < 4:
                    read = review.review("c1", self.config, lambda line: None, run)
                    self.assertEqual((read["verdict"], read["model"], self.kept()), ("approve", models[-1], read))
                else:
                    with self.assertRaises(review.ReviewError) as caught:
                        review.review("c1", self.config, lambda line: None, run)
                    self.assertEqual(caught.exception.italian, "Chi doveva leggere la riparazione ripeteva sempre la stessa azione.")
                    self.assertFalse(os.path.exists(os.path.join(self.folder, "REVIEW.json")))
                self.assertEqual([argv[argv.index("--model") + 1] for argv, *_ in self.begun], models)
                self.assertEqual([found.call in argv[argv.index("-p") + 1] for argv, *_ in self.begun], [False] + [True] * (len(models) - 1))

    def test_a_diff_that_is_not_the_judged_one_is_not_read(self):
        self.write(code._attempt_dir("c1", 1), "diff.patch", self.diff + "\n")
        ended, out, err = self.command()
        self.assertEqual((ended, out, self.begun, self.engine.calls), (1, "", [], []))
        self.assertRegex(err, "^overgear: .*/c1/attempts/1/diff.patch is not the change that was judged")

    def test_a_carried_repair_is_read_and_landed(self):
        head = self.commit("firemine/other.py", "NEW = 1\n")
        self.fix(made.MEMORY, "--carry", "c1")
        self.passed("c2", {}, driver=None)
        self.assertEqual(self.command(code_id="c2")[::2], (0, ""))
        ended, out, err = self.run_command("clues", "land", "c2", "--by-review")
        self.assertEqual((ended, err), (0, ""), out)
        self.assertEqual((self.git("rev-parse", "HEAD~2"), self.entry(made.MEMORY)["status"]), (head, "closed"))
        self.assertIn(f"\nReviewed by {BRAIN}, una sessione nuova: {WHAT}", self.git("log", "-1", "--skip=1", "--format=%B"))
        self.assertRegex(self.command(code_id="c2")[2], "^overgear: clue .* is closed already")  # nothing of it is left to read
        engine = {**code.load("c1"), "id": "c9", "kind": "port", "family": "llama"}
        for clue, why in ((None, "job c9 is not made from a clue"), (engine["clue"], "job c9 changes llama, not firemine")):
            made.write_json(os.path.join(code.job_dir("c9"), "JOB.json"), {**engine, "clue": clue})
            made.write_json(code._result_path("c9", 1), code._read_result("c1", 1))
            self.write(code._attempt_dir("c9", 1), "diff.patch", self.diff)
            with self.subTest(why):
                self.assertRegex(self.command(code_id="c9")[2], "^overgear: " + why)
        self.assertEqual(len(self.begun), 1)

    def test_the_executor_does_not_review(self):
        with mock.patch.dict(os.environ, {ENV_EXECUTOR: "1"}):
            ended, out, err = self.command()
        self.assertEqual((ended, out, self.begun), (1, "", []))
        self.assertRegex(err, "^overgear: review is a call of Claude's")

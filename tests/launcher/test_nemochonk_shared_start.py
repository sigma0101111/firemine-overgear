"""scripts/lab/nemochonk-shared-start.py on engines that are made up: what it asks, that it tells an engine whose resumed reads are other reads from one that only does not repeat itself, and the pipe."""

import importlib.util
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lab" / "nemochonk-shared-start.py"
spec = importlib.util.spec_from_file_location("nemochonk_shared_start", SCRIPT)
shared_start = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared_start)

START = [1, 17, *range(5000, 6200), 18]
QUESTIONS = [[7000 + 100 * k + j for j in range(50)] for k in range(10)]
LONG = [9000 + j % 50 for j in range(3000)]
TOKENS = 128


class Made:
    """An engine that keeps the shared start of the last prompt (`keeps`), takes another word at one place in a hundred (`noise`), and answers a resumed prompt otherwise from its token `wrong_from` on.
    The model takes about three of four of its drafts, more or fewer by chance with `noise`; after a resumed read the share is `drafts`. It makes `drafted` for an answer,
    and `then` after a resumed read."""

    def __init__(self, keeps=True, noise=0.0, wrong_from=None, drafts=0.75, drafted=100, then=None):
        self.keeps, self.noise, self.wrong_from, self.held, self.asked, self.dice = keeps, noise, wrong_from, None, [], random.Random(5)
        self.drafts, self.drafted, self.then = drafts, drafted, drafted if then is None else then

    def ask(self, ids, tokens):
        self.asked.append((list(ids), tokens))
        reused = len(START) if self.keeps and self.held == START and ids[:len(START)] == START else 0
        self.held = ids[:len(START)]
        words, answer = random.Random(str(ids)), []
        for k in range(tokens):
            if self.dice.random() < self.noise or (reused and k == self.wrong_from):
                words = random.Random(self.dice.random() if self.wrong_from is None else "wrong%s" % ids)   # from here on it is another text
            answer.append(words.randrange(5000))
        share, drafted = (self.drafts, self.then) if reused else (0.75, self.drafted)
        taken = sum(self.dice.random() < share for _ in range(drafted)) if self.noise else round(share * drafted)
        return {"reused": reused, "answer": answer, "read_s": 0.2 if reused else 6.0, "taken": taken, "drafted": drafted}


class SharedStartTest(unittest.TestCase):
    def found(self, engine):
        return shared_start.judge(shared_start.measure(engine.ask, START, QUESTIONS, LONG, TOKENS, lambda text: None), len(START), TOKENS)

    def test_each_prompt_is_read_whole_resumed_resumed_whole(self):
        engine = Made()
        self.assertTrue(self.found(engine)["ok"])
        self.assertEqual(len(engine.asked), 80)
        first = engine.asked[:8]
        self.assertEqual([tokens for _, tokens in first], [0, TOKENS] * 4)
        self.assertEqual([ids for ids, _ in first[1::2]], [[*START, 3, *QUESTIONS[0], 4]] * 4)
        self.assertEqual([ids[:len(START)] == START for ids, _ in first[0::2]], [False, True, True, False])   # what takes the memory before each read
        # The first prompt resumes after a long conversation with the same start, whose memory goes back to the experts; the others after a short one
        after = [ids[len(START):] for ids, _ in engine.asked[0::2] if ids[:len(START)] == START]
        self.assertEqual(after[:2], [[3, *LONG, 4]] * 2)
        self.assertEqual(after[2:], [[3, *QUESTIONS[-1][:40], 4]] * 18)

    def test_an_engine_that_does_not_repeat_itself_is_ok_and_one_whose_resumed_reads_differ_is_not(self):
        self.assertEqual(self.found(Made())["chance"], 1.0)           # the same answer every time: nothing is special about the like pairs
        self.assertTrue(self.found(Made(noise=0.01))["ok"])
        broken = self.found(Made(noise=0.01, wrong_from=0))            # a state that is not the one of the place
        self.assertFalse(broken["ok"])
        self.assertLess(broken["chance"], 0.001)
        self.assertGreater(broken["further"], 30)
        self.assertFalse(self.found(Made(noise=0.01, wrong_from=20))["ok"])   # one that shows only after twenty tokens
        self.assertIn("FAIL", shared_start.report(broken)[-1])

    def test_a_drafter_that_was_not_restored_is_no_pass(self):
        for engine in (Made(), Made(noise=0.01), Made(noise=0.01, drafts=0.80)):   # as many drafts taken as after a whole read, or more
            self.assertEqual(self.found(engine)["faults"], [])
        self.assertEqual(self.found(Made())["drafts_chance"], {"drafted": 1.0, "answered": 1.0})
        # The answers are right all the same, because the model checks each draft: it takes fewer of them, or the drafter is less sure and makes fewer
        for engine, low in ((Made(noise=0.01, drafts=0.60), "drafted"), (Made(drafts=0.60), "drafted"), (Made(noise=0.01, then=80), "answered")):
            found = self.found(engine)
            self.assertGreaterEqual(found["chance"], 0.01)
            self.assertLess(found["drafts_chance"][low], 0.001)
            self.assertFalse(found["ok"])
            self.assertEqual(shared_start.report(found)[-1], "FAIL: after a resumed read fewer drafts are taken")

    def test_an_engine_that_makes_no_drafts_is_no_pass(self):
        found = self.found(Made(drafted=0))
        self.assertFalse(found["ok"])
        self.assertIn("FAIL: the engine made no drafts", shared_start.report(found)[-1])

    def test_a_start_that_is_not_kept_is_no_pass(self):
        found = self.found(Made(keeps=False))
        self.assertFalse(found["ok"])
        self.assertEqual(len(found["wrong"]), 20)
        self.assertIn("prompt 1, resumed: 0 tokens reused", shared_start.report(found)[0])

    def test_the_pipe(self):
        with tempfile.TemporaryDirectory() as directory:
            program = os.path.join(directory, "engine.py")
            Path(program).write_text(
                "import sys\nprint('INFO engine=x')\nprint('READY 1048576 stop', flush=True)\n"
                "for line in sys.stdin:\n"
                "    _, count, ids = line.split()\n"
                "    if ids == '9': print('ERR prompt_exceeds_ctx', flush=True); continue\n"
                "    print('RESUME 2\\nPP 3 3 1500.00 2.00')\n"
                "    for k in range(int(count)): print('T %d' % (70 + k))\n"
                "    print('DONE %s 3 1500.00 20.00 length 5 8 2 0 0' % count, flush=True)\n")
            engine = shared_start.Engine([sys.executable, program], dict(os.environ), directory, None)
            self.addCleanup(lambda: (engine.process.kill(), engine.process.wait(), engine.process.stdin.close(), engine.process.stdout.close()))
            engine.ready()
            self.assertEqual(engine.ask([1, 2, 3], 2), {"reused": 2, "answer": [70, 71], "read_s": 1.5, "taken": 5, "drafted": 8})
            with self.assertRaisesRegex(SystemExit, "ERR prompt_exceeds_ctx"):
                engine.ask([9], 1)


if __name__ == "__main__":
    unittest.main()

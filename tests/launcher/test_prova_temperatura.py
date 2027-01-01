"""scripts/lab/prova-temperatura.sh against a launcher that is made up: what it sends, what its table counts, and when it gives up."""

import fcntl
import http.server
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lab" / "prova-temperatura.sh"


class Answers(http.server.BaseHTTPRequestHandler):
    """Greedy and top_p 0.95 repeat the call; any other setting gives a text of its seed and another call."""

    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.bodies.append(body)
        free = body.get("top_p") == 1.0 or (body.get("temperature") and "tools" not in body)
        blocks = [("thinking", {"type": "thinking_delta", "thinking": "seed %s" % body["seed"] if free else "as before"})]
        if "tools" in body:
            command = "ls" if free else next(b for b in body["messages"][-2]["content"] if b["type"] == "tool_use")["input"]["command"]
            blocks.append(("tool_use", {"type": "input_json_delta", "partial_json": json.dumps({"command": command, "description": "Find the dates"})}))
        events = []
        for kind, delta in blocks:
            events += [{"type": "content_block_start", "content_block": {"type": kind, "name": "Bash"}}, {"type": "content_block_delta", "delta": delta}]
        events.append({"type": "message_delta", "usage": {"output_tokens": 50}})
        if self.server.broken:
            events = [{"type": "error", "error": {"message": "the engine ended"}}]
        self.send_response(200)
        self.end_headers()
        for event in events:
            self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")


class ProvaTemperaturaTest(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
        self.server.bodies, self.server.broken = [], False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.cache = Path(directory.name)

    def run_script(self, *words):
        return subprocess.run([str(SCRIPT), "nano", "--url", "http://127.0.0.1:%d" % self.server.server_port, *words], capture_output=True, text=True, timeout=60,
                              env={**os.environ, "XDG_CACHE_HOME": str(self.cache)})

    def table(self, output):
        return {(line[:12].strip(), line[13:40].strip()): line[40:].split() for line in output.splitlines()[1:]}

    def test_the_table_tells_settings_that_arrive_from_a_repetition_that_holds(self):
        done = self.run_script()
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = self.table(done.stdout)
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows["aperta", "T 0 (greedy)"][:4], ["4", "1", "4", "-"])
        self.assertEqual(rows["aperta", "T 1, top_p 0.95"][:4], ["4", "4", "0", "-"])
        self.assertEqual(rows["ripetizione", "T 1, top_p 0.95"][:4], ["4", "1", "4", "4"])
        self.assertEqual(rows["ripetizione", "T 1, top_p 1, min_p 0.005"][:4], ["4", "4", "0", "0"])
        sent = [body for body in self.server.bodies if body["max_tokens"] != 16]
        self.assertEqual({(b.get("temperature"), b.get("top_p"), b.get("min_p")) for b in sent}, {(0, None, None), (1.0, 0.95, None), (1.0, 1.0, 0.005), (1.0, 1.0, 0)})
        self.assertTrue(all(("seed" in b) == bool(b["temperature"]) for b in sent))

    def test_a_transcript_is_cut_after_its_fourth_identical_call(self):
        def turn(k, command):
            return [{"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": str(k), "name": "Bash", "input": {"command": command}}]}},
                    {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": str(k), "content": "r"}]}}]
        lines = [{"type": "user", "message": {"role": "user", "content": "do it"}}, {"type": "summary"}]
        for k, command in enumerate(["first", *["again"] * 6]):
            lines += turn(k, command)
        path = self.cache / "session.jsonl"
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.assertEqual(self.run_script("--transcript", str(path)).returncode, 0)
        messages = next(b for b in self.server.bodies if "tools" in b)["messages"]
        self.assertEqual((len(messages), messages[-1]["role"]), (11, "user"))
        path.write_text("".join(json.dumps(line) + "\n" for line in lines[:6]))
        self.assertIn("four times in a row", self.run_script("--transcript", str(path)).stderr)

    def test_an_engine_that_fails_and_a_lock_that_is_held_are_errors(self):
        self.server.broken = True
        done = self.run_script()
        self.assertEqual(done.returncode, 1)
        self.assertIn("the engine ended", done.stderr)
        with open(self.cache / "firemine" / "gpu-gate" / "gpu.lock", "a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            asked = len(self.server.bodies)
            done = self.run_script()
            self.assertEqual((done.returncode, len(self.server.bodies)), (1, asked))
            self.assertIn("another GPU job", done.stderr)
            self.server.broken = False
            self.assertEqual(self.run_script("--locked").returncode, 0)


if __name__ == "__main__":
    unittest.main()

"""scripts/lab/prova-spazio.py on a machine that is made up, whose card is a file: what it refuses to touch, what its table counts, and what it says of a helper that fails and of a model that the launcher starts."""

import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from firemine import cli

from . import fixtures

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lab" / "prova-spazio.py"
PCI = "0000:03:00.0"


class Launcher(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def answer(self):
        self.server.asked.append((self.command, self.path))
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        engine = {"state": "ready", "engine": "llama-vulkan", "model_id": "muse", "error": None}
        said = {"/api/models": {"models": [{"id": "muse", "start": {"engine": "llama-vulkan", "max_context": 1048576, "makes_room": True}}]}, "/api/engine/start": engine,
                "/api/status": {"engine": engine}, "/api/hardware": {"engine_vram_elsewhere_mib": self.server.elsewhere}}[self.path]
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(said).encode())

    do_GET = do_POST = answer


class ProvaSpazioTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = directory.name
        self.root = fixtures.fake_sysfs(os.path.join(self.home, "machine"))
        os.makedirs(os.path.join(self.root, "sys/bus/pci/devices"))
        os.symlink(os.path.join(self.root, "sys/devices/pci0000:00", PCI), os.path.join(self.root, "sys/bus/pci/devices", PCI))
        fixtures._write(self.root, "dev/dri/by-path/pci-%s-render" % PCI, "")  # no driver answers there
        self.program(4001, "cosmic-comp", 20, 205, 143)
        self.program(4002, "code", 30, 817, 0)

    def program(self, pid, name, client, vram, evicted):
        fixtures._write(self.root, "proc/%d/comm" % pid, name + "\n")
        for number in (3, 4):  # two descriptors of one client
            fixtures._write(self.root, "proc/%d/fdinfo/%d" % (pid, number), "drm-driver:\tamdgpu\ndrm-pdev:\t%s\ndrm-client-id:\t%d\ndrm-memory-vram:\t%d KiB\namd-evicted-vram:\t%d KiB\n"
                            % (PCI, client, vram << 10, evicted << 10))
            os.makedirs(os.path.join(self.root, "proc/%d/fd" % pid), exist_ok=True)
            os.symlink("/dev/dri/renderD128", os.path.join(self.root, "proc/%d/fd/%d" % (pid, number)))

    def run_script(self, *words, **env):
        kept = {name: value for name, value in os.environ.items() if not name.startswith("FIREMINE_")}
        return subprocess.run([sys.executable, str(SCRIPT), "--later", "0", *words], capture_output=True, text=True, timeout=60,
                              env={**kept, "HOME": self.home, "XDG_CONFIG_HOME": self.home, "XDG_CACHE_HOME": self.home, cli.ROOT_VARIABLE: self.root, **env})

    def test_a_helper_that_fails_is_said_and_the_table_counts_each_client_once(self):
        done = self.run_script()
        self.assertEqual(done.returncode, 1, done.stderr)
        self.assertRegex(done.stdout, "(?m)^FAIL the helper: .*'the driver gave no more: ")
        rows = {line[:20].strip(): line[20:].split() for line in done.stdout.splitlines() if line}
        self.assertEqual((rows["in use"], rows["code"], rows["cosmic-comp"]), (["1200"] * 3, ["817", "+", "0", "evicted"] * 3, ["205", "+", "143", "evicted"] * 3))

    def test_nothing_is_touched_beside_an_engine_or_another_job(self):
        self.program(4003, "llama-server", 40, 20000, 0)
        done = self.run_script()
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertIn("error: an engine or a ROCm program is on the card: llama-server 20000 MiB, code 817 MiB", done.stderr)
        lock = os.path.join(self.home, "firemine/gpu-gate/gpu.lock")
        done = subprocess.run(["flock", lock, sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=60, env={**os.environ, "XDG_CACHE_HOME": self.home, cli.ROOT_VARIABLE: self.root})
        self.assertEqual((done.returncode, done.stderr), (1, "error: another GPU job holds %s\n" % lock))

    def test_a_stand_in_without_its_memory_ends_the_proof(self):
        done = self.run_script("--stand-in", "1100")
        self.assertEqual(done.returncode, 1)
        self.assertIn("error: the stand-in did not get its memory", done.stderr)

    def test_a_model_has_to_have_all_its_memory_on_the_card(self):
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Launcher)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        for elsewhere, word, code in ((0, "OK  ", 0), (912, "FAIL", 1), (None, "FAIL", 1)):
            server.asked, server.elsewhere = [], elsewhere
            done = self.run_script("--start", "muse", FIREMINE_PORT=str(server.server_port))
            self.assertEqual(done.returncode, code, done.stdout + done.stderr)
            self.assertIn("%s the model: ready with 1048576 tokens; %s MiB of the card memory" % (word, elsewhere), done.stdout)
            self.assertIn(("POST", "/api/engine/start"), server.asked)
            self.assertNotIn("the helper", done.stdout)  # the launcher's to run


if __name__ == "__main__":
    unittest.main()

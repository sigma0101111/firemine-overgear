"""Tests for tools/dflash2_fetch.py: a download resumes from its partial file with a Range request the server must honour,
a file whose bytes are not the pinned ones is fetched again once and then refused, the packs are kept only as the pinned
bytes, and `verify` names what is missing or wrong. A fake server behind a mocked urlopen - nothing is downloaded.

    python -m unittest tools.test_dflash2_fetch        (from engines/strata)
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import dflash2_fetch as F  # noqa: E402

BODY = bytes(range(256)) * 300   # 76,800 bytes: several reads of a small CHUNK


class Response(io.BytesIO):
    def __init__(self, body, status, headers):
        super().__init__(body)
        self.status, self.headers = status, headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class Server:
    """urlopen for one file. `ignore_range`: 200 and the whole file whatever was asked; `flip`: the bytes are wrong."""

    def __init__(self, body=BODY, ignore_range=False, flip=False):
        self.body, self.ignore_range, self.flip, self.asked = body, ignore_range, flip, []

    def __call__(self, req, timeout=None):
        rng = req.get_header("Range")
        self.asked.append(rng)
        body = bytes(x ^ 0xFF for x in self.body) if self.flip else self.body
        if rng is None or self.ignore_range:
            return Response(body, 200, {})
        start = int(rng.split("=")[1].rstrip("-"))
        return Response(body[start:], 206, {"Content-Range": "bytes %d-%d/%d" % (start, len(body) - 1, len(body))})


class Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = self.tmp.name
        self.sha = hashlib.sha256(BODY).hexdigest()
        self.patches = [mock.patch.object(F, "CHUNK", 4096), mock.patch.object(F.time, "sleep", lambda s: None)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def download(self, server):
        with mock.patch.object(F.urllib.request, "urlopen", server), contextlib.redirect_stderr(io.StringIO()) as err:
            F.download("model.safetensors", len(BODY), self.sha, self.out)
        return err.getvalue()

    def path(self, name="model.safetensors"):
        return os.path.join(self.out, name)


class Download(Case):
    def test_a_fresh_download_is_checked_and_kept(self):
        self.download(Server())
        self.assertEqual(Path(self.path()).read_bytes(), BODY)
        self.assertFalse(os.path.exists(self.path() + ".part"))

    def test_a_partial_file_resumes_where_it_stopped(self):
        Path(self.path() + ".part").write_bytes(BODY[:1000])
        server = Server()
        self.download(server)
        self.assertEqual(server.asked, ["bytes=1000-"])
        self.assertEqual(Path(self.path()).read_bytes(), BODY)

    def test_a_pinned_file_is_not_fetched_again(self):
        Path(self.path()).write_bytes(BODY)
        server = Server()
        self.download(server)
        self.assertEqual(server.asked, [])

    def test_a_server_that_ignores_the_resume_is_refused(self):
        Path(self.path() + ".part").write_bytes(BODY[:1000])
        with self.assertRaisesRegex(SystemExit, "download failed"):
            self.download(Server(ignore_range=True))
        self.assertEqual(os.path.getsize(self.path() + ".part"), 1000, "nothing was appended after the part")

    def test_wrong_bytes_are_fetched_again_once_then_refused(self):
        Path(self.path()).write_bytes(bytes(len(BODY)))   # an install with the right size and the wrong bytes
        self.download(Server())
        self.assertEqual(Path(self.path()).read_bytes(), BODY)
        os.remove(self.path())
        with self.assertRaisesRegex(SystemExit, "not the pinned revision's"):
            self.download(Server(flip=True))
        self.assertFalse(os.path.exists(self.path()) or os.path.exists(self.path() + ".part"))


class Packs(Case):
    def fake_packer(self, q4_bytes, final_bytes):
        class P:
            np = mock.Mock(__version__="0")

            @staticmethod
            def pack(st, cfg, out, say=None, q4=False):
                assert q4
                Path(out).write_bytes(q4_bytes)

            @staticmethod
            def convert_selector_q4(src, dst, say=None):
                Path(dst).write_bytes(final_bytes)
        return P

    def run_make_pack(self, packer, pins):
        with mock.patch.object(F, "packer", lambda: packer), mock.patch.object(F, "Q4_PACK", pins[0]), \
                mock.patch.object(F, "PACK", pins[1]), contextlib.redirect_stderr(io.StringIO()):
            return F.make_pack(self.out)

    def pins(self, q4, final):
        return (("a.pack", len(q4), hashlib.sha256(q4).hexdigest()), ("b.pack", len(final), hashlib.sha256(final).hexdigest()))

    def test_the_pack_is_kept_when_both_packs_are_the_pinned_bytes(self):
        q4, final = b"q4" * 100, b"selq4" * 50
        path = self.run_make_pack(self.fake_packer(q4, final), self.pins(q4, final))
        self.assertEqual(Path(path).read_bytes(), final)
        self.assertEqual(sorted(os.listdir(self.out)), ["b.pack"], "the Q4_0 step and the temporaries are gone")

    def test_an_unpinned_pack_is_refused_and_removed(self):
        q4, final = b"q4" * 100, b"selq4" * 50
        for packer in (self.fake_packer(b"other", final), self.fake_packer(q4, b"other")):
            with self.subTest(), self.assertRaises(SystemExit):
                self.run_make_pack(packer, self.pins(q4, final))
            self.assertEqual(os.listdir(self.out), [])


class Pinned(unittest.TestCase):
    def test_the_pins(self):
        self.assertRegex(F.REVISION, "^[0-9a-f]{40}$")
        self.assertIn(F.REVISION, F.BASE_URL)
        self.assertIn(F.REPO, F.BASE_URL)
        for name, size, sha in F.FILES + (F.Q4_PACK, F.PACK):
            self.assertGreater(size, 0, name)
            self.assertRegex(sha, "^[0-9a-f]{64}$", name)
        self.assertEqual(F.PACK_NAME, F.PACK[0])

    def test_verify_names_what_is_missing_or_wrong(self):
        with tempfile.TemporaryDirectory() as out:
            self.assertEqual(F.verify(out), [n for n, _, _ in F.FILES] + [F.PACK_NAME])
            Path(out, "config.json").write_bytes(b"{}")
            self.assertIn("config.json", F.verify(out))


if __name__ == "__main__":
    unittest.main()

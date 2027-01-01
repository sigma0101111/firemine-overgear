from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest import mock

from overgear import fsio


class WriteJsonTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = scratch.name
        self.path = os.path.join(self.dir, "x.json")

    def test_writes_the_whole_object_and_leaves_no_temporary_file(self):
        fsio.write_json(self.path, {"a": [1, 2], "b": "è"})
        with open(self.path, encoding="utf-8") as stream:
            text = stream.read()
        self.assertEqual(json.loads(text), {"a": [1, 2], "b": "è"})
        self.assertTrue(text.endswith("}\n"))
        self.assertIn("è", text)  # not escaped
        self.assertEqual(os.listdir(self.dir), ["x.json"])

    def test_a_failed_write_keeps_the_old_file_and_leaves_nothing_behind(self):
        fsio.write_json(self.path, {"old": True})
        with mock.patch.object(os, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            fsio.write_json(self.path, {"new": True})
        with open(self.path, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), {"old": True})
        self.assertEqual(os.listdir(self.dir), ["x.json"])

    def test_an_object_json_cannot_hold_is_refused_before_the_file_is_touched(self):
        fsio.write_json(self.path, {"old": True})
        with self.assertRaises(TypeError):
            fsio.write_json(self.path, {"bad": object()})
        with open(self.path, encoding="utf-8") as stream:
            self.assertEqual(json.load(stream), {"old": True})
        self.assertEqual(os.listdir(self.dir), ["x.json"])


class WriteTextTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.dir = scratch.name
        self.path = os.path.join(self.dir, "TASK.md")

    def test_writes_the_whole_text_and_leaves_no_temporary_file(self):
        fsio.write_text(self.path, "one\nè\n")
        with open(self.path, encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "one\nè\n")
        fsio.write_text(self.path, "two\n")
        with open(self.path, encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "two\n")
        self.assertEqual(os.listdir(self.dir), ["TASK.md"])

    def test_a_failed_write_keeps_the_old_file_and_leaves_nothing_behind(self):
        fsio.write_text(self.path, "old\n")
        with mock.patch.object(os, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
            fsio.write_text(self.path, "new\n")
        with open(self.path, encoding="utf-8") as stream:
            self.assertEqual(stream.read(), "old\n")
        self.assertEqual(os.listdir(self.dir), ["TASK.md"])


if __name__ == "__main__":
    unittest.main()

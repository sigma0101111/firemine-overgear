"""The third day: an update of the system takes a part of an engine away, the work goes on with another model, and `overgear mend` makes the part again beside that model. The launcher is
a real one on a free port with fake engines (tests/launcher), and overgear asks it as a batch does; the build script is a fake that puts the part back."""

from __future__ import annotations

import os
import types
import unittest
from unittest import mock

from firemine import cli as firemine_cli, config as firemine_config, notice, opencode
from overgear import batch, brain, mend


class ThirdDayTest(unittest.TestCase):
    def setUp(self):
        from tests.launcher import fixtures, helpers, test_httpd  # here: a process that has them holds one of the machine's few blocks of test ports to its end

        machine = test_httpd.ServerTest()
        machine.setUp()
        self.addCleanup(machine.tearDown)
        self.dir, self.app, self.supervisor, self.port, self.request = machine.dir, machine.app, machine.supervisor, machine.port, machine.request
        helpers.strata_model(self.dir)
        self.first, self.second = (self.registered(path, engine) for path, engine in ((os.path.join(self.dir, "F.gguf"), "strata"), (fixtures.dense_gguf(self.dir), "llama-vulkan")))
        self.config = {**self.app.config, "port": self.port, "claude_code": {**(self.app.config.get("claude_code") or {}), "model": self.first}}

    def registered(self, path: str, engine: str) -> str:
        status, payload, _ = self.request("POST", "/api/models", {"path": path})
        self.assertEqual(status, 201, payload)
        self.app.registry.set_start(payload["model"]["id"], {"engine": engine, "options": {"max_context": 8192}})
        return payload["model"]["id"]

    def chat(self) -> str | None:
        """The model that the page of the chat opens with."""
        return opencode.default_model(self.config, self.request("GET", "/api/opencode")[1]["entry"]["models"], None)

    def run_of_a_batch(self) -> batch._Run:
        """As much of a run as the choice of its brain needs."""
        run = object.__new__(batch._Run)
        run.config, run.url, run.api_key, run.data, run.unable = self.config, "http://127.0.0.1:%d" % self.port, None, {}, {}
        run.worn = set()
        run.batch, run.brain_options, run.ours, run.started = types.SimpleNamespace(id="b1"), {}, set(), None
        run.journal = self.journal.append
        return run

    def mend(self, does: str, note) -> int:
        """The repair of every broken engine, with a `build-strata.sh` that takes `--python` and does this."""
        script = os.path.join(self.dir, "repository", "scripts", "build-strata.sh")
        os.makedirs(os.path.dirname(script))
        with open(script, "w", encoding="utf-8") as stream:
            stream.write('#!/bin/sh\n[ "$*" = --python ] && %s\n' % does)
        os.chmod(script, 0o755)
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.dir, "cache")}), \
                mock.patch.object(firemine_cli, "local_app", return_value=self.app), \
                mock.patch.object(firemine_config, "load", return_value={**self.config, "repo_root": os.path.join(self.dir, "repository")}):
            return mend.mend(None, note)

    def test_a_system_update_breaks_an_engine_and_the_other_model_takes_its_place(self):
        self.journal, python = [], self.app.adapters["strata"].python
        self.assertEqual((self.chat(), self.app.broken_engines()), (self.first, []))
        os.rename(python, python + ".old")  # the new Python of the system leaves its environment leading nowhere
        self.assertEqual([lost["text"] for lost in self.app.broken_engines()], ["Il motore di F non parte: manca il suo ambiente Python."])
        self.assertEqual(self.chat(), self.second)
        with mock.patch.object(brain, "passed", return_value=[self.second]), mock.patch.object(notice, "tell") as told:
            run = self.run_of_a_batch()
            self.assertEqual([run.load_brain({"kind": "fix", "attempts": []}) for _ in range(2)], [self.second] * 2)
        self.assertEqual(told.call_args_list, [mock.call("overgear", "Il motore di overgear %s non parte: i lavori sul codice vanno avanti con %s." % (self.first, self.second))])
        self.assertIn("engine_not_runnable", self.journal[0])
        self.assertEqual((self.supervisor.status()["state"], self.supervisor.status()["model_id"]), ("ready", self.second))
        # the other model stays up while the part is made again; nobody has to tell the launcher, and the next batch has its own brain
        said = []
        self.assertEqual(self.mend("mv '%s.old' '%s'" % (python, python), said.append), 0)
        self.assertEqual(said[-1], "Il motore di F è di nuovo a posto.")
        self.assertEqual((self.supervisor.status()["state"], self.supervisor.status()["model_id"]), ("ready", self.second))
        self.assertEqual((self.app.broken_engines(), self.chat()), ([], self.first))
        self.assertEqual(self.run_of_a_batch().load_brain({"kind": "fix", "attempts": []}), self.first)
        self.assertEqual(self.supervisor.status()["model_id"], self.first)


if __name__ == "__main__":
    unittest.main()

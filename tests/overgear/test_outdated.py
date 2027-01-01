"""overgear.outdated: what is old, and the command for it.

No network, no card and nothing of the user: the upstream is a repository in a temporary directory, as the bump's tests make it (`BumpBase`), and the lab, the registry and the configuration are temporary too."""

import contextlib
import io
import json
import os
import time
import unittest
from unittest import mock

from overgear import bumpfile, bumpjudge, campaign, cli, conditions, cookbook, drivers, enginetable, improve, jobs, knobs, nightwork, outdated, paths, scout, strangers, trees, variants

from .bumpbase import LINES, VULKAN, BumpBase, with_line
from .test_scout import TABLE

NOW = time.time()


class OutdatedBase(BumpBase):
    maxDiff = None

    def setUp(self):
        super().setUp()
        self.runs = {"fern": "llama-vulkan"}  # the registered models, and the engine that each runs on
        self.config = {"data_dir": os.path.join(self.scratch, "data"), "llama": {name: {"server_bin": "/x/bin/llama-server"} for name in ("llama-vulkan", "llama-fm-vulkan")},
                       "strata_nemochonk": {"exe": "/x/strata-nemochonk"}}
        self.waits: list[dict] = []
        self.asked: list[bool] = []

        def waiting(config, network=True):
            self.asked.append(network)
            return self.waits

        for owner, name, value in ((bumpfile, "_entries_on", lambda config, family: [({"id": model}, engine) for model, engine in self.runs.items() if enginetable.ENGINES[engine].family == family]),
                                   (variants, "pinned_stamp", lambda engine, program: {}), (nightwork, "waiting", waiting), (strangers, "put_off", lambda clock: []), (nightwork, "chat_models", lambda config: []),
                                   (cookbook, "every_lesson", lambda *args: []), (cookbook, "recipes", lambda repo: []), (outdated, "_from_disk", lambda model, config: False), (outdated.firemine_config, "load", lambda: self.config)):
            patch = mock.patch.object(owner, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        patch = mock.patch.dict(os.environ, {"XDG_CACHE_HOME": os.path.join(self.scratch, "cache")})
        patch.start()
        self.addCleanup(patch.stop)

    def release(self, tag: str = "b101") -> str:
        return self.commit("a release", {VULKAN: with_line(LINES, 3, tag)}, tag=tag)

    def page(self, **more):
        rows, quiet = outdated.page(self.config, more.pop("now", NOW), **more)
        return rows, quiet

    def commands(self, **more) -> list[str]:
        return [row.command for row in self.page(**more)[0]]


class PageTest(OutdatedBase):
    def test_nothing_is_old(self):
        self.mirror()
        rows, quiet = self.page()
        self.assertEqual(rows, [])
        self.assertIn("llama è alla b100 del 03/12/2026, l'ultima uscita.", quiet)
        self.assertIn("Niente: è tutto aggiornato.", outdated.text(rows, quiet, "30/12/2026"))

    def test_a_newer_release_of_an_engine_in_use(self):
        self.release("b101")
        self.release("b102")
        self.mirror()
        (row,), _ = self.page()
        self.assertEqual(row.command, "scripts/overgear bump new llama")
        self.assertIn("qui gira la b100 del 03/12/2026, è uscita la b102 del 05/12/2026 (2 modifiche); lo usa un modello", row.says)
        self.assertRegex(row.cost, r"senza scheda; poi .* con la scheda")

    def test_an_engine_that_nobody_uses_is_left_alone(self):
        self.release()
        self.mirror()
        self.runs = {}
        rows, quiet = self.page()
        self.assertEqual(rows, [])
        self.assertIn("Nessun modello usa llama: aggiornarli non serve.", quiet)

    def test_a_mirror_that_is_missing_or_old_asks_for_a_look(self):
        look = "scripts/overgear outdated --check-upstream"
        (row,), _ = self.page()
        self.assertEqual((row.command, row.says), (look, "Non so che cosa è uscito di nuovo per llama (mai guardato)"))
        self.mirror()
        self.assertEqual(self.commands(now=NOW + 86400), [])
        self.assertEqual(self.commands(now=NOW + (outdated.LOOK_DAYS + 1) * 86400), [look])

    def test_an_engine_that_stays_and_one_that_a_person_moves(self):
        """Neither has a row, whatever its upstream did: no command moves them."""
        for family, engine, says in (("llama-fm", "llama-fm-vulkan", "llama-fm resta alla b100 del 03/12/2026 per scelta"), ("strata-nemochonk", "strata-nemochonk", "cambia solo dopo un controllo di sicurezza")):
            with self.subTest(family), mock.patch.object(trees, "FAMILIES", {family: trees.Family(family, self.checkout, self.script, self.patch_dir)}):
                self.runs = {"fern": engine}
                with open(os.path.join(self.tables, family + ".json"), "w", encoding="utf-8") as stream:
                    json.dump(TABLE, stream)
                self.release("b%d" % (101 + self.day))
                scout.mirror(family, note=self.notes.append)
                rows, quiet = self.page()
                self.assertEqual(rows, [])
                self.assertIn(says, "\n".join(quiet))

    def test_a_build_that_is_not_the_repositorys(self):
        self.mirror()
        for fault, says in outdated.FAULTS.items():
            with self.subTest(fault), mock.patch.object(variants, "pinned_stamp", side_effect=variants.NotAsPinned("english words", fault)):
                (row,), _ = self.page()
                self.assertEqual((row.says, row.command), ("llama-vulkan: il motore costruito " + says, "scripts/build-fake.sh --backend vulkan"))

    def test_a_part_that_cannot_be_read_is_a_row_and_hides_no_other(self):
        self.release()
        self.mirror()
        with mock.patch.object(nightwork, "waiting", side_effect=OSError("gone")), mock.patch.object(jobs, "paused", side_effect=jobs.JobError("broken")):
            rows, _ = self.page()
        self.assertEqual([row.command for row in rows], ["scripts/overgear status", "scripts/overgear bump new llama", "scripts/overgear status"])
        self.assertIn("gone", rows[2].says)
        with mock.patch.object(trees, "pin", side_effect=trees.TreeError("no PIN")):
            self.assertEqual(self.commands()[0], "scripts/overgear scout llama")

    def test_what_he_stopped_comes_first(self):
        self.release()
        self.mirror()
        with mock.patch.object(jobs, "paused", return_value={"at": "2026-12-29T21:00:00+01:00"}):
            rows, _ = self.page()
        self.assertEqual((rows[0].says, rows[0].command), ("overgear è fermo dal 29/12/2026", "scripts/overgear resume"))

    def test_the_night_is_one_row_and_its_clues_are_not_said_twice(self):
        self.mirror()
        self.waits = [{"kind": "loop", "what": "a"}, {"kind": "loop", "what": "b"}, {"kind": "repair", "what": "k1"}]
        with mock.patch.object(nightwork, "open_clues", return_value=[{"id": "k1"}, {"id": "k2"}]):
            rows, _ = self.page()
        self.assertEqual([(row.says, row.command) for row in rows], [("Lavori che faccio da solo di notte: la ricerca di velocità di 2 modelli e un errore mio da riparare", "scripts/overgear night"),
                                                                     ("Un indizio aperto che nessuna notte risolve", "scripts/overgear clues list --open")])

    def test_what_was_closed_under_other_conditions_is_a_row_for_each_model_that_is_here(self):
        """The model is here and its campaign adopted it on the engine of the recipe; the loop's own rule says what is to be tried again (`improve.reopened`)."""
        self.mirror()
        root, asked = paths.campaign_root(), []
        for slug, adopted in (("fern-1m", {"start": {"engine": "llama-vulkan"}, "arm": {"model_id": "fern"}}), ("gone", {"start": {"engine": "llama-vulkan"}, "arm": {"model_id": "deleted"}}),
                              ("moved", {"start": {"engine": "llama-hip"}, "arm": {"model_id": "fern"}}), ("never", None)):
            os.makedirs(os.path.join(root, slug, "adopt"))
            for name, data in (("stato.json", {"schema": campaign.SCHEMA, "slug": slug}), ("adopt/ADOPT.json", adopted)):
                with open(os.path.join(root, slug, name), "w", encoding="utf-8") as stream:
                    json.dump(data, stream)
        again = [{"lever": "threads16", "changed": {"ram_free_gib": (40, 54), "build": ({}, {})}}, {"lever": "arm moe_cache_mib", "changed": {"copy_queue": ("compute", "universal")}}]

        def reopened(made, engine, config):
            asked.append((made.state["slug"], engine))
            return again

        recipes = [({"engine": "llama-vulkan"}, [{"campaign": slug} for slug in ("fern-1m", "gone", "moved", "never", "of another PC")])]
        with mock.patch.object(cookbook, "recipes", return_value=recipes), mock.patch.object(improve, "reopened", reopened), mock.patch.object(drivers, "startable", lambda config, model: model == "fern"), \
                mock.patch.object(nightwork, "Registry", lambda directory: {"fern": {"name": "Fern 4B"}}):
            (row,), _ = self.page()
            self.assertEqual((row.says, row.command, row.cost), (
                "Fern 4B: 2 prove da rifare (threads16 e moe_cache_mib), perché c'erano 40 GiB di RAM liberi e adesso sono 54, il motore è cambiato e la scheda copiava con la coda di calcolo e adesso con la coda universale",
                "scripts/overgear improve fern-1m", "circa 8 ore, con la scheda; di notte non parte da solo"))
            self.assertEqual(asked, [("fern-1m", "llama-vulkan")])
            self.waits = [{"kind": "loop", "what": "fern-1m"}]
            self.assertTrue(self.page()[0][1].cost.endswith("lo faccio anche da solo di notte"))
            again.clear()
            self.assertEqual(self.commands(), ["scripts/overgear night"])

    def test_every_condition_has_words(self):
        self.assertEqual(set(outdated.CONDITIONS), set(conditions.MATTERS["disk"]))
        self.assertEqual(outdated._another("disk_gb_s", 0.6, 6.6), "il disco leggeva a 0,6 GB al secondo e adesso a 6,6")

    def test_every_work_of_a_night_has_words(self):
        self.assertEqual(set(outdated.NIGHT_WORDS), set(nightwork.WORDS))

    def test_generated_files(self):
        self.mirror()
        with mock.patch.object(knobs, "markdown", return_value="other"), mock.patch.object(cookbook, "news", return_value=[(None, {"campaign": "fern-1m"})]):
            rows, _ = self.page()
        self.assertEqual([row.command for row in rows], ["scripts/overgear knobs --markdown > overgear/docs/KNOBS.md", "scripts/overgear cookbook learn --all"])
        self.assertIn("fern-1m", rows[1].says)

    def test_what_waits_for_a_day(self):
        self.mirror()
        with mock.patch.object(strangers, "put_off", lambda clock: [("Quill", "2027-01-12"), ("Ink", "2027-01-12")]):
            _, quiet = self.page()
        self.assertIn("Quill e Ink: motori di altri che riguardo dal 12/01/2027.", quiet)


class BumpRowsTest(OutdatedBase):
    def setUp(self):
        super().setUp()
        self.newest = self.release()
        self.data = bumpfile.load(self.new())

    def test_a_bump_that_has_begun_shows_its_own_next_step(self):
        """And not the release again."""
        self.assertEqual(self.commands(), ["scripts/overgear bump run p1 --model fern"])

    def test_every_step_of_a_bump(self):
        measured, adoption = {"series": {"fern": {}}}, {"commit": None}
        for change, command in (({"state": "conflict"}, "run p1 --model fern"), ({"state": "replayed", "final": measured}, "adopt p1"), ({"state": "adopting"}, "adopt p1"), ({"state": "undoing"}, "undo p1"),
                                ({"state": "adopted", "adopt": adoption}, "commit p1"), ({"state": "adopted", "adopt": {"commit": "a" * 40}}, None), ({"state": "failed"}, None), ({"state": "undone"}, None)):
            with self.subTest(change), mock.patch.object(bumpjudge, "adoptable", return_value=[]):
                row = outdated._begun({**self.data, **change}, self.config)
                self.assertEqual(row and row.command, command and "scripts/overgear bump " + command)
        with mock.patch.object(bumpjudge, "adoptable", return_value=["slower"]):
            self.assertEqual(outdated._begun({**self.data, "state": "replayed", "final": measured}, self.config).command, "scripts/overgear bump show p1")

    def test_a_release_that_was_tried_is_not_proposed_again(self):
        """The next one is."""
        with mock.patch.object(outdated, "_bumps", return_value=[{**self.data, "state": "undone"}]):
            rows, quiet = self.page()
            self.assertEqual(rows, [])
            self.assertIn("la b101 è già stata provata", "\n".join(quiet))
            self.release("b102")
            self.mirror()
            self.assertEqual(self.commands(), ["scripts/overgear bump new llama"])

    def test_a_change_that_the_night_carries_is_said_once(self):
        self.waits = [{"kind": "carry", "what": "p1", "bump": "p1"}]
        self.assertNotIn("p1", " ".join(self.commands()))


class CostTest(OutdatedBase):
    def job(self, number: int, argv: list, minutes: int, state: str = "done") -> None:
        directory = os.path.join(self.lab, "jobs")
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "j%d.json" % number), "w", encoding="utf-8") as stream:
            json.dump({"argv": argv, "state": state, "started": "2026-12-29T10:00:00+01:00", "finished": "2026-12-29T10:%02d:00+01:00" % minutes}, stream)

    def test_a_cost_is_what_the_jobs_of_this_pc_took(self):
        self.job(1, ["series", "run"], 10)
        self.job(2, ["series", "run"], 50)
        self.job(3, ["series", "run"], 30)
        self.job(4, ["series", "run"], 1, "failed")
        self.job(5, [], 1)
        with mock.patch.object(paths, "job_files", lambda: [os.path.join(self.lab, "jobs", name) for name in os.listdir(os.path.join(self.lab, "jobs"))]):
            self.assertEqual((outdated.usual("series", 7), outdated.usual("numerics-run", 7)), (30, 7))

    def test_words(self):
        self.assertEqual([outdated._long(minutes) for minutes in (0.2, 1, 5, 89, 91, 240)], ["meno di un minuto", "1 minuto", "5 minuti", "89 minuti", "2 ore", "4 ore"])
        self.assertEqual([outdated._and(words) for words in (["a"], ["a", "b"], ["a", "b", "c"])], ["a", "a e b", "a, b e c"])


class CommandTest(OutdatedBase):
    def run_command(self, *options: str) -> str:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            self.assertEqual(cli.main(["outdated", *options]), 0, out.getvalue())
        return out.getvalue()

    def test_without_the_option_nothing_is_asked_of_the_network_and_nothing_is_written(self):
        self.mirror()
        before = self.files()
        with mock.patch.object(scout, "mirror", side_effect=AssertionError("asked")), mock.patch.object(strangers, "refresh", side_effect=AssertionError("asked")):
            said = self.run_command()
        self.assertEqual((self.asked, self.files()), ([False], before))
        self.assertTrue(said.startswith("Che cosa è vecchio in firemine"))
        self.assertNotIn("next:", said)

    def files(self) -> list[str]:
        return sorted(os.path.join(root, name) for root, _, names in os.walk(self.scratch) for name in names)

    def test_with_it_each_upstream_is_fetched_once_and_one_that_does_not_answer_is_said(self):
        self.mirror()
        self.release()
        with mock.patch.object(strangers, "refresh", return_value=["a stranger"]):
            said = self.run_command("--check-upstream")
        self.assertIn("a stranger", said)
        self.assertIn("next: scripts/overgear bump new llama", said)
        self.assertEqual(self.asked, [True])
        with mock.patch.object(strangers, "refresh", return_value=[]), mock.patch.object(scout, "mirror", side_effect=scout.MirrorError("no network")) as mirror, \
                mock.patch.object(trees, "FAMILIES", {name: trees.Family(name, self.checkout, self.script, self.patch_dir, "llama") for name in ("llama", "llama-next")}):
            self.assertIn("llama: no network", self.run_command("--check-upstream"))
        self.assertEqual([call.args[0] for call in mirror.call_args_list], ["llama"])

    def test_the_page_is_a_screen(self):
        rows = [outdated.Row("una cosa vecchia", "scripts/overgear night", "poco")] * 6
        self.assertLessEqual(outdated.text(rows, ["una frase."] * 6, "30/12/2026").count("\n"), 32)


if __name__ == "__main__":
    unittest.main()

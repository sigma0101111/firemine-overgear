"""Tests of the two steps of an upgrade that measure (`overgear.upgrademeasure`): what the model holds of the card before its files are chosen, and the loop that looks for more speed before the engine is
profiled. The site, the launcher and the hands are those of test_upgrade.py, the campaign and its played jobs those of test_settle.py. `memfit` is played by a table of what each engine says of a file; it writes the MEMFIT.json
and the registry that the real one does.
"""

from __future__ import annotations

import os
import re
import time
from unittest import mock

from firemine import matrix
from firemine.registry import Registry
from overgear import adopt, arms, campaign, clues, findings, fsio, gate, improve, memfit, paths, phases, powerlog, steps, upgrade, upgrademeasure

from . import fast
from .test_settle import BATCH, CONFIRM, HEAD, KERNEL, ONE, QUEUE, THREADS, PhasesBase, cure, read
from .test_upgrade import FREE, ORIGINAL, REAL_LOOK, REAL_NEEDED, Killed, UpgradeBase, italian, slurp, write_model

MILLION, HELD, HALF = 1048576, 800768, 524288
OTHER = "other/Test-Model-7B-abliterated-GGUF"
REAL_STEPS_NEEDED = steps.needed  # which the campaigns of test_settle.py do without


class MemoryBase(UpgradeBase):
    """A machine that never started the architecture `llama`. `self.memory` says of each engine what its starts give: `(bytes a token, the longest context that held)`, `"fails"` (it does not load the file), `"nothing"` (no
    figures for another reason) or `"refuses"` (the command does not begin)."""

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(memfit, "needed", REAL_NEEDED), mock.patch.object(upgrademeasure, "look_again", REAL_LOOK)):
            patch.start()
            self.addCleanup(patch.stop)
        self.hands.plays["memfit"] = self.play_memfit
        self.first = [entry["path"] for entry in self.registry().list()]
        self.memory, self.measured = {"llama-vulkan": (4096.0, MILLION)}, 0

    def registry(self) -> Registry:
        return Registry(self.launcher_config["data_dir"])

    def play_memfit(self, argv: list) -> tuple:
        model, engine, wanted = argv[1], argv[argv.index("--engine") + 1], [int(word.split("=")[1]) for word in argv if word.startswith("--context=")]
        says, registry = self.memory.get(engine, "fails"), self.registry()
        if says == "refuses":
            return 1, "overgear: the launcher would not start it: something else\n"
        entry = memfit._entry(registry, model)
        figures, why, loads = None, None, True
        if says == "fails":
            why, loads = "engine exited with code 1: unknown tensor", False
        elif says == "nothing":
            why = "the card did not say what it held"
        else:
            token, held = says
            app = upgrade.firemine_cli.local_app(self.launcher_config)
            made = matrix.llama_measured_with(entry["descriptor"], matrix.constants(self.launcher_config.get("cost")), app.adapters[engine].kv_bytes_for(entry["descriptor"]), None)
            figures = {**made, "context_bytes_per_token": token, "beside_weights_bytes": 200 * 2**20, "of": entry["id"], "build": "b", "at": "2026-12-23T10:00:00+01:00",
                       "holds": {"context": held, "vram_bytes": int(entry["descriptor"]["bytes"]["weights"] + 200 * 2**20 + token * held)}}
            registry.set_measured(entry["id"], engine, figures)
        self.measured += 1
        path = os.path.join(paths.lab_root(), "memory", "m%d" % self.measured, "MEMFIT.json")
        os.makedirs(os.path.dirname(path))
        fsio.write_json(path, {"schema": 1, "id": "m%d" % self.measured, "model": entry["id"], "engine": engine, "contexts": wanted, "starts": [], "figures": figures, "loads": loads, "why": why})
        return (0 if figures else 5), "file: %s\n" % path

    def measures(self) -> list:
        return [argv for argv in self.hands.ran if argv[0] == "memfit"]

    def file(self, quant: str, repo: str = FREE) -> str:
        return self.local(repo, "%s-%s.gguf" % (repo.split("/")[1].removesuffix("-GGUF"), quant))

    def ids(self) -> dict:
        """{path: what it measured on llama-vulkan} of the models that the registry has more than at first."""
        registry = self.registry()
        return {entry["path"]: registry.measured(entry["id"]).get("llama-vulkan") for entry in registry.list() if entry["path"] not in self.first}

    def new(self) -> list:
        return next(argv for argv in self.hands.ran if argv[0] == "new")

    def one_family(self) -> None:
        """The second llama.cpp does not read the architecture."""
        self.second_build_reads("nemochonk")


class MemoryTest(MemoryBase):
    def test_a_new_architecture_is_measured_before_its_files_are_chosen(self):
        doc = self.upgraded(until="find")
        self.assertIn("91,0 GB", self.said_of(doc, "find"))  # the original and the two to compare, and the smallest of 4 bits, which is one more
        doc = self.go(upgrade.Upgrade.open(doc["id"]))
        self.assertEqual(self.hands.names(), ["find", "find", "fetch", "fetch", "memfit", "fetch", "fetch", "duel", "new"])
        self.assertEqual([argv[-1] for argv in self.hands.ran if argv[0] == "fetch"], ["Q8_0", "Q4_K_S", "Q4_K_M", "Q4_K_S"])
        self.assertEqual(self.measures(), [["memfit", self.file("Q4_K_S"), "--engine", "llama-vulkan", "--context=%d" % MILLION, "--context=%d" % HALF]])
        self.assertEqual([step["name"] for step in doc["steps"]], list(upgrade.STEPS))
        self.assertEqual(self.said_of(doc, "memory"), "Misurata: ci sta con 1.048.576 token di contesto")
        self.assertIn("--context=%d" % MILLION, self.new())

    def test_a_small_model_is_measured_with_its_original(self):
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 8}, downloads=500)
        self.publish_free({"Q6_K": 6.5, "Q4_K_M": 5, "Q4_K_S": 4})
        self.upgraded()
        whole = self.local(ORIGINAL, "Test-Model-7B-Q8_0.gguf")
        self.assertEqual((self.hands.names()[:4], self.measures()[0][1]), (["find", "find", "fetch", "memfit"], whole))

    def test_his_file_is_measured_itself(self):
        path = write_model(os.path.join(self.work, "Mine-Q4_K_M.gguf"), 17)
        self.upgraded(path)
        self.assertEqual([argv[1] for argv in self.measures()], [path])
        self.assertEqual(list(self.ids()), [path])  # it is the one that is installed

    def test_the_longest_context_that_held_is_taken_when_he_named_none(self):
        self.memory["llama-vulkan"] = (8900.0, HELD)
        doc = self.upgraded()
        self.assertIn("--context=%d" % HELD, self.new())
        self.assertEqual((doc["questions"], doc["context"]), (0, HELD))
        self.assertIn(italian(HELD), next(rule["says"] for rule in doc["rules"] if rule["what"] == "context"))

    def test_the_other_engines_of_llama_cpp_do_not_answer_by_the_formula_what_was_measured(self):
        """By the formula any of them holds this model at 1,048,576 tokens."""
        self.memory["llama-vulkan"] = (60000.0, 131072)
        self.assertEqual(self.upgraded()["context"], 131072)

    def test_a_context_he_asked_is_still_a_question(self):
        self.memory["llama-vulkan"] = (11500.0, 716800)
        doc = self.upgraded(context=MILLION)
        self.assertEqual((doc["state"], doc["ask"]["what"]), ("asks", "context"))
        offered = int(re.search(r"Usa ([\d.]+) token", doc["ask"]["answers"][0])[1].replace(".", ""))
        self.assertTrue(700000 <= offered < 740000, offered)  # of the file of 16 GB, by the figures: by the formula it holds what he asked, and there is no question
        self.assertEqual(self.measures()[0][4:], ["--context=%d" % MILLION])

    def test_a_known_architecture_is_not_measured(self):
        path = write_model(os.path.join(self.work, "Older-Q4_K_M.gguf"), 5)
        registry = self.registry()
        registry.set_start(registry.add(registry.describe(path))["id"], {"engine": "llama-vulkan", "options": {}})
        doc = self.upgraded()
        self.assertEqual((self.measures(), self.said_of(doc, "memory"), doc["state"]), ([], upgrademeasure.KNOWN, "waits"))

    def test_what_fits_nowhere_by_the_formula_is_measured_before_he_is_asked(self):
        path = write_model(os.path.join(self.work, "Older-Q4_K_M.gguf"), 5)
        registry = self.registry()
        registry.set_start(registry.add(registry.describe(path))["id"], {"engine": "llama-vulkan", "options": {}})
        self.site.publish(ORIGINAL, {"Test-Model-7B-Q8_0.gguf": 30}, downloads=500, kv=96)
        self.publish_free({"Q4_K_M": 17, "Q4_K_S": 16}, kv=96)
        for says, context, state in (((4096.0, MILLION), MILLION, "waits"), ((90000.0, 65536), 65536, "waits"), ("nothing", None, "asks")):
            with self.subTest(says):
                self.memory["llama-vulkan"] = says
                self.hands.ran.clear()
                doc = self.upgraded()
                self.assertEqual((doc["state"], doc["context"], len(self.measures())), (state, context, 1))
                for entry in registry.list():
                    if entry["path"] not in (path, *self.first):
                        registry.remove(entry["id"])
        self.assertEqual(doc["ask"]["what"], "context")
        doc = self.go(self.answer(doc, 1))  # and he is not made to wait for the same measurement again
        self.assertEqual((len(self.measures()), doc["state"]), (1, "waits"))
        self.memory["llama-vulkan"] = (90000.0, 65536)
        doc = self.upgraded(context=MILLION)
        self.assertEqual((doc["state"], doc["ask"]["what"]), ("asks", "context"))
        self.assertNotIn("nessun", doc["ask"]["answers"][0])

    def test_an_engine_that_does_not_load_the_file_gives_way_to_another_family_and_then_waits(self):
        self.publish_free({"Q4_K_M": 17.5}, repo=OTHER, downloads=9)
        self.memory = {}
        doc = self.upgraded()
        own, other = self.file("Q4_K_S"), self.file("Q4_K_M", OTHER)
        self.assertEqual([argv[1:4] for argv in self.measures()], [[own, "--engine", "llama-vulkan"], [own, "--engine", "llama-next-vulkan"], [other, "--engine", "llama-vulkan"]])
        self.assertEqual((doc["state"], doc["waits_for"], "duel" in self.hands.names()), ("waits", "Aspetto che esca un motore che sappia farlo funzionare.", False))

    def test_a_file_that_a_build_did_not_load_is_not_started_on_it_again(self):
        self.memory = {}
        doc = self.upgraded()
        self.assertEqual(len(self.measures()), 2)
        self.hands.ran.clear()
        made = upgrade.Upgrade.open(doc["id"])
        self.assertEqual((self.go(made)["state"], self.measures()), ("waits", []))
        with open(self.launcher_config["llama"]["llama-next-vulkan"]["server_bin"], "a", encoding="utf-8") as stream:
            stream.write("\n# built again\n")
        self.memory = {"llama-next-vulkan": "fails"}
        self.assertEqual((self.go(made)["state"], [argv[3] for argv in self.measures()]), ("waits", ["llama-next-vulkan"]))

    def test_a_measured_file_that_was_not_chosen_leaves_the_registry(self):
        self.upgraded()
        chosen, measured = self.file("Q4_K_M"), self.file("Q4_K_S")
        found = self.ids()
        self.assertEqual(list(found), [chosen])
        self.assertEqual(found[chosen]["context_bytes_per_token"], 4096.0)
        self.assertEqual(found[chosen]["of"], self.registry().describe(measured)["id"])
        # it was there before the upgrade: it is his, and stays
        self.setUp()
        measured = self.on_disk(FREE, "Test-Model-7B-heretic-Q4_K_S.gguf")
        self.register(measured)
        self.upgraded()
        self.assertEqual(sorted(self.ids()), sorted([self.file("Q4_K_M"), measured]))

    def test_an_upgrade_that_he_leaves_registers_nothing(self):
        self.memory["llama-vulkan"] = (11500.0, 716800)
        doc = self.upgraded(context=MILLION)
        self.assertEqual(len(self.ids()), 1)
        doc = self.answer(doc, len(doc["ask"]["answers"])).read()
        self.assertEqual((doc["state"], self.ids()), ("stopped", {}))
        self.assertIn(self.file("Q4_K_S"), doc["ask"]["names"]["files"])  # so it is among those that he may delete

    def test_what_could_not_be_measured_keeps_the_formula_and_says_so(self):
        for says in ("nothing", "refuses"):
            with self.subTest(says):
                self.memory["llama-vulkan"] = says
                self.hands.ran.clear()
                doc = self.upgraded()
                self.assertEqual((doc["context"], len(self.measures())), (MILLION, 1))
                self.assertIn(upgrademeasure.FORMULA, [rule["says"] for rule in doc["rules"]])
                self.assertIn("the card did not say what it held" if says == "nothing" else "something else", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))

    def test_no_memory_is_measured_without_the_limits(self):
        """A start that is refused for them says nothing of the model: the upgrade waits, and the formula does not take the place of the figures."""
        fell = mock.patch.object(upgrade, "missing_limits", side_effect=lambda *_: [] if not self.hands.ran or upgrade.DOING["memory"] not in self.said else ["il limite"])
        with fell:
            doc = self.upgraded()
        self.assertEqual((doc["state"], doc["wait"]["what"], self.measures(), doc["memory"]["why"]), ("waits", "limits", [], None))
        self.assertNotIn(upgrademeasure.FORMULA, [rule["says"] for rule in doc["rules"]])

    def test_the_figures_of_another_model_are_not_counted_with(self):
        doc = self.upgraded()
        runner = upgrade.Runner(upgrade.Upgrade.open(doc["id"]).dir, self.launcher_config, self.hands)
        runner.doc = doc
        self.assertEqual(list(upgrademeasure.figures(runner)), ["llama-vulkan"])
        runner.doc = {**doc, "model": "other/Model"}
        self.assertIsNone(upgrademeasure.figures(runner))

    def test_a_measurement_beside_another_one_waits_for_it(self):
        busy = [(1, "overgear: launcher answered 409 calibration_running: busy\n")]
        self.hands.plays["memfit"] = lambda argv: busy.pop() if busy else self.play_memfit(argv)
        with mock.patch.object(upgrade, "BUSY_S", 0.0):
            doc = self.upgraded()
        self.assertEqual((len(self.measures()), doc["memory"]["figures"] is not None), (2, True))


class ClueTest(MemoryBase):
    """An open clue that says that the launcher counts the memory of the architecture wrong."""

    def setUp(self):
        super().setUp()
        path = write_model(os.path.join(self.work, "Older-Q4_K_M.gguf"), 5)
        registry = self.registry()
        self.older = registry.add(registry.describe(path))["id"]
        registry.set_start(self.older, {"engine": "llama-vulkan", "options": {}})  # the architecture is known
        phases.Campaign.create(paths.campaign_root(), path, "Q4_K_M", HALF, "older")
        self.clue = {"kind": "memory-prediction", "key": "under:llama-vulkan:llama", "says": "it says", "italian": "Il conto della memoria è sbagliato di 1,2 GB.", "at": "2026-12-21T10:00:00+01:00", "evidence": []}
        self.stays = False
        clues.merge(clues.register_path(), "older", [self.clue], "2026-12-21T12:00:00+01:00")
        self.hands.plays["clues"] = self.play_clues

    def play_clues(self, argv: list) -> tuple:
        clues.merge(clues.register_path(), argv[-1], [self.clue] if self.stays else [], "2026-12-23T12:00:00+01:00")
        return 0, ""

    def test_a_memory_clue_is_settled_by_measuring(self):
        doc = self.upgraded()
        self.assertEqual(self.hands.ran[-3:-1], [["memfit", self.older, "--engine", "llama-vulkan"], ["clues", "check", "older"]])
        self.assertNotIn("--despite", self.new())
        self.assertEqual([rule for rule in doc["rules"] if rule["what"] == "clues"], [])

    def test_a_memory_clue_that_stays_is_passed_and_named(self):
        self.stays = True
        doc = self.upgraded()
        self.assertEqual((len(self.measures()), self.new().count("--despite")), (1, 1))
        self.assertEqual([(rule["says"], rule["gap"]) for rule in doc["rules"] if rule["what"] == "clues"], [(self.clue["italian"], None)])
        self.upgraded()
        self.assertEqual(len(self.measures()), 1)  # its figures are there: measuring it again would say the same


SPEC = cure("drafts", options={"spec": 5})
REAL_SEARCHES = upgrademeasure.searches
PARTS = [{"part": "small operations", "ms": 1.94}, {"part": "read trial", "ms": 40.0}, {"part": "matrix products", "ms": 3.12}, {"part": "attention", "ms": 0.75}, {"part": "head", "ms": 0.2}, {"part": "unknown", "ms": None}]


class SearchBase(PhasesBase):
    """A campaign `mine` whose engine the loop can work on. `improve` is the real command, and its job is played: it ends as the next of `self.runs` says, `{"minutes", "rounds": those of `PhasesBase.improve`, "gains": the gain in
    percent of each winner by its workload}` with what the last run of IMPROVE.json has over one that finished, or an exit code. The adoption moves the start of the loop, as the real one does."""

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.object(upgrademeasure, "searches", REAL_SEARCHES), mock.patch.object(improve, "markdown", return_value="")):  # the rounds of a test have not all that the report of a loop says
            patch.start()
            self.addCleanup(patch.stop)
        self.runs = []

    def played(self, argv: list) -> int:
        if argv[0] != "improve-run":
            return super().played(argv)
        run = self.runs.pop(0) if self.runs else {}
        if isinstance(run, int):
            return run
        path = os.path.join(self.mine.dir, "improve", "IMPROVE.json")
        before = read(path)
        fsio.write_json(path, self.after_run(before, dict(run), float(argv[argv.index("--budget-minutes") + 1])))
        return 0

    def after_run(self, before: dict, run: dict, budget: float) -> dict:
        minutes, rounds, gains = run.pop("minutes", 30), run.pop("rounds", ()), run.pop("gains", None)
        self.improve(*rounds)
        doc = {**before, **{key: value for key, value in read(self.mine.dir, "improve", "IMPROVE.json").items() if key not in ("start", "runs", "engine")}}
        for number, turn in enumerate(doc["rounds"]):
            turn.update({"started": None, "ended": None, "workloads": doc["workloads"], "base": doc["base"], "table": findings.digest("llama-vulkan"), **turn}, parts=PARTS if number == 0 else [], base_checks=[], findings=[], notes=[], against=None, why=None)
            for judged in turn["series"]:
                judged.update(verdicts={}, change_pct=gains[number] if gains else {"u2": 5.0, "u5": 4.0})
        last = before["runs"][-1] if before["runs"] and not before["runs"][-1]["ended"] else None
        ended = {"started": "2026-12-23T01:00:00+01:00", "budget_minutes": budget, "spent_s": minutes * 60.0, "ended": "2026-12-23T05:00:00+01:00", "finished": True, "stopped": False, "why": "it ended", **run}
        doc["runs"] = [*(before["runs"][:-1] if last else before["runs"]), ended]
        return doc

    def play_adopt(self, argv: list) -> tuple:
        code, text = super().play_adopt(argv)
        if code == 0:
            made = campaign.Campaign.open(paths.campaign_root(), argv[1])
            improve.stand_at(made, self.launcher_config, adopt.arm_of(made._read_json("adopt", "ADOPT.json")))
        return code, text

    def searched(self) -> list:
        """The words of each `improve` that ran, the file of an arm by its name."""
        return [line.removeprefix("improve ") for line in self.ran("improve")]

    def report(self, doc: dict) -> dict:
        parts = re.split(r"^## (.+)\n", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "AGGIORNAMENTO.md")), flags=re.MULTILINE)
        return dict(zip(parts[1::2], parts[2::2]))


class SearchTest(SearchBase):
    def test_the_loop_runs_after_the_baseline_from_the_winners_file(self):
        doc = self.go(self.taken())
        self.assertEqual(self.ran()[:len(ONE) + 3], [*ONE, "improve --base base --budget-minutes 240", "skip profile", "screen --base base"])
        self.assertEqual(self.arm("base")["name"], "llama-vulkan")
        self.assertEqual(self.decided("profile", "skip"), "I costi più grandi di un passo su llama-vulkan, prima di ogni cambio: matrix products 3,1 ms; small operations 1,9 ms; attention 0,8 ms. Che cosa è stato provato per "
                         "ognuno è in improve/IMPROVE.md. (upgrade u1)")
        names = [step["name"] for step in doc["steps"]]
        self.assertEqual((doc["state"], names), ("done", ["limits", "intake", "quality", "engines", "drafters", "baseline", "improve", "profile", "screen", "confirm", "numerics", "adopt"]))
        self.assertEqual((self.said_of(doc, "improve"), self.said_of(doc, "profile")), ("Nessun cambio lo rende più veloce", "Ho visto dove va il tempo"))
        self.assertIn("- Nessuna differenza misurata: resta com'è.\n", self.report(doc)["Velocità"])
        self.assertIn(upgrade.DOING["improve"], self.said)

    def test_the_install_adopts_what_the_loop_found(self):
        self.runs = [{"rounds": (("passed", [SPEC]), ("passed", [QUEUE])), "gains": [{"u2": 1.0, "u5": 10.0}, {"cc": 20.0, "u5": 1.0}]}]
        doc = self.go(self.taken(**HEAD))
        adopted = read(self.mine.dir, "adopt", "ADOPT.json")["arm"]
        self.assertEqual((doc["state"], adopted["options"]["spec"], adopted["name"]), ("done", 5, "improve-r2-best"))
        self.assertIn("- Più veloce del 32,0 % di come era all'inizio delle misure.\n", self.report(doc)["Velocità"])  # 1.1 times 1.2, on the coding sessions where they were judged
        self.assertEqual((self.said_of(doc, "improve"), self.said_of(doc, "adopt")), ("Più veloce del 32,0 %", "Installato con llama-vulkan: 77,0 token al secondo"))
        self.assertNotIn("improve", self.report(doc).get("Da provare", ""))
        self.assertNotIn("Traceback", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))

    def test_experts_in_the_ram_have_one_start_from_the_baseline_to_the_adoption(self):
        """The launcher gives such a start its larger steps as soon as they are measured, and `adopt` refuses a series whose arms had another command line, or other variables, than the start that it makes."""
        starts, needed, real = {}, REAL_STEPS_NEEDED, self.play_job

        def start(where: str, arm: dict) -> None:
            spec = arms.ArmSpec(**{**{key: value for key, value in arm.items() if key != "workloads"}, "workloads": []})
            starts[where] = adopt._plan_start(spec, self.launcher_config, self.root, campaign.Campaign.open(paths.campaign_root(), "mine").state["invariants"])

        def plays(dossier, job_id):
            argv = read(dossier.dir, "jobs", job_id + ".json")["argv"]
            if argv[0] == "series":
                start(argv[3], next(arm for arm in read(self.mine.dir, "series", argv[3], "SERIES.json")["arms"] if arm["engine"] == engine))
            elif argv[0] == "improve-run":
                start("improve", read(self.mine.dir, "improve", "IMPROVE.json")["base"]["arm"])
            return real(dossier, job_id)

        def adopts(argv):
            start("adopt", read(argv[argv.index("--arm") + 1]))
            return self.play_adopt(argv)

        def says(launch, log):  # MiB of the buffers: a line of the tokens of a step and of the cells in use
            step, cells = (int(launch.argv[launch.argv.index(flag) + 1]) if flag in launch.argv else 512 for flag in ("-ub", "-c"))
            return steps.Reading(500, 100 + step * cells // (1 << 18))

        def measures(argv):
            steps.measure(argv[1], argv[3], int(argv[5]), self.launcher_config, root=self.root, note=self.said.append, ask=says)
            return 0, ""

        self.hands.plays["adopt"] = adopts
        self.write_meminfo(avail_kb=56 << 20)
        silent = lambda argv: (1, "overgear: the engine did not say what it would reserve on the card: its log is empty\n")  # noqa: E731
        one_of_two = lambda argv: (silent if argv[3] == "llama-vulkan" else measures)(argv)  # noqa: E731
        # which engine is the fastest, what the engines say, what its start has; the first leaves nothing in the registry
        for engine, play, given in (("llama-vulkan", silent, None), ("llama-hip", one_of_two, "1024:507904,2048:245760"), ("llama-vulkan", measures, "1024:507904,2048:245760")):
            with self.subTest(engine=engine, given=given), mock.patch.object(steps, "needed", needed), mock.patch.object(self, "play_job", plays), mock.patch.dict(self.speeds, {engine: (90.0, 130.0)}):
                starts.clear()
                self.hands.plays["steps"] = play
                doc = self.go(self.taken(moe=True))
                self.assertEqual((doc["state"], list(starts)), ("done", ["baseline", "improve", "screen", "adopt"]))
                self.assertGreater(starts["baseline"]["options"]["cpu_moe_layers"], 0)
                self.assertEqual({where: each["env_set"].get("LLAMA_UBATCH_SHORT") for where, each in starts.items()}, dict.fromkeys(starts, given))
                self.assertEqual([where for where, each in starts.items() if each != starts["adopt"]], [])

    def test_a_gain_whose_answers_did_not_pass_is_not_said(self):
        """What is installed is the arm that the loop began with."""
        self.runs, self.gate = [{"rounds": (("not made", [BATCH]),)}], {"improve-r1-best": False}
        doc = self.go(self.taken())
        self.assertEqual(self.ran("adopt"), ["adopt --arm llama-vulkan"])
        self.assertNotIn("Più veloce", self.report(doc)["Velocità"])
        self.assertNotIn("Nessuna differenza", self.report(doc)["Velocità"])

    def test_a_loop_that_was_paused_goes_on_with_the_minutes_it_had_left(self):
        made, real = self.taken(), self.hands.wait
        doc_file = lambda: os.path.join(self.mine.dir, "improve", "IMPROVE.json")  # noqa: E731

        def wait(dossier, job_id):
            job = os.path.join(dossier.dir, "jobs", job_id + ".json")
            if read(job)["argv"][0] != "improve-run":
                return real(dossier, job_id)
            doc = read(doc_file())
            fsio.write_json(doc_file(), {**doc, "runs": [{"started": "2026-12-23T01:00:00+01:00", "budget_minutes": 240.0, "spent_s": 6000.0, "ended": None, "finished": False, "stopped": False, "why": None}]})
            fsio.write_json(job, {**read(job), "state": "failed", "exit_code": 143, "pid": 1, "pid_start": 1})
            fsio.write_text(os.path.join(made.dir, upgrade.PAUSE_FILE), "now\n")
            time.sleep(20)  # the watcher of the run cuts it

        with mock.patch.object(self.hands, "wait", wait), mock.patch.object(upgrade, "POLL_S", 0.01), mock.patch.object(gate, "stop_leftover", return_value="stopped"):
            doc = self.go(made)
        self.assertEqual(doc["state"], "paused")
        self.runs = [{"minutes": 200}]
        made.write({**doc, "state": "running"})
        doc = self.go(made)
        self.assertEqual((doc["state"], self.searched()), ("done", ["--base base --budget-minutes 240", "--budget-minutes 240"]))
        self.assertEqual(len(read(self.mine.dir, "improve", "INSTALL.json")["runs"]), 1)

    def test_a_run_that_ended_before_its_time_goes_on_with_the_rest(self):
        self.runs = [{"minutes": 100, "finished": False, "why": "the card does not answer"}, {"minutes": 20}]
        self.go(self.taken())
        self.assertEqual(self.searched(), ["--base base --budget-minutes 240", "--budget-minutes 140"])

    def test_a_loop_whose_time_ran_out_gives_the_arm_it_stands_at(self):
        self.runs = [{"minutes": 241, "finished": False, "why": "the budget of 240 minutes is spent", "rounds": (("passed", [THREADS]),)}]
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], len(self.searched()), read(self.mine.dir, "adopt", "ADOPT.json")["arm"]["options"]["threads"]), ("done", 1, 12))
        self.assertIn("Il tempo di questa ricerca è finito: tengo il più veloce trovato finora.", self.report(doc)["Decisioni"])

    def test_a_loop_that_somebody_stopped_gives_the_arm_it_stands_at(self):
        self.runs = [{"minutes": 20, "finished": False, "stopped": True, "why": "a stop was asked for", "rounds": (("passed", [THREADS]),)}]
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], len(self.searched()), [rule for rule in doc["rules"] if rule["what"] == "improve"]), ("done", 1, []))

    def test_a_loop_that_a_power_off_ended_goes_the_way_of_a_power_off(self):
        self.runs = [{"minutes": 60, "finished": False, "stopped": True, "why": "the machine went off with improve under way"}, {"minutes": 10}]
        flags, standing = [], {"pending": [{"id": "o1"}]}
        real = self.hands.command

        def command(argv, started=lambda pgid: None):
            flags.append((argv[0], os.environ.get(powerlog.ENV_FLAG)))
            if argv[0] == "improve" and flags[-1][1]:
                standing["pending"] = []  # the hold of the loop used his word up
            return real(argv, started)

        with mock.patch.object(powerlog, "standing", lambda lab=None: standing), mock.patch.object(self.hands, "command", command):
            doc = self.go(self.taken())
            self.assertEqual((doc["state"], doc["ask"]["what"], len(self.searched())), ("asks", "power", 1))
            doc = self.go(self.answer(doc, 1))
        self.assertEqual((doc["state"], self.searched()[1:], ("improve", "1") in flags), ("done", ["--budget-minutes 180"], True))

    def test_a_loop_that_failed_twice_does_not_cost_the_install(self):
        self.ends["improve-run"] = [(1, "KeyError: 'parts'")] * 2
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], len(self.searched()), doc["questions"]), ("done", 2, 0))
        self.assertIn("La ricerca di velocità si è interrotta per un errore del programma: tengo il più veloce trovato finora.", self.report(doc)["Decisioni"])
        self.assertIn("KeyError: 'parts'", slurp(os.path.join(upgrade.Upgrade.open(doc["id"]).dir, "DIARIO.md")))
        self.assertIn("profile --arm base", self.ran())  # it has no round whose costs could take the place of the phase
        # one that failed once is made again, and its result counts
        self.ends["improve-run"], self.runs = [(1, "the launcher is gone")], [{"rounds": (("passed", [THREADS]),)}]
        doc = self.go(self.taken())
        self.assertEqual((len(self.searched()), [rule for rule in doc["rules"] if rule["what"] == "improve"], read(self.mine.dir, "adopt", "ADOPT.json")["arm"]["options"]["threads"]), (2, [], 12))

    def test_a_base_off_a_card_with_room_costs_the_install_two_pairs_of_arms(self):
        """Its start does the same every time. Two arms of Muse at 1,048,576 tokens take some 19 minutes: called again for as long as there were minutes left, the search made that pair 13 times and tried no cure."""
        real, says = self.played, "not all on the card, which had room for it: 1021 MiB of the 23008 MiB ..."

        def two_arms(hands, sid, kind, specs, compare, rules_):
            os.makedirs(os.path.join(self.mine.dir, "series", sid))
            return {"arms": {spec.name: {"failed": None, "disturbed": False, "repeated": None, "off_card": says} for spec in specs}}

        def played(argv):
            if argv[0] == "improve-run":
                start = improve._spec(read(self.mine.dir, "improve", "IMPROVE.json")["start"])
                try:
                    improve.Hands(self.mine, self.launcher_config, ["u2", "u5"], root=self.root).pair(start, "improve-r1-pair", ["u2", "u5"])
                except improve._Ended as end:
                    self.runs = [{"minutes": 19.4, "finished": end.finished, "stopped": end.stopped, "why": end.why}]
                except improve.ERRORS:
                    self.runs = [1]
            return real(argv)

        with mock.patch.object(improve.Hands, "_series", two_arms), mock.patch.object(self, "played", played):
            doc = self.go(self.taken())
        self.assertEqual((doc["state"], len(self.searched()), doc["questions"]), ("done", 2, 0))
        self.assertEqual(sorted(name for name in os.listdir(os.path.join(self.mine.dir, "series")) if "off-card" in name), ["improve-r1-pair-off-card-1", "improve-r1-pair-off-card-2"])

    def test_after_an_install_next_names_no_adoption(self):
        """The loop kept a number of drafts, and the screen another knob over it: what is adopted is both, and the loop goes on from there, or is over."""
        self.moves = {"xfer": {"u2": 5}}
        for finished, after in ((True, "campaign complete: every phase is done or skipped"), (False, "scripts/overgear improve mine")):
            with self.subTest(finished=finished), mock.patch.object(campaign.Campaign, "_works_step", lambda made: None):
                self.runs = [{"minutes": 240, "finished": finished, "rounds": (("passed", [SPEC]),)}]
                self.go(self.taken(**HEAD))
                adopted = adopt.arm_of(read(self.mine.dir, "adopt", "ADOPT.json"))
                self.assertEqual((adopted.options["spec"], adopted.name), (5, "same"))
                loop = read(self.mine.dir, "improve", "IMPROVE.json")
                self.assertEqual((loop["start"]["arm"]["options"], loop["start"]["arm"]["config_patch"]), (adopted.options, adopted.config_patch))
                self.assertIsNone(improve.standing(self.mine, self.launcher_config, self.root))
                self.assertEqual(campaign.Campaign.open(paths.campaign_root(), "mine").next_step(), after)

    def test_the_screen_leaves_out_the_knobs_the_loop_touched(self):
        self.runs = [{"rounds": (("passed", [SPEC]),)}]
        self.go(self.taken(**HEAD))
        self.assertEqual(self.ran("screen"), ["screen --base base-u1 --without spec"])
        self.assertEqual(self.arm("base-u1")["options"]["spec"], 5)  # `base` is the file that the loop was given, and stays

    def test_a_loop_that_touched_every_knob_skips_the_screen(self):
        self.runs = [{"rounds": (("passed", [SPEC]),)}]
        with mock.patch.object(upgrademeasure, "touched", lambda loop, engine: [knob["id"] for knob in upgrademeasure.knobs.load(engine)]):
            doc = self.go(self.taken(**HEAD))
        self.assertEqual((doc["state"], len(self.ran("screen")), self.said_of(doc, "screen")), ("done", 1, "Non ci sono impostazioni da provare"))
        self.assertIn("no knob arm to try on llama-vulkan: ub was not tried (--without)", self.decided("screen", "skip"))

    def test_two_changes_of_the_arithmetic_get_one_numerics_of_the_whole(self):
        """Against the loop's start with what keeps the same bits: what the loop itself writes in WHOLE.base.arm.json."""
        self.runs = [{"rounds": (("passed", [BATCH]), ("passed", [KERNEL]), ("passed", [THREADS]))}]
        self.go(self.taken())
        judged = self.ran("numerics")
        self.assertEqual(judged, ["numerics --base improve-r3-best-base --arm base-u1"])
        whole = improve.Loop("", read(self.mine.dir, "improve", "INSTALL.json"), None)._since_start()["base"]
        whole = arms.ArmSpec(**whole) if isinstance(whole, dict) else whole
        judged = self.arm("improve-r3-best-base")
        self.assertEqual((judged["options"], judged["config_patch"]), (whole.options, whole.config_patch))

    def test_what_confirm_kept_over_the_loop_is_judged_against_the_arm_it_was_confirmed_over(self):
        self.moves, self.runs = {"kvq8": {"u2": 4}}, [{"rounds": (("passed", [THREADS]),)}]
        self.go(self.taken())
        self.assertEqual(self.ran("confirm", "numerics"), ["confirm numbers --old base-u1 --new numbers " + CONFIRM, "numerics --base base-u1 --arm numbers"])

    def test_an_engine_with_no_table_of_its_own_is_searched_too(self):
        self.speeds = {"llama-vulkan": (60.0, 90.0), "llama-hip": (75.1, 120.0)}
        doc = self.go(self.taken())
        self.assertEqual((doc["state"], self.searched(), self.ran("profile")), ("done", ["--base base --budget-minutes 240"], []))
        self.assertIn("improve", [step["name"] for step in doc["steps"]])

    def test_what_comes_after_the_search_has_a_name(self):
        """A runner that is gone right after the search: the sentence of the one that takes the upgrade up says the phase that follows."""
        made = self.taken()
        self.go(made)
        doc = made.read()
        names = [step["name"] for step in doc["steps"]]
        runner = upgrade.Runner(made.dir, self.launcher_config, self.hands)
        for last, after in (("baseline", "improve"), ("improve", "profile")):
            runner.doc = {**doc, "steps": doc["steps"][:names.index(last) + 1]}
            self.assertEqual(runner._where(), after)

    def test_a_search_does_not_begin_without_the_limits(self):
        with mock.patch.object(upgrademeasure, "_next", side_effect=[["improve", "t1"]]), mock.patch.object(upgrade, "missing_limits", return_value=["il limite"]), \
                self.assertRaises(upgrade.Waits) as waits:
            upgrademeasure.search(mock.Mock(_opened=lambda: mock.Mock(running_job=lambda: None), searches=0))
        self.assertEqual(waits.exception.what, "limits")

    def test_a_runner_that_died_while_the_loop_ran_waits_for_its_job(self):
        made, real = self.taken(), self.hands.wait

        def wait(dossier, job_id):
            if read(dossier.dir, "jobs", job_id + ".json")["argv"][0] == "improve-run":
                raise Killed
            return real(dossier, job_id)

        with mock.patch.object(self.hands, "wait", wait), self.assertRaises(Killed):
            self.go(made)
        self.assertEqual((self.go(made)["state"], len(self.searched())), ("done", 1))


if __name__ == "__main__":
    fast.main()

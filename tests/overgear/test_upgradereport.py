"""Tests of the user's report of an upgrade, `AGGIORNAMENTO.md`: what it says, in Italian, from the record and from what the campaign wrote.

The upgrade is the real one, on the site and the machine of test_upgrade.py. The phases of its campaign are another task's and are played here (`adopted`): they leave what a campaign leaves once its arm is
adopted, in the shape that `overgear.adopt` and `overgear.series` give it.
"""

from __future__ import annotations

import os
import re
from unittest import mock

from overgear import bumpfile, campaign, cli, fsio, paths, upgrade, upgradearch, upgradereport

from .test_upgrade import FREE, LAST, ORIGINAL, UpgradeBase, slurp, write_model

HEADINGS = ["Installato", "Velocità", "Prova", "Decisioni", "Domanda", "Non riuscito", "Sul disco", "Da provare", "Cervello"]
CHOSEN, OTHER, WHOLE = "Test-Model-7B-heretic-Q4_K_M.gguf", "Test-Model-7B-heretic-Q4_K_S.gguf", "Test-Model-7B-Q8_0.gguf"
# The figures of an adopted arm that ran twice: its writing of a text (`u2`) and of code (`u5`), and the prompts that it read cold, a coding session's and the long document's.
ARMS = {"new1": {"failed": None, "disturbed": False, "summary": {word: {"n": 10, "median": median, "min": median - 5, "max": median + 5, "worst": median - 5} for word, median in (("u2", 71.03), ("u5", 97.78))},
                 "prompt_reading": {"cc": {"n": 29, "median": 670.75, "tokens": 8736}, "w4": {"n": 1, "median": 603.16, "tokens": 77877}}},
        "new2": {"failed": None, "disturbed": False, "summary": {word: {"n": 10, "median": median, "min": median - 5, "max": median + 5, "worst": median - 5} for word, median in (("u2", 70.95), ("u5", 97.82))},
                 "prompt_reading": {}}}
DECIDED = {"engines": "Va su llama-vulkan; agli altri 2 motori mancano 3,1 GB di memoria", "baseline": "Parte da llama-vulkan: 67,7 token al secondo"}


def leave(data, *names: str) -> str:
    """Write a JSON file of a dossier, and the dossier when it is not there; its path."""
    path = os.path.join(*names)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fsio.write_json(path, data)
    return path


def adopted(found: campaign.Campaign, upgrade_id: str, engine: str = "llama-vulkan", **changes) -> dict:
    """Leave in the campaign what its phases leave: the decisions of the upgrade, those that nothing was tried in, the series of the adopted arm and ADOPT.json, which is returned."""
    invariants, state = found.state["invariants"], found.state
    invariants["files"] = invariants["files"] or [{"path": invariants["model"], "size": os.path.getsize(invariants["model"])}]
    for phase in state["phases"].values():
        phase.update(status="done", decision="a decision of an earlier day")
    for phase, says in DECIDED.items():
        state["phases"][phase]["decision"] = "%s. (upgrade %s)" % (says, upgrade_id)
    leave(state, found.dir, "stato.json")
    leave({"arms": {"old1": {"failed": "it did not start"}, **ARMS}}, found.dir, "series", "c1", "RESULT.json")
    leave({}, found.dir, "profile", "PROFILE.json")
    doc = {"arm": {"file": "arm.json", "name": "new", "model_id": "test-model-1", "engine": engine, "options": {}}, "start": {"engine": engine, "options": {"max_context": invariants["context"], "spec": 5}},
           "launch": {"sid": "c1", "arms": ["new1", "new2"]}, "commit": "0123abcd" * 5, **changes}
    leave({name: value for name, value in doc.items() if value is not None}, found.dir, "adopt", "ADOPT.json")
    return doc


class ReportBase(UpgradeBase):
    def installed(self, words: str | None = "Test Model 7B", asked=(), **changes) -> dict:
        """The record of an upgrade that installed its model."""
        def phases(runner) -> bool:
            adopted(campaign.Campaign.open(paths.campaign_root(), runner.doc["slug"]), runner.doc["id"], **changes)
            return True

        with mock.patch.object(upgrade.Runner, "_phases", phases):
            doc = self.upgraded(words, **dict(asked))
        self.assertEqual(doc["state"], "done")
        return doc

    def dossier(self, doc: dict) -> str:
        return os.path.join(upgrade.upgrades_root(), doc["id"])

    def report(self, doc: dict) -> str:
        """The report that the run left."""
        return slurp(os.path.join(self.dossier(doc), "AGGIORNAMENTO.md"))

    def sections(self, text: str) -> dict:
        """What is under each heading of a report, without the empty lines around it."""
        parts = re.split(r"^## (.+)\n", text, flags=re.MULTILINE)
        return {heading: body.strip("\n") for heading, body in zip(parts[1::2], parts[2::2])}

    def of(self, doc: dict) -> dict:
        return self.sections(upgradereport.text(self.dossier(doc), doc))


class ReportTest(ReportBase):
    def test_the_report_of_a_finished_upgrade(self):
        doc = self.installed()
        text, slug = self.report(doc), "test-model-7b-heretic-q4-k-m"
        parts = self.sections(text)
        self.assertTrue(text.startswith("# «Test Model 7B»\n\nIl modello è installato.\n\n## Installato\n\n"), text)
        self.assertEqual(list(parts), ["Installato", "Velocità", "Decisioni", "Domanda", "Sul disco", "Da provare"])  # he is asked what may go; nothing failed, and no brain was to be moved
        chosen, other, whole = self.local(FREE, CHOSEN), self.local(FREE, OTHER), self.local(ORIGINAL, WHOLE)
        for part in ("`%s` (17,0 GB)" % chosen, "Q4_K_M", "1.048.576 token", "llama-vulkan", "spec 5", "0123abcd"):
            self.assertIn(part, parts["Installato"])
        self.assertEqual(parts["Velocità"].splitlines(), ["- Testo: 71,0 token al secondo", "- Codice: 97,8 token al secondo", "- Prima lettura di un testo lungo (77.877 token): 129 secondi, 603 token al secondo"])
        # one line for each decision, with its figures; those of an earlier day are not this upgrade's
        self.assertEqual(parts["Decisioni"].splitlines(), ["- Motore: Va su llama-vulkan; agli altri 2 motori mancano 3,1 GB di memoria.", "- Velocità di partenza: Parte da llama-vulkan: 67,7 token al secondo."])
        # what was downloaded and is not installed is named with its size, and is still there
        for part in ("`%s` (30,0 GB): l'originale" % whole, "`%s` (16,0 GB)" % other, "In tutto 46,0 GB", "si tolgono soltanto se lo scegli tu"):
            self.assertIn(part, parts["Sul disco"])
        self.assertNotIn(chosen, parts["Sul disco"])
        self.assertTrue(all(map(os.path.exists, (chosen, other, whole))))
        # each command that it names is one that he can type
        commands = re.findall(r"`scripts/overgear ([^`]+)`", text)
        self.assertEqual(commands, ["upgrade --answer u1 u1-q1 <numero>", "families " + slug])  # it has looked for speed itself
        for command in commands:
            cli.build_parser().parse_args(command.split())

    def test_the_report_is_there_when_it_failed(self):
        self.hands.plays["duel"] = lambda argv: (1, "overgear: the tool died\n")
        doc = self.upgraded()
        self.assertEqual((doc["state"], doc["ask"]["what"]), ("asks", "failed"))
        parts = self.sections(self.report(doc))
        self.assertEqual(list(parts), ["Domanda", "Non riuscito", "Sul disco"])
        self.assertIn("«Confronto i file con l'originale»", parts["Non riuscito"])
        self.assertIn("`%s`" % os.path.join(self.dossier(doc), "DIARIO.md"), parts["Non riuscito"])  # where the error is, for whoever repairs it
        self.assertIn("the tool died", slurp(os.path.join(self.dossier(doc), "DIARIO.md")))
        self.assertNotIn("the tool died", self.report(doc))
        # nothing is installed: all that was downloaded is named, and he may still want it
        self.assertIn("In tutto 63,0 GB", parts["Sul disco"])
        self.assertIn("se vai avanti servono ancora", parts["Sul disco"])
        # and when it ended there
        doc.update(state="failed", ask=None)
        path = upgradereport.write(self.dossier(doc), doc)
        self.assertEqual(path, os.path.join(self.dossier(doc), "AGGIORNAMENTO.md"))
        self.assertIn("\n\nNon è riuscito: resta il modello di prima.\n\n", self.report(doc))
        parts = self.sections(self.report(doc))
        self.assertEqual(list(parts), ["Non riuscito", "Sul disco"])
        self.assertNotIn("se vai avanti", parts["Sul disco"])

    def test_a_question_stops_with_the_command_that_answers_it(self):
        """Each that stops an upgrade, and the module asks no other. The one that stands beside its end is in the report of a finished upgrade."""
        self.assertEqual(set(re.findall(r'\bAsk\("([\w-]+)"', slurp(upgrade.__file__) + slurp(upgradearch.__file__))), set(upgrade.QUESTIONS))
        for what in filter(upgrade.QUESTIONS.get, upgrade.QUESTIONS):
            with self.subTest(what):
                question = upgrade.Ask(what, "Cancello questo file?", [("Sì, cancellalo", {})], files=["/m/x.gguf"])
                with mock.patch.object(upgrade.Runner, "_limits", side_effect=question):
                    doc = self.upgraded()
                command = "scripts/overgear upgrade --answer %s %s-q1 <numero>" % (doc["id"], doc["id"])
                self.assertEqual(upgradereport.question(doc), ["Cancello questo file?", "- /m/x.gguf", "1. Sì, cancellalo", "2. " + LAST, "Per rispondere: " + command])
                self.assertEqual(self.sections(self.report(doc))["Domanda"], "Cancello questo file?\n\n- /m/x.gguf\n1. Sì, cancellalo\n2. %s\n\nPer rispondere: `%s`" % (LAST, command))
                self.assertIn("\n\nServe una tua risposta. Intanto resta il modello di prima.\n\n", self.report(doc))

    def test_every_state_has_its_first_line(self):
        """And the report has it as soon as the record says so, whoever writes the record: the runner, a pause, an answer."""
        doc = self.upgraded("Test Modello")
        for state, says in (("running", "Non è ancora finito. A che punto è: scripts/overgear upgrade --show u1"), ("paused", "In pausa. Per riprendere: scripts/overgear upgrade --resume u1"), ("waits", "Aspetto che esca."),
                            ("stopped", "Lasciato stare: resta il modello di prima."), ("failed", "Non è riuscito: resta il modello di prima."), ("done", "Il modello è installato.")):
            doc.update(state=state, ask=None, waits_for="Aspetto che esca." if state == "waits" else None)
            upgrade.Upgrade.open("u1").write(doc)
            self.assertEqual((upgradereport.state(doc), self.report(doc).split("\n\n")[1].rstrip("\n")), (says, says))
        self.assertLessEqual(set(upgrade.STATES), set(upgradereport.STATE))

    def test_the_template_has_the_headings_in_their_order_and_an_empty_one_is_left_out(self):
        template = slurp(upgradereport.TEMPLATE)
        self.assertEqual(re.findall(r"^## (.+)$", template, re.MULTILINE), HEADINGS)
        self.assertNotIn(template.splitlines()[0], self.report(self.installed()))  # what the template says of itself
        self.assertNotRegex(self.report(self.installed()), r"\{\{|\n\n\n|\n## [^\n]+\n+(?:## |\Z)")

    def test_a_wait_and_what_a_rule_decided_are_said_once(self):
        with mock.patch.object(upgrade.Runner, "_limits", side_effect=upgrade.Waits("engine", "Aspetto che esca un motore.", 7)):
            made = self.made()
            made.write({**made.read(), "rules": [{"at": "", "what": "clues", "says": "Il conto della memoria può essere sbagliato.", "gap": 2}]})
            doc = self.go(made)
        self.assertEqual((self.report(doc).count("Aspetto che esca un motore."), self.sections(self.report(doc))), (1, {
            "Decisioni": "- Il conto della memoria può essere sbagliato.",
            "Domanda": "Ci riprovo da solo una volta al giorno.\n\n1. Riprova adesso\n2. %s\n\nPer rispondere: `scripts/overgear upgrade --answer u1 u1-q1 <numero>`" % LAST}))

    def test_an_adoption_with_no_figures_says_so(self):
        """An older ADOPT.json names no series, and an arm that failed has no speed."""
        for changes in ({"launch": None}, {"launch": {"sid": "c1", "arms": ["old1"]}}, {"launch": {"sid": "c7", "arms": ["new1"]}}):
            with self.subTest(changes):
                self.assertEqual(self.sections(self.report(self.installed(**changes)))["Velocità"], "- Non misurata.")
        self.assertIn("modifica", self.sections(self.report(self.installed(start={"engine": "llama-vulkan", "options": {}, "config_patch": {"llama": {"extra_args": ["-ub", "512"]}}})))["Installato"])

    def test_what_an_engine_serves_in_another_type_is_a_decision_that_is_said(self):
        """`requantized` of the intake: nothing measures what it changes, so he is told."""
        doc = self.installed(engine="strata-q4")
        directory = os.path.join(paths.campaign_root(), doc["slug"])
        served = {"tensors": 250, "from": "BF16", "to": "Q8_0", "bytes": 1, "rule": "", "measured": False}
        for engines, said in (({"strata-q4": {"requantized": served}}, True), ({"strata-q4": {"requantized": None}, "strata": {"requantized": served}}, False)):  # the adopted engine's alone
            leave({"engines": engines}, directory, "intake.json")
            self.assertEqual("- Il motore strata-q4 usa 250 parti del file in Q8_0 e non in BF16: quanto cambia le risposte non è misurato." in self.of(doc)["Decisioni"].splitlines(), said)
        self.assertNotIn("improve", self.of(doc)["Da provare"])  # it has looked for speed itself
        self.assertIn("families", self.of(doc)["Da provare"])

    def test_what_was_not_tried_and_what_a_bump_left_are_named(self):
        doc = self.installed()
        found = campaign.Campaign.open(paths.campaign_root(), doc["slug"])
        for phase in ("profile", "screen", "confirm"):
            found.state["phases"][phase].update(status="skipped", decision=None, skip_reason="no knob arm to try on llama-vulkan")
        leave(found.state, found.dir, "stato.json")
        os.unlink(os.path.join(found.dir, "profile", "PROFILE.json"))
        doc["bump"] = {"id": "p1", "measured": [], "unmeasured": [], "refused": [], "left": 9, "commit": "c" * 40}
        says = self.of(doc)["Da provare"]
        self.assertIn("Non provato: dove va il tempo e altre impostazioni del motore", says)
        self.assertNotIn("knob", says)
        self.assertNotIn("families", says)  # it reads the profile, which this campaign has not made
        self.assertIn("9 righe", says)
        self.assertIn(os.path.join(bumpfile.bump_dir("p1"), "BUMP.md"), says)

    def test_what_the_improve_loop_tried_is_no_longer_to_try(self):
        """The two phases are skipped then too, because the loop did their work: his Muse, after 3 rounds and 188 minutes, read that nobody had looked where the time goes."""
        doc = self.installed()
        found = campaign.Campaign.open(paths.campaign_root(), doc["slug"])
        for phase in ("profile", "screen", "confirm"):
            found.state["phases"][phase].update(status="skipped", decision=None, skip_reason="the improve loop did it (improve/IMPROVE.md, 3 rounds, 188 minutes)")
        leave(found.state, found.dir, "stato.json")
        self.assertIn("Non provato", self.of(doc)["Da provare"])
        leave({"runs": [{"budget_minutes": 240, "spent_s": 11280.0, "finished": True, "stopped": False}], "rounds": []}, found.dir, "improve", "IMPROVE.json")
        self.assertNotIn("Non provato", self.of(doc)["Da provare"])

    def test_the_disk_says_what_is_there(self):
        """A file that is gone is no longer named, the part of a download that never ended is, and one of several parts is one line."""
        doc = self.installed()
        os.unlink(self.local(FREE, OTHER))
        half = write_model(self.local(FREE, "Half-Q5_K_M.gguf") + ".part", 2)
        parts = [write_model(self.local(FREE, "Two-Q6_K-0000%d-of-00002.gguf" % number), 3) for number in (1, 2)]
        doc["brought"] += [{"repo": FREE, "quant": "Q5_K_M", "files": [self.part(half.removesuffix(".part"))], "bytes": 20 * 10**9}, {"repo": FREE, "quant": "Q6_K", "files": [self.part(path) for path in parts], "bytes": 6 * 10**9}]
        says = self.of(doc)["Sul disco"]
        self.assertNotIn(OTHER, says)
        self.assertIn("`%s` (2,0 GB)" % half, says)
        self.assertIn("`%s` e un altro file (6,0 GB)" % parts[0], says)
        self.assertIn("In tutto 38,0 GB", says)

    def test_a_drafter_that_is_used_is_installed_too(self):
        self.site.publish(ORIGINAL, {WHOLE: 30, "dflash-Test-Model-7B-Q8_0.gguf": (1.9, {"drafter": True})}, downloads=500)
        doc = self.installed()
        self.assertIn(doc["drafter"]["path"], self.of(doc)["Installato"])
        self.assertNotIn("dflash", self.of(doc)["Sul disco"])
        self.assertIn("dflash", self.of({**doc, "drafter": None})["Sul disco"])  # one that the model has no use for

    def test_files_that_were_on_the_disk_are_not_its_affair(self):
        self.on_disk(ORIGINAL, WHOLE)
        self.assertNotIn(WHOLE, self.report(self.installed()))

    def test_the_brain_is_told_as_it_ended(self):
        doc = self.installed()
        self.assertNotIn("Cervello", self.of(doc))
        doc["asked"]["brain"] = True
        record = {"id": "r3", "model": "new-1", "old": "old-1", "state": "kept", "switched_at": None, "why": "the word is not in the answer"}
        for changes, says, others in (
                ({}, ["resta old-1", "new-1", "the word is not in the answer"], ["brain set"]),
                ({"state": "stopped", "why": "the launcher does not answer"}, ["resta old-1", "the launcher does not answer", "scripts/overgear brain set new-1"], ["--resume"]),
                ({"state": "examining", "why": None}, ["La prova di new-1 come cervello di overgear non è finita"], ["resta", "brain set"]),  # a pause cut it
                ({"state": "done", "why": None, "switched_at": "2026-12-22T10:00:00+01:00"}, ["Il cervello di overgear è new-1", "scripts/overgear brain set old-1"], ["--resume"]),
                ({"state": "stopped", "why": "its batch is paused", "switched_at": "2026-12-22T10:00:00+01:00"}, ["Il cervello di overgear è new-1", "its batch is paused", "scripts/overgear brain set --resume r3"], []),
                ({"state": "stopped", "old": None, "why": "no card"}, ["resta nessuno"], [])):
            with self.subTest(changes):
                doc["brain"] = {**record, **changes}
                for part in says:
                    self.assertIn(part, self.of(doc)["Cervello"])
                for part in others:
                    self.assertNotIn(part, self.of(doc)["Cervello"])

    def test_a_report_that_cannot_be_written_stops_nothing(self):
        with mock.patch.object(upgradereport, "text", side_effect=KeyError("size")):
            doc = self.installed()
        self.assertEqual((doc["state"], os.path.exists(os.path.join(self.dossier(doc), "AGGIORNAMENTO.md"))), ("done", False))
        self.assertIn("KeyError: 'size'", slurp(os.path.join(self.dossier(doc), "DIARIO.md")))

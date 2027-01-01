"""Tests that the documentation of overgear says what the code does.

The documents are the product (spec 6.4): a local model follows them literally. So what can be checked against the code is checked:

- the project skill that sends a new session to the documents, and the one-line pointers in the files an agent reads first;
- every command the program registers has a heading in REFERENCE.md, and every heading names a command;
- every relative link inside `overgear/docs` leads to a file (and to a heading, when it names one);
- every `scripts/overgear <command>` line of a code block parses with the real command line (a wrong option spelling fails here);
- the sections of PROCEDURE.md are the phases of the campaign, in order, every phase is built and gives its command, and the steps before `new` are told;
- every function or module the documents name as the code that enforces a rule exists;
- every key of the files a campaign writes (stato.json, arm.json, RESULT.json, ...) is explained in REFERENCE.md: the files are made by
  a real series on the fake engine, so a key added to the code without its line in the reference fails here;
- the past mistakes of PITFALLS.md each carry a symptom, a date and a guard;
- the code jobs: the code map of the README names every module, the rules of a code job name the code that enforces them and give the code's numbers,
  MODES.md gives the driver table the code reads, and the skill and multi-engine.md point there.

No GPU and no launcher: the series is the one of the other tests, on the launcher's fake engine.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime
import glob
import importlib
import io
import json
import os
import re
import shlex
import unittest
from unittest import mock

from overgear import (adopt, answers, arms, batch, bumpfile, bumpfinal, bumpjudge, campaign, checks, cli, code, codejudge, drivers, duel, enginecheck, exact, explore,
                       families, findings, fsio, gate, handoff, hours, improve, jobs, launcher, logs, machine, nemoprofile, numerics, phases, profile, quality, rules,
                       scout, screen, series, seriesresult, stats, upgrade, upgradereport)
from overgear.campaign import Campaign

from .documents import DOCS, REPO, anchors, doc, every, flat, headings, item, items, parts, section, slug_of, slurp
from .test_arms import ArmsBase
from .test_batch import BatchBase
from .test_code import CodeBase
from .test_duel import DuelBase
from .test_exact import probe
from .test_jobs import JobsBase
from .test_phases import PhasesBase
from .test_scout import ScoutBase
from . import test_improve
from .test_findings import FindingsCampaignBase, UnusedSwitchTest, el_profile, times_profile, MACHINE
from .test_profile import CONC_BLOCK, FinishedSeriesBase, NemochonkSeriesBase, read as read_fixture, repeated
from .test_screen import BAD_OPTION, NEEDS_MTP, THREADS, UB, FinishedScreenBase
from .test_numerics import RunBase as NumericsRunBase, StrataBase as StrataNumericsBase
from .test_series import read_json, synthetic_arm

SKILL = os.path.join(REPO, ".claude", "skills", "overgear", "SKILL.md")
SKILL_NAME = os.path.relpath(SKILL, DOCS)  # as `item` and `every` name a document
DOC_NAMES = ("README.md", "PROCEDURE.md", "RULES.md", "PITFALLS.md", "LESSONS.md", "MODES.md", "REFERENCE.md", "KNOBS.md", "MAINTAIN.md", "CODE-MAP.md")


def fenced_blocks(text: str) -> list[str]:
    """The text of every fenced code block."""
    return re.findall(r"^```[^\n]*\n(.*?)^```", text, flags=re.S | re.M)


def resolve(token: str):
    """The module or object a dotted name like overgear.gate.card_free stands for, or raise AttributeError/ImportError."""
    parts = token.split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            found = getattr(found, name)
        return found
    raise ImportError(token)


class SkillTest(unittest.TestCase):
    def setUp(self):
        self.text = slurp(SKILL)
        match = re.match(r"---\n(.*?)\n---\n(.*)", self.text, flags=re.S)
        self.assertIsNotNone(match, "SKILL.md starts with a frontmatter between two --- lines")
        self.front, self.body = match.group(1), match.group(2)

    def test_the_frontmatter_names_the_skill_and_its_triggers(self):
        self.assertRegex(self.front, r"(?m)^name: overgear$")
        description = re.search(r"(?m)^description: (.+)$", self.front).group(1)
        for trigger in ("installa", "installare", "nuovo modello", "maxare", "massimizzare", "tok/s", "overgear"):
            self.assertIn(trigger, description)

    def test_the_body_states_the_contract_and_the_first_commands(self):
        for words in ("overgear/docs/README.md", "scripts/overgear new", "--quant", "--context", "scripts/overgear next", "tok/s"):
            self.assertIn(words, self.body)

    def test_a_name_starts_from_find_and_a_path_from_new(self):
        """The user may give a name and not a path (plan 5a): the first command is then `find`, and `fetch` brings the file `new` takes."""
        body = flat(self.body)
        for words in ("scripts/overgear find", "scripts/overgear fetch", "scripts/overgear duel", "If they gave a name", "If they gave a path"):
            self.assertIn(words, body)
        self.assertLess(body.index("scripts/overgear find"), body.index("scripts/overgear new"))

    def test_the_contract_says_adopt_commits_locally_and_nothing_else_is_committed_or_pushed(self):
        told = item(SKILL_NAME, "The user's sentence is the yes to install X.")
        for words in ("adopt", "one local commit", "nothing is pushed", "every other commit"):
            self.assertIn(words, told)

    def test_a_new_release_of_an_engine_is_a_pin_bump(self):
        """The user's "e uscito il nuovo aggiornamento" of an engine is a trigger of the skill, and its item sends it to `bump new`, for each family."""
        description = re.search(r"(?m)^description: (.+)$", self.front).group(1)
        self.assertIn("e uscito il nuovo aggiornamento", description)
        told = item(SKILL_NAME, "A new release of an engine")
        for words in ("e uscito il nuovo aggiornamento", "scripts/overgear bump new llama", "scripts/overgear bump new strata-q4", "scripts/overgear bump new strata",
                      "overgear/docs/procedure/bump.md", "the merges"):
            self.assertIn(words, told)

    def test_the_contract_has_five_items(self):
        self.assertEqual(re.findall(r"(?m)^(\d)\. ", section(SKILL_NAME, "The contract")), list("12345"))

    def test_the_front_page_has_the_same_table(self):
        """Who opens the documents and not the skill finds the same sentences with the same first commands."""
        def table(text: str) -> dict:
            return {said: re.findall(r"`(scripts/overgear [^`]+)`", run) for said, run in re.findall(r'(?m)^\| (".+?) \| (.+) \|$', text)}
        self.assertGreater(len(table(self.body)), 12)
        self.assertEqual(table(self.body), table(slurp(os.path.join(DOCS, "README.md"))))

    def rows(self) -> dict:
        """The table of what the user says: `{the sentences of a row: the commands of its second cell}`."""
        told = section(SKILL_NAME, "What the user says, and what you run")
        return {cells[1].strip(): re.findall(r"`(scripts/overgear [^`]+)`", cells[2]) for cells in (line.split("|") for line in told.splitlines() if line.startswith("| \""))}

    def commands(self, sentence: str) -> list:
        return next(commands for said, commands in self.rows().items() if '"%s"' % sentence in said)

    def test_the_users_sentences_reach_their_commands(self):
        """A local model with no other help reads one table: the user's sentence, in Italian or in English, then the one command."""
        description = re.search(r"(?m)^description: (.+)$", self.front).group(1)
        for words in ("aggiungi", "mettilo come motore overgear", "usalo come cervello di overgear", "aggiornati", "ferma", "a che punto"):
            self.assertIn(words, description)
        for sentence, first in (("aggiungi X", 'upgrade "<X>"'), ("add X", 'upgrade "<X>"'), ("install X at Y with context Z", 'upgrade "<X>" --quant <Y> --context <Z>'), ("make it the brain", "brain set"), (
                                 "installa X a Y con contesto Z", 'upgrade "<X>" --quant <Y> --context <Z>'), ("aggiungi X e mettilo come motore overgear", 'upgrade "<X>" --brain'),
                                ("aggiornati a X", 'upgrade "<X>" --brain'), ("mettilo come motore overgear", "brain set"), ("usalo come cervello di overgear", "brain set"), ("usa X come cervello di overgear", 'brain set "<X>"'),
                                ("a che punto è?", "upgrade --show"), ("ferma", "pause"), ("continua", "resume")):
            with self.subTest(sentence):
                self.assertEqual(self.commands(sentence)[0], "scripts/overgear " + first)
        for path in ("AGENTS.md", "docs/agent-guide.md", "overgear/docs/README.md", "overgear/docs/MODES.md"):
            text = slurp(os.path.join(REPO, path))
            for words in ("scripts/overgear upgrade", "scripts/overgear brain set"):
                self.assertIn(words, text, path)

    def test_every_command_of_the_table_parses(self):
        """With what the user said in the places of the letters: a command that a weak model copies has to be whole."""
        parser, said = cli.build_parser(), {"<X>": "Flint 40B", "<Y>": "Q4_K_M", "<Z>": "131072", "<slug>": "mine", "<family>": "llama"}
        commands = [command for found in self.rows().values() for command in found]
        self.assertGreater(len(commands), 10)
        for command in commands:
            for letter, words in said.items():
                command = command.replace(letter, words)
            with self.subTest(command), contextlib.redirect_stderr(io.StringIO()):
                self.assertNotIn("<", command)
                parser.parse_args(shlex.split(command)[1:])
        self.assertEqual(parser.parse_args(shlex.split(self.commands("aggiungi X")[0].replace("<X>", "Flint 40B"))[1:]).words, ["Flint 40B"])

    def test_no_step_of_an_upgrade_is_the_models(self):
        """What it prints tells the model which of four things to do, in the words that the code prints; and a request of the model's would load it beside what runs."""
        told = flat(section(SKILL_NAME, "What the user says, and what you run") + section(SKILL_NAME, "After `upgrade`"))
        for words in ("next: scripts/overgear upgrade-wait", "Per rispondere: scripts/overgear upgrade --answer <uN> <question id> <numero>", "Aspetto", "overgear: ", "no step of the upgrade is yours", "Do not run it", "never yours", "`Cancella`", "1048576", "524288"):
            self.assertIn(words, told)
        ask = {"says": "Quale?", "names": {}, "answers": ["Uno", upgrade.LAST], "id": "u1-q1"}
        self.assertEqual(upgradereport.question({"id": "u1", "ask": ask})[-1], "Per rispondere: scripts/overgear upgrade --answer <uN> <question id> <numero>".replace("<uN>", "u1").replace("<question id>", "u1-q1"))

    def test_a_clue_and_the_hours_have_their_commands(self):
        """Plans 9b and 9c: an open clue goes from `clues fix` to `clues land`, with a reader in between, and the hours are read after a campaign."""
        clue = item(SKILL_NAME, "An open clue")
        steps = ("scripts/overgear clues list --open", "scripts/overgear clues fix <id>", "scripts/overgear batch run <id>", "scripts/overgear code diff <cN>", "scripts/overgear clues land <cN> --reviewed", "scripts/overgear clues undo <id>")
        self.assertEqual(sorted(steps, key=clue.index), list(steps))
        self.assertIn("scripts/overgear hours <slug>", self.body)
        self.assertIn("`clues land`", item(SKILL_NAME, "The user's sentence is the yes"))


class EntryPointsTest(unittest.TestCase):
    """The files an agent reads first send it to overgear/docs/README.md (spec 1)."""

    def test_the_pointers_exist(self):
        for relative in ("AGENTS.md", "docs/agent-guide.md", "docs/multi-engine.md", "README.md"):
            text = slurp(os.path.join(REPO, relative))
            self.assertRegex(text, r"\]\((\.\./)?overgear/docs/README\.md\)", relative)

    def test_the_pointer_of_the_agent_rules_names_the_contract(self):
        text = slurp(os.path.join(REPO, "AGENTS.md"))
        self.assertRegex(text, r"(?i)new model.*overgear|overgear.*new model")


class ReferenceHeadingsTest(unittest.TestCase):
    """REFERENCE.md is the index: a reader opens it and one file more, so a command or a format that it leaves out is not there for him, and one with two places has no authority."""

    INDEXED = re.compile(r"^\| \[([^\]]+)\]\((reference/[\w-]+\.md)#([^)]+)\) \| \S", flags=re.M)

    def test_every_command_has_a_heading_and_every_heading_a_command(self):
        cli.build_parser()
        found = [(part, words) for part in parts("REFERENCE.md") for _, _, words in headings(slurp(os.path.join(DOCS, part))) if words.startswith("overgear ") and words != "overgear reference"]
        self.assertEqual(sorted(words.removeprefix("overgear ") for _, words in found), sorted(cli.COMMANDS), "each command has one heading `overgear <command>` in one file of overgear/docs/reference")

    def test_the_index_names_every_command_and_every_format_once(self):
        """The formats are the headings that name a file (`X.json`, `Files of ...`, `A ... file`, `A ... table`): each has one line in the index, which leads to its heading."""
        cli.build_parser()
        rows = self.INDEXED.findall(slurp(os.path.join(DOCS, "REFERENCE.md")))
        labels = [label for label, _, _ in rows]
        self.assertEqual([label for label in labels if labels.count(label) > 1], [])
        self.assertEqual(sorted(set(cli.COMMANDS) - set(labels)), [], "add a line to the tables of commands in REFERENCE.md")
        formats = [(part, words) for part in parts("REFERENCE.md")[1:] for _, _, words in headings(slurp(os.path.join(DOCS, part))) if re.search(r"\.json\b|\.md$|^Files of |^(An?|The) .*\b(file|table|check|bench|shape)\b|^Exam files|^Arm files", words)]
        self.assertGreater(len(formats), 70)
        for part, words in formats:
            with self.subTest(words):
                self.assertIn((words, part, slug_of(words)), rows, "add its line to the tables of files in REFERENCE.md")


class SizeTest(unittest.TestCase):
    """A small model reads a file whole or not at all, and a line of a thousand characters hides what it says from a reader and from a diff."""

    LIMIT, LINE = 60_000, 240
    GENERATED = ("KNOBS.md",)  # `scripts/overgear knobs --markdown` writes it from the catalog, and `scripts/overgear knobs` prints it shorter

    def test_no_document_is_too_long_to_be_read_whole(self):
        long = {name: os.path.getsize(os.path.join(DOCS, name)) for name in every() if name not in self.GENERATED}
        self.assertEqual({name: size for name, size in long.items() if size > self.LIMIT}, {}, "split it by subject, and put the new file in its index")
        self.assertLess(long["README.md"], 12_000)
        for name in ("PROCEDURE.md", "RULES.md", "PITFALLS.md", "REFERENCE.md"):
            self.assertLess(long[name], 24_000, "%s is an index: the text goes in the folder %s/" % (name, name[:-3].lower()))

    def test_no_line_is_too_long(self):
        found = []
        for name in every():
            fenced = False
            for number, line in enumerate(slurp(os.path.join(DOCS, name)).split("\n"), 1):
                if line.lstrip().startswith("```"):
                    fenced = not fenced
                elif not fenced and len(line) > self.LINE and name not in self.GENERATED:
                    found.append("%s:%d has %d characters" % (name, number, len(line)))
        self.assertEqual(found, [], "break the line, and make a table with long cells a list")


class CodeMapTest(unittest.TestCase):
    """CODE-MAP.md says what each module is for, by layer, and who may import whom: the code keeps to it."""

    PACKAGE = os.path.join(REPO, "overgear")

    def layers(self) -> dict[str, int]:
        """The layer of each module of the page: `knobs` for the row `knobs/`."""
        found: dict[str, int] = {}
        for part in re.split(r"(?m)^## ", slurp(os.path.join(DOCS, "CODE-MAP.md")))[1:]:
            number = re.match(r"Layer (\d+): ", part)
            for row in re.findall(r"(?m)^\| (`.*?) \|", part) if number else ():
                for name in re.findall(r"`(\w+)(?:\.py|/)`", row):
                    self.assertNotIn(name, found, "%s is in the map twice" % name)
                    found[name] = int(number.group(1))
        return found

    def modules(self) -> dict[str, str]:
        """Each module of the package and its file. A folder that the page has among the data and the programs is no module: nothing of the package imports it."""
        found, beside = {}, section("CODE-MAP.md", "Data and programs beside the modules")
        for name in os.listdir(self.PACKAGE):
            path = os.path.join(self.PACKAGE, name)
            if name.endswith(".py") and name != "__init__.py":
                found[name[:-len(".py")]] = path
            elif os.path.isfile(os.path.join(path, "__init__.py")) and "`%s/`" % name not in beside:
                found[name] = os.path.join(path, "__init__.py")
        return found

    def test_every_module_is_in_the_map_once(self):
        self.assertEqual(sorted(self.layers()), sorted(self.modules()), "give the module its row in the layer that it belongs to")

    def test_no_module_imports_one_of_a_layer_below_it(self):
        layers, wrong = self.layers(), []
        for name, path in self.modules().items():
            for node in ast.parse(slurp(path)).body:  # the imports of the module itself: one inside a function is a call back, which is how a lower layer is reached
                if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "overgear":
                    inner = node.module.split(".")[1:]
                    wrong += ["%s (layer %d) imports %s (layer %d)" % (name, layers[name], other, layers[other])
                              for other in (inner[:1] or [alias.name for alias in node.names]) if other in layers and layers[other] > layers[name]]
        self.assertEqual(wrong, [], "import it inside the function that needs it, or move what both need to a layer above")

    def test_every_folder_of_the_package_is_in_the_map(self):
        text = slurp(os.path.join(DOCS, "CODE-MAP.md"))
        folders = sorted(name for name in os.listdir(self.PACKAGE) if os.path.isdir(os.path.join(self.PACKAGE, name)) and name != "__pycache__")
        self.assertEqual([name for name in folders if "`%s/`" % name not in text], [])


class LinksTest(unittest.TestCase):
    LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")

    def problems(self, path: str, only: str = "") -> list:
        """The relative links of a document that lead nowhere, those whose target begins with `only` from the root of the repository."""
        found, name = [], os.path.relpath(path, REPO)
        for target in self.LINK.findall(slurp(path)):
            if re.match(r"[a-z]+:", target):
                continue
            file_part, _, anchor = target.partition("#")
            leads = os.path.normpath(os.path.join(os.path.dirname(path), file_part)) if file_part else path
            if not os.path.relpath(leads, REPO).startswith(only):
                continue
            if not os.path.exists(leads):
                found.append("%s: %s does not exist" % (name, target))
            elif anchor and leads.endswith(".md") and anchor not in anchors(leads):
                found.append("%s: %s has no heading #%s" % (name, file_part or name, anchor))
        return found

    def test_every_relative_link_leads_to_a_file_and_a_heading(self):
        self.assertEqual([problem for name in every() for problem in self.problems(os.path.join(DOCS, name))], [])

    def test_every_link_of_the_repository_to_these_documents_leads_to_a_file_and_a_heading(self):
        documents = [path for path in glob.glob(os.path.join(REPO, "**", "*.md"), recursive=True, include_hidden=True)
                     if not re.match(r"(overgear/(docs|prompts)|models|\.git|\.claude/worktrees)/", os.path.relpath(path, REPO))]
        self.assertGreater(len(documents), 10)
        self.assertEqual([problem for path in documents for problem in self.problems(path, "overgear/docs")], [])

    def test_every_document_that_a_text_names_exists(self):
        """The code, its data and the scripts name a document by its path (`overgear/docs/procedure/clues.md`), in what they print too: a file that moved leaves them wrong with no test of theirs that says so."""
        found = []
        for place in ("overgear", "firemine", "scripts", "engines", ".claude/skills/overgear", "docs"):
            for path in glob.glob(os.path.join(REPO, place, "**", "*"), recursive=True):
                relative = os.path.relpath(path, REPO)
                if not path.endswith((".py", ".json", ".sh", ".md", ".service", ".timer")) or relative.startswith(("overgear/prompts/", "overgear/docs/")):
                    continue
                for named in set(re.findall(r"overgear/docs/[\w./-]*\w\.md", slurp(path))):
                    if not os.path.exists(os.path.join(REPO, named)):
                        found.append("%s names %s" % (relative, named))
        self.assertEqual(found, [])

    def test_the_index_of_a_subject_leads_to_each_of_its_files(self):
        for name in ("PROCEDURE.md", "REFERENCE.md", "RULES.md", "PITFALLS.md"):
            linked = {target.partition("#")[0] for target in self.LINK.findall(slurp(os.path.join(DOCS, name)))}
            self.assertEqual([part for part in parts(name)[1:] if part not in linked], [], name)
        self.assertEqual([name for name in DOC_NAMES if name not in {*self.LINK.findall(doc("README.md")), "README.md"}], [], "the front page leads to every subject")

    def test_the_documents_exist_and_are_not_empty(self):
        self.assertEqual(sorted(DOC_NAMES), sorted(name for name in os.listdir(DOCS) if name.endswith(".md")))
        for name in every():
            self.assertGreater(len(slurp(os.path.join(DOCS, name)).strip()), 500, name)


class LessonsTest(unittest.TestCase):
    """LESSONS.md is for a model with no stronger one beside it: it is read whole or it is of no use."""

    def setUp(self):
        self.text = doc("LESSONS.md")

    def test_it_is_short_enough_to_be_read_whole(self):
        self.assertLess(len(self.text.encode("utf-8")), 18_000, "a new lesson takes the place of an old one: what is told at length is in its source")

    def test_the_rules_come_first_and_hold_the_lessons_that_cost_most(self):
        rules = section("LESSONS.md", "The rules")
        self.assertLess(self.text.index("## The rules"), self.text.index("## The cases"))
        for words in ("Give each part its floor", "Write down the gain you expect before you measure", "Prove that the change ran before you explain its speed", "Force a decode before you believe a speed",
                      "Compare every prediction with its measurement", "Profile again after each gain"):
            self.assertIn("**%s" % words, rules)
        predictions = section("LESSONS.md", "Two predictions that nobody compared")
        for words in ("Drafts missing from a baseline", "A context sized four times too large"):
            self.assertIn(words, predictions)

    def test_every_case_names_where_its_figures_come_from(self):
        cases = re.split(r"^### ", section("LESSONS.md", "The cases"), flags=re.M)[1:]
        self.assertGreaterEqual(len(cases), 11)
        for case in cases:
            with self.subTest(case.split("\n")[0]):
                self.assertRegex(case, r"docs/amd-rdna3\.md#|`scripts/llama-patches`")


class CommandLinesTest(unittest.TestCase):
    """What the documents tell the agent to type is what the command line accepts."""

    @staticmethod
    def arguments(line: str) -> list | None:
        """The arguments of a documented `scripts/overgear ...` line, placeholders filled in, or None for another line."""
        line = re.sub(r"\s+#.*$", "", line.strip())
        if not line.startswith("scripts/overgear "):
            return None
        line = re.sub(r"\[[^\]]*\]", "", line)  # [--max-minutes N]: optional, left out
        words = shlex.split(line)[1:]
        return [re.sub(r"<[^>]*>", "1", word) for word in words]  # "1" fits a number, a name and a path alike: the shape is checked

    def test_every_documented_command_line_parses(self):
        parser = cli.build_parser()
        checked = 0
        for name in (*every(), "../../.claude/skills/overgear/SKILL.md"):
            for block in fenced_blocks(slurp(os.path.join(DOCS, name))):
                for line in block.splitlines():
                    argv = self.arguments(line)
                    if argv is None or "--help" in argv:
                        continue
                    checked += 1
                    err = io.StringIO()
                    with contextlib.redirect_stderr(err):
                        try:
                            parser.parse_args(argv)
                        except SystemExit as stop:
                            self.fail("%s: `%s` does not parse (exit %s): %s" % (name, line.strip(), stop.code, err.getvalue().strip()))
        self.assertGreater(checked, 15)

    def test_every_command_that_the_rules_name_for_the_rule_option_takes_it(self):
        """RULES.md lists the commands that take `--rule key=value`: `profile` was in the list and refused the option ("unrecognized arguments")."""
        sentence = re.search(r"`--rule key=value`(?:\*\*)? \(([^)]*)\)", doc("RULES.md"))
        self.assertIsNotNone(sentence)
        named = re.findall(r"`([a-z][a-z-]*(?: [a-z]+)?)`", sentence.group(1))
        self.assertGreaterEqual(len(named), 8)
        parser = cli.build_parser()
        for name in named:
            with self.subTest(name):
                command = parser
                for word in name.split():
                    action = next(each for each in command._actions if isinstance(each, argparse._SubParsersAction))
                    command = action.choices[word]
                self.assertIn("--rule", command._option_string_actions, "RULES.md says `%s` takes --rule" % name)

    def test_every_command_named_in_prose_exists(self):
        cli.build_parser()
        texts = {name: doc(name) for name in DOC_NAMES}
        texts["SKILL.md"] = slurp(SKILL)
        for name, text in texts.items():
            for word in re.findall(r"scripts/overgear ([a-z][\w-]*)", text):
                self.assertIn(word, cli.COMMANDS, "%s names `scripts/overgear %s`" % (name, word))


class ProcedureTest(unittest.TestCase):
    def setUp(self):
        self.text = doc("PROCEDURE.md")

    def sections(self) -> dict:
        """`{phase: (its number, the text of its file)}`, in the order of the files."""
        found = {}
        for part in parts("PROCEDURE.md"):
            match = re.fullmatch(r"procedure/(\d\d)-(\w+)\.md", part)
            if match:
                found[match.group(2)] = (int(match.group(1)), slurp(os.path.join(DOCS, part)))
        return found

    def test_one_file_per_phase_in_phase_order(self):
        sections = self.sections()
        self.assertEqual(list(sections), list(campaign.PHASES))
        for number, (name, (written, text)) in enumerate(sections.items(), 1):
            self.assertEqual(written, number)
            self.assertTrue(text.startswith("# %d. %s\n" % (number, name)), name)

    def test_no_phase_is_left_unbuilt_and_none_says_it_is(self):
        """Plan 5a built phases 2, 3, 4 and 10: the code skips none as `not built yet`, and no section of the procedure says one is."""
        self.assertEqual(campaign.NOT_BUILT, {})
        refusal = "numerics for <engine> is not built: the engine has no STRATA_FOLLOW"  # what the phase says of a strata-inkling arm: the one sentence of a built phase that says it
        abliteration = "abliterating published weights is not built yet"  # what `quality` says of making an abliterated file: no phase, a thing that no plan has built (spec 6.6)
        for phase, (_, body) in self.sections().items():
            self.assertNotIn("not built yet", body.replace(refusal, "").replace(abliteration, "").replace(abliteration.capitalize(), ""), phase)

    def test_every_phase_gives_its_command(self):
        sections = self.sections()
        for phase in campaign.PHASES:
            self.assertIn("scripts/overgear %s " % phase, sections[phase][1], phase)
        self.assertIn("scripts/overgear refusals <slug>", sections["quality"][1])  # `next` prints `quality`, which needs the count: the section says to run it first
        self.assertIn("scripts/overgear drafters-vocab <slug>", sections["drafters"][1])
        self.assertIn("scripts/overgear engines <slug> --upstream", sections["engines"][1])
        self.assertIn("scripts/overgear adopt <slug> --arm <arm.json>", sections["adopt"][1])

    def test_only_the_novelty_checks_tell_the_driver_to_skip_the_phases_that_say_what_a_file_is(self):
        """Phases 2 to 4 are built and a normal install runs them: a row that still says to skip them (as the one of `baseline` did when `next` printed `skip ... not built yet`)
        sends a weak driver past the quality gate. Only the speed check of a published quant skips them, and its section says so."""
        novelty = slurp(os.path.join(DOCS, "procedure/novelty.md"))
        for pattern in (r"skip`?\s+`?quality`?(,| and)\s+`?engines`?", r"skip`?\s+`?engines`?(,| and)\s+`?drafters`?"):
            self.assertNotRegex(self.text.replace(novelty, ""), pattern)
        self.assertRegex(flat(novelty), r"`skip` quality, engines and drafters")
        row = item("procedure/05-baseline.md", "`overgear: <earlier phase> has no decision")
        for words in ("run `quality`, `engines` and `drafters` as their sections say", "only for a speed check of a published quant"):
            self.assertIn(words, row)

    def test_adopt_is_one_shell_call_with_the_stop_for_a_driver_the_launcher_serves(self):
        """The launcher refuses a calibration while any engine runs, and a driver whose model runs at the launcher has its next request load the model again after a stop: the stop
        and the adoption are one call, in the command's part, in the refusal's row and in MODES.md, and in mode 2 the step is Claude's (the executor runs `scripts/overgear` only)."""
        body = self.sections()["adopt"][1]
        call = "scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json>"
        self.assertIn(call, fenced_blocks(body)[0])
        told = flat(body.replace("**", ""))
        for words in ("in one shell call", "In mode 2 this step is (Claude)", "this is the only form that works", "never `scripts/firemine stop` in one call and `adopt` in the next"):
            self.assertIn(words, told)
        row = item("procedure/10-adopt.md", "`overgear: ...: an engine runs at the launcher")
        self.assertIn(call, row)
        self.assertNotIn("then run again", row)
        modes = flat(doc("MODES.md"))
        self.assertIn("So is `adopt`", modes)
        self.assertIn("scripts/firemine stop && scripts/overgear adopt <slug> --arm <arm.json>", modes)

    def test_a_campaign_that_confirmed_nothing_is_told_to_adopt_the_baselines_winner(self):
        """A screen with no survivor skips `confirm` and `numerics`, and `next` then prints `adopt`: every document that tells the skip says what `adopt` takes, so the campaign is not left
        with a command that refuses (the arm is the baseline's, its figures are the record's, and it has no old side)."""
        bare = lambda text: flat(text.replace("**", ""))  # noqa: E731
        screen, adopt_ = bare(self.sections()["screen"][1]), bare(self.sections()["adopt"][1])
        self.assertIn("The campaign then adopts the baseline's winner", screen)
        for words in ("or, when nothing was confirmed", "the baseline's winner", "series/baseline/SERIES.json", "baseline only: nothing was compared", "no old side and no change"):
            self.assertIn(words, adopt_)
        reference = bare(section("REFERENCE.md", "overgear adopt"))
        for words in ("A baseline arm", "the baseline's arm llama-vulkan has fields that differ from the arm file's (options)", "Nothing was compared in a sweep"):
            self.assertIn(words, reference)

    def test_the_users_words_that_accept_an_engine_numerics_record_that_did_not_pass_are_told_where_a_driver_reads(self):
        """`adopt --engine-numerics-ok "<the user's words>"` is the one way into the adoption of a strata-nemochonk arm whose record failed by its figures: phases 9 and 10 and the
        reference say that the words are the user's (a driver asks and quotes, never writes them), what they lift and what they do not, and where they are recorded."""
        bare = lambda text: flat(text.replace("**", ""))  # noqa: E731
        sections = self.sections()
        flag = "--engine-numerics-ok \"<the user's words>\""
        for phase in ("numerics", "adopt"):
            body = bare(sections[phase][1])
            for words in (flag, "never writes them itself"):
                self.assertIn(words, body, phase)
        adopt_ = bare(sections["adopt"][1])
        for words in ("`engine_numerics_ok`", "`NOT PASSED`", "refused for an arm of another engine, for a record that passed (it needs no words) and when empty", "`scripts/overgear ncnumerics <slug> --arm <arm.json>`"):
            self.assertIn(words, adopt_)
        nc = bare(section("REFERENCE.md", "overgear ncnumerics"))
        self.assertIn(flag, nc)
        adopt_reference = bare(section("REFERENCE.md", "overgear adopt"))
        for words in ("scripts/overgear adopt <slug> --arm <arm.json> [--engine-numerics-ok \"<the user's words>\" --engine-numerics-of <made>]", "`engine_numerics_ok`, `null` when none were given", "the time under `engine_numerics_of`", "`NOT PASSED`",
                      "a driver asks them and quotes them and never writes them itself", "`ENGINE-NUMERICS.json` stays what was measured and the commit is the one it always is"):
            self.assertIn(words, adopt_reference)
        self.assertIn("`engine_numerics_ok`: the user's words, verbatim", bare(doc("REFERENCE.md")))

    def test_an_arm_that_carries_a_config_patch_is_adopted_into_the_start_and_the_documents_say_how(self):
        """The confirmed arm of an engine change (promote8 of 2026-12-19) is adopted like any other, with its own file: the change goes into the start of its model, so nobody edits the user's
        configuration or restarts the launcher for it. The phase, its check 6 and the reference say so, with the refusal of what a start does not hold in the words of the code, and nothing is left
        of the two steps by hand that it took before."""
        bare = lambda text: flat(text.replace("**", ""))  # noqa: E731
        body = bare(self.sections()["adopt"][1])
        for words in ("with the same arm file that `confirm` took as `--new`", "`options.start.config_patch`", "for the starts of this model alone", "`arm.config_patch`", "`start.config_patch`",
                      "a `variant`, an `env`, `extra_argv` or a `draft_route`", bare(adopt.REFUSED_ARM).split(": a code change")[0], "`systemctl --user restart firemine-serve`"):
            self.assertIn(words, body)
        for words in ("Do not adopt the base arm's file instead", "does not hold already", "in two steps", "by hand in ~/.config/firemine/config.json"):
            self.assertNotIn(words, body)
        reference, adopt_reference = bare(doc("REFERENCE.md")), bare(section("REFERENCE.md", "overgear adopt"))
        for words in ("A `config_patch` goes into the start", "a list extends the configured list", "asked for the arm with that part", bare(adopt.REFUSED_ARM),
                      '`Registry.set_start(<model id>, {"engine": <arm engine>, "options": <arm options>, "config_patch": <that part of the arm\'s patch, or null>})`'):
            self.assertIn(words, adopt_reference)
        self.assertNotIn("by hand in ~/.config/firemine/config.json", adopt_reference)
        self.assertIn("`config_patch` (the part of the arm's that the launcher's configuration did not hold when `adopt` ran", reference)

    def test_rows_that_suit_the_model_and_are_blocked_are_no_pin_bump_verdict(self):
        """`intake` judges the rows on the raw MemAvailable and on the builds of then: the stop that names plan 5b is for a model that no engine suits, and the others go on to the driver."""
        bare = lambda text: flat(text.replace("**", ""))  # noqa: E731
        engines = bare(self.sections()["engines"][1])
        for words in ("No engine suits the model", "An engine suits the model and is blocked", "no verdict on the pin", "raw MemAvailable", "`scripts/build-llama.sh`", "exit code 0"):
            self.assertIn(words, engines)
        reference = bare(section("REFERENCE.md", "overgear engines"))
        for words in ("When no engine is `supported`", "When an engine is `supported` and none is `runnable`", "no verdict on the pin", "Exit code 0 when the report was written and at least one engine suits the model"):
            self.assertIn(words, reference)

    def test_the_jobs_that_hold_the_lock_with_no_reservation_are_claudes_in_mode_2(self):
        """`refusals` and `drafters-vocab` load the campaign's model through the launcher and reserve nothing: the executor's own request to its model, after every tool call, would switch
        the launcher under the count or the answers. Each command block says (Claude) on the job's command and on its `wait`, not on the command that follows, and MODES.md lists both."""
        sections = self.sections()
        for phase, command, following in (("quality", "refusals", "quality"), ("drafters", "drafters-vocab", "drafters")):
            lines = [line for block in fenced_blocks(sections[phase][1]) for line in block.splitlines() if line.startswith("scripts/overgear")]
            started = next(index for index, line in enumerate(lines) if line.startswith("scripts/overgear %s <slug>" % command))
            self.assertTrue(lines[started].endswith("# (Claude) in mode 2"), lines[started])
            self.assertTrue(lines[started + 1].startswith("scripts/overgear wait <slug> <job>") and lines[started + 1].endswith("# (Claude) in mode 2"), lines[started + 1])
            self.assertTrue(lines[started + 2].startswith("scripts/overgear %s <slug>" % following) and "(Claude)" not in lines[started + 2], lines[started + 2])
            told = flat(sections[phase][1].replace("**", ""))
            self.assertIn("In mode 2 `%s` and its `wait` are (Claude)" % command, told)
        modes = flat(doc("MODES.md"))
        self.assertIn("`refusals` and `drafters-vocab` are yours too, each with its `wait`", modes)
        self.assertIn("no reservation", modes[modes.index("`refusals` and `drafters-vocab` are yours too"):])

    def test_no_step_that_mode_1_needs_is_claudes_alone(self):
        """Phase 2 needs a duel, and the documents made it Claude's, "never the local model (the mode 2 executor or a mode 1 driver)", for a hold that "can last longer than the launcher holds a request":
        a brain that followed them stopped at phase 2 of every install. The real duels held 164 to 5,005 s and the series that mode 1 runs, 15,434 s, with the same hand-off. A step that is marked
        (Claude) is the executor's to leave to Claude in mode 2 and the brain's own in mode 1, unless the step says in which mode it is Claude's."""
        procedure = flat(doc("PROCEDURE.md").replace("**", ""))
        skill = " ".join(slurp(SKILL).split())
        self.assertIn("In mode 1 the brain does it itself, unless the step says \"in mode 2\"", procedure)
        self.assertNotIn("never the local model", procedure)
        self.assertNotIn("a mode 1 driver", procedure)
        self.assertIn("In mode 1 the brain runs them itself", procedure)
        self.assertIn("duel-wait <name> <job> --max-minutes <N>", procedure)
        for name, text in (("PROCEDURE.md", procedure), ("SKILL.md", skill)):
            for found in re.finditer(r"(?:\(Claude\)[^.;]{0,40}\bduel\b|\bduel\b[^.;]{0,60}\(Claude\)|duel`? \(Claude)", text):
                self.assertIn("mode", text[found.start():found.end() + 80], "%s: %r is Claude's with no mode named" % (name, text[found.start():found.end() + 80]))
        self.assertIn("you run it in mode 1", skill)
        modes = flat(doc("MODES.md"))
        self.assertIn("`numerics`, `duel` (`duel-wait`, not `wait`) or `run`), wait for it", modes[modes.index("## Mode 1"):])

    def test_the_phases_have_the_same_parts(self):
        for phase in campaign.PHASES:
            body = self.sections()[phase][1]
            for part in ("**Command.**", "**Expected output.**", "**Checks.**", "**Write in PIANO.md.**", "**If it fails.**"):
                self.assertIn(part, body, "%s lacks %s" % (phase, part))

    def test_the_steps_before_new_are_told(self):
        """`find`, `fetch` and the duel come before `new` when the user gives a name: a section of their own, before phase 1, that sends back to the steps of the Novelty checks."""
        told = flat(slurp(os.path.join(DOCS, "procedure/find.md")).replace("**", ""))
        for words in ("scripts/overgear find <name>", "scripts/overgear fetch <name>", "scripts/overgear duel <name>", "scripts/overgear duel-wait", "FIND.md", "DUEL.md",
                      "scripts/overgear new", "the highest-precision file at hand", "--mmproj", "(Claude)"):
            self.assertIn(words, told)
        self.assertIn("(procedure/find.md)", section("PROCEDURE.md", "Before you start"))


class CodeReferencesTest(unittest.TestCase):
    """A document that names code names code that exists."""

    def test_every_dotted_name_resolves(self):
        problems = []
        for name in DOC_NAMES:
            for token in sorted(set(re.findall(r"`((?:overgear|firemine)\.[A-Za-z_][\w.]*)`", doc(name)))):
                try:
                    resolve(token)
                except (ImportError, AttributeError):
                    problems.append("%s: `%s`" % (name, token))
        self.assertEqual(problems, [])

    def test_the_rules_name_the_code_that_enforces_them(self):
        text = flat(doc("RULES.md"))
        named = set(re.findall(r"`(overgear\.[A-Za-z_][\w.]*)`", text))
        for needed in ("overgear.gate.gpu_lock", "overgear.gate.card_free", "overgear.gate.quiet", "overgear.gate.Guard",
                       "overgear.gate.drop_model_cache", "overgear.gate.warm_model_cache", "overgear.rules.freeze", "overgear.rules.check", "overgear.stats.verdict",
                       "overgear.stats.reached", "overgear.arms.check_invariants", "overgear.arms.run_arm", "overgear.series.create",
                       "overgear.series.resume", "overgear.gate.stop_leftover", "overgear.workloads.verify_prompts", "overgear.workloads.plan_requests",
                       "overgear.launcher.reservation", "overgear.logs.parse", "overgear.jobs.submit", "overgear.campaign.Campaign.start_phase",
                       "overgear.handoff.refuse_own_driver", "overgear.exact.compare", "overgear.kl.gate", "overgear.numerics.make_ids",
                       "overgear.numerics.ref_args", "overgear.numerics.run_ref_tool",
                       # the rules of a code job
                       "overgear.drivers.session", "overgear.code.attempt", "overgear.code.recover", "overgear.code.next_driver",
                       "overgear.drivers.order", "overgear.checks.require_took_effect", "overgear.batch._Run.precheck",
                       "overgear.batch._Run.guard_brain", "overgear.batch.run", "overgear.trees.make_tree", "overgear.trees.remove_tree",
                       "overgear.variants.load", "overgear.arms.arm_app", "overgear.checks.run", "overgear.exams.start",
                       "overgear.exams.goal",
                       # the pin bump
                       "overgear.bumpjudge.adoptable", "overgear.bumpadopt.adopt", "overgear.bumpadopt.commit"):
            self.assertIn(needed, named, "RULES.md does not say that %s enforces a rule" % needed)

    def test_the_numbers_of_the_rules_are_the_ones_of_the_code(self):
        text = flat(doc("RULES.md"))
        defaults = rules.DEFAULTS
        for fact in ("%g %%" % (defaults["verdict"]["min_rel"] * 100), "%d minutes" % defaults["max_hold_minutes"],
                     "%g GiB" % defaults["guard"]["mem_available_min_gib"], "%g MiB/s" % defaults["guard"]["swap_in_max_mib_s"],
                     "%g s" % defaults["guard"]["swap_in_window_s"], "%g GiB" % defaults["guard"]["swap_in_mem_gib"],
                     "%d s" % defaults["ready_timeout_s"], "1.5e9"):
            self.assertIn(fact, text)

    def test_the_quiet_row_states_the_two_gpu_limits_of_the_code(self):
        row = item("RULES.md", "The machine is quiet when an arm starts.")
        self.assertIn("busy below %d %%" % gate.QUIET_GPU_BUSY_PCT, row)
        self.assertIn("below %d ms per second" % gate.QUIET_GPU_OTHERS_MS_PER_S, row)

    def test_the_row_of_the_machine_while_the_arm_runs_states_the_limit_of_the_code_and_its_provenance(self):
        row = item("RULES.md", "The machine stays the arm's own while it runs.")
        self.assertIn("more than %g CPU cores" % rules.DEFAULTS["verdict"]["max_others_cores"], row)
        self.assertIn("(limit %g)" % rules.DEFAULTS["verdict"]["max_others_cores"], row)
        for words in ("`verdict.max_others_cores`", "2026-12-22", "0.02 to 0.80 cores", "21.1", "`overgear.arms.burst`", "`overgear.seriesresult.disturbed_arms`"):
            self.assertIn(words, row)

    def test_the_row_of_the_disturbed_arm_that_is_run_again_states_the_rule_of_the_code_and_its_provenance(self):
        row = item("RULES.md", "A disturbed arm is run again once, before the next one.")
        self.assertEqual(rules.DEFAULTS["repeat_disturbed"], 1)
        for words in ("`repeat_disturbed`, 1; 0 goes on without", "2026-12-22", "147.6 minutes", "`overgear.series.run_again`", "`overgear.arms.keep_disturbed`", "`arms/<arm>/%s/`" % arms.DISTURBED_DIR):
            self.assertIn(words, row)

    def test_the_reference_ends_a_series_whose_engines_do_not_start_with_the_sentence_of_the_code(self):
        self.assertIn("engine never became ready stop the series with `%s`" % series.CARD_MAYBE_STUCK, flat(doc("REFERENCE.md")))

    def test_the_numbers_of_the_gate_are_the_ones_of_the_code(self):
        gated = flat(section("RULES.md", "The answer-changing gate"))
        kl_rules = rules.DEFAULTS["kl"]
        for fact in ("%g times" % kl_rules["max_ratio"], "%g times" % kl_rules["max_p95_ratio"], "%g points" % kl_rules["top1_points"],
                     "%g nat" % kl_rules["flip_margin_nats"], "%g times" % kl_rules["floor_within"], "%g times" % kl_rules["floor_degraded"],
                     "%g points" % kl_rules["floor_top1_points"], "%g points" % kl_rules["degraded_top1_points"],
                     "%d most likely" % kl_rules["topk"], "%d tokens" % kl_rules["continuation_tokens"],
                     "%d resamples" % kl_rules["bootstrap"], "seed %d" % kl_rules["seed"],
                     "at most %g (`kl.zero_floor_kl_max`)" % kl_rules["zero_floor_kl_max"], "at least %g %% (`kl.zero_floor_top1_min_pct`)" % kl_rules["zero_floor_top1_min_pct"]):
            self.assertIn(fact, gated)

    def test_the_gate_is_enforced(self):
        self.assertIn("`overgear.kl.gate`", section("RULES.md", "The answer-changing gate"))

    def test_the_row_of_a_model_that_repeats_itself_states_the_numbers_of_the_code_and_what_they_were_measured_on(self):
        row = item("RULES.md", "A model that repeats itself without end has no speed.")
        for words in ("runs of %d pieces in a row (`REPEAT_RUN`)" % answers.REPEAT_RUN, "%d pieces or more (`REPEAT_PIECES`) or as many tokens" % answers.REPEAT_PIECES,
                      "a share of %g or more (`REPEAT_SHARE`)" % answers.REPEAT_SHARE, "half of them and two at least", "2026-12-22", "The 741 different answers",
                      "%d long answers or more (`REPEAT_LEAST`)" % answers.REPEAT_LEAST, "%g of them or more (`REPEAT_OF_ONE`)" % answers.REPEAT_OF_ONE,
                      "half of ten would refuse a good model in 11 % of the arms, and three quarters in 0.1 %",
                      "`overgear.answers.endless`", "`overgear.arms.run_arm`"):
            self.assertIn(words, row)
        self.assertNotIn("a model that turns only in the long contexts", row)  # the look at each workload by itself sees one that turns in three quarters of the long answers there, and the row says from which context on
        for unseen in ("begins after the first half of an answer", "a tool call, which counts as a good answer from %d tokens on" % answers.REPEAT_PIECES, "one letter without end at a cap of %d tokens" % answers.LETTER_TOKENS, "blank lines without end",
                       "fewer than three quarters of the long answers turn", "a clean arm is no proof that a long context is computed"):
            self.assertIn(unseen, row[row.index("What the rule does not see: "):])

    def test_the_documents_quote_what_an_arm_of_a_model_that_repeats_itself_says(self):
        circle = {"repeat": {"pieces": answers.REPEAT_PIECES, "share": 1.0}, "completion_tokens": 256, "workload": "u2"}
        said = answers.endless([dict(circle, prompt_sha="a"), dict(circle, prompt_sha="b")])
        quoted = said.replace("2 of 2", "<n> of <m>").replace("(u2)", "(<workloads>)")
        self.assertTrue(quoted.startswith(answers.ENDLESS + ": <n> of <m> ") and "(<workloads>)" in quoted, quoted)
        good = [dict(circle, prompt_sha="good %d" % number, repeat={"pieces": answers.REPEAT_PIECES, "share": 0.0}) for number in range(9)]
        alone = answers.endless(good + [dict(circle, prompt_sha=str(number), workload="cc") for number in range(answers.REPEAT_LEAST)]).replace("4 of 4", "<n> of <m>").replace("cc", "<workload>")
        self.assertTrue(alone.startswith(answers.ENDLESS + ": <n> of <m> ") and " of <workload> " in alone, alone)
        for name in ("REFERENCE.md", "PROCEDURE.md"):
            for sentence in (quoted, alone):
                self.assertIn("`%s`" % sentence, flat(doc(name)), name)

    def test_every_table_that_shows_a_failed_arm_leads_to_what_a_model_that_repeats_itself_means(self):
        """A trace, an exploration and the loop show the reason too; one row says what it means and what to do, that of the baseline."""
        for shown in ("`overgear: trace <name> failed: <why>; ", "`explore <name>: unclear (...)` with `the arm failed: %s: ...`" % answers.ENDLESS,
                      "`overgear: the base repeats itself without end, so no cure can be compared with it (series ...)`", "`improve-r<n>-alive<k>: ",
                      "`overgear: Forse la scheda video sbaglia i calcoli: riavvia il PC. "):
            self.assertIn("05-baseline.md)", item("PROCEDURE.md", shown))


class PitfallsTest(unittest.TestCase):
    REQUIRED = {
        "recursive grep": "2026-12-05",
        "--ple-io direct": "2026-12-05",
        "--draft": "2026-12-05",
        "pkill -f": None,
        "frozen prompts": None,
        "KFD pauses": None,
        "swap burst": "2026-12-05",
        "did not load again": "2026-12-06",
        "hipHostRegister": None,
        "tunnel address": "2026-12-05",
        "timing counters": None,
        "warm-up": None,
        "prompt cache": "2026-12-06",
        "driver model": "2026-12-06",
        "allow-list": "2026-12-06",
        "drift": "2026-12-06",
        "first arm": "2026-12-06",
        "ran 10 to 13 % slower": "2026-12-09",
        "K/V q4_0": "2026-12-06",
        "extra_argv reaches the server": "2026-12-06",
        "Strata adapter sets": "2026-12-06",
        "underscore as a hyphen": "2026-12-06",
        "Strata engine flags": "2026-12-06",
        "outside the engine's section": "2026-12-06",
        "GGML_VK_PERF_LOGGER=0": "2026-12-06",
        "slow decode by a fifth": "2026-12-06",
        "prints no window lines": "2026-12-06",
        "no reproducible mode": "2026-12-06",
        "beside the launcher's model": "2026-12-07",
        "checkouts are shallow": "2026-12-09",
        "alone does not identify": "2026-12-09",
        "escape check": "2026-12-09",
        "fake-engine ports": "2026-12-09",
        "inherited the user's session": "2026-12-09",
        "answer of an exam": "2026-12-09",
        "pin edited by hand": "2026-12-17",
        "burst of other programs": "2026-12-22",
    }

    def entries(self) -> dict:
        found = re.split(r"^## (.+)$", "\n".join(slurp(os.path.join(DOCS, part)) for part in parts("PITFALLS.md")[1:]), flags=re.M)
        return dict(zip(found[1::2], found[2::2]))

    def test_every_required_mistake_has_an_entry(self):
        titles = " | ".join(self.entries()).lower()
        for keyword in self.REQUIRED:
            self.assertIn(keyword.lower(), titles)

    def test_every_entry_has_a_symptom_a_date_and_a_guard(self):
        entries = self.entries()
        self.assertGreaterEqual(len(entries), len(self.REQUIRED))
        for title, body in entries.items():
            self.assertRegex(body, r"(?m)^- \*\*Symptom\.\*\* \S", title)
            self.assertRegex(body, r"(?m)^- \*\*Date\.\*\* (\d{4}-\d{2}(-\d{2})?)", title)
            self.assertRegex(body, r"(?m)^- \*\*Guard\.\*\* \S", title)

    def test_the_effort_of_a_template_is_the_proxys(self):
        """Plan 9d wanted a table of architectures; the words come from the template of the file since 2026-12-22, and no document names a table."""
        self.assertIn("`firemine.proxy.effort_to_template`", self.guard("effort"))
        for name in DOC_NAMES:
            self.assertNotIn("EFFORT_ARCHES", flat(doc(name)), name)

    def test_the_dated_mistakes_carry_their_date(self):
        entries = self.entries()
        for keyword, date in self.REQUIRED.items():
            if date:
                body = next(body for title, body in entries.items() if keyword.lower() in title.lower())
                self.assertIn("**Date.** " + date, body, keyword)

    def test_every_guard_names_code(self):
        for title, body in self.entries().items():
            guard = re.search(r"(?m)^- \*\*Guard\.\*\* (.*(?:\n  .*)*)", body).group(1)
            self.assertRegex(guard, r"`(overgear|firemine)\.[\w.]+`", title)

    def guard(self, keyword: str) -> str:
        title, body = next((title, body) for title, body in self.entries().items() if keyword.lower() in title.lower())
        return re.search(r"(?m)^- \*\*Guard\.\*\* (.*(?:\n  .*)*)", body).group(1)

    def test_the_first_arm_entries_name_the_warm_read_and_the_quiet_check(self):
        for name in ("`overgear.gate.warm_model_cache`", "`overgear.arms.run_arm`"):
            self.assertIn(name, self.guard("reads the model file from the disk"))
        for name in ("`overgear.gate.quiet`", "`overgear.gate.warm_model_cache`"):
            self.assertIn(name, self.guard("ran 10 to 13 % slower"))
        symptom = next(body for title, body in self.entries().items() if "reads the model file from the disk" in title)
        self.assertNotIn("The decode speed is not affected", symptom)  # it is: the evidence of 2026-12-10 is in the entry
        self.assertIn("141.6", symptom)


class ColdReadThresholdTest(unittest.TestCase):
    def test_the_documents_give_the_threshold_of_the_code(self):
        for name in ("REFERENCE.md", "PROCEDURE.md", "PITFALLS.md"):
            self.assertIn("%s tokens" % format(arms.COLD_READ_TOKENS, ","), flat(doc(name)), name)


class ModesTest(unittest.TestCase):
    def test_modes_cover_both_drivers_the_handoff_and_the_resume(self):
        text = flat(doc("MODES.md"))
        for words in ("scripts/overgear exec", "scripts/overgear brief", "run_in_background", "firemine claude", "scripts/overgear next",
                      "series resume", "skip_permissions", "DIARIO.md", "RESULT.md", "reserve"):
            self.assertIn(words, text)
        for heading in ("## Mode 2", "## Mode 1", "## The GPU hand-off", "## Resume after a crash"):
            self.assertIn(heading, text)

    def test_the_lines_the_handoff_writes_to_the_job_log_are_the_ones_of_the_code(self):
        for name in ("MODES.md", "PROCEDURE.md"):
            for line in (launcher.RESERVED, launcher.RELEASED, launcher.NOT_REACHABLE, launcher.NO_ROUTE):
                self.assertIn(line, flat(doc(name)), name)


class EngineRecordKeysTest(unittest.TestCase):
    """The paragraph of REFERENCE.md that says which keys of an `engine` record each log family gives is the parsers' own."""

    def paragraph(self) -> str:
        text = section("REFERENCE.md", "arm.json")
        return flat(text[text.index("Both families:"):].split("\n\n")[0])

    def keys(self, sentence: str) -> set:
        return set(re.findall(r"`(\w+)`", sentence))

    def test_the_keys_both_families_give_and_the_ones_only_llama_cpp_gives(self):
        here = os.path.join(REPO, "tests", "overgear", "fixtures")
        with open(os.path.join(here, "llama-vulkan-q8.server.log"), encoding="utf-8") as stream:
            llama = set(logs.parse("llama-vulkan", stream.read()))
        with open(os.path.join(here, "s-d0-a.engine.log"), encoding="utf-8") as stream:
            strata = set(logs.parse("strata", stream.read()))
        paragraph = self.paragraph()
        both, rest = paragraph.split(" llama.cpp also ", 1)
        only_llama, only_strata = rest.split(". Strata, in place of `prompt_eval_tokens`, ", 1)
        self.assertEqual(self.keys(both), llama & strata)
        self.assertEqual(self.keys(only_llama), llama - strata)
        # what is left of the Strata sentence, once the environment variable and its option are taken out, is Strata's own keys
        self.assertEqual(self.keys(only_strata) - {"STRATA_DECODE_TIMING", "env"}, strata - llama)


class ExecDriverTest(unittest.TestCase):
    def test_the_documents_give_the_refusal_of_exec_that_the_code_gives(self):
        for name in ("MODES.md", "REFERENCE.md"):
            self.assertIn(handoff.NO_DRIVER, flat(doc(name)), name)

    def test_the_documents_give_the_refusal_of_a_gpu_command_that_the_code_gives(self):
        first = handoff.OWN_DRIVER.split(". ")[0].replace("(%s)", "(<id>)")  # its first sentence
        for name in ("MODES.md", "PITFALLS.md"):
            self.assertIn(first, flat(doc(name)), name)

    def test_every_list_of_what_the_executor_may_not_run_is_whole(self):
        refused = {"pause", "resume"}  # `overgear.pause` gives the name of its command in a variable
        for path in glob.glob(os.path.join(REPO, "overgear", "*.py")):
            refused.update(re.findall(r'refuse_under_executor\("([\w-]+)', slurp(path)))
        lists = {"the brief": handoff.BRIEF, "handoff.py": handoff.__doc__, "campaign.py": campaign.__doc__, "refuse_under_executor": campaign.refuse_under_executor.__doc__, "MODES.md": doc("MODES.md")}
        for name, text in lists.items():
            with self.subTest(name):
                listed = re.search(r"`new`, `decide`.*?`ncnumerics", text, flags=re.S).group(0)
                self.assertEqual(refused - set(re.findall(r"`([\w-]+)", listed)), set())

    def test_the_documents_of_a_driver_say_that_a_campaign_can_be_stopped_by_the_user(self):
        """`Ferma` ends a job with the code of a kill: a driver that takes it for one starts the job again, on the card that the user has just asked for."""
        said = campaign.STOPPED.format(at="<when>")
        opening = said.split(" (")[0]
        modes, procedure = flat(doc("MODES.md")), flat(slurp(os.path.join(DOCS, "PROCEDURE.md")))
        self.assertIn(said, flat(section("REFERENCE.md", "overgear next")))
        crash = modes[modes.index("## Resume after a crash "):]
        for words in (said, "143", "`Ferma`", "`Continua`"):
            self.assertIn(words, crash)
        row = item("procedure/05-baseline.md", "exit code 143")
        self.assertLess(row.index("scripts/overgear next <slug>"), row.index("series resume"))  # it asks first
        loops = (modes[modes.index("## Mode 2"):modes.index("## Mode 1")], modes[modes.index("## Mode 1"):modes.index("## The drivers of a code job")])
        for text in (row, *loops, procedure[:procedure.index("## Before you start")], " ".join(slurp(SKILL).split())):
            self.assertIn(opening, text)

    def test_the_rule_of_the_driver_is_enforced_and_no_longer_left_to_the_driver(self):
        left = section("RULES.md", "What the code cannot enforce (the driver keeps these)")
        self.assertNotIn("model that drives you", left)
        enforced = doc("RULES.md").replace(left, "")
        self.assertIn("`overgear.handoff.refuse_own_driver`", enforced)
        self.assertIn("ANTHROPIC_MODEL", enforced)

    def test_the_exec_command_shown_names_its_driver(self):
        self.assertIn("scripts/overgear exec <slug> --model <q8-id>", flat(doc("MODES.md")))
        self.assertIn("scripts/overgear exec <slug> [--model ID]", flat(doc("REFERENCE.md")))


# The heading of REFERENCE.md that explains the keys of each file of the dossier.
FILE_HEADINGS = {"stato.json": "stato.json", "intake.json": "intake.json", "SERIES.json": "SERIES.json",
                 "RULES.json": "RULES.json and RULES.lock", "RULES.lock": "RULES.json and RULES.lock",
                 "progress.json": "progress.json", "arm.json": "arm.json", "RESULT.json": "RESULT.json", "DISTURBED.json": "DISTURBED.json",
                 "EXPLORE.json": "Files of an exploration",
                 "job": "A job file", "arm-spec": "Arm files", "probe.json": "probe.json",
                 "PROFILE.json": "PROFILE.json", "SCREEN.json": "SCREEN.json", "CANDIDATES.json": "CANDIDATES.json",
                 "NUMERICS.json": "NUMERICS.json", "numerics-plan": "numerics PLAN.json", "DUEL.json": "DUEL.json",
                 "duel-plan": "duel PLAN.json", "PLACEMENT.json": "PLACEMENT.json", "ENGINE.json": "ENGINE.json", "MEMORY.json": "MEMORY.json",
                 "REFERENCE-FROM.json": "REFERENCE-FROM.json",
                 "JOB.json": "JOB.json", "attempt-result": "An attempt's result.json", "check": "A check", "BATCH.json": "BATCH.json",
                 "SCOUT.json": "SCOUT.json", "scout-table": "A scout table", "families-table": "A families table", "FINDINGS.json": "FINDINGS.json",
                 "findings-table": "A findings table", "IMPROVE.json": "IMPROVE.json"}


def reference_section(file_name: str) -> str:
    """The text of REFERENCE.md under the heading that explains `file_name`."""
    return section("REFERENCE.md", FILE_HEADINGS[file_name])


class KeysDocumentedBase:
    """Mixin: REFERENCE.md explains a key of a file of the dossier when the section of that file names the key in code font. A key
    that is explained only under another file's heading does not count."""

    def assertDocumented(self, where: str, keys) -> None:
        told = reference_section(where.split()[0])
        missing = sorted(key for key in set(keys) if "`%s`" % key not in told)
        self.assertEqual(missing, [], "REFERENCE.md does not explain these keys of %s under its heading" % where)


class ReferenceKeysTest(KeysDocumentedBase, PhasesBase):
    """Every key of the files a campaign writes is explained in REFERENCE.md. The files are the real ones: an intake and a series of
    two arms on the fake engine."""

    def test_the_keys_of_the_files_of_the_dossier(self):
        phases.intake(self.c, self.cfg, root=self.root, note=self.notes.append)
        intake = self.read_intake()
        self.assertDocumented("intake.json", intake)
        self.assertDocumented("intake.json model", intake["model"])
        self.assertDocumented("intake.json sizes", intake["sizes"])
        self.assertDocumented("intake.json an engine", next(iter(intake["engines"].values())))
        self.assertDocumented("intake.json invariants.quant", intake["invariants"]["quant"])
        self.assertDocumented("intake.json card", intake["card"] or {})
        self.assertDocumented("stato.json", self.c.state)
        self.assertDocumented("stato.json invariants", self.c.state["invariants"])
        self.assertDocumented("stato.json invariants files", self.c.state["invariants"]["files"][0])  # the intake recorded them
        self.assertDocumented("stato.json phases", self.c.state["phases"]["intake"])
        arm_list, compare = self.abba()
        sid = self.create("s1", "abba", arm_list, compare)
        real, named = arms.run_arm, []

        def spy(spec, *args, on_start=None, **kwargs):  # the entry that progress.json holds while an arm runs: gone when the series ends
            def started(pgid, ticks):
                on_start(pgid, ticks)
                named.append(read_json(os.path.join(self.series_dir(sid), "progress.json"))["running"])

            return real(spec, *args, on_start=started, **kwargs)

        with mock.patch.object(arms, "run_arm", spy):
            self.run_series(sid)
        self.assertDocumented("stato.json a hold of hours", Campaign.open(os.path.dirname(self.c.dir), self.c.state["slug"]).state["hours"][0])  # the series held the GPU
        directory = self.series_dir(sid)
        series_doc = read_json(os.path.join(directory, "SERIES.json"))
        self.assertDocumented("SERIES.json", series_doc)
        self.assertDocumented("SERIES.json compare", series_doc["compare"][0])
        self.assertDocumented("arm-spec", series_doc["arms"][0])  # the fields of an arm are explained under "Arm files"
        self.assertDocumented("RULES.json", read_json(os.path.join(directory, "RULES.json")))
        self.assertDocumented("RULES.json guard", rules.DEFAULTS["guard"])
        self.assertDocumented("RULES.json verdict", rules.DEFAULTS["verdict"])
        self.assertDocumented("RULES.json kl", rules.DEFAULTS["kl"])
        self.assertDocumented("RULES.json answers", rules.DEFAULTS["answers"])
        self.assertDocumented("RULES.lock", read_json(os.path.join(directory, "RULES.lock")))
        progress = read_json(os.path.join(directory, "progress.json"))
        self.assertDocumented("progress.json", progress)
        self.assertDocumented("progress.json timing", next(iter(progress["timing"].values())))
        self.assertDocumented("progress.json running", named[0])
        arm = read_json(os.path.join(directory, "arms", "A1", "arm.json"))
        self.assertDocumented("arm.json", arm)
        self.assertDocumented("arm.json request", arm["requests"][0])
        counted = logs.parse("strata", "")["kfd_pauses"]  # this series is llama.cpp's, whose arms have none: the keys are Strata's
        self.assertIsNone(arm["kfd_pauses"])
        self.assertDocumented("arm.json kfd_pauses", counted)
        self.assertDocumented("arm.json quiet_before", arm["quiet_before"])
        self.assertDocumented("arm.json gpu", arm["gpu"])
        self.assertDocumented("arm.json cpu_others", arms._cpu_figures([(0.0, 1.0, 1.0, 1, "x", 1.0, 0.0)], 0.0, []))
        self.assertDocumented("arm.json machine_state", gate.machine_state(self.root))
        self.assertDocumented("arm.json summary", next(iter(arm["summary"].values())))
        self.assertDocumented("arm.json request engine", arm["requests"][0]["engine"])
        result = read_json(os.path.join(directory, "RESULT.json"))
        self.assertDocumented("RESULT.json", result)
        arm_result = next(iter(result["arms"].values()))
        self.assertDocumented("RESULT.json arm", arm_result)
        self.assertDocumented("RESULT.json machine", arm_result["machine"])
        self.assertDocumented("RESULT.json machine kfd_pauses", counted)
        cold = {"workload": "w4", "read": {"tokens": arms.COLD_READ_TOKENS, "seconds": 10.0, "tok_s": 102.4, "source": "client"},
                "engine": {"requests": 1, "prompt_eval_tokens": arms.COLD_READ_TOKENS, "prompt_eval_tok_s": 100.0}}
        self.assertDocumented("RESULT.json prompt_reading", next(iter(seriesresult.prompt_reading({"requests": [cold]}).values())))
        verdict = next(iter(result["compare"][0].values()))
        self.assertDocumented("RESULT.json verdict", verdict)
        self.assertDocumented("RESULT.json described arm", next(iter(verdict["old"].values())))
        self.assertDocumented("RESULT.json answers", verdict["answers"])
        self.assertDocumented("RESULT.json answers pair", answers.compare({"name": "A1", "requests": []}, {"name": "B1", "requests": []}, ["u2"], rules.DEFAULTS["answers"]))

    def test_the_keys_of_the_first_run_of_a_disturbed_arm(self):
        """What a series and an exploration write of an arm that was run again (`series.run_again`), under each file that has it."""
        directory = os.path.join(self.c.dir, "series", "s1")
        arm_dir = os.path.join(directory, "arms", "B1")
        os.makedirs(arm_dir)
        fsio.write_json(os.path.join(arm_dir, "arm.json"), {"name": "B1", "failed": None, "quiet_before": {"ok": False, "why": ["CPU 3.00 cores (limit 0.5)"]}})
        asked = explore._asked(self.arm("x"), "s1/A1")  # of an exploration alone
        self.assertTrue(series.run_again(arm_dir, read_json(os.path.join(arm_dir, "arm.json")), None, rules.DEFAULTS, self.notes.append, asked=asked))
        self.assertDocumented("DISTURBED.json", [*read_json(os.path.join(arm_dir, arms.DISTURBED_DIR, arms.DISTURBED_FILE)), *asked])
        kept = series.kept_run(arm_dir, directory)
        for where in ("progress.json", "RESULT.json", "EXPLORE.json"):
            self.assertDocumented(where, ["repeated"])
            for key in kept:
                self.assertRegex(flat(reference_section(where)), "`repeated`.*[`\"]%s[`\"]" % key)
        self.assertIn("`%s`" % kept["kept"], reference_section("progress.json"))

    def test_every_status_word_is_named(self):
        reference = flat(doc("REFERENCE.md"))
        for word in ("pending", "running", "done", "skipped", "failed"):
            self.assertIn("`%s`" % word, reference)


class ProbeFileKeysTest(KeysDocumentedBase, ArmsBase):
    """probe.json and the `probe` of arm.json, made by a real arm with workload x3 on the timing engine."""

    def test_the_keys_of_probe_json_and_of_the_probe_in_arm_json(self):
        result = self.run_arm(self.spec(workloads=["x3"]), self.rules(), self.timing_config())
        self.assertIsNone(result["failed"], result["failed"])
        probes = read_json(os.path.join(self.out, "a1", "probe.json"))
        self.assertDocumented("probe.json", probes[0])
        self.assertDocumented("probe.json draft", probes[0]["draft"])
        self.assertDocumented("arm.json probe", result["probe"])

    def test_the_example_of_the_exact_command_is_what_the_code_prints(self):
        old = [probe("code-cold", ["#", "x"], [-0.8445, -0.2])]
        new = [probe("code-cold", ["```", "x"], [-0.8543, -0.2])]
        old[0]["tokens"][0][2] = [["#", -0.8445], ["```", -0.8747]]  # the lab's own numbers (numerics research, compare_exact.py)
        new[0]["tokens"][0][2] = [["```", -0.8543], ["#", -0.8890]]
        lines = exact.describe(exact.compare(old, new))
        for line in lines:
            self.assertIn(line, section("REFERENCE.md", "overgear exact"))


class ProfileFileKeysTest(KeysDocumentedBase, FinishedSeriesBase):
    """PROFILE.json of a Vulkan profile and of a Strata profile, made by `profile.report` from logs of the real format."""

    def test_the_keys_of_profile_json_for_a_llama_cpp_arm(self):
        self.plan()
        self.finish({"base-perf": repeated(), "base-conc": CONC_BLOCK * 4})
        doc = profile.report(self.c)
        self.assertDocumented("PROFILE.json", doc)
        self.assertDocumented("PROFILE.json llama", doc["llama"])
        self.assertDocumented("PROFILE.json llama decode", doc["llama"]["decode"])
        self.assertDocumented("PROFILE.json llama top", doc["llama"]["decode"]["top"][0])

    def test_the_keys_of_profile_json_for_a_strata_arm(self):
        self.strata_series()
        text = read_fixture("strata-stages.engine.log").splitlines()
        self.finish({}, strata={"base-timing": [(True, "", text[0] + "\n")], "base-stages": [(True, "", "\n".join(text) + "\n")]})
        doc = profile.report(self.c)
        self.assertDocumented("PROFILE.json", doc)
        self.assertDocumented("PROFILE.json strata", doc["strata"])
        self.assertDocumented("PROFILE.json strata shares", doc["strata"]["shares"])
        self.assertDocumented("PROFILE.json strata layer_window", doc["strata"]["layer_window"])
        self.assertDocumented("PROFILE.json strata stages", doc["strata"]["stages"][0])

    def test_the_speed_note_and_the_words_of_the_phase_are_the_codes(self):
        text = flat(doc("REFERENCE.md"))
        self.assertIn(profile.SPEED_NOTE, text)
        for note in profile.SPEED_NOTES.values():
            self.assertIn(note, text)
        self.assertIn(profile.NO_ANATOMY.replace("%s", "<engine>"), flat(doc("PROCEDURE.md")))
        self.assertIn(profile.NO_ANATOMY.replace("%s", "<engine>"), text)


class NemochonkProfileKeysTest(KeysDocumentedBase, NemochonkSeriesBase):
    """PROFILE.json of a strata-nemochonk profile with the kernel recorder's file, made by `profile.report`."""

    def test_the_keys_of_profile_json_for_a_strata_nemochonk_arm(self):
        self.finish_nemochonk()
        with mock.patch.object(nemoprofile, "SLOT_S", 0.002):
            doc = profile.report(self.c)
        section = doc["nemochonk"]
        self.assertDocumented("PROFILE.json", doc)
        self.assertDocumented("PROFILE.json nemochonk", section)
        self.assertDocumented("PROFILE.json nemochonk", section["step"])
        self.assertDocumented("PROFILE.json nemochonk", section["step"]["parts"])
        self.assertDocumented("PROFILE.json nemochonk", section["step"]["left_out"])
        self.assertDocumented("PROFILE.json nemochonk", section["start"])
        self.assertDocumented("PROFILE.json nemochonk", section["read"])
        self.assertDocumented("PROFILE.json nemochonk", section["prompts"]["u2"])
        self.assertDocumented("PROFILE.json nemochonk", section["vram"])
        self.assertDocumented("PROFILE.json nemochonk", section["kernels"][0])
        self.assertDocumented("PROFILE.json nemochonk", section["gaps"]["under_10us"])
        self.assertDocumented("PROFILE.json nemochonk", section["card"])
        self.assertDocumented("PROFILE.json nemochonk", section["blocks"])
        self.assertDocumented("PROFILE.json nemochonk", section["isa"])

    def test_the_keys_of_the_reading_of_a_prompt(self):
        self.finish_nemochonk(reading=True)
        section = profile.report(self.c)["nemochonk"]
        self.assertDocumented("PROFILE.json nemochonk", section)
        self.assertDocumented("PROFILE.json nemochonk", section["read"])
        self.assertDocumented("PROFILE.json nemochonk", section["read"]["workloads"]["u2"])
        self.assertDocumented("PROFILE.json nemochonk", section["read_card"])
        self.assertDocumented("PROFILE.json nemochonk", section["read_card"]["kernels"][0])
        self.assertDocumented("PROFILE.json nemochonk", section["read_card"]["rest"])
        self.assertDocumented("PROFILE.json nemochonk", section["read_card"]["gaps"]["over_1ms"])
        for name in nemoprofile.READ_GAP_CLASSES:
            self.assertIn("`%s`" % name, reference_section("PROFILE.json"))
        for name, _ in nemoprofile.READ_ANCHORS:
            self.assertIn(name, flat(doc("REFERENCE.md")))

    def test_the_words_of_the_companions_and_the_recorders_files_are_in_the_documents(self):
        reference, procedure = flat(doc("REFERENCE.md")), flat(doc("PROCEDURE.md"))
        for text in (reference, procedure):
            for words in ("<arm>-timing", "<arm>-kprof", "--step-times 64", "profile/kprof/"):
                self.assertIn(words, text)
        for words in ("overgear/native/kprof.cpp", "LD_PRELOAD", "KPROF_OUT"):
            self.assertIn(words, reference)
        for name in nemoprofile.STEP_ANCHORS:
            self.assertIn(name, reference)


class ImproveDocumentedTest(KeysDocumentedBase, test_improve.LoopBase):
    """IMPROVE.json, the numbers of the loop and its commands are in the reference and the procedure. The document is the one that the loop writes in its own tests: a run with every kind of cure, a bundle that
    does not stand, a single best that does, and a code job."""

    def setUp(self):
        super().setUp()
        self.document = self.loop(test_improve.every_kind())

    def test_the_keys_of_improve_json(self):
        rounds = self.document["rounds"]
        plan = [entry for round_ in rounds for entry in round_["plan"]]
        self.assertDocumented("IMPROVE.json", self.document)
        self.assertDocumented("IMPROVE.json", self.document["base"])
        self.assertDocumented("IMPROVE.json", self.document["runs"][0])
        self.assertDocumented("IMPROVE.json", rounds[0])
        self.assertDocumented("IMPROVE.json", rounds[0]["profile"])
        self.assertDocumented("IMPROVE.json", plan[0])
        self.assertDocumented("IMPROVE.json", next(entry for entry in plan if entry["change"])["change"])
        tries = next(entry for entry in plan if entry["tries"])["tries"][0]
        self.assertDocumented("IMPROVE.json", tries)
        self.assertDocumented("IMPROVE.json", next(iter(tries["cells"].values())))
        self.assertDocumented("IMPROVE.json", rounds[0]["series"][0])
        self.assertDocumented("IMPROVE.json", next(each["proof"] for each in rounds[0]["series"] if each["proof"]))  # the series that was faster and was proved
        self.assertDocumented("IMPROVE.json", rounds[0]["winner"])
        world = test_improve.World([test_improve.finding("a", test_improve.cure_arm("--a", "1"))], {"--a": 1.06})
        os.unlink(os.path.join(self.dir, improve.IMPROVE_JSON))  # another loop, whose base is judged on one workload more
        self.loop(world, workloads=["u2"])
        self.give("u2", "u5")
        self.assertDocumented("IMPROVE.json", next(check for round_ in self.loop(world)["rounds"] for check in round_["base_checks"]))

    def test_the_numbers_and_the_order_of_the_loop_are_the_documents(self):
        for name in ("REFERENCE.md", "PROCEDURE.md"):
            text = flat(doc(name))
            self.assertIn("at most %s explorations" % {6: "six"}[improve.MAX_EXPLORATIONS], text, name)
            self.assertIn("%s rounds in a row" % {2: "two"}[improve.QUIET_ROUNDS], text, name)
            self.assertIn("%d minutes" % improve.DEFAULT_BUDGET_MINUTES, text, name)
            self.assertIn(", ".join("`%s`" % kind for kind in improve.KINDS), text, name)

    def test_the_procedure_the_readme_and_the_skill_name_the_command(self):
        for text in (doc("PROCEDURE.md"), doc("README.md"), slurp(SKILL)):
            self.assertIn("scripts/overgear improve <slug>", text)
        self.assertIn("scripts/overgear improve <slug>", section("REFERENCE.md", "overgear improve"))


class FindingsDocumentedTest(KeysDocumentedBase, FindingsCampaignBase):
    """FINDINGS.json, the table of findings and the words of the command are in the reference and the procedure."""

    def cure_keys(self, document: dict) -> list:
        return [cure for found in document["findings"] for cure in found["cures"]]

    def test_the_keys_of_findings_json(self):
        self.write(os.path.join("profile", "PROFILE.json"), el_profile())
        self.write(os.path.join("engines", "flags", "strata-nemochonk", "FLAGS.json"), UnusedSwitchTest.FLAGS)
        document = findings.make(self.c, MACHINE)
        self.assertDocumented("FINDINGS.json", document)
        self.assertDocumented("FINDINGS.json", document["machine"])
        self.assertDocumented("FINDINGS.json", document["parts"][0])
        self.assertDocumented("FINDINGS.json", document["findings"][0])
        for cure in self.cure_keys(document):  # the arm, the port and the patch cures of the profile with the recorder
            self.assertDocumented("FINDINGS.json", cure)
        self.write(os.path.join("profile", "PROFILE.json"), times_profile())
        for cure in self.cure_keys(findings.make(self.c, MACHINE)):  # the make, the simulate and the words cures
            self.assertDocumented("FINDINGS.json", cure)

    def test_every_finding_every_cure_kind_every_rule_and_every_key_of_the_table_is_in_the_reference(self):
        told = reference_section("findings-table")
        for table in (findings.load_table("strata-nemochonk"), findings.load_table("llama-vulkan")):
            for entry in table["findings"]:
                self.assertIn("`%s`" % entry["id"], told)
                self.assertIn("`%s`" % entry["rule"], told)
                for cure in entry["cures"]:
                    self.assertIn("`%s`" % cure["kind"], told)
                    for key in cure:
                        self.assertIn("`%s`" % key, told, "%s of a cure of %s" % (key, entry["id"]))
                    for key in ("knob", "family", "when"):
                        if key in cure:
                            self.assertIn("`%s`" % cure[key], told, "the %s of a cure of %s" % (key, entry["id"]))
                for key in entry:
                    self.assertIn("`%s`" % key, told, "%s of %s" % (key, entry["id"]))
            for key in list(table) + list(table["thresholds"]) + [key for name in ("groups", "kernel_groups", "op_groups") for each in table.get(name, []) for key in each]:
                self.assertIn("`%s`" % key, told)

    def test_the_numbers_of_the_reference_are_the_tables(self):
        told = flat(reference_section("findings-table"))
        by_id = {entry["id"]: entry for entry in findings.load_table("strata-nemochonk")["findings"]}
        words = ["within %d %% of its floor" % round(findings.load_table("strata-nemochonk")["thresholds"]["bound_share"] * 100),
                 "under %d %% of the card's memory bandwidth" % round(by_id["card-kernels"]["min"] * 100),
                 "%d %% of a decode step" % round(by_id["cpu-isa"]["min"] * 100), "%d %% of a prompt chunk" % round(by_id["cpu-isa"]["min_read"] * 100),
                 "%d %% of a step" % round(by_id["cpu-experts"]["min"] * 100), "%d %% of its bytes" % round(by_id["draft-head"]["min"] * 100),
                 "%d %% of the vocabulary" % round(by_id["draft-head"]["max_listed"] * 100), "%d %% of the context" % round((1 - by_id["idle-vram"]["min"]) * 100),
                 "%g GiB" % by_id["idle-vram"]["min_gib"], "%d %% of a step" % round(by_id["card-launches"]["min"] * 100), "under %g tokens a step" % by_id["few-accepted"]["min"]]
        llama = {entry["id"]: entry for entry in findings.load_table("llama-vulkan")["findings"]}
        words += ["`min` (%d %%) of the drafts are taken" % round(llama["few-accepted"]["min"] * 100), "at least `min` (%d %%) of them are" % round(llama["short-drafts"]["min"] * 100),
                  "`min` (%d %%) of a step is not on the card" % round(llama["off-the-card"]["min"] * 100), "`min` (%g GiB) or more of the card" % llama["empty-vram"]["min"], "under `min` (%d %%) of what the RAM gives" % round(llama["cpu-kernel"]["min"] * 100),
                  "under %d %% of the card's memory bandwidth" % round(llama["matrix-products"]["min"] * 100)]
        for expected in words:
            self.assertIn(expected, told)

    def test_the_procedure_names_the_command(self):
        self.assertIn("scripts/overgear findings <slug>", flat(doc("PROCEDURE.md")))


class KvTypeRouteDocumentedTest(unittest.TestCase):
    """The K/V type of a Strata arm has one route, `config_patch`, and the refusal of the option `kv` is in the reference as the code words it."""

    def test_the_refusal_of_the_kv_option_is_the_codes(self):
        try:
            arms.check_spec(arms.ArmSpec("x", "m", "strata-q4", {"kv": "fp16"}, [], {}, ["u2"]))
        except arms.ArmError as error:
            text = str(error).split(": ", 1)[1].replace("strata_q4", "<section>")
        else:
            self.fail("the option kv of a strata-q4 arm is not refused")
        self.assertEqual(text, "option kv is refused: the K/V type is config_patch <section>.kv_type, which the matrix sizes")
        reference = flat(doc("REFERENCE.md"))
        self.assertIn(text, reference)
        self.assertIn("`config_patch` `<section>.kv_type`", reference)
        self.assertIn("K/V type of a target", flat(doc("KNOBS.md")))


class ScreenFileKeysTest(KeysDocumentedBase, FinishedScreenBase):
    """CANDIDATES.json and SCREEN.json, made by `screen.plan` and `screen.report` on a catalog that gives an arm, a candidate that is left out and a knob
    that does not apply."""

    def setUp(self):
        super().setUp()
        self.catalog = [UB, THREADS, NEEDS_MTP, BAD_OPTION]
        self.plan()
        self.finish(verdicts={"ub256": {"u2": "faster"}}, shifts={"t8": 5})
        self.found = screen.report(self.c)

    def test_the_keys_of_candidates_json(self):
        candidates = self.candidates()
        self.assertDocumented("CANDIDATES.json", candidates)
        self.assertDocumented("CANDIDATES.json arms", candidates["arms"][0])
        self.assertDocumented("CANDIDATES.json left_out", candidates["left_out"][0])
        self.assertDocumented("CANDIDATES.json not_applicable", candidates["not_applicable"][0])
        self.assertDocumented("arm-spec", candidates["base"])  # the fields of an arm are explained under "Arm files"

    def test_the_keys_of_screen_json(self):
        self.assertDocumented("SCREEN.json", self.found)
        self.assertDocumented("SCREEN.json arm", self.found["arms"][0])
        self.assertDocumented("SCREEN.json medians", self.found["arms"][0]["medians"]["u2"])
        self.assertDocumented("SCREEN.json flags", self.found["flags"])
        self.assertDocumented("arm-spec", self.found["base"])
        self.assertTrue(self.found["left_out"] and self.found["not_applicable"])  # the two lists have an entry to document
        self.assertDocumented("CANDIDATES.json left_out", self.found["left_out"][0])
        self.assertDocumented("CANDIDATES.json not_applicable", self.found["not_applicable"][0])

    def test_the_words_of_the_report_are_the_codes(self):
        for name in ("REFERENCE.md", "PROCEDURE.md"):
            self.assertIn(screen.contradiction("bitwise", "differs", 7).replace("7", "N"), flat(doc(name)), name)
        reference = flat(doc("REFERENCE.md"))
        told = section("REFERENCE.md", "SCREEN.json")
        for word in (screen.IDENTICAL, screen.DIFFERS, screen.NOT_DECIDABLE, screen.NOT_PROBED, stats.FASTER, stats.SLOWER):
            self.assertIn("`%s`" % word, told)
        self.assertIn("`screen/CANDIDATES.json`", reference)
        for phase_default in screen.DEFAULT_WORKLOADS:
            self.assertIn(phase_default, flat(doc("PROCEDURE.md")))


class JobFileKeysTest(KeysDocumentedBase, JobsBase):
    def test_the_keys_of_a_job_file(self):
        job = self.submit("selftest-sleep", "0.1")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(jobs.wait(Campaign.open(os.path.dirname(self.c.dir), "t1"), job, 1), 0)
        self.assertDocumented("job file", self.job(job))


class ExitCodeDocumentedTest(unittest.TestCase):
    def test_the_exit_codes_of_wait_and_series_are_in_the_reference(self):
        text = flat(doc("REFERENCE.md"))
        for code in (jobs.TIMEOUT_CODE, jobs.LOST_CODE, jobs.TERM_CODE, jobs.INTERRUPT_CODE, 3):
            self.assertRegex(text, r"(?<![\d.])%d(?![\d.])" % code)


if __name__ == "__main__":
    unittest.main()


class NumericsFileKeysTest(KeysDocumentedBase, NumericsRunBase):
    """PLAN.json and NUMERICS.json of a run on the fake ref_tool (two arms, one that passes and one that does not), and the words of the phase that the
    code and the documents must say alike."""

    def setUp(self):
        super().setUp()
        self.found = self.run_job()

    def test_the_keys_of_the_plan(self):
        plan = read_json(self.directory("PLAN.json"))
        self.assertDocumented("numerics-plan", plan)
        self.assertDocumented("numerics-plan base", plan["base"])
        self.assertDocumented("numerics-plan arm", plan["arms"][0])
        self.assertDocumented("numerics-plan prompt", plan["prompts"][0])

    def test_the_keys_of_numerics_json(self):
        doc = read_json(self.directory("NUMERICS.json"))
        self.assertDocumented("NUMERICS.json", doc)
        self.assertDocumented("NUMERICS.json floor", doc["floor"])
        self.assertDocumented("NUMERICS.json base", doc["base"])
        self.assertDocumented("NUMERICS.json summary", doc["floor"]["batch"])
        self.assertDocumented("NUMERICS.json first", doc["base"]["first"])
        gate = doc["arms"]["kvf16"]
        self.assertDocumented("NUMERICS.json gate", gate)
        self.assertDocumented("NUMERICS.json flips", gate["flips"])
        self.assertDocumented("NUMERICS.json paired", gate["paired"])

    def test_the_keys_of_the_placement_file_and_the_placement_words_are_the_codes(self):
        placement = read_json(self.directory("PLACEMENT.json"))
        self.assertDocumented("NUMERICS.json", placement)
        self.assertDocumented("PLACEMENT.json", placement)  # its own heading names its three keys too
        self.assertEqual(placement["cpu_steps"], read_json(self.directory("NUMERICS.json"))["cpu_steps"])
        for word in (numerics.OUTSIDE, numerics.INSIDE):
            self.assertIn(word, flat(doc("REFERENCE.md")))
            self.assertIn(word, flat(doc("PROCEDURE.md")))
        self.assertIn("stopped by the memory guard: <reason>", flat(doc("REFERENCE.md")))
        self.assertIn("stopped by the memory guard", flat(doc("PROCEDURE.md")))

    def test_the_keys_of_the_engine_file(self):
        self.assertDocumented("ENGINE.json", read_json(self.directory("ENGINE.json")))

    def test_the_file_and_the_words_of_a_reference_that_was_taken_are_the_codes(self):
        text = flat(doc("REFERENCE.md"))
        self.assertDocumented(numerics.FROM_FILE, ["reference", "long"])
        self.assertIn("`numerics/%s`" % numerics.FROM_FILE, text)
        self.assertIn("`%s`" % numerics.FROM_FILE, section("REFERENCE.md", "Files of a duel"))
        for words in (numerics._taken_line("", "<directory>"), duel.TAKEN_LINE % "<name>"):
            self.assertIn("`%s`" % words, text)

    def test_the_rows_that_promise_a_log_say_that_a_file_that_was_taken_has_none(self):
        rows = [each for each in items("REFERENCE.md") if "with its `.log`" in each and each.removeprefix("| ").startswith("`")]
        self.assertEqual(len(rows), 3)  # the files of a numerics, the reference of a duel and its candidates
        for row in rows:
            self.assertIn("no `.log` here", row)

    def test_the_files_of_the_run_are_listed_in_the_reference(self):
        text = flat(doc("REFERENCE.md"))
        for name in sorted(os.listdir(self.directory())):
            if name.endswith((".log", ".part")):
                continue
            stem = "arm-<name>.tsv" if name.startswith("arm-") else name
            self.assertIn("`%s`" % stem, text, name)

    def test_the_cpu_only_environment_and_the_exit_codes_and_the_refusals_are_the_codes(self):
        reference = flat(doc("REFERENCE.md"))
        for name, value in numerics.CPU_ONLY_ENV.items():
            self.assertIn(name, reference)
        self.assertEqual(numerics.NOT_PASSED_CODE, 5)
        self.assertIn("Exit code 0 when every arm passes the gate, 5 when the run finished and an arm does not", reference)
        self.assertIn("numerics for <engine> is not built: the engine has no STRATA_FOLLOW", reference)
        self.assertIn("numerics for <engine> is not built: the engine has no STRATA_FOLLOW", flat(doc("PROCEDURE.md")))
        self.assertIn("<file>: <n> ids from /tokenize, the server reads <m> tokens for the same chat request: the ids would not be what the model sees",
                      reference)
        self.assertIn("`ref_tool` adds no BOS: the ids must be what the server feeds, which `overgear.numerics.make_ids` checks.", reference)
        self.assertIn("rebuild it: scripts/build-ref-tool.sh <family> <flavour>", reference)
        self.assertIn("The draft's K/V flags (`-ctkd`, `-ctvd` and their other spellings, `overgear.arms.DRAFT_KV_FLAGS`) are not compared and not measured", reference)
        self.assertIn("every other draft flag (`--spec-*`, `-md`, `-ngld`) is still refused", reference)

    def test_the_words_of_a_variants_numerics_and_of_a_named_plan_are_in_the_documents(self):
        reference, rules_doc = flat(doc("REFERENCE.md")), flat(doc("RULES.md"))
        refusal = "arm '<name>' runs variant <id>, which changes <header>: its numerics needs a ref_tool built from its tree, and it does not compile: <line>"
        self.assertIn(refusal, reference)
        for text in (reference, rules_doc):
            self.assertIn("LD_LIBRARY_PATH", text)
        for header in ("`include/llama.h`", "`ggml/include/*.h`"):  # the headers `ref_tool` is compiled against, which the check compares
            self.assertIn(header, reference)

            self.assertIn(header, " ".join(rules_doc.split()))
        self.assertIn("read as `null`", reference)  # a plan made before `variant` existed
        self.assertIn("`--name numerics-<word>`", reference)
        self.assertIn("is not a name of a numerics directory", reference)
        self.assertIn("`numerics-<code id>`", reference)
        for name in ("variant_tool", "write_plan"):
            self.assertIn("`overgear.numerics.%s`" % name, rules_doc)
        for words in ("scripts/build-ref-tool.sh --tree <tree> --libs <folder> --out <file>", "`overgear.numerics.variant_tool`", "`ref_tool.json`"):  # the tool of a variant that changes a header
            self.assertIn(words, flat(section("REFERENCE.md", "ref_tool")))
        self.assertNotIn("a variant's numerics is not built yet", reference)

    def test_the_prompts_and_the_continuation_in_the_documents_are_the_codes(self):
        self.assertIn("24 prompts of the frozen set with a reference's own continuation (%d tokens each)" % rules.DEFAULTS["kl"]["continuation_tokens"], flat(slurp(os.path.join(DOCS, "procedure/09-numerics.md"))))


class StrataNumericsFileKeysTest(KeysDocumentedBase, StrataNumericsBase):
    """PLAN.json and NUMERICS.json of a run of strata-q4 on the fake engine (an arm that is exact, one that is not), the files of the run and the words that the code and
    the documents must say alike."""

    def setUp(self):
        super().setUp()
        self.plan4()
        self.found = self.run4()

    def test_the_keys_of_the_plan_of_a_strata_q4_run(self):
        plan = read_json(self.dir4("PLAN.json"))
        self.assertDocumented("numerics-plan", plan)
        self.assertDocumented("numerics-plan base", plan["base"])
        self.assertDocumented("numerics-plan arm", plan["arms"][0])
        self.assertDocumented("numerics-plan prompt", plan["prompts"][0])

    def test_the_keys_of_numerics_json_of_a_strata_q4_run(self):
        doc = read_json(self.dir4("NUMERICS.json"))
        self.assertEqual(sorted(doc), ["arms", "base_name", "floor", "limits_changed", "slots"])
        self.assertDocumented("NUMERICS.json", doc)
        self.assertDocumented("NUMERICS.json summary", doc["floor"])
        self.assertDocumented("NUMERICS.json first", doc["floor"]["first"])
        for gate in doc["arms"].values():
            self.assertDocumented("NUMERICS.json gate", gate)
            self.assertDocumented("NUMERICS.json flips", gate["flips"])
            self.assertDocumented("NUMERICS.json paired", gate["paired"])
        self.assertIn("A strata-q4 plan's file has only `base_name`, `floor`, `slots`, `limits_changed` and `arms`", flat(reference_section("NUMERICS.json")))

    def test_the_files_of_a_strata_q4_run_are_listed_in_the_reference(self):
        text = flat(doc("REFERENCE.md"))
        stems = {"tokens": "tokens/<key>.txt", "arms": "arms/<run>/"}
        for name in sorted(os.listdir(self.dir4())):
            if name.endswith((".part",)) or name in ("PLAN.json", "RULES.json", "RULES.lock", "NUMERICS.json", "NUMERICS.md"):
                continue
            stem = stems.get(name) or ("arm-<name>" + name[name.index("."):] if name.startswith("arm-") else name)
            self.assertIn("`%s`" % stem, text, name)

    def test_the_variables_the_flags_and_the_refusals_are_the_codes(self):
        reference, rules_doc = flat(doc("REFERENCE.md")), flat(doc("RULES.md"))
        for name, value in numerics.REPRODUCIBLE_ENV.items():
            self.assertIn("`%s=%s`" % (name, value), rules_doc)
        for flag, value in zip(numerics.REPRODUCIBLE_ARGS[::2], numerics.REPRODUCIBLE_ARGS[1::2]):
            self.assertIn("`%s %s`" % (flag, value), rules_doc)
        for name in numerics.OWN_ENV:
            self.assertIn("`%s`" % name, reference)
        self.assertIn(numerics.NO_FOLLOW % "<engine>", reference)
        self.assertIn(numerics.NO_FOLLOW % "<engine>", flat(doc("PROCEDURE.md")))
        self.assertIn("is set by the numerics themselves: it is how the engine is made to follow the reference", reference)
        self.assertIn("`overgear.arms.run_arm` with a `session`", reference)
        for name in ("strata_run_spec", "strata_rows", "check_own_env"):
            self.assertIn("`overgear.numerics.%s`" % name, " ".join(rules_doc.split()))

    def test_the_zero_floor_ruling_is_in_the_documents(self):
        """A floor of exactly 0 is judged by the two absolute limits of the rules, and the documents say so in the code's words (the numbers are tied to the rules by
        `test_the_numbers_of_the_gate_are_the_ones_of_the_code`)."""
        rules_doc, procedure, reference = (flat(doc(name)) for name in ("RULES.md", "PROCEDURE.md", "REFERENCE.md"))
        self.assertIn("A base that reproduced itself exactly has no noise to compare with, so absolute limits judge.", rules_doc)
        self.assertIn("the mean KL20 is 0.02, above the limit of 0.01 that a baseline that reproduced itself exactly has (kl.zero_floor_kl_max)", rules_doc)
        self.assertIn("RULES.json was frozen by an older overgear (it has no kl.zero_floor_kl_max and kl.zero_floor_top1_min_pct)", rules_doc)
        self.assertIn("a mean KL20 of at most %g and a top-1 agreement of at least %g %% (`kl.zero_floor_kl_max`, `kl.zero_floor_top1_min_pct`)"
                      % (rules.DEFAULTS["kl"]["zero_floor_kl_max"], rules.DEFAULTS["kl"]["zero_floor_top1_min_pct"]), procedure)
        self.assertIn("with a floor of exactly 0 the gate judges by the absolute limits of the rules", reference)
        self.assertIn("`zero_floor_kl_max` (0.01) and `zero_floor_top1_min_pct` (97.0)", reference)
        self.assertIn("Residency-biased routing on Flash-Next", rules_doc)
        self.assertIn("## Residency-biased routing on Flash-Next (", slurp(os.path.join(REPO, "docs", "amd-rdna3.md")))  # the heading the documents cite
        self.assertIn("a mean first-token KL of at most 0.01 and a per-position top-1 of at least 97 %", flat(slurp(os.path.join(REPO, "docs", "amd-rdna3.md"))))
        self.assertIn("The base reproduced itself exactly", slurp(self.dir4("NUMERICS.md")))

    def test_a_trailing_row_without_a_forced_token_is_in_the_reference(self):
        text = flat(doc("REFERENCE.md"))
        self.assertIn("`Verifier::window_logprobs` skips it (`if (tgt < 0 || tgt >= n_vocab_) continue;`)", text)
        self.assertIn("`strata_rows` drops a row whose `target` is negative anyway", text)


class DuelFileKeysTest(KeysDocumentedBase, DuelBase):
    """PLAN.json and DUEL.json of a duel of two candidates on the fake ref_tool, the files of its directory, and the words that the code and the documents must
    say alike."""

    def setUp(self):
        super().setUp()
        self.candidates = self.two_candidates()
        self.found = self.full_duel(candidates=self.candidates, shifts={"a": 0.1, "b": 0.4})

    def test_the_keys_of_the_plan(self):
        plan = read_json(self.duel_dir("PLAN.json"))
        self.assertDocumented("duel-plan", plan)
        self.assertDocumented("duel-plan reference", plan["reference"])
        self.assertDocumented("duel-plan candidate", plan["candidates"][0])
        self.assertDocumented("duel-plan part", plan["reference"]["parts"][0])  # path, size, mtime_ns, sha256
        self.assertEqual(sorted(plan["reference"]["parts"][0]), ["mtime_ns", "path", "sha256", "size"])
        self.assertDocumented("duel-plan prompt", plan["prompts"][0])
        self.assertDocumented("duel-plan rules", ["kl.topk", "kl.continuation_tokens", "kl.bootstrap", "kl.seed", "guard"])

    def test_the_keys_of_duel_json(self):
        self.assertDocumented("DUEL.json", self.found)
        self.assertDocumented("DUEL.json reference", self.found["reference"])
        self.assertDocumented("DUEL.json", read_json(self.duel_dir("MEMORY.json")))  # the same three keys, which the file of the run repeats
        self.assertDocumented("MEMORY.json", read_json(self.duel_dir("MEMORY.json")))
        self.assertDocumented("DUEL.json part", self.found["reference"]["parts"][0])
        entry = self.found["candidates"]["a"]
        self.assertDocumented("DUEL.json candidate", entry)
        self.assertDocumented("DUEL.json summary", entry["all"])
        self.assertDocumented("DUEL.json first", entry["all"]["first"])
        self.assertDocumented("DUEL.json groups", entry["groups"])
        self.assertDocumented("DUEL.json summary", entry["groups"]["italiano"])
        self.assertDocumented("DUEL.json pair", self.found["pairs"]["a vs b"])

    def test_the_files_of_the_duel_are_listed_in_the_reference(self):
        text = flat(doc("REFERENCE.md"))
        for name in sorted(os.listdir(self.duel_dir())):
            if name.endswith((".log", ".part")):
                continue
            stem = "cand-<label>.tsv" if name.startswith("cand-") else name
            self.assertIn("`%s`" % stem, text, name)
        self.assertIn("`NOVELTY.md`", text)
        self.assertIn("`jobs/<job>.json`", section("REFERENCE.md", "Files of a duel"))

    def test_the_commands_and_their_words_are_the_codes(self):
        reference = flat(doc("REFERENCE.md"))
        for name in numerics.CPU_ONLY_ENV:
            self.assertIn(name, section("REFERENCE.md", "overgear duel-run"))
        self.assertIn(handoff.OWN_DRIVER_FILES.replace("(%s)", "(<id>)"), reference)
        self.assertIn("`<label>: tokenizer differs from the reference: teacher forcing needs one tokenizer`", reference)
        template = duel.MEMORY_LINE + "; " + duel.MMAP_NOTE
        for placeholder in ("<path>", "<x>", "<files>", "<y>", "<z>"):
            template = re.sub(r"%[-.\d]*[sfg]", placeholder, template, count=1)
        self.assertIn(template, reference)
        self.assertIn("never turns mmap off", reference)  # what ref_tool does, which the duel's rule rests on: ref_tool.cpp sets no load mode and no no-mmap
        source = slurp(os.path.join(REPO, "overgear", "ref_tool", "ref_tool.cpp"))
        self.assertNotIn("mmap", source)
        self.assertNotIn("load_mode", source)  # the library's default (auto: a map unless a device lacks mmap support) is what `--dev cpu` gets
        self.assertIn("duel: no step uses the GPU:", reference)
        self.assertIn("Exit code 0 when it finished and `DUEL.md` is written, 1 on an error", reference)
        self.assertIn("`overgear.numerics.reference_steps`", reference)

    def test_a_refusal_says_in_the_reference_what_the_code_says(self):
        text = flat(doc("REFERENCE.md"))
        with self.assertRaises(duel.DuelError) as caught:
            self.plan_duel(reference=self.gguf("r.gguf", tokens=["a"]), candidates={"x": self.gguf("x.gguf", tokens=["b"])}, name="d2")
        self.assertIn("`%s`" % str(caught.exception).replace("x:", "<label>:", 1), text)
        first, second = self.split("big", parts=2)
        with self.assertRaises(duel.DuelError) as caught:
            self.plan_duel(candidates={"x": second}, name="d2")
        self.assertIn(str(caught.exception).replace("x: %s is part 2 of 2: name the first part, %s" % (second, first),
                                                    "<label>: <path> is part <k> of <N>: name the first part, <path>"), text)

    def test_the_novelty_section_of_the_procedure_names_the_path_and_what_is_not_built(self):
        novelty = flat(slurp(os.path.join(DOCS, "procedure/novelty.md")).replace("**", ""))
        for words in ("NOVELTY.md", "scripts/overgear duel ", "scripts/overgear duel-wait", "the highest-precision file at hand", "abliterated Q8",
                      "a difference whose interval contains 0 is not measured", "has no check built", "abliteration", "not built yet", "the claim", "what was measured",
                      "the verdict", "one baseline arm for speed"):
            self.assertIn(words.lower(), novelty.lower(), words)

    def test_the_rules_name_the_code_that_refuses_a_driver_that_is_a_file_of_a_duel(self):
        self.assertIn("`overgear.handoff.refuse_own_driver_files`", flat(doc("RULES.md")))
        self.assertIn("`overgear.duel.plan`", flat(doc("RULES.md")))


class TraitsAndCountersTest(KeysDocumentedBase, unittest.TestCase):
    """What plan 9b wrote: the counters of an engine, what a recipe says of a model and of a cure, and the clue of a code job. The files are those of the repository."""

    def test_the_keys_of_the_counters(self):
        with open(os.path.join(REPO, "overgear", "clues", "counters.json"), encoding="utf-8") as stream:
            shipped = json.load(stream)
        told = section("REFERENCE.md", "overgear clues")
        told = flat(told[told.index("**The counters of an engine**"):].split("\n\n")[0])
        for key in {"schema", "counters"} | {key for counter in shipped["counters"] for key in counter}:
            self.assertRegex(told, r"`%s`|\"%s\"" % (key, key))

    def test_the_keys_of_the_traits_and_of_a_cure(self):
        with open(os.path.join(REPO, "overgear", "recipes", "muse-glimmer--llama-vulkan--vram.json"), encoding="utf-8") as stream:
            entry = json.load(stream)["entries"][-1]
        told = section("REFERENCE.md", "A recipe file")
        cure = next(cure for cure in entry["cures"] if cure["change"])
        self.assertEqual([key for keys in (entry, entry["traits"], cure, cure["class"]) for key in keys if "`%s`" % key not in told], [])

    def test_the_clue_of_a_job_is_explained(self):
        self.assertDocumented("JOB.json", ["clue"])


class HoursTest(unittest.TestCase):
    """The hours of a campaign (plan 9c): the section that a driver reads after one, with the numbers of the code and the words that the commands print."""

    def setUp(self):
        self.text = flat(section("PROCEDURE.md", "The hours of a campaign"))

    def test_it_reads_the_file_and_says_what_stops_and_how_to_measure_all_the_same(self):
        for words in ("scripts/overgear hours <slug>", "--against <slug>", "`ORE.md`", 'refusals <slug> --again "<why>"', "--workloads cc", "--target", "`improve`", "`by hand`"):
            self.assertIn(words, self.text)
        self.assertIn("more than %g %%" % (explore.STOP_MARGIN * stats.MIN_REL * 100), self.text)
        for words in (arms.NOT_RUN.strip(), "which counted the same file", "the reference's files are those of <directory>: the same model, prompts and tool"):
            self.assertIn(words, self.text)

    def test_what_it_quotes_is_what_the_code_prints(self):
        for module in (quality, numerics, hours):
            source = slurp(module.__file__)
            for words in {quality: ["which counted the same file"], numerics: ["the same model, prompts and tool"], hours: ["In tutto ", "la voce più lunga è"]}[module]:
                self.assertIn(words, source)
                self.assertIn(words, self.text)


class CodeJobKeysTest(KeysDocumentedBase, CodeBase):
    """Every key of the files of a code job is explained in REFERENCE.md. The files are the real ones: a job, an attempt that built and its checks."""

    def test_the_keys_of_the_files_of_a_code_job(self):
        job = self.ready(checks_=[self.check(expect={"exit": 0, "stdout_matches": "five", "count": {"pattern": "five", "min": 1}}, env={"A": "b"})])
        result = self.attempt(job, "edit")
        self.assertEqual(result["outcome"], "built")
        result = code.record_checks("c1", [self.failed_check(os.path.join(self.scratch, "logs"))])
        job = code.load("c1")
        self.assertDocumented("JOB.json", job)
        self.assertDocumented("JOB.json tree", job["tree"])
        self.assertDocumented("JOB.json attempts", job["attempts"][0])
        self.assertDocumented("attempt-result", result)
        self.assertDocumented("attempt-result processes", ["session", "build"])
        self.assertDocumented("attempt-result process", ["pgid", "start_ticks"])
        self.assertDocumented("attempt-result before", result["before"]["firemine"])  # files, digest
        self.assertDocumented("attempt-result recovered", ["stopped", "gone", "not ours"])
        self.assertDocumented("check", job["checks"][0])
        self.assertDocumented("check expect", job["checks"][0]["expect"])
        self.assertDocumented("check count", job["checks"][0]["expect"]["count"])
        for state in code.STATES:
            self.assertDocumented("JOB.json state", [state])
        for outcome in ("running", "built", "passed", "failed", "escaped", "interrupted", "paused"):
            self.assertDocumented("JOB.json outcome", [outcome])


class BatchKeysTest(KeysDocumentedBase, BatchBase):
    """Every key of BATCH.json is explained in REFERENCE.md. The file is the real one: a batch that ran a job to its verdict and a speed series."""

    def test_the_keys_of_a_batch(self):
        job = self.make()["id"]
        self.campaign()
        batch_id = self.new_batch([job], [self.speed_entry(job, numerics=True)])
        with mock.patch.object(series, "run", return_value={}):  # the series leaves no RESULT.json: the numerics is skipped, with the record of one that was made
            self.assertEqual(self.run_batch(batch_id), 0)
        data = self.data(batch_id)
        self.assertDocumented("BATCH.json", data)
        self.assertDocumented("BATCH.json speed", data["speed"][0])
        self.assertDocumented("BATCH.json spec", data["speed"][0]["spec"])
        self.assertDocumented("BATCH.json speed numerics", data["speed"][0]["numerics"])  # state, why, dir
        self.assertEqual(sorted(data["speed"][0]["numerics"]), ["dir", "state", "why"])
        for word in ("passed", "failed", "skipped", "true"):
            self.assertDocumented("BATCH.json numerics", [word])
        self.assertDocumented("BATCH.json turns", data["turns"][0])
        for state in batch.STATES + batch.SPEED_STATES:
            self.assertDocumented("BATCH.json state", [state])
        self.assertDocumented("BATCH.json kinds", ["gpu", "brain"])


class ScoutKeysTest(KeysDocumentedBase, ScoutBase):
    """Every key of SCOUT.json and of a scout table is explained in REFERENCE.md. The file is the real one: a scout of a repository with a candidate that
    applies, one that conflicts and every kind of commit that is left out; the tables are the shipped ones."""

    def test_the_keys_of_a_scout(self):
        data = self.scout_json(scout.run("llama", note=self.notes.append, architectures=["qwen35"]))
        self.assertDocumented("SCOUT.json", data)
        self.assertDocumented("SCOUT.json", scout.MAKE_KEYS)  # what `scout make` adds
        self.assertDocumented("SCOUT.json skipped", ["sha", "why"])
        self.assertDocumented("SCOUT.json candidates", data["candidates"][0])
        self.assertDocumented("SCOUT.json left_out", data["left_out"][0])
        self.assertDocumented("SCOUT.json merges", data["merges"][0])
        self.assertEqual({entry["apply"] for entry in data["candidates"]}, {"clean", "conflict"})
        self.assertDocumented("SCOUT.json apply", ["clean", "conflict"])
        self.start_patch(scout, "TABLES_DIR", os.path.join(REPO, "overgear", "scout"))
        self.assertDocumented("scout-table", scout.table("llama"))

    @staticmethod
    def scout_json(scout_id):
        with open(os.path.join(scout.scout_dir(scout_id), scout.SCOUT_FILE), encoding="utf-8") as handle:
            return json.load(handle)

    REASONS = ((r"^reverts [0-9a-f]{12}$", "`reverts <sha>`"), (r"^reverted by [0-9a-f]{12}$", "`reverted by <sha>`"),
               (r"^touches no watched path$", "`touches no watched path`"), (r"^beyond --max \d+$", "`beyond --max N`"),
               (r"^its subject matches skip_subjects \(", "`skip_subjects`"), (r"^the only watched files it touches are in skip_paths", "`skip_paths`"),
               (r"^over max_files: \d+ watched files \(limit \d+\)$", "`max_files`"), (r"^over max_lines: \d+ lines of the watched files \(limit \d+\)$", "`max_lines`"))

    def test_every_reason_a_commit_is_left_out_for_is_named_in_the_scout_command(self):
        """The history of the fake upstream has a commit of each kind; every reason the scout gives is one the command's section names."""
        told = section("REFERENCE.md", "overgear scout")
        data = self.scout_json(scout.run("llama", max_candidates=1, note=self.notes.append))
        found = set()
        for entry in data["left_out"]:
            matching = [phrase for pattern, phrase in self.REASONS if re.search(pattern, entry["why"])]
            self.assertEqual(len(matching), 1, entry["why"])
            self.assertIn(matching[0], told, entry["why"])
            found.add(matching[0])
        self.assertEqual(found, {phrase for _, phrase in self.REASONS})


class FamiliesKeysTest(KeysDocumentedBase, unittest.TestCase):
    """Every key of a families table, every rule and every built-in field of `overgear.families` is explained in REFERENCE.md, and the command's section says
    what the code makes of a family. The tables are the shipped ones."""

    def test_the_keys_of_a_family_and_its_rules_and_fields(self):
        found = families.load()
        self.assertTrue(found)
        for entry in found:
            self.assertDocumented("families-table", entry)
            self.assertDocumented("families-table", entry["acts_on"])
        self.assertDocumented("families-table", families.FAMILY_KEYS + families.ACTS_KEYS)
        self.assertDocumented("families-table", families.RULES)
        self.assertDocumented("families-table", families.BUILTIN)
        self.assertDocumented("families-table", ["families"])

    def test_the_command_section_names_the_families_and_the_code_that_makes_them(self):
        told = flat(section("REFERENCE.md", "overgear families"))
        for words in ("`overgear.families`", "`overgear.families.figures`", "`overgear.families.make`", "`overgear.code.new`", "`overgear.scout.patches`",
                      "`overgear.scout.check_speed_arm`", "`overgear.batch.speed_entry`", "`family-<id>`", "`family-<id>-<job>`", "`\"numerics\": true`",
                      "`llama-hip`", "`--only`", "`--budget-minutes <N>`", "`MUL_MAT_VEC`", "`MUL_MAT_ID_VEC`", "scripts/overgear batch run <id>"):
            self.assertIn(words, told)
        for entry in families.load():
            self.assertIn("`%s`" % entry["id"], told)
            for check in entry["checks"]:
                if check.get("took_effect") and check["name"] != "differs":
                    self.assertIn("`%s`" % check["name"], told)
        self.assertEqual({entry["id"]: entry["acts_on"]["min"] for entry in families.load()}, {"vk-fuse-small-ops": 0.25, "vk-moe-matmul": 0.30, "vk-matvec": 0.15, "vk-attention": 0.05, "mtp-draft-list": 0.03, "hip-fewer-launches": 0.08})
        for words in ("from 25 %", "from 30 %", "from 8 %"):
            self.assertIn(words, told)
        for words in ("**that is work**", "`wait...`", "`overgear.numerics.REPRODUCIBLE_ENV`", "`REPRODUCIBLE_ARGS`", "**fails when the variant is the base**", "**at least 2 % below**",
                      "`margin=2`", "`ignore_eos`"):
            self.assertIn(words, told)

    def test_the_procedure_says_what_a_family_job_is(self):
        jobs_ = flat(slurp(os.path.join(DOCS, "procedure/code-jobs.md")))
        for words in ("scripts/overgear families <slug> --make", "overgear/families/<engine>.json", "profile.md#overgear-families", "profile.md#a-families-table"):
            self.assertIn(words, jobs_)
        families_ = flat(section("REFERENCE.md", "overgear families").replace("**", ""))
        for words in ("below its threshold it is refused, not made", "`llama-hip` is refused"):
            self.assertIn(words, families_)
        profile_phase = flat(slurp(os.path.join(DOCS, "procedure/06-profile.md")))
        for words in ("What follows it: the costs as code jobs", "scripts/overgear families <slug>", "profile.md#overgear-families"):
            self.assertIn(words, profile_phase)


class BumpDocsTest(unittest.TestCase):
    """Plan 5b's documents (spec 6.6.1): the pin bump is the command `bump`, every document that said it was not built says what it is, and a section of the procedure
    carries the driver through it."""

    @staticmethod
    def flat(text: str) -> str:
        return " ".join(text.replace("**", "").split())

    def moving(self) -> str:
        """The road "Moving an engine's pin" of the procedure."""
        return slurp(os.path.join(DOCS, "procedure/bump.md"))

    def test_the_procedure_says_how_a_correction_that_no_series_can_judge_is_adopted(self):
        """The clue `off-card` asks for a correction of the engine whose A-B-B-A ends at its first arm, which is the engine of before: neither command that adopts a change takes it. So the procedure
        says what judges it, in the code's own words, and by whose hand it reaches the launcher's engine."""
        memory = {"requested": 23008 << 20, "vram": 21987 << 20, "gtt": 1055 << 20, "evicted": 0, "short": 1021 << 20, "free": 2037 << 20, "request": 1, "samples": 155, "samples_off": 82}
        results = {"A1": synthetic_arm([40.0] * 6, engine_memory=memory), **{name: synthetic_arm([], failed="refused before the engine started: not run") for name in ("B1", "B2", "A2")}}
        entry = {"old": ["A1", "A2"], "new": ["B1", "B2"], "workloads": ["u2"], "targets": {}}
        word = seriesresult._cell(entry, "u2", results, {}, rules.DEFAULTS, seriesresult.off_card_arms(results))["word"]
        self.assertTrue(word.startswith("not evaluated (arm A1 not all on the card, which had room for it: "), word)
        self.assertIsNotNone(stats.decision_problem({"u2": word.split(" (")[0]}))
        self.assertTrue(bumpjudge._series_reasons("m", ["  u2: " + word]))
        clues = slurp(os.path.join(DOCS, "procedure/clues.md"))
        told = self.flat(clues[clues.index("\n## A correction that puts the memory back on the card"):clues.index("\n## If it fails")])
        for words in ("`not evaluated (arm A1 not all on the card, which had room for it: ...)`", "`bump new --carry` does not carry it", "`bump adopt` refuses", "`identical`", "`NOT ON THE CARD`", "`scripts/<family>-patches`",
                      "the user's yes"):
            self.assertIn(words, told)
        self.assertIn("(clues.md)", self.moving())
        rule = item("RULES.md", "A code job's change reaches the launcher's engine only through `bump new --carry`")
        self.assertIn("`off-card`", rule)

    def test_the_procedure_has_a_section_with_the_five_parts_for_moving_a_pin(self):
        road = self.moving()
        for part in ("**Command.**", "**Expected output.**", "**Checks.**", "**Write in PIANO.md.**", "**If it fails.**"):
            self.assertIn(part, road)
        commands = [line for block in fenced_blocks(road) for line in block.splitlines() if line.startswith("scripts/overgear")]
        for words in ("bump new llama --for-arch", "bump new strata-q4", "bump run <pN> --model <id>", "bump show <pN>", "bump adopt <pN>", "bump commit <pN>", "bump undo <pN>"):
            self.assertTrue(any(words in line for line in commands), words)
        told = self.flat(road)
        for words in ("Say the limits first", "uses the network", "at the hours that the user gives", "the user's yes", "`BUMP.md`", "<lab root>/bumps/<pN>/jobs/", "ADOPT.lock",
                      "(Claude) in mode 2", "run `scripts/overgear engines <slug>` again"):
            self.assertIn(words, told)

    def test_the_documents_carry_a_change_that_measured_faster(self):
        """`bump new --carry`: its commands in the procedure, its files, keys and exit code in the reference, its rule in the rules, and the refusals in the words of the code."""
        road, reference = self.moving(), self.flat(doc("REFERENCE.md"))
        commands = [line for block in fenced_blocks(road) for line in block.splitlines()]
        self.assertIn("scripts/overgear bump new llama-next --carry <cN>", commands)
        self.assertIn("with `%d` when the change was measured and is given up" % bumpfinal.NOT_KEPT_CODE, self.flat(road))
        source = "".join(slurp(path) for path in sorted(glob.glob(os.path.join(REPO, "overgear", "bump*.py"))))
        for words in ("only a change that passed its checks is carried", "a carried change that does not build is given up: nothing depends on it",
                      "a carried change is adopted for what was measured and nothing else: ", "carried another change onto it; take that one back first: "):
            self.assertIn(words, self.flat(road))
            self.assertIn(words, source)
        for words in (bumpfile.CARRY_FILE, "exit code %d (`overgear.bumpfinal.NOT_KEPT_CODE`)" % bumpfinal.NOT_KEPT_CODE, "scripts/overgear bump new llama-next --carry <cN>", "`{%s}`" % ", ".join('"%s"' % key for key in bumpfile.CARRY_KEYS),
                      '`{"batch", "campaign", "sid", "model", "says", "numerics"}`'):
            self.assertIn(words, reference)
        self.assertIn("`bump new --carry`", flat(doc("RULES.md")))
        self.assertIn("bump new <family> --carry <cN>", flat(slurp(os.path.join(REPO, "docs", "agent-guide.md"))))

    def test_the_section_names_every_status_state_and_step_of_the_code(self):
        flat = self.flat(self.moving())
        for word in bumpfile.STATUSES + bumpfile.STATES + bumpfile.ADOPT_STEPS + bumpfile.UNDO_STEPS:
            self.assertIn("`%s`" % word, flat, word)
        for words in ("`%d`" % batch.STOPPED_CODE, "`%s`" % bumpfile.TAG_PATTERNS["llama"], "`%s`" % bumpfile.TAG_PATTERNS["strata-q4"], "`--numerics-skipped-ok", "`--probe", bumpjudge.HEADERS_CHANGED):
            self.assertIn(words, flat)

    def test_the_table_of_failures_quotes_what_the_commands_say(self):
        """The rows of "If it fails" are the words of the code (the refusals of `new`, `run`, `adopt`, `commit` and `undo`), so a weak driver finds the line it sees: each fragment is
        in the section and in the module that says it."""
        flat = self.flat(self.moving())
        sources = {name: slurp(os.path.join(REPO, "overgear", name)) for name in ("bump.py", "bumpfile.py", "bumpreplay.py", "bumpjudge.py", "bumpfinal.py", "bumpdocs.py", "bumpadopt.py", "batch.py", "scout.py")}
        fragments = (
            ("bumpfile.py", "there is nothing newer to bump to"), ("bumpfile.py", "a bump moves forward on the history of the pin"), ("bumpfile.py", "is not a tag, a branch or a commit of the mirror"),
            ("bumpfile.py", "the upstream has nothing newer that is tagged"), ("bumpfile.py", "has an entry for it in"), ("bumpfile.py", "--for-arch is for the llama.cpp families"),
            ("bumpfile.py", "give either a target or an architecture, not both: the architecture picks the tag"),
            ("bumpfinal.py", "only a bump that is replaying, in conflict or replayed is run"), ("bumpjudge.py", "only a bump that is replayed (or begun to be adopted) is adopted"),
            ("scout.py", "has no adopted start"), ("bumpfinal.py", "name a model of that family"), ("bumpfinal.py", "the models of a bump are registered ids, each named once, not"),
            ("scout.py", "that the registry can read"), ("batch.py", "the lab runs one batch at a time"),
            ("bumpjudge.py", "is not adoptable: "), ("bumpadopt.py", "is not adopted while "), ("bumpadopt.py", "the build script replaces the engine that they measure; wait for them to end"),
            ("bumpadopt.py", "this bump is being adopted or undone by another process"), ("bumpadopt.py", "the pin or the script was changed after the bump"), ("bumpreplay.py", "was made; make the bump again"),
            ("bumpadopt.py", "the dossier was changed by hand; make the bump again"), ("bumpadopt.py", "files that the adoption writes have uncommitted changes (git status: "),
            ("bumpadopt.py", "the commit takes the whole files, so work of the user's in them would go"), ("bumpadopt.py", "with it; commit or undo them first"),
            ("bumpadopt.py", "tracked files that the `notes` step reads"), ("bumpadopt.py", "it began after the adoption did"), ("bumpadopt.py", "it began while the build script ran"),
            ("bumpadopt.py", "the build is not noted as done"),
            ("bumpadopt.py", "is adopted already"), ("bumpadopt.py", "only an adopted bump is committed"), ("bumpadopt.py", "is committed already"),
            ("bumpfinal.py", "already, which measures"), ("bumpfinal.py", "so name the same models"), ("bumpfinal.py", "only a final job that failed is repaired"),
            ("bumpfinal.py", "a final job is repaired when every patch has an answer (replayed) and the final batch has ended"), ("bumpfinal.py", "name it with --flavour"), ("bumpfinal.py", "leave --flavour out"),
            ("bumpfinal.py", "firemine's to repair: tell the user"), ("bumpfinal.py", "passed, and it cannot be taken: "), ("bumpadopt.py", "the last lines of"),
            ("bumpreplay.py", "ended with no change and a tree equal to its base, and nothing says that the new commit has the change"), ("bumpreplay.py", "the patch is not dropped"),
            ("bumpfinal.py", "for the models that run on it: "), ("bumpfinal.py", "carries firemine's patches, and a patch is judged by a model: name one with --model"),
            ("bumpfinal.py", "is checked with the run configuration of a model: name one with --model"), ("bumpfinal.py", "so name none, or make the bump again to measure one"),
            ("bumpfile.py", "and the final batch measured none: make the bump again"), ("bumpadopt.py", "first take back what the adoption wrote"),
            ("bumpadopt.py", "nothing of it was adopted, so there is nothing to undo"), ("bumpadopt.py", "is not undone while"), ("bumpadopt.py", "it began after the undo did"),
            ("bumpadopt.py", "keep this engine, or move to"), ("bumpadopt.py", "changed after it ("), ("bumpadopt.py", "and going back would lose them; make a new bump instead"),
            ("bumpadopt.py", "undo first what moved it since"), ("bumpadopt.py", "files that it writes have uncommitted changes (git status: "), ("bumpadopt.py", "what it wrote was committed by hand, not with"),
            ("bumpadopt.py", "has patches that are neither of before nor of the adoption"))
        for name, words in fragments:
            self.assertIn(words, sources[name], words)
            self.assertIn(words, flat, words)

    def test_the_engines_section_sends_a_stop_to_the_bump_and_says_it_is_built(self):
        engines = self.flat(slurp(os.path.join(DOCS, "procedure/03-engines.md")))
        for words in ("scripts/overgear bump new llama --for-arch <arch>", "(bump.md)", "No engine suits the model", "no verdict on the pin"):
            self.assertIn(words, engines)
        self.assertNotIn("plan 5b", engines)
        reference = self.flat(section("REFERENCE.md", "overgear engines"))
        for words in ("scripts/overgear bump new llama --for-arch <arch>", "(bump.md#overgear-bump)", "no verdict on the pin"):
            self.assertIn(words, reference)
        self.assertNotIn("plan 5b", reference)
        advice = enginecheck.bump_advice("<slug>", {"arch": "qwen9", "rows": [{"family": "llama", "reads_arch": False, "read_by": []}], "upstream": {"llama": {"count": 2}}})
        for words in ("upstream of llama.cpp names <arch> in <n> commits since the pin: `scripts/overgear bump new llama --for-arch <arch>` makes the pin bump to the oldest tag that reads it, or says that no tag does yet",
                      "upstream of llama.cpp has no commit since the pin that names <arch>, so no pin bump is proposed: the user decides"):
            self.assertIn(words, engines)  # the sentences of the stop are the ones the procedure gives, with the architecture and the count left as they are
        self.assertEqual(advice, "upstream of llama.cpp names qwen9 in 2 commits since the pin: `scripts/overgear bump new llama --for-arch qwen9` makes the pin bump to the oldest tag that reads it, or says that no tag does yet")
        # a llama.cpp pin that reads the architecture already gets no command, whatever upstream says: the sentence is the procedure's and the reference's
        reads = enginecheck.bump_advice("<slug>", {"arch": "<arch>", "rows": [{"family": "llama", "reads_arch": True}], "upstream": {"llama": {"count": 2}}})
        self.assertEqual(reads, "llama.cpp at its pin already reads <arch>, so what refuses the model is another gate, which a pin bump does not change, and no pin bump is proposed: the user decides")
        self.assertIn(reads, engines)
        self.assertIn(reads, reference)

    def test_the_reference_gives_the_output_the_exit_codes_and_the_refusals_of_each_command(self):
        run = self.flat(section("REFERENCE.md", "overgear bump-run"))
        told = self.flat(section("REFERENCE.md", "overgear bump")) + run + self.flat(section("REFERENCE.md", "overgear bump-repair"))
        for words in ("bump <pN> made: <dossier>", "patch <name>: <status>", "bump <pN>: every patch has an answer", "bump <pN>: patch <name> conflicts",
                      "bump <pN> is adopted:", "bump <pN>: committed <sha> (local, not pushed)", "bump <pN> is undone:", "Exit codes", "exit code 0", "exit code 4", "exit code 1", "exit code 2",
                      "`BUMP.json`", "`BUMP.md`", "ADOPT.lock", "Refused"):
            self.assertIn(words, told)
        self.assertIn("exit code %d" % batch.STOPPED_CODE, told)
        self.assertNotIn("So far", told)
        self.assertNotIn("plan 5b", run)

    def test_the_reference_names_every_key_state_and_file_of_an_undo(self):
        files = self.flat(section("REFERENCE.md", "Files of a bump"))
        for word in bumpfile.STATES + bumpfile.UNDO_STEPS + (bumpfile.UNDONE_PATCH, bumpfile.BACK_LOG, bumpfile.REBUILD_LOG, bumpfinal.ADOPT_LOCK):
            self.assertIn(word + "`", files)
        for key in bumpfile.UNDO_KEYS:
            self.assertIn('"%s"' % key, files[files.index("- `undo`: `null` until `bump undo` begins"):files.index("- `state`:")])

    def test_the_documents_say_when_a_bump_is_run_with_no_model_and_what_it_says_then(self):
        """An engine that no model uses moves with its checks alone, and no document may let a driver read them as a measurement."""
        procedure = self.flat(self.moving())
        check = procedure[procedure.index("An engine that no model uses. Name none"):procedure.index("4. The verdict,")]
        for words in ("llama.cpp family with no patch of firemine's", "`scripts/overgear bump run <pN>`", bumpfile.NOT_MEASURED, "never `passed`", "refuses an empty list when one does"):
            self.assertIn(words, check)
        reference = self.flat(doc("REFERENCE.md"))
        run = reference[reference.index("- With no `--model` the bump builds"):reference.index("- `repair <pN> [--flavour vulkan|hip]")]
        for words in ("`overgear.bumpfile.models_on`", "`overgear.scout.installed_start`", bumpfile.NOT_MEASURED, "a Strata family"):
            self.assertIn(words, run)

    def test_the_rules_say_a_pin_moves_only_through_a_measured_bump(self):
        rules_ = self.flat(doc("RULES.md"))
        row = item("RULES.md", "A pin moves only through `bump adopt`")
        row = self.flat(row)
        for words in ("checks", "series", "numerics", "`overgear.bumpjudge.adoptable`", "`overgear.bumpadopt.adopt`", "`overgear.bumpadopt.commit`", "`overgear.bumpadopt.undo`", "It goes back only through `bump undo`", "the launcher's checkout", "the scout's mirror"):
            self.assertIn(words, row)
        self.assertIn("Never edit `PIN=` or a patch file of an engine by hand", rules_)

    def test_the_pitfall_says_what_a_hand_edit_of_the_pin_and_an_adoption_do_to_the_trees(self):
        entries = PitfallsTest().entries()
        title, body = next((title, body) for title, body in entries.items() if "pin edited by hand" in title.lower())
        flat = self.flat(body)
        for words in ("PIN=", "batch", "tree <path> is gone", "scripts/overgear bump adopt", "`overgear.bumpadopt.adopt`", "`overgear.trees.check_tree`",
                      "`overgear.code.attempt`", "never delete the `.git` of either", "so a tree outlives the pin it was made at"):
            self.assertIn(words, flat)

    def test_no_document_says_that_a_pin_that_moves_takes_the_trees_with_it(self):
        """The build scripts keep the `.git` of a checkout (scripts/build-place.sh): a document that calls the trees lost has a driver throw away the work of a code job that is there."""
        for name in ("PITFALLS.md", "PROCEDURE.md", "RULES.md", "REFERENCE.md", "README.md"):
            told = self.flat(doc(name))
            for words in ("removes the checkout's worktrees", "every tree made from that checkout is gone", "every tree made from it", "removes its checkout", "removes the checkout and"):
                self.assertEqual([told[max(0, at - 80):at + 80] for at in (told.find(words),) if at >= 0], [], name)
        check = self.flat(self.moving())
        check = check[check.index("7. What the adoption does to the trees of the lab:"):check.index("Back an adoption out.")]
        for words in ("it leaves them alive", "keeps its tree and its work, at the old commit", "`scripts/overgear exams verify <id>`", "`scripts/overgear code new`"):
            self.assertIn(words, check)

    def test_the_agent_guide_moves_a_pin_with_the_command(self):
        guide = self.flat(slurp(os.path.join(REPO, "docs", "agent-guide.md")))
        move = guide[guide.index("Move the pin."):guide.index("## 5. Verifying an engine change")]
        for words in ("scripts/overgear bump new", "overgear/docs/procedure/bump.md", "release notes", "gh api repos/Niko1221/Strata/releases/tags/<tag>"):
            self.assertIn(words, move)
        self.assertNotIn("Do these steps, in this order", move)
        intro = guide[guide.index("A new model is not measured by hand."):guide.index("The shared lock.")]
        self.assertNotIn("an engine's automated pin bump", intro)
        self.assertIn("scripts/overgear bump new", intro)

    def test_a_bump_job_is_waited_for_with_bump_wait_and_the_procedure_says_how(self):
        """`wait` opens campaigns only: a backgrounded `tail` ends at once and wakes nobody, so the documents give the command that blocks until the job ends."""
        road = self.flat(self.moving())
        for words in ("`bump wait <pN> <jN>`", "`124`", "wait again: scripts/overgear bump wait <pN> <jN>", "`run_in_background`", "`scripts/overgear wait` opens campaigns only",
                      "next: scripts/overgear bump wait <pN> <jN>"):
            self.assertIn(words, road)
        self.assertNotIn("tail -n 40", road)
        self.assertTrue(any(line.startswith("scripts/overgear bump wait <pN> <jN>") and "(Claude) in mode 2" in line for block in fenced_blocks(self.moving()) for line in block.splitlines()))

    def test_an_adoption_is_backed_out_with_bump_undo_and_the_procedure_says_how(self):
        """`bump undo` takes back what `adopt` wrote: the procedure gives the command, its steps, what it refuses and what it leaves to the driver, and no way by hand beside it."""
        road = self.flat(self.moving())
        back = road[road.index("Back an adoption out."):road.index("Write in PIANO.md.")]
        for words in ("`scripts/overgear bump undo <pN> --why", "the user's yes", "one local commit", "scripts/build-<family>.sh", "scripts/<family>-patches", "docs/multi-engine.md", "docs/amd-rdna3.md", "`--back`",
                      "with no compile and no network", f"`<dossier>/{bumpfile.UNDONE_PATCH}`", f"`<dossier>/{bumpfile.BACK_LOG}`", f"`<dossier>/{bumpfile.REBUILD_LOG}`", "goes on with the step that is left",
                      "a patch that was added or changed in the patch directory, a model that the old engine does not read", "`undone`", "`run`, `adopt` and `commit` refuse it", "scripts/overgear bump new <family>"):
            self.assertIn(words, back)
        steps = [back.index(f"{number}. `{name}`") for number, name in enumerate(bumpfile.UNDO_STEPS, 1)]
        self.assertEqual(steps, sorted(steps))
        source = "".join(slurp(path) for path in sorted(glob.glob(os.path.join(REPO, "overgear", "bump*.py"))))
        for words in ("not taken back, read it again: ", " still runs from the build that was undone: it changes at its next start", " already: the build script is not run"):
            self.assertIn(words, source)
            self.assertIn(words, back)
        for words in ("by hand", "git restore", "git revert"):
            self.assertNotIn(words, back)
        for path in (("docs", "multi-engine.md"), ("engines", "README.md")):  # where `--back` is described: what it needs first is the command's work, not the reader's
            self.assertIn("`scripts/overgear bump undo` puts the old", self.flat(slurp(os.path.join(REPO, *path))))

    def test_the_agent_guide_moves_a_pin_in_an_ordered_list(self):
        guide = self.flat(slurp(os.path.join(REPO, "docs", "agent-guide.md")))
        move = guide[guide.index("Move the pin."):guide.index("## 5. Verifying an engine change")]
        steps = ("1. `scripts/overgear scout <family>`", " 2. `scripts/overgear bump new <family>`", " 3. `scripts/overgear bump run <pN>", " 4. `bump wait <pN> <jN>`", " 5. `scripts/overgear bump show <pN>`",
                 " 6. `scripts/overgear bump adopt <pN>`", " 7. Rewrite the lines", " 8. `scripts/overgear bump commit <pN>`")
        positions = [move.index(words) for words in steps]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("with the user's yes", move[positions[5]:positions[6]])
        self.assertIn("one local commit, which that yes covers; nothing is pushed", move[positions[7]:])
        self.assertIn("is taken back with `scripts/overgear bump undo <pN>`, with the user's yes", move[positions[7]:])

    def test_modes_says_bump_run_and_its_wait_are_claudes_in_mode_2(self):
        modes = self.flat(doc("MODES.md"))
        for words in ("`bump run` and `bump repair` are yours for the same reason", "each with its `bump wait`", "`bump adopt`, which runs the engine's build script", "`bump undo`, which runs it to take the adoption back"):
            self.assertIn(words, modes)

    def test_in_mode_2_bump_wait_is_claudes_with_no_executor_running(self):
        """The executor sends a request to its model after every tool call, and one during a GPU turn loads that model under the batch (which stops with `a brain that was loaded`,
        exit code 4): `bump wait`, like `bump run`, is run by Claude with no executor running, as MODES.md says of `refusals` and `drafters-vocab`."""
        road = self.flat(self.moving())
        for words in ("`bump run`, `bump wait` and `bump adopt` are (Claude)", "a `wait` that returns `124` included", "In mode 2 it is Claude's, never the mode 2 executor's",
                      "loads that model under the batch, which stops with `a brain that was loaded` (exit code `4`) again and again",
                      "run `bump run` and `bump wait` with no executor running, and give the executor the step that follows"):
            self.assertIn(words, road)
        self.assertNotIn("runs it in the foreground", road)
        self.assertNotIn("nothing would wake it from a background command", road)

    def test_bump_commit_is_covered_by_the_users_yes_to_local_commits(self):
        """The yes to the work covers the local commits that overgear makes itself, and nobody asks again before `bump commit`: the program makes it too (`upgrade`). Any other commit, a push and a deletion
        still need their own. The front page and the rules name the same commands."""
        self.assertIn("which the user's yes to the bump covers ([RULES.md](../RULES.md)): do not ask again", self.flat(self.moving()))
        contract = item("README.md", "The local commits of overgear need no further yes")
        rule = item("RULES.md", "Commits, pushes and deletions need the user's own yes")
        named = set(re.findall(r"`([a-z -]+)`", contract))
        self.assertEqual(named, set(re.findall(r"`([a-z -]+)`", rule[:rule.index("(the user's yes")])))
        cli.build_parser()
        self.assertEqual([name for name in named if name.split()[0] not in cli.COMMANDS], [])
        self.assertIn("Every other commit, every push and every deletion needs its own yes", contract)
        for text in (*map(doc, DOC_NAMES), slurp(os.path.join(REPO, "docs", "agent-guide.md"))):
            self.assertNotIn("ask before `bump commit`", self.flat(text))

    def test_a_final_job_has_no_driver_and_a_port_is_dropped_only_on_evidence(self):
        procedure, reference = self.flat(self.moving()), self.flat(doc("REFERENCE.md"))
        for words in ("A final job has no driver at all", "no session ever edits its tree", "the session ended with the exit code 0 and wrote a note that says where",
                      "a patch is never dropped on no evidence", "the hunks that applied are the port"):
            self.assertIn(words, procedure)
        for words in ("an empty list is a job that no driver works on", "`[]` (a bump's final job) is a job that no driver works on", "is given none (`drivers` is `[]`",
                      "only when the last attempt's session ended with the exit code 0 and left a non-empty note", "none of them passed after a driver's attempt"):
            self.assertIn(words, reference)
        self.assertIn("one that passed after a driver's attempt is refused", self.flat(doc("RULES.md")))
        reference = self.flat(section("REFERENCE.md", "overgear bump"))
        for words in ("`wait <pN> <jN> [--max-minutes N]`", "next: scripts/overgear bump wait <pN> <jN>", "returns 124", "`no job '<jN>' (<path> is missing)`"):
            self.assertIn(words, reference)
        self.assertIn("`wait` opens campaigns only", self.flat(section("REFERENCE.md", "overgear bump-run")))
        self.assertNotIn("`wait` does not open a bump", reference)
        self.assertIn("`bump wait <pN> <jN>`", self.flat(slurp(SKILL)))
        self.assertIn("`bump wait <pN> <jN>` waits for its job", self.flat(slurp(os.path.join(REPO, "docs", "agent-guide.md"))))

    def test_the_documents_say_what_bump_repair_does_and_what_a_bump_with_no_patch_left_has(self):
        """A final job that failed is no dead end (`bump repair`), a patch that upstream has in part is the hunks that applied when the session says so, and a bump with every patch upstream's has
        its final of the bare new commit: each document says what the code does."""
        reference = self.flat(doc("REFERENCE.md"))
        repair = self.flat(section("REFERENCE.md", "overgear bump-repair"))
        for words in ("`patches/<NNNN>-repair-<build>.patch`", "`finals_failed`", "`bump-<pN>-<K>-<model id>`", "`<dossier>/no-patches/`", "`driverless`", "`bump run <pN> --model <id> ...`",
                      "RUN.lock", "exit code 0", f"exit code {batch.STOPPED_CODE}", "exit code 1", "another try", "`Repair the series at <ref> for <build>`", "`overgear <overgear@localhost>`"):
            self.assertIn(words, repair)
        command = self.flat(section("REFERENCE.md", "overgear bump"))
        for words in ("scripts/overgear bump repair <pN> [--flavour vulkan|hip]", "`repair <pN> [--flavour vulkan|hip] [--driver local|claude] [--budget-minutes N]`", "which measures <models>"):
            self.assertIn(words, command)
        run = self.flat(section("REFERENCE.md", "overgear bump-run"))
        for words in ("those hunks are the port", "`clean`, `ported` and `repair`", "`bump-<pN>-<K>-<model id>`", "an empty `change` for `drivers: []`", "The campaigns are made first",
                      "(every patch is `upstream`, or the family has none) still has its final"):
            self.assertIn(words, run)
        for words in ("`repair`: a patch of firemine's own", "`finals_failed`", "the replay, `bump run`, `bump repair`"):
            self.assertIn(words, reference)
        procedure = self.flat(self.moving())
        for words in ("`scripts/overgear bump repair <pN> --flavour <build>`", "`<NNNN>-repair-<build>.patch`", "the failed final is put aside", "`bump-<pN>-<K>-<id>`",
                      "A `refused` final did not build or pass", "still has its final: the bare new commit is built, checked and measured"):
            self.assertIn(words, procedure)
        for name in ("docs/agent-guide.md", ".claude/skills/overgear/SKILL.md"):
            self.assertIn("bump repair", slurp(os.path.join(REPO, name)), name)

    def test_the_probe_fallback_says_where_the_two_arm_files_come_from_and_who_writes_them(self):
        told = self.flat(self.moving())
        sentence = told[told.index("The probe in place of a numerics Only for a numerics that"):told.index("Write in PIANO.md.")]
        for words in ("(Claude) in mode 2", "series/bump/SERIES.json", "`old`", "`new`", "remove `workloads`", "arms.md#arm-files"):
            self.assertIn(words, sentence)

    def test_a_failure_of_new_says_when_to_run_it_again_and_when_the_bump_exists(self):
        row = item("procedure/bump.md", "`overgear: git ... failed` in `new`")
        for words in ("Before the line `bump <pN> made: <dossier>` no dossier was made, so run `new` again", "after it use `bump run`", "a second `new` would make a second bump"):
            self.assertIn(words, row)

    def test_the_pitfall_of_the_hand_edit_says_which_script_must_not_run_while_a_batch_does(self):
        entries = PitfallsTest().entries()
        title, body = next((title, body) for title, body in entries.items() if "pin edited by hand" in title.lower())
        flat = self.flat(body)
        self.assertIn("The script that the message advises leads the launcher's engine and the checkout to another commit in the middle of the jobs, so it must not run while a batch does, whatever the "
                      "message says", flat)

    def test_the_agent_guide_says_what_rules_says_of_the_build_scripts(self):
        guide = self.flat(slurp(os.path.join(REPO, "docs", "agent-guide.md")))
        said = "never run a build script without `--tree` while a batch, a series or a job of a campaign or a duel runs"
        self.assertIn(said, guide)
        self.assertIn(said, self.flat(doc("RULES.md")))

    def test_the_procedure_names_the_jobs_where_it_has_a_pin_moved_and_moved_back(self):
        """`bump adopt` and `bump undo` look for them and refuse, so the driver knows what to wait for."""
        moving = self.flat(self.moving())
        self.assertIn("Both `adopt` and `undo` are refused while a batch, a series or a job of a campaign or a duel runs", moving)

    def test_no_document_says_the_pin_bump_is_not_built(self):
        banned = ("a pin bump is plan 5b's engines work", "plan 5b's pin bump", "pin bump is plan 5b's", "automated pin bump", "pin bump (overgear's plan 5b)",
                  "until plan 5b's pin bump exists", "and names plan 5b", "as far as it is built", "pin bump would bring", "So far `new` makes")
        for name in every() + ["../../docs/agent-guide.md", "../../.claude/skills/overgear/SKILL.md"]:
            told = self.flat(slurp(os.path.join(DOCS, name)))
            for words in banned:
                self.assertNotIn(words, told, name)


class PatchCountsTest(unittest.TestCase):
    """The program adds a patch to an engine by itself (`bump new --carry`): a sentence that counts the patches would be false from then on, and no one reads it again."""

    NUMBER = ("(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
              "(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:-[a-z]+)?|[1-9][0-9]*)")
    # A number before `patch` or `patches`, with one word at most between them (`2048 since patch 0005` counts nothing). A version, a commit or a patch's own name is no count.
    COUNTS = re.compile(r"(?<![\w.#/-])" + NUMBER + r"\s+(?:(?!since\b)[A-Za-z][\w'.-]*\s+)?patch(?:es)?\b", re.I)
    # The lines that may hold one, by some of their words: they say what was measured, or how things were on a day, and stay true.
    TRUE_FOR_GOOD = {
        "scripts/build-strata-q4.sh": ("(firemine's four patches for them were dropped)", "Against v0.2.26 with its five patches, on the Q8"),
        "scripts/build-strata.sh": ("with firemine's four Inkling patches ported",),
    }

    @staticmethod
    def text(path: str) -> str:
        """The words of a document, or of the comments of a script, on one line."""
        lines = slurp(path).splitlines()
        if path.endswith(".sh"):
            lines = [found.group(1) if (found := re.search(r"(?:^|\s)#(.*)", line)) else "." for line in lines]  # a line of code ends a sentence
        return " ".join(" ".join(lines).split())

    def test_no_text_counts_the_patches_of_an_engine(self):
        files = [os.path.join(REPO, name) for name in ("README.md", "docs/multi-engine.md", "docs/agent-guide.md", "docs/optimizations.md")]
        files += sorted(glob.glob(os.path.join(REPO, "scripts", "*-patches", "README.md"))) + sorted(glob.glob(os.path.join(REPO, "scripts", "build-*.sh")))
        self.assertGreater(len(files), 12)
        self.assertLessEqual(set(self.TRUE_FOR_GOOD), {os.path.relpath(path, REPO) for path in files})
        for path in files:
            name, text = os.path.relpath(path, REPO), self.text(path)
            for words in self.TRUE_FOR_GOOD.get(name, ()):
                with self.subTest(file=name, words=words):
                    self.assertEqual(text.count(words), 1, "the list of this test names words that the text does not have (once)")
                    self.assertRegex(words, self.COUNTS)
                text = text.replace(words, " ")
            for found in self.COUNTS.finditer(text):
                with self.subTest(file=name):
                    self.fail(f"it counts the patches of an engine: name their folder instead: ...{text[max(0, found.start() - 60):found.end() + 40]}...")

    def test_what_a_count_is(self):
        for words in ("with the 45 patches of", "There are four patches", "the one patch of", "firemine's four Inkling patches", "thirty-eight patches", "One patch: the"):
            self.assertRegex(words, self.COUNTS)
        for words in ("the v0.2.26 patch", "ComfyUI-0004 patch", "2048 since patch 0005", "patch 0035 for", "applies no patch", "the patches of `scripts/llama-patches`", "0004 patch", "301/301 | patch"):
            self.assertNotRegex(words, self.COUNTS)


class EngineFoldersDocsTest(unittest.TestCase):
    """The two folders of an engine (scripts/build-place.sh): what a reader must know before he goes back, builds a test in an engine or starts a program by hand."""

    @staticmethod
    def flat(*path: str) -> str:
        return " ".join(re.sub(r"(?m)^#", "", slurp(os.path.join(REPO, *path))).replace("`", "").split())

    def test_whatever_tells_of_back_says_where_it_leads_after_a_build_at_the_same_pin(self):
        for path in (("docs", "multi-engine.md"), ("engines", "README.md"), *(("scripts", "build-%s.sh" % name) for name in ("llama", "llama-next", "llama-fm", "strata", "strata-q4", "strata-nemochonk"))):
            with self.subTest(path=path):
                self.assertIn("a second --back to the newer one again", self.flat(*path))

    def test_a_program_that_is_built_in_an_engine_by_hand_closes_the_way_back_to_it(self):
        self.assertIn("When the way back matters build them in a tree build instead (scripts/build-strata.sh --tree ~/.cache/firemine/strata --out <directory> --tests)", self.flat("engines", "README.md"))


class CodeJobDocsTest(unittest.TestCase):
    """The documents of plan 3 (code jobs, variants, batches and exams) say what the code does."""

    def test_the_docs_say_that_make_refuses_llama_hip_for_now(self):
        told = section("REFERENCE.md", "overgear scout")
        self.assertIn("refuses", told[told.index("`llama-hip`") - 200:told.index("`llama-hip`") + 400])

    def test_the_docs_say_what_differs_proves_and_what_it_does_not(self):
        for words in ("`differs`", "the build changed", "hunks"):
            self.assertIn(words, reference_section("check"))
        self.assertIn("`applied_diff_sha256`", reference_section("check"))  # what carries the rest
        entry = item("REFERENCE.md", "`applied_diff_sha256`")
        self.assertIn("fails with `no change`, unless the machine ended the build or the checks of that very diff", entry)

    def test_the_docs_say_what_the_precheck_runs_on_the_base(self):
        """Every check of a job is tried on the unchanged base: a took-effect check fails there (with its `base_exit`), every other passes there, once per build of the base."""
        named = checks.validate({"name": "proof", "argv": ["true"], "took_effect": True, "base_exit": 3})
        for key in named:
            self.assertIn("`%s`" % key, reference_section("check"))
        for name, words in (("REFERENCE.md", ("no check can pass: ", "`PRECHECK.json`", "`base_exit`", "`overgear.batch._Run.precheck`")),
                            ("RULES.md", ("every other check passes there", "`base_exit`", "`PRECHECK.json`", "no check can pass: ")),
                            ("PITFALLS.md", ("`base_exit`", "`ROCM_PATH`", "`gr_parity`", "`overgear.batch._Run.base_problem`")),
                            ("procedure/code-jobs.md", ("every other check must pass",)),
                            ("MODES.md", ("every other check must pass", "must pass there"))):
            text = flat(doc(name))
            for each in words:
                with self.subTest(name=name, words=each):
                    self.assertIn(each, text)

    def test_a_check_is_documented_with_every_placeholder_it_fills(self):
        told = reference_section("check")
        for placeholder in ("{tree}", "{build}", "{bin}", "{base_bin}", "{base_tree}", "{diff}", "{kernels}", "{model:<id>}", "{repo}", "{vulkan_device}", "{out}"):
            self.assertIn("`%s`" % placeholder, told)
        for key in checks.KEYS:
            self.assertIn("`%s`" % key, told)  # every key of a check is explained

    def test_the_procedure_has_the_road_of_code_jobs_and_exams(self):
        text = flat(slurp(os.path.join(DOCS, "procedure/code-jobs.md")))
        for words in ("scripts/overgear code new", "scripts/overgear batch new", "scripts/overgear batch run",
                      "scripts/overgear batch wait", "scripts/overgear exams verify", "scripts/overgear exams run", "scripts/overgear exams report",
                      "scripts/overgear scout make", "OVERGEAR_DONE.md", "took-effect", "overgear/exams/", "rules/code-jobs.md", "MODES.md#the-drivers-of-a-code-job",
                      "code-jobs.md#files-of-a-code-job", "exams.md#exam-files", "mode 1"):
            self.assertIn(words, text)
        for kind in drivers.KINDS:
            self.assertIn("`%s`" % kind, text)

    def test_the_table_of_the_phases_has_each_of_them_and_its_file_in_their_order(self):
        rows = re.findall(r"^\| \[(\d+) (\w+)\]\((\S+)\) \| .+ \|$", slurp(os.path.join(DOCS, "README.md")), flags=re.M)
        self.assertEqual(rows, [(str(number), phase, "procedure/%02d-%s.md" % (number, phase)) for number, phase in enumerate(campaign.PHASES, 1)])

    def test_the_documents_say_what_the_sessions_do(self):
        """The reviewed claims: a headless session is started in two places, a session may (not must) write the done file, `Read`, `Grep` and `Glob` are
        confined to its job (no bare one, no `Write` rule: Claude Code applies `Edit` rules), and `git` is denied."""
        self.assertIn("a headless Claude Code session in two places", flat(doc("MODES.md")))
        self.assertIn("deletes only its own working directories", flat(doc("RULES.md")))
        rules = flat(slurp(os.path.join(DOCS, "rules/code-jobs.md")))
        for words in ("may write one file beside it", "`Read` is confined to the job's directory", "there is no bare `Read`, `Glob` or `Grep`",
                      "`Grep(//<job>/**)`", "There is no `Write` rule", "every `git` command (`Bash(git:*)`)", "one attempt for each exam with `--driver claude`", "(no AMD GPU for `{vulkan_device}`)", "which is not the `sha256` of a variant that built both"):
            self.assertIn(words, rules)
        for name in ("RULES.md", "PITFALLS.md", "PROCEDURE.md", "REFERENCE.md"):
            told = flat(doc(name))
            self.assertNotIn("pre-approved without a path", told, name)
            self.assertNotIn("covered by the working directory", told, name)  # no search rule would leave the session unable to search its tree
        self.assertNotIn("`Edit` and `Write` of the tree's `.git`", " ".join((doc("RULES.md") + doc("REFERENCE.md") + doc("PITFALLS.md")).split()))
        road = flat(slurp(os.path.join(DOCS, "procedure/code-jobs.md")))
        for words in ("(`vulkan` or `hip`: required for `llama`, `llama-next` and `llama-fm`, refused for the others)", "may write `OVERGEAR_DONE.md`", "`Read`s only its job's directory"):
            self.assertIn(words, road)

    def test_mode_1_is_the_target_in_modes(self):
        self.assertIn("Mode 1 (the target)", flat(doc("MODES.md")))

    def test_the_rules_of_a_code_job_name_their_enforcers_and_give_the_numbers_of_the_code(self):
        text = flat(slurp(os.path.join(DOCS, "rules/code-jobs.md")))
        rules_ = [each for each in items("rules/code-jobs.md") if not each.startswith("Enforced by: ")]
        self.assertGreaterEqual(len(rules_), 12)
        for rule in rules_:
            self.assertRegex(rule, r" - Enforced by: `(?:overgear|firemine|engines)[./][\w./-]+`", "a rule of a code job with nothing that enforces it: " + rule[:80])
        for fact in ("%d attempts" % drivers.ATTEMPTS, "%d turns" % drivers.MAX_TURNS["port"], "%d turns" % drivers.MAX_TURNS["patch"],
                     "%d s" % code.SESSION_TIMEOUT_S, "%d s" % code.BUILD_TIMEOUT_S, "OVERGEAR_DONE.md", "scripts/overgear code build",
                     "scripts/overgear code diff", "--permission-mode=dontAsk", "--disallowedTools", batch.BRAIN_LOADED):
            self.assertIn(fact, text)

    def test_the_rules_name_every_file_that_a_change_to_firemine_itself_may_not_touch(self):
        row = item("RULES.md", "A change to firemine itself ")
        for what, names in codejudge.FROZEN_OWN.items():
            self.assertIn("%s (%s)" % (what, ", ".join("`%s`" % name for name in names)), row)

    def test_the_driver_table_of_modes_is_the_one_the_code_reads(self):
        told = flat(section("MODES.md", "The drivers of a code job"))
        for words in ('config["overgear"]["drivers"]', '"claude_model"', '"claude_attempts"', "claude_code.model", "overgear.drivers.brain",
                      'config["overgear"]["brain_options"]', "overgear.drivers.brain_options", 'config["overgear"]["local_models"]', "overgear.drivers.startable",
                      "overgear.drivers.local_models",
                      json.dumps(list(drivers.DEFAULT_ORDER)), "%d attempts" % drivers.DEFAULT_CLAUDE_ATTEMPTS,
                      "%d attempts" % drivers.ATTEMPTS, "no brain: set claude_code.model", "--no-skip-permissions"):
            self.assertIn(words, told)
        self.assertIn(batch.BRAIN_LOADED, flat(section("MODES.md", "A batch alternates brain turns and GPU turns")))

    def test_the_example_configuration_of_modes_is_accepted_by_the_code(self):
        told = section("MODES.md", "The drivers of a code job")
        blocks = [block for block in re.findall(r"^```json\n(.*?)^```", told, flags=re.S | re.M)]
        self.assertEqual(len(blocks), 1)
        config = json.loads(blocks[0])
        self.assertEqual(set(config), {"claude_code", "overgear"})
        self.assertEqual(set(config["overgear"]), {"local_models", "window", "brain_options"})  # the second driver is no part of what a reader copies
        self.assertLessEqual(set(config["overgear"]["local_models"]), set(drivers.KINDS))
        for kind in drivers.KINDS:
            self.assertEqual(drivers.order(kind, config), ["local"])
        self.assertEqual(batch.window(config), (datetime.time(22, 0), datetime.time(7, 0)))  # the example's window is one the code accepts, across midnight
        self.assertEqual(drivers.brain_options(config), {"drafter": "dflash2"})  # and its brain options are an object, which is all overgear asks of them

    def test_the_brain_options_are_documented_where_the_code_acts_on_them(self):
        told = flat(section("MODES.md", "The drivers of a code job"))
        for words in ('`config["overgear"]["brain_options"]`', "POST /api/engine/start", "the launcher's own choice", "`overgear.drivers.brain_options`",
                      "Only a batch uses them"):
            self.assertIn(words, told)
        brain_turn = flat(section("MODES.md", "A batch alternates brain turns and GPU turns"))
        for words in ("stops no engine that it did not start", "`brain_options` were not applied"):
            self.assertIn(words, brain_turn)
        giving_back = flat(section("MODES.md", "Give the GPU back: pause, resume and the window"))
        self.assertIn("waits for the next window", giving_back)
        reference = flat(section("REFERENCE.md", "overgear batch"))
        for words in ("`overgear.launcher.start_model`", "`overgear.launcher.stop_engine`", "`overgear.launcher.LOAD_POLL_S` (%g s)" % launcher.LOAD_POLL_S,
                      "`overgear.launcher.STOP_WAIT_S` (%g s)" % launcher.STOP_WAIT_S, "`overgear.launcher.BUSY_CODES`", "`engine_busy`", "`bad_options`",
                      "`overgear.batch._Run.release_brain`", "`overgear.batch._Run.wait_for_window`", "`brain_options` were not applied",
                      "The runner stops no engine that it did not start"):
            self.assertIn(words, reference)

    def test_the_section_on_pausing_gives_the_numbers_and_names_of_the_code(self):
        told = flat(section("MODES.md", "Give the GPU back: pause, resume and the window"))
        for words in ("batch pause <id>", "batch resume <id>", "`PAUSE`", "`overgear.batch.PAUSE_POLL_S` (%d s)" % batch.PAUSE_POLL_S,
                      "`overgear.batch.WINDOW_POLL_S` (%d s)" % batch.WINDOW_POLL_S, "`overgear.batch.PAUSED_CODE` (%d)" % batch.PAUSED_CODE,
                      "`waiting_s`", "does not count against its driver", 'config["overgear"]["window"]'):
            self.assertIn(words, told)
        self.assertIn('`config["overgear"]["window"]`', flat(section("MODES.md", "The drivers of a code job")))
        rules_ = flat(slurp(os.path.join(DOCS, "rules/code-jobs.md")))
        for words in ("`overgear.batch.PAUSE_POLL_S` (%d s)" % batch.PAUSE_POLL_S, "a paused one does not", "`overgear.batch._Run.watch`", "`overgear.code.attempt`"):
            self.assertIn(words, rules_)

    def test_the_research_night_is_told_in_its_road_and_modes_the_skill_and_the_agent_guide_lead_to_it(self):
        """The road gives the night's commands, and mode 1, the skill and the guide send their reader to it; the window's end cuts a session."""
        night = flat(slurp(os.path.join(DOCS, "procedure/night.md")))
        for words in ("scripts/overgear scout <family>", "scripts/overgear scout make <sN> --model <id>", "scripts/overgear families <slug> --make", "scripts/overgear batch run <id>",
                      "batch pause <id>", "batch resume <id>", 'config["overgear"]["window"]', 'config["overgear"]["brain_options"]', "scripts/overgear workload freeze",
                      "scripts/overgear code diff <id>", "a pin bump brings them", "MODES.md#give-the-gpu-back-pause-resume-and-the-window",
                      "A night with no Claude is made with `--driver local` on `scout make` and on `families <slug> --make`"):
            self.assertIn(words, night)
        modes, mode_1 = flat(doc("MODES.md")), flat(section("MODES.md", "Mode 1: the local model drives alone"))
        for words in ("**A research night.**", "scripts/overgear scout <family>", "scripts/overgear families <slug> --make", "scripts/overgear batch pause <id>", "procedure/night.md"):
            self.assertIn(words, mode_1)
        for words in ("No session starts with less than `overgear.batch.MIN_SESSION_S` (5 minutes) left of the window", "is cut at the end and recorded `paused`",
                      "a window should end well after the last session can finish"):
            self.assertIn(words, modes)
        skill = " ".join(slurp(SKILL).split())
        for words in ("research night", "scripts/overgear scout <family>", "scripts/overgear scout make", "scripts/overgear families <slug>", "scripts/overgear batch run <id>",
                      "`--driver local` for a night with no Claude"):
            self.assertIn(words, skill)
        guide = " ".join(slurp(os.path.join(REPO, "docs", "agent-guide.md")).split())
        for words in ("scripts/overgear scout <family>", "overgear/docs/procedure/night.md"):
            self.assertIn(words, guide)
        self.assertIn("scripts/overgear bump new <family>", night)  # the merges the scout lists are what a bump brings

    def test_the_skill_and_multi_engine_point_to_the_documents(self):
        body = slurp(SKILL)
        self.assertIn("overgear/docs/README.md", body)
        self.assertIn("overgear/docs/procedure/code-jobs.md", body)
        text = slurp(os.path.join(REPO, "docs", "multi-engine.md"))
        linked = re.findall(r"\[overgear's local driver\]\((\.\./overgear/docs/MODES\.md#[\w-]+)\)", text)
        self.assertGreater(len(linked), 0)
        self.assertEqual(text.count("overgear's local driver"), len(linked))
        for target in linked:
            self.assertIn(target.partition("#")[2], anchors(os.path.join(DOCS, "MODES.md")))

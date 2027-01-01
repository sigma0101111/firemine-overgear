"""overgear.enginetable: the engines, described once. These tests are the list of what a new engine needs: each one says what is missing."""

import json
import os
import re
import unittest

from firemine import config as firemine_config
from firemine import engines
from overgear import adaptercheck, arms, bumpfile, campaign, enginetable, families, flags, kernel, knobs, logs, numerics, profile, scout, trees, variants

NOT_OF_LANGUAGE = {"comfyui", "sdcpp"}


class TableTest(unittest.TestCase):
    def test_every_engine_of_the_launcher_is_here_and_no_other(self):
        launchers = set(engines.from_config(firemine_config.defaults())) - NOT_OF_LANGUAGE
        self.assertEqual(launchers, set(enginetable.ENGINES))
        self.assertEqual({engine.name: engine.backend for engine in enginetable.ENGINES.values() if engine.backend}, engines.FLAVOURS)

    def test_every_family_has_its_script_its_patches_and_an_engine(self):
        for family in enginetable.FAMILIES.values():
            with self.subTest(family.name):
                self.assertTrue(os.access(os.path.join(trees.SCRIPTS, family.script), os.X_OK))
                self.assertTrue(os.path.isdir(os.path.join(trees.SCRIPTS, family.patches)))
                self.assertRegex(trees.pin(family.name), r"^[0-9a-f]{40}$")
                self.assertTrue(enginetable.of_family(family.name))
                self.assertIn(family.server, (enginetable.LLAMA, enginetable.STRATA))
                self.assertIn(family.moves, (enginetable.BY_BUMP, enginetable.NEVER, enginetable.BY_REVIEW))
                re.compile(family.release)

    def test_the_table_of_a_familys_patches_is_where_it_says(self):
        for family in enginetable.FAMILIES.values():
            with self.subTest(family.name):
                document, heading = family.patch_table or (os.path.join("scripts", family.patches, "README.md"), None)
                with open(os.path.join(trees.REPO_ROOT, document), encoding="utf-8") as stream:
                    self.assertTrue(heading is None or heading in stream.read().splitlines())

    def test_every_engine_has_what_its_server_needs(self):
        for name, engine in enginetable.ENGINES.items():
            with self.subTest(name):
                server = enginetable.FAMILIES[engine.family].server
                self.assertEqual((engine.name, bool(engine.backend), bool(engine.exe)), (name, server == enginetable.LLAMA, server == enginetable.STRATA))
                self.assertIn(engine.experiments, (None, *families.SECTIONS))
                self.assertEqual((logs.family(name), scout.engine_family(name), variants._family_of(name)), (server, engine.family, (engine.family, engine.backend)))
                self.assertIsNotNone(arms.config_path(name))
                self.assertFalse(set(engine.switches) - set(arms.ENGINE_FILE_FLAGS))

    def test_every_python_environment_is_made_by_the_script_of_its_family(self):
        """The server of a Strata engine runs in one, which two families can share: the launcher's configuration says which, and `--python` of the script of its family makes it again."""
        config = firemine_config.defaults()
        for name, engine in enginetable.ENGINES.items():
            with self.subTest(name):
                family = enginetable.FAMILIES[engine.family]
                self.assertEqual(family.environment is not None, family.server == enginetable.STRATA)
                if family.environment:
                    made = enginetable.FAMILIES[family.environment]
                    self.assertEqual(config[name.replace("-", "_")]["python"], config[made.name.replace("-", "_")]["python"])
                    self.assertTrue(made.requirements)
                    with open(os.path.join(trees.SCRIPTS, made.script), encoding="utf-8") as stream:
                        self.assertRegex(stream.read(), r"(?m)^\s*--python\)")

    def test_a_table_of_another_module_names_no_engine_that_is_not_here(self):
        for what, names in (("knobs", knobs.ADAPTERS), ("loggers", profile.COMPANIONS), ("notes of loggers", profile.SPEED_NOTES), ("arguments", flags._ARGV), ("own numerics", numerics.OWN_CHECK),
                            ("strata numerics", [numerics.STRATA_ENGINE]), ("own commands", [own[0] for own in campaign.OWN_COMMAND_LINES.values()]), ("options of an arm", arms.ISOLATION_OPTIONS),
                            ("findings", self.findings())):
            self.assertEqual([name for name in names if name not in enginetable.ENGINES], [], what)
        for what, names in (("kernel bench", kernel.ENGINE_BENCH), ("bump", bumpfile.TAG_PATTERNS), ("adapter check", adaptercheck.FAMILIES), ("trees", trees.FAMILIES)):
            self.assertEqual([name for name in names if name not in enginetable.FAMILIES], [], what)

    def findings(self) -> list[str]:
        directory = os.path.join(trees.REPO_ROOT, "overgear", "findings")
        found = []
        for name in os.listdir(directory):
            with open(os.path.join(directory, name), encoding="utf-8") as stream:
                found.append(json.load(stream).get("engine"))
        return [name for name in found if name not in (None, "plain")]  # `plain.json` is of an engine that has no table of its own


if __name__ == "__main__":
    unittest.main()

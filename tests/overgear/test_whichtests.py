"""overgear.whichtests: which test modules a change can break. The repository of these tests is a small one in a temporary directory; no test of firemine is run."""

import contextlib
import io
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from overgear import trees, whichtests

FILES = {
    "firemine/__init__.py": "", "overgear/__init__.py": "", "tests/__init__.py": "", "tests/overgear/__init__.py": "", "tests/launcher/__init__.py": "",
    "overgear/low.py": '"""Low."""\nimport os\nLIMIT = 3\n\n\ndef half(number):\n    """Half of it."""\n    return number / 2\n\n\ndef third(number):\n    return os.path.join(number)\n',
    "overgear/shop.py": "from overgear import low\n\n\nclass Shop:\n    NAME = 'shop'\n\n    def __init__(self):\n        self.open = True\n\n    def price(self):\n        return self._round(low.half(3))\n\n    def _round(self, number):\n"
                        "        return number\n\n    def sign(self):\n        return self.NAME\n\n    def read(self):\n        return 1\n\n\ndef limit():\n    from overgear.low import LIMIT\n    return LIMIT\n",
    "overgear/far.py": "import overgear.shop as store\n\n\ndef total(shop):\n    return shop.price()\n\n\ndef made():\n    return store.Shop()\n",
    "overgear/table.py": "import json\n\nPLACE = 'goods.json'\n\n\ndef goods():\n    return json.loads(PLACE)\n",
    "overgear/goods.json": "{}\n", "docs/guide.md": "words\n", "scripts/build.sh": "PIN=1\n",
    "tests/overgear/test_low.py": "from overgear import low\n\n\ndef test():\n    low.third('a')\n",
    "tests/overgear/test_shop.py": "from overgear import shop\n\n\nclass Base:\n    def setUp(self):\n        self.shop = shop.Shop()\n\n\nclass SignTest(Base):\n    def test(self):\n        self.shop.sign()\n",
    "tests/overgear/test_far.py": "from overgear import far\n\n\ndef test():\n    far.total(None)\n",
    "tests/overgear/test_patch.py": "from unittest import mock\n\nfrom overgear import shop\n\n\ndef test():\n    mock.patch.object(shop, 'limit')\n",
    "tests/overgear/test_table.py": "from overgear import table\n\n\ndef test():\n    table.goods()\n",
    "tests/overgear/test_build.py": "SCRIPT = 'scripts/build.sh'\n",
    "tests/overgear/test_reads.py": "def test(stream):\n    stream.read()\n",
    "tests/overgear/test_docs.py": "", "tests/launcher/test_gui.py": "",
}


class WhichTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.tree = os.path.realpath(held.name)
        for path, text in FILES.items():
            self.write(path, text)
        self.git("init", "-q", "-b", "master")
        self.git("add", "-A")
        self.git("commit", "-qm", "all of it")

    def git(self, *words: str) -> str:
        return subprocess.run(["git", "-C", self.tree, "-c", "user.name=t", "-c", "user.email=t@localhost", *words], check=True, capture_output=True, text=True).stdout.strip()

    def write(self, path: str, text: str) -> None:
        os.makedirs(os.path.dirname(os.path.join(self.tree, path)), exist_ok=True)
        with open(os.path.join(self.tree, path), "w", encoding="utf-8") as stream:
            stream.write(text)

    def change(self, path: str, old: str, new: str) -> None:
        self.assertIn(old, FILES[path])
        self.write(path, FILES[path].replace(old, new))

    def chosen(self) -> list[str]:
        base = whichtests.base_of(self.tree, None)
        with mock.patch.object(whichtests, "MOST", 1.0):
            modules, why = whichtests.choose(self.tree, base, whichtests.changed_files(self.tree, base))
        self.assertIsNone(why)
        return [module.rpartition(".")[2] for module in modules]

    def test_a_change_goes_up_to_the_tests_by_the_names(self):
        """`half` is used by `Shop.price`, that by `far.total`, that by its test; the test named for the changed file is the first."""
        self.change("overgear/low.py", "number / 2", "number / 4")
        self.assertEqual(self.chosen(), ["test_low", "test_far"])

    def test_a_method_that_the_class_calls_and_a_value_of_the_class(self):
        self.change("overgear/shop.py", "        return number\n", "        return -number\n")
        self.assertEqual(self.chosen(), ["test_shop", "test_far"])
        self.change("overgear/shop.py", "return self.NAME", "return ''")
        self.assertEqual(self.chosen(), ["test_shop"])

    def test_a_name_that_any_value_can_have_counts_only_where_its_module_is_imported(self):
        self.change("overgear/shop.py", "        return 1\n", "        return 2\n")
        self.assertEqual(self.chosen(), ["test_shop"])  # and not `test_reads`, which reads a stream

    def test_the_making_of_a_class_reaches_who_makes_it_and_who_stands_on_that(self):
        self.change("overgear/shop.py", "self.open = True", "self.open = False")
        self.assertEqual(self.chosen(), ["test_shop"])

    def test_a_constant_that_a_function_imports_and_a_name_that_a_test_patches(self):
        self.change("overgear/low.py", "LIMIT = 3", "LIMIT = 4")
        self.assertEqual(self.chosen(), ["test_low", "test_patch"])

    def test_words_that_are_no_code_reach_only_the_test_of_the_file(self):
        self.change("overgear/low.py", "Half of it.", "The half.")
        self.assertEqual(self.chosen(), ["test_low"])

    def test_a_line_of_imports_changes_only_the_name_that_changed(self):
        self.write("overgear/shop.py", FILES["overgear/shop.py"].replace("from overgear import low\n", "from overgear import low, table\n"))
        self.assertEqual(self.chosen(), ["test_shop"])

    def test_a_command_is_called_by_its_word(self):
        self.write("overgear/cli.py", "def main(argv):\n    return argv\n")
        self.write("overgear/till.py", "from overgear import cli\n\n\ndef pay(args):\n    return 1\n\n\ndef register(subparsers):\n    cli.add_command(subparsers, 'pay', 'pay it', pay)\n")
        self.write("overgear/day.py", "from overgear import cli\n\n\ndef close(record):\n    record.get('pay')\n    cli.main(['pay', 'all'])\n")
        self.write("tests/overgear/test_till.py", "")
        self.write("tests/overgear/test_words.py", "from overgear import cli\n\n\ndef test():\n    cli.main(['pay'])\n")
        self.write("tests/overgear/test_helper.py", "def test(self):\n    self.command('pay', 'all')\n")
        self.write("tests/overgear/test_other.py", "def test(record):\n    record.get('pay')\n")
        self.write("tests/overgear/test_day.py", "from overgear import day\n\n\ndef test():\n    day.close({})\n")
        self.write("tests/overgear/test_again.py", "def test():\n    pass\n")
        self.git("add", "-A")
        self.git("commit", "-qm", "a command")
        with open(os.path.join(self.tree, "overgear/till.py"), encoding="utf-8") as stream:
            self.write("overgear/till.py", stream.read().replace("return 1", "return 2"))
        self.assertEqual(sorted(self.chosen()), ["test_again", "test_helper", "test_till", "test_words"])  # `test_again`: a whole installation, which runs what the source starts

    def test_what_is_called_by_a_name_that_is_put_together(self):
        whole = ("import threading\n\n\nclass Steps:\n    def go(self, name):\n        return getattr(self, '_' + name)()\n\n    def _wash(self):\n        return 1\n\n\nclass Watch(threading.Thread):\n"
                 "    def run(self):\n        self.seen = 1\n\n\nSteps.TABLE = {'a': 1}\n")
        self.write("overgear/steps.py", whole)
        self.write("tests/overgear/test_steps.py", "")
        for name, line in (("go", "steps.Steps().go('wash')"), ("watch", "steps.Watch().start()"), ("table", "steps.Steps().TABLE")):
            self.write("tests/overgear/test_%s.py" % name, "from overgear import steps\n\n\ndef test():\n    %s\n" % line)
        self.git("add", "-A")
        self.git("commit", "-qm", "steps")
        for old, new, test in (("return 1", "return 2", "test_go"), ("self.seen = 1", "self.seen = 2", "test_watch"), ("{'a': 1}", "{'a': 2}", "test_table")):
            with self.subTest(old):
                self.write("overgear/steps.py", whole.replace(old, new))
                self.assertEqual(sorted(self.chosen()), sorted([test, "test_steps"]))

    def test_a_file_that_is_no_python(self):
        self.write("overgear/goods.json", "{\"a\": 1}\n")
        self.assertEqual(self.chosen(), ["test_table"])
        self.write("docs/guide.md", "other words\n")
        self.write("scripts/build.sh", "PIN=2\n")
        self.assertEqual(self.chosen(), ["test_docs", "test_build", "test_table"])

    def test_a_new_module_and_one_that_goes_are_told_to_the_documents(self):
        self.write("overgear/fresh.py", "X = 1\n")
        self.assertEqual(self.chosen(), ["test_docs"])
        os.remove(os.path.join(self.tree, "overgear/fresh.py"))
        os.remove(os.path.join(self.tree, "overgear/table.py"))
        self.assertEqual(sorted(self.chosen()), ["test_docs", "test_table"])

    def test_the_base_is_what_the_main_checkout_is_at(self):
        """A worktree has all of its commits and what is not saved; the main checkout what is not committed."""
        beside = os.path.join(self.tree, "beside")
        self.git("worktree", "add", "-q", "-b", "work", beside)
        first, self.tree = self.git("rev-parse", "HEAD"), beside
        self.change("overgear/low.py", "number / 2", "number / 4")
        self.git("commit", "-qam", "a change")
        self.write("overgear/new.py", "")
        self.assertEqual(whichtests.base_of(self.tree, None), first)
        self.assertEqual(whichtests.changed_files(self.tree, first), ["overgear/low.py", "overgear/new.py"])

    # ---- the command

    def command(self, *words: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = whichtests.main([*words], self.tree)
        return code, out.getvalue()

    def test_the_command_runs_them_and_says_the_red_one(self):
        self.change("overgear/low.py", "number / 2", "number / 4")
        test = "import unittest\nfrom overgear import low\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertEqual(low.half(%d), 1)\n"
        self.write("tests/overgear/test_low.py", test % 4)
        self.write("tests/overgear/test_far.py", test % 5)
        with mock.patch.object(whichtests, "MOST", 1.0):
            self.assertEqual(self.command("--list"), (0, "tests.overgear.test_far\ntests.overgear.test_low\n"))
            code, said = self.command()
        self.assertEqual(code, 1)
        self.assertRegex(said, r"(?s)tests.overgear.test_far +RED .*1.25 != 1")
        self.assertRegex(said, r"(?s)tests.overgear.test_low +ok .*\n2 modules, 2 tests, in \d+ s; the slowest: test_\w+ \d+ s, test_\w+ \d+ s\nred: tests.overgear.test_far\n$")

    def test_the_whole_suite_whatever_changed(self):
        for path in FILES:
            if path.startswith("tests/") and "/test_" in path:
                self.write(path, "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        self.assertIn('launcher', __file__)\n")
        code, said = self.command("--all", "launcher")
        self.assertEqual((code, said.splitlines()[-1]), (0, "all green"))
        self.assertRegex(said, r"^1 modules, 1 tests, in \d+ s; the slowest: test_gui \d+ s\n")  # a green one has no line of its own
        code, said = self.command("--all", "--jobs", "2")
        self.assertEqual((code, said.count(" RED "), "\n8 modules, 8 tests, in " in said, "tests.launcher" in said), (1, 8, True, False))

    def test_what_did_not_run_is_named(self):
        for path in FILES:
            if path.startswith("tests/") and "/test_" in path:
                self.write(path, "import unittest\n\n\nclass T(unittest.TestCase):\n    def test(self):\n        pass\n")
        self.write("tests/launcher/test_gui.py", "import unittest\n\n\nclass T(unittest.TestCase):\n    @classmethod\n    def setUpClass(cls):\n        raise unittest.SkipTest('no engine')\n\n    def test(self):\n        pass\n"
                                                 "\n\nclass Other(unittest.TestCase):\n    def test(self):\n        pass\n")
        code, said = self.command("--all", "launcher")
        self.assertEqual((code, said.splitlines()[1:]), (0, ["skipped, tests or whole classes: tests.launcher.test_gui (1)", "all green"]))
        self.assertNotIn("skipped", self.command("--all")[1])

    def test_when_only_the_whole_suite_is_enough_it_says_so_and_runs_nothing(self):
        self.write("tests/overgear/__init__.py", "X = 1\n")
        with mock.patch.object(whichtests, "run", side_effect=AssertionError("run")):
            code, said = self.command()
            self.assertEqual((code, "tests/overgear/__init__.py is under every test" in said), (3, True))
            self.write("tests/overgear/__init__.py", "")
            self.change("overgear/low.py", "number / 2", "number / 4")
            with mock.patch.object(whichtests, "MOST", 0.1):
                code, said = self.command("--list")
        self.assertEqual(code, 0)
        self.assertIn("the change reaches 2 of the 9 test modules", said)
        self.assertIn(whichtests.WHOLE % "overgear", said)

    def test_a_file_that_is_named_and_did_not_change_counts_whole(self):
        with mock.patch.object(whichtests, "MOST", 1.0):
            self.assertEqual(self.command("--list"), (0, "no test reads what changed (0 files)\n"))
            self.assertEqual(self.command("--list", os.path.join(self.tree, "overgear/table.py")), (0, "tests.overgear.test_table\n"))

    def test_what_stops_it(self):
        self.assertEqual(self.command(), (0, "no test reads what changed (0 files)\n"))
        self.write("overgear/low.py", "def half(:\n")
        code, said = self.command()
        self.assertEqual((code, "overgear/low.py" in said), (2, True))
        self.assertEqual(self.command("--base", "nothing")[0], 2)


class ThisRepositoryTest(unittest.TestCase):
    def test_what_every_test_stands_on_is_there(self):
        self.assertEqual([path for path in (*whichtests.EVERY_TEST, *(module.replace(".", "/") + ".py" for module in whichtests.WHOLE_INSTALLS)) if not os.path.isfile(os.path.join(trees.REPO_ROOT, path))], [])


if __name__ == "__main__":
    unittest.main()

"""`whichtests`: the test modules that a change can break, found in the source, and their run.

    python3 -m overgear.whichtests                 the change of this tree: what a worktree has and the main checkout has not, and in the main checkout what is not committed
    python3 -m overgear.whichtests overgear/kl.py  these files alone, one that did not change as if all of it had
    python3 -m overgear.whichtests --list          only say which modules
    python3 -m overgear.whichtests --all           the whole suite of overgear, eight modules together (`--all launcher`: the launcher's)

A module of overgear is reached from nearly every test when only the imports are followed, so the search goes by the names. The source is cut into units (`_units`: a function, a method, a constant, an import), a unit
is changed when its code is not that of the base (a comment or a docstring is no code), and what mentions the name of a changed unit is reached, and so on up to the tests (`reached`). A mention is `module.name`, the
name in the module that has it or that imports it, `.name` on a value for a method, and the name as a text in a test (`mock.patch.object(module, "name")`). A file that is no Python counts as changed for the units
that name it or its directory. The test module that is named for a changed file (`selfcheck.modules_of`) always runs.

What this cannot see: a call by a name made at run time, a file that a program of a script reads, and what a test asks of the machine. **The whole suite is still what a merge needs**, and the only thing that is
enough for a change of what every test stands on (`EVERY_TEST`) or that reaches `MOST` of the modules: it is said, with its command, and nothing is run.
"""

from __future__ import annotations

import argparse
import ast
import collections
import functools
import gc
import glob
import io
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

from overgear import selfcheck, trees

ROOTS = ("firemine", "overgear", "tests")
# What every test stands on, or how the tests are found: no choice of modules is enough for a change of one.
EVERY_TEST = ("tests/overgear/__init__.py", "tests/overgear/fast.py", "tests/overgear/ports.py", "tests/launcher/__init__.py", "overgear/__init__.py", "firemine/__init__.py")
# The tests of a whole installation, which run the real commands that the source starts, one after the other.
WHOLE_INSTALLS = ("tests.overgear.test_again", "tests.overgear.test_days")
MOST = 0.6
AT_ONCE = 4
WHOLE = "python3 -m overgear.whichtests --all %s"
# A change of one of these methods is a change of the class: nobody calls them by name.
_OF_THE_CLASS = ("setUp", "tearDown", "setUpClass", "tearDownClass")
_OF_ANY_VALUE = frozenset(name for kind in (str, bytes, list, dict, set, int, io.BufferedRandom, io.StringIO, subprocess.Popen, threading.Thread, argparse.ArgumentParser) for name in dir(kind))


@dataclass
class Unit:
    module: str
    name: str  # `f`, `C`, `C.m`, or the name that an import gives
    nodes: list[ast.AST]
    mentions: set[tuple[str | None, str]] = field(default_factory=set)  # (the module, the name), and (None, the name) for one on a value
    texts: set[str] = field(default_factory=set)


# ------------------------------------------------------------------ the source, cut into units

def _module_of(path: str) -> str:
    name = path[:-len(".py")].replace("/", ".")
    return name[:-len(".__init__")] if name.endswith(".__init__") else name


def _walk(*nodes: ast.AST) -> Iterator[ast.AST]:
    """`ast.walk` in a third of its time: the source has two million nodes."""
    todo = list(nodes)
    while todo:
        yield (node := todo.pop())
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                todo += [part for part in value if isinstance(part, ast.AST)]
            elif isinstance(value, ast.AST) and name != "ctx":
                todo.append(value)


def _code(unit: Unit) -> str:
    """The code of a unit, without its docstrings and its place in the file."""
    for node in _walk(*unit.nodes):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
            node.body = node.body[1:] or [ast.Pass()]
    return "\n".join(ast.dump(node) for node in unit.nodes)


def _cut(module: str, tree: ast.Module) -> Iterator[Unit]:
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield Unit(module, node.name, [node])
        elif isinstance(node, ast.ClassDef):
            thread = any("Thread" in ast.dump(base) for base in node.bases)  # `start` calls its `run`
            own = [part for part in node.body if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and not (part.name.startswith("__") or part.name in _OF_THE_CLASS or thread and part.name == "run")]
            yield from (Unit(module, "%s.%s" % (node.name, part.name), [part]) for part in own)
            values = [part for part in node.body if isinstance(part, (ast.Assign, ast.AnnAssign))]
            yield from (Unit(module, "%s.%s" % (node.name, name), [part]) for part in values for name in _bound(part))
            yield Unit(module, node.name, [ast.ClassDef(node.name, node.bases, node.keywords, [part for part in node.body if part not in own] or [ast.Pass()], node.decorator_list, [])])
        elif isinstance(node, (ast.Import, ast.ImportFrom)):  # a name of the line for itself: the others of the line did not change
            for name in node.names:
                alone = ast.Import([name]) if isinstance(node, ast.Import) else ast.ImportFrom(node.module, [name], node.level)
                yield Unit(module, name.asname or name.name.partition(".")[0], [alone])
        elif not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)):
            yield from (Unit(module, name, [node]) for name in dict.fromkeys(_bound(node)) or ["<module>"])


def _bound(node: ast.stmt) -> list[str]:
    """The names that a statement gives, without those that a comprehension has for itself."""
    inside = {inner for part in _walk(node) if isinstance(part, ast.comprehension) for inner in _walk(part.target)}
    names = [inner.id for inner in _walk(node) if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Store) and inner not in inside]
    return names + ["%s.%s" % (to.value.id, to.attr) for to in getattr(node, "targets", []) if isinstance(to, ast.Attribute) and isinstance(to.value, ast.Name)]  # `Reader.RULES = {...}` after the class


def _commands(unit: Unit) -> list[str]:
    """The commands that a `register` gives to `overgear.cli`."""
    calls = [node for node in _walk(*unit.nodes) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_command"] if unit.name == "register" else []
    return [call.args[1].value for call in calls if len(call.args) > 1 and isinstance(call.args[1], ast.Constant)]


def _own_names(unit: Unit) -> set[str]:
    """The names that are the unit's own: the arguments and the variables of a function."""
    if not isinstance(unit.nodes[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return set()
    return {node.arg if isinstance(node, ast.arg) else node.id for node in _walk(*unit.nodes) if isinstance(node, ast.arg) or isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}


class Source:
    """The Python of a tree: `units` by module, from texts by path (`{"overgear/kl.py": text}`). A file that does not parse is a `SyntaxError` with its path."""

    def __init__(self, texts: dict[str, str]):
        self.paths = {_module_of(path): path for path in texts}
        self.units = {_module_of(path): list(_cut(_module_of(path), ast.parse(text, path))) for path, text in texts.items()}
        self.imports: dict[str, dict[str, tuple[str, str | None]]] = {}  # what each name that an import gives stands for: (the module, None), or (the module, the name in it)
        seen = [(unit, node) for units in self.units.values() for unit in units for node in _walk(*unit.nodes) if isinstance(node, (ast.Attribute, ast.Name, ast.Constant, ast.Import, ast.ImportFrom, ast.List, ast.Call))]
        for unit, node in seen:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports.setdefault(unit.module, {}).update(self._given(unit.module, node))
        self.methods = {(unit.module, unit.name) for units in self.units.values() for unit in units if "." in unit.name}
        own = {id(unit): _own_names(unit) for units in self.units.values() for unit in units}
        self.commands = {word: unit.module for units in self.units.values() for unit in units for word in _commands(unit)}
        self.started: set[str] = set()  # the modules of the commands that the source itself starts
        for unit, node in seen:
            self._mention(unit, node, own[id(unit)])
        self.mentioned: dict[tuple[str | None, str], list[Unit]] = collections.defaultdict(list)
        given = {(unit.module, "%s.%s" % (unit.name.partition(".")[0], node.attr)) for unit, node in seen if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)}
        self.classes_with = collections.Counter(name.partition(".")[2] for module, name in self.methods | given if not module.startswith("tests."))
        for unit in (unit for units in self.units.values() for unit in units):
            for key in unit.mentions | (self._patched(unit) if unit.module.startswith("tests.") else set()):
                self.mentioned[key].append(unit)

    def _patched(self, unit: Unit) -> set[tuple[str, str]]:
        """What the texts of a test can name in the modules that its own imports: `mock.patch.object(module, "name")`."""
        known = {found for found in (self.named(unit.module, name) for name in self.imports.get(unit.module, {})) if found}
        return {(owner, text) for text in unit.texts if text.isidentifier() for owner in known}

    def mentioning(self, module: str, name: str) -> list[Unit]:
        """The units that mention a unit; no unit of the source mentions one of a test. A method is mentioned on a value of which nothing says the class: `.name` counts anywhere when one class alone of the
        source has such a name, else where its module is imported."""
        method = name.partition(".")[2]
        found = self.mentioned[module, name]
        if name == "register" and module in self.started:
            found = found + [unit for test in WHOLE_INSTALLS for unit in self.units.get(test, [])]
        if method:
            anywhere = self.classes_with[method] == 1 and method not in _OF_ANY_VALUE and not module.startswith("tests.")
            found = found + [unit for unit in self.mentioned[None, method] if anywhere or unit.module == module or module in self.known_to(unit.module)] + self.mentioned[module, method]
        return [unit for unit in found if unit.module.startswith("tests.")] if module.startswith("tests.") else found

    @functools.cache
    def known_to(self, module: str) -> frozenset[str]:
        """The modules of this source that a module imports, or takes a name from."""
        return frozenset(source if inner is None or "%s.%s" % (source, inner) not in self.paths else "%s.%s" % (source, inner) for source, inner in self.imports.get(module, {}).values())

    def _given(self, module: str, node: ast.Import | ast.ImportFrom) -> dict[str, tuple[str, str | None]]:
        if isinstance(node, ast.Import):
            return {name.asname or name.name.partition(".")[0]: (name.name if name.asname else name.name.partition(".")[0], None) for name in node.names}
        package = module.split(".") if self.paths[module].endswith("__init__.py") else module.split(".")[:-1]
        source = ".".join([*(package[:len(package) - node.level + 1] if node.level else []), *([node.module] if node.module else [])])
        return {name.asname or name.name: (source, name.name) for name in node.names}

    def named(self, module: str, name: str) -> str | None:
        """The module of this source that a name of `module` is, "" for a module of somebody else, None for what is no module."""
        source, inner = self.imports.get(module, {}).get(name, (None, None))
        if source is None:
            return None
        whole = "%s.%s" % (source, inner) if inner else source
        return whole if whole in self.paths else "" if source.partition(".")[0] not in ROOTS else None

    def _owner(self, module: str, node: ast.expr) -> str | None:
        """`named` for an expression: `bump`, `bump.adopt_phase`."""
        if isinstance(node, ast.Name):
            return self.named(module, node.id)
        if isinstance(node, ast.Attribute) and (owner := self._owner(module, node.value)) is not None:
            return self.named(owner, node.attr) if owner else ""
        return None

    def _mention(self, unit: Unit, node: ast.AST, own: set[str]) -> None:
        if isinstance(node, ast.Attribute):
            mine = "%s.%s" % (unit.name.partition(".")[0], node.attr)
            if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls") and (unit.module, mine) in self.methods:
                unit.mentions.add((unit.module, mine))
            elif isinstance(node.value, ast.Name) and node.value.id in own:
                unit.mentions.add((None, node.attr))
            elif (owner := self._owner(unit.module, node.value)) != "":
                unit.mentions.add((owner, node.attr))
        elif isinstance(node, ast.Name):
            if node.id not in own:
                unit.mentions.add((unit.module, node.id))
                source, inner = self.imports.get(unit.module, {}).get(node.id, (None, None))
                if inner:
                    unit.mentions.add((source, inner))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            unit.mentions |= {(source, inner) for source, inner in self._given(unit.module, node).values() if inner}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            unit.texts.add(node.value)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and isinstance(node.args[1], ast.BinOp) and isinstance(node.args[1].left, ast.Constant):
            on = node.args[0].func if isinstance(node.args[0], ast.Call) else node.args[0]  # `getattr(self, "_" + step)()`, `getattr(_Rules(...), "_" + phase)`: any method of that class that begins so
            begins = "%s.%s" % (unit.name.partition(".")[0] if isinstance(on, ast.Name) and on.id == "self" else getattr(on, "id", ""), node.args[1].left.value)
            unit.mentions |= {(module, name) for module, name in self.methods if module == unit.module and name.startswith(begins)}
        elif isinstance(node, (ast.List, ast.Call)) and getattr(getattr(node, "func", None), "attr", "") not in _OF_ANY_VALUE:
            first = (node.args if isinstance(node, ast.Call) else node.elts)[:1]  # `cli.main(["bump", "new"])`, `self.command("bump", "new")`: `cli` finds the function by the word
            if first and isinstance(first[0], ast.Constant) and first[0].value in self.commands:
                if unit.module.startswith("tests."):
                    unit.mentions.add((self.commands[first[0].value], "register"))
                elif isinstance(node, ast.List):
                    self.started.add(self.commands[first[0].value])


# ------------------------------------------------------------------ what a change reaches

def changed_units(new: dict[str, str], old: dict[str, str]) -> set[tuple[str, str]]:
    """(module, name) of the units whose code differs in two versions of the same files (their texts by path), or that one alone has."""
    def codes(texts: dict[str, str]) -> dict:
        found: dict = collections.defaultdict(list)
        for unit in (unit for path, text in texts.items() for unit in _cut(_module_of(path), ast.parse(text, path))):
            found[unit.module, unit.name].append(_code(unit))
        return found
    before, after = codes(old), codes(new)
    return {key for key in {*before, *after} if before.get(key) != after.get(key)}


def reached(source: Source, begin: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """These units, the units that mention one of them by its name, and the units that mention those, up to the tests: the nearest first."""
    found = dict.fromkeys(sorted(begin))
    todo = collections.deque(found)
    while todo:
        for unit in source.mentioning(*todo.popleft()):
            if (key := (unit.module, unit.name)) not in found:
                found[key] = None
                todo.append(key)
    return list(found)


def _naming(source: Source, path: str) -> set[tuple[str, str]]:
    """The units that name a file that is no Python, or the directory it is in. A document, a build script and a patch are named in the source by the sentences that it prints and by its table of engines: of those
    only the tests that name one are taken."""
    folder, name = os.path.split(path)
    words = {os.path.basename(folder)} - {"", *ROOTS, "scripts", "docs", "fixtures"}
    alone = path.startswith(("scripts/", "docs/", "overgear/docs/"))
    return {(unit.module, unit.name) for units in source.units.values() for unit in units if (unit.module.startswith("tests.") or not alone) and any(text in words or name in text for text in unit.texts)}


# ------------------------------------------------------------------ the tree

def _read(tree: str) -> dict[str, str]:
    found = {}
    for path in (path for root in ROOTS for path in glob.glob(os.path.join(glob.escape(tree), root, "**", "*.py"), recursive=True)):
        with open(path, encoding="utf-8") as stream:
            found[os.path.relpath(path, tree)] = stream.read()
    return found


def base_of(tree: str, ref: str | None) -> str:
    """The commit where the work of the tree left `ref`, or left what the main checkout is at when it is None: in the main checkout itself that is its last commit."""
    main = ref or trees._git(trees._git(tree, "rev-parse", "--path-format=absolute", "--git-common-dir").strip(), "rev-parse", "HEAD").strip()
    return trees._git(tree, "merge-base", main, "HEAD").strip()


def changed_files(tree: str, base: str) -> list[str]:
    """What differs from the commit `base` in the tree as it is on the disk, the new files that git was not told of with it."""
    return sorted({*trees._git(tree, "diff", "--name-only", "--no-renames", "-z", base).split("\0"), *trees._git(tree, "ls-files", "--others", "--exclude-standard", "-z").split("\0")} - {""})


def choose(tree: str, base: str, paths: list[str], asked: bool = False) -> tuple[list[str], str | None]:
    """(the test modules that a change of `paths` since the commit `base` can break, those of the changed files first and then the nearest, why no choice is enough or None). `asked`: the paths are the ones that a person
    named, and a file that is as it was in the base counts as changed whole."""
    texts, before = _read(tree), {}
    ours = [path for path in paths if path.endswith(".py") and path.partition("/")[0] in ROOTS]
    for path in ours:
        done = trees._run(tree, "show", "%s:%s" % (base, path))
        if done.returncode == 0:
            before[path] = done.stdout
    told = any((path in texts) != (path in before) for path in ours if path.startswith("overgear/"))  # a module that is new, or gone
    if asked:
        before = {path: text for path, text in before.items() if text != texts.get(path)}
    source, begin = Source(texts), changed_units({path: texts[path] for path in ours if path in texts}, before)
    for path in (path for path in paths if not path.endswith(".py")):
        begin |= _naming(source, path)
    every = selfcheck.all_modules(tree)
    named = selfcheck.modules_of(paths, tree)
    if told:
        named.append("tests.overgear.test_docs")  # it holds the documents to the list of the modules
    chosen = dict.fromkeys([*named, *(module for module, _ in reached(source, begin))])
    found = [module for module in chosen if module in every]
    shared = [path for path in paths if path in EVERY_TEST]
    if shared:
        return found, "%s is under every test" % ", ".join(shared)
    return found, "the change reaches %d of the %d test modules" % (len(found), len(every)) if len(found) > MOST * len(every) else None


# ------------------------------------------------------------------ the run

def _one(tree: str, module: str) -> tuple[str, int, float, str]:
    begun = time.monotonic()
    done = subprocess.run(["nice", "-n", "15", sys.executable, "-m", "unittest", module], cwd=tree, capture_output=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    return module, done.returncode, time.monotonic() - begun, done.stdout + done.stderr


def run(tree: str, modules: list[str], at_once: int = AT_ONCE, whole: bool = False) -> int:
    """Each module in a process of its own, `at_once` together, the longest file first: a line for each as it ends (`whole`: for the red ones only), and all that a red one printed. 1 when one is red. A module that
    skipped tests, or a whole class (which counts as one), is named: "all green" says nothing of what did not run."""
    begun, red, skipped, times, tests = time.monotonic(), [], [], [], 0
    modules = sorted(modules, key=lambda module: os.path.getsize(os.path.join(tree, *module.split(".")) + ".py"), reverse=True)  # the one that takes longest must not begin last
    with ThreadPoolExecutor(at_once) as pool:
        for ended in as_completed(pool.submit(_one, tree, module) for module in modules):
            module, code, seconds, said = ended.result()
            times.append((seconds, module))
            tests += sum(int(number) for number in re.findall(r"(?m)^Ran (\d+) tests? in ", said))
            if skips := sum(int(number) for number in re.findall(r"(?m)^(?:OK|FAILED) \(.*\bskipped=(\d+)", said)):
                skipped.append("%s (%d)" % (module, skips))
            if code or not whole:
                print("%-45s %s %6.1f s" % (module, "RED " if code else "ok  ", seconds), flush=True)
            if code:
                red.append(module)
                print(said, flush=True)
    print("%d modules, %d tests, in %.0f s; the slowest: %s" % (len(modules), tests, time.monotonic() - begun, ", ".join("%s %.0f s" % (module.rpartition(".")[2], seconds) for seconds, module in sorted(times, reverse=True)[:3])))
    if skipped:
        print("skipped, tests or whole classes: %s" % ", ".join(sorted(skipped)))
    print("red: %s" % " ".join(sorted(red)) if red else "all green")
    return 1 if red else 0


def main(argv: list[str] | None = None, tree: str = trees.REPO_ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m overgear.whichtests", description="Run the test modules that a change can break.")
    parser.add_argument("paths", nargs="*", help="the changed files, from the root of the repository (default: all that differs from the base)")
    parser.add_argument("--base", help="the branch or the commit that the change is compared with (default: what the main checkout is at)")
    parser.add_argument("--list", action="store_true", help="say which modules and run nothing")
    parser.add_argument("--all", nargs="?", const="overgear", choices=selfcheck.SUITES, help="run the whole suite, whatever changed (default: overgear's)")
    parser.add_argument("--jobs", type=int, help="how many modules run together (default: %d, and %d with --all)" % (AT_ONCE, selfcheck.MODULES_AT_ONCE))
    args = parser.parse_args(argv)
    if args.all:
        return run(tree, selfcheck.all_modules(tree, (args.all,)), args.jobs or selfcheck.MODULES_AT_ONCE, whole=True)
    gc.disable()  # the two million nodes of the source stay until the end: the collector would walk them again and again, for half of the time
    try:
        base = base_of(tree, args.base)
        paths = [os.path.relpath(os.path.abspath(path), tree) for path in args.paths] or changed_files(tree, base)
        modules, why = choose(tree, base, paths, bool(args.paths))
    except SyntaxError as error:
        print("whichtests: %s does not parse: %s" % (error.filename, error), file=sys.stderr)
        return 2
    except (trees.TreeError, OSError) as error:
        print("whichtests: %s" % error, file=sys.stderr)
        return 2
    if why:
        print("Only the whole suite is enough: %s." % why)
        for suite in selfcheck.SUITES:
            if any(module.startswith("tests.%s." % suite) for module in modules):
                print("  " + WHOLE % suite)
        return 0 if args.list else 3
    if not modules:
        print("no test reads what changed (%d files)" % len(paths))
        return 0
    if args.list:
        print("\n".join(modules))
        return 0
    return run(tree, modules, args.jobs or AT_ONCE)


if __name__ == "__main__":
    sys.exit(main())

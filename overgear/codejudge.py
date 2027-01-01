"""What judges the change of a code job, before anything is built: the files of its diff, the lines of the judges that it may not edit (`_judge_edits`), and of a change to firemine itself
the files that it may not touch (`FROZEN_OWN`) and what it does to a test (`_python_edits`)."""

from __future__ import annotations

import ast
import collections
import contextlib
import os
import re

from overgear import paths, trees

# What judges a change is built from the session's own tree (`test-backend-ops`, the ctest programs of Strata, `ink_hip_test`), so a session could make a check pass by editing
# the check. These are the files of a tree that are such a judge, by family: a path matching one is one, and a diff may add lines to it (a new case, a new test program) and may
# not remove or change a line of code of it (`_judge_edits`). llama.cpp: its `tests/` and the CPU backend, which `test-backend-ops` compares the others with. Strata: any `tests/`
# directory and any source whose name says it is a parity program or a test. firemine: its `tests/` and any other test module.
_JUDGE_ALWAYS = (re.compile(r"(^|/)tests?/"),)
_JUDGE_OWN = (re.compile(r"(^|/)test_[^/]*\.py$"),)
_JUDGE_LLAMA = (re.compile(r"^ggml/src/ggml-cpu/"),)
_JUDGE_STRATA = (re.compile(r"(^|/)[^/]*_(parity|test)[^/]*\.(c|cc|cpp|cu|cuh|hip|h|hpp)$"),)
# The files that register what ctest runs, and what an added line there may not say: a test that is turned off or whose verdict is turned round.
_CMAKE_FILE = re.compile(r"(^|/)(CMakeLists\.txt|[^/]*\.cmake)$")
_CMAKE_REGISTERS = re.compile(r"\b(add_test|set_tests_properties|enable_testing)\s*\(")
_CMAKE_NEUTERS = re.compile(r"\b(DISABLED|WILL_FAIL|PASS_REGULAR_EXPRESSION|FAIL_REGULAR_EXPRESSION)\b")
# What an added line of an engine's judge file that already exists may not be, because it makes a judge pass without a line of it removed: a statement that ends a test early (`return`, `exit`,
# `abort`, `goto`, a skip) standing alone between two lines that were there (a function that is added whole has the same words in a run of added lines, and is no edit), an `#undef` of
# anything, and a `#define` of a name that the file defined already (a tolerance moved below its first definition). A comment is no line (`_is_code`).
_ENDS_TEST = re.compile(r"\b(return|exit|_exit|quick_exit|abort|goto|[sS]kipTest|GTEST_SKIP|SKIP|pytest\.skip|sys\.exit)\b|@(unittest|pytest\.mark)\.(skip|expectedFailure|xfail)")
_UNDEF, _DEFINE = re.compile(r"^\s*#\s*undef\s+(\w+)"), re.compile(r"^\s*#\s*define\s+(\w+)", re.MULTILINE)
# A Python file that judges firemine is read as Python reads it, before and after (`_python_edits`), because words and neighbours deceive there: `if not has_card():` and `self.skipTest("no card")` are two
# lines and turn a test off, and `self.assertEqual(result["exit"], 0)` stands alone and ends none. `_SCOPES` have a body of statements, `_NAMESPACES` names of their own. `_LEAVES` go out of a function, or of a
# round of its loop, before the end, and `_SKIPS` are unittest's words for a skip. `_GROWS` are the lists of a statement that an added line may make longer: its blocks, a list of values, the names of an import
# (and a table, `ast.Dict`); neither the arguments of a call nor the parts of a condition (`or True`) are.
_SCOPES = (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
_NAMESPACES = (*_SCOPES, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_LEAVES = (ast.Return, ast.Raise, ast.Yield, ast.YieldFrom, ast.Break, ast.Continue)
_SKIPS = ("skipTest", "SkipTest")
_GROWS = ("body", "orelse", "finalbody", "elts", "names")
# How many lines of a refusal's evidence the next task shows.
EVIDENCE_LINES = 8
# What a change to firemine itself may not touch at all, not even to add a line, by what it is. A session could close its clue where the clue is raised, pass its checks where they are run, or move a verdict or
# a guard on which every later campaign stands: a correction of these is a person's.
FROZEN_OWN = {
    "what raises a clue": ("overgear/clues.py", "overgear/clues/", "overgear/counters.py"),
    "what runs and judges the job": ("overgear/selfcheck.py", "overgear/code.py", "overgear/codejudge.py", "overgear/checks.py", "overgear/drivers.py", "overgear/trees.py", "overgear/variants.py", "overgear/batch.py",
                                     "overgear/jobs.py", "overgear/repeats.py", "overgear/review.py", "overgear/cluefix.py", "overgear/templates/", "firemine/supervisor.py"),
    "what these stand on": ("overgear/common.py", "overgear/fsio.py", "overgear/enginetable.py"),
    "the verdicts, what they are made from and the guards": (
        "overgear/stats.py", "overgear/rules.py", "overgear/gate.py", "overgear/confine.py", "overgear/powerlog.py", "overgear/series.py", "overgear/seriesresult.py", "overgear/arms.py", "overgear/logs.py", "overgear/answers.py", "overgear/workloads.py",
        "overgear/explore.py", "overgear/exact.py", "overgear/same.py", "overgear/kl.py", "overgear/numerics.py", "overgear/deep.py", "overgear/ref_tool/", "overgear/ncnumerics.py", "overgear/quality.py", "overgear/adopt.py",
        "overgear/prompts/"),
    "the judge of a written engine and what asks it": ("overgear/archjudge.py", "overgear/judge/", "overgear/archbrain.py", "overgear/archfile.py", "overgear/archs.py", "overgear/archtable.py", "overgear/archexam.py", "overgear/archexams/",
                                                       "overgear/upgradearch.py"),
    "the engines, the entry points and the records": ("scripts/", "overgear/recipes/", "overgear/exams/"),
    "the rules": ("AGENTS.md", ".claude/"),
}
# The same, with what takes the place of such a file: beside a module, the folder of its name, which Python imports instead; at the root of the repository, where Python looks for a module first, every name but
# those that the source is in; and in any folder a file that git (`.gitattributes`) or a session (`CLAUDE.md`) takes its rules from.
_FROZEN_PATH = re.compile("|".join((r"(?!README\.md\Z|(?:docs|engines|firemine|overgear|tests)/)", r"(?:.*/)?(?:\.|(?:AGENTS|CLAUDE)\.md\Z)",
                                    *(re.escape(name) if name.endswith("/") else re.escape(os.path.splitext(name)[0]) + "[./]" for names in FROZEN_OWN.values() for name in names))), re.DOTALL)


def _diff_files(text: str) -> list[dict]:
    """The files of a unified diff (`trees.diff`): `{"path", "old", "new", "deleted", "renamed", "binary", "added", "removed", "lines"}`, the lines of the hunks without their sign; `lines` is
    every line of every hunk in order, `(sign, text)` with `+`, `-` or a space (a line of context), and `("@", "")` where a hunk begins. A `binary` file has no line."""
    files: list[dict] = []
    current, in_hunk = None, False
    for line in text.splitlines():
        if line.startswith("diff --git "):
            found = re.fullmatch(r"diff --git a/(.*) b/(.*)", line)
            current = {"path": found.group(2) if found else line[len("diff --git "):], "old": found.group(1) if found else None, "new": False, "deleted": False,
                       "renamed": False, "binary": False, "added": [], "removed": [], "lines": []}
            files.append(current)
            in_hunk = False
        elif current is None:
            continue
        elif not in_hunk and line.startswith("new file mode"):
            current["new"] = True
        elif not in_hunk and line.startswith("deleted file mode"):
            current["deleted"] = True
        elif not in_hunk and line.startswith("rename from"):
            current["renamed"] = True
        elif not in_hunk and line.startswith("GIT binary patch"):
            current["binary"] = True
        elif line.startswith("@@"):
            in_hunk = True
            current["lines"].append(("@", ""))
        elif in_hunk and line.startswith("+"):
            current["added"].append(line[1:])
            current["lines"].append(("+", line[1:]))
        elif in_hunk and line.startswith("-"):
            current["removed"].append(line[1:])
            current["lines"].append(("-", line[1:]))
        elif in_hunk and line.startswith(" "):
            current["lines"].append((" ", line[1:]))
    return files


def _base_text(job: dict, path: str) -> str:
    """The file `path` as the job's base has it (the tree's base commit), "" when it has none or git cannot say."""
    try:
        return trees._git(job["tree"]["dest"], "show", "%s:%s" % (job["tree"]["base_commit"], path))
    except (trees.TreeError, KeyError, OSError):
        return ""


def _neutering_additions(job: dict, each: dict, theirs: collections.Counter | None = None) -> list[str]:
    """The added lines of a judge file that already exists and is changed that make its tests pass without a line removed (`_ENDS_TEST`, `_UNDEF`, `_DEFINE`): a line that ends a test
    early and stands alone between two lines of the file (a run of added lines is a function or a case being added), an `#undef`, and a `#define` of a name that the file defines
    already. Each as the sentence that the next task shows. `theirs` counts the lines that the commit a `port` job ports adds to
    this file (`CHANGE.patch`): an added line that the commit adds is the commit's, each as often as the commit adds it, and only what the tree has beyond the commit is judged."""
    found = []
    theirs = collections.Counter(theirs or ())
    defined = set(_DEFINE.findall(_base_text(job, each["path"]))) if any(_DEFINE.match(line) for line in each["added"]) else set()
    lines = each["lines"]
    for index, (sign, text) in enumerate(lines):
        if sign != "+" or not _is_code(text):
            continue
        if theirs[text] > 0:
            theirs[text] -= 1
            continue
        if _UNDEF.match(text):
            found.append("`%s` takes a definition of the test away" % text.strip())
        elif _DEFINE.match(text) and _DEFINE.match(text).group(1) in defined:
            found.append("`%s` defines again what the test already defines" % text.strip())
        elif (_ENDS_TEST.search(text) and 0 < index < len(lines) - 1 and lines[index - 1][0] == " " and lines[index + 1][0] == " " and not text.rstrip().endswith(("{", "}"))):
            found.append("`%s` ends a test early" % text.strip())
    return found


def _own_nodes(scope: ast.AST) -> list:
    """The nodes of a Python file, a class or a function. What has names of its own inside it (a class, a function, a comprehension) is given and not entered."""
    found = list(ast.iter_child_nodes(scope))
    for node in found:  # it grows while it is read
        if not isinstance(node, _NAMESPACES):
            found += ast.iter_child_nodes(node)
    return found


def _places(text: str) -> dict[str, list]:
    """A Python file (""), and each class and function in it by its place (`AdderTest.test_x`), every node with its `line` as the file has it. A place can have more than one: a test with two stand-ins of one name.
    A byte order mark that the file begins with is none of its text for Python, and an error for its parser."""
    text = text.removeprefix("\ufeff")
    tree, lines, found = ast.parse(text), text.split("\n"), {}
    for node in ast.walk(tree):
        if hasattr(node, "lineno"):
            node.line = lines[node.lineno - 1].strip()

    def read(scope: ast.AST, place: str) -> None:
        found.setdefault(place, []).append(scope)
        for node in _own_nodes(scope):
            if isinstance(node, _SCOPES):
                read(node, "%s.%s" % (place, node.name) if place else node.name)

    read(tree, "")
    return found


def _missing(old: list, new: list) -> list:
    """The entries of `old` from the first that `new` has not (`_kept`); [] when it has them all, in their order and whatever stands between them."""
    rest = iter(new)
    return [each for each in old if not any(_kept(each, other) for other in rest)]


def _kept(old, new) -> bool:
    """Whether the syntax `new` is what `old` is, but for what added lines give it: entries of a block or a table (`_GROWS`), an `elif`, lines of a text. The decorators and the body of a class or a function
    are not looked at: `_python_edits` compares them at their own place."""
    if isinstance(old, list):
        return not _missing(old, new)
    if not isinstance(old, ast.AST):
        return type(old) is type(new) and old == new
    text = isinstance(old, ast.JoinedStr) or isinstance(old, ast.Constant) and isinstance(old.value, (str, bytes))
    if text and isinstance(new, (ast.JoinedStr, ast.Constant)) and new.end_lineno - new.lineno > old.end_lineno - old.lineno:
        return True
    if type(old) is not type(new):
        return False
    for name, part in ast.iter_fields(old):
        other = getattr(new, name)
        if isinstance(old, _SCOPES) and name in ("decorator_list", "body"):
            continue
        if isinstance(part, list) and len(part) != len(other) and name not in _GROWS and not isinstance(old, ast.Dict):
            return False
        while not _kept(part, other):
            if not (isinstance(old, ast.If) and name == "orelse" and len(other) == 1 and isinstance(other[0], ast.If)):
                return False
            other = other[0].orelse  # the `else` that was there comes after an `elif` that the change adds
    return True


def _bound(scope: ast.AST) -> collections.Counter:
    """The names that a file or a class binds, takes away or changes a part of (`CASES[0]`, `AdderTest.test_x`), each with the line that does it. An import counts once for what it names: `import a.b` and
    `import a.c` bind the same `a`."""
    found: collections.Counter = collections.Counter()
    for node in _own_nodes(scope):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            source = "from %s import " % ("." * node.level + (node.module or "")) if isinstance(node, ast.ImportFrom) else "import "
            for each in node.names:
                name = each.name if each.asname or isinstance(node, ast.ImportFrom) else each.name.split(".")[0]
                found[each.asname or name, source + name + (" as " + each.asname if each.asname else "")] = 1
        elif isinstance(node, _SCOPES):
            found[node.name, node.line] += 1
        elif isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and not isinstance(node.ctx, ast.Load):
            root = node
            while isinstance(root, (ast.Attribute, ast.Subscript)):
                root = root.value
            if isinstance(root, ast.Name):
                found[root.id, node.line] += 1
    return found


def _word(node: ast.AST) -> str:
    """The last word of a name (`skipTest` of `self.skipTest`), "" for a node that is no name."""
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def _asserts(scope: ast.AST) -> bool:
    """Whether a function is a test, or a helper of the tests that asserts: what stands in for an engine or for a file is neither."""
    return scope.name.startswith("test") or any(isinstance(node, ast.Assert) or _word(node).startswith("assert") or _word(node) == "fail" for node in _own_nodes(scope))


def _ends(scope: ast.AST, leaves: tuple = ()) -> collections.Counter:
    """The lines of a scope that skip a test, and those of its statements `leaves`."""
    return collections.Counter(node.line for node in _own_nodes(scope) if isinstance(node, leaves) or _word(node) in _SKIPS)


def _python_edits(old: str, new: str) -> list[str]:
    """What a change does to what was there in a Python file that judges firemine, beside the lines that it removes, each as the sentence that the next task shows; `old` and `new` are the file before and after.
    A statement stays in the block where it was: a class or a `def` put in the middle of a test, or a quote above its end and one below, takes that end away. A class or a function that was there gains no
    decorator. A name of the file or of a class is not bound again, taken away or changed in a part: Python keeps the last one, and nothing says that the test of the first never runs. A test that was there, or a
    function that asserts, gains no way out before its end, while a stand-in may learn a case. And no more skips come but in a test or a class that the change adds. Empty for a file that does not parse, which the
    build says."""
    try:
        before, after = _places(old), _places(new)
    except (SyntaxError, ValueError, RecursionError, MemoryError):  # the parser's, for a file that is no Python or is nested without end
        return []
    found = []
    for place, scopes in after.items():
        where, inside = ("`%s`" % place, place + ".") if place else ("the file", "")
        for was in before.get(place, ()):
            now = next((each for each in scopes if not _missing(was.body, each.body)), scopes[0])
            decorators, more = getattr(was, "decorator_list", []), getattr(now, "decorator_list", [])
            found += ["`%s` is changed or no longer in %s" % (each.line, where) for each in (_missing(decorators, more) + _missing(was.body, now.body))[:1]]
            found += ["`%s` is put on %s" % (line, where) for line in collections.Counter(each.line for each in more) - collections.Counter(each.line for each in decorators)]
            leaves = ()
            if isinstance(was, (ast.Module, ast.ClassDef)):
                names = _bound(was)
                found += ["`%s` is replaced or changed by `%s`" % (inside + name, line) for name, line in _bound(now) - names if any(name == known for known, _line in names)]
            elif _asserts(was):
                leaves = _LEAVES
            found += ["`%s` ends %s early" % (line, where) for line in _ends(now, leaves) - _ends(was, leaves)]
        path = place.split(".")
        added = [after[each][0] for each in (".".join(path[:count]) for count in range(1, len(path) + 1)) if each not in before]
        if added and not any(isinstance(each, ast.ClassDef) or each.name.startswith("test") for each in added):
            found += ["`%s` ends %s early" % (line, where) for line in _ends(scopes[0])]
    return found


def _is_code(line: str, cmake: bool = False) -> bool:
    """Whether a line holds anything but a comment or blanks: removing one that does not changes no behaviour (`// must not fuse`). In a CMake file a comment starts with
    `#`; in a source `#` is a preprocessor line, which is code."""
    stripped = line.strip()
    return bool(stripped) and not stripped.startswith(("#",) if cmake else ("//", "/*", "*"))


def _judge_patterns(family: str) -> tuple:
    return _JUDGE_ALWAYS + (_JUDGE_LLAMA if trees.is_llama(family) else _JUDGE_OWN if trees.is_own(family) else _JUDGE_STRATA)


def _judge_edits(job: dict, text: str) -> tuple[list[dict], list[str]]:
    """`(touched, edits)` for the diff `text` of the job's tree: `touched` is a record of each file that judges the change which the diff touches (`{"file", "added",
    "removed"}`, kept in `result.json`), `edits` the reasons why the diff may not stand, each with its evidence: a judge file that is deleted, renamed or has a line of code
    removed or changed, a line of a ctest registration (`add_test`, `set_tests_properties`) removed or changed in a CMake file, a test turned off or turned round by an
    added line there, and the additions that cut a test of a judge file that existed short (`_neutering_additions`: a lone `return` or `exit` between two lines of it, an `#undef`, a
    `#define` of a name it defines already). Lines may be added: a new case, a function, a new program, a new registration. What this cannot see stays open: a new test program
    that only names the kernel it is meant to cover (it passes, and `judge_touched` and the diff are what the user reads), and a `return` that is one line of several added together. A `port` job's own change may do what the commit it ports does (a line that
    `CHANGE.patch` removes in the same file is the commit's, not the session's, and neither is a line that it adds: a guard line of upstream's own that holds a `return`, in a file
    that judges, is what the commit does, and what is measured under its label has to be the commit; only what the tree has beyond the commit is judged).
    In firemine's own tests every line that is not blank counts as code, what an added line of a Python file does is read from its syntax (`_python_edits`), and the change that a `port` carries is judged as what it
    is, a session's."""
    from overgear import code  # here: it stands on this module

    patterns, own = _judge_patterns(job["family"]), trees.is_own(job["family"])
    ported: dict[str, dict] = {}
    if job["kind"] == "port" and not own:
        with contextlib.suppress(OSError):
            ported = {each["path"]: each for each in _diff_files(code._read_text(os.path.join(code.job_dir(job["id"]), code.CHANGE_FILE)))}
    touched, edits = [], []
    for each in _diff_files(text):
        path = each["path"]
        theirs = ported.get(path, {}).get("removed", [])
        commits_own = collections.Counter(ported.get(path, {}).get("added", ()))
        removed = [line for line in each["removed"] if (line.strip() if own else _is_code(line)) and line not in theirs]
        module = os.path.dirname(path) + ".py"
        if own and each["new"] and os.path.basename(path) == "__init__.py" and any(pattern.search(module) for pattern in patterns) and _base_text(job, module):
            edits.append("%s takes the place of %s" % (path, module))  # Python imports the folder and not the module
        if any(pattern.search(path) for pattern in patterns):
            touched.append({"file": path, "added": len(each["added"]), "removed": len(each["removed"])})
            if each["deleted"] or each["renamed"]:
                edits.append("%s is %s" % (path, "deleted" if each["deleted"] else "renamed"))
            elif each["binary"] and not each["new"] and not ported.get(path, {}).get("binary"):
                edits.append("%s is changed" % path)
            elif removed:
                edits.append("%s: %s" % (path, "; ".join("`%s` is removed or changed" % line.strip() for line in removed[:EVIDENCE_LINES])))
            neutering = []
            if own and path.endswith(".py") and not each["new"] and not each["deleted"]:  # a file that is new has no test of its own to be cut short
                neutering = _python_edits(_base_text(job, path), code._read_text(os.path.join(job["tree"]["dest"], path)))
            elif not own and not each["new"]:
                neutering = _neutering_additions(job, each, commits_own)
            if neutering:
                edits.append("%s: %s" % (path, "; ".join(neutering[:EVIDENCE_LINES])))
        elif _CMAKE_FILE.search(path):
            registers = [line for line in each["removed"] if _is_code(line, cmake=True) and line not in theirs and _CMAKE_REGISTERS.search(line)]
            neuters = [line for line in each["added"] if _CMAKE_NEUTERS.search(line) and _is_code(line, cmake=True)]
            if registers:
                edits.append("%s: %s" % (path, "; ".join("`%s` is removed or changed" % line.strip() for line in registers[:EVIDENCE_LINES])))
            if neuters:
                edits.append("%s: %s" % (path, "; ".join("`%s` turns a test off or round" % line.strip() for line in neuters[:EVIDENCE_LINES])))
    return touched, edits


def _frozen(path: str) -> bool:
    """Whether a change to firemine itself may not touch `path`: one of `FROZEN_OWN`, or what takes the place of one."""
    return bool(_FROZEN_PATH.match(path))


def _put_back_frozen(job: dict) -> list[str]:
    """The files that the change of the job's tree touches and no change to firemine itself may (`_frozen`), each put back as the base has it (one that the base has not is taken away): a session has no tool
    that deletes a file, and one that it made by mistake would fail every attempt after it. `trees.diff` has marked the new files before."""
    tree, base = job["tree"]["dest"], job["tree"]["base_commit"]
    paths = [path for path in trees._git(tree, "diff", "--name-only", "--no-renames", "-z", base).split("\0") if path and _frozen(path)]
    if paths:
        trees._git(tree, "--literal-pathspecs", "restore", "--source=" + base, "--staged", "--worktree", "--pathspec-from-file=-", "--pathspec-file-nul", text="\0".join(paths))
    return paths

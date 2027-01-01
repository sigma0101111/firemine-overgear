#!/usr/bin/env python3
"""ctest_cover: runs the parity programs of a Strata build that cover a change, and fails when a kernel the change touches has no test that ran.

overgear's `parity` check of the `strata-q4` family used to run four programs whatever the change was: c19 (the one job of a night that was adopted) changed the verify
window's router and passed 31 tests of other kernels, none of which reads the router. This program is that check now. It reads the change (the diff of the variant's tree
against its base, and the kernels that the session named on the `Kernels:` line of its `OVERGEAR_DONE.md`), picks the tests of the build (`ctest`) that cover it, builds the
programs of those that are not built, runs them, and prints what ran.

The candidates are the tests of the build whose name matches `--match` (`_parity`). Of them it runs:
  - the tests that `--always` names (the four programs the check always ran: the floor, so that a change that nothing mentions by name still gets some);
  - those whose own sources include a file the change touches (a change of a parity program itself);
  - those whose own sources mention, as a word, a name that a device-code file of the change defines (`.cu`, `.cuh`, `.hip`, and the sources of a `kernels/` directory):
    the tests of the kernels of that file;
  - those whose own sources mention a kernel that the session named.
With no change at all (the diff is empty: the check on the unchanged base) it runs the `--always` tests and every candidate whose program is built, and records in
`<build>/ctest-cover.json` which candidates there are and which of those it ran passed. A later run on a variant (`--base-build` names the base's build) leaves out the
candidates that did not pass on the base, and a selected test that was not run there and fails here is run on the base too: when it fails there as well, it is no
verdict on the change.

It fails (exit 1) when a selected test does not pass (a skip is no pass: it measured nothing), when a kernel the session named is mentioned by no test that passed, when a
device-code file of the change has no name that any test that passed mentions, and when a name the session gave is no word of the tree. A test that does not exist cannot
pass: the session has to add a parity program for a kernel that has none. It prints the output of `ctest`, a `covers: <name> <- <test>` line for each name that a test that
ran mentions, a `ran: <test>` line for each test that passed, `parity: <n> tests passed`, and a `PROBLEM:` line for each reason it fails. Exit code 2: it could not do its
work (no CTestTestfile.cmake, a program that does not build). Standard library only: overgear runs it as `python3 -I`."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

RECORD = "ctest-cover.json"
DEFAULT_MATCH = r"_parity"
DEFAULT_ALWAYS = r"^(gdn_parity|gdn_parity_split|qsa_parity|gr_parity|native_expert_parity_new_.*)$"
DEVICE_EXTENSIONS = (".cu", ".cuh", ".hip")
SOURCE_EXTENSIONS = (".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".hip")
# A parity program or a test is a judge, not code under test: the names it defines are not what the tests of a kernel are looked for by.
JUDGE = re.compile(r"(^|/)tests?/|_(parity|test)")
MAX_SOURCE_BYTES = 4_000_000
MIN_NAME = 6
# The check runs in a GPU turn, when the brain is not loaded and the processor is the check's: the parity programs are compiled together, as many as eight at a time.
DEFAULT_JOBS = max(1, min(8, os.cpu_count() or 1))
_ATTRIBUTE = re.compile(r"^__\w+__$|^(alignas|decltype|sizeof|noexcept|requires)$")


class CoverError(Exception):
    """The program could not do its work: exit code 2."""


# ------------------------------------------------------------------ reading the build

def _words(text: str) -> list[str]:
    """The arguments of a line of a generated CTestTestfile.cmake: quoted (`"a b"`, with `\\"` and `\\\\` escapes) or bare."""
    return [re.sub(r"\\(.)", r"\1", quoted) if quoted or not bare else bare for quoted, bare in re.findall(r'"((?:[^"\\]|\\.)*)"|([^\s"]+)', text)]


def read_tests(build: str) -> dict[str, list[str]]:
    """`{test name: command}` of the build's generated `CTestTestfile.cmake` files, the top one and the `subdirs(...)` of each. The command's first word is the path of
    the program, which need not exist yet; a test whose command is no program of the build (`cmake -E echo`) is in it too."""
    tests: dict[str, list[str]] = {}
    pending, seen = [build], set()
    while pending:
        directory = pending.pop()
        if directory in seen:
            continue
        seen.add(directory)
        path = os.path.join(directory, "CTestTestfile.cmake")
        try:
            with open(path, encoding="utf-8") as stream:
                lines = stream.read().splitlines()
        except FileNotFoundError:
            if directory == build:
                raise CoverError(f"{path} does not exist: the build has no tests (was it built with --tests?)") from None
            continue
        for line in lines:
            found = re.match(r"\s*(add_test|subdirs)\((.*)\)\s*$", line)
            if found:
                words = _words(found.group(2))
                if found.group(1) == "subdirs":
                    pending += [os.path.join(directory, word) for word in words]
                elif len(words) >= 2:
                    tests[words[0]] = words[1:]
    return tests


def target_of(command: list[str]) -> str:
    """The cmake target that a test's program is: the file name of the command's first word."""
    return os.path.basename(command[0])


def is_stub(command: list[str]) -> bool:
    """Whether a test is the stand-in that the engine's CMake registers for a test whose model or pack is not in the tree (`cmake -E echo "SKIPPED: ..."`): it passes and
    tests nothing, so it is neither a candidate nor a pass."""
    return target_of(command) == "cmake" and command[1:3] == ["-E", "echo"]


def target_sources(build: str) -> dict[str, list[str]]:
    """`{target: the absolute paths of its sources}` from the `build.make` of each `CMakeFiles/<target>.dir` of the build (the Makefile generator's: the line
    `CMakeFiles/<target>.dir/<source>.o: <absolute source>` names one)."""
    found: dict[str, list[str]] = {}
    for path in glob.glob(os.path.join(build, "**", "CMakeFiles", "*.dir", "build.make"), recursive=True):
        target = os.path.basename(os.path.dirname(path))[:-len(".dir")]
        pattern = re.compile(r"CMakeFiles/" + re.escape(target) + r"\.dir/\S+\.o: (/\S+)\s*$")
        with open(path, encoding="utf-8", errors="replace") as stream:
            sources = [match.group(1) for match in map(pattern.match, stream) if match and match.group(1).endswith(SOURCE_EXTENSIONS)]
        found.setdefault(target, sources)
    return found


# ------------------------------------------------------------------ reading the change

def changed_files(diff: str) -> list[str]:
    """The paths (as the new tree has them) that a unified diff changes: the second path of each `diff --git a/<old> b/<new>` line."""
    found: list[str] = []
    for line in diff.splitlines():
        match = re.fullmatch(r"diff --git a/(.*) b/(.*)", line)
        if match and match.group(2) not in found:
            found.append(match.group(2))
    return found


def _strip(text: str) -> str:
    """The source without comments, string and character literals and preprocessor lines: what is left is what the braces and the names of the code say."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r'"(?:[^"\\\n]|\\.)*"', '""', text)
    text = re.sub(r"'(?:[^'\\\n]|\\.)+'", "''", text)
    return re.sub(r"(?m)^[ \t]*#(?:[^\n]*\\\n)*[^\n]*", " ", text)


def defined_functions(text: str) -> set[str]:
    """The names of the functions that a C++ or CUDA source defines and other files can call: at its top level or inside a named `namespace` or an `extern "C"` block, not
    `static` and not in an anonymous namespace (what a parity program calls is declared in a header). The text before a `{` that holds a `(` and no `struct`, `class`, `enum`
    or `union` is a function head, and its name is the first identifier before a `(` that is no attribute (`__launch_bounds__`). Names of fewer than `MIN_NAME` characters or
    without an underscore (`step`, `route`) are left out: they are words of the comments and the prose of a test, and would make any test cover the file. A heuristic: a name
    it misses is a test that is not selected by it, and a file it finds nothing in has no requirement."""
    text = _strip(text)
    names: set[str] = set()
    kinds: list[str] = []
    start = 0
    for match in re.finditer(r"[{};]", text):
        mark = match.group()
        if mark == "{":
            head = text[start:match.start()]
            if (re.search(r"\bnamespace\b", head) and "(" not in head) or re.fullmatch(r"\s*extern\s*\"\"\s*", head):
                kinds.append("anonymous" if re.fullmatch(r"\s*(inline\s+)?namespace\s*", head) else "namespace")
            elif all(kind in ("namespace", "anonymous") for kind in kinds) and "(" in head and not re.search(r"\b(struct|class|enum|union)\b", head.split("(")[0]):
                kinds.append("function")
                for name in re.findall(r"([A-Za-z_]\w*)\s*\(", head):
                    if not _ATTRIBUTE.match(name):
                        if "anonymous" not in kinds and not re.search(r"\bstatic\b", head) and len(name) >= MIN_NAME and "_" in name:
                            names.add(name)
                        break
            else:
                kinds.append("other")
        elif mark == "}" and kinds:
            kinds.pop()
        start = match.end()
    return names


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            return stream.read(MAX_SOURCE_BYTES)
    except OSError:
        return ""


def mentioned(text: str, names) -> list[str]:
    """Which of `names` the `text` holds as a word (not a part of a longer identifier)."""
    return sorted(name for name in names if re.search(r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])", text))


def unknown_names(tree: str, names: list[str]) -> list[str]:
    """Of `names`, those that are no word of any source under `<tree>/engine`: a name that the session made up is covered by nothing."""
    left = set(names)
    for root, directories, files in os.walk(os.path.join(tree, "engine")):
        directories[:] = [name for name in directories if name not in ("third_party", ".git")]
        for name in files:
            if left and name.endswith(SOURCE_EXTENSIONS):
                left -= set(mentioned(_read(os.path.join(root, name)), left))
    return sorted(left)


# ------------------------------------------------------------------ choosing

def device_files(tree: str, changed: list[str]) -> dict[str, set[str]]:
    """`{path: the names it defines}` of the changed files that are device code (`.cu`, `.cuh`, `.hip`, and sources of a `kernels/` directory) and are no parity program or test:
    a file that defines no name that the heuristic finds is left out."""
    found = {}
    for path in changed:
        if (path.endswith(DEVICE_EXTENSIONS) or (path.endswith(SOURCE_EXTENSIONS) and "/kernels/" in "/" + path)) and not JUDGE.search(path):
            names = defined_functions(_read(os.path.join(tree, path)))
            if names:
                found[path] = names
    return found


def choose(candidates: list[str], own: dict[str, list[str]], texts: dict[str, str], tree: str, diff: str, kernels: list[str], always: str) -> tuple[dict, dict]:
    """`(selected, files)`: the candidates to run, `{name: why}`, and the device-code files of the change, `{path: names}`. An empty diff is the unchanged base: the
    `always` tests are selected (the rest of the candidates that are built are the caller's)."""
    selected = {name: "always" for name in candidates if re.search(always, name)}
    if not diff.strip():
        return selected, {}
    changed = changed_files(diff)
    absolute = {os.path.join(tree, path) for path in changed}
    for name in candidates:
        if absolute & set(own[name]):
            selected.setdefault(name, "its program is changed")
    files = device_files(tree, changed)
    wanted = sorted({word for names in files.values() for word in names} | set(kernels))
    for name in candidates:
        said = mentioned(texts[name], wanted)
        if said:
            selected.setdefault(name, "mentions " + ", ".join(said[:3]) + (" ..." if len(said) > 3 else ""))
    return selected, files


def problems_of_coverage(passed: list[str], texts: dict[str, str], files: dict[str, set[str]], kernels: list[str]) -> tuple[list[str], list[str]]:
    """`(covers lines, problems)`: each kernel the session named and each device-code file of the change must be mentioned by some test that passed."""
    lines, problems = [], []
    for name in kernels:
        owners = [test for test in passed if mentioned(texts[test], [name])]
        if owners:
            lines.append(f"covers: {name} <- {owners[0]}" + (f" (and {len(owners) - 1} more)" if len(owners) > 1 else ""))
        else:
            problems.append(f"no parity test that ran mentions the kernel {name}, which the session named: add a parity program for it (a source under src/kernels and its "
                            "add_test line); a test that does not exist cannot pass")
    for path, names in sorted(files.items()):
        owners = {test: mentioned(texts[test], names) for test in passed}
        owners = {test: said for test, said in owners.items() if said}
        if owners:
            first = next(iter(owners))
            lines.append(f"covers: {path} <- {first} ({', '.join(owners[first][:3])})")
        else:
            problems.append(f"no parity test that ran mentions anything that {path} defines ({', '.join(sorted(names)[:4])}{' ...' if len(names) > 4 else ''}): add a parity "
                            "program for what you changed (a source under src/kernels and its add_test line); a test that does not exist cannot pass")
    return lines, problems


# ------------------------------------------------------------------ running

def build_missing(build: str, tests: dict[str, list[str]], names: list[str], jobs: int) -> None:
    """Builds the programs of the tests `names` that are not built (`cmake --build <build> --target <program>`): the build of the variant makes the parity programs it was
    asked for, and the ones that cover a change are not always among them."""
    targets = sorted({target_of(tests[name]) for name in names if not os.path.exists(tests[name][0])})
    if targets:
        print(f"building the parity programs that are not built: {' '.join(targets)}", flush=True)
        done = subprocess.run(["cmake", "--build", build, "--target", *targets, "-j", str(jobs)], stdin=subprocess.DEVNULL, check=False)
        if done.returncode:
            raise CoverError(f"cmake --build of {' '.join(targets)} in {build} exited {done.returncode}: the programs that cover the change are not built")


def run_ctest(build: str, names: list[str]) -> dict[str, str]:
    """Runs the tests `names` with ctest, its output on this program's own, and returns `{test: status}` read from its lines (`Passed`, `***Failed`, `***Not Run`, ...)."""
    regex = "^(" + "|".join(re.escape(name) for name in names) + ")$"
    done = subprocess.run(["ctest", "--test-dir", build, "-R", regex, "--output-on-failure", "--no-tests=error"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace", check=False)
    sys.stdout.write(done.stdout)
    sys.stdout.flush()
    status = {}
    for line in done.stdout.splitlines():
        found = re.match(r"\s*\d+/\d+ Test\s+#\d+: (\S+) \.+\s*(\*\*\*)?(.*?)\s+[\d.]+ sec\s*$", line)
        if found:
            status[found.group(1)] = (found.group(2) or "") + found.group(3).strip()
    return status


def _record(directory: str) -> dict:
    try:
        with open(os.path.join(directory, RECORD), encoding="utf-8") as stream:
            found = json.load(stream)
        return found if isinstance(found.get("all"), list) and isinstance(found.get("ran"), list) and isinstance(found.get("passed"), list) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="run the parity tests that cover a change and fail when a kernel of it has none")
    parser.add_argument("--build", required=True, help="the variant's build directory (the one with CTestTestfile.cmake)")
    parser.add_argument("--tree", required=True, help="the variant's source tree")
    parser.add_argument("--diff", required=True, help="a file with the change, as `code diff` prints it (empty: the unchanged base)")
    parser.add_argument("--kernels", required=True, help="a file with the kernels the session named, one a line (may be empty)")
    parser.add_argument("--base-build", help="the base variant's build directory, where its run left %s" % RECORD)
    parser.add_argument("--match", default=DEFAULT_MATCH, help="regular expression of the names of the candidate tests (default %(default)s)")
    parser.add_argument("--always", default=DEFAULT_ALWAYS, help="regular expression of the tests that always run (default: the check's four)")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="parallel jobs of the build of the programs that are not built (default %(default)s)")
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except CoverError as error:
        print(f"ctest_cover: {error}", file=sys.stderr)
        return 2


def _run(args) -> int:
    diff, kernels = _read(args.diff), [line.strip() for line in _read(args.kernels).splitlines() if line.strip()]
    tests = read_tests(args.build)
    candidates = sorted(name for name in tests if re.search(args.match, name) and not is_stub(tests[name]))
    sources = target_sources(args.build)
    own = {name: sources.get(target_of(tests[name]), []) for name in candidates}
    texts = {name: _strip("\n".join(_read(path) for path in own[name])) for name in candidates}
    base_run = not diff.strip()
    selected, files = choose(candidates, own, texts, args.tree, diff, kernels, args.always)
    problems = [f"the session names {name}, which is no word of the sources of the tree" for name in unknown_names(args.tree, kernels)]
    if base_run:  # the base: every candidate that is built has its say, to be recorded
        for name in candidates:
            if os.path.exists(tests[name][0]):
                selected.setdefault(name, "unchanged base")
    known = {} if base_run or not args.base_build else _record(args.base_build)
    if known:
        for name in sorted(selected):
            if name in known["ran"] and name not in known["passed"] and not re.search(args.always, name):
                print(f"excluded: {name} does not pass on the unchanged base")
                del selected[name]
    if not selected:
        problems.append(f"no parity test is selected: the build has none that matches {args.match!r}")
        status: dict[str, str] = {}
    else:
        build_missing(args.build, tests, sorted(selected), args.jobs)
        status = run_ctest(args.build, sorted(selected))
    passed = sorted(name for name in selected if status.get(name) == "Passed")
    for name in sorted(set(selected) - set(passed)):
        if base_run and not re.search(args.always, name):
            print(f"excluded: {name} ({status.get(name, 'it did not run')}) on the unchanged base: it is no test for a change")
        elif known and name not in known["ran"] and _fails_on_the_base(args, tests, name):
            print(f"excluded: {name} does not pass on the unchanged base either")
        else:
            problems.append(f"{name} did not pass ({selected[name]}): {status.get(name, 'it did not run')}")
    if base_run:
        with open(os.path.join(args.build, RECORD), "w", encoding="utf-8") as stream:
            json.dump({"all": candidates, "ran": sorted(selected), "passed": passed}, stream, indent=1)
    lines, found = problems_of_coverage(passed, texts, files, kernels)
    problems += found
    print("\n".join(lines + [f"ran: {name} ({selected[name]})" for name in passed]))
    print(f"parity: {len(passed)} tests passed")
    for problem in problems:
        print(f"PROBLEM: {problem}")
    return 1 if problems else 0


def _fails_on_the_base(args, tests: dict[str, list[str]], name: str) -> bool:
    """Whether the test `name`, which the base's run did not run, does not pass on the base either (its program is built there, and run, and the record of the base is
    brought up to date): a test that fails on the unchanged tree is no verdict on the change."""
    if not args.base_build:
        return False
    try:
        base_tests = read_tests(args.base_build)
        if name not in base_tests:
            return False  # a test the change adds: the base has none
        build_missing(args.base_build, base_tests, [name], args.jobs)
        found = run_ctest(args.base_build, [name]).get(name)
    except CoverError:
        return False
    record = _record(args.base_build)
    if record:
        record["ran"] = sorted(set(record["ran"]) | {name})
        record["passed"] = sorted(set(record["passed"]) | ({name} if found == "Passed" else set()))
        with open(os.path.join(args.base_build, RECORD), "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=1)
    return found != "Passed"


if __name__ == "__main__":
    sys.exit(main())

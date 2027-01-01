"""A fresh session reads a repair of firemine's own source before it lands: `review <code id>`.

Who wrote a change does not approve it. `clues land <code id> --by-review` commits a change only on the approval that this module keeps, and `overgear.clues` compares the two itself (`_approval`): the rule does not
stand here, nor in what calls this.

`review` takes a job of firemine's own source that was made from a clue and passed: an `overgear-fix`, or the `port` with no driver that `clues fix --carry` made of one. `<job>/review/` gets the change
(`DIFF.patch`, checked against the digest of what was judged) and the clue (`CLUE.json`), and `<job>/review-source/` the source with the change in it, for as long as it is read: a fault is most often in what a change
did not touch. The session gets nothing else: not the task, not the log, not what the session that wrote the change said of it. The brain is loaded and headless Claude Code sessions on it are started as the works
check of `overgear.brain` starts its own: under the GPU lock, without a reservation, which would refuse the load. They may read and search these two directories, and the second one may write one file.

**Two sessions, and the program between them.** The first looks for faults (`review.md`) and is strict: it stops every wrong change, and finds something in most of the right ones, because it follows the code in its
head. The second gets what was found and writes a test for each finding (`show.md`), in a module that is in the source for as long as it is read. The program runs that module behind the walls of `overgear.selfcheck`: a
finding blocks when its test fails by an assertion. One whose test passes, or that has none for a reason that the session says, is kept as `minor`. When a test ends in an error, one more session is told what was
printed; a finding whose test still does blocks, and so does one that nobody says anything of. A change is approved when nothing blocks. The tests of what does are what the next job has to make pass, beside their words
(`cluefix.fix`, `overgear.nightwork`, the stage `redo`).

**Where it ends.** A test that fails is run on the source of before the change too: one that fails there as well shows what was wrong `before`. When `cluefix.REDOS` changes for the clue were refused already, such a
finding blocks no more: it is no worse with the change, which corrects what the clue says, and a strict reader finds something each time. One that the change brings blocks always.

The verdict is the last JSON object that a session prints, and is kept beside the change as `REVIEW.json`, with the model, the digest of the change and the time. What is not a clear approval is a `reject`: no object,
another word, a session that was cut, an `approve` with a finding or without a word on what the change does. When a session failed because something else took the card or stopped the engine, nothing was judged: that
is an error, and nothing is kept. A session that repeats itself (`overgear.repeats`) judged nothing either: one more is told what was repeated, and after a second one the next brain that passed its works check reads
the change; when each of them repeats itself, that is an error too."""

from __future__ import annotations

import functools
import json
import os
import re
import shlex
import shutil
import subprocess

from firemine import config as firemine_config, opencode
from overgear import brain, cli, cluefix, clues, code, drivers, fsio, handoff, jobs, launcher, repeats, selfcheck, series, trees
from overgear.campaign import ENV_EXECUTOR, ENV_JOB, refuse_under_executor

READ, SHOW = (os.path.join(code.TEMPLATES, name) for name in ("review.md", "show.md"))
DIFF_FILE, CLUE_FILE = "DIFF.patch", "CLUE.json"
SOURCE_DIR, BASE_DIR = "review-source", "review-base"  # of the job: the source with the change in it and the one of before, which are taken away after
LOG_FILE, SHOW_LOG = "review.log", "show.log"  # of the job, beside the folder: no session reads them
RAN_DIR = "review-ran"  # of the job: what the tests of the findings printed
SHOWS = 2  # how many sessions write the tests of one review: the second when a test of the first ended in an error
RAN_CHARS = 3500  # how much of what they printed it is told
RAN = """
## Your module was run

It is still there. A test that ends with an error, and not with an assertion that fails, shows nothing. Correct the test when the mistake is its own; when it is the program that breaks where the finding says so, catch
that error in the test and end with `self.fail`. What was printed:

```
%s
```
"""
TOOLS = ("Read", "Grep", "Glob")
MAX_TURNS = 80
TIMEOUT_S = 3600.0
# The exit code of a verdict that is no approval, as `brain-run` has one for a model that did not pass.
REJECTED_CODE = 5


class ReviewError(ValueError):
    """No verdict could be asked for. `italian` says why to the user."""

    def __init__(self, message: str, why: str | None = None):
        super().__init__(message)
        self.italian = why and f"{why[0].upper()}{why[1:]}."


ERRORS = tuple(dict.fromkeys((ReviewError, *clues.ERRORS, *brain.ERRORS)))


def _last_object(text: str, key: str) -> dict | None:
    """The last JSON object of `text`, None when there is none, or when another one with `key` was begun after it and never ended."""
    decoder, found, at = json.JSONDecoder(), None, text.find("{")
    end = 0
    while at >= 0:
        try:
            found, end = decoder.raw_decode(text, at)
        except (ValueError, RecursionError):
            at = text.find("{", at + 1)
        else:
            at = text.find("{", end)
    return found if f'"{key}"' not in text[end:] else None


def _verdict(text: str) -> dict:
    """`{"verdict", "findings", "what"}` of what a session printed: `approve` for a clear approval alone, `reject` for everything else, with `cut` when it judged nothing."""
    said = _last_object(text, "verdict") or {}
    findings, what = said.get("findings", []), said.get("what")
    what = cluefix._one_line(what) if isinstance(what, str) else ""
    approved = said.get("verdict") == "approve" and findings == [] and bool(what)
    kept = [{key: item.get(key) for key in ("file", "line", "what")} for item in findings if isinstance(item, dict)] if isinstance(findings, list) else []
    judged = said.get("verdict") in ("approve", "reject")
    return {"verdict": "approve" if approved else "reject", "findings": kept, "what": what or "la sessione non ha dato un giudizio", **({} if judged else {"cut": True})}


def _whys(text: str) -> dict:
    """What the session that wrote the tests said of each finding, by its number: the sentence that says what is right, or why there is no test."""
    said = (_last_object(text, "shown") or {}).get("shown")
    return {item.get("n"): cluefix._one_line(item["why"]) for item in said if isinstance(item, dict) and isinstance(item.get("why"), str)} if isinstance(said, list) else {}


def _session(model_id: str, template: str, words: dict, places: tuple, log: str, runner, before: repeats.Repeats | None = None, writes: str | None = None) -> tuple[str, str | None]:
    """(what one session printed, None), or ("", why it was cut). Its prompt is the template with `words` in it; it may read the directories `places`, stands in the first, and may write the file `writes`. `before` is
    what the session before it repeated, which it is told. `repeats.Repeats` when it repeats itself."""
    with open(template, encoding="utf-8") as stream:
        prompt = stream.read()
    for name, text in words.items():
        prompt = prompt.replace("{{%s}}" % name, text)
    prompt = repeats.with_told(prompt, before) if before else prompt
    rules = ",".join(["%s(/%s/**)" % (tool, drivers._rule_text("the review's folder", place)) for tool in TOOLS for place in places]
                     + (["Edit(/%s)" % drivers._rule_text("the file of the tests", writes)] if writes else []))
    argv = [os.path.join(trees.REPO_ROOT, handoff.FIREMINE), "claude", "--model", model_id, handoff.NO_SKIP_PERMISSIONS, "--", handoff.EXECUTOR_MODE, "--allowedTools=" + rules, "-p", prompt,
            "--max-turns", str(MAX_TURNS)]
    env = {**drivers._local_environment(), ENV_EXECUTOR: "1"}
    env.pop(ENV_JOB, None)  # it names the file of the job that this may run in
    try:
        ended = runner(argv, env, places[0], log)
    except subprocess.TimeoutExpired:
        return "", f"la sessione non è finita in {TIMEOUT_S / 60:.0f} minuti"
    if ended:
        return "", f"la sessione è finita con un errore (codice {ended})"
    with open(log, encoding="utf-8", errors="replace") as stream:
        return stream.read(), None


def _load(model_id: str, config: dict) -> None:
    try:
        brain._load(model_id, config)
    except launcher.LauncherError as error:
        raise ReviewError(f"{model_id} could not be loaded, so nobody read the change: {error}; run the review again when it can be",
                          brain.WHYS.get(error.code, "il modello che legge le riparazioni non parte")) from None


def _through(config: dict, first: str, session, note, ours: set) -> tuple[str, tuple]:
    """(the model, what `session` returned) of the first session that does not repeat itself: `code.MAX_REPEATS` of the model `first`, which is loaded, then as many of each model that can take its place. `session` gets the
    model and what the one before it repeated. Each model that this loads goes into `ours`. ReviewError when each repeats itself."""
    before = None
    for model_id in dict.fromkeys((first, drivers.brain(config), *brain.passed(config))):
        if before:
            ours.add(model_id)
            _load(model_id, config)
        for _ in range(code.MAX_REPEATS):
            try:
                return model_id, session(model_id, before)
            except repeats.Repeats as error:
                before = error
                note(f"La sessione di {model_id} {error.italian} ed è stata fermata: non è un giudizio.")
    raise ReviewError(f"every session repeats itself, so nobody read the change ({before}); read it yourself", "chi doveva leggere la riparazione ripeteva sempre la stessa azione")


def _put_base(job: dict, dest: str) -> None:
    """The source that the job stands on, made from the commit alone."""
    shutil.rmtree(dest, ignore_errors=True)
    trees.files_of(trees.REPO_ROOT, job["tree"]["pin"], dest)
    trees._git(dest, "init", "--quiet")  # `git apply` below the top of another repository leaves out what is not of its directory, and says nothing


def _put_source(job: dict, change: str, dest: str) -> None:
    """The source with the change in it: the job's own tree has what the session that wrote it left there."""
    _put_base(job, dest)
    applied = trees.apply_change(dest, change)
    if not applied["clean"]:
        raise ReviewError(f"the change of {job['id']} does not apply to {job['tree']['pin'][:12]}: {applied['report']}")


def _run_tests(tree: str, out: str, names: list) -> tuple[dict, str]:
    """What the program says of the findings in `tree` (`selfcheck.run_found`), a word for each of the tests `names`, None for one that nobody wrote; and what was printed."""
    try:
        with open(os.path.join(tree, selfcheck.FOUND_FILE), encoding="utf-8", errors="replace") as stream:
            source = stream.read()
    except OSError:
        source = ""
    there = [name for name in names if re.search(rf"^\s+def {name}\(", source, re.M)]
    os.makedirs(out, exist_ok=True)
    says, printed = selfcheck.run_found(tree, out, there) if there else ({}, "")
    return {name: says.get(name) for name in names}, printed


def _show(job: dict, findings: list, session, note) -> tuple[list, list, bool]:
    """(the findings that block, the others, whether a session was cut): `session` writes a test for each finding into the source, and the program runs them. It gets what was printed when a test ended in an error, and
    returns what it said and why it was cut. A finding whose test fails has the name of it and whether it fails on the source of `before` too. The tests are kept beside the verdict (`cluefix.FOUND_TESTS`)."""
    folder, source, base, out = (os.path.join(code.job_dir(job["id"]), name) for name in (cluefix.REVIEW_DIR, SOURCE_DIR, BASE_DIR, RAN_DIR))
    names, printed = [f"test_found_{n}" for n in range(1, len(findings) + 1)], ""
    shutil.rmtree(out, ignore_errors=True)
    for _ in range(SHOWS):
        text, why = session(printed)
        if why:
            return findings, [], True
        says, printed = _run_tests(source, out, names)
        if selfcheck.NO_WORD not in says.values():
            break
    file, whys = os.path.join(source, selfcheck.FOUND_FILE), _whys(text)
    there = {}
    if selfcheck.WRONG in says.values():
        shutil.copyfile(file, os.path.join(folder, cluefix.FOUND_TESTS))
        _put_base(job, base)
        os.makedirs(os.path.dirname(os.path.join(base, selfcheck.FOUND_FILE)), exist_ok=True)
        shutil.copyfile(file, os.path.join(base, selfcheck.FOUND_FILE))
        there = _run_tests(base, os.path.join(out, "base"), names)[0]
    block, minor = [], []
    for n, (name, finding) in enumerate(zip(names, findings), 1):
        words = {"why": whys[n]} if n in whys else {}
        if says[name] == selfcheck.WRONG:
            block.append({**finding, **words, "test": name, "before": there[name] == selfcheck.WRONG})
        else:
            (minor if says[name] == selfcheck.RIGHT or says[name] is None and words else block).append({**finding, **words})
    note(f"{len(findings)} found, {sum('test' in each for each in block)} shown by a test that fails")
    return block, minor, False


def _judge(config: dict, model_id: str, job: dict, places: tuple, logs: tuple, note, runner, ours: set) -> tuple[str, dict]:
    """(the model that judged last, the verdict): one session looks for faults, and another writes the tests that show what it found. `cut` is in it when one of them judged nothing."""
    words = {"folder": places[0], "source": places[1]}
    model_id, (text, why) = _through(config, model_id, lambda model, before: _session(model, READ, words, places, logs[0], runner, before), note, ours)
    if why:
        return model_id, {"verdict": "reject", "findings": [], "minor": [], "what": why, "cut": True}
    found = {**_verdict(text), "minor": []}
    if not found["findings"]:
        return model_id, found
    note(f"{len(found['findings'])} found; another session writes a test for each")
    words.update(file=selfcheck.FOUND_FILE, module=selfcheck.FOUND_MODULE,
                 findings="\n".join(f"{n}. `{each['file']}`, line {each['line']}: {each['what']}" for n, each in enumerate(found["findings"], 1)))

    def session(printed: str) -> tuple[str, str | None]:
        nonlocal model_id
        words["ran"] = RAN % printed[-RAN_CHARS:] if printed else ""
        model_id, said = _through(config, model_id, lambda model, before: _session(model, SHOW, words, places, logs[1], runner, before, os.path.join(places[1], selfcheck.FOUND_FILE)), note, ours)
        return said

    block, minor, cut = _show(job, found["findings"], session, note)
    if cluefix.refusals(job["clue"]) >= cluefix.REDOS:  # enough of them: what was wrong before the change is no reason to keep it out
        minor += [each for each in block if each.get("before")]
        block = [each for each in block if not each.get("before")]
    return model_id, {**found, "findings": block, "minor": minor, "verdict": "reject" if block else "approve", **({"cut": True} if cut else {})}


def review(code_id: str, config: dict, note=print, runner=None) -> dict:
    """Have fresh sessions of the brain read the change of the code job `code_id`, and return what `REVIEW.json` keeps of it: `{"verdict", "findings", "minor", "what", "model", "diff_sha256", "at"}`. `runner` starts a session
    (None: `code._run_session`, for `TIMEOUT_S`). An earlier verdict is there until the first one begins. An error, and no verdict, for a job that is not a repair that passed, a change that is not the one that was judged, a
    clue that is closed, a brain that cannot be loaded, no Claude Code, and a session that something else cut."""
    job, result, change = cluefix._passed_change(code_id)
    if not trees.is_own(job["family"]):
        raise ReviewError(f"job {code_id} changes {job['family']}, not firemine: a batch and a pin bump judge the patch of an engine")
    entry = clues._open_entry(clues.register_path(), job["clue"])[1]
    model_id = drivers.brain(config)
    program = opencode.find_claude_code(config)
    if not program or not shutil.which(program):
        raise ReviewError("Claude Code is not installed (npm install -g @anthropic-ai/claude-code): no session can be made", "Claude Code non è installato")
    folder, source, base, *logs = (os.path.join(code.job_dir(code_id), name) for name in (cluefix.REVIEW_DIR, SOURCE_DIR, BASE_DIR, LOG_FILE, SHOW_LOG))
    ours = {model_id}  # what this review has the launcher load: another model that is up at the end is the user's
    try:
        _put_source(job, change, source)
        with series.gpu_lock(note, f"the review of {code_id}"), launcher.guest(launcher.launcher_url(config), config.get("api_key"), ours, note):
            _load(model_id, config)
            shutil.rmtree(folder, ignore_errors=True)
            os.makedirs(folder)
            with open(os.path.join(folder, DIFF_FILE), "wb") as stream:
                stream.write(change.encode("utf-8", "surrogateescape"))
            fsio.write_json(os.path.join(folder, CLUE_FILE), {key: value for key, value in entry.items() if key != "fix"})  # the names of the job and of its batch are nothing of the clue
            model_id, found = _judge(config, model_id, job, (folder, source), logs, note, runner or functools.partial(code._run_session, timeout_s=TIMEOUT_S), ours)
            if found.pop("cut", False):
                other = brain._not_its_doing(model_id, launcher._engine_status(launcher.launcher_url(config), config.get("api_key")), ("ready", "failed", "starting"))
                if other:
                    raise ReviewError(f"{other[0]} while {model_id} read the change, so nothing was judged; run the review again (its logs: {' and '.join(logs)})", other[1])
    finally:
        for tree in (source, base):
            shutil.rmtree(tree, ignore_errors=True)
    record = {**found, "model": model_id, "diff_sha256": result["diff_sha256"], "at": clues._now()}
    fsio.write_json(os.path.join(folder, cluefix.REVIEW_FILE), record)
    return record


def words_of(findings: list) -> str:
    """What blocks a change, as one line for the session that makes it again (`clues fix --again`)."""
    return "; ".join(cluefix._one_line(f"{each['file']}:{each['line']}: {each['what']}") for each in findings)


def _cmd_review(args) -> int:
    refuse_under_executor("review")
    with jobs.sigterm_unwinds():  # a stop puts the brain out and leaves the GPU lock
        found = review(args.code_id, firemine_config.load())
    for says, items in (("", found["findings"]), ("minor: ", found["minor"])):
        for item in items:
            print(f"{says}{item['file']}:{item['line']}: {item['what']}")
    print(f"file: {os.path.join(code.job_dir(args.code_id), cluefix.REVIEW_DIR, cluefix.REVIEW_FILE)}")
    print(f"{found['verdict']} ({found['model']}): {found['what']}")
    if found["verdict"] != "approve":
        if found["findings"]:
            print(f"to have it made again: scripts/overgear clues fix {code.load(args.code_id)['clue']} --again {shlex.quote(words_of(found['findings']))}")
        return REJECTED_CODE
    print(f"to land it: scripts/overgear clues land {args.code_id} --by-review")
    return 0


def register(subparsers) -> None:
    text = "have a fresh session of the brain read the change of a repair of firemine that passed, and keep its verdict (exit code 0: approve, 5: any other verdict, 1: none could be asked for)"
    parser = cli.add_command(subparsers, "review", text, cli.guarded(_cmd_review, ERRORS))
    parser.add_argument("code_id", metavar="code-id", help="the code job (c31), made by `clues fix` and passed")

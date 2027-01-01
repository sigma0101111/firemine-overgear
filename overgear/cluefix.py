"""The repair of a clue of `overgear.clues`: the code job that corrects firemine's own source for it, the proof, the commit and the way back.

What a fix is made of is `fix_of`, from the table `FIX`. `fix` makes a code job of firemine's own source for a clue that one can correct (`overgear.code`, the kind `overgear-fix`), which is proved by the check run again (`replay`) or, for a
clue of what ran, by a new test. `land` commits what passed, once somebody other than its writer has read it (a person, or the fresh session of `overgear.review`, whose approval `_approval` compares with the change), and closes the clue with that commit. `undo`
takes that commit back and opens the clue again. None of them moves how the launcher starts the brain."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from collections.abc import Iterator
from datetime import datetime

from overgear import adopt, batch, bumpadopt, clues, code, codejudge, drivers, fsio, paths, trees
from overgear.campaign import Campaign, CampaignError
from overgear.common import now as _now

# How each clue of `DO` is fixed: the sentence that says what is done in place of a code job, or what its code job is made of (`brief_of`). `proof` is what shows that the job did it: the check that raised the clue,
# run again (`replay`), or a new test, for a clue of what ran, which no change of the code takes back. `italian` says to the user what was corrected; `{engine}` is the first word of the key.
REPLAY, TEST = "replay", "test"
FIX = {"memory-prediction": {
           "proof": REPLAY, "files": ("firemine/matrix.py", "firemine/engines/llama.py", "tests/launcher/test_matrix.py"),
           "correct": "Find which term of the launcher's count of the card's memory is wrong for the starts of the evidence, and correct it. What an engine held (`measured_bytes`) was measured and is right. The check "
                      "accepts a count that is at most 1 GiB over it and 256 MiB under it, for each of these arms and for every other arm of the campaigns.",
           "documents": {"docs/multi-engine.md": ("Cost model (estimates)", "The VRAM the engine will hold")},
           "italian": "il conto della memoria della scheda che il launcher fa prima di avviare un modello"},
       "context-left": "no code fixes it: start a campaign of the model at the larger context",
       "header-keys": {
           "proof": REPLAY, "files": ("firemine/classify.py", "firemine/matrix.py", "tests/launcher/test_classify.py", "tests/launcher/test_matrix.py"),
           "correct": "Find what the engine does with each of these keys. One that changes the memory, the context or the start that the launcher works out is read in `_gguf_params` of firemine/classify.py and used where "
                      f"it counts. One that changes none of them is listed in overgear/clues/{clues.KNOWN_KEYS_FILE} by a person, before such a job is made, and you may not touch that file: when there is one among these, "
                      "or one that you cannot tell (the source of the engine is not in this tree), change nothing and end with the line CHECK-BROKEN that names it and says why.",
           "documents": {"docs/multi-engine.md": ("Classification", "llama.cpp: memory per context token")},
           "italian": "quello che il launcher legge dal file di un modello"},
       clues.NO_DRAFTS: {
           "proof": TEST, "files": ("firemine/matrix.py", "firemine/engines/llama.py", "overgear/drafters.py", "tests/launcher/test_matrix.py", "tests/launcher/test_dflash2.py"),
           "correct": "Find why the engine was started with no drafts for a model that has something to draft with, and correct it where the start is planned: the matrix, the adapter of the engine in firemine/engines, "
                      "or what looks for the drafter in the model's files.",
           "documents": {"docs/multi-engine.md": ("MTP draft vocabulary", "DFlash2 drafter")},
           "italian": "l'avvio di un modello che partiva senza le sue bozze, cioè più lento"},
       clues.NOT_ABLITERATED: "no code fixes it: it waits for the user's words, or for another file of the model",
       "engine-log": {
           "proof": TEST, "files": ("firemine/engines/llama.py", "firemine/matrix.py", "tests/launcher/test_llama.py", "tests/launcher/test_matrix.py"),
           "correct": "Find what in the start that the launcher makes has the engine write this line, and correct that start. The source of the engine is not in this tree: when only the engine can change, that is a person's "
                      "to decide.",
           "documents": {"docs/multi-engine.md": ("Cost model (estimates)", "The VRAM the engine will hold")},
           "italian": "un avvio che faceva scrivere un avviso al motore"},
       "engine-log-unknown": f"name the line by hand in overgear/clues/{clues.PATTERNS_FILE}, with its why",
       "engine-counter": "it is the engine's to change: look for a commit or a pull request with scripts/overgear scout and prscout, or write a patch job",
       "off-card": "it waits for a person: a patch of the engine where the card had room, the launcher's count of the memory where it had none",
       "card-held": "it waits for a person: the program that holds the card has to be closed, or moved to the other GPU",
       "same-start": "it waits for a person: what differs is the machine, and what was compared across the two series is measured again",
       "answer-mark": "it waits for a person: the keys of the file that name its end, or a patch of the engine's reader of chat templates",
       "unexplained-room": {
           "proof": REPLAY, "files": ("overgear/findings/{engine}.json", "overgear/findings.py", "tests/overgear/test_findings.py"),
           "correct": "Give the part a rule in overgear/findings/{engine}.json, the engine's table of findings, or correct the rule that looked at it and let it pass, so that a profile like this one names the part and "
                      "what to try for it.",
           "documents": {"overgear/docs/reference/findings.md": ("A findings table",)},
           "italian": "la ricerca di quello che rallenta un modello"},
       "machine-figure": "it waits for a person: the card has to be measured again, or overgear/native/vram.cpp corrected, and only a run on the card proves either",
       "job-error": {
           "proof": TEST, "files": ("{file}",),
           "correct": "Find why {file} raised this error at the line that the clue names, with the end of the traceback in the evidence, and correct the cause: an error that is caught and passed over is no correction.",
           "documents": {"overgear/docs/CODE-MAP.md": ("The modules of overgear",)},
           "italian": "un errore del programma che fermava un mio lavoro"}}
A_PERSON = "it waits for a person"  # of a kind that is not in `FIX`
# How `clues replay` ends. RAISED, and nothing else, is what the unchanged base of a code job has to give (`checks`: `base_exit`): where the register is behind the code, more is raised than it has (RAISED_BESIDES), and
# every change of the job would fail for what it did not do.
NOT_RAISED, RAISED, NOT_ASKED, RAISED_BESIDES = 0, 4, 5, 6
# What a code job gets of the files that its clue names: how many, and of one that is larger than this its first and its last lines. And the change that a reader refused, in the job that is made in its place.
EVIDENCE_FILES, EVIDENCE_BYTES, EVIDENCE_LINES = 5, 1 << 20, 200
REFUSED_FILE = "refused.diff"
# How many changes of one clue that were refused by their reader are made again, with what the reader found. After them a person looks at it, or what was wrong before the change too keeps it no longer (`overgear.review`).
REDOS = 2
# How the reason of a job begins whose change passed and was refused by who read it.
REFUSED_WHY = "who read its change refused it: "
# Where `overgear.review` keeps the verdict of the fresh session that read the change of a code job: in the job's folder.
REVIEW_DIR, REVIEW_FILE = "review", "REVIEW.json"
# And, beside it, the tests that showed what was wrong with the change. The job that is made in its place has them in its evidence, under this name.
FOUND_TESTS = "found_tests.py"
BUSY_IT = "overgear sta lavorando: premi Ferma, o riprova quando ha finito."
A_PERSON_IT = "Dopo questa riparazione gli stessi file sono cambiati ancora: per toglierla serve una persona."
# What git leaves in its folder while it has something under way.
UNDER_WAY = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply", "sequencer")
# A variable that nothing reads: what is in it makes the checks of a job other ones than those of the job before (`_checks_of`).
ASKED_ENV = "OVERGEAR_ASKED"


# ------------------------------------------------------------------ the fix of a clue

# The key of a `job-error` that `clues.base_error` raises.
_FAILED_CHECK = re.compile(r"check (.+) of (\S+)")


def _erring_file(entry: dict) -> str:
    """The file of ours that the key of a `job-error` names (`clues.job_error`): its second word."""
    return entry["key"].split(" ")[1]


def fix_of(entry: dict) -> str:
    """How the entry is fixed: REPLAY or TEST, by what proves it, when a code job can (`FIX`), else the sentence that says what is done in its place. The room of a part is proved by a test from `clues.LET_PASS_SHARE` on: the
    check raises so much of it whatever rule looks at the part, because the profile that it reads was read without the rule. An error of the program waits for a person where no code job may correct it: in a file of
    `codejudge.FROZEN_OWN`, and in a check that fails with nothing changed."""
    how = FIX.get(clues._rule(entry), A_PERSON)
    if isinstance(how, str):
        return how
    if entry["kind"] == "job-error":
        check = _FAILED_CHECK.fullmatch(entry["key"])
        if check:
            return f"the check {check.group(1)} fails on the unchanged engine: {A_PERSON}"
        return f"no code job may change {_erring_file(entry)}: {A_PERSON}" if codejudge._frozen(_erring_file(entry)) else TEST
    let_pass = entry["kind"] == "unexplained-room" and any((item["numbers"].get("room_share") or 0) >= clues.LET_PASS_SHARE for item in entry["evidence"])
    return TEST if let_pass else how["proof"]


def brief_of(entry: dict) -> dict:
    """What the code job of an entry is made of (`FIX`): its `goal` (what the clue says, what to correct, what has to be true after, the documents that say it), the `files` that are likely involved, the `documents` with
    their headings, and `italian`."""
    name, engine = entry["id"], entry["key"].split(":")[0]
    places = {"{engine}": engine, **({"{file}": _erring_file(entry)} if entry["kind"] == "job-error" else {})}

    def named(text: str) -> str:
        for place, word in places.items():
            text = text.replace(place, word)
        return text

    how = {key: named(value) if isinstance(value, str) else value for key, value in FIX[clues._rule(entry)].items()}
    proof = {REPLAY: f"the check that raised it raises it no more on the same campaigns, nor another of its kind that it did not raise before: `scripts/overgear clues replay {name}`, which overgear runs with your change",
             TEST: "a new test with the numbers of the evidence fails without your change and passes with it. The clue says what ran, and no change takes that back: the test is the proof"}[fix_of(entry)]
    written = "; ".join(f"{path} ({', '.join(headings)})" for path, headings in how["documents"].items())
    goal = [f"The clue `{name}`: {entry['says']}.", how["correct"], f"After it, {proof}.", f"The behaviour is written down in {written}: correct what your change makes wrong there.",
            "The evidence is `clue.json`, the clue with its numbers, and the files that it names, with `--` for each `/` of their paths."]
    return {**how, "files": [named(file) for file in how["files"]], "goal": "\n\n".join(goal)}


def job_of(entry: dict) -> dict | None:
    """The record of the code job that was made for the entry (`fix`), None when none was, or when it is gone: the number of one that was deleted is given to another job, of another clue."""
    try:
        job = code.load(entry["fix"]["code"]) if entry.get("fix") else None
    except code.CodeError:
        return None
    return job if job and job.get("clue") == entry["id"] else None


def next_step(entry: dict) -> str:
    """What comes next for the fix of an open entry: the command, by how far its code job is, or the sentence of `fix_of`."""
    how, job = fix_of(entry), job_of(entry)
    if job and job["state"] == "passed":
        return f'scripts/overgear clues land {job["id"]} --reviewed "<who read it>: <what they saw>"'
    if job and job["state"] not in batch.FINISHED:
        return f"scripts/overgear batch run {entry['fix']['batch']}"
    return f"scripts/overgear clues fix {entry['id']}" if how in (REPLAY, TEST) else how


def _left_out(campaign: Campaign, config: dict, entry: dict, apps: dict) -> list:
    """What the entry's evidence of the campaign names and today's code did not look at, a sentence each. The check raises nothing of it, and that is no word that it is right: a start that the matrix refuses has no
    prediction, a header whose key is no longer seen has none that is unread, a model that the launcher does not read has neither, and a round that is gone has no part."""
    slug = campaign.state["slug"] + "/"
    evidence = [{**item, "file": item["file"].removeprefix(slug)} for item in entry["evidence"] if item["file"].startswith(slug)]
    if entry["kind"] == "unexplained-room":
        read = {(file, f"{where}part {part['part']}") for file, where, _, _, profile_ in clues._profiles_read(campaign) for part in profile_.get("parts") or []}
        return [f"{item['file']} has no {item['where']} any more" for item in evidence if (item["file"], item["where"]) not in read]
    try:
        descriptor = clues._descriptor(clues._intake_model(campaign), config)
    except clues.NotJudged as why:
        return [str(why)]
    if entry["kind"] == "header-keys":
        return [f"the launcher finds no {entry['key']}.{key} in the header" for key in clues._header_keys_of(evidence) if key not in (descriptor["params"].get("present") or [])]
    left = []
    for file in (item["file"] for item in evidence):
        record = campaign._read_json(*file.split("/"))
        try:
            if record is None:
                left.append(f"{file} is gone")
            else:
                clues.predicted_vram(config, record, clues._sizes(campaign), apps)
        except clues.NotJudged as why:
            left.append(f"{file}: {why}")
    return left


def _passed_over(entry: dict, slug: str, config: dict) -> str | None:
    """Why a replay of the entry does not ask the campaign `slug`, None when it does: its dossier is gone, or, for a check that asks the launcher (the other one reads the files of the campaign alone), its model has no
    entry in the registry or no file any more. One that is there and that the launcher does not read is asked: a change of the code can be what made it so."""
    if not clues._exists(slug):
        return "its dossier is gone"
    if clues._judged(entry) == clues.NOW:
        try:
            model = clues._registered(clues._intake_model(Campaign.open(paths.campaign_root(), slug)), config)
        except clues.NotJudged as why:
            return str(why)
        if not os.path.exists(model["path"]):
            return "the model's file is gone"
    return None


def _news(entry: dict | None, clue: dict, slug: str) -> str | None:
    """What the register does not have of `clue`, which the campaign `slug` raises now (`entry` is what it has, None for nothing), None when it has all of it. A closed one is new when `clues.merge` would open it again, and an
    open one with an evidence that it did not have, or with a gap of the memory that became larger by more than a word of the user's on it covers."""
    if entry is None:
        return "the register does not have it"
    why = clues._opens_again(entry, clue, slug)
    if why or entry["status"] != clues.OPEN:
        return why
    known = {(item["file"], item["where"]): item for item in entry["evidence"]}
    for item in clue["evidence"]:
        before = known.get((f"{slug}/{item['file']}", item["where"]))
        if before is None:
            return f"new in it: {item['file']}"
        if entry["kind"] == "memory-prediction" and clues._gap([item]) > clues._gap([before]) + clues.JUDGED_MORE_BYTES:
            return f"the gap is {clues._gib(clues._gap([item]))} now, and one of {clues._gib(clues._gap([before]))} was known"
    return None


def replay(path: str, clue: str, config: dict, note=print) -> int:
    """Run the check that raised the entry `clue` of the register at `path` again, with today's code, on the campaigns that saw it, and return how it ended (NOT_RAISED and its neighbours); `note` gets what it found, a line each.
    Nothing is written. A campaign of which nothing can be asked is passed over (`_passed_over`); in the others everything that the evidence names has to be looked at again (`_left_out`), and what is not is NOT_ASKED,
    also when another campaign answered. The proof of a code job is this, so a change that breaks what the check asks must not pass as one that corrects it, and neither one that corrects it at another's cost: a clue of
    the same kind of what the evidence names (an arm whose memory is counted too small now) is this one raised again, and any other of the kind that the register does not have so (`_news`) is RAISED_BESIDES."""
    register, entry = clues._find(path, clue)
    how = fix_of(entry)
    if how != REPLAY:
        note(f"not judged: {clue} has no replay: {'what ran does not change with the code, and a new test proves its fix' if how == TEST else how}")
        return NOT_ASKED
    asked, raised, besides, left, apps = [], [], [], [], {}
    known, named = {each["id"]: each for each in register["clues"]}, {(item["file"], item["where"]) for item in entry["evidence"]}
    for slug in entry["seen"]:
        why = _passed_over(entry, slug, config)
        if why:
            note(f"passed over: {slug}: {why}")
            continue
        asked.append(slug)
        campaign = Campaign.open(paths.campaign_root(), slug)
        found, not_judged = clues.run_checks(campaign, config)
        for again in (each for each in found if each["kind"] == entry["kind"]):
            name = clues.clue_id(again["kind"], again["key"])
            if name == clue or any((f"{slug}/{item['file']}", item["where"]) in named for item in again["evidence"]):
                raised.append(f"raised again: {clue} in {slug}: {again['says']}")
            elif news := _news(known.get(name), again, slug):
                besides.append(f"raised besides: {name} in {slug} ({news}): {again['says']}")
        whole = [item["why"] for item in not_judged if item["kind"] == entry["kind"] and not item["arms"]]
        left += [f"not judged: {clue} in {slug}: {why}" for why in whole or _left_out(campaign, config, entry, apps)]
    if not asked:
        left = [f"not judged: {clue}: no campaign that saw it can be asked ({', '.join(entry['seen'])})"]
    for line in raised + besides + left or [f"not raised: {clue} in {', '.join(asked)}"]:
        note(line)
    return NOT_ASKED if left else RAISED_BESIDES if besides else RAISED if raised else NOT_RAISED


def _made_jobs() -> Iterator[dict]:
    """The records of the code jobs, the last one first."""
    for name in sorted(filter(code._CODE_ID.fullmatch, clues._names(code.code_root())), key=lambda name: int(name[1:]), reverse=True):
        with contextlib.suppress(code.CodeError):  # one that was cut while it was made
            yield code.load(name)


def _suites_refused() -> str | None:
    """The last code job that its `suites` refused on the unchanged base, None when there is none. They could not run there: whatever is red on a base passes."""
    return next((job["id"] for job in _made_jobs() if job["state"] == "refused" and "check suites " in (job.get("why") or "")), None)


def refusals(clue: str) -> int:
    """How many changes for the clue passed and were refused by who read them."""
    return sum(job.get("clue") == clue and job["state"] == "failed" and (job.get("why") or "").startswith(REFUSED_WHY) for job in _made_jobs())


def reading_of(job: dict) -> dict | None:
    """What the fresh sessions that read the change of the job as it is said of it (`overgear.review`), None when nobody read it."""
    try:
        with open(os.path.join(code.job_dir(job["id"]), REVIEW_DIR, REVIEW_FILE), encoding="utf-8") as stream:
            found = json.load(stream)
        return found if found["verdict"] and found["diff_sha256"] == code._read_result(job["id"], job["attempts"][-1]["n"]).get("diff_sha256") else None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def _found_in(job: dict) -> tuple[str, list]:
    """(the file of the tests that showed what is wrong with the change of the job, the names of those that failed), no name when nobody showed anything."""
    file = os.path.join(code.job_dir(job["id"]), REVIEW_DIR, FOUND_TESTS)
    names = [each["test"] for each in (reading_of(job) or {}).get("findings", []) if each.get("test")]
    return file, names if os.path.isfile(file) else []


def _checks_of(entry: dict, path: str, asked: str, found: tuple[str, list] = ("", [])) -> list:
    """The checks of the entry's code job, the cheapest first: the runner refuses a job at the first that does not do on the unchanged base what it has to, and what a check gave there it keeps for every later job with the
    same check (`batch.PRECHECK_FILE`). That is right for `suites` alone, which take the longest and are red or green by the commit. What the others give is also of the register, of the launcher's files and of the
    dossiers, which change while `HEAD` stays, and a job that was refused would refuse the next one of its clue: `asked`, when `clues fix` was run, makes their words new. Those of `suites` are new after a job that they
    refused (`_suites_refused`), once for all the jobs that follow. The exit code alone says what a base gave, and none has a `base_stdout_matches`: a change that fails such a check is told that nothing was measured
    (`code._measured_note`), and these have a verdict on every change. `found` is what was shown to be wrong in the change that this job makes again (`_found_in`)."""
    refused = _suites_refused()

    def check(name: str, timeout_s: int, *words: str, proof: bool = False, mark: str | None = asked) -> dict:
        return {"name": name, "argv": ["python3", "-m", "overgear.selfcheck", name, "--tree", "{tree}", *words, "--out", "{out}"], "env": {"PYTHONPATH": "{repo}", **({ASKED_ENV: mark} if mark else {})},
                "timeout_s": timeout_s, **({"took_effect": True, "base_exit": RAISED} if proof else {})}

    replayed = [check("replay", 600, "--clue", entry["id"], "--register", os.path.abspath(path), proof=True)] if fix_of(entry) == REPLAY else []
    shown = [check("found-tests", 1800, "--base", "{base_tree}", "--tests", found[0], "--names", ",".join(found[1]))] if found[1] else []
    return [*replayed, *shown, check("new-test", 3600, "--base", "{base_tree}", "--diff", "{diff}", proof=True),
            check("suites", 3600, "--base", "{base_tree}", "--diff", "{diff}", mark=refused and f"after {refused}"), check("brain-start", 300, "--base", "{base_tree}")]


def _evidence_of(entry: dict) -> dict:
    """What the session of the entry's code job reads, a text for each file name: the entry, and the first `EVIDENCE_FILES` files that it names, of a large one the beginning and the end. One that is gone is left out:
    the entry has its numbers."""
    kept = {}
    for file in dict.fromkeys(item["file"] for item in entry["evidence"]):
        try:
            with open(os.path.join(paths.campaign_root(), file), encoding="utf-8", errors="replace") as handle:
                text = handle.read()
        except OSError:
            continue
        lines = text.splitlines(keepends=True)
        if len(text) > EVIDENCE_BYTES and len(lines) > 2 * EVIDENCE_LINES:
            text = "".join([*lines[:EVIDENCE_LINES], f"[... {len(lines) - 2 * EVIDENCE_LINES} lines are left out here ...]\n", *lines[-EVIDENCE_LINES:]])
        kept[file.replace("/", "--")] = text
        if len(kept) == EVIDENCE_FILES:
            break
    return {"clue.json": json.dumps(entry, indent=2, ensure_ascii=False) + "\n", **kept}


def _passed_change(code_id: str) -> tuple:
    """(the code job `code_id`, the record of its last attempt, its change as text) of a job that was made from a clue and passed every check (`code.proved`). CluesError for another job, and for a change that is not, byte for byte, the one that was
    judged."""
    job = code.load(code_id)
    if not job.get("clue"):
        raise clues.CluesError(f"job {code_id} is not made from a clue")
    if not code.proved(job):
        raise clues.CluesError(f"job {code_id} is {code.state_words(job)}: only a change that passed goes on")
    n = job["attempts"][-1]["n"]
    result, file = code._read_result(code_id, n), os.path.join(code._attempt_dir(code_id, n), "diff.patch")
    try:
        with open(file, "rb") as handle:
            change = handle.read()
    except OSError as error:
        raise clues.CluesError(f"cannot read {file}: {error.strerror or error}") from None
    if hashlib.sha256(change).hexdigest() != result.get("diff_sha256"):
        raise clues.CluesError(f"{file} is not the change that was judged: its digest is not the one in result.json")
    return job, result, change.decode("utf-8", "surrogateescape")


def fix(path: str, names: list, driver: str | None, budget_minutes: int, carry: str | None = None, at: str | None = None, again: str | None = None, note=print) -> str:
    """Make a code job of firemine's own source for each open clue of `names`, and one batch of them all, whose id it returns; the register at `path` keeps both (`fix` of an entry). The jobs stand on this repository's
    `HEAD`, or on the commit `at`. `driver` is the one that works on them (None: the configuration's order). `carry` is a job of the one clue whose change passed on another commit: the new job is that change (a `port`),
    built and checked with no session; when a hunk of it does not apply the job is there and has failed. `again` is what who read the change of the one clue's job, which passed, refused in it: that job has failed then,
    and the new one has the words in its goal, the change in its evidence (`REFUSED_FILE`) and the tests that showed them (`FOUND_TESTS`), which a check of it runs. CluesError, and nothing is made, for a clue that no code job fixes, that no check raises any more or whose job is
    not over; and what fails on the way takes away what it made. The register is held for all of it: a check that ends meanwhile waits."""
    names = list(dict.fromkeys(names))
    if carry and len(names) > 1:
        raise clues.CluesError("--carry takes one clue, the one of its job")
    if carry and driver:
        raise clues.CluesError("--carry builds and checks a change that is there: it takes no --driver")
    if again is not None:
        again = _one_line(again)
        if carry:
            raise clues.CluesError("--carry takes the change as it is, and --again asks for another one")
        if len(names) > 1:
            raise clues.CluesError("--again takes one clue, the one whose change was refused")
        if not again:
            raise clues.CluesError("--again says what was refused in the change, in the reader's words")
    batch.check_budget(budget_minutes)
    order, attempts = ([], 0) if carry else drivers.only(driver, len(names))
    base = None
    if at is not None:
        found = trees._run(trees.REPO_ROOT, "rev-parse", "--verify", "--quiet", at + "^{commit}")
        if found.returncode:
            raise clues.CluesError(f"no commit {at!r} in {trees.REPO_ROOT}")
        base = {"pin": found.stdout.strip()}
    with clues._locked(path):
        register = clues.load_register(path)
        entries = [clues._open_entry(path, name, register)[1] for name in names]
        for entry in entries:
            job = job_of(entry)
            if clues.is_gone(entry) or fix_of(entry) not in (REPLAY, TEST):
                raise clues.CluesError(f"{entry['id']}: {clues.what_to_do(entry) if clues.is_gone(entry) else fix_of(entry)}")
            if job and job["id"] != carry and (job["state"] == "passed" and again is None or job["state"] not in batch.FINISHED):
                instead = f', or, when its reader refuses the change, scripts/overgear clues fix {entry["id"]} --again "<what they refused in it>"' if job["state"] == "passed" else ""
                raise clues.CluesError(f"{entry['id']} has a job already, {job['id']}, which is {job['state']}: {next_step(entry)}{instead}")
            if again is not None and (job is None or job["state"] != "passed"):
                raise clues.CluesError(f"{entry['id']} has no change that passed, so none was refused: {next_step(entry)}")
        carried, refused, found, asked = {}, None, ("", []), datetime.now().astimezone().isoformat()
        if carry:
            job, _, change = _passed_change(carry)
            if job["clue"] != names[0]:
                raise clues.CluesError(f"job {carry} is of the clue {job['clue']}, not of {names[0]}")
            carried = {"change": change}
        if again is not None:
            refused, _, change = _passed_change(entries[0]["fix"]["code"])
            found = _found_in(refused)
        made: list = []  # the directories of what was made, for a way out
        said: list = []
        try:
            for entry in entries:
                brief = brief_of(entry)
                more = {**carried, "label": f"the change of {carry}"} if carry else {"label": entry["id"], "evidence": _evidence_of(entry)}
                if refused:
                    brief["goal"] += f'\n\nA change for this clue passed these checks before, and who read it refused it: "{again}". It is `{REFUSED_FILE}` in the evidence: keep what is right in it, and correct what was refused.'
                    more["evidence"][REFUSED_FILE] = change.encode("utf-8", "surrogateescape").decode("utf-8", "replace")
                    if found[1]:
                        brief["goal"] += f" It was run too: {', '.join(f'`{name}`' for name in found[1])} of `{FOUND_TESTS}` in the evidence fail on that change, and pass with yours. overgear runs them."
                        with open(found[0], encoding="utf-8", errors="replace") as stream:
                            more["evidence"][FOUND_TESTS] = stream.read()
                job = code.new("port" if carry else drivers.OWN_KIND, trees.OWN, None, [], brief["goal"], _checks_of(entry, path, asked, found), brief["files"], drivers=order, base=base, clue=entry["id"], **more)
                made.append(code.job_dir(job["id"]))
                if carry and not job["driverless"]:  # no session works on it, so that its batch could only say so after the checks of the base
                    code.set_state(job, "failed", f"the change of {carry} does not apply to {job['tree']['pin'][:12]} ({os.path.join(made[-1], code.CONFLICTS_FILE)})")
                entry["fix"] = {"code": job["id"], "at": _now()}
                said.append(f"job {job['id']} failed: {job['why']}: scripts/overgear clues fix {entry['id']} makes a new job on today's code" if job["why"] else
                            f"job {job['id']}: {entry['id']} on {job['tree']['pin'][:12]}, checked by {', '.join(each['name'] for each in job['checks'])}")
            batch_id = batch.new([entry["fix"]["code"] for entry in entries], [], budget_minutes, attempts)
            made.append(os.path.join(batch.batch_root(), batch_id))
            for entry in entries:
                entry["fix"]["batch"] = batch_id
            if refused:  # so that nobody lands it any more
                code.set_state(refused, "failed", REFUSED_WHY + again)
                said.insert(0, f"job {refused['id']} is failed: {refused['why']}")
            clues._write(path, fsio.write_json, register)
        except BaseException:
            for directory in made:
                code._discard(directory)
            if refused and refused["state"] != "passed":
                code.set_state(refused, "passed")
            raise
    if job["state"] != "failed":
        said += [f"to run it: scripts/overgear batch run {batch_id}",
                 'what passes is read by somebody other than who wrote it (scripts/overgear code diff <job>), and then: scripts/overgear clues land <job> --reviewed "<who read it>: <what they saw>", '
                 'or, when they refuse it: scripts/overgear clues fix <id> --again "<what they refused in it>"']
    for line in said:
        note(line)
    return batch_id


# ------------------------------------------------------------------ the landing of a fix

# `clues.close` in a process of its own (`_close_anew`).
_CLOSING = """
import sys
from overgear import clues

path, clue, commit, repo, now = sys.argv[1:]
try:
    clues.close(path, clue, commit, None, repo, now, print)
except clues.ERRORS as error:
    sys.exit("overgear: %s" % error)
"""


def _one_line(error) -> str:
    return " ".join(str(error).split())


@contextlib.contextmanager
def _nothing_runs(what: str) -> Iterator[None]:
    """Hold the lab for the body of the `with`, which changes the source that every command of overgear runs, under the words `what`. CluesError while a batch holds it, a process runs a series, or a job of a campaign or
    of a duel runs: `improve` holds no lock of a series between two of its steps, and would go on with half of the new code."""
    words = "the source is not changed while {}; try again when it has ended".format
    with batch.hold_lab(what, lambda running: clues.CluesError(words(batch.holder_words(running) + " runs"), BUSY_IT)):
        running = bumpadopt._series_running() + bumpadopt._jobs_running()
        if running:
            raise clues.CluesError(words(" and ".join(running)), BUSY_IT)
        yield


def _landed(repo: str, job: dict) -> str | None:
    """The commit that an earlier `land` of the job made before it was stopped, None when there is none: one after the commit that the job stands on, whose message names the clue and the job. One that was reverted since
    is none, because its change is in no file any more."""
    read = trees._run(repo, "log", "-z", "--format=%H%n%B", f"{job['tree']['pin']}..HEAD")
    commits = [commit.split("\n", 1) for commit in read.stdout.split("\0") if commit] if not read.returncode else []
    made = next((sha for sha, said in commits if f": close clue {job['clue']}\n" in said and f"\nJob: {job['id']}, " in said), None)
    return None if any(f"This reverts commit {made}" in said for _, said in commits) else made


def _commit_change(repo: str, job: dict, change: str, files: list, message: str) -> str:
    """Put the change of the job into the repository, whole or not at all, and commit its `files` alone; the commit's hash. CluesError when it cannot be committed: the files are then as they were."""
    code_id = job["id"]
    applied = trees._run(repo, "apply", "--whitespace=nowarn", "-", text=change)
    if applied.returncode:
        raise clues.CluesError(f"the change of {code_id} does not apply, and nothing is changed: {_one_line(applied.stderr)}")
    try:
        return adopt._commit(repo, files, message)
    except BaseException as error:
        if _landed(repo, job):  # it was stopped after the commit was made: the files are as the commit has them
            raise
        back = trees._run(repo, "apply", "--reverse", "--whitespace=nowarn", "-", text=change)
        if back.returncode:
            raise clues.CluesError(f"the change of {code_id} is not committed ({_one_line(error)}), and is still in {', '.join(files)}: {_one_line(back.stderr)}") from error
        if isinstance(error, adopt.AdoptError):
            raise clues.CluesError(f"the change of {code_id} is not committed, and the files are as they were: {_one_line(error)}") from None
        raise


def _close_anew(path: str, entry: dict, commit: str, now: str, note) -> None:
    """`clues.close` the entry with the commit, in a new process: this one loaded the code of before the change, and its check would raise the clue again. CluesError with what the process said."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (trees.REPO_ROOT, os.environ.get("PYTHONPATH")))), "PYTHONSAFEPATH": "1", "PYTHONIOENCODING": "utf-8"}
    limit = clues.CHECK_S * len(entry["seen"])
    try:
        ended = subprocess.run([sys.executable, "-c", _CLOSING, path, entry["id"], commit, trees.REPO_ROOT, now], env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
                               timeout=limit, check=False)
    except subprocess.TimeoutExpired:
        raise clues.CluesError(f"the closing did not end in {limit} s") from None
    for line in ended.stdout.splitlines():
        note(line)
    if ended.returncode:
        said = [line for line in ended.stderr.splitlines() if line.strip()]
        raise clues.CluesError(said[-1].removeprefix("overgear: ") if said else f"exit code {ended.returncode}")


def _tell_the_owner(campaign: Campaign, line: str) -> None:
    """Put `line` at the end of the user's part of the campaign's CLUES.md, before the details; nothing when there is no such report."""
    path = os.path.join(campaign.dir, clues.DIRECTORY, clues.CLUES_MD_FILE)
    try:
        with open(path, encoding="utf-8") as handle:
            owners, details, rest = handle.read().partition("\n## ")
    except FileNotFoundError:
        return
    clues._write(path, fsio.write_text, f"{owners.rstrip()}\n\n{line}\n{details}{rest}")


def _approval(code_id: str, digest: str) -> str:
    """The words of the fresh session that read the change of the job and approved it (`REVIEW_FILE`, which `overgear.review` writes). CluesError while there is none: no review, another verdict, or one of another change
    than that of the digest."""
    try:
        with open(os.path.join(code.job_dir(code_id), REVIEW_DIR, REVIEW_FILE), encoding="utf-8") as handle:
            found = json.load(handle)
    except (OSError, ValueError):
        found = None
    if not isinstance(found, dict) or found.get("verdict") != "approve" or found.get("diff_sha256") != digest:
        raise clues.CluesError(f"no review approved this change: scripts/overgear review {code_id}")
    return f"{found['model']}, una sessione nuova: {found['what']}"


def land(path: str, code_id: str, reviewed: str | None, now: str, note=print) -> str:
    """Commit the change of the code job `code_id`, which passed, to this repository and close its clue with that commit, whose hash it returns; `reviewed` is `<who read it>: <what they saw>`, None for the
    words of the fresh session that approved it (`_approval`), and stays in the commit.
    Everything is asked first, and a refusal changes nothing: the change is the one that was judged, nothing runs (`_nothing_runs`), `HEAD` is the commit that it was checked on, and its files and the lessons are clean,
    because a commit takes whole files. A commit that fails puts the files back. The clue is closed by today's code (`_close_anew`), its lesson is a second commit, each campaign that saw it is told, and the job's tree is
    removed. When the closing or the second commit fails, or is stopped, the first one stays, and the error (of an interrupt, which goes through, the last line) says what goes on. One that was stopped with no word is run
    again: it finds its commit (`_landed`), whatever was committed since, and goes on from the closing. `note` gets the two commits and the way back, after what could not be told or removed."""
    passed = _passed_change(code_id) if reviewed is None else None
    who, _, saw = " ".join((_approval(code_id, passed[1]["diff_sha256"]) if passed else reviewed).split()).partition(": ")
    if not who or not saw:
        raise clues.CluesError('the review says who read the change and what they saw, "<who>: <what they saw>"')
    job, result, change = passed or _passed_change(code_id)
    entry, repo = clues._open_entry(path, job["clue"])[1], trees.REPO_ROOT
    name, files = entry["id"], sorted({file for each in codejudge._diff_files(change) for file in (each["path"], each["old"]) if file})
    with _nothing_runs(f"the landing of {code_id}"):
        fixed = _landed(repo, job)
        if fixed is None and trees._git(repo, "rev-parse", "HEAD").strip() != job["tree"]["pin"]:
            raise clues.CluesError(f"HEAD moved since {code_id} was checked; scripts/overgear clues fix {name} --carry {code_id}")
        for file in (*(() if fixed else files), clues.LESSONS_FILE):
            adopt._require_clean(repo, file, "change")
        launcher = [file for file in files if file.startswith("firemine/")]
        subjects = (f"fix({'overgear' if [file for file in files if not file.startswith(('firemine/', 'tests/', 'docs/'))] else 'launcher'}): close clue {name}", f"docs(overgear): the lesson of clue {name}")
        closed = False
        try:
            if fixed is None:
                fixed = _commit_change(repo, job, change, files, "\n".join((
                    subjects[0], "", f"Kind: {entry['kind']}", f"Job: {code_id}, " + (f"driver {result['driver']}" if result["driver"] else f"no driver: {job['label']}"),
                    f"Checks passed: {', '.join(check['name'] for check in job['checks'])}", f"Reviewed by {who}: {saw}")))
            _close_anew(path, entry, fixed, now, note)
            closed = True
            lesson = adopt._commit(repo, [clues.LESSONS_FILE], subjects[1])
        except BaseException as error:
            fixed = fixed or _landed(repo, job)
            if fixed is None:
                raise
            why = _one_line(error) or "it was stopped"
            half = (f"clue {name} is closed by {fixed}, and its lesson is not committed: {why}; commit {clues.LESSONS_FILE}" if closed else
                    f"the change of {code_id} is committed as {fixed}, and its clue is open: {why}; scripts/overgear clues close {name} --commit {fixed}")
            if isinstance(error, (*clues.ERRORS, OSError)):
                raise clues.CluesError(half) from None
            note(half)
            raise
        # The one command that takes it back, as he can type it: in any folder, with no editor, and with an author, because git has none on this machine and a plain `git revert` stops half way.
        back = shlex.join(["git", "-C", repo, "-c", f"user.name={trees.AUTHOR[0]}", "-c", f"user.email={trees.AUTHOR[1]}", "revert", "--no-edit", fixed])
        line = (f"Corretto il {datetime.fromisoformat(now):%d/%m/%Y alle %H:%M}: {brief_of(entry)['italian']} (`{name}`).{' Vale dal prossimo riavvio del PC.' if launcher else ''} "
                f"Per tornare indietro: `{back}`.")
        for slug in filter(clues._exists, entry["seen"]):
            try:
                campaign = Campaign.open(paths.campaign_root(), slug)
                campaign.journal("clues", f"clue {name} is closed by {fixed}, the change of the code job {code_id}; reviewed by {who}: {saw}; the way back is {back}")
                _tell_the_owner(campaign, line)
            except (CampaignError, clues.CluesError, OSError) as error:  # it is landed all the same
                note(f"{slug} was not told of it: {_one_line(error)}")
        try:
            trees.remove_tree(job["tree"]["dest"])  # not the base's: another job of the batch may stand on it
        except trees.TreeError as error:
            note(f"the tree of {code_id} is still there: {_one_line(error)}")
        for said in (line, f"landed {fixed}: {subjects[0]}", f"lesson {lesson}: {subjects[1]}", f"the way back: {back}", *(["the launcher runs the old code until it is restarted"] if launcher else [])):
            note(said)
    return fixed


# ------------------------------------------------------------------ the way back of a landing

def taken_back(entry: dict, repo: str) -> bool:
    """Whether the history of `repo` has a commit that takes back the one that closed the entry, whoever made it: `undo`, `scripts/firemine-rescue` or a person. False for a clue that no commit closed, and once another commit
    has closed it."""
    commit = (entry["closed"] or {}).get("commit")
    return bool(commit and trees._git(repo, "log", "-1", "--format=%H", "--fixed-strings", f"--grep=This reverts commit {commit}").strip())


def _under_way(repo: str) -> list:
    """What git has under way in `repo` for somebody, a name of `UNDER_WAY` each."""
    return [mark for mark in UNDER_WAY if os.path.exists(os.path.join(repo, trees._git(repo, "rev-parse", "--git-path", mark).strip()))]


def _revert(repo: str, commit: str) -> None:
    """Take the commit back in a commit of its own. CluesError when that does not go: nothing is changed then."""
    marks = _under_way(repo)
    if marks:  # a revert would be mixed with it, and giving the revert up would end it
        raise clues.CluesError(f"git has something under way in {repo} ({', '.join(marks)}); end it, and run the command again", A_PERSON_IT)
    head = trees._git(repo, "rev-parse", "HEAD")
    dated = {name: value for name, value in trees._environment().items() if name not in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE")}
    try:
        ended = adopt._git(repo, "-c", "revert.reference=false", "revert", "--no-edit", commit, check=False, env=dated)
    finally:  # also when it is stopped (Ctrl-C) in the middle
        marks = _under_way(repo) if trees._git(repo, "rev-parse", "HEAD") == head else []
        if marks:
            adopt._git(repo, "revert", "--abort" if "REVERT_HEAD" in marks else "--quit")
    if ended.returncode:
        raise clues.CluesError(f"{commit} cannot be taken back, and nothing is changed: {_one_line(ended.stderr or ended.stdout)}; a person takes it back by hand", A_PERSON_IT)


def undo(path: str, clue: str, repo: str, now: str, note=print) -> dict:
    """Take back the commit by which `land` closed the clue, with a commit of its own in `repo`, open the clue again and return its entry: `closed` stays, as in `clues.merge`, and so does the lesson, which say what was closed and by
    which commit. Everything is asked first, as `land` asks it, and a refusal changes nothing: the commit is one of `land`'s, nothing runs (`_nothing_runs`) and its files are clean. One that is taken back already, by whoever
    it was (`taken_back`), only has its clue opened, when that is closed still; so a run that was stopped between the two is run again. The last line that `note` gets is the user's."""
    entry = clues._find(path, clue)[1]
    commit = (entry["closed"] or {}).get("commit")
    subject = trees._run(repo, "log", "-1", "--format=%s", commit, "--").stdout.strip() if commit else ""
    if subject not in (f"fix(launcher): close clue {clue}", f"fix(overgear): close clue {clue}"):
        raise clues.CluesError(f"clue {clue} was not closed by `clues land` in {repo}, so there is no repair to take back; the fix of a person is a person's to revert", "Qui non c'è una mia riparazione da togliere.")
    if trees._run(repo, "merge-base", "--is-ancestor", commit, "HEAD").returncode:
        raise clues.CluesError(f"commit {commit} is not in the history of {repo}; run this from the checkout that has it", "Qui non c'è una mia riparazione da togliere.")
    reverted, launcher = False, False
    if not taken_back(entry, repo):
        with _nothing_runs(f"the taking back of the repair of {clue}"):
            if not taken_back(entry, repo):  # again: another one may have ended meanwhile
                files = [file for file in trees._git(repo, "show", "-z", "--no-renames", "--name-only", "--format=", commit).split("\0") if file.strip()]
                launcher = any(file.startswith("firemine/") for file in files)
                for file in files:
                    try:
                        adopt._require_clean(repo, file, "taking back")
                    except adopt.AdoptError as error:
                        raise clues.CluesError(str(error), A_PERSON_IT) from None
                _revert(repo, commit)
                reverted = True
                note(f"taken back {commit}: {trees._git(repo, 'log', '-1', '--format=%H').strip()} (local, not pushed)")
    try:
        with clues._locked(path):
            register, entry = clues._find(path, clue)
            if reverted or entry["status"] != clues.OPEN:
                entry["status"], entry["reopened"] = clues.OPEN, {"campaign": None, "at": now, "why": clues.TAKEN_BACK}
                entry["not_raised"] = {}  # what a check said of the code of before says nothing of today's
                entry.pop("fix", None)
                clues._write(path, fsio.write_json, register)
                note(f"clue {clue} is open again: {clues.TAKEN_BACK}")
    except clues.CluesError as error:
        raise clues.CluesError(f"the repair of {clue} is taken back, and its clue is not open again: {error}; scripts/overgear clues undo {clue}") from None
    note("Era già stata tolta." if not reverted else "Ho tolto la riparazione: vale dal prossimo riavvio del PC." if launcher else "Ho tolto la riparazione.")
    return entry

"""`exams`: code jobs whose answer is known, to find out what each driver can do on this machine.

An exam is a patch firemine already has. The brain (or Claude) is given what the patch's author wrote about it and asked to make it again,
and deterministic checks grade the result. The exam file, `overgear/exams/<id>.json` (`EXAMS_DIR`; the schema is in `overgear/exams/README.md`
and in REFERENCE.md), names the family, the base (the pin and the patches applied before the answer), the answer (a patch of the family's
patch directory), the checks and the speed grade. The goal the driver is given is the mail header of the answer, its `Subject:` and the message
body up to the first line of three dashes, never the diff; for a `port` exam it is the header of the old version of the patch (a file of
`overgear/exams/<id>/`), which is also the change the driver ports onto the new base. A `patch` exam whose answer's message tells how
the change is made has a `goal` of its own. An exam may name `wrong` patches, files of `overgear/exams/<id>/`: each is a mistake that the exam must
be able to tell from a right change.

Four steps, each a command:

- `verify` (once, when an exam is written): builds the base (`<exam>-base`) and the answer (`<exam>-answer`) as variants (`overgear.variants`),
  and checks that the exam can tell a change that took effect from one that did not: the answer passes every check, and every `took_effect`
  check fails on the base. Then it builds the answer with each `wrong` patch on it (`<exam>-wrong-<patch>`), and some check must fail there. The checks
  that need the GPU run inside one `overgear.series.hold_gpu`, the builds and the other checks outside it.
  When all holds it writes `verified` (the date, the two variants' sha256 and the sha256 of the exam file without `verified`, `exam_sha256`) into the exam
  file; otherwise it says which check broke which rule.
- `start` (`run`): for exams that are verified, whose file is still the one that was verified and whose two variants are still the ones that were verified, makes one code job each (`label` is
  the exam's id, `drivers` the one driver of the run), one campaign per model the speed grades measure (`exams-<run>-<model>`, `phases.
  campaign_for_model`: the model's file is hashed once per run), and a batch (`overgear.batch`) of the jobs with one speed entry for each exam that
  has a speed block, the answer's variant being the entry's `old_variant`, with the time budget it is given. Every session of a `local` run is on one registered
  model, the one that the run grades (`model`, else the brain). It writes `<lab>/exams/<run>/RUN.json` and
  starts the batch's runner as a detached job. It builds nothing and takes no GPU. An exam that cannot run now, or whose series cannot be made, refuses the run, or
  with `usable_only` is left out, or runs without its series, and `RUN.json` and the report say so.
- the batch runner does the rest (`overgear.batch`): the attempts, the checks, and an A-B-B-A of the driver's variant against the answer's.
- `report` reads what the run left and writes `<lab>/exams/<run>/EXAMS.md`: the grade of each exam and the share of each kind at grade 2 or more. A job
  that the runner refused before its first attempt says nothing of the driver: it has no grade and is on a line of its own.

What a model may drive is read from its exams (`latest`, the newest run that says it; `passed_kinds`, what each kind came to; `judged_by`, for a kind that has no exam), and `refresh`
verifies again, before a run, the exams that a bump or an edit has made stale.

The grades, each including the one before: 0 nothing usable; 1 some attempt built; 2 the job passed (its checks, the took-effect one among
them) and the A-B-B-A of its variant against the answer's does not say `slower` on any workload; 3 that A-B-B-A says `faster` or `no difference measured` on every
workload (an exam with no speed block has no grade 3). A job that passed and is `slower` than the answer is at grade 1 ("passed, slower"): a driver that makes a port
that is a third slower than the answer has not done what the exam asks, and counted with the successes it would let the model drive its kind (`passed_kinds`).
The A-B-B-A that grades an exam is the newest finished one of its job in any batch of the lab (`_series_of`): a series measured again after the run's own batch, by hand,
says more than the first."""

from __future__ import annotations

import argparse
import contextlib
import email.parser
import email.policy
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime

from firemine import config as firemine_config
from firemine.registry import Registry
from overgear import arms, batch, checks, cli, code, drivers, find, fsio, jobs, launcher, paths, phases, series, stats, trees, variants, workloads
from overgear.campaign import Campaign
from overgear.common import is_int as _is_int, now as _now

# The exam files: next to this module, in the repository. A test points it at a temporary directory.
EXAMS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exams")
RUN_DIR = "exams"
RUN_FILE, REPORT_FILE = "RUN.json", "EXAMS.md"
KINDS = ("patch", "port")
KEYS = ("id", "kind", "family", "flavour", "base_patches", "answer", "change", "files_hint", "checks", "speed", "verified")
OPTIONAL_KEYS = ("goal", "wrong")
SPEED_KEYS = ("model_id", "engine", "options", "config_patch", "context", "workloads")
VERIFIED_KEYS = ("date", "base_variant_sha256", "answer_variant_sha256", "exam_sha256")
# The rules `verify` holds an exam to; the report of a broken one names it.
RULE_ANSWER_PASSES = "the answer passes every check"
RULE_FAILS_ON_BASE = "a took-effect check fails on the unchanged base"
RULE_PORT_CONFLICTS = "the old version of a port does not apply cleanly to the new base"
RULE_WRONG_FAILS = "some check fails for every wrong patch"
_GONE = "no registered model whose file is on the disk"  # what is said of a model that is not `drivers.startable`
_EXAM_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_RUN_ID = re.compile(r"e[0-9]+")
_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_PATCH_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\.patch")
_END_OF_MESSAGE = re.compile(r"^---[ \t]*$", re.MULTILINE)
_PATCH_PREFIX = re.compile(r"^\[PATCH[^\]]*\]\s*")


class ExamError(ValueError):
    pass


class KilledError(RuntimeError):
    """The machine killed a check of `verify` (`code.machine_signal`). It is no `ExamError`, which `verify` answers by taking the exam's record away: a kill is no verdict on the exam."""


# ------------------------------------------------------------------ the exam files

def exam_path(exam_id) -> str:
    if not isinstance(exam_id, str) or not _EXAM_ID.fullmatch(exam_id):
        raise ExamError("no exam %r (an exam's id is lowercase letters and digits separated by single '-')" % (exam_id,))
    return os.path.join(EXAMS_DIR, exam_id + ".json")


def patch_path(exam_id: str, name: str) -> str:
    """The file of the patch `name` that the exam brings (a wrong patch, or the old version that a port starts from): in the directory beside the exam's own file that has its id for a name."""
    return os.path.join(EXAMS_DIR, exam_id, name)


def _strings(where: str, key: str, value) -> None:
    if not isinstance(value, list) or not all(isinstance(each, str) and each for each in value):
        raise ExamError("%s: %s must be a list of non-empty strings, not %r" % (where, key, value))


def _check_answer(where: str, data: dict) -> None:
    answer = data["answer"]
    if not isinstance(answer, str) or not answer.endswith(".patch"):
        raise ExamError("%s: answer must be the path of a .patch file of the repository, not %r" % (where, answer))
    found = os.path.normpath(os.path.join(trees.REPO_ROOT, answer))
    if os.path.dirname(found) != os.path.normpath(trees.FAMILIES[data["family"]].patch_dir):
        raise ExamError("%s: answer %s is not in the patch directory of the %s family (%s): a variant is made of the family's own patches"
                        % (where, answer, data["family"], os.path.relpath(trees.FAMILIES[data["family"]].patch_dir, trees.REPO_ROOT)))
    if os.path.basename(answer) in data["base_patches"]:
        raise ExamError("%s: the answer %s is also one of the base_patches: the base is what comes before it" % (where, os.path.basename(answer)))


def _check_change(where: str, data: dict) -> None:
    change = data["change"]
    if data["kind"] != "port":
        if change is not None:
            raise ExamError("%s: only a port exam has a change (a patch exam has the answer's header), got %r" % (where, change))
        return
    if not isinstance(change, str) or not _PATCH_NAME.fullmatch(change):
        raise ExamError("%s: a port exam needs a change, the old version of the patch: a file of overgear/exams/%s/, named with lowercase letters and digits separated by single '-' "
                        "and '.patch', not %r" % (where, data["id"], change))
    if not os.path.isfile(patch_path(data["id"], change)):
        raise ExamError("%s: the old version of its patch, %s, does not exist (%s)" % (where, change, patch_path(data["id"], change)))


def _check_goal(where: str, data: dict) -> None:
    if "goal" not in data:
        return
    if data["kind"] == "port":
        raise ExamError("%s: only a patch exam has a goal of its own: a port is given the whole change, with the message of its old version" % where)
    if not isinstance(data["goal"], str) or not data["goal"].strip():
        raise ExamError("%s: goal must be what the driver is told to do, a text that is not empty" % where)


def _check_wrong(where: str, data: dict) -> None:
    names = data.get("wrong", [])
    if not isinstance(names, list) or not all(isinstance(name, str) and _PATCH_NAME.fullmatch(name) for name in names) or len(set(names)) != len(names):
        raise ExamError("%s: wrong must be a list without repeats of patch files of overgear/exams/%s/, named with lowercase letters and digits separated by single '-' "
                        "and '.patch', not %r" % (where, data["id"], names))
    for name in names:
        if not os.path.isfile(patch_path(data["id"], name)):
            raise ExamError("%s: its wrong patch %s does not exist (%s)" % (where, name, patch_path(data["id"], name)))


def _check_checks(where: str, data: dict) -> None:
    given = data["checks"]
    if not isinstance(given, list) or not given:
        raise ExamError("%s: an exam needs checks, a list with at least one that can fail" % where)
    try:
        valid = [checks.validate(check) for check in given]
        checks.require_took_effect(valid)
    except checks.CheckError as error:
        raise ExamError("%s: %s" % (where, error)) from None
    names = [check["name"] for check in valid]
    for name in sorted(set(names)):
        if names.count(name) > 1:
            raise ExamError("%s: the check %r is named twice: the names of an exam's checks are unique" % (where, name))


def _check_speed(where: str, speed) -> None:
    if speed is None:
        return
    if not isinstance(speed, dict) or sorted(speed) != sorted(SPEED_KEYS):
        raise ExamError("%s: speed must be null or an object with the keys %s" % (where, ", ".join(SPEED_KEYS)))
    for key in ("model_id", "engine"):
        if not isinstance(speed[key], str) or not speed[key]:
            raise ExamError("%s: speed.%s must be a non-empty string" % (where, key))
    if not isinstance(speed["options"], dict) or not isinstance(speed["config_patch"], (dict, type(None))):
        raise ExamError("%s: speed.options must be an object and speed.config_patch an object or null" % where)
    if not _is_int(speed["context"]) or speed["context"] < 1:
        raise ExamError("%s: speed.context must be a positive whole number of tokens, not %r" % (where, speed["context"]))
    if not isinstance(speed["workloads"], list) or not speed["workloads"] or not all(isinstance(name, str) for name in speed["workloads"]):
        raise ExamError("%s: speed.workloads must be a non-empty list of workload names" % where)


def _check_verified(where: str, verified) -> None:
    if verified is None:
        return
    if (not isinstance(verified, dict) or sorted(verified) != sorted(VERIFIED_KEYS) or not isinstance(verified["date"], str)
            or not _DATE.fullmatch(verified["date"])
            or not all(isinstance(verified[key], str) and _SHA256.fullmatch(verified[key]) for key in VERIFIED_KEYS[1:])):
        raise ExamError("%s: verified must be null or {date: YYYY-MM-DD, base_variant_sha256, answer_variant_sha256, exam_sha256} with 64 hexadecimal digits" % where)


def _validate(data, exam_id: str, path: str) -> dict:
    where = "exam %s (%s)" % (exam_id, path)
    if not isinstance(data, dict):
        raise ExamError("%s is not a JSON object" % where)
    unknown = sorted(set(data) - set(KEYS) - set(OPTIONAL_KEYS))
    if unknown:
        raise ExamError("%s: unknown key %s (the keys are %s, and optionally %s)" % (where, ", ".join(unknown), ", ".join(KEYS), " and ".join(OPTIONAL_KEYS)))
    missing = [key for key in KEYS if key not in data]
    if missing:
        raise ExamError("%s: needs the keys %s" % (where, ", ".join(missing)))
    if data["id"] != exam_id:
        raise ExamError("%s is not the exam %s (its id is %r)" % (path, exam_id, data["id"]))
    if data["kind"] not in KINDS:
        raise ExamError("%s: kind %r is not one of %s" % (where, data["kind"], ", ".join(KINDS)))
    if data["family"] not in trees.FAMILIES:
        raise ExamError("%s: family %r is not one of %s" % (where, data["family"], ", ".join(trees.FAMILIES)))
    if trees.is_llama(data["family"]):
        if data["flavour"] not in variants.FLAVOURS:
            raise ExamError("%s: a %s exam needs a flavour, one of %s, not %r" % (where, data["family"], ", ".join(variants.FLAVOURS), data["flavour"]))
    elif data["flavour"] is not None:
        raise ExamError("%s: a %s exam has no flavour, only llama.cpp does (got %r)" % (where, data["family"], data["flavour"]))
    _strings(where, "base_patches", data["base_patches"])
    _strings(where, "files_hint", data["files_hint"])
    _check_answer(where, data)
    _check_change(where, data)
    _check_goal(where, data)
    _check_checks(where, data)
    _check_wrong(where, data)
    _check_speed(where, data["speed"])
    _check_verified(where, data["verified"])
    return data


def load(exam_id: str, record: bool = True) -> dict:
    """The exam `exam_id`, as its file is written (the checks are validated, not rewritten): `ExamError` for a file that is missing, is not JSON or
    is not an exam. With `record` false the file's `verified` is left out (it reads `None`), whatever it holds: `verify` replaces that record, so a
    record that is not a valid one (an old kind of it) must not stop an exam from being verified again."""
    path = exam_path(exam_id)
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        known = [name[:-len(".json")] for name in sorted(os.listdir(EXAMS_DIR)) if name.endswith(".json")] if os.path.isdir(EXAMS_DIR) else []
        raise ExamError("no exam %s (%s does not exist; the exams are %s)" % (exam_id, path, ", ".join(known) or "none")) from None
    except (OSError, ValueError) as error:
        raise ExamError("exam %s: cannot read %s: %s" % (exam_id, path, getattr(error, "strerror", None) or error)) from None
    if not record and isinstance(data, dict) and "verified" in data:
        data = {**data, "verified": None}
    return _validate(data, exam_id, path)


def _exam_ids() -> list[str]:
    """The ids of the exams that have a file in `EXAMS_DIR` now, whether it can be read or not. None when the directory is missing."""
    try:
        return [name[:-len(".json")] for name in sorted(os.listdir(EXAMS_DIR)) if name.endswith(".json")]
    except FileNotFoundError:
        return []


def catalog(record: bool = True) -> list[dict]:
    """Every exam of `EXAMS_DIR`, by id (`load`, with its `record`). A directory that is missing or holds no exam file gives an empty list."""
    return [load(exam_id, record) for exam_id in _exam_ids()]


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def exam_sha256(exam: dict) -> str:
    """The digest of the exam as `verify` proved it: its JSON without `verified` (`json.dumps` with sorted keys), so that a check, a base patch, the
    answer or any other word of the file that is edited afterwards is seen by `start`. `wrong` and `change` count with the text of their patches in place of the names alone:
    another mistake under the same name is not what was proved."""
    content = {key: value for key, value in exam.items() if key != "verified"}
    if "wrong" in content:
        content["wrong"] = {name: _text_sha256(patch_text(exam, name)) for name in content["wrong"]}
    if content["change"] is not None:
        content["change"] = {content["change"]: _text_sha256(change_text(exam))}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode("utf-8")).hexdigest()


def _write(exam: dict) -> None:
    """The exam file, whole, in the knob files' style (`indent=1`, a newline at the end)."""
    path = exam_path(exam["id"])
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(exam, indent=1, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


# ------------------------------------------------------------------ the goal

def _read_text(path: str) -> str:
    with open(path, encoding="utf-8", errors="surrogateescape") as stream:
        return stream.read()


def _header(text: str, what: str) -> str:
    """The `Subject:` (without `[PATCH n/m]`, on one line) and the message of a `git format-patch` text, up to its first line of three dashes."""
    found = _END_OF_MESSAGE.search(text)
    if not found:
        raise ExamError("%s has no line of three dashes that ends the message: it is not the output of git format-patch, and its message cannot be "
                        "told from its diff" % what)
    message = email.parser.Parser(policy=email.policy.default).parsestr(text[:found.start()])
    subject = " ".join(str(message["Subject"] or "").split())
    if not subject:
        raise ExamError("%s has no Subject" % what)
    body = str(message.get_payload()).strip()
    return _PATCH_PREFIX.sub("", subject) + ("\n\n" + body if body else "")


def answer_name(exam: dict) -> str:
    """The file name of the answer in the family's patch directory."""
    return os.path.basename(exam["answer"])


def patch_text(exam: dict, name: str) -> str:
    """The patch `name` that the exam brings (`patch_path`). A wrong one is a few words that say the mistake, then the diff that puts it into the answer's tree."""
    try:
        return _read_text(patch_path(exam["id"], name))
    except OSError as error:
        raise ExamError("exam %s: cannot read its patch %s: %s" % (exam["id"], patch_path(exam["id"], name), error.strerror or error)) from None


def change_text(exam: dict) -> str | None:
    """The change a `port` exam gives the driver, the old version of the patch; `None` for a `patch` exam."""
    return patch_text(exam, exam["change"]) if exam["kind"] == "port" else None


def goal(exam: dict) -> str:
    """What the driver is told to do: the exam's own `goal` when it has one (a `patch` exam whose answer's message tells how the change is made), else
    the mail header of the answer (a `patch` exam) or of the old version of the patch (a `port` exam), its subject and its message, never the diff."""
    if "goal" in exam:
        return exam["goal"].strip()
    if exam["kind"] == "port":
        return _header(change_text(exam), "the old version of the patch, %s," % patch_path(exam["id"], exam["change"]))
    path = os.path.join(trees.REPO_ROOT, exam["answer"])
    try:
        return _header(_read_text(path), "the answer %s" % exam["answer"])
    except OSError as error:
        raise ExamError("exam %s: cannot read the answer %s: %s" % (exam["id"], path, error.strerror or error)) from None


# ------------------------------------------------------------------ verify

def variant_ids(exam: dict) -> tuple:
    """(the base variant's id, the answer variant's id): `<exam>-base` and `<exam>-answer`."""
    return exam["id"] + "-base", exam["id"] + "-answer"


def wrong_id(exam: dict, name: str) -> str:
    """The id of the variant that is the answer with the wrong patch `name` on it: `<exam>-wrong-<name without .patch>`."""
    return "%s-wrong-%s" % (exam["id"], name[:-len(".patch")])


def _build(exam: dict, variant_id: str, patches: list[str], root: str, note, mistake: str | None = None) -> dict:
    """The tree of `patches` over the pin, with the text of a wrong patch on it (`mistake`), built as variant `variant_id` (the tree in `variants.tree_dir`, beside the variant: the
    layout of a code job's, which lets ccache find the objects of one tree in another's build; an earlier tree of it is removed first, and the variant's `build/` stays, so a second
    build is incremental)."""
    destination = variants.tree_dir(variant_id)
    trees.remove_tree(destination)
    tree = trees.make_tree(exam["family"], destination, patches)
    if mistake is not None:
        trees.apply_change(destination, mistake)  # it applies: `_prove` asked before the first of them was built
    try:
        return variants.build(exam["family"], tree, variant_id, exam["flavour"], True, note=note, root=root, run=code.bounded_run(step="exam build %s" % variant_id))
    except subprocess.TimeoutExpired:
        raise variants.VariantError("the build of variant %s timed out after %g s" % (variant_id, code.BUILD_TIMEOUT_S)) from None


def _run(check: dict, variant: dict, base: dict, config: dict) -> dict:
    """`check` on `variant`, beside the exam's `base`, which `{base_bin}` and `{base_tree}` name as they do in the batch that runs the exam's job. A check that the machine killed (`code.machine_signal`: the OOM
    killer, a memory guard) has no result, whatever it was run for: it did not fail on the base as a check must, it saw no mistake in a wrong patch, and the answer is not to blame. `KilledError` then."""
    result = checks.run(check, variant, config, os.path.join(variants.variant_dir(variant["id"]), "checks"), base_variant=base)
    killed = code.machine_signal(result["exit"], check)
    if killed:
        raise KilledError("check %s was killed by signal %d on %s (%s): the machine ended it (the OOM killer, a memory guard)" % (check["name"], killed, variant["id"], result["log"]))
    return result


def _try(check: dict, variant: dict, base: dict, config: dict, rule: str, broken: list[str], expect_pass: bool) -> None:
    """Runs `check` on `variant` and appends to `broken` what is wrong when it does not do what `rule` says: pass (`expect_pass`) or fail (with the exit code
    the check's `base_exit` names, and the measurement its `base_stdout_matches` asks for, when it names them)."""
    try:
        result = _run(check, variant, base, config)
    except checks.CheckError as error:
        broken.append("check %s breaks the rule \"%s\": it cannot run on %s: %s" % (check["name"], rule, variant["id"], error))
        return
    if expect_pass and not result["passed"]:
        broken.append("check %s breaks the rule \"%s\": it does not pass on %s: %s (%s)" % (check["name"], rule, variant["id"], result["why"], result["log"]))
    elif not expect_pass and result["passed"]:
        broken.append("check %s breaks the rule \"%s\": it passes there, on %s, so it cannot show that a change took effect (%s)"
                      % (check["name"], rule, variant["id"], result["log"]))
    elif not expect_pass and result["exit"] is None:
        broken.append("check %s breaks the rule \"%s\": it did not finish on %s (%s), and a check that does not finish has not failed as a check "
                      "on the unchanged base must" % (check["name"], rule, variant["id"], result["why"]))
    elif not expect_pass and "base_exit" in check and result["exit"] != check["base_exit"]:
        broken.append("check %s breaks the rule \"%s\": it exited %d on %s, and its base_exit says %d (%s), so it did not fail the way that shows a change took effect"
                      % (check["name"], rule, result["exit"], variant["id"], check["base_exit"], result["log"]))
    elif not expect_pass and checks.measure_problem(check, result):
        broken.append("check %s breaks the rule \"%s\": %s" % (check["name"], rule, checks.measure_problem(check, result)))


def _caught(exam: dict, name: str, variant: dict, base: dict, valid: list[dict], config: dict, note, hold=None) -> bool:
    """Whether one of the checks `valid`, which pass on the answer, fails on `variant`, the answer with the wrong patch `name` on it. The first that fails is enough and is told to
    `note`. A check that cannot run or does not finish there has not failed: a card that hung says nothing of the patch."""
    for check in valid:
        launcher.check_held(hold)
        try:
            result = _run(check, variant, base, config)
        except checks.CheckError:
            continue
        if result["exit"] is not None and not result["passed"]:
            note("exam %s, wrong patch %s: check %s fails, as it must: %s" % (exam["id"], name, check["name"], result["why"]))
            return True
    return False


def _applies(text: str, variant: dict) -> bool:
    """Whether the patch `text` applies to the tree of `variant` without a rejected hunk: `git apply --check`, which changes nothing (the
    tree is not touched, as `trees.apply_change` would touch it)."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")} | {"LC_ALL": "C"}
    done = subprocess.run(["git", "-C", variant["tree"]["dest"], "apply", "--check", "--whitespace=nowarn", "-"], input=text,
                          capture_output=True, encoding="utf-8", errors="surrogateescape", env=env)
    return done.returncode == 0


def _discard(variant_id: str) -> None:
    """Deletes a variant, tree and build."""
    trees.remove_tree(variants.tree_dir(variant_id))
    shutil.rmtree(os.path.dirname(variants.variant_dir(variant_id)))


def _record(exam_id: str, proved: str, verified: dict | None) -> None:
    """Writes what a verification found into the exam's file: its record, or `null`, so that `start` refuses the exam (the record that is there describes variants that no longer pass).

    `proved` is the `exam_sha256` of the exam that was verified. That took minutes, and the file or one of its wrong patches may have been saved, merged or removed since: a file that is not
    that exam any more stays as it is, and ExamError says so."""
    try:
        exam = load(exam_id, record=False)
        same = exam_sha256(exam) == proved
    except ExamError:  # it is gone, or half written
        same = False
    if not same:
        raise ExamError("exam %s was changed while it was verified: its file is not the exam that was tried, and it stays as it is: run `scripts/overgear exams verify %s` again"
                        % (exam_id, exam_id))
    _write({**exam, "verified": verified})


def verify(exam_id: str, config: dict, root: str = "/", note=print) -> dict:
    """Proves the exam and records it: builds the base and the answer variants, then every check on the answer must pass, every `took_effect`
    check must fail on the base (a check that does not finish there has not failed), and for a `port` exam the old version of the patch must not
    apply cleanly to the base (`git apply --check`: a clean one needs no driver, and is not a port). For each `wrong` patch the answer is built with it, and
    some check must fail there: a mistake that passes every check would pass in a driver's hands too. The checks that need the GPU run inside one
    `series.hold_gpu`, the builds and the other checks outside it; once a rule has broken the GPU is not taken for the rest. When every rule holds,
    `verified` (`date`, `base_variant_sha256`, `answer_variant_sha256`, `exam_sha256`) is written into the exam file and returned, and the wrong variants are
    deleted (when one does not they stay, with the logs of their checks). An exam that was changed while it was verified keeps its file as it is, and `ExamError` says so (`_record`). Otherwise `ExamError` names each check or rule that broke, and the exam is not verified any more: `verified` is `null` in its file (also after a build that fails), so that an
    exam that has stopped passing does not run on an old record. What says nothing of the exam ends the call with its own error and leaves the file as it was: a launcher that does not answer or dropped the reservation, a check
    that the machine killed when no rule had broken yet (`KilledError`), a build that it ended (`code.machine_ended`). `root` is the root of the procfs the number of build jobs is read from."""
    exam = load(exam_id, record=False)
    proved = exam_sha256(exam)
    try:
        verified = {**_prove(exam, config, root, note), "exam_sha256": proved}
    except (ExamError, variants.VariantError, trees.TreeError) as error:
        if not (isinstance(error, variants.VariantError) and code.machine_ended(error)):
            try:
                _record(exam_id, proved, None)
            except ExamError as changed:
                raise ExamError("%s\n%s" % (error, changed)) from None
        raise
    try:
        _record(exam_id, proved, verified)
    finally:
        for name in exam.get("wrong", []):  # judged: they are of no use to a run, and a llama.cpp build is 640 MB
            _discard(wrong_id(exam, name))
    note("exam %s verified: base %s, answer %s" % (exam_id, verified["base_variant_sha256"][:12], verified["answer_variant_sha256"][:12]))
    return verified


def _prove(exam: dict, config: dict, root: str, note) -> dict:
    """The verification itself: the exam's record without `exam_sha256` when every rule holds, else ExamError. It writes nothing into the exam's file."""
    goal(exam)  # the header the driver is given must be there to be read (and so must the old version of a port): refused here, before a build
    valid = [checks.validate(check) for check in exam["checks"]]
    wrong = {name: patch_text(exam, name) for name in exam.get("wrong", [])}
    base_id, answer_id = variant_ids(exam)
    answer_patches = exam["base_patches"] + [answer_name(exam)]
    base = _build(exam, base_id, exam["base_patches"], root, note)
    answer = _build(exam, answer_id, answer_patches, root, note)
    broken: list[str] = []
    if exam["kind"] == "port" and _applies(change_text(exam), base):
        broken.append("the exam breaks the rule \"%s\": the old version %s applies cleanly to %s, so no driver is needed and the job would be "
                      "driverless: it is not a port exam" % (RULE_PORT_CONFLICTS, exam["change"], base["id"]))
    for name, text in wrong.items():
        if not _applies(text, answer):
            broken.append("the exam breaks the rule \"%s\": %s does not apply to the tree of %s, so it is not tried: make it again from that tree" % (RULE_WRONG_FAILS, name, answer["id"]))

    def run(gpu: bool, hold=None) -> None:
        """Every check that needs the GPU (`gpu`) or none. Inside the hold, the reservation `hold` is looked at before each check: a check that runs after the launcher dropped it ran
        beside whatever the launcher loaded for the next request, and its verdict on the exam is no verdict (`launcher.check_held`: `LauncherError`, the exam stays as it was)."""
        for check in valid:
            if check["gpu"] != gpu:
                continue
            launcher.check_held(hold)
            _try(check, answer, base, config, RULE_ANSWER_PASSES, broken, expect_pass=True)
            if check["took_effect"]:
                launcher.check_held(hold)
                _try(check, base, base, config, RULE_FAILS_ON_BASE, broken, expect_pass=False)

    unseen: dict[str, dict] = {}  # the wrong variants that no check has failed for yet
    needs_gpu = any(check["gpu"] for check in valid)

    def catch(gpu: bool, hold=None) -> None:
        """The same checks on the wrong variants, once the exam's other rules hold for them: one that fails is enough for a wrong patch, and one that every check has passed breaks the rule."""
        if broken:
            return
        for name, variant in list(unseen.items()):
            if _caught(exam, name, variant, base, [check for check in valid if check["gpu"] == gpu], config, note, hold):
                del unseen[name]
            elif gpu == needs_gpu:  # these were the last checks; said now, and not after the last patch, because the machine may kill a check on the next one
                broken.append("the exam breaks the rule \"%s\": none fails on %s, so the exam takes the mistake of %s for a right change (%s)"
                              % (RULE_WRONG_FAILS, variant["id"], name, os.path.join(variants.variant_dir(variant["id"]), "checks")))

    left: list[str] = []  # why a part of the checks was not run, for the answer that names the broken rules

    @contextlib.contextmanager
    def until_a_kill():
        """The checks of the block end at one that the machine killed. When no rule has broken nothing is known of the exam (`KilledError`); one that has is broken whatever the checks that are left would say."""
        try:
            yield
        except KilledError as error:
            if not broken:
                raise KilledError("exam %s: %s, which says nothing about the exam, and its file stays as it was: run `scripts/overgear exams verify %s` again" % (exam["id"], error, exam["id"])) from None
            left.append("  (the rest was not run: %s)" % error)

    with until_a_kill():
        run(gpu=False)
    if broken and needs_gpu and not left:
        left.append("  (the checks that need the GPU were not run: a rule was broken already)")
    if not broken:
        unseen.update({name: _build(exam, wrong_id(exam, name), answer_patches, root, note, text) for name, text in wrong.items()})
        with until_a_kill():
            catch(gpu=False)
        if needs_gpu:
            with series.hold_gpu(config, "exams verify %s" % exam["id"], note) as hold:
                with until_a_kill():
                    run(gpu=True, hold=hold)
                    catch(gpu=True, hold=hold)
                launcher.confirm(hold)  # asked now: the thread that renews the reservation may see a drop only after the last check has had its verdict
                launcher.check_held(hold)
    if broken:
        lines = ["  - " + line for line in broken] + left
        raise ExamError("exam %s is not verified: %d %s broken\n%s" % (exam["id"], len(broken), "rule is" if len(broken) == 1 else "rules are",
                                                                         "\n".join(lines)))
    return {"date": datetime.now().astimezone().date().isoformat(), "base_variant_sha256": base["sha256"], "answer_variant_sha256": answer["sha256"]}


# ------------------------------------------------------------------ the runs

def exams_root() -> str:
    return os.path.join(paths.lab_root(), RUN_DIR)


def run_dir(run_id: str) -> str:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ExamError("no run %r (the ids of exam runs look like e1, e2, ...)" % (run_id,))
    return os.path.join(exams_root(), run_id)


def load_run(run_id: str) -> dict:
    """The `RUN.json` of the run."""
    path = os.path.join(run_dir(run_id), RUN_FILE)
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        raise ExamError("no run %s (%s does not exist)" % (run_id, path)) from None
    except (OSError, ValueError) as error:
        raise ExamError("run %s: cannot read %s: %s" % (run_id, path, getattr(error, "strerror", None) or error)) from None
    if not isinstance(data, dict) or data.get("id") != run_id:
        raise ExamError("%s is not the record of run %s" % (path, run_id))
    return data


def _make_run_dir() -> str:
    """A new `<lab>/exams/e<N>` (the next number after the highest), made under a lock so that two calls never get the same one."""
    root = exams_root()
    os.makedirs(root, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        numbers = [int(name[1:]) for name in os.listdir(root) if _RUN_ID.fullmatch(name)]
        directory = os.path.join(root, "e%d" % (max(numbers, default=0) + 1))
        os.mkdir(directory)
        return directory
    finally:
        os.close(fd)


def _select(only: list[str] | None) -> list[dict]:
    """The exams a run covers: `only` (ids), or all of the catalog; by id, each once."""
    every = catalog()
    if not every:
        raise ExamError("no exams: %s holds none" % EXAMS_DIR)
    if only is None:
        return every
    wanted = {load(exam_id)["id"] for exam_id in only}  # a name that is no exam is refused here, with the exams there are
    chosen = [exam for exam in every if exam["id"] in wanted]
    if not chosen:
        raise ExamError("no exams selected: --only names none")
    return chosen


def _require_verified(chosen: list[dict]) -> None:
    """Refuses an exam that is not verified, one whose file is not the one that was verified (an edited check, base patch or answer), whose
    variants are not the ones that were verified (a rebuilt tree, a deleted variant), or whose variants were built at another pin or from other patch files than the family
    has now (`trees.stale`: a bump was adopted, or a patch edited, since): the job of a run is made at the pin and with the patch files of the day it starts, and the series
    of its speed entry compares it with the variant that was built when the exam was verified."""
    for exam in chosen:
        if exam["verified"] is None:
            raise ExamError("exam %s is not verified: run `scripts/overgear exams verify %s` first" % (exam["id"], exam["id"]))
        again = "run `scripts/overgear exams verify %s` again" % exam["id"]
        if exam_sha256(exam) != exam["verified"]["exam_sha256"]:
            raise ExamError("exam %s changed since it was verified (the sha256 of its file, without the record, is %s, the record says %s): %s"
                            % (exam["id"], exam_sha256(exam)[:12], exam["verified"]["exam_sha256"][:12], again))
        for variant_id, which, key in zip(variant_ids(exam), ("base", "answer"), VERIFIED_KEYS[1:]):
            try:
                found = variants.load(variant_id)
            except variants.VariantError as error:
                raise ExamError("exam %s: the %s variant cannot be used (%s): %s" % (exam["id"], which, error, again)) from None
            if found["sha256"] != exam["verified"][key]:
                raise ExamError("exam %s: the %s variant changed since it was verified (its sha256 is %s, the record says %s): %s"
                                % (exam["id"], which, found["sha256"][:12], exam["verified"][key][:12], again))
            stale = trees.stale(found["tree"])  # the job is made at the pin and with the patch files of now, and its series compares it with this variant
            if stale:
                raise ExamError("exam %s: the %s variant was built from a tree that a tree made now would not be (%s), so the series would compare two sources: %s"
                                % (exam["id"], which, stale, again))


def _without_model(exam: dict, config: dict) -> str | None:
    """Why the checks of the exam cannot run: one of them is given the path of a registered model (`{model:<id>}`) that is not `drivers.startable`. None when they can."""
    for check in exam["checks"]:
        for word in [*check["argv"], *check.get("env", {}).values()]:
            for token in checks._PLACEHOLDER.findall(word):
                if token.startswith("model:") and not drivers.startable(config, token[len("model:"):]):
                    return "exam %s: its check %s needs the model %s, which is %s" % (exam["id"], check["name"], token[len("model:"):], _GONE)
    return None


def _refusal(exam: dict) -> str | None:
    """Why `_require_verified` refuses the exam, None when it does not."""
    try:
        _require_verified([exam])
    except ExamError as error:
        return str(error)
    return None


def _unusable(exam: dict, config: dict) -> str | None:
    """Why the exam cannot run now, None when it can."""
    return _without_model(exam, config) or _refusal(exam)


def usable(config: dict) -> tuple[list[str], dict[str, str]]:
    """The exams of the catalog that can run now, and why each of the others cannot: a check needs a model that is gone, or the exam is not verified as it is now (`_require_verified`)."""
    whys = {exam["id"]: _unusable(exam, config) for exam in catalog()}
    return [exam_id for exam_id, why in whys.items() if why is None], {exam_id: why for exam_id, why in whys.items() if why is not None}


def _content(path: str) -> bytes:
    with open(path, "rb") as stream:
        return stream.read()


def _committed(path: str) -> bytes | None:
    """What the file `path` is in the last commit of its repository, None when it is not in it."""
    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")} | {"LC_ALL": "C"}
    done = subprocess.run(["git", "-C", os.path.dirname(path), "show", "HEAD:./" + os.path.basename(path)], capture_output=True, env=env)
    return done.stdout if done.returncode == 0 else None


def _edited(exam: dict) -> bool:
    """Whether somebody is at work on the exam: its file, apart from its record, or one of the patches that it brings is not the committed one."""
    committed = _committed(exam_path(exam["id"]))
    if committed is None or {**json.loads(committed), "verified": None} != {**exam, "verified": None}:
        return True
    brought = [*exam.get("wrong", []), *([exam["change"]] if exam["change"] else [])]
    return any(_committed(path) != _content(path) for path in (patch_path(exam["id"], name) for name in brought))


def _recorded(exam_id: str) -> bool:
    """Whether the exam's file is the committed one but for its record. One that is gone or cannot be read is not."""
    try:
        exam = load(exam_id)
    except ExamError:
        return False
    path = exam_path(exam_id)
    return not _edited(exam) and _committed(path) != _content(path)


def _proved_with(exam: dict) -> str:
    """The digest of what a verification of the exam that begins now is made of: the exam (`exam_sha256`), the pin of its family and the patch files of its trees (what `trees.stale` looks at)."""
    try:
        made_of = [trees.pin(exam["family"]), *(each["sha256"] for each in trees.patch_files(trees.FAMILIES[exam["family"]].patch_dir, [*exam["base_patches"], answer_name(exam)]))]
    except (OSError, trees.TreeError) as error:  # a patch that is gone, say: the verification fails on it
        made_of = [str(error)]
    return hashlib.sha256("\n".join([exam_sha256(exam), *made_of]).encode("utf-8", "surrogateescape")).hexdigest()


def _take_turn(exam_id: str, seen: dict[str, str], config: dict, note) -> None:
    """The turn of an exam in `refresh`. `seen` keeps what each exam was when its turn began (`_proved_with`, or why it could not be read), and one that is still that gets no second one."""
    before = seen.get(exam_id)
    try:
        exam = load(exam_id)
        seen[exam_id] = _proved_with(exam)
        if before == seen[exam_id] or _without_model(exam, config) or not _refusal(exam):  # one whose model is gone cannot run, whatever its record says
            return
        if _edited(exam):
            note("exam %s has an uncommitted change: it is not verified again, and a run leaves it out" % exam_id)
        else:
            verify(exam_id, config, note=note)
    except (ExamError, KilledError, variants.VariantError, trees.TreeError) as error:
        seen.setdefault(exam_id, str(error))
        if before != str(error):
            note(str(error))


def refresh(config: dict, note) -> list[str]:
    """Verifies again every exam that only its record keeps from running (it has none, or the file, the variants, the pin or the patches are not the ones it names), and returns the exam
    files whose record is not the committed one after it, for the caller to commit: the records that it made or took away, and those of a refresh that was cut before they were committed.

    An exam that does not pass, does not build or was killed is noted, and it stays one that cannot run. One with an uncommitted change, its record apart, is somebody's work: it is neither
    verified nor returned. The verifications take long, and people and merges change the files meanwhile: each exam is read when its turn comes, one that changed since, or whose family's pin or
    patches did, during its own verification or another's, gets one more turn after the last, and one that is new by then gets its own (a merge may have changed or brought it, and a run that left
    it out would be the last word on it: `latest`), and what is returned is asked of the files as they are at the end. A launcher that does not give the card says nothing of any exam: its error
    ends the refresh. No batch runs beside it (`batch.hold_lab`; ExamError while something else holds the lab), and the lab is free again when it returns, for the batch of the exams. The checks
    take the GPU, so the caller runs under `jobs.sigterm_unwinds()`, as `exams verify`."""
    with batch.hold_lab("the refresh of the exams", lambda running: ExamError(
            "%s is being run by another process: the exams are verified again when it has ended" % batch.holder_words(running))):
        seen: dict[str, str] = {}
        for exam in catalog():
            _take_turn(exam["id"], seen, config, note)
        for exam_id in _exam_ids():
            _take_turn(exam_id, seen, config, note)
        return [exam_path(exam_id) for exam_id in _exam_ids() if _recorded(exam_id)]


def _takes_hours(model_id: str, config: dict) -> bool:
    """Whether a speed series on the model would hold the GPU for hours: it does not fit the card and the RAM (`find.fit`), so its weights are read from the disk all the time. A series of such a
    model took 257 minutes."""
    size = sum(os.path.getsize(path) for path in Registry(config["data_dir"]).get(model_id)["descriptor"]["files"])
    return find.fit(size, *find.machine_bytes(config)) == "disk"


def _without_series(chosen: list[dict], config: dict, usable_only: bool) -> dict[str, str]:
    """The exams whose speed series the run does not make, each with the reason. With `usable_only`: one whose model is gone, and one whose series would take hours (`_takes_hours`). Without it
    every series is made, and ExamError for one whose model is gone."""
    found = {}
    for exam in chosen:
        model = exam["speed"] and exam["speed"]["model_id"]
        if model and not drivers.startable(config, model):
            if not usable_only:
                raise ExamError("exam %s: its speed grade is on the model %s, which is %s; `--usable-only` runs the exam without its series" % (exam["id"], model, _GONE))
            found[exam["id"]] = "its model %s is %s" % (model, _GONE)
        elif model and usable_only and _takes_hours(model, config):
            found[exam["id"]] = "its model %s is larger than the card and the RAM, and the series would hold the GPU for hours" % model
    return found


def _prepare(chosen: list[dict]) -> tuple[dict, dict]:
    """(goal, change) of every exam of the run by id, read before anything is made, and the speed arms checked as the series would check them
    (`arms.check_spec`: the engine, the config patch, the workloads it knows and that a Strata engine may run): what would stop the run after a
    campaign's model was hashed, which takes minutes, stops it here."""
    goals, changes = {}, {}
    for exam in chosen:
        speed = exam["speed"]
        if speed is not None:
            unknown = [name for name in speed["workloads"] if name not in workloads.WORKLOADS]
            if unknown:
                raise ExamError("exam %s: speed.workloads names %s, which %s not a workload (the workloads are %s)"
                                % (exam["id"], ", ".join(unknown), "is" if len(unknown) == 1 else "are", ", ".join(workloads.WORKLOADS)))
            try:
                arms.check_spec(arms.ArmSpec(name="old", model_id=speed["model_id"], engine=speed["engine"], options=dict(speed["options"]), extra_argv=[],
                                             env={}, workloads=list(speed["workloads"]), config_patch=speed["config_patch"],
                                             variant=variant_ids(exam)[1]))
            except arms.ArmError as error:
                raise ExamError("exam %s: its speed arm would be refused: %s" % (exam["id"], error)) from None
        goals[exam["id"]], changes[exam["id"]] = goal(exam), change_text(exam)
    return goals, changes


def _models(chosen: list[dict]) -> dict:
    """model id -> context, for the models the speed grades of `chosen` measure. A model has one campaign, so one context: two exams that ask for
    two are refused."""
    found: dict = {}
    asked: dict = {}
    for exam in chosen:
        speed = exam["speed"]
        if speed is None:
            continue
        model, context = speed["model_id"], speed["context"]
        if found.setdefault(model, context) != context:
            raise ExamError("exams %s and %s measure %s at the contexts %d and %d: a model has one campaign, so one context"
                            % (asked[model], exam["id"], model, found[model], context))
        asked.setdefault(model, exam["id"])
    return found


def _campaign(config: dict, model_id: str, context: int, slug: str, note) -> Campaign:
    """The campaign `slug` for the model: the one that exists (a run that failed after its campaigns were made and is made again keeps its number),
    when it is for the same file at the same context and has its files recorded, else a new one (`phases.campaign_for_model`)."""
    if not os.path.isdir(os.path.join(paths.campaign_root(), slug)):
        return phases.campaign_for_model(config, model_id, context, slug, note)
    found = Campaign.open(paths.campaign_root(), slug)
    invariants = found.state["invariants"]
    entry = Registry(config["data_dir"]).get(model_id)
    if entry is None:
        raise phases.PhaseError("no registered model %r that the registry can read" % (model_id,))
    if os.path.realpath(invariants["model"]) != os.path.realpath(entry["path"]) or invariants["context"] != context:
        raise ExamError("campaign %s exists but is for %s at context %s, not for %s at context %d (the context of the exams' speed grade): "
                        "remove or rename it" % (slug, invariants["model"], invariants["context"], entry["path"], context))
    if not invariants["files"]:
        raise ExamError("campaign %s exists but its model's files were never recorded (the hash did not finish): remove it" % slug)
    note("campaign %s exists for %s at context %d: used again" % (slug, model_id, context))
    return found


def start(driver: str, only: list[str] | None, config: dict, note=print, budget_minutes: int = batch.DEFAULT_BUDGET_MINUTES, model: str | None = None,
          usable_only: bool = False, made=None) -> str:
    """Starts an exam run and returns its id, `e<N>`. `only` names the exams (None: every exam of the catalog; an empty list names none and is
    refused). `model` is the registered model that a `local` run grades (None: the brain, `claude_code.model`): every session of the run is on it, whatever `local_models` says, and it
    has to be one that can be started; a run of `claude` has none, and is refused while the configuration names no model for that driver.
    An exam that cannot run now (`usable`), or whose speed model is gone, refuses the run; with `usable_only` the first
    is left out, and the second runs without its series, as does one whose series would take hours (`_takes_hours`), and the run is refused only when no exam is left. An exam whose speed
    arm, goal or old version cannot be had (`_prepare`), or a `budget_minutes` that is not a whole number of 1 or more, refuses the run too, before anything is made, a
    campaign's model hashed included. Makes the campaigns (one per speed model, `exams-<run>-<model>`), one code job per exam (`label` its id, `drivers`
    `[driver]`), the batch (`budget_minutes` the time one run of its runner may take; Claude may make as many attempts as there are exams when `driver`
    is `claude`, none otherwise) and `RUN.json`, and submits the batch's runner as a detached job. A run that fails before `RUN.json` leaves
    no run directory (the campaigns it made stay and are used again by the next run of that number); the code jobs of a run that failed while it
    made them stay. `made` is called with the run's id when the run is written and its batch has not started: a caller that is stopped from then on can find both again."""
    if driver not in drivers.DRIVERS:
        raise ExamError("unknown driver %r; the drivers are %s" % (driver, ", ".join(drivers.DRIVERS)))
    if driver == "local":
        model = model or drivers.brain(config)
        if not drivers.startable(config, model):
            raise ExamError("%s is %s; `scripts/firemine models` lists them" % (model, _GONE))
    elif model is not None:
        raise ExamError("a run of claude grades no registered model: `--model` names the one that the local driver runs on")
    else:
        drivers.claude_model(config)  # a DriverError while it is not named: the batch would say so at its first attempt, with the models hashed and the jobs made
    batch.check_budget(budget_minutes)
    chosen, left_out = [], {}
    for exam in _select(only):
        why = _unusable(exam, config)
        if why is None:
            chosen.append(exam)
        elif usable_only:
            left_out[exam["id"]] = why
        else:
            raise ExamError(why)
    if not chosen:
        raise ExamError("no exam can run now: %s" % "; ".join(left_out.values()))
    digests = {exam["id"]: exam_sha256(exam) for exam in chosen}
    unmeasured = _without_series(chosen, config, usable_only)
    chosen = [{**exam, "speed": None} if exam["id"] in unmeasured else exam for exam in chosen]
    goals, changes = _prepare(chosen)
    wanted = _models(chosen)
    directory = _make_run_dir()
    run_id = os.path.basename(directory)
    try:
        campaigns = {model: _campaign(config, model, context, "exams-%s-%s" % (run_id, model), note).state["slug"] for model, context in wanted.items()}
        codes = {}
        for exam in chosen:
            job = code.new(exam["kind"], exam["family"], exam["flavour"], exam["base_patches"], goals[exam["id"]], exam["checks"], exam["files_hint"],
                           change=changes[exam["id"]], label=exam["id"], drivers=[driver])
            codes[exam["id"]] = job["id"]
        # The A-B-B-A of the answer's variant against the driver's on the exam's model. The context is the campaign's, so `max_context` is set to it
        # unless the exam's options name it.
        speed = [batch.speed_entry(codes[exam["id"]], campaigns[exam["speed"]["model_id"]], "exam-" + exam["id"], variant_ids(exam)[1],
                                   exam["speed"]["model_id"], exam["speed"]["engine"], {"max_context": exam["speed"]["context"], **exam["speed"]["options"]},
                                   exam["speed"]["workloads"], exam=exam["id"], config_patch=exam["speed"]["config_patch"])
                 for exam in chosen if exam["speed"] is not None]
        batch_id = batch.new(list(codes.values()), speed, budget_minutes, claude_attempts=len(chosen) if driver == "claude" else 0, brain=model)
        fsio.write_json(os.path.join(directory, RUN_FILE), {"id": run_id, "driver": driver, "model": model, "exams": [exam["id"] for exam in chosen], "exam_sha256": digests,
                                                            "left_out": left_out, "unmeasured": list(unmeasured), "codes": codes, "batch": batch_id, "campaigns": campaigns})
    except BaseException:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    note("exams run %s: %s, driver %s%s; code jobs %s, batch %s" % (run_id, ", ".join(codes), driver, " on %s" % model if model else "", " ".join(codes.values()), batch_id))
    for why in left_out.values():
        note("left out: %s" % why)
    for exam_id, why in unmeasured.items():
        note("exam %s: no speed series: %s" % (exam_id, why))
    note("when the batch is done: scripts/overgear exams report %s" % run_id)
    if made:
        made(run_id)
    dossier = batch.Batch.open(batch_id)
    jobs.announce(dossier.named(), jobs.submit(dossier, ["batch", "run", batch_id, "--here"]), command="batch wait")
    return run_id


# ------------------------------------------------------------------ the report

def _result(code_id: str, n: int) -> dict:
    """The `result.json` of attempt `n` of the job; `{}` when the file is not there."""
    try:
        with open(os.path.join(code.job_dir(code_id), "attempts", str(n), "result.json"), encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return {}


def _changed_lines(diff: str) -> int:
    """The lines a diff adds and removes (not its headers)."""
    count, in_hunk = 0, False
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            in_hunk = False
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk and line[:1] in ("+", "-"):
            count += 1
    return count


def _diff_lines(code_id: str, attempts: int) -> int:
    """The lines changed by the last attempt that left a diff."""
    for n in range(attempts, 0, -1):
        try:
            with open(os.path.join(code.job_dir(code_id), "attempts", str(n), "diff.patch"), encoding="utf-8", errors="replace") as stream:
                return _changed_lines(stream.read())
        except OSError:
            continue
    return 0


def _verdicts(entry: dict | None) -> tuple[dict | None, str]:
    """(the verdict word of each workload of the entry's series or None, what the report says of the speed grade). `None` for a series that is not
    done or has no file."""
    if entry is None:
        return None, "n/a"
    state = entry["state"]
    if state == "skipped":
        return None, "skipped: %s" % (entry["why"] or "no reason given")
    if state != "done":
        return None, "not run yet"
    path = os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"], "RESULT.json")
    try:
        with open(path, encoding="utf-8") as stream:
            cells = json.load(stream)["compare"][0]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None, "no RESULT.json"
    words = {name: str(cells[name]["word"]).split(" (")[0] if isinstance(cells.get(name), dict) and "word" in cells[name] else None
             for name in entry["spec"]["workloads"]}
    return words, "; ".join("%s: %s" % (name, word or "no verdict") for name, word in words.items())


def grade(job: dict, results: list[dict], words: dict | None) -> int:
    """The grade of an exam: 0 nothing usable, 1 some attempt built (its `result.json` says `built` or `passed`, or holds the checks that only a built
    tree is given) or the job `passed` and its series says `slower` on a workload, 2 the job `passed` and no workload is `slower`, 3 a passed job whose speed series says
    `faster` or `no difference measured` on every workload (`words`: workload -> word, `None` when there is no series or it has no verdict)."""
    if job["state"] == "passed":
        if words and any(word == stats.SLOWER for word in words.values()):
            return 1
        if words and all(word in (stats.FASTER, stats.NO_DIFFERENCE) for word in words.values()):
            return 3
        return 2
    return 1 if any(each.get("outcome") in ("built", "passed") or each.get("checks") for each in results) else 0


def _series_of(run: dict, exam_id: str, own: dict | None) -> tuple[dict | None, str | None]:
    """(the speed entry that grades the exam, the id of its batch when it is not the run's own). The run's batch measures the job once, and a series that someone made again
    afterwards, in a batch of its own, for the same exam and the same code job (`exam` and `code` of its entry), is the newer measurement: the newest of those that are `done`
    and have a verdict word on some workload grades the exam, the run's own entry when there is none."""
    root = batch.batch_root()
    ids = sorted((name for name in os.listdir(root) if batch._BATCH_ID.fullmatch(name)), key=lambda name: int(name[1:])) if os.path.isdir(root) else []
    found = None
    for batch_id in ids:
        try:
            data = batch.Batch.open(batch_id).read()
        except batch.BatchError:
            continue
        for entry in data["speed"]:
            if entry.get("exam") == exam_id and entry.get("code") == run["codes"][exam_id] and entry.get("state") == "done":
                words, _ = _verdicts(entry)
                if words and any(word in (stats.FASTER, stats.SLOWER, stats.NO_DIFFERENCE) for word in words.values()):
                    found = (batch_id, entry)
    if found is None:
        return own, None
    return found[1], None if found[0] == run["batch"] else found[0]


def _outcomes(run: dict) -> list[dict]:
    """What became of each exam of the run, in its order: `exam`, `job` (the code job), `results` (the `result.json` of its attempts), `words` (the verdict words of its series, `_verdicts`), `speed`
    (what the report says of them), `unmeasured` (the run made no series of it, and nobody has since) and `grade`: None for a job that is `refused` with no attempt. The runner's precheck
    alone refuses such a job (the base variant did not build, a check cannot do there what it must), and nothing was asked of the driver."""
    entries = {entry["exam"]: entry for entry in batch.Batch.open(run["batch"]).read()["speed"]}
    found = []
    for exam_id in run["exams"]:
        job = code.load(run["codes"][exam_id])
        results = [_result(job["id"], each["n"]) for each in job["attempts"]]
        entry, elsewhere = _series_of(run, exam_id, entries.get(exam_id))
        words, speed = _verdicts(entry)
        unmeasured = entry is None and exam_id in run.get("unmeasured", [])  # a run made before RUN.json had the key made every series
        if unmeasured:
            speed = "speed not measured"
        if elsewhere:
            speed += " (series %s of batch %s)" % (entry["sid"], elsewhere)
        found.append({"exam": exam_id, "job": job, "results": results, "words": words, "speed": speed, "unmeasured": unmeasured,
                      "grade": None if job["state"] == "refused" and not job["attempts"] else grade(job, results, words)})
    return found


def _kinds(outcomes: list[dict]) -> dict[str, dict]:
    """What the exams of each kind came to: `{"passed", "good", "counted"}`, the exams that have a grade (`counted`), those at grade 2 or more (`good`), and whether that is all of them
    (`passed`). A kind none of whose exams has a grade is not there: nothing is known of it."""
    found: dict = {}
    for each in outcomes:
        if each["grade"] is not None:
            kind = found.setdefault(each["job"]["kind"], {"passed": True, "good": 0, "counted": 0})
            kind["counted"] += 1
            kind["good"] += each["grade"] >= 2
            kind["passed"] = kind["good"] == kind["counted"]
    return dict(sorted(found.items()))


def passed_kinds(run_id: str) -> dict[str, dict]:
    """The kinds of the run, each `{"passed", "good", "counted"}` (`_kinds`)."""
    return _kinds(_outcomes(load_run(run_id)))


def judged_by(kind: str) -> str:
    """The kind whose exams say whether a model can drive a job of `kind`: its own, or `patch` when the catalog has no exam of it (`fix`, and whatever is added to `drivers.KINDS`)."""
    return kind if any(exam["kind"] == kind for exam in catalog(record=False)) else "patch"


def latest(model_id: str, config: dict) -> str | None:
    """The newest run that says what the model can drive today, None when there is none: a run that graded it (one made before `RUN.json` named its model graded nobody), whose batch is `done`, and
    in which every exam of the catalog was run as its file is now (`exam_sha256`), or was left out and still cannot run. A run in which no exam of one of its kinds has a grade says nothing of that kind,
    and is passed over: the bases did not build that night, say, and the model was asked nothing."""
    every = catalog()
    names = [name for name in os.listdir(exams_root()) if _RUN_ID.fullmatch(name)] if os.path.isdir(exams_root()) else []
    for run_id in sorted(names, key=lambda name: int(name[1:]), reverse=True):
        try:
            run = load_run(run_id)
            if run.get("model") != model_id or batch.Batch.open(run["batch"]).read()["state"] != "done":
                continue
            outcomes = _outcomes(run)
        except (ExamError, batch.BatchError, code.CodeError):  # it is being made, or its batch or a code job of it is gone
            continue
        if {each["job"]["kind"] for each in outcomes} - set(_kinds(outcomes)):
            continue
        if all(run["exam_sha256"].get(exam["id"]) == exam_sha256(exam) or (exam["id"] in run["left_out"] and _unusable(exam, config)) for exam in every):
            return run_id
    return None


def report(run_id: str) -> str:
    """Writes `<lab>/exams/<run>/EXAMS.md` and returns its text: a row for each exam of the run (kind, driver, grade, attempts, minutes of the
    attempts, lines of the last diff, the speed grade's verdicts, the job's state), a row for each kind (the exams, those at grade 2 or more and
    their share), a line for the jobs the runner refused before their first attempt (`n/a` grade: they are in no share), a line for the jobs that passed and are
    slower than the answer (grade 1: `grade`), the exams that the run left out and those whose speed it did not measure. It reads what the run left, so it describes a
    run that is not over as it is; the series of an exam is the newest finished one of its job in any batch (`_series_of`)."""
    run = load_run(run_id)
    outcomes = _outcomes(run)
    kinds = _kinds(outcomes)
    rows, uncounted, slower = [], [], []
    for each in outcomes:
        job, points = each["job"], each["grade"]
        level = "n/a" if points is None else str(points)
        if points is None:
            uncounted.append("%s (%s): %s" % (each["exam"], job["id"], job["why"] or "no reason given"))
        elif job["state"] == "passed" and points == 1:
            level += " (passed, slower)"
            slower.append("%s (%s): %s" % (each["exam"], job["id"], ", ".join(name for name, word in each["words"].items() if word == stats.SLOWER)))
        made = [result for result in each["results"] if result.get("outcome") != "paused"]  # a paused session was stopped by the user or the window: no attempt of the driver
        minutes = sum(result.get("seconds") or 0.0 for result in made) / 60
        rows.append("| %s | %s | %s | %s | %d | %.1f | %d | %s | %s |" % (each["exam"], job["kind"], run["driver"], level, len(made), minutes,
                                                                          _diff_lines(job["id"], len(job["attempts"])), each["speed"], job["state"]))
    shares = ["| %s | %d | %d | %d %% |" % (kind, found["counted"], found["good"], round(100 * found["good"] / found["counted"])) for kind, found in kinds.items()]
    unmeasured = [each for each in outcomes if each["unmeasured"]]
    left_out = run.get("left_out", {})  # likewise
    text = "\n".join([
        "# EXAMS %s" % run_id, "",
        "Driver %s%s, batch %s (%s), written %s." % (run["driver"], " on %s" % run["model"] if run.get("model") else "", run["batch"], batch.Batch.open(run["batch"]).read()["state"], _now()), "",
        "## Exams", "",
        "| Exam | Kind | Driver | Grade | Attempts | Minutes | Diff lines | Speed | Job |", "|---|---|---|---|---|---|---|---|---|", *rows, "",
        "Grades: 0 nothing usable, 1 some attempt builds, 2 the job passed (the checks and the took-effect check) and the A-B-B-A against the answer is "
        "`%s` on no workload, 3 that A-B-B-A says `%s` or `%s` on every workload (an exam with no speed block has none)." % (stats.SLOWER, stats.FASTER, stats.NO_DIFFERENCE), "",
        "## Kinds", "",
        "| Kind | Exams | Grade 2 or more | Share |", "|---|---|---|---|", *shares, "",
        *(["Not counted, because the runner refused the job before its first attempt (nothing was asked of the driver): %s." % "; ".join(uncounted), ""] if uncounted else []),
        *(["Passed, and slower than the answer (the workloads): %s. They are at grade 1, so not in the share of grade 2 or more." % "; ".join(slower), ""] if slower else []),
        *(["Left out, because they could not run:", "", *("- %s" % why for why in left_out.values()), ""] if left_out else []),
        *(["Speed not measured, because the run made no series on the model of their speed grade (grade 2 at most): %s." % ", ".join(each["exam"] for each in unmeasured), ""]
          if unmeasured else [])])
    with open(os.path.join(run_dir(run_id), REPORT_FILE), "w", encoding="utf-8") as stream:
        stream.write(text)
    return text


# ------------------------------------------------------------------ commands

ERRORS = phases.ERRORS + code.ERRORS + (ExamError, KilledError, batch.BatchError, jobs.JobError, find.FindError)


def _cmd_list(args) -> int:
    found = catalog()
    if not found:
        print("no exams: %s holds none" % EXAMS_DIR)
        return 0
    for exam in found:
        speed = exam["speed"]
        print("%-28s %-5s %-9s %-24s %s" % (exam["id"], exam["kind"], exam["family"] + ("-" + exam["flavour"] if exam["flavour"] else ""),
                                            speed["model_id"] if speed else "no speed grade",
                                            "verified " + exam["verified"]["date"] if exam["verified"] else "not verified"))
    return 0


def _cmd_verify(args) -> int:
    with jobs.sigterm_unwinds():  # a SIGTERM must release the reservation and the lock
        verify(args.id, firemine_config.load(), root=args.root, note=print)
    return 0


def _cmd_run(args) -> int:
    only = [name.strip() for name in args.only.split(",") if name.strip()] if args.only is not None else None  # `--only ""` names no exam: refused
    start(args.driver, only, firemine_config.load(), note=print, budget_minutes=args.budget_minutes, model=args.model, usable_only=args.usable_only)
    return 0


def _cmd_report(args) -> int:
    text = report(args.run_id)
    print("written: %s" % os.path.join(run_dir(args.run_id), REPORT_FILE))
    print(text, end="")
    return 0


def _cmd_exams(args) -> int:
    return {"list": _cmd_list, "verify": _cmd_verify, "run": _cmd_run, "report": _cmd_report}[args.exams_command](args)


def register(subparsers) -> None:
    group = cli.add_command(subparsers, "exams", "exams: code jobs whose answer is a patch firemine already has: list, verify, run, report",
                            cli.guarded(_cmd_exams, ERRORS))
    actions = group.add_subparsers(dest="exams_command", metavar="ACTION", required=True)
    text = "list the exams, their kind, their speed model and whether each is verified"
    actions.add_parser("list", help=text, description=text)
    text = "build the exam's base and answer, prove its checks, and record it as verified (a GPU command)"
    verify_ = actions.add_parser("verify", help=text, description=text)
    verify_.add_argument("id", help="the exam's id (a file of overgear/exams)")
    verify_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests
    text = "start a run of the verified exams for one driver: code jobs, campaigns and a batch, whose runner is a detached job"
    run_ = actions.add_parser("run", help=text, description=text)
    run_.add_argument("--driver", required=True, choices=drivers.DRIVERS, help="the driver that makes every attempt of the run")
    run_.add_argument("--only", metavar="a,b", help="the exams to run, comma-separated (default: all)")
    run_.add_argument("--model", metavar="ID", help="the registered model that a run of the local driver grades (default: the brain)")
    run_.add_argument("--usable-only", action="store_true",
                      help="leave out the exams that cannot run now, and run without its series an exam whose speed model is gone or is larger than the card and the RAM")
    run_.add_argument("--budget-minutes", type=int, default=batch.DEFAULT_BUDGET_MINUTES,
                      help="the time one run of the batch may take; no session starts without the time to end, and none lasts longer than what is left (default %(default)d)")
    text = "write EXAMS.md of a run: the grades, and the share of each kind that passed"
    report_ = actions.add_parser("report", help=text, description=text)
    report_.add_argument("run_id", metavar="run", help="the run's id: e1, e2, ...")

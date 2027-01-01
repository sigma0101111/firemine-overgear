"""`bumpfile`: what a pin bump is, on the disk and in words: its target, its dossier (`<lab>/bumps/p<N>/`) with the report, and the models that run on its engine. `overgear.bump` says what a bump does.

The target is a tag, a branch or a commit of the mirror that descends from the pin and is not the pin. With none given it is the newest tag of the family's
pattern (`TAG_PATTERNS`) after the pin, by the date of the commit the tag points to. For llama.cpp the user can ask for the oldest tag whose
`src/llama-arch.cpp` lists an architecture (`for_arch`: a model that the pin does not read), which is found by a bisection over the tags, because a file's
content is a transfer from the network when the mirror has not got it.

`save` writes the record, `BUMP.json`, and `BUMP.md`, a table with a row for each patch, whole or not at all and under a lock on the dossier."""

from __future__ import annotations

import fcntl
import json
import os
import re
import stat
import tempfile

from firemine import build_stamp, llama_arch
from overgear import adaptercheck, adopt as adopt_phase, arms, batch, code, duel, enginetable, fsio, paths, scout, trees

# The tags that a family's releases carry: llama.cpp's `b<N>` (the two families that follow it; the third is frozen, `_check_arguments`), Strata's `v<major>.<minor>.<patch>`.
TAG_PATTERNS = {family: enginetable.FAMILIES[family].release for family in enginetable.that_move(enginetable.BY_BUMP)}
BUMPS_DIR = "bumps"
BUMP_FILE, REPORT_FILE, PATCHES_DIR, REPLAY_DIR = "BUMP.json", "BUMP.md", "patches", "replay"
KEYS = ("id", "family", "pin_from", "pin_to", "ref", "date", "created", "patches", "jobs", "final", "finals_failed", "batch", "adopt", "undo", "state", "why", "carry")
# What `BUMP.json["carry"]` holds, null for a move of the pin: the code job whose change is carried, the name of its patch, the flavour of its build (null for a Strata family), and what proved it
# (`bump._carry_proof`). The patch as it was made of the job is `CARRY_FILE` in the dossier.
CARRY_KEYS = ("job", "patch", "flavour", "proof")
CARRY_FILE = "CARRY.patch"
# What a bump is doing: `replaying` (patches are still to try), `conflict` (a patch conflicts and the replay is stopped), `replayed` (every patch has an answer). `failed`:
# a port job ended with no port (`bumpreplay.take_port`), so the bump cannot go on; `why` says which job. `replay` and `run` go on from the first three only. `adopting`: `adopt` has
# begun and a step is left (`BUMP.json["adopt"]["steps"]` says which are done); `adopted`: every step is done, and `commit` is left. `undoing`: `undo` has begun and a step is left
# (`BUMP.json["undo"]["steps"]`); `undone`: the adoption was taken back, which is the end of the bump.
REPLAY_STATES = ("replaying", "conflict", "replayed")
STATES = REPLAY_STATES + ("failed", "adopting", "adopted", "undoing", "undone")
# What a patch is: `pending` (not tried), `clean` (it applies, and its file in `patches/` is the replayed patch), `ported` (a port job made it apply, and its file is
# the port), `upstream` (the new commit has its change: dropped, no file), `conflict`, or `repair` (a patch that firemine never had: the change a repair job made so that a
# final job that failed passes, written after the others as `<NNNN>-repair-<build>.patch`).
STATUSES = ("pending", "clean", "ported", "upstream", "conflict", "repair")
# The statuses of the patches whose file in `patches/` is part of the new tree.
APPLIED = ("clean", "ported", "repair")
_BUMP_ID = re.compile(r"p[1-9][0-9]*")
# What the final batch leaves in the record (`BUMP.json["final"]`), and the empty directory that is the final jobs' patch directory: their base is the bare new commit.
FINAL_KEYS = ("jobs", "batch", "series", "cells", "numerics")
# What `BUMP.json["adopt"]` holds once `adopt` has begun: when and on what day, the old ref (the tag the old pin has in the mirror, else its first 12 digits), the steps that are
# done (`ADOPT_STEPS`, in order), why each model's numerics is accepted (`basis`), what else was accepted that a rule would have refused (`accepted`: a key such as `patch <name>` or
# `model <id> <workload>` and why), the lines that still name the old ref and the data that is coupled to the pin (`mentions` and `reread`, for the driver), and the commit (`None`
# until `commit`).
ADOPT_KEYS = ("started", "date", "ref_from", "steps", "basis", "accepted", "mentions", "reread", "commit")
ADOPT_STEPS = ("pin", "patches", "readme", "build", "record", "notes")
# What `BUMP.json["undo"]` holds once `undo` has begun: when and on what day, the steps that are done (`UNDO_STEPS`, in order), the words that say why (`None` when none were given), whether the old
# pin has to be built again because its folder is gone (`None` until that is known), and the commit (`None` for an adoption that was not committed: there is nothing to commit).
UNDO_KEYS = ("started", "date", "steps", "why", "rebuilt", "commit")
UNDO_STEPS = ("files", "build", "record")
# In the dossier: what an adoption with no commit had written, and what the build script said with `--back` and with no option.
UNDONE_PATCH, BACK_LOG, REBUILD_LOG = "undone.patch", "undo-back.log", "undo-build.log"
# What stands where a series or a numerics would, for a bump of an engine that no model uses.
NOT_MEASURED = "not measured: no model runs on this engine"
# A tag or a branch as upstream names them. A revision expression (`b101~1`, `master^`) and an option are not names.
_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*")
_COMMIT = re.compile(r"[0-9a-f]{7,40}")
# One tag a line, tab separated: the name, the object, the commit an annotated tag points to, the commit's date as a number and as text. An annotated tag
# has no date of its own in the commit's fields, so `*` (the object it points to) is what counts, and a lightweight tag has the commit itself.
_TAG_FORMAT = "%(refname:strip=2)%09%(objectname)%09%(*objectname)%09%(committerdate:unix)%09%(*committerdate:unix)%09%(committerdate:iso-strict)%09%(*committerdate:iso-strict)"


class BumpError(ValueError):
    """What stops a command. `italian` says it to the user, for the page whose button gave the command; None when nobody wrote it."""

    def __init__(self, message: str, italian: str | None = None):
        super().__init__(message)
        self.italian = italian


ERRORS = scout.ERRORS + (BumpError, adopt_phase.AdoptError)


# ------------------------------------------------------------------ the target

def first_true(items: list, test):
    """The first of `items` for which `test` is true, or `None`, when `test` is false up to some item and true from it (a tag names an architecture from the
    tag that adds it on). Looks at the last item and then bisects, so a list of N is read at most log2(N) + 1 times, and no item twice."""
    if not items or not test(items[-1]):
        return None
    low, high = 0, len(items) - 1
    while low < high:
        middle = (low + high) // 2
        if test(items[middle]):
            high = middle
        else:
            low = middle + 1
    return items[low]


def _check_arguments(family: str, to: str | None, for_arch: str | None) -> None:
    if trees.is_frozen(family):
        raise BumpError(f"the family {family} is frozen: its patches are overgear's own, made for the release that {os.path.basename(trees.FAMILIES[family].build_script)} pins; "
                        "an architecture that a later release of llama.cpp reads comes with `scripts/overgear bump new llama-next`")
    if family in enginetable.that_move(enginetable.BY_REVIEW):
        raise BumpError(f"the pin of {family} is a commit of a fork, built only after a static review of its difference was written into "
                        f"scripts/{enginetable.FAMILIES[family].patches}/README.md: it moves by hand after that review, not by a bump")
    if family not in TAG_PATTERNS:
        raise BumpError(f"no tag pattern for the family {family!r}: the families of a bump are {', '.join(TAG_PATTERNS)}")
    if for_arch is not None and not trees.is_llama(family):
        raise BumpError(f"an architecture is asked of the tags of llama.cpp, whose src/llama-arch.cpp lists them: --for-arch is for the llama.cpp families "
                        f"({', '.join(name for name in TAG_PATTERNS if trees.is_llama(name))}) only, not {family}")
    if for_arch is not None and to is not None:
        raise BumpError("give either a target or an architecture, not both: the architecture picks the tag")


def _commit_of(mirror: str, name: str) -> tuple[str, str] | None:
    """(`commit`, `ref`) of what `name` names in the mirror, or `None`: a tag, then a branch, then a commit by its id, abbreviated from 7 digits or whole. `ref`
    is the name, and the whole id for a commit."""
    if not isinstance(name, str):
        return None
    if _REF.fullmatch(name) and ".." not in name:
        for ref in (f"refs/tags/{name}", f"refs/heads/{name}"):
            done = scout._run(mirror, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
            if done.returncode == 0 and done.stdout.strip():
                return done.stdout.strip(), name
    if _COMMIT.fullmatch(name):
        done = scout._run(mirror, "rev-parse", "--verify", "--quiet", f"{name}^{{commit}}")
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout.strip(), done.stdout.strip()
    return None


def _descends(mirror: str, pin: str, commit: str) -> bool:
    done = scout._run(mirror, "merge-base", "--is-ancestor", pin, commit)
    if done.returncode not in (0, 1):
        raise BumpError(f"git cannot tell whether {commit[:12]} descends from the pin {pin[:12]} in {mirror}: {(done.stderr or done.stdout).strip()}")
    return done.returncode == 0


def _tags_after(mirror: str, pin: str, pattern: re.Pattern) -> list[dict]:
    """The tags of the mirror that match `pattern` and point to a commit that descends from `pin` and is not `pin`, oldest first by the commit's date (the
    numbers in a name, then the name, break a tie): each `name`, `sha` and `date` (ISO, the committer's)."""
    out = scout._git(mirror, "for-each-ref", "--contains", pin, f"--format={_TAG_FORMAT}", "refs/tags")
    found = []
    for line in out.splitlines():
        name, obj, peeled, unix, peeled_unix, when, peeled_when = line.split("\t")
        sha, number, date = (peeled or obj), (peeled_unix or unix), (peeled_when or when)
        if pattern.search(name) and sha != pin and number and date:  # a tag of a tree or a blob has no commit date
            found.append(((int(number), tuple(int(digits) for digits in re.findall(r"\d+", name)), name), {"name": name, "sha": sha, "date": date}))
    return [tag for _, tag in sorted(found, key=lambda item: item[0])]


def _names_architecture(mirror: str, commit: str, arch: str) -> bool:
    """Whether `src/llama-arch.cpp` at `commit` has an entry `{ LLM_ARCH_X, "<arch>" }` (`LLM_ARCH_UNKNOWN` is no architecture). A commit without the file names none.
    The tree is in the mirror; the file's content is fetched from the upstream when the mirror has not got it."""
    listed = scout._run(mirror, "ls-tree", "--name-only", commit, "--", llama_arch.ARCH_TABLE_FILE)
    if listed.returncode:
        raise BumpError(f"git cannot list {commit[:12]} in {mirror}: {(listed.stderr or listed.stdout).strip()}")
    if not listed.stdout.strip():
        return False
    done = scout._run(mirror, "cat-file", "blob", f"{commit}:{llama_arch.ARCH_TABLE_FILE}")
    if done.returncode:
        raise BumpError(f"cannot read {llama_arch.ARCH_TABLE_FILE} at {commit[:12]} in {mirror}: {(done.stderr or done.stdout).strip()}")
    return arch in llama_arch.architectures(done.stdout)


def resolve(family: str, mirror: str, to: str | None = None, for_arch: str | None = None) -> dict:
    """The commit a bump of `family` goes to, `{"ref", "sha", "date"}` (`date` is the commit's committer date, ISO), in `mirror` (the scout's, fetched). `to` is a
    tag, a branch or a commit id of the mirror; `None` is the newest tag of the family's pattern (`TAG_PATTERNS`) that descends from the pin, by the date of the
    commit it points to. `for_arch` (llama only, and not with `to`) is the oldest such tag whose `src/llama-arch.cpp` names the architecture, if the tags (ordered by
    the date of their commit) name it from one tag on and not before (`first_true` bisects, because every file read is a transfer from the network); an architecture
    that was removed and added back, or a tag of a side branch, can make the answer a later tag than the oldest. `BumpError` for a
    target that does not exist, is the pin or does not descend from it, for no tag after the pin (or none that names the architecture), and for `for_arch` on
    a Strata family."""
    _check_arguments(family, to, for_arch)
    pin = trees.pin(family)
    if scout._run(mirror, "cat-file", "-e", f"{pin}^{{commit}}").returncode:
        raise BumpError(f"the pin {pin[:12]} of {family} is not in the mirror {mirror}: the upstream no longer has it, or the mirror is another repository")
    if to is not None:
        found = _commit_of(mirror, to)
        if found is None:
            raise BumpError(f"{to!r} is not a tag, a branch or a commit of the mirror {mirror}")
        sha, ref = found
        if sha == pin:
            raise BumpError(f"{to} is the pin {pin[:12]}: there is nothing newer to bump to")
        if not _descends(mirror, pin, sha):
            raise BumpError(f"{to} ({sha[:12]}) does not descend from the pin {pin[:12]}: a bump moves forward on the history of the pin")
        return {"ref": ref, "sha": sha, "date": scout._git(mirror, "log", "-1", "--no-show-signature", "--format=%cI", sha).strip()}
    tags = _tags_after(mirror, pin, re.compile(TAG_PATTERNS[family]))
    if not tags:
        raise BumpError(f"no tag of {family} that matches {TAG_PATTERNS[family]} follows the pin {pin[:12]} in {mirror}: the upstream has nothing newer that is tagged")
    if for_arch is None:
        return {"ref": tags[-1]["name"], "sha": tags[-1]["sha"], "date": tags[-1]["date"]}
    tag = first_true(tags, lambda candidate: _names_architecture(mirror, candidate["sha"], for_arch))
    if tag is None:
        raise BumpError(f"no tag after the pin names the architecture {for_arch}: none of the {len(tags)} tags of {family} after {pin[:12]} has an entry for it in "
                        f"{llama_arch.ARCH_TABLE_FILE} (the newest is {tags[-1]['name']})")
    return {"ref": tag["name"], "sha": tag["sha"], "date": tag["date"]}


# ------------------------------------------------------------------ the dossier

def bumps_root() -> str:
    return os.path.join(paths.lab_root(), BUMPS_DIR)


def bump_dir(bump_id: str) -> str:
    if not isinstance(bump_id, str) or not _BUMP_ID.fullmatch(bump_id):
        raise BumpError(f"no bump {bump_id!r} (the ids of bumps look like p1, p2, ...)")
    return os.path.join(bumps_root(), bump_id)


def load(bump_id: str) -> dict:
    """The bump's `BUMP.json`."""
    path = os.path.join(bump_dir(bump_id), BUMP_FILE)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError:
        raise BumpError(f"no bump {bump_id} ({path} does not exist)") from None
    except (OSError, ValueError) as error:
        raise BumpError(f"bump {bump_id}: cannot read {path}: {error}") from None
    if not isinstance(data, dict) or data.get("id") != bump_id or any(key not in data for key in KEYS):
        raise BumpError(f"{path} is not the record of bump {bump_id}")
    if data["state"] not in STATES:
        raise BumpError(f"{path} has the state {data['state']!r}, not one of {', '.join(STATES)}")
    if not (isinstance(data["patches"], list) and all(isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry.get("status") in STATUSES
                                                     for entry in data["patches"])):
        raise BumpError(f"{path} has patches that are not objects with a name and a status, one of {', '.join(STATUSES)}")
    if not all(isinstance(entry.get("sha256"), str) for entry in data["patches"] if entry["status"] != "repair"):
        raise BumpError(f"{path} has a patch of the family with no sha256 (the digest of the file that was replayed, which `adopt` compares with the file the repository has): make the bump again")
    carried = data["carry"]
    if carried is not None and not (isinstance(carried, dict) and all(key in carried for key in CARRY_KEYS) and isinstance(carried["proof"], dict)
                                    and any(entry["name"] == carried["patch"] for entry in data["patches"])):
        raise BumpError(f"{path} has a carry that is not null or an object with {', '.join(CARRY_KEYS)}, whose patch is one of the bump's")
    final = data["final"]
    if final is not None and not (isinstance(final, dict) and all(key in final for key in FINAL_KEYS) and isinstance(final["jobs"], dict)
                                  and isinstance(final["series"], dict) and isinstance(final["numerics"], dict)):
        raise BumpError(f"{path} has a final that is not null or an object with {', '.join(FINAL_KEYS)} (the jobs, series and numerics are objects)")
    if not (isinstance(data["finals_failed"], list) and all(isinstance(each, dict) and all(key in each for key in FINAL_KEYS) for each in data["finals_failed"])):
        raise BumpError(f"{path} has finals_failed that is not a list of finals (each an object with {', '.join(FINAL_KEYS)})")
    adoption = data["adopt"]
    if adoption is not None and not (isinstance(adoption, dict) and all(key in adoption for key in ADOPT_KEYS) and isinstance(adoption["steps"], list)
                                     and isinstance(adoption["basis"], dict) and isinstance(adoption["accepted"], dict) and isinstance(adoption["mentions"], list) and isinstance(adoption["reread"], list)):
        raise BumpError(f"{path} has an adopt that is not null or an object with {', '.join(ADOPT_KEYS)} (the steps, the mentions and the reread are lists, the basis and what was accepted objects)")
    undone = data["undo"]
    if undone is not None and not (isinstance(undone, dict) and all(key in undone for key in UNDO_KEYS) and isinstance(undone["steps"], list)):
        raise BumpError(f"{path} has an undo that is not null or an object with {', '.join(UNDO_KEYS)} (the steps are a list)")
    return data


def _refuse_undone(data: dict) -> None:
    """`BumpError` for a bump whose adoption was taken back, or is being: no other command goes on with it."""
    if data["state"] == "undoing":
        raise BumpError(f"bump {data['id']} is undoing: `scripts/overgear bump undo {data['id']}` goes on")
    if data["state"] == "undone":
        raise BumpError(f"bump {data['id']} is undone: the next try is `scripts/overgear bump new {data['family']}{' --carry ' + data['carry']['job'] if data['carry'] else ''}`")


def _patch_name(data: dict) -> str | None:
    """The carried patch without `.patch`, as the records name it; None for a move of the pin."""
    return data["carry"]["patch"].removesuffix(".patch") if data["carry"] else None


def _is_carried(data: dict, name: str) -> bool:
    return data["carry"] is not None and data["carry"]["patch"] == name


def _original(data: dict, name: str) -> str:
    """The file of a patch as it was before the bump touched it: firemine's, in the family's patch directory, or the carried change as `new` wrote it in the dossier."""
    return os.path.join(bump_dir(data["id"]), CARRY_FILE) if _is_carried(data, name) else os.path.join(trees._family(data["family"]).patch_dir, name)


def _source(data: dict) -> str:
    """The repository that the trees of the bump come from: the scout's mirror, which has the new commit, and for a carry the family's checkout, whose `HEAD` is the pin (no network)."""
    return trees._family(data["family"]).checkout if data["carry"] else scout.mirror_path(data["family"])


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _report(data: dict) -> str:
    family = trees._family(data["family"])
    if data["carry"]:
        return _carry_report(data)
    lines = [f"# Bump {data['id']}: {data['family']} to {data['ref']}", "",
             f"The pin of `scripts/{os.path.basename(family.build_script)}` is `{data['pin_from'][:12]}`; the bump goes to `{data['pin_to']}` (`{data['ref']}`, "
             f"{data['date'][:10]}). Made {data['created']}.", "", f"State: {data['state']}." + (f" {data['why']}" if data["why"] else ""), "",
             f"The patches of `scripts/{os.path.basename(family.patch_dir)}` are replayed in the order the build script applies them, each on the new commit and the patches before it, with "
             "`git apply --check` as the build script applies them: the context must match exactly, with no fuzz and no three-way merge. `clean`: the patch applies, and "
             "`patches/<name>` is the patch as the replay committed it. `upstream`: it does not apply but applies in reverse, so the new commit has its change already: it is "
             "dropped, and has no file. `ported`: a job carried it over, and `patches/<name>` is the port. `conflict`: it applies neither way (upstream has changed what it "
             "touches, or has made part of it), and the replay stops there. `pending`: not tried yet. `repair`: a change that a repair job made so that a final job which failed passes, "
             "written after the others as `patches/<NNNN>-repair-<build>.patch`.", ""]
    return _report_rest(data, lines)


def _carry_report(data: dict) -> str:
    """`BUMP.md` of a carry: what is carried and what proved it, then what every bump has."""
    carried, proof = data["carry"], data["carry"]["proof"]
    lines = [f"# Bump {data['id']}: {data['family']} with {_patch_name(data)}", "",
             f"The change of the code job {carried['job']} is carried into the engine as the patch `{carried['patch']}`, after those of today. The pin of "
             f"`scripts/{os.path.basename(trees._family(data['family']).build_script)}` stays `{data['pin_from'][:12]}`. Made {data['created']}.", "",
             f"State: {data['state']}." + (f" {data['why']}" if data["why"] else ""), "",
             f"What proved it: the series `{proof['sid']}` of the campaign `{proof['campaign']}` (batch {proof['batch']}) on {proof['model']}: {proof['says']}. Numerics: {proof['numerics']}.", "",
             "Every patch is laid on the pin and the patches before it (`git apply`, the context as the patch has it). `clean`: it applies. `ported`: a job carried it over, because it was made beside other "
             "patches or on an older pin. `upstream`: it applies in reverse, so the engine has it already. `conflict`: it applies neither way. `pending`: not tried yet.", ""]
    return _report_rest(data, lines)


def _report_rest(data: dict, lines: list[str]) -> str:
    """`BUMP.md` from the table of the patches on."""
    lines += ["| patch | status | job | why |", "|---|---|---|---|"]
    for entry in data["patches"]:
        lines.append(f"| {entry['name']} | {entry['status']} | {_cell(entry.get('job') or '')} | {_cell(entry.get('why') or '')} |")
    if data["finals_failed"]:
        lines += _failed_finals_report(data["finals_failed"])
    if data["final"] is not None:
        lines += _final_report(data)
    if data["adopt"] is not None:
        lines += _adopt_report(data)
    if data["undo"] is not None:
        lines += _undo_report(data)
    return "\n".join(lines) + "\n"


def _job_state(code_id: str) -> str:
    try:
        return code.load(code_id)["state"]
    except (code.CodeError, OSError):
        return "unknown"


def _driver_attempts(code_id: str) -> list[int]:
    """The numbers of the attempts of the job that a driver made, `[]` for a job that was only built and checked as it was made. A final job has none: a driver's edit of its tree
    would make what was measured something that the patch files, which `adopt` installs, do not say."""
    return [each["n"] for each in code.load(code_id)["attempts"] if each["driver"] is not None]


def _estimate_lines(cells: list[dict] | None) -> list[str]:
    """The point estimates of a model's series (`bumpfinal._cells_record`), one line for each workload: the verdict's word, the difference of the pooled medians (`rel`) and the median of each arm
    (tok/s). The verdict lines say the word and the pooled difference; the medians of the arms say whether the two sides overlap."""
    lines = []
    for compared in cells or []:
        for workload, cell in compared.items():
            medians = "; ".join(f"{side} " + (", ".join(f"{arm} {figure:.1f}" for arm, figure in (cell.get(side) or {}).items() if isinstance(figure, (int, float))) or "no figure")
                                for side in ("old", "new"))
            rel = f"{cell['rel'] * 100:+.1f} %" if isinstance(cell.get("rel"), (int, float)) else "no figure"
            lines.append(f"  {workload}: {cell.get('word')}, new against old {rel}; medians (tok/s) {medians}")
    return lines


def _final_report(data: dict) -> list[str]:
    """The lines of `BUMP.md` about the final batch: its jobs (with the state each job has when the record is written) and, for each model, the verdict lines of its series and
    its numerics. A model has a section once the batch has ended and `bumpfinal.record_final` has put its results in the record."""
    final, carried = data["final"], data["carry"]
    against = "the same engine with the patch" if carried else "the new commit with the patches"
    if carried:
        lines = ["", "## The final jobs", "", f"The engine of today with `{carried['patch']}` alone as the change is built by one `port` job for each build, in the batch {final['batch']}: it runs the family's "
                 "checks and the adapter check, and measures each model below (an A-B-B-A of the pinned engine against the job's variant, and the numerics)."]
    else:
        lines = ["", "## The final jobs", "",
             f"The patches that apply are carried as one change on the bare new commit by one `port` job for each build, in the batch {final['batch']}: it builds the commit with them, "
             "runs the family's checks and the adapter check, and measures each model below (an A-B-B-A of the pinned engine against the job's variant, and the numerics, which run "
             "whatever the series says)."]
    lines += ["", "| build | job | state |", "|---|---|---|"]
    lines += [f"| {name} | {code_id} | {_job_state(code_id)} |" for name, code_id in final["jobs"].items()]
    if _measured_none(final):
        lines += ["", f"Series and numerics {NOT_MEASURED}."]
    for model, found in final["series"].items():
        lines += ["", f"## {model}", "", f"Series of the pinned engine against {against}, and the point estimates behind its words:", "", "```", *found,
                  *_estimate_lines(final["cells"].get(model)), "```", ""]
        measured = final["numerics"].get(model)
        lines.append("Numerics: " + (f"{measured['state']}" + (f": {measured['why']}" if measured["why"] else "") if measured else "not recorded") + ".")
    return lines


def _failed_finals_report(failed: list[dict]) -> list[str]:
    """The lines of `BUMP.md` about the final batches that a repair put aside (`BUMP.json["finals_failed"]`): the jobs of each, with the state each has now and the repair job of a build."""
    lines = ["", "## The final batches put aside", "",
             "A final batch with a job that failed is put aside when a repair (`bump repair`) ends: its patch is in the table above, and the final jobs below are those of a later batch.", "",
             "| batch | build | job | state | repair job |", "|---|---|---|---|---|"]
    for each in failed:
        for build, code_id in each["jobs"].items():
            repair = (each.get("repairs") or {}).get(build)
            lines.append(f"| {each['batch']} | {build} | {code_id} | {_job_state(code_id)} | {repair['job'] if repair else ''} |")
    return lines


def _adopt_report(data: dict) -> list[str]:
    """The lines of `BUMP.md` about the adoption: the steps that are done, why each model's numerics is accepted, the commit, and the two lists the driver works from before the
    commit (the lines that still name the old ref, and the data that is coupled to the pin)."""
    adoption = data["adopt"]
    done = ", ".join(adoption["steps"]) or "none yet"
    left = "It was not committed." if data["undo"] else f"No commit yet: `scripts/overgear bump commit {data['id']}` makes it." if data["carry"] else f"No commit yet: the driver rewrites the lines below, then `scripts/overgear bump commit {data['id']}` makes it."
    lines = ["", "## The adoption", "",
             f"`scripts/overgear bump adopt` began on {adoption['date']}. Steps done, of {', '.join(ADOPT_STEPS)}: {done}. "
             + (f"The commit is `{adoption['commit']}` (local, not pushed)." if adoption["commit"] else left)]
    if adoption["basis"]:
        lines += ["", "Numerics, by model:", ""] + [f"- {model}: {why}" for model, why in adoption["basis"].items()]
    else:
        lines += ["", f"Numerics {NOT_MEASURED}."]
    if adoption["accepted"]:
        lines += ["", "Accepted although a rule refuses it without proof or words:", ""] + [f"- {what}: {why}" for what, why in adoption["accepted"].items()]
    if data["carry"]:  # the pin stays: nothing names an old one
        return lines
    lines += ["", f"### Lines that still name `{adoption['ref_from']}`", ""]
    lines += ([f"- `{found['path']}:{found['line']}`: {found['text']}" for found in adoption["mentions"]] if adoption["mentions"] else ["None."])
    lines += ["", "### Data that is coupled to the pin, to read again", ""]
    lines += ([f"- `{found['path']}`: {found['text']}" for found in adoption["reread"]] if adoption["reread"] else ["None."])
    return lines


def _undo_words(undone: dict) -> str:
    """How the engine went back, as `bump show`, `BUMP.md` and the record say it."""
    if "build" not in undone["steps"]:  # also when `rebuilt` is true already: that build may have failed
        return "the engine has not gone back yet"
    return "the old pin was built again, because no folder held a build that is provably of it" if undone["rebuilt"] else "the build of before was still there"


def _undo_report(data: dict) -> list[str]:
    """The lines of `BUMP.md` about the undo: why, the steps that are done, how the engine went back, and the commit, or the file that keeps what an adoption with no commit had written."""
    undone = data["undo"]
    if undone["commit"]:
        kept = f"The commit is `{undone['commit']}` (local, not pushed)."
    elif data["adopt"]["commit"]:
        kept = "No commit yet."
    else:
        kept = "The adoption had no commit, so the undo makes none" + (f": what it had written is in `{UNDONE_PATCH}`." if os.path.exists(os.path.join(bump_dir(data["id"]), UNDONE_PATCH)) else ".")
    return ["", "## The undo", "",
            f"`scripts/overgear bump undo` began on {undone['date']}. Why: {undone['why'] or 'not said'}. Steps done, of {', '.join(UNDO_STEPS)}: {', '.join(undone['steps']) or 'none yet'}; "
            f"{_undo_words(undone)}. {kept}"]


def save(data: dict) -> None:
    """Writes `BUMP.json` and `BUMP.md` (made from it), each whole or not at all, under a lock on the dossier."""
    directory = bump_dir(data["id"])
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        fsio.write_json(os.path.join(directory, BUMP_FILE), data)
        fsio.write_text(os.path.join(directory, REPORT_FILE), _report(data))
    finally:
        os.close(fd)


# ------------------------------------------------------------------ the final job

def _entries_on(config: dict, family: str) -> list[tuple[dict, str]]:
    """The registry's entries of the models that run on an engine of the family (`models_on`), each with that engine, in the registry's order."""
    try:
        entries = adaptercheck.read_registry(os.path.join(config["data_dir"], "registry.json"))
    except (OSError, ValueError) as error:
        raise BumpError(f"the launcher's registry says which models run on {family}, and it cannot be read: {error}") from None
    found = []
    for entry in entries:
        try:
            engine = scout.installed_start(config, entry["id"])["engine"]
        except scout.ScoutError:
            start = (entry.get("options") or {}).get("start")
            engine = start.get("engine") if isinstance(start, dict) else None
        if engine in adaptercheck.FAMILY_ENGINES[family]:
            found.append((entry, engine))
    return found


def models_on(config: dict, family: str) -> list[str]:
    """The registered models that run on an engine of the family, in the registry's order: those that the launcher starts there (`scout.installed_start`). One whose start is refused now (no
    memory for it, a patch of its engine that the launcher refuses) counts by its adopted start: it is on that engine again as soon as the reason is gone."""
    return [entry["id"] for entry, _ in _entries_on(config, family)]


def _architectures_at(config: dict, family: str, pin: str) -> frozenset | None:
    """The architectures that the family's build at `pin` reads, by the list beside it: that build is in one of the two folders of an engine of the family (`scripts/build-place.sh`), or in the engine's own
    while no build has led its name anywhere. None when no folder is of that pin."""
    for engine in adaptercheck.FAMILY_ENGINES[family]:
        try:
            program = _built_executable(config, engine)
        except (KeyError, TypeError):
            continue
        name = os.path.dirname(os.path.dirname(program))
        for folder in (name, f"{name}.a", f"{name}.b"):
            try:
                with open(os.path.join(folder, build_stamp.STAMP_FILE), encoding="utf-8") as handle:
                    built = json.load(handle)["pin"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if built == pin:
                return duel.architectures_of({"llama": {engine: {"server_bin": folder + program[len(name):]}}}, engine)
    return None


def split_models(config: dict, family: str, pin: str) -> tuple[list[str], list[tuple[str, str]]]:
    """The models that run on an engine of the family (`models_on`), told apart by what its version `pin` does with their architecture, `(shared, bound)`. `shared`: the ids of those that it reads too, so that they can be
    measured on it and run on it again. `bound`: `(id, architecture)` of those that it does not read and the build in use does: they are on that build alone, and going back to `pin` takes the engine from them. A
    model that neither reads (its adopted start is on the engine, and it waits for a version that reads it) is in none of the two: there is nothing to measure and nothing to lose. What `pin` reads is said by the
    list of its build, else by its source in the scout's mirror (git may have to fetch that file). A model whose architecture is not known, and every model of a Strata engine, which has no such list, is in `shared`."""
    shared, bound = [], []
    listed = _architectures_at(config, family, pin) if trees.is_llama(family) else None
    for entry, engine in _entries_on(config, family):
        arch = (entry.get("descriptor") or {}).get("arch")
        if not arch or not trees.is_llama(family) or (arch in listed if listed else _names_architecture(scout.mirror_path(family), pin, arch)):
            shared.append(entry["id"])
        elif arch in (duel.architectures_of(config, engine) or (arch,)):  # a build with no list says nothing against it
            bound.append((entry["id"], arch))
    return shared, bound


def _measured_none(final: dict) -> bool:
    """Whether the final batch was made with no model: it has no speed entry. A batch that cannot be read says nothing."""
    try:
        return not _final_models(final)
    except (batch.BatchError, OSError):
        return False


def _unmeasured(family: str, models: list[str]) -> str:
    """Why a bump that was run with no model cannot be adopted any more: these run on the engine now, and the old version reads them."""
    one = len(models) == 1
    return (f"{' and '.join(models)} {'runs' if one else 'run'} on {family} now, and the final batch measured none: make the bump again (scripts/overgear bump new {family}) "
            f"and name {'it' if one else 'them'}")


def _unread(family: str, ref: str, bound: list[tuple[str, str]]) -> str:
    """What going back to `ref` does to the models that only the build in use reads (`split_models`)."""
    one = len(bound) == 1
    return f"{' and '.join(f'{model} ({arch})' for model, arch in bound)} {'runs' if one else 'run'} on {family}, and {ref} does not read {'it' if one else 'them'}"


def _built_executable(config: dict, engine: str) -> str:
    """The executable of the launcher's own build of `engine`, from the launcher's configuration (`server_bin` of a llama.cpp engine, the `exe` of a Strata one). `KeyError` for an
    engine that the configuration does not name."""
    node = config
    for key in arms.config_path(engine):
        node = node[key]
    return node["server_bin"] if "server_bin" in node else node["exe"]


# ------------------------------------------------------------------ run

def _final_models(final: dict) -> list[str]:
    """The registered models that a final batch measures, in the order the speed entries of the batch have them."""
    return [entry["spec"]["model_id"] for entry in batch.Batch.open(final["batch"]).read()["speed"]]


# ------------------------------------------------------------------ adoption

def _locked(path: str) -> bool:
    """Whether another process holds a `flock` on the file `path`; a file that does not exist is held by nobody (and is not made)."""
    if not os.path.isfile(path):
        return False
    try:
        with open(path, "a", encoding="utf-8") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
    except OSError:
        return False
    return False


class _OneProcess:
    """`<dossier>/<lock>`, a `flock` held for the body of the `with`: a second process that wants it is refused with `refusal` (a `BumpError`). Two `adopt` of one bump would write the
    same files at once, and two `run` would make two jobs and two batches for one patch and write one record each. The system lets the lock go when the process ends, a kill included,
    and a process that the holder started does not keep it (the file is not inherited)."""

    def __init__(self, bump_id: str, lock: str, refusal: str):
        self.path, self.refusal = os.path.join(bump_dir(bump_id), lock), refusal
        self.handle = None

    def __enter__(self):
        self.handle = open(self.path, "a", encoding="utf-8")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.close()
            raise BumpError(self.refusal) from None
        return self

    def __exit__(self, *exception):
        self.handle.close()


def _read_text(path: str) -> str:
    """The text of a file as it is, line ends untouched."""
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            return handle.read()
    except OSError as error:
        raise BumpError(f"cannot read {path}: {error.strerror or error}") from None
    except UnicodeDecodeError:
        raise BumpError(f"{path} is not UTF-8 text") from None


def _write_text(path: str, text: str) -> None:
    """The file `path` as `text`, whole or not at all and with the mode it had: `fsio.write_text` leaves a file that nobody else can read or run, and a build script has to stay
    executable."""
    mode = stat.S_IMODE(os.stat(path).st_mode) if os.path.exists(path) else 0o644
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".write.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _git(repo: str, *args: str, check: bool = True):
    """`git -C repo args` in the fixed environment of `trees.py`; `BumpError` for a failure when `check`."""
    done = trees._run(repo, *args)
    if check and done.returncode:
        raise BumpError(f"git {args[0]} failed in {repo}: {(done.stderr or done.stdout).strip() or 'exit code %d' % done.returncode}")
    return done

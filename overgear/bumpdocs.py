"""`bumpdocs`: what the adoption of a bump writes in the files of the repository: the `PIN=` line, the patch table with its paragraph of dropped patches, the record in `docs/amd-rdna3.md`, and the two lists of
`BUMP.md`, what still names the old ref and which data is coupled to the pin. Here are the texts; `overgear.bumpadopt` writes them, each step once."""

from __future__ import annotations

import json
import os
import re

from overgear import adopt as adopt_phase, bumpfile, bumpfinal, bumpjudge, bumpreplay, code, enginetable, paths, scout, trees
from overgear.common import markdown_table

RECORD_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "bump-record.md")
# What `git grep` reads for the lines that name the old ref, and what it leaves out (the record of measurements is history).
MENTION_PATHS = ("AGENTS.md", "README.md", "docs/", "engines/", "firemine/", "overgear/", "scripts/", "tests/")
MENTION_EXCLUDED = ("docs/amd-rdna3.md",)
MENTION_SPEC = (*MENTION_PATHS, *(f":(exclude){path}" for path in MENTION_EXCLUDED))


# ------------------------------------------------------------------ adoption

def _family_files(data: dict, repo: str) -> dict:
    """The files of the family that an adoption writes, relative to the repository (always with `/`: they are git pathspecs): `script`, `patch_dir` and `readme` (the Strata
    families' README in the patch directory; llama.cpp's table is a section of another document, `_patch_section`)."""
    family = trees._family(data["family"])
    root = os.path.realpath(repo)

    def relative(path: str) -> str:
        real = os.path.realpath(path)
        if not real.startswith(root + os.sep):
            raise bumpfile.BumpError(f"{path} is not inside the repository {repo}: a bump adopts into the repository that holds the family's build script and patch directory")
        return os.path.relpath(real, root)

    patch_dir = relative(family.patch_dir)
    return {"script": relative(family.build_script), "patch_dir": patch_dir, "readme": table[0] if (table := _patch_section(data["family"])) else f"{patch_dir}/README.md"}


def _patch_section(family: str) -> tuple[str, str] | None:
    """The document and the heading of the section that hold the family's patch table, whose rows go by the number of the patch; None for a family whose table is the README beside its patches, by name."""
    return enginetable.FAMILIES[family].patch_table


def _written(files: dict) -> list[str]:
    """The four paths that an adoption writes, of the `files` of a family (`_family_files`), in this order: the build script, the patch directory, the document with the patch table, the record."""
    return [files["script"], files["patch_dir"], files["readme"], adopt_phase.RECORD_FILE]


def _commit_files(data: dict, files: dict) -> list[str]:
    """What the commit of the adoption takes of the paths that it writes: the four of a move, and of a carry its one patch file, the document with the patch table and the record."""
    return [f"{files['patch_dir']}/{data['carry']['patch']}", files["readme"], adopt_phase.RECORD_FILE] if data["carry"] else _written(files)


def _driver_files(data: dict, repo: str, files: dict) -> list[str]:
    """The files that BUMP.md lists (lines that name the old ref, data to read again) which the driver changed after the adoption and nobody committed: `adopt` refused to begin while a tracked
    file of the lists had an uncommitted change (`MENTION_SPEC`), so what is changed in them is the driver's."""
    adoption = data["adopt"]
    listed = sorted({found["path"] for found in adoption["mentions"] + adoption["reread"]} - set(_written(files)))
    return [path for path in listed if bumpfile._git(repo, "status", "--porcelain", "--", path).stdout.strip()]


def _ref_from(data: dict) -> str:
    """The ref of the old pin (of a carry, which has one pin, its first 12 digits): the tag of the family's pattern that the mirror has on that commit (the first, by name, when it has several), else the commit's first 12 digits."""
    if data["carry"]:
        return data["pin_from"][:12]
    done = scout._run(scout.mirror_path(data["family"]), "tag", "--points-at", data["pin_from"])
    tags = sorted(name for name in done.stdout.split() if re.fullmatch(bumpfile.TAG_PATTERNS[data["family"]], name)) if done.returncode == 0 else []
    return tags[0] if tags else data["pin_from"][:12]


def _pin_comment(data: dict) -> str:
    """The comment that follows the `PIN=` of a build script that has one (llama's): `tag <ref>, <date>` of the new commit, and without `tag` for a ref that is no tag."""
    ref = data["ref"][:12] if re.fullmatch(r"[0-9a-f]{40}", data["ref"]) else data["ref"]
    return f"tag {ref}, {data['date'][:10]}" if re.fullmatch(bumpfile.TAG_PATTERNS[data["family"]], data["ref"]) else f"{ref}, {data['date'][:10]}"


_PIN_LINE = re.compile(r"(?m)^(PIN=)([0-9a-f]{40})(?:([ \t]+)#[^\n]*)?([ \t]*)$")


def _pin_text(data: dict, text: str) -> str:
    """The build script's text with the `PIN=` line moved to the new commit. A trailing comment (llama's `# tag b12977 (v1.1.1), 2026-12-04`) becomes `_pin_comment`; a line with
    none gets none; the comment block above the line is the driver's. `BumpError` for a script with no such line."""
    if not _PIN_LINE.search(text):
        raise bumpfile.BumpError("the build script has no PIN=<40 hex digits> line")
    return _PIN_LINE.sub(lambda found: found.group(1) + data["pin_to"] + (f"{found.group(3)}# {_pin_comment(data)}" if found.group(3) else "") + found.group(4), text, count=1)


# ---- the patch table

def _cells(line: str) -> list[str]:
    """The cells of a line of a Markdown table (a `|` that is escaped with a backslash is no separator); empty for a line that is none."""
    if not line.lstrip().startswith("|"):
        return []
    return [cell.strip() for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def _table_block(lines: list[str]) -> tuple[int, int] | None:
    """`(header, end)`: the line of the first table whose first header cell is `Patch`, and the line after its last row; `None` when there is none."""
    for index, line in enumerate(lines):
        if _cells(line)[:1] == ["Patch"]:
            end = index
            while end < len(lines) and lines[end].lstrip().startswith("|"):
                end += 1
            return index, end
    return None


_NUMBERS = re.compile(r"\d{4}(?: to \d{4})?(?:, \d{4}(?: to \d{4})?)*")


def _row_patches(key: str, names: list[str]) -> set[str]:
    """The patches of `names` that the first cell of a row of the table names: the file name without `.patch` (the Strata READMEs) or whole (strata-nemochonk's), or numbers (llama.cpp's section: `0002`,
    `0001, 0007, 0008`, `0009 to 0019`). A cell that is neither names none."""
    key = key.strip("` ")
    for name in names:
        if key in (name, name[:-len(".patch")]):
            return {name}
    if not _NUMBERS.fullmatch(key):
        return set()
    wanted: set[int] = set()
    for piece in key.split(", "):
        first, _, last = piece.partition(" to ")
        wanted.update(range(int(first), int(last or first) + 1))
    return {name for name in names if name[:4].isdigit() and int(name[:4]) in wanted}


def _judged_job(data: dict) -> str:
    """The final job whose checks the records name: the first, and of a carry the one of the build that the change was made for."""
    final_jobs = data["final"]["jobs"]
    return final_jobs[data["carry"]["flavour"] or data["family"]] if data["carry"] else next(iter(final_jobs.values()))


def _patch_words(data: dict) -> dict:
    """What the paragraphs and the cells of a patch table say: the old and the new ref, the date, the dropped patches (`upstream`), the ported ones with their job, the repair patches
    with their job and what they repair, the checks of the final job and the numerics of the models."""
    adoption = data["adopt"]
    first_job = _judged_job(data)
    names = [check["name"] for check in code.load(first_job)["checks"]]
    basis = adoption["basis"]
    numerics_words = bumpfile.NOT_MEASURED if not basis else "passed" if set(basis.values()) == {"passed"} else "; ".join(f"{model} {why}" for model, why in basis.items())
    return {"all": [entry["name"] for entry in data["patches"]], "dropped": [entry["name"] for entry in data["patches"] if entry["status"] == "upstream"],
            "ported": [(entry["name"], entry.get("job")) for entry in data["patches"] if entry["status"] == "ported" and not bumpfile._is_carried(data, entry["name"])],  # the row of the carried patch is written once, whole
            "repaired": [(entry["name"], entry.get("job"), entry.get("why") or "repairs the series") for entry in data["patches"] if entry["status"] == "repair"],
            "tail": f"build, {', '.join(names)} passed, numerics {numerics_words}"}


def _with_cell_text(line: str, column: int, text: str) -> str:
    """The row `line` of a table with `text` added at the end of the cell `column` (from 0), the line end and every other cell as they were."""
    body = line.rstrip("\r\n")
    parts = re.split(r"(?<!\\)\|", body)
    parts[column + 1] = parts[column + 1].rstrip() + text + " "
    return "|".join(parts) + line[len(body):]


def _repair_row(data: dict, columns: int, checked: int | None, name: str, job: str | None, why: str, words: dict) -> str:
    """The row of a repair patch in a patch table of `columns` columns: its first cell names it as the other rows do (llama.cpp's table by number, a Strata README by file name without
    `.patch`), its second says what it repairs, and its `Checked` cell (when the table has one) says it as for a ported patch: `ported to <ref> on <date> (overgear bump <id>, job <job>):
    <checks passed, numerics>`. A table with no such column (llama.cpp's) has that sentence at the end of the second cell."""
    adoption = data["adopt"]
    key = name[:4] if _patch_section(data["family"]) else name[:-len(".patch")]
    said = f"ported to {data['ref']} on {adoption['date']} (overgear bump {data['id']}, job {job}): {words['tail']}"
    own = checked is not None and checked > 1  # a `Checked` column of its own, after the one that says what the patch does
    cells = [key, bumpfile._cell(why if own else f"{why}; {said}")] + [""] * (columns - 2)
    if own:
        cells[checked] = bumpfile._cell(said)
    return "| " + " | ".join(cells) + " |\n"


def _carry_row(data: dict, columns: int, rows: list[str]) -> str:
    """The row of the carried patch: its first cell names it as the rows that are there do (llama.cpp's by number, strata-nemochonk's by the whole file name, else the name without `.patch`), its second has the subject, and its last
    says who carried it, when and what judged it."""
    adoption, carried, words = data["adopt"], data["carry"], _patch_words(data)
    whole = any(_cells(row)[0].strip("` ").endswith(".patch") for row in rows if _cells(row))
    key = carried["patch"][:4] if _patch_section(data["family"]) else f"`{carried['patch']}`" if whole else bumpfile._patch_name(data)
    said = bumpfile._cell(f"carried on {adoption['date']} (overgear bump {data['id']}, job {carried['job']}): {words['tail']}")
    cells = [key, bumpfile._cell(bumpreplay._subject(bumpreplay._read_patch(data, carried["patch"]), carried["patch"]))] + [""] * (columns - 2)
    cells[-1] = said if columns > 2 else f"{cells[-1]}; {said}"
    return "| " + " | ".join(cells) + " |\n"


def _edit_table(text: str, data: dict) -> tuple[str, list[str]]:
    """`text` (a README, or the section of the llama.cpp document) with the rows of the dropped patches removed, the paragraph `Dropped at the move from <old ref> to <ref> (<date>),
    because upstream has them: <names>.` after the table, and, in the `Checked` cell of each ported patch, `; ported to <ref> on <date> (overgear bump <id>, job <job>): build,
    <checks> passed, numerics <result>`. A patch that has no such cell (llama.cpp's table has no `Checked` column, and a row may name several patches) is told in a paragraph after
    the table instead; each paragraph is one line, so that the lines this adoption wrote are told from the others by their words. Also returns the first cells of the rows
    that name dropped patches and kept ones together, which no edit can settle: the driver does. A repair patch, which no row of the table names yet, gets a row at the end of the table
    (`_repair_row`) that says what it repairs. Done once: a paragraph, a cell or a row that is there already is left as it is. `BumpError` for a text with no patch table."""
    adoption, words = data["adopt"], _patch_words(data)
    ref_from, ref, date = adoption["ref_from"], data["ref"], adoption["date"]
    lines = text.splitlines(keepends=True)
    block = _table_block(lines)
    if block is None:
        raise bumpfile.BumpError("the patch table (a table whose first column is `Patch`) is not in the text")
    header, end = block
    checked = next((index for index, cell in enumerate(_cells(lines[header])) if cell == "Checked"), None)
    dropped, ported = set(words["dropped"]), dict(words["ported"])
    flagged: list[str] = []
    unplaced: list[str] = []
    rows = []
    seen: set[str] = set()
    for line in lines[header + 2:end]:
        cells = _cells(line)
        named = _row_patches(cells[0], words["all"]) if cells else set()
        seen |= named
        if named and named <= dropped:
            continue
        if named & dropped:
            flagged.append(cells[0])
        here = named & set(ported)
        if here and (checked is None or len(named) != 1):
            unplaced += sorted(here - set(unplaced))
        elif here:
            marker = f"(overgear bump {data['id']}, job {ported[next(iter(here))]})"
            if marker not in line:
                line = _with_cell_text(line, checked, f"; ported to {ref} on {date} {marker}: {words['tail']}")
        rows.append(line)
    for name, job, why in words["repaired"]:
        if name not in seen:
            if rows and not rows[-1].endswith("\n"):
                rows[-1] += "\n"
            rows.append(_repair_row(data, len(_cells(lines[header])), checked, name, job, why, words))
    carried = data.get("carry")
    if carried and carried["patch"] not in seen:
        if rows and not rows[-1].endswith("\n"):
            rows[-1] += "\n"
        rows.append(_carry_row(data, len(_cells(lines[header])), rows))
    lines = lines[:header + 2] + rows + lines[end:]
    end = header + 2 + len(rows)
    paragraphs = []
    drop_marker = f"Dropped at the move from {ref_from} to {ref} ("
    if dropped and drop_marker not in text:
        names = ", ".join(name[:-len(".patch")] for name in words["all"] if name in dropped)
        paragraphs.append(f"{drop_marker}{date}), because upstream has them: {names}.")
    port_marker = f"Ported at the move from {ref_from} to {ref} ("
    if unplaced and port_marker not in text:
        names = ", ".join(f"{name[:-len('.patch')]} (job {ported[name]})" for name in unplaced)
        paragraphs.append(f"{port_marker}{date}) by overgear bump {data['id']}, because upstream changed what they touch: {names}. {words['tail'][0].upper()}{words['tail'][1:]}.")
    if paragraphs:
        if not lines[end - 1].endswith("\n"):
            lines[end - 1] += "\n"
        lines[end:end] = [piece for paragraph in paragraphs for piece in ("\n", paragraph + "\n")]
    return "".join(lines), flagged


def _table_part(family: str, text: str) -> tuple[str, str, str]:
    """`text`, the document with the family's patch table, as `(what comes before, the part about the patches, what comes after)`: a family's README is that part whole, and in the multi-engine
    document it is the section of the first llama.cpp (`_patch_section`, up to the next section), empty when there is none."""
    section = _patch_section(family)
    if not section:
        return "", text, ""
    lines = text.splitlines(keepends=True)
    start = next((index for index, line in enumerate(lines) if line.rstrip("\r\n") == section[1]), len(lines))
    stop = next((index for index in range(start + 1, len(lines)) if lines[index].startswith("## ")), len(lines))
    return "".join(lines[:start]), "".join(lines[start:stop]), "".join(lines[stop:])


def _patch_table_text(data: dict, text: str) -> tuple[str, list[str]]:
    """`_edit_table` of the part of `text` that has the family's patch table (`_table_part`), the rest of the document as it was. `BumpError` for a document with no such section or no table in it."""
    before, part, after = _table_part(data["family"], text)
    section = _patch_section(data["family"])
    if section and not part:
        raise bumpfile.BumpError(f"{section[0]} has no section `{section[1]}`: llama.cpp's patch table is in it")
    edited, flagged = _edit_table(part, data)
    return before + edited + after, flagged


# ---- the steps

def _own_heading(data: dict, repo: str, heading: str) -> str:
    """`heading` (`## ... (<date>)`) as the record of this bump has it: with the bump's id at its end when another bump's record of that day has the same one. A move that is made, or taken back, a
    second time on one day has the version and the day of the first, whose record stays."""
    lines = adopt_phase._read_record(repo).splitlines()
    if heading in lines:
        start = lines.index(heading) + 1
        stop = next((index for index in range(start, len(lines)) if lines[index].startswith("## ")), len(lines))
        if not any(f"bump `{data['id']}`" in line for line in lines[start:stop]):
            return f"{heading[:-1]}, bump {data['id']})"
    return heading


def _series_table(lines: list[str]) -> list[str]:
    """The verdict lines of a model's series as a Markdown table, `workload`, `verdict` and what the line says after the verdict; the lines as they are in a code block when none is a verdict."""
    rows = []
    for line in lines:
        found = bumpjudge._VERDICT_LINE.fullmatch(line)
        if found:
            workload, rest = found.groups()
            word = rest.split(" (")[0].split(";")[0].strip()
            rows.append((workload, word, bumpfile._cell(rest[len(word):].strip())))
    return markdown_table(["workload", "verdict", "what the series measured"], rows) if rows else ["```", *lines, "```"]


def _record_values(data: dict) -> dict:
    """The fields of `templates/bump-record.md` but the heading, made from the record of the bump and the jobs it names."""
    adoption, final, words = data["adopt"], data["final"], _patch_words(data)
    patches = markdown_table(["patch", "status", "job", "why"], [(entry["name"], entry["status"], entry.get("job") or "", bumpfile._cell(entry.get("why") or ""))
                                                                          for entry in data["patches"]]) if data["patches"] else ["None: firemine has no patch for this engine."]
    names = [check["name"] for check in code.load(_judged_job(data))["checks"]]
    against = "the same engine with the patch" if data["carry"] else "the new commit with the patches"
    builds = ", ".join(f"{build} (job {code_id})" for build, code_id in final["jobs"].items())
    models = []
    for model, lines in final["series"].items():
        slug = bumpfinal._campaign_slug(data["id"], model, len(data["finals_failed"]) + 1)
        models += [f"Model `{model}`, measured as the launcher starts it: an A-B-B-A of the pinned engine against {against} (series `bump` of the campaign "
                   f"`{slug}`, `{adopt_phase._tilde(os.path.join(paths.campaign_root(), slug))}`):", "", *_series_table(lines), "",
                   f"Numerics of the model: {adoption['basis'].get(model, 'not recorded')}.", ""]
    if not models:
        models = [f"Series and numerics {bumpfile.NOT_MEASURED}."]
    checked = f"{', '.join('`%s`' % name for name in names)} passed on {'the final job of the build that the change was made for' if data['carry'] else 'every final job'}: {builds}. {words['tail'][0].upper()}{words['tail'][1:]}."
    if data["carry"]:
        carried, proof = data["carry"], data["carry"]["proof"]
        entry = next(entry for entry in data["patches"] if bumpfile._is_carried(data, entry["name"]))
        return {"date": adoption["date"], "bump": data["id"], "dossier": adopt_phase._tilde(bumpfile.bump_dir(data["id"])), "family": data["family"], "pin": data["pin_to"], "patch": carried["patch"],
                "subject": bumpfile._cell(bumpreplay._subject(bumpreplay._read_patch(data, carried["patch"]), carried["patch"])), "job": carried["job"],
                "proof": bumpfile._cell(f"{proof['model']}, series `{proof['sid']}` of the campaign `{proof['campaign']}`: {proof['says']}; numerics {proof['numerics']}"),
                "why": f"The change did not apply as the job made it. It was {entry['why']}." if entry["status"] == "ported" else "The change applied as the job made it.",
                "checks": checked, "models": "\n".join(models).rstrip("\n")}
    return {"date": adoption["date"], "bump": data["id"], "dossier": adopt_phase._tilde(bumpfile.bump_dir(data["id"])), "family": data["family"],
            "ref_from": adoption["ref_from"], "pin_from": data["pin_from"], "ref": data["ref"], "pin_to": data["pin_to"], "commit_date": data["date"][:10],
            "patches_table": "\n".join(patches), "checks": checked,
            "models": "\n".join(models).rstrip("\n")}


def _mentions(data: dict, repo: str) -> list[dict]:
    """The lines of the repository's documents and code that still name the old ref (`git grep -n -w`, `MENTION_PATHS`, `MENTION_EXCLUDED` left out), `{"path", "line", "text"}` each,
    for the driver to rewrite: a whole word only, so that `v9.9.1` does not list the lines of `v9.9.10` and `b100` those of `b1000`. A pin that has no tag has its first 12 digits as
    its ref (`_ref_from`), which is the start of a word that the whole commit id and every longer abbreviation of it are too (`<12 digits>` followed by up to 28 more hex digits), so
    those lines are found and a longer hash that only starts with them is not. The lines this adoption wrote itself (the paragraphs and cells that say `Dropped at the move from
    <old ref>` or `overgear bump <id>`) are not among them."""
    ref = data["adopt"]["ref_from"]
    pattern = ["-E", "-e", f"{ref}[0-9a-f]{{0,28}}"] if re.fullmatch(r"[0-9a-f]{12}", ref) else ["-F", "-e", ref]
    done = bumpfile._git(repo, "grep", "-n", "-w", *pattern, "--", *MENTION_SPEC, check=False)
    if done.returncode not in (0, 1):
        raise bumpfile.BumpError(f"git grep failed in {repo}: {(done.stderr or done.stdout).strip()}")
    ours = (f"Dropped at the move from {ref} to ", f"Ported at the move from {ref} to ", f"overgear bump {data['id']}")
    found = []
    for line in done.stdout.splitlines():
        path, _, rest = line.partition(":")
        number, _, text = rest.partition(":")
        if number.isdigit() and not any(mark in text for mark in ours):
            found.append({"path": path, "line": int(number), "text": text.strip()[:240]})
    return found


def _reread(data: dict, repo: str, files: dict) -> list[dict]:
    """The data of firemine that is coupled to the pin and that the move may have outdated, `{"path", "text"}` each: `arms.REFUSED_LLAMA_FLAGS` when `common/arg.cpp` differs between
    the two commits (llama.cpp); `strata_q4.MTP_REVISION` when the new `terminal/tools/mtp_fetch.py` does not name it (strata-q4); `terminal/requirements.txt` when it differs (the
    Strata families); the exams whose `base_patches` name a patch that was dropped; and the rows of the patch table that name dropped and kept patches together. The files of the
    two commits are compared by the object ids that the mirror's trees give, so no file content is fetched."""
    family, pin_from, pin_to = data["family"], data["pin_from"], data["pin_to"]
    mirror, found = scout.mirror_path(family), []

    def blob(commit: str, path: str) -> str | None:
        done = scout._run(mirror, "rev-parse", "--verify", "--quiet", f"{commit}:{path}", offline=True)
        return done.stdout.strip() if done.returncode == 0 else None

    def changed(path: str) -> bool:
        return blob(pin_from, path) != blob(pin_to, path)

    between = f"between {data['adopt']['ref_from']} and {data['ref']}"
    if trees.is_llama(family) and changed("common/arg.cpp"):
        found.append({"path": "overgear/arms.py", "text": f"common/arg.cpp changed {between}: read `REFUSED_LLAMA_FLAGS` again against the flags of the new server"})
    packages = enginetable.FAMILIES[family].requirements
    if packages and changed(packages):
        found.append({"path": files["script"], "text": f"{packages} changed {between}: the build installed the new one into the engine's virtual environment; read what changed"})
    if family == "strata-q4":
        from firemine.engines import strata_q4
        fetch = os.path.join(bumpfile.bump_dir(data["id"]), bumpfile.REPLAY_DIR, "terminal", "tools", "mtp_fetch.py")
        try:
            named = strata_q4.MTP_REVISION in bumpfile._read_text(fetch)
            why = None if named else (f"terminal/tools/mtp_fetch.py of {data['ref']} does not name `MTP_REVISION` {strata_q4.MTP_REVISION[:8]}, so `strata-q4-prep` refuses "
                                      "to prepare: move it with the checkout, after a new measurement")
        except bumpfile.BumpError as error:
            why = f"cannot check `MTP_REVISION` {strata_q4.MTP_REVISION[:8]} against terminal/tools/mtp_fetch.py of {data['ref']}: {error}"
        if why:
            found.append({"path": "firemine/engines/strata_q4.py", "text": why})
    dropped = {entry["name"] for entry in data["patches"] if entry["status"] == "upstream"}
    exams = os.path.join(repo, "overgear", "exams")
    for name in sorted(os.listdir(exams)) if os.path.isdir(exams) else []:
        try:
            with open(os.path.join(exams, name), encoding="utf-8") as handle:
                exam = json.load(handle)
        except (OSError, ValueError):
            continue
        gone = sorted(dropped & set(exam.get("base_patches") or [])) if isinstance(exam, dict) and exam.get("family") == family and name.endswith(".json") else []
        if gone:
            found.append({"path": f"overgear/exams/{name}", "text": f"`base_patches` names {', '.join(gone)}, which this bump dropped because upstream has it: the exam's base is another one now"})
    table = bumpfile._read_text(os.path.join(repo, files["readme"]))
    for key in _patch_table_text(data, table)[1]:
        found.append({"path": files["readme"], "text": f"the row `{key}` names patches that were dropped and patches that stay: edit it by hand"})
    return found

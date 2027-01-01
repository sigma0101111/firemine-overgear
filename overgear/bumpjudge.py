"""`bumpjudge`: may a bump be adopted? `adoptable` reads what the final batch measured and says every reason against it; `_carry_reasons` does it for a carry, which must have made a model faster.

`adoptable` says why a bump is not adoptable: the final batch is
done, every final job passed, no series of a model says `slower` or `not evaluated` (a prompt reading, a `<workload>.read` cell, that was not evaluated is said and refuses nothing), no series says `no difference measured` where the point estimates are a loss (the new commit more than
1 % below the pinned engine, or every new arm below every old arm: `LOSS_REL`; `bump show` prints them), no patch was dropped or cut down on a driver's note alone (`unproven`, unless the
original applies in reverse to the final tree), and the numerics passed (or, for a model whose numerics could not run, an identical x3 probe of llama.cpp against the pinned build). The
user's words (`--numerics-skipped-ok`, `--loss-ok`, `--drops-ok`) accept what a rule refuses, and are kept in the record. The pinned build that the series measure against has to be provably
the old pin with its patches (`bumpfinal.check_pinned_builds`: its build stamp, `variants.pinned_stamp`), and the build that `adopt` makes the new pin's (`bumpadopt.check_built`)."""

from __future__ import annotations

import json
import os
import re

from firemine import config as firemine_config
from overgear import adopt as adopt_phase, batch, bumpfile, code, exact, paths, seriesresult, stats, trees
from overgear.campaign import Campaign, CampaignError

# What a bump may not trade away without the user's words (`adoptable`): a series cell that says `no difference measured` and is a loss of more than this share (1 %: the verdict's
# own floor for a gain is 3 %, so a loss between the two is a result that the verdict cannot see), and a patch that was dropped or shortened on a driver's note alone.
LOSS_REL = 0.01
# What `numerics.variant_tool` says when a variant changes a header that the reference tool is compiled against (`include/llama.h`, `ggml/include/*.h`) and the tool does not compile
# from the variant's tree: the one reason that an identical x3 probe stands in for the numerics of llama.cpp. A test keeps the two texts together.
HEADERS_CHANGED = "its numerics needs a ref_tool built from its tree"
# One line of a series' summary that says a verdict: `  <workload>: <word> (...)`.
_VERDICT_LINE = re.compile(r"  (\S+): (.+)")


# ------------------------------------------------------------------ the final job

def _series_lines(entry: dict) -> list[str]:
    """The verdict lines of the series of a speed entry of the final batch (`seriesresult.summary` of its RESULT.json), or one line that says why there are none."""
    if entry["state"] == "skipped":
        return [f"no series: {entry['why']}"]
    if entry["state"] != "done":
        return [f"no series yet: the entry is {entry['state']}"]
    path = os.path.join(paths.campaign_root(), entry["campaign"], "series", entry["sid"], "RESULT.json")
    try:
        with open(path, encoding="utf-8") as handle:
            result = json.load(handle)
        return seriesresult.summary(result)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return [f"the series is run and {path} cannot be read as its result ({error.__class__.__name__}: {getattr(error, 'strerror', None) or error})"]


# ------------------------------------------------------------------ adoption

def _unjudged_reads(model: str, lines: list[str]) -> list[str]:
    """One sentence for each read cell (`<workload>.read`, `stats.READ_SUFFIX`: the prompt reading of a workload) of the verdict lines of `model` that the series did not evaluate. Such a cell
    refuses nothing (`_series_reasons`): the cold read of `w4` is one request an arm, and a pause of the graphics driver that is a thousandth of its two minutes can leave none to judge. The
    sentence is said when the bump is adopted, and the record keeps the row of the cell."""
    found = []
    for line in lines:
        match = _VERDICT_LINE.fullmatch(line)
        if match and match.group(1).endswith(stats.READ_SUFFIX) and match.group(2).startswith("not evaluated"):
            found.append(f"model {model}: the series did not evaluate {match.group(1)} ({match.group(2).removeprefix('not evaluated').strip(' ()') or 'no reason given'}): the adoption does not "
                         "wait for a prompt reading, and its row is in the record as the series said it")
    return found


def _series_reasons(model: str, lines: list[str]) -> list[str]:
    """Why the series of `model` (the verdict lines of `final["series"]`) does not allow the adoption: a workload that says `slower` or `not evaluated`, a word that is none of
    `faster` and `no difference measured`, a series that has no verdict line (it was skipped, or its result cannot be read). Empty when every workload is faster or no different. A read cell
    (`stats.READ_SUFFIX`) that was not evaluated is no reason (`_unjudged_reads` says it): the user asked for the decode on `u2` and `u5`, a reading that could not be judged says nothing
    against the new commit, and one that says `slower` is a `slower` like any other."""
    slower, unjudged, unknown, seen = [], [], [], 0
    for line in lines:
        found = _VERDICT_LINE.fullmatch(line)
        if not found:
            continue
        seen += 1
        workload, rest = found.groups()
        word = rest.split(" (")[0].split(";")[0].strip()
        if word in (stats.FASTER, stats.NO_DIFFERENCE):
            continue
        if word == stats.SLOWER:
            slower.append(workload)
        elif word.startswith("not evaluated"):
            if not workload.endswith(stats.READ_SUFFIX):
                unjudged.append(f"{workload} ({rest[len(word):].strip(' ()') or 'no reason given'})")
        else:
            unknown.append(f"{workload}: {word}")
    reasons = []
    if not seen:
        reasons.append(f"model {model} has no series verdict ({lines[0] if lines else 'its series is empty'})")
    if slower:
        reasons.append(f"model {model}: the series says slower on {', '.join(slower)}")
    if unjudged:
        reasons.append(f"model {model}: the series did not evaluate {', '.join(unjudged)}")
    if unknown:
        reasons.append(f"model {model}: the series has a verdict that adopt does not know ({'; '.join(unknown)})")
    return reasons


def _loss_reasons(cells: list[dict]) -> list[tuple[str, str]]:
    """`(workload, why)` for each cell of a model's series (`bumpfinal._cells_record`) that says `no difference measured` and is nevertheless a loss by its point estimates: the new commit is
    more than `LOSS_REL` below the pinned engine (`rel`), or every new arm's median is below every old arm's (the best of the new below the worst of the old). The verdict's
    floor for calling a difference is 3 %, and a pin bump is held to "never trade speed for the new version": a loss that the verdict cannot see is not a result of no difference. A read
    cell (`stats.READ_SUFFIX`) is not held to it: it has one cold read an arm, and arms with the same prefill settings differ by 2 % in it (132.3 to 135.0 s on `w4`), so an equal build
    would be called a loss by chance one time in six; a reading that is a loss the verdict can see says `slower`."""
    found = []
    for compared in cells:
        for workload, cell in compared.items():
            if cell.get("word") != stats.NO_DIFFERENCE or workload.endswith(stats.READ_SUFFIX):
                continue
            medians = {side: [figure for figure in (cell.get(side) or {}).values() if isinstance(figure, (int, float))] for side in ("old", "new")}
            why = []
            if isinstance(cell.get("rel"), (int, float)) and cell["rel"] < -LOSS_REL:
                why.append(f"the new commit is {cell['rel'] * 100:+.1f} % against the pinned engine")
            if medians["old"] and medians["new"] and max(medians["new"]) < min(medians["old"]):
                why.append(f"every new arm is below every old arm (the best new median {max(medians['new']):.1f} tok/s, the worst old one {min(medians['old']):.1f})")
            if why:
                found.append((workload, "; ".join(why)))
    return found


def _carry_reasons(data: dict) -> list[str]:
    """Why the final of a carry gives no reason to have the patch in the launcher: empty when the decision rule (`stats.decision_problem`) keeps the change for one model at least. That no model is slower, and none at a
    loss, is asked of every bump (`_judge`)."""
    found = []
    for model, compared in data["final"]["cells"].items():
        problems = [stats.decision_problem({workload: str(cell.get("word")).split(" (")[0] for workload, cell in each.items()}) for each in compared]
        if None in problems:
            return []
        found.append(f"{model}: {'; '.join(problems) or 'its series has no figures'}")
    return ["no model is faster with it: " + ("; ".join(found) or "none was measured")]


def _reverse_proof(data: dict, entry: dict) -> bool | None:
    """Whether firemine's original patch of `entry` applies in reverse to the tree of a final job (`git apply -R --check` in the tree, the one proof that git itself gives that a
    change is in a tree): true, so every hunk of the patch is in the new tree, whether it is upstream's or the port's; false, so something the patch changes is not; `None` when no final
    job has a tree to try it on, or the original is not a file any more."""
    original = os.path.join(trees._family(data["family"]).patch_dir, entry["name"])
    if not os.path.isfile(original):
        return None
    for code_id in data["final"]["jobs"].values():
        try:
            tree = code.load(code_id)["tree"]
            trees.check_tree(tree["dest"], tree["base_commit"])
        except (code.CodeError, trees.TreeError, OSError, KeyError, TypeError):
            continue
        return trees._run(tree["dest"], "apply", "-R", "--check", "--whitespace=nowarn", original).returncode == 0
    return None


def _drop_reasons(data: dict, words: str) -> tuple[list[str], dict[str, str]]:
    """`(reasons, accepted)` for the patches that the bump dropped or shortened on a driver's note alone (`unproven`: `bumpreplay.take_port`): the one proof there is that the new tree has
    what the patch changed is that the original applies in reverse to the final job's tree (`_reverse_proof`), which accepts the patch; without it, the user's `words`; else a reason."""
    reasons, accepted = [], {}
    for entry in data["patches"]:
        if not entry.get("unproven") or entry["status"] not in ("upstream", "ported"):
            continue
        what = "dropped" if entry["status"] == "upstream" else "shortened to the hunks that applied"
        proof = _reverse_proof(data, entry)
        if proof:
            accepted[f"patch {entry['name']}"] = f"{what} on the port job's note, and the original applies in reverse to the final tree, so the new tree has what it changed"
        elif words:
            accepted[f"patch {entry['name']}"] = (f"{what} on the port job's note; {'the original does not apply in reverse to the final tree' if proof is False else 'no final tree was there to try the original on'}; "
                                                  f"accepted on the user's words: \"{words}\"")
        else:
            reasons.append(f"patch {entry['name']} was {what} on the driver's note alone ({entry.get('why') or 'no reason recorded'}) and "
                           + ("the original does not apply in reverse to the final tree, so something it changes is not in the new tree" if proof is False
                              else "there is no final tree to try the original on")
                           + ": nothing but the note says that the new commit has it; give the user's words with --drops-ok \"<words>\", or port the patch again")
    return reasons, accepted


def _read_arm(directory: str) -> dict:
    """The `arm.json` of an arm directory of a campaign's series, checked for what a probe's arm must have."""
    path = os.path.join(directory, "arm.json")
    try:
        with open(path, encoding="utf-8") as handle:
            arm = json.load(handle)
    except FileNotFoundError:
        raise bumpfile.BumpError(f"{path} does not exist: the probe was not run, or did not end") from None
    except (OSError, ValueError) as error:
        raise bumpfile.BumpError(f"cannot read {path}: {getattr(error, 'strerror', None) or error}") from None
    if not isinstance(arm, dict) or arm.get("failed") or not arm.get("probe"):
        raise bumpfile.BumpError(f"{path} is not the record of an arm that saved its probe answers ({(arm.get('failed') if isinstance(arm, dict) else None) or 'no probe'})")
    return arm


def _probe_verdicts(data: dict, probes: list) -> tuple[dict[str, str | None], list[str]]:
    """What each probe (`(slug, "<sid>/<arm>", "<sid>/<arm>")`) says, `({model: None when its answers are identical, else why not}, general reasons)`. A probe is the pinned
    build's six answers (`variant` null) against the final job's variant, run by `scripts/overgear probe` at the start that the final batch measured the model at (its `spec`: the engine, the
    options and the `config_patch`), because another start runs other paths of the engine; `exact.compare` judges it. The two arms must be the same but for their variant, whatever their files
    gave the engine. `arm.json` holds the options that the engine was started with, those of the matrix's row beside the start's, and the variables and the words of the whole launch: what both arms
    have and the start does not name cannot be told from what the launcher chose, and is no difference from it. A probe whose arms are not what that says, or of a model that the bump did not
    measure, is a general reason."""
    final = data["final"]
    try:
        entries = batch.Batch.open(final["batch"]).read()["speed"]
    except (batch.BatchError, OSError) as error:
        return {}, [f"the final batch {final['batch']} cannot be read: {error}"]
    measured = {entry["spec"]["model_id"]: entry for entry in entries}
    verdicts: dict[str, str | None] = {}
    general = []

    def settings(arm: dict) -> dict:
        """What an arm starts, by name: of its record, or of the `spec` of a speed entry. An option that is null is one that is not given (the launcher drops it, and the matrix's row may have a value for
        it), and an empty patch is none."""
        return {"model_id": arm.get("model_id"), "engine": arm.get("engine"), "config_patch": arm.get("config_patch") or None,
                **{f"options.{key}": value for key, value in (arm.get("options") or {}).items() if value is not None}}

    def launched(arm: dict, directory: str) -> dict:
        """The settings of an arm that ran in `directory`, and its launch: an arm file can add variables (`env`) and arguments (`extra_argv`), which its record has among those of the launch alone. The words are those
        after the program, without the port and the arm's directory, and of llama.cpp only, as the variables that its engine had from the shell of whoever ran the probe (`engine_env`): its numerics is the one that a
        probe stands in for, and a Strata engine's words and variables name the server of its build."""
        llama = trees.is_llama(data["family"])
        words = adopt_phase._words(arm.get("argv") or [], {directory: adopt_phase.ARM_DIR})[1:] if llama else []
        variables = [("env_set", arm.get("env_set")), *([("engine_env", arm.get("engine_env"))] if llama else [])]
        return {**settings(arm), **{f"{field}.{name}": value for field, found in variables for name, value in (found or {}).items()}, "argv": words}

    for slug, old, new in probes:
        where = f"the probe {slug} {old} {new}"
        try:
            found = Campaign.open(paths.campaign_root(), slug)
            old_dir, new_dir = exact._arm_dir(found, old), exact._arm_dir(found, new)
            old_arm, new_arm = _read_arm(old_dir), _read_arm(new_dir)
            answers = exact.load(old_dir), exact.load(new_dir)
        except (bumpfile.BumpError, CampaignError, exact.ExactError) as error:
            general.append(f"{where}: {error}")
            continue
        model = new_arm.get("model_id")
        if model not in measured:
            general.append(f"{where} is of model {model}, which the final batch of bump {data['id']} did not measure")
            continue
        code_id, start, first, second = measured[model]["code"], settings(measured[model]["spec"]), launched(old_arm, old_dir), launched(new_arm, new_dir)
        apart = [key for key in {**first, **second} if first.get(key) != second.get(key)]
        other = [f"{key}: the start has {json.dumps(value)}, the arms {json.dumps(second.get(key))}" for key, value in start.items() if second.get(key) != value]
        if old_arm.get("variant") is not None or new_arm.get("variant") != code_id:
            general.append(f"{where}: the first arm must run the pinned build (variant null) and the second the final job's variant {code_id} "
                           f"(they run {old_arm.get('variant')} and {new_arm.get('variant')})")
        elif apart:
            general.append(f"{where}: the two arms must differ in their variant alone, and they differ in {', '.join(apart)}")
        elif other:
            general.append(f"{where}: the two arms do not run the start that the final batch measured ({'; '.join(other)}): both arm files have to carry its options and its config_patch, as "
                           "the arms of the model's series do (SERIES.json)")
        else:
            compared = exact.compare(*answers)
            if compared["verdict"] == "identical":
                verdicts[model] = None
            else:
                verdicts[model] = (compared.get("why") or f"the answers differ from the pinned build's (`scripts/overgear exact {slug} {old} {new}` shows where)")
    return verdicts, general


def _judge(data: dict, probes: list | None, words: str | None, drops_words: str | None = None,
           loss_words: str | None = None) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """`(reasons, basis, accepted)`: why the bump is not adoptable (empty when it is), for each model why its numerics is accepted (`passed`, or the probe or the words that stand in for it),
    and what else was accepted that a rule refuses without them: a patch dropped or shortened on a note alone (`_drop_reasons`, `drops_words`) and a series cell that says no
    difference and is a loss (`_loss_reasons`, `loss_words`), each under a key `patch <name>` or `model <id> <workload>` with why."""
    reasons: list[str] = []
    basis: dict[str, str] = {}
    accepted: dict[str, str] = {}
    if data["state"] not in ("replayed", "adopting"):
        return [f"bump {data['id']} is {data['state']}: only a bump that is replayed (or begun to be adopted) is adopted"], basis, accepted
    final = data["final"]
    if final is None:
        return [f"bump {data['id']} has no final batch: `scripts/overgear bump run {data['id']}` makes and runs it"], basis, accepted
    try:
        state = batch.Batch.open(final["batch"]).read()["state"]
    except (batch.BatchError, OSError) as error:
        state = f"unreadable ({error})"
    if state != "done":
        reasons.append(f"the final batch {final['batch']} is {state}, not done: `scripts/overgear bump run {data['id']}` goes on")
    for build, code_id in final["jobs"].items():
        if bumpfile._job_state(code_id) != "passed":
            reasons.append(f"the final job {code_id} ({build}) is {bumpfile._job_state(code_id)}, not passed")
        elif asked := bumpfile._driver_attempts(code_id):
            reasons.append(f"the final job {code_id} ({build}) passed after a driver changed its tree (attempt {', '.join(map(str, asked))}): what the series and the "
                           "numerics measured is not the change of the patch files, which is what adopt installs")
    if not final["series"] and not bumpfile._measured_none(final):
        reasons.append(f"the final batch has no recorded result: `scripts/overgear bump run {data['id']}` records it when the batch is done")
    if bumpfile._measured_none(final) and (shared := bumpfile.split_models(firemine_config.load(), data["family"], data["pin_from"])[0]):
        reasons.append(bumpfile._unmeasured(data["family"], shared))
    verdicts, general = _probe_verdicts(data, probes or []) if probes else ({}, [])
    reasons += general
    words = (words or "").strip()
    dropped, kept = _drop_reasons(data, (drops_words or "").strip())
    reasons += dropped
    accepted.update(kept)
    for model, lines in final["series"].items():
        reasons += _series_reasons(model, lines)
        cells = final["cells"].get(model)
        if not cells and any(_VERDICT_LINE.fullmatch(line) for line in lines):
            reasons.append(f"model {model}: the point estimates of its series are not in the record (`scripts/overgear bump run {data['id']}` records them again), and a verdict of no difference "
                           "is held to them")
        for workload, why in _loss_reasons(cells or []):
            if (loss_words or "").strip():
                accepted[f"model {model} {workload}"] = f"no difference measured, and {why}; accepted on the user's words: \"{loss_words.strip()}\""
            else:
                reasons.append(f"model {model}: the series says no difference measured on {workload}, and {why}: the verdict cannot see a loss that small, and "
                               + ("no change is carried at a loss" if data["carry"] else "a pin is not adopted at a loss; give the user's words with --loss-ok \"<words>\""))
        measured = final["numerics"].get(model)
        if not measured:
            reasons.append(f"model {model}: no numerics is recorded")
        elif measured["state"] == "passed":
            basis[model] = "passed"
        elif measured["state"] == "failed":
            reasons.append(f"model {model}: the numerics failed ({measured['why']})")
        elif data["carry"]:
            reasons.append(f"model {model}: the numerics was skipped ({measured['why']}), and a change is carried only with one that passed")
        elif words:
            basis[model] = f"skipped ({measured['why']}); accepted on the user's words: \"{words}\""
        elif trees.is_llama(data["family"]) and HEADERS_CHANGED in (measured["why"] or "") and model in verdicts and verdicts[model] is None:
            basis[model] = f"skipped ({measured['why']}); accepted because the x3 probe of the pinned build and the final job's variant is identical"
        elif trees.is_llama(data["family"]) and HEADERS_CHANGED in (measured["why"] or "") and model in verdicts:
            reasons.append(f"model {model}: the numerics was skipped because the headers changed, and its x3 probe is not identical ({verdicts[model]})")
        elif trees.is_llama(data["family"]) and HEADERS_CHANGED in (measured["why"] or ""):
            reasons.append(f"model {model}: the numerics was skipped because the headers changed ({measured['why']}): run `scripts/overgear probe` for the pinned build and for the final job's "
                           "variant, and give them to `adopt` with --probe <slug> <sid>/<arm> <sid>/<arm>; or give the user's words with --numerics-skipped-ok")
        else:
            reasons.append(f"model {model}: the numerics was skipped ({measured['why']}): only the user's words, --numerics-skipped-ok \"<words>\", accept that")
    if data["carry"] and final["series"]:
        reasons += _carry_reasons(data)
    return reasons, basis, accepted


def adoptable(data: dict, probes: list | None = None, numerics_skipped_ok: str | None = None, drops_ok: str | None = None, loss_ok: str | None = None) -> list[str]:
    """Why bump `data` (its record) cannot be adopted, one sentence for each reason; empty when it can: the final batch is `done` and its record is in the bump, every final job
    `passed` (the checks of the table and the adapter check are in them) and passed with no driver's attempt, because a driver's edit would make what was measured something
    other than the change of the patch files, every model's series says `faster` or `no difference measured` on every workload (none `slower`, none
    `not evaluated`; a read cell that was not evaluated is said and refuses nothing), and every model's numerics `passed`. A numerics that was `skipped` is accepted on the user's words (`numerics_skipped_ok`, any family and reason) or, for llama.cpp
    when the reason is that the variant changes a header and no reference tool compiles against it (`HEADERS_CHANGED`), on a probe in `probes`, `(slug, "<sid>/<arm>", "<sid>/<arm>")`
    of two arms that ran the x3 probe (`scripts/overgear probe`): the pinned build and the final job's variant, both at the start that the final batch measured (its engine, its options and its
    `config_patch`), whose answers `exact.compare` finds identical. Two things more are held to the user's words: a patch that was dropped, or cut down to the hunks that applied, on a port job's note alone
    (`unproven`) is adopted only when the original applies in reverse to the final job's tree or with `drops_ok`, and a series cell that says `no difference measured` while the new commit
    is more than 1 % below the pinned engine, or every new arm is below every old arm, only with `loss_ok` (a read cell is not held to it). A bump that measured no model, because none ran on
    the engine, is not adoptable once one does that the old version reads too (`bumpfile.split_models`). A carry is adoptable when, besides all that and without anybody's words, a model is faster with it (`_carry_reasons`)."""
    return _judge(data, probes, numerics_skipped_ok, drops_ok, loss_ok)[0]

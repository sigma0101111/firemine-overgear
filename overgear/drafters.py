"""The `drafters` phase (phase 4 of a campaign) and the draft vocabulary job.

A model can draft tokens for itself in two ways here, and the phase says what the campaign's model has of each, so that the driver knows which arms the speed phases may try.

- **The MTP head.** A GGUF that stores one (`<arch>.nextn_predict_layers` above 0) drafts with it by default, and llama.cpp then multiplies each draft step by a list of token ids
  instead of the whole LM head (`firemine/mtp_vocab/<tokenizer>-<pre-tokenizer>-<tokens>.txt`, one list for each tokenizer, which `firemine.matrix.mtp_draft_vocab` looks for). A model
  whose tokenizer has no list drafts without one, slower; `drafters-vocab <slug>` makes it (below). The list is a patch of firemine's llama.cpp (`scripts/llama-patches`): a build without
  the patches (`llama.<engine>.patched` false in the launcher's configuration: the llama-next and the llama-fm engines) never reads it, and a build with them reads it for the architectures whose graph a
  patch taught to (`draft-vocabulary.txt` of the build, `firemine/llama_arch.py`). A model that no build reads a list for (`_mtp_builds`, by the engines of `intake.json` that suit it or run it)
  has the head and drafts with it, but the phase offers no list for it and `drafters-vocab` refuses it: what it lacks is a patch, as `scripts/llama-patches/0007` is for qwen35.
- **A drafter file.** A separate GGUF (`general.architecture` `dflash`: DFlash2 with a selector, DSpark with a Markov head) made for one target family: `firemine.dflash2` reads its header and says whether it fits the model
  (the hidden size, the tokenizer, the layers it reads). The phase looks for the ones the launcher would use (`dflash2.find`: beside the model, else in `models_dir` and the folders directly
  inside it), and, on Hugging Face, for the ones published (`DRAFTER_QUERIES`, run with `hf.search` without its GGUF filter, which would hide a checkpoint: the name of the model without its quantization and the words `GGUF`, `heretic`,
  `abliterated`, `uncensored`, `i1` and `imatrix`, then `dflash`, `eagle`, `draft`, `mtp`), listing each repository's GGUF files and `config.json`, and, for a GGUF already in the place `fetch` puts it
  (`<models_dir>/<repo name>/`), whether its header says a drafter that fits. A drafter that is not on disk is listed with the commands that get it: a `find` under the name
  `<slug>-drafters`, then `fetch` (they work in a find's dossier, as every download does).

`drafters <slug>` starts the phase, writes `drafters/DRAFTERS.json` and `DRAFTERS.md`, journals, and leaves the decision to the driver (`decide`), as every built phase does. Its arms are
the options the speed phases may try: `{"drafter": "mtp"}` when the model has the head, `{"drafter": "dflash2"}` or `{"drafter": "dspark"}`, by its kind, when it has a head and a drafter that fits is on disk (for a model with no head that
drafter is already the launcher's default, `firemine.matrix._llama_drafting`, so the baseline drafts with it and it is no arm). It uses no GPU, and the network only for Hugging Face's API (`overgear.hf`: no token,
`User-Agent: overgear`).

`drafters-vocab <slug>` submits the job `drafters-vocab-run <slug>`, which makes the list the model lacks with `scripts/make-mtp-vocab.py`: under the GPU lock, the launcher serves the
model (`launcher.load_model`), `answers` asks it the prompts of `scripts/mtp_vocab_prompts.py`, `text` collects this machine's text, `list` tokenizes both and ranks the ids, all
into `<campaign>/drafters/vocab/`; the list is then copied to `firemine/mtp_vocab/<name>.txt` and a line is added to that directory's README table. Both files are repository
files that the campaign made: `stato.json` lists them in `repo_files` (`Campaign.add_repo_file`), and `adopt` commits them with its record. It is refused for a model with no MTP head,
for one that no build reads a list for, and for one whose list exists. The job holds the GPU lock but no reservation (the launcher would refuse the request that loads the model), and somebody may reserve
without the lock: so it asks the launcher whether a reservation stands before the load and while `answers` runs, and ends at once, writing nothing to the repository, when one does.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime

from firemine import config as firemine_config, dflash2, matrix, modelname, registry as firemine_registry
from firemine.engines import llama
from overgear import cli, find, fsio, handoff, hf, jobs, launcher, paths, phases, quantword, series, trees
from overgear.campaign import Campaign
from overgear.common import markdown_table, plural as _plural, say as _say

# What a search for a published drafter is: the model's base name (`base_name`) in each of these.
DRAFTER_QUERIES = ("{base} dflash", "{base} eagle", "{base} draft", "{base} mtp")
# How many repositories of each search are read (each costs two requests); the search lists the most downloaded first.
SEARCH_LIMIT = 10
DRAFTERS_DIR, VOCAB_DIR = "drafters", "vocab"
REPORT_FILE, REPORT_MD_FILE = "DRAFTERS.json", "DRAFTERS.md"
# The tool that makes a list (its subcommands `answers`, `text`, `list`), and the tokenizer binary its `list` step runs (llama.cpp's, built by scripts/build-llama.sh).
MAKE_VOCAB = os.path.join(trees.REPO_ROOT, "scripts", "make-mtp-vocab.py")
TOKENIZE = os.path.join(trees.REPO_ROOT, "build-llama", "vulkan", "bin", "llama-tokenize")
VOCAB_README = "README.md"
# How long the job waits, before it loads the model, for a reservation that stands to end (a holder that was killed lets its lock go at once, and the launcher drops
# its reservation at its next look), and how often it looks at the launcher while `answers` runs.
RESERVATION_GRACE_S = 15.0
RESERVATION_POLL_S = 0.5
# How often the job looks at the step it runs: for a reservation, and for the line it shows as its status.
STEP_POLL_S = 2.0

_NOISE = re.compile(r"(?<![A-Za-z0-9])(?:GGUF|heretic|abliterated|uncensored|i1|imatrix)(?![A-Za-z0-9])", re.IGNORECASE)  # the words that say how a file was made and not which model it is
_TABLE_ROW = re.compile(r"^\|")


class DraftersError(ValueError):
    pass


class GpuReservedError(DraftersError):
    """A reservation of the GPU stands at the launcher while the job holds the GPU lock: the job ends (`run_vocab`)."""


ERRORS = phases.ERRORS + (DraftersError, find.FindError, hf.HfError)


# ------------------------------------------------------------------ the campaign's files

def drafters_dir(campaign: Campaign) -> str:
    return os.path.join(campaign.dir, DRAFTERS_DIR)


def report_files(campaign: Campaign) -> tuple:
    """(DRAFTERS.json, DRAFTERS.md) of the campaign."""
    return os.path.join(drafters_dir(campaign), REPORT_FILE), os.path.join(drafters_dir(campaign), REPORT_MD_FILE)


def _read_intake(campaign: Campaign) -> tuple:
    """(the content of the campaign's `intake.json`, its path), for a campaign whose intake is done: DraftersError for one that is not, or a file that is not JSON."""
    status = campaign.state["phases"]["intake"]["status"]
    if status == "skipped":
        raise DraftersError("intake is skipped: the model is read from intake.json, which only a finished intake has")
    if status != "done":
        raise DraftersError("intake is %s: the model is read from intake.json, which a finished intake wrote; next: %s" % (status, campaign.next_step()))
    path = os.path.join(campaign.dir, "intake.json")
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle), path
    except OSError as error:
        raise DraftersError("%s cannot be read as an intake: %s" % (path, error.strerror or error)) from None
    except ValueError as error:
        raise DraftersError("%s cannot be read as an intake: %s" % (path, repr(error))) from None


def _intake_model(campaign: Campaign) -> dict:
    """The `model` of the campaign's `intake.json` (`id`, `name`, `path`; `arch` when it has one), for a campaign whose intake is done: DraftersError for one that is not."""
    doc, path = _read_intake(campaign)
    try:
        model = doc["model"]
        found = {"id": model["id"], "name": model.get("name"), "path": model["path"], "arch": model.get("arch")}
    except (KeyError, TypeError, AttributeError) as error:
        raise DraftersError("%s cannot be read as an intake: %s" % (path, repr(error))) from None
    if not all(isinstance(found[key], str) and found[key] for key in ("id", "path")):
        raise DraftersError("%s cannot be read as an intake: the model has no id and path" % path)
    return found


def _mtp_builds(campaign: Campaign, config: dict, arch: str | None) -> dict:
    """`{"reads": [...], "no_port": [...], "unpatched": [...]}`: the llama.cpp engines that the model, of GGUF architecture `arch`, suits or runs on, in the order of the rows of `intake.json`, by what their build does with a
    draft vocabulary (`firemine/mtp_vocab/`): `reads` drafts among it, `no_port` carries firemine's patches and none of them taught the graph of `arch` to (the build's `draft-vocabulary.txt`,
    `firemine.engines.llama.draft_architectures`; a build that does not say is taken to read it), `unpatched` carries no patches (`llama.<engine>.patched` of the launcher's configuration `config`). A row counts
    when the matrix found the model `supported` by it or `runnable` on it: an engine whose architecture gate refuses the file is none of them. An engine of the rows that the configuration has no `llama`
    entry for (a Strata engine) is not llama.cpp's."""
    doc, path = _read_intake(campaign)
    rows, builds = doc.get("engines"), (config.get("llama") or {})
    if not isinstance(rows, dict) or not all(isinstance(each, dict) and isinstance(each.get("supported"), bool) and isinstance(each.get("runnable"), bool) for each in rows.values()):
        raise DraftersError("%s cannot be read as an intake: its engines are not rows with `supported` and `runnable` (booleans)" % path)
    found = {"reads": [], "no_port": [], "unpatched": []}
    for name, each in rows.items():
        if name in builds and (each["supported"] or each["runnable"]):
            patched = builds[name].get("patched", True)
            if not isinstance(patched, bool):
                raise DraftersError("llama.%s.patched of the launcher's configuration is not true or false" % name)
            listed = llama.draft_architectures(builds[name].get("server_bin") or "", patched)
            found["unpatched" if not patched else "reads" if listed is None or arch in listed else "no_port"].append(name)
    return found


def _descriptor(model: dict, config: dict) -> dict:
    """The classifier's descriptor of the campaign's model, from the registry that `intake` registered it in (found by the file, as `baseline` does): the facts `mtp_draft_vocab`
    and `dflash2.fits` judge by."""
    entry = phases._registered(firemine_registry.Registry(config["data_dir"]), model["path"])
    if entry is None:
        raise DraftersError("%s is not registered: run `scripts/overgear intake <slug>` (or `firemine add`)" % model["path"])
    return entry["descriptor"]


# ------------------------------------------------------------------ the names

def base_name(name: str) -> str:
    """The model's name for a search: the shard suffix, the file's extension, the quantization (`find`'s words: `UD-Q8_K_XL`, `Q4_K_M`, `BF16`, ...) and the words `GGUF`, `heretic`,
    `abliterated`, `uncensored`, `i1` and `imatrix` (any case) taken out, the rest as words separated by one space. DraftersError when nothing is left."""
    found = modelname.joined(_NOISE.sub(" ", modelname.stem(name)))
    if not found:
        raise DraftersError("cannot make a search name from %r: nothing is left of it without its quantization and the words GGUF, heretic, abliterated, uncensored, i1 and imatrix" % name)
    return found


def model_name(name, path: str) -> str:
    """What the model is called, by the one rule of `firemine.modelname.model_name` that the classifier makes the descriptor's name with: `name`, the `general.name` of its header, when every word
    of it is a word of the file's own name, else the file's name without its extension, its shard suffix and its quantization word (a publisher's header can say anything: `Hf_Nano_Src` is the
    `general.name` of `NemoChonk-Nano-95B-A7B-Heretic-MXFP4_MOE-00001-of-00002.gguf`). The search name (`drafters`) and the record's heading and commit subject (`adopt`) are made from this; an
    `intake.json` written before the classifier took the rule still holds the header's name, and this makes the file's name of it."""
    return modelname.model_name(name, path)


def vocab_name(descriptor: dict) -> str | None:
    """The file name `firemine.matrix.mtp_draft_vocab` looks for in `firemine/mtp_vocab/` for the model's tokenizer, `<tokenizer.ggml.model>-<tokenizer.ggml.pre>-<number of tokens>.txt`;
    None when the header does not name all three."""
    vocab = descriptor.get("vocab") or {}
    if not (vocab.get("model") and vocab.get("pre") and vocab.get("size")):
        return None
    return "%s-%s-%d.txt" % (vocab["model"], vocab["pre"], vocab["size"])


def _repo_path(path: str) -> str:
    """`path` relative to the repository's root (`trees.REPO_ROOT`), as `repo_files` keeps it: DraftersError when it is outside the repository."""
    relative = os.path.relpath(os.path.abspath(path), trees.REPO_ROOT)
    if relative == ".." or relative.startswith(".." + os.sep):
        raise DraftersError("%s is outside the repository %s: a file there cannot be committed with the campaign's record" % (path, trees.REPO_ROOT))
    return relative


# ------------------------------------------------------------------ what the report holds

def _unread(builds: dict) -> bool:
    """Whether the model runs on llama.cpp and none of those builds reads a draft vocabulary for it (`_mtp_builds`): its MTP head drafts by the whole LM head, and a list would change nothing."""
    return bool(builds["no_port"] or builds["unpatched"]) and not builds["reads"]


def _why_unread(builds: dict, arch: str | None) -> str:
    """Why no build of an `_unread` model reads a list for it, a clause that names each engine."""
    said = []
    if builds["no_port"]:
        said.append("no patch of %s teaches the graph of %s to read it" % (" and ".join(builds["no_port"]), arch))
    if builds["unpatched"]:
        said.append("%s %s none of firemine's patches" % (" and ".join(builds["unpatched"]), "has" if len(builds["unpatched"]) == 1 else "have"))
    return ", and ".join(said)


def _mtp(descriptor: dict, slug: str, builds: dict) -> dict:
    """The MTP part of the report: `head` (the file stores one), `vocab_name` (the list file of the model's tokenizer, None when the header does not name it), `vocab` (`{"path", "ids", "bytes"}` of
    the list `mtp_draft_vocab` finds, None without a head or without a list), `builds` (`_mtp_builds`: the llama.cpp engines that suit the model, by what they do with a list), `unread` (None, or why no build
    reads a list for a file with a head: `_why_unread`) and `command` (the command that makes the list: only for a head with no list and a name for it, which a build reads)."""
    head = bool(descriptor.get("mtp"))
    name = vocab_name(descriptor)
    listed = matrix.mtp_draft_vocab(descriptor)
    unread = _why_unread(builds, descriptor.get("arch")) if head and _unread(builds) else None
    return {"head": head, "vocab_name": name, "vocab": listed, "builds": builds, "unread": unread,
            "command": "scripts/overgear drafters-vocab %s" % slug if head and listed is None and name and unread is None else None}


def _dflash2_on_disk(descriptor: dict, config: dict) -> dict:
    """The drafter file that fits the model, as the launcher finds it now: `{"drafter": {"path", "kind", "bytes", "hidden_size", "block_size", "target_layers"} | None, "problem": why not | None}`, from
    `dflash2.find`. It is the launcher's default drafter of a model with no MTP head, and one that a start option asks for when the model has one."""
    drafter, problem = dflash2.find(descriptor, config.get("models_dir"))
    if drafter is not None:
        drafter = {"path": drafter["path"], "kind": drafter["kind"], "bytes": drafter["bytes"], "hidden_size": drafter["hidden_size"], "block_size": drafter["block_size"], "target_layers": list(drafter["target_layers"])}
    return {"drafter": drafter, "problem": problem}


def _gguf_entry(repo: str, item: dict, descriptor: dict, config: dict) -> dict:
    """One GGUF file of a published repository: `path`, `size`, `quant` (`quantword.quant_of`), `on_disk` (where `fetch` would put it, when a file is there; None otherwise), `dflash2` (its header
    says a drafter of a kind that the launcher starts, DFlash2 or DSpark; None when it is not on disk) and `fits` (it fits the model; None when it is not on disk or is not a drafter). FindError for a repository name that is not
    one directory."""
    local = find._local(config, repo, item["path"])
    entry = {"path": item["path"], "size": item["size"], "quant": quantword.quant_of(item["path"]), "on_disk": None, "dflash2": None, "fits": None}
    if os.path.isfile(local):
        facts = dflash2.read(local)
        entry.update(on_disk=local, dflash2=facts is not None, fits=None if facts is None else dflash2.fits(facts, descriptor))
    return entry


def _repo_entry(repo: str, sha: str, listing: list, descriptor: dict, config: dict, slug: str) -> dict | None:
    """The entry of a published repository: its GGUF files (`_gguf_entry`), whether it has a `config.json`, and what `fetch` can get: `fetch` (each complete quantization with a part
    not on disk: `quant`, `size`, `command`), `find` (the command that makes the find `<slug>-drafters` list the repository, when `fetch` has anything), `other` (GGUF files with no
    quantization word in their names, which `fetch` cannot name) and `incomplete` (quantizations with a part missing). None for a repository that has no GGUF file and no `config.json`."""
    grouped = find.group(listing)
    ggufs = [item for item in listing if item["path"].lower().endswith(".gguf") and "mmproj" not in os.path.basename(item["path"]).lower()]
    has_config = any(os.path.basename(item["path"]) == "config.json" for item in listing)
    if not ggufs and not has_config:
        return None
    entries = [_gguf_entry(repo, item, descriptor, config) for item in ggufs]
    on_disk = {entry["path"] for entry in entries if entry["on_disk"]}
    fetchable = [{"quant": quant, "size": found["size"], "command": "scripts/overgear fetch %s-drafters %s %s" % (slug, shlex.quote(repo), shlex.quote(quant))}
                 for quant, found in grouped["quants"].items() if not all(part in on_disk for part in found["parts"])]
    return {"repo": repo, "sha": sha, "queries": [], "config_json": has_config, "ggufs": entries, "fetch": fetchable,
            "find": "scripts/overgear find %s-drafters %s" % (slug, shlex.quote(repo)) if fetchable else None,
            "other": [path for path in grouped["other"] if path not in on_disk], "incomplete": grouped["incomplete"]}


def _published(queries: list, descriptor: dict, config: dict, slug: str, base_url: str, note) -> tuple:
    """(the published repositories, the repositories that could not be read) for the searches of `queries`: each repository once, with the queries that found it. A repository whose commit or
    file list cannot be read is an error entry (`repo`, `error`) and is not given up on silently: the report lists it."""
    seen, errors = {}, {}
    for query in queries:
        note("drafters: searching Hugging Face for %r" % query)
        for item in hf.search(query, limit=SEARCH_LIMIT, gguf=False, base_url=base_url):
            repo = item["id"]
            if repo in errors:
                continue
            if repo in seen:
                if seen[repo] is not None and query not in seen[repo]["queries"]:
                    seen[repo]["queries"].append(query)
                continue
            try:
                pinned = hf.revision(repo, base_url)
                entry = _repo_entry(repo, pinned["sha"], hf.files(repo, pinned["sha"], base_url), descriptor, config, slug)
            except (hf.HfError, find.FindError) as error:
                errors[repo] = {"repo": repo, "error": str(error)}
                continue
            seen[repo] = entry
            if entry is not None:
                entry["queries"].append(query)
    return [entry for entry in seen.values() if entry is not None], list(errors.values())


# ------------------------------------------------------------------ the phase

def drafters(slug: str, config: dict, base_url: str = hf.BASE_URL, note=print) -> dict:
    """Phase 4. Start the phase and write `drafters/DRAFTERS.json` and `DRAFTERS.md` for campaign `slug`; return the document of `DRAFTERS.json`:
    `{"model": {"id", "name", "path", "arch"}, "base", "queries", "mtp": {"head", "vocab_name", "vocab", "builds", "unread", "command"}, "dflash2": {"drafter", "problem"}, "published": [{"repo", "sha", "queries",
    "config_json", "ggufs": [{"path", "size", "quant", "on_disk", "dflash2", "fits"}], "fetch": [{"quant", "size", "command"}], "find", "other", "incomplete"}], "errors": [{"repo", "error"}],
    "arms": [{"drafter": "mtp"} and/or {"drafter": the kind of the file}]}`.

    Everything that can refuse does so before the phase starts and before anything is written, the network included (Hugging Face's search is asked first): a closed phase, an earlier phase
    that is open, an intake that is not closed or not one, a model that is not registered, a name that leaves no search words, an answer of Hugging Face that is not one (a repository that
    cannot be read is listed in `errors`, it does not stop the phase): the phase stays pending and the command can be run again. A model with no drafter at all is not an error: `arms`
    is empty, and the driver decides. A second run while the phase is running makes the files again. `config` is the launcher's configuration (`data_dir` is the registry's, `models_dir`
    is where the files of a find are and where a drafter is looked for), `note` where the progress of the search goes."""
    campaign = Campaign.open(paths.campaign_root(), slug)
    campaign.require_startable("drafters")
    model = _intake_model(campaign)
    descriptor = _descriptor(model, config)
    base = base_name(model_name(model["name"], model["path"]))
    queries = [query.format(base=base) for query in DRAFTER_QUERIES]
    published, errors = _published(queries, descriptor, config, slug, base_url, note)
    mtp = _mtp(descriptor, slug, _mtp_builds(campaign, config, descriptor.get("arch")))
    local = _dflash2_on_disk(descriptor, config)
    # a drafter that fits a model with no head is the launcher's default for it (`firemine.matrix._llama_drafting`), so the base arm has it: not an arm of its own
    arms = ([{"drafter": "mtp"}] if mtp["head"] else []) + ([{"drafter": local["drafter"]["kind"]}] if local["drafter"] and mtp["head"] else [])
    campaign.start_phase("drafters")
    doc = {"model": model, "base": base, "queries": queries, "mtp": mtp, "dflash2": local, "published": published, "errors": errors, "arms": arms}
    json_path, markdown_path = report_files(campaign)
    os.makedirs(drafters_dir(campaign), exist_ok=True)
    fsio.write_json(json_path, doc)
    fsio.write_text(markdown_path, markdown(slug, doc))
    campaign.journal("drafters", "\n".join(summary_lines(doc) + ["file: %s" % json_path]))
    return doc


def summary_lines(doc: dict) -> list:
    """The few lines of the report that the command prints and the journal keeps."""
    mtp, local = doc["mtp"], doc["dflash2"]
    lines = ["model %s: %s" % (doc["model"]["id"], doc["model"]["path"])]
    if not mtp["head"]:
        lines.append("MTP head: none (the file stores no draft layer)")
    elif mtp["unread"]:
        lines.append("MTP head: yes, but no engine that runs the model reads a draft vocabulary for it (%s): its drafts multiply by the whole LM head and no list is made for it" % mtp["unread"])
    elif mtp["vocab"]:
        lines.append("MTP head: yes, draft vocabulary %s (%d ids)" % (os.path.basename(mtp["vocab"]["path"]), mtp["vocab"]["ids"]))
    elif mtp["command"]:
        lines.append("MTP head: yes, no draft vocabulary for the tokenizer (%s): %s makes it" % (mtp["vocab_name"], mtp["command"]))
    else:
        lines.append("MTP head: yes, no draft vocabulary and the header does not name the tokenizer fully (tokenizer.ggml.model, .pre and the number of tokens): none can be made")
    lines.append("%s on disk: %s" % (_file_name(local), local["drafter"]["path"] if local["drafter"] else local["problem"]))
    fetchable = [entry for entry in doc["published"] if entry["fetch"]]
    lines.append("published: %s read, %s to fetch%s" % (_plural(len(doc["published"]), "repository"), _plural(len(fetchable), "repository"),
                                                       "; %s could not be read" % _plural(len(doc["errors"]), "repository") if doc["errors"] else ""))
    lines.append("arms: %s" % (", ".join(json.dumps(arm) for arm in doc["arms"]) if doc["arms"] else "none (the baseline's own choice stays)"))
    return lines


def _file_name(local: dict) -> str:
    """What the drafter on disk is called: by its kind, `drafter file` when there is none."""
    return "%s drafter" % dflash2.NAMES[local["drafter"]["kind"]] if local["drafter"] else "drafter file"


def _cell(text) -> str:
    return str(text).replace("|", "\\|")


def _gb(size) -> str:
    return "?" if size is None else "%.2f" % (size / 1e9)


def markdown(slug: str, doc: dict) -> str:
    """DRAFTERS.md: the MTP head and its list, the drafter file on disk, the published repositories with what fetches them, the arms and the verdict, in words."""
    mtp, local = doc["mtp"], doc["dflash2"]
    lines = ["# Drafters for %s" % slug, "",
             "Model `%s` (registered as `%s`). Searches for a published drafter use the name `%s`: %s." % (doc["model"]["path"], doc["model"]["id"], doc["base"],
                                                                                                   ", ".join("`%s`" % query for query in doc["queries"])), "",
             "## MTP head", ""]
    if not mtp["head"]:
        lines.append("The file stores no MTP head (`<arch>.nextn_predict_layers` is not above 0): it has no draft layer of its own.")
    elif mtp["unread"]:
        lines.append("The file stores an MTP head and drafts with it. The draft vocabulary (`firemine/mtp_vocab/`) is a patch of firemine's llama.cpp, written for each architecture, and no engine that runs this "
                     "model reads one for it: %s. The drafts multiply by the whole LM head, and `drafters-vocab` refuses the model until a patch does for `%s` what `scripts/llama-patches/0007` does for qwen35." % (
                         mtp["unread"], doc["model"]["arch"]))
    elif mtp["vocab"]:
        lines.append("The file stores an MTP head. Its draft steps choose among the %d ids of `%s` (%.1f MiB of LM-head rows copied into VRAM)." % (
            mtp["vocab"]["ids"], mtp["vocab"]["path"], mtp["vocab"]["bytes"] / 2**20))
    elif mtp["command"]:
        lines.append("The file stores an MTP head, and `firemine/mtp_vocab/%s` does not exist: the drafts multiply by the whole LM head. `%s` makes the list (a job: it loads the model, "
                     "asks it the prompts of `scripts/mtp_vocab_prompts.py`, and writes the list and its line in the README of the directory; the files are committed by `adopt`)." % (
                         mtp["vocab_name"], mtp["command"]))
    else:
        lines.append("The file stores an MTP head, but its header does not name the tokenizer fully (`tokenizer.ggml.model`, `tokenizer.ggml.pre` and the number of tokens), so no list can be "
                     "named for it and none can be made.")
    lines += ["", "## Drafter file on disk", ""]
    if local["drafter"]:
        found = local["drafter"]
        facts = "%s, %.2f GB, hidden size %s, block %s, target layers %s" % (dflash2.NAMES[found["kind"]], found["bytes"] / 1e9, found["hidden_size"], found["block_size"],
                                                                         ", ".join(str(layer) for layer in found["target_layers"]))
        if doc["mtp"]["head"]:
            lines.append("The MTP head is the launcher's default; it drafts with `%s` (%s) when a start asks for `drafter` `%s`." % (found["path"], facts, found["kind"]))
        else:  # the file stores no head: this drafter is the base's own
            lines.append("The launcher drafts with `%s` (%s) by default: the file stores no MTP head." % (found["path"], facts))
    else:
        lines.append("None: %s." % local["problem"])
    lines += ["", "## Published drafters", ""]
    if not doc["published"]:
        lines.append("No repository of the searches has a GGUF file or a `config.json`.")
    for entry in doc["published"]:
        lines += ["### %s" % entry["repo"], "", "Commit `%s`, found by %s." % (entry["sha"], ", ".join("`%s`" % query for query in entry["queries"])) +
                  (" It has a `config.json` (a checkpoint, which strata-q4 packs: `scripts/strata-q4-prep.sh`)." if entry["config_json"] else ""), ""]
        if entry["ggufs"]:
            lines += markdown_table(["file", "size (GB)", "quantization", "on disk", "drafter", "fits the model"],
                                             [(_cell(item["path"]), _gb(item["size"]), item["quant"] or "none in the name", _cell(item["on_disk"] or "no"),
                                               {None: "not read", True: "yes", False: "no"}[item["dflash2"]], {None: "not known", True: "yes", False: "no"}[item["fits"]])
                                              for item in entry["ggufs"]])
            lines.append("")
        if entry["fetch"]:
            lines += ["To get it, make the find list it, then fetch (a header says whether it is a drafter that fits only once it is on disk; `drafters` again then says it):", "", "```",
                      entry["find"]] + [item["command"] for item in entry["fetch"]] + ["```", ""]
        if entry["other"]:
            lines += ["Not fetchable by name (no quantization in the file name, `fetch` takes a quantization): %s." % ", ".join("`%s`" % path for path in entry["other"]), ""]
        if entry["incomplete"]:
            lines += ["Incomplete (a part is not published): %s." % ", ".join(entry["incomplete"]), ""]
    if doc["errors"]:
        lines += ["## Repositories that could not be read", ""] + ["- `%s`: %s" % (item["repo"], item["error"]) for item in doc["errors"]] + [""]
    lines += ["## Arms", ""]
    if doc["arms"]:
        lines.append("The options the speed phases may try, as start options: %s. The base arm takes the matrix's own choice (the MTP head when the file has one); whether a drafter is "
                     "faster here is for `screen` and `confirm` to measure." % ", ".join("`%s`" % json.dumps(arm) for arm in doc["arms"]))
    else:
        lines.append("None: the model has no MTP head and no drafter that fits is on disk. The baseline's own choice stays.")
    lines += ["", "## Verdict", "",
              "Which drafter the model uses is not decided here: the report says what exists. Whether the phase is done is the driver's decision (`scripts/overgear decide %s drafters \"<what you decided>\"`)." % slug]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ the draft vocabulary

def check_vocab(model: dict, descriptor: dict, builds: dict) -> str:
    """The name of the list to make for the model, after the checks that it can be made: DraftersError for a model with no MTP head, one that no llama.cpp build reads a list for (`builds`: `_mtp_builds`), a header that does not name the tokenizer, a list that exists (one file for each tokenizer: overgear makes no list over one), a repository
    directory or README that is not where the list goes, and a tool or tokenizer binary that is missing."""
    if not descriptor.get("mtp"):
        raise DraftersError("%s stores no MTP head (<arch>.nextn_predict_layers is not above 0): a draft vocabulary is the list of ids its MTP drafts choose among" % model["path"])
    if _unread(builds):
        raise DraftersError("no engine would read a list made for %s: %s" % (model["path"], _why_unread(builds, descriptor.get("arch"))))
    name = vocab_name(descriptor)
    if name is None:
        raise DraftersError("the header of %s does not name the tokenizer fully (tokenizer.ggml.model, tokenizer.ggml.pre and the number of tokens): no list can be named for it" % model["path"])
    destination = os.path.join(matrix.MTP_VOCAB_DIR, name)
    _repo_path(destination)
    if os.path.lexists(destination):
        raise DraftersError("the list of %s exists: %s; overgear makes no list over one (delete it by hand to make it again)" % (descriptor["vocab"]["pre"], destination))
    readme = os.path.join(matrix.MTP_VOCAB_DIR, VOCAB_README)
    _repo_path(readme)
    try:
        with open(readme, encoding="utf-8") as handle:
            _table_end(handle.read().split("\n"), readme)
    except OSError as error:
        raise DraftersError("cannot read %s: %s" % (readme, error.strerror or error)) from None
    if not os.path.isfile(MAKE_VOCAB):
        raise DraftersError("%s is missing: it makes the list" % MAKE_VOCAB)
    if not os.access(TOKENIZE, os.X_OK):
        raise DraftersError("%s is not built: the list is made with llama.cpp's tokenizer (scripts/build-llama.sh)" % TOKENIZE)
    return name


def _table_end(lines: list, readme: str) -> int:
    """The index of the line after the last row of the first table of the README (the lines that start with `|`): where a row for a new list goes."""
    start = next((index for index, line in enumerate(lines) if _TABLE_ROW.match(line)), None)
    if start is None:
        raise DraftersError("%s has no table of lists: a line for the new list cannot be added" % readme)
    end = start
    while end < len(lines) and _TABLE_ROW.match(lines[end]):
        end += 1
    return end


def _row(name: str, descriptor: dict, model: dict, ids: int) -> str:
    """The line of the README table for the new list, in the format of its other lines: the file, the models, how it was made."""
    models = "%s (`tokenizer.ggml.pre` `%s`)" % (descriptor["name"], descriptor["vocab"]["pre"])
    made = "%s, %d ids, made by `scripts/overgear drafters-vocab` from the answers of %s to the prompts of `scripts/mtp_vocab_prompts.py`, then this machine's Italian, English and code text" % (
        datetime.now().astimezone().date().isoformat(), ids, os.path.basename(model["path"]))
    return "| `%s` | %s | %s |" % (name, _cell(models), _cell(made))


def drafters_vocab(campaign: Campaign, config: dict) -> str:
    """The command `drafters-vocab`: check that the list can be made (`check_vocab`) and submit `drafters-vocab-run`; return the job's id."""
    model = _intake_model(campaign)
    descriptor = _descriptor(model, config)
    check_vocab(model, descriptor, _mtp_builds(campaign, config, descriptor.get("arch")))
    handoff.refuse_other_driver(campaign, config, os.environ, "drafters-vocab")
    return jobs.submit(campaign, ["drafters-vocab-run", campaign.state["slug"]])


def _refuse_a_reservation(url: str, api_key: str | None, where: str, grace_s: float = 0.0) -> None:
    """GpuReservedError when the launcher has a reservation of the GPU that does not end within `grace_s` (looked at every `RESERVATION_POLL_S`); `where` says at which point of the job it
    was found. A launcher that does not answer is not a reservation: the request that follows says that."""
    deadline = time.monotonic() + grace_s
    while True:
        held = launcher.gpu_reservation(url, api_key)
        if held is None:
            return
        if time.monotonic() >= deadline:
            raise GpuReservedError("the GPU is reserved by %s (%s) %s: the job holds the GPU lock but no reservation, so the launcher would make its requests wait behind that one"
                                   % (held.get("by"), held.get("reason"), where))
        time.sleep(RESERVATION_POLL_S)


def _last_line(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = [line.strip() for line in handle.read().splitlines() if line.strip()]
    except OSError:
        return ""
    return lines[-1] if lines else ""


def _step(step: str, argv: list, directory: str, env: dict, note, watch: tuple | None = None, python: str | None = None) -> None:
    """Run `scripts/make-mtp-vocab.py <step> <argv>` with its output in `<directory>/<step>.log` (by `python`, default this one), and wait for it. With `watch` (the launcher's address and key) the launcher is asked every
    `STEP_POLL_S` whether a reservation stands, and the step is killed and GpuReservedError raised when one does. DraftersError (with the last lines of the log) when the step fails."""
    log = os.path.join(directory, step + ".log")
    note("drafters-vocab: %s" % step)
    with open(log, "w", encoding="utf-8") as out:
        process = subprocess.Popen([python or sys.executable, MAKE_VOCAB, step, *argv], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        try:
            while True:
                try:
                    code = process.wait(timeout=STEP_POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    if watch:
                        _refuse_a_reservation(watch[0], watch[1], "while `%s` ran" % step)
                    jobs.set_status("drafters-vocab: %s %s" % (step, _last_line(log)))
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if code:
        with open(log, encoding="utf-8", errors="replace") as handle:
            tail = " | ".join(line.strip() for line in handle.read().splitlines()[-3:] if line.strip())
        raise DraftersError("make-mtp-vocab.py %s failed (exit code %d): %s; the whole output is %s" % (step, code, tail or "no output", log))
    note("drafters-vocab: %s done: %s" % (step, _last_line(log) or "no output"))


def _read_ids(path: str) -> list:
    """The token ids of a list file, one for each line; DraftersError when it is empty or a line is not a non-negative number, or an id is listed twice."""
    try:
        with open(path, encoding="utf-8") as handle:
            ids = [int(line) for line in handle.read().split()]
    except (OSError, ValueError) as error:
        raise DraftersError("%s is not a list of token ids (one number on each line): %s" % (path, getattr(error, "strerror", None) or error)) from None
    if not ids or min(ids) < 0 or len(set(ids)) != len(ids):
        raise DraftersError("%s is not a list of token ids: it is empty, or holds a negative or repeated id" % path)
    return ids


def _make_ids(config: dict, model: dict, directory: str, made: str, note, python: str | None = None, engine_tools: str | None = None) -> list:
    """Make the list of the model's draft vocabulary at `made` with the three steps of `scripts/make-mtp-vocab.py`, its answers and texts in `directory`, and return its ids. Everything
    under the GPU lock but no reservation (`series.gpu_lock`): the launcher serves the model (`launcher.load_model`), and a reservation that stands before the load, or lands while
    `answers` runs, is GpuReservedError. `python` runs the script (default: this one) and `engine_tools` is where the engine's own tokenizer is, for a GGUF that llama-tokenize cannot read.
    DraftersError for a step that fails and for a list that is not one."""
    url, api_key = launcher.launcher_url(config), config.get("api_key")
    os.makedirs(directory, exist_ok=True)
    env = dict(os.environ)
    if api_key:
        env["FIREMINE_API_KEY"] = api_key
    tools = ["--engine-tools", engine_tools] if engine_tools else []
    with series.gpu_lock(note), launcher.guest(url, api_key, (model["id"],), note):
        jobs.set_status("drafters-vocab: loading %s" % model["id"])
        _refuse_a_reservation(url, api_key, "before %s was loaded" % model["id"], RESERVATION_GRACE_S)
        launcher.load_model(url, api_key, model["id"], wait_s=launcher.load_wait_s(config))
        _step("answers", ["--model", model["id"], "--out", directory, "--url", url + "/v1"], directory, env, note, watch=(url, api_key), python=python)
        _step("text", ["--out", directory], directory, env, note, python=python)
        _step("list", ["--gguf", model["path"], "--dir", directory, "--out", made, "--tokenize", TOKENIZE, *tools], directory, env, note, python=python)
    return _read_ids(made)


def make_list(campaign: Campaign, config: dict, directory: str, note=print, python: str | None = None, engine_tools: str | None = None) -> str:
    """The draft vocabulary of the campaign's model for one arm, as a file in `directory` that the arm names in its engine's arguments (`improve`); return its path. Nothing is written to the
    repository: a list in `firemine/mtp_vocab/` is read by every start of the model, and whether this one is worth that is what the arm is for. A list that an earlier call made there is not made
    again. DraftersError for a model with no MTP head and a header that does not name the tokenizer; `_make_ids` says the rest."""
    model = _intake_model(campaign)
    descriptor = _descriptor(model, config)
    if not descriptor.get("mtp"):
        raise DraftersError("%s stores no MTP head: a draft vocabulary is the list of ids its MTP drafts choose among" % model["path"])
    name = vocab_name(descriptor)
    if name is None:
        raise DraftersError("the header of %s does not name the tokenizer fully (tokenizer.ggml.model, tokenizer.ggml.pre and the number of tokens): no list can be named for it" % model["path"])
    made = os.path.join(directory, name)
    if os.path.exists(made):
        try:
            _read_ids(made)
            return made
        except DraftersError:
            pass  # what a killed step left
    handoff.refuse_other_driver(campaign, config, os.environ, "drafters-vocab")
    ids = _make_ids(config, model, directory, made, note, python, engine_tools)
    campaign.journal("drafters-vocab", "%s: %d ids from the answers of %s, for an arm: %s" % (name, len(ids), model["id"], made))
    return made


def run_vocab(campaign: Campaign, config: dict, note=print) -> dict:
    """The job `drafters-vocab-run`: make the model's draft vocabulary, copy it to `firemine/mtp_vocab/`, add its line to the README there, list both files in `repo_files`, journal.
    Returns `{"name", "ids", "list", "readme"}` (the two paths). The steps are `_make_ids`': a reservation of the GPU ends the job
    (GpuReservedError) before anything is written to the repository. Nothing in the repository is
    touched until the three steps have made a valid list; a list that exists is never written over."""
    model = _intake_model(campaign)
    descriptor = _descriptor(model, config)
    name = check_vocab(model, descriptor, _mtp_builds(campaign, config, descriptor.get("arch")))
    handoff.refuse_other_driver(campaign, config, os.environ, "drafters-vocab")
    directory = os.path.join(drafters_dir(campaign), VOCAB_DIR)
    made = os.path.join(directory, name)
    try:
        ids = _make_ids(config, model, directory, made, note)
    except GpuReservedError as error:
        raise GpuReservedError("%s; nothing is written to the repository: run `scripts/overgear drafters-vocab %s` again once it is released" % (error, campaign.state["slug"])) from None
    destination, readme = os.path.join(matrix.MTP_VOCAB_DIR, name), os.path.join(matrix.MTP_VOCAB_DIR, VOCAB_README)
    with open(made, encoding="utf-8") as source:
        text = source.read()
    with open(readme, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    lines.insert(_table_end(lines, readme), _row(name, descriptor, model, len(ids)))
    try:
        with open(destination, "x", encoding="utf-8") as target:  # "x": a list that appeared meanwhile is not written over
            target.write(text)
    except FileExistsError:
        raise DraftersError("the list %s appeared while this one was made: it is not written over (the new one is %s)" % (destination, made)) from None
    found = matrix.mtp_draft_vocab(descriptor)
    if found is None or found["ids"] != len(ids):
        os.unlink(destination)  # the file this call made: the launcher would not read it, so the name is not the one `mtp_draft_vocab` looks for
        raise DraftersError("the launcher does not find %s as the list of the model's tokenizer (matrix.mtp_draft_vocab): it is removed again" % destination)
    campaign.add_repo_file(_repo_path(destination))
    fsio.write_text(readme, "\n".join(lines))
    campaign.add_repo_file(_repo_path(readme))
    campaign.journal("drafters-vocab", "%s: %d ids from the answers of %s\nfiles: %s, %s\nmade in %s" % (name, len(ids), model["id"], destination, readme, directory))
    return {"name": name, "ids": len(ids), "list": destination, "readme": readme}


# ------------------------------------------------------------------ commands

def _cmd_drafters(args) -> int:
    doc = drafters(args.slug, firemine_config.load(), base_url=args.base_url, note=_say)
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    for line in summary_lines(doc):
        print(line)
    for path in report_files(campaign):
        print("file: %s" % path)
    print("next: %s" % campaign.next_step())
    return 0


def _cmd_vocab(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    jobs.announce(campaign, drafters_vocab(campaign, firemine_config.load()))
    return 0


def _cmd_vocab_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill leaves the GPU lock
        made = run_vocab(campaign, firemine_config.load(), note=_say)
    print("drafters-vocab: %s, %d ids" % (made["name"], made["ids"]))
    print("file: %s" % made["list"])
    print("file: %s" % made["readme"])
    opened = campaign.state["phases"]["drafters"]["status"] in ("pending", "running")
    print("next: %s" % ("scripts/overgear drafters %s" % args.slug if opened else Campaign.open(paths.campaign_root(), args.slug).next_step()))
    return 0


def register(subparsers) -> None:
    drafters_ = cli.add_command(subparsers, "drafters", "phase 4: the model's MTP head and its draft vocabulary, the DFlash2 drafters on disk and published, and the drafter arms to try; "
                                                       "starts the phase and leaves its decision to the driver", cli.guarded(_cmd_drafters, ERRORS))
    drafters_.add_argument("slug")
    drafters_.add_argument("--base-url", type=hf.base_url, default=hf.BASE_URL, help=argparse.SUPPRESS)  # a server on loopback, for the tests

    vocab = cli.add_command(subparsers, "drafters-vocab", "phase 4: make the MTP draft vocabulary of the model's tokenizer, as a job (it asks the loaded model 100 prompts)",
                            cli.guarded(_cmd_vocab, ERRORS))
    vocab.add_argument("slug")

    run = cli.add_command(subparsers, "drafters-vocab-run", "phase 4: the job of `drafters-vocab`: load the model, run scripts/make-mtp-vocab.py under the GPU lock, copy the list into the repository",
                          cli.guarded(_cmd_vocab_run, ERRORS))
    run.add_argument("slug")

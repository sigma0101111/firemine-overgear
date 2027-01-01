"""`strangers`: the engines that this repository does not know and that other people run a model on.

On 2026-12-29 every cure of Muse Glimmer 1.5 had been tried, and an engine written for AMD cards (Radiance, with kernels for this very family) had been serving that model for days: nobody
had looked, because `scout` and `prscout` read the upstreams of the engines that are here. What gives such an engine away is on Hugging Face: a file for it has a library name that is no known
one, or an ending that no known format has. `strangers "<model>"` lists the repositories of the model (`hf.shelf`, their tags, library and file names: one request by its name, one by what it was made from), puts
those that no known format explains together by engine (`group`), reads a few cards of each (`CARDS_READ`) and says what they say: whether anybody measured it on this card or its family
(`prscout.evidence_lines`, the same rule as for a pull request), whether AMD cards are named at all, how many files and downloads there are, and where its source is. A card often has one table for many
engines: a line that names another engine too is no word about this one (`_own_lines`), because its figure may be the other's.

It fetches no weights and no code, starts nothing, and speaks to Hugging Face alone. The cards are written by strangers: their lines are quoted as data. The report ends with the gate of `prscout`:
an engine from outside is built and run only after a static security review of one commit and the user's yes.

`strangers/known.json` holds what is no stranger: `plain`, the libraries and endings of the known formats, and `judged`, the engines that somebody has looked at, with the reason and, when it may pass, the day to look `again`. A judged one is
named in the report with its reason and is not put before the user again. A night looks for the engines of the installed models when the last look is `DUE_DAYS` old (`refresh`), and its page has the best of those that
name an AMD card (`for_a_person`)."""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import time
import urllib.parse
from datetime import datetime

from overgear import cli, choose, fsio, hf, paths, prscout

KNOWN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strangers", "known.json")
REPORT_FILE, DATA_FILE = "STRANGERS.md", "STRANGERS.json"
WEIGHTS = (".gguf", ".safetensors", ".bin", ".onnx", ".pt", ".pth")
LISTED, LISTED_BASE = 100, 1000  # the repositories of a model that are looked at, most downloaded first: by its name, and by what their cards say that they were made from
LEAST_REPOS = 2  # an engine that one person alone made one file for is counted, not shown
CARDS_READ = 4
LINES_SHOWN = 3
NAMED = 5  # on the page of the morning
DUE_DAYS = 7
CARD_KEYS = {1: "measured on this card", 2: "measured on the same architecture family", 3: "names AMD cards", 4: "names no AMD card"}
_AMD = re.compile(r"(?<![A-Za-z0-9])(?:AMD(?![^\S\n]+(?:EPYC|Ryzen|Threadripper|CPU))|ROCm|HIP|RDNA[ _-]?\d(?:\.5)?|gfx\d{3,4}|Radeon|RX[ _-]?[5-9]\d{3}|R9700|Instinct|Strix)(?![A-Za-z0-9_])", re.IGNORECASE)
_SOURCE = re.compile(r"https://(?:www\.)?(?:github\.com|codeberg\.org|gitlab\.com)/[\w.-]+/[\w.-]+", re.ASCII)
_ENDING = re.compile(r"[a-z][a-z0-9_]{1,11}")
GATE_RULE = "An engine from outside is built and run only after a static security review of one commit and the user's yes. Nothing was fetched but names and cards."


class StrangersError(ValueError):
    """A question that cannot be asked, or a table that cannot be read."""


ERRORS = (StrangersError, hf.HfError, prscout.PrScoutError)


def _folded(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def known(path: str = KNOWN_PATH, clock=time.time) -> dict:
    """`{"libraries": set, "endings": set, "judged": {folded name: {"date", "why"}}}` of `known.json`, the names of the libraries and of the judged folded to letters and digits. A judgement that has the day `again` holds until
    that day: what was missing may have come."""
    today = datetime.fromtimestamp(clock()).date().isoformat()
    try:
        with open(path, encoding="utf-8") as stream:
            table = json.load(stream)
        return {"libraries": {_folded(name) for name in table["plain"]["libraries"]}, "endings": set(table["plain"]["endings"]),
                "judged": {_folded(name): {"date": entry["date"], "why": entry["why"]} for name, entry in table["judged"].items() if today < entry.get("again", "9999")}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise StrangersError("cannot read %s: %s" % (path, error)) from None


def put_off(path: str = KNOWN_PATH, clock=time.time) -> list[tuple[str, str]]:
    """`(name, day)` of the engines whose judgement holds until a day (`again`) that has not come."""
    today = datetime.fromtimestamp(clock()).date().isoformat()
    known(path, clock)  # a table that cannot be read is told as it tells it
    with open(path, encoding="utf-8") as stream:
        return [(name, entry["again"]) for name, entry in json.load(stream)["judged"].items() if today < entry.get("again", "")]


def _made_from(repos: list[dict]) -> str | None:
    """The repository that most of them were made from, by the tags that the site makes of their cards; None when no card says it."""
    named = collections.Counter(name for repo in repos for name in {tag.rsplit(":", 1)[-1] for tag in repo["tags"] if str(tag).startswith("base_model:")})
    return named.most_common(1)[0][0] if named else None


def _endings(repo: dict, table: dict) -> set:
    """The endings of the repository's files that no known format has."""
    found = {name.rpartition(".")[2].lower() for name in repo["files"] if "." in os.path.basename(name).lstrip(".")}
    return {ending for ending in found - table["endings"] if _ENDING.fullmatch(ending) and ending not in table["libraries"]}


def group(repos: list[dict], table: dict) -> dict[str, dict]:
    """The repositories (`hf.shelf`) that are for an engine nobody here knows, by engine: `{name: {"repos": [...], "endings": [...]}}`, the engine with most repositories first.

    An engine is a library name that is not a plain one. Its endings are those that no known format has and that more than half of the repositories with such a file share with it: a repository that names no library, or a
    plain one, and has a file with that ending is the engine's too. An ending that no library explains is an engine by itself, called by its ending, when `LEAST_REPOS` repositories have it and no weights in a known
    format (`WEIGHTS`): beside weights that a known engine reads, a strange file is a paper, a log or a tool."""
    engines, spelled, holders = collections.defaultdict(list), {}, collections.defaultdict(list)
    alone, left = collections.Counter(), []
    for repo in repos:
        library = repo["library"] or ""
        endings = _endings(repo, table)
        engine = _folded(library) if _folded(library) not in table["libraries"] else ""
        if engine:
            spelled.setdefault(engine, library)
            engines[engine].append(repo)
        for ending in endings:
            holders[ending].append(engine)
            alone[ending] += not any(name.lower().endswith(WEIGHTS) for name in repo["files"])
        if not engine and endings:
            left.append((repo, endings))
    owner = {}
    for ending, names in holders.items():
        name, count = collections.Counter(filter(None, names)).most_common(1)[0] if any(names) else ("", 0)
        if 2 * count > len([each for each in names if each]):
            owner[ending] = name
        elif not count and alone[ending] >= LEAST_REPOS:
            owner[ending] = ending
            spelled.setdefault(ending, "." + ending)
    for repo, endings in left:
        for name in dict.fromkeys(owner[ending] for ending in sorted(endings) if ending in owner):
            if repo not in engines[name]:
                engines[name].append(repo)
    ordered = sorted((name for name in engines if engines[name]), key=lambda name: (-len(engines[name]), name))
    return {name: {"name": spelled[name], "repos": engines[name], "endings": sorted(ending for ending, whose in owner.items() if whose == name)} for name in ordered}


def _read_first(repos: list[dict]) -> list[dict]:
    """The repositories whose cards are read: by turns the most downloaded and the newest that is left, `CARDS_READ` at most."""
    downloads = sorted(repos, key=lambda repo: -repo["downloads"])
    newest = sorted(repos, key=lambda repo: repo["last_modified"] or "", reverse=True)
    turns = [repo for pair in zip(downloads, newest) for repo in pair]
    return list({repo["id"]: repo for repo in turns}.values())[:CARDS_READ]


def _source(name: str, texts: list[str]) -> str | None:
    """Where the engine's source is: the address that the cards name most often among those whose repository or owner is called as the engine, None when there is none."""
    wanted = _folded(name)
    found = collections.Counter(address for text in texts for address in {match.rstrip(".") for match in _SOURCE.findall(text)}
                                if any(wanted in _folded(part) for part in urllib.parse.urlsplit(address).path.split("/")[1:3]))
    return found.most_common(1)[0][0] if found else None


def _names(names) -> re.Pattern:
    """What finds one of the `names` (folded or not) in a text, however it is spelled: `llama.cpp`, `llama-cpp`, `LLaMA cpp`."""
    spelled = sorted({r"[\W_]?".join(_folded(name)) for name in names if len(_folded(name)) > 2}, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(?:%s)(?![A-Za-z0-9])" % "|".join(spelled or ["(?!)"]), re.IGNORECASE)


def _own_lines(text: str, others: re.Pattern) -> str:
    """The card with an empty line in the place of each line that names one of the `others`, headings kept."""
    return "\n".join(line if line.lstrip().startswith("#") or not others.search(line) else "" for line in text.split("\n"))


def about(engine: dict, this: prscout.Card, base_url: str, others: re.Pattern) -> dict:
    """What the cards of an engine's repositories say: `{"name", "endings", "repos": [{"id", "downloads", "last_modified"}], "downloads", "newest", "tier" (a key of `CARD_KEYS`), "evidence" (the best `LINES_SHOWN` lines, as
    `prscout.evidence_lines` makes them), "source", "unread": [ids]}`. A card that cannot be read is in `unread`, and the engine is judged by the others and by the tags."""
    texts, own, evidence, unread = [], [], [], []
    for repo in _read_first(engine["repos"]):
        try:
            text = hf.card_text(repo["id"], "main", base_url)
        except hf.HfError:
            unread.append(repo["id"])
            continue
        texts.append(text)
        own.append(_own_lines(text, others))
        evidence += [line for line in prscout.evidence_lines(own[-1], {"where": "card", "author": repo["id"].partition("/")[0], "date": repo["last_modified"], "url": "%s/%s" % (hf.BASE_URL, repo["id"])}, this, None)
                     if line["kind"] == "figure"]
    tags = "\n".join(str(tag) for repo in engine["repos"] for tag in repo["tags"])
    scopes = {line["scope"] for line in evidence}
    tier = 1 if "this-card" in scopes else 2 if "same-family" in scopes else 3 if any(_AMD.search(text) for text in [tags, *own]) else 4
    rank = {"this-card": 0, "same-family": 1}
    evidence.sort(key=lambda line: (rank.get(line["scope"], 2 if _AMD.search("%s %s" % (line["line"], line["card_line"])) else 3)))
    return {"name": engine["name"], "endings": engine["endings"], "repos": [{key: repo[key] for key in ("id", "downloads", "last_modified")} for repo in engine["repos"]],
            "downloads": sum(repo["downloads"] for repo in engine["repos"]), "newest": max((repo["last_modified"] or "" for repo in engine["repos"]), default="") or None,
            "tier": tier, "evidence": evidence[:LINES_SHOWN], "source": _source(engine["name"], texts), "unread": unread}


def model(words: str) -> str:
    """The model that `words` name, as it is searched for: `choose.model_of`, without the day of the release (`DeepSeek-V4.1-Flash-1214`), which few publishers write."""
    return re.sub(r"[-_ ]\d{4}$", "", choose.model_of(words).strip())


def root() -> str:
    return os.path.join(paths.lab_root(), "strangers")


def look(words: str, this: prscout.Card, base_url: str = hf.BASE_URL, clock=time.time) -> dict:
    """Look for the engines of the model that `words` mean, write `STRANGERS.json` and `STRANGERS.md` in `<lab>/strangers/<name>/`, the one place of that model, and return the document. Nothing is written when the site does
    not answer."""
    name = model(words)
    if not _folded(name):
        raise StrangersError("%r names no model" % words)
    table = known(clock=clock)
    repos = hf.shelf(name, LISTED, base_url)
    base = _made_from(repos)
    if base:  # who calls the model by another name, as one of two that its maker gave it, says in the card what it was made from
        repos = list({repo["id"]: repo for repo in [*repos, *hf.shelf(None, LISTED_BASE, base_url, base)]}.values())
    engines, few, judged = [], [], []
    groups = group(repos, table)
    for key, engine in groups.items():
        if key in table["judged"]:
            judged.append({"name": engine["name"], "repos": len(engine["repos"]), **table["judged"][key]})
        elif len(engine["repos"]) < LEAST_REPOS:
            few.append(engine["name"])
        else:
            engines.append(about(engine, this, base_url, _names([*table["libraries"], *table["judged"], *(other for other in groups if other != key)])))
    engines.sort(key=lambda engine: (engine["tier"], -engine["downloads"]))  # stable: as many repositories first
    doc = {"schema": 1, "model": name, "written": datetime.fromtimestamp(clock()).astimezone().isoformat(timespec="seconds"), "time": clock(), "card": this.as_data(), "listed": len(repos), "engines": engines, "few": few,
           "judged": judged, "rule": GATE_RULE}
    directory = os.path.join(root(), _folded(name))
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(os.path.join(directory, DATA_FILE), doc)
    fsio.write_text(os.path.join(directory, REPORT_FILE), markdown(doc))
    return doc


def _cell(text) -> str:
    return re.sub(r"\s+", " ", prscout.clean(str(text))).replace("|", "/").replace("`", "'").strip()


def markdown(doc: dict) -> str:
    """The report of a look."""
    lines = ["# Engines that others run %s on, and that are not here" % _cell(doc["model"]), "",
             "Written %s from %d repositories of Hugging Face, for the card %s." % (doc["written"], doc["listed"], doc["card"]["device"]), ""]
    if not doc["engines"]:
        lines += ["None that two repositories or more are made for.", ""]
    for engine in doc["engines"]:
        lines += ["## %s: %s" % (_cell(engine["name"]), CARD_KEYS[engine["tier"]]), "",
                  "- %d repositories, %d downloads, the newest of %s%s" % (len(engine["repos"]), engine["downloads"], (engine["newest"] or "an unknown day")[:10],
                                                                       "; files that end in %s" % ", ".join("." + ending for ending in engine["endings"]) if engine["endings"] else ""),
                  "- source: %s" % (engine["source"] or "no card that was read says where")]
        lines += ["- `%s` says (%s): `%s`" % (urllib.parse.urlsplit(line["url"]).path.strip("/"), line["scope"], _cell(line["line"])) for line in engine["evidence"]]
        lines += ["- card not read: %s" % ", ".join(engine["unread"])] if engine["unread"] else []
        lines += ["- %s" % ", ".join("`%s`" % _cell(repo["id"]) for repo in engine["repos"][:8]), ""]
    if doc["judged"]:
        lines += ["## Looked at before", "", *("- %s (%d repositories): %s, %s" % (_cell(each["name"]), each["repos"], each["why"], each["date"]) for each in doc["judged"]), ""]
    if doc["few"]:
        lines += ["One repository alone each: %s." % ", ".join(map(_cell, doc["few"])), ""]
    return "\n".join([*lines, GATE_RULE, "Whoever has looked at one writes it into `overgear/strangers/known.json` (`judged`), with the reason.", ""])


def summary(doc: dict) -> str:
    """What the command prints."""
    lines = ["%s: %d repositories listed, %d engines that are not here" % (doc["model"], doc["listed"], len(doc["engines"]))]
    for engine in doc["engines"]:
        lines.append("  %s: %s; %d repositories, %d downloads; %s" % (_cell(engine["name"]), CARD_KEYS[engine["tier"]], len(engine["repos"]), engine["downloads"], engine["source"] or "source not named"))
        lines += ["    %s: %s" % (line["scope"], _cell(line["line"])) for line in engine["evidence"][:1]]
    lines += ["  %s: looked at on %s: %s" % (_cell(each["name"]), each["date"], each["why"]) for each in doc["judged"]]
    return "\n".join([*lines, "file: %s" % os.path.join(root(), _folded(doc["model"]), REPORT_FILE), GATE_RULE, ""])


# ------------------------------------------------------------------ a night

def _read(name: str) -> dict | None:
    """The last look at a model, None when there is none or it cannot be read."""
    try:
        with open(os.path.join(root(), _folded(model(name)), DATA_FILE), encoding="utf-8") as stream:
            doc = json.load(stream)
        return doc if doc["schema"] == 1 and isinstance(doc["time"], (int, float)) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def refresh(names: list[str], base_url: str = hf.BASE_URL, clock=time.time) -> list[str]:
    """Look again for each model of `names` whose last look is `DUE_DAYS` old or was never made; returns a line for each look, and for what stopped them: without the network, or on a card that `cards.json` does not have,
    the last ones stand."""
    said = []
    for name in {_folded(model(name)): name for name in reversed(names)}.values():
        last = _read(name)
        if last and 0 <= clock() - last["time"] < DUE_DAYS * prscout.DAY_S:
            continue
        try:
            doc = look(name, prscout.machine_card(), base_url, clock)
        except ERRORS as error:
            return [*said, "the engines of others were not looked for: %s" % error]
        said.append("%s: %d engines that are not here" % (doc["model"], len(doc["engines"])))
    return said


def for_a_person(names: list[str], clock=time.time) -> list[str]:
    """The sentence for the page of the morning, none when there is nothing: the engines that a look at one of the models found, that name an AMD card and say where their source is, and that nobody has judged since; the
    `NAMED` best, those measured on a card nearest to this one first, then the most downloaded, each with the models that it runs."""
    judged, found = known(clock=clock)["judged"], {}
    for name in names:
        for engine in (_read(name) or {}).get("engines", []):
            key = _folded(engine["name"])
            if engine["tier"] < 4 and engine["source"] and key not in judged:
                one = found.setdefault(key, {"name": engine["name"], "tier": 4, "downloads": 0, "models": []})
                one.update(tier=min(one["tier"], engine["tier"]), downloads=one["downloads"] + engine["downloads"], models=[*one["models"], model(name)])
    if not found:
        return []
    best = sorted(found.values(), key=lambda one: (one["tier"], -one["downloads"]))[:NAMED]
    return ["Altri fanno girare i tuoi modelli su schede AMD con motori che qui non ci sono: %s. Prima di provarne uno serve un controllo di sicurezza del suo codice, e il tuo sì."
            % "; ".join("%s (%s)" % (_cell(one["name"]), ", ".join(dict.fromkeys(one["models"]))) for one in best)]


# ------------------------------------------------------------------ the command

def _cmd_strangers(args) -> int:
    print(summary(look(args.model, prscout.card(args.gfx) if args.gfx else prscout.machine_card(), args.base_url)), end="")
    return 0


def register(subparsers) -> None:
    command = cli.add_command(subparsers, "strangers", "the engines that are not here and that others run a model on, by what they published on Hugging Face, those measured on this card first (uses the network; "
                                                       "fetches no weights and no code)", cli.guarded(_cmd_strangers, ERRORS))
    command.add_argument("model", help="the model's name, such as \"Muse Glimmer 1.5 30B\"")
    command.add_argument("--gfx", metavar="GFX", help="the card's gfx target (default: the launcher's hardware reading), a row of overgear/prscout/cards.json")
    command.add_argument("--base-url", type=hf.base_url, default=hf.BASE_URL, help=argparse.SUPPRESS)  # a server on loopback, for the tests

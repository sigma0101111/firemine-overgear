"""`strangers`: the engines that this repository does not know and that other people run a model on.

On 2026-12-29 every cure of Muse Glimmer 1.5 had been tried, and an engine written for AMD cards (Radiance, with kernels for this very family) had been serving that model for days: nobody
had looked, because `scout` and `prscout` read the upstreams of the engines that are here. `strangers "<model>"` looks in two places.

**Hugging Face** has the engines with files of their own: a file for one has a library name that is no known one, or an ending that no known format has. The repositories of the model are listed (`hf.shelf`, their tags,
library and file names: one request by its name, one by what it was made from), those that no known format explains are put together by engine (`group`), and a few cards of each (`CARDS_READ`) are read: whether anybody
measured it on this card or its family (`prscout.evidence_lines`, the same rule as for a pull request), whether AMD cards are named at all, and where its source is.

**GitHub** has the engines that read ordinary files, which leave no mark on Hugging Face: on 2027-01-01 the user found one by hand, and a reader found another that says twice our speed on this very card. The issues, the
pull requests and the first pages of every repository are searched for the card, each name of the model and "tok/s" (`_on_github`), through the client, the cache and the limits of `prscout`, and the answers are put
together by repository. Who calls the model what is learned from the first place (`called`): a maker gives a model two names, and people use the shorter one.

Each text is read for the speed at which it says that the model writes on one card (`claims`). The best of an engine stands in its entry (`best`), and the best of all in one row beside ours (`best` and `ours` of the
document): ours is what the launcher's calibration measured of the start that is installed. From `WORTH` times ours on this very card it is the first thing that the page of a morning says of strangers.

A text often has one table for many engines: a line that names another engine too is no word about this one (`_own_lines`), because its figure may be the other's. Nothing is fetched but names and texts, no weights and no
code, and nothing is started. The texts are written by strangers: their lines are quoted as data. The report ends with the gate of `prscout`: an engine from outside is built and run only after a static security review of
one commit and the user's yes.

`strangers/known.json` holds what is no stranger: `plain`, the libraries and endings of the known formats and the repositories that are no engine of others; `judged`, the engines that somebody has looked at, with the
reason and, when it may pass, the day to look `again`; and `leads`, those that somebody noted and nobody has looked at yet. A judged one is named in the report with its reason and is not put before the user again; a
lead is on the page of every morning until it is judged. A night looks again for the engines of the installed models when the last look is `DUE_DAYS` old (`refresh`), and its page has the best of them (`for_a_person`)."""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import re
import time
import urllib.parse
from datetime import datetime

from firemine import benchdb, calibrate, config as firemine_config
from firemine.modelname import quant_word
from firemine.registry import Registry
from overgear import claims, cli, choose, fsio, hf, paths, prscout, trees

KNOWN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strangers", "known.json")
REPORT_FILE, DATA_FILE = "STRANGERS.md", "STRANGERS.json"
WEIGHTS = (".gguf", ".safetensors", ".bin", ".onnx", ".pt", ".pth")
LISTED, LISTED_BASE = 100, 1000  # the repositories of a model that are looked at, most downloaded first: by its name, and by what their cards say that they were made from
LEAST_REPOS = 2  # an engine that one person alone made one file for is counted, not shown
CARDS_READ = 4
LINES_SHOWN = 3
NAMED = 5  # on the page of the morning
DUE_DAYS = 7
WORTH = 1.3  # a stranger that writes this many times as fast as we do, on this very card, comes first on the page of the morning
SCHEMA = 2
# The search on GitHub, which allows ten searches a minute and sixty other requests an hour without a token: two words for the card and at most three names make twelve searches a model at most.
CARD_WORDS, NAMES_ASKED, PAGES_READ, MOST_REQUESTS = 2, 3, 8, 30
WINDOW_S = 90  # a limit that ends within these seconds is waited for: that of the searches is a minute's
LEAST_OWNERS, LEAST_SHARE = 3, 0.05  # how many publishers call a model by a name that is another name of it, and how many for each that uses the most common one
OTHERS_SHOWN = 10
CARD_KEYS = {1: "measured on this card", 2: "measured on the same architecture family", 3: "names AMD cards", 4: "names no AMD card"}
_AMD = re.compile(r"(?<![A-Za-z0-9])(?:AMD(?![^\S\n]+(?:EPYC|Ryzen|Threadripper|CPU))|ROCm|HIP|RDNA[ _-]?\d(?:\.5)?|gfx\d{3,4}|Radeon|RX[ _-]?[5-9]\d{3}|R9700|Instinct|Strix)(?![A-Za-z0-9_])", re.IGNORECASE)
_SOURCE = re.compile(r"https://(?:www\.)?(?:github\.com|codeberg\.org|gitlab\.com)/[\w.-]+/[\w.-]+", re.ASCII)
_ENDING = re.compile(r"[a-z][a-z0-9_]{1,11}")
# What a repository is that measures, packs or lists the engines of others. What one says of itself is a line, so a word in it is enough, and an engine that is taken for no engine is still named in the report.
_NO_ENGINE = re.compile(r"(?<![A-Za-z])(?:awesome|benchmarks?|collection|configs?|configurations?|containers?|curated|docker|dotfiles|guides?|helper|leaderboard|list of|manager|notes|orchestrator|recipes?|registry|skills?|"
                        r"supervisor|tuning|UI for|website|wrapper)(?![A-Za-z])", re.IGNORECASE)
_LANGUAGES = frozenset(("Assembly", "C", "C#", "C++", "Cuda", "Go", "Mojo", "Nim", "Odin", "Python", "Rust", "Swift", "Zig"))  # what an engine is written in
GATE_RULE = "An engine from outside is built and run only after a static security review of one commit and the user's yes. Nothing was fetched but names and texts."


class StrangersError(ValueError):
    """A question that cannot be asked, or a table that cannot be read."""


ERRORS = (StrangersError, hf.HfError, prscout.PrScoutError, firemine_config.ConfigError)


def _folded(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _key(name: str) -> str:
    """What an engine is known by in `known.json`: its name folded, without the user of its repository."""
    return _folded(name.rpartition("/")[2])


def known(path: str = KNOWN_PATH, clock=time.time) -> dict:
    """`{"libraries": set, "endings": set, "repositories": set, "judged": {folded name: {"date", "why"}}, "leads": {folded name: {"name", "date", "source", "why", "italian"}}}` of `known.json`, the names of the libraries, of
    the judged and of the leads folded to letters and digits, the repositories in lower case. A judgement that has the day `again` holds until that day: what was missing may have come. One that is judged is no lead."""
    today = datetime.fromtimestamp(clock()).date().isoformat()
    try:
        with open(path, encoding="utf-8") as stream:
            table = json.load(stream)
        judged = {_folded(name): {"date": entry["date"], "why": entry["why"]} for name, entry in table["judged"].items() if today < entry.get("again", "9999")}
        return {"libraries": {_folded(name) for name in table["plain"]["libraries"]}, "endings": set(table["plain"]["endings"]), "repositories": {name.lower() for name in table["plain"]["repositories"]}, "judged": judged,
                "leads": {_folded(name): {"name": name, **{key: entry[key] for key in ("date", "source", "why", "italian")}} for name, entry in table["leads"].items() if _folded(name) not in judged}}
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


def _best(found: list[dict]) -> dict | None:
    """The fastest of some speeds (`claims.claim`), of those on this very card when there are some."""
    return max(found, key=lambda each: (each["scope"] == "this-card", each["tok_s"]), default=None)


def about(engine: dict, this: prscout.Card, base_url: str, others: re.Pattern, named: claims.Called) -> dict:
    """What the cards of an engine's repositories say: `{"name", "endings", "repos": [{"id", "downloads", "last_modified"}], "downloads", "newest", "tier" (a key of `CARD_KEYS`), "evidence" (the best `LINES_SHOWN` lines, as
    `prscout.evidence_lines` makes them), "best" (the fastest of the speeds of the cards, `claims.claim`, with `url` and `date`), "texts" (how many say one), "stars" (None: GitHub's are not asked for here), "source", "unread": [ids]}`. A card
    that cannot be read is in `unread`, and the engine is judged by the others and by the tags."""
    texts, own, evidence, unread, speeds = [], [], [], [], []
    for repo in _read_first(engine["repos"]):
        try:
            text = hf.card_text(repo["id"], "main", base_url)
        except hf.HfError:
            unread.append(repo["id"])
            continue
        texts.append(text)
        own.append(_own_lines(text, others))
        if speed := claims.claim(own[-1], this, named, its_own=True):
            speeds.append({**speed, "url": "%s/%s" % (hf.BASE_URL, repo["id"]), "date": repo["last_modified"]})
        evidence += [line for line in prscout.evidence_lines(own[-1], {"where": "card", "author": repo["id"].partition("/")[0], "date": repo["last_modified"], "url": "%s/%s" % (hf.BASE_URL, repo["id"])}, this, None)
                     if line["kind"] == "figure"]
    tags = "\n".join(str(tag) for repo in engine["repos"] for tag in repo["tags"])
    scopes = {line["scope"] for line in evidence}
    tier = 1 if "this-card" in scopes else 2 if "same-family" in scopes else 3 if any(_AMD.search(text) for text in [tags, *own]) else 4
    rank = {"this-card": 0, "same-family": 1}
    evidence.sort(key=lambda line: (rank.get(line["scope"], 2 if _AMD.search("%s %s" % (line["line"], line["card_line"])) else 3)))
    return {"name": engine["name"], "endings": engine["endings"], "repos": [{key: repo[key] for key in ("id", "downloads", "last_modified")} for repo in engine["repos"]],
            "downloads": sum(repo["downloads"] for repo in engine["repos"]), "newest": max((repo["last_modified"] or "" for repo in engine["repos"]), default="") or None,
            "tier": tier, "evidence": evidence[:LINES_SHOWN], "best": _best(speeds), "texts": len(speeds), "stars": None, "source": _source(engine["name"], texts), "unread": unread}


# ------------------------------------------------------------------ the search on GitHub

def _installed(named: claims.Called) -> dict[str, dict]:
    """The installed files of the model, by their id in the launcher's registry."""
    found = {entry["id"]: entry for entry in Registry(firemine_config.load()["data_dir"]).list() if not entry["descriptor"].get("media")}
    return {name: entry for name, entry in found.items() if named.of(entry.get("name") or name) == "this"}


def called(name: str, base: str | None, repos: list[dict]) -> claims.Called:
    """What people call the model `name`, which was made from `base`: its own name and its base's as they are said (`claims.spoken`), those that several publishers give to the `repos` made from it, and the word that its
    architecture has for it when its name begins with that word (`NemoChonk`). A name that holds another one is left out: who is asked for the shorter one finds both."""
    full = [name, *([model(base)] if base else [])]
    owners = collections.defaultdict(set)
    for repo in repos:
        if word := claims.spoken(model(repo["id"])):
            owners[word.lower()].add(repo["id"].partition("/")[0])
    most = max(map(len, owners.values()), default=0)
    common = [word for word in sorted(owners, key=lambda word: (-len(owners[word]), word)) if len(owners[word]) >= max(LEAST_OWNERS, LEAST_SHARE * most)]
    sizes = list(dict.fromkeys(size for each in full for size in claims.sizes(each)))
    names = [claims.spoken(each) for each in full]
    archs = {entry["descriptor"].get("arch") or "" for entry in _installed(claims.Called(names, sizes, names)).values()}
    words = [each.replace("-", " ") for each in sorted(archs) if re.fullmatch(r"[a-z]+(?:-[a-z]+)*", each) and any(_folded(whole).startswith(_folded(each)) for whole in full)]
    kept = []
    for word in sorted(dict.fromkeys([*words, *names, *common]), key=lambda word: len(word.split())):
        if not any(prscout.terms_pattern([shorter]).search(word) for shorter in kept):
            kept.append(word)
    return claims.Called(kept, sizes, names)


def _here(table: dict) -> set[str]:
    """The repositories, as `owner/name` in lower case, that are no engine of others: those of the engines that are here, and those of `known.json`."""
    found = set(table["repositories"])
    for family in trees.FAMILIES:
        with contextlib.suppress(OSError, trees.TreeError):
            found.add(urllib.parse.urlsplit(trees.upstream(family)).path.strip("/").removesuffix(".git").lower())
    return found


def _ask(client: prscout.Client, what: str, query: str, slim) -> list[dict]:
    """The first page of a search, the best matches first. One that GitHub did not answer today ends the look, as a site that does not answer does: the last look stands, and the next night begins with what was answered."""
    try:
        answer = client.get("/search/" + what, {"q": query, "per_page": prscout.PAGE}, slim, resource="search")
    except prscout.NotRead as stop:
        raise StrangersError("GitHub was not searched for %s: %s" % (query, stop)) from None
    if answer.status != 200 or answer.source == "stale":
        raise StrangersError("GitHub was not searched for %s: %s" % (query, answer.message or client.stops[-1]))
    return answer.body["items"]


def _is_engine(facts: dict | None) -> bool:
    """Whether a repository may be an engine, by its language and the line that it says of itself. One that is not there any more (None) is none."""
    return bool(facts) and facts["language"] in _LANGUAGES and not _NO_ENGINE.search("%s %s" % (re.sub(r"[-_.]", " ", facts["full_name"].partition("/")[2]), facts["description"]))


def _on_github(named: claims.Called, this: prscout.Card, table: dict, others: re.Pattern, base_url: str, clock) -> tuple[list[dict], dict]:
    """The engines whose repositories name the model, this card and a speed, as entries like those of `about`, with what was found: `{"searches", "repositories" (how many), "others": [the best known of those that are no engine or
    say no speed that can be read], "judged": [the names of the judged ones]}`. The repositories of this project's engines and of the known libraries are left out, and the judged ones are not read.

    An issue or a pull request is read as the search gives it, without its comments. Then the first pages of `PAGES_READ` of those that may be engines are read: first those with most of such texts, then those that say of
    themselves that they are for this card or its family, then for AMD cards, then those with most stars. A page that could not be asked for is in `unread`."""
    client = prscout.Client(base_url, prscout.prscout_root(), os.environ.get("GITHUB_TOKEN"), MOST_REQUESTS, clock, patience=WINDOW_S)
    texts, facts, ours_and_plain = collections.defaultdict(dict), {}, _here(table)
    names = [name for name in named.names if prscout._TERM.fullmatch(name)][:NAMES_ASKED]
    asked = [(name, word) for name in names for word in this.search[:CARD_WORDS]]
    for name, word in asked:
        for item in _ask(client, "issues", '"%s" "%s" "tok/s"' % (name, word), prscout.slim_texts):
            texts[item["repository"]][item["url"]] = item
        for item in _ask(client, "repositories", '"%s" "%s" in:readme,description' % (name, word), prscout.slim_repositories):
            facts[item["full_name"]] = item

    speeds, unread = collections.defaultdict(list), collections.defaultdict(list)

    def read(repository: str, text: str, url: str, date: str | None) -> None:
        if speed := claims.claim(_own_lines(text, others), this, named):
            speeds[repository].append({**speed, "url": url, "date": date})

    names_of = {repository: repository.partition("/")[2] for repository in [*texts, *facts] if repository.lower() not in ours_and_plain}
    judged = list(dict.fromkeys(name for name in names_of.values() if _folded(name) in table["judged"]))
    found = [repository for repository, name in names_of.items() if _folded(name) not in table["libraries"] and name not in judged]
    for repository in found:
        for item in texts.get(repository, {}).values():
            read(repository, "%s\n\n%s" % (item["title"], item["body"]), item["url"], item["updated"])

    def place(repository: str) -> tuple:
        said = facts.get(repository, {"description": "", "stars": 0})
        itself = "%s %s" % (repository.replace("-", " "), said["description"])
        near = 0 if this.this.search(itself) or this.family.search(itself) else 1 if _AMD.search(itself) else 2
        return -len(speeds[repository]), near, -said["stars"]

    found.sort(key=place)
    pages = 0
    for repository in found:
        try:
            if repository not in facts and speeds[repository]:  # a repository that only its issues led to says nothing of itself yet
                facts[repository] = client.get("/repos/" + repository, None, prscout.slim_repository, max_age=prscout.REPOSITORY_AGE_S).body
            if pages < PAGES_READ and _is_engine(facts.get(repository)):
                pages += 1
                page = client.get("/repos/%s/readme" % repository, None, prscout.slim_readme).body
                read(repository, page or "", "https://github.com/" + repository, facts[repository]["pushed"])
        except prscout.NotRead:
            unread[repository].append(repository)
    engines, rest, twice = [], [], collections.Counter(map(_folded, names_of.values()))
    for repository in found:
        fact = facts.get(repository, {"pushed": None, "stars": None})  # one that could not be asked for may be an engine: a speed on this card is not kept back for that
        if not speeds[repository] or repository in facts and not _is_engine(fact):
            rest.append(repository)
            continue
        told = sorted(speeds[repository], key=lambda each: (each["scope"] != "this-card", -each["tok_s"]))
        name = names_of[repository] if twice[_folded(names_of[repository])] == 1 else repository  # two engines may be called the same: then each has its user's name too
        engines.append({"name": name, "endings": [], "repos": [], "downloads": 0, "newest": fact["pushed"] or None, "tier": 1 if told[0]["scope"] == "this-card" else 2,
                        "evidence": told[:LINES_SHOWN], "best": told[0], "texts": len(told), "stars": fact["stars"], "source": "https://github.com/" + repository, "unread": unread[repository]})
    return engines, {"searches": 2 * len(asked), "repositories": len(found), "others": rest[:OTHERS_SHOWN], "judged": judged}


def _order(engine: dict) -> tuple:
    """The order of the engines: the nearest card first, then the fastest, then the most used."""
    return engine["tier"], -(engine["best"] or {"tok_s": 0})["tok_s"], -engine["downloads"], -(engine["stars"] or 0)


def _joined(engines: list[dict], more: list[dict]) -> list[dict]:
    """The engines of Hugging Face and those of GitHub, one of each with the same name or the same source as one."""
    joined = list(engines)
    for new in more:
        old = next((each for each in engines if _folded(each["name"]) == _folded(new["name"]) or (each["source"] or "").lower() == new["source"].lower()), None)
        if old is None:
            joined.append(new)
            continue
        old.update(tier=min(old["tier"], new["tier"]), evidence=[*new["evidence"], *old["evidence"]][:LINES_SHOWN], best=_best([each for each in (old["best"], new["best"]) if each]), texts=old["texts"] + new["texts"],
                   stars=new["stars"], source=new["source"], newest=max(old["newest"] or "", new["newest"] or "") or None, unread=[*old["unread"], *new["unread"]])
    return joined


# ------------------------------------------------------------------ beside ours

def ours(named: claims.Called, gfx: str) -> dict | None:
    """How fast the model writes here, as the launcher's own calibration measured it on the card `gfx` with the start that is installed (`calibrate.ModelRecords`): `{"tok_s", "engine", "model", "card", "file", "ram_gb", "context",
    "drafts", "date"}`, of the fastest of the installed files and engines; None when nothing was measured."""
    entries, data_dir = _installed(named), firemine_config.load()["data_dir"]
    records, newest = benchdb.BenchDB(data_dir), {}
    own = calibrate.ModelRecords(records, Registry(data_dir)).own
    for record in records.records():
        if record.get("model_id") in entries and record.get("suite") == calibrate.SUITE and gfx in (record.get("hardware_key") or "").split("|") and benchdb._decode_median(record) and own(record):
            newest.setdefault((record["model_id"], record["engine"]), record)
    if not newest:
        return None
    record = max(newest.values(), key=benchdb._decode_median)
    options, entry = (record.get("launch") or {}).get("options") or {}, entries[record["model_id"]]
    return {"tok_s": benchdb._decode_median(record), "engine": record["engine"], "model": entry.get("name") or entry["id"], "card": gfx, "file": quant_word(os.path.basename(entry["path"])),
            "ram_gb": round(((record.get("hardware") or {}).get("ram_total_mib") or 0) * 1048576 / 1e9) or None, "context": options.get("max_context"),
            "drafts": options.get("drafter") or ("yes" if options.get("spec") else None), "date": datetime.fromtimestamp(record["created_at"]).date().isoformat()}


def times(best: dict | None, mine: dict | None) -> float | None:
    """How many times as fast as ours a stranger's speed is, None when one is missing or his is of another card."""
    return best["tok_s"] / mine["tok_s"] if best and mine and best["scope"] == "this-card" else None


def model(words: str) -> str:
    """The model that `words` name, as it is searched for: `choose.model_of`, without the day of the release (`DeepSeek-V4.1-Flash-1214`), which few publishers write."""
    return re.sub(r"[-_ ]\d{4}$", "", choose.model_of(words).strip())


def root() -> str:
    return os.path.join(paths.lab_root(), "strangers")


def look(words: str, this: prscout.Card, base_url: str = hf.BASE_URL, clock=time.time, github_url: str = prscout.API_URL) -> dict:
    """Look for the engines of the model that `words` mean, write `STRANGERS.json` and `STRANGERS.md` in `<lab>/strangers/<name>/`, the one place of that model, and return the document. Nothing is written when one of the two
    sites does not answer."""
    name = model(words)
    if not _folded(name):
        raise StrangersError("%r names no model" % words)
    table = known(clock=clock)
    repos = hf.shelf(name, LISTED, base_url)
    base = _made_from(repos)
    if base:  # who calls the model by another name, as one of two that its maker gave it, says in the card what it was made from
        repos = list({repo["id"]: repo for repo in [*repos, *hf.shelf(None, LISTED_BASE, base_url, base)]}.values())
    named = called(name, base, repos)
    engines, few, judged = [], [], []
    groups = group(repos, table)
    for key, engine in groups.items():
        if key in table["judged"]:
            judged.append({"name": engine["name"], "repos": len(engine["repos"]), **table["judged"][key]})
        elif len(engine["repos"]) < LEAST_REPOS:
            few.append(engine["name"])
        else:
            engines.append(about(engine, this, base_url, _names([*table["libraries"], *table["judged"], *(other for other in groups if other != key)]), named))
    more, github = _on_github(named, this, table, _names([*table["libraries"], *table["judged"]]), github_url, clock)
    engines = sorted(_joined(engines, more), key=_order)
    there = {_folded(engine["name"]) for engine in [*engines, *judged]}
    judged += [{"name": each, "repos": 1, **table["judged"][_folded(each)]} for each in github.pop("judged") if _folded(each) not in there]
    fastest = max((engine for engine in engines if engine["best"]), key=lambda engine: (engine["best"]["scope"] == "this-card", engine["best"]["tok_s"]), default=None)
    doc = {"schema": SCHEMA, "model": name, "called": {"names": named.names, "sizes": named.sizes, "words": named.words}, "written": datetime.fromtimestamp(clock()).astimezone().isoformat(timespec="seconds"), "time": clock(), "card": this.as_data(),
           "listed": len(repos), "github": github, "best": fastest and {"engine": fastest["name"], "source": fastest["source"], **fastest["best"]}, "ours": ours(named, this.gfx), "engines": engines,
           "few": [each for each in few if _folded(each) not in there], "judged": judged, "leads": list(table["leads"].values()), "rule": GATE_RULE}
    directory = os.path.join(root(), _folded(name))
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(os.path.join(directory, DATA_FILE), doc)
    fsio.write_text(os.path.join(directory, REPORT_FILE), markdown(doc))
    return doc


def _cell(text) -> str:
    return re.sub(r"\s+", " ", prscout.clean(str(text))).replace("|", "/").replace("`", "'").strip()


def _how(measured: dict) -> str:
    """What is said of how a speed was measured, in the words of the report; what nobody said is not in it."""
    said = [measured["file"], measured["ram_gb"] and "%d GB of RAM" % measured["ram_gb"], measured["context"] and "context %s" % format(measured["context"], ","),
            measured["drafts"] and ("drafts" if measured["drafts"] == "yes" else "drafts: " + measured["drafts"])]
    return _cell(", ".join(filter(None, [measured["card"], *said])))


def _beside(doc: dict) -> str | None:
    """The one row of the fastest stranger beside ours, None when no stranger says a speed."""
    best, mine = doc["best"], doc["ours"]
    if not best:
        return None
    more = times(best, mine)
    return "%s writes %.1f tok/s (%s); %s%s" % (_cell(best["engine"]), best["tok_s"], _how(best), "here %s writes %.1f (%s)" % (mine["engine"], mine["tok_s"], _how(mine)) if mine else "here nothing is measured",
                                                 ": %.2f times ours" % more if more else "")


def markdown(doc: dict) -> str:
    """The report of a look."""
    lines = ["# Engines that others run %s on, and that are not here" % _cell(doc["model"]), "",
             "Written %s for the card %s, from %d repositories of Hugging Face and %d of GitHub, where the model was searched for as %s." % (
                 doc["written"], doc["card"]["device"], doc["listed"], doc["github"]["repositories"], ", ".join("`%s`" % _cell(name) for name in doc["called"]["names"])), ""]
    if doc["best"]:
        lines += ["## The fastest beside ours", "", "| | tok/s | card | file | RAM, GB | context | drafts |", "|---|---|---|---|---|---|---|"]
        for who, row in (("[%s](%s)" % (_cell(doc["best"]["engine"]), doc["best"]["url"]), doc["best"]), ("ours, %s" % doc["ours"]["engine"] if doc["ours"] else None, doc["ours"])):
            if row:
                lines.append("| %s | %.1f | %s |" % (who, row["tok_s"], " | ".join(_cell(row[key] or "not said") for key in ("card", "file", "ram_gb", "context", "drafts"))))
        more = times(doc["best"], doc["ours"])
        lines += ["", *(["%.2f times ours." % more] if more else []), "The stranger's figure is the one in the middle of %d in that text, with prompts of his own; ours is the calibration of the launcher. It is a reason to look, no measurement: `%s`" % (
            doc["best"]["figures"], _cell(doc["best"]["line"])), ""]
    if doc["leads"]:
        lines += ["## Noted, and judged by nobody yet", "", *("- %s, %s (%s): %s" % (_cell(each["name"]), each["source"], each["date"], each["why"]) for each in doc["leads"]), ""]
    if not doc["engines"]:
        lines += ["None that two repositories or more are made for, and none on GitHub that says a speed.", ""]
    for engine in doc["engines"]:
        lines += ["## %s: %s" % (_cell(engine["name"]), CARD_KEYS[engine["tier"]]), ""]
        if engine["repos"]:
            lines.append("- %d repositories, %d downloads, the newest of %s%s" % (len(engine["repos"]), engine["downloads"], (engine["newest"] or "an unknown day")[:10],
                                                                                 "; files that end in %s" % ", ".join("." + ending for ending in engine["endings"]) if engine["endings"] else ""))
        if engine["best"]:
            lines.append("- writes %.1f tok/s (%s); texts that say a speed: %d" % (engine["best"]["tok_s"], _how(engine["best"]), engine["texts"]))
        lines.append("- source: %s%s" % (engine["source"] or "no card that was read says where", ", %d stars" % engine["stars"] if engine["stars"] is not None else ""))
        lines += ["- `%s` says (%s): `%s`" % (urllib.parse.urlsplit(line["url"]).path.strip("/"), line["scope"], _cell(line["line"])) for line in engine["evidence"]]
        lines += ["- not read: %s" % ", ".join(engine["unread"])] if engine["unread"] else []
        lines += ["- %s" % ", ".join("`%s`" % _cell(repo["id"]) for repo in engine["repos"][:8])] if engine["repos"] else []
        lines.append("")
    if doc["judged"]:
        lines += ["## Looked at before", "", *("- %s (repositories: %d): %s, %s" % (_cell(each["name"]), each["repos"], each["why"], each["date"]) for each in doc["judged"]), ""]
    if doc["few"]:
        lines += ["One repository alone each: %s." % ", ".join(map(_cell, doc["few"])), ""]
    if doc["github"]["others"]:
        lines += ["On GitHub these name the model and the card too, and are no engine or say no speed that could be read: %s." % ", ".join(map(_cell, doc["github"]["others"])), ""]
    return "\n".join([*lines, GATE_RULE, "Whoever has looked at one writes it into `overgear/strangers/known.json` (`judged`), with the reason; one that somebody only noted goes under `leads`.", ""])


def summary(doc: dict) -> str:
    """What the command prints."""
    lines = ["%s: %d repositories of Hugging Face and %d of GitHub, %d engines that are not here" % (doc["model"], doc["listed"], doc["github"]["repositories"], len(doc["engines"]))]
    lines += ["  the fastest beside ours: %s" % row for row in [_beside(doc)] if row]
    lines += ["  a lead that nobody has judged: %s, %s" % (_cell(each["name"]), each["source"]) for each in doc["leads"]]
    for engine in doc["engines"]:
        said = ["%s: %s" % (_cell(engine["name"]), CARD_KEYS[engine["tier"]]), "%d repositories, %d downloads" % (len(engine["repos"]), engine["downloads"]) if engine["repos"] else "%d texts with a speed" % engine["texts"],
                engine["source"] or "source not named"]
        lines.append("  " + "; ".join(said))
        lines += ["    %s: %s" % (line["scope"], _cell(line["line"])) for line in engine["evidence"][:1]]
    lines += ["  %s: looked at on %s: %s" % (_cell(each["name"]), each["date"], each["why"]) for each in doc["judged"]]
    return "\n".join([*lines, "file: %s" % os.path.join(root(), _folded(doc["model"]), REPORT_FILE), GATE_RULE, ""])


# ------------------------------------------------------------------ a night

def _read(name: str) -> dict | None:
    """The last look at a model, None when there is none or it cannot be read."""
    try:
        with open(os.path.join(root(), _folded(model(name)), DATA_FILE), encoding="utf-8") as stream:
            doc = json.load(stream)
        return doc if doc["schema"] == SCHEMA and isinstance(doc["time"], (int, float)) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def refresh(names: list[str], base_url: str = hf.BASE_URL, clock=time.time, github_url: str = prscout.API_URL) -> list[str]:
    """Look again for each model of `names` whose last look is `DUE_DAYS` old or was never made; returns a line for each look, and for what stopped them: without the network, or on a card that `cards.json` does not have,
    the last ones stand."""
    said = []
    for name in {_folded(model(name)): name for name in reversed(names)}.values():
        last = _read(name)
        if last and 0 <= clock() - last["time"] < DUE_DAYS * prscout.DAY_S:
            continue
        try:
            doc = look(name, prscout.machine_card(), base_url, clock, github_url)
        except ERRORS as error:
            return [*said, "the engines of others were not looked for: %s" % error]
        said.append("; ".join(filter(None, ["%s: %d engines that are not here" % (doc["model"], len(doc["engines"])), _beside(doc)])))
    return said


def _come(measured: dict, card: bool) -> str:
    """How a speed was measured, for the user: the card when he does not know it, the file, the RAM, the context and the drafts, what was said of them."""
    said = [card and measured["card"], measured["file"], measured["ram_gb"] and "RAM %d GB" % measured["ram_gb"], measured["context"] and "contesto %s" % choose._number(measured["context"]), measured["drafts"] and "con le bozze"]
    return _cell(", ".join(filter(None, said))) or "non dice come"


def _speed(tok_s: float) -> str:
    return choose._number(tok_s, 0 if tok_s >= 100 else 1)


def _faster(docs: list[dict], judged: dict) -> dict[str, str]:
    """`{an engine of others: its sentence}` of those that write one of our models at least `WORTH` times as fast as we do now, on this very card: of each model the fastest one, all the models of one engine in its sentence, and
    the largest difference first."""
    found, runs = {}, collections.defaultdict(list)
    for doc in docs:
        engines = [engine for engine in doc["engines"] if engine["best"] and engine["best"]["scope"] == "this-card" and _key(engine["name"]) not in judged]
        if engines and (mine := ours(claims.Called(**doc["called"]), doc["card"]["gfx"])):
            engine = max(engines, key=lambda each: each["best"]["tok_s"])
            if (more := times(engine["best"], mine)) >= WORTH:
                found[mine["model"]] = more, engine, mine
    for more, engine, mine in sorted(found.values(), key=lambda each: -each[0]):
        runs[engine["name"]].append("Con %s scrive %s token al secondo contro %s, %s volte tanto (la sua prova: %s; la nostra: %s; lo dice %s)." % (
            _cell(mine["model"]), _speed(engine["best"]["tok_s"]), _speed(mine["tok_s"]), choose._number(more, 1), _come(engine["best"], True), _come(mine, False), engine["best"]["url"]))
    return {name: "Un motore di altri è molto più veloce del nostro: %s. %s Sono parole di altri, con testi loro: va guardato prima di lavorare ancora sul nostro." % (_cell(name), " ".join(said)) for name, said in runs.items()}


def for_a_person(names: list[str], clock=time.time) -> list[str]:
    """The sentences for the page of the morning, none when there is nothing, and one for each engine. First the strangers that are far faster than we are (`_faster`). Then each lead of `known.json`, every morning until it is
    judged: what is written of it goes with the sentence of before when it is one of those. Last the engines that a look at one of the models found, that name an AMD card and say where their source is, and that nobody has judged or
    noted since: the `NAMED` best (`_order`), each with the models that it runs."""
    table = known(clock=clock)
    docs, found = [doc for doc in map(_read, names) if doc], {}
    faster, leads = _faster(docs, table["judged"]), dict(table["leads"])
    says = [" ".join([said, *([leads.pop(_key(name))["italian"]] if _key(name) in leads else [])]) for name, said in faster.items()]
    says += ["Un motore segnato e non ancora giudicato: %s (%s). %s" % (each["name"], each["source"], each["italian"]) for each in leads.values()]
    told = {*table["judged"], *table["leads"], *map(_key, faster)}
    for doc in docs:
        for engine in doc["engines"]:
            if engine["tier"] < 4 and engine["source"] and _key(engine["name"]) not in told:
                found.setdefault(_key(engine["name"]), []).append((_order(engine), engine["name"], doc["model"]))
    if found:
        best = sorted(found.values(), key=min)[:NAMED]
        says.append("Altri fanno girare i tuoi modelli su schede AMD con motori che qui non ci sono: %s. Prima di provarne uno serve un controllo di sicurezza del suo codice, e il tuo sì."
                    % "; ".join("%s (%s)" % (_cell(one[0][1]), ", ".join(dict.fromkeys(run for _, _, run in one))) for one in best))
    return says


# ------------------------------------------------------------------ the command

def _cmd_strangers(args) -> int:
    print(summary(look(args.model, prscout.card(args.gfx) if args.gfx else prscout.machine_card(), args.base_url, github_url=args.github_url)), end="")
    return 0


def register(subparsers) -> None:
    command = cli.add_command(subparsers, "strangers", "the engines that are not here and that others run a model on, by what they say on Hugging Face and GitHub, those measured on this card first, and the fastest beside "
                                                       "ours (uses the network; fetches no weights and no code)", cli.guarded(_cmd_strangers, ERRORS))
    command.add_argument("model", help="the model's name, such as \"Muse Glimmer 1.5 30B\"")
    command.add_argument("--gfx", metavar="GFX", help="the card's gfx target (default: the launcher's hardware reading), a row of overgear/prscout/cards.json")
    command.add_argument("--base-url", type=hf.base_url, default=hf.BASE_URL, help=argparse.SUPPRESS)  # servers on loopback, for the tests
    command.add_argument("--github-url", type=prscout._base_url, default=prscout.API_URL, help=argparse.SUPPRESS)

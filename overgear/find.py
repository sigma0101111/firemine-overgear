"""`find` and `fetch`: the GGUF files published for a model's name, and their checked download.

Both work in a find dossier under the lab, `<lab>/finds/<name>/`, as a duel works in its own: no campaign, no phase.

- `find <name> "<query>" [--limit N] [--originals] [--model ID]` asks Hugging Face (no model, no token: `overgear.hf`) for the GGUF repositories whose name matches the query, tells which model each of
  them is from what the site says that it was made from (`Origins`), reads the first N (those of the model that the query means first, or of the model `ID` when that is known, whose own name is
  searched for too, and the abliterated ones before the others: chat models here are always abliterated; with `--originals` only the ones that are not, for the file that a duel scores the others against), pins each at
  its commit, groups its files into quantizations (the parts of a split file are one quantization with the summed size; an `mmproj` file is never one; a quantization with a part
  missing is left out and named), and says for each whether the machine holds it (`fit`) and which one is the repository's reference (the highest-precision file at hand). It writes
  `FIND.json` (with the ids of everything that the search returned, `listed`, and the model of each, `models`) and `FIND.md` and downloads nothing.
- `fetch <name> <repo> <quant> [--mmproj]` downloads every part of one quantization of one repository the find lists, at the commit the find pinned, into
  `<models_dir>/<repo name after the slash>/` (the repository's own sub-directories kept), each through `overgear.hf.download` (a transfer that breaks off resumes by
  itself, up to 8 requests; renamed only after its sha256 matches). The free-space floor is checked once for the bytes still missing; `FETCH.json` records what was
  downloaded. It is foreground, so the driver runs it in the background of its shell.

Two functions beside them ask the same site, download no model file and have no command: `by_card` gives the models that a public name can mean when no repository is called so, and `descriptor` is what the
launcher says of a file, from the headers alone.

A find has what `jobs.submit` and `jobs.announce` ask of a campaign (`dir`, `state["slug"]`, `add_job`, `journal`), as a `duel.Duel` has, so a job can be started on it.
Exit code 0 when the command finished, 1 on a refusal or an error (one line on stderr).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import json
import os
import re
import shlex
from collections.abc import Callable

from firemine import classify, config as firemine_config, gguf, hardware
from overgear import campaign, cli, duel, fsio, hf, paths, quantword
from overgear.common import markdown_table, now as _now, positive as _positive, say as _say

FINDS_DIR = "finds"
FIND_FILE, REPORT_FILE, FETCH_FILE, JOURNAL_FILE = "FIND.json", "FIND.md", "FETCH.json", "DIARIO.md"
# The repositories `find` reads when no `--limit` is given. The search asks for more (`hf.search`'s own default), so that an abliterated repository that is not among the
# most downloaded is still read.
DEFAULT_LIMIT = 8
# The most that `by_card` offers, the most cards that it reads to find them, and the most repositories that it goes through from one of these to the model that it is.
MAX_ORIGINALS, MAX_CARDS, MAX_CHAIN = 5, 60, 5
# The most repositories that a find asks for beside those of its search, to know which model each of these is (`Origins`).
MAX_ASKED = 25
# How many characters longer than his words the piece of a card can be that says them (`_says`): a name can have others between them (`Muse-Glimmer-1.5`, for a `Muse 1.5`). The cards of a model have most numbers
# somewhere: of the 20 that the site gave for "Mistral 5 Nano" on 2026-12-22 all say it in 14 characters, and ten have a 6 by itself too, none of them in less than 217 with the other two words.
NAME_SPREAD = 20
GIB = 2**30
# What a file must leave free of the card for the context and the compute buffers, and of the RAM for the system and the launcher (`fit`).
CARD_HEADROOM_BYTES = 2 * GIB
RAM_HEADROOM_BYTES = 16 * GIB
# The reference of a repository is its first quantization in this order: the 8-bit class before BF16 (design of 2026-12-05, call 7), which is also the file the
# KL of the others is measured against.
REFERENCE_ORDER = ("Q8_0", "UD-Q8_K_XL", "Q8_K_XL", "BF16", "F16")

_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_PART = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_DIRECTORY_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class FindError(ValueError):
    pass


ERRORS = (FindError, hf.HfError, firemine_config.ConfigError) + campaign.ERRORS


# ------------------------------------------------------------------ the dossier

def find_root() -> str:
    """Where the finds are: `finds/` under the lab root."""
    return os.path.join(paths.lab_root(), FINDS_DIR)


def _check_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise FindError("bad find name %r: use lowercase letters and digits separated by single '-'" % (name,))
    return name


class Find:
    """The dossier of a find, with what `jobs.submit`, `jobs.wait` and `jobs.announce` ask of a campaign: `dir` (its jobs are in `jobs/`), `state["slug"]` (its name),
    `add_job` and `journal`."""

    def __init__(self, directory: str, name: str):
        self.dir = directory
        self.state = {"slug": name, "invariants": {}}

    @classmethod
    def open(cls, name: str) -> Find:
        """The find `name`: FindError when it has no `FIND.json`."""
        directory = os.path.join(find_root(), _check_name(name))
        if not os.path.isfile(os.path.join(directory, FIND_FILE)):
            raise FindError("no find %s: `scripts/overgear find %s \"<query>\"` makes it" % (name, name))
        return cls(directory, name)

    def add_job(self, job_id: str) -> None:
        """A campaign lists its jobs in `stato.json`; a find's are the files of `jobs/`, so there is nothing to list."""

    def journal(self, kind: str, text: str) -> None:
        """Append `## <ISO time> <kind>` and `text` to `DIARIO.md`, as a campaign's journal does."""
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, JOURNAL_FILE), "a", encoding="utf-8") as stream:
            stream.write("## %s %s\n%s\n" % (_now(), kind, text.rstrip("\n")))


def _read_json(path: str, what: str):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise FindError("cannot read %s %s: %s" % (what, path, getattr(error, "strerror", None) or error)) from None


# ------------------------------------------------------------------ the names

def _file_key(path: str) -> str:
    """What names one file of a repository whether or not it is split: its directory and its name without the `-00001-of-00003` of a part (`BF16/m-BF16`)."""
    directory, name = os.path.split(path)
    return os.path.join(directory, _PART.sub("", name) if _PART.search(name) else name[:-len(".gguf")])


def group(files: list) -> dict:
    """The GGUF files of a repository (`hf.files`' `[{"path", "size", "sha256"}]`; the other files are left out) as `{"quants": {quant: {"parts": [paths, the first part
    first], "size": summed bytes}}, "incomplete": [quants], "mmproj": [paths], "other": [paths]}`. The quantizations are the largest first. The parts of a split file
    (`-00001-of-00003.gguf`) are one quantization; a quantization is complete when its parts are 1 to N of one N with none twice, or one file that is not split, and
    is `incomplete` otherwise (it is not offered). A file is one file by its directory and its name without the part suffix, so two files of one repository that read
    the same word (`Model-Q4_0.gguf` and `Model-Q4_0_4_4.gguf`, or one in a sub-directory) are two: the one nearest the root keeps the plain word, the others are named
    `WORD (path of the first part)`, which `fetch` takes as the quantization. `mmproj` is every `mmproj` file, `other` every GGUF file with no quantization word in its
    name or with two different ones (`...-BF16-MXFP4.gguf`: `quantword.quant_of`)."""
    found: dict[str, dict[str, list]] = {}
    mmproj, other = [], []
    for item in files:
        name = os.path.basename(item["path"])
        if not name.lower().endswith(".gguf"):
            continue
        if "mmproj" in name.lower():
            mmproj.append(item["path"])
            continue
        quant = quantword.quant_of(name)
        if quant is None:
            other.append(item["path"])
            continue
        part = _PART.search(name)
        found.setdefault(quant, {}).setdefault(_file_key(item["path"]), []).append((int(part.group(1)) if part else None, int(part.group(2)) if part else None, item))
    quants, incomplete = {}, []
    for word, keyed in found.items():
        # the file nearest the root, then by path, keeps the plain word
        for number, (_, entries) in enumerate(sorted(keyed.items(), key=lambda pair: (pair[0].count("/"), pair[0]))):
            entries.sort(key=lambda entry: entry[0] or 0)
            quant = word if number == 0 else "%s (%s)" % (word, entries[0][2]["path"])
            if len(entries) == 1 and entries[0][0] is None:
                whole = True
            else:
                totals = {total for _, total, _ in entries}
                whole = (None not in {index for index, _, _ in entries} and len(totals) == 1
                         and sorted(index for index, _, _ in entries) == list(range(1, totals.pop() + 1)))
            if not whole:
                incomplete.append(quant)
                continue
            quants[quant] = {"parts": [item["path"] for _, _, item in entries], "size": sum(item["size"] or 0 for _, _, item in entries)}
    quants = dict(sorted(quants.items(), key=lambda pair: (-pair[1]["size"], pair[0])))
    return {"quants": quants, "incomplete": sorted(incomplete), "mmproj": sorted(mmproj), "other": sorted(other)}


def fit(size: int, vram_bytes: int, ram_bytes: int) -> str:
    """Whether a file of `size` bytes fits this machine: `card` when it fits the VRAM with 2 GiB to spare, `card+ram` when it fits the VRAM and the RAM with 16 GiB to
    spare (an engine that keeps the rest of the weights in the RAM), else `disk`: the rest of a mixture of experts is read from there for every token."""
    if size <= vram_bytes - CARD_HEADROOM_BYTES:
        return "card"
    if size <= vram_bytes + ram_bytes - RAM_HEADROOM_BYTES:
        return "card+ram"
    return "disk"


def is_abliterated(repo_id: str, tags: list, card: dict) -> bool:
    """Whether someone took the refusals out of what a repository holds: `abliterated` or `heretic` (any case) is in its id, in one of its tags or in the tags of its card, or its id has another word that publishers
    call it by, `uncensored`, `obliterated` or `heresy` (as a tag, these can say what the answers are about)."""
    found = [repo_id, *(tag for tag in tags or [] if isinstance(tag, str))]
    card_tags = (card or {}).get("tags")
    if isinstance(card_tags, list):
        found += [tag for tag in card_tags if isinstance(tag, str)]
    return any(word in text.lower() for text in found for word in ("abliterated", "heretic")) or any(word in repo_id.lower() for word in ("uncensored", "obliterated", "heresy"))


# ------------------------------------------------------------------ what a repository was made from

def _is_copy(repo: str, abliterated: bool, made: tuple) -> bool:
    """Whether a repository is the model that it was `made` from (`hf.made_from`: its id and the relation) over again: with the refusals taken out, in another format (`quantized`: what the card says or, when it says
    nothing, what the files are) or under the same name (`unsloth/Qwen3.5-4B`, which the site calls a finetune).

    None that talks is a copy of a raw model, whatever the site says: it says `quantized` of a model that its own maker publishes in fewer bits (mistralai/Ministral-3-3B-Instruct-2512, of its `-Base`), and the card
    of a file can have kept the lines of the model's own. The names tell: what it was made from has the word `base` that the repository has not, or the repository has one of `choose.TALKS` and that has none."""
    from overgear import choose  # here: choose imports this module
    own, source = set(choose.words(repo)), set(choose.words(made[0]))
    if "base" in source - own or (own & choose.TALKS and not source & choose.TALKS):
        return False
    return abliterated or made[1] == "quantized" or own == source


def _shown(ask: Callable, *arguments):
    """What a function of `hf` gives, None for a repository that the site does not show: gone, or behind an account. Any other failure is its HfError: a site that is down has not said that nobody has the model."""
    try:
        return ask(*arguments)
    except hf.HfError as error:
        if error.status not in (401, 403, 404):
            raise
    return None


class Origins:
    """Which model each repository of a search is, from what the site says that they were made from (`hf.made_from`). `listed` is the answer of `hf.search`, which says it of its own repositories; any other is asked for
    once, when it is needed, and `most` of them at most."""

    def __init__(self, listed: list, base_url: str = hf.BASE_URL, most: int = MAX_ASKED):
        self.listed, self.base_url, self.most, self.asked = listed, base_url, most, 0
        self.shown: dict[str, dict | None] = {}  # what `hf.revision` said of those that were asked for, None of one that the site does not show
        self.known = {item["id"]: (is_abliterated(item["id"], item["tags"], {}), hf.made_from(item["tags"])) for item in listed}
        self.renamed: dict[str, str] = {}  # the name that a repository has now, of those that were asked for under an older one

    def about(self, repo: str, ask: bool = False) -> tuple:
        """(whether a repository is abliterated, what it was made from), after asking for it with `ask`. One that is not known, or that the site does not show, was made from nothing and is judged by its id."""
        if ask and repo not in self.known and self.asked < self.most:
            self.asked += 1
            self.shown[repo] = _shown(hf.revision, repo, self.base_url)
            shown = self.shown[repo] or {"repo": repo, "tags": [], "card": {}}
            self.renamed[repo] = shown["repo"]
            for name in (repo, shown["repo"]):
                self.known.setdefault(name, (is_abliterated(name, shown["tags"], shown["card"]), hf.made_from(shown["tags"])))
        return self.known.get(repo) or (is_abliterated(repo, [], {}), None)

    def line(self, repo: str, ask: bool = False) -> list[str]:
        """The repository, what it was made from, and so on, as far as is known or, with `ask`, as the site says. One that comes again ends it. One that was asked for has the name that the site answered with: it can have
        been renamed, and the tags of what was made from it keep the old one."""
        line = [repo]
        while (made := self.about(line[-1], ask)[1]) and made[0] not in line:
            line.append(made[0])
        return list(dict.fromkeys(self.renamed.get(each, each) for each in line))

    def model(self, repo: str) -> str:
        """The model that a repository is: what it is a copy of (`_is_copy`), and so on to the first that is no copy. So is one that cannot be followed: it was made from nothing or from two, the site does not show it,
        or the line goes round."""
        return self._copies(repo)[-1]

    def original(self, repo: str) -> dict | None:
        """What the site shows (`hf.revision`) of the model that a repository of no search is, from one to the next over at most `MAX_CHAIN` repositories, each of which is asked for. For a model that it does not show stands
        its last copy, which can be had; None when it does not show the repository itself."""
        return next((self.shown[each] for each in reversed(self._copies(repo, MAX_CHAIN)) if self.shown.get(each)), None)

    def _copies(self, repo: str, asked: int = 0) -> list[str]:
        """The repository, what it is a copy of (`_is_copy`), and so on to the first that is no copy, or that comes again. The site is asked about the ones whose name says that they have no refusals; with `asked` about
        each, and there are so many at most."""
        line = [repo]
        while line[-1] not in line[:-1] and not (asked and len(line) > asked):
            abliterated, made = self.about(line[-1], ask=bool(asked) or is_abliterated(line[-1], [], {}))
            if not made or not _is_copy(line[-1], abliterated, made):
                break
            line.append(made[0])
        return line[:asked or None]

    def models(self, asked: str) -> list[dict]:
        """`models` of FIND.json: `[{"id", "model", "line", "abliterated", "downloads"}]`, one for each repository of the search and in its order. `line` is what the model was made from, the nearest first, as far as is
        known: the site is asked for it of each model that the user's words `asked` can mean (`choose.meant`), whether somebody took its refusals out or not. One that is then seen to be a copy itself
        (`unsloth/Qwen3.5-4B`: files are made from it too) gives its place to what it is a copy of, whose owner is the maker, and what the words can mean is looked at again, until nothing is left to ask for."""
        from overgear import choose  # here: choose imports this module
        while True:
            before = self.asked  # `found` can ask too, and what is said of a repository then belongs to those before it
            found = [{"id": item["id"], "model": line[0], "line": line[1:], "abliterated": self.about(item["id"])[0], "downloads": item["downloads"]}
                     for item in self.listed for line in [self.line(self.model(item["id"]))]]
            try:
                meant = [choose.meant(found, asked)]
            except choose.Unsettled as question:
                meant = question.names
            for model in meant:
                if any(each["model"] == model for each in found):  # an id that he typed can be of no repository of the search
                    self.line(model, ask=True)
            if self.asked == before:
                return found


def _says(text: str, words: list) -> bool:
    """Whether the text says the words (lower case) as a name: each by itself (`5` is in `Mistral-5-Nano`, and not in `1.5`, `5.1` or `95B`), and all of them together, in any order, in a piece of it that is at most
    `NAME_SPREAD` characters longer than they are.

    The ways to write a version are one: a `v` before a number says nothing (`V4.1`), and two letters or more with a number after them are two words (`qwen3.5`). In the text a number can follow the word before it, and
    no other letters: the `4` of `IQ4_XS` is no 4."""
    patterns, before = [], ""
    for word in re.sub(r"\b([a-z]{2,})(?=\d)", r"\1 ", re.sub(r"\bv(?=\d)", "", " ".join(words))).split():
        if re.fullmatch("[a-z]{2,}", word):
            before, pattern = word, word + "(?![a-z])"
        else:
            before, pattern = "", ("(?:v|%s)?" % before if word[0].isdigit() else "") + re.escape(word) + r"(?![a-z0-9]|\.\d)"
        patterns.append(r"(?<![a-z0-9])(?<!\d\.)" + pattern)
    room, last = len(" ".join(words)) + NAME_SPREAD, {}  # `last`: where each of the words was seen last
    for start, end, number in sorted((match.start(), match.end(), number) for number, pattern in enumerate(patterns) for match in re.finditer(pattern, text.lower())):
        last[number] = start
        if len(last) == len(patterns) and end - min(last.values()) <= room:
            return True
    return False


def _weights(files: list) -> int | None:
    """The bytes of the model in a listing of `hf.files`: its largest file of weights, the parts of a split one summed, in whatever digits they are numbered (many repositories have the same weights in two forms).
    None when it has none."""
    sizes: dict[str, int] = {}
    for item in files:
        if item["path"].lower().endswith((".safetensors", ".gguf")):
            whole = re.sub(r"-\d+-of-\d+(?=\.\w+$)", "", item["path"])
            sizes[whole] = sizes.get(whole, 0) + (item["size"] or 0)
    return max(sizes.values(), default=0) or None


def by_card(words: str, base_url: str = hf.BASE_URL) -> list[dict]:
    """The models that `words` can mean when no repository has them in its name (those of Mistral 5 Nano are called `NemoChonk-Nano-95B-A7B-...`): at most `MAX_ORIGINALS`, each once, the one that most cards lead to
    first, as `[{"id", "maker", "size" (the bytes of its weights), "date" (of its last change)}]`, the last two None when the site does not say.

    A repository counts when its own name or the text of its card says his words (`choose.typed`, `_says`), and stands for the model that it is (`Origins.original`). At most `MAX_CARDS` cards are read, first those that the
    site's own search of them gives (`hf.cards`), then those of the repositories with one of his words of three letters or more in their name: the longest word first, and each word with an equal share, because the
    most common one alone would take them all.

    A site that is down is an HfError, and no empty list. The search of the cards can fail alone: what the names give is then the answer. When they give nothing, its error is raised if it did not answer (no status,
    429, 500 and more); with any other status it is gone or wants an account, which no waiting mends, and the list is empty."""
    from overgear import choose  # here: choose imports this module
    wanted, failed, repos = choose.typed(words), None, {}
    if wanted:
        try:
            repos = dict.fromkeys(hf.cards(choose.model_of(words), base_url))
        except hf.HfError as error:
            if error.status is None or error.status == 429 or error.status >= 500:  # no answer: nobody has said that no card has his words
                failed = error
    asked = sorted({word for word in wanted if sum(map(str.isalpha, word)) >= 3}, key=lambda word: (-len(word), word))
    for number, word in enumerate(asked):
        share = (MAX_CARDS - len(repos)) // (len(asked) - number)
        if share > 0:
            repos.update(dict.fromkeys(item["id"] for item in hf.search(word, limit=share, gguf=False, base_url=base_url)))  # an original can have no GGUF file
    origins = Origins([], base_url, most=MAX_CARDS * MAX_CHAIN)
    found, cards = {}, collections.Counter()  # the models by their ids, and how many cards lead to each
    for repo in list(repos)[:MAX_CARDS]:
        origins.about(repo, ask=True)
        pinned = origins.shown[repo]
        if pinned is None or not _says("%s\n%s" % (repo.rpartition("/")[2], _shown(hf.card_text, repo, pinned["sha"], base_url) or ""), wanted):
            continue
        original = origins.original(repo)
        found[original["repo"]] = original
        cards[original["repo"]] += 1
    if failed and not found:
        raise failed
    return [{"id": name, "maker": name.rpartition("/")[0], "size": _weights(_shown(hf.files, name, found[name]["sha"], base_url) or []), "date": found[name]["last_modified"]}
            for name, _ in cards.most_common(MAX_ORIGINALS)]


# ------------------------------------------------------------------ find

def machine_bytes(config: dict) -> tuple:
    """(VRAM bytes of the configured GPU, RAM bytes) as the launcher reads them (`firemine.hardware.probe`): what `fit` is judged by."""
    reading = hardware.probe(rocm_path=config["rocm_path"])
    vram = (hardware.select_gpu(reading, config["gpu"]) or {}).get("vram_total_mib")
    ram = reading.get("ram_total_mib")
    if vram is None or ram is None:
        raise FindError("the VRAM of GPU %s or the RAM cannot be read from /sys and /proc: `fit` has nothing to judge by" % config["gpu"])
    return int(vram) << 20, int(ram) << 20


def _gb(size: int) -> str:
    return "%.1f" % (size / 1e9)


def report(found: dict, vram_bytes: int, ram_bytes: int) -> str:
    """FIND.md: the find in words, one table for each repository (the abliterated ones first, as `found["repos"]` is ordered)."""
    lines = ["# Find: %s" % found["query"], "",
             "Written %s, from the Hugging Face API at the commits below (a `fetch` downloads exactly these). `fit` is judged on this machine: %.1f GiB of VRAM and "
             "%.1f GiB of RAM. `card` means the file fits the VRAM with %d GiB to spare; `card+ram`, that it fits the VRAM and the RAM together with %d GiB to spare "
             "(the engines that keep the rest of the weights in the RAM); `disk`, that only the disk holds it, and a part is read from there for every token. The reference of a repository is its first quantization of %s: "
             "the file the others are measured against." % (found["written"], vram_bytes / GIB, ram_bytes / GIB, CARD_HEADROOM_BYTES // GIB,
                                                              RAM_HEADROOM_BYTES // GIB, ", ".join(REFERENCE_ORDER)), ""]
    for repo in found["repos"]:
        lines += ["## %s" % repo["id"], "",
                  "Commit `%s`; %s; %d downloads." % (repo["sha"], "abliterated" if repo["abliterated"] else "not marked abliterated", repo["downloads"]), ""]
        lines += markdown_table(["quantization", "size (GB)", "fit", "reference"],
                                         [(quant, _gb(entry["size"]), entry["fit"], "reference" if quant == repo["reference"] else "")
                                          for quant, entry in repo["quants"].items()])
        lines.append("")
        if repo["mmproj"]:
            lines += ["mmproj files (fetched only with `--mmproj`): %s" % ", ".join("`%s`" % path for path in repo["mmproj"]), ""]
        if repo["incomplete"]:
            lines += ["incomplete (a part is not published, so it is not offered): %s" % ", ".join(repo["incomplete"]), ""]
        if repo["other"]:
            lines += ["not offered (no quantization word in the name, or two different ones, so the name does not say what the file is): %s"
                      % ", ".join("`%s`" % path for path in repo["other"]), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def _listed(queries: list, base_url: str) -> list:
    """What the site's search answers for each of the names, as one listing: each repository once, the most downloaded first. Two names of the same words are one search."""
    asked, found = [], {}
    for query in queries:
        words = re.split(r"[-_\s]+", query.lower())
        if words not in asked:
            asked.append(words)
            found.update({item["id"]: item for item in hf.search(query, base_url=base_url)})
    return sorted(found.values(), key=lambda item: -item["downloads"])


def find(name: str, query: str, limit: int, config: dict, base_url: str = hf.BASE_URL, originals: bool = False, of: tuple | list = ()) -> dict:
    """Search Hugging Face for the GGUF repositories of `query`, read the first `limit` of them (first those of the model that `query` means, `choose.meant`, when the rules settle it; of these first the repositories
    whose id or tags say abliterated, then the plainest, `choose.beyond`, and of the others first the abliterated ones too; then in the API's order, most downloaded first), pin and group each one's files, and write
    `FIND.json` and `FIND.md` in the find `name`; returns the document of `FIND.json`: `{"query", "written", "originals", "listed": [ids], "models": [...], "repos": [{"id", "sha", "abliterated", "beyond", "downloads",
    "modified", "reference", "quants": {quant: {"parts", "size", "fit"}}, "mmproj", "incomplete", "other"}]}`, the abliterated repositories first, each with its `chain` too, then the most downloaded; `listed` is
    everything that the search returned (up to 50), in its order, and `models` which model each of these is (`Origins.models`).

    `of` are the ids of the models that somebody knows to be meant (a name that means one is a question again when it is the beginning of another's, as `Qwen3-4B` is). The search is then made for the name of each too, and
    the repositories of these models are read first, those of each in turn; of one that is itself a version of a model, first those that were made from it.

    With `originals` only repositories that are not abliterated: those of which the listing says it are not read, and one that says it in its card alone is dropped once the card is read. Nothing is written when a request
    fails or nothing is found. `config` is the launcher's configuration (the GPU `fit` is judged by)."""
    from overgear import choose  # here: choose imports this module
    _check_name(name)
    if limit < 1:
        raise FindError("--limit is 1 or more, got %d" % limit)
    vram, ram = machine_bytes(config)
    listed = _listed([query, *map(choose.name_of, of)], base_url)
    origins = Origins(listed, base_url)
    for asked in of or [query]:
        models = origins.models(asked)  # the last has what the site said for each
    marked, beyond = {each["id"] for each in models if each["abliterated"]}, {each["id"]: choose.beyond(origins.line(each["id"]), each["model"]) for each in models}
    place: dict[str, int] = {}  # of a repository among those of its model
    for asked in of or [query]:
        with contextlib.suppress(choose.Unsettled):  # a question for the user, which a find does not ask
            same = choose.of({"models": models, "repos": listed}, choose.meant(models, asked))
            same.sort(key=lambda item: (item["id"] not in marked, asked not in origins.line(item["id"]), beyond[item["id"]]))
            for number, item in enumerate(same):
                place[item["id"]] = min(number, place.get(item["id"], number))
    chosen = [item for item in listed if not (originals and item["id"] in marked)]
    chosen.sort(key=lambda item: (place.get(item["id"], len(listed)), item["id"] not in marked))  # each sort is stable: the API's order inside each group
    chosen, repos = chosen[:limit], []
    for item in chosen:
        pinned = hf.revision(item["id"], base_url)
        abliterated = is_abliterated(item["id"], [*item["tags"], *pinned["tags"]], pinned["card"])
        if originals and abliterated:
            continue
        grouped = group(hf.files(item["id"], pinned["sha"], base_url))
        if not (grouped["quants"] or grouped["incomplete"] or grouped["mmproj"] or grouped["other"]):
            continue  # tagged gguf, holds no GGUF file
        quants = {quant: {**entry, "fit": fit(entry["size"], vram, ram)} for quant, entry in grouped["quants"].items()}
        repos.append({"id": item["id"], "sha": pinned["sha"], "abliterated": abliterated, "beyond": beyond[item["id"]], "downloads": item["downloads"], "modified": pinned.get("last_modified"),
                      "reference": next((quant for quant in REFERENCE_ORDER if quant in quants), None), "quants": quants,
                      "mmproj": grouped["mmproj"], "incomplete": grouped["incomplete"], "other": grouped["other"]})
        if abliterated:
            repos[-1]["chain"] = [{"id": each, "abliterated": each == item["id"] or origins.about(each)[0]} for each in origins.line(item["id"])]
    if not repos:
        raise FindError("no GGUF repository found for %r on Hugging Face%s" % (query, " that is not abliterated (%d listed, %d read)" % (len(listed), len(chosen)) if originals and listed else ""))
    repos.sort(key=lambda repo: (not repo["abliterated"], -repo["downloads"]))
    found = {"query": query, "written": _now(), "originals": originals, "listed": [item["id"] for item in listed], "models": models, "repos": repos}
    directory = os.path.join(find_root(), name)
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(os.path.join(directory, FIND_FILE), found)
    fsio.write_text(os.path.join(directory, REPORT_FILE), report(found, vram, ram))
    Find(directory, name).journal("find", "query %r%s%s: %s\nfile: %s" % (query, ", of %s" % " and ".join(of) if of else "", ", originals only" if originals else "", "; ".join(repo_line(repo) for repo in repos),
                                                                          os.path.join(directory, FIND_FILE)))
    return found


def repo_line(repo: dict) -> str:
    """One line about a repository of `FIND.json`: what the command prints and the journal keeps."""
    reference = repo["quants"].get(repo["reference"])
    return "%s%s: %d downloads, %d quantizations, reference %s" % (
        repo["id"], " (abliterated)" if repo["abliterated"] else "", repo["downloads"], len(repo["quants"]),
        "%s (%s GB, fit %s)" % (repo["reference"], _gb(reference["size"]), reference["fit"]) if reference else "none")


# ------------------------------------------------------------------ fetch

def _directory(config: dict, repo: str) -> str:
    """Where the files of `repo` go: `<models_dir>/<repo name after the slash>`, FindError for a name that is not one plain directory name."""
    name = repo.split("/", 1)[-1]
    if not _DIRECTORY_NAME.fullmatch(name):
        raise FindError("%s: %r is not a directory name to download into" % (repo, name))
    return os.path.abspath(os.path.join(config["models_dir"], name))


def _local(config: dict, repo: str, path: str) -> str:
    """Where `path` of `repo` goes: `<models_dir>/<repo name after the slash>/<path>`, FindError when the path would leave that directory."""
    directory = _directory(config, repo)
    found = os.path.normpath(os.path.join(directory, path))
    if os.path.commonpath([directory, found]) != directory or found == directory:
        raise FindError("%s: the path %s of %s is outside %s" % (repo, path, repo, directory))
    return found


def quant_key(entry: dict, quant: str) -> str | None:
    """The key of `quants` in the find's `entry` of a repository that `quant` names, without regard to case (`q4_k_m`, `Q4_0 (m-Q4_0_4_4.gguf)`), None when it names none."""
    return next((key for key in entry["quants"] if key.upper() == quant.upper()), None)


def descriptor(repo: dict, quant: str, base_url: str = hf.BASE_URL) -> dict:
    """What the launcher says of a file before it is downloaded (`classify.describe`): the quantization `quant` of `repo`, a repository of `FIND.json`, from the headers of all its parts, which are read on the site at the
    commit that the find pinned (`hf.header`). The paths in it are `<repository>/<path>`, and name nothing on this disk. FindError when the repository has no such quantization or the site gives no size of a part,
    `classify.Rejection` for a file that the launcher would refuse, HfError when the site does not answer."""
    key = quant_key(repo, quant)
    if key is None:
        raise FindError("%s has no quantization %s: it lists %s" % (repo["id"], quant, ", ".join(repo["quants"])))
    sizes = {item["path"]: item["size"] for item in hf.files(repo["id"], repo["sha"], base_url)}
    parts = repo["quants"][key]["parts"]
    if not all(sizes.get(path) for path in parts):
        raise FindError("%s gives no size for every part of %s at the commit %s" % (repo["id"], key, repo["sha"]))
    try:
        return classify.describe(gguf.model_of([hf.header(repo["id"], repo["sha"], path, sizes[path], base_url) for path in parts]))
    except gguf.GgufError as error:
        raise classify.Rejection(error.code, str(error), **error.params) from error


def fetch(name: str, repo: str, quant: str, mmproj: bool, config: dict, base_url: str = hf.BASE_URL, note=print) -> list:
    """Download every part of `quant` of `repo`, as the find `name` lists them and at the commit it pinned, into `<models_dir>/<repo name after the slash>/`, each part
    through `hf.download` (it resumes a broken-off transfer by itself, and checks the file); with `mmproj` the repository's first mmproj file too. The free-space floor
    is checked once, for the bytes still missing (a part already there, whole, counts for none, a part that was interrupted for what is left of it). `FETCH.json` of the
    find records what was downloaded (the entry of the same repository and quantization is made again). Returns the local paths, the first part first and the mmproj last. FindError for a find, repository or
    quantization the find does not list, for a floor that would be passed and for a file already at a destination that is not the listed one (size, or sha256 when the
    repository lists one; it is never replaced, and nothing is created or written, whichever part it is: `hf.check_destination`); HfError for a download that fails or
    does not check."""
    dossier = Find.open(name)
    found = _read_json(os.path.join(dossier.dir, FIND_FILE), "the find")
    entry = next((item for item in found["repos"] if item["id"] == repo), None)
    if entry is None:
        raise FindError("find %s does not list %s: it lists %s" % (name, repo, ", ".join(item["id"] for item in found["repos"])))
    key = quant_key(entry, quant)
    if key is None:
        why = "not all of its parts are published (the find left it out as incomplete)" if quant.upper() in (each.upper() for each in entry["incomplete"]) \
            else "it lists %s" % ", ".join(entry["quants"])
        raise FindError("find %s: %s has no quantization %s: %s" % (name, repo, quant, why))
    quant = key
    wanted = list(entry["quants"][quant]["parts"])
    if mmproj:
        if not entry["mmproj"]:
            raise FindError("find %s: %s has no mmproj file" % (name, repo))
        wanted.append(entry["mmproj"][0])
    destinations = {path: _local(config, repo, path) for path in wanted}
    listing = {item["path"]: item for item in hf.files(repo, entry["sha"], base_url)}
    for path in wanted:
        if path not in listing:
            raise FindError("%s no longer lists %s at the commit %s the find pinned" % (repo, path, entry["sha"]))
        if listing[path]["size"] is None:
            raise FindError("%s lists no size for %s: the download could not be checked" % (repo, path))
    whole = set()  # destinations that already are the listed file: hashed once here, not downloaded and not hashed again
    for path, destination in destinations.items():
        try:
            if hf.check_destination(destination, listing[path]["size"], listing[path]["sha256"], "%s of %s at %s" % (path, repo, entry["sha"])):
                whole.add(path)
        except hf.HfError as error:  # a file there that is not the listed one: nothing is written, however many of the parts are fine
            raise FindError("cannot fetch %s %s: %s" % (repo, quant, error)) from None
    missing = 0
    for path, destination in destinations.items():
        if path in whole:
            continue
        size = listing[path]["size"]
        part = destination + ".part"
        have = os.path.getsize(part) if os.path.exists(part) else 0
        missing += size - have if have <= size else size  # a part larger than the file is started again from zero (`hf.download`)
    if missing:
        try:
            hf.free_floor_check(_directory(config, repo), missing, floor_bytes=hf.FREE_FLOOR_BYTES)
        except hf.HfError as error:
            raise FindError("cannot fetch %s %s: %s" % (repo, quant, error)) from None
    dossier.journal("fetch", "%s %s at %s: %d files, %.1f GB to download\n%s" % (repo, quant, entry["sha"], len(wanted), missing / 1e9, "\n".join(destinations.values())))
    for path, destination in destinations.items():
        item = listing[path]
        if path in whole:
            note("%s/%s: already downloaded and checked" % (repo, path))
            continue
        hf.download(repo, entry["sha"], path, item["size"], item["sha256"], destination, base_url, note)
    fetched_path = os.path.join(dossier.dir, FETCH_FILE)
    fetched = [item for item in _read_json(fetched_path, "the record") or [] if (item["repo"], item["quant"]) != (repo, quant)]
    fetched.append({"repo": repo, "sha": entry["sha"], "quant": quant,
                    "files": [{"path": path, "size": listing[path]["size"], "sha256": listing[path]["sha256"]} for path in wanted]})
    fsio.write_json(fetched_path, fetched)
    dossier.journal("fetched", "%s %s: %s" % (repo, quant, ", ".join(destinations.values())))
    return list(destinations.values())


# ------------------------------------------------------------------ commands

def _model(text: str) -> str:
    if not hf.REPOSITORY.fullmatch(text):
        raise argparse.ArgumentTypeError("%r is not the id of a model (<owner>/<name>)" % text)
    return text


def _candidate_repo(repos: list, this: dict) -> dict:
    """The repository a file to install is fetched from, given a find's `repos` (the abliterated ones first) and the repository `this` that the driver is at: an abliterated one
    (chat models here always are): `this` when it is, else the first abliterated one that offers a quantization, else `this`."""
    if this["abliterated"]:
        return this
    return next((repo for repo in repos if repo["abliterated"] and repo["quants"]), this)


def _reference_repo(repos: list, this: dict) -> dict | None:
    """The repository whose reference a file of repository `this` is scored against: for an abliterated file, the first repository that is not abliterated and has a
    reference (the original model's file, so that the KL20 measures the abliteration's own damage too), else `this` when it has a reference, else the first repository that
    has one; None when none has."""
    if this["abliterated"]:
        original = next((repo for repo in repos if repo["reference"] and not repo["abliterated"]), None)
        if original is not None:
            return original
    return this if this["reference"] else next((repo for repo in repos if repo["reference"]), None)


def _cmd_find(args) -> int:
    from overgear import board  # here: board imports choose, which imports this module
    found = find(args.name, args.query, args.limit, firemine_config.load(), base_url=args.base_url, originals=args.originals, of=args.model)
    directory = Find.open(args.name).dir
    for repo in found["repos"]:
        print(repo_line(repo))
    for line in board.told([args.query, *args.model], args.base_url):
        print(line)
    with_reference = next((repo for repo in found["repos"] if repo["reference"]), None)
    offered = next((repo for repo in found["repos"] if repo["quants"]), None)
    if with_reference is None and offered is not None:
        print("no repository lists a reference file (%s): read FIND.md and choose a quantization" % ", ".join(REFERENCE_ORDER))
    for file in (FIND_FILE, REPORT_FILE):
        print("file: %s" % os.path.join(directory, file))
    if offered is None:
        raise FindError("no repository lists a complete quantization: FIND.md says which parts are missing")
    chosen = _candidate_repo(found["repos"], offered)
    reference = _reference_repo(found["repos"], chosen)
    fetch_reference = None if reference is None else "scripts/overgear fetch %s %s %s" % (args.name, shlex.quote(reference["id"]), shlex.quote(reference["reference"]))
    if args.originals and fetch_reference:  # of an original only the reference is fetched: the zero of the duel, not the file to install
        print("next: %s" % fetch_reference)
        return 0
    print("next: scripts/overgear fetch %s %s <Y>" % (args.name, shlex.quote(chosen["id"])))  # Y is the user's quantization; `fetch` says what to fetch after it
    if fetch_reference:
        print("then the reference a duel scores it against: %s" % fetch_reference)
    return 0


def _fetched_files(name: str, config: dict) -> tuple:
    """(the find, the document of `FIND.json`; what it fetched so far): each fetched file as `{"repo", "entry" (the repository's record in FIND.json), "quant" (its key in `quants`), "path"
    (the local path of its first part), "reference" (whether it is its repository's reference quantization)}`, in the order they were fetched. A record of a file that the
    find (made again since) no longer lists is left out."""
    dossier = Find.open(name)
    found = _read_json(os.path.join(dossier.dir, FIND_FILE), "the find")
    by_id = {repo["id"]: repo for repo in found["repos"]}
    files = []
    for item in _read_json(os.path.join(dossier.dir, FETCH_FILE), "the record") or []:
        entry = by_id.get(item["repo"])
        if entry is not None and item["quant"] in entry["quants"]:
            files.append({"repo": item["repo"], "entry": entry, "quant": item["quant"], "path": _local(config, item["repo"], entry["quants"][item["quant"]]["parts"][0]),
                          "reference": item["quant"] == entry["reference"]})
    return found, files


def _pick_reference(files: list) -> dict | None:
    """The fetched file a duel scores the others against: of the files that are their repository's reference, the one of a repository that is not abliterated (the original
    model's), then the first in `REFERENCE_ORDER`, then the first fetched; None when none is a reference."""
    references = [item for item in files if item["reference"]]
    return min(references, key=lambda item: (item["entry"]["abliterated"], REFERENCE_ORDER.index(item["quant"]), files.index(item)), default=None)


def _labels(candidates: list) -> list:
    """The label of each candidate file in the `duel` command: its quantization word, with the repository's name after it when two candidates read the same word, and a number
    after that when they are of one repository."""
    words = [item["quant"].split(" ", 1)[0] for item in candidates]
    labels = [word if words.count(word) == 1 else "%s-%s" % (word, item["repo"].split("/", 1)[-1]) for word, item in zip(words, candidates)]
    return labels if len(set(labels)) == len(labels) else ["%s-%d" % (label, number) for number, label in enumerate(labels, 1)]


def _architecture(path: str) -> str | None:
    """`general.architecture` of the GGUF file at `path`, None when it cannot be read (a file that is not a GGUF, or not there)."""
    try:
        return gguf.read_file(path).metadata.get("general.architecture")
    except (OSError, gguf.GgufError):
        return None


def _next_after_fetch(name: str, repo: str, quant: str, config: dict) -> str:
    """The `next:` line of `fetch`, from everything the find has fetched (in any order, from any repository): the duel of every fetched file that is not the reference against
    the reference (`_pick_reference`), with `--engine` when the file's architecture is one that only the second llama.cpp reads (`duel.engine_option`); never the install of the
    reference, which is the zero of the scale and not what the user asked for. With the reference alone it says to fetch the quantization the user asked for (`<Y>`),
    with candidates alone to fetch the reference. Nothing fetched of a find of originals (`find --originals`) is a candidate: the files to install are another find's."""
    found, files = _fetched_files(name, config)
    repos, reference = found["repos"], _pick_reference(files)
    candidates = [item for item in files if item is not reference]
    scored = "".join(" --candidate %s=%s" % (label, shlex.quote(item["path"])) for label, item in zip(_labels(candidates), candidates))
    if found.get("originals"):
        scored = " --candidate <Y>=<the file to install, of another find>"
    if reference is not None and scored:
        return "next: scripts/overgear duel %s --reference %s%s%s" % (name, shlex.quote(reference["path"]), scored, duel.engine_option(config, _architecture(reference["path"])))
    this = next(entry for entry in repos if entry["id"] == repo)
    if reference is not None:
        return "next: scripts/overgear fetch %s %s <Y>" % (name, shlex.quote(_candidate_repo(repos, this)["id"]))
    wanted = _reference_repo(repos, this)
    if wanted is None:
        return "no repository of find %s lists a reference file (%s): a duel has nothing to score the file against; read FIND.md and fetch the original model's file by hand" % (
            name, ", ".join(REFERENCE_ORDER))
    return "next: scripts/overgear fetch %s %s %s" % (name, shlex.quote(wanted["id"]), shlex.quote(wanted["reference"]))


def _cmd_fetch(args) -> int:
    campaign.refuse_under_executor("fetch")  # the first line: a download of gigabytes is the user's decision, and the executor may not make it
    config = firemine_config.load()
    fetched = fetch(args.name, args.repo, args.quant, args.mmproj, config, base_url=args.base_url, note=_say)
    for path in fetched:
        print("file: %s" % path)
    print(_next_after_fetch(args.name, args.repo, args.quant, config))
    return 0


def register(subparsers) -> None:
    find_ = cli.add_command(subparsers, "find", "list the GGUF files published on Hugging Face for a model's name, abliterated repositories first, and what fits this machine",
                            cli.guarded(_cmd_find, ERRORS))
    find_.add_argument("name", help="the find's name: its directory under finds/ in the lab")
    find_.add_argument("query", help="the model's name, as Hugging Face's search takes it")
    find_.add_argument("--limit", type=_positive, default=DEFAULT_LIMIT, metavar="N", help="the repositories read (default %(default)d)")
    find_.add_argument("--originals", action="store_true", help="only the repositories that are not abliterated: the original model's file, which a duel scores the others against")
    find_.add_argument("--model", type=_model, action="append", default=[], metavar="ID", help="the id of the model that is meant (<owner>/<name>), when it is known: its own name is searched for too, and its "
                       "repositories are read first (repeat it for more than one)")
    find_.add_argument("--base-url", type=hf.base_url, default=hf.BASE_URL, help=argparse.SUPPRESS)  # a server on loopback, for the tests

    fetch_ = cli.add_command(subparsers, "fetch", "download one quantization of a repository a find lists, at the commit the find pinned, with its sha256 checked and "
                             "resuming a broken-off transfer by itself", cli.guarded(_cmd_fetch, ERRORS))
    fetch_.add_argument("name", help="the find that lists the repository")
    fetch_.add_argument("repo", help="the repository, as FIND.md names it (owner/name)")
    fetch_.add_argument("quant", help="the quantization, as FIND.md names it (Q8_0, UD-Q8_K_XL, Q4_K_M, ...)")
    fetch_.add_argument("--mmproj", action="store_true", help="also download the repository's mmproj file (the vision projector)")
    fetch_.add_argument("--base-url", type=hf.base_url, default=hf.BASE_URL, help=argparse.SUPPRESS)

"""`choose`: what the driver of a campaign decides by the written rules, as pure functions: the records in, the choice and its reason out.

No function here reads a file, asks the network, starts anything or changes what it is given, and none makes a verdict: the words of RESULT.json and SCREEN.json and the intervals of DUEL.json are read as the
commands that measured wrote them, and `stats.decision_problem` says whether they keep a change. A word is read without what follows ` (`.

Each choice comes with its reason, the last thing that the function returns (the key `says` of a step of `confirm_steps`): an Italian sentence with the figures that decided, because it goes to the user (the text
of a `decide`, PIANO.md, the report of an upgrade). What the rules do not settle is `Unsettled`: a question for him, `question` (one of `QUESTIONS`) and `figures`, the sentence that says what was found. The
command that answers a question is the caller's.

In the order of a campaign:

- the model: `meant` is the model that the user's words mean, and `nearest` the one that the name of a file does, from what the site says that each repository of a find is (`overgear.find.Origins`); `of` are the
  repositories that are a model, `beyond` tells the plain ones among them from what was trained from it, and `reference` is the file of its original that a duel scores the others against;
- the files: `files` are those of a find, `models` the ones that are the model; `contexts` are the contexts to try, `candidates` the context and the files to fetch, with `scaled` for the question whether a file
  that is not here fits and `from_disk` for the speed of one that the memory does not hold; `drafter` is the drafter of a model that has no head of its own, `file_of` the order of the files after their duel;
- the speed: `baseline_winner` is the engine of a baseline, `survivors` the changes that a screen keeps, `confirm_steps` the arms to confirm with them, `kept` what a confirmation says of its arm.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import re
import statistics
from collections.abc import Callable

from firemine import dflash2
from overgear import arms, changes, find, hf, knobs, ncnumerics, screen as screens, stats
from overgear.drafters import DraftersError, base_name

# The contexts that files are looked for at when the user names none: the longest that a campaign is made at, and the shortest that is taken without asking him.
CONTEXT_MAX, CONTEXT_FLOOR = 1048576, 524288
# A file of fewer bits is a candidate only when none of so many fits at any of the contexts (4 bits at 524,288 tokens go before 2 bits at 1,048,576), however large it is, and a drafter of fewer is never fetched.
MIN_BITS = 4
MAX_CANDIDATES, MAX_PER_REPO = 3, 2
MAX_MEANT = 5  # the most models that a question offers for his words
QUESTIONS = ("name", "abliterated", "quant", "context", "disk", "kl", "refusals", "engine", "steps", "baseline", "contradiction", "numerics", "busy")

_VERSION = re.compile(r"(?<!\S)v(?=\d)")  # the `v` of `v1.1`
_NUMBERED = re.compile(r"(?<!\S)([a-z]{2,})(?=\d+(?:\.\d+)*(?!\S))")  # the letters of `qwen3.5`
_NUMBER = re.compile(r"\d+(?:\.\d+)*")
TALKS = frozenset(("it", "instruct", "chat"))  # what the name of a model that was taught to talk has more than that of the raw one
_MADE = frozenset(("mtp", "qat", "ud"))  # words of a repository that say how its files were made, beside those that `words` leaves out: the head that drafts is in them, and the two ways to lose less
_DRAFTER = re.compile(r"(?<![a-z])(?:dflash|dspark|eagle|draft)", re.IGNORECASE)
_LAUNCHERS = re.compile(r"(?<![a-z])(?:dflash|dspark)", re.IGNORECASE)  # of those, the ones that the launcher may find to be of a kind that it starts (`firemine.dflash2.KINDS`): the header says
_NAMES = 10  # how many names a question lists


class Unsettled(ValueError):
    """What the rules do not settle: a question for the user. `question` is one of `QUESTIONS`, `figures` the sentence that says what was found, `names` the models that answer a `name`, each once: X can be any
    of them. A name with a `/` is the id of a repository."""

    def __init__(self, question: str, figures: str, names=()):
        super().__init__(figures)
        self.question, self.figures, self.names = question, figures, [name for name in dict.fromkeys(names) if name]


# ------------------------------------------------------------------ the sentences

def _number(value: float, digits: int = 0, sign: str = "") -> str:
    """A number as the user reads it: `1.048.576`, `17,9`, `+4,4`."""
    return f"{value:{sign},.{digits}f}".translate(str.maketrans(",.", ".,"))


def _gb(size: int) -> str:
    return _number(size / 1e9, 1) + " GB"


def _percent(gain: float) -> str:
    return _number(gain, 1, "+") + " %"


def _and(parts: list) -> str:
    return " e ".join(filter(None, (", ".join(parts[:-1]), *parts[-1:])))


def _some(names) -> str:
    """The first `_NAMES` of some names, each once, and how many more there are."""
    names = [name for name in dict.fromkeys(names) if name]
    more = len(names) - _NAMES
    return _and([*names[:_NAMES], "altri %d" % more] if more > 1 else names)


def _of(item: dict) -> str:
    """A file of `files` in words: `Q4_K_M di owner/repository (16,9 GB)`."""
    return "%s di %s (%s)" % (_word(item["quant"]), item["repo"], _gb(item["size"]))


# ------------------------------------------------------------------ the model

def model_of(name: str) -> str:
    """The model that a repository, a file or the user names, as a search of it is written: what follows the last `/`, without the quantization, the shard suffix and the words that say how a file was
    made (`drafters.base_name`: GGUF, heretic, abliterated, ...); "" when nothing else is in it. Without the owner of the repository: a search with his name finds what he published."""
    try:
        return base_name(name.rsplit("/", 1)[-1])
    except DraftersError:
        return ""


def name_of(model: str) -> str:
    """The name of the model with the id `model`, as it is said and searched for: `model_of`, and what follows the `/` when that says nothing."""
    return model_of(model) or model.split("/", 1)[-1]


def typed(name: str) -> list[str]:
    """The words of the model that `name` names (`model_of`) as they are written there, lower case, split at `-`, `_` and spaces and not at `.`: `["muse", "glimmer", "1.5", "30b"]`."""
    return [word for word in re.split(r"[-_\s]+", model_of(name).lower()) if word]


def words(name: str) -> list[str]:
    """The words of `typed` that two names are compared by: what publishers write in two ways is written in one. A version has no `v` (`v1.1` is `1.1`), and two letters or more with a number after them are two words
    (`qwen3.5`, `gemma4`; `e4b`, `a3b`, `30b` and `m3` are one)."""
    return _NUMBERED.sub(r"\1 ", _VERSION.sub("", " ".join(typed(name)))).split()


@dataclasses.dataclass
class _Meaning:
    """A model that the user's words can mean, from the repositories of a find that are it."""
    id: str
    name: frozenset  # the words of its name
    beyond: frozenset  # the words more than his of its name or, when that has not all of his, of the repository's name that has the fewest
    count: int  # how many repositories are it
    downloads: int
    free: bool  # whether one of them has no refusals
    weak: bool  # whether it is itself without refusals: what it was made from, nobody says
    line: set  # the names, as words, of what it was made from


def _meanings(models: list, wanted: frozenset) -> list[_Meaning]:
    """The models of `models` (`meant`) that have all the words `wanted` in their name, or in that of a repository that is one of them. Two ids of the same words are one model: a publisher's copy is its original."""
    named: dict[frozenset, list] = {}
    for each in models:
        name = frozenset(words(each["model"]))
        if wanted and (wanted <= name or wanted <= frozenset(words(each["id"]))):
            named.setdefault(name, []).append(each)
    freed, found = {each["id"] for each in models if each["abliterated"]}, []
    for name, repos in named.items():
        ids = [each for each, _ in collections.Counter(each["model"] for each in repos).most_common()]
        originals = [each for each in ids if each not in freed and not find.is_abliterated(each, [], {})]
        beyond = name - wanted if wanted <= name else min((frozenset(words(each["id"])) - wanted for each in repos), key=len)
        found.append(_Meaning((originals or ids)[0], name, beyond, len(repos), sum(each["downloads"] for each in repos), any(each["abliterated"] for each in repos), not originals,
                              {frozenset(words(each)) for repo in repos for each in repo["line"]}))
    return found


def _own(found: list) -> list:
    """Of some models (`_meanings`) those that were not made from another of them, as their names tell. A `base` is what another was made from. Of two of which one has all the words of the other, the longer was made
    from it, unless it only adds numbers (another version, a date) and the words of a model that talks (`TALKS`); when it adds nothing but these, the shorter is the raw model."""
    found = [each for each in found if "base" not in each.beyond] or found

    def goes(one: _Meaning, other: _Meaning) -> bool:
        if one.beyond > other.beyond:
            return any(word not in TALKS and not _NUMBER.fullmatch(word) for word in one.beyond - other.beyond)
        return one.beyond < other.beyond and other.beyond - one.beyond <= TALKS

    return [each for each in found if not any(goes(each, other) for other in found)]


def meant(models: list, asked: str) -> str:
    """The id of the model that the user's words `asked` mean. `models` is what a find says that each repository is (`overgear.find.Origins`): `[{"id", "model", "line", "abliterated", "downloads"}]`. An id
    (`owner/name`) is the model of that repository or, of one that the find has not, the id itself.

    Words can mean the models that have all of them in their name, and those that a repository with all of them in its name is. Of these

    - one that is itself without refusals goes when there is another: it is a stranger's upload that says of no original;
    - those of which someone published a version without refusals go before the others, which are all there is when nobody did;
    - of them one that fewer repositories are than a fifth of the most common goes, and so does what was made from another (`_own`);
    - beside these stands one that has no version without refusals when his words can be its name just as well: it has not all the words of one of them, none of them was made from it, and it is as common as that or
      nearer to his words than every one of them.

    `Unsettled("name")` when more than one is left: the most common first, at most `MAX_MEANT`, and last those that have no version without refusals. So too when the one that is left does not have his words in its
    name (a nickname, as Mistral 5 Nano is of `NemoChonk-Nano-95B-A7B-Preview`): it is the site that says it and not he. Then `names` are that model and a repository of the name with his words that most have. With
    no names when nothing has his words."""
    named = asked.strip().lower()
    if hf.REPOSITORY.fullmatch(named):
        return next((each["model"] for key in ("id", "model") for each in models if each[key].lower() == named), asked.strip())
    wanted = frozenset(words(asked))
    found = _meanings(models, wanted)
    if not found:
        raise Unsettled("name", "Nessun repository ha nel nome tutte le parole di «%s». Trovati: %s." % (asked, _some(each["model"] for each in models) or "nessuno"))
    found = [each for each in found if not each.weak] or found
    first, second = [each for each in found if each.free], [each for each in found if not each.free]
    most = max(each.count for each in first or second)
    won, beside = _own([each for each in first or second if each.count * 5 >= most]), []
    if first:
        most, nearest, line = max(each.count for each in won), min(len(each.beyond) for each in won), set().union(*(each.line for each in won))
        beside = [each for each in _own(second) if (each.count * 5 >= most or len(each.beyond) < nearest) and each.name not in line and not any(one.beyond <= each.beyond for one in won)]
    left = [each for group in (won, beside) for each in sorted(group, key=lambda each: (-each.count, -each.downloads))][:MAX_MEANT]
    if len(left) > 1:
        refusing = _and([each.id for each in left if not each.free])
        raise Unsettled("name", "«%s» può essere più di un modello: %s.%s" % (asked, _and([each.id for each in left]), " Di %s non c'è nessuna versione senza rifiuti." % refusing if refusing else ""),
                        [each.id for each in left])
    if wanted <= left[0].name:
        return left[0].id
    called = collections.Counter(name for name in (frozenset(words(each["id"])) for each in models) if wanted <= name).most_common(1)[0][0]
    repo = max((each for each in models if frozenset(words(each["id"])) == called), key=lambda each: (each["abliterated"], each["downloads"]))
    raise Unsettled("name", "Nessun modello si chiama «%s»: per il sito i repository con questo nome, come %s, vengono da %s." % (asked, repo["id"], left[0].id), [left[0].id, repo["id"]])


def nearest(models: list, name: str) -> str | None:
    """The id of the model that the name of a file means (`models` as `meant` has them): of those that can be called so, the one whose name has the fewest words more, then the most common. The file is of one model and its
    name is all there, so nobody is asked. None when no repository has all of its words."""
    found = min(_meanings(models, frozenset(words(name))), key=lambda each: (each.weak, len(each.beyond), -each.count, -each.downloads), default=None)
    return found and found.id


def of(found: dict, model: str) -> list:
    """The repositories that a find read (`repos` of FIND.json, `found`) which are the model `model` (`meant`), in its order. Two ids of the same words are one model: a publisher's copy of an original
    (`unsloth/Qwen3-4B`) is that original."""
    name = set(words(model))
    same = {each["id"] for each in found["models"] if set(words(each["model"])) == name}
    return [repo for repo in found["repos"] if repo["id"] in same]


def beyond(line: list, model: str) -> int:
    """How many words the name of a repository has that are not of `model`, the id of the model that it is; `line` are its own id and those that it was made from. The site takes a model that somebody trained for a copy of
    the one before when its card says no more, and its name is what tells it from the plain files (`Llama3.3-8B-Instruct-Thinking-Claude-4.5-Opus-High-Reasoning-GGUF`, which is most downloaded of all that are
    `Llama-3.3-8B-Instruct`). No such word is a number (a version, a date), one that says how the files were made (`_MADE`) or that they refuse nothing, and the name of who published one of `line` or the model
    (`bartowski/allura-forge_Llama-3.3-8B-Instruct-GGUF`)."""
    owners = {word for each in (*line, model) for word in re.split(r"[-_.\s]+", each.split("/", 1)[0].lower())}
    return sum(not (word in _MADE or word in owners or _NUMBER.fullmatch(word) or find.is_abliterated(word, [], {})) for word in set(words(line[0])).difference(words(model)))


def _place(item: dict) -> str:
    """What tells a file of `files` from every other: `<repository>/<path of its first part>`. Two publishers can have one path on this disk: `fetch` leaves the owner of a repository out."""
    return "%s/%s" % (item["repo"], item["path"])


def reference(found: dict, model: str, on_disk: set) -> tuple[list, str]:
    """The original's file that a duel scores the files of the model `model` (its id) against: `[(repository, quantization)]` in the order to try them. Of the repositories of a find that are that model (`of`), those that
    are not abliterated and hold a file of it, each with the first quantization of `find.REFERENCE_ORDER` that this machine holds (`fit` is not `disk`: a duel reads a file larger than the memory from the disk, again and
    again), the plainest first (`beyond`), then the ones whose file is on the disk, then the most downloaded; when none of them has one, the largest file of each that the machine holds, the plainest first, then the largest.

    It is a list because the first can be refused: `fetch` replaces no file, and two publishers can have one local path. `on_disk` holds the files that are here as `<repository>/<path of the first part>`: which
    publisher's a local file is, its size and sha256 say, and the caller reads them. `Unsettled("name")` when no original is among the repositories, `Unsettled("kl")` when no file of one fits."""
    originals = {repo["id"]: repo for repo in of(found, model) if not repo["abliterated"] and models([repo])}
    if not originals:
        raise Unsettled("name", "Dell'originale di %s non c'è nessun file GGUF fra i repository trovati: %s." % (model_of(model), _some(repo["id"] for repo in found["repos"]) or "nessuno"))
    held = {name: [item for item in models([repo]) if item["fit"] != "disk"] for name, repo in originals.items()}
    best = [next((item for word in find.REFERENCE_ORDER for item in items if _word(item["quant"]) == word), None) for items in held.values()]
    tried = sorted((item for item in best if item), key=lambda item: (item["beyond"], _place(item) not in on_disk, -item["downloads"]))
    if tried:
        says = "Il duello misura contro l'originale, "
    else:
        tried = sorted((max(items, key=lambda item: item["size"]) for items in held.values() if items), key=lambda item: (item["beyond"], -item["size"]))
        says = "Nessun file da 8 o 16 bit dell'originale sta in memoria: il duello misura contro il più grande che ci sta, "
    if not tried:
        smallest = min(models(list(originals.values())), key=lambda item: item["size"])
        raise Unsettled("kl", "Nessun file dell'originale sta in memoria, nemmeno il più piccolo, %s: non c'è niente contro cui misurare gli altri." % _of(smallest))
    each = ["%s, %s download%s" % (_of(item), _number(item["downloads"]), ", già sul disco" if _place(item) in on_disk else "") for item in tried]
    return [(originals[item["repo"]], item["quant"]) for item in tried], says + "; se non si può, ".join(each) + "."


# ------------------------------------------------------------------ the files

def contexts(trained: int | None, asked: int | None) -> list[int]:
    """The contexts to try, the longest first: the user's alone when he names one; else the one that the model was trained for, at most `CONTEXT_MAX`, and `CONTEXT_FLOOR` when that is longer. `CONTEXT_FLOOR` alone
    for a header that names none."""
    if asked:
        return [asked]
    longest = min(trained or CONTEXT_FLOOR, CONTEXT_MAX)
    return [longest, CONTEXT_FLOOR] if longest > CONTEXT_FLOOR else [longest]


def scaled(descriptor: dict, size: int) -> dict:
    """The descriptor of the reference (`firemine.classify`) with its byte counts in the ratio of `size` to its own files, to ask the matrix about a file that is not here: the tensors have as many elements in every
    file of a model. It chooses what to download and nothing else: the types of the layers are the reference's, and `intake` judges the file itself."""
    ratio = size / descriptor["bytes"]["files"]

    def of(value):
        if isinstance(value, dict):
            return {key: count if key.endswith("_elements") else of(count) for key, count in value.items()}
        if isinstance(value, list):
            return [of(count) for count in value]
        return None if value is None else round(value * ratio)

    quant = descriptor["quant"]
    return {**descriptor, "bytes": of(descriptor["bytes"]), "quant": {**quant, "formats": of(quant["formats"]), "dense_formats": of(quant["dense_formats"])},
            "mtp_head_row_bytes": of(descriptor["mtp_head_row_bytes"])}


def from_disk(experts_bytes: int, used: int, count: int, vram_bytes: int, ram_bytes: int) -> float:
    """How many tokens a second to expect of a mixture of experts that this machine's memory does not hold. For each token it uses `used` of its `count` experts, and of those that are beyond the card and the RAM less
    `find.RAM_HEADROOM_BYTES` it reads that share from the disk. One measured model is behind the figures: DeepSeek-V4.1-Flash on the SATA disk of this machine, 107.3 GiB of experts, 6 of 384 used, 5 tokens a
    second, and 13.2 when nothing was read. So it is an estimate for a question to the user, and no choice rests on it."""
    beyond = max((experts_bytes - (vram_bytes + ram_bytes - find.RAM_HEADROOM_BYTES)) / find.GIB, 0.01)
    return min(13.0, 3.1 / (beyond * used / count))


def is_drafter(path: str) -> bool:
    """Whether the path of a GGUF file says that it is a drafter: `dflash`, `dspark`, `eagle` or `draft`, any case, at the beginning of a word (`NeuralBeagle` is a model)."""
    return bool(_DRAFTER.search(path))


def bits(quant: str) -> int:
    """The bits of a quantization's word: 4 for `Q4_K_M` and `MXFP4`, 1 for `UD-IQ1_S`, 16 for `BF16`."""
    return int(re.search(r"\d+", quant).group())


def _word(quant: str) -> str:
    """The quantization's word of a key of `quants` in FIND.json, which is `WORD (path)` for the second file of a word in a repository."""
    return quant.split(" ", 1)[0]


def files(repos: list) -> list[dict]:
    """Every quantization of the repositories of a find as one file, drafters among them: `{"repo", "abliterated", "beyond", "downloads", "quant", "path" (of its first part), "size", "fit"}`."""
    return [{"repo": repo["id"], "abliterated": repo["abliterated"], "beyond": repo["beyond"], "downloads": repo["downloads"], "quant": quant, "path": entry["parts"][0], "size": entry["size"], "fit": entry["fit"]}
            for repo in repos for quant, entry in repo["quants"].items()]


def models(repos: list) -> list[dict]:
    """The `files` that are the model: no drafter, and one for each quantization's word of a repository, the first by the rule of `find.group` (the nearest the root, then by path). The keys of a find do not say which
    is which: they give the plain word to `dflash-...`, which comes before a lower-case model file, and so can its `reference`."""
    first: dict[tuple, dict] = {}
    for item in sorted(files(repos), key=lambda item: (item["path"].count("/"), find._file_key(item["path"]))):
        if not is_drafter(item["path"]):
            first.setdefault((item["repo"], _word(item["quant"])), item)
    return list(first.values())


def drafter(files: list) -> tuple[dict | None, str]:
    """The drafter to fetch for a model that has no MTP head and no drafter on the disk, None when none is published: of `files` (`{"repo", "abliterated", "quant", "path", "size"}`, those of the repositories
    of the model and of its original (`of`): the drafter of another size of the family does not fit) a DFlash or a DSpark one of `MIN_BITS` or more, in one part and at the root of its repository, where the launcher looks once it is
    fetched (beside the model, in `models_dir` and in the folders directly inside). The originals' go first, then the smallest. A file whose name says no quantization (`quant` None) is one that `fetch` cannot name.
    It is fetched before `candidates` are chosen: the launcher counts a drafter in the room for the context only when its file is on the disk, and a file chosen without it may not start at that context once it is
    there."""
    named = [item for item in files if _LAUNCHERS.search(item["path"]) and item["quant"] and bits(item["quant"]) >= MIN_BITS]
    found = min((item for item in named if "/" not in item["path"] and not find._PART.search(item["path"])), key=lambda item: (item["abliterated"], item["size"]), default=None)
    if found is None:
        return None, "Nessun repository ha un drafter DFlash o DSpark da %d bit in su che il launcher possa trovare: il modello scrive senza bozze." % MIN_BITS
    return found, "Per le bozze %s: il drafter DFlash o DSpark più piccolo da %d bit in su%s." % (_of(found), MIN_BITS, "" if found["abliterated"] else ", fra quelli dell'originale")


def candidates(repos: list, quant: str | None, contexts: list, fits: Callable[[int, int], bool], room: int, abliterated: bool = True, *, dense: bool,
               on_disk: set | frozenset = frozenset()) -> tuple[int, list, str]:
    """(the context, the files to fetch and score, the reason) of the model whose repositories are `repos` (`of`): the first of `contexts` at which a file of `MIN_BITS` or more fits, else the first at which
    any does, and of the files that it was chosen for those of the plainest repositories (`beyond`), then the largest, then the most downloaded, at most `MAX_CANDIDATES` and `MAX_PER_REPO` of one repository. Where files
    of `MIN_BITS` or more fit, one of fewer is not among them even when it is larger: the shorter context may have been taken for their sake.

    `quant` is the user's quantization, the only one looked at, None when he names none. `fits(size, context)` is the launcher's own answer for a file of so many bytes (`scaled`); a file that the find says this
    machine does not hold (`fit` is `disk`) is not asked about, and of a model that is `dense` only what the card holds is. `abliterated` False, after the user's words, takes the files of every repository. `room` is the
    free space of the disk that the models are on: files are dropped from the end until what is downloaded leaves `hf.FREE_FLOOR_BYTES`, and the ones that are here (`on_disk`, as `reference` has it) take none.

    `Unsettled`: `abliterated` when no repository is, `quant` when none publishes that one, `context` when nothing fits at the last context, `disk` when there is room for none."""
    name = model_of(repos[0]["id"])
    found = [item for item in models(repos) if item["abliterated"] or not abliterated]
    if not found:
        raise Unsettled("abliterated", "Fra i repository di nome %s nessuno ha un file GGUF abliterated: %s." % (name, _some(repo["id"] for repo in repos)))
    asked = [item for item in found if quant is None or _word(item["quant"]).upper() == quant.upper()]
    if not asked:
        published = dict.fromkeys(_word(item["quant"]) for item in sorted(found, key=lambda item: -item["size"]))
        raise Unsettled("quant", "Nessuno pubblica %s%s in %s: ci sono %s." % (name, " abliterated" if abliterated else "", quant, _and(list(published))))
    held = [item for item in asked if item["fit"] == "card" or item["fit"] == "card+ram" and not dense]
    at = {context: [item for item in held if fits(item["size"], context)] for context in contexts}
    least, chosen = next(((least, context) for least in (MIN_BITS, 0) for context in contexts if any(bits(item["quant"]) >= least for item in at[context])), (0, None))
    of_quant, enough = " in %s" % quant if quant else "", " da %d bit in su" % MIN_BITS
    if chosen is None:
        raise Unsettled("context", "Con un contesto di %s token non ci sta nessun file%s di %s: il più piccolo è %s." % (
            _number(contexts[-1]), of_quant, name, _of(min(asked, key=lambda item: item["size"]))))
    taken, of_repo = [], collections.Counter()
    for item in sorted((item for item in at[chosen] if bits(item["quant"]) >= least), key=lambda item: (item["beyond"], -item["size"], -item["downloads"])):
        if len(taken) < MAX_CANDIDATES and of_repo[item["repo"]] < MAX_PER_REPO:
            taken.append(item)
            of_repo[item["repo"]] += 1
    dropped = []
    while missing := [item for item in taken if _place(item) not in on_disk]:
        if room - sum(item["size"] for item in missing) >= hf.FREE_FLOOR_BYTES:
            break
        dropped.append(missing[-1])
        taken.remove(missing[-1])
    if not taken:
        raise Unsettled("disk", "Sul disco non c'è posto per %s: ne sono liberi %s, e %s devono restarlo." % (_of(dropped[-1]), _gb(room), _gb(hf.FREE_FLOOR_BYTES)))
    longer = _and([_number(context) for context in contexts[:contexts.index(chosen)]])
    return chosen, taken, "Contesto di %s token%s%s; da provare: %s.%s" % (
        _number(chosen), " (a %s non ci sta nessun file%s)" % (longer, of_quant or (enough if least else "")) if longer else "",
        "" if least or quant else "; nessun file%s ci sta, a nessun contesto" % enough, _and([_of(item) for item in taken]),
        " Per il posto sul disco resta fuori: %s." % _and([_of(item) for item in dropped]) if dropped else "")


def _interval(pairs: dict, one: str, other: str) -> tuple | None:
    """The interval of the KL20 of `one` less that of `other`, whichever way round the duel wrote the pair; None when it made none."""
    if "%s vs %s" % (one, other) in pairs:
        pair = pairs["%s vs %s" % (one, other)]
        return pair["low"], pair["high"]
    pair = pairs.get("%s vs %s" % (other, one))
    return (-pair["high"], -pair["low"]) if pair else None


def file_of(duel: dict, fits: dict) -> tuple[list, str]:
    """The labels of a duel's candidates in the order to install them, those that `fits` says (`{label: whether it fits at the campaign's context}`): the one with the lowest KL20 over all positions, or, when the
    interval of its difference from smaller files holds 0 (or the duel made no such pair), the smallest of those: a difference that was not measured is no reason to take the larger file. Then the same for the
    rest. The KL20 of the answers alone is said and decides nothing: the pairs are over all positions.

    `Unsettled("kl")` for a duel of a model that always thinks in which no candidate has an answer scored (`quality` passes no file of it), `Unsettled("context")` when no candidate fits."""
    scored, left = duel["candidates"], [label for label in duel["candidates"] if fits.get(label)]
    if duel["thinking"]["mode"] == "forced" and not any(entry["answer"] for entry in scored.values()):
        # `thought_prompts` 0: no text began with the opening marker, because the chat template writes it in the prompt, and the duel cut each at the length of an answer
        why = "ogni volta ha smesso di scrivere prima della risposta" if duel["thinking"]["thought_prompts"] else "il suo testo è stato tagliato mentre stava ancora ragionando, prima della risposta"
        raise Unsettled("kl", "Il duello non ha misurato nessuna risposta di %s: il modello pensa sempre, e %s." % (_and(list(scored)), why))
    out = [label for label in scored if label not in left]
    if not left:
        smallest = min(scored, key=lambda label: scored[label]["size"])
        raise Unsettled("context", "Nessun file del duello ci sta: il più piccolo è %s (%s)." % (smallest, _gb(scored[smallest]["size"])))
    order, says = [], []
    while left:
        best = min(left, key=lambda label: scored[label]["all"]["mean"])
        alike = {label: _interval(duel["pairs"], best, label) for label in left if scored[label]["size"] < scored[best]["size"]}
        alike = {label: found for label, found in alike.items() if found is None or found[0] <= 0 <= found[1]}
        first = min(alike, key=lambda label: scored[label]["size"], default=best)
        why = "" if first == best else ", più piccolo di %s e il duello non misura una differenza%s" % (
            best, " (da %s a %s)" % tuple(_number(value, 4) for value in alike[first]) if alike[first] else "")
        order.append(first)
        left.remove(first)
        says.append("%s (%s, KL20 %s%s%s)" % (first, _gb(scored[first]["size"]), _number(scored[first]["all"]["mean"], 4),
                                              "; %s sulle risposte" % _number(scored[first]["answer"]["mean"], 4) if scored[first]["answer"] else "", why))
    return order, "Il file: %s.%s" % ("; poi ".join(says), " Non ci sta: %s." % _and(out) if out else "")


# ------------------------------------------------------------------ the speed

_AWAY = "nella RAM invece che sulla scheda, dove c'era posto"  # where the memory of an arm was that `seriesresult.off_card_arms` names
SAMPLED = "-sampled"  # the end of the name of a baseline's arm that ran with the model card's sampling: the same engine as the arm beside it (`phases.baseline`)
_VERDICTS = {stats.FASTER: "più veloce", stats.SLOWER: "più lento", stats.NO_DIFFERENCE: "nessuna differenza misurata"}


def _verdicts(words_: dict) -> dict:
    """The words of the cells of one comparison without what follows ` (`: `slower (...)` is no `slower` for `stats.decision_problem`."""
    return {cell: word.split(" (", 1)[0] for cell, word in words_.items()}


def _unjudged(verdicts: dict) -> bool:
    """Whether `u2` or `u5`, which a change is kept for, was compared and not evaluated."""
    return any(cell in verdicts and verdicts[cell] not in _VERDICTS for cell in stats.PRIMARY_WORKLOADS)


def baseline_winner(result: dict) -> tuple[str, str | None, str]:
    """(the winner, its challenger or None, the reason) of a baseline's RESULT.json: the arm with the highest geometric mean of the medians of `u2` and `u5` among those that neither failed nor were disturbed or off a card
    with room for them (`seriesresult.off_card_arms`), the faster reader of the long prompt when two are equal; and the fastest of these others that read faster than it, which is measured against it before the engine is chosen:
    left out in silence it would crown the slower engine. When every arm that is left was off the card the fastest of them wins, and the reason says it: the same start does the same until a person corrects the engine, and
    a model that runs is not refused for that. `Unsettled("baseline")` when each arm failed or was disturbed."""
    speeds, out = {}, []
    for name, arm in result["arms"].items():
        if name.endswith(SAMPLED):
            continue
        medians = [(arm["summary"].get(cell) or {}).get("median") for cell in stats.PRIMARY_WORKLOADS]
        if arms.repeats_itself(arm["failed"]):
            out.append("%s ha risposto a tutto ma ripete le stesse parole senza fine, quindi la sua velocità non vale" % name)
        elif arm["failed"] or not all(medians):
            out.append("%s non è arrivato in fondo (%s)" % (name, arm["failed"] or "senza la misura di u2 e u5"))
        else:
            speeds[name] = statistics.geometric_mean(medians)
    quiet = [name for name in speeds if not result["arms"][name]["disturbed"]]
    away = [name for name in quiet if result["arms"][name].get("off_card")]
    clean = [name for name in quiet if name not in away] or away
    out += ["%s, %s tok/s, è stato misurato con la macchina occupata" % (name, _number(speeds[name], 2)) for name in speeds if name not in quiet]
    out += ["%s, %s tok/s, aveva una parte della memoria %s" % (name, _number(speeds[name], 2), _AWAY) for name in away if name not in clean]
    if not clean:
        raise Unsettled("baseline", "Nessun motore è stato misurato per bene: %s." % _and(out))
    winner = max(clean, key=lambda name: (speeds[name], (result["arms"][name]["prompt_reading"].get(screens.LONG_PROMPT) or {}).get("median") or 0))
    challenger = max((name for name in speeds if name not in clean and speeds[name] > speeds[winner]), key=speeds.get, default=None)
    others = ["%s di %s" % (_number(speeds[name], 2), name) for name in clean if name != winner]
    return winner, challenger, "%s, %s tok/s in media fra u2 e u5%s.%s%s%s" % (
        winner, _number(speeds[winner], 2), " contro %s" % _and(others) if others else "", " Una parte della memoria era %s: può andare più forte di così." % _AWAY if winner in away else "",
        " Fuori: %s." % "; ".join(out) if out else "",
        " %s andava più forte: si rimisura contro %s." % (challenger, winner) if challenger else "")


def _said(arm: dict) -> dict:
    """What an arm (the fields of an `ArmSpec`, as SERIES.json has them) says of its start, as a change of `overgear.changes`: its options, and the words and the variables of its engine's section and of its own
    `extra_argv` and `env` alike; and `patch`, what else its `config_patch` sets (a K/V type), `{path: value}`."""
    path, section = arms.config_path(arm["engine"]), changes._section(arm["config_patch"], arm["engine"])
    own = ((*path, "extra_args"), (*path, "env"))
    return {"options": arm["options"], "extra_args": [*(section.get("extra_args") or []), *arm["extra_argv"]], "env": {**(section.get("env") or {}), **arm["env"]},
            "patch": {where: value for where, value in arms.patch_leaves(arm["config_patch"] or {}) if where[:len(path) + 1] not in own and value != {}}}


def _over(arm: dict, first: dict) -> dict:
    """The change that makes the arm `first` the arm `arm` (`_said`): what a knob laid over the base of its screen, with the number that ran where the catalog has a difference from the row's."""
    mine, theirs = _said(arm), _said(first)
    flags = dict(changes.flag_pairs(theirs["extra_args"]))
    found = {key: {name: value for name, value in mine[key].items() if name not in theirs[key] or theirs[key][name] != value} for key in ("options", "env", "patch")}
    return {**found, "extra_args": [word for flag, values in changes.flag_pairs(mine["extra_args"]) if flags.get(flag) != values for word in (flag, *values)]}


def _choices(change: dict) -> dict:
    """`changes.choices` of a change of `_over`, its patch included: two changes that give a name different values cannot be in one arm."""
    return {**changes.choices(change), **{".".join(where): value for where, value in change["patch"].items()}}


def _laid(spec: arms.ArmSpec, change: dict) -> arms.ArmSpec:
    """The arm with a change of `_over` laid over it: its words and variables go to the `config_patch` (`changes.with_change`), and so does the rest of its patch, because a model's start in the
    registry holds an engine, its options and its `config_patch`, and nothing else of an arm (`overgear.adopt`)."""
    spec = changes.with_change(spec, change)
    for where, value in change["patch"].items():
        spec = dataclasses.replace(spec, config_patch=arms.patch_config(spec.config_patch or {}, functools.reduce(lambda node, key: {key: node}, reversed(where), value)))
    return spec


def _drafting(options: dict, drafters: dict) -> str:
    """What an arm with these start options drafts with: the drafter that they name, else the launcher's own choice, the head of a model that has one and the drafter file of one that has not."""
    return options.get("drafter") or ("mtp" if drafters["mtp"]["head"] else ((drafters.get("dflash2") or {}).get("drafter") or {}).get("kind", dflash2.DFLASH2))


def _verdict_problem(verdicts: dict) -> str | None:
    """Why the verdicts of a screen's arm do not keep it (`stats.decision_problem`), in the user's language."""
    if stats.decision_problem(verdicts) is None:
        return None
    if stats.SLOWER in verdicts.values():
        return "più lenti"
    if _unjudged(verdicts):
        return "non misurati"
    return "più veloci, ma non su u2, u5 o la lettura di un prompt" if stats.FASTER in verdicts.values() else "nessuna differenza misurata"


def survivors(screen: dict, ran: dict, drafters: dict, base: arms.ArmSpec, applies: Callable[[str], bool], *, env: dict) -> tuple[list, str]:
    """(the changes of a screen that are worth a confirmation over the arm `base`, the largest gain first; the reason, with what is left out). A change is `{"name", "knob", "gain" (percent), "gated" (whether the KL
    gate must judge it), "options", "extra_args", "env", "patch"}`. `screen` is SCREEN.json, `ran` the fields of the arms of its series by name (SERIES.json), `drafters` DRAFTERS.json, `applies(knob)` whether a
    knob of the catalog applies to `base` (`knobs.applicable`), and `env` the variables that the launcher's configuration gives the engine.

    A change is what its arm has over the first arm of its series: SCREEN.json does not say it, and the catalog can say a difference (`row_delta`) where the arm ran a number. It is left out when

    - `stats.decision_problem` does not keep its verdicts (`survivor` is not enough: a gain on the decode of `w4` alone survives);
    - nothing judges its answers (`screen.numerics_unmeasured`), except on strata-nemochonk, whose own check judges the whole arm that is adopted;
    - its knob no longer applies, or it is about the drafts and `base` drafts with another drafter than the screen's base did: the best length for a head says nothing of a drafter file;
    - it takes away a variable that the configuration does not set (the adapter's own): as a patch of the configuration it does nothing;
    - a faster value of its knob is there, `base` has it already, or it sets something that a faster change, or `base`, sets: to another value the two are contrary, and to the same one (`s3pmin06` is `spec3` and a
      flag) the arm of both is its own, which the screen measured slower than the other alone.

    `Unsettled("contradiction")` when a probe contradicts the class of a knob (`screen.stops`)."""
    if screens.stops(screen):
        raise Unsettled("contradiction", "Il catalogo dice che un cambio non tocca le risposte, e la prova dice di sì: %s." % "; ".join(screens.stops(screen)))
    first = ran[screens.FIRST]
    other_drafts = _drafting(base.options, drafters) != _drafting(first["options"], drafters)
    taken, knobs_taken, found, out = _choices(_over(dataclasses.asdict(base), first)), set(), [], collections.defaultdict(list)

    def problem(arm: dict, change: dict) -> str | None:
        verdict = _verdict_problem(_verdicts(arm["verdicts"]))
        if verdict:
            return verdict
        if screens.numerics_unmeasured(arm) and base.engine != ncnumerics.ENGINE:
            return "nessuna verifica ne giudica le risposte"
        if not applies(arm["knob"]) or other_drafts and arm["numerics"].startswith(knobs.DRAFTS_VERIFIED):
            return "non valgono più con questo avvio"
        if any(value is None and env.get(name) is None for name, value in change["env"].items()):
            return "la configurazione non li può scrivere"
        return "un altro valore della stessa opzione è più veloce" if arm["knob"] in knobs_taken else None

    for arm in sorted(screen["arms"], key=screens._gain, reverse=True):
        change = {"name": arm["name"], "knob": arm["knob"], "gain": screens._gain(arm), "gated": arm["needs_numerics"], **_over(ran[arm["name"]], first)}
        why = problem(arm, change)
        if why is None:
            sets = _choices(change)
            there = all(name in taken and taken[name] == value for name, value in sets.items())
            if not there and any(name in taken for name in sets):
                why = "toccano la stessa cosa di un cambio più veloce"
            else:
                knobs_taken.add(arm["knob"])
                if there:
                    why = "già nell'avvio"
                else:
                    taken.update(sets)
                    found.append(change)
        if why:
            out[why].append(arm["name"])
    left_out = "; ".join("%s: %s" % (why, ", ".join(names)) for why, names in out.items())
    return found, "%s%s" % ("Da confermare: %s." % _gains(found) if found else "Nessun cambio da confermare.", " Fuori: %s." % left_out if left_out else "")


def _gains(found: list) -> str:
    return _and(["%s (%s)" % (change["name"], _percent(change["gain"])) for change in found])


def _step(sid: str, base: arms.ArmSpec, laid: list, gated: bool, says: str) -> dict:
    """A step of `confirm_steps`: the changes `laid` (the largest gain first) over `base`, and the first of them alone when there are more. An arm has the name of its series, by which `adopt` finds its figures."""
    def arm(name: str, some: list) -> arms.ArmSpec:
        return functools.reduce(_laid, some, dataclasses.replace(base, name=name))

    return {"sid": sid, "arm": arm(sid, laid), "gated": gated, "best": {"sid": sid + "-best", "arm": arm(sid + "-best", laid[:1])} if len(laid) > 1 else None, "says": says}


def confirm_steps(screen: dict | None, ran: dict, drafters: dict, base: arms.ArmSpec, applies: Callable[[str], bool], *, env: dict, judged: tuple | list = ()) -> list[dict]:
    """What to confirm over the arm `base`, in order, each `{"sid", "arm", "gated", "best", "says"}`: the series to make and its new arm; whether the KL gate must judge that arm against the one it is confirmed over;
    `{"sid", "arm"}` of the largest gain of the step alone, for a step that was not kept, None when the step is one change; the reason. The arguments are those of `survivors`; `screen` is None for a phase that
    was skipped.

    - `drafter`: a drafter of the report that `base` does not run, alone in the list, because what is worth trying after it depends on it. The head is never one: a baseline's arm of a model that has it drafts with it.
    - `same`: every change that needs no gate (its class is bitwise, or the target verifies every draft); `numbers`: every change that the gate judges, over the arm of `same`. One bundle of both could not be judged:
      `numerics.ref_args` refuses an arm that differs from its base in a thread count or a flag of the drafts.
    - On strata-nemochonk one step, `bundle`, holds them all: the engine's own check judges the arm that is adopted, whole.

    The caller asks again after each step, with the arm that was kept as `base` and with the steps that have their verdict in `judged`: those are not in the list again, and what follows is built without what they
    would have changed."""
    found = survivors(screen, ran, drafters, base, applies, env=env)[0] if screen else []
    if "drafter" not in judged and "drafter" in getattr(knobs.ADAPTERS.get(base.engine), "OPTIONS", ()):
        now = _drafting(base.options, drafters)
        for arm in drafters["arms"]:
            if arm["drafter"] not in ("mtp", now):
                change = {"options": {"drafter": arm["drafter"]}, "patch": {}}
                return [_step("drafter", base, [change], False, "Le bozze con %s al posto di %s, da sole: il resto dipende da chi le fa." % (arm["drafter"], now))]
    if base.engine == ncnumerics.ENGINE:
        parts = [("bundle", False, found, "tutto in un avvio, che la verifica del motore giudica intero")]
    else:
        parts = [("same", False, [change for change in found if not change["gated"]], "non serve una verifica delle risposte, basta la velocità"),
                 ("numbers", True, [change for change in found if change["gated"]], "possono cambiare le risposte, quindi decide anche la verifica numerica")]
    steps: list[dict] = []
    for sid, gated, laid, why in parts:
        if laid and sid not in judged:
            steps.append(_step(sid, steps[-1]["arm"] if steps else base, laid, gated, "%s: %s." % (_gains(laid), why)))
    return steps


def _cell(name: str, cell: dict, verdict: str) -> str:
    """One cell of a comparison in words: `u2 più veloce, da 75,1 a 78,5 tok/s (+4,5 %)`."""
    what = "lettura di " + name.removesuffix(stats.READ_SUFFIX) if name.endswith(stats.READ_SUFFIX) else name
    if verdict not in _VERDICTS:
        return "%s non misurato%s" % (what, cell["word"].removeprefix(verdict))
    old, new = screens._side(cell["old"]), screens._side(cell["new"])
    return "%s %s, da %s a %s tok/s (%s)" % (what, _VERDICTS[verdict], _number(old, 1), _number(new, 1), _percent((new - old) / old * 100))


def kept(result: dict) -> tuple[bool | None, str]:
    """(whether the series of one comparison keeps its new arm, the reason) from its RESULT.json: False when a cell is slower, whatever the others say; then None, no verdict, when `u2` or `u5` was not evaluated;
    else what `stats.decision_problem` says of the words."""
    cells = result["compare"][0]
    verdicts = _verdicts({name: cell["word"] for name, cell in cells.items()})
    keeps = None if _unjudged(verdicts) and stats.SLOWER not in verdicts.values() else stats.decision_problem(verdicts) is None
    return keeps, "%s: %s." % ({True: "Si tiene", False: "Non si tiene", None: "Senza verdetto"}[keeps], "; ".join(_cell(name, cell, verdicts[name]) for name, cell in cells.items()))

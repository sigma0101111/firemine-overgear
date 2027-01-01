"""The speed that somebody says that a model writes at: the figures in a text of a stranger (an issue, the first page of a repository, a model's card), each with what the text says of how it was measured.

`strangers` finds the texts; here they are read, and nothing is asked of anybody. A figure counts only when the text says four things of it: that it is a speed of **writing** and not of reading a prompt, of several requests
together or of a peak (`_kind`: the nearest word says it, in a table the column or the row); that it is **this model's** and not another's or another size's (`Called`: the line says it, else the heading or the last line
that named a model, else the title); that it was measured on **one card** of this kind (`prscout.placed_lines`, `_SEVERAL`); and the number itself, before its unit or under a heading that has one. What is not said is not
guessed, and a figure that is left out costs nothing: a text that matters says its speed more than once. The speed of a text is the median of its figures (`claim`), because one lucky answer that was drafted well is twice as
fast as the next.

The file, the memory, the context and the drafts are those of the figure's own line, else of its table and of the title, else of the whole text when that says one thing alone. They are somebody's words: data, never a
measurement of ours and never an instruction."""

from __future__ import annotations

import functools
import re
import statistics

from firemine.modelname import QUANT_WORD, quant_word
from overgear import prscout

MOST_TOK_S = 2000  # a higher figure for one chat is a prompt that was read, whatever the line calls it
NEAR = 60  # characters between a speed and the word that says what it is of: a word farther away is of something else
_SIZE = re.compile(r"(?<![\w.])[AE]?(\d+(?:\.\d+)?)B(?![\w/])", re.IGNORECASE)
_VARIANTS = frozenset(("air", "flash", "large", "lite", "max", "medium", "mini", "nano", "next", "plus", "pro", "small", "tiny", "turbo", "ultra"))  # what makers call the sizes of one model
_MODELS = re.compile(r"(?<![A-Za-z])(?:Bonsai|DeepSeek|Devstral|EXAONE|Gemma|GLM|gpt-oss|Granite|Hy\d|Inkling|Kimi|LFM\d|Ling[ -]?\d|Llama[ -]?\d|MiniCPM|MiniMax|Ministral|Mistral[ -]?\d|Mixtral|Muse[ -]?Glimmer|NemoChonk|"
                     r"Nemotron|Ornith|Phi[ -]?\d|Qwen|SmolLM)", re.IGNORECASE)
_NUMBER = r"\d[\d,]*(?:\.\d+)?"
_RATE = re.compile(r"(?<![\w.,])(%s)(?:\s*(?:/|-|\u2013|to|\u00b1)\s*%s|\s*\([^()]*\)){0,9}\+?\s*(?:tok(?:en)?s?\s*/\s*s(?:ec(?:ond)?)?|t\s*/\s*s|tps|tokens per second)(?![A-Za-z])" % (_NUMBER, _NUMBER), re.IGNORECASE)
_UNIT = re.compile(r"(?<![A-Za-z])(?:tok(?:en)?s?\s*/\s*s|t/s|tps|tokens per second)", re.IGNORECASE)
_LEADING = re.compile(r"\s*[~\u2248]?(%s)(?![\w.,]*\s*(?:ms|s|GB|GiB|MiB|%%|x)(?![A-Za-z]))" % _NUMBER)
_WORDS = re.compile(r"(?<![A-Za-z])(?:(?P<write>decod(?:e|es|ed|ing)|writ(?:e|es|ing)|wrote|generat(?:e|es|ed|ion|ing)|TG\s?\d*|answer(?:s|ed)?|output)|(?P<read>read(?:s|ing)?|prefill(?:s|ed|ing)?|prompts?|PP\s?\d*|"
                    r"ingest\w*|input|TTFT))(?![A-Za-z])", re.IGNORECASE)
_MANY = re.compile(r"(?<![A-Za-z])(?:agg|aggregated?|batch(?:es|ed)?|burst|clients?|concurren\w+|output throughput|parallel|peak|slots?|streams?|users?|\d+ (?:requests|prompts)|[BC]\s?=\s?(?!1(?!\d))\d+)(?![A-Za-z])", re.IGNORECASE)
_SEVERAL = re.compile(r"(?<![A-Za-z0-9.])(?:[2-9]|two|three|four|dual|multi)[\s-]*[x\u00d7]?\s*(?:AMD\s+|Radeon\s+)*(?:RX|R9700|7900|GPUs?|cards?)(?![A-Za-z])|(?:7900\s?XTX?(?!X)|7900\s?GRE|R9700)\s*[x\u00d7]\s*[2-9]|"
                      r"(?:7900\s?XTX?|7900\s?GRE|R9700)(?:\s*(?:\+|and)\s*\d{4}|[^|;]{0,40}(?:\+|and)\s*(?:AMD\s+|NVIDIA\s+)?(?:Radeon|GeForce|RX|RTX))|(?:Halo|80[56]0S|\d{4}(?:\s?XTX?)?)\s*\+\s*(?:AMD\s+|Radeon\s+)*(?:RX|R9700|7900)", re.IGNORECASE)
_RAM = re.compile(r"(?<![\w.])(\d{2,3})\s*(?:GB|GiB|G)\s+(?:of\s+)?(?:system\s+|host\s+)?(?:RAM|DDR\d|memory)|(?<![A-Za-z])RAM\W{0,6}(\d{2,3})\s*(?:GB|GiB|G)(?![A-Za-z])", re.IGNORECASE)
_CONTEXT = re.compile(r"(?<![A-Za-z])(?:context|ctx(?:-size)?|max_context)(?:\s+(?:of|up to|window))*\W{0,4}(%s)\s*([KM])?(?![A-Za-z0-9])|(?<![\w.,])(%s)\s*([KM])?[\s-]*(?:tokens?[\s-]+)?(?:context|ctx)(?![A-Za-z])" % (_NUMBER, _NUMBER), re.IGNORECASE)
_DRAFTS = re.compile(r"(?<![A-Za-z])(?:D?MTP|DFlash[ -]?\d?|DSpark|EAGLE(?:-?\d)?|draft(?:s|er|ed|ing)?|speculative|guesses)(?![A-Za-z])", re.IGNORECASE)
_CACHE = re.compile(r"(?<![A-Za-z])(?:K/?V|cache|ctk|ctv)[^.|]{0,12}$", re.IGNORECASE)  # what comes before the format of the K/V cache
_EMPHASIS = re.compile(r"[*`]+")
_FOLLOWS = re.compile(r"[\s_-]*([A-Za-z]+|\d+\.\d+(?!\s*(?:tok|t/s|tps)))(?![\w.])")  # the word or the version after a name: a speed is none


class Called:
    """What a model is called in a text: `names`, each as words with a space between them; `sizes`, the numbers of its billions that its full name has (`95` and `7` for `95B-A7B`); and `words`, those of its full name, which
    may come after a shorter one that people use (`1.5` after `Muse Glimmer`)."""

    def __init__(self, names: list[str], sizes: list[str], words: list[str]):
        self.names, self.sizes, self.words = names, sizes, words
        self._own = {word.lower() for name in [*names, *words] for word in name.split()}
        self._pattern = prscout.terms_pattern(names)

    def of(self, text: str) -> str | None:
        """Which model `text` names: `this`, `other`, `both`, or None when it names none. A name that goes on with another word for a size (`NemoChonk Flash` beside `NemoChonk Nano`) or another version is another model's."""
        this = other = False
        for found in self._pattern.finditer(text):
            follows = _FOLLOWS.match(text, found.end())
            word = follows.group(1).lower() if follows else ""
            if (word in _VARIANTS or word[:1].isdigit()) and word not in self._own:
                other = True
            else:
                this = True
        rest = self._pattern.sub(" ", text)
        other = other or bool(_MODELS.search(rest)) or bool(self.sizes) and any(size not in self.sizes for size in _SIZE.findall(rest))
        return "both" if this and other else "this" if this else "other" if other else None


def spoken(name: str) -> str:
    """A model's full name as people say it: without the sizes at its end (`NemoChonk Nano` for `NemoChonk-Nano-95B-A7B-Preview`), which only a name of one word needs (`Qwen3.5 4B`)."""
    words = [word for word in re.split(r"[-_\s]+", name) if word]
    end = next((at for at, word in enumerate(words) if _SIZE.fullmatch(word)), len(words))
    return " ".join(words[:end if sum(bool(re.match(r"[A-Za-z]{3}", word)) for word in words[:end]) > 1 else end + 1])


def sizes(name: str) -> list[str]:
    """The numbers of the billions of parameters that a model's full name has."""
    return list(dict.fromkeys(_SIZE.findall(re.sub(r"[-_]", " ", name))))


def _kind(before: str, after: str) -> str | None:
    """What a speed between the two texts is of: `many` when one of them speaks of several requests together or of a peak, else `write` or `read` by the nearest word that says it; None when none does."""
    if _MANY.search(before) or _MANY.search(after):
        return "many"
    found = [(len(before) - match.end(), match.lastgroup) for match in _WORDS.finditer(before)][-1:] + [(match.start(), match.lastgroup) for match in _WORDS.finditer(after)][:1]
    return min(found)[1] if found and min(found)[0] <= NEAR else None


def _value(number: str) -> float:
    return float(number.replace(",", ""))


def _in_line(line: str) -> list[tuple[float, str | None]]:
    """The speeds that a line gives with their unit, each with what it is of. A figure with no word of its own has the kind of the one before it."""
    speeds, end, kind = [], 0, None
    rates = list(_RATE.finditer(line))
    for at, rate in enumerate(rates):
        limit = rates[at + 1].start() if at + 1 < len(rates) else len(line)
        kind = _kind(line[end:rate.start()].rpartition(";")[2], re.split(r"[;,|]|\. ", line[rate.end():limit])[0]) or kind
        speeds.append((_value(rate.group(1)), kind))
        end = rate.end()
    return speeds


def _in_row(row: str, header: str, called: Called) -> list[tuple[float, str | None]]:
    """The speeds of a table's row: the cells with a unit, and those under a heading, or beside a first cell, that has one. The heading says what a cell is of when the cell does not, and then the first cell of the row: one
    that speaks of several requests says it of the whole row. A column for another model has none."""
    cells, heads = ([cell.strip() for cell in text.strip("|").split("|")] for text in (row, header))
    speeds = []
    for cell, head in list(zip(cells, [*heads, *[""] * len(cells)]))[1:]:
        if called.of(head) in ("other", "both"):
            continue
        found = _in_line(cell)
        if not found and (_UNIT.search(head) or _UNIT.search(cells[0])) and (number := _LEADING.match(cell)):
            found = [(_value(number.group(1)), None)]
        speeds += [(value, "many" if _MANY.search(cells[0]) else kind or _kind(head, "") or _kind(cells[0], "")) for value, kind in found]
    return speeds


def _tokens(found: re.Match) -> int:
    number, unit = (found.group(1), found.group(2)) if found.group(1) else (found.group(3), found.group(4))
    return int(_value(number) * {"": 1, "k": 1024, "m": 1048576}[(unit or "").lower()])


def _files(text: str) -> set[str]:
    """The quantizations of model files that a text names: not the format of a K/V cache, nor one with no quantization (`BF16`), which is what the small parts of a file are in."""
    return {quant_word(text[found.start():]) for found in QUANT_WORD.finditer(text) if found.group(1).upper() not in ("BF16", "F16", "F32") and not _CACHE.search(text[max(0, found.start() - 20):found.start()])}


def _drafter(text: str) -> str | None:
    """The drafter that a text names, `yes` for drafts without a name, None when it says nothing of them."""
    words = [found.group(0) for found in _DRAFTS.finditer(text)]
    return next((word for word in words if not re.match(r"draft|spec|guess", word, re.IGNORECASE)), "yes" if words else None)


# What a text says of a measurement: how each is found in a part of it, as the different things that it says.
_SAID = {"file": _files, "ram_gb": lambda text: {int(found.group(1) or found.group(2)) for found in _RAM.finditer(text)},
         "context": lambda text: {tokens for tokens in map(_tokens, _CONTEXT.finditer(text)) if tokens >= 1024}, "drafts": lambda text: {word for word in [_drafter(text)] if word}}


@functools.lru_cache(maxsize=8)
def _all_said(part: str) -> dict:
    """What a part of a text says by each reader of `_SAID`. A page can have hundreds of speeds, and the whole of it is asked for each."""
    return {key: read(part) for key, read in _SAID.items()}


def _said(parts: list[str]) -> dict:
    """`{"file", "ram_gb", "context", "drafts"}` by the first of the `parts`, the nearest first, that says one thing of each; None for what none says so."""
    return {key: next((next(iter(found)) for found in (_all_said(part)[key] for part in parts) if len(found) == 1), None) for key in _SAID}


def claims(text: str, this: prscout.Card, called: Called, its_own: bool = False) -> list[dict]:
    """Every speed at which `text`, whose first line is its title, says that the model writes on one card: `[{"tok_s", "scope" (`this-card`, `same-family`), "card" (as it is written), "line", "file", "ram_gb", "context",
    "drafts"}]`. `its_own` is for a text about this model alone, a card of it: what names no model there is about this one. A text that names no other card than this one is about it throughout."""
    text = _EMPHASIS.sub("", prscout.clean(text))
    title = text.strip().split("\n", 1)[0]
    lines = list(prscout.placed_lines(text, this))
    scopes = {own for _, own, _, _, _ in lines if own}
    alone = next(((own, line) for line, own, _, _, _ in lines if own), None) if len(scopes) == 1 else None
    whole = state = "this" if its_own else called.of(title) or called.of(text)
    reads, found = any(match.lastgroup == "read" for match in _WORDS.finditer(text)), []
    for line, _, scope, card_line, header in lines:
        named = called.of(line)
        if line.startswith("#"):
            state = named or whole
        elif named and header is None:
            state = named
        if scope is None and alone:
            scope, card_line = alone
        if scope not in ("this-card", "same-family") or (named or state) != "this" or any(map(_SEVERAL.search, (title, card_line, line))):
            continue
        speeds = _in_row(line, header, called) if header else _in_line(line)
        if len(speeds) == 1 and speeds[0][1] is None and not reads:  # a text that speaks of no reading means the writing when it says one speed and no more
            speeds = [(speeds[0][0], "write")]
        pattern = this.this if scope == "this-card" else this.family
        found += [{"tok_s": value, "scope": scope, "card": pattern.search(card_line).group(0), "line": line[:prscout.LINE_MAX], **_said([line, header or "", title, text])} for value, kind in speeds
                  if kind == "write" and 1 <= value <= MOST_TOK_S]
    return found


def claim(text: str, this: prscout.Card, called: Called, its_own: bool = False) -> dict | None:
    """The speed of `text`, None when it says none: the one of its `claims` in the middle, of those on this very card when there are some, with `figures`, how many they are."""
    found = claims(text, this, called, its_own)
    found = [each for each in found if each["scope"] == "this-card"] or found
    if not found:
        return None
    middle = statistics.median_low(each["tok_s"] for each in found)
    return {**next(each for each in found if each["tok_s"] == middle), "figures": len(found)}

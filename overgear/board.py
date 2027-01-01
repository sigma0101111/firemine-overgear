"""`board`: where the models stand on the public leaderboard of local models that the user took as the reference for his (2026-12-28), OpenEvals' local-llm-leaderboard on Hugging Face.

It scores each published quantization of a model by itself, as an agent: its index is the mean of DeepSWE, Terminal-Bench 2.1 and AutomationBench (since its version 0.3, 2026-12-31), out of 100, in one harness (Pi) at a
context of 262144 and at the highest reasoning effort of the model. `index.json` of the Space is its data, one row for each file it ran. It ranks a model's smallest quantization of those that tie, and keeps the others, with
their index and the reason, in `hidden_rows`: ours are often there, so they are read too, and told with the place that their index would have (`place`) and why they are out of the list (`hidden`).

- `scripts/overgear board` says it for every language model that the launcher has; `scripts/overgear board <name or file>` for one. A row of the same quantization is the file's own (`rows`, `of_quant`); without
  one the best row of the model is told as what it is, another quantization. An abliterated file has the row of the original weights: the leaderboard names what it ran (`weights`), and the line says when that is not ours.
- `find` prints the rows of the model that it lists (`told`), and the user's report of an upgrade has the line of the file that was installed (`italian`), from the copy on disk alone.
- The copy, `<lab>/board/index.json`, is asked for again after a day (`AGE_S`), or with `--refresh`. When the site does not answer the copy of before is used and its date is said.

Its index is a reference and not a verdict of this machine: it comes from other cards, and the 95 % interval of a row (2 to 3 points each way) does not say what other tasks would give. No phase decides from it: `quality`
scores a file against its own reference (`duel`), and the speed is measured here.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime

from firemine import config as firemine_config
from firemine.modelname import QUANT_WORD
from firemine.registry import Registry
from overgear import choose, cli, find, fsio, hf, numerics, paths, quantword
from overgear.common import markdown_table

SPACE = "OpenEvals/local-llm-leaderboard"
AGE_S = 24 * 3600
TOP = 10
# The words of a file's name that do not make another model of it: a date or a build number, and what publishers add to a chat model's name.
_ADDED = re.compile(r"\d{4,8}|preview|it|instruct|chat|mtp|huihui")
_LABEL = re.compile(r"\s*\(([^()]*)\)\s*$")
_UNCENSORED = re.compile(r"uncensored|abliterated|heretic", re.IGNORECASE)


# Why a row is out of the list, for the user's report; another reason is told in the site's words.
_HIDDEN = {"tied with a smaller quant": "alla pari con una quantizzazione più piccola", "worse than a smaller quant": "peggio di una quantizzazione più piccola", "pruned": "tolta dal sito"}


class BoardError(ValueError):
    """The leaderboard cannot be read, or its file is not what this module knows."""


def copy_path() -> str:
    return os.path.join(paths.lab_root(), "board", "index.json")


def parse(index) -> list[dict]:
    """The rows of `index.json`, the ranked ones and then the hidden ones, each best first: `{"place", "hidden", "label", "base", "weights", "quant", "run", "index", "low", "high", "deepswe", "terminal", "automation"}`.
    `hidden` is None for a ranked row, else why it is out of the list, and `place` is then the one that its index would have. `weights` is what the label says between the model's name and the quantization ("" for the
    original ones), `quant` the quantization word (None when the label has none), `run` its engine and effort. A hidden row that another run of the same file at a higher effort replaced is left out. BoardError when the
    file has no ranked row with an index."""
    try:
        listed = sorted((row for row in index["rows"] if row.get("index") is not None), key=lambda row: -row["index"])
        out = sorted((row for row in index.get("hidden_rows", ()) if row.get("index") is not None and not row.get("superseded_by")), key=lambda row: -row["index"])
        found = []
        for row in listed + out if listed else ():
            label, base = row["model"], row["base_model"]
            hidden = (row.get("hidden_label") or "left out") if len(found) >= len(listed) else None
            place = 1 + sum(other["index"] > row["index"] for other in listed) if hidden else len(found) + 1
            run = _LABEL.search(label)
            rest = (label[:run.start()] if run else label).removeprefix(base).strip()
            quant = [word.group(0) for word in QUANT_WORD.finditer(rest)]
            found.append({"place": place, "hidden": hidden, "label": label, "base": base, "quant": quant[-1].upper() if quant else None, "run": run.group(1) if run else "",
                          "weights": rest.replace(quant[-1], "").strip(" -_") if quant else rest, "index": row["index"], "low": row.get("index_ci_low"), "high": row.get("index_ci_high"),
                          "deepswe": row.get("deepswe"), "terminal": row.get("tb21"), "automation": row.get("ab")})
    except (KeyError, TypeError, AttributeError) as error:
        raise BoardError("the leaderboard's index.json is not as it was (%s %s): overgear/board.py reads `rows` with `model`, `base_model` and `index`" % (type(error).__name__, error)) from error
    if not found:
        raise BoardError("the leaderboard's index.json has no row with an index")
    return found


def on_disk() -> tuple[list[dict], float] | None:
    """The rows of the copy on disk and the time it was written, None when there is none that can be read."""
    try:
        with open(copy_path(), encoding="utf-8") as handle:
            return parse(json.load(handle)), os.path.getmtime(copy_path())
    except (OSError, ValueError):
        return None


def load(refresh: bool = False, base_url: str = hf.BASE_URL) -> tuple[list[dict], float, str | None]:
    """The rows, the time of their copy, and what went wrong when an old copy had to do (None otherwise). BoardError when the site does not answer and there is no copy."""
    had = on_disk()
    if had and not refresh and time.time() - had[1] < AGE_S:
        return *had, None
    try:
        body, _ = hf._json("%s/spaces/%s/resolve/main/index.json" % (base_url, SPACE))
        found = parse(body)
    except (hf.HfError, BoardError) as error:
        if had is None:
            raise BoardError("no leaderboard: %s" % error) from error
        return *had, str(error)
    os.makedirs(os.path.dirname(copy_path()), exist_ok=True)
    fsio.write_json(copy_path(), body)
    return found, time.time(), None


def rows(board: list[dict], name: str) -> list[dict]:
    """The rows of the model that `name` (a model, a repository or a file) names, in the order of `parse`. A file is of a model when its name has every word of the model's and no other but `_ADDED`; a name with fewer words than
    the model's means every model that has them all (`Qwen4`)."""
    asked = choose.words(name)
    found = []
    for row in board:
        base = choose.words(row["base"])
        more = [word for word in asked if word not in base]
        if asked and set(asked) <= set(base) or set(base) <= set(asked) and all(_ADDED.fullmatch(word) for word in more):
            found.append(row)
    return found


def of_quant(found: list[dict], quant: str | None, uncensored: bool = False) -> dict | None:
    """The row of `found` that ran the quantization `quant` (`MXFP4_MOE` is `MXFP4`), of weights without refusals first when `uncensored`, else of the original ones first; None when none did. A row of weights that
    are neither (another training, another way to quantize) is not the file's."""
    same = [row for row in found if quant and row["quant"] and quant.upper().removesuffix("_MOE") == row["quant"].removesuffix("_MOE")]
    original, free = [row for row in same if not row["weights"]], [row for row in same if _UNCENSORED.fullmatch(row["weights"])]
    return next(iter((free + original) if uncensored else (original + free)), None)


def _number(value: float) -> str:
    """An index as the site says it: `78.0`, `76.35`."""
    text = "%.2f" % value
    return text[:-1] if text.endswith("0") else text


def _place(row: dict) -> str:
    """The place of a row, and of a hidden one the place that it would have and why it has none."""
    return "%d" % row["place"] if row["hidden"] is None else "would be %d (hidden: %s)" % (row["place"], row["hidden"])


def _figure(row: dict) -> str:
    return _number(row["index"]) + ("" if row["low"] is None or row["high"] is None else " (%.1f-%.1f)" % (row["low"], row["high"]))


def _standing(board: list[dict], name: str, quant: str | None, uncensored: bool) -> tuple[dict | None, str]:
    """The row that says most of a file, and in words what the row is of."""
    found = rows(board, name)
    if not found:
        return None, "not on the leaderboard"
    row = of_quant(found, quant, uncensored)
    if row is None:
        return found[0], "another quantization: the model's best"
    if uncensored and not row["weights"]:
        return row, "the same quantization of the original weights"
    if not uncensored and row["weights"]:
        return row, "the same quantization, uncensored weights"
    return row, "the same quantization"


def told(names: list[str], base_url: str = hf.BASE_URL) -> list[str]:
    """What `find` prints of the model that `names` name: its three best rows, one line, of the first name that has any; [] when the leaderboard has none or cannot be asked (a find does not fail with it)."""
    try:
        board = load(base_url=base_url)[0]
    except BoardError:
        return []
    found = next(filter(None, (rows(board, name) for name in names)), None)
    if not found:
        return []
    return ["leaderboard (scripts/overgear board): %s" % "; ".join("%s %s, place %s" % (row["label"], _figure(row), _place(row)) for row in found[:3])]


def italian(path: str) -> str | None:
    """The line of the user's report for the file `path`, from the copy on disk; None when there is none or the model has no row."""
    had = on_disk()
    if had is None:
        return None
    row, of = _standing(had[0], os.path.basename(path), quantword.quant_of(path), bool(_UNCENSORED.search(path)))
    if row is None:
        return None
    what = {"the same quantization": "", "the same quantization of the original weights": ", con i pesi originali", "the same quantization, uncensored weights": ", con i pesi senza rifiuti",
            "another quantization: the model's best": ", con un'altra quantizzazione (%s)" % row["label"]}[of]
    ranked = sum(each["hidden"] is None for each in had[0])
    place = "%d° posto su %d" % (row["place"], ranked) if row["hidden"] is None else "varrebbe il %d° posto ma è fuori dalla lista dei %d (%s)" % (row["place"], ranked, _HIDDEN.get(row["hidden"], row["hidden"]))
    return "Classifica OpenEvals: %s su 100, %s%s." % (_number(row["index"]).replace(".", ","), place, what)


def _ours() -> list[tuple]:
    """(name, quantization, uncensored) of each language model that the launcher has."""
    listed = []
    for entry in Registry(firemine_config.load()["data_dir"]).list():
        if entry["descriptor"] and not entry["descriptor"].get("media"):
            name = os.path.basename(entry["path"])
            listed.append((name, quantword.quant_of(name), bool(_UNCENSORED.search(name))))
    return listed


def _cmd_board(args) -> int:
    board, when, wrong = load(args.refresh, args.base_url)
    if wrong:
        print("the site did not answer (%s): this is the copy of before" % wrong)
    print("%s, %d rows and %d hidden ones, copy of %s" % (SPACE, sum(row["hidden"] is None for row in board), sum(row["hidden"] is not None for row in board), datetime.fromtimestamp(when).strftime("%Y-%m-%d %H:%M")))
    header = ["place", "row", "index (95 %)", "DeepSWE", "Terminal-Bench 2.1", "AutomationBench"]

    def line(row):
        return [_place(row), row["label"], _figure(row)] + [numerics.fixed(row[test], 1) for test in ("deepswe", "terminal", "automation")]

    if args.name:
        found = rows(board, args.name)
        if not found:  # a public name that no repository has, `Mistral 5 Nano`: the models whose cards say it
            try:
                found = next(filter(None, (rows(board, model["id"]) for model in find.by_card(args.name, args.base_url))), [])
            except hf.HfError as error:
                raise BoardError("no row for %r, and the site did not say which models are called so: %s" % (args.name, error)) from error
        if not found:
            raise BoardError("no row for %r; the models of the leaderboard: %s" % (args.name, ", ".join(sorted({row["base"] for row in board}))))
        print("\n".join(markdown_table(header, [line(row) for row in found])))
        return 0
    table = []
    for name, quant, uncensored in _ours():
        row, of = _standing(board, name, quant, uncensored)
        table.append([name] + ([_place(row), _figure(row), row["label"]] if row else ["", "", ""]) + [of])
    print("\n".join(markdown_table(["our file", "place", "index (95 %)", "row", "what the row is of"], table)))
    print("\nthe first %d:" % TOP)
    print("\n".join(markdown_table(header, [line(row) for row in board[:TOP] if row["hidden"] is None])))
    return 0


def register(subparsers) -> None:
    board = cli.add_command(subparsers, "board", "where our models stand on the leaderboard of local models that the user took as the reference (OpenEvals: DeepSWE, Terminal-Bench 2.1 and AutomationBench, a row for each quantization)",
                            cli.guarded(_cmd_board, (BoardError,)))
    board.add_argument("name", nargs="?", help="a model or a file: all its rows (default: each language model of the launcher, and the first %d rows)" % TOP)
    board.add_argument("--refresh", action="store_true", help="ask the site again though the copy on disk is less than a day old")
    board.add_argument("--base-url", default=hf.BASE_URL, help=cli.argparse.SUPPRESS)  # a server on loopback, for the tests

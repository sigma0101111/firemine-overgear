"""The page of the morning, `NIGHT.md` in the dossier of a night, in Italian: what is faster, what was tried, what was repaired and what waits for a person.

It is made whole from the record of the night (`NIGHT.json`, `overgear.night`) each time that one is written. He can act on no command, no label and no word of a program, so the page has none: those are in the journal.
"""

from __future__ import annotations

from datetime import datetime

NOT_ENDED = "non ho finito: vado avanti la prossima volta"
FASTER, SLOWER, NO_DIFFERENCE = "più veloce", "più lento", "nessuna differenza misurata"
BEGUN = "è cominciato"
RESTART = "Vale dal prossimo riavvio del PC."


def _speed(value: float) -> str:
    return ("%.1f" % value).replace(".", ",")


def _capital(says: str) -> str:
    return says[:1].upper() + says[1:]


def faster(doc: dict) -> list[str]:
    """A sentence for each speed that an adoption of the night, or a change to an engine, made better, with the day on which it was taken back."""
    return ["%s: %s %s tok/s, prima %s.%s" % (each["model"], each["workload"], _speed(each["tok_s"]), _speed(each["before"]), _taken_back(step, "tolto")) for step in doc["steps"] for each in step["faster"]]


def _taken_back(step: dict, word: str) -> str:
    return " L'ho %s il %s." % (word, datetime.fromisoformat(step["undone"]).strftime("%d/%m")) if step["undone"] else ""


def _repairs(doc: dict) -> list[dict]:
    """The steps that put a repair into the program: a change to an engine can be taken back too, and is no repair."""
    return [step for step in doc["steps"] if step["undo"] and step["undo"][0] == "clues"]


def repaired(step: dict) -> str:
    """The sentence of a repair that landed, with the day on which it was taken back."""
    return step["says"] + _taken_back(step, "tolta")


def tried(step: dict) -> str:
    """The line of a step: what it was, and what came of it."""
    if step["undo"] and step["undo"][0] == "clues":
        return "La riparazione di un mio errore: fatta."
    return "%s: %s." % (step["says"], step["result"] or (step["reason"] if step["state"] == "failed" else None) or ("sto lavorando" if step["state"] == "running" else NOT_ENDED))


def page(doc: dict) -> str:
    began, ended = datetime.fromisoformat(doc["started"]), doc["ended"] and datetime.fromisoformat(doc["ended"])
    lines = ["# Cosa ha fatto overgear da solo, %s dalle %s%s" % (began.strftime("%d/%m/%Y"), began.strftime("%H:%M"), " alle " + ended.strftime("%H:%M") if ended else "")]
    if doc["state"] in ("stopped", "paused"):
        lines += ["", "Mi sono fermato prima della fine%s" % (": " + doc["why"].rstrip(".") + "." if doc["why"] else ".")]
    lines += ["", "## Cosa è più veloce", "", *(faster(doc) or [_capital(NO_DIFFERENCE) + "."])]
    lines += ["", "## Cosa ho provato", "", *(["- " + tried(step) for step in doc["steps"]] or ["Niente."])]
    repairs = _repairs(doc)
    if repairs:
        lines += ["", "## Cosa ho riparato", "", *("- " + repaired(step) for step in repairs)]
    if doc["people"]:
        lines += ["", "## Cosa serve a una persona", "", *("- " + says for says in doc["people"])]
    return "\n".join(lines) + "\n"


def _count(number: int, one: str, many: str) -> str:
    return "%d %s" % (number, one if number == 1 else many)


def notice(doc: dict, before: list[str]) -> str:
    """The one notice of a night that has ended; `before` is what waited for a person on the page of the night before."""
    better, repairs = len(faster(doc)), len(_repairs(doc))
    parts = [_count(better, FASTER, "più veloci") if better else NO_DIFFERENCE, *([_count(repairs, "riparazione", "riparazioni")] if repairs else [])]
    new = sum(says not in before for says in doc["people"])
    return "Ho provato %s: %s.%s" % (_count(len(doc["steps"]), "cosa", "cose"), ", ".join(parts), " %s a una persona." % _count(new, "cosa serve", "cose servono") if new else "")

"""The user's report of an upgrade, `AGGIORNAMENTO.md` in its dossier, in Italian: what is installed and how fast it is, what was decided, what is asked of him, what did not work, what is on his
disk, what can still be tried, and which model drives overgear.

`write` makes it whole each time that the record of the upgrade is written (`UPGRADE.json`, `overgear.upgrade.Upgrade.write`), from that record and from what its campaign wrote. Nothing reads it back: the record is the memory.
Its headings are those of `templates/upgrade-report.md`; one that has nothing under it is left out.
"""

from __future__ import annotations

import os
import re

from overgear import adopt, board, bumpfile, campaign, choose, families, fsio, paths, upgradeengines, upgrademeasure

REPORT_FILE = "AGGIORNAMENTO.md"
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "upgrade-report.md")
# What he reads first, by the state of the record. `running`: nobody writes the report when a runner is killed or the PC goes off, so it says where to look. `stopped`: he answered that the model of before stays.
STATE = {"running": "Non è ancora finito. A che punto è: scripts/overgear upgrade --show %(id)s", "asks": "Serve una tua risposta. Intanto resta il modello di prima.",
         "paused": "In pausa. Per riprendere: scripts/overgear upgrade --resume %(id)s", "waits": "%(waits_for)s",
         "failed": "Non è riuscito: resta il modello di prima.", "stopped": "Lasciato stare: resta il modello di prima.", "done": "Il modello è installato."}
# What the decision of each phase of a campaign is about.
PHASES = {"intake": "File", "quality": "Risposte", "engines": "Motore", "drafters": "Bozze", "baseline": "Velocità di partenza", "profile": "Dove va il tempo", "screen": "Impostazioni provate",
          "confirm": "Impostazioni scelte", "numerics": "Controllo delle risposte", "adopt": "Installazione"}
UNTRIED = {"profile": "dove va il tempo", "screen": "altre impostazioni del motore"}  # what nothing was learned of when the phase was skipped


def title(doc: dict) -> str:
    """The upgrade as he asked for it: the words that he typed, or the campaign that he had taken up."""
    return "«%s»" % (doc["asked"]["words"] or doc["asked"]["campaign"])


def state(doc: dict) -> str:
    return STATE[doc["state"]] % doc


def question(doc: dict) -> list[str]:
    """The lines of the open question, [] when there is none: what is asked, the files and the builds that a yes deletes, the answers with their numbers, and last the command that gives one."""
    ask = doc["ask"]
    if not ask:
        return []
    return [ask["says"], *("- " + path for kind in ("files", "builds") for path in ask["names"].get(kind, [])), *("%d. %s" % numbered for numbered in enumerate(ask["answers"], 1)),
            "Per rispondere: scripts/overgear upgrade --answer %s %s <numero>" % (doc["id"], ask["id"])]


def _campaign(doc: dict) -> campaign.Campaign | None:
    try:
        return campaign.Campaign.open(paths.campaign_root(), doc["slug"] or "")
    except campaign.CampaignError:  # it is not made yet
        return None


def adopted(doc: dict) -> dict | None:
    """ADOPT.json of the campaign of the upgrade, None while its model is not adopted."""
    found = _campaign(doc)
    return found._read_json(campaign.ADOPTED_FILE) if found and found.state["phases"]["adopt"]["status"] == "done" else None


def _files(record: dict) -> list[str]:
    """The paths of a download that the upgrade made (`brought` of its record)."""
    return [part["path"] for part in record["files"]]


# ------------------------------------------------------------------ what is under each heading, line by line

def _installed(doc: dict, found: campaign.Campaign, adoption: dict) -> list[str]:
    invariants, start = found.state["invariants"], adoption["start"]
    options = ["%s %s" % (name, adopt._brief(value)) for name, value in start["options"].items() if name != "max_context"]
    lines = ["File: `%s` (%s)" % (invariants["model"], choose._gb(sum(part["size"] for part in invariants["files"]))), "Compressione: " + invariants["quant"],
             "Contesto: %s token" % choose._number(invariants["context"]), "Motore: " + ", ".join([start["engine"], *options])]
    if start.get("config_patch"):
        lines.append("Con una modifica alla configurazione di firemine: `%s`" % adopt._brief(start["config_patch"]))
    if doc["drafter"]:
        lines.append("Il file che lo fa scrivere più in fretta: `%s`" % doc["drafter"]["path"])
    if (doc["installed"] or {}).get("pictures"):
        lines.append("Questo modello sa leggere le immagini; qui è installato senza.")
    if placed := board.italian(invariants["model"]):
        lines.append(placed)
    return [*lines, "Registrato nel commit %s di firemine" % adoption["commit"][:8]]


def _speed(doc: dict, found: campaign.Campaign, adoption: dict) -> list[str]:
    """What the search of this upgrade gave (`upgrademeasure.said_gain`), and what the adopted arm did in the series that measured it, which an older ADOPT.json does not name: how fast it writes text (`u2`) and code (`u5`), and how it reads the longest prompt that it had not seen before."""
    says = upgrademeasure.said_gain(upgrademeasure.loop_of(found), adoption["arm"]) if upgrademeasure.searched(doc) else None
    gained = [says] if says else []
    series = adoption.get("launch") or {"sid": "", "arms": []}
    result = found._read_json("series", series["sid"], "RESULT.json")
    try:
        rows = {row["workload"]: row["new"] for row in adopt._alone_rows(result, series["arms"], series["sid"], "")}
    except adopt.AdoptError:
        return [*gained, "Non misurata."]
    lines = ["%s: %s token al secondo" % (what, choose._number(rows[workload], 1)) for workload, what in (("u2", "Testo"), ("u5", "Codice")) if workload in rows]
    reads = [read for name in series["arms"] for read in result["arms"][name]["prompt_reading"].values()]
    if reads:
        longest = max(reads, key=lambda read: read["tokens"])
        figures = longest["tokens"], longest["tokens"] / longest["median"], longest["median"]
        lines.append("Prima lettura di un testo lungo (%s token): %s secondi, %s token al secondo" % tuple(map(choose._number, figures)))
    return [*gained, *(lines or ["Non misurata."])]


def _decisions(doc: dict, found: campaign.Campaign | None, adoption: dict | None) -> list[str]:
    """What the rules decided in place of a question for a programmer, each with the names of what it is about, and what this upgrade decided in each phase, which ends with its id."""
    lines, mark = [_with_names(rule) for rule in doc["rules"] if rule["says"] != doc["waits_for"]], " (upgrade %s)" % doc["id"]
    for name, phase in found.state["phases"].items() if found else ():
        if (phase["decision"] or "").endswith(mark):
            lines.append("%s: %s" % (PHASES[name], phase["decision"].removesuffix(mark)))
    if adoption:
        engine = adoption["start"]["engine"]
        row = ((found._read_json("intake.json") or {}).get("engines") or {}).get(engine) or {}
        if served := row.get("requantized"):
            lines.append("Il motore %s usa %d parti del file in %s e non in %s: quanto cambia le risposte non è misurato." % (engine, served["tensors"], served["to"], served["from"]))
    return lines


def _with_names(rule: dict) -> str:
    """The sentence of a rule and, at its end, the files, the engines, the arms or the options that it is about, when it names some."""
    names = ", ".join("`%s`" % name for name in rule.get("names", []))
    return "%s (%s)." % (rule["says"].removesuffix("."), names) if names else rule["says"]


def _failed(directory: str, doc: dict) -> list[str]:
    if doc["state"] != "failed" and (doc["ask"] or {}).get("what") not in ("failed", "power"):
        return []
    step = next((step["says"] for step in reversed(doc["steps"]) if step["state"] != "done"), None)
    return [*(["Il passo che non è riuscito: «%s»" % step] if step else []), "Che cosa è successo, per chi lo ripara: `%s`" % os.path.join(directory, "DIARIO.md")]


def _disk(doc: dict, found: campaign.Campaign | None, adoption: dict | None) -> list[str]:
    """What the upgrade downloaded, is still there and is no part of what it installed."""
    used, lines, total = set(), [], 0
    if adoption:
        used = {os.path.realpath(path) for path in (*(part["path"] for part in found.state["invariants"]["files"]), *([doc["drafter"]["path"]] if doc["drafter"] else []))}
    original = doc["reference"] and doc["reference"]["original"] and doc["reference"]["path"]
    for files in map(_files, doc["brought"]):
        here = [path for file in files for path in (file, file + ".part") if os.path.isfile(path)]  # `.part`: a download that never ended
        if here and used.isdisjoint(map(os.path.realpath, files)):
            size, others = sum(map(os.path.getsize, here)), len(here) - 1
            total += size
            more = " e un altro file" if others == 1 else " e altri %d file" % others if others else ""
            lines.append("`%s`%s (%s)%s" % (here[0], more, choose._gb(size), ": l'originale, che è servito per il confronto" if files[0] == original else ""))
    if not lines:
        return []
    needed = "" if doc["state"] in ("done", "failed", "stopped") else " se vai avanti servono ancora, e"
    return [*lines, "In tutto %s, scaricati e non installati:%s si tolgono soltanto se lo scegli tu" % (choose._gb(total), needed)]


def _to_try(doc: dict, found: campaign.Campaign | None, adoption: dict | None) -> list[str]:
    lines = []
    if doc["state"] == "done" and adoption:
        slug, engine = found.state["slug"], adoption["start"]["engine"]
        if (engine in families.SECTIONS or engine in families.TABLE_OF) and os.path.isfile(os.path.join(found.dir, "profile", "PROFILE.json")):
            lines.append("Altra velocità, dal codice del motore: `scripts/overgear families %s`" % slug)
        untried = [what for name, what in UNTRIED.items() if found.state["phases"][name]["status"] == "skipped"]
        if untried and not (found._read_json("improve", "IMPROVE.json") or {}).get("runs"):  # the loop looks at both
            lines.append("Non provato: %s" % choose._and(untried))
    if found:
        lines += upgradeengines.open_bugs(found)
    left = (doc["bump"] or {}).get("left")
    if left:
        lines.append("Del motore nuovo %s da aggiornare a mano: `%s`" % ("resta una riga di testo" if left == 1 else "restano %d righe di testo" % left,
                                                                         os.path.join(bumpfile.bump_dir(doc["bump"]["id"]), bumpfile.REPORT_FILE)))
    return lines


def _brain(doc: dict) -> list[str]:
    """How the check of the model as overgear's brain ended, once one was made."""
    check = doc["brain"]
    if not check:
        return []
    model, old, why = check["model"], check["old"] or "nessuno", " (%s)" % " ".join(check["why"].split()) if check["why"] else ""
    if check["state"] == "done":
        return ["Il cervello di overgear è %s" % model, *(["Per tornare indietro: `scripts/overgear brain set %s`" % old] if check["old"] else [])]
    if check["state"] == "kept":
        return ["Il cervello di overgear resta %s: %s non ha superato la prova%s" % (old, model, why)]
    if check["state"] != "stopped":
        return ["La prova di %s come cervello di overgear non è finita" % model]
    if check["switched_at"]:
        return ["Il cervello di overgear è %s, ma la sua prova si è fermata%s" % (model, why), "Per finirla: `scripts/overgear brain set --resume %s`" % check["id"]]
    return ["Il cervello di overgear resta %s: la prova di %s non è stata fatta%s" % (old, model, why), "Per farla: `scripts/overgear brain set %s`" % model]


# ------------------------------------------------------------------ the report

def text(directory: str, doc: dict) -> str:
    """The report of the upgrade in `directory`, whose record is `doc`."""
    found, adoption = _campaign(doc), adopted(doc)
    sections = {"installed": _installed(doc, found, adoption) if adoption else [], "speed": _speed(doc, found, adoption) if adoption else [], "works": upgradeengines.said(doc["works"]) if adoption else [],
                "decisions": _decisions(doc, found, adoption), "failed": _failed(directory, doc),
                "disk": _disk(doc, found, adoption), "to_try": _to_try(doc, found, adoption), "brain": _brain(doc)}
    values = {name: "\n".join("- " + line for line in lines) for name, lines in sections.items()}
    asked, *lines = question(doc) or [""]
    if lines:
        words, command = lines.pop().split(": ", 1)
        asked = "\n".join([asked, "", *lines, "", "%s: `%s`" % (words, command)])
    values.update(title=title(doc), state=state(doc), question=asked)
    with open(TEMPLATE, encoding="utf-8") as stream:
        whole = adopt.render(stream.read(), values, tuple(values), TEMPLATE)
    return re.sub(r"^## .+\n\s*(?=^## |\Z)", "", whole, flags=re.MULTILINE).rstrip("\n") + "\n"


def write(directory: str, doc: dict) -> str:
    """Write the report of the upgrade in `directory`, whose record is `doc`, and return its path."""
    path = os.path.join(directory, REPORT_FILE)
    fsio.write_text(path, text(directory, doc))
    return path

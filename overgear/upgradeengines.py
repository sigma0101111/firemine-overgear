"""What an upgrade does with engines that age and with a card that does not answer: which release of an engine is tried again after one that failed, when an engine is given back, when a
model repeats itself with every engine, and the one real tool call after each adoption. `overgear.upgrade` asks and carries it out; nothing here changes the record of an upgrade.

**A release that failed is not tried again** (`doc["aged"]`, `released`). It failed when its bump was refused or taken back, or when the model repeats itself without end on it. What takes its place is the newest
release, and only one that is `RETRY_RELEASE_DAYS` or more younger: the upstream makes several a day.

**The works check** (`doc["works"]`, `tried`): `overgear.brain`'s check of the model that was adopted. It is no condition of the installation. One that judged nothing (`unjudged`) is made
again by a run of the upgrade that has ended, which `overgear.again` starts when nothing else is to be done.

**A card that does not answer** (`stuck`) is cured by a restart alone, so an upgrade that waits for one makes no step before the PC was started again (`same_boot`)."""

from __future__ import annotations

import os
from collections.abc import Callable
from datetime import datetime, timedelta

from firemine import supervisor
from overgear import arms, bumpfile, campaign, launcher, paths, powerlog, scout, trees

FAMILY = "llama-next"  # the engine that is moved for a new architecture: it has none of firemine's patches, so nothing has to be carried to the new release
RETRY_RELEASE_DAYS = 7
ADOPT_BREAKS = 2  # how often an adoption stops half way before the engine is given back
MAX_BUGS = 5
WORKS = "Provo il modello con uno strumento vero"  # the step `works`, which comes after the adoption
CARD = "Aspetto che la scheda video risponda: riavvia il PC."
REPEATS = "Aspetto un motore più nuovo: con quello di oggi il modello ripete le stesse parole senza fine."


# ------------------------------------------------------------------ the releases

def _date(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone()


def released(aged: dict, note: Callable[[str], None]) -> dict | None:
    """The newest release of `FAMILY` (`bumpfile.resolve`) when it may be tried in place of the one that failed (`aged`: its `pin`, and its `date`, None for the one that the build script names), else None: there is none that
    is `RETRY_RELEASE_DAYS` younger, or the upstream does not answer. `note` gets why, for the journal."""
    try:
        mirror = scout.mirror(FAMILY, note)
        found = bumpfile.resolve(FAMILY, mirror)
        date = aged["date"] or scout._git(mirror, "log", "-1", "--no-show-signature", "--format=%cI", aged["pin"]).strip()
    except (bumpfile.BumpError, scout.ScoutError, trees.TreeError, OSError) as error:
        note(str(error))
        return None
    if _date(found["date"]) - _date(date) < timedelta(days=RETRY_RELEASE_DAYS):
        note("%s of %s is not tried: the release that failed is of %s, less than %d days older" % (found["ref"], found["date"], date, RETRY_RELEASE_DAYS))
        return None
    return found


def repeats(result: dict | None) -> bool:
    """Whether every arm of the baseline (its RESULT.json) failed because the model repeats itself without end."""
    every = list(((result or {}).get("arms") or {}).values())
    return bool(every) and all(arms.repeats_itself(arm["failed"]) for arm in every)


def only_the_family(rows: dict) -> bool:
    """Whether no engine but those of `FAMILY` reads the model, by its rows of the launcher's matrix: a newer release can cure it only then."""
    return {scout.engine_family(name) for name, row in rows.items() if row["supported"]} == {FAMILY}


# ------------------------------------------------------------------ the card

def stuck(text: str, config: dict) -> bool:
    """Whether the card does not answer: a step that failed says so in `text`, or the launcher does."""
    if supervisor.CARD_STUCK in text or "card_stuck" in text:
        return True
    return (launcher._engine_status(launcher.launcher_url(config), config.get("api_key")) or {}).get("state") == "stuck"


def same_boot(doc: dict) -> bool:
    """Whether the upgrade waits for the card, and the PC was not started again since."""
    wait = doc["wait"]
    return bool(wait) and wait["what"] == "card" and wait["boot_id"] is not None and wait["boot_id"] == powerlog.boot_id()


# ------------------------------------------------------------------ the works check

def tried(check: dict | None) -> dict:
    """`works` of the record of an upgrade, from BRAIN.json of the check: `{"id", "model", "passed", "why"}`, `passed` None when nothing was judged."""
    check = check or {}
    works = check.get("works") or {}
    return {"id": check.get("id"), "model": check.get("model"), "passed": works.get("passed"), "why": works["why"] if works else check.get("why")}


def check(works: dict | None, model: str, config: dict, note: Callable[[str], None], begun: Callable[[dict], None]) -> dict:
    """Make the works check of the adopted `model`, or go on with the one that `works` names and a pause cut. `begun` gets the check before it starts. What stops it is no failure of the upgrade, whatever it is."""
    from overgear import brain  # here, as in `upgrade`: `brain` needs the exams and all that they import

    works = works or {"id": None, "model": model, "passed": None, "why": None}
    try:
        if works["id"] is None:
            works = {**works, "id": brain.new(brain.resolve(model, config), config)}
            begun(works)
        return tried(brain.run(works["id"], config, note, check_only=True))
    except Exception as error:
        note(str(error))
        return {**works, "why": getattr(error, "why", None) or "errore del programma (%s)" % error}


def said(works: dict | None) -> list[str]:
    """The line of the report about the check, and what the step says."""
    if not works:
        return []
    why = " (%s)" % " ".join(works["why"].split()) if works["why"] else ""
    if works["passed"]:
        return ["Prova di funzionamento superata: ha usato uno strumento e ha risposto."]
    if works["passed"] is None:
        return ["Prova di funzionamento non fatta%s: la rifaccio stanotte." % why]
    return ["Prova di funzionamento non superata%s: resta installato per la chat, e overgear non lo userà per il codice." % why]


def unjudged(doc: dict) -> bool:
    """Whether the works check of an upgrade that has ended judged nothing, and no other command has judged the model since it was adopted: `upgrade --continue` has it made again when it has nothing else to do."""
    from overgear import brain, upgradereport

    works, adoption = doc.get("works"), upgradereport.adopted(doc) if doc["state"] == "done" else None
    if not works or works["passed"] is not None or not adoption:
        return False
    return not brain.judged_since(works["model"], os.path.getmtime(os.path.join(paths.campaign_root(), doc["slug"], campaign.ADOPTED_FILE)))


# ------------------------------------------------------------------ the report

def open_bugs(found: campaign.Campaign) -> list[str]:
    """The open bugs that the phase `engines` found for an architecture that is new here (`issues` of ENGINES.json), one line each. The titles are the words of strangers."""
    report = found._read_json("engines", "ENGINES.json") or {}
    bugs = [bug for entry in (report.get("issues") or {}).values() for bug in entry["issues"]]
    return ["Problemi aperti su %s nel motore: %s (%s)" % (report["arch"], " ".join(bug["title"].split()), bug["url"]) for bug in bugs[:MAX_BUGS]]

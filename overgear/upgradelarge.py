"""What an upgrade does with a file that is larger than the memory (`overgear.find.fit`: `disk`). `overgear.upgrade` calls these functions; each but `his_yes` takes its runner.

- `question`: what to raise when every file that may be installed is one. The header of the smallest is read on the site: a mixture of experts is the question `large`, with the speed to expect; of a dense model every token
  needs all of it, and a smaller file is waited for.
- `taken`: whether he took one. No original is fetched for it and no duel is made: that would read the file from the disk for every token that it scores. `his_yes` is his answer, for the decision that says so."""

from __future__ import annotations

import contextlib

from firemine import classify
from overgear import choose, find, upgrade

WHY = "il file è più grande della memoria, e per il confronto andrebbe riletto dal disco a ogni parola"
NO_DUEL = "Questo file è più grande della memoria: non lo confronto con l'originale, perché andrebbe riletto dal disco a ogni parola."


def _speed(runner: upgrade.Runner, descriptor: dict) -> float | None:
    """The tokens a second to expect of a mixture of experts (`choose.from_disk`), None when its header does not say how many of them a token uses."""
    used, count = descriptor["params"]["num_experts_per_tok"], descriptor["params"]["num_experts"]
    return choose.from_disk(descriptor["bytes"]["experts"], used, count, *find.machine_bytes(runner.config)) if used and count else None


def question(runner: upgrade.Runner, items: list) -> Exception:
    """What to raise about `items`, files of the model that only the disk holds, in the order to look at them: the first whose header can be read is the one that he is asked about. One whose header says no speed is asked
    about without it (`Runner._slow`)."""
    for item in items:
        try:
            descriptor = runner._on_the_site(item)
        except (find.FindError, classify.Rejection) as why:
            runner.dossier.journal("header", "%s: %s" % (choose._place(item), why))
            runner.doc["refused"].append(choose._place(item))
            continue
        size, quant = choose._gb(item["size"]), runner.doc["asked"]["quant"]
        if not descriptor["moe"] and not descriptor["media"]:
            return upgrade.Waits("context", "Aspetto un file più piccolo di «%s»: il più piccolo è di %s, e a ogni parola andrebbe riletto tutto dal disco." % (
                runner.doc["model"], choose._gb(min(each["size"] for each in items))), again="find")
        speed = None if descriptor["media"] else _speed(runner, descriptor)
        if speed is None:
            return runner._slow(item)
        download = "già scaricato, %s" % size if choose._place(item) in runner._on_disk(runner._same()) else "%s da scaricare" % size
        return upgrade.Ask("large", "«%s» è più grande della memoria: a ogni parola una parte va letta dal disco (%s).%s" % (
            runner.doc["asked"]["words"], download, " Il file è in %s, non in %s." % (choose._word(item["quant"]), quant) if quant and not runner._is_his(item) else ""),
                           [("Sì, a meno di 1 token al secondo" if speed < 1 else "Sì, a circa %s token al secondo" % choose._number(speed), {"large": choose._place(item)})])
    return upgrade.Waits("context", upgrade.NO_FILE, again="find")


def taken(runner: upgrade.Runner) -> bool:
    """Whether the file that he took although it is slow (`asked.large`) is larger than the memory."""
    asked = runner.doc["asked"]
    if not asked["large"]:
        return False
    if asked["path"]:
        with contextlib.suppress(classify.Rejection, OSError):  # a file that is gone is what the next step says
            return find.fit(runner._descriptor(asked["path"])["bytes"]["files"], *find.machine_bytes(runner.config)) == "disk"
        return False
    return any(choose._place(item) == asked["large"] and item["fit"] == "disk" for item in runner._offered())


def his_yes(doc: dict) -> str | None:
    """The text of his answer that took a slow file, the last one."""
    said = [given["text"] for given in doc["answered"] if given["what"] == "large" and given["text"].startswith("Sì,") or given["what"] == "context" and given["text"].endswith(upgrade.SLOWLY)]
    return said[-1] if said else None

"""What an upgrade does with a name that no repository has: people say Mistral 5 Nano, and its maker calls it `NemoChonk-Nano-95B-A7B-Preview`. `overgear.upgrade` calls these functions; each that asks something takes its runner.

- `by_card`: the question `name`, with the models whose cards say his words (`overgear.find.by_card`). It is a question also when it is one model: the site said it, and not he.
- `keep` and `chosen`: his answer, in `<lab>/finds/NAMES.json`, `{<his words, lower case>: <the id of a repository>}`. The same words are that repository from then on, until the site has it no more."""

from __future__ import annotations

import json
import os

from overgear import find, fsio, hf, upgrade

NAMES_FILE = "NAMES.json"
ONLY_THE_NAME = "Scrivi solo il nome del modello, senza contesto né altre parole."  # a word more, and no card says them all: he would wait for a model that is out


def _path() -> str:
    return os.path.join(find.find_root(), NAMES_FILE)


def _names() -> dict:
    """What the file holds; nothing when it is not there or cannot be read: he is asked once more then."""
    try:
        with open(_path(), encoding="utf-8") as stream:
            names = json.load(stream)
    except (OSError, ValueError):
        return {}
    return {words: repo for words, repo in names.items() if isinstance(repo, str) and hf.REPOSITORY.fullmatch(repo)} if isinstance(names, dict) else {}


def keep(words: str, repo: str) -> None:
    """Write that his `words` mean the repository `repo`. The caller holds the lock of the answers."""
    os.makedirs(find.find_root(), exist_ok=True)
    fsio.write_json(_path(), {**_names(), words.lower(): repo})


def chosen(runner: upgrade.Runner) -> str | None:
    """The repository that he said that his words mean, None when he never did or the site shows it no more."""
    repo = _names().get(runner.doc["asked"]["words"].lower())
    if repo is None:
        return None
    with runner._asking():
        return repo if find._shown(hf.revision, repo, hf.BASE_URL) else None


def by_card(runner: upgrade.Runner) -> upgrade.Ask | None:
    """The question which of the models that the cards lead to is the one that he means, None when they lead to none. A search of the cards that did not answer is waited for, as the whole site is: he could answer nothing."""
    words = runner.doc["asked"]["words"]
    with runner._asking():
        try:
            found = find.by_card(words, hf.BASE_URL)
        except hf.HfError as error:
            if upgrade.answers(error):
                raise
            runner.dossier.journal("cards", str(error))
            raise upgrade.Waits("site", upgrade.SILENT) from None
    if not found:
        return None
    runner.dossier.journal("cards", "%s: %s" % (words, ", ".join(each["id"] for each in found)))
    says = "Quale di questi è «%s»?" if len(found) > 1 else "È questo il modello che chiami «%s»?"
    return upgrade.Ask("name", says % words, [(upgrade.called(each["id"], each["size"], each["date"]), {"words": each["id"]}) for each in found], by_card=words)

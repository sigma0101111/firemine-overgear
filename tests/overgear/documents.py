"""The documents of overgear as the tests read them (`overgear/docs`). A subject is one file with a short index, `NAME.md`, and the parts in the folder of its name: `doc("REFERENCE.md")` is
all of it, `section` one heading of it with what is under it, whichever part it is in. So a test names the subject and the heading, and a part may move to another file."""

from __future__ import annotations

import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DOCS = os.path.join(REPO, "overgear", "docs")


def slurp(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def parts(name: str) -> list[str]:
    """The files of a subject, from `overgear/docs`: `NAME.md`, then those of the folder `name/` in their order."""
    folder = name[:-len(".md")].lower()
    path = os.path.join(DOCS, folder)
    return [name, *(sorted("%s/%s" % (folder, each) for each in os.listdir(path) if each.endswith(".md")) if os.path.isdir(path) else ())]


def every() -> list[str]:
    """Every document, from `overgear/docs`."""
    return [part for name in sorted(os.listdir(DOCS)) if name.endswith(".md") for part in parts(name)]


def doc(name: str) -> str:
    """The whole text of a subject (`REFERENCE.md`), or of one of its parts (`reference/find.md`)."""
    return "\n".join(slurp(os.path.join(DOCS, part)) for part in ([name] if "/" in name else parts(name)))


def flat(text: str) -> str:
    """The text with every run of spaces and line ends as one space: where a line is broken says nothing."""
    return " ".join(text.split())


def headings(text: str) -> list[tuple[int, int, str]]:
    """`(line, level, words)` of each heading; a `#` line of a code block is none."""
    found, fenced = [], False
    for number, line in enumerate(text.split("\n")):
        if line.lstrip().startswith("```"):
            fenced = not fenced
        match = None if fenced else re.fullmatch(r"(#{1,6}) +(.*?) *", line)
        if match:
            found.append((number, len(match.group(1)), match.group(2)))
    return found


def slug_of(heading: str) -> str:
    """The anchor GitHub gives a heading: lowercase, backticks and punctuation gone, spaces turned into hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower().replace("`", "")).replace(" ", "-")


def anchors(path: str) -> set[str]:
    return {slug_of(words) for _, _, words in headings(slurp(path))}


def section(name: str, heading: str) -> str:
    """The text of `heading` (its words, without the `#`) in the subject `name`, its own line first, up to the next heading of the same or a higher level in its file. AssertionError when no part has it, or two do."""
    found = []
    for part in ([name] if "/" in name else parts(name)):
        text = slurp(os.path.join(DOCS, part))
        lines, heads = text.split("\n"), headings(text)
        for index, (start, level, words) in enumerate(heads):
            if words == heading:
                end = next((line for line, other, _ in heads[index + 1:] if other <= level), len(lines))
                found.append("\n".join(lines[start:end]) + "\n")
    assert len(found) == 1, "%s has the heading %r %d times" % (name, heading, len(found))
    return found[0]


_ITEM = re.compile(r"( *)(?:[-*+]|\d+[.)]) +(.*)")


def _bare(text: str) -> str:
    return flat(text).replace("**", "")


def items(name: str) -> list[str]:
    """Every item of the lists and every row of the tables of a subject, each flat and without the marks of bold. An item has the items that it holds; a row begins and ends with its border."""
    found = []
    for part in ([name] if "/" in name else parts(name)):
        lines = slurp(os.path.join(DOCS, part)).split("\n")
        for index, line in enumerate(lines):
            match = _ITEM.fullmatch(line)
            if line.lstrip().startswith("|"):
                found.append(_bare(line))
            elif match:
                inside, last = len(match.group(1)), index
                for number in range(index + 1, len(lines)):
                    if lines[number].strip():
                        if len(lines[number]) - len(lines[number].lstrip()) <= inside:
                            break
                        last = number
                found.append(_bare("\n".join([match.group(2), *lines[index + 1:last + 1]])))
    return found


def item(name: str, start: str) -> str:
    """The one item or row of a subject that begins with these words (`items`). AssertionError when there is none, or more than one."""
    found = [each for each in items(name) if each.removeprefix("| ").startswith(_bare(start))]
    assert len(found) == 1, "%s has %d items that begin with %r" % (name, len(found), start)
    return found[0]

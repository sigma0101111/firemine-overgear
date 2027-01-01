"""How hard a model thinks: the words that its chat template accepts as `reasoning_effort`, and which of them a client's word becomes.

Every template has a vocabulary of its own and may raise an exception for any other word. It is read in the text of the template, which writes the words as a list
(`['low', 'high', 'max']`) or as the keys of a map (`{'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}`): a new model needs no table here.
"""
from __future__ import annotations

import re

EFFORTS = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max")  # lowest first
NO_THINKING = ("none", "off")
LITTLE, MUCH = set(EFFORTS[:4]), set(EFFORTS[5:])  # up to `low`, and from `high`: a vocabulary has a word of each

_WORD = r"""['"]([a-z]+)['"]"""
_VALUE = r"""\s*:\s*(?:'[^']*'|"[^"]*"|[^\s'",:()\[\]{}]+)"""  # what follows a key of a map: a number, a string or a name
_LIST = r"[\[(]\s*{0}(?:\s*,\s*{0})+\s*,?\s*[\])]".format(_WORD)
_MAP = r"\{{\s*{0}(?:\s*,\s*{0})+\s*,?\s*\}}".format(_WORD + _VALUE)
_LITERAL = re.compile("%s|%s" % (_LIST, _MAP))
_ENTRY = re.compile("%s(?:%s)?" % (_WORD, _VALUE))
_USED = re.compile(r"\breasoning_effort\b")


def words(template: str | None) -> list[str]:
    """The words that the template accepts, in its own order: those of the first list, tuple or map in its text that is made of words of `EFFORTS` alone and has one for little
    thinking and one for much (`LITTLE`, `MUCH`). A literal with only one of the two is a test of a part of the words and no vocabulary: Solar Open's template writes an empty
    thought `in ["low", "minimal"]` and takes any other word too, so a model that was asked in those two alone would never think. [] for no template, for one that does not use
    `reasoning_effort`, and for one that uses it and lists no vocabulary: a request then goes on as it came."""
    if not template or not _USED.search(template):
        return []
    for literal in _LITERAL.finditer(template):
        found = list(dict.fromkeys(_ENTRY.findall(literal.group())))
        if set(found) <= set(EFFORTS) and LITTLE & set(found) and MUCH & set(found):
            return found
    return []


def nearest(effort, known: list[str]) -> str | None:
    """The word of `known` (`words`) that a client's `effort` becomes: the same word, in any case, else the one nearest to it in `EFFORTS`, of two equally near the higher. `none` and
    `off` are never the nearest: who asks for little thinking does not ask for none. None for no `known`, for no `effort` and for one that is no word of `EFFORTS`."""
    word = effort.lower() if isinstance(effort, str) else None
    if word in known:
        return word
    if word not in EFFORTS:
        return None
    levels = [level for level in reversed(EFFORTS) if level in known and level not in NO_THINKING]  # the highest first: `min` takes the first of two equally near
    return min(levels, key=lambda level: abs(EFFORTS.index(level) - EFFORTS.index(word)), default=None)

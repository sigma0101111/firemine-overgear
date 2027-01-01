"""`plainfindings`: the reader of an engine that has no logger and no table of findings of its own, for `overgear.findings`: the HIP builds of llama.cpp, and Strata's engines but strata-nemochonk.

The section is `PROFILE.json["plain"]` (`overgear.profile.plain`): the start of the engine, as an arm that ran it recorded it, and nothing that was timed. So there are no parts, no floor and no room, and
no finding says what is slow: all are tries (`direction` `trial`), and the table is `overgear/findings/plain.json` for every such engine.

- `ladder_trial`: one finding for each knob of the engine's catalog (`overgear.knobs`) that applies to the start, has a `ladder` and keeps the answers (the class `bitwise` or `rounding`). Its cure is the knob along its ladder from
  the start's number on, and, when the catalog has numbers `below` too (`lower`), down from it. A knob without a ladder stays the screen's;
- `steps_trial`: the larger steps for a prompt that were measured of the start (`findbase.Reader.steps`), with the knob `short_ubatch`: its value is no number of a ladder;
- `unused_switch`: `overgear.findbase.rule_unused_switch`.

What a series said of an engine like this one before comes in by the recipes (`overgear.cookbook_advice`), not from here.
"""

from __future__ import annotations

from overgear import knobs
from overgear.findbase import Reader, rule_unused_switch

KEEPS_ANSWERS = ("bitwise", "rounding")


class PlainReader(Reader):
    """The section `plain` of PROFILE.json: the start, and no figure."""

    CLASSED = True

    def __init__(self, profile: dict, machine_facts: dict, intake: dict, groups: dict, table: dict, flags: dict | None = None):
        super().__init__(profile, machine_facts, intake, groups, table, flags)
        self.start = self.section["start"]

    def threads(self) -> int:
        """The CPU threads of the start when its options say them, else 1: no floor here is of them."""
        return self.start["options"].get("threads") or 1

    def parts(self) -> list:
        return []


def _rule_ladder_trial(ctx: PlainReader, entry: dict) -> list:
    hits, row = [], ctx.row()
    for knob in knobs.load(ctx.engine) if ctx.engine in knobs.ENGINES else []:
        ladder = knob.get("ladder")
        if not ladder or knob["exact"] not in KEEPS_ANSWERS or knobs.applicable(knob, ctx.engine, ctx.intake, row):
            continue
        now = knobs.ladder_number(knob, {"engine": ctx.engine, **ctx.start}, row, None)
        name = knobs.ladder_axis(ladder)[1]
        hits.append({"value": now, "fields": {"knob": knob["id"], "name": name, "now": "at %s" % now if now is not None else "without a number of its own", "lower": bool(ladder.get("below"))}})
    return hits


def _rule_steps_trial(ctx: PlainReader, entry: dict) -> list:
    return [{"value": ctx.steps, "fields": {"knob": "short_ubatch"}}] if ctx.steps else []


PlainReader.RULES = {"ladder_trial": _rule_ladder_trial, "steps_trial": _rule_steps_trial, "unused_switch": rule_unused_switch}

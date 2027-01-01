"""What a model's chat template says about thinking, and what the teacher-forced numbers must therefore score.

A model that thinks writes its reasoning between two markers (`<think>` and `</think>`, `[THINK]` and `[/THINK]`) before the answer. Whether the
requests can turn that off is the template's: Qwen's takes `enable_thinking=false` and then puts an empty thought into the prompt; Mistral 5 Nano's
(architecture `nemochonk`) has no switch at all, only `reasoning_effort` with the values low, high and max, so every reference continuation of its prompts
starts with `[THINK]`. The duel of 2026-12-18 asked for "thinking off", got reasoning, scored 64 tokens of it for each prompt and reported them under the names
`italiano` and `code`: none of the 1512 scored positions was an answer. This module is how the numerics find out, from the template, which of three things holds
(`analyze`, `decide`) and what each means for the reference (`describe`):

- `off`: the template has a switch that turns thinking off (`enable_thinking`, or a `reasoning_effort` that accepts `none` or `off`). The requests carry it
  (`request_kwargs`) and every reference continuation is an answer. A continuation that starts with the opening marker anyway is refused (`check_continuation`):
  the switch did not do what the template says.
- `forced`: the template has the markers and no switch. The model thinks, whatever the request says. The reference continuation is generated long enough to
  pass the closing marker and then some answer tokens, and the numbers have two parts, the thought and the answer (`thought_length`); a report names them so. A thought that has not closed
  after `thought_tokens_max` tokens gets its marker from `ref_tool` (`--thought`), and a report says for how many prompts (`closed_here`, `closed_text`). It names the prompts that
  have no answer, because the model ended before one (`unfinished`, `unanswered`).
- `none`: the template says nothing about thinking. The continuation is the answer.

The template is read from the GGUF header (`header_template`, through `firemine.gguf`) and from the server's `/props` when a server runs
(`overgear.numerics.make_ids`); the one the server renders with is the one that counts, and the record (`THINKING.json`) says which of the two it was.
"""

from __future__ import annotations

import hashlib
import re

from firemine import efforts, gguf

TEMPLATE_KEY = "tokenizer.chat_template"
OFF, FORCED, NONE = "off", "forced", "none"

_SWITCH = re.compile(r"\benable_thinking\b")
# A marker is a tag whose name holds `think`, `reason` or `thought`: `<think>`, `</think>`, `[THINK]`, `[/THINK]`, `<|think|>`.
_TAG = re.compile(r"(?P<lead><\|?|\[)(?P<slash>/?)(?P<name>[A-Za-z_]*(?:think|reason|thought)[A-Za-z_]*)(?P<tail>\|?>|\])", re.IGNORECASE)


class ThinkingError(ValueError):
    pass


def template_sha256(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def header_template(path: str) -> str | None:
    """The chat template in the header of the GGUF file at `path` (the first part of a split model), read through `firemine.gguf` without a tensor; None for a
    file that cannot be read as a GGUF or has no template."""
    try:
        found = gguf.read_file(path).metadata.get(TEMPLATE_KEY)
    except (OSError, gguf.GgufError):
        return None
    return found if isinstance(found, str) and found.strip() else None


def _efforts(template: str, caps: dict | None) -> list:
    """The `reasoning_effort` values the template accepts: llama.cpp's own list when the server gives it (`chat_template_caps`, which tries the values against the
    template), else those that its text lists (`firemine.efforts.words`)."""
    levels = caps.get("reasoning_effort_levels") if isinstance(caps, dict) else None
    if isinstance(levels, list) and all(isinstance(word, str) for word in levels):
        return list(levels)
    return efforts.words(template)


def _markers(template: str) -> tuple:
    """(the opening marker, the closing marker) of the reasoning in the template as it is written there, `(None, None)` when no name has both."""
    opening: dict = {}
    closing: dict = {}
    for found in _TAG.finditer(template):
        (closing if found.group("slash") else opening).setdefault(found.group("name").lower(), found.group(0))
    for name, text in opening.items():
        if name in closing:
            return text, closing[name]
    return None, None


def analyze(template: str | None, caps: dict | None = None) -> dict:
    """What the template says about thinking: {"switch": "enable_thinking" or None, "efforts": the `reasoning_effort` values it accepts, "off": the
    `chat_template_kwargs` that turn thinking off (`{"enable_thinking": False}`, `{"reasoning_effort": "none"}`) or None when it has none, "open", "close": the
    markers of the reasoning as the template writes them, or None}. `caps` is `chat_template_caps` of the server's `/props` (llama.cpp b13448 and after)."""
    text = template or ""
    switch = "enable_thinking" if _SWITCH.search(text) else None
    accepted = _efforts(text, caps)
    off = {"enable_thinking": False} if switch else None
    if off is None:
        for word in efforts.NO_THINKING:
            if word in accepted:
                off = {"reasoning_effort": word}
                break
    opening, closing = _markers(text)
    return {"switch": switch, "efforts": accepted, "off": off, "open": opening, "close": closing}


def decide(found: dict) -> str:
    """`OFF` when the template has a switch for thinking, else `FORCED` when it has the markers of a reasoning, else `NONE`."""
    if found["off"] is not None:
        return OFF
    return FORCED if found["open"] and found["close"] else NONE


def request_kwargs(record: dict) -> dict:
    """The `chat_template_kwargs` of every request of the numerics: the switch that turns thinking off when there is one, nothing when there is none (a request
    that named an `enable_thinking` that the template does not read would only look as if it had done something)."""
    return dict(record["off"]) if record["mode"] == OFF else {}


def check_continuation(cont: list, record: dict, file: str) -> None:
    """ThinkingError when thinking was asked to be off and the reference's continuation `cont` starts with the opening marker: the switch of the template did not
    turn it off, and what was scored would again be reasoning under the name of an answer. `file` names the prompt."""
    if record["mode"] == OFF and record["open_id"] is not None and cont and cont[0] == record["open_id"]:
        raise ThinkingError("%s: the reference's continuation starts with %s (id %d) although the request turned thinking off with %s: the template's switch does "
                            "not turn it off, so every group would be reasoning, not answers" % (file, record["open"], record["open_id"], request_text(record)))


def request_text(record: dict) -> str:
    """The kwargs of `request_kwargs` as words: `enable_thinking=false`, `reasoning_effort=none`."""
    return ", ".join("%s=%s" % (key, str(value).lower() if isinstance(value, bool) else value) for key, value in request_kwargs(record).items())


def starts_with_thought(cont: list, record: dict) -> bool:
    """Whether the continuation `cont` is a reasoning: the template cannot turn thinking off and the continuation starts with the opening marker."""
    return record["mode"] == FORCED and record["open_id"] is not None and bool(cont) and cont[0] == record["open_id"]


def thought_length(cont: list, record: dict) -> int:
    """How many tokens at the start of `cont` are the thought: 0 when it is not a reasoning (`starts_with_thought`), else the tokens up to and including the closing
    marker (the decision to stop thinking belongs to the thought), or all of `cont` when the closing marker never came in the tokens that were generated."""
    if not starts_with_thought(cont, record):
        return 0
    try:
        return cont.index(record["close_id"]) + 1
    except ValueError:
        return len(cont)


def closes(rows: list, record: dict) -> dict:
    """`{prompt name: index of the closing marker in its continuation}` for the prompts whose continuation is a reasoning (`kl.by_part`'s `closes`), whether the model wrote the marker or
    `ref_tool` did. A thought that never closed has the index of the last token: all its points are the thought."""
    found = {}
    for row in rows:
        length = thought_length(row["cont"], record)
        if length:
            found[row["name"]] = length - 1
    return found


def unfinished(rows: list, record: dict) -> list:
    """The names of the prompts whose reasoning has no closing marker, because the model ended inside it: there is no answer to score."""
    return [row["name"] for row in rows if starts_with_thought(row["cont"], record) and record["close_id"] not in row["cont"]]


def closed_here(rows: list, record: dict) -> list:
    """The names of the prompts whose reasoning `ref_tool --thought` closed: their first closing marker is at the index `thought_tokens_max`, after as many tokens as a thought may have. A model that closes
    its thought by itself does it before."""
    return [row["name"] for row in rows if starts_with_thought(row["cont"], record) and record["close_id"] in row["cont"] and row["cont"].index(record["close_id"]) == record["thought_tokens_max"]]


def unanswered(rows: list, record: dict) -> list:
    """The names of the prompts whose reasoning closed and that have no answer all the same, because the model ended right after the marker: it is the last token of the continuation, whoever wrote it."""
    return [row["name"] for row in rows if record["close_id"] in row["cont"] and thought_length(row["cont"], record) == len(row["cont"])]


def answered_here(found: dict) -> list:
    """Of the names in `found["closed_here"]`, those that are not in `found["unanswered"]`: the prompts whose thought `ref_tool` closed and whose answer is scored. `found` is where a report keeps the names:
    `thinking` of NUMERICS.json and DUEL.json, `positions` of ENGINE-NUMERICS.json."""
    return [name for name in found["closed_here"] if name not in found["unanswered"]]


def closed_text(closed: int, prompts: int, limit: int) -> str:
    """The sentence of every report on the prompts that `answered_here` names: `closed` of the `prompts` that think, each with `limit` tokens of thought."""
    return "the thought of %d of %d prompts was closed by the tool after %d tokens, and the answer after it is scored" % (closed, prompts, limit)


def unanswered_text(names: list) -> str:
    """The sentence of every report on the prompts that `unanswered` names."""
    return "%d prompts have no answer, because the model ended right after the closing marker of their thought: %s" % (len(names), ", ".join(names))


def headline(record: dict) -> str:
    """One line of what the template says, for the progress of a run."""
    if record["mode"] == OFF:
        return "thinking is turned off with %s" % request_text(record)
    if record["mode"] == FORCED:
        return "the chat template cannot turn thinking off: the reference thinks between %s and %s" % (record["open"], record["close"])
    return "the chat template says nothing about thinking"


def describe(record: dict, answer_tokens: int) -> str:
    """What was scored, in words for a report: what the template says, and what the numbers are. `answer_tokens` is the length of the continuation (the answer
    that follows the closing marker, for a model that thinks whatever the request says)."""
    accepted = ", ".join(record["efforts"])
    if record["mode"] == OFF:
        return "Thinking is off: the chat template turns it off (`%s`), and the reference's continuations are answers." % request_text(record)
    if record["mode"] == FORCED:
        levels = " (`reasoning_effort` takes %s; the prompt carries the template's default)" % accepted if accepted else ""
        return ("Thinking cannot be turned off: the chat template has no switch for it%s, and the reference writes its reasoning between `%s` and `%s` before the answer. "
                "The continuation was generated past the closing marker (at most %d tokens of thought, then %d tokens of answer; `ref_tool` writes the marker of a thought that is longer) and the numbers are in "
                "two groups, the thought and the answer, which are never mixed under one name." % (levels, record["open"], record["close"], record["thought_tokens_max"], answer_tokens))
    return "The chat template says nothing about thinking: the reference's continuations are answers."

"""What the local model ("the brain") is asked while overgear writes an engine: values of the table, whether a key of the configuration matters, and the one part that no table describes.

The program does what has one right answer (`archtable`), and the judge alone says what is right (`archjudge`). What is left are closed questions to the launcher's model, one talk at a time. The brain has no tools and no session: it
reads one text, it answers with JSON or with the body of a function, and nothing in the answer is used before the program has looked at it. What a maker wrote stands in a question as text: his Python is read here and never imported.

- `Brain`: the launcher's model, asked in talks. A talk holds the card from its first question to its end, and each question is kept with its answer in `<directory>/brain/<n>-<name>.json`.
- `values`: where the search of the program ended wrong, at most six answers of at most six changes of the table. Each one is the beginning of another search.
- `key`: whether a key that nobody reads changes the numbers of the model.
- `block`: the one part of a model that no option describes, a body in C++ inside a file that the program writes (`skeleton`). It is read before it is compiled (`refused`), compiled in the box, and measured by the judge.
- `land`: a part that is right enters the family of the written engines: its patch, the build, one local commit.

The texts of the questions are `overgear/prompts/arch-*.md`. The files are in overgear/docs/REFERENCE.md."""

from __future__ import annotations

import ast
import contextlib
import fcntl
import glob
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import time
import types
from collections import namedtuple
from datetime import datetime

from overgear import archjudge, archs, archtable, drivers, fsio, launcher, quality, series, trees

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
FAMILY = "llama-fm"

# How long the launcher may take for one answer, and how many tokens an answer may have, its thoughts among them.
REQUEST_TIMEOUT_S = 1200.0
VALUE_TOKENS, KEY_TOKENS = 8192, 4096
# How long a talk that begins waits for a reservation of the GPU to go: a job that was killed lets its lock go at once, and the launcher drops its reservation at its next look.
RESERVATION_GRACE_S, RESERVATION_POLL_S = 15.0, 0.5

# How many answers `values` asks for, how many changes one may have, and the tries of the search that begins from it.
ANSWERS, CHANGES, TRIES = 6, 6, 60
KEY_ANSWERS = 2
# The most characters that a question may have, all its messages together: about a third as many tokens.
VALUES_LIMIT = 50000
# The most characters of what a question shows: the maker's Python, his configuration, what was tried, what the judge said, and an answer or a reply of a round before.
CODE_LIMIT, CONFIG_LIMIT, TRIED_LIMIT, SAID_LIMIT, ROUND_LIMIT = 8000, 6000, 3000, 4000, 3000


class ArchBrainError(ValueError):
    """The brain could not be asked, or what it wrote cannot be used. A wrong answer is no error: the judge says so, and the brain is told."""


class PartError(ArchBrainError):
    """A part that cannot be written, or does not enter the family, because of what it is: asked again, the answer is the same. What stops a landing with any other error has nothing against the part, which lands another day."""
    part_is_wrong = True


ERRORS = series.ERRORS + archjudge.ERRORS + (drivers.DriverError, ArchBrainError)


# ---------------------------------------------------------------- the brain

class Brain:
    """The local model (`drivers.brain`), asked through the launcher. Each question and its answer are kept in `<directory>/brain/`."""

    def __init__(self, config: dict, directory: str, note=print):
        self.config, self.directory, self.note = config, os.path.join(directory, "brain"), note
        self._held = self._model = None  # of the talk that is open: what it holds, and the model once the launcher serves it

    @contextlib.contextmanager
    def talk(self):
        """Questions that belong together. The GPU lock is taken at the first one and let go at the end of the `with`, with the engine that answered stopped (`launcher.guest`), so that nothing is measured beside it; a talk that asks nothing takes nothing."""
        with contextlib.ExitStack() as self._held:
            try:
                yield self
            finally:
                self._held = self._model = None

    def ask(self, name: str, messages: list[dict], max_tokens: int, temperature: float = 0.0, seed: int | None = None) -> str:
        """The answer to the last of `messages`, without the thoughts before it; empty when the tokens ended inside them. A question outside of a talk is a talk of its own."""
        if self._held is None:
            with self.talk():
                return self.ask(name, messages, max_tokens, temperature, seed)
        url, api_key = launcher.launcher_url(self.config), self.config.get("api_key")
        if self._model is None:
            model = drivers.brain(self.config)  # before the lock: without a brain there is nothing to wait for
            self._held.enter_context(series.gpu_lock(self.note))
            self._held.enter_context(launcher.guest(url, api_key, (model,), self.note))
            self._no_reservation(url, api_key, RESERVATION_GRACE_S)
            launcher.load_model(url, api_key, model, wait_s=launcher.load_wait_s(self.config))
            self._model = model
        else:
            self._no_reservation(url, api_key)
        body = {"model": self._model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "stream": False, **({} if seed is None else {"seed": seed})}
        began = time.monotonic()
        try:
            status, payload = launcher._post(url, "/v1/chat/completions", body, api_key, REQUEST_TIMEOUT_S)
        except OSError as error:
            raise ArchBrainError("the launcher at %s did not answer the question %s of %s: %s; look at it with scripts/firemine status" % (url, name, self._model, error)) from None
        if status != 200:
            raise launcher._error_of(status, payload)
        try:
            said = quality.answer_text(payload["choices"][0]["message"]).encode("utf-8", "replace").decode("utf-8")  # half a sign at the end of the tokens is no text
        except (KeyError, IndexError, TypeError, AttributeError):
            raise ArchBrainError("the answer of %s to the question %s has no message: %s" % (self._model, name, json.dumps(payload)[:200])) from None
        answer = "" if quality.thoughts_unclosed(said) else quality.judged_text(said)
        self._keep(name, {**body, "at": datetime.now().astimezone().isoformat(timespec="seconds"), "seconds": round(time.monotonic() - began, 1), "seed": seed, "thoughts": said[:len(said) - len(answer)], "answer": answer.strip()})
        return answer.strip()

    def _no_reservation(self, url: str, api_key: str | None, grace_s: float = 0.0) -> None:
        """Refuse to ask while the GPU is reserved at the launcher, by somebody who did not take the lock: the launcher would make the question wait for the end of it."""
        until = time.monotonic() + grace_s
        while held := launcher.gpu_reservation(url, api_key):
            if time.monotonic() >= until:
                raise ArchBrainError("the GPU is reserved by %s (%s), which has to end first; ask the brain again then" % (held.get("by"), held.get("reason")))
            time.sleep(RESERVATION_POLL_S)

    def _keep(self, name: str, asked: dict) -> None:
        os.makedirs(self.directory, exist_ok=True)
        numbers = [int(kept[1]) for kept in map(re.compile(r"(\d+)-.+\.json").fullmatch, os.listdir(self.directory)) if kept]
        fsio.write_json(os.path.join(self.directory, "%d-%s.json" % (max(numbers, default=0) + 1, name)), asked)


# ---------------------------------------------------------------- the texts

def _read(*path: str) -> str:
    with open(os.path.join(*path), encoding="utf-8") as handle:
        return handle.read()


def _read_json(*path: str):
    return json.loads(_read(*path))


def _question(name: str, **fields: str) -> str:
    """The text `overgear/prompts/<name>.md` with its `{{fields}}` filled."""
    return re.sub(r"\{\{(\w+)\}\}", lambda field: fields[field[1]], _read(PROMPTS, name + ".md")).strip()


def _short(text: str, most: int) -> str:
    """`text`, or as many of its first lines as `most` characters hold, and a word that says so."""
    return text if len(text) <= most else text[:most].rpartition("\n")[0] + "\n(the rest is left out)" if "\n" in text[:most] else text[:most] + " (the rest is left out)"


def _messages(question: str, rounds: list[tuple[str, str]], limit: int, each: int = ROUND_LIMIT) -> list[dict]:
    """What is sent: the question, and as many of the last answers, each with what the program said of it, as `limit` characters have room for. The last one is always there."""
    kept, room = [], limit - len(question)
    for answer, said in reversed(rounds):
        answer, said = _short(answer, each) or "(nothing)", _short(said, each)
        room -= len(answer) + len(said)
        if kept and room < 0:
            break
        kept[:0] = [{"role": "assistant", "content": answer}, {"role": "user", "content": said}]
    return [{"role": "user", "content": question}, *kept]


def _json_in(answer: str, kind: type):
    """The last JSON value of this kind (`list` or `dict`) in an answer, which may have a fence or sentences round it; None when there is none."""
    decoder, opening, found = json.JSONDecoder(), "[" if kind is list else "{", None
    at = answer.find(opening)
    while at >= 0:
        try:
            found, end = decoder.raw_decode(answer, at)
        except (ValueError, RecursionError):
            end = at + 1
        at = answer.find(opening, end)
    return found


def _configuration(directory: str) -> str:
    """The maker's configuration, a key in each line; a list with a value for each layer is cut."""
    def brief(value):
        if isinstance(value, dict):
            return {key: brief(inner) for key, inner in value.items()}
        return [*map(brief, value[:8]), "and so on, %d in all" % len(value)] if isinstance(value, list) and len(value) > 12 else value

    return _short("\n".join("%s = %s" % (key, json.dumps(brief(value), ensure_ascii=False)) for key, value in _read_json(directory, "config.json").items()), CONFIG_LIMIT)


# ---------------------------------------------------------------- the maker's Python, which is read and never run

def _cut(text: str, numbers: list[int], most: int) -> str:
    """The functions of a Python file that have the lines `numbers`, those of the first numbers first, each class of theirs with its name and its `__init__`, without what they say of themselves in words: as many as `most`
    characters hold. Of a function that does not fit, the lines round the number."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return ""
    lines, kinds, shown, room = text.split("\n"), (ast.FunctionDef, ast.AsyncFunctionDef), {}, most

    def show(node: ast.AST, number: int) -> None:
        """Keep the lines of a function, or what fits of them round `number`."""
        nonlocal room
        words = node.body[0] if ast.get_docstring(node) is not None else None
        said = range(words.lineno, words.end_lineno + 1) if words else ()
        for line in sorted(set(range(node.lineno, node.end_lineno + 1)) - set(said) - set(shown), key=lambda line: abs(line - number)):
            room -= len(lines[line - 1]) + 1
            if room < 0:
                break
            shown[line] = lines[line - 1]

    for number in numbers:
        for top in tree.body:
            if not top.lineno <= number <= top.end_lineno:
                continue
            if isinstance(top, ast.ClassDef):
                shown[top.lineno] = lines[top.lineno - 1]
                inside = [node for node in top.body if isinstance(node, kinds)]
                for node in [node for node in inside if node.lineno <= number <= node.end_lineno] + [node for node in inside if node.name == "__init__"]:
                    show(node, number)
            elif isinstance(top, kinds):
                show(top, number)
    parts, before = [], None
    for line in sorted(shown):
        if before is not None and line != before + 1:
            parts.append("")
        parts.append(shown[line])
        before = line
    return "\n".join(parts)


def _makers_lines(env, maker: str, directory: str, places: list[tuple[str, int]], most: int) -> str:
    """What the maker's program has at these places (`file name`, `line`), the most important first: the functions round them, file by file."""
    texts = []
    for name in dict.fromkeys(name for name, _ in places):
        room = most - sum(map(len, texts))
        cut = _cut(archtable.makers_file(env, maker, directory, name), [line for file, line in places if file == name], room - len(name) - 3) if room > 0 else ""
        if cut:
            texts.append("# %s\n%s" % (name, cut))
    return "\n\n".join(texts) or "(none)"


def _places_in(message: str) -> list[tuple[str, int]]:
    """The places that a message of the judge names (`file.py:line` at the beginning of a line of its own), in its order: the maker's lines whose numbers the graph has not."""
    return [(name, int(line)) for name, line in re.findall(r"^\s*([\w.-]+\.py):(\d+)\b", message, re.MULTILINE)]


# ---------------------------------------------------------------- where the numbers part

def _points() -> tuple[str, ...]:
    """The points of a layer that the judge compares, in the order of the graph. They are his, and his file needs numpy: it is read here, not imported."""
    return next(ast.literal_eval(node.value) for node in ast.parse(_read(archjudge.JUDGE, "compare.py")).body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "POINTS")


def _reached(verdict: dict) -> tuple:
    """How far the numbers are right by a verdict, to be compared with those of another table or body: the model, the layer, the point in it, and then the smaller error. Below all are those that gave no numbers at all."""
    if verdict["passed"] or verdict["error"] is None:
        return (2,) if verdict["passed"] else (0,)
    points, layer, point = _points(), verdict["layer"], verdict["point"]
    return (1, archjudge.MODELS.index(verdict["model"]), float("inf") if layer is None else layer, points.index(point) if point in points else len(points), -verdict["error"])


def _where(verdict: dict) -> str:
    """The place where the numbers part, in words. The first of the two small models has the maker's sizes made small, and in the second his other numbers are moved too."""
    layer, point = verdict["layer"], verdict["point"]
    return "%s%s, error %.2g%s" % ("after the last layer" if layer is None else "in layer %d" % layer, ", at the point `%s` of the graph" % point if point else "", verdict["error"],
                                   "" if verdict["model"] == archjudge.MODELS[0] else ", on the second small model alone (the first is right: a number is written down where an expression belongs)")


# ---------------------------------------------------------------- values of the table

def values(brain, env, engine, maker: str, found: dict, directory: str) -> dict:
    """What the brain finds where the search of the program did not (`found`, a result of `archtable.search`): the best result, which has the same form, with its table in `<directory>/table.json` and itself in `TABLE.json`.

    At most `ANSWERS` answers, each a list of changes of the best table so far; what an answer changes is the beginning of a search of `TRIES` tries. An answer that cannot be read, an option that does not exist, a value that was
    tried and one that the converter refuses go back with the reason. A search that got further begins the talk again, with its table and its place."""
    options, judged, start = _read_json(trees.FAMILIES[FAMILY].patch_dir, "options.json"), os.path.join(directory, "verdict"), os.path.join(directory, "start.json")
    paths = [os.path.join(directory, name) for name in ("table.json", "TABLE.json")]

    def searched(changed: dict) -> tuple[dict | None, dict]:
        """What the search finds from a changed table, and what the judge says of the table that it left: of the changed one, when nothing gave numbers."""
        fsio.write_json(start, changed)
        try:
            got = archtable.search(env, engine, maker, directory, start=start, most=TRIES)
        except ValueError as error:
            return None, {"passed": None, "error": None, "message": str(error)}
        return got, archjudge.verdict(env, engine, maker, paths[0] if got["passed"] or got["end"]["error"] is not None else start, judged)

    best, at, kept, measured, question = found, archjudge.verdict(env, engine, maker, paths[0], judged), [_read(path) for path in paths], [], None
    try:
        with brain.talk():
            for _ in range(ANSWERS):
                if question is None:
                    now, rounds = json.loads(kept[0]), []
                    measured.append(now)
                    question = _values_question(env, maker, directory, options, at, now["options"], best["tried"])
                answer = brain.ask("value", _messages(question, rounds, VALUES_LIMIT), VALUE_TOKENS)
                changes, why = _changes(answer, {option["name"] for option in options["options"]}, best["tried"])
                changed = {**now, "options": {**now["options"], **changes}}
                if not why and changed in measured:
                    why = "The table that these changes give was measured already. Answer with others."
                if not why:
                    measured.append(changed)
                    got, verdict = searched(changed)
                    if _reached(verdict) > _reached(at):
                        best, at, kept, question = got, verdict, [_read(path) for path in paths], None
                        if verdict["passed"]:
                            break
                        continue
                    if verdict["error"] is None:
                        why = "The converter refuses the table with these changes: %s\nThey are taken back. Answer with others, or with the same and what is missing." % verdict["message"]
                    else:
                        why = "With these changes the numbers part %s. That is not further than before (%s), so they are taken back. Answer with others." % (_where(verdict), _where(at))
                rounds.append((answer, why))
    finally:
        _put_back(paths, kept)
    return best


def _put_back(paths: list[str], kept: list[str]) -> None:
    for path, text in zip(paths, kept):
        fsio.write_text(path, text)


def _changes(answer: str, names: set[str], tried: dict) -> tuple[dict, str | None]:
    """The changes of an answer, `{option: value}`, and None; or why they are none. What a value may be is the converter's to say."""
    said = _json_in(answer, list)
    if not said or len(said) > CHANGES or not all(isinstance(change, dict) and set(change) == {"option", "value"} and isinstance(change["option"], str) for change in said):
        return {}, "That is not the form of an answer. Answer with JSON alone, a list of one to %d changes: [{\"option\": \"<name>\", \"value\": <value>}]" % CHANGES
    changes = {change["option"]: change["value"] for change in said}
    unknown = [name for name in changes if name not in names]
    if unknown:
        return {}, "There is no option %s. Use the names of the list." % ", ".join(json.dumps(name) for name in unknown)
    if len(changes) == 1 and all(value in tried.get(name, []) for name, value in changes.items()):
        return {}, "That value was tried already, alone, and did not help. Answer with another one, or with more changes at once."
    return changes, None


def _values_question(env, maker: str, directory: str, options: dict, verdict: dict, now: dict, tried: dict) -> str:
    """The question about the values: where the numbers part, the maker's lines there, his configuration, the table, what was tried, and every option, those that act on the place first."""
    kinds = {"u32": "a whole number", "f32": "a number", "bool": "true or false", "str": "a word"}
    first = options["by_point"].get((verdict.get("point") or "").replace("Kcur", "Qcur"), [])  # the keys go through the steps of the queries

    def line(option: dict) -> str:
        allowed = option["values"]
        if isinstance(allowed, dict):
            allowed = ", ".join('"%s": %s' % pair for pair in allowed.items())
        return "- `%s` (%s; %s): %s. Values: %s. It exists when: %s." % (option["name"], kinds.get(option["kind"], option["kind"]), option["layers"], option["what"], allowed, option["needed_when"])

    place = "There are no numbers yet, because the step `%s` stopped." % verdict["step"] if verdict["error"] is None else "The numbers part %s." % _where(verdict)
    return _question("arch-value", where="%s\n\n%s" % (place, _short(verdict["message"], SAID_LIMIT)),
                     code=_makers_lines(env, maker, directory, _places_in(verdict["message"]), CODE_LIMIT), config=_configuration(directory), table=json.dumps(now),
                     tried=_short("\n".join("- `%s`: %s" % (option, ", ".join(map(json.dumps, values))) for option, values in tried.items()), TRIED_LIMIT) or "(none)",
                     options="\n".join([*(["Those that act on the place where the numbers part:"] if first else []), *(line(option) for name in first for option in options["options"] if option["name"] == name),
                                        *(["", "The others:"] if first else []), *(line(option) for option in options["options"] if option["name"] not in first)]))


# ---------------------------------------------------------------- a key of the configuration

def key(brain, item: dict, source_dir: str) -> dict:
    """Whether a key that nobody reads changes the numbers of the model: `{"matters", "why"}` for one `doubt` of `archtable.keys` (`KEYS.json`). A key that does not matter is answered, `by` the `brain`, and its `why` is the brain's.
    One that matters stays a doubt, and so does one of which the brain gives no answer that can be read."""
    question = _question("arch-key", key=item["key"], value=json.dumps(item["value"], ensure_ascii=False), why=item["why"], code=_mentions(source_dir, item["key"]), config=_configuration(source_dir))
    rounds = []
    with brain.talk():
        for _ in range(KEY_ANSWERS):
            answer = brain.ask("key", _messages(question, rounds, VALUES_LIMIT), KEY_TOKENS)
            said = _json_in(answer, dict) or {}
            why = " ".join(said["why"].split())[:300] if isinstance(said.get("why"), str) else ""
            if why and isinstance(said.get("matters"), bool):
                if not said["matters"]:
                    item.update(by="brain", why=why)
                return {"matters": said["matters"], "why": why}
            rounds.append((answer, "That is not the form of an answer. Answer with JSON alone: {\"matters\": <true or false>, \"why\": \"<one short sentence>\"}"))
    return {"matters": True, "why": "the brain gave no answer that can be read"}


def _mentions(directory: str, name: str) -> str:
    """The lines of the maker's Python files that name a key, each with two lines before and after it."""
    texts = []
    for path in sorted(glob.glob(os.path.join(glob.escape(directory), "*.py"))):
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
        near = sorted({at for number, line in enumerate(lines) if re.search(r"\b%s\b" % re.escape(name), line) for at in range(max(number - 2, 0), min(number + 3, len(lines)))})
        if near:
            texts.append("# %s\n%s" % (os.path.basename(path), "\n".join("%d: %s" % (at + 1, lines[at]) for at in near)))
    return _short("\n\n".join(texts), CODE_LIMIT) or "(no Python file of the repository names it)"


# ---------------------------------------------------------------- a part of its own: the file round its body

# The ten blocks of the general graph that a file of its own can replace, as scripts/llama-fm-patches/interface.md says it: the parameters of the block's function, what they are and what it returns (columns first, as ggml
# counts), and the points of the graph that this function decides.
Block = namedtuple("Block", "parameters says points")
ROWS = " In the last layer there are fewer rows than tokens: take their number from `%s->ne[1]`, never from `n_tokens`."
BLOCKS = {
    "embedding": Block("", "It has no argument, and returns what the first layer reads: n_embd x tokens. The ordinary block gives the rows of the tokens, with the scale and the norm of the options.", ("inp_embd", "inp_normed")),
    "norm": Block("ggml_tensor * cur, ggml_tensor * weight, ggml_tensor * bias, int il", "`cur`: n_embd x tokens, or the query or the key of the attention. `weight` and `bias`: null when this norm has none. `il`: the layer, and -1 for the norm of the embedding and "
                  "for the last one. It returns the size of `cur`. Every norm of the model goes through it.", ("inp_normed", "attn_norm", "Qcur_normed", "Kcur_normed", "attn_post_norm", "ffn_norm", "ffn_post_norm", "result_norm")),
    "attention": Block("ggml_tensor * cur, ggml_tensor * stream, int il", "`cur`: n_embd x tokens, the stream after the norm. `stream`: the same before it. It returns n_embd x tokens. The mask and the memory of keys and values are inside the ordinary block, which you call: nothing "
                       "else reaches them.", ("Qcur", "Kcur", "Vcur", "Qcur_normed", "Kcur_normed", "Qcur_rope", "Kcur_rope", "Qcur_scaled", "attn_gated", "attn_out")),
    "query": Block("ggml_tensor * q, int il", "`q`: head_size x n_head x tokens, the query after its norm and its rope. It returns the same size. The ordinary block has the scales of the options.", ("Qcur_scaled", "attn_gated", "attn_out")),
    "attention_gate": Block("ggml_tensor * out, ggml_tensor * cur, ggml_tensor * stream, int il", "`out`: what the gate multiplies, (n_head * head_size) x tokens, the heads side by side; when the table says `attention_gate_place` `after_output` it is n_embd x tokens, after the output "
                            "matrix. `cur`: n_embd x tokens, what the attention reads. `stream`: the same before the norm. It returns the size of `out`.", ("attn_gated",)),
    "ffn": Block("ggml_tensor * cur, int il", "`cur`: n_embd x rows. It returns the same size." + ROWS % "cur", ("ffn_out",)),
    "experts": Block("ggml_tensor * cur, int il", "`cur`: n_embd x rows. It returns the same size, the weighted sum of the experts without the shared ones." + ROWS % "cur",
                     ("ffn_latent_down", "ffn_moe_topk", "ffn_moe_weights", "ffn_moe_weights_norm", "ffn_moe_weights_scaled", "ffn_moe_out")),
    "shared_experts": Block("ggml_tensor * cur, int il", "`cur`: n_embd x rows. It returns the same size, which is added to the experts' sum." + ROWS % "cur", ("ffn_shexp",)),
    "residual": Block("ggml_tensor * stream, ggml_tensor * part, int il, bool ffn", "`stream` and `part`: n_embd x rows. It returns the same size: the stream with the part in it. It is called after the attention (`ffn` is false) and after the feed-forward part (`ffn` is true)." + ROWS % "part",
                      ("ffn_inp", "l_out")),
    "head": Block("ggml_tensor * cur", "`cur`: n_embd x rows, after the last norm. It returns the logits: n_vocab x rows." + ROWS % "cur", ("result_output",))}

# The sizes of a model in the words of the table's options, and what each is in C++.
SIZES = {"n_embd": "hparams.n_embd", "n_head": "hparams.n_head(il)", "n_head_kv": "hparams.n_head_kv(il)", "head_size": "hparams.n_embd_head_k(il)", "n_ff": "hparams.n_ff(il)", "n_expert": "hparams.n_expert", "n_ff_expert": "hparams.n_ff_exp(il)",
         "n_ff_shared": "hparams.n_ff_shexp"}
# The layers that a block of the feed-forward part is not for.
NOT_FOR = {"ffn": "fm.expert_layers[il]", "experts": "!fm.expert_layers[il]", "shared_experts": "!fm.expert_layers[il]"}
# The types of a key of the file's own: in the file's class, in the function, and what reads one and one for each layer.
KEYS = {"u32": ("uint32_t", "int64_t", "num", "nums"), "f32": ("float", "float", "real", "reals"), "bool": ("bool", "bool", "flag", "flags")}
HOLE = "@@the body@@"
FILE = """\
// fm-%(name)s: the general graph with one block of its own. The body of block_%(block)s() is the local model's, and all that is round it the program's (overgear/archbrain.py); the judge compared its numbers with those of the maker's program.
#include "fm-composed.h"

struct %(struct)s : public llama_model_fm_composed {
    using llama_model_fm_composed::llama_model_fm_composed;
%(members)s
    std::set<std::string> own_blocks() const override { return { "%(block)s" }; }
%(hparams)s%(tensors)s
    struct graph : public llama_model_fm_composed::graph {
        using llama_model_fm_composed::graph::graph;

        ggml_tensor * block_%(block)s(%(parameters)s) override {
%(numbers)s%(hole)s
        }
    };
    FM_GRAPH(graph)
};

FM_CREATE(%(struct)s)
"""


def skeleton(name: str, part: dict, table: dict) -> dict:
    """The C++ file of `fm-<name>` without the body of its one function, which goes in at the character `body_at`, and the table of its converter: `{"file", "body_at", "table", "signature", "names", "tensors", "numbers"}`.

    `part` is one block with what it reads: `{"block", "tensors": {the maker's name, with `{bid}` for the layer: [each axis in words, rows first]}, "keys": {a key of his configuration: {"type", "layers", "value"}}, "ordinary": {a target
    of the table, without its layer: its axes}}`. An axis is a product of the words of `SIZES`, of keys of the part and of numbers; `ordinary` has what the block that is replaced would have read, which the file now asks for itself.
    `names` says what each name of the function is, for `refused`; `tensors` and `numbers` how the body gets the values. A maker's names are a stranger's words: none of them comes into the C++ as he wrote it."""
    block, struct = part["block"], "llama_model_fm_" + name.replace("-", "_")
    if not re.fullmatch("[a-z0-9-]+", name) or name == "composed":
        raise PartError("a part cannot have the name %r; it is the maker's model_type in small letters, digits and -" % name)
    table = json.loads(json.dumps(table))
    options = table["options"]
    table["architecture"], options["own_blocks"] = "fm-" + name, [block]
    if block == "attention_gate":  # the general graph has none then, and still asks where it stands
        for option in ("attention_gate_input", "attention_gate_bias"):
            options.pop(option, None)
        options.update(attention_gate="none", attention_gate_place=options.get("attention_gate_place", "before_output"))

    numbers, members, hparams, constants, keys = {}, [], [], [], {}
    for key, about in part["keys"].items():
        own = re.sub("[^a-z0-9_]+", "_", key.lower())
        first, *inside = key.split(".")
        keys[own] = {"type": about["type"], "value": {"expr": (first if first.isidentifier() else "config[%r]" % first) + "".join("[%r]" % inner for inner in inside)}}
        if about["type"] == "word":  # one word that the body was written for: another one is another part
            word = about["value"]
            if not re.fullmatch(r"[\w .:/+-]{1,60}", word, re.ASCII):
                raise PartError("the key %r of the configuration has the value %r, which is no plain word; a part cannot be written for it" % (key, word))
            hparams.append('        if (keys.text("own.%s") != "%s") {\n            keys.stop("own.%s", "is not %s, for which this part was written");\n        }' % (own, word, own, word))
            continue
        kept, local, one, each = KEYS[about["type"]]
        numbers["own_" + own] = key
        members.append("    std::vector<%s> own_%s;" % (kept, own) if about["layers"] else "    %s own_%s = 0;" % (kept, own))
        hparams.append('        own_%s = keys.%s("own.%s");' % (own, each if about["layers"] else one, own))
        constants.append("            const %s own_%s = static_cast<const %s &>(fmodel).own_%s%s;\n" % (local, own, struct, own, ".at(il)" if about["layers"] else ""))
    if keys:
        table["own_keys"] = keys

    def sizes(axes: list[str]) -> str:
        """The sizes of a tensor as `own_tensor` takes them, columns first."""
        words = {**SIZES, **{key: own for own, key in numbers.items()}}
        return ", ".join(" * ".join(word if word.isdecimal() else words[word] for word in axis.split(" x ")) for axis in reversed(axes))

    tensors, asked, lines = {}, {True: [], False: []}, []
    for source, axes, target in [*((source, axes, None) for source, axes in part["tensors"].items()), *((None, axes, target) for target, axes in part["ordinary"].items())]:
        layers = target is not None or "{bid}" in source
        matrix = len(axes) > 1 and (target or source).endswith(".weight")
        own = target or re.sub(r"\W+", "_", re.sub(r".*\{bid\}\.|\.weight$" if matrix else r".*\{bid\}\.", "", source), flags=re.ASCII)[-40:].strip("_") + (".weight" if matrix else "")
        if own in tensors:
            raise PartError("two tensors of the part would have the name %s; a part cannot be written for them" % own)
        tensors[own] = {"axes": list(reversed(axes)), "matrix": matrix, "call": 'fmodel.own("%s", %s)' % (own, "il" if layers else "0"), "from": source or "the ordinary " + target}
        asked[layers].append('own_tensor("%s", %s, { %s }%s);' % (own, "il" if layers else "0", sizes(axes), ", true" if matrix else ""))
        to = "blk.%s.fm_own%s.%s" % ("{bid}" if layers else "0", "_mat" if matrix else "", own)
        if target is None:
            lines.append({"from": source, "to": to})
        else:
            table["tensors"] = _with_target(table["tensors"], "blk.{bid}." + target, to)
    table["tensors"] = [line for line in table["tensors"] if line["from"] not in part["tensors"]] + lines
    loads = [*("        " + line for line in asked[False])]
    if asked[True]:
        skip = ["            if (%s) {\n                continue;\n            }" % NOT_FOR[block]] if block in NOT_FOR else []
        loads += ["        for (int il = 0; il < (int) hparams.n_layer(); ++il) {", *skip, *("            " + line for line in asked[True]), "        }"]

    parameters = BLOCKS[block].parameters
    text = FILE % {"name": name, "block": block, "struct": struct, "parameters": parameters, "hole": HOLE, "members": "".join("%s\n" % line for line in ["", *members] if members), "numbers": "".join(constants),
                   "hparams": "\n    void load_own_hparams(fm_keys & keys) override {\n%s\n    }\n" % "\n".join(hparams) if hparams else "", "tensors": "\n    void load_own_tensors() override {\n%s\n    }\n" % "\n".join(loads) if loads else ""}
    before, after = text.split(HOLE)
    kinds = {parameter.split()[-1]: "tensor" if "*" in parameter else "number" for parameter in parameters.split(", ") if parameter}
    return {"file": before + after, "body_at": len(before), "table": table, "signature": "ggml_tensor * block_%s(%s)" % (block, parameters), "names": {**kinds, **dict.fromkeys(numbers, "number")}, "tensors": tensors, "numbers": numbers}


def _with_target(value, old: str, new: str):
    """Lines of a table in which the target `old` has another name, also where a tensor is cut and one of its parts goes there."""
    if isinstance(value, dict):
        return {key: new if key == "to" and inner == old else _with_target(inner, old, new) for key, inner in value.items()}
    return [_with_target(inner, old, new) for inner in value] if isinstance(value, list) else value


# ---------------------------------------------------------------- what a body may say

BODY_LINES, BODY_DEPTH = 60, 40
TOKEN = re.compile(r"""(?P<space>[ \t\n]+|//[^\n]*|/\*.*?\*/)|(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fF]?)|(?P<name>(?:::)?[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)|(?P<text>"[^"\\\n]*")
    |(?P<sign>->|\+\+|--|[-+*/%=!<>]=|&&|\|\||[-+*/%<>=!?:;,.(){}\[\]&])""", re.VERBOSE | re.DOTALL | re.ASCII)
Token = namedtuple("Token", "kind text at")
NUMBER_TYPES = ("bool", "int", "int32_t", "int64_t", "uint32_t", "size_t", "float", "double")
# C++'s own words that a body may use; every other word of the language is refused as a name that is not in the list.
WORDS = {"if", "else", "for", "return", "break", "continue", "const", "auto", "struct", "ggml_tensor", "static_cast", "true", "false", "nullptr", *NUMBER_TYPES}
# What the names of arguments in allowed.json stand for; all the others are numbers.
TENSORS = {"a", "as", "ids", "matrix", "inp_pos"}
NO_TENSOR = {"mask", "weight", "bias", "up_bias", "gate", "gate_bias", "down_bias", "nullptr"}  # may be `nullptr`
# How binary signs bind, the loosest first.
BINDS = (("||",), ("&&",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%"))


class _Unreadable(Exception):
    """What stands here is no body that can be read on: the reason is written already."""


class _Body:
    """A body, read as the small part of C++ that a part needs: declarations with a value, assignments to its own names, `if`, `for` that counts, `return`, and expressions of the names in allowed.json. Every value has a kind, so
    nothing that is a pointer is ever a number, an address or an index. `reasons` says all that is refused."""

    def __init__(self, text: str, names: dict, sizes: dict):
        allowed = _read_json(os.path.dirname(PROMPTS), "judge", "allowed.json")
        self.text, self.sizes, self.reasons, self.depth, self.loops, self.at, self.in_statement = text, sizes, [], 0, 0, 0, 0
        self.known = {name: self._said(what) for what, group in allowed["names"].items() for name in group}
        self.members = {kind: {name: self._said(what) for what, group in groups.items() for name in group} for kind, groups in allowed["members"].items()}
        self.scopes = [{name: (kind, kind == "number") for name, kind in names.items()}]  # name: its kind, and whether it stays as it is
        self.tokens = []

    @staticmethod
    def _said(what: str) -> tuple[str, str | None]:
        kind, _, arguments = what.partition(" ")
        return kind, arguments or None

    def read(self) -> list[str]:
        try:
            self._cut()
            if not self._statements(None):
                self._no("return", "the body has to end with `return <tensor>;` on every way through it", len(self.text))
        except _Unreadable:
            pass
        return self.reasons

    # what is refused

    def _no(self, word: str, why: str, at: int) -> None:
        line = self.text[self.text.rfind("\n", 0, at) + 1:].partition("\n")[0].strip()[:200]
        reason = "%s: %s%s" % ("`` ` ``" if word == "`" else "`%s`" % word, why, ". In the line: %s" % line if line else "")
        if reason not in self.reasons:
            self.reasons.append(reason)

    def _stop(self, word: str, why: str, at: int):
        if len(self.reasons) == self.in_statement:  # a word that is not in the list is why the rest of its statement cannot be read
            self._no(word, why, at)
        raise _Unreadable

    def _cut(self) -> None:
        """The words of the text. A sign that no body has ends the reading: what follows it could mean anything."""
        for sign, why in (("\\", "no body has this sign"), ("??", "no body has these signs")):
            if sign in self.text:
                self._stop(sign[0], why, self.text.index(sign))
        at, lines = 0, set()
        while at < len(self.text):
            found = TOKEN.match(self.text, at)
            if not found or self.text.startswith("/*", at) and found.lastgroup != "space":
                self._stop(self.text[at], "a comment that does not end" if self.text.startswith("/*", at) else "no body has this sign", at)
            if found.lastgroup != "space":
                self.tokens.append(Token(found.lastgroup, found[0], at))
                lines.add(self.text.count("\n", 0, at))
            at = found.end()
        if len(lines) > BODY_LINES:
            self._no("%d lines" % len(lines), "a body has at most %d lines of code" % BODY_LINES, len(self.text))

    # the words, one after the other

    def _see(self, ahead: int = 0) -> str:
        """The next word, or one further on; empty after the last."""
        return self.tokens[self.at + ahead].text if self.at + ahead < len(self.tokens) else ""

    def _where(self) -> int:
        return self.tokens[self.at].at if self.at < len(self.tokens) else len(self.text.rstrip())

    def _next(self) -> Token:
        if self.at == len(self.tokens):
            self._stop(";", "the body ends in the middle of a statement", self._where())
        self.at += 1
        return self.tokens[self.at - 1]

    def _is(self, word: str) -> bool:
        """Whether the next word is this one, which is then behind."""
        if self._see() != word:
            return False
        self.at += 1
        return True

    def _need(self, word: str) -> None:
        if not self._is(word):
            found = self._see()
            self._stop(found or word, "it stands where `%s` belongs" % word if found else "it is missing at the end of the body", self._where())

    @contextlib.contextmanager
    def _deeper(self):
        self.depth += 1
        if self.depth > BODY_DEPTH:
            self._stop(self._see(), "it is nested too deep; write the steps one after the other", self._where())
        yield
        self.depth -= 1

    # names

    def _name(self, name: str) -> tuple[str, bool] | None:
        return next((scope[name] for scope in reversed(self.scopes) if name in scope), None)

    def _declare(self, token: Token, kind: str, constant: bool) -> None:
        name = token.text
        if token.kind != "name" or "::" in name or name in WORDS:
            self._stop(name, "it is no name that a body can give", token.at)
        if self._name(name) or name in self.known:
            self._no(name, "the name is taken; give another one", token.at)
        elif name.startswith("_") or "__" in name:
            self._no(name, "a name does not begin with _ and has no two of them together", token.at)
        self.scopes[-1][name] = (kind, constant)

    def _unknown(self, name: str, at: int) -> str:
        self._no(name, "it is not allowed here, or there is no such name", at)
        return "unknown"

    # statements: each says whether every way through it ends with `return`

    def _statements(self, end: str | None) -> bool:
        returned = False
        self.scopes.append({})
        while self._see() != (end or ""):
            if self._see() == "}":
                self._stop("}", "it closes the function, or what is not open", self._where())
            returned = self._statement() or returned
        if end:
            self._need(end)
        self.scopes.pop()
        return returned

    def _one(self) -> bool:
        """The statement of an `if` or a `for`, with names of its own."""
        self.scopes.append({})
        returned = self._statement()
        self.scopes.pop()
        return returned

    def _statement(self) -> bool:
        self.in_statement = len(self.reasons)
        with self._deeper():
            token = self._next()
            if token.text == "{":
                return self._statements("}")
            if token.text == "return":
                kind = self._expression()
                if kind not in ("tensor", "unknown"):
                    self._no("return", "it gives back a %s, and has to be a tensor" % kind, token.at)
                self._need(";")
                return True
            if token.text == "if":
                self._need("(")
                self._condition(self._expression(), token)
                self._need(")")
                returned = self._one()
                return self._is("else") and self._one() and returned
            if token.text == "for":
                self._count(token)
                return False
            if token.text in ("break", "continue"):
                if not self.loops:
                    self._no(token.text, "it stands outside of a loop", token.at)
                self._need(";")
                return False
            self.at -= 1
            if token.text in ("const", "auto", "struct", "ggml_tensor") or token.text in NUMBER_TYPES and self._see(1) != "(":
                self._declaration()
            else:
                self._change()
            self._need(";")
            return False

    def _declaration(self) -> None:
        constant, token = self._is("const"), self._next()
        if token.text == "struct":
            token = self._next()
            if token.text != "ggml_tensor":
                self._stop(token.text, "it is no type of a body", token.at)
        if token.text not in ("auto", "ggml_tensor", *NUMBER_TYPES):
            self._stop(token.text, "it is no type of a body", token.at)
        while True:
            pointer, reference = self._is("*"), self._is("&")
            wanted = "tensor" if pointer else "number" if token.text in NUMBER_TYPES else None
            if token.text == "ggml_tensor" and not pointer or pointer and token.text in NUMBER_TYPES or reference and token.text != "auto":
                self._stop(token.text, "a tensor is `ggml_tensor *`, a number has neither `*` nor `&`", token.at)
            name = self._next()
            if name.kind == "name" and self._see() in (";", ",") and "::" not in name.text:
                self._no(name.text, "it has no value; give it one where it is declared", name.at)
                kind = wanted or "unknown"
            else:
                self._need("=")
                kind = self._expression()
                if wanted:
                    self._fits(kind, wanted, name, True)
                elif kind == "layer" and not (constant and reference) or kind not in ("tensor", "number", "word", "layer", "unknown"):
                    self._no(name.text, "a name cannot stand for %s" % ("a layer without `const auto &`" if kind == "layer" else kind), name.at)
                    kind = "unknown"
            self._declare(name, wanted or kind, constant and not pointer or reference)
            if not self._is(","):
                return

    def _change(self) -> None:
        """An assignment to a name of the body, or a call that gives nothing back."""
        token = self._next()
        if token.text in ("++", "--"):
            self._changed(self._next(), token)
            return
        sign = self._see()
        if token.kind == "name" and sign in ("=", "+=", "-=", "*=", "/=", "%=", "++", "--"):
            sign = self._next()
            kind = self._changed(token, sign)
            if sign.text not in ("++", "--"):
                self._fits(self._expression(), kind, token, sign.text == "=")
            return
        self.at -= 1
        self._expression()
        if self._see() in ("=", "+=", "-=", "*=", "/=", "%=", "++", "--"):
            self._stop(self._see(), "only a name that the body declares can be changed", self._where())

    def _changed(self, token: Token, sign: Token) -> str:
        """The kind of a name that is about to be changed by `sign`."""
        found = self._name(token.text)
        if not found:
            return self._unknown(token.text, token.at)
        kind, constant = found
        if constant:
            self._no(token.text, "it stays as it is; declare a name of your own", token.at)
        elif sign.text != "=" and kind != "unknown":
            self._numbers(sign, kind)
        return kind

    def _count(self, token: Token) -> None:
        """`for (int i = a; i < b; ++i)`, or downwards: a loop that ends."""
        self._need("(")
        self.scopes.append({})
        kind, name = self._next(), self._next()
        self._need("=")
        self._fits(self._expression(), "number", name, True)
        self._declare(name, "number", True)
        self._need(";")
        ok = kind.text in ("int", "int32_t", "int64_t") and self._is(name.text)
        up = self._see() in ("<", "<=")
        if not ok or not up and self._see() not in (">", ">="):
            self._stop("for", "a loop is `for (int i = <from>; i < <to>; ++i)`, or with `>=` and `--i`", token.at)
        self.at += 1
        self._fits(self._binary(4), "number", name, False)
        self._need(";")
        step = "++" if up else "--"
        if not (self._is(step) and self._is(name.text) or self._is(name.text) and self._is(step)):
            self._stop("for", "a loop is `for (int i = <from>; i < <to>; ++i)`, or with `>=` and `--i`", token.at)
        self._need(")")
        self.loops += 1
        self._one()
        self.loops -= 1
        self.scopes.pop()

    # expressions: each gives the kind of its value

    def _fits(self, kind: str, wanted: str, name: Token, may_be_null: bool) -> None:
        if "unknown" not in (kind, wanted) and kind != wanted and not (kind == "nullptr" and wanted == "tensor" and may_be_null):
            self._no(name.text, "it is a %s, and what it is given is %s" % (wanted, kind), name.at)

    def _condition(self, kind: str, token: Token) -> None:
        if kind not in ("number", "tensor", "nullptr", "unknown"):
            self._no(token.text, "%s is no condition" % kind, token.at)

    def _numbers(self, sign: Token, *kinds: str) -> str:
        for kind in kinds:
            if kind not in ("number", "unknown"):
                self._no(sign.text, "a tensor is no number; a tensor is computed with the ggml functions" if kind == "tensor" else "%s is no number" % kind, sign.at)
                break
        return "number"

    def _expression(self) -> str:
        with self._deeper():
            kind = self._binary(0)
            if self._see() != "?":
                return kind
            token = self._next()
            self._condition(kind, token)
            one = self._expression()
            self._need(":")
            other = self._expression()
            if "unknown" in (one, other):
                return "unknown"
            if one != other and {one, other} != {"tensor", "nullptr"}:
                self._no("?", "its two values are %s and %s" % (one, other), token.at)
            return "tensor" if "tensor" in (one, other) else one

    def _binary(self, level: int) -> str:
        if level == len(BINDS):
            return self._unary()
        kind = self._binary(level + 1)
        while self._see() in BINDS[level]:
            sign = self._next()
            other = self._binary(level + 1)
            if level < 2:
                self._condition(kind, sign)
                self._condition(other, sign)
            elif level > 2 or not ({kind, other} <= {"tensor", "nullptr", "unknown"} or kind == other == "word"):
                self._numbers(sign, kind, other)
            kind = "number"
        return kind

    def _unary(self) -> str:
        with self._deeper():
            sign = self._see()
            if sign in ("-", "+", "!"):
                token, kind = self._next(), self._unary()
                self._condition(kind, token) if sign == "!" else self._numbers(token, kind)
                return "number"
            if sign == "(" and self._see(1) in NUMBER_TYPES and self._see(2) == ")":
                token = self.tokens[self.at + 1]
                self.at += 3
                return self._numbers(token, self._unary())
            return self._value()

    def _value(self) -> str:
        token = self._next()
        if token.kind == "number":
            if re.fullmatch(r"0\d+", token.text):
                self._no(token.text, "a number does not begin with 0", token.at)
            elif token.text.isdecimal() and int(token.text) in self.sizes:
                self._no(token.text, "that is a size of one model, and this one has another; write `%s`" % self.sizes[int(token.text)], token.at)
            kind = "number"
        elif token.kind == "text":
            kind = "text"
            if not re.fullmatch(r'"[\w.-]{1,60}"', token.text, re.ASCII):
                self._no(token.text, "a name has letters, digits, `.`, `_` and `-` alone", token.at)
        elif token.text == "(":
            kind = self._expression()
            self._need(")")
        elif token.text in ("true", "false"):
            kind = "number"
        elif token.text == "nullptr":
            kind = "nullptr"
        elif token.text in NUMBER_TYPES or token.text == "static_cast":
            if token.text == "static_cast":
                self._type()
            self._need("(")
            self._numbers(token, self._expression())
            self._need(")")
            kind = "number"
        elif token.kind != "name" or token.text in WORDS:
            self._stop(token.text, "it cannot stand here", token.at)
        elif self._name(token.text):
            kind = self._name(token.text)[0]
        elif token.text in self.known:
            kind = self._used(token, *self.known[token.text])
        else:
            kind = self._unknown(token.text, token.at)
            if self._is("("):
                self._arguments()
        while self._see() in (".", "->", "[", "("):
            kind = self._further(kind)
        return kind

    def _type(self) -> None:
        """`<int64_t>` behind a cast, or `std::max`."""
        self._need("<")
        token = self._next()
        if token.text not in NUMBER_TYPES:
            self._stop(token.text, "it is no type of a number", token.at)
        self._need(">")

    def _further(self, kind: str) -> str:
        """What follows a value: a member, or an index."""
        sign = self._next()
        if kind == "unknown":
            if sign.text in ("[", "("):
                self._arguments("]" if sign.text == "[" else ")")
            else:
                self._next()
            return kind
        if sign.text in (".", "->"):
            token = self._next()
            if sign.text != ("->" if kind == "tensor" else ".") or kind not in self.members:
                self._no(sign.text, "%s has no member behind it" % kind, sign.at)
                return "unknown"
            if token.text not in self.members[kind]:
                return self._unknown(token.text, token.at)
            return self._used(token, *self.members[kind][token.text])
        index = {"sizes": "a number from 0 to 3", "layers": "`il`", "list": "`il`"}.get(kind)
        if sign.text == "(" or not index:
            self._stop(sign.text, "%s has nothing of this kind behind it" % kind, sign.at)
        begins = self.at
        while self._see() != "]":
            self._next()
        given = [token.text for token in self.tokens[begins:self.at]]
        self.at += 1
        if len(given) != 1 or given[0] not in (("0", "1", "2", "3") if kind == "sizes" else ("il",)) or given == ["il"] and not self._name("il"):
            self._no("[%s]" % " ".join(given), "write `[il]`" if index == "`il`" else "the index is %s" % index, sign.at)
        return {"sizes": "number", "layers": "layer", "list": "number"}[kind]

    def _arguments(self, end: str = ")") -> list[str]:
        kinds = []
        if not self._is(end):
            kinds.append(self._expression())
            while self._is(","):
                kinds.append(self._expression())
            self._need(end)
        return kinds

    def _used(self, token: Token, kind: str, form: str | None) -> str:
        """The kind of a name of the list where it is used, after a look at its arguments."""
        if form is None:
            return kind
        if token.text in ("std::max", "std::min") and self._see() == "<":
            self._type()
        if not self._is("("):
            self._no(token.text, "it is a function: %s%s" % (token.text, form), token.at)
            return kind
        given = self._arguments()
        if form == "(...)":
            form = "(%s)" % ", ".join(parameter.split()[-1] for parameter in BLOCKS[token.text.rpartition("block_")[2]].parameters.split(", ") if parameter)
            wanted = [("nullable" if name in NO_TENSOR else "tensor") if name in ("cur", "stream", "part", "out", "q", "weight", "bias") else "number" for name in form[1:-1].split(", ") if name]
        else:
            wanted = [self._wanted(name, kind, form) for name in form[1:-1].split(", ") if name]
        if len(given) != len(wanted):
            self._no(token.text, "its arguments are %s" % form, token.at)
            return kind
        for number, (has, wants) in enumerate(zip(given, wanted), 1):
            if has not in (wants, "unknown") and not (wants == "nullable" and has in ("tensor", "nullptr")):
                self._no(token.text, "argument %d of %s is %s, and has to be a %s" % (number, form, has, "tensor" if wants == "nullable" else wants), token.at)
        if token.text == "cb" and self._see() != ";":
            self._no("cb", "it gives nothing back and stands alone", token.at)
        return kind

    @staticmethod
    def _wanted(name: str, kind: str, form: str) -> str:
        """What an argument of allowed.json has to be, by its name there."""
        if name == "ctx0":
            return "context"
        if name.startswith('"'):
            return "text"
        if name in ("type", "order") or name.startswith("fm."):
            return "word"
        if name in NO_TENSOR:
            return "nullable"
        if name in TENSORS or name in ("up", "gate", "down") or name == "b" and "s, b" not in form or name == "x" and kind != "number":
            return "tensor"
        return "number"


# The names that the functions of the blocks have for what they get, for a body whose block is not said.
PARAMETERS = {parameter.split()[-1]: "tensor" if "*" in parameter else "number" for block in BLOCKS.values() for parameter in block.parameters.split(", ") if parameter}


def refused(body: str, names: dict[str, str] | None = None, sizes: dict[int, str] | None = None) -> list[str]:
    """The reasons why a body is not compiled, each with the line that it is about; none when it may be. What is not known is refused: the names are those of `overgear/judge/allowed.json`, those of the function (`names`, of
    `skeleton`; those of every block when they are not given) and those that the body declares. `sizes`: numbers that are a size of the small models, and the words that belong in their place."""
    return _Body(body, PARAMETERS if names is None else names, sizes or {}).read()


# ---------------------------------------------------------------- the body, asked for and measured

PART_ANSWERS, PART_S, PART_TOKENS = 12, 1800.0, 16384
# The most characters of what is sent for a body, and of an answer and of a reply of a round before.
PART_LIMIT, PART_ROUND = 20000, 2200
# After so many answers in a row that got no further, the talk starts again from the best body.
STALE = 4
# How long the program's search of the table may go on, and with how many tries, when a body is right and the numbers part elsewhere; and how long the first compile of the library may take.
SEARCH_S, PART_TRIES, COMPILE_S = 300.0, 400, 1200.0
WARM = 0.7
OWN_PART = os.path.join(os.path.dirname(PROMPTS), "judge", "own_part.sh")

# What the ordinary block reads, by the target of the table: a file that replaces one of these blocks asks for the tensors itself. Rows first, in the words of `SIZES`. The options that add others (a bias, a norm of the
# experts, a smaller space) are not here, and a part beside one of them is not written.
DENSE = {"gate": ["n_ff%s", "n_embd"], "up": ["n_ff%s", "n_embd"], "down": ["n_embd", "n_ff%s"]}
ORDINARY = {
    "ffn": {"ffn_%s.weight" % part: [axis.replace("%s", "") for axis in axes] for part, axes in DENSE.items()},
    "experts": {"ffn_gate_inp.weight": ["n_expert", "n_embd"], "exp_probs_b.bias": ["n_expert"], **{"ffn_%s_exps.weight" % part: ["n_expert", *(axis.replace("%s", "_expert") for axis in axes)] for part, axes in DENSE.items()}},
    "shared_experts": {"ffn_gate_inp_shexp.weight": ["1", "n_embd"], **{"ffn_%s_shexp.weight" % part: [axis.replace("%s", "_shared") for axis in axes] for part, axes in DENSE.items()}}}
OF_BLOCK = {"ffn": r"ffn_(gate|up|down)\.\w+", "experts": r"ffn_\w+_exps\.\w+|ffn_gate_inp\.\w+|exp_probs_b\.\w+|ffn_latent_\w+\.\w+|ffn_post_exp_norm\.\w+", "shared_experts": r"ffn_\w+_shexp\.\w+|ffn_post_shexp_norm\.\w+"}


def part_name(config: dict) -> str:
    """The `<name>` of `fm-<name>`: the maker's `model_type` in small letters, digits and `-`."""
    return re.sub("[^a-z0-9]+", "-", str(config.get("model_type") or "").lower()).strip("-")


def _targets(value) -> list[str]:
    """Every target of the lines of a table, without the layer."""
    if isinstance(value, dict):
        return [target for key, inner in value.items() for target in ([inner.removeprefix("blk.{bid}.")] if key == "to" and isinstance(inner, str) else _targets(inner))]
    return [target for inner in value for target in _targets(inner)] if isinstance(value, list) else []


def _part(part: dict, table: dict, config: dict) -> dict:
    """The part of `archtable.look` as `skeleton` takes it: each key with its type and value in the configuration, and what the block that is replaced would have read of the table."""
    block, keys, ordinary = part["block"], {}, {}
    for key in part["keys"]:
        value = config
        for name in key.split("."):
            value = value.get(name) if isinstance(value, dict) else None
        each = isinstance(value, list) and value or [value]
        kinds = {type(one) for one in each}
        if kinds <= {int, float}:
            kind = "u32" if kinds == {int} and min(each) >= 0 else "f32"
        elif kinds == {bool} or kinds == {str} and not isinstance(value, list):
            kind = "bool" if kinds == {bool} else "word"
        else:
            raise PartError("the key %r of the configuration has no value that a part can read; the model waits for an official engine" % key)
        keys[key] = {"type": kind, "layers": isinstance(value, list), "value": value}
    for target in _targets(table["tensors"]):
        if block in OF_BLOCK and re.fullmatch(OF_BLOCK[block], target):
            if target not in ORDINARY[block]:
                raise PartError("the block %s of this model also has the tensor %s, which no part of its own can read; the model waits for an official engine" % (block, target))
            ordinary[target] = ORDINARY[block][target]
    return {"block": block, "tensors": part["tensors"], "keys": keys, "ordinary": ordinary}


def _small_sizes(maker: str, table: dict) -> dict[int, str]:
    """The sizes of the first small model, each with the words that a body writes in its place. A number up to 8 is no size: it may be an axis or a factor."""
    try:
        config = _read_json(maker, "asis", "config.json")
    except (OSError, ValueError):
        return {}
    config, sizes = {**config, **(config["text_config"] if isinstance(config.get("text_config"), dict) else {})}, {}
    for word, said in SIZES.items():
        value = table["options"].get(word)
        value = config.get(value["expr"]) if isinstance(value, dict) and isinstance(value.get("expr"), str) else value
        if type(value) is int and value > 8:
            sizes[value] = "%s` or `%s" % (sizes[value], said) if value in sizes else said
    return sizes


def _first_error(said: str, file: str) -> str | None:
    """The first error of the compiler that is about `file`, with the line that it shows; None when there is none."""
    lines = said.splitlines()
    at = next((at for at, line in enumerate(lines) if file in line and ("error: " in line or "undefined reference" in line)), None)
    return None if at is None else "\n".join([lines[at][lines[at].index(file):], *lines[at + 1:at + 3]])


def library(engine, name: str, text: str, out: str) -> tuple[str | None, str | None]:
    """llama's library with the part `fm-<name>`, whose file is `text`, compiled in the box: the folder that `archjudge.verdict` takes as `library`, and None; or None and the compiler's first error. The first compile for an engine
    takes a minute or more, the next ones some seconds: what is compiled stays in `out`, in a folder with the digest of the engine."""
    folder, file = os.path.join(os.path.realpath(out), engine.stamp[:12]), "fm-%s.cpp" % name
    os.makedirs(folder, exist_ok=True)
    for other in os.listdir(out):
        if other != os.path.basename(folder):  # of an engine of before
            shutil.rmtree(os.path.join(out, other), ignore_errors=True)
    fsio.write_text(os.path.join(folder, file), text)
    done = archjudge.box(["bash", OWN_PART, engine.checkout, engine.build, folder, name], folder, [OWN_PART, engine.checkout, engine.build], timeout_s=COMPILE_S)
    if not done.code and os.path.isfile(os.path.join(folder, "libllama.so.1")):
        return folder, None
    error = _first_error(done.text, file)
    if error is None:  # the body has no part in it
        raise ArchBrainError("the library with %s cannot be compiled (exit code %d): %s; run scripts/build-llama-fm.sh, then try again" % (file, done.code, " ".join(done.text.split())[-300:] or "not a word"))
    return None, error


# What `block` uses of the machine; a test gives its own.
TOOLS = types.SimpleNamespace(library=library)


def _body_in(answer: str) -> str:
    """The body in an answer: what stands in its last fence, or all of it."""
    answer = answer.replace("\r\n", "\n")
    fences = re.findall(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```", answer, re.DOTALL | re.MULTILINE)
    return textwrap.dedent(fences[-1] if fences else answer).strip("\n").rstrip()


def _with_body(made: dict, body: str) -> str:
    return made["file"][:made["body_at"]] + textwrap.indent(body, " " * 12) + made["file"][made["body_at"]:]


def block(brain, env, engine, maker: str, look: dict, table: dict, directory: str, most: int = PART_ANSWERS, seconds: float = PART_S, tools=TOOLS) -> dict:
    """The one part of a model that no option describes (`look`, of `archtable.look`), written by the brain: `{"name", "passed", "tries", "best": {"error", "layer", "point"} | null, "seconds"}`, which is also `BLOCK.json` in
    `directory`. The best file is `fm-<name>.cpp` beside it, and its table `table.json` and `fm-<name>.json`, which no later search writes over; without one that was compiled, `table.json` is as it was.

    Before the brain is asked, the ordinary block is judged in the part's place (not where it would read a tensor that the part took): the judge then names the maker's lines that nothing computes, which the names of the tensors do
    not always find, and a table that is refused asks nobody. Each answer is read (`refused`), compiled and judged, and the reason goes back. Where the numbers part at a point that this block has no hand in, or in a layer behind
    others that are right with the same body, the program's search of the table goes on first. Two equal answers make the brain warmer. After `STALE` answers that got no further, the talk starts again from the best body. No answer is
    asked for after `most`, or `seconds`."""
    began, config = time.monotonic(), _read_json(directory, "config.json")
    if not look.get("part"):
        raise ArchBrainError("there is no part to write for %s: its way is %s; run scripts/overgear arch run %s" % (directory, look.get("way"), _job_of(directory)))
    name, listed = part_name(config), os.path.join(engine.checkout, "src", "models", "fm-archs.def")
    if os.path.exists(listed) and '"fm-%s"' % name in _read(listed):
        raise PartError("another part is in the family as fm-%s, and it does not give the numbers of this model; two parts cannot have one name, so the model waits for an official engine" % name)
    part = _part(look["part"], table, config)
    made, sizes, (file, own) = skeleton(name, part, table), _small_sizes(maker, table), [os.path.join(directory, "fm-%s.%s" % (name, end)) for end in ("cpp", "json")]
    judged, start, paths = os.path.join(directory, "verdict"), os.path.join(directory, "start.json"), [os.path.join(directory, one) for one in ("table.json", "TABLE.json")]
    kept = [_read(path) if os.path.exists(path) else None for path in paths]
    for path in (os.path.join(directory, "BLOCK.json"), file, own):  # of a run before
        with contextlib.suppress(FileNotFoundError):
            os.unlink(path)
    best, now, measured, searched, tries = None, made["table"], {}, set(), 0  # best: (how far, the body, the verdict)

    def left() -> float:
        return seconds - (time.monotonic() - began)

    def measure(text: str) -> tuple[dict | None, str | None, list]:
        """The verdict on a body, or what the compiler says; and the table that it was judged with, which the search may have changed."""
        folder, error = tools.library(engine, name, text, os.path.join(directory, "library"))
        if error:
            return None, error, []
        fsio.write_json(start, now)
        verdict = archjudge.verdict(env, engine, maker, start, judged, library=folder)
        texts, place = [_read(start), kept[1]], (verdict["step"], verdict["model"], verdict["layer"], verdict["point"])
        elsewhere = verdict["step"] == "conversion" if verdict["error"] is None else verdict["point"] is not None and (bool(verdict["layer"]) or verdict["point"] not in BLOCKS[part["block"]].points)
        if not verdict["passed"] and elsewhere and place not in searched and left() > 0:
            searched.add(place)
            with contextlib.suppress(ValueError):  # a table that the search cannot begin from
                archtable.search(env, engine, maker, directory, start=start, library=folder, most=PART_TRIES, seconds=min(SEARCH_S, left()), part={"block": part["block"], "points": BLOCKS[part["block"]].points})
                other = archjudge.verdict(env, engine, maker, paths[0], judged, library=folder)
                if _reached(other) > _reached(verdict):
                    verdict, texts = other, [_read(path) for path in paths]
        return verdict, None, texts

    def keep(body: str, verdict: dict, texts: list) -> None:
        """The best body from here on, with the table that it was judged with."""
        nonlocal best, now, kept
        best, now, kept = (_reached(verdict), body, verdict), json.loads(texts[0]), texts
        fsio.write_text(file, _with_body(made, body))
        fsio.write_text(own, texts[0])

    def is_over() -> bool:
        """The body is right; or no body can help, because the table is refused."""
        return best is not None and (best[2]["passed"] or best[2]["step"] == "conversion" and best[2]["error"] is None)

    try:
        if not part["ordinary"]:
            body = "return llama_model_fm_composed::graph::block_%s(%s);" % (part["block"], ", ".join(parameter.split()[-1] for parameter in BLOCKS[part["block"]].parameters.split(", ") if parameter))
            verdict, error, texts = measure(_with_body(made, body))
            if not error and (verdict["error"] is not None or verdict["step"] == "conversion"):  # an engine that stops says nothing of the maker's lines
                keep(body, verdict, texts)
                measured[body] = _judged_in_words(verdict)
        with contextlib.nullcontext() if is_over() else brain.talk():
            question, rounds, stale, last, warm = None, [], 0, None, False
            while tries < most and left() > 0 and not is_over():
                if question is None:
                    question, rounds, stale = _part_question(env, maker, directory, made, part, best), [], 0
                answer = brain.ask("part", _messages(question, rounds, PART_LIMIT, PART_ROUND), PART_TOKENS, *((WARM, tries) if warm else ()))
                tries += 1
                body = _body_in(answer)
                warm, last, better = warm or body == last, body, False
                reasons = [] if body in measured else refused(body, made["names"], sizes)
                if body in measured:
                    why = "This body was tried before. Write another one. What was said of it:\n" + measured[body]
                elif reasons:
                    why = "The body was not compiled, because of what it says:\n%s" % "\n".join("- " + reason for reason in reasons)
                else:
                    verdict, error, texts = measure(_with_body(made, body))
                    if error:
                        why = "The compiler refuses the body:\n%s" % error
                    else:
                        better = best is None or _reached(verdict) > best[0]
                        why = "%s%s" % ("" if better else "This body gets no further than the best one. ", _judged_in_words(verdict))
                        if better:
                            keep(body, verdict, texts)
                            warm = False
                measured.setdefault(body, why)
                rounds.append((answer, why))
                stale = 0 if better else stale + 1
                if stale == STALE:
                    question = None
    finally:
        for path, text in zip(paths, kept):
            if text is not None:
                fsio.write_text(path, text)
    said = {"name": name, "passed": bool(best and best[2]["passed"]), "tries": tries, "best": {key: best[2][key] for key in ("error", "layer", "point")} if best else None, "seconds": round(time.monotonic() - began, 1)}
    fsio.write_json(os.path.join(directory, "BLOCK.json"), said)
    return said


def _judged_in_words(verdict: dict) -> str:
    if verdict["passed"]:
        return "Every number is right."
    return ("It was compiled, and there are no numbers, because the step `%s` stopped" % verdict["step"] if verdict["error"] is None else "It was compiled, and the numbers part %s" % _where(verdict)) + ".\n\n" + verdict["message"]


def _allowed_words() -> str:
    """The names of allowed.json for a question: a line for each form, and the members of each object."""
    allowed = _read_json(os.path.dirname(PROMPTS), "judge", "allowed.json")

    def named(group: dict) -> str:
        return ", ".join(name + (" (%s)" % said if said else "") for name, said in group.items())

    return "\n".join([*("- %s: %s" % (what, named(group)) for what, group in allowed["names"].items() if what != "tensor (...)"),
                      "- the ordinary block, to be called with the arguments of the function: llama_model_fm_composed::graph::block_<the block>",
                      *("- behind a %s, %s: %s" % (kind, what, named(group)) for kind, groups in allowed["members"].items() for what, group in groups.items())])


def _part_places(env, maker: str, directory: str, config: dict, part: dict) -> list[tuple[str, int]]:
    """The lines of the maker's program that name a tensor or a key of the part, those that use one before those that make one. The numbers of an activation are named where transformers has it, and the program names the activation."""
    names = sorted(map(os.path.basename, glob.glob(os.path.join(glob.escape(directory), "*.py")))) if _read_json(maker, "MAKER.json")["own_code"] else ["modeling_%s.py" % config.get("model_type")]
    texts = {name: archtable.makers_file(env, maker, directory, name) for name in (*names, archtable.ACTIVATIONS)}
    words = {name: {key.rpartition(".")[2] for key in part["keys"]} for name in names}
    for tensor in part["tensors"]:
        owner, _, word = re.sub(r"\.(weight|bias)$", "", tensor).rpartition(".")
        made = {name for name, text in texts.items() if re.search(r"\bself\.%s\s*=" % re.escape(word), text)}
        if made == {archtable.ACTIVATIONS}:
            words.setdefault(archtable.ACTIVATIONS, set()).add(word)
            word = owner.rpartition(".")[2]
        for name in names:
            words[name].add(word)
    found = []
    for name, named in words.items():
        found += [(bool(re.search(r"\bnn\.|config\.", line)), name, number) for number, line in enumerate(texts[name].split("\n"), 1) if named and re.search(r"\b(?:%s)\b" % "|".join(map(re.escape, sorted(named))), line)]
    return [(name, number) for _, name, number in sorted(found)]


def _part_question(env, maker: str, directory: str, made: dict, part: dict, best: tuple | None) -> str:
    """The question about a body. It leaves room for the last answer and its reply: what is the same in every question comes first, then the best body and what was said of it, and the maker's lines take the room that is left."""
    says = BLOCKS[part["block"]].says
    own = ["- `%s`: %s, `ne` = {%s}%s. The maker's `%s`." % (about["call"], "a matrix, for build_lora_mm" if about["matrix"] else "numbers", ", ".join(about["axes"]), "" if len(about["axes"]) > 1 else ", one axis", about["from"])
           for about in made["tensors"].values()]
    own += ["- `%s`: the number `%s` of the maker's configuration%s." % (name, key, ", for this layer" if part["keys"][key]["layers"] else "") for name, key in made["numbers"].items()]
    own += ["- `%s` of the maker's configuration is the word `%s`: write the step for this word." % (key, about["value"]) for key, about in part["keys"].items() if about["type"] == "word"]
    fields = {"signature": made["signature"], "says": says, "own": _short("\n".join(own), 2000) or "(nothing of its own)", "example": EXAMPLE, "allowed": _allowed_words(), "code": "", "where": ""}
    room = max(PART_LIMIT - 2 * PART_ROUND - 200 - len(_question("arch-part", **fields)), 0)
    message = best[2]["message"] if best else ""
    fields["where"] = _short("The best body so far:\n\n```cpp\n%s\n```\n\n%s" % (best[1], _judged_in_words(best[2])) if best else "There is no body yet.", room * 2 // 3)
    room -= len(fields["where"])
    places = [*_places_in(message), *_part_places(env, maker, directory, _read_json(directory, "config.json"), part)]
    fields["code"] = _short(_makers_lines(env, maker, directory, places, max(room - 200, 0)), max(room - 100, 0))
    return _question("arch-part", **fields)


# The body of a part that was written by hand and is right, `fm-heads.cpp` of scripts/llama-fm-patches/interface.md.
EXAMPLE = """\
q = ggml_mul(ctx0, q, ggml_reshape_3d(ctx0, fmodel.own("head_scale", il), 1, hparams.n_head(il), 1));
cb(q, "Qcur_heads", il);
return llama_model_fm_composed::graph::block_query(q, il); // and the scales that the keys ask for"""


# ---------------------------------------------------------------- the part enters the family

def _archs() -> str:
    return archs.archs_root()


def _job_of(directory: str) -> str:
    """The id of the job whose folder `work` is `directory`."""
    return os.path.basename(os.path.dirname(directory))


def _landing_file() -> str:
    return os.path.join(_archs(), "LANDING.json")


def _still_right(work: str, engine, out: str, folder: str | None) -> None:
    """The judge's word on the model of a job, whose folder `work` this is, with this engine, or with the library in `folder` before it. A maker's side that another judge prepared is prepared again, its seeds are fixed: his own program
    runs then, so the user's yes has to be there. `ArchBrainError` when it is not right."""
    maker, table, job = os.path.join(work, "maker"), os.path.join(work, "table.json"), _job_of(work)
    try:
        made = _read_json(maker, "MAKER.json")
    except (OSError, ValueError):
        raise ArchBrainError("the maker's side of %s is not in %s; look at it with scripts/overgear arch show %s" % (job, maker, job)) from None
    env = archjudge.environment(made["transformers"])
    if made["seal"] != archjudge.seal():
        if made["own_code"] and not archs.consent():
            raise ArchBrainError("the user has not said that the maker's program of %s may run, and the judge has changed since it did; an upgrade asks for it" % job)
        archjudge.prepare(env, work, maker, made["own_code"])
    verdict = archjudge.verdict(env, engine, maker, table if os.path.exists(table) else None, os.path.join(out, job), library=folder)
    if verdict["passed"] is not True:
        raise PartError("the numbers of %s are not right with the new part: %s; the family stays as it was" % (job, " ".join(verdict["message"].split())[:300]))


def _patch_of(checkout: str, name: str, text: str) -> str:
    """The commit that adds the part, as `git format-patch` writes it: its file, and its line in fm-archs.def."""
    own = name.replace("-", "_")
    with tempfile.TemporaryDirectory(prefix="og-part-") as tree:
        models = os.path.join(tree, "src", "models")
        os.makedirs(models)
        shutil.copyfile(os.path.join(checkout, "src", "models", "fm-archs.def"), os.path.join(models, "fm-archs.def"))
        trees._git(tree, "init", "-q")
        trees._git(tree, "add", "-A")
        trees._git(tree, "commit", "-q", "-m", "the pin and the patches before this one")
        with open(os.path.join(models, "fm-archs.def"), "a", encoding="utf-8") as handle:
            handle.write('FM_ARCH(FM_%s, "fm-%s", llama_model_fm_%s)\n' % (own.upper(), name, own))
        fsio.write_text(os.path.join(models, "fm-%s.cpp" % name), text)
        trees._git(tree, "add", "-A")
        trees._git(tree, "commit", "-q", "-m", "models: fm-%s, the general graph with one block of its own" % name)
        return trees._run(tree, "format-patch", "-1", "--stdout").stdout


def _in_patch(path: str, name: str) -> str:
    """The file of the part `fm-<name>` as a patch of `_patch_of` adds it."""
    added = _read(path).partition("\n+++ b/src/models/fm-%s.cpp\n" % name)[2].split("\n")[1:]  # after its one `@@` line
    return "".join(line[1:] + "\n" for line in itertools.takewhile(lambda line: line.startswith("+"), added))


def _with_row(readme: str, row: str) -> str:
    """The README of the patches with one row more, after the last one of its table."""
    lines = readme.splitlines(keepends=True)
    rows = [at for at, line in enumerate(lines) if re.match(r"\| \d{4}-", line)]
    if not rows:
        raise ArchBrainError("the README of %s has no table of the patches; put it back from git" % trees.FAMILIES[FAMILY].patch_dir)
    return "".join(lines[:rows[-1] + 1]) + row + "\n" + "".join(lines[rows[-1] + 1:])


def _built(words: list[str], log: str) -> None:
    """Run the family's build script, with what it says in `log`."""
    script = trees.FAMILIES[FAMILY].build_script
    done = subprocess.run(["bash", script, *words], cwd=trees.REPO_ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    fsio.write_text(log, done.stdout)
    if done.returncode:
        raise ArchBrainError("%s ended with %d: %s; all that it said is in %s" % (" ".join(["scripts/" + os.path.basename(script), *words]), done.returncode, (done.stdout.strip().splitlines() or ["not a word"])[-1][:300], log))


def _take_back(landing: dict) -> None:
    """The family as it was before a landing: the patch and its row go first, and the engine of before comes back after them, because `--back` compares the build in use with the patches that are in the folder."""
    family = trees.FAMILIES[FAMILY]
    with contextlib.suppress(FileNotFoundError):
        os.unlink(os.path.join(family.patch_dir, landing["patch"]))
    readme = os.path.join(family.patch_dir, "README.md")
    text = _read(readme)
    if landing["row"] + "\n" in text:  # the row alone: what others wrote in the file meanwhile stays
        fsio.write_text(readme, text.replace(landing["row"] + "\n", "", 1))
    _built(["--back"], os.path.join(_archs(), "land-back.log"))
    os.unlink(_landing_file())


def _after_a_cut(note) -> None:
    """A landing that ended in the middle, with the process or with the machine, is taken back. One whose commit was made is whole, but for its record."""
    try:
        landing = _read_json(_landing_file())
    except FileNotFoundError:
        return
    patch = os.path.relpath(os.path.join(trees.FAMILIES[FAMILY].patch_dir, landing["patch"]), trees.REPO_ROOT)
    if trees._run(trees.REPO_ROOT, "cat-file", "-e", "HEAD:" + patch).returncode == 0:
        os.unlink(_landing_file())
        return
    note("overgear: the landing of fm-%s was cut in the middle: it is taken back first" % landing["name"])
    _take_back(landing)


def land(name: str, directory: str, note=print) -> str:
    """The part `fm-<name>` of the job whose folder `work` is `directory` enters the family: its patch and its row in scripts/llama-fm-patches, the build, one local commit, whose hash is returned.

    Every verdict comes first, on the library that the judge uses: this model's, and that of every job that is ready (`archs.every`), because the part must break none of them. Then the patch, its row, the build in the
    spare place, and the judge's word on the build. A part that is in the family already, by the same file, has landed: the hash is that of its commit. Whatever goes wrong, the patch and its row go, then the engine of before is in use again, and the error says why. What others changed in the working tree is not in the commit.

    This is no `bump --carry`: a carried change is compared with the engine without it, and a new part has no older engine that reads its model."""
    from overgear import adopt

    directory, family, repo = os.path.realpath(directory), trees.FAMILIES[FAMILY], trees.REPO_ROOT
    os.makedirs(_archs(), exist_ok=True)
    lock = os.open(_archs(), os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ArchBrainError("another part enters the family now; wait for it to end, then run this again") from None
        _after_a_cut(note)
        try:
            block_of, text = _read_json(directory, "BLOCK.json"), _read(directory, "fm-%s.cpp" % name)
        except (OSError, ValueError):
            raise PartError("there is no part fm-%s in %s; run scripts/overgear arch run %s" % (name, directory, _job_of(directory))) from None
        if block_of["name"] != name or not block_of["passed"]:
            raise PartError("the part fm-%s in %s is not right yet; run scripts/overgear arch run %s" % (name, directory, _job_of(directory)))
        numbers = [found for found in map(re.compile(r"(\d{4})-(.+)\.patch").fullmatch, os.listdir(family.patch_dir)) if found]
        try:
            adopt._require_clean(repo, os.path.relpath(family.patch_dir, repo), "patch")
        except adopt.AdoptError as error:
            raise ArchBrainError(str(error)) from None
        there = next((found[0] for found in numbers if found[2] == name), None)
        if there:
            if _in_patch(os.path.join(family.patch_dir, there), name) != text:
                raise PartError("another part is in the family as fm-%s, and this one cannot have its name; its patch is %s" % (name, os.path.join(family.patch_dir, there)))
            return trees._git(repo, "log", "-1", "--format=%H", "--", os.path.relpath(os.path.join(family.patch_dir, there), repo)).strip()  # it landed, and the job was cut before its record said so
        engine = archjudge.engine(FAMILY, note=note)
        folder, error = library(engine, name, text, os.path.join(directory, "library"))
        if error:
            raise PartError("fm-%s does not compile with the family as it is now: %s; run scripts/overgear arch run %s" % (name, " ".join(error.split())[:300], _job_of(directory)))
        ready = [os.path.realpath(job.work) for job in archs.every() if job.read()["state"] == "ready"]
        for work in [directory, *(work for work in ready if work != directory)]:
            _still_right(work, engine, os.path.join(directory, "land"), folder)
        own = _read_json(directory, "table.json")["options"]["own_blocks"]
        patch = "%04d-%s.patch" % (max((int(found[1]) for found in numbers), default=0) + 1, name)
        row = "| %s | the architecture `fm-%s` (`src/models/fm-%s.cpp`): the general graph with the block `%s` of its own | no option describes this step of the model whose `model_type` is that name; written by overgear | %s, on processors: the two tiny models agree with the maker's program, error %.1e |" \
              % (patch.removesuffix(".patch"), name, name, "`, `".join(own), datetime.now().date().isoformat(), block_of["best"]["error"])
        content, readme = _patch_of(engine.checkout, name, text), os.path.join(family.patch_dir, "README.md")
        new = _with_row(_read(readme), row)
        landing = {"name": name, "patch": patch, "row": row}
        fsio.write_json(_landing_file(), landing)
        try:
            fsio.write_text(os.path.join(family.patch_dir, patch), content)
            fsio.write_text(readme, new)
            note("overgear: building the family with fm-%s" % name)
            _built([], os.path.join(directory, "land.log"))
            _still_right(directory, archjudge.engine(FAMILY, note=note), os.path.join(directory, "land"), None)
            commit = adopt._commit(repo, [os.path.relpath(path, repo) for path in (os.path.join(family.patch_dir, patch), readme)], "feat(scripts): a written engine gets a part of its own")
        except BaseException as error:
            try:
                _take_back(landing)
            except (OSError, ValueError) as second:
                raise ArchBrainError("fm-%s did not enter the family (%s), and the engine of before is not in use again (%s); run scripts/build-llama-fm.sh" % (name, error, second)) from error
            if isinstance(error, (OSError, ValueError)) and not isinstance(error, ArchBrainError):
                raise ArchBrainError("fm-%s did not enter the family: %s; the engine of before is in use again" % (name, error)) from error
            raise
        os.unlink(_landing_file())
        return commit
    finally:
        os.close(lock)

"""The words of a model: whether the engine cuts a text into the tokens that the maker's program makes of it (the step `text`).

    python tokens.py maker SOURCE_DIR TEXTS_DIR OUT.json [--own-code]
    python tokens.py engine CHECKOUT BUILD SMALL_DIR SOURCE_DIR TABLE.json TEXTS_DIR OUT_DIR [--own-code]
    python tokens.py ask LLAMA_SERVER MODEL.gguf TEXTS_DIR OUT.json
    python tokens.py compare MAKER.json ENGINE.json OUT.json

`maker` and `engine` answer the same questions, each in a box of its own and without the other's answers: the tokens of the texts of TEXTS_DIR, of every added token inside a sentence, and the prompt that the chat
template makes of a talk of three turns. `maker` asks the maker's tokenizer. `engine` settles the `vocabulary` of the table first (OUT_DIR/table-text.json), converts the small model with the maker's whole
vocabulary and an embedding of as many rows (real.py, `convert`), and asks llama-server on the processors. `ask` asks a file that is there already for the texts alone. `compare` names the first token that differs.
Exit code 3: it stopped, and why stands after the word "stopped: ", the last thing that it says (as judge.py).

Only the standard library is imported at the top: `ask` and `compare` run under any Python.
"""
import argparse
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback
import unicodedata

SENTENCE = "Prima %s dopo."
TALK = [{"role": "user", "content": "Ciao! Quanti giorni ha febbraio nel 2028?"},
        {"role": "assistant", "content": "Ventinove: il 2028 è un anno bisestile."},
        {"role": "user", "content": "Grazie.\n\nAnd in 2100? Don't guess:\n\t1. is it divisible by 4?\n\t2. and by 400?"}]
READY_S, ANSWER_S = 600, 120

# what the engine cuts with when a ByteLevel brings no rule of its own: the usual expression without its last alternative, as llama.cpp writes it (what no alternative takes is a piece too)
BYTE_LEVEL = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"
CATEGORIES = {"N", "L", "P", "M", "S", "Lu", "Ll", "Lt", "Lm", "Lo"}   # those of unicode_regex_split
_SIGN = r"\\u[0-9A-Fa-f]{4}|\\x[0-9A-Fa-f]{2}|\\x\{[0-9A-Fa-f]+\}"   # a sign by its number
_PIECE = re.compile(_SIGN + r"|\\[pP]\{[^}]*\}|\\.|\[(?:\\.|[^\]\\])*\]|\(\?(?:[a-z]*:|<?[=!])?|\{\d*(?:,\d*)?\}|.", re.DOTALL)
_REPEAT = re.compile(r"[?*+]|\{(?:\d+(?:,\d*)?|,\d+)\}")


# ------------------------------------------------------------------ the rules that cut a text before the merges

def rules(tokenizer: dict) -> list[str]:
    """The maker's expressions, in their order, as llama.cpp's `unicode_regex_split` applies them. `tokenizer`: the content of a tokenizer.json. ValueError when the engine could not cut with them as the maker does."""
    found = expressions(tokenizer)
    for rule in found:
        why = _cannot(rule)
        if why:
            raise ValueError("the rule %s: %s" % (rule, why))
    return found


def expressions(tokenizer: dict) -> list[str]:
    """The maker's expressions, in their order and rewritten (`_plain`), whether the engine's general way can apply them or not: for some it has a way of its own under a name."""
    front = tokenizer.get("pre_tokenizer") or {}
    found = []
    for part in front.get("pretokenizers", []) if front.get("type") == "Sequence" else [front] if front else []:
        if part["type"] == "ByteLevel":
            if part.get("use_regex", True):
                found.append(BYTE_LEVEL)
        elif part["type"] == "Split" and (part["behavior"] == "Isolated" or part["behavior"] == "Removed" and part["invert"]):   # what the rule finds is a piece each; what it does not find is one too
            pattern = part["pattern"]
            found.append(_plain(pattern["Regex"] if "Regex" in pattern else re.sub(r"([^\w\s])", r"\\\1", pattern["String"], flags=re.ASCII)))
        else:
            raise ValueError("a text is cut by %s, for which the engine has no rule" % json.dumps({key: value for key, value in part.items() if key != "pattern"}))
    if not found:
        raise ValueError("the tokenizer has no rule that cuts a text")
    return found


def _plain(rule: str) -> str:
    """One expression in the words of std::regex, where it has others for the same: `(?i:...)` written as both cases of each letter, a possessive repeat (`++`) as a plain one, a repeat of a repeat (`{1,2}+` is one for
    the maker's library, and no possessive) as a group's, a sign for its number, `[^\\n]` for the point."""
    out, both, opened = [], [False], []   # for each open group, whether it reads both cases, and where it begins in `out`
    atom, repeat = 0, None   # where the last thing that can be repeated begins; its repeat, "" when nothing more belongs to that
    for piece in _PIECE.findall(rule):
        if _REPEAT.fullmatch(piece):
            if repeat and piece == "+" and repeat in "?*+":
                repeat = ""
            elif repeat and piece == "?" and not repeat[1:-1].isdigit():   # a lazy one
                out.append(piece)
                repeat = ""
            else:
                if repeat is not None:
                    out.insert(atom, "(?:")
                    out.append(")")
                out.append("" if piece == "{1}" else piece.replace("{,", "{0,"))
                repeat = piece
            continue
        atom, repeat = len(out), None
        if piece[0] == "(":
            both.append(both[-1] or piece == "(?i:")
            opened.append(atom)
            piece = "(?:" if piece == "(?i:" else piece
        elif piece == ")":
            both.pop()
            atom = opened.pop()
        elif piece == ".":
            piece = r"[^\n]"
        else:
            piece = re.sub(_SIGN + r"|\\.", _sign, piece, flags=re.DOTALL)
            piece = _both_cases(piece) if both[-1] else piece
        out.append(piece)
    return "".join(out)


def _sign(found) -> str:
    """A sign for its number (`\\u0041`); every other escape as it is."""
    number = re.fullmatch(r"\\[ux]\{?([0-9A-Fa-f]{2,})\}?", found.group())
    if not number:
        return found.group()
    sign = chr(int(number.group(1), 16))
    return "\\" + sign if sign.isascii() and sign.isprintable() and not sign.isalnum() and sign != " " else sign


def _both_cases(piece: str) -> str:
    """A letter, or each letter and each range of letters of a class, in both cases."""
    def pair(found) -> str:
        word = found.group()
        if word[0] == "\\" or word.lower() == word.upper():
            return word
        return word.lower() + word.upper()
    if piece[0] == "[":
        return re.sub(r"\\[pP]\{[^}]*\}|\\.|[a-z]-[a-z]|[A-Z]-[A-Z]|[^\W\d_]", pair, piece, flags=re.DOTALL)
    return "[%s]" % pair(re.match(".", piece)) if len(piece) == 1 and piece.lower() != piece.upper() else piece


def _cannot(rule: str) -> str | None:
    """Why the engine's general way does not apply a rule that `_plain` wrote, or would read it in another way than the maker's library: it is std::regex, and a text is one byte for each sign there as soon as a
    rule names a category. None when it can. The engine asks the same of the rules of a file before it takes them (unicode_regex_refusal), and has the last word (`engine`)."""
    for piece in _PIECE.findall(rule):
        if piece[0] == "(" and piece not in ("(", "(?:", "(?=", "(?!"):
            return "the engine has no group %s" % piece
        if piece in ("^", "$"):
            return "the engine has no %s that sees the ends of a line as the maker's library does" % piece
        if piece[0] == "[" and re.search(r"(?<!\\)\[|&&", piece[1:]):
            return "the engine has no class inside a class"
        for word in re.findall(r"\\[pP](?:\{[^}]*\})?|\\.", piece, re.DOTALL):
            if not (word[1] == "p" and word[3:-1] in CATEGORIES or word[1] in "sSnrtf" or not word[1].isalnum()):
                return "the engine has no %s" % word
    if any(sign.isspace() and not sign.isascii() for sign in rule):
        return r"the engine has no white space outside ASCII but in \s and \S"
    if r"\p{" in rule and not rule.isascii():
        return "the engine has no rule with both a category and a sign outside ASCII"
    return None


def known(source: str) -> dict:
    """{name: {"rules": [...], "ignore_merges": bool}} of the names that `src/llama-vocab.cpp` has for its rules, in its order. A name that cuts without the byte alphabet is left out."""
    source = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', lambda found: found.group(1) or "", source, flags=re.DOTALL)   # the older forms of a rule stand in comments
    by_type, types = {}, []
    for word in re.finditer(r'case LLAMA_VOCAB_PRE_TYPE_(\w+):|regex_exprs\s*=\s*\{(.*?)\};|(byte_encode\s*=\s*false)|(break;)', source, re.DOTALL):
        kind, expressions, raw, end = word.groups()
        if kind:
            types.append(kind)
        elif expressions:
            made = [_text(part) for part in re.findall(r'"(?:\\.|[^"\\])*"(?:\s*"(?:\\.|[^"\\])*")*', expressions, re.DOTALL)]
            by_type.update({each: made for each in types})
        elif raw:
            by_type.update({each: None for each in types})
        else:
            types = []
    found = {}
    for names, body in re.findall(r'if \(((?:\s*tokenizer_pre == "[^"]*"\s*(?:\|\|)?)+)\)\s*\{(.*?)\}', source, re.DOTALL):
        kind = re.search(r"pre_type = LLAMA_VOCAB_PRE_TYPE_(\w+);", body)
        for name in re.findall(r'"([^"]*)"', names) if kind and by_type.get(kind.group(1)) else ():
            found[name] = {"rules": by_type[kind.group(1)], "ignore_merges": bool(re.search(r"ignore_merges\s*=\s*true", body))}
    return found


def _text(literal: str) -> str:
    """The text of a C++ string literal, or of several that stand one after the other."""
    signs = {"n": "\n", "r": "\r", "t": "\t", "v": "\v", "f": "\f", "0": "\0"}
    inside = "".join(re.findall(r'"((?:\\.|[^"\\])*)"', literal, re.DOTALL))
    return re.sub(r"\\(u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}|x[0-9A-Fa-f]{2}|.)",
                  lambda found: chr(int(found.group(1)[1:], 16)) if len(found.group(1)) > 1 else signs.get(found.group(1), found.group(1)), inside, flags=re.DOTALL)


def name_of(cut: list, ignore_merges: bool, names: dict) -> str | None:
    """The first of the engine's `names` (`known`) whose rules are `cut` (`expressions`) and that takes a whole word of the vocabulary before the merges as the tokenizer does (`ignore_merges`)."""
    return next((name for name, entry in names.items() if [_plain(rule) for rule in entry["rules"]] == cut and entry["ignore_merges"] == ignore_merges), None)


def near_name(cut: list, ignore_merges: bool, names: dict) -> str | None:
    """The first of the engine's `names` that has the same alternatives as `cut` in another arrangement. The engine's own way for one rule stands alone in its list, so its authors write an alternative of the maker's one long
    rule as a rule after it (`\\p{N}{1,3}` of `tiny_aya`). The arrangement can matter, and only the comparison of the texts says whether it does here: this name is for a tokenizer whose rules the general way cannot apply."""
    wanted = _alternatives(cut)
    return next((name for name, entry in names.items() if entry["ignore_merges"] == ignore_merges and _alternatives([_plain(rule) for rule in entry["rules"] or ()]) == wanted), None)


def _alternatives(rules: list) -> list:
    """What stands between the outermost `|` of all the rules, sorted."""
    found = []
    for rule in rules:
        depth, now = 0, ""
        for piece in _PIECE.findall(rule):
            depth += (piece[0] == "(") - (piece == ")")
            if piece == "|" and not depth:
                found.append(now)
                now = ""
            else:
                now += piece
        found.append(now)
    return sorted(found)


# ------------------------------------------------------------------ the questions, and who answers

def composes(tokenizer: dict) -> bool:
    """Whether the tokenizer composes a letter and its accent into one sign before it cuts (NFC). The engine does not: such a tokenizer is asked for the composed text, which is what people write."""
    return '"NFC"' in json.dumps(tokenizer.get("normalizer"))


def questions(texts_dir: str, added: list, nfc: bool) -> dict:
    """{"texts": {name: text}, "special": {token: sentence}}, the same for both sides."""
    texts = {}
    for file in sorted(name for name in os.listdir(texts_dir) if name.endswith(".txt")):
        with open(os.path.join(texts_dir, file), encoding="utf-8", newline="") as stream:
            texts[file[:-4]] = stream.read()
    if nfc:
        texts = {name: unicodedata.normalize("NFC", text) for name, text in texts.items()}
    return {"texts": texts, "special": {token: SENTENCE % token for token in added}}


def load(source: str, own_code: bool = False) -> tuple:
    """(the maker's tokenizer, the content of its tokenizer.json as the library uses it, its added tokens). None in the second place for one that has no such form."""
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=own_code)
    inside = getattr(tokenizer, "backend_tokenizer", None)
    return tokenizer, json.loads(inside.to_str()) if inside is not None else None, [str(token) for token in tokenizer.added_tokens_decoder.values()]


def maker(source: str, texts_dir: str, own_code: bool = False) -> dict:
    """What the maker's program answers. The chat template is told that the model may think, as llama-server tells it."""
    tokenizer, inside, added = load(source, own_code)

    def cut(text: str) -> list:
        return [int(token) for token in tokenizer(text, add_special_tokens=False)["input_ids"]]
    asked = questions(texts_dir, added, composes(inside or {}))
    said = {kind: {name: cut(text) for name, text in asked[kind].items()} for kind in ("texts", "special")}
    said["prompt"] = None
    if tokenizer.chat_template:
        text = tokenizer.apply_chat_template(TALK, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        said["prompt"] = {"text": text, "tokens": cut(text)}
    return said


def vocabulary(checkout: str, source: str, tokenizer, inside: dict | None):
    """The `vocabulary` of the table. For a tokenizer of the byte alphabet: "gpt2" when the converter recognises it, else the name of the engine whose rules are the tokenizer's, else the rules themselves, or, when the
    engine cannot apply them, a name with the same alternatives in another arrangement; for any other one its sentencepiece file, else what the converter makes of its tokenizer.json."""
    inside = inside or {}
    if "ByteLevel" in json.dumps([inside.get("pre_tokenizer"), inside.get("decoder")]):
        sys.path[:0] = [checkout, os.path.join(checkout, "gguf-py")]
        from conversion.base import TextModel
        try:
            TextModel.get_vocab_base_pre(None, tokenizer)
            return "gpt2"
        except NotImplementedError:
            pass   # it knows a tokenizer by the tokens of one text: a new vocabulary is unknown to it also when its rules are old
        with open(os.path.join(checkout, "src", "llama-vocab.cpp"), encoding="utf-8") as stream:
            asked = expressions(inside), bool(inside["model"].get("ignore_merges")), known(stream.read())
        name = name_of(*asked) or (near_name(*asked) if any(map(_cannot, asked[0])) else None)
        return {"kind": "gpt2", "pre": name} if name else {"kind": "gpt2", "rules": rules(inside)}
    if os.path.exists(os.path.join(source, "tokenizer.model")):
        front = json.dumps([inside.get("normalizer"), inside.get("pre_tokenizer")])
        return {"kind": "sentencepiece", "add_space_prefix": not inside or '"Prepend"' in front or bool(re.search(r'"prepend_scheme": "(?:always|first)"', front))}
    return "llama_hf"


def whole_vocabulary(small: str, source: str, out: str) -> None:
    """The small model of `small` in `out` with the maker's vocabulary: his files of the tokenizer, the numbers of his special tokens, and as many rows as he has in the embedding and in the output matrix."""
    from safetensors.numpy import load_file, save_file
    import numpy
    os.makedirs(out)
    with open(os.path.join(small, "config.json"), encoding="utf-8") as stream:
        config = json.load(stream)
    with open(os.path.join(source, "config.json"), encoding="utf-8") as stream:
        real = json.load(stream)
    ours, theirs = _text_part(config), _text_part(real)
    few, many = ours["vocab_size"], theirs["vocab_size"]
    for target, given in ((config, real), (ours, theirs)):
        target.update({key: value for key, value in given.items() if key.endswith("token_id") or key in ("vocab_size", "padded_vocab_size") and key in target})
    for name in os.listdir(source):
        if name != "config.json" and name.endswith((".json", ".model", ".txt", ".jinja")) and not name.endswith(".index.json"):
            shutil.copy(os.path.join(source, name), os.path.join(out, name))
    with open(os.path.join(out, "config.json"), "w", encoding="utf-8") as stream:
        json.dump(config, stream, indent=1)
    state = {}
    for file in sorted(name for name in os.listdir(small) if name.endswith(".safetensors")):
        for name, value in load_file(os.path.join(small, file)).items():
            grows = value.shape[0] == few and not re.search(r"\.\d+\.", name)   # a tensor of no layer
            state[name] = numpy.zeros((many, *value.shape[1:]), value.dtype) if grows else value
    save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})


def _text_part(config: dict) -> dict:
    """The configuration of the language model inside a configuration that holds more than one."""
    return next((config[key] for key in ("text_config", "llm_config", "language_config") if isinstance(config.get(key), dict)), config)


def engine(checkout: str, build: str, small: str, source: str, table_file: str, texts_dir: str, out: str, own_code: bool = False) -> dict:
    """What the engine answers, with the vocabulary settled in `out`/table-text.json. {"cannot": why} when it has no way to cut a text as this tokenizer does: the table cannot say it, or the converter or the engine
    refuses the vocabulary. The same small model with the same table was judged right without one, so what they refuse now is that."""
    tokenizer, inside, added = load(source, own_code)
    try:
        settled = vocabulary(checkout, source, tokenizer, inside)
    except ValueError as error:
        return {"cannot": str(error)}
    with open(table_file, encoding="utf-8") as stream:
        table = dict(json.load(stream), vocabulary=settled)
    table_text, model, gguf = (os.path.join(out, name) for name in ("table-text.json", "model", "model.gguf"))
    with open(table_text, "w", encoding="utf-8") as stream:
        json.dump(table, stream, ensure_ascii=False, indent=1)
    whole_vocabulary(small, source, model)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import real
    try:
        real.convert(checkout, model, table_text, gguf, "f32")
    except Exception as error:
        if isinstance(error, MemoryError) or getattr(error, "errno", None):   # the machine's fault, and no word on the vocabulary
            raise
        traceback.print_exc()
        return {"cannot": "the converter makes no vocabulary of this tokenizer: %s: %s" % (type(error).__name__, error)}
    asked = questions(texts_dir, added, composes(inside or {}))
    try:
        return ask(os.path.join(build, "bin", "llama-server"), gguf, asked, bool(tokenizer.chat_template), os.path.join(out, "server.log"))
    except NotReady as error:
        if not error.refused:
            raise
        return {"cannot": "the engine does not take this vocabulary: " + error.refused}


def ask(server: str, model: str, asked: dict, talk: bool, log: str) -> dict:
    """The answers of llama-server, on the processors alone, for the file `model`. `front`: what the engine puts in front of a text by itself."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with open(log, "w", encoding="utf-8") as stream:
        running = subprocess.Popen([server, "-m", model, "--host", "127.0.0.1", "--port", str(port), "--device", "none", "-ngl", "0", "-c", "512", "-np", "1", "-cram", "0", "--no-warmup", "--no-repack", "--no-webui"],
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=ANSWER_S)

    def post(path: str, body: dict) -> dict:
        connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        answer = connection.getresponse()
        text = answer.read().decode("utf-8", "replace")
        if answer.status != 200:
            raise ValueError("%s answered %d: %s" % (path, answer.status, text[:500]))
        return json.loads(text)

    def cut(text: str, front: bool = False) -> list:
        return post("/tokenize", {"content": text, "add_special": front, "parse_special": True})["tokens"]
    try:
        _wait(running, port, log)
        said = {kind: {name: cut(text) for name, text in asked[kind].items()} for kind in ("texts", "special")}
        said.update(prompt=None, front=cut("", front=True))
        if talk:
            try:
                text = post("/apply-template", {"messages": TALK, "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
                said["prompt"] = {"text": text, "tokens": cut(text)}
            except ValueError as error:   # its engine for templates does not know something of this one
                said["prompt"] = {"error": str(error)}
        return said
    finally:
        connection.close()
        running.kill()
        running.wait()


class NotReady(RuntimeError):
    """llama-server ended before it was ready, or did not get there. `refused`: its own words when it was the file that it did not take, else None."""

    def __init__(self, said: list):
        super().__init__("llama-server is not ready: " + " | ".join([line for line in said if "error" in line][:3] or said[-3:]))   # the first says why, those after it that there was one
        why = re.search(r"error loading model: (?:error loading model vocabulary: )?(.*)", "\n".join(said))
        self.refused = why and why.group(1)


def _wait(running: subprocess.Popen, port: int, log: str) -> None:
    """Return when the server is ready."""
    end = time.monotonic() + READY_S
    while running.poll() is None and time.monotonic() < end:
        probe = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            probe.request("GET", "/health")
            if probe.getresponse().status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass   # not listening yet
        finally:
            probe.close()
        time.sleep(0.1)
    with open(log, encoding="utf-8", errors="replace") as stream:
        raise NotReady([line.strip() for line in stream if line.strip()])


# ------------------------------------------------------------------ the comparison

def compare(maker: dict, engine: dict) -> dict:
    """{"passed", "texts": {name: count}, "first_difference": {"text", "at", "maker", "engine"} | None, "prompt": "same" | "differs" | "none", "message"}. A token is None where a side has no more."""
    result = {"passed": False, "texts": {name: len(tokens) for name, tokens in maker["texts"].items()}, "first_difference": None, "prompt": "none", "message": "every token is the maker's"}
    if "cannot" in engine:
        return dict(result, message=engine["cannot"])
    pairs = [(name, tokens, engine["texts"][name]) for name, tokens in maker["texts"].items()] + [("special " + name, tokens, engine["special"].get(name, [])) for name, tokens in maker["special"].items()]
    said, answered = maker["prompt"], engine["prompt"]
    if said and "error" in answered:
        result["prompt"] = "differs"
    elif said:
        theirs = engine["front"] + answered["tokens"]   # the server leaves out of the text what the engine will put in front by itself, and puts it there for every talk
        result["prompt"] = "same" if said["tokens"] == theirs else "differs"
        pairs.append(("prompt", said["tokens"], theirs))
    for name, theirs, ours in pairs:
        if theirs != ours:
            at = next((i for i, (one, other) in enumerate(zip(theirs, ours)) if one != other), min(len(theirs), len(ours)))
            result["first_difference"] = {"text": name, "at": at, "maker": theirs[at] if at < len(theirs) else None, "engine": ours[at] if at < len(ours) else None}
            break
    if result["first_difference"]:
        result["message"] = "%(text)s: token %(at)d is %(maker)s for the maker and %(engine)s for the engine" % result["first_difference"]
    elif result["prompt"] == "differs":
        result["message"] = "prompt: " + answered["error"]
    result["passed"] = result["first_difference"] is None and result["prompt"] != "differs"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, places in (("maker", "source texts out"), ("engine", "checkout build small source table texts out"), ("ask", "server model texts out"), ("compare", "maker engine out")):
        one = commands.add_parser(command)
        for place in places.split():
            one.add_argument(place)
        if command in ("maker", "engine"):
            one.add_argument("--own-code", action="store_true", help="the tokenizer is a program in the maker's folder: only in the box, and only after the user said yes")
    a = parser.parse_args()
    out = a.out
    try:
        if a.command == "maker":
            said = maker(a.source, a.texts, a.own_code)
        elif a.command == "engine":
            said, out = engine(a.checkout, a.build, a.small, a.source, a.table, a.texts, a.out, a.own_code), os.path.join(a.out, "engine.json")
        elif a.command == "ask":
            said = ask(a.server, a.model, questions(a.texts, [], False), False, a.out + ".log")
        else:
            with open(a.maker, encoding="utf-8") as one, open(a.engine, encoding="utf-8") as other:
                said = compare(json.load(one), json.load(other))
    except Exception as error:   # a tokenizer, a converter or an engine may stop in any way
        traceback.print_exc()
        print("stopped: %s: %s" % (type(error).__name__, error), flush=True)
        return 3
    with open(out, "w", encoding="utf-8") as stream:
        json.dump(said, stream, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())

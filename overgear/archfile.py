"""From the maker's weights to a file that this machine runs: the second half of `overgear arch`, once a table is right on the two tiny models (`overgear.archjudge`).

What is made here is as unread as the engine that reads it, so numbers judge each piece before the next one is made of it, and the cheap questions come before the downloads:

| Function | What it makes | What judges it |
|---|---|---|
| `text` | the vocabulary of the table | the tokens of whole texts and of the chat template, against the maker's own tokenizer |
| `need`, `weights` | the maker's files on the disk | the room for all that will stand there, before the first byte; the size and the sha256 of each file |
| `cut` | the first layers of the real weights as a model of their own | the maker's program, with the limits of the tiny models (`judge/compare.py`) |
| `whole`, `smaller` | the weights in one file, and the file of the quantization that `quant_for` chose | |
| `card` | | how much five known texts surprise that file, on the card: what the processors compute right a kernel of the card can still get wrong |

A program of the maker, the converter and the engine under test run in the boxes of `archjudge.box`, each shown only what it needs: the engine never sees an answer. Nothing here imports the scripts of `overgear/judge/`. The
maker's files stay as they came; what a function made for the next one alone (a cut, a file of the whole) goes away with it or with its caller. The files and their keys are in overgear/docs/REFERENCE.md."""

from __future__ import annotations

import collections
import contextlib
import glob
import hashlib
import json
import math
import os
import re
import shutil
import subprocess

from firemine import classify, cli as firemine_cli, config as firemine_config, gguf, httpd, matrix
from overgear import archjudge, choose, find, fsio, hf, launcher, numerics, phases, rules, series
from overgear.fsio import read_json as _read

JUDGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "judge")
TEXTS = os.path.join(JUDGE, "texts")
TEXT, CUT, CARD, EXPECTED, TABLE = "TEXT.json", "CUT.json", "CARD.json", "EXPECTED.json", "table-text.json"
# What the engine made of the texts, in the folder of a job: the step `text` leaves it, `cut` and `card` read it.
TOKENS = os.path.join("text", "engine", "engine.json")

# The bits that a weight takes in a file of each type, tensors that stay larger included: those that `llama-quantize` gives for a model of 8 billion weights. Every one of them can be made without a table of importance, which
# nobody has made of a model that no engine read.
BITS = {"BF16": 16.0, "F16": 16.0, "Q8_0": 8.5, "Q6_K": 6.57, "Q5_1": 6.04, "Q5_K_M": 5.7, "Q5_K_S": 5.57, "Q5_0": 5.57, "Q4_1": 5.11, "Q4_K_M": 4.9, "Q4_K_S": 4.68, "Q4_0": 4.64, "IQ4_NL": 4.5, "Q3_K_L": 4.31,
        "IQ4_XS": 4.25, "Q3_K_M": 4.0, "IQ3_M": 3.66, "Q3_K_S": 3.65, "IQ3_S": 3.44, "IQ3_XS": 3.3, "Q2_K": 3.17}
# Those that are chosen when he names none, the largest first. Under the last one a file made without that table answers worse than the size that it saves is worth.
CHOICE = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M")

# The first layers of the real weights: at most so many, in at most so many bytes of 32-bit numbers, with so many rows of the vocabulary, on so many tokens. The angle of a rotation is less exact in 32 bits the farther a
# token stands from the first one: with 1186 tokens a right engine came to 94 % of the limit for one token.
CUT_LAYERS, CUT_BYTES, CUT_ROWS, CUT_TOKENS = 4, 30 << 30, 4096, 512
# The engine's passes over them, as archjudge.PASSES has them but for what is recorded: every tensor of a wide layer would be gigabytes.
CUT_PASSES = ("whole:512:0:1:layers", "split:7:0:1:layers", "step:512:20:1:layers")
# What a box holds beside the weights that it reads, and how long the slow ones may take: 300 GB of weights are read and written once from a SATA disk in half an hour.
BOX_GIB, WHOLE_GIB = 4.0, 12.0
CUT_S, WHOLE_S = 3600.0, 6 * 3600.0
# What the maker's tokenizer reads of his repository.
WORDS = re.compile(r"(?:generation_)?config\.json|(?:tokenizer|vocab|merges|added_tokens|special_tokens_map|chat_template|spiece|sentencepiece).*|.*\.(?:model|tiktoken|jinja|py)")
PARTS = ("text_config", "llm_config", "language_config")  # where the language model stands in a configuration that has more than one
LAYER = re.compile(r"^(?:.*?\b)(?:layers|h|blocks|block)\.(\d+)\.(.*)$")  # as judge/cut.py reads the name of a tensor
EXPERT = re.compile(r"\bexperts\.(?:\d+\.)?([^.]+)")
# A key whose number says which layers are of another kind (every n-th one): the layers do not show it.
BY_NUMBER = re.compile(r"pattern|period|interval|every|step")


class ArchFileError(ValueError):
    pass


class Room(ArchFileError):
    """The disk has no room: `needed` bytes are still to come at the moment when the most stands there, and `lacks` of them would be under the free floor of `hf`."""

    def __init__(self, needed: int, lacks: int, place: str):
        super().__init__("%.1f GB more have to stand in %s at the same time, %.1f GB more than it has over the floor of %g GiB; free them" % (needed / 1e9, place, lacks / 1e9, hf.FREE_FLOOR_BYTES / 2**30))
        self.needed, self.lacks = needed, lacks


class Malformed(ArchFileError):
    """The maker's configuration is not what every model has. `says` is the sentence for the user."""

    def __init__(self, repo: str, what: str):
        name = repo.split("/")[-1]
        super().__init__("config.json of %s is not what a model has: %s; its maker has to correct it" % (name, what))
        self.says = "La configurazione di «%s» non è scritta come dovrebbe: aspetto che chi l'ha fatto la corregga." % name


def configuration(directory: str, repo: str) -> dict:
    """The maker's config.json in `directory`, with the forms that its readers here count on; `Malformed` when it has others. What is right in it is for the judge to say."""
    try:
        config = _read(os.path.join(directory, "config.json"))
    except FileNotFoundError:
        raise Malformed(repo, "there is none") from None
    except (ValueError, RecursionError):
        raise Malformed(repo, "it is not JSON") from None
    if not isinstance(config, dict):
        raise Malformed(repo, "it is not keys with their values")
    for part in (config, _language_part(config)):
        for key in ("architectures", "layer_types"):
            if (words := part.get(key)) is not None and not (isinstance(words, list) and all(isinstance(word, str) for word in words)):
                raise Malformed(repo, "%s is not a list of words" % key)
        if (window := part.get("sliding_window")) is not None and type(window) is not int:
            raise Malformed(repo, "sliding_window is not a number")
    return config


def _drop(folder: str, *names: str) -> None:
    for path in (os.path.join(folder, name) for name in names):
        if os.path.isdir(path):
            shutil.rmtree(path)
        elif os.path.exists(path):
            os.unlink(path)


# ------------------------------------------------------------------ the room, and the size of the file

def _type(quant: str) -> str:
    if quant.upper() not in BITS:
        raise ArchFileError("no file of the type %s can be made of the maker's weights (a smaller one needs a table of importance that nobody made); name one of %s" % (quant, ", ".join(BITS)))
    return quant.upper()


def _here(directory: str, file: dict) -> int:
    """The bytes of a file of the maker that are on the disk already: all of them, or those of a download that was cut."""
    path = os.path.join(directory, file["path"])
    return next((os.path.getsize(each) for each in (path, path + ".part") if os.path.isfile(each)), 0)


def _over_the_floor(directory: str) -> int:
    """The free bytes of the disk of `directory`, which may not exist yet, that may be used."""
    while not os.path.exists(directory):
        directory = os.path.dirname(directory)
    return shutil.disk_usage(directory).free - hf.FREE_FLOOR_BYTES


def need(source: dict, quant: str, directory: str | None = None) -> dict:
    """The bytes of all that the way from the maker's weights to a file of the type `quant` puts on the disk: `weights`, `whole` (all of it in one file: of the type `whole_type`, bf16, or q8_0 when that one has no room),
    `file`, and `peak`, the three together, which stand there at the same time. What a judgement leaves for a moment (`cut`) is not counted: it is what the floor is for. Room when q8_0 has none either. `directory` is where
    the weights go, the folder of a download when it is not given; what stands there of them already takes no more room."""
    quant, directory = _type(quant), os.path.abspath(directory or find._directory(firemine_config.load(), source["repo"]))
    his = [file for file in source["files"] if file["path"].endswith(".safetensors")]
    weights, file, free = sum(each["bytes"] for each in his), round(source["parameters"] * BITS[quant] / 8), _over_the_floor(directory)
    for kind in ("BF16",) if BITS[quant] == 16 else ("BF16", "Q8_0"):  # 16 bits are not made of 8
        whole = round(source["parameters"] * BITS[kind] / 8)
        needed = weights + whole + file - sum(_here(directory, each) for each in his)
        if needed <= free:
            return {"weights": weights, "whole": whole, "whole_type": kind.lower(), "file": file, "peak": weights + whole + file}
    raise Room(needed, needed - free, directory)


def quant_for(app: httpd.App, source: dict, context: int | None, quant: str | None, maker_config: dict | None = None) -> str:
    """The quantization of the file: his (`quant`), else the largest of `CHOICE` that a language engine of this machine holds at `context` by the launcher's own count, on the card, or on the card and in the RAM when the
    model has experts. Without `context`, the contexts of an upgrade (`choose.contexts`), the longest first. There is no file to ask about, so it is asked of the maker's tensors in 16 bits with every size in the ratio of the
    bits (`choose.scaled`). `maker_config` is his config.json: which layers see a window alone, and the context that he trained for. ArchFileError when none fits."""
    if quant:
        return _type(quant)
    model, reading = _as_a_file(source, maker_config or {}), app.decision_hardware()
    contexts = choose.contexts(model["params"]["max_position_embeddings"], context)
    for tokens in contexts:
        for name in CHOICE:
            if _fits(app, reading, choose.scaled(model, source["parameters"] * BITS[name] / 8), tokens):
                return name
    raise ArchFileError("no file of %s from %s down to %s fits this machine at %d tokens of context; name a shorter context" % (source["repo"], CHOICE[0], CHOICE[-1], contexts[-1]))


def _fits(app: httpd.App, reading: dict, model: dict, context: int) -> bool:
    """Whether an engine starts the model at `context` and answers from its memory: the rule of `upgrade.Runner._fits`, for a file that has no drafter. The launcher takes the context of a dense model as it is asked, so what
    its row says that the engine would hold of the card is looked at too."""
    costs = matrix.constants(app.config.get("cost"))
    machine = matrix.Context(reading, {}, costs, app.config["gpu"])
    card = (machine.vram_bytes or 0) - (costs["vram_runtime_reserve_mib"] + machine.desktop_reserve_mib()) * matrix.MIB
    return any(row["runnable"] and (row["config"].get("max_context") or context) >= context and row["config"].get("gpu_layers") is None and "disk_backed" not in [warning["code"] for warning in row["warnings"]]
               and (row.get("engine_vram") is None or row["engine_vram"]["vram_bytes"] <= card) for row in phases._language_rows(app.decide(model, reading, context)).values())


def _language_part(config: dict) -> dict:
    return next((config[key] for key in PARTS if isinstance(config.get(key), dict)), config)


def _as_a_file(source: dict, maker_config: dict) -> dict:
    """The launcher's description (`firemine.classify`) of a file with the maker's tensors in 16 bits: their sizes, layer by layer, and what a token of context takes. What `maker_config` does not say costs the most that it
    can: each layer keeps the whole context, and keys that are no matrix of their own are as wide as the model."""
    text, sizes, keys, width = _language_part(maker_config), collections.Counter(), 0, 0
    for name, (_, shape) in source["tensors"].items():
        found, count = LAYER.match(name), math.prod(shape)
        if found:
            expert = EXPERT.search(found[2])
            sizes["blk.%s.%s" % (found[1], expert[1] + "_exps.weight" if expert else found[2])] += count
            keys = max(keys, shape[0]) if re.search(r"\b(?:k_proj|key|key_proj|wk)\.weight$", found[2]) else keys
        else:
            table = len(shape) == 2 and re.search(r"embed|wte", name) and "token_embd.weight" not in sizes
            sizes["token_embd.weight" if table else name] += count
            width = shape[1] if table else width
    layers = 1 + max(int(name.split(".")[1]) for name in sizes if name.startswith("blk."))
    about = {"block_count": layers, "embedding_length": width, "attention.head_count": 1, "attention.head_count_kv": 1, "attention.key_length": keys or width, "attention.value_length": keys or width}
    if isinstance(text.get("max_position_embeddings"), int):
        about["context_length"] = text["max_position_embeddings"]
    kinds = text.get("layer_types") or []
    if len(kinds) == layers and "sliding_attention" in kinds and text.get("sliding_window"):
        about.update({"attention.sliding_window": text["sliding_window"], "attention.sliding_window_pattern": gguf.ArrayValue(gguf._BOOL, layers, tuple(kind == "sliding_attention" for kind in kinds))})
    tensors = [gguf.Tensor(name, (count,), gguf.TYPE_IDS["BF16"], 0, stored_bytes=2 * count) for name, count in sizes.items()]
    header = {"general.architecture": "fm-composed", **{"fm-composed." + key: value for key, value in about.items()}}
    return classify.describe(gguf.model_of([gguf.GgufFile(source["repo"].split("/")[-1] + ".gguf", 3, header, tensors, 0, 2 * sum(sizes.values()))]))


# ------------------------------------------------------------------ the downloads

def brought(repo: str, quant: str, paths: list[str]) -> dict:
    """The entry of an upgrade's `brought` for files that are whole: with the size and the time of each, so that a file that is another one by the day that he deletes them is his and stays."""
    files = [{"path": path, "bytes": os.stat(path).st_size, "mtime_ns": os.stat(path).st_mtime_ns} for path in paths]
    return {"repo": repo, "quant": quant, "files": files, "bytes": sum(file["bytes"] for file in files)}


def weights(source: dict, directory: str, base_url: str = hf.BASE_URL, note=print, quant: str | None = None) -> dict:
    """Bring the maker's files, his weights and all that is read beside them, into `directory`, each at the commit that was looked at and checked (`hf.download`), and return their entry of `brought`; it has the files that
    were there before too: who keeps the record knows which. A download that was cut goes on where it stopped. Room before the first byte: for all that is made of them when `quant` says what (`need`), else for them alone."""
    directory = os.path.abspath(directory)
    places = {file["path"]: os.path.normpath(os.path.join(directory, file["path"])) for file in source["files"]}
    for path, place in places.items():
        if not place.startswith(directory + os.sep):  # the names are the site's
            raise ArchFileError("%s has a file named %r, which would be written outside %s; it is not downloaded" % (source["repo"], path, directory))
    needed, free = sum(file["bytes"] - _here(directory, file) for file in source["files"]), _over_the_floor(directory)
    if quant:
        need(source, quant, directory)
    elif needed > free:
        raise Room(needed, needed - free, directory)
    for file in source["files"]:
        hf.download(source["repo"], source["sha"], file["path"], file["bytes"], file["sha256"], places[file["path"]], base_url, note)
    types = collections.Counter()
    for kind, shape in source["tensors"].values():
        types[kind] += math.prod(shape)
    return brought(source["repo"], types.most_common(1)[0][0], list(places.values()))


# ------------------------------------------------------------------ the boxes

def _why(done: archjudge.Boxed, memory_gib: float = archjudge.MEMORY_GIB, is_engine: bool = False) -> str:
    """Why a program did not end well, in a line, as `archjudge` finds it in what it said. `memory_gib` is what its box had."""
    return "signal 9 ended it: it may use %.1f GiB of memory" % memory_gib if done.code == -9 else archjudge._one_line(archjudge._why(done, is_engine))


def _boxed(what: str, log: str, words: list, write: str, read: list, env: archjudge.Environment, memory_gib: float = archjudge.MEMORY_GIB, **limits) -> None:
    """A box whose program must end well: when it does not there is nothing to judge, and ArchFileError says why. All that it said is then in `log`."""
    done = archjudge.box(words, write, read, env, memory_gib=memory_gib, **limits)
    if done.code:
        fsio.write_text(log, done.text + "\n")
        raise ArchFileError("%s stopped: %s; all that it said is in %s" % (what, _why(done, memory_gib), log))


def _script(env: archjudge.Environment, name: str, *words) -> list:
    """A script of the judge's folder: it finds modules in its environment and where it says so itself, never where it runs."""
    return [env.python, "-s", "-P", os.path.join(JUDGE, name), *words]


def _own_code(maker: str) -> bool:
    """Whether the reference is the maker's own Python: he has said that it may run, in a box."""
    return _read(os.path.join(maker, "MAKER.json"))["own_code"]


# ------------------------------------------------------------------ the words

def text(env: archjudge.Environment, engine: archjudge.Engine, maker: str, source_dir: str, table_path: str, directory: str) -> dict:
    """Whether the engine cuts a text into the tokens that the maker's tokenizer makes of it, and writes the same prompt from the same talk: the record that is written as `directory`/TEXT.json. Three boxes
    (`judge/tokens.py`): the maker's tokenizer; the engine, a server on the processors with the tiny model, the real vocabulary and no answer of the maker's; the comparison. The engine's box settles the `vocabulary` of the
    table first, and the table with it is `directory`/table-text.json: every later step converts with that one. `passed` is False too when the engine has no way to cut as this tokenizer does (`message` says why).
    ArchFileError when a program ends before there is anything to compare. `source_dir` has the maker's configuration, his tokenizer's files and his Python files at its top."""
    maker, source_dir, table_path, directory = map(os.path.realpath, (maker, source_dir, table_path, directory))
    scripts, own = [os.path.join(JUDGE, name) for name in ("tokens.py", "real.py")], ["--own-code"] if _own_code(maker) else []
    his, engines, compared = (os.path.join(directory, "text", name) for name in ("maker", "engine", "compared"))
    _drop(directory, "text", TEXT, TABLE)
    for folder in (his, engines, compared):
        os.makedirs(folder)
    files = [os.path.join(source_dir, name) for name in sorted(os.listdir(source_dir)) if WORDS.fullmatch(name)]
    tiny = [os.path.join(maker, "asis", name) for name in ("config.json", "model.safetensors")]
    answers = os.path.join(his, "maker.json"), os.path.join(directory, TOKENS), os.path.join(compared, "compared.json")
    _boxed("the maker's tokenizer", his + ".log", _script(env, "tokens.py", "maker", source_dir, TEXTS, answers[0], *own), his, [scripts[0], TEXTS, *files], env)
    _boxed("the engine with the maker's vocabulary", engines + ".log", _script(env, "tokens.py", "engine", engine.checkout, engine.build, os.path.dirname(tiny[0]), source_dir, table_path, TEXTS, engines, *own), engines,
           [*scripts, TEXTS, engine.checkout, engine.build, table_path, *tiny, *files], env, memory_gib=WHOLE_GIB)
    _boxed("the comparison of the tokens", compared + ".log", _script(env, "tokens.py", "compare", *answers), compared, [scripts[0], *answers[:2]], env)
    said, table = _read(answers[2]), os.path.join(engines, TABLE)
    if os.path.exists(table):  # there is none when this tokenizer cannot be said in a table
        shutil.copyfile(table, os.path.join(directory, TABLE))
    said = {"passed": said["passed"], "vocabulary": _read(table)["vocabulary"] if os.path.exists(table) else None, **{key: said[key] for key in ("texts", "first_difference", "prompt", "message")}}
    _drop(engines, "model", "model.gguf")
    fsio.write_json(os.path.join(directory, TEXT), said)
    return said


def _tokens(directory: str) -> dict:
    """What the engine made of the texts, `{"texts": {name: tokens}, "front": tokens}`; `front`: what it puts in front of every text by itself."""
    try:
        return _read(os.path.join(directory, TOKENS))
    except FileNotFoundError as missing:
        raise ArchFileError("the tokens of the texts are not in %s; the step `text` leaves them there, and for a file that was made elsewhere `python3 %s ask LLAMA_SERVER FILE.gguf %s %s` does"
                            % (missing.filename, os.path.join(JUDGE, "tokens.py"), TEXTS, missing.filename)) from None


# ------------------------------------------------------------------ the first layers of the real weights

def first_layers(maker_config: dict, tensors: dict, most: float = CUT_BYTES) -> tuple[int, int]:
    """(how many of the first layers of a model hold every kind of layer that it has, their bytes in 32 bits), at most `CUT_LAYERS` of them in at most `most` bytes. Two layers are of one kind when their tensors have the same
    names and shapes, and every list of the configuration that goes by the layer has the same word for them. A key whose number names layers (`BY_NUMBER`) shows nothing in the layers, so it takes them all. ArchFileError when
    one is too many."""
    text, shapes, common = _language_part(maker_config), collections.defaultdict(dict), []
    for name, (_, shape) in tensors.items():
        found = LAYER.match(name)
        if found:
            shapes[int(found[1])][found[2]] = shape
        else:
            common.append([min(shape[0], CUT_ROWS), *shape[1:]] if shape[:1] == [text.get("vocab_size")] else shape)
    count = 1 + max(shapes)
    facts = [{(re.sub(r"\.\d+\.", ".N.", name), *shape) for name, shape in shapes[layer].items()} for layer in range(count)]
    for key, value in text.items():
        for layer in range(count) if isinstance(value, list) else ():
            if len(value) == count:
                facts[layer].add((key, json.dumps(value[layer])))
            elif "layer" in key:  # the numbers of some layers
                facts[layer].add((key, layer in value))
    numbered = any(BY_NUMBER.search(key) and type(value) is int and value > 1 for key, value in text.items())
    enough = next(number for number in range(1, count + 1) if set().union(*facts[:number]) == set().union(*facts))

    def size(number: int) -> int:
        return 4 * sum(math.prod(shape) for shape in (*common, *(shape for layer in range(number) for shape in shapes[layer].values())))
    for number in range(min(count, CUT_LAYERS, CUT_LAYERS if numbered else enough), 0, -1):
        if size(number) <= most:
            return number, size(number)
    raise ArchFileError("one layer of the model takes %.1f GiB in 32 bits and %.1f are there for it; close what holds the memory" % (size(1) / 2**30, most / 2**30))


def cut(env: archjudge.Environment, engine: archjudge.Engine, maker: str, source: dict, weights_dir: str, table_path: str, directory: str, config: dict, note=print) -> dict:
    """The judge once more, on the maker's own weights: whether the engine computes what his program computes on the first layers (`first_layers`) and the tokens of `italiano.txt`, with the limits of the tiny models. The
    record that is written as `directory`/CUT.json has the keys of a verdict (`archjudge.verdict`) and the `layers`; `passed` is None when the converter or the engine stopped, or when his own program is too coarse to judge.
    ArchFileError when the cut cannot be made, or his program does not compute it. What a program said that stopped is in `directory`/cut.log. His program computes in 64 bits: the memory is that of the launcher's model,
    which is stopped for as long (`series.hold_gpu`)."""
    maker, weights_dir, directory = map(os.path.realpath, (maker, weights_dir, directory))
    place, log, tokens = os.path.join(directory, "cut"), os.path.join(directory, "cut.log"), _tokens(directory)
    model, made, engines, compared = (os.path.join(place, name) for name in ("model", "file", "engine", "compared"))
    _drop(directory, "cut", "cut.log", CUT)
    for folder in (model, made, engines, compared):
        os.makedirs(folder)
    ids, table, file = os.path.join(place, "ids.txt"), shutil.copyfile(table_path, os.path.join(place, "table.json")), os.path.join(made, "model.gguf")
    fsio.write_text(ids, " ".join(map(str, (tokens["front"] + tokens["texts"]["italiano"])[:CUT_TOKENS])))
    own, judge, passes = ["--own-code"] if _own_code(maker) else [], archjudge._judge(), [word for each in CUT_PASSES for word in ("--pass", each)]
    for path in glob.glob(os.path.join(glob.escape(weights_dir), "*.py")) if own else ():
        shutil.copy(path, model)
    try:
        with series.hold_gpu(config, "the first layers of %s" % source["repo"], note) as rid:
            free = series._mem_available("/") or find.machine_bytes(config)[1]
            layers, size = first_layers(configuration(weights_dir, source["repo"]), source["tensors"], min(CUT_BYTES, (free / 2**30 - 2 * BOX_GIB) / 2 * 2**30))
            room = {"memory_gib": size / 2**30 + BOX_GIB, "timeout_s": CUT_S}
            note("overgear: the maker's program and the engine on the first %d layers of %s" % (layers, source["repo"]))
            _boxed("the cut of the first layers", log, _script(env, "cut.py", weights_dir, model, "--layers", ",".join(map(str, range(layers))), "--ids", ids, "--vocab", CUT_ROWS), model,
                   [*judge, weights_dir, ids], env, **room)
            launcher.check_held(rid)
            _boxed("the maker's program on the first layers", log, _script(env, "real.py", "reference", engine.checkout, model, *own), model, [*judge, *(os.path.join(JUDGE, name) for name in ("real.py", "fill.py", "moves.json")), engine.checkout], env,
                   **{**room, "memory_gib": 2 * size / 2**30 + BOX_GIB})
            launcher.check_held(rid)
            hidden = ["/usr/bin/env", "LD_LIBRARY_PATH=" + engine.library, "GGML_NO_BACKTRACE=1", *("%s=%s" % pair for pair in numerics.CPU_ONLY_ENV.items())]
            for step, words, write, read, uses in (
                    ("conversion", _script(env, "judge.py", "convert", engine.checkout, model, file, "--fm-table", table), made, [*judge, engine.checkout, model, table], env),
                    ("engine", [*hidden, engine.tool, "--model", file, "--ids", os.path.join(model, "ids.txt"), "--out", engines, "--threads", archjudge.THREADS, *passes], engines,
                     [engine.tool, *engine.library.split(":"), file, os.path.join(model, "ids.txt")], None),
                    ("comparison", _script(env, "judge.py", "compare", model, engines, file, os.path.join(compared, "compared.json"), *passes), compared, [*judge, model, engines, made], env)):
                done = archjudge.box(words, write, read, uses, **room)
                if done.code:
                    fsio.write_text(log, done.text + "\n")
                    said = {"passed": None, "step": step, "message": _why(done, room["memory_gib"], step == "engine")}
                    break
            else:
                said = _read(os.path.join(compared, "compared.json"))
    finally:
        _drop(directory, "cut")
    said = {**{key: said.get(key) for key in ("passed", "step", "layer", "point", "message", "error", "limit")}, "layers": list(range(layers))}
    fsio.write_json(os.path.join(directory, CUT), said)
    return said


# ------------------------------------------------------------------ the file

def whole(env: archjudge.Environment, engine: archjudge.Engine, weights_dir: str, table_path: str, out: str, outtype: str) -> str:
    """The maker's weights in the one file `out`, of the type `outtype`, by the converter of the engine with the table; its path. The box shows the converter the weights and lets it write that file alone. ArchFileError when
    it does not end well: then there is no file."""
    weights_dir, table_path, out = map(os.path.realpath, (weights_dir, table_path, out))
    open(out, "wb").close()  # a box shows what is there
    done = archjudge.box(_script(env, "real.py", "convert", engine.checkout, weights_dir, table_path, out, outtype), out, [os.path.join(JUDGE, "real.py"), engine.checkout, weights_dir, table_path], env,
                         memory_gib=WHOLE_GIB, timeout_s=WHOLE_S)
    if done.code or not os.path.getsize(out):
        os.unlink(out)
        raise ArchFileError("the converter made no file of %s: %s; run the step again" % (weights_dir, _why(done, WHOLE_GIB)))
    return out


def smaller(engine: archjudge.Engine, whole: str, quant: str, out: str, keys: dict) -> str:
    """The file `out` of the type `quant`, made of `whole` by the engine's own `llama-quantize` on half of the threads, with `keys` (`{key: value}`) in its header; its path. ArchFileError when it does not end well: then
    there is no file."""
    kinds, words = {bool: "bool", int: "int", float: "float", str: "str"}, []
    for key, value in keys.items():
        words += ["--override-kv", "%s=%s:%s" % (key, kinds[type(value)], str(value).lower() if type(value) is bool else value)]
    command = [os.path.join(engine.build, "bin", "llama-quantize"), "--allow-requantize", *words, whole, out, _type(quant), str(max(1, (os.cpu_count() or 2) // 2))]  # of a whole in 8 bits too
    try:
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    except OSError as missing:
        raise ArchFileError("llama-quantize does not start: %s; run scripts/build-%s.sh" % (missing, engine.family)) from None
    if done.returncode or not os.path.isfile(out):
        with contextlib.suppress(FileNotFoundError):
            os.unlink(out)
        raise ArchFileError("llama-quantize made no %s of %s: %s; run the step again" % (_type(quant), whole, _why(archjudge.Boxed(done.returncode, done.stdout, 0.0), is_engine=True)))
    return out


# ------------------------------------------------------------------ the card

def measured() -> bool:
    """Whether EXPECTED.json has the number of each text: without one `card` passes no file, so nothing is worth a download."""
    return all(text["bits_per_byte"] for text in _read(os.path.join(TEXTS, EXPECTED))["texts"].values())


def card(path: str, directory: str, config: dict, again=None, engine_name: str = "llama-fm-vulkan", note=print) -> dict:
    """How much five texts that everybody can read surprise the file `path`, asked on the card as the launcher would start it: the record that is written as `directory`/CARD.json. `surprise` is the bits of all the tokens of
    a text (minus the base-2 logarithm of the probability of each) over its bytes, `limit` what EXPECTED.json allows it. A file that reads worse is asked once more, after `again()` has made it with the guards for the numbers
    of 16 bits, when it says that it has them and that they are off; `guards` says whether the file that was asked last has them on. ArchFileError when EXPECTED.json has no numbers yet: the record then has what was measured,
    and `passed` is None."""
    expected = _read(os.path.join(TEXTS, EXPECTED))
    limits = {name: text["bits_per_byte"] and round(expected["factor"] * text["bits_per_byte"], 4) for name, text in expected["texts"].items()}
    guards = _guards(path)
    said = _surprise(path, directory, config, expected, engine_name, note)
    if again is not None and guards is False and None not in limits.values() and not _calm(said, limits):
        note("overgear: the texts surprise the file on the card; it is made once more with the guards for the numbers of 16 bits")
        path = again() or path
        guards, said = _guards(path), _surprise(path, directory, config, expected, engine_name, note)
    record = {"passed": None if None in limits.values() else _calm(said, limits), "surprise": said, "limit": limits, "guards": bool(guards)}
    fsio.write_json(os.path.join(directory, CARD), record)
    if record["passed"] is None:
        raise ArchFileError("the numbers of %s are missing: nothing says how much its texts may surprise a file; what %s gives is in %s, and the numbers of two engines that are right go there"
                            % (os.path.join(TEXTS, EXPECTED), os.path.basename(path), os.path.join(directory, CARD)))
    return record


def _calm(surprise: dict, limits: dict) -> bool:
    return all(bits is not None and bits <= limits[name] for name, bits in surprise.items())


def _guards(path: str) -> bool | None:
    """Whether the guards for the numbers of 16 bits (`<architecture>.compose.f16_guard_...`) are on in a file, None for one that has none."""
    found = [value for key, value in gguf.open_model(path).metadata.items() if ".compose.f16_guard_" in key]
    return all(found) if found else None


def _surprise(path: str, directory: str, config: dict, expected: dict, engine_name: str, note) -> dict:
    """{text: bits per byte}; None for a text with a number that is none. The files of a run have the digest of the model's in their names: one that is there already is not made again (`numerics.run_ref_tool`), and the file
    that was made again with its guards has the same path."""
    tokens, tool, guard = _tokens(directory), numerics.check_tool(engine_name), numerics.memory_guard(rules.resolve({})["guard"], note=note)
    with open(path, "rb") as stream:
        out = os.path.join(directory, "card", hashlib.file_digest(stream, "sha256").hexdigest()[:16])
    app, descriptor = firemine_cli.local_app(config), classify.describe(gguf.open_model(path))
    plan = app.start_plan({"id": descriptor["id"], "path": path, "descriptor": descriptor, "options": {}}, engine_name, {"spec": 0}, app.decision_hardware())  # `ref_tool` has no drafts
    launch = plan["adapter"].build_launch({"id": descriptor["id"], "path": path, "descriptor": descriptor}, plan["config"], 0)
    start = {"argv": launch.argv, "env_set": launch.env_set}
    args, env = numerics.ref_args(start, start, engine_name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows, given = [], len(tokens["front"]) or 1  # each token has a probability after those before it, so one is given: what the engine puts in front of a text by itself, else the text's first
    for name in expected["texts"]:
        ids = tokens["front"] + tokens["texts"][name]
        rows.append([name, "0", numerics._ids_text(ids[:given]), numerics._ids_text(ids[given:]), "0"])
    numerics._lines(out + ".in.tsv", rows)
    with series.hold_gpu(config, "five texts to %s" % os.path.basename(path), note) as rid:
        launcher.check_held(rid)
        series.wait_for_card("/", note)
        numerics.run_ref_tool(tool, ["--model", path, "--dev", "gpu", "--mode", "score", "--in", out + ".in.tsv", *args], env, out + ".tsv", guard=guard)
    bits = collections.Counter()
    with open(out + ".tsv", encoding="utf-8") as stream:
        for name, _, _, probability, *_ in (line.split("\t") for line in stream):
            bits[name] -= float(probability) / math.log(2)
    return {name: round(bits[name] / text["bytes"], 4) if math.isfinite(bits[name]) else None for name, text in expected["texts"].items()}

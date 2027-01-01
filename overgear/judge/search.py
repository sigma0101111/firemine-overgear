"""The table of an architecture, found by trying: each table goes through the converter and the engine, and the first point of the graph whose numbers stand in no record of the maker (compare.py: `points`, `strange`) says which options
to try next. `overgear.archtable` runs it in the judge's box:

    python search.py MAKER OUT CHECKOUT TOOL LIBRARIES OPTIONS.json [--start TABLE.json] [--most 700] [--seconds 600] [--written LISTS] [--part BLOCK]

MAKER: the maker's side of the two small models (judge.py, prepare). It leaves OUT/table.json, the best table, and OUT/TABLE.json, what the search says of it (`found`). It judges nothing: judge.py does, on more passes than the one
that is run here.

The rules, in this order: each value of each option that acts on a strange point (moves.json), the usual expressions of options.json first; then two options at once; then the last step is taken back, and pairs are tried from there. A
table that is right on the first model goes to the second one, whose usual numbers are moved, and the search goes on there when it is wrong; a value that is right on both is taken before one that is right on one.

With `--part` the engine has a block that somebody writes, which can be wrong: the search ends where the numbers part at a point of that block and no layer before is right with it, because any other step would bend the table to it.

The engine of a try has a box of its own inside this one: it sees the small file, the ids, the tool and the libraries, and nothing of the maker's. Its library can hold a part that a model wrote."""
import argparse
import contextlib
import copy
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import compare
import convert
import fill
import records
from fill import E, MOVES

MODELS = ("asis", "moved")
ENGINE_S = 60
PASS = "whole:512:0:1:full"
HIDDEN = {"GGML_NO_BACKTRACE": "1", "GGML_VK_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "-1", "CUDA_VISIBLE_DEVICES": ""}


class Engine:
    """What a table is tried with: the converter of the checkout, the tool that records a graph and the libraries that it is run with."""

    def __init__(self, checkout, tool, libraries, options):
        self.checkout, self.tool, self.libraries = checkout, tool, libraries
        self.options = options
        self.by_name = {x["name"]: x for x in options["options"]}
        for i, path in enumerate((checkout, os.path.join(checkout, "gguf-py"))):
            if path not in sys.path:
                sys.path.insert(i, path)
        from conversion import base, fm_composed
        self.load_hparams, self.converter = base.ModelBase.load_hparams, fm_composed

    def run(self, gguf, ids, out):
        """The numbers of one pass in `out`, computed in a box of their own. None, or why it stopped."""
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        shown = [word for path in dict.fromkeys([self.tool, gguf, ids, *self.libraries.split(":")]) for word in ("--ro-bind", path, path)]
        words = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin", "--ro-bind", "/etc/ld.so.cache", "/etc/ld.so.cache", "--dev", "/dev", "--tmpfs", "/tmp",
                 *shown, "--bind", out, out, "--chdir", "/tmp", "--clearenv", *(word for item in {**HIDDEN, "LD_LIBRARY_PATH": self.libraries}.items() for word in ("--setenv", *item)),
                 self.tool, "--model", gguf, "--ids", ids, "--out", out, "--threads", os.environ.get("OMP_NUM_THREADS", "4"), "--pass", PASS]
        try:
            done = subprocess.run(words, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", timeout=ENGINE_S)
        except subprocess.TimeoutExpired:
            return "no answer in %d s" % ENGINE_S
        if done.returncode:
            said = [x for x in done.stderr.splitlines() if x.strip()]
            named = [x for x in said if any(word in x.lower() for word in ("ggml_assert", "error", "missing", "failed", "unknown", "bwrap"))]
            return "exit code %d: %s" % (done.returncode, " | ".join((named or said)[:3])[:500])


class Case:
    """One small model with the maker's numbers, and what each table gives on it. `folder`: the model; `ref`: the folder of its numbers; `rounding`: the maker's own, when the numbers do not say it."""

    def __init__(self, engine, folder, ids, work, rounding=None):
        self.engine, self.folder, self.ids, self.work, self.count, self.seen = engine, folder, ids, work, 0, {}
        os.makedirs(work, exist_ok=True)
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            own = json.load(f)
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):   # as the converter reads it: through the maker's class, which adds what it has by default
            config = dict(engine.load_hparams(pathlib.Path(folder), False))
        config.update({k: v for k, v in own.items() if k == "architectures" or k not in config})
        said = fill.text_of(own)
        turns = any(k.startswith("rope_") for k in said)   # his own words for the rotation, else those that his class makes of keys with other names
        self.defaults = {k: v for k, v in fill.text_of(config).items() if k not in said and not k.startswith("_") and not re.search(r"token_id|dtype", k) and not (turns and k.startswith("rope_"))}   # what the maker's class adds to his file
        self.config = engine.converter.FmComposedModel.one_rope_form(fill.text_of(config))
        from safetensors import safe_open
        with safe_open(os.path.join(folder, "model.safetensors"), "np") as f:
            self.shapes = {name: list(f.get_slice(name).get_shape()) for name in f.keys()}
        with open(os.path.join(folder, "ref", "ref.json"), encoding="utf-8") as f:
            self.info = json.load(f)
        self.limit = compare.TIMES * max(compare.LEAST, rounding if rounding is not None else self.info["rounding"]["nmse"])
        self.want = np.fromfile(os.path.join(folder, "ref", "ref.logits.f64"), np.float64)
        self.bags = compare.maker_bags([{"values": values} for _, values in records.read(os.path.join(folder, "ref", "ref.bin"))], self.want)

    def settled(self, table):
        """(the table with what nobody has to think about in order, the converter's reading of it or None, why it is refused): options without effect are taken out, and keys that nobody reads are written down as such."""
        table, read = dict(copy.deepcopy(table), not_read={}), self.engine.converter
        for name, value in MOVES["neutral"].items():
            table["options"].setdefault(name, value)
        for _ in range(8):
            try:
                return table, read.Table(copy.deepcopy(table), copy.deepcopy(self.config)), []
            except read.Refused as error:
                left = []
                for reason in error.reasons:
                    if m := re.match(r"option '(\w+)' has no effect here", reason):
                        table["options"].pop(m[1], None)
                    elif m := re.match(r"nobody read the configuration's key '(.+?)' = (.*?): an option must", reason):
                        table["not_read"][m[1]] = "unread: " + m[2]
                    else:
                        left.append(reason)
                if left:
                    return table, None, left
            except Exception as error:   # a value that no table can have
                return table, None, ["%s: %s" % (type(error).__name__, error)]
        return table, None, ["the options do not settle"]

    def measure(self, table):
        """What a table gives: {"passed", "error", "layer", "strange", "table", ...}, `strange` the points of the first wrong layer in the order of the graph; or {"stopped", "why", "table"}."""
        table, read, left = self.settled(table)
        if left:
            return {"stopped": "table", "why": left, "table": table, "passed": False}
        key = json.dumps([read.options, read.given.get("rope_factors"), table["tensors"], table["architecture"], sorted(map(str, read.own_keys.items()))], sort_keys=True, default=str)   # two ways to say the same number are one try
        if key not in self.seen:
            self.count += 1
            self.seen[key] = self._measured(table)
        return dict(self.seen[key], table=table)

    def _measured(self, table):
        path, gguf, out = os.path.join(self.work, "table.json"), os.path.join(self.work, "model.gguf"), os.path.join(self.work, "engine")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(table, f)
        said = io.StringIO()
        try:
            with contextlib.redirect_stderr(said), contextlib.redirect_stdout(said):
                convert.convert(self.engine.checkout, self.folder, gguf, "f32", path)
        except (Exception, SystemExit) as error:
            return {"stopped": "converter", "why": getattr(error, "reasons", ["%s: %s" % (type(error).__name__, str(error)[:300])]), "passed": False}
        stopped = self.engine.run(gguf, self.ids, out)
        if stopped:
            return {"stopped": "engine", "why": [stopped], "passed": False}
        got = np.fromfile(os.path.join(out, "whole.logits.f32"), np.float32)
        found = compare.points(self.bags, compare.Graph(os.path.join(out, "whole.bin")), self.limit)
        error = compare.nmse(got, self.want) if got.size == self.want.size else float("inf")
        depth, count = 0, self.info["n_layer"]
        while depth < count and found.get("l_out-%d" % depth):   # how many layers in a row give the maker's output
            depth += 1
        passed = error <= self.limit and depth == count
        layer = None if depth == count else depth
        strange = [] if passed else compare.strange(found, layer)
        inside = sum(found[name] for name in found if name.endswith("-%s" % layer))
        return {"passed": passed, "error": min(error, sys.float_info.max), "layer": layer, "depth": depth, "strange": strange, "found": sum(found.values()), "inside": inside - len(strange),
                "at": compare.POINTS.index(strange[0]) if strange else len(compare.POINTS)}


def rank(got, others=0):
    """How far a table comes. `others`: how many of the other models it is right on, when it is right on this one."""
    return (-1,) if "stopped" in got else (int(got["passed"]) + others, got["depth"], got["at"], got["inside"], got["found"])


def put(table, option, value, tries):
    """The table with one move made: a value of an option, or several at once ("options"), with the lines of the tensors that go with them."""
    table = copy.deepcopy(table)
    plus = [{"add": 1}]
    if isinstance(value, dict) and value.get("plus"):
        for line in table["tensors"]:
            if re.search(r"norm\.weight$", line.get("to", "")):
                line["do"] = plus
    elif isinstance(value, dict) and value.get("instead"):
        table["tensors"] = [line for line in table["tensors"] if line["from"] not in [other["from"] for other in value["instead"]]] + value["instead"]
    elif isinstance(value, dict) and "options" in value:
        table["options"].update(value["options"])
        if "lines" in value:
            less_one = any(line.get("do") == plus for line in table["tensors"])
            norms = {line["from"] for way in tries["norm places"] for line in way["lines"]}
            table["tensors"] = [line for line in table["tensors"] if line["from"] not in norms] + [dict(line, do=plus) if less_one else line for line in value["lines"]]
    else:
        table["options"][option] = value
    return table


def numbers(config, words):
    """Expressions over the numeric keys whose names have one of the words: k, 1/k, sqrt(k), 1/sqrt(k)."""
    keys = [k for k, v in config.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and v and not k.endswith("token_id") and re.search(words, k)]
    return [E(form % k) for k in keys for form in ("%s", "1 / %s", "sqrt(%s)", "1 / sqrt(%s)")]


def values(engine, option, config, tries, key=None):
    """The values to try for one option (or move): what the configurations usually say, its words, plain constants, expressions over the keys. `key`: a key that must be read, before all of these."""
    if option == "norm places":
        return tries["norm places"]
    if option == "packed query":
        return tries.get(option, [])
    if option == "norm weights + 1":   # some makers store a norm's weight less one
        return [{"options": {}, "plus": True}]
    spec, count = engine.by_name[option], config.get("num_hidden_layers")
    words = list(spec["values"]) if isinstance(spec["values"], dict) and spec["kind"] == "str" else [True, False] if spec["kind"] == "bool" and option != "rope_factors" else []
    found = with_key(option, spec, words, config, key) if key else []
    usual = [E(expr) for expr, keys in fill.usual(engine.options, option) if all(k in config for k in keys)]
    if option in ("rope_base", "window", "residual_scale"):   # they go with others
        usual = []
    whole = lambda pattern: [k for k, v in config.items() if isinstance(v, int) and not isinstance(v, bool) and v > 1 and re.search(pattern, k)]
    if option == "embedding_scale":
        found += usual + [1.0] + numbers(config, r"embed.*(scale|mult|factor)|emb_|scale_emb|mup")
    elif option == "attention_scale":
        found += usual + [0.0] + numbers(config, r"attention_mult|query_pre_attn|attn.*scal|attention.*scal")
    elif option == "logit_scale":
        found += usual + [1.0] + numbers(config, r"logit|lm_head|output_mult|width_mult")
    elif option == "residual_scale":
        usual = [E(expr) for expr, keys in fill.usual(engine.options, option) if keys and all(k in config for k in keys)]
        found += [{"options": {"residual": "scaled", "residual_scale": x}} for x in usual + numbers(config, r"residual|scale_depth|skip")] + [{"options": {"residual": word}} for word in ("plain", "depth")]
    elif option in ("attention_soft_cap", "logit_soft_cap", "ffn_clamp", "expert_clamp"):
        found += usual + [0.0] + numbers(config, r"cap|clamp|clip")[::4]
    elif option == "norm_eps":
        found += usual + numbers(config, r"eps")[::4] + [1e-5, 1e-6, 1e-8, 1e-12, 0.0]
    elif option == "rope_size":
        found += [E("head_size"), E("head_size // 2")]
        for k, v in config.items():
            if k == "layer_types" and isinstance(v, list):
                found += [E("[head_size if kind == %r else 0 for kind in layer_types]" % word) for word in sorted(set(map(str, v)))]
            elif isinstance(v, list) and re.search(r"rope", k) and v and all(isinstance(x, (int, bool)) for x in v):
                found += ([E("[head_size if flag else 0 for flag in %s]" % k), E("[0 if flag else head_size for flag in %s]" % k)] if len(v) == count else []) + ([E("[0 if i in %s else head_size for i in range(num_hidden_layers)]" % k)] if not isinstance(v[0], bool) else [])
            elif isinstance(v, float) and re.search(r"rotary|rope", k) and 0 < v < 1:
                found += [E("int(head_size * %s)" % k)]
        found += [E("[head_size if (i + 1) %% %s != 0 else 0 for i in range(num_hidden_layers)]" % k) for k in whole(r"rope|interval|pattern")]
    elif option == "window":
        found += [{"options": {"window": 0}}]
        if config.get("sliding_window"):
            layers = [True, *([E("[kind == 'sliding_attention' for kind in layer_types]")] if "sliding_attention" in (config.get("layer_types") or []) else []), *([E("[i < max_window_layers for i in range(num_hidden_layers)]")] if "max_window_layers" in config else []),
                      *(E("[(i + 1) %% %s != 0 for i in range(num_hidden_layers)]" % k) for k in whole(r"pattern|interval"))]
            found += [{"options": {"window": E("sliding_window"), "window_layers": x}} for x in layers]
    elif option == "rope_base":
        both = lambda x: {"options": {"rope_base": x, "rope_base_window": x}}
        found += [both(10000.0)] + [both(x) for x in numbers(config, r"rope|theta")[::4]]
    elif option == "rope_scaling":
        rope = config.get("rope_parameters") or {}
        place, part = ("rope_parameters['full_attention']", rope["full_attention"]) if isinstance(rope.get("full_attention"), dict) else ("rope_parameters", rope)
        found += ["none"] + ([{"options": {"rope_scaling": "none", "rope_factors": {"yarn": place}, "rope_attention_factor": E("0.1 * log(%s['factor']) + 1.0" % place)}}] if part.get("rope_type") == "yarn" else [])
    elif option == "rope_attention_factor":
        found += usual + [1.0]
    elif option == "attention_scale_position":   # it goes with its length and its strength, which stand in the configuration or only in the maker's program
        said = {name: [E(expr) for expr, keys in fill.usual(engine.options, name) if all(k in config for k in keys)][:1] for name in ("attention_scale_length", "attention_scale_strength")}
        found += [{"options": {option: word, "attention_scale_offset": offset, **{name: x[0] for name, x in said.items() if x}}} for word in words if word != "none" for offset in (0.0, 1.0)]
        found += [{"options": {option: word, "attention_scale_layers": layers, "attention_scale_length": length, "attention_scale_strength": strength, "attention_scale_offset": offset}} for numbers_ in tries.get("written", [])
                  for length in numbers_ if length > 2 for strength in numbers_ if strength < length for word in words if word != "none" for layers in ("no_rope", "all") for offset in (0.0, 1.0)]
    elif option == "router_scale":
        found += usual + [1.0] + numbers(config, r"rout.*scal|scal.*rout")[::4]
    elif option == "n_expert_used":
        found += usual + [E(k) for k in whole(r"exp.*(per|sel|used)|top_?k")]
    elif words:
        found += usual + words
    return found


def with_key(option, spec, words, config, key):
    """The values of an option that read a key which changes the maker's numbers."""
    value = config.get(key)
    name = "%s[0]" % key if isinstance(value, list) and value and spec["layers"].startswith("one") else key
    one = value[0] if isinstance(value, list) and value else value
    if isinstance(one, bool):
        found = [E(name), E("not %s" % name)] if spec["kind"] == "bool" and not isinstance(value, list) else [E("[head_size if flag else 0 for flag in %s]" % key), E("[0 if flag else head_size for flag in %s]" % key)] if option == "rope_size" and isinstance(value, list) else []
    elif isinstance(one, str):
        found = [E(name)] if one in words else []
    elif isinstance(one, (int, float)) and spec["kind"] in ("u32", "f32"):
        found = [E("int(head_size * %s)" % name)] if option == "rope_size" else [E(form % name) for form in ("%s", "1 / %s", "sqrt(%s)", "1 / sqrt(%s)")]
    else:
        found = []
    together = {"rope_base": ("rope_base", "rope_base_window"), "residual_scale": ("residual_scale",)}.get(option)
    return [{"options": {**dict.fromkeys(together, x), **({"residual": "scaled"} if option == "residual_scale" else {})}} for x in found] if together else found


class Search:
    """The climb of a table on the small models. `tried`: {option: [values]} since the last step, for who goes on where it stops."""

    def __init__(self, engine, cases, tries, most, until, part=None):
        self.engine, self.cases, self.tries, self.most, self.until, self.part = engine, cases, tries, most, until, part
        self.steps, self.tried = [], {}

    @property
    def count(self):
        return sum(case.count for case in self.cases)

    def is_over(self):
        return self.count >= self.most or time.monotonic() > self.until

    def is_the_parts(self, now, case):
        """Whether the numbers part in the block that somebody writes (`part`: {"block", "points"}), before a layer that is right with it."""
        if not self.part or not now["strange"] or now["strange"][0] not in self.part["points"]:
            return False
        experts = case.settled(now["table"])[1].options["expert_layers"]
        experts = experts if isinstance(experts, list) else [experts] * now["depth"]
        has = {"head": [], "ffn": [not one for one in experts], "experts": experts, "shared_experts": experts}.get(self.part["block"], [True] * now["depth"])
        return not any(has[:now["depth"]])

    def rank(self, got, case):
        """A table that is right on this model is asked of the others too."""
        return rank(got, sum(other.measure(got["table"])["passed"] for other in self.cases if other is not case) if got["passed"] else 0)

    def write_down(self, option, value):
        """A value that was tried alone. One that is several options stands under the first of them when it is only that one, else under the name of the move."""
        if isinstance(value, dict) and "options" in value:
            name, value = (option, value["options"]) if len(value["options"]) != 1 else next(iter(value["options"].items()))
        else:
            name = option
        if value not in self.tried.setdefault(name, []):
            self.tried[name].append(value)

    def everywhere(self, table, key=None):
        """(the best table, the model that it was measured on last, its result): right on every model, or as far as the search came."""
        for _ in range(2 * len(self.cases)):
            for case in self.cases:
                now = case.measure(table)
                if not now["passed"]:
                    break
            else:
                return now["table"], case, now
            table, now = self.climb(case, table, key)
            if not now["passed"]:
                return table, case, now
        return table, case, now

    def climb(self, case, table, key=None):
        """(table, result) on one model, from a table that is wrong there."""
        config, tries, now = case.config, self.tries, case.measure(table)
        point = compare.POINTS.index
        of = lambda option: values(self.engine, option, config, tries, key)
        if "stopped" in now:   # before there are numbers: the places of the norms, which the shapes do not say
            for value in tries["norm places"][1:]:
                got = case.measure(put(table, "norm places", value, tries))
                self.write_down("norm places", value)
                if rank(got) > rank(now):
                    table, now = got["table"], got
                    self.steps.append(["norm places", value["options"]])
                    self.tried = {}
                    break
        before, pairs_first = [], False   # the states before each step of one option: a step that led nowhere is taken back, and two options at once are tried there
        while "stopped" not in now and not now["passed"] and not self.is_over() and not self.is_the_parts(now, case):
            best, asked, here = None, [], rank(now)

            def consider(moves, best):
                changed = table
                for option, value in moves:
                    changed = put(changed, option, value, tries)
                got = case.measure(changed)
                if rank(got) > here:
                    how_far = self.rank(got, case)
                    if best is None or how_far > best[0]:
                        return how_far, got, moves
                return best

            def is_forward(best):
                return best and (best[1]["passed"] or best[1]["depth"] > now["depth"] or best[1]["at"] > now["at"])
            for name in sorted(now["strange"], key=point):
                for option in MOVES["acts"].get(name, []):
                    if option in asked:
                        continue
                    asked.append(option)
                    for value in of(option) if not pairs_first else ():
                        if self.is_over():
                            break
                        best = consider([(option, value)], best)
                        self.write_down(option, value)
                if is_forward(best):
                    break
            if not is_forward(best):
                for i, b in enumerate(asked):
                    for a in asked[:i]:
                        for x in of(a):
                            for y in of(b):
                                if not self.is_over():
                                    best = consider([(a, x), (b, y)], best)
                        if is_forward(best):
                            break
                    if is_forward(best):
                        break
            if not is_forward(best):
                if not before or self.is_over():
                    if best:   # a little further is where the next one begins
                        table, now = best[1]["table"], best[1]
                        self._step(best[2])
                    break
                table, now, self.steps = before.pop()
                self.tried, pairs_first = {}, True
                continue
            if not pairs_first and len(best[2]) == 1:
                before.append((table, now, list(self.steps)))
            pairs_first = False
            table, now = best[1]["table"], best[1]
            self._step(best[2])
        return now["table"], now

    def _step(self, moves):
        self.steps += [[option, value["options"] or value.get("instead", {}) if isinstance(value, dict) and "options" in value else value] for option, value in moves]
        self.tried = {}


def excused(cases, table):
    """The table with the keys that nobody reads in any of the models: one can have a key under a name of its maker's that another has not."""
    said = [case.settled(table)[0]["not_read"] for case in cases]
    return dict(table, not_read={key: why for each in reversed(said) for key, why in each.items()})


def place(case, got):
    """Where the numbers part: {"model", "layer", "point", "error", "why"}; without numbers only why."""
    if "stopped" in got:
        return {"model": case.name, "layer": None, "point": None, "error": None, "why": "%s: %s" % (got["stopped"], "; ".join(got["why"])[:1500])}
    return {"model": case.name, "layer": got["layer"], "point": got["strange"][0] if got["strange"] else None, "error": got["error"], "why": None}


def made(engine, maker, work):
    """The two small models, and what `fill` says of the first."""
    with open(os.path.join(maker, "MAKER.json"), encoding="utf-8") as f:
        order = json.load(f)["order"]
    cases = []
    for name in MODELS:
        cases.append(Case(engine, os.path.join(maker, name), os.path.join(maker, "ids.txt"), os.path.join(work, name)))
        cases[-1].name = name
    return cases, fill.fill(cases[0].config, cases[0].shapes, engine.options, order)


def write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("maker", "out", "checkout", "tool", "libraries", "options"):
        p.add_argument(name)
    p.add_argument("--start"); p.add_argument("--most", type=int, default=700); p.add_argument("--seconds", type=float, default=600.0); p.add_argument("--written", type=json.loads, default=[]); p.add_argument("--part", type=json.loads)
    a, started = p.parse_args(), time.monotonic()
    try:
        with open(a.options, encoding="utf-8") as f:
            engine = Engine(a.checkout, a.tool, a.libraries, json.load(f))
        cases, (table, notes, tries) = made(engine, a.maker, os.path.join(a.out, "work"))
        tries["written"] = a.written   # numbers of the maker's program, a list for each function that works with positions
        if a.start:
            with open(a.start, encoding="utf-8") as f:
                table = json.load(f)
        search = Search(engine, cases, tries, a.most, started + a.seconds, a.part)
        first = place(cases[0], cases[0].measure(table))
        table, case, now = search.everywhere(table)
    except (Exception, SystemExit) as error:
        import traceback
        traceback.print_exc()
        print("stopped: %s" % (error if isinstance(error, fill.Unknown) else "%s: %s" % (type(error).__name__, str(error)[:1000])))
        return 3
    write(os.path.join(a.out, "table.json"), excused(cases, table))
    write(os.path.join(a.out, "TABLE.json"), {"passed": now["passed"], "tries": search.count, "seconds": round(time.monotonic() - started, 1), "steps": search.steps, "first": first, "end": place(case, now), "tried": search.tried, "notes": notes, "defaults": cases[0].defaults})
    shutil.rmtree(os.path.join(a.out, "work"), ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

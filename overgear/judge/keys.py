"""The keys of a configuration that a right table does not read, each answered or a doubt. The numbers were right without them on two small models, and a key can still matter: the maker's program reads it and it has its plain value
here, or the official class forgot it. `overgear.archtable` runs it in the judge's box:

    python keys.py MAKER OUT CHECKOUT TOOL LIBRARIES OPTIONS.json --start TABLE.json

It leaves OUT/KEYS.json, `[{"key", "value", "by", "why"}]`, and OUT/table.json, the table with the reasons and with every key that it had to read.

- A key that the maker's program reads is changed alone in the small configuration, far too, and the program runs again: `same numbers`, or the search looks for the option that reads it, or the program asks for other tensors, and then the tensors say what the key says (`agrees`).
- A key that it never reads: a value that says nothing (`neutral`), a key of harmless.json (`list`), one that says what an option of the table says (`agrees`: that option is then taken away, and the numbers must part). The table can
  read such a key, and is right only when the numbers say the same.
- Everything else is a `doubt`: the brain is asked."""
import argparse
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "harmless.json"), encoding="utf-8") as _file:
    HARMLESS = {entry["pattern"]: entry["why"] for entry in json.load(_file)}
with open(os.path.join(HERE, "moves.json"), encoding="utf-8") as _file:
    PLAIN = json.load(_file)["neutral"]
# One thing under two names, and the words of a name that say nothing of what it is for.
SAME_WORD = {"rotary": "rope", "sliding": "window", "swa": "window", "act": "activation", "softcapping": "cap", "experts": "expert", "moe": "expert", "routed": "router", "route": "router", "logits": "logit", "embeddings": "embedding", "layernorm": "norm"}
EMPTY_WORDS = {"n", "num", "no", "use", "is", "size", "layer", "layers", "type", "indices", "the", "of", "per", "tok", "scale", "factor", "scaling", "place", "kind", "function", "parameters", "full", "attention"}
SAME = 1e-24   # two runs of one program in 64 bits


def words(name):
    return {SAME_WORD.get(word, word) for word in re.split(r"[^a-z0-9]+", name.lower())} - EMPTY_WORDS


def leaves(values, before=""):
    for key, value in values.items():
        if isinstance(value, dict) and value:
            yield from leaves(value, "%s%s." % (before, key))
        else:
            yield "%s%s" % (before, key), value   # the names of labels are numbers


def says_nothing(value):
    return value is not True and value in (None, False, 0, 1, "", "none", "default", [], {})


def readings(value, plain=None):
    """What a key can say of an option with this value: the value itself, whether there is one at all (`plain`: what the option is when there is none), and for one value for each layer the layers that have it and those that have not."""
    found = [value]
    if isinstance(value, list) and value:
        found += [[i for i, x in enumerate(value) if x], [i for i, x in enumerate(value) if not x], any(value)] + ([value[0]] if all(x == value[0] for x in value) else [])
    elif not isinstance(value, bool) and plain is not None:
        found.append(value != plain)
    return found


def agreeing(key, value, resolved):
    """The options of the table that say what this key says: they share a word of their names, and one reading of the option is the key's value."""
    layers = resolved.get("n_layer")
    if isinstance(value, list) and value and all(type(x) is int for x in value) and layers:   # the numbers of layers, of a model that has more of them than the small one
        value = [x for x in value if x < layers]
    return [name for name, got in resolved.items() if got is not None and words(name) & words(key) and any(type(x) is type(value) and x == value for x in readings(got, PLAIN.get(name)))]


def by_rule(key, value, resolved):
    """(by, why, the options that say the same) for a key that the maker's program never reads. `resolved`: {option: its value}, one for each layer where it has layers."""
    last = key.rsplit(".", 1)[-1]
    if says_nothing(value):
        return "neutral", "its value says nothing, and the maker's program never reads it", []
    if key in HARMLESS or last in HARMLESS:
        return "list", HARMLESS.get(key) or HARMLESS[last], []
    options = agreeing(key, value, resolved)
    if options:
        return "agrees", "the table says the same with %s" % ", ".join(options), options
    return "doubt", "the maker's program never reads it, and no option of the table says the same", []


def others(value, options):
    """Other values of a key: near, far, and a small one for a large number, because a limit shows only when it is passed."""
    if isinstance(value, bool):
        return [not value]
    if isinstance(value, int):
        return list(dict.fromkeys(x for x in (value + 1, 2 * value, value // 100, value * 100, *([16] if value > 64 else [])) if x != value))
    if isinstance(value, float):
        return [value * 1.25, value / 100, value * 100]
    if isinstance(value, str):
        return next(([word for word in option["values"] if word != value] for option in options["options"] if isinstance(option["values"], dict) and option["kind"] == "str" and value in option["values"]), [])
    if isinstance(value, list) and value:
        if all(isinstance(x, bool) for x in value):
            return [[not x for x in value]]
        if all(isinstance(x, (int, float)) for x in value):
            return [[x * 2 for x in value], [x * 100 for x in value]]
    return []


def put(config, key, value):
    """The configuration's file with one key changed, where the file has it: the part of the text and the numbers of the rotation can stand in two places."""
    config = json.loads(json.dumps(config))
    places = [config, *(config[k] for k in ("text_config", "llm_config", "language_config") if isinstance(config.get(k), dict))]
    path = key.split(".")
    ways = [path, *([["rope_scaling", *path[1:]], path[1:]] if path[0] == "rope_parameters" else [])]
    for way in ways:
        for place in places:
            inside = place
            for part in way[:-1]:
                inside = inside.get(part) if isinstance(inside, dict) else None
            if isinstance(inside, dict) and way[-1] in inside:
                inside[way[-1]] = value
                return config
    inside = places[-1]   # a value that the class has by itself
    for part in path[:-1]:
        inside = inside.setdefault(part, {})
    inside[path[-1]] = value
    return config


class Maker:
    """The maker's program on the first small model with one key changed."""

    def __init__(self, folder, ids, out, own_code):
        self.folder, self.out, self.own_code, self.count = folder, out, own_code, 0
        with open(ids, encoding="utf-8") as f:
            self.ids = [int(x) for x in f.read().split()]
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            self.config = json.load(f)
        with open(os.path.join(folder, "ref", "ref.json"), encoding="utf-8") as f:
            self.said = json.load(f)
        self.plain = None

    def reads(self, key):
        """Whether the program asked for the key, under this name or the one that its class gives it, in the rotation's numbers or beside them."""
        read, names = set(self.said["config_read"]), self.said["config_names"]
        return names.get(key, key) in read or key.split(".")[-1] in {k.split(".")[-1] for k in read}

    def changed(self, key, value):
        """(the folder of the model with the key changed, its logits, None) or (None, None, "refused" or "tensors": the program has other ones with that value)."""
        import reference
        import torch

        def tensors(folder):
            model, _, _ = reference.load(folder, torch.float64, "eager", self.own_code)
            return model, {name: list(x.shape) for name, x in model.state_dict().items()}
        if self.plain is None:   # the program can hold the tensors in another way than the file: it is compared with itself
            self.plain = tensors(self.folder)[1]
        self.count += 1
        folder = os.path.join(self.out, "key-%d" % self.count)
        shutil.copytree(self.folder, folder, ignore=lambda place, names: [n for n in names if n in ("ref", "model.safetensors", "config.json")])
        os.symlink(os.path.join(self.folder, "model.safetensors"), os.path.join(folder, "model.safetensors"))
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
            json.dump(put(self.config, key, value), f)
        try:
            model, has = tensors(folder)
            if has != self.plain:
                return None, None, "tensors"
            with torch.no_grad():
                return folder, model(torch.tensor([self.ids]), use_cache=False).logits[0].to(torch.float64).numpy().reshape(-1), None
        except Exception as error:
            return None, None, "tensors" if "size mismatch" in str(error) or "ignore_mismatched_sizes" in str(error) else "refused"


def answers(engine, maker, out, table):
    """([{"key", "value", "by", "why"}], the table) for a table that is right on both small models."""
    import compare
    import fill
    import judge
    import reference
    import search
    cases, (_, _, tries) = search.made(engine, maker, os.path.join(out, "work"))
    with open(os.path.join(maker, "MAKER.json"), encoding="utf-8") as f:
        own_code = json.load(f)["own_code"]
    case = cases[0]
    table, read, left = case.settled(table)
    if left or not all(each.measure(table)["passed"] for each in cases):
        raise ValueError("the table is not right on the two small models (%s): the keys are asked of one that is" % ("; ".join(left) or "the numbers part"))
    asked = Maker(case.folder, case.ids, os.path.join(out, "work"), own_code)
    values = dict(leaves(case.config))
    unread = [key for key, why in table["not_read"].items() if why.startswith("unread")]
    never = [key for key in values if key in read.read and key not in unread and not asked.reads(key) and any(key.split(".")[-1] == k.split(".")[-1] for k in judge.unread_by_reference(case.folder))]   # the table reads what the program does not
    found = []

    def parts_without(option):
        """Whether the numbers part, or the converter stops, with every other value of an option."""
        raw, spec = read.options[option], engine.by_name[option]
        now = raw[0] if isinstance(raw, list) and raw else raw
        if option == "rope_size":
            instead = [search.E("head_size"), 0]
        elif spec["kind"] == "str" and isinstance(spec["values"], dict):
            instead = [word for word in spec["values"] if word != now]
        elif isinstance(now, bool):
            instead = [not now]
        else:
            instead = [x for x in [search.MOVES["neutral"].get(option)] if x is not None and x != now]
        got = [case.measure(search.put(table, option, value, tries)) for value in instead]
        same = lambda each: "stopped" not in each and each["table"]["options"].get(option) is not None and case.settled(each["table"])[1].options[option] == raw
        got = [each for each in got if not same(each)]
        return bool(got) and not any(each["passed"] for each in got)

    def answer(key, by, why):
        found.append({"key": key, "value": values[key], "by": by, "why": why})
        if key in table["not_read"] and by != "doubt":
            table["not_read"][key] = why

    for key in [*unread, *never]:
        if key in unread and key not in case.settled(table)[0]["not_read"]:   # a key before it brought an option that reads it too
            continue
        value = values[key]
        if not asked.reads(key):
            by, why, options = by_rule(key, value, read.options)
            if key in never:
                options = [name for name, given in table["options"].items() if isinstance(given, dict) and re.search(r"\b%s\b" % re.escape(key.split(".")[-1]), json.dumps(given))]
                by, why = ("agrees", "the table reads it in %s, and the numbers are the maker's" % ", ".join(options)) if options else (by, why)
            if by == "agrees" and not any(parts_without(name) for name in options if read.options.get(name) is not None):
                by, why = "doubt", "%s, but the numbers are the same without it" % why
            answer(key, by, why)
            continue
        if value is None or value in ("", [], {}):
            answer(key, "neutral", "the configuration leaves it empty")
            continue
        ends, differs = [], None
        for other in others(value, engine.options):
            folder, logits, stopped = asked.changed(key, other)
            ends.append(stopped or "same")
            if folder and (logits.size != case.want.size or compare.nmse(logits, case.want) > SAME):
                differs, ends[-1] = (other, folder), "other"
                break
        # a word or a flag has no numbers between which a wrong table could hide: when other values change something, the option that says the same is enough, if the numbers part without it
        same = [name for name in agreeing(key, fill.activations(engine.options).get(value, value), read.options) if read.options.get(name) is not None] if value is True or isinstance(value, str) and (differs or "same" not in ends) else []
        if same and any(parts_without(name) for name in same):
            answer(key, "agrees", "the table says the same with %s" % ", ".join(same))
        elif differs:
            other, folder = differs
            reference.reference(folder, asked.ids, os.path.join(folder, "ref"), check=False, own_code=own_code)
            more = search.Case(engine, folder, case.ids, os.path.join(out, "work", "engine-" + os.path.basename(folder)), rounding=asked.said["rounding"]["nmse"])
            more.name = key
            climb = search.Search(engine, [*cases, more], tries, 200 + sum(each.count for each in cases), search.time.monotonic() + 60)
            better, _, now = climb.everywhere(table, key.split(".")[0] if "." not in key else key)
            if now["passed"]:
                kept = {k: why for k, why in table["not_read"].items() if not why.startswith("unread")}
                table, read, _ = case.settled(better)
                table["not_read"].update({k: why for k, why in kept.items() if k in table["not_read"]})
                if key in table["not_read"]:
                    answer(key, "doubt", "with %s the maker's program gives other numbers; the table is right there too and does not read it" % json.dumps(other))
            else:
                answer(key, "doubt", "with %s the maker's program gives other numbers, and no option of the table reads it" % json.dumps(other))
        elif "same" in ends:
            answer(key, "same numbers", "the maker's program gives the same numbers with other values")
        elif "tensors" in ends:
            answer(key, "agrees", "with another value the maker's program has other tensors: the tensors say it")
        elif not ends and says_nothing(value):
            answer(key, "neutral", "it is the plain value, and the maker's program knows no other here")
        else:
            answer(key, "doubt", "the maker's program refuses every other value that was tried" if ends else "the maker's program reads it, and no other value of it is known")
    return found, table


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("maker", "out", "checkout", "tool", "libraries", "options"):
        p.add_argument(name)
    p.add_argument("--start", required=True)
    a = p.parse_args()
    sys.path.insert(0, HERE)
    try:
        import search
        with open(a.options, encoding="utf-8") as f, open(a.start, encoding="utf-8") as g:
            engine, table = search.Engine(a.checkout, a.tool, a.libraries, json.load(f)), json.load(g)
        found, table = answers(engine, a.maker, a.out, table)
    except (Exception, SystemExit) as error:
        import traceback
        traceback.print_exc()
        print("stopped: %s: %s" % (type(error).__name__, str(error)[:1000]))
        return 3
    search.write(os.path.join(a.out, "table.json"), table)
    search.write(os.path.join(a.out, "KEYS.json"), found)
    shutil.rmtree(os.path.join(a.out, "work"), ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The judge's comparison: the maker's records against the engine's. A verdict from numbers, and when it is no, the place where the numbers part.

    python compare.py REF_DIR ENGINE_DIR NAMES.json [--json OUT] [--times 100] [--table]

Verdict: every pass must give the maker's logits (error of all the tokens, and of the worst single token) and every layer's output (`l_out-N` in every graph of llama.cpp).
Error = sum((engine - maker)^2) / sum(maker^2), in double precision. Limit = --times (100) the error that the maker's own code makes when it computes in 32 bits as the engine does (ref.json, "rounding"; reference.py --check). On the hundreds of tokens of a real text the largest error
that an engine may make in the angles of the positions is added to it (ref.json, "angles").

Place, with no table made by hand:
- a number of the maker is "found" when some tensor of the graph holds the same values, whatever its name and the order of its axes (zeros are left out: the engine's cache is longer than the text);
- from the output of the first wrong layer, go back through the maker's operations that are not found and that no found number comes from. The first of them that reads a found number (or else the first of them) is where
  the numbers part; what it reads are the right inputs, and the operations of the graph that read the same inputs are what the engine does there now;
- two hints: the graph holds the same numbers times a constant (a scale is missing), or the same numbers in another order (heads, experts or rows exchanged; a converter may do that on purpose);
- when the whole pass is right and a pass in pieces is wrong, the mistake is in what is kept between two calls: the engine is compared with itself, and the first tensor that differs is named.
"""
import argparse
import itertools
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import records

SMALL = 1e-300
TIMES, LEAST = 100.0, 1e-14  # the limit is TIMES the maker's own rounding, and never below TIMES this. Right engines: up to 6 times it (one token: 19). The smallest deliberate mistake: 6300 times
MOST = 1e-10                 # a maker's rounding above this: the random model is unstable (small differences grow), its limit would let mistakes through, and it judges nobody
CACHE = 1e-9                 # the maker's cache against its own whole pass: above this it is said. The whole pass is the truth, for the engine's passes in pieces too
# joins that tell nothing: a tensor of one value, or of too few of them
FEWEST = 12
# The points of the general graph that are compared by name (section 4 of its interface), in the order of the graph. The inside of the experts is left out: the maker computes expert by expert and has those numbers in no tensor
POINTS = ("inp_embd", "inp_normed", "attn_norm", "Qcur", "Kcur", "Vcur", "Qcur_normed", "Kcur_normed", "Qcur_rope", "Kcur_rope", "Qcur_scaled", "attn_gated", "attn_out", "attn_post_norm", "ffn_inp", "ffn_norm", "ffn_latent_down", "ffn_moe_topk", "ffn_moe_weights", "ffn_moe_weights_norm",
          "ffn_moe_weights_scaled", "ffn_moe_out", "ffn_shexp", "ffn_out", "ffn_post_norm", "l_out", "result_norm", "result_output")
BEFORE, AFTER = ("inp_embd", "inp_normed"), ("result_norm", "result_output")   # those that stand before the first layer and after the last one


def nmse(test, ref):
    test, ref = np.asarray(test, np.float64).reshape(-1), np.asarray(ref, np.float64).reshape(-1)
    error = float(((test - ref) ** 2).sum() / max((ref ** 2).sum(), SMALL))
    return error if error == error else float("inf")


def worst_row(test, ref):
    """(the largest error of one token, its place): one wrong token among many right ones is not hidden in the mean."""
    test, ref = np.asarray(test, np.float64), np.asarray(ref, np.float64)
    rows = ((test - ref) ** 2).sum(1) / np.maximum((ref ** 2).sum(1), SMALL)
    rows = np.where(rows == rows, rows, np.inf)
    at = int(rows.argmax())
    return float(rows[at]), at


class Bag:
    """The values of a tensor without their places: sorted, zeros left out."""

    def __init__(self, values):
        v = np.asarray(values, np.float64).reshape(-1)
        v = v[(v != 0) & (np.abs(v) < 1e30)]   # a mask is written as an enormous number
        self.values = np.sort(v)
        self.tells = v.size >= FEWEST and self.values[0] != self.values[-1]
        self.scale = max(float((v ** 2).sum()), SMALL)

    def error(self, other):
        return float(((self.values - other.values) ** 2).sum() / self.scale)


class Graph:
    """The records of the engine for one pass, in the order in which they were computed."""

    def __init__(self, path):
        self.nodes = [dict(meta, values=values) for meta, values in records.read(path)]
        self.calls = 1 + max((n["call"] for n in self.nodes), default=0)
        self.by_count = None

    def rows(self, name):
        """The tensor `name` of every call, as tokens x values."""
        found = {}
        for n in self.nodes:
            if n["name"] == name:
                found[n["call"]] = n["values"].reshape(-1, n["ne"][0])   # the last one of that name in a call
        return np.concatenate([found[c] for c in sorted(found)]) if found else None

    def find(self, bag, limit):
        """(error, node) of the tensor that holds the same values, or None."""
        if not bag.tells:
            return None
        if self.by_count is None:
            self.by_count = {}
            for n in self.nodes:
                n["bag"] = Bag(n["values"])
                if n["bag"].tells:
                    self.by_count.setdefault(n["bag"].values.size, []).append(n)
        best = min(((bag.error(n["bag"]), n["seq"], n) for n in self.by_count.get(bag.values.size, [])), default=None, key=lambda x: x[:2])
        return (best[0], best[2]) if best and best[0] <= limit else None

    def find_scaled(self, bag, limit):
        """(factor, node) of the tensor that holds the same values times one constant, or None."""
        if not bag.tells or bag.values.size < 4 * FEWEST:
            return None
        for n in self.by_count.get(bag.values.size, []):
            other = n["bag"].values
            factor = float((other * bag.values).sum() / bag.scale)
            if abs(factor) > 1e-6 and abs(factor - 1) > 1e-6 and ((other - factor * bag.values) ** 2).sum() <= limit * factor ** 2 * bag.scale:
                return factor, n


def in_order(r, node, limit):
    """Whether the engine's tensor holds the maker's values in the same places, up to the order of the axes."""
    a = r["values"].reshape([n for n in r["shape"] if n > 1] or [1])
    b = node["values"].reshape([n for n in reversed(node["ne"]) if n > 1] or [1])
    if a.size != b.size:
        return None   # zeros of the longer cache: not known
    if nmse(b, a) <= limit:
        return True
    ways = [p for p in itertools.permutations(range(a.ndim))] if a.ndim <= 4 else []
    if any(nmse(b, a.transpose(p)) <= limit for p in ways):
        return True
    # heads joined on one side and split on the other: [tokens, heads * size] against [heads, tokens, size]
    if a.ndim == 3 and b.ndim == 2:
        return any(nmse(b, a.transpose(p)) <= limit for p in ways)
    if a.ndim == 2 and b.ndim == 3:
        return any(nmse(b.transpose(p), a) <= limit for p in itertools.permutations(range(3)))
    return False


def logits_of(engine_dir, name, width):
    return np.fromfile(os.path.join(engine_dir, name + ".logits.f32"), np.float32).reshape(-1, width)


def judge(ref_dir, engine_dir, names_file=None, times=TIMES):
    info = json.load(open(os.path.join(ref_dir, "ref.json")))
    limit, token_limit = (times * max(LEAST, info["rounding"][k]) + info.get("angles", {}).get(k, 0.0) for k in ("nmse", "worst_token"))
    if info["rounding"]["nmse"] > MOST:
        return {"passed": None, "limit": limit, "token_limit": token_limit, "passes": {}, "message": "This model judges nobody: the maker's own code in 32 bits differs from its 64 bits by %.1e (at most %.0e). Make it with a smaller gain." % (info["rounding"]["nmse"], MOST)}
    weights = json.load(open(names_file)) if names_file else {}
    tokens = info["tokens"]
    want = np.fromfile(os.path.join(ref_dir, "ref.logits.f64"), np.float64).reshape(tokens, -1)
    ref = [dict(meta, values=values) for meta, values in records.read(os.path.join(ref_dir, "ref.bin"))]
    outs = {}
    for r in ref:
        if r["kind"] == "module" and r["way"] in ("out", "out[0]"):
            outs.setdefault(r["module"], r)
    names = sorted((f[:-11] for f in os.listdir(engine_dir) if f.endswith(".logits.f32")), key=lambda n: (n != "whole", n))
    result = {"passed": True, "limit": limit, "token_limit": token_limit, "passes": {}, "layer": None, "point": None}
    if info.get("cache", {}).get("nmse", 0) > CACHE:
        result["note"] = "The maker's own cache differs from the maker's whole pass by %.1e: the whole pass is the truth." % info["cache"]["nmse"]
    graphs = {n: Graph(os.path.join(engine_dir, n + ".bin")) for n in names if os.path.exists(os.path.join(engine_dir, n + ".bin"))}
    for name in names:
        got = logits_of(engine_dir, name, want.shape[1])
        entry = result["passes"][name] = {"tokens": int(got.shape[0])}
        if got.shape != want.shape:
            entry["passed"] = result["passed"] = False
            continue
        worst, at = worst_row(got, want)
        entry.update(nmse=nmse(got, want), worst_token=worst, at=at, largest=float(np.abs(got - want).max()), same_choice=float((got.argmax(1) == want.argmax(1)).mean()), layers=[])
        entry["passed"] = entry["nmse"] <= limit and worst <= token_limit
        for i in range(info["n_layer"]) if name in graphs else ():
            rows, r = graphs[name].rows("l_out-%d" % i), outs.get("%s.%d" % (info["layers"], i))
            if rows is None or r is None or rows.size != r["values"].size:
                entry["layers"].append({"layer": i, "missing": "engine" if rows is None else "maker" if r is None else "sizes differ"})
                continue
            values = r["values"].reshape(rows.shape)
            worst, at = worst_row(rows, values)
            entry["layers"].append({"layer": i, "nmse": nmse(rows, values), "worst_token": worst, "at": at})
        wrong = [x["layer"] for x in entry["layers"] if x.get("nmse", 0) > limit or x.get("worst_token", 0) > token_limit]
        entry["first_wrong_layer"] = wrong[0] if wrong else None
        entry["passed"] = entry["passed"] and not wrong
        result["passed"] = result["passed"] and entry["passed"]
    if not result["passed"]:
        whole = result["passes"].get("whole", {})
        if not whole.get("passed") and "whole" in graphs:
            finer, result["layer"] = limit, whole.get("first_wrong_layer")
            result["strange"] = strange(points(maker_bags(ref, want), graphs["whole"], limit), result["layer"])
            result["point"] = result["strange"][0]
            while True:   # an error that grows along the layer is still under the limit where it begins: look closer until something is not found
                result["place"] = place(ref, info, graphs["whole"], whole.get("first_wrong_layer"), finer, weights)
                if "why" not in result["place"] or finer < LEAST:
                    break
                finer /= 10
        else:
            name = next((n for n in names if not result["passes"][n]["passed"] and n in graphs), None)
            if name:
                layer = result["passes"][name].get("first_wrong_layer")
                result["place"], first = kept_between_calls(graphs["whole"], graphs[name], name, limit, layer), kept_between_calls(graphs["whole"], graphs[name], name, limit, layer, POINTS)
                result["layer"], result["point"] = first["layer"], base(first["tensor"]) if "tensor" in first else None
        result["message"] = message(result, info)
    return result


def base(name):
    """The name of a tensor without the number of its layer."""
    return re.sub(r"-\d+$", "", name)


def maker_bags(ref, logits):
    """{how many values: the maker's records that have so many}, his logits among them: what `points` looks in."""
    found = {}
    for values in [r["values"] for r in ref] + [logits]:
        bag = Bag(values)
        if bag.tells:
            found.setdefault(bag.values.size, []).append(bag)
    return found


def points(maker, graph, limit):
    """{name in the graph: whether some record of the maker (`maker_bags`) holds its numbers} for the compared points of a whole pass, in the order of the graph. Of two tensors with one name the last counts: a query has one before its
    bias and one after it, and the maker has only the second."""
    last = {}
    for n in graph.nodes:
        if n["call"] == 0 and base(n["name"]) in POINTS:
            last.pop(n["name"], None)
            last[n["name"]] = Bag(n["values"])
    return {name: any(m.error(bag) <= limit for m in maker.get(bag.values.size, [])) for name, bag in last.items() if bag.tells}


def strange(found, layer):
    """The names of the points of the first wrong layer (None: every layer is right, the mistake is after the last one) that are not `found` (`points`), in the order of the graph. The first of them is the `point` of a verdict: in a
    graph whose points have fixed names (the general model file) it says which option to try. When all are found, the end of the layer: its numbers are there in another order or before a last step, and it is known to be wrong."""
    outside = BEFORE if layer == 0 else AFTER if layer is None else ()
    return [base(name) for name in found if not found[name] and (name in outside or name.endswith("-%s" % layer))] or ["result_output" if layer is None else "l_out"]


def place(ref, info, graph, layer, limit, weights):
    """Where the numbers part in one whole pass. `layer` None: every layer is right, the mistake is after the last one."""
    if not any(r["kind"] == "op" for r in ref):
        return {"layer": layer, "why": "The record of the maker holds only the layers: run it again with everything for this layer."}
    by_seq = {r["seq"]: r for r in ref}
    prefix = "%s.%d" % (info["layers"], layer) if layer is not None else None
    target = [r for r in ref if r["kind"] == "module" and r["module"] == prefix and r["way"].startswith("out")] if prefix else [r for r in ref if r["way"].startswith("out")][-1:]
    if not target:
        return {"layer": layer, "why": "The maker's record has no output for this layer."}
    bags, found, children = {}, {}, {}

    def bag(s):
        if s not in bags:
            bags[s] = Bag(by_seq[s]["values"])
        return bags[s]

    def is_found(s):
        if s not in found:
            found[s] = graph.find(bag(s), limit)
        return found[s]
    for r in ref:
        for s in r["from"]:
            children.setdefault(s, []).append(r["seq"])
    # back from the wrong output through what is not found
    region, todo, seen = [], list(target[-1]["from"]) or [target[-1]["seq"]], set()
    while todo:
        s = todo.pop()
        if s in seen:
            continue
        seen.add(s)
        if not is_found(s):
            region.append(s)
            todo.extend(by_seq[s]["from"])

    def leads_to_found(s):
        """A number that the graph does not hold but from which a found one comes (the sines of a rotation, one expert's part) is no mistake."""
        stack, been = list(children.get(s, [])), set()
        while stack:
            x = stack.pop()
            if x not in been:
                been.add(x)
                if is_found(x):
                    return True
                stack.extend(children.get(x, []))
        return False
    wrong = sorted(s for s in region if bag(s).tells and not leads_to_found(s))
    if not wrong:
        return {"layer": layer, "why": "Every number of the maker is in some tensor of the graph, but the output is another one: the last operations before it."}
    # the starts: nothing wrong comes before them. One that reads a right number is wrong by itself; one that reads none (a table made from the positions) may only look wrong because all that uses it is
    inside = set(wrong)
    starts = [s for s in wrong if not inside & set(by_seq[s]["from"])]
    start = next((s for s in starts if any(is_found(x) for x in by_seq[s]["from"])), starts[0])
    after, order = {start}, []
    for s in wrong:
        if s == start or after & set(by_seq[s]["from"]):
            after.add(s)
            order.append(s)
    lines, inputs = [], {}
    for s in order:
        r = by_seq[s]
        at = "%s:%d" % (r["file"], r["line"]) if r["kind"] == "op" else None
        if at and not any(x["at"] == at and x["module"] == r["module"] for x in lines):
            lines.append({"module": r["module"], "at": at, "code": r["code"]})
        for x in r["from"]:
            if is_found(x) and len(lines) <= 3:
                q, (error, node) = by_seq[x], is_found(x)
                inputs.setdefault(x, {"maker": q["module"], "at": "%s:%d" % (q["file"], q["line"]) if q["kind"] == "op" else "", "engine": node["name"], "op": node["op"], "seq": node["seq"], "nmse": error, "in_order": in_order(q, node, limit)})
    out = {"layer": layer, "module": by_seq[start]["module"], "lines": lines, "right_inputs": [inputs[x] for x in sorted(inputs)], "starts": [by_seq[s]["module"] for s in starts]}
    # hints: the same numbers times a constant, and the graph's tensor that reads the weights of this module
    for s in order[:12]:
        scaled = graph.find_scaled(bag(s), limit)
        if scaled:
            out["scaled"] = {"at": "%s:%d" % (by_seq[s]["file"], by_seq[s]["line"]), "code": by_seq[s]["code"], "engine": scaled[1]["name"], "factor": scaled[0]}
            break
    own = [g["gguf"] for n in info["modules"].get(out["module"], {}).get("parameters", []) for g in weights.get(out["module"] + "." + n, [])]
    out["weights"] = own
    out["readers"] = ["%s = %s" % (n["name"], operation(graph, n)) for n in graph.nodes if n["call"] == 0 and any(x in own for x in n["from"])]
    out["graph"] = after_inputs(graph, {x["seq"] for x in out["right_inputs"]}, layer)
    return out


def operation(graph, node):
    return "%s(%s)" % (node["op"], ", ".join(graph.nodes[x]["name"] if isinstance(x, int) else x for x in node["from"]))


def after_inputs(graph, starts, layer):
    """What the graph computes from the right inputs, in order, down to the output of the layer."""
    after, text = set(starts), []
    for n in graph.nodes:
        if n["call"]:
            break
        # the cache is written in place: who reads "cache_k_l0" reads what was written there before
        if n["seq"] not in starts and any(x in after for x in n["from"]):
            after.add(n["seq"])
            if n["name"].startswith("cache_"):
                after.add(re.sub(r" \(.*$", "", n["name"]))
            text.append("%s = %s" % (n["name"], operation(graph, n)))
            if n["name"] == "l_out-%s" % layer:
                break
    return text


def leads_to(graph, name):
    """The records of the first graph on which the tensor `name` depends (the last tensor when there is none of that name). The cache is written in place: who reads "cache_k_l0" depends on who wrote it."""
    nodes = {n["seq"]: n for n in graph.nodes if n["call"] == 0}
    writers = {}
    for n in nodes.values():
        if n["name"].startswith("cache_") or "(view)" in n["name"]:
            writers.setdefault(re.sub(r" \(.*$", "", n["name"]), []).append(n["seq"])
    todo, before = [max((s for s in nodes if nodes[s]["name"] == name), default=max(nodes))], set()
    while todo:
        s = todo.pop()
        if s not in before:
            before.add(s)
            for x in nodes[s]["from"]:
                todo += [x] if isinstance(x, int) else [w for w in writers.get(re.sub(r" \(.*$", "", x), []) if w < s]
    return before


def kept_between_calls(whole, pieces, name, limit, layer, named=None):
    """The first tensor of the pass `name` (several graphs, one after the other) that is not the tensor of the whole pass. `named`: only among the tensors with these names."""
    matter = leads_to(whole, "l_out-%s" % layer)
    def keyed(graph):
        table = {}
        for n in graph.nodes:
            table.setdefault((n["name"], n["op"]), {}).setdefault(n["call"], []).append(n)
        return table
    a, b = keyed(whole), keyed(pieces)
    first = None
    for key, calls in b.items():
        if key not in a or named and base(key[0]) not in named:
            continue
        for nth in range(len(a[key][0])):
            one = a[key][0][nth]
            if one["seq"] not in matter:
                continue
            parts = [calls[c][nth] for c in sorted(calls) if nth < len(calls[c])]
            axes = [x for x in range(4) if sum(p["ne"][x] for p in parts) == one["ne"][x] and all(p["ne"][y] == one["ne"][y] for p in parts for y in range(4) if y != x)]
            if not axes or one["name"].startswith("cache_"):
                continue
            axis = max(axes)
            full = one["values"].reshape(one["ne"][::-1])
            at = 0
            for call, p in enumerate(parts):
                piece = p["values"].reshape(p["ne"][::-1])
                want = np.take(full, range(at, at + p["ne"][axis]), axis=3 - axis)
                error = nmse(piece, want)
                if error > limit and (first is None or one["seq"] < first["seq"]):
                    first = {"seq": one["seq"], "tensor": one["name"], "op": one["op"], "call": call, "token": at, "nmse": error,
                             "graph": ["%s = %s" % (n["name"], operation(whole, n)) for n in [one] + [whole.nodes[x] for x in one["from"] if isinstance(x, int)]]}
                at += p["ne"][axis]
    layer = re.search(r"-(\d+)$", first["tensor"]) if first else None
    return dict(first or {"why": "no tensor differs"}, kept=True, layer=int(layer.group(1)) if layer else None, **{"pass": name})


def message(result, info):
    """What the brain reads: which numbers are wrong, the last right ones, the maker's lines and the graph's operations between them."""
    lines = []
    for name, e in result["passes"].items():
        lines.append("pass %-6s %s  logits: error %.2g (limit %.0e), worst token %.2g at %s (limit %.0e), same choice %.0f %%%s" % (
            name, "RIGHT" if e["passed"] else "WRONG", e.get("nmse", float("nan")), result["limit"], e.get("worst_token", float("nan")), e.get("at"), result["token_limit"], 100 * e.get("same_choice", 0),
            "" if e.get("first_wrong_layer") is None else "; first wrong layer %d" % e["first_wrong_layer"]))
    p = result.get("place")
    if not p:
        return "\n".join(lines)
    if p.get("kept"):
        if "tensor" in p:
            lines.append("The whole text in one batch is right; in pieces it is wrong: what is kept from one batch to the next is wrong.")
            lines.append("First tensor of the graph that differs from the whole pass: %s [%s] in layer %s, batch %d, from token %d, error %.2g. It and what it reads:" % (p["tensor"], p["op"], p["layer"], p["call"], p["token"], p["nmse"]))
            lines += ["  " + x for x in p["graph"]]
        return "\n".join(lines)
    lines.append("Points of the graph whose numbers are not the maker's, in order: " + ", ".join(result["strange"][:6]))
    if "why" in p:
        return "\n".join(lines + [p["why"]])
    lines.append("The numbers part in %s, in the maker's module %s." % ("layer %d" % p["layer"] if p["layer"] is not None else "the part after the last layer", p["module"]))
    lines.append("Right inputs:")
    lines += ["  %s of the graph [%s] = the maker's %s %s%s" % (x["engine"], x["op"], x["maker"], x["at"], "  BUT IN ANOTHER ORDER (heads, experts or rows exchanged?)" if x["in_order"] is False else "") for x in p["right_inputs"][:6]] or ["  none: what is wrong is made from the positions or from constants"]
    lines.append("The maker's lines whose numbers no tensor of the graph holds, first the first:")
    lines += ["  %s  %s" % (x["at"], x["code"]) for x in p["lines"][:5]]
    if p.get("scaled"):
        lines.append("Hint: %s of the graph holds the numbers of %s times %.6g: a scale is wrong or missing." % (p["scaled"]["engine"], p["scaled"]["at"], p["scaled"]["factor"]))
    if p["readers"]:
        lines.append("The graph reads this module's weights here: " + "; ".join(p["readers"][:3]))
    elif p["weights"]:
        lines.append("The graph never reads this module's weights: " + ", ".join(p["weights"]))
    lines.append("What the graph does with the right inputs:")
    lines += ["  " + x for x in p["graph"][:8]]
    return "\n".join(lines)


def table(result):
    for name, e in result["passes"].items():
        print("%-7s logits %.2e  worst token %.2e at %s  largest %.2e  same choice %.3f" % (name, e.get("nmse", float("nan")), e.get("worst_token", float("nan")), e.get("at"), e.get("largest", float("nan")), e.get("same_choice", 0)))
        for x in e.get("layers", []):
            print("        layer %2d  %s" % (x["layer"], x.get("missing") or "%.2e  worst token %.2e at %d" % (x["nmse"], x["worst_token"], x["at"])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref"); p.add_argument("engine"); p.add_argument("names"); p.add_argument("--json"); p.add_argument("--table", action="store_true"); p.add_argument("--times", type=float, default=TIMES)
    a = p.parse_args()
    result = judge(a.ref, a.engine, a.names, a.times)
    if a.table:
        table(result)
    print("PASSED" if result["passed"] else "NOT PASSED\n" + result["message"])
    if a.json:
        json.dump(result, open(a.json, "w"), indent=1)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

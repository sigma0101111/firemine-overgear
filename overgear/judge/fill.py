"""The first table of an architecture that nobody has described: from its configuration, and from the names and the shapes of its tensors, with rules about names of keys and tensors and none about a model.

    fill(config, shapes, options, order=None) -> (table, notes, tries)

`config`: the configuration with the text model on the ground level (`text_of`). `shapes`: {tensor: [rows, ...]}. `options`: options.json of the general model file, which says the options, their words and the keys that usually
hold each. `order`: the parts of the first layer in the order in which the maker's program enters them (MAKER.json); without it the names of a layer's norms say where they stand.
`table` is a table of the converter (section 6 of the interface); one that is not right is where search.py begins. `notes`: what it could not place, a line each. `tries`: what else a tensor can mean, for the search ("norm places",
"packed query", "first norms"), and for who looks before anything is computed the tensors without a place ("left"), the sizes by name ("sizes").

Standard library alone: overgear reads a repository with it, and search.py runs it in the judge's box. What it says is a beginning; the judge says what is right."""
import itertools
import json
import os
import re

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "moves.json"), encoding="utf-8") as _file:
    MOVES = json.load(_file)
MOST_LAYERS = 10000   # a count of a stranger's makes no longer loop than this


class Unknown(ValueError):
    """There is no table: an option that these rules do not know, or a configuration without a size that every table needs."""


E = lambda text: {"expr": text}
LAYER = re.compile(r"^(.*?(?:layers|h|blocks|block)\.)(\d+)\.(.*)$")
ATT = r"(?:self_attn|self_attention|attention|attn|mixer)\."
ROLES = [
    (ATT + r"(?:q_proj|query|wq|q_linear|query_proj)\.(weight|bias)", "attn_q"), (ATT + r"(?:k_proj|key|wk|k_linear|key_proj)\.(weight|bias)", "attn_k"), (ATT + r"(?:v_proj|value|wv|v_linear|value_proj)\.(weight|bias)", "attn_v"),
    (ATT + r"(?:o_proj|out_proj|dense|wo|c_proj|output_linear|out_linear)\.(weight|bias)", "attn_output"),
    (ATT + r"(?:q_norm|q_layernorm|query_layernorm|query_norm|q_ln)\.(weight|bias)", "attn_q_norm"), (ATT + r"(?:k_norm|k_layernorm|key_layernorm|key_norm|k_ln)\.(weight|bias)", "attn_k_norm"),
    (ATT + r"(?:gate_proj|gate|g_proj|attn_gate|output_gate)\.(weight|bias)", "attn_gate"),
]
PACKED = re.compile(ATT + r"(?:qkv_proj|query_key_value|W_pack|c_attn|qkv|[Ww]qkv)\.(weight|bias)")
GATE, UP, DOWN = r"(?:^|\.)(?:shared_)?(?:gate_proj|w1|gate_linear)", r"(?:^|\.)(?:shared_)?(?:up_proj|up|w3|c_fc|fc1|fc_in|dense_h_to_4h|linear_fc1)", r"(?:^|\.)(?:shared_)?(?:down_proj|down|w2|c_proj|fc2|fc_out|dense_4h_to_h|linear_fc2|output_linear)"
BOTH = r"(?:gate_up_proj|gate_and_up_proj|input_linear)"


def text_of(config):
    """The configuration of the text model on the ground level, as the converter has it."""
    text = next((config[k] for k in ("text_config", "llm_config", "language_config") if isinstance(config.get(k), dict)), None)
    return {**{k: v for k, v in config.items() if v is not text}, **text} if text else dict(config)


def beginning(missing, spare):
    """(old, new): the one change of what stands before the layers that makes a name of `spare` of every name of `missing`, both `numberless`; None when there is none."""
    first = min(missing, default="")
    pieces = first.partition("{bid}")[0].split(".")
    for start in range(len(pieces) - 1):   # the last piece is `layers`, or says what a number outside the layers is
        old = "".join(piece + "." for piece in pieces[:start])
        for name in sorted(spare):
            if ("." + name).endswith("." + first[len(old):]):
                new = name[:len(name) - len(first) + len(old)]
                if all(each.startswith(old) and new + each[len(old):] in spare for each in missing):
                    return old, new
    return None


def usual(options, option):
    """[(expression, its keys)] of options.json: how the configurations usually say this option."""
    spec = next((x for x in options["options"] if x["name"] == option), {})
    return [(u["expr"], [k for k in u["keys"] if k not in ("sqrt", "log", "int", "range", "i", "kind")] or [u["expr"]] * u["expr"].isidentifier()) for u in spec.get("usual_configuration") or []]


def activations(options):
    """{a word of a configuration: the option's word for it}, from what options.json says of each ("also called ...")."""
    words = next(x for x in options["options"] if x["name"] == "ffn_activation")["values"]
    return {**{word: word for word in words}, **{other: word for word, about in words.items() for also in re.findall(r"also called (\w+(?: and \w+)*)", about) for other in also.split(" and ")}}


def numberless(name):
    """A tensor's name with `{bid}` for its layer and `{xid}` for its expert."""
    m = LAYER.match(name)
    return m[1] + "{bid}." + re.sub(r"\bexperts\.\d+\.", "experts.{xid}.", m[3]) if m else name


def rope_form(config):
    """The form that the converter gives to older configurations."""
    outside = {k: config[k] for k in ("rope_theta", "partial_rotary_factor") if config.get(k) is not None}
    if "rope_parameters" in config or not (outside or config.get("rope_scaling")):
        return config
    inside = dict(config.get("rope_scaling") or {})
    kind = inside.pop("type", "default")
    return {**{k: v for k, v in config.items() if k not in ("rope_theta", "rope_scaling", "partial_rotary_factor")}, "rope_parameters": {"rope_type": kind, **outside, **inside}}


def expressions(config, number, first=()):
    """The expressions over the configuration's whole numbers that give `number`, the plainest first."""
    found = [k for k in first if config.get(k) == number]
    whole = {k: v for k, v in config.items() if isinstance(v, int) and not isinstance(v, bool) and v > 0 and not k.endswith("token_id")}
    found += [k for k, v in whole.items() if v == number and k not in found]
    found += ["%s * %s" % (a, b) for a, b in itertools.permutations(whole, 2) if a < b and whole[a] * whole[b] == number and 1 not in (whole[a], whole[b])]
    found += ["%s // %s" % (a, b) for a, b in itertools.permutations(whole, 2) if whole[b] > 1 and whole[a] == number * whole[b]]
    return found


def norm_roles(names):
    """Ways to give the norms of a layer their places, the most likely first: [({name: role}, options)]."""
    def score(name, role):
        n = name.lower()
        before, after = bool(re.search(r"input|pre", n)), "post" in n
        ffn, att = bool(re.search(r"feedforward|feed_forward|ffn|ff_|mlp|ln_2|norm2|moe", n)), bool(re.search(r"attn|attention|ln_1|norm1|input|temporal", n))
        want = {"attn_norm": (att, not after or before), "post_attention_norm": (att, after), "ffn_norm": (ffn, not after or before), "post_ffw_norm": (ffn, after)}[role]
        return sum(want)
    PLACES = {1: [("attn_norm",)], 2: [("attn_norm", "ffn_norm"), ("post_attention_norm", "post_ffw_norm"), ("attn_norm", "post_ffw_norm"), ("post_attention_norm", "ffn_norm")],
              3: [("attn_norm", "ffn_norm", "post_ffw_norm"), ("attn_norm", "post_attention_norm", "ffn_norm")], 4: [("attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm")]}
    ways = []
    for roles in PLACES.get(len(names), []):
        for order in itertools.permutations(roles):
            has = set(roles)
            options = {"attention_norm_place": "both" if {"attn_norm", "post_attention_norm"} <= has else "before" if "attn_norm" in has else "after",
                       "ffn_norm_place": "shared" if len(names) == 1 else "both" if {"ffn_norm", "post_ffw_norm"} <= has else "before" if "ffn_norm" in has else "after", "parallel": len(names) == 1}
            points = sum(score(n, r) for n, r in zip(names, order))
            inside = any(re.search(r"input|pre", n) for n in names)
            if len(names) == 2 and (has == {"attn_norm", "ffn_norm"}) == inside and order[[bool(re.search(r"input|pre_?att|ln_1|norm1|post_att", n)) for n in names].index(True) if any(re.search(r"input|pre_?att|ln_1|norm1|post_att", n) for n in names) else 0] in ("attn_norm", "post_attention_norm"):
                points += 10   # a norm of what enters says that both stand before their part
            ways.append((points, dict(zip(names, order)), options))
    ways.sort(key=lambda w: -w[0])
    return [(m, o) for _, m, o in ways]


def by_order(ways, norms, order):
    """The ways to place the norms, first those that fit the order in which the maker's program enters the parts of a layer: a norm that is entered before the attention stands before it, one behind the feed-forward part behind it."""
    names = [n for n in order if "." not in n]
    parts = [n for n in names if n not in norms and not re.search(r"norm|drop|resid", n)]
    if len(parts) < 2 or any(n not in names for n in norms):
        return ways
    attention, ffn = names.index(parts[0]), names.index(parts[1])
    before, after = ({n for n in norms if names.index(n) < attention}, {n for n in norms if names.index(n) > ffn})
    middle = [n for n in names if n in norms and n not in before | after]

    def fits(role):
        return (all(role.get(n) == "attn_norm" for n in before) and all(role.get(n) == "post_ffw_norm" for n in after) and all(role.get(n) in ("post_attention_norm", "ffn_norm") for n in middle)
                and (len(middle) < 2 or [role.get(n) for n in middle] == ["post_attention_norm", "ffn_norm"]))
    return sorted(ways, key=lambda way: not fits(way[0]))


def fill(config, shapes, options, order=None):
    unknown = [x["name"] for x in options["options"] if x["name"] not in MOVES["neutral"] and x["name"] not in MOVES["worked_out"]]
    if unknown:
        raise Unknown("no rule fills the option %s of the general model file" % ", ".join(unknown))
    config = rope_form(config)
    text, notes, ACTIVATIONS = config, [], activations(options)
    plain = {x["name"]: [e for e, _ in usual(options, x["name"]) if e.isidentifier()] for x in options["options"]}
    key = lambda option: next((k for k in plain[option] if text.get(k) is not None), None)
    for option in ("n_layer", "n_embd", "n_head"):
        value = text.get(key(option))
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise Unknown("the configuration does not say %s: none of its keys is %s" % (option, ", ".join(plain[option])))
    if text[key("n_layer")] > MOST_LAYERS:
        raise Unknown("the configuration says %d layers, and at most %d are looked at" % (text[key("n_layer")], MOST_LAYERS))
    o, lines, tries, left = {"own_blocks": []}, [], {}, {}
    for option in ("n_layer", "n_ctx", "n_embd", "n_head"):
        o[option] = E(key(option)) if key(option) else 0
    n_embd, n_head = text[key("n_embd")], text[key("n_head")]
    o["n_head_kv"] = E(key("n_head_kv") or key("n_head"))
    each = next((k for k, v in text.items() if isinstance(v, list) and len(v) == text[key("n_layer")] and re.search(r"head", k) and "key_value" not in k and all(isinstance(x, int) for x in v)), None)
    if each:
        o["n_head"], n_head = E(each), text[each][0]
    n_kv = text[key("n_head_kv") or key("n_head")]

    # tensors: outside the layers, then one layer of each kind
    layered, outside = {}, {}
    for name, shape in shapes.items():
        m = LAYER.match(name)
        if m:
            layered.setdefault(numberless(name), shape)
        else:
            outside[name] = shape
    n_vocab = max((s[0] for n, s in outside.items() if len(s) == 2), default=0)
    head = None
    for name, shape in outside.items():
        if len(shape) == 2 and re.search(r"embed|wte|tok", name) and not re.search(r"head|unembed|embed\w*out|out\w*embed", name):
            lines.append({"from": name, "to": "token_embd.weight"})
        elif len(shape) == 2 and shape[0] == n_vocab:
            head = name
            lines.append({"from": name, "to": "output.weight"})
        elif len(shape) == 1 and shape[0] == n_embd and re.search(r"embed", name):
            o["embedding_norm"] = "weight"; lines.append({"from": name, "to": "token_embd_norm" + name[name.rindex("."):]})
        elif len(shape) == 1 and shape[0] == n_embd:
            lines.append({"from": name, "to": "output_norm" + name[name.rindex("."):]})
        elif len(shape) == 1 and shape[0] == n_vocab:
            o["output_bias"] = True; lines.append({"from": name, "to": "output.bias"})
        else:
            left[name] = shape
    o["output"] = "separate" if head else "tied"
    B, roles, norms, has_bias, packed = "blk.{bid}.", {}, {}, set(), []

    def line(name, target, **more):
        roles[target] = (name, layered[name])
        lines.append({"from": name, "to": B + target, **more})
    rest = {n: re.sub(r"^.*?\{bid\}\.", "", n) for n in layered}
    n_expert = text.get(key("n_expert")) if key("n_expert") else 0
    for name, short in rest.items():
        shape = layered[name]
        m = next(((r, re.search(p + "$", short)) for p, r in ROLES if re.search(p + "$", short)), None)
        if m:
            line(name, m[0] + "." + m[1][1]); continue
        m = PACKED.search(short)
        if m:
            q, kv = shape[0] - 2 * (shape[0] * n_kv // (n_head + 2 * n_kv)), shape[0] * n_kv // (n_head + 2 * n_kv)
            packed.append(name)
            lines.append({"from": name, "split": {"axis": 0, "parts": [{"size": E("n_head * head_size"), "to": B + "attn_q." + m[1]}, {"size": E("n_head_kv * head_size"), "to": B + "attn_k." + m[1]}, {"size": E("n_head_kv * head_size"), "to": B + "attn_v." + m[1]}]}})
            roles["attn_q." + m[1]], roles["attn_k." + m[1]], roles["attn_v." + m[1]] = (name, [q] + shape[1:]), (name, [kv] + shape[1:]), (name, [kv] + shape[1:]); continue
        if re.search(ATT, short + ".") and len(shape) == 1 and shape[0] == n_head and not re.search(r"gate|scale|norm|bias|temp", short):
            line(name, "attn_sinks.weight"); continue
        kind = short.rsplit(".", 1)[-1]
        if n_expert and shape == [n_expert, n_embd] and "norm" in short:
            line(name, "ffn_post_exp_norm.weight"); o["expert_output_norm"] = True; continue
        if shape == [n_embd] and "norm" in short and "shared" in short:
            line(name, "ffn_post_shexp_norm.weight"); o["shared_output_norm"] = True; continue
        experts = "experts" in short and "shared" not in short or len(shape) == 3
        suffix = "_exps" if experts else "_shexp" if re.search("shared", short) else ""
        packed_experts = len(shape) in (2, 3) and shape[0] == n_expert and ("experts" in short or len(shape) == 3) and "shared" not in short
        if packed_experts and re.search(BOTH, short) and not (len(shape) == 3 and shape[1] % 2 and shape[2] % 2):
            turned = len(shape) == 3 and shape[1] == n_embd
            ending = ".bias" if len(shape) == 2 else ".weight"
            step = {"do": ["transpose"]} if turned else {}
            rows = shape[-1] if turned or len(shape) == 2 else shape[1]
            line_ = {"from": name, "split": {"axis": -1, "every": 2, "parts": [{"to": B + "ffn_gate_exps" + ending, **step}, {"to": B + "ffn_up_exps" + ending, **step}]}} if turned or len(shape) == 2 else {"from": name, "split": {"axis": 1, "parts": [{"size": E("n_ff_expert"), "to": B + "ffn_gate_exps" + ending}, {"size": E("n_ff_expert"), "to": B + "ffn_up_exps" + ending}]}}
            lines.append(line_)
            wide = [n_expert, rows // 2] + ([n_embd] if len(shape) == 3 else [])
            roles["ffn_gate_exps" + ending] = roles["ffn_up_exps" + ending] = (name, wide); continue
        if packed_experts and re.search(DOWN + "|" + UP + "|" + GATE, short):
            part = next(p for r, p in ((DOWN, "down"), (UP, "up"), (GATE, "gate")) if re.search(r, short))
            ending = ".bias" if len(shape) == 2 else ".weight"
            turned = len(shape) == 3 and (shape[1] != n_embd if part == "down" else shape[1] == n_embd)
            line(name, "ffn_%s_exps%s" % (part, ending), **({"do": ["transpose"]} if turned else {}))
            if turned:
                roles["ffn_%s_exps%s" % (part, ending)] = (name, [shape[0], shape[2], shape[1]])
            continue
        done = False
        for pattern, part in ((GATE, "gate"), (UP, "up"), (DOWN, "down")):
            if re.search(pattern + r"(?:\.(?:weight|bias))?$", short) and len(shape) >= 2 - (kind == "bias") and not (part == "up" and re.search(BOTH, short) and any(s != n_embd and s == 2 * d for s in shape for d in shape)):
                target, wide = "ffn_%s%s.%s" % (part, suffix, "bias" if kind == "bias" else "weight"), 0 if part == "down" else 1   # the axis of a matrix that is as wide as the stream
                turned = suffix != "_exps" and len(shape) == 2 and shape[wide] != n_embd == shape[1 - wide]
                line(name, target, **({"do": ["transpose"]} if turned else {})); done = True
                if turned:
                    roles[target] = (name, shape[::-1])
                break
        if done:
            continue
        if len(shape) == 2 and n_expert and shape == [n_expert, n_embd]:
            line(name, "ffn_gate_inp.weight"); continue
        if len(shape) == 2 and n_expert and shape == [n_embd, n_expert] and re.search("gate|router", short):
            line(name, "ffn_gate_inp.weight", do=["transpose"]); continue
        if n_expert and shape in ([1, n_expert], [n_expert, 1]):
            line(name, "exp_probs_b.bias", do=[{"reshape": [E("n_expert")]}]); o["router_bias"] = "choice_probs"; continue
        if len(shape) == 1 and n_expert and shape[0] == n_expert:
            if re.search(r"(gate|router)\.bias$", short):
                line(name, "ffn_gate_inp.bias"); o["router_bias"] = "scores"
            else:
                line(name, "exp_probs_b.bias"); o["router_bias"] = "choice_probs"
            continue
        if len(shape) == 2 and shape == [1, n_embd]:
            line(name, "ffn_gate_inp_shexp.weight"); o["shared_gate"] = True; continue
        if len(shape) == 1 and shape[0] == n_embd and re.search(r"norm|ln_", short):
            base, kind = short.rsplit(".", 1)
            norms.setdefault(base, {})[kind] = name
            continue
        if re.search(BOTH, short) and len(shape) == 2 and shape[0] % 2 == 0:
            half = E("n_ff_shared") if suffix == "_shexp" else E("n_ff")
            lines.append({"from": name, "split": {"axis": 0, "every": 2, "parts": [{"to": B + "ffn_gate%s.weight" % suffix}, {"to": B + "ffn_up%s.weight" % suffix}]}}); lines[-1]["split"] = {"axis": 0, "parts": [{"size": half, "to": B + "ffn_gate%s.weight" % suffix}, {"size": half, "to": B + "ffn_up%s.weight" % suffix}]}
            roles["ffn_gate%s.weight" % suffix] = roles["ffn_up%s.weight" % suffix] = (name, [shape[0] // 2, shape[1]]); continue
        left[name] = shape
    if packed:   # query, key and value in one matrix, one behind the other, or head by head: each head of key and value behind the heads of the query that read it
        def by_group(name):
            wide, kind = [E("n_embd")] * (len(layered[name]) - 1), name.rsplit(".", 1)[-1]
            parts = [{"size": E(size), "to": B + "attn_%s.%s" % (part, kind), "do": [{"reshape": [E("%s * head_size" % heads), *wide]}]}
                     for part, size, heads in (("q", "n_head // n_head_kv * head_size", "n_head"), ("k", "head_size", "n_head_kv"), ("v", "head_size", "n_head_kv"))]
            return {"from": name, "do": [{"reshape": [E("n_head_kv"), E("(n_head // n_head_kv + 2) * head_size"), *wide]}], "split": {"axis": 1, "parts": parts}}
        tries["packed query"] = [{"options": {}, "instead": x} for x in ([line for line in lines if line["from"] in packed], [by_group(name) for name in packed])]
    shape = lambda target: roles.get(target, (None, None))[1]
    q, out = shape("attn_q.weight"), shape("attn_output.weight")
    if q and out and q[0] == 2 * out[1]:
        name = roles["attn_q.weight"][0]
        lines[:] = [x for x in lines if x["from"] != name]
        wide, back = E("n_head * head_size"), [{"reshape": [E("n_head * head_size"), E("n_embd")]}]
        by_head = {"from": name, "do": [{"reshape": [E("n_head"), E("2 * head_size"), E("n_embd")]}], "split": {"axis": 1, "parts": [{"size": E("head_size"), "to": B + "attn_q.weight", "do": back}, {"size": E("head_size"), "to": B + "attn_gate.weight", "do": back}]}}
        whole = {"from": name, "split": {"axis": 0, "parts": [{"size": wide, "to": B + "attn_q.weight"}, {"size": wide, "to": B + "attn_gate.weight"}]}}
        lines.append(whole)
        tries["packed query"] = [{"options": {}, "instead": [x]} for x in (whole, by_head)]
        roles["attn_q.weight"] = roles["attn_gate.weight"] = (name, [q[0] // 2, q[1]])

    # sizes from the shapes, named by the configuration
    q = shape("attn_q.weight")
    head_size = q[0] // n_head if q else 0
    named = expressions(text, head_size, plain["head_size"])
    o["head_size"] = E(named[0]) if named else head_size
    ups = shape("ffn_up.weight")
    named = expressions(text, ups[0], ("intermediate_size",)) if ups else []
    o["n_ff"] = E(named[0]) if named else (ups[0] if ups else 0)
    tries["n_ff"] = [E(x) for x in named[1:4]]
    for a, b in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")):
        o[a + "_bias"] = b + ".bias" in roles
    qn = shape("attn_q_norm.weight")
    if qn or "qk" in json.dumps(list(text)):
        flag = next((k for k in text if re.search(r"qk_?(layer)?_?norm|use_qk", k) and isinstance(text[k], bool)), None)
        o["qk_norm"] = "none" if not qn else "head" if qn[0] == head_size else "width"
    else:
        o["qk_norm"] = "none"
    if o["qk_norm"] != "none":
        o["q_norm_weight"], o["k_norm_weight"] = True, "attn_k_norm.weight" in roles
    o["attention_sinks"] = "attn_sinks.weight" in roles
    g = shape("attn_gate.weight")
    if g:
        o.update(attention_gate="head" if g[0] == n_head else "number", attention_gate_place="after_output" if g[0] == n_embd else "before_output", attention_gate_input="normed", attention_gate_bias="attn_gate.bias" in roles)
    # norms
    if norms:
        with_bias = any("bias" in v for v in norms.values())
        o["norm"] = "layer_bias" if with_bias else "rms"
        ways = norm_roles(list(norms))
        if not ways:
            notes.append("%d norms in a layer: no way to place them" % len(norms)); ways = [({}, {"attention_norm_place": "before", "ffn_norm_place": "before", "parallel": False})]
    else:
        o["norm"], ways = "rms_no_weight", [({}, dict(attention_norm_place="before", ffn_norm_place="before", parallel=False)), ({}, dict(attention_norm_place="both", ffn_norm_place="both", parallel=False)), ({}, dict(attention_norm_place="after", ffn_norm_place="after", parallel=False))]

    def placed(way):
        mapping, options = way
        return {"options": options, "lines": [{"from": full, "to": B + mapping[base] + "." + kind} for base, files in norms.items() if base in mapping for kind, full in files.items()]}
    if order:
        ways = by_order(ways, list(norms), order)
    tries["norm places"] = [placed(w) for w in ways] + [dict(placed(w), options=dict(w[1], parallel=True)) for w in ways[:2] if len(norms) == 2]
    o.update(ways[0][1])
    first = placed(ways[0])["lines"]
    o["norm_eps"] = E(key("norm_eps")) if key("norm_eps") else 1e-5
    # ffn
    act = key("ffn_activation")
    word = ACTIVATIONS.get(text.get(act)) if act else None
    o["ffn_activation"] = word or "silu"
    o["ffn_gate"] = any(t.startswith("ffn_gate") and "inp" not in t for t in roles)
    o["ffn_bias"] = "ffn_up.bias" in roles or "ffn_up_shexp.bias" in roles
    # experts
    exps = shape("ffn_up_exps.weight")
    if exps:
        base, inside = roles["ffn_up_exps.weight"][0].split("{bid}.", 1)
        inside = inside.replace("{xid}", "0")
        kinds = ["%s%d.%s" % (base, i, inside) in shapes for i in range(text[key("n_layer")])]
        o["expert_layers"] = expert_layers(text, kinds, key("n_layer"))
        o["n_expert"] = E(key("n_expert")) if key("n_expert") else 0
        o["n_expert_used"] = E(key("n_expert_used")) if key("n_expert_used") else 2
        named = expressions(text, exps[-2], ("moe_intermediate_size", "intermediate_size"))
        o["n_ff_expert"] = E(named[0]) if named else exps[-2]
        r = key("router")
        o["router"] = E(r) if r and text[r] in ("softmax", "sigmoid") else "softmax"
        o.setdefault("router_bias", "none")
        o["router_norm"] = E(key("router_norm")) if key("router_norm") and isinstance(text[key("router_norm")], bool) else o["router_bias"] != "none" or not key("router_norm")
        o["router_scale"] = E(key("router_scale")) if key("router_scale") else 1.0
        o["expert_bias"] = "ffn_up_exps.bias" in roles
        o["ffn_bias"] = "ffn_up.bias" in roles
        o["expert_latent_size"] = 0
        groups, used = next((k for k in ("n_group", "num_expert_groups", "n_groups") if text.get(k)), None), next((k for k in ("topk_group", "n_topk_group", "num_groups_per_tok") if text.get(k)), None)
        o["n_expert_groups"] = E(groups) if groups and used else 1
        if groups and used:
            o["n_expert_groups_used"] = E(used)
        sh = shape("ffn_up_shexp.weight")
        o["n_expert_shared"] = E(key("n_expert_shared")) if sh and key("n_expert_shared") else 1 if sh else 0
        if sh:
            named = expressions(text, sh[0], ("shared_expert_intermediate_size",))
            o["n_ff_shared"] = E(named[0]) if named else sh[0]
            o.setdefault("shared_gate", False)
    # window and rope
    types = text.get("layer_types")
    sliding = isinstance(types, list) and "sliding_attention" in types
    if sliding:
        o["window"], o["window_layers"] = E("sliding_window"), E("[kind == 'sliding_attention' for kind in layer_types]")
    elif text.get("sliding_window") and text.get("use_sliding_window", True) and not types:
        o["window"], o["window_layers"] = E("sliding_window"), True
    rope = text.get("rope_parameters") or {}
    nested = any(isinstance(v, dict) for v in rope.values())
    at = lambda kind, name: "rope_parameters['%s']['%s']" % (kind, name) if nested else "rope_parameters['%s']" % name
    kinds = [kind for kind, part in rope.items() if isinstance(part, dict)] if nested else []
    full = "full_attention" if "full_attention" in kinds else kinds[0] if kinds else None
    part = rope[full] if nested else rope
    size = "int(head_size * %s)" % at(full, "partial_rotary_factor") if part.get("partial_rotary_factor") not in (None, 1.0) else "head_size"
    turned = [kind for kind in rope if isinstance(types, list) and kind in types and rope[kind] is None]   # a kind of layer whose rotation is nothing
    o["rope_size"] = E("[0 if kind in %r else %s for kind in layer_types]" % (turned, size) if turned else size)
    o["rope_kind"] = "halves"
    if "rope_theta" in part:
        o["rope_base"] = E(at(full, "rope_theta")); o["rope_base_window"] = E(at("sliding_attention" if "sliding_attention" in kinds else full, "rope_theta"))
    else:
        o["rope_base"] = o["rope_base_window"] = 10000.0; notes.append("no base of the rotation in the configuration")
    kind = part.get("rope_type", "default")
    o["rope_scaling"], o["rope_attention_factor"], o["rope_factors"] = "none", 1.0, False
    if kind == "linear":
        o["rope_scaling"], o["rope_scaling_factor"] = "linear", E(at(full, "factor"))
    elif kind == "yarn":
        o.update(rope_scaling="yarn", rope_scaling_factor=E(at(full, "factor")), rope_scaling_context=E(at(full, "original_max_position_embeddings")), rope_yarn_beta_fast=E(at(full, "beta_fast")) if "beta_fast" in part else 32.0,
                 rope_yarn_beta_slow=E(at(full, "beta_slow")) if "beta_slow" in part else 1.0, rope_yarn_ext_factor=1.0)
    elif kind == "llama3":
        o["rope_factors"] = {"llama3": "rope_parameters['full_attention']" if nested else "rope_parameters"}
    elif kind != "default":
        notes.append("rotation '%s': the table has no word for it" % kind)
    o["rope_scaling_layers"] = E("'all' if rope_parameters['sliding_attention']['rope_type'] != 'default' else 'full'") if nested and "rope_type" in (rope.get("sliding_attention") or {}) else "all"
    table = {"format": 1, "architecture": "fm-composed", "class": (config.get("architectures") or ["?"])[0], "vocabulary": "gpt2", "options": o, "tensors": lines + first, "not_read": {}}
    tries["first norms"] = first
    # what the configuration says in a usual way goes in at once, also when its value is the plain one: the maker's program reads it, and the next model of the kind can have another
    for name in ("embedding_scale", "attention_scale", "residual_scale", "logit_scale"):
        found = next((expr for expr, keys in usual(options, name) if expr != "sqrt(hidden_size)" and keys and all(isinstance(text.get(k), (int, float)) and not isinstance(text.get(k), bool) for k in keys)), None)
        if found:
            o[name] = E(found)
            if name == "residual_scale":
                o["residual"] = "scaled"
    for name, value in MOVES["neutral"].items():
        o.setdefault(name, value)
    tries["left"], tries["sizes"] = left, {"n_embd": n_embd, "n_head": n_head, "n_head_kv": n_kv, "head_size": head_size, "n_ff": ups[0] if ups else 0,
                                           **({"n_expert": n_expert, "n_ff_expert": exps[-2], "n_ff_shared": (shape("ffn_up_shexp.weight") or [0])[0]} if exps else {})}
    return table, notes + ["tensor %s %s has no place" % item for item in left.items()], tries


def expert_layers(config, kinds, count):
    if all(kinds):
        return True
    i = kinds.index(True) if True in kinds else 0
    for k, v in config.items():
        if v == i and isinstance(v, int) and not isinstance(v, bool) and re.search(r"dense|first|start", k) and kinds == [n >= v for n in range(len(kinds))]:
            return E("[i >= %s for i in range(%s)]" % (k, count))
    if "decoder_sparse_step" in config or "mlp_only_layers" in config:
        return E("[i not in %s and (i + 1) %% %s == 0 for i in range(%s)]" % ("mlp_only_layers" if "mlp_only_layers" in config else "[]", "decoder_sparse_step" if "decoder_sparse_step" in config else "1", count))
    for k, v in config.items():
        if isinstance(v, list) and len(v) == len(kinds):
            for word in {x for x in v if isinstance(x, (str, int, bool))}:
                if [x == word for x in v] == kinds:
                    return E("[x == %r for x in %s]" % (word, k))
    return kinds

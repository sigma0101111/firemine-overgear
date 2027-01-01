"""A small model with REAL weights: some layers of the maker's files, as a model of its own (the judgement on real weights, for a model that does not fit in memory).

    python cut.py MODEL_DIR OUT_DIR --layers 0,1,2,47 [--ids IDS.txt --vocab 4096]

Reads config.json and the safetensors of MODEL_DIR (only the tensors that are needed: a file of 60 GB costs what its cut weighs), renumbers the layers, cuts the per-layer lists of the configuration the same way, and with --ids
keeps only the rows of the embeddings and of the output matrix that the text uses, plus others by chance up to --vocab (OUT_DIR/ids.txt holds the text in the new numbers). Both sides then read an ordinary small model.
A rule that the configuration gives by the layer's NUMBER (every 4th layer is another kind) does not survive a renumbering: such a model is cut only from its first layers, 0..N, and the program says so.
"""
import argparse
import glob
import json
import os
import random
import re
import sys

LAYER = re.compile(r"^(.*?\b(?:layers|h|blocks|block)\.)(\d+)(\..*)$")
COUNTS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
BY_NUMBER = ("period", "interval", "every", "step", "offset", "_pattern", "dense_replace", "num_dense_layers", "layer_indices", "layer_idx", "max_window_layers", "mlp_only_layers")


def text_part(config):
    """The configuration of the language model inside a configuration that holds more than one."""
    return next((config[k] for k in ("text_config", "llm_config", "language_config") if isinstance(config.get(k), dict)), config)


def cut_config(config, layers):
    """(the cut configuration, keys whose rule goes by the layer's number)"""
    config = json.loads(json.dumps(config))
    text = text_part(config)
    count = next(text[k] for k in COUNTS if k in text)
    for key, value in list(text.items()):
        if key in COUNTS:
            text[key] = len(layers)
        elif isinstance(value, list) and len(value) == count:
            text[key] = [value[i] for i in layers]
    return config, [k for k, v in text.items() if any(k.endswith(n) or n in k for n in BY_NUMBER) and v]


def cut(source, out, layers, ids=None, vocabulary=4096, seed=1):
    import torch  # noqa: F401  (bf16 has no numpy type)
    from safetensors import safe_open
    from safetensors.torch import save_file
    config = json.load(open(os.path.join(source, "config.json")))
    small, by_number = cut_config(config, layers)
    if by_number and layers != list(range(len(layers))):
        raise SystemExit("the configuration rules by the layer's number (%s): cut the first layers, 0..N" % ", ".join(by_number))
    size, rows = text_part(config).get("vocab_size"), None
    if ids:
        rows, some = sorted(set(ids)), random.Random(seed)
        while len(rows) < min(vocabulary, size):
            rows = sorted(set(rows) | {some.randrange(size) for _ in range(vocabulary - len(rows))})
        text_part(small)["vocab_size"] = len(rows)
        for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
            if text_part(small).get(key) is not None:
                text_part(small)[key] = 0
    place, state = {old: new for new, old in enumerate(layers)}, {}
    for path in sorted(glob.glob(os.path.join(source, "*.safetensors"))):
        with safe_open(path, "pt") as f:
            for name in f.keys():
                found = LAYER.match(name)
                if found and "vis" not in found.group(1) and "audio" not in found.group(1):
                    if int(found.group(2)) in place:
                        state["%s%d%s" % (found.group(1), place[int(found.group(2))], found.group(3))] = f.get_tensor(name)
                elif rows and f.get_slice(name).get_shape()[:1] == [size]:
                    part = f.get_slice(name)
                    state[name] = torch.stack([part[r] for r in rows])
                elif "vis" not in name and "audio" not in name:
                    state[name] = f.get_tensor(name)
    os.makedirs(out, exist_ok=True)
    save_file(state, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    json.dump(small, open(os.path.join(out, "config.json"), "w"), indent=1)
    if rows:
        new = {old: i for i, old in enumerate(rows)}
        with open(os.path.join(out, "ids.txt"), "w") as f:
            f.write(" ".join(str(new[i]) for i in ids))
    return {"tensors": len(state), "bytes": sum(v.numel() * v.element_size() for v in state.values()), "layers": layers, "vocabulary": len(rows) if rows else size}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"); p.add_argument("out"); p.add_argument("--layers", required=True); p.add_argument("--ids"); p.add_argument("--vocab", type=int, default=4096)
    a = p.parse_args()
    print(cut(a.model, a.out, [int(x) for x in a.layers.split(",")], [int(x) for x in open(a.ids).read().split()] if a.ids else None, a.vocab))


if __name__ == "__main__":
    sys.exit(main())

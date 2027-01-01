"""The pinned converter on a model that has no tokenizer, and the table of names that it makes on the way.

    python convert.py LLAMA_CHECKOUT MODEL_DIR OUT.gguf [f32|bf16|... [TABLE.json]]

The converter's own class for the architecture is used as it is (with TABLE the one that a table steers, `--fm-table`), with two changes made around it, never in it:
- the vocabulary: `_set_vocab_none` (the file says "no vocabulary" and the number of tokens), so the judge needs no tokenizer. A real tokenizer is another step with another check;
- `OUT.names.json`: for each tensor of the maker's file, the tensors of the GGUF that the converter made while it read it: the joint between the two sides, written by the converter itself;
- `OUT.keys.json`: the keys of config.json that the converter read. A key that the maker's code reads (reference.py) and the converter does not is the first thing to look at when the numbers are wrong.
"""
import glob
import json
import os
import sys


def has_mtp(model_dir):
    """Whether the maker's files hold the layers that draft tokens (transformers has no code for them: a tiny model has none, and a converter that expects them must be told so, as `--no-mtp` does)."""
    from safetensors import safe_open
    for path in glob.glob(os.path.join(model_dir, "*.safetensors")):
        with safe_open(path, "pt") as f:
            if any("mtp" in k or "nextn" in k for k in f.keys()):
                return True
    return False


class Read(dict):
    """A configuration that remembers which of its keys were read."""

    def __init__(self, values, seen, prefix=""):
        super().__init__(values)
        self.seen, self.prefix = seen, prefix

    def __getitem__(self, key):
        self.seen.add(self.prefix + str(key))
        value = super().__getitem__(key)
        return Read(value, self.seen, self.prefix + str(key) + ".") if type(value) is dict else value

    def get(self, key, default=None):
        return self[key] if key in self else default


def convert(checkout, model_dir, out, outtype="f32", table=None):
    for i, path in enumerate((checkout, os.path.join(checkout, "gguf-py"))):
        if path not in sys.path:
            sys.path.insert(i, path)
    import convert_hf_to_gguf as cli
    from conversion.base import ModelBase
    names, keys, real, load = {}, set(), cli.get_model_class, ModelBase.load_hparams

    def wrapped(architecture, mmproj=False):
        cls = real(architecture, mmproj=mmproj)

        def start(self, *args, **kwargs):
            cls.__init__(self, *args, **kwargs)
            self.hparams = Read(self.hparams, keys)   # the class may have made another dictionary of it
            if isinstance(getattr(self, "rope_parameters", None), dict):
                self.rope_parameters = Read(self.rope_parameters, keys, "rope_parameters.")

        def set_vocab(self):
            self._set_vocab_none()
            size = self.hparams.get("vocab_size") or self.hparams.get("padded_vocab_size")
            if not any(key.endswith(".vocab_size") for part in self.gguf_writer.kv_data for key in part):
                self.gguf_writer.add_vocab_size(size)

        def modify_tensors(self, data_torch, name, bid):
            for new_name, data in cls.modify_tensors(self, data_torch, name, bid):
                names.setdefault(name, []).append({"gguf": new_name, "shape": [int(n) for n in data.shape]})
                yield new_name, data
        changed = {"model_arch": cls.model_arch, "__init__": start, "set_vocab": set_vocab, "modify_tensors": modify_tensors}
        if getattr(cls, "supports_mtp_export", False) and not has_mtp(model_dir):
            changed["no_mtp"] = True
        return type(cls.__name__, (cls,), changed)

    def loaded(folder, *args, **kwargs):
        config, path = load(folder, *args, **kwargs), os.path.join(folder, "config.json")
        # the converter reads through transformers' configuration class when there is one: a newer transformers writes the class's name in its own way (MiniCPM5MoE, MiniCPM5Moe) and drops keys that
        # it does not know, and the same converter that read the maker's file last month refuses it. The maker's own file has the last word
        own = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else {}
        config.update({k: v for k, v in own.items() if k == "architectures" or k not in config})
        return Read(config, keys)
    argv = sys.argv
    ModelBase.load_hparams = staticmethod(loaded)
    cli.get_model_class, sys.argv = wrapped, ["convert_hf_to_gguf.py", model_dir, "--outfile", out, "--outtype", outtype, *(["--fm-table", table] if table else [])]
    try:
        cli.main()
    finally:
        cli.get_model_class, sys.argv, ModelBase.load_hparams = real, argv, staticmethod(load)
    with open(os.path.splitext(out)[0] + ".names.json", "w", encoding="utf-8") as f:
        json.dump(names, f, indent=0)
    with open(os.path.splitext(out)[0] + ".keys.json", "w", encoding="utf-8") as f:
        json.dump(sorted(keys), f, indent=0)


if __name__ == "__main__":
    convert(*sys.argv[1:6])

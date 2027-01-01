"""The maker's own implementation on the same token ids: what every module and every torch operation gives, and the logits.

    python reference.py MODEL_DIR --ids IDS.txt --out DIR [--dtype f64|f32] [--attn eager|sdpa] [--check] [--level full|layers] [--embd ROWS.f32]

It writes DIR/ref.bin (records.py), in the order of the calls:
- {"kind":"module","module":...,"class":...,"way":"in"|"out"}   what goes into and comes out of a module;
- {"kind":"op","module":...,"op":...,"file":...,"line":...,"code":...}   what one torch operation gave, with the line of the maker's code that asked for it: the place that a message can name;
  each with "seq" and "from": the records whose numbers it read;
DIR/ref.logits.f64 (tokens x vocabulary) and DIR/ref.json: the layers, the parameters of each module, the parts of the first layer in the order in which the maker's program enters them ("order"), and with --check what
the reference says about itself, two errors measured like the engine's:
- "rounding": the same model in 32 bits against 64 bits. The engine computes in 32 bits too, so this is the smallest error that can be asked of it: the judge's limits are a multiple of it;
- "angles", with `angles` alone: the same model in 64 bits, its positions turned by as much as frequencies that are made one from another in 32 bits may be off (`turned`). Engines make them so, the maker's 32 bits do not
  show it, and it grows with the length of the text;
- "cache": the same ids in pieces (one long first piece, then one token at a time) against the whole text. It is only said: some classes are not exact here (the Mamba-2 of transformers: 1e-9 to 1e-2), and the truth
  for every pass of the engine is the whole text.
"""
import argparse
import contextlib
import copy
import json
import linecache
import os
import resource
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from torch.overrides import TorchFunctionMode
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import records


def nmse(a, b):
    return float(((a - b) ** 2).sum() / (b ** 2).sum())


def layer_list(model, config):
    """The module list that holds the decoder's layers: the one whose length is the configuration's number of layers (the outermost when there are more)."""
    count = config.get_text_config().num_hidden_layers
    found = [(name, m) for name, m in model.named_modules() if isinstance(m, torch.nn.ModuleList) and len(m) == count and "expert" not in name]
    return min(found, key=lambda x: x[0].count("."))[0] if found else None


def tensors_of(value):
    if isinstance(value, torch.Tensor):
        yield "", value
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            if isinstance(v, torch.Tensor):
                yield "[%d]" % i, v


def all_tensors(value):
    """The tensors in the arguments of an operation, lists and dictionaries included."""
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from all_tensors(v)
    elif isinstance(value, dict):
        yield from all_tensors(tuple(value.values()))


class Recorder(TorchFunctionMode):
    """Writes every floating-point result, once: an operation that only looks at the same numbers in another shape is left out."""

    def __init__(self, handle):
        super().__init__()
        self.handle, self.stack, self.seq, self.busy = handle, [], 0, False
        self.writer = {}   # (address, count) and address of the memory -> the record that wrote those numbers
        self.alive = []    # every tensor of the run, so that no address is used twice

    def sources(self, value):
        """The records from which the tensors in `value` come."""
        found = []
        for t in all_tensors(value):
            for key in ((t.data_ptr(), t.numel()), t.untyped_storage().data_ptr()) if t.numel() else ():
                if key in self.writer:
                    found.append(self.writer[key])
                    break
        return sorted(set(found))

    def write(self, meta, value, read=(), new=False):
        """`read`: what the numbers were computed from. `new`: the numbers were made here (an operation), not only shown (a module's input or output)."""
        self.busy = True   # what is done to write a tensor is no operation of the maker
        source = self.sources(read)
        for suffix, t in tensors_of(value):
            if not t.numel() or t.device.type != "cpu":
                continue
            if t.is_floating_point() or meta.get("op") == "topk":   # which experts were chosen: whole numbers, and worth a comparison
                records.write(self.handle, dict(meta, seq=self.seq, way=meta.get("way", "out") + suffix, shape=list(t.shape), **{"from": source if new else self.sources(t)}), t.detach().to(torch.float64).numpy())
                if new:
                    self.writer[(t.data_ptr(), t.numel())] = self.seq
                    base = t.untyped_storage().data_ptr()
                    if base not in self.writer or meta["op"].endswith("_"):
                        self.writer[base] = self.seq
                    self.alive.append(t)
                self.seq += 1
        self.busy = False

    def __torch_function__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if self.busy or not self.stack:
            return out
        name = getattr(func, "__name__", str(func))
        written_in_place = name == "__setitem__" or name.endswith("_") and not name.endswith("__")
        if written_in_place and args:   # the same memory with other numbers
            out_values = args[0]
        else:
            out_values = out
            for _, t in tensors_of(out):
                if any(t.numel() == a.numel() and t.data_ptr() == a.data_ptr() for a in all_tensors(args)):
                    return out
        frame = sys._getframe(1)
        while frame and ("/transformers/" not in frame.f_code.co_filename and "/transformers_modules/" not in frame.f_code.co_filename):
            frame = frame.f_back
        if frame:
            path = frame.f_code.co_filename
            self.write({"kind": "op", "module": self.stack[-1], "op": name, "file": os.path.basename(path), "line": frame.f_lineno, "code": linecache.getline(path, frame.f_lineno).strip()[:160]}, out_values, (args, kwargs), new=True)
        return out


def of_the_model(frame):
    """Whether the code that reads a key computes with it: the class's own code, and transformers' shared code for the mask, the cache and the rotation's numbers (but not its checks of the file)."""
    path, name = frame.f_code.co_filename, frame.f_code.co_name
    if "/configuration_" in path or "/auto/" in path:
        return False
    return "/models/" in path or "/transformers_modules/" in path or path.endswith(("masking_utils.py", "cache_utils.py")) or path.endswith("modeling_rope_utils.py") and (name.startswith("_compute") or "update" in name)


class KeysRead:
    """The keys of the configuration that the maker's modelling code reads while the model is built and runs (its rotation, mask and cache helpers too), by the names that config.json uses."""

    def __init__(self, config):
        self.classes, self.seen = {type(c) for c in (config, config.get_text_config())}, set()

    def __enter__(self):
        self.real = {c: c.__dict__.get("__getattribute__") for c in self.classes}
        for c in self.classes:
            c.__getattribute__ = self.reader(c.__getattribute__)
        return self

    def __exit__(self, *_):
        for c, f in self.real.items():
            if f is None:
                del c.__getattribute__
            else:
                c.__getattribute__ = f

    def reader(self, plain):
        seen = self.seen

        def read(config, name):
            value = plain(config, name)
            if name[0] != "_" and not callable(value):
                name = plain(config, "attribute_map").get(name, name)
                if of_the_model(sys._getframe(1)):
                    seen.add(name)
                if isinstance(value, dict) and type(value) is not Asked:
                    return Asked(value, seen, name + ".")
            return value
        return read


class Asked(dict):
    """A dictionary inside the configuration (the rotation's numbers), with the same memory. What is written goes into the real one too: some classes complete their numbers there."""

    def __init__(self, values, seen, prefix):
        super().__init__(values)
        self.real, self.seen, self.prefix = values, seen, prefix

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self.real[key] = value

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def update(self, *args, **kwargs):
        for key, value in dict(*args, **kwargs).items():
            self[key] = value

    def pop(self, key, *default):
        self.real.pop(key, None)
        return super().pop(key, *default)

    def __deepcopy__(self, memo):   # transformers copies the configuration: the copy is an ordinary one again
        return copy.deepcopy(dict(self.items()), memo)

    def read(self, key, frame):
        if of_the_model(frame):
            self.seen.add(self.prefix + str(key))
        value = super().__getitem__(key)
        return Asked(value, self.seen, self.prefix + str(key) + ".") if type(value) is dict else value

    def __getitem__(self, key):
        return self.read(key, sys._getframe(1))

    def get(self, key, default=None):
        return self.read(key, sys._getframe(1)) if key in self else default


def load(path, dtype, attn, own_code=False):
    """(model, configuration, the attention code that was used). The plain code for the experts, because the default one (torch's grouped_mm) refuses double precision; the plain attention where the class has no other."""
    config = AutoConfig.from_pretrained(path, trust_remote_code=own_code)
    config._experts_implementation = "eager"
    for way in (attn, "sdpa" if attn == "eager" else "eager"):
        try:
            return AutoModelForCausalLM.from_pretrained(path, config=config, dtype=dtype, attn_implementation=way, trust_remote_code=own_code).eval(), config, way
        except ValueError as error:
            if "does not support" not in str(error):
                raise
            refused = error
    raise refused


def run(model, config, ids, out, level="full", rows=None):
    """Write the records and the logits of one whole pass; returns the logits, the parameters of each module and the parts of the first layer in the order in which they are entered. Level "layers" (real weights: a full trace
    of a wide layer is gigabytes): only what comes out of each layer. `rows`: hidden states that enter in place of the tokens (a cut that goes on from another one)."""
    os.makedirs(out, exist_ok=True)
    x = {"input_ids": torch.tensor([ids])} if rows is None else {"inputs_embeds": rows}
    handles, info, first, order = [], {}, "%s.0." % layer_list(model, config), []
    with open(os.path.join(out, "ref.bin"), "wb") as f, torch.no_grad():
        recorder = Recorder(f)

        def before(name, cls, args, kwargs):
            recorder.stack.append(name)
            if name.startswith(first) and name[len(first):] not in order:
                order.append(name[len(first):])
            recorder.write({"kind": "module", "module": name, "class": cls, "way": "in"}, list(args) + [kwargs[k] for k in ("hidden_states",) if k in kwargs])

        def after(name, cls, value):
            recorder.write({"kind": "module", "module": name, "class": cls, "way": "out"}, value)
            recorder.stack.pop()
        kept = {"%s.%d" % (layer_list(model, config), i) for i in range(config.get_text_config().num_hidden_layers)} if level == "layers" else None
        for name, m in model.named_modules():
            if name:
                cls = type(m).__name__
                if kept is None or name in kept:
                    handles.append(m.register_forward_pre_hook(lambda m, args, kwargs, name=name, cls=cls: before(name, cls, args, kwargs), with_kwargs=True))
                    handles.append(m.register_forward_hook(lambda m, args, value, name=name, cls=cls: after(name, cls, value)))
                own = [n for n, _ in m.named_parameters(recurse=False)]
                if own:
                    info[name] = {"class": cls, "parameters": own}
        with recorder if kept is None else contextlib.nullcontext():
            logits = model(**x, use_cache=False).logits[0].to(torch.float64).numpy()
    for h in handles:
        h.remove()
    logits.tofile(os.path.join(out, "ref.logits.f64"))
    return logits, info, order


def difference(a, b):
    """{"nmse", "worst_token"}: the error of all the tokens, and of the worst one."""
    rows = ((a - b) ** 2).sum(1) / np.maximum((b ** 2).sum(1), 1e-300)
    return {"nmse": nmse(a, b), "worst_token": float(rows.max())}


@contextlib.contextmanager
def turned(model):
    """The frequencies of the positions as an engine may have them. ggml's code for processors makes each one from the one before, times a ratio in 32 bits: the ratio and the product are each off by 2**-24 of their size at most,
    so number i is off by i * 2**-23 at most; one step more is for the product with the position. Here each one is off by all of it, in the same direction."""
    kept = [(b, b.clone()) for name, b in model.named_buffers() if "inv_freq" in name and "original" not in name and b.dim() == 1 and b.is_floating_point()]
    try:
        for b, was in kept:
            b.copy_(was * (1 + torch.arange(1, len(was) + 1, dtype=torch.float64) * 2.0 ** -23))
        yield len(kept)
    finally:
        for b, was in kept:
            b.copy_(was)


def checks(model, ids, logits, first, rows=None, angles=False):
    """The maker's cache against its whole pass, its angles as an engine may have them, and its 32 bits against its 64 bits (last, because the model is changed)."""
    x, said = torch.tensor([ids]), {}
    if rows is not None:
        with torch.no_grad():
            return {"rounding": difference(model.to(torch.float32)(inputs_embeds=rows.to(torch.float32), use_cache=False).logits[0].to(torch.float64).numpy(), logits)}
    with torch.no_grad():
        try:
            out = model(x[:, :first], use_cache=True)
            rows = [out.logits[0]]
            for i in range(first, len(ids)):
                out = model(x[:, i:i + 1], past_key_values=out.past_key_values, use_cache=True)
                rows.append(out.logits[0])
            said["cache"] = difference(torch.cat(rows).to(torch.float64).numpy(), logits)
        except (ValueError, IndexError, RuntimeError, AttributeError, TypeError) as error:
            said["cache_stopped"] = "%s: %s" % (type(error).__name__, str(error)[:200])
        if angles:
            with turned(model) as some:
                said["angles"] = difference(model(x, use_cache=False).logits[0].to(torch.float64).numpy(), logits) if some else {"nmse": 0.0, "worst_token": 0.0}
        if any(p.dtype == torch.float64 for p in model.parameters()):   # some classes keep single parameters in 32 bits
            said["rounding"] = difference(model.to(torch.float32)(x, use_cache=False).logits[0].to(torch.float64).numpy(), logits)
    return said


def reference(path, ids, out, dtype="f64", attn="eager", check=True, first=0, level="full", embd=None, own_code=False, angles=False):
    """Everything above for one model; returns what is written to ref.json."""
    started = time.time()
    with KeysRead(AutoConfig.from_pretrained(path, trust_remote_code=own_code)) as keys:
        model, config, attn = load(path, {"f64": torch.float64, "f32": torch.float32}[dtype], attn, own_code)
        with torch.no_grad():   # once with the cache and nothing recorded: some keys are read only here
            model(torch.tensor([ids[:4]]), use_cache=True)
    rows = torch.from_numpy(np.fromfile(embd, np.float32).reshape(1, len(ids), -1)).to(next(model.parameters()).dtype) if embd else None
    logits, info, order = run(model, config, ids, out, level, rows)
    said = checks(model, ids, logits, first or max(1, len(ids) // 2), rows, angles) if check else {}
    said = {"class": type(model).__name__, "layers": layer_list(model, config), "n_layer": config.get_text_config().num_hidden_layers, "modules": info, "order": order, "config_read": sorted(keys.seen), "config_names": dict(getattr(config.get_text_config(), "attribute_map", {})), "dtype": dtype, "attn": attn, "tokens": len(ids),
            "seconds": round(time.time() - started, 2), "peak_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, **said}
    with open(os.path.join(out, "ref.json"), "w", encoding="utf-8") as f:
        json.dump(said, f, indent=1)
    return said


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"); p.add_argument("--ids", required=True); p.add_argument("--out", required=True)
    p.add_argument("--dtype", default="f64"); p.add_argument("--attn", default="eager"); p.add_argument("--check", action="store_true"); p.add_argument("--first", type=int, default=0); p.add_argument("--level", default="full"); p.add_argument("--embd")
    a = p.parse_args()
    ids = [int(x) for x in open(a.ids).read().split()]
    r = reference(a.model, ids, a.out, a.dtype, a.attn, a.check, a.first, a.level, a.embd)
    print("reference: %s %s %s, %d tokens, %.1f s, %d MiB, %s" % (r["class"], r["dtype"], r["attn"], r["tokens"], r["seconds"], r["peak_mib"], {k: r[k] for k in ("cache", "cache_stopped", "rounding") if k in r}))


if __name__ == "__main__":
    main()

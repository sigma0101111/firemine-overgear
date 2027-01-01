"""A tiny model with random weights from an architecture's configuration: the same kinds of layers, small sizes, every number of the configuration that is a default moved off its default.

    python tiny.py --model-type afmoe | --config DIR_WITH_config.json  --out DIR [--seed 1] [--gain 1.0] [--as-is] [--set KEY=JSON ...]

Two models are wanted. With --as-is only the sizes change and every other number is the maker's: this one must pass. Without it the usual numbers are moved: a failure of this one alone says that a number is written in the
code of the engine or of the converter (or in the maker's own code) and is right only for the usual value.

Nothing here knows an architecture: the rules are about the names of the configuration's keys. What a rule does not know is left as it is and listed ("kept").
"""
import argparse
import copy
import json
import math
import os
import shutil
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM

# Sizes. H, HEADS and HEAD_DIM do not multiply to H on purpose: an engine that takes n_embd / n_head for the head size is wrong on the models that say otherwise, and only a tiny model that says otherwise shows it.
H, HEADS, HEAD_DIM, FF, MOE_FF, VOCAB = 64, 4, 24, 112, 40, 320
SIZES = {
    "hidden_size": H, "n_embd": H, "d_model": H, "embedding_size": H,
    "intermediate_size": FF, "n_inner": FF, "ffn_dim": FF, "dense_intermediate_size": FF, "prefix_dense_intermediate_size": FF,
    "moe_intermediate_size": MOE_FF, "shared_expert_intermediate_size": 56, "shared_intermediate_size": 56, "moe_shared_expert_intermediate_size": 56,
    "num_attention_heads": HEADS, "n_head": HEADS,
    "vocab_size": VOCAB, "padded_vocab_size": VOCAB,
    "num_experts": 8, "num_local_experts": 8, "n_routed_experts": 8, "moe_num_experts": 8,
    "sliding_window": 9, "max_position_embeddings": 4096,
    # state-space and linear-attention layers
    "mamba_n_heads": 8, "mamba_d_state": 16, "state_size": 16, "mamba_expand": 2, "mamba_n_groups": 1,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    # latent attention
    "q_lora_rank": 32, "kv_lora_rank": 24, "qk_rope_head_dim": 8, "qk_nope_head_dim": 16, "v_head_dim": 16,
}
# The model whose numbers are moved has other sizes too, where the class allows it: a size that is written in a table instead of read is right on the first model alone.
OTHER_SIZES = {**{k: 96 for k, v in SIZES.items() if v == H}, **{k: 120 for k, v in SIZES.items() if v == FF}, **{k: 72 for k, v in SIZES.items() if v == 56}, "moe_intermediate_size": 48, "num_attention_heads": 6, "n_head": 6,
               **{k: 12 for k in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")}, "sliding_window": 11}
OTHER_HEAD_DIM = 32
AT_MOST = {"num_experts_per_tok": 3, "num_experts_per_token": 3, "moe_top_k": 3, "num_shared_experts": 2, "n_shared_experts": 2}
GROUPS = 4   # groups of experts, when the maker has more than one: 8 experts, 2 in each, and the same share of the groups is chosen
KV_KEYS = ("num_key_value_heads", "n_kv_heads", "num_kv_heads")
HEADS_KEYS = ("num_attention_heads", "n_head")
LAYER_KEYS = ("num_hidden_layers", "n_layer", "num_layers", "n_layers")
# Numbers whose usual value is also the usual default of an engine: moved, so that an engine that does not read the key is wrong.
MOVED = {"rms_norm_eps": 3e-4, "layer_norm_eps": 3e-4, "layer_norm_epsilon": 3e-4, "norm_epsilon": 3e-4, "norm_eps": 3e-4, "rope_theta": 7000.0}
SCALES = ("multiplier", "scaling", "scale")   # keys that end so and hold 1.0 are moved to 1.25


def kinds(config, count):
    """What kind each layer is, as far as the configuration's per-layer lists and the usual dense/sparse keys tell."""
    def get(*names):
        return next((getattr(config, n) for n in names if getattr(config, n, None) is not None), None)
    lists = [v for v in config.to_dict().values() if isinstance(v, (list, tuple)) and len(v) == count]
    dense = get("num_dense_layers", "first_k_dense_replace", "moe_layer_start_index", "first_last_dense_layers") or 0
    step, only = get("decoder_sparse_step") or 1, get("mlp_only_layers") or []
    return [tuple(json.dumps(v[i]) for v in lists) + (i >= dense, (i + 1) % step == 0 and i not in only) for i in range(count)]


def layers_needed(config, count, most=12):
    """The first layers up to the one where every kind has come once and the first kind has come back, at least 2 and at most `most`."""
    all_kinds = kinds(config, count)
    seen = set()
    for i, kind in enumerate(all_kinds):
        seen.add(kind)
        if len(seen) == len(set(all_kinds)):
            return min(max(i + 2, 2), count, most)
    return min(count, most)


def shrink(config, move=True, other=False):
    """(the small configuration, what was changed, what was kept). `other`: with the sizes of the second model."""
    sizes, few_heads, head_dim = ({**SIZES, **OTHER_SIZES}, OTHER_SIZES["n_head"], OTHER_HEAD_DIM) if other else (SIZES, HEADS, HEAD_DIM)
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    small, changed, kept = copy.deepcopy(text), {}, {}
    if getattr(small, "quantization_config", None) is not None:   # the tiny weights are plain
        del small.quantization_config
    values = {k: v for k, v in text.to_dict().items() if not k.startswith("_")}
    names = {k for k in values} | {k for k in getattr(text, "attribute_map", {})}
    count = next(getattr(text, k) for k in LAYER_KEYS if getattr(text, k, None))
    few = layers_needed(text, count)
    heads = next((getattr(text, k) for k in HEADS_KEYS if getattr(text, k, None)), 1)

    def put(key, value):
        if getattr(small, key, None) != value:
            changed[key] = (values.get(key), value)
            setattr(small, key, value)
    for key, value in values.items():
        if key in LAYER_KEYS:
            put(key, few)
        elif isinstance(value, (list, tuple)) and len(value) == count:
            put(key, list(value)[:few])
        elif key in sizes and isinstance(value, int) and not isinstance(value, bool):
            put(key, sizes[key])
        elif key.endswith("token_id") and isinstance(value, int) and value >= VOCAB:
            put(key, {"pad": 0, "bos": 1, "eos": 2}.get(key.split("_")[0], 2))
        elif key == "eos_token_id" and isinstance(value, (list, tuple)):
            put(key, 2)
        elif key in AT_MOST and isinstance(value, int):
            put(key, min(value, AT_MOST[key]))
        elif key in ("n_group", "topk_group") and isinstance(value, int) and (values.get("n_group") or 1) > 1:
            put(key, GROUPS if key == "n_group" else max(1, round(GROUPS * value / values["n_group"])))
        elif key in KV_KEYS and isinstance(value, int):
            put(key, few_heads if value == heads else max(1, few_heads // 2) if value * 8 > heads else 1)
        elif key == "head_dim":   # a class that has the key and leaves it empty divides the hidden size
            put(key, head_dim)
        elif key == "mamba_d_head":
            put(key, 2 * sizes["hidden_size"] // sizes["mamba_n_heads"])
        elif key in MOVED and isinstance(value, float) and move:
            put(key, MOVED[key])
        elif key.endswith(SCALES) and value == 1.0 and not isinstance(value, bool) and move:
            put(key, 1.25)
        elif key in ("rope_parameters", "rope_scaling") and isinstance(value, dict):
            put(key, moved_rope(value, move, head_dim))
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and not key.endswith(("token_id", "_dropout", "initializer_range", "loss_coef")):
            kept[key] = value
    return small, changed, kept, few, names


def moved_rope(rope, move=True, head_dim=HEAD_DIM):
    """Other numbers for the rotation: another base, a short original context for the long-text rules (so that a short text goes beyond it), and the sections of a three-part rotation cut to the small head."""
    rope = copy.deepcopy(rope)
    for part in ([rope] if not any(isinstance(v, dict) for v in rope.values()) else [v for v in rope.values() if isinstance(v, dict)]):
        if "rope_theta" in part and move:
            part["rope_theta"] = 7000.0 if part["rope_theta"] == 10000.0 else part["rope_theta"] / 7.0
        if "original_max_position_embeddings" in part:
            part["original_max_position_embeddings"] = 32
        if "mrope_section" in part:
            pairs = int(head_dim * part.get("partial_rotary_factor", 1.0)) // 2
            part["mrope_section"] = [pairs - 2 * (pairs // 3), pairs // 3, pairs // 3]
        if part.get("rope_type") == "yarn":
            part.setdefault("factor", 4.0)
    return rope


FILES_OF_TEXT = ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt")
NOT_COMPARED = ("architectures", "dtype", "torch_dtype", "transformers_version", "auto_map", "_name_or_path", "quantization_config", "attn_implementation")


def makers_file(config_dir, out, small, few, move, own_code):
    """The maker's own config.json with nothing but the small numbers changed: transformers saves some keys under other names (the base of the rotation, the numeric type), leaves out those that its class does not know, and may
    write the class's name in another way; the converter must read here what it will read in the real file. It is read back: when it does not give the same small model, the file that transformers wrote stays (returns why)."""
    with open(os.path.join(config_dir, "config.json"), encoding="utf-8") as f:
        original = json.load(f)
    if any(isinstance(original.get(k), dict) for k in ("text_config", "llm_config", "language_config")):
        return "the maker's file holds more than a text model"
    values = small.to_dict()
    count = next((original[k] for k in LAYER_KEYS if k in original), None)
    rope, written = values.get("rope_parameters") or {}, {}
    for key, value in original.items():
        if key in ("quantization_config", "auto_map") and not (own_code and key == "auto_map"):
            continue   # the tiny weights are plain, and the class is the official one
        if key == "rope_theta":
            value = rope.get("rope_theta", values.get("rope_theta", value))
        elif key in ("rope_scaling", "rope_parameters") and isinstance(value, dict):
            value = moved_rope(value, move, getattr(small, "head_dim", None) or HEAD_DIM)
        elif isinstance(value, list) and len(value) == count:
            value = value[:few]
        elif key not in NOT_COMPARED:
            value = values.get(getattr(small, "attribute_map", {}).get(key, key), values.get(key, value))
        written[key] = value
    path = os.path.join(out, "config.json")
    with open(path, encoding="utf-8") as f:
        saved = f.read()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(written, f, indent=1)
    again = AutoConfig.from_pretrained(out, trust_remote_code=own_code).to_dict()
    differ = sorted(k for k in values if k not in NOT_COMPARED and json.dumps(values[k], default=str, sort_keys=True) != json.dumps(again.get(k), default=str, sort_keys=True))
    if differ:
        with open(path, "w", encoding="utf-8") as f:
            f.write(saved)
        return "read back, the maker's file gives other values for " + ", ".join("%s (%s, wanted %s)" % (k, again.get(k), values[k]) for k in differ[:6])
    return "the maker's own, with the small numbers"


def weights(model, seed, gain):
    """Random weights that let every part of the network matter: a matrix keeps the size of what goes through it (standard deviation gain / sqrt(inputs)), and a parameter that the class starts at one value gets values
    that differ (ones become 0.5 to 1.5, zeros get a deviation of 0.1), because a norm of ones or a bias of zeros hides that it was left out or exchanged with another."""
    generator = torch.Generator().manual_seed(seed)
    done = {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.numel() == 0:
                continue
            flat = p.min() == p.max()
            if p.ndim >= 2 and "embed" in name:
                p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype)); done[name] = "normal 1"
            elif p.ndim >= 2 and min(p.shape) > 1 or p.ndim == 3:
                p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * gain / math.sqrt(p.shape[-1])); done[name] = "normal gain/sqrt(%d)" % p.shape[-1]
            elif flat and p.max() == 0:
                p.copy_(torch.randn(p.shape, generator=generator, dtype=p.dtype) * 0.1); done[name] = "zeros: normal 0.1"
            elif flat:
                p.copy_(p * (0.5 + torch.rand(p.shape, generator=generator, dtype=p.dtype))); done[name] = "constant: times 0.5 to 1.5"
            else:
                p.copy_(p * (0.8 + 0.4 * torch.rand(p.shape, generator=generator, dtype=p.dtype))); done[name] = "the class's own, times 0.8 to 1.2"
        # what the checkpoint holds without being trained (the bias of the experts' choice) starts at zero, where nobody sees whether it is added to the scores, to the probabilities or not at all
        saved = model.state_dict()
        for name, b in model.named_buffers():
            if name in saved and b.is_floating_point() and b.numel() > 1 and b.abs().max() == 0:
                b.copy_(torch.randn(b.shape, generator=generator, dtype=b.dtype) * 0.5); done[name] = "saved buffer of zeros: normal 0.5"
        model.tie_weights()
    return done


def tokenizer(out):
    """A tokenizer of the small vocabulary, for the converters that open the file even when they are told to write no vocabulary: the 256 bytes, then special tokens."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    letters = sorted(pre_tokenizers.ByteLevel.alphabet())
    special = ["<|%s|>" % n for n in ["pad", "bos", "eos"] + ["extra%d" % i for i in range(VOCAB - len(letters) - 3)]]
    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(special[:3] + letters + special[3:])}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    PreTrainedTokenizerFast(tokenizer_object=t, pad_token=special[0], bos_token=special[1], eos_token=special[2], additional_special_tokens=special[3:]).save_pretrained(out)


def make(out, model_type=None, config_dir=None, seed=1, gain=1.0, sets=None, own_init=False, own_code=False, move=True):
    """Write the tiny model to `out`; returns the report (tiny.json). `sets`: keys set by hand; "file:KEY" only in the config.json that the converter reads (transformers renames some values when it saves)."""
    sets = sets or {}
    config = AutoConfig.from_pretrained(config_dir, trust_remote_code=own_code) if config_dir else AutoConfig.for_model(model_type)

    def small_one(other):
        """What `shrink` gives, with the keys that are set by hand."""
        small, changed, kept, few, _ = shrink(config, move, other)
        for key, value in sets.items():
            if not key.startswith("file:"):
                setattr(small, key, value)
            changed[key] = ("set by hand", value)
        return type(small).from_dict({k: v for k, v in small.to_dict().items() if k != "transformers_version"}), changed, kept, few

    def built(small):
        """(the model, None), or (the model or None, why the class refuses these sizes: some do it only when they run)"""
        model = None
        torch.manual_seed(seed)
        try:
            if own_code:   # the class in the maker's folder: its files are copied beside the tiny model, so that the reference finds them
                from transformers.dynamic_module_utils import get_class_from_dynamic_module
                cls = get_class_from_dynamic_module(config.auto_map["AutoModelForCausalLM"], config_dir)
                cls.register_for_auto_class("AutoModelForCausalLM")
                type(small).register_for_auto_class("AutoConfig")
                model = cls._from_config(small, dtype=torch.float32).eval()
            else:
                model = AutoModelForCausalLM.from_config(small, dtype=torch.float32).eval()
            with torch.no_grad():
                model(torch.tensor([[3, 4, 5, 6]]))
        except Exception as error:
            return model, error
        return model, None
    for other in (True, False) if move else (False,):   # a class that refuses the other sizes gets those of the first model
        try:
            small, changed, kept, few = small_one(other)
        except Exception:
            if not other:
                raise
            continue
        hidden, heads, head_dim = (OTHER_SIZES["hidden_size"], OTHER_SIZES["n_head"], OTHER_HEAD_DIM) if other else (H, HEADS, HEAD_DIM)
        model, refused = built(small)
        if refused and getattr(small, "head_dim", None) == head_dim and "head_dim" not in sets:   # some classes (Helium) have an output matrix that fits no other head size than the hidden size over the heads
            again, still = built(type(small).from_dict(dict(small.to_dict(), head_dim=hidden // heads)))
            if still is None:
                changed["head_dim"] = ("%d is refused: %s: %s" % (head_dim, type(refused).__name__, str(refused)[:200]), hidden // heads)
                model, refused = again, None
        if refused is None:
            break
    if model is None:
        raise refused
    how = {} if own_init else weights(model, seed, gain)
    model.config.architectures = [type(model).__name__]
    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    tokenizer(out)
    file = "as transformers writes it"
    if config_dir:
        file = makers_file(config_dir, out, model.config, few, move, own_code)
        for name in FILES_OF_TEXT:   # some converters open the maker's tokenizer even when they are told to write no vocabulary
            if os.path.exists(os.path.join(config_dir, name)):
                shutil.copy(os.path.join(config_dir, name), os.path.join(out, name))
    path = os.path.join(out, "config.json")
    written = dict(json.load(open(path)), **{k[5:]: v for k, v in sets.items() if k.startswith("file:")})
    with open(path, "w", encoding="utf-8") as f:
        json.dump(written, f, indent=1)
    report = {"class": type(model).__name__, "layers": few, "parameters": sum(p.numel() for p in model.parameters()), "transformers": transformers.__version__, "config_file": file, "changed": changed, "kept": kept, "weights": how}
    with open(os.path.join(out, "tiny.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1, default=str)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-type"); p.add_argument("--config"); p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1); p.add_argument("--gain", type=float, default=1.0); p.add_argument("--set", action="append", default=[])
    p.add_argument("--own-init", action="store_true", help="the class's own random weights (deviation 0.02): the model that hides mistakes")
    p.add_argument("--as-is", action="store_true", help="only the sizes are changed")
    a = p.parse_args()
    r = make(a.out, a.model_type, a.config, a.seed, a.gain, {k: json.loads(v) for k, v in (x.split("=", 1) for x in a.set)}, a.own_init, move=not a.as_is)
    print("%s: %d layers, %d parameters, transformers %s -> %s" % (r["class"], r["layers"], r["parameters"], r["transformers"], a.out))
    print("kept as they are:", r["kept"])


if __name__ == "__main__":
    sys.exit(main())

"""The judge's steps on a tiny model, one command each. `overgear.archjudge` runs every one of them in a box of its own and imports nothing of this folder:

    python judge.py prepare SOURCE OUT [--own-code]                           the maker's side, once: two tiny random models of the architecture in SOURCE/config.json, and what the maker's program gives for them
    python judge.py convert LLAMA_CHECKOUT MODEL OUT.gguf [--fm-table TABLE]  one tiny model through the converter under test
    python judge.py compare MODEL ENGINE_DIR FILE.gguf RESULT.json --pass NAME:UBATCH:FIRST:CHUNK:LEVEL ...
                                                                              the engine's numbers against the maker's: the verdict, and when it is no, where they part

Between `convert` and `compare` stands the engine's step: judge_tool on the GGUF and the token ids, in a box that holds nothing of the maker's side and nothing of this folder.
Exit code 0: the step did its work (`compare`: also when the numbers are wrong; RESULT.json has the verdict). 3: it stopped, and why stands after the word "stopped: ", the last thing that it says.

The files of this folder, in the order of use:
    exact_cpu.sh       once for a build: the processors' library with GELU computed (ggml's table is an error of its own)
    judge_tool.cpp     once for a build: the engine's side (its first lines say how it is compiled)
    judge.py           the steps: tiny.py (the random model), reference.py (the maker's side), convert.py (the converter under test), compare.py (verdict and place). records.py is their file format
    cut.py             a small model with the maker's real weights, for the same judge (its steps on it: reference(level="layers"), convert, engine, compare)
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np

import compare

# the two tiny models: name, seed, whether the usual numbers are moved off their defaults (tiny.py says why there are two). One table must be right on both
MODELS = (("asis", 1, False), ("moved", 2, True))


def engine(tool, model, ids, out, passes, library=None, extra=None, threads=2, timeout=120, more=()):
    """Run the engine's side; returns None or why it stopped."""
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        os.unlink(os.path.join(out, f))
    env = dict(os.environ, GGML_NO_BACKTRACE="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="-1", GGML_VK_VISIBLE_DEVICES="", **(extra or {}))
    if library:
        env["LD_LIBRARY_PATH"] = library
    command = [tool, "--model", model, "--ids", ids, "--out", out, "--threads", str(threads)] + [x for p in passes for x in ("--pass", p)] + list(more)
    try:
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "no answer in %d s" % timeout
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write(done.stderr)
    if done.returncode:
        said = [x for x in done.stderr.splitlines() if x.strip()]
        why = [x for x in said if "GGML_ASSERT" in x or "error" in x.lower() or "missing" in x or "failed" in x or "unknown" in x]
        return "exit code %d: %s" % (done.returncode, " | ".join((why or said)[:3])[:500])


# keys that change no number of an answer: training, bookkeeping, what the program chooses
NO_MATTER = ("dropout", "initializer", "use_cache", "output_", "return_dict", "loss", "attn_implementation", "dtype", "token_id", "tie_word_embeddings", "chunk_size_feed_forward", "pretraining_tp", "router_jitter", "aux_loss",
             "max_position_embeddings", "problem_type", "num_labels", "architectures", "auto_map", "model_type", "is_encoder_decoder", "is_decoder", "cross_attention", "num_logits_to_keep", "mamba_kernels", "mambapy", "transformers_version", "_name_or_path")


def flat(config, prefix=""):
    """{"a.b": value} of a configuration, lists as they are."""
    found = {}
    for key, value in config.items():
        found.update(flat(value, prefix + key + ".") if isinstance(value, dict) else {prefix + key: value})
    return found


def unread_by_reference(model):
    """{key: value} of config.json that the reference never reads. The reference can be wrong too: transformers 5.26 leaves the partial rotation of LFM3 out, which the maker's own code and llama.cpp have. Such a key is a question
    about the reference, and must be answered before the judge's word counts."""
    config = json.load(open(os.path.join(model, "config.json")))
    text = next((config[k] for k in ("text_config", "llm_config", "language_config") if isinstance(config.get(k), dict)), config)
    said = json.load(open(os.path.join(model, "ref", "ref.json")))
    read, names = set(said["config_read"]), said["config_names"]
    last = {k.split(".")[-1] for k in read}   # rope_theta stands alone in some files and inside rope_parameters in others

    def is_read(key):
        return names.get(key, key) in read or key.replace("rope_scaling.", "rope_parameters.") in read or "." not in key and key in last
    return {k: v for k, v in flat(text).items() if not is_read(k) and not any(n in k for n in NO_MATTER) and v not in (None, [], {})}


def ignored_keys(model, keys_file):
    """{key: value} of config.json: what the maker's code reads and the converter does not (`keys_file`: what convert.py wrote down)."""
    config = json.load(open(os.path.join(model, "config.json")))
    maker = json.load(open(os.path.join(model, "ref", "ref.json")))["config_read"]
    converter = set(json.load(open(keys_file)))

    def value(key):
        for part in key.split("."):
            for place in (config, *[config[k] for k in ("text_config", "llm_config", "language_config") if isinstance(config.get(k), dict)]):
                if isinstance(place, dict) and part in place:
                    found = place[part]
                    break
            else:
                return None
            if "." not in key:
                return found
            key = key.split(".", 1)[1]
            return found.get(key) if isinstance(found, dict) else None
    return {k: value(k) for k in maker if k not in converter and not any(n in k for n in NO_MATTER) and value(k) is not None}


def prepare(out, ids_file, model_type=None, config_dir=None, sets=None, own_init=False, seed=1, gain=1.0, own_code=False, move=True):
    """The maker's side of one tiny model: the model and what the maker's code gives. A random model whose own rounding is too large is made again with calmer weights."""
    import reference
    import tiny
    ids = [int(x) for x in open(ids_file).read().split()]
    while True:
        made = tiny.make(out, model_type, config_dir, seed=seed, gain=gain, sets=sets, own_init=own_init, own_code=own_code, move=move)
        ref = reference.reference(out, ids, os.path.join(out, "ref"), own_code=own_code)
        if ref["rounding"]["nmse"] <= compare.MOST or own_init or gain < 0.2:
            return dict({k: made[k] for k in ("class", "layers", "parameters", "config_file")}, gain=gain, rounding=ref["rounding"]["nmse"], cache=ref.get("cache", ref.get("cache_stopped")), peak_mib=ref["peak_mib"])
        gain /= 2


def random_ids(path, count, vocabulary=320, seed=5):
    generator = random.Random(seed)
    with open(path, "w") as f:
        f.write(" ".join(str(generator.randrange(3, vocabulary)) for _ in range(count)))


def official_agrees(model, ids_file):
    """Whether transformers' own class for the same model_type gives the numbers of the maker's program on the same weights, within the judge's limit. A class that refuses them, or stops, does not."""
    import reference
    import torch
    said = json.load(open(os.path.join(model, "ref", "ref.json")))
    want = np.fromfile(os.path.join(model, "ref", "ref.logits.f64"), np.float64).reshape(said["tokens"], -1)
    try:
        official, _, _ = reference.load(model, torch.float64, "eager")
        with torch.no_grad():
            got = official(torch.tensor([[int(x) for x in open(ids_file).read().split()]]), use_cache=False).logits[0].to(torch.float64).numpy()
    except Exception:
        return False
    return got.shape == want.shape and compare.nmse(got, want) <= compare.TIMES * max(compare.LEAST, said["rounding"]["nmse"])


def both(source, out, own_code=False):
    """The maker's side for the two tiny models, in OUT/<name> (the model, with the maker's numbers in its folder `ref`) and OUT/ids.txt. Returns what the record of it says; `digest` is over what the judge compares with:
    the configuration, the weights and the logits. `agree`: what transformers' own class says beside the maker's program, None when it has none for that model_type."""
    ids = os.path.join(out, "ids.txt")
    random_ids(ids, 64)
    said = {"agree": None, "models": {}}
    for name, seed, move in MODELS:
        folder = os.path.join(out, name)
        made, digest = prepare(folder, ids, config_dir=source, seed=seed, own_code=own_code, move=move), hashlib.sha256()
        for file in ("config.json", "model.safetensors", os.path.join("ref", "ref.logits.f64")):
            with open(os.path.join(folder, file), "rb") as f:
                digest.update(f.read())
        said["models"][name] = {"rounding": made["rounding"], "layers": made["layers"], "digest": digest.hexdigest()}
    asis = os.path.join(out, MODELS[0][0])
    ref = json.load(open(os.path.join(asis, "ref", "ref.json")))
    if own_code:
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as official
        if json.load(open(os.path.join(asis, "config.json")))["model_type"] in official:
            said["agree"] = official_agrees(asis, ids)
    return dict(said, order=ref["order"], **{"class": ref["class"]})


def verdict(model, engine_dir, gguf, passes):
    """What the engine's numbers are worth. {"passed": True, False or None (there is nothing to judge), "step", "layer", "point", "message", "error", "limit", "unread", "ignored", "closer"}; `closer`: the passes to run once
    more, with every tensor recorded, when the whole text in one batch is right and a pass in pieces is wrong: only then the place can be named. The verdict stands without them."""
    files, ref_dir = [os.path.splitext(gguf)[0] + end for end in (".names.json", ".keys.json")], os.path.join(model, "ref")
    said = {"step": "comparison", "layer": None, "point": None, "error": None, "limit": None, "unread": {}, "ignored": {}, "closer": None}
    # an engine that ends well and leaves a pass out has not passed it: every pass must be there, and its records when it has some
    lacks = [name for name, *_, level in (p.split(":")[:5] for p in passes) if not all(os.path.isfile(os.path.join(engine_dir, name + end)) for end in (".logits.f32", *([".bin"] if level != "none" else [])))]
    if lacks or not passes:
        return dict(said, step="engine", passed=None, message="it ended without the numbers of " + (", ".join(lacks) or "any pass"))
    result = compare.judge(ref_dir, engine_dir, files[0])
    said["limit"] = result["limit"]
    if result["passed"] is None:
        return dict(said, passed=None, message=result["message"])
    # one token has a limit of its own: its error is counted in the measure of the other one, so that what passes is under the limit and what does not is above it
    errors = [max(x["nmse"], x["worst_token"] * result["limit"] / result["token_limit"]) for e in result["passes"].values() for x in (e, *e.get("layers", [])) if "nmse" in x]
    said.update(error=min(max(errors), sys.float_info.max) if errors else None, layer=result["layer"], point=result["point"])   # JSON has no infinity
    message = result.get("message", "every number is right")
    if not result["passed"] and result["passes"]["whole"]["passed"]:
        closer = [":".join("full" if at == 4 and word == "layers" else word for at, word in enumerate(p.split(":"))) for p in passes]
        said["closer"] = closer if closer != list(passes) else None
    said["ignored"], said["unread"] = ignored_keys(model, files[1]), unread_by_reference(model)
    if not result["passed"] and said["ignored"]:
        message += "\nKeys of config.json that the maker's code reads and the converter never does: " + ", ".join("%s = %s" % (k, json.dumps(v)) for k, v in sorted(said["ignored"].items()))
    if said["unread"]:
        message += "\nKeys of config.json that the REFERENCE never reads (is the reference right?): " + ", ".join("%s = %s" % (k, json.dumps(v)) for k, v in sorted(said["unread"].items()))
    return dict(said, passed=result["passed"], message=message)


def write(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)
    s = steps.add_parser("prepare"); s.add_argument("source"); s.add_argument("out")
    s.add_argument("--own-code", action="store_true", help="the class is Python code in the maker's folder: only inside a box, and only after the user said yes")
    s = steps.add_parser("convert"); s.add_argument("checkout"); s.add_argument("model"); s.add_argument("out"); s.add_argument("--fm-table")
    s = steps.add_parser("compare"); s.add_argument("model"); s.add_argument("engine"); s.add_argument("gguf"); s.add_argument("result"); s.add_argument("--pass", action="append", default=[], dest="passes")
    a, quiet = p.parse_args(), io.StringIO()
    try:
        with contextlib.redirect_stdout(quiet), contextlib.redirect_stderr(quiet):
            if a.step == "prepare":
                write(os.path.join(a.out, "prepared.json"), both(a.source, a.out, a.own_code))
            elif a.step == "convert":
                import convert
                convert.convert(a.checkout, a.model, a.out, table=a.fm_table)
            else:
                write(a.result, verdict(a.model, a.engine, a.gguf, a.passes))
    except (Exception, SystemExit) as error:   # the maker's class may refuse any configuration, and the converter under test may stop in any way: that is the answer
        said = [x for x in quiet.getvalue().splitlines() if x.strip()]
        print("\n".join([*said[-60:], traceback.format_exc()]))
        print("stopped: %s: %s" % (type(error).__name__, str(error)[:3000]) + (" (%s)" % said[-1][:300] if said and isinstance(error, SystemExit) else ""))
        return 3


if __name__ == "__main__":
    sys.exit(main())

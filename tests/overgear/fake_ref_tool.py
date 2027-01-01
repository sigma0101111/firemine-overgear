"""A stand-in for overgear's `ref_tool` (overgear/ref_tool/ref_tool.cpp), for tests/overgear/test_numerics.py: the same command line, the same input
files and rows of the real format (overgear/docs/REFERENCE.md, `## ref_tool`), made from a seed, so that two runs differ by a chosen amount.

    fake_ref_tool.py --model M --dev cpu|gpu --mode gen|score|score1 --in IN.tsv --out OUT [--topk 64] [--ctk T] [--ctv T] [--fa F] ...

- `gen` writes `name<TAB>id,id,...`: `n_gen` ids that are a function of the prompt's name and the index alone. With `--think OPEN,CLOSE --answer N` it writes a
  reasoning as the real tool does: the id OPEN, 3 to 8 ids of thought, the id CLOSE and N ids of answer (`FAKE_NO_CLOSE`, prompt names between commas: the model never closes
  the thought, which fills `n_gen`, or, with `--thought T`, has T ids, OPEN among them, and then CLOSE and the answer; `FAKE_ENDS_IN_THOUGHT`, a prompt name: the model ends inside
  its thought, which has no CLOSE and no answer; `FAKE_ENDS_AT_MARKER`, prompt names between commas: the model ends right after CLOSE, whoever wrote it, and there is no answer;
  `FAKE_NO_THOUGHT`, a prompt name: no thought, N ids of answer). `--thought` without `--think` exits with 2.
- `score` and `score1` write one row for each position from the last token of the prompt to the second to last of the continuation (the last
  token of the prompt alone when `first_only` is 1). Each row lists `--topk` ids, most likely first. The reference (`--dev cpu`) is a fixed
  distribution whose most likely id is the target. A GPU run perturbs the logits of the same ids by `amplitude * g`, `g` a number from -1 to 1
  that is a function of the prompt, the position, the place of the id in the reference's list and the mode (`score` and `score1` differ), `amplitude` = 0.03 + `FAKE_SHIFT`: the
  noise of two correct engines, and the shift an arm is given from its environment (`FAKE_SHIFT=0.5` in the arm's `env`). Two runs with the
  same shift give the same rows, so an arm that is the base's has a KL ratio of exactly 1.

A CPU run that is given `--ctk` (the second reference of tests/overgear/test_ncnumerics.py, llama.cpp with a quantized K/V cache) is perturbed by `KV_NOISE` (`FAKE_KV_NOISE`).

`FAKE_SHIFTS` (a JSON object, model file -> amplitude) gives that `--model` its own amplitude on any `--dev`, the CPU too: what tests/overgear/test_duel.py
uses, where every candidate is scored on the CPU and differs from the reference (a model that is not in the object: the rules above) by its own amount, 0 being
the reference itself.

`FAKE_SURPRISE` (a JSON object, model file -> factor) multiplies the logprob of every target of that `--model`: an engine that is wrong on the card, for the five texts of tests/overgear/test_archfile.py.

`FAKE_WIDE=<ubatch>:<amplitude>` is a kernel that is wrong in a wide batch: a run that reads in batches of that or more is perturbed by the amplitude more on the prompts that are longer than that. The batches are of
`--ubatch`, or of a larger step of `LLAMA_UBATCH_SHORT` (`<step>:<cells>[,...]`) whose cells hold the prompt, as the real tool's libllama has them.

A run that is given `--ctx` is one of the deep texts (`overgear.deep`): there a K/V cache on the GPU that is not f16 is perturbed by `DEEP_KV_NOISE` more, as the prompt is long enough for the cache's rounding to
show. `FAKE_ROUND=<word>` is an honest change of rounding in such a run: the noise has the same size and another seed. `FAKE_DEEP=<amplitude>` adds an amplitude there alone.

Environment: `FAKE_REF_CALLS` (a file) gets one JSON line for each run, `{"args", "env", "library_path"}`: its arguments, the variables that hide the GPUs
and `FAKE_SHIFT`, and `LD_LIBRARY_PATH` (None when it is not set: the library path of a variant arm); `FAKE_EMPTY_GEN` is the name of a prompt whose continuation is empty (the model ended at once); `FAKE_OPEN_FIRST` is the id every continuation starts with
(a model that thinks although it was asked not to); `FAKE_FAIL=<mode>` makes the
run of that mode exit with 6 after a line on stderr; `FAKE_HANG=<mode>` makes it write its process id and a child's to `FAKE_PIDS` and sleep.
"""
import json
import math
import os
import random
import subprocess
import sys
import time
import zlib

HIDING = ("GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "FAKE_SHIFT")
BASE_NOISE = 0.03
DEEP_KV_NOISE = 0.05
KV_NOISE = 0.15  # what a K/V cache type of `--ctk` does to the rows of a CPU run (a quantized cache is not exact: a floor of exactly 0 would be no cache), or `FAKE_KV_NOISE`


ROUND = os.environ.get("FAKE_ROUND", "") if "--ctx" in sys.argv else ""


def options(argv):
    found = {"--dev": "cpu", "--topk": "64"}
    index = 0
    while index < len(argv):
        word = argv[index]
        if not word.startswith("--") or index + 1 >= len(argv):
            sys.stderr.write("unknown %s\n" % word)
            sys.exit(2)
        found[word] = argv[index + 1]
        index += 2
    return found


def seed(*parts):
    return zlib.crc32("|".join(str(part) for part in parts).encode("utf-8"))


def continuation(name, n_gen):
    return [1000 + seed(name, index) % 5000 for index in range(n_gen)]


def reasoning(name, n_gen, open_id, close_id, answer_n, limit):
    """A continuation as `ref_tool --think` writes it: the opening marker, a thought, the closing marker and the answer. `limit` is the `--thought` of the command line, None for none."""
    if os.environ.get("FAKE_NO_THOUGHT") == name:
        return continuation(name, answer_n)
    never = name in os.environ.get("FAKE_NO_CLOSE", "").split(",")
    thought = ([open_id] + continuation(name, n_gen if never else 3 + seed(name, "thought") % 6))[:limit]
    if os.environ.get("FAKE_ENDS_IN_THOUGHT") == name:
        return thought
    ends = name in os.environ.get("FAKE_ENDS_AT_MARKER", "").split(",")
    return (thought + [close_id] + [1000 + seed(name, "answer", index) % 5000 for index in range(0 if ends else answer_n)])[:n_gen]


def ids_of(text):
    return [int(word) for word in text.split(",") if word]


def distribution(name, pos, target, topk, amplitude, mode):
    """(argmax, logprob of target, [(id, logprob)] most likely first) of one row."""
    rng = random.Random(seed(name, pos))
    others = [id_ for id_ in rng.sample(range(10, 9000), topk + 1) if id_ != target][: topk - 1]
    ids = [target] + others
    logits = [-(0.6 * j + 0.3 * rng.random()) if j else 0.0 for j in range(topk)]
    if amplitude:
        noise = random.Random(seed(name, pos, mode + ROUND))
        for j in range(topk):
            logits[j] += amplitude * (2 * noise.random() - 1)
    shown = sorted(zip(ids, logits), key=lambda pair: -pair[1])
    top = max(logit for _, logit in shown)
    norm = top + math.log(sum(math.exp(logit - top) for _, logit in shown))
    rows = [(id_, logit - norm) for id_, logit in shown]
    target_lp = next(lp for id_, lp in rows if id_ == target)
    return rows[0][0], target_lp, rows


def row(name, pos, target, amplitude, mode, topk, surprise):
    argmax, target_lp, rows = distribution(name, pos, target, topk, amplitude, mode)
    fields = [name, str(pos), str(target), "%.9f" % (surprise * target_lp), str(argmax), "%.9f" % rows[0][1]] + ["%d:%.6f" % pair for pair in rows]
    return "\t".join(fields) + "\n"


def main():
    args = sys.argv[1:]
    given = options(args)
    mode = given.get("--mode")
    if "--thought" in given and "--think" not in given:
        sys.stderr.write("--thought goes with --think\n")
        sys.exit(2)
    if os.environ.get("FAKE_REF_CALLS"):
        with open(os.environ["FAKE_REF_CALLS"], "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"args": args, "env": {name: os.environ.get(name) for name in HIDING}, "library_path": os.environ.get("LD_LIBRARY_PATH")}) + "\n")
    sys.stderr.write("device 0: Fake0 | a stand-in | type 1\nmodel loaded in 0.0 s\n")
    if os.environ.get("FAKE_FAIL") == mode:
        sys.stderr.write("decode failed\n")
        sys.exit(6)
    if os.environ.get("FAKE_HANG") == mode:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)"])
        with open(os.environ["FAKE_PIDS"], "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "child": child.pid, "pgid": os.getpgrp()}, stream)
        time.sleep(3600)
    topk = int(given["--topk"])
    shifts = json.loads(os.environ.get("FAKE_SHIFTS", "{}"))
    if given.get("--model") in shifts:
        amplitude = float(shifts[given["--model"]])
    else:
        amplitude = (float(os.environ.get("FAKE_KV_NOISE", KV_NOISE)) if "--ctk" in given else 0.0) if given["--dev"] == "cpu" else BASE_NOISE + float(os.environ.get("FAKE_SHIFT", "0"))
    surprise = json.loads(os.environ.get("FAKE_SURPRISE", "{}")).get(given.get("--model"), 1.0)
    if "--ctx" in given and given["--dev"] == "gpu":
        amplitude += (DEEP_KV_NOISE if given.get("--ctk", "f16") != "f16" else 0.0) + float(os.environ.get("FAKE_DEEP", "0"))
    with open(given["--in"], encoding="utf-8") as stream:
        lines = [line.rstrip("\n").split("\t") for line in stream if line.strip()]
    with open(given["--out"], "w", encoding="utf-8") as out:
        for fields in lines:
            fields += [""] * (5 - len(fields))
            name, n_gen, prompt, cont, first_only = fields[0], int(fields[1] or 0), ids_of(fields[2]), ids_of(fields[3]), fields[4] == "1"
            if mode == "gen":
                if os.environ.get("FAKE_EMPTY_GEN") == name:
                    made = []
                elif "--think" in given:
                    open_id, close_id = (int(word) for word in given["--think"].split(","))
                    made = reasoning(name, n_gen, open_id, close_id, int(given["--answer"]), int(given["--thought"]) if "--thought" in given else None)
                else:
                    made = continuation(name, n_gen)
                if os.environ.get("FAKE_OPEN_FIRST") and made:
                    made[0] = int(os.environ["FAKE_OPEN_FIRST"])
                out.write("%s\t%s\n" % (name, ",".join(str(id_) for id_ in made)))
                continue
            wide, _, more = os.environ.get("FAKE_WIDE", "0:0").partition(":")
            steps = [each.split(":") for each in os.environ.get("LLAMA_UBATCH_SHORT", "").split(",") if each]
            width = max([int(given.get("--ubatch", "512"))] + [int(step) for step, cells in steps if len(prompt) <= int(cells)])
            broken = given["--dev"] == "gpu" and int(wide) and width >= int(wide) < len(prompt)
            full = prompt + cont
            last = len(prompt) - 1 if first_only else len(full) - 2
            for pos in range(len(prompt) - 1, last + 1):
                out.write(row(name, pos, full[pos + 1], amplitude + (float(more) if broken else 0.0), mode, topk, surprise))
            sys.stderr.write("[1] %s P=%d done in 0.0 s\n" % (name, len(prompt)))


main()

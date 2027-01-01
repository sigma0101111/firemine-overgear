"""Back-to-back A/B of strata-inkling --bench (first used 2026-11-24 for the Q8H patch; this is the version with deep prompts and
per-side environments of 2026-11-25).

    python3 abbench.py KIND OUT.json --old OLD_BINARY [--new NEW_BINARY] [--model-file GGUF]

KIND: decode (prompt 512, gen 2048) | prefill4096 | prefill8192 | prefill32768 (prompt N, gen 32) | deepNNNN (prompt NNNN, gen 256:
decode after a long prompt, for example deep16384).
Order per KIND: old, new, new, old, old, new; one warm-up run of the new binary first; 5 s between runs. Each run is
`BINARY --bench --native GGUF --gpu 0 <prompt and gen arguments> $AB_EXTRA`, so the model is loaded for every run. With the file in
the page cache a KIND takes about 3.5 minutes for decode, 1 to 1.5 for prefill4096 and prefill8192, 2 for deep16384 and 3 for
prefill32768 (2026-11-25, RX 7900 XTX). Prints one line per run and the medians / spread / worst run per binary and measure;
writes every run to OUT.json.

Environment, all optional: AB_OLD and AB_NEW (the binaries, when --old / --new are left out; --new then defaults to the
repository's build-strata/src/inkling2/strata-inkling), INKLING_GGUF (the model; else the repository's models/ file),
AB_EXTRA (more engine arguments for both sides, one string, for example "--draft off --max-context 262144 --kv fp8"),
AB_OLD_ENV and AB_NEW_ENV (VAR=value pairs set for one side only, for example "STRATA_INK_Q8_0_DENSE=0").
Run it under the GPU lock with the card idle (README.md, "Conditions for every run")."""
import argparse
import json
import os
import re
import statistics
import subprocess
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("kind", help="decode, prefill4096, prefill8192, prefill32768 or deepNNNN")
ap.add_argument("out", help="the result JSON (every run's prefill and decode tok/s)")
ap.add_argument("--old", default=os.environ.get("AB_OLD"), help="the old binary (default: $AB_OLD; required)")
ap.add_argument("--new", default=os.environ.get("AB_NEW", os.path.join(REPO, "build-strata/src/inkling2/strata-inkling")),
                help="the new binary (default: $AB_NEW, else the repository's build-strata/src/inkling2/strata-inkling)")
ap.add_argument("--model-file", default=os.environ.get("INKLING_GGUF", os.path.join(
    REPO, "models/Inkling-2-Mini-heretic-GGUF/Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf")),
                help="the GGUF (default: $INKLING_GGUF, else the repository's models/Inkling-2-Mini-heretic-GGUF/"
                     "Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf)")
cli = ap.parse_args()
if not cli.old:
    ap.error("--old is required (or AB_OLD)")
OLD, NEW, MODEL = cli.old, cli.new, cli.model_file
kind = cli.kind
out = cli.out
extra = os.environ.get("AB_EXTRA", "").split()
if kind == "decode":
    args = ["--prompt-len", "512", "--gen", "2048"]
elif kind.startswith("deep"):   # decode after a long prompt: deepNNNN = prompt NNNN, 256 tokens
    args = ["--prompt-len", kind[4:], "--gen", "256"]
else:
    args = ["--prompt-len", kind.replace("prefill", ""), "--gen", "32"]
order = [("old", OLD), ("new", NEW), ("new", NEW), ("old", OLD), ("old", OLD), ("new", NEW)]

pat = re.compile(r"prefill=([\d.]+) ppts \(([\d.]+)s\) \| decode=([\d.]+) tps agg")


ENV_OLD = dict(kv.split("=", 1) for kv in os.environ.get("AB_OLD_ENV", "").split() if "=" in kv)
ENV_NEW = dict(kv.split("=", 1) for kv in os.environ.get("AB_NEW_ENV", "").split() if "=" in kv)


def run(exe, env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    p = subprocess.run([exe, "--bench", "--native", MODEL, "--gpu", "0"] + args + extra, capture_output=True, text=True, env=env)
    m = pat.search(p.stdout + p.stderr)
    if not m:
        raise RuntimeError("no bench line:\n" + (p.stdout + p.stderr)[-2000:])
    return float(m.group(1)), float(m.group(3)), p.stdout + p.stderr


run(NEW, ENV_NEW)  # warm-up (page cache, GPU clocks)
res = {"old": [], "new": []}
for who, exe in order:
    time.sleep(5)
    pf, dc, log = run(exe, ENV_OLD if who == "old" else ENV_NEW)
    res[who].append({"prefill": pf, "decode": dc})
    print("%s %s prefill %.1f tok/s decode %.1f tok/s" % (kind, who, pf, dc), flush=True)
json.dump(res, open(out, "w"), indent=1)
for who in ("old", "new"):
    for key in ("prefill", "decode"):
        v = [r[key] for r in res[who]]
        print("%s %-3s %-7s median %.1f min %.1f max %.1f spread %.1f%% worst %.1f" % (kind, who, key, statistics.median(v), min(v), max(v), 100 * (max(v) - min(v)) / statistics.median(v), min(v)))

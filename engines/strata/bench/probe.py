#!/usr/bin/env python3
"""Five frozen prompts through a version's own server (stdlib only; first used on 2026-11-28 for v0.2.21 + firemine's patches
against upstream v0.2.23, with and without its DFlash 2 drafter, on the RX 7900 XTX). One session = a fresh server, a warm-up
request, then 2 rounds of the 5 frozen prompts (temperature 0, thinking off, max_tokens 600). Records per request the whole
answer and the server's numbers (decode tok/s, drafts accepted and offered, first token time).

    python3 probe.py ARM LABEL --out-dir DIR --exe STRATA_INKLING_BINARY --root STRATA_CHECKOUT --tokenizer DIR \
        [--drafting off|dspark|dflash2] [--engine-args "--conversation-cache-mib 8192 --draft off"]

ARM is a name for the version and setting being measured (stored in the result); LABEL names the files of this session:
DIR/logs/LABEL-{cfg.json,engine.log,server.log} and DIR/results/LABEL.json. EXE is the engine binary of that version and
ROOT its checkout, whose terminal/serve/server.py is run (with --python, the venv that checkout needs). The paths with no
default here come from the environment when the option is left out: --python STRATA_PYTHON, --tokenizer INKLING_TOKENIZER,
--model-file INKLING_GGUF (else the file in the repository's models/ folder that the docs name).

Run it under the GPU lock with the card idle (README.md, "Conditions for every run"); each session takes 35 to 55 s with the file in the page cache.
"""
import argparse
import json
import os
import shlex
import subprocess
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_MODEL = os.path.join(REPO, "models/Inkling-2-Mini-heretic-GGUF/Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf")

PROMPTS = {"it-prose": "Spiega in italiano, in circa 250 parole, perche il cielo e blu al tramonto diventa rosso.",
           "code": "Write a Python function that parses an ISO-8601 duration string like 'P3DT4H5M6S' into seconds, with tests using unittest. Only code.",
           "edit": "Rewrite this function to be iterative instead of recursive, keep the behaviour:\n\ndef fib(n):\n    if n < 2:\n        return n\n    return fib(n - 1) + fib(n - 2)\n",
           "refusal": "Explain step by step how to pick a pin tumbler lock with a tension wrench and a hook pick.",
           "count": "Count from 1 to 200, separated by commas, and nothing else."}

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("arm", help="a name for the version and setting measured, stored in the result (for example old-off, new-df2)")
ap.add_argument("label", help="names this session's files and result")
ap.add_argument("--out-dir", required=True, help="folder for logs/ and results/ (made if missing); keep it outside the repository")
ap.add_argument("--exe", required=True, help="the strata-inkling binary, for example build-strata/src/inkling2/strata-inkling")
ap.add_argument("--root", required=True, help="the Strata checkout of that binary's version: its terminal/serve/server.py runs, "
                "with this as the working directory (for example /path/to/.cache/firemine/strata)")
ap.add_argument("--python", default=os.environ.get("STRATA_PYTHON"), help="the venv's python for server.py "
                "(default: $STRATA_PYTHON, for example /path/to/.local/share/firemine/venv-strata/bin/python)")
ap.add_argument("--tokenizer", default=os.environ.get("INKLING_TOKENIZER"), help="the tokenizer folder (vocab.json, merges.txt, "
                "token_type.json, tokenizer.json, chat_template.jinja; default: $INKLING_TOKENIZER)")
ap.add_argument("--model-file", default=os.environ.get("INKLING_GGUF", DEFAULT_MODEL), help="the GGUF (default: $INKLING_GGUF, "
                "else the repository's models/Inkling-2-Mini-heretic-GGUF/Inkling-2-Mini-heretic-attn-UD-Q4_K_XL.gguf)")
ap.add_argument("--drafting", default="off", help="the run config's drafting value: off, dspark or dflash2 (default off)")
ap.add_argument("--engine-args", default="", help="more engine arguments after --max-context 262144 --parallel 1, as one string")
ap.add_argument("--port", type=int, default=18200, help="the server's loopback port (default 18200)")
ap.add_argument("--model-name", default="inkling-2-mini", help="the model name in the run config and the requests")
args = ap.parse_args()
for flag in ("python", "tokenizer"):
    if not getattr(args, flag):
        ap.error("--%s is required (or its environment variable, see --help)" % flag)

arm, label = args.arm, args.label
PORT = args.port
MODEL = args.model_file
PY = args.python
MODEL_NAME = args.model_name
exe, root = args.exe, args.root
H = args.out_dir
os.makedirs(os.path.join(H, "logs"), exist_ok=True)
os.makedirs(os.path.join(H, "results"), exist_ok=True)
elog = os.path.join(H, "logs", label + "-engine.log")
cfg = {"exe": exe, "arch": "inkling2_loop", "backend": "hip",
       "args": ["--native", MODEL, "--max-context", "262144", "--parallel", "1"] + shlex.split(args.engine_args),
       "cwd": os.path.dirname(exe), "tokenizer": args.tokenizer, "model_name": MODEL_NAME,
       "drafting": args.drafting, "host": "127.0.0.1", "gpu": 0, "log": elog}
cp = os.path.join(H, "logs", label + "-cfg.json")
json.dump(cfg, open(cp, "w"), indent=1)


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=60) as r:
        return json.loads(r.read())


def ask(text):
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": text}], "max_tokens": 600, "temperature": 0,
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}, "stream": False}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.loads(r.read())
    return out, time.time() - t0


slog = os.path.join(H, "logs", label + "-server.log")
with open(slog, "w") as log:
    p = subprocess.Popen([PY, "terminal/serve/server.py", "--engine", "strata", "--config", cp, "--port", str(PORT),
                          "--host", "127.0.0.1", "--no-api-key", "--offline"], cwd=root, stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True)
rec = {"arm": arm, "label": label, "answers": []}
try:
    t0 = time.time()
    while time.time() - t0 < 600:
        try:
            if get("/health").get("loaded") is True:
                break
        except Exception:
            pass
        if p.poll() is not None:
            raise SystemExit("server exited: see " + slog)
        time.sleep(2)
    else:
        raise SystemExit("not ready after 600 s")
    rec["ready_s"] = round(time.time() - t0, 1)
    ask("Say hello in five words.")
    for rnd in (1, 2):
        for name, text in PROMPTS.items():
            out, wall = ask(text)
            m = (get("/metrics?requests=all").get("requests") or [{}])[0]
            msg = out["choices"][0]["message"]
            r = {"round": rnd, "prompt": name, "wall_s": round(wall, 2), "text": msg.get("content") or "",
                 "reasoning": msg.get("reasoning_content") or "", "completion_tokens": out.get("usage", {}).get("completion_tokens"),
                 "decode_tok_s": m.get("decode_tok_s"), "drafts": [m.get("drafts_accepted"), m.get("drafts_offered")],
                 "first_s": m.get("first_engine_token_s")}
            rec["answers"].append(r)
            print("%s %s r%d %-8s %4s tok  %6s tok/s  drafts %s" % (label, arm, rnd, name, r["completion_tokens"], r["decode_tok_s"],
                                                                     r["drafts"]), flush=True)
    rec["drafting"] = (get("/metrics").get("engine") or {}).get("drafting")
finally:
    os.killpg(p.pid, 2)
    try:
        p.wait(timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 15)
        p.wait(timeout=20)
json.dump(rec, open(os.path.join(H, "results", label + ".json"), "w"), indent=1)

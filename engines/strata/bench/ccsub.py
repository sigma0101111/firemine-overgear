#!/usr/bin/env python3
"""One real Claude Code run on the launcher's Inkling, with or without subagents (stdlib + firemine's own helpers).

    python3 ccsub.py ARM LABEL OUT_DIR --src SRC_DIR [--proxy-url URL] [--engine-url URL] [--model NAME] [--context N]

ARM is `sub` (the prompt asks for two subagents) or `nosub` (the flag firemine passes today, --disallowedTools=Agent,Workflow, and
the prompt asks for the list directly). LABEL names the run: OUT_DIR/LABEL.json (the record) and OUT_DIR/run-LABEL (its working copy;
a label can be used once per OUT_DIR). SRC_DIR is a small git repository that holds a copy of the launcher's firemine/ package, the code
base the two questions are about; each run works in a fresh copy of it, with the launcher's environment and light-session flags.

The launcher must be running (`scripts/firemine serve`, its proxy at --proxy-url) with Inkling loaded, and Claude Code (`claude`) on
PATH. Records: wall time, the engine requests of the run (GET /metrics?requests=all of the engine at --engine-url, the new ids), the
tools Claude Code called, and its final answer. 2026-11-28: nosub 154.0 s, sub 1,121.9 s (timeout 2400 s).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("arm", choices=("sub", "nosub"), help="sub: the prompt asks for two subagents; nosub: they are disallowed")
ap.add_argument("label", help="names the run's record and working copy")
ap.add_argument("out", help="the folder for the record and the working copy (made if missing; outside the repository)")
ap.add_argument("--src", required=True, help="a git repository holding a copy of the firemine/ package (README.md shows how "
                "to make one); copied afresh for each run")
ap.add_argument("--proxy-url", default="http://127.0.0.1:8080", help="the launcher's address, where Claude Code connects "
                "(default http://127.0.0.1:8080)")
ap.add_argument("--engine-url", default="http://127.0.0.1:18150", help="the Inkling engine's own server, whose /metrics lists "
                "its requests (the launcher's strata_inkling.port_base, default http://127.0.0.1:18150)")
ap.add_argument("--model", default="inkling-2-mini-heretic-attn-ud-q4-k-xl-cabbe4", help="the model name the launcher serves")
ap.add_argument("--context", type=int, default=262144, help="the context Claude Code is told (default 262144)")
args = ap.parse_args()

sys.path.insert(0, REPO)
from firemine import opencode  # noqa: E402

arm, label, out = args.arm, args.label, args.out
MODEL = args.model
QUESTIONS = ("Answer two questions about this code base. (1) Where does the launcher decide which engine runs a registered "
             "model? (2) Where are engine processes started and stopped? ")
PROMPT = QUESTIONS + ("Launch two subagents in parallel, one per question, then combine their findings into " if arm == "sub"
                      else "Give ") + "a list of file:line references with one sentence each."


def requests():
    with urllib.request.urlopen(args.engine_url.rstrip("/") + "/metrics?requests=all", timeout=30) as r:
        return json.load(r).get("requests") or []


claude = shutil.which("claude")
if not claude:
    sys.exit("error: claude (Claude Code) is not on PATH")
os.makedirs(out, exist_ok=True)
work = os.path.join(out, "run-" + label)
shutil.copytree(args.src, work)
env = opencode.claude_code_process_environment(args.proxy_url, MODEL, "firemine", args.context,
                                              {k: v for k, v in os.environ.items()
                                               if not (k.startswith("CLAUDE_CODE_") or k == "CLAUDECODE")})
flags = list(opencode.LIGHT_SESSION) + ([] if arm == "sub" else list(opencode.NO_SUBAGENTS))
argv = [claude, *flags, "--dangerously-skip-permissions", "-p", PROMPT, "--output-format", "stream-json",
        "--verbose", "--max-turns", "60"]
seen = {r["id"] for r in requests()}
t0 = time.time()
p = subprocess.run(argv, cwd=work, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=2400)
wall = time.time() - t0
events = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
tools = []
for ev in events:
    for part in ((ev.get("message") or {}).get("content") or []) if ev.get("type") == "assistant" else []:
        if isinstance(part, dict) and part.get("type") == "tool_use":
            tools.append(part.get("name"))
result = next((ev for ev in events if ev.get("type") == "result"), {})
new = [r for r in reversed(requests()) if r["id"] not in seen]
rec = {"arm": arm, "label": label, "wall_s": round(wall, 1), "exit": p.returncode, "tools": tools,
       "num_turns": result.get("num_turns"), "result": result.get("result"),
       "requests": [{k: r.get(k) for k in ("prompt_tokens", "reused", "first_engine_token_s", "output_tokens", "duration_s")}
                    for r in new]}
json.dump(rec, open(os.path.join(out, label + ".json"), "w"), indent=1)
reads = sum((r["prompt_tokens"] or 0) - (r["reused"] or 0) for r in rec["requests"])
print("%s %s wall %.1f s, %d requests, %d prompt tokens read, tools %s" % (label, arm, wall, len(new), reads,
                                                                             {t: tools.count(t) for t in set(tools)}))
print("result:", (rec["result"] or "")[:600].replace("\n", " | "))

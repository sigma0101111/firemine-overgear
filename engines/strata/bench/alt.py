#!/usr/bin/env python3
"""Two conversations on one strata-inkling server (stdlib only): A from prompts.json's convs A (30,001-token prefix) and B
from B1 (25,001). Each turn sends the whole conversation so far plus the next material and question (as a chat client
does), temperature 0, thinking off, max_tokens 200, one request at a time.

    python3 alt.py --prompts PROMPTS.json --arm alt --seq ABABABAB --out OUT/new-alt.json
    python3 alt.py --prompts PROMPTS.json --arm alone-A --seq AAAA --out OUT/new-alone-A.json

PROMPTS.json is the file slots/prep_prompts.py writes (the Claude-Code-like load's texts). A server must already be
running on --port (alt_arm.sh starts a fresh one per arm and calls this script). See README.md, "alt.py and alt_arm.sh".

Every record keeps the whole answer (content and reasoning) and the server's own numbers for the request (GET
/metrics?requests=all: prompt_tokens, reused, first_engine_token_s, prompt_ms, decode_tok_s), joined by response id.
"""
import argparse
import http.client
import json
import pathlib
import time

ap = argparse.ArgumentParser(description="Two conversations alternating on one strata-inkling server (see the module docstring).")
ap.add_argument("--prompts", required=True, type=pathlib.Path, help="prompts.json made by slots/prep_prompts.py, "
                "for example /path/to/work/prompts.json")
ap.add_argument("--arm", required=True, help="a label, stored in the result")
ap.add_argument("--seq", required=True, help="the order of the turns, e.g. ABABABAB; a lowercase letter sends that "
                "conversation's last request again exactly (its answer replaces the last one)")
ap.add_argument("--out", required=True, type=pathlib.Path, help="the result JSON (records, the server's numbers, the conversation cache card)")
ap.add_argument("--port", type=int, default=18350, help="the server's loopback port")
ap.add_argument("--model", default="inkling-2-mini-heretic-attn-ud-q4-k-xl-cabbe4", help="the model name sent in each request")
ap.add_argument("--thinking", action="store_true", help="thinking on (max_tokens 600); the history keeps the answers only")
args = ap.parse_args()
P = json.loads(args.prompts.read_text())
QS = P["questions"]
NAMES = {"A": "A", "B": "B1"}


def get_json(path):
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
    c.request("GET", path)
    body = c.getresponse().read()
    c.close()
    return json.loads(body)


def post(messages, max_tokens):
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": args.thinking}}
    t0 = time.monotonic()
    first = None
    text, reason, rid, usage, finish = [], [], None, None, None
    c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=3600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise SystemExit("HTTP %d %s" % (r.status, r.read()[:400]))
    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        ev = json.loads(data)
        rid = rid or ev.get("id")
        usage = ev.get("usage") or usage
        for ch in ev.get("choices") or []:
            d = ch.get("delta") or {}
            finish = ch.get("finish_reason") or finish
            a, b = d.get("content") or "", d.get("reasoning_content") or ""
            if a or b:
                first = first or time.monotonic()
                (text if a else reason).append(a or b)
    c.close()
    return {"id": rid, "text": "".join(text), "reasoning": "".join(reason), "finish": finish,
            "prompt_tokens": (usage or {}).get("prompt_tokens"), "completion_tokens": (usage or {}).get("completion_tokens"),
            "ttft_client_s": round(first - t0, 3) if first else None, "wall_s": round(time.monotonic() - t0, 3)}


class Conv:
    def __init__(self, key):
        self.key, self.d = key, P["convs"][NAMES[key]]
        self.msgs = [{"role": "system", "content": self.d["system"]}]
        self.turn = 0

    def say(self):
        if self.turn == 0:
            user = "Here is material from a code base.\n\n" + self.d["prefix"] + "\n\n" + QS[0]
        else:
            user = "Additional material:\n\n" + self.d["follows"][self.turn - 1] + "\n\n" + QS[self.turn % len(QS)]
        self.msgs.append({"role": "user", "content": user})
        self.turn += 1
        rec = post(self.msgs, 600 if args.thinking else 200)
        self.msgs.append({"role": "assistant", "content": rec["text"]})
        return rec

    def again(self):
        self.msgs.pop()
        rec = post(self.msgs, 600 if args.thinking else 200)
        self.msgs.append({"role": "assistant", "content": rec["text"]})
        return rec


convs = {k: Conv(k) for k in set(args.seq.upper())}
records = []
t_arm = time.monotonic()
for k in args.seq:
    conv = convs[k.upper()]
    rec = conv.again() if k.islower() else conv.say()
    rec.update(conv=k.upper(), turn=conv.turn, again=k.islower())
    newest = (get_json("/metrics?requests=all").get("requests") or [{}])[0]   # one request at a time: the newest is ours
    rec["server_id"] = newest.get("id")
    records.append(rec)
    print("%s%d prompt %s ttft %s wall %s out %s" % (k, rec["turn"], rec["prompt_tokens"], rec["ttft_client_s"],
                                                     rec["wall_s"], rec["completion_tokens"]), flush=True)
wall = round(time.monotonic() - t_arm, 2)
server = {r["id"]: r for r in get_json("/metrics?requests=all").get("requests") or []}
keys = ("reused", "first_engine_token_s", "prompt_ms", "decode_ms", "decode_tok_s", "output_tokens")
for rec in records:
    s = server.get(rec["server_id"]) or {}
    rec["server"] = {k: s.get(k) for k in keys}
cache = get_json("/metrics").get("conversation_cache")
args.out.write_text(json.dumps({"arm": args.arm, "seq": args.seq, "wall_s": wall, "records": records,
                                "conversation_cache": cache}, indent=1))
for rec in records:
    s = rec["server"]
    print("%s%d reused %s/%s first %s s decode %s tok/s" % (rec["conv"], rec["turn"], s["reused"], rec["prompt_tokens"],
                                                           s["first_engine_token_s"], s["decode_tok_s"]))
print("wall %.1f s" % wall)

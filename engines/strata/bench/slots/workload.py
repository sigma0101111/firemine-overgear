#!/usr/bin/env python3
"""Claude-Code-like workload against the upstream server (stdlib only).  One arm = one fresh server, N cycles:

  1. A turn (max_tokens 200)
  2. concurrently: B 3 turns, C 3 turns (each turn: previous answer + ~300 new tokens, max_tokens 200),
     two side requests (~500-token prompt, max_tokens 40) at 5 s and 20 s after the block starts
  3. A's next turn (A's prefix + its answer + ~500 new tokens)

Cycle 1 uses B1/C1 and cycle 2 B2/C2 (fresh subagents with their own prefixes, as Claude Code spawns them); A goes on in both cycles.
Thinking is off per request (chat_template_kwargs enable_thinking false), temperature 0, stream true.  Every request is joined by its
response id with the server's own record (GET /metrics?requests=all: prompt_tokens, reused, first_engine_token_s, decode_tok_s).

    python3 workload.py --prompts PROMPTS.json --arm p1-a --out OUT/p1-a.json [--cycles 2] [--url http://127.0.0.1:18350]

PROMPTS.json is what prep_prompts.py writes. A server must already be running on --url (slots_arm.sh starts a fresh one per arm
and calls this script). See README.md, "slots/prep_prompts.py, slots/workload.py and slots/slots_arm.sh".
"""
import argparse
import http.client
import json
import pathlib
import threading
import time
import urllib.parse

ap = argparse.ArgumentParser(description="The Claude-Code-like slot load against one upstream server (see the module docstring).")
ap.add_argument("--prompts", required=True, type=pathlib.Path, help="prompts.json made by prep_prompts.py")
ap.add_argument("--arm", required=True, help="a label, stored in the result")
ap.add_argument("--out", required=True, type=pathlib.Path, help="the result JSON (every request, the slot samples, the server's numbers)")
ap.add_argument("--cycles", type=int, default=2, help="cycles of the load (default 2)")
ap.add_argument("--url", default="http://127.0.0.1:18350", help="the server (default http://127.0.0.1:18350)")
ap.add_argument("--model", default="inkling-2-mini-heretic-attn-ud-q4-k-xl-cabbe4", help="the model name sent in each request")
ap.add_argument("--timeout", type=float, default=3600, help="seconds a request may take")
ap.add_argument("--sample-slots", type=float, default=1.0, help="seconds between /metrics slot samples (0: none)")
args = ap.parse_args()
P = json.loads(args.prompts.read_text())
QS = P["questions"]
U = urllib.parse.urlsplit(args.url)

T0 = time.monotonic()
RECORDS = []
LOCK = threading.Lock()


def now():
    return time.monotonic() - T0


def get_json(path, timeout=30):
    c = http.client.HTTPConnection(U.hostname, U.port, timeout=timeout)
    c.request("GET", path)
    r = c.getresponse()
    body = r.read()
    c.close()
    return json.loads(body)


def post_stream(messages, max_tokens, meta):
    """One streamed chat request; returns the answer text and appends the record."""
    body = {"model": args.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}}
    rec = dict(meta, arm=args.arm, t_send=round(now(), 3), t_send_wall=time.time())
    t0 = time.monotonic()
    t_first = t_last = None
    pieces, reason, usage, rid, finish, err, timings = [], [], None, None, None, None, None
    chunks = 0
    try:
        c = http.client.HTTPConnection(U.hostname, U.port, timeout=args.timeout)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            err = "HTTP %d %s" % (r.status, r.read()[:300])
        else:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                rid = rid or ev.get("id")
                if ev.get("usage"):
                    usage = ev["usage"]
                if ev.get("timings"):
                    timings = ev["timings"]
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    a, b = d.get("content") or "", d.get("reasoning_content") or ""
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]
                    if a or b:
                        t = time.monotonic()
                        t_first = t_first or t
                        t_last = t
                        chunks += 1
                        (pieces if a else reason).append(a or b)
        c.close()
    except Exception as e:                                   # noqa: BLE001 - recorded, the run goes on
        err = "%s: %s" % (type(e).__name__, e)
    t1 = time.monotonic()
    n = (usage or {}).get("completion_tokens") or chunks
    tm = timings or {}
    rec.update(id=rid, error=err, finish=finish, prompt_tokens=(usage or {}).get("prompt_tokens"), completion_tokens=n,
               reused=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"), prompt_read=tm.get("prompt_n"),
               prompt_ms=tm.get("prompt_ms"), decode_tok_s=tm.get("predicted_per_second"), decode_ms=tm.get("predicted_ms"),
               ttft_client_s=round(t_first - t0, 3) if t_first else None,
               decode_tok_s_client=round((n - 1) / (t_last - t_first), 1) if t_first and t_last and t_last > t_first and n > 1 else None,
               wall_s=round(t1 - t0, 3), t_end=round(now(), 3), text="".join(pieces), reasoning="".join(reason))
    with LOCK:
        RECORDS.append(rec)
    print("[%7.1f] %-4s %-9s turn %s prompt %s out %s ttft %s dec %s %s" % (
        rec["t_end"], rec["conv"], rec["kind"], rec["turn"], rec["prompt_tokens"], n, rec["ttft_client_s"],
        rec["decode_tok_s_client"], err or ""), flush=True)
    return rec["text"]


class Conv:
    def __init__(self, name):
        d = P["convs"][name]
        self.name, self.d, self.k = name, d, 0
        self.msgs = [{"role": "system", "content": d["system"]}]
        self.turn = 0

    def say(self, kind, max_tokens=200, new=None):
        """One turn: the first one sends the prefix, the next ones the answer so far plus `new` (a follow-up text)."""
        if self.turn == 0:
            user = "Here is material from a code base.\n\n" + self.d["prefix"] + "\n\n" + QS[0]
        else:
            user = new + "\n\n" + QS[self.turn % len(QS)]
        self.msgs.append({"role": "user", "content": user})
        self.turn += 1
        ans = post_stream(self.msgs, max_tokens, {"conv": self.name, "turn": self.turn, "kind": kind})
        self.msgs.append({"role": "assistant", "content": ans})
        return ans


def follow(conv, i):
    return "Additional material:\n\n" + conv.d["follows"][i]


def subagent(name, kinds_note="sub"):
    c = Conv(name)
    c.say("sub")                                             # turn 1: the cold prefix
    c.say("sub", new=follow(c, 0))
    c.say("sub", new=follow(c, 1))


def side(i):
    s = P["sides"][i]
    msgs = [{"role": "system", "content": s["system"]}, {"role": "user", "content": s["user"]}]
    post_stream(msgs, 40, {"conv": "S%d" % i, "turn": 1, "kind": "side"})


def sampler(stop):
    samples = []
    while not stop.is_set():
        try:
            m = get_json("/metrics", timeout=10)
            lv = m.get("live", {})
            samples.append({"t": round(now(), 2), "running": lv.get("running"), "waiting": lv.get("waiting"),
                            "admitting": lv.get("admitting"), "outside_slots": lv.get("outside_slots"), "slots": lv.get("slots")})
        except Exception as e:                               # noqa: BLE001
            samples.append({"t": round(now(), 2), "error": str(e)})
        stop.wait(args.sample_slots)
    return samples


samples_box = []
stop = threading.Event()
if args.sample_slots > 0:
    th = threading.Thread(target=lambda: samples_box.append(sampler(stop)), daemon=True)
    th.start()

A = Conv("A")
cycle_marks = []
arm_t0 = now()
for cyc in range(args.cycles):
    cm = {"cycle": cyc + 1, "t_start": round(now(), 2)}
    A.say("A_first" if cyc == 0 else "A_cont", new=None if cyc == 0 else follow(A, cyc * 2 - 1))
    cm["t_block"] = round(now(), 2)
    names = ("B%d" % (cyc + 1), "C%d" % (cyc + 1))
    ths = [threading.Thread(target=subagent, args=(n,)) for n in names]
    for t in ths:
        t.start()
    tb = time.monotonic()

    def delayed(at, i):
        time.sleep(max(0.0, at - (time.monotonic() - tb)))
        side(i)
    sths = [threading.Thread(target=delayed, args=(at, cyc * 2 + j)) for j, at in enumerate((5.0, 20.0))]
    for t in sths:
        t.start()
    for t in ths + sths:
        t.join()
    cm["t_block_end"] = round(now(), 2)
    A.say("A_return", new=follow(A, cyc * 2))
    cm["t_end"] = round(now(), 2)
    cycle_marks.append(cm)
arm_wall = now() - arm_t0
stop.set()
time.sleep(0.2)

# join with the server's own records: /metrics ids are not the response ids, so match on (prompt tokens, output tokens) and the nearest start time
srv = []
try:
    m = get_json("/metrics?requests=all", timeout=60)
    srv = list(m.get("requests", []))
    final_slots = m.get("live", {}).get("slots")
except Exception as e:                                       # noqa: BLE001
    final_slots = "metrics error: %s" % e
unmatched = list(srv)
for rec in sorted(RECORDS, key=lambda r: r["t_send_wall"]):
    cands = [s for s in unmatched if s.get("prompt_total") == rec["prompt_tokens"] and s.get("output_tokens") == rec["completion_tokens"]
             and s.get("time", 0) >= rec["t_send_wall"] - 1.0]
    s = min(cands, key=lambda s: s["time"] - rec["t_send_wall"]) if cands else {}
    if s:
        unmatched.remove(s)
    rec["srv_prompt_tokens"] = s.get("prompt_tokens")
    rec["srv_reused"] = s.get("reused")
    rec["srv_first_engine_token_s"] = s.get("first_engine_token_s")
    rec["srv_decode_tok_s"] = s.get("decode_tok_s")
    rec["srv_prompt_ms"] = s.get("prompt_ms")
    rec["srv_decode_ms"] = s.get("decode_ms")
    rec["srv_finish"] = s.get("finish")
    rec["srv_duration_s"] = s.get("duration_s")
    rec["srv_start_minus_send_s"] = round(s["time"] - rec["t_send_wall"], 3) if s else None
    rec["joined"] = bool(s)
RECORDS.sort(key=lambda r: r["t_send"])
out = {"arm": args.arm, "wall_s": round(arm_wall, 2), "cycles": cycle_marks, "records": RECORDS,
       "slot_samples": samples_box[0] if samples_box else [], "final_slots": final_slots,
       "server_records_seen": len(srv), "server_unmatched": len(unmatched)}
args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False))
print("ARM %s wall %.1f s, %d requests, %d joined with /metrics" % (args.arm, arm_wall, len(RECORDS), sum(r["joined"] for r in RECORDS)))

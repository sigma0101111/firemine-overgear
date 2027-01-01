#!/usr/bin/env bash
# prova-temperatura.sh: do the sampling settings of a request reach the model, does a temperature take a session out of a repetition, and what
# does it cost in speed? It asks a running launcher (`/v1/messages`) for two conversations with several settings and prints a table.
#
#   scripts/lab/prova-temperatura.sh MODEL_ID                       with a made-up session that repeats one tool call
#   scripts/lab/prova-temperatura.sh MODEL_ID --transcript FILE     with a real one: Claude Code's .jsonl, cut after its fourth identical call
#   --url URL          the launcher (default http://127.0.0.1:8080)      --seconds N   when it stops asking (default 570)
#   --locked           the caller holds the GPU lock already
#
# It holds the GPU lock (docs/agent-guide.md section 6) and gives up at once when another job has it. The launcher starts the model when it is not the
# one that runs, so the engine in use may be replaced. It ends within ten minutes: rounds of every setting, until the time is over; a request that does not
# fit is left out and the table says how many answers each row has.
#
# How to read it. "aperta" is a story's beginning, where many words are possible: with a temperature its answers must differ (distinct > 1), or the settings are
# lost on the way. "ripetizione" is the session: "same call" counts the answers that make the repeated call again. top_p 0.95 leaves one candidate wherever the first token has 95 %, so
# in a repetition it can give the greedy answer whatever the seed is; the maker's settings are temperature 1, top_p 1, min_p 0.005. The rows with min_p 0 need patch 0006 of
# scripts/strata-nemochonk-patches: without it they are the maker's. tok/s is decode alone (first to last piece of the stream), so a row with fewer drafts accepted is slower.
set -euo pipefail
locked=0 args=()
for word in "$@"; do if [[ "$word" == --locked ]]; then locked=1; else args+=("$word"); fi; done
if [[ "$locked" == 0 ]]; then
    lock="${XDG_CACHE_HOME:-$HOME/.cache}/firemine/gpu-gate/gpu.lock"
    mkdir -p "$(dirname "$lock")"
    exec 9>>"$lock"
    flock -n 9 || { echo "error: another GPU job holds $lock" >&2; exit 1; }
fi
exec "${PYTHON:-python3}" - "${args[@]}" <<'PY'
import argparse, hashlib, json, statistics, sys, time, urllib.request

parser = argparse.ArgumentParser(prog="prova-temperatura.sh")
parser.add_argument("model")
parser.add_argument("--transcript")
parser.add_argument("--url", default="http://127.0.0.1:8080")
parser.add_argument("--seconds", type=float, default=570)
args = parser.parse_args()
END = time.monotonic() + args.seconds
MAKER = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
SETTINGS = [("T 0 (greedy)", {"temperature": 0}, False), ("T 1, top_p 0.95", {"temperature": 1.0, "top_p": 0.95}, True), ("T 1, top_p 1, min_p 0.005", MAKER, True),
            ("T 1, top_p 1, min_p 0", {**MAKER, "min_p": 0}, True)]
TOOLS = [{"name": name, "description": what, "input_schema": {"type": "object", "properties": {key: {"type": "string"} for key in keys}, "required": keys[:1]}}
         for name, what, keys in (("Bash", "Run a shell command", ["command", "description"]), ("Read", "Read a file", ["file_path"]),
                                  ("Write", "Write a file", ["file_path", "content"]), ("Edit", "Replace text in a file", ["file_path", "old_string", "new_string"]))]


def call_of(blocks):
    return next((json.dumps([b["name"], b["input"]], sort_keys=True) for b in blocks if b["type"] == "tool_use"), None)


def made_up():
    thought = ("The commit must carry the date of the job. Let me look for where the date is set. I should search for GIT_AUTHOR_DATE and "
               "GIT_COMMITTER_DATE in the repository, then change the function that commits. ") * 4
    messages = [{"role": "user", "content": "Make every commit of the tool carry the date of its job. Find the function that commits and change it."}]
    for k in range(4):
        messages += [{"role": "assistant", "content": [{"type": "thinking", "thinking": thought, "signature": "x"}, {"type": "tool_use", "id": "c%d" % k, "name": "Bash",
                      "input": {"command": "grep -R -n -E 'GIT_COMMITTER_DATE|GIT_AUTHOR_DATE' .", "description": "Find the dates"}}]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c%d" % k, "content": "./tool/commit.py:41:    env['GIT_AUTHOR_DATE'] = when"}]}]
    return messages


def from_transcript(path):
    keep, messages = ("type", "text", "thinking", "signature", "id", "name", "input", "tool_use_id", "content"), []
    with open(path, encoding="utf-8") as stream:
        for entry in map(json.loads, filter(str.strip, stream)):
            if entry.get("type") not in ("assistant", "user"):
                continue
            blocks = entry["message"]["content"]
            blocks = [{"type": "text", "text": blocks}] if isinstance(blocks, str) else [{k: v for k, v in b.items() if k in keep} for b in blocks]
            if messages and messages[-1]["role"] == entry["message"]["role"]:
                messages[-1]["content"] += blocks
            else:
                messages.append({"role": entry["message"]["role"], "content": blocks})
    last, times = None, 0
    for i, message in enumerate(messages):
        call = call_of(message["content"]) if message["role"] == "assistant" else None
        if call:
            last, times = call, times + 1 if call == last else 1
            if times == 4 and i + 1 < len(messages):
                return messages[:i + 2]
    sys.exit("error: %s has no call that is made four times in a row" % path)


def ask(body):
    """One streamed answer: (its digest, its call, tokens, decode tok/s)."""
    left = END - time.monotonic()
    request = urllib.request.Request(args.url + "/v1/messages", json.dumps({"model": args.model, "stream": True, **body}).encode(),
                                     {"content-type": "application/json", "anthropic-version": "2023-06-01"})
    text, calls, tokens, first, last = "", [], 0, None, None
    with urllib.request.urlopen(request, timeout=max(1, left)) as answer:
        for line in answer:
            if time.monotonic() > END:
                raise TimeoutError("the time is over")
            if not line.startswith(b"data:"):
                continue
            event = json.loads(line[5:])
            if event["type"] == "error":
                raise RuntimeError(event["error"].get("message"))
            if event["type"] == "content_block_start" and event["content_block"]["type"] == "tool_use":
                calls.append([event["content_block"]["name"], ""])
            if event["type"] == "content_block_delta":
                last = time.monotonic()
                first = first or last
                delta = event["delta"]
                text += delta.get("thinking") or delta.get("text") or ""
                if delta["type"] == "input_json_delta":
                    calls[-1][1] += delta["partial_json"]
            if event["type"] == "message_delta":
                tokens = (event.get("usage") or {}).get("output_tokens", tokens)
    call = json.dumps([calls[0][0], json.loads(calls[0][1] or "{}")], sort_keys=True) if calls else None
    speed = (tokens - 1) / (last - first) if first and last > first and tokens > 1 else None
    return hashlib.sha256((text + json.dumps(calls)).encode()).hexdigest(), call, tokens, speed


session = from_transcript(args.transcript) if args.transcript else made_up()
repeated = call_of(session[-2]["content"])
CASES = [("aperta", {"max_tokens": 300, "messages": [{"role": "user", "content": "Write the first page of a strange story. Choose everything yourself."}]}),
         ("ripetizione", {"max_tokens": 6000, "system": "You are a coding agent. Use the tools to do the task.", "tools": TOOLS, "messages": session})]
rows, longest, failed = {}, {}, None
try:
    for case, body in CASES:  # the load of the model and the first reading of each conversation, which do not count
        ask({**body, "max_tokens": 16})
    for number in range(4):
        for case, body in CASES:
            order = SETTINGS if number % 2 == 0 else SETTINGS[::-1]
            for name, extra, sampled in order:
                if time.monotonic() + longest.get(case, 0) * 1.3 > END:
                    continue
                began = time.monotonic()
                rows.setdefault((case, name), []).append(ask({**body, **extra, **({"seed": number + 1} if sampled else {})}))
                longest[case] = max(longest.get(case, 0), time.monotonic() - began)
except (OSError, RuntimeError, ValueError) as error:
    failed = error
print("%-12s %-27s %7s %8s %11s %9s %7s %13s %13s" % ("conversation", "settings", "answers", "distinct", "as greedy", "same call", "tokens", "tok/s median", "tok/s worst"))
for case, _ in CASES:
    greedy = {row[0] for row in rows.get((case, SETTINGS[0][0]), [])}
    for name, _, _ in SETTINGS:
        got = rows.get((case, name), [])
        speeds = [row[3] for row in got if row[3]]
        print("%-12s %-27s %7d %8d %11s %9s %7s %13s %13s" % (
            case, name, len(got), len({row[0] for row in got}), sum(row[0] in greedy for row in got) if greedy else "-",
            sum(row[1] == repeated for row in got) if case == "ripetizione" else "-", round(statistics.median(row[2] for row in got)) if got else "-",
            "%.1f" % statistics.median(speeds) if speeds else "-", "%.1f" % min(speeds) if speeds else "-"))
if failed:
    sys.exit("error: stopped early: %s" % failed)
PY

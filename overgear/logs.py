"""Parsers of the engines' own log lines: what the engine says about a request, beyond what a client can measure.

`parse(engine, text)` reads the lines of a log (the whole log of an arm, or only what the engine wrote during one
request) and returns what it found. Lines it does not know are ignored, so a pin that adds or rewords lines costs
numbers, never a crash. Which lines are read:

- llama.cpp (every engine of `trees.LLAMA_ENGINES`): the three `slot print_timing` lines the server prints when a request ends,
  `prompt eval time`, `eval time` and `draft acceptance`;
- Strata (`strata`, `strata-q4`): `strata decode timing` (the split of one verify window, printed with STRATA_DECODE_TIMING),
  `strata serve: prompt ... generated ... drafts accepted` (one per generation) and the pauses of the graphics driver ("the graphics
  driver paused the GPU for N ms during this request" and "... between requests", engine log of upstream Strata v0.2.26 and v0.2.31);
- `strata-nemochonk` is read as `strata-inkling` is (below): the engine prints no request line in `--serve` (the server reads its `PP` and `DONE` lines),
  so no prompt-reading figure and no count of drafts is in a log (the server says the drafts of its last request when it is asked: `overgear.arms.request_drafts`); its `[nc] Loaded in ... | MTP=1 |` line says whether its drafter loaded (`drafter`). Two more readers are for its
  profile (`overgear.nemoprofile`): `nc_step_times`, the lines that its `--step-times N` prints (where the time of a drafted decode step goes), and `nc_load`, what it
  says when it has loaded (the instruction set of its CPU experts, where the card's memory went, the rows of the LM head that its drafts read) and the arguments it was started with;
- `strata-inkling` prints none of those window, request and pause lines (another binary: no `STRATA_DECODE_TIMING`, and the line of a pause is
  printed by the `strata` program only): its requests are the `[strata] done: <n> tokens in <s> s (<r> tok/s) (...)` lines of upstream's Python
  server, which `strata` and `strata-q4` print too (beside their engine's own request line, so only Inkling's parser reads them: a request would
  count twice). Its record has `requests`, `eval_tokens`, `eval_tok_s` and the keys every Strata record has but `kfd_pauses` and `kfd_between`
  (a count of 0 would be a figure nobody measured); the window keys stay absent (`windows` is 0).

The result of a text with N requests is the aggregate: token counts and milliseconds are summed, a rate is the mean
of the rates the engine printed (N = 1 gives exactly the printed number), the window split is the mean weighted by
the windows of each line, and `requests` is N. Keys appear only when a line gave them, except the ones said to be always
present.

A Strata request can be two lines. The server cuts the thinking of a request at its budget (512 tokens of a `max_tokens` of 1024), writes a
sentence that closes it into the answer and has the engine generate again from there: a second `strata serve: prompt` line whose prompt reuses
everything the first one read and generated but its last token, and reads that token and the sentence. That second line is not a second request:
`_strata_requests` joins it to the first (`WRAPUP_READ_MAX`), the request's tokens, milliseconds and draft counts are the sum of its two lines, its
rate is those tokens over those milliseconds (the engine's own figure of a request that thought less is `produced / decode time`, the same
measure), its prompt keys are the first line's (what the user's client sent), and the record has `continuations` (how many second lines were
joined) and `wrapup_tokens` (the tokens of the sentence, which the stream counts as the request's and the engine does not generate). Keys of both families: `requests` (always present), `prompt_eval_tok_s`, `eval_tokens`, `eval_tok_s`,
`draft_accepted`, `draft_generated`, `draft_acceptance` (accepted / generated).

llama.cpp also gives `prompt_eval_tokens` (the tokens its prompt evaluation read) and `draft_mean_len`. Strata gives
`prompt_tokens`, `prompt_reused` and `prompt_read` instead of `prompt_eval_tokens`, and `windows` (always present, 0 without a
decode timing line), `avg_t`, `tokens_per_window`, `ms_per_window`, `swaps_per_window` and the split of a window in ms:
`wait_ms` (the adapt thread's wait), `verify_ms` (of which `gpu_wait_ms`, the host waiting for the GPU to reach a layer,
`host_ms`, the per-layer host work, and `stage_ms`), `commit_ms`, `draft_ms`, `join_ms` and `other_ms`; and `kfd_pauses`
(`{"count", "total_ms"}` of the pauses that the engine says slowed a request, "during this request") and `kfd_between` (the same of
the pauses "between requests", which slowed none), both always present. Only the log of the `strata` program has a line for the graphics
driver's pauses, so only its parser counts them (`counts_kfd_pauses`): for llama.cpp and for `strata-inkling` the keys are absent, and a
count of 0 would be a figure nobody measured.

`drafter(engine, text)` reads something else: not a request but the engine's start. A Strata engine says in its own log whether its drafter
started ("DFlash2 drafter on (...)", "DFlash 2 drafter: ...", "strata mtp: draft layer loaded (...)") or has none ("... no drafter": the
HIP drafter of Inkling that cannot read the model's unembed format; "this start runs without the draft layer" and "--mtp is ignored without --spec": the start was asked for the MTP
layer and went on without it). The command line of the start says only what was asked for, so it says nothing here. llama.cpp says nothing in its lines, and `overgear.arms` reads its drafts
from the draft counts of the requests, by which it also tells a Strata drafter that loaded and never drafted.
"""

from __future__ import annotations

import re

_NUMBER = r"([\d.]+)"

# ------------------------------------------------------------------ llama.cpp

# "prompt eval time =     606.03 ms /    47 tokens (   12.89 ms per token,    77.55 tokens per second)"
_LLAMA_PROMPT = re.compile(r"prompt eval time =\s*%s ms /\s*(\d+) tokens? \(.*?%s tokens per second\)" % (_NUMBER, _NUMBER))
# "       eval time =    3644.22 ms /   128 tokens (   28.69 ms per token,    34.85 tokens per second)"
LLAMA_EVAL = re.compile(r"(?<!prompt) eval time =\s*%s ms /\s*(\d+) tokens? \(.*?%s tokens per second\)" % (_NUMBER, _NUMBER))
# "draft acceptance = 0.77465 (   55 accepted /    71 generated), mean len =  1.77"
_LLAMA_DRAFT = re.compile(r"draft acceptance =\s*%s \(\s*(\d+) accepted /\s*(\d+) generated\)(?:, mean len =\s*%s)?" % (_NUMBER, _NUMBER))

# ------------------------------------------------------------------ Strata

# "strata serve: prompt 66 tokens = 61 reused + 5 read in 536 ms (9.3 tok/s), 256 generated in 3710 ms (69.0 tok/s), drafts accepted 58 of 144, ..."
_STRATA_REQUEST = re.compile(
    r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in [\d.]+ ms \(%s tok/s\), "
    r"(\d+) generated in %s ms \(%s tok/s\)(?:, drafts accepted (\d+) of (\d+))?" % (_NUMBER, _NUMBER, _NUMBER))
# The most a second line of one request may read: the last token of the first line's generation and the sentence that closes the thinking (the 18
# tokens of the pinned server's, 19 read in all). A line that reads more is a request of its own.
WRAPUP_READ_MAX = 64
_STRATA_WINDOWS = re.compile(r"strata decode timing: (\d+) windows, avg T %s, %s tokens/window, %s ms/window" % (_NUMBER, _NUMBER, _NUMBER))
# the pieces of "= adapt wait 6.66 + verify 17.75 (GPU-reach wait 9.93 + per-layer host 6.98 [...] + stage 4.74) + commit/emit 0.03 +
# draft 2.01 + adapt join 0.03 + other 0.00; ...; 8.4 swaps/window", each read on its own so that a missing or renamed piece costs only itself
_STRATA_SPLIT = {
    "wait_ms": re.compile(r"adapt wait %s" % _NUMBER),
    "verify_ms": re.compile(r"\+ verify %s" % _NUMBER),
    "gpu_wait_ms": re.compile(r"GPU-reach wait %s" % _NUMBER),
    "host_ms": re.compile(r"per-layer host %s" % _NUMBER),
    "stage_ms": re.compile(r"\+ stage %s" % _NUMBER),
    "commit_ms": re.compile(r"commit/emit %s" % _NUMBER),
    "draft_ms": re.compile(r"\+ draft %s" % _NUMBER),
    "join_ms": re.compile(r"adapt join %s" % _NUMBER),
    "other_ms": re.compile(r"\+ other %s" % _NUMBER),
    "swaps_per_window": re.compile(r"%s swaps/window" % _NUMBER),
}
# "strata serve: the graphics driver paused the GPU for 424 ms during this request while Linux moved memory the GPU uses; ..." slowed a request;
# "... for 539 ms between requests while ..." slowed none
_KFD = re.compile(r"graphics driver paused the GPU for (\d+) ms during this request")
_KFD_BETWEEN = re.compile(r"graphics driver paused the GPU for (\d+) ms between requests")
# "[strata] done: 280 tokens in 3 s (102.5 tok/s) (stop, cancel=False)": the Python server's line at the end of a request (the only per-request
# speed Inkling's server prints; the seconds are whole, so the rate is the one the line prints)
_INKLING_DONE = re.compile(r"\[strata\] done: (\d+) tokens in [\d.]+ s \(%s tok/s\)" % _NUMBER)

# What a Strata engine says of its drafter at its start. "strata serve: DFlash2 drafter on (<pack>, graphs captured in 38 ms); windows up to 8 tokens; no MTP
# layer is loaded" is the q4_lite engine's (the fixture s-d0-a.engine.log), "DFlash 2 drafter: ..." Inkling's; "DFlash 2: the unembed format 106 is not
# supported by the HIP drafter: no drafter" is Inkling's engine that started without it (a speed 37.7 % lower on code). The MTP layer says it in the loader's own line,
# "strata mtp: draft layer loaded (native Q8_0/Q8_0), 912 MiB of VRAM (experts 816, dense 66), files read in 1.83 s (483 MiB/s)" (core/mtp.cpp, v0.2.31 and v0.2.33). The
# command line of the start, `engine started: <exe> --serve ... --mtp <dir> ...`, only says what was asked for: the engine drops the layer when the card is short of memory
# ("strata generate: short of GPU memory: ... this start runs without the draft layer (decode is slower; STRATA_MTP_KEEP=1 keeps it)") and ignores the flag without `--spec`
# ("strata generate: --mtp is ignored without --spec T (T >= 2)"), both in generate.cpp.
_NO_DRAFTER = re.compile(r"\bno drafter\b")
_NO_LAYER = re.compile(r"this start runs without the draft layer|--mtp is ignored without --spec")
_LAYER_LOADED = re.compile(r"strata mtp: draft layer loaded\b")
# "[strata] 2026-12-17 22:27:32 engine started: /b/strata --serve --pack /m/pack ... --max-context 1048576 ...": the server's line at each start of its engine, with
# the arguments it really gave it (its own rewrites and additions included: the run config holds only the launch's)
_ENGINE_STARTED = re.compile(r"engine started: (\S+)((?: \S+)*)\s*$", re.MULTILINE)
# "native dense: blk.3.attn_q.weight is BF16 in the file: served as Q8_0 like its siblings (#4741)": strata-q4's loader makes a BF16 matrix of the dense part into Q8_0 (one line each)
_SERVED_AS = re.compile(r"native dense: (\S+) is (\S+) in the file: served as (\S+)")
_DRAFTER_ON = re.compile(r"DFlash ?2 drafter(?::| on\b)")

# "[nc] Loaded in 113.52s | CPU=12 thr (mxfp4=avx2-fma, sk=avx2) | FP8=0 KQ_lin=413 KQ_exp=0 SK=0 | P2P=0 | overlap=1 | promote=3 | MTP=1 | eprof=0 | kv=q4_0 | chunk=1024"
_NC_LOADED = re.compile(r"\[nc\] Loaded in [\d.]+s .*?\| MTP=([01]) \|")

# strata-nemochonk's `--step-times N` line, one every N drafted decode steps (nc_engine.cu, `StepTimes::print_and_clear`): the milliseconds of a step and of its parts, each per step. The words
# grew during 2026-12-19: the first build has no "; experts: N on the card, N on the CPU" in the trunk's brackets, and a build with it counts the experts that the trunk's passes computed on each side.
# "[nc] step times, 64 steps (0 by lookup): 21.53 ms a step, 1.27 tokens | draft 0.83 ms for 1.25 tokens (router wait 0.13, CPU experts 0.24, routing 0.01) | trunk 18.77 (router wait
# 10.04, CPU experts 7.54, routing 0.12; experts: 401 on the card, 65 on the CPU) | head and last wait 1.85 | end 0.09"
_NC_STEP_TIMES = re.compile(
    r"\[nc\] step times, (\d+) steps \((\d+) by lookup\): {n} ms a step, {n} tokens \| draft {n} ms for {n} tokens \(router wait {n}, CPU experts {n}, routing {n}\)"
    r" \| trunk {n} \(router wait {n}, CPU experts {n}, routing {n}(?:; experts: {n} on the card, {n} on the CPU)?\) \| head and last wait {n} \| end {n}\s*$".format(n=_NUMBER),
    re.MULTILINE)
_NC_STEP_FIELDS = ("steps", "lookups", "ms", "tokens", "draft_ms", "drafts", "draft_router_wait", "draft_cpu_wait", "draft_routing", "trunk_ms", "router_wait", "cpu_wait", "routing",
                   "experts_card", "experts_cpu", "head_ms", "end_ms")
# What the engine says when it has loaded (nc_engine.cu, the end of `load`): the block counts, the load line, the card's memory, the experts of each side, and, with `--draft-vocab`, the rows that
# the drafts read.
# "[nc] Loading Mistral 5 NemoChonk [native GGUF] (40 blocks: 32 GDP, 8 DSA, 28 MoE, 4 Dense, H=3072) on 1 GPU(s)..."
# "[nc] MTP drafts are chosen among 32768 of 262144 tokens (102 MiB of the LM head)"
# "[nc]   GPU 0 (AMD Radeon RX 7900 XTX, sm_110 BF16-TC, blocks 0..39): dense=5.15 GiB, kv+scratch=0.57 GiB, experts=17.51 GiB (194/512 slots/MoE = 37.9%)"
# "[nc]   Total VRAM experts: 5626/14848 (37.9%, peer=0) | Host RAM experts: 46.22 GiB"
_NC_LOADING = re.compile(r"\[nc\] Loading .*?\((\d+) blocks: (\d+) GDP, (\d+) DSA, (\d+) MoE, (\d+) Dense, H=(\d+)\)")
_NC_LOAD_LINE = re.compile(r"\[nc\] Loaded in {n}s \| CPU=(\d+) thr \(mxfp4=([\w-]+), sk=([\w-]+)\) .*?\| promote=(\d+) \| MTP=([01]) \| eprof=\d+ \| kv=(\w+) \| chunk=(\d+)(?: \| heat=(\d+))?".format(n=_NUMBER))
_NC_DRAFT_ROWS = re.compile(r"\[nc\] MTP drafts are chosen among (\d+) of (\d+) tokens \({n} MiB of the LM head\)".format(n=_NUMBER))
_NC_GPU = re.compile(r"\[nc\]\s+GPU \d+ \(.*?\): dense={n} GiB, kv\+scratch={n} GiB, experts={n} GiB \((\d+)/(\d+) slots/MoE".format(n=_NUMBER))
_NC_TOTAL = re.compile(r"\[nc\]\s+Total VRAM experts: (\d+)/(\d+) \(.*?\) \| Host RAM experts: {n} GiB".format(n=_NUMBER))

# By how the name begins, so that an engine that the launcher does not have is refused as one (`arms.check_arm`) and not for its log; a test holds it to the server of each engine in `overgear.enginetable`.
_FAMILIES = (("llama", "llama"), ("strata", "strata"))


def family(engine: str) -> str:
    """"llama" or "strata": which parser reads the log of `engine`. ValueError for an engine with no parser."""
    for prefix, name in _FAMILIES:
        if engine.startswith(prefix):
            return name
    raise ValueError("no log parser for engine %r (llama-* and strata* have one)" % engine)


def counts_kfd_pauses(engine: str) -> bool:
    """Whether the log parser of `engine` counts the graphics driver's pauses of the GPU: the parser that does gives `kfd_pauses`
    for any text, an empty one too. A parser that does not (llama.cpp's) never gives it, and a 0 for its arms would be a figure
    nobody measured. ValueError for an engine with no parser."""
    return "kfd_pauses" in parse(engine, "")


def _mean(values: list) -> float:
    return sum(values) / len(values)


def _weighted(pairs: list) -> float:
    """Mean of (weight, value) pairs."""
    return sum(weight * value for weight, value in pairs) / sum(weight for weight, _ in pairs)


def draft_counts(accepted: int, generated: int) -> dict:
    """The three keys of a request's drafts: how many were taken, how many were written, and the share taken (none without a draft: nothing over nothing is no share)."""
    return {"draft_accepted": accepted, "draft_generated": generated, **({"draft_acceptance": round(accepted / generated, 4)} if generated else {})}


def _parse_llama(text: str) -> dict:
    prompts = [(float(a), int(b), float(c)) for a, b, c in _LLAMA_PROMPT.findall(text)]
    evals = [(float(a), int(b), float(c)) for a, b, c in LLAMA_EVAL.findall(text)]
    drafts = _LLAMA_DRAFT.findall(text)
    found: dict = {"requests": max(len(prompts), len(evals))}
    if prompts:
        found["prompt_eval_tokens"] = sum(tokens for _, tokens, _ in prompts)
        found["prompt_eval_tok_s"] = round(_mean([rate for _, _, rate in prompts]), 2)
    if evals:
        found["eval_tokens"] = sum(tokens for _, tokens, _ in evals)
        found["eval_tok_s"] = round(_mean([rate for _, _, rate in evals]), 2)
    if drafts:
        found.update(draft_counts(sum(int(accepted) for _, accepted, _, _ in drafts), sum(int(generated) for _, _, generated, _ in drafts)))
        lengths = [float(length) for _, _, _, length in drafts if length]
        if lengths:
            found["draft_mean_len"] = round(_mean(lengths), 2)
    return found


def _parse_inkling_requests(text: str, found: dict) -> None:
    """The requests of Inkling's server, from its `[strata] done:` lines, into `found`."""
    done = _INKLING_DONE.findall(text)
    found["requests"] = len(done)
    if done:
        found["eval_tokens"] = sum(int(tokens) for tokens, _ in done)
        found["eval_tok_s"] = round(_mean([float(rate) for _, rate in done]), 2)


def _strata_requests(text: str) -> list:
    """The requests of the `strata serve: prompt ...` lines of `text`, in order, a second line of a request joined to its first (see the module's
    docstring): each is `{"prompt", "reused", "read", "prompt_rate", "generated", "milliseconds", "rate", "accepted", "drafted", "continuations",
    "wrapup"}`. A line continues the request before it when it reused exactly what that request's last line had in its cache but the last token
    it generated (`prompt + generated - 1`) and read `WRAPUP_READ_MAX` tokens or fewer: the tokens it read are that last token and the sentence of
    the wrap-up, `wrapup` counts the sentence's. The rate of a joined request is its tokens over its milliseconds; that of one line is the printed
    one."""
    requests: list = []
    last = None  # (prompt tokens, generated tokens) of the last line of the last request
    for row in _STRATA_REQUEST.findall(text):
        prompt, reused, read, prompt_rate, generated, milliseconds, rate, accepted, drafted = row
        prompt, reused, read, generated = int(prompt), int(reused), int(read), int(generated)
        if requests and last is not None and reused == last[0] + last[1] - 1 and read <= WRAPUP_READ_MAX:
            request = requests[-1]
            request["generated"] += generated
            request["milliseconds"] += float(milliseconds)
            request["rate"] = None  # the rate of a joined request is its tokens over its milliseconds, made below
            request["continuations"] += 1
            request["wrapup"] += read - 1
            if drafted:
                request["accepted"] = (request["accepted"] or 0) + int(accepted)
                request["drafted"] = (request["drafted"] or 0) + int(drafted)
        else:
            requests.append({"prompt": prompt, "reused": reused, "read": read, "prompt_rate": float(prompt_rate), "generated": generated,
                             "milliseconds": float(milliseconds), "rate": float(rate), "accepted": int(accepted) if drafted else None,
                             "drafted": int(drafted) if drafted else None, "continuations": 0, "wrapup": 0})
        last = (prompt, generated)
    for request in requests:
        if request["rate"] is None:
            request["rate"] = round(request["generated"] / request["milliseconds"] * 1000, 1) if request["milliseconds"] else 0.0
    return requests


def _parse_strata(text: str, inkling: bool = False) -> dict:
    requests = [] if inkling else _strata_requests(text)
    found: dict = {"requests": len(requests)}
    if inkling:
        _parse_inkling_requests(text, found)
    if requests:
        found["prompt_tokens"] = sum(request["prompt"] for request in requests)
        found["prompt_reused"] = sum(request["reused"] for request in requests)
        found["prompt_read"] = sum(request["read"] for request in requests)
        found["prompt_eval_tok_s"] = round(_mean([request["prompt_rate"] for request in requests]), 2)
        found["eval_tokens"] = sum(request["generated"] for request in requests)
        found["eval_tok_s"] = round(_mean([request["rate"] for request in requests]), 2)
        drafted = [request for request in requests if request["drafted"]]
        if drafted:
            found.update(draft_counts(sum(request["accepted"] for request in drafted), sum(request["drafted"] for request in drafted)))
        continued = sum(request["continuations"] for request in requests)
        if continued:
            found["continuations"] = continued
            found["wrapup_tokens"] = sum(request["wrapup"] for request in requests)
    # the window split: every decode timing line, weighted by its windows
    found["windows"] = 0
    weighted: dict = {}
    for line in text.splitlines():
        head = _STRATA_WINDOWS.search(line)
        if not head:
            continue
        windows = int(head.group(1))
        found["windows"] += windows
        values = {"avg_t": float(head.group(2)), "tokens_per_window": float(head.group(3)), "ms_per_window": float(head.group(4))}
        for key, pattern in _STRATA_SPLIT.items():
            piece = pattern.search(line, head.end())
            if piece:
                values[key] = float(piece.group(1))
        for key, value in values.items():
            weighted.setdefault(key, []).append((windows, value))
    for key, pairs in weighted.items():
        found[key] = round(_weighted(pairs), 4)
    if not inkling:  # the line of a pause is the `strata` program's: Inkling's engine has none, and a count of 0 would be a figure nobody measured
        for key, pattern in (("kfd_pauses", _KFD), ("kfd_between", _KFD_BETWEEN)):
            pauses = [int(ms) for ms in pattern.findall(text)]
            found[key] = {"count": len(pauses), "total_ms": sum(pauses)}
    return found


def parse(engine: str, text: str) -> dict:
    """What the log lines of `text` say, as described in the module's docstring. ValueError for an engine with no parser."""
    if family(engine) == "llama":
        return _parse_llama(text)
    # the two engines whose requests are the Python server's lines: strata-nemochonk's engine prints no line of its own in `--serve` and no decode timing; neither has a line for a pause of the driver
    return _parse_strata(text, inkling=engine in ("strata-inkling", "strata-nemochonk"))


def drafter(engine: str, text: str) -> bool | None:
    """Whether the log `text` of a Strata engine says that its drafter started (True: a DFlash 2 line, or the loader's line that the MTP layer is on the card) or that it has none
    (False: a line with "no drafter", which wins over a line that says it is on, or a start that went on without the MTP layer it was asked for, unless a DFlash 2 line says that
    another drafter started). None when the log says neither, the command line of the start with `--mtp` included: it says what was asked for and not what the engine did, and a log
    that stops at it (an engine that never got further) has not said that anything loaded. Always None for llama.cpp, whose drafts show in the draft counts of its requests.
    ValueError for an engine with no parser."""
    if family(engine) != "strata":
        return None
    if engine == "strata-nemochonk":  # the engine's own load line: "... | MTP=1 | eprof=0 | kv=q4_0 | chunk=1024"
        found = _NC_LOADED.search(text)
        return None if not found else found.group(1) == "1"
    if _NO_DRAFTER.search(text):
        return False
    if _DRAFTER_ON.search(text) or _LAYER_LOADED.search(text):
        return True
    return False if _NO_LAYER.search(text) else None


def drafter_lines(engine: str, text: str) -> list:
    """The lines of the log `text` of a Strata engine in which it says that its drafter started or has none (what `drafter` reads, but the line of the start of the
    engine, which `engine_command` has whole), each stripped and cut at 300 characters, at most four, in order: the record of an arm says which drafter the engine
    itself reported, with the pack or the layer's files its line names. [] for llama.cpp and a log that says nothing. ValueError for an engine with no parser."""
    if family(engine) != "strata":
        return []
    found = []
    for line in text.splitlines():
        if (_NO_DRAFTER.search(line) or _DRAFTER_ON.search(line) or _LAYER_LOADED.search(line) or _NO_LAYER.search(line)) and "engine started:" not in line:
            found.append(line.strip()[:300])
    return found[:4]


def requantized(engine: str, text: str) -> dict | None:
    """What a Strata engine says it serves in another type than the file holds: `{"tensors": how many lines, "from": the file's type, "to": the type served}` from its
    `native dense: <tensor> is <type> in the file: served as <type>` lines (a log that holds the lines of several starts counts each tensor once, by its name), None when there
    is none, and always for llama.cpp. Nothing measures the difference: the record of an arm says it, and the intake says what it expects (`phases.requantized`). ValueError for an engine with no parser."""
    if family(engine) != "strata":
        return None
    seen = {name: (was, now) for name, was, now in _SERVED_AS.findall(text)}
    kinds = sorted(set(seen.values()))
    if not seen:
        return None
    return {"tensors": len(seen), "from": "/".join(sorted({was for was, _ in kinds})), "to": "/".join(sorted({now for _, now in kinds}))}


def engine_command(engine: str, text: str) -> list | None:
    """The command line a Strata engine was started with: its executable and then its arguments, from the last `engine started:` line of the log `text`
    (the Python server prints it at each start of the engine, the arguments being those it gives the engine after its own rewrites and additions, which the run
    config the launcher wrote does not have). None for llama.cpp, whose process is the command line the arm gave it, and for a log with no such line (a server that
    does not print it). ValueError for an engine with no parser."""
    if family(engine) != "strata":
        return None
    started = _ENGINE_STARTED.findall(text)
    if not started:
        return None
    exe, arguments = started[-1]
    return [exe] + arguments.split()


def nc_step_times(text: str) -> list[dict]:
    """The `[nc] step times` lines of the log `text` of strata-nemochonk (it prints one every N drafted decode steps with `--step-times N`), in order, each as
    `{"line", "steps", "lookups", "ms", "tokens", "draft_ms", "drafts", "draft_router_wait", "draft_cpu_wait", "draft_routing", "trunk_ms", "router_wait", "cpu_wait", "routing",
    "experts_card", "experts_cpu", "head_ms", "end_ms"}`: `line` is the 1-based line of the text, `steps` and `lookups` the steps of the window and the ones a suffix lookup drafted, and
    every other figure the engine's own, per step: `ms` the step, `tokens` what it produced, `draft_ms` the drafts, `drafts` how many they were, `trunk_ms` the verifying pass, in which
    `router_wait` is the host waiting for the card's work up to the router, `cpu_wait` the host waiting for the CPU's experts after everything else of the layer was queued and `routing` its own
    work for them, `head_ms` the output head and `end_ms` the rest. `experts_card` and `experts_cpu` are the experts that the trunk's passes computed on each side (the words of a build that
    counts them) and None for the first build's words. A line that was cut short is left out."""
    found = []
    for match in _NC_STEP_TIMES.finditer(text):
        values = [float(value) if value else None for value in match.groups()]
        window = dict(zip(_NC_STEP_FIELDS, values))
        window["steps"], window["lookups"] = int(window["steps"]), int(window["lookups"])
        window["line"] = text.count("\n", 0, match.start()) + 1
        found.append({"line": window.pop("line"), **window})
    return found


def _command_flags(words: list) -> dict:
    """The flags of an engine's command line: `--flag` is True, `--flag value` is the value as text; the last of a repeated flag wins, as the engine's own reading does."""
    flags: dict = {}
    index = 0
    while index < len(words):
        word = words[index]
        index += 1
        if not word.startswith("--"):
            continue
        if index < len(words) and not words[index].startswith("--"):
            flags[word] = words[index]
            index += 1
        else:
            flags[word] = True
    return flags


def nc_load(text: str) -> dict | None:
    """What strata-nemochonk's log `text` says of its last start, or None when it has not loaded (no `[nc] Loaded in` line after the last `[nc] Loading`). The keys: `blocks` ({"total",
    "gdp", "dsa", "moe", "dense", "hidden"}), `seconds`, `threads`, `isa` ({"mxfp4", "sk"}: the instruction sets of the CPU's expert kernels), `promote`, `mtp` (bool), `kv`, `chunk`, `heat`
    (None for the first build's line, which has none), the card's memory (`dense_gib`, `kv_scratch_gib`, `experts_gib`, `slots` of `slots_total` a MoE layer, `vram_experts` of
    `total_experts` and `host_experts_gib`), `draft_rows` ({"rows", "vocab", "mib"} of the LM head that the drafts read, None when they read it whole), and `command` (the program and
    its arguments from the server's `engine started:` line before the load, None when the text has none) with `flags` (`_command_flags`: what the engine was asked for)."""
    begin = text.rfind("[nc] Loading ")
    if begin < 0:
        return None
    started = text.rfind("engine started:", 0, begin)
    line_start = text.rfind("\n", 0, started) + 1 if started >= 0 else begin
    tail = text[begin:]
    loading, loaded = _NC_LOADING.search(tail), _NC_LOAD_LINE.search(tail)
    gpu, total = _NC_GPU.search(tail), _NC_TOTAL.search(tail)
    if not (loading and loaded and gpu and total):
        return None
    heat = loaded.group(9)
    rows = _NC_DRAFT_ROWS.search(tail)
    command = engine_command("strata-nemochonk", text[line_start:begin]) if started >= 0 else None
    return {"blocks": dict(zip(("total", "gdp", "dsa", "moe", "dense", "hidden"), map(int, loading.groups()))), "seconds": float(loaded.group(1)), "threads": int(loaded.group(2)),
            "isa": {"mxfp4": loaded.group(3), "sk": loaded.group(4)}, "promote": int(loaded.group(5)), "mtp": loaded.group(6) == "1", "kv": loaded.group(7), "chunk": int(loaded.group(8)),
            "heat": int(heat) if heat is not None else None, "dense_gib": float(gpu.group(1)), "kv_scratch_gib": float(gpu.group(2)), "experts_gib": float(gpu.group(3)),
            "slots": int(gpu.group(4)), "slots_total": int(gpu.group(5)), "vram_experts": int(total.group(1)), "total_experts": int(total.group(2)), "host_experts_gib": float(total.group(3)),
            "draft_rows": {"rows": int(rows.group(1)), "vocab": int(rows.group(2)), "mib": float(rows.group(3))} if rows else None,
            "command": command, "flags": _command_flags(command[1:]) if command else {}}

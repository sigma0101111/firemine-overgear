"""A stand-in for llama-server and for Strata's server that says what it received and prints the engines' timing lines, for
tests/overgear/test_arms.py.

It listens on --port at once, answers /health (for both engines) and /v1/models, and streams /v1/chat/completions as
server-sent events (HTTP/1.1, chunked, like llama-server): --chunks pieces, one every --delay seconds, then the usage chunk and
[DONE]; with --die-mid-request it exits with status 3 half way through the first request's chunks. It prints to stdout, which the arm writes to engine.log:

    ARGV <its arguments as JSON>, ENV <three variables of its environment>      at the start
    REQUEST <the JSON body as received>                                        when a request arrives

and, --lag seconds after the end of an answer, as the engines do, or before its end when there is no --lag (who has the whole answer then finds them in the log,
however late the machine lets this process go on), that engine's timing lines in one write: llama.cpp's `prompt eval time`, `eval time` and `draft acceptance` on stdout, or,
when it is started as Strata's server (`--config <run config>`), `strata decode timing`, `strata serve: prompt ...` and a pause of the graphics driver, appended
to the run config's `log` file (where upstream's server puts the engine's log; as that server, it opens the file at start and exits with a traceback when its
folder does not exist). With --late the lines of each request are printed with the answer after it, those of the last one never: late for whoever reads the log
after each answer, on any machine.

The last chunk of a streamed answer carries the usage that a server gives (`usage`, with `prompt_tokens` and `prompt_tokens_details.cached_tokens` for a chat request;
for /v1/messages the usage of `message_start` and `message_delta`: llama-server's, with `input_tokens` the tokens read and `cache_read_input_tokens` the tokens reused, or, when it is
started as Strata's server (`--config`), Strata's, with the whole prompt in `message_start` and `input_tokens` 1, `cache_creation_input_tokens` and `cache_read_input_tokens` in
`message_delta`). The prompt it says it read is --usage-prompt-tokens (default: --prompt-tokens) and the tokens it says it reused 0, or, with --prompt-cache, all but one of them
for a prompt it has been asked before. --no-usage leaves the usage out, --no-cached-field leaves out what it says of the reuse.

The text of a streamed answer is `t0 t1 t2 ...`, one word for each chunk. With --loop-text TEXT every chunk of it is TEXT instead: a model that repeats itself without end, in every answer, or
with --loop-every N in those of the requests whose number N divides; with --loop-thinking those chunks are of its thinking (`reasoning_content`, `thinking_delta`) and not of its answer.

The timing lines of a /v1/messages request say it decoded --chunks tokens, which is what its `message_delta` says (--eval-tokens changes it); those of a chat request say 128, or --chunks too with --server-timings.
The eval rate of request number N is 10 * N tokens per second, so a test can tell which request a timing line belongs to. The prompt
eval line says --prompt-tokens (4) tokens at 40 tokens per second.

A request with "stream": false (the exactness probe) gets one JSON answer, as llama-server gives it: --chunks tokens, each with its
logprob and its two top alternatives, and `timings` with `draft_n` 10 and `draft_n_accepted` 5. The tokens are a function of the
prompt and the index alone, never of the request's number, so two engines given the same probe answer alike; --probe-shift N changes
the token at index N of every such answer (a test makes "differs" with it), or only of the answer of request number M with --probe-shift-request M. --probe-no-logprobs leaves the logprobs out,
--probe-http-error answers 500, --probe-reasoning adds a `reasoning_content`, and --die-mid-request exits before the answer.
Unknown arguments (the engine's argv) are ignored.

A request to /v1/messages (the brain's workload: whole Claude Code requests) is answered as Anthropic's streaming API does, with event lines and data
lines: `message_start`, a `ping`, `content_block_start`, --chunks `content_block_delta` of text (one every --delay seconds), a `signature_delta`,
`content_block_stop`, `message_delta` (its `usage.output_tokens` is --chunks) and `message_stop`; with --messages-error it sends an `error` event after
the first delta instead and ends the stream. The body is printed as `MESSAGES <the JSON body as received>`, not as a REQUEST, and the request counts
as the others do (its timing lines are those of its number).

The numerical checks (overgear/numerics.py) ask it for the ids of a prompt, as they ask llama-server: `POST /apply-template {"messages",
"chat_template_kwargs"}` answers `{"prompt": <the messages rendered by a stand-in template>}` and `POST /tokenize {"content", "add_special",
"parse_special"}` answers `{"tokens": [ids]}`, one id for each word of the text (a function of the word alone) and the id 1 first when
"add_special" is true. Both are logged as `APPLY <body>` and `TOKENIZE <body>`, not as a REQUEST, and are not counted as requests. The prompt
count of a non-streamed chat answer (`usage.prompt_tokens` and `timings.prompt_n`) is what the two endpoints give for the same messages
(rendered, then tokenized with the special tokens) plus --prompt-offset, so a test makes the ids and the server disagree with it;
--usage-only leaves `timings.prompt_n` out. `GET /props` (logged as `PROPS {}`) answers `{"chat_template": <the template text>}` as llama-server does (and `"chat_template_caps"` when --caps is given): the text of --template-file, or a
stand-in template that has an `enable_thinking` switch and the markers `<think>` and `</think>`; nothing but `/props` reads it (the stand-in rendering above does not).
`GET /pace` answers the tokens a second that --delay makes (`{"tok_s": 50.0}` for 0.02), as fake_engine.py does (`fast.paced`).
With --server-timings (a JSON object, for Strata's server) it is the server of an engine that prints no line of its own for a request, as strata-nemochonk's: the one line of a request is
`[strata] done: <n> tokens in 1 s (<r> tok/s) (...)`, which counts no drafts, and `GET /v1/status` answers `{"last_timings": <the object, with `predicted_n` the tokens of the last request that
ended and `at` the second in which it did>}` (`null` before the first), as upstream's server has them ready before the last event of the answer. Each such question is printed as `STATUS`.
It also prints `CPUENV <the three variables that hide the GPUs>` at the start. Each --startup-line is printed
at start as it is given: to stdout, or, as Strata's server, to the run config's `log` (the lines of the engine's start, such as the drafter's). --start-line prints the server's own
`engine started:` line before them, with the command line that the run config gives.
"""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--chunks", type=int, default=6)
parser.add_argument("--delay", type=float, default=0.02)
parser.add_argument("--lag", type=float, default=0.0)
parser.add_argument("--late", action="store_true", help="print the timing lines of a request with the answer after it")
parser.add_argument("--prompt-tokens", type=int, default=4, help="the tokens llama.cpp's `prompt eval time` line says it read")
parser.add_argument("--config", default=None)
parser.add_argument("--http10", action="store_true")
parser.add_argument("--die-mid-request", action="store_true")
parser.add_argument("--probe-shift", type=int, default=-1, help="change the token at this index of every non-streamed answer")
parser.add_argument("--probe-shift-request", type=int, default=0, help="only in the answer of the request of this number (1 is the first; 0: in every answer)")
parser.add_argument("--probe-no-logprobs", action="store_true")
parser.add_argument("--probe-http-error", action="store_true")
parser.add_argument("--probe-reasoning", action="store_true")
parser.add_argument("--prompt-offset", type=int, default=0, help="added to the prompt count of a non-streamed chat answer")
parser.add_argument("--usage-prompt-tokens", type=int, default=-1, help="the prompt tokens the usage of a streamed answer says (default: --prompt-tokens)")
parser.add_argument("--prompt-cache", action="store_true", help="a prompt that was asked before reuses all but one of its tokens, and the usage says so (default: nothing is ever reused)")
parser.add_argument("--no-usage", action="store_true", help="a streamed answer carries no usage at all")
parser.add_argument("--no-cached-field", action="store_true", help="the usage of a streamed answer says the prompt tokens and nothing of what was reused")
parser.add_argument("--eval-tokens", type=int, default=-1, help="the tokens the timing lines of a /v1/messages request say it decoded (default: --chunks, the stream's own count)")
parser.add_argument("--wrapup", type=int, default=0, help="Strata's server cut the thinking of every /v1/messages request at its budget and wrote a sentence of this many "
                    "tokens into the answer: the stream counts them, and the engine's log has two `strata serve: prompt` lines for the request (a third of its generated "
                    "tokens in the second, which reuses all but the last token of the first and reads that one and the sentence)")
parser.add_argument("--server-timings", type=json.loads, default=None, help="a JSON object: Strata's server prints only its `[strata] done:` line for a request and says these figures of it on /v1/status")
parser.add_argument("--start-line", action="store_true", help="print the `engine started:` line of Strata's server at start: the executable and the `args` of the run config")
parser.add_argument("--no-timing", action="store_true", help="print no timing lines at all: an engine that gives no figure of its own")
parser.add_argument("--loop-text", default=None, help="the text of every chunk of a streamed answer: a model that turns in a circle")
parser.add_argument("--loop-every", type=int, default=1, help="only in the answers of the requests whose number this divides (1: in every answer)")
parser.add_argument("--loop-thinking", action="store_true", help="the chunks of --loop-text are of the thinking")
parser.add_argument("--messages-error", action="store_true", help="answer a /v1/messages request with an error event after its first delta")
parser.add_argument("--usage-only", action="store_true", help="leave timings.prompt_n out of a non-streamed chat answer")
parser.add_argument("--template-file", default=None, help="the chat template that /props answers (default: a stand-in with an enable_thinking switch and <think> markers)")
parser.add_argument("--caps", default=None, help="a JSON object that /props answers as chat_template_caps")
parser.add_argument("--no-props-template", action="store_true", help="answer /props without a chat_template")
parser.add_argument("--n-ctx", type=int, default=0, help="the context that /props says one slot serves (`default_generation_settings.n_ctx`, as llama-server does) and /health says (`max_context`, "
                                                          "as Strata's server does); 0: neither says it")
parser.add_argument("--startup-line", action="append", default=[], help="a line the engine prints at start (to the run config's log for Strata's server)")
ARGS = parser.parse_known_args()[0]
COUNT = [0]
HELD = []  # the timing lines of the request before, with --late
SEEN = set()  # the prompts that were asked before (`reuse`)
LAST_TIMINGS = [None]  # what /v1/status says of the last request that ended, with --server-timings
LOG = None
if ARGS.config:
    with open(ARGS.config, encoding="utf-8") as stream:
        RUN = json.load(stream)
        LOG = RUN.get("log")


def say(text):
    print(text, flush=True)


def chunk(number, index):
    """(whether it is of the thinking, the text) of chunk `index` of the streamed answer to request `number`."""
    if ARGS.loop_text and number % ARGS.loop_every == 0:
        return ARGS.loop_thinking, ARGS.loop_text
    return False, "t%d " % index


def serve_lines(number, tokens):
    """The `strata serve: prompt` line of request `number` that the stream counted `tokens` tokens of: one, or with --wrapup two (a generation cut at the
    budget, then the rest after the sentence): 1000 ms for each, so that the rate of each is its own tokens a second."""
    if not ARGS.wrapup or tokens <= ARGS.wrapup:
        return ["strata serve: prompt 66 tokens = 0 reused + 66 read in 100 ms (660.0 tok/s), %d generated in 1000 ms (%.1f tok/s), "
                "drafts accepted 5 of 10, 1 checkpoints" % (tokens, 10.0 * number)]
    generated = tokens - ARGS.wrapup
    second = generated // 3
    first = generated - second
    reused = 66 + first - 1
    return ["strata serve: prompt 66 tokens = 0 reused + 66 read in 100 ms (660.0 tok/s), %d generated in 1000 ms (%.1f tok/s), "
            "drafts accepted 5 of 10, 1 checkpoints" % (first, float(first)),
            "strata serve: prompt %d tokens = %d reused + 19 read in 50 ms (380.0 tok/s), %d generated in 1000 ms (%.1f tok/s), "
            "drafts accepted 3 of 5, 1 checkpoints" % (reused + 19, reused, second, float(second))]


def timing_lines(number, tokens=128):
    rate = 10.0 * number
    if ARGS.server_timings:
        return ["[strata] done: %d tokens in 1 s (%.1f tok/s) (stop, cancel=False), expert cache 87.9%% hit" % (tokens, rate)]
    if LOG:
        return ["strata decode timing: 100 windows, avg T 1.50, 1.20 tokens/window, 20.00 ms/window = adapt wait 1.00 + verify 15.00 "
                "(GPU-reach wait 8.00 + per-layer host 5.00 [plan 0.01 actq 0.01 jobs 0.01 CPU 1.00] + stage 2.00) + commit/emit 0.10 + "
                "draft 2.00 + adapt join 0.10 + other 0.00; per layer-window: CPU experts 1.00 (1.10 entries), VRAM hits 12.00, PCIe 0.00; "
                "3.0 swaps/window",
                *serve_lines(number, tokens),
                "strata serve: the graphics driver paused the GPU for 250 ms during this request while Linux moved memory the GPU uses"]
    return ["1.00.000.000 I slot print_timing: id  0 | task %d | prompt eval time =     100.00 ms / %5d tokens (   25.00 ms per token,"
            "    40.00 tokens per second)" % (number, ARGS.prompt_tokens),
            "1.00.000.001 I slot print_timing: id  0 | task %d |        eval time =    1000.00 ms / %5d tokens (    7.81 ms per token,"
            "   %.2f tokens per second)" % (number, tokens, rate),
            "1.00.000.002 I slot print_timing: id  0 | task %d | draft acceptance = 0.50000 (    5 accepted /    10 generated), mean len =  1.50"
            % number]


BOS = 1
STAND_IN_TEMPLATE = ("{%- for m in messages -%}<{{ m.role }}>{{ m.content }}<end>{%- endfor -%}<assistant>"
                     "{%- if enable_thinking is defined and not enable_thinking -%}<think></think>{%- endif -%}")


def template_text():
    """The chat template /props answers."""
    if ARGS.template_file:
        with open(ARGS.template_file, encoding="utf-8") as stream:
            return stream.read()
    return STAND_IN_TEMPLATE


def render(messages):
    """A stand-in chat template: every message in tags, then the tag of the answer."""
    return "".join("<%s>%s<end>" % (message["role"], message["content"]) for message in messages) + "<assistant>"


def tokenize(text, add_special):
    """One id for each word, a function of the word alone; the id 1 first with `add_special`."""
    ids = [100 + zlib.crc32(word.encode("utf-8")) % 50000 for word in text.split()]
    return ([BOS] if add_special else []) + ids


def prompt_count(request):
    """The tokens this server says it read for a chat request."""
    return len(tokenize(render(request["messages"]), True)) + ARGS.prompt_offset


def reuse(prompt):
    """(the prompt tokens the usage of a streamed answer says, the tokens it says it reused) for a request whose prompt is `prompt`: nothing is reused, or with --prompt-cache all but one
    token of a prompt that was asked before."""
    tokens = ARGS.prompt_tokens if ARGS.usage_prompt_tokens < 0 else ARGS.usage_prompt_tokens
    again = prompt in SEEN
    SEEN.add(prompt)
    return tokens, (tokens - 1 if ARGS.prompt_cache and again else 0)


def chat_usage(prompt, completion):
    """The `usage` of the last chunk of a streamed chat answer, as llama-server and Strata's server give it with `stream_options.include_usage`, or {} for --no-usage."""
    if ARGS.no_usage:
        return {}
    tokens, cached = reuse(prompt)
    usage = {"prompt_tokens": tokens, "completion_tokens": completion, "total_tokens": tokens + completion}
    if not ARGS.no_cached_field:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    return {"usage": usage}


def messages_usage(prompt):
    """(the usage of `message_start`, the usage of `message_delta` apart from its output tokens) of a /v1/messages answer: llama-server's (what was read in `input_tokens`, what was reused in
    `cache_read_input_tokens`, both in `message_start`) or, as Strata's server, the whole prompt in `message_start` and the split in `message_delta`."""
    if ARGS.no_usage:
        return {"output_tokens": 0}, {}
    tokens, cached = reuse(prompt)
    given = {} if ARGS.no_cached_field else {"cache_read_input_tokens": cached}
    if LOG:
        return {"input_tokens": tokens, "output_tokens": 0}, {"input_tokens": 1, "cache_creation_input_tokens": tokens - cached - 1, **given}
    return {"input_tokens": tokens - cached, **given, "output_tokens": 0}, {}


def probe_answer(request, number):
    """The JSON answer to a non-streamed request: a function of the prompt and the index only (and of the request's `number` with --probe-shift-request)."""
    prompt = request["messages"][-1]["content"]
    salt = int(hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:4], 16) % 1000
    content = []
    for index in range(ARGS.chunks):
        token = "p%d.%d" % (salt, index) + ("'" if index == ARGS.probe_shift and ARGS.probe_shift_request in (0, number) else "")
        logprob = -round(0.05 * (index + 1), 4)
        rival = token + "~"
        content.append({"token": token, "logprob": logprob, "bytes": list(token.encode()),
                        "top_logprobs": [{"token": token, "logprob": logprob, "bytes": list(token.encode())},
                                         {"token": rival, "logprob": round(logprob - 1.5, 4), "bytes": list(rival.encode())}]})
    message = {"role": "assistant", "content": "".join(entry["token"] for entry in content)}
    if ARGS.probe_reasoning:
        message["reasoning_content"] = "think " + str(salt)
    return {"object": "chat.completion", "model": "timing-model",
            "choices": [{"index": 0, "finish_reason": "length", "message": message,
                         "logprobs": None if ARGS.probe_no_logprobs else {"content": content}}],
            "usage": {"prompt_tokens": prompt_count(request), "completion_tokens": ARGS.chunks},
            "timings": {**({} if ARGS.usage_only else {"prompt_n": prompt_count(request)}), "predicted_n": ARGS.chunks, "draft_n": 10,
                        "draft_n_accepted": 5}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0" if ARGS.http10 else "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _json(self, payload):
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _answer(self, request, number):
        if ARGS.die_mid_request:
            say("fatal: simulated engine crash")
            os._exit(3)
        self._timing(number, sent=False)
        if ARGS.probe_http_error:
            body = b'{"error": {"message": "the probe is refused"}}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json(probe_answer(request, number))
        self._timing(number, sent=True)

    def _messages(self, number, prompt):
        """The streamed answer of Anthropic's API to a /v1/messages request."""
        started, finishing = messages_usage(prompt)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if not ARGS.http10:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(name, data):
            event = ("event: %s\ndata: %s\n\n" % (name, json.dumps(data))).encode()
            self.wfile.write(event if ARGS.http10 else b"%x\r\n%s\r\n" % (len(event), event))
            self.wfile.flush()

        emit("message_start", {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant", "model": "timing-model",
                                                                    "content": [], "usage": started}})
        emit("ping", {"type": "ping"})
        emit("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        for index in range(ARGS.chunks):
            thinking, text = chunk(number, index)
            emit("content_block_delta", {"type": "content_block_delta", "index": 0,
                                         "delta": {"type": "thinking_delta", "thinking": text} if thinking else {"type": "text_delta", "text": text}})
            time.sleep(ARGS.delay)
            if ARGS.messages_error:
                emit("error", {"type": "error", "error": {"type": "overloaded_error", "message": "the engine is busy"}})
                break
            if ARGS.die_mid_request and index == ARGS.chunks // 2:
                say("fatal: simulated engine crash")
                os._exit(3)
        else:
            emit("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig"}})
            emit("content_block_stop", {"type": "content_block_stop", "index": 0})
            emit("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {**finishing, "output_tokens": ARGS.chunks}})
            emit("message_stop", {"type": "message_stop"})
        tokens = ARGS.chunks if ARGS.eval_tokens < 0 else ARGS.eval_tokens
        self._timing(number, sent=False, tokens=tokens)
        if not ARGS.http10:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self._timing(number, sent=True, tokens=tokens)

    def _timing(self, number, sent, tokens=128):
        """The engine's timing lines of request `number`, which say it decoded `tokens` (none with --no-timing). Asked for twice: before the end of the answer, when they are printed if there is no --lag,
        and once it is `sent`, when they are printed --lag seconds later if there is one."""
        if ARGS.server_timings and not sent:
            LAST_TIMINGS[0] = {**ARGS.server_timings, "predicted_n": tokens, "at": int(time.time())}
        if ARGS.no_timing or sent != bool(ARGS.lag):
            return
        time.sleep(ARGS.lag)
        lines = timing_lines(number, tokens)
        if ARGS.late:
            HELD.append(lines)
            if len(HELD) == 1:
                return
            lines = HELD.pop(0)
        if LOG:
            with open(LOG, "a", encoding="utf-8") as stream:
                stream.write("\n".join(lines) + "\n")
        else:
            say("\n".join(lines))

    def do_GET(self):
        if self.path == "/health":
            self._json({"status": "ok", "service": "strata", "loaded": True, **({"max_context": ARGS.n_ctx} if ARGS.n_ctx else {})})  # what llama-server and Strata's server each look for
        elif self.path == "/props":
            say("PROPS {}")
            answer = {} if ARGS.no_props_template else {"chat_template": template_text()}
            if ARGS.n_ctx:
                answer["default_generation_settings"] = {"n_ctx": ARGS.n_ctx}
            if ARGS.caps:
                answer["chat_template_caps"] = json.loads(ARGS.caps)
            self._json(answer)
        elif self.path == "/v1/status" and ARGS.server_timings:
            say("STATUS")
            self._json({"service": "strata", "loaded": True, "last_timings": LAST_TIMINGS[0]})
        elif self.path == "/pace":
            self._json({"tok_s": 1 / ARGS.delay})
        else:
            self._json({"object": "list", "data": [{"id": "timing-model", "object": "model"}]})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/apply-template":
            say("APPLY " + json.dumps(request, sort_keys=True))
            self._json({"prompt": render(request["messages"])})
            return
        if self.path == "/tokenize":
            say("TOKENIZE " + json.dumps(request, sort_keys=True))
            self._json({"tokens": tokenize(request["content"], bool(request.get("add_special", False)))})
            return
        COUNT[0] += 1
        number = COUNT[0]
        if self.path == "/v1/messages":
            say("MESSAGES " + json.dumps(request, sort_keys=True))
            self._messages(number, json.dumps(request.get("messages"), sort_keys=True))
            return
        say("REQUEST " + json.dumps(request, sort_keys=True))
        if request.get("stream") is False:
            self._answer(request, number)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if not ARGS.http10:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(event):
            data = ("data: %s\n\n" % event).encode()
            self.wfile.write(data if ARGS.http10 else b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        for index in range(ARGS.chunks):
            thinking, text = chunk(number, index)
            emit(json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"reasoning_content" if thinking else "content": text}}]}))
            time.sleep(ARGS.delay)
            if ARGS.die_mid_request and index == ARGS.chunks // 2:
                say("fatal: simulated engine crash")
                os._exit(3)
        emit(json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                         **chat_usage(json.dumps(request.get("messages"), sort_keys=True), ARGS.chunks)}))
        tokens = ARGS.chunks if ARGS.server_timings else 128
        self._timing(number, sent=False, tokens=tokens)
        emit("[DONE]")
        if not ARGS.http10:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()
        self._timing(number, sent=True, tokens=tokens)


say("ARGV " + json.dumps(sys.argv[1:]))
say("ENV " + json.dumps({name: os.environ.get(name) for name in ("OVERGEAR_X", "GGML_VK_ALLOW_GRAPHICS_QUEUE", "KEPT")}, sort_keys=True))
say("CPUENV " + json.dumps({name: os.environ.get(name) for name in ("GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}, sort_keys=True))
if LOG:
    open(LOG, "a", encoding="utf-8").close()  # as upstream's server: it opens the log at start and fails when its folder is missing
if ARGS.start_line:
    ARGS.startup_line.insert(0, " ".join(["[strata] 2026-12-20 10:00:00 engine started:", RUN["exe"], "--serve", *RUN["args"]]))
for line in ARGS.startup_line:
    if LOG:
        with open(LOG, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    else:
        say(line)
server = ThreadingHTTPServer(("127.0.0.1", ARGS.port), Handler)
threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
threading.Event().wait()

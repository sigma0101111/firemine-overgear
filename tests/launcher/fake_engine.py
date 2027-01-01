"""A stand-in for llama-server or Strata's server, for launcher tests (no GPU, no model).

--fake-mode llama    binds the port at once and answers 503 until loaded, then /health -> {"status": "ok"}
--fake-mode strata   keeps the port closed while loading, then /health -> {"service": "strata", "loaded": true};
                     replies are HTTP/1.0 and close-delimited, as Strata's are
Both stream /v1/chat/completions as SSE, one chunk per token with a delay, and echo request
headers at /v1/echo; a POST to /v1/echo or to /v1/messages answers with the JSON body it got. While the file of --fake-hold-file is there, a
stream stops after its first chunk: a test that removes it decides how long a request lasts. `GET /pace` answers the tokens a second that
the delay of the chunks makes ({"tok_s": 50.0} for 0.02 s), which a busy machine does not change.

An engine that crashes prints a line (`simulated engine crash`, or the text of --fake-last-words) and ends with exit code 3, or by the signal of --fake-signal: --fake-die-after-s so many seconds after its
start, for a crash while it loads; --fake-die-at-chunk once it has sent so many chunks, counted over all its streams, for a crash in the
middle of a request, which no count of seconds promises (a loaded machine may take them all to start it).

Unknown arguments (the real engine's argv) are
ignored except --port. It prints its own core file size limit first (`core limit: soft S, hard H`), and so does the child that
--fake-child-pid-file starts (`child core limit: ...`), as the processes see them.
"""
import argparse
import json
import os
import resource
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake-mode", choices=["llama", "strata"], required=True)
    parser.add_argument("--fake-load-s", type=float, default=0.0)
    parser.add_argument("--fake-die-after-s", type=float, default=None)
    parser.add_argument("--fake-die-at-chunk", type=int, default=None)
    parser.add_argument("--fake-signal", default=None)  # die by this signal (SIGSEGV) instead of exit code 3
    parser.add_argument("--fake-last-words", default="simulated engine crash")
    parser.add_argument("--fake-ignore-term", action="store_true")
    parser.add_argument("--fake-child-pid-file", default=None)
    parser.add_argument("--fake-chunks", type=int, default=5)
    parser.add_argument("--fake-chunk-delay-s", type=float, default=0.05)
    parser.add_argument("--fake-hold-file", default=None)
    parser.add_argument("--port", type=int, required=True)
    return parser.parse_known_args()[0]


ARGS = parse()
LOADED = threading.Event()
SENT = [0]  # the chunks of all the streams so far


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1" if ARGS.fake_mode == "llama" else "HTTP/1.0"

    def log_message(self, fmt, *args):
        pass

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _loading(self):
        if LOADED.is_set():
            return False
        self.close_connection = True
        self._json(503, {"error": {"message": "Loading model", "type": "unavailable_error", "code": 503}})
        return True

    def do_GET(self):
        if self._loading():
            return
        if self.path == "/health":
            body = {"status": "ok"} if ARGS.fake_mode == "llama" else \
                {"status": "ok", "service": "strata", "loaded": True}
            self._json(200, body)
        elif self.path == "/v1/models":
            self._json(200, {"object": "list", "data": [{"id": "fake-model", "object": "model"}]})
        elif self.path == "/pace":
            self._json(200, {"tok_s": 1 / ARGS.fake_chunk_delay_s})
        elif self.path.startswith("/v1/echo"):
            self._json(200, {"path": self.path, "headers": dict(self.headers.items())})
        else:
            self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if self._loading():
            return
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.path in ("/v1/echo", "/v1/messages"):
            self._json(200, {"path": self.path, "headers": dict(self.headers.items()), "body": request})
        elif self.path != "/v1/chat/completions":
            self._json(404, {"error": {"message": "not found"}})
        elif not request.get("stream"):
            message = {"role": "assistant", "content": "hello"}
            self._json(200, {"object": "chat.completion", "choices": [{"index": 0, "message": message,
                                                                         "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
        else:
            self._stream()

    def _stream(self):
        chunked = self.protocol_version == "HTTP/1.1"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()

        def emit(event):
            data = ("data: %s\n\n" % event).encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data) if chunked else data)
            self.wfile.flush()

        for index in range(ARGS.fake_chunks):
            key = "reasoning_content" if index == 0 else "content"
            delta = {key: "t%d " % index}
            emit(json.dumps({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta}]}))
            SENT[0] += 1
            if SENT[0] == ARGS.fake_die_at_chunk:
                die()
            while ARGS.fake_hold_file and os.path.exists(ARGS.fake_hold_file):
                time.sleep(0.02)
            time.sleep(ARGS.fake_chunk_delay_s)
        final = {"index": 0, "delta": {}, "finish_reason": "stop"}
        emit(json.dumps({"object": "chat.completion.chunk", "choices": [final],
                         "usage": {"prompt_tokens": 7, "completion_tokens": ARGS.fake_chunks}}))
        emit("[DONE]")
        if chunked:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class Server(ThreadingHTTPServer):
    def handle_error(self, request, client_address):
        """A client that hangs up (a readiness poll, a request the test let go) is not an error of the engine: llama-server logs nothing
        for it, and socketserver's traceback would land, at a time that the threads decide, inside the log lines of a later request."""
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def die_later(seconds):
    time.sleep(seconds)
    die()


def die():
    print("fatal: " + ARGS.fake_last_words, flush=True)
    if ARGS.fake_signal:  # Python leaves SIGSEGV and SIGABRT at their default action: the process dies by them
        os.kill(os.getpid(), signal.Signals[ARGS.fake_signal])
        time.sleep(5)
    os._exit(3)


def core_limit(who):
    return "%score limit: soft %s, hard %s" % (who, *resource.getrlimit(resource.RLIMIT_CORE))


def main():
    print(core_limit(""), flush=True)
    if ARGS.fake_ignore_term:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if ARGS.fake_child_pid_file:
        child = subprocess.Popen([sys.executable, "-c", "import resource, time; print('child core limit: soft %s, hard %s' % resource.getrlimit(resource.RLIMIT_CORE), "
                                                     "flush=True); time.sleep(3600)"])  # longer than any test waits for its end
        with open(ARGS.fake_child_pid_file, "w") as stream:
            stream.write(str(child.pid))
    if ARGS.fake_die_after_s is not None:
        threading.Thread(target=die_later, args=(ARGS.fake_die_after_s,), daemon=True).start()
    print("loading the model (fake %s) ..." % ARGS.fake_mode, flush=True)
    if ARGS.fake_mode == "llama":
        server = Server(("127.0.0.1", ARGS.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()  # answers 503 while loading
        time.sleep(ARGS.fake_load_s)
    else:
        time.sleep(ARGS.fake_load_s)
        server = Server(("127.0.0.1", ARGS.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
    LOADED.set()
    print("ready on port %d" % ARGS.port, flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main()

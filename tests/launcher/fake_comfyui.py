"""A stand-in for ComfyUI's HTTP and WebSocket API, for the launcher tests (no GPU, no torch).

    python3 fake_comfyui.py --port P --output-directory DIR [any other ComfyUI flag, ignored]

It answers /system_stats, takes workflows on /prompt, "runs" them in a thread while it sends ComfyUI's WebSocket
messages in ComfyUI's order (execution_start, execution_cached with the nodes of `cached`, executing for node "1", the
sampler and the output node, progress for each step, a binary preview frame and a ping on the way, execution_success,
executing with no node), writes the output file the workflow's SaveImage or SaveVideo node names, and serves
/history/<id> and /view. /interrupt stops the running prompt, or with a prompt_id only that prompt, as ComfyUI does.
FAKE_COMFYUI_MODE: ok (default), error (execution_error at the sampler), refuse (400 with node errors), slow (0.3 s per
step, for cancelling through /interrupt), die (at the sampler's second step `on_die`: the process exits with 134, as
ComfyUI aborting on a GPU memory fault; in a test's thread, its WebSockets are closed). FAKE_COMFYUI_STEPS overrides the
sampler's steps. FAKE_COMFYUI_HOLD names a file: while it exists the sampler stays after its first step (an interrupt still
ends the run), so that a test acts while a clip runs however slow the machine is, and lets it go on by removing the file.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import threading
import time
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
OUTPUT_KIND = {"SaveImage": (".png", b"\x89PNG\r\n\x1a\nfake picture"), "SaveVideo": (".mp4", b"\0\0\0\x18ftypmp42fake clip")}


def frame(opcode: int, payload: bytes) -> bytes:
    size = len(payload)
    head = bytes([0x80 | opcode]) + (bytes([size]) if size < 126 else bytes([126]) + struct.pack(">H", size)
                                     if size < 65536 else bytes([127]) + struct.pack(">Q", size))
    return head + payload


def sampling_steps(graph: dict, sampler: str) -> int:
    """The step count of a workflow: KSampler's own input, or that of the scheduler SamplerCustomAdvanced's sigmas come from."""
    inputs = graph[sampler]["inputs"]
    return inputs["steps"] if "steps" in inputs else graph[inputs["sigmas"][0]]["inputs"]["steps"]


class FakeComfy:
    def __init__(self, output_dir: str, mode: str = "ok", steps=None, hold=None):
        self.output_dir = output_dir
        self.hold = hold  # FAKE_COMFYUI_HOLD
        self.input_dir = os.path.join(os.path.dirname(output_dir), "input")  # ComfyUI's input folder beside its output
        self.mode = mode
        self.steps = steps
        self.clients = {}  # client id -> (wfile, lock)
        self.sockets = {}  # client id -> the WebSocket's connection
        self.on_die = self.close_sockets
        self.history = {}
        self.uploads = []  # (file name, multipart body) of each /upload/image
        self.prompts = []  # every workflow received, for the tests to inspect
        self.interrupted = threading.Event()
        self.running = None  # the prompt id being run
        self.cached = []  # node ids that execution_cached names and that do not run
        self.load_s = 0.0  # how long node "1" (the model's loader) takes

    def send(self, client: str, kind: str, data: dict) -> None:
        target = self.clients.get(client)
        if target:
            wfile, lock = target
            with lock:
                wfile.write(frame(1, json.dumps({"type": kind, "data": data}).encode("utf-8")))
                wfile.flush()

    def close_sockets(self) -> None:
        for connection in list(self.sockets.values()):
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def send_raw(self, client: str, opcode: int, payload: bytes) -> None:
        target = self.clients.get(client)
        if target:
            wfile, lock = target
            with lock:
                wfile.write(frame(opcode, payload))
                wfile.flush()

    def run(self, prompt_id: str, graph: dict, client: str) -> None:
        sampler = next(n for n, node in sorted(graph.items())
                       if node["class_type"] in ("KSampler", "SamplerCustomAdvanced"))
        saver = next(n for n, node in graph.items() if node["class_type"] in OUTPUT_KIND)
        steps = self.steps or sampling_steps(graph, sampler)
        self.interrupted.clear()  # ComfyUI clears an earlier interrupt when a prompt starts
        self.running = prompt_id
        try:
            self.run_nodes(prompt_id, graph, client, sampler, saver, steps)
        finally:
            self.running = None

    def run_nodes(self, prompt_id: str, graph: dict, client: str, sampler: str, saver: str, steps: int) -> None:
        self.send(client, "execution_start", {"prompt_id": prompt_id})
        self.send(client, "execution_cached", {"nodes": list(self.cached), "prompt_id": prompt_id})
        if "1" not in self.cached:
            self.send(client, "executing", {"node": "1", "prompt_id": prompt_id})
            time.sleep(self.load_s)
        self.send_raw(client, 2, b"\x00\x00\x00\x01preview")  # a binary frame the launcher skips
        self.send_raw(client, 9, b"ping")
        self.send(client, "executing", {"node": sampler, "prompt_id": prompt_id})
        for step in range(1, steps + 1):
            if self.interrupted.is_set():
                self.interrupted.clear()
                self.send(client, "execution_interrupted", {"prompt_id": prompt_id, "node_id": sampler})
                return
            if self.mode == "die" and step == 2:
                self.on_die()
                return
            if self.mode == "error" and step == 2:
                self.send(client, "execution_error", {"prompt_id": prompt_id, "node_id": sampler,
                                                      "node_type": "KSampler", "exception_message": "HIP out of memory"})
                return
            self.send(client, "progress", {"value": step, "max": steps, "prompt_id": prompt_id, "node": sampler})
            time.sleep(0.3 if self.mode == "slow" else 0.01)
            while self.hold and os.path.exists(self.hold) and not self.interrupted.is_set():
                time.sleep(0.05)
        self.send(client, "executing", {"node": saver, "prompt_id": prompt_id})
        extension, content = OUTPUT_KIND[graph[saver]["class_type"]]
        prefix = graph[saver]["inputs"]["filename_prefix"]
        subfolder, stem = os.path.split(prefix)
        name = "%s_00001_%s" % (stem, extension)
        os.makedirs(os.path.join(self.output_dir, subfolder), exist_ok=True)
        with open(os.path.join(self.output_dir, subfolder, name), "wb") as stream:
            stream.write(content + json.dumps(graph[sampler]["inputs"], sort_keys=True, default=str).encode())
        # ComfyUI's order: execution_success from inside the run, the history only afterwards (main.py's
        # prompt_worker calls task_done once execute() returns, after freeing memory), then executing with no node
        self.send(client, "execution_success", {"prompt_id": prompt_id})
        time.sleep(0.2)
        self.history[prompt_id] = {"outputs": {saver: {"images": [{"filename": name, "subfolder": subfolder,
                                                                   "type": "output"}], "animated": [False]}}}
        self.send(client, "executing", {"node": None, "prompt_id": prompt_id})


def make_handler(comfy: FakeComfy):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def reply(self, status: int, payload) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            query = urllib.parse.parse_qs(url.query)
            if url.path == "/system_stats":
                self.reply(200, {"system": {"comfyui_version": "fake"}, "devices": []})
            elif url.path == "/ws":
                self.websocket(query.get("clientId", [""])[0])
            elif url.path.startswith("/history/"):
                prompt_id = url.path.rsplit("/", 1)[1]
                self.reply(200, {prompt_id: comfy.history[prompt_id]} if prompt_id in comfy.history else {})
            elif url.path == "/view":
                path = os.path.join(comfy.output_dir, query.get("subfolder", [""])[0], query["filename"][0])
                if not os.path.isfile(path):
                    self.reply(404, {"error": "not found"})
                    return
                with open(path, "rb") as stream:
                    body = stream.read()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.reply(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            if self.path == "/upload/image":  # ComfyUI's multipart upload into the input folder: the file's name back
                name = raw.split(b'filename="', 1)[1].split(b'"', 1)[0].decode()
                comfy.uploads.append((name, raw))
                os.makedirs(comfy.input_dir, exist_ok=True)
                with open(os.path.join(comfy.input_dir, name), "wb") as stream:
                    stream.write(raw)
                self.reply(200, {"name": name, "subfolder": "", "type": "input"})
                return
            body = json.loads(raw or b"{}")
            if self.path == "/prompt":
                comfy.prompts.append(body)
                if comfy.mode == "refuse":
                    self.reply(400, {"error": {"message": "Prompt outputs failed validation"},
                                     "node_errors": {"1": {"class_type": "UnetLoaderGGUF", "errors": [
                                         {"message": "Value not in list", "details": "unet_name: 'x' not in []"}]}}})
                    return
                prompt_id = str(uuid.uuid4())
                threading.Thread(target=comfy.run, args=(prompt_id, body["prompt"], body.get("client_id")),
                                 daemon=True).start()
                self.reply(200, {"prompt_id": prompt_id, "number": len(comfy.prompts), "node_errors": {}})
            elif self.path == "/interrupt":
                if body.get("prompt_id") in (None, comfy.running):
                    comfy.interrupted.set()
                self.reply(200, {})
            else:
                self.reply(404, {"error": "not found"})

        def websocket(self, client: str) -> None:
            accept = base64.b64encode(hashlib.sha1((self.headers["Sec-WebSocket-Key"] + GUID).encode()).digest())
            self.send_response(101)
            self.send_header("Upgrade", "websocket")
            self.send_header("Connection", "Upgrade")
            self.send_header("Sec-WebSocket-Accept", accept.decode())
            self.end_headers()
            self.wfile.flush()
            comfy.clients[client] = (self.wfile, threading.Lock())
            comfy.sockets[client] = self.connection
            self.close_connection = True
            try:
                while True:  # read the client's frames (masked) until it closes
                    head = self.rfile.read(2)
                    if len(head) < 2:
                        break
                    size = head[1] & 0x7F
                    if size == 126:
                        size = struct.unpack(">H", self.rfile.read(2))[0]
                    elif size == 127:
                        size = struct.unpack(">Q", self.rfile.read(8))[0]
                    self.rfile.read(4 + size)
                    if head[0] & 0x0F == 8:
                        break
            except OSError:  # the connection was shut (close_sockets)
                pass
            comfy.clients.pop(client, None)
            comfy.sockets.pop(client, None)

    return Handler


def serve(port: int, comfy: FakeComfy) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(comfy))
    server.daemon_threads = True
    return server


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--output-directory", required=True)
    args, _ = parser.parse_known_args()
    steps = os.environ.get("FAKE_COMFYUI_STEPS")
    comfy = FakeComfy(args.output_directory, os.environ.get("FAKE_COMFYUI_MODE", "ok"), int(steps) if steps else None,
                      os.environ.get("FAKE_COMFYUI_HOLD"))
    comfy.on_die = lambda: os._exit(134)
    serve(args.port, comfy).serve_forever()


if __name__ == "__main__":
    main()

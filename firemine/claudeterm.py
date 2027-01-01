"""Claude Code in the browser: a web page with a terminal (xterm.js) that runs the real `claude`, so every Claude Code
command, skill and shortcut works, on the launcher's local models.

A server of its own, not the Control Center's: the Control Center can start and stop engines, and a public address
must never reach it. This one only serves the page, signs a browser in with a password, and bridges a WebSocket to a
pseudo-terminal. Standard library only, apart from the terminal widget (gui/vendor/xterm, MIT).

`access` "local": it listens on loopback. "lan": on every interface. "public": on loopback, behind a cloudflared quick
tunnel that gives it an https address (one that changes at every start). The lan and public accesses need a password.

Sessions are processes that outlive their browser: a phone that loses its connection reattaches to the same Claude
Code, and the last output is replayed. A session ends when its Claude Code ends or when it is closed.
"""
from __future__ import annotations

import atexit
import base64
import collections
import contextlib
import fcntl
import hashlib
import hmac
import http.server
import json
import mimetypes
import os
import secrets
import signal
import socket
import struct
import subprocess
import sys
import termios
import threading
import time
import urllib.parse

from . import httpbase, jsonstore, opencode
from .opencode import RemoteError

GUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gui")
PAGE = os.path.join(GUI, "terminal.html")
VENDOR = os.path.join(GUI, "vendor", "xterm")
COOKIE = "firemine_claude"
COOKIE_DAYS = 30
NAME_POLL_S = 3.0  # between two questions to the name service for the name of a new tunnel
MAX_SESSIONS = 4
MAX_MESSAGE = 4 << 20  # what a page may send in one message: keys, or a pasted text
MAX_BODY = 1 << 16  # of an HTTP request: a password, or the folder and the model of a new session
BUFFER_BYTES = 256 * 1024  # replayed to a browser that attaches
MIN_PASSWORD = 8
FAILURES, FAILURE_WINDOW_S, LOCKOUT_S = 5, 600.0, 300.0
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
WS_IDLE_S = 25.0  # a page silent for that long is pinged, so a tunnel keeps the connection
MAX_BACKLOG = 16 << 20  # what may wait for one page behind the frame being written to it


# ---------------------------------------------------------------- WebSocket (RFC 6455), the part this page needs

def ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()


def ws_frame(opcode: int, payload: bytes) -> bytes:
    """A frame the server sends: final, unmasked."""
    size = len(payload)
    if size < 126:
        head = struct.pack("!BB", 0x80 | opcode, size)
    elif size < 65536:
        head = struct.pack("!BBH", 0x80 | opcode, 126, size)
    else:
        head = struct.pack("!BBQ", 0x80 | opcode, 127, size)
    return head + payload


def _exactly(stream, count: int) -> bytes:
    data = stream.read(count)
    if data is None or len(data) < count:
        raise EOFError
    return data


def _unmask(data: bytes, mask: bytes) -> bytes:
    size = len(data)
    key = (mask * (size // 4 + 1))[:size]
    return (int.from_bytes(data, "big") ^ int.from_bytes(key, "big")).to_bytes(size, "big")


def ws_read(stream, limit: int = MAX_MESSAGE) -> tuple:
    """(opcode, payload) of the next message a client sends: fragments joined, frames unmasked. EOFError when the
    connection ends, ValueError for a frame that is not allowed (unmasked, or longer than `limit`). On a socket with a
    timeout, socket.timeout only before the message's first byte, where the caller may read on; one inside the message
    has lost the bytes read so far with it, and what follows would be read as frames, so it ends the connection."""
    first = _exactly(stream, 1)[0]  # a buffered stream that has to wait for this byte holds none of the message
    message, opcode = b"", 0
    try:
        while True:
            second = _exactly(stream, 1)[0]
            if not second & 0x80:
                raise ValueError("a client frame must be masked")
            size = second & 0x7F
            if size == 126:
                size = struct.unpack("!H", _exactly(stream, 2))[0]
            elif size == 127:
                size = struct.unpack("!Q", _exactly(stream, 8))[0]
            if size > limit:
                raise ValueError("frame too long")
            mask = _exactly(stream, 4)
            payload = _unmask(_exactly(stream, size), mask) if size else b""
            kind = first & 0x0F
            if kind >= 8:  # control frames are never fragmented
                return kind, payload
            opcode = kind or opcode
            message += payload
            if len(message) > limit:
                raise ValueError("message too long")
            if first & 0x80:
                return opcode, message
            first = _exactly(stream, 1)[0]
    except socket.timeout:
        raise EOFError from None


# ---------------------------------------------------------------- sessions

class Client:
    """One attached browser. What a session sends it waits in a queue that a thread of the client's own writes to the
    socket, so a page that reads slowly (mobile data) holds up only itself, never Claude Code's output or the other pages.
    One that falls more than MAX_BACKLOG behind is closed: it comes back, and the last output is replayed."""

    def __init__(self, sock: socket.socket):
        self.sock, self.open = sock, True
        self._frames, self._behind, self._ready = collections.deque(), 0, threading.Condition()
        threading.Thread(target=self._write, name="claude-page-writer", daemon=True).start()

    def send(self, opcode: int, payload: bytes) -> None:
        """Queue a frame; it never waits for the page."""
        data = ws_frame(opcode, payload)
        with self._ready:
            if not self.open:
                return
            if self._frames:  # the first is being written: only what waits behind it counts
                self._behind += len(data)
                if self._behind > MAX_BACKLOG:
                    self._end()
                    return
            self._frames.append(data)
            self._ready.notify()

    def _write(self) -> None:
        while True:
            with self._ready:
                while self.open and not self._frames:
                    self._ready.wait()
                if not self.open:
                    return
                frame = self._frames[0]
            try:
                # in slices: the socket's timeout bounds a whole sendall, so a replay to a page that reads slowly but
                # steadily (mobile data, cloudflared under backpressure) would be cut at WS_IDLE_S. Per slice it still
                # bounds a page that stopped reading
                for i in range(0, len(frame), 65536):
                    self.sock.sendall(frame[i:i + 65536])
            except OSError:
                self.close()
                return
            with self._ready:
                if not self.open:
                    return
                self._frames.popleft()
                if self._frames:
                    self._behind -= len(self._frames[0])

    def close(self) -> None:
        with self._ready:
            self._end()

    def _end(self) -> None:
        """With self._ready held: what is queued is dropped, and the socket shut, which also ends the page's reads."""
        if self.open:
            self.open = False
            self._frames.clear()
            self._ready.notify()
            with contextlib.suppress(OSError):
                self.sock.shutdown(socket.SHUT_RDWR)


def _take_terminal() -> None:
    with contextlib.suppress(OSError):
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)


class Session:
    """A Claude Code process on a pseudo-terminal, with the last output kept for a browser that attaches later."""

    def __init__(self, sid: str, folder: str, model: str, argv: list, env: dict, rows: int = 30, cols: int = 100):
        master, slave = os.openpty()
        self.sid, self.folder, self.model, self.started = sid, folder, model, time.time()
        self.exit_code = None
        self._clients, self._buffer, self._lock = set(), bytearray(), threading.Lock()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
        try:
            # The terminal is the process's controlling terminal (after setsid): only then does a resize reach it as
            # SIGWINCH. Without, Claude Code keeps the size it started with and a phone's screen shows garbled lines.
            self.process = subprocess.Popen(argv, cwd=folder, env=env, stdin=slave, stdout=slave, stderr=slave,
                                            start_new_session=True, close_fds=True, preexec_fn=_take_terminal)
        finally:
            os.close(slave)
        self.fd = master
        threading.Thread(target=self._pump, name="claude-session-" + sid, daemon=True).start()

    def view(self) -> dict:
        return {"id": self.sid, "folder": self.folder, "model": self.model, "started": self.started,
                "running": self.exit_code is None, "exit_code": self.exit_code}

    def handle(self, payload: bytes) -> None:
        """A message the browser sent: keys to type ("i") or a new size ("r")."""
        try:
            message = json.loads(payload)
            kind = message["t"]
            if kind == "i":
                self.write(str(message["d"]).encode("utf-8"))
            elif kind == "r":
                self.resize(int(message["r"]), int(message["c"]))
        except (ValueError, KeyError, TypeError):
            pass

    def _pump(self) -> None:
        while True:
            try:
                data = os.read(self.fd, 65536)
            except OSError:
                break
            if not data:
                break
            with self._lock:  # queued under the lock: a browser that attaches meanwhile gets it in its replay or after
                self._buffer += data
                del self._buffer[:-BUFFER_BYTES]
                for client in self._clients:
                    client.send(2, data)
        self.exit_code = self.process.wait()
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            client.send(1, json.dumps({"t": "exit", "code": self.exit_code}).encode())
        with contextlib.suppress(OSError):
            os.close(self.fd)

    def attach(self, client: Client) -> None:
        """Send the page the last output, then what comes."""
        with self._lock:
            self._clients.add(client)
            if self._buffer:
                client.send(2, bytes(self._buffer))
        if self.exit_code is not None:
            client.send(1, json.dumps({"t": "exit", "code": self.exit_code}).encode())

    def detach(self, client: Client) -> None:
        with self._lock:
            self._clients.discard(client)

    def write(self, data: bytes) -> None:
        if self.exit_code is None:
            with contextlib.suppress(OSError):
                os.write(self.fd, data)

    def resize(self, rows: int, cols: int) -> None:
        if self.exit_code is None and 2 <= rows <= 500 and 2 <= cols <= 1000:
            with contextlib.suppress(OSError):
                fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def close(self) -> None:
        if self.exit_code is None:
            with contextlib.suppress(OSError):
                os.killpg(self.process.pid, signal.SIGHUP)


# ---------------------------------------------------------------- password and cookies

def hash_password(password: str, salt: bytes) -> str:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2 ** 14, r=8, p=1).hex()


class Tunnel:
    """A cloudflared quick tunnel to a loopback port: the https address it was given, and when its name can be found."""

    def __init__(self, log_dir: str, ready_s: float = 45.0, name_known=opencode.resolves):
        self.log_dir, self.ready_s, self.name_known = log_dir, ready_s, name_known
        self.process = None

    def open(self, cloudflared: str, port: int) -> tuple:
        """(address, process) of a new tunnel to `port`, once it is connected. Its name may not be known to the world yet: `named` waits for that."""
        self.close()
        os.makedirs(self.log_dir, exist_ok=True)
        log_path = os.path.join(self.log_dir, "claude-web-tunnel.log")
        with open(log_path, "w") as log:
            self.process = subprocess.Popen([cloudflared, "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:%d" % port],
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=True)
        found = []

        def connected() -> bool:
            text = opencode._read_text(log_path)
            found[:] = opencode.TUNNEL_ADDRESS.findall(text)
            return bool(found) and opencode.TUNNEL_CONNECTED in text

        process = self.process
        opencode.Remote._wait(connected, process, self.ready_s, "cloudflared", log_path)
        return found[0] + "/", process

    def named(self, address: str, process) -> bool:
        """Wait for as long as the name of `address` cannot be found; False when `process`, its tunnel, was closed before. RemoteError when it ended by itself."""
        host = address.split("/")[2]
        while self.process is process:
            if process.poll() is not None:
                raise RemoteError("remote_failed", "cloudflared ended with code %d: %s"
                                  % (process.returncode, opencode._tail(os.path.join(self.log_dir, "claude-web-tunnel.log"))))
            known = self.name_known(host)
            if known is not False:
                if known is None:  # the name service cannot be asked: the usual few seconds instead
                    time.sleep(6.0)
                return self.process is process
            time.sleep(NAME_POLL_S)
        return False

    def close(self) -> None:
        process, self.process = self.process, None  # first, so that whoever waits for its name takes this end for no failure
        opencode._end(process)


# ---------------------------------------------------------------- the server

class PageServer(http.server.ThreadingHTTPServer):
    """The page's server, which knows its open connections, so that `end_connections` can end them. Closing a server closes only the socket it listens on: every
    connection goes on in a thread of its own, with what it was allowed when it began (the cookie of a WebSocket is looked at once, at its upgrade)."""

    def __init__(self, address: tuple, handler):
        self._open, self._open_lock = set(), threading.Lock()
        super().__init__(address, handler)

    def process_request(self, request, client_address) -> None:
        with self._open_lock:
            self._open.add(request)
        super().process_request(request, client_address)

    def close_request(self, request) -> None:
        with self._open_lock:
            self._open.discard(request)
        super().close_request(request)

    def end_connections(self) -> None:
        """End every connection that is open: a page that is still let in comes back by itself, and signs in again when its cookie is no longer good."""
        with self._open_lock:
            for connection in self._open:
                with contextlib.suppress(OSError):
                    connection.shutdown(socket.SHUT_RDWR)  # the read that its thread waits in ends, and the thread closes it

    def handle_error(self, request, client_address) -> None:
        """An answer cut because its connection ended, here or in the browser, is no error of the page: nothing to say in the launcher's log."""
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class Terminal:
    """The page, its sessions and its access. `app` is the launcher's httpd.App: it names the models, the recent
    folders and the launcher's address."""

    def __init__(self, app, state_dir: str, tunnel: Tunnel | None = None):
        self.app = app
        self.store = jsonstore.JsonStore(os.path.join(state_dir, "claude-terminal.json"), 1, {})
        self.tunnel = tunnel or Tunnel(os.path.join(state_dir, "logs"))
        self._lock = threading.RLock()
        self._server = self._thread = None
        self._sessions = {}
        self._fails = collections.defaultdict(list)  # client -> times of its wrong passwords
        self._locked = {}  # client -> until when
        self.error = None
        self.address = None
        self.access = None
        self.port = None
        atexit.register(self.stop)

    # ------------------------------------------------------------ settings

    def settings(self) -> dict:
        data = self.store.read()
        return {"access": data.get("access") or ((self.app.config.get("claude_code") or {}).get("web_access")) or "local",
                "password_set": bool(data.get("hash"))}

    def set_password(self, password: str) -> None:
        if not isinstance(password, str) or len(password) < MIN_PASSWORD:
            raise ValueError("the password needs at least %d characters" % MIN_PASSWORD)
        salt = secrets.token_bytes(16)
        with self.store.update() as data:
            data["salt"], data["hash"] = salt.hex(), hash_password(password, salt)
            data["secret"] = secrets.token_hex(32)  # signs the cookies: a new password signs everyone out
        with self._lock:
            if self._server is not None:
                self._server.end_connections()  # and those whose cookie was looked at before

    def set_access(self, access: str) -> None:
        with self.store.update() as data:
            data["access"] = access

    def _check_password(self, password: str) -> bool:
        data = self.store.read()
        if not data.get("hash") or not isinstance(password, str):
            return False
        return hmac.compare_digest(hash_password(password, bytes.fromhex(data["salt"])), data["hash"])

    def _cookie(self) -> str:
        data = self.store.read()
        expires = str(int(time.time()) + COOKIE_DAYS * 86400)
        nonce = secrets.token_hex(8)
        sign = hmac.new(bytes.fromhex(data["secret"]), (nonce + "." + expires).encode(), "sha256").hexdigest()
        return "%s.%s.%s" % (nonce, expires, sign)

    def _cookie_ok(self, value: str) -> bool:
        data = self.store.read()
        try:
            nonce, expires, sign = value.split(".")
            good = hmac.new(bytes.fromhex(data["secret"]), (nonce + "." + expires).encode(), "sha256").hexdigest()
            return hmac.compare_digest(sign, good) and int(expires) > time.time()
        except (ValueError, KeyError, AttributeError):
            return False

    # ------------------------------------------------------------ throttling of wrong passwords

    def _blocked(self, client: str) -> float:
        until = self._locked.get(client, 0)
        return max(0.0, until - time.time())

    def _failed(self, client: str) -> None:
        now = time.time()
        recent = [t for t in self._fails[client] if now - t < FAILURE_WINDOW_S] + [now]
        self._fails[client] = recent
        if len(recent) >= FAILURES:
            self._locked[client] = now + LOCKOUT_S
            self._fails[client] = []

    # ------------------------------------------------------------ start and stop

    def status(self) -> dict:
        with self._lock:
            sessions = [s.view() for s in self._sessions.values()]
        return {"running": self._server is not None, "access": self.access, "port": self.port, "address": self.address,
                "local_address": "http://127.0.0.1:%d/" % self.port if self.port else None, "error": self.error,
                "sessions": sessions, **self.settings()}

    def start(self, access: str, port: int, cloudflared=None) -> None:
        """Listen with `access`; a public access also opens the tunnel, which takes some seconds, and its address is there when its
        name can be found (`_give_out`). RemoteError when the port or the tunnel does not come up; the page then still listens on loopback."""
        with self._lock:
            self._stop_server()
            if access != "local" and not self.settings()["password_set"]:
                raise RemoteError("password_missing", "set a password first: anyone could open the page")
            host = "0.0.0.0" if access == "lan" else "127.0.0.1"
            port = opencode._free_port(port, host)
            self._server = PageServer((host, port), self._handler())
            self._thread = threading.Thread(target=self._server.serve_forever, name="claude-web", daemon=True)
            self._thread.start()
            self.access, self.port, self.error, self.address = access, port, None, None
            if access == "lan":
                local = opencode.lan_address()
                self.address = "http://%s:%d/" % (local, port) if local else None
            elif access == "public":
                if not cloudflared:
                    raise RemoteError("cloudflared_missing", "a public address needs cloudflared")
        if access == "public":  # outside the lock: it takes a while, and the page already answers on loopback
            try:
                opened = self.tunnel.open(cloudflared, port)
            except RemoteError as error:
                self.error = str(error)
                raise
            threading.Thread(target=self._give_out, args=opened, name="claude-web-name", daemon=True).start()

    def _give_out(self, address: str, process) -> None:
        """Show the public address once its name can be found: a phone that asks for it before that remembers that it is not there.
        A name takes some seconds as a rule and took more than three minutes on 2026-12-22, so no deadline gives it up."""
        error = None
        try:
            if not self.tunnel.named(address, process):
                return
        except RemoteError as ended:
            address, error = None, str(ended)
        with self._lock:
            if self.tunnel.process is process:  # else another access was chosen meanwhile
                self.address, self.error = address, error

    def stop(self) -> None:
        with self._lock:
            self._stop_server()
            for session in self._sessions.values():
                session.close()
            self._sessions.clear()

    def _stop_server(self) -> None:
        self.tunnel.close()
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server.end_connections()  # after the last one was taken in: no link outlives the access it was opened under
        self._server = self._thread = self.address = self.port = self.access = None

    # ------------------------------------------------------------ sessions

    def models(self) -> list:
        entry = self.app.opencode(write=False)["entry"]["models"]
        return [{"id": model, "name": info.get("name") or model, "context": info["limit"]["context"]}
                for model, info in entry.items()]

    def create(self, folder: str, model: str, rows: int = 30, cols: int = 100) -> dict:
        """A new Claude Code in `folder` on registered `model`. ValueError with the reason when it cannot start."""
        program = opencode.find_claude_code(self.app.config)
        if not program:
            raise ValueError("Claude Code is not installed (npm install -g @anthropic-ai/claude-code)")
        folder = os.path.abspath(os.path.expanduser(folder or "~"))
        if not os.path.isdir(folder):
            raise ValueError("%s is not a folder" % folder)
        info = {m["id"]: m for m in self.models()}.get(model)
        if info is None:
            raise ValueError("no runnable registered model %r" % model)
        with self._lock:
            self._sessions = {k: s for k, s in self._sessions.items() if s.exit_code is None or time.time() - s.started < 600}
            if sum(1 for s in self._sessions.values() if s.exit_code is None) >= MAX_SESSIONS:
                raise ValueError("%d sessions are open: close one first" % MAX_SESSIONS)
            env = opencode.claude_code_process_environment("http://127.0.0.1:%d" % self.app.config["port"], model,
                                                           self.app.config.get("api_key") or "firemine", info["context"])
            env.update(TERM="xterm-256color", COLORTERM="truecolor")
            sid = secrets.token_urlsafe(6)
            skip = bool((self.app.config.get("claude_code") or {}).get("skip_permissions"))
            session = Session(sid, folder, model, [program, *opencode.claude_code_arguments(skip)], env, rows, cols)
            self._sessions[session.sid] = session
        with contextlib.suppress(Exception):
            self.app._remember_folder(folder)
        return session.view()

    def session(self, sid: str):
        with self._lock:
            return self._sessions.get(sid)

    def close(self, sid: str) -> bool:
        with self._lock:
            session = self._sessions.pop(sid, None)
        if session:
            session.close()
        return session is not None

    # ------------------------------------------------------------ HTTP

    def _handler(self):
        terminal = self

        class Handler(httpbase.RequestHandler):
            server_version = "firemine"

            def log_message(self, *args):
                pass

            # -- helpers
            def client(self) -> str:
                peer = self.client_address[0]
                if peer in ("127.0.0.1", "::1"):  # behind the tunnel: the address cloudflared saw
                    return self.headers.get("CF-Connecting-IP") or (self.headers.get("X-Forwarded-For") or peer).split(",")[0].strip()
                return peer

            def secure(self) -> bool:
                return (self.headers.get("X-Forwarded-Proto") or "").lower() == "https"

            def send_json(self, status: int, body, headers=()) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                for name, value in headers:
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def send_bytes(self, kind: str, data: bytes, headers=()) -> None:
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                for name, value in headers:
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def body(self) -> dict:
                raw = self.read_body(MAX_BODY)
                try:
                    data = json.loads(raw or b"{}")
                except ValueError:
                    raise ValueError("not JSON") from None
                if not isinstance(data, dict):
                    raise ValueError("not an object")
                return data

            def signed_in(self) -> bool:
                jar = {}
                for part in (self.headers.get("Cookie") or "").split(";"):
                    name, _, value = part.strip().partition("=")
                    jar[name] = value
                return terminal._cookie_ok(jar.get(COOKIE, ""))

            def same_origin(self) -> bool:
                origin = self.headers.get("Origin")
                return not origin or urllib.parse.urlsplit(origin).netloc == self.headers.get("Host")

            # -- routes
            def do_GET(self):
                path = urllib.parse.urlsplit(self.path).path
                if path == "/":
                    return self.static(PAGE, "text/html; charset=utf-8")
                if path.startswith("/vendor/xterm/"):
                    name = os.path.basename(path)
                    return self.static(os.path.join(VENDOR, name), mimetypes.guess_type(name)[0] or "application/octet-stream")
                if path.startswith("/ws/"):
                    return self.websocket(path[4:])
                if not self.signed_in():
                    return self.send_json(401, {"error": "login"})
                if path == "/api/state":
                    recent = terminal.app.opencode_folders()
                    models = terminal.models()
                    return self.send_json(200, {"models": models, "recent": recent,
                                                "sessions": [s.view() for s in terminal._sessions.values()],
                                                "ready": terminal.app.supervisor.status().get("model_id"),
                                                # claude_code.model when it is one of the models: the page chooses it before
                                                # the model it stored
                                                "brain": opencode.brain(terminal.app.config, {m["id"]: m for m in models})})
                self.send_json(404, {"error": "not found"})

            def do_POST(self):
                path = urllib.parse.urlsplit(self.path).path
                if not self.same_origin():
                    return self.send_json(403, {"error": "origin"})
                try:
                    body = self.body()
                except ValueError as error:
                    return self.send_json(400, {"error": str(error)})
                if path == "/login":
                    client = self.client()
                    wait = terminal._blocked(client)
                    if wait:
                        return self.send_json(429, {"error": "too many wrong passwords", "retry_in": int(wait) + 1})
                    if not terminal._check_password(body.get("password")):
                        terminal._failed(client)
                        time.sleep(1.0)
                        return self.send_json(401, {"error": "wrong password"})
                    cookie = "%s=%s; Path=/; Max-Age=%d; HttpOnly; SameSite=Strict%s" % (
                        COOKIE, terminal._cookie(), COOKIE_DAYS * 86400, "; Secure" if self.secure() else "")
                    return self.send_json(200, {"ok": True}, [("Set-Cookie", cookie)])
                if path == "/logout":
                    return self.send_json(200, {"ok": True}, [("Set-Cookie", "%s=; Path=/; Max-Age=0" % COOKIE)])
                if not self.signed_in():
                    return self.send_json(401, {"error": "login"})
                if path == "/api/sessions":
                    try:
                        return self.send_json(201, terminal.create(body.get("folder") or "~", body.get("model"),
                                                                   int(body.get("rows") or 30), int(body.get("cols") or 100)))
                    except (ValueError, OSError) as error:
                        return self.send_json(400, {"error": str(error)})
                self.send_json(404, {"error": "not found"})

            def do_DELETE(self):
                path = urllib.parse.urlsplit(self.path).path
                if not (self.same_origin() and self.signed_in()):
                    return self.send_json(401, {"error": "login"})
                if path.startswith("/api/sessions/") and terminal.close(path.rsplit("/", 1)[1]):
                    return self.send_json(200, {"ok": True})
                self.send_json(404, {"error": "not found"})

            def static(self, path: str, kind: str) -> None:
                try:
                    with open(path, "rb") as stream:
                        data = stream.read()
                except OSError:
                    return self.send_json(404, {"error": "not found"})
                # a page holds its own script: kept by a browser, it would go on running the one from before an update of the launcher
                self.send_bytes(kind, data, [("Cache-Control", "no-store" if path == PAGE else "max-age=86400")])

            def websocket(self, sid: str) -> None:
                session = terminal.session(sid)
                key = self.headers.get("Sec-WebSocket-Key")
                if (self.headers.get("Upgrade") or "").lower() != "websocket" or not key:
                    return self.send_json(400, {"error": "websocket only"})
                if not (self.signed_in() and self.same_origin()):
                    return self.send_json(401, {"error": "login"})
                if session is None:
                    return self.send_json(404, {"error": "no such session"})
                self.send_response(101, "Switching Protocols")
                self.send_header("Upgrade", "websocket")
                self.send_header("Connection", "Upgrade")
                self.send_header("Sec-WebSocket-Accept", ws_accept(key))
                self.end_headers()
                self.wfile.flush()
                self.close_connection = True
                client = Client(self.connection)
                self.connection.settimeout(WS_IDLE_S)  # it also bounds a send to a page that stopped reading
                session.attach(client)
                try:
                    while client.open:
                        try:
                            opcode, payload = ws_read(self.rfile)
                        except socket.timeout:  # between two messages (one inside a message ends the link)
                            client.send(9, b"")
                            # a file object that has timed out refuses every later read: a fresh one on the same socket reads on
                            self.rfile.close()
                            self.rfile = self.connection.makefile("rb")
                            continue
                        if opcode == 8:
                            break
                        if opcode == 9:
                            client.send(10, payload)
                        elif opcode in (1, 2):
                            session.handle(payload)
                except (EOFError, ValueError, OSError):
                    pass
                finally:
                    client.close()
                    session.detach(client)

        return Handler

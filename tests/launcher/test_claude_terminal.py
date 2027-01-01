import http.client
import io
import json
import os
import socket
import struct
import threading
import time
import unittest
from unittest import mock

from firemine import claudeterm, config, opencode

from . import fixtures, helpers, ports
from .test_httpd import ServerTest

KEY = "dGhlIHNhbXBsZSBub25jZQ=="

def next_frame(stream) -> tuple:
    """(opcode, payload) of the next frame the server sends; EOFError when it closed the connection."""
    head = stream.read(2)
    if len(head) < 2:
        raise EOFError
    first, second = head
    size = second & 0x7F
    size = struct.unpack("!H", stream.read(2))[0] if size == 126 else struct.unpack("!Q", stream.read(8))[0] if size == 127 else size
    return first & 0x0F, stream.read(size)


def masked(opcode: int, payload: bytes) -> bytes:
    mask = b"\x01\x02\x03\x04"
    size = len(payload)
    head = (struct.pack("!BB", 0x80 | opcode, 0x80 | size) if size < 126 else struct.pack("!BBH", 0x80 | opcode, 0x80 | 126, size)
            if size < 65536 else struct.pack("!BBQ", 0x80 | opcode, 0x80 | 127, size))
    return head + mask + bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))


class WebSocketTest(unittest.TestCase):
    def test_accept_key_of_the_rfc(self):
        self.assertEqual(claudeterm.ws_accept(KEY), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")

    def test_client_frames_are_read_unmasked_and_joined(self):
        text = json.dumps({"t": "i", "d": "x" * 200}).encode()  # 2-byte length
        self.assertEqual(claudeterm.ws_read(io.BytesIO(masked(1, text))), (1, text))
        first = bytes([0x01, 0x82]) + b"\x01\x02\x03\x04" + bytes(b ^ m for b, m in zip(b"ab", b"\x01\x02"))
        rest = bytes([0x80, 0x81]) + b"\x01\x02\x03\x04" + bytes([ord("c") ^ 1])
        self.assertEqual(claudeterm.ws_read(io.BytesIO(first + rest)), (1, b"abc"))  # a fragmented message
        with self.assertRaises(ValueError):
            claudeterm.ws_read(io.BytesIO(bytes([0x81, 0x01, 0x41])))  # a client frame must be masked
        with self.assertRaises(EOFError):
            claudeterm.ws_read(io.BytesIO(b""))
        self.assertEqual(claudeterm.ws_frame(2, b"hi"), b"\x82\x02hi")

    def test_a_big_frame_to_a_slow_page_is_not_cut_by_the_timeout(self):
        """The timeout bounds each 64 KiB slice, not the whole frame: 2 MiB to a page that reads slowly but
        steadily arrives whole, one to a page that stopped reading ends the link."""
        frame = os.urandom(2 << 20)
        ours, theirs = socket.socketpair()
        with ours, theirs:
            ours.settimeout(1.0)
            client, got = claudeterm.Client(ours), bytearray()

            def drain():
                while len(got) < len(frame) + 10:
                    chunk = theirs.recv(65536)
                    if not chunk:
                        return
                    got.extend(chunk)
                    time.sleep(0.08)  # 2 MiB take more than 2 s: far over the 1 s timeout
            reader = threading.Thread(target=drain)
            started = time.time()
            reader.start()
            client.send(2, frame)
            reader.join(10)
            self.assertGreater(time.time() - started, 1.2)
            self.assertTrue(client.open)
            self.assertEqual(bytes(got[-len(frame):]), frame)
            client.close()
        ours, theirs = socket.socketpair()
        with ours, theirs:
            ours.settimeout(1.0)
            client, started = claudeterm.Client(ours), time.time()
            client.send(2, frame)  # nobody reads
            while client.open and time.time() - started < 5:
                time.sleep(0.05)
            self.assertFalse(client.open)
            self.assertLess(time.time() - started, 2.5)

    def test_a_slow_page_holds_up_nobody(self):
        """A send only queues: the session's thread goes on while the page reads slowly. The frames arrive whole and in
        order, and a page that falls more than MAX_BACKLOG behind the frame being written is closed."""
        big = os.urandom(3 << 20)  # over the bound alone: the first frame always goes
        with mock.patch.object(claudeterm, "MAX_BACKLOG", 1 << 20):
            ours, theirs = socket.socketpair()
            with ours, theirs:
                ours.settimeout(5.0)
                client, started = claudeterm.Client(ours), time.time()
                client.send(2, big)
                for k in range(3):
                    client.send(1, b"%d" % k)
                self.assertLess(time.time() - started, 0.5)  # nobody has read a byte yet
                expected = claudeterm.ws_frame(2, big) + b"".join(claudeterm.ws_frame(1, b"%d" % k) for k in range(3))
                got = bytearray()
                while len(got) < len(expected):
                    got.extend(theirs.recv(1 << 16))
                self.assertEqual(bytes(got), expected)
                self.assertTrue(client.open)
                client.close()
            ours, theirs = socket.socketpair()
            with ours, theirs:
                ours.settimeout(5.0)
                client = claudeterm.Client(ours)
                client.send(2, big)  # being written, nobody reads: what queues behind it passes the bound
                client.send(2, os.urandom(1 << 19))
                self.assertTrue(client.open)
                client.send(2, os.urandom(1 << 19))
                self.assertFalse(client.open)
                theirs.settimeout(5.0)
                while theirs.recv(1 << 16):  # the socket is shut: the page sees the end and comes back
                    pass

    def test_a_read_that_times_out_inside_a_message_ends_the_link(self):
        """Before a message's first byte a timeout leaves the stream where it was, and the server reads on; inside a
        message the bytes already read are lost with it, and what follows would be read as frames."""
        frame = masked(1, b"x" * 300)
        for sent, raised in ((b"", socket.timeout), (frame[:1], EOFError), (frame[:12], EOFError),
                             (frame + frame[:1], EOFError)):
            ours, theirs = socket.socketpair()
            with ours, theirs, ours.makefile("rb") as stream:
                ours.settimeout(0.2)
                theirs.sendall(sent)
                if sent.startswith(frame):
                    self.assertEqual(claudeterm.ws_read(stream), (1, b"x" * 300))  # the next one stalls after its first byte
                with self.assertRaises(raised):
                    claudeterm.ws_read(stream)


class ClaudeCodeEnvironmentTest(unittest.TestCase):
    def test_a_blocking_wait_and_a_slow_request_get_two_hours(self):
        """overgear's `wait` holds one tool call for a whole series and the local model's next request waits for the GPU
        to be released: Claude Code's own limits (10 minutes for a command, 10 for a request) would cut both."""
        env = opencode.claude_code_process_environment("http://x", "m", "t", 4096, env={"PATH": "/usr/bin"})
        self.assertEqual((env["BASH_MAX_TIMEOUT_MS"], env["API_TIMEOUT_MS"]), ("7200000", "7200000"))
        self.assertEqual(env["BASH_DEFAULT_TIMEOUT_MS"], "7200000")  # a `wait` the model gives no timeout is not killed at two minutes
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "4096")


class TerminalTest(ServerTest):
    """The page's server with a fake Claude Code: login, sessions on a pseudo-terminal, a WebSocket in and out."""

    PASSWORD = "a-test-password"

    def setUp(self):
        super().setUp()
        self.claude = os.path.join(self.dir, "claude")
        with open(self.claude, "w") as stream:
            stream.write('#!/bin/sh\necho "MODEL=$ANTHROPIC_MODEL CTX=$CLAUDE_CODE_MAX_CONTEXT_TOKENS '
                         'TOKEN=$ANTHROPIC_AUTH_TOKEN PWD=$PWD ARGS=$1"\ntrap \'echo "winch:$(stty size)"\' WINCH\n'
                         'read line\necho "got:$line"\nfor i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do sleep 1; done\n')
        os.chmod(self.claude, 0o755)
        self.project = os.path.join(self.dir, "project")
        os.makedirs(self.project)
        self.app.config["claude_code"] = {"bin": self.claude, "web": True, "web_port": ports.port_base("other"), "web_access": "local"}
        self.addCleanup(self.app.stop_claude_web)

    def web(self, method, path, body=None, cookie=None, **more):
        port = self.app.claude_terminal.port
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
        headers = {"Content-Type": "application/json", **more}
        if cookie:
            headers["Cookie"] = cookie
        connection.request(method, path, body=None if body is None else json.dumps(body), headers=headers)
        response = connection.getresponse()
        raw = response.read()
        connection.close()
        return response.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw), response

    def sign_in(self):
        status, _, response = self.web("POST", "/login", {"password": self.PASSWORD})
        self.assertEqual(status, 200)
        return response.getheader("Set-Cookie").split(";")[0]

    def open_page(self):
        status, view, _ = self.request("POST", "/api/claude-web", {"password": self.PASSWORD})
        self.assertEqual(status, 200, view)
        self.assertTrue(view["running"] and view["password_set"], view)
        return view

    def test_password_login_and_a_session_through_a_websocket(self):
        model = self.register_dense()
        view = self.open_page()
        self.assertEqual((view["access"], view["address"], view["installed"]), ("local", None, True))
        self.assertEqual(self.web("GET", "/")[0], 200)  # the page and the terminal widget need no login
        self.assertEqual(self.web("GET", "/vendor/xterm/xterm.js")[0], 200)
        self.assertEqual(self.web("GET", "/api/state")[0], 401)  # the rest does
        self.assertEqual(self.web("POST", "/api/sessions", {"folder": self.project, "model": model["id"]})[0], 401)
        self.assertEqual(self.web("POST", "/login", {"password": "wrong"})[0], 401)
        cookie = self.sign_in()
        self.assertIn("HttpOnly", self.web("POST", "/login", {"password": self.PASSWORD})[2].getheader("Set-Cookie"))
        status, state, _ = self.web("GET", "/api/state", cookie=cookie)
        self.assertEqual((status, [m["id"] for m in state["models"]]), (200, [model["id"]]))
        self.assertEqual(self.web("POST", "/api/sessions", {"folder": "/nonexistent", "model": model["id"]}, cookie)[0], 400)
        self.assertEqual(self.web("POST", "/api/sessions", {"folder": self.project, "model": "nope"}, cookie)[0], 400)
        status, session, _ = self.web("POST", "/api/sessions", {"folder": self.project, "model": model["id"]}, cookie)
        self.assertEqual((status, session["running"]), (201, True))
        output = self.talk(session["id"], cookie)
        context = self.request("GET", "/api/opencode")[1]["entry"]["models"][model["id"]]["limit"]["context"]
        self.assertIn("MODEL=%s CTX=%d TOKEN=firemine PWD=%s ARGS=--strict-mcp-config" % (model["id"], context, self.project), output)
        self.assertIn("got:ping", output)  # what the browser typed reached the process
        self.assertIn("winch:20 50", output)  # and a resize reached it as SIGWINCH, with the new size
        self.assertEqual(self.request("GET", "/api/opencode")[1]["recent"], [self.project])
        self.assertEqual(self.web("DELETE", "/api/sessions/" + session["id"], cookie=cookie)[0], 200)
        self.assertEqual(self.web("DELETE", "/api/sessions/" + session["id"], cookie=cookie)[0], 404)
        self.assertEqual(self.web("POST", "/logout", {})[0], 200)

    def talk(self, sid: str, cookie: str) -> str:
        with socket.create_connection(("127.0.0.1", self.app.claude_terminal.port), timeout=10) as sock:
            sock.sendall(("GET /ws/%s HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                          "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\nCookie: %s\r\n\r\n" % (sid, KEY, cookie)).encode())
            stream = sock.makefile("rb")
            self.assertIn(b"101", stream.readline())
            while stream.readline() not in (b"\r\n", b""):
                pass
            sock.sendall(masked(1, json.dumps({"t": "r", "r": 40, "c": 120}).encode()))
            sock.sendall(masked(1, json.dumps({"t": "i", "d": "ping\r"}).encode()))
            seen, deadline = b"", time.time() + 10
            while b"got:ping" not in seen and time.time() < deadline:
                first, second = stream.read(2)
                size = second & 0x7F
                size = struct.unpack("!H", stream.read(2))[0] if size == 126 else size
                payload = stream.read(size)
                if first & 0x0F == 2:
                    seen += payload
            sock.sendall(masked(1, json.dumps({"t": "r", "r": 20, "c": 50}).encode()))  # a phone's screen
            deadline = time.time() + 10
            while b"winch:20 50" not in seen and time.time() < deadline:
                first, second = stream.read(2)
                size = second & 0x7F
                size = struct.unpack("!H", stream.read(2))[0] if size == 126 else size
                payload = stream.read(size)
                if first & 0x0F == 2:
                    seen += payload
            return seen.decode("utf-8", "replace")

    def test_a_browser_asks_for_the_pages_at_every_visit_and_keeps_the_terminal_widget(self):
        """A page holds its own script. It was kept for a day once: a phone that had opened the page went on running the old one after an update of the launcher."""
        self.open_page()
        for path, kept in (("/", "no-store"), ("/vendor/xterm/xterm.js", "max-age=86400")):
            with self.subTest(path):
                status, _, response = self.web("GET", path)
                self.assertEqual((status, response.getheader("Cache-Control")), (200, kept))

    def test_state_names_the_brain(self):
        """`/api/state` says which model `claude_code.model` names, for the pages to select before their stored choice; a brain
        that is not a runnable registered model, or none, is null."""
        model = self.register_dense()
        self.open_page()
        cookie = self.sign_in()
        for brain, named in ((None, None), (model["id"], model["id"]), ("nope", None), ("", None)):
            self.app.config["claude_code"]["model"] = brain
            status, state, _ = self.web("GET", "/api/state", cookie=cookie)
            self.assertEqual(status, 200)
            self.assertIn("brain", state)
            self.assertEqual(state["brain"], named, brain)
            self.assertEqual([m["id"] for m in state["models"]], [model["id"]])
        del self.app.config["claude_code"]["model"]  # a configuration without the key (the key is only set by defaults())
        self.assertIsNone(self.web("GET", "/api/state", cookie=cookie)[1]["brain"])

    def test_the_brain_is_read_live(self):
        """A brain that a program writes in the configuration file is at once the one of the pages, of the Control Center's view and of its button: the launcher read the file when it started, and is not restarted."""
        first = self.register_dense()
        second = self.request("POST", "/api/models", {"path": fixtures.dense_gguf(self.dir, name="second.gguf", title="second")})[1]["model"]
        self.open_page()
        cookie = self.sign_in()

        def named():
            """The brain of the pages' state, that of the Control Center's view, and the model that Claude Code opens on when none is named."""
            entry = self.request("GET", "/api/opencode")[1]["entry"]["models"]
            return (self.web("GET", "/api/state", cookie=cookie)[1]["brain"], self.request("GET", "/api/claude-web")[1]["brain"],
                    opencode.default_model(self.app.config, entry, None))

        self.assertEqual(named(), (None, None, first["id"]))
        for model in (second["id"], first["id"]):
            config.write(self.app.config["config_file"], {"claude_code": {"model": model}})
            self.assertEqual(named(), (model, model, model))
        config.write(self.app.config["config_file"], {"claude_code": {"model": "gone"}})  # no registered model: the view says what the key names, and nothing starts on it
        self.assertEqual(named(), (None, "gone", first["id"]))
        config.write(self.app.config["config_file"], {"claude_code": {"model": None}})
        self.assertEqual(named(), (None, None, first["id"]))

    def test_a_websocket_needs_the_login_and_the_same_origin(self):
        model = self.register_dense()
        self.open_page()
        cookie = self.sign_in()
        session = self.web("POST", "/api/sessions", {"folder": self.project, "model": model["id"]}, cookie)[1]
        for headers, expected in (({}, b"401"), ({"Cookie": cookie, "Origin": "http://evil.example"}, b"401")):
            with socket.create_connection(("127.0.0.1", self.app.claude_terminal.port), timeout=10) as sock:
                request = ("GET /ws/%s HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                           "Sec-WebSocket-Key: %s\r\n" % (session["id"], KEY)) + "".join("%s: %s\r\n" % h for h in headers.items())
                sock.sendall((request + "\r\n").encode())
                self.assertIn(expected, sock.makefile("rb").readline())

    def upgrade(self, sock, sid, cookie):
        sock.sendall(("GET /ws/%s HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      "Sec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\nCookie: %s\r\n\r\n" % (sid, KEY, cookie)).encode())
        stream = sock.makefile("rb")
        self.assertIn(b"101", stream.readline())
        while stream.readline() not in (b"\r\n", b""):
            pass
        return stream

    def test_a_silent_page_is_pinged_and_its_link_stays_open(self):
        """The server pings a page that says nothing for a while; the read that timed out must not end the link. A message
        that stalls halfway ends it: the stream can no longer be followed."""
        model = self.register_dense()
        self.open_page()
        cookie = self.sign_in()
        session = self.web("POST", "/api/sessions", {"folder": self.project, "model": model["id"]}, cookie)[1]
        with mock.patch.object(claudeterm, "WS_IDLE_S", 0.2), \
                socket.create_connection(("127.0.0.1", self.app.claude_terminal.port), timeout=10) as sock:
            stream = self.upgrade(sock, session["id"], cookie)
            pings = 0
            while pings < 2:
                pings += next_frame(stream)[0] == 9
            sock.sendall(masked(1, json.dumps({"t": "i", "d": "ping\r"}).encode()))
            seen = b""
            while b"got:ping" not in seen:  # the link still carries both ways
                opcode, payload = next_frame(stream)
                seen += payload if opcode == 2 else b""
            sock.sendall(masked(1, json.dumps({"t": "i", "d": "fermo"}).encode())[:9])
            deadline = time.time() + 5  # a server that reads on pings for ever
            with self.assertRaises(EOFError):
                while time.time() < deadline:
                    next_frame(stream)  # what was on its way, then the end
        self.assertEqual(self.web("DELETE", "/api/sessions/" + session["id"], cookie=cookie)[0], 200)

    def test_what_the_page_leaves_of_a_body_is_not_the_next_request(self):
        """cloudflared sends every visitor's requests over one pool of connections. A visitor without the password sent a request that is refused unread, whose body was the beginning of another:
        the next one on the connection, the user's, was joined to it, and its cookie allowed what the body asked for."""
        self.open_page()
        cookie = self.sign_in()
        body = "DELETE /api/sessions/abc HTTP/1.1\r\nX-Pad: "
        length = "Content-Length: %d\r\n" % len(body)
        owners = "GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nCookie: %s\r\n\r\n" % cookie
        closed_sessions = []
        with mock.patch.object(self.app.claude_terminal, "close", side_effect=lambda sid: closed_sessions.append(sid) or True):
            for what, head, sent, status in (
                    ("another site's request", "POST /x HTTP/1.1\r\nOrigin: http://evil.example\r\n" + length, body, 403),
                    ("a body over the limit", "POST /login HTTP/1.1\r\nContent-Length: 70000\r\n", body, 400),
                    ("a GET with a body", "GET /api/state HTTP/1.1\r\n" + length, body, 401),
                    ("a DELETE with a body", "DELETE /api/sessions/x HTTP/1.1\r\n" + length, body, 401),
                    ("two lengths", "POST /logout HTTP/1.1\r\nContent-Length: 0\r\n" + length, body, 400),
                    ("a chunked body", "POST /logout HTTP/1.1\r\nTransfer-Encoding: chunked\r\n", "2\r\n{}\r\n0\r\n\r\n", 400)):
                with self.subTest(what):
                    answers, closed = helpers.raw_exchange(self.app.claude_terminal.port, (head + "Host: 127.0.0.1\r\n\r\n" + sent + owners).encode())
                    self.assertEqual(([int(answer.split(b" ", 2)[1]) for answer in answers], closed), ([status], True), answers)
                    self.assertIn(b"\r\nConnection: close\r\n", answers[0])
        self.assertEqual(closed_sessions, [])
        # bodies that were read leave the connection as it was
        out = "POST /logout HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 2\r\n\r\n{}"
        answers, _ = helpers.raw_exchange(self.app.claude_terminal.port, (out + out + owners).encode(), quiet_s=1.0)
        self.assertEqual([int(answer.split(b" ", 2)[1]) for answer in answers], [200, 200, 200])

    @staticmethod
    def ended(connection, seconds: float = 5.0) -> bool:
        """Whether the server ends this connection within `seconds`; what it still says is dropped."""
        connection.settimeout(seconds)
        try:
            while connection.recv(65536):
                pass
        except ConnectionResetError:
            pass
        except TimeoutError:
            return False
        return True

    def test_a_restart_of_the_page_and_a_new_password_end_the_links_already_open(self):
        """The cookie of a WebSocket is looked at once, when it opens. A device that should no longer have access (a new password, a page on the network put back on this computer alone) went on typing
        in its session. The sessions themselves go on: whoever is still let in finds them."""
        model = self.register_dense()
        self.open_page()
        session = self.web("POST", "/api/sessions", {"folder": self.project, "model": model["id"]}, self.sign_in())[1]
        self.app.config["opencode"] = {**(self.app.config.get("opencode") or {}), "cloudflared": os.path.join(self.dir, "none")}
        for what, change, answered, signed_in in (
                ("another access", {"access": "local"}, 200, True), ("a new password", {"password": "another-test-password"}, 200, False),
                ("a new password in a request that is refused", {"password": "a-third-test-password", "access": "public"}, 409, False)):
            with self.subTest(what):
                cookie, port = self.sign_in(), self.app.claude_terminal.port
                with socket.create_connection(("127.0.0.1", port), timeout=10) as link, socket.create_connection(("127.0.0.1", port), timeout=10) as kept:
                    self.upgrade(link, session["id"], cookie)
                    kept.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")  # a connection a browser keeps for its next request
                    self.assertIn(b"200", kept.recv(15))
                    self.assertEqual(self.request("POST", "/api/claude-web", change)[0], answered)
                    self.assertEqual((self.ended(link), self.ended(kept)), (True, True))
                self.assertEqual(self.web("GET", "/api/state", cookie=cookie)[0], 200 if signed_in else 401)
                self.assertIsNone(self.app.claude_terminal.session(session["id"]).exit_code)
                self.PASSWORD = change.get("password", self.PASSWORD)
        self.assertEqual([s["id"] for s in self.web("GET", "/api/state", cookie=self.sign_in())[1]["sessions"]], [session["id"]])

    def test_wrong_passwords_lock_the_client_out(self):
        self.open_page()
        with mock.patch.object(claudeterm.time, "sleep"):
            for _ in range(claudeterm.FAILURES):
                self.assertEqual(self.web("POST", "/login", {"password": "no"})[0], 401)
            status, payload, _ = self.web("POST", "/login", {"password": self.PASSWORD})
        self.assertEqual(status, 429)  # even the right one, for a while
        self.assertGreater(payload["retry_in"], 0)

    def test_the_access_needs_a_password_and_a_public_one_cloudflared(self):
        status, payload, _ = self.request("POST", "/api/claude-web", {"access": "lan"})
        self.assertEqual((status, self.error_code(payload)), (409, "password_missing"))
        self.assertEqual(self.request("POST", "/api/claude-web", {"password": "short"})[0], 400)
        self.assertEqual(self.request("POST", "/api/claude-web", {"access": "everyone"})[0], 400)
        self.app.config["opencode"] = {**(self.app.config.get("opencode") or {}), "cloudflared": os.path.join(self.dir, "none")}
        self.open_page()
        status, payload, _ = self.request("POST", "/api/claude-web", {"access": "public"})
        self.assertEqual((status, self.error_code(payload)), (409, "cloudflared_missing"))
        self.cloudflared()
        self.app.claude_terminal.tunnel.name_known = lambda host: True
        status, view, _ = self.request("POST", "/api/claude-web", {"access": "public"})
        self.assertEqual((status, view["access"]), (200, "public"))
        self.assertEqual(self.public_view()["address"], self.PUBLIC)
        status, view, _ = self.request("POST", "/api/claude-web", {"access": "lan"})
        self.assertEqual((view["access"], view["address"] is None or view["address"].startswith("http://")), ("lan", True))

    PUBLIC = "https://quiet-river-test.trycloudflare.com/"

    def cloudflared(self, after="sleep 60"):
        """A cloudflared that connects at once, then does `after`."""
        tunnel = os.path.join(self.dir, "cloudflared")
        with open(tunnel, "w") as stream:
            stream.write('#!/bin/sh\necho "%s"\necho "Registered tunnel connection"\n%s\n' % (self.PUBLIC.rstrip("/"), after))
        os.chmod(tunnel, 0o755)
        self.app.config["opencode"] = {**(self.app.config.get("opencode") or {}), "cloudflared": tunnel}

    def public_view(self):
        """The page's view once it has a public address or says why there is none."""
        found = []
        self.assertTrue(helpers.wait_until(lambda: found.append(self.request("GET", "/api/claude-web")[1]) or found[-1]["address"] or found[-1]["error"]))
        return found[-1]

    def test_a_public_address_is_given_out_when_its_name_can_be_found_however_late(self):
        """On 2026-12-22 Cloudflare took more than three minutes to publish the name of a new tunnel, and the launcher gave the address up after 45 seconds, for as long as it ran."""
        self.open_page()
        self.cloudflared()
        asked, known = [], []
        self.app.claude_terminal.tunnel.name_known = lambda host: asked.append(host) or bool(known)
        with mock.patch.object(claudeterm, "NAME_POLL_S", 0.02):
            status, view, _ = self.request("POST", "/api/claude-web", {"access": "public"})
            self.assertEqual((status, view["access"], view["address"], view["error"]), (200, "public", None, None))
            self.assertTrue(helpers.wait_until(lambda: len(asked) > 5))
            view = self.request("GET", "/api/claude-web")[1]
            self.assertEqual((view["address"], view["error"]), (None, None))  # not given out: a phone that asks too early remembers that the name is not there
            known.append(True)
            view = self.public_view()
        self.assertEqual((view["address"], view["error"], set(asked)), (self.PUBLIC, None, {"quiet-river-test.trycloudflare.com"}))

    def test_a_name_that_is_waited_for_goes_with_its_tunnel(self):
        """The access is chosen again before the name of the first tunnel is there: its address never comes back, and nobody asks for it any more."""
        self.open_page()
        self.cloudflared()
        asked, known = [], []
        self.app.claude_terminal.tunnel.name_known = lambda host: asked.append(host) or bool(known)
        with mock.patch.object(claudeterm, "NAME_POLL_S", 0.02):
            self.request("POST", "/api/claude-web", {"access": "public"})
            self.assertTrue(helpers.wait_until(lambda: asked))
            self.request("POST", "/api/claude-web", {"access": "local"})
            known.append(True)
            waiting = [t for t in threading.enumerate() if t.name == "claude-web-name"]
            for thread in waiting:
                thread.join(helpers.patient(5))
            view = self.request("GET", "/api/claude-web")[1]
        self.assertEqual((view["access"], view["address"], view["error"], [t.is_alive() for t in waiting]), ("local", None, None, [False] * len(waiting)))

    def test_a_tunnel_that_ends_before_its_name_is_there_says_so(self):
        self.open_page()
        self.cloudflared(after="sleep 0.3; echo the edge closed it; exit 3")
        self.app.claude_terminal.tunnel.name_known = lambda host: False
        with mock.patch.object(claudeterm, "NAME_POLL_S", 0.02):
            self.request("POST", "/api/claude-web", {"access": "public"})
            view = self.public_view()
        self.assertEqual((view["running"], view["address"]), (True, None))
        self.assertRegex(view["error"], "cloudflared ended with code 3: .*the edge closed it")

    def test_speed_of_the_last_request_from_the_engine_log(self):
        self.assertEqual(self.request("GET", "/api/speed")[1]["tok_s"], None)  # no engine
        model = self.register_dense()
        self.start_engine(model["id"])
        log = self.supervisor.status()["log_file"]
        with open(log, "a") as stream:  # llama.cpp's lines, two requests; Strata's line after
            stream.write("0.46 I slot print_timing: id  0 | task 0 | prompt eval time =      97.49 ms /    16 tokens (    6.09 ms per token,   164.12 tokens per second)\n"
                         "0.46 I slot print_timing: id  0 | task 0 |        eval time =      88.82 ms /    30 tokens (    3.06 ms per token,   326.50 tokens per second)\n"
                         "0.47 I slot print_timing: id  0 | task 9 |        eval time =    1000.00 ms /   300 tokens (    3.33 ms per token,   300.00 tokens per second)\n")
        view = self.request("GET", "/api/speed")[1]
        self.assertEqual((view["tok_s"], view["tokens"], view["prompt_tok_s"]), (300.0, 300, 164.12))
        with open(log, "a") as stream:
            stream.write("[strata] done: 128 tokens in 1 s (103.9 tok/s) (length, cancel=False), expert cache 97.3% hit\n")
        view = self.request("GET", "/api/speed")[1]
        self.assertEqual((view["tok_s"], view["tokens"]), (103.9, 128))
        with open(log, "a") as stream:  # a request that failed after a long prompt says nothing about the decode speed
            stream.write("[strata] done: 806 tokens in 91 s (20.7 tok/s) (error, cancel=False)\n")
        self.assertEqual(self.request("GET", "/api/speed")[1]["tok_s"], 103.9)
        with open(log, "a") as stream:  # the request that is running: its progress line
            stream.write("[strata] thinking: 16329 of max 32000 tokens, 58.4 tok/s, 333 s\n")
        view = self.request("GET", "/api/speed")[1]
        self.assertEqual((view["tok_s"], view["tokens"]), (58.4, 16329))
        with open(log, "a") as stream:  # the next request's first token: the server's 0.25 s floor, not a rate
            stream.write("[strata] reading the prompt: 1 of max 32000 tokens, 4.0 tok/s, 34 s\n")
        self.assertEqual(self.request("GET", "/api/speed")[1]["tok_s"], 58.4)
        with open(log, "a") as stream:  # thinking under a budget: the limit reads "budget B (max N)"
            stream.write("[strata] thinking: 12041 of budget 16384 (max 32000) tokens, 48.9 tok/s, 246 s\n")
        view = self.request("GET", "/api/speed")[1]
        self.assertEqual((view["tok_s"], view["tokens"]), (48.9, 12041))
        argv = self.supervisor.status()["argv"]
        context = int(argv[argv.index("-c") + 1]) if "-c" in argv else None
        self.assertEqual((view["name"], view["context"], view["steered"]), (model["name"], context, False))
        self.assertEqual((view["prompt_tokens"], view["reused"], view["drafts"]), (None, None, None))
        with open(log, "a") as stream:  # Strata's own line for a finished request: the prompt, the cache, the drafts
            stream.write("strata serve: prompt 35045 tokens = 16384 reused + 18661 read in 9696 ms (1924.5 tok/s), "
                         "581 generated in 7647 ms (76.0 tok/s), drafts accepted 287 of 526, 3 checkpoints\n")
        view = self.request("GET", "/api/speed")[1]
        self.assertEqual((view["prompt_tokens"], view["reused"], view["prompt_tok_s"], view["drafts"]),
                         (35045, 16384, 1924.5, [287, 526]))
        # the model is started again: its log goes on, and what the start before said of its speed is not this one's
        self.supervisor.stop(wait=True)
        self.start_engine(model["id"])
        self.assertEqual(self.supervisor.status()["log_file"], log)
        view = self.request("GET", "/api/speed")[1]
        self.assertEqual([view[key] for key in ("tok_s", "tokens", "prompt_tok_s", "prompt_tokens", "reused", "drafts")], [None] * 6)


if __name__ == "__main__":
    unittest.main()

"""Reverse proxy of /v1/* to the active engine, streaming the response as it arrives.

Hop-by-hop headers are dropped, Host is rewritten to the backend, and Origin/Referer are not
forwarded (the launcher already checked them; Strata refuses browser origins it does not know).
A response without a length (SSE, or Strata's close-delimited HTTP/1.0 replies) is relayed chunk
by chunk with a flush after each piece. A client that leaves ends its request at the engine, and an engine that
closes a stream before its end is one line of the launcher's log (`forward`).
"""
from __future__ import annotations

import contextlib
import http.client
import json
import socket
import threading

from . import efforts
from .engines.base import LOOPBACK

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "proxy-connection",
              "te", "trailer", "trailers", "transfer-encoding", "upgrade"}
NOT_FORWARDED = HOP_BY_HOP | {"host", "origin", "referer", "cookie", "content-length", "expect"}
CREDENTIALS = {"authorization", "x-api-key"}
CONNECT_TIMEOUT_S = 10.0
READ_TIMEOUT_S = 3600.0  # a long generation can be silent for a while (prompt processing)
CLIENT_POLL_S = 0.5  # how often a forwarded request looks whether its client is still there (Strata's own server looks as often)
PIECE = 64 * 1024


class BackendUnavailable(Exception):
    pass


class EngineCut(Exception):
    """The engine closed the connection before the end of its answer."""


SYSTEM_ROLES = ("system", "developer")


def late_system_to_user(path: str, body: bytes) -> bytes:
    """Chat templates such as Qwen3.8's refuse a system message after the first message (a 500 from the engine:
    "System message must be at the beginning"), and Claude Code sends such messages on every request: its environment
    and hook context after the first user message, then one more after each tool result (a reminder with the tokens
    left). For /v1/messages and /v1/chat/completions a system or developer message after the first other message
    becomes a user message where it is; the leading system messages stay. (Strata's frontend also turns late system
    messages into user messages in place, `_late_system_to_user` in upstream's terminal/serve/frontend.py; it counts the
    Anthropic `system` field as the first message, so it converts the leading ones of `messages` as well.) In place,
    because Claude Code sends the earlier ones again unchanged: each request is then the previous one plus a tail,
    which the engines' prompt caches reuse. Merged into the system text instead, they changed the end of the system
    prompt on every request, and from the second request of a session on Strata reused none of the ~16,000 prompt
    tokens (2026-11-07). The request is returned as it came when it has none, or is not JSON."""
    if not (path.startswith("/v1/messages") or path.startswith("/v1/chat/completions")) or not body \
            or b'"role"' not in body:
        return body
    try:
        request = json.loads(body)
        messages = request["messages"]
        first_other = next((i for i, m in enumerate(messages) if m.get("role") not in SYSTEM_ROLES), len(messages))
        if not any(m.get("role") in SYSTEM_ROLES for m in messages[first_other:]):
            return body
        request["messages"] = [dict(m, role="user") if i > first_other and m.get("role") in SYSTEM_ROLES else m
                               for i, m in enumerate(messages)]
        return json.dumps(request).encode("utf-8")
    except (ValueError, KeyError, TypeError, AttributeError):
        return body


# The top-level keys that name the Strata engine's own settings. Strata's Python server takes the whole request body as the settings of the
# request. firemine drops every key that begins with this prefix: only the launcher may set them for the engine.
ENGINE_KEY_PREFIX = "strata_"


def without_engine_keys(body: bytes | None) -> tuple:
    """(body, names): the JSON request `body` without its top-level keys that begin with `ENGINE_KEY_PREFIX`, and the names that were dropped (empty when
    the body is returned as it came: no such key, no body, a body that is not a JSON object, or not JSON at all, which the engine refuses itself).
    Only the top level: the Strata server reads its settings there. The body is read as JSON always, not when it spells the prefix: a JSON key
    can be written with escapes (`\\u0073trata_...`) that no search of the bytes finds, and a body in UTF-16 or with a byte order mark is JSON to the
    server (`json.loads(body)` on bytes, `terminal/serve/server.py`), so it is read the same way here."""
    if not body:
        return body, []
    try:
        request = json.loads(body)  # the bytes, as Strata's server reads them: `json.loads` finds a BOM, UTF-16 and UTF-32 by itself
    except (UnicodeDecodeError, ValueError):
        return body, []
    if not isinstance(request, dict):
        return body, []
    dropped = [key for key in request if key.startswith(ENGINE_KEY_PREFIX)]
    if not dropped:
        return body, []
    return json.dumps({key: value for key, value in request.items() if key not in dropped}).encode("utf-8"), dropped


def names_effort(path: str, body: bytes | None) -> bool:
    """Whether `effort_to_template` has anything to do: a request to /v1/messages whose body says "effort" somewhere. A caller that has to
    look something up to pass its `words` asks this first."""
    return bool(body) and path.startswith("/v1/messages") and b'"effort"' in body


def effort_to_template(path: str, body: bytes, words: list[str]) -> bytes:
    """A /v1/messages request that names an `output_config.effort` (Claude Code's /effort) asks for it in the words of the chat template of the
    model that answers: `words` (`efforts.words`), the nearest of them (`efforts.nearest`), because a template may raise an exception for any
    other. The word goes in both places that an engine reads it from: `chat_template_kwargs.reasoning_effort`, which is the template's, and
    `output_config.effort`, which llama.cpp's server puts over it and refuses with an error when the template rejects it (Strata's server reads this one
    alone). Returned as it came when there is nothing to do: no word (the template lists none, or no registered model is served), a request that names no
    effort, that sets its own `reasoning_effort`, or that asks for no thinking (`none`, `off`: an engine turns it off by that word)."""
    if not words or not names_effort(path, body):
        return body
    try:
        request = json.loads(body)
        asked, kwargs = request.get("output_config") or {}, request.get("chat_template_kwargs") or {}
        word = efforts.nearest(asked.get("effort"), words)
        if word is None or "reasoning_effort" in kwargs or asked["effort"].lower() in efforts.NO_THINKING:
            return body
        request["output_config"] = {**asked, "effort": word}
        request["chat_template_kwargs"] = {**kwargs, "reasoning_effort": word}
        return json.dumps(request).encode("utf-8")
    except (ValueError, TypeError, AttributeError):
        return body


def _connection_tokens(headers) -> set:
    return {token.strip().lower() for token in (headers.get("Connection") or "").split(",") if token.strip()}


def request_headers(incoming, port: int, strip_credentials: bool) -> dict:
    dropped = NOT_FORWARDED | _connection_tokens(incoming) | (CREDENTIALS if strip_credentials else set())
    headers = {key: value for key, value in incoming.items() if key.lower() not in dropped}
    headers["Host"] = "%s:%d" % (LOOPBACK, port)
    return headers


@contextlib.contextmanager
def _hanging_up(engine: socket.socket, gone):
    """While the block runs, a thread of its own asks `gone()` every CLIENT_POLL_S whether the client has left; once it has, the event that the block gets is set and
    `engine`, the connection to the engine, is shut down, which ends whatever the block waits for on it."""
    left, done = threading.Event(), threading.Event()

    def watch():
        while not done.wait(CLIENT_POLL_S):
            if gone():
                left.set()
                with contextlib.suppress(OSError):  # the engine has closed it already
                    engine.shutdown(socket.SHUT_RDWR)
                return

    watcher = threading.Thread(target=watch, name="proxy-client-watch", daemon=True)
    watcher.start()
    try:
        yield left
    finally:
        done.set()
        watcher.join()


def forward(handler, headers: dict, body, port: int, gone) -> bool:
    """Send the request of `handler` (a BaseHTTPRequestHandler, whose body was read: `body`) to the engine on `port`, and write the engine's answer to its client.
    BackendUnavailable when the engine gives none. False when the client left before the end (`gone()`, asked from another thread, says that it has closed its connection).

    The thread that forwards cannot notice that by itself: it waits for the engine's next byte, which is minutes away while a long prompt is read or an answer that is not
    streamed is made, and only a write that fails tells it. The engines end a request whose client hangs up, but their client is the launcher: it hangs up in the client's
    place, or the engine goes on for nobody, the next request waits behind it, and a reservation of the GPU or a load of another model waits for it too.

    An engine that closes a stream before its end (it died, or it was stopped) is no fault of the launcher's: one line of its log says so (`handler.app.log`), and the client's
    connection is closed after what came, with no end of the stream."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=CONNECT_TIMEOUT_S)
    try:
        try:
            connection.connect()
        except OSError as error:
            raise BackendUnavailable(str(error)) from error
        with _hanging_up(connection.sock, gone) as left:
            try:
                with contextlib.closing(_ask(connection, handler.command, handler.path, headers, body)) as response:
                    relay(handler, response)
            except EngineCut as error:
                if not left.is_set():
                    handler.close_connection = True
                    handler.app.log("%s %s cut: the engine closed the stream before its end (%s)" % (handler.command, handler.path.split("?")[0], error))
            except (BackendUnavailable, http.client.HTTPException, OSError):
                if not left.is_set():
                    raise
        return not left.is_set()
    finally:
        connection.close()


def _ask(connection: http.client.HTTPConnection, method: str, target: str, headers: dict, body) -> http.client.HTTPResponse:
    """Send the request and wait for the head of the answer."""
    try:
        connection.request(method, target, body=body, headers=headers)
        connection.sock.settimeout(READ_TIMEOUT_S)
        return connection.getresponse()
    except (OSError, http.client.HTTPException) as error:
        raise BackendUnavailable(str(error)) from error


def _has_body(method: str, status: int) -> bool:
    return method != "HEAD" and status >= 200 and status not in (204, 304)


def relay(handler, response) -> None:
    """Write `response` to the client behind `handler` (a BaseHTTPRequestHandler)."""
    handler.send_response(response.status, response.reason)
    hop = HOP_BY_HOP | _connection_tokens(response.headers)
    for key, value in response.getheaders():
        if key.lower() not in hop and key.lower() != "content-length":
            handler.send_header(key, value)
    length = response.getheader("Content-Length")
    if not _has_body(handler.command, response.status):
        if handler.command == "HEAD" and length is not None:
            handler.send_header("Content-Length", length)
        handler.end_headers()
        return
    if length is not None and not response.chunked:
        handler.send_header("Content-Length", length)
        handler.end_headers()
        _copy(handler, response, chunked=False)
    elif handler.request_version == "HTTP/1.0":
        handler.close_connection = True
        handler.end_headers()
        _copy(handler, response, chunked=False)
    else:
        handler.send_header("Transfer-Encoding", "chunked")
        handler.end_headers()
        _copy(handler, response, chunked=True)


def _copy(handler, response, chunked: bool) -> None:
    out = handler.wfile
    while True:
        try:
            piece = response.read1(PIECE)
        except (http.client.IncompleteRead, ConnectionError) as error:  # of the read alone: a write that fails is the client's
            raise EngineCut(error) from error
        if not piece:
            break
        if chunked:
            out.write(b"%x\r\n%s\r\n" % (len(piece), piece))
        else:
            out.write(piece)
        out.flush()
    if chunked:
        out.write(b"0\r\n\r\n")
        out.flush()

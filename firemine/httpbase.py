"""What the request handlers of the launcher's two web servers share: the Control Center's (httpd.py) and the page's with Claude Code (claudeterm.py).

Both keep a connection open for the client's next request (HTTP/1.1), so both have to know that the request before it was read to its end. The bytes of a body that
nobody read are taken for the next request on the connection. A client's own next request then fails on them; behind cloudflared, which sends the requests of every
visitor over one pool of connections, what is left of one visitor's request is joined to another visitor's, and that one's cookie allows it.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler


class BodyError(ValueError):
    """A request body that was refused, and left unread: the `status` and the `code` to answer with."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


class RequestHandler(BaseHTTPRequestHandler):
    """A handler that uses a connection again only when the request on it was read whole: whichever code answers with some of the body unread (a refusal, a route that
    takes no body, a relayed answer), the answer says `Connection: close` and the connection ends after it."""

    protocol_version = "HTTP/1.1"
    body_left = False  # whether the request has a body that was not read

    def parse_request(self) -> bool:
        self.body_left = False  # `100 Continue` is sent from within the parse, and must not say that the connection ends
        if not super().parse_request():
            return False
        if self.request_version != "HTTP/0.9":  # which has no headers
            self.body_left = "Transfer-Encoding" in self.headers or self.headers.get_all("Content-Length", ["0"]) != ["0"]
        return True

    def end_headers(self) -> None:
        if self.body_left:
            self.send_header("Connection", "close")  # it sets close_connection too
        super().end_headers()

    def read_body(self, limit: int) -> bytes:
        """The whole body of the request; BodyError for one of more than `limit` bytes, or whose length is not one number in `Content-Length`."""
        if "Transfer-Encoding" in self.headers:
            raise BodyError(411, "length_required", "send the body with a Content-Length")
        lengths = self.headers.get_all("Content-Length", ["0"])
        if len(lengths) != 1 or not lengths[0].strip().isdecimal():
            raise BodyError(400, "bad_request", "invalid Content-Length")
        length = int(lengths[0])
        if length > limit:
            raise BodyError(413, "too_large", "the request body exceeds %d bytes" % limit)
        body = self.rfile.read(length) if length else b""
        self.body_left = False
        return body

    def foreign(self) -> bool:
        """Whether the browser says that a page of another site sent the request: its `Origin` has another host or port than the one that was asked (`Host`; behind the tunnel the scheme differs), or
        `Sec-Fetch-Site` says so, which a request with no `Origin` has too (a GET, such as a picture's). `same-site` is another port of this PC. What no page sent, a `curl` or an address that was
        typed, is not foreign."""
        origin = self.headers.get("Origin")
        return (origin is not None and origin.partition("://")[2] != self.headers.get("Host")) or self.headers.get("Sec-Fetch-Site") in ("cross-site", "same-site")

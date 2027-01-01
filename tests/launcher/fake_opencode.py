"""A stand-in for opencode 2, for launcher tests: `--version`, and `serve --hostname H --port P`.

The server keeps what the launcher uses of opencode 2.2.0's API (firemine/opencode.py, `Remote`):
- the page at / and any path outside /api, /auth: anyone may load it;
- /api/* only for user "opencode" with password $OPENCODE_PASSWORD (HTTP basic authentication), 401 otherwise;
- GET /api/info; POST /api/pair, whose code signs a browser in once at /auth/connect/<code> (302 to /, a cookie);
- sessions, as opencode keeps them: POST /api/session makes one in `location.directory`, else in the working folder,
  below `parentID` when given (and then with the parent's metadata); `time.created` and `time.updated`; GET
  /api/session?directory=&parentID=&limit= lists the latest first; GET .../<id>/message; PATCH .../<id> (a new
  title: `time.updated` moves); POST .../<id>/message, which stands for someone writing in the session; DELETE
  .../<id> deletes the sessions below it too.
Sessions are kept in $XDG_DATA_HOME/fake-opencode/sessions.json, one store per user like opencode's database, so the
next run finds them.
"""
import base64
import http.server
import json
import os
import secrets
import sys
import time
import urllib.parse


def store_path() -> str:
    data = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(data, "fake-opencode", "sessions.json")


def load() -> dict:
    try:
        with open(store_path()) as stream:
            return json.load(stream)
    except FileNotFoundError:
        return {}


def save(sessions: dict) -> None:
    os.makedirs(os.path.dirname(store_path()), exist_ok=True)
    with open(store_path(), "w") as stream:
        json.dump(sessions, stream)


def public(session: dict) -> dict:
    return {key: value for key, value in session.items() if key != "messages"}


def now() -> int:
    return time.time_ns() // 1000


class Server(http.server.BaseHTTPRequestHandler):
    codes = set()  # pairing codes not used yet

    def do_GET(self):
        self.route("GET")

    def do_POST(self):
        self.route("POST")

    def do_PATCH(self):
        self.route("PATCH")

    def do_DELETE(self):
        self.route("DELETE")

    def log_message(self, *args):
        pass

    def answer(self, status: int, body=None, headers=()) -> None:
        data = b"" if body is None else json.dumps(body).encode()
        self.send_response(status)
        for name, value in headers:
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def route(self, method: str) -> None:
        url = urllib.parse.urlsplit(self.path)
        parts = url.path.strip("/").split("/")
        if url.path.startswith("/auth/connect/"):
            if parts[-1] not in self.codes:
                return self.answer(401, {"message": "This pairing link expired or was already used."})
            self.codes.discard(parts[-1])
            return self.answer(302, None, [("Location", "/"), ("Set-Cookie", "opencode_session=fake; HttpOnly")])
        if parts[0] != "api":
            return self.answer(200, {"page": True})
        wanted = "Basic " + base64.b64encode(("opencode:" + os.environ["OPENCODE_PASSWORD"]).encode()).decode()
        if self.headers.get("Authorization") != wanted:
            return self.answer(401, {"_tag": "UnauthorizedError", "message": "Authentication required"})
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else {}
        sessions = load()
        if (method, parts) == ("GET", ["api", "info"]):
            return self.answer(200, {"version": "2.2.0", "pid": os.getpid(), "urls": [], "paths": {"tmp": "/tmp"}})
        if (method, parts) == ("POST", ["api", "pair"]):
            code = secrets.token_urlsafe(16)
            self.codes.add(code)
            return self.answer(200, {"code": code, "expires_in": 300})
        if (method, parts) == ("POST", ["api", "session"]):
            made = now()
            session = {"id": "ses_" + secrets.token_hex(6), "time": {"created": made, "updated": made},
                       "location": {"directory": (body.get("location") or {}).get("directory") or os.getcwd()},
                       "messages": []}
            parent = sessions.get(body.get("parentID") or "")
            if parent is not None:
                session["parentID"] = parent["id"]
            metadata = body.get("metadata") if body.get("metadata") is not None else (parent or {}).get("metadata")
            if metadata is not None:
                session["metadata"] = metadata
            sessions[session["id"]] = session
            save(sessions)
            return self.answer(200, {"data": public(session)})
        if (method, parts) == ("GET", ["api", "session"]):
            query = {name: values[0] for name, values in urllib.parse.parse_qs(url.query).items()}
            listed = [public(s) for s in reversed(list(sessions.values()))
                      if s["location"]["directory"] == query.get("directory", s["location"]["directory"])
                      and s.get("parentID") == query.get("parentID", s.get("parentID"))]
            return self.answer(200, {"data": listed[:int(query.get("limit", 50))], "cursor": {}})
        if parts[:2] == ["api", "session"] and len(parts) >= 3:
            session = sessions.get(parts[2])
            if session is None:
                return self.answer(404, {"_tag": "SessionNotFoundError"})
            if parts[3:] == [] and method == "DELETE":
                for gone in [parts[2]] + [s["id"] for s in sessions.values() if s.get("parentID") == parts[2]]:
                    del sessions[gone]
                save(sessions)
                return self.answer(204)
            if parts[3:] == [] and method == "PATCH":
                session["title"], session["time"]["updated"] = body.get("title"), now()
                save(sessions)
                return self.answer(204)
            if parts[3:] == ["message"] and method == "GET":
                return self.answer(200, {"data": session["messages"], "cursor": {}})
            if parts[3:] == ["message"] and method == "POST":
                session["messages"].append(body)
                session["time"]["updated"] = now()
                save(sessions)
                return self.answer(200, {"data": body})
        return self.answer(404, {"_tag": "NotFound"})


def main() -> None:
    if sys.argv[1:] == ["--version"]:
        print("opencode v2.2.0")
        return
    assert sys.argv[1] == "serve", sys.argv
    host, port = sys.argv[sys.argv.index("--hostname") + 1], int(sys.argv[sys.argv.index("--port") + 1])
    http.server.HTTPServer((host, port), Server).serve_forever()


if __name__ == "__main__":
    main()

"""Runs a page of firemine/gui under node, in the small browser of fake_browser.js, for test_gui_pages.py: the page's own HTML and scripts, the answers a
test gives in place of the launcher's, and the test's steps on the page."""
from __future__ import annotations

import html.parser
import json
import os
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
GUI = os.path.join(os.path.dirname(os.path.dirname(HERE)), "firemine", "gui")
# where npm's own installer puts it for one user, which a service's PATH leaves out
NODE = shutil.which("node") or shutil.which("node", path=os.path.expanduser("~/.local/bin"))
VOID = {"br", "col", "hr", "img", "input", "link", "meta", "source"}  # tags with no end


class _Tree(html.parser.HTMLParser):
    """The page as nested [tag, {attribute: value}, [children]], a child being a string or another such list."""

    def __init__(self):
        super().__init__()
        self.root = ["", {}, []]
        self._open = [self.root]

    def handle_starttag(self, tag, attrs):
        node = [tag, {name: value or "" for name, value in attrs}, []]
        self._open[-1][2].append(node)
        if tag not in VOID:
            self._open.append(node)

    def handle_startendtag(self, tag, attrs):  # <use .../>
        self._open[-1][2].append([tag, {name: value or "" for name, value in attrs}, []])

    def handle_endtag(self, tag):
        if self._open[-1][0] != tag:
            raise ValueError("</%s> at line %d closes <%s>" % (tag, self.getpos()[0], self._open[-1][0]))
        self._open.pop()

    def handle_data(self, data):
        self._open[-1][2].append(data)


def _scripts(children: list, page: str) -> list:
    """The page's scripts in order: the inline ones, and the files of /gui/. The others (xterm.js) have a stand-in in fake_browser.js."""
    found = []
    for child in children:
        if isinstance(child, str):
            continue
        tag, attributes, inside = child
        if tag != "script":
            found += _scripts(inside, page)
        elif "src" not in attributes:
            found.append({"name": page, "code": "".join(inside)})
        elif attributes["src"].startswith("/gui/"):
            name = attributes["src"][len("/gui/"):]
            with open(os.path.join(GUI, name), encoding="utf-8") as stream:
                found.append({"name": name, "code": stream.read()})
    return found


def run(page: str, api: dict, steps: str, **given):
    """Open `page` ("index.html"), do `steps` on it (JavaScript, with the names of `tools` in fake_browser.js) and give back what they return. `api` is the
    launcher's answers, by "METHOD /path"; `given` is for the steps, under that name. AssertionError with the stack when the page or a step throws."""
    tree = _Tree()
    with open(os.path.join(GUI, page), encoding="utf-8") as stream:
        tree.feed(stream.read())
    tree.close()
    children = tree.root[2]
    done = subprocess.run([NODE, os.path.join(HERE, "fake_browser.js")], capture_output=True, text=True, timeout=120, check=False,
                          input=json.dumps({"tree": children, "scripts": _scripts(children, page), "api": api, "steps": steps, "given": given}))
    if done.returncode or not done.stdout:
        raise AssertionError("node ended with code %d: %s" % (done.returncode, done.stderr[-2000:]))
    output = json.loads(done.stdout)
    if "error" in output:
        raise AssertionError("%s\n%s" % (output["error"], done.stderr[-2000:]))
    return output.get("result")

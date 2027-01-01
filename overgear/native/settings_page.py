#!/usr/bin/env python3
"""settings_page: whether docs/SETTINGS.md of a Strata tree is the page that its settings register gives.

    python3 -I -B overgear/native/settings_page.py <tree>

Strata generates the page from terminal/data/settings-register.json (`tools/settings_register.py --docs`), and `--check` of that tool compares the register with the engine and not
with the page. This program renders the page with the tree's own tool, writes nothing, and prints the lines that differ (`-` the page's, `+` the register's).

Exit code: 0 the page is the register's, 1 it is not."""

from __future__ import annotations

import difflib
import json
import os
import sys

SHOWN = 60  # lines of the difference


def difference(tree: str) -> tuple[list[str], int]:
    """(the lines that differ, how many lines the page has)."""
    sys.path.insert(0, os.path.join(tree, "tools"))
    import settings_register as tool
    wanted = tool.render_page(json.loads(tool.REGISTER.read_text(encoding="utf-8"))["settings"]).split("\n")
    found = (tool.ROOT / tool.SETTINGS_PAGE).read_text(encoding="utf-8").split("\n")
    return list(difflib.unified_diff(found, wanted, tool.SETTINGS_PAGE, "the page that the register gives", lineterm="", n=0)), len(found)


def main(arguments: list[str]) -> int:
    lines, size = difference(arguments[0])
    if lines:
        print("\n".join(lines[:SHOWN]))
        return 1
    print("the page is the register's: %d lines" % size)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

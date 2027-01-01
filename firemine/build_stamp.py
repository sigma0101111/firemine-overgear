"""What a build was made from (docs/multi-engine.md).

Each build script of the repository (`scripts/build-llama.sh`, `build-llama-next.sh`, `build-llama-fm.sh`, `build-strata.sh`, `build-strata-q4.sh`, `build-strata-nemochonk.sh`) fetches an upstream at the
commit named by its `PIN=` line and applies firemine's patches, `scripts/<family>-patches/*.patch`, to it. A pinned build makes its stamp first, before the checkout is prepared and
anything is compiled (so that it does not say what the directory holds when a long compile is over), and by the stamp of a build that is there it knows whether there is anything to
compile. The stamp is written when the build has succeeded, as `build-stamp.json` in the new folder of the backend, before the name of the build leads there
(`scripts/build-place.sh`): beside `bin/` for llama.cpp (the way it stores `architectures.txt`) and beside the `strata` executable for Strata:

    python3 -m firemine.build_stamp SCRIPT PATCH_DIR [BUILD_DIR] [--tool NAME[=PATH]]...    prints the stamp as JSON

The stamp is `{"pin", "patches", "script", "tools", "since"}`:

- `pin` is the commit of the script's `PIN=` line and `patches` the sha256 over every `*.patch` file of the directory, its name and its contents, in name order (the name, a NUL byte,
  the contents and a NUL byte, for each file);
- `script` is the sha256 of the script's code, its lines without the blank ones, the comment ones and the `PIN=` line (a bump rewrites that line and its comments as a routine step):
  a change of a flag, a target or a header rule changes it, a word in a comment does not;
- `tools` is the version of each compiler or tool the build uses, named by `--tool` (`NAME`, found on the path, or `NAME=PATH`, as the script found it): the first line of what
  `<tool> --version` prints, `missing` for a tool that is not there and `unreadable` for one that cannot say; a tool that is missing never fails the stamp;
- `since` is the time (ISO, with the machine's offset, whole seconds) from which engines built with this content have been what the build directory holds: now for a first build, for a
  build whose content differs in any of the four above, and for a build whose old stamp was no longer true, and the old stamp's `since` otherwise. A rebuild that gives the same content
  so keeps the time of the first one, and the campaigns measured since then stay known. The old stamp is read in `BUILD_DIR`, the build in use, and it was still true when no file of the
  build directory is newer than it: a build by hand (a file made after the script's last stamp) makes the content on the disk unknown, and it begins again. The build scripts put the
  time at which the name of the build changes place where this module says now: until then the engine of before answers.

The stamp says which source the binary beside it was made from, which the repository as it is now may not be (a pin moved, a patch added since). overgear's cookbook
(`overgear/cookbook.py`) reads it to know which engine a campaign measured. A tree build (`--tree`) has no stamp: it is a variant, not an engine. Only the standard library is used."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime

STAMP_FILE = "build-stamp.json"
# The `PIN=` line of a build script: forty hexadecimal digits at the start of a line, as `overgear.trees` reads it.
_PIN = re.compile(r"(?m)^PIN=([0-9a-f]{40})(?:\s|$)")
# How long a tool may take to say its version.
TOOL_SECONDS = 30
MISSING, UNREADABLE = "missing", "unreadable"


class StampError(ValueError):
    pass


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def script_digest(text: str) -> str:
    """The sha256 of the code of a build script: its lines without the blank ones, the ones that are comments and the `PIN=` line, one to a line."""
    code = [line for line in text.split("\n") if line.strip() and not line.lstrip().startswith("#") and not line.startswith("PIN=")]
    return hashlib.sha256(("\n".join(code) + "\n").encode("utf-8")).hexdigest()


def tool_version(spec: str) -> tuple:
    """(the name, the version) of a tool named `NAME` (found on the path) or `NAME=PATH` (an empty path: not there): the first line that `<tool> --version` prints, `MISSING` for a tool
    that is not there or is not executable, `UNREADABLE` for one that fails, prints nothing or cannot be run."""
    name, equals, path = spec.partition("=")
    found = (path if equals else shutil.which(name)) or ""
    if not found or not os.path.isfile(found) or not os.access(found, os.X_OK):
        return name, MISSING
    try:
        done = subprocess.run([found, "--version"], capture_output=True, text=True, timeout=TOOL_SECONDS, errors="replace")
    except (OSError, subprocess.SubprocessError):
        return name, UNREADABLE
    lines = [line.strip() for line in (done.stdout + "\n" + done.stderr).split("\n") if line.strip()] if done.returncode == 0 else []
    return name, lines[0] if lines else UNREADABLE


def _previous(build_dir: str | None) -> dict | None:
    """The stamp of `build_dir` as the last build left it, when it is still true: it is a stamp (the five keys, a `since` that is a time with an offset) and no file of the directory
    (the stamp itself and the file it is written through aside) is newer than it. None otherwise."""
    if build_dir is None:
        return None
    path = os.path.join(build_dir, STAMP_FILE)
    try:
        written = os.stat(path).st_mtime
        with open(path, encoding="utf-8") as handle:
            found = json.load(handle)
        if (not isinstance(found, dict) or set(found) != {"pin", "patches", "script", "tools", "since"} or not isinstance(found["tools"], dict)
                or not isinstance(found["since"], str) or datetime.fromisoformat(found["since"]).tzinfo is None):
            return None
        for directory, _, names in os.walk(build_dir):
            for name in names:
                if name in (STAMP_FILE, STAMP_FILE + ".new"):
                    continue
                if os.lstat(os.path.join(directory, name)).st_mtime > written:
                    return None
    except (OSError, ValueError):
        return None
    return found


def stamp(script: str, patch_dir: str, build_dir: str | None = None, tools=(), now: str | None = None) -> dict:
    """`{"pin", "patches", "script", "tools", "since"}` of the build script at `script`, the patch directory `patch_dir` and the `tools` (specs of `tool_version`). `since` is that of the
    stamp in `build_dir` when it is still true (`_previous`) and has the same pin, patches, script digest and tools, else `now` (default: the time of the call). StampError, naming the
    file, for a script that cannot be read or has no `PIN=` line and for a directory that cannot be listed or read; a tool that is missing is no error."""
    try:
        with open(script, encoding="utf-8") as handle:
            text = handle.read()
    except (OSError, ValueError) as error:
        raise StampError("cannot read the build script %s: %s" % (script, getattr(error, "strerror", None) or error)) from None
    found = _PIN.search(text)
    if not found:
        raise StampError("no PIN=<40 hex digits> line in %s" % script)
    digest = hashlib.sha256()
    try:
        for name in sorted(name for name in os.listdir(patch_dir) if name.endswith(".patch")):
            with open(os.path.join(patch_dir, name), "rb") as handle:
                digest.update(name.encode("utf-8") + b"\0" + handle.read() + b"\0")
    except OSError as error:
        raise StampError("cannot read the patches of %s: %s" % (patch_dir, error.strerror or error)) from None
    content = {"pin": found.group(1), "patches": digest.hexdigest(), "script": script_digest(text), "tools": dict(sorted(tool_version(spec) for spec in tools))}
    before = _previous(build_dir)
    same = before is not None and all(before[key] == content[key] for key in content)
    return {**content, "since": before["since"] if same else (_now() if now is None else now)}


def main(argv: list | None = None) -> int:
    """Print the stamp of the script, the patch directory and, when given, the build directory and the tools (`--tool`) named in `argv` as JSON; 1 and one line on stderr when it
    cannot be made, 2 for a mistake in the command line."""
    parser = argparse.ArgumentParser(prog="python3 -m firemine.build_stamp", description="Print what a build was made from, as JSON.")
    parser.add_argument("script", help="the build script (its PIN= line and its code)")
    parser.add_argument("patch_dir", metavar="patch-dir", help="the directory of firemine's patches that the script applies")
    parser.add_argument("build_dir", metavar="build-dir", nargs="?", help="the build directory: the stamp that is there, if it is still true, gives the time")
    parser.add_argument("--tool", action="append", default=[], metavar="NAME[=PATH]", help="a compiler or tool the build uses, its version is part of the stamp (repeatable)")
    try:
        args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as stop:
        return int(stop.code or 0)
    try:
        found = stamp(args.script, args.patch_dir, args.build_dir, args.tool)
    except StampError as error:
        print("build_stamp: %s" % error, file=sys.stderr)
        return 1
    print(json.dumps(found, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

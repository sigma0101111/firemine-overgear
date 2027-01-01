"""tools/dflash2_fetch.py - the DFlash2 drafter for `--draft dflash2`: a pinned download, checked, packed.

incoai/Qwen3.8-Flash-Next-DFlash2 (Apache-2.0) publishes the drafter as one bf16 safetensors file and its config.json. This
downloads both at one pinned revision and refuses a file whose size or SHA-256 is not that revision's, then makes the engine's
runtime file with tools/dflash2_pack.py: the Q4_0 pack (--q4_0), then its selector codebooks as Q4_0 rows (--convert-selector,
nazeshinjite's idea, 174 MiB less VRAM than bf16 codebooks). Both packs must come out as the pinned bytes: upstream Strata found
them byte-identical on every machine and numpy it tried (the pins are its strata_control/drafting.py's).

    python tools/dflash2_fetch.py fetch  [--out DIR]   # download (resumable), check, pack, check the pack
    python tools/dflash2_fetch.py verify [--out DIR]   # the files on disk against the pins (exit 3: one is missing or wrong)

DIR defaults to $XDG_DATA_HOME/firemine/strata/dflash2 (~/.local/share/...). It keeps config.json and model.safetensors (the
source, so another pack can be made without the network) and PACK_NAME, the file the engine reads:
`--draft dflash2 --draft-model DIR/PACK_NAME`. HF_ENDPOINT names a mirror; the pins still apply. Needs numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
import time
import urllib.error
import urllib.request

REPO = "incoai/Qwen3.8-Flash-Next-DFlash2"
REVISION = "a22a1744e85c17364dcc54a6a420af7135d4c7f6"
HF_ENDPOINT = (os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or "https://huggingface.co"
BASE_URL = "%s/%s/resolve/%s/" % (HF_ENDPOINT, REPO, REVISION)
FILES = (   # name, bytes, sha256 at REVISION (the repository's own LFS sizes and hashes)
    ("config.json", 1236, "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"),
    ("model.safetensors", 1206140008, "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f"),
)
Q4_PACK = ("qwen3.8-flash-next-dflash2.q4_0.pack", 522458112, "cda40d62d0eb8f37ed6e272142641a1d2f0de4a32f9e14d0416e7a71534849f1")
PACK = ("qwen3.8-flash-next-dflash2.q4_0-selq4.pack", 339694592, "4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd")
PACK_NAME = PACK[0]
BAD = 3            # `verify`'s exit code: a file is missing or wrong
CHUNK = 16 << 20


def default_out() -> str:
    data = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(data, "firemine", "strata", "dflash2")


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_pinned(path: str, size: int, sha: str) -> bool:
    return os.path.isfile(path) and os.path.getsize(path) == size and sha256_of(path) == sha


def open_range(url: str, start: int):
    """The file from byte `start`: a 206 that starts there, or (start 0) a 200. A server that ignores the Range header
    answers 200 with the whole file, which would be appended after the part already here: refused."""
    req = urllib.request.Request(url, headers={"User-Agent": "firemine-dflash2-fetch"})
    if start > 0:
        req.add_header("Range", "bytes=%d-" % start)
    r = urllib.request.urlopen(req, timeout=120)
    if start > 0 and (r.status != 206 or not (r.headers.get("Content-Range") or "").startswith("bytes %d-" % start)):
        r.close()
        raise IOError("the server ignored the resume request (HTTP %s, Content-Range %r)" % (r.status, r.headers.get("Content-Range")))
    return r


def download(name: str, size: int, sha: str, out: str, retries: int = 4) -> None:
    """DIR/name as the pinned bytes, resuming a partial file; a complete file with the wrong bytes is fetched again once."""
    path = os.path.join(out, name)
    part = path + ".part"
    if is_pinned(path, size, sha):
        return
    if os.path.exists(path):
        os.remove(path)
    for attempt in range(2):
        tries = 0
        while True:
            have = os.path.getsize(part) if os.path.exists(part) else 0
            if have > size:
                os.remove(part)
                have = 0
            if have == size:
                break
            try:
                start = have
                with open_range(BASE_URL + name, have) as r, open(part, "ab") as f:
                    last = time.monotonic()
                    while True:
                        block = r.read(CHUNK)
                        if not block:
                            break
                        f.write(block)
                        have += len(block)
                        if have > size:
                            break
                        if time.monotonic() - last > 5:
                            print("%s %.0f%% (%.0f of %.0f MB)" % (name, 100.0 * have / size, have / 1e6, size / 1e6), file=sys.stderr)
                            last = time.monotonic()
                if have == start:
                    raise IOError("the server sent no bytes")
                tries = 0
            except (OSError, urllib.error.URLError) as e:   # network errors are retried with a pause, then surfaced
                tries += 1
                if tries > retries:
                    raise SystemExit("%s: the download failed: %s" % (name, e))
                print("%s: %s; retrying" % (name, e), file=sys.stderr)
                time.sleep(2 ** tries)
        digest = sha256_of(part)
        if digest == sha:
            os.replace(part, path)
            print("%s: %d bytes, sha256 %s (pinned)" % (name, size, digest), file=sys.stderr)
            return
        os.remove(part)
        if attempt:
            raise SystemExit("%s: sha256 %s is not the pinned revision's %s: the download source sends other bytes" % (name, digest, sha))
        print("%s: wrong bytes (sha256 %s...), fetching it again" % (name, digest[:12]), file=sys.stderr)


def packer():
    """tools/dflash2_pack.py beside this file, loaded by path (this tool may run with python -I)."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dflash2_pack.py")
    spec = importlib.util.spec_from_file_location("dflash2_pack", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_pack(out: str) -> str:
    """DIR/PACK_NAME from the checked source, through the pinned Q4_0 pack; each pack is checked before it is used or kept."""
    final = os.path.join(out, PACK[0])
    if is_pinned(final, PACK[1], PACK[2]):
        return final
    pack = packer()
    say = lambda text: print(text, file=sys.stderr)
    q4 = os.path.join(out, Q4_PACK[0] + ".tmp")
    tmp = final + ".tmp"
    try:
        pack.pack(os.path.join(out, "model.safetensors"), os.path.join(out, "config.json"), q4, say=say, q4=True)
        if not is_pinned(q4, Q4_PACK[1], Q4_PACK[2]):
            raise SystemExit("the Q4_0 pack is not the pinned bytes (%d bytes, sha256 %s): numpy %s packs differently"
                             % (os.path.getsize(q4), sha256_of(q4), pack.np.__version__))
        pack.convert_selector_q4(q4, tmp, say=say)
        if not is_pinned(tmp, PACK[1], PACK[2]):
            raise SystemExit("the Q4_0-selector pack is not the pinned bytes (%d bytes, sha256 %s)" % (os.path.getsize(tmp), sha256_of(tmp)))
        os.replace(tmp, final)
    finally:
        for path in (q4, tmp):
            if os.path.exists(path):
                os.remove(path)
    print("%s: %d bytes, sha256 %s (pinned)" % (final, PACK[1], PACK[2]), file=sys.stderr)
    return final


def verify(out: str) -> list:
    """The names of the pinned files in DIR that are missing or wrong ([] when all are right)."""
    return [name for name, size, sha in FILES + (PACK,) if not is_pinned(os.path.join(out, name), size, sha)]


def fetch(out: str) -> str:
    os.makedirs(out, exist_ok=True)
    for name, size, sha in FILES:
        download(name, size, sha, out)
    return make_pack(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "verify"])
    ap.add_argument("--out", default=default_out())
    a = ap.parse_args()
    if a.cmd == "verify":
        bad = verify(a.out)
        for name in bad:
            print("DFlash2 file missing or wrong: %s" % os.path.join(a.out, name), file=sys.stderr)
        sys.exit(BAD if bad else 0)
    print(fetch(a.out))


if __name__ == "__main__":
    main()

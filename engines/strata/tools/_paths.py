"""tools/_paths.py - where the tools find llama.cpp's gguf-py (for the pack tools and the MTP packer).

Order: $STRATA_GGUF_PY, then the copy that upstream Strata's checkout carries (engine/third_party/strata-gguf-py, byte for
byte llama.cpp's gguf-py at 3cf03257) in the pinned checkout that scripts/build-strata.sh keeps at
<XDG cache>/firemine/strata, normally ~/.cache/firemine/strata.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def gguf_py() -> str:
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    for c in (os.environ.get("STRATA_GGUF_PY"), cache / "firemine" / "strata" / "engine" / "third_party" / "strata-gguf-py"):
        if c and (Path(c) / "gguf").is_dir():
            return str(c)
    sys.exit("llama.cpp's gguf-py was not found: run scripts/build-strata.sh (its checkout, ~/.cache/firemine/strata, carries "
             "it in engine/third_party/strata-gguf-py), or set STRATA_GGUF_PY")


def add_gguf_py() -> None:
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)

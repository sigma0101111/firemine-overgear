"""The check program `engines/strata/bench/ctest_cover.py` as a module, for the tests that read it (it is a script of the repository, not a package: standard library only,
run by overgear as `python3 -I`)."""

from __future__ import annotations

import importlib.util
import os
import sys

PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "engines", "strata", "bench", "ctest_cover.py")


def load():
    spec = importlib.util.spec_from_file_location("ctest_cover", PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ctest_cover"] = module
    spec.loader.exec_module(module)
    return module


ctest_cover = load()

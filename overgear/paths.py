"""Filesystem locations shared by the campaign tools and the GPU gate."""

from __future__ import annotations

import glob
import os
from collections.abc import Mapping


def _cache_home(env: Mapping[str, str] | None) -> str:
    """The cache directory, always absolute: a relative XDG_CACHE_HOME is invalid (XDG spec) and ignored."""
    env = os.environ if env is None else env
    xdg = env.get("XDG_CACHE_HOME", "")
    if os.path.isabs(xdg):
        return xdg
    return os.path.join(env.get("HOME") or os.path.expanduser("~"), ".cache")


def campaign_root(env: Mapping[str, str] | None = None) -> str:
    return os.path.join(_cache_home(env), "firemine", "overgear")


def lab_root(env: Mapping[str, str] | None = None) -> str:
    """Where the code jobs keep their trees, variants, batches and exams: `lab/` under the campaign root."""
    return os.path.join(campaign_root(env), "lab")


def job_files(root: str | None = None) -> list[str]:
    """The files `jobs/*.json` of every dossier under the campaign root: the campaigns, the duels, and the lab's batches, bumps, finds, upgrades, brains and nights, and the repairs of an engine. This is the only list of these places."""
    root = glob.escape(root or campaign_root())
    places = ("*", os.path.join("duels", "*"), *(os.path.join("lab", kind, "*") for kind in ("batches", "bumps", "finds", "upgrades", "brains", "nights")), os.path.join("lab", "mend"))
    return sorted({path for place in places for path in glob.glob(os.path.join(root, place, "jobs", "*.json"))})


def gpu_lock_path(env: Mapping[str, str] | None = None) -> str:
    return os.path.join(_cache_home(env), "firemine", "gpu-gate", "gpu.lock")

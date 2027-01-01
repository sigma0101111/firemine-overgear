#!/usr/bin/env python3
"""media-soak: clips in a row through a firemine launcher, with the engine's memory measured while they run.

It answers "does the engine's RAM stay flat over N clips, which pages grow and who holds them, where does a clip's time
go" and compares arms (A-B-B-A) by time and by picture. Standard-library Python 3 only, like the launcher; ffmpeg for
the start frames, the frame checksums, PSNR, SSIM, the worst frame's picture and the audio.

    python3 scripts/media-soak.py run --launcher http://127.0.0.1:18300 --model ID --prompts prompts.json \\
        --clips 20 --out RUN_DIR --label old [--api-key-file FILE] [--max-minutes 55] [--start-if-left S] \\
        [--stop-engine-at-end] \\
        [--frame-md5] [--state-dir DIR] [--hang-minutes 15] [--slow-load-mbps 100] [--slow-load-seconds 60] \\
        [--slow-load-flat-seconds 30] \\
        [--min-available-gib 3] [--max-swap-growth-gib 2] \\
        [--keep-going] [--interval 1] [--status-hz 10] [--smaps-every 15] [--comfy-every 5] [--gpu-pci 0000:03:00.0]
        [--note TEXT]
    python3 scripts/media-soak.py summary RUN_DIR            rebuild RUN_DIR/summary.md and ram.svg from its files
    python3 scripts/media-soak.py compare RUN_A RUN_B [...] [--out FILE] [--checksums-only]

`compare` and `run --frame-md5` decode whole clips with ffmpeg on the CPU (heavy): on a machine that others use too, run
`compare` at low priority, and `run` inside the command that holds the GPU.

run
---
Submits one job at a time (POST /api/media/jobs), follows it by id (GET /api/media/jobs/<id>), downloads the finished
file (GET /api/media/files/<file>), then submits the next. The prompts file is a JSON list, cycled for --clips N:

    [{"prompt": "...", "seed": 11, "width": 1280, "height": 704, "frames": 121, "sound": 1,
      "negative": "...", "image": null, "subjects": null}, ...]

Only "prompt" is required; "seed" defaults to 1000 + its index from 0 (the same seeds in every arm), the others to
the launcher's defaults. "image" gives the clip a start frame, sent in the model's "first" reference slot (GET
/api/models: settings.references; LTX-2.5 with its subject LoRA has five subject slots before it, so
reference_images = [null] * 5 + [image]):

    "first-frame-of:K"   the last frame of clip K of this run (1-based; negative is relative: -1 = the previous clip),
                         taken with ffmpeg as a JPEG small enough for the launcher's 1 MiB request body
    "<path>"             a PNG, JPEG or WebP file (relative to the prompts file); re-encoded as JPEG if too large

"subjects" gives the clip subject images: a list of PNG, JPEG or WebP paths (relative to the prompts file), sent in
the model's "subject" slots in order (reference_images = [subject 1, subject 2, ...]; the prompt names them as the
model does, "Image 1", ... for LTX-2.5), each re-encoded as JPEG when the images together would not fit in the
request body. Not together with "image": the launcher takes subjects or frames in one clip, not both.

A clip whose start frame or subject images cannot be made (its source clip failed, ffmpeg cannot read it) is
recorded as "skipped" with the reason, and the run goes on.

The tool never starts or stops an engine itself: the job makes the launcher start it, and the only engine stop is POST
/api/engine/stop, sent at the end with --stop-engine-at-end or after a safety abort, and only while /api/status shows
this run's model in the engine. It does not hold the launcher's queue: jobs of others that wait there go on by themselves.

Outputs in RUN_DIR (the directory must not exist or be empty). Every memory amount is in KiB (the kernel's "kB"),
under the kernel's own names; counters (oom_kill, pgmajfault, ...) are counts:

    meta.json      the run: label, --note, model, arguments, the launcher's engine status at the start, while the clips ran
                   ("engine_running") and at the end (its argv and environment tell the arms apart), how the run ended ("end": reason, exit code, message), the
                   sampler's own CPU time
    samples.jsonl  one line a second (--interval):
                     "engine"   the engine's pid (from /api/status, or <state_dir>/run/engine.json) and its process tree
                     "proc"     /proc/<pid>/status summed over the tree: VmRSS, VmHWM, VmLck, VmPin, VmSwap, RssAnon,
                                RssFile, RssShmem (cheap kernel counters, every sample)
                     "rollup"   /proc/<pid>/smaps_rollup summed over the tree: Rss, Pss, Anonymous, Locked, Swap,
                                Pss_Anon, Pss_File, Pss_Shmem. Walking the page tables costs CPU in proportion to the
                                resident size: it is read every sample while that costs under 1 % of a core, less often
                                otherwise (a sample without it has no "rollup")
                     "cgroup"   the engine's control group (/proc/<pid>/cgroup -> /sys/fs/cgroup/...; with the launcher's
                                engine scope, firemine-engine-<engine>-<n>.scope): memory.current, memory.peak,
                                memory.swap.current, memory.stat (anon, file, file_mapped, shmem, unevictable, kernel,
                                active_file, inactive_file, pgmajfault, workingset_refault_file), memory.events (oom,
                                oom_kill, max, high), memory.pressure (some/full avg10 and totals)
                     "meminfo"  /proc/meminfo: MemTotal, MemFree, MemAvailable, Cached, AnonPages, Mapped, Shmem,
                                Mlocked, Unevictable, SwapTotal, SwapFree, SUnreclaim, GPUActive and GPUReclaim (the
                                GPU driver's TTM pages: in no process and no cgroup)
                     "vmstat"   /proc/vmstat: oom_kill, pswpin, pswpout, pgmajfault
                     "gpu"      the discrete GPU's mem_info_vram_used and mem_info_gtt_used (sysfs of the card whose
                                device is --gpu-pci); GTT is system RAM the GPU maps, pinned for it
                     "comfy"    ComfyUI's /system_stats every --comfy-every s: torch_vram_total/free, vram_total/free,
                                ram_total/free
                     "job"      the running job's state, stage and step; "clip" the clip it belongs to
    peaks.jsonl    the highest memory of each interval between two marks (a clip's start and end, each node change
                   seen in the job, each model line of the engine's log): the cgroup's memory.peak through a descriptor
                   reset at each mark (the exact peak of each model swap), the 10 Hz Rss's highest, and VmHWM (reset
                   at each mark only with --reset-hwm; PeakMeter says why)
    status.jsonl   --status-hz times a second (10): RssAnon, RssFile, RssShmem, VmSwap of the tree and memory.current, the
                   cheapest readings there are, so that the seconds-long peaks of a model swap are seen; a line when
                   one moved by 64 MiB or more ("k": "d"), and each second the highest of each ("k": "m"); short keys
                   (FastSampler says which). Measured 2026-12-22: 0.26 ms of CPU a reading, 0.26 % of a core at 10 Hz
    smaps.jsonl    every --smaps-every s and at each clip's end: /proc/<pid>/smaps of the tree summed by mapping, the
                   top 15 by Rss ("top"), the rest and the total. This is the proof of which pages grow and who holds
                   them:
                     <name>.gguf, <name>.safetensors   pages of that weights file mapped by the engine (page cache: the
                                                       kernel can drop them and read them again)
                     [anon]          anonymous memory: malloc arenas, PyTorch's CPU tensors, copies of weights; it can
                                     only go to swap (and the engine scope has none)
                     [heap]          the brk heap (small malloc allocations)
                     /dev/kfd, /dev/dri/<node>   GPU driver mappings (ROCm's host-visible and pinned buffers); their
                                     "size" is mapped, their Rss often 0 (pfn mappings: see the cgroup and GTT instead)
                     [shm/memfd]     shared memory (/dev/shm, memfd, shared anonymous /dev/zero, SysV shm)
                     other files     libraries and other mapped files
                     [stack]/other   stacks and the kernel's special mappings
                   For each: size, rss, pss, anon (Anonymous), locked (Locked: mlock()ed), swap, maps (how many).
    clips.jsonl    one line per clip: clip (1-based), prompt (1-based position in the list), seed, image, subjects, state,
                   error and message, wall_s (submit to the end as this tool saw it), the job's timeline and timings
                   (timings.nodes, a list of {"node", "class", "s"} in the order the nodes ran, those ComfyUI took
                   from its cache first with "cached", when the launcher gives it; the job's own "nodes" for a job
                   that did not finish), "phases" in s and their source ("nodes" or "timeline"), the engine's pid at
                   the start and the end, "engine_loaded" (the job started the engine: a cold start),
                   "engine_restarted", "engine_lost", "model_loads" (each "Requested to load" of the engine log to its
                   "loaded completely/partially": model and seconds) and "model_load_s" (their sum), "mem_end" (the
                   memory at the clip's end, mem_view keys), "peak" (the highest of each reading during the clip, the
                   lowest MemAvailable), "top_end" (the top mappings at the end), for a clip that did not finish
                   "running_node" (the node that was running), the file, its sha256 and with --frame-md5 the md5 of
                   each decoded frame and of the decoded audio
    clips/         the clips, clip-NN.<ext>
    events.jsonl   what happened: start, each clip's start and end, the engine seen or gone, the kernel's OOM kills,
                   safety limits crossed, cancels, the engine stop and the end; and "engine_log": each line of the
                   engine's log (the launcher's status log_file, followed 10 times a second by the status sampler)
                   about its models and prompts ("got prompt", "Requested to load", "loaded completely", "loaded
                   partially", "Unloaded partially", "Prompt executed"), with that moment's status readings (a, f, s,
                   w, g as in status.jsonl) and the peaks since the previous mark (peak_kib, hwm_kib)
    summary.md     one row per clip (wall, each phase, anon/file/locked GiB at the end, swap, VRAM peak), the growth
                   from clip 3 to the last, the mappings that grew, how the run ended; rewritten after each clip
    ram.svg        anon/file/locked of the engine, its cgroup, GTT, system swap and MemAvailable over time, with the
                   clip boundaries

Phases of a clip, from timings.nodes by node class: engine (timings.load_s: the launcher's wait for a ready engine,
the cold start), load (*Loader* nodes), text (CLIPTextEncode*), dit1 (the first SamplerCustomAdvanced), upscale
(LTXVLatentUpsampler), dit2 (the second SamplerCustomAdvanced), vae (VAEDecode*), audio (LTXVAudioVAEDecode), file
(CreateVideo, SaveVideo), other. Without timings.nodes they come from the job's timeline, coarser: dit1 then holds
the upscale and the first step of dit2, and "engine" the time from the job's start to ComfyUI's first node.

How a run ends. The run is aborted, its job cancelled and the engine stopped through the launcher, when MemAvailable
falls under --min-available-gib, when the system's swap in use grows by more than --max-swap-growth-gib from the run's
start, when the engine's OOM kill is reported (its cgroup's oom_kill, or the launcher's exit record), when the job
makes no progress (state, stage, step, node) for --hang-minutes, or when a model load is stuck: the engine's log said
"Requested to load <model>" with no "loaded completely", "loaded partially" or sampler step since, the card's VRAM
used grew by less than --slow-load-mbps (100 MB/s, MB = 10^6 bytes) over the last --slow-load-seconds (60) counted
from no earlier than its lowest point since the request (the previous model leaves the card first), and it has stayed
within 64 MiB for --slow-load-flat-seconds (30): a slow load that still moves goes on. The slow-load guard runs in the
status sampler (it needs --status-hz) and reads only /proc/<pid>/status, /proc/<pid>/task/*/stat, sysfs and the log,
never maps or smaps, which block on the engine's mmap_lock in such stalls; its event (slow_load) keeps the model, the
VRAM at the load's start, the window's start and now, RssAnon and RssFile, and each thread's state and user and system
CPU since the load began. --max-minutes stops cleanly before a GPU turn ends: no clip is started whose estimate is
longer than the time left (the slowest warm clip; before one, the cold clip that started the engine without its engine
start and its first model loads, at least half of it), unless --start-if-left S and at least S s are left, and a
running one is cancelled at the limit (the cancel and the engine stop take at most about 100 s). SIGINT and SIGTERM
cancel the job (and stop the engine with --stop-engine-at-end), waiting at most 3 s for each, so that the records are
written within 10 s. A job that fails with engine_stopped, or an engine whose pid changed between clips, ends the run
as "engine lost" (--keep-going goes on). When the card does not answer (the launcher's engine is `stuck`: a process of
it outlives its SIGKILL), the clip that waits for it is cancelled and the run ends with the launcher's sentence. A run
that ends for another reason and leaves the engine stuck, for example at its stop, has that sentence after its own.
Exit codes (also meta.json "end"):

    0 every clip done            1 usage or setup error         2 internal error (traceback in events.jsonl)
    3 --max-minutes reached      4 MemAvailable too low         5 swap grew too much
    6 OOM kill                   7 engine lost                  8 hang
    9 launcher unreachable for 60 s                             10 the run ended but some clips failed or were skipped
    11 a model load stalled      12 the card does not answer    130 SIGINT or SIGTERM

The sampler measures its own CPU time (meta.json "sampler", summary.md) and keeps under 2 % of one core: the
page-table walks (smaps_rollup, smaps) are read less often when they get expensive. Measured on 2026-12-22 (3 GiB of 4
KiB anonymous pages, low priority): about 11 ms of CPU per resident GiB for smaps_rollup and 9 ms for smaps, so on an
engine with 50 GiB in 4 KiB pages the rollup comes about once a minute and the breakdown every 75 s (transparent huge
pages make both cheaper); the 1 Hz anon, file, shmem, locked and swap then come from /proc/<pid>/status, and each
clip's end is always read in full.

compare
-------
Runs are grouped into arms by their --label (A-B-B-A: two runs per arm), named by their directories (with the parent's
name when those repeat). compare.md (in the runs' common directory unless --out; its directory is made) has: the runs
and what differs in their engine's argv and environment; per arm and phase the median, min, max and the worst run, over
warm clips (a clip that started the engine is a cold start, shown apart); wall per clip and run; memory growth per run;
then the pictures and the sound:

    quality        for every pair of runs, clip by clip, on clips with the same number, prompt and seed (a pair whose
                   prompt or seed differ is reported, not compared): how many decoded frames are bitwise identical
                   (framemd5, the run's own with --frame-md5); where they are not, the PSNR and SSIM of every frame
                   (ffmpeg's psnr and ssim filters with stats_file, one decode of each clip): the mean (ffmpeg's PSNR
                   average: that of the mean squared error over all frames; the mean SSIM) and the worst frame, value
                   and index from 0; whether the decoded audio (32-bit float PCM) is identical by md5 and, when not,
                   its largest sample difference (full scale 1.0), the SNR (the first clip's energy over the
                   difference's) and how many samples differ
    sheets         for every clip pair whose frames differ, <stem>-<run>-<run>-clipNN.png next to compare.md, linked and
                   shown from it: the frame with the lowest PSNR of both clips side by side and their absolute
                   difference per RGB channel amplified x8 (first | second | |first - second| x 8)
    verdict        each arm against the first one (A of A-B-B-A), over every pair of their runs: bitwise or not (frames
                   and audio); the first arm's reproducibility (its own runs against each other); the rule for a change
                   that rounds differently (a mean PSNR above 50 dB on every clip pair, or not below the first arm's own
                   runs against each other on that seed); the worst mean PSNR, frame, mean SSIM and audio, with the
                   worst frame's sheet. The verdict does not replace the look at the sheets
    <stem>.json    every clip pair's numbers, the per-frame PSNR and SSIM included (inf as Infinity)

--checksums-only leaves out everything that decodes the clips beyond the checksums: PSNR, SSIM, sheets and the audio
difference.
"""
from __future__ import annotations

import argparse
import array
import base64
import collections
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

KIB_PER_GIB = 1 << 20
TERMINAL = ("done", "failed", "cancelled")
ACTIVE_ENGINE = ("starting", "ready", "stopping", "stuck")  # the states of an engine that has not ended
PHASES = ("engine", "load", "text", "dit1", "upscale", "dit2", "vae", "audio", "file", "other")
# how a run ends -> its exit code
EXIT = {"done": 0, "setup": 1, "internal_error": 2, "time_limit": 3, "low_memory": 4, "swap_growth": 5, "oom_kill": 6,
        "engine_lost": 7, "hang": 8, "launcher_unreachable": 9, "clips_failed": 10, "slow_load": 11, "card_stuck": 12,
        "signal": 130}
SAFETY = ("low_memory", "swap_growth", "oom_kill", "hang", "slow_load")  # ends that also stop the engine

STATUS_FIELDS = ("VmRSS", "VmHWM", "VmLck", "VmPin", "VmSwap", "RssAnon", "RssFile", "RssShmem")
ROLLUP_FIELDS = ("Rss", "Pss", "Anonymous", "Locked", "Swap", "Pss_Anon", "Pss_File", "Pss_Shmem")
CGROUP_AMOUNTS = ("anon", "file", "file_mapped", "shmem", "unevictable", "kernel", "active_file", "inactive_file")
CGROUP_COUNTS = ("pgmajfault", "workingset_refault_file")
CGROUP_EVENTS = ("oom", "oom_kill", "max", "high")
# GPUActive and GPUReclaim: the TTM pages of the GPU driver (GTT buffers and TTM's pool), in no process's Rss and in no
# cgroup; ComfyUI pins host memory in place (hipHostRegister), so those pages are anonymous and also in GTT: never add them
MEMINFO_FIELDS = ("MemTotal", "MemFree", "MemAvailable", "Cached", "AnonPages", "Mapped", "Shmem", "Mlocked",
                  "Unevictable", "SwapTotal", "SwapFree", "SUnreclaim", "GPUActive", "GPUReclaim")
VMSTAT_FIELDS = ("oom_kill", "pswpin", "pswpout", "pgmajfault")
SMAPS_FIELDS = {"Size": "size", "Rss": "rss", "Pss": "pss", "Anonymous": "anon", "Locked": "locked", "Swap": "swap"}
SMAPS_TOP = 15
# the share of one core each page-table walk may take: smaps_rollup every sample while it costs less than this
ROLLUP_SHARE = 0.01
SMAPS_SHARE = 0.006
STATUS_EVERY_S = 5.0  # how often the sampler asks the launcher which engine runs
STATUS_STEP_KIB = 64 << 10  # status.jsonl: a line when a fast reading moved this much since the last line
FAST_FIELDS = (("a", "RssAnon"), ("f", "RssFile"), ("s", "RssShmem"), ("w", "VmSwap"))
FAST_NAMES = {"a": "anon", "f": "file", "s": "shmem", "w": "swap", "g": "cg_current"}  # status.jsonl key -> mem_view's
# ComfyUI's lines about its models and prompts (comfy/model_management.py, model_patcher.py, main.py, server.py)
LOG_MARKERS = ("got prompt", "Requested to load", "loaded completely", "loaded partially", "Unloaded partially",
               "Prompt executed")
LOG_READ_MAX = 1 << 20  # bytes of the engine's log read at one tick
ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")  # ComfyUI colours its log's level names
LOAD_ENDS = ("loaded completely", "loaded partially", "Prompt executed")  # a "Requested to load" is over
SLOW_LOAD_FLAT_KIB = 64 << 10  # a stuck load's VRAM moves less than this over --slow-load-flat-seconds
LOADED = ("loaded completely", "loaded partially")  # a model load that ended on the card
COLD_FLOOR = 0.5  # the next clip after a cold one takes at least this share of it (without the engine's start)
LAUNCHER_GRACE_S = 60.0  # how long the launcher may not answer before the run ends
CANCEL_WAIT_S = 45.0  # how long a cancelled job may take to end (the launcher stops its engine after 10 s)
ENGINE_STOP_WAIT_S = 50.0  # how long the engine may take to stop; with the cancel, under the 2 min a GPU turn gives
# after SIGTERM the caller may kill the tool 10 s later (the bench's turno.sh): the cancel and the stop are sent, their
# waits are this short, and the records are written before that
SIGNAL_WAIT_S = 3.0
LOST_JOB_S = 60.0  # how long the launcher may not show the job before the clip is recorded as lost
MAX_IMAGE_URL = 900_000  # characters of a start frame's data URL: the launcher takes request bodies up to 1 MiB
JPEG_QUALITY = (2, 4, 7, 11, 16, 24)  # ffmpeg -q:v, best first
OOM_WINDOW_S = 15.0  # a kernel OOM kill and the engine gone within this many seconds: the engine was killed
FFMPEG_THREADS = "4"
PROMPT_KEYS = {"prompt", "negative", "seed", "width", "height", "frames", "sound", "image", "subjects"}
FIRST_FRAME_OF = re.compile(r"first-frame-of:(-?\d+)")


class SetupError(RuntimeError):
    pass


class LauncherGone(RuntimeError):
    pass


class Interrupted(Exception):
    """Raised by the signal handler inside a launcher request of the main thread (Run.call), so that a slow launcher does
    not keep the run from ending."""


# ---------------------------------------------------------------- parsers (pure: text in, numbers out)

def parse_kb_lines(text: str) -> dict:
    """'Name:   123 kB' lines (/proc/meminfo, /proc/<pid>/status, smaps_rollup) -> {name: 123}. Lines without a number
    after the colon (and smaps_rollup's header) are left out."""
    out = {}
    for line in text.splitlines():
        name, sep, rest = line.partition(":")
        name = name.strip()
        if not sep or not name or " " in name:
            continue
        words = rest.split()
        if words and words[0].isdigit():
            out[name] = int(words[0])
    return out


def parse_flat(text: str) -> dict:
    """'name value' lines (memory.stat, memory.events, /proc/vmstat) -> {name: value}."""
    out = {}
    for line in text.splitlines():
        words = line.split()
        if len(words) == 2 and words[1].lstrip("-").isdigit():
            out[words[0]] = int(words[1])
    return out


def parse_pressure(text: str) -> dict:
    """memory.pressure ('some avg10=0.00 avg60=... total=N') -> {some_avg10, some_total_us, full_avg10, full_total_us}."""
    out = {}
    for line in text.splitlines():
        words = line.split()
        if not words or words[0] not in ("some", "full"):
            continue
        fields = dict(word.split("=", 1) for word in words[1:] if "=" in word)
        with contextlib.suppress(KeyError, ValueError):
            out[words[0] + "_avg10"] = float(fields["avg10"])
            out[words[0] + "_total_us"] = int(fields["total"])
    return out


def mapping_category(path: str) -> str:
    """The category of one mapping of /proc/<pid>/smaps by its path (the module's docstring says what each means)."""
    if path.endswith(" (deleted)"):
        path = path[:-len(" (deleted)")]
    if not path or path.startswith("[anon:"):
        return "[anon]"
    if path.endswith((".gguf", ".safetensors")):
        return os.path.basename(path)
    if path == "[heap]":
        return "[heap]"
    if path.startswith("/dev/kfd"):
        return "/dev/kfd"
    if path.startswith("/dev/dri/"):
        return path
    if path.startswith(("/memfd:", "/dev/shm/", "[anon_shmem:", "/SYSV")) or path == "/dev/zero":
        return "[shm/memfd]"
    if path.startswith("["):
        return "[stack]/other"
    return "other files"


def empty_category() -> dict:
    return {"size": 0, "rss": 0, "pss": 0, "anon": 0, "locked": 0, "swap": 0, "maps": 0}


def parse_smaps(text: str) -> dict:
    """/proc/<pid>/smaps -> {category: {size, rss, pss, anon, locked, swap, maps}} (KiB; maps is a count)."""
    categories = {}
    current = None
    for line in text.splitlines():
        first = line.split(None, 1)
        if not first:
            continue
        token = first[0]
        if token.endswith(":"):  # a field of the current mapping
            key = SMAPS_FIELDS.get(token[:-1])
            if key is not None and current is not None and len(first) > 1:
                value = first[1].split(None, 1)[0]
                if value.isdigit():
                    current[key] += int(value)
            continue
        fields = line.split(None, 5)  # a mapping's header: range perms offset dev inode [path]
        name = mapping_category(fields[5].strip() if len(fields) > 5 else "")
        current = categories.get(name)
        if current is None:
            current = categories[name] = empty_category()
        current["maps"] += 1
    return categories


def merge_categories(parts: list) -> dict:
    out = {}
    for categories in parts:
        for name, values in categories.items():
            target = out.setdefault(name, empty_category())
            for key, value in values.items():
                target[key] += value
    return out


def top_categories(categories: dict, count: int = SMAPS_TOP) -> tuple:
    """(the `count` categories with the most Rss as [{name, ...}], the sum of the others, the total)."""
    ranked = sorted(categories.items(), key=lambda item: (-item[1]["rss"], -item[1]["size"], item[0]))
    top = [{"name": name, **values} for name, values in ranked[:count]]
    rest, total = empty_category(), empty_category()
    for index, (_, values) in enumerate(ranked):
        for key, value in values.items():
            total[key] += value
            if index >= count:
                rest[key] += value
    return top, rest, total


# ---------------------------------------------------------------- phases of a clip

SAMPLER_CLASSES = ("SamplerCustomAdvanced", "SamplerCustom", "KSampler", "KSamplerAdvanced")  # not KSamplerSelect


def node_phase(cls: str, samplers_seen: int) -> str:
    """The phase of one ComfyUI node by its class; `samplers_seen` is how many sampler nodes ran before it."""
    if cls.startswith("CLIPTextEncode"):
        return "text"
    if cls in SAMPLER_CLASSES:
        return "dit1" if samplers_seen == 0 else "dit2"
    if cls == "LTXVLatentUpsampler":
        return "upscale"
    if cls.startswith("VAEDecode"):
        return "vae"
    if cls == "LTXVAudioVAEDecode":
        return "audio"
    if cls in ("CreateVideo", "SaveVideo"):
        return "file"
    if "Loader" in cls:
        return "load"
    return "other"


TIMELINE_PHASES = {"start": "engine", "load": "load", "encode": "text", "decode": "vae", "audio": "audio",
                   "save": "file"}


def clip_phases(job: dict, timings: dict) -> tuple:
    """({phase: seconds}, source): from timings.nodes (in the order the nodes ran) when the launcher gives them, else
    from the job's timeline. A node ComfyUI took from its cache ("cached", 0 s) is no pass of a sampler."""
    phases = {}
    timings = timings if isinstance(timings, dict) else {}
    nodes = timings.get("nodes")
    if isinstance(nodes, list) and nodes:
        samplers = 0
        for node in nodes:
            if not isinstance(node, dict) or not isinstance(node.get("s"), (int, float)) or node.get("cached"):
                continue
            phase = node_phase(str(node.get("class") or ""), samplers)
            if phase in ("dit1", "dit2"):
                samplers += 1
            phases[phase] = round(phases.get(phase, 0.0) + node["s"], 2)
        if isinstance(timings.get("load_s"), (int, float)):
            phases["engine"] = timings["load_s"]
        return phases, "nodes"
    timeline = [entry for entry in (job or {}).get("timeline") or [] if isinstance(entry, dict)
                and isinstance(entry.get("t"), (int, float))]
    end = (job or {}).get("elapsed_s")
    if not isinstance(end, (int, float)):
        end = timings.get("total_s")
    for index, entry in enumerate(timeline):
        stop = timeline[index + 1]["t"] if index + 1 < len(timeline) else end
        if not isinstance(stop, (int, float)):
            continue
        stage = entry.get("stage")
        if stage == "sample":
            phase = "dit1" if entry.get("pass", 1) == 1 else "dit2"
        else:
            phase = TIMELINE_PHASES.get(stage, "other")
        phases[phase] = round(phases.get(phase, 0.0) + max(0.0, stop - entry["t"]), 2)
    return phases, "timeline"


# ---------------------------------------------------------------- the machine: /proc and /sys

class Machine:
    """Readings of /proc and /sys; the roots can point at a copy for tests."""

    def __init__(self, proc_root: str = "/proc", sys_root: str = "/sys"):
        self.proc = proc_root
        self.sys = sys_root

    @staticmethod
    def read(path: str):
        try:
            with open(path, encoding="utf-8", errors="replace") as stream:
                return stream.read()
        except OSError:
            return None

    def _stat_fields(self, pid: int):
        text = self.read(os.path.join(self.proc, str(pid), "stat"))
        if not text or ")" not in text:
            return None
        return text.rsplit(")", 1)[1].split()  # from the state on (field 3 of /proc/<pid>/stat)

    def alive(self, pid: int) -> bool:
        fields = self._stat_fields(pid)
        return bool(fields) and fields[0] not in ("Z", "X")

    def start_ticks(self, pid: int):
        fields = self._stat_fields(pid)
        return int(fields[19]) if fields and len(fields) > 19 else None  # field 22

    def tree(self, pid: int) -> list:
        """The pid and every descendant (from /proc/<pid>/task/*/children)."""
        out, todo = [], [pid]
        while todo:
            current = todo.pop(0)
            if current in out:
                continue
            out.append(current)
            task_dir = os.path.join(self.proc, str(current), "task")
            try:
                tasks = os.listdir(task_dir)
            except OSError:
                continue
            for tid in tasks:
                text = self.read(os.path.join(task_dir, tid, "children")) or ""
                todo.extend(int(word) for word in text.split() if word.isdigit())
        return out

    def status(self, pid: int):
        text = self.read(os.path.join(self.proc, str(pid), "status"))
        if text is None:
            return None
        values = parse_kb_lines(text)
        return {key: values[key] for key in STATUS_FIELDS if key in values}

    def rollup(self, pid: int):
        text = self.read(os.path.join(self.proc, str(pid), "smaps_rollup"))
        if text is None:
            return None
        values = parse_kb_lines(text)
        return {key: values[key] for key in ROLLUP_FIELDS if key in values}

    def smaps(self, pid: int):
        text = self.read(os.path.join(self.proc, str(pid), "smaps"))
        return None if text is None else parse_smaps(text)

    def cgroup_path(self, pid: int):
        """The pid's cgroup v2 path ('/user.slice/...'), or None."""
        for line in (self.read(os.path.join(self.proc, str(pid), "cgroup")) or "").splitlines():
            if line.startswith("0::"):
                return line[3:].strip() or "/"
        return None

    def cgroup(self, path: str) -> dict:
        directory = os.path.join(self.sys, "fs", "cgroup", path.lstrip("/"))
        out = {"path": path}
        for name, key in (("memory.current", "current"), ("memory.peak", "peak"),
                          ("memory.swap.current", "swap.current")):
            text = self.read(os.path.join(directory, name))
            if text and text.strip().isdigit():
                out[key] = int(text) // 1024
        stat = parse_flat(self.read(os.path.join(directory, "memory.stat")) or "")
        out.update({key: stat[key] // 1024 for key in CGROUP_AMOUNTS if key in stat})
        out.update({key: stat[key] for key in CGROUP_COUNTS if key in stat})
        events = parse_flat(self.read(os.path.join(directory, "memory.events")) or "")
        out.update({key: events[key] for key in CGROUP_EVENTS if key in events})
        pressure = parse_pressure(self.read(os.path.join(directory, "memory.pressure")) or "")
        out.update({"pressure_" + key: value for key, value in pressure.items()})
        return out

    def meminfo(self) -> dict:
        values = parse_kb_lines(self.read(os.path.join(self.proc, "meminfo")) or "")
        return {key: values[key] for key in MEMINFO_FIELDS if key in values}

    def vmstat(self) -> dict:
        values = parse_flat(self.read(os.path.join(self.proc, "vmstat")) or "")
        return {key: values[key] for key in VMSTAT_FIELDS if key in values}

    def find_card(self, pci: str):
        """The device directory of the DRM card whose PCI address is `pci` (0000:03:00.0), or None."""
        drm = os.path.join(self.sys, "class", "drm")
        try:
            names = sorted(os.listdir(drm))
        except OSError:
            return None
        for name in names:
            device = os.path.join(drm, name, "device")
            if re.fullmatch(r"card\d+", name) and os.path.basename(os.path.realpath(device)) == pci:
                return device
        return None

    def gpu(self, device: str) -> dict:
        out = {}
        for name, key in (("mem_info_vram_used", "vram_used"), ("mem_info_gtt_used", "gtt_used")):
            text = self.read(os.path.join(device, name))
            if text and text.strip().isdigit():
                out[key] = int(text) // 1024
        return out


def mem_view(sample: dict) -> dict:
    """The flat readings of one sample (KiB) that the clip records, the summary and the plot use. The engine's own:
    rss, anon, file (Rss - Anonymous - RssShmem), shmem, locked, swap, from smaps_rollup when the sample has it, from
    /proc/<pid>/status otherwise; its cgroup (cg_*); the system's (avail, swap_used, mlocked, unevictable); the GPU's."""
    out = {}
    proc, rollup = sample.get("proc") or {}, sample.get("rollup")
    if proc or rollup:
        shmem = proc.get("RssShmem", 0)
        if rollup:
            out.update(rss=rollup.get("Rss"), anon=rollup.get("Anonymous"), locked=rollup.get("Locked"),
                       swap=rollup.get("Swap"))
            if rollup.get("Rss") is not None and rollup.get("Anonymous") is not None:
                out["file"] = max(0, rollup["Rss"] - rollup["Anonymous"] - shmem)
        else:
            out.update(rss=proc.get("VmRSS"), anon=proc.get("RssAnon"), file=proc.get("RssFile"),
                       locked=proc.get("VmLck"), swap=proc.get("VmSwap"))
        out["shmem"] = shmem
    cgroup = sample.get("cgroup") or {}
    for key, name in (("current", "cg_current"), ("anon", "cg_anon"), ("file", "cg_file"), ("kernel", "cg_kernel"),
                      ("unevictable", "cg_unevictable"), ("swap.current", "cg_swap")):
        if key in cgroup:
            out[name] = cgroup[key]
    meminfo = sample.get("meminfo") or {}
    if "MemAvailable" in meminfo:
        out["avail"] = meminfo["MemAvailable"]
    if "SwapTotal" in meminfo and "SwapFree" in meminfo:
        out["swap_used"] = meminfo["SwapTotal"] - meminfo["SwapFree"]
    for key, name in (("Mlocked", "mlocked"), ("Unevictable", "unevictable"), ("GPUActive", "gpu_active"),
                      ("GPUReclaim", "gpu_reclaim")):
        if key in meminfo:
            out[name] = meminfo[key]
    gpu = sample.get("gpu") or {}
    for key in ("vram_used", "gtt_used"):
        if key in gpu:
            out[key] = gpu[key]
    return {key: value for key, value in out.items() if value is not None}


# ---------------------------------------------------------------- the launcher's HTTP API

class Launcher:
    def __init__(self, url: str, key=None, timeout: float = 30.0):
        self.base = url.rstrip("/")
        self.key = key
        self.timeout = timeout

    def request(self, method: str, path: str, body=None, timeout=None, raw: bool = False) -> tuple:
        """(HTTP status, JSON reply, or bytes with `raw`); OSError when the launcher does not answer."""
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method)
        if data is not None:
            request.add_header("Content-Type", "application/json")
        if self.key:
            request.add_header("Authorization", "Bearer " + self.key)
        try:
            with urllib.request.urlopen(request, timeout=timeout or self.timeout) as response:
                code, payload = response.status, response.read()
        except urllib.error.HTTPError as error:
            code, payload = error.code, error.read()
        except http.client.HTTPException as error:
            raise OSError("%s: %s" % (type(error).__name__, error)) from error
        if raw:
            return code, payload
        try:
            return code, (json.loads(payload.decode("utf-8")) if payload else {})
        except ValueError:
            return code, {"raw": payload[:300].decode("latin-1")}


def error_text(reply) -> str:
    error = reply.get("error") if isinstance(reply, dict) else None
    if isinstance(error, dict):
        return "%s: %s" % (error.get("code"), error.get("message"))
    return str(error or reply)[:500]


# ---------------------------------------------------------------- files: jsonl, ffmpeg

class JsonLines:
    """An append-only JSON-lines file, flushed at every line and synced to the disk every `sync_s` (the machine has
    switched itself off under load)."""

    def __init__(self, path: str, sync_s: float = 15.0):
        self.path = path
        self.stream = open(path, "a", encoding="utf-8")
        self.lock = threading.Lock()
        self.sync_s = sync_s
        self.synced = time.monotonic()

    def write(self, record: dict, sync: bool = False) -> None:
        with self.lock:
            if self.stream.closed:
                return
            self.stream.write(json.dumps(record, separators=(",", ":")) + "\n")
            self.stream.flush()
            if sync or time.monotonic() - self.synced > self.sync_s:
                with contextlib.suppress(OSError):
                    os.fsync(self.stream.fileno())
                self.synced = time.monotonic()

    def close(self) -> None:
        with self.lock:
            if not self.stream.closed:
                with contextlib.suppress(OSError):
                    os.fsync(self.stream.fileno())
                self.stream.close()


class Events(JsonLines):
    """events.jsonl: each record gets the time."""

    def write(self, record: dict, sync: bool = False) -> None:
        super().write({"time": round(time.time(), 3), **record}, sync)


def load_jsonl(path: str) -> list:
    """The records of a JSON-lines file; a broken line (a power-off in the middle of a write) is skipped."""
    out = []
    try:
        with open(path, encoding="utf-8") as stream:
            for line in stream:
                with contextlib.suppress(ValueError):
                    record = json.loads(line)
                    if isinstance(record, dict):
                        out.append(record)
    except OSError:
        pass
    return out


def load_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, ValueError):
        return default


def write_json(path: str, data) -> None:
    temporary = path + ".part"
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=1, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_text(path: str, text: str) -> None:
    temporary = path + ".part"
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.write(text)
    os.replace(temporary, path)


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ffmpeg(args: list, timeout: float = 600, cwd=None) -> subprocess.CompletedProcess:
    program = shutil.which("ffmpeg")
    if not program:
        raise RuntimeError("ffmpeg is not installed")
    return subprocess.run([program, "-nostdin", "-hide_banner", "-threads", FFMPEG_THREADS, *args],
                          capture_output=True, timeout=timeout, cwd=cwd)


def _tail(done: subprocess.CompletedProcess) -> str:
    return done.stderr.decode("utf-8", "replace").strip()[-300:]


def data_url_size(mime: str, size: int) -> int:
    return len("data:%s;base64," % mime) + 4 * ((size + 2) // 3)


def _jpeg_that_fits(args_for, limit: int, what: str) -> bytes:
    """JPEG bytes from ffmpeg (`args_for(quality, target)` gives its arguments), at the best quality whose data URL fits
    in `limit` characters."""
    with tempfile.TemporaryDirectory(prefix="media-soak-") as directory:
        target = os.path.join(directory, "frame.jpg")
        for quality in JPEG_QUALITY:
            done = _ffmpeg(args_for(str(quality), target), timeout=300)
            if done.returncode != 0 or not os.path.isfile(target):
                raise RuntimeError("ffmpeg could not make a JPEG of %s: %s" % (what, _tail(done)))
            with open(target, "rb") as stream:
                data = stream.read()
            if data_url_size("image/jpeg", len(data)) <= limit:
                return data
    raise RuntimeError("%s does not fit in %d characters even at JPEG quality %s" % (what, limit, JPEG_QUALITY[-1]))


def last_frame_jpeg(video: str, limit: int = MAX_IMAGE_URL) -> bytes:
    """The last frame of `video` as JPEG bytes whose data URL fits in `limit` characters (ffmpeg decodes the last
    3 s and keeps overwriting one picture: the last one stays)."""
    return _jpeg_that_fits(lambda quality, target: ["-loglevel", "error", "-y", "-sseof", "-3", "-i", video,
                                                    "-map", "0:v:0", "-q:v", quality, "-update", "1", target],
                           limit, "the last frame of " + video)


IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"RIFF", "image/webp"))


def image_data_url(path: str, limit: int = MAX_IMAGE_URL) -> str:
    """An image file (a start frame, a subject) as a data URL: as it is when it is a PNG, JPEG or WebP that fits, else
    as a JPEG."""
    with open(path, "rb") as stream:
        data = stream.read()
    mime = next((mime for magic, mime in IMAGE_MAGIC if data.startswith(magic)), None)
    if mime is None or data_url_size(mime, len(data)) > limit:
        data = _jpeg_that_fits(lambda quality, target: ["-loglevel", "error", "-y", "-i", path, "-frames:v", "1",
                                                        "-q:v", quality, target], limit, path)
        mime = "image/jpeg"
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode("ascii"))


def frame_md5(video: str) -> list:
    """The md5 of every decoded video frame (ffmpeg -f framemd5)."""
    done = _ffmpeg(["-loglevel", "error", "-i", video, "-map", "0:v:0", "-f", "framemd5", "-"])
    if done.returncode != 0:
        raise RuntimeError("framemd5 of %s: %s" % (video, _tail(done)))
    return [line.rsplit(",", 1)[1].strip() for line in done.stdout.decode("ascii", "replace").splitlines()
            if line and not line.startswith("#") and "," in line]


def audio_md5(video: str):
    """The md5 of the decoded audio as 32-bit float PCM, or None when the file has no audio."""
    probe = shutil.which("ffprobe")
    if probe:
        found = subprocess.run([probe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                                "-of", "csv=p=0", video], capture_output=True, timeout=120)
        if found.returncode == 0 and not found.stdout.strip():
            return None
    done = _ffmpeg(["-loglevel", "error", "-i", video, "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "md5", "-"])
    if done.returncode != 0:
        raise RuntimeError("audio md5 of %s: %s" % (video, _tail(done)))
    text = done.stdout.decode("ascii", "replace").strip()
    return text.split("=", 1)[1] if text.startswith("MD5=") else text


PSNR_LINE = re.compile(r"PSNR .*average:(\S+) min:(\S+)")
PSNR_STATS = re.compile(r"\bn:(\d+) .*\bpsnr_avg:(\S+)")  # a line of the psnr filter's stats_file
SSIM_STATS = re.compile(r"\bn:(\d+) .*\bAll:(\S+)")  # a line of the ssim filter's stats_file
SHEET_GAIN = 8  # the worst frame's sheet shows |first - second| times this


def _stats_column(path: str, pattern) -> list:
    """One value per frame from a psnr or ssim stats_file, in frame order."""
    values = {}
    with open(path, encoding="ascii", errors="replace") as stream:
        for line in stream:
            match = pattern.search(line)
            if match:
                values[int(match.group(1))] = float(match.group(2))
    return [values[n] for n in sorted(values)]


def picture_difference(first: str, second: str) -> dict:
    """The second clip's frames against the first's, frame by frame, in one decode of each (ffmpeg's psnr and ssim
    filters with their stats files; frames paired in order, as many as the shorter clip has):

        psnr                 dB per frame (inf: identical pixels)
        psnr_average         ffmpeg's average: the PSNR of the mean squared error over all frames (inf: identical)
        psnr_min, psnr_worst the worst frame's dB and its index (from 0, as ffmpeg's select counts n)
        ssim                 SSIM ("All": Y, U and V weighted by their size) per frame (1: identical)
        ssim_mean, ssim_min, ssim_worst   their mean, the worst frame's and its index"""
    with tempfile.TemporaryDirectory(prefix="media-soak-") as directory:
        # the stats files go to ffmpeg's working directory: no path to escape inside the filter graph
        done = _ffmpeg(["-loglevel", "info", "-i", os.path.abspath(first), "-i", os.path.abspath(second), "-lavfi",
                        "[1:v]split[r1][r2];[0:v][r1]psnr=stats_file=psnr.log:shortest=1[m];"
                        "[m][r2]ssim=stats_file=ssim.log:shortest=1", "-f", "null", "-"], timeout=1200, cwd=directory)
        text = done.stderr.decode("utf-8", "replace")
        summary = PSNR_LINE.search(text)
        if done.returncode != 0 or not summary:
            raise RuntimeError("psnr and ssim of %s and %s: %s" % (first, second, text.strip()[-300:]))
        psnr_frames = _stats_column(os.path.join(directory, "psnr.log"), PSNR_STATS)
        ssim_frames = _stats_column(os.path.join(directory, "ssim.log"), SSIM_STATS)
    if not psnr_frames or len(psnr_frames) != len(ssim_frames):
        raise RuntimeError("psnr and ssim of %s and %s: %d and %d frames in the stats files"
                           % (first, second, len(psnr_frames), len(ssim_frames)))
    psnr_worst = min(range(len(psnr_frames)), key=psnr_frames.__getitem__)
    ssim_worst = min(range(len(ssim_frames)), key=ssim_frames.__getitem__)
    return {"frames": len(psnr_frames), "psnr": psnr_frames, "psnr_average": float(summary.group(1)),
            "psnr_min": psnr_frames[psnr_worst], "psnr_worst": psnr_worst,
            "ssim": ssim_frames, "ssim_mean": statistics.fmean(ssim_frames), "ssim_min": ssim_frames[ssim_worst],
            "ssim_worst": ssim_worst}


def frame_sheet(first: str, second: str, index: int, target: str) -> None:
    """A PNG of frame `index` (from 0) of both clips side by side and their absolute difference, per RGB channel,
    times SHEET_GAIN: first | second | |first - second| x 8, at full size, for a human look at the worst frame."""
    pick = "select=eq(n\\,%d),setpts=PTS-STARTPTS,format=gbrp,split" % index
    gain = "val*%d" % SHEET_GAIN
    graph = ("[0:v]%s[a][a2];[1:v]%s[b][b2];[a2][b2]blend=all_mode=difference,lutrgb=r=%s:g=%s:b=%s[d];"
             "[a][b][d]hstack=inputs=3,format=rgb24" % (pick, pick, gain, gain, gain))
    done = _ffmpeg(["-loglevel", "error", "-y", "-i", first, "-i", second, "-filter_complex", graph, "-frames:v", "1",
                    target], timeout=600)
    if done.returncode != 0 or not os.path.isfile(target):
        raise RuntimeError("frame %d of %s and %s as a sheet: %s" % (index, first, second, _tail(done)))


def audio_pcm(video: str) -> tuple:
    """(channels, sample rate, samples): the first audio stream decoded as 32-bit float PCM, interleaved (the samples
    audio_md5 hashes)."""
    probe = shutil.which("ffprobe")
    if not probe:
        raise RuntimeError("ffprobe is not installed")
    found = subprocess.run([probe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                            "stream=channels,sample_rate", "-of", "json", video], capture_output=True, timeout=120)
    streams = (json.loads(found.stdout or b"{}").get("streams") or [{}]) if found.returncode == 0 else [{}]
    if not streams[0].get("channels"):
        raise RuntimeError("no audio stream in %s" % video)
    done = _ffmpeg(["-loglevel", "error", "-i", video, "-map", "0:a:0", "-c:a", "pcm_f32le", "-f", "f32le", "-"])
    if done.returncode != 0:
        raise RuntimeError("audio of %s: %s" % (video, _tail(done)))
    samples = array.array("f")
    samples.frombytes(done.stdout[:len(done.stdout) - len(done.stdout) % samples.itemsize])
    if sys.byteorder == "big":
        samples.byteswap()
    return int(streams[0]["channels"]), int(streams[0].get("sample_rate") or 0), samples


def audio_difference(first: str, second: str) -> dict:
    """The second clip's decoded audio against the first's, sample by sample over the shorter one (full scale 1.0):
    samples (all channels), differing (how many), max_abs (the largest |difference|), snr_db (10 log10 of the first's
    energy over the difference's; inf when none, None when the first is silent), lengths ([first, second], only when
    they differ). Raises when their channels or sample rates differ."""
    channels_a, rate_a, a = audio_pcm(first)
    channels_b, rate_b, b = audio_pcm(second)
    if (channels_a, rate_a) != (channels_b, rate_b):
        raise RuntimeError("different audio: %d ch %d Hz against %d ch %d Hz"
                           % (channels_a, rate_a, channels_b, rate_b))
    signal_energy = difference_energy = largest = 0.0
    differing = 0
    for x, y in zip(a, b):
        signal_energy += x * x
        if x != y:
            d = x - y
            differing += 1
            difference_energy += d * d
            largest = max(largest, abs(d))
    out = {"samples": min(len(a), len(b)), "differing": differing, "max_abs": largest,
           "snr_db": math.inf if not difference_energy else
           (10 * math.log10(signal_energy / difference_energy) if signal_energy else None)}
    if len(a) != len(b):
        out["lengths"] = [len(a), len(b)]
    return out


# ---------------------------------------------------------------- the sampler

class Sampler:
    """Once every `interval` s, in a thread: the engine's process tree, its cgroup, the system, the GPU, ComfyUI's
    view; every `smaps_every` s and at each clip's end the per-mapping breakdown. It also watches the safety limits:
    `abort` becomes (reason, message) once one is crossed."""

    def __init__(self, machine: Machine, run_dir: str, launcher: Launcher, events: Events, *, interval: float = 1.0,
                 smaps_every: float = 15.0, comfy_every: float = 5.0, state_dir=None, gpu_pci: str = "0000:03:00.0",
                 min_available_kib: int = 3 * KIB_PER_GIB, max_swap_growth_kib: int = 2 * KIB_PER_GIB,
                 status_hz: float = 0.0, slow_load_mbps: float = 0.0, slow_load_s: float = 60.0,
                 slow_load_flat_s: float = 30.0,
                 reset_hwm: bool = False):
        self.machine, self.launcher, self.events = machine, launcher, events
        self.interval, self.smaps_every, self.comfy_every = interval, smaps_every, comfy_every
        self.state_dir = state_dir
        self.card = machine.find_card(gpu_pci)
        self.min_available_kib, self.max_swap_growth_kib = min_available_kib, max_swap_growth_kib
        self.samples_file = JsonLines(os.path.join(run_dir, "samples.jsonl"))
        self.smaps_file = JsonLines(os.path.join(run_dir, "smaps.jsonl"))
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.t0 = time.monotonic()
        self.clip = self.last_clip = None  # the clip that runs, and the last one that ran
        self.job = None  # the running job's "state stage step/steps", for the samples
        self.engine = None  # {"pid", "port", "engine", "model_id", "started_at", "source"}
        self.pids = None  # the engine's tree at the last sample, for the fast sampler
        self.log_file = None  # the engine's log (the launcher's status log_file), which the fast sampler follows
        self.engine_gone_at = None
        self.abort = None
        self.peaks = {}  # clip -> {reading: highest (avail: lowest)}
        self.swap_start = None
        self.oom_baseline = {}  # cgroup path -> its oom_kill when first seen
        self.vm_oom = self.vm_oom_at = None
        self.suspect_oom = None  # why the engine's end looks like an OOM kill, for the run to confirm (take_suspect_oom)
        self.next_status = self.next_rollup = self.next_comfy = self.next_smaps = 0.0
        self.refresh_lock = threading.Lock()
        self.comfy = None  # ComfyUI's /system_stats, read after a sample, for the next one
        self.cpu_s = 0.0
        self.counts = {"samples": 0, "rollups": 0, "smaps": 0, "comfy": 0}
        self.last_rollup_ms = self.last_smaps_ms = None
        self.step_at = None  # when the job's sampler last made a step (the slow-load guard waits for none)
        self.fast = FastSampler(self, run_dir, status_hz, slow_load_mbps, slow_load_s, slow_load_flat_s) \
            if status_hz > 0 else None
        self.meter = PeakMeter(self, run_dir, reset_hwm)

    # ------------------------------------------------------------ control

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name="media-soak-sampler", daemon=True)
        self.thread.start()
        if self.fast is not None:
            self.fast.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.fast is not None:
            self.fast.stop()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.meter.close()
        self.samples_file.close()
        self.smaps_file.close()

    def set_clip(self, clip, job=None) -> None:
        with self.lock:
            self.clip, self.job = clip, job
            if clip is not None:
                self.last_clip = clip

    def _loop(self) -> None:
        tick = time.monotonic()
        while not self.stop_event.is_set():
            try:
                self.sample()
            except Exception as error:  # a reading the kernel refuses must not end the measurement
                self.events.write({"event": "sampler_error", "error": "%s: %s" % (type(error).__name__, error)})
            tick += self.interval
            now = time.monotonic()
            if tick < now:
                tick = now + self.interval
            self.stop_event.wait(tick - now)

    # ------------------------------------------------------------ the engine

    def _discover(self):
        """The engine <state_dir>/run/engine.json names (a file: no wait), else the one the launcher runs (asked with a
        1 s timeout), or None. Only a live pid: a stopping engine is still named for a moment after it is gone."""
        if self.state_dir:
            with contextlib.suppress(ValueError, TypeError, AttributeError):
                record = json.loads(Machine.read(os.path.join(self.state_dir, "run", "engine.json")) or "")
                pid = record.get("pid")
                if pid and self.machine.alive(pid) and \
                        record.get("start_ticks") in (None, self.machine.start_ticks(pid)):
                    return {"pid": pid, "port": record.get("port"), "engine": record.get("engine"),
                            "model_id": record.get("model_id"), "source": "engine.json"}
        with contextlib.suppress(OSError):
            code, status = self.launcher.request("GET", "/api/status", timeout=1)
            engine = status.get("engine") if code == 200 and isinstance(status, dict) else None
            if engine and engine.get("state") in ACTIVE_ENGINE and engine.get("pid") and self.machine.alive(engine["pid"]):
                return {"pid": engine["pid"], "port": engine.get("port"), "engine": engine.get("engine"),
                        "model_id": engine.get("model_id"), "source": "launcher"}
        return None

    def _learn_log_file(self) -> None:
        """The engine's log, from the launcher's status (1 s timeout); kept when the launcher does not say."""
        with contextlib.suppress(OSError):
            code, status = self.launcher.request("GET", "/api/status", timeout=1)
            path = ((status.get("engine") or {}) if code == 200 and isinstance(status, dict) else {}).get("log_file")
            if path:
                self.log_file = path

    def _check_engine(self, now: float):
        """The engine of the last discovery while its pid lives (inside the lock: no request)."""
        engine = self.engine
        if engine is not None and not self.machine.alive(engine["pid"]):
            self.events.write({"event": "engine_gone", "pid": engine["pid"], "t": now}, sync=True)
            self.engine, self.engine_gone_at = None, now
            self.next_status = 0.0
        return self.engine

    def _refresh(self, now: float) -> None:
        """After a sample, outside the lock: which engine runs (every STATUS_EVERY_S, at once while none is known), and
        ComfyUI's /system_stats, kept for the next sample. One thread at a time; the other skips."""
        if not self.refresh_lock.acquire(blocking=False):
            return
        try:
            if self.engine is None or now >= self.next_status:
                self.next_status = now + STATUS_EVERY_S
                found = self._discover()
                if found is not None and (self.engine is None or found["pid"] != self.engine["pid"]):
                    self.events.write({"event": "engine_seen", "t": now, **found})
                    self.engine = found
                    self._learn_log_file()
                elif found is not None:
                    self.engine["port"] = found.get("port")
            engine = self.engine
            if engine is not None and engine.get("engine") == "comfyui" and engine.get("port") and now >= self.next_comfy:
                self.next_comfy = now + self.comfy_every
                comfy = self._comfy(engine["port"])
                if comfy:
                    self.comfy = dict(comfy, t=now)
                    self.counts["comfy"] += 1
        finally:
            self.refresh_lock.release()

    # ------------------------------------------------------------ one sample

    def sample(self, force: bool = False, refresh: bool = True) -> dict:
        """One sample into samples.jsonl (and, when due, a breakdown into smaps.jsonl); `force` reads everything now. The
        kernel's files are read and the safety limits checked first; the requests (which engine runs, ComfyUI's view)
        come after, outside the lock, with `refresh`."""
        with self.lock:
            begin = time.thread_time()
            now = self.now()
            sample = {"t": now, "time": round(time.time(), 3), "clip": self.clip}
            if self.job:
                sample["job"] = self.job
            engine = self._check_engine(now)
            if engine is None:
                self.pids = None
            else:
                pids = self.machine.tree(engine["pid"])
                self.pids = pids
                sample["engine"] = {"pid": engine["pid"], "pids": pids, "source": engine["source"]}
                sample["proc"] = self._sum([self.machine.status(pid) for pid in pids], peak=("VmHWM",))
                if force or now >= self.next_rollup:
                    started = time.thread_time()
                    sample["rollup"] = self._sum([self.machine.rollup(pid) for pid in pids])
                    cost = time.thread_time() - started
                    self.last_rollup_ms = round(cost * 1000, 2)
                    self.next_rollup = now + cost / ROLLUP_SHARE
                    self.counts["rollups"] += 1
                path = self.machine.cgroup_path(engine["pid"])
                if path:
                    sample["cgroup"] = self.machine.cgroup(path)
                if self.comfy is not None:  # ComfyUI's view, read after the previous sample ("t": when)
                    sample["comfy"], self.comfy = self.comfy, None
            sample["meminfo"] = self.machine.meminfo()
            sample["vmstat"] = self.machine.vmstat()
            if self.card:
                sample["gpu"] = self.machine.gpu(self.card)
            self._check(sample, now)
            if self.clip is not None:
                peaks = self.peaks.setdefault(self.clip, {})
                for key, value in mem_view(sample).items():
                    peaks[key] = (min if key == "avail" else max)(value, peaks.get(key, value))
            spent = time.thread_time() - begin
            self.cpu_s += spent
            sample["cost_ms"] = round(spent * 1000, 2)
            self.counts["samples"] += 1
            self.samples_file.write(sample)
            if engine is not None and not force and now >= self.next_smaps:
                self.breakdown("periodic")
        if refresh:
            self._refresh(now)
        return sample

    @staticmethod
    def _sum(parts: list, peak=()) -> dict:
        out = {}
        for values in parts:
            for key, value in (values or {}).items():
                out[key] = max(out.get(key, 0), value) if key in peak else out.get(key, 0) + value
        return out

    def _comfy(self, port: int):
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/system_stats" % port, timeout=2) as response:
                data = json.loads(response.read().decode("utf-8"))
        except (OSError, ValueError, http.client.HTTPException):
            return None
        if not isinstance(data, dict):
            return None
        out = {}
        device = (data.get("devices") or [{}])[0] or {}
        for key in ("torch_vram_total", "torch_vram_free", "vram_total", "vram_free"):
            if isinstance(device.get(key), (int, float)):
                out[key] = int(device[key]) // 1024
        system = data.get("system") or {}
        for key in ("ram_total", "ram_free"):
            if isinstance(system.get(key), (int, float)):
                out[key] = int(system[key]) // 1024
        return out

    def breakdown(self, reason: str):
        """The per-mapping breakdown of the engine's tree into smaps.jsonl; returns its record, or None without an
        engine."""
        with self.lock:
            engine = self.engine
            if engine is None:
                return None
            begin = time.thread_time()
            now = self.now()
            pids = self.machine.tree(engine["pid"])
            parts = [part for part in (self.machine.smaps(pid) for pid in pids) if part is not None]
            top, rest, total = top_categories(merge_categories(parts))
            spent = time.thread_time() - begin
            self.cpu_s += spent
            self.last_smaps_ms = round(spent * 1000, 2)
            self.next_smaps = now + max(self.smaps_every, spent / SMAPS_SHARE)
            self.counts["smaps"] += 1
            record = {"t": now, "time": round(time.time(), 3), "clip": self.clip, "reason": reason, "pids": pids,
                      "total": total, "top": top, "rest": rest, "cost_ms": self.last_smaps_ms}
            self.smaps_file.write(record, sync=True)
            return record

    def snapshot(self, clip) -> tuple:
        """(the memory now as mem_view, the breakdown now, the clip's peaks): a forced sample and breakdown at a clip's
        end."""
        with self.lock:
            sample = self.sample(force=True, refresh=False)
            record = self.breakdown("clip_end") if sample.get("engine") else None
            peaks = dict(self.peaks.get(clip, {}))
            if self.fast is not None:
                peaks.update(self.fast.clip_peaks(clip))
            return mem_view(sample), record, peaks

    # ------------------------------------------------------------ safety

    def _check(self, sample: dict, now: float) -> None:
        view = mem_view(sample)
        if self.swap_start is None and "swap_used" in view:
            self.swap_start = view["swap_used"]
        if "avail" in view and view["avail"] < self.min_available_kib:
            self.abort_with("low_memory", "MemAvailable %.2f GiB is under %.2f GiB"
                        % (view["avail"] / KIB_PER_GIB, self.min_available_kib / KIB_PER_GIB))
        if self.swap_start is not None and "swap_used" in view and \
                view["swap_used"] - self.swap_start > self.max_swap_growth_kib:
            self.abort_with("swap_growth", "swap in use grew by %.2f GiB since the run's start (limit %.2f GiB)"
                        % ((view["swap_used"] - self.swap_start) / KIB_PER_GIB,
                           self.max_swap_growth_kib / KIB_PER_GIB))
        cgroup = sample.get("cgroup") or {}
        if "oom_kill" in cgroup:
            base = self.oom_baseline.setdefault(cgroup["path"], cgroup["oom_kill"])
            if cgroup["oom_kill"] > base:
                self.abort_with("oom_kill", "the engine's cgroup %s reports %d OOM kill(s)"
                            % (cgroup["path"], cgroup["oom_kill"] - base))
        vm_oom = (sample.get("vmstat") or {}).get("oom_kill")
        if vm_oom is not None:
            if self.vm_oom is not None and vm_oom > self.vm_oom:
                self.vm_oom_at = now
                self.events.write({"event": "kernel_oom_kill", "t": now, "count": vm_oom - self.vm_oom}, sync=True)
            self.vm_oom = vm_oom
        # a kernel OOM kill anywhere on the machine and the engine gone close together: a suspicion only, which the run
        # confirms with the launcher's record of how the engine ended; each time is used once and forgotten when stale
        for name in ("vm_oom_at", "engine_gone_at"):
            if getattr(self, name) is not None and now - getattr(self, name) > OOM_WINDOW_S:
                setattr(self, name, None)
        if self.vm_oom_at is not None and self.engine_gone_at is not None:
            self.suspect_oom = "the kernel killed a process (vmstat oom_kill) %.1f s from the engine's end" % abs(
                self.vm_oom_at - self.engine_gone_at)
            self.events.write({"event": "engine_gone_near_oom", "t": now, "message": self.suspect_oom}, sync=True)
            self.vm_oom_at = self.engine_gone_at = None

    def take_suspect_oom(self):
        suspect, self.suspect_oom = self.suspect_oom, None
        return suspect

    def abort_with(self, reason: str, message: str) -> None:
        if self.abort is None:
            self.abort = (reason, message)
            self.events.write({"event": "safety", "reason": reason, "message": message, "t": self.now()}, sync=True)

    def summary(self) -> dict:
        wall = time.monotonic() - self.t0
        return {"cpu_s": round(self.cpu_s, 3), "wall_s": round(wall, 1),
                "cpu_percent": round(100 * self.cpu_s / wall, 3) if wall > 0 else None,
                "swap_start_kib": self.swap_start, "card": self.card,
                "last_rollup_ms": self.last_rollup_ms, "last_smaps_ms": self.last_smaps_ms, **self.counts,
                **(self.fast.summary() if self.fast is not None else {})}


class FastSampler:
    """At `hz` (--status-hz), in a thread of its own: the cheap kernel counters of the engine's tree (RssAnon, RssFile,
    RssShmem, VmSwap of /proc/<pid>/status) and its cgroup's memory.current, so that the seconds-long peaks of a model
    swap, which the 1 Hz sampler can miss, are seen. status.jsonl gets a line ("k": "d") when a reading moved by 64 MiB
    or more since the last such line, and once a second ("k": "m") the highest of each reading over that second. Keys:
    t (s from the run's start; the second for "m"), c (the clip), a, f, s, w (RssAnon, RssFile, RssShmem, VmSwap of the
    tree), g (memory.current), all in KiB. The highest of each over a clip goes into its record ("peak": anon_fast,
    file_fast, shmem_fast, swap_fast, cg_current_fast)."""

    def __init__(self, sampler: "Sampler", run_dir: str, hz: float, slow_load_mbps: float = 0.0,
                 slow_load_s: float = 60.0, slow_load_flat_s: float = 30.0):
        self.sampler, self.hz = sampler, hz
        self.slow_load_mbps, self.slow_load_s, self.slow_load_flat_s = slow_load_mbps, slow_load_s, slow_load_flat_s
        self.loading = None  # while a "Requested to load" has no end yet: {"model", "t", "vram", "threads"}
        self.vram = collections.deque()  # (t, the card's VRAM used, KiB), one a second
        self.file = JsonLines(os.path.join(run_dir, "status.jsonl"))
        self.stop_event = threading.Event()
        self.thread = None
        self.lock = threading.Lock()
        self.last = None  # the readings of the last "d" line
        self.second = self.second_clip = None
        self.second_max = {}
        self.peaks = {}  # clip -> {key: highest}
        self.values = None  # the last readings, for the engine log's lines
        self.cpu_s = 0.0
        self.reads = 0
        self.interval_max = None  # the highest RssAnon + RssFile + RssShmem since the peak meter's last mark
        self.loads = {}  # clip -> [{"model", "s"}]: each "Requested to load" to its "loaded completely/partially"
        self.log_path = self.log_inode = None  # the engine's log as followed: path, inode, where the next read starts
        self.log_pos = 0
        self.log_partial = b""
        self.log_lines = 0

    def start(self) -> None:
        self.tail(self.sampler.now())  # where the engine's log ends now: every line after this is read
        self.thread = threading.Thread(target=self._loop, name="media-soak-status", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        try:
            self.tail(self.sampler.now())  # what the engine wrote since the last tick: the run ends within one of its last clip
        except Exception as error:  # as in `_loop`: the files are closed all the same
            self.sampler.events.write({"event": "status_sampler_error", "error": "%s: %s" % (type(error).__name__, error)})
        if self.second_max:  # the last second's highest readings
            self.file.write({"t": self.second, "k": "m", "c": self.second_clip, **self.second_max})
            self.second_max = {}
        self.file.close()

    def _loop(self) -> None:
        period = 1.0 / self.hz
        tick = time.monotonic()
        while not self.stop_event.is_set():
            begin = time.thread_time()
            try:
                self.tick(self.sampler.now())
            except Exception as error:  # the 1 Hz sampler goes on; say once why this one stopped
                self.sampler.events.write({"event": "status_sampler_error",
                                           "error": "%s: %s" % (type(error).__name__, error)})
                return
            self.cpu_s += time.thread_time() - begin
            tick += period
            now = time.monotonic()
            if tick < now:
                tick = now + period
            self.stop_event.wait(tick - now)

    def read(self):
        """{a, f, s, w, g} now (KiB), or None without an engine."""
        engine, pids = self.sampler.engine, self.sampler.pids
        if engine is None or not pids:
            return None
        values = {}
        for pid in pids:
            text = Machine.read(os.path.join(self.sampler.machine.proc, str(pid), "status"))
            if text is None:
                continue
            fields = parse_kb_lines(text)
            for key, name in FAST_FIELDS:
                if name in fields:
                    values[key] = values.get(key, 0) + fields[name]
        # Asked every time: an engine that starts moves into a scope of its own (`systemd-run --scope`) and keeps its pid.
        path = self.sampler.machine.cgroup_path(engine["pid"])
        text = path and Machine.read(os.path.join(self.sampler.machine.sys, "fs", "cgroup", path.lstrip("/"), "memory.current"))
        if text and text.strip().isdigit():
            values["g"] = int(text) // 1024
        self.reads += 1
        return values or None

    def tick(self, now: float) -> None:
        values = self.read()
        self.values = values
        clip = self.sampler.clip
        second = int(now)
        if self.second is not None and second != self.second and self.second_max:
            self.file.write({"t": self.second, "k": "m", "c": self.second_clip, **self.second_max})
            self.second_max = {}
        if values is None:
            self.loading = None  # no engine: no load to watch
            self.tail(now)  # the log's lines still count (a cold start prints before the engine is seen)
            return
        if second != self.second:
            self.second, self.second_clip = second, clip
            self._vram_second(now)
        for key, value in values.items():
            self.second_max[key] = max(value, self.second_max.get(key, value))
        rss = values.get("a", 0) + values.get("f", 0) + values.get("s", 0)
        with self.lock:
            self.interval_max = rss if self.interval_max is None else max(rss, self.interval_max)
        if clip is not None:
            with self.lock:
                peaks = self.peaks.setdefault(clip, {})
                for key, value in values.items():
                    peaks[key] = max(value, peaks.get(key, value))
        if self.last is None or any(abs(value - self.last.get(key, 0)) >= STATUS_STEP_KIB for key, value in values.items()):
            self.file.write({"t": round(now, 2), "k": "d", "c": clip, **values})
            self.last = values
        self.tail(now)
        self._check_slow_load(now)

    # ------------------------------------------------------------ the slow-load guard (no page-table read: those
    # block on the engine's mmap_lock in the very stalls it is for)

    def _vram_second(self, now: float) -> None:
        card = self.sampler.card
        vram = self.sampler.machine.gpu(card).get("vram_used") if card else None
        if vram is None:
            return
        self.vram.append((now, vram))
        while self.vram and self.vram[0][0] < now - max(self.slow_load_s, self.slow_load_flat_s) - 5:
            self.vram.popleft()
        load = self.loading
        if load is not None and (load["vram_min"] is None or vram < load["vram_min"]):
            load["vram_min"], load["t_min"] = vram, now  # the previous model leaves the card first

    def threads(self) -> dict:
        """tid -> (name, state, user ticks, system ticks) of the engine's main process, from /proc/<pid>/task/*/stat."""
        engine = self.sampler.engine
        if engine is None:
            return {}
        task_dir = os.path.join(self.sampler.machine.proc, str(engine["pid"]), "task")
        out = {}
        try:
            tids = os.listdir(task_dir)
        except OSError:
            return out
        for tid in tids:
            text = Machine.read(os.path.join(task_dir, tid, "stat"))
            if not text or ")" not in text:
                continue
            name = text[text.find("(") + 1:text.rfind(")")]
            fields = text.rsplit(")", 1)[1].split()
            with contextlib.suppress(IndexError, ValueError):
                out[tid] = (name, fields[0], int(fields[11]), int(fields[12]))
        return out

    def _load_line(self, now: float, text: str) -> None:
        if self.loading is not None and any(end in text for end in LOADED):
            clip = self.sampler.clip if self.sampler.clip is not None else self.sampler.last_clip
            with self.lock:
                self.loads.setdefault(clip, []).append({"model": self.loading["model"],
                                                        "s": round(now - self.loading["t"], 1)})
        if "Requested to load" in text:
            vram = self.vram[-1][1] if self.vram else None
            self.loading = {"model": text.split("Requested to load", 1)[1].strip(), "t": now, "vram": vram,
                            "vram_min": vram, "t_min": now, "threads": self.threads()}
        elif any(end in text for end in LOAD_ENDS):
            self.loading = None

    def _check_slow_load(self, now: float) -> None:
        """Abort (slow_load) a model load that is stuck: its "Requested to load" has had no end and the sampler no step
        for slow_load_s, the card's VRAM grew by less than slow_load_mbps (MB = 10^6 bytes) over the last slow_load_s
        counted from no earlier than its lowest point since the request (ComfyUI first moves the previous model off the
        card: 14 GB of text encoder going away is no slow load), and it has stayed within 64 MiB for slow_load_flat_s
        (a slow load that still moves goes on; the hang guard is the last resort)."""
        load = self.loading
        if not self.slow_load_mbps or load is None or self.sampler.abort:
            return
        stepped = self.sampler.step_at
        if stepped is not None and stepped >= now - self.slow_load_s:
            return
        start = max(now - self.slow_load_s, load["t_min"])
        window = [(t, vram) for t, vram in self.vram if t >= start - 0.5]
        if len(window) < 2 or window[-1][0] - window[0][0] < 0.9 * self.slow_load_s:
            return  # too few readings since the lowest point to judge
        (t0, vram0), (t1, vram1) = window[0], window[-1]
        rate = (vram1 - vram0) * 1024 / (t1 - t0) / 1e6
        if rate >= self.slow_load_mbps:
            return
        recent = [(t, vram) for t, vram in self.vram if t >= now - self.slow_load_flat_s - 0.5]
        flat = [vram for _, vram in recent]
        if len(recent) < 2 or recent[-1][0] - recent[0][0] < 0.9 * self.slow_load_flat_s or \
                max(flat) - min(flat) > SLOW_LOAD_FLAT_KIB:
            return  # still moving, or not long enough to tell
        tick = os.sysconf("SC_CLK_TCK")
        before, after = load["threads"] or {}, self.threads()
        threads = []
        for tid, (name, state, user, system) in after.items():
            old = before.get(tid, (name, state, 0, 0) if before else (name, state, user, system))
            threads.append({"tid": int(tid), "name": name, "state": state,
                            "user_s": round((user - old[2]) / tick, 2), "system_s": round((system - old[3]) / tick, 2)})
        threads.sort(key=lambda thread: -(thread["user_s"] + thread["system_s"]))
        values = self.values or {}
        record = {"model": load["model"], "since_t": load["t"], "seconds": round(now - load["t"], 1),
                  "vram_load_start_kib": load["vram"], "vram_min_kib": load["vram_min"],
                  "since_min_s": round(now - load["t_min"], 1), "vram_window_start_kib": vram0, "vram_now_kib": vram1,
                  "flat_s": self.slow_load_flat_s, "flat_range_kib": max(flat) - min(flat),
                  "window_s": round(t1 - t0, 1), "mbps": round(rate, 1), "RssAnon": values.get("a"),
                  "RssFile": values.get("f"), "threads_user_s": round(sum(t["user_s"] for t in threads), 2),
                  "threads_system_s": round(sum(t["system_s"] for t in threads), 2),
                  "states": dict(collections.Counter(t["state"] for t in threads)), "threads": threads[:10]}
        self.sampler.events.write({"event": "slow_load", "t": now, "clip": self.sampler.clip, **record}, sync=True)
        self.sampler.abort_with("slow_load", "the load of %s is stuck: %.1f MB/s of VRAM over the last %.0f s (under %g "
                                "MB/s), within %d MiB for %.0f s, %.0f s after its \"Requested to load\", with no sampler "
                                "step" % (load["model"], rate, t1 - t0, self.slow_load_mbps, SLOW_LOAD_FLAT_KIB >> 10,
                                          self.slow_load_flat_s, now - load["t"]))

    def tail(self, now: float) -> None:
        """New lines of the engine's log (the launcher's log_file), from its end when first followed: each model or
        prompt line (LOG_MARKERS) becomes an engine_log event with the readings of this tick, and a mark of the peak
        meter (the peaks since the previous mark)."""
        path = self.sampler.log_file
        if not path:
            return
        try:
            info = os.stat(path)
        except OSError:
            return
        if path != self.log_path:
            self.log_path, self.log_inode, self.log_pos, self.log_partial = path, info.st_ino, info.st_size, b""
            return
        if info.st_ino != self.log_inode or info.st_size < self.log_pos:  # a new file, or the same one emptied
            self.log_inode, self.log_pos, self.log_partial = info.st_ino, 0, b""
        if info.st_size == self.log_pos:
            return
        with open(path, "rb") as stream:
            stream.seek(self.log_pos)
            data = stream.read(min(info.st_size - self.log_pos, LOG_READ_MAX))
        self.log_pos += len(data)
        lines = (self.log_partial + data).split(b"\n")
        self.log_partial = lines.pop()
        for raw in lines:
            text = ANSI.sub("", raw.decode("utf-8", "replace")).strip()
            if text.startswith("[INFO]"):
                text = text[len("[INFO]"):].strip()
            if any(marker in text for marker in LOG_MARKERS):
                self._load_line(now, text)
                self.log_lines += 1
                # a line read after a clip ended ("Prompt executed") is that clip's
                clip = self.sampler.clip if self.sampler.clip is not None else self.sampler.last_clip
                peaks = self.sampler.meter.mark("log", clip, line=text[:300]) or {}
                self.sampler.events.write({"event": "engine_log", "t": now, "clip": clip, "line": text[:300],
                                           **(self.values or {}), "peak_kib": peaks.get("peak_kib"),
                                           "hwm_kib": peaks.get("hwm_kib")})

    def clip_loads(self, clip) -> list:
        with self.lock:
            return list(self.loads.get(clip) or [])

    def take_interval_max(self):
        """The highest Rss read since the last call (the peak meter's interval), and a new interval."""
        with self.lock:
            value, self.interval_max = self.interval_max, None
            return value

    def clip_peaks(self, clip) -> dict:
        """The clip's highest readings under mem_view's names with "_fast" (anon_fast, cg_current_fast, ...)."""
        with self.lock:
            return {FAST_NAMES[key] + "_fast": value for key, value in (self.peaks.get(clip) or {}).items()}

    def summary(self) -> dict:
        wall = time.monotonic() - self.sampler.t0
        return {"status_hz": self.hz, "status_reads": self.reads, "status_cpu_s": round(self.cpu_s, 3),
                "engine_log_lines": self.log_lines,
                "status_cpu_percent": round(100 * self.cpu_s / wall, 3) if wall > 0 else None}


class PeakMeter:
    """The highest memory between two moments of a run: the engine's cgroup memory.peak, read through a file descriptor
    of our own and reset by a write to it (cgroup v2 since Linux 6.12: the reset counts for that descriptor only, the
    cgroup's own peak is untouched), and the highest RssAnon + RssFile + RssShmem of the engine's tree that the status
    sampler read in the interval (10 Hz). Each mark (a clip's start and end, each node change seen in the job, each model
    line of the engine's log) writes into peaks.jsonl what the interval since the previous mark reached: t and since (s
    from the run's start), clip, reason, the node that ran in it (node, class), peak_kib (memory.peak), rss_max_kib (the
    10 Hz readings), hwm_kib (VmHWM of the engine's main process: its whole life's, or the interval's with --reset-hwm),
    "first" for an interval that began with this engine, and the log's line. --reset-hwm writes 5 to
    /proc/<pid>/clear_refs at each mark; the kernel takes the engine's mmap_lock for writing to do it, which waits for
    and then holds up the engine's page faults, so it is off unless asked for."""

    def __init__(self, sampler: "Sampler", run_dir: str, reset_hwm: bool = False):
        self.sampler = sampler
        self.reset_hwm = reset_hwm
        self.file = JsonLines(os.path.join(run_dir, "peaks.jsonl"))
        self.lock = threading.Lock()
        self.fd = self.fd_path = None
        self.pid = None  # the engine whose VmHWM the last mark reset
        self.since = None  # when the interval began
        self.during = None  # {"node", "class"} that runs in the interval
        self.problems = set()

    def close(self) -> None:
        with self.lock:
            if self.fd is not None:
                with contextlib.suppress(OSError):
                    os.close(self.fd)
                self.fd = None
            self.file.close()

    def _problem(self, what: str, error) -> None:
        if what not in self.problems:  # said once: a kernel without the per-descriptor reset, a refused write
            self.problems.add(what)
            self.sampler.events.write({"event": "peak_meter_problem", "what": what, "error": str(error)})

    def _peak_fd(self, pid: int):
        path = self.sampler.machine.cgroup_path(pid)
        path = path and os.path.join(self.sampler.machine.sys, "fs", "cgroup", path.lstrip("/"), "memory.peak")
        if path != self.fd_path:
            if self.fd is not None:
                with contextlib.suppress(OSError):
                    os.close(self.fd)
            self.fd, self.fd_path = None, path
            if path:
                try:
                    self.fd = os.open(path, os.O_RDWR)
                    os.write(self.fd, b"reset\n")
                except OSError as error:
                    self._problem("memory.peak", error)
        return self.fd

    def mark(self, reason: str, clip, node=None, line=None):
        """Close the interval since the previous mark (its record, or None without an engine) and begin the next; `node`
        ({"node", "class"}) is what runs from now on (a clip's start and end begin an interval with no node)."""
        with self.lock:
            now = self.sampler.now()
            engine = self.sampler.engine
            record = None
            if engine is not None:
                pid = engine["pid"]
                fresh = pid != self.pid
                peak = None
                fd = self._peak_fd(pid)
                if fd is not None:
                    try:
                        peak = int(os.pread(fd, 64, 0)) // 1024
                        os.write(fd, b"reset\n")
                    except (OSError, ValueError) as error:
                        self._problem("memory.peak", error)
                hwm = (self.sampler.machine.status(pid) or {}).get("VmHWM")
                if self.reset_hwm:
                    try:
                        with open(os.path.join(self.sampler.machine.proc, str(pid), "clear_refs"), "w") as stream:
                            stream.write("5")
                    except OSError as error:
                        self._problem("clear_refs", error)
                fast = self.sampler.fast
                self.pid = pid
                record = {"t": now, "since": self.since, "clip": clip, "reason": reason, **(self.during or {}),
                          "peak_kib": peak, "rss_max_kib": fast.take_interval_max() if fast else None, "hwm_kib": hwm}
                if fresh:
                    record["first"] = True
                if line:
                    record["line"] = line
                self.file.write(record)
            self.since = now
            if reason != "log":
                self.during = node
            return record


# ---------------------------------------------------------------- run

def load_prompts(path: str) -> list:
    """The prompts file, checked: a list of objects with a prompt; seeds default to 1000 + index; image and subject
    paths are made absolute (relative to the file) and must exist."""
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except (OSError, ValueError) as error:
        raise SetupError("cannot read the prompts file %s: %s" % (path, error)) from error
    if not isinstance(data, list) or not data:
        raise SetupError("the prompts file must hold a non-empty JSON list")
    out = []
    for index, item in enumerate(data):
        where = "prompt %d" % index
        if not isinstance(item, dict):
            raise SetupError("%s is not an object" % where)
        unknown = sorted(set(item) - PROMPT_KEYS)
        if unknown:
            raise SetupError("%s: unknown key(s) %s (known: %s)" % (where, ", ".join(unknown), ", ".join(sorted(PROMPT_KEYS))))
        if not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
            raise SetupError("%s: \"prompt\" must be a non-empty string" % where)
        spec = dict(item)
        spec.setdefault("seed", 1000 + index)
        for key in ("seed", "width", "height", "frames", "sound"):
            if key in spec and (isinstance(spec[key], bool) or not isinstance(spec[key], int)):
                raise SetupError("%s: %s must be a whole number" % (where, key))
        image = spec.get("image")
        if image is not None:
            if not isinstance(image, str) or not image:
                raise SetupError("%s: image must be null, \"first-frame-of:K\" or a path" % where)
            match = FIRST_FRAME_OF.fullmatch(image)
            if match:
                if int(match.group(1)) == 0:
                    raise SetupError("%s: first-frame-of:0 names no clip (clips count from 1; -1 is the previous)" % where)
            elif image.startswith("first-frame-of"):
                raise SetupError("%s: %r is not first-frame-of:K" % (where, image))
            else:
                full = image if os.path.isabs(image) else os.path.join(os.path.dirname(os.path.abspath(path)), image)
                if not os.path.isfile(full):
                    raise SetupError("%s: no image file %s" % (where, full))
                spec["image_path"] = full
        subjects = spec.get("subjects")
        if subjects is not None:
            if not isinstance(subjects, list) or not subjects or \
                    not all(isinstance(subject, str) and subject for subject in subjects):
                raise SetupError("%s: subjects must be null or a non-empty list of image paths" % where)
            if image is not None:
                raise SetupError("%s: subjects and image do not go together in one clip" % where)
            spec["subject_paths"] = []
            for subject in subjects:
                full = subject if os.path.isabs(subject) else os.path.join(os.path.dirname(os.path.abspath(path)), subject)
                if not os.path.isfile(full):
                    raise SetupError("%s: no subject image file %s" % (where, full))
                spec["subject_paths"].append(full)
        out.append(spec)
    return out


def read_key(path):
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as stream:
            key = stream.read().strip()
    except OSError as error:
        raise SetupError("cannot read the API key file %s: %s" % (path, error.strerror)) from error
    if not key:
        raise SetupError("the API key file %s is empty" % path)
    return key


def job_line(job: dict) -> str:
    """The running job as one short line for the samples: state, stage, step."""
    parts = [str(job.get("state"))]
    if job.get("stage"):
        parts.append(str(job["stage"]))
    if job.get("step") is not None:
        parts.append("%s/%s" % (job.get("step"), job.get("steps")))
    if job.get("position") is not None:
        parts.append("pos %s" % job["position"])
    return " ".join(parts)


def next_clip_estimate(records: list) -> tuple:
    """(seconds, how) the next clip should take, from the finished clips' records, or (None, None) before any: the
    slowest warm clip; while there is none, the cold clip (the one that started the engine, its models read from the
    disk) without its engine start and its first model loads (the engine log's "Requested to load" to "loaded", else
    its loader nodes), but at least COLD_FLOOR of it."""
    warm = [record["wall_s"] for record in records if not record.get("engine_loaded")]
    if warm:
        return max(warm), "the slowest warm clip"
    estimates = []
    for record in records:
        phases = record.get("phases") or {}
        base = record["wall_s"] - (phases.get("engine") or 0.0)
        loads = record.get("model_load_s") or phases.get("load") or 0.0
        estimates.append(max(base - loads, COLD_FLOOR * base))
    if estimates:
        return max(estimates), "the cold clip without its engine start and first model loads"
    return None, None


def running_node(job: dict):
    """The node the job runs now ({"node", "class"}: the last of its node times without seconds), or None."""
    nodes = job.get("nodes") if isinstance(job.get("nodes"), list) else []
    for node in reversed(nodes):
        if isinstance(node, dict) and node.get("s") is None:
            return {"node": node.get("node"), "class": node.get("class")}
    return None


def progress_mark(job: dict) -> tuple:
    """What changes while a job makes progress: its state, stage, step, timeline, queue position and node times."""
    nodes = job.get("nodes") if isinstance(job.get("nodes"), list) else []
    return (job.get("state"), job.get("stage"), job.get("step"), job.get("steps"), len(job.get("timeline") or []),
            job.get("position"), len(nodes), sum(1 for node in nodes if isinstance(node, dict) and node.get("s") is not None))


class Run:
    def __init__(self, args):
        self.args = args
        self.dir = os.path.abspath(args.out)
        self.machine = Machine(args.proc_root, args.sys_root)
        self.signal = self.signal_at = None
        self.interruptible = False  # the main thread is in a launcher request that a signal may interrupt
        self.end = None  # (reason, message) once the run must end
        self.files = {}  # clip -> its downloaded file
        self.walls = []  # wall times of the finished clips
        self.done_records = []  # the finished clips' records, for the next clip's estimate
        self.failed = 0
        self.last_engine_pid = None
        self.job_id = None
        self.events = self.sampler = self.clips_file = None
        self.meta = {}

    # ------------------------------------------------------------ the launcher

    def _timeout(self, wanted: float) -> float:
        """A request's timeout: after a signal, at most what is left of SIGNAL_WAIT_S (at least 0.5 s)."""
        if not self.signal:
            return wanted
        return max(0.5, min(wanted, self.signal_at + SIGNAL_WAIT_S - time.monotonic()))

    def call(self, method: str, path: str, body=None, timeout=None, raw: bool = False) -> tuple:
        """A launcher request, tried again while the launcher does not answer, for up to --launcher-grace-s. A signal
        interrupts the request (status 0 then) and ends the retries; after it, timeouts are cut (`_timeout`)."""
        first = None
        while True:
            try:
                self.interruptible = True
                try:
                    if self.signal and time.monotonic() > self.signal_at + SIGNAL_WAIT_S + 0.5:
                        return 0, b"" if raw else {"error": {"code": "interrupted", "message": "no time left"}}
                    return self.launcher.request(method, path, body, self._timeout(timeout or self.launcher.timeout), raw)
                finally:
                    self.interruptible = False
            except Interrupted:
                return 0, b"" if raw else {"error": {"code": "interrupted", "message": "a signal came during the request"}}
            except OSError as error:
                if self.signal:
                    raise LauncherGone("the launcher did not answer after %s: %s" % (self.signal, error)) from error
                now = time.monotonic()
                first = first if first is not None else now
                if now - first > self.args.launcher_grace_s:
                    raise LauncherGone("the launcher at %s has not answered for %d s (%s)"
                                       % (self.args.launcher, now - first, error)) from error
                self._sleep(min(2.0, self.args.poll))

    def engine_status(self) -> dict:
        with contextlib.suppress(OSError):
            code, status = self.launcher.request("GET", "/api/status", timeout=self._timeout(5))
            if code == 200 and isinstance(status, dict):
                return status.get("engine") or {}
        return {}

    def get_job(self, job_id: str):
        """The job by its id (GET /api/media/jobs/<id>), or None when the launcher does not show it."""
        code, reply = self.call("GET", "/api/media/jobs/" + urllib.parse.quote(job_id))
        job = reply.get("job") if code == 200 and isinstance(reply, dict) else None
        return job if isinstance(job, dict) else None

    def cancel(self, job_id: str, job: dict) -> dict:
        """Cancel the job through the launcher and wait up to CANCEL_WAIT_S for it to end; the last view of it."""
        with contextlib.suppress(LauncherGone):
            code, reply = self.call("POST", "/api/media/jobs/cancel", {"id": job_id}, timeout=15)
            self.events.write({"event": "cancel", "job": job_id, "status": code}, sync=True)
            deadline = time.monotonic() + self.args.cancel_wait_s
            while time.monotonic() < self._cut(deadline):
                seen = self.get_job(job_id)
                if seen is not None:
                    job = seen
                    if job.get("state") in TERMINAL:
                        return job
                self._sleep(self.args.poll)
            self.events.write({"event": "cancel_timeout", "job": job_id, "state": job.get("state")}, sync=True)
        return job

    def stop_engine(self, why: str) -> None:
        """POST /api/engine/stop, only while the launcher's engine runs this run's model; waits for it to stop, or to be
        `stuck` (`main` then says so)."""
        engine = self.engine_status()
        if engine.get("model_id") != self.args.model or engine.get("state") not in ACTIVE_ENGINE:
            self.events.write({"event": "engine_stop_skipped", "why": why, "engine": engine.get("engine"),
                               "model_id": engine.get("model_id"), "state": engine.get("state")})
            return
        try:
            code, reply = self.call("POST", "/api/engine/stop", {}, timeout=15)
        except LauncherGone as error:
            self.events.write({"event": "engine_stop_failed", "why": why, "error": str(error)}, sync=True)
            return
        self.events.write({"event": "engine_stop", "why": why, "status": code, "pid": engine.get("pid")}, sync=True)
        deadline = time.monotonic() + self.args.engine_stop_wait_s
        while time.monotonic() < self._cut(deadline):
            state = self.engine_status().get("state")
            if state == "stuck" or state not in ACTIVE_ENGINE:
                self.events.write({"event": "engine_stuck" if state == "stuck" else "engine_stopped"}, sync=True)
                return
            self._sleep(self.args.poll)
        self.events.write({"event": "engine_stop_timeout"}, sync=True)

    # ------------------------------------------------------------ setup

    def setup(self) -> None:
        args = self.args
        if os.path.isdir(self.dir) and os.listdir(self.dir):
            raise SetupError("%s is not empty: give each run a directory of its own" % self.dir)
        if args.clips < 1:
            raise SetupError("--clips must be at least 1")
        self.prompts = load_prompts(args.prompts)
        self.launcher = Launcher(args.launcher, read_key(args.api_key_file))
        try:
            code, status = self.launcher.request("GET", "/api/status", timeout=10)
            models_code, models = self.launcher.request("GET", "/api/models", timeout=60)
        except OSError as error:
            raise SetupError("the launcher at %s does not answer: %s" % (args.launcher, error)) from error
        if code != 200 or models_code != 200:
            raise SetupError("the launcher at %s answered %d/%d: %s" % (args.launcher, code, models_code,
                                                                       error_text(status if code != 200 else models)))
        model = next((m for m in models.get("models") or [] if m.get("id") == args.model), None)
        if model is None:
            known = ", ".join(m.get("id", "?") for m in models.get("models") or [] if m.get("media"))
            raise SetupError("no registered model %r (image and video models: %s)" % (args.model, known or "none"))
        media = model.get("media") or {}
        if not media:
            raise SetupError("%s is not an image or video model" % args.model)
        references = (media.get("settings") or {}).get("references") or []
        self.first_slot = references.index("first") if "first" in references else None
        if self.first_slot is None and any(spec.get("image") for spec in self.prompts):
            raise SetupError("%s has no start-frame slot (references: %s), and the prompts give images"
                             % (args.model, references))
        subject_slots = references.count("subject")
        asked = max((len(spec.get("subjects") or ()) for spec in self.prompts), default=0)
        if asked > subject_slots:
            raise SetupError("%s has %d subject slots (references: %s), and a prompt gives %d subject images"
                             % (args.model, subject_slots, references, asked))
        os.makedirs(os.path.join(self.dir, "clips"), exist_ok=True)
        engine = status.get("engine") or {}
        self.log_file = engine.get("log_file")
        self.meta = {"tool": "media-soak", "label": args.label, "note": args.note, "model_id": args.model,
                     "launcher": args.launcher,
                     "launcher_version": status.get("version"), "prompts_file": os.path.abspath(args.prompts),
                     "prompts": self.prompts, "clips": args.clips,
                     "args": {key: value for key, value in vars(args).items() if key not in ("command",)},
                     "model": {"name": model.get("name"), "path": model.get("path"), "family": media.get("family"),
                               "engine": media.get("engine"), "files": media.get("files"), "references": references},
                     "started_at": time.time(), "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "host": {"kernel": os.uname().release, "mem_total_kib": self.machine.meminfo().get("MemTotal")},
                     "engine_at_start": engine, "end": None}
        write_json(os.path.join(self.dir, "meta.json"), self.meta)
        self.events = Events(os.path.join(self.dir, "events.jsonl"))
        self.clips_file = JsonLines(os.path.join(self.dir, "clips.jsonl"))
        self.sampler = Sampler(self.machine, self.dir, self.launcher, self.events, interval=args.interval,
                               smaps_every=args.smaps_every, comfy_every=args.comfy_every, state_dir=args.state_dir,
                               gpu_pci=args.gpu_pci, min_available_kib=int(args.min_available_gib * KIB_PER_GIB),
                               max_swap_growth_kib=int(args.max_swap_growth_gib * KIB_PER_GIB), status_hz=args.status_hz,
                               slow_load_mbps=args.slow_load_mbps, slow_load_s=args.slow_load_seconds,
                               slow_load_flat_s=args.slow_load_flat_seconds,
                               reset_hwm=args.reset_hwm)
        self.sampler.log_file = self.log_file
        self.events.write({"event": "start", "label": args.label, "model_id": args.model, "clips": args.clips,
                           "engine": {key: engine.get(key) for key in ("state", "engine", "model_id", "pid")},
                           "gpu_card": self.sampler.card})

    # ------------------------------------------------------------ the run

    def main(self) -> int:
        try:
            self.setup()
        except SetupError as error:
            print("media-soak: %s" % error, file=sys.stderr)
            return EXIT["setup"]
        previous = {sig: signal.signal(sig, self._on_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
        self.t0 = time.monotonic()
        self.deadline = self.t0 + self.args.max_minutes * 60 if self.args.max_minutes else None
        self.sampler.sample()  # the baselines (swap, OOM kills), and a limit already crossed ends the run before a clip
        self.sampler.start()
        try:
            self._clips()
        except LauncherGone as error:
            self.end = ("signal", "%s received; then %s" % (self.signal, error)) if self.signal else \
                ("launcher_unreachable", str(error))
            if self.signal and self.job_id:
                self.cancel(self.job_id, {})
        except Exception as error:  # a bug of this tool: end the run cleanly and keep the traceback
            self.end = ("internal_error", "%s: %s" % (type(error).__name__, error))
            self.events.write({"event": "internal_error", "traceback": traceback.format_exc()}, sync=True)
            if self.job_id:
                with contextlib.suppress(Exception):
                    self.cancel(self.job_id, {})
        reason, message = self._ending()
        self._provisional_end(reason, message)
        try:
            if reason in SAFETY or self.args.stop_engine_at_end:
                with contextlib.suppress(LauncherGone):
                    self.stop_engine(reason)
        finally:
            self.sampler.stop()
            code, engine = EXIT[reason], self.engine_status()
            if engine.get("state") == "stuck" and reason != "card_stuck":
                message = "%s; %s" % (message, engine.get("error"))
            self.meta.update(end={"reason": reason, "code": code, "message": message, "at": time.time()},
                             engine_at_end=engine, sampler=self.sampler.summary(),
                             clips_done=len(self.walls), clips_failed=self.failed, engine_log_file=self.sampler.log_file)
            write_json(os.path.join(self.dir, "meta.json"), self.meta)
            self.events.write({"event": "end", "reason": reason, "code": code, "message": message}, sync=True)
            self.events.close()
            self.clips_file.close()
            self._summary()
            for sig, handler in previous.items():
                signal.signal(sig, handler)
        print("media-soak: %s (exit %d): %s; %s" % (reason, code, message, os.path.join(self.dir, "summary.md")),
              file=sys.stderr)
        return code

    def _on_signal(self, signum, frame) -> None:
        if self.signal is None:
            self.signal = signal.Signals(signum).name
            self.signal_at = time.monotonic()
        if self.interruptible:
            self.interruptible = False
            raise Interrupted()

    def _sleep(self, seconds: float) -> None:
        """A pause of the main thread that a signal shortens."""
        deadline = time.monotonic() + seconds
        while not self.signal and time.monotonic() < deadline:
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def _provisional_end(self, reason: str, message: str) -> None:
        """meta.json's end as soon as the run knows it must end, before any request: a SIGKILL that comes before the
        final end leaves this one."""
        self.meta["end"] = {"reason": reason, "code": EXIT[reason], "message": message, "at": time.time(),
                            "provisional": True}
        with contextlib.suppress(OSError):
            write_json(os.path.join(self.dir, "meta.json"), self.meta)

    def _cut(self, deadline: float) -> float:
        """A wait's deadline, cut to SIGNAL_WAIT_S after a signal."""
        return min(deadline, self.signal_at + SIGNAL_WAIT_S) if self.signal else deadline

    def _ending(self) -> tuple:
        if self.end:
            return self.end
        if self.failed:
            return "clips_failed", "%d of %d clips failed or were skipped" % (self.failed, self.args.clips)
        return "done", "%d clips done" % len(self.walls)

    def _pending_end(self, last_progress=None):
        """(reason, message) when the run must end now: a signal, a safety limit, the time limit, a hang."""
        if self.signal:
            return "signal", "%s received" % self.signal
        if self.sampler.abort:
            return self.sampler.abort
        now = time.monotonic()
        if self.deadline is not None and now >= self.deadline:
            return "time_limit", "--max-minutes %g reached" % self.args.max_minutes
        if last_progress is not None and now - last_progress > self.args.hang_minutes * 60:
            return "hang", "the job made no progress for %.1f min" % ((now - last_progress) / 60)
        return None

    def _card_stuck(self, job: dict):
        """(reason, message) when the job waits for a card that does not answer: the launcher starts nothing on it until the
        PC is restarted. The message is the launcher's sentence."""
        engine = self.engine_status() if job.get("state") == "waiting" else {}
        return ("card_stuck", engine.get("error")) if engine.get("state") == "stuck" else None

    def _summary(self) -> None:
        try:
            write_summary(self.dir)
        except Exception as error:  # the measurements are on disk; `summary RUN_DIR` makes it again
            print("media-soak: summary failed: %s: %s" % (type(error).__name__, error), file=sys.stderr)

    def _clips(self) -> None:
        width = max(2, len(str(self.args.clips)))
        for clip in range(1, self.args.clips + 1):
            self.end = self._pending_end()
            if self.end:
                return
            if self.deadline is not None:
                estimate, source = next_clip_estimate(self.done_records)
                left = self.deadline - time.monotonic()
                forced = self.args.start_if_left is not None and left >= self.args.start_if_left
                if estimate is not None and estimate > left and not forced:
                    self.end = ("time_limit", "clip %d not started: it should take about %.0f s (%s) and %.0f s are "
                                "left of --max-minutes %g" % (clip, estimate, source, left, self.args.max_minutes))
                    self.events.write({"event": "time_limit", "message": self.end[1]}, sync=True)
                    return
            record = self._clip(clip, width)
            if self.sampler.abort and not self.end:  # a safety limit crossed during the clip wins over how the clip ended
                self.end = self.sampler.abort
            self.clips_file.write(record, sync=True)
            self.events.write({"event": "clip_end", "clip": clip, "state": record["state"],
                               "wall_s": record.get("wall_s"), "error": record.get("error")}, sync=True)
            self._summary()
            if record["state"] == "done":
                self.walls.append(record["wall_s"])
                self.done_records.append(record)
            elif not self.end:
                self.failed += 1
            if self.end:
                return
            if record.get("engine_lost") and not self.args.keep_going:
                self.end = ("engine_lost", "clip %d: %s" % (clip, record.get("error") or "the engine changed"))
                return

    def _clip(self, clip: int, width: int) -> dict:
        index = (clip - 1) % len(self.prompts)
        spec = self.prompts[index]
        record = {"clip": clip, "prompt": index + 1, "seed": spec["seed"], "image": spec.get("image"),
                  "subjects": spec.get("subjects"),
                  **{key: spec[key] for key in ("width", "height", "frames", "sound") if key in spec},
                  "label": self.args.label, "state": None, "error": None, "message": None}
        start_engine = self.engine_status()
        record["engine_pid_start"] = start_engine.get("pid")
        if start_engine.get("log_file"):
            self.sampler.log_file = start_engine["log_file"]
        params = {key: spec[key] for key in ("prompt", "negative", "seed", "width", "height", "frames", "sound")
                  if key in spec}
        if spec.get("image"):
            try:
                params["reference_images"] = [None] * self.first_slot + [self._start_image(clip, spec)]
            except Exception as error:
                record.update(state="skipped", error="start frame: %s" % error)
                return record
        if spec.get("subjects"):
            try:  # the subject slots come first; the images share the request body's room
                limit = MAX_IMAGE_URL // len(spec["subject_paths"])
                params["reference_images"] = [image_data_url(path, limit) for path in spec["subject_paths"]]
            except Exception as error:
                record.update(state="skipped", error="subject images: %s" % error)
                return record
        self.events.write({"event": "clip_start", "clip": clip, "prompt": index + 1, "seed": spec["seed"],
                           "image": spec.get("image"), "subjects": spec.get("subjects")})
        self.sampler.set_clip(clip, "submitting")
        self.sampler.meter.mark("clip_start", clip)
        started = time.monotonic()
        record["started_t"] = self.sampler.now()
        job = self._submit(params, record)
        if job is not None:
            self.job_id = job["id"]
            record["job_id"] = job["id"]
            job = self._follow(clip, job)
        record["wall_s"] = round(time.monotonic() - started, 2)
        record["ended_t"] = self.sampler.now()
        self.sampler.meter.mark("clip_end", clip)
        mem_end, top, peaks = self.sampler.snapshot(clip)
        self.sampler.set_clip(None)
        self.job_id = None
        record.update(mem_end=mem_end, peak=peaks, top_end=(top or {}).get("top"))
        if self.sampler.fast is not None:
            loads = self.sampler.fast.clip_loads(clip)
            record.update(model_loads=loads, model_load_s=round(sum(load["s"] for load in loads), 1))
        if job is not None:
            self._record_job(record, job)
        if record["state"] == "done":
            self._download(record, job, clip, width)
        end_engine = self.engine_status()
        record["engine_pid_end"] = end_engine.get("pid")
        if end_engine.get("log_file"):
            self.sampler.log_file = end_engine["log_file"]
        self._judge_engine_end(record, end_engine)
        if end_engine.get("state") in ACTIVE_ENGINE and end_engine.get("argv"):
            running = {key: end_engine.get(key) for key in ("engine", "model_id", "pid", "started_at", "argv", "env")}
            if running != self.meta.get("engine_running"):  # the engine as the clips ran on it (an arm's flags)
                self.meta["engine_running"] = running
                write_json(os.path.join(self.dir, "meta.json"), self.meta)
        before = self.last_engine_pid if self.last_engine_pid is not None else record["engine_pid_start"]
        record["engine_restarted"] = bool(before and record["engine_pid_end"] and record["engine_pid_end"] != before)
        record["engine_lost"] = record["engine_restarted"] or record.get("message") == "engine_stopped" or \
            (record["state"] in ("failed", "lost") and before is not None and not record["engine_pid_end"])
        if record["engine_pid_end"]:
            self.last_engine_pid = record["engine_pid_end"]
        return record

    def _judge_engine_end(self, record: dict, engine: dict) -> None:
        """How the engine ended, when it did during the clip: the launcher's record (`exit`: code, signal, oom_kill)
        goes into the clip's record, and an OOM kill ends the run as one (not as "engine lost")."""
        suspect = self.sampler.take_suspect_oom()
        end = engine.get("exit") if engine.get("state") not in ACTIVE_ENGINE else None
        if end:
            record["engine_exit"] = end
        if end and end.get("oom_kill"):
            self.sampler.abort_with("oom_kill", "the engine ended (%s) and the kernel's OOM killer killed %s process(es) of its "
                                    "scope (the launcher's exit record)" % (end.get("signal") or "code %s" % end.get("code"),
                                                                            end["oom_kill"]))
        elif suspect and (not end or end.get("signal") == "SIGKILL"):
            self.sampler.abort_with("oom_kill", suspect + ("; the engine was killed by SIGKILL" if end else
                                                           "; the launcher keeps no exit record"))

    def _start_image(self, clip: int, spec: dict) -> str:
        match = FIRST_FRAME_OF.fullmatch(spec["image"])
        if not match:
            return image_data_url(spec["image_path"])
        source = int(match.group(1))
        source = clip + source if source < 0 else source
        if not 1 <= source < clip:
            raise ValueError("%s names clip %d, which is not an earlier clip of this run" % (spec["image"], source))
        if source not in self.files:
            raise ValueError("clip %d has no file" % source)
        data = last_frame_jpeg(self.files[source])
        return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")

    def _submit(self, params: dict, record: dict):
        """POST /api/media/jobs (the launcher queues it); the job, or None with the reason in `record`."""
        code, reply = self.call("POST", "/api/media/jobs", {"model_id": self.args.model, "params": params}, timeout=60)
        job = reply.get("job") if isinstance(reply, dict) else None
        if code in (200, 202) and isinstance(job, dict) and job.get("id"):
            return job
        record.update(state="refused", error="HTTP %d %s" % (code, error_text(reply)))
        return None

    def _follow(self, clip: int, job: dict) -> dict:
        """Follow the job until it ends; on a signal, a safety limit, the time limit, a hang or a card that does not answer,
        cancel it."""
        mark, last_progress, missing_since, running = None, time.monotonic(), None, None
        while True:
            if progress_mark(job) != mark:
                if job.get("step") is not None and (mark is None or (job.get("stage"), job.get("step")) != mark[1:3]):
                    self.sampler.step_at = self.sampler.now()
                mark, last_progress = progress_mark(job), time.monotonic()
                self.sampler.set_clip(clip, job_line(job))
                node = running_node(job)
                if node != running:
                    running = node
                    self.sampler.meter.mark("node", clip, node)
            if job.get("state") in TERMINAL:
                return job
            pending = self._pending_end(last_progress) or self._card_stuck(job)
            if pending:
                self.end = pending
                self._provisional_end(*pending)
                self.events.write({"event": "abort", "clip": clip, "reason": pending[0], "message": pending[1],
                                   "job_state": job_line(job)}, sync=True)
                job = self.cancel(job["id"], job)
                if job.get("state") not in TERMINAL:
                    job = {**job, "error": "%s; the job was still %s after the cancel" % (pending[1], job.get("state"))}
                return job
            self._sleep(self.args.poll)
            seen = self.get_job(job["id"])
            if seen is None:
                missing_since = missing_since or time.monotonic()
                if time.monotonic() - missing_since > LOST_JOB_S:
                    return {**job, "state": "lost", "error": "the launcher no longer shows the job"}
            else:
                missing_since, job = None, seen

    def _record_job(self, record: dict, job: dict) -> None:
        item = job.get("item") or {}
        timings = dict(job.get("timings") or {})
        timings.update(item.get("timings") or {})
        if not timings.get("nodes") and isinstance(job.get("nodes"), list) and job["nodes"]:
            timings["nodes"] = job["nodes"]  # a job that did not finish has its node times in the job itself
        running = [node for node in timings.get("nodes") or [] if isinstance(node, dict) and node.get("s") is None]
        if running:
            record["running_node"] = {"node": running[-1].get("node"), "class": running[-1].get("class")}
        record.update(state=job.get("state"), message=job.get("message"),
                      error=job.get("error") if job.get("state") != "done" else None,
                      timeline=job.get("timeline"), timings=timings, job_elapsed_s=job.get("elapsed_s"),
                      engine_loaded=item.get("engine_loaded"), peak_vram_mib=item.get("peak_vram_mib"),
                      idle_vram_mib=item.get("idle_vram_mib"))
        if record["state"] not in TERMINAL + ("lost",):
            record["state"] = "unfinished"
        record["phases"], record["phase_source"] = clip_phases(job, timings)

    def _download(self, record: dict, job: dict, clip: int, width: int) -> None:
        name = (job.get("item") or {}).get("file")
        if not name:
            record.update(state="failed", error="the job is done but names no file")
            return
        code, body = self.call("GET", "/api/media/files/" + urllib.parse.quote(name), timeout=300, raw=True)
        if code != 200 or not body:
            record.update(state="failed", error="download of %s: HTTP %d" % (name, code))
            return
        path = os.path.join(self.dir, "clips", "clip-%0*d%s" % (width, clip, os.path.splitext(name)[1]))
        with open(path, "wb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        self.files[clip] = path
        record.update(file=os.path.relpath(path, self.dir), launcher_file=name, bytes=len(body),
                      sha256=hashlib.sha256(body).hexdigest())
        if self.args.frame_md5:
            try:
                record["frame_md5"] = frame_md5(path)
                record["audio_md5"] = audio_md5(path)
            except Exception as error:  # the clip is kept; compare computes the checksums again
                record["frame_md5_error"] = str(error)


# ---------------------------------------------------------------- summary.md and ram.svg

def gib(kib, digits: int = 2) -> str:
    return "–" if kib is None else "%.*f" % (digits, kib / KIB_PER_GIB)


def secs(value) -> str:
    return "–" if not isinstance(value, (int, float)) else "%.1f" % value


SERIES = (("anon", "engine anon", "#d62728", ""), ("file", "engine file-backed", "#1f77b4", ""),
          ("locked", "engine locked", "#9467bd", ""), ("cg_current", "cgroup memory.current", "#2ca02c", "6 3"),
          ("gtt_used", "GTT used", "#8c564b", "2 2"), ("swap_used", "system swap used", "#ff7f0e", ""),
          ("avail", "MemAvailable", "#7f7f7f", "1 3"))


def nice_step(span: float, ticks: int = 8) -> float:
    if span <= 0:
        return 1.0
    raw = span / ticks
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= raw)


def ram_svg(samples: list, clips: list, title: str = "") -> str:
    """An SVG plot (GiB over time) of SERIES from the samples, with a vertical line where each clip starts."""
    width, height, left, right, top, bottom = 1100, 480, 60, 20, 60, 45
    points = {key: [] for key, *_ in SERIES}
    step = max(1, len(samples) // 2000)
    for sample in samples[::step]:
        view = mem_view(sample)
        for key in points:
            if key in view and isinstance(sample.get("t"), (int, float)):
                points[key].append((sample["t"], view[key] / KIB_PER_GIB))
    values = [value for series in points.values() for _, value in series]
    times = [t for series in points.values() for t, _ in series]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" '
           'font-family="sans-serif" font-size="12">' % (width, height, width, height),
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="%d" y="18" font-size="14">%s</text>' % (left, _xml(title or "RAM over time (GiB)"))]
    if not values:
        out.append('<text x="%d" y="%d">no samples</text></svg>' % (left, height // 2))
        return "\n".join(out)
    tmax = max(max(times), 1.0)
    ystep = nice_step(max(values))
    ymax = ystep * math.ceil(max(values) / ystep) or ystep
    minutes = tmax > 300
    xstep = nice_step(tmax / 60 if minutes else tmax) * (60 if minutes else 1)
    plot_w, plot_h = width - left - right, height - top - bottom

    def x(t):
        return left + plot_w * t / tmax

    def y(v):
        return top + plot_h * (1 - v / ymax)

    for index in range(int(round(ymax / ystep)) + 1):
        value = index * ystep
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e5e5e5"/>' % (left, y(value), width - right, y(value)))
        out.append('<text x="%d" y="%.1f" text-anchor="end">%g</text>' % (left - 6, y(value) + 4, round(value, 3)))
    tick = 0.0
    while tick <= tmax + 1e-9:
        out.append('<text x="%.1f" y="%d" text-anchor="middle">%g</text>'
                   % (x(tick), height - bottom + 16, round(tick / 60 if minutes else tick, 2)))
        tick += xstep
    out.append('<text x="%d" y="%d" text-anchor="middle">%s</text>'
               % (left + plot_w // 2, height - 8, "minutes from the start" if minutes else "seconds from the start"))
    out.append('<text x="14" y="%d" transform="rotate(-90 14 %d)" text-anchor="middle">GiB</text>'
               % (top + plot_h // 2, top + plot_h // 2))
    for clip in clips:
        if isinstance(clip.get("started_t"), (int, float)):
            cx = x(clip["started_t"])
            out.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#bbbbbb" stroke-dasharray="3 3"/>'
                       % (cx, top, cx, top + plot_h))
            out.append('<text x="%.1f" y="%d" fill="#666666">%d</text>' % (cx + 2, top + 12, clip.get("clip", 0)))
    out.append('<rect x="%d" y="%d" width="%d" height="%d" fill="none" stroke="#999999"/>' % (left, top, plot_w, plot_h))
    legend_x = left
    for key, label, color, dash in SERIES:
        series = points[key]
        if not series:
            continue
        coordinates = " ".join("%.1f,%.1f" % (x(t), y(v)) for t, v in series)
        out.append('<polyline fill="none" stroke="%s" stroke-width="1.6"%s points="%s"/>'
                   % (color, ' stroke-dasharray="%s"' % dash if dash else "", coordinates))
        out.append('<line x1="%d" y1="38" x2="%d" y2="38" stroke="%s" stroke-width="3"%s/>'
                   % (legend_x, legend_x + 22, color, ' stroke-dasharray="%s"' % dash if dash else ""))
        out.append('<text x="%d" y="42">%s</text>' % (legend_x + 26, _xml(label)))
        legend_x += 34 + 7 * len(label)
    out.append("</svg>")
    return "\n".join(out)


def _xml(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


GROWTH_ROWS = (("rss", "engine Rss"), ("anon", "engine anon"), ("file", "engine file-backed"),
               ("shmem", "engine shmem"), ("locked", "engine locked"), ("cg_current", "cgroup memory.current"),
               ("cg_anon", "cgroup anon"), ("cg_file", "cgroup file"), ("cg_kernel", "cgroup kernel"),
               ("gtt_used", "GTT used"), ("gpu_active", "GPUActive (TTM)"), ("gpu_reclaim", "GPUReclaim (TTM pool)"),
               ("vram_used", "VRAM used"), ("swap_used", "system swap used"),
               ("avail", "MemAvailable"))
FLAT_LIMIT_KIB = 2 * KIB_PER_GIB  # the squad's goal: at most 2 GiB more from clip 3 to clip 20


def _md_cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_summary(run_dir: str) -> str:
    """summary.md and ram.svg of a run directory, from its files; returns the summary's path."""
    meta = load_json(os.path.join(run_dir, "meta.json"), {}) or {}
    clips = sorted(load_jsonl(os.path.join(run_dir, "clips.jsonl")), key=lambda c: c.get("clip", 0))
    samples = load_jsonl(os.path.join(run_dir, "samples.jsonl"))
    events = load_jsonl(os.path.join(run_dir, "events.jsonl"))
    label = meta.get("label") or os.path.basename(os.path.abspath(run_dir))
    write_text(os.path.join(run_dir, "ram.svg"), ram_svg(samples, clips, "%s: RAM over time (GiB)" % label))
    swap_start = next((mem_view(s)["swap_used"] for s in samples if "swap_used" in mem_view(s)), None)
    lines = ["# media-soak: %s" % label, ""]
    engine = meta.get("engine_running") or meta.get("engine_at_start") or {}
    end = meta.get("end") or {}
    sampler = meta.get("sampler") or {}
    lines += ["- Modello: `%s` (%s), launcher %s, inizio %s" % (meta.get("model_id"), (meta.get("model") or {}).get("name") or "?",
                                                                meta.get("launcher"), meta.get("started")),
              "- Motore: %s" % ("`%s`" % " ".join(engine["argv"]) if engine.get("argv") else
                                           "%s (nessun motore acceso)" % engine.get("state")),
              "- Ambiente del motore: %s" % (", ".join("`%s=%s`" % kv for kv in sorted((engine.get("env") or {}).items()))
                                             or "–"),
              "- Fine: **%s** (codice %s): %s" % (end.get("reason", "in corso"), end.get("code", "–"), end.get("message", "–")),
              "- Nota: %s" % (meta.get("note") or "–"),
              "- Clip: %d fatte su %d registrate, %s chieste" % (sum(1 for c in clips if c.get("state") == "done"),
                                                                 len(clips), meta.get("clips")),
              "- Campionatore: %s campioni, %s smaps_rollup, %s smaps, CPU %s %% di un core (ultimo rollup %s ms, "
              "ultimo smaps %s ms)" % (sampler.get("samples", len(samples)), sampler.get("rollups", "–"),
                                       sampler.get("smaps", "–"), sampler.get("cpu_percent", "–"),
                                       sampler.get("last_rollup_ms", "–"), sampler.get("last_smaps_ms", "–")),
              ""]
    lines += ["## Clip", "",
              "Tempi in secondi; memoria in GiB alla fine della clip (motore: anon, file, locked; cgroup: "
              "memory.current); max: il picco durante la clip, letto 10 volte al secondo (status.jsonl); swap: "
              "crescita dello swap di sistema dall'inizio; picchi durante la clip.", "",
              "| clip | prompt | img | stato | wall | " + " | ".join(PHASES) +
              " | fonte | anon | file | locked | cgroup | anon max | cgroup max | swap Δ | VRAM max | GTT max | MemAvail min"
              " | riavvio | errore |",
              "|" + "---|" * (5 + len(PHASES) + 13)]
    for clip in clips:
        mem, peak, phases = clip.get("mem_end") or {}, clip.get("peak") or {}, clip.get("phases") or {}
        swap = mem.get("swap_used")
        lines.append("| %s |" % " | ".join(_md_cell(cell) for cell in [
            clip.get("clip"), clip.get("prompt"),
            "sì" if clip.get("image") else "%d sogg." % len(clip["subjects"]) if clip.get("subjects") else "", clip.get("state"),
            secs(clip.get("wall_s")), *[secs(phases.get(phase)) for phase in PHASES], clip.get("phase_source") or "–",
            gib(mem.get("anon")), gib(mem.get("file")), gib(mem.get("locked")), gib(mem.get("cg_current")),
            gib(peak.get("anon_fast", peak.get("anon"))), gib(peak.get("cg_current_fast", peak.get("cg_current"))),
            gib(swap - swap_start if swap is not None and swap_start is not None else None),
            gib(peak.get("vram_used")), gib(peak.get("gtt_used")), gib(peak.get("avail")),
            "sì" if clip.get("engine_restarted") else "",
            ((clip.get("error") or "")[:160] + (" (nodo %s %s)" % (clip["running_node"].get("node"), clip["running_node"].get("class"))
                                               if clip.get("running_node") else ""))]))
    lines += ["", "## Crescita dalla clip 3 all'ultima", ""]
    with_engine = [clip for clip in clips if "anon" in (clip.get("mem_end") or {})]  # the engine's own readings
    third = next((clip for clip in with_engine if clip.get("clip") == 3), None)
    last = with_engine[-1] if with_engine else None
    if third is None or last is None or last.get("clip", 0) <= 3:
        lines.append("Servono almeno 4 clip con la memoria del motore registrata (la crescita si misura dalla fine della "
                     "clip 3).")
    else:
        if last is not clips[-1]:
            lines += ["L'ultima clip con la memoria del motore è la %d (dopo, il motore non c'era più)." % last["clip"], ""]
        lines += ["| lettura | fine clip 3 | fine clip %d | Δ GiB |" % last["clip"], "|---|---|---|---|"]
        for key, name in GROWTH_ROWS:
            a, b = third["mem_end"].get(key), last["mem_end"].get(key)
            lines.append("| %s | %s | %s | %s |" % (name, gib(a), gib(b),
                                                     "%+.2f" % ((b - a) / KIB_PER_GIB) if a is not None and b is not None else "–"))
        a, b = third["mem_end"].get("anon"), last["mem_end"].get("anon")
        if a is not None and b is not None:
            lines += ["", "Memoria anonima del motore: %+.2f GiB dalla clip 3 alla %d: %s (obiettivo: al massimo +2 GiB)."
                      % ((b - a) / KIB_PER_GIB, last["clip"], "**piatta**" if b - a <= FLAT_LIMIT_KIB else "**cresce**")]
        a, b = third["mem_end"].get("file"), last["mem_end"].get("file")
        if a is not None and b is not None:
            lines += ["", "Pagine di file mappate dal motore (Rss da smaps, non dipende da chi le ha lette): %+.2f GiB."
                      % ((b - a) / KIB_PER_GIB)]
        lines += ["", "memory.current e file del cgroup contano la cache di pagina addebitata al gruppo che l'ha letta per "
                  "primo (non quella già in cache da un turno prima, sì quella riletta dopo uno sfratto): non decidono "
                  "se la RAM è piatta."]
    first_top = next((clip for clip in clips if clip.get("clip") == 3 and clip.get("top_end")), None) or \
        next((clip for clip in clips if clip.get("top_end")), None)
    last_top = next((clip for clip in reversed(clips) if clip.get("top_end")), None)
    if last_top is not None:
        lines += ["", "## Chi tiene le pagine (smaps, fine clip %s contro fine clip %s)" % (first_top["clip"], last_top["clip"]), "",
                  "| mappatura | Rss clip %s | Rss clip %s | Δ GiB | anon | locked | size | mappe |" % (first_top["clip"], last_top["clip"]),
                  "|---|---|---|---|---|---|---|---|"]
        before = {entry["name"]: entry for entry in first_top["top_end"]}
        for entry in last_top["top_end"]:
            old = before.get(entry["name"], {}).get("rss")
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                _md_cell(entry["name"]), gib(old), gib(entry["rss"]),
                "%+.2f" % ((entry["rss"] - old) / KIB_PER_GIB) if old is not None else "nuova",
                gib(entry.get("anon")), gib(entry.get("locked")), gib(entry.get("size")), entry.get("maps")))
    peaks = load_jsonl(os.path.join(run_dir, "peaks.jsonl"))
    if any(record.get("peak_kib") is not None or record.get("rss_max_kib") is not None for record in peaks):
        lines += ["", "## Picchi per nodo (peaks.jsonl)", "",
                  "Per ogni clip l'intervallo con il picco più alto: memory.peak del cgroup (azzerato a ogni cambio di "
                  "nodo, a ogni riga di modello del log e all'inizio e alla fine della clip) e la Rss più alta del "
                  "motore letta 10 volte al secondo (VmHWM azzerato con --reset-hwm).", "",
                  "| clip | picco cgroup GiB | durante | picco Rss GiB | durante |", "|---|---|---|---|---|"]
        rss_key = "hwm_kib" if ((meta.get("args") or {}).get("reset_hwm")) else "rss_max_kib"

        def during(record):
            text = " ".join(str(part) for part in (record.get("node"), record.get("class")) if part) or record["reason"]
            return _md_cell(text + (" (dall'avvio del motore)" if record.get("first") else ""))
        for clip in sorted({record.get("clip") for record in peaks if record.get("clip") is not None}):
            mine = [record for record in peaks if record.get("clip") == clip]
            top = max(mine, key=lambda record: record.get("peak_kib") or -1)
            high = max(mine, key=lambda record: record.get(rss_key) or -1)
            lines.append("| %s | %s | %s | %s | %s |" % (clip, gib(top.get("peak_kib")), during(top), gib(high.get(rss_key)),
                                                         during(high)))
    notable = [event for event in events if event.get("event") in (
        "safety", "abort", "engine_gone", "engine_seen", "kernel_oom_kill", "cancel", "cancel_timeout", "engine_stop",
        "engine_stop_timeout", "engine_stop_skipped", "engine_stuck", "time_limit", "internal_error", "sampler_error",
        "peak_meter_problem", "status_sampler_error", "slow_load",
        "end")]
    if notable:
        lines += ["", "## Eventi", ""]
        t0 = meta.get("started_at")
        for event in notable:
            when = "%7.1f s" % (event["time"] - t0) if t0 and isinstance(event.get("time"), (int, float)) else ""
            details = ", ".join("%s=%s" % (key, value) for key, value in event.items()
                                if key not in ("time", "event", "traceback"))
            lines.append("- %s **%s** %s" % (when, event["event"], _md_cell(details)[:300]))
    lines += ["", "![RAM nel tempo](ram.svg)", ""]
    path = os.path.join(run_dir, "summary.md")
    write_text(path, "\n".join(lines))
    return path


# ---------------------------------------------------------------- compare

PSNR_ROUNDING_DB = 50.0  # a change that rounds differently passes with a mean PSNR above this against the reference


def load_run(run_dir: str) -> dict:
    meta = load_json(os.path.join(run_dir, "meta.json"))
    if not isinstance(meta, dict):
        raise SetupError("%s has no meta.json: not a media-soak run" % run_dir)
    clips = {clip["clip"]: clip for clip in load_jsonl(os.path.join(run_dir, "clips.jsonl"))
             if isinstance(clip.get("clip"), int)}
    return {"dir": os.path.abspath(run_dir), "name": os.path.basename(os.path.abspath(run_dir.rstrip("/"))),
            "label": meta.get("label") or os.path.basename(run_dir), "meta": meta, "clips": clips}


def run_engine(meta: dict) -> dict:
    """The engine a run's clips ran on: as seen at a clip's end, else at the run's end or start."""
    for key in ("engine_running", "engine_at_end", "engine_at_start"):
        if (meta.get(key) or {}).get("argv"):
            return meta[key]
    return {}


def run_names(directories: list) -> list:
    """Short names that tell the runs apart: the directories' names, with their parents' when those repeat (the bench
    keeps every run in prove/<date>-<arm>/soak)."""
    names = [os.path.basename(directory) for directory in directories]
    if len(set(names)) < len(names):
        names = [os.path.join(os.path.basename(os.path.dirname(directory)), os.path.basename(directory))
                 for directory in directories]
    if len(set(names)) < len(names):
        names = ["%d:%s" % (index + 1, name) for index, name in enumerate(names)]
    return names


def argv_settings(argv: list) -> set:
    """An engine's argv as settings: "--flag value" pairs as one entry each (so that swapped values show), other words
    alone."""
    out, index = set(), 0
    while index < len(argv):
        word = argv[index]
        if word.startswith("--") and "=" not in word and index + 1 < len(argv) and not argv[index + 1].startswith("--"):
            out.add("%s %s" % (word, argv[index + 1]))
            index += 2
        else:
            out.add(word)
            index += 1
    return out


def _differences(runs: list) -> dict:
    """Run name -> the engine's settings (argv pairs, environment entries) that not every run has."""
    argvs = {run["name"]: argv_settings(run_engine(run["meta"]).get("argv") or []) for run in runs}
    envs = {run["name"]: {"%s=%s" % kv for kv in (run_engine(run["meta"]).get("env") or {}).items()} for run in runs}
    common_argv = set.intersection(*argvs.values()) if argvs else set()
    common_env = set.intersection(*envs.values()) if envs else set()
    return {name: sorted(argvs[name] - common_argv) + sorted(envs[name] - common_env) for name in argvs}


def _stats(values: list) -> tuple:
    return statistics.median(values), min(values), max(values)


def _clip_file(run: dict, clip: dict):
    path = os.path.join(run["dir"], clip["file"]) if clip.get("file") else None
    return path if path and os.path.isfile(path) else None


def compare(run_dirs: list, out=None, pictures: bool = True) -> str:
    """compare.md of runs (grouped into arms by label), with its sheets and numbers beside it; returns its path. Without
    `pictures` only the checksums: no PSNR, SSIM, sheet or audio difference."""
    runs = [load_run(directory) for directory in run_dirs]
    for run, name in zip(runs, run_names([run["dir"] for run in runs])):
        run["name"] = name
    arms = {}
    for run in runs:
        arms.setdefault(run["label"], []).append(run)
    out = out or os.path.join(os.path.commonpath([run["dir"] for run in runs]), "compare.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    lines = ["# media-soak: confronto", "", "Bracci (per etichetta): %s" % ", ".join(
        "**%s** (%s)" % (label, ", ".join(run["name"] for run in members)) for label, members in arms.items()), ""]
    differences = _differences(runs)
    lines += ["## Prove", "", "| prova | braccio | clip fatte | fine | differenze del motore |", "|---|---|---|---|---|"]
    for run in runs:
        end = run["meta"].get("end") or {}
        done = sum(1 for clip in run["clips"].values() if clip.get("state") == "done")
        lines.append("| %s | %s | %d/%d | %s | %s |" % (run["name"], run["label"], done, len(run["clips"]),
                                                       end.get("reason", "–"),
                                                       _md_cell(" ".join("`%s`" % word for word in differences[run["name"]]) or "–")))
    # times per arm, warm clips only (a clip that started the engine is a cold start)
    lines += ["", "## Tempi a caldo per braccio (s)", "",
              "Clip fatte che non hanno avviato il motore. Peggiore: la prova del braccio con la mediana più alta.", "",
              "| misura | braccio | clip | mediana | min | max | prova peggiore (mediana) |", "|---|---|---|---|---|---|---|"]
    medians = {}
    for metric in ("wall",) + PHASES:
        for label, members in arms.items():
            per_run = {}
            for run in members:
                values = [(clip.get("wall_s") if metric == "wall" else (clip.get("phases") or {}).get(metric))
                          for clip in run["clips"].values() if clip.get("state") == "done" and not clip.get("engine_loaded")]
                values = [value for value in values if isinstance(value, (int, float))]
                if values:
                    per_run[run["name"]] = values
            every = [value for values in per_run.values() for value in values]
            if not every:
                continue
            median, low, high = _stats(every)
            medians[(metric, label)] = median
            worst = max(per_run.items(), key=lambda item: statistics.median(item[1]))
            lines.append("| %s | %s | %d | %.1f | %.1f | %.1f | %s (%.1f) |" % (
                metric, label, len(every), median, low, high, worst[0], statistics.median(worst[1])))
    labels = list(arms)
    if len(labels) > 1:
        lines += ["", "Rispetto a **%s** (mediana del wall a caldo):" % labels[0]]
        for label in labels[1:]:
            a, b = medians.get(("wall", labels[0])), medians.get(("wall", label))
            if a and b:
                lines.append("- %s: %.1f s contro %.1f s, %+.1f %%" % (label, b, a, 100 * (b - a) / a))
    cold = [(run, clip) for run in runs for clip in run["clips"].values() if clip.get("engine_loaded")]
    if cold:
        lines += ["", "## Avvii a freddo", "", "| prova | clip | wall s | engine s |", "|---|---|---|---|"]
        for run, clip in cold:
            lines.append("| %s | %s | %s | %s |" % (run["name"], clip["clip"], secs(clip.get("wall_s")),
                                                   secs((clip.get("phases") or {}).get("engine"))))
    numbers = sorted({number for run in runs for number in run["clips"]})
    lines += ["", "## Wall per clip (s)", "", "| clip | " + " | ".join(run["name"] for run in runs) + " |",
              "|---|" + "---|" * len(runs)]
    for number in numbers:
        lines.append("| %d | %s |" % (number, " | ".join(
            secs(run["clips"][number].get("wall_s")) + ("" if run["clips"][number].get("state") == "done" else " (%s)" % run["clips"][number].get("state"))
            if number in run["clips"] else "–" for run in runs)))
    lines += ["", "## Memoria per prova (GiB)", "",
              "| prova | Rss fine clip 3 | Rss ultima | Δ Rss | cgroup Δ | swap max Δ | MemAvailable min |",
              "|---|---|---|---|---|---|---|"]
    for run in runs:
        clips = [run["clips"][n] for n in sorted(run["clips"]) if run["clips"][n].get("mem_end")]
        third = next((clip for clip in clips if clip["clip"] == 3), None)
        last = clips[-1] if clips else None
        swaps = [clip["peak"].get("swap_used") for clip in clips if (clip.get("peak") or {}).get("swap_used") is not None]
        avails = [clip["peak"].get("avail") for clip in clips if (clip.get("peak") or {}).get("avail") is not None]
        first_swap = (run["meta"].get("sampler") or {}).get("swap_start_kib")  # the run's first sample, as the guard
        if first_swap is None:  # a run that ended before its meta.json got the sampler's summary
            first_swap = next((clip["mem_end"].get("swap_used") for clip in clips
                               if clip["mem_end"].get("swap_used") is not None), None)

        def delta(key):
            if third is None or last is None or last is third:
                return "–"
            a, b = third["mem_end"].get(key), last["mem_end"].get(key)
            return "%+.2f" % ((b - a) / KIB_PER_GIB) if a is not None and b is not None else "–"
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            run["name"], gib((third or {}).get("mem_end", {}).get("rss")), gib((last or {}).get("mem_end", {}).get("rss")),
            delta("rss"), delta("cg_current"),
            gib(max(swaps) - first_swap if swaps and first_swap is not None else None), gib(min(avails) if avails else None)))
    lines += _quality(runs, numbers, pictures, out)
    write_text(out, "\n".join(lines) + "\n")
    return out


def _quality(runs: list, numbers: list, pictures: bool, out: str) -> list:
    """Every pair of runs, clip by clip on the same prompt and seed: identical frames, PSNR and SSIM per frame (mean and
    worst), identical audio or how far apart, a sheet of the worst frame next to `out` and every number in <out>.json;
    then a verdict for each arm against the first."""
    checksums = {}

    def sums(run, clip):
        path = _clip_file(run, clip)
        if path is None:
            return None
        if path not in checksums:
            try:
                frames = clip.get("frame_md5") or frame_md5(path)
                audio = clip.get("audio_md5") if "audio_md5" in clip else audio_md5(path)
                checksums[path] = (frames, audio)
            except Exception as error:
                checksums[path] = error
        return checksums[path]

    stem, directory = os.path.splitext(os.path.basename(out))[0], os.path.dirname(os.path.abspath(out))
    pairs = []
    for i, first in enumerate(runs):
        for second in runs[i + 1:]:
            results = []
            for number in numbers:
                a, b = first["clips"].get(number), second["clips"].get(number)
                if not a or not b or a.get("state") != "done" or b.get("state") != "done":
                    continue
                result = {"clip": number, "prompt": a.get("prompt"), "seed": a.get("seed")}
                if (a.get("prompt"), a.get("seed")) != (b.get("prompt"), b.get("seed")):
                    result["error"] = "prompt %s seme %s contro prompt %s seme %s" % (
                        a.get("prompt"), a.get("seed"), b.get("prompt"), b.get("seed"))
                    results.append(result)
                    continue
                sa, sb = sums(first, a), sums(second, b)
                if sa is None or sb is None:
                    continue
                if isinstance(sa, Exception) or isinstance(sb, Exception):
                    result["error"] = str(sa if isinstance(sa, Exception) else sb)
                    results.append(result)
                    continue
                path_a, path_b = _clip_file(first, a), _clip_file(second, b)
                result.update(frames=max(len(sa[0]), len(sb[0])), equal=sum(1 for x, y in zip(sa[0], sb[0]) if x == y),
                              identical=sa[0] == sb[0] and bool(sa[0]),
                              audio=_audio(path_a, path_b, sa[1], sb[1], pictures))
                if result["identical"]:
                    result["picture"] = {"psnr_average": math.inf, "psnr_min": math.inf, "ssim_mean": 1.0,
                                         "ssim_min": 1.0}
                elif pictures:
                    try:
                        result["picture"] = picture_difference(path_a, path_b)
                    except Exception as error:
                        result["picture"] = {"error": str(error)}
                    else:
                        sheet = "%s-%s-%s-clip%02d.png" % (stem, _file_word(first["name"]), _file_word(second["name"]),
                                                           number)
                        try:
                            frame_sheet(path_a, path_b, result["picture"]["psnr_worst"], os.path.join(directory, sheet))
                            result["picture"]["sheet"] = sheet
                        except Exception as error:
                            result["picture"]["sheet_error"] = str(error)
                results.append(result)
            pairs.append({"first": first, "second": second, "results": results})
    write_json(os.path.join(directory, stem + ".json"), [
        {"first": pair["first"]["name"], "first_label": pair["first"]["label"], "second": pair["second"]["name"],
         "second_label": pair["second"]["label"], "clips": pair["results"]} for pair in pairs])
    return _quality_tables(pairs) + _verdicts(runs, pairs) + _sheets(pairs)


def _audio(first, second, md5_first, md5_second, measure: bool):
    """A clip pair's audio: "none" (neither has any), "same" (identical PCM), "one" (only one has audio), "differs"
    (not measured), or audio_difference's numbers (or {"error"})."""
    if md5_first is None and md5_second is None:
        return "none"
    if md5_first == md5_second:
        return "same"
    if md5_first is None or md5_second is None:
        return "one"
    if not measure:
        return "differs"
    try:
        return audio_difference(first, second)
    except Exception as error:
        return {"error": str(error)}


def _file_word(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _pair_name(pair: dict) -> str:
    return "%s / %s" % (pair["first"]["name"], pair["second"]["name"])


def _measured(result: dict) -> bool:
    return "psnr_average" in (result.get("picture") or {})


def _quality_tables(pairs: list) -> list:
    lines = ["", "## Qualità per coppia di prove", "",
             "Clip con lo stesso numero, prompt e seme. Fotogrammi identici: framemd5 dei fotogrammi decodificati. "
             "PSNR (dB) e SSIM del secondo contro il primo, fotogramma per fotogramma (filtri psnr e ssim di ffmpeg): "
             "il medio (PSNR dell'errore quadratico medio di tutti i fotogrammi, media degli SSIM) e il fotogramma "
             "peggiore, con il suo indice da 0. Audio: md5 del PCM decodificato; se diverso, la differenza più grande "
             "tra due campioni (fondo scala 1), il rapporto tra il segnale e la differenza (SNR) e i campioni diversi. "
             "Foglio: il fotogramma col PSNR peggiore delle due clip, affiancati, e la loro differenza assoluta "
             "x%d." % SHEET_GAIN, "",
             "| coppia | clip confrontate | fotogrammi identici | audio identico | PSNR medio min | PSNR peggiore min "
             "| SSIM medio min |", "|---|---|---|---|---|---|---|"]
    detail = ["", "### Clip per clip", "",
              "| coppia | clip | seme | fotogrammi uguali | identici | PSNR medio | PSNR peggiore (fotogramma) | "
              "SSIM medio | SSIM peggiore (fotogramma) | audio | foglio |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for pair in pairs:
        name = _pair_name(pair)
        compared = [r for r in pair["results"] if "identical" in r]
        measured = [r["picture"] for r in compared if _measured(r)]
        lines.append("| %s | %d | %d | %d | %s | %s | %s |" % (
            name, len(compared), sum(r["identical"] for r in compared),
            sum(r["audio"] in ("same", "none") for r in compared),
            _db(min((p["psnr_average"] for p in measured), default=None)),
            _db(min((p["psnr_min"] for p in measured), default=None)),
            _ssim(min((p["ssim_mean"] for p in measured), default=None))))
        for r in pair["results"]:
            if "error" in r:
                detail.append("| %s | %d | %s | errore: %s |  |  |  |  |  |  |  |" % (
                    name, r["clip"], r.get("seed", "–"), _md_cell(r["error"])[:200]))
                continue
            p = r.get("picture") or {}
            if "error" in p:
                picture = ["errore: %s" % _md_cell(p["error"])[:200], "", "", ""]
            else:
                picture = [_db(p.get("psnr_average")), _worst(p, "psnr", _db), _ssim(p.get("ssim_mean")),
                           _worst(p, "ssim", _ssim)]
            sheet = ("[png](%s)" % p["sheet"]) if p.get("sheet") else ("errore" if p.get("sheet_error") else "–")
            detail.append("| %s | %d | %s | %d/%d | %s | %s | %s | %s |" % (
                name, r["clip"], r.get("seed", "–"), r["equal"], r["frames"], "sì" if r["identical"] else "no",
                " | ".join(picture), _audio_cell(r["audio"]), sheet))
    return lines + detail


def _worst(picture: dict, metric: str, show) -> str:
    value = show(picture.get(metric + "_min"))
    return "%s (%d)" % (value, picture[metric + "_worst"]) if metric + "_worst" in picture else value


def _audio_numbers(audio: dict) -> str:
    return "max \\|Δ\\| %.2g, SNR %s dB, %d/%d campioni%s" % (
        audio["max_abs"], _db(audio["snr_db"]), audio["differing"], audio["samples"],
        ", lunghezze %d/%d" % tuple(audio["lengths"]) if "lengths" in audio else "")


def _audio_cell(audio) -> str:
    if isinstance(audio, dict):
        if "error" in audio:
            return "errore: %s" % _md_cell(audio["error"])[:200]
        return "diverso: " + _audio_numbers(audio)
    return {"none": "–", "same": "identico", "one": "solo in una", "differs": "diverso"}[audio]


def _passes(value: float, baseline) -> bool:
    """The rule for a change that rounds differently: a mean PSNR above PSNR_ROUNDING_DB against the reference arm, or
    not below the reference arm's own runs against each other on the same seed (when they differ)."""
    return value > PSNR_ROUNDING_DB or (baseline is not None and value >= baseline)


def _verdicts(runs: list, pairs: list) -> list:
    """Each arm against the first one (A of A-B-B-A), over every pair of their runs on the same seed: bitwise or not,
    the reference arm's own reproducibility, the rounding rule, the worst mean, frame, SSIM and audio."""
    labels = list(dict.fromkeys(run["label"] for run in runs))
    if len(labels) < 2:
        return []
    reference = labels[0]
    within = [r for pair in pairs if pair["first"]["label"] == pair["second"]["label"] == reference
              for r in pair["results"] if "identical" in r]
    baseline = {}  # clip -> the lowest mean PSNR between the reference arm's runs (inf: identical frames)
    for r in within:
        if _measured(r):
            baseline[r["clip"]] = min(r["picture"]["psnr_average"], baseline.get(r["clip"], math.inf))
    reference_exact = bool(within) and all(r["identical"] and r["audio"] in ("same", "none") for r in within)
    lines = ["", "## Verdetto contro %s" % reference, "",
             "Ogni braccio contro il primo, su tutte le coppie delle loro prove con lo stesso seme. Cambio esatto: "
             "deve essere bit a bit (se %s è riproducibile). Cambio che arrotonda diverso: PSNR medio sopra %g dB, o "
             "non sotto quello di %s contro sé stesso sullo stesso seme; poi l'occhio sul fotogramma peggiore." % (
                 reference, PSNR_ROUNDING_DB, reference)]
    for label in labels[1:]:
        cross = [(pair, r) for pair in pairs if {pair["first"]["label"], pair["second"]["label"]} == {reference, label}
                 for r in pair["results"]]
        compared = [(pair, r) for pair, r in cross if "identical" in r]
        lines += ["", "### %s" % label, ""]
        if not compared:
            lines.append("- Nessuna coppia di clip confrontabile.")
            continue
        same_frames = sum(r["identical"] for _, r in compared)
        same_audio = sum(r["audio"] in ("same", "none") for _, r in compared)
        exact = same_frames == same_audio == len(compared)
        lines.append("- Coppie di clip con lo stesso seme: %d%s." % (
            len(compared), ", più %d non confrontabili (tabella sopra)" % (len(cross) - len(compared))
            if len(cross) > len(compared) else ""))
        lines.append("- Bit a bit: **sì**, fotogrammi e audio identici in tutte." if exact else
                     "- Bit a bit: **no**: fotogrammi identici in %d/%d, audio identico in %d/%d." % (
                         same_frames, len(compared), same_audio, len(compared)))
        if not within:
            reproducible = "non misurata (una sola prova)"
        elif reference_exact:
            reproducible = "bit a bit (coppie di clip: %d)" % len(within)
        else:
            reproducible = "**non** bit a bit: fotogrammi identici in %d/%d%s" % (
                sum(r["identical"] for r in within), len(within),
                ", PSNR medio min %s dB" % _db(min(baseline.values())) if baseline else "")
            if not exact:
                reproducible += "; il bit a bit di un cambio esatto non si dimostra sui clip"
        lines.append("- Riproducibilità di %s (le sue prove tra loro): %s." % (reference, reproducible))
        measured = [(pair, r) for pair, r in compared if _measured(r)]
        below = [(pair, r) for pair, r in measured
                 if not _passes(r["picture"]["psnr_average"], baseline.get(r["clip"]))]
        if below:
            rule = "**non passa** in %d/%d: clip affiancate per il proprietario" % (len(below), len(measured))
        elif len(measured) < len(compared):
            rule = "**non decisa**: PSNR mancante in %d/%d (--checksums-only o errore)" % (
                len(compared) - len(measured), len(compared))
        else:
            rule = "**passa** in %d/%d" % (len(measured), len(compared))
        lines.append("- Soglia dei cambi che arrotondano: %s." % rule)
        differing = [(pair, r) for pair, r in measured if not r["identical"]]
        if differing:
            mean = min(differing, key=lambda item: item[1]["picture"]["psnr_average"])
            frame = min(differing, key=lambda item: item[1]["picture"]["psnr_min"])
            ssim = min(differing, key=lambda item: item[1]["picture"]["ssim_mean"])
            p = frame[1]["picture"]
            lines.append("- PSNR medio più basso %s dB (%s, clip %d); fotogramma peggiore %s dB (%s, clip %d, "
                         "fotogramma %d%s); SSIM medio più basso %s (%s, clip %d)." % (
                             _db(mean[1]["picture"]["psnr_average"]), _pair_name(mean[0]), mean[1]["clip"],
                             _db(p["psnr_min"]), _pair_name(frame[0]), frame[1]["clip"], p["psnr_worst"],
                             ": [foglio](%s)" % p["sheet"] if p.get("sheet") else "",
                             _ssim(ssim[1]["picture"]["ssim_mean"]), _pair_name(ssim[0]), ssim[1]["clip"]))
        sounds = [(pair, r) for pair, r in compared if isinstance(r["audio"], dict) and "error" not in r["audio"]]
        if sounds:
            pair, r = min(sounds, key=lambda item: -math.inf if item[1]["audio"]["snr_db"] is None
                          else item[1]["audio"]["snr_db"])
            lines.append("- Audio diverso; il peggiore: %s (%s, clip %d)." % (
                _audio_numbers(r["audio"]), _pair_name(pair), r["clip"]))
        if differing:
            lines.append("- Prima di adottare: guardare i fogli dei fotogrammi peggiori (sotto).")
    return lines


def _sheets(pairs: list) -> list:
    shown = [(pair, r) for pair in pairs for r in pair["results"] if (r.get("picture") or {}).get("sheet")]
    if not shown:
        return []
    lines = ["", "## Fotogrammi peggiori", "",
             "Per ogni coppia di clip diverse, il fotogramma col PSNR più basso: a sinistra la prima prova, al centro "
             "la seconda, a destra la loro differenza assoluta per canale x%d (nero: uguali)." % SHEET_GAIN]
    for pair, r in shown:
        p = r["picture"]
        lines += ["", "**%s, clip %d, fotogramma %d**: PSNR %s dB, SSIM %s" % (
            _pair_name(pair), r["clip"], p["psnr_worst"], _db(p["psnr_min"]), _ssim(p["ssim"][p["psnr_worst"]])),
                  "", "![%s, clip %d](%s)" % (_pair_name(pair), r["clip"], p["sheet"])]
    return lines


def _db(value) -> str:
    if value is None:
        return "–"
    return "inf" if math.isinf(value) else "%.2f" % value


def _ssim(value) -> str:
    return "–" if value is None else "%.5f" % value

# ---------------------------------------------------------------- command line

def parse_args(argv: list):
    parser = argparse.ArgumentParser(prog="media-soak.py", description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="clips in a row through a launcher, measured")
    run.add_argument("--launcher", required=True, help="the launcher's URL, http://127.0.0.1:<port>")
    run.add_argument("--api-key-file", help="file holding the launcher's API key")
    run.add_argument("--model", required=True, help="the registered model id")
    run.add_argument("--prompts", required=True, help="the prompts file (JSON list)")
    run.add_argument("--clips", type=int, required=True, help="how many clips (the prompts are cycled)")
    run.add_argument("--out", required=True, help="the run's directory (must not exist or be empty)")
    run.add_argument("--label", required=True, help="the arm's name, for compare")
    run.add_argument("--note", help="free text kept in meta.json and summary.md (the page cache's state, for one)")
    run.add_argument("--max-minutes", type=float, default=0.0, help="end the run cleanly after this long (0: no limit)")
    run.add_argument("--start-if-left", type=float, metavar="S",
                     help="start the next clip whenever at least S seconds of --max-minutes are left, whatever the estimate")
    run.add_argument("--stop-engine-at-end", action="store_true", help="stop the engine through the launcher at the end")
    run.add_argument("--frame-md5", action="store_true", help="md5 of every decoded frame and of the audio, per clip")
    run.add_argument("--state-dir", help="the launcher's state directory: run/engine.json names the engine's pid when "
                                         "/api/status does not answer")
    run.add_argument("--hang-minutes", type=float, default=15.0, help="abort when the job makes no progress this long")
    run.add_argument("--slow-load-mbps", type=float, default=100.0,
                     help="abort when a model load gains less VRAM than this (MB/s) over --slow-load-seconds (0: off)")
    run.add_argument("--slow-load-seconds", type=float, default=60.0, help="the slow-load guard's window")
    run.add_argument("--slow-load-flat-seconds", type=float, default=30.0,
                     help="how long the VRAM must stay within 64 MiB before a slow load counts as stuck")
    run.add_argument("--reset-hwm", action="store_true",
                     help="reset the engine's VmHWM at each peak mark (clear_refs: takes its mmap_lock for writing)")
    run.add_argument("--min-available-gib", type=float, default=3.0, help="abort when MemAvailable falls under this")
    run.add_argument("--max-swap-growth-gib", type=float, default=2.0, help="abort when swap in use grows by more")
    run.add_argument("--keep-going", action="store_true", help="go on after the engine is lost")
    run.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    run.add_argument("--status-hz", type=float, default=10.0,
                     help="readings a second of /proc/<pid>/status and memory.current into status.jsonl (0: none)")
    run.add_argument("--smaps-every", type=float, default=15.0, help="seconds between per-mapping breakdowns")
    run.add_argument("--comfy-every", type=float, default=5.0, help="seconds between ComfyUI /system_stats readings")
    run.add_argument("--gpu-pci", default="0000:03:00.0", help="the PCI address of the GPU whose VRAM is read")
    # for the tests: where /proc and /sys are, how often the job is polled, how long things may take
    run.add_argument("--proc-root", default="/proc", help=argparse.SUPPRESS)
    run.add_argument("--sys-root", default="/sys", help=argparse.SUPPRESS)
    run.add_argument("--poll", type=float, default=1.0, help=argparse.SUPPRESS)
    run.add_argument("--launcher-grace-s", type=float, default=LAUNCHER_GRACE_S, help=argparse.SUPPRESS)
    run.add_argument("--cancel-wait-s", type=float, default=CANCEL_WAIT_S, help=argparse.SUPPRESS)
    run.add_argument("--engine-stop-wait-s", type=float, default=ENGINE_STOP_WAIT_S, help=argparse.SUPPRESS)
    summary = commands.add_parser("summary", help="rebuild summary.md and ram.svg of a run")
    summary.add_argument("run_dir")
    comparison = commands.add_parser("compare", help="compare runs (arms by label): times, memory, frames, PSNR, SSIM, "
                                                         "audio, worst-frame sheets, a verdict")
    comparison.add_argument("runs", nargs="+")
    comparison.add_argument("--out", help="the report (default: compare.md in the runs' common directory)")
    comparison.add_argument("--checksums-only", action="store_true",
                            help="only framemd5 and the audio md5: no PSNR, SSIM, sheet or audio difference")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "run":
        return Run(args).main()
    try:
        if args.command == "summary":
            print(write_summary(args.run_dir))
        else:
            print(compare(args.runs, args.out, not args.checksums_only))
    except SetupError as error:
        print("media-soak: %s" % error, file=sys.stderr)
        return EXIT["setup"]
    return 0


if __name__ == "__main__":
    sys.exit(main())

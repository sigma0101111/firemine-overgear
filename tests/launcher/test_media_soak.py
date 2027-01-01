"""scripts/media-soak.py: its parsers, the phases of a clip, the summary and compare on synthetic runs, and whole runs
against a fake launcher whose "engine" is a small process that maps a .gguf file (no GPU, no ComfyUI)."""
from __future__ import annotations

import base64
import contextlib
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
import xml.etree.ElementTree as ElementTree
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from firemine.mediajobs import record_stage
from firemine.supervisor import CARD_STUCK

from . import ports

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "scripts", "media-soak.py")
_spec = importlib.util.spec_from_file_location("media_soak", SCRIPT)
soak = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(soak)
FFMPEG = shutil.which("ffmpeg") and shutil.which("ffprobe")
NO_GPU = "0000:ff:00.0"  # a PCI address no card has: the runs never read the real GPU's sysfs

ROLLUP = """558eb3d47000-7ffd80598000 ---p 00000000 00:00 0                          [rollup]
Rss:             3145728 kB
Pss:             3000000 kB
Pss_Anon:        1048576 kB
Pss_File:        1951424 kB
Pss_Shmem:             0 kB
Anonymous:       1048576 kB
Swap:                  4 kB
SwapPss:               4 kB
Locked:              512 kB
"""
STATUS = """Name:\tpython3
State:\tS (sleeping)
Pid:\t123
VmPeak:\t 9000000 kB
VmHWM:\t 3200000 kB
VmRSS:\t 3145728 kB
RssAnon:\t 1048576 kB
RssFile:\t 2093056 kB
RssShmem:\t    4096 kB
VmLck:\t     512 kB
VmPin:\t       0 kB
VmSwap:\t       4 kB
Threads:\t12
"""
SMAPS = """7f0000000000-7f0080000000 r--s 00000000 08:02 123456                     /models/LTX-2.5-GGUF/ltx-2.5-22b-distilled-Q8_0.gguf
Size:            2097152 kB
Rss:             2000000 kB
Pss:             2000000 kB
Anonymous:             0 kB
Swap:                  0 kB
Locked:                0 kB
VmFlags: rd sh mr mw me ms
7f0080000000-7f00c0000000 rw-p 00000000 00:00 0
Size:            1048576 kB
Rss:             1000000 kB
Pss:             1000000 kB
Anonymous:       1000000 kB
Swap:                  4 kB
Locked:              512 kB
THPeligible:    1
VmFlags: rd wr mr mw me ac lo
7f00c0000000-7f00c0100000 rw-p 00000000 00:00 0                          [anon:glibc malloc]
Size:               1024 kB
Rss:                1024 kB
Anonymous:          1024 kB
5600000000-5600100000 rw-p 00000000 00:00 0                              [heap]
Size:               1024 kB
Rss:                 900 kB
Anonymous:           900 kB
7f0100000000-7f0140000000 rw-s 100000000 00:05 1024                      /dev/kfd
Size:            1048576 kB
Rss:                   0 kB
VmFlags: rd wr sh mr mw me ms pf io dc de dd
7f0140000000-7f0140200000 rw-s 00000000 00:05 1025                       /dev/dri/renderD128
Size:               2048 kB
Rss:                   0 kB
7f0150000000-7f0150100000 r-xp 00000000 08:02 777                        /usr/lib/libamdhip64.so.7
Size:               1024 kB
Rss:                 800 kB
7f0160000000-7f0160100000 rw-s 00000000 00:01 888                        /memfd:pytorch (deleted)
Size:               1024 kB
Rss:                1024 kB
7f0170000000-7f0170200000 r--p 00000000 08:02 999                        /models/vae/ltx-2.5-video-vae.safetensors
Size:               2048 kB
Rss:                2048 kB
7ffc00000000-7ffc00021000 rw-p 00000000 00:00 0                          [stack]
Size:                132 kB
Rss:                  64 kB
Anonymous:            64 kB
ffffffffff600000-ffffffffff601000 --xp 00000000 00:00 0                  [vsyscall]
Size:                  4 kB
Rss:                   0 kB
"""
MEMORY_STAT = """anon 1073741824
file 2147483648
kernel 104857600
kernel_stack 1048576
shmem 4194304
file_mapped 2147483648
unevictable 524288
active_file 1073741824
inactive_file 1073741824
pgmajfault 77
workingset_refault_file 5
"""
MEMORY_EVENTS = "low 0\nhigh 0\nmax 0\noom 0\noom_kill 0\noom_group_kill 0\n"
PRESSURE = "some avg10=1.50 avg60=0.20 avg300=0.00 total=123456\nfull avg10=0.25 avg60=0.00 avg300=0.00 total=789\n"
MEMINFO = """MemTotal:       61000000 kB
MemFree:        20000000 kB
MemAvailable:   40000000 kB
Buffers:          100000 kB
Cached:         15000000 kB
SwapCached:            0 kB
AnonPages:       9000000 kB
Mapped:          3000000 kB
Shmem:            500000 kB
Mlocked:            1024 kB
Unevictable:        2048 kB
SUnreclaim:       300000 kB
SwapTotal:      32000000 kB
SwapFree:       31000000 kB
GPUActive:        181404 kB
GPUReclaim:      1183568 kB
"""
VMSTAT = "nr_free_pages 5000000\npgmajfault 1000\npswpin 10\npswpout 20\noom_kill 0\n"


def write(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as stream:
        stream.write(text)


def read(path: str, mode: str = "r"):
    with open(path, mode) as stream:
        return stream.read()


def fake_tree(root: str, pid: int = 123, child: int = 124) -> tuple:
    """A /proc and /sys under `root` with an engine (pid) and its child, its cgroup and two DRM cards (the iGPU and
    the discrete one at 0000:03:00.0). Returns (proc root, sys root, cgroup directory)."""
    proc, sys_root = os.path.join(root, "proc"), os.path.join(root, "sys")
    scope = "/user.slice/user-1000.slice/user@1000.service/app.slice/firemine-engine-comfyui-1.scope"
    for number in (pid, child):
        base = os.path.join(proc, str(number))
        write(os.path.join(base, "stat"), "%d (python3) S 1 %d %d 0 -1 0 0 0 0 0 0 0 0 0 20 0 12 0 4242 0 0\n"
              % (number, number, number))
        write(os.path.join(base, "status"), STATUS)
        write(os.path.join(base, "smaps_rollup"), ROLLUP)
        write(os.path.join(base, "smaps"), SMAPS)
        write(os.path.join(base, "cgroup"), "0::%s\n" % scope)
        write(os.path.join(base, "task", str(number), "children"), "%d " % child if number == pid else "")
        write(os.path.join(base, "task", str(number), "stat"), "%d (python3) S 1 %d %d 0 -1 0 0 0 0 0 500 200 0 0 20 0"
              % (number, number, number))
    write(os.path.join(proc, "meminfo"), MEMINFO)
    write(os.path.join(proc, "vmstat"), VMSTAT)
    cgroup = os.path.join(sys_root, "fs", "cgroup", scope.lstrip("/"))
    write(os.path.join(cgroup, "memory.current"), "3221225472\n")
    write(os.path.join(cgroup, "memory.peak"), "4294967296\n")
    write(os.path.join(cgroup, "memory.swap.current"), "0\n")
    write(os.path.join(cgroup, "memory.stat"), MEMORY_STAT)
    write(os.path.join(cgroup, "memory.events"), MEMORY_EVENTS)
    write(os.path.join(cgroup, "memory.pressure"), PRESSURE)
    for card, pci in (("card0", "0000:0e:00.0"), ("card1", "0000:03:00.0")):
        device = os.path.join(sys_root, "devices", "pci0000:00", pci)
        write(os.path.join(device, "mem_info_vram_used"), "%d\n" % (2 << 30 if pci == "0000:03:00.0" else 1 << 20))
        write(os.path.join(device, "mem_info_gtt_used"), "%d\n" % (512 << 20))
        os.makedirs(os.path.join(sys_root, "class", "drm", card), exist_ok=True)
        os.symlink(device, os.path.join(sys_root, "class", "drm", card, "device"))
    os.makedirs(os.path.join(sys_root, "class", "drm", "card1-DP-1"), exist_ok=True)
    return proc, sys_root, cgroup


class Parsers(unittest.TestCase):
    def test_kb_lines_of_rollup_status_and_meminfo(self):
        rollup = soak.parse_kb_lines(ROLLUP)
        self.assertEqual(rollup["Rss"], 3145728)
        self.assertEqual(rollup["Anonymous"], 1048576)
        self.assertEqual(rollup["Locked"], 512)
        self.assertEqual(len([key for key in rollup if " " in key or "-" in key]), 0)  # not the [rollup] header
        status = soak.parse_kb_lines(STATUS)
        self.assertEqual((status["VmHWM"], status["RssShmem"], status["VmPin"]), (3200000, 4096, 0))
        self.assertEqual(status["Pid"], 123)  # a number without kB is kept; the readers pick their fields
        self.assertEqual(soak.parse_kb_lines(MEMINFO)["MemAvailable"], 40000000)

    def test_flat_files_and_pressure(self):
        stat = soak.parse_flat(MEMORY_STAT)
        self.assertEqual((stat["anon"], stat["pgmajfault"]), (1073741824, 77))
        self.assertEqual(soak.parse_flat(MEMORY_EVENTS)["oom_kill"], 0)
        self.assertEqual(soak.parse_flat(VMSTAT)["pswpout"], 20)
        pressure = soak.parse_pressure(PRESSURE)
        self.assertEqual(pressure, {"some_avg10": 1.5, "some_total_us": 123456, "full_avg10": 0.25,
                                    "full_total_us": 789})

    def test_smaps_categories(self):
        categories = soak.parse_smaps(SMAPS)
        gguf = categories["ltx-2.5-22b-distilled-Q8_0.gguf"]
        self.assertEqual((gguf["rss"], gguf["anon"], gguf["size"], gguf["maps"]), (2000000, 0, 2097152, 1))
        anon = categories["[anon]"]  # the unnamed mapping and glibc's named one
        self.assertEqual((anon["rss"], anon["anon"], anon["locked"], anon["swap"], anon["maps"]),
                         (1001024, 1001024, 512, 4, 2))
        self.assertEqual(categories["[heap]"]["rss"], 900)
        self.assertEqual(categories["/dev/kfd"], {"size": 1048576, "rss": 0, "pss": 0, "anon": 0, "locked": 0,
                                                  "swap": 0, "maps": 1})
        self.assertIn("/dev/dri/renderD128", categories)
        self.assertEqual(categories["other files"]["rss"], 800)
        self.assertEqual(categories["[shm/memfd]"]["rss"], 1024)
        self.assertEqual(categories["ltx-2.5-video-vae.safetensors"]["rss"], 2048)
        self.assertEqual(categories["[stack]/other"]["maps"], 2)  # [stack] and [vsyscall]
        top, rest, total = soak.top_categories(categories, count=3)
        self.assertEqual([entry["name"] for entry in top],
                         ["ltx-2.5-22b-distilled-Q8_0.gguf", "[anon]", "ltx-2.5-video-vae.safetensors"])
        self.assertEqual(total["rss"], sum(values["rss"] for values in categories.values()))
        self.assertEqual(rest["rss"], total["rss"] - sum(entry["rss"] for entry in top))
        merged = soak.merge_categories([categories, categories])
        self.assertEqual(merged["[heap]"]["rss"], 1800)

    def test_mapping_category(self):
        self.assertEqual(soak.mapping_category("/a/b/model.gguf (deleted)"), "model.gguf")
        self.assertEqual(soak.mapping_category(""), "[anon]")
        self.assertEqual(soak.mapping_category("/dev/shm/torch_1"), "[shm/memfd]")
        self.assertEqual(soak.mapping_category("/dev/zero (deleted)"), "[shm/memfd]")
        self.assertEqual(soak.mapping_category("/SYSV00000000 (deleted)"), "[shm/memfd]")
        self.assertEqual(soak.mapping_category("[vdso]"), "[stack]/other")
        self.assertEqual(soak.mapping_category("/usr/lib/python3.13/lib-dynload/x.so"), "other files")


class Phases(unittest.TestCase):
    NODES = [{"node": "1", "class": "UnetLoaderGGUF", "s": 1.0}, {"node": "2", "class": "CLIPLoaderGGUF", "s": 0.5},
             {"node": "6", "class": "CLIPTextEncode", "s": 3.0}, {"node": "7", "class": "CLIPTextEncode", "s": 2.0},
             {"node": "8", "class": "LTXVConditioning", "s": 0.1},
             {"node": "16", "class": "SamplerCustomAdvanced", "s": 40.0},
             {"node": "18", "class": "LTXVLatentUpsampler", "s": 4.0},
             {"node": "22", "class": "SamplerCustomAdvanced", "s": 30.0},
             {"node": "24", "class": "VAEDecodeTiled", "s": 12.0}, {"node": "25", "class": "LTXVAudioVAEDecode", "s": 2.0},
             {"node": "26", "class": "CreateVideo", "s": 0.5}, {"node": "27", "class": "SaveVideo", "s": 1.5}]

    def test_from_nodes(self):
        phases, source = soak.clip_phases({}, {"load_s": 7.5, "nodes": self.NODES})
        self.assertEqual(source, "nodes")
        self.assertEqual(phases, {"load": 1.5, "text": 5.0, "other": 0.1, "dit1": 40.0, "upscale": 4.0, "dit2": 30.0,
                                  "vae": 12.0, "audio": 2.0, "file": 2.0, "engine": 7.5})

    def test_the_real_workflow_with_its_cached_nodes(self):
        """LTX-2.5's workflow: KSamplerSelect (node 13) feeds the first sampler and is no pass; on a warm clip the loaders
        and the sampler selector come first from ComfyUI's cache, with 0 s."""
        workflow = os.path.join(REPO, "firemine", "workflows", "ltx25_t2v.json")
        graph = json.loads(read(workflow))
        graph = graph.get("prompt", graph)
        classes = {node: graph[node]["class_type"] for node in graph}
        self.assertEqual(classes["13"], "KSamplerSelect")
        seconds = {"6": 12.0, "7": 9.0, "16": 60.0, "18": 5.0, "22": 30.0, "24": 15.0, "25": 2.0, "26": 0.5, "27": 1.0}
        ran = ["6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21", "22", "23",
               "24", "25", "26", "27"]
        cold = [{"node": n, "class": classes[n], "s": 0.1 if n in ("1", "2", "3", "4", "5") else seconds.get(n, 0.0)}
                for n in ["1", "2", "3", "4", "5"] + ran]
        phases, source = soak.clip_phases({}, {"load_s": 40.0, "nodes": cold})
        self.assertEqual(source, "nodes")
        self.assertEqual((phases["dit1"], phases["upscale"], phases["dit2"]), (60.0, 5.0, 30.0))
        self.assertEqual((phases["text"], phases["vae"], phases["audio"], phases["file"]), (21.0, 15.0, 2.0, 1.5))
        self.assertEqual(phases["load"], 0.5)
        warm = [{"node": n, "class": classes[n], "s": 0.0, "cached": True} for n in ("1", "2", "3", "4", "5", "13", "16")] + \
            [{"node": n, "class": classes[n], "s": seconds.get(n, 0.0)} for n in ran if n not in ("13",)]
        phases, _ = soak.clip_phases({}, {"load_s": 0.0, "nodes": warm})
        self.assertEqual((phases["dit1"], phases["upscale"], phases["dit2"]), (60.0, 5.0, 30.0))

    def test_from_the_timeline(self):
        job = {"elapsed_s": 100.0, "timeline": [
            {"stage": "start", "t": 0.0}, {"stage": "load", "t": 5.0}, {"stage": "encode", "t": 6.0},
            {"stage": "sample", "t": 10.0, "pass": 1, "step": 8, "steps": 8},
            {"stage": "sample", "t": 60.0, "pass": 2, "step": 3, "steps": 3},
            {"stage": "decode", "t": 85.0}, {"stage": "audio", "t": 95.0}, {"stage": "save", "t": 97.0}]}
        phases, source = soak.clip_phases(job, {"total_s": 99.0})
        self.assertEqual(source, "timeline")
        self.assertEqual(phases, {"engine": 5.0, "load": 1.0, "text": 4.0, "dit1": 50.0, "dit2": 25.0, "vae": 10.0,
                                  "audio": 2.0, "file": 3.0})

    def test_without_anything(self):
        self.assertEqual(soak.clip_phases({}, {}), ({}, "timeline"))
        self.assertEqual(soak.clip_phases({"timeline": [{"stage": "start", "t": 0.0}]}, None)[0], {})


class NextClipEstimate(unittest.TestCase):
    # prove/20261222-053826-finale-a, clip 1: the cold clip (it started the engine; TE and DiT read from the disk)
    COLD = {"clip": 1, "state": "done", "wall_s": 242.62, "engine_loaded": True, "model_load_s": 74.5,
            "phases": {"engine": 7.6, "load": 14.9, "text": 33.3, "dit1": 83.2, "dit2": 57.9, "vae": 33.7}}

    def test_after_the_cold_clip_its_first_loads_are_left_out(self):
        estimate, how = soak.next_clip_estimate([self.COLD])
        self.assertAlmostEqual(estimate, 242.62 - 7.6 - 74.5)
        self.assertLess(estimate, 176)  # the 176 s that were left: clip 2 starts now
        self.assertIn("cold clip", how)

    def test_the_slowest_warm_clip_once_there_is_one(self):
        warm = [dict(self.COLD, clip=2, engine_loaded=False, wall_s=180.0), dict(self.COLD, clip=3, engine_loaded=False,
                                                                                 wall_s=120.0)]
        self.assertEqual(soak.next_clip_estimate([self.COLD] + warm), (180.0, "the slowest warm clip"))

    def test_without_the_log_the_loader_nodes_and_a_floor(self):
        no_log = dict(self.COLD)
        del no_log["model_load_s"]
        self.assertAlmostEqual(soak.next_clip_estimate([no_log])[0], 242.62 - 7.6 - 14.9)
        self.assertAlmostEqual(soak.next_clip_estimate([dict(self.COLD, model_load_s=200.0)])[0], 0.5 * (242.62 - 7.6))
        self.assertEqual(soak.next_clip_estimate([]), (None, None))


class Prompts(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="media-soak-test-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def load(self, data):
        path = os.path.join(self.dir, "prompts.json")
        write(path, json.dumps(data))
        return soak.load_prompts(path)

    def test_defaults_and_images(self):
        write(os.path.join(self.dir, "start.png"), "x")
        prompts = self.load([{"prompt": "a"}, {"prompt": "b", "seed": 5, "image": "first-frame-of:-1"},
                             {"prompt": "c", "image": "start.png", "frames": 49}])
        self.assertEqual([p["seed"] for p in prompts], [1000, 5, 1002])
        self.assertEqual(prompts[2]["image_path"], os.path.join(self.dir, "start.png"))

    def test_subjects(self):
        write(os.path.join(self.dir, "robot.png"), "x")
        os.makedirs(os.path.join(self.dir, "more"))
        write(os.path.join(self.dir, "more", "owl.png"), "x")
        prompts = self.load([{"prompt": "Image 1 and Image 2", "subjects": ["robot.png", "more/owl.png"]}])
        self.assertEqual(prompts[0]["subject_paths"], [os.path.join(self.dir, "robot.png"),
                                                       os.path.join(self.dir, "more", "owl.png")])
        self.assertEqual(prompts[0]["subjects"], ["robot.png", "more/owl.png"])

    def test_mistakes(self):
        write(os.path.join(self.dir, "robot.png"), "x")
        for data in ([], {"prompt": "a"}, [{"prompt": ""}], [{"prompt": "a", "sed": 1}], [{"prompt": "a", "seed": "1"}],
                     [{"prompt": "a", "image": "first-frame-of:0"}], [{"prompt": "a", "image": "first-frame-of:x"}],
                     [{"prompt": "a", "image": "missing.png"}], [{"prompt": "a", "sound": True}],
                     [{"prompt": "a", "subjects": []}], [{"prompt": "a", "subjects": "robot.png"}],
                     [{"prompt": "a", "subjects": ["robot.png", ""]}], [{"prompt": "a", "subjects": ["missing.png"]}],
                     [{"prompt": "a", "subjects": ["robot.png"], "image": "robot.png"}]):
            with self.subTest(data=data), self.assertRaises(soak.SetupError):
                self.load(data)


class StubLauncher:
    """A launcher that does not answer: the sampler falls back to <state_dir>/run/engine.json."""

    def request(self, *args, **kwargs):
        raise OSError("connection refused")


class SlowLauncher:
    """A launcher whose /api/status takes its whole timeout (as one does when the machine is short of memory)."""

    def __init__(self):
        self.timeouts = []

    def request(self, method, path, body=None, timeout=None, raw=False):
        self.timeouts.append(timeout)
        time.sleep(timeout)
        raise OSError("timed out")


class Collected(list):
    def write(self, record, sync=False):
        self.append(record)


class SamplerOnAFakeTree(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="media-soak-test-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.proc, self.sys, self.cgroup = fake_tree(self.dir)
        state = os.path.join(self.dir, "state")
        write(os.path.join(state, "run", "engine.json"), json.dumps({"pid": 123, "start_ticks": 4242, "port": None,
                                                                     "engine": "comfyui", "model_id": "ltx"}))
        self.run_dir = os.path.join(self.dir, "run")
        os.makedirs(self.run_dir)
        self.events = Collected()
        self.sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                                    state_dir=state, smaps_every=0.0)
        self.addCleanup(self.sampler.stop)

    def test_one_sample(self):
        self.assertTrue(self.sampler.card.endswith(os.path.join("card1", "device")))
        self.assertNotIn("engine", self.sampler.sample())  # the engine is learned after a sample, for the next one
        self.sampler.set_clip(1, "running sample 3/8")
        sample = self.sampler.sample()
        self.assertEqual(sample["engine"], {"pid": 123, "pids": [123, 124], "source": "engine.json"})
        self.assertEqual(sample["proc"]["VmRSS"], 2 * 3145728)
        self.assertEqual(sample["proc"]["VmHWM"], 3200000)  # the highest of the tree, not a sum
        self.assertEqual(sample["rollup"]["Anonymous"], 2 * 1048576)
        self.assertEqual(sample["cgroup"]["current"], 3 << 20)
        self.assertEqual(sample["cgroup"]["anon"], 1 << 20)
        self.assertEqual(sample["cgroup"]["pgmajfault"], 77)
        self.assertEqual(sample["cgroup"]["pressure_some_avg10"], 1.5)
        self.assertEqual(sample["meminfo"]["MemAvailable"], 40000000)
        self.assertEqual(sample["gpu"], {"vram_used": 2 << 20, "gtt_used": 512 << 10})
        self.assertEqual(sample["job"], "running sample 3/8")
        view = soak.mem_view(sample)
        self.assertEqual(view["file"], 2 * (3145728 - 1048576) - 2 * 4096)
        self.assertEqual((view["locked"], view["swap_used"], view["vram_used"]), (1024, 1000000, 2 << 20))
        self.assertEqual((view["gpu_active"], view["gpu_reclaim"]), (181404, 1183568))
        with open(os.path.join(self.run_dir, "smaps.jsonl")) as stream:
            breakdown = json.loads(stream.readline())
        self.assertEqual(breakdown["top"][0]["name"], "ltx-2.5-22b-distilled-Q8_0.gguf")
        self.assertEqual(breakdown["top"][0]["rss"], 2 * 2000000)
        self.assertEqual(breakdown["clip"], 1)
        self.assertIsNone(self.sampler.abort)
        self.assertEqual(self.sampler.peaks[1]["rss"], 2 * 3145728)

    def test_snapshot_at_a_clip_end(self):
        self.sampler.sample()
        self.sampler.set_clip(2)
        mem, breakdown, peaks = self.sampler.snapshot(2)
        self.assertEqual(breakdown["reason"], "clip_end")
        self.assertEqual(mem["rss"], peaks["rss"])
        self.assertEqual(mem["avail"], peaks["avail"])

    def test_without_rollup_the_status_counters(self):
        self.sampler.sample()
        self.sampler.next_rollup = float("inf")
        sample = self.sampler.sample()
        self.assertNotIn("rollup", sample)
        view = soak.mem_view(sample)
        self.assertEqual((view["anon"], view["file"], view["locked"]), (2 * 1048576, 2 * 2093056, 1024))

    def test_the_fast_sampler_follows_an_engine_into_its_scope(self):
        """`systemd-run --scope` moves itself into the scope and then becomes the engine, with the same pid."""
        sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                               state_dir=os.path.join(self.dir, "state"), status_hz=10)
        self.addCleanup(sampler.stop)
        sampler.sample()
        sampler.sample()  # the engine and its tree are known now
        self.assertEqual(sampler.fast.read()["g"], 3 << 20)
        write(os.path.join(self.sys, "fs", "cgroup", "own.scope", "memory.current"), "%d\n" % (7 << 30))
        write(os.path.join(self.proc, "123", "cgroup"), "0::/own.scope\n")
        self.assertEqual(sampler.fast.read()["g"], 7 << 20)

    def test_the_fast_sampler(self):
        sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                               state_dir=os.path.join(self.dir, "state"), status_hz=10)
        self.addCleanup(sampler.stop)
        sampler.sample()
        sampler.sample()  # the engine and its tree are known now
        sampler.set_clip(4)
        fast = sampler.fast
        fast.tick(0.0)
        status = os.path.join(self.proc, "123", "status")
        write(status, STATUS.replace("RssAnon:\t 1048576 kB", "RssAnon:\t 1150976 kB"))  # +100 MiB
        fast.tick(0.1)
        write(status, STATUS.replace("RssAnon:\t 1048576 kB", "RssAnon:\t 1161216 kB"))  # +10 MiB more: no line
        fast.tick(0.2)
        write(status, STATUS)  # the swap is over
        fast.tick(1.05)
        fast.stop()  # writes second 1's highest readings
        lines = soak.load_jsonl(os.path.join(self.run_dir, "status.jsonl"))
        self.assertEqual([(line["k"], line["t"]) for line in lines],
                         [("d", 0.0), ("d", 0.1), ("m", 0), ("d", 1.05), ("m", 1)])
        self.assertEqual(lines[0], {"t": 0.0, "k": "d", "c": 4, "a": 2 * 1048576, "f": 2 * 2093056, "s": 2 * 4096,
                                    "w": 2 * 4, "g": 3 << 20})
        self.assertEqual(lines[2]["a"], 1048576 + 1161216)  # the highest of second 0
        self.assertEqual(fast.clip_peaks(4)["anon_fast"], 1048576 + 1161216)
        self.assertEqual(fast.clip_peaks(4)["cg_current_fast"], 3 << 20)
        self.assertEqual(sampler.snapshot(4)[2]["anon_fast"], 1048576 + 1161216)

    def test_the_peak_meter_leaves_vmhwm_alone_by_default(self):
        self.sampler.sample()
        self.sampler.sample()
        record = self.sampler.meter.mark("clip_start", 1)
        self.assertEqual(record["hwm_kib"], 3200000)
        self.assertIsNone(record["rss_max_kib"])  # no status sampler in this one
        self.assertFalse(os.path.exists(os.path.join(self.proc, "123", "clear_refs")))  # no mmap_lock taken

    def test_the_peak_meter(self):
        self.sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                                    state_dir=os.path.join(self.dir, "state"), status_hz=10, reset_hwm=True)
        self.addCleanup(self.sampler.stop)
        self.sampler.sample()
        self.sampler.sample()  # the engine is known
        meter = self.sampler.meter
        self.sampler.fast.tick(0.0)  # one 10 Hz reading: the interval's highest Rss
        peak_file = os.path.join(self.cgroup, "memory.peak")
        meter._peak_fd(123)  # opens its descriptor and resets it (on a regular file the write overwrites the number)
        write(peak_file, "%d\n" % (4 << 30))  # so the test writes what the kernel would show
        first = meter.mark("clip_start", 1)  # read through that descriptor
        self.assertEqual((first["peak_kib"], first["hwm_kib"], first["first"]), (4 << 20, 3200000, True))
        self.assertEqual(first["rss_max_kib"], 2 * (1048576 + 2093056 + 4096))
        self.assertEqual(read(os.path.join(self.proc, "123", "clear_refs")), "5")  # VmHWM reset
        write(peak_file, "%d\n" % (5 << 30))  # what the kernel would show after the reset: the interval's own peak
        second = meter.mark("node", 1, {"node": "16", "class": "SamplerCustomAdvanced"})
        self.assertEqual((second["peak_kib"], second["since"], second.get("node")), (5 << 20, first["t"], None))
        self.assertIsNone(second["rss_max_kib"])  # no reading since the first mark
        self.assertNotIn("first", second)
        write(peak_file, "%d\n" % (6 << 30))
        meter.mark("log", 1, line="Requested to load LTXAV")  # a log line keeps the running node
        write(peak_file, "%d\n" % (7 << 30))
        third = meter.mark("clip_end", 1)
        self.assertEqual((third["node"], third["class"], third["peak_kib"]), ("16", "SamplerCustomAdvanced", 7 << 20))
        meter.file.close()
        records = soak.load_jsonl(os.path.join(self.run_dir, "peaks.jsonl"))
        self.assertEqual([r["reason"] for r in records], ["clip_start", "node", "log", "clip_end"])
        self.assertEqual(records[2]["line"], "Requested to load LTXAV")
        self.assertEqual(records[2]["class"], "SamplerCustomAdvanced")
        self.assertFalse(meter.problems)

    def test_the_engine_log_lines(self):
        sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                               state_dir=os.path.join(self.dir, "state"), status_hz=10)
        self.addCleanup(sampler.stop)
        sampler.sample()
        sampler.sample()
        sampler.set_clip(2)
        log = os.path.join(self.dir, "comfyui-ltx.log")
        write(log, "Requested to load OldModel (an earlier run's line: the tail starts at the end)\n")
        sampler.log_file = log
        sampler.fast.tick(0.0)
        with open(log, "a") as stream:
            stream.write("got prompt\nRequested to load LTXAV\nsomething else\nloaded partially; 9000.00 MB loa")
        sampler.fast.tick(0.1)
        with open(log, "a") as stream:
            stream.write("ded, 12000.00 MB offloaded\n")
        sampler.fast.tick(0.2)
        write(log, "Prompt executed in 99.10 seconds\n")  # the file emptied and written again: read from its start
        sampler.fast.tick(0.3)
        lines = [e for e in self.events if e["event"] == "engine_log"]
        self.assertEqual([e["line"] for e in lines], ["got prompt", "Requested to load LTXAV",
                                                      "loaded partially; 9000.00 MB loaded, 12000.00 MB offloaded",
                                                      "Prompt executed in 99.10 seconds"])
        self.assertEqual({e["clip"] for e in lines}, {2})
        self.assertEqual(lines[0]["a"], 2 * 1048576)
        self.assertIn("hwm_kib", lines[0])
        sampler.meter.file.close()
        marks = [r for r in soak.load_jsonl(os.path.join(self.run_dir, "peaks.jsonl")) if r["reason"] == "log"]
        self.assertEqual(len(marks), 4)
        self.assertEqual(marks[1]["line"], "Requested to load LTXAV")
        self.assertEqual(sampler.fast.summary()["engine_log_lines"], 4)
        self.assertEqual(sampler.fast.clip_loads(2), [{"model": "LTXAV", "s": 0.1}])  # "Requested" to "loaded partially"

    def test_what_the_engine_wrote_after_the_last_tick_is_read_at_the_end(self):
        """A run ends within a tick of the last clip's "Prompt executed": the line was lost when the end came first."""
        sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                               state_dir=os.path.join(self.dir, "state"), status_hz=10)
        self.addCleanup(sampler.stop)
        sampler.sample()
        sampler.sample()
        sampler.set_clip(3)
        log = os.path.join(self.dir, "comfyui-ltx.log")
        write(log, "")
        sampler.log_file = log
        sampler.fast.tick(0.0)
        sampler.set_clip(None)
        write(log, "Prompt executed in 99.10 seconds\n")
        sampler.fast.stop()
        self.assertEqual([(e["line"], e["clip"]) for e in self.events if e["event"] == "engine_log"],
                         [("Prompt executed in 99.10 seconds", 3)])

    GIB = 1 << 30

    def replay_load(self, vram_gib, requested=10, loaded_at=None, mbps=100, seconds=60, flat_seconds=30,
                    stepping=False, end=330):
        """A model load, synthetic: "Requested to load LTXAV" (with the real log's colour codes) at second `requested`,
        "loaded partially" at `loaded_at`, the card's VRAM in GiB at each second from `vram_gib(second)`. Returns (the
        second of the abort or None, the sampler)."""
        sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, StubLauncher(), self.events,
                               state_dir=os.path.join(self.dir, "state"), status_hz=10, slow_load_mbps=mbps,
                               slow_load_s=seconds, slow_load_flat_s=flat_seconds)
        self.addCleanup(sampler.stop)
        sampler.sample()
        sampler.sample()
        log = os.path.join(self.dir, "comfyui-ltx.log")
        write(log, "")
        sampler.log_file = log
        vram = os.path.join(self.sys, "devices", "pci0000:00", "0000:03:00.0", "mem_info_vram_used")
        main_thread = os.path.join(self.proc, "123", "task", "123", "stat")
        for second in range(end):
            write(vram, "%d\n" % int(vram_gib(second) * self.GIB))
            lines = []
            if second == requested:
                lines.append("\x1b[32m[INFO]\x1b[0m Requested to load LTXAV")
            if second == loaded_at:
                lines.append("\x1b[32m[INFO]\x1b[0m loaded partially; 9000.00 MB loaded, 12000.00 MB offloaded")
            if second == requested + 1:  # the main thread from here on: in the kernel, sleeping uninterruptibly
                write(main_thread, "123 (python3) D 1 123 123 0 -1 0 0 0 0 0 800 4200 0 0 20 0")
            if lines:
                with open(log, "a") as stream:
                    stream.write("".join(line + "\n" for line in lines))
            if stepping:
                sampler.step_at = second + 0.05
            sampler.fast.tick(second + 0.05)
            if sampler.abort:
                return second, sampler
        return None, sampler

    @staticmethod
    def oggi(second):
        """prove/20261222-040629-oggi: "Requested to load LTXAV" at 55 s with the 14 GB text encoder still on the card
        (20.54 GiB), its unload at 61 s (0.97 GiB), the DiT from 1.36 GiB at 62 s to 6.82 GiB at 88 s, then flat: stuck."""
        if second < 61:
            return 20.54
        if second == 61:
            return 0.97
        return 1.36 + (6.82 - 1.36) * min(second - 62, 26) / 26

    @staticmethod
    def healthy(second):
        """The text encoder leaves (20 GiB -> 1 GiB in 4 s) and the DiT comes at about 300 MB/s for 55 s."""
        if second < 14:
            return 20.0
        return 1.0 + 0.28 * min(second - 14, 55)

    def test_tonights_stuck_load_ends_the_run(self):
        second, sampler = self.replay_load(self.oggi, requested=55)
        self.assertTrue(120 <= second <= 124, second)  # not at 115 s from the text encoder's unload, as on the night
        self.assertEqual(sampler.abort[0], "slow_load")
        self.assertIn("LTXAV is stuck", sampler.abort[1])
        event = next(e for e in self.events if e["event"] == "slow_load")
        self.assertEqual(event["model"], "LTXAV")
        self.assertEqual(event["vram_load_start_kib"], int(20.54 * self.GIB) // 1024)
        self.assertEqual(event["vram_min_kib"], int(0.97 * self.GIB) // 1024)
        self.assertEqual(event["vram_now_kib"], int(6.82 * self.GIB) // 1024)
        self.assertGreater(event["mbps"], 0)  # measured from the lowest point, not from the encoder's 20.54 GiB
        self.assertLess(event["mbps"], 100)
        self.assertEqual(event["flat_range_kib"], 0)
        self.assertEqual(event["RssAnon"], 2 * 1048576)
        tick = os.sysconf("SC_CLK_TCK")
        self.assertEqual(event["threads"][0], {"tid": 123, "name": "python3", "state": "D",
                                               "user_s": round(300 / tick, 2), "system_s": round(4000 / tick, 2)})
        self.assertEqual(event["states"], {"D": 1})

    def test_a_healthy_load_after_the_encoder_leaves_goes_on(self):
        self.assertIsNone(self.replay_load(self.healthy, loaded_at=70)[0])  # 60 s after "Requested": no abort
        self.assertIsNone(self.replay_load(self.healthy, loaded_at=89)[0])  # its line 20 s after the VRAM stopped

    def test_a_slow_load_that_still_moves_goes_on(self):
        crawl = lambda second: 1.2 + 0.05 * max(second - 10, 0)  # about 54 MB/s for five minutes: slow, not stuck
        self.assertIsNone(self.replay_load(crawl, end=320)[0])

    def test_a_slow_ramp_that_stops_ends_the_run(self):
        """prove/20261222-014809-cura-upstream: 1.2 -> 9.3 GiB in 230 s (about 38 MB/s), then flat."""
        ramp = lambda second: 1.2 + 8.1 * min(max(second - 10, 0), 230) / 230
        second, _ = self.replay_load(ramp)
        self.assertTrue(268 <= second <= 272, second)  # 30 s after the VRAM stopped at 240 s

    def test_a_sampler_that_steps_or_the_guard_off_is_no_stall(self):
        self.assertIsNone(self.replay_load(self.oggi, requested=55, stepping=True)[0])
        self.assertIsNone(self.replay_load(self.oggi, requested=55, mbps=0)[0])

    def test_the_guard_does_not_wait_for_the_launcher(self):
        slow = SlowLauncher()
        sampler = soak.Sampler(soak.Machine(self.proc, self.sys), self.run_dir, slow, self.events)  # no engine.json
        self.addCleanup(sampler.stop)
        write(os.path.join(self.proc, "meminfo"), MEMINFO.replace("MemAvailable:   40000000", "MemAvailable:    3000000"))
        worker = threading.Thread(target=sampler.sample)
        started = time.monotonic()
        worker.start()
        self.assertTrue(_wait(lambda: sampler.abort is not None, 0.5))
        self.assertLess(time.monotonic() - started, 0.5)  # before the request's 1 s were over
        worker.join(5)
        self.assertEqual(slow.timeouts, [1])

    def test_low_memory(self):
        write(os.path.join(self.proc, "meminfo"), MEMINFO.replace("MemAvailable:   40000000", "MemAvailable:    3000000"))
        self.sampler.sample()
        self.assertEqual(self.sampler.abort[0], "low_memory")
        self.assertEqual([e["event"] for e in self.events if e["event"] == "safety"], ["safety"])

    def test_swap_growth(self):
        self.sampler.sample()
        self.assertIsNone(self.sampler.abort)
        write(os.path.join(self.proc, "meminfo"), MEMINFO.replace("SwapFree:       31000000", "SwapFree:       28000000"))
        self.sampler.sample()
        self.assertEqual(self.sampler.abort[0], "swap_growth")

    def test_cgroup_oom_kill(self):
        self.sampler.sample()
        self.sampler.sample()
        write(os.path.join(self.cgroup, "memory.events"), MEMORY_EVENTS.replace("oom_kill 0", "oom_kill 1"))
        self.sampler.sample()
        self.assertEqual(self.sampler.abort[0], "oom_kill")

    def test_engine_gone_after_a_kernel_oom_kill_is_a_suspicion(self):
        self.sampler.sample()
        write(os.path.join(self.proc, "vmstat"), VMSTAT.replace("oom_kill 0", "oom_kill 1"))
        shutil.rmtree(os.path.join(self.proc, "123"))
        self.sampler.sample()
        self.assertIsNone(self.sampler.abort)  # the run confirms it with the launcher's exit record
        self.assertIn("from the engine's end", self.sampler.take_suspect_oom())
        self.assertIsNone(self.sampler.take_suspect_oom())
        self.assertEqual([e["event"] for e in self.events if e["event"] in ("engine_gone", "kernel_oom_kill",
                                                                             "engine_gone_near_oom")],
                         ["engine_gone", "kernel_oom_kill", "engine_gone_near_oom"])
        self.assertIsNone(self.sampler.vm_oom_at)
        self.assertIsNone(self.sampler.engine_gone_at)

    def test_a_stale_kernel_oom_kill_is_forgotten(self):
        self.sampler.sample()
        self.sampler.vm_oom_at = self.sampler.now() - 20  # another program's, long before the engine's end
        shutil.rmtree(os.path.join(self.proc, "123"))
        self.sampler.sample()
        self.assertIsNone(self.sampler.take_suspect_oom())
        self.assertIsNone(self.sampler.vm_oom_at)

    def test_a_stale_engine_json_is_ignored(self):
        write(os.path.join(self.dir, "state", "run", "engine.json"), json.dumps({"pid": 123, "start_ticks": 1}))
        sample = self.sampler.sample()
        self.assertNotIn("engine", sample)
        self.assertIn("meminfo", sample)


# ---------------------------------------------------------------- synthetic runs: summary and compare

def synthetic_run(directory: str, label: str, walls: list, growth_kib: int = 0, frames=None, files=False, seeds=None):
    """A finished run's records; `files` True writes junk clip files, a path copies that clip; `seeds` overrides the
    seeds (1000 + the clip's index)."""
    os.makedirs(os.path.join(directory, "clips"))
    write(os.path.join(directory, "meta.json"), json.dumps({
        "label": label, "model_id": "ltx", "started_at": 1000.0, "started": "2026-12-22 07:00:00", "clips": len(walls),
        "engine_at_start": {"state": "ready", "argv": ["python", "main.py", "--reserve-vram", "4"] +
                            (["--disable-pinned-memory"] if label == "new" else []), "env": {"A": "1"}},
        "end": {"reason": "done", "code": 0, "message": "%d clips done" % len(walls)},
        "sampler": {"samples": 10, "rollups": 10, "smaps": 2, "cpu_percent": 0.4}}))
    samples, clips, t = [], [], 0.0
    for index, wall in enumerate(walls):
        number = index + 1
        rss = (30 << 20) + number * growth_kib
        for step in range(3):
            samples.append({"t": t + step, "clip": number, "proc": {"VmRSS": rss, "RssAnon": rss // 3, "RssFile": rss // 2,
                                                                     "RssShmem": 0, "VmLck": 1024, "VmSwap": 0},
                            "cgroup": {"current": rss + 1024}, "meminfo": {"MemAvailable": 20 << 20, "SwapTotal": 8 << 20,
                                                                           "SwapFree": 7 << 20}, "gpu": {"gtt_used": 1 << 20}})
        mem = soak.mem_view(samples[-1])
        clip = {"clip": number, "prompt": index % 2 + 1, "seed": seeds[index] if seeds else 1000 + index, "image": None,
                "state": "done",
                "wall_s": wall, "started_t": t, "phases": {"engine": 60.0 if number == 1 else 0.0, "dit1": wall / 2,
                                                            "dit2": wall / 4},
                "phase_source": "nodes", "engine_loaded": number == 1, "mem_end": mem, "peak": mem,
                "top_end": [{"name": "model.gguf", "rss": 20 << 20, "anon": 0, "locked": 0, "size": 22 << 20, "maps": 1},
                            {"name": "[anon]", "rss": (10 << 20) + number * growth_kib, "anon": 10 << 20, "locked": 0,
                             "size": 12 << 20, "maps": 900}]}
        if frames is not None:
            clip["frame_md5"] = frames(number)
            clip["audio_md5"] = "a%d" % number
        if files:
            extension = os.path.splitext(files)[1] if isinstance(files, str) else ".mp4"
            clip["file"] = "clips/clip-%02d%s" % (number, extension)
            if isinstance(files, str):
                shutil.copyfile(files, os.path.join(directory, clip["file"]))
            else:
                write(os.path.join(directory, clip["file"]), "junk")
        clips.append(clip)
        t += wall
    write(os.path.join(directory, "samples.jsonl"), "".join(json.dumps(s) + "\n" for s in samples) + '{"broken')
    write(os.path.join(directory, "clips.jsonl"), "".join(json.dumps(c) + "\n" for c in clips))
    write(os.path.join(directory, "events.jsonl"), json.dumps({"time": 1001.0, "event": "end", "reason": "done"}) + "\n")


class SummaryAndCompare(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="media-soak-test-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_summary_of_a_flat_run(self):
        run = os.path.join(self.dir, "flat")
        synthetic_run(run, "old", [300.0, 120.0, 118.0, 121.0, 119.0], growth_kib=100 << 10)
        path = soak.write_summary(run)
        text = read(path)
        self.assertIn("# media-soak: old", text)
        self.assertEqual(len([line for line in text.splitlines() if line.startswith("| 5 |")]), 1)
        lines = text.splitlines()
        header = next(index for index, line in enumerate(lines) if line.startswith("| clip |"))
        self.assertEqual(len({line.count("|") for line in lines[header:header + 3]}), 1, lines[header:header + 3])
        self.assertIn("Memoria anonima del motore: +0.07 GiB dalla clip 3 alla 5: **piatta**", text)
        self.assertIn("fine clip 3 | fine clip 5", text)
        self.assertIn("| [anon] |", text)
        self.assertIn("`python main.py --reserve-vram 4`", text)
        ElementTree.parse(os.path.join(run, "ram.svg"))  # well-formed SVG
        self.assertIn("polyline", read(os.path.join(run, "ram.svg")))

    def test_summary_of_a_growing_run(self):
        run = os.path.join(self.dir, "grow")
        synthetic_run(run, "old", [120.0] * 6, growth_kib=3 << 20)
        text = read(soak.write_summary(run))
        self.assertIn("Memoria anonima del motore: +3.00 GiB dalla clip 3 alla 6: **cresce**", text)
        self.assertIn("| [anon] | 19.00 | 28.00 | +9.00 |", text)  # who holds it: 3 clips of 3 GiB more

    def test_the_verdict_is_on_anonymous_memory_not_on_the_cgroup(self):
        run = os.path.join(self.dir, "charged")
        synthetic_run(run, "old", [120.0] * 5)
        clips = soak.load_jsonl(os.path.join(run, "clips.jsonl"))
        for clip in clips:  # page cache read again after an eviction is charged to the engine's cgroup: no leak
            clip["mem_end"]["cg_current"] += clip["clip"] * (3 << 20)
        clips.append({"clip": 6, "state": "failed", "mem_end": {"avail": 20 << 20}})  # the engine was gone at its end
        write(os.path.join(run, "clips.jsonl"), "".join(json.dumps(c) + "\n" for c in clips))
        text = read(soak.write_summary(run))
        self.assertIn("**piatta**", text)
        self.assertNotIn("**cresce**", text)
        self.assertIn("L'ultima clip con la memoria del motore è la 5", text)
        self.assertIn("| cgroup memory.current |", text)

    def test_summary_of_a_short_run(self):
        run = os.path.join(self.dir, "short")
        synthetic_run(run, "old", [120.0, 110.0])
        self.assertIn("Servono almeno 4 clip", read(soak.write_summary(run)))

    def test_compare_abba(self):
        same = lambda number: ["f%d-%d" % (number, i) for i in range(3)]
        other = lambda number: ["g%d-%d" % (number, i) for i in range(3)]
        dirs = []
        for name, label, walls, frames in (("a1", "old", [300, 120, 122, 118], same), ("b1", "new", [200, 60, 62, 61], other),
                                           ("b2", "new", [210, 61, 59, 60], other), ("a2", "old", [310, 121, 119, 125], same)):
            dirs.append(os.path.join(self.dir, name, "soak"))  # the bench's layout: prove/<date>-<arm>/soak
            synthetic_run(dirs[-1], label, walls, frames=frames, files=True)
        out = soak.compare(dirs, pictures=False)
        self.assertEqual(out, os.path.join(self.dir, "compare.md"))
        text = read(out)
        self.assertIn("| wall | old | 6 | 120.5 | 118.0 | 125.0 | a2/soak (121.0) |", text)
        self.assertIn("| wall | new | 6 | 60.5 | 59.0 | 62.0 | b1/soak (61.0) |", text)
        self.assertIn("- new: 60.5 s contro 120.5 s, -49.8 %", text)
        self.assertIn("| b1/soak | new | 4/4 | done | `--disable-pinned-memory` |", text)
        self.assertIn("| a1/soak | old | 4/4 | done | – |", text)
        self.assertIn("| a1/soak | 1 | 300.0 | 60.0 |", text)  # the cold starts apart
        self.assertIn("| a1/soak / a2/soak | 4 | 4 | 4 | inf | inf | 1.00000 |", text)  # identical within the old arm
        self.assertIn("| a1/soak / b1/soak | 4 | 0 | 4 | – | – | – |", text)  # differing frames, PSNR left out
        self.assertIn("## Verdetto contro old", text)
        self.assertIn("- Bit a bit: **no**: fotogrammi identici in 0/16, audio identico in 16/16.", text)
        self.assertIn("- Riproducibilità di old (le sue prove tra loro): bit a bit (coppie di clip: 4).", text)
        self.assertIn("- Soglia dei cambi che arrotondano: **non decisa**: PSNR mancante in 16/16", text)
        numbers = soak.load_json(os.path.join(self.dir, "compare.json"))
        self.assertEqual(len(numbers), 6)
        self.assertEqual((numbers[0]["first"], numbers[0]["second_label"], len(numbers[0]["clips"])),
                         ("a1/soak", "new", 4))

    def test_argv_settings_show_swapped_values(self):
        a = soak.argv_settings(["python", "main.py", "--reserve-vram", "4", "--async-offload", "1", "--fast"])
        b = soak.argv_settings(["python", "main.py", "--reserve-vram", "1", "--async-offload", "4", "--fast"])
        self.assertEqual(sorted(a - b), ["--async-offload 1", "--reserve-vram 4"])
        self.assertIn("--fast", a & b)

    def test_frames_equal_when_the_first_clip_is_shorter(self):
        dirs = []
        for name, count in (("short", 10), ("long", 12)):
            dirs.append(os.path.join(self.dir, name))
            synthetic_run(dirs[-1], name, [100.0], frames=lambda number, count=count: ["f%d" % i for i in range(count)],
                          files=True)
        text = read(soak.compare(dirs, pictures=False))
        self.assertIn("| short / long | 1 | 1000 | 10/12 | no |", text)

    def test_clips_with_another_seed_are_not_compared(self):
        dirs = []
        for name, seed in (("a", 1000), ("b", 2000)):
            dirs.append(os.path.join(self.dir, name))
            synthetic_run(dirs[-1], name, [100.0], frames=lambda number: ["f"], files=True, seeds=[seed])
        text = read(soak.compare(dirs, out=os.path.join(self.dir, "new", "c.md"), pictures=False))
        self.assertIn("| a / b | 1 | 1000 | errore: prompt 1 seme 1000 contro prompt 1 seme 2000 |", text)
        self.assertIn("| a / b | 0 | 0 | 0 | – | – | – |", text)
        self.assertIn("- Nessuna coppia di clip confrontabile.", text)

    def verdict(self, within, cross, audio="same") -> str:
        """The verdict of arm new (b1) against old (a1, a2) whose own runs differ by `within` dB of mean PSNR and the
        cross pairs by `cross` (inf: identical frames; None: not measured)."""
        def result(value):
            if value is None:
                return {"clip": 1, "identical": False, "audio": audio}
            if math.isinf(value):
                picture = {"psnr_average": value, "psnr_min": value, "ssim_mean": 1.0, "ssim_min": 1.0}
            else:
                picture = {"psnr_average": value, "psnr_min": value - 5, "psnr_worst": 7, "ssim_mean": 0.999,
                           "ssim_min": 0.99, "ssim_worst": 7, "ssim": [0.99] * 8, "sheet": "s.png"}
            return {"clip": 1, "identical": math.isinf(value), "audio": audio, "picture": picture}
        runs = [{"name": "a1", "label": "old"}, {"name": "b1", "label": "new"}, {"name": "a2", "label": "old"}]
        pairs = [{"first": runs[0], "second": runs[1], "results": [result(cross)]},
                 {"first": runs[0], "second": runs[2], "results": [result(within)]},
                 {"first": runs[1], "second": runs[2], "results": [result(cross)]}]
        return "\n".join(soak._verdicts(runs, pairs))

    def test_verdicts(self):
        inf = math.inf
        text = self.verdict(inf, inf)
        self.assertIn("- Bit a bit: **sì**, fotogrammi e audio identici in tutte.", text)
        self.assertIn("**passa** in 2/2", text)
        self.assertNotIn("guardare", text)
        text = self.verdict(inf, 55.0)
        self.assertIn("- Bit a bit: **no**: fotogrammi identici in 0/2, audio identico in 2/2.", text)
        self.assertIn("- Riproducibilità di old (le sue prove tra loro): bit a bit (coppie di clip: 1).", text)
        self.assertIn("**passa** in 2/2", text)
        self.assertIn("- PSNR medio più basso 55.00 dB (a1 / b1, clip 1); fotogramma peggiore 50.00 dB (a1 / b1, "
                      "clip 1, fotogramma 7: [foglio](s.png)); SSIM medio più basso 0.99900 (a1 / b1, clip 1).", text)
        self.assertIn("- Prima di adottare: guardare i fogli dei fotogrammi peggiori (sotto).", text)
        self.assertIn("**non passa** in 2/2: clip affiancate per il proprietario", self.verdict(inf, 48.0))
        # the old arm is not reproducible: the bar is its own PSNR on that seed
        text = self.verdict(45.0, 46.0)
        self.assertIn("**non** bit a bit: fotogrammi identici in 0/1, PSNR medio min 45.00 dB; il bit a bit di un "
                      "cambio esatto non si dimostra sui clip", text)
        self.assertIn("**passa** in 2/2", text)
        self.assertIn("**non passa** in 2/2", self.verdict(45.0, 44.0))
        self.assertIn("**non decisa**: PSNR mancante in 2/2", self.verdict(inf, None))
        text = self.verdict(inf, 60.0, audio={"samples": 10, "differing": 3, "max_abs": 0.002, "snr_db": 40.0})
        self.assertIn("- Bit a bit: **no**: fotogrammi identici in 0/2, audio identico in 0/2.", text)
        self.assertIn("- Audio diverso; il peggiore: max \\|Δ\\| 0.002, SNR 40.00 dB, 3/10 campioni (a1 / b1, clip 1).",
                      text)
        self.assertEqual(soak._verdicts([{"name": "a1", "label": "old"}], []), [])

    def test_compare_measures_swap_from_the_run_start(self):
        run = os.path.join(self.dir, "swap")
        synthetic_run(run, "old", [100.0, 100.0])
        meta = soak.load_json(os.path.join(run, "meta.json"))
        meta["sampler"]["swap_start_kib"] = 0  # none at the start; 1 GiB from clip 1 on (synthetic_run)
        write(os.path.join(run, "meta.json"), json.dumps(meta))
        self.assertIn("| swap | – | 30.00 | – | – | 1.00 | 20.00 |", read(soak.compare([run], pictures=False)))

    def test_run_names(self):
        self.assertEqual(soak.run_names(["/p/a", "/p/b"]), ["a", "b"])
        self.assertEqual(soak.run_names(["/p/x-a/soak", "/p/x-b/soak"]), ["x-a/soak", "x-b/soak"])
        self.assertEqual(soak.run_names(["/p/x/soak", "/q/x/soak"]), ["1:x/soak", "2:x/soak"])

    def test_compare_refuses_a_directory_without_a_run(self):
        with self.assertRaises(soak.SetupError):
            soak.compare([self.dir])


def make_clip(path: str, variant: int = 0) -> None:
    """A real 6-frame H.264 + AAC clip (64x48); variant 1 has a red square in its corner."""
    box = [] if variant == 0 else ["-vf", "drawbox=x=0:y=0:w=8:h=8:color=red@1:t=fill"]
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=24:duration=0.25", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.25",
                    *box, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path],
                   check=True, capture_output=True, timeout=60)


@unittest.skipUnless(FFMPEG, "ffmpeg is not installed")
class Ffmpeg(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="media-soak-test-")
        cls.a, cls.b = os.path.join(cls.dir, "a.mp4"), os.path.join(cls.dir, "b.mp4")
        make_clip(cls.a)
        make_clip(cls.b, 1)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    def test_checksums_and_psnr(self):
        frames = soak.frame_md5(self.a)
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames, soak.frame_md5(self.a))
        self.assertNotEqual(frames, soak.frame_md5(self.b))
        self.assertEqual(len(soak.audio_md5(self.a)), 32)
        self.assertEqual(soak.audio_md5(self.a), soak.audio_md5(self.b))
        same = soak.picture_difference(self.a, self.a)
        self.assertEqual((same["psnr_average"], same["psnr_min"], same["ssim_min"]), (float("inf"), float("inf"), 1.0))
        value = soak.picture_difference(self.a, self.b)
        self.assertLess(value["psnr_min"], value["psnr_average"])
        self.assertTrue(10 < value["psnr_average"] < 60)
        self.assertTrue(0 < value["ssim_min"] <= value["ssim_mean"] < 1)

    def test_last_frame_and_image(self):
        data = soak.last_frame_jpeg(self.a)
        self.assertTrue(data.startswith(b"\xff\xd8\xff"))
        with self.assertRaises(RuntimeError):
            soak.last_frame_jpeg(self.a, limit=100)
        png = os.path.join(self.dir, "x.png")
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=640x480",
                        "-vf", "noise=alls=40:allf=t+u", "-frames:v", "1", png], check=True, capture_output=True, timeout=60)
        as_png = soak.image_data_url(png)
        self.assertTrue(as_png.startswith("data:image/png;base64,"))
        as_jpeg = soak.image_data_url(png, limit=len(as_png) - 1)  # too large as a PNG: re-encoded
        self.assertTrue(as_jpeg.startswith("data:image/jpeg;base64,"))
        self.assertLess(len(as_jpeg), len(as_png))
        junk = os.path.join(self.dir, "junk.mp4")
        write(junk, "not a video")
        with self.assertRaises(RuntimeError):
            soak.last_frame_jpeg(junk)


def make_lossless_clip(path: str, box: bool = False, volume: float = 1.0, rate: int = 44100) -> None:
    """A 6-frame lossless H.264 clip (64x48) with 32-bit float PCM audio in Matroska, decoded exactly as made: `box`
    paints a red 8x8 square in frame 3 only, `volume` scales the audio exactly (float samples)."""
    draw = ["-vf", "drawbox=x=0:y=0:w=8:h=8:color=red@1:t=fill:enable=eq(n\\,3)"] if box else []
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=24:duration=0.25", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=0.25:sample_rate=%d" % rate, *draw,
                    "-af", "aformat=sample_fmts=flt,volume=%g:precision=float" % volume, "-c:v", "libx264", "-qp", "0",
                    "-pix_fmt", "yuv420p", "-c:a", "pcm_f32le", path],
                   check=True, capture_output=True, timeout=60)


def rgb_frame(path: str) -> tuple:
    """(width, height, rgb24 bytes) of a picture's first frame."""
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "json", path],
                           check=True, capture_output=True, timeout=60)
    stream = json.loads(probe.stdout)["streams"][0]
    done = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-frames:v", "1", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], check=True, capture_output=True, timeout=60)
    return stream["width"], stream["height"], done.stdout


@unittest.skipUnless(FFMPEG, "ffmpeg is not installed")
class PictureCompare(unittest.TestCase):
    """compare's pictures and sound on real tiny clips: one frame perturbed, the audio at half volume."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="media-soak-test-")
        cls.ref, cls.box, cls.other = (os.path.join(cls.dir, name) for name in ("ref.mkv", "box.mkv", "other.mkv"))
        make_lossless_clip(cls.ref)
        make_lossless_clip(cls.box, box=True, volume=0.5)
        make_lossless_clip(cls.other, rate=22050)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, True)

    def test_per_frame_psnr_and_ssim_find_the_perturbed_frame(self):
        equal = sum(x == y for x, y in zip(soak.frame_md5(self.ref), soak.frame_md5(self.box)))
        self.assertEqual(equal, 5)  # lossless: only frame 3 differs
        value = soak.picture_difference(self.ref, self.box)
        self.assertEqual(value["frames"], 6)
        self.assertEqual((value["psnr_worst"], value["ssim_worst"]), (3, 3))
        self.assertEqual([index for index, db in enumerate(value["psnr"]) if not math.isinf(db)], [3])
        self.assertEqual([index for index, ssim in enumerate(value["ssim"]) if ssim != 1.0], [3])
        self.assertEqual(value["psnr_min"], value["psnr"][3])
        self.assertTrue(10 < value["psnr_min"] < value["psnr_average"] < 60, value)
        self.assertAlmostEqual(value["ssim_mean"], sum(value["ssim"]) / 6)

    def test_audio_difference(self):
        self.assertNotEqual(soak.audio_md5(self.ref), soak.audio_md5(self.box))
        channels, rate, samples = soak.audio_pcm(self.ref)
        self.assertEqual((channels, rate, len(samples)), (1, 44100, 11025))
        value = soak.audio_difference(self.ref, self.box)  # half the volume: the difference is half the signal
        self.assertAlmostEqual(value["snr_db"], 20 * math.log10(2), places=3)
        self.assertAlmostEqual(value["max_abs"], max(abs(x) for x in samples) / 2, places=6)
        self.assertEqual((value["samples"], value["differing"]), (11025, sum(1 for x in samples if x)))
        self.assertNotIn("lengths", value)
        self.assertEqual(soak.audio_difference(self.ref, self.ref)["snr_db"], math.inf)
        with self.assertRaisesRegex(RuntimeError, "1 ch 44100 Hz against 1 ch 22050 Hz"):
            soak.audio_difference(self.ref, self.other)

    def test_the_worst_frame_sheet(self):
        sheet = os.path.join(self.dir, "sheet.png")
        soak.frame_sheet(self.ref, self.box, 3, sheet)
        width, height, rgb = rgb_frame(sheet)
        self.assertEqual((width, height), (3 * 64, 48))

        def pixel(x, y):
            return rgb[3 * (y * width + x):3 * (y * width + x) + 3]
        red = pixel(64 + 2, 2)  # the middle clip's red square
        self.assertTrue(red[0] > 200 and red[1] < 60 and red[2] < 60, red)
        self.assertNotEqual(pixel(2, 2), pixel(64 + 2, 2))
        self.assertGreater(max(pixel(128 + 2, 2)), 100)  # the difference, amplified
        far = [pixel(x, y) for x in range(128 + 16, 192) for y in range(48)] + \
              [pixel(x, y) for x in range(128, 192) for y in range(16, 48)]
        self.assertEqual(set(far), {b"\0\0\0"})  # black where the clips are the same
        self.assertEqual([pixel(x, y) for x in range(16, 64) for y in range(48)],
                         [pixel(64 + x, y) for x in range(16, 64) for y in range(48)])
        with self.assertRaises(RuntimeError):
            soak.frame_sheet(self.ref, self.box, 40, os.path.join(self.dir, "none.png"))  # no frame 40

    def test_compare_abba_with_pictures(self):
        dirs = []
        for name, label, clip in (("a1", "old", self.ref), ("b1", "new", self.box), ("b2", "new", self.box),
                                  ("a2", "old", self.ref)):
            dirs.append(os.path.join(self.dir, "abba", name))
            synthetic_run(dirs[-1], label, [100.0], files=clip)
        text = read(soak.compare(dirs))
        out = os.path.join(self.dir, "abba")
        self.assertIn("| a1 / a2 | 1 | 1 | 1 | inf | inf | 1.00000 |", text)
        row = next(line for line in text.splitlines() if line.startswith("| a1 / b1 | 1 | 1000 |"))
        self.assertTrue(row.startswith("| a1 / b1 | 1 | 1000 | 5/6 | no | "), row)
        self.assertIn(" (3) |", row)
        self.assertIn("SNR 6.02 dB, ", row)
        self.assertIn("[png](compare-a1-b1-clip01.png)", row)
        sheets = sorted(name for name in os.listdir(out) if name.endswith(".png"))
        self.assertEqual(sheets, ["compare-a1-b1-clip01.png", "compare-a1-b2-clip01.png", "compare-b1-a2-clip01.png",
                                  "compare-b2-a2-clip01.png"])  # none for the identical pairs
        self.assertEqual(rgb_frame(os.path.join(out, sheets[0]))[:2], (192, 48))
        self.assertIn("![a1 / b1, clip 1](compare-a1-b1-clip01.png)", text)
        self.assertIn("- Bit a bit: **no**: fotogrammi identici in 0/4, audio identico in 0/4.", text)
        self.assertIn("- Riproducibilità di old (le sue prove tra loro): bit a bit (coppie di clip: 1).", text)
        self.assertIn("- Soglia dei cambi che arrotondano: **non passa** in 4/4", text)
        self.assertIn("fotogramma 3: [foglio](compare-a1-b1-clip01.png)", text)
        numbers = soak.load_json(os.path.join(out, "compare.json"))
        first = next(pair for pair in numbers if (pair["first"], pair["second"]) == ("a1", "b1"))["clips"][0]
        self.assertEqual(len(first["picture"]["psnr"]), 6)
        self.assertEqual(first["picture"]["psnr"][0], math.inf)
        self.assertAlmostEqual(first["audio"]["snr_db"], 6.0206, places=3)
        checksums = read(soak.compare(dirs, out=os.path.join(out, "sums.md"), pictures=False))
        self.assertIn("| a1 / b1 | 1 | 1000 | 5/6 | no | – | – | – | – | diverso | – |", checksums)
        self.assertFalse([name for name in os.listdir(out) if name.startswith("sums-")])


# ---------------------------------------------------------------- whole runs against a fake launcher

ENGINE = """
import mmap, sys, time
with open(sys.argv[1], 'rb') as stream:
    weights = mmap.mmap(stream.fileno(), 0, prot=mmap.PROT_READ)
touched = sum(weights[i] for i in range(0, len(weights), 4096))
anon = bytearray(8 << 20)
for i in range(0, len(anon), 4096):
    anon[i] = 1
print('ready', flush=True)
time.sleep(600)
"""


class Cancelled(Exception):
    pass


class FakeLauncher:
    """The launcher's media API as mediajobs.py and the queue answer it, with jobs that walk through the stages in a
    fraction of a second. `behaviour` maps a job's number (1-based, in submit order) to "hang" (stays at one step),
    "deaf" (hangs and ignores cancels), "engine_stopped" (fails as when the engine died), "stuck" (waits for a card that
    does not answer) or "slow" (`slow_s` per stage)."""

    REFERENCES = ["subject"] * 5 + ["first", "keyframe:0.5", "last"]

    def __init__(self, engine_pid: int, *, nodes=True, key=None, behaviour=None, clips=(b"clip",),
                 step_s=0.02, slow_s=0.5):
        self.engine = {"state": "ready", "engine": "comfyui", "model_id": "ltx", "pid": engine_pid, "port": None,
                       "started_at": time.time(), "argv": ["python", "main.py", "--reserve-vram", "4"],
                       "env": {"MALLOC_ARENA_MAX": "2"}}
        self.nodes, self.key = nodes, key
        self.behaviour = behaviour or {}
        self.clips, self.step_s, self.slow_s = clips, step_s, slow_s
        self.jobs, self.order, self.files = {}, [], {}
        self.received, self.cancels, self.stops, self.unauthorized = [], [], 0, 0
        self.sluggish = False  # job polls and cancels answer only after 20 s, once a job runs
        self.outlives = False  # the engine outlives its stop: `stuck`
        self.log_file = None  # the engine's log the status names, where jobs write ComfyUI's lines
        self.lock = threading.Lock()
        self.server = None
        for port in range(ports.port_base("other") + 150, ports.port_base("other") + 200):
            with contextlib.suppress(OSError):
                self.server = ThreadingHTTPServer(("127.0.0.1", port), self.handler())
                break
        self.server.daemon_threads = True
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # ------------------------------------------------------------ jobs

    def view(self, job):
        with self.lock:
            out = json.loads(json.dumps(job))
        out["elapsed_s"] = round((out["finished_at"] or time.time()) - out["created_at"], 1)
        return out

    def submit(self, model_id, params):
        with self.lock:
            number = len(self.order) + 1
            job = {"id": "%016x" % (0xabc000 + number), "state": "loading", "kind": "video", "model_id": model_id,
                   "family": "ltx25", "params": {k: v for k, v in params.items() if k != "reference_images"},
                   "stage": None, "step": None, "steps": None, "message": None, "error": None,
                   "created_at": time.time(), "finished_at": None, "item": None, "timeline": [{"stage": "start", "t": 0.0}]}
            self.jobs[job["id"]] = job
            self.order.append(job["id"])
            self.received.append(params)
        threading.Thread(target=self.run, args=(job, number, params), daemon=True).start()
        return job

    STAGE_NODES = {"encode": ("6", "CLIPTextEncode"), "decode": ("24", "VAEDecodeTiled"),
                   "audio": ("25", "LTXVAudioVAEDecode"), "save": ("27", "SaveVideo")}

    LOG_LINES = {"encode": ["got prompt", "Requested to load LTXAVTEModel_",
                            "loaded completely; 14000.00 MB usable, 13893.00 MB loaded, full load: True"],
                 "decode": ["Unloaded partially: 9000.00 MB freed, 0.00 MB remains loaded, 0.00 MB buffer reserved"]}

    def log(self, *lines):
        if self.log_file:
            with open(self.log_file, "a") as stream:
                stream.write("".join(line + "\n" for line in lines))

    def update(self, job, **changes):
        with self.lock:
            if job["state"] == "cancelled":
                raise Cancelled()
            self.log(*self.LOG_LINES.get(changes.get("stage"), []))
            record_stage(job, changes, time.time())
            node = self.STAGE_NODES.get(changes.get("stage"))
            if changes.get("stage") == "sample" and changes.get("step") == 1:
                node = ("16", "SamplerCustomAdvanced") if changes.get("steps") == 3 else ("22", "SamplerCustomAdvanced")
            nodes = job.setdefault("nodes", [])
            if self.nodes and node and not (nodes and nodes[-1]["node"] == node[0] and nodes[-1]["s"] is None):
                if nodes and nodes[-1]["s"] is None:  # the node that ran ends as the next one starts
                    nodes[-1]["s"] = round(time.time() - job["node_since"], 2)
                nodes.append({"node": node[0], "class": node[1], "s": None})
                job["node_since"] = time.time()
            job.update(changes)

    def run(self, job, number, params):
        mode = self.behaviour.get(number, "ok")
        pause = self.slow_s if mode == "slow" else self.step_s
        try:
            time.sleep(pause)
            if mode == "stuck":  # nothing is started beside the engine that hangs: the queue tries the job again until the PC is restarted
                with self.lock:
                    self.engine.update(state="stuck", error=CARD_STUCK)
                while True:
                    self.update(job, state="waiting")
                    time.sleep(0.05)
            if mode == "loadhang":
                self.update(job, state="running", stage="sample")
            else:
                self.update(job, state="running", stage="encode")
                time.sleep(pause)
            for step in range(1, 4):
                self.update(job, state="running", stage="sample", step=step, steps=3)
                time.sleep(pause)
            if mode == "loadhang":
                self.log("got prompt", "\x1b[32m[INFO]\x1b[0m Requested to load LTXAV")
                while True:
                    self.update(job)
                    time.sleep(0.05)
            if mode in ("hang", "deaf"):
                with self.lock:  # a fixed list, for the tests that read the node that ran
                    job["nodes"] = [{"node": "6", "class": "CLIPTextEncode", "s": 0.1},
                                    {"node": "16", "class": "SamplerCustomAdvanced", "s": None}]
                while True:
                    self.update(job)
                    time.sleep(0.05)
            if mode in ("engine_stopped", "oom"):
                with self.lock:
                    job.update(state="failed", error="the engine stopped while generating", message="engine_stopped",
                               finished_at=time.time())
                    self.engine.update(state="failed", pid=None, exit={"code": None, "signal": "SIGKILL",
                                                                       "oom_kill": 1 if mode == "oom" else 0, "at": time.time()})
                return
            for step in range(1, 3):
                self.update(job, state="running", stage="sample", step=step, steps=2)
                time.sleep(pause)
            for stage in ("decode", "audio", "save"):
                self.update(job, state="saving" if stage == "save" else "running", stage=stage, step=None, steps=None)
                time.sleep(pause)
            name = job["id"] + ".mp4"
            self.files[name] = self.clips[params["seed"] % len(self.clips)]
            timings = {"total_s": 1.0, "load_s": 0.1 if number == 1 else 0.0, "generate_s": 0.9}
            if self.nodes:
                timings["nodes"] = [{"node": "6", "class": "CLIPTextEncode", "s": 0.1},
                                    {"node": "16", "class": "SamplerCustomAdvanced", "s": 0.4},
                                    {"node": "18", "class": "LTXVLatentUpsampler", "s": 0.05},
                                    {"node": "22", "class": "SamplerCustomAdvanced", "s": 0.2},
                                    {"node": "24", "class": "VAEDecodeTiled", "s": 0.1}]
            item = {"id": job["id"], "file": name, "timings": timings, "engine_loaded": number == 1,
                    "peak_vram_mib": 20000, "idle_vram_mib": 1000}
            with self.lock:
                if job["state"] != "cancelled":
                    job.update(state="done", stage=None, item=item, finished_at=time.time())
                    self.log("Prompt executed in 0.30 seconds")
        except Cancelled:
            pass

    def cancel(self, body):
        if self.sluggish:
            time.sleep(20)
        with self.lock:
            self.cancels.append(body)
            for number, job in enumerate(self.jobs[job_id] for job_id in self.order):
                if self.behaviour.get(number + 1) == "deaf":
                    continue
                if job["state"] not in ("done", "failed", "cancelled") and body.get("id") in (None, job["id"]):
                    job.update(state="cancelled", message="cancelled", error="stopped", finished_at=time.time())

    # ------------------------------------------------------------ HTTP

    def handler(self):
        launcher = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def reply(self, status, payload, raw=None):
                body = raw if raw is not None else json.dumps(payload).encode()
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):  # a client that gave up waiting
                    self.send_response(status)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def authorized(self):
                if launcher.key and self.headers.get("Authorization") != "Bearer " + launcher.key:
                    launcher.unauthorized += 1
                    self.reply(401, {"error": {"code": "unauthorized", "message": "missing or invalid API key"}})
                    return False
                return True

            def do_GET(self):
                if not self.authorized():
                    return
                path = urllib.parse.urlsplit(self.path).path
                if path == "/api/status":
                    with launcher.lock:
                        self.reply(200, {"version": "test", "engine": dict(launcher.engine, log_file=launcher.log_file)})
                elif path == "/api/models":
                    self.reply(200, {"models": [
                        {"id": "ltx", "name": "LTX test", "path": "/m/ltx.gguf", "media": {
                            "kind": "video", "family": "ltx25", "engine": "comfyui",
                            "settings": {"references": FakeLauncher.REFERENCES}}},
                        {"id": "chat", "name": "chat", "media": None}]})
                elif path == "/api/media/jobs":
                    job = launcher.jobs[launcher.order[-1]] if launcher.order else None
                    self.reply(200, {"job": launcher.view(job) if job else None, "queue": []})
                elif path.startswith("/api/media/jobs/"):
                    job = launcher.jobs.get(path.rsplit("/", 1)[1])
                    if launcher.sluggish and job and job["state"] == "running":
                        time.sleep(20)
                    if job is None:
                        self.reply(404, {"error": {"code": "not_found", "message": "no such job"}})
                    else:
                        self.reply(200, {"job": launcher.view(job)})
                elif path.startswith("/api/media/files/"):
                    body = launcher.files.get(path.rsplit("/", 1)[1])
                    self.reply(200, None, body) if body else self.reply(404, {"error": {"code": "not_found"}})
                else:
                    self.reply(404, {"error": {"code": "not_found", "message": "no such endpoint"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if not self.authorized():
                    return
                if self.path == "/api/media/jobs":
                    if body.get("model_id") != "ltx":
                        self.reply(404, {"error": {"code": "unknown_model", "message": "no"}})
                        return
                    self.reply(202, {"job": launcher.view(launcher.submit(body["model_id"], body["params"]))})
                elif self.path == "/api/media/jobs/cancel":
                    launcher.cancel(body)
                    self.reply(200, {"job": None})
                elif self.path == "/api/engine/stop":
                    with launcher.lock:
                        launcher.stops += 1
                        launcher.engine.update({"state": "stuck", "error": CARD_STUCK} if launcher.outlives else {"state": "stopped", "pid": None})
                    self.reply(202, {"state": "stopping"})
                else:
                    self.reply(404, {"error": {"code": "not_found", "message": "no such endpoint"}})

        return Handler


class Runs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = tempfile.mkdtemp(prefix="media-soak-test-")
        cls.clips = (b"clip zero", b"clip one")
        if FFMPEG:
            names = []
            for variant in (0, 1):
                names.append(os.path.join(cls.shared, "v%d.mp4" % variant))
                make_clip(names[-1], variant)
            cls.clips = tuple(read(name, "rb") for name in names)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.shared, True)

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="media-soak-test-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        weights = os.path.join(self.dir, "ltx-test.gguf")
        with open(weights, "wb") as stream:
            stream.write(os.urandom(2 << 20))
        self.engine = subprocess.Popen([sys.executable, "-c", ENGINE, weights], stdout=subprocess.PIPE, text=True)
        self.addCleanup(self._stop_engine)
        self.assertEqual(self.engine.stdout.readline().strip(), "ready")
        self.prompts = os.path.join(self.dir, "prompts.json")
        write(self.prompts, json.dumps([{"prompt": "a lighthouse at night", "seed": 10, "frames": 49},
                                        {"prompt": "the same lighthouse at dawn", "seed": 11, "image": "first-frame-of:-1"},
                                        {"prompt": "a harbour", "seed": 12, "sound": 0}]))

    def _stop_engine(self):
        if self.engine.poll() is None:
            self.engine.kill()
        self.engine.wait(timeout=10)
        self.engine.stdout.close()

    def launcher(self, **kwargs):
        kwargs.setdefault("clips", self.clips)
        fake = FakeLauncher(self.engine.pid, **kwargs)
        self.addCleanup(fake.close)
        return fake

    def soak_run(self, fake, *extra, clips=3, out="run", prompts=None, key_file=None, timeout=60, wait=True):
        argv = [sys.executable, SCRIPT, "run", "--launcher", fake.url, "--model", "ltx", "--prompts", prompts or self.prompts,
                "--clips", str(clips), "--out", os.path.join(self.dir, out), "--label", "test", "--interval", "0.2",
                "--poll", "0.05", "--smaps-every", "0.3", "--gpu-pci", NO_GPU, "--min-available-gib", "0",
                "--max-swap-growth-gib", "1000", "--launcher-grace-s", "2", "--cancel-wait-s", "5",
                "--engine-stop-wait-s", "5", *(["--api-key-file", key_file] if key_file else []), *extra]
        if not wait:
            return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return done

    def records(self, out="run"):
        base = os.path.join(self.dir, out)
        return (soak.load_json(os.path.join(base, "meta.json")), soak.load_jsonl(os.path.join(base, "clips.jsonl")),
                soak.load_jsonl(os.path.join(base, "samples.jsonl")), soak.load_jsonl(os.path.join(base, "smaps.jsonl")),
                soak.load_jsonl(os.path.join(base, "events.jsonl")))

    def test_three_clips(self):
        key = os.path.join(self.dir, "key")
        write(key, "secret\n")
        fake = self.launcher(key="secret")
        fake.log_file = os.path.join(self.dir, "comfyui-ltx.log")
        write(fake.log_file, "=== an earlier engine's lines\nPrompt executed in 1.00 seconds\n")
        # The engine is real and its control group is not: a box shows none, and on a PC systemd gives and takes the
        # memory files of the group that the tests run in while they run.
        sys_root = os.path.join(self.dir, "sys")
        group = soak.Machine().cgroup_path(self.engine.pid) or "/"
        write(os.path.join(sys_root, "fs", "cgroup", group.lstrip("/"), "memory.current"), "%d\n" % (3 << 30))
        args = ("--sys-root", sys_root, *(("--frame-md5",) if FFMPEG else ()))
        done = self.soak_run(fake, *args, key_file=key)
        meta, clips, samples, smaps, events = self.records()
        if FFMPEG:
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual([clip["state"] for clip in clips], ["done"] * 3)
        else:  # the second clip's start frame needs ffmpeg
            self.assertEqual(done.returncode, 10, done.stderr)
            self.assertEqual([clip["state"] for clip in clips], ["done", "skipped", "done"])
        self.assertEqual(fake.unauthorized, 0)
        self.assertEqual(meta["end"]["reason"], "done" if FFMPEG else "clips_failed")
        first = clips[0]
        self.assertEqual((first["clip"], first["prompt"], first["seed"], first["frames"]), (1, 1, 10, 49))
        self.assertEqual(first["phase_source"], "nodes")
        self.assertEqual(first["phases"]["dit1"], 0.4)
        self.assertEqual(first["phases"]["dit2"], 0.2)
        self.assertEqual(first["phases"]["upscale"], 0.05)
        self.assertTrue(first["engine_loaded"])
        self.assertEqual(first["engine_pid_start"], self.engine.pid)
        self.assertFalse(first["engine_restarted"])
        self.assertEqual([entry["stage"] for entry in first["timeline"]][:3], ["start", "encode", "sample"])
        path = os.path.join(self.dir, "run", first["file"])
        self.assertEqual(first["file"], "clips/clip-01.mp4")
        self.assertEqual(soak.sha256_file(path), first["sha256"])
        self.assertGreater(first["mem_end"]["anon"], 8 << 10)  # the engine's 8 MiB bytearray
        self.assertGreaterEqual(first["mem_end"]["file"], 2 << 10)  # and its mapped weights
        self.assertEqual(first["mem_end"]["cg_current"], 3 << 20)
        self.assertIn("rss", first["peak"])
        names = {entry["name"]: entry for entry in first["top_end"]}
        self.assertGreaterEqual(names["ltx-test.gguf"]["rss"], 2048)
        self.assertGreaterEqual(names["[anon]"]["anon"], 8 << 10)
        self.assertEqual(clips[2]["sound"], 0)
        # the start frame of clip 2: the last frame of clip 1 in LTX-2.5's "first" slot, as a JPEG
        if FFMPEG:
            images = fake.received[1]["reference_images"]
            self.assertEqual(images[:5], [None] * 5)
            self.assertTrue(images[5].startswith("data:image/jpeg;base64,"))
            self.assertEqual(len(images), 6)
            self.assertEqual(len(first["frame_md5"]), 6)
            self.assertEqual(len(first["audio_md5"]), 32)
        self.assertNotIn("reference_images", fake.received[0])
        # samples: the engine, its rollup and cgroup, the system; smaps: the breakdown with the mapped .gguf
        with_engine = [s for s in samples if s.get("engine")]
        self.assertTrue(with_engine)
        self.assertEqual(with_engine[0]["engine"]["pid"], self.engine.pid)
        self.assertTrue(any("rollup" in s for s in with_engine))
        self.assertTrue(all("cgroup" in s and "current" in s["cgroup"] for s in with_engine))
        self.assertTrue(all("MemAvailable" in s["meminfo"] for s in samples))
        self.assertFalse(any("gpu" in s for s in samples))
        self.assertEqual({s["clip"] for s in samples if s.get("clip")}, {1, 2, 3} if FFMPEG else {1, 3})
        self.assertEqual(len([r for r in smaps if r["reason"] == "clip_end"]), len([c for c in clips if "mem_end" in c]))
        self.assertTrue(any(entry["name"] == "ltx-test.gguf" for r in smaps for entry in r["top"]))
        self.assertEqual([e["event"] for e in events][0], "start")
        self.assertEqual(events[-1]["event"], "end")
        self.assertLess(meta["sampler"]["cpu_percent"], 25)  # 5 samples a second on a tiny process
        self.assertEqual(meta["sampler"]["status_hz"], 10.0)
        self.assertGreater(meta["sampler"]["status_reads"], 5)
        self.assertLess(meta["sampler"]["status_cpu_percent"], 25)
        status = soak.load_jsonl(os.path.join(self.dir, "run", "status.jsonl"))
        self.assertTrue(any(line["k"] == "d" and line["a"] > 8 << 10 for line in status))
        self.assertTrue(any(line["k"] == "m" for line in status))
        self.assertGreaterEqual(first["peak"]["anon_fast"], first["mem_end"]["anon"] - 1024)
        peaks = soak.load_jsonl(os.path.join(self.dir, "run", "peaks.jsonl"))
        done = [clip["clip"] for clip in clips if clip["state"] == "done"]
        for reason in ("clip_start", "clip_end"):
            self.assertEqual(sorted(r["clip"] for r in peaks if r["reason"] == reason and r["clip"] in done), done)
        self.assertTrue(all(r["hwm_kib"] > 8 << 10 for r in peaks))  # the engine's bytearray, at least
        problems = [e for e in events if e["event"] == "peak_meter_problem"]
        self.assertTrue(problems or all(r["peak_kib"] > 0 for r in peaks), problems)
        self.assertTrue(any(r["reason"] == "node" for r in peaks))
        self.assertTrue({r["class"] for r in peaks if r.get("class")} <= {"CLIPTextEncode", "SamplerCustomAdvanced",
                                                                           "VAEDecodeTiled", "LTXVAudioVAEDecode", "SaveVideo"})
        self.assertIn("## Picchi per nodo", read(os.path.join(self.dir, "run", "summary.md")))
        logged = [e for e in events if e["event"] == "engine_log"]
        kinds = [e["line"].split(" ")[0] for e in logged]  # each clip's model lines, none from before the run
        for kind in ("got", "Requested", "loaded", "Unloaded", "Prompt"):
            self.assertEqual(kinds.count(kind), len(done), logged)
        self.assertEqual({e["clip"] for e in logged}, set(done))
        self.assertTrue(all("a" in e and "hwm_kib" in e for e in logged))
        self.assertEqual(len([r for r in peaks if r["reason"] == "log"]), len(logged))
        self.assertEqual(meta["sampler"]["engine_log_lines"], len(logged))
        self.assertEqual(meta["engine_log_file"], fake.log_file)
        for clip in clips:
            if clip["state"] == "done":
                self.assertEqual([load["model"] for load in clip["model_loads"]], ["LTXAVTEModel_"])
                self.assertEqual(clip["model_load_s"], clip["model_loads"][0]["s"])
        summary = read(os.path.join(self.dir, "run", "summary.md"))
        self.assertIn("| 3 | 3 |", summary)
        ElementTree.parse(os.path.join(self.dir, "run", "ram.svg"))
        self.assertEqual(fake.stops, 0)  # without --stop-engine-at-end the engine stays
        self.assertEqual(meta["engine_running"]["argv"], ["python", "main.py", "--reserve-vram", "4"])
        self.assertIn("`python main.py --reserve-vram 4`", summary)

    def test_a_launcher_without_node_timings(self):
        fake = self.launcher(nodes=False)
        prompts = os.path.join(self.dir, "plain.json")
        write(prompts, json.dumps([{"prompt": "a"}, {"prompt": "b"}]))
        done = self.soak_run(fake, "--stop-engine-at-end", prompts=prompts)
        self.assertEqual(done.returncode, 0, done.stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["done"] * 3)
        self.assertEqual([clip["seed"] for clip in clips], [1000, 1001, 1000])
        self.assertEqual(clips[0]["phase_source"], "timeline")
        self.assertEqual({"engine", "text", "dit1", "dit2", "vae", "audio", "file"} - set(clips[0]["phases"]), set())
        self.assertEqual(fake.stops, 1)
        self.assertIn("engine_stop", [e["event"] for e in events])

    def test_low_memory_aborts_and_stops_the_engine(self):
        fake = self.launcher()
        done = self.soak_run(fake, "--min-available-gib", "100000")
        self.assertEqual(done.returncode, 4, done.stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual(meta["end"]["reason"], "low_memory")
        self.assertIn("MemAvailable", meta["end"]["message"])
        self.assertEqual(fake.stops, 1)
        self.assertIn("safety", [e["event"] for e in events])
        self.assertIn("low_memory", read(os.path.join(self.dir, "run", "summary.md")))

    def test_a_hang_cancels_the_job(self):
        fake = self.launcher(behaviour={2: "hang"})
        done = self.soak_run(fake, "--hang-minutes", "0.01")
        self.assertEqual(done.returncode, 8, done.stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["done", "cancelled"])
        self.assertEqual(clips[1]["running_node"], {"node": "16", "class": "SamplerCustomAdvanced"})
        self.assertEqual(clips[1]["phases"], {"text": 0.1})
        self.assertIn("(nodo 16 SamplerCustomAdvanced)", read(os.path.join(self.dir, "run", "summary.md")))
        self.assertEqual(fake.cancels, [{"id": clips[1]["job_id"]}])
        self.assertEqual(meta["end"]["reason"], "hang")
        self.assertEqual(fake.stops, 1)
        self.assertIn("abort", [e["event"] for e in events])

    def test_the_time_limit_cancels_a_running_clip(self):
        fake = self.launcher(behaviour={1: "slow"}, slow_s=1.0)
        started = time.monotonic()
        done = self.soak_run(fake, "--max-minutes", "0.03", "--stop-engine-at-end")
        self.assertEqual(done.returncode, 3, done.stderr)
        self.assertLess(time.monotonic() - started, 15)
        meta, clips, _, _, _ = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["cancelled"])
        self.assertEqual(meta["end"]["reason"], "time_limit")
        self.assertEqual(len(fake.cancels), 1)
        self.assertEqual(fake.stops, 1)

    def test_the_time_limit_starts_no_clip_that_cannot_finish(self):
        fake = self.launcher(behaviour={1: "slow"}, slow_s=1.0)  # 10 pauses: about 10 s
        done = self.soak_run(fake, "--max-minutes", "0.25")  # 15 s: clip 1 fits even on a loaded machine, a second as slow would not
        self.assertEqual(done.returncode, 3, done.stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["done"])
        self.assertEqual(fake.cancels, [])
        self.assertIn("clip 2 not started", meta["end"]["message"])

    def test_start_if_left_starts_the_next_clip_anyway(self):
        fake = self.launcher(behaviour={1: "slow"}, slow_s=1.8)  # about 18 s: 6 s left, no room for a second clip as slow
        done = self.soak_run(fake, "--max-minutes", "0.4", "--start-if-left", "1", clips=2)  # the fast clip 2 fits the 6 s
        self.assertEqual(done.returncode, 0, done.stderr)
        meta, clips, _, _, _ = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["done", "done"])

    def test_an_engine_that_stops_ends_the_run(self):
        fake = self.launcher(behaviour={2: "engine_stopped"})
        done = self.soak_run(fake)
        self.assertEqual(done.returncode, 7, done.stderr)
        meta, clips, _, _, _ = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["done", "failed"])
        self.assertTrue(clips[1]["engine_lost"])
        self.assertEqual(clips[1]["message"], "engine_stopped")
        self.assertEqual(meta["end"]["reason"], "engine_lost")

    def test_an_oom_kill_of_the_engine_ends_the_run_as_one(self):
        fake = self.launcher(behaviour={2: "oom"})
        done = self.soak_run(fake)
        self.assertEqual(done.returncode, 6, done.stderr)
        meta, clips, _, _, _ = self.records()
        self.assertEqual(meta["end"]["reason"], "oom_kill")
        self.assertIn("OOM killer killed 1 process", meta["end"]["message"])
        self.assertEqual(clips[1]["engine_exit"]["signal"], "SIGKILL")
        self.assertEqual(clips[1]["engine_exit"]["oom_kill"], 1)
        self.assertEqual(fake.stops, 0)  # nothing left to stop

    def test_a_card_that_does_not_answer_ends_the_run_with_the_launchers_sentence(self):
        fake = self.launcher(behaviour={2: "stuck"})
        done = self.soak_run(fake, "--hang-minutes", "0.3", "--keep-going")
        self.assertEqual(done.returncode, 12, done.stderr)
        self.assertIn("media-soak: card_stuck (exit 12): %s; " % CARD_STUCK, done.stderr)
        meta, clips, _, _, _ = self.records()
        self.assertEqual((meta["end"]["reason"], meta["end"]["message"]), ("card_stuck", CARD_STUCK))
        self.assertEqual([clip["state"] for clip in clips], ["done", "cancelled"])
        self.assertEqual(fake.cancels, [{"id": clips[1]["job_id"]}])  # the queue does not keep the clip for after the restart
        self.assertEqual(clips[1]["engine_pid_end"], self.engine.pid)  # it has not ended

    def test_an_engine_that_outlives_its_stop_is_not_one_that_stopped(self):
        fake = self.launcher()
        fake.outlives = True
        done = self.soak_run(fake, "--stop-engine-at-end", clips=1)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("1 clips done; %s; " % CARD_STUCK, done.stderr)
        meta, _, _, _, events = self.records()
        self.assertEqual((meta["end"]["reason"], meta["end"]["message"]), ("done", "1 clips done; " + CARD_STUCK))
        self.assertEqual([event["event"] for event in events if event["event"].startswith("engine_st")], ["engine_stop", "engine_stuck"])

    def test_keep_going_after_the_engine_is_lost(self):
        fake = self.launcher(behaviour={2: "engine_stopped"})
        done = self.soak_run(fake, "--keep-going")
        self.assertEqual(done.returncode, 10, done.stderr)
        meta, clips, _, _, _ = self.records()
        self.assertEqual([clip["state"] for clip in clips], ["done", "failed", "done"])
        self.assertEqual(meta["end"]["reason"], "clips_failed")

    def test_a_stalled_model_load_ends_the_run(self):
        fake = self.launcher(behaviour={1: "loadhang"})
        fake.log_file = os.path.join(self.dir, "comfyui-ltx.log")
        write(fake.log_file, "")
        sys_root = os.path.join(self.dir, "sys")  # only a card, whose VRAM does not move; no cgroup readings
        device = os.path.join(sys_root, "devices", "pci0000:00", "0000:03:00.0")
        write(os.path.join(device, "mem_info_vram_used"), "%d\n" % (5 << 30))
        os.makedirs(os.path.join(sys_root, "class", "drm", "card1"))
        os.symlink(device, os.path.join(sys_root, "class", "drm", "card1", "device"))
        done = self.soak_run(fake, "--sys-root", sys_root, "--gpu-pci", "0000:03:00.0", "--slow-load-seconds", "3",
                             "--slow-load-flat-seconds", "3", "--hang-minutes", "0.5")  # VRAM read once a second
        self.assertEqual(done.returncode, 11, done.stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual(meta["end"]["reason"], "slow_load")
        self.assertEqual(clips[0]["state"], "cancelled")
        self.assertEqual(fake.stops, 1)
        event = next(e for e in events if e["event"] == "slow_load")
        self.assertEqual((event["model"], event["vram_now_kib"], event["mbps"]), ("LTXAV", 5 << 20, 0.0))
        self.assertTrue(event["threads"])  # the engine's threads, each with its state and CPU

    def test_sigterm_cancels_and_ends(self):
        fake = self.launcher(behaviour={1: "hang"})
        process = self.soak_run(fake, wait=False)
        self.assertTrue(_wait(lambda: fake.order, 15))
        time.sleep(0.3)
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 130, stderr)
        meta, clips, _, _, _ = self.records()
        self.assertEqual(meta["end"]["reason"], "signal")
        self.assertEqual(clips[0]["state"], "cancelled")
        self.assertEqual(len(fake.cancels), 1)
        self.assertEqual(fake.stops, 0)

    def test_sigterm_ends_within_ten_seconds_when_the_cancel_hangs(self):
        fake = self.launcher(behaviour={1: "deaf"})
        process = self.soak_run(fake, "--stop-engine-at-end", "--cancel-wait-s", "60", "--engine-stop-wait-s", "60",
                                wait=False)
        self.assertTrue(_wait(lambda: fake.order, 15))
        time.sleep(0.3)
        sent = time.monotonic()
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=30)
        self.assertLess(time.monotonic() - sent, 10)
        self.assertEqual(process.returncode, 130, stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual(meta["end"]["reason"], "signal")
        self.assertEqual(clips[0]["state"], "unfinished")
        self.assertIn("cancel_timeout", [e["event"] for e in events])
        self.assertEqual(fake.stops, 1)

    def test_sigterm_ends_within_ten_seconds_with_a_launcher_that_answers_slowly(self):
        fake = self.launcher(behaviour={1: "hang"})
        fake.sluggish = True
        process = self.soak_run(fake, wait=False)
        self.assertTrue(_wait(lambda: fake.order and fake.jobs[fake.order[0]]["state"] == "running", 15))
        time.sleep(1.0)  # the tool is now waiting for a 20 s answer to its poll
        sent = time.monotonic()
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=60)
        self.assertLess(time.monotonic() - sent, 10, stderr)
        self.assertEqual(process.returncode, 130, stderr)
        meta, clips, _, _, events = self.records()
        self.assertEqual(meta["end"]["reason"], "signal")
        self.assertNotIn("provisional", meta["end"])  # the final end replaced the provisional one
        self.assertEqual(len(clips), 1)

    def test_subject_images_go_in_the_subject_slots(self):
        fake = self.launcher()
        robot, owl = os.path.join(self.dir, "robot.png"), os.path.join(self.dir, "owl.png")
        with open(robot, "wb") as stream:
            stream.write(b"\x89PNG\r\n\x1a\nrobot")
        with open(owl, "wb") as stream:
            stream.write(b"\x89PNG\r\n\x1a\nowl")
        prompts = os.path.join(self.dir, "subjects.json")
        write(prompts, json.dumps([{"prompt": "Image 1 waves", "seed": 21, "subjects": ["robot.png"]},
                                   {"prompt": "Image 1 beside Image 2", "seed": 22, "subjects": ["robot.png", "owl.png"]}]))
        done = self.soak_run(fake, prompts=prompts, clips=2)
        self.assertEqual(done.returncode, 0, done.stderr)
        _, clips, _, _, events = self.records()
        url = {name: "data:image/png;base64," + base64.b64encode(data).decode("ascii")
               for name, data in (("robot", b"\x89PNG\r\n\x1a\nrobot"), ("owl", b"\x89PNG\r\n\x1a\nowl"))}
        self.assertEqual(fake.received[0]["reference_images"], [url["robot"]])
        self.assertEqual(fake.received[1]["reference_images"], [url["robot"], url["owl"]])
        self.assertEqual([clip["subjects"] for clip in clips], [["robot.png"], ["robot.png", "owl.png"]])
        self.assertEqual([e["subjects"] for e in events if e["event"] == "clip_start"], [["robot.png"], ["robot.png", "owl.png"]])

    def test_more_subject_images_than_the_model_has_slots(self):
        fake = self.launcher()
        write(os.path.join(self.dir, "robot.png"), "x")
        prompts = os.path.join(self.dir, "subjects.json")
        write(prompts, json.dumps([{"prompt": "six", "subjects": ["robot.png"] * 6}]))
        done = self.soak_run(fake, prompts=prompts, clips=1)
        self.assertEqual(done.returncode, 1)
        self.assertIn("has 5 subject slots", done.stderr)
        self.assertEqual(fake.order, [])

    def test_setup_errors(self):
        fake = self.launcher()
        done = self.soak_run(fake, "--model", "nope")
        self.assertEqual(done.returncode, 1)
        self.assertIn("no registered model 'nope'", done.stderr)
        os.makedirs(os.path.join(self.dir, "full"))
        write(os.path.join(self.dir, "full", "x"), "")
        done = self.soak_run(fake, out="full")
        self.assertEqual(done.returncode, 1)
        self.assertIn("is not empty", done.stderr)
        key = os.path.join(self.dir, "wrong")
        write(key, "wrong")
        fake.key = "secret"
        done = self.soak_run(fake, key_file=key, out="other")
        self.assertEqual(done.returncode, 1)
        self.assertIn("401", done.stderr)
        self.assertEqual(fake.order, [])

    def test_summary_and_compare_commands(self):
        fake = self.launcher()
        prompts = os.path.join(self.dir, "plain.json")
        write(prompts, json.dumps([{"prompt": "a"}]))
        for out in ("a1", "b1"):
            self.assertEqual(self.soak_run(fake, prompts=prompts, clips=2, out=out).returncode, 0)
        os.unlink(os.path.join(self.dir, "a1", "summary.md"))
        done = subprocess.run([sys.executable, SCRIPT, "summary", os.path.join(self.dir, "a1")], capture_output=True,
                              text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(os.path.isfile(os.path.join(self.dir, "a1", "summary.md")))
        done = subprocess.run([sys.executable, SCRIPT, "compare", os.path.join(self.dir, "a1"), os.path.join(self.dir, "b1"),
                               "--out", os.path.join(self.dir, "c.md")], capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr)
        text = read(os.path.join(self.dir, "c.md"))
        if FFMPEG:  # the same seed gives the same file in the fake: identical frames and audio
            self.assertIn("| a1 / b1 | 2 | 2 | 2 | inf | inf | 1.00000 |", text)


def _wait(predicate, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


if __name__ == "__main__":
    unittest.main()

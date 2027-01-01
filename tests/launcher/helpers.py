"""Shared test helpers: adapters wired to the fake engine, process checks, waiting."""
from __future__ import annotations

import contextlib
import os
import signal
import socket
import stat
import subprocess
import sys
import time
from unittest import mock

from firemine import classify, supervisor
from firemine.engines import InklingAdapter, LlamaAdapter, StrataAdapter, StrataNemochonkAdapter, StrataQ4Adapter
from firemine.engines import strata_q4 as q4_engine
from firemine.engines.strata_q4 import prepared_paths

from . import fixtures, ports


def llama_adapter(directory: str, *fake_args: str, flavour: str = "llama-vulkan", models_dir=None) -> LlamaAdapter:
    """An adapter whose engine is the fake one, looking for its port in this process's block (`ports.py`), never from the real engine's base."""
    return LlamaAdapter(flavour, fixtures.engine_wrapper(directory, flavour, "llama", *fake_args), port_base=ports.port_base(flavour), models_dir=models_dir)


def strata_adapter(directory: str, *fake_args: str, mtp_dir=None) -> StrataAdapter:
    python = fixtures.engine_wrapper(directory, "python-strata", "strata", *fake_args)
    exe = os.path.join(directory, "strata")
    with open(exe, "w") as stream:
        stream.write("#!/bin/sh\nexit 0\n")
    os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
    root = os.path.join(directory, "strata-root")  # upstream's checkout: its server.py exists, the files kept beside it do not
    os.makedirs(os.path.join(root, "terminal", "serve"), exist_ok=True)
    open(os.path.join(root, "terminal", "serve", "server.py"), "w").close()
    profile_dir, tuning_dir = os.path.join(directory, "profiles"), os.path.join(directory, "tables")
    os.makedirs(profile_dir, exist_ok=True)
    os.makedirs(tuning_dir, exist_ok=True)
    return StrataAdapter(exe, python, root, os.path.join(directory, "state"), profile_dir, tuning_dir, mtp_dir, port_base=ports.port_base("strata"))


def inkling_adapter(directory: str, drafter: str = "dflash2", fail: str = "", **kwargs) -> InklingAdapter:
    """An adapter whose engine only knows `--export-tokenizer`, and whose upstream checkout is a server.py that exists."""
    root = os.path.join(directory, "strata-inkling-root")
    os.makedirs(os.path.join(root, "terminal", "serve"), exist_ok=True)
    open(os.path.join(root, "terminal", "serve", "server.py"), "w").close()
    python = os.path.join(directory, "python-inkling")
    with open(python, "w") as stream:
        stream.write("#!/bin/sh\nexit 0\n")
    os.chmod(python, os.stat(python).st_mode | stat.S_IXUSR)
    kwargs.setdefault("port_base", ports.port_base("strata-inkling"))
    return InklingAdapter(fixtures.fake_inkling_exe(directory, fail=fail), python, root, os.path.join(directory, "state"),
                          drafter=drafter, **kwargs)


def inkling_model(directory: str, drafters=("dflash2.safetensors",), **kwargs) -> dict:
    """A registered-model dict of an Inkling-2-Mini file, with the named drafter files beside it."""
    descriptor = classify.classify(fixtures.inkling_gguf(directory, **kwargs))
    for name in drafters:
        open(os.path.join(directory, name), "w").close()
    return {"id": descriptor["id"], "path": descriptor["path"], "descriptor": descriptor}


def llama_model(directory: str, name: str = "dense.gguf") -> dict:
    descriptor = classify.classify(fixtures.dense_gguf(directory, name))
    return {"id": descriptor["id"], "path": descriptor["path"], "descriptor": descriptor}


def strata_model(directory: str, experts: int = 512) -> dict:
    path = fixtures.qwen4exp_gguf(directory, name="F.gguf", metadata={"qwen4exp.expert_count": experts})
    fixtures.make_pack(os.path.join(directory, "F.pack"), experts=experts)
    descriptor = classify.classify(path, data_dir=directory)
    return {"id": descriptor["id"], "path": descriptor["path"], "descriptor": descriptor}


def q4_adapter(directory: str, *fake_args: str, **kwargs) -> StrataQ4Adapter:
    """A strata-q4 adapter whose server is the fake engine in Strata's mode, with upstream's checkout as a server.py that exists."""
    python = fixtures.engine_wrapper(directory, "python-strata-q4", "strata", *fake_args)
    exe = os.path.join(directory, "strata-q4")
    with open(exe, "w") as stream:
        stream.write("#!/bin/sh\nexit 0\n")
    os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
    root = os.path.join(directory, "strata-q4-root")
    os.makedirs(os.path.join(root, "terminal", "serve"), exist_ok=True)
    open(os.path.join(root, "terminal", "serve", "server.py"), "w").close()
    kwargs.setdefault("port_base", ports.port_base("strata-q4"))
    return StrataQ4Adapter(exe, python, root, os.path.join(directory, "state"), **kwargs)


def nemochonk_adapter(directory: str, *fake_args: str, **kwargs) -> StrataNemochonkAdapter:
    """A strata-nemochonk adapter whose server is the fake engine in Strata's mode (the Python server answers /health as it does), with the fork's checkout as a server.py that
    exists and a built binary that does nothing. It looks for its port in this process's block like the others: the real engine's base, 18190, is where an arm of overgear's
    waits while the engine loads, and the fake that a test started there would answer its readiness check."""
    python = fixtures.engine_wrapper(directory, "python-strata-q4", "strata", *fake_args)
    exe = os.path.join(directory, "strata-nemochonk")
    with open(exe, "w") as stream:
        stream.write("#!/bin/sh\nexit 0\n")
    os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
    root = os.path.join(directory, "strata-nemochonk-root")
    os.makedirs(os.path.join(root, "terminal", "serve"), exist_ok=True)
    open(os.path.join(root, "terminal", "serve", "server.py"), "w").close()
    kwargs.setdefault("port_base", ports.port_base("strata-nemochonk"))
    return StrataNemochonkAdapter(exe, python, root, os.path.join(directory, "state"), **kwargs)


def make_prepared(descriptor: dict, newer_than_the_model: bool = True) -> dict:
    """The files scripts/strata-q4-prep.sh leaves beside the model, empty but for what the launcher looks at (a pack the classifier
    accepts, the MTP layer's files); returns their paths."""
    paths = prepared_paths(descriptor)
    os.makedirs(paths["rt"], exist_ok=True)
    with open(paths["trunk"], "wb") as stream:
        stream.write(b"GGUF")
    fixtures.make_pack(paths["pack"], experts=256)
    for name in ("dense.bin", "dense.txt", "experts.bin", "experts.txt", "draft_vocab.bin"):
        open(os.path.join(paths["rt"], name), "wb").close()
    with open(os.path.join(paths["rt"], q4_engine.MTP_SOURCE), "w") as stream:  # the revision of Qwen's weights the layer was made from
        stream.write(q4_engine.MTP_SOURCE_TEXT)
    open(paths["profile"], "wb").close()
    make_resident_links(paths)
    if newer_than_the_model:
        future = time.time() + 5
        for root, _, names in os.walk(paths["dir"]):
            for name in names:
                os.utime(os.path.join(root, name), (future, future))
    return paths


def make_dflash2_pack(descriptor: dict, newer_than: float = None) -> str:
    """strata/dflash2.pack (a few bytes: the launcher looks at its presence and age), newer than the checkpoint's files by default."""
    path = prepared_paths(descriptor)["dflash2"]
    with open(path, "wb") as stream:
        stream.write(b"DF2P")
    when = (newer_than if newer_than is not None else time.time()) + 10
    os.utime(path, (when, when))
    return path


def make_resident_links(paths: dict) -> None:
    """pack-resident/: a relative link to every entry of the pack but the engine-written experts.bin, as the preparation makes it."""
    os.makedirs(paths["pack_resident"], exist_ok=True)
    for name in os.listdir(paths["pack"]):
        link = os.path.join(paths["pack_resident"], name)
        if name != "experts.bin" and not os.path.lexists(link):
            os.symlink(os.path.join("..", "pack", name), link)


def q4_model(directory: str, prepared: bool = True, **kwargs) -> dict:
    """A registered-model dict of a Qwen4-35B-A3B file (two shards), with its strata-q4 files beside it when `prepared`."""
    descriptor = classify.classify(fixtures.qwen4_gguf(directory, **kwargs))
    if prepared:
        make_prepared(descriptor)
    return {"id": descriptor["id"], "path": descriptor["path"], "descriptor": descriptor}


# How a fake engine is named in the words that say who holds a port (`supervisor.foreign_listener`): a command line is cut there, and that of a checkout with a long path before the program's name.
FAKE_COMMAND = ("%s %s" % (sys.executable, fixtures.FAKE_ENGINE))[:120]


def start_fake(mode: str, port: int, *fake_args: str) -> subprocess.Popen:
    argv = [sys.executable, fixtures.FAKE_ENGINE, "--fake-mode", mode, "--port", str(port), *fake_args]
    return subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def raw_exchange(port: int, sent: bytes, quiet_s: float = 3.0) -> tuple:
    """(answers, closed): what a server on loopback `port` answers to `sent`, several HTTP/1.1 requests written at once on one connection. Each answer is its bytes from
    the status line on; `closed` says whether the server ended the connection, or kept it open and was silent for `quiet_s`."""
    received, closed = b"", False
    with socket.create_connection(("127.0.0.1", port), timeout=10) as connection:
        connection.sendall(sent)
        connection.settimeout(quiet_s)
        while not closed:
            try:
                piece = connection.recv(65536)
            except TimeoutError:
                break
            except ConnectionResetError:  # ended with some of `sent` unread
                piece = b""
            received += piece
            closed = not piece
    return [b"HTTP/1.1 " + answer for answer in received.split(b"HTTP/1.1 ")[1:]], closed


def alive(pid: int) -> bool:
    """True while the process exists and is not a zombie."""
    try:
        with open("/proc/%d/stat" % pid) as stream:
            return stream.read().rsplit(")", 1)[1].split()[0] not in ("Z", "X")
    except (OSError, IndexError):
        return False


def lose_the_kill(test) -> list:
    """For the rest of `test` an engine that ignores SIGTERM (`--fake-ignore-term`) outlives its stop, as one does whose process waits in the driver for a card that does not answer, and is `stuck` 0.3 s after
    its SIGKILL. No test can make such a process: here the supervisor's SIGKILL is lost on its way. The groups that it was for are in the list. The test ends the engine itself (`end_engine`)."""
    lost, deliver = [], supervisor._signal_group

    def signal_group(pgid, sent):
        if sent == signal.SIGKILL:
            lost.append(pgid)
        else:
            deliver(pgid, sent)

    for patch in (mock.patch.object(supervisor, "_signal_group", signal_group), mock.patch.object(supervisor, "STUCK_AFTER_S", 0.3)):
        patch.start()
        test.addCleanup(patch.stop)
    return lost


def kill(pid: int) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.kill(pid, signal.SIGKILL)


def end_engine(launcher) -> bool:
    """Kill what lives of the engine of the supervisor `launcher`; whether the supervisor then saw its end."""
    group = launcher.status()["pid"]
    if group is None:
        return True
    for pid, _, _ in list(supervisor._members(group)):
        kill(pid)
    return launcher.wait_for(("stopped", "failed"), patient(15))


# How many times longer than on an idle box a test waits for a condition, a fake engine's start or an answer. The launcher tests share the machine
# with a GPU turn and a pen of heavy jobs (2026-12-22: load 80 on 32 threads, the tests at nice 15 on half of the processors), where waits of 5 to
# 30 s (a fake engine's start among them) ran out in 1 to 4 tests of each run. A wait for a condition ends as soon as it holds, so the factor costs
# nothing on an idle box; it only delays the report of a test that fails. FIREMINE_TEST_PATIENCE sets it.
PATIENCE = float(os.environ.get("FIREMINE_TEST_PATIENCE") or 6.0)


def patient(seconds: float) -> float:
    """`seconds`, a deadline that suffices on an idle box, scaled by PATIENCE."""
    return seconds * PATIENCE


def wait_until(predicate, timeout: float = 10.0, interval: float = 0.05) -> bool:
    """True once `predicate` holds, False if it still does not after `timeout` seconds of an idle box (scaled by PATIENCE)."""
    deadline = time.monotonic() + patient(timeout)
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()

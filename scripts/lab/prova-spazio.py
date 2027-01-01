#!/usr/bin/env python3
"""prova-spazio.py: does the kernel move what other programs hold of the card and do not use when `firemine/cardroom.py` asks for it, does it stay away, and does a model then start with its whole context on the card?

  scripts/lab/prova-spazio.py                          the helper alone (under a minute): no engine may be on the card
  scripts/lab/prova-spazio.py --stand-in 1100          the same with a program of its own that takes 1,100 MiB of the card and never uses them: what a desktop holds after a boot, at any hour
  scripts/lab/prova-spazio.py --start MODEL_ID         through the launcher, which must run this code: it starts the model as adopted (and stops nothing: no engine may run), and leaves it running
  --locked           the caller holds the GPU lock already

It holds the GPU lock (docs/agent-guide.md section 6) and gives up at once when another job has it. It prints what each program has on the card (`vram`) and what of its card memory is in the PC's (`evicted`) before, right
after and 30 seconds later, and a line for each thing that it judges; the exit code is 0 when all are OK.

How to read it. `the helper` FAIL: nothing of this may be adopted; its reason is on the line. `the stand-in` FAIL: the kernel does not move an idle program's memory for a buffer that may only be on the card, and the cure is wrong.
In use after the helper: what is left is what programs drew with in the last second. If that alone is too much for the model, no helper can give the room: the figures of `scripts/overgear memfit` can.
`30 s later` more in use: what the desktop took back because it used it. `the model` FAIL with memory elsewhere: the engine began, and something came back before it had all its memory.
"""
import argparse
import contextlib
import fcntl
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from firemine import cardroom, cli, config as config_module, hardware  # noqa: E402

ELSEWHERE_MIB = hardware.ELSEWHERE_BYTES >> 20


def hold(node: str, mib: int) -> None:
    """The stand-in: take `mib` of the card, say so, and use none of it until the standard input ends."""
    card = os.open(node, os.O_RDWR)
    for _ in range((mib << 20) // cardroom.CHUNK):
        cardroom._take(card)
    print("ready", flush=True)
    sys.stdin.read()


def programs(pci: str, root: str, pids=None) -> dict:
    """{program: [MiB on the card, MiB of its card memory that the kernel moved to the PC's]} of the processes `pids` (None: of all), each client once."""
    clients, found = set(), {}
    for pid in pids or sorted(int(name) for name in os.listdir(os.path.join(root, "proc")) if name.isdigit()):
        for text in hardware._drm_descriptors(pid, root):
            device, client = hardware._FDINFO_PDEV.search(text), hardware._FDINFO_CLIENT.search(text)
            if not device or not client or device.group(1) != pci or client.group(1) in clients:
                continue
            clients.add(client.group(1))
            sums = found.setdefault(hardware._read(os.path.join(root, "proc", str(pid), "comm")) or "?", [0, 0])
            for k, line in enumerate((hardware._FDINFO_VRAM, hardware._FDINFO_EVICTED)):
                size = line.search(text)
                sums[k] += int(size.group(1)) >> 10 if size else 0
    return found


def main() -> int:
    parser = argparse.ArgumentParser(prog="prova-spazio.py")
    parser.add_argument("--stand-in", type=int, default=0, metavar="MIB")
    parser.add_argument("--start", metavar="MODEL_ID")
    parser.add_argument("--locked", action="store_true")
    parser.add_argument("--later", type=float, default=30.0, help=argparse.SUPPRESS)
    parser.add_argument("--hold", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.hold:
        hold(args.hold[0], int(args.hold[1]))
        return 0
    if not args.locked:
        path = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "firemine", "gpu-gate", "gpu.lock")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        lock = open(path, "a", encoding="utf-8")  # held until this process ends
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit("error: another GPU job holds %s" % path)

    root, config = os.environ.get(cli.ROOT_VARIABLE) or "/", config_module.load()
    rows, verdicts = {}, []

    def look(when: str) -> None:
        rows[when] = (hardware.select_gpu(hardware.probe(root, config["rocm_path"]), config["gpu"])["vram_used_mib"], programs(gpu["pci"], root))

    def judge(name: str, ok: bool, text: str) -> None:
        verdicts.append(ok)
        print("%-4s %s: %s" % ("OK" if ok else "FAIL", name, text))

    reading = hardware.with_holders(hardware.probe(root, config["rocm_path"]), config["gpu"], root)
    gpu = hardware.select_gpu(hardware.with_movable(reading, config["gpu"], root), config["gpu"])
    if gpu is None or gpu.get("vram_used_mib") is None:
        sys.exit("error: the card of the configuration (gpu %s) cannot be read" % config["gpu"])
    if gpu["holders"] and not gpu["movable_mib"]:
        sys.exit("error: an engine or a ROCm program is on the card: %s" % ", ".join("%s %d MiB" % (each["name"], each["vram_mib"]) for each in gpu["holders"]))
    node = os.path.join(root, "dev", "dri", "by-path", "pci-%s-render" % gpu["pci"])
    stand_in = [sys.executable, os.path.abspath(__file__), "--hold", node, str(args.stand_in)]
    with subprocess.Popen(stand_in, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) if args.stand_in else contextlib.nullcontext() as idle:  # it ends when this block closes its input
        if args.stand_in:
            if idle.stdout.readline().strip() != "ready":
                sys.exit("error: the stand-in did not get its memory")
            time.sleep(2 * cardroom.WATCH_S)
        look("before")
        if args.start:
            try:
                view = next((model for model in cli.call(config, "GET", "/api/models")[1]["models"] if model["id"] == args.start), None)
                print("the launcher says of its start: %s" % ((view or {}).get("start"),))
                cli.call(config, "POST", "/api/engine/start", {"model_id": args.start}, timeout=120)
                engine = cli.wait_state(config, ("ready", "failed", "stopped"), config["engine_start_timeout_s"])["engine"]
                elsewhere = cli.call(config, "GET", "/api/hardware")[1]["engine_vram_elsewhere_mib"]
                judge("the model", engine["state"] == "ready" and elsewhere is not None and elsewhere <= ELSEWHERE_MIB,
                      "%s with %s tokens; %s MiB of the card memory that it asked for are elsewhere (%d at most); %s" % (engine["state"], ((view or {}).get("start") or {}).get("max_context"), elsewhere, ELSEWHERE_MIB,
                                                                                                                      engine.get("error") or "no error"))
            except cli.CliError as error:
                judge("the model", False, str(error))
        else:
            try:
                made = cardroom.Room(root).make(gpu["pci"])
            except cardroom.Stuck as error:
                made = {"done": False, "ended": str(error)}
            judge("the helper", bool(made and made["done"]), str(made or "the card cannot be opened"))
        look("after")
        if args.stand_in:
            held, moved = next(iter(programs(gpu["pci"], root, [idle.pid]).values()), (0, 0))
            judge("the stand-in", moved > 0 and held <= cardroom.CHUNK >> 20, "%d MiB of its %d on the card, %d moved" % (held, args.stand_in, moved))
        time.sleep(args.later)
        look("%g s later" % args.later)

    print("\n%-20s" % "MiB" + "".join("%24s" % when for when in rows))
    print("%-20s" % "in use" + "".join("%24d" % used for used, _ in rows.values()))
    names = sorted({name for _, found in rows.values() for name in found}, key=lambda name: -max(sum(found.get(name, (0, 0))) for _, found in rows.values()))
    for name in names:
        print("%-20s" % name + "".join("%24s" % ("%d + %d evicted" % tuple(found.get(name, (0, 0)))) for _, found in rows.values()))
    return 0 if all(verdicts) else 1


if __name__ == "__main__":
    sys.exit(main())

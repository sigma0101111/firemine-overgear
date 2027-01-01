"""A stand-in for strata-nemochonk's one-shot mode with firemine's patches, for tests/overgear/test_ncnumerics.py: `--dump-taps DIR --dump-list FILE` does every line of FILE from one start, as the
real engine does (nc_main.cpp, `run_dump_list`). A line `NAME<TAB>ids` writes `DIR/NAME/all_top64.bin` and `.json` (one record of the 64 largest log-probabilities of the distribution after each
id, 64 x (int32 id, float32 log-probability), little endian), and a line `NAME<TAB>ids<TAB>forced ids` decodes the given tokens after the prompt and writes `DIR/NAME/decode_top64.bin` and `.json`
(row r is the distribution after the prompt and the first r forced tokens; `accepted` counts the drafts of the verify window of each row that were accepted before it: a window of the start's
`--mtp-depth` drafts accepts 0, 1, 2 ... of them in turn, as the engine's own windows do, and a start with `--mtp 0` has none). The logits are a function of the ids alone (`logits`), and the tests
build the reference's rows from the same function, so an engine with no shift is the reference and one with a shift is a distance from it. `embed.bin` in DIR stands for the block taps of the
first pass. `--help` names `--dump-list` when the engine is patched (the default); with `FAKE_NC_NO_PATCH` it is not, and the engine stops at `Unknown argument` on it.

Environment: `FAKE_NC_CALLS` (a file) gets one JSON line for each start, `{"argv", "items", "hip", "oom", "pid", "pgid", "cwd"}`: its arguments, the lines of its list (`[name, ids, forced ids or
null]`), `HIP_VISIBLE_DEVICES`, its own `oom_score_adj` (read once the launcher's process has raised it) and where it ran; `FAKE_NC_SHIFT` (a number) moves the distribution by that much
(`logits(ids, shift=...)`), and `FAKE_NC_SHIFT_READ` and `FAKE_NC_SHIFT_DECODE` do the same for the items of one path only, `FAKE_NC_SHIFT_LONG` for the decode item of the long prompt only;
`FAKE_NC_NOISE` (a number) adds a noise that is a function of the run and the item, so that run 1 and run 2 differ from each other, and a read from a decode, by about that much, and
`FAKE_NC_NOISE_LONG` the same for the two items of the long prompt only (an engine whose runs repeat themselves far worse on a long context), and `FAKE_NC_SEED` (a word) makes the noise of
another engine than this one's (the noise is a function of the item's directory, which two engines of one test share); `FAKE_NC_VOCAB` is
the number of logits (64 at least: a record is 64 wide); `FAKE_NC_FAIL` is an exit code, after a line on stderr and no dump; `FAKE_NC_FAIL_ITEM` is the name of an item that fails, with exit code 1
after the items before it; `FAKE_NC_SHORT` cuts that many bytes off the end of every `.bin` it writes; `FAKE_NC_WRONG_TOKEN` makes the forced decode report another last token than the forced
one; `FAKE_NC_NO_ACCEPT` accepts no draft; `FAKE_NC_HANG` makes it write its process id and a child's to the file `FAKE_NC_PIDS` and sleep, for a start that never ends; `FAKE_NC_UNKNOWN` is a list of options, comma-separated, that this engine does
not have (an older build): its `--help` does not name them and a start that is given one stops at `Unknown argument`.
"""
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
import zlib

VOCAB = 64
TOP = 64


def logits(ids, vocab=VOCAB, shift=0.0, noise=0.0, seed=""):
    """The logits after the last of `ids`: Gaussian values seeded by the ids (so each position has a distribution of its own, spread enough that no token is forced), each moved
    by up to `shift` when it is not 0, and by up to `noise` more by a draw that `seed` (the start's own) decides."""
    rng = random.Random(zlib.crc32(",".join(str(i) for i in ids).encode("ascii")))
    values = [rng.gauss(0.0, 1.5) for _ in range(vocab)]
    if shift:
        moved = random.Random(zlib.crc32(b"shift" + ",".join(str(i) for i in ids).encode("ascii")))
        values = [value + shift * (2 * moved.random() - 1) for value in values]
    if noise:
        extra = random.Random(zlib.crc32(("noise|%s|" % seed).encode("utf-8") + ",".join(str(i) for i in ids).encode("ascii")))
        values = [value + noise * (2 * extra.random() - 1) for value in values]
    return values


def record(values):
    """The record of the engine's dump for one row of logits: the 64 largest log-probabilities, largest first (equal values by the lower id), as 64 x (int32 id, float32)."""
    peak = max(values)
    norm = peak + math.log(sum(math.exp(value - peak) for value in values))
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))[:TOP]
    return struct.pack("<" + "if" * TOP, *[part for i in order for part in (i, values[i] - norm)])


def write_dump(directory, stem, key, records, vocab, extra=None):
    """`<stem>.bin` (closed first, cut by `FAKE_NC_SHORT` bytes when asked) and then `<stem>.json`, as the engine writes them."""
    raw = b"".join(records)
    cut = int(os.environ.get("FAKE_NC_SHORT", "0"))
    with open(os.path.join(directory, stem + ".bin"), "wb") as stream:
        stream.write(raw[:len(raw) - cut] if cut else raw)
    with open(os.path.join(directory, stem + ".json"), "w", encoding="utf-8") as stream:
        json.dump({key: len(records), "k": TOP, "vocab": vocab, **(extra or {})}, stream)
        stream.write("\n")


def accepted_of(rows, depth):
    """How many drafts of its window were accepted before each of `rows` rows: row 0 is the prompt's, then windows of `depth` drafts (cut to the rows left) that accept 0, 1, 2 ... of
    them in turn."""
    found, row, step = [0], 1, 0
    while row < rows:
        drafts = min(depth, rows - 1 - row)
        taken = 0 if os.environ.get("FAKE_NC_NO_ACCEPT") or not drafts else step % (drafts + 1)
        found += list(range(taken + 1))
        row += taken + 1
        step += 1
    return found


USAGE = """usage: strata-nemochonk --model DIR [options]
  --model PATH           HF safetensors directory OR GGUF file/directory
  --ids CSV              Token ids of the prompt (one-shot run)
  --gen N                Tokens to generate
  --ctx N                Max KV context length (default: 8192)
  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)
  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)
  --elastic 0|1          Enable elastic KV <-> experts VRAM borrowing (default: 0)
  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)
  --kv bf16|q8_0|q4_0    DSA K/V cache quantization format (default: bf16)
  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)
  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)
  --expert-heat N        Heat of the expert cache
  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)
  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification
  --mtp 0|1              Enable MTP speculative head (default: 0)
  --mtp-depth K          MTP draft depth 1..5 (default: 3)
  --mtp-adaptive 0|1     Dynamically adapt MTP depth to acceptance EMA (default: 1)
  --mtp-min-p F          Draft while the product of the drafts' probabilities is at least F
  --draft-vocab FILE     The draft vocabulary of the drafter
"""
PATCHED = """  --dump-list FILE       With --dump-taps DIR, in place of --ids: many of the dumps above from one load of the model
"""


def unknown():
    """The options that this engine does not have (`FAKE_NC_UNKNOWN`)."""
    return {word for word in os.environ.get("FAKE_NC_UNKNOWN", "").split(",") if word}


def help_text(patched):
    """What `--help` prints: the options of `USAGE` that this engine has, and `--dump-list` when it is patched."""
    lines = [line for line in USAGE.splitlines(keepends=True) if not any(line.lstrip().startswith(flag + " ") for flag in unknown())]
    return "".join(lines) + (PATCHED if patched else "")


def options(argv, patched=True):
    found, index = {}, 0
    while index < len(argv):
        word = argv[index]
        if not word.startswith("-") or index + 1 >= len(argv) or (not patched and word == "--dump-list") or word in unknown():
            sys.stderr.write("Unknown argument: %s\n" % word)
            sys.exit(2)
        found[word] = argv[index + 1]
        index += 2
    return found


def read_list(path):
    """The items of a `--dump-list` file, `[name, ids, forced ids or None]`, or exit code 2 for what the engine refuses before it loads the model."""
    found = []
    with open(path, encoding="utf-8") as stream:
        for line in stream.read().splitlines():
            cells = line.split("\t")
            if not cells[0] or not all(char.isascii() and (char.isalnum() or char in "_-") for char in cells[0]) or cells[0] in [item[0] for item in found] or len(cells) not in (2, 3):
                sys.stderr.write("ERROR: --dump-list: %s\n" % line[:80])
                sys.exit(2)
            found.append([cells[0]] + [[int(word) for word in cell.split(",")] for cell in cells[1:]] + [None] * (3 - len(cells)))
    return found


def main():
    argv = sys.argv[1:]
    patched = not os.environ.get("FAKE_NC_NO_PATCH")
    if "--help" in argv:
        sys.stderr.write(help_text(patched))
        sys.exit(0)
    given = options(argv, patched)
    if "--dump-list" not in given or "--dump-taps" not in given:
        sys.stderr.write("ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n")
        sys.exit(2)
    items = read_list(given["--dump-list"])
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:  # the launcher's process raises the score right after it starts this one
        with open("/proc/self/oom_score_adj", encoding="ascii") as stream:
            score = int(stream.read())
        if score >= 1000:
            break
        time.sleep(0.02)
    if os.environ.get("FAKE_NC_CALLS"):
        with open(os.environ["FAKE_NC_CALLS"], "a", encoding="utf-8") as stream:
            stream.write(json.dumps({"argv": argv, "items": items, "hip": os.environ.get("HIP_VISIBLE_DEVICES"), "oom": score, "pid": os.getpid(), "pgid": os.getpgrp(), "cwd": os.getcwd()}) + "\n")
    sys.stderr.write("[nc] Loading NemoChonk ...\n")
    if os.environ.get("FAKE_NC_FAIL"):
        sys.stderr.write("ERROR loading engine: out of memory\n")
        sys.exit(int(os.environ["FAKE_NC_FAIL"]))
    if os.environ.get("FAKE_NC_HANG"):
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        with open(os.environ["FAKE_NC_PIDS"], "w", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "child": child.pid, "pgid": os.getpgrp()}, stream)
        time.sleep(600)
    vocab, depth = int(os.environ.get("FAKE_NC_VOCAB", VOCAB)), int(given.get("--mtp-depth", "3")) if given.get("--mtp") == "1" else 0
    with open(os.path.join(given["--dump-taps"], "embed.bin"), "wb") as stream:
        stream.write(b"taps")
    for name, ids, force in items:
        if name == os.environ.get("FAKE_NC_FAIL_ITEM"):
            sys.stderr.write("ERROR --dump-list %s: context overflow\n" % name)
            sys.exit(1)
        run_item(os.path.join(given["--dump-taps"], name), name, ids, force, vocab, depth)


def run_item(directory, name, ids, force, vocab, depth):
    """One line of the list: the dumps of a read item (`force` is None) or of a decode item in `directory`."""
    os.makedirs(directory, exist_ok=True)
    shift = float(os.environ.get("FAKE_NC_SHIFT_DECODE" if force is not None else "FAKE_NC_SHIFT_READ", os.environ.get("FAKE_NC_SHIFT", "0")))
    if force is not None and name.startswith("long"):
        shift = float(os.environ.get("FAKE_NC_SHIFT_LONG", shift))
    noise, seed = float(os.environ.get("FAKE_NC_NOISE", "0")), os.environ.get("FAKE_NC_SEED", "") + "/".join(directory.split(os.sep)[-2:])  # run1/quick-read: the same noise wherever the test's files are
    if name.startswith("long"):
        noise = float(os.environ.get("FAKE_NC_NOISE_LONG", noise))

    def at(text):
        return logits(text, vocab, shift, noise, seed)

    if force is None:
        write_dump(directory, "all_top64", "positions", [record(at(ids[:upto + 1])) for upto in range(len(ids))], vocab)
        sys.stderr.write("[nc] %s: the top-64 log-probabilities of all %d positions\n" % (name, len(ids)))
        return
    taken = list(force[:-1]) + [force[-1] + 1 if os.environ.get("FAKE_NC_WRONG_TOKEN") else force[-1]]
    write_dump(directory, "decode_top64", "steps", [record(at(ids + force[:row])) for row in range(len(force))], vocab, {"accepted": accepted_of(len(force), depth), "tokens": taken})
    sys.stderr.write("[nc] forced decode: %d rows\n" % len(force))


if __name__ == "__main__":
    main()

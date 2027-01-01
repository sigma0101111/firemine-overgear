"""Make the files the strata-q4 engine reads for one Qwen4-35B-A3B model (scripts/strata-q4-prep.sh, docs/multi-engine.md, "strata-q4").

    scripts/strata-q4-prep.sh MODEL_SHARD_1 [--force]

writes beside the model, in <model dir>/strata/:

    trunk40.gguf                  tools/qwen4_split_gguf.py --gguf SHARD1 --out trunk40.gguf
                                  the 40 trunk layers as a GGUF of their own: byte-exact slices of the shard's rows, the merged tensors
                                  split, the MTP block and the PLE table left out (19.1 GB for UD-Q3_K_XL, 38.8 GB for UD-Q8_K_XL)
    pack/                         tools/iq_pack.py --gguf trunk40.gguf --out pack --compat-bf16
                                  the dense weights, the offsets of the experts in the trunk, the tokenizer
    pack-resident/                symbolic links to every entry of pack/ but experts.bin (made by this program, no tool): the `--pack` of the
                                  resident RAM mode, which refuses a pack directory that holds the experts.bin an engine started with
                                  STRATA_ARENA_MMAP=1 writes there. That file is never deleted (it is 32 GiB the user keeps); the links follow
                                  the pack, and are made again when it is
    rt/                           the MTP layer, from Qwen's weights of 2026-12-07, not from the model's own blk.40 (engines/strata_q4.py MTP_REVISION):
                                  tools/mtp_fetch.py fetch | verify --out mtp-bf16 --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/<revision>/
                                  (the 31 `mtp.*` tensors, 1.72 GB, by range requests, each checked against the revision's SHA-256),
                                  tools/mtp_pack.py --src mtp-bf16 --experts q8_0 --out mtp-bf16/mtp-q8_0.gguf,
                                  tools/mtp_rt.py --gguf mtp-bf16/mtp-q8_0.gguf --out rt.part; rt/source.txt, written last, names the repository
                                  and the revision, and rt.part replaces rt/ only when whole (a failing step leaves the old rt/)
    mtp-bf16/                     the fetched tensors: kept while an interrupted fetch can resume, removed when the layer is made
    rt/draft_vocab.bin            the ids of firemine/mtp_vocab/<tokenizer>.txt, raw little-endian uint32: the MTP head drafts among them
    expert-profile-40x256.bin     tools/qwen4_neutral_profile.py OUT: every expert ranked alike
    dflash2.pack                  tools/dflash2_pack.py model.safetensors config.json OUT: the DFlash2 drafter's weights as Q8_0 for the engine,
                                  from the checkpoint firemine/dflash2.py finds (a folder of model.safetensors and config.json beside the model or
                                  under `models_dir` that declares DFlash2DraftModel with the target's hidden size, tokens and layers). Without
                                  such a checkpoint the step says so and the start option `drafter dflash2` is refused: nothing else is affected

with the tools of the strata-q4 checkout (`strata_q4.root`, built by scripts/build-strata-q4.sh) in its venv (`strata_q4.python`). Each
step is skipped when its output is there and finished, so a second run does nothing; an output that an interrupted run left half
written is made again. The trunk is written under a temporary name and renamed when complete, as are the profile and the draft vocabulary.
`--force` makes everything again, a leftover mtp-bf16/ included (but for an `experts.bin` that an engine wrote into the pack: that file is kept and said, never deleted by this tool).
Like any other run it replaces an output only by one that is whole, so a step that fails (the MTP layer with no network) leaves the one that was there, and a dflash2.pack whose
checkpoint is gone stays; the pack alone is emptied first, because it holds offsets into the trunk that was just replaced. A trunk older than a file of the model (a shard replaced or copied since: it is cut from the shards) is not finished
either, and is made again without `--force`; a new trunk makes the pack stale (it holds offsets into the trunk), so a pack older than its trunk is
made again too. An MTP layer is stale when its source.txt is missing or names another revision than the one pinned here (the layer an earlier version
of this tool cut from blk.40 has none), whatever the age of the shards.

The steps read and write tens of gigabytes (the split reads the shard and writes the trunk: 2 to 8 minutes on the SATA disk, the pack
13 to 26 s, the MTP layer a download of 1.72 GB and a few seconds): run it under the GPU lock while a measurement runs, like every other CPU-heavy job.
The MTP layer is the one step that needs the network.
"""
from __future__ import annotations

import argparse
import collections
import os
import struct
import subprocess
import sys

from . import classify, config as config_module, dflash2, matrix
from .engines import strata_q4 as q4

TOOLS = ("qwen4_split_gguf.py", "iq_pack.py", "mtp_fetch.py", "mtp_pack.py", "mtp_rt.py", "qwen4_neutral_profile.py", "dflash2_pack.py")
# where mtp_fetch.py reads the MTP tensors: the pinned revision's address, which is what makes it check them against that revision's hashes
MTP_URL = "https://huggingface.co/%s/resolve/%s/" % (q4.MTP_REPO, q4.MTP_REVISION)
MTP_PACKED = "mtp-q8_0.gguf"  # in the work directory: the tensors with q8_0 experts, which mtp_rt.py turns into the runtime files
MTP_EXPERTS = "q8_0"  # the experts' format of the layer that was measured (docs/amd-rdna3.md)
TAIL_LINES = 6


class PrepareError(RuntimeError):
    pass


def run_tool(argv: list, log=None) -> None:
    """Run one of upstream's tools, its output going to `log` as it comes (the split and the pack take minutes); the last lines of
    it are the error when the tool fails."""
    tail = collections.deque(maxlen=TAIL_LINES)
    with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          errors="replace") as process:
        for line in process.stdout:
            if line.strip():
                tail.append(line.strip())
                if log:
                    log("    " + line.rstrip())
    if process.returncode != 0:
        raise PrepareError("%s exited with code %d: %s" % (os.path.basename(argv[2]), process.returncode,
                                                           " | ".join(tail) or "no output"))


def draft_vocabulary(descriptor: dict) -> list:
    """The token ids the MTP head drafts among: firemine/mtp_vocab's list for the model's tokenizer."""
    found = matrix.mtp_draft_vocab(descriptor)
    if not found:
        raise PrepareError("firemine/mtp_vocab has no draft vocabulary for this tokenizer (%s): make one with "
                           "scripts/make-mtp-vocab.py" % (descriptor.get("vocab") or {}))
    with open(found["path"], encoding="ascii") as stream:
        return [int(line) for line in stream.read().split()]


def vocabulary_bytes(ids: list) -> bytes:
    return struct.pack("<%dI" % len(ids), *ids)


class Preparation:
    """One model's preparation. `run` is called with a tool's argv (python, -B, script, arguments) and raises PrepareError on failure."""

    def __init__(self, descriptor: dict, python: str, root: str, run=None, log=print, force: bool = False, models_dir=None):
        self.descriptor, self.python, self.root, self.log, self.force = descriptor, python, root, log, force
        self.models_dir = models_dir  # besides the model's own folder, where a DFlash2 checkpoint is looked for
        self.run = run or (lambda argv: run_tool(argv, log))
        self.paths = q4.prepared_paths(descriptor)
        self.done = []  # the steps that ran

    def tool(self, name: str) -> list:
        script = os.path.join(self.root, "terminal", "tools", name)
        if not os.path.isfile(script):
            raise PrepareError("%s is missing: scripts/build-strata-q4.sh fetches the checkout" % script)
        return [self.python, "-B", script]

    def check(self) -> None:
        d = self.descriptor
        if d.get("arch") != classify.QWEN4EXP or q4.geometry_problems(d):
            raise PrepareError("%s is not a Qwen4-35B-A3B file the compiled shape reads: %s"
                               % (d["path"], "; ".join(q4.geometry_problems(d)) or "architecture %s" % d.get("arch")))
        if not d.get("ple_file"):
            raise PrepareError("no file of the model holds %s" % classify.PLE_TENSOR)
        if not (self.python and os.access(self.python, os.X_OK)):
            raise PrepareError("%s is not there: scripts/build-strata-q4.sh makes the venv" % self.python)
        for name in TOOLS:
            self.tool(name)
        # mtp_fetch.py checks the tensors against the hashes of the revision it pins itself, and only when the address names that revision:
        # with another revision pinned there its verify would pass without checking a byte
        fetch = self.tool("mtp_fetch.py")[-1]
        with open(fetch, encoding="utf-8", errors="replace") as stream:
            if q4.MTP_REVISION not in stream.read():
                raise PrepareError("%s does not pin the MTP revision %s that firemine pins (engines/strata_q4.py MTP_REVISION): its verify would "
                                   "check no hash; move MTP_REVISION with the checkout, after a new measurement" % (fetch, q4.MTP_REVISION))

    # ------------------------------------------------------------ steps

    def _step(self, name: str, finished: bool, make, why: str = "") -> bool:
        if finished and not self.force:
            self.log("%-28s up to date" % name)
            return False
        self.log("%-28s making it%s" % (name, " (%s)" % why if why else ""))
        make()
        self.done.append(name)
        return True

    def trunk(self) -> bool:
        path = self.paths["trunk"]
        part = path + ".part"

        def make():
            if os.path.exists(part):
                os.remove(part)
            self.run(self.tool("qwen4_split_gguf.py") + ["--gguf", self.descriptor["path"], "--out", part])
            os.replace(part, path)

        there = os.path.isfile(path) and os.path.getsize(path) > 0
        stale = there and q4.trunk_is_stale(self.descriptor)
        return self._step(q4.TRUNK, there and not stale, make, "older than the model's files" if stale else "")

    def clear_pack(self) -> None:
        """Empty pack/ before it is made again, but for experts.bin: an engine started with STRATA_ARENA_MMAP=1 writes that file (32 GiB for the
        Q8) and the user's model files are never deleted by this tool. The resident mode does not read it (`pack-resident/` has no link to it);
        say so, because an arena start of an older trunk would."""
        pack = self.paths["pack"]
        if not os.path.isdir(pack):
            return
        for name in os.listdir(pack):
            if name == q4.ENGINE_EXPERTS:
                self.log("%-28s kept: written by an engine for the earlier trunk, not made by this tool; delete it yourself if the "
                         "model's shards were replaced" % ("%s/%s" % (q4.PACK, name)))
            else:
                _remove(os.path.join(pack, name))

    def pack(self, trunk_made: bool) -> bool:
        pack = self.paths["pack"]
        marker = os.path.join(pack, "native_experts.txt")  # published last by tools/iq_pack.py
        trunk_time = os.path.getmtime(self.paths["trunk"]) if os.path.isfile(self.paths["trunk"]) else 0.0
        fresh = (not classify.check_pack(pack)[0]) and os.path.getmtime(marker) >= trunk_time and not trunk_made

        def make():
            self.clear_pack()  # a pack of an older trunk holds offsets that no longer point at the same bytes: it is made again from nothing
            self.run(self.tool("iq_pack.py") + ["--gguf", self.paths["trunk"], "--out", pack, "--compat-bf16"])

        return self._step(q4.PACK + "/", fresh, make)

    def pack_resident(self) -> bool:
        """pack-resident/: a link to every entry of pack/ but experts.bin. Cheap, so it is checked on every run and made again when the
        pack's entries differ (a pack made again, an experts.bin that appeared): the engine's resident mode reads this directory."""
        links = self.paths["pack_resident"]

        def make():
            _remove(links)
            os.makedirs(links)
            for name in q4.resident_pack_names(self.descriptor):  # relative, so the model's folder can be moved
                os.symlink(os.path.join("..", q4.PACK, name), os.path.join(links, name))

        return self._step(q4.PACK_RESIDENT + "/", q4.resident_pack_problem(self.descriptor) is None, make)

    def dflash2(self) -> bool:
        """dflash2.pack, from the DFlash2 checkpoint of the model's family. No checkpoint is not an error: the MTP drafter needs none."""
        pack = self.paths["dflash2"]
        part = pack + ".part"
        checkpoint, why = dflash2.find_checkpoint(self.descriptor, self.models_dir)
        if checkpoint is None:
            self.log("%-28s %s (%s)" % (q4.DFLASH2_PACK, "kept" if os.path.isfile(pack) else "skipped", why))
            return False

        def make():
            if os.path.exists(part):
                os.remove(part)
            self.run(self.tool("dflash2_pack.py") + [checkpoint["safetensors"], checkpoint["config"], part])
            os.replace(part, pack)

        there = os.path.isfile(pack) and os.path.getsize(pack) > 0
        stale = there and os.path.getmtime(pack) < checkpoint["mtime"]
        return self._step(q4.DFLASH2_PACK, there and not stale, make,
                          "older than %s" % checkpoint["dir"] if stale else "from %s" % checkpoint["dir"])

    def mtp(self) -> bool:
        """rt/: the MTP layer from Qwen's pinned weights, then its draft vocabulary. The tools write into rt.part and the old rt/ is replaced only
        when every tool has succeeded, so a failing fetch or verify leaves the layer the engine reads as it was."""
        rt, work = self.paths["rt"], self.paths["mtp_work"]
        files = [name for name in q4.RT_FILES if name not in (q4.MTP_SOURCE, q4.DRAFT_VOCAB)]  # the tools' own
        there = all(os.path.isfile(os.path.join(rt, name)) for name in files)
        stale = there and q4.rt_is_stale(self.descriptor)

        def make():
            part, packed = rt + ".part", os.path.join(work, MTP_PACKED)
            self.run(self.tool("mtp_fetch.py") + ["fetch", "--out", work, "--repo", MTP_URL])  # resumes what an interrupted run fetched
            self.run(self.tool("mtp_fetch.py") + ["verify", "--out", work, "--repo", MTP_URL])  # exit 3: a tensor is missing or corrupt
            self.run(self.tool("mtp_pack.py") + ["--src", work, "--experts", MTP_EXPERTS, "--out", packed])
            _remove(part)
            self.run(self.tool("mtp_rt.py") + ["--gguf", packed, "--out", part])
            absent = [name for name in files if not os.path.isfile(os.path.join(part, name))]
            if absent:
                raise PrepareError("mtp_rt.py did not write %s into %s" % (", ".join(absent), part))
            with open(os.path.join(part, q4.MTP_SOURCE), "w", encoding="utf-8") as stream:  # last: it says the layer is whole
                stream.write(q4.MTP_SOURCE_TEXT)
            _remove(rt)
            os.replace(part, rt)
            _remove(work)

        made = self._step(q4.RT + "/", there and not stale, make,
                          "not made from Qwen's pinned revision" if stale else "from %s@%s" % (q4.MTP_REPO, q4.MTP_REVISION[:8]))
        vocab = vocabulary_bytes(draft_vocabulary(self.descriptor))
        path = os.path.join(rt, q4.DRAFT_VOCAB)
        try:
            with open(path, "rb") as stream:
                same = stream.read() == vocab
        except OSError:
            same = False
        if same and not self.force:
            self.log("%-28s up to date" % ("%s/%s" % (q4.RT, q4.DRAFT_VOCAB)))
        else:
            self.log("%-28s writing it (%d ids)" % ("%s/%s" % (q4.RT, q4.DRAFT_VOCAB), len(vocab) // 4))
            os.makedirs(rt, exist_ok=True)
            with open(path + ".part", "wb") as stream:
                stream.write(vocab)
            os.replace(path + ".part", path)
            self.done.append("%s/%s" % (q4.RT, q4.DRAFT_VOCAB))
            made = True
        return made

    def profile(self) -> bool:
        path = self.paths["profile"]
        part = path + ".part"

        def make():
            self.run(self.tool("qwen4_neutral_profile.py") + [part])
            os.replace(part, path)

        return self._step(q4.PROFILE, os.path.isfile(path), make)

    def prepare(self) -> list:
        self.check()
        os.makedirs(self.paths["dir"], exist_ok=True)
        if self.force:  # what an interrupted fetch left is not resumed; every output stays until its own step has made the new one, which may fail
            _remove(self.paths["mtp_work"])
        made = self.trunk()
        self.pack(made)
        self.pack_resident()
        self.mtp()
        self.profile()
        problems = q4.prepared_problems(self.descriptor)
        if problems:
            raise PrepareError("the files are still not ready: %s" % "; ".join(problems))
        self.dflash2()  # last: a failing tool leaves the MTP engine's files as they are
        return self.done


def _remove(path: str) -> None:
    if os.path.isdir(path) and not os.path.islink(path):
        for name in os.listdir(path):
            _remove(os.path.join(path, name))
        os.rmdir(path)
    elif os.path.lexists(path):
        os.remove(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="strata-q4-prep.sh", description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help="shard 1 of the model (an explicit path, as `firemine add` takes)")
    parser.add_argument("--force", action="store_true", help="make every file again, also the ones that are there")
    args = parser.parse_args(argv)
    loaded = config_module.load()
    cfg = loaded["strata_q4"]
    try:
        descriptor = classify.classify(args.model)
    except classify.Rejection as rejection:
        print("error: %s" % rejection.message, file=sys.stderr)
        return 1
    try:
        done = Preparation(descriptor, cfg["python"], cfg["root"], force=args.force, models_dir=loaded.get("models_dir")).prepare()
    except PrepareError as error:
        print("error: %s" % error, file=sys.stderr)
        return 1
    print("prepared %s: %s" % (q4.prepared_dir(descriptor), ", ".join(done) if done else "nothing to do, everything was there"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

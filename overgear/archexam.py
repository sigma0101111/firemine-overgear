"""`arch exam`: does what writes engines still find what it found before? Each exam is a published model whose answer is known, sat without its weights, its network and its answer (`overgear/archexams/<name>/`):

| Kind | It passes when | What it measures |
|---|---|---|
| `wait` | the look says that the model waits, and nothing else is started | the rules of the look |
| `table` | the search of the program finds the table, and the judge finds the numbers right | the search; the brain is asked nothing |
| `part` | the brain writes the one part that is missing, and the judge finds the numbers right | the brain, against the one before it |

An exam has a folder of its own, `<lab>/archs/exams/<name>/`, and is no job: `archs.every` does not see it, nothing lands, nothing is built or installed, and the user is asked nothing, because the reference is always the official
class of the library. `EXAM.json` there says how the last sitting ended, and how the last one with another brain did. A sitting in which nothing could be judged (a program that is not installed, a brain that does not answer) is an
error and leaves the record of before."""

from __future__ import annotations

import itertools
import math
import os
import shutil
import time

from firemine import config as firemine_config
from overgear import archbrain, archs, drivers, fsio

EXAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "archexams")
KINDS = ("wait", "table", "part")  # the cheapest first
EXAMS_DIR, EXAM_FILE = "exams", "EXAM.json"


# ---------------------------------------------------------------- the exams that there are

def names() -> list[str]:
    """The exams, in the order in which they are sat."""
    return sorted((name for name in os.listdir(EXAMS) if os.path.isfile(os.path.join(EXAMS, name, "exam.json"))), key=lambda name: (KINDS.index(exam(name)["kind"]), name))


def exam(name: str) -> dict:
    """What an exam asks: `{"kind", "block", "most_tries", "most_seconds"}`."""
    return archs._read(os.path.join(EXAMS, name, "exam.json"))


def source(name: str) -> dict:
    """The record that `archtable.read_source` would keep of the exam's repository: the maker's configuration as he published it, and each tensor of his weights with its type and shape. A line of `shapes.json` is
    `[name, ranges, type, shape]`: every `{}` of the name takes each number of its own ranges."""
    folder, tensors = os.path.join(EXAMS, name), {}
    config, shapes = (archs._read(os.path.join(folder, file)) for file in ("config.json", "shapes.json"))
    for pattern, ranges, kind, shape in shapes["tensors"]:
        for numbers in itertools.product(*([number for first, last in each for number in range(first, last + 1)] for each in ranges)):
            tensors[pattern.format(*numbers)] = [kind, shape]
    path = os.path.join(folder, "config.json")
    return {"repo": shapes["repo"], "sha": shapes["sha"], "model_type": config["model_type"], "classes": config["architectures"], "own_program": "auto_map" in config, "library": config.get("transformers_version"),
            "files": [{"path": "config.json", "bytes": os.path.getsize(path), "sha256": archs._content(path)}], "tensors": tensors, "parameters": sum(math.prod(shape) for _, shape in tensors.values()), "bits": None}


# ---------------------------------------------------------------- a sitting

class _Failed(Exception):
    """An exam that is not passed: the step where it stopped, the reason, the tries until then."""

    def __init__(self, stopped: str, why: str, tries: int = 0):
        super().__init__(why)
        self.stopped, self.why, self.tries = stopped, why, tries


class Sittings:
    """The exams of one command. The judge's environment and the engine are looked for once, when the first exam needs them."""

    def __init__(self, config: dict, tools=None, note=print):
        self.config, self.tools, self.note = config, tools or archs.TOOLS, note
        self._programs = None

    def sit(self, name: str) -> dict:
        """Sit one exam from its beginning, and return its record, which is also `EXAM.json`. ArchError when nothing could be judged."""
        asked, folder = exam(name), os.path.join(root(), name)
        work, record, brain = os.path.join(folder, archs.WORK_DIR), os.path.join(folder, EXAM_FILE), drivers.brain(self.config) if asked["kind"] == "part" else None
        shutil.rmtree(work, ignore_errors=True)
        os.makedirs(work)
        shutil.copyfile(os.path.join(EXAMS, name, "config.json"), os.path.join(work, "config.json"))
        began, end = time.monotonic(), None
        try:
            tries = self._road(asked, source(name), work)
        except _Failed as failed:
            end, tries = failed, failed.tries
        finally:
            shutil.rmtree(os.path.join(work, "library"), ignore_errors=True)  # what was compiled of a part
        done = {"name": name, "kind": asked["kind"], "passed": end is None, "tries": tries, "seconds": round(time.monotonic() - began, 1), "stopped": end and end.stopped, "why": end.why if end else "", "brain": brain, "at": archs._now()}
        last = archs._read(record)
        if last:
            last = last["before"] if last["brain"] == brain else {key: value for key, value in last.items() if key != "before"}
        done["before"] = last
        fsio.write_json(record, done)
        return done

    def _road(self, asked: dict, published: dict, work: str) -> int:
        """The steps of a job, from the look to the judge's word, without those that need weights: the tries that it took. `_Failed` where the exam stops."""
        fsio.write_json(os.path.join(work, "SOURCE.json"), published)
        look = self._step("look", self.tools.look, published, work)
        found = [look["way"], look["part"]["block"] if look["part"] else None]
        if found != [asked["kind"], asked["block"]]:  # a model that has to wait and is said not to would have its program started next
            raise _Failed("look", "the look says %s, and it is %s: %s" % (*(" ".join(filter(None, one)) for one in (found, [asked["kind"], asked["block"]])), look["why"]))
        if asked["kind"] == "wait":
            return 0
        env, engine = self._installed(archs._read(os.path.join(work, "config.json")))
        maker, table = os.path.join(work, "maker"), os.path.join(work, "table.json")
        self._step("maker", self.tools.prepare, env, work, maker)
        if asked["kind"] == "part":
            self._step("search", self.tools.search, env, engine, maker, work)  # it fills what is no part, and cannot be right without it
            return self._part(asked, env, engine, maker, look, archs._read(table), work)
        search = self._step("search", self.tools.search, env, engine, maker, work, most=asked["most_tries"], seconds=asked["most_seconds"])
        if not search["passed"]:
            raise _Failed("search", _place(search["end"]), search["tries"])
        verdict = self._step("verdict", self.tools.verdict, env, engine, maker, table, os.path.join(work, "verdict"))
        if not verdict["passed"]:
            raise _Failed("verdict", verdict["message"], search["tries"])
        real = self.tools.on_the_real_names(archs._read(table), archs._read(os.path.join(work, "config.json")), published["tensors"])
        if misfits := self.tools.misfits(real, archs.as_its_class_reads_it(work, maker), published["tensors"]):
            raise _Failed("misfits", "; ".join(misfits), search["tries"])
        return search["tries"]

    def _part(self, asked: dict, env, engine, maker: str, look: dict, table: dict, work: str) -> int:
        """The part that the brain writes. `block` says that it passed by the judge's word on both small models."""
        try:
            written = self.tools.block(self.tools.Brain(self.config, work, note=self.note), env, engine, maker, look, table, work, most=asked["most_tries"], seconds=asked["most_seconds"])
        except archbrain.ERRORS as error:
            if getattr(error, "part_is_wrong", False):
                raise _Failed("block", str(error)) from None
            raise archs.ArchError("the brain did not sit the exam: %s" % error) from None
        if not written["passed"]:
            raise _Failed("block", _place(written["best"]), written["tries"])
        return written["tries"]

    @staticmethod
    def _step(name: str, call, *args, **more):
        try:
            return call(*args, **more)
        except ValueError as error:
            raise _Failed(name, str(error)) from None

    def _installed(self, config: dict) -> tuple:
        """The judge's environment, whose library must have the official class of the model, and the engine."""
        if self._programs is None:
            try:
                self._programs = self.tools.environment(), self.tools.engine(note=self.note)
            except (ValueError, OSError) as error:
                raise archs.ArchError(str(error)) from None
        env = self._programs[0]
        if archs.official_class(env, config) is None:
            raise archs.ArchError("transformers %s has no class for %s; run scripts/build-arch-env.sh" % (env.transformers, config["model_type"]))
        return self._programs


def root() -> str:
    return os.path.join(archs.archs_root(), EXAMS_DIR)


def _place(end: dict | None) -> str:
    """Where the numbers part, by a search or by the best body of a part."""
    if not end or end.get("error") is None:
        return "nothing that was tried gave a number"
    return "the numbers part by %.1e at layer %s, point %s" % (end["error"], end["layer"], end["point"])


# ---------------------------------------------------------------- the command

def chosen(asked: list[str], no_brain: bool) -> list[str]:
    """The exams to sit: those that were named, else all; without those that ask the brain when it is not to be asked."""
    known = names()
    if unknown := [name for name in asked if name not in known]:
        raise archs.ArchError("there is no exam %s; the exams are %s" % (", ".join(unknown), ", ".join(known)))
    left = [name for name in known if (not asked or name in asked) and not (no_brain and exam(name)["kind"] == "part")]
    if not left:
        raise archs.ArchError("every exam that was named asks the brain; leave --no-brain out")
    return left


def run(asked: list[str], config: dict, no_brain: bool = False, tools=None, note=print) -> list[dict]:
    """Sit the exams, one after the other, and return their records. ArchError when another process sits them, and when one could not be judged: those before it have their records."""
    left = chosen(asked, no_brain)
    if any(exam(name)["kind"] == "part" for name in left):
        try:
            drivers.brain(config)
        except drivers.DriverError as error:  # known before the first exam, not after the last
            raise archs.ArchError("%s; --no-brain sits the exams that ask it nothing" % error) from None
    os.makedirs(root(), exist_ok=True)
    with archs._locked(os.path.join(root(), archs.RUN_LOCK), "another process sits the exams; wait for it to end"):
        sittings, done = Sittings(config, tools, note), []
        for name in left:
            note("%s: %s" % (name, exam(name)["kind"]))
            done.append(sittings.sit(name))
        return done


def table(done: list[dict]) -> str:
    """The records as a person reads them: a row for each, then why those that are not passed stopped."""
    def ended(each: dict) -> str:
        return "%s, %d tries, %.1f s" % ("passed" if each["passed"] else "stopped at " + each["stopped"], each["tries"], each["seconds"])

    rows = [("name", "kind", "passed", "tries", "seconds", "stopped at", "brain", "before, with another brain")]
    rows += [(each["name"], each["kind"], "yes" if each["passed"] else "no", str(each["tries"]), "%.1f" % each["seconds"], each["stopped"] or "-", each["brain"] or "-",
              "%s: %s" % (each["before"]["brain"], ended(each["before"])) if each["before"] else "-") for each in done]
    wide = [max(map(len, column)) for column in zip(*rows)]
    return "\n".join(["  ".join(cell.ljust(width) for cell, width in zip(row, wide)).rstrip() for row in rows] + ["%s: %s" % (each["name"], each["why"]) for each in done if not each["passed"]])


def command(args) -> int:
    done = run(args.names, firemine_config.load(), args.no_brain, note=lambda line: print(line, flush=True))
    print(table(done))
    print("records: %s" % root())
    return 0 if all(each["passed"] for each in done) else 1

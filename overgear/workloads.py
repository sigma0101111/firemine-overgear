"""The workloads of a speed series and the frozen prompts they send.

A workload is a named list of requests: the calibration prompt (w1), Italian prose (w2), code (w5), one long
document (w4) and the unseen rotations (u2, u5), whose every request is a different prompt so no cache is flattered
by a repeat. The prompt files in prompts/ are frozen by SHA256SUMS: `plan_requests` reads every file through that
check and `verify_prompts` checks all of them, so a series never runs on a prompt that changed after it was frozen.

The probe `x3` is not a timing workload: its six requests are the first six an arm sends, they are never timed, and their answers (greedy,
not streamed, with logprobs) are what `exact` compares between two arms. A file is asked twice, cold and then cached, because the answers
of llama.cpp depend on what the server has seen (docs/multi-engine.md): a cold prompt and a cached one are different batches.

The workloads `cc` and `ccn` are of another kind, MESSAGES: the brain's own requests, under one name for the models of `nemochonk` and under the other for every other model (`BRAIN_WORKLOAD`). Its bodies are the requests that Claude Code sent the local model in the
exam sessions (`overgear.brainload` rebuilds them from the transcripts), and they hold Claude Code's system prompt and the files a session read,
so they are not in this repository: they live in the lab, `<lab>/workloads/<name>/NN.json`, and a SHA256SUMS beside them freezes them as
prompts/SHA256SUMS freezes the prompts. A request of the workload is one whole body, in file order; the arm posts it to the
engine's /v1/messages (arms.py), with `max_tokens` of the workload and greedy.

Warm-up. An engine that has just started has not yet adapted its expert cache to a kind of text: the first request of a rotation, and the first
body of `cc`, ran 15 to 21 % slower than the median of their arm on strata-q4 (the first `u2` hit its expert cache 82 % of the time against 94 %
on the second, the first `u5` 73 % against 90 %, the first `cc` 66 % against 87 %; on llama.cpp there is no such difference). A series that
compares arms by their medians must warm every arm the same way, so the first `warmup` requests of every workload are untimed: for a SERIES the
repeated prompt, for a ROTATION a prompt of its kind that is not in the rotation (`Workload.warm`: `italiano.txt` for the prose rotation, `code.txt`
for the code one, so that no request of the rotation is a repeat), for MESSAGES the first `warmup` frozen bodies (the rest follow as in a session:
each body reuses the cache of the one before). The long document `w4` has none by design: its first request reads the prompt.

Sampling. A greedy request sends "temperature": 0. A sampled request (SAMPLED_POLICY) sends no temperature, top_p
or top_k at all, so the engine applies the model card's own settings, as for any program
that names none, and a `seed` (`sampling_seed`: the same for the same prompt on every arm, so that two arms ask the engine the same
question). The request body is built by arms.py; this module only says what to ask.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

from firemine.bench import DECODE_PROMPT
from overgear import paths

PROMPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")

SAMPLED_POLICY = "omit"
# The seed of a sampled request is made of the first eight hexadecimal digits of the prompt's sha256 and lies in 1 .. SEED_MODULUS - 1: both engines read
# a `seed` as a 32-bit number and Strata takes a seed of 0 or less for none, and a seed that is a function of the prompt alone is the same on every arm
# of a series.
SEED_MODULUS = 2 ** 31

# How a workload turns into requests.
SERIES = "series"      # one prompt: `warmup` untimed requests, then `runs` timed ones
LONG = "long"          # one prompt: `w4_runs` timed requests, no warm-up (the first reads it, the others reuse its prefix)
ROTATION = "rotation"  # `warmup` untimed requests of `Workload.warm`, then one timed request per file in file order
PROBE = "probe"        # each file twice, cold then cached, none timed, always before every other request of the arm
MESSAGES = "messages"  # one request per frozen body of <lab>/workloads/<name>/, in file order, the first `warmup` untimed, posted to /v1/messages

# The lab's directory of the frozen bodies of the MESSAGES workloads: <lab>/workloads/<name>/NN.json and SHA256SUMS.
FROZEN_DIR = "workloads"
_BODY_FILE = re.compile(r"[0-9]+\.json")

# The file of an arm's directory that holds the answers of its probe (`arms.run_arm` writes it, `exact.load` reads it).
PROBE_FILE = "probe.json"


@dataclass(frozen=True)
class Request:
    workload: str
    prompt: str            # the text asked; for a workload of kind MESSAGES, the whole frozen body (the JSON of the request) as the file holds it
    max_tokens: int
    thinking: bool | None  # None: the model's default
    timed: bool            # False for a warm-up, which is sent and reported but never enters a median
    label: str = ""        # a probe request's name, "<file>-cold" or "<file>-cached", or the file of a frozen body, "NN.json"; empty for every other request


@dataclass(frozen=True)
class Workload:
    kind: str
    max_tokens: int
    thinking: bool | None
    prompt: str | None = None   # literal prompt text
    files: tuple[str, ...] = ()  # names in PROMPT_DIR
    warm: str | None = None     # a ROTATION's warm-up prompt, a name in PROMPT_DIR that is not one of its files


def _rotation(prefix: str) -> tuple[str, ...]:
    return tuple("%s_%02d.txt" % (prefix, number) for number in range(1, 11))


WORKLOADS: dict[str, Workload] = {
    "w1": Workload(SERIES, 128, None, prompt=DECODE_PROMPT),
    "w2": Workload(SERIES, 256, False, files=("italiano.txt",)),
    "w5": Workload(SERIES, 512, False, files=("code.txt",)),
    "w4": Workload(LONG, 128, False, files=("long64k.txt",)),
    "u2": Workload(ROTATION, 256, False, files=_rotation("u2"), warm="italiano.txt"),
    "u5": Workload(ROTATION, 512, False, files=_rotation("u5"), warm="code.txt"),
    "x3": Workload(PROBE, 128, False, files=("quick.txt", "code.txt", "italiano.txt")),
    "cc": Workload(MESSAGES, 1024, None),
    "ccn": Workload(MESSAGES, 1024, None),
}

# The prompt of w4 is a file of 240,106 bytes, about 89,000 tokens by the figure of arms.py (2.7 bytes per token); a tokenizer that
# cuts it finer gives more. A context that is shorter cannot hold it, and the arm would fail on its first request. The default
# workloads of the baseline leave w4 out below this context, 96 Ki tokens (about 10 % above that figure), and so does the confirm that `next` prints (`confirm_set`); named by hand with
# --workloads, w4 is kept at any context. It is a heuristic and its number is ours: the spec gives none.
W4_MIN_CONTEXT = 98304

# The workloads that `next` prints for a confirm and that `adopt` asks for: the user's own prose and code prompts (`stats.PRIMARY_WORKLOADS`, the ones a change is kept for) and `w1`, the
# prompt that the launcher's calibration asks at an adoption, which `adopt` holds the calibration to. The long prompt `w4` is added for a context that holds it (`confirm_set`): of the 38
# real A-B-B-A series with `u2` and `u5` evaluated, three had `w4` slower and were kept by a judged set that left it out.
CONFIRM_WORKLOADS = ("w1", "u2", "u5")


def confirm_set(context: int) -> list:
    """The workloads of the confirm that `next` prints for a campaign of this `context`: `CONFIRM_WORKLOADS` and, when the context holds the long prompt, `w4`."""
    return [*CONFIRM_WORKLOADS, *(["w4"] if context >= W4_MIN_CONTEXT else [])]


# The requests of `cc` and `ccn` are the same ones, frozen from the same transcripts. They were two workloads because each was frozen with the word of one chat
# template for the session's effort; an arm now asks in the words of the model that it measures, whatever the frozen body says (`overgear.arms._messages_body`).
# The two names stay because the figures of months are under them: `ccn` has those of the models of `nemochonk`, `cc` those of every other architecture.
BRAIN_WORKLOAD = {"nemochonk": "ccn"}
DEFAULT_BRAIN_WORKLOAD = "cc"


def _sums(directory: str | None = None) -> dict[str, str]:
    """File name -> sha256 from SHA256SUMS (the format of `sha256sum`) of `directory` (default prompts/)."""
    sums = {}
    with open(os.path.join(directory or PROMPT_DIR, "SHA256SUMS"), encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                digest, name = line.split()
                sums[name] = digest
    return sums


def _read(name: str, sums: dict[str, str], directory: str | None = None) -> str:
    """The text of <directory>/<name> (default prompts/), or ValueError when it is not frozen, is missing or differs from its sum."""
    if name not in sums:
        raise ValueError("%s is not in SHA256SUMS" % name)
    try:
        with open(os.path.join(directory or PROMPT_DIR, name), "rb") as handle:
            data = handle.read()
    except OSError:
        raise ValueError("%s is missing" % name) from None
    if hashlib.sha256(data).hexdigest() != sums[name]:
        raise ValueError("%s differs from SHA256SUMS" % name)
    return data.decode("utf-8")


def verify_prompts() -> None:
    """Check every listed prompt file and every file a workload uses; ValueError names each one that fails."""
    sums = _sums()
    names = sorted(set(sums) | {name for spec in WORKLOADS.values() for name in (*spec.files, *((spec.warm,) if spec.warm else ()))})
    problems = []
    for name in names:
        try:
            _read(name, sums)
        except ValueError as problem:
            problems.append(str(problem))
    if problems:
        raise ValueError("frozen prompts changed: " + "; ".join(problems))


def is_probe(request: Request) -> bool:
    """True for a request of the exactness probe: it is not timed, and its answer is kept (arms.py)."""
    return WORKLOADS[request.workload].kind == PROBE


def sampling_seed(request: Request) -> int:
    """The seed a sampled request carries: a positive number below SEED_MODULUS that is a function of the request's text alone, so that every arm of a
    series puts the same question to its engine (an engine that is given none draws a new one for each request, and two arms would sample two different
    answers to one prompt)."""
    return int(hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()[:8], 16) % (SEED_MODULUS - 1) + 1


def brain_workload(arch: str | None) -> str:
    """The workload of the brain's own requests for a model of GGUF architecture `arch`: `ccn` for `nemochonk`, `cc` for any other."""
    return BRAIN_WORKLOAD.get(arch, DEFAULT_BRAIN_WORKLOAD)


def check_brain_workload(name: str, arch: str | None) -> None:
    """ValueError, with the workload to use in its sentence, when `name` is a workload of the brain's requests (`cc`, `ccn`) and the figures of a model of GGUF
    architecture `arch` are under the other. Any other workload, and an unknown `arch` (None: no model is known), pass."""
    if arch is None or name not in (DEFAULT_BRAIN_WORKLOAD, *BRAIN_WORKLOAD.values()):
        return
    right = brain_workload(arch)
    if name != right:
        raise ValueError("workload %s is not the one of a model of architecture %s, whose figures are under %s: use %s%s" % (
            name, arch, right, right, "" if frozen_exists(right) else " (not frozen yet: `scripts/overgear workload freeze %s <transcript>... --arch %s`)" % (right, arch)))


def frozen_exists(name: str) -> bool:
    """Whether `<lab>/workloads/<name>/` has a body: the directory is not read through SHA256SUMS here, `verify_frozen` does that."""
    try:
        return any(_BODY_FILE.fullmatch(file) for file in os.listdir(frozen_dir(name)))
    except OSError:
        return False


def is_messages_workload(name: str) -> bool:
    """True when the workload `name` is of the kind MESSAGES (a workload that does not exist is not)."""
    return name in WORKLOADS and WORKLOADS[name].kind == MESSAGES


def is_messages(request: Request) -> bool:
    """True for a request of a MESSAGES workload: its `prompt` is a whole request body, which the arm posts to /v1/messages (arms.py)."""
    return WORKLOADS[request.workload].kind == MESSAGES


# ------------------------------------------------------------------ the frozen bodies of a MESSAGES workload

def frozen_dir(name: str) -> str:
    """Where the bodies of the MESSAGES workload `name` are frozen: `<lab>/workloads/<name>/`."""
    return os.path.join(paths.lab_root(), FROZEN_DIR, name)


def _body_order(name: str) -> tuple:
    stem = name.split(".")[0]
    return (0, int(stem), name) if _BODY_FILE.fullmatch(name) else (1, 0, name)


def _frozen(name: str) -> list[tuple[str, str]]:
    """(file name, text) of every frozen body of the MESSAGES workload `name`, in file order (by number), each read through the directory's SHA256SUMS.
    ValueError, naming every file that fails, when the workload is not frozen (no body), SHA256SUMS is missing or is not in the format of
    `sha256sum`, a body is missing, changed or has no sum, a listed file is not a numbered body, or a body is not a JSON object with `messages`."""
    if name not in WORKLOADS or WORKLOADS[name].kind != MESSAGES:
        raise ValueError("workload %s is not a workload of frozen requests" % name)
    directory = frozen_dir(name)
    try:
        listed = os.listdir(directory)
    except OSError:
        listed = []
    if not any(_BODY_FILE.fullmatch(file) for file in listed):
        raise ValueError("workload %s is not frozen: %s holds no body; freeze it from Claude Code's transcripts with `scripts/overgear workload freeze %s "
                         "<transcript>... --arch <architecture of the model that answered>`" % (name, directory, name))
    try:
        sums = _sums(directory)
    except OSError:
        raise ValueError("workload %s: SHA256SUMS is missing in %s" % (name, directory)) from None
    except ValueError:
        raise ValueError("workload %s: SHA256SUMS in %s is not in the format of sha256sum (`<digest>  <file>` on each line)" % (name, directory)) from None
    problems, found = [], []
    for file in sorted({file for file in listed if _BODY_FILE.fullmatch(file)} | set(sums), key=_body_order):
        try:
            if not _BODY_FILE.fullmatch(file):
                raise ValueError("%s is not a body (NN.json)" % file)
            text = _read(file, sums, directory)
            try:
                body = json.loads(text)
            except ValueError:
                raise ValueError("%s is not JSON" % file) from None
            if not isinstance(body, dict):
                raise ValueError("%s is not a JSON object" % file)
            if not isinstance(body.get("messages"), list):
                raise ValueError("%s has no messages" % file)
            found.append((file, text))
        except ValueError as problem:
            problems.append(str(problem))
    if problems:
        raise ValueError("workload %s: %s" % (name, "; ".join(problems)))
    return found


def verify_frozen(name: str) -> None:
    """Check the frozen bodies of the MESSAGES workload `name` as `plan_requests` reads them (`_frozen`): ValueError names each file that fails.
    A series that names the workload is refused when it is made, and an arm that runs it, before its engine starts."""
    _frozen(name)


def frozen_effort(name: str, digest: str) -> str | None:
    """The effort (`output_config.effort`) that the session asked for in the frozen body of the MESSAGES workload `name` whose sha256 is `digest`, the `prompt_sha` of the
    request that an arm made of it. None for a body that names none and for one that the lab does not have, or no longer as it was."""
    directory = frozen_dir(name)
    try:
        sums = _sums(directory)
        body = json.loads(_read({known: file for file, known in sums.items()}.get(digest, ""), sums, directory))
    except (OSError, ValueError):
        return None
    return (body.get("output_config") or {}).get("effort")


def _probe(name: str, spec: Workload, sums: dict[str, str]) -> list[Request]:
    """Each file of the probe asked twice, cold then cached, none of them timed; the label is the file's name without its extension."""
    requests = []
    for file in spec.files:
        prompt = _read(file, sums)
        for state in ("cold", "cached"):
            requests.append(Request(name, prompt, spec.max_tokens, spec.thinking, False, "%s-%s" % (file.rsplit(".", 1)[0], state)))
    return requests


def plan_requests(names: list[str], runs: int, warmup: int, w4_runs: int) -> list[Request]:
    """The requests of the named workloads, in the order given, except that the probe's, whatever its place in `names` and however often
    it is named, come first: they must be the first requests a fresh server receives, a warm-up included. The first `warmup` requests of a
    workload are untimed (see the module's docstring: the repeated prompt of a SERIES, `Workload.warm` for a ROTATION, the first bodies of MESSAGES,
    of which at least one stays timed); the long document has none. Unknown names, and counts that cannot be run, raise ValueError."""
    if runs < 1 or warmup < 0 or w4_runs < 1:
        raise ValueError("need runs >= 1, warmup >= 0 and w4_runs >= 1, got runs=%d warmup=%d w4_runs=%d" % (runs, warmup, w4_runs))
    sums = _sums()
    for name in names:
        if name not in WORKLOADS:
            raise ValueError("unknown workload %r (known: %s)" % (name, ", ".join(WORKLOADS)))
    requests: list[Request] = []
    for name in dict.fromkeys(names):
        if WORKLOADS[name].kind == PROBE:
            requests += _probe(name, WORKLOADS[name], sums)
    for name in names:
        spec = WORKLOADS[name]
        if spec.kind == PROBE:
            continue
        if spec.kind == MESSAGES:
            bodies = _frozen(name)
            untimed = min(warmup, len(bodies) - 1)
            requests += [Request(name, body, spec.max_tokens, spec.thinking, number >= untimed, file) for number, (file, body) in enumerate(bodies)]
            continue
        prompts = [spec.prompt] if spec.prompt is not None else [_read(file, sums) for file in spec.files]
        if spec.kind == SERIES:
            sent = [(prompts[0], False)] * warmup + [(prompts[0], True)] * runs
        elif spec.kind == LONG:
            sent = [(prompts[0], True)] * w4_runs
        else:
            sent = [(_read(spec.warm, sums), False)] * warmup + [(prompt, True) for prompt in prompts]
        requests += [Request(name, prompt, spec.max_tokens, spec.thinking, timed) for prompt, timed in sent]
    return requests

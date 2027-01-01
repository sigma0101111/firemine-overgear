"""`enginetable`: the engines that overgear works on, each described once, as data. The other modules read their own tables from here (`trees.FAMILIES`, `adaptercheck.FAMILY_ENGINES`, `bumpfile.TAG_PATTERNS`,
`scout.engine_family`, `arms.ISOLATION_OPTIONS`, `profile.COMPANIONS`, `mend.PROGRAMS`), so a new engine is an entry here and not a search for every place that names one.

A `Family` is what one build script builds from one checkout at one pin with one directory of patches. An `Engine` is one program of it, by the name that the launcher's configuration and a campaign's arm give it.

**To add an engine:** its `Family` (unless a family that is here builds it) and its `Engine`; the adapter in `firemine/engines`; then run `python3 -m unittest tests.overgear.test_enginetable`, which says what is
missing. What is code and not data stays in its own module, and each is needed only when the engine is to have it: how its log is read (`logs`), how its adapter's arguments are listed (`flags._ARGV`), its settings
(`overgear/knobs/<engine>.json` and `knobs.ADAPTERS`), how its answers are compared with the reference (`numerics`, or a command of its own as `ncnumerics` is), its table of findings (`overgear/findings/`).

This module imports nothing of overgear and reads no file.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The two servers: `llama-server`, and the Python server of a Strata checkout with an engine behind it. The server says how a log is read, what the engine answers of its context and where its arguments go.
LLAMA, STRATA = "llama", "strata"
# How the pin of a family moves: `overgear bump` moves it to a newer release; nothing does, because its patches are overgear's own and written for the release it is at; or a person does, after the review
# of a stranger's code is written in the README of the family's patches (a commit with no row there is never built).
BY_BUMP, NEVER, BY_REVIEW = "bump", "never", "review"
LLAMA_RELEASE, STRATA_RELEASE = r"^b\d+$", r"^v\d+\.\d+\.\d+$"


@dataclass(frozen=True)
class Family:
    name: str
    server: str
    checkout: str  # in the cache directory of firemine
    script: str  # in `scripts/`; its `PIN=` is the pin
    patches: str  # in `scripts/`
    release: str  # the tags of its upstream that are releases
    moves: str = BY_BUMP
    mirror: str | None = None  # the name of the scout's mirror, for families of one upstream; None: the family's own name
    patch_table: tuple[str, str] | None = None  # the document and the heading of the section with the table of its patches, whose rows go by number; None: the README beside the patches, by name
    requirements: str | None = None  # the file of its checkout with the Python packages that its build installs
    environment: str | None = None  # the family whose script makes the Python environment that its server runs in, with `--python`; None: its server is no Python program
    unit_test: str | None = None  # the program of its unit tests, in the build directory


@dataclass(frozen=True)
class Engine:
    name: str
    family: str
    backend: str | None = None  # llama.cpp's: `vulkan` or `hip`
    exe: str = ""  # a Strata engine's program, in the build directory
    record_key: str = "exe"  # what the record of a variant calls that program (`VARIANT.json`, `binaries`)
    planned_options: tuple[str, ...] = ()  # the start options of its adapter that an arm may not name, because the matrix or the launcher sets them (`arms`)
    switches: tuple[str, ...] = ()  # the flags that name a file for the other Strata engines and are a switch for this one
    uncounted_drafts: tuple[str, ...] = ()  # the flags that make it write drafts which its counts leave out, when their value is not 0
    isolation: dict = field(default_factory=dict)  # the options that an arm sets so that a run does not depend on the runs before it, unless the arm names them
    row_options: dict = field(default_factory=dict)  # options that only the matrix's row gives a start, with a value that shows the flags that the adapter writes for them (`flags`)
    loggers: tuple[tuple[str, dict], ...] = ()  # each companion of a profile: the suffix of its name and the variables it adds (`profile`)
    experiments: str | None = None  # the engine whose table of experiments it uses (`overgear/families/<engine>.json`)


# The loggers read whether a variable is there, not its value (`GGML_VK_PERF_LOGGER=0` turns the logger on): they are set to 1 and never to 0.
_VULKAN_LOGGERS = (("perf", {"GGML_VK_PERF_LOGGER": "1"}), ("conc", {"GGML_VK_PERF_LOGGER": "1", "GGML_VK_PERF_LOGGER_CONCURRENT": "1"}))
_STRATA_LOGGERS = (("timing", {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1"}),
                   ("stages", {"STRATA_DECODE_TIMING": "1", "STRATA_DRAFT_LOG": "1", "STRATA_VERIFY_PROFILE": "1"}))

FAMILIES: dict[str, Family] = {family.name: family for family in (
    Family("llama", LLAMA, "llama.cpp-upstream", "build-llama.sh", "llama-patches", LLAMA_RELEASE, mirror="llama", patch_table=("docs/multi-engine.md", "## llama.cpp patches")),
    Family("llama-next", LLAMA, "llama.cpp-next", "build-llama-next.sh", "llama-next-patches", LLAMA_RELEASE, mirror="llama"),
    Family("llama-fm", LLAMA, "llama.cpp-fm", "build-llama-fm.sh", "llama-fm-patches", LLAMA_RELEASE, moves=NEVER, mirror="llama"),
    Family("strata", STRATA, "strata", "build-strata.sh", "strata-patches", STRATA_RELEASE, requirements="terminal/requirements.txt", environment="strata"),
    Family("strata-q4", STRATA, "strata-q4", "build-strata-q4.sh", "strata-q4-patches", STRATA_RELEASE, requirements="terminal/requirements.txt", environment="strata-q4"),
    Family("strata-nemochonk", STRATA, "strata-nemochonk", "build-strata-nemochonk.sh", "strata-nemochonk-patches", STRATA_RELEASE, moves=BY_REVIEW, environment="strata-q4",
           unit_test="nc_unit_test"),
)}

ENGINES: dict[str, Engine] = {engine.name: engine for engine in (
    Engine("llama-vulkan", "llama", "vulkan", loggers=_VULKAN_LOGGERS, experiments="llama-vulkan"),
    Engine("llama-hip", "llama", "hip"),
    Engine("llama-next-vulkan", "llama-next", "vulkan", loggers=_VULKAN_LOGGERS, experiments="llama-vulkan"),
    Engine("llama-next-hip", "llama-next", "hip"),
    Engine("llama-fm-vulkan", "llama-fm", "vulkan", loggers=_VULKAN_LOGGERS, experiments="llama-vulkan"),
    Engine("llama-fm-hip", "llama-fm", "hip"),
    Engine("strata", "strata", exe="strata", planned_options=("kv", "gpu"), loggers=_STRATA_LOGGERS),
    Engine("strata-inkling", "strata", exe="src/inkling2/strata-inkling", record_key="inkling_exe", planned_options=("gpu",)),
    Engine("strata-q4", "strata-q4", exe="strata", planned_options=("kv", "gpu"), row_options={"resident_experts": True, "conversation_cache_mib": 1024}, loggers=_STRATA_LOGGERS,
           experiments="strata-q4"),
    # `--mtp 1` and `--mtp 0` are the switch of the model's own MTP block. `--lookup N` takes drafts from the text already written, and the engine's `DONE` line, which the server reads, has only those
    # of the MTP block. Its expert profile is a file that a run writes and the next one reads (which experts go to the card first).
    Engine("strata-nemochonk", "strata-nemochonk", exe="strata-nemochonk", switches=("--mtp",), uncounted_drafts=("--lookup",), isolation={"expert_profile": "off"},
           row_options={"kv": "q4_0", "vram_reserve_mib": 512}),
)}


def of_family(family: str) -> tuple[str, ...]:
    """The names of the engines that the family builds, the main one first."""
    return tuple(engine.name for engine in ENGINES.values() if engine.family == family)


def with_server(server: str) -> tuple[str, ...]:
    """The names of the families of one server (`LLAMA` or `STRATA`)."""
    return tuple(family.name for family in FAMILIES.values() if family.server == server)


def that_move(how: str) -> tuple[str, ...]:
    """The names of the families whose pin moves so (`BY_BUMP`, `NEVER` or `BY_REVIEW`)."""
    return tuple(family.name for family in FAMILIES.values() if family.moves == how)

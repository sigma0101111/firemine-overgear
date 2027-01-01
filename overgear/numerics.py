"""Phase 9, numerics: teacher-forced KL20 for every change that alters the answers. llama.cpp arms are scored against the file's own CPU
reference; strata-q4 arms are scored against the base itself, by the engine's own teacher forcing (`strata-q4`, below).

- `numerics <slug> --base <arm.json> --arm <arm.json> [--arm ...] [--name N]` takes the base arm and the arms that change something, as files, checks that
  each can be measured, writes `numerics/PLAN.json` and `numerics/RULES.json` in the dossier, starts the phase and submits `numerics-run <slug>`
  as a job. llama.cpp arms and strata-q4 arms are measured (strata-inkling and strata: `numerics for <engine> is not built: the engine has no
  STRATA_FOLLOW`). For llama.cpp, `ref_tool` scores the target
  model, in-process, with the K/V type, flash attention, ubatch, experts on the CPU, expert cache, verification window (`--spec-draft-n-max` + 1), repacking
  (`-nr` absent) and environment of the arm, so an arm that differs from the
  base in any other word of its command line (a drafter, a thread count) is refused (`ref_args`), and so is one whose smaller ubatch is the only difference when both
  ubatches hold every prompt (`check_ubatch`: its numbers would be the base's). An arm with a larger ubatch than the base, or with larger steps for a short context (`short_ubatch`, which the tool's libllama takes from the
  environment: `tool_env`), is scored on one long prompt more (`long_prompt`), which its wider batches cut as the
  base's do not, and is judged on it alone too (`_judge_long`). An arm may run a variant (`overgear.variants`):
  the pinned `ref_tool` is linked with a RUNPATH, so `LD_LIBRARY_PATH` names the variant's directory of libraries and the tool loads the variant's
  libllama and libggml (`_plan_entry`); a variant whose tree changes `include/llama.h` or a `ggml/include/*.h` is scored by a `ref_tool` that is compiled from its
  own tree (`variant_tool`), because the pinned tool was compiled against the pinned headers and the two would disagree about the structures they pass. The CPU
  reference is the pinned tool's and the pinned build's whatever the arms run.
  `prove` makes the same for one arm against one base in the caller's process, for a winner of `improve`.
  With `--name numerics-<word>` the plan is a measurement of its own: it is made in the directory of that name, it is not the campaign's phase 9
  (it starts none and needs none closed), and `numerics-run <slug> --name <name>` reads it; the batch runner makes one for each faster variant
  (`write_plan`, `run(held=True)`).
- `numerics-run <slug>` is the job. Every step writes one file and is skipped when the file exists, so a job that was killed or failed is run
  again to continue:
  1. `ids.jsonl`: the token ids of each prompt, from llama-server itself on the CPU only (`make_ids`): its chat template and its tokenizer, and
     a check that the ids are what the server reads for the same chat request. Before the first prompt the server's `/props` (compared with the GGUF header's
     template) says whether the template has a switch that turns thinking off, and `THINKING.json` records it (`overgear.thinking`): the prompts are rendered with the
     switch when there is one and with nothing when there is none;
  2. `ref-gen.tsv`: the reference's greedy continuation of each prompt, on the CPU (merged into `ids.jsonl` as `cont`). For a model that thinks whatever the request
     says (Mistral 5 Nano) it goes past the closing marker, up to `THOUGHT_TOKENS_MAX` tokens of thought (`ref_tool` closes a thought that is longer) and then `kl.continuation_tokens`
     of answer, and the report has the thought and the answer as two groups (`thinking.closes`, `kl.by_part`);
  3. `ref.tsv`: the reference's distributions at every position of prompt and continuation, on the CPU, in one batch;
  4. in a GPU hold: `floor-batch.tsv` and `floor-decode.tsv` (the same file on the GPU, in one batch and token by token: two correct engines),
     then `arm-<name>.tsv` for the base and each arm, token by token with the arm's own flags;
  5. `NUMERICS.json` and `NUMERICS.md`: the floor, the base and the gate (`overgear.kl.gate`) of each arm against the base, what each arm was held to (the checks,
     the limits and their rules, the floor's spread, the gate applied to the floor's own two runs) and what was scored (thinking). A limit of the gate that a plan sets
     differently from the default needs its reason in the rules' `notes` (`check_limit_reason`). Made again from the files at every run.
  The first three steps (`reference_steps`, which `duel-run` runs too) and the ids server run with every GPU hidden (`CPU_ONLY_ENV`) and outside the GPU
  hold: they neither take the card nor start the runtime on it. They are the CPU reference, which is a function of the model's file: when another plan of the file made it, in this campaign or in
  another one, the job copies its files and makes none of them (`take_reference`; `REFERENCE-FROM.json` and the report say from where). Exit code 0 when every arm passes, 5 when one fails, 1 on an error.
  A run that goes on from files must be of the engine that made them: `ENGINE.json` has the sha256 of what makes the numbers (`engine_identity`: the tool, the pinned build, each variant, a strata-q4 plan's
  engine too), written before the first step and compared at every start, before each step and before the report (`check_engine`). An engine that was built again in between, as `bump adopt` does, is refused:
  the report would judge arms of one engine against a reference and a base of another. So the reference is taken only from a plan whose `ENGINE.json` names the tool and the pinned build of now.
- A strata-q4 plan is run by the engine itself (`_run_strata`), because there is no `ref_tool` for it and no second program that reads its pack: the engine's
  own switches (`STRATA_DUMP_TOKENS_DIR`, `STRATA_FOLLOW_DIR`, `STRATA_FOLLOW_LOGPOS`, `STRATA_LOGPOS_TOPK` of `engine/src/program/generate.cpp`) make it write a
  continuation, follow one, and print the distribution it gives at each position of it. Every run is one start of the arm's engine (`arms.run_arm` with a
  `session`) in the reproducible mode of engines/README.md (`REPRODUCIBLE_ENV`, `REPRODUCIBLE_ARGS`), in the GPU hold: `dump` (the base answers each prompt
  greedily and the engine dumps its tokens into `tokens/`), then `base` and `floor` (the base twice, forced with them: the first is the reference of every
  other run, the second is the floor, the noise of the engine) and `arm-<name>` for each arm. `strata_rows` reads a run's rows as the rows of `ref_tool`, and the
  gate is the same `overgear.kl.gate`, the floor taking the place of the base; a floor of exactly 0 (the base repeated itself bit for bit) has no scale, so the gate
  then asks the absolute limits of the rules (`kl.zero_floor_kl_max`, `kl.zero_floor_top1_min_pct`) of each arm. A flag or a variable of the arm's own wins over the mode's, and an arm may not set the
  variables of the measurement. The report says, for each arm, whether it is `exact` (bitwise the base) and whether its expert cache held the base's number of
  experts (`bitwise_word`): engines/README.md makes the same number a condition of a result claimed to be bitwise.

Every process the module starts (the ids server, `ref_tool`) leads a process group of its own and is stopped by that group on an error and on
SIGTERM (`jobs.sigterm_unwinds`; a job has it already).
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import dataclasses
import glob
import hashlib
import http.client
import json
import math
import os
import re
import shutil
import struct
import subprocess
import time
from collections.abc import Callable

from firemine import config as firemine_config
from firemine import engines as firemine_engines
from firemine.engines.base import LOOPBACK
from firemine.supervisor import free_port
from overgear import arms, cli, deep, fsio, gate, handoff, jobs, kl, launcher, logs, paths, phases, powerlog, rules, series, thinking, trees, variants, workloads
from overgear.campaign import COMMAND_LINES, REPORT_STEPS, Campaign
from overgear.common import markdown_table, say as _say
from overgear.fsio import sha256_of as _sha256_of

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The reference tool of each llama.cpp engine (`trees.LLAMA_ENGINES`), the library it is linked to and its source: `scripts/build-ref-tool.sh <family> <flavour>`
# builds the tool into `build-ref-tool/<family>/<flavour>/` against the checkout and the build of that family (`build-llama/`, `build-llama-next/` or `build-llama-fm/`), and it is
# current when it is newer than both. Each family has a tool of its own: it is compiled against the headers of one llama.cpp and loads the libraries of that one.
REF_TOOL = {engine: os.path.join(REPO_ROOT, "build-ref-tool", family, flavour, "ref_tool") for engine, (family, flavour) in trees.LLAMA_ENGINES.items()}
LIBLLAMA = {engine: os.path.join(REPO_ROOT, "build-" + family, flavour, "bin", "libllama.so") for engine, (family, flavour) in trees.LLAMA_ENGINES.items()}
REF_SOURCE = os.path.join(REPO_ROOT, "overgear", "ref_tool", "ref_tool.cpp")

# The frozen prompts the numbers are made of (overgear/prompts): the three of the probe and the calibration prose and math, and the unseen
# rotations of prose and code. A prompt is named by its file's stem.
PROMPTS = ("quick.txt", "italiano.txt", "code.txt", "math.txt") + tuple("u2_%02d.txt" % number for number in range(1, 11)) + \
    tuple("u5_%02d.txt" % number for number in range(1, 11))

# What hides every GPU from a process, for the steps that run on the CPU: the Vulkan backend of ggml lists the devices of
# `GGML_VK_VISIBLE_DEVICES` and an empty list leaves it none (`ggml-vulkan.cpp`, `ggml_vk_instance_init`, "Emulate behavior of
# CUDA_VISIBLE_DEVICES": the variable is read when it is set at all, and the loop over its numbers finds none); `-1` names no device for the HIP
# runtime and for ROCr, and ggml's HIP backend then finds no device and stays out (`ggml_cuda_init` returns an empty list when the device count
# fails). The CPU steps therefore never start a GPU runtime, so they need no GPU hold.
CPU_ONLY_ENV = {"GGML_VK_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}

# The text that a prompt longer than the widest batch is cut from (overgear/prompts; w4's), the directory of a plan that holds its reference, and the file of every prompt of such a plan for the runs on the card.
LONG_TEXT, LONG_DIR, SCORE_ALL = "long64k.txt", "long", "score-all.tsv"
NUMERICS_DIR = "numerics"
# The name of a plan's directory: `numerics` (phase 9) or `numerics-` and words, so that it is never another directory of the dossier (`series`, `jobs`, ...).
NAME_PATTERN = re.compile(r"numerics(?:-[a-z0-9]+)*")
PLAN_FILE, RULES_FILE = "PLAN.json", "RULES.json"
IDS_FILE, GEN_IN, GEN_FILE, SCORE_IN, REF_FILE = "ids.jsonl", "gen-in.tsv", "ref-gen.tsv", "score-in.tsv", "ref.tsv"
PLACEMENT_FILE = "PLACEMENT.json"
# What made the files of the run (`engine_identity`), and in it the two parts of a llama.cpp engine that the CPU reference is made by, whatever the arms run (`reusable_reference`).
ENGINE_FILE = "ENGINE.json"
TOOL_PART, BUILD_PART = "ref_tool", "the pinned build"
# Where the reference of a plan was taken from, when another plan had made it (`take_reference`): `{"reference": <directory>, "long": <directory>}`, a part that was not taken left out. A duel has one too.
FROM_FILE = "REFERENCE-FROM.json"
# What the chat template says about thinking (`overgear.thinking`), recorded when the ids are made: the requests' `chat_template_kwargs`, the markers of the reasoning with
# their ids, and how the reference's continuation is generated (`reference_steps`).
THINKING_FILE = "THINKING.json"
# For a model whose template cannot turn thinking off: the most tokens of thought, the opening marker among them, that the reference may write. `ref_tool` writes the closing marker of a
# thought that has as many (`--thought`), so its answer is scored too. `kl.continuation_tokens` of the rules is the answer that follows the marker.
THOUGHT_TOKENS_MAX = 1024
OUTSIDE, INSIDE = "outside the hold", "inside the hold"
FLOOR_BATCH, FLOOR_DECODE = "floor-batch.tsv", "floor-decode.tsv"
# `numerics-run`'s exit code when the run finished and an arm does not pass the gate (the job is recorded failed: read NUMERICS.md).
NOT_PASSED_CODE = 5

# The server that makes the ids: a context for any prompt of the set, and how long its load may take (a 37 GB file from a cold disk, on the CPU).
IDS_CONTEXT = 8192
READY_TIMEOUT_S = 1800.0
READY_POLL_S = 0.5
REQUEST_TIMEOUT_S = 1800.0
# How often the memory guard samples a process that loads the model (`gate.Guard`'s own default).
GUARD_PERIOD_S = 5.0
# `ref_tool`'s own context (`--ctx`, the batch too): a prompt and its continuation are one decode.
REF_CONTEXT = 4608
# The cache types `ref_tool --ctk` and `--ctv` take, and the values of `--fa`.
REF_KV_TYPES = ("f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1")
REF_FA = ("on", "off", "auto")
# The ubatch that ref_tool and llama-server use when none is given.
REF_UBATCH = 512
# The larger steps for a prompt in a short context (`scripts/llama-patches`, 0048): the libllama that `ref_tool` runs reads them from the environment, as llama-server's does.
STEPS_ENV = "LLAMA_UBATCH_SHORT"
# An arm needs workloads; numerics runs none.
PLACEHOLDER_WORKLOADS = ["w1"]

# strata-q4: the one Strata engine whose numerics is built. Upstream's engine has the measurement switches (`STRATA_FOLLOW*`, `STRATA_LOGPOS*`) in
# `engine/src/program/generate.cpp` and `engine/src/core/verify.cpp` of its checkout; strata-inkling is a separate engine (`engine/src/inkling2`) with none.
STRATA_ENGINE = "strata-q4"
NO_FOLLOW = "numerics for %s is not built: the engine has no STRATA_FOLLOW"
# strata-nemochonk has a check of its own, `overgear.ncnumerics`, and this command is not it: the refusal names the command that is.
OWN_CHECK = {"strata-nemochonk": "numerics of %s are `scripts/overgear ncnumerics <slug> --arm <arm.json>` (overgear/docs/procedure/09-numerics.md): this command judges llama.cpp "
                                 "and strata-q4 arms, and a phase 9 that is skipped or decided without that check leaves `adopt` refusing the engine"}
# The reproducible mode of engines/README.md ("How to verify a change"), laid under every run of a strata-q4 plan: the CPU kernel does not depend on the tokens per
# expert, the prompt does not use CPU experts, no prompt cache, no adaptive swaps, no PCIe share. `--expert-cache` is the arm's own (the adapter's `auto`, or the arm's
# option). The words come BEFORE the arm's own `config_patch` words, so an arm that sets one of them (the knob `adapt_swaps`) is measured with its value: the engine takes the
# last of a repeated flag and the patch's variables win.
REPRODUCIBLE_ENV = {"STRATA_IQ_MT_MIN": "1", "STRATA_PREFILL_CPU_SHARE": "0"}
REPRODUCIBLE_ARGS = ["--prompt-cache", "0", "--adapt-swaps", "0", "--pcie-frac", "0"]
# The variables of the measurement itself: the numerics set them, so an arm may not.
OWN_ENV = ("STRATA_FOLLOW", "STRATA_FOLLOW_DIR", "STRATA_FOLLOW_LOGPOS", "STRATA_LOGPOS", "STRATA_LOGPOS_TOPK", "STRATA_DUMP_TOKENS_DIR")
# The runs of a strata-q4 plan, which are also the names of their arms' directories (`arms/<run>/`) and of their files: `dump` writes the reference tokens, `base` is
# the base forced with them (the reference of every other run), `floor` the base again, `arm-<name>` each arm.
RUN_DUMP, RUN_BASE, RUN_FLOOR = "dump", "base", "floor"
TOKENS_DIR, DUMP_FILE, ARMS_DIR = "tokens", "dump.json", "arms"
LOGPOS_SUFFIX, SPANS_SUFFIX = ".logpos", ".spans.json"
# The columns of a row of STRATA_FOLLOW_LOGPOS before the `id:logprob` pairs (`Verifier::window_logprobs`): position, forced token, its logprob, argmax, its logprob, whether
# they are the same, the logprob of the extra id (`<|im_end|>`), the forced token's logprob without it.
LOGPOS_FIELDS = 8

# The headers `ref_tool` is compiled against (`scripts/build-ref-tool.sh`: `-I include -I ggml/include`), in the pinned checkout and in a variant's tree:
# `include/llama.h` and every `*.h` of `ggml/include`.
LLAMA_H = os.path.join("include", "llama.h")
GGML_INCLUDE = os.path.join("ggml", "include")

REF_EXIT = {2: "an option or a value that ref_tool does not take", 3: "no GPU device matches --gpu-match", 4: "the model did not load",
            5: "the context could not be made", 6: "a decode failed"}


class NumericsError(ValueError):
    pass


ERRORS = phases.ERRORS + (NumericsError, kl.KLError)


# ------------------------------------------------------------------ the arm's flags for ref_tool

# The words of llama-server's command line that ref_tool takes, by every spelling (llama.cpp reads `_` as `-` in a `--` word), and what they become.
_MAPPED = {"-ctk": "--ctk", "--cache-type-k": "--ctk", "-ctv": "--ctv", "--cache-type-v": "--ctv", "-fa": "--fa", "--flash-attn": "--fa",
           "-ub": "--ubatch", "--ubatch-size": "--ubatch", "--n-cpu-moe": "--cpu-moe", "-ncmoe": "--cpu-moe",
           "--moe-cache-mib": "--moe-cache-mib", "--moe-cache-cpu-share": "--moe-cache-cpu-share"}
# The words that become something other than the same option of ref_tool. `--no-repack` (`-nr`) is the absence of `--repack on`: llama-server repacks the weights its CPU backend
# computes unless it is told not to, ref_tool does not unless it is told to. A draft length is the width of the batch that verifies the drafts: `--spec-draft-n-max N` is
# `--window N + 1` (the batch has the last accepted token and N drafts, and every row of it has its logits), when drafts are on at all (`_DRAFT_ON`).
_NO_REPACK = ("-nr", "--no-repack")
_NOT_COMPUTED = ("-lm", "--load-mode", "-cram", "--cache-ram")
_DRAFT_LENGTH = "--spec-draft-n-max"
_DRAFT_ON = ("--spec-type", "-md", "--model-draft")
# The words that differ between two launches of the same arm: a free port is picked at each plan.
_ALWAYS_DIFFERENT = ("--port",)
# The draft's K/V type (`arms.DRAFT_KV_FLAGS`, by llama.cpp's spelling) is not compared: the adapter writes `-ctkd T -ctvd T` itself when the target's K/V type is
# not f16 and drafts are on, and `check_additions` forbids an arm to add them, so every quantized K/V arm of a model with drafts differs from its f16 base in them.
# They say which drafts are proposed, not what the target accepts (the target checks every draft), and `ref_tool` scores the target model only.
# The load mode (`-lm`, `--load-mode`) and the size of the prompt cache (`-cram`, `--cache-ram`) are not compared either: the first says where the weights that stay on the host
# live (pinned in RAM or mapped from the file), the second how much RAM the server keeps for the states of conversations it has left, and neither changes what is computed.
# The matrix writes `-lm none` into every row that has an expert cache, and sizes the prompt cache to what a pinned plan leaves of the RAM, so a base with no cache against an
# arm with one, or the reverse, differed in both.
_NUMBER = re.compile(r"-\d+(?:\.\d+)?")


def _spelling(word: str) -> str:
    """`word` as llama.cpp looks it up: in a `--` word every `_` is a `-`; `--flag=value` is cut at the `=`."""
    if not word.startswith("--"):
        return word
    return word.replace("_", "-").split("=", 1)[0]


def _is_flag(word: str) -> bool:
    return word.startswith("-") and len(word) > 1 and not _NUMBER.fullmatch(word)


def _groups(argv: list) -> list:
    """`(flag, values)` for each flag of a command line, the program that comes first left out: the flag as llama.cpp spells it, its values (the
    words up to the next flag, or the one after `=`)."""
    found, index = [], 1
    while index < len(argv):
        word = argv[index]
        index += 1
        if not _is_flag(word):
            found.append(("", (word,)))  # a word that belongs to no flag: kept as it is
            continue
        values = [word.split("=", 1)[1]] if word.startswith("--") and "=" in word else []
        while index < len(argv) and not _is_flag(argv[index]):
            values.append(argv[index])
            index += 1
        found.append((_spelling(word), tuple(values)))
    return found


def _compared(flag: str) -> bool:
    """Whether a flag of the command line is compared between the base and an arm: not the ones `ref_tool` takes (whatever they become), a port, the draft's K/V type, the load
    mode or the prompt cache's size."""
    return (flag not in _MAPPED and flag not in _ALWAYS_DIFFERENT and flag not in arms.DRAFT_KV_FLAGS and flag not in _NO_REPACK and flag != _DRAFT_LENGTH
            and flag not in _NOT_COMPUTED)


def _last(groups: list, ref_flag: str):
    """The value of the last use of the llama-server flags that become `ref_flag`, None when there is none."""
    found = None
    for flag, values in groups:
        if _MAPPED.get(flag) == ref_flag and values:
            found = values[0]
    return found


def _draft_window(groups: list, name: str) -> int | None:
    """The width of the batch that verifies the drafts of an arm (`--spec-draft-n-max` + 1), None when it has no drafts. NumericsError for drafts without a length on the command
    line (llama.cpp's own default is not known here) and for a length that is not a number."""
    if not any(flag in _DRAFT_ON for flag, _ in groups):
        return None
    found = next((values for flag, values in reversed(groups) if flag == _DRAFT_LENGTH and values), None)
    if found is None:
        raise NumericsError("%s: it has drafts (%s) and no %s: the width of the batch that verifies them is the default draft length of llama.cpp, which ref_tool does not know"
                            % (name, "/".join(_DRAFT_ON), _DRAFT_LENGTH))
    if not found[0].isdigit():
        raise NumericsError("%s: %s %s is not a number" % (name, _DRAFT_LENGTH, found[0]))
    return int(found[0]) + 1 if int(found[0]) > 0 else None


def ref_args(base: dict, arm: dict, name: str = "the arm") -> tuple:
    """(the options of `ref_tool`, the environment) that make `ref_tool` run the arm: from two planned launches (`arms.plan_launch`: `{"argv",
    "env_set", ...}`), the base's and the arm's. The arm's own `-ctk` and `-ctv` (the last of each) become `--ctk` and `--ctv`, `-fa` `--fa`,
    `-ub` and `--ubatch-size` `--ubatch`, `--n-cpu-moe` `--cpu-moe`, `--moe-cache-mib` and `--moe-cache-cpu-share` the same options of ref_tool (the expert cache that moves
    the experts kept on the CPU to the GPU: a cache of another size, or none, is another computation), `--spec-draft-n-max N` of an arm that has drafts `--window N + 1` (the
    width of the batch that verifies them: another width runs other kernels on some backends, so a patch to that path would read "same as base" token by token), and an arm
    without `-nr` (`--no-repack`) `--repack on`; a flag the arm does not have is left to ref_tool's default (the library's: f16 K/V, flash attention auto, ubatch 512, no
    cache, one token at a time, no repack). The environment is the arm's `env_set` (a value None removes the variable). The draft's K/V flags
    (`arms.DRAFT_KV_FLAGS`) are neither compared nor passed on.

    `ref_tool` scores the target model and nothing else, so a word of the command line that is not one of those and differs between the base and
    the arm (a draft model, a thread count, a flag one has and the other has not) cannot be measured: NumericsError naming it (`name` is the
    arm's). The base itself is `ref_args(base, base)`. A cache type or a flash attention mode that ref_tool does not take, and a number that is
    not one, are refused too."""
    mine, theirs = _groups(arm["argv"]), _groups(base["argv"])
    rest = collections.Counter(item for item in mine if _compared(item[0]))
    other = collections.Counter(item for item in theirs if _compared(item[0]))
    for flag, values in [item for item in mine if (rest - other)[item]] + [item for item in theirs if (other - rest)[item]]:
        raise NumericsError("%s: %s is not measurable by teacher forcing: ref_tool scores the target model with K/V type, flash attention, ubatch, "
                            "experts on the CPU, the expert cache, the width of the batch that verifies drafts, repacking and environment" % (name, flag or " ".join(values)))
    args = []
    for ref_flag in ("--ctk", "--ctv", "--fa", "--ubatch", "--cpu-moe", "--moe-cache-mib", "--moe-cache-cpu-share"):
        value = _last(mine, ref_flag)
        if value is None:
            continue
        if ref_flag in ("--ctk", "--ctv") and value not in REF_KV_TYPES:
            raise NumericsError("%s: K/V type %s is not one ref_tool takes (%s)" % (name, value, ", ".join(REF_KV_TYPES)))
        if ref_flag == "--fa" and value not in REF_FA:
            raise NumericsError("%s: flash attention %s is not one ref_tool takes (%s)" % (name, value, ", ".join(REF_FA)))
        if ref_flag in ("--ubatch", "--cpu-moe", "--moe-cache-mib") and not value.isdigit():
            raise NumericsError("%s: %s %s is not a number" % (name, ref_flag, value))
        if ref_flag == "--moe-cache-cpu-share" and not (re.fullmatch(r"\d+(?:\.\d+)?", value) and float(value) <= 1):
            raise NumericsError("%s: %s %s is not a share from 0 to 1" % (name, ref_flag, value))
        args += [ref_flag, value]
    window = _draft_window(mine, name)
    if window is not None:
        args += ["--window", str(window)]
    if not any(flag in _NO_REPACK for flag, _ in mine):
        args += ["--repack", "on"]
    return args, dict(arm["env_set"])


# What `floor_args` keeps of the base's options: the experts on the CPU, which a model that is larger than the card needs to run at all, and whether the CPU backend repacks the
# weights it computes, which is the kernel those experts run on.
FLOOR_KEPT = ("--cpu-moe", "--repack")


def floor_args(base_args: list) -> list:
    """The options of the floor runs: the file on the GPU with the library's own defaults (f16 K/V, flash attention auto, ubatch 512, no expert cache) and the base's experts
    on the CPU (`FLOOR_KEPT`)."""
    return [word for index in range(0, len(base_args) - 1, 2) if base_args[index] in FLOOR_KEPT for word in base_args[index:index + 2]]


def read_steps(ubatch: int, env: dict) -> list:
    """The tokens that a graph of llama.cpp's reading of a prompt may take: the micro-batch, and the larger steps of `STEPS_ENV` (`<step>:<cells>[,...]`), which it takes while the context is short."""
    return [ubatch] + [int(each.split(":")[0]) for each in (env.get(STEPS_ENV) or "").split(",") if each]


def widths(entry: dict) -> list:
    """The widths of the batches in which `ref_tool` reads the prompt of an entry of PLAN.json, the widest last: its ubatch, and the larger steps that the pinned llama.cpp takes in a short context (`STEPS_ENV`)."""
    return sorted(read_steps(int(dict(zip(entry["args"][::2], entry["args"][1::2])).get("--ubatch", REF_UBATCH)), entry["env"]))


def _without_steps(env: dict) -> dict:
    return {key: value for key, value in env.items() if key != STEPS_ENV}


def tool_env(env: dict) -> dict:
    """The environment `env` of an arm as `ref_tool` is given it: each larger step for as many cells of the context as the tool's holds. The cells of an arm are how far its card has room for the buffers of the step,
    which changes no number, and with fewer than the prompt has the tool would never take the step."""
    if not env.get(STEPS_ENV):
        return env
    return {**env, STEPS_ENV: ",".join("%s:%d" % (step, max(int(cells), REF_CONTEXT)) for step, cells in (each.split(":") for each in env[STEPS_ENV].split(",")))}


def check_ubatch(entries: list, rows: list) -> None:
    """NumericsError for an arm that differs from the base only in the widths of the batches that read a prompt (`widths`), when the widest of both are at least as long as the longest prompt: ref_tool decodes the prompt
    in one batch and the continuation one token (or window) at a time, so both runs decode every prompt in one identical batch, and the arm's numbers are the base's by
    construction: nothing was measured. `entries` are the plan's (`PLAN.json`: the base first), `rows` the rows of `ids.jsonl`."""
    longest = max(len(row["ids"]) for row in rows)

    def others(entry: dict) -> tuple:
        return {key: value for key, value in zip(entry["args"][::2], entry["args"][1::2]) if key != "--ubatch"}, _without_steps(entry["env"])

    base = entries[0]
    for entry in entries[1:]:
        mine, theirs = widths(entry), widths(base)
        if others(entry) == others(base) and mine != theirs and min(mine[-1], theirs[-1]) >= longest:
            raise NumericsError("%s: its ubatch (%d) and the base's (%d) are both at least as long as the longest prompt (%d tokens): ref_tool decodes each prompt in one batch in both, "
                                "so the arm would score exactly the base and nothing would be measured; longer prompts or a smaller ubatch measure it"
                                % (entry["name"], mine[-1], theirs[-1], longest))


def long_tokens(base: int, wider: list) -> int:
    """The tokens of the shortest prompt that shows what batches of the widths `wider` do beside those of `base`: longer than the widest, so that each width has a whole batch of it, and with a last batch, the one whose
    last row is scored, that is another for each of them (512 and 1024: 1537 tokens, 512 + 512 + 512 + 1 against 1024 + 513)."""
    tokens = max(wider) + 1
    while any((tokens - 1) % width == (tokens - 1) % base for width in wider):
        tokens += 1
    return tokens


def long_prompt(base: dict, entries: list, n_gen: int) -> dict | None:
    """The `long` of a plan, for the arms of `entries` (as PLAN.json has them) that read a prompt in wider batches than `base`, None when none does: `{"prompt": {"file", "sha256", "tokens", "continuation"}, "note"}`. Every
    prompt of the set is one batch in both (470 bytes at most), so such an arm would score the base's numbers whatever its wide batches compute. The prompt is the beginning of a long text, of the length that `long_tokens`
    says, and what is forced after it are the text's own next `n_gen` tokens: the CPU, whose tokens are what a reference costs, then reads it once and writes nothing. An arm with larger steps for a short context reads in
    the widest of them, so its prompt is as long as all of them together: the last batch is then as wide as the smaller step, which reads alone once the context is longer. `note` says which arms ask for it and what
    it costs. NumericsError for widths that need a longer prompt than the reference tool's context."""
    def width(entry: dict) -> int:
        return widths(entry)[-1]

    wider = [entry for entry in entries if width(entry) > width(base)]
    if not wider:
        return None
    larger = [[each for each in widths(entry) if each > width(base)] for entry in wider]
    tokens = max(long_tokens(width(base), [each for steps in larger for each in steps]), *map(sum, larger))
    if tokens + n_gen > REF_CONTEXT:
        raise NumericsError("%s: its ubatch (%d) and the base's (%d) need a prompt of %d tokens to be told apart, which does not fit ref_tool's context of %d with %d more: nothing would be measured of it"
                            % (wider[-1]["name"], width(wider[-1]), width(base), tokens, REF_CONTEXT, n_gen))
    with open(os.path.join(workloads.PROMPT_DIR, LONG_TEXT), "rb") as stream:
        found = {"file": LONG_TEXT, "sha256": hashlib.sha256(stream.read()).hexdigest(), "tokens": tokens, "continuation": n_gen}
    return {"prompt": found, "note": "%s read a prompt in wider batches than the base (%d), and every prompt of the set is one batch in both: one more prompt is scored, the first %d tokens of %s, the shortest that their batches "
                                     "cut differently to the end. Its reference is %d tokens more on the CPU, read once, and two more loads of the model there"
                                     % (", ".join("%s (%d)" % (entry["name"], width(entry)) for entry in wider), width(base), tokens, LONG_TEXT, tokens + n_gen)}


# ------------------------------------------------------------------ the processes

def _environment(extra: dict | None) -> dict:
    """The environment of a child: ours, with the variables of `extra` set (a value None removes one)."""
    env = dict(os.environ)
    for key, value in (extra or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def _tail(path: str, lines: int = 3) -> str:
    """The last lines of a log, on one line, for an error that names the log."""
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            found = [line.strip() for line in stream.read().splitlines() if line.strip()]
    except OSError:
        return ""
    return " | ".join(found[-lines:])


def memory_guard(guard_rules: dict, root: str = "/", note=print) -> Callable[[int], gate.Guard]:
    """The `guard` argument of `make_ids` and `run_ref_tool`: a function that, given the process group of the child that was just started, makes the
    `gate.Guard` that watches it (a guard is bound to its group when it is made, so what the callers take is the way to make it). `guard_rules` is the
    `guard` of the rules (`mem_available_min_gib`, `swap_in_max_mib_s`, `swap_in_window_s`, `swap_in_mem_gib`), `root` the root of the procfs the guard
    reads, `note` where its trip is said. The guard samples every GUARD_PERIOD_S seconds and stops the group when MemAvailable falls below the minimum, or
    when the kernel swaps pages in at the limit or more over the window while MemAvailable is below the last number (the same `gate.Guard` as the arms')."""
    def make(pgid: int) -> gate.Guard:
        return gate.Guard(pgid, root, mem_min_gib=guard_rules["mem_available_min_gib"], swap_in_max_mib_s=guard_rules["swap_in_max_mib_s"],
                          swap_in_window_s=guard_rules["swap_in_window_s"], swap_in_mem_gib=guard_rules["swap_in_mem_gib"], period_s=GUARD_PERIOD_S, log=note)

    return make


def _watch(guard, proc: subprocess.Popen) -> gate.Guard | None:
    """The guard of `proc`, started, or None without one."""
    watch = guard(proc.pid) if guard is not None else None
    if watch is not None:
        watch.start()
    return watch


def _unwatch(watch: gate.Guard | None) -> None:
    if watch is not None:
        watch.stop()
        watch.join(watch.kill_grace_s + 5)


def _tripped(watch: gate.Guard | None, step: str) -> NumericsError | None:
    """The error of a step whose guard tripped, None when it did not (or there was none)."""
    if watch is not None and watch.tripped:
        return NumericsError("%s: stopped by the memory guard: %s" % (step, watch.reason))
    return None


def run_ref_tool(tool: str, args: list, env: dict, out_path: str, *, guard: Callable[[int], gate.Guard] | None = None) -> None:
    """One run of `ref_tool`: `tool` with `args` (its options but `--out`, which is added) and the variables of `env` set over ours (a value None
    removes one). Skipped when `out_path` exists. The tool leads a process group of its own and logs to `<out_path>.log`; it writes
    `<out_path>.part`, which becomes `out_path` only when the tool exits 0, so a killed run leaves no file that a later run would take for a
    result. The group is stopped on an error and on SIGTERM (`jobs.sigterm_unwinds`). A non-zero exit is NumericsError naming the log. `guard` (from
    `memory_guard`) watches the tool's memory while it runs: a trip stops the group, writes no file and is `NumericsError("<file>: stopped by the memory
    guard: <reason>")`, so the step is made again when the job is run again."""
    if os.path.exists(out_path):
        return
    part, log_path = out_path + ".part", out_path + ".log"
    if os.path.exists(part):
        os.unlink(part)
    with open(log_path, "wb") as log:
        try:
            proc = subprocess.Popen([tool] + list(args) + ["--out", part], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    env=_environment(env), start_new_session=True)
        except OSError as error:
            raise NumericsError("cannot start %s: %s" % (tool, error.strerror or error)) from None
        watch = _watch(guard, proc)
        try:
            code = proc.wait()
        except BaseException:  # Ctrl-C, SIGTERM unwinding as SystemExit, an error: nothing of the tool is left running
            arms.stop_group(proc, arms.KILL_GRACE_S)
            _remove(part)
            raise
        finally:
            _unwatch(watch)
    stopped = _tripped(watch, os.path.basename(out_path))
    if stopped is not None:  # before the exit code: the guard's signal is why it is not 0
        arms.stop_group(proc, arms.KILL_GRACE_S)  # what its SIGTERM left of the group
        _remove(part)
        raise stopped
    if code != 0:
        _remove(part)
        what = "on signal %d" % -code if code < 0 else "with code %d (%s)" % (code, REF_EXIT.get(code, "see its log"))
        raise NumericsError("ref_tool exited %s: %s (%s)" % (what, log_path, _tail(log_path)))
    if not os.path.exists(part):
        raise NumericsError("ref_tool exited 0 and wrote no %s: %s" % (os.path.basename(part), log_path))
    os.replace(part, out_path)


def _remove(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


# ------------------------------------------------------------------ the ids

_SERVER_DROPPED = ("--device", "-dev", "-ngl", "--gpu-layers", "--n-gpu-layers", "-md", "--model-draft", "-ngld", "--gpu-layers-draft",
                   "--n-gpu-layers-draft", "-ctkd", "--cache-type-k-draft", "-ctvd", "--cache-type-v-draft", "--n-cpu-moe", "-ncmoe", "-c",
                   "--ctx-size", "-cram", "--cache-ram")


def _dropped(flag: str) -> bool:
    return flag in _SERVER_DROPPED or flag.startswith("--spec-")


def cpu_server_argv(argv: list) -> list:
    """The command line of the server that makes the ids, from the base arm's llama-server command line: `--device`, `-ngl`, `-c`, every `--spec-*`,
    `-md`, `-ngld`, `-ctkd`, `-ctvd`, `--n-cpu-moe` and `-cram` (with their values) taken out, `--device none -ngl 0 --no-repack --no-warmup -c 8192 -cram 0` added, and a free
    port in place of the planned one. The prompts of the numerics never repeat, so the server keeps no prompt cache (`-cram 0`): by default it saves the state of every request it
    finishes in host RAM, up to 8 GiB, on a machine where a model as large as the RAM is already read through the page cache. The server tokenizes and renders the chat template; it runs the model on the CPU, once, for the check of
    `make_ids`. `--no-repack` keeps the weights in the page cache, as `ref_tool` does: llama.cpp otherwise copies the types its CPU kernels repack (Q4_0, MXFP4)
    into anonymous RAM, and a model as large as the RAM then fills the swap (2026-12-18: systemd-oomd killed the session that had started the duel)."""
    kept, index = [], 0
    while index < len(argv):
        word = argv[index]
        index += 1
        flag = _spelling(word)
        if index > 1 and _dropped(flag):
            if "=" not in word and index < len(argv) and not _is_flag(argv[index]):
                index += 1
            continue
        if flag == "--port":
            port = word.split("=", 1)[1] if "=" in word else argv[index] if index < len(argv) else None
            index += 0 if "=" in word else 1
            kept += ["--port", "%d" % free_port(int(port) if port and port.isdigit() else 18110)]
            continue
        kept.append(word)
    return kept + ["--device", "none", "-ngl", "0", "--no-repack", "--no-warmup", "-c", str(IDS_CONTEXT), "-cram", "0"]


def _port_of(argv: list) -> int:
    for index, word in enumerate(argv):
        flag = _spelling(word)
        if flag == "--port":
            value = word.split("=", 1)[1] if "=" in word else argv[index + 1] if index + 1 < len(argv) else ""
            if value.isdigit():
                return int(value)
    raise NumericsError("the server's command line has no --port: %s" % " ".join(argv))


def _call(port: int, method: str, path: str, body: dict | None, timeout: float) -> tuple:
    """(status, the answer's bytes) of one request to the server on `port`."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        connection.request(method, path, body=None if body is None else json.dumps(body), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def _ask(port: int, path: str, body: dict | None, file: str) -> dict:
    """The JSON object a POST of the ids server answers (a GET when `body` is None), NumericsError for any other answer (`file` is the prompt's)."""
    try:
        status, data = _call(port, "GET" if body is None else "POST", path, body, REQUEST_TIMEOUT_S)
    except (OSError, http.client.HTTPException) as error:
        raise NumericsError("%s: the server did not answer %s: %s" % (file, path, error)) from None
    if status != 200:
        raise NumericsError("%s: %s answered %d: %s" % (file, path, status, data[:300].decode("utf-8", "replace")))
    try:
        answer = json.loads(data)
    except ValueError:
        raise NumericsError("%s: the answer of %s is not JSON" % (file, path)) from None
    if not isinstance(answer, dict):
        raise NumericsError("%s: the answer of %s is not a JSON object" % (file, path))
    return answer


def _wait_ready(proc: subprocess.Popen, port: int, log_path: str) -> None:
    """Return when the server answers /health with status ok; NumericsError when it exits first or is not ready in READY_TIMEOUT_S."""
    deadline = time.monotonic() + READY_TIMEOUT_S
    while True:
        code = proc.poll()
        if code is not None:
            raise NumericsError("the ids server exited with code %d before it was ready: %s (%s)" % (code, log_path, _tail(log_path)))
        try:
            status, data = _call(port, "GET", "/health", None, 2.0)
            if status == 200 and json.loads(data).get("status") == "ok":
                return
        except (OSError, ValueError, AttributeError, http.client.HTTPException):
            pass  # not listening yet, or still loading: llama-server answers 503 while it loads
        if time.monotonic() >= deadline:
            raise NumericsError("the ids server was not ready after %g s: %s (%s)" % (READY_TIMEOUT_S, log_path, _tail(log_path)))
        time.sleep(READY_POLL_S)


def _server_tokens(answer: dict) -> int | None:
    """How many prompt tokens the server says it read: `timings.prompt_n`, else `usage.prompt_tokens`."""
    for section, key in (("timings", "prompt_n"), ("usage", "prompt_tokens")):
        found = answer.get(section)
        value = found.get(key) if isinstance(found, dict) else None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _marker_id(port: int, marker: str, file: str) -> int | None:
    """The id of a marker of the reasoning (`[THINK]`, `<think>`) as the server's tokenizer reads it with the special tokens, None when it reads it as more than one
    token (then no id says where the reasoning begins or ends)."""
    found = _ask(port, "/tokenize", {"content": marker, "add_special": False, "parse_special": True}, file).get("tokens")
    if not isinstance(found, list) or not all(isinstance(token, int) and not isinstance(token, bool) for token in found):
        raise NumericsError("%s: /tokenize answered no list of ids for %s" % (file, marker))
    return found[0] if len(found) == 1 else None


def _thinking_record(port: int, header_template: str | None, file: str) -> dict:
    """What the chat template says about thinking (`overgear.thinking`), as the file `THINKING.json` records it: the template of the running server (`/props`:
    the one that renders the prompts, whatever the header says) is analysed, the GGUF header's `header_template` is only what it is compared with, and the markers of the
    reasoning are tokenized by the server. NumericsError for a server that answers no template, and for a model that thinks whatever the request says but whose
    markers are not one token each (nothing then says where the thought ends)."""
    props = _ask(port, "/props", None, file)
    template = props.get("chat_template")
    if not isinstance(template, str):
        raise NumericsError("%s: /props answered no chat_template" % file)
    if header_template is None:
        source = "the server's /props: the GGUF header has no chat template"
    elif header_template.strip() == template.strip():
        source = "the GGUF header and the server's /props (the same template)"
    else:
        source = "the server's /props: it is not the GGUF header's template (a --chat-template or --chat-template-file of the command line)"
    caps = props.get("chat_template_caps")
    found = thinking.analyze(template, caps if isinstance(caps, dict) else None)
    record = {"template_sha256": thinking.template_sha256(template), "source": source, "mode": thinking.decide(found), **found,
              "open_id": None, "close_id": None, "thought_tokens_max": THOUGHT_TOKENS_MAX if thinking.decide(found) == thinking.FORCED else 0}
    if found["open"] and found["close"]:
        record["open_id"], record["close_id"] = _marker_id(port, found["open"], file), _marker_id(port, found["close"], file)
    if record["mode"] == thinking.FORCED and None in (record["open_id"], record["close_id"]):
        raise NumericsError("%s: the model thinks whatever the request says (its template has %s and %s and no switch), but the server does not read them as one token "
                            "each, so nothing says where the thought ends" % (file, found["open"], found["close"]))
    return record


def _ids_of(port: int, prompt: dict, kwargs: dict) -> dict:
    """The row of `ids.jsonl` of one prompt, from the running server: `/apply-template` renders the chat with `kwargs` (`thinking.request_kwargs`: thinking off when the
    template has a switch for it, none otherwise), `/tokenize` (with the special tokens, as the server tokenizes a chat) gives the ids, and the ids are checked against
    what the server itself reads for the same chat request (`max_tokens` 1, no prompt cache): a template that renders a BOS as text would give two, and the ids would not
    be what the model sees. `ref_tool` adds no BOS."""
    file = prompt["file"]
    messages = [{"role": "user", "content": prompt["text"]}]
    rendered = _ask(port, "/apply-template", {"messages": messages, "chat_template_kwargs": kwargs}, file).get("prompt")
    if not isinstance(rendered, str):
        raise NumericsError("%s: /apply-template answered no prompt text" % file)
    tokens = _ask(port, "/tokenize", {"content": rendered, "add_special": True, "parse_special": True}, file).get("tokens")
    if not isinstance(tokens, list) or not tokens or not all(isinstance(token, int) and not isinstance(token, bool) for token in tokens):
        raise NumericsError("%s: /tokenize answered no list of ids" % file)
    answer = _ask(port, "/v1/chat/completions", {"messages": messages, "max_tokens": 1, "temperature": 0, "stream": False, "cache_prompt": False,
                                                 "chat_template_kwargs": kwargs}, file)
    read = _server_tokens(answer)
    if read is None:
        raise NumericsError("%s: the server's answer to the chat request has neither timings.prompt_n nor usage.prompt_tokens" % file)
    if read != len(tokens):
        raise NumericsError("%s: %d ids from /tokenize, the server reads %d tokens for the same chat request: the ids would not be what the model "
                            "sees" % (file, len(tokens), read))
    return {"name": os.path.splitext(file)[0], "file": file, "ids": tokens}


def _cut_ids(port: int, prompt: dict) -> dict:
    """The row of `ids.jsonl` of a text that is cut to a number of tokens (`long_prompt`): the first `tokens` ids of it are the prompt and the next `continuation` are what is forced after it (`cont`), with no chat template
    around them. A `continuation` of None is all the rest of the text (`overgear.deep`, which cuts its windows itself), and the row then has `special` too, the ids that the tokenizer puts before any text. NumericsError
    for a text that is too short."""
    found = _ask(port, "/tokenize", {"content": prompt["text"], "add_special": True, "parse_special": False}, prompt["file"]).get("tokens")
    size, more = prompt["tokens"], 1 if prompt["continuation"] is None else prompt["continuation"]
    if not isinstance(found, list) or not all(isinstance(token, int) and not isinstance(token, bool) for token in found) or len(found) < size + more:
        raise NumericsError("%s: /tokenize answered no %d ids of it" % (prompt["file"], size + more))
    row = {"name": os.path.splitext(prompt["file"])[0], "file": prompt["file"], "ids": found[:size], "cont": found[size:size + more]}
    if prompt["continuation"] is None:
        special = _ask(port, "/tokenize", {"content": "", "add_special": True, "parse_special": False}, prompt["file"]).get("tokens") or []
        row.update(cont=found[size:], special=[token for token, first in zip(special, found) if token == first])
    return row


def _read_jsonl(path: str) -> list:
    rows = []
    try:
        with open(path, encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    raise NumericsError("%s:%d is not JSON" % (path, number)) from None
                if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not isinstance(row.get("ids"), list):
                    raise NumericsError("%s:%d is not a row {name, file, ids}" % (path, number))
                rows.append(row)
    except OSError as error:
        raise NumericsError("cannot read %s: %s" % (path, error.strerror or error)) from None
    return rows


def _write_jsonl(path: str, rows: list) -> None:
    temporary = path + ".part"
    with open(temporary, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def make_ids(server_argv: list, prompts: list, out_path: str, env: dict | None = None, *, guard: Callable[[int], gate.Guard] | None = None,
             header_template: str | None = None) -> list:
    """Step 1: `ids.jsonl` and, beside it, `THINKING.json`. `server_argv` is the command line of a llama-server on the CPU only (`cpu_server_argv`; its `--port` is the one used),
    `prompts` a list of `{"file", "text"}`, `out_path` the file written, `env` the variables set over ours for the server (`CPU_ONLY_ENV`; a value
    None removes one), `header_template` the chat template of the GGUF header (`thinking.header_template`), which the server's own is compared with. Returns the rows
    `{"name": the file's stem, "file", "ids"}`, one for each prompt, in order. A prompt with `tokens` is a text that is cut there and has its continuation already (`_cut_ids`).

    What the template says about thinking is read from the running server (`/props`; `_thinking_record`) before any prompt is rendered: the prompts are rendered with the
    switch that turns thinking off when the template has one, and with nothing when it has none (Mistral 5 Nano's has none: its reference then thinks). The record is written
    to `THINKING.json` before `ids.jsonl`, so that the ids never exist without it.

    The server leads a process group of its own, logs to `<out_path>.log`, and is stopped by the group when the ids are made or an error or SIGTERM
    stops them. `guard` (from `memory_guard`) watches it while it loads the model and answers: a trip stops it and is `NumericsError("ids.jsonl: stopped by
    the memory guard: <reason>")`, not the error of a server that went away. For each prompt the server renders the chat and tokenizes it, and the count of the ids must be the one the
    server reads for the same chat request (`_ids_of`); a mismatch is NumericsError and writes nothing. Skipped when `out_path` exists: its rows
    are returned."""
    if os.path.exists(out_path):
        return _read_jsonl(out_path)
    port = _port_of(server_argv)
    log_path = out_path + ".log"
    with open(log_path, "wb") as log:
        try:
            proc = subprocess.Popen(server_argv, cwd=os.path.dirname(server_argv[0]) or None, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, env=_environment(env), start_new_session=True)
        except OSError as error:
            raise NumericsError("cannot start %s: %s" % (server_argv[0], error.strerror or error)) from None
        watch = _watch(guard, proc)
        failure = None
        try:
            _wait_ready(proc, port, log_path)
            record = _thinking_record(port, header_template, os.path.basename(out_path))
            rows = [_cut_ids(port, prompt) if "tokens" in prompt else _ids_of(port, prompt, thinking.request_kwargs(record)) for prompt in prompts]
        except NumericsError as error:
            failure = error
        finally:
            arms.stop_group(proc, arms.KILL_GRACE_S)
            _unwatch(watch)
    stopped = _tripped(watch, os.path.basename(out_path))
    if stopped is not None:
        raise stopped
    if failure is not None:
        raise failure
    fsio.write_json(os.path.join(os.path.dirname(out_path), THINKING_FILE), record)
    _write_jsonl(out_path, rows)
    return rows


# ------------------------------------------------------------------ the plan

def _commands(engine: str) -> tuple:
    """(the command that builds the llama.cpp of `engine`, the command that builds its `ref_tool`), as the refusals of `check_tool` say them."""
    family, flavour = trees.LLAMA_ENGINES[engine]
    return "scripts/build-%s.sh --backend %s" % (family, flavour), "scripts/build-ref-tool.sh %s %s" % (family, flavour)


# The tags of an ELF dynamic section that say where the loader looks for libraries first: a DT_RPATH is looked at before `LD_LIBRARY_PATH` and a DT_RUNPATH after it.
_PT_DYNAMIC, _DT_NULL, _DT_RPATH = 2, 0, 15


def _dynamic_tags(path: str) -> set[int] | None:
    """The tags of the dynamic section of the ELF file `path`, read here with `struct` (`readelf -d` words its output in the language of the locale, which a
    reader of it would have to pin): `None` for a file that is not an ELF64 little-endian or has no dynamic section (a script, as the tools of the tests; a static
    binary). OSError for a file that cannot be read, `ValueError` for an ELF whose program headers or dynamic section are cut."""
    with open(path, "rb") as stream:
        header = stream.read(64)
        if len(header) < 64 or header[:4] != b"\x7fELF" or header[4:6] != b"\x02\x01":
            return None
        (table,), (size, count) = struct.unpack_from("<Q", header, 32), struct.unpack_from("<HH", header, 54)
        stream.seek(table)
        headers = stream.read(size * count)
        if len(headers) < size * count or size < 40:
            raise ValueError("its program headers are cut")
        for index in range(count):
            kind, _, offset, _, _, length = struct.unpack_from("<IIQQQQ", headers, index * size)
            if kind != _PT_DYNAMIC:
                continue
            stream.seek(offset)
            entries = stream.read(length)
            if len(entries) < length or length % 16:
                raise ValueError("its dynamic section is cut")
            tags = set()
            for position in range(0, length, 16):
                tag = struct.unpack_from("<q", entries, position)[0]
                if tag == _DT_NULL:
                    break
                tags.add(tag)
            return tags
    return None


def check_tool(engine: str) -> str:
    """The path of the `ref_tool` of `engine`, when it is built and current: newer than its source and than the `libllama.so` it is linked to
    (`scripts/build-ref-tool.sh` leaves such a flavour alone), and linked with a DT_RUNPATH, not a DT_RPATH: the loader looks at a DT_RPATH before
    `LD_LIBRARY_PATH`, which is how `_plan_entry` lays a variant's libraries before the pinned ones, so with one every arm would score the pinned libraries and
    a variant would pass its numerics against itself (the script links with `--enable-new-dtags`, which makes it a DT_RUNPATH). NumericsError otherwise,
    with the command that builds it."""
    tool, library = REF_TOOL[engine], LIBLLAMA[engine]
    build, ref_tool_build = _commands(engine)
    rebuild = "rebuild it: " + ref_tool_build
    try:
        built = os.stat(tool).st_mtime_ns
    except OSError:
        raise NumericsError("%s is missing: %s" % (tool, rebuild)) from None
    if not os.access(tool, os.X_OK):
        raise NumericsError("%s is not executable: %s" % (tool, rebuild))
    for newer in (library, REF_SOURCE):
        try:
            changed = os.stat(newer).st_mtime_ns
        except OSError:
            raise NumericsError("%s is missing: %s builds llama.cpp, then %s" % (newer, build, rebuild)) from None
        if changed > built:
            raise NumericsError("%s is older than %s: %s" % (tool, newer, rebuild))
    try:
        tags = _dynamic_tags(tool)
    except (OSError, ValueError) as error:
        raise NumericsError("%s: its dynamic section cannot be read (%s): %s" % (tool, error, rebuild)) from None
    if tags is not None and _DT_RPATH in tags:
        raise NumericsError("%s has a DT_RPATH, which the loader looks at before LD_LIBRARY_PATH: the arms would load the pinned libraries, not the variant's, and "
                            "a variant would pass its numerics against itself; link it with a DT_RUNPATH, rebuild it: rm %s && %s"
                            % (tool, tool, ref_tool_build))
    return tool


def check_name(name) -> str:
    """`name`, the name of a plan's directory in the dossier: `numerics` (phase 9) or `numerics-` and words of lowercase letters and digits separated by
    dashes (`numerics-c12`), so that no name is another directory of the dossier. NumericsError for any other."""
    if not isinstance(name, str) or not NAME_PATTERN.fullmatch(name):
        raise NumericsError("%r is not a name of a numerics directory: it is `numerics`, or `numerics-` and words of lowercase letters and digits separated by "
                            "dashes (`numerics-c12`)" % (name,))
    return name


def numerics_dir(campaign: Campaign, name: str = NUMERICS_DIR) -> str:
    return os.path.join(campaign.dir, name)


def _headers(tree: str) -> dict:
    """{path relative to `tree`: sha256} of the headers `ref_tool` is compiled against: `include/llama.h` and every `*.h` file of `ggml/include` (a tree with no
    such directory has none of them). OSError for a header that cannot be read (its `filename` says which)."""
    found = {LLAMA_H: _sha256_of(os.path.join(tree, LLAMA_H))}
    directory = os.path.join(tree, GGML_INCLUDE)
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        names = []
    for name in names:
        path = os.path.join(directory, name)
        if name.endswith(".h") and os.path.isfile(path):
            found[os.path.join(GGML_INCLUDE, name)] = _sha256_of(path)
    return found


def _pinned_headers(engine: str) -> dict:
    """`_headers` of the pinned checkout of the llama.cpp family that runs `engine` (`trees.FAMILIES`): the `ref_tool` of the engine is compiled
    against that checkout."""
    family = trees.LLAMA_ENGINES[engine][0]
    try:
        return _headers(trees.FAMILIES[family].checkout)
    except OSError as error:
        raise phases.PhaseError("cannot read the pinned checkout's header (%s): %s: scripts/build-%s.sh makes the checkout"
                                % (error.filename, error.strerror or error, family)) from None


def _changed_header(spec: arms.ArmSpec, pinned: dict) -> tuple:
    """(the record of the variant of `spec`, the first header of its tree that is not the pinned one, None when all are): its headers (`_headers`: `include/llama.h` and every `ggml/include/*.h`) against `pinned`'s
    (`_pinned_headers`), file by file; one that only a side has is a difference, and `include/llama.h` comes before the ggml ones. PhaseError for a variant that does not exist or is not as it was built, and for
    one whose headers cannot be read."""
    try:
        record = variants.load(spec.variant)
    except variants.VariantError as error:
        raise phases.PhaseError("arm %r: %s" % (spec.name, error)) from None
    tree = record.get("tree")
    if not isinstance(tree, dict) or not isinstance(tree.get("dest"), str):
        raise phases.PhaseError("arm %r: variant %s does not say where its tree is" % (spec.name, spec.variant))
    try:
        found = _headers(tree["dest"])
    except OSError as error:
        raise phases.PhaseError("arm %r: variant %s: cannot read the header of its tree (%s): %s" % (spec.name, spec.variant, error.filename, error.strerror or error)) from None
    return record, next((header for header in [LLAMA_H] + sorted((set(pinned) | set(found)) - {LLAMA_H}) if found.get(header) != pinned.get(header)), None)


# The line of a compile that failed that says why: the compiler's, or the linker's, whose own `collect2: error: ld returned 1 exit status` says nothing.
_COMPILE_ERROR = re.compile(r"\berror: (?!ld returned)|: undefined reference to |: cannot find -l")


def _compile_tool(tree: str, libraries: str, tool: str) -> str | None:
    """Make the file `tool`, the `ref_tool` that is compiled against the headers of `tree` and linked to `libraries` (`scripts/build-ref-tool.sh --tree`). None when it is made, else the first line of the output that says
    why it is not (`_COMPILE_ERROR`; the last line when none does). The compiler speaks English here, whatever the language of the machine: that line is known by its words."""
    with subprocess.Popen([os.path.join(REPO_ROOT, "scripts", "build-ref-tool.sh"), "--tree", tree, "--libs", libraries, "--out", tool], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, env=_environment({"LC_ALL": "C"}), start_new_session=True) as proc:
        try:
            output = proc.communicate()[0].decode("utf-8", "replace")
        except BaseException:  # as in `run_ref_tool`: nothing of the compile is left running
            arms.stop_group(proc, arms.KILL_GRACE_S)
            raise
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return None if proc.returncode == 0 else next(filter(_COMPILE_ERROR.search, lines), lines[-1] if lines else "exit code %d" % proc.returncode)


def variant_tool(spec: arms.ArmSpec, pinned: dict, note=print) -> str | None:
    """The `ref_tool` that scores the variant of `spec`: None for the pinned one, which was compiled against the `pinned` headers (`_pinned_headers`) and loads the variant's libraries, when the variant's tree has
    those headers. A variant that changes one would be called with structures that it does not read the same way, so it has a tool of its own, `ref_tool` in its directory (`variants.variant_dir`), compiled from its
    tree and linked to its libraries. It is made when it is not there and when `ref_tool.json` beside it does not say that it is of this build of the variant (the `sha256` of `VARIANT.json`) and of this source; that
    record goes before the compile and comes after it, so that a tool whose compile was cut short is made again. PhaseError for what `_changed_header` refuses, and for a tool that does not compile because the new
    headers do not have what the source uses, with the compiler's own line: `bumpjudge.HEADERS_CHANGED` is in that sentence, and a bump goes on by the probe."""
    record, header = _changed_header(spec, pinned)
    if header is None:
        return None
    tool = os.path.join(variants.variant_dir(spec.variant), "ref_tool")
    made_of = {"variant": record["sha256"], "source": _sha256_of(REF_SOURCE)}
    with contextlib.suppress(ValueError):  # no record, or one that is cut
        if _read_json(tool + ".json", "") == made_of and os.path.exists(tool):
            return tool
    _remove(tool + ".json")
    note("numerics: variant %s changes %s: its ref_tool is compiled from its tree" % (spec.variant, header))
    why = _compile_tool(record["tree"]["dest"], os.path.dirname(record["binaries"]["server_bin"]), tool)
    if why is not None:
        raise phases.PhaseError("arm %r runs variant %s, which changes %s: its numerics needs a ref_tool built from its tree, and it does not compile: %s" % (spec.name, spec.variant, header, why))
    fsio.write_json(tool + ".json", made_of)
    return tool


def _plan_entry(spec: arms.ArmSpec, planned: dict, base: dict, tool: str | None = None) -> dict:
    """The entry of `PLAN.json` of an arm: what `ref_tool` is given (`ref_args`), the `tool` itself when it is not the pinned one (`variant_tool`), and, for an arm that runs a variant, `LD_LIBRARY_PATH` set to the
    directory of the variant's server (`variants.build` leaves its libllama and libggml there): the tool is linked with a RUNPATH, which the library path comes before, so
    it loads the variant's. It replaces the library path the environment has, as the variant's directory is all the tool needs."""
    args, env = ref_args(base, planned, spec.name)
    if spec.variant is not None:
        env["LD_LIBRARY_PATH"] = os.path.dirname(planned["argv"][0])
    return {"name": spec.name, "engine": spec.engine, "variant": spec.variant, "tool": tool, "args": args, "env": env, "argv": planned["argv"]}


def prompt_record() -> list:
    """`[{"file", "sha256"}]` of the prompts, after the check that the frozen files are what SHA256SUMS says."""
    try:
        workloads.verify_prompts()
    except ValueError as error:
        raise NumericsError(str(error)) from None
    found = []
    for file in PROMPTS:
        with open(os.path.join(workloads.PROMPT_DIR, file), "rb") as stream:
            found.append({"file": file, "sha256": hashlib.sha256(stream.read()).hexdigest()})
    return found


def _plan_command(slug: str, name: str) -> str:
    return "scripts/overgear %s%s" % (COMMAND_LINES["numerics"].format(slug=slug), "" if name == NUMERICS_DIR else " --name " + name)


def _continue_command(slug: str, name: str) -> str:
    return "scripts/overgear run %s -- numerics-run %s%s" % (slug, slug, "" if name == NUMERICS_DIR else " --name " + name)


def write_plan(campaign: Campaign, config: dict, base: arms.ArmSpec, specs: list, rule_overrides: dict | None = None, root: str = "/",
               name: str = NUMERICS_DIR, note=print) -> dict:
    """The plan in `<campaign>/<name>/`: `PLAN.json` and `RULES.json`, from the arms `base` and `specs` (`ArmSpec`s; their workloads are not used). Returns
    {"base", "arms", "warnings", "long", "deep"}. It submits no job: `plan` does, and the batch runner runs the plan itself (`run(held=True)`).
    A llama.cpp plan with an arm that reads in wider batches than the base has one prompt more (`long_prompt`: the `long` of PLAN.json, whose `note`, with its cost, is the `long` of the result); every other plan has none. One with an arm that runs a variant that the base does not has the deep texts (`deep.plan`: the `deep` of PLAN.json, whose `note` is the
    `deep` of the result).

    Everything is checked before anything is written, so a refusal leaves the phase pending and writes nothing: the name (`check_name`), for phase 9 (`name`
    `numerics`) that it can start (`Campaign.require_startable`), the rules (a limit of the gate that differs from the default needs its reason in `notes`:
    `check_limit_reason`), the names (each arm's file is named after it), the engines (llama.cpp and strata-q4:
    `numerics for <engine> is not built: the engine has no STRATA_FOLLOW` for the others; the base's and the arms' must be the same, for ref_tool is built for one
    backend and a strata-q4 plan starts the base's engine), the variants (`variant_tool` for llama.cpp, which makes the tool of one that changes a header; a strata-q4 variant is only planned with its launch), the
    pinned tool (`check_tool`, llama.cpp), the variables of the measurement that a strata-q4 arm may not set (`check_own_env`), each arm as the first hold would check it
    (`phases.check_arms`, with its warnings) and what each llama.cpp arm changes against the base (`ref_args`). A plan that exists is refused: the run is
    `numerics-run`, which continues from its files. Only the plan named `numerics` is the campaign's phase 9, which it starts; any other is a measurement of its own."""
    check_name(name)
    if name == NUMERICS_DIR:
        campaign.require_startable("numerics")
    resolved = rules.resolve(rule_overrides or {})  # a rule that is refused leaves the phase pending
    check_limit_reason(resolved)
    if not specs:
        raise phases.PhaseError("numerics needs at least one --arm to compare with the base")
    names = [base.name] + [spec.name for spec in specs]
    for each in names:
        if names.count(each) > 1:
            raise phases.PhaseError("arm name %r is used twice: the files of the run are named after the arms" % each)
    pinned, tools = None, {}
    for spec in [base] + specs:
        arms.check_spec(spec)  # the name must be one file name, and no env key or flag may be one an arm may not add: what `run_arm` would refuse
        try:
            family = logs.family(spec.engine)
        except ValueError as error:
            raise phases.PhaseError(str(error)) from None
        if family != "llama" and spec.engine != STRATA_ENGINE:
            raise phases.PhaseError((OWN_CHECK.get(spec.engine) or NO_FOLLOW) % spec.engine)
        if spec.engine != base.engine:
            raise phases.PhaseError("arm %r runs %s, the base runs %s: %s, so every arm must have the base's engine"
                                    % (spec.name, spec.engine, base.engine, "a plan measures one engine" if base.engine == STRATA_ENGINE
                                       else "ref_tool is built for one backend"))
        if spec.engine == STRATA_ENGINE:
            check_own_env(spec)
        elif spec.variant is not None:
            pinned = _pinned_headers(base.engine) if pinned is None else pinned
            tools[spec.name] = variant_tool(spec, pinned, note)
    directory = numerics_dir(campaign, name)
    if os.path.exists(os.path.join(directory, PLAN_FILE)):
        raise phases.PhaseError("%s exists: numerics is planned once; `%s` continues it from its files" % (os.path.join(directory, PLAN_FILE),
                                                                                                          _continue_command(campaign.state["slug"], name)))
    strata = base.engine == STRATA_ENGINE
    if not strata:
        check_tool(base.engine)
    warned = phases.check_arms(config, [base] + specs, root, campaign)
    if strata:
        for spec in specs:
            check_pcie_mode(base, spec)
        planned = {spec.name: arms.plan_launch(strata_run_spec(spec, _run_of(spec, base), strata_env(directory, _run_of(spec, base), resolved["kl"]["topk"])),
                                               os.path.join(directory, ARMS_DIR, _run_of(spec, base)), config, root, campaign.state["invariants"], memory=False)
                   for spec in [base] + specs}  # the launch of each arm's scored run: what the run would refuse is refused here
        entries = {spec.name: _strata_entry(spec, planned[spec.name]) for spec in [base] + specs}
    else:
        planned = {spec.name: arms.plan_launch(spec, os.path.join(directory, "arms", spec.name), config, root, campaign.state["invariants"], memory=False)
                   for spec in [base] + specs}  # the memory was judged by `check_arms`: with the card in use it is a warning, as for every phase
        entries = {spec.name: _plan_entry(spec, planned[spec.name], planned[base.name], tools.get(spec.name)) for spec in [base] + specs}
    doc = {"base": entries[base.name], "arms": [entries[spec.name] for spec in specs], "prompts": prompt_record(),
           "model": planned[base.name]["entry"]["path"], "files": campaign.state["invariants"]["files"]}
    long = None if strata else long_prompt(entries[base.name], [entries[spec.name] for spec in specs], resolved["kl"]["continuation_tokens"])
    if long is not None:
        doc["long"] = long
    depth = None if strata else deep.plan(entries[base.name], [entries[spec.name] for spec in specs], resolved["deep"])
    if depth is not None:
        doc["deep"] = depth
    if name == NUMERICS_DIR:
        campaign.start_phase("numerics")
    os.makedirs(directory, exist_ok=True)
    rules.write(os.path.join(directory, RULES_FILE), rule_overrides or {})
    fsio.write_json(os.path.join(directory, PLAN_FILE), doc)
    return {"base": base.name, "arms": [spec.name for spec in specs], "warnings": warned, "long": None if long is None else long["note"],
            "deep": None if depth is None else depth["note"]}


def plan(campaign: Campaign, config: dict, base_file: str, arm_files: list, rule_overrides: dict | None = None, root: str = "/",
         name: str = NUMERICS_DIR) -> dict:
    """Phase 9. Write `<name>/PLAN.json` and `<name>/RULES.json` (`write_plan`: the checks are its) and submit `numerics-run` for them. `base_file` and
    `arm_files` are JSON objects with the fields of an `ArmSpec` (the workloads are not used); `name` is `numerics`, the campaign's phase 9, which starts the
    phase, or the name of a plan of its own (`check_name`), which is not a phase. Returns {"job", "base", "arms", "warnings", "long", "deep"}. The model that drives the
    command is refused first (`handoff.refuse_own_driver`)."""
    check_name(name)
    handoff.refuse_own_driver(campaign, config, os.environ)
    base = series.spec_file(base_file, PLACEHOLDER_WORKLOADS, replace_workloads=True)
    specs = [series.spec_file(path, PLACEHOLDER_WORKLOADS, replace_workloads=True) for path in arm_files]
    found = write_plan(campaign, config, base, specs, rule_overrides, root, name)
    job = jobs.submit(campaign, ["numerics-run", campaign.state["slug"]] + ([] if name == NUMERICS_DIR else ["--name", name]))
    return {"job": job, **found}


# ------------------------------------------------------------------ the run

def _read_json(path: str, what: str):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise phases.PhaseError("%s is missing: %s" % (path, what)) from None
    except (OSError, ValueError) as error:
        raise NumericsError("cannot read %s: %s" % (path, getattr(error, "strerror", None) or error)) from None


def _check_files(files: list) -> None:
    """Every model file must be what the intake recorded: the plan says which, and the run may start days after the plan."""
    for entry in files or []:
        try:
            status = os.stat(entry["path"])
        except OSError as error:
            raise NumericsError("files: %s cannot be read, it was recorded at intake: %s" % (entry["path"], error.strerror or error)) from None
        if (status.st_size, status.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise NumericsError("files: %s changed since intake (size %d -> %d, mtime_ns %d -> %d)"
                                % (entry["path"], entry["size"], status.st_size, entry["mtime_ns"], status.st_mtime_ns))


def load_prompts(record: list) -> list:
    """`[{"file", "text"}]` of the plan's prompts, each file as the plan hashed it."""
    found = []
    for entry in record:
        path = os.path.join(workloads.PROMPT_DIR, entry["file"])
        try:
            with open(path, "rb") as stream:
                data = stream.read()
        except OSError as error:
            raise NumericsError("cannot read the prompt %s: %s" % (path, error.strerror or error)) from None
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise NumericsError("%s changed since the plan was made: its sha256 is not the plan's" % path)
        found.append({"file": entry["file"], "text": data.decode("utf-8")})
    return found


def _lines(path: str, rows: list) -> None:
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write("\t".join(row) + "\n")


def _ids_text(ids: list) -> str:
    return ",".join(str(token) for token in ids)


def _read_gen(path: str) -> dict:
    """{name: [ids]} of `ref-gen.tsv`."""
    found = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                name, _, ids = line.rstrip("\n").partition("\t")
                found[name] = [int(token) for token in ids.split(",") if token]
    return found


def read_thinking(directory: str) -> dict:
    """The record of `THINKING.json` of a directory of numerics or of a duel (`make_ids` writes it with `ids.jsonl`): what the chat template says about thinking, the
    markers of the reasoning with their ids, and the cap of the thought. NumericsError, naming the files to delete, for a directory whose ids were made before the
    numerics recorded it: what the reference was asked and how long it was let write depends on it."""
    path = os.path.join(directory, THINKING_FILE)
    try:
        record = _read_json(path, "")
    except phases.PhaseError:
        raise NumericsError("%s is missing: %s was made before the numerics recorded what the chat template says about thinking, which decides what the reference writes "
                            "and what is scored; delete %s, %s and %s (and what was made from them) to make them again"
                            % (path, os.path.join(directory, IDS_FILE), IDS_FILE, GEN_FILE, REF_FILE)) from None
    keys = ("template_sha256", "source", "mode", "switch", "efforts", "off", "open", "open_id", "close", "close_id", "thought_tokens_max")
    if not isinstance(record, dict) or any(key not in record for key in keys) or record["mode"] not in (thinking.OFF, thinking.FORCED, thinking.NONE):
        raise NumericsError("%s is not a record of what the chat template says about thinking" % path)
    if record["mode"] == thinking.FORCED and not all(isinstance(record[key], int) and not isinstance(record[key], bool) for key in ("open_id", "close_id", "thought_tokens_max")):
        raise NumericsError("%s: a model that thinks whatever the request says needs the ids of its markers and the cap of its thought" % path)
    return record


def _merge_continuations(ids_path: str, rows: list, gen_path: str, record: dict) -> list:
    """The rows with `cont`, the reference's continuation of each prompt, written back into `ids.jsonl` (the same again when they have it).
    A prompt whose continuation is empty (the model ended at once) is NumericsError naming its file: there is no position to score. So is a continuation that starts
    with the opening marker of the reasoning when thinking was turned off for it (`thinking.check_continuation`): what would be scored is not an answer. So is a thought of `thought_tokens_max`
    tokens or more that has no marker in the first `thought_tokens_max` + 1: a `ref_tool` that did not close it wrote it, and the report would say that no thought was closed where no answer is
    scored. A shorter one is the model's, which ended inside it (`thinking.unfinished`)."""
    gen = _read_gen(gen_path)
    done = []
    for row in rows:
        if row["name"] not in gen:
            raise NumericsError("%s has no continuation for %s (%s)" % (gen_path, row["name"], row["file"]))
        if not gen[row["name"]]:
            raise NumericsError("%s: the reference wrote an empty continuation (the model ended at once), so there is no position to score"
                                % row["file"])
        try:
            thinking.check_continuation(gen[row["name"]], record, row["file"])
        except thinking.ThinkingError as error:
            raise NumericsError(str(error)) from None
        cont, end = gen[row["name"]], record["thought_tokens_max"] + 1
        if thinking.starts_with_thought(cont, record) and len(cont) >= end - 1 and record["close_id"] not in cont[:end]:
            raise NumericsError("%s: the reference's thought has no %s (id %d) in its first %d tokens, so an older ref_tool wrote it and its answer is not there: delete %s, %s and the files made from "
                                "them to make them again" % (row["file"], record["close"], record["close_id"], end, gen_path, os.path.join(os.path.dirname(gen_path), REF_FILE)))
        done.append({**row, "cont": cont})
    if done != rows:
        _write_jsonl(ids_path, done)
    return done


def reference_steps(label: str, tool: str, model: str, server_argv: list, prompts: list, directory: str, n_gen: int, guard, note, after_ids: Callable[[list], None] | None = None,
                    between: Callable[[], None] | None = None) -> list:
    """Steps 1 to 3, which `numerics-run` and `duel-run` share: in `directory`, `ids.jsonl` and `THINKING.json` (`make_ids` with `server_argv`, the command line of the
    CPU-only llama-server of `model`, whose header's chat template it compares with the server's), `gen-in.tsv` and `ref-gen.tsv` (the reference's greedy continuation of each
    prompt, on the CPU, merged into `ids.jsonl` as `cont`), then `score-in.tsv` and `ref.tsv` (its distribution at every position, on the CPU, in one batch). Returns the
    rows of `ids.jsonl` with their continuations. Every step is skipped when its output exists; every process has every GPU hidden (`CPU_ONLY_ENV`) and
    is watched by `guard` (`memory_guard`; None for none). `label` prefixes what is said (`<label>: the ids`) and is the status of the job. `tool` is
    the `ref_tool` of the flavour, `note` where progress is said. A prompt whose continuation is empty, and one that does not fit `ref_tool`'s context
    with the continuation, are NumericsError naming the prompt. `after_ids` is called with the rows of `ids.jsonl` as soon as they exist, before the reference
    spends hours on its continuations: a check that needs only the prompts' lengths (`check_ubatch`) refuses there. `between` is called before each of the three steps (the ids,
    the continuations, the distributions): the caller that holds the GPU asks there whether it still does (`launcher.check_held`), so that a step does not start beside a model
    that the launcher loaded after it dropped the reservation.

    `n_gen` is the length of the continuation, or, for a model whose template cannot turn thinking off (`thinking.FORCED`), the answer that follows the thought: the
    reference then writes up to `THINKING.json`'s `thought_tokens_max` tokens of thought, `ref_tool --think OPEN,CLOSE --answer n_gen --thought thought_tokens_max` writes the closing marker
    when the thought has not closed by then and goes on past it for `n_gen` tokens, and the scoring cuts the points there (`thinking.closes`). The rows say nothing of it: read
    `read_thinking(directory)`."""
    def path(name: str) -> str:
        return os.path.join(directory, name)

    between = between or (lambda: None)
    between()
    jobs.set_status("%s: the ids" % label)
    note("%s: the ids of %d prompts, from llama-server on the CPU" % (label, len(prompts)))
    rows = make_ids(server_argv, prompts, path(IDS_FILE), CPU_ONLY_ENV, guard=guard, header_template=thinking.header_template(model))
    if [row["file"] for row in rows] != [prompt["file"] for prompt in prompts]:
        raise NumericsError("%s does not hold the prompts of the plan: delete it (and the files made from it) to make it again" % path(IDS_FILE))
    if after_ids is not None:
        after_ids(rows)
    record = read_thinking(directory)
    forced = record["mode"] == thinking.FORCED
    cap = record["thought_tokens_max"] + 1 + n_gen if forced else n_gen  # the thought, its closing marker and the answer
    note("%s: %s" % (label, thinking.headline(record)))
    for row in rows:
        if len(row["ids"]) + cap > REF_CONTEXT:
            raise NumericsError("%s: %d tokens and a continuation of %d do not fit ref_tool's context of %d" % (row["file"], len(row["ids"]), cap, REF_CONTEXT))
    _lines(path(GEN_IN), [[row["name"], str(cap), _ids_text(row["ids"]), "", "0"] for row in rows])
    between()
    jobs.set_status("%s: the reference's continuations" % label)
    note("%s: the reference's greedy continuations (%s), on the CPU" % (label, "up to %d tokens of thought, then %d of answer" % (record["thought_tokens_max"], n_gen)
                                                                       if forced else "%d tokens" % n_gen))
    think = ["--think", "%d,%d" % (record["open_id"], record["close_id"]), "--answer", str(n_gen), "--thought", str(record["thought_tokens_max"])] if forced else []
    run_ref_tool(tool, ["--model", model, "--dev", "cpu", "--mode", "gen", "--in", path(GEN_IN)] + think, CPU_ONLY_ENV, path(GEN_FILE), guard=guard)
    rows = _merge_continuations(path(IDS_FILE), rows, path(GEN_FILE), record)
    _lines(path(SCORE_IN), _score_lines(rows))
    between()
    jobs.set_status("%s: the reference's distributions" % label)
    note("%s: the reference's distributions, on the CPU" % label)
    run_ref_tool(tool, ["--model", model, "--dev", "cpu", "--mode", "score", "--in", path(SCORE_IN)], CPU_ONLY_ENV, path(REF_FILE), guard=guard)
    return rows


def _score_lines(rows: list) -> list:
    """The lines of the file that `ref_tool` scores, from the rows of `ids.jsonl` with their continuations."""
    return [[row["name"], "0", _ids_text(row["ids"]), _ids_text(row["cont"]), "0"] for row in rows]


def long_steps(tool: str, model: str, server_argv: list, prompt: dict, directory: str, guard, note, between: Callable[[], None]) -> list:
    """The reference of the prompt that only a plan with a wider arm has (`long_prompt`; `prompt` is its entry with the text), in `directory`: `ids.jsonl` (the ids of the cut text, from the CPU-only server that
    `server_argv` starts, with the text's own continuation) and `ref.tsv` (its distributions, one batch on the CPU). Returns the one row. Each step is skipped when its file exists and is like those of `reference_steps`."""
    os.makedirs(directory, exist_ok=True)
    scored, reference = os.path.join(directory, SCORE_IN), os.path.join(directory, REF_FILE)
    between()
    jobs.set_status("numerics: the ids of the long prompt")
    rows = make_ids(server_argv, [prompt], os.path.join(directory, IDS_FILE), CPU_ONLY_ENV, guard=guard, header_template=thinking.header_template(model))
    if [len(row["ids"]) for row in rows] != [prompt["tokens"]]:
        raise NumericsError("%s does not hold the long prompt of the plan: delete it (and the files made from it) to make it again" % os.path.join(directory, IDS_FILE))
    _lines(scored, _score_lines(rows))
    between()
    jobs.set_status("numerics: the reference of the long prompt")
    note("numerics: the reference's distributions on the long prompt (%d tokens), on the CPU" % prompt["tokens"])
    run_ref_tool(tool, ["--model", model, "--dev", "cpu", "--mode", "score", "--in", scored], CPU_ONLY_ENV, reference, guard=guard)
    return rows


def model_bytes(files: list) -> int:
    """The size of every file of the model (`PLAN.json` `files`): the memory the CPU steps load, whole."""
    return sum(entry["size"] for entry in files)


def placement(files: list, mem_available: int, mem_min_gib: float) -> dict:
    """Where the CPU steps run, from the memory now: `{"cpu_steps", "mem_available_bytes", "model_bytes"}`. They load the whole model into RAM, and the
    launcher's own model (the local one that drives the work) may hold most of it: beside it a reference starts the swap. `cpu_steps` is "outside the
    hold" when `mem_available` is at least the size of every model file plus the guard's minimum, else "inside the hold": the hold of the GPU
    (`series.gpu_hold`) stops the launcher's model first, so the steps run in it, before the floor and the arms of the same hold."""
    size = model_bytes(files)
    fits = mem_available >= size + mem_min_gib * gate.GIB
    return {"cpu_steps": OUTSIDE if fits else INSIDE, "mem_available_bytes": mem_available, "model_bytes": size}


def _cpu_files(doc: dict) -> list:
    """The files that the CPU steps of a llama.cpp plan leave when they are done, from its directory: the ids, the continuations and the distributions, and the two of the long prompt of a plan that has one."""
    return [IDS_FILE, GEN_FILE, REF_FILE] + ([os.path.join(LONG_DIR, IDS_FILE), os.path.join(LONG_DIR, REF_FILE)] if "long" in doc else [])


def _step_files(doc: dict) -> list:
    """The file that each step of the plan leaves when it is done, from its directory: a step whose file is there is not made again."""
    names = ["arm-" + entry["name"] for entry in doc["arms"]]
    if doc["base"]["engine"] == STRATA_ENGINE:
        return [_strata_marker("", run) for run in (RUN_DUMP, RUN_BASE, RUN_FLOOR, *names)]
    return _cpu_files(doc) + [FLOOR_BATCH, FLOOR_DECODE] + [name + ".tsv" for name in ("arm-" + doc["base"]["name"], *names)]


@contextlib.contextmanager
def _broken_engine_first(config: dict, doc: dict):
    """Around the programs of a step of the plan `doc`: when the step fails, the engines are looked at before its error goes on, and one that an update of the system broke is `arms.EngineBroken`, the state of the
    machine and no result. Of a library that is gone `ref_tool` and the ids server, which `arms.run_arm` does not start, say an exit code, and `run_arm` does not look at an engine that died after it was ready. The
    engines are the builds of the base and of the arms and, in a llama.cpp plan, the pinned one: `ref_tool` and the CPU reference are of it whatever the arms run."""
    try:
        yield
    except NumericsError:
        engine = doc["base"]["engine"]
        builds = [entry.get("variant") for entry in [doc["base"], *doc["arms"]]] + ([None] if engine in trees.LLAMA_ENGINES else [])
        for variant in dict.fromkeys(builds):
            spec = arms.ArmSpec(name=NUMERICS_DIR, model_id="", engine=engine, options={}, extra_argv=[], env={}, workloads=[], variant=variant)
            with contextlib.suppress(arms.ArmError):  # a variant that is gone or changed cannot be looked at: the step's own error goes on
                arms._refuse_broken(arms.arm_app(config, spec), spec)
        raise


def engine_identity(config: dict, doc: dict) -> dict:
    """What makes the numbers of the plan `doc`, `{part: sha256}`: for llama.cpp the `ref_tool` of the engine and the pinned build that it loads, whose every library counts (`variants.identity` of the directory of
    `LIBLLAMA`: a patch may change `libggml-vulkan.so` alone); for strata-q4 the pinned engine with its Python server, when an arm runs it (`arms._binary_sha256`); and each variant that an arm runs. It is the content
    and not the time of the files: a build that was put back in its place has the times it had. NumericsError for a part that cannot be read and for a variant that is not as it was built, naming the arm."""
    engine, entries, found = doc["base"]["engine"], [doc["base"], *doc["arms"]], {}
    try:
        if engine != STRATA_ENGINE:
            found = {TOOL_PART: _sha256_of(REF_TOOL[engine]), BUILD_PART: variants.identity("llama", {"server_bin": LIBLLAMA[engine]})}
        elif any(entry.get("variant") is None for entry in entries):
            found = {BUILD_PART: arms._binary_sha256(firemine_engines.from_config(config)[engine])}
    except (KeyError, OSError, variants.VariantError) as error:
        raise NumericsError("the %s build cannot be read: %s" % (engine, error)) from None
    if None in found.values():
        raise NumericsError("the %s build cannot be read: its executable or its server is not there" % engine)
    for entry in entries:
        # A plan made before its entries had `variant` has none: a pinned arm never had one.
        if entry.get("variant") is not None:
            try:
                found["variant " + entry["variant"]] = variants.load(entry["variant"])["sha256"]
            except variants.VariantError as error:
                raise NumericsError("arm %r: %s" % (entry["name"], error)) from None
    return found


def _steps_made(directory: str, doc: dict) -> list:
    """The files that the steps of the plan `doc` have left in `directory`."""
    return [file for file in _step_files(doc) if os.path.exists(os.path.join(directory, file))]


def other_engine(campaign: Campaign, config: dict, doc: dict, name: str) -> str | None:
    """Why the files that the plan `name` has, those that it took from another plan too (`take_reference`), are not of the engine that is there now (`engine_identity`), None when they are and when no step has left one."""
    directory = numerics_dir(campaign, name)
    path, made = os.path.join(directory, ENGINE_FILE), _steps_made(directory, doc)
    if not made:
        return None
    if not os.path.exists(path):
        return "%s has %s and no %s: nothing says which engine made them" % (directory, ", ".join(made), ENGINE_FILE)
    then, now = _read_json(path, ""), engine_identity(config, doc)
    if then == now:
        return None
    changed = sorted(part for part in {*then, *now} if then.get(part) != now.get(part)) if isinstance(then, dict) else [ENGINE_FILE]
    return "%s changed since the run began: %s of %s were made by another engine than the one that is there now" % (" and ".join(changed), ", ".join(made), directory)


def check_engine(campaign: Campaign, config: dict, doc: dict, name: str) -> None:
    """NumericsError unless the files that the plan `name` has are of the engine that is there now (`other_engine`). `ENGINE.json` is written while no step has left its file (a first step that failed may be made
    again by an engine that was mended), and every later call compares: an engine that differs, and files with no `ENGINE.json`, are refused. A run is hours long and goes on from its files days later, and
    `bump adopt`, a build made by hand or a variant built again puts another engine in its place in between. The files are kept: the way out is a new plan in a new directory."""
    directory = numerics_dir(campaign, name)
    if not _steps_made(directory, doc):
        fsio.write_json(os.path.join(directory, ENGINE_FILE), engine_identity(config, doc))
        return
    why = other_engine(campaign, config, doc, name)
    if why is not None:
        raise NumericsError("%s, and the report would take them for this one's; move that directory away and plan the numerics again: %s" % (why, _plan_command(campaign.state["slug"], name)))


def _place(files: list, frozen: dict, root: str, note, held: bool | launcher.Hold) -> dict:
    """The placement of this run. It is decided again at every run that has a CPU step to make: the memory that stopped a first try is not the memory of the next. A run in its caller's hold
    (`held`) has nothing to decide: its CPU steps are inside the hold the caller took, which stopped the launcher's model."""
    minimum = frozen["guard"]["mem_available_min_gib"]
    found = placement(files, gate.meminfo(root)["mem_available"], minimum)
    if held:
        found["cpu_steps"] = INSIDE
    note("numerics: the CPU steps run %s: MemAvailable %.1f GiB, the model's files %.1f GiB, the guard's minimum %g GiB%s"
         % (found["cpu_steps"], found["mem_available_bytes"] / gate.GIB, found["model_bytes"] / gate.GIB, minimum,
            " (the hold stops the launcher's model first)" if found["cpu_steps"] == INSIDE else ""))
    return found


def _placed(directory: str, files: list) -> dict:
    """The placement that the report says: that of the last run that made a CPU step here (`PLACEMENT.json`), and None for where and with what memory when no run did (the whole reference was
    taken from another plan)."""
    record = os.path.join(directory, PLACEMENT_FILE)
    return _read_json(record, "") if os.path.exists(record) else {"cpu_steps": None, "mem_available_bytes": None, "model_bytes": model_bytes(files)}


def _tool_of(entry: dict, tool: str, note) -> str:
    """The `ref_tool` that scores the arm `entry` of `PLAN.json`: the one of its variant (`variant_tool`), else `tool`, the pinned one. It is asked for by the headers that are there now and not read from the plan,
    which a run may follow by days: a bump moves the pinned headers in between, and a variant that needed no tool then can need one now."""
    if entry.get("variant") is None:  # a plan made before its entries had `variant` has none
        return tool
    spec = arms.ArmSpec(name=entry["name"], model_id="", engine=entry["engine"], options={}, extra_argv=[], env={}, workloads=[], variant=entry["variant"])
    return variant_tool(spec, _pinned_headers(entry["engine"]), note) or tool


def run(campaign: Campaign, config: dict, root: str = "/", note=print, name: str = NUMERICS_DIR, held: bool | launcher.Hold = False) -> dict:
    """The job: make what is missing of the files of the plan `<name>/PLAN.json` (`write_plan`), then the report. Returns the document of `NUMERICS.json`.
    A strata-q4 plan is run by `_run_strata`: the same freezing of the rules, the same checks of the files, the variants and the prompts, then the engine's own runs.

    The model that drives the job is refused first (`handoff.refuse_own_driver`), then the rules are frozen (`RULES.lock`; a second run checks
    them) and the model files, the tool and the prompts are checked as the plan recorded them. A CPU reference that another plan of the file made, in this campaign or in another one, is taken
    before anything is made (`take_reference`), and only what is missing then is a step. It is looked for again at the beginning of a hold that CPU steps are placed in: the job that had the
    GPU while this one waited may have made it. The CPU steps run with every GPU hidden
    (`CPU_ONLY_ENV`) and a memory guard (`memory_guard`, the rules' `guard`) on every process, the ids server included. Where they run is decided from
    the memory (`placement`): outside the GPU hold when the whole model fits beside what runs now, else in the one hold of the run, before the
    floor and the arms. The hold (`series.gpu_hold`) is taken only when a file of the GPU runs, or a CPU step placed in it, is missing, and the card is
    waited for before each GPU run. With `held` the caller holds the GPU already (the batch runner's turn): every step runs inside that hold, which this run
    neither asks the launcher for nor takes the lock of (it would wait for its caller's own), and the CPU steps are placed inside it; `held` may be the reservation that
    `series.hold_gpu` yielded, which the caller's turn keeps looking at itself. A step that fails while an engine of the plan is broken by an update of the system is `arms.EngineBroken` and not
    the step's own error (`_broken_engine_first`): the next run goes on once the engine is mended. Inside a hold the run asks the launcher whether it still holds the reservation (`launcher.check_held`)
    before each step, the card's wait included: a reservation that the launcher dropped while the job lived stops the run there (`launcher.LauncherError`, `reservation_lost`),
    with the files of the steps made kept, and the next run goes on from them. The engine, and each variant that an arm runs, must be the one that made the files that are there: `check_engine` looks at the
    start and at the beginning of that hold, both times before a reference is taken, then before each step and before the report. The CPU reference is the pinned tool's; a run on the GPU has the tool of
    its arm (`_tool_of`), the floor the base's: it is asked for before anything is made, and again when the arm is scored, by then perhaps of another build of the variant.
    A plan with `deep` has the runs of the deep texts after the arms, in the same hold (`deep.Runs`): those that another plan made are in the lab, by what made them, and are taken as they are."""
    check_name(name)
    handoff.refuse_own_driver(campaign, config, os.environ)
    directory = numerics_dir(campaign, name)
    slug = campaign.state["slug"]
    doc = _read_json(os.path.join(directory, PLAN_FILE), "`overgear numerics` writes it: " + _plan_command(slug, name))
    rules_path = os.path.join(directory, RULES_FILE)
    first = not os.path.exists(os.path.join(directory, rules.LOCK_NAME))
    rules.freeze(rules_path)
    frozen = rules.check(rules_path)
    rules_kl = frozen["kl"]
    if first:
        campaign.journal("numerics", "numerics rules frozen, differing from the defaults: %s" % rules.describe(rules.differences(frozen)))
    _check_files(doc["files"])
    base, entries = doc["base"], [doc["base"]] + doc["arms"]
    strata = base["engine"] == STRATA_ENGINE
    tool = None if strata else check_tool(base["engine"])
    check_engine(campaign, config, doc, name)
    prompts = load_prompts(doc["prompts"])
    if strata:
        return _run_strata(campaign, config, doc, frozen, prompts, root, note, name, held)
    model = ["--model", doc["model"]]
    guard = memory_guard(frozen["guard"], root, note)

    def path(name: str) -> str:
        return os.path.join(directory, name)

    long = doc.get("long")  # only a plan with an arm that reads in wider batches has one
    long_text = {**long["prompt"], **load_prompts([long["prompt"]])[0]} if long else None
    cpu_files = [path(file) for file in _cpu_files(doc)]

    def cpu_left() -> bool:
        return not all(map(os.path.exists, cpu_files))

    @_broken_engine_first(config, doc)
    def cpu_steps(rid=None) -> list:
        def unchanged() -> None:
            launcher.check_held(rid)
            check_engine(campaign, config, doc, name)

        if cpu_left():
            fsio.write_json(path(PLACEMENT_FILE), where)  # by the first step and not by the decision: a run that waited for its hold may have none left to make
        more = long_steps(tool, doc["model"], cpu_server_argv(base["argv"]), long_text, path(LONG_DIR), guard, note, unchanged) if long else []  # first: what cannot be cut is seen before the hours of the others
        return reference_steps("numerics", tool, doc["model"], cpu_server_argv(base["argv"]), prompts, directory, rules_kl["continuation_tokens"], guard, note,
                               after_ids=lambda rows: check_ubatch(entries, rows + more), between=unchanged) + more

    def tool_of(entry: dict | None) -> str:
        return tool if entry is None else _tool_of(entry, tool, note)

    def libraries_of(entry: dict | None) -> str:
        name = None if entry is None else entry.get("variant")
        return engine_identity(config, {"base": {"engine": base["engine"]}, "arms": [] if name is None else [entry]})[BUILD_PART if name is None else "variant " + name]

    depth = deep.Runs(doc, frozen, tool_of, libraries_of, guard, note) if "deep" in doc else None
    floor = {**base, "args": floor_args(base["args"]), "env": _without_steps(base["env"])}
    gpu_runs = [(path(FLOOR_BATCH), "score", floor, "the floor, in one batch"), (path(FLOOR_DECODE), "score1", floor, "the floor, token by token")]
    gpu_runs += [(path("arm-%s.tsv" % entry["name"]), "score1", entry, "arm %s" % entry["name"]) for entry in entries]
    missing = [run_ for run_ in gpu_runs if not os.path.exists(run_[0])]
    for run_ in missing:  # a tool that cannot be made is said here, before the hours of the reference and before the launcher's model is stopped
        _tool_of(run_[2], tool, note)
    deep_left = depth is not None and bool(depth.missing())
    take_reference(campaign, name, note)
    left = cpu_left()
    if long and left:
        note("numerics: " + long["note"])
    where = _place(doc["files"], frozen, root, note, held) if left else None
    inside = left and where["cpu_steps"] == INSIDE
    if left and not inside:  # hours of every core outside any hold of the GPU: a step of its own for the load log, refused after a power-off that it was under way at (`overgear.powerlog`)
        with powerlog.watching("numerics reference of %s" % slug, slug, note, gpu=False):
            rows = cpu_steps()
    else:
        rows = None if inside else cpu_steps()
    if missing or inside or deep_left:
        with contextlib.nullcontext(held) if held else series.gpu_hold(campaign, config, "numerics of %s" % slug, note) as rid:
            if inside:
                check_engine(campaign, config, doc, name)  # it may have been built again while this run waited: what is taken now is of the engine of now
                take_reference(campaign, name, note)
                rows = cpu_steps(rid)
            scored = path(SCORE_ALL if long else SCORE_IN)
            if long:
                _lines(scored, _score_lines(rows))

            def card_step(what: str) -> None:
                launcher.check_held(rid)  # before the wait for the card: a model that the launcher loaded after it lost the reservation is what that wait would find
                jobs.set_status("numerics: %s" % what)
                series.wait_for_card(root, note)
                check_engine(campaign, config, doc, name)
                note("numerics: %s, on the GPU" % what)

            for out, mode, entry, what in missing:
                card_step(what)
                with _broken_engine_first(config, doc):
                    run_ref_tool(_tool_of(entry, tool, note), model + ["--dev", "gpu", "--mode", mode, "--in", scored] + entry["args"], tool_env(entry["env"]), out, guard=guard)
            while depth is not None and (due := depth.missing()):  # asked again after them: a path that the first window of the texts leaves open is scored over both
                for each in due:
                    card_step(each["what"])
                    with _broken_engine_first(config, doc):
                        depth.make(each)
    jobs.set_status("numerics: the report")
    check_engine(campaign, config, doc, name)
    return _report(campaign, doc, rows, frozen, _placed(directory, doc["files"]), name, None if depth is None else depth.judged())


# ------------------------------------------------------------------ the reference that another plan made

# The files that the CPU steps of a llama.cpp plan make, in the order they are made: what another plan of the same model, prompts, continuation and engine can take (the continuations are greedy and the
# distributions are the CPU's, so they would be the same). Those of the long prompt are in its directory (`LONG_DIR`) and are taken apart from the others: either part may have been made by another plan.
REFERENCE_FILES = {"": (THINKING_FILE, IDS_FILE, GEN_FILE, REF_FILE), LONG_DIR: (THINKING_FILE, IDS_FILE, REF_FILE)}


def sha256s(files: list) -> list:
    """What makes two models the same file: the sha256 of every part, in the order of the shards. Never the path, the name, the size or the time: a file can be replaced under its path,
    and two quantizations of one repository can have a shard in common."""
    return [part["sha256"] for part in files]


def newer_than_tool(files: list, tool: str) -> bool:
    """Whether every one of `files` was made since `tool`, the `ref_tool` of now, was built (`check_tool` says that it is current). What an earlier one wrote may not be what this one would write, and its
    path does not tell the two apart, nor does the stamp of llama.cpp when the tool alone was built again. It is what a duel and the check of strata-nemochonk ask of files that nothing else tells the engine of:
    a numerics plan has its `ENGINE.json` (`reusable_reference`). OSError when a file is not there."""
    built = os.stat(tool).st_mtime_ns
    return all(os.stat(file).st_mtime_ns > built for file in files)


def campaign_dirs(first: str) -> list[str]:
    """Where the reference of a model file is looked for: `first`, the directory of a campaign, then those of the others (the directories of `paths.campaign_root()` that have a `stato.json`), by name."""
    found = glob.glob(os.path.join(glob.escape(paths.campaign_root()), "*", "stato.json"))
    return [first] + [directory for directory in sorted(map(os.path.dirname, found)) if directory != first]


def reusable_reference(campaign: Campaign, name: str, part: str = "") -> str | None:
    """The directory of another plan (`numerics`, `numerics-...`) whose CPU reference is the one that the plan `name` would make, None for none: in this campaign first, then in the others (`campaign_dirs`). It is the
    same one when the plan is of the same model files (`sha256s`), prompts and length of the continuation, every file is there, and the same reference tool and pinned build made them: both plans say so in
    `ENGINE.json`, and the plan `name` has the one of now (`check_engine` comes before every look). The times of the files say nothing here: a build that was put back in its place has the times it had. `part` is "" for
    the prompts that every plan has and `LONG_DIR` for the one that a plan with a wider arm has too. A campaign or a plan that is gone, that cannot be read, or that does not say which engine made its files is passed over."""
    mine = numerics_dir(campaign, name)

    def made_from(plan_dir: str) -> tuple:
        doc, frozen, engine = (_read_json(os.path.join(plan_dir, file), "") for file in (PLAN_FILE, RULES_FILE, ENGINE_FILE))
        return (engine[TOOL_PART], engine[BUILD_PART], sha256s(doc["files"]), *((doc["long"]["prompt"],) if part else (doc["prompts"], frozen["kl"]["continuation_tokens"])))

    wanted = made_from(mine)
    for campaign_dir in campaign_dirs(campaign.dir):
        for plan_dir in sorted(glob.glob(os.path.join(glob.escape(campaign_dir), NUMERICS_DIR + "*"))):
            files = [os.path.join(plan_dir, part, file) for file in REFERENCE_FILES[part]]
            if plan_dir == mine or not NAME_PATTERN.fullmatch(os.path.basename(plan_dir)) or not all(map(os.path.isfile, files)):
                continue
            try:
                if made_from(plan_dir) == wanted:
                    return os.path.dirname(files[-1])
            except (ValueError, KeyError, TypeError):  # NumericsError and PhaseError are ValueErrors
                continue
    return None


def taken_from(directory: str) -> dict:
    """What `REFERENCE-FROM.json` says of the plan (or the duel) in `directory`: where each part of its reference was taken from, `{}` when it made its own."""
    path = os.path.join(directory, FROM_FILE)
    return _read_json(path, "") if os.path.exists(path) else {}


def record_taken(directory: str, taken: dict) -> None:
    """Write what `taken_from` reads, when it is not what is written already."""
    if taken != taken_from(directory):
        fsio.write_json(os.path.join(directory, FROM_FILE), taken)


def copy_whole(source: str, path: str) -> None:
    """Copy the file `source` to `path` with its time, by which the duels and the check of strata-nemochonk know the files of the tool of now (`newer_than_tool`): beside its place, then renamed, so that a copy
    that a kill cut short is not there. A copy has no log (it stays beside the original), so one that a stopped try left at `path` goes: a file with its log beside it was made here."""
    _remove(path + ".log")
    part = path + ".part"
    shutil.copy2(source, part)
    with open(part, "rb") as stream:
        os.fsync(stream.fileno())
    os.replace(part, path)


def take_reference(campaign: Campaign, name: str, note) -> None:
    """Take the CPU reference that the plan `name` has not made, hours for a large model, from a plan that has made it (`reusable_reference`), each part (`REFERENCE_FILES`) by itself. `run` calls `check_engine`
    just before, so that the plan's own `ENGINE.json` names the engine of now, and what is taken is of it. The distributions are copied last: a part without them is no reference, and is taken again at the next
    run. Where each part comes from is written before the first copy (`record_taken`), because the report is made again at every run, also at those that copy nothing. Once the card has scored the text of the plan
    nothing is taken: a reference that was deleted is made again on that text, and it still says where the text came from. A part whose text (every file but the distributions) is not whole here is made here, and
    says no source any more. When no part was made here (its distributions would have their log beside them) no CPU step is behind the reference, whatever a try that was stopped left: its `PLACEMENT.json` goes,
    before the first copy too."""
    directory, sources = numerics_dir(campaign, name), {}
    parts = tuple(REFERENCE_FILES) if "long" in _read_json(os.path.join(directory, PLAN_FILE), "") else ("",)
    taken, scored = taken_from(directory), os.path.exists(os.path.join(directory, FLOOR_BATCH))
    for part in parts:
        *text, distributions = [os.path.join(directory, part, file) for file in REFERENCE_FILES[part]]
        source = None if scored or os.path.exists(distributions) else reusable_reference(campaign, name, part)
        if source is not None:
            sources[part] = taken[part or "reference"] = source
        elif not all(map(os.path.exists, text)):
            taken.pop(part or "reference", None)
    record_taken(directory, taken)
    if sources and not any(os.path.exists(os.path.join(directory, part, REF_FILE + ".log")) for part in parts if part not in sources):
        _remove(os.path.join(directory, PLACEMENT_FILE))
    for part, source in sources.items():
        note("numerics: " + _taken_line(part, source))
        os.makedirs(os.path.join(directory, part), exist_ok=True)
        for file in REFERENCE_FILES[part]:
            copy_whole(os.path.join(source, file), os.path.join(directory, part, file))


def _taken_line(part: str, source: str) -> str:
    """Where the part `part` of a reference (`LONG_DIR`, or any other word for the prompts that every plan has) was taken from, in words."""
    return "the reference's files%s are those of %s: the same model, prompts and tool" % (" for the long prompt" if part == LONG_DIR else "", source)


# ------------------------------------------------------------------ the proof of one arm, in the caller's process

# What of an arm's entry in PLAN.json tells it from another arm's: its command line (`argv`) has the port and the directory of the launch that was planned, too.
ENTRY_FIELDS = ("name", "engine", "variant", "args", "env")


def is_plan_of(campaign: Campaign, config: dict, name: str, base: arms.ArmSpec, spec: arms.ArmSpec, root: str = "/") -> bool:
    """Whether the plan `name`, which is there, is the one of the arm `spec` alone against `base`: for llama.cpp as the two are planned now (`_plan_entry`, by ENTRY_FIELDS), for strata-q4 as the two arms were given (`spec` of
    `_strata_entry`), whose runs lay the reproducible mode over them."""
    directory = numerics_dir(campaign, name)
    doc = _read_json(os.path.join(directory, PLAN_FILE), "")
    if base.engine == STRATA_ENGINE:
        given = [dataclasses.asdict(dataclasses.replace(each, workloads=list(PLACEHOLDER_WORKLOADS))) for each in (base, spec)]
        return [entry.get("spec") for entry in [doc["base"], *doc["arms"]]] == json.loads(json.dumps(given))
    planned = {each.name: arms.plan_launch(each, os.path.join(directory, "arms", each.name), config, root, campaign.state["invariants"], memory=False) for each in (base, spec)}
    now = [_plan_entry(each, planned[each.name], planned[base.name]) for each in (base, spec)]
    return [[entry.get(key) for key in ENTRY_FIELDS] for entry in [doc["base"], *doc["arms"]]] == [[entry[key] for key in ENTRY_FIELDS] for entry in now]


def prove(campaign: Campaign, config: dict, base: arms.ArmSpec, spec: arms.ArmSpec, name: str, rule_overrides: dict | None = None, root: str = "/", note=print) -> dict:
    """The document of `NUMERICS.json` of the llama.cpp arm `spec` against `base`, made in this process and not by a job: `improve` is a job already, and `run` takes the GPU for itself, only when something is
    missing. The plan `name` (`numerics-...`: a measurement of its own, no phase) is written when it is not there (`write_plan`: every check is its); one that is there must be the plan of these two arms
    (NumericsError otherwise: the name was made for others), and then `run` goes on from its files: nothing that is there is made again but the report. The errors are `write_plan`'s and `run`'s."""
    directory = numerics_dir(campaign, check_name(name))
    path = os.path.join(directory, PLAN_FILE)
    if os.path.exists(path):
        if not is_plan_of(campaign, config, name, base, spec, root):
            raise NumericsError("%s is the plan of other arms than %s and %s as they are now: move that directory away and the check is planned again" % (path, base.name, spec.name))
    else:
        write_plan(campaign, config, base, [spec], rule_overrides, root, name, note)
    return run(campaign, config, root, note, name)


def figures_sentence(found: dict, name: str) -> str:
    """What `NUMERICS.json` says of the arm `name` of a llama.cpp plan, in one sentence: its distance from the reference against the base's, or the reasons for which it did not pass."""
    gate_ = found["arms"][name]
    if not gate_["pass"]:
        return "; ".join(gate_["reasons"])
    limit = next((each["limit"] for each in gate_["limits"] if each["check"] == "mean"), None)
    said = "mean KL20 %.5f against the base's %.5f%s, top-1 %.2f %% against %.2f %%" % (
        gate_["arm"]["mean"], gate_["base"]["mean"], " (%.3f times, at most %g)" % (gate_["ratio"], limit) if gate_["ratio"] is not None else "", gate_["arm"]["top1"], gate_["base"]["top1"])
    if name in found.get("deep", {}).get("reading", {}):
        said += "; " + deep.sentence(found["deep"], name)
    elif name in found.get("not_in_depth", {}):
        said += "; " + found["not_in_depth"][name]
    long = found.get("long")
    return said + ("; on the long prompt (%d tokens, the one that shows a wider micro-batch) %.5f against %.5f" % (long["tokens"], long["arms"][name]["mean"], long["base"]["mean"]) if long else "")


# ------------------------------------------------------------------ strata-q4: the engine follows its own text

def check_own_env(spec: arms.ArmSpec) -> None:
    """PhaseError when the arm sets a variable of the measurement (`OWN_ENV`), in its own `env` or in the `env` its `config_patch` gives the engine: the numerics set
    them, and the engine would follow another text or write another file."""
    section = (spec.config_patch or {}).get(arms.config_path(spec.engine)[0])
    engine_env = section.get("env") if isinstance(section, dict) and isinstance(section.get("env"), dict) else {}
    for key in list(spec.env) + list(engine_env):
        if key in OWN_ENV:
            raise phases.PhaseError("arm %r: %s is set by the numerics themselves: it is how the engine is made to follow the reference" % (spec.name, key))


def _run_of(spec: arms.ArmSpec, base: arms.ArmSpec) -> str:
    """The run of the arm's scored start: `base` for the base arm, `arm-<name>` for the others."""
    return RUN_BASE if spec.name == base.name else "arm-" + spec.name


def strata_env(directory: str, run: str, topk: int) -> dict:
    """The engine variables of a run's measurement. `dump`: the engine writes the tokens of each answer it gives into `tokens/` (`STRATA_DUMP_TOKENS_DIR`: one file for
    each prompt, named by the FNV-1a 64 of its ids). Any other run: a request whose prompt has such a file is made to write those tokens (`STRATA_FOLLOW_DIR`), and the
    engine appends a row for each of them to `<run>.logpos` (`STRATA_FOLLOW_LOGPOS`) with its `topk` most likely ids (`STRATA_LOGPOS_TOPK`)."""
    if run == RUN_DUMP:
        return {"STRATA_DUMP_TOKENS_DIR": os.path.join(directory, TOKENS_DIR)}
    return {"STRATA_FOLLOW_DIR": os.path.join(directory, TOKENS_DIR), "STRATA_FOLLOW_LOGPOS": os.path.join(directory, run + LOGPOS_SUFFIX),
            "STRATA_LOGPOS_TOPK": str(topk)}


def strata_run_spec(spec: arms.ArmSpec, run: str, env: dict) -> arms.ArmSpec:
    """The arm `spec` as the run `run` starts it: named `run` (the directory of its record), with the reproducible mode (`REPRODUCIBLE_ENV`, `REPRODUCIBLE_ARGS`) laid under
    the arm's own `config_patch`, so that the arm's words come after the mode's and win, and `env` (`strata_env`) over all. The patch is the engine's section of the
    launcher's configuration, so the adapter puts the flags after its own and the user's, and the variables in the run config's `env`."""
    section = arms.config_path(spec.engine)[0]
    mode = {section: {"env": dict(REPRODUCIBLE_ENV), "extra_args": list(REPRODUCIBLE_ARGS)}}
    patch = arms.patch_config(arms.patch_config(mode, spec.config_patch or {}), {section: {"env": env}})
    return dataclasses.replace(spec, name=run, config_patch=patch)


PCIE_MODE, PCIE_FRAC = "--pcie-mode", "--pcie-frac"


def _extra_args(spec: arms.ArmSpec) -> list:
    """The engine's own flags that the arm's `config_patch` adds (`extra_args` of the engine's section)."""
    section = (spec.config_patch or {}).get(arms.config_path(spec.engine)[0])
    words = section.get("extra_args") if isinstance(section, dict) else None
    return list(words) if isinstance(words, list) else []


def _flag_value(words: list, flag: str) -> str | None:
    """The word after the last `flag` in `words` (Strata's engines read a flag and its value as two words and take the last of a repeated one), None when there is none."""
    found = None
    for index, word in enumerate(words[:-1]):
        if word == flag:
            found = words[index + 1]
    return found


def _pruned(value):
    """`value` without the empty objects and lists in it: an arm that adds `extra_args: []` or `env: {}` is the arm that adds nothing."""
    if isinstance(value, dict):
        kept = {key: _pruned(found) for key, found in value.items()}
        return {key: found for key, found in kept.items() if found not in ({}, [], None)}
    if isinstance(value, list):
        return [_pruned(found) for found in value]
    return value


def _without_pcie_mode(spec: arms.ArmSpec) -> dict:
    """The arm as a plain object with its name left out and its `--pcie-mode` flag, and the value that goes with it, taken out of the engine's own flags."""
    words, kept, index = _extra_args(spec), [], 0
    while index < len(words):
        if words[index] == PCIE_MODE:
            index += 2
            continue
        kept.append(words[index])
        index += 1
    section = arms.config_path(spec.engine)[0]
    patch = copy.deepcopy(spec.config_patch or {})
    if isinstance(patch.get(section), dict):
        patch[section]["extra_args"] = kept
    return _pruned({**dataclasses.asdict(spec), "name": "", "config_patch": patch})


def check_pcie_mode(base: arms.ArmSpec, arm: arms.ArmSpec) -> None:
    """PhaseError for a strata-q4 arm that differs from the base in `--pcie-mode` alone while the reproducible mode runs both at `--pcie-frac 0` (`REPRODUCIBLE_ARGS`; an arm's own
    `--pcie-frac` wins over the mode's, and what the base and the arm have alike is not a difference). At a share of 0 the link carries none of the misses of the experts, so
    there is nothing for the mode to move: the arm reads exactly 0 against the base whatever the mode does, and a check that cannot fail was passed as a check. The way to
    measure the mode is the same non-zero `--pcie-frac` in the `extra_args` of the base's and the arm's `config_patch`."""
    if _flag_value(_extra_args(arm), PCIE_MODE) == _flag_value(_extra_args(base), PCIE_MODE) or _without_pcie_mode(arm) != _without_pcie_mode(base):
        return
    share = [_flag_value(REPRODUCIBLE_ARGS + _extra_args(spec), PCIE_FRAC) for spec in (base, arm)]
    try:
        zero = all(float(word) == 0 for word in share)
    except (TypeError, ValueError):
        return  # a share that is no number is the engine's to refuse
    if zero:
        raise phases.PhaseError("arm %r differs from the base in %s alone, and the reproducible mode runs both at %s 0, which empties the share of the misses that the PCIe link "
                                "carries: there is nothing for the mode to move, so the arm would read exactly 0 against the base whatever the mode does, and the check cannot fail. "
                                "Give the base and the arm the same %s (0.15, say) in the `extra_args` of their `config_patch`: an arm's own flags win over the mode's"
                                % (arm.name, PCIE_MODE, PCIE_FRAC, PCIE_FRAC))


def _strata_entry(spec: arms.ArmSpec, planned: dict) -> dict:
    """The entry of `PLAN.json` of a strata-q4 arm: the arm as it was given (`spec`, the fields of an `ArmSpec`: a run lays the reproducible mode and the measurement over
    it when it starts), and, from the planned launch of its scored run, the server's command line and the variables the launch sets (`env_set`)."""
    return {"name": spec.name, "engine": spec.engine, "variant": spec.variant, "argv": planned["argv"], "env": dict(planned["env_set"]), "spec": dataclasses.asdict(spec)}


def _count_lines(path: str) -> int:
    try:
        with open(path, "rb") as stream:
            return sum(1 for _ in stream)
    except FileNotFoundError:
        return 0


def _usage(answer: dict, file: str) -> tuple:
    """(prompt tokens, completion tokens) an answer of the server says it read and wrote."""
    usage = answer.get("usage") if isinstance(answer, dict) else None
    found = [usage.get(key) if isinstance(usage, dict) else None for key in ("prompt_tokens", "completion_tokens")]
    if not all(isinstance(number, int) and not isinstance(number, bool) for number in found):
        raise NumericsError("%s: the answer of the server has no usage.prompt_tokens and usage.completion_tokens" % file)
    return found[0], found[1]


def _read_ids(path: str) -> list:
    """The ids of a token file of the engine: `id,id,...` and a newline."""
    with open(path, encoding="utf-8") as stream:
        return [int(word) for word in stream.read().strip().split(",") if word]


def _strata_session(run: str, prompts: list, n_tokens: int, directory: str, records: list):
    """The `session` of `arms.run_arm` for the run `run`: ask each prompt, in order, for `n_tokens` tokens, and append a record of it to `records`. For `dump`
    the record is `{"name", "file", "key", "prompt_tokens", "tokens"}`: the key of the token file that appeared in `tokens/` while the engine answered, and how many
    ids it holds. For a scored run `{"name", "file", "first_line", "end_line", "prompt_tokens", "completion_tokens"}`: the lines of `<run>.logpos` that this request
    added. A request that leaves no file, or no row, is a NumericsError that fails the run."""
    tokens_dir, logpos = os.path.join(directory, TOKENS_DIR), os.path.join(directory, run + LOGPOS_SUFFIX)

    def session(ask) -> None:
        for prompt in prompts:
            name = os.path.splitext(prompt["file"])[0]
            before = set(os.listdir(tokens_dir)) if run == RUN_DUMP else _count_lines(logpos)
            prompt_tokens, completion_tokens = _usage(ask(prompt["text"], n_tokens), prompt["file"])
            if run == RUN_DUMP:
                fresh = sorted(set(os.listdir(tokens_dir)) - before)
                if len(fresh) != 1 or not fresh[0].endswith(".txt"):
                    raise NumericsError("prompt %s: the engine wrote %d token files for it, not one (a build with no STRATA_DUMP_TOKENS_DIR, or a prompt of the same ids as an "
                                        "earlier one)" % (name, len(fresh)))
                records.append({"name": name, "file": prompt["file"], "key": fresh[0][:-len(".txt")], "prompt_tokens": prompt_tokens,
                                "tokens": len(_read_ids(os.path.join(tokens_dir, fresh[0])))})
                continue
            end = _count_lines(logpos)
            if end == before:
                raise NumericsError("prompt %s: the engine wrote no row to %s (a build with no STRATA_FOLLOW_LOGPOS, or no token file of the reference for this prompt)"
                                    % (name, logpos))
            records.append({"name": name, "file": prompt["file"], "first_line": before, "end_line": end, "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens})

    return session


def _strata_marker(directory: str, run: str) -> str:
    """The file whose existence says that the run is done: written last, whole, by the run that made the others."""
    return os.path.join(directory, DUMP_FILE if run == RUN_DUMP else run + SPANS_SUFFIX)


def _strata_run(campaign: Campaign, config: dict, frozen: dict, prompts: list, directory: str, run: str, entry: dict, root: str, note) -> None:
    """One run of a strata-q4 plan: one start of the arm's engine in the reproducible mode, asked the prompts (`_strata_session`), its record in `arms/<run>/`. What an
    earlier try of the run left (its tokens, its rows, its record, which `arms.run_arm` never runs over) is removed first. The marker file (`_strata_marker`) is written
    when the engine answered everything; an engine that failed is NumericsError naming the run and the reason."""
    rules_kl = frozen["kl"]
    if run == RUN_DUMP:
        shutil.rmtree(os.path.join(directory, TOKENS_DIR), ignore_errors=True)
        os.makedirs(os.path.join(directory, TOKENS_DIR))
    else:
        _remove(os.path.join(directory, run + LOGPOS_SUFFIX))
    shutil.rmtree(os.path.join(directory, ARMS_DIR, run), ignore_errors=True)
    records: list = []
    spec = strata_run_spec(series.spec_from_dict(entry["spec"]), run, strata_env(directory, run, rules_kl["topk"]))
    result = arms.run_arm(spec, os.path.join(directory, ARMS_DIR), frozen, config, root=root, note=note, invariants=campaign.state["invariants"],
                          session=_strata_session(run, prompts, rules_kl["continuation_tokens"], directory, records))
    if result["failed"]:
        raise NumericsError("%s: the engine run failed: %s (%s)" % (run, result["failed"], os.path.join(directory, ARMS_DIR, run)))
    fsio.write_json(_strata_marker(directory, run), {"prompts": records} if run == RUN_DUMP else {"run": run, "prompts": records})


def _run_strata(campaign: Campaign, config: dict, doc: dict, frozen: dict, prompts: list, root: str, note, name: str, held: bool | launcher.Hold) -> dict:
    """The run of a strata-q4 plan: each run that has no marker file (`_strata_marker`), in order, in one GPU hold (none when the caller holds it: `held`), the card waited
    for before each start (and the launcher asked, before each, whether it still holds the reservation: `run`), the engine looked at before each and before the report (`check_engine`); then the report."""
    directory = numerics_dir(campaign, name)
    base = doc["base"]
    runs = [(RUN_DUMP, base, "the reference tokens"), (RUN_BASE, base, "the base"), (RUN_FLOOR, base, "the base again, the floor")]
    runs += [("arm-" + entry["name"], entry, "arm %s" % entry["name"]) for entry in doc["arms"]]
    missing = [item for item in runs if not os.path.exists(_strata_marker(directory, item[0]))]
    if missing:
        with contextlib.nullcontext(held) if held else series.gpu_hold(campaign, config, "numerics of %s" % campaign.state["slug"], note) as rid:
            for run, entry, what in missing:
                launcher.check_held(rid)
                jobs.set_status("numerics: %s" % what)
                series.wait_for_card(root, note)
                check_engine(campaign, config, doc, name)
                note("numerics: %s, on the GPU" % what)
                with _broken_engine_first(config, doc):
                    _strata_run(campaign, config, frozen, prompts, directory, run, entry, root, note)
    jobs.set_status("numerics: the report")
    check_engine(campaign, config, doc, name)
    return _report_strata(campaign, doc, frozen, name)


# The line that Strata prints when it fills the expert cache of the card: the number of experts the cache holds is what the free VRAM allowed at that start (4717 or 4718 for
# one model in one night), and engines/README.md makes the same number a condition of a result that is claimed to be bitwise the same: an expert that is in the cache
# of one run and on the CPU in the other is computed by another kernel.
_CACHE_SLOTS = re.compile(r"filling the GPU's expert cache \((\d+) experts")


def _cache_slots(directory: str, run: str) -> int | None:
    """How many experts the expert cache of the run held (the line of `_CACHE_SLOTS` in the run's `engine.log`), None when the log has no such line or cannot be read."""
    try:
        with open(os.path.join(directory, ARMS_DIR, run, "engine.log"), encoding="utf-8", errors="replace") as stream:
            found = _CACHE_SLOTS.search(stream.read())
    except OSError:
        return None
    return int(found.group(1)) if found else None


def bitwise_word(verdict: dict, same_slots: bool | None, arm_slots: int | None, base_slots: int | None) -> str:
    """In words, whether a strata-q4 arm reproduced the base bit for bit: `exact`, `not exact (max KL20 x)`, or, when the expert cache held another number of experts than the
    base's, `not comparable: ...`: one expert more or less on the card is computed by another kernel, and the record could not say whether the change or the cache moved the bits.
    A run whose log does not say how many experts its cache held (`same_slots` None) gets `(the experts in the cache were not found in the log)` after the word.
    `verdict` is `kl.gate`'s, which tells `exact` only against a floor that is exactly 0 (else it is None and so is the word: `n/a`)."""
    if same_slots is False:
        return "not comparable: the expert cache held %d experts, the base's %d" % (arm_slots, base_slots)
    if verdict["exact"] is None:
        return "n/a"
    word = "exact" if verdict["exact"] else "not exact (max KL20 %.3g)" % verdict["arm"]["max"]
    return word + (" (the experts in the cache were not found in the log)" if same_slots is None else "")


def _logpos_row(path: str, number: int, line: str) -> kl.Row:
    """The `kl.Row` of one line of STRATA_FOLLOW_LOGPOS (`LOGPOS_FIELDS` columns, then `id:logprob` pairs, most likely first). The two columns of the extra id are not read."""
    fields = line.split("\t")
    if len(fields) <= LOGPOS_FIELDS:
        raise NumericsError("%s:%d: a row has %d fields: the engine writes %d (the position, the forced token, its logprob, the argmax, its logprob, the match and two logprobs "
                            "of the extra id) and then id:logprob pairs, which STRATA_LOGPOS_TOPK asks for" % (path, number, len(fields), LOGPOS_FIELDS))
    try:
        pos, target, argmax = int(fields[0]), int(fields[1]), int(fields[3])
        lp_target, lp_argmax = float(fields[2]), float(fields[4])
    except ValueError as error:
        raise NumericsError("%s:%d: %s" % (path, number, error)) from None
    if not math.isfinite(lp_argmax):
        raise NumericsError("%s:%d: the argmax's logprob is not a finite number" % (path, number))
    top: dict = {}
    for pair in fields[LOGPOS_FIELDS:]:
        id_text, colon, lp_text = pair.partition(":")
        try:
            id_, lp = int(id_text), float(lp_text)
        except ValueError:
            raise NumericsError("%s:%d: %r is not id:logprob" % (path, number, pair)) from None
        if not math.isfinite(lp):
            raise NumericsError("%s:%d: the logprob in %r is not a finite number" % (path, number, pair))
        if id_ in top:
            raise NumericsError("%s:%d: id %d is listed twice" % (path, number, id_))
        top[id_] = lp
    return kl.Row(pos, target, lp_target, argmax, lp_argmax, top)


def strata_rows(logpos_path: str, spans: list) -> dict:
    """The rows of a run that the gate reads, `{prompt name: [kl.Row]}` as `kl.read_rows` gives them for a `ref_tool` file, from the STRATA_FOLLOW_LOGPOS file
    `logpos_path` of the engine and the `spans` of the requests that wrote it (`{"name", "first_line", "end_line", "prompt_tokens"}`: the lines each added, which
    `_strata_session` recorded). The engine writes one row for each token it was forced to write, with the position of the token that is its input: the last token of the
    prompt (position `prompt_tokens - 1`, the row of the first token) and then one more for each token. The logprobs are the engine's log-softmax of its FP32 head over the
    whole vocabulary and the ids are the most likely ones, so `kl.kl20` renormalises both sides over the reference's top ids itself, as it does for `ref_tool`. Rows of the
    prompt itself (a merged first window writes them: positions before the last prompt token) are left out, and so are rows whose target is negative: a window row past the
    forced text has the target -1 (`fol_tg[i] = -1`, `generate.cpp`), `Verifier::window_logprobs` skips it (`if (tgt < 0 || tgt >= n_vocab_) continue;`, `verify.cpp`), and
    how many such rows a prompt would have depends on the drafts, so a build that wrote them would give two runs other positions. NumericsError, naming the file and the line or the prompt, for a
    line that is not a row, a prompt with no row, a first row that is not at the last prompt token, and positions that do not follow one by one."""
    try:
        with open(logpos_path, encoding="utf-8") as stream:
            lines = stream.read().splitlines()
    except OSError as error:
        raise NumericsError("cannot read %s: %s" % (logpos_path, error.strerror or error)) from None
    found: dict = {}
    for span in spans:
        name, first = span["name"], span["prompt_tokens"] - 1
        if span["end_line"] > len(lines):
            raise NumericsError("%s has %d lines, the record of prompt %s says its rows end at line %d" % (logpos_path, len(lines), name, span["end_line"]))
        rows = [_logpos_row(logpos_path, number + 1, lines[number]) for number in range(span["first_line"], span["end_line"])]
        rows = [row for row in rows if row.pos >= first and row.target >= 0]
        if not rows:
            raise NumericsError("%s: no row of prompt %s: the engine wrote none for it (a build with no STRATA_FOLLOW_LOGPOS, or no token file of the reference for this "
                                "prompt)" % (logpos_path, name))
        if rows[0].pos != first:
            raise NumericsError("%s: the first row of prompt %s is at position %d, the prompt has %d tokens, so it should be at %d"
                                % (logpos_path, name, rows[0].pos, span["prompt_tokens"], first))
        for earlier, row in zip(rows, rows[1:]):
            if row.pos != earlier.pos + 1:
                raise NumericsError("%s: prompt %s: position %d follows position %d" % (logpos_path, name, row.pos, earlier.pos))
        found[name] = rows
    return found


# ------------------------------------------------------------------ the report

def report_files(campaign: Campaign, name: str = NUMERICS_DIR) -> tuple:
    """(NUMERICS.json, NUMERICS.md) of the plan `name`: for phase 9 the first is the file `next_step` looks for (`campaign.REPORT_STEPS`)."""
    json_path = os.path.join(numerics_dir(campaign, name), os.path.basename(REPORT_STEPS["numerics"][0]))
    return json_path, os.path.join(os.path.dirname(json_path), "NUMERICS.md")


def reference_rows(path: str, rows: list, record: dict) -> dict:
    """The rows of `path`, a file of the reference's distributions, by prompt name (`kl.read_rows`), for the prompts `rows` (of `ids.jsonl`) and the thinking `record`. The row whose target is a closing
    marker that `ref_tool` wrote (`thinking.closed_here`) has no target here (`lp_target` nan), so it is not in `target_lp_change`: that figure is about the tokens that the reference chose, and it did
    not choose this one. In the check of strata-nemochonk the row would even count as a gain of the engine: its row lists 64 ids, so the marker has the log-probability of the least likely of them there
    (`ncnumerics.aim`), and its own in this file, many nats lower."""
    closed = thinking.closed_here(rows, record)
    written = {row["name"]: len(row["ids"]) - 1 + record["thought_tokens_max"] for row in rows if row["name"] in closed}
    return {name: [dataclasses.replace(each, lp_target=math.nan) if each.pos == written.get(name) else each for each in found] for name, found in kl.read_rows(path).items()}


def _points(directory: str, file: str, ref: dict, lengths: dict, rules_kl: dict) -> list:
    return kl.positions(ref, kl.read_rows(os.path.join(directory, file)), lengths, rules_kl["flip_margin_nats"], rules_kl["topk"])


# The rules that are limits of the gate: the numbers that decide whether an arm passes. They are the user's, model by model: a plan that sets one says why (`check_limit_reason`).
LIMIT_RULES = ("max_ratio", "max_p95_ratio", "top1_points", "zero_floor_kl_max", "zero_floor_top1_min_pct", "floor_kl_max", "floor_top1_min_pct", "window_rows_min")


def limits_changed(frozen: dict) -> dict | None:
    """The limits of the gate that this plan sets differently from the defaults, `{"rules": {"kl.<name>": {"value", "default"}}, "reason": the rules' notes}`, or None
    when it sets none: what the report says beside its verdicts."""
    changed = {name: found for name, found in rules.differences(frozen).items() if name.startswith("kl.") and name[3:] in LIMIT_RULES}
    return {"rules": changed, "reason": frozen["notes"]} if changed else None


def check_limit_reason(resolved: dict) -> None:
    """PhaseError when a limit of the gate is set differently from the default and the rules have no `notes`: a limit is the user's decision for a model (a model whose own
    correct runs differ by more than the default allows, an architecture that measures a rounding change above `zero_floor_kl_max`), and the decision is recorded with its
    reason, in `RULES.json` and in the report: `--rule kl.max_ratio=1.2 --rule notes="why"`."""
    changed = limits_changed(resolved)
    if changed is not None and not changed["reason"].strip():
        raise phases.PhaseError("%s differ%s from the defaults and the rules say no reason: a limit of the gate is set for a model by the user, and the reason is recorded "
                                "with it (--rule notes=\"...\")" % (", ".join(changed["rules"]), "s" if len(changed["rules"]) == 1 else ""))


def parts_summaries(points: list, lengths: dict, closes: dict) -> dict:
    """`{"thought": kl.summary, "answer": kl.summary}` of the parts of a run that have a continuation position (`kl.by_part`): `{}` when no prompt has a thought, as
    then the whole continuation is the one part and the run's own summary says it."""
    if not closes:
        return {}
    return {part: kl.summary(found) for part, found in kl.by_part(points, lengths, closes).items() if any(not point["first"] for point in found)}


def thinking_report(record: dict, rows: list, closes: dict, n_gen: int, base_parts: dict) -> dict:
    """What the report says about thinking: the record's words (`thinking.describe`), the cap of the thought and the answer that follows it, how many prompts
    start with a thought, which of those never closed it (their answer is not scored), whose thought `ref_tool` closed (`thinking.closed_here`), where the model ended right after the marker
    (`thinking.unanswered`: no answer either), and how many continuation positions are thought and how many answer."""
    return {"mode": record["mode"], "source": record["source"], "text": thinking.describe(record, n_gen), "open": record["open"], "close": record["close"],
            "efforts": record["efforts"], "thought_tokens_max": record["thought_tokens_max"], "answer_tokens": n_gen, "thought_prompts": len(closes),
            "unfinished": thinking.unfinished(rows, record), "closed_here": thinking.closed_here(rows, record), "unanswered": thinking.unanswered(rows, record),
            "positions": {part: summary["n"] for part, summary in base_parts.items()}}


def closed_text(scored: dict) -> str:
    """`thinking.closed_text` of what a report says about thinking (`thinking_report`), "" when no thought that `ref_tool` closed has an answer after it."""
    closed = thinking.answered_here(scored)
    return thinking.closed_text(len(closed), scored["thought_prompts"], scored["thought_tokens_max"]) if closed else ""


def _gate_line(found: dict) -> dict:
    """The few numbers of a gate that the check of the gate itself keeps: the verdict, its reasons, the ratios and the reading against the noise."""
    return {key: found[key] for key in ("pass", "reasons", "ratio", "p95_ratio", "top1_points", "within_noise")}


def _judge_long(found: dict, name: str, mine: dict, rules_kl: dict) -> None:
    """Judge an arm on the long prompt by itself, against the base on it, and write it in the report `found`: in the means of the gate it is one prompt among the others, which a wrong wide batch leaves as they were. One
    prompt has too few positions for the gate's limits (one token of them is over a point of the top-1 rate), so what does not pass is an arm that is `degraded` beside the base, by the limits of `kl.floor_class`."""
    long, gate_ = found["long"], found["arms"][name]
    base = long["base"]
    says = kl.floor_class(mine, base, rules_kl)
    long["arms"][name] = {**mine, "says": says}
    if says == "degraded":
        gate_["pass"] = False
        gate_["reasons"].insert(0, "on the long prompt (%d tokens, the one that shows a wider micro-batch) mean KL20 %.5f against the base's %.5f and top-1 %.2f %% against %.2f %%: it is degraded "
                                   "(more than %g times, or over %g points, kl.floor_degraded and kl.degraded_top1_points)" % (
                                       long["tokens"], mine["mean"], base["mean"], mine["top1"], base["top1"], rules_kl["floor_degraded"], rules_kl["degraded_top1_points"]))


def _report(campaign: Campaign, doc: dict, rows: list, frozen: dict, where: dict, name: str, depth: dict | None = None) -> dict:
    """Make `NUMERICS.json` and `NUMERICS.md` from the files of the run: `{"base_name", "cpu_steps", "mem_available_bytes", "model_bytes", "reference_from", "thinking", "floor",
    "floor_gate", "limits_changed", "base", "arms"}`. `where` is the placement of the CPU steps (`placement`: its three keys come first). `reference_from` is where the parts of the
    reference that this plan did not make were taken from (`taken_from`). `thinking` is what the chat
    template says about thinking and what was scored (`thinking_report`); `floor` is `kl.floor` (`mean`, `p95`, `top1`) with the two summaries it is made of, `batch` and
    `decode`; `floor_gate` is the gate applied to the file's own two correct runs, each as the arm and as the base (`kl.gate`): when it fails, the limits are tighter than
    this model's own noise and the user decides what to do (`RULES.md`); `limits_changed` the limits this plan sets (`limits_changed`); `base` the summary of the
    base arm (`kl.summary`) with `floor`, its class against the floor, and `parts` (the thought and the answer, for a model that thinks whatever the request says);
    `arms` the gate (`kl.gate`) of each arm against the base, with `parts` too; `long` (of a plan that has one: an arm reads in wider batches than the base) the long prompt by itself: `{"file", "tokens", "positions", "base", "arms"}`, the summaries with what each arm
    is beside the base on it (`_judge_long`), which an arm must pass besides the gate; `deep` (`depth`, of a plan that has it: `deep.Runs.judged`) the verdicts on the deep texts, which an arm must pass too, and `not_in_depth` the arms that run a patch and
    have no such verdict, with the reason (`deep.not_judged`)."""
    directory = numerics_dir(campaign, name)
    rules_kl = frozen["kl"]
    record = read_thinking(directory)
    lengths = {row["name"]: len(row["ids"]) for row in rows}
    closes = thinking.closes(rows, record)
    ref = {**reference_rows(os.path.join(directory, REF_FILE), rows, record), **(kl.read_rows(os.path.join(directory, LONG_DIR, REF_FILE)) if "long" in doc else {})}
    batch_points, decode_points = _points(directory, FLOOR_BATCH, ref, lengths, rules_kl), _points(directory, FLOOR_DECODE, ref, lengths, rules_kl)
    batch, decode = kl.summary(batch_points), kl.summary(decode_points)
    floor = {**kl.floor(batch, decode), "batch": batch, "decode": decode}
    base_points = _points(directory, "arm-%s.tsv" % doc["base"]["name"], ref, lengths, rules_kl)
    base = kl.summary(base_points)
    base_parts = parts_summaries(base_points, lengths, closes)
    found = {"base_name": doc["base"]["name"], **where, "reference_from": taken_from(directory),
             "thinking": thinking_report(record, rows, closes, rules_kl["continuation_tokens"], base_parts), "floor": floor,
             "floor_gate": {"batch as the arm": _gate_line(kl.gate(batch_points, decode_points, floor, rules_kl)),
                            "token by token as the arm": _gate_line(kl.gate(decode_points, batch_points, floor, rules_kl))},
             "limits_changed": limits_changed(frozen), "base": {**base, "floor": kl.floor_class(base, floor, rules_kl), "parts": base_parts}, "arms": {}}
    if "long" in doc:
        named = os.path.splitext(doc["long"]["prompt"]["file"])[0]
        alone = kl.summary([point for point in base_points if point["name"] == named])
        found["long"] = {"file": doc["long"]["prompt"]["file"], "tokens": lengths[named], "positions": alone["n"], "base": alone, "arms": {}}
    for entry in doc["arms"]:
        points = _points(directory, "arm-%s.tsv" % entry["name"], ref, lengths, rules_kl)
        found["arms"][entry["name"]] = {**kl.gate(points, base_points, floor, rules_kl), "parts": parts_summaries(points, lengths, closes)}
        if "long" in doc:
            _judge_long(found, entry["name"], kl.summary([point for point in points if point["name"] == named]), rules_kl)
    if depth is not None:
        found["deep"] = depth
        for arm in depth["reading"]:
            why = deep.reasons(depth, arm)
            found["arms"][arm]["reasons"] += why
            found["arms"][arm]["pass"] = found["arms"][arm]["pass"] and not why
    if left_out := deep.not_judged(doc):
        found["not_in_depth"] = left_out
    try:
        json.dumps(found, allow_nan=False)  # a file never holds Infinity or NaN
    except ValueError:
        raise NumericsError("the numbers of the report are not all finite: a run printed a distribution with no finite logprob") from None
    json_path, markdown_path = report_files(campaign, name)
    fsio.write_json(json_path, found)
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(markdown(found, doc))
    campaign.journal("numerics", "\n".join(summary_lines(found) + ["file: %s" % json_path]))
    return found


def _report_strata(campaign: Campaign, doc: dict, frozen: dict, name: str) -> dict:
    """Make `NUMERICS.json` and `NUMERICS.md` of a strata-q4 plan from the files of its runs: `{"base_name", "floor", "arms"}`. `base` (the base forced with the
    reference tokens) is the reference of every other run: `floor` is the summary (`kl.summary`) of the base's second start against its first, the engine's own noise, which is
    exactly 0 when the reproducible mode held; `arms` the gate (`kl.gate`) of each arm against that second start, the floor taking the place that the base takes for
    llama.cpp (the base itself is the reference, so its distance from it is 0 by definition and tells nothing); with a floor of exactly 0 the gate judges by the
    absolute limits of the rules (`kl.gate`). Every run must have read each prompt as the dump did (the same
    number of prompt tokens), and the rows of the runs must be at the same positions (`kl.positions`)."""
    directory = numerics_dir(campaign, name)
    rules_kl = frozen["kl"]
    dump = _read_json(os.path.join(directory, DUMP_FILE), "`numerics-run` writes it")["prompts"]
    lengths = {record["name"]: record["prompt_tokens"] for record in dump}
    spans = {}
    for run in [RUN_BASE, RUN_FLOOR] + ["arm-" + entry["name"] for entry in doc["arms"]]:
        records = _read_json(_strata_marker(directory, run), "`numerics-run` writes it")["prompts"]
        if [record["name"] for record in records] != [record["name"] for record in dump]:
            raise NumericsError("%s does not hold the prompts of %s: delete it (and the %s it names) to make the run again"
                                % (_strata_marker(directory, run), DUMP_FILE, run + LOGPOS_SUFFIX))
        for record in records:
            if record["prompt_tokens"] != lengths[record["name"]]:
                raise NumericsError("%s: %d tokens in the dump, %d in %s: the runs did not read the same prompt" % (record["name"], lengths[record["name"]],
                                                                                                                 record["prompt_tokens"], run))
        spans[run] = records

    def points(run: str) -> list:
        rows = strata_rows(os.path.join(directory, run + LOGPOS_SUFFIX), spans[run])
        return kl.positions(reference, rows, lengths, rules_kl["flip_margin_nats"], rules_kl["topk"])

    reference = strata_rows(os.path.join(directory, RUN_BASE + LOGPOS_SUFFIX), spans[RUN_BASE])
    floor_points = points(RUN_FLOOR)
    floor = kl.summary(floor_points)
    slots = {run: _cache_slots(directory, run) for run in [RUN_BASE, RUN_FLOOR] + ["arm-" + entry["name"] for entry in doc["arms"]]}
    found = {"base_name": doc["base"]["name"], "floor": floor, "slots": {"base": slots[RUN_BASE], "floor": slots[RUN_FLOOR]}, "limits_changed": limits_changed(frozen), "arms": {}}
    for entry in doc["arms"]:
        verdict = kl.gate(points("arm-" + entry["name"]), floor_points, floor, rules_kl)
        same = None if None in (slots["arm-" + entry["name"]], slots[RUN_BASE]) else slots["arm-" + entry["name"]] == slots[RUN_BASE]
        found["arms"][entry["name"]] = {**verdict, "slots": {"arm": slots["arm-" + entry["name"]], "base": slots[RUN_BASE], "same": same},
                                        "bitwise": bitwise_word(verdict, same, slots["arm-" + entry["name"]], slots[RUN_BASE])}
    try:
        json.dumps(found, allow_nan=False)  # a file never holds Infinity or NaN
    except ValueError:
        raise NumericsError("the numbers of the report are not all finite: a run printed a distribution with no finite logprob") from None
    json_path, markdown_path = report_files(campaign, name)
    fsio.write_json(json_path, found)
    with open(markdown_path, "w", encoding="utf-8") as stream:
        stream.write(markdown(found, doc, rules_kl))
    campaign.journal("numerics", "\n".join(summary_lines(found) + ["file: %s" % json_path]))
    return found


def fixed(value, places: int = 3) -> str:
    """`value` with `places` decimals, `n/a` for None."""
    return "n/a" if value is None else "%.*f" % (places, value + 0.0)  # + 0.0: a negative zero is written 0


def verdict_text(found: dict) -> str:
    """The verdict of a gate with its reasons. One that only the deep texts left open is not called a failure: its reasons begin `not settled: `."""
    said = "; ".join(found["reasons"])
    return "PASS" if found["pass"] else said if found["reasons"] and all(reason.startswith(deep.NOT_SETTLED) for reason in found["reasons"]) else "FAIL: " + said


def summary_lines(found: dict) -> list:
    """The few lines of a report that the journal keeps."""
    floor = found["floor"]
    if "base" not in found:  # a strata-q4 plan: the floor is the base's second start
        lines = ["numerics: base %s against itself again, mean KL20 %.5f (p95 %.5f), top-1 %.2f %%" % (found["base_name"], floor["mean"], floor["p95"], floor["top1"])]
    else:
        base = found["base"]
        lines = ["numerics: base %s mean KL20 %.5f (floor %.5f, %s), top-1 %.2f %%" % (found["base_name"], base["mean"], floor["mean"], base["floor"], base["top1"])]
        lines.append("numerics: %s" % found["thinking"]["text"])
        if closed := closed_text(found["thinking"]):
            lines.append("numerics: %s" % closed)
        lines += ["numerics: " + _taken_line(part, source) for part, source in found["reference_from"].items()]
        for how, gate in found["floor_gate"].items():
            if not gate["pass"]:
                lines.append("numerics: the gate fails the file's own two correct runs (%s): %s" % (how, verdict_text(gate)))
    for name, gate in found["arms"].items():
        line = "%s: %s" % (name, "PASS, ratio %s" % fixed(gate["ratio"]) if gate["pass"] else verdict_text(gate))
        if gate.get("bitwise") not in (None, "n/a"):
            line += "; bitwise: %s" % gate["bitwise"]
        lines.append(line)
    return lines


def _arm_rows(found: dict) -> list:
    """The rows of the table of the arms: the same for llama.cpp and for strata-q4."""
    rows = []
    for name, gate in found["arms"].items():
        flips = gate["flips"]
        rows.append((name, fixed(gate["arm"]["mean"], 5), fixed(gate["ratio"]), fixed(gate["p95_ratio"]), "%+.2f" % gate["top1_points"],
                     "%+g (%g to %g)" % (flips["diff"], flips["low"], flips["high"]), gate["floor"], verdict_text(gate)))
    return rows


ARM_HEADER = ["arm", "mean KL20", "ratio", "p95 ratio", "top-1 points", "confident flips, difference (95 % interval)", "floor", "verdict"]
DISTRIBUTION_HEADER = ["run", "mean KL20", "median", "p95", "max", "top-1 %", "confident flips", "change of the reference token's logprob", "mass outside the reference's top ids "
                       "(the reference's own)"]
CHECK_HEADER = ["arm", "check", "value", "limit", "rule", "holds"]


def _count(value) -> str:
    """A count for a report, `n/a` for one that was not found."""
    return "n/a" if value is None else str(value)


def _distribution_row(label: str, found: dict) -> tuple:
    """One row of the table of distributions: the numbers of a `kl.summary` that the gate does not use and the user needs to see against its limits."""
    return (label, fixed(found["mean"], 5), fixed(found["median"], 5), fixed(found["p95"], 5), fixed(found["max"], 3), fixed(found["top1"], 2), found["flips"],
            fixed(found.get("target_lp_change"), 4), "%s (%s)" % (fixed(found.get("outside_mass"), 4), fixed(found.get("ref_outside_mass"), 4)))


def _limit_lines(found: dict) -> list:
    """The section of NUMERICS.md that says what each arm was held to: every check of the gate with its value, its limit and the rule that sets it, and, beside them, how far
    apart the floor's two correct runs are and whether the arm is within that distance (a reading, not a verdict), the limits this plan changed and why."""
    rows = []
    for name, gate in found["arms"].items():
        for item in gate["limits"]:
            rows.append((name, item["check"], fixed(item["value"], 4), "%s %s" % (item["op"], fixed(item["limit"], 4)), item["rule"], "yes" if item["pass"] else "**no**"))
    lines = ["", "## The limits", "",
             "What each arm is held to, check by check: the value it measured, the limit, the rule of `RULES.json` that sets it. A limit is the user's to set for a model "
             "(`--rule kl.max_ratio=1.2 --rule notes=\"why\"`: the reason is recorded with the limit and is shown here), and the numbers below are what the user reads to set it.", ""]
    lines += markdown_table(CHECK_HEADER, rows)
    lines += ["", "`mean` and `p95` are the arm's over the base's, `top1` the points of top-1 agreement below the base's, `flips` the low end of the 95 % interval of the arm's confident flips minus the base's; "
              "against a baseline that is exactly 0 (the limits of the absolute rules) `mean` is the arm's mean KL20 and `top1` its top-1 percent, which must be at least the limit."]
    spreads = {name: gate["spread"] for name, gate in found["arms"].items() if gate.get("spread") is not None}
    if spreads:
        spread = next(iter(spreads.values()))
        lines += ["", "The file's own two correct runs on the GPU, in one batch and token by token, differ from each other by %s in the mean KL20, %s in the p95 and %s points of top-1: "
                  "that is the least that two correct engines are apart on this model, whatever the limits say. Within that distance of the baseline (or within the limits) is, "
                  "per arm: %s. It is a reading and it decides nothing." % (fixed(spread["mean"], 5), fixed(spread["p95"], 5), fixed(spread["top1"], 2),
                                                                         ", ".join("%s %s" % (name, "yes" if gate["within_noise"] else "no")
                                                                                   for name, gate in found["arms"].items() if gate["within_noise"] is not None))]
    floor_gate = found.get("floor_gate")
    if floor_gate:
        failed = {how: gate for how, gate in floor_gate.items() if not gate["pass"]}
        if failed:
            lines += ["", "**The gate fails the file's own two correct runs** (%s). Its limits are tighter than this model's own noise, so an arm that only reorders the "
                      "arithmetic can fail them for the same reason; the arms above are judged by the limits as they are set, and widening them is the user's decision."
                      % "; ".join("%s: %s" % (how, verdict_text(gate)) for how, gate in failed.items())]
        else:
            lines += ["", "The gate passes the file's own two correct runs, each as the arm and as the base: the limits are wider than this model's own noise."]
    changed = found.get("limits_changed")
    if changed:
        lines += ["", "Limits set for this model: %s. Reason: %s" % (rules.describe(changed["rules"]), changed["reason"].strip())]
    return lines + [""]


def strata_markdown(found: dict, doc: dict, rules_kl: dict) -> str:
    """NUMERICS.md of a strata-q4 plan: what was measured, the floor (the base's second start against its first), the arms, which of them are bitwise the base and with how many
    experts in the cache, and what each was held to. `rules_kl` is the plan's `kl` rules: the limits of an exact floor are said with their numbers."""
    floor = found["floor"]
    exact = floor["max"] == 0 and floor["top1"] == 100.0
    lines = ["# Numerics of %s on %s" % (os.path.basename(doc["model"]), doc["base"]["engine"]), "",
             "Teacher-forced KL20 against the base itself: `%s` answered each of %d prompts (greedy), the engine wrote those answers down, and every run was then made to "
             "write them again and print, at each position, its most likely ids with their logprobs (%d continuation positions after each prompt's first token). The "
             "reference is the first of the two starts of `%s`. An arm passes when its continuation mean and p95 are at most the gate's multiples of the floor's, its top-1 "
             "agreement is not below the floor's by more than the gate's points, and its confident flips are not higher beyond their interval (the numbers are `RULES.json`'s, "
             "`kl`). Every run was made in the reproducible mode of engines/README.md (`--prompt-cache 0`, `--adapt-swaps 0`, `--pcie-frac 0`, `STRATA_IQ_MT_MIN=1`, "
             "`STRATA_PREFILL_CPU_SHARE=0`) except where an arm sets the same word itself; `--expert-cache` is each arm's own." % (found["base_name"], len(doc["prompts"]),
                                                                                                                                   floor["n"], found["base_name"]), "",
             "## Floor", "",
             "`%s` again: the same arm started a second time and scored against its first start. It is what the engine does when nothing is changed, and a change is read "
             "against it." % found["base_name"], ""]
    lines += markdown_table(["run", "mean KL20", "p95", "top-1 %", "confident flips"],
                            [("`%s` again" % found["base_name"], fixed(floor["mean"], 5), fixed(floor["p95"], 5), fixed(floor["top1"], 2), floor["flips"])])
    if exact:
        lines += ["", "The base reproduced itself exactly (mean KL20 0, top-1 100 %%): there is no noise to measure a change against, and a ratio to 0 is undefined. The gate then "
                      "asks of an arm a mean KL20 of at most %g and a top-1 agreement of at least %g %% instead (`kl.zero_floor_kl_max` and `kl.zero_floor_top1_min_pct` of "
                      "`RULES.json`: the gate of the user's route-prior study of 2026-11-29, whose first-token KL is not measured here), and judges the confident flips as always. "
                      "An arm that is exact too has the ratio 1 and passes; the ratio of any other is `n/a`, shown for information, and its `floor` column says `within` inside "
                      "the limits and `degraded` outside them. Those limits were set for a change that alters the answers on purpose: a change of the arithmetic that is not "
                      "bitwise (another order of the sums) can measure above them on a model that is sensitive to any reordering, whatever the size of the change, so they are "
                      "for the user to set for a model, with the reason (below)." % (rules_kl["zero_floor_kl_max"], rules_kl["zero_floor_top1_min_pct"])]
    lines += ["", "## Arms", ""]
    lines += markdown_table(ARM_HEADER, _arm_rows(found))
    lines += ["", "The ratios are the arm's over the floor's; `n/a` is a floor that is exact (a ratio to 0 is undefined) and the arm is not: the limits above judge it. Steps and checks: overgear/docs/procedure/09-numerics.md.", "",
              "## Bitwise, and the expert cache", "",
              "`exact` is an arm whose every row is the base's (mean and maximum KL20 0, top-1 100 %%). The expert cache holds as many experts as the free VRAM allowed at the start of "
              "each run, so two runs can differ by one slot, and engines/README.md makes the same number a condition of a result claimed to be bitwise: an arm that ran with another "
              "number is `not comparable`, whatever its rows say. The base ran with %s experts, its second start with %s." % (_count(found["slots"]["base"]), _count(found["slots"]["floor"])), ""]
    lines += markdown_table(["arm", "bitwise", "experts in the cache"], [(name, gate["bitwise"], _count(gate["slots"]["arm"])) for name, gate in found["arms"].items()])
    lines += _limit_lines(found)
    lines += ["## Distributions", "", "The numbers the gate does not use, for the floor and each arm.", ""]
    lines += markdown_table(DISTRIBUTION_HEADER, [_distribution_row("`%s` again" % found["base_name"], floor)] +
                            [_distribution_row(name, gate["arm"]) for name, gate in found["arms"].items()])
    return "\n".join(lines + [""])


def _parts_lines(found: dict) -> list:
    """The section of NUMERICS.md that says what was scored: the template's words about thinking and, for a model that thinks whatever the request says, the thought and
    the answer as two groups for the base and each arm."""
    scored = found["thinking"]
    lines = ["", "## What was scored", "", scored["text"], "", "The chat template: %s." % scored["source"]]
    if scored["mode"] == thinking.FORCED:
        closed = closed_text(scored)
        lines += ["", "%d of the prompts start with `%s`; the positions scored are %d of thought and %d of answer (the first token of a prompt, `%s` for the prompts that think, is never judged)%s."
                  % (scored["thought_prompts"], scored["open"], scored["positions"].get("thought", 0), scored["positions"].get("answer", 0), scored["open"],
                     "; " + closed if closed else "")]
        if scored["unfinished"]:
            lines += ["", "**%d prompts never closed their thought, so their answer is not scored:** %s." % (len(scored["unfinished"]), ", ".join(scored["unfinished"]))]
        if scored["unanswered"]:
            lines += ["", "**%s.**" % thinking.unanswered_text(scored["unanswered"])]
        rows = []
        for label, found_run in [(found["base_name"], found["base"])] + list(found["arms"].items()):
            for part in ("thought", "answer"):
                if part in found_run["parts"]:
                    rows.append((label, part, found_run["parts"][part]["n"], fixed(found_run["parts"][part]["mean"], 5), fixed(found_run["parts"][part]["p95"], 5),
                                 fixed(found_run["parts"][part]["top1"], 2), found_run["parts"][part]["flips"]))
        lines += [""] + markdown_table(["run", "part", "positions", "mean KL20", "p95", "top-1 %", "confident flips"], rows)
        lines += ["", "The verdicts below judge all the positions together; the parts are what they are made of."]
    return lines


def _deep_lines(found: dict, doc: dict) -> list:
    """The section of NUMERICS.md about the deep texts, for a plan with an arm that runs a patch."""
    lines = []
    if "deep" in found:
        verdicts = [(name, path, verdict) for path in deep.PATHS for name, verdict in found["deep"][path].items()]
        lines += ["%s. Both measures are nats a token, the arm's minus the base's, position by position, with their 95 %% interval: above 0 the arm is worse. An arm passes when both of its paths are `%s`."
                  % (doc["deep"]["note"], deep.NO_LOSS), ""]
        lines += markdown_table(["arm", "path", "windows", "distance from the reference", "the text's own tokens", "outliers, arm only / base only", "identical", "verdict"],
                                [(name, path, each["windows"], deep.figures(each["distance"]), deep.figures(each["own"]), "%d / %d" % (each["outliers"]["arm"], each["outliers"]["base"]),
                                  "yes" if each["identical"] else "no", ": ".join(["**%s**" % each["says"], *(["; ".join(each["reasons"])] if each["reasons"] else [])])) for name, path, each in verdicts])
        lines += ["", *markdown_table(["arm", "path", "text", "distance", "its low end", "own tokens"],
                                      [(name, path, text, *("%+.4f" % one[key] for key in ("distance", "low", "own"))) for name, path, each in verdicts for text, one in each["texts"].items()])]
    lines += ["- `%s`: %s." % (name, why) for name, why in found.get("not_in_depth", {}).items()]
    return ["", "## The deep texts", "", *lines] if lines else []


def markdown(found: dict, doc: dict, rules_kl: dict | None = None) -> str:
    """NUMERICS.md: the report in words and tables. `doc` is `numerics/PLAN.json`; `rules_kl` the plan's `kl` rules, which the report of a strata-q4 plan (no `base` in
    `found`) quotes (the defaults when none is given)."""
    if "base" not in found:
        return strata_markdown(found, doc, rules_kl or rules.DEFAULTS["kl"])
    floor, base = found["floor"], found["base"]
    lines = ["# Numerics of %s on %s" % (os.path.basename(doc["model"]), doc["base"]["engine"]), "",
             "Teacher-forced KL20 against the file's own CPU reference: every run is given the reference's text (%d prompts, %d continuation positions) and "
             "prints the distribution it gives the next token at each position. The base is `%s`; an arm passes when its continuation mean and p95 are at "
             "most the gate's multiples of the base's, its top-1 agreement is not below the base's by more than the gate's points, and its confident flips "
             "are not higher beyond their interval (the numbers are `RULES.json`'s, `kl`)." % (len(doc["prompts"]) + ("long" in doc), base["n"], found["base_name"]), "",
             "The CPU steps ran %s (%s): MemAvailable was %.1f GiB and the model's files are %.1f GiB."
             % (found["cpu_steps"], "those that the files below left to make" if found["reference_from"] else "the ids, the reference's continuations and its distributions",
                found["mem_available_bytes"] / (1 << 30), found["model_bytes"] / (1 << 30)) if found["cpu_steps"] else "No CPU step ran here."]
    if found["reference_from"]:
        lines += [""] + ["- %s." % _taken_line(part, source) for part, source in found["reference_from"].items()]
    lines += _parts_lines(found)
    lines += ["", "## Floor", "",
              "The same file on the GPU against the reference: two correct engines. A change is read against it, never judged by it.", ""]
    lines += markdown_table(["run", "mean KL20", "p95", "top-1 %", "confident flips"],
                            [("batch", fixed(floor["batch"]["mean"], 5), fixed(floor["batch"]["p95"], 5), fixed(floor["batch"]["top1"], 2), floor["batch"]["flips"]),
                             ("token by token", fixed(floor["decode"]["mean"], 5), fixed(floor["decode"]["p95"], 5), fixed(floor["decode"]["top1"], 2),
                              floor["decode"]["flips"]),
                             ("**floor** (the two)", fixed(floor["mean"], 5), fixed(floor["p95"], 5), fixed(floor["top1"], 2), "")])
    lines += ["", "## Base", "",
              "`%s`: mean KL20 %s, p95 %s, top-1 %s %% over %d continuation positions, %d confident flips; against the floor it is **%s**."
              % (found["base_name"], fixed(base["mean"], 5), fixed(base["p95"], 5), fixed(base["top1"], 2), base["n"], base["flips"], base["floor"]),
              "", "## Arms", ""]
    lines += markdown_table(ARM_HEADER, _arm_rows(found))
    lines += ["", "The ratios are the arm's over the base's; `n/a` is a base that is exact there (a ratio of 0 is undefined) and the arm is not. Steps and checks: "
              "overgear/docs/procedure/09-numerics.md."]
    if "long" in found:
        long = found["long"]
        lines += ["", "## The long prompt", "", "%s. It is in the numbers above, and by itself here (%d positions): an arm that is `degraded` beside the base on it does not pass." % (doc["long"]["note"], long["positions"]), ""]
        lines += markdown_table(["arm", "mean KL20", "p95", "top-1 %", "beside the base"], [(label, fixed(each["mean"], 5), fixed(each["p95"], 5), fixed(each["top1"], 2), each.get("says", "-"))
                                                                                          for label, each in ((found["base_name"], long["base"]), *long["arms"].items())])
    lines += _deep_lines(found, doc)
    lines += _limit_lines(found)
    lines += ["## Distributions", "", "The numbers the gate does not use, against the file's own CPU reference: KL20 sees only the reference's top ids, so the change of the logprob "
              "of the reference's own next token and the mass that an engine gives to ids outside them are what it does not show.", ""]
    lines += markdown_table(DISTRIBUTION_HEADER, [_distribution_row("floor, batch", floor["batch"]), _distribution_row("floor, token by token", floor["decode"]),
                                                  _distribution_row(found["base_name"], base)] + [_distribution_row(name, gate["arm"]) for name, gate in found["arms"].items()])
    return "\n".join(lines + [""])


# ------------------------------------------------------------------ commands

def _cmd_numerics(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    result = plan(campaign, firemine_config.load(), args.base, args.arm, series.rule_overrides(args), root=args.root, name=args.name)
    print("planned numerics: base %s, arms %s" % (result["base"], " ".join(result["arms"])))
    print("file: %s" % os.path.join(numerics_dir(campaign, args.name), PLAN_FILE))
    for arm, why in result["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    if result["long"]:
        print("note: %s" % result["long"])
    if result["deep"]:
        print("note: %s" % result["deep"])
    jobs.announce(campaign, result["job"])
    return 0


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill stops the tool and the ids server like Ctrl-C
        found = run(campaign, firemine_config.load(), root=args.root, note=_say, name=args.name)
    json_path, markdown_path = report_files(campaign, args.name)
    with open(markdown_path, encoding="utf-8") as stream:
        print(stream.read())
    for path in (json_path, markdown_path):
        print("file: %s" % path)
    if args.name == NUMERICS_DIR:  # a plan of its own is not a phase: nothing of the campaign's procedure follows it
        print("next: %s" % Campaign.open(paths.campaign_root(), args.slug).next_step())
    return NOT_PASSED_CODE if any(not gate["pass"] for gate in found["arms"].values()) else 0


EXIT_CODES = ("exit code 0: finished and every arm passes. 5: finished, NUMERICS.md is written, and an arm does not pass (recorded `failed` as a job: "
              "read NUMERICS.md). 1: an error.")


def register(subparsers) -> None:
    numerics_ = cli.add_command(subparsers, "numerics", "phase 9: teacher-forced KL for each arm that changes the answers (llama.cpp: against the CPU reference; strata-q4: against the base), as a job",
                                cli.guarded(_cmd_numerics, ERRORS))
    numerics_.add_argument("slug")
    numerics_.add_argument("--base", required=True, metavar="arm.json",
                           help="the baseline arm (the answers every other arm is compared with), a JSON object with the fields of an ArmSpec")
    numerics_.add_argument("--arm", action="append", required=True, metavar="arm.json", help="an arm that changes the answers, in the same form; repeatable")
    series.add_rule_option(numerics_)
    numerics_.add_argument("--name", default=NUMERICS_DIR, metavar="numerics-WORD", help="plan a measurement of its own in the directory of this name, which is not "
                           "the campaign's phase 9 (default: %(default)s, phase 9); `numerics-run --name` reads it")
    numerics_.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    run_ = cli.add_command(subparsers, "numerics-run", "phase 9: the job of `numerics`: the reference, the floor and the arms, then the gate",
                           cli.guarded(_cmd_run, ERRORS))
    run_.epilog, run_.formatter_class = EXIT_CODES, argparse.RawDescriptionHelpFormatter
    run_.add_argument("slug")
    run_.add_argument("--name", default=NUMERICS_DIR, metavar="numerics-WORD", help="the plan of this name (default: %(default)s, phase 9)")
    run_.add_argument("--root", default="/", help=argparse.SUPPRESS)

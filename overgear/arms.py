"""One engine arm: start an engine the way the launcher would, run workloads against it, stop it, and record everything.

An arm is one start of one engine with one configuration (lab `bench_speed.py`). `run_arm` does, in this order:

 1. choose the engine row as `App.start_engine` does (`options` -> the matrix row for that context and drafter, from the
    launcher's configuration with the arm's `config_patch` laid over it) and read the `LaunchSpec` from the adapter's
    `build_launch`, then append `extra_argv` and merge `env` (a value None removes a variable, as in the launcher's `env_set`);
    what the arm adds is refused when it would break the contract (`check_additions`);
 2. refuse the arm when it would run another file, another quantization or another context, or a file that is not as
    the intake recorded it (`check_invariants`), before anything starts;
 3. wait for the card to be free (the engine of the last arm gives its VRAM back a moment after it exits), read the model's files through
    when the launch drops no page cache (llama.cpp: every arm of a series starts from the same cache state; `gate.warm_model_cache`), sample how
    quiet the machine is (the CPU, the disk and the card itself; the sample is repeated until the machine is quiet or `SETTLE_S` has passed, because the
    tail of a warm read is loud and the machine of a start with no warm read is as busy as the user leaves it: `_settled_quiet_sample`), and drop the
    page cache of the launch's `drop_cache` files. Then look at the card once more: when another program took it in those minutes, say so and do all of this again. A card that
    stays taken ends the arm here (`gate.GateError`), and what the plan of its launch wrote is taken away: the directory is then as it was found;
 4. start the engine in a process group of its own (`start_new_session`), its output in `engine.log`, and the memory guard
    on that group;
 5. wait until the adapter says it is ready, or for `rules["ready_timeout_s"]` seconds; then check that the model is on the campaign's
    card: its VRAM in use (`gate.card`, device 0x744c) must have risen by `MODEL_ON_CARD_MIN_BYTES` since before the start, or the arm
    fails with "the model did not load on the campaign's card (0x744c)" (no list of flags and variables can promise the device);
 6. send the requests (`workloads.plan_requests`) one at a time, reading the engine's own timing lines after each; the exactness
    probe (workload `x3`), when the arm has it, goes first: six greedy answers that are not streamed, with logprobs, saved in
    `probe.json` and in no other record, and not timed. The requests of the brain's workload (`cc`) are whole Claude Code requests,
    posted to the engine's `/v1/messages`; their decode speed is the engine's own figure for the request when its log gave one that is this request's (`_engine_decode`: the
    lines of exactly one request, which decoded the tokens the stream counted, with no line owed from before: `_lines_owed`) and none otherwise: the stream's is
    another measure, and a series that put it where the engine's is missing would compare two measures (the time to the first token is the stream's). A caller that asks the engine something else (the
    numerical check of a Strata engine: `overgear.numerics`) gives `session` instead, which sends its own requests through `ask` and
    replaces the workloads; one that can know before the last request that the rest would change nothing (`overgear.explore`, never a series) gives `stop`, which ends them.
    An arm that was asked everything and whose answers turn in a circle has failed all the same (`answers.endless`): the engine is fast at writing nothing;
 7. stop the group: SIGTERM, SIGKILL after `KILL_GRACE_S`; from the engine's ready to here the card's clocks, temperature and power are the guard's
    samples and the GPU time of the other clients of the card (the engine's group left out) is what they ran meanwhile (`gpu`).

Whatever happens in 4 to 7 ends in `arm.json` with `failed` set to the reason and the engine log's tail; a broken engine
is a failed arm, not an exception. What cannot be set up (an unknown model, an engine that cannot run it, a bad option, an
invariant) raises before anything starts and writes no result, and so does a card that does not become free or cannot be read (`gate.GateError`): that is the
machine's state and no finding about the arm, and an arm that has a result is never run again. So is an engine that lost a part to an update of the
system (`EngineBroken`), whether it is seen before the start or after one that never became ready. The caller holds the GPU lock and the reservation; this
module never touches the launcher.

Everything an arm writes is under `<out_dir>/<name>/`: `arm.json`, `probe.json` (only an arm with `x3`, once its six answers are in),
`engine.log` (the engine's output) and `state/` (the run files and logs the adapters keep in the launcher's state directory, moved
here so that the launcher's own files are never overwritten; Strata's server writes the engine's log to `state/logs/`, the file
`engine.log` then holds the server's output and the timing is read from both).
"""

from __future__ import annotations

import collections
import hashlib
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from firemine import bench, cardroom, cli as firemine_cli, config as firemine_config, dflash2, gguf, hardware, matrix, proxy
from firemine.engines import llama as llama_engine, strata_nemochonk
from firemine.engines.base import LOOPBACK
from firemine.system import Health, sentence
from firemine.supervisor import CARD_STUCK, foreign_listener, free_port
from overgear import answers, conditions, confine, enginetable, fsio, gate, logs, quantword, stats, thinking, trees, variants, workloads

# How long after SIGTERM a process group may take before it gets SIGKILL (the launcher's own stop grace).
KILL_GRACE_S = 15.0
# Between two readiness checks.
READY_POLL_S = 0.5
# A request that is not streamed (the probe's, a session's): the one wait for its whole answer, which is silent until it is whole.
REQUEST_TIMEOUT_S = 3600.0
# After a request, wait until the engine's log has not grown for LOG_SETTLE_S (at most LOG_SETTLE_MAX_S): llama-server
# and Strata print their timing lines after the last token has been sent.
LOG_SETTLE_S = 0.25
LOG_SETTLE_MAX_S = 2.0
# How long a card that is not free (another engine, a driver that has not let go yet) is waited for, as long as a series waits for it (`series.CARD_WAIT_S`), and how often it is looked at.
CARD_FREE_WAIT_S = 300.0
CARD_FREE_POLL_S = 1.0
# The sample of `gate.quiet` that goes into the record.
QUIET_SECONDS = 2.0
# Before the start of an arm the machine is sampled again, one sample after the other, until a sample is quiet or this many seconds have passed since the
# first: the last reads of a 217 GiB model are still on the disk, with the file system's kernel workers behind them, when the warm read of a llama.cpp arm
# returns, and that tail made two arms of a DeepSeek series DISTURBED with nothing else running; and an arm of a Strata engine, which is not warmed, met a
# browser's disk traffic in its one sample 2 s before a start of 150 s and was labelled DISTURBED beside arms that had waited. Every arm waits the same way.
# The clock is a name of its own so that the tests move it.
SETTLE_S = 60.0
_clock = time.monotonic
# How often the memory guard samples the machine (and so the card's clocks and temperature) while the engine runs.
GUARD_PERIOD_S = 5.0
# How often `stop_group` looks whether the group has ended.
STOP_POLL_S = 0.05
# How long to wait for the exit status of an engine whose request broke, to tell a crash from a refusal.
EXIT_WAIT_S = 2.0
# Lines of the engine's log kept in the record.
LOG_TAIL_LINES = 40

DRAFTERS = ("mtp", "dflash2")
# The routes a request is posted to: the OpenAI one of every workload but the brain's, and the Anthropic one of that (`workloads.MESSAGES`), whose clients send
# the version of the API they speak (the engines do not read it).
CHAT_ROUTE = "/v1/chat/completions"
MESSAGES_ROUTE = "/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
# A request counts as a read of its prompt (`read_of`, and the cells of `series`) only when the server read at least this many tokens of it. A shorter read is a hit of the engine's prompt cache (a prompt
# sent before reads 1 token: the rest is reused, and its "speed" says nothing) or is too short to time (the tens of tokens of u2 and u5).
COLD_READ_TOKENS = 1024
READ_SOURCE = "client"  # the `source` of a request's `read`: the client's clock (`read_of`)
# After the engine is ready, the VRAM of the campaign's card (`gate.CARD_DEVICE`) must have risen by this much since before the start: a model
# that is on another device (an iGPU, a CPU-only run) leaves it where it was, and no list of spellings can promise that it is not.
MODEL_ON_CARD_MIN_BYTES = 1 << 30
# An arm that names no variant runs the launcher's own build, and nothing but the stamp that its build script wrote beside it says what that build was made from: the arm is
# refused (`ArmError`, with the script to run) when the stamp is missing, older than the files of the build, or not the repository's pin and patches (`variants.pinned_stamp`).
# A fake engine of a test has no build script: `tests/overgear/fast.py` turns this off.
REQUIRE_BUILD_STAMP = True
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ArmError(RuntimeError):
    """The arm cannot be set up as asked; nothing was started."""


class InvariantError(ArmError):
    """The arm would run another model file, another quantization or another context than the campaign's."""


class EngineBroken(gate.GateError):
    """The engine of the arm is there and cannot start: an update of the system took a part from under it (`App.engine_problems`, whose Italian sentence this is). It is the state of the
    machine, as a card that is not free, and no ArmError: whoever reads a refusal as the fault of an arm, of a cure or of a variant writes it down for good, and this engine works again once
    it is mended."""


@dataclass
class ArmSpec:
    """What one arm is. `options` are the launcher's start options (`max_context`, `drafter`, `spec`, ...; checked by the
    adapter); `extra_argv` goes last on the command line of the process that is started (llama-server; for Strata that is the
    server, not the engine, and `check_additions` refuses it: engine flags of Strata go in `config_patch`) and `env` on top of its
    environment (None removes a variable); `workloads` are names of `workloads.WORKLOADS`; `sampled` sends no temperature (the
    model card's own settings, as for Claude Code's requests, which name none) instead of 0, and a seed that is a function
    of the prompt (`workloads.sampling_seed`: the same for every arm), so that a drafter is judged on the sampling the user's requests meet and
    not only on a greedy run, in which it accepts 6 % more drafts; `draft_route` maps a workload to the drafter its
    requests name (`strata_tune.draft`, for an engine run with `--draft auto`); `config_patch` is laid over the launcher's
    configuration for this arm only (`patch_config`), so that the adapter and the matrix both see it: a K/V type
    (`{"llama": {"llama-vulkan": {"kv_type": "q8_0"}}}`, `{"strata_q4": {"kv_type": "fp16"}}`: the option `kv` of a Strata engine is refused, see
    `check_spec`), the engine's `extra_args` and `env` (`{"strata_q4": {"extra_args": [...]}}`); `variant` is the id of an engine built
    from a tree (`overgear.variants`) that the arm runs in place of the pinned one, None for the pinned one (`arm_app` applies it)."""
    name: str
    model_id: str
    engine: str
    options: dict
    extra_argv: list[str]
    env: dict
    workloads: list[str]
    sampled: bool = False
    draft_route: dict | None = None
    config_patch: dict | None = None
    variant: str | None = None


# ------------------------------------------------------------------ what an arm adds to the launch

def patch_config(config: dict, patch: dict) -> dict:
    """`config` with `patch` laid over it, by the rules of the launcher (`firemine.config.patch_config`: a dict goes into a dict, a list extends the configured one, None removes the key, any other value
    replaces), which lays the patch of an adopted start in the same way. ArmError when the patch gives a dict or a list where the configuration holds a value of another kind."""
    try:
        return firemine_config.patch_config(config, patch)
    except firemine_config.ConfigError as error:
        raise ArmError(str(error)) from None


# The launcher's own again: the leaves of a `config_patch`, those that the configuration does not hold, and the patch of those alone. A patch that the configuration holds changes nothing, so
# whoever plans an arm as the launcher starts it (`adopt`, `ncnumerics`) leaves it off.
patch_leaves, unheld_leaves, unheld_patch = firemine_config.patch_leaves, firemine_config.unheld_leaves, firemine_config.unheld_patch


def arm_app(config: dict, spec: ArmSpec, state_dir: str | None = None):
    """The launcher's own `httpd.App` for the arm `spec`: `config` with the arm's `config_patch` laid over it and, given,
    `state_dir` as the directory of the adapters' run files and logs, and the arm's variant, if it has one, in place of the pinned
    engine (`_apply_variant`). The adapters and the matrix are made from that one configuration. What an engine lost is judged by the launcher's
    own record of its last good start, whatever `state_dir` is. ArmError when the patch is not one
    an arm may make (`_engine_patch`), the variant is not one this arm may run, or the adapters cannot be made from it."""
    _engine_patch(spec)
    patched = patch_config(config, spec.config_patch or {})
    if spec.variant is not None:
        patched = _apply_variant(patched, spec)
    if state_dir is not None:
        patched["state_dir"] = state_dir
    try:
        app = firemine_cli.local_app(patched)
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        if not spec.config_patch:
            raise
        raise ArmError("config_patch: %s" % error) from None
    app.health = Health(config["state_dir"], app.adapters, app.root, config["rocm_path"])
    return app


def _apply_variant(config: dict, spec: ArmSpec) -> dict:
    """`config` with the engine of the arm's variant in place of the pinned one: `server_bin` of `llama.<engine>` for llama.cpp; `exe`
    and `root` (the variant's tree, where the Python server and the tokenizer tools are) of the engine's section for Strata, the
    engine `strata-inkling` taking the `inkling_exe` of a `strata` variant. `variants.load` checks that the binaries are the ones that were built,
    so that a variant that changed since is refused here, before anything starts. ArmError for a variant that is unknown or changed, for one of another
    family or, for llama.cpp, another flavour than the engine's, and for the variant of a code job (`c<N>`) that has not `passed`: the build of an attempt
    stays when its checks fail, and a change that failed its checks is not measured."""
    try:
        variant = variants.load(spec.variant)
    except variants.VariantError as error:
        raise ArmError("arm %r: %s" % (spec.name, error)) from None
    from overgear import code  # here, not at the top: `code` imports this module
    try:
        job = code.job_of_variant(spec.variant)
    except code.CodeError:
        raise ArmError("arm %r: variant %s is named like the build of a code job, and there is no such job" % (spec.name, spec.variant)) from None
    if job is not None and job["state"] != "passed":  # an attempt that built leaves its variant whatever its checks say
        raise ArmError("arm %r: variant %s is the build of code job %s, which is %s, not passed: only the variant of a job that passed is measured"
                       % (spec.name, spec.variant, job["id"], job["state"]))
    family, flavour = variant["family"], variant.get("flavour")
    engine = enginetable.ENGINES.get(spec.engine)
    if engine is None or (family, flavour) != (engine.family, engine.backend):
        raise ArmError("arm %r: variant %s is a %s build, not one for %s"
                       % (spec.name, spec.variant, "/".join(filter(None, (family, flavour))), spec.engine))
    binaries = variant["binaries"]
    if trees.is_llama(family):
        return patch_config(config, {"llama": {spec.engine: {"server_bin": binaries["server_bin"]}}})
    exe = binaries.get(engine.record_key)
    if not exe:
        raise ArmError("arm %r: variant %s has no %s binary" % (spec.name, spec.variant, spec.engine))
    tree = variant.get("tree")
    if not isinstance(tree, dict) or not isinstance(tree.get("dest"), str):
        raise ArmError("arm %r: variant %s does not say where its tree is" % (spec.name, spec.variant))
    return patch_config(config, {config_path(spec.engine)[0]: {"exe": exe, "root": tree["dest"]}})


def _group(flags: tuple, why: str) -> dict:
    return {flag: why for flag in flags}


# The flags of llama-server that a start option of the adapter sets (`firemine/engines/llama.py`, `build_launch`), by llama.cpp's spelling, and the option. The adapter writes the
# option's flag itself from the matrix's plan, an arm's `extra_argv` and `extra_args` come after it and llama.cpp keeps the last of a repeated flag, so the flag would replace what the
# matrix planned and skip what the adapter refuses (`moe_cache_mib` on a build that has no expert cache): an arm says it in `options`. The batch threads (`-tb`) follow `-t` unless
# given: an arm that gives them is a thread count of its own that no option has. `REFUSED_LLAMA_FLAGS` refuses them in an arm, and `overgear.knobs.OPTION_FLAGS` is this table,
# which the catalog's own check reads (`knobs` imports `arms`, not the other way round).
OPTION_FLAGS = {"-c": "max_context", "--ctx-size": "max_context", "-ub": "ubatch", "--ubatch-size": "ubatch", "-ngl": "gpu_layers", "--n-gpu-layers": "gpu_layers",
                "--gpu-layers": "gpu_layers", "--n-cpu-moe": "cpu_moe_layers", "-ncmoe": "cpu_moe_layers", "-nr": "no_repack", "--no-repack": "no_repack",
                "--spec-type": "spec", "--spec-draft-n-max": "spec", "-md": "drafter", "--model-draft": "drafter", "--moe-cache-mib": "moe_cache_mib",
                "--moe-cache-cpu-share": "moe_cache_cpu_share", "-lm": "load_mode", "--load-mode": "load_mode", "-t": "threads", "--threads": "threads",
                "-tb": "threads", "--threads-batch": "threads", "--spec-draft-n-ubatch": "draft_ubatch",
                **dict.fromkeys(("-cmoed", "--cpu-moe-draft", "--spec-draft-cpu-moe", "-ncmoed", "--n-cpu-moe-draft", "--spec-draft-ncmoe", "--spec-draft-n-cpu-moe"), "draft_cpu_moe")}

# What an arm may not add to llama-server's command line, by spelling (an entry that ends in `*` is a prefix), and why: the flag
# would break the campaign's model, quantization, context or device, or a contract of the launcher's /v1 API. The entries are the
# spellings of both pinned releases of llama.cpp (`common/arg.cpp`: commit 1579b025 of `llama-vulkan` and `llama-hip`, and 3ea58b123c87 of `llama-next-vulkan`,
# `llama-next-hip`, `llama-fm-vulkan` and `llama-fm-hip`, which adds the last four groups), aliases and negations included; a `--` word is matched after llama.cpp's own spelling rule
# (`_spelling`). A spelling that only one of them has is harmless for the other, which would refuse it as an unknown option.
REFUSED_LLAMA_FLAGS = {
    # first, so that the entries below that name a flag of this table with a reason of its own (the context, the drafter) keep their reason
    **{flag: "it is the start option %s: the adapter writes the flag itself from the matrix's plan, and llama.cpp keeps the last of a repeated flag, so this one would replace "
             "the plan and skip what the adapter refuses; put %s in `options`" % (option, option) for flag, option in OPTION_FLAGS.items()},
    **_group(("-np", "--parallel", "--kv-unified-per-slot", "-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified"),
             "the slot's context is the smaller of the context, the per-slot size and the model's training context: the server could "
             "serve less than the campaign's context while -c still equals it"),
    **_group(("--context-shift",), "it discards the tokens of a long prompt: the context stops being the campaign's"),
    **_group(("--rope-scaling", "--rope-scale", "--rope-freq-base", "--rope-freq-scale", "--yarn-*"),
             "it changes the positional encoding: another model behaviour and another effective context"),
    **_group(("--override-kv", "--lora*", "--control-vector*", "-mm", "--mmproj*", "-mmu", "--no-mmproj*", "--chat-template*",
              "--reasoning*", "-rea", "--no-jinja"),
             "it changes the model or its prompt"),
    **_group(("-hf", "-hfr", "-hff", "-hft", "--hf-*", "-hfd", "-hfrd", "--spec-draft-hf", "-mu", "--model-url", "-md", "--model-draft",
              "--spec-draft-model"),
             "it names another model file or drafter: the model is the campaign's and the drafter is the `drafter` option's"),
    **_group(("--device", "-dev", "-sm", "--split-mode", "-ts", "--tensor-split", "-mg", "--main-gpu", "-devd", "--device-draft",
              "--spec-draft-device"),
             "it could put the arm on another GPU (the integrated GPU read prompts at 29 tok/s): the launcher pins the device"),
    **_group(("-bs", "--backend-sampling", "--samplers", "--sampler-seq", "--sampling-seq"),
             "it restricts the sampler chain of every /v1 client"),
    **_group(("--cache-reuse",), "it shifts cached state, which is unsafe on a model with a recurrent state"),
    **_group(("-nkvo", "--no-kv-offload"), "it moves the K/V cache to the host: decoding collapses"),
    # a decoded token (batch 1) is never offloaded: the flag keeps on the CPU only the products of a prompt whose weights are in host
    # memory, which llama.cpp otherwise copies to the card (the used experts of each ubatch of 32 tokens or more)
    **_group(("--no-op-offload",), "it keeps a prompt's products of the weights in host memory on the CPU: prompt reading collapses"),
    **_group(("-c", "--ctx-size"), "the context is options max_context, which must be the campaign's"),
    **_group(("-m", "--model"), "the model is the arm's model_id, which must be the campaign's file"),
    **_group(("-ctk", "-ctv", "--cache-type-k", "--cache-type-v"),
             "the target's K/V type is config_patch llama.<engine>.kv_type, which the matrix sizes: the flag would change what the card holds "
             "without a plan for it"),
    **_group(("-ot", "--override-tensor", "-otd", "--override-tensor-draft", "--spec-draft-override-tensor"),
             "it places tensors on another device or buffer type than the launcher's plan: the experts' place is the option `cpu_moe_layers`"),
    **_group(("--moe-cache-fit",),
             "it picks the experts kept on the CPU, --moe-cache-mib, --load-mode, the threads and the batch sizes from the free memory at the start: what runs is "
             "no longer the matrix's plan or the arm's options"),
    **_group(("-cdisk", "--cache-disk*"),
             "it keeps a prompt cache on the disk that outlives the server: an arm would no longer start from the cache state of the others (as --cache-reuse)"),
    **_group(("--chat-input-special", "--no-chat-input-special"),
             "it changes the tokens of the prompt (special tokens of the user's messages are parsed or not): it changes the model's prompt, as --chat-template does"),
    **_group(("--service-sock",), "it opens the server to a router's service socket: the launcher is the only client of its engine"),
}
# The draft K/V flags of llama-server (`--spec-draft-type-k` is the pin's own name of `-ctkd`): an arm may add them only when its target's
# K/V type is f16, `check_additions`. The launcher puts `-ctkd T -ctvd T` on the command line itself when `kv_type` T is not f16 and the matrix
# counts the MTP head's K/V in the target's type (`firemine/engines/llama.py`), so a draft type that differs from the target's is only safely
# smaller than the plan when the target is f16 (the adapter then emits no draft K/V flag and the draft's default is f16).
DRAFT_KV_FLAGS = _group(("-ctkd", "-ctvd", "--cache-type-k-draft", "--cache-type-v-draft", "--spec-draft-type-k", "--spec-draft-type-v"),
                        "the matrix counts the MTP head's K/V in the target's type (firemine/engines/llama.py), so a draft type that differs from "
                        "the target's is only safely smaller when the target is f16")
# The K/V types of llama.cpp (`common_parse_kv_cache_type`) that are not packed in blocks: every model can have them.
FLOAT_KV_TYPES = ("f32", "f16", "bf16", "f8_e4m3")
# The request slots from which strata-inkling chooses its K/V type itself (`--kv-dtype auto` becomes FP8: engine/src/inkling2/ink_main.cpp of the pinned checkout).
INKLING_FP8_SLOTS = 16
# What an arm may not add to the engine's own arguments of a Strata engine (the `extra_args` of the engine's section of `config_patch`),
# by exact spelling (the engines compare each word with `==`: `engine/src/program/generate.cpp`, `q4lite/q4_main.cpp`,
# `inkling2/ink_main.cpp` of the pinned checkouts; they do not change `_` into `-`; an entry that ends in `*` is a prefix): the
# adapters put the model, the pack, the context and the device there, and the engine takes the last of a repeated flag.
REFUSED_STRATA_FLAGS = {
    **_group(("--max-context", "--max-ctx", "--ctx"), "the context is options max_context, which must be the campaign's"),
    **_group(("--model", "--native*", "--pack*", "--ple-gguf", "--embd-gguf", "--no-ple"),
             "it names another model file, pack or table, or leaves a part of the model out: the model is the campaign's"),
    **_group(("--rope-*", "--yarn-*"), "it changes the positional encoding: another model behaviour and another effective context"),
    **_group(("--control-vector*", "--loop*"), "it changes the model's computation"),
    **_group(("--draft-model", "--mtp"), "it names another drafter file: the drafter is the `drafter` option's"),
    **_group(("--gpu", "--gpus", "--device", "--devices", "--peer-device", "--split-device"),
             "it could put the arm on another GPU: the launcher pins the device"),
    **_group(("--kv", "--kv-dtype"),
             "the K/V type is config_patch <section>.kv_type, which the matrix sizes: the flag would change what the cache holds without a plan for it (fp16 is 2048 bytes "
             "a cell against 576 for q4_0, which at 1,048,576 tokens is 20 GiB against 5.6 GiB, mostly in pinned host RAM), and the engines take the last of a repeated flag"),
    **_group(("--parallel", "--batch", "--slots"),
             "the request slots are the adapter's (`--parallel 1`, and Inkling's option `parallel`): Inkling takes FP8 K/V by itself from 16 slots (ink_main.cpp), "
             "so the K/V type would no longer be the configured one"),
}
# Environment variables an arm may not set, on any engine (an entry that ends in `*` is a prefix). `MESA_VK_DEVICE_SELECT` is read by
# Mesa's device-select layer of this machine (`libVkLayer_MESA_device_select.so` holds the names `MESA_VK_DEVICE_SELECT`,
# `MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE` and `DRI_PRIME`) and `GPU_DEVICE_ORDINAL` by the HIP runtime (`libamdhip64.so` holds it
# beside `HIP_VISIBLE_DEVICES`); no arm was run with either. `NODEVICE_SELECT` is the `disable_environment` of that layer
# (`/usr/share/vulkan/implicit_layer.d/VkLayer_MESA_device_select.json`): with the layer off, the launcher's `DRI_PRIME` pin does nothing.
# The `VK_*` names are those that the Vulkan loader of this machine reads (`strings /usr/lib/libvulkan.so.1`) to choose, filter or add
# devices and drivers, or to switch a layer off; the loader's other variables (`VK_LOADER_DEBUG`, ...) choose nothing and are free.
REFUSED_ENV = {
    **_group(("DRI_PRIME", "MESA_VK_DEVICE_SELECT*", "GGML_VK_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES",
              "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "NODEVICE_SELECT", "VK_LOADER_DEVICE_SELECT", "VK_LOADER_DEVICE_ID_FILTER",
              "VK_LOADER_VENDOR_ID_FILTER", "VK_LOADER_DRIVER_ID_FILTER", "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE",
              "VK_LOADER_LAYERS_DISABLE", "VK_LOADER_DISABLE_SELECT", "VK_ICD_FILENAMES", "VK_DRIVER_FILES", "VK_ADD_DRIVER_FILES"),
             "it could put the arm on another GPU: the launcher pins the device"),
    **_group(("LLAMA_ARG_*",), "it sets a flag the launcher's command line sets too: the command line wins, and the arm is unreadable"),
    **_group(("XDG_CONFIG_HOME", "HOME", "APPDATA", "PROGRAMDATA"),
             "llama.cpp applies the config.ini files of the directories these name before its command line (`common_params_apply_system_config`, common/arg.cpp): "
             "any key the launcher's command line does not set would apply to the arm, and no table of refused flags sees it"),
}

# The config files llama.cpp applies before its command line, a later one over an earlier one (`common_params_apply_system_config` of both pinned checkouts, common/arg.cpp): the
# system-wide one and the user's, `${XDG_CONFIG_HOME:-~/.config}/llama.cpp/config.ini` (`fs_get_config_directory`, common/common.cpp). Neither exists on this machine.
LLAMA_SYSTEM_CONFIG = "/etc/llama.cpp/config.ini"


def llama_config_files(env: dict) -> list:
    """The config.ini files that exist for a llama.cpp process whose environment is `env`: the system-wide one, then the user's. Their keys (rope, override-kv, lora, chat-template,
    samplers, cache-reuse, context-shift, ...) apply to every arm and to the launcher's own engine, whatever the tables of refused flags say; the engine's log says `using config file:`."""
    user = env.get("XDG_CONFIG_HOME") or os.path.join(env.get("HOME") or os.path.expanduser("~"), ".config")
    return [path for path in (LLAMA_SYSTEM_CONFIG, os.path.join(user, "llama.cpp", "config.ini")) if os.path.exists(path)]


def _spelling(word: str) -> str:
    """`word` as llama.cpp looks it up (`common_params_parse_ex` in `common/arg.cpp`): in an argument that starts with `--` every
    `_` is a `-`, so `--ctx_size` is `--ctx-size`."""
    return word.replace("_", "-") if word.startswith("--") else word


def _refusal(word: str, table: dict, llama_spelling: bool = False) -> str | None:
    """Why `word` (a flag, `--flag=value`, or a variable name) is in `table`, None when it is not. `llama_spelling`: the word is
    one of llama-server, whose parser reads `_` as `-`; the engines of Strata and the variables are matched as they are written."""
    name = _spelling(word) if llama_spelling else word
    if name.startswith("--"):
        name = name.split("=", 1)[0]
    for entry, why in table.items():
        if (name.startswith(entry[:-1]) if entry.endswith("*") else name == entry):
            return why
    return None


def refused_strata_flag(engine: str, word: str) -> str | None:
    """Why a flag of a Strata engine is refused in an arm: by the table of all of them, or by the one of the engine's own adapter."""
    return _refusal(word, REFUSED_STRATA_FLAGS) or (strata_nemochonk.refused_flag(word) if engine == strata_nemochonk.StrataNemochonkAdapter.name else None)


config_path = firemine_config.section_of  # where the launcher's configuration keeps the section of an engine: `("llama", <engine>)`, `("strata_q4",)`


def patched_kv_type(engine: str, config_patch: dict | None) -> str | None:
    """The K/V type the `config_patch` of an arm sets in its engine's section (`llama.<engine>.kv_type`, `strata_q4.kv_type`, `strata.kv_type`), None
    when it sets none. It is the one route to the K/V type of a target: the adapter and the matrix both read the configured `kv_type`."""
    node = config_patch
    for key in config_path(engine):
        node = node.get(key) if isinstance(node, dict) else None
    return node.get("kv_type") if isinstance(node, dict) else None


def kv_type_of(adapter, descriptor: dict) -> str | None:
    """The K/V type that the engine of `adapter` gives the model of `descriptor`. A llama.cpp adapter answers for the model (`LlamaAdapter.kv_type_for`: the configured type, or f16 for a model whose
    heads no quantized type can pack); a Strata adapter has one configured type for every model, None when it has no such setting. The `config_patch` of an arm is in the answer when the adapter was made with it
    (`arm_app`)."""
    answer = getattr(adapter, "kv_type_for", None)
    return answer(descriptor) if answer else getattr(adapter, "kv_type", None)


def _engine_patch(spec: ArmSpec) -> dict:
    """The part of the arm's `config_patch` that is for its engine's section, checked as the launcher checks the patch of an adopted start (`firemine.config.engine_patch`: nothing but that section, and in
    it only the keys of `PATCHABLE`), {} when there is none. ArmError for any other patch."""
    try:
        return firemine_config.engine_patch(spec.engine, spec.config_patch)
    except firemine_config.ConfigError as error:
        raise ArmError("arm %r: %s" % (spec.name, error)) from None


def check_additions(spec: ArmSpec, launch_env_set: dict, kv_type: str | None = None) -> None:
    """Raise ArmError for what the arm itself adds to the launch that would break the contract or that the engine would ignore:
    its `extra_argv`, its `env` and the `extra_args` and `env` its `config_patch` gives the engine's section (and the shape of the
    patch, `_engine_patch`). The adapter's own command line is never looked at: it legitimately holds `-np 1`, `--device Vulkan0`
    and `-md`.

    - every engine: an env key of REFUSED_ENV;
    - llama.cpp: a word of `extra_argv` or of the patch's `extra_args` that is in REFUSED_LLAMA_FLAGS, as llama.cpp reads it; and a draft
      K/V flag (DRAFT_KV_FLAGS) when the arm's target K/V type is not f16: the patch's `kv_type` if it has one, else `kv_type`, the
      one that the engine gives the arm's model (`kv_type_of`: `_plan_launch` passes it; `check_spec` has neither the configuration nor the
      model, so it checks a patch's `kv_type` only). A type that the model cannot have is `_check_kv_packs`'s to refuse;
    - Strata: `extra_argv` goes to upstream's Python server, not to the engine, so it is refused whole (that covers the server's own
      `--config`, `--engine`, `--gpu` and the abbreviations its parser takes); a word of the patch's `extra_args` that is in
      REFUSED_STRATA_FLAGS; and the server applies the run config's `env` after the process environment, so an `env` key the adapter
      sets (`launch_env_set`: its `env_set` and the keys of the run config's `env`) is ignored. What the arm may add goes in
      `config_patch`, which the adapter applies last. `check_invariants` reads the context from the run config's `args` in any case;
    - strata-nemochonk: besides, an env key of the adapter's own table (`strata_nemochonk.refused_env`: `STRATA_NC_PIN_COLD`, `STRATA_NC_COLD_STAGE_MIB`, and `STRATA_PCIE_COLD_PREFILL`
      unless it is `"0"`), the conditions of the review of the fork's newer head (README, conditions 8 and 9)."""
    where = "arm %r" % spec.name
    section = _engine_patch(spec)
    for key in list(spec.env) + list(section.get("env", {})):
        why = _refusal(key, REFUSED_ENV)
        if why:
            raise ArmError("%s: %s is refused: %s" % (where, key, why))
    if logs.family(spec.engine) == "llama":
        target = section.get("kv_type", kv_type)  # None: not known here, the arm is checked again when its launch is planned
        for word in list(spec.extra_argv) + list(section.get("extra_args", [])):
            why = _refusal(word, REFUSED_LLAMA_FLAGS, llama_spelling=True)
            if why:
                raise ArmError("%s: %s is refused: %s" % (where, word, why))
            why = _refusal(word, DRAFT_KV_FLAGS, llama_spelling=True)
            if why and target not in (None, "f16"):
                raise ArmError("%s: %s is refused: %s; the K/V type of this arm is %s" % (where, word, why, target))
        return
    name = config_path(spec.engine)[0]  # the Strata section of the configuration: strata, strata_q4, strata_inkling
    slots = section.get("parallel")
    if spec.engine == "strata-inkling" and isinstance(slots, int) and not isinstance(slots, bool) and slots >= INKLING_FP8_SLOTS:
        raise ArmError("%s: config_patch strata_inkling.parallel %d is refused: from %d slots the engine takes FP8 K/V by itself (ink_main.cpp), so the K/V type would no longer "
                       "be the configured one" % (where, slots, INKLING_FP8_SLOTS))
    if spec.extra_argv:
        raise ArmError("%s: extra_argv reaches the Strata server, not the engine: put engine flags in config_patch "
                       '{"%s": {"extra_args": [...]}}' % (where, name))
    for word in section.get("extra_args", []):
        why = refused_strata_flag(spec.engine, word)
        if why:
            raise ArmError("%s: %s is refused: %s" % (where, word, why))
    if spec.engine == strata_nemochonk.StrataNemochonkAdapter.name:  # this engine's own table, the adapter's: the variables that the review of the fork's newer head forbids
        for key, value in [*spec.env.items(), *section.get("env", {}).items()]:
            why = strata_nemochonk.refused_env(key, value)
            if why:
                raise ArmError("%s: %s is refused: %s" % (where, key, why))
    for key in spec.env:
        if key in launch_env_set:
            raise ArmError("%s: %s is set by the %s adapter, which applies it after the arm's env: put it in config_patch "
                           '{"%s": {"env": {...}}}' % (where, key, spec.engine, name))


def run_configs(files: dict) -> list:
    """The run configs among the files a launch writes (JSON objects; both Strata adapters write one)."""
    found = []
    for text in files.values():
        try:
            config = json.loads(text)
        except ValueError:
            continue
        if isinstance(config, dict):
            found.append(config)
    return found


def _run_config_env(files: dict) -> dict:
    """The `env` of the run configs: what upstream's server applies to the engine after the process environment."""
    found = {}
    for config in run_configs(files):
        if isinstance(config.get("env"), dict):
            found.update(config["env"])
    return found


def _run_config_args(files: dict) -> list:
    """The `args` of the run configs: the engine's own arguments, the adapter's and the arm's `extra_args` after them."""
    return [word for config in run_configs(files) if isinstance(config.get("args"), list) for word in config["args"]]


# ------------------------------------------------------------------ the invariants

# llama.h LLAMA_FTYPE_MOSTLY_*: the number `general.file_type` holds -> the name of the quantization
_FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M",
               13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS",
               21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S",
               29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16", 36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE"}
_CONTEXT_FLAGS = ("-c", "--ctx-size", "--max-context")
_MODEL_FLAGS = ("-m", "--model")
# the context flags of Strata's engines (`--max-context` and `--max-ctx` of the q4_lite engine, `--ctx` of strata-inkling), which the
# adapters put in the run config's `args`, and which the engine reads by exact spelling
_ENGINE_CONTEXT_FLAGS = ("--max-context", "--max-ctx", "--ctx")


def file_type_name(value) -> str | None:
    """The quantization a `general.file_type` number names ("Q8_0"), "file type N" for one not in the table, None for no number."""
    if value is None:
        return None
    return _FILE_TYPES.get(value, "file type %s" % value)


def _flag_values(argv: list, flags: tuple) -> list:
    """(flag, value) of every use of `flags` in `argv`: `--flag value`, and `--flag=value` for the long flags; a long flag is
    found by llama.cpp's spelling rule (`_spelling`)."""
    found = []
    for index, word in enumerate(argv):
        name = _spelling(word)
        for flag in flags:
            if name == flag and index + 1 < len(argv):
                found.append((flag, argv[index + 1]))
            elif flag.startswith("--") and name.startswith(flag + "="):
                found.append((flag, word[len(flag) + 1:]))
    return found


def _same_file(first: str, second: str) -> bool:
    return os.path.realpath(first) == os.path.realpath(second)


def normal_quant(name: str) -> str:
    """A quantization name as it is compared: without case, spaces and a `MOSTLY_` prefix ("mostly_q8_0" is "Q8_0")."""
    name = name.strip().upper()
    return name[len("MOSTLY_"):] if name.startswith("MOSTLY_") else name


def quant_matches(wanted: str, file_type: str | None, word: str | None) -> bool:
    """Whether the campaign's quantization `wanted` is a reading of the model file: the name of the header's `general.file_type` (`file_type`, `file_type_name`) or
    the quantization word of the file's name (`word`, `quantword.quant_of`). Unsloth's dynamic files say another quantization in the header than in the name:
    `DeepSeek-V4.1-Flash-1214-UD-IQ1_S-00001-of-00005.gguf` holds only metadata in its first shard, and its header says Q8_0. The user names a file's quantization
    by its name (`--quant UD-IQ1_S`), and the header's is the other way to say it, so the campaign's is either. A reading that is None is not there and matches
    nothing. The intake (`phases.intake`) and `check_invariants` both ask this, so that what the intake reports `ok` is what every arm is allowed."""
    return normal_quant(wanted) in [normal_quant(reading) for reading in (file_type, word) if reading is not None]


def quant_readings(file_type: str | None, word: str | None) -> str:
    """The two readings of a model file's quantization for a message: "general.file_type Q8_0 in its header and the word UD-IQ1_S in its name"; a reading that
    is not there is "no general.file_type" or "no quantization word"."""
    return "%s in its header and %s in its name" % ("no general.file_type" if file_type is None else "general.file_type " + file_type,
                                                    "no quantization word" if word is None else "the word " + word)


def check_invariants(argv: list, options: dict, model_path: str, invariants: dict, engine_args: list = ()) -> None:
    """Raise InvariantError, naming the field, when the arm would not keep what the campaign promised (the contract).

    `invariants` is `stato.json["invariants"]`: the model file, the quantization, the context and the model's files as the intake
    recorded them.

    - model: `model_path` (the registered file) and every `-m`/`--model` of `argv` must be the campaign's file;
    - context: every `-c`, `--ctx-size` and `--max-context` of `argv` (a `--` flag by llama.cpp's spelling rule: `--ctx_size` is
      `--ctx-size`), every `--max-context`, `--max-ctx` and `--ctx` of `engine_args` and `options["max_context"]` must equal the
      context, and there must be at least one, because an engine told nothing runs at its own default. `engine_args` is what the
      adapter gives a Strata engine, the `args` of the run config that the Python server reads (`argv` is the server's): a
      flag put there by `config_patch` is seen whatever its table says;
    - quantization: the name of the `general.file_type` in the header of `model_path` ("Q8_0") or the quantization word of the file's
      name ("UD-IQ1_S", `quantword.quant_of`) must be the campaign's, compared without case and without a `MOSTLY_` prefix
      (`quant_matches`);
    - files: `invariants["files"]` must be recorded (by the intake: `None` is refused), and every recorded file must have the size
      and the modification time (`st_mtime_ns`) it had then. The sha256 of the record is not computed again here: a hash of
      tens of gigabytes before every arm would cost minutes of the disk; a file that is written again changes its mtime.
    """
    wanted = invariants["model"]
    for found in [model_path] + [value for _, value in _flag_values(argv, _MODEL_FLAGS)]:
        if not _same_file(found, wanted):
            raise InvariantError("model: the arm would run %s, the campaign's model is %s" % (found, wanted))
    context = invariants["context"]
    seen = _flag_values(argv, _CONTEXT_FLAGS)
    if options.get("max_context") is not None:
        seen.append(("options max_context", options["max_context"]))
    seen += [("engine " + flag, value) for flag, value in _flag_values(engine_args, _ENGINE_CONTEXT_FLAGS)]
    if not seen:
        raise InvariantError("context: no context is set (the engine would run at its own default), the campaign's is %d" % context)
    for source, value in seen:
        try:
            number = int(value)
        except (TypeError, ValueError):
            raise InvariantError("context: %s is %r, not a number (the campaign's context is %d)" % (source, value, context)) from None
        if number != context:
            raise InvariantError("context: %s is %d, the campaign's context is %d" % (source, number, context))
    try:
        found_type = gguf.read_file(model_path).metadata.get("general.file_type")
    except (OSError, gguf.GgufError) as error:
        raise InvariantError("quantization: cannot read the header of %s: %s" % (model_path, error)) from None
    name, word = file_type_name(found_type), quantword.quant_of(model_path)
    if not quant_matches(invariants["quant"], name, word):
        raise InvariantError("quantization: %s has %s, the campaign's quantization is %s" % (model_path, quant_readings(name, word), invariants["quant"]))
    recorded = invariants["files"]
    if not recorded:
        raise InvariantError("files: the model files are not recorded: run scripts/overgear intake <slug> first")
    for entry in recorded:
        try:
            status = os.stat(entry["path"])
        except OSError as error:
            raise InvariantError("files: %s cannot be read, it was recorded at intake: %s" % (entry["path"], error.strerror or error)) from None
        if (status.st_size, status.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise InvariantError("files: %s changed since intake (size %d -> %d, mtime_ns %d -> %d)"
                                 % (entry["path"], entry["size"], status.st_size, entry["mtime_ns"], status.st_mtime_ns))


# ------------------------------------------------------------------ the engine's log files

class _EngineLogs:
    """The files an engine writes its log to, read in increments: after each request, what the engine said meanwhile. Given `base` (the arm's
    directory), `spans` says where in which file the last `read_new` read."""

    def __init__(self, paths: list, base: str | None = None):
        self.paths = list(dict.fromkeys(paths))
        self.base = base
        self._offsets = dict.fromkeys(self.paths, 0)
        self._spans: dict = {}

    def _size(self) -> int:
        total = 0
        for path in self.paths:
            try:
                total += os.path.getsize(path)
            except OSError:
                pass
        return total

    def settle(self) -> None:
        """Return when the files have not grown for LOG_SETTLE_S seconds, or after LOG_SETTLE_MAX_S."""
        started = changed = time.monotonic()
        size = self._size()
        while True:
            now = time.monotonic()
            if now - changed >= LOG_SETTLE_S or now - started >= LOG_SETTLE_MAX_S:
                return
            time.sleep(min(0.05, max(LOG_SETTLE_S, 0.01)))
            latest = self._size()
            if latest != size:
                size, changed = latest, time.monotonic()

    def read_new(self) -> str:
        """What the files hold past the last call, file after file."""
        text = []
        self._spans = {}
        for path in self.paths:
            try:
                with open(path, "rb") as stream:
                    stream.seek(self._offsets[path])
                    data = stream.read()
            except OSError:
                continue
            if data and self.base is not None:
                self._spans[os.path.relpath(path, self.base)] = [self._offsets[path], self._offsets[path] + len(data)]
            self._offsets[path] += len(data)
            text.append(data.decode("utf-8", errors="replace"))
        return "".join(text)

    def spans(self) -> dict:
        """Where the last `read_new` read: file (its path from `base`) -> [first byte, byte after the last], for each file that had grown. What a request's
        lines are in an engine's log is a question for whoever reads the log afterwards (`overgear.profile`): a request's span is exactly its own."""
        return {name: list(span) for name, span in self._spans.items()}

    def read_all(self) -> str:
        text = []
        for path in self.paths:
            try:
                with open(path, "rb") as stream:
                    text.append(stream.read().decode("utf-8", errors="replace"))
            except OSError:
                continue
        return "".join(text)

    def tail(self, lines: int = LOG_TAIL_LINES) -> list:
        return self.read_all().splitlines()[-lines:]


def _own_log_paths(files: dict) -> list:
    """The `log` paths of the run configs among the files a launch writes (both Strata adapters put one there: the engine's
    own log, which upstream's server would otherwise send to /dev/null)."""
    found = []
    for text in files.values():
        try:
            config = json.loads(text)
        except ValueError:
            continue
        if isinstance(config, dict) and isinstance(config.get("log"), str):
            found.append(config["log"])
    return found


# ------------------------------------------------------------------ what an arm leaves behind, and what it says it ran

def set_aside_killed_attempt(arm_dir: str) -> str | None:
    """Move what an earlier attempt of this arm left in `arm_dir` into `killed-<n>/` of it, and return that directory; None when the directory is empty
    (or holds only earlier `killed-<n>` directories and a run that was disturbed, `keep_disturbed`). An arm whose job was killed has no `arm.json` and is run again in the same directory, and the Strata
    server opens the engine's own log in append mode: the lines of the dead attempt would be read as the new one's (the pauses of the graphics driver and the
    drafter of `arm.json`, the lines of a profile). What the attempt wrote is kept as evidence, where nothing reads it."""
    leftovers = [name for name in sorted(os.listdir(arm_dir)) if name != DISTURBED_DIR and not _KILLED.fullmatch(name)]
    if not leftovers:
        return None
    number = 1
    while os.path.exists(os.path.join(arm_dir, "killed-%d" % number)):
        number += 1
    target = os.path.join(arm_dir, "killed-%d" % number)
    os.makedirs(target)
    for name in leftovers:
        os.rename(os.path.join(arm_dir, name), os.path.join(target, name))
    return target


_KILLED = re.compile(r"killed-[0-9]+")
# The directory of an arm's own that keeps its first run when that was disturbed and the arm is run again (`series.run_again`), and the file of it that says why.
DISTURBED_DIR = "disturbed"
DISTURBED_FILE = "DISTURBED.json"


def keep_disturbed(arm_dir: str, record: dict, leave: tuple = ()) -> None:
    """Move the run that is in `arm_dir`, whole, into `disturbed/` of it, with `record` (why it was disturbed) as `DISTURBED.json` beside it, so that the arm can be run again under its name; the entries `leave`
    stay. The record is written first and `arm.json` is moved last: a call that a kill cut is finished by another with the record that it left (`kept_disturbed`), and `run_arm` runs nothing in between, because
    the arm still has its result. One run is kept, and where one is nothing is moved: what is in `arm_dir` is then of the second."""
    kept = os.path.join(arm_dir, DISTURBED_DIR)
    if os.path.exists(os.path.join(kept, "arm.json")):
        return
    os.makedirs(kept, exist_ok=True)
    fsio.write_json(os.path.join(kept, DISTURBED_FILE), record)
    for name in sorted(os.listdir(arm_dir), key=lambda name: (name == "arm.json", name)):
        if name != DISTURBED_DIR and name not in leave:
            os.rename(os.path.join(arm_dir, name), os.path.join(kept, name))


def kept_disturbed(arm_dir: str) -> dict | None:
    """The record that `keep_disturbed` wrote in `arm_dir`; None for an arm of which no run was put aside so."""
    try:
        with open(os.path.join(arm_dir, DISTURBED_DIR, DISTURBED_FILE), encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        return None


# The line by which an engine on HIP ends when ROCr's copy queue reads its own ring out of range: `rocr::AMD::BlitSdma<true>::PendingBytes()` of ROCm 7.2.4 indexes a vector of 64-bit counts, and the runtime is
# built with the checks of the C++ library (docs/amd-rdna3.md). The engines are not, so the same line of a vector of anything else is another fault.
_RUNTIME_ABORT_LINE = re.compile(rb"/stl_vector\.h:\d+: [^\n]*\[with _Tp = long unsigned int;[^\n]*Assertion '__n < this->size\(\)' failed")
RUNTIME_ABORT = "the ROCm runtime aborted the engine: a fault of ROCr 7.2.4 that strikes any engine on HIP at random"


def runtime_aborted(arm_dir: str) -> bool:
    """Whether the log of an engine that ran in `arm_dir` has the line of ROCr's own fault: `engine.log`, the output of the program that was started, or a file of `state/logs`, where a Python server keeps the
    output of its engine. The `failed` of the arm does not say it, because what it quotes of the engine is cut. It is for an arm that failed: a line that the server's restart left behind is of a request that failed."""
    logs = os.path.join(arm_dir, "state", "logs")
    paths = [os.path.join(arm_dir, "engine.log")] + [os.path.join(logs, name) for name in (sorted(os.listdir(logs)) if os.path.isdir(logs) else [])]
    for path in paths:
        try:
            with open(path, "rb") as stream:
                if any(_RUNTIME_ABORT_LINE.search(line) for line in stream):
                    return True
        except OSError:
            continue
    return False


# The variables of an engine's environment that an arm records (`engine_env`): those that choose a device, a driver, a library or a mode of the engines and of
# the runtimes under them. The rest of the environment, which is the submitting shell's, holds paths and keys of its own and is not copied into a record.
ENGINE_ENV_PREFIXES = ("STRATA_", "GGML_", "LLAMA_", "HIP_", "HSA_", "ROC", "AMD_", "GPU_", "HIPBLASLT_", "TENSILE_", "MIOPEN_", "CUDA_", "MESA_", "VK_",
                       "DRI_", "RADV_", "LD_LIBRARY_PATH", "LD_PRELOAD", "OMP_", "MALLOC_")


def environment_of(pid: int) -> dict | None:
    """The variables of ENGINE_ENV_PREFIXES in the environment process `pid` was started with (`/proc/<pid>/environ`), sorted by name; None when it cannot be
    read."""
    try:
        with open("/proc/%d/environ" % pid, "rb") as stream:
            data = stream.read()
    except OSError:
        return None
    found = {}
    for entry in data.split(b"\0"):
        name, equals, value = entry.decode("utf-8", errors="replace").partition("=")
        if equals and name.startswith(ENGINE_ENV_PREFIXES):
            found[name] = value
    return dict(sorted(found.items()))


def _parent_of(pid: int, root: str = "/") -> int | None:
    try:
        with open(os.path.join(root, "proc", str(pid), "stat"), encoding="utf-8", errors="replace") as stream:
            return int(stream.read().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return None


def _descends_from(pid: int, ancestor: int, root: str = "/") -> bool:
    """Whether `pid` is `ancestor` or one of its descendants (by the parent of each process; a Strata engine runs in a group of its own, not in its server's)."""
    for _ in range(64):  # the depth of a process tree is small; the bound only keeps a loop from hanging
        if pid == ancestor:
            return True
        parent = _parent_of(pid, root)
        if parent is None or parent <= 1:
            return False
        pid = parent
    return False


def engine_process(adapter, server_pid: int) -> int | None:
    """The process of the engine itself: `server_pid` for llama.cpp (the process the arm started is llama-server), for a Strata engine the descendant of upstream's
    Python server (`server_pid`) whose executable is the adapter's `exe`. None when there is none, which a record says as no environment."""
    exe = getattr(adapter, "exe", None)
    if not exe:
        return server_pid
    wanted = os.path.realpath(exe)
    try:
        names = [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return None
    for pid in sorted(names):
        if pid == server_pid or not _descends_from(pid, server_pid):
            continue
        try:
            if os.path.realpath("/proc/%d/exe" % pid) == wanted:
                return pid
        except OSError:
            continue
    return None


def server_sha256(adapter) -> str | None:
    """The sha256 over the `*.py` files of `<root>/terminal/serve` of a Strata engine's adapter (the checkout of upstream's Python server, or the tree of a
    variant): the server rewrites the engine's command line and answers the requests, so two arms that ran different server code are not one configuration
    whatever the engine's binary says. The files of the server's own tests are left out (`variants.server_sha256`, the digest that a variant's identity holds). None for
    llama.cpp (its server is the binary) and for a tree with no such directory."""
    root = getattr(adapter, "root", None)
    return variants.server_sha256(root) if root else None


# The entries of REFUSED_STRATA_FLAGS that the engine's real command line is held to: the model, its pack, the context, the positional encoding, the loop and
# the device. The drafter's (`--draft-model`, `--mtp`) are not: a tree's server may put the files of another drafter there, as the server of a variant with a new MTP
# layer does, and `engine_argv` of the record says which.
_START_LINE_FLAGS = {flag: why for flag, why in REFUSED_STRATA_FLAGS.items() if flag not in ("--draft-model", "--mtp")}


def _flag_pairs(words: list) -> list:
    """(flag, value) of every `--flag` of `words`: the value is the word after it unless that is a flag too, and `--flag=value` is split; value None for a flag
    that has none."""
    pairs = []
    for index, word in enumerate(words):
        if not word.startswith("--"):
            continue
        if "=" in word:
            flag, _, value = word.partition("=")
        else:
            flag = word
            value = words[index + 1] if index + 1 < len(words) and not words[index + 1].startswith("--") else None
        pairs.append((flag, value))
    return pairs


def check_engine_command(real: list, planned: list, context: int | None) -> str | None:
    """Why the command line that a Strata engine really started with (`real`, from the `engine started:` line of its log) is not the one the launch gave it
    (`planned`, the `args` of the run config), None when it is. Upstream's server rewrites and adds arguments (the MTP layer of a variant, the group of a
    DFlash 2 start), and an arm checked only the run config: a tree whose server changed `--max-context` or named another model passed every invariant.
    Held to the launch: the context (with `context`, the campaign's: the engine must name it, and every flag of `_ENGINE_CONTEXT_FLAGS` must equal it) and
    every flag of REFUSED_STRATA_FLAGS but the drafter's, which may appear only as the launch gave it, value included."""
    if context is not None:
        seen = _flag_values(real, _ENGINE_CONTEXT_FLAGS)
        if not seen:
            return "context: the engine's start line names no context (--max-context), the engine would run at its own default, the campaign's is %d" % context
        for flag, value in seen:
            try:
                number = int(value)
            except (TypeError, ValueError):
                return "context: engine %s is %r, not a number (the campaign's context is %d)" % (flag, value, context)
            if number != context:
                return "context: engine %s is %d, the campaign's context is %d" % (flag, number, context)
    allowed = collections.Counter(_flag_pairs(planned))
    for pair in _flag_pairs(real):
        why = _refusal(pair[0], _START_LINE_FLAGS)
        if why is None:
            continue
        if allowed[pair] > 0:
            allowed[pair] -= 1
            continue
        return "the engine started with %s, which the launch did not give it: %s" % (" ".join(word for word in pair if word is not None), why)
    return None


# ------------------------------------------------------------------ what the engine says of its context and of its files

# The flags of a Strata engine whose value is a file or a directory that the engine reads and that a layer can be made again under (`strata/rt/` was made again on 2026-12-14
# 23:41 under the same command line): the pack of the dense weights, the trunk (`--native`, `--native-dense-gguf`), the per-layer table, the MTP layer and its draft
# vocabulary, and a drafter's pack.
ENGINE_FILE_FLAGS = ("--pack", "--native", "--native-dense-gguf", "--ple-gguf", "--mtp", "--mtp-draft-vocab", "--draft-model")
ENGINE_QUESTION_TIMEOUT_S = 5.0


def _ask(port: int, path: str) -> dict | None:
    """The JSON object that the engine's server at `port` answers to `GET <path>`, or None: nothing listens, it has no such route, or what it said is no object."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=ENGINE_QUESTION_TIMEOUT_S)
    try:
        connection.request("GET", path)
        answer = connection.getresponse()
        body = json.loads(answer.read().decode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        connection.close()
    return body if answer.status == 200 and isinstance(body, dict) else None


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def request_drafts(port: int, sent: float, tokens: int) -> dict | None:
    """The draft counts of the request that Strata's server at `port` answered last, with the keys of `logs.parse`, or None when it says none of that request. The server reads them in its engine's
    `DONE` line and says them on `GET /v1/status`, `last_timings`, in llama.cpp's names (`draft_n`, `draft_n_accepted`), for a request of any route: the last chunk of /v1/chat/completions
    has them too, and no event of /v1/messages has. Kept only when they are of the request that the arm sent at `sent` (epoch seconds; the server's `at` has whole ones) and that had
    `tokens` for the client."""
    said = (_ask(port, "/v1/status") or {}).get("last_timings")
    if not isinstance(said, dict) or said.get("predicted_n") != tokens or not _is_count(said.get("at")) or said["at"] < int(sent):
        return None
    generated, accepted = said.get("draft_n"), said.get("draft_n_accepted")
    if not _is_count(generated) or not _is_count(accepted) or accepted > generated:
        return None
    return logs.draft_counts(accepted, generated)


def _counts_every_draft(engine: str, command: list | None) -> bool:
    """Whether the counts of the engine started with the command line `command` are of all its drafts (`enginetable.Engine.uncounted_drafts`); an engine that can leave some out and whose command line is not known (None)
    may be leaving them out."""
    flags = enginetable.ENGINES[engine].uncounted_drafts
    if not flags:
        return True
    return command is not None and all(value == "0" for value in dict(_flag_values(command, flags)).values())


def engine_context(engine: str, port: int) -> dict | None:
    """What the engine at `port` says of the context it serves, `{"served": tokens, "source": the endpoint}`, or None when it says nothing (nothing is recorded for an engine that
    offers nothing, and a figure that is not a whole number above zero is nothing). llama-server: `GET /props`, `default_generation_settings.n_ctx`, the context of one slot, which
    is the context divided by the slots (`-np 1`: all of it) and capped by the model's training context (`n_ctx_slot` of both pinned builds), so it is smaller than `-c` when the
    command line asked for more than the model was trained for. The Strata server, which drives every Strata engine: `GET /health`, `max_context`, what the engine reported when it was
    ready. The fake engines of the tests that have neither say nothing."""
    family = logs.family(engine)
    path = "/props" if family == "llama" else "/health"
    said = _ask(port, path) or {}
    if family == "llama":
        settings = said.get("default_generation_settings")
        found = settings.get("n_ctx") if isinstance(settings, dict) else None
    else:
        found = said.get("max_context")
    return {"served": found, "source": path} if isinstance(found, int) and not isinstance(found, bool) and found > 0 else None


def _file_facts(path: str) -> dict:
    """What a file or a directory is, to be told from another that has the same name: `size` (a directory's: the sum of the files in it), `mtime_ns` (the newest of the file, or
    of the directory and the files in it, which a file written in place changes and a directory alone does not) and `files` (how many); all None for a path that is not there."""
    try:
        if os.path.isdir(path):
            newest, size, count = os.stat(path).st_mtime_ns, 0, 0
            for directory, _, names in os.walk(path):
                for name in names:
                    found = os.stat(os.path.join(directory, name))
                    newest, size, count = max(newest, found.st_mtime_ns), size + found.st_size, count + 1
            return {"size": size, "mtime_ns": newest, "files": count}
        found = os.stat(path)
    except OSError:
        return {"size": None, "mtime_ns": None, "files": None}
    return {"size": found.st_size, "mtime_ns": found.st_mtime_ns, "files": 1}


def engine_files(engine: str, files: dict) -> list | None:
    """The files that a Strata engine's launch hands it (`ENGINE_FILE_FLAGS` among the `args` of its run config, `files` of `plan_launch`), `[{"flag", "path", "size", "mtime_ns",
    "files"}]` in the order of the command line, as they are now (`_file_facts`); None for an engine that is not Strata's (llama.cpp's model file is held to the intake's record
    by `check_invariants`). Only a flag whose value is a path of that engine is a file (`enginetable.Engine.switches`). A layer that was made again between two arms of a series shows in these
    figures (`seriesresult._regime`)."""
    if logs.family(engine) != "strata":
        return None
    flags = tuple(flag for flag in ENGINE_FILE_FLAGS if flag not in enginetable.ENGINES[engine].switches)
    return [{"flag": flag, "path": value, **_file_facts(value)} for flag, value in _flag_values(_run_config_args(files), flags)]


# ------------------------------------------------------------------ the requests

class _RequestError(RuntimeError):
    pass


def thinking_record(model_path: str, planned: list) -> dict:
    """What the chat template in the GGUF header of the arm's model says about thinking (`overgear.thinking`), as `arm.json` `thinking` records it for a llama.cpp arm: `mode`
    (`off`: the template has a switch that turns thinking off, `forced`: it has the markers of a reasoning and no switch, so the model thinks whatever a request says, `none`: it
    says nothing about thinking, which is also the answer for a header with no template), `off` (the `chat_template_kwargs` that turn it off, None when the template has none),
    `asked_off` (the workloads of the arm whose requests say that thinking is off), `ran_with_thinking` (the arm asked for thinking off and the template has no way to give it:
    its workloads ran with thinking on, which is what the user's sessions meet too, but not what the name of a workload says) and `efforts` (the words that the template lists for
    an effort, `[]` for none: what a request of the brain's workload asks with, `_messages_body`). The server renders with the header's template:
    the flags that replace it (`--chat-template*`, `--reasoning*`, `--no-jinja`) are refused to an arm (`REFUSED_LLAMA_FLAGS`)."""
    found = thinking.analyze(thinking.header_template(model_path))
    mode = thinking.decide(found)
    asked = sorted({request.workload for request in planned if request.thinking is False})
    return {"mode": mode, "off": found["off"], "asked_off": asked, "ran_with_thinking": mode == thinking.FORCED and bool(asked), "efforts": found["efforts"]}


# The `mode` of the `thinking` record of a Strata arm: the Strata server reads `enable_thinking` and `reasoning_effort` as a request gives them (its models have a switch: for Mistral 5
# Nano `enable_thinking` false and `reasoning_effort` "off" are the effort `none`, the empty `[THINK][/THINK]`), so a workload that asks for thinking off runs with it off. llama.cpp
# renders the chat template of the GGUF, which may have no switch (`thinking_record`); the two engines of one table may not have run the same work, and the record says which did.
SERVER_THINKING = "server"


def strata_thinking_record(model_path: str, planned: list) -> dict:
    """The `thinking` record of a Strata arm, of the kind of `thinking_record`: `mode` `SERVER_THINKING`, `off` the `chat_template_kwargs` the request carries when it asks for
    thinking off (the body also carries `reasoning_effort` "off"), `asked_off` the workloads that ask, `ran_with_thinking` false: the server turns it off, and `efforts` as there, from
    the header of the arm's model. It records what the
    requests asked for and where it was served, so that a table that puts a Strata arm beside a llama.cpp arm of a model whose template cannot switch thinking off says that
    they ran different work (`seriesresult.thinking_regimes`)."""
    return {"mode": SERVER_THINKING, "off": {"enable_thinking": False}, "asked_off": sorted({request.workload for request in planned if request.thinking is False}),
            "ran_with_thinking": False, "efforts": thinking.analyze(thinking.header_template(model_path))["efforts"]}


def thinking_kwargs(asked: bool | None, record: dict | None) -> dict | None:
    """The `chat_template_kwargs` of a request that asks for thinking `asked` (True, False or None for the model's default), given the arm's `thinking` record (None for an engine
    that has none: Strata's, which the `enable_thinking` key and `reasoning_effort` serve). Thinking on is `enable_thinking` true. Thinking off is what the template says turns it off
    (`enable_thinking` false, or a `reasoning_effort` of `none` or `off`), and nothing for a template that has no switch: a key that the template does not read would only look as
    if it had done something, and the record says that the workload ran with thinking on. A template that says nothing about thinking, and an engine with no record, get
    `enable_thinking` false as the lab's benchmarks always sent it."""
    if asked is None:
        return None
    if asked:
        return {"enable_thinking": True}
    if record is None or record["mode"] == thinking.NONE:
        return {"enable_thinking": False}
    return dict(record["off"]) if record["off"] else None


def _request_body(model: str, request: workloads.Request, sampled: bool, draft: str | None, family: str, record: dict | None = None) -> dict:
    """The greedy/sampled policy and the thinking flag of the lab's `bench_speed.py` (Strata) and `bench.py` (llama.cpp): greedy
    sends temperature 0; sampled sends no sampling parameter at all, so the engine applies the model card's, and a `seed` that is the same
    for the same prompt on every arm (`workloads.sampling_seed`); the thinking flag is `thinking_kwargs` of the request and of the arm's `thinking` record
    (`record`; for the model of a template with no switch there is no flag, and the request carries no `chat_template_kwargs`), and Strata's server also gets
    `reasoning_effort` "off" when it is off; a drafter route goes in `strata_tune`."""
    body = {"model": model, "messages": [{"role": "user", "content": request.prompt}], "max_tokens": request.max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    if sampled:
        body["seed"] = workloads.sampling_seed(request)
    else:
        body["temperature"] = 0
    kwargs = thinking_kwargs(request.thinking, record)
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    if request.thinking is False and family == "strata":
        body["reasoning_effort"] = "off"
    if draft:
        body["strata_tune"] = {"draft": draft}
    return body


def _messages_body(model: str, request: workloads.Request, sampled: bool, draft: str | None, words: list) -> dict:
    """The body of a request of the brain's workload: the frozen body (`request.prompt`, the JSON of a request Claude Code sent, as the engine received
    it) with the model the engine serves, the workload's `max_tokens`, `stream` true, and greedy or sampled (no temperature, and a seed) and the drafter route
    as `_request_body` has them. The effort that the session asked for is asked for in `words`, those of the chat template of the model that is measured (`efforts` of the arm's
    `thinking` record), as the launcher's proxy does it for the user's sessions (`firemine.proxy.effort_to_template`): a body that was frozen with the word of another template
    loses it, and with no `words` none takes its place. Everything else in it, the system prompt, the tools, the messages, `thinking`, is the session's own: Claude Code sends no
    temperature, so a sampled request of this workload is the user's own."""
    body = json.loads(request.prompt)
    kwargs = {key: value for key, value in (body.pop("chat_template_kwargs", None) or {}).items() if key != "reasoning_effort"}
    if kwargs:
        body["chat_template_kwargs"] = kwargs
    body = json.loads(proxy.effort_to_template(MESSAGES_ROUTE, json.dumps(body).encode("ascii"), words))
    body.update(model=model, max_tokens=request.max_tokens, stream=True)
    if sampled:
        body["seed"] = workloads.sampling_seed(request)
    else:
        body["temperature"] = 0
    if draft:
        body["strata_tune"] = {"draft": draft}
    return body


def _by_workload(asked) -> dict:
    """{workload: its word} of the pairs (workload, the effort that a request asked for); the words of a workload whose requests asked for several are joined by a slash, in the order that they were sent."""
    found: dict = {}
    for workload, word in asked:
        if word:
            found.setdefault(workload, {})[word] = None
    return {workload: "/".join(words) for workload, words in found.items()}


def effort_sent(arm: dict) -> dict:
    """{workload: the effort that its requests asked the engine for}, for the workloads of the brain's requests in an `arm.json`: two arms that were asked with another word did other work. It is the `effort` of a request's
    record; a request that was sent with the session's own word (the template lists none), and one of an arm that ran before the record had it, has the word of its frozen body (`workloads.frozen_effort`:
    the `output_config.effort`, which every engine reads and llama.cpp puts over the word of a template that an old body has beside it). A workload whose word nobody knows is not in it."""
    return _by_workload((record["workload"], record.get("effort") or workloads.frozen_effort(record["workload"], record["prompt_sha"]))
                        for record in arm.get("requests") or [] if workloads.is_messages_workload(record["workload"]))


def effort_now(model_path: str, names: list) -> dict:
    """What `effort_sent` would say of an arm of the model at `model_path` that ran the workloads `names` now. ValueError for a workload that is not frozen or that changed."""
    words = thinking.analyze(thinking.header_template(model_path))["efforts"]
    planned = workloads.plan_requests([name for name in names if workloads.is_messages_workload(name)], 1, 0, 1)
    return _by_workload((request.workload, (_messages_body("", request, False, None, words).get("output_config") or {}).get("effort")) for request in planned)


def _engine_decode(engine: dict, tokens: int) -> float | None:
    """The decode speed that the engine itself printed for the request (`eval_tok_s` of `record["engine"]`: llama.cpp's `eval time` line, Strata's `N generated in
    X ms` line), when the lines read after the request are those of exactly one request (`requests` is 1: the lines of a request that ended late would be a blend
    of two; the two lines of a request whose thinking reached the server's budget are one request, `logs.parse` joins them) and that request decoded `tokens`,
    the number of output tokens the stream says this request had: `eval_tokens`, and the tokens of the sentence that closed the thinking (`wrapup_tokens`, which
    the server wrote into the answer and the stream counts, and the engine read instead of generating); a line that says another count is another request's,
    which came late. Else None. A positive speed only. The engines count the same tokens: llama.cpp's `eval time` line is
    `slot.stats.n_gen` and the `output_tokens` of its `message_delta` the `n_decoded` of the same slot, and Strata's `generated` line is `produced_n`, every token
    the engine emitted, the end token included, which is the count of `n` in the server that `output_tokens` states. The engine's figure counts every token the
    engine decoded in the time it took, which the stream cannot say of a short answer: the first delta is already a token, a call's name and markup are in the
    count and not in the span."""
    speed, counted, wrapup = engine.get("eval_tok_s"), engine.get("eval_tokens"), engine.get("wrapup_tokens", 0)
    if (engine.get("requests") == 1 and isinstance(speed, (int, float)) and not isinstance(speed, bool) and speed > 0
            and isinstance(counted, int) and not isinstance(counted, bool) and isinstance(wrapup, int) and not isinstance(wrapup, bool)
            and counted + wrapup == tokens):
        return float(speed)
    return None


def _lines_owed(owed: int, lines: int) -> int:
    """How many timing lines of the requests sent so far the engine has still to print, after one more request whose window held `lines` of them: each request
    is owed one line, and what a window holds pays the oldest first. The window of a request holds its own line alone only when nothing is owed before it: a
    line that came late for one request and alone in the next window is not the next request's, whatever its token count says (two requests that were both cut
    at `max_tokens` decoded as many). Never below nothing: a request that printed two lines (a retry) is not a credit."""
    return max(0, owed + 1 - lines)


def _error_of(event: dict) -> _RequestError:
    """What a request failed with, in the engine's words, from the event of its stream that says so."""
    error = event.get("error")
    return _RequestError("the engine sent an error: %s" % ((error.get("message") if isinstance(error, dict) else error) or event))


def _chat_event(event: dict) -> tuple:
    """(a token arrived, the completion tokens the event states or None, the answer is over) of one event of /v1/chat/completions. `_RequestError` for one with an `error`: the engine
    cannot go on. Strata's server sends it when its engine dies and then ends the stream with a [DONE], as after a whole answer."""
    if event.get("error"):
        raise _error_of(event)
    finished = any(isinstance(choice, dict) and choice.get("finish_reason") for choice in event.get("choices") or [])
    return bool(bench._delta_text(event)), (event.get("usage") or {}).get("completion_tokens"), finished


def _messages_event(event: dict) -> tuple:
    """The same of one event of /v1/messages: a token is a delta that carries text, thinking or a piece of a tool call's arguments (not a signature, not
    a block's start or stop, not a ping), the tokens are the `output_tokens` of `message_delta`, and the answer is over at its `stop_reason` or at
    `message_stop`. `_RequestError` for an `error` event: the engine says it cannot go on."""
    kind = event.get("type")
    if kind == "error":
        raise _error_of(event)
    if kind == "content_block_delta":
        delta = event.get("delta") if isinstance(event.get("delta"), dict) else {}
        return bool(delta.get("text") or delta.get("thinking") or delta.get("partial_json")), None, False
    if kind == "message_delta":
        delta = event.get("delta") if isinstance(event.get("delta"), dict) else {}
        usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
        return False, usage.get("output_tokens"), bool(delta.get("stop_reason"))
    return False, None, kind == "message_stop"


def _event_text(event: dict, messages: bool) -> str:
    """The text of one event, the answer's and the thinking's (`content` and `reasoning_content` of a chat, `text` and `thinking` of a message): what `answers.repeat_of` looks at. The
    arguments of a tool call are not of it."""
    if not messages:
        return bench._delta_text(event)
    delta = event.get("delta") if event.get("type") == "content_block_delta" else None
    return (delta.get("thinking") or "") + (delta.get("text") or "") if isinstance(delta, dict) else ""


def _count(value) -> int | None:
    """`value` when it is a count (an int that is not a flag), else None."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _chat_usage(event: dict) -> dict:
    """What one event of /v1/chat/completions says of the prompt: `{"prompt_tokens", "cached_tokens"}` from its `usage` (the prompt's tokens, and OpenAI's `prompt_tokens_details.cached_tokens`, the
    tokens of the prompt that the server already held; None when it does not say), or {} for an event with no usage, or a usage with no count of the prompt. llama-server sends it in its last
    chunk, which has no choices, when the request has `stream_options.include_usage` (`_request_body` has it); Strata's server sends it in the chunk that carries the finish reason, or in a
    chunk of its own with that option, and always names the tokens it reused."""
    usage = event.get("usage")
    if not isinstance(usage, dict) or _count(usage.get("prompt_tokens")) is None:
        return {}
    details = usage.get("prompt_tokens_details")
    return {"prompt_tokens": usage["prompt_tokens"], "cached_tokens": _count(details.get("cached_tokens")) if isinstance(details, dict) else None}


MESSAGES_INPUT_KEYS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")


def _messages_usage(event: dict, heard: dict) -> dict:
    """`heard`, what the events of /v1/messages have said of the prompt so far, with what this one says: the counts of `MESSAGES_INPUT_KEYS` in the `usage` of `message_start` (inside its
    `message`) and of `message_delta`, a newer count replacing an older one of the same key. Anthropic's API has no flag to ask for them. llama-server says in `message_start` the tokens it read
    (`input_tokens`) and the tokens it reused (`cache_read_input_tokens`) and, in `message_delta`, only the tokens it wrote; Strata's server says the whole prompt in `message_start` and, in
    `message_delta`, `input_tokens` 1, the rest of what it read as `cache_creation_input_tokens` and the tokens it reused. `_prompt_usage` reads them."""
    if event.get("type") == "message_start":
        message = event.get("message")
        usage = message.get("usage") if isinstance(message, dict) else None
    elif event.get("type") == "message_delta":
        usage = event.get("usage")
    else:
        return heard
    if not isinstance(usage, dict):
        return heard
    return {**heard, **{key: usage[key] for key in MESSAGES_INPUT_KEYS if _count(usage.get(key)) is not None}}


def _prompt_usage(heard: dict) -> dict:
    """`{"prompt_tokens", "cached_tokens"}` of the counts that `_messages_usage` heard: the prompt is what Anthropic's API calls the input, the three counts together (`input_tokens` is only the
    tokens read in llama-server's words and the whole prompt in Strata's `message_start`, and the three sum to the prompt in both), and the tokens reused are `cache_read_input_tokens`
    (None when it was not said). {} when no `input_tokens` was heard."""
    if "input_tokens" not in heard:
        return {}
    reused = heard.get("cache_read_input_tokens")
    return {"prompt_tokens": heard["input_tokens"] + heard.get("cache_creation_input_tokens", 0) + (reused or 0), "cached_tokens": reused}


def read_of(usage: dict | None, ttft_ms: float | None, repeat: bool) -> dict | None:
    """What a request made the server read of its prompt, by the client's clock: `{"tokens", "seconds", "tok_s", "source"}`, or None when nobody knows or the read is no read.

    `usage` is what the server's last chunk said (`{"prompt_tokens", "cached_tokens"}`, `cached_tokens` None when it did not say) or None, `ttft_ms` the wait for the first token, `repeat` whether
    the prompt was sent before in this arm. The tokens read are the prompt's less the tokens the server says it reused; a server that says nothing of the reuse of a prompt it was not asked
    before reused nothing, and of a repeat nobody knows what it reused (None). Under `COLD_READ_TOKENS` tokens read the request is a hit of the prompt cache, or too short to time, and is
    None, as it is when there is no usage or no first token. The seconds are the wait for the first token, which holds the server's template and tokenizer as well as the read: the wait of
    whoever sent the prompt. `source` is `client`: the engine's own figure, where its log has one, is `logs`'s and is read beside this one (`seriesresult.prompt_reading`)."""
    if not usage or not ttft_ms or ttft_ms <= 0:
        return None
    reused = usage["cached_tokens"]
    if reused is None:
        if repeat:
            return None
        reused = 0
    tokens = usage["prompt_tokens"] - reused
    if tokens < COLD_READ_TOKENS:
        return None
    seconds = ttft_ms / 1000
    return {"tokens": tokens, "seconds": round(seconds, 3), "tok_s": round(tokens / seconds, 2), "source": READ_SOURCE}


def _kernel_growth(before: dict | None, after: dict | None) -> dict | None:
    """The `kernel_ms` of a request from two readings of `gate.threads_kernel_ms`: `{"busiest", "all"}`, the kernel time of the thread that spent the most there and that of all of them. None when either could
    not be made."""
    if not before or not after:
        return None
    grown = [ms - before.get(thread, 0) for thread, ms in after.items()]
    return {"busiest": max(grown), "all": sum(grown)}


def _stream(port: int, body: dict, stall_s: float, messages: bool = False, first=None) -> dict:
    """One streamed request: the time to the first token, the decode speed ((tokens - 1) / the time from the first token to the
    last, as `firemine bench` measures it), the tokens and the `usage` that the server said of the prompt (`_chat_usage`, `_messages_usage`; None when it said none: the request
    then has no read, `read_of`). A stream that ends with neither [DONE] nor a finish reason was cut off (an engine that died), and so was one with an `error` event, whatever follows it:
    both are errors, as in `firemine.bench`, which is stricter in one thing: it wants the [DONE] after a finish reason too. `messages` posts to
    /v1/messages instead of /v1/chat/completions and reads its events (`_messages_event`): the same two figures, the same way, whatever the engine (`_run_requests` does not use the stream's decode figure for these
    requests: only the engine's own, `_engine_decode`). `stall_s` is the longest the engine may send nothing, before the first byte and between two: past it the request is an
    error that says so (a hung GPU would otherwise hold the lock for the hour that `REQUEST_TIMEOUT_S` waits for a whole answer that is not streamed). `repeat` is what
    `answers.repeat_of` says of the text of the answer, thinking and all, once the stream has ended, so that no figure holds the time of the look: two numbers, and the text goes no further.
    `mark` is the mark of the chat template that the engine left at its end (`answers.mark_of`).
    `first` is called once, when the first token has arrived and its time is taken."""
    route, read, headers = (MESSAGES_ROUTE, _messages_event, {"anthropic-version": ANTHROPIC_VERSION}) if messages else (CHAT_ROUTE, _chat_event, {})
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=stall_s)
    try:
        sent = time.perf_counter()
        connection.request("POST", route, body=json.dumps(body), headers={"Content-Type": "application/json", "Accept": "text/event-stream", **headers})
        response = connection.getresponse()
        if response.status != 200:
            raise _RequestError("http %d: %s" % (response.status, response.read(500).decode("utf-8", "replace")))
        times, said, stated, finished, heard = [], [], None, False, {}
        while True:
            line = response.readline()
            if not line:
                break
            arrived = time.perf_counter()
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                finished = True
                break
            try:
                event = json.loads(payload)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            token, tokens_so_far, over = read(event)
            if token:
                times.append(arrived)
                said.append(_event_text(event, messages))
                if first is not None and len(times) == 1:
                    first()
            stated = tokens_so_far or stated
            finished = finished or over
            heard = _messages_usage(event, heard) if messages else (_chat_usage(event) or heard)
    except TimeoutError:
        raise _RequestError("the engine sent nothing for %g s (the stall limit of a streamed request)" % stall_s) from None
    finally:
        connection.close()
    if not finished:
        raise _RequestError("the stream ended without a finish reason or [DONE]")
    if not times:
        raise _RequestError("the stream carried no tokens")
    tokens = stated or len(times)
    span = times[-1] - times[0]
    return {"ttft_ms": round((times[0] - sent) * 1000, 2),
            "decode_tok_s": round((tokens - 1) / span, 3) if tokens > 1 and span > 0 else None,
            "completion_tokens": tokens, "usage": (_prompt_usage(heard) if messages else heard) or None, "repeat": answers.repeat_of("".join(said)),
            "mark": answers.mark_of("".join(said))}


# the probe: what it asks of the engine, and what it keeps of the answer
PROBE_ALTERNATIVES = 2


def _probe_body(model: str, request: workloads.Request, draft: str | None, family: str, record: dict | None = None) -> dict:
    """The body of a probe request: the arm's greedy body (whatever `sampled` says: the probe compares answers, so it is always
    greedy), not streamed, with the logprobs of the chosen tokens and of their two best alternatives."""
    body = _request_body(model, request, False, draft, family, record)
    del body["stream_options"]  # an option of a stream
    body.update({"stream": False, "logprobs": True, "top_logprobs": PROBE_ALTERNATIVES})
    return body


def _post(port: int, body: dict, timeout: float) -> dict:
    """One request that is not streamed: the JSON object of the answer. `_RequestError` for an HTTP status other than 200 and for a
    body that is not a JSON object."""
    connection = http.client.HTTPConnection(LOOPBACK, port, timeout=timeout)
    try:
        connection.request("POST", "/v1/chat/completions", body=json.dumps(body), headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            raise _RequestError("http %d: %s" % (response.status, data[:500].decode("utf-8", "replace")))
    finally:
        connection.close()
    try:
        answer = json.loads(data)
    except ValueError:
        raise _RequestError("the answer is not JSON") from None
    if not isinstance(answer, dict):
        raise _RequestError("the answer is not a JSON object")
    return answer


def _probe_record(request: workloads.Request, answer: dict) -> dict:
    """An entry of probe.json from a chat completion that carries logprobs: the text, the reasoning, every chosen token with its logprob and
    its best alternatives, and the drafter's counts (`timings.draft_n_accepted` of `draft_n`; None when the engine gave none).
    `_RequestError` for an answer without logprobs or in another shape."""
    try:
        choice = answer["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError):
        raise _RequestError("the answer has no choices[0].message") from None
    logprobs = choice.get("logprobs")
    rows = logprobs.get("content") if isinstance(logprobs, dict) else None
    if not rows:
        raise _RequestError("the answer carries no logprobs (a probe asks for them)")
    tokens = []
    for row in rows:
        try:
            tokens.append([row["token"], row["logprob"], [[alternative["token"], alternative["logprob"]] for alternative in row["top_logprobs"]]])
        except (KeyError, TypeError):
            raise _RequestError("an entry of the logprobs is not {token, logprob, top_logprobs}") from None
    timings = answer.get("timings") if isinstance(answer.get("timings"), dict) else {}
    accepted, generated = timings.get("draft_n_accepted"), timings.get("draft_n")
    drafted = all(isinstance(number, int) and not isinstance(number, bool) for number in (accepted, generated))
    return {"label": request.label, "prompt_sha": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
            "text": message.get("content") or "", "reasoning": message.get("reasoning_content") or "", "tokens": tokens,
            "draft": {"accepted": accepted, "generated": generated} if drafted else None}


# ------------------------------------------------------------------ the process group

def _group_exists(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def stop_group(proc: subprocess.Popen, grace_s: float) -> None:
    """SIGTERM to the process group of `proc` (a child started with `start_new_session`: the engine, or a tool of the numerical checks), SIGKILL
    when a member is still there after `grace_s` seconds; the child itself is reaped."""
    pgid = proc.pid  # start_new_session: the engine leads its own group
    try:
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline:
        proc.poll()  # reaps the leader: a zombie leader keeps the group "alive"
        if not _group_exists(pgid):
            return
        time.sleep(STOP_POLL_S)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


GUARD_STOPPED = "memory guard stopped the engine"  # what the `failed` of an arm that the guard ended begins with


def _gone(proc: subprocess.Popen, guard: gate.Guard, where: str) -> str | None:
    """Why the engine is no longer there, when it is not: the memory guard stopped it, or it exited."""
    if guard.tripped:
        return "%s (%s) %s" % (GUARD_STOPPED, guard.tripped, where)
    code = proc.poll()
    if code is None:
        return None
    return "engine exited %s %s" % ("on signal %d" % -code if code < 0 else "with code %d" % code, where)


# ------------------------------------------------------------------ the arm

def check_spec(spec: ArmSpec) -> None:
    """Raise ArmError for a spec `run_arm` would refuse before it starts an engine (the name, env, draft_route, config_patch, the
    start options `kv` of `strata` and `strata-q4` and `gpu` of the three Strata engines, the exactness probe on a Strata engine, a workload of the lab's
    frozen requests (`cc`) whose bodies are not all there as they were frozen, the form of the variant's id (`arm_app` loads the variant) and what
    `check_additions` refuses without a launch); `series.create` calls it so that a bad arm is refused when the series is made. The option
    `kv` is refused because the matrix sizes the K/V cache from the adapter's configured `kv_type` (`firemine/httpd.py`, `decide`:
    `strata_q4_kv`, `strata_kv`), which only the arm's `config_patch` changes: an arm that asked for `kv: fp16` would be judged on the
    configured type and could not be refused for the memory its own type needs. The option `gpu` goes to the run config's `gpu`: the
    launcher pins the device."""
    if not isinstance(spec.name, str) or not _NAME.fullmatch(spec.name):
        raise ArmError("arm name %r is not one directory name (letters, digits, '.', '_' and '-', not starting with a dot)" % (spec.name,))
    for key, value in spec.env.items():
        if not isinstance(key, str) or not (value is None or isinstance(value, str)):
            raise ArmError("env: %r must map to a string or null" % (key,))
    for workload, drafter in (spec.draft_route or {}).items():
        if drafter not in DRAFTERS:
            raise ArmError("draft_route: %r names %r, not one of %s" % (workload, drafter, ", ".join(DRAFTERS)))
    try:
        family = logs.family(spec.engine)
    except ValueError as error:
        raise ArmError(str(error)) from None
    engine = enginetable.ENGINES.get(spec.engine)  # None is an engine that the launcher does not have: `check_arm` says so
    planned = engine.planned_options if engine else ()
    if "kv" in planned and "kv" in spec.options:  # the adapter has the option, and the matrix does not see it
        raise ArmError("arm %r: option kv is refused: the K/V type is config_patch %s.kv_type, which the matrix sizes"
                       % (spec.name, config_path(spec.engine)[0]))
    if family == "strata":
        for workload in spec.workloads:
            if workload in workloads.WORKLOADS and workloads.WORKLOADS[workload].kind == workloads.PROBE:
                raise ArmError("arm %r: %s needs llama.cpp: Strata answers differ run to run outside the reproducible mode" % (spec.name, workload))
    if "gpu" in planned and "gpu" in spec.options:
        raise ArmError("arm %r: option gpu is refused: the launcher pins the device" % spec.name)
    if spec.variant is not None and not (isinstance(spec.variant, str) and variants.VARIANT_ID.fullmatch(spec.variant)):
        raise ArmError("arm %r: variant %r is not a variant id (%s) or null" % (spec.name, spec.variant, variants.VARIANT_ID.pattern))
    for workload in spec.workloads:
        if workload in workloads.WORKLOADS and workloads.WORKLOADS[workload].kind == workloads.MESSAGES:
            try:
                workloads.verify_frozen(workload)  # its bodies are in the lab, not in the repository: a series is refused when it is made, not at the first hold
            except ValueError as error:
                raise ArmError("arm %r: %s" % (spec.name, error)) from None
    check_additions(spec, {})  # what needs no launch; `_plan_launch` checks the env keys the adapter sets too


# What makes a matrix row that is eligible but not runnable: the engine is not built or lost a part, or its pack is not made.
_BLOCKING_WARNINGS = ("engine_not_built", "engine_broken", "strata_pack_missing", "strata_q4_not_prepared")


# What memory a finding depends on: the card's (`matrix.CARD_GATES`), or the RAM, whose reading swings by more than the margin of its gates from one moment to the next.
CARD, RAM = "card", "ram"


def row_findings(row: dict, requested) -> list:
    """Why the engine of a matrix row cannot run an arm at the `requested` context (None: the row's own), as
    `(message, the memory it depends on)` pairs; an empty list when it can. The second is `CARD` (a gate of `matrix.CARD_GATES`, a context that the memory shortens),
    `RAM` (every other gate of the memory) or None for what stands whatever the memory is.

    A finding depends on the memory when it is a fact about this machine that the memory left now decides: a gate of kind
    "resource" (the weights, the context and the experts against the VRAM and the RAM; the measurement that failed is not one) or
    the context the memory cannot hold. While the launcher's own engine holds the card and its RAM, those findings are
    pessimistic: the arm decides again when it starts, after the GPU was reserved and the engine stopped. The others (not built,
    no pack, a gate about the file, a context past the model's trained length, which the warning's `trained` says, a drafter that is
    not there) stand whatever the memory is. A row that is not runnable is reported by its gates, its blocking warnings and a context
    past the trained length: a context that the memory shortens and the drafter are looked at when it can run."""
    limited = [("max_context %d does not fit: %s" % (requested, w["message"]), None if "trained" in w["params"] else CARD)
               for w in row["warnings"] if requested and w["code"] == "context_limited"]
    if not row["runnable"]:
        found = [(g["message"], None if g["kind"] != "resource" or g["code"] == "calibration" else CARD if g["code"] in matrix.CARD_GATES else RAM) for g in row["gates"] if not g["ok"]] + \
                [(w["message"], None) for w in row["warnings"] if w["code"] in _BLOCKING_WARNINGS] + [finding for finding in limited if not finding[1]]
        return found or [("the matrix says it is not runnable here", None)]
    return limited + [(w["message"], None) for w in row["warnings"] if w["code"] == "drafter_unavailable"]


def row_problems(row: dict, requested, memory: bool | str = True) -> list:
    """The messages of `row_findings`: all with `memory` true, all but the RAM's with `CARD`, and with `memory` false only those that stand whatever the memory left. The arm refuses by the
    whole list before it starts (`_choose`), and the intake and baseline commands report by it, so that a series is never made for
    an arm that the first hold would refuse."""
    left_out = {True: (), CARD: (RAM,), False: (CARD, RAM)}[memory]
    return [message for message, on_memory in row_findings(row, requested) if on_memory not in left_out]


def _refuse_broken(app, spec: ArmSpec) -> None:
    """EngineBroken when the engine of the arm lost a part. Of a variant the sentence says its name: the launcher's own engine, which the user knows by its models, is another build."""
    problem = app.engine_problems().get(spec.engine)
    if problem:
        raise EngineBroken(problem["text"] if spec.variant is None else sentence("della variante %s" % spec.variant, problem))


def _check_kv_packs(spec: ArmSpec, descriptor: dict, start: dict) -> None:
    """Refuse a quantized K/V type that llama.cpp cannot make for the model of `descriptor`, whose heads are not whole blocks of it (`llama_engine.kv_f16_only`), with the same sentence that the launcher gives. For the
    target it is the `kv_type` of the arm's `config_patch`: the launcher gives such a model f16 whatever is configured, so the arm would be its base again under another name. For the drafts it is the value of a
    flag of the arm (DRAFT_KV_FLAGS), which nothing corrects: the start would fail. That is so when the model's own MTP head drafts (`start`: the options that the arm starts with), for its heads are the model's;
    a drafter file has heads of its own."""
    cannot = llama_engine.kv_f16_only(descriptor) if logs.family(spec.engine) == "llama" else None
    if cannot is None:
        return
    asked = patched_kv_type(spec.engine, spec.config_patch)
    if asked in llama_engine.KV_TYPES and asked != "f16":
        raise ArmError("arm %r: config_patch %s.kv_type %s is refused: %s" % (spec.name, ".".join(config_path(spec.engine)), asked, cannot))
    if not start.get("spec") or start.get("drafter") in dflash2.KINDS:
        return
    for words in (spec.extra_argv, _engine_patch(spec).get("extra_args", [])):
        for flag, value in zip(words, [*words[1:], None]):
            if _refusal(flag, DRAFT_KV_FLAGS, llama_spelling=True) and value not in (None, *FLOAT_KV_TYPES):
                raise ArmError("arm %r: %s %s is refused: %s" % (spec.name, flag, value, cannot))


def check_arm(app, spec: ArmSpec, hardware_reading: dict, memory: bool | str = True, measured: dict | None = None) -> tuple:
    """(entry, adapter, options, row) of the arm `spec`: the registered model, the engine's adapter, the spec's options checked by
    the adapter, and the matrix row made for the context and drafter they ask for. Raises ArmError, as `run_arm` refuses the arm,
    for an unknown engine or model, options that are not the engine's, and a row that cannot run the arm; with `memory` false the
    row's problems that depend on the memory left now (`row_findings`) are not refused, and with `CARD` those of the RAM are not. `measured` ({engine: figures}) is what the row counts the
    memory with in the place of what the registry has measured of the model (`App.decide`); None is the registry's. EngineBroken for an engine that lost a part."""
    adapter = app.adapters.get(spec.engine)
    if adapter is None:
        raise ArmError("unknown engine %r (configured: %s)" % (spec.engine, ", ".join(sorted(app.adapters))))
    entry = app.registry.get(spec.model_id)
    if entry is None or not entry.get("descriptor") or entry.get("error"):
        raise ArmError("no usable registered model %r" % spec.model_id)
    try:
        options = adapter.check_options(spec.options)
    except ValueError as error:
        raise ArmError("options: %s" % error) from None
    _refuse_broken(app, spec)
    requested = options.get("max_context")
    drafter = options.get("drafter") if spec.engine == "strata-q4" or hasattr(adapter, "draft_model") else None
    row = app.decide(entry["descriptor"], hardware_reading, requested, drafter, adapter.plan_request(options), measured=measured)["engines"].get(spec.engine)
    if row is None:
        raise ArmError("the matrix has no row for engine %r" % spec.engine)
    _check_kv_packs(spec, entry["descriptor"], {**row["config"], **options})  # before the memory: it stands whatever is free
    problems = row_problems(row, requested, memory)
    # drafts asked for a model with nothing to draft with: a fact about the file, which the launcher refuses as well (App.start_plan)
    nothing = getattr(adapter, "drafts_problem", lambda options, row: None)(options, row)
    if nothing and row["runnable"]:
        problems.append(nothing)
    if problems:
        raise ArmError("%s cannot run %s: %s" % (spec.engine, spec.model_id, "; ".join(problems)))
    return entry, adapter, options, row


# The options that an arm sets for itself, by engine, unless the arm names them, so that it measures the engine and not the runs before it (`_choose`): strata-nemochonk's engine can read
# and write a file that the next start depends on, its expert profile (which experts go to the card first), and an arm starts it with the profile `off`. The launcher gives the engine the
# same value for a start that names none, and the adopted start does not name it: `adopt` leaves the name out when it compares the launcher's options (`adopt._launcher_view`), and nothing else.
ISOLATION_OPTIONS = {name: engine.isolation for name, engine in enginetable.ENGINES.items() if engine.isolation}


def _choose(app, spec: ArmSpec, hardware_reading: dict, memory: bool | str = True, measured: dict | None = None) -> tuple:
    """(entry, adapter, chosen options, whether the card has room for it only once what other programs do not use was moved off it): the registered model, the engine's adapter, and the options of the start, made as
    `App.start_engine` makes them: the matrix row for the requested context and drafter, the spec's options on top, and the engine's `ISOLATION_OPTIONS` that the spec does not name.
    `memory` and `measured` as in `check_arm`."""
    entry, adapter, options, row = check_arm(app, spec, hardware_reading, memory, measured)
    chosen = {**{k: v for k, v in row["config"].items() if v is not None}, **options}
    for key, value in ISOLATION_OPTIONS.get(spec.engine, {}).items():  # an arm never reads or writes what an earlier run left: runs would depend on earlier runs
        chosen.setdefault(key, value)
    return entry, adapter, chosen, any(warning["code"] == "makes_room" for warning in row["warnings"])


def _binary_sha256(adapter) -> str | None:
    """The identity (`variants.identity`) of the engine the adapter starts, for a pinned build and a variant alike: the sha256 over every file in
    the directory of llama-server, whose libraries (`libggml*.so`, `libllama*.so`) are found through its RUNPATH and are where a change of
    llama.cpp's sources shows; a Strata engine links its libraries statically, but it is run by the Python server of its `root` (the checkout of the pinned engine, or the
    tree of a variant), so its identity is its executable and the digest of that server (`variants.server_sha256`), the identity of a Strata variant. None when the
    executable is not a file."""
    try:
        if getattr(adapter, "server_bin", None):
            return variants.identity("llama", {"server_bin": adapter.server_bin})
        if getattr(adapter, "name", None) == "strata-nemochonk":  # its Python server is part of what runs: the identity covers the executable and the server's tree
            return variants.identity("strata-nemochonk", {"exe": adapter.exe, "server": adapter.server})
        root = getattr(adapter, "root", None)
        if root:
            return variants.identity("strata", {"exe": adapter.exe, "server": os.path.join(root, variants.STRATA_SERVER)})
        return variants.identity("strata", {"exe": adapter.exe})
    except (OSError, TypeError, AttributeError, variants.VariantError):
        return None


def _check_pinned_build(spec: ArmSpec, adapter) -> dict | None:
    """The build stamp of the launcher's own engine that an arm with no variant runs (`variants.pinned_stamp`: `pin`, `patches`, `script`, `tools`, `since`), after it has been checked
    to be the repository's pin and patches; `None` for an arm that runs a variant (`variants.load` judged it) or when `REQUIRE_BUILD_STAMP` is off. ArmError, with the script that builds
    the engine again, when it is not."""
    if spec.variant is not None or not REQUIRE_BUILD_STAMP:
        return None
    try:
        return variants.pinned_stamp(spec.engine, getattr(adapter, "server_bin", None) or adapter.exe)
    except variants.VariantError as error:
        raise ArmError("arm %r: %s" % (spec.name, error)) from None


def _vram_in_use(root: str) -> int:
    """The bytes of VRAM in use of the campaign's card; GateError when it cannot be read."""
    try:
        return gate.card(root)["vram_used"]
    except gate.GateError as error:
        raise gate.GateError("cannot read the card: %s" % error) from None


def _wait_for_card(root: str, note) -> None:
    """Return when the card holds under `gate.FREE_VRAM_BYTES`; GateError after CARD_FREE_WAIT_S seconds, or when it cannot be read. The wait is said once."""
    deadline = time.monotonic() + CARD_FREE_WAIT_S
    told = False
    while True:
        used = _vram_in_use(root)
        if used < gate.FREE_VRAM_BYTES:
            return
        if time.monotonic() >= deadline:
            raise gate.GateError("card not free after %g s: %.2f GB of VRAM in use. Another program holds the GPU, so the arm did not run and has no result: let that program end, or stop it by its process group, "
                                 "then go on (`series resume` for a series, else the same job again)" % (CARD_FREE_WAIT_S, used / 1e9))
        if not told:
            note("waiting for the card to be free: %.2f GB of VRAM in use" % (used / 1e9))
            told = True
        time.sleep(CARD_FREE_POLL_S)


def _quiet_sample(root: str) -> dict:
    """One sample of `gate.quiet`, or `{"error": ...}` when the machine cannot be sampled."""
    try:
        return gate.quiet(root, seconds=QUIET_SECONDS)
    except gate.GateError as error:
        return {"error": str(error)}


def _settled_quiet_sample(root: str, name: str, note) -> tuple:
    """(the sample for `quiet_before`, seconds waited) of an arm about to start, whether or not its model was just read through. A sample that is not quiet is
    followed by another until one is quiet, or until SETTLE_S seconds have passed since the first one ended; the last sample is the one recorded, and
    the seconds are from the end of the first to the end of the last (0.0 when the first was quiet). A sample that cannot be taken ends the wait:
    the error is the record. One line says that the arm had to wait and how it ended."""
    first = sample = _quiet_sample(root)
    began = _clock()
    deadline = began + SETTLE_S
    while sample.get("ok") is False and _clock() < deadline:
        sample = _quiet_sample(root)
    waited = _clock() - began
    if sample is not first:
        ended = {True: "quiet again", False: "still not quiet"}.get(sample.get("ok"), "no longer sampled")
        note("arm %s: the machine was not quiet before the start: %s after %.1f s" % (name, ended, waited))
    return sample, round(waited, 2)


def _not_on_the_card(before: int, ready: int) -> str | None:
    """Why the model is not on the campaign's card, None when the card's VRAM rose by MODEL_ON_CARD_MIN_BYTES from `before` (the reading
    before the engine started) to `ready` (the reading when it was ready)."""
    if ready - before >= MODEL_ON_CARD_MIN_BYTES:
        return None
    return ("the model did not load on the campaign's card (%s): its VRAM in use went from %.2f GB to %.2f GB, the model needs at least "
            "%.2f GB (%d GiB) there" % (gate.CARD_DEVICE, before / 1e9, ready / 1e9, MODEL_ON_CARD_MIN_BYTES / 1e9, MODEL_ON_CARD_MIN_BYTES >> 30))


def _memory_sample(root: str):
    """(MemAvailable, swap in use) in bytes, None when /proc/meminfo cannot be read."""
    try:
        memory = gate.meminfo(root)
    except gate.GateError:
        return None
    return memory["mem_available"], memory["swap_used"]


def _vmstat(root: str) -> dict | None:
    """The counters of /proc/vmstat that `gate.vmstat` reads (pages swapped in and out since boot, and the counters of the memory being moved around: `gate.PRESSURE_COUNTERS`), None
    when it cannot be read."""
    try:
        return gate.vmstat(root)
    except gate.GateError:
        return None


# The llama-server flags of a launch that asked for a drafter: a speculative type, or a drafter's own model file.
_DRAFT_MODEL_FLAGS = ("-md", "--model-draft")
DRAFTER_FLAGS = ("--spec-type",) + _DRAFT_MODEL_FLAGS


def _warm_files(entry: dict, argv: list) -> list:
    """The files a llama.cpp launch reads: the registered model's own (every shard of a split one) and the model file of a drafter that the
    command line names (`-md`, `--model-draft`)."""
    files = list((entry.get("descriptor") or {}).get("files") or [entry["path"]])
    return list(dict.fromkeys(files + [value for _, value in _flag_values(argv, _DRAFT_MODEL_FLAGS)]))


def _drafter_active(engine: str, argv: list, requests: list, log_text: str) -> bool | None:
    """Whether the engine drafted, for `arm.json`'s `drafter_active`. A Strata engine says in its own log whether its drafter loaded (`logs.drafter`): True, False
    ("no drafter"), or None when its log says neither; one that loaded and wrote no draft in any timed request, by the counts of them all, did not draft: False. llama.cpp says it in its requests: True when a timed request has draft counts above
    zero (`draft_generated`); False when the command line asked for a drafter (`--spec-type`, `-md`, `--model-draft`), at least one timed
    request was answered and none drafted; None otherwise (no drafter was asked for, or nothing was timed: an arm that never answered did
    not "not draft")."""
    timed = [record for record in requests if record["timed"]]
    counts = [(record.get("engine") or {}).get("draft_generated") for record in timed]
    if logs.family(engine) == "strata":
        loaded = logs.drafter(engine, log_text)
        return False if loaded and counts and all(count == 0 for count in counts) else loaded
    if any((count or 0) > 0 for count in counts):
        return True
    return False if timed and _flag_values(argv, DRAFTER_FLAGS) else None


def _gpu_clients(root: str, pgid: int) -> dict | None:
    """`gate.gpu_clients` of the campaign's card without the engine's group `pgid`; None when the clients cannot be read."""
    try:
        return gate.gpu_clients(root, exclude_pgid=pgid)
    except gate.GateError:
        return None


def _gpu_figures(series: list, since: float, others_ms: float | None, other_kfd: list) -> dict:
    """The `gpu` block of `arm.json`: from the memory guard's samples (`gate.Guard.series`: time, MemAvailable, swap, VRAM, `gpu_sample`) taken at `since`
    (epoch seconds: when the engine was ready) or later, the median of the shader clock, of the memory clock and of the power, the highest junction
    temperature, `others_ms`, the GPU time of the card's other clients of DRM in the same time, and `other_kfd`, the processes that held the card through
    ROCm without being the engine, `[pid, name]` in order of pid (`gate.Guard.other_kfd`, from every sample of the whole arm, the load of the engine included). A figure
    no sample gave is None."""
    samples = [row[4] for row in series if row[0] >= since]

    def values(key: str) -> list:
        return [sample[key] for sample in samples if sample.get(key) is not None]

    def median(key: str):
        return stats.median(values(key)) if values(key) else None

    return {"sclk_mhz_median": median("sclk_mhz"), "mclk_mhz_median": median("mclk_mhz"),
            "junction_c_max": max(values("junction_c")) if values("junction_c") else None, "power_w_median": median("power_w"), "others_ms": others_ms,
            "other_kfd": other_kfd}


def _request_at(spans: list, moment: float) -> int | None:
    """The number of the request that was running at `moment` (epoch seconds), from the `(number, sent, ended)` of each request of the arm; None between two of them."""
    return next((number for number, sent, ended in spans if sent <= moment <= ended), None)


def made_elsewhere(memory: dict) -> int:
    """How much of what an engine asked of the card was made in the PC's memory, in bytes, by a sample or by the `engine_memory` of an arm: what is not on the card without what the driver took off it and brings back by
    itself (`evicted`). A Vulkan buffer that finds no place on the card is made there, stays there and does not count as evicted. Of a ROCm engine only the second is ever off the card, because an allocation of it that finds
    no place fails: the driver stops the engine for some 0.1 s, which is a pause of a request (`seriesresult.paused`) and no place of its memory."""
    return memory["short"] - memory["evicted"]


def _memory_figures(samples: list, spans: list) -> dict | None:
    """The `engine_memory` block of `arm.json`, from the guard's samples of where the memory is that the engine asked of the card (`gate.Guard.engine_memory`): the figures of the one with the most of it made elsewhere
    (`made_elsewhere`), then with the most of it elsewhere, the earliest when two are alike, with the request that ran then (`request`, by `spans`), the number of samples and that of the samples with more than `hardware.ELSEWHERE_BYTES` elsewhere (`samples_off`). None when the driver said nothing."""
    if not samples:
        return None
    moment, worst = max(samples, key=lambda sample: (made_elsewhere(sample[1]), sample[1]["short"]))
    return {**worst, "request": _request_at(spans, moment), "samples": len(samples), "samples_off": sum(held["short"] > hardware.ELSEWHERE_BYTES for _, held in samples)}


def off_card(memory: dict | None) -> str | None:
    """What the job log says of an arm's `engine_memory` when a part of what the engine asked of the card was in the PC's memory, None when no more than `hardware.ELSEWHERE_BYTES` was or nothing is known."""
    if memory is None or memory["short"] <= hardware.ELSEWHERE_BYTES:
        return None
    return "%d MiB of the %d MiB that the engine asked of the card were in the PC's memory, with %s MiB of the card free (%d of %d samples)" % (
        memory["short"] >> 20, memory["requested"] >> 20, "?" if memory["free"] is None else memory["free"] >> 20, memory["samples_off"], memory["samples"])


def card_had_room(memory: dict) -> bool:
    """Whether the card had as much free as an arm had elsewhere (its `engine_memory`), at that moment: the engine allocated when the driver had not given back yet what was freed, and the arm was slowed by that and not by
    its start. False for a card that was full, whose start needs more than it has, and for one that did not say what was free."""
    return memory["free"] is not None and memory["free"] >= memory["short"]


def off_with_room(memory: dict | None) -> bool:
    """Whether an arm (its `engine_memory`) had a part made in the PC's memory (`made_elsewhere`, more than `hardware.ELSEWHERE_BYTES`) by a card that had room for it: its speed is of that moment and not of its start."""
    return bool(memory) and memory["short"] > hardware.ELSEWHERE_BYTES and card_had_room(memory) and made_elsewhere(memory) > hardware.ELSEWHERE_BYTES


def _cpu_figures(samples: list, since: float, spans: list) -> dict | None:
    """The `cpu_others` block of `arm.json`: from the memory guard's samples of the CPU that other programs than the engine and overgear used (`gate.Guard.others_cpu`: the time of the sample before and of this
    one, the cores of the programs that may run where the engine runs, the busiest of them, its pid, name and cores, and the cores of the programs that are kept off half of the engine's CPUs) taken at `since`
    (epoch seconds: when the engine was ready) or later: the highest use of any sample (`cores_max`), the busiest program of that sample (`process`: `[pid, name]`, and `process_cores`), the first and the last
    of the requests that ran between that sample and the one before, which is the time that its figure is of (`requests`, by `spans`; None when none did), the most that the confined programs used in any
    sample (`confined_max`) and the number of samples. `burst` judges it. None when no sample was taken."""
    rows = [row for row in samples if row[1] >= since]
    if not rows:
        return None
    before, taken, cores, pid, name, process_cores, _ = max(rows, key=lambda row: row[2])
    met = [number for number, sent, ended in spans if sent <= taken and ended >= before]
    return {"cores_max": round(cores, 2), "process": [pid, name] if pid is not None else None, "process_cores": round(process_cores, 2), "requests": [met[0], met[-1]] if met else None,
            "confined_max": round(max(row[6] for row in rows), 2), "samples": len(rows)}


def burst(cpu_others: dict | None, limit: float) -> str | None:
    """Why other programs disturbed an arm while it ran, None when they did not: they used more than `limit` cores (the rule `verdict.max_others_cores`) between two samples of the guard, by the arm's
    `cpu_others`. The programs that are kept off half of the engine's CPUs are not among them: the machine's queue runs the heavy jobs of others so while an arm runs, and `confined_max` says what they used.
    An arm that has no `requests` ran before the two were told apart so: its figure is of all of them, on 2026-12-19 of the engine too, and it is read as it was judged then: not at all."""
    if not cpu_others or "requests" not in cpu_others or cpu_others["cores_max"] <= limit:
        return None
    first, last = cpu_others["requests"] or (None, None)
    during = "" if first is None else ", during request %d" % first if first == last else ", during requests %d-%d" % (first, last)
    busiest = ", the busiest %s with %.1f" % (cpu_others["process"][1], cpu_others["process_cores"]) if cpu_others["process"] else ""
    return "other programs used %.1f CPU cores while the arm ran%s%s (limit %g)" % (cpu_others["cores_max"], during, busiest, limit)


@dataclass
class _Plan:
    """What `_plan_launch` decided: the launcher's App of the arm (`arm_app`), the registered model, the engine's adapter, the options it starts with, the
    launch the adapter made for them and the final command line, environment and port."""
    app: object
    entry: dict
    adapter: object
    chosen: dict
    launch: object
    port: int
    argv: list
    env: dict
    env_set: dict
    build_stamp: dict | None = None  # the launcher's own build, as its script stamped it, for an arm that names no variant
    makes_room: bool = False  # the card has room for the arm only once what other programs do not use was moved off it (`_plan_with_room` does that)


def _plan_launch(spec: ArmSpec, arm_dir: str, config: dict, root: str, invariants: dict | None, memory: bool | str = True, measured: dict | None = None, moved: bool | None = None) -> _Plan:
    """Steps 1 and 2 of the arm: the launch as the launcher makes it from the configuration with the arm's `config_patch` (its files
    and logs under the arm's directory), `extra_argv` and `env` on top, what the arm adds checked (`check_additions`), and the
    invariants. Nothing is started. `memory` false leaves out what the memory left now says against the arm (`CARD`: what the RAM says), and `measured` is what its row counts the memory with (`check_arm`). What other programs hold
    of the card counts as the launcher counts it: what they do not use can be moved (`hardware.with_movable`), unless `moved` says that it was tried (`httpd.App.decision_hardware`)."""
    app = arm_app(config, spec, os.path.join(arm_dir, "state"))
    reading = hardware.with_holders(hardware.probe(root, rocm_path=config["rocm_path"]), config["gpu"], root)
    reading = hardware.with_movable(reading, config["gpu"], root) if moved is None else {**reading, "gpus": [{**gpu, "moved": moved} for gpu in reading["gpus"]]}
    entry, adapter, chosen, makes_room = _choose(app, spec, reading, memory, measured)
    port = free_port(adapter.port_base)
    try:
        launch = adapter.build_launch(entry, chosen, port)
    except OSError as error:
        raise ArmError("cannot build the launch of %s: %s" % (spec.engine, error)) from None
    check_additions(spec, {**_run_config_env(launch.files), **launch.env_set}, kv_type_of(adapter, entry["descriptor"]))
    argv = list(launch.argv) + list(spec.extra_argv)
    env, env_set = dict(launch.env), dict(launch.env_set)
    for key, value in spec.env.items():
        env_set[key] = value
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    if logs.family(spec.engine) == "llama" and llama_config_files(env):
        raise ArmError("llama.cpp would read %s before the command line: its keys that the launch does not set apply to every arm and to the launcher's own engine, and no "
                       "table of refused flags sees them; move the file away" % ", ".join(llama_config_files(env)))
    for path in launch.files:
        if os.path.commonpath([os.path.abspath(path), os.path.abspath(arm_dir)]) != os.path.abspath(arm_dir):
            raise ArmError("the launch of %s writes %s, outside the arm's directory %s" % (spec.engine, path, arm_dir))
    if invariants is not None:
        check_invariants(argv, chosen, entry["path"], invariants, _run_config_args(launch.files))
    return _Plan(app, entry, adapter, chosen, launch, port, argv, env, env_set, _check_pinned_build(spec, adapter), makes_room)


def _plan_with_room(spec: ArmSpec, arm_dir: str, config: dict, root: str, note, *judged) -> tuple:
    """(the `_Plan` of an arm about to run, what was done for its room: None or what `cardroom.Room.make` says). An arm that has the room it needs only without what other programs hold of the card and do not use has that
    moved to the PC's memory first, as the launcher does for a start (`httpd.App.start_engine`), once the engine before it has left the card, and is planned again on what the card then has: the errors are
    `_plan_launch`'s. GateError when the card does not become free, and with the launcher's sentence when it does not answer."""
    plan = _plan_launch(spec, arm_dir, config, root, *judged)
    if not plan.makes_room:
        return plan, None
    shutil.rmtree(os.path.join(arm_dir, "state"), ignore_errors=True)  # what an adapter may write while it plans, which the second plan writes again and a refusal must not leave (`run_arm`)
    _wait_for_card(root, note)
    try:
        made = cardroom.Room(root).make((hardware.select_gpu(hardware.probe(root, rocm_path=config["rocm_path"]), config["gpu"]) or {}).get("pci"))
    except cardroom.Stuck as error:
        raise gate.GateError(CARD_STUCK) from error
    if made:
        note("arm %s: room on the card: %d MiB in use before, %d after, in %.1f s (%s)" % (spec.name, made["before_mib"], made["after_mib"], made["seconds"], made["ended"]))
    return _plan_launch(spec, arm_dir, config, root, *judged, moved=bool(made and made["done"])), made


def plan_launch(spec: ArmSpec, arm_dir: str, config: dict, root: str, invariants: dict | None, memory: bool | str = True) -> dict:
    """The launch of the arm `spec` as `run_arm` would make it, with nothing started and nothing written: `{"argv", "env", "env_set", "files", "entry"}`.
    `argv` is the engine's command line (the adapter's, then the engine's `extra_args` of the config and `config_patch`, then the arm's
    `extra_argv`; the K/V type of a `config_patch` is already in it), `env` the whole environment of the process, `env_set` the variables the
    launch sets over the caller's (a value `None` removes one), `files` the files the launch would write, `{path: text}` (a Strata engine's run config, which holds the engine's own arguments and variables: `run_configs` reads them), `entry` the
    registered model. The same refusals as `run_arm`'s setup: EngineBroken, ArmError,
    InvariantError (`invariants` is `stato.json["invariants"]`, or None for no check); with `memory` false, what the memory left now says against the
    arm is not refused (a caller that judged it already, as `phases.check_arms` does, plans the launch of an arm while the launcher's engine holds the
    card). The numerical checks read an arm's flags from here."""
    planned = _plan_launch(spec, arm_dir, config, root, invariants, memory)
    return {"argv": planned.argv, "env": planned.env, "env_set": planned.env_set, "files": dict(planned.launch.files), "entry": planned.entry}


def weight_types(spec: ArmSpec, config: dict, root: str) -> set[str] | None:
    """The types of weights that the engine of the arm `spec` computes on, in small letters as llama.cpp writes them: those of the tensors of every GGUF file that its command line or its variables name (the model with
    all its shards, its drafter, the projector of the pictures), and those that a word of the command line is (the K/V cache's: `-ctk q4_0`). The launch is planned, not made. None when a file holds a type that
    `firemine.gguf` does not know, or no file is named: nothing can be said then of what the engine does not run. `plan_launch`'s refusals, an OSError and a GgufError are the caller's."""
    with tempfile.TemporaryDirectory() as directory:
        planned = plan_launch(spec, os.path.join(directory, spec.name), config, root, None, memory=False)
    said = [str(value) for value in [*planned["argv"], *planned["env_set"].values()] if value is not None]
    words = {text.partition("=")[2] if text.startswith("-") and "=" in text else text for text in said}  # `--mmproj=<file>` too
    ids = {tensor.type_id for path in words if path.endswith(".gguf") for tensor in gguf.open_model(path).tensors.values()}
    if not ids or not ids <= gguf.GGML_TYPES.keys():
        return None
    names = {name.lower() for name, *_ in gguf.GGML_TYPES.values()}
    return {gguf.GGML_TYPES[type_id][0].lower() for type_id in ids} | (words & names)


def _new_result(spec: ArmSpec, options: dict, argv: list, env_set: dict, binary_sha256: str | None, invariants_checked: bool,
                server_sha256: str | None = None) -> dict:
    """The `arm.json` of an arm before anything happened to it: the keys `run_arm` documents, empty."""
    counted = logs.counts_kfd_pauses(spec.engine)  # False: its log has no such line
    return {"name": spec.name, "engine": spec.engine, "model_id": spec.model_id, "options": options, "sampled": spec.sampled,
            "config_patch": spec.config_patch, "variant": spec.variant, "argv": argv, "env_set": env_set, "binary_sha256": binary_sha256,
            "server_sha256": server_sha256, "build_stamp": None, "model_disk": None, "engine_argv": None, "engine_env": None, "earlier_attempt": None,
            "started": None, "pgid": None, "ready_s": None, "vram_before": None, "card_holders": None, "card_room": None, "vram_ready": None, "vram_peak": None, "vram_peak_request": None, "gtt_ready": None, "engine_memory": None, "engine_context": None, "engine_files": None,
            "mem_available_min": None, "swap_growth": None, "swap_in_mib": None, "kfd_pauses": {"count": 0, "total_ms": 0} if counted else None,
            "kfd_between": {"count": 0, "total_ms": 0} if counted else None, "guard": None, "quiet_before": None,
            "memory_start": None, "vmstat_delta": None, "machine_state": None, "thinking": None,
            "warm_s": None, "settle_s": None, "gpu": None, "cpu_others": None, "drafter_active": None, "drafter_lines": [], "requantized": None, "invariants_checked": invariants_checked, "probe": None,
            "requests": [], "stopped": None, "summary": {}, "failed": None, "log_tail": []}


REFUSED_PREFIX = "refused before the engine started: "
# What follows it in the record of an arm that its series did not run, because no comparison of it could be judged any more (`series.no_word_left`).
NOT_RUN = "not run: "

# What `result["failed"]` says of an engine that never got to answer: it exited before it was ready (`_gone`), or it was not ready in time. Two arms in a row that fail so, on a
# card that took the first one's model, suggest a hung GPU and not a bad arm (`engine_start_failed`).
_NEVER_READY = re.compile(r"engine exited .* before it was ready|not ready after |port \d+ answers, but ")


def engine_start_failed(failed: str | None) -> bool:
    """Whether the `failed` of an arm says that its engine never became ready: it exited before it was (`engine exited ... before it was ready`), it was not ready in time
    (`not ready after N s`) or another process answered on its port. A refusal before the start, a memory guard stop, an engine that died during a request and a failed request are
    not: their engine started."""
    return bool(failed) and _NEVER_READY.match(failed) is not None


def not_run(failed: str | None) -> bool:
    """Whether the `failed` of an arm says that its series did not run it (`NOT_RUN`): the arm at fault is another."""
    return bool(failed) and failed.startswith(REFUSED_PREFIX + NOT_RUN)


def guard_stopped(failed: str | None) -> bool:
    """Whether the `failed` of an arm says that the memory guard ended its engine: the machine had no memory left for it, which is no fault of the card."""
    return bool(failed) and failed.startswith(GUARD_STOPPED)


def repeats_itself(failed: str | None) -> bool:
    """Whether the `failed` of an arm says that the model repeats itself without end (`answers.endless`): the engine started and answered everything, so no start and no request failed. What is at
    fault, the engine, the file or a card that went bad, it does not say."""
    return bool(failed) and failed.startswith(answers.ENDLESS)


def _card_before(root: str) -> dict:
    """What the card holds before an arm's engine starts: `vram_before` and `card_holders` of `arm.json`. GateError when it cannot be read."""
    return {"vram_before": _vram_in_use(root), "card_holders": gate.card_holders(root)}


def write_refused(spec: ArmSpec, out_dir: str, why: str, note=print, root: str | None = None) -> dict:
    """Write the `arm.json` of an arm that `run_arm` refused (ArmError, not InvariantError) when its launch was planned inside a hold, or that
    its series does not run (`why` is then NOT_RUN and the reason), and return it: `failed` is REFUSED_PREFIX and `why`, `options` the options
    the arm asked for (the matrix's row was not made), everything else empty, as for an arm that never got to start, but what the card held (`_card_before`) with the `root` of an arm that was
    refused now: that may be why. A resume does not run this one again, because it has its result. ArmError when the arm has a result already: a result is never written over."""
    arm_dir = os.path.abspath(os.path.join(out_dir, spec.name))
    result_path = os.path.join(arm_dir, "arm.json")
    if os.path.exists(result_path):
        raise ArmError("arm %r already has a result (%s): a result is never run over" % (spec.name, result_path))
    os.makedirs(arm_dir, exist_ok=True)
    result = _new_result(spec, spec.options, [], {}, None, False)
    result["failed"] = REFUSED_PREFIX + why
    if root is not None:
        try:
            result.update(_card_before(root))
        except gate.GateError:
            pass  # a card that cannot be read is what `why` says
    fsio.write_json(result_path, result)
    note("arm %s: FAILED: %s" % (spec.name, result["failed"]))
    return result


def run_arm(spec: ArmSpec, out_dir: str, rules: dict, config: dict, root: str = "/", note=print, invariants: dict | None = None,
            on_start=None, session=None, memory: bool | str = True, stop: Callable[[list], str | None] | None = None, measured: dict | None = None) -> dict:
    """Run one arm and return its `arm.json` (also written to `<out_dir>/<spec.name>/arm.json`).

    `rules` is the series' frozen RULES.json (runs, warmup, w4_runs, guard, ready_timeout_s, request_stall_s), `config` the launcher's
    configuration (`firemine.config.load`), `root` the root of the sysfs and procfs the gates read ("/" on the machine),
    `note` where progress lines go. `invariants` is the campaign's `stato.json["invariants"]`: given, the arm is checked
    against it before it starts (`check_invariants`); a campaign passes it for every arm. `on_start(pgid, start_ticks)`, when
    given, is called as soon as the engine has started, before the wait for it to be ready: the engine's process group id and the
    start time of its leader (`gate.start_ticks`), which are enough to stop it later (`gate.stop_leftover`) when this process is
    killed before it can. `arm.json` is written only when the arm ends, so this is the only record of a running engine; if the
    callback raises, the engine is stopped and the exception goes on. `session(ask)`, when given, replaces the workloads (`spec.workloads` is not
    read): once the engine is ready and on the card it is called with `ask(prompt, max_tokens)`, which sends one greedy chat request, not streamed,
    with the thinking off as the arm's own requests are, and returns the answer's JSON; a session that raises (an error of `ask`, a `ValueError`
    of its own) fails the arm with `session failed: <the error>`, or with the engine's exit when the engine died, and the arm's `requests` stay empty. With `memory` false what
    the memory left now says against the arm (`row_findings`) does not refuse it, and with `CARD` what the RAM left says does not: a series judges the RAM for the first arm of a run only (`series._RamGate`). `measured`, {engine: figures}, is
    what the arm's row counts the memory with, in the place of what the registry has measured of the model (`check_arm`): the starts that measure a model give it (`memfit`).
    `stop(records)`, when given, is asked after each request that did not fail the arm, with the records of all those sent so far (`requests` below): None goes on, and a sentence
    ends the requests there. It says why, is the arm's `stopped`, and is no failure. An exploration gives it (`explore.far_worse`) and a series never does: its arms are compared request by request.

    Keys of the result: name, engine, model_id, options (the options the engine was started with), sampled, config_patch (the arm's
    patch of the launcher's configuration, or None), variant (the id of the variant the arm ran, or None for the pinned engine), argv (the command line of
    the process the arm started: for a Strata engine upstream's Python server), env_set, binary_sha256 (`variants.identity` of the engine started: for
    llama.cpp, of the whole directory of its server), server_sha256 (for a Strata engine, of the Python files of the server it ran: `server_sha256`; None
    for llama.cpp), model_disk (the model of the disk that holds the model's file, `conditions.disk_of`; None when it is on no disk of its own), engine_argv (what the engine itself got: for llama.cpp `argv`, for a Strata engine the `engine started:` line of its log, which has what
    the server rewrote and added; None when it wrote none), engine_env (the variables of `ENGINE_ENV_PREFIXES` in the engine's own process, read when it was
    ready; None when that could not be), earlier_attempt (None, or the directory `killed-<n>` into which what an earlier, killed attempt of the arm left
    here was moved before this one started), started, pgid, ready_s,
    engine_memory (None for an arm that was never ready and where the driver does not say it, else `_memory_figures`: `{"requested", "vram", "gtt", "evicted", "short", "free", "request", "samples", "samples_off"}`, the VRAM that
    the engine asked for, where it was and what the card had free, in bytes, at the sample of the guard from ready to the end with the most of it made off the card),
    vram_before, card_holders (the programs that held the card then, `hardware.card_holders`), card_room (None, or what was done before the arm was planned to have what other programs did not use moved off the card,
    `cardroom.Room.make`: `{"done", "before_mib", "after_mib", "seconds", "ended"}`), vram_ready, gtt_ready, mem_available_min, swap_growth (bytes: the most the swap in use grew; idle pages moved to swap count, the guard
    does not stop on it), swap_in_mib (MiB the kernel read back from swap, `pswpin` of /proc/vmstat from before the start to the end of the requests;
    None when the counter cannot be read), kfd_pauses ({"count", "total_ms"} of the pauses of the graphics driver that the engine's log says slowed a request,
    whole log; None for an engine whose log parser does not count them, `logs.counts_kfd_pauses`), kfd_between (the same for the pauses between requests),
    memory_start ({"mem_available", "swap_used"} in bytes when the engine was about to start), vmstat_delta (the growth of each counter of `gate.vmstat` from before the
    start to the end of the requests, in the kernel's own units: `pswpin` and `pswpout` pages swapped in and out, and the counters of the memory being moved around,
    `gate.PRESSURE_COUNTERS`; None when /proc/vmstat cannot be read), machine_state (`gate.machine_state`, taken before the engine starts: the kernel, the power profile and
    the other settings that make one night's machine another's; a verdict compares it), guard (None, or what stopped the engine: "mem_available" or
    "swap_in"), quiet_before (`gate.quiet`: including the card's busy share and the others' GPU time in the sample; the last of the samples taken until the
    machine was quiet or `SETTLE_S` had passed), warm_s (seconds the model's files were read through before the
    start, `gate.warm_model_cache`, or None when the launch dropped the cache instead or the engine is not llama.cpp), settle_s (seconds waited
    for the machine to be quiet before the start, from the end of the first sample to the end of the last one: 0.0 when the first was quiet), gpu (None for
    an arm that was never ready, else `{"sclk_mhz_median", "mclk_mhz_median", "junction_c_max", "power_w_median", "others_ms", "other_kfd"}`: the guard's
    samples from ready to the end, the GPU time in ms of the card's other clients of DRM, the engine's group and session left out, in the same time, and the processes
    that held the card through ROCm without being the engine, `[pid, name]` for each in order of pid, [] for none, from every sample of the guard from the start of the
    engine; None for a figure that could not be read), cpu_others (None for an arm that was never ready or had no sample, else `_cpu_figures`: `{"cores_max", "process", "process_cores",
    "requests", "confined_max", "samples"}`, the most CPU that programs other than the engine's group and overgear itself used between two samples of the guard from ready to the end, the busiest of them and the
    requests that ran in that time, and beside it what the programs that are kept off half of the engine's CPUs used: more than the rule `verdict.max_others_cores` is a disturbance, `burst`),
    drafter_active (True, False or None: whether the engine drafted; `_drafter_active`),
    drafter_lines (the lines in which a Strata engine says that its drafter started or has none: `logs.drafter_lines`), requantized (None, or `{"tensors", "from", "to"}`: the tensors a Strata
    engine says it serves in another type than the file holds, `logs.requantized`; strata-q4 serves a file's BF16 matrices as Q8_0), invariants_checked, probe (None, or
    `{"requests": 6, "file": "probe.json"}` for an arm with the exactness probe whose six answers were saved), requests (one record per request, the probe's
    not among them: workload, prompt_sha,
    timed, draft, effort (only of a request of the brain's workload: the word of the model's chat template that it asked for an effort with, None for a template that lists none),
    decode_tok_s, decode_source ("stream"; "engine" for a request of the brain's workload `cc`, whose speed is the engine's own figure and never
    the stream's; None when no speed could be made, which for a `cc` request is that the engine's log gave no figure that is the request's), ttft_ms,
    completion_tokens, usage (`{"prompt_tokens", "cached_tokens"}`, what the server said of the prompt in its last chunk, `cached_tokens` None when it did not say what it reused; None
    when it sent no usage), repeat (`answers.repeat_of`: `{"pieces", "share"}`, how long the text of the answer was and how much of it had already stood in it: never the text),
    mark (`answers.mark_of`: the mark of the chat template that stands at the end of the answer, which the engine should have taken away; None for an answer that ends with its words),
    read (`read_of`: `{"tokens", "seconds", "tok_s", "source"}`, the prompt tokens the server read over the wait for the first token, by the client's clock, for a
    request that read `COLD_READ_TOKENS` or more; None for a hit of the prompt cache, a repeat of a prompt whose reuse the server did not say, and a request with no usage), engine = `logs.parse` of what the engine logged meanwhile, with the draft counts that a Strata server says where its log has none (`request_drafts`), log_spans = where in the engine's log files that was: file (from the
    arm's directory) -> [first byte, byte after the last], kfd_evicted_ms = how long the driver kept the engine's queues evicted from each GPU during the request, from
    the kernel's own counter (`gate.kfd_evicted_ms`), {GPU: ms}, None when the engine has no such counter: llama.cpp's HIP engine prints no pause line and has this one,
    kernel_ms = `{"busiest", "all"}`, the milliseconds that the engine's threads spent in the kernel from the first token to the end of the answer, the most of one thread and the sum (`gate.threads_kernel_ms`),
    None when they could not be read),
    stopped (None, or what `stop` said when it ended the requests: `requests` and `summary` then lack what was not sent), summary (workload -> `stats.describe` of the timed decode speeds),
    failed (None, or why the arm is no measurement: it did not finish, or it did and the model repeats itself without end, `answers.endless`) and log_tail (the last lines of the engine's log).

    Raises ArmError when the arm cannot be set up, InvariantError when it would break an invariant and `gate.GateError` when the card does not become free or cannot be read; all before the engine starts,
    with no `arm.json`. So is EngineBroken, a `gate.GateError`, for an engine that lost a part to an update of the system; it is raised after the start too, when the engine never became ready and has lost one since
    the launch was planned (the read of a large model takes minutes). What that start wrote is moved aside when the arm runs again.

    While it runs the programs that the user opened are kept on one half of the processors (`confine.confined`).
    """
    with confine.confined(note, root):
        return _run_arm(spec, out_dir, rules, config, root, note, invariants, on_start, session, memory, stop, measured)


def _run_arm(spec: ArmSpec, out_dir: str, rules: dict, config: dict, root: str, note, invariants: dict | None, on_start, session, memory: bool | str, stop: Callable[[list], str | None] | None,
             measured: dict | None) -> dict:
    """`run_arm`, with the user's programs out of the way."""
    check_spec(spec)
    arm_dir = os.path.abspath(os.path.join(out_dir, spec.name))  # absolute: the engine runs in another directory
    result_path = os.path.join(arm_dir, "arm.json")
    if os.path.exists(result_path):
        raise ArmError("arm %r already has a result (%s): a result is never run over" % (spec.name, result_path))
    os.makedirs(arm_dir, exist_ok=True)
    earlier = set_aside_killed_attempt(arm_dir)  # before the launch is planned: an adapter may write into the directory while it does
    if earlier:
        note("arm %s: an earlier attempt that was killed had left its files here: moved to %s" % (spec.name, os.path.basename(earlier)))
    planned = []
    if session is None:
        try:
            planned = workloads.plan_requests(spec.workloads, rules["runs"], rules["warmup"], rules["w4_runs"])
        except ValueError as error:
            raise ArmError("workloads: %s" % error) from None
    probe = [request for request in planned if workloads.is_probe(request)]  # planned first: the first requests the engine receives
    requests = [request for request in planned if not workloads.is_probe(request)]

    plan, room = _plan_with_room(spec, arm_dir, config, root, note, invariants, memory, measured)
    launch, argv, port = plan.launch, plan.argv, plan.port
    adapter, chosen = plan.adapter, plan.chosen

    result = _new_result(spec, chosen, argv, plan.env_set, _binary_sha256(adapter), invariants is not None, server_sha256(adapter))
    result["build_stamp"] = plan.build_stamp
    result["model_disk"] = conditions.disk_of(plan.entry["path"], root)
    result["card_room"] = room
    result["earlier_attempt"] = os.path.basename(earlier) if earlier else None
    result["engine_files"] = engine_files(spec.engine, launch.files)
    result["thinking"] = (thinking_record if logs.family(spec.engine) == "llama" else strata_thinking_record)(plan.entry["path"], planned)
    if result["thinking"]["ran_with_thinking"]:
        note("arm %s: the chat template of the model has no switch for thinking: %s ask for it off, and run with it ON (their requests carry no chat_template_kwargs)"
             % (spec.name, ", ".join(result["thinking"]["asked_off"])))

    def finish(failed: str | None) -> dict:
        result["failed"] = failed
        fsio.write_json(result_path, result)
        note("arm %s: %s" % (spec.name, "FAILED: %s" % failed if failed else "done"))
        return result

    # 3. a free card, a quiet machine, a cold model
    try:
        while True:
            _wait_for_card(root, note)
            if not launch.drop_cache and logs.family(spec.engine) == "llama":  # llama.cpp reads the tensors it keeps on the CPU from the file as it decodes
                warm = _warm_files(plan.entry, argv)
                result["warm_s"] = round(gate.warm_model_cache(warm), 2)
                note("arm %s: model cache warmed: %d files read in %.1f s" % (spec.name, len(warm), result["warm_s"]))
            result["quiet_before"], result["settle_s"] = _settled_quiet_sample(root, spec.name, note)
            result["machine_state"] = gate.machine_state(root)
            if result["quiet_before"].get("ok") is False:
                note("arm %s: the machine is not quiet: %s" % (spec.name, json.dumps(result["quiet_before"])))
            if launch.drop_cache:
                note("arm %s: page cache of %d files dropped" % (spec.name, gate.drop_model_cache(launch.drop_cache)))
            result.update(_card_before(root))
            if result["vram_before"] < gate.FREE_VRAM_BYTES:
                break
            # the read of a large model takes minutes and the wait for a quiet machine up to one: time enough for another program to take a card that was free
            note("arm %s: another program took the card while the arm got ready (%.2f GB of VRAM in use): the arm waits for it and gets ready again" % (spec.name, result["vram_before"] / 1e9))
    except gate.GateError:
        # An adapter may write while the launch is planned (strata-inkling's tokenizer), all of it under `state/`, and what an earlier attempt had there was moved aside above. Left here it would read as what a
        # killed attempt wrote.
        shutil.rmtree(os.path.join(arm_dir, "state"), ignore_errors=True)
        raise
    baseline = _memory_sample(root)
    memory = [baseline] if baseline else []
    if baseline:
        result["memory_start"] = {"mem_available": baseline[0], "swap_used": baseline[1]}
    vmstat_before = _vmstat(root)

    # 4. the engine
    for path, text in launch.files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(text)
    for path in _own_log_paths(launch.files):
        os.makedirs(os.path.dirname(path), exist_ok=True)  # upstream's server opens it at start and fails without its folder, as the supervisor knows
    engine_log = os.path.join(arm_dir, "engine.log")
    reader = _EngineLogs([engine_log] + _own_log_paths(launch.files), arm_dir)
    result["started"] = datetime.now().astimezone().isoformat(timespec="seconds")
    note("arm %s: starting %s on port %d: %s" % (spec.name, spec.engine, port, " ".join(argv)))
    started = time.monotonic()
    with open(engine_log, "wb") as log:
        try:
            proc = subprocess.Popen(argv, env=plan.env, cwd=launch.cwd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True)
        except OSError as error:
            _refuse_broken(plan.app, spec)
            return finish("cannot start %s: %s" % (argv[0], error.strerror or error))
    result["pgid"] = proc.pid
    limits = rules["guard"]
    guard = gate.Guard(proc.pid, root, mem_min_gib=limits["mem_available_min_gib"], swap_in_max_mib_s=limits["swap_in_max_mib_s"],
                       swap_in_window_s=limits["swap_in_window_s"], swap_in_mem_gib=limits["swap_in_mem_gib"], period_s=GUARD_PERIOD_S, log=note,
                       drop_files=launch.drop_cache)
    guard.start()
    failed = None
    ready_at = others_before = others_after = vmstat_after = engine_pid = None
    spans: list = []  # (the number of the request in the job log, when it was sent, when its answer ended) of each request: where the VRAM peak and the busiest seconds of the other programs were
    try:
        ticks = gate.start_ticks(proc.pid)  # of the real process: the machine's /proc, not `root`
        if on_start is not None and ticks is not None:  # None: the engine is already gone, and there is nothing to leave behind
            on_start(proc.pid, ticks)
        # 5. ready, then 6. the requests
        deadline = started + rules["ready_timeout_s"]
        while True:
            failed = _gone(proc, guard, "before it was ready")
            if failed:
                break
            if adapter.is_ready(port):
                foreign = foreign_listener(port, proc.pid)  # `adapter.is_ready` asks a port and cannot tell whose answer it hears
                if foreign:
                    failed = "port %d answers, but %s holds it, not the engine this arm started" % (port, foreign)
                    break
                guard.loaded()
                result["ready_s"] = round(time.monotonic() - started, 2)
                ready_at, others_before = time.time(), _gpu_clients(root, proc.pid)  # the card's clients other than the engine's own, from here
                break
            if time.monotonic() >= deadline:
                failed = "not ready after %g s" % rules["ready_timeout_s"]
                break
            time.sleep(READY_POLL_S)
        if not failed:
            note("arm %s: ready in %.1f s%s" % (spec.name, result["ready_s"], "; page cache of its files dropped at %d samples while it started"
                                                % guard.drops if guard.drops else ""))
            try:
                card = gate.card(root)
                result["vram_ready"], result["gtt_ready"] = card["vram_used"], card["gtt_used"]
            except gate.GateError as error:
                failed = "cannot confirm that the model loaded on the campaign's card (%s): %s" % (gate.CARD_DEVICE, error)
            else:
                failed = _not_on_the_card(result["vram_before"], result["vram_ready"])
        if not failed:
            memory.append(_memory_sample(root))
            context_problem = _record_context(spec, port, chosen, result, note)  # before the start-up lines are read: what the engine logs of this question is no request's
            started_lines = reader.read_new()  # the start-up lines belong to no request
            engine_pid = engine_process(adapter, proc.pid)
            failed = _record_start(spec, engine_pid, started_lines, launch, invariants, result, note) or context_problem
        if not failed:
            failed = _run_probe(spec, probe, arm_dir, port, proc, guard, reader, result, memory, root, note) if probe else None
            failed = failed or _run_requests(spec, requests, port, proc, guard, reader, result, memory, root, note, engine_pid, rules["request_stall_s"], spans, stop)
            failed = failed or (_run_session(spec, session, port, proc, guard, reader, memory, root, note) if session is not None else None)
    finally:
        vmstat_after = _vmstat(root)
        if others_before is not None:
            others_after = _gpu_clients(root, proc.pid)
            guard.sample_engine_memory()
        guard.stop()
        stop_group(proc, KILL_GRACE_S)
        guard.join(5)
    if failed and ready_at is None:  # it never became ready: the fault of the arm, or of an update of the system that ended while the arm got ready
        _refuse_broken(plan.app, spec)
    if failed is None and guard.tripped:
        failed = "%s (%s)" % (GUARD_STOPPED, guard.tripped)
    if failed is None:
        failed = answers.endless(result["requests"])

    # 7. the engine is stopped; what was seen
    result["guard"] = guard.tripped
    samples = [sample for sample in memory if sample] + [(row[1], row[2]) for row in guard.series]
    if samples:
        result["mem_available_min"] = min(available for available, _ in samples)
        result["swap_growth"] = max(swap for _, swap in samples) - (baseline[1] if baseline else samples[0][1])
    if vmstat_before is not None and vmstat_after is not None:
        result["vmstat_delta"] = {name: max(0, vmstat_after[name] - value) for name, value in vmstat_before.items() if name in vmstat_after}
        result["swap_in_mib"] = round(result["vmstat_delta"]["pswpin"] * gate.PAGE_BYTES / gate.MIB, 1)
    if ready_at is not None:
        peak = guard.vram_peak(ready_at)  # HIP grows after the first request (the compute buffers of a long prompt): the VRAM at ready is not the most the arm needed
        if peak is not None:
            result["vram_peak"] = peak[0]
            result["vram_peak_request"] = _request_at(spans, peak[1])
        result["engine_memory"] = _memory_figures(guard.engine_memory, spans)
        away = off_card(result["engine_memory"])
        if away:
            note("arm %s: NOT ON THE CARD: %s" % (spec.name, away))
        others = None if others_before is None or others_after is None else gate.gpu_others_ms(others_before, others_after)
        other_kfd = sorted([pid, name] for pid, name in guard.other_kfd.items())
        result["gpu"] = _gpu_figures(guard.series, ready_at, others, other_kfd)
        result["cpu_others"] = _cpu_figures(guard.others_cpu, ready_at, spans)
        if other_kfd:
            note("arm %s: DISTURBED: %s held the card through ROCm while the engine ran" % (spec.name, ", ".join("%s (pid %d)" % (name, pid) for pid, name in other_kfd)))
        others_cpu = burst(result["cpu_others"], rules["verdict"]["max_others_cores"])
        if others_cpu:
            note("arm %s: DISTURBED: %s" % (spec.name, others_cpu))
    everything = reader.read_all()
    parsed = logs.parse(spec.engine, everything)
    result["kfd_pauses"] = parsed.get("kfd_pauses", result["kfd_pauses"])
    result["kfd_between"] = parsed.get("kfd_between", result["kfd_between"])
    result["log_tail"] = reader.tail()
    values: dict = {}
    for record in result["requests"]:
        if record["timed"] and record["decode_tok_s"] is not None:
            values.setdefault(record["workload"], []).append(record["decode_tok_s"])
    result["summary"] = {workload: stats.describe(numbers) for workload, numbers in values.items()}
    result["drafter_active"] = _drafter_active(spec.engine, argv, result["requests"], everything)
    result["drafter_lines"] = logs.drafter_lines(spec.engine, everything)
    result["requantized"] = logs.requantized(spec.engine, everything)
    return finish(failed)


def _record_start(spec, engine_pid: int | None, started_lines: str, launch, invariants: dict | None, result: dict, note) -> str | None:
    """Once the engine is ready: what it really got, into `result`, and the reason the arm must stop when its command line is not the launch's, or None.
    `engine_pid` is the engine's own process (`engine_process`; None when it was not found). `engine_env` is the environment of that process (`environment_of`, the variables
    `ENGINE_ENV_PREFIXES` names: for a Strata engine that is the child of upstream's server, not the server's; None when it cannot be read) and `engine_argv` the command line of the engine: for llama.cpp the
    arm's own `argv` (the process it started is the engine), for a Strata engine the `engine started:` line its server wrote to its log, which has what the
    server rewrote and added to the run config's `args` (`check_engine_command` holds it to the launch and to the campaign's context); None when the
    server wrote none, and the arm says so."""
    result["engine_env"] = environment_of(engine_pid) if engine_pid is not None else None
    if logs.family(spec.engine) != "strata":
        result["engine_argv"] = list(result["argv"])
        return None
    command = logs.engine_command(spec.engine, started_lines)
    if command is None:
        note("arm %s: the engine's log has no `engine started:` line: the command line it really got is not known" % spec.name)
        return None
    result["engine_argv"] = command
    problem = check_engine_command(command, _run_config_args(launch.files), invariants["context"] if invariants else None)
    return "the engine did not start as the launch said: %s" % problem if problem else None


def _record_context(spec, port: int, chosen: dict, result: dict, note) -> str | None:
    """Once the engine is ready: the context it says it serves (`engine_context`), into `result["engine_context"]` beside the one the arm asked for, and the reason the arm must
    stop when the engine serves less than was asked (a context that the command line names and that the engine does not give: llama.cpp caps a slot at the model's training context),
    or None. An engine that says nothing leaves `engine_context` None. The campaign's context is the invariant: more is no fault (llama.cpp rounds the context up)."""
    asked = chosen.get("max_context")
    found = engine_context(spec.engine, port)
    if found is None:
        return None
    result["engine_context"] = {"asked": asked, **found}
    if isinstance(asked, int) and not isinstance(asked, bool) and found["served"] < asked:
        return "the engine serves a context of %d tokens (%s), less than the %d the arm asked for" % (found["served"], found["source"], asked)
    return None


def _run_probe(spec, probe, arm_dir, port, proc, guard, reader, result, memory, root, note) -> str | None:
    """Send the probe's requests, the first the engine receives, and save the answers in `probe.json` when every one is in; the reason
    the arm must stop, or None. A probe is not timed: its records are not among `result["requests"]` and the engine's timing lines
    that follow it are read and dropped, so that they are not the next request's."""
    model = bench.served_model(port) or spec.model_id
    answers = []
    for number, request in enumerate(probe, 1):
        label = "probe request %d of %d (%s)" % (number, len(probe), request.label)
        body = _probe_body(model, request, (spec.draft_route or {}).get(request.workload), logs.family(spec.engine), result["thinking"])
        try:
            answers.append(_probe_record(request, _post(port, body, REQUEST_TIMEOUT_S)))
        except (OSError, http.client.HTTPException, ValueError, _RequestError) as error:
            try:
                proc.wait(timeout=EXIT_WAIT_S)  # a broken answer and a dying engine arrive together: let the exit show
            except subprocess.TimeoutExpired:
                pass
            return _gone(proc, guard, "during " + label) or "%s failed: %s" % (label, error)
        reader.settle()
        reader.read_new()
        memory.append(_memory_sample(root))
        note("arm %s: %s: %d tokens" % (spec.name, label, len(answers[-1]["tokens"])))
        gone = _gone(proc, guard, "after " + label)
        if gone:
            return gone
    fsio.write_json(os.path.join(arm_dir, workloads.PROBE_FILE), answers)
    result["probe"] = {"requests": len(answers), "file": workloads.PROBE_FILE}
    return None


def _run_session(spec, session, port, proc, guard, reader, memory, root, note) -> str | None:
    """Call the caller's `session` with `ask` and the reason the arm must stop, or None. `ask(prompt, max_tokens)` is one request of the arm's own kind
    (`_request_body`: greedy, thinking off, `reasoning_effort` off for Strata) that is not streamed; the answer is the JSON of the server."""
    model = bench.served_model(port) or spec.model_id
    family = logs.family(spec.engine)

    def ask(prompt: str, max_tokens: int) -> dict:
        body = _request_body(model, workloads.Request("session", prompt, max_tokens, False, False), False, None, family)
        body["stream"] = False
        del body["stream_options"]  # an option of a stream
        return _post(port, body, REQUEST_TIMEOUT_S)

    try:
        session(ask)
    except (OSError, http.client.HTTPException, ValueError, _RequestError) as error:
        try:
            proc.wait(timeout=EXIT_WAIT_S)  # a broken answer and a dying engine arrive together: let the exit show
        except subprocess.TimeoutExpired:
            pass
        return _gone(proc, guard, "during the session") or "session failed: %s" % error
    reader.settle()
    reader.read_new()
    memory.append(_memory_sample(root))
    note("arm %s: session done" % spec.name)
    return _gone(proc, guard, "after the session")


def _evicted_growth(before: dict | None, after: dict | None) -> dict | None:
    """What `gate.kfd_evicted_ms` grew by between two readings, {GPU: ms}; None when either could not be read."""
    if before is None or after is None:
        return None
    return {gpu: max(0, ms - before.get(gpu, 0)) for gpu, ms in after.items()}


def _run_requests(spec, requests, port, proc, guard, reader, result, memory, root, note, engine_pid, stall_s, spans, stop) -> str | None:
    """Send the planned requests one at a time and append a record of each to result["requests"]; the reason the arm failed, or None. `stop` is the caller's (`run_arm`), None for none: what
    it says ends the requests without failing the arm and goes into result["stopped"]. `stall_s` is the series rule
    `request_stall_s`: how long the engine may send nothing, the first byte (the read of the prompt) and each one after it, before the request fails the arm. `spans` gets
    `(the request's number, when it was sent, when it ended)` for each one, in epoch seconds. A record has
    `log_spans`, where in the engine's log files its lines are (`_EngineLogs.spans`), `kfd_evicted_ms`, how long the kernel kept the queues of the engine
    (`engine_pid`) evicted from each GPU while it was answered, and `kernel_ms`, how long the engine's threads were in the kernel from the first token to the end. Its `engine` is `logs.parse` of
    those lines, and for a Strata engine whose lines count no drafts the counts that the server says (`request_drafts`), when they are of all the engine's drafts (`_counts_every_draft`)."""
    model = bench.served_model(port) or spec.model_id
    owed = 0  # the timing lines of the requests so far that the engine has not printed yet (`_lines_owed`)
    sent_before: set = set()  # the hashes of the prompts sent so far in this arm: a request whose prompt is in it is a repeat (`read_of`)
    for number, request in enumerate(requests, 1):
        whole = workloads.is_messages(request)  # a frozen request of the brain's workload: posted to /v1/messages as it is
        label = "request %d of %d (%s%s)" % (number, len(requests), request.workload, " " + request.label if request.label else "")
        draft = (spec.draft_route or {}).get(request.workload)
        evicted_before = gate.kfd_evicted_ms(root, [engine_pid]) if engine_pid is not None else None
        kernel: list = []  # the kernel time of the engine's threads when the first token came: that of the read of the prompt is another matter
        sent = time.time()
        try:
            body = (_messages_body(model, request, spec.sampled, draft, result["thinking"]["efforts"]) if whole else
                    _request_body(model, request, spec.sampled, draft, logs.family(spec.engine), result["thinking"]))
            measured = _stream(port, body, stall_s, messages=whole, first=(lambda: kernel.append(gate.threads_kernel_ms(engine_pid, root))) if engine_pid is not None else None)
            spans.append((number, sent, time.time()))
            kernel_ms = _kernel_growth(kernel[0], gate.threads_kernel_ms(engine_pid, root)) if kernel else None
        except (OSError, http.client.HTTPException, ValueError, _RequestError) as error:
            spans.append((number, sent, time.time()))
            try:
                proc.wait(timeout=EXIT_WAIT_S)  # a broken stream and a dying engine arrive together: let the exit show
            except subprocess.TimeoutExpired:
                pass
            return _gone(proc, guard, "during " + label) or "%s failed: %s" % (label, error)
        reader.settle()
        engine = logs.parse(spec.engine, reader.read_new())
        if logs.family(spec.engine) == "strata" and engine["requests"] == 1 and "draft_generated" not in engine and _counts_every_draft(spec.engine, result["engine_argv"]):
            engine.update(request_drafts(port, sent, measured["completion_tokens"]) or {})  # the log has the line of this request alone, and no count of drafts in it: the server has
        record = {"workload": request.workload, "prompt_sha": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest(),
                  "timed": request.timed, "draft": draft, **measured, "engine": engine, "log_spans": reader.spans(),
                  "kfd_evicted_ms": _evicted_growth(evicted_before, gate.kfd_evicted_ms(root, [engine_pid]) if engine_pid is not None else None), "kernel_ms": kernel_ms}
        record["read"] = read_of(record["usage"], record["ttft_ms"], record["prompt_sha"] in sent_before)
        sent_before.add(record["prompt_sha"])
        if whole:  # a whole Claude Code request has the engine's own figure or none: the stream's would be another measure, and a series would mix the two
            record["effort"] = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
            engine_speed = _engine_decode(record["engine"], record["completion_tokens"]) if not owed else None
            record["decode_tok_s"], record["decode_source"] = engine_speed, "engine" if engine_speed is not None else None
        else:
            record["decode_source"] = "stream" if record["decode_tok_s"] is not None else None
        owed = _lines_owed(owed, record["engine"].get("requests") or 0)
        result["requests"].append(record)
        memory.append(_memory_sample(root))
        note("arm %s: %s%s: %s, %d tokens" % (spec.name, label, "" if request.timed else " (warm-up)",
                                              "%s tok/s" % record["decode_tok_s"] if record["decode_tok_s"] is not None else "no figure of the engine",
                                              record["completion_tokens"]))
        if request.timed and record["decode_tok_s"] is None and not whole:  # an answer of one delta with no figure of the engine has no speed: its record says so
            return "%s: no decode speed (%d tokens)" % (label, record["completion_tokens"])
        gone = _gone(proc, guard, "after " + label)
        if gone:
            return gone
        why = stop(result["requests"]) if stop is not None else None
        if why:
            result["stopped"] = why
            note("arm %s: stopped after request %d of %d: %s" % (spec.name, number, len(requests), why))
            return None
    return None

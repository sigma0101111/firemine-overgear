"""`ncnumerics`: is strata-nemochonk's engine computing the model? Its distributions against llama.cpp on the CPU, at every position that the reference does not force, on the path that reads a prompt and on the path that generates.

The engine of Mistral 5 Nano (Strata's NemoChonk engine, pull request 10138 of a fork, run from a commit that was read and not otherwise vouched for: AGENTS.md says that plausible output
does not establish correctness) has no server that gives a distribution (its server refuses `logprobs`), so this check starts the engine's one-shot mode with firemine's patches of
`scripts/strata-nemochonk-patches`. `--dump-list FILE` with `--dump-taps DIR` does many items from one load of the model, each from an empty context: a line `NAME<TAB>ids` writes the 64
largest log-probabilities of the distribution after every token of the ids, from the one pass that reads them (`DIR/NAME/all_top64.bin` and `.json`), and a line `NAME<TAB>ids<TAB>forced
ids` decodes the given tokens after the prompt as the engine decodes an answer (one token a step, and the drafts of the MTP block verified in windows) and writes its own distribution at
each step before it takes the forced token (`DIR/NAME/decode_top64.bin` and `.json`, with the count of drafts accepted before each row). An engine built without the mode stops at `Unknown
argument`, so the plan reads its `--help` first (`check_patched`) and refuses with the build command.

**Two paths, because they are two computations.** The path that reads a prompt (one chunked pass of up to 1024 rows) and the path that generates (one token a step, or a verify window of
at most 6 rows in the short-batch kernels with Q8 activations, which the prompt does not take) do not share their kernels, and the first version of this check compared
the first only (review2-measure C1). Each prompt is therefore two items of each run: a `read` item whose ids are the prompt and the reference's whole continuation (so that the one
pass gives every position of the continuation) and a `decode` item whose ids are the prompt and whose forced ids are the continuation. The two cannot be one item: the forced tokens come
after the ids, so the same positions would be read once and decoded after a longer context.

**One process, the arm's drafts, and which windows.** Both paths run in the process of the arm's drafts, `--mtp 1 --mtp-depth <the arm's depth> --mtp-adaptive 0` (`--mtp 0` for an arm
with no drafts): the read path's own start with `--mtp 0` is gone. The read items then fill the MTP block's cache too, and that changes nothing of what they write: the trunk's logits do
not depend on the drafts (the block reads the trunk's last hidden states and writes buffers and a cache of its own). How many drafts a step makes is decided in one of three ways
(`step_mtp_impl` of the engine), and the check runs the one whose windows are known:

- `--mtp-adaptive 1` (the engine's default) follows an average of what was accepted, which the forced tokens feed: two runs would not run the same windows, and a depth that falls to 0
  turns every later row into a one-token step, which would let the record say that the verify windows were compared when they were not. The check gives `--mtp-adaptive 0`, a fixed
  depth: every row but the last few comes out of a window of depth + 1 rows. What is not measured is the adaptive controller itself.
- `--mtp-min-p P` of the arm (P above 0) stays in the check's command line. The engine then goes on drafting while the product of the drafts' own probabilities is at least P, up to the
  depth, and neither reads nor moves the average: `--mtp-adaptive` does nothing beside it, 0 or 1. The count is a function of the drafter alone, so the windows of the check are the
  windows of the arm's own start on this text, the same in both runs up to the engine's noise, and a fixed depth in their place would compare windows that the arm never runs. They are
  shorter where the drafter is unsure, and what they lose is mostly drafts that would have been rejected: with `--mtp-depth 5 --mtp-min-p 0.5` 66 of the 135 rows of one prompt that its
  text does not force lay behind an accepted draft (u5_03, 2026-12-19), and a run of 12 prompts needs `kl.window_rows_min` (100) of them.

`accepted` of the engine says how many drafts of each window were accepted, which the record counts (`windows`, over the judged rows only, and the rows behind an accepted draft are judged
on their own): a record that has fewer than `kl.window_rows_min` of them in a run does not pass.

**The arm's command line.** The check changes four of the arm's words and adds its own two. `--expert-profile` becomes `off`, as the launcher passes it for a start that names no file (an arm
may name one, which the engine writes when it stops, so a check would change the next start that reads it; the profile chooses which experts begin in VRAM and nothing of what is computed), and
the three words of the drafts are the ones above.
Every other word, `--elastic 1 --kv-init N --expert-heat N --draft-vocab FILE --promote N --mtp-min-p P --chunk`, `--vram-reserve-gb`, `--ctx`, `--kv` and the environment reach the engine as the
launcher would pass them (`base_args`). The words of another mode, and `--lookup` and `--temp`, which the forced decode refuses, are refused when the check is planned.

**One long prompt, checked against the engine itself.** With `--elastic` the memory of the context grows past `--kv-init` tokens by taking slots from the experts, and past 2,048 tokens
the attention chooses its positions, which is another kernel path: the 12 prompts, 42 to 118 tokens and a continuation of 257, reach neither. Each run therefore has two items more, last
in its list: the first `LONG_TOKENS` (34,500, or `LONG_PAST` more than `--kv-init` when that is more) tokens of `prompts/long64k.txt`, the text of the workload w4, and the 256 tokens that
follow them, read and decoded as the others are (`make_long`: the ids are made by the engine's own tokenizer, with no model loaded). **This is a consistency check and not a reference**:
llama.cpp on the CPU reads this model at about 82 tokens a second (12 ms a token on prompts of 300), so the f16 rows and their floor would take 14 minutes at that speed, the loads and
the cost of an attention over 34,000 positions not counted. What is compared is the engine's decode rows with its own read rows of the same positions, two computations of one thing in two
kernels: the mean KL20, its p95, the top-1 rate and the confident flips, over the positions that the engine's own read does not force. The limit is made of the engine's own repetition
on the same rows (`judge_long`, `long_verdict`): the same figure between the engine's run 2 and its run 1 on each path, the worse of the two (the largest mean, p95 and flips, the lowest top-1
rate), and the figure between the paths is judged against it as a path is against its floor: the mean and p95 at most `kl.floor_within` times it, the top-1 rate at most
`kl.floor_top1_points` under it, the flips at most `kl.floor_within` times its (a worst of 0 taken as 1; a repetition that is the same to the last bit is judged by the limits of an exact
engine). It is not the worst short prompt's figure between the paths, which the first real run (2026-12-20) showed to be a limit that cannot know the text: the long prompt's 99 judged rows
had 44 whose two likeliest tokens are less than 0.1 nats apart (about 5 % in the short prompts), so the two paths agreed in 86.4 % of them and the engine agreed with itself in 84.8 % (read) and
82.8 % (decode), and the mean KL20 was 0.0044 between the paths and 0.0040 from run to run. A repetition that is itself far would stretch that limit and hide a path that is wrong, so it is
bounded as well: the long prompt's run-to-run mean and p95 at most `kl.floor_within` times the worst short prompt's by the same figure (the top-1 rate is not bounded, for the reason above), and
over that the record does not pass, in a sentence of its own. What it cannot see is a long context that both
paths get wrong in the same way. The record therefore keeps one figure that needs no second computation and judges nothing: the mean
log-probability that the read gives to the text's own next token, before 2,048 tokens, up to `--kv-init` and past it (`long.text_lp`): a context that is lost shows there as a fall.

**Two references, because the engine's K/V cache is quantized.** The reference is llama.cpp on the CPU at f16, made by the tools of the llama.cpp family that reads the architecture
(`ref.tsv`: `ref_tool --mode score` over the prompt and the greedy continuation of the model itself, the continuation being up to `THOUGHT_CAP` tokens of thought and the rules' answer). A
quantized K/V cache (1,048,576 tokens of context need q4_0) is not exact, and llama.cpp's own q4_0 is not the engine's q4_0 (measured on 2026-12-19: 0.0106 between them at 24 rows), so
the exact limits fail a correct engine. The second reference, `ref-kv.tsv`, is the same tool with `--ctk T --ctv T` at the arm's K/V type: the floor, what a trusted engine with that
cache does (measured by hand: mean KL20 0.00655 and top-1 97.04 % over all 3,072 positions of the Nano reference for q4_0; over the 1,955 that the reference does not force, which the
record judges, about 0.0103 and 95.4 %, so a first record's floor is not a changed floor). The engine is judged by the rule that exists for a floor, `kl.floor_class` with the rules'
`floor_within`, `floor_top1_points`, `floor_degraded` and `degraded_top1_points`: within when its mean KL20 and its p95 are at most `floor_within` times the floor's and its top-1 rate is
at most `floor_top1_points` under the floor's. Whatever `ref-kv.tsv` says becomes that limit, so the floor is checked first (`check_floor`, an error and not a "not passed", before any
start): exactly 0 (the tool did not take the type), above `kl.floor_kl_max` (0.03) in mean KL20 or under `kl.floor_top1_min_pct` (90 %) in top-1 is not llama.cpp with that cache. When
the arm's K/V type is f16 or bf16 there is no second reference and no floor (bf16 is treated as exact, and `ref_tool` could make a bf16 floor: nobody has measured one, nor q8_0's, and
an engine that differs from itself by 0.0050 from run to run cannot meet a floor under about 0.001): the limits of an exact engine apply as they do for a llama.cpp arm
(`zero_floor_kl_max`, `zero_floor_top1_min_pct`), over every row of the continuation but the first, the forced ones in, which is what those limits were set for, and the record says so
(`reference.kv_type` is None, `positions.judged_over` is `every row`).

**Every position, two runs.** The counted rows are the positions of the reference's rows (`ref.tsv`: from the prompt's last position to the one before the continuation's last token) that
the reference does not force (its top token at most `FORCED_ABOVE`) and that are not the first (position P-1, the one `kl` judges by no figure), the same rows on both paths and for the
floor: the forced rows are kept out of the engine's summaries and out of the floor's (with no floor they are in: see above). Mistral 5 Nano closes none of the 12 thoughts within
`THOUGHT_CAP` tokens: `ref_tool` writes the closing marker then, so the answers are compared too, and the record names those prompts (`positions.closed_here`) and the ones that have no answer,
because their thought never closed (`positions.unfinished`) or the model ended right after the marker (`positions.unanswered`). Every item is made in two runs, each a process of its own,
because the spread from run to run is a figure of the record: the engine does not repeat itself (the
routed experts add floats with atomicAdd, so two starts of one prompt give distributions that differ in the last bits, and measured at 24 rows two runs were 0.0050 apart in mean KL20, two
thirds of the engine's distance to the reference: review2-measure I1). Each path's figure is the mean of its two runs, the run-to-run distance (mean KL20 and top-1 of run2 against run1) is in the
record beside it (`figures.spread`). A record passes only with: both paths `within`; the mass beyond the reference's 20 likeliest ids `within` too (KL20 renormalises over those ids and does not
see mass that leaves them, so the figures that `kl.summary` keeps for it, `outside_mass`, `ref_outside_mass` and `target_lp_change`, are kept for the engine and the floor, the last of them without
the rows whose target is a marker that `ref_tool` wrote, which is not the reference's own token and is seldom among the 64 ids of the engine's row (`numerics.reference_rows`), and a KL over
the 20 ids and one bucket for the rest, `bucket_kl`, is judged by the same floor rule: review I2); no confident flips beyond the floor's (`kl.flip_difference` of the engine's two runs
against the floor's rows, bootstrapped by prompt with the rules' seed, refused when the low end of its interval is above 0, as `kl.gate` judges them; none allowed with no floor: review I1);
the long prompt's decode path within its limits; at least `MIN_COUNTED` counted rows; and, when the arm has drafts, at least `kl.window_rows_min` judged rows behind an accepted draft in
each run, those rows themselves `within` the floor on the same rows (the decode path's rows are of two kinds, the first of a window and the ones behind an accepted draft, and the second
kind is a fraction that a whole path would dilute: review I4). Both judgements are made on the f16 reference's rows: the floor is the distance that the same rows have from the second reference.

**What a run costs.** Two loads of the engine, one for each run. A load is about 110 seconds (55 GB); the 24 items of the 12 prompts are under a minute, and the long prompt is read
twice, 34,500 tokens each time, once with a record of every position (about a millisecond each): an estimate of four and a half minutes a run, nine for both. The reference's CPU part comes before them, about 15 minutes with the floor the first time: a plan takes the files of another check, of this campaign or of another one, when they are of
the same model file, prompts, cap and tools (`reusable_reference`), because the continuations are greedy and the files would be the same again. A run whose items are all there and vouched for by its
sidecar is not made again; a run that was cut is made again whole, and the engine stops at the first item that fails.

It is phase 9 of a campaign whose arm runs strata-nemochonk, and a job like `numerics` and `duel`:

    scripts/overgear ncnumerics <slug> --arm arm.json [--prompts N] [--name WORD] [--engine ENGINE] [--rule k=v]... [--again WHY]
    scripts/overgear ncnumerics-run <slug> [--name WORD]         the job: `ncnumerics` submits it, and it is run again by hand to go on from its files
    scripts/overgear wait <slug> <job>

`--arm` is the arm that will be adopted. Its files are in `<campaign>/engine-numerics/` (`engine-numerics-WORD` for a trial): `PLAN.json`; the reference of the campaign's own model file,
made on the CPU by the tools of the llama.cpp family that reads its architecture (`REFERENCE.json`, `ids.jsonl`, `THINKING.json`, `ref-gen.tsv`, `ref.tsv`, `ref-kv.tsv`, the steps that
`numerics-run` and `duel-run` make, `numerics.reference_steps`); `long.jsonl`, the ids of the long prompt; one directory for each run (`starts/run<n>/`: `list.tsv`, the list that the engine was
given, a directory `<prompt>-read` and `<prompt>-decode` for each item with the engine's `all_top64.*` or `decode_top64.*`, its `engine.log` and the sidecar `start.json` that says which engine,
model, list, options and command line made the dumps); and `ENGINE-NUMERICS.json` and `ENGINE-NUMERICS.md`, made again from the files at every run. The whole run is one GPU hold (`series.gpu_hold`): the reference steps first, because the reference model is read through mmap and the engine holds its experts in
anonymous RAM, so the two never run at once; then the two starts, each after the matrix has judged the RAM that is left (`arms._plan_launch`), under the reservation that
`launcher.check_held` asks about, with the engine's `oom_score_adj` raised and every process of it stopped by its group on any way out.

**A proof for the loop of `improve`.** The loop makes a trial of the arm that a series called faster before that arm is the next base, in its own process: it is a job already, and each of its steps holds the GPU
for itself (`prove`: `prepare`, the planning of `ncnumerics` without the job, and then `run`, which takes the hold when something is missing). A trial of the name `improve-r<n>-<bundle|best>` has the
reference's files of an earlier check of the file, and a record that is there for the engine, options and command line of now is returned and not made again (`made_record`); a half-made one goes on
from its files. `EngineFailed`, a subclass of the check's error, is the engine that fails (an exit with an error, a start that does not end, a dump that it wrote cut or wrong): the loop calls that
`not passed`; the check that cannot be made (no `--dump-list`, no tokenizer, no reference, the memory) is the plain error. `figures_sentence` is a record in one sentence.

`adopt` refuses an arm of this engine unless `require` accepts the record of its campaign: not a trial, of the campaign's model file, made by the engine that is configured now, judged by
the rules' limits, with the options of the adopted arm and the command line of its starts, on the reference's files as they are, and passed. A record that did not pass by its figures alone
(a path that is not `within`, confident flips beyond the floor's, a long prompt whose two paths do not agree) is accepted only on the user's own words (`adopt --engine-numerics-ok "<the user's words>" --engine-numerics-of
<made>`, as `quality --not-abliterated-ok`): the limits were fixed before the run and are not changed after a measurement, and the user who has read the figures may still say that the model
is installed on them. The words decide nothing else: no record, a trial, another model, another engine, other limits or rules, other options, a reference that changed and too few counted
rows stay refusals whatever the words, and a record that passed carries none. The record file is not touched: it stays what was measured, and the words go to the adoption's record. A
record of an earlier version of this file (a start for each prompt, path and run, and no long prompt; before that, two positions of each prompt) is not read: `read_record` refuses it and
says so, and the check is made again, from the same reference's files. Standard library only (a dump is 512 bytes a position: 64 pairs of an int32 id and a float32 log-probability)."""

from __future__ import annotations

import argparse
import collections
import contextlib
import dataclasses
import glob
import hashlib
import json
import math
import operator
import os
import re
import shutil
import struct
import subprocess
from datetime import datetime

from firemine import config as firemine_config, gguf, supervisor
from firemine.engines import strata_nemochonk
from overgear import arms, cli, duel, flags, fsio, gate, handoff, jobs, kl, launcher, numerics, paths, phases, rules, series, thinking, trees, variants, workloads
from overgear.campaign import Campaign, refuse_under_executor
from overgear.common import now as _now, say as _say
from overgear.fsio import sha256_of as _sha256_of

ENGINE = "strata-nemochonk"
RECORD_DIR, RECORD_FILE, REPORT_FILE = "engine-numerics", "ENGINE-NUMERICS.json", "ENGINE-NUMERICS.md"
PLAN_FILE, REFERENCE_FILE = "PLAN.json", "REFERENCE.json"
REUSED_LINE = "the reference's files are those of %s: the same model, prompts and tools"  # what is said of a plan that took them (`reusable_reference`)
STARTS_DIR, ARM_DIR = "starts", "arm"
SECOND_FILE = "ref-kv.tsv"  # the reference again at the arm's K/V type (`ref_tool --ctk T --ctv T`): the floor
# What a start adds beside the engine's dumps: the list of items it was given, where its output goes, and the sidecar that vouches for the dumps.
LIST_FILE, ENGINE_LOG, SIDE_FILE = "list.tsv", "engine.log", "start.json"
# The two paths of the engine, and what each dumps (the stem of its `.bin` and `.json`, and the key of the JSON that counts the records).
READ, DECODE = "read", "decode"
PATHS = (READ, DECODE)
DUMPS = {READ: ("all_top64", "positions"), DECODE: ("decode_top64", "steps")}
# The runs, each one start of the engine with every item in its list: the engine does not repeat itself, so its own spread from run to run is in the record.
RUNS = (1, 2)
# The long prompt of every run (the docstring says why): its name, the text of `workloads.PROMPT_DIR` whose first tokens it is, the file that keeps its ids and its forced continuation, how many
# tokens it has, how many more than `--kv-init` at least when the arm grows its context (`--elastic 1`), and how many tokens are forced after it.
LONG_NAME, LONG_TEXT, LONG_FILE = "long", "long64k.txt", "long.jsonl"
LONG_TOKENS, LONG_PAST, LONG_FORCED = 34500, 1500, 256
# Past this many tokens of context the attention of the architecture chooses its positions (Mistral 5 Nano's `attention.indexer.top_k`): where `long.text_lp` is cut.
SPARSE_FROM = 2048
# How long the engine's tokenizer may take for the long text (a second on this machine).
TOKENIZER_TIMEOUT_S = 120
# The width of a record of the engine's dump (`nc_top_logprobs.hpp`: 64 pairs of int32 id and float32 log-probability) and the word of a row that carries no target.
TOP = 64
RECORD_BYTES = TOP * 8
NO_TARGET = -1
# How many tokens of thought the reference writes (`THINKING.json`'s `thought_tokens_max`, which `numerics.reference_steps` reads): `numerics.THOUGHT_TOKENS_MAX`, 1024, costs a prompt
# minutes of the CPU for tokens that this check scores in the thought's first 192 as well as in the later ones. The closing marker, which `ref_tool` writes when the model has not, and the rules'
# `kl.continuation_tokens` of answer follow. A prompt's continuation is then 257 tokens at most, and 12 prompts are 3,084 rows (of 3,072 without the marker about 1,950 were not forced on
# Mistral 5 Nano).
THOUGHT_CAP = 192
# A row whose reference gives its top token more than this is forced (the template makes the model write it): counted in no figure.
FORCED_ABOVE = 0.99
# A record passes only with at least this many counted rows (the rows that are not forced), on each path.
MIN_COUNTED = 1000
# The prompts of the phase's own run: of the plan's `numerics.PROMPTS`, every second one in order. Fewer is a trial, which has a name of its own.
DEFAULT_PROMPTS = 12
# The rules of `kl` that this check reads: what a record is judged by, which `require` holds to the defaults of `rules.DEFAULTS`.
JUDGED_RULES = ("zero_floor_kl_max", "zero_floor_top1_min_pct", "flip_margin_nats", "floor_within", "floor_degraded", "floor_top1_points", "degraded_top1_points", "floor_kl_max",
                "floor_top1_min_pct", "window_rows_min", "bootstrap", "seed", "topk", "continuation_tokens")
# How long a start of the engine may take: the load (a hundred seconds, 55 GB read from the disk) and every item of its list (a few minutes).
START_TIMEOUT_S = 1800
# The mode of firemine's patches that the starts are made with, which an engine's `--help` names when it was built with them; where they are and the script that applies them, which a refusal names.
LIST_FLAG = "--dump-list"
PATCH_DIR = "scripts/strata-nemochonk-patches"
BUILD_SCRIPT = "scripts/build-strata-nemochonk.sh"
# What the one-shot run must not be given by the arm's arguments: another mode, the engine's own server, a projector, a dump of its own.
MODE_FLAGS = ("--serve", "--ids", "--gen", "--dump-taps", "--dump-all", "--dump-list", "--force", "--port", "--host", "--served-model-name", "--mmproj", "--image", "--chat", "--prompt", "--system",
              "--bench", "--info", "--help", "-h", "--version", "--pp", "--tg", "--repeats")
# What the engine's forced decode refuses (nc_main.cpp, `--dump-list` and `--force`): the tokens are given and the rows are the raw distribution.
FORCE_REFUSED = ("--lookup", "--temp")
# The words of the arm's arguments that a start replaces (each takes a value): the engine takes the last of a repeated option, so the replacement goes last.
REPLACED_FLAGS = ("--expert-profile", "--mtp", "--mtp-depth", "--mtp-adaptive")
# The engine's draft depth when `--mtp 1` is given without one (`--mtp-depth K`, default 3).
DEFAULT_DEPTH = 3
# The K/V types of the engine that have no second reference: the reference's own cache type is f16, which an engine with a bf16 cache is judged against as it is.
EXACT_KV = ("f16", "bf16")
_NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
RECORD_VERSION = 5
RECORD_KEYS = ("engine", "version", "slug", "made", "trial", "trial_reasons", "passed", "why", "model", "binary", "reference", "options", "engine_argv", "prompts", "positions", "starts",
               "limits", "rules", "judged_by", "figures", "windows", "long", "rows",
               "worst")
# How each reason that comes from the figures begins (`figure_reasons`): `require` tells a record that failed by its figures from one that failed for another reason by these words.
FIGURE_REASONS = (tuple("the %s path is " % path for path in PATHS) + tuple("the %s path's mass beyond the 20 likeliest ids " % path for path in PATHS)
                  + ("the decode path's rows behind an accepted draft ", "the confident flips of the ", "the long prompt's "))
# The key of the record that `require` returns when it accepted a record that did not pass on the user's words: the words as given. The file has no such key.
OWNER_OK_KEY = "owner_ok"
# How many of the worst rows of each path the record keeps: the record has a line for each prompt and each path, and the dumps (all 3,000 rows) are on the disk.
WORST_ROWS = 10
JUDGED_BY = ("overgear.kl.floor_class of the engine's two runs (the mean of each path's summaries) against the floor, the same rows scored by llama.cpp's CPU path at the arm's K/V "
             "type against the f16 CPU reference (within: mean KL20 and p95 at most kl.floor_within times the floor's, top-1 at most kl.floor_top1_points under it; against no floor, the "
             "limits of an exact engine, kl.zero_floor_kl_max and kl.zero_floor_top1_min_pct), for the KL20, for a KL over the reference's 20 likeliest ids and one bucket for the rest, and "
             "on the decode path for the rows behind an accepted draft; no confident flip of kl.flip_margin_nats beyond the floor's by kl.flip_difference (the low end of its 95 % interval "
             "at most 0; none against no floor); on every position of the continuation of the reference that the reference does not force (its top token at most `forced_above`; with no "
             "floor, every row but the first), with at least `min_counted` counted rows on each path and `kl.window_rows_min` rows behind an accepted draft in each run of the decode; and, for the "
             "long prompt, which no reference reads, the decode path against the engine's own read path within `kl.floor_class` of the engine's own run-to-run figure on the same rows (the worse of "
             "its two paths; the confident flips at most kl.floor_within times its, a worst of 0 taken as 1), that run-to-run figure being itself at most kl.floor_within times the worst short "
             "prompt's")


class NcNumericsError(ValueError):
    pass


class EngineFailed(NcNumericsError):
    """The engine itself failed a start: it exited with an error or on a signal, did not end in `START_TIMEOUT_S`, or wrote a dump that is cut, of another vocabulary or not the forced tokens. A
    check that could not be made (no `--dump-list`, no tokenizer, no reference, the memory) is the plain error: only this one says something about the engine, and `prove` calls it not passed."""


ERRORS = numerics.ERRORS + (NcNumericsError, duel.DuelError, gguf.GgufError, variants.VariantError)


# ------------------------------------------------------------------ the rules and the limits

def judged_rules(kl_rules: dict | None = None) -> dict:
    """The rules of `kl` that this check reads, as `{"kl.<name>": value}`: the frozen ones of a run, else the defaults."""
    found = rules.DEFAULTS["kl"] if kl_rules is None else kl_rules
    return {"kl." + key: found[key] for key in JUDGED_RULES}


def limits(kl_rules: dict | None = None) -> dict:
    """What a record is judged against, from the rules (`rules.py` holds nothing new for this check: `floor_within`, `floor_top1_points`, `floor_degraded`, `degraded_top1_points` and
    `flip_margin_nats` serve): against a floor, a path is within when its mean KL20 and its p95 are at most `floor_within` times the floor's and its top-1 rate at most `floor_top1_points`
    under the floor's, and degraded beyond `floor_degraded` times or `degraded_top1_points` (`kl.floor_class`); against no floor (the arm's K/V type is f16 or bf16), the mean KL20 is
    at most `kl20_mean_max` and the top-1 rate at least `top1_pct_min`, the limits of an exact engine. A confident flip is more than `flip_margin_nats` of the reference's preference, a
    row is forced above `forced_above` and a record passes with `min_counted` counted rows on each path. The rules are the frozen ones of a run, else the defaults."""
    found = rules.DEFAULTS["kl"] if kl_rules is None else kl_rules
    return {"kl20_mean_max": found["zero_floor_kl_max"], "top1_pct_min": found["zero_floor_top1_min_pct"], "floor_within": found["floor_within"],
            "floor_top1_points": found["floor_top1_points"], "floor_degraded": found["floor_degraded"], "degraded_top1_points": found["degraded_top1_points"],
            "floor_kl_max": found["floor_kl_max"], "floor_top1_min_pct": found["floor_top1_min_pct"], "window_rows_min": found["window_rows_min"],
            "flip_margin_nats": found["flip_margin_nats"], "forced_above": FORCED_ABOVE, "min_counted": MIN_COUNTED}


# ------------------------------------------------------------------ the dumps and the rows

def vocabulary(model: str) -> int:
    """How many tokens the model's vocabulary has (`tokenizer.ggml.tokens` of the header): what a dump's JSON says its `vocab` is. NcNumericsError for a header that has none."""
    found = gguf.read_file(model).metadata.get("tokenizer.ggml.tokens")
    if not isinstance(found, gguf.ArrayValue) or not found.count:
        raise NcNumericsError("%s has no tokenizer.ggml.tokens in its header: the vocabulary that a dump of the engine's distributions names is not known" % model)
    return found.count


_RECORD = struct.Struct("<" + "if" * TOP)


def _read_dump(dump_dir: str, path: str) -> tuple:
    """`(doc, records)` of the dump of `path` (`DUMPS`) in `dump_dir`: the JSON that the engine writes after the `.bin` is closed (`{count key, "k", "vocab"}` and, for the decode, the
    count of drafts accepted before each row and the tokens taken), and an iterator over the records, each a list of `TOP` `(id, log-probability)` pairs, the largest first (an iterator, because
    the long prompt's dump has 34,756 of them and few are kept). NcNumericsError for a file that is not there, a JSON that is not the engine's (`k` is not `TOP`, no count), a `.bin` whose
    size is not the count times `RECORD_BYTES` (it says both sizes: the engine was killed while it wrote, or this is another patch's file), and, when it is reached, a record that is not
    finite, not in order, or lists an id twice or outside the vocabulary."""
    stem, key = DUMPS[path]
    bin_path, json_path = os.path.join(dump_dir, stem + ".bin"), os.path.join(dump_dir, stem + ".json")
    try:
        with open(json_path, encoding="utf-8") as stream:
            doc = json.load(stream)
        with open(bin_path, "rb") as stream:
            raw = stream.read()
    except (OSError, ValueError) as error:
        raise NcNumericsError("%s: %s (the engine writes it for a %s item of %s)" % (json_path if isinstance(error, ValueError) else bin_path if os.path.exists(json_path) else json_path,
                                                                                     getattr(error, "strerror", None) or error, path, LIST_FLAG)) from None
    count, vocab = doc.get(key) if isinstance(doc, dict) else None, doc.get("vocab") if isinstance(doc, dict) else None
    if (not isinstance(doc, dict) or doc.get("k") != TOP or not isinstance(count, int) or isinstance(count, bool) or count < 0 or not isinstance(vocab, int) or isinstance(vocab, bool)
            or vocab < TOP):
        raise NcNumericsError("%s is not what the engine writes: it needs {%r: a count, \"k\": %d, \"vocab\": the vocabulary}" % (json_path, key, TOP))
    if len(raw) != count * RECORD_BYTES:
        raise NcNumericsError("%s holds %d bytes: %d %s of %d bytes are %d bytes (a start that was cut while it wrote, or a file of another patch)"
                              % (bin_path, len(raw), count, key, RECORD_BYTES, count * RECORD_BYTES))

    def records():
        for index, flat in enumerate(_RECORD.iter_unpack(raw)):
            ids, values = flat[0::2], flat[1::2]
            if (not all(map(math.isfinite, values)) or values[0] > 1e-6 or any(map(operator.lt, values, values[1:])) or len(set(ids)) != TOP or min(ids) < 0 or max(ids) >= vocab):
                raise NcNumericsError("%s: record %d is not %d distinct ids of the vocabulary with finite log-probabilities, largest first: the engine's computation failed, or the file is damaged"
                                      % (bin_path, index, TOP))
            yield list(zip(ids, values))

    return doc, records()


def _row(pos: int, pairs: list) -> kl.Row:
    """The `kl.Row` of one record: the dump holds the distribution and not the text, so the row has no target (`NO_TARGET`, and no log-probability of one: `aim` gives it)."""
    return kl.Row(pos, NO_TARGET, math.nan, pairs[0][0], pairs[0][1], dict(pairs))


def read_all(dump_dir: str, first: int = 0) -> dict:
    """`{position: kl.Row}` of the read item's dump in `dump_dir` (`all_top64.bin` and `.json`): the distribution after each token of the ids, from position `first` to the last, with the 64
    likeliest ids of each. Every record is checked, the ones before `first` too. NcNumericsError for a file whose size is not the positions times 512 bytes (`_read_dump`)."""
    _, records = _read_dump(dump_dir, READ)
    return {pos: _row(pos, pairs) for pos, pairs in enumerate(records) if pos >= first}


def text_lps(dump_dir: str, ids: list) -> list:
    """The log-probability that the read item's dump in `dump_dir` gives, after each token of `ids` but the last, to the token that follows it (the lowest listed one when the record does not list
    it): what the engine makes of the text itself, one number a position, with no second computation to compare."""
    _, records = _read_dump(dump_dir, READ)
    return [dict(pairs).get(target, pairs[-1][1]) for target, pairs in zip(ids[1:], records)]


def read_decode(dump_dir: str) -> dict:
    """`{"rows": {step: kl.Row}, "accepted": [...], "tokens": [...]}` of the decode item's dump in `dump_dir` (`decode_top64.bin` and `.json`): row r is the engine's own
    distribution after the prompt and the first r forced tokens (row 0 is the prompt's last row), `accepted[r]` how many drafts of the verify window that made row r were accepted before
    it (0 for row 0, the first row of every window and every row of a start with no drafts) and `tokens` the tokens that the steps took, which must be the forced ones. NcNumericsError
    for a file whose size is not the steps times 512 bytes, or whose lists are not one number for each step."""
    doc, records = _read_dump(dump_dir, DECODE)
    steps = doc[DUMPS[DECODE][1]]
    for key in ("accepted", "tokens"):
        found = doc.get(key)
        if not isinstance(found, list) or len(found) != steps or not all(isinstance(each, int) and not isinstance(each, bool) and each >= 0 for each in found):
            raise NcNumericsError("%s: %r is not a list of %d whole numbers" % (os.path.join(dump_dir, DUMPS[DECODE][0] + ".json"), key, steps))
    return {"rows": {step: _row(step, pairs) for step, pairs in enumerate(records)}, "accepted": doc["accepted"], "tokens": doc["tokens"]}


def aim(row: kl.Row, pos: int, target: int) -> kl.Row:
    """`row` at the position `pos` of a text, scoring the token `target` that follows it (an id the row does not list takes the lowest listed log-probability, as `kl.Row.lp` says)."""
    return dataclasses.replace(row, pos=pos, target=target, lp_target=row.lp(target))


def read_prompts(path: str) -> list:
    """The rows of `ids.jsonl` (`{"name", "file", "ids", "cont"}`), in order."""
    try:
        with open(path, encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    except (OSError, ValueError) as error:
        raise NcNumericsError("%s cannot be read: %s" % (path, error)) from None
    if not rows or not all(isinstance(row, dict) and isinstance(row.get("name"), str) and isinstance(row.get("ids"), list) and row["ids"] and isinstance(row.get("cont"), list)
                           and row["cont"] for row in rows):
        raise NcNumericsError("%s is not the prompts of a numerics plan with their continuations (`name`, `ids` and a continuation `cont` of each)" % path)
    return rows


# ------------------------------------------------------------------ the prompts

def select(prompts: list, count: int) -> list:
    """`count` of `prompts`, spread over them in order: the prompt at `index * len(prompts) // count` for each index, so that 12 of the plan's 24 are every second one. NcNumericsError
    for a count that is not from 1 to the number of prompts."""
    if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= len(prompts):
        raise NcNumericsError("--prompts takes a number from 1 to %d (the prompts of the plan), got %r" % (len(prompts), count))
    return [prompts[index * len(prompts) // count] for index in range(count)]


def items(prompts: list, long: dict) -> list:
    """The items of a run, the same in every run and in the order of its list: each prompt's read item, then its decode item, the long prompt's last (`prompts` and `long` are rows with `name`, `ids`
    and a continuation `cont`). An item is `{"name" (its directory under the run's), "prompt", "path", "prompt_len", "ids", "force"}`: a read item is given the prompt's ids and the whole
    continuation (the one pass over them gives the distribution of every position of the continuation) and no forced tokens; a decode item is given the prompt's ids and forces the continuation
    (rows 0 to n-1 are the positions of the prompt's last token to the one before the continuation's last: the positions of the reference's rows). The first item is a short one because the
    engine also writes the block taps of its first pass: 300 KB a token."""
    return [{"name": "%s-%s" % (row["name"], path), "prompt": row["name"], "path": path, "prompt_len": len(row["ids"]), "ids": list(row["ids"]) + (list(row["cont"]) if path == READ else []),
             "force": list(row["cont"]) if path == DECODE else None} for row in prompts + [long] for path in PATHS]


def list_text(found: list) -> str:
    """The file that the engine's `--dump-list` is given for the items `found`: a line each, the name, a tab and the ids, and for a decode item a tab and the forced ids."""
    return "".join("\t".join([item["name"]] + [numerics._ids_text(ids) for ids in (item["ids"], item["force"]) if ids is not None]) + "\n" for item in found)


# ------------------------------------------------------------------ the long prompt

def flag_int(args: list, flag: str, default: int) -> int:
    """The last value of `flag` in the engine's `args` as a whole number, `default` without it; NcNumericsError for another value."""
    found = last_value(args, flag, str(default))
    try:
        return int(found)
    except ValueError:
        raise NcNumericsError("the arm's engine arguments give %s %r, which is not a whole number" % (flag, found)) from None


def kv_init(args: list) -> int | None:
    """How many tokens of context have their memory when a start with the arm's arguments `args` begins (`--elastic 1 --kv-init N`: N, at least 256, the engine's default 4096), None without
    `--elastic`: the whole context has it then, and nothing grows."""
    return max(256, flag_int(args, "--kv-init", 4096)) if last_value(args, "--elastic", "0") in ("1", "on", "true") else None


def long_tokens(args: list) -> int:
    """How many tokens the long prompt has for a start with the arm's arguments `args`: `LONG_TOKENS`, or `LONG_PAST` more than `kv_init` when that is more (the memory of the context must grow), and
    no more than the context (`--ctx`) holds with the forced continuation."""
    return min(max(LONG_TOKENS, (kv_init(args) or 0) + LONG_PAST), flag_int(args, "--ctx", 8192) - LONG_FORCED)


# What the Python of the engine's server runs to make ids of a text: the tokenizer of the engine's checkout, which reads the vocabulary from the model's header and loads no model.
_TOKENIZE = ("import json, sys; sys.path.insert(0, sys.argv[1]); import strata_tokenizer; "
             "print(json.dumps(strata_tokenizer.Tokenizer.from_gguf(sys.argv[2]).encode(sys.stdin.buffer.read().decode('utf-8'))))")


def tokenize(config: dict, model: str, text: bytes, what: str) -> list:
    """The ids of `text` for the model file `model`: the beginning-of-text token of the header, then the ids that the tokenizer of the configured engine's checkout
    (`terminal/tools/strata_tokenizer.py`, run by the Python of its server: a second, no model loaded, no GPU) makes of it. `what` names the text in a refusal. NcNumericsError for a
    header that cannot be read, a frozen prompt that changed and a tokenizer that does not run."""
    section = config["strata_nemochonk"]
    try:
        workloads.verify_prompts()
        header = gguf.read_file(model).metadata
    except ValueError as error:
        raise NcNumericsError("%s cannot be made: %s" % (what, error)) from None
    tools = os.path.join(section["root"], "terminal", "tools")
    try:
        done = subprocess.run([section["python"], "-I", "-B", "-c", _TOKENIZE, tools, model], input=text, capture_output=True, timeout=TOKENIZER_TIMEOUT_S, check=True)
        ids = json.loads(done.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        said = (getattr(error, "stderr", None) or b"").decode("utf-8", "replace").strip().splitlines()
        raise NcNumericsError("%s cannot be made: the tokenizer of the engine's checkout (%s, run by %s) failed: %s" % (what, os.path.join(tools, "strata_tokenizer.py"), section["python"],
                                                                                                                       said[-1] if said else error)) from None
    first = header.get("tokenizer.ggml.bos_token_id")
    return ([first] if isinstance(first, int) else []) + ids


def make_long(config: dict, model: str, count: int) -> dict:
    """The long prompt of the model file `model`, a row as `ids.jsonl` has them (`{"name", "file", "ids", "cont"}`): the first `count` tokens of `LONG_TEXT`, the beginning-of-text token of the
    header before them, and the `LONG_FORCED` tokens that follow. The ids are made by the engine's own tokenizer (`tokenize`), so that a text of the repository is the same prompt at every run.
    NcNumericsError for a text that is not the frozen one or is too short, and for a tokenizer that does not run."""
    with open(os.path.join(workloads.PROMPT_DIR, LONG_TEXT), "rb") as stream:
        text = stream.read()
    ids = tokenize(config, model, text, "the long prompt")
    if len(ids) < count + LONG_FORCED:
        raise NcNumericsError("the long prompt cannot be made: %s is %d tokens and the arm's start needs %d of them (more than its --kv-init) and %d more to force" % (LONG_TEXT, len(ids), count, LONG_FORCED))
    return {"name": LONG_NAME, "file": LONG_TEXT, "ids": ids[:count], "cont": ids[count:count + LONG_FORCED]}


# ------------------------------------------------------------------ the judgement

def top_figures(row: kl.Row) -> tuple:
    """(the probability of the row's top token, its margin over the second in nats; None when the row lists one id)."""
    values = sorted(row.top.values(), reverse=True)
    return math.exp(row.lp_argmax), (row.lp_argmax - values[1]) if len(values) > 1 else None


def _aligned(row: dict, rows: list, what: str) -> None:
    """NcNumericsError unless `rows` (`kl.Row`, one file's rows of the prompt `row`, a row of `ids.jsonl`) are the positions from the prompt's last token, one for each token of the
    continuation, with the continuation's tokens as targets: `what` names the file's owner ("reference's" or "floor's"). A file that a full disk cut short, or that holds another text,
    is refused here and not found as a `KeyError` after two hours of starts."""
    first, cont = len(row["ids"]) - 1, row["cont"]
    if [each.pos for each in rows] != list(range(first, first + len(cont))) or any(each.target != cont[index] for index, each in enumerate(rows)):
        raise NcNumericsError("the %s rows of %s are not the positions %d to %d of its ids and continuation, with the continuation's tokens as targets: the reference is not "
                              "the one of the ids" % (what, row["name"], first, first + len(cont) - 1))


def counted_positions(row: dict, ref_rows: list) -> tuple:
    """`(unforced, forced)` for one prompt (a row of `ids.jsonl`) and the reference's rows `ref_rows` of it (`kl.Row`, positions from the prompt's last token): the positions that the
    reference does not force and the ones that it does (its top token more than `FORCED_ABOVE`), each a list of positions. The first position (the prompt's last token, where the
    template forces the opening marker of the thought) is in neither, as `kl.summary` leaves a first-token point out. NcNumericsError for rows that are not the ones of the ids
    (`_aligned`)."""
    _aligned(row, ref_rows, "reference's")
    unforced, forced = [], []
    for each in ref_rows[1:]:
        (forced if top_figures(each)[0] > FORCED_ABOVE else unforced).append(each.pos)
    return unforced, forced


def check_floor(floor: dict, kl_rules: dict, rows: int) -> None:
    """NcNumericsError, an error and not a "not passed", unless `floor`, the `kl.summary` of the second reference's `rows` counted rows against the reference's, is a floor: llama.cpp
    with a quantized K/V cache is not exact (mean KL20 above 0), and is not far (at most `kl.floor_kl_max`, 0.03, and a top-1 rate of at least `kl.floor_top1_min_pct`, 90 %: the
    hand-measured q4_0 floor was 0.00655 and 97.04 % over every row of the Nano reference, and about 0.0103 and 95.4 % over the 1,955 rows that it does not force, which are the
    rows of the record). Whatever `ref-kv.tsv` said was the engine's limit (review I3): a file of exactly the reference's rows (the tool did not take the type) turned the judgement into
    the exact limits with a reason that said otherwise, and a file of another text or a broken floor let an engine as bad pass."""
    if floor["mean"] == 0 and floor["max"] == 0:
        raise NcNumericsError("the floor is exactly the reference: mean KL20 0 over %d rows. llama.cpp with a quantized K/V cache is not exact, so ref-kv.tsv is the rows of ref.tsv, or the "
                              "tool did not take --ctk and --ctv: delete %s and make it again" % (rows, SECOND_FILE))
    if floor["mean"] > kl_rules["floor_kl_max"]:
        raise NcNumericsError("the floor's mean KL20 over the %d counted rows is %.5f, above the %g (kl.floor_kl_max) that llama.cpp with a quantized K/V cache stays under: %s is "
                              "not that, and an engine would be judged by it as a limit; delete it and make it again" % (rows, floor["mean"], kl_rules["floor_kl_max"], SECOND_FILE))
    if floor["top1"] < kl_rules["floor_top1_min_pct"]:
        raise NcNumericsError("the floor's top-1 rate over the %d counted rows is %.2f %%, under the %g %% (kl.floor_top1_min_pct) that llama.cpp with a quantized K/V cache stays over: "
                              "%s is not that, and an engine would be judged by it as a limit; delete it and make it again" % (rows, floor["top1"], kl_rules["floor_top1_min_pct"], SECOND_FILE))


# What `kl.summary` says that KL20 does not see, kept for the engine and the floor: the change of the log-probability of the reference's own token (not of a closing marker that `ref_tool` wrote:
# `numerics.reference_rows`), and the mass that the engine and the reference give to ids outside the reference's 20 likeliest.
MASS_FIGURES = ("target_lp_change", "outside_mass", "ref_outside_mass")
TINY = 1e-12
OVER_UNFORCED, OVER_EVERY = "the rows that the reference does not force", "every row"


def short_summary(found: dict) -> dict:
    """The figures of a `kl.summary` that a record keeps."""
    return {"n": found["n"], "mean": found["mean"], "median": found["median"], "p95": found["p95"], "max": found["max"], "top1": found["top1"], "flips": found["flips"],
            **{key: found[key] for key in MASS_FIGURES}}


def _mean_of(values: list) -> float | None:
    """The mean of the numbers among `values`, None when there are none."""
    found = [value for value in values if value is not None]
    return math.fsum(found) / len(found) if found else None


def _runs_mean(found: list) -> dict:
    """The figure of a path, from the summaries of its runs: the mean of their `mean`, `p95`, `median` and `top1` (`kl.floor` does this for two summaries) and of the figures that KL20
    does not see (`MASS_FIGURES`), the largest `max` and the most `flips` of any run, and the runs' own figures beside it."""
    return {**kl.floor(found[0], found[1]), "n": found[0]["n"], "median": _mean_of([each["median"] for each in found]), "max": max(each["max"] for each in found),
            "flips": max(each["flips"] for each in found), **{key: _mean_of([each[key] for each in found]) for key in MASS_FIGURES}, "runs": [short_summary(each) for each in found]}


def _avg_parts(found: list) -> dict:
    """`{part: {"n", "mean_kl20", "top1_pct", "flips"}}` of the runs' parts (`numerics.parts_summaries`): the mean of the runs' mean KL20 and top-1 rate, and the most flips."""
    parts = [each for each in found if each]
    if len(parts) != len(found):
        return {}
    return {part: {"n": parts[0][part]["n"], "mean_kl20": math.fsum(each[part]["mean"] for each in parts) / len(parts), "top1_pct": math.fsum(each[part]["top1"] for each in parts) / len(parts),
                   "flips": max(each[part]["flips"] for each in parts)} for part in parts[0] if all(part in each for each in parts)}


def bucket_kl(ref: kl.Row, eng: kl.Row, k: int) -> float:
    """KL(ref || eng) in nats over the reference's `k` likeliest ids and one more outcome, every other id together: the mass that the engine moves out of those ids shows here and not in
    `kl.kl20`, which renormalises both rows over them (review I2). The probabilities are the rows' own, not renormalised; an id that the engine does not list takes its lowest listed
    log-probability, as for KL20, and the rest is what is left of 1 (at least `TINY`)."""
    ids = list(ref.top)[:k]
    p = [math.exp(ref.top[i]) for i in ids]
    q = [math.exp(eng.lp(i)) for i in ids]
    p_rest, q_rest = max(0.0, 1.0 - math.fsum(p)), max(TINY, 1.0 - math.fsum(q))
    found = math.fsum(a * math.log(a / b) for a, b in zip(p, q) if a > 0) + (p_rest * math.log(p_rest / q_rest) if p_rest > 0 else 0.0)
    return max(found, 0.0)


def _bucket_points(points: list, ref: dict, eng: dict, k: int) -> list:
    """`points` (`kl.positions` of `ref` against `eng`, rows by prompt name) with their `kl` the bucket KL (`bucket_kl`) of the same rows: what `kl.summary` and `kl.floor_class` judge by
    the rules of a floor. The points follow the order of the reference's rows."""
    found, index = [], 0
    for name, rows in ref.items():
        for r, e in zip(rows, eng[name]):
            point = points[index]
            index += 1
            if (point["name"], point["pos"]) != (name, r.pos):
                raise NcNumericsError("the points are not in the order of the rows: %r against %r" % ((point["name"], point["pos"]), (name, r.pos)))
            found.append({**point, "kl": bucket_kl(r, e, k)})
    return found


def _select(prompts: list, ref: dict, second: dict | None) -> dict:
    """What is judged, of `prompts` (rows of `ids.jsonl`), the reference's rows `ref` and the second reference's `second` (None for none), both by prompt name: `{"judged": {prompt:
    [positions]}, "ref": {prompt: [rows]}, "second": {prompt: [rows]}, "forced": how many positions the reference forces, "first": how many first positions, "count": how many rows are
    judged, "over": what they are}`. With a floor the rows are the ones that the reference does not force (the floor is judged by them and so is the engine); with none, the exact limits
    of an exact engine were set for every row of the continuation, so every row but the first is judged, the forced ones in (review I5). NcNumericsError for rows that are not the ids'
    (`_aligned`), the floor's too."""
    keep = second is None
    found = {"judged": {}, "ref": {}, "second": {}, "forced": 0, "first": 0, "count": 0, "over": OVER_EVERY if keep else OVER_UNFORCED}
    for row in prompts:
        unforced, forced = counted_positions(row, ref[row["name"]])
        if second is not None:
            _aligned(row, second[row["name"]], "floor's")
        found["forced"] += len(forced)
        found["first"] += 1
        positions = sorted(unforced + forced) if keep else unforced
        if not positions:
            continue
        by_pos = {each.pos: each for each in ref[row["name"]]}
        found["judged"][row["name"]] = positions
        found["ref"][row["name"]] = [by_pos[pos] for pos in positions]
        found["count"] += len(positions)
        if second is not None:
            there = {each.pos: each for each in second[row["name"]]}
            found["second"][row["name"]] = [there[pos] for pos in positions]
    return found


def check_reference(prompts: list, ref: dict, second: dict | None, kl_rules: dict) -> None:
    """The checks of the reference's own files, which need no engine and are made before the first start: the rows of both are the ids' positions and `check_floor` of the second
    against the first. NcNumericsError, with the file to make again, so that a floor that is no cache costs no load of the engine."""
    picked = _select(prompts, ref, second)
    if second is not None and picked["judged"]:
        lengths = {row["name"]: len(row["ids"]) for row in prompts}
        check_floor(kl.summary(kl.positions(picked["ref"], picked["second"], lengths, kl_rules["flip_margin_nats"], kl_rules["topk"])), kl_rules, picked["count"])


def windows_of(accepted: dict, depth: int, judged: dict, lengths: dict, min_p: float | None = None) -> dict:
    """What the forced decodes did with the drafts, over the judged rows only: `accepted[run][prompt]` is `read_decode`'s `accepted` of the run's decode of the prompt (how many drafts of
    its window were accepted before each step: its place in the window, 0 for the first row of a window), `judged` the judged positions of each prompt (`_select`), `lengths` the prompts'
    lengths (step s is position `length - 1 + s`), `min_p` the arm's `--mtp-min-p` (`draft_min_p`). Returns `{"depth", "adaptive" (False: not the adaptive controller, `--mtp-adaptive 0`; None
    with no drafts), "min_p" (the probability that decides how many drafts a window has, up to the depth; None: every window has the depth's), "runs": [{"run", "rows" (judged),
    "behind_accepted_draft" (rows whose place in their window is 1 or more: the rows that only a verify window computes, with a draft taken as the next token), "first_of_window"}]}`.
    A row in a window that has no accepted draft before it is a first row (the old count added the places, 0 + 1 + 2 + 3 = 6 for 3 drafts, and counted forced rows that no figure holds)."""
    runs = []
    for run in RUNS:
        behind = first = rows = 0
        for name, positions in judged.items():
            steps = accepted[run].get(name) if depth and accepted else None
            for pos in positions:
                rows += 1
                if steps is not None:
                    if steps[pos - (lengths[name] - 1)] >= 1:
                        behind += 1
                    else:
                        first += 1
        runs.append({"run": run, "rows": rows, "behind_accepted_draft": behind, "first_of_window": first})
    return {"depth": depth, "adaptive": False if depth else None, "min_p": min_p if depth else None, "runs": runs}


def _group(points_runs: list, floor_points: list | None, keys_runs: list, kl_rules: dict) -> dict | None:
    """The figure of a group of rows, `{"engine", "floor", "class"}`: the engine's points of each run that are in that run's `keys_runs` (`{(prompt, position)}`), their summaries
    averaged as a path's are (`_runs_mean`), the floor's points at the same rows of each run likewise (None without a floor), and `kl.floor_class` of the first against the second (against no
    floor, an exact one). None when a run has no row of the group: there is nothing to compare."""
    engines = [[point for point in points if (point["name"], point["pos"]) in keys] for points, keys in zip(points_runs, keys_runs)]
    if not all(engines):
        return None
    engine = _runs_mean([kl.summary(each) for each in engines])
    floor = None
    if floor_points is not None:
        floor = _runs_mean([kl.summary([point for point in floor_points if (point["name"], point["pos"]) in keys]) for keys in keys_runs])
    return {"engine": engine, "floor": floor, "class": kl.floor_class(engine, floor or {"mean": 0.0, "p95": 0.0, "top1": 100.0}, kl_rules)}


def _flips(points_runs: list, floor_points: list | None, kl_rules: dict) -> dict:
    """The confident flips of a path: `{"engine" (the most of either run), "floor" (None without one), "arm", "base", "diff", "low", "high"}`. Against a floor they are `kl.flip_difference`
    of the engine's two runs (averaged at each position) against the floor's points, bootstrapped by prompt with the rules' `bootstrap` and `seed`, as `kl.gate` judges them: refused when
    `low` is above 0 (review I1: the most of two runs on each of two paths against one count of the floor's refused a sound engine about as often as it passed one). Without a floor
    `arm`... are None: no flip is allowed."""
    engine = max(sum(1 for point in points if point["flip"]) for points in points_runs)
    if floor_points is None:
        return {"engine": engine, "floor": None, "arm": None, "base": None, "diff": None, "low": None, "high": None}
    found = kl.flip_difference(points_runs[0] + points_runs[1], floor_points, kl_rules["bootstrap"], kl_rules["seed"])
    return {"engine": engine, "floor": sum(1 for point in floor_points if point["flip"]), **found}


def judge(prompts: list, ref: dict, second: dict | None, dumps: dict, closes: dict, kl_rules: dict, accepted: dict | None = None, depth: int = 0,
          min_p: float | None = None) -> dict:
    """The figures of the engine's two paths, each of two runs, against the reference and against its floor. `prompts` are the rows of `ids.jsonl`, `ref` and `second` (None: the arm
    has no second reference) the rows of `ref.tsv` and `ref-kv.tsv` by prompt name (`read_reference`), `dumps[path][run][name]` the engine's rows `{position: kl.Row}` (`read_all`; for the decode
    path the step of `read_decode` plus the prompt's last position), `closes` (`thinking.closes`) the index of each thought's closing marker, `kl_rules` the frozen rules, `accepted` the
    decode dumps' lists of drafts accepted (`accepted[run][prompt]`, `read_decode`'s) at the arm's draft `depth` and `min_p`.

    Returns `{"counted", "forced", "first", "judged_over", "figures", "windows", "rows", "worst"}`; `figures` is None, and the rows are empty, when no row is judged. The judged rows
    are `_select`'s, the same on both paths and for the floor: the rows that the reference does not force when there is a floor, every row but the first when there is none. For each
    path the engine's points of each run are `kl.positions` of the reference's rows against the engine's, aimed at the reference's target; the path's `engine` figure is `_runs_mean` of
    the two summaries (with the mass figures that KL20 does not see), its `floor` the summary of the same rows of the second reference against the reference's (None without one), its
    `class` `kl.floor_class` of the first against the second (against no floor, an exact one: `{"mean": 0, "p95": 0, "top1": 100}`, which that function judges by `zero_floor_kl_max` and
    `zero_floor_top1_min_pct`), its `bucket` the same for a KL over the reference's 20 likeliest ids and one bucket for the rest (`bucket_kl`), and `flips` (`_flips`). The decode path with
    drafts has two groups of rows, `behind` (rows behind an accepted draft of their window) and `first` (the first row of a window), each with the floor on the same rows (`_group`).
    `spread` is the second run against the first (`kl.positions` with the first as the reference): its mean KL20 and its top-1 rate. NcNumericsError for a dump that lacks a judged position
    and for a floor that is none (`check_floor`)."""
    lengths = {row["name"]: len(row["ids"]) for row in prompts}
    margin, topk = kl_rules["flip_margin_nats"], kl_rules["topk"]
    picked = _select(prompts, ref, second)
    judged_pos, ref_judged, second_judged, count = picked["judged"], picked["ref"], picked["second"], picked["count"]
    windows = windows_of(accepted or {}, depth, judged_pos, lengths, min_p)
    if not judged_pos:
        return {"counted": 0, "forced": picked["forced"], "first": picked["first"], "judged_over": picked["over"], "figures": None, "windows": windows, "rows": [], "worst": []}

    def engine_rows(path: str, run: int) -> dict:
        found = {}
        for name, wanted in ref_judged.items():
            shown = dumps[path][run][name]
            missing = [each.pos for each in wanted if each.pos not in shown]
            if missing:
                raise NcNumericsError("the %s dump of %s (run %d) has no row of the positions %s" % (path, name, run, missing[:3]))
            found[name] = [aim(shown[each.pos], each.pos, each.target) for each in wanted]
        return found

    floor_points = kl.positions(ref_judged, second_judged, lengths, margin, topk) if second is not None else None
    floor = kl.summary(floor_points) if floor_points else None
    if floor is not None:
        check_floor(floor, kl_rules, count)  # `check_reference` made this check before the starts: a record is made from files that may have been changed since
    floor_bucket = None if floor_points is None else kl.summary(_bucket_points(floor_points, ref_judged, second_judged, topk))
    exact = {"mean": 0.0, "p95": 0.0, "top1": 100.0}
    figures, spreads, flips, points_of, rows_of = {}, {}, {}, {}, {}
    for path in PATHS:
        rows_of[path] = [engine_rows(path, run) for run in RUNS]
        points_of[path] = [kl.positions(ref_judged, each, lengths, margin, topk) for each in rows_of[path]]
        engine = _runs_mean([kl.summary(points) for points in points_of[path]])
        engine["by_part"] = _avg_parts([numerics.parts_summaries(points, lengths, closes) for points in points_of[path]])
        bucket = _runs_mean([kl.summary(_bucket_points(points, ref_judged, rows, topk)) for points, rows in zip(points_of[path], rows_of[path])])
        floor_short = None if floor_bucket is None else short_summary(floor_bucket)
        # The bucket KL is judged by its mean and its p95 only: its top-1 rate is the path's own, judged (and said) once, so it is made the floor's here.
        neutral = {**bucket, "top1": (floor_short or exact)["top1"]}
        figures[path] = {"engine": engine, "floor": None if floor is None else short_summary(floor), "class": kl.floor_class(engine, floor or exact, kl_rules),
                         "bucket": {"engine": bucket, "floor": floor_short, "class": kl.floor_class(neutral, floor_short or exact, kl_rules)}}
        flips[path] = _flips(points_of[path], floor_points, kl_rules)
        run_to_run = kl.summary(kl.positions(rows_of[path][0], rows_of[path][1], lengths, margin, topk))
        spreads[path] = {"mean_kl20": run_to_run["mean"], "top1_pct": run_to_run["top1"]}
    groups = {"behind": None, "first": None}
    if depth and accepted:
        keys = {"behind": [set(), set()], "first": [set(), set()]}
        for index, run in enumerate(RUNS):
            for name, positions in judged_pos.items():
                for pos in positions:
                    keys["behind" if accepted[run][name][pos - (lengths[name] - 1)] >= 1 else "first"][index].add((name, pos))
        groups = {key: _group(points_of[DECODE], floor_points, found, kl_rules) for key, found in keys.items()}
    figures[DECODE].update(groups)
    figures = {**figures, "spread": spreads, "flips": flips, "counted": count}
    rows, worst = [], []
    for path in PATHS:
        for name in judged_pos:
            here = [kl.summary([point for point in points if point["name"] == name]) for points in points_of[path]]
            floored = kl.summary([point for point in floor_points if point["name"] == name]) if floor_points else None
            between = kl.summary(kl.positions({name: rows_of[path][0][name]}, {name: rows_of[path][1][name]}, lengths, margin, topk))
            rows.append({"prompt": name, "path": path, "counted": here[0]["n"], "mean_kl20": math.fsum(each["mean"] for each in here) / len(here),
                         "top1_pct": math.fsum(each["top1"] for each in here) / len(here), "flips": max(each["flips"] for each in here), "spread_kl20": between["mean"],
                         "floor_mean_kl20": None if floored is None else floored["mean"], "floor_top1_pct": None if floored is None else floored["top1"]})
        merged = {}
        for run_points in points_of[path]:
            for point in run_points:
                merged.setdefault((point["name"], point["pos"]), []).append(point)
        ref_by = {(name, each.pos): each for name, found in ref_judged.items() for each in found}
        engines = [{(name, each.pos): each for name, found in run.items() for each in found} for run in rows_of[path]]
        ranked = sorted(merged, key=lambda key: -math.fsum(point["kl"] for point in merged[key]) / len(merged[key]))[:WORST_ROWS]
        for key in ranked:
            name, pos = key
            top_p, margin_nats = top_figures(ref_by[key])
            worst.append({"prompt": name, "path": path, "k": pos - (lengths[name] - 1), "pos": pos, "target": ref_by[key].target, "ref_top1_p": top_p, "ref_margin_nats": margin_nats,
                          "kl20": math.fsum(point["kl"] for point in merged[key]) / len(merged[key]), "top1": all(point["top1"] for point in merged[key]),
                          "flip": any(point["flip"] for point in merged[key]), "ref_argmax": ref_by[key].argmax, "engine_argmax": [run[key].argmax for run in engines]})
    return {"counted": count, "forced": picked["forced"], "first": picked["first"], "judged_over": picked["over"], "figures": figures, "windows": windows, "rows": rows, "worst": worst}


def own_rows(row: dict, dumps: dict) -> tuple:
    """`(positions, rows)` of one prompt (a row with `name`, `ids` and `cont`) for a comparison of the engine with itself: the positions of the continuation after the first that the engine's own
    read in the first run does not force (its top token at most `FORCED_ABOVE`: the same positions in both runs), and `rows(path, run)`, the engine's rows there aimed at the continuation's
    tokens, as `kl.positions` takes them."""
    name, first, cont = row["name"], len(row["ids"]) - 1, row["cont"]
    kept = [pos for pos in range(first + 1, first + len(cont)) if top_figures(dumps[READ][RUNS[0]][name][pos])[0] <= FORCED_ABOVE]
    return kept, lambda path, run: {name: [aim(dumps[path][run][name][pos], pos, cont[pos - first]) for pos in kept]}


_FIGURES = ("mean", "p95", "top1", "flips")


def worst_of(found: list) -> dict:
    """The worse of several `kl.summary` figures (the paths'), each figure by itself: the largest mean, p95 and count of flips and the lowest top-1 rate."""
    return {"mean": max(each["mean"] for each in found), "p95": max(each["p95"] for each in found), "top1": min(each["top1"] for each in found), "flips": max(each["flips"] for each in found)}


def long_limits(worst: dict, kl_rules: dict) -> dict:
    """The limits of the long prompt's figure between the paths, `{"mean", "p95", "top1", "flips"}`, from `worst`, the engine's own run-to-run figure on the same rows (`worst_of` of its two
    paths): the mean KL20 and the p95 at most `kl.floor_within` times it, the top-1 rate at most `kl.floor_top1_points` under it, the confident flips at most `kl.floor_within` times its (0 taken
    as 1). When the two runs are the same to the last bit on both paths (mean and p95 both 0) no multiple means anything, and the limits of an exact engine apply as `kl.floor_class` applies
    them: the mean at most `kl.zero_floor_kl_max` and the top-1 rate at least `kl.zero_floor_top1_min_pct`, with no limit on the p95 (None)."""
    flips = math.ceil(kl_rules["floor_within"] * max(1, worst["flips"]))
    if worst["mean"] == 0 and worst["p95"] == 0:
        return {"mean": kl_rules["zero_floor_kl_max"], "p95": None, "top1": kl_rules["zero_floor_top1_min_pct"], "flips": flips}
    return {"mean": kl_rules["floor_within"] * worst["mean"], "p95": kl_rules["floor_within"] * worst["p95"], "top1": worst["top1"] - kl_rules["floor_top1_points"], "flips": flips}


def long_verdict(engine: dict, repeat: dict, short: dict, kl_rules: dict) -> dict:
    """What the long prompt's figures say, from the figures alone: `engine` the decode rows against the read rows (`_runs_mean`), `repeat` the engine's run 2 against its run 1 on each path
    (`{"read": summary, "decode": summary}`, the same rows) and `short` the worst short prompt's run-to-run mean and p95 (`{"mean", "p95"}`, over both paths).

    Returns `{"repeat" (`{"read", "decode", "worst"}`, each `{"mean", "p95", "top1", "flips"}`, the worst being the worse of the two paths), "limit" (`long_limits` of the worst), "class",
    "short_repeat" (`short`), "repeat_limit" (`{"mean", "p95"}`: `kl.floor_within` times `short`), "repeat_class"}`. The `class` is `kl.floor_class` of the figure with the engine's own
    repetition as the floor, and `worse` when the confident flips are more than the limit's: a limit taken from another text cannot know how many near ties this one has (2026-12-20: 44 of 99
    rows had less than 0.1 nats between their two likeliest tokens, about 5 % in the short prompts, and the engine agreed with itself in 82.8 to 84.8 % of them). The `repeat_class` is `within`
    when the repetition's mean and p95 are at most `kl.floor_within` times `short`, else `far`: a repetition that is itself far would stretch the limit and hide a path that is wrong."""
    found = {path: {key: repeat[path][key] for key in _FIGURES} for path in PATHS}
    found["worst"] = worst_of([found[path] for path in PATHS])
    limit = long_limits(found["worst"], kl_rules)
    word = kl.floor_class(engine, found["worst"], kl_rules)
    if word == "within" and engine["flips"] > limit["flips"]:
        word = "worse"
    cap = {key: kl_rules["floor_within"] * short[key] for key in ("mean", "p95")}
    far = found["worst"]["mean"] > cap["mean"] or found["worst"]["p95"] > cap["p95"]
    return {"repeat": found, "limit": limit, "class": word, "short_repeat": {key: short[key] for key in ("mean", "p95")}, "repeat_limit": cap, "repeat_class": "far" if far else "within"}


def judge_long(prompts: list, long: dict, dumps: dict, accepted: dict, kl_rules: dict, kv: int | None, text: dict) -> dict:
    """The long prompt's decode rows against the engine's own read rows of the same positions, in each run: a consistency check and not a reference (the docstring of the module). `prompts` are
    the rows of `ids.jsonl`, `long` the long prompt's, `dumps` and `accepted` as `judge` takes them, `kv` the tokens of context that have their memory at the start (`kv_init`), `text[run]` the
    log-probabilities of `text_lps` of its read item.

    Returns `{"file", "tokens", "forced_tokens", "kv_init", "check" (what this is), "counted", "engine" (`_runs_mean` of the two runs; None when no row is counted), "repeat", "limit", "class",
    "short_repeat", "repeat_limit", "repeat_class" (`long_verdict`: the limit is the engine's own run-to-run figure on the same rows, which is itself bounded by the worst short prompt's),
    "behind_accepted_draft" (of the counted rows, by run), "text_lp" ([{"from", "to", "runs"}]: the mean log-probability of the text's next token over the positions `from` to `to` - 1, cut at
    `SPARSE_FROM` and at `kv`)}`. With no row counted on the long prompt or on any short one (the engine's own read forces them all) the figures that need them are None."""
    margin, topk = kl_rules["flip_margin_nats"], kl_rules["topk"]

    def figure(row: dict) -> tuple | None:
        """`(the decode rows against the read rows, run 2 against run 1 on each path)` of one prompt, over the positions that its own read does not force; None when it has none."""
        kept, rows = own_rows(row, dumps)
        if not kept:
            return None
        size = {row["name"]: len(row["ids"])}
        between = _runs_mean([kl.summary(kl.positions(rows(READ, run), rows(DECODE, run), size, margin, topk)) for run in RUNS])
        return between, {path: kl.summary(kl.positions(rows(path, RUNS[0]), rows(path, RUNS[1]), size, margin, topk)) for path in PATHS}

    engine, short = figure(long), [found[1] for found in map(figure, prompts) if found is not None]
    kept, rows = own_rows(long, dumps)
    result = {"file": long["file"], "tokens": len(long["ids"]), "forced_tokens": len(long["cont"]), "kv_init": kv, "check": "the decode path against the engine's own read path: consistency, not a reference",
              "counted": len(kept), "engine": None if engine is None else engine[0], "repeat": None, "limit": None, "class": None, "short_repeat": None, "repeat_limit": None, "repeat_class": None,
              "behind_accepted_draft": [], "text_lp": []}
    cuts = [0] + sorted({cut for cut in (SPARSE_FROM, kv) if cut and cut < len(text[RUNS[0]])}) + [len(text[RUNS[0]])]
    result["text_lp"] = [{"from": a, "to": b, "runs": [_mean_of(text[run][a:b]) for run in RUNS]} for a, b in zip(cuts, cuts[1:])]
    if engine is None or not short:
        return result
    first = len(long["ids"]) - 1
    worst_short = worst_of([each[path] for each in short for path in PATHS])
    result.update(long_verdict(engine[0], engine[1], worst_short, kl_rules))
    result["behind_accepted_draft"] = [sum(1 for pos in kept if accepted[run][LONG_NAME][pos - first] >= 1) for run in RUNS]
    return result


def _long_figure(long: dict) -> str:
    """The figure of the long prompt (`judge_long`) in words."""
    return "mean KL20 %.5f, p95 %.5f, top-1 %.1f %%, %d confident flips, over %d rows after %d tokens, %s" % (
        long["engine"]["mean"], long["engine"]["p95"], long["engine"]["top1"], long["engine"]["flips"], long["counted"], long["tokens"], long["class"])


def _long_limit(long: dict, found: dict) -> str:
    """The limits of the long prompt's figure in words, from the record's `long` and `limits`."""
    worst, limit = long["repeat"]["worst"], long["limit"]
    if limit["p95"] is None:
        return "mean KL20 at most %g, top-1 at least %g %% and at most %d flips: the engine's two runs are the same to the last bit on both paths" % (limit["mean"], limit["top1"], limit["flips"])
    return ("mean KL20 and p95 at most %g times the engine's own run-to-run on the same rows (%.5f, %.5f: the worse of the two paths), top-1 at most %g points under its %.1f %%, at most %d flips"
            % (found["floor_within"], worst["mean"], worst["p95"], found["floor_top1_points"], worst["top1"], limit["flips"]))


def _repeat_figure(long: dict) -> str:
    """The engine's run-to-run figure on the long prompt (`judge_long`), the worse of its two paths, in words."""
    worst = long["repeat"]["worst"]
    return "mean KL20 %.5f, p95 %.5f on the worse of the two paths (top-1 %.1f %%, %d confident flips)" % (worst["mean"], worst["p95"], worst["top1"], worst["flips"])


def _repeat_limit(long: dict, found: dict) -> str:
    """The limits of the engine's run-to-run figure on the long prompt in words, from the record's `long` and `limits`."""
    return "mean KL20 and p95 at most %g times the worst short prompt's run-to-run (%.5f, %.5f)" % (found["floor_within"], long["short_repeat"]["mean"], long["short_repeat"]["p95"])


def long_reasons(long: dict, kl_rules: dict) -> list:
    """Why the long prompt does not pass, as `reasons_of` gives the reasons of the short ones: its figure between the paths beyond the limit that the engine's own repetition makes, and a
    repetition beyond the short prompts' (each a sentence of its own, both when both fail); empty when it does. A long prompt with no counted row is not a failure of a figure."""
    if long["class"] is None:
        return ["no row of the long prompt was compared: the engine's own read forces every position of its continuation, or of every short prompt's"]
    found, why = limits(kl_rules), []
    if long["class"] != "within":
        why.append("the long prompt's decode path does not agree with the engine's own read of the same positions: %s, where the limits are %s" % (_long_figure(long), _long_limit(long, found)))
    if long["repeat_class"] != "within":
        why.append("the long prompt's two runs of the engine are far from each other: %s, where the limits are %s" % (_repeat_figure(long), _repeat_limit(long, found)))
    return why


def reasons_of(judged: dict, kl_rules: dict, prompts: int) -> list:
    """Why a record does not pass, from `judge`'s answer for `prompts` prompts: the figures (`figure_reasons`), the count of rows (`min_counted` on each path: the reference forces some
    positions, and a prompt's first position counts in no figure), and, for an arm with drafts, a run with fewer than `kl.window_rows_min` judged rows behind an accepted draft (the verify
    windows ran, and the rows that only a window computes were not compared enough: the record must not say that they were). Empty when the record passes."""
    why = []
    if judged["figures"] is None:
        why.append("no row is counted: the reference forces every position of every prompt")
    else:
        why += figure_reasons(judged["figures"], kl_rules)
    most = limits(kl_rules)["min_counted"]
    if judged["counted"] < most:
        why.append("%d counted rows on each path, at least %d are needed (the reference forces %d of the positions of the continuations of %d prompts)" % (judged["counted"], most, judged["forced"], prompts))
    windows, need = judged["windows"], kl_rules["window_rows_min"]
    if judged["figures"] is not None and windows["depth"] and any(each["behind_accepted_draft"] < need for each in windows["runs"]):
        one, two = windows["runs"]
        why.append("the decode path had only %d rows behind an accepted draft in run %d and %d in run %d, and at least %d are needed in each run: the verify windows ran, and the rows that "
                   "only a window computes were not compared enough" % (one["behind_accepted_draft"], one["run"], two["behind_accepted_draft"], two["run"], need))
    return why


def _limits_words(part: dict, rules_kl: dict) -> str:
    """The limits of one figure (`{"floor": ...}` of a path, a bucket or a group) in words, against its floor or against none."""
    floor = part["floor"]
    if floor is None:
        return "mean KL20 at most %g, top-1 at least %g %% (the limits of an exact engine: the arm's K/V type has no second reference)" % (rules_kl["zero_floor_kl_max"], rules_kl["zero_floor_top1_min_pct"])
    return ("mean KL20 at most %.5f (%g times the floor's %.5f) and p95 at most %.5f (%g times the floor's %.5f), top-1 at least %.2f %% (the floor's %.2f %% less %g points)"
            % (rules_kl["floor_within"] * floor["mean"], rules_kl["floor_within"], floor["mean"], rules_kl["floor_within"] * floor["p95"], rules_kl["floor_within"], floor["p95"],
               floor["top1"] - rules_kl["floor_top1_points"], floor["top1"], rules_kl["floor_top1_points"]))


def flips_failed(flips: dict) -> bool:
    """Whether the confident flips of a path (`_flips`) fail: the low end of the 95 % interval of their difference from the floor's is above 0, or, against no floor, there is one."""
    return flips["engine"] > 0 if flips["floor"] is None else flips["low"] > 0


def figure_reasons(figures: dict, kl_rules: dict) -> list:
    """Why the figures do not pass, one sentence for each path that is not `within`, each path whose mass beyond the 20 likeliest ids is not (the bucket KL), the rows behind an accepted draft
    of the decode path when they are not, and each path whose confident flips fail (`flips_failed`), each beginning with a word of `FIGURE_REASONS`. Empty when the figures pass."""
    found = []
    for path in PATHS:
        engine = figures[path]["engine"]
        if figures[path]["class"] != "within":
            found.append("the %s path is %s: mean KL20 %.5f, p95 %.5f, top-1 %.2f %%, where the limits are %s" % (path, figures[path]["class"], engine["mean"], engine["p95"], engine["top1"],
                                                                                                                _limits_words(figures[path], kl_rules)))
        bucket = figures[path]["bucket"]
        if bucket["class"] != "within":
            found.append("the %s path's mass beyond the 20 likeliest ids is %s: the KL over those ids and one bucket for the rest is %.5f (p95 %.5f), where the limits are %s"
                         % (path, bucket["class"], bucket["engine"]["mean"], bucket["engine"]["p95"], _limits_words(bucket, kl_rules)))
        behind = figures[path].get("behind")
        if behind is not None and behind["class"] != "within":
            found.append("the %s path's rows behind an accepted draft are %s: mean KL20 %.5f, p95 %.5f, top-1 %.2f %% over %d and %d rows, where the limits are %s"
                         % (path, behind["class"], behind["engine"]["mean"], behind["engine"]["p95"], behind["engine"]["top1"], behind["engine"]["runs"][0]["n"], behind["engine"]["runs"][1]["n"],
                            _limits_words(behind, kl_rules)))
        flips = figures["flips"][path]
        if flips_failed(flips):
            if flips["floor"] is None:
                found.append("the confident flips of the %s path are %d in a run, and with no floor none is allowed (a flip is the engine's top token being under the reference's own by more "
                             "than %g nats)" % (path, flips["engine"], kl_rules["flip_margin_nats"]))
            else:
                found.append("the confident flips of the %s path are %g a run on average against the floor's %g, more by %g with a 95 %% interval of %g to %g beyond 0 (`kl.flip_difference` of "
                             "the engine's two runs against the floor's rows; a flip is the engine's top token being under the reference's own by more than %g nats)"
                             % (path, flips["arm"], flips["base"], flips["diff"], flips["low"], flips["high"], kl_rules["flip_margin_nats"]))
    return found


# ------------------------------------------------------------------ the arm

def start_arm(config: dict, spec: arms.ArmSpec) -> arms.ArmSpec:
    """`spec` as the launcher starts it once `adopt` has made it the model's start: with the part of its `config_patch` that the launcher's `config` does not hold (`arms.unheld_patch`; None when it holds
    all of it), which is what the start has and what the launcher lays (`httpd.App.start_plan`). What the configuration holds already changes nothing, and laid over it again (`arms.patch_config` extends
    a list) it would say its `extra_args` twice, so that a record made for the arm would be refused for the start."""
    return dataclasses.replace(spec, config_patch=arms.unheld_patch(config, spec.config_patch))


def arm_options(config: dict, spec: arms.ArmSpec) -> dict:
    """What of an arm changes the numbers of this engine, as the launcher would run it (what the configuration does not hold of the arm's `config_patch`, `start_arm`, laid over it,
    `arms.arm_app`): the K/V type, the CPU threads, the chunk, the context and the drafts' depth (`spec`) its start options give (None for none: the matrix chooses), the
    engine's `extra_args` and the variables of the engine's `env` and of the arm's. The expert profile is left out: the check starts the engine with none (`base_args`)."""
    spec = start_arm(config, spec)
    try:
        adapter = arms.arm_app(config, spec).adapters.get(ENGINE)
        options = {} if adapter is None else adapter.check_options(spec.options)
    except (arms.ArmError, ValueError) as error:
        raise NcNumericsError("arm %s: %s" % (spec.name, error)) from None
    if adapter is None:
        raise NcNumericsError("the configuration has no strata_nemochonk section")
    return {"kv_type": adapter.kv_type, "cpu_threads": options.get("cpu_threads") or adapter.cpu_threads, "chunk": options.get("chunk"), "max_context": options.get("max_context"),
            "spec": options.get("spec"), "extra_args": list(adapter.extra_args), "env": {**adapter.env, **spec.env}}


def planned_launch(spec: arms.ArmSpec, arm_dir: str, config: dict, root: str, invariants: dict, memory: bool) -> dict:
    """The launch of the arm `spec` as the launcher would start it now (`arms._plan_launch` with its files under `arm_dir`, which nothing writes, with the memory left now judged when
    `memory` is true: the matrix's RAM floor for this engine): the engine's `exe` (absolute), `args`, `env` (the launch's, the run configuration's, and the card), `cwd`, `drop_cache`,
    `identity` and `build_stamp`. The arm is planned as the launcher starts it (`start_arm`: what the configuration holds of its patch is not laid over it again). NcNumericsError for an arm that
    cannot be started or a launch that writes no run configuration with the engine's executable and arguments."""
    try:
        planned = arms._plan_launch(start_arm(config, spec), arm_dir, config, root, invariants, memory)
    except arms.ArmError as error:
        raise NcNumericsError("the arm cannot be started: %s" % error) from None
    found = arms.run_configs(planned.launch.files)
    if len(found) != 1 or not isinstance(found[0].get("args"), list) or not found[0].get("exe"):
        raise NcNumericsError("the launch of the arm writes no run configuration with the engine's executable and arguments: %s" % ", ".join(planned.launch.files))
    run = found[0]
    env = dict(planned.env)
    env.update(run.get("env") or {})
    env["HIP_VISIBLE_DEVICES"] = str(run.get("gpu", 0))
    return {"exe": os.path.abspath(run["exe"]), "args": list(run["args"]), "env": env, "cwd": run.get("cwd") or planned.launch.cwd, "drop_cache": list(planned.launch.drop_cache),
            "identity": _identity(planned.adapter.exe, planned.adapter.server), "build_stamp": planned.build_stamp}


def engine_identity(config: dict) -> str:
    """The identity of the engine the launcher is configured with (`variants.identity`: the executable and the tree of its server), or NcNumericsError."""
    section = config.get("strata_nemochonk")
    if not isinstance(section, dict) or not section.get("exe") or not section.get("root"):
        raise NcNumericsError("the configuration has no strata_nemochonk section with an exe and a root")
    return _identity(section["exe"], os.path.join(section["root"], variants.STRATA_SERVER))


def _identity(exe: str, server: str) -> str:
    try:
        return variants.identity(ENGINE, {"exe": exe, "server": server})
    except (OSError, variants.VariantError) as error:
        raise NcNumericsError("the identity of the engine cannot be made (is it built?): %s" % error) from None


def last_value(args: list, flag: str, default=None):
    """The value of the last `flag` of the engine's `args` (`--flag value` or `--flag=value`: the engine takes the last of a repeated option), else `default`."""
    found = default
    for index, word in enumerate(args):
        if word == flag and index + 1 < len(args):
            found = args[index + 1]
        elif word.startswith(flag + "="):
            found = word.split("=", 1)[1]
    return found


def drafts_depth(args: list) -> int:
    """The depth of the drafts that a start with the arm's arguments `args` makes (`--mtp 1 --mtp-depth N`: N, the engine's default when none is given; `--mtp 0` or no `--mtp`: 0).
    NcNumericsError for a depth that is not a whole number."""
    if last_value(args, "--mtp", "0") != "1":
        return 0
    found = last_value(args, "--mtp-depth", str(DEFAULT_DEPTH))
    try:
        depth = int(found)
    except ValueError:
        raise NcNumericsError("the arm's engine arguments give --mtp-depth %r, which is not a whole number" % (found,)) from None
    if not 1 <= depth <= strata_nemochonk.SPEC_MAX:
        raise NcNumericsError("the arm's engine arguments give --mtp-depth %d: the engine takes 1 to %d draft steps and cuts what is above, so the record would name a depth that did not run"
                              % (depth, strata_nemochonk.SPEC_MAX))
    return depth


def draft_min_p(args: list) -> float | None:
    """The arm's `--mtp-min-p P`: the engine drafts while the product of the drafts' probabilities is at least P, up to the depth. None when it is not given or 0 (the engine does not read it).
    NcNumericsError for a value that is not a number."""
    found = last_value(args, "--mtp-min-p", "0")
    try:
        value = float(found)
    except ValueError:
        raise NcNumericsError("the arm's engine arguments give --mtp-min-p %r, which is not a number" % (found,)) from None
    return value if value > 0 else None


def launch_kv(args: list) -> str:
    """The K/V cache type of a start with the arm's arguments `args` (`--kv`, the engine's default `bf16` when none is given): the matrix's row decides it, not the options."""
    return last_value(args, "--kv", "bf16")


def second_type(kv: str) -> str | None:
    """The type that `ref_tool --ctk T --ctv T` takes for an engine with the K/V cache type `kv`, None when there is no second reference (`EXACT_KV`: f16 and bf16, which the f16
    reference is judged as it is). NcNumericsError for a type that the tool has no word for."""
    if kv in EXACT_KV:
        return None
    if kv not in numerics.REF_KV_TYPES:
        raise NcNumericsError("the engine's K/V cache type %r is none that ref_tool takes (%s): the floor cannot be made" % (kv, ", ".join(numerics.REF_KV_TYPES)))
    return kv


def check_patched(exe: str) -> None:
    """NcNumericsError unless the engine `exe` names `LIST_FLAG` in its `--help` (`flags.help_text`: no model, every GPU hidden, 20 seconds at most): the engine was built with the patch that does
    many items from one load. One without it stops at `Unknown argument`, so the refusal comes before anything is planned, and names the build script."""
    try:
        text = flags.help_text(exe)
    except flags.FlagsError as error:
        raise NcNumericsError("the engine's --help cannot be read, so that its build cannot be told from one with %s: %s" % (LIST_FLAG, error)) from None
    if LIST_FLAG not in text:
        raise NcNumericsError("the engine %s was built without %s: its --help does not name it, and this check makes all its dumps with it (a mode of firemine's patches, %s). Build the engine with them: %s"
                              % (exe, LIST_FLAG, PATCH_DIR, BUILD_SCRIPT))


def base_args(args: list) -> list:
    """The arm's own engine arguments (`args`, the run configuration's) as every start of the check has them: all of them, in their order, but the expert profile and the three words of the drafts,
    then `--expert-profile off`. The engine takes the last of a repeated option, so what a start decides goes last (`draft_args` adds the drafts). NcNumericsError when the arm's arguments
    hold a word that would change the mode (`MODE_FLAGS`) or that the engine's forced decode refuses (`FORCE_REFUSED`: the tokens are given, and the rows are the raw distribution)."""
    kept, index = [], 0
    while index < len(args):
        word = args[index]
        flag = word.split("=", 1)[0] if word.startswith("--") else word
        if flag in MODE_FLAGS:
            raise NcNumericsError("the arm's engine arguments hold %s: the check starts the engine in its one-shot mode itself" % word)
        if flag in FORCE_REFUSED:
            raise NcNumericsError("the arm's engine arguments hold %s: the engine's forced decode takes no n-gram lookup and no temperature, so the arm's decode path cannot "
                                  "be checked with it" % word)
        if flag in REPLACED_FLAGS:
            index += 1 if "=" in word else 2
            continue
        kept.append(word)
        index += 1
    return kept + ["--expert-profile", strata_nemochonk.EXPERT_PROFILE_OFF]


def draft_args(depth: int) -> list:
    """What a start decides about the drafts, which goes last: the arm's own depth without the adaptive controller, `--mtp 1 --mtp-depth <depth> --mtp-adaptive 0` (the reasons, and what the arm's
    own `--mtp-min-p` does beside it, are in this module's docstring), or `--mtp 0` when the arm has no drafts."""
    return ["--mtp", "1", "--mtp-depth", str(depth), "--mtp-adaptive", "0"] if depth else ["--mtp", "0"]


def engine_words(args: list, known: frozenset | None = None) -> list:
    """The words of the engine's arguments that every start is made of (after the executable): `base_args` and `draft_args` of the arm's arguments `args`. With `known`, the set of options
    that the engine's `--help` names (`listed`), the options that it does not name are left out with their values (`unlisted` says which): an older build of the engine is given the arm's words
    that it knows, which `same` needs and `ncnumerics` does not (it starts the engine the arm names, which must know them all)."""
    words = base_args(args) + draft_args(drafts_depth(args))
    if known is None:
        return words
    kept, index = [], 0
    while index < len(words):
        word = words[index]
        flag = word.split("=", 1)[0] if word.startswith("--") else word
        if flag.startswith("--") and flag not in known:
            index += 1 if "=" in word else 2
            continue
        kept.append(word)
        index += 1
    return kept


def unlisted(args: list, known: frozenset) -> list:
    """The options of the engine's arguments (`engine_words`, whole) that an engine whose `--help` names `known` does not name, in the order of the arguments, each once."""
    words, found = base_args(args) + draft_args(drafts_depth(args)), []
    for word in words:
        flag = word.split("=", 1)[0] if word.startswith("--") else None
        if flag is not None and flag not in known and flag not in found:
            found.append(flag)
    return found


def listed(text: str) -> frozenset:
    """The options that a `--help` text names (`flags.parse_help`: every flag and alias of every option it lists)."""
    return frozenset(flag for option in flags.parse_help(text) for flag in option["flags"])


def start_argv(launch: dict, known: frozenset | None = None) -> list:
    """The command line that every start is made of: the executable, then `engine_words` of the arm's arguments (`launch` is a planned launch, `planned_launch`: the drafts' depth is
    the one that the arm's own arguments give). The directory of the dumps and the list, which each start adds (`start_args`), are not in it: it is what the sidecar of a run and the record say
    the engine was started with."""
    return [launch["exe"]] + engine_words(launch["args"], known)


def start_args(args: list, list_path: str, dump_dir: str, known: frozenset | None = None) -> list:
    """The engine's arguments of one start (after the executable): `engine_words` of the arm's `args`, then the directory of the dumps and the list of the items (`list_text`)."""
    return engine_words(args, known) + ["--dump-taps", dump_dir, LIST_FLAG, list_path]


# ------------------------------------------------------------------ the reference

def reference_engine(config: dict, arch: str, asked: str | None = None) -> str:
    """The llama.cpp engine whose tools make the reference: `asked`, after the check that its build reads `arch`, else the first of `trees.LLAMA_ENGINES` whose build lists the
    architecture (a model that the pinned build reads stays on it), else `duel.DEFAULT_ENGINE` when no build says what it reads. NcNumericsError when the builds say and none reads it."""
    if asked is not None:
        if asked not in trees.LLAMA_ENGINES:
            raise NcNumericsError("the reference's engine is one of %s, got %r" % (", ".join(trees.LLAMA_ENGINES), asked))
        try:
            duel.check_engine_reads(config, asked, arch)
        except duel.DuelError as error:
            raise NcNumericsError(str(error)) from None
        return asked
    listed = {engine: duel.architectures_of(config, engine) for engine in trees.LLAMA_ENGINES}
    for engine, found in listed.items():
        if found is not None and arch in found:
            return engine
    if all(found is None for found in listed.values()):
        return duel.DEFAULT_ENGINE
    raise NcNumericsError("no llama.cpp build of this machine lists the architecture %s (%s): build one that reads it (scripts/build-llama-next.sh --backend hip), or name the engine "
                          "with --engine" % (arch, ", ".join("%s lists %d" % (engine, len(found)) for engine, found in listed.items() if found is not None)))


def reference_build(config: dict, engine: str) -> dict | None:
    """The build stamp of the llama.cpp build of `engine` whose `ref_tool` makes the reference (`variants.pinned_stamp`: it is what the build script wrote and it is true), None where
    `arms.REQUIRE_BUILD_STAMP` is off (a fake engine of a test has no build script). NcNumericsError, with the command that builds it again, when the build has none or it is not true."""
    if not arms.REQUIRE_BUILD_STAMP:
        return None
    try:
        return variants.pinned_stamp(engine, config["llama"][engine]["server_bin"])
    except (KeyError, TypeError):
        raise NcNumericsError("the configuration has no llama.%s.server_bin" % engine) from None
    except variants.VariantError as error:
        raise NcNumericsError("the tools of the reference are not of a build with a true stamp: %s" % error) from None


# ------------------------------------------------------------------ the dossier

def check_name(name) -> str | None:
    """`name`, the word of a trial's directory (`engine-numerics-<word>`: letters and digits separated by single dashes), or None for the phase's own."""
    if name is not None and (not isinstance(name, str) or not _NAME.fullmatch(name)):
        raise NcNumericsError("bad name %r: use lowercase letters and digits separated by single '-'" % (name,))
    if name is not None and name.isdigit():
        raise NcNumericsError("bad name %r: a number is the name of a record that `--again` put aside (`engine-numerics-<n>`), so a trial needs a word" % (name,))
    return name


def directory_of(campaign_dir: str, name: str | None = None) -> str:
    """The directory of the phase's own check, `engine-numerics/`, or of the trial `name`, `engine-numerics-<name>/`."""
    return os.path.join(campaign_dir, RECORD_DIR if check_name(name) is None else "%s-%s" % (RECORD_DIR, name))


def record_path(campaign_dir: str, name: str | None = None) -> str:
    return os.path.join(directory_of(campaign_dir, name), RECORD_FILE)


def _read_json(path: str, what: str):
    try:
        with open(path, encoding="utf-8") as stream:
            return json.load(stream)
    except FileNotFoundError:
        raise NcNumericsError("%s does not exist%s" % (path, what)) from None
    except (OSError, ValueError) as error:
        raise NcNumericsError("%s cannot be read: %s" % (path, getattr(error, "strerror", None) or error)) from None


def read_plan(directory: str, slug: str, name: str | None) -> dict:
    return _read_json(os.path.join(directory, PLAN_FILE), ": `scripts/overgear ncnumerics %s --arm <arm.json>%s` makes it" % (slug, "" if name is None else " --name " + name))


def plan(campaign: Campaign, config: dict, arm_file: str, prompts: int | None = None, name: str | None = None, engine: str | None = None, rule_overrides: dict | None = None,
         root: str = "/", again: str | None = None) -> dict:
    """The command `ncnumerics`: `prepare` the check and submit `ncnumerics-run`. Returns what `prepare` returns and the `job`."""
    found = prepare(campaign, config, arm_file, prompts, name, engine, rule_overrides, root, again)
    found["job"] = jobs.submit(campaign, ["ncnumerics-run", campaign.state["slug"]] + ([] if name is None else ["--name", name]))
    return found


def prepare(campaign: Campaign, config: dict, arm_file: str, prompts: int | None = None, name: str | None = None, engine: str | None = None, rule_overrides: dict | None = None,
            root: str = "/", again: str | None = None) -> dict:
    """What `plan` does before the job: check everything that can be checked before the GPU is asked for, write `PLAN.json` and start phase 9 (a trial with a `name` is no phase). The loop of
    `improve` makes a trial in its own process with this and `run` (`prove`), and `plan` adds the job. Returns `{"arm", "directory", "warnings", "trial", "reference_engine", "prompts", "aside",
    "reused"}` (`aside` is the directory that the old record was moved to, None without `again`; `reused` the directory whose reference's files were copied, None when the job makes them).

    `again` is the reason (`--again "<why>"`) for making the phase's own record again, which a campaign needs when `adopt` refuses the one it has (other options than the adopted arm's,
    another engine's binary, a command line that the matrix changed) or the user is to be asked about a record that was made again: the phase must be running (the first time, or after
    `scripts/overgear reopen <slug> numerics "<why>"`, which a done phase of this engine's own check allows while `adopt` is not done), and no job of the campaign runs. Everything is
    checked as for a first plan, and then the directory `engine-numerics` is moved aside, whole, to `engine-numerics-<n>` (the first number that is free; it is never deleted, and it
    holds the old record, the reference and every dump), the reason and the old record's figures go to the journal, and the plan is made anew in a directory of its own: every start is made
    again. A trial has a name of its own and is made again under another one.

    The reference is not made again when a check of the model's file has it (`reusable_reference`), one of this campaign (the directory that was just put aside, the phase's for a trial, or a
    trial's) or of another one: its files are copied, and the job makes what is missing, the floor for a reference that had none at the arm's K/V type.

    Checked first, so that a refusal leaves the phase pending and writes nothing: the model that drives the command (`handoff.refuse_own_driver`), the phase (`Campaign.require_startable`),
    the name, the rules (a limit that differs from the default needs its reason in `notes`, `numerics.check_limit_reason`), the arm (a file of the fields of an `ArmSpec`: its engine
    is this one, and it is checked as every arm is, `phases.check_arms`, its model, options and `config_patch` against the campaign's invariants), the prompts (`select`), the
    reference's engine (`reference_engine`), its tool (`numerics.check_tool`) and the stamp of its build (`reference_build`), the engine itself (the arm's launch is planned as the
    launcher would start it, `planned_launch`; its `--help` must name `--dump-list`, `check_patched`, or the refusal names the build script before any start;
    the arm's arguments must hold no word that the one-shot starts refuse, `start_argv`; and its K/V cache type has a second reference or none, `second_type`), the long prompt (`make_long`:
    the engine's tokenizer runs and the text is long enough), and that nothing is planned yet. The phase's own run is never a trial: `prompts` fewer than `DEFAULT_PROMPTS` or a rule that
    changes the judgement needs a `name`, which makes a trial that `require` refuses."""
    check_name(name)
    handoff.refuse_own_driver(campaign, config, os.environ)
    if again is not None:
        _check_again(campaign, name, again)
    elif name is None:
        campaign.require_startable("numerics")
    count = DEFAULT_PROMPTS if prompts is None else prompts
    resolved = rules.resolve(rule_overrides or {})
    numerics.check_limit_reason(resolved)
    reasons = trial_reasons(name, count, resolved)
    if reasons and name is None:
        raise NcNumericsError("%s: that is a trial, and the phase's own run is the record that adopt takes; give --name <word> for a trial of its own" % "; ".join(reasons))
    spec = series.spec_file(arm_file, numerics.PLACEHOLDER_WORKLOADS, replace_workloads=True)
    arms.check_spec(spec)
    if spec.engine != ENGINE:
        raise NcNumericsError("arm %s runs %s: this check is of %s" % (spec.name, spec.engine, ENGINE))
    chosen = select(numerics.prompt_record(), count)
    spec = start_arm(config, spec)  # the arm as the launcher starts it: what the configuration holds of its patch is not laid over it again
    warned = phases.check_arms(config, [spec], root, campaign)
    options = arm_options(config, spec)
    model = campaign.state["invariants"]["model"]
    arch = gguf.read_architecture(model)
    if arch is None:
        raise NcNumericsError("%s is not a GGUF file with an architecture" % model)
    reference = reference_engine(config, arch, engine)
    tool = numerics.check_tool(reference)
    stamp = reference_build(config, reference)
    directory = directory_of(campaign.dir, name)
    launch = planned_launch(spec, os.path.join(directory, ARM_DIR), config, root, campaign.state["invariants"], False)
    check_patched(launch["exe"])
    start_argv(launch)  # an arm whose arguments the one-shot starts cannot take is refused here, and not at the first start
    draft_min_p(launch["args"])
    kv = launch_kv(launch["args"])
    second = second_type(kv)
    if os.path.exists(os.path.join(directory, PLAN_FILE)) and again is None:
        raise NcNumericsError("%s exists: the check is planned once; `scripts/overgear run %s -- ncnumerics-run %s%s` continues it from its files%s"
                              % (os.path.join(directory, PLAN_FILE), campaign.state["slug"], campaign.state["slug"], "" if name is None else " --name " + name,
                                 "" if name is not None else ", and `scripts/overgear ncnumerics %s --arm <arm.json> --again \"<why>\"` makes it again (the old files are moved aside, never deleted)" % campaign.state["slug"]))
    long = make_long(config, model, long_tokens(launch["args"]))
    doc = {"slug": campaign.state["slug"], "name": name, "trial": bool(reasons), "trial_reasons": reasons, "arm": dataclasses.asdict(spec), "options": options,
           "model": campaign.state["invariants"]["files"], "reference_engine": reference, "prompts": chosen, "total_prompts": len(numerics.PROMPTS),
           "kv": kv, "second_reference": second, "thought_cap": THOUGHT_CAP, "rules": resolved}
    aside = _put_aside(campaign, directory, again) if again is not None else None
    if aside is not None:
        campaign.report_made("numerics")  # a phase that `reopen` set back to running no longer has the old report: it was put aside, and the job makes the new one (`next` says which)
    if name is None:
        campaign.start_phase("numerics")
    os.makedirs(directory, exist_ok=True)
    reused = reusable_reference(campaign.dir, doc, tool, stamp)
    if reused is not None:
        fsio.write_json(os.path.join(directory, REFERENCE_FILE), {"engine": reference, "tool": tool, "build_stamp": stamp, "second": second})
        numerics._remove(os.path.join(directory, SECOND_FILE))  # a floor that a planning cut short left may be of another K/V type
        for file in reused[1]:
            numerics.copy_whole(os.path.join(reused[0], file), os.path.join(directory, file))
        campaign.journal("numerics", REUSED_LINE % reused[0])
    numerics._write_jsonl(os.path.join(directory, LONG_FILE), [long])
    doc["reference_from"] = None if reused is None else reused[0]
    fsio.write_json(os.path.join(directory, PLAN_FILE), doc)
    return {"arm": spec.name, "directory": directory, "warnings": warned, "trial": bool(reasons), "reference_engine": reference, "prompts": len(chosen), "aside": aside,
            "reused": doc["reference_from"]}


def reusable_reference(campaign_dir: str, doc: dict, tool: str, stamp: dict | None) -> tuple | None:
    """`(directory, files)`: a check (`engine-numerics`, one that was put aside, a trial) of the campaign in `campaign_dir`, or else of another one (`numerics.campaign_dirs`), whose reference is the
    one that the plan `doc` would make, and the files of it to copy, in the order they were made; None when there is none. It is the same one when its plan is of the same model files
    (`numerics.sha256s`), prompts, cap of the thought and length of the answer, its note (`REFERENCE.json`) names the same tools and build (`tool`, `stamp`), and every file is newer than `tool`, whose path
    and stamp stay when it alone is built again (`numerics.newer_than_tool`): the continuations are greedy, so the files would be the same bit for bit. The floor is among the files only when it was made at
    the plan's `second_reference`, and by the tool of now too; a directory that has it is taken before one that has not, whatever the campaign."""
    core, second, found = (numerics.THINKING_FILE, numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE), doc["second_reference"], None
    for directory in [path for each in numerics.campaign_dirs(campaign_dir) for path in (os.path.join(each, RECORD_DIR), *sorted(glob.glob(os.path.join(glob.escape(each), RECORD_DIR + "-*"))))]:
        floor = os.path.join(directory, SECOND_FILE)
        try:
            plan_, note = _read_json(os.path.join(directory, PLAN_FILE), ""), _read_json(os.path.join(directory, REFERENCE_FILE), "")
            if not (numerics.sha256s(plan_["model"]) == numerics.sha256s(doc["model"]) and all(plan_[key] == doc[key] for key in ("prompts", "thought_cap"))
                    and plan_["rules"]["kl"]["continuation_tokens"] == doc["rules"]["kl"]["continuation_tokens"]
                    and (note["engine"], note["tool"], note["build_stamp"]) == (doc["reference_engine"], tool, stamp)
                    and numerics.newer_than_tool([os.path.join(directory, file) for file in core], tool)):
                continue
            if second is not None and note.get("second") == second and os.path.exists(floor) and numerics.newer_than_tool([floor], tool):
                return directory, core + (SECOND_FILE,)
        except (NcNumericsError, OSError, KeyError, TypeError):  # no check, one whose files do not say what its reference is, or one whose reference is not whole
            continue
        found = found or (directory, core)
    return found


def _check_again(campaign: Campaign, name: str | None, why: str) -> None:
    """NcNumericsError unless `ncnumerics --again` may be run now: with a reason, for the phase's own record (a trial is made again under another name), while the phase is running, and
    while no job of the campaign runs (it would read the files that are moved)."""
    if not isinstance(why, str) or not why.strip():
        raise NcNumericsError("--again takes the reason why the record is made again, got none")
    if name is not None:
        raise NcNumericsError("--again makes the phase's own record again, and a trial has a name of its own (--name %s): plan the trial again under another name" % name)
    slug, status = campaign.state["slug"], campaign.phase_status("numerics")
    if status == "done":
        raise NcNumericsError("numerics is done: `scripts/overgear reopen %s numerics \"<why>\"` sets it back to running while adopt is not done, and then `--again` makes the record again" % slug)
    if status != "running":
        raise NcNumericsError("numerics is %s: there is no record of it to make again%s" % (status, "; run `ncnumerics` without --again" if status == "pending" else ""))
    if not os.path.isdir(directory_of(campaign.dir)):
        raise NcNumericsError("%s does not exist: there is no check to make again; run `ncnumerics` without --again" % directory_of(campaign.dir))
    job = campaign.running_job()
    if job:
        raise NcNumericsError("job %s of the campaign still runs and reads engine-numerics/: `scripts/overgear wait %s %s` first" % (job, slug, job))


def _put_aside(campaign: Campaign, directory: str, why: str) -> str:
    """Move the directory of the phase's check, with everything in it, to `engine-numerics-<n>` (the first number that is free: it is never deleted), and write the reason and what the
    old record said in the journal. Returns the new place."""
    number = 1
    while os.path.lexists("%s-%d" % (directory, number)):
        number += 1
    aside = "%s-%d" % (directory, number)
    old = "no record: the run did not finish"
    path = os.path.join(directory, RECORD_FILE)
    if os.path.exists(path):
        try:
            record = read_record(path)
            figures = record["figures"]
            found = ("no counted row" if figures is None else "%d counted rows of %d prompts, %s" % (figures["counted"], record["positions"]["of_prompts"], ", ".join(
                "the %s path %s (mean KL20 %s, top-1 %.1f %%, %d confident flips)" % (each, figures[each]["class"], _cell(figures[each]["engine"]["mean"]), figures[each]["engine"]["top1"],
                                                                                    figures[each]["engine"]["flips"]) for each in PATHS)))
            old = ("the record made %s%s: %s; the engine %s, the options %s" % (record["made"], " (a trial)" if record["trial"] else "", found, record["binary"]["sha256"][:12],
                                                                              json.dumps(record["options"], sort_keys=True))
                   + ("" if record["passed"] else "; it did not pass: %s" % "; ".join(record["why"])))
        except (NcNumericsError, KeyError, TypeError, ValueError) as error:
            old = "a record that cannot be read now (%s)" % error
    os.rename(directory, aside)
    campaign.journal("ncnumerics-again", "%s\nthe check is made again; the old directory is moved to %s (never deleted)\nthe old one held %s" % (why.strip(), aside, old))
    return aside


def trial_reasons(name: str | None, count: int, resolved: dict) -> list:
    """Why a check is a trial and no clearance: it has a name of its own, it has fewer prompts than the default, or a rule that it judges by is not the default."""
    reasons = []
    if name is not None:
        reasons.append("it has a name of its own (%s)" % name)
    if count < DEFAULT_PROMPTS:
        reasons.append("%d prompts, fewer than the %d of the default" % (count, DEFAULT_PROMPTS))
    changed = sorted(key for key, value in judged_rules(resolved["kl"]).items() if value != judged_rules()[key])
    if changed:
        reasons.append("%s %s from the default" % (", ".join(changed), "differs" if len(changed) == 1 else "differ"))
    return reasons


# ------------------------------------------------------------------ the run

class Check:
    """The state of one job: the campaign, the plan, the frozen rules, the engine's launch and the items of its runs, with the start of one run. `overgear.same` makes two of them for the two
    engines of a comparison, with a plan of its own (`arm`, `rules`, `options`, `kv`), a `label` for its notes and, for the older engine, the options that its `--help` names (`known`)."""

    def __init__(self, campaign: Campaign, config: dict, doc: dict, directory: str, root: str, note):
        self.campaign, self.config, self.doc, self.directory, self.root, self.note = campaign, config, doc, directory, root, note
        self.spec = series.spec_from_dict(doc["arm"])
        self.frozen = rules.fill(doc["rules"])  # a plan made before a key of the rules existed has its default, as a series frozen before it does (`series.freeze`, the duel)
        self.invariants = campaign.state["invariants"]
        self.files = self.invariants["files"]
        self.size = vocabulary(self.invariants["model"])
        self.command = "scripts/overgear ncnumerics-run %s%s" % (campaign.state["slug"], "" if doc["name"] is None else " --name " + doc["name"])  # what goes on from the files
        self.options = self.identity = self.launched = self.argv = self.depth = None
        self.items, self.list, self._dumps = [], "", {}
        # What a caller other than the phase's own run changes: the name that its status and notes carry, and the options of the engine's `--help` when the engine is an older build that is to be
        # given the arm's words that it knows (`same`: None gives it all of them).
        self.label, self.known = "ncnumerics", None

    def plan_launch(self, memory: bool) -> dict:
        """`planned_launch` of the plan's arm, with the memory left now judged when `memory` is true."""
        return planned_launch(self.spec, os.path.join(self.directory, ARM_DIR), self.config, self.root, self.invariants, memory)

    def prepare(self) -> None:
        """What the starts are made of, planned without the memory (the launcher's engine may still hold it): the engine (built with `--dump-list`: `check_patched`), its identity, its
        command line, the depth of the arm's drafts, the options and the K/V type. NcNumericsError when the configuration changed since the plan."""
        self.launched = self.plan_launch(False)
        check_patched(self.launched["exe"])
        self.identity = self.launched["identity"]
        self.argv = start_argv(self.launched, self.known)
        self.depth = drafts_depth(self.launched["args"])
        self.options = arm_options(self.config, self.spec)
        if self.options != self.doc["options"]:
            raise NcNumericsError("the options of the arm are not the plan's any more (%s): the configuration changed since the plan was made; delete %s and plan it again"
                                  % (_differences(self.doc["options"], self.options), self.directory))
        kv = launch_kv(self.launched["args"])
        if kv != self.doc["kv"]:
            raise NcNumericsError("the K/V cache type of the arm's start is not the plan's any more (%s was %s): the matrix chose another; delete %s and plan it again" % (kv, self.doc["kv"], self.directory))

    def set_items(self, prompts: list, long: dict) -> None:
        """Every run's items (`items`), once the reference's continuations exist, and the list that the engine is given for them."""
        self.items = items(prompts, long)
        self.list = list_text(self.items)
        self._dumps = {}

    # ---- the dumps

    def run_dir(self, run: int) -> str:
        return os.path.join(self.directory, STARTS_DIR, "run%d" % run)

    def expected(self, run: int) -> dict:
        """What the sidecar of a run must say for its dumps to be reused: the engine, the model's files, the run, the list (every item's name, ids and forced tokens), the options and the start's
        command line (`start_argv`: the words the engine was started with, which the matrix adds to the arm's options, a `--chunk` or a `--vram-reserve-gb`; the list and the directory of
        the dumps are not in)."""
        return {"engine": self.identity, "model": self.files, "run": run, "list_sha256": hashlib.sha256(self.list.encode("ascii")).hexdigest(), "options": self.options, "argv": self.argv,
                "vocabulary": self.size}

    def done(self, run: int) -> bool:
        """Whether the dumps of `run` are there and were made by the engine, model, list, options and command line of now (its sidecar says so); a run with another sidecar, with none (it was
        cut, or an item failed) or without a file of an item is not one to reuse (False: it is made again whole). NcNumericsError for a dump that the sidecar vouches for and that is cut or wrong (`dumps`)."""
        directory = self.run_dir(run)
        if not all(os.path.isfile(os.path.join(directory, item["name"], DUMPS[item["path"]][0] + suffix)) for item in self.items for suffix in (".bin", ".json")):
            return False
        try:
            with open(os.path.join(directory, SIDE_FILE), encoding="utf-8") as stream:
                found = json.load(stream)
        except (OSError, ValueError):
            return False
        if not isinstance(found, dict) or any(found.get(key) != value for key, value in self.expected(run).items()):
            return False
        try:
            self.dumps(run)
        except NcNumericsError as error:
            raise NcNumericsError("%s. The sidecar of %s vouches for this dump and the file is damaged (the sidecar is synced and the engine's file may not be, so a power loss can leave this): delete "
                                  "that directory, and `%s` makes that run again and no other" % (error, directory, self.command)) from None
        return True

    def dumps(self, run: int) -> dict:
        """The engine's rows of every item of `run`, `{(prompt, path): read_item's}`, read once."""
        if run not in self._dumps:
            self._dumps[run] = {(item["prompt"], item["path"]): self.read_item(run, item) for item in self.items}
        return self._dumps[run]

    def read_item(self, run: int, item: dict) -> dict:
        """The engine's rows of one item, `{"rows": {position: kl.Row}, "accepted": [...] | None, "text": [...] | None}`, by the position of the text they follow (the prompt's last token is
        position prompt - 1, and the rows before it are checked and not kept): a read item's dump has one row for each of its ids; a decode item's has one for each forced token, row r after the
        prompt and r forced tokens, and `accepted` says how many drafts of the window of each row were accepted before it. `text` is `text_lps` of the long prompt's read. NcNumericsError for a dump
        of another vocabulary than the model's, another number of rows than the item asked for, tokens that are not the forced ones, or more drafts accepted than the arm's depth."""
        directory = os.path.join(self.run_dir(run), item["name"])
        stem, key = DUMPS[item["path"]]
        last = item["prompt_len"] - 1
        if item["path"] == READ:
            rows, found = read_all(directory, last), None
        else:
            found = read_decode(directory)
            rows = {last + step: row for step, row in found["rows"].items()}
        with open(os.path.join(directory, stem + ".json"), encoding="utf-8") as stream:
            doc = json.load(stream)
        if doc["vocab"] != self.size:
            raise NcNumericsError("%s names a vocabulary of %r tokens, and the model's is %d: it is not a dump of this model" % (os.path.join(directory, stem + ".json"), doc["vocab"], self.size))
        if found is None:
            if doc[key] != len(item["ids"]):
                raise NcNumericsError("%s holds %d positions and the item has %d ids" % (os.path.join(directory, stem + ".bin"), doc[key], len(item["ids"])))
            return {"rows": rows, "accepted": None, "text": text_lps(directory, item["ids"]) if item["prompt"] == LONG_NAME else None}
        if found["tokens"] != item["force"]:
            raise NcNumericsError("%s: the engine took %d tokens for the %d forced ones, or others than them: the forced decode did not follow the continuation"
                                  % (os.path.join(directory, stem + ".json"), len(found["tokens"]), len(item["force"])))
        if max(found["accepted"]) > self.depth:
            raise NcNumericsError("%s: %d drafts accepted before a row, with a depth of %d" % (os.path.join(directory, stem + ".json"), max(found["accepted"]), self.depth))
        return {"rows": rows, "accepted": found["accepted"], "text": None}

    def start(self, run: int, rid, position: str) -> None:
        """One start of the engine, every item of `run`: the arm's launch planned again with the memory left now (the matrix refuses a start that leaves less RAM than its floor), the page
        cache of the model dropped, the engine started in its own process group with its `oom_score_adj` raised and a memory guard on it, and its dumps read and vouched for by the sidecar,
        which is written last. What an earlier start left in the directory is removed first. The group is stopped on any way out (an error, a timeout, a signal). NcNumericsError for an
        engine that exits with an error (it stops at the first item that fails), a dump that is missing, cut or wrong, an engine that the guard stopped or that does not finish in
        `START_TIMEOUT_S`."""
        launcher.check_held(rid)
        jobs.set_status("%s: start %s (run %d, %d items)" % (self.label, position, run, len(self.items)))
        series.wait_for_card(self.root, self.note)
        launch = self.plan_launch(True)
        if launch["identity"] != self.identity:
            raise NcNumericsError("the engine is not the one the run began with: the executable or the tree of its server changed meanwhile")
        if start_argv(launch, self.known) != self.argv:
            raise NcNumericsError("the engine's command line is not the one the run began with (%s): the matrix's plan changed meanwhile; run `%s` again"
                                  % (_say_words(self.argv, start_argv(launch), "the run began with it", "this start"), self.command))
        directory = self.run_dir(run)
        if os.path.isdir(directory):
            shutil.rmtree(directory)
        os.makedirs(directory)
        self._dumps.pop(run, None)
        list_path = os.path.join(directory, LIST_FILE)
        fsio.write_text(list_path, self.list)
        self.note("%s: start %s: run %d, %d items from one load, %d ids to read and %d forced tokens, %s" % (
            self.label, position, run, len(self.items), sum(len(item["ids"]) for item in self.items), sum(len(item["force"] or []) for item in self.items),
            "drafts of depth %d" % self.depth if self.depth else "no drafts"))
        gate.drop_model_cache(launch["drop_cache"])
        started = datetime.now().astimezone()
        self._run([launch["exe"]] + start_args(launch["args"], list_path, directory, self.known), launch, directory)
        ended = datetime.now().astimezone()
        try:
            self.dumps(run)
        except NcNumericsError as error:
            raise EngineFailed(str(error)) from None
        for name in os.listdir(directory):  # the block taps of the first pass (`--dump-taps`), about 100 MB that nothing reads
            if name.endswith(".bin"):
                os.unlink(os.path.join(directory, name))
        fsio.write_json(os.path.join(directory, SIDE_FILE), {**self.expected(run), "started": started.isoformat(timespec="seconds"), "seconds": round((ended - started).total_seconds(), 1)})

    def _run(self, argv: list, launch: dict, directory: str) -> None:
        """Run `argv` to its end and stop its whole process group, whatever the way out is."""
        guard_rules = self.frozen["guard"]
        with open(os.path.join(directory, ENGINE_LOG), "wb") as log:
            try:
                proc = subprocess.Popen(argv, env=launch["env"], cwd=launch["cwd"], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            except OSError as error:
                raise NcNumericsError("cannot start %s: %s" % (argv[0], error.strerror or error)) from None
            supervisor.raise_oom_score(proc.pid)  # as the supervisor does for an engine: the engine allocates its memory long after this, and the kernel kills it first
            guard = gate.Guard(proc.pid, self.root, mem_min_gib=guard_rules["mem_available_min_gib"], swap_in_max_mib_s=guard_rules["swap_in_max_mib_s"],
                               swap_in_window_s=guard_rules["swap_in_window_s"], swap_in_mem_gib=guard_rules["swap_in_mem_gib"], period_s=numerics.GUARD_PERIOD_S, log=self.note,
                               drop_files=launch["drop_cache"])
            guard.start()
            try:
                try:
                    code = proc.wait(timeout=START_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    raise EngineFailed("the engine did not finish in %g s: %s" % (START_TIMEOUT_S, numerics._tail(os.path.join(directory, ENGINE_LOG)))) from None
            finally:
                guard.stop()
                guard.join(guard.kill_grace_s + 5)
                arms.stop_group(proc, arms.KILL_GRACE_S)
        if guard.tripped:
            raise NcNumericsError("the engine was stopped by the memory guard: %s" % guard.reason)
        if code:
            raise EngineFailed("the engine exited %s: %s (%s)" % ("on signal %d" % -code if code < 0 else "with code %d" % code, os.path.join(directory, ENGINE_LOG),
                                                                    numerics._tail(os.path.join(directory, ENGINE_LOG))))


_ABSENT = object()


def _differences(old: dict, new: dict) -> str:
    """What differs between two dicts, key by key (`was ... and is ...`), a key that one lacks said so (`was missing`): a record made before a key of the options existed lacks it."""
    shown = lambda value: "missing" if value is _ABSENT else repr(value)  # noqa: E731
    return ", ".join("%s was %s and is %s" % (key, shown(old.get(key, _ABSENT)), shown(new.get(key, _ABSENT))) for key in sorted(set(old) | set(new))
                     if old.get(key, _ABSENT) != new.get(key, _ABSENT)) or "no key differs"


def _say_words(old: list, new: list, of_old: str = "the record", of_new: str = "the start") -> str:
    """What differs between two command lines: the words that only one has (`of_old` names the owner of the first, `of_new` of the second), or that they are the same words in another order."""
    before, after = collections.Counter(old) - collections.Counter(new), collections.Counter(new) - collections.Counter(old)
    if not before and not after:
        return "the same words in another order"
    return "only %s has %s, only %s has %s" % (of_old, json.dumps(sorted(before.elements())), of_new, json.dumps(sorted(after.elements())))


def _reference_note(directory: str, engine: str, tool: str, stamp: dict | None, second: str | None) -> dict:
    """`REFERENCE.json`, which says which tools made the reference and at which K/V type its second one was made (`second`: None for none): written before the first step of it, and compared
    with the tools of now at every later run (NcNumericsError when another build made the files that are there: they would be scored as the tools of now's)."""
    path = os.path.join(directory, REFERENCE_FILE)
    wanted = {"engine": engine, "tool": tool, "build_stamp": stamp, "second": second}
    if os.path.exists(path):
        found = _read_json(path, "")
        if found != wanted:
            raise NcNumericsError("%s says the reference was made by %s and the tools of now are %s: delete the reference's files (%s, %s, %s, %s, %s, %s) to make it again"
                                  % (path, json.dumps(found, sort_keys=True), json.dumps(wanted, sort_keys=True), numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE, SECOND_FILE,
                                     numerics.THINKING_FILE, REFERENCE_FILE))
        return found
    made = [file for file in (numerics.IDS_FILE, numerics.THINKING_FILE, numerics.GEN_FILE, numerics.REF_FILE, SECOND_FILE) if os.path.exists(os.path.join(directory, file))]
    if made:
        raise NcNumericsError("%s has %s and no %s: nothing says which tools made the reference, so it is not scored; delete them to make it again" % (directory, ", ".join(made), REFERENCE_FILE))
    os.makedirs(directory, exist_ok=True)
    fsio.write_json(path, wanted)
    return wanted


def limit_thought(directory: str, cap: int) -> dict:
    """`THINKING.json` of `directory` (`numerics.read_thinking`), after its `thought_tokens_max` is `cap` when the model thinks whatever the request says: the reference's continuation
    is `numerics.reference_steps`' to make, and it writes at most that many tokens of thought before the closing marker and the answer, so the cap is what the places need (`THOUGHT_CAP`) and not the numerics'
    1024. The record is written by the ids step; this changes the one field before `ref-gen.tsv` exists, and a `ref-gen.tsv` that was made with another cap is NcNumericsError (the
    continuations are the plan's to make again). Returns the record."""
    record = numerics.read_thinking(directory)
    if record["mode"] != thinking.FORCED or record["thought_tokens_max"] == cap:
        return record
    gen = os.path.join(directory, numerics.GEN_FILE)
    if os.path.exists(gen):
        raise NcNumericsError("%s was made with a cap of %d tokens of thought and the plan's is %d: delete it and %s to make the continuations again"
                              % (gen, record["thought_tokens_max"], cap, os.path.join(directory, numerics.REF_FILE)))
    record = {**record, "thought_tokens_max": cap}
    fsio.write_json(os.path.join(directory, numerics.THINKING_FILE), record)
    return record


def _memory_line(check: Check) -> str:
    """One line before the reference: the model that is read through mmap, MemAvailable and MemTotal inside the hold, and why the engine does not run beside it."""
    found = gate.meminfo(check.root)
    size = sum(entry["size"] for entry in check.files)
    line = ("ncnumerics: the reference's model is %.1f GiB in %d files, MemAvailable is %.1f GiB and MemTotal %.1f GiB, with the launcher's model stopped; the engine holds its experts "
            "in anonymous RAM, so it never runs beside the reference: every start is after it, and the matrix judges the RAM that is left before each one"
            % (size / gate.GIB, len(check.files), found["mem_available"] / gate.GIB, found["mem_total"] / gate.GIB))
    return line + "; " + duel.MMAP_NOTE if size > found["mem_available"] else line

def _score_input(directory: str, prompts: list) -> str:
    """The input of `ref_tool --mode score` (`score-in.tsv`: the name, the prompt's ids and the continuation of each prompt), made again from `ids.jsonl` when the file is not there (a
    directory whose reference was made before its floor was has its rows and not the input). Returns its path."""
    path = os.path.join(directory, numerics.SCORE_IN)
    if not os.path.exists(path):
        numerics._lines(path, [[row["name"], "0", numerics._ids_text(row["ids"]), numerics._ids_text(row["cont"]), "0"] for row in prompts])
    return path


def run(campaign: Campaign, config: dict, name: str | None = None, root: str = "/", note=print, held: bool | launcher.Hold = False) -> dict:
    """The job: make what is missing of the files of the plan, then the record. Returns the record (`ENGINE-NUMERICS.json`).

    The model that drives the job is refused first (`handoff.refuse_own_driver`, in the hold), the plan and its rules are read, the campaign's model files and the prompts are checked as
    the plan recorded them, and the arm is planned as the launcher would start it (`Check.prepare`, which reads the engine's `--help` again). Then, in one GPU hold taken only when
    something is missing (`series.gpu_hold`: the GPU lock, then the launcher's reservation), asking the launcher before each step whether it still holds the reservation
    (`launcher.check_held`; `launcher.LauncherError`, `reservation_lost`, stops the run with the files kept): the reference of the campaign's model on the CPU when its files are missing
    (`numerics.reference_steps`, then the same scores with the K/V cache at the arm's type, `ref-kv.tsv`, each with every GPU hidden and the memory guard of the rules), then each run (`RUNS`, one
    start of the engine with every item) whose dumps are not there from the same engine, model, list, options and command line (`Check.start`). The record is made from the files at every run, and a run with nothing missing takes no hold. With `held` the
    caller holds the GPU already (the batch runner's turn; its reservation, or `True` when there is no launcher): every step runs inside that hold, and none is taken here."""
    directory = directory_of(campaign.dir, name)
    slug = campaign.state["slug"]
    doc = read_plan(directory, slug, name)
    check = Check(campaign, config, doc, directory, root, note)
    numerics._check_files(check.files)
    prompts = numerics.load_prompts(doc["prompts"])
    tool = numerics.check_tool(doc["reference_engine"])
    stamp = reference_build(config, doc["reference_engine"])
    check.prepare()
    model = campaign.state["invariants"]["model"]
    second = doc["second_reference"]
    reference_made = _reference_note(directory, doc["reference_engine"], tool, stamp, second)

    def path(file: str) -> str:
        return os.path.join(directory, file)

    if not os.path.exists(path(LONG_FILE)):
        numerics._write_jsonl(path(LONG_FILE), [make_long(config, model, long_tokens(check.launched["args"]))])

    def pending() -> list:
        reference = read_reference(directory, second is not None, doc["prompts"])
        check_reference(reference["prompts"], reference["ref"], reference["second"], check.frozen["kl"])  # the floor is a floor, before any start
        check.set_items(reference["prompts"], read_prompts(path(LONG_FILE))[0])
        return [run_ for run_ in RUNS if not check.done(run_)]

    reference_files = (numerics.IDS_FILE, numerics.GEN_FILE, numerics.REF_FILE) + ((SECOND_FILE,) if second else ())
    missing = any(not os.path.exists(path(file)) for file in reference_files)
    todo = None if missing else pending()
    if missing or todo:
        with contextlib.nullcontext(held) if held else series.gpu_hold(campaign, config, "ncnumerics of %s" % slug, note) as rid:
            if missing:
                launcher.check_held(rid)
                note(_memory_line(check))
                guard = numerics.memory_guard(check.frozen["guard"], root, note)
                server = duel.server_argv(config, doc["reference_engine"], model)
                if not os.path.exists(path(numerics.IDS_FILE)):
                    jobs.set_status("ncnumerics: the ids")
                    note("ncnumerics: the ids of %d prompts, from llama-server on the CPU" % len(prompts))
                numerics.make_ids(server, prompts, path(numerics.IDS_FILE), numerics.CPU_ONLY_ENV, guard=guard, header_template=thinking.header_template(model))
                limit_thought(directory, doc["thought_cap"])  # after the record of the thinking is written and before the continuations, which read the cap from it
                rows = numerics.reference_steps("ncnumerics", tool, model, server, prompts, directory, check.frozen["kl"]["continuation_tokens"], guard, note,
                                                between=lambda: launcher.check_held(rid))
                if second:
                    launcher.check_held(rid)
                    jobs.set_status("ncnumerics: the reference at the K/V cache type %s" % second)
                    note("ncnumerics: the reference's distributions again with the K/V cache at %s, on the CPU: the floor that llama.cpp itself stands at" % second)
                    numerics.run_ref_tool(tool, ["--model", model, "--dev", "cpu", "--mode", "score", "--in", _score_input(directory, rows), "--ctk", second, "--ctv", second],
                                          numerics.CPU_ONLY_ENV, path(SECOND_FILE), guard=guard)
                todo = pending()
            for number, run_ in enumerate(todo, 1):
                check.start(run_, rid, "%d of %d" % (number, len(todo)))
    jobs.set_status("ncnumerics: the record")
    return write_record(campaign, doc, check, reference_made, directory)


def read_reference(directory: str, second: bool = False, plan_prompts: list | None = None) -> dict:
    """The reference's files of `directory`: `{"prompts": rows of ids.jsonl, "thinking", "ref" (numerics.reference_rows of ref.tsv), "second" (kl.read_rows of ref-kv.tsv when `second`, else None)}`.
    NcNumericsError for a prompt that a file has no row for, and for an `ids.jsonl` whose prompts are not the plan's (`plan_prompts`, the plan's `prompts`: a file with one prompt fewer
    would be judged on the others with the plan still naming all of them)."""
    rows = read_prompts(os.path.join(directory, numerics.IDS_FILE))
    if plan_prompts is not None and [row["file"] for row in rows] != [prompt["file"] for prompt in plan_prompts]:
        raise NcNumericsError("%s does not hold the prompts of the plan (%s): delete it (and the files made from it) to make it again" % (
            os.path.join(directory, numerics.IDS_FILE), ", ".join(prompt["file"] for prompt in plan_prompts)))
    record = numerics.read_thinking(directory)
    found = {"ref": numerics.reference_rows(os.path.join(directory, numerics.REF_FILE), rows, record), "second": kl.read_rows(os.path.join(directory, SECOND_FILE)) if second else None}
    for file, table in ((numerics.REF_FILE, found["ref"]), (SECOND_FILE, found["second"])):
        for row in rows:
            if table is not None and row["name"] not in table:
                raise NcNumericsError("%s has no row for the prompt %s" % (os.path.join(directory, file), row["name"]))
    return {"prompts": rows, "thinking": record, **found}


def write_record(campaign: Campaign, doc: dict, check: Check, reference_made: dict, directory: str) -> dict:
    """`ENGINE-NUMERICS.json` and `ENGINE-NUMERICS.md` of the directory, made from its files: every dump is read (each must be done by the engine of now: `Check.done`), judged
    (`judge`, and `judge_long` for the long prompt) and written with what ran. Returns the record."""
    second = doc["second_reference"]
    reference = read_reference(directory, second is not None, doc["prompts"])
    long = read_prompts(os.path.join(directory, LONG_FILE))[0]
    dumps = {path: {run: {} for run in RUNS} for path in PATHS}
    accepted, text = {run: {} for run in RUNS}, {}
    for run_ in RUNS:
        if not check.done(run_):
            raise NcNumericsError("the dumps of run %d are not there, or are not the engine's of now: run `%s` again" % (run_, check.command))
        for (prompt, path), found in check.dumps(run_).items():
            dumps[path][run_][prompt] = found["rows"]
            if path == DECODE:
                accepted[run_][prompt] = found["accepted"]
            elif found["text"] is not None:
                text[run_] = found["text"]
    kl_rules, args = check.frozen["kl"], check.launched["args"]
    judged = judge(reference["prompts"], reference["ref"], reference["second"], dumps, thinking.closes(reference["prompts"], reference["thinking"]), kl_rules, accepted, check.depth, draft_min_p(args))
    judged_long = judge_long(reference["prompts"], long, dumps, accepted, kl_rules, kv_init(args), text)
    found_limits = limits(kl_rules)
    why = reasons_of(judged, kl_rules, len(reference["prompts"])) + long_reasons(judged_long, kl_rules)
    launch = check.launched
    record = {"engine": ENGINE, "version": RECORD_VERSION, "slug": doc["slug"], "made": _now(), "trial": doc["trial"], "trial_reasons": doc["trial_reasons"], "passed": not why, "why": why,
              "model": doc["model"], "binary": {"sha256": check.identity, "exe": launch["exe"], "build_stamp": launch["build_stamp"]},
              "reference": {"engine": doc["reference_engine"], "tool": reference_made["tool"], "build_stamp": reference_made["build_stamp"],
                            "ids_sha256": _sha256_of(os.path.join(directory, numerics.IDS_FILE)), "rows_sha256": _sha256_of(os.path.join(directory, numerics.REF_FILE)),
                            "kv_type": second, "kv_rows_sha256": None if second is None else _sha256_of(os.path.join(directory, SECOND_FILE)),
                            "thinking": reference["thinking"]["mode"], "thought_cap": reference["thinking"]["thought_tokens_max"]},
              "options": check.options, "engine_argv": check.argv, "prompts": doc["prompts"],
              "positions": {"forced_above": found_limits["forced_above"], "of_prompts": len(reference["prompts"]), "counted": judged["counted"], "forced": judged["forced"],
                            "first": judged["first"], "judged_over": judged["judged_over"],
                            "unfinished": thinking.unfinished(reference["prompts"], reference["thinking"]),
                            "closed_here": thinking.closed_here(reference["prompts"], reference["thinking"]),
                            "unanswered": thinking.unanswered(reference["prompts"], reference["thinking"])},
              "starts": len(RUNS), "limits": found_limits, "rules": judged_rules(kl_rules), "judged_by": JUDGED_BY, "figures": judged["figures"], "windows": judged["windows"],
              "long": {**judged_long, "ids_sha256": _sha256_of(os.path.join(directory, LONG_FILE))}, "rows": judged["rows"], "worst": judged["worst"]}
    fsio.write_json(os.path.join(directory, RECORD_FILE), record)
    fsio.write_text(os.path.join(directory, REPORT_FILE), markdown(record))
    return record


# ------------------------------------------------------------------ a proof for the loop of `improve`

def made_record(campaign: Campaign, config: dict, name: str, root: str = "/", note=print) -> dict | None:
    """The record of the trial `name` as it was made, when it is there and was made by the engine, options and command line that a start of the plan's arm has now (`Check.prepare`), the same
    model files and this version of the check; None when there is none or it is of another engine or an older version, and `run` makes what is missing. Nothing is started or written.
    NcNumericsError for a plan that is not there or that the configuration has left behind."""
    directory = directory_of(campaign.dir, name)
    path = os.path.join(directory, RECORD_FILE)
    if not os.path.exists(path):
        return None
    check = Check(campaign, config, read_plan(directory, campaign.state["slug"], name), directory, root, note)
    check.prepare()
    try:
        record = read_record(path)
    except NcNumericsError:
        return None
    same = record["binary"]["sha256"] == check.identity and record["engine_argv"] == check.argv and record["options"] == check.options and record["model"] == check.files
    return record if same else None


def prove(campaign: Campaign, config: dict, arm_file: str, name: str, root: str = "/", note=print, held: bool | launcher.Hold = False) -> dict:
    """The record of the trial `name` for the arm in `arm_file`, made in this process and not by a job: `improve` is a job already, and each of its steps holds the GPU for itself (`run` takes
    the hold, and only when something is missing, and none when the caller has it: `held`). The trial is planned (`prepare`: the same checks as `ncnumerics`, the reference's files of an earlier check of the file taken) when it
    has no `PLAN.json`; one that has it must be the plan of this arm (NcNumericsError otherwise: the name was made for another). Then a record that is there and is of the engine of now is
    returned as it is (`made_record`), and else `run` goes on from the files: the reference, and the starts whose dumps are vouched for are not made again. The errors are `run`'s and
    `prepare`'s: `EngineFailed` for an engine that failed, the others for a check that could not be made, and the launcher's and the card's for the machine."""
    directory = directory_of(campaign.dir, name)
    if os.path.exists(os.path.join(directory, PLAN_FILE)):
        spec = start_arm(config, series.spec_file(arm_file, numerics.PLACEHOLDER_WORKLOADS, replace_workloads=True))
        if read_plan(directory, campaign.state["slug"], name)["arm"] != dataclasses.asdict(spec):
            raise NcNumericsError("%s is the plan of another arm than the one in %s: move that directory away and the check is planned again" % (os.path.join(directory, PLAN_FILE), arm_file))
    else:
        found = prepare(campaign, config, arm_file, name=name, root=root)
        if found["reused"]:
            note("ncnumerics: " + REUSED_LINE % found["reused"])
    return made_record(campaign, config, name, root, note) or run(campaign, config, name, root, note, held)


def figures_sentence(record: dict) -> str:
    """What a record says, in one sentence, for a place that only names it (`improve`): for a record that passed, each path's mean KL20 and top-1 rate with its floor's mean KL20 (`none`: the
    limits of an exact engine), the counted rows and the long prompt's class; for one that did not, its reasons."""
    if not record["passed"] or record["figures"] is None:
        return "; ".join(record["why"]) or "no reason is given"
    figures, long = record["figures"], record["long"]
    paths = ", ".join("the %s path has mean KL20 %.5f and top-1 %.1f %% (floor %s)" % (path, figures[path]["engine"]["mean"], figures[path]["engine"]["top1"],
                                                                                         "none" if figures[path]["floor"] is None else "%.5f" % figures[path]["floor"]["mean"]) for path in PATHS)
    return "%s, over %d counted rows of %d prompts, the long prompt %s" % (paths, figures["counted"], record["positions"]["of_prompts"], long["class"] or "has no row compared")


# ------------------------------------------------------------------ the record

def read_record(path: str) -> dict:
    """`ENGINE-NUMERICS.json` at `path`, after the check that it is one: NcNumericsError for a file that is not there, not JSON, of another engine, of another version (one that the starts of an
    earlier version of this check made) or without its keys."""
    record = _read_json(path, "")
    if isinstance(record, dict) and record.get("engine") == ENGINE and record.get("version") != RECORD_VERSION:
        raise NcNumericsError("%s is a record of an earlier version of this check (%s; this one reads %d): it was made by an earlier rule of this check (other starts of the engine, or another limit "
                              "of the long prompt's figure), so it clears nothing and the check is made again (a plan takes the reference's files from there)"
                              % (path, record.get("version", "it names none"), RECORD_VERSION))
    if (not isinstance(record, dict) or set(record) != set(RECORD_KEYS) or record["engine"] != ENGINE or record["version"] != RECORD_VERSION or not isinstance(record["passed"], bool)
            or not isinstance(record["trial"], bool)):
        raise NcNumericsError("%s is not an engine numerics record of %s" % (path, ENGINE))
    return record


def _limit_phrase(part: dict, found: dict) -> str:
    """The limits that a figure (`{"floor": ...}` of a path, a bucket or a group) was judged by, in words, from the record's `limits`."""
    floor = part["floor"]
    if floor is None:
        return "mean KL20 at most %g and top-1 at least %g %%, the limits of an exact engine (no floor)" % (found["kl20_mean_max"], found["top1_pct_min"])
    return "mean KL20 and p95 at most %g times the floor's (%.5f, %.5f), top-1 at most %g points under its %.1f %%" % (found["floor_within"], floor["mean"], floor["p95"], found["floor_top1_points"],
                                                                                                                      floor["top1"])


def checks(record: dict) -> list:
    """The checks that the record's figures make, as `[{"check", "figure", "limit", "failed"}]`: each path against its floor (or against the limits of an exact engine), each path's KL
    over the 20 likeliest ids and one bucket for the rest, the decode path's rows behind an accepted draft, each path's confident flips against the floor's rows, then the long prompt's decode
    path against the engine's own read path and the engine's two runs of it against each other. A check failed when the path is not `within` or its flips fail (`flips_failed`): the verdict is the one that was made when the figures were."""
    figures, found = record["figures"], record["limits"]
    result = []
    for path in PATHS:
        engine = figures[path]["engine"]
        result.append({"check": "%s path" % path, "figure": "mean KL20 %.5f, p95 %.5f, top-1 %.1f %%, %s" % (engine["mean"], engine["p95"], engine["top1"], figures[path]["class"]),
                       "limit": _limit_phrase(figures[path], found), "failed": figures[path]["class"] != "within"})
    for path in PATHS:
        bucket = figures[path]["bucket"]
        result.append({"check": "%s path's mass beyond the 20 likeliest ids" % path, "figure": "KL over those ids and one bucket %.5f, p95 %.5f, %s" % (bucket["engine"]["mean"], bucket["engine"]["p95"], bucket["class"]),
                       "limit": _limit_phrase(bucket, found), "failed": bucket["class"] != "within"})
    behind = figures[DECODE].get("behind")
    if behind is not None:
        result.append({"check": "decode path's rows behind an accepted draft", "figure": "mean KL20 %.5f, p95 %.5f, top-1 %.1f %%, %s" % (behind["engine"]["mean"], behind["engine"]["p95"], behind["engine"]["top1"],
                                                                                                                                      behind["class"]),
                       "limit": _limit_phrase(behind, found), "failed": behind["class"] != "within"})
    for path in PATHS:
        flips = figures["flips"][path]
        result.append({"check": "confident flips of the %s path" % path,
                       "figure": ("%d in a run" % flips["engine"]) if flips["floor"] is None else "%g a run against the floor's %g, more by %g, interval %g to %g" % (flips["arm"], flips["base"], flips["diff"],
                                                                                                                                                   flips["low"], flips["high"]),
                       "limit": "none (no floor)" if flips["floor"] is None else "the low end of the 95 %% interval of the difference from the floor's flips not above 0",
                       "failed": flips_failed(flips)})
    long = record["long"]
    if long["class"] is not None:
        result.append({"check": "long prompt's decode path against the engine's own read path", "figure": _long_figure(long), "limit": _long_limit(long, found), "failed": long["class"] != "within"})
        result.append({"check": "long prompt's two runs against each other", "figure": "%s, %s" % (_repeat_figure(long), long["repeat_class"]), "limit": _repeat_limit(long, found),
                       "failed": long["repeat_class"] != "within"})
    return result


def _by_figures(record: dict) -> bool:
    """Whether a record that did not pass failed by its figures alone: it has reasons, and each begins with a word of `FIGURE_REASONS` (`figure_reasons`), none the count of rows or
    another that the run wrote itself."""
    return bool(record["why"]) and all(reason.startswith(FIGURE_REASONS) for reason in record["why"])


def _checks_text(record: dict) -> str:
    """`checks` in one sentence: the checks that failed with their figures against their limits, then the others with theirs."""
    def part(check: dict) -> str:
        return "%s %s (%s)" % (check["check"], check["figure"], check["limit"])

    found = checks(record)
    failed, within = [part(check) for check in found if check["failed"]], [part(check) for check in found if not check["failed"]]
    return "failed: %s; within: %s" % (", ".join(failed) or "none", ", ".join(within) or "none")


def _asked(record: dict, path: str) -> str:
    """The record that `adopt` reads and did not pass, as the user is to be shown it: where it is, when it was made (the time that `--engine-numerics-of` is given, which
    `ENGINE-NUMERICS.md` prints), why it did not pass and its checks with their figures and limits."""
    return "the engine's numerics record %s, made %s, did not pass: %s. Its checks, %s." % (path, record["made"], "; ".join(record["why"]) or "no reason is given", _checks_text(record))


def require(campaign: Campaign, config: dict, spec: arms.ArmSpec, owner_ok: str | None = None, owner_of: str | None = None, root: str = "/") -> dict:
    """The record of the campaign's own check (`engine-numerics/`), when it clears the arm `spec` that `adopt` is asked to adopt; NcNumericsError otherwise, saying which of these
    is the case. `adopt` calls it for an arm of this engine: the engine is not adopted on its speed alone. The record must not be a trial, must be of the model's files as the campaign
    records them, made by the engine that is configured now (`engine_identity`), judged by the limits and rules of `rules.DEFAULTS`, with the options of the adopted arm
    (`arm_options`) and the command line that a start of it has now (`planned_launch` of the arm on the machine `root` reads, `start_argv`: the matrix's `--chunk` and
    `--vram-reserve-gb` are in it, and so are the drafts' depth and the K/V type), on reference files that are still those whose digests it holds (the floor's and the long prompt's too),
    and have `min_counted` counted rows: each of these refuses whatever `owner_ok` says. Then it must say `passed`.

    `owner_ok` is the user's own words that the model is installed on a record that did not pass, and `owner_of` the time at which the record he read was made (its `made`, which
    `ENGINE-NUMERICS.md` prints and the refusal below gives): words are about one record, so they are accepted only for the record that was made at that time, and a record that was
    made again since (`ncnumerics --again`, or `ncnumerics-run` again) needs the user asked again with its figures. A record that did not pass by its figures alone is refused without
    the words, in a sentence that gives the figures against their limits and names the flags, and is returned with them: a copy of the record with the words under `OWNER_OK_KEY` (the
    file is not changed: it stays what was measured). A record that did not pass for another reason is refused with them too, and so is a record that passed, which needs none: the
    words are recorded only where they decided something. Empty words, and a time with no words, are refused."""
    if owner_ok is not None and not owner_ok.strip():
        raise NcNumericsError("the user's words that accept the engine's numerics record are empty: give the user's own words")
    if owner_of is not None and owner_ok is None:
        raise NcNumericsError("--engine-numerics-of says which record the user's words were given for, and there are no words: give both, or none")
    if owner_of is not None and not owner_of.strip():
        raise NcNumericsError("--engine-numerics-of takes the time at which the record that the user read was made, got none")
    path = record_path(campaign.dir)
    slug = campaign.state["slug"]
    if not os.path.exists(path):
        raise NcNumericsError("strata-nemochonk has no numerics record (%s): its distributions have not been compared with the reference. Run `scripts/overgear ncnumerics %s --arm "
                              "<arm.json>` (overgear/docs/procedure/09-numerics.md)" % (path, slug))
    record = read_record(path)
    again = ("make it again for the arm that is adopted: %s`scripts/overgear ncnumerics %s --arm <arm.json> --again \"<why>\"`"
             % ("`scripts/overgear reopen %s numerics \"<why>\"`, then " % slug if campaign.phase_status("numerics") == "done" else "", slug))
    if record["trial"]:
        raise NcNumericsError("the engine's numerics record %s is a trial (%s): it clears nothing; %s" % (path, "; ".join(record["trial_reasons"]) or "no reason is given", again))
    if record["model"] != campaign.state["invariants"]["files"]:
        raise NcNumericsError("the engine's numerics record %s judged another model file than the campaign's: %s" % (path, again))
    if record["binary"]["sha256"] != engine_identity(config):
        raise NcNumericsError("the engine's numerics record %s judged another engine (the executable or the tree of the Python server has changed since): %s" % (path, again))
    if record["limits"] != limits() or record["rules"] != judged_rules():
        raise NcNumericsError("the engine's numerics record %s was judged by other limits or rules than the rules' own (%s): %s"
                              % (path, _differences({**record["limits"], **record["rules"]}, {**limits(), **judged_rules()}), again))
    options = arm_options(config, spec)
    if record["options"] != options:
        raise NcNumericsError("the engine's numerics record %s was made with other options than the adopted arm's (%s): %s" % (path, _differences(record["options"], options), again))
    directory = directory_of(campaign.dir)
    launch = planned_launch(spec, os.path.join(directory, ARM_DIR), config, root, campaign.state["invariants"], False)
    argv = start_argv(launch)
    if record["engine_argv"] != argv:
        raise NcNumericsError("the engine's numerics record %s was made with another command line than the adopted arm's start has now (%s): %s" % (path, _say_words(record["engine_argv"], argv), again))
    second = second_type(launch_kv(launch["args"]))
    if record["reference"]["kv_type"] != second:
        raise NcNumericsError("the engine's numerics record %s has a floor at the K/V cache type %s and the adopted arm's start has %s: %s" % (path, record["reference"]["kv_type"], second, again))
    digests = record["reference"]
    for file, digest in [(numerics.IDS_FILE, digests["ids_sha256"]), (numerics.REF_FILE, digests["rows_sha256"])] + ([(SECOND_FILE, digests["kv_rows_sha256"])] if second else []) + [
            (LONG_FILE, record["long"]["ids_sha256"])]:
        try:
            found = _sha256_of(os.path.join(directory, file))
        except OSError as error:
            raise NcNumericsError("%s: the reference's %s cannot be read (%s): the record names it" % (path, file, error.strerror or error)) from None
        if found != digest:
            raise NcNumericsError("the engine's numerics record %s names a reference whose %s is not the one in %s now: %s" % (path, file, directory, again))
    counted = (record["figures"] or {}).get("counted", 0)
    if counted < record["limits"]["min_counted"] or {sum(row["counted"] for row in record["rows"] if row["path"] == each) for each in PATHS} - {counted}:
        raise NcNumericsError("the engine's numerics record %s has fewer than %d counted rows on each path (it says %d)" % (path, record["limits"]["min_counted"], counted))
    if record["passed"]:
        if owner_ok is not None:
            raise NcNumericsError("the engine's numerics record %s passed, so no words of the user's are needed, and a record carries none that decided nothing: run `adopt` without "
                                  "--engine-numerics-ok" % path)
        return record
    if not _by_figures(record):
        raise NcNumericsError("the engine's numerics record %s, made %s, did not pass: %s. That is not a failure of its figures alone, which are all that the user's words can accept"
                              % (path, record["made"], "; ".join(record["why"]) or "no reason is given"))
    command = ("`scripts/overgear adopt %s --arm <arm.json> --engine-numerics-ok \"<the user's words>\" --engine-numerics-of %s`" % (slug, record["made"]))
    if owner_ok is None:
        raise NcNumericsError("%s The limits were fixed before the run and are not changed after a measurement; the user, who reads these figures (`ENGINE-NUMERICS.md` of the record, made %s), "
                              "may say that the model is installed on them: %s. The words are the user's own and are recorded verbatim, with the time of the record they were given for: "
                              "ask the user and quote the answer, never write them" % (_asked(record, path), record["made"], command))
    if owner_of is None:
        raise NcNumericsError("the user's words are about a record, and --engine-numerics-ok was given with no --engine-numerics-of. %s Ask the user with these figures if they did not read "
                              "this record, and give the time of the record that they read with their words: %s" % (_asked(record, path), command))
    if owner_of.strip() != record["made"]:
        raise NcNumericsError("the user's words were given for the record made %s, and the record that adopt reads was made %s: the words of one record do not accept the figures of another. "
                              "%s Ask the user again with these figures, then give %s" % (owner_of.strip(), record["made"], _asked(record, path), command))
    return {**record, OWNER_OK_KEY: owner_ok}


def _path_sentence(record: dict, path: str) -> str:
    """What one path of the record says in a line: its figures, its floor and its class, and the figures that KL20 does not see (the mass that the engine, the reference and the floor give
    beyond the reference's 20 likeliest ids, the change of the log-probability of the reference's own token, the KL over those ids and one bucket for the rest)."""
    figures = record["figures"][path]
    engine, floor, kv, bucket = figures["engine"], figures["floor"], record["reference"]["kv_type"], figures["bucket"]
    against = ("against its floor, mean KL20 %.5f and top-1 %.1f %% (llama.cpp's CPU path with the K/V cache at %s, the same rows against the f16 one)" % (floor["mean"], floor["top1"], kv)
               if floor is not None else "against the limits of an exact engine, no floor (the K/V cache is not quantized: there is no second reference)")
    mass = ("mass beyond the 20 likeliest ids %.3f (the reference's %.3f%s), the reference's own token moved by %.4f nats, the KL over those ids and one bucket for the rest %.5f: %s"
            % (engine["outside_mass"], engine["ref_outside_mass"], "" if floor is None else ", the floor's %.3f" % floor["outside_mass"], engine["target_lp_change"], bucket["engine"]["mean"],
               bucket["class"]))
    return "mean KL20 %.5f, top-1 %.1f %%, %s: %s; %s" % (engine["mean"], engine["top1"], against, figures["class"], mass)


def _windows_words(windows: dict) -> str:
    """Which verify windows the decode path ran, from the record's `windows` of an arm with drafts."""
    if windows["min_p"] is not None:
        return "the verify windows that the arm's own start makes (`--mtp-min-p %g`: drafts while the product of their probabilities is at least that, up to %d)" % (windows["min_p"], windows["depth"])
    return "the verify windows of the arm's drafts at a fixed depth of %d (`--mtp-adaptive 0`)" % windows["depth"]


def _long_sentence(long: dict) -> str:
    """What the record says of the long prompt in a line, with what the comparison is."""
    what = "a prompt of %d tokens, which no reference reads, its decode path against the engine's own read of the same positions (a consistency check)" % long["tokens"]
    return "%s: %s" % (what, "no row was compared" if long["class"] is None else _long_figure(long))


def _windows_sentence(record: dict) -> str:
    """What the record says of the drafts of the decode path: the depth and the judged rows behind an accepted draft (and how they compare with the floor on the same rows), or that the arm
    has none."""
    windows, behind = record["windows"], record["figures"][DECODE].get("behind")
    if not windows["depth"]:
        return "one token a step, the arm has no drafts"
    group = "no row behind an accepted draft was compared" if behind is None else "the rows behind an accepted draft: mean KL20 %.5f, top-1 %.1f %%, %s" % (
        behind["engine"]["mean"], behind["engine"]["top1"], behind["class"])
    return "one token a step and %s, %s of %s judged rows behind an accepted draft; %s" % (
        _windows_words(windows), " and ".join(str(each["behind_accepted_draft"]) for each in windows["runs"]), " and ".join(str(each["rows"]) for each in windows["runs"]), group)


def _closed_text(record: dict) -> str:
    """`thinking.closed_text` of the record, "" when no thought that `ref_tool` closed has an answer after it (a record that was made before it closed any does not say, and is read as it is)."""
    closed = thinking.answered_here(record["positions"]) if "closed_here" in record["positions"] else []
    return thinking.closed_text(len(closed), record["positions"]["of_prompts"], record["reference"]["thought_cap"]) if closed else ""


def record_line(record: dict) -> str:
    """The line of the record that `adopt` writes in docs/amd-rdna3.md for this engine, from the record that `require` returned: what was compared and what it showed. For a record
    that `require` accepted on the user's words (`OWNER_OK_KEY`) it begins with NOT PASSED, says which check failed with its figure and its limit and the others with theirs, and
    gives the user's words verbatim in quotes, and the time of the record they were given for, before it says what was compared. The line says which two paths were compared (the read
    path, one pass over the prompt and the continuation, and the decode path with its drafts or none) and what the engine's own spread from run to run was."""
    figures = record["figures"]
    where = "%d counted rows on each of two paths, over %d prompts (every position of the reference's continuation, %s), two runs each" % (
        figures["counted"], record["positions"]["of_prompts"], "forced ones in, as the exact limits were set" if record["positions"]["judged_over"] == OVER_EVERY else "but the ones that it forces")
    if closed := _closed_text(record):
        where += "; " + closed
    paths = "read path (one pass over the prompt and the continuation): %s; decode path (%s): %s" % (_path_sentence(record, READ), _windows_sentence(record), _path_sentence(record, DECODE))
    spread = "the engine against itself from run to run: mean KL20 %.5f and top-1 %.1f %% on the read path, %.5f and %.1f %% on the decode path" % (
        figures["spread"]["read"]["mean_kl20"], figures["spread"]["read"]["top1_pct"], figures["spread"]["decode"]["mean_kl20"], figures["spread"]["decode"]["top1_pct"])
    who = "%s; the reference by %s (%s), the engine %s, %d starts" % (_long_sentence(record["long"]), record["reference"]["engine"], record["reference"]["rows_sha256"][:12], record["binary"]["sha256"][:12], record["starts"])
    words = record.get(OWNER_OK_KEY)
    if words is not None:
        return ("NOT PASSED, %s. The user's words, verbatim: \"%s\", given for the record made %s. The engine against the CPU reference of llama.cpp (`overgear.ncnumerics`): %s; %s; %s; %s."
                % (_checks_text(record), words, record["made"], where, paths, spread, who))
    return ("the engine against the CPU reference of llama.cpp (`overgear.ncnumerics`): %s; %s; %s; %d confident flips on the read path and %d on the decode path (the floor's: %s); %s."
            % (where, paths, spread, figures["flips"]["read"]["engine"], figures["flips"]["decode"]["engine"],
               "no floor" if figures["flips"]["read"]["floor"] is None else "%d and %d" % (figures["flips"]["read"]["floor"], figures["flips"]["decode"]["floor"]), who))


def _cell(value, places: int = 5) -> str:
    return "-" if value is None else "%.*f" % (places, value) if isinstance(value, float) else str(value)


def _long_lines(record: dict) -> list:
    """The long prompt's part of `ENGINE-NUMERICS.md`: what was compared and what that is, the figure between the paths and its limit, the engine's run-to-run figure and its limit, and the log-probability of the text."""
    long = record["long"]
    lines = ["", "**The long prompt** (the first %d tokens of `%s`, then %d forced; %s): %s. No reference reads a prompt of this length here, so this is a consistency check and not a reference: the two "
                 "paths are two computations of one thing, and what both get wrong in the same way does not show." % (
                     long["tokens"], long["file"], long["forced_tokens"], "the whole context has its memory from the start" if long["kv_init"] is None else
                     "the memory of the context begins at %d tokens (`--kv-init`) and %s" % (long["kv_init"], "grew" if long["tokens"] > long["kv_init"] else "did not grow"), long["check"])]
    if long["class"] is not None:
        lines += ["", "- the paths against each other: %s; the limits: %s" % (_long_figure(long), _long_limit(long, record["limits"])),
                  "- the engine against itself from run to run on the same rows (run 2 against run 1): %s; %s, where the limits are %s" % (
                      "; ".join("%s path mean KL20 %s, p95 %s, top-1 %.1f %%, %d confident flips" % (path, _cell(long["repeat"][path]["mean"]), _cell(long["repeat"][path]["p95"]),
                                                                                                     long["repeat"][path]["top1"], long["repeat"][path]["flips"]) for path in PATHS),
                      long["repeat_class"], _repeat_limit(long, record["limits"])),
                  "- rows behind an accepted draft: %s" % " and ".join(map(str, long["behind_accepted_draft"]))]
    else:
        lines += ["", "- no row was compared"]
    return lines + ["- the mean log-probability that the read gives to the text's own next token (not judged; a context that is lost shows as a fall): %s" % "; ".join(
        "tokens %d to %d: %s" % (each["from"], each["to"], ", ".join(_cell(value, 3) for value in each["runs"])) for each in long["text_lp"])]


def markdown(record: dict) -> str:
    """`ENGINE-NUMERICS.md`: the verdict, the two paths against their floor, the engine's spread and drafts, the table of every prompt and the worst rows."""
    lines = ["# strata-nemochonk against llama.cpp on the CPU: %s" % record["slug"], "",
             "**%s%s.** Made %s by the engine %s (`%s`) against the reference of %s (`ids` %s, `rows` %s%s)." % (
                 "PASSED" if record["passed"] else "NOT PASSED", " (a trial: %s)" % "; ".join(record["trial_reasons"]) if record["trial"] else "", record["made"],
                 record["binary"]["sha256"][:12], record["binary"]["exe"], record["reference"]["engine"], record["reference"]["ids_sha256"][:12], record["reference"]["rows_sha256"][:12],
                 "" if record["reference"]["kv_type"] is None else ", the floor `ref-kv.tsv` at the K/V cache type %s %s" % (record["reference"]["kv_type"], record["reference"]["kv_rows_sha256"][:12])), ""]
    if record["why"]:
        lines += ["Why not: " + "; ".join(record["why"]) + ".", ""]
    figures = record["figures"]
    if figures is not None:
        over = record["positions"]["judged_over"]
        lines += ["%d counted rows on each path (%s; the reference forces %d positions and %d first positions are in no figure); every item in two runs, each a start of the engine. Judged by %s." % (
            figures["counted"], over, record["positions"]["forced"], record["positions"]["first"], record["judged_by"]), ""]
        if closed := _closed_text(record):
            lines += ["The reference: %s." % closed, ""]
        unfinished, unanswered = record["positions"]["unfinished"], record["positions"]["unanswered"]
        if unfinished:
            lines += ["%d of the %d thoughts never closed (%s): their answer is not scored, and %s." % (
                len(unfinished), record["positions"]["of_prompts"], ", ".join(unfinished),
                "every row is thought" if len(unfinished) + len(unanswered) == record["positions"]["of_prompts"] else "the rows after a thought that closed are answer"), ""]
        if unanswered:
            lines += ["%s." % thinking.unanswered_text(unanswered), ""]
        lines += ["| path | engine mean KL20 | p95 | top-1 | floor mean KL20 | p95 | top-1 | class | confident flips: engine, floor, the interval of the difference | run 1 vs run 2: KL20, top-1 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for path in PATHS:
            engine, floor, flips = figures[path]["engine"], figures[path]["floor"], figures["flips"][path]
            lines.append("| %s | %s | %s | %.2f %% | %s | %s | %s | %s | %d, %s, %s | %s, %.2f %% |" % (
                path, _cell(engine["mean"]), _cell(engine["p95"]), engine["top1"], _cell(None if floor is None else floor["mean"]), _cell(None if floor is None else floor["p95"]),
                "-" if floor is None else "%.2f %%" % floor["top1"], figures[path]["class"], flips["engine"], "-" if floor is None else flips["floor"],
                "none allowed" if flips["floor"] is None else "%g to %g" % (flips["low"], flips["high"]), _cell(figures["spread"][path]["mean_kl20"]), figures["spread"][path]["top1_pct"]))
        lines += ["", "The engine's figure is the mean of its two runs (`runs` of the JSON has each); its confident flips are the most of either run, judged by `kl.flip_difference` of both runs against the "
                      "floor's rows. %s" % (
            "The floor is llama.cpp's own CPU path with the K/V cache at %s, the same rows, against the f16 reference." % record["reference"]["kv_type"] if record["reference"]["kv_type"]
            else "The K/V cache is not quantized: there is no second reference and no floor (bf16 is treated as exact, and q8_0's floor was never measured), and the limits of an exact engine "
                 "apply."), ""]
        lines += ["What KL20 does not see (it renormalises over the reference's 20 likeliest ids): the mass beyond them, the move of the reference's own token, and a KL over those ids and one bucket "
                  "for the rest, judged by the same floor rule.", "", "| path | mass beyond the 20 ids: engine | reference | floor | reference's token moved: engine | floor | bucket KL: engine | p95 | floor | class |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for path in PATHS:
            engine, floor, bucket = figures[path]["engine"], figures[path]["floor"], figures[path]["bucket"]
            lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                path, _cell(engine["outside_mass"], 4), _cell(engine["ref_outside_mass"], 4), _cell(None if floor is None else floor["outside_mass"], 4), _cell(engine["target_lp_change"], 4),
                _cell(None if floor is None else floor["target_lp_change"], 4), _cell(bucket["engine"]["mean"]), _cell(bucket["engine"]["p95"]),
                _cell(None if bucket["floor"] is None else bucket["floor"]["mean"]), bucket["class"]))
        windows = record["windows"]
        lines += ["", "Decode path: %s." % ("one token a step, the arm has no drafts" if not windows["depth"] else
                                           "%s, at least %d judged rows behind an accepted draft in each run; %s" % (
                                               _windows_words(windows), record["rules"]["kl.window_rows_min"], "; ".join(
                                                   "run %d: %d judged rows, %d behind an accepted draft, %d first of a window" % (each["run"], each["rows"], each["behind_accepted_draft"], each["first_of_window"])
                                                   for each in windows["runs"]))), ""]
        if windows["depth"]:
            lines += ["| rows of the decode path | engine mean KL20 | p95 | top-1 | floor on the same rows: mean KL20 | p95 | top-1 | class |", "|---|---|---|---|---|---|---|---|"]
            for key, name in (("behind", "behind an accepted draft (judged)"), ("first", "first of a window")):
                group = figures[DECODE].get(key)
                if group is None:
                    lines.append("| %s | no row | | | | | | |" % name)
                    continue
                floor = group["floor"]
                lines.append("| %s | %s | %s | %.2f %% | %s | %s | %s | %s |" % (name, _cell(group["engine"]["mean"]), _cell(group["engine"]["p95"]), group["engine"]["top1"],
                                                                            _cell(None if floor is None else floor["mean"]), _cell(None if floor is None else floor["p95"]),
                                                                            "-" if floor is None else "%.2f %%" % floor["top1"], group["class"]))
            lines.append("")
        for path in PATHS:
            for part, found in figures[path]["engine"]["by_part"].items():
                lines.append("- %s path, %s: %d rows, mean KL20 %s, top-1 %.1f %%, %d flips" % (path, part, found["n"], _cell(found["mean_kl20"]), found["top1_pct"], found["flips"]))
        lines += _long_lines(record)
        lines += ["", "| prompt | path | counted | mean KL20 | top-1 | flips | run to run KL20 | floor mean KL20 | floor top-1 |", "|---|---|---|---|---|---|---|---|---|"]
        for row in record["rows"]:
            lines.append("| %s | %s | %d | %s | %.1f %% | %d | %s | %s | %s |" % (row["prompt"], row["path"], row["counted"], _cell(row["mean_kl20"]), row["top1_pct"], row["flips"], _cell(row["spread_kl20"]),
                                                                              _cell(row["floor_mean_kl20"]), "-" if row["floor_top1_pct"] is None else "%.1f %%" % row["floor_top1_pct"]))
        lines += ["", "The %d worst rows of each path (the mean of the two runs):" % WORST_ROWS, "", "| prompt | path | k | reference top-1 p | margin (nats) | argmax (reference; run 1, run 2) | KL20 | flip |",
                  "|---|---|---|---|---|---|---|---|"]
        for row in record["worst"]:
            lines.append("| %s | %s | %d | %s | %s | %d; %d, %d | %s | %s |" % (row["prompt"], row["path"], row["k"], _cell(row["ref_top1_p"], 6), _cell(row["ref_margin_nats"], 3), row["ref_argmax"],
                                                                                  row["engine_argmax"][0], row["engine_argmax"][1], _cell(row["kl20"]), "yes" if row["flip"] else "no"))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ commands

def _cmd_ncnumerics(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    if args.again is not None:
        refuse_under_executor("ncnumerics --again")  # it sets the check of a phase aside: a call of Claude's
    found = plan(campaign, firemine_config.load(), args.arm, args.prompts, args.name, args.engine, series.rule_overrides(args), root=args.root, again=args.again)
    if found["aside"]:
        print("moved the old check aside, never deleted: %s" % found["aside"])
    print("planned the numerics of the engine: arm %s, %d prompts, the reference by the tools of %s%s" % (found["arm"], found["prompts"], found["reference_engine"],
                                                                                                        " (a trial: it clears nothing)" if found["trial"] else ""))
    if found["reused"]:
        print(REUSED_LINE % found["reused"])
    print("file: %s" % os.path.join(found["directory"], PLAN_FILE))
    for arm, why in found["warnings"].items():
        print(phases.memory_warning("arm %s: %s" % (arm, why)))
    jobs.announce(campaign, found["job"])
    return 0


def _cmd_run(args) -> int:
    campaign = Campaign.open(paths.campaign_root(), args.slug)
    with jobs.sigterm_unwinds():  # a kill stops the engine and the reference's tools by their groups, and lets the lock and the reservation go
        record = run(campaign, firemine_config.load(), args.name, root=args.root, note=_say)
    directory = directory_of(campaign.dir, args.name)
    with open(os.path.join(directory, REPORT_FILE), encoding="utf-8") as stream:
        print(stream.read())
    for file in (RECORD_FILE, REPORT_FILE):
        print("file: %s" % os.path.join(directory, file))
    if args.name is None and record["passed"]:  # a trial is no phase: nothing of the campaign's procedure follows it
        print("next: scripts/overgear decide %s numerics \"<what you decided>\"" % args.slug)
    return 0 if record["passed"] else numerics.NOT_PASSED_CODE


EXIT_CODES = ("exit code 0: finished and the record passed. 5: finished, ENGINE-NUMERICS.md is written, and the record did not pass (recorded `failed` as a job: read it). 1: an error "
              "(a message on stderr): `scripts/overgear run <slug> -- ncnumerics-run <slug>` goes on from the files.")


def register(subparsers) -> None:
    nc = cli.add_command(subparsers, "ncnumerics", "phase 9 of a strata-nemochonk campaign: the engine against llama.cpp on the CPU, on every position and on both paths (reading and generating), as a job", cli.guarded(_cmd_ncnumerics, ERRORS))
    nc.add_argument("slug")
    nc.add_argument("--arm", required=True, metavar="arm.json", help="the arm that will be adopted, a JSON object with the fields of an ArmSpec (its workloads are not used)")
    nc.add_argument("--prompts", type=int, metavar="N", help="how many of the plan's prompts, spread over them in order (default %d); fewer than that is a trial, which needs --name" % DEFAULT_PROMPTS)
    nc.add_argument("--name", metavar="WORD", help="a trial of its own, in engine-numerics-WORD, which is no phase and which `adopt` does not take; `ncnumerics-run --name` reads it")
    nc.add_argument("--again", metavar="WHY", help="make the phase's own record again, for the reason given: the directory engine-numerics is moved aside to engine-numerics-<n> (never deleted), the "
                                                   "reason and the old record's figures go to the journal, and the check is planned anew; the phase must be running (`reopen <slug> numerics` after it is decided)")
    nc.add_argument("--engine", choices=list(trees.LLAMA_ENGINES), help="the llama.cpp engine whose tools make the reference (default: the first whose build reads the model's architecture)")
    series.add_rule_option(nc)
    nc.add_argument("--root", default="/", help=argparse.SUPPRESS)  # a fake sysfs/procfs tree, for the tests

    run_ = cli.add_command(subparsers, "ncnumerics-run", "the job of `ncnumerics`: the reference and its floor, the two starts of the engine (every prompt on two paths, in each), then the record", cli.guarded(_cmd_run, ERRORS))
    run_.epilog, run_.formatter_class = EXIT_CODES, argparse.RawDescriptionHelpFormatter
    run_.add_argument("slug")
    run_.add_argument("--name", metavar="WORD", help="the trial of this name")
    run_.add_argument("--root", default="/", help=argparse.SUPPRESS)

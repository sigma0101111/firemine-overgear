# Strata in firemine

Strata ([github.com/Niko1221/Strata](https://github.com/Niko1221/Strata), MIT) is the engine for MoE models larger than the VRAM. It keeps
the dense weights and the most used experts in VRAM, the other experts in page-locked host RAM (where the CPU computes them in parallel with
the GPU), and reads what fits nowhere from the model file. It drafts tokens ahead with a drafter (DFlash2 or the model's MTP layer) and with
prompt lookup.

firemine stores no copy of the engine. Each script fetches upstream at a pinned commit, applies firemine's patches in name order and builds:

| Engine of the launcher | Model | Script | Patches |
|---|---|---|---|
| `strata` | Qwen3.8-Flash-Next (`qwen4exp`: 48 layers, 512 experts with top-10 routing; the Coder variant has 256) | `scripts/build-strata.sh` | `scripts/strata-patches` |
| `strata-inkling` | Inkling-2-Mini (`inkling2_loop`) | the same script and checkout | the same |
| `strata-q4` | Qwen4-35B-A3B in 8 bits | `scripts/build-strata-q4.sh` | `scripts/strata-q4-patches` |
| `strata-nemochonk` | Mistral 5 Nano (`nemochonk`): an open pull request of a fork, built only at a commit that was read | `scripts/build-strata-nemochonk.sh` | `scripts/strata-nemochonk-patches` |

This page is the authority for the first two; [docs/multi-engine.md](../docs/multi-engine.md) is the one for how the launcher drives all of
them, and for [strata-q4](../docs/multi-engine.md#strata-q4) and [strata-nemochonk](../docs/multi-engine.md#strata-nemochonk). Everything
here was measured on one target: Linux, ROCm 7.2.4 with HIP, a Radeon RX 7900 XTX (`gfx1100`, 24 GB), 64 GB of RAM. The launcher starts the
engine through upstream's Python server (`terminal/serve/server.py` of the checkout) and talks to it only through its HTTP port on loopback.

| Part | Where |
|---|---|
| Engine: C++ with HIP kernels | upstream, `~/.cache/firemine/strata/engine`, built into `build-strata/` by `scripts/build-strata.sh` |
| HTTP server (Python) | upstream, `~/.cache/firemine/strata/terminal/serve`, run in the Strata venv |
| firemine's changes to upstream | `scripts/strata-patches` |
| Adapter | `firemine/engines/strata.py` (Flash-Next), `firemine/engines/inkling.py` (Inkling-2-Mini) |
| Pack tools, expert profiles, hipBLASLt table | `engines/strata` (below) |
| Upstream's documents | `~/.cache/firemine/strata/docs` (`HOW_IT_WORKS.md`, `AMD_HIP.md`, `TROUBLESHOOTING.md`, `SETTINGS.md`, ...) |

## What `engines/strata` holds

| Path | Used by |
|---|---|
| `data/expert-profile.bin`, `data/expert-profile-coder.bin` | the launcher: `strata.profile_dir`, passed to the engine as `--expert-profile` (the Flash-Next and Coder profiles; `tools/make_profile.py` rebuilds one from routing traces) |
| `data/gguf_fingerprints.json` | the classifier (`firemine/classify.py`) and `tools/strata_inspect.py`: which files Strata's authors run |
| `data/draft_vocab.bin` | the DFlash2 head's draft vocabulary, copied to `~/.local/share/firemine/strata/mtp/rt` (`tools/draft_vocab.py` makes one) |
| `tools/hip/gfx1100-hipblaslt-100202.txt` | the launcher: `strata.tuning_dir`, `STRATA_HIPBLASLT_TUNING` (105 rows for gfx1100 and hipBLASLt 1.2.2; upstream's own table has 28 and was slower at 32K) |
| `tools/*.py` | the pack tools: `iq_pack.py` (pack), `mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py` (MTP drafter), `dflash2_fetch.py`, `dflash2_pack.py` (DFlash2), `draft_vocab.py`, `make_profile.py`, `strata_inspect.py`, `quantscope.py`, `strata_tokenizer.py`, `gguf_reader.py`, `gguf_writer.py`, `_paths.py`, and their `test_*.py`; `serve_load.py` and `needle_bench.py`, which only talk to an HTTP port. Upstream reads the packs the tools make; they stay until upstream's own can replace them |
| `requirements-pack.txt` | the pack tools' Python packages |
| `LICENSE` | Strata's MIT notice; it stays with any code of it |

## What upstream turns on by itself

At the start of an engine upstream prints what it turns on for this card: 24 exact switches and 10 matrix-core switches for gfx11.
`STRATA_GFX11_DEFAULTS=0` turns them all off, `NAME=0` one. The table is in `engine/include/strata/core/arch_defaults.hpp` of the checkout.

- The fused prompt experts (`STRATA_PF_FUSED`) are on: [why that is worth knowing](../docs/optimizations.md#6-a-fast-path-that-was-not-safe).
- The 8-bit hyper-connection weights (`STRATA_HC_Q8`, "answers can differ slightly") are on. First-token KL of upstream's defaults against
  the Strata that ran here before: 0.014 nats mean, top-1 34 of 34; 0.012 with every non-exact switch off
  ([series](../docs/amd-rdna3.md#quality-first-token-kl-against-the-fork-series-k-k2-t2-2026-11-25)).
- Not in upstream's parser: `--ple-io cached`, a separate draft confidence for sampled requests.
- The server has options for keys, CORS and the local network; the launcher passes `--host 127.0.0.1 --no-api-key --offline`.

## Build

```bash
scripts/build-strata.sh                     # build-strata/strata and build-strata/src/inkling2/strata-inkling, when they are not built yet
scripts/build-strata.sh --arch gfx1100      # for a named target
scripts/build-strata.sh --again             # builds them, whatever is there
scripts/build-strata.sh --back              # goes back to the build and the checkout of before, with no compile and no network
scripts/build-strata.sh --python            # makes the Python environment anew and nothing else: an update of the system has brought another Python
cmake --build build-strata --target gdn_parity qsa_parity gr_parity native_expert_parity   # parity programs, when a patch needs them
```

The script builds for the gfx target of the GPU named by the launcher's `gpu` setting, from a checkout at the pin with firemine's patches. The
checkout and the build are each a link to one of two folders: the script makes the other one and leads the link there when it is done, so a build
that fails leaves the engine in use as it is. `--back` goes to the folders of before when they are of the pin and the patches that the repository
has now: `scripts/overgear bump undo` puts the old `PIN=` line and the old patches back and then runs it. After a build that was made again at the same pin it goes
to the one of before too, and a second `--back` to the newer one again. The parity programs are newer than the build's stamp, so the next run of the
script builds the engine again, and `--back` never leads to a build that has them. When the way back matters build them in a tree build instead
(`scripts/build-strata.sh --tree ~/.cache/firemine/strata --out <directory> --tests`). The script also makes the Python environment
of the server and the pack tools, `~/.local/share/firemine/venv-strata`, from the checkout's `terminal/requirements.txt`: a venv in two folders like
the build, which needs the network and Python 3.10 or newer.

## Prepare a model

Besides the GGUF shards Flash-Next needs a pack and, optionally, the MTP drafter and the DFlash2 drafter. They are made once, with the
tools in `engines/strata/tools`; how the launcher finds them is in
[docs/multi-engine.md](../docs/multi-engine.md#preparing-strata).

```bash
cd engines/strata
export STRATA_GGUF_PY=~/.cache/firemine/strata/engine/third_party/strata-gguf-py   # the default of tools/_paths.py once build-strata.sh has run
PY=~/.local/share/firemine/venv-strata/bin/python
$PY tools/iq_pack.py --gguf <shard 1> --out ~/.local/share/firemine/strata/packs/<shard name without -00001-of-0000N.gguf>
# add --compat-bf16 for files that store the small projections quantized (Unsloth's UD-Q4_K_XL)

$PY tools/mtp_fetch.py fetch --out mtp-bf16                         # the 31 MTP tensors, by range requests, SHA-256 checked
$PY tools/mtp_pack.py --src mtp-bf16 --experts q2_0 --out mtp-q2_0.gguf
$PY tools/mtp_rt.py --gguf mtp-q2_0.gguf --out ~/.local/share/firemine/strata/mtp/rt
cp data/draft_vocab.bin ~/.local/share/firemine/strata/mtp/rt/
```

The DFlash2 drafter (the launcher's `strata.drafter` `auto` takes it once its pack is there) is a separate download of 1.2 GB from
[incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) at a pinned revision; the tool checks
every file's size and SHA-256, packs it (Q4_0 matrices and selector codebooks, 340 MB) and checks the pack's bytes too. Its head
reads the MTP's `draft_vocab.bin`.

```bash
$PY tools/dflash2_fetch.py fetch          # into ~/.local/share/firemine/strata/dflash2; `verify` checks what is there
```

`tools/strata_inspect.py <gguf or folder>` says from the headers alone which model a file is and whether Strata can run it.

**What the pack holds.** `iq_pack.py` reads every shard (a missing shard is an error), keeps every quantized tensor in its GGUF form and
writes `index.txt` and `dense.bin` (the float tensors the kernels read as BF16, F16 or F32: hyper-connection projections, routers, norms,
the indexer, `ssm_alpha/beta`, the PLE value and conv), `native_experts.txt` (per layer the gate, up and down types, blob sizes and absolute
offsets in the shards; the launcher's pack check accepts up to version 4), `conversions.json` and the tokenizer (`tokenizer/`, exported
from the GGUF). It refuses a GGUF whose architecture is not `qwen4exp`. What stays in the GGUF and is read from it: the quantized
projections (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q/k/v/output`, the shared experts), `output.weight`, `token_embd.weight`, the
routed experts and the PLE table (found by name, in the shard that holds `per_layer_token_embd.weight`). `--compat-bf16` is for files that
store small projections quantized (Unsloth's UD-Q4_K_XL, OrcaRouter's): it dequantizes them and rounds to BF16, which adds rounding, and
records every conversion in `conversions.json` (none for the ISTA GSQ-RCO files). `--experts-bin` writes the experts a second time into
one `experts.bin` (40 GiB here); the launcher does not use it. The launcher treats the MTP drafter as present when `rt/dense.txt` exists
(`StrataAdapter.mtp_ready`); without any drafter Strata drafts from prompt lookup only and the launcher warns `strata_mtp_missing`.
The GSQ-RCO `IQ3_XXS` file that was measured has two shards: 43.8 GiB with the dense weights and the 24,576 experts (gate and up mixed per
layer among IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S and IQ2_S, down IQ4_NL or Q2_0, so blob sizes differ by layer) and 26.8 GiB with the PLE table;
`output.weight` is Q5_K and `token_embd` IQ3_S. The types the engine's kernels read are listed by the launcher's `expert_quant` gate
(`firemine/matrix.py`); a file's real ones are in its header (`tools/quantscope.py`, `tools/strata_inspect.py`).

## What the launcher relies on

- **K/V cache.** Only the 12 attention (QSA) layers of Flash-Next, one in four, have a K/V cache, plus the MTP layer's; the GDN layers keep a
  fixed-size state, so decode speed depends on the context only through those layers (selection, attention, K/V streaming). The bytes a
  cell takes and the rest of the VRAM arithmetic are in [docs/multi-engine.md](../docs/multi-engine.md#suggested-configuration), mirrored
  in `firemine/matrix.py`: a change of a size in the engine is a change in both. **K/V streaming** (`--kv-resident N`, the launcher passes
  `strata_kv_resident_cells`, 32768): each layer keeps its authoritative K/V in pinned host memory and VRAM holds a pool of N cells that a
  kernel fills with the blocks the selection needs, over PCIe; at 524288 tokens the experts the K/V would have displaced stay in the cache.
  With it, 9-token answers after prompts of 392K and 921K tokens decoded at 37 to 40 and 18 to 22 tok/s against 50 at a short context
  ([docs/amd-rdna3.md](../docs/amd-rdna3.md#context-past-262144-tokens)).
- **YaRN.** The model was trained on 262,144 positions with rope base 1e7; `--rope-scaling yarn --rope-scale F --yarn-orig-ctx N` rescales
  the rotation angles (ggml's magnitude factor `1 + 0.1 ln(F)` multiplies cos and sin at every position: 1.069 at F = 2, logged at the
  start). It is process-wide and fixed before the first session (the K cache stores keys after RoPE, so one cache must never mix two
  scalings; there is no per-request form) and it changes **every position**, short prompts too. The launcher passes the flags only when
  `--max-context` exceeds the GGUF's `context_length`, with F = context / trained (`rope_args` in `firemine/engines/strata.py`). Whether
  answers get worse with YaRN on this machine was not measured: suspect it first if someone reports worse answers.
- **RAM budget.** `--resident-budget-gib N` caps the page-locked RAM copy of the experts; the engine keeps `STRATA_RESIDENT_HEADROOM_GIB`
  (4) GiB free beside it. The launcher sizes N from MemAvailable less `strata_ram_left_gib` (24 GiB on the reference machine): room for the system,
  the engine's own 3 to 4 GiB beside its budget, the host copy of the routers and the file cache that serves the rest; when experts spill to
  disk every GiB more of budget measured faster. Pinning while the model files fill the page cache is slow (up to 93 s) and has got the
  process killed: the engine drops the files' cached pages first and pins in steps while MemAvailable stays above a reserve
  (`STRATA_PIN_GUARD`, `STRATA_PIN_RESERVE_GIB`). Page-locking goes through the driver (`hipHostRegister`), not `mlock`, so it works with
  `ulimit -l` at 8 MiB (29 to 36 GiB were pinned here).
- **The hipBLASLt table.** The prompt path multiplies its dense matrices with hipBLASLt when a table names a solution for the shape and
  with plain hipBLAS otherwise (several shapes are 5 to 14 times slower). `tools/hip/gfx1100-hipblaslt-100202.txt` has the header line
  `STRATA_HIPBLASLT_TUNING_V1 gfx1100 100202` (architecture and `major * 100000 + minor * 100 + patch` of hipBLASLt), then rows
  `dtype N K ldy T solution`; the solution indices hold for one architecture and one hipBLASLt version. The launcher passes the file
  when `<gfx>-hipblaslt-<version>.txt` exists for the GPU and the installed hipBLASLt (`StrataAdapter.tuning_table`); after a ROCm update
  that changes the version it stops passing it and prompts get slower without any error: check the engine log for `hipBLASLt tuning
  enabled (105 rows, gfx1100, version 100202)`; `STRATA_HIPBLASLT_VERBOSE=1` prints `Lt fallback` lines for shapes without a row. To add a
  shape, build upstream's tuner (`cmake --build build-strata --target tune_hipblaslt`, from `terminal/tools/hip/tune_hipblaslt.cpp` of the
  checkout), run it twice on the idle, warm card (a heavy case first: the first case times its hipBLAS baseline while the clocks ramp) and
  keep a row only when both runs beat plain hipBLAS by 5 % and agree on the solution. The whole table is rebuilt that way, from the cases
  of the current one ([docs/amd-rdna3.md](../docs/amd-rdna3.md#stratas-hipblaslt-table-for-gfx1100) has the commands). A table calibrated
  on another card changed prompt speed by 0 to 3 %: a new table is only worth keeping if it is measured.

## ROCm and Linux

- **ROCr aborts at random on long prompts (ROCm 7.2.4).** Seen with `STRATA_PF_FUSED=1` on an earlier Strata: a fresh 296,635-token prompt died at the
  chunk starting at 90,112 tokens with libstdc++'s `Assertion '__n < this->size()' failed` (3 of 6 runs, once with
  `GPU_PINNED_MIN_XFER_SIZE` unset, so the variable is not the cause). The fault is in `rocr::AMD::BlitSdma<true>::PendingBytes()`
  (`libhsa-runtime64`, a CachyOS package built with `_GLIBCXX_ASSERTIONS`), reached through `GpuAgent::DmaEngineIsFree` from ROCclr's
  `SdmaEngineAllocator::AllocateEngine` for the first copy of a stream after its `finish()`: it indexes a vector with `((rptr & 0x7fffff)
  + 7) >> 3`, out of range when the SDMA read pointer sits at ring offset 0x7ffffc; why the pointer lands there is not known, and a
  standalone reproduction without Strata did not crash. Upstream's engine has the fused path on by default and read six prompts of 295,934
  and 327,434 tokens without an abort (a 95 % upper bound of 39 % per read); if one shows up, the log ends with that assertion and the
  server's silence check, and `strata.env: {"STRATA_PF_FUSED": "0"}` is the way back (it costs part of the prefill gain).
  `HSA_ENABLE_SDMA=0` is not a remedy (decode -4.5 %).
- **Queue evictions.** `GPU_PINNED_MIN_XFER_SIZE` unset means 1 MiB on ROCm 7.2.4's ROCr backend, not 128: every pageable copy over 1 MiB
  is locked in place (a KFD SVM range per 32 MiB chunk) and freed while locked, which cost one eviction of all the engine's queues per
  request on an earlier Strata; at 1048576, what the launcher passes, nothing is locked. Upstream's engine still shows pauses
  ("the graphics driver paused the GPU for N ms"; **N is two KFD nodes' counters added, so the pause is N/2**): 10 % of the time of 300K-token
  reads and 4 to 14 % of short prefill probes. The cause is transparent huge pages: faulting in a fresh checkpoint vector as huge pages
  makes the kernel compact memory, which moves pages the GPU maps. A patch that asked for normal pages there was measured and not adopted
  ([docs/amd-rdna3.md](../docs/amd-rdna3.md#the-kfd-eviction-pauses)).
- **The desktop shares the card.** With the cache filling the VRAM, a desktop that needs memory makes amdgpu move GPU memory to system RAM;
  then the OOM killer ends the compositor, or the compositor fails to pin a framebuffer. The launcher's 3072 MiB reserve while a display is
  connected to the card is the defence (`--vram-reserve-mib`).
- **Verify timeouts** (`verify: timed out at layer N`, "no progress for 60 s") were seen on other cards while the kernel reclaimed pages the
  GPU had pinned; their workarounds, neither defaults nor needed here, are `HSA_USERPTR_FOR_PAGED_MEM=0` and `GPU_PINNED_MIN_XFER_SIZE=1048576`
  in `strata.env`, one at a time. Under systemd use `MemoryMax`, never `MemoryHigh` (it counts the page cache and stalls a prompt for
  minutes). `STRATA_VERIFY_TRACE=1` dumps the host's events and the GPU's breadcrumbs of the last windows.

| Symptom | Likely cause | What to check or do |
|---|---|---|
| The start takes about 2 minutes (115 to 127 s measured) | it loads the weights, fills the VRAM cache from the profile and pins the RAM copy | much longer means the page cache is full of model files or the disk is busy: stop other readers, retry; `STRATA_READ_AHEAD=0` is the A/B for the start's read-ahead hints |
| The engine dies during the start, `exit code -9` or no message | the OOM killer: page-locking against a full page cache, or a RAM budget that leaves the system too little | `dmesg \| grep -i -E 'killed process\|out of memory'`; lower `resident_budget_gib`; `STRATA_PIN_RESERVE_GIB` raises what pinning must leave |
| Prompts read at a few hundred tok/s instead of about 2000 | no hipBLASLt table (no `hipBLASLt tuning enabled` in the log) or the lent slots' experts read from disk | the table's version against the installed hipBLASLt (`/opt/rocm/include/hipblaslt/hipblaslt-version.h`); `STRATA_HIPBLASLT_VERBOSE=1` |
| Decode is slow and the SSD light is busy | the experts do not fit VRAM plus the RAM budget: the log shows `files N blobs ... MB read` per request | a smaller file or more RAM; direct reads (`STRATA_UNBUFFERED_LOAD=1`) read prompts faster and decode slower |
| `no progress for 60 s` while reading a prompt | the engine waits for the drive, not a deadlock | `STRATA_UNBUFFERED_LOAD=1`; more RAM budget; `STRATA_WATCHDOG_S` sets the limit (60 s, 0 turns it off) |
| `... is not an architecture this Strata engine was compiled for` | the binary was built for another GPU, or `gpu` picked the iGPU | `scripts/build-strata.sh` (`--arch`); the launcher's `gpu` is the ROCm device index |
| `prefill gemm: ... mismatch`, `duplicate tuning key` or `invalid tuning` in the log | the table's architecture or hipBLASLt version differs from the installed one, or a row repeats | regenerate it (above); the engine runs on plain hipBLAS meanwhile |
| `MiB of VRAM free with everything loaded` is a few hundred | the cache took what a long prompt needs, or the desktop needs more | raise `vram_reserve_mib` |
| The same prompt gives different answers on two starts | by design: timing decides where some experts are computed | the reproducible mode (below); not a bug unless that mode differs too |
| Decode fell far below the usual speed for a while | something else uses the CPU or the GPU (the host thread spins on every layer), or a pause above | stop other work; compare ms per window with `STRATA_DECODE_TIMING=1` |

The engine's own log is `~/.local/state/firemine/logs/strata-engine-<model id>.log` (the launcher's state directory), the launcher's
capture `strata-<model id>.log` beside it, and `GET /api/engine/logs`. Environment switches go in `strata.env` of
`~/.config/firemine/config.json` and reach the engine, not the server.

## Test

```bash
cd engines/strata
STRATA_GGUF_PY=~/.cache/firemine/strata/engine/third_party/strata-gguf-py \
    ~/.local/share/firemine/venv-strata/bin/python -m unittest $(ls tools/test_*.py | sed 's#/#.#; s#\.py$##')
cd ../.. && python3 -m unittest discover -s tests/launcher -t .      # the launcher
```

Upstream's tests and parity programs are in its checkout (`engine/tests`, `engine/src/kernels/*_parity.cpp`, `terminal/serve/test_*.py`):
`gdn_parity`, `qsa_parity`, `gr_parity` and `native_expert_parity` (the expert kernels against ggml's CPU path) are built from it by
`cmake --build build-strata --target <name>` and run by `ctest --test-dir build-strata`. The venv has no pytest; the tools' tests are
`unittest`.

## How to verify a change

Plausible output does not establish correctness ([AGENTS.md](../AGENTS.md)). A change to Strata is a patch in `scripts/strata-patches`
(or a new pin); what it must show depends on what it touches. Measuring rules: [AGENTS.md](../AGENTS.md) and the results in
[docs/amd-rdna3.md](../docs/amd-rdna3.md).

| Change | Required |
|---|---|
| a kernel, quantization or state | the parity programs of the checkout that cover it and the checkout's own tests; an independent reference (the host code in the parity programs, ggml, or a llama.cpp comparison); for an expert kernel `native_expert_parity` on real layers; then the end-to-end checks below |
| a new pin, a refactor, a removal, a switch claimed exact | the build, the checkout's tests, and engine runs whose answers stay bitwise identical to the pin before (the same `expert cache` line in the log); decode speed unchanged within noise |
| a switch that changes bits | an opt-in, not a default; a KL and top-1 gate against the default on frozen prompts (`scripts/overgear numerics` makes it for strata-q4, teacher-forced in the engine with the reproducible mode below: [9. numerics](../overgear/docs/procedure/09-numerics.md)); the speed measured at the claimed scope |
| a speed claim | the baseline, workloads, metrics and acceptance criteria written first; old and new back to back (old, new, new, old), disk idle, GPU warm, one fresh engine per arm; report ms per window and tok/s, the distribution and the worst runs; include small and unexplained regressions |
| launcher only | `python3 -m unittest discover -s tests/launcher -t .` |
| a pack tool | `engines/strata/tools/test_*.py` |

Results for the reference machine go into docs/amd-rdna3.md; for another card, open a document of its own.

**Reproducible mode** (answers bitwise identical between two starts of the same build). Timing and placement decide some bits; pin them:
`STRATA_IQ_MT_MIN=1` (the CPU kernel does not depend on the tokens per expert), `STRATA_PREFILL_CPU_SHARE=0` (the launcher sets `auto`),
`--prompt-cache 0`, `--adapt-swaps 0` and `--pcie-frac 0` (the launcher's `strata.pcie_frac` 0). Put the variables in `strata.env` and the
flags in `strata.extra_args`. Then: start the engine fresh for each arm after dropping the model files from the page cache; send three frozen
prompts (a short one, a code one, a long document) at temperature 0 with `max_tokens` at least 160; keep and compare the whole message of
each answer, `content` and `reasoning_content` (`content` alone is empty when the limit ends inside the reasoning); check that the log's
`expert cache M slots` is the same in both arms, or pin `--expert-cache N` (the slot count follows the free VRAM, so any change of the VRAM
footprint, even the desktop, moves experts between GPU and CPU and changes the bits for another reason).

**Measuring here.** Compare ms per window (`STRATA_DECODE_TIMING=1`), not tok/s: tokens per window swing with the draft acceptance.
`STRATA_VERIFY_PROFILE=1` slows decode by about 7 % and turns some graph branches off (compare, do not quote); `STRATA_PREFILL_TIMING=1`
gives GPU time by phase. Freeze the texts a probe sends and use a realistic decode probe (prose with thinking, new code, a rewrite of a
100-line file, twice each): the launcher's `quick` suite repeats one prompt, which favours prompt lookup. Stop other GPU users first. Do
not build or run programs that read the tree on the CPU while a measurement runs: decode is host-bound (in one start two answers ran at 15
tok/s instead of about 70 while other programs were reading the source tree). Drop the model files' page cache before each start; one start takes
about 2 minutes. Write down the slot count (`expert cache M slots`) and the resident budget (the launcher chooses 27 or 28 GiB from
MemAvailable). Read the engine's pause lines ([docs/amd-rdna3.md](../docs/amd-rdna3.md#the-kfd-eviction-pauses)) before calling a slow
run noise. GPU state without root: `/sys/class/drm/card<N>/device` (clocks, VRAM, PCIe link) and `/proc/<engine pid>/fdinfo`.

## Credits and licence

Strata was written by [Niko1221](https://github.com/Niko1221/Strata) and is MIT-licensed ([strata/LICENSE](strata/LICENSE));
keep that notice with any code of it. `engines/strata` holds pack tools, expert profiles and a hipBLASLt table that come from it.

- **Model:** Qwen3.8-Flash-Next by the Qwen team ([Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)); the
  GSQ-RCO quantizations by [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF); the
  UD-Q4_K_XL file the engine also reads by [Unsloth](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF). The weights' licences
  apply to the weights; the models are not stored here.
- **llama.cpp / ggml** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp), MIT): the i-quant formats and the `gguf-py` the
  pack tools use (upstream Strata's checkout carries a copy).
- **DFlash2 drafter**: the model is Inco AI's
  [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (Apache-2.0; z-lab's DFlash2 draft
  model), and the Q4_0 selector codebooks are nazeshinjite's idea, from
  [nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF) (Apache-2.0).
  The weights are downloaded by `tools/dflash2_fetch.py`, not stored here.

## Security

The launcher starts upstream's server on loopback only (`--host 127.0.0.1`), without an API key (`--no-api-key`) and with `--offline`
(no remote image URLs, no MCP or tool subprocesses). The server is for one user on a local machine with trusted models and
workflows; its Host-header and Origin checks stay on, and nothing else is promised.

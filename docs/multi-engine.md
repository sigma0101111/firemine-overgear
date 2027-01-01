# The launcher: specification

The firemine launcher (`firemine/`, standard-library Python 3.10 or newer) runs one engine at a time on one AMD GPU and
serves the Control Center web page. It reads the headers of model files, decides which engine can run a model on this
machine, starts and supervises that engine, and forwards the OpenAI and Anthropic API (`/v1/*`) to it.

This document is the authority for the launcher, the engine matrix and the launcher's HTTP API. The options of an engine
stay with the engine: [engines/README.md](../engines/README.md) for Strata, `llama-server --help` for llama.cpp,
`python main.py --help` in the ComfyUI checkout, `sd-server -h` for stable-diffusion.cpp. Measured speeds are in
[amd-rdna3.md](amd-rdna3.md) (Radeon RX 7900 XTX) and [amd-rdna4.md](amd-rdna4.md) (Radeon AI PRO R9700).

What the launcher guarantees:

- **One engine on the card.** No second engine starts while one runs, loads or stops, or while another program has
  [reserved the GPU](#gpu-reservation).
- **A start that does not fit is refused before it begins**, with a stable code and the number that is missing.
- **Decisions come from headers and from measurements on this machine**, not from a list of model names.
- **An engine does not outlive the launcher**, and an engine that runs out of memory does not take the desktop with it
  ([Supervisor](#supervisor)).
- **Everything listens on loopback** unless you say otherwise, and then an API key is required.

## Quick start

```bash
scripts/firemine serve                        # Control Center at http://127.0.0.1:8080/
scripts/firemine classify PATH/model.gguf     # what the file is and which engine can run it
scripts/firemine add PATH/model.gguf          # register it
scripts/firemine models                       # ids, architectures, chosen engine
scripts/firemine start <id> --wait            # needs `serve` running
scripts/firemine bench --suite quick          # benchmark the running engine
scripts/firemine stop
scripts/firemine calibrate <id>               # measure every engine once, start the fastest
scripts/firemine report                       # this PC and its speeds, to paste into a public issue; works without `serve`
scripts/firemine opencode                     # list the registered models in opencode
```

`scripts/firemine` runs `python3 -m firemine` from this checkout and keeps your working directory, so relative model
paths work. `--help` on every command lists its options.

## Engines

| Engine | What it runs | Program | Built by |
|---|---|---|---|
| `llama-vulkan` | any GGUF whose architecture the pinned llama.cpp reads (b12977 with firemine's patches) | `build-llama/vulkan/bin/llama-server` | `scripts/build-llama.sh` |
| `llama-hip` | the same, on ROCm: about 1 GiB more VRAM for the same arguments, and it does not spill into system memory | `build-llama/hip/bin/llama-server` | `scripts/build-llama.sh` |
| `llama-next-vulkan`, `llama-next-hip` | architectures that the pinned llama.cpp does not read and the second one (tag b13448) does: Mistral 5 Nano (`nemochonk`) | `build-llama-next/<backend>/bin/llama-server` | `scripts/build-llama-next.sh` |
| `llama-fm-vulkan`, `llama-fm-hip` | architectures whose support overgear wrote (`general.architecture` begins with `fm-`), on a third llama.cpp (tag b13448) | `build-llama-fm/<backend>/bin/llama-server` | `scripts/build-llama-fm.sh` |
| `strata` | `qwen4exp` with Qwen3.8-Flash-Next's geometry, with a Strata pack | `build-strata/strata` behind Strata's Python server | `scripts/build-strata.sh` |
| `strata-inkling` | `inkling2_loop` or `inkling2`: Inkling-2-Mini, with its DFlash 2 drafter beside it | `build-strata/src/inkling2/strata-inkling` behind the same server | `scripts/build-strata.sh` |
| `strata-q4` | `qwen4exp` with Qwen4-35B-A3B's geometry, with the files that `scripts/strata-q4-prep.sh` makes beside it | `build-strata-q4/strata` behind its own checkout's server | `scripts/build-strata-q4.sh` |
| `strata-nemochonk` | `nemochonk`: Mistral 5 Nano, nothing prepared beside it | `build-strata-nemochonk/strata-nemochonk` behind the fork's server | `scripts/build-strata-nemochonk.sh` |
| `comfyui` | a diffusion GGUF of a ComfyUI family of `firemine/media.py`: FLUX.2 klein 4B and Qwen-Image-2.1 (pictures), LTX-2.5 and Wan2.2 TI2V-5B (clips) | `main.py` of ComfyUI | `scripts/build-comfyui.sh` |
| `sdcpp` | a diffusion GGUF of a stable-diffusion.cpp family: MiniMax-H3 and HyperFlow H3 Flash (clips with stereo sound) | `build-sdcpp/hip/bin/sd-server` | `scripts/build-sdcpp.sh` |

No engine is in this repository. Each script fetches one upstream project at a pinned commit into `~/.cache/firemine`,
applies firemine's patches from `scripts/*-patches` in name order, and builds. A language model has up to three candidate
engines; when several can run it, measured speed decides, and before a measurement the estimate does ([Choice](#choice)).
An image or video family has exactly one engine, and the language engines refuse those files.

`build-llama.sh`, `build-llama-next.sh`, `build-llama-fm.sh`, `build-strata.sh` and `build-strata-q4.sh` also build a tree
that is not the launcher's checkout: `--tree DIR --out DIR [--tests] [--jobs N]`. They then fetch nothing, reset nothing and
apply no patch. The llama.cpp scripts need exactly one `--backend` with it. `--tests` also builds `test-backend-ops`
(llama.cpp) or the parity programs named in `STRATA_TEST_TARGETS` (default
`gdn_parity qsa_parity gr_parity native_expert_parity`). With `ccache` installed the script writes what each compile found
into `<out>/ccache.log`. A built directory cannot be moved: its programs name it as the path of their libraries.

### What a llama.cpp build needs

The three llama.cpp scripts look for what a build needs before they fetch or compile anything, a `--tree` build too. First come the programs and the Vulkan library: one run names all that
are missing, with their packages, and stops. ROCm is looked for when those are there. Only Arch-based systems were tried; the other names were read in the package lists of Debian, Ubuntu and
Fedora, and on AMD's pages, on 2027-01-01.

| For | Arch | Debian, Ubuntu | Fedora |
|---|---|---|---|
| every build: git, cmake, ninja, Python, a C++ compiler (`c++`, `g++` or `clang++`) | `git cmake ninja python gcc` | `git cmake ninja-build python3 g++` | `git cmake ninja-build python3 gcc-c++` |
| Vulkan: `glslc` and the Vulkan library (`libvulkan.so`) | `shaderc vulkan-icd-loader` | `glslc libvulkan-dev` (Ubuntu has `glslc` from 24.04 on) | `glslc vulkan-loader-devel` |
| Vulkan, optional: the Vulkan and SPIR-V headers. With one of them missing, both are fetched into `~/.cache/firemine` | `vulkan-headers spirv-headers` | `libvulkan-dev spirv-headers` | `vulkan-headers spirv-headers-devel` |
| HIP: ROCm under `ROCM_PATH` (default `/opt/rocm`), with its compiler at `lib/llvm/bin/clang++` or `llvm/bin/clang++` and with `hip`, `hipblas` and `rocblas` in `lib/cmake` | `rocm-hip-sdk` | AMD's own `amdrocm-core-dev`, whose name ends with the version ([AMD's pages](https://rocm.docs.amd.com)); `amdrocm` alone has no compiler | not known: Fedora's `rocm-devel` has its compiler in a folder where the scripts do not look |

- **Vulkan needs no ROCm.** A run that names no backend on a PC where ROCm, or a part of it that HIP needs, is missing builds Vulkan alone. Its first line says so, and what to install for
  HIP. It asks for no HIP target, so it does not look for the card either. A part can be missing where ROCm is installed: on Arch ROCm's OpenCL brings the compiler and no HIP.
- **`--backend hip` with no such ROCm is an error**, before anything is fetched.
- **The Vulkan library is found by cmake**, wherever the system keeps it. The script only asks the compiler whether there is one (`-print-file-name`), and leaves that to cmake when
  `VULKAN_SDK` is set.

### The two folders of an engine

The six scripts that build a language engine never write into the engine in use. Each build and each checkout is a name: a
relative link to one of two folders beside it, `<name>.a` and `<name>.b`. So is the Python environment that the server of a Strata engine runs in (`venv-strata` and `venv-strata-q4` in `~/.local/share/firemine`, made by `build-strata.sh` and `build-strata-q4.sh`).
One folder is in use, the other holds the engine of
before. A script works in the other one, and leads the names there only when every backend that it was asked for is built and
checked. A build that fails, or a PC that goes off, leaves the engine in use as it is. The second folders of all engines
together take about 3.7 GB. ComfyUI and stable-diffusion.cpp have one folder each.

| Run | What it does |
|---|---|
| no option | Builds what is not built yet (llama.cpp: both backends, or [Vulkan alone](#what-a-llamacpp-build-needs) where there is no ROCm). A build is there when its [stamp](#the-build-stamp) has the pin, the patches and the script of now, no file of its folder is newer than the stamp, and its programs find their libraries. When everything is there the script says so and compiles nothing |
| `--again` | Builds, whatever is there |
| `--back` | Leads the names back to the folders of before, when those are of the `PIN=` line and the patches that the repository has now, and a second `--back` to the newer one again. It fetches and compiles nothing. When the one in use is of another pin no name changes, and the script ends with an error that says which. `scripts/overgear bump undo` puts the old line and the old patches back and then runs this. With no `--backend`, a backend of llama.cpp that was never built is left out |
| `--python` | Only `build-strata.sh` and `build-strata-q4.sh`: makes the Python environment anew, for the checkout in use, and nothing else. It is for a system whose update brought another Python. It needs the network, but no compiler and no ROCm |

`--again`, `--back` and `--python` do not go with each other, nor with `--tree`. Rules that hold for every run:

- A checkout has a record, `.git/firemine-source`: the pin and the digest of its patches. A checkout with another record, or
  with a file newer than its record, is made again in the folder that is not in use. A patch that does not apply ends the run.
- The `.git` of a checkout is never deleted: the trees that overgear makes from it are its git worktrees.
- A Python environment has a record, `firemine-env.json`: the list of packages that it was made from and its Python. It is made
  again when the list of the checkout is another one or a package is missing, and checked before its name leads to it.
- One pinned build runs at a time (`~/.cache/firemine/build-place.lock`), and a script never empties a folder that a process
  runs from.
- A build by hand goes through the name (`cmake --build build-strata --target <program>`). It leaves files newer than the
  stamp, so the next run of the script builds the engine again and `--back` never leads to a build that was changed so.

## Files and configuration

| Path | Content |
|---|---|
| `~/.config/firemine/config.json` | optional configuration (`FIREMINE_CONFIG` names another file); `config.json.before` is its text before the last change that a program made |
| `~/.local/share/firemine/registry.json` | registered models (explicit paths only), the [adopted start](#adopted-start-options) of each and what real starts [measured](#measured-memory) |
| `~/.local/share/firemine/bench.json`, `calibration.json` | benchmark records; the engines that did not run when a model was calibrated |
| `<file>.good`, `<file>.broken-<YYYYMMDD-HHMMSS>` | the last good copy of each of the four files above, and what a power-off had left of one when the copy took its place |
| `~/.local/share/firemine/venv-strata/`, `venv-strata-q4/`, `venv-comfyui/` | the Python environments of the engines. The build scripts make them; strata-nemochonk uses strata-q4's |
| `~/.local/share/firemine/strata/` | Strata packs (`packs/<variant>/`), its MTP drafter (`mtp/rt/`) and its DFlash2 drafter (`dflash2/`) |
| `~/.local/share/firemine/media/` | `history.json`, `queue.json` and `files/`: the pictures and clips made here |
| `<model dir>/strata/` | what strata-q4 reads for one model, made by `scripts/strata-q4-prep.sh` |
| `~/.local/state/firemine/logs/` | engine logs, `<engine>-<model id>.log`; `overgear-press.log` |
| `~/.local/state/firemine/run/` | `engine.json` (the running engine), `gpu<N>.lock`, `gpu-reservation.json`, generated run configurations |
| `~/.local/state/firemine/system.json`, `notices.json`, `answered.json` | the system versions on which each engine last became ready; notices that no desktop has shown yet; when the service last answered |
| `~/.cache/firemine/<checkout>/`, `build-*/` in the repository | the engines' sources and builds, each a name for one of [two folders](#the-two-folders-of-an-engine) |

Precedence is command line, then `FIREMINE_*` environment, then the config file, then the defaults. The launcher reads the
config file once, when it starts. One key is the exception: `claude_code.model` is read at each use.

A program changes the config file with `firemine.config.write(path, changes)`: the changes are merged into what the file
holds at that moment under a lock, `None` removes a key, keys that the launcher does not know stay, and the file is replaced
whole (temporary file, fsync, rename) with its mode kept. A file that is not a JSON object is refused and left as it is.

The JSON stores carry `schema_version: 1`, are written atomically and are locked for read-modify-write, so the command line
can change them while the launcher runs. When `firemine serve` starts and one of the four main files is no JSON object any
more (a power-off can leave it cut or empty), its last good copy takes its place, the broken file is kept, and you are told.
No other command does this. A registry entry whose files changed, or whose descriptor an older classifier wrote, is
classified again when the registry is listed.

A long work that ends while you do something else (a search, a batch or a pin bump of overgear, a power-off of the PC) is told
with one desktop notice (`notify-send`). A notice that no desktop took is kept in `notices.json`, and the launcher shows what
is kept as one. `FIREMINE_NOTICES=off` turns notices off for a process and its children.

| Key | Default | Environment | Meaning |
|---|---|---|---|
| `host` | `127.0.0.1` | `FIREMINE_HOST` | bind address; anything but loopback requires an API key |
| `port` | `8080` | `FIREMINE_PORT` | launcher port. llama-server's own is 8080 too: when another program has it `serve` ends and says so, and `export FIREMINE_PORT=8090` in each terminal gives every command another one |
| `api_key` / `api_key_file` | none | `FIREMINE_API_KEY` / `FIREMINE_API_KEY_FILE` | key for `/api/*` and `/v1/*` |
| `allowed_hosts` | `[]` | `FIREMINE_ALLOWED_HOSTS` | extra `Host` names accepted (comma list) |
| `data_dir`, `state_dir` | as above | `FIREMINE_DATA_DIR`, `FIREMINE_STATE_DIR` | |
| `models_dir` | `<repo>/models` | | where a drafter file (DFlash2 or DSpark) is looked for when the model's own folder has none |
| `gpu` | `0` | `FIREMINE_GPU` | index among the AMD GPUs in ROCm order (`rocminfo`), not the card number |
| `rocm_path` | `/opt/rocm` | `FIREMINE_ROCM_PATH` | where `.info/version` is read |
| `engine_start_timeout_s` | `1800` | | an engine not ready by then is stopped and marked failed |
| `engine_stop_grace_s` | `15` | | SIGTERM to SIGKILL |
| `strata.*` | [Preparing Strata](#preparing-strata) | `FIREMINE_STRATA_EXE`, `_PYTHON`, `_ROOT` | `exe`, `python`, `root`, `drafter` (`auto`, `dflash2`, `mtp`), `dflash2_dir`, `mtp_dir`, `vision` (`cpu`, `off`), `vision_exe`, `vision_max_tokens` (1024), `profile_dir`, `tuning_dir`, `kv_type` (`int8`), `pcie_frac` (`null`), `extra_args`, `env`, `port_base` (18095) |
| `strata_inkling.*` | [strata-inkling](#strata-inkling) | `FIREMINE_STRATA_INKLING_*` | `exe`, `python`, `root`, `drafter` (`dflash2`), `parallel` (1), `conversation_cache_mib` (8192), `extra_args`, `env`, `port_base` (18150) |
| `strata_q4.*` | [strata-q4](#strata-q4) | `FIREMINE_STRATA_Q4_*` | `exe`, `python`, `root`, `kv_type` (`q4_0`), `kv_resident_cells` (32768), `spec` (4), `dflash2_spec` (8), `extra_args`, `env`, `port_base` (18160) |
| `strata_nemochonk.*` | [strata-nemochonk](#strata-nemochonk) | `FIREMINE_STRATA_NEMOCHONK_*` | `exe`, `python`, `root`, `kv_type` (`q4_0`), `cpu_threads` (12), `spec` (3), `sampling` (`{}`), `extra_args`, `env`, `port_base` (18190) |
| `llama.<engine>.*` | see below | `FIREMINE_LLAMA_*_SERVER` | `server_bin`, `extra_args`, `port_base`, `kv_type`, `env`, `patched`, `defer_to`, `moe_cache` |
| `comfyui.*` | | `FIREMINE_COMFYUI_PYTHON`, `_ROOT` | `python`, `root`, `extra_args`, `env`, `port_base` (18130), `tunableop` (`{"qwen_image21": true, "ltx25": false}`) |
| `sdcpp.*` | | `FIREMINE_SDCPP_SERVER` | `server_bin`, `extra_args`, `env`, `port_base` (18140) |
| `cost` | `{}` | | overrides for the [cost constants](#cost-model-estimates) |
| `opencode.*` | | | `bin`, `terminal`, `ssh`, `remote_port` (4096), `cloudflared` |
| `claude_code.*` | | | `model` (the brain), `bin`, `skip_permissions` (`false`), `web`, `web_access`, `web_port` (3001) |

`llama.<engine>` by engine: `kv_type` is the K/V cache's storage (`f16`, `q8_0` or `q4_0`), `f16` for `llama-vulkan` and
`llama-hip` and `q4_0` for the others; ports begin at 18110 and 18120 (`llama-vulkan`, `llama-hip`), 18170 and 18180
(`llama-next-*`), 18200 and 18210 (`llama-fm-*`). `patched` says that the build has firemine's llama.cpp patches (the first
pair only), `moe_cache` that the matrix plans an [expert cache](#the-expert-cache) for it by itself (the second and third
pair), and `defer_to` names the engines that go first for an architecture that both read. `env` values are set on top of the
launcher's environment, and `null` removes a variable. `extra_args` follow the launcher's own arguments, so they win.

The `gpu` index follows the order of KFD nodes, so a discrete card is device 0 also beside an integrated GPU. Vulkan has
another order, which can change at a reboot: an engine that takes the integrated GPU runs, but slowly. The launcher therefore
shows each Vulkan build only its own GPU, with `DRI_PRIME` set to that GPU's PCI address. Check it with

```bash
env $(scripts/firemine engine-env llama-vulkan) build-llama/vulkan/bin/llama-server --list-devices
```

A llama.cpp that you run outside the launcher needs all the variables that `engine-env` prints. Without
`GGML_VK_ALLOW_GRAPHICS_QUEUE` the Vulkan build copies from RAM to the card at 8.8 GB/s in place of 24 (RX 7900 XTX).

## Classification

`firemine classify PATH` (and `POST /api/classify`) reads only GGUF headers and returns a descriptor that no engine owns:
architecture, geometry, bytes per role (dense weights, routed experts of each block, host-only tables, the MTP block),
quantization per role, shards, whether an MTP head is stored, the tokenizer, the words that the chat template accepts as
`reasoning_effort`, and for `qwen4exp` the tensor check and the Strata pack. Points that matter to other parts:

- A directory is accepted when it holds exactly one model. Later shards, `mmproj*` files and files whose header says that
  they go with a model (a DFlash drafter, a control vector, a projector) do not count.
- `name` is the header's `general.name` when every word of it is in the file's name, else the file's name without its
  quantization word. The `id` comes from the file's name and path.
- A model with one K/V head count per block (`nemochonk`: 0 is a recurrent block) keeps that array, and a model with
  sliding-window layers has `sliding_window` and `swa_layers`. Both change the memory that the matrix counts.
- An image or video denoiser is recognised by its tensors. Its descriptor has `media` with the family, the engine and the
  companion files found beside it.

Rejections mean that the path is not a usable model file. Their codes are stable:

| Code | Meaning |
|---|---|
| `path_not_found`, `unreadable`, `unknown_format` | nothing to read, or not a GGUF file |
| `not_gguf`, `gguf_version`, `gguf_truncated`, `gguf_corrupt` | broken, incomplete or non-v3 GGUF |
| `missing_shard`, `split_mismatch`, `duplicate_tensor` | incomplete or mixed split model |
| `vision_projector` | `mmproj*` or `clip` file |
| `auxiliary_gguf` | Strata control vector, embedding table file, or a DFlash drafter |
| `missing_architecture` | no `general.architecture` in the first shard |
| `strata_pack_directory`, `hf_checkpoint`, `no_model_in_directory`, `ambiguous_directory` | directory rules |

Registration (`add`, `POST /api/models`) accepts every model that the classifier describes. Whether an engine runs it is the
matrix's answer, which changes with hardware, builds and measurements.

## Engine matrix

`matrix.evaluate(descriptor, hardware, builds, benchdb, options)` returns a Decision:

```text
{model_id, choice, basis: measured | estimate | only-eligible | null, reason {code, params, message},
 hardware_key, calibration {needed, pending [<engine>]},
 engines: {<engine>: {eligible, supported, runnable, gates [], warnings [], config {},
                      estimate {...} | null, measured {...} | null, engine_vram {...} | null,
                      cache_room_mib | null}}}
```

`supported` means that every model gate passes. `eligible` adds the resource gates. `runnable` adds a built engine that
lost no part and, for the Strata engines, the files prepared beside the model. Gate and warning codes are stable; their
messages are English, and the Control Center translates the codes.

The VRAM and the RAM that the launcher's own engine holds count as free, so a model's decision does not change because that
model runs. The local commands (`classify`, `add`, `models`, `matrix`, `opencode`) count them the same way.

### Gates

| Engine | Code | Kind | Rule |
|---|---|---|---|
| strata | `architecture`, `model_geometry`, `tensor_set`, `expert_quant` | model | `qwen4exp` with Flash-Next's compiled shape (48 blocks, 2560 wide, 24 heads, 2 K/V heads), all tensors present, and expert types that the compiled kernels read |
| strata | `vram_fit`, `ram_budget` | resource | the dense weights, scratch and the smallest context fit the VRAM; MemAvailable is at least the smallest budget and its headroom (8 + 4 GiB) |
| strata-inkling | `architecture`, `language_model`, `memory` | model, model, resource | `inkling2_loop` or `inkling2`; no media part; the weights fit the usable VRAM plus MemAvailable less `inkling_ram_left_gib` |
| strata-q4 | `architecture`, `q4_geometry`, `tensor_set`, `q4_expert_quant` | model | `qwen4exp` with the compiled shape of `q4_lite` (40 blocks and one MTP block, 2048 wide, 256 experts top-8), all tensors present, expert types that the kernels read |
| strata-q4 | `vram_fit`, `q4_ram_fit` | resource | the dense part and the smallest context fit the card; when the experts do not all fit the card, what the engine holds in RAM leaves at least `strata_q4_ram_floor_gib` |
| strata-nemochonk | `architecture`, `nemochonk_geometry`, `nemochonk_quant` | model | `nemochonk`, one K/V head count per block, at most one MTP block, an `output.weight`, tensor types that the engine's loader maps |
| strata-nemochonk | `vram_fit`, `expert_slots`, `ram_fit` | resource | the dense part and the K/V fit the card; at least `strata_nemochonk_min_slots` of the 512 experts of each block fit beside them; the RAM that the engine holds leaves `strata_nemochonk_ram_left_gib` |
| llama.cpp | `architecture` | model | the build's list of architectures has the model's ([The architecture gate](#the-architecture-gate)) |
| llama.cpp | `architecture_deferred` | model | an engine that this build defers to reads the architecture |
| llama.cpp | `language_model` | model | the descriptor has no `media` part |
| llama.cpp | `memory`, `host_layers` | resource | the part that must be on the card fits it beside the smallest context, and the host part fits MemAvailable less `llama_ram_left_gib`; a start that keeps fewer layers of experts on the host than the plan needs is refused |
| comfyui, sdcpp | `media_model`, `media_files` | model | the family names this engine; exactly one fitting file for each companion role in `text_encoders/` and `vae/` |
| comfyui, sdcpp | `memory` | resource | the model's files fit the usable VRAM plus MemAvailable less `comfyui_ram_left_gib` |
| all | `calibration` | resource | the engine is not recorded as failed for this model and machine ([Calibration](#calibration)) |

With no reading of an AMD GPU the VRAM gates pass, and the warning `hardware_unknown` says so.

### Warnings

| Code | When |
|---|---|
| `hardware_unknown` | no sysfs reading for the configured GPU |
| `display_on_gpu` | a desktop is drawn on this GPU; the row reserves what the other clients hold now plus `display_margin_mib`, or `display_reserve_mib` when the card's memory in use cannot be read |
| `engine_not_built`, `engine_broken` | the engine is missing, or it is there and lost a part ([An engine that lost a part](#an-engine-that-lost-a-part)) |
| `architecture_unchecked` | the build has no list of architectures: a start will tell |
| `untested_expert_shape`, `untested_file` | not a shape or a file that Strata's authors run |
| `strata_pack_missing`, `strata_mtp_missing`, `strata_q4_not_prepared` | files that an engine needs beside the model are missing; the message says what to run |
| `context_limited` | the context wanted is more than the engine serves here, or more than the model was trained on |
| `context_extended` | Strata extends the context past the trained length with YaRN, which changes every position |
| `makes_room` | the start first has idle memory of other programs moved off the card ([Making room on the card](#making-room-on-the-card)) |
| `experts_in_ram`, `host_weights`, `ssd_streaming`, `disk_backed` | part of the weights is read from RAM, or from the disk when it does not fit the RAM: slower |
| `lazy_table` | a per-layer embedding table over 4 GiB is read from the file row by row and held nowhere |
| `ram_budget_floor`, `strata_q4_ram_tight` | the start leaves little RAM: close other programs or ask for a shorter context |
| `no_drafter`, `no_mtp_block`, `drafts_off`, `drafter_unavailable` | the start has no drafts, or not the drafter that was asked for, and why |
| `prompt_reading_slows` | llama-vulkan, sliding-window models: past the tokens in the message, prompts are read slower |
| `expert_cache`, `expert_cache_tight`, `expert_cache_not_measured` | the row plans the expert cache; it asks for more than there is room for; no series has judged it on this backend |
| `expert_cache_early` | a start asked for a cache on a build that has the early one only ([The expert cache](#the-expert-cache)) |
| `chunk_not_measured` | strata-nemochonk with a prefill chunk other than 1024 and 2048 |
| `kv_f16_only` | the model's heads are not whole blocks of 32 values, so the K/V cache is `f16` |
| `media_offload`, `media_file_pages` | the media engine streams weights from RAM at every step, or reads them from the disk again |
| `tunableop_tuning` | a tuning of ComfyUI's matrix kernels is running for this family |

### Making room on the card

Other programs hold a part of the card: a desktop draws on the GPU that the firmware names first. Most of that memory lies
idle. A start whose row is refused, or its context cut, for the card's memory, and is not once that is gone, has it moved to
the PC's memory first:

1. The decision counts it (`movable_mib`). It is 0 when one program holds more than 2,048 MiB (an engine or a game) or when a
   ROCm program that is not the launcher's is on the card.
2. The start moves it. A helper process (`firemine/cardroom.py`) asks the driver for buffers that may be nowhere but on the
   card, so the kernel moves the buffers that were idle the longest to system memory. The helper stops when the kernel moves
   one of its own, never takes the last 384 MiB, ends itself after 10 s and is killed after 15.
3. The start looks again. What other programs hold now counts as taken: the start begins, with less context when none was
   asked for, or is refused.

A ROCm engine would push idle memory out by itself. A Vulkan engine never does: it silently places its own buffers in system
memory, where they stay until it ends. That is why the start does it first. `engine_vram_elsewhere_mib` of
`GET /api/hardware` says how much of a running engine is not on the card.

### Choice

1. No eligible engine: `choice = null`, reason `no_eligible_engine` with each engine's first failing gate.
2. One eligible engine: that one, basis `only-eligible`.
3. Several: runnable engines first. When every candidate has a measured record for this model, engine and machine
   (`hardware_key` = GPU name, gfx, VRAM, RAM), the highest median decode speed wins, basis `measured`. Otherwise the highest
   estimate wins, basis `estimate`. The two never mix in one comparison.

An engine's measured record is its newest record of the `quick` suite. After a rebuild, an update or a changed option,
`firemine calibrate ID --force` measures again. An engine without an estimate counts as 0, so before a calibration a GGUF
that no Strata engine runs goes to `llama-vulkan`.

### Calibration

`calibration.needed` is true when more than one engine is runnable and at least one has no measured record for this model on
this machine. `firemine calibrate ID` (`POST /api/calibrate`) starts each pending engine in turn, runs the `quick` suite and
stops it, and finally starts the fastest (`--no-start` leaves the GPU free). The Control Center does this by itself the
first time a model without an [adopted start](#adopted-start-options) is started with the engine left on automatic. A
calibration ranks engines by decode speed only; `firemine bench --suite standard` also measures prompt reading.

An engine that does not become ready, or yields no decode measurement, is recorded in `calibration.json` and fails the gate
`calibration` from then on. `--force` forgets these records, `--engine NAME` limits a calibration to one engine. Nothing is
recorded of an engine that was told to stop, that lost a part, whose start was refused at its second look for the card's
memory, or that hangs on a card that does not answer.

A calibration can be given the start to measure (`start`: `{"engine", "options", "config_patch"}`). overgear uses this to
have a start measured before it writes it in the registry. What it measures counts for the choice only while the registry has
that same start for the model.

### Suggested configuration

What the launcher starts when you give no option. The adapters in `firemine/engines/` are the exact text.

| Engine | Main arguments |
|---|---|
| llama.cpp | `-c` the target context (`context_cap_tokens` bounded by the trained length), `-ngl all` when the weights fit, `-np 1`, `-fa on -ctk T -ctv T` for a quantized K/V type, drafts whenever the model has a head or a drafter ([MTP draft vocabulary](#mtp-draft-vocabulary), [DFlash2 drafter](#dflash2-drafter), [DSpark drafter](#dspark-drafter)) |
| llama.cpp, a MoE model that does not fit | the context comes first: `--n-cpu-moe N` keeps the experts of the fewest whole blocks in RAM, or the [expert cache](#the-expert-cache) on a build that has it. Experts beyond the RAM are read from the disk (`-nr`, `GGML_CPU_MOE_WILLNEED=1`) |
| llama.cpp, a model with an indexer | `-ub` is the largest of 512, 256 and 128 that holds weights and context on the card |
| strata | `--resident-budget-gib` MemAvailable less 24 GiB (at least 8), `--expert-cache auto`, `--adapt-async 1`, `--conversation-cache-mib 8192`, DFlash2 drafts when its pack is there, else the MTP layer, this repository's hipBLASLt table when it fits the card and the library |
| strata-inkling | `--max-context` 262144, `--parallel 1`, `--conversation-cache-mib 8192`, `--draft dflash2 --draft-beam 1 --draft-adapt` when the drafter sits beside the model |
| strata-q4 | `--max-context` 1,048,576, `--kv q4_0`, `--kv-resident 32768`, `--spec 4`, and the resident RAM mode when the experts do not all fit the card |
| strata-nemochonk | `--ctx` 1,048,576, `--kv q4_0`, `--chunk 2048`, `--mtp-depth 3`, `--cpu-threads 12` |

`POST /api/engine/start` (and the flags of `firemine start`) may override:

| Engine | Options |
|---|---|
| strata | `max_context`, `kv`, `kv_resident`, `resident_budget_gib`, `vram_reserve_mib`, `expert_cache`, `prefill`, `file_tier` (`auto`, `direct`, `cached`), `spec`, `vision`, `gpu` |
| strata-inkling | `max_context`, `gpu`, `drafter` (`dflash2`, `off`) |
| strata-q4 | `max_context`, `kv`, `kv_resident`, `vram_reserve_mib`, `expert_cache`, `prefill`, `spec` (at least 2), `gpu`, `drafter` (`mtp`, `dflash2`) |
| strata-nemochonk | `max_context`, `spec` (0 to 5; 0 is no drafts), `cpu_threads`, `chunk`, `expert_profile` |
| llama.cpp | `max_context`, `ubatch`, `short_ubatch` (`<step>:<cells>[,...]`), `gpu_layers`, `cpu_moe_layers`, `no_repack`, `expert_readahead`, `spec`, `draft_vocab`, `drafter` (`mtp`, `dflash2`, `dspark`), `draft_cpu_moe` (whether the experts of a drafter that has some stay in the RAM), `moe_cache_mib`, `moe_cache_cpu_share`, `load_mode` (`none`, `mmap`), `threads`, `draft_ubatch`, `prompt_cache_mib` |

Other keys are refused (400 `bad_options`). An option that changes the memory has the row made again for it, and a start that
the machine cannot serve is refused with the row's message: the launcher never starts another context or another drafter than
the one asked for. Flags of an engine that are not options go in `<engine>.extra_args`, variables in `<engine>.env`.

### Adopted start options

A registered model can carry the start that was adopted for it: `options.start` of its registry entry, `{"engine", "options",
"config_patch"}`. Only overgear's `adopt` writes it, once a calibration has measured that start.

- A start that names no engine, or names the adopted one, starts the adopted engine with the adopted options and the
  request's laid over them key by key. A start that names another engine ignores the adopted options.
- `config_patch` holds what the engine takes beside its start options (`extra_args`, `env`, the K/V type and the other keys of
  `PATCHABLE` in `firemine/config.py`). Only this start has it: `config.json` does not change. A patch that names a device, a
  path, a port or another engine's section is refused.
- An adopted `short_ubatch` says that the start has larger steps for a prompt; which steps comes from the
  [measured steps](#measured-steps) for the start that is made.

`GET /api/models` gives each model a `start` beside its `decision`: `null`, or the engine and the context of what a start with
no options begins, or the `error` that would refuse it. Clients (opencode, Claude Code) are told the context of that start.
The list is ordered by context, then by measured speed, then by registration.

### Cost model (estimates)

Decode time per token is the bytes read per token divided by the effective bandwidth of where they live; prompt reading is
compute over FLOPs per token.

```text
Strata   decode = 1 / ((dense + KV/token * estimate_context_tokens) / (vram_bw * strata_decode_efficiency)
                       + experts * top_k / n_experts * (f_vram / vram_rate + f_ram / host_expert_bw + f_ssd / ssd_bw))
prefill  = gpu_compute_tflops * strata_prefill_efficiency / (2 * active parameters)
```

Strata's figure is an estimate with assumed efficiencies. strata-inkling's (107.6 tok/s), strata-q4's (a line through two
measured files) and strata-nemochonk's (86.7 tok/s) are measurements of one file each on a Radeon RX 7900 XTX: on another
card they only rank the engines until you calibrate. The llama.cpp engines have no speed estimate.

Every constant, with its unit and the measurement or assumption behind it, is in `COST_CONSTANTS` of `firemine/matrix.py`.
`GET /api/matrix` returns them, and the `cost` section of the configuration overrides them. The ones that you may want to
change for your PC:

| Constant | Value | What it sets |
|---|---|---|
| `context_cap_tokens` | 65536 | the longest context suggested for llama.cpp and strata |
| `min_context_tokens` | 4096 | the smallest context that the memory gates ask for |
| `vram_runtime_reserve_mib` | 512 | VRAM left to the driver and the runtime |
| `display_margin_mib` | 384 | VRAM left beyond what other programs hold when it can be read |
| `display_reserve_mib` | 3072 | VRAM left to a desktop when it cannot be read |
| `llama_workspace_mib` | 2048 | the fixed part of llama.cpp's compute buffers, for a kind of model with no measured terms |
| `llama_ram_left_gib` | 8 | RAM kept for the system beside weights that llama.cpp holds on the host |
| `llama_cache_ram_left_gib` | 5 | the same for the pinned load mode of the expert cache |
| `llama_cache_margin_mib` | 1024 | VRAM that the expert cache leaves free |
| `llama_mtp_draft_tokens`, `llama_dflash2_draft_tokens`, `llama_dspark_draft_tokens` | 1, 3, 5 | draft lengths |
| `llama_dspark_context_mib` | 2097 | VRAM that a DSpark drafter takes beyond its weights on the card |
| `strata_ram_left_gib` | 24 | RAM kept beside Strata's resident budget |
| `strata_q4_ram_left_gib`, `strata_q4_ram_floor_gib` | 6, 3 | RAM that the resident mode should leave, and must leave |
| `strata_nemochonk_ram_left_gib` | 5 | RAM that strata-nemochonk must leave |
| `inkling_ram_left_gib`, `comfyui_ram_left_gib` | 6, 8 | the same for those engines |
| `ssd_bandwidth_gbs` | 0.4 | the reading speed of the disk; the value is a SATA disk's |

### llama.cpp: memory per context token

The context that the matrix suggests for a model that is whole in VRAM is the room left divided by what one context token
costs. A context larger than the room does not fail on Vulkan: the buffers that do not fit go to system memory without a word
and decode falls (Qwen4-35B-A3B: from about 175 to 72 tok/s). On HIP the allocation fails and the engine ends.

- **Weights on the card**: the file's weights less what llama.cpp keeps on the host: `token_embd.weight` (unless it is also
  the LM head) and a per-layer embedding table. A table over 4 GiB of an architecture that llama.cpp marks lazy (`deepseek41`,
  `qwen4exp`, `gemma4`, `hy_v4_flash`) is read from the file row by row and counts nowhere.
- **K/V**: attention layers x 2 x `head_count_kv` x `key_length` x the bytes of the K/V type (f16 2, q8_0 34/32, q4_0 18/32).
  An MTP head's layer counts only when the start drafts with it.
- **Compute buffers**: each row of the micro-batch has a mask of the K/V, 2 bytes per context token and per llama.cpp context:
  1,024 bytes a token at `-ub 512`. A row past 512 also costs its activations.

Kinds of model with terms of their own, each measured on one model:

| Kind (header) | Model measured | Cost of a context token at `q4_0` |
|---|---|---|
| an indexer with one pooling block (`qwen4exp`) | Qwen4-35B-A3B | 12,616 bytes at `-ub 512`, 10,568 at 256, 9,544 at 128, with MTP drafts |
| K/V source layers (`deepseek41`) | DeepSeek-V4.1-Flash UD-IQ1_S | 5,932 bytes, and 1,653 MiB fixed |
| sliding-window layers (`<arch>.attention.sliding_window_pattern`) | Muse-Glimmer-1.5-30B-Heretic Q4_K_M | 4,768 bytes at `-ub 512`: only the full layers grow with the context |
| one K/V head count per block (`nemochonk`) | Mistral 5 Nano MXFP4 | 6,004 bytes on Vulkan and 7,040 on HIP with MTP drafts ([Memory of nemochonk](#memory-of-nemochonk)) |

`llama-hip` takes `llama_hip_workspace_mib` (965 MiB) more than Vulkan, and `llama_hip_compute_bytes_per_token` (1,900) more
for each token and context. These two were fitted to two points of one model; no HIP start was measured at another `-ub`.
Another model with one of these headers is charged the terms of the model that was measured. `scripts/overgear memfit` replaces
a formula with what your card really pays.

### The VRAM the engine will hold

A llama.cpp row says in `engine_vram` what the card will hold once the engine is ready, so that a measured start can be
compared with one number: `vram_bytes` = `fixed_bytes` + `context` x `context_bytes_per_token`. `fixed_bytes` is the weights on
the card, the drafter with its buffers and the fixed terms; the margins (runtime, display) are not in it. `peak_bytes` is what
a request adds at the most. `from` is `formula` or `measured`. The key is null when nothing sizes the context, when the engine
does not run the model, and for a plan with an expert cache, which takes whatever room is left.

Checked on Muse-Glimmer-1.5-30B-Heretic Q4_K_M at `-ub 512` (llama-vulkan), GiB:

| Start | `engine_vram` | Measured |
|---|---|---|
| 262,144 tokens, DFlash2 drafter | 18.957 | 18.924 |
| 1,048,576 tokens, DFlash2 drafter | 22.449 | 22.416 |
| 262,144 tokens, no drafts | 16.414 | 16.430 |

### Measured memory

`scripts/overgear memfit <model> --engine <engine>` starts a model a few times and reads the card
([how](../overgear/docs/reference/machine.md#overgear-memfit)). The figures are kept in the registry entry,
`measured_memory` = `{<engine>: figures}`:

| Key | What it is |
|---|---|
| `kv_bytes`, `ubatch`, `draft_ubatch`, `drafter` | what the starts ran with |
| `context_bytes_per_token` | what the card pays for a token of context |
| `beside_weights_bytes` | what the engine holds beside the weights whatever the context |
| `holds` | `{context, vram_bytes}`: the longest context that a start held, and the most that such a start took |
| `of`, `build`, `at` | the model that was measured, the engine's build, and when |

A row that starts with the same first four values uses them in place of the formula, for any quantization of the model. An
explicit context is then limited to what fits. Two kinds of model keep the formula: one with an indexer, and a dense one whose
weights do not fit the card.

### Measured steps

llama.cpp reserves its compute buffers for a step of `-ub` tokens at the whole context. While few cells of the context are in
use, a prompt can be read in larger steps inside the same buffers (`short_ubatch`, patch 0048). Up to how many cells each step
fits has no formula. `scripts/overgear steps <model> --engine <engine> --context <tokens> [--drafter <drafter>]` asks the engine itself, before it
loads anything ([how](../overgear/docs/reference/machine.md#overgear-steps)). The registry entry keeps the answers,
`measured_steps` = `{<engine>: [figures, ...]}`:

| Key | What it is |
|---|---|
| `kv_bytes`, `ubatch`, `experts_on_host`, `drafter` | what the start ran with: the bytes of a K/V value, the micro-batch, whether layers of experts were kept in RAM, and what it drafted with (`mtp`, `dflash2`, `dspark` or null: the target's buffers hold what a drafter file reads of its layers, for every token of a step) |
| `context` | the context whose buffers are reserved |
| `steps` | `[[tokens of a step, the most cells in use for it], ...]`, the smallest step first; `[]` when no larger step fits |
| `reserved_mib`, `adds_mib` | the MiB of the compute buffers, and what the steps add to the K/V cache (64 at the most) |
| `build`, `at` | the engine's build, and when |

A start uses the figures of the longest measured context that is no longer than its own. A row that keeps experts in RAM has
them by itself; any other gets them only when overgear found them faster. Run `overgear steps` again after a build of the
engine: the launcher does not compare `build`.

## llama.cpp patches

`scripts/llama-patches` holds firemine's changes to the pinned llama.cpp (`1579b025`, tag b12977). `scripts/build-llama.sh`
applies them in name order to a clean checkout; a patch that no longer applies stops the build. They are the pinned build's
only: `llama-next` carries none and `llama-fm` has its own. Make one with `git format-patch` from a clone of the pinned commit
where each change is one commit. overgear edits this table when it moves the pin.

| Patch | What changes |
|---|---|
| 0001, 0007, 0008 | MTP draft vocabulary: with `LLAMA_MTP_DRAFT_VOCAB_FILE` the loader copies the listed rows of the LM head beside it, and the MTP graphs of `qwen35moe`, `qwen35` and `qwen4exp` draft among those ids |
| 0002 | Vulkan: one mat-vec-id dispatch for all the tokens of a batch, and the expert-weight MUL fused for several tokens |
| 0003 | Vulkan: the gated delta net writes its state straight into the recurrent cache |
| 0004 | Vulkan: MUL_MAT and ADD fused for up to `ggml_vk_mul_mat_vec_max_cols` columns, not only one |
| 0005 | Vulkan: RMS_NORM and SCALE fused, with the reduction order of the unfused norm |
| 0006 | Vulkan: RMS_NORM and MUL also write the q8_1 quantization that the next mat-vecs read |
| 0009 to 0019 | Qwen4-35B-A3B decode, first round: fused activations and hyper-connection steps, mat-vec shaders that apply a following SCALE, graph changes that change no order of a sum |
| 0020 to 0026 | second round: SWIGLU and DSV4_HC_PRE write the q8_1 quantization of the next mat-vec, the shared expert sits between router and routed experts, norms and gates in one dispatch; 0026 has the fusions refuse operands that they would skip |
| 0027 to 0034 | third round: the gated delta net, the sum of the experts and the norms; 0027 fixes a crash in the dependency tracking of fused groups; 0034 is the adversarial `test-backend-ops` cases |
| 0035, 0036 | the DFlash2 drafter of Qwen4-35B-A3B reads the layer input that its checkpoint was trained on, and its converter takes the vocabulary through the right tokenizer |
| 0037 | ggml-cpu: with `GGML_CPU_MOE_WILLNEED=1` the kernel is asked to read the slices of the experts that a batch uses before the threads touch them |
| 0038 | ggml-cpu: the first `mul_mat_id` of a MoE layer hints the experts of the layer's other projections too, so the three reads overlap |
| 0039, 0040, 0041 | Vulkan, prompts: flash attention dequantizes `q4_0` K/V once a node into an F16 copy (0039, upstream #30738), staged in shared memory past about 271,000 cells (0040, upstream #33683), and grows it only while `GGML_VK_FA_SCRATCH_RESERVE_MIB` stay free (0041) |
| 0043 | Vulkan, prompts: the int8 cooperative matrix products read the words of a step of Q3_K to Q6_K once |
| 0044 | Vulkan: the RMS norm issues all the loads of a row at once |
| 0045 | Vulkan, RDNA3, decoding with drafts: Q6_K mat-vecs of 3 to 8 columns through the integer kernel, which rounds the activations to q8_1 |
| 0046 | Muse Glimmer's tool calls: a call that opens the answer is written under the grammar |
| 0047 | ggml-cpu: dot products of IQ1_S and IQ2_XXS with AVX-512 VNNI, the same bits as the AVX2 code |
| 0048 | `LLAMA_UBATCH_SHORT=<step>:<cells>[,...]` (start option `short_ubatch`): a prompt is read in larger steps while few cells of the context are in use |
| 0049 | ggml-cpu: the threads share the hints of 0037 and 0038 |
| 0050 | Vulkan: the experts of a prompt that are in host memory go to the card through staging buffers that 8 threads fill; those not in RAM are read with `O_DIRECT`, past the page cache |
| 0051 | llama, Vulkan: 12 threads read the experts of a prompt while the card computes, into 2 GiB of dma-buf memory; needs the right to `/dev/udmabuf` |
| 0052 | Vulkan: an allocation in the 200 ms after a free waits until the driver reports the memory free, so it does not land in system memory |
| 0053 | Vulkan, RDNA3: products of Q4_K and Q6_K with 1 to 8 columns read each weight once |
| 0054 | Vulkan, RDNA3: in a step with drafts one workgroup takes two tokens, so each cell of K and V is decoded once for both |
| 0055 | llama, ggml (2027-01-01): the last 8 graphs of at most 16 tokens stay built, each with a scheduler of its own. A context held one graph, and a step with another number of tokens than the last one built it, split it between the backends and placed it again: with drafts that is most steps, 6.0 ms each for the 5,339 nodes of DeepSeek-V4.1-Flash and about 1 ms for Muse-Glimmer-1.5. Only one graph runs at a time, so the kept ones use the compute buffers that the context has reserved already: no memory of the card. The answers are the same to the last token. `LLAMA_GRAPH_SLOTS=<n>` sets how many are kept, 0 none. Measured in [amd-rdna3.md](amd-rdna3.md#llamacpp-patch-0055-the-graphs-of-the-last-small-steps-stay-built-2027-01-01) |

What was checked, and what is known to differ:

- **0001 to 0036 change no arithmetic on Vulkan.** With the same drafts the patched build answered byte for byte as the build
  without them. An answer is the same only when both sides replay the same history of requests: this holds with or without
  patches.
- **On HIP, answers to long prompts differ in rounding** (from 0032): ggml's own fusion then runs a norm and a rope as one
  kernel. Perplexity did not change (4.1752 against 4.1744, ± 0.0498), and the first choice changed at 2.1 % of the positions
  of the test text.
- **0039, 0040 and 0045 change roundings.** They were judged blind against a reference, with no loss within limits that were
  fixed before the run.

The speeds with and without each group are in [amd-rdna3.md](amd-rdna3.md#vulkan-decode-fusions-patches-0009-to-0034).

### MTP draft vocabulary

A draft step of an MTP head multiplies its hidden state by the whole LM head, which is most of the step's bytes. With a draft
vocabulary the drafts choose among a list of token ids only. The target still checks every draft against its whole
vocabulary, so a token that is not in the list can only be missed by the drafts.

- Lists live in `firemine/mtp_vocab`, one per tokenizer, named
  `<tokenizer.ggml.model>-<tokenizer.ggml.pre>-<number of tokens>.txt`, one id per line.
- The matrix picks the list for a GGUF with an MTP head whose architecture reads it in the engine's build
  (`draft-vocabulary.txt`, [The architecture list](#the-architecture-list)), and counts the copied rows (110 MB for
  Qwen4-35B-A3B). strata-nemochonk takes the same lists as `--draft-vocab`.
- `scripts/make-mtp-vocab.py` makes a list: the control tokens, the ids of 100 answers of the model
  (`scripts/mtp_vocab_prompts.py`), then the ids of the text files that you give it, then the lowest ids. The order matters: the
  first 65536 ids alone miss common words of languages that the tokenizer added late.

### DFlash2 drafter

A DFlash2 drafter is a small GGUF of its own that reads the hidden states of some layers of the target and proposes a block of
tokens at once. A model with no MTP head drafts with the DFlash2 drafter that fits it, by default. A model with a head drafts
with the head; `--drafter dflash2` on a start chooses the drafter instead, because which one wins depends on the text: on
Qwen4-35B-A3B it is faster on code (+36.1 %) and slower on Italian prose (-24.9 %).

- The launcher looks for the drafter in the model's folder, then in `models_dir` and the folders directly inside it. It must
  fit the target by its header. When several fit in one place, none is chosen and the warning `drafter_unavailable` names them.
- `--spec-draft-n-max` is `llama_dflash2_draft_tokens` (3), at most the drafter's block size less one. `spec` on a start sets
  another length.
- The drafter's file and its own buffers are counted in the card's memory.
- Against no drafts, on Muse-Glimmer-1.5-30B-Heretic Q4_K_M: prose 40.2 to 71.7 tok/s, code 39.9 to 87.2, prompt reading not
  different.

A start that asks for a drafter that cannot run is refused (400 `bad_options`): the launcher does not start another one.

### DSpark drafter

A DSpark drafter is the other kind of drafter file that llama.cpp runs beside a target: the same `general.architecture` = `dflash`, with a Markov head (`markov_w1.weight`) that proposes the tokens of a block one after
the other, and a confidence head that gives each a probability. **It is the default of a GGUF with no MTP head that it fits**, as a DFlash2 one is, and the start option `drafter` = `dspark` asks for it in place of a head.
What the section above says of a drafter file holds for it: how it is [found](#dflash2-drafter), that several which fit are refused, whatever their kinds, and that a start with no drafts looks for none. What differs:

- **The launch.** `--spec-type draft-dspark -md FILE -ngld all --spec-draft-n-max N --spec-draft-p-min 0.6`, with N = `llama_dspark_draft_tokens` (5) cut to what the drafter's block allows: `dflash.block_size` when it samples
  from the anchor (`dflash.sample_from_anchor`, a block of 5 is 5 drafts), else one less. The floor (`DSPARK_P_MIN` of `firemine/engines/llama.py`) ends a block at the first token that the drafter is unsure of; a
  `--spec-draft-p-min` in `extra_args` comes after it and wins.
- **Its experts.** A DSpark drafter may be a MoE itself: of the 7.97 GB of the one of DeepSeek-V4.1-Flash 7.22 are experts (128, of which a token uses 3). When the card does not hold the target whole they stay in the host's
  memory with the target's (`-cmoed`, `draft_cpu_moe` of the row), where they count as RAM, and the card gives its room to the target's layers; when it does, the drafter is on the card whole. The start option `draft_cpu_moe`
  (`true` or `false`) says it for one start, and is refused for a drafter that has no experts.
- **Memory.** Beside its tensors on the card a start pays `llama_dspark_context_mib` (2,097 MiB): the drafter's own context and buffers, and what the target's compute buffers grow by to hand over the layers that it reads. For
  DeepSeek-V4.1-Flash at 524,288 tokens it is one layer of experts more in the RAM (37 in place of 36). Because the target's buffers are others, the larger steps for a prompt are measured with the drafter and kept by it
  ([Measured steps](#measured-steps)).

Measured on DeepSeek-V4.1-Flash UD-IQ1_S (`deepseek41`, a MoE of which the launcher keeps 36 layers of experts in the RAM and reads the rest from the NVMe disk; no MTP head in the file) with Unsloth's drafter in Q8_0 on the RX 7900 XTX,
`llama-vulkan` at pin `1579b025` with the patches, `-c 524288`: two series of overgear, no drafts against 5 drafts with the floor 0.6, old new new old, medians of the arms in tok/s (the whole record is in
[amd-rdna3.md](amd-rdna3.md#the-dspark-drafter-of-deepseek-v41-flash-2026-12-31-and-2027-01-01)):

| Workload | no drafts | DSpark | verdict |
|---|---|---|---|
| prose, unseen (u2) | 12.3, 12.5 | 11.9, 11.8 | slower, -4.6 % |
| code, unseen (u5) | 12.3, 12.1 | 16.8, 16.6 | faster, +36.8 % |
| after a prompt of 79,804 tokens (w4) | 9.1, 9.1 | 11.7, 11.9 | faster, +29.9 % |
| reading that prompt | 78.0, 77.8 | 77.1, 77.4 | no difference measured |

It is on by default all the same, as drafts are on every model here that can have them, and as DFlash 2 is for Inkling-2-Mini with the same exchange. Who wants only prose of it starts it with `spec` 0.

Why 5 drafts and a floor of 0.6: **one run of each start**, 2026-12-31, `--n-cpu-moe 37` with the drafter, 3 prompts of each kind, 256 tokens, medians in tok/s. It said which start to measure in a series and is no verdict.

| Start | Italian prose | code |
|---|---|---|
| no drafts (three starts, spread over the evening) | 10.67, 10.62, 10.84 | 10.08, 10.08, 10.29 |
| 1 draft | 10.36 | 11.59 |
| 3 drafts, no floor | 9.21 | 13.31 |
| 3 drafts, floor 0.6 / 0.8 | 10.75 / 10.58 | 13.15 / 13.36 |
| **5 drafts, floor 0.6** / 0.8 | **10.81** / 10.19 | **14.30** / 12.60 |
| 5 drafts, floor 0.7, the drafter whole on the card and the target's experts of 40 layers in the RAM | 10.57 | 14.00 |

The card held 20,359 MiB without the drafter, 23,173 with it (`-cmoed`) and 20,811 in the last row. The prompts were read in the same time. The answers part from those without drafts where the next two words are close (.37 and .22 of the
probability, .23 and .22), at places where the same engine without drafts, asked again from there, does not repeat itself either.

## llama-next

`llama-next-vulkan` and `llama-next-hip` are a second llama.cpp at upstream's tag b13448, for the architectures that the pinned
one does not read. Moving the pinned build there would mean porting its patches, about 30 of the first 38 of which conflict;
so the models that profit from them stay on it. The second pair uses the same adapter, start options and cost constants.

### The build

`scripts/build-llama-next.sh` is a copy of `scripts/build-llama.sh` with its own `PIN=` line, checkout, build directories and
patch directory, and no other difference in code (`tests/launcher/test_llama_arch.py` fails when another line differs). A
change to how llama.cpp is built is made in all three scripts.

### The architecture list

Every llama.cpp build ends by writing two files beside its `bin/`:

- `architectures.txt`: the names in the architecture table of the source that was built
  (`python3 -m firemine.llama_arch CHECKOUT` prints them). The `llama-fm` build lists only the names that overgear wrote.
- `draft-vocabulary.txt`: the architectures whose MTP drafts read a draft vocabulary in this build.

A missing or empty `architectures.txt` is an unknown list, not an empty one. A list says what the source names, not what
starts: a model of a listed architecture can still fail to load, and a calibration records that.

### The build stamp

Every pinned build of a language engine ends by writing `build-stamp.json`: `{"pin", "patches", "script", "tools", "since"}`.
`pin` is the commit, `patches` the sha256 over the patch files, `script` the sha256 of the script's code without comments and
the `PIN=` line, `tools` the version of each tool of the build, and `since` the time from which that content is the engine in
use. `firemine/build_stamp.py` is the one place that knows its form.

The stamp is made before anything is compiled and written after everything else is on the disk, so a build that fails leaves
none. The pin, the patches and the script decide whether a run has anything to build; the tools do not (`--again` builds with a
new compiler). overgear measures only an engine whose stamp proves that it is the repository's pin and patches.

### The architecture gate

- The list is known and lacks the architecture: the gate `architecture` fails, and the message names the llama.cpp engines that
  read it.
- The engine has `defer_to` and an engine that it defers to reads the architecture: the gate `architecture_deferred` fails, so
  the model keeps the patches of the other build.
- The list is unknown: there is no gate and the row has the warning `architecture_unchecked`, except for names that begin with
  `fm-`, which only the `llama-fm` pair is assumed to read.

### What a build without patches refuses

Three start options act only through firemine's patches: `draft_vocab` (0001, 0007, 0008), `expert_readahead` (0037, 0038) and
`short_ubatch` (0048). On a build that is not `patched` the matrix gives the row none of them, and a start that asks for one is
refused (400 `bad_options`).

### Backends and cost constants

`FLAVOURS` in `firemine/engines/llama.py` says which backend an engine has. The Vulkan engines get Mesa's device selector and
`--device Vulkan0`; the HIP engines take the two HIP terms of the [memory formula](#llamacpp-memory-per-context-token). Every
`llama_*` constant was measured on b12977 and is reused for b13448 as an assumption.

### Memory of nemochonk

The terms were read from the header and from llama.cpp's source, and the compute buffers were fitted to five starts of Mistral 5
Nano at 1,048,576 tokens. The plan is 63 to 185 MiB over each of them.

- Only the attention layers cache K/V: 8 of the 40 trunk blocks, and the MTP block with drafts. A token costs 2,880 bytes at
  `q4_0`, 3,240 with the MTP block.
- The recurrent state is fixed: 54.19 MiB for the 32 recurrent layers. llama-server keeps up to 33 copies of it in RAM
  (1.75 GiB), because it cannot be rolled back.
- Compute buffers: on HIP each row of the micro-batch costs 6 bytes per cached token in the target and 4 in the drafts'
  context, so the plan keeps the drafts' micro-batch at 32. `-ub 2048` asks for one buffer of 12.5 GiB and fails. On Vulkan
  nothing grew with the micro-batch: 1,382 bytes a token in each context.
- `--n-cpu-moe 38` moves every trunk expert to RAM: the last trunk block with experts is 37.

### The expert cache

llama.cpp b13448 can keep the most used experts of the blocks whose experts stay in RAM in a buffer on the card
(`docs/moe-cache.md` of its checkout). The matrix plans it on the engines whose `moe_cache` is true, and on any other for a
start that asks for it, for a mixture of experts that does not fit the card: every expert of the trunk stays in RAM, and the
cache gets the VRAM that the dense weights, the context, the buffers and the margins (`llama_cache_margin_mib`,
`llama_cache_desktop_mib`) leave, in steps of 64 MiB.

Measured in exploration on Mistral 5 Nano at 1,048,576 tokens with one MTP draft, on a Radeon RX 7900 XTX (short runs, not a
verdict):

| Start | Decode | Notes |
|---|---|---|
| `--n-cpu-moe 31`, no cache, Vulkan | 28 tok/s | |
| `--n-cpu-moe 38 --moe-cache-mib 8000`, HIP | 43 to 44 tok/s | the card is full: 25.7 of 25.75 GB |
| the same with `-lm none --moe-cache-cpu-share 0.9 -t 14` | 50.6 tok/s | 48.3 GiB of pinned RAM |
| a cache of 9,000 MiB on Vulkan | did not start | a bank of 4,500 MiB is over the 4,096 MiB that a Vulkan buffer holds |
| a cache of 7,000 MiB on Vulkan, `-ub 1024`, CPU share 0.5 | 33.5 tok/s | |

**Load mode.** `-lm none` reads the host weights into pinned memory that the kernel cannot evict. The plan uses it only when the
RAM leaves `llama_cache_ram_left_gib` free after it, and then caps llama-server's prompt cache at 512 MiB; otherwise the file is
mapped. `load_mode` on a start is taken as asked, and a start that asks for `none` without the RAM for it is refused.

**The early cache.** The build of `llama-vulkan` and `llama-hip` has an earlier cache, which looks its slots up on the host. The
matrix plans it only when a start asks for it with `moe_cache_mib`, and the row then warns `expert_cache_early`; patch 0051, which
reads the experts of a prompt while the card computes, is off beside it. `cache_room_mib` of a row without a cache is the size
that fits in the place of the layers that the row keeps on the card (`null` when a cache of that size would be of no use). Where
the llama-server does not take `--moe-cache-mib`, the two options are refused (400 `bad_options`). It ran four times by hand, on
DeepSeek-V4.1-Flash with its experts on an NVMe disk: single runs, no verdict ([amd-rdna3.md](amd-rdna3.md)).

Not known: the planned size itself was not run, nor the cache at a context other than 1,048,576 tokens on the second build.

### The proxy's effort

Every chat template has its own words for `reasoning_effort`, and some raise an error for any other. The launcher reads the
words in the template of the model's file (`firemine/efforts.py`), and the proxy turns the effort that a request to
`/v1/messages` names into the nearest of them:

| The template's words | low | medium | high | xhigh | max |
|---|---|---|---|---|---|
| low, high, max (NemoChonk) | low | high | high | max | max |
| xhigh, medium, low (Qwen3.8) | low | medium | xhigh | xhigh | xhigh |
| low, medium, high, xhigh (Muse Glimmer) | low | medium | high | xhigh | xhigh |

A request goes on as it came when the template lists no vocabulary, when it names no effort, when it sets its own
`reasoning_effort`, and when it asks for none or off.

## llama-fm

`llama-fm-vulkan` and `llama-fm-hip` are a third llama.cpp, for models whose architecture no engine read. Such an architecture
is often a new combination of parts that llama.cpp has already, and overgear writes the support for it.
`scripts/build-llama-fm.sh` builds tag b13448 with `scripts/llama-fm-patches`, whose README says what each patch does and how
the part of one model is added and taken away.

- Every architecture made here has a name that begins with `fm-`: `fm-composed`, one graph steered by keys of the model's file,
  and `fm-<name>` for a model with a part that no key describes. The launcher offers this build for those models and nothing
  else, and offers those models nothing else.
- The pin does not move: the patches are written against the interface of the model files at that commit.

No model has run on these engines on a card yet. Their numbers were checked on the CPU with tiny models.

## Preparing Strata

`strata` and `strata-inkling` run upstream Strata (github.com/Niko1221/Strata) v0.2.23, one checkout and one build for both.
`scripts/build-strata.sh` fetches the pinned commit into `~/.cache/firemine/strata`, applies `scripts/strata-patches`
([what they do](../scripts/strata-patches/README.md)) and builds both engines and the picture reader. `--arch` names another
HIP target than the one of the launcher's GPU.

Qwen3.8-Flash-Next on `strata` needs, besides the GGUF shards:

1. the engine: `scripts/build-strata.sh`;
2. the Python environment, `~/.local/share/firemine/venv-strata`: the same script makes it from
   `~/.cache/firemine/strata/terminal/requirements.txt`, and `--python` makes it alone;
3. a pack, made from shard 1 with that Python, from `engines/strata`:
   `python tools/iq_pack.py --gguf <shard 1> --out ~/.local/share/firemine/strata/packs/<variant> --compat-bf16`, where
   `<variant>` is the shard's name without `-00001-of-0000N.gguf`. The launcher looks for `<gguf dir>/<variant>.pack`, then for
   that folder, or takes the pack given with `add --pack DIR`;
4. optionally the MTP drafter in `~/.local/share/firemine/strata/mtp/rt` (`tools/mtp_fetch.py`, `mtp_pack.py`, `mtp_rt.py`) and
   the DFlash2 drafter in `~/.local/share/firemine/strata/dflash2` (`tools/dflash2_fetch.py fetch`). Without a drafter Strata
   drafts from prompt lookup only;
5. optionally the vision projector beside shard 1 ([Pictures](#pictures)).

firemine first ran this model on its own fork of Strata. Upstream v0.2.21 replaced it after a comparison on the RX 7900 XTX:
prompts +16 to +37 %, decode +7 to +8.5 % ([amd-rdna3.md](amd-rdna3.md#strata-upstream-0221-against-the-fork-2026-11-2425)).
`engines/strata` keeps the pack tools, the expert profiles and the hipBLASLt table.

### The run

For every start the launcher writes a run configuration in the state folder and runs, from the checkout,

```text
<venv python> <root>/terminal/serve/server.py --engine strata --config <that file> --port <P> --host 127.0.0.1
  --no-api-key --offline
```

The server applies rules of its own to the arguments. The launcher writes `drafting` and `user_args` so that they keep its
choice of drafter, window and confidence. The server refuses DFlash2 for a model id that contains `coder`, `swift` or `nvfp4`
and starts the MTP layer. The port stays closed while the model loads; then `GET /health` answers `"loaded": true`.

The engine switches on by itself two options that change bits: 8-bit hyper-connection weights (`STRATA_HC_Q8`) and fused prompt
experts (`STRATA_PF_FUSED`). `strata.env` turns either off at the cost of part of the speed. With the fused experts the fork
had aborted at random on prompts of about 300,000 tokens; upstream's engine read six such prompts without an abort, which does
not prove the abort gone.

### Pictures

Flash-Next reads pictures with upstream's `strata-vision` on the CPU and the model's projector, `mmproj-*.gguf`, in the folder
of shard 1. Pictures are on when `strata.vision` is `cpu`, the reader is built and exactly one projector is there; without them a
request with a picture is answered 400. A picture becomes at most `strata.vision_max_tokens` (1024) tokens: at the server's own
limit of 300, the text of a screenshot was misread (4 of 7 lines right, against 7 of 7). A picture takes about 3 to 4 s of CPU
the first time.

## strata-inkling

Inkling-2-Mini (26.4B parameters, 3.4B active, trained context 1,048,576 tokens) runs on upstream Strata's separate engine
`strata-inkling`, from the same checkout and build as `strata`, behind the same Python server. The engine's arguments are

```text
--native <gguf> [--max-context N] --parallel P --conversation-cache-mib M
  --draft dflash2 --draft-beam 1 --draft-adapt | --draft off      <strata_inkling.extra_args>
```

`P` is `strata_inkling.parallel`, the engine's request slots, 1 by default: a coding agent's load was slower with 2 or 4 slots
([amd-rdna3.md](amd-rdna3.md#request-slots-with-a-coding-agents-load)). The first start of a model exports its tokenizer into
the state folder.

### Conversation cache

firemine's patch 0004 gives the engine a cache in RAM for conversations that another one displaced
(`strata_inkling.conversation_cache_mib`, 8192; 0 turns it off). When a prompt does not continue the slot's conversation, the
engine copies that conversation to RAM; when a later prompt continues a parked one, the engine copies it back, byte for byte. A
30K-token conversation takes about 0.75 GB, about 55 ms to park and 30 ms to come back, against 18 s to read it again. A
conversation under 1024 tokens, with pictures, or larger than the budget is not parked, nor is one that would leave MemAvailable
under 2560 MiB. The cache ends with the engine.

### Drafter

The drafter is DFlash 2: `dflash2.safetensors` (551.6 MB) beside the model. It is on by default and lossless: its answers are
byte-identical to those without it. On UD-Q4_K_XL code ran at 151.4 to 153.6 tok/s against 99.4 without it, and Italian prose at
94.6 to 95.0 against 101.8. Without the file the row has the warning `no_drafter` and the engine starts with `--draft off`.

### Context

The suggested context is 262,144 tokens: by the arithmetic of upstream's own planner it is the largest at which the experts and
the whole K/V (in FP8, which the engine picks by itself) fit a 24 GB card together, and it is the one that was started and
measured. 524,288 would be 4.9 GB too large, and what that does to speed was not measured. `cost.inkling_context_tokens` changes
the suggestion. The FP8 K/V is lossy; `strata_inkling.extra_args: ["--kv", "fp16"]` forces the lossless format.

## strata-q4

Qwen4-35B-A3B (40 layers and an MTP block, 35B parameters, 3B active, a per-layer embedding table that is read on the host,
trained context 1,048,576) runs on upstream Strata v0.2.31 compiled for its shape (`-DSTRATA_GEOMETRY=q4_lite`). Its
`general.architecture` is `qwen4exp`, as Flash-Next's: the geometry tells them apart. `scripts/build-strata-q4.sh` fetches the
commit into a checkout of its own, applies `scripts/strata-q4-patches` ([README](../scripts/strata-q4-patches/README.md)), builds,
and makes the Python environment. The checkout is separate because the patches of v0.2.23 do not apply to v0.2.26 or later.

**Prepare a model.** `scripts/strata-q4-prep.sh <shard 1>` makes, in `<model dir>/strata/`, what the engine reads:

| File | Content |
|---|---|
| `trunk40.gguf` | the 40 trunk layers as a GGUF of their own, byte-exact: 38.8 GB for UD-Q8_K_XL |
| `pack/`, `pack-resident/` | the dense weights, the experts' offsets and the tokenizer; links to them for the resident mode |
| `rt/` | the MTP layer, made from Qwen's own weights of a pinned revision (1.72 GB fetched), and its draft vocabulary |
| `expert-profile-40x256.bin` | every expert ranked alike |
| `dflash2.pack` | the DFlash2 drafter, when a checkpoint that fits the model is found beside it or in `models_dir` |

A second run does nothing; a file older than what it was made from is made again; `--force` makes everything again. The
warning `strata_q4_not_prepared` names what is missing.

**Two modes.** When every expert fits the card (UD-Q3_K_XL: 10240 of 10240) the engine runs with `--ple-io mmap`. When they do
not (UD-Q8_K_XL), the launcher starts the **resident RAM mode**: `--resident-experts --ple-io ram --adapt-async 1
--conversation-cache-mib 2048 --adapt-swaps 24` with `STRATA_PLE_ANON_RAM=1`. RAM then holds only the experts that the card does
not, and the embedding table where page-cache pressure cannot evict it. Against the arena start before it, Italian prose ran
22 to 28 % faster and code that the engine had not seen 20 to 25 %; the start takes 142 to 156 s against 84 to 86.

- RAM: UD-Q8_K_XL at 1,048,576 tokens held 49.24 GiB and left 5.99 GiB of a 64 GB PC; at 524,288 tokens 10.2 to 10.3 GiB were
  left. Under 6 GiB the row warns, under 3 GiB it is not eligible.
- Before such a start the launcher drops the page cache of the registered models' files, and while it loads the
  [memory guard](#supervisor) stops the engine when MemAvailable falls under 2560 MiB or the swap grows by more than 2048 MiB.
  Starts that swapped did so in seconds, by 2.6 to 7.7 GiB, and the cause was not found: the drop makes them rarer, it is no cure.
- `STRATA_ROUTE_WIN=1` runs the router of a verify window as one launch pair per layer: the same numbers, +4.5 to +6.3 %.

**One drafter a start.** MTP is the default: DFlash2 is 10 to 12 % slower on Italian prose and 30 to 38 % faster on code
(`--drafter dflash2`). An engine that holds both and chooses per request was measured and left out: -6.0 to -7.9 % on long
documents and code. DFlash2's windows of nine rows were never checked by a KL gate, so its answers are unchecked numerically;
greedy answers of the two drafters part after 30 to 40 tokens.

Speeds: [amd-rdna3.md](amd-rdna3.md#qwen4-35b-a3b-on-llamacpp-and-strata-2026-12-04). On the same UD-Q3_K_XL file llama.cpp was
7 % faster on English and strata-q4 10 % faster on Italian; on UD-Q8_K_XL strata-q4 was 2.6 to 3.3 times faster.

## strata-nemochonk

`strata-nemochonk` runs Mistral 5 Nano (`nemochonk`: 95B parameters, 7B active, 40 trunk blocks of which 32 are recurrent and 8
sparse attention, 512 experts top-10, an MTP block, 1,048,576 tokens) on Strata's NemoChonk engine. The engine is not in
upstream Strata: it is the pull request Niko1221/Strata #10138 (closed without a merge on 2026-12-22), from the fork RubenTorney/Strata.
[llama-next](#llama-next) is the fallback.

### The pin and its review

The pin is a commit of somebody's fork, and a build compiles and runs it as you. `scripts/build-strata-nemochonk.sh` therefore
builds a pin only when `scripts/strata-nemochonk-patches/README.md` has a row for it in its table of reviewed pins, and refuses
before it fetches or compiles anything otherwise. A new pin is two steps in this order: read the difference and write the row,
then move the `PIN=` line. overgear does not move this pin by itself. That README also lists firemine's own patches and the
conditions that bind the engine and the Python server.

`--tests` also builds `nc_unit_test` (about 40 parity tests of the kernels against CPU code) and runs it under the GPU lock.

### How the engine is started

The route is upstream's Python server of the fork's checkout, over the engine's `--serve` pipe, in the Python environment of
strata-q4. `/v1/chat/completions` and `/v1/messages` both work. The security review of the server binds the adapter, and each
condition is a test (`tests/launcher/test_strata_nemochonk.py`): loopback only, `--offline`, no `--slot-save-path`, no
`--mmproj`, no `mcp_servers` or `before_load` in the configuration, an explicit `--expert-profile`, and none of the variables
that page-lock tens of GiB of RAM. The engine's own HTTP server is not used.

What patch 0003 adds is asked for in `strata_nemochonk.extra_args`, for example `--expert-heat 128 --elastic 1 --kv-init 32768
--mtp-min-p 0.5` with `spec` 5: `--elastic` lends the experts the VRAM that the context does not fill.

### What of a prompt is read again

The K/V on the card is one sequence, and the recurrent layers can go back only to a place where their state was saved (27.1 MiB
in RAM each). The engine saves one at the deepest turn boundary, at the prompt's end and at the answer's end, and keeps the
newest four. Patch 0008 also keeps the end of the shared start of a prompt (system text, tools, settings) when that is 1,024
tokens or more, so a new conversation that begins like the last one does not read it again. Clients that take turns overwrite
each other's K/V. `cached_tokens` of an answer's usage says what was reused.

### The sampling of a request

`temperature`, `top_p`, `top_k`, `min_p` and `seed` of a request reach the engine, and drafts are then verified by sampling. A
request with a temperature and no `min_p` gets 0.005; one without a seed gets a new one (patch 0007).

### The default sampling

A request that names no temperature is greedy. `strata_nemochonk.sampling` (`temperature`, `top_p`, `top_k`, `min_p`; `{}` by
default) is what such a request gets. The model's card recommends temperature 1, `top_p` 1 and `min_p` 0.005. It is off because
its speed and its effect on answers were not measured.

### The expert profile

The engine can keep a file of the experts that it used most and place those on the card first at the next start. A start passes
`off`: what it is worth was not measured well enough. `--expert-profile PATH` on a start (an absolute path under the state
directory) turns it on.

### The row

`evaluate_strata_nemochonk` (`firemine/matrix.py`) counts what the engine keeps where:

- on the card: the dense weights, the K/V of the 8 attention layers and the MTP block (4,352 bytes a token and layer at `q4_0`:
  4.25 GiB at 1,048,576 tokens, and 0.53 GiB for the MTP block), the buffers of the prefill chunk (276 KiB a token), then as many
  experts per block as fit;
- in RAM: every expert (44.62 GiB without drafts, 46.22 with the MTP block's), `token_embd.weight` and the engine's own memory.

Checked against five starts: the row's slots per block were within two of the engine's own.

### overgear

`strata-nemochonk` is a family of overgear with knobs for `cpu_threads`, `chunk`, `mtp_depth` and `promote`. The engine has no
server that gives a distribution, so its check of the numbers is `scripts/overgear ncnumerics`
([campaigns](../overgear/docs/REFERENCE.md)): the engine's answers against llama.cpp's on the CPU, position by position.

## Image and video

The Control Center makes a picture or a short clip from a description. Two engines do it, both HTTP servers on loopback,
started for one registered model after the language model has stopped:

| Engine | Families (`firemine/media.py`) | Driven through |
|---|---|---|
| `comfyui` | FLUX.2 klein 4B and Qwen-Image-2.1 (pictures), Wan2.2 TI2V-5B (clips), LTX-2.5 (clips with stereo sound) | a workflow of `firemine/workflows`, queued on `/prompt` |
| `sdcpp` | MiniMax-H3 and HyperFlow H3 Flash (clips with stereo sound) | its job API, `POST /sdcpp/v1/vid_gen` |

### Installing

```bash
scripts/build-comfyui.sh                       # ComfyUI and ComfyUI-GGUF at pinned commits, and their Python environment
scripts/build-comfyui.sh --check               # what is installed
scripts/build-sdcpp.sh                         # stable-diffusion.cpp at a pinned commit, for the launcher's GPU
scripts/fetch-media-models.py                  # the model sets, their sizes and licences, what is on disk
scripts/fetch-media-models.py flux.2-klein-4b  # one set into models/<folder>/ (resumes, checks SHA-256)
scripts/firemine add models/<folder>/<denoiser>.gguf
```

`build-comfyui.sh` installs ComfyUI v0.44.2 and ComfyUI-GGUF with `torch 2.14.1+rocm7.2` on Python 3.12, about 17 GB. It applies:

| Patch | What changes |
|---|---|
| `ComfyUI-0002` | attention heads wider than 256 go to PyTorch's math kernel on gfx11, where the fast one returns wrong numbers |
| `ComfyUI-0003` | the patch embedding of Qwen's vision tower as a matrix product: PyTorch's 3D convolution crashed on it |
| `ComfyUI-0004` | a frame offset for LTX-2.5's latent guides, which its subject LoRA needs |
| `ComfyUI-GGUF-0001`, `0002`, `0003` | reads Qwen-Image-2.1, the Gemma4 text encoder of LTX-2.5, and Qwen3-VL's projector |
| `ComfyUI-GGUF-0004`, `0005` | a weight that leaves the card goes back to its file mapping, and weights reach the card through two pinned 64 MiB buffers: without them LTX-2.5 stalled for minutes when RAM was short |

`build-sdcpp.sh` builds stable-diffusion.cpp with the patches of `scripts/sdcpp-patches` to its ggml: matrix-core flash attention without a mask, and
quantized products at F32 precision, both for RDNA3.

| Set | Size | Licence (read it before you publish or sell what you make) |
|---|---|---|
| `flux.2-klein-4b` | 4.01 + 3.99 + 0.31 GiB | Apache-2.0 |
| `qwen-image-2.1` | 7.12 + 8.11 + 1.08 + 0.63 GiB | Qwen Research License: non-commercial use only |
| `wan2.2-ti2v-5b` | 5.03 + 5.63 + 1.31 GiB | Apache-2.0 |
| `ltx-2.5` | see the script | LTX-2.x Community License: conditions on use, revenue and disclosure |
| `minimax-h3` | 10.64 + 16.97 + 4.85 + 0.56 GiB | MiniMax H3 Community License: it excludes the European Union, the United Kingdom, the Republic of Korea and the United States of America |
| `minimax-h3-ref2va`, `hyperflow-h3-flash` | 19.94 GiB, 13.90 GiB | as `minimax-h3`, whose text encoder and VAEs they use |

Read a licence before you download: firemine does not know where you live or what you do with a model, and some of these licences exclude whole countries.

LTX-2.5 needs `build-comfyui.sh` first: its text encoder is converted on your PC. `scripts/fetch-media-models.py` names every
file by repository, revision, path, size and SHA-256.

### Models and files

A model is several files. The registered one is the denoiser, a GGUF; beside it:

```text
models/<folder>/<denoiser>.gguf
models/<folder>/text_encoders/<text encoder>.gguf
models/<folder>/vae/<vae>.safetensors [and <audio vae>.safetensors]
models/<folder>/latent_upscale_models/<upscaler>.safetensors   (LTX-2.5)
models/<folder>/loras/<lora>.safetensors                       (LTX-2.5, optional)
```

A family is recognised by its denoiser's tensors, each companion by its header. A folder must hold exactly one file for each
role: none fails the gate with `<role>_missing`, two with `<role>_ambiguous`.

`media.settings` of `GET /api/models` say what a request may ask for: bounds, sizes, lengths, fixed steps, and the slots for
reference images. A slot has a role: `subject` (kept in the result), `first`, `last` or `keyframe:F` (a frame of the clip).

| Family | Reference images |
|---|---|
| Qwen-Image-2.1, FLUX.2 klein 4B | 4 subjects |
| LTX-2.5 | 5 subjects (with the subject LoRA), or first, middle and last frame; not both in one clip |
| MiniMax-H3, HyperFlow H3 Flash | first and last frame; the Ref2VA checkpoint of MiniMax-H3 up to 9 subjects |

Limits found: MiniMax-H3 and HyperFlow stop at 362 frames (15.1 s), as they were trained. ComfyUI is restarted when the LoRAs
of a job differ from the last job's: switching on a running engine met page faults of the card.

A family is added by an entry in `FAMILIES` of `firemine/media.py` (detection, companions, settings, workflow) and a higher
`DESCRIPTOR_VERSION` in `classify.py`. `test_media.py` checks that the documents name it.

### The engines

ComfyUI is started with `--offline`, only the GGUF nodes enabled, and a paths file that shows it only the folders of that
model. sd-server is started with `--offload-to-cpu --flash-attn on`, so the text encoder and the denoiser take turns on the
card. `comfyui.extra_args`, `comfyui.env`, `sdcpp.extra_args` and `sdcpp.env` add to them.

`comfyui.tunableop` switches PyTorch TunableOp on per family, with a frozen table: a shape in the table runs its tuned kernel,
any other the default one. `scripts/tune-comfyui.py` makes the table. On Qwen-Image-2.1 each size was 11 to 15 % faster. It is
off for LTX-2.5: TunableOp is not exact, and its gain on whole clips was not measured.

### Jobs

`firemine/mediajobs.py` keeps a queue and runs its jobs one at a time, in the order they came. A job is checked when it is sent
(400 `bad_params`, 404 `unknown_model`, 400 `not_a_media_model`); past 100 waiting jobs a further one is refused, 409
`queue_full`.

| State of a job | Meanwhile | Next |
|---|---|---|
| `waiting` | it has its place in the queue | `loading`, `cancelled` |
| `loading` | its model is made the running one | `queued`; `waiting` again when a reservation wants the GPU or the engine cannot start; `failed` only for the job's own cause; `cancelled` |
| `queued`, `running`, `saving` | its engine works on it, the file is stored | `done`, `failed`, `cancelled`; `waiting` again when the engine is stopped |
| `done`, `failed`, `cancelled` | it has left the queue | |

What keeps the waiting jobs from starting is their `paused`. With `owner` true only `POST /api/media/jobs/resume` ends it:

| `paused.code` | From | Until |
|---|---|---|
| `engine_stop_asked`, `owner` | you stop the engine while a job runs or waits | `resume` |
| `interrupted`, `owner` | the PC went off, or the launcher was killed, with jobs in the queue | `resume` |
| `gpu_reserved`, `gpu_released`, `gpu_asked` | another program reserves the GPU, has just released it, or asks for it | its end; 10 s; 30 s without a new request |
| `bench_running` | a benchmark or a calibration runs | its end |
| `engine_told_to_stop` | a program stops the engine | nobody used the engine for 30 s, or `resume` |
| `engine_unavailable` | the memory gate refuses the model, or the engine does not come up | a new try every 60 s; after three failed starts with one model that model waits for you |

No job fails, and none loses its images, because its engine cannot start: the jobs of other models go ahead. The queue
survives a restart of the launcher (`media/queue.json`, with the reference images beside it). A finished job is remembered with
its settings, its seed, its time and its peak VRAM. While a job runs or waits, another model cannot be loaded (409
`media_running`), except when the queue waits for you.

## Supervisor

- **One engine at a time.** `serve` holds `run/gpu<N>.lock`, so a second launcher for the same GPU and state directory refuses
  to start.
- **Ports.** The first loopback port from the engine's `port_base` that can be bound.
- **States.** `stopped`, `starting`, `ready`, `stopping`, `failed`, or `stuck`.
- **Ready** means that the engine's own health check answers, and that the listening socket belongs to a process of the
  engine: another process that holds the port makes the start `failed`.
- **Stop** sends SIGTERM to the engine's process group and SIGKILL after `engine_stop_grace_s`.
- **Stuck.** A process that waits in the driver for a card that does not answer outlives its SIGKILL. When one lives 60 s after
  it, the state is `stuck` and nothing is started, loaded or reserved (503 `card_stuck`): only a restart of the PC frees the
  card.
- **Out of memory, the engine goes first.** Each engine has `oom_score_adj` 1000 and, with systemd, a scope of its own
  (`firemine-engine-<engine>-<n>.scope`) with no swap, so the kernel's killer and systemd-oomd take the engine and not your
  desktop or the launcher. systemd-oomd chooses by its own order, so this makes it likely, not certain. The scope ends with
  the launcher's service.
- **No core dumps.** A crashed engine with 45 GB of memory would keep the PC busy for minutes.
- **Memory guard.** A start that asks for one (strata-q4's resident mode, strata-nemochonk) is stopped while it loads when
  MemAvailable falls under a floor or the swap grows over a limit. The error says the numbers. A ready engine is not watched.
- **How an engine ended** is in `engine.exit` of `GET /api/status` (`{code, signal, oom_kill, at}`) until the next start.
- **Logs.** `GET /api/engine/logs` and `logs/<engine>-<id>.log`. Each start writes its command, its environment and the memory
  of the PC before it.
- **A launcher that finds a live engine of a launcher that died** stops it, by its pid and start time.

### An engine that lost a part

An update of the system (Python, Mesa, ROCm) can take a part from under an engine whose own files are all still there.
`firemine/system.py` looks at every engine without starting it:

| `part` | What is gone |
|---|---|
| `python` | the whole environment: its Python does not run, or finds none of its packages (what a new version of Python leaves) |
| `packages` | packages that were there the last time the engine became ready |
| `libraries` | libraries that `ldd` does not find for the program |

Such an engine has the warning `engine_broken`, is not `runnable`, and a start of it is refused with the sentence that says what
is missing. Nothing else is blamed: a media job stays in its queue and a calibration records no failure. To repair it,
run the engine's build script again. When no engine has become ready on the kernel that runs, and one had on another, the
launcher says that too.

## HTTP API

Default bind `127.0.0.1:8080`. Every response is JSON except the static files and the proxied `/v1/*` responses. Errors are
`{"error": {"code", "message", "params"}}` with a 4xx or 5xx status. `null` stands for what is unknown.

| Method and path | Result |
|---|---|
| `GET /`, `GET /gui/<file>` | the Control Center, from `firemine/gui` |
| `GET /health` | `{"ok": true}` |
| `GET /api/status` | `{version, origin, engine: {state, engine, model_id, pid, port, started_at, ready_at, uptime_s, error, exit, log_file, argv, env}, builds, broken, calibration, gpu_reservation}` |
| `GET /api/hardware` | GPUs (VRAM, load, temperatures, power, clocks), RAM, swap, what the engine holds, CPU, ROCm version |
| `GET /api/models` | `{models: [{id, name, path, options, arch, params, quant, bytes, total_bytes, error, decision, start}]}` |
| `POST /api/models {path, pack_dir?}` | 201 `{model}`; 400 a [rejection](#classification); 409 `already_registered` |
| `DELETE /api/models/<id>` | 204, the files stay; 404 `unknown_model`; 409 `model_running` |
| `POST /api/classify {path, pack_dir?}` | `{descriptor, decision}` without registering |
| `GET /api/matrix` | `{hardware, rows: [Decision], constants: [{name, value, unit, basis}]}` |
| `POST /api/engine/start {model_id, engine?, options?, reservation?}` | 202 status; 400 `no_eligible_engine`, `engine_not_runnable`, `bad_options`; 404 `unknown_model`; 409 `engine_busy`, `gpu_reserved`, `media_running`; 503 `card_stuck` |
| `POST /api/engine/stop {hold_queue?, model_id?}` | 202 status. `hold_queue` true is a person who wants the card: the media queue then waits. With `model_id` nothing is stopped when another model is up |
| `GET /api/engine/logs?tail=N` | `{lines}`, 1 to 2000, default 200 |
| `GET /api/speed` | the last finished request of the running engine, read from its log: decode and prompt speed, tokens, reused tokens, drafts accepted |
| `GET /api/bench`, `GET /api/bench/job` | the records, newest first; the running job |
| `POST /api/bench {suite, reservation?}` | 202 `{job}`; 400 `unknown_suite`; 409 `no_engine`, `bench_running`, `gpu_reserved` |
| `POST /api/calibrate {model_id, start?, force?, engines?, reservation?}`, `GET /api/calibrate/job` | 202 `{job}`; 400 `bad_request`, `invalid_start`; 404 `unknown_model`; 409 `engine_busy`, `gpu_reserved` ([Calibration](#calibration)) |
| `POST /api/gpu/reserve`, `/renew`, `/release` | [GPU reservation](#gpu-reservation) |
| `GET /api/overgear`, `POST /api/overgear/<action>` | [What overgear does](#what-overgear-does) |
| `GET /api/opencode`, `POST /api/opencode` | the provider entry and whether opencode's file holds it; writes it |
| `POST /api/opencode/open {path, model?}`, `/ssh`, `/ssh/login`, `/ssh/folders`, `/ssh/install`, `/remote`, `/remote/link` | [opencode](#opencode) |
| `POST /api/claude-code/open {path, model?}`, `GET` and `POST /api/claude-web` | [Claude Code](#claude-code) |
| `GET /api/folders?path=` | the folders inside `path`, for the folder chooser |
| `GET /api/media/jobs`, `GET /api/media/jobs/<id>` | `{job, queue, paused, failed}`; one job |
| `POST /api/media/jobs {model_id, params}` | 202 `{job}`; `params` = `{prompt, negative?, width?, height?, steps?, seed?, frames?, hires_width?, hires_height?, sound?, reference_images?}` within the family's bounds; 507 `storage_failed` |
| `POST /api/media/jobs/cancel {id?, all?}`, `/resume {}`, `/dismiss {id?, all?}` | stops the running job, takes one out, or empties the queue; goes on; takes failed jobs off the list |
| `GET /api/media/history`, `DELETE /api/media/history/<id>`, `GET /api/media/files/<name>` | results with their settings, seed, times and peak VRAM; deletes one with its file; the file (`?download=1`, one byte range) |
| any `/v1/*` | proxied to the ready engine; 503 `no_engine` otherwise; 400 `not_a_language_model`; 409 `bench_running`; 502 `backend_unavailable` |

Security, for a PC with one user:

- A bind address other than loopback is refused unless an API key is configured. With a key, `/api/*` and `/v1/*` require
  `Authorization: Bearer <key>` or `x-api-key`; `/`, `/gui/*` and `/health` do not.
- The `Host` header must be loopback, the bind address or an `allowed_hosts` entry, else 403 `forbidden_host` (DNS rebinding).
- POST, PUT, PATCH and DELETE must carry no `Origin` or exactly `http://<Host>`, else 403 `forbidden_origin` (CSRF).
  `/api/overgear` refuses other sites on every method.
- Static files come only from `firemine/gui`. Responses carry `nosniff`, `no-referrer` and a same-origin content policy.
- A request body has one `Content-Length` (411, 400) and a limit (413 `too_large`): 1 MiB for `/api/*`, 400 MiB for `/v1/*`.
- The proxy drops `Origin`, `Referer` and cookies, strips the launcher's key, and removes every top-level key that begins with
  `strata_` from a JSON body: only the launcher may set them. **The limit:** an engine listens on loopback without a key, so
  another program on this PC can reach it directly.

What the proxy does with a `/v1` request:

- A body whose `model` names a registered model selects it. When it is not the ready one, the launcher checks that it can
  start, lets the requests in flight finish (at most 120 s), stops the engine, starts the model and answers once it is ready. A
  model that cannot start is refused before anything is stopped. Any other `model` value goes to the running engine.
- While a benchmark runs or the GPU is reserved, the request waits before its first byte: at most `engine_start_timeout_s` for
  a benchmark (503 `bench_running`), at most 7,800 s for a reservation (503 `gpu_reserved`).
- A system message after the first other message becomes a user message in place: some chat templates refuse it, and moving it
  into the system text would change the start of the prompt that the engine keeps.
- The effort of a request becomes a word of the model's template ([The proxy's effort](#the-proxys-effort)).
- A client that hangs up ends its request in the engine within half a second.
- A reply without a length is relayed as it comes. Such a reply does not say why it ended: a whole answer has a
  `finish_reason` or `[DONE]`.

### GPU reservation

A program that needs the whole card for a measurement reserves it. While the launcher runs, a reservation is the only right
way to ask for the GPU: the launcher does not know another tool's lock file.

- `POST /api/gpu/reserve {by, reason, ttl_s?, pid?}` stops the engine and answers `{id, expires}`. The requests in flight
  finish first, for at most 120 s. `ttl_s` is 1 to 3600 (default 120). 409 `gpu_reserved` when one stands, `media_running` while
  a picture or clip is made, `bench_running` during a benchmark; 503 `card_stuck`.
- `POST /api/gpu/renew {id}` gives it its whole time again: renew every `ttl_s / 3`. `POST /api/gpu/release {id}` ends it. An id
  that was released or expired is 404 `unknown_reservation`.
- A holder that names its process (`pid`) keeps the reservation while the process runs, up to 900 s past a missed renewal, and
  loses it when the process ends. Such a reservation survives a restart of the launcher (`run/gpu-reservation.json`).
- `POST /api/engine/start`, `/api/bench` and `/api/calibrate` answer 409 `gpu_reserved` unless the body carries
  `"reservation": <id>` of the holder.
- Models are judged as if the holder's engine were gone, because a request that names one waits for the end.
- The launcher's log has one line for each event: reserved (with the requests that finished or were cut), released, expired,
  a holder that is gone or late, taken up again after a restart, and each load that waited.

### What overgear does

[overgear](../overgear/docs/README.md) is the program that brings a model to full speed; the launcher only shows its work.

`GET /api/overgear` says what overgear does on this PC: `works` (what runs now), `paused`, `reserved`, `upgrades` (the open
[upgrades](../overgear/docs/reference/upgrade-rules.md#files-of-an-upgrade)), `press` (the last button pressed), `alarms`, `mend`
and `night` (the last night in which overgear worked alone). The Control Center shows it in a strip under its tabs, with buttons
to stop it and go on, to add a model by its name, to answer a question of an upgrade, and to look for more speed now. The strip's
texts are in Italian.

The launcher reads overgear's files for this and starts no program: an arm of a measurement runs only while the PC is idle. A
press starts one command of `scripts/overgear` in a session of its own and answers at once (202):

| `POST /api/overgear/` | Command |
|---|---|
| `pause`, `resume` | `scripts/overgear pause`, `resume` |
| `add {words, quant?, context?, brain?}` | `upgrade [--quant Q] [--context N] [--brain] -- <words>`; 409 `upgrade_open` |
| `answer {upgrade, ask, answer}` | `upgrade --answer <upgrade> <ask> <answer>`: your yes for exactly what the question names; 409 `question_changed` |
| `brain {model}` | `brain set -- <model>` |
| `mend {engine}` | `--after-power-off mend -- <engine>`; 404 `not_broken` for an engine that is not broken |
| `night` | `--after-power-off night` |
| `undo {night, step}` | `night --undo <night> <step>` |

One press runs at a time (409 `overgear_busy`), except that a `pause` ends the search of an `add`.

#### What is wrong with this PC

`alarms` is a list of `{code, about, text, mend}`. Each alarm is also told once as a desktop notice.

| `code` | When |
|---|---|
| `card_stuck` | the card does not answer: restart the PC |
| `limits_missing` | a clock limit that was installed against power-offs is not in force |
| `engine_broken` | an engine that a registered model starts on lost a part; `mend` is true: one press mends it |
| `file_recovered` | a file of the launcher was found cut and its last good copy took its place |
| `kernel_new` | no engine has become ready on the kernel that runs, and one had on another |

## Claude Code

`firemine claude [--model ID] [--no-skip-permissions] [--no-memory] [-- ARGS]` starts Claude Code in the current folder on a
registered model, through the launcher's `/v1/messages`. The button of the Control Center does the same in a new terminal
window. It sets:

| Variable | Value |
|---|---|
| `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN` | the launcher's address; its `api_key`, else `firemine` |
| `ANTHROPIC_MODEL` and the default model of each size | the registered model's id, so background requests do not switch engines |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS` | the context that the model is started with |
| `CLAUDE_CODE_ATTRIBUTION_HEADER` | `0`: the header changes with every request and would defeat the engines' prompt caches |
| `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC` | `1` |
| `BASH_DEFAULT_TIMEOUT_MS`, `BASH_MAX_TIMEOUT_MS`, `API_TIMEOUT_MS` | two hours, so a wait for the GPU is not cut |

- **Which model.** `--model`, else `claude_code.model` (the brain, which `scripts/overgear brain set` writes), else the ready
  model, else the first runnable one. [overgear's local driver](../overgear/docs/MODES.md#the-drivers-of-a-code-job) runs its
  sessions on the brain.
- **Light sessions.** Your own Claude Code settings and MCP servers are not loaded, and subagents are off. On one card,
  subagents read the same files again and queue behind each other: one task took 154 s without them and 1,122 s with two.
- **Permissions.** `claude_code.skip_permissions` (default `false`) adds `--dangerously-skip-permissions`: the model then runs
  any command that your account can. `--no-skip-permissions` keeps it out of one run.
- **Status line.** `scripts/claude-statusline` shows the engine's speed, context, cache and card.

**The page with Claude Code in a terminal** (`firemine/claudeterm.py`, `gui/terminal.html`) is a server of its own, apart from
the Control Center's, on `claude_code.web_port` (3001). It opens on this computer (`local`), on the network (`lan`) or on a public
address of a Cloudflare quick tunnel (`public`). `lan` and `public` need a password of at least 8 characters, kept as a scrypt
hash. Five wrong tries in ten minutes lock a client out for five minutes, and a new password signs everyone out. **The password
is the only thing between that address and a Claude Code that edits files and runs commands on this PC.** At most four sessions
run at once, and a session outlives its browser. `claude_code.web: false` turns the page off.

## opencode

`firemine opencode` (or the Control Center) writes the provider `firemine` into `~/.config/opencode/opencode.json`: an
OpenAI-compatible provider at the launcher's `/v1` with every model that an engine can run and its context. Other keys of the
file are kept; a file with comments is refused, and `--print` shows the entry to paste by hand. An API key is read from
`FIREMINE_API_KEY` and never stored there. Run it again after you add or remove models.

It needs opencode 2.0.17 or later (`npm install -g @opencode/cli`). The Control Center opens it:

- in a terminal window, in a folder that you choose;
- as opencode's own web page, for this computer, the network or a public address (a Cloudflare quick tunnel), with a password
  and sign-in links that work once within 300 s;
- on another computer over ssh: opencode runs there, and a forwarded port brings the models of this one. The launcher shares one
  ssh login (kept 15 minutes), never sees the password, and can run opencode's installer there when you ask for it. While the
  connection lasts, every user of the other computer can reach the launcher's `/v1` through that port.

Through that page an agent runs commands as you. The launcher never starts the network or the public form by itself.

## Benchmarks

`firemine bench [ID] --suite quick|standard` measures the running engine on its loopback port, one streamed request at a time,
at temperature 0. While a suite runs, the proxy answers `/v1/*` with 409 `bench_running`.

| Suite | Warm-up | Runs per workload | Workloads |
|---|---|---|---|
| `quick` | 1 | 3 | `decode-128`: a short prompt, 128 tokens |
| `standard` | 2 | 5 | `decode-256`; `prompt-1k` and `prompt-4k`: about 1,000 and 4,000 prompt tokens, 64 out |

TTFT is from the request to the first token. Decode speed is (completion tokens - 1) / (last token time - first token time).
Each workload reports n, median, p10, p90, min, max and mean. A record holds the model, the launch command, the hardware, the
toolchain (the versions of ROCm, of Mesa's Vulkan driver, of the kernel and of Python), every run and every exception. A run whose
answer was cut is an exception, and a suite without a full first workload is not stored. Compare records only with the same suite, hardware key and build.

### A report to paste

`scripts/firemine report [ID]` prints what was measured as a short block of Markdown for a public issue (`firemine/report.py`). It needs no running launcher. `ID` is a registered model; without
it the block is about the model that was measured last. The tested and the untested cards are in [cards.md](cards.md).

- **What it reads.** `bench` and `calibrate` both put their record in `bench.json`, so either is enough. A start alone is not: when only one engine can run a model, as on a PC that has built
  `llama-vulkan` and nothing else, there is no choice to make and a start measures nothing ([Calibration](#calibration)).
- **The machine**: the card's name from libdrm's list (`/usr/share/libdrm/amdgpu.ids`), its gfx target and memory, the processor, the RAM, the distribution, the kernel, Mesa, ROCm (or `none`), and the
  commit of firemine with `changed` when a file of the repository was changed. Kernel, drivers and commit are those of the measurement, not of today; `unknown` stands for what its record does not have.
- **The model**: the name of its file without the folder, its size and its quantization.
- **The figures**: a row for each engine and workload with the median, the worst run and the number of runs. Only the newest record of each engine and suite counts, and only if it was taken with this card
  and RAM and with the versions that the block names. Then the runs that failed and the engines that did not run, by the kind of the error; an engine that failed after its figures were taken has both.
- **Without a measurement** it prints the machine, and on the error output the commands that measure.

Nothing else comes out: no text of a record is copied, so no path, name of a user or computer, serial number, address or key. The name of the model's file is shown as it is, and the last
line, on the error output, asks you to read the block before you send it.

## Tests

```bash
python3 -m unittest discover -s tests/launcher -t .
```

The tests need no GPU: synthetic GGUF files, a fake sysfs tree and a fake engine (`tests/launcher/fake_engine.py`) that loads
like llama-server or like Strata, crashes or ignores SIGTERM on request. `tests/launcher/test_gui_pages.py` runs the pages
under node and is skipped without it. `tests/launcher/test_report.py` gives `firemine report` records with home folders, a computer's
name, keys and addresses in the place of every text, and none of them may come out. Every wait is a deadline scaled by
`FIREMINE_TEST_PATIENCE` (6).

## Limits

- Tested on one PC. The estimates and most memory terms were fitted on a Radeon RX 7900 XTX: calibrate on yours.
- Estimates are not measurements; replace them with `firemine bench` or a calibration.
- The `quick` suite repeats one prompt. An engine that drafts from earlier text then looks faster than on new prompts: Strata's
  prompt lookup gave 45 tok/s on the suite and 36 to 37 on new prompts ([amd-rdna4.md](amd-rdna4.md)).
- `llama-server` serves the repeats of the `standard` suite's prompts from its cache; the first run holds the prompt speed.
- An engine slower to load than `engine_start_timeout_s` counts as failed.
- Ollama is not an engine of the launcher. Its models are GGUF blobs that `firemine add <blob path>` registers.
- The Control Center's texts are in Italian; the command line, the API and the logs are in English, except for the sentences
  that are shown to the user.
- **When the launcher does not start.** `scripts/firemine-rescue` starts the service `firemine-serve` once more, and when that
  does not help takes back, one at a time, the repairs that overgear made in `firemine/` since the service last answered. It never
  touches your own commits or your configuration, and says in one notice what it did. `scripts/firemine-open` runs it when
  nobody answers within ten seconds.

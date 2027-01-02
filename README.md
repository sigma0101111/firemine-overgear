<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/banner-dark.svg">
    <img src="docs/images/banner-light.svg" width="100%" alt="firemine, with overgear: the name cut in the rock of a mine. The shaft goes down through the card's memory, the RAM and the NVMe disk; the winding wheel on top is overgear.">
  </picture>
</p>

<h1 align="center">Run large models on one AMD card</h1>

<p align="center">
Language, picture and video models on the Radeon in your own PC. firemine measures every engine that can run a model and keeps the fastest.
<b>overgear</b>, inside it, takes a model by its name and works on it for hours, by measured trials, until no trial makes it faster.
</p>

<p align="center">
  <a href="#read-this-first"><img src="docs/images/plate-linux.svg" height="24" alt="Linux"></a>
  <a href="#what-you-need"><img src="docs/images/plate-card.svg" height="24" alt="AMD Radeon: ROCm and Vulkan"></a>
  <a href="#read-this-first"><img src="docs/images/plate-tested.svg" height="24" alt="Tested on: RX 7900 XTX"></a>
  <a href="#how-it-works"><img src="docs/images/plate-python.svg" height="24" alt="Python: standard library only"></a>
  <a href="#licence-and-credits"><img src="docs/images/plate-licence.svg" height="24" alt="Source available: noncommercial use"></a>
</p>

<p align="center">
  <a href="#try-it-on-your-card">Try it</a> ·
  <a href="#install-with-rocm">Install</a> ·
  <a href="#first-start">First start</a> ·
  <a href="#let-overgear-install-a-model">overgear</a> ·
  <a href="#measured-speeds">Speeds</a> ·
  <a href="docs/README.md">Documents</a> ·
  <a href="#licence-and-credits">Licence</a> ·
  <a href="README.it.md">In italiano</a>
</p>

---

**A 55 GB model on a 24 GB card.** Mistral 5 Nano, 95B parameters, with a context of 1,048,576 tokens, writes prose at 111 tokens per second and code at 196
([how it was measured](docs/amd-rdna3.md#nano-the-columns-that-are-multiplied-by-zero-are-not-read-2027-01-02)).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/speeds-dark.svg">
    <img src="docs/images/speeds-light.svg" width="720" alt="Tokens per second while writing, prose and code. Mistral 5 Nano 111 and 196, Qwen4-35B-A3B 106 and 134, Qwen3.8-Flash-Next 86 and 149, DeepSeek-V4.1-Flash 12 and 12, Muse Glimmer 1.5 86 and 114, Qwen3.5-4B 146.5 and 146.1.">
  </picture>
</p>
<p align="center"><sub>One PC: Radeon RX 7900 XTX, Ryzen 9 9950X, 64 GB of RAM. Each figure with its source: <a href="#measured-speeds">the table</a>.</sub></p>

**You have another Radeon?** No other card has been measured with this version. The most wanted are the **RX 7900 XT, RX 9070 XT, RX 7800 XT and RX 6800**
([what is known of each card](docs/cards.md)). [Try it on yours](#try-it-on-your-card): without ROCm, with one small model, and with a text at the end that you can send back.

## You give it a name

<p align="center">
  <img src="docs/images/replay.svg" width="720" alt="A terminal. The command scripts/overgear upgrade &quot;Muse Glimmer 1.5&quot; finds the model, chooses a file of 16.9 GB with a context of 1,048,576 tokens, starts from 79.1 tokens per second, finds a start that is 15.8 % faster, checks the answers and installs it.">
</p>
<p align="center"><sub>A shortened replay, not a recording: the lines are the program's own, which speaks Italian (subtitles ours), and the figures are those of the recorded
<a href="overgear/recipes/muse-glimmer--llama-vulkan--vram.json">campaign of Muse Glimmer 1.5</a>; the 15.8&nbsp;% is on coding sessions. The real work takes hours.</sub></p>

## You run it from a page

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/control-center-dark.png">
    <img src="docs/images/control-center-light.png" width="100%" alt="The Control Center: the engine that runs, the model to start, and four gauges of the card: memory, use, temperature, power.">
  </picture>
</p>
<p align="center"><sub>The Control Center, with example data. The page is in Italian.</sub></p>

<details>
<summary>The page of the models: add one by its name, and see which engine was chosen and why</summary>
<br>
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/models-dark.png">
    <img src="docs/images/models-light.png" width="100%" alt="The page of the models: a field for the name of a new model, one for the path of a file, and a model whose chosen engine is llama.cpp on Vulkan, measured at 147 tokens per second against 106 on HIP.">
  </picture>
</p>
<p align="center"><sub>Example data. The two speeds are measured ones of Qwen3.5-4B, on the prompt of the launcher's calibration.</sub></p>
</details>

## How it works

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/section-dark.svg">
    <img src="docs/images/section-light.svg" width="720" alt="A section of the mine. A name goes down to overgear, which finds the file, changes one thing at a time and keeps what measures faster and passes the checks. A file goes to the launcher, which reads what it is, measures every engine that can run it here and starts the fastest. Below are the engines and the memory: card, RAM, NVMe disk. Your programs reach the launcher at /v1.">
  </picture>
</p>

`/v1` is an API that programs made for OpenAI's can use. firemine has no chat of its own.

<details>
<summary>What is in the repository</summary>

| Part | Where | What it does |
|---|---|---|
| Launcher and Control Center | `firemine/`, `scripts/firemine` | registers models, decides which engine can run each one, measures them once, starts and watches the engine, serves the web page and the `/v1` API. Python, standard library only |
| overgear | `overgear/`, `scripts/overgear` | brings one model to full speed by measured campaigns: old against new, back to back, with rules fixed before the run. With or without an AI agent ([start here](overgear/docs/README.md)) |
| llama.cpp, three builds | `scripts/build-llama*.sh`, `scripts/llama*-patches` | runs most GGUF files, on Vulkan or HIP, with firemine's patches for RDNA3 |
| Strata, three builds | `scripts/build-strata*.sh`, `scripts/strata*-patches`, `engines/strata` | runs mixture-of-experts models larger than the card's memory: Qwen3.8-Flash-Next, Inkling-2-Mini, Qwen4-35B-A3B in 8 bits, Mistral 5 Nano |
| ComfyUI | `scripts/build-comfyui.sh` | pictures (FLUX.2 klein 4B, Qwen-Image-2.1) and clips (LTX-2.5 with sound, Wan2.2 TI2V-5B) |
| stable-diffusion.cpp | `scripts/build-sdcpp.sh` | clips with sound (MiniMax-H3, HyperFlow H3 Flash) |

It also starts Claude Code and [opencode](https://opencode.ai) on a local model (`scripts/firemine claude`, `scripts/firemine opencode`).

</details>

## Why

- **Models larger than the card.** What does not fit in the card's memory stays in the RAM, and what does not fit there is read from the disk while the model answers.
- **Measured, not guessed.** The launcher tries the engines on your PC. overgear keeps a change only when it measures faster, old against new, back to back.
- **It shows its work.** The documents give the method, the worst runs, and the ideas that were [tried for nothing](docs/optimizations.md).
- **It runs on your PC.** The launcher answers only programs on the same computer, unless you set a key.

It is for people with a recent Radeon and Linux who want large models at home and like to know why something is fast or slow.

## Read this first

- **Tested on one card**: a Radeon RX 7900 XTX (24 GB) with 64 GB of RAM, on CachyOS with ROCm 7.2.4. An older version ran on a Radeon AI PRO R9700. The
  build scripts take the target of your card, but on any other card you are the first to try ([the table of cards](docs/cards.md)).
- **Linux only**, written for Arch-based systems. No NVIDIA, no Intel, no Windows. One card at a time.
- **Nothing is ready to run**: the engines are fetched from their projects at fixed commits, patched and compiled on your PC.
- **Models are not included.** You download them, and each has a licence of its own.
- **Two languages**: the launcher's commands and the documents are in English, the web page and overgear speak Italian.
- It is made for one trusted user on their own computer, not for a server ([SECURITY.md](SECURITY.md)).
- It is source available, not open source ([below](#licence-and-credits)).

## What you need

| Part | Needed |
|---|---|
| Graphics card | an AMD card with a Vulkan driver (Mesa RADV). Only the ROCm route needs one of [AMD's list](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html). Tested with 24 GB |
| RAM | 64 GB for the large models. A model that fits in the card needs little |
| Disk | without ROCm less than 1 GB for the first engine; on the ROCm route about 31 GB. Then 5 GB to more than 200 GB for each model |
| System | Linux with systemd, a C++ compiler, Python 3.10 or newer; on the ROCm route also ROCm 7.2 with HIP |
| Time | compiling the engines, and for overgear hours of the card for each model |

<details>
<summary>The disk in detail</summary>
<br>

Without ROCm: llama.cpp's source takes about 300 MB, its Vulkan build about 400 MB, with a second copy of both after the first update, and the Vulkan
headers up to 100 MB when the system has none.

With ROCm: ROCm takes 29 GB, llama.cpp with both builds about 1 GB, and a second copy of it after the first update. All language engines together take about
7 GB, and a second copy of each in the same way. ComfyUI takes 17 GB more. An NVMe disk matters when a model does not fit in the RAM.

</details>

## Try it on your card

The short way to a first measured number. No ROCm: llama.cpp is built for Vulkan alone. It takes about 300 MB of disk for the source and 400 MB for the
build, and 4.5 GB for the model.

The packages below are those of Arch and CachyOS. On Debian, Ubuntu and Fedora firemine was never tried: there, install `git`, `curl` and `mesa-vulkan-drivers`
yourself, and `scripts/build-llama.sh` names the others that are missing ([the list](docs/multi-engine.md#what-a-llamacpp-build-needs)).

```bash
# the packages (Arch, CachyOS); base-devel brings the C++ compiler
sudo pacman -S --needed base-devel cmake ninja shaderc vulkan-radeon vulkan-headers spirv-headers python git

# firemine and its first engine
git clone https://github.com/sigma0101111/firemine-overgear ~/firemine
cd ~/firemine
scripts/build-llama.sh --backend vulkan
# its last line is "Built: build-llama/vulkan/bin/llama-server"; compiler warnings before it do no harm

# the model; after a break the same line goes on where it was
mkdir -p models
curl -fL -C - -o models/Qwen3.5-4B-Q8_0.gguf \
  https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf

# the launcher; it stays in this terminal
scripts/firemine serve
```

In a second terminal:

```bash
cd ~/firemine

# registers the model and prints its id, like qwen3-5-4b-q8-0-1a2b3c
scripts/firemine add models/Qwen3.5-4B-Q8_0.gguf

# measures it, in tokens per second; write the id that `add` printed in the place of <id>.
# With one engine alone the launcher measures only when it is told
scripts/firemine calibrate <id>

# prints the card, the PC and the figures as a text to paste; it has no personal data, but read it first
scripts/firemine report
```

From `git clone` to the speed that `calibrate` prints it took 1 minute and 40 seconds on the PC of the [figures below](#measured-speeds) (RX 7900 XTX, Ryzen 9 9950X)
with almost nothing else running, and 3 minutes and 40 seconds while other programs kept its processor busy, one run each. Almost all of it is the build: 86
seconds on 12 cores, 111 on 6; an older processor takes longer. Not counted: the packages, which were there already, the download of the model and the typing.

- **The model** is [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) in 8 bits, under the Apache 2.0 licence. The launcher plans a
  context of 32,768 tokens for it on a card of 8 GB, and of 65,536 from 12 GB up: calculated, never tried on such cards.
- **To compare**: with these same commands the RX 7900 XTX wrote 149 tokens per second ([the figures](docs/cards.md#to-compare-with-a-report)). That was the same
  model in the same format, in a version altered by another publisher (its refusals removed). With the processor busy it was 138: measure while the PC does nothing else.
- **If it does not run**: `calibrate` says how the engine ended and where its log is, and names the package when the Vulkan driver is missing. `report` prints the failure too.
  If another program has port 8080, `serve` says so: write `export FIREMINE_PORT=8090` in both terminals, start again, and put 8090 in the address below.
- **Read an answer too**: the command below prints one, all at once when it is complete. firemine's patches, as they are now, have run on one card only, and a
  fault can show as wrong text instead of an error. If you see one: [the test of the card's arithmetic](CONTRIBUTING.md#does-your-card-compute-correctly).

  ```bash
  curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model": "<id>", "messages": [{"role": "user", "content": "Name the planets, from the Sun outwards."}]}'
  ```

- **Send it back**: paste the text of `report` into [the form "I tried it on my card"](https://github.com/sigma0101111/firemine-overgear/issues/new?template=card.yml).
  A start that failed is as useful as a number. A report needs no agreement and no signature.

`scripts/firemine calibrate <id> --force` measures again, after `scripts/firemine stop`, which gives the card back. Ctrl-C in the first terminal ends the launcher
and its engine. Apart from the packages nothing is installed system-wide: to remove it all, delete `~/firemine` (the model is in it), `~/.cache/firemine`,
`~/.config/firemine`, `~/.local/share/firemine` and `~/.local/state/firemine`.

## Install with ROCm

The second step, for the large models of Strata (Mistral 5 Nano and the other mixture-of-experts models that do not fit in the card), for pictures and clips, and
for llama.cpp's second build (HIP), which the launcher measures against Vulkan. AMD supports ROCm on the cards of
[its list](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html): the RX 6800, for example, is not there.

The packages (Arch, CachyOS) and the right to use the card. Log out and in again after it.

```bash
sudo pacman -S --needed rocm-hip-sdk rocminfo hipblas hipblaslt rocblas \
  base-devel cmake ninja shaderc vulkan-radeon vulkan-headers spirv-headers python git bubblewrap
sudo usermod -aG render,video "$USER"

# your card's target: gfx1100 is an RX 7900 XTX
rocminfo | grep -m1 gfx
```

The repository, if you do not have it yet, and the first engine, which is enough to begin. The script fetches llama.cpp at a fixed commit, applies the patches
and compiles it for Vulkan and for HIP; what is built already stays. `--backend vulkan` builds only that one, `--arch` names another HIP target. Where ROCm is
missing the script builds Vulkan alone and says so.

```bash
git clone https://github.com/sigma0101111/firemine-overgear ~/firemine
cd ~/firemine
scripts/build-llama.sh
```

`~/firemine` is the place that the system services expect; another one works too. Nothing is installed system-wide. Besides its own folder firemine writes
only to `~/.config/firemine`, `~/.local/share/firemine`, `~/.local/state/firemine` and `~/.cache/firemine`.

<details>
<summary>The other engines, only when you want what they run</summary>

| You want | Run |
|---|---|
| Qwen4-35B-A3B in 8 bits | `scripts/build-strata-q4.sh`, then `scripts/strata-q4-prep.sh <first file of the model>` |
| Mistral 5 Nano | `scripts/build-strata-q4.sh` (its Python environment is shared), then `scripts/build-strata-nemochonk.sh --tests`; `scripts/build-llama-next.sh` is the fallback |
| Inkling-2-Mini, Qwen3.8-Flash-Next | `scripts/build-strata.sh`, then [its Python environment](engines/README.md#build); Flash-Next also needs [a pack](engines/README.md#prepare-a-model) |
| pictures, LTX-2.5 | `scripts/build-comfyui.sh`, then `scripts/fetch-media-models.py` |
| MiniMax-H3, HyperFlow | `scripts/build-sdcpp.sh`, then `scripts/fetch-media-models.py`. Their licence excludes whole countries, those of the European Union among them: read it first |
| models whose engine overgear writes | `scripts/build-llama-fm.sh` |

</details>

## First start

```bash
# the Control Center, at http://127.0.0.1:8080/
scripts/firemine serve

# in another terminal: what a file is, and which engine can run it
scripts/firemine classify /path/to/model.gguf

# registers it; the file stays where it is
scripts/firemine add /path/to/model.gguf
```

Then open the page, choose the model and start it. When more than one engine can run the model, the first start measures each of them, which takes some minutes,
and keeps the fastest. With one engine alone nothing is measured until you ask: `scripts/firemine calibrate <id>`. A start that does not fit in the memory is
refused before it begins, and says what is missing.

Any program that speaks the OpenAI API works at `http://127.0.0.1:8080/v1`, with the model's id from `scripts/firemine models`. `/v1/messages` speaks
Anthropic's format.

Optional: `scripts/firemine-open --install` puts an icon in your menu, and [a user service](docs/agent-guide.md#3-launcher-work) starts the launcher with the PC.

## Let overgear install a model

```bash
# it chooses the quantization and the context
scripts/overgear upgrade "<name of the model>"

# or you do
scripts/overgear upgrade "<name of the model>" --quant Q4_K_M --context 131072

# how far it is
scripts/overgear upgrade --show

# gives you the card back; `resume` goes on
scripts/overgear pause
```

It searches Hugging Face, says what it would download and how much room stays free, asks you what is yours to decide, tries every setting that applies,
and ends with the model in the launcher at its fastest start and a record of the measurements.

- That takes hours, and the PC should do nothing else meanwhile.
- It commits its records to your local copy and never pushes.
- It looks for an "abliterated" file first, one whose publisher removed the model's refusals, and asks you before it takes another.

[How it works](overgear/docs/README.md).

## Measured speeds

All on one PC: a Radeon RX 7900 XTX (24 GB), a Ryzen 9 9950X (16 cores) and 64 GB of RAM. One request at a time; tokens per second while writing the answer, on
prompts that the engine had not seen. Each source gives the method, the runs and the worst ones.

**A model larger than the card depends on the processor and the RAM too.** What does not fit in the card stays in the RAM, and the processor computes a part of it.
Here that is Mistral 5 Nano, Qwen4-35B-A3B in 8 bits, Qwen3.8-Flash-Next and DeepSeek-V4.1-Flash, which also reads from the disk; the other two are whole in the
card. This processor has AVX-512: with the [patch that brought it](scripts/strata-nemochonk-patches/0002-avx512-bf16-cpu-experts.patch) to Nano's engine, and that
also cuts the work in another way, coding prompts were read at 1,064 tokens per second instead of 564 ([the table](docs/amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19)).
The figures from 2026-12-21 on were taken with the card limited to 2,500 MHz and the processor to 4.3 GHz ([why](docs/amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19)).

| Model | Prose | Code | File | Context | Source |
|---|---|---|---|---|---|
| Mistral 5 Nano (95B MoE) | 111 | 196 | MXFP4_MOE, 55 GB | 1,048,576 | [patches 0010 and 0011](docs/amd-rdna3.md#nano-the-columns-that-are-multiplied-by-zero-are-not-read-2027-01-02) |
| Muse Glimmer 1.5 (30B dense) | 86 | 114 | Q4_K_M, 16.9 GB | 1,048,576 | [patch 0053](docs/amd-rdna3.md#llamacpp-patch-0053-a-weight-is-read-once-by-its-product-2026-12-30) |
| Qwen4-35B-A3B (MoE) | 106 | 134 (176 with DFlash2) | UD-Q8_K_XL | 524,288 | [through the launcher](docs/amd-rdna3.md#through-the-launcher-2026-12-05) |
| Qwen3.8-Flash-Next (MoE) | 86 | 149 | IQ3_XXS, 70.6 GiB | 524,288 | [decode](docs/amd-rdna3.md#decode-greedy) |
| Qwen3.5-4B | 146.5 | 146.1 | Q8_0, 4.5 GB | 262,144 | [small models](docs/amd-rdna3.md#small-models-on-llamacpp-vulkan-2026-12-17-to-2026-12-30) |
| DeepSeek-V4.1-Flash (748B MoE) | 12 | 12 | UD-IQ1_S, read from an NVMe disk | 524,288 | [prompt read while the card computes](docs/amd-rdna3.md#deepseek-v41-flash-ud-iq1_s-a-prompt-read-while-the-card-computes-2026-12-29) |

A picture of 1280x704 with FLUX.2 klein 4B takes 3.3 s, and a clip of 5 seconds with sound with LTX-2.5 about 80 s, with the engine warm
([source](docs/amd-rdna3.md#pictures-and-clips-comfyui-and-stable-diffusioncpp-2026-11-10)). All models, with the engine and the launcher's own calibration:
[the full table](docs/amd-rdna3.md#fastest-engine-per-model). What makes the difference: [the settings](docs/optimizations.md).

## Documents and help

- [All documents](docs/README.md), by what you want to do.
- **A run on another Radeon helps most**: apart from the older version on the R9700, no other card has been measured ([the table of cards](docs/cards.md)).
  `scripts/firemine report` prints the text, [this form](https://github.com/sigma0101111/firemine-overgear/issues/new?template=card.yml) takes it.
- A question or a bug: [open an issue](https://github.com/sigma0101111/firemine-overgear/issues). Say your card, your system, the model file and what the log
  said. For a security problem: [SECURITY.md](SECURITY.md).
- To propose a change: [CONTRIBUTING.md](CONTRIBUTING.md). To find your way in the code: [the guide](docs/agent-guide.md). The launcher's tests need no
  graphics card: `python3 -m unittest discover -s tests/launcher -t .`

## Licence and credits

Made by [sigma0101111](https://github.com/sigma0101111) with Claude, an AI coding agent that wrote much of the code.

Copyright (c) 2026 sigma0101111. firemine and overgear are **source available, not open source**.

| You want to | May you? |
|---|---|
| use, change and share them for any noncommercial purpose | yes, without asking |
| share a version that you changed | yes: keep the names and the link to the original project, and say that it is modified |
| sell them or services made with them, or use them for paid work | ask first, on [the Issues page](https://github.com/sigma0101111/firemine-overgear/issues) |

The texts that count are the [PolyForm Noncommercial License 1.0.0](LICENSE) together with the [Additional Terms](docs/legal/ADDITIONAL-TERMS.md); in plain
words: [docs/legal/README.md](docs/legal/README.md). The original project is at https://github.com/sigma0101111/firemine-overgear.

**Files of other projects** stay under their own licences: [THIRD_PARTY.md](THIRD_PARTY.md). firemine stands on the work of
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT), [Strata](https://github.com/Niko1221/Strata) by Niko1221 (MIT),
[stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) (MIT) and [ComfyUI](https://github.com/comfyanonymous/ComfyUI) (GPL-3.0), which
are fetched when you build and are not stored here. It began as an AMD port of [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0), an engine that it no longer carries.

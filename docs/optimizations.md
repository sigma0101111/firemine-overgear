# Speed and quality settings

What makes the models fast on a Radeon RX 7900 XTX with 64 GB of RAM: each setting, what it gained, whether a start gets it today, and
what carries over to a new model. It is an index, not an authority: the launcher's rules are in [multi-engine.md](multi-engine.md),
the methods and the spreads in [amd-rdna3.md](amd-rdna3.md), and where this page disagrees with them, they win.

"Exact" means that the answers stay byte for byte the same. "Rounding" means the same sums in another order, checked against a reference.

Contents: [the machine](#1-the-machine) - [Strata](#2-strata) - [llama.cpp](#3-llamacpp) - [pictures and clips](#4-pictures-and-clips) -
[universal or model-specific](#5-universal-or-model-specific) - [the fused prompt path](#6-a-fast-path-that-was-not-safe)

## 1. The machine

| Setting | Effect | How to set it |
|---|---|---|
| **Monitor on the motherboard's output**, no output on the card | the launcher does not have to keep 3,072 MiB of VRAM for the desktop: about 9 % of decode on Flash-Next, and Qwen3.6-35B-A3B fits whole on the card (174.6 against 269.9 to 272.9 tok/s) | the cable; the warning `display_on_gpu` tells you |
| **Nothing that takes gigabytes of RAM beside a MoE engine** | with too small a margin the engine goes to swap: decode fell to 8 to 25 tok/s. Jobs on the CPU count too | habit; `strata_ram_left_gib` in the configuration |
| **Swappiness 150 with zram, not 10** | with 10 the kernel gave up the file cache that held the experts: single prompts read 54 to 66 GB from the disk | sysctl |
| Caches dropped after a model ran on the integrated GPU | about 22.7 GiB of RAM stayed out of MemAvailable | `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` |
| `GPU_PINNED_MIN_XFER_SIZE=1048576` | the driver no longer pauses all queues once a request (55 to 57 pauses in 49 requests against 1 in 48); decode +1.0 %. Exact | on for Strata, by the launcher |
| Power cap 305 W | set for stability; its cost was not measured | your system |
| Driver levers `gfxoff`, `runpm`, `profile`; clock limits `clock=2500`, `cpu=4300` | against a card that hangs or a PC that goes off at the step from idle to full load; the clock limits' cost was not measured | `sudo scripts/gpu-stability.sh` ([its header](../scripts/gpu-stability.sh) explains each) |

Tried at this level and not adopted: `HSA_ENABLE_SDMA=0` (decode -4.5 %), `ROCR_VISIBLE_DEVICES` (no effect).

## 2. Strata

Strata runs MoE models that are larger than the VRAM: the most used experts on the card, the others in RAM where the CPU computes them.
The rows were measured on Qwen3.8-Flash-Next (24,576 experts, 480 used by each token). A decode pass is 26 to 31 ms and reads only a
quarter of what the card could: most of it is about a thousand short GPU steps ([where it goes](amd-rdna3.md#where-a-flash-next-decode-window-goes)).

| Setting | Today | Effect |
|---|---|---|
| **A file whose experts all fit in VRAM and RAM** | your choice of the file | the largest step of all: answers of 128 tokens 12.2 to 70.4 tok/s against a file that spills to a SATA disk |
| **A drafter** (DFlash2, else the model's MTP layer) | on when its pack is installed | DFlash2 against MTP: work probe 108.9-111.6 to 117.9-119.6 tok/s. Exact for greedy requests |
| **`--pcie-frac 0.1`** (`strata.pcie_frac`): the CPU computes 90 % of the missing experts | you set it; the engine's own is 0.55 | 87.3-90.0 to 101.2-103.0 tok/s with a CPU of 16 cores ([table](amd-rdna3.md#the-pcie-share-of-missed-experts)) |
| `--pcie-mode direct` | on with a share up to 0.15 | -0.41 ms a pass. Exact |
| `--adapt-async 1`: expert swaps advance between passes | on | -1.0 ms a pass. Exact for a fixed placement |
| hipBLASLt table (`STRATA_HIPBLASLT_TUNING`) | on while it matches the installed version | 1.14 to 31 times for a product, median 5.9 (microbenchmarks). Rounding |
| `STRATA_PREFILL_CPU_SHARE=auto` | on | without it prompts of 1,562 tokens read 24 % slower |
| `STRATA_HC_UPMIX=1` | on | one phase of a 32K prompt 1,218-1,226 to 941-943 ms. Rounding |
| Route prior 0.1 (`STRATA_ROUTE_PRIOR`): the router prefers experts that are on the card | opt-in | faster on code, slower on `quick`, and it changes which experts answer ([series](amd-rdna3.md#residency-biased-routing-on-flash-next-strata_route_prior-2026-11-29)) |
| Context past the trained length with YaRN, K/V in `q4_0` | on past the trained length | 524,288 tokens at the speed of 262,144; found a code word at 392K tokens |
| **Conversation cache** | on | back to a parked conversation of about 20K tokens in 0.9 to 1.9 s instead of 4.6 to 6.5. Exact |
| **Late system messages stay in place** (`proxy.late_system_to_user`) | on, every engine | Claude Code's requests reuse 97.5 to 99.4 % of the prompt instead of 0 |
| Typed tool values | on (upstream's server) | the model wrote Python's `True` for a boolean, and the client refused the call |
| Greedy decoding for clients that send no temperature | on | the model card's sampling scored a little better on tools and code and was 7 to 10 % slower |

### Ruled out on Strata

| Tried | Result |
|---|---|
| Approximate reading of long prompts (`STRATA_KVA`) | prompts 8 to 14 % faster, answers after them 5 to 13 % slower |
| `STRATA_DF_BRANCH`, `STRATA_VERIFY_QDEDUP`, `STRATA_DF_PLE`, `STRATA_GDN_SPLIT`, `STRATA_SH_STREAM` | exact, but slower or no difference |
| `STRATA_PA_FAST`, `STRATA_DF2_FORK`, `STRATA_DF2_PRIO`, `STRATA_VERIFY_DEVICE_PLAN` | no effect with `q4_0` K/V, no difference, or slower and not exact |
| DFlash2 `--spec 8`, `--draft-conf 0.3`, `0.7` | +2.1 %, +4.6 % and -1.5 % of decode time: 6 and 0.5 stay |
| `--pcie-frac` of 0.25 and more | slower than 0 to 0.15 with this CPU |
| MTP: `--spec-min-p 0.3` / `0.7`, `--spec 6`, `--lookup-chain 3`, `--mtp-q4 all`, `HSA_ENABLE_INTERRUPT=0` | within the spread or slower |
| RMS norm fused into the 41 hyper-connection blocks | the same bits, but registers spilled: 2 to 3 times slower for two tokens or more |
| Several draft paths in one pass | not written: at the best possible bound it costs 0.6 to 11 %, because each extra row costs 11 to 16 % of a pass |
| INT8 K/V in place of `q4_0` | no gain in speed or answers; it costs the longer context |
| `STRATA_RDNA23` on this card | 13 to 28 % slower, and not exact ([series](amd-rdna3.md#strata_rdna23-on-the-rx-7900-xtx-slower-and-not-exact-not-adopted-2026-12-15)) |

For Mistral 5 Nano's engine see [amd-rdna3.md](amd-rdna3.md#nano-faster-with-experts-in-ram-the-cards-share-and-the-cpus-2026-12-19).

## 3. llama.cpp

| Setting | Today | Effect |
|---|---|---|
| **The Vulkan build** | calibration chooses it | faster than HIP on every model measured here, and HIP needs more VRAM for its buffers |
| **The whole model in VRAM**, then the longest context that fits | on | Qwen3.6-35B-A3B: 1.47 to 1.57 times HIP with experts on the CPU |
| **Universal queue** (`GGML_VK_ALLOW_GRAPHICS_QUEUE=1`) | on | a MoE model +17.5 %, a dense one -1 %. Exact |
| K/V in `q4_0` with flash attention | on | F16 or Q8_0 K/V are within 2 % on short prompts and leave less context |
| **MTP drafts** | 1 a step | best for Qwen4-35B-A3B; Qwen3.6-35B-A3B preferred 3: measure it for each model (`overgear` does) |
| The MTP head's K/V in the target's type | on | after 15K tokens +31 % (35B), +5.8 % (27B); short prompts of the 35B lose 3.5 % |
| **MTP draft vocabulary** (patches 0001, 0007, 0008) | on for the Qwen3.5 and Qwen4 tokenizers | a dense 27B +26 %, a MoE 35B +7 %: the head reads 65,536 rows, not all |
| Fused GPU steps (patches 0002 to 0034) | on | 35B 280.5 to 298.3 tok/s; Qwen4 189.7 to 211.5-212.9. Exact on Vulkan |
| **A DFlash2 drafter** | with the drafter's file | Muse Glimmer 1.5: 5 drafts beat 3 by 11.4 % on code. Qwen4: code +37.0 %, Italian -25.6 %, so there it is opt-in |
| Integer kernels, one read for each weight, K/V decoded once (patches 0039 to 0041, 0043 to 0045, 0053, 0054) | on | Muse Glimmer 1.5: [five series](amd-rdna3.md#llamacpp-patches-0043-to-0045-steps-with-drafts-on-the-rx-7900-xtx-2026-12-22). Rounding |
| **The graphs of small steps stay built** (patch 0055) | on, for steps of at most 16 tokens | Muse Glimmer 1.5 with 5 drafts: prose +3.0 %, code +3.1 % ([record](amd-rdna3.md#llamacpp-patch-0055-the-graphs-of-the-last-small-steps-stay-built-2027-01-01)). Exact |
| **A DSpark drafter** for a model with no MTP head | with the drafter's file | DeepSeek-V4.1-Flash: code +36.8 %, a long conversation +29.9 %, prose -4.6 % ([two series](amd-rdna3.md#the-dspark-drafter-of-deepseek-v41-flash-2026-12-31-and-2027-01-01)) |
| **Read-ahead of experts on the disk** (0037, 0038, 0047 to 0052) | on where experts do not fit in the RAM | DeepSeek-V4.1-Flash: decode +44 %, a session 2.5 times as fast |
| Longer steps for a prompt (`short_ubatch`) | when `overgear steps` has measured that they fit | reading +5.4 to +6.7 % on Muse Glimmer 1.5 |

### Ruled out on llama.cpp

| Tried | Result |
|---|---|
| `--moe-cache-mib 1024` | +12 %, for VRAM that gives +47 % when it holds the whole model |
| `--load-mode none`; `--spec-draft-p-min 0.5` | no change; prose 5 % slower |
| N-gram drafts (`--spec-type draft-mtp,ngram-mod`) | gain only on near-copies and on repeated benchmark prompts |
| `-bs` (sampling in the graph) | +3.5 %, but it drops penalties, DRY and XTC for every client |
| bartowski's `IQ4_XS` file | +3.6 %, for twice the divergence from the model |
| F16 K/V | +2.8 % on Vulkan, -6 % on HIP, more VRAM |
| MMVQ for one column on AMD; 2, 4 or 8 rows a workgroup; `GGML_VK_DISABLE_MMVQ` | no gain, or slower |
| Patch 0042 | reads prompts faster, but 34 blocks were far from the reference against 16 |

## 4. Pictures and clips

| Setting | Today | Effect |
|---|---|---|
| stable-diffusion.cpp: RDNA3 matrix-core attention, MMQ for F32-precision products, `--flash-attn on` | on | attention 17.5 to 19.5 TFLOP/s before, 44.2 to 53.3 after; the products 22.8 to 26.4 before, 37.8 to 39.8 after. Rounding |
| stable-diffusion.cpp: `--offload-to-cpu` | on | costs nothing a step: the denoiser arrives at 26 GB/s |
| stable-diffusion.cpp without HIP graphs | on | graphs crashed every request with an image |
| ComfyUI patch 0002: heads wider than 256 use PyTorch's math kernel on gfx11 | on | a correctness fix: aotriton's attention is wrong there |
| ComfyUI-GGUF patches 0004 and 0005: the card never copies from file pages | on | the first load of LTX-2.5 stalled for 5 to 12 minutes; with them 12 clips of 12 ([series](amd-rdna3.md#ltx-25-host-memory-and-the-first-load-stall-2026-12-22)) |
| PyTorch TunableOp | on for Qwen-Image, off for LTX-2.5 | Qwen-Image 11.2 to 15.1 % faster. For LTX-2.5 11 of 20 shapes give other bits |
| ComfyUI for LTX-2.5: `--reserve-vram 4 --async-offload 1` | on | the 22.8 GB denoiser streams from RAM |

Rejected: `--bf16-vae` (no change); tiles, VAE and encoder on the CPU, a hipBLASLt table for stable-diffusion.cpp (no gain).

What each model draws, its settings and its times: [amd-rdna3.md](amd-rdna3.md#pictures-and-clips-comfyui-and-stable-diffusioncpp-2026-11-10) and the
[next rounds](amd-rdna3.md#pictures-and-clips-second-round-memory-ltx-25-comfyui-speed-2026-11-11).

## 5. Universal or model-specific

What to expect of a new model on the same machine:

| Setting | Holds for | Measure again? |
|---|---|---|
| Everything of [section 1](#1-the-machine) | every engine | no |
| Late system messages, conversation and prompt caches | every language model on that engine | the RAM they take |
| Expert tiers, `--adapt-async`, the PCIe share | every MoE model on Strata | yes, if the experts have another size |
| Strata's gfx1100 switches | its architectures only | bits first, then speed |
| hipBLASLt table | the matrix shapes that it lists; others need `tune_hipblaslt` | yes |
| `q4_0` K/V | every language model | the answers |
| YaRN | a model asked for more than its trained length | answers and recall |
| A DFlash2 drafter | the one model it was trained for | yes; prose and code can go opposite ways |
| MTP drafts | every file with an MTP head | yes: 1, 2 or 3 depends on the model |
| Draft vocabulary | one tokenizer; `scripts/make-mtp-vocab.py` makes a list | yes |
| Vulkan build, universal queue | every GGUF | calibrate |
| Vulkan fusions | models with those operations | no, they are exact |
| Read-ahead of experts | experts that do not fit in the RAM | yes |
| stable-diffusion.cpp's kernels, ComfyUI patch 0002 | every model with such attention | no |
| Steps, sampler, guidance | one model family: take them from its card | yes |

## 6. A fast path that was not safe

`STRATA_PF_FUSED=1` runs a prompt's experts on the matrix cores: fresh prompts of 8K to 32K tokens are read 10 to 15 % faster. On the first Strata that firemine carried, a
prompt of 296,635 tokens aborted in 3 of 6 runs with it: ROCm 7.2.4's ROCr reads a vector out of range when a copy queue wraps (`stl_vector.h`, assertion
`__n < this->size()`). Without it no abort was seen, in at most 3 runs a setting. Ways around cost more than they gave (`HSA_ENABLE_SDMA=0`: decode -4.5 %).

Upstream's engine has this path on by its own default on gfx1100. It read six fresh prompts of 295,934 and 327,434 tokens without an abort; six clean reads only bound the rate at 39 % a read. The same abort was seen later on another engine, once. If an engine dies with that
assertion, `strata.env: {"STRATA_PF_FUSED": "0"}` turns the path off.

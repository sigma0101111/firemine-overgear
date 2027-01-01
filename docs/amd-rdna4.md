# Measurements on the Radeon AI PRO R9700

What firemine's engines did on its first reference machine, on 2026-10-09 and 2026-10-10. The project moved to a Radeon RX 7900 XTX with
64 GB of RAM on 2026-10-26: those results are in [amd-rdna3.md](amd-rdna3.md), and the numbers below do not describe it. The engines have
changed much since then, and nothing here was measured again: today's build scripts and patches have not been run on RDNA4.

## Machine

| Part | Value |
|---|---|
| GPU | AMD Radeon AI PRO R9700: RDNA4, `gfx1201`, 32 GB GDDR6 (640 GB/s nominal), 64 compute units, wave32 |
| CPU and RAM | Ryzen 9 9950X (16 cores, 32 threads), 122 GiB |
| System | CachyOS, ROCm 7.2.4, Mesa 26.2.4 (RADV) |
| Disk | an entry-level NVMe, 500 GB: 65,000 to 95,000 small reads a second |

Three facts change how a measurement is taken:

- Devices follow the DRM render minor, not the card number: the integrated GPU was `card0`, but the R9700 was ROCm device 0 and `Vulkan0`.
- The GPU clock rises slowly under load: the first run after a load reads slower, by up to 1.5 times on short kernel benchmarks. Every table
  has a warm-up run that is not counted.
- A Strata run made while a download wrote to the disk read 26 to 32 tok/s instead of 36. Measure with the disk idle.

## Fastest engine per model

Decode speed of one request:

| Model | File | Fastest engine | Decode, tok/s |
|---|---|---|---|
| Qwen3.6-35B-A3B | `UD-Q4_K_M` with MTP head, 21.1 GiB | llama.cpp Vulkan, MTP drafts of 2 | 182 |
| Qwen3.8-27B | `UD-Q4_K_XL`, 16.35 GiB | llama.cpp Vulkan, MTP drafts of 2 | 56.6 |
| Qwen3.8-Flash-Next | `UD-Q4_K_XL`, 103.7 GiB | Strata with its MTP drafter | 42 to 52 on new prompts |
| GLM-5.3-Flash | `UD-IQ3_XXS`, 112.1 GiB | Maya (removed since), 131,072-token context, no drafts | 22 to 24 on new prompts |

## Qwen3.6-35B-A3B

One request at a time, 256 generated tokens, a prompt of 2,305 tokens, context 32,768, mean of runs 2 and 3:

| Engine | Decode, tok/s | Prefill, tok/s | VRAM |
|---|---|---|---|
| llama.cpp `50e3e3e4`, HIP | 87.3 | 3795 | 22.2 GiB |
| the same commit, Vulkan (RADV) | 122.4 | 4075 | 21.8 GiB |
| Vulkan, MTP drafts of 2 | 181.8 | 3670 | 22.6 GiB |
| Vulkan, MTP drafts of 3 / 4 | 178.6 / 170.3 | not measured | 22.7 GiB |
| HIP, MTP drafts of 2 | 135.7 | 3556 | 23.1 GiB |
| Ollama 0.40.1, ROCm | 87.5 | 4290 | 22.3 GiB |
| NInfer, HIP port, no drafts / MTP drafts of 3 | 60.6 / 94.9 to 103.4 | 295 | 19.8 GiB planned |
| llama.cpp `moe-cache` fork, HIP, expert cache off | 84 | 3007 | 22.2 GiB |
| the same, cache of 132 / 64 slots | 56 / 45 | 1100 / 775 | 14.1 / 9.1 GiB |

- Why Vulkan decodes 1.4 times faster than HIP here was not investigated.
- **A VRAM cache of hot experts does not help a model that fits in VRAM**: it traded 8 to 13 GiB for a decode 1.5 to 1.9 times slower.

The context costs little speed (Vulkan, MTP drafts of 2):

| `-c` | KV cache | Decode, tok/s | VRAM |
|---|---|---|---|
| 32768 | F16 | 181.8 | 22.6 GiB |
| 131072 | F16 | 181.3 | 24.9 GiB |
| 262144 | F16 | 176.6 | 28.2 GiB |
| 262144 | `-fa on -ctk q4_0 -ctv q4_0` | 170.9 | 24.6 GiB |

## Qwen3.8-Flash-Next: a model larger than the VRAM

`UD-Q4_K_XL`: 71.7 GiB of routed experts and a per-layer embedding table (PLE) of 26.8 GiB. `quick` repeats one prompt; the new prompts are
three, of 256 generated tokens each.

| Engine | `quick`, tok/s | New prompts, tok/s |
|---|---|---|
| Strata, 65,536 tokens, INT8 K/V, no MTP drafter | 45.3 | 36.1, 36.1, 37.4 |
| Strata, 262,144 tokens, `q4_0` K/V, with the MTP drafter | 55.4 | 41.3, 42.4, 43.3 |
| llama.cpp Vulkan, 32,768 tokens, `--n-cpu-moe 34` | 19.8 | 17.2, 18.9, 18.9 |
| llama.cpp HIP, the same | 17.9 | not measured |
| the `moe-cache` fork, `mmap`, pinned second-level cache | 20.3 | 12 to 17 at first, 22 to 23 on the third pass |

- **Strata decodes this model about twice as fast as llama.cpp** with the experts of 34 layers on the CPU: its cache answered 95.8 % of the expert lookups from VRAM.
- A suite that repeats one prompt overstates Strata by about a quarter, because its prompt-lookup drafts are accepted more often.
- The fork with `--load-mode none` copies the experts on one thread: not ready after 1,800 s.

### Reading prompts

Four new prompts after a start, tok/s:

| Build and settings | 4210 (first) | 8830 | 4210 | 8830 |
|---|---|---|---|---|
| FP16 expert path, plain hipBLAS | 330 | 410 | 320 | 474 |
| + a hipBLASLt table with the expert shape | 194 | 723 | 692 | 832 |
| + ggml's MMQ kernels for K-quants (`STRATA_MMQ_KQUANTS`) | 384 | 748 | 906 | 958 |
| the same, INT8 K/V and `STRATA_HIP_WMMA=1` | 409 | 784 | 1078 | 1105 |

- hipBLASLt 1.2.2 needs a table of solutions for each matrix shape, or the products run through plain hipBLAS, 5 to 14 times slower for the expert shape.
- `STRATA_HIP_WMMA=1` (matrix cores, RDNA4 and INT8 K/V only) read another 18 to 32 % faster; it costs 531 slots of the expert cache and changes the last bits.

**Reads from the disk that nobody saw.** Two things read the SSD on every prompt: the experts of the slots that the prompt path borrows from the VRAM cache (3.54 GiB), and the rows of the PLE table (131,000 reads of 4 KiB for 8,192 tokens). With the borrowed experts kept in RAM and the table in the file cache (`--ple-io cached`):

| | Before | After |
|---|---|---|
| First long prompt after a start | 17.8, 18.1 s | 7.9, 6.6 s |
| Long prompts two to eight, lowest to highest | 640 to 861 tok/s | 1088 to 1414 tok/s |
| Six new prompts, decode | 44.3, 42.4 tok/s | 50.1, 47.7 tok/s |
| Read from storage for a long prompt | 1.0 to 2.4 GB | 0 to 1 MB |

- Reading the table beside requests cost more than it gave, in every variant tried: only an idle engine reads it.
- Asking the file cache for a row must not read: `preadv2` with `RWF_NOWAIT` starts a read of the missing page on btrfs. `mincore` on a mapping does not.
- `--ple-io ram` needs `mlock`; without the limit raised, decode fell to 38.8 tok/s and the start took 147 s instead of 99.
- Long prompts are read at one of two levels, about 1,100 or about 1,400 tok/s, between starts and within one. Not the cause: the PCIe link, VRAM that spilled, the clocks. Not explained.

### Decode: which lane computes a missed expert

`--pcie-frac` is the part of the missing experts that the card reads over PCIe while the CPU computes the others. Mean of six new prompts, tok/s:

| 1.0 | 0.85 | 0.70 | 0.55 (the engine's value), three starts | 0.40 | 0.25, two starts | 0.10 |
|---|---|---|---|---|---|---|
| 43.2 | 44.9 | 46.7 | 47.6, 48.0, 47.9 | 49.9 | 51.7, 51.3 | 50.6 |

With 16 cores the CPU computes a missed Q4_K expert sooner than the card receives it. Whether 0.25 costs prompt speed was not settled. On the RX 7900 XTX the same switch was measured again ([amd-rdna3.md](amd-rdna3.md#the-pcie-share-of-missed-experts)).

### Short prompts: the CPU's share

`STRATA_PREFILL_CPU_SHARE=auto` gives part of a short chunk's experts to the CPU pool. Three starts with it and three without, median ms to read the new tokens:

| New tokens | Default | `auto` | Change |
|---|---|---|---|
| 208 to 257 | 1425 | 741 | -48 % |
| 666 to 705 | 2241 | 1391 | -38 % |
| 2445 to 2602 | 3678 | 3378 | -8 % |

Decode did not change. The CPU rounds differently from the card, so the bits of the answers are not those of the GPU path.

**Do not compare the answers of two starts of this engine as text**: two starts of one build with the same settings gave the same reply to 17 of 20 short requests and to none of eight long ones. Which experts the CPU computes depends on what the adaptive tier has swapped.

## GLM-5.3-Flash

`UD-IQ3_XXS`, 112.1 GiB, 46 layers, 104.8 GiB of experts. llama.cpp with `--n-cpu-moe 38` and MTP drafts of 2: 13.9 tok/s on HIP, 12.6 on Vulkan; drafts of 3 and 4 were slower. Maya ([Project Maya](https://github.com/mw00/project-maya), MIT, built on Strata) ran it at 24.0 to 25.6 tok/s on `quick` and 22.2 to 23.1 on new prompts, at a 131,072-token context. firemine carried
Maya until 2026-10-27; the present reference machine has too little RAM for this model.

What did not make it faster, for whoever tries an engine with an expert cache on such a model:

- Sending more of the missed experts over PCIe: 8 % and 16 % slower. The two lanes together are near what dual-channel DDR5 delivers, so a miss costs the same on either.
- CPU lanes of 8 to 32 threads: no difference; the lane is bound by the memory.
- Every miss on the CPU: nothing is promoted into the VRAM any more, and new prompts are slower.
- Slots shared between the layers by their routing: 40.3 % of the routes covered against 40.2 %. A simulated LRU of the same size answers 61.1 % against the engine's 57.0 %, but it would copy every miss.
- A drafter on one card was only estimated (under 10 %).

**Pinned memory larger than the free memory**: `hipHostMalloc` does not reclaim the page cache at a useful rate. With 62 GiB of model files cached, 88 GB grew at about 40 MiB/s. After `posix_fadvise(POSIX_FADV_DONTNEED)` on those files, 100 GiB took 61 s.

## Qwen3.8-27B

`UD-Q4_K_XL`, 262,144 tokens, `quick`: llama.cpp Vulkan with MTP drafts of 2 56.6 tok/s, HIP 53.0, NInfer's HIP port 29.1 with MTP drafts.

## Tool calls and coding agents through the launcher

All four models answered a chat request with two tools with one valid `read_file` call and `finish_reason` `tool_calls`, plain and streamed (one request each). The first request of Qwen Code 0.23.4 carried 24,428 prompt tokens, that of opencode 1.18.35 about 11,300. `opencode run` waits for its standard input to close: give it `</dev/null` in a script.

## Engines firemine no longer carries

- **NInfer** ([Neroued/ninfer](https://github.com/Neroued/ninfer), Apache-2.0) is the C++/CUDA engine that this project started from, ported here to HIP. Its kernels are written for the tensor cores of an RTX 5090; on RDNA4 most of them ran through an emulation layer, and our port stayed behind llama.cpp here on every model that both could run; that says nothing of NInfer on the cards that it is written for.
- **The `moe-cache` fork of llama.cpp** ([GenerelSchwerz/llama.cpp](https://github.com/GenerelSchwerz/llama.cpp)) keeps hot experts in VRAM, as Strata does. Its cache is written for CUDA; a newer branch compiles most of it out for HIP, and the cache did not fill (12.1 tok/s on Flash-Next).
- **Maya**: see [GLM-5.3-Flash](#glm-53-flash).

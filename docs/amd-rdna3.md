# Measurements on the Radeon RX 7900 XTX

What firemine's engines do on the reference machine, and what was learned there: speeds, the changes that gave them, and the
ideas that were measured and dropped. The reference machine before 2026-10-26 was a Radeon AI PRO R9700 with 122 GiB of RAM: its
results are in [amd-rdna4.md](amd-rdna4.md). The launcher is described in [multi-engine.md](multi-engine.md), Strata in
[engines/README.md](../engines/README.md).

How to read it:

- Every number was measured on this one machine. On another card, driver or disk it is a hint, not a promise.
- A speed holds for its workload. `quick` is the launcher's calibration suite: one 128-token request repeated, a warm-up and then
  three runs. It repeats its prompt, which favours drafts, so prompts that the engine has not seen read lower. Where both exist, both are given.
- "A-B-B-A" means that the old and the new arm ran back to back in that order, with the card warm and the disk idle.
- "Bitwise" or "byte-identical" means that the answers were compared and did not differ.
- The sections of a model that is no longer installed stay, because the patches, the switches and the lessons came from it.
- overgear adds a record at the end of the document (above the heading "What would make the models faster here") each time it
  adopts a campaign or an engine build.

## Machine

| Part | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX: RDNA3, `gfx1100`, 24 GB GDDR6 (24560 MiB, 960 GB/s nominal), 96 compute units, wave32; PCIe 4.0 x16, which Strata measures at 28.6 GB/s from host to card; power cap 305 W since 2026-11-10 (the card's own default is 339 W); no monitor on the card, except where a section says so |
| CPU and RAM | Ryzen 9 9950X (16 cores, 32 threads), 64 GB (59.9 GiB usable); 59.9 GiB of zram swap, swappiness 150 |
| System | CachyOS, Linux 7.2.9, ROCm 7.2.4 with hipBLASLt 1.2.2, Mesa 26.2.4 (RADV) |
| Disk | since 2026-12-28 a 2 TB NVMe disk (PCIe x4 link at 32 GT/s) with one btrfs filesystem (`compress=zstd:1`) for the system and the models. Until then a SATA SSD, of which `dd ... bs=16M iflag=direct` read a model shard at 0.31 to 0.53 GB/s: **a figure from before that day is of the SATA disk** |

The launcher's `hardware_key` of this machine is `AMD GPU [1002:744c]|gfx1100|24560 MiB|60 GiB`. Its configuration differs from the
defaults in a 4-bit KV cache (`kv_type` `q4_0` for llama.cpp and Strata), `context_cap_tokens`, `strata_kv_resident_cells` 32768,
`strata_ram_left_gib` 24, `strata_conversation_cache_mib` 4096 and `strata.pcie_frac` 0.1; the sections below give the reasons.

Facts that change how a measurement must be taken on a machine like this one:

- **The integrated GPU is a device too.** `gfx1036` is ROCm device 1 and the RX 7900 XTX ROCm device 0. The Vulkan order is not
  fixed: after one reboot `llama-server --list-devices` printed the integrated GPU first, and a model read its prompt there at 29
  tok/s. The launcher shows llama.cpp's Vulkan build only the card (`DRI_PRIME=pci-0000_03_00_0!`, by PCI address). A llama.cpp that
  you start yourself needs the same variable.
- **A monitor on the card costs VRAM.** With the desktop on the card the launcher keeps 3072 MiB free (`display_reserve_mib`), 12.5 %
  of it; the idle desktop used 0.4 to 0.9 GiB. With the monitor on the motherboard's output the launcher keeps nothing for it, though
  desktop programs still hold about 0.4 GiB of the card. After a change of the output, calibrate again with `--force`.
- **A model larger than RAM and VRAM together is read from the disk while it runs.** Measure with nothing else reading or writing it.
- `ulimit -l` is 8 MiB for the user: the engines page-lock memory through the ROCm driver, so this limit does not stop them.
- Stop every other program that holds VRAM first (another model server held 16.6 GB of the card once).

## Fastest engine per model

The launcher's calibration (`scripts/firemine calibrate <id> --no-start --force`) runs the `quick` suite on every engine that can run
the model, with the options that the launcher suggests. The figure is the decode speed of one request, measured at the client: median, and range
of the three runs. The records with arguments, toolchain and every run are in `~/.local/share/firemine/bench.json`.

| Model | File | Engine | Context | `quick`, tok/s | On prompts it has not seen, tok/s |
|---|---|---|---|---|---|
| Mistral 5 Nano (95B-A7B MoE) | MXFP4_MOE, 55 GB | strata-nemochonk | 1,048,576 | **148.0** (140.1 to 151.6) | prose 111, code 196, coding sessions 164; reading 2,030 ([source](#nano-the-columns-that-are-multiplied-by-zero-are-not-read-2027-01-02)) |
| Muse Glimmer 1.5 (30B dense) | Q4_K_M, 16.9 GB, with DFlash2 | llama-vulkan | 1,048,576 | 115.2 | prose 86, code 116, coding sessions 130; reading 857 ([source](#llamacpp-patch-0054-two-tokens-of-a-draft-share-the-decoding-of-k-and-v-2026-12-30)) |
| Inkling-2-Mini (26.4B MoE) | UD-Q4_K_XL, 17.6 GB, with DFlash 2 | strata-inkling | 262,144 | 107.6 | prose 95, code 152, edits 141 ([source](#upstream-v0223-and-its-dflash-2-drafter-2026-11-28)) |
| Qwen4-35B-A3B | UD-IQ3_S, 40.2 GB | llama-vulkan | 524,288 | 206.9 to 207.3 (one frozen prompt) | prose 171 to 178, code 220 to 222, frozen prompts ([source](#the-radixark-dflash2-drafter-on-llamacpp)) |
| Qwen4-35B-A3B | UD-Q8_K_XL, 8-bit | strata-q4 | 524,288 | 126.6 | prose 106, code 134; with DFlash2 code 176 ([source](#through-the-launcher-2026-12-05)) |
| Qwen3.8-Flash-Next | GSQ-RCO IQ3_XXS, 70.6 GiB | strata | 524,288 | 108.8 (98.9 to 110.7) | prose 86, code 149, rewrites 178 ([source](#decode-greedy)) |
| Qwen3.6-35B-A3B | UD-Q4_K_M | llama-vulkan | 217,088 | 301.6 (284.2 to 305.3) | new text 293, new edits 322 ([source](#writing-the-kernels-2026-10-29)) |
| Qwen3.8-27B (dense) | UD-Q4_K_M | llama-vulkan | 262,144 | 84.2 (84.1 to 90.2) | not measured |
| Qwen3.5-4B | Q8_0, 4.5 GB | llama-vulkan | 262,144 | 146.9 | prose 146.5, code 146.1 ([source](#small-models-on-llamacpp-vulkan-2026-12-17-to-2026-12-30)) |
| DeepSeek-V4.1-Flash (748B-A16B) | UD-IQ1_S, experts read from an NVMe disk | llama-vulkan | 524,288 | 14.6 (nothing read from the disk) | prose 12.1, code 11.8 ([source](#deepseek-v41-flash-ud-iq1_s-a-prompt-read-while-the-card-computes-2026-12-29)) |

Some of these models are not on the reference machine any more. The files are Unsloth's or other publishers' layouts, most of them with edited weights ("abliterated", "heretic"), which does not change the speed. GLM-5.3-Flash (UD-IQ3_XXS, 112.1 GiB) ran at 1.27 tok/s on an engine that firemine no longer has.

The R9700's figures for the same suite are in [amd-rdna4.md](amd-rdna4.md).

## What changed, and what it costs

What a smaller card costs, from the move between the two reference machines (32 GB of VRAM, 122 GiB of RAM, PCIe 5.0 and an NVMe
disk before; 24 GB, 59.9 GiB, PCIe 4.0 and a SATA disk after):

- **Experts of a few layers in host RAM cost more than the choice of the engine.** With 3072 MiB reserved for a desktop, Qwen3.6-35B-A3B did
  not fit whole, and the experts of 4 of its 40 layers (1.8 GiB) stayed in RAM:

  | | experts of 4 layers on the CPU | every expert on the card (`cpu_moe_layers: 0`) |
  |---|---|---|
  | llama.cpp HIP | 140.0, 139.8 tok/s | 180.7, 180.1 tok/s |
  | llama.cpp Vulkan | 132.9, 132.3 tok/s | 216.4, 216.1 tok/s |

- A dense model that is whole in VRAM on both machines (Qwen3.8-27B) decodes 22 % faster on the card with 1.5 times the memory bandwidth.
- A file that is larger than RAM and VRAM together is read from the disk on every token and every prompt
  ([below](#qwen38-flash-next-on-strata)).

## Engine checks on gfx1100

The engines run different code on RDNA3 than on RDNA4 (`gfx11` matrix-core kernels, ggml's RDNA3 MMQ configuration), so Strata's own
checks were run on this card (with firemine's fork of Strata, before upstream was used):

- `ctest --test-dir build-strata`: 57 passed, 2 skipped, 2 failed. `ple_parity` needs a Q2_0 model that was not there, and
  `platform_memory_test` needs a page-lock limit above the user's 8 MiB. One real fault was found and fixed: ROCm 7.2.4 folds the sign
  of a zero on `gfx1100`, so the half-precision Q2_0 dequantization gave +0 for -0 in 128 of 1024 values; the kernel now writes `0 * d` by hand.
- `native_expert_parity`, Strata's expert kernels against ggml's CPU path, on synthetic formats and six layers of a real file: 0 failures.
- `iq_parity` on ten formats: 0 failures.

## Strata's hipBLASLt table for gfx1100

Strata's prompt path multiplies its dense matrices with hipBLASLt when a table names a solution for the shape, and with plain
hipBLAS otherwise ([engines/README.md](../engines/README.md)). A table is tied to one architecture and one hipBLASLt version.
`engines/strata/tools/hip/gfx1100-hipblaslt-100202.txt` was calibrated on this card:

- The cases are the 106 shapes of the existing tables. `tune_hipblaslt` timed each twice. A case stays only if both runs beat plain
  hipBLAS by 5 % or more: 105 rows remain. Both runs picked the same solution for 102 of the 106 cases.
- Against plain hipBLAS (`hipblasGemmEx`) the chosen solutions are 1.14x to 31x faster per product: 3.2x at the 10th percentile, 5.9x
  at the median, 10.5x at the 90th. These are microbenchmarks of single products, not an end-to-end result.
- With the table `hip_prefill_hipblaslt_gemm` passes, and the engine logs `hipBLASLt tuning enabled (105 rows, gfx1100, version 100202)`.

```bash
cmake --build build-strata --target tune_hipblaslt
cat engines/strata/tools/hip/*-hipblaslt-*.txt |
    awk '$1 == "f16" || $1 == "bf16" {print $1 "," $5 "," $2 "," $3 "," $4}' | sort -u > cases.txt
cases=(); while read -r c; do cases+=(--case "$c"); done < cases.txt      # bash
build-strata/tune_hipblaslt "${cases[@]}" --tuning-out table-run1.txt > run1.log
build-strata/tune_hipblaslt "${cases[@]}" --tuning-out table-run2.txt > run2.log   # the lt_best lines give speedup_vs_blas
```

What the table changes end to end was not measured back to back on its own.

## Qwen3.6-35B-A3B and Qwen3.8-27B on llama.cpp

Both files (`UD-Q4_K_M`) are the source of the llama.cpp patches in `scripts/llama-patches`. The launcher's `standard` suite, before any patch:

| | Qwen3.6-35B-A3B, llama.cpp HIP | Qwen3.8-27B, llama.cpp Vulkan |
|---|---|---|
| `decode-256`, tok/s: median (min to max) | 132.3 (130.6 to 139.7) | 71.2 (66.4 to 74.4) |
| 64 tokens after the 1k prompt, tok/s | 153.1 (152.5 to 153.7) | 79.2 (77.9 to 82.2) |
| 64 tokens after the 4k prompt, tok/s | 149.4 (149.3 to 149.5) | 79.1 (78.9 to 79.3) |
| reading the 1k prompt (1093 new tokens), one run | 2187 tok/s | 628 tok/s |
| reading the 4k prompt (3777 new tokens), one run | 2624 tok/s | 869 tok/s |

The calibration of the 35B went from 139.7 (HIP, some experts on the CPU) to 256.3 (Vulkan, whole on the card, `-c 234496`), 298.0 (firemine's
patches and the draft vocabulary, `-c 217088`) and 301.6 tok/s; the 27B from 69.4 to 74.6, 85.3 and 84.2. llama.cpp HIP ran out of
VRAM while loading both at these contexts (735 MiB of compute buffers for the 35B).

## What speeds up Qwen3.6-35B-A3B

One variant of the command line at a time, back to back, the card warm, temperature 0. `real` is four work prompts of 512 tokens
(Italian prose, Python, a reasoning question, a TypeScript refactor), `edit` a rename in a file that is returned whole. Two starts
of one variant differ by less than 0.5 tok/s.

**The bound.** Each token reads 2.01 GB of tensors that every token uses and 0.61 GB of experts (8 of 256 per layer). Without drafts
the card's 960 GB/s allow at most 365 tok/s; drafts share one pass among 2.5 to 3.4 tokens, about 490 tok/s at perfect bandwidth.

| Variant (all with `-c 32768 -fa on -ctk q4_0 -ctv q4_0`) | quick | real | edit | VRAM, MiB |
|---|---|---|---|---|
| HIP, experts of 4 layers on the CPU, drafts of 2 | 136.4 to 141.5 | 137.7 to 139.1 | 156.6 | 21562 |
| the same with `--load-mode none` | 137.0 | 138.3 | 157.5 | 21534 |
| the same with `--moe-cache-mib 1024` | 159.3 | 154.7 | 175.3 | 22585 |
| HIP, every expert on the card, drafts of 2 | 176.2 | 172.3 | not run | 23139 |
| Vulkan, every expert on the card, drafts of 2 | 214.4 to 215.2 | 204.4 to 205.4 | 229.7 to 230.1 | 22636 |
| the same, drafts of 3 | 224.8 to 225.4 | 216.1 | 258.3 to 258.7 | 22728 |
| the same, drafts of 4 | 231.1 to 231.2 | 213.1 to 213.4 | 271.9 to 272.7 | 22790 |
| the same, up to 5 drafts with `--spec-draft-p-min 0.5` | 228.9 | 195.7 | 279.1 | 22824 |
| Vulkan whole, drafts of 2, K/V in F16 | 213.1 | 208.9 | 235.2 | 23095 |
| Vulkan whole, drafts of 2, K/V in Q8_0 | 203.5 | 205.7 | 235.5 | 22796 |
| Vulkan whole, drafts of 2 and n-gram drafts (`--spec-type draft-mtp,ngram-mod`) | 177 to 703 | 225.2 | 239.5 to 322.1 | 22666 |

On prompts that no variant had seen: prose 196.6 with drafts of 3 against 181.0 with 4; code 223.6 against 219.7; the rename 255.0 against 270.6.

1. **The whole model on the card** is the largest step: 1.47 to 1.57 times faster than HIP with experts on the CPU.
2. **Drafts of 3 instead of 2** gave 2.6 to 8 % in every configuration. Drafts of 4 gain another 5 % on edits and lose 8 % on prose. The best
   length depends on the model: on Qwen4-35B-A3B it is 1 ([below](#llamacpp-context-quantization-ubatch-drafts)), and on the R9700 it was 2.
3. **Not adopted:** `--load-mode none` (no change); `--moe-cache-mib 1024` (+12 %, for the VRAM of the whole model, which gives +47 %); F16 or
   Q8_0 K/V (within 2 %, more VRAM); `--spec-draft-p-min 0.5` (prose 5 % slower); n-gram drafts (on new prompts only near-copies gain, +17 % on the
   rename, -4 % on reasoning; on repeated prompts they are much faster, because all requests share the n-gram pool, which flatters a benchmark).

### Second round: the Vulkan queue, the draft K/V, a smaller file

The same harness, drafts of 3. `long` is a 15,000-token prompt and 384 tokens.

| Variant (Vulkan, drafts of 3, `-c 32768` unless stated) | quick | real | long | VRAM, MiB |
|---|---|---|---|---|
| every expert on the card | 230.3 to 231.4 | 220.8 | 197.8 | 22670 |
| the same with `-bs --samplers top_k;top_p;min_p;temperature` (sampling in the graph) | 237.5 | 227.4 | not run | 22670 |
| the same with `GGML_VK_ALLOW_GRAPHICS_QUEUE=1` (the universal queue) | 269.9 to 272.9 | 259.5 to 262.2 | not run | 22487 to 22670 |
| experts of 4 layers on the CPU | 148.6 | 136.0 | not run | 21147 |
| the same with the universal queue | 174.6 | 159.7 | not run | 21147 |
| every expert on the card, K/V in F16 | not run | not run | 203.4 | 23130 |
| universal queue, `-c 234496` | 268.3 | 255.5 | 174.5 | 23924 |
| the same with the MTP head's K/V in q4_0 (`-ctkd q4_0 -ctvd q4_0`) | 264.6 | 246.5 | 228.7 | 24053 |
| Qwen3.8-27B, universal queue, `-c 172032` (74.3 and 78.0 without it) | 73.5 | 77.2 | not run | 21812 |
| Qwen3.8-27B, universal queue, `-c 262144` | not run | not run | 62.4 | 23742 |
| the same with the MTP head's K/V in q4_0 | not run | not run | 66.0 | 23005 |
| bartowski `IQ4_XS` of the 35B (19.7 GB), universal queue | 281.8 | 271.6 | not run | 19918 |

1. **The universal queue** gives the 35B 17.5 % with the same answers: the token and draft counts of all 11 requests were identical. The 27B
   loses 1 %. It is the default of `llama.llama-vulkan.env`. A desktop on the card would share that queue; that was not measured.
2. **The MTP head's K/V in the target's type** (`-ctkd`/`-ctvd`): after the 15K-token prompt +31 % for the 35B, +5.8 % for the 27B
   and 737 MiB less VRAM at 262144. On short prompts the 35B loses 3.5 %. Adopted.
3. **Not adopted:** `-bs` (+3.5 %, but penalties, DRY and XTC would be dropped for every client of `/v1`); the `IQ4_XS` file (+3.6 % and
   2.5 GiB less VRAM, for a mean KLD of 0.0275 ± 0.0012 from the `UD-Q4_K_M`, the same top token 91.9 % of the time: twice the `UD-Q4_K_M`'s own
   divergence from BF16); F16 K/V (+2.8 % on Vulkan, -6 % on HIP, more VRAM).

### Writing the kernels (2026-10-29)

The first patches of `scripts/llama-patches` (what each one does: [multi-engine.md](multi-engine.md#llamacpp-patches)).

**The ceiling.** A HIP kernel that only reads 4 GiB reaches 916 GB/s, 95.4 % of the nominal 960. A kernel costs about 3 us however little it
reads: kernels of 1 MiB reach 243 GB/s, of 4 MiB 541, of 64 MiB 876.

**Where a decode pass went** (3.24 tokens per pass, 11.84 ms): the verification of 4 tokens took 8.94 ms in 1653 dispatches and 990 barrier
intervals (5.90 ms of weight reads, 3.03 ms in 680 small intervals of about 4.5 us), the three MTP draft steps 2.07 ms (each reads the whole
417 MB LM head), the MTP catch-up on the CPU 0.8 ms. RADV turns each barrier into a partial flush and an L2 invalidation, so a barrier costs
more than its dispatch: fewer, larger dispatches win.

| Step (tok/s, A-B-B-A against the row above) | quick | real | novel text | novel edit |
|---|---|---|---|---|
| pinned build | 263.1 | 243.5 | 265.6 | 273.6 |
| + MTP draft vocabulary, 65536 ids (patches 0001, 0008) | 280.5 | 270.5 | 277.3 | 305.5 |
| + one mat-vec-id dispatch per batch, GDN snapshots into the cache (0002, 0003) | 292.4 | 281.9 | 289.2 | 318.1 |
| + MUL_MAT+ADD for several columns, RMS_NORM+SCALE (0004 to 0006) | 298.3 | 286.8 | 293.0 | 321.9 |

Patch 0007 took 75 us off a verification pass, about 1 %. Qwen3.8-27B: 83.4 tok/s pinned, 105.1 patched with the draft vocabulary
(+26 %), because its LM head is 1.04 GB and every draft step reads it.

- **Answers.** With the same drafts the patched build answered byte for byte as the pinned one, 512 tokens of each model. The draft vocabulary
  changes the drafts and so the size of the verification batches, on which llama.cpp's answers depend, as they do between drafts of 3 and 2.
- **The order of the draft vocabulary matters.** The first N ids lose Italian: many common Italian words have ids above 151000, and an
  Italian prompt got 2 % slower. The ids of the model's own answers first, then those of public text, gave +4 to +14 % on every
  prompt. 32768 ids gained less on new prose, 80000 no more than 65536.
- **Tried and dropped:** MMVQ for one column on AMD (no gain); 2, 4 or 8 rows per workgroup for the 4-column Q8_0 mat-vec (290.3, 281.3 and
  270.1 against 297.3 tok/s with 1); `GGML_VK_DISABLE_MMVQ` (slower).

## Qwen3.8-Flash-Next on Strata

A MoE model with per-layer embeddings whose experts are larger than the card. Two files were measured, both with `--kv q4_0`:

| | `UD-Q4_K_XL` | ISTA-DASLab `GSQ-RCO IQ3_XXS` |
|---|---|---|
| Model files | 103.7 GiB | 70.6 GiB (40 GiB of experts, a 26.8 GiB per-layer embedding table) |
| Where the experts are | 13.4 GiB in VRAM, 46 GiB in RAM, 12.3 GiB on the SATA disk | 13.64 GiB in VRAM, 26.33 GiB in RAM, none on the disk |
| Context | 131072 | 262144 |
| Start, launcher request to ready | 147, 159 s | 108, 107 s |
| RAM available after the start | 7.8, 6.9 GiB | 24.4, 24.4 GiB |
| Fresh 1562-token prompts | 57 to 64 tok/s | 1066 to 1240 tok/s |
| Fresh 8183-token prompt | 168, 184 tok/s | 1802, 1791 tok/s |
| 128-token answers, median (min to max) of 12 | 12.2 (9.3 to 15.9) tok/s | 70.4 (56.7 to 76.6) tok/s |
| Read from the disk per answer | 4.7 to 7.7 GB | 6 to 12 MB |

**The lesson: a file whose experts all fit in VRAM and RAM is worth more than any switch.** A token routes 480 experts (10 in each of 48
layers), and every one found on the SATA disk costs about 7 ms at 0.45 GB/s. The larger file read its prompts below 200 tok/s, so a coding
agent's first request of about 11,300 tokens waited about a minute. The authors give the IQ3_XXS 99.4 % of the BF16 model's average on
three public benchmarks; that was not measured here.

All later sections of this model use the IQ3_XXS file.

### The file tier: through the file cache or direct

For a file that does not fit, Strata reads the missing experts through the OS file cache or around it (`O_DIRECT`,
`STRATA_UNBUFFERED_LOAD=1`). Eight starts with `UD-Q4_K_XL`, back to back:

| | through the file cache (3 starts) | direct (4 starts) |
|---|---|---|
| fresh 1562-token prompts | 123 to 149 s (10.5 to 12.7 tok/s) | 49 to 57 s (27.6 to 32.0 tok/s) |
| fresh 8183-token prompt | not finished: the server ended it after 464 s without progress | 80, 82, 83 s (99 to 102 tok/s) |
| read from the disk per 1562-token prompt | 29 to 66 GB for 23 to 24 GB of experts | 23 to 24 GB |
| 128-token answers to fresh prompts, tok/s | 5.1 for the first, 5.9 | 2.7 to 2.9 for the first; median 4.7 for the others |

- Through the file cache the OS read 1.2 to 2.7 times the bytes that the engine asked for. Direct reads read prompts 2.2 to 3 times faster and
  decode about 20 % slower (45 % for the first answer), because the file cache keeps what the prompt has just read.
- `STRATA_READ_AHEAD=0` (one start) loaded in 253 s instead of about 120, and its first long prompt stopped at layer 22.
- The launcher suggests direct reads (`file_tier: direct`) when its estimate puts experts on the disk
  ([multi-engine.md](multi-engine.md#suggested-configuration)).

### Context and RAM budget

The same file, direct reads, six starts back to back:

| `--max-context`, budget | experts in VRAM | RAM available after the start | 8183-token prompt | 128-token answers, tok/s |
|---|---|---|---|---|
| 262144, 32 GiB (2 starts) | 12.26 GiB | 21.5 GiB | 77 s | 2.8 to 6.3 |
| 65536, 32 GiB | 13.99 GiB | 21.5 GiB | 73 s | 3.3 to 6.1 |
| 65536, 44 GiB (2 starts) | 13.99 GiB | 9.2 GiB | 48, 50 s | 8.3 to 14.1 |
| 32768, 48 GiB | 14.27 GiB | 5.2 GiB | 41 s | 13.0 to 19.3 |

**The RAM budget decides, the context hardly.** From 32 to 44 GiB the answers came twice as fast, 48 GiB added 40 %. The shorter context (590
more expert slots) gave about 10 %. The engine needs about 4.3 GiB of RAM beside its budget. When experts are read from the disk the launcher
therefore takes MemAvailable less 10 GiB and a context of at most 131072 tokens.

### Context past 262144 tokens

The model was trained on 262144 tokens. Strata extends that with YaRN (`--rope-scaling yarn --rope-scale <context / 262144>`), which its authors
call experimental and which changes every position, short prompts too. With the 4-bit K/V and the MTP drafter each token of context costs 9,431
bytes of VRAM; with K/V streaming (`--kv-resident N`) 1,815 bytes of VRAM and 7,488 of page-locked RAM.

| | 262144 | 524288, YaRN 2 | 1048576, YaRN 4 | 1048576, YaRN 4, `--kv-resident 32768` |
|---|---|---|---|---|
| experts in VRAM | 13.64 GiB | 11.33 GiB | 6.73 GiB | 13.94 GiB |
| 128-token answers, tok/s, median of 6 | 67.0, 68.5 | 63.7 | 52.5 | 65.1 |
| 194,978-token prompt | 1516, 1499 tok/s; code word found | 130.8 s; found | 145.3 s; found | 131.1 s; found |
| longer prompt | | 392,024 tokens at 1201 tok/s; found | 920,720 tokens at 693 tok/s; found | 920,720 tokens at 737 tok/s; found |
| the 9-token answer after it, tok/s | | 43.3 | 18.3 | 21.8 |

- With the K/V in VRAM a longer context leaves fewer experts there: 6 % slower at 524288 tokens, 22 % at 1048576. **K/V streaming keeps the speed**:
  at 524288 tokens with 32768 resident cells the median was 70.3 tok/s against 69.8 at 262144 (12 answers each), for 2.9 GiB of RAM.
- Past half a million tokens the context itself is slow: a prompt of 921K tokens took 20 to 22 minutes.
- A code word that is found does not show that the quality holds. The model's paper gives 93.0 on 8-needle MRCR at 256K, 40.5 at 512K, 26.4 at 1M.
- Close to the limit: 519,444 tokens of prompt read at 1164.6 tok/s, the code word found, a follow-up of 47 tokens at 48.6 tok/s.

## Where a Flash-Next decode window goes

A window verifies 2.3 to 2.9 rows and yields about 2 tokens. With `STRATA_VERIFY_PROFILE=1` (about 7 % slower) it took 29.6 to 31.7 ms:

| Part of a window | ms | share |
|---|---|---|
| GDN mixers, 36 layers | 4.42 | 14 % |
| QSA mixers, 12 layers | 3.51 | 11 % |
| Routed experts on the card, shared expert, combine | 6.89 | 22 % |
| Hyper-connection reads and router | 5.97 | 19 % |
| The card waiting for missed experts (plan, PCIe, CPU) | 3.72 | 12 % |
| Head | 0.99 | 3 % |
| MTP draft | 2.57 | 8 % |
| Host work between windows, gaps between layers | 2.59 | 8 % |

**The window does not use the card's bandwidth.** It reads about 5.05 GB plus 437 MB for the head: 231 GB/s over the work outside the waits, a
quarter of the nominal 960. Most of a window is the fixed cost of about a thousand short GPU steps; about 12 us of each expert call do not shrink with
fewer experts.

A second card was only estimated from these figures, never measured: tensor parallelism 1.16 to 1.28 times the decode speed, the experts alone
split between the cards 1.15 to 1.20 times. Upstream measured a layer split 15 to 17 % slower than one card that held every expert.

## Strata's exact speed switches and the asynchronous tier

Strata's table of exact switches for `gfx1151`, less `STRATA_GDN_SPLIT` (which lengthened the GDN step from 0.45 to 0.63 ms), and
`--adapt-async 1`. The answers to three frozen prompts were byte-identical in the reproducible mode
([engines/README.md](../engines/README.md#how-to-verify-a-change)). Four starts, old, new, new, old:

| | Old | New |
|---|---|---|
| 8183-token prompt | 4.58, 4.56 s | 4.02, 4.01 s |
| 1562-token prompts | 1103-1246 tok/s | 1149-1311 tok/s |
| Decode window, last 4 answers | 27.9, 28.6 ms | 26.3, 26.7 ms |
| 128-token answers, median of 6 | 68.6, 68.8 tok/s | 75.0, 78.3 tok/s |

- `STRATA_PREFILL_CPU_SHARE=auto` makes two starts answer differently, but without it 1562-token prompts read 24 % slower: it stays on.
- **No gain** (one start each): `STRATA_SH_STREAM=1`, `--mtp-q4 all`, `HSA_ENABLE_INTERRUPT=0` (+1.3 %), `--spec-min-p` 0.3 (-3 %) and 0.7 (+0.6 %),
  `--spec 6` (+1 %), `--lookup-chain 3` (+4 %, within the spread).

## The PCIe share of missed experts

The card reads the share `--pcie-frac` of the experts that miss VRAM over PCIe, the CPU computes the rest. The engine's own rule gives 0.55 here.
Work-like greedy prompts, one start for each figure:

| `--pcie-frac` | 0.55 | 0.45 | 0.35 | 0.25 | 0.15 | 0.10 | 0.05 | 0 |
|---|---|---|---|---|---|---|---|---|
| tok/s | 90.2, 89.0 | 93.9 | 95.0 | 102.7 | 104.6, 105.3, 99.6 | 103.9 | 104.9 | 101.6 |

On a 16-core CPU a missed expert costs less on the CPU than its 1.66 MiB copy over PCIe while the card waits. Everything from 0 to 0.15 is within
the noise. Checked with four starts, 0.55, 0.1, 0.1, 0.55: work prompts 90.0 and 87.3 against 103.0 and 101.2 tok/s, prompt reading the same. The configuration
key is `strata.pcie_frac` (`null` keeps the engine's rule); this machine sets 0.1.

## Exact switches, second round

Each switch first had one start in the reproducible mode, and all answers were byte-identical. Then four starts, old, new, new, old, on work
prompts. The fit is ms per window = task + β · new + γ1 · T + γ2 · CPU experts, and a switch was adopted only if β + 2 SE < 0; the SE includes the 0.062
ms by which two starts of one configuration differ as a whole.

| Change | β, ms per window | tok/s, old / new | Verdict |
|---|---|---|---|
| `STRATA_DF_QB_Q4=1` | -1.04 ± 0.10 | 102.6, 102.7 / 105.5, 106.0 | adopted |
| `STRATA_LOOKAHEAD=0` (the prefetch, off when the RAM copy is whole) | -0.64 ± 0.12 | 106.4, 104.0 / 108.2, 108.8 | adopted |
| `--pcie-mode direct` (with a PCIe share of 0.15 or less) | -0.41 ± 0.07 | 103.7, 107.7 / 106.3, 105.3 | adopted |
| `STRATA_VERIFY_QDEDUP=1` | -0.08 ± 0.07 | 107.7, 104.4 / 104.1, 106.3 | no difference |
| `STRATA_DF_PLE=1` | -0.01 ± 0.08 | 104.4, 106.4 / 104.4, 104.8 | no difference |
| `STRATA_DF_BRANCH=1` | +0.37 ± 0.09 | 104.7, 106.6 / 104.7, 103.5 | slower: forks and joins cost more than the overlap returns |

The round together made the window 2.28 ± 0.13 ms shorter (7 %): 102.7 and 102.6 against 108.9 and 112.9 tok/s on work prompts. An 8183-token prompt read
25 to 155 ms slower, because the engine parks the previous conversation first (next section).

## Switching between conversations

Strata parks a conversation in RAM when a request switches to another one (`--conversation-cache-mib`) and restores it when its prompt comes
back. Two conversations of about 20K tokens that share an 11K-token system prompt, alternating:

| | Without | With | With | Without |
|---|---|---|---|---|
| The four requests that come back to the other conversation | 22.0 s | 5.3 s | 4.5 s | 22.6 s |

- Without the cache each switch read 7.9K to 10K tokens again. With it a switch parked in 40 to 310 ms, restored in 19 to 60 ms (580 for the first
  after a start) and read about 25 new tokens. The answers were byte-identical in the reproducible mode.
- A parked conversation of 19K to 21K tokens held 0.53 to 1.28 GB; even one of 55 tokens holds 237 MB (the recurrent states).
- Every request that starts a new conversation first parks the previous one: 18 to 137 ms.

## Ports from upstream Strata 0.2.10 (2026-11-03)

- **`STRATA_HC_UPMIX=1` with 256 tokens a block: adopted.** A 32K prompt read in 17054 to 17304 ms against 17375 to 18217. It sums in another
  order: a mixed relative RMS of at most 3.5e-7, a first-token KL of 0.00003 to 0.00025 nats, the same top token (4 of 4).
- **DFlash2, a block drafter of 5 layers: adopted** in the place of the MTP layer. Work prompts 117.9 and 119.6 tok/s against 111.3, 111.6 and 108.9;
  new code 118.8 to 134.2 against 108.4 to 112.8; the answer after a 16K prompt +8.5 %, after a 32K prompt +14 %. With the same expert cache a greedy
  answer was byte-identical to the MTP layer's.
- **`STRATA_KVA` (approximate reading of layers 36 to 47): dropped.** A 16K prompt read 8 % faster and a 32K one 14 %, but the answers after them decoded 13 % and 5 %
  slower, because drafts are accepted less often. The time saved is lost within about 460 answer tokens, and the approximated cells stay in the conversation.
- A PCIe share of 0.15 (upstream's default for `gfx12`) brought nothing over 0.1.

## Claude Code on Flash-Next: the context and the swap (2026-11-07)

A coding agent sends prompts of 29,000 to 37,000 tokens: its system prompt and tool definitions are about 29,000 alone. It answered at 23 and 8 tok/s once.
Three causes:

- **A monitor on the card** takes 3 GiB of VRAM from the plan, and the context fell from 524288 to 131072 tokens.
- **The launcher counted the running engine against itself.** Now every decision adds the running engine's memory back to MemAvailable.
- **The engine was in swap.** With `strata_ram_left_gib` 20 and a conversation cache of 8192 MiB, MemAvailable fell from about 20 GB to 1.9 GB during long
  prompts, and 1.2 GB of the engine was in zram: a decode step that touches a swapped page waits for its decompression.

| Engine start | Prompt tokens (reused) | Prompt reading | Decode |
|---|---|---|---|
| budget 30, cache 8192 | 30375 (16384) | 397.8 tok/s | 44.0 tok/s |
| the same, later | 31811 (16384) | 659.7 tok/s | 22.7 tok/s |
| budget 27, cache 4096 | 36939 (0) | 1170.6 tok/s | 84.5 tok/s |
| the same, a test prompt | 24126 (0) | 1608.2 tok/s | 40.3 tok/s |

These are single requests, not a controlled comparison. The settings that ended the swap are `strata_ram_left_gib` 24 (the default) and
`strata_conversation_cache_mib` 4096. **`vm.swappiness=10` made it worse**: the kernel gave up the file cache instead, a prompt read 54 to 66 GB from the
disk for 20 GB of experts, and decode fell to 5.0 and 19.0 tok/s. Check with `VmSwap` in `/proc/<pid>/status` and the `si`/`so` columns of `vmstat 1`.

Not explained: during a prompt of 24,000 tokens the RAM in use rises by about 19 GiB and falls again after it.

## Claude Code and the prompt cache (2026-11-07)

**A proxy must not move text to the front of a prompt.** Claude Code sends system messages in the middle of a conversation (its environment, a reminder after
each tool result). The proxy moved them into the `system` field, so the start of the prompt changed on every request and nothing was reused. Now such a
message becomes a user message where it is (`proxy.late_system_to_user`), and each request extends the one before. Two measured sessions each:

| | Moved into the system prompt | Left in place |
|---|---|---|
| Requests after the first: prompt tokens reused | 0 | 97.5 to 99.4 % |
| Their prompt reading | 7,982 to 8,504 ms | 355 to 761 ms |
| Session | 29.8 s and 30.8 s (4 requests each) | 8.6 s (4 requests) and 12.3 s (7 requests) |

The sessions decoded different text, and after the first request the new arm decoded slower (117.0 against 133.2 tok/s). A replay of the same requests with the cache on
and off showed no slowdown from the reuse (105.5 against 104.2 tok/s).

**RAM that nothing owns.** After an engine had run on the integrated GPU, about 22.7 GiB of RAM was in no counter of `/proc/meminfo`, and the next Strata start
planned with what was left (a 131,072-token context, reads from the model file). `sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` gave it back.

## Answer quality for agentic coding: sampling, tool values, YaRN, K/V (2026-11-10)

22 one-turn tool calls in the shapes of Claude Code and opencode, 9 coding problems with tests, 5 multi-turn bug fixes, and the retrieval of 4 codes among
look-alikes at 30K to 394K tokens:

| Arm | Tools /22 | Code /9 | Agent /5 | Long /16 |
|---|---|---|---|---|
| greedy | 19 | 6 | 5 | 15 |
| greedy again, with typed tool values | 20 | 7 | - | - |
| temperature 1.0, top_p 0.95, top_k 20 (the file's own values), seed 1 | 22 | 7 | 5 | - |
| the same, seed 2, typed tool values | 20 | 8 | 5 | - |
| no YaRN (262144), q4_0, seed 1 | 19 | - | 4 | 11/12 to 240K |
| int8 K/V (262144, no YaRN), seed 1 | 21 | - | 5 | 10/12 to 240K |

- Greedy thinking ran into repetition loops up to the token cap on 5 of 18 coding attempts, sampled thinking on 2 of 18. Sampling is slower: 98.0 and 97.7 tok/s against
  114.0 and 103.0, because fewer drafts are accepted (66 % against 86 and 75 %).
- Every miss of the long-context test was a refusal, not a wrong code. YaRN 2 found all four codes at 394K tokens.
- int8 K/V decodes as fast as q4_0 (89.9, 90.1 against 88.5, 92.0) but does not leave room for 524288 tokens.

## Strata speed and GPU queue evictions (2026-11-10/11)

Measured on firemine's fork of Strata. What of it is still true on upstream's engine is said in each point.

- **`GPU_PINNED_MIN_XFER_SIZE=1048576`: adopted, still passed.** Unset, ROCclr locks every pageable copy over 1 MiB in place (32 MiB pieces). The parking
  and restoring of a conversation then cost one eviction of all the engine's queues per request, 10 to 50 ms each: 55 to 57 in 49 requests, 27 in 28 in a
  second series. With the variable: 1 in 48, and 0 in 28; decode +1.0 % median paired (worst -6.9 %).
- **`HSA_ENABLE_SDMA=0`: rejected**, decode -4.5 %. `ROCR_VISIBLE_DEVICES` has no effect on the evictions.
- **`STRATA_PF_FUSED=1`** (fused prompt experts) reads fresh prompts of 8K to 32K tokens 10 to 15 % faster with a first-token KL of at most 0.00024 nats. On the
  fork a fresh prompt of 296,635 tokens **aborted in 3 of 6 runs** with libstdc++'s `Assertion '__n < this->size()' failed`. The fault is in ROCr 7.2.4
  (`BlitSdma::PendingBytes()`: an index out of range when the SDMA read pointer sits at one ring offset), not in Strata. Upstream has the fused path
  on by default, and six reads of about 300,000 tokens ended without an abort there ([below](#prompts-of-about-300000-tokens-series-l-and-l2)). The same
  abort ended one arm of strata-nemochonk on 2026-12-30. overgear runs an arm that ended so once more.
- **Sampled requests** (temperature 1.0, top_p 0.95, top_k 20) lost 16 % on long answers with thinking, because the drafter's argmax drafts are kept less often.
  Rejection sampling of the drafts and a draft gate of their own (`--draft-conf-sampled 0.3`) gave back about 10 % on the fork. Upstream has neither
  and is faster all the same ([below](#sampled-requests-series-s)).
- **A decode top-k split over 32 workgroups** took 33.71 to 32.17 ms per window after a 296K prompt and 42.68 to 39.19 ms after 400K: decode after the prompt 79.1 to 82.9 and
  68.2 to 74.2 tok/s, with the same answers. No measurable difference at a short context. It was a change of the fork.
- **No gain:** DFlash2 with `--spec 8`, `--draft-conf` 0.3 and 0.7; `STRATA_PA_FAST`, `STRATA_DF2_FORK`, `STRATA_DF2_PRIO`; `STRATA_VERIFY_DEVICE_PLAN` (slower and not exact here);
  a softer or Gumbel-coupled draft distribution; a page-locked bounce buffer for the cache's copies (it removed the locks in a microbenchmark, but
  evictions came back in two engine arms from a source that was not found).
- With the monitor on the card the expert cache fell from 10,743 to 9,317 slots and greedy decode from 94.4 to 85.8 tok/s.

## Strata upstream 0.2.21 against the fork (2026-11-24/25)

firemine kept a fork of Strata until 2026-11-24. This comparison ended it: upstream v0.2.21 won on the same files and arguments, and the launcher now runs a pinned
upstream commit with a few patches (`scripts/strata-patches`).

### What ran

One fresh engine per arm, in the order fork, upstream, upstream, fork; the file cache of the model dropped before each; the card empty and the disk idle. The
same IQ3_XXS shards, packs, expert profile and 105-row hipBLASLt table for both; context 524288 with YaRN; `--resident-budget-gib` 27 or 28. The prompts are
fresh synthetic code of 8,183, 16,733 and 33,833 tokens; the decode probe is six greedy requests with fixed texts (prose with thinking, new code, a rewrite of a
100-line file, two of each).

### Prompts (greedy, series `main`)

| Prompt | Fork, tok/s: median (range) | Upstream | Median |
|---|---|---|---|
| 8,183 tokens | 1953.5 (1856.8 to 2022.6) | 2269.0 (1985.1 to 2352.0) | **+16.2 %** |
| 16,733 tokens | 1974.3 (1965.6 to 1989.2) | 2540.2 (1417.7 to 2735.3) | **+28.7 %** |
| 33,833 tokens | 1988.3 (1978.9 to 2008.7) | 2729.0 (2704.9 to 2770.4) | **+37.3 %** |

Upstream's worst reads all hold a driver pause ([below](#the-kfd-eviction-pauses)); the fork's reads are flat.

### Decode (greedy)

| Task | Fork, tok/s: median (range), 12 requests a task | Upstream | |
|---|---|---|---|
| prose with thinking | 80.5 (77.0 to 85.4) | 86.2 (82.5 to 92.1) | +7.1 % |
| new code | 133.0 (124.1 to 138.4) | 149.0 (138.8 to 151.9) | +12.0 % |
| file rewrite | 164.2 (161.0 to 165.5) | 177.6 (170.8 to 179.6) | +8.2 % |

A first series with 4 requests a task gave -1.1, +8.5 and +5.8 %; the difference on prose between the two series was not explained. The drafts accepted are the same: the gain is
a shorter window, -2.27 ms (SE 0.20) of about 30.6.

### Where upstream's prompt gain comes from (32K, arms of `attr`)

One default off at a time; the effects do not add up:

| Arm | 32K prompt, tok/s | Against upstream |
|---|---|---|
| upstream | 2749.9 | |
| `STRATA_GFX11_CHUNK=0` (chunks of 8192 instead of up to 32768) | 2278.7 | -17 % |
| `STRATA_GFX11_WMMA_DEFAULTS=0` (the ten matrix-core switches) | 2445.8 | -11 % |
| without this repository's hipBLASLt table | 2131.5 | -22 % |

`STRATA_PF_FUSED` and `STRATA_HC_Q8` change bits; `strata.env: {"STRATA_HC_Q8": "0", "STRATA_PF_FUSED": "0"}` turns them off.

### Quality: first-token KL against the fork (series `K`, `K2`, `T2`, 2026-11-25)

34 frozen prompts (chat, code, documents of 8K to 47K tokens), KL in nats. In the reproducible mode each engine repeats its own dumps byte for byte.

| Reference -> test | Mean | Max | Top-1 same |
|---|---|---|---|
| fork -> upstream default | 0.0139 | 0.110 | 100 % |
| fork -> upstream with everything non-exact off | 0.0120 | 0.143 | 100 % |
| fork -> upstream with `HC_Q8=0 PF_FUSED=0` | 0.0083 | 0.068 | 100 % |

Turning the non-exact switches off does not bring the engines together, so upstream's defaults stay. KL measures disagreement, not accuracy: there is no
independent reference of the whole model here. Upstream in production mode varies from start to start (mean 0.0019). `STRATA_NO_MMVQ_ROWS2=1` is exact and gave no measured
difference on upstream; `STRATA_HCD_EXACT=1` does nothing on this card.

### Sampled requests (series `S`)

Temperature 0.55, six answers a task: prose 75.5 against 82.7 tok/s (+9.5 %), new code 128.3 against 137.4 (+7.1 %), the rewrite 161.3 against 175.5 (+8.8 %). Upstream lost nothing
under sampling.

### Prompts of about 300,000 tokens (series `L` and `L2`)

Three fresh prompts of 327,434 tokens and three of 295,934 on upstream, with the fused path on: 2153 to 2313 tok/s, 128.0 to 150.8 s a prompt, **no abort in 6 reads**. That
leaves a rate of up to 39 % per read possible (95 % bound). `strata.env: {"STRATA_PF_FUSED": "0"}` is the way back. MemAvailable stayed at 15.0 GiB or more.

### The KFD eviction pauses

Upstream's engine logs "the graphics driver paused the GPU for N ms ... while Linux moved memory the GPU uses". **N counts the two KFD nodes, so the pause is N/2.**

- Reads of about 300,000 tokens lose 10.4 and 10.8 % of their time to it, short prompt probes 4 to 14 %. It was in all 8 upstream arms that had the counter, in none of 5 fork arms.
- **The cause: transparent huge pages and compaction.** The engine faults in a fresh vector of about 112 MiB as huge pages, the kernel compacts memory that the card maps, and
  the driver evicts all the engine's queues. 15 of 15 bursts of compaction were followed by an eviction, 0 of 11 bursts without compaction. THP off for the engine left 0 to 4 s of
  pauses a run instead of 12 to 50 s and cost 0.28 ms a window.
- **It explains most of the spread between starts.** In one series of seven starts, 4 to 23 pauses a start (9.2 to 85.5 s) spread the suite's runs from 25.6 to 108.1 tok/s.
  Count the pauses in the engine log before you blame a change.
- **A patch that asked for normal pages (`STRATA_CKPT_NOTHP`) was rejected.** Fewer pauses in most starts, but over 6 + 6 starts two reads of a 96K prompt took 61.4 and 65.7 s
  against a median of 41.8, and one start ended after a page allocation failure in the kernel. Not tried, because it needs root: THP `madvise` for the whole system, or a higher `ulimit -l`.

### Memory, short prompts, and what was not checked

- Upstream leaves 2 to 3 GiB less MemAvailable after the start than the fork did.
- A conversation under 1024 tokens is not parked (`--conversation-cache-min-tokens 1024`): its prompt is read again, 229 to 508 ms.
- Not checked: the decode speed after a 300K-token prompt on upstream, and the quality of the sampled answers.

### Decision and the calibration

The launcher's calibration on upstream: 108.8 tok/s (98.9 to 110.7), time to first token 53 ms, against 94.7 (87.8 to 96.8) on the fork. The two are two weeks apart: the
alternated series above is the comparison to trust.

## Residency-biased routing on Flash-Next (`STRATA_ROUTE_PRIOR`, 2026-11-29)

An opt-in of upstream: after the router, the experts are picked again with a bonus lambda for those that are already in VRAM. **It changes the answers.** Four off starts, two starts per
lambda; the quality is measured against off in the reproducible mode, on 25 prompts. The gate was set before the runs: a mean first-token KL of at most 0.01 and
a per-position top-1 of at least 97 %.

| lambda | decode, tok/s | against off | expert hit rate | first-token KL, mean | per-position top-1 | gate |
|---|---|---|---|---|---|---|
| off | 144.6 | 1 | 85.2 % | 0 | 100 % | |
| 0.1 | 153.9 | 1.064 | 89.1 % | 0.0052 | 98.67 % | passes |
| 0.2 | 155.2 | 1.074 | 92.0 % | 0.0087 | 98.12 % | passes, narrowly |
| 0.3 | 160.1 | 1.107 | 94.0 % | 0.0127 | 97.84 % | fails |
| 0.5 | 162.2 | 1.122 | 96.3 % | 0.0323 | 97.47 % | fails |
| 1.0 | 162.9 | 1.127 | 98.6 % | 0.0502 | 95.36 % | fails |
| 1.5 | 162.6 | 1.125 | 99.3 % | 0.0906 | 92.24 % | fails |

- The gain stops at 0.5, the damage does not. Short chat prompts take the most damage, tool-call JSON none.
- It pays on code (7 to 10 %) and edits (5 to 12 %), not on prose: on the `quick` suite 0.1 is 5.5 % slower (101.4 against 107.3), and the first run of a start can wait up to 3.52 s for its first
  token, because the engine skips its window warm-up while the prior is on.
- It is off in the launcher. `strata.env: {"STRATA_ROUTE_PRIOR": "0.1"}` turns it on.

## Pictures on Flash-Next (2026-11-30)

Upstream's picture reader on the CPU (`build-strata/vision/bin/strata-vision`) with the model's mmproj file ([multi-engine.md](multi-engine.md#pictures)).

- A 640x360 picture: the first request takes 4.5 to 5.3 s (the reader starts in about 3 s), the same picture again 0.4 to 0.5 s.
- **Small text needs a larger limit.** On a 1568x882 terminal screenshot, 300 tokens per picture (the server's default) gave 4 of 7 lines right, 1,024 gave 7 of 7. The launcher passes 1,024
  (`strata.vision_max_tokens`); a new picture then takes about 3 to 4 s of CPU.
- The reader holds 942 MiB while it runs and stops 120 s after the last picture. Without a picture, vision costs 5 of 10,796 expert slots and no decode speed that could be seen in a spread of about 10 %.

## Qwen3.8-Flash-Next on Strata: the speed history

| Step | `quick`, tok/s | What gave it |
|---|---|---|
| `UD-Q4_K_XL`, 12.3 GiB of experts on the SATA disk | 20.9 | |
| IQ3_XXS, every expert in VRAM or RAM | 74.6 | the file |
| after the two rounds of exact switches | 95.0, 96.3 | `--pcie-frac 0.1`, `--adapt-async 1`, `STRATA_DF_QB_Q4`, `--pcie-mode direct`, the look-ahead off |
| DFlash2 and the merges after it (still the fork) | 93.2, 94.7 | more on work prompts (117.9, 119.6 against 111.3, 111.6) |
| upstream v0.2.21 | 108.8 | RDNA3 kernels, larger chunks |
| upstream v0.2.23 with the route prior at 0.1 | 99.2 | the prior is slower on this suite and faster on code |

Never measured on it: the answers against an independent reference of the whole model, YaRN against no YaRN at a short context, the cost of the 305 W cap.

## Qwen4-35B-A3B on llama.cpp: HIP takes more VRAM than Vulkan (2026-12-04)

Vulkan places the buffers that do not fit in system memory (GTT) without a word; HIP's allocation fails and the server ends. So a configuration that fits by Vulkan's figures may
not start on HIP. Q4_K_M (20,695 MiB on the card), `-ub 512`, one run per row:

| `-c` | Vulkan | HIP | HIP less Vulkan |
|---|---|---|---|
| 32768: VRAM at ready | 21,738 MiB | 22,403 MiB | +665 MiB |
| 32768: after the first request | 21,745 MiB | 22,819 MiB | +1075 MiB |
| 32768: compute buffers, target + MTP draft | 147.76 + 105.03 MiB | 191.89 + 181.00 MiB | +120 MiB |
| 262144: the draft context's compute buffer | 575 MiB (extrapolated) | 1056.75 MiB: out of memory, no server | 1.8 times |

This gave `llama_hip_workspace_mib` 965 and `llama_hip_compute_bytes_per_token` 1900 ([multi-engine.md](multi-engine.md#llamacpp-memory-per-context-token)). No HIP start at a context over 32768 that
works was measured.

## Qwen4-35B-A3B on llama.cpp and Strata (2026-12-04)

The model: 40 layers (30 Gated DeltaNet, 10 QSA sparse attention with an indexer), an MTP block, 256 experts top-8, 4 hyper-connection streams, a per-layer n-gram embedding table (PLE)
that both engines read on the host, a trained context of 1,048,576 tokens. The workloads of this and the later sections:

- **W1** the calibration prompt, **W2** Italian prose, **W3** a 4K-token prompt, **W4** a 64K-token prompt and then 128 tokens, **W5** a code prompt;
- **u2**, **u5**: ten prompts each, Italian prose and code, that the engine has not read before; **w4**: a prompt of about 89,000 tokens; **cc**: frozen requests of a coding agent.

A repeated frozen prompt flatters code by about 25 %: u2, u5 and cc are the figures to trust.

### The model and its files

KL against the 8-bit file with the same edit of the weights (`llama-perplexity`, Italian, English and code):

| File | Mean KLD | Same top token | PPL ratio |
|---|---|---|---|
| the 8-bit file without the edit | 0.0124 | 96.38 % | 0.999 |
| `UD-IQ4_XS` | 0.0491 | 93.09 % | 1.005 |
| `UD-Q3_K_XL` | 0.0581 | 92.14 % | 1.008 |
| `UD-IQ3_S` | 0.0729 | 91.44 % | 1.022 |
| a published `Q4_K_M` with the same kind of edit | 0.0824 | 90.90 % | 1.013 |

Quantizing from the 8-bit file with per-tensor types and an importance matrix gave 3-bit files that are nearer to it than the published 4-bit file.

### llama.cpp: context, quantization, ubatch, drafts

- **Memory per context token** (stock build, `-ub 512`): 5760 B of K/V, 1440 B of indexer keys, 720 B for the MTP layer and about 4.3 KB of compute buffers that grow with the context: 12.2 KB in all. An
  estimate from the K/V alone (6336 B) is half of it. Past the card's memory Vulkan spills into GTT, and decode falls to 72 tok/s.
- **Decode barely depends on the file**: Q4_K_M, IQ4_XS, Q3_K_XL and IQ3_S gave 174.7 to 186.6 tok/s on W1 at 131072 tokens. The window is bound by the number of dispatches, not by bandwidth.
- **`-ub`**: 128 read a 4K prompt 37 to 40 % slower than 512, with the same decode. A smaller ubatch frees VRAM: at 524288 tokens `UD-IQ3_S` spills 2.1 GB at `-ub 512` (W4 85 tok/s) and fits at `-ub 256` (W4 136.4,
  135.8), which reads a 64K prompt at 1138 to 1142 tok/s.
- **1,048,576 tokens** fit only with experts in RAM: W1 86.5, W2 52.7, half the speed of 524288 on the card. The 8-bit file, experts in RAM: 40.7 / 25.3 at 524288.
- **One MTP draft is best on this model**: W1 176.9 to 180.5 and W2 141.7 to 155.3 with 1 draft, 173.3 to 174.0 and 124.8 to 128.4 with 2. The launcher drafts 1 (`llama_mtp_draft_tokens`) since then.

### Vulkan decode fusions (patches 0009 to 0034)

A decode token of `UD-IQ3_S` took 2157 dispatches, most of them small. Three rounds of fusions, each commit with answers, logprobs and draft counts identical to the build without it:

| Round | Dispatches | Barriers | W1, tok/s | W2, tok/s |
|---|---|---|---|---|
| first (no draft vocabulary) | 2157 -> 1749 a token | | 174.1 -> 182.6 | 150.9 -> 159.5 |
| second (0020 to 0026), two-token verification graph | 2139 -> 1843 | 1461 -> 1085 | 189.7 -> 205.2 | 162.9 -> 176.2 |
| third (0027 to 0034) | 1843 -> 1645 | 1085 -> 945 | +2.25 to +3.2 % | +2.3 to +2.4 % |

**A barrier costs more than a dispatch.** The third round removed many dispatches and few barriers, and gained little. After the second round one start gave W1 209.0, W2 179.5 and W4 154 tok/s at 524288 tokens.

### The RadixArk DFlash2 drafter on llama.cpp

At first the drafter was accepted at 0.21 / 0.05 (W1 / W2) and was slower than one MTP draft. The cause: llama.cpp handed it the mean of the four hyper-connection streams, but it was trained on the
layer's hyper-connection read. Patch 0035 passes the right tensor and 0036 fixes the converter: on code the acceptance length went to 5.4 to 5.7 (one layer off: 2.5). **Check which tensor a drafter was trained on
before you call it bad.** At 524288 tokens, acceptance length in brackets:

| Drafter | W1 | W2 Italian | W5 code | W4 64K |
|---|---|---|---|---|
| MTP, 1 draft (the default) | 206.9 to 207.3 (1.81) | 170.9 to 178.3 (1.53) | 220.2 to 221.7 (1.95) | 165.2 to 168.0 |
| DFlash2 Q8_0, n=2 | 223.8 (2.38) | 140.4 (1.45) | 264.9 (2.81) | 174.8 |
| DFlash2 Q8_0, n=3 | 215.3 (2.52) | 132.6 (1.50) | **303.8** (3.57) | 156.9 |
| DFlash2 Q8_0, n=7 | 175.3 (3.23) | 84.4 (1.49) | 301.5 (5.67) | 111.8 |

A round costs 8.6 to 9.0 ms with one MTP draft and 10.3 to 19.2 ms with DFlash2, so a block drafter wins only where its acceptance length is more than about twice the MTP layer's: on code, not on Italian prose.

### Strata v0.2.26 (q4_lite)

A build of Strata with `-DSTRATA_GEOMETRY=q4_lite` (engine `strata-q4`), 524288 tokens, MTP `--spec 4 --spec-min-p 0.5`:

| File | W1 | W2 |
|---|---|---|
| `UD-Q3_K_XL`, every expert in VRAM | 160.9, 159.7 | 133.0, 133.1 |
| `UD-Q8_K_XL`, 4961 of 10240 experts in VRAM, the rest pinned in RAM | 116.4, 109.1 | 80.5, 81.7 |

**Which engine:** a file that fits the card is faster on llama.cpp with the fusions (209 / 179.5); the 8-bit file, which does not fit, is three times faster on Strata than on llama.cpp with experts in RAM. Other values of `--spec` (2, 6), of the draft
`min-p` (0.3, 0.7), `--ple-io ram` and `STRATA_ARENA_MMAP=1` gave no gain on the 8-bit file.

### Q8 at 1,048,576 tokens, and the PLE table (2026-12-05)

The 8-bit file runs at 1M tokens as fast as at 512K (W1 111.6, 115.6; W2 81.0, 86.5). The PLE rows (a table of 20.3 GiB) are read from the disk in each window, 2.1 to 4.3 ms of 16 to 18. **Tried and not adopted:**

- the arena as a file mapping: the stage falls, but the expert swaps from the mapped file cost as much;
- the table pinned in anonymous memory beside a full arena: the experts are pushed out of the page cache, W1 44.9 and 57.7, and one long prompt ended after a driver pause of 845 s;
- the table requantized to IQ4_NL (10.7 GiB): +23 % on Italian while it stayed in the page cache, but 7 of 14 arms lost it and gained nothing, for a KL of 0.0253.

### DFlash2, the adaptive tier and the PLE table in RAM on the Q8 (2026-12-05)

- **The resident mode is the large step** (`--resident-experts --ple-io ram --conversation-cache-mib 2048`, `STRATA_PLE_ANON_RAM=1`). The RAM copy holds only the experts that are not in VRAM (about 18.9 GiB in place of 31.88), so the exact
  table fits beside it: u2 85.0 to 108.4 tok/s, and an 89K-token prompt read in 31 to 32 s instead of 78.6. It leaves 5.67 to 7.34 GiB of MemAvailable at the lowest. It needs a pack directory without `experts.bin`.
- **`--adapt-async 1`**: code +6.8 % frozen and +4.4 % unseen, Italian inside the noise. It changes answers and passed a KL gate (below).
- **DFlash2 against MTP**: code +30 to +34 %, Italian -11 to -12 %, the long prompt equal. `--spec 8 --draft-conf 0.5`; no other value was better.
- **`--draft auto`** (both drafters in one engine) was not adopted: -6 to -8 % on code, -9.2 and -17.9 % when Italian and code alternate, and 229 to 332 fewer expert slots.
- **Numerics**: against llama.cpp on the CPU, two thirds of Strata's distance came from the `q4_0` K/V (1.25 times llama.cpp Vulkan's own distance with fp16 K/V, 1.65 to 1.87 with q4_0). Strata's warning about a trained context of 262144 comes from its own default; this
  model's 1M context is native.

### Through the launcher (2026-12-05)

Median [min-max] of three runs of the 8-bit file, started by the launcher:

| Start and workload | greedy | the model card's sampling |
|---|---|---|
| MTP, Italian, unseen | 105.9 [104.9-108.8] | 107.7 [104.2-111.7] |
| MTP, code, unseen | 133.5 [130.5-136.0] | 127.6 [122.0-132.2] |
| DFlash2, Italian, unseen | 95.2 [91.2-97.0] | 93.1 [92.7-101.5] |
| DFlash2, code, unseen | 175.9 [174.3-177.4] | 152.7 [144.6-181.6] |
| MTP at 1,048,576 tokens, Italian / code, unseen | 108.5 [108.4-109.0] / 123.3 [123.3-134.6] | - |
| DFlash2 at 1,048,576 tokens, code, unseen | 163.1 [110.9-173.4] | 124.3 [105.4-124.5] |

- Calibration: strata-q4 126.6 tok/s, llama-vulkan 43.6, llama-hip 42.1. A start takes 136 to 159 s.
- Memory: the engine holds 45.03 GiB of anonymous memory at 524288 tokens and 49.24 GiB at 1,048,576. MemAvailable falls to 10.4 GiB and 6.1 GiB during the start.
- **The KL gate of `--adapt-async 1`** (60 prompts, 3,959 positions, llama.cpp on the CPU as the reference): KL20 0.03424 against 0.03453, top-1 -0.38 points: passed. It ran one-row windows; the windows of 5 and 9 rows of real use take another kernel path and were not compared.
- **Swap bursts.** One of 15 starts put 7.7 GiB into swap in 5 s; the same start repeated did not. The cause is not known. The launcher stops such a start (`LaunchSpec.memory_guard`).

### overgear's first campaign on the Q8 at 1,048,576 tokens (2026-12-08)

`--adapt-swaps 24` is faster on code (127.7 to 136.6 tok/s, +7.0 %) and equal elsewhere: adopted. **No difference:** `--pcie-mode direct` (+2.6, +1.2 %), DFlash2 with `--draft-conf` 0.4 and 0.6. **Slower:** `STRATA_FUSE_WAIT=1` (-3.6 %),
`STRATA_FUSE_HITS=1` (-4.8 %), `--spec 2` (-8.3 %), `--spec-min-p 0.7` (-3.2 %): the fusion defaults for `gfx12` do not pay on `gfx11`. A window of 21.1 ms gives 2.04 tokens; 63 % of it is the wait for the card, 25 % the host, 8 % the drafter. Swap in use is a poor sign of
thrashing with zram and swappiness 150: idle pages go there without any pressure.

### The published 3-bit files against ours (2026-12-08)

How near is a published 3-bit file to its own 8-bit reference? Teacher-forced on the CPU, 24 prompts, each file against its own 8-bit reference:

| File | Size | KL20 (95 % interval) | Same top token | Italian: same top | Code: same top |
|---|---|---|---|---|---|
| ISTA-DASLab IQ3_XXS | 37.3 GB | 0.220 (0.146-0.304) | 87.7 % | 68.3 % | 95.2 % |
| ISTA-DASLab IQ3_S | 38.4 GB | 0.172 (0.111-0.237) | 88.6 % | 74.6 % | 96.8 % |
| `UD-IQ3_S`, made here | 40.2 GB | 0.181 (0.117-0.249) | 88.4 % | 79.4 % | 98.4 % |
| `UD-Q3_K_XL`, made here | 41.4 GB | 0.138 (0.088-0.195) | 88.6 % | 77.8 % | 96.8 % |

Partly true: on code the 3-bit files are near the original, on Italian the top token differs at 25 to 32 % of the positions. A public benchmark in English does not show that.

### overgear's first campaigns (2026-12-06 to 2026-12-09)

All on llama-vulkan at 131072 tokens; u2 and u5 in tok/s:

| Model | Baseline | What was confirmed |
|---|---|---|
| Gemma 4 E4B Q8_0 | 113.4, 113.1 | K/V f16 +3.5 %; `-ub 256` and K/V q8_0 no difference |
| Qwen3.5-4B MTP Q8_0 | 196.7, 233.7 | 3 drafts: code +33.4 %, Italian no difference, the long prompt -3.3 % |
| Nemotron 3 Nano 4B Q8_0 | 159.2, 159.1 | `GGML_VK_NODES_PER_SUBMIT` 50: +7.1, +7.1, long prompt +5.9 %, bitwise |
| MiniCPM5-15B-A2.5B IQ3_S | 270.2, 269.3 | K/V f16: +4.1, +4.3, long prompt -9.8 %; KL20 0.028 against 0.120 with q4_0 |
| Gemma 4 26B-A4B UD-IQ3_S | 156.5, 156.1 | K/V f16: +4.7, +4.1, long prompt -6.7 %; KL20 0.008 against 0.032 |

### overgear's exams of the local brain (2026-12-09)

Can a local model write an engine patch alone? Eight past patches of firemine were given back as jobs, with the answer hidden (`overgear/exams`). The brain was Qwen4-35B-A3B `UD-Q8_K_XL` on strata-q4 in a headless Claude Code. Grades: 0 no build that passes, 1
built, 2 the checks pass, 3 also as fast as the answer.

| Exam | Kind | Grade | Attempts | Minutes |
|---|---|---|---|---|
| llama-gdn-cache-port | port with conflicts | 3 | 1 | 7.5 |
| qwen4exp-gate-view | model graph | 3 | 1 | 11.0 |
| strata-dump-ref-prompts | feature | 2 | 1 | 12.5 |
| strata-hip-fewer-launches | HIP kernel | 1 | 3 | 49.6 |
| strata-q8h-dense-port | port with conflicts | 2 | 1 | 10.0 |
| vk-gdn-gate | Vulkan fusion | 3 | 2 | 22.0 |
| vk-rms-norm-scale | Vulkan fusion | 3 | 1 | 15.4 |
| vk-unary-mul-strided | Vulkan fusion | 3 | 1 | 8.9 |

- The port at grade 2 left out the drafter's file: u5 -37.7 %. The checks did not start the drafter; the speed series caught it.
- **The first arm of a llama.cpp series reads slower when the model file is not in the page cache** (u2 141.6 against 164.0 to 167.5 tok/s): some tensors stay mapped from the file. overgear reads the whole file into the cache before every arm.

### overgear plan 4 on the GPU: the brain's drafter, the swap guard, a Strata pin bump (2026-12-10)

- **Measure a drafter on the traffic it will serve.** On a coding agent's own requests (cc) DFlash2 was about 14 % slower than MTP (111.4, 117.5 against 132.3, 132.8 tok/s), while on code prompts (u5) it was 20 to 28 % faster.
- A guard on the swap-in rate at 32 MiB/s stopped arms that decoded at full speed, because a swap-in from zram is only a decompression. The limit is 256 MiB/s now; the floor of 3 GiB of MemAvailable stays.
- The resident 8-bit start needs 49 GiB plus that floor: with 51.8 GiB available the launcher refused it.

### overgear's first research night: eight upstream llama.cpp commits (2026-12-13/14)

Eight upstream commits after the pin, each built as a variant and measured A-B-B-A: **none was adopted.** Two read "faster" on one workload (0a06981 on u2, 0379ee2 on w4); together they gave u2 +2.7 %, u5 -0.6 %, w4 -2.6 %, "no difference measured". A commit that the Vulkan build does not even compile
gained +3.4 % on u2 in its series: that is the size of a difference that is not the change.

**Figures of different nights are not comparable without the clock.** Two hours apart the same build ran at 2,397 to 2,424 MHz and at 2,806 to 2,828 MHz, 25 % apart on u2. The order A-B-B-A cancels that inside a series.

### The Q8's launches, found by overgear's brain (2026-12-14)

`STRATA_ROUTE_WIN=1`, an opt-in of Strata: the router of a verify window in one launch pair per layer instead of a pair per token. Kernels per layer of a round 46.2 to 40.2, the answers exactly the base's. u2 +4.5 %, u5 +2.5 % (no difference measured), cc +6.3 %; the gain
is about 2 to 6 %. It was found by an attempt of the local brain, and the strata-q4 adapter passes it. `STRATA_VERIFY_QDEDUP` removes one launch: too small to measure.

### Strata v0.2.31 for the Q8, and Qwen's new MTP layer (2026-12-14)

- The move from v0.2.26 to v0.2.31 changed no answer (KL20 exactly 0 on 1,512 positions) and no speed that the series could see: u2 +1.2 %, u5 +9.3 %, w4 +9.9 %, cc -2.9 %, all "no difference measured".
- **The makers replaced the weights of the MTP layer after the release.** The new layer (Hugging Face revision `e45bb952`): u5 **+20.5 %**, cc **+14.7 %**, u2 -2.0 % (under the threshold), the target's distribution unchanged. Adopted; `scripts/strata-q4-prep.sh` makes it. A quantized file on your disk
  may hold the old drafter.
- **The card fell off the bus once** during that work ("SMU: No response", "device lost from bus"), with a desktop drawn on the card. The levers `gfxoff runpm profile` of `scripts/gpu-stability.sh` were installed after it, and the series then ran without a fault. One crash does not show the cause.

### `STRATA_RDNA23` on the RX 7900 XTX: slower and not exact, not adopted (2026-12-15)

Upstream's path for the RX 7900 XT and RX 6700 XT refuses this card. A variant that lets it in was measured on the 8-bit file: u2 -23.5 %, u5 -18.8 %, w4 -23.4 %, cc -13.0 %, and a mean KL20 of 0.039 (limit 0.01). With `STRATA_RDNA23_EXACT=1`: -19.7, -26.5, -28.4, -9.2 % and 0.035. It is tuned for a card of
20 GB whose experts live mostly in RAM.

## Inkling 2 Mini on strata-inkling (2026-11-24/25)

Inkling-2-Mini (26.4B parameters, 3.4B active, a looped MoE of 24 layers visited twice, 1M tokens of trained context) on upstream Strata's separate engine
([multi-engine.md](multi-engine.md#strata-inkling)). The pinned llama.cpp does not read its architecture. One request at a time, the engine's own `--bench` unless a server is named.

### The file

A `UD-Q4_K_XL` of 17.6 GB, whole on the card. A decoded token reads 4,125 MB as the file stores them. On HIP the unpatched engine expanded the Q8_0 dense matrices to BF16 at load: 5,766 MB per token.

### Baseline: where a token and a prompt go (v0.2.21, no patch)

| Prompt (tokens) | 512 (3 runs) | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|
| prefill, tok/s | 2462.3, 2472.8, 2443.5 | 2312.0 | 2214.6 | 2090.2 | 1894.6 |

Decode, 2048 tokens: 87.6, 87.1, 86.7 tok/s, with the card busy at a median of 100 % and the board at 304 W of its 305 W cap. The three phases that read the Q8_0 matrices took 6.2 of 14.25 ms per token: that is what patch 0002 changes. The
experts are 59 % of a 512-token prompt chunk.

### Patch 0002: Q8_0 dense matrices kept 8-bit on HIP

`scripts/strata-patches` 0002. Old and new back to back, medians of three runs:

| Measure | Old | New | Change |
|---|---|---|---|
| decode, `--draft off`, 2048 tokens | 77.1 | 90.5 | **+17.4 %** |
| prefill, 512 / 4096 / 8192 / 32768 tokens | 2456.1 / 2316.5 / 2209.8 / 1887.5 | 2368.3 / 2283.5 / 2179.4 / 1867.5 | -3.6 / -1.4 / -1.4 / -1.1 % |
| server, `--draft off`, 4 frozen answers | 79.6 to 82.8 | 93.3 to 97.5 | +17 to +18 % |

**Checks.** The kernels against a double-precision dequantisation: relative L2 1.1e-7. Against the BF16 expansion (27 prompts, 981 positions): mean KL 0.0234 nats, top-1 96.74 %; at the last position of each prompt 0.0032 and 27 of 27. The engine's own floor, one batch
against one-token steps in BF16, is a mean of 0.0156.

### Patch 0003: fewer launches and a pipelined split-KV attention (2026-11-25)

A one-token step was one HIP graph of about 930 kernels with about 3.4 us of idle between dependent kernels. The patch changes no arithmetic and takes 934 kernels a token down to 742.

| tok/s | Old (0002) | New | Change |
|---|---|---|---|
| decode, prompt 512, drafter off | 89.4 | 99.4 | **+11.2 %** |
| the same with `--max-context 262144` (FP8 K/V) | 84.3 | 94.4 | **+12.0 %** |
| decode after 16384 tokens, FP8 K/V | 64.4 | 84.0 | +30 % |
| decode after 32768 tokens, FP16 / FP8 K/V | 61.1 / 51.2 | 81.3 / 74.0 | +33 / +44 % |
| prefill, all sizes | | | 0 to +0.2 % |

The logits of 27 prompts and a 3500-token decode are byte-identical to 0002's. **Tried and dropped:** expert kernels with 16-byte loads (-1.7 % and another summation order); a depth mix without a barrier (no gain at one token); weights loaded before the activation (slower);
`DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=1` (+0.5 %, inside the spread); `DEBUG_HIP_GRAPH_BATCH_SIZE=0` hangs.

### FP8 or FP16 K/V

`--kv auto` takes FP8 when the VRAM left cannot hold the FP16 K/V of `--max-context`; at 262144 it always did. FP16 is about 5 % faster but spills into host memory near 168K tokens, and then decodes at **4.9 tok/s**. The launcher keeps `auto`.

### DSpark on or off

DSpark, the first drafter, paid only where its drafts were accepted: with the patches +3.2 % on code, -12.6 % on prose, and 85.6 against 107.1 tok/s on the `quick` suite. DFlash 2 replaced it ([below](#upstream-v0223-and-its-dflash-2-drafter-2026-11-28)).

### Request slots with a coding agent's load

A main conversation of 30,072 tokens, two subagents of 25,073 and 20,067 tokens with three turns each, side requests of about 500 tokens, two cycles. Medians (worst in brackets):

| | 1 slot | 2 slots | 4 slots |
|---|---|---|---|
| whole load, no conversation cache | 258.0, 257.2 s | 305.9, 361.0 s | 307.2, 306.8 s |
| whole load, with the cache (patch 0004) | **113.8, 113.9 s** | 230.7 s | 230.9, 230.7 s |
| a new subagent's first turn, with the cache | 20.1 s (31.1) | 39.4 s (103.3) | 39.6 s (103.6) |
| a subagent's decode, with the cache | 79.8 tok/s | 40.1 tok/s | 41.1 tok/s |

**One slot and a conversation cache beat more slots.** Slot 0 runs on the engine's solo path; the others run in its batch, which reads a prompt at about 270 tok/s beside other work, against 1,350 to 1,700 on the solo path. Four conversations of about 70K tokens at once did not finish in 661 s.
Answers in a batch slot also depend on timing. `strata_inkling.parallel` stays 1.

### The conversation cache (patch 0004, 2026-11-28)

One slot loses its conversation when another one comes. The cache parks it in RAM (`--conversation-cache-mib`, 8192 MiB by default). Two conversations of 30K and 25K tokens, taking turns for four turns each:

| | old | new |
|---|---|---|
| whole arm | 154.0 s | 52.7 to 53.1 s (four arms) |
| first token of turns 2 to 4 | 15.1 to 19.7 s (read again) | 0.41 to 0.80 s (restored) |
| the two conversations alone, sum | 52.0 s | 52.3 s |

- All 67 answers of nine alternating arms are byte-identical to the same conversation alone; decode did not change (within 0.3 %).
- A park took 47.6 to 56.2 ms, a restore 25.9 to 32.1 ms for 25K to 32K tokens. A parked conversation holds 16.4 KB per token and about 257 MB.
- A single session already reused 98 to 99 % of its prompt without the cache: the cache is for switches.
- Not covered: more than two conversations under load, pictures (never parked), more than one slot on the card.

### Subagents and concurrent requests on one card (2026-11-28)

**The same coding question, with and without subagents** (Claude Code, one slot, cache on): 154.0 s and 15 requests without; **1,121.9 s and 90 requests** when asked to use two subagents. Each read the files again in its own conversation. The launcher keeps subagents off.

**Why two requests at once gain little with a MoE model.** They share the dense part, but they pick mostly different experts, so a batch step reads nearly the union, about 1.9 times one token's expert bytes. The bound is about 1.13 times one stream's throughput in all, each stream at about 56 % of its own speed. A dense model
behaves differently. Published methods that make requests share experts (OEA, BASE, XShare and others) are lossy, and none was reported on AMD or below batch 4 without drafts; none was tried here.

### Upstream v0.2.23 and its DFlash 2 drafter (2026-11-28)

`dflash2.safetensors` (551.6 MB) beside the model. Five frozen prompts, greedy, tok/s:

| | prose (it) | code | edit | refusal | counting |
|---|---|---|---|---|---|
| v0.2.21 + firemine's patches, no drafter | 102.4-102.5 | 100.0-100.3 | 103.4-103.6 | 102.2-102.6 | 100.3-100.4 |
| v0.2.23 unpatched, no drafter | 80.7-80.9 | 78.7-78.8 | 81.8-82.0 | 80.5-80.7 | 78.9-79.0 |
| v0.2.23 + ported patches, no drafter | 101.8 | 99.4 | 103.0-103.1 | 101.7-101.8 | 99.7 |
| v0.2.23 + ported patches, DFlash 2 | 94.6-95.0 | 151.4-153.6 | 139.0-143.7 | 111.8 | 192.1-192.4 |

DFlash 2 is lossless: its answers are byte-identical to the same binary without it. Prose is the one prompt that it slows (-7 %).

### The v0.2.23 pin with the ported patches (2026-11-29)

- Inkling: the logits of the ported patches equal those of the study on v0.2.21, and byte-identical to upstream's with `STRATA_INK_Q8_0_DENSE=0`. The build without a drafter is 0.4 to 0.6 % slower than before, not explained.
- Flash-Next: answers byte-identical to v0.2.21 in the reproducible mode; decode 1.0065 times the old, prefill 8K 1.006, 16K 1.0017, 32K 0.9911 (0.9993 on the runs without a driver pause). Every worst run in both arms had a pause.

### Calibration, and what still bounds it

`quick`: 113.0 tok/s without a drafter on v0.2.21; **107.6** (107.55 to 107.56) with DFlash 2 on v0.2.23, because this prose prompt is one that the drafter slows. The read bound is 233 tok/s (4,125 MB per token at 960 GB/s). The small phases cost about 4.3 ms a token before patch 0003, so 233 is out of reach without shrinking
them. The 305 W cap limits it too: decode already runs at 304 W; no arm was run at 339 W. FP8 K/V quality was not measured.

## Pictures and clips: ComfyUI and stable-diffusion.cpp (2026-11-10)

Measured through the launcher's own path (`POST /api/media/jobs`), the card otherwise empty, 305 W cap. One run per setting unless a count is given: these are first measurements, not distributions, and what is said about looks is a judgement by eye.

| Model, setting | Wall time | Peak VRAM |
|---|---|---|
| Qwen-Image-2.1 Q8_0, 1024x1024, 25 steps, first picture with the loads | 77.9 s | 23,459 MiB |
| the same, engine warm | 31.8 s (26.9 with the TunableOp table) | 23,693 MiB |
| FLUX.2 klein 4B Q8_0, 1280x704, 4 steps, warm | 3.3 s | 11,442 to 11,589 MiB |
| Wan2.2 TI2V-5B Q8_0, 832x480, 49 frames, 20 steps, first clip | 95.0 s | 24,182 MiB |
| LTX-2.5 Q8_0 with sound, 1280x704, 121 frames, 8 + 3 steps, warm | about 80 s | 22,558 MiB |
| LTX-2.5, 10 s (241 frames) at 1280x704 | 299.5 s | 22.0 to 22.7 GB |
| LTX-2.5, 5 s at 1920x1088 | 336.3 s | 22.0 to 22.7 GB |

## stable-diffusion.cpp on RDNA3: two kernels (2026-11-11)

`scripts/sdcpp-patches`: `ggml-0001` gives RDNA3 the WMMA kernel for self-attention without a mask (44.2 to 53.3 TFLOP/s against 17.5 to 19.5); `ggml-0002` sends a quantized product that asks for F32 precision to MMQ (37.8 to 39.8 against 22.8 to 26.4); and the launcher starts
sd-server with `--flash-attn on`, so the text encoder and the VAE get it too. `test-backend-ops` against the CPU: 4,018 of 4,018 and 301 of 301 cases pass. Any numerical change sends a short trajectory elsewhere, even flash attention against none in the unpatched build: the kernel tests are
the proof, not the frames.

`--offload-to-cpu` costs nothing per step: the weights come from pinned RAM at 26 GB/s. Left as they are: `--vae-on-cpu` and `--clip-on-cpu` (far slower), larger or smaller VAE tiles, `GGML_HIP_GRAPHS` (no speed, and it crashed every request with a still image, so the build turns it off).

## Pictures and clips, second round: memory, LTX-2.5, ComfyUI speed (2026-11-11)

### Where Qwen-Image-2.1's 23.7 GB goes

ComfyUI keeps the text encoder (11.3 GB) on the card beside the denoiser (7.5 GB) and frees it only when it needs the room. The least it needs is about 12.4 GB, for the encoding. `--disable-smart-memory` lowers the peak from 23,279 to 12,448 MiB, but the next picture loads both models again.

### LTX-2.5 on 24 GB: the streamed DiT

The denoiser (21.22 GiB in Q8_0) fits, but then its first step fails for memory: ComfyUI's estimate does not count the buffers of ComfyUI-GGUF. With `--reserve-vram 4` a part of it streams from RAM. The frames are identical whatever the part; 6 GB made stage 2 15 to 20 % slower. **Q8_0 streamed is as fast as a Q6_K that fits whole** (79.6 against
80.9 s warm), because Q6_K costs more to dequantize. The lighter convolutional VAE failed for memory.

### The text encoders and aotriton's efficient attention

**A wrong kernel that looked plausible.** On `gfx11` aotriton's memory-efficient attention computes garbage for heads wider than 256 (relative difference 1.0 to 1.4, or NaN), and PyTorch chose it for LTX-2.5's Gemma encoder: every clip had a damaged prompt embedding (cosine 0.69 to 0.77 against the CPU) though its frames looked fine.
`ComfyUI-0002-gfx11-sdpa-wide-heads` sends such heads to the math kernel: cosine 0.999999, about 3.5 s more per new prompt. Compare a new model's encoder with the CPU once.

### Qwen-Image-2.1's speed, and PyTorch TunableOp

A table of tuned products, made once by `scripts/tune-comfyui.py` and then frozen:

| Size | Off, 4 jobs: median | Frozen table, 4 jobs: median | |
|---|---|---|---|
| 1024x1024 | 31.45 s | 26.85 s | -14.6 % |
| 1344x768 | 30.85 s | 26.40 s | -14.4 % |
| 768x1344 | 31.10 s | 26.40 s | -15.1 % |
| 1152x864 | 30.35 s | 25.95 s | -14.5 % |
| 864x1152 | 30.40 s | 25.90 s | -14.8 % |
| 1536x1536 | 82.00 s | 72.80 s | -11.2 % |

- The slowest run with the table is faster than the fastest without it at every size. A shape that is not in the table runs the default kernel and costs nothing.
- Tuning while you generate stalls a picture for minutes: tune once, 270 to 706 s a size with a cap per candidate.
- A table is valid only for the PyTorch, HIP and hipBLASLt versions that it names.

### LTX-2.5 lengths and sizes

Stage 2 dominates as the clip grows, and attention is quadratic: 2.3 times the tokens cost 6.7 times the time per step (10 s at 1920x1088: about 317 s a step, about 22 minutes in all). The card's peak does not grow.

### Reference images

Qwen-Image-2.1 with one image works as an editor: describe the change. With several, people keep their identity and animals may be dropped. Four images were tried, so the page offers four. The vision tower's 3D convolution crashed on `gfx1100`; `ComfyUI-0003` computes it as a matrix product.

### SDMA page faults on a warm engine

ComfyUI died with "Memory access fault by GPU node-1" on later clips of one engine: in 64 engine starts, 2 aborts on the 1st job of 64, 4 on the 2nd of 46, 7 on the 3rd of 34. `--async-offload 1` did not stop them. The cause is not proven; the likely one is a copy of the card from or to pages of a mapped file, which the
patches of [the next study](#ltx-25-host-memory-and-the-first-load-stall-2026-12-22) avoid.

### Subject images in clips: MSR V2 and IC-LoRA Ingredients

- The MSR V2 LoRA keeps given subjects in a prompted scene. With 25-frame references (the launcher's choice) stage 2 costs 37.6 s a step instead of 46.0 with 33, and looks the same.
- The IC-LoRA "Ingredients" copied its reference sheet as a split screen: not wired in.
- A start frame together with subject images fails (the clip cuts to another scene): the launcher refuses the pair. Make a picture of the subjects first, then use it as the first frame.
- A switch from a model with a LoRA to the same model without it crashed the engine: the launcher restarts the engine when a job's set of LoRAs differs.
- Keeping the LoRA's patches on the card took VRAM from the streamed part and was 15 % slower.

## FLUX.2 klein 4B beside Qwen-Image-2.1 (2026-12-22)

| | klein Q8_0, 4 steps | Qwen-Image-2.1 Q8_0, 25 steps |
|---|---|---|
| 1024x1024, warm | 5.1 s | 27.9 s |
| 1280x704 | median 3.3 s (5 pictures) | median 28.75 s (4 pictures) |
| 1280x704, 1 / 2 reference images | 6.3 / 9.8 s | 38.4 / 47.0 s |
| 1920x1088 | 6.7 s; with 4 reference images 29.1 s | not run |
| peak VRAM | 11.4 to 13.5 GiB, 15,162 MiB at 1920x1088 | 23,805 to 24,456 MiB |

klein follows the text more closely (it writes the asked words on a board); Qwen-Image draws more natural faces and keeps a likeness better. klein failed with four people at 1920x1088 (a mix of two of them appeared). Its unquantized file is not faster and not better by eye, and takes 3.8 GiB more: Q8_0 stays.

## LTX-2.5 host memory and the first-load stall (2026-12-22)

**The symptom.** The first load of LTX-2.5's denoiser stopped with part of it on the card and never finished: one thread busy in the kernel, thousands of page faults a second, sometimes a process that could not be killed. Later clips of one engine grew to more RAM than the machine has.

### Where the host memory goes

In ComfyUI's memory path for this ROCm, a GGUF weight that leaves the card becomes an anonymous copy in RAM. With a new prompt the encoder (13.89 GiB) and the denoiser (21.19 GiB) are both held that way for a moment: about 38 GiB beside the page cache of 39.9 GiB of files (calculated from the code; the first clip measured 16.08 GiB).

### The stall at the first DiT load

The card copied the weights straight from the pages of the mapped file. The driver registers those pages, and when RAM is short the kernel evicts them while the driver validates them: they come back 4 KiB at a time, and each eviction stops the engine's queues. The kernel's trace shows the driver's worker waiting in the file system's read. That this is the
whole cause is inferred. Provoked on purpose with the engine's page cache held at 4 GiB, the unpatched tree stayed at 7.67 GiB on the card for more than 600 s. Upstream has the same reports (ComfyUI-GGUF issue 494, ROCm rocm-systems issues 14258 and 16406). ComfyUI's pull request 17123 with ComfyUI-GGUF's pull request 495 did not cure it here.

### The cure on the card: 12 clips with ComfyUI-GGUF 0004 and 0005

**The rule: the card never copies from file pages.** With the two patches in `scripts/comfyui-patches` a weight's home stays its file, and every transfer goes through two pinned buffers of 64 MiB. `FIREMINE_GGUF_STRICT=1` makes a copy from file pages an error.

| | Unpatched tree | With 0004 and 0005 | The same, page cache held at 4 GiB |
|---|---|---|---|
| Clips finished | 0 (three runs stalled, two were stopped early) | **12 of 12 in one engine** | **12 of 12 in one engine** |
| First load of the denoiser | not finished | 38.3 s (519 MB/s) | 53.3 s |
| The engine's anonymous memory | 16.08 GiB in the first clip | 5.18 to 6.09 GiB at the clips' ends, 6.94 at most | 5.16 to 6.31 GiB, 7.15 at most |
| Wall time per clip | - | 93.1 s with the same prompt, 155.2 to 246.1 with a new one | median 215.5 s (176.6 to 248.2) |

What is left is reading: each new prompt reads both models again when the page cache cannot hold them. The transfer was checked byte for byte on 29 real tensors; no pair of clips of the two trees exists, because the unpatched tree never finished one.

### Under the squeeze: 12 clips with the third revision (turn 3b)

The last column above. No GPU fault was logged in either run of 12 jobs, which is too few to call the aborts of [the warm engine](#sdma-page-faults-on-a-warm-engine) gone.

## DeepSeek-V4.1-Flash UD-IQ1_S: experts read ahead from the SATA disk (2026-12-16)

A model far larger than the machine: 748B parameters, 107.3 GiB of routed experts, of which 95.8 GiB stay on the host with `--n-cpu-moe 36`, mapped from the disk, beside about 55 GiB of page cache. A decoded token reads the missing experts through page faults, a few pages at a time and one in flight for each thread: about 127
MB/s, with the CPU 96 % idle.

Patch 0037 (`GGML_CPU_MOE_WILLNEED=1`, the launcher's option `expert_readahead`) asks the kernel for all the experts of a batch before the threads touch them. A-B-B-A at 524,288 tokens, tok/s:

| Workload | base1 | new1 | new2 | base2 | Change |
|---|---|---|---|---|---|
| u2 (Italian prose) | 3.5 | 5.5 | 5.0 | 3.8 | **+43.7 %** |
| u5 (code) | 3.5 | 5.2 | 4.7 | 3.3 | **+45.3 %** |

The answers are token for token the same: the hint changes when pages are read, never their values. A prompt of 54 to 75 tokens reads 34 to 41 GB and keeps the disk saturated; the hint does not see those reads, because the card takes the products of 32 tokens or more.

**The calibration of such a model is not its speed.** The suite asks one prompt four times: by the third nothing is read from the disk. It gave 13.2 tok/s where new requests got about 5.

A DSpark drafter was slower than no drafter here (an acceptance of 24 to 63 %, and every verification reads more experts from the disk); that was tried only on the SATA disk.

## DeepSeek-V4.1-Flash UD-IQ1_S: the three expert reads of a layer hinted together (2026-12-16)

Patch 0038: the first product of a layer also hints the experts of the other two. u5 4.8 and 4.4 against 4.9 and 5.2 tok/s: **+9.9 %**; u2 +0.9 %, no difference measured. Exact.

## DeepSeek-V4.1-Flash UD-IQ1_S on the NVMe disk (2026-12-28)

| Workload | NVMe, read-ahead on | NVMe, read-ahead off (stopped early) | SATA, read-ahead on |
|---|---|---|---|
| u2 | 10.0 (9.4-11.5) | (4.5-7.0) | 5.0, 5.2 |
| u5 | 9.7 (9.3-10.8) | (3.5-5.6) | 4.9, 5.2 |

**A faster disk doubles such a model, and it still needs the read-ahead.** The engine was ready in 23 s against 224 to 243. The two disks were not measured on the same day or with the same patches.

**The expert cache on this disk, four single pairs of the same evening.** On the SATA disk it had been given up: lab starts of 2026-12-15, the same evening too, gave 3.6 to 3.9 tok/s with a cache of
10,240 MiB and 3.6 to 4.1 without. Here each side is one start of a lab build and four unseen requests (three prompts of 105 to 166 tokens with 128 answered, one of 1,888 with 32), 524,288 tokens of
context, `--n-cpu-moe 36` and no cache against `--n-cpu-moe 99 --moe-cache-mib 12000 --moe-cache-cpu-share 0.9`. Mean ms a token over the four requests, and their range:

| Lab build | No cache | With the cache | Change |
|---|---|---|---|
| `build-wt3` | 113.3 (103.7-128.3) | 94.1 (80.0-110.3) | -17 % |
| `build-wt3b` | 103.0 (98.8-110.8) | 99.9 (80.9-119.5) | -3 % |
| `build-wt4`, prompts in steps of 2,048 | 152.1 (126.8-186.9) | 146.5 (135.2-159.7) | -4 % |
| `build-wt4` made again, the same | 158.7 (142.5-175.8) | 137.6 (116.6-159.4) | -13 % |

They are single runs and no verdict. All four favour the cache, but the start without one differs by 10 ms between the first two builds, and by 7 between the last two: more than the second and the
third pair show. 14 of the 16 prompts were read slower with the cache, by up to 29 %. All of these runs used the compute queue, which copies from the RAM to the card at about a third of the speed of
the universal one, the launcher's (next section): what the cache gives on that one is not measured. In `build-wt3` a cache with no share of the processor gave 117.6 ms and one with half 117.2: no
gain. The files are in `~/.cache/firemine/deepseek41-2026-12-15/quick`, the pairs in the recipe of the model (`scripts/overgear cookbook show ds41-iq1s`), and `scripts/overgear outdated` asks for
the measurement.

## DeepSeek-V4.1-Flash UD-IQ1_S: a prompt read while the card computes (2026-12-29)

Patches 0047 to 0052: steps of 2,048 tokens, and 12 threads that read the experts past the page cache into memory that the card copies from, while the card computes the layer before.

| What | Before | With 0047 to 0052 |
|---|---|---|
| Six turns of an agent session (5,240 new tokens, 200 tokens an answer) | 443.7, 478.7 s | 185.0, 183.2 s |
| A first prompt of 8,766 tokens after the start | not run | 51.3, 52.6 s (170.7, 166.6 tok/s) |
| u2, A-B-B-A | 10.7, 10.8 tok/s | 12.1, 12.1 tok/s: +12.3 % |
| u5 | 10.3, 10.4 tok/s | 11.8, 11.7 tok/s: +13.5 % |

- **The queue decides the copy**: `vkCmdCopyBuffer` from RAM does 8.8 GB/s on the async compute queue and 24 on the universal one.
- 912 MiB of the card's memory had gone to RAM in the first long prompt after a start (28 s a step in place of 10): patch 0052 ([the entry](../overgear/docs/pitfalls/machine.md#the-first-long-prompt-was-slow-because-memory-of-the-card-had-gone-to-the-ram)).
- More memory or more threads for the reader: no gain. A prompt takes 2 GiB more RAM while it is read.

## Mistral 5 Nano on strata-nemochonk: the adopted start (2026-12-19)

NemoChonk-Nano-95B-A7B, a MoE of 40 blocks, 8 of them attention, 1M tokens of context. The file is an MXFP4_MOE of 55 GB: 49.6 GB of MXFP4 experts, 5.3 GB of Q8_0. More than one in three of its experts are on the card (5,510 of 14,848 in the engine's log of 2027-01-01, 37.1 %); the RAM holds them all. overgear installed it at 1,048,576 tokens.

- **The engine's numerics did not pass at the installation**: top-1 95.8 % (the limit was 97 %), with a mean KL20 of 0.00699 (limit 0.01) and no confident flip, on 24 rows. The start was adopted by the user's own word. Later the check was made larger, and its limit became llama.cpp's own distance with the same `q4_0` K/V cache; the engine passes it ([below](#nano-a-decode-step-asks-for-its-data-once-2026-12-30)).
- 24 rows cannot tell two starts apart: the same engine at the same positions gives other logits each time (mean KL20 0.0050 between two runs).

## Nano faster with experts in RAM: the card's share and the CPU's (2026-12-19)

Patches 0002 (AVX-512 with BF16 for the CPU's experts) and 0003 with its options, at 1,048,576 tokens, tok/s:

| | pin | with 0002 | with 0003 | Change of 0003 |
|---|---|---|---|---|
| prose (u2) | 78.8 | 78.9 | 94.3 | +19.6 % |
| code (u5) | 109.8 | 111.0 | 150.0 | +35.2 % |
| coding sessions (ccn) | 92.8 | 96.4 | 131.8 | +36.7 % |
| after 78,000 tokens (w4) | 71.3 | 71.2 | 100.5 | +41.0 % |
| reading of the coding prompts | 564.1 | 1064.5 | 1158.8 | +8.9 % |
| reading of 78,000 tokens | 594.0 | 1028.2 | 1104.8 | +7.5 % |

- **What bounds a step**: the fixed matrices and the head, 4.6 GB a step, 6.4 ms at the card's rate; the experts on the card 1.6 ms or more; the experts in RAM 48 us each at 70 GB/s. In code the CPU's experts are 6.7 ms of a step: that part follows the speed of the RAM.
- **What gave what** (one arm each): the draft vocabulary, code +6.5 %; `--expert-heat 128` +6 %; `--elastic 1` (more experts in the VRAM that the context does not fill yet), code +10 %; drafts that stop by the drafter's own probability, prose +5 %; fewer launches, prose +5 % and +12 % after a long prompt.
- **What gave nothing**: `--cuda-graph 1`, `--lookup 3` on new code, ROCm's switches for the queue, a draft vocabulary of 65,536 tokens, `STRATA_NC_GDP_WY_MIN_T`, another rule for the experts' cache (a perfect one would save 12 % of the memory traffic).
- **The false gain.** A state of 0003 read prose at 112 tok/s. It had lost the output of the 8 attention blocks. All unit tests passed; the answers ended after 16 to 135 tokens in place of 512. A forced decode of old against new shows such a fault in three minutes.

**Patch 0005, reading on the matrix units (2026-12-21).** The experts of a chunk ran at 8 TFLOP/s and the attention at 2.4, against 76 for other products on the same card. With `v_wmma_f32_16x16x16_bf16` one layer's experts take 2.58 ms instead of 10.57, its attention 2.1 instead of 14.4:

| | before | with 0005 and chunks of 2,048 | Change |
|---|---|---|---|
| reading of the coding prompts | 1,075 | 1,976 | +83.7 % |
| reading of 78,703 tokens | 1,023 | 1,826 | +78.5 % |
| decode after 78,703 tokens | 94.0 | 101.4 | +7.9 % |
| prose, code, coding sessions | 91.6, 145.4, 126.0 | 93.0, 144.2, 127.3 | no difference measured |

The larger chunk alone is worth 7 to 9 % of it.

**overgear found the start alone.** From a start with no option, its loop `improve` kept `--elastic 1 --kv-init 65536 --expert-heat 128 --mtp-depth 5 --mtp-min-p 0.7` and chunks of 2,048 tokens: +9.6 % after a long prompt against the start made by hand, equal on the rest. `--promote` does nothing once `--expert-heat` is on.

**Three power-offs.** In that week the machine went off by itself three times at the step from an idle to a full card. Since then the card's clock is limited to 2,500 MHz and the processor's to 4.3 GHz: under a heavy load the CPU stays at 67 C (96 C before). The figures from 2026-12-21 on are with those limits.

## Nano: the shared start of a prompt is kept (2026-12-30)

Every conversation of a coding agent begins with the same 12,000 tokens. Patch 0008 keeps the state at their end for the next conversation. The first token of a new conversation came after 2.1 to 2.4 s instead of 8.0 to 8.8 (12,058 tokens reused); decode and reading speeds did not change. One start is kept: clients that take turns read
theirs again.

## Nano: a decode step asks for its data once (2026-12-30)

Patch 0009, old, new, new, old, tok/s:

| Workload | old | new | Change | Slowest request, old / new |
|---|---|---|---|---|
| prose (u2) | 92.3, 92.5 | 105.3, 104.0 | +13.2 % | 87.4 / 100.3 |
| code (u5) | 149.1, 148.8 | 171.0, 170.2 | +14.5 % | 130.5 / 141.5 |
| coding sessions (ccn) | 130.9, 128.3 | 145.6, 147.4 | +13.1 % | 108.2 / 125.3 |
| after a prompt of 78,703 tokens (w4) | 102.7, 103.7 | 116.7, 117.8 | +13.6 % | 99.3 / 116.6 |
| reading, the coding sessions | 2008, 2013 | 2021, 2020 | no difference measured | 1716 / 1624 |
| reading that prompt | 1807, 1805 | 1828, 1829 | no difference measured | 1805 / 1828 |

Calibration of the installed build: 140.8 tok/s (129.2 to 142.6).

- **Numerics** against llama.cpp on the CPU, 1,783 judged rows on each path: mean KL20 0.00872 reading and 0.00955 decoding; llama.cpp itself with the same `q4_0` K/V is at 0.01000. No confident flip. Passed. No reference reads a prompt of 67,000 tokens here.
- **RAM decides the measurement**: with a browser open the driver paused 8 to 24 of 30 requests of an arm. Measure it with 52.5 GiB available before the start. One series lost an arm to the [ROCr abort](#strata-speed-and-gpu-queue-evictions-2026-11-1011).
- **Tried after it and left out**: a kernel whose block is one warp (5 to 6 % less on one product, no difference in the engine: a kernel that only reads those bytes is as fast); a rule that weighs each draft's chance against its cost.

## Muse Glimmer 1.5 on llama.cpp: the adopted start (2026-12-22)

Muse-Glimmer-1.5-30B, a dense model of 52 layers, Q4_K_M, at 1,048,576 tokens on llama-vulkan with its DFlash2 drafter. 5 drafts instead of 3: code +11.4 %, coding sessions +15.8 %, prose +0.9 % (no difference measured), reading the same.

## llama.cpp patches 0043 to 0045: steps with drafts on the RX 7900 XTX (2026-12-22)

| Workload, tok/s | old | new | Change |
|---|---|---|---|
| prose (u2) | 67.9, 67.6 | 80.9, 81.0 | +19.4 % |
| code (u5) | 98.7, 98.6 | 107.5, 106.4 | +8.5 % |
| coding sessions (cc) | 102.5, 102.1 | 112.0, 110.9 | +9.0 % |
| after a prompt of 77,877 tokens (w4) | 82.6, 82.6 | 87.1, 87.2 | +5.5 % |
| reading, the sessions / that prompt | 665.7 / 604.3 | 700.9 / 631.1 | +5.4 / +4.5 % |

- Weighed by their tokens the gains are smaller: prose +13.4 %, sessions +3.3 %. The answers part from the old build's in the last bits, and with them the drafts that are accepted.
- The largest pieces, at 6 columns: Q6_K products 193.1 to 134.1 us (they left the integer kernel at 3 columns), a norm 7.9 to 4.5 us, 209 times a step. Slower: K and V in Q4_K, 17.0 to 18.5 us, not explained.
- **Numbers.** The reading of a prompt is the old build's to the last digit. The steps of six tokens, judged blind against an f16 reference with limits fixed before the run, are 0.0009 nat a token farther (limit 0.005): a rounding loss that can be told from nothing.
- **Patch 0042 was left out**: it read prompts faster still, but a blind run found 34 blocks far from the reference against 16.

## llama.cpp patches 0039 to 0041: reading prompts on the RX 7900 XTX (2026-12-23)

Flash attention dequantizes the `q4_0` K/V once a node instead of once every 16 rows. Reading: an agent's sessions 704.6 to 800.1 tok/s (+13.6 %), a prompt of 77,877 tokens 632.8 to 769.3 (+21.6 %). Decode: sessions +3.1 %, prose +2.8 and code +1.7 % (no difference measured), after the long prompt -1.9 % (no difference measured).

- 42 blocks far from the reference against 42 of the build before: passed.
- Qwen3.5-4B Q8_0 at 262,144 tokens: sessions read +18.7 %, a prompt of 89,505 tokens +40.7 %.
- **Compare the sides of one series only**: the same build read 72.0 tok/s of prose that day and 80.9 the day before.

## Muse Glimmer 1.5: longer steps for a prompt (2026-12-29)

`short_ubatch` `1024:425984,2048:114688`: a prompt is read in steps of 2,048 tokens while fewer than 114,688 cells are in use, and of 1,024 up to 425,984. Reading of the sessions 799.7 to 853.4 tok/s (+6.7 %), of the long prompt 769.1 to 810.5 (+5.4 %); decode no difference measured.

## Nano: the columns that are multiplied by zero are not read (2027-01-02)

The activation between an expert's two matrices is (16 tanh(x/16))^2 above zero and exactly zero elsewhere. In the MXFP4_MOE file in use one token alone gives a value to 12.9 % of the 4,096 columns of the second matrix in prose and to 17.6 % in code,
a window of four tokens to 21.8 and 32.1 %. That matrix lay by rows, so all of it was read to be multiplied mostly by zero. Patches 0010 (the processor) and 0011 (the card) lay it by columns and read those in use
([their notes](../scripts/strata-nemochonk-patches/README.md) have what each kernel costs, and what was tried and left out). The idea is Pyroclast's (github.com/AlienTekOrigin/pyroclast, MIT), found by reading its source; the code is ours.

Nano MXFP4_MOE at 1,048,576 tokens, RX 7900 XTX (clock limited to 2,500 MHz, the processor's to 4.3 GHz), Ryzen 9 9950X with 12 threads, ROCm 7.2.4, builds of patches 0001 to 0009 and 0001 to 0011, overgear's series `columns-both-g`, old new new old,
2027-01-02 04:54 to 05:17, 53.7 to 54.2 GiB of RAM available before each start and no browser open. Medians of the two arms of a side, tok/s, and the slowest request of each arm:

| workload | old | new | change | verdict | slowest, old | slowest, new |
|---|---|---|---|---|---|---|
| prose, unseen (u2, 10 requests an arm) | 104.9, 105.1 | 110.4, 111.0 | +5.4 % | faster | 103.0, 100.3 | 109.0, 105.1 |
| code, unseen (u5, 9) | 174.8, 179.5 | 195.9, 196.2 | +10.7 % | faster | 159.3, 155.2 | 180.2, 180.5 |
| an agent's sessions (ccn, 27) | 149.8, 149.4 | 164.5, 164.0 | +9.8 % | faster | 123.7, 124.5 | 139.5, 133.0 |
| decoding after a prompt of 78,703 tokens (w4, 2) | 121.1, 118.5 | 120.3, 126.4 | +3.0 % | no difference measured | 118.5, 117.7 | 120.3, 125.9 |
| reading, the agent's sessions (ccn, 25) | 2058, 2034 | 2035, 2032 | -0.6 % | no difference measured | 1668, 1709 | 1755, 1755 |
| reading that prompt (w4, 1) | 1844, 1819 | 1811, 1813 | not judged | not evaluated | 1844, 1819 | 1811, 1813 |

- Verify windows a second, which leave out how many drafts the text accepts: w4 +6.2 %, u2 +4.7 %, u5 +10.3 %, ccn +10.8 %, all faster. Weighed by their tokens: +3.0, +5.7, +10.9 and +9.8 %.
- Five of the 212 timed requests were paused by the graphics driver, four of them in the old arms; they are left out of every arm. One is the single reading of the long prompt, which therefore has no verdict: its four figures
  lie within 1.8 % of each other, the new ones below.
- RAM left at the least: 5.45 and 5.53 GiB in the old arms, 5.34 and 5.43 in the new. The layout takes no more; the load is up to about 3 s longer.
- **Six series before it gave no verdict.** With a browser open, `columns-both`, `-b` and `-c` met a floor of 5 GiB of free RAM in their first arm; `columns-both-d`, with the floor at 4, ran whole, but the driver paused 14 to 20 of
  the 30 `ccn` requests of every arm, old and new; `-e` and `-f` were stopped because the user needed the card. The floor stayed at 4 for the series of the table, which never went below 5.34.
- The share of each patch was not judged in a series. On a model cut to 34 of its 40 blocks 0010 alone gave about 3 % and both about 5 %, and 0010 alone read a prompt 1 % slower.

Numerics against llama.cpp on the CPU, the 12 prompts, rows, rules and judge of `engine-numerics-p9`, both patches, two starts of the engine: passed. The run as in service kept the experts of the RAM in files on the disk (a copy of the engine for the test
only, the same kernels and loader), because in RAM they left less than 5 GiB free that night.

| path | mean KL20 | first choice the same | confident flips | llama.cpp on the CPU with the same q4_0 K/V |
|---|---|---|---|---|
| reading, as in service | 0.00884 | 95.5 % | 0 | 0.01000, 95.4 %, 2 flips |
| decoding, as in service | 0.00956 | 95.3 % | 1 | the same rows |
| reading, experts that do not move (72.5 % of them the processor's) | 0.00892 | 95.4 % | 1 | the same rows |
| decoding, experts that do not move | 0.00943 | 95.2 % | 1 | the same rows |

**In the launcher** (2027-01-02 05:19, the build in service with patches 0001 to 0011): the engine's unit tests pass, and the calibration gives 148.0 tok/s (140.1 to 151.6), against 140.8 (129.2 to 142.6) on 2026-12-31; it is one prompt with three answers.

## llama.cpp patch 0053: a weight is read once by its product (2026-12-30)

| Workload, tok/s | old | new | Change | Weighed by tokens | Slowest, old / new |
|---|---|---|---|---|---|
| prose (u2) | 80.0, 79.5 | 85.9, 85.7 | +7.6 % | +1.2 % | 65.9 / 59.1 |
| code (u5) | 104.8, 104.5 | 114.1, 113.9 | +8.9 % | +7.1 % | 90.9 / 96.3 |
| coding sessions (cc) | 112.4, 112.2 | 126.6, 127.1 | +12.9 % | +8.0 % | 81.7 / 78.5 |
| after a prompt of 77,877 tokens (w4) | 87.1, 86.6 | 92.7, 93.1 | +6.9 % | +6.1 % | 86.1 / 92.7 |

- Verify windows a second, which leave out how many drafts a text accepts: +7.0 to +8.9 %. The slowest request is slower in prose and in the sessions because other drafts were accepted there.
- The products of a step 23.51 to 20.62 ms, none slower. Numerics: mean KL20 0.924 times the old, passed.
- **The first form failed the numerics** (1.152 times, limit 1.1): it also sent Q6_K products of 1 and 2 columns to a kernel that rounds the activations to 8 bits, for 0.3 % of a step.

## llama.cpp patch 0054: two tokens of a draft share the decoding of K and V (2026-12-30)

It works from 8,192 cells in use on: for long conversations, nothing for short ones. After a prompt of 77,877 tokens 92.8, 93.5 to 106.8, 107.0 tok/s (**+14.8 %**); coding sessions 126.2, 126.8 to 129.2, 130.1 (+2.5 %, no difference measured; weighed by tokens +8.1 %). Prose and code run the old path: their windows a second are equal, so the +3.4 % that prose
read is not the patch's. The peak of the card is 23.92 GiB against 23.27, for a moment.

## Small models on llama.cpp Vulkan (2026-12-17 to 2026-12-30)

At 262,144 tokens, no drafts:

| Model, file | u2 | u5 | After 89,505 tokens (w4) | Reading, sessions / long prompt |
|---|---|---|---|---|
| Qwen3.5-4B Q8_0, `-ub 1024` | 146.5 | 146.1 | 88.4 | 3328.7 / 2783.4 |
| the same, `-ub 512` | 147.1 | 146.6 | 88.8 | 2961.8 / 2199.8 |
| Qwen3.5-2B BF16 | 168.5 | 168.7 | 126.6 | not measured |

## overgear's bump and its undo (2026-12-29)

`llama-next` was moved to b13801 and back to b13448 by `scripts/overgear bump`, as a trial of both ways: all checks passed, and no model ran on that engine, so nothing was measured. The pin is b13448.

## llama.cpp patch 0055: the graphs of the last small steps stay built (2027-01-01)

llama.cpp keeps one graph a context and runs it again only when the next step has the same shape. A step with drafts has 1 to 6 tokens, so its graph was built, split between the backends and placed again whenever the number changed
([multi-engine.md](multi-engine.md#llamacpp-patches)). Build `llama-vulkan` at pin `1579b025`, Mesa 26.2.4 (RADV), kernel 7.2.9, the card's clock limited to 2,500 MHz and the processor's to 4.3 GHz. Both sides ran the same binary, the old one
with `LLAMA_GRAPH_SLOTS=0`.

**What it cost**, timed inside `llama_context::process_ubatch` for DeepSeek-V4.1-Flash UD-IQ1_S with its DSpark drafter, ten unseen Italian prompts of 256 tokens: 0.8 ms to build the 5,339 nodes and 5.3 ms to split and place them, in 1,108 of 1,856 steps,
beside 84 ms for a step of one token and 133 ms for one of two; 0.6 ms for the 433 nodes of the drafter, at each of its calls, because its injection and its block alternate. With the patch 72 steps build a graph.

**Muse-Glimmer-1.5-30B-Heretic Q4_K_M**, 1,048,576 tokens, 5 DFlash2 drafts, the adopted start; old new new old; tok/s of the engine's own decode time:

| workload | old | new | change | slowest, old | slowest, new |
|---|---|---|---|---|---|
| prose, unseen (u2, 10 requests an arm), median | 79.9, 79.9 | 82.3, 82.2 | +3.0 % | 70.4, 70.4 | 72.6, 72.5 |
| the same, weighed by tokens | 84.2, 84.1 | 86.8, 86.7 | +3.0 % | | |
| code, unseen (u5, 10), median | 107.7, 107.6 | 110.9, 111.0 | +3.1 % | 98.2, 98.0 | 101.1, 101.0 |
| the same, weighed by tokens | 109.8, 109.8 | 113.1, 113.1 | +3.1 % | | |

Each of the 20 requests is faster in both new arms than in both old ones, and the 22 answers of the four arms are identical, with the same drafts kept and refused.

**DeepSeek-V4.1-Flash with its drafter**, 524,288 tokens: no gain established. One run of u2 a side read 11.69 -> 12.08 tok/s, with 11 of 11 answers identical, but the series with the patch found the drafter as far behind the plain start in prose
as the series without it ([below](#the-dspark-drafter-of-deepseek-v41-flash-2026-12-31-and-2027-01-01)). A part of the 6 ms does not come back: the rows of the 110 GB table of the next tokens are read from the disk while the graph is built, and now
the step waits for some of them (1.7 -> 2.6 ms a step of one token).

**Checks.** `test-llama-archs` on the card, with the patch on: 164 of 164 architectures. Memory of the card: unchanged, the kept graphs are placed in the buffers of the context.

**Not in llama-next and llama-fm.** Upstream's tag b13448, their base, lets a context place its graphs in the buffers of another by a mechanism of its own (`ggml_backend_sched_new_child`), which a port would use in place of this patch's
`ggml_backend_sched_set_lender`. No model with drafts runs on either today.

## The DSpark drafter of DeepSeek-V4.1-Flash (2026-12-31 and 2027-01-01)

UD-IQ1_S with Unsloth's drafter in Q8_0 (7.97 GB, its experts in the RAM), `llama-vulkan` at pin `1579b025`, 524,288 tokens, K/V in `q4_0`, 5 drafts with a floor of 0.6. Two series of overgear (`ds41-iq1s`, s4 and s5), each no drafts, drafts, drafts, no
drafts; s5 ran the build with patch 0055, on both sides. The start without drafts keeps 36 layers of experts in the RAM, the one with them 37. Medians of the arms in tok/s, and the slowest request of each:

| workload | series | no drafts | drafts | change | slowest, no drafts | slowest, drafts | verdict |
|---|---|---|---|---|---|---|---|
| prose, unseen (u2, 10 requests an arm) | s4 | 12.3, 12.4 | 11.8, 11.8 | -4.4 % | 10.5, 10.6 | 10.6, 10.9 | slower |
| | s5 | 12.3, 12.5 | 11.9, 11.8 | -4.6 % | 11.6, 11.8 | 11.0, 11.0 | slower |
| code, unseen (u5, 10) | s4 | 12.0, 11.9 | 16.5, 16.2 | +37 % | 11.3, 11.2 | 13.3, 13.1 | faster |
| | s5 | 12.3, 12.1 | 16.8, 16.6 | +36.8 % | 11.6, 11.5 | 13.2, 13.4 | faster |
| after a prompt of 79,804 tokens (w4, 3) | s4 | 8.9, 9.0 | 11.5, 11.7 | +29 % | 7.8, 7.7 | 7.5, 9.1 | faster |
| | s5 | 9.1, 9.1 | 11.7, 11.9 | +29.9 % | 7.8, 7.9 | 9.4, 9.0 | faster |
| reading that prompt (one an arm) | s4 | 77.3, 77.5 | 75.9, 76.9 | | | | no difference measured |
| | s5 | 78.0, 77.8 | 77.1, 77.4 | -0.8 % | | | no difference measured |

**Prose depends on the request**: of the ten of u2 two or three gain up to 5 % in a series, and the same two lose 9 to 14 % in both. Every request of code gains, 8 to 48 %.

**The decision.** The rule written before the series was to take the drafter only if no workload was slower, and prose is. It is on all the same, for two reasons that are older than the rule: drafts have been on by
themselves on every model here since 2026-10-10, and Inkling-2-Mini has had them since 2026-11-29 with the same exchange (prose 5 to 7 % slower, code 1.5 times as fast). It costs 0.6 tok/s on prose, and gives 4.5 on code and 2.7 in a long conversation. `spec` 0 starts
the model without it.

**What was tried for the prose and left out**, each one run of u2 on the traced build, but the last, which was only replayed:

- *Skipping a drafter call that would keep nothing.* 57 % of the calls in prose keep no draft, 16 ms each. How many were empty in a row does not foretell the next one; the confidences that the last block gave to its later tokens do. A rule on them
  (no call for a token under 0.2) promised +1 to +2 % when it was replayed on a trace and gave 12.00 against 12.08 tok/s in the engine: what it saves in calls it loses in drafts that would have been kept (899 accepted -> 629).
- *A smaller drafter.* Its experts are MXFP4 already, and a call reads about 850 MB of them from RAM. In Q2_K a call falls from 16.2 to 13.4 ms, in Q3_K to 14.9, but more drafts come out empty or wrong: 11.57 and 11.94 tok/s against 11.88.
- *No drafts for a while where the last steps with them took longer than plain ones would have.* The best of 120 settings gives back 0.4 points on u2 and 2.3 on four other prompts of prose when it is replayed on the traces, and takes nothing from code. It
  is too little to cure 4.6 %, and a replay has promised more than the engine gave before, so it was not written.

## What would make the models faster here

Not measured unless said.

- **A smaller file whose experts all fit in VRAM and RAM** is the largest step for a MoE model ([measured](#qwen38-flash-next-on-strata)).
- **A faster disk** for a model that does not fit: twice the speed from SATA to NVMe ([measured](#deepseek-v41-flash-ud-iq1_s-on-the-nvme-disk-2026-12-28)).
- **Strata for DeepSeek-V4.1-Flash**: upstream reads `deepseek41` since v0.2.39 (2026-12-22), directly from the GGUF. It was read about, never
  built here. The closest report ([#4800](https://github.com/Niko1221/Strata/pull/4800): the same card and RAM, an NVMe disk, an older checkpoint) gives
  10.0 tok/s in a chat and 14.3 in agent turns; the same engine with its reads slowed to 0.56-0.59 GB/s gave 1.4 to 1.9.
- **A newer llama.cpp for DeepSeek-V4.1-Flash** reads prompts faster, but brought a bug that was open on 2026-12-23
  ([#34913](https://github.com/ggml-org/llama.cpp/issues/34913)): the last short piece of a prompt can read stale rows. Do not move this model before it is fixed.
- **More RAM**: the experts that are read from the disk now would stay in it, and Nano's CPU share follows the RAM's speed.
- **No monitor on the card**: 3 GiB more for the engine ([measured](#second-round-the-vulkan-queue-the-draft-kv-a-smaller-file)).
- **An expert profile for strata-nemochonk**: a start would begin with the experts that were used most on the card. The engine has it and the launcher leaves it off ([why](multi-engine.md#the-expert-profile)). An exploration on one load read the first prompt of 4,096 tokens at 903 tok/s against 409 to 430; after
  it the differences went both ways. With the patches in use a cold start costs 2.2 to 3.4 seconds once.
- **A second card** with tensor parallelism: an estimate only ([where a window goes](#where-a-flash-next-decode-window-goes)). The launcher and the engines run one card today.

## Not measured

- The effect of the 305 W cap on any model.
- The answers of the published 3-bit files against the originals beyond the KL figures above.
- YaRN against no YaRN at short and long contexts.
- The decode speed of Strata after a prompt of 300,000 tokens.
- Two conversations or more under load on Inkling's conversation cache.
- Any other card than the two of [this document](#machine) and of [amd-rdna4.md](amd-rdna4.md).

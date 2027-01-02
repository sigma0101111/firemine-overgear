# Cards

Which Radeon cards firemine has run on, and how fast. It is made on one PC with one card, so most rows say "never tried": the code reads the card's target and memory and builds for it, and nobody has
looked at what comes out. [A report of yours](#add-your-card) changes a row.

| Card | gfx target | Memory | Route | Status | Speed, tokens per second while writing | Reported by |
|---|---|---|---|---|---|---|
| RX 7900 XTX | gfx1100 | 24 GB | Vulkan | measured | Muse Glimmer 1.5, Q4_K_M, 16.9 GB: prose 86 (slowest answer 59), code 114 (96) ([source](amd-rdna3.md#llamacpp-patch-0053-a-weight-is-read-once-by-its-product-2026-12-30)) | the project |
| RX 7900 XTX | gfx1100 | 24 GB | ROCm | measured | Mistral 5 Nano, MXFP4_MOE, 55 GB, with 64 GB of RAM: prose 111 (slowest answer 105), code 196 (180) ([source](amd-rdna3.md#nano-the-columns-that-are-multiplied-by-zero-are-not-read-2027-01-02)) | the project |
| Radeon AI PRO R9700 | gfx1201 | 32 GB | Vulkan | an older version was measured | Qwen3.6-35B-A3B, UD-Q4_K_M, 21.1 GiB: 182 ([source](amd-rdna4.md#fastest-engine-per-model)) | the project |
| Radeon AI PRO R9700 | gfx1201 | 32 GB | ROCm | an older version was measured | Qwen3.8-Flash-Next, UD-Q4_K_XL, 103.7 GiB, with 122 GiB of RAM: 42 to 52 ([source](amd-rdna4.md#fastest-engine-per-model)) | the project |
| RX 7900 XT | gfx1100 | 20 GB | Vulkan, ROCm | never tried | | |
| RX 7900 GRE | gfx1100 | 16 GB | Vulkan, ROCm | never tried | | |
| RX 7800 XT | gfx1101 | 16 GB | Vulkan, ROCm | never tried | | |
| RX 7700 XT | gfx1101 | 12 GB | Vulkan, ROCm | never tried | | |
| RX 9070 XT | gfx1201 | 16 GB | Vulkan, ROCm | never tried | | |
| RX 9070 | gfx1201 | 16 GB | Vulkan, ROCm | never tried | | |
| RX 9060 XT | gfx1200 | 16 GB or 8 GB | Vulkan, ROCm | never tried | | |
| RX 6800 XT | gfx1030 | 16 GB | Vulkan | never tried | | |
| RX 6800 | gfx1030 | 16 GB | Vulkan | never tried | | |

- **Route.** Vulkan needs Mesa and no ROCm, and runs the llama.cpp engine: the quickest way to a first number. ROCm is for the other engines, among them those for models larger than the card.
  AMD's [list for ROCm](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/reference/system-requirements.html) (ROCm 10.2.0, read on 2027-01-01) has every RX card of this table but the RX 6800 XT and the RX 6800.
  The project itself uses ROCm 7.2.4, and a newer one was never tried.
- **Status.** "An older version was measured" means that the figures are of October 2026, and that today's build scripts and patches have not run on that card.
- **Speed.** One request at a time, with drafts on. The rows of the RX 7900 XTX are medians; of the R9700, the 182 is the mean of two runs and the 42 to 52 is the range on new prompts.
  The models, files and prompts differ from row to row, so two rows do not compare. Nor does a row of the project compare with a report of yours: a report has `decode-128`, one short prompt
  ([to compare](#to-compare-with-a-report)). For that prompt `calibrate` gave, on the RX 7900 XTX, 115.2 (slowest 111.2) with Muse Glimmer 1.5 on 2026-12-31 and 148.0 (slowest 140.1) with Mistral 5 Nano on 2027-01-02.
- **Sources of targets and memory**: [LLVM's list of AMD processors](https://llvm.org/docs/AMDGPUUsage.html#processors) and [AMD's table of its cards](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html);
  for the two RX 6800 and the smaller RX 9060 XT, AMD's product pages.
- **Wrong text counts.** The patches of firemine were written and checked on the RX 7900 XTX. A fault on another card may show as nonsense and not as a crash. That is worth a report as much as a number is.

## To compare with a report

The way of [the README](../README.md#try-it-on-your-card), followed on the RX 7900 XTX on 2027-01-01 from a new clone and an empty home folder: what `report` printed of the figures, after a build for Vulkan alone and
after one with ROCm 7.2.4 too.

| Engine | Context | Workload | Runs | Writing, tok/s: median | worst | First token, ms: median | worst |
|---|---|---|---|---|---|---|---|
| llama-vulkan | 65,536 | decode-128 | 3 | 149.2 | 149.0 | 21 | 41 |
| llama-hip | 65,536 | decode-128 | 3 | 107.4 | 107.3 | 19 | 29 |

The file was `Huihui-Qwen3.5-4B-abliterated.Q8_0.gguf`, 4.5 GB: the README's model in the same format, in a version altered by another publisher (its refusals removed). The README's own file, `Qwen3.5-4B-Q8_0.gguf`, was measured with Vulkan the same evening: 148.5, slowest run 148.0, first token 22 ms and at worst 42.

**Measure while the PC does nothing else.** The same way followed again half an hour later, while other programs kept most of the processor busy, gave 138.2 with Vulkan (slowest run 135.9, first token 34 ms and at worst
62), and the build took 208 seconds instead of 86.

## The processor and the RAM

A model that fits in the card hardly needs them. A model **larger than the card** does: what does not fit stays in the RAM, and the processor computes a part of it. So two PCs with the same card can
differ, and a figure for such a model needs the processor and the RAM beside it.

- **RAM** has to hold what the card does not. Mistral 5 Nano is a file of 55 GB: it was measured with 64 GB of RAM and a card of 24 GB, and never with less of either.
- **AVX-512** with BF16 is a set of instructions that some processors have. The engine for Mistral 5 Nano uses it when it is there, and AVX2 when it is not. In the test of
  [that patch](../scripts/strata-nemochonk-patches/0002-avx512-bf16-cpu-experts.patch), on a Ryzen 9 9950X with 12 threads, one layer of a 1,024-token piece of a prompt took 92 ms with AVX2 and 23 ms with AVX-512.
  In the engine, on that same PC, the reading of coding prompts went from 564 to 1,064 tokens a second with the patch, which also cuts the work in another way and uses the processor's cache better: how much of it is AVX-512
  alone was not measured. The writing gained 4 % on coding prompts and nothing measurable on prose and code. A processor without AVX-512 was never tried.
- `grep -c avx512_bf16 /proc/cpuinfo` prints 0 on a processor that does not have it.

## Add your card

1. Measure a model, with `scripts/firemine serve` running in another terminal:

   ```bash
   scripts/firemine add /path/to/model.gguf
   scripts/firemine calibrate <id>       # the id that `add` printed
   ```

   Starting a model is not enough: with one engine built, a start measures nothing.
2. Print the report and read it. It has the card, the processor, the RAM, the versions and the figures, and no path, user name or computer name; the name of the model's file is in it.

   ```bash
   scripts/firemine report
   ```

   It is about the model that was measured last. For a model that gave no figure, name it: `scripts/firemine report <id>`.
3. Paste it into the form [I tried it on my card](https://github.com/sigma0101111/firemine-overgear/issues/new?template=card.yml). A failure is a result too: the report names the engines that did not run.
   A card that hung leaves nothing in the report, so write that in the form.

A report becomes a row with a link to its issue. A card that is not in the table is as welcome as one that is.

What the report has and leaves out: [A report to paste](multi-engine.md#a-report-to-paste).
